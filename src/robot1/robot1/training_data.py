"""Accumulate explicitly prepared collections without changing their split.

The registry owns one export per collection and task.  A growing collection
replaces its earlier snapshot; independent collections remain in the union.
Only the two established collection roots are discovered during migration.
Other roots enter through ``current_export`` after the normal exporter runs.
"""

from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import errno
import fcntl
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import uuid

import cv2
import numpy as np
import yaml

from .dataset import atomic_yaml, file_hash, sample_keys, yaml_bytes
from .handling import HANDLING_CLASSES, HANDLING_SCHEMA
from .taxonomy import CLASS_SCHEMA, SHAPE_CLASSES


UNION_POLICY = "robot1-accumulated-v1-preserve-split-rgb-label-dedup"
REGISTRY_FORMAT = "robot1-collection-exports-v1"
SPLITS = ("train", "val", "test")
REAL_SOURCE_KIND = "real_ai_reviewed"


def _read(path):
    # Keep safe constructors; use installed LibYAML for large shard snapshots.
    value = yaml.load(Path(path).read_bytes(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return value


def _progress(message):
    print(f"[데이터 준비] {message}", file=sys.stderr, flush=True)


def _contract(target):
    if target == "shape":
        return SHAPE_CLASSES, CLASS_SCHEMA, "segment", "current"
    if target == "handling":
        return HANDLING_CLASSES, HANDLING_SCHEMA, "", "handling_current"
    raise ValueError(f"Unknown training target: {target}")


@contextmanager
def _lock(datasets):
    # Shared with learning.prepare_training; that helper releases it before
    # calling this module, so collection publication and union selection serialize.
    with (datasets / ".prepare.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another dataset preparation is active; retry after it finishes") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _names(value):
    if isinstance(value, dict):
        try:
            return tuple(value[index] if index in value else value[str(index)]
                         for index in range(len(value)))
        except KeyError as exc:
            raise ValueError("Class IDs must be consecutive from zero") from exc
    if isinstance(value, list):
        return tuple(value)
    raise ValueError("data.yaml needs ordered class names")


def _canonical_label(path, target, names):
    rows, counts = [], Counter()
    for line in path.read_text().splitlines():
        values = tuple(0.0 if float(token) == 0 else float(token) for token in line.split())
        if not values:
            continue
        valid_length = len(values) == 5 if target == "handling" else len(values) >= 7 and len(values) % 2 == 1
        if (not valid_length or not all(math.isfinite(v) for v in values)
                or values[0] != int(values[0]) or not 0 <= values[0] < len(names)
                or not all(0 <= v <= 1 for v in values[1:])):
            raise ValueError(f"Invalid {target} annotation: {path}")
        class_id = int(values[0])
        if target == "handling":
            x, y, w, h = values[1:]
            if (w <= 0 or h <= 0 or x-w/2 < -1e-7 or y-h/2 < -1e-7
                    or x+w/2 > 1+1e-7 or y+h/2 > 1+1e-7):
                raise ValueError(f"Empty or out-of-crop detection box: {path}")
            row = (class_id, *values[1:])
        else:
            points = tuple(zip(values[1::2], values[2::2]))
            points = tuple(point for i, point in enumerate(points) if not i or point != points[i-1])
            if len(points) > 1 and points[-1] == points[0]:
                points = points[:-1]
            if len(set(points)) < 3:
                raise ValueError(f"Degenerate instance polygon: {path}")
            # Vertex start, winding and object order do not change a polygon.
            cycles = []
            for ordered in (points, points[::-1]):
                smallest = min(ordered)
                cycles.extend(ordered[i:] + ordered[:i] for i, p in enumerate(ordered) if p == smallest)
            row = (class_id, min(cycles))
        rows.append(row)
        counts[names[class_id]] += 1
    return sha256(repr(sorted(rows)).encode()).hexdigest(), counts


def _inspect_data(directory, target, *, previous_directory=None):
    names, schema, task_dir, _ = _contract(target)
    base = directory / task_dir if task_dir else directory
    definition_path = base / "data.yaml"
    definition = _read(definition_path)
    if _names(definition.get("names")) != names:
        raise ValueError(f"Wrong {target} classes: {definition_path}")
    declared_base = Path(definition.get("path", ""))
    expected = Path(previous_directory) / task_dir if previous_directory is not None else base
    if not declared_base.is_absolute() or declared_base.resolve() != expected.resolve():
        raise ValueError(f"data.yaml path must be its absolute immutable directory: {definition_path}")
    inventory = sha256(definition_path.read_bytes())
    records, counts = [], {}
    for split in SPLITS:
        if definition.get(split) != f"images/{split}":
            raise ValueError(f"Expected preserved images/{split} path: {definition_path}")
        images, labels = base / "images" / split, base / "labels" / split
        if not images.is_dir() or not labels.is_dir():
            raise ValueError(f"Missing {split} images/labels: {base}")
        files = sorted(images.iterdir())
        if any(not p.is_file() or p.suffix.lower() not in (".png", ".jpg", ".jpeg") for p in files):
            raise ValueError(f"Unexpected image entry: {images}")
        if len({p.stem for p in files}) != len(files):
            raise ValueError(f"Image names alias one label: {images}")
        if {p.name for p in labels.iterdir()} != {p.stem + ".txt" for p in files}:
            raise ValueError(f"Images and labels do not match: {base}/{split}")
        by_class = Counter()
        _progress(f"{directory.name} / {split}: 이미지·정답 검사 0/{len(files)}")
        for index, image in enumerate(files, 1):
            label = labels / (image.stem + ".txt")
            annotation_sha, per_class = _canonical_label(label, target, names)
            rgb = cv2.imread(str(image), cv2.IMREAD_UNCHANGED)
            if rgb is None or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError(f"Expected decodable 8-bit RGB image: {image}")
            # BGR channel order is identical for all inputs and therefore has
            # the same equality relation as decoded RGB, independent of PNG bytes.
            rgb_sha = sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest()
            image_sha, label_sha = file_hash(image), file_hash(label)
            relative = image.relative_to(base).as_posix()
            inventory.update(yaml_bytes([relative, image_sha, label_sha]))
            by_class.update(per_class)
            records.append(dict(image=image, label=label, split=split, relative=relative,
                                rgb_sha256=rgb_sha, annotation_sha256=annotation_sha,
                                image_sha256=image_sha, label_sha256=label_sha,
                                instances_by_class=dict(per_class)))
            if index % 500 == 0 or index == len(files):
                _progress(f"{directory.name} / {split}: 이미지·정답 검사 {index}/{len(files)}")
        counts[split] = dict(images=len(files), instances=sum(by_class.values()),
                             instances_by_class={name: by_class[name] for name in names})
    return dict(data=definition_path, counts=counts, records=records,
                content_sha256=inventory.hexdigest(), schema=schema, names=names)


def _verify_counts(report, inspected, directory):
    if report.get("class_schema") != inspected["schema"] or tuple(report.get("class_names", ())) != inspected["names"]:
        raise ValueError(f"Wrong export class schema: {directory}")
    for split, actual in inspected["counts"].items():
        claimed = report.get("counts", {}).get(split, 0)
        if claimed != actual["images"]:
            raise ValueError(f"Export image count changed ({split}): {directory}")
        reported_classes = report.get("instances_by_class_by_split", {}).get(split, {})
        if any(reported_classes.get(name, 0) != count for name, count in actual["instances_by_class"].items()):
            raise ValueError(f"Export annotation counts changed ({split}): {directory}")
    if report.get("instances") != sum(v["instances"] for v in inspected["counts"].values()):
        raise ValueError(f"Export total annotation count changed: {directory}")


def _real_file(directory, relative):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Expected a relative capture/export file: {relative}")
    path = (directory / relative).resolve(strict=True)
    if not path.is_relative_to(directory.resolve()) or not path.is_file():
        raise ValueError(f"File outside its capture/export: {path}")
    return path


def _real_scene(record):
    session, scene = record.get("session_id"), record.get("scene_id")
    if not isinstance(session, str) or not session or type(scene) is not int or scene < 0:
        raise ValueError("Real provenance needs a capture session and nonnegative scene_id")
    return f"real:{session}:{scene}"


def _real_source(directory, target, report, snapshot, *, previous_directory=None):
    """Read a train-only reviewed source without inventing simulator seeds."""
    if target != "shape" or snapshot.get("source_kind") != REAL_SOURCE_KIND:
        raise ValueError("Reviewed real sources contribute only to shape training")
    raw = Path(snapshot["source_root"])
    if not raw.is_absolute():
        raise ValueError("Real source_root must be absolute")
    for name, key in (("capture_manifest.yaml", "manifest_sha256"),
                      ("annotations.yaml", "annotations_sha256")):
        if file_hash(directory / name) != snapshot.get(key):
            raise ValueError(f"Changed real source metadata: {directory / name}")
    capture, annotation = _read(directory / "capture_manifest.yaml"), _read(directory / "annotations.yaml")
    quality = snapshot["annotation_quality"]
    if (capture.get("schema") != "robot1-real-rgb-capture-v1" or capture.get("status") != "stopped"
            or capture.get("split") != "train" or annotation.get("annotation_ready") is not True
            or annotation.get("split") != "train" or annotation.get("schema") != "robot1-real-reviewed-annotations-v1"
            or quality != {k: annotation[k] for k in
                           ("annotation_source", "human_verified", "independent_ground_truth_available")}
            or report.get("manifest_sha256") != snapshot["manifest_sha256"]):
        raise ValueError(f"Invalid reviewed train-only provenance: {directory}")
    inspected = _inspect_data(directory, target, previous_directory=previous_directory)
    _verify_counts(report, inspected, directory)
    if (snapshot.get("samples") != inspected["counts"]["train"]["images"]
            or snapshot.get("sample_range") != [0, snapshot["samples"]]
            or any(inspected["counts"][s]["images"] for s in ("val", "test"))
            or report.get("dataset_content_sha256") != inspected["content_sha256"]):
        raise ValueError(f"Changed reviewed train inventory: {directory}")
    origins = {r["image"]: r for r in snapshot["real_records"]}
    approved = {r["image"]: r for r in annotation["records"]}
    images = {r["image"].name for r in inspected["records"]}
    if len(origins) != len(snapshot["real_records"]) or set(origins) != images or set(approved) != images:
        raise ValueError(f"Real provenance does not match approved images: {directory}")
    scenes = set()
    for record in inspected["records"]:
        origin, approved_record = origins[record["image"].name], approved[record["image"].name]
        mask = _real_file(directory / "segment", "instance_masks/train/" + record["image"].name)
        if (record["image_sha256"] != origin["image_sha256"]
                or record["label_sha256"] != origin["label_sha256"]
                or file_hash(mask) != origin["mask_sha256"]
                or origin["session_id"] != capture["session_id"]
                or origin["scene_id"] != approved_record["source_scene_id"]
                or approved_record["source_split"] != "train"
                or origin["image_sha256"] != approved_record["source_png_sha256"]):
            raise ValueError(f"Changed approved RGB/polygon/mask provenance: {record['image']}")
        scene = _real_scene(origin)
        record.update(scene=scene, sample_id=origin["frame"])
        scenes.add(scene)
    return dict(**inspected, export=str(directory), source_root=str(raw.resolve()),
                samples=snapshot["samples"], manifest_sha256=snapshot["manifest_sha256"],
                fingerprint=dict(export_sha256=file_hash(directory / "export.yaml"),
                                 source_snapshot_sha256=file_hash(directory / "source_snapshot.yaml"),
                                 content_sha256=inspected["content_sha256"], provenance_sha256=None),
                captured_at_utc=snapshot["captured_at_utc"],
                export_mtime_ns=(directory / "export.yaml").stat().st_mtime_ns,
                unique_scenes=len(scenes), source_kind=REAL_SOURCE_KIND, **quality)


def import_reviewed_real(project_root, annotations):
    """Validate and register an explicit AI-reviewed train contribution."""
    project_root = Path(project_root).resolve(strict=True)
    annotations = Path(annotations)
    annotations = (annotations if annotations.is_absolute() else project_root / annotations).resolve(strict=True)
    datasets = project_root / "output/datasets"
    prepared = datasets / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)
    with _lock(datasets):
        annotation = _read(annotations)
        if (annotation.get("schema") != "robot1-real-reviewed-annotations-v1"
                or annotation.get("annotation_ready") is not True or annotation.get("split") != "train"
                or annotation.get("classes") != list(SHAPE_CLASSES) or not annotation.get("records")
                or annotation.get("annotation_source") != "AI-reviewed CV-derived annotations"
                or any(type(annotation.get(k)) is not bool for k in
                       ("human_verified", "independent_ground_truth_available"))):
            raise ValueError("Import requires approved B/C/H train annotations, not drafts or held-out sessions")
        capture = Path(annotation["source_capture"]).resolve(strict=True)
        reviewed_relative = annotations.parent.relative_to(capture)
        manifest_path = capture / "capture_manifest.yaml"
        manifest = _read(manifest_path)
        if (manifest.get("schema") != "robot1-real-rgb-capture-v1" or manifest.get("status") != "stopped"
                or manifest.get("split") != "train" or manifest.get("classes") != list(SHAPE_CLASSES)
                or manifest.get("images_saved") != len(manifest.get("records", []))):
            raise ValueError("Real import requires a stopped train capture with preserved classes")
        accepted = annotation["records"]
        frames, held = {r["frame"] for r in accepted}, {r["frame"] for r in annotation["held"]}
        if (len(frames) != len(accepted) or len(held) != len(annotation["held"]) or frames & held
                or frames | held != set(range(1, len(manifest["records"]) + 1))
                or annotation.get("images") != len(accepted) or annotation.get("held_images") != len(held)):
            raise ValueError("Approved and held complete frames must partition the original capture")
        raw_files = {manifest_path: file_hash(manifest_path), annotations: file_hash(annotations)}
        inputs, records, by_class = [], [], Counter()
        for item in accepted:
            name = item["image"]
            if Path(name).name != name or Path(name).suffix != ".png":
                raise ValueError(f"Expected an original PNG basename: {name}")
            original = manifest["records"][item["frame"] - 1]
            image = _real_file(annotations.parent, "images/train/" + name)
            label = _real_file(annotations.parent, "labels/train/" + Path(name).stem + ".txt")
            mask = _real_file(annotations.parent, "instance_masks/train/" + name)
            source = _real_file(capture, original["image"])
            png_sha = file_hash(source)
            if (Path(original["image"]).name != name or original["split"] != "train"
                    or item["source_split"] != "train" or original["session_id"] != manifest["session_id"]
                    or original["scene_id"] != item["source_scene_id"]
                    or png_sha != original["png_sha256"] or png_sha != item["source_png_sha256"]
                    or file_hash(image) != png_sha):
                raise ValueError(f"Reviewed frame differs from original capture: {name}")
            bgr, ids = cv2.imread(str(image), cv2.IMREAD_UNCHANGED), cv2.imread(str(mask), cv2.IMREAD_UNCHANGED)
            if (bgr is None or bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3
                    or bgr.shape[:2] != (original["image_height"], original["image_width"])
                    or ids is None or ids.dtype != np.uint16 or ids.shape != bgr.shape[:2]):
                raise ValueError(f"Expected original 8-bit color and uint16 instance mask: {name}")
            rgb_sha = sha256(str(bgr.shape).encode() + cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).tobytes()).hexdigest()
            if rgb_sha != original["decoded_rgb_sha256"]:
                raise ValueError(f"Decoded original RGB changed: {name}")
            _, counts = _canonical_label(label, "shape", SHAPE_CLASSES)
            rows = [list(map(float, line.split())) for line in label.read_text().splitlines() if line.strip()]
            if len(rows) != len(item["objects"]) or not rows:
                raise ValueError(f"Reviewed objects and polygon rows differ: {name}")
            restored = np.zeros(ids.shape, np.uint16)
            height, width = ids.shape
            for index, (row, obj) in enumerate(zip(rows, item["objects"]), 1):
                xy = np.rint(np.array(row[1:]).reshape(-1, 2) * [width, height]).astype(np.int32)
                expected_xy = np.asarray(obj["polygon_px"], dtype=np.int32)
                if (SHAPE_CLASSES[int(row[0])] != obj["shape"] or obj.get("review_required") is not False
                        or obj.get("class_source") != "assistant_visual_review"
                        or not np.array_equal(xy, expected_xy)
                        or np.any(xy < 0) or np.any(xy >= [width, height]) or cv2.contourArea(xy) <= 0):
                    raise ValueError(f"Reviewed class or original-grid polygon differs: {name}")
                binary = np.zeros(ids.shape, np.uint8)
                cv2.fillPoly(binary, [xy], 1)
                if np.any((restored > 0) & (binary > 0)):
                    raise ValueError(f"Overlapping approved instance polygons: {name}")
                restored[binary > 0] = index
            if not np.array_equal(restored, ids):
                raise ValueError(f"Polygon/uint16 mask mismatch: {name}")
            record = dict(image=name, frame=item["frame"], session_id=original["session_id"],
                          scene_id=original["scene_id"], image_sha256=png_sha,
                          label_sha256=file_hash(label), mask_sha256=file_hash(mask))
            _real_scene(record)
            records.append(record)
            inputs.append((image, label, mask, record))
            by_class.update(counts)
            for path in (source, image, label, mask):
                raw_files[path] = file_hash(path)
        if (annotation.get("instances") != sum(by_class.values())
                or any(annotation.get("instances_by_class", {}).get(n, 0) != by_class[n] for n in SHAPE_CLASSES)):
            raise ValueError("Reviewed instance counts changed")
        for folder, expected in (("images/train", {r["image"] for r in records}),
                                 ("labels/train", {Path(r["image"]).stem + ".txt" for r in records}),
                                 ("instance_masks/train", {r["image"] for r in records})):
            if {p.name for p in (annotations.parent / folder).iterdir()} != expected:
                raise ValueError(f"Unexpected or missing reviewed files: {folder}")
        quality = {k: annotation[k] for k in
                   ("annotation_source", "human_verified", "independent_ground_truth_available")}
        raw_inventory = [dict(path=p.relative_to(capture).as_posix(), sha256=h)
                         for p, h in sorted(raw_files.items())]
        identity = sha256(yaml_bytes(dict(kind=REAL_SOURCE_KIND, source_root=str(capture),
                                          raw_files=raw_inventory, records=records))).hexdigest()
        destination = prepared / ("real-shape-" + identity[:20])
        if not destination.exists():
            staging = Path(tempfile.mkdtemp(prefix=".real-shape-", dir=prepared))
            try:
                base = staging / "segment"
                for split in SPLITS:
                    (base / "images" / split).mkdir(parents=True)
                    (base / "labels" / split).mkdir(parents=True)
                (base / "instance_masks/train").mkdir(parents=True)
                atomic_yaml(base / "data.yaml", dict(path=str(destination / "segment"), names=list(SHAPE_CLASSES),
                                                     **{s: f"images/{s}" for s in SPLITS}))
                for image, label, mask, record in inputs:
                    for original, relative, digest in (
                            (image, "images/train/" + image.name, record["image_sha256"]),
                            (label, "labels/train/" + label.name, record["label_sha256"]),
                            (mask, "instance_masks/train/" + mask.name, record["mask_sha256"])):
                        output = base / relative
                        # Independent copies preserve this revision if reviewed labels are edited later.
                        shutil.copyfile(original, output)
                        if file_hash(output) != digest:
                            raise ValueError(f"Reviewed source changed during import: {original}")
                shutil.copyfile(manifest_path, staging / "capture_manifest.yaml")
                shutil.copyfile(annotations, staging / "annotations.yaml")
                snapshot = dict(format="robot1-export-source-snapshot-v1", source_kind=REAL_SOURCE_KIND,
                                source_root=str(capture), manifest_sha256=raw_files[manifest_path],
                                manifest_file_sha256=raw_files[manifest_path], manifest_path="capture_manifest.yaml",
                                manifest=dict(session_id=manifest["session_id"], split="train"),
                                annotations_sha256=raw_files[annotations], annotation_quality=quality,
                                samples=len(records), sample_range=[0, len(records)], real_records=records,
                                raw_files=raw_inventory, reviewed_relative=reviewed_relative.as_posix(),
                                captured_at_utc=manifest["ended_at_utc"], import_sha256=identity,
                                training_contribution_ready=True, standalone_real_validation_available=False,
                                held_images=len(held), split_policy="approved whole frames contribute to train only")
                atomic_yaml(staging / "source_snapshot.yaml", snapshot)
                digest = sha256((base / "data.yaml").read_bytes())
                for split in SPLITS:
                    for image in sorted((base / "images" / split).iterdir()):
                        label = base / "labels" / split / (image.stem + ".txt")
                        digest.update(yaml_bytes([image.relative_to(base).as_posix(), file_hash(image), file_hash(label)]))
                atomic_yaml(staging / "export.yaml", dict(export_version="robot1-real-reviewed-train-v1",
                            class_schema=CLASS_SCHEMA, class_names=list(SHAPE_CLASSES), task="segment",
                            counts={s: len(records) if s == "train" else 0 for s in SPLITS},
                            instances=sum(by_class.values()),
                            instances_by_class_by_split={s: {n: by_class[n] if s == "train" else 0
                                                            for n in SHAPE_CLASSES} for s in SPLITS},
                            manifest_sha256=raw_files[manifest_path], source_snapshot_file="source_snapshot.yaml",
                            source_snapshot_sha256=file_hash(staging / "source_snapshot.yaml"),
                            dataset_content_sha256=digest.hexdigest(),
                            training_contribution_ready=True, standalone_training_ready=False, **quality))
                if any(file_hash(p) != h for p, h in raw_files.items()):
                    raise ValueError("Capture or reviewed annotations changed during import")
                os.rename(staging, destination)
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
        source = _source(destination, "shape")
        if _read(destination / "source_snapshot.yaml").get("import_sha256") != identity:
            raise ValueError(f"Real immutable import identity changed: {destination}")
    # The source publisher releases the dataset lock before union publication.
    result = prepare_accumulated(project_root, destination, target="shape")
    result["reviewed_real"] = _summary(source)
    result["actual_training_started"] = False
    return result


def _source(directory, target, *, previous_directory=None):
    directory = Path(directory).resolve(strict=True)
    _progress(f"수집본 출처 읽기: {directory.name}")
    report_path = directory / "export.yaml"
    report = _read(report_path)
    if report.get("source_snapshot_file") != "source_snapshot.yaml":
        raise ValueError(f"A collection export needs source_snapshot.yaml: {directory}")
    snapshot_path = directory / "source_snapshot.yaml"
    snapshot_sha = file_hash(snapshot_path)
    if snapshot_sha != report.get("source_snapshot_sha256"):
        raise ValueError(f"Changed source snapshot: {snapshot_path}")
    snapshot = _read(snapshot_path)
    if snapshot.get("format") != "robot1-export-source-snapshot-v1":
        raise ValueError(f"Expected a per-collection export, not a union: {directory}")
    if snapshot.get("source_kind") == REAL_SOURCE_KIND:
        return _real_source(directory, target, report, snapshot, previous_directory=previous_directory)
    if snapshot.get("source_kind") not in (None, "synthetic"):
        raise ValueError(f"Unknown collection source kind: {directory}")
    raw = Path(snapshot["source_root"])
    if not raw.is_absolute():
        raise ValueError(f"Source root must be absolute: {directory}")
    raw = raw.resolve()
    if report.get("manifest_sha256") != snapshot.get("manifest_sha256"):
        raise ValueError(f"Manifest identity differs from export: {directory}")
    samples = snapshot.get("samples")
    if type(samples) is not int or samples <= 0 or snapshot.get("sample_range") != [0, samples]:
        raise ValueError(f"Invalid source sample range: {directory}")
    manifest = snapshot.get("manifest", {})
    if (type(manifest.get("seed")) is not int or type(manifest.get("variants")) is not int
            or manifest["variants"] <= 0):
        raise ValueError(f"Missing scene/variant split provenance: {directory}")
    inspected = _inspect_data(directory, target, previous_directory=previous_directory)
    _verify_counts(report, inspected, directory)
    if report.get("dataset_content_sha256", inspected["content_sha256"]) != inspected["content_sha256"]:
        raise ValueError(f"Changed export image/label inventory: {directory}")
    if target == "shape" and sum(c["images"] for c in inspected["counts"].values()) != samples:
        raise ValueError(f"Shape export is not the complete source snapshot: {directory}")
    provenance = {}
    provenance_sha = None
    if report.get("provenance_file"):
        if report["provenance_file"] != "provenance.yaml":
            raise ValueError(f"Unexpected provenance path: {directory}")
        provenance_path = directory / "provenance.yaml"
        provenance_sha = file_hash(provenance_path)
        if provenance_sha != report.get("provenance_sha256"):
            raise ValueError(f"Changed handling provenance: {directory}")
        for record in _read(provenance_path).get("records", ()):
            if record.get("status") == "exported":
                image = record.get("image")
                if image in provenance:
                    raise ValueError(f"Duplicate handling provenance: {directory}/{image}")
                provenance[image] = record
    scenes = set()
    for record in inspected["records"]:
        match = re.fullmatch(r"([0-9]+)(?:-([0-9]+))?", record["image"].stem)
        if not match or (target == "shape" and match.group(2) is not None):
            raise ValueError(f"Cannot recover source sample ID: {record['image']}")
        sample_id = int(match.group(1))
        if not 0 <= sample_id < samples:
            raise ValueError(f"Sample ID outside source snapshot: {record['image']}")
        keys = sample_keys(manifest, sample_id)
        if keys["split"] != record["split"]:
            raise ValueError(f"Source scene moved between splits: {record['image']}")
        original = provenance.get(record["relative"])
        if provenance_sha and (original is None or any(original.get(k) != keys[k]
                                                     for k in ("sample_id", "scene_id", "variant_id", "split"))):
            raise ValueError(f"Handling image provenance differs from source scene: {record['image']}")
        # The scene seed survives variants/renderer changes.  Treating it as a
        # shared layout group is conservative when two collection roots overlap.
        scene = f"{manifest['seed']}:{keys['scene_id']}"
        record.update(scene=scene, sample_id=sample_id)
        scenes.add(scene)
    if provenance_sha and set(provenance) != {r["relative"] for r in inspected["records"]}:
        raise ValueError(f"Handling provenance and exported images differ: {directory}")
    fingerprint = dict(export_sha256=file_hash(report_path), source_snapshot_sha256=snapshot_sha,
                       content_sha256=inspected["content_sha256"], provenance_sha256=provenance_sha)
    return dict(**inspected, export=str(directory), source_root=str(raw), samples=samples,
                manifest_sha256=snapshot["manifest_sha256"], fingerprint=fingerprint,
                captured_at_utc=snapshot.get("captured_at_utc", ""),
                export_mtime_ns=report_path.stat().st_mtime_ns, unique_scenes=len(scenes))


def _summary(source):
    result = {key: source[key] for key in ("source_root", "export", "samples", "manifest_sha256",
                                          "fingerprint", "counts", "unique_scenes", "captured_at_utc")}
    if source.get("source_kind") == REAL_SOURCE_KIND:
        result.update({key: source[key] for key in ("source_kind", "annotation_source",
                                                   "human_verified", "independent_ground_truth_available")})
    return result


def scene_coverage(data, *, target="shape", splits=SPLITS):
    """Count source seed/scene groups among the selected images, without writes.

    These provenance groups are deliberately conservative across renderer
    revisions. They do not certify distinct physical layouts or real captures.
    """
    names, _, task_dir, _ = _contract(target)
    data = Path(data).resolve(strict=True)
    directory = data.parent.parent if task_dir else data.parent
    snapshot_path = directory / "source_snapshot.yaml"
    if not snapshot_path.is_file():
        return dict(status="unavailable", reason="No prepared source_snapshot.yaml",
                    independent_physical_scenes_verified=False)
    report = _read(directory / "export.yaml")
    if file_hash(snapshot_path) != report.get("source_snapshot_sha256"):
        raise ValueError(f"Changed source snapshot: {snapshot_path}")
    snapshot = _read(snapshot_path)
    if snapshot.get("format") == "robot1-export-source-snapshot-v1":
        sources = [("", directory, snapshot)]
    elif snapshot.get("format") == "robot1-accumulated-source-snapshot-v1":
        sources = []
        for entry in snapshot["sources"]:
            source_dir = Path(entry["export"]).resolve(strict=True)
            source_snapshot = source_dir / "source_snapshot.yaml"
            if file_hash(source_snapshot) != entry["fingerprint"]["source_snapshot_sha256"]:
                raise ValueError(f"Changed source snapshot: {source_snapshot}")
            prefix = sha256(entry["source_root"].encode()).hexdigest()[:12] + "-"
            sources.append((prefix, source_dir, _read(source_snapshot)))
    else:
        raise ValueError(f"Unknown source snapshot format: {snapshot_path}")
    lookup, real_records = {}, {}
    for prefix, source_dir, source in sources:
        if prefix in lookup or source.get("format") != "robot1-export-source-snapshot-v1":
            raise ValueError(f"Ambiguous source provenance: {source_dir}")
        manifest = source.get("manifest", {})
        if source.get("source_kind") == REAL_SOURCE_KIND:
            if target != "shape" or manifest.get("split") != "train" or not source.get("real_records"):
                raise ValueError(f"Missing real training provenance: {source_dir}")
            real_records[prefix] = {r["image"]: r for r in source["real_records"]}
        elif (type(manifest.get("seed")) is not int or type(manifest.get("variants")) is not int
              or manifest["variants"] <= 0 or type(source.get("samples")) is not int):
            raise ValueError(f"Missing source scene provenance: {source_dir}")
        lookup[prefix] = source
    prefixed = bool(sources[0][0])
    groups = {split: set() for split in splits}
    per_class = {split: {name: set() for name in names} for split in splits}
    group_split = {}
    for split in splits:
        for image in sorted((data.parent / "images" / split).iterdir()):
            if image.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                continue
            prefix = image.stem.partition("-")[0] + "-" if prefixed else ""
            if prefix not in lookup:
                raise ValueError(f"Unknown source prefix: {image}")
            source = lookup[prefix]
            if prefix in real_records:
                origin = real_records[prefix].get(image.name[len(prefix):])
                if origin is None or split != "train":
                    raise ValueError(f"Real train frame moved or lost provenance: {image}")
                scene = _real_scene(origin)
            else:
                match = re.fullmatch(r"([0-9]+)(?:-([0-9]+))?", image.stem[len(prefix):])
                if not match or (target == "shape" and match.group(2) is not None):
                    raise ValueError(f"Cannot recover source sample ID: {image}")
                sample_id = int(match.group(1))
                if not 0 <= sample_id < source["samples"]:
                    raise ValueError(f"Sample ID outside source snapshot: {image}")
                keys = sample_keys(source["manifest"], sample_id)
                if keys["split"] != split:
                    raise ValueError(f"Source scene moved between splits: {image}")
                scene = f"{source['manifest']['seed']}:{keys['scene_id']}"
            if group_split.setdefault(scene, split) != split:
                raise ValueError(f"Seed/scene group occurs across splits: {scene}")
            groups[split].add(scene)
            label = data.parent / "labels" / split / (image.stem + ".txt")
            for line in label.read_text().splitlines():
                if line.strip():
                    per_class[split][names[int(float(line.split()[0]))]].add(scene)
    return dict(status="available",
                identity=("synthetic master seed + scene_id; real capture session_id + scene_id"
                          if real_records else "master seed + scene_id; conservative across renderer revisions"),
                independent_physical_scenes_verified=False,
                total_groups=len(set().union(*groups.values())),
                groups_by_class={name: len(set().union(*(per_class[s][name] for s in splits))) for name in names},
                by_split={split: dict(groups=len(groups[split]),
                                      groups_by_class={name: len(per_class[split][name]) for name in names})
                          for split in splits},
                collection_sources=[str(source["source_root"]) for _, _, source in sources],
                real_training_sources=[dict(source_root=s["source_root"], samples=s["samples"],
                                            **s["annotation_quality"])
                                       for _, _, s in sources if s.get("source_kind") == REAL_SOURCE_KIND])


def _rank(source):
    # Raw collection progress never regresses. At equal progress, a newer
    # annotation policy can legitimately exclude more unreadable sticker crops.
    return (source["samples"], source["captured_at_utc"], source["export_mtime_ns"],
            source["export"])


def _select_sources(project_root, prepared, registry, current_export, target):
    selected, rejected, failed_known = {}, [], {}
    entries = registry["collections"]
    for raw, targets in entries.items():
        if not isinstance(targets, dict):
            raise ValueError(f"Invalid collection registry entry: {raw}")
        entry = targets.get(target)
        if entry:
            source = _source(entry["export"], target)
            if source["source_root"] != raw or source["fingerprint"] != entry["fingerprint"]:
                raise ValueError(f"Registered immutable export changed: {entry['export']}")
            selected[raw] = source
    validated_exports = {source["export"] for source in selected.values()}
    known_names = {name: str((project_root / "output/datasets/mujoco" / name).resolve())
                   for name in ("live_bw", "collection")}
    known = set(known_names.values())
    # Inspect only direct prepared exports.  Never recursively discover QA,
    # final_eval, random raw directories, or previously accumulated unions.
    for directory in sorted(prepared.iterdir()):
        if not directory.is_dir() or directory.is_symlink():
            continue
        # The registry pass already validated this exact immutable export.
        # Other exports of the same collection still need discovery below.
        if str(directory.resolve()) in validated_exports:
            continue
        task_dir = _contract(target)[2]
        target_definition = directory / task_dir / "data.yaml"
        eligible = target_definition.is_file()
        # Retain the root identity even if an established snapshot's YAML is
        # damaged. The name is only a fallback for reporting failure; it never
        # authorizes importing a source whose snapshot cannot be verified.
        prefix = "handling-" if target == "handling" else ""
        raw = next((path for name, path in known_names.items()
                    if directory.name.startswith(f"{prefix}{name}-")), None)
        eligible = eligible or raw is not None
        if not (directory / "source_snapshot.yaml").is_file() and raw is None:
            continue
        try:
            snapshot = _read(directory / "source_snapshot.yaml")
            raw = str(Path(snapshot.get("source_root", ".")).resolve())
            if raw not in known:
                continue
            report = _read(directory / "export.yaml")
            if report.get("class_schema") != _contract(target)[1]:
                if eligible:
                    raise ValueError(f"Wrong {target} export schema: {directory}")
                continue
            eligible = True
            candidate = _source(directory, target)
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
            failure = f"{directory}: {exc}"
            rejected.append(failure)
            if raw in known and eligible:
                failed_known.setdefault(raw, []).append(failure)
            continue
        raw = candidate["source_root"]
        if raw in selected and selected[raw]["manifest_sha256"] != candidate["manifest_sha256"]:
            raise ValueError(f"Collection manifest changed under the same source root: {raw}")
        if raw not in selected or _rank(candidate) > _rank(selected[raw]):
            selected[raw] = candidate
    if current_export is not None:
        candidate = _source(current_export, target)
        raw = candidate["source_root"]
        previous = selected.get(raw)
        if previous and previous["manifest_sha256"] != candidate["manifest_sha256"]:
            raise ValueError(f"Collection manifest changed under the same source root: {raw}")
        # Explicit reviewed revisions may intentionally approve fewer frames.
        if previous is None or candidate.get("source_kind") == REAL_SOURCE_KIND or _rank(candidate) >= _rank(previous):
            selected[raw] = candidate
    missing_known = sorted(set(failed_known) - set(selected))
    if missing_known:
        failures = [failure for raw in missing_known for failure in failed_known[raw]]
        raise ValueError("Known collection has no valid prepared export; refusing to shrink accumulated data: "
                         + "; ".join(failures))
    if not selected:
        raise ValueError(f"No authorized prepared {target} collection exports. " + "; ".join(rejected[-3:]))
    return [selected[key] for key in sorted(selected)], rejected


def _link_file(source, destination):
    try:
        os.link(source, destination)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        shutil.copyfile(source, destination)


def _promote(link, target):
    if link.exists() and not link.is_symlink():
        raise FileExistsError(f"Preserving existing non-symlink dataset path: {link}")
    temporary = link.with_name(f".{link.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.symlink_to(os.path.relpath(target, link.parent), target_is_directory=True)
        os.replace(temporary, link)
    finally:
        temporary.unlink(missing_ok=True)


def relocate_registered(project_root, previous_root):
    """Re-publish moved registered exports without editing historical files.

    Only the explicit previous project prefix is remapped. Raw manifests,
    shard receipts, archives, image/label bytes and their splits stay intact.
    Normal readers continue requiring data.yaml to name its exact directory.
    """
    from .dataset import manifest_id, read_manifest

    project_root = Path(project_root).resolve(strict=True)
    previous_root = Path(previous_root)
    if not previous_root.is_absolute() or previous_root.resolve() == project_root:
        raise ValueError("Relocation needs a distinct absolute previous project root")
    previous_root = previous_root.resolve()
    datasets = project_root / "output/datasets"
    registry_path = datasets / "collections.yaml"
    prepared = datasets / "prepared"
    relocated, verified_raw = [], set()
    with _lock(datasets):
        registry = _read(registry_path)
        if registry.get("format") != REGISTRY_FORMAT or not isinstance(registry.get("collections"), dict):
            raise ValueError(f"Unknown collection registry format: {registry_path}")
        original_registry_sha = file_hash(registry_path)
        original_links = {name: os.readlink(datasets / name) for name in ("current", "handling_current")
                          if (datasets / name).is_symlink()}
        updated = dict(format=REGISTRY_FORMAT, collections={})
        for raw, targets in registry["collections"].items():
            raw_path = Path(raw)
            if raw_path.is_relative_to(project_root):
                for target, entry in targets.items():
                    source = _source(entry["export"], target)
                    if source["source_root"] != raw or source["fingerprint"] != entry["fingerprint"]:
                        raise ValueError(f"Registered immutable export changed: {entry['export']}")
                    updated["collections"].setdefault(raw, {})[target] = _summary(source)
                continue
            new_raw = project_root / raw_path.relative_to(previous_root)
            new_raw.resolve(strict=True)
            for target, entry in targets.items():
                old_directory = Path(entry["export"])
                directory = project_root / old_directory.relative_to(previous_root)
                if directory.parent != prepared or not directory.is_dir():
                    raise ValueError(f"Expected a moved direct prepared export: {directory}")
                source = _source(directory, target, previous_directory=old_directory)
                if source["source_root"] != raw or source["fingerprint"] != entry["fingerprint"]:
                    raise ValueError(f"Registered immutable export changed: {directory}")
                snapshot = _read(directory / "source_snapshot.yaml")
                raw_identity = (str(new_raw), snapshot["manifest_file_sha256"], snapshot["samples"])
                if raw_identity not in verified_raw:
                    if source.get("source_kind") == REAL_SOURCE_KIND:
                        for record in snapshot["raw_files"]:
                            original = _real_file(new_raw, record["path"])
                            if file_hash(original) != record["sha256"]:
                                raise ValueError(f"Moved real capture/annotation differs: {original}")
                        _progress(f"{new_raw.name}: 실물 원본·주석·mask SHA256 {len(snapshot['raw_files'])}개 일치")
                    else:
                        manifest = read_manifest(new_raw)
                        if (dict(manifest) != snapshot["manifest"]
                                or manifest_id(manifest) != snapshot["manifest_sha256"]
                                or file_hash(new_raw / snapshot["manifest_path"]) != snapshot["manifest_file_sha256"]):
                            raise ValueError(f"Moved raw manifest differs from source snapshot: {new_raw}")
                        for record in snapshot["shards"]:
                            archive = new_raw / record["archive"]
                            if (archive.stat().st_size != record["bytes"] or file_hash(archive) != record["sha256"]
                                    or file_hash(new_raw / record["receipt_path"]) != record["receipt_file_sha256"]):
                                raise ValueError(f"Moved raw shard or receipt differs from source snapshot: {archive}")
                        _progress(f"{new_raw.name}: 원본 shard·receipt SHA256 {len(snapshot['shards'])}개 일치")
                    verified_raw.add(raw_identity)
                identity = sha256(yaml_bytes(dict(original=entry, project_root=str(project_root)))).hexdigest()
                destination = prepared / f"{target}-{new_raw.name}-relocated-{identity[:20]}"
                if not destination.exists():
                    staging = Path(tempfile.mkdtemp(prefix=".relocated-", dir=prepared))
                    try:
                        for path in sorted(directory.rglob("*")):
                            relative = path.relative_to(directory)
                            output = staging / relative
                            if path.is_symlink():
                                raise ValueError(f"Unexpected symlink in immutable export: {path}")
                            if path.is_dir():
                                output.mkdir(parents=True, exist_ok=True)
                            elif relative.as_posix() not in ("export.yaml", "source_snapshot.yaml"):
                                output.parent.mkdir(parents=True, exist_ok=True)
                                if path.name == "data.yaml":
                                    definition = _read(path)
                                    if Path(definition.get("path", "")) != old_directory / relative.parent:
                                        raise ValueError(f"Moved data.yaml has an unexpected path: {path}")
                                    definition["path"] = str(destination / relative.parent)
                                    atomic_yaml(output, definition)
                                else:
                                    _link_file(path, output)
                        snapshot["source_root"] = str(new_raw)
                        atomic_yaml(staging / "source_snapshot.yaml", snapshot)
                        report = _read(directory / "export.yaml")
                        report["source_snapshot_sha256"] = file_hash(staging / "source_snapshot.yaml")
                        base = staging / _contract(target)[2]
                        digest = sha256((base / "data.yaml").read_bytes())
                        for record in source["records"]:
                            digest.update(yaml_bytes([record["relative"], record["image_sha256"], record["label_sha256"]]))
                        report["dataset_content_sha256"] = digest.hexdigest()
                        report["relocation"] = dict(previous_export=str(old_directory), previous_source_root=raw,
                                                   previous_fingerprint=entry["fingerprint"],
                                                   relocated_at_utc=datetime.now(timezone.utc).isoformat())
                        atomic_yaml(staging / "export.yaml", report)
                        os.rename(staging, destination)
                    finally:
                        if staging.exists():
                            shutil.rmtree(staging)
                published = _source(destination, target)
                if (published["source_root"] != str(new_raw) or published["counts"] != source["counts"]
                        or file_hash(directory / "export.yaml") != source["fingerprint"]["export_sha256"]
                        or file_hash(directory / "source_snapshot.yaml") != source["fingerprint"]["source_snapshot_sha256"]
                        or [(r["split"], r["relative"], r["image_sha256"], r["label_sha256"])
                            for r in published["records"]] !=
                           [(r["split"], r["relative"], r["image_sha256"], r["label_sha256"])
                            for r in source["records"]]):
                    raise ValueError(f"Relocated export changed source bytes or splits: {destination}")
                updated["collections"].setdefault(str(new_raw), {})[target] = _summary(published)
                relocated.append(dict(target=target, previous_export=str(old_directory), export=str(destination),
                                      previous_fingerprint=source["fingerprint"], fingerprint=published["fingerprint"],
                                      counts=published["counts"], image_label_bytes_and_splits_preserved=True))
        atomic_yaml(registry_path, updated)
    results = {target: prepare_accumulated(project_root, target=target)
               for target in ("shape", "handling")
               if any(target in targets for targets in updated["collections"].values())}
    return dict(status="complete", previous_root=str(previous_root), project_root=str(project_root),
                original_registry_sha256=original_registry_sha, original_links=original_links,
                relocated_exports=relocated, verified_raw_snapshots=len(verified_raw), prepared=results)


def prepare_accumulated(project_root, current_export=None, *, target="shape"):
    """Publish an immutable union of registered collections, then select it.

    ``current_export`` is the directory containing a completed per-collection
    export.yaml.  It authorizes that collection only; raw collections are never
    rendered or exported here.  Calling without it refreshes registered sources
    and bootstraps the two historical collection exports if present.
    """
    project_root = Path(project_root).resolve(strict=True)
    names, schema, task_dir, current_name = _contract(target)
    datasets = project_root / "output/datasets"
    prepared = datasets / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)
    with _lock(datasets):
        registry_path = datasets / "collections.yaml"
        registry = _read(registry_path) if registry_path.exists() else dict(format=REGISTRY_FORMAT, collections={})
        if registry.get("format") != REGISTRY_FORMAT or not isinstance(registry.get("collections"), dict):
            raise ValueError(f"Unknown collection registry format: {registry_path}")
        sources, rejected = _select_sources(project_root, prepared, registry, current_export, target)
        included = [_summary(source) for source in sources]
        identity = sha256(yaml_bytes(dict(policy=UNION_POLICY, target=target, sources=included))).hexdigest()
        destination = prepared / f"accumulated-{target}-{identity[:20]}"
        selected, pixels, scene_splits = [], {}, {}
        duplicates, duplicates_by_source = 0, Counter()
        for source in sources:
            prefix = sha256(source["source_root"].encode()).hexdigest()[:12]
            for record in source["records"]:
                scene = record["scene"]
                previous_split = scene_splits.setdefault(scene, record["split"])
                if previous_split != record["split"]:
                    raise ValueError(f"Seed/scene group occurs across splits: {scene}")
                previous = pixels.get(record["rgb_sha256"])
                if previous is not None:
                    if previous["annotation_sha256"] != record["annotation_sha256"]:
                        raise ValueError(f"Identical RGB has conflicting annotations: {previous['image']} and {record['image']}")
                    if previous["split"] != record["split"]:
                        raise ValueError(f"Identical RGB occurs across splits: {previous['image']} and {record['image']}")
                    duplicates += 1
                    duplicates_by_source[source["source_root"]] += 1
                    continue
                pixels[record["rgb_sha256"]] = record
                selected.append((prefix, record))
        if not selected:
            raise ValueError("Accumulated dataset contains no images")
        counts = {split: dict(images=0, instances=0, instances_by_class=dict.fromkeys(names, 0)) for split in SPLITS}
        for _, record in selected:
            count = counts[record["split"]]
            count["images"] += 1
            count["instances"] += sum(record["instances_by_class"].values())
            for name, number in record["instances_by_class"].items():
                count["instances_by_class"][name] += number
        if destination.exists():
            report = _read(destination / "export.yaml")
            inspected = _inspect_data(destination, target)
            _verify_counts(report, inspected, destination)
            if (report.get("union_sha256") != identity or inspected["counts"] != counts
                    or report.get("dataset_content_sha256") != inspected["content_sha256"]
                    or file_hash(destination / "source_snapshot.yaml") != report.get("source_snapshot_sha256")):
                raise ValueError(f"Accumulated immutable dataset changed: {destination}")
        else:
            staging = Path(tempfile.mkdtemp(prefix=".accumulated-", dir=prepared))
            try:
                base = staging / task_dir if task_dir else staging
                for split in SPLITS:
                    (base / "images" / split).mkdir(parents=True)
                    (base / "labels" / split).mkdir(parents=True)
                final_base = destination / task_dir if task_dir else destination
                definition = dict(path=str(final_base), names=list(names), **{s: f"images/{s}" for s in SPLITS})
                if any(s.get("source_kind") == REAL_SOURCE_KIND for s in sources):
                    definition["training"] = dict(domains=["synthetic", "real"],
                        real_ai_reviewed_images=sum(s["counts"]["train"]["images"] for s in sources
                                                    if s.get("source_kind") == REAL_SOURCE_KIND))
                    definition["evaluation"] = dict(domain="synthetic", annotation_status="simulator_ground_truth",
                                                    split_unit="master seed + scene_id")
                atomic_yaml(base / "data.yaml", definition)
                for prefix, record in selected:
                    image_name = f"{prefix}-{record['image'].name}"
                    label_name = f"{prefix}-{record['label'].name}"
                    _link_file(record["image"], base / "images" / record["split"] / image_name)
                    _link_file(record["label"], base / "labels" / record["split"] / label_name)
                snapshot = dict(format="robot1-accumulated-source-snapshot-v1", policy=UNION_POLICY,
                                target=target, union_sha256=identity, sources=included,
                                split_policy="preserve every original split; reject shared RGB or seed/scene group crossing splits",
                                duplicates=duplicates, duplicates_by_source=dict(duplicates_by_source),
                                unique_scenes=len(scene_splits),
                                scene_identity=("synthetic master seed + scene_id; real capture session_id + scene_id"
                                                if any(s.get("source_kind") == REAL_SOURCE_KIND for s in sources)
                                                else "master seed + scene_id; conservative across renderer revisions"))
                atomic_yaml(staging / "source_snapshot.yaml", snapshot)
                # data.yaml names the final path, so inspect content only after
                # atomic publication.  Input hashes are rechecked before that.
                for source in sources:
                    for record in source["records"]:
                        if file_hash(record["image"]) != record["image_sha256"] or file_hash(record["label"]) != record["label_sha256"]:
                            raise ValueError(f"Source export changed while accumulating: {record['image']}")
                    if (file_hash(Path(source["export"]) / "export.yaml") != source["fingerprint"]["export_sha256"]
                            or file_hash(Path(source["export"]) / "source_snapshot.yaml") != source["fingerprint"]["source_snapshot_sha256"]):
                        raise ValueError(f"Source metadata changed while accumulating: {source['export']}")
                    if (source["fingerprint"]["provenance_sha256"] is not None
                            and file_hash(Path(source["export"]) / "provenance.yaml") != source["fingerprint"]["provenance_sha256"]):
                        raise ValueError(f"Source handling provenance changed while accumulating: {source['export']}")
                report = dict(export_version=UNION_POLICY, class_schema=schema, class_names=list(names),
                              task="segment" if target == "shape" else "detect", union_sha256=identity,
                              counts={s: counts[s]["images"] for s in SPLITS},
                              instances=sum(v["instances"] for v in counts.values()),
                              instances_by_class_by_split={s: counts[s]["instances_by_class"] for s in SPLITS},
                              included_sources=included, duplicates=duplicates,
                              duplicates_by_source=dict(duplicates_by_source), unique_scenes=len(scene_splits),
                              source_snapshot_file="source_snapshot.yaml",
                              source_snapshot_sha256=file_hash(staging / "source_snapshot.yaml"),
                              created_at_utc=datetime.now(timezone.utc).isoformat())
                # Compute the same inventory digest while data.yaml still
                # refers to the destination, without relaxing reader validation.
                digest = sha256((base / "data.yaml").read_bytes())
                for split in SPLITS:
                    for image in sorted((base / "images" / split).iterdir()):
                        label = base / "labels" / split / (image.stem + ".txt")
                        digest.update(yaml_bytes([image.relative_to(base).as_posix(), file_hash(image), file_hash(label)]))
                report["dataset_content_sha256"] = digest.hexdigest()
                atomic_yaml(staging / "export.yaml", report)
                os.rename(staging, destination)
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
        for source in sources:
            registry["collections"].setdefault(source["source_root"], {})[target] = _summary(source)
        atomic_yaml(registry_path, registry)
        ready = all(counts[split]["images"] and counts[split]["instances"] for split in ("train", "val"))
        if ready:
            _promote(datasets / current_name, destination)
        result = dict(promoted=bool(ready), data=str((destination / task_dir / "data.yaml").resolve()),
                      prepared=str(destination), counts=counts, included_sources=included,
                      duplicates=duplicates, unique_scenes=len(scene_splits))
        if rejected:
            result["rejected_bootstrap_exports"] = rejected
        if not ready:
            result["reason"] = "Accumulated data needs images and labelled instances in train and val; previous selection retained"
        return result


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    relocate = commands.add_parser("relocate", help="re-publish moved registered exports and accumulated selections")
    relocate.add_argument("--project-root", type=Path, required=True)
    relocate.add_argument("--from-root", type=Path, required=True)
    relocate.add_argument("--report", type=Path, help="save the migration result as YAML")
    args = parser.parse_args()
    result = relocate_registered(args.project_root, args.from_root)
    if args.report:
        atomic_yaml(args.report, result)
    print(yaml_bytes(result).decode("utf-8"), end="")


if __name__ == "__main__":
    main()
