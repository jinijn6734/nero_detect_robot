"""Build, review, combine and audit the 15-class full-RGB sticker dataset.

Uses the existing immutable MuJoCo shards, RGB capture manifests and YOLO loader.
No command in this module starts training or modifies shape/handling datasets.
"""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import math
import os
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np

from .dataset import (atomic_bytes, atomic_yaml, file_hash, iter_samples, manifest_id,
                      png_bytes, read_manifest, read_metadata, scan, yaml_bytes)
from .label_stickers import LABEL_CLASSES, LABEL_SCHEMA
from .paths import resource_path, resource_root

SPLITS = ("train", "val", "test")


def _config(path):
    config = read_metadata(path)
    if config.get("schema") != "robot1-label15-build-v1":
        raise ValueError("Unsupported label build configuration")
    return config


def _resolve(root, value):
    path = Path(value).expanduser()
    return (root / path if not path.is_absolute() else path).resolve()


def _pixels(image):
    return sha256(str(image.shape).encode()+image[:, :, ::-1].tobytes()).hexdigest()


def _new_output(path):
    path = Path(path).absolute()
    path.mkdir(parents=True, exist_ok=False)
    for split in SPLITS:
        (path / "images" / split).mkdir(parents=True)
        (path / "labels" / split).mkdir(parents=True)
    return path


def _label_text(instances, width, height):
    lines = []
    for item in instances:
        class_id = item["class_id"]
        if type(class_id) is not int or not 0 <= class_id < 15 or item["class_name"] != LABEL_CLASSES[class_id]:
            raise ValueError("Wrong sticker class ID/name")
        box = np.asarray(item["bbox_xyxy"], dtype=float)
        if (box.shape != (4,) or not np.isfinite(box).all() or np.any(box[:2] < 0)
                or np.any(box[2:] > [width, height]) or np.any(box[2:] <= box[:2])):
            raise ValueError("Sticker bbox is empty or outside original RGB")
        x0, y0, x1, y1 = box
        lines.append(f"{class_id} {(x0+x1)/2/width:.9f} {(y0+y1)/2/height:.9f} {(x1-x0)/width:.9f} {(y1-y0)/height:.9f}")
    return ("\n".join(lines)+( "\n" if lines else "")).encode()


def _store(out, name, bgr, instances, record, *, original=None):
    split = record["split"]
    if split not in SPLITS:
        raise ValueError("Invalid split")
    image, label = Path("images") / split / (name+".png"), Path("labels") / split / (name+".txt")
    payload = original if original is not None else png_bytes(bgr)
    atomic_bytes(out / image, payload)
    atomic_bytes(out / label, _label_text(instances, bgr.shape[1], bgr.shape[0]))
    return {**record, "image": image.as_posix(), "label": label.as_posix(),
            "width": bgr.shape[1], "height": bgr.shape[0], "instances": instances,
            "image_sha256": file_hash(out / image), "label_sha256": file_hash(out / label),
            "decoded_rgb_sha256": _pixels(bgr)}


def _finish(out, records, **metadata):
    report = dict(schema=LABEL_SCHEMA, created_at_utc=datetime.now(timezone.utc).isoformat(),
                  task="detect", classes=list(LABEL_CLASSES), input="original_full_RGB",
                  bbox_policy="tight_visible_sticker_pixels_exclusive_xyxy", records=records, **metadata)
    atomic_yaml(out / "export.yaml", report)
    definition = dict(path=str(out.resolve()), train="images/train", val="images/val", test="images/test",
                      nc=15, names=dict(enumerate(LABEL_CLASSES)))
    for source in ("Simulation", "Real"):
        for split in SPLITS:
            chosen = [str(out / r["image"]) for r in records if r["source"] == source and r["split"] == split]
            if chosen:
                relative = f"{source.lower()}-{split}.txt"
                atomic_bytes(out / relative, ("\n".join(chosen)+"\n").encode())
                definition[f"{source.lower()}_{split}"] = relative
    atomic_yaml(out / "data.yaml", definition)
    return report


def generate(args):
    """Run the existing generator with an opt-in effective scene, never train."""
    from .dataset import generate as existing_generate, generation_parser
    from .camera import load_camera
    config = _config(args.config)
    root = args.project_root.resolve(strict=True)
    camera = load_camera(args.camera, allow_example=args.allow_example)
    experimental = getattr(args, "experimental", False)
    if experimental and args.count > config["quality"]["experimental_max_images"]:
        raise ValueError("Experimental generation exceeds the configured finite image budget")
    if args.count > 120 and not experimental:
        quality = config["quality"]
        evidence = quality.get("reviewed_prototype")
        if (not quality["bulk_generation_approved"] or not evidence
                or not _resolve(root, evidence).is_file()):
            raise ValueError("Bulk generation needs a reviewed prototype report in config/label_dataset.yaml")
        reviewed = read_metadata(_resolve(root, evidence))
        if reviewed.get("schema") != LABEL_SCHEMA or reviewed.get("bulk_ready") is not True:
            raise ValueError("Prototype report has not passed the real/simulation comparison gate")
        verify_dataset(_resolve(root, evidence).parent / "data.yaml", require_training=True)
        if quality["require_measured_camera_for_bulk"] and camera.get("source") != "device":
            raise ValueError("Bulk generation needs the actual D435/D435i camera profile")
    texture_dir = _resolve(root, config["texture_dir"])
    textures = read_metadata(texture_dir / "textures.yaml")
    if len(textures.get("textures", [])) != 15:
        raise ValueError("Extract and review the 15 original PDF textures first")
    for item in textures["textures"]:
        if file_hash(texture_dir / (item["class_name"]+".png")) != item["sha256"]:
            raise ValueError("Sticker texture changed since PDF extraction")
    scene = read_metadata(_resolve(root, config["scene"]))
    for key, value in config["scene_overrides"].items():
        scene[key] = {**scene[key], **deepcopy(value)} if isinstance(value, dict) and isinstance(scene.get(key), dict) else deepcopy(value)
    scene["label_dataset"] = {**deepcopy(config["label_dataset"]), "texture_dir": str(texture_dir)}
    variants = config["variants"]
    if getattr(args, "view_role", None) == "inspection_side":
        scene["label_dataset"].update(config["inspection_side"], view_role="inspection_side")
        scene.update(min_objects=0, max_objects=1, object_center_roi_size_m=[.03, .03],
                     mount_status="synthetic_inspection_side_unmeasured")
        variants = 1  # One independent placement per side view.
    scene["label_dataset"]["generation_scope"] = "experimental" if experimental else "prototype_or_reviewed_bulk"
    # A temporary effective scene is an argument to the established generator;
    # the immutable manifest stores its full values, not this temporary path.
    with tempfile.TemporaryDirectory(prefix="robot1-label-build-") as temp:
        effective = Path(temp) / "scene.yaml"
        atomic_yaml(effective, scene)
        command = ["--camera", str(args.camera.resolve()), "--scene", str(effective),
                   "--out", str(args.out), "--count", str(args.count), "--workers", "1",
                   "--seed", str(args.seed if getattr(args, "seed", None) is not None else config["seed"]), "--variants", str(variants),
                   "--shard-size", "20", "--verify-existing"]
        if args.allow_example:
            command.append("--allow-example")
        return existing_generate(generation_parser().parse_args(command))


def export_simulation(args):
    data = args.data.resolve(strict=True)
    manifest = read_manifest(data)
    if not manifest["scene"].get("label_dataset"):
        raise ValueError("Use a native label15 collection; legacy crop exports are preserved")
    shards = scan(data, manifest, deep=True)
    if not shards:
        raise ValueError("No committed simulation samples; finish or resume generation before export")
    out = _new_output(args.out)
    records, held, excluded = [], [], []
    for rgb, depth, mask, meta in iter_samples(data, records=shards, manifest=manifest):
        if meta.get("label_schema") != LABEL_SCHEMA:
            raise ValueError("Wrong sample label schema")
        if getattr(args, "train_only", False) and meta["split"] != "train":
            excluded.append(dict(sample_id=meta["sample_id"], split=meta["split"],
                                 reason="preserved_in_source_for_separate_evaluation"))
            continue
        labels = [obj["label_sticker"] for obj in meta["objects"] if obj.get("label_sticker")]
        if meta.get("label_frame_complete") is not True:
            held.append(dict(sample_id=meta["sample_id"], reason="incomplete_visible_sticker_annotations"))
            continue
        instances = []
        for obj in meta["objects"]:
            item = obj.get("label_sticker")
            if item and item["status"] == "annotated":
                instances.append({**item, "object_shape_id": obj["asset_id"], "body_color": obj.get("body_color")})
        name = f"sim-{manifest_id(manifest)[:12]}-{meta['sample_id']:09d}"
        record = dict(source="Simulation", split=meta["split"],
            group_id=f"sim:{manifest['seed']}:{meta['scene_id']}", scene_id=meta["scene_id"],
            session_id=None, sample_id=meta["sample_id"], variant_id=meta["variant_id"],
            camera=manifest["camera"], conditions=dict(camera=meta["label_camera"],
                exposure_gain=meta["exposure_gain"], lighting=meta.get("lighting"),
                rgb_augmentation=meta.get("rgb_augmentation")),
            annotation_source="native_MuJoCo_geom_ID", annotation_complete=True,
            visible_stickers=len(instances), hidden_stickers=sum(x["status"] == "not_visible" for x in labels),
            negative_reason=("empty_worktable" if not meta["objects"] else "no_visible_sticker") if not instances else None)
        records.append(_store(out, name, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), instances, record))
    result = _finish(out, records, kind="simulation", original_collection=str(data),
        manifest_sha256=manifest_id(manifest), source_shards={str(p): file_hash(p) for _, _, p in shards},
        held_frames=held, excluded=excluded, camera_measured=manifest["camera"].get("source") == "device",
        training_ready=False, status="prototype_awaiting_real_data_and_review")
    return result


def init_real(args):
    """A candidate worksheet contains NO inferred labels or confirmed negatives."""
    from .real_handling import _source
    capture = args.capture.resolve(strict=True)
    manifest, images, digest = _source(capture)
    path = args.out or capture / "label_annotations.yaml"
    if path.exists():
        raise FileExistsError(path)
    report = dict(schema=LABEL_SCHEMA, source_capture=str(capture), source_manifest_sha256=digest,
                  session_id=manifest["session_id"], acquisition_group=args.group or manifest.get("acquisition_group") or manifest["session_id"],
                  split=args.split or manifest["split"], source_capture_planned_split=manifest["split"],
                  split_reason="whole session assigned before label15 training",
                  camera=manifest.get("camera"), camera_status=manifest.get("camera_status", "not_recorded"),
                  view_role=manifest.get("view_role", "unconfirmed"),
                  capture_conditions="not_recorded", annotation_source="manual_review",
                  reviewer=None, frames=[dict(image=name, png_sha256=r["png_sha256"],
                    status="held", review_verified=False, instances=[], reason="not_reviewed") for name, r in images.items()])
    atomic_yaml(path, report)
    return dict(path=str(path), images=len(images), status="awaiting_complete_frame_review")


def annotate_real(args):
    """Use the existing original-pixel ROI picker; review every visible sticker."""
    from .real_handling import _source, _image, _select
    path = args.annotations.resolve(strict=True)
    document = read_metadata(path)
    capture = Path(document["source_capture"])
    manifest, images, digest = _source(capture)
    if digest != document["source_manifest_sha256"]:
        raise ValueError("Capture changed")
    if args.check:
        return dict(status="checked", frames=len(document["frames"]),
                    reviewed=sum(f["review_verified"] for f in document["frames"]))
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise RuntimeError("Run annotation in the desktop terminal; --check needs no display")
    document["reviewer"] = args.reviewer
    print("Select every visible sticker in the FULL frame. IDs 0..14:", dict(enumerate(LABEL_CLASSES)), flush=True)
    try:
        for frame in document["frames"]:
            if frame["review_verified"]:
                continue
            bgr = _image(capture / frame["image"], images[frame["image"]])
            cv2.imshow("Label15 full RGB review", bgr); cv2.waitKey(1)
            answer = input(f"{frame['image']} : enter=annotate, e=confirmed empty, h=hold, q=quit: ").strip().lower()
            if answer == "q":
                break
            if answer == "h":
                frame.update(status="held", reason="unreadable_or_incomplete", review_verified=False)
            elif answer == "e":
                frame.update(status="confirmed_empty", reason="all_visible_pixels_checked_no_sticker",
                             instances=[], review_verified=True)
            elif not answer:
                instances = []
                while True:
                    box = _select("Sticker only | Enter accept | Esc finished", bgr)
                    if not box:
                        break
                    index = int(input("Verified sticker class ID 0..14: "))
                    if not 0 <= index < 15:
                        raise ValueError("Class ID must be 0..14")
                    instances.append(dict(class_id=index, class_name=LABEL_CLASSES[index],
                                          bbox_xyxy=list(box), object_shape_id=None))
                verified = input("All visible stickers annotated with correct original types? type yes: ").strip() == "yes"
                frame.update(status="complete" if instances and verified else "held", instances=instances,
                             review_verified=bool(instances and verified), reason="full_frame_manual_review")
            atomic_yaml(path, document)
    finally:
        cv2.destroyAllWindows()
    return dict(path=str(path), status="review_saved")


def export_real(args):
    from .real_handling import _source, _image
    out = _new_output(args.out)
    records, held, sources = [], [], {}
    for path in args.annotations:
        document = read_metadata(path)
        if (document.get("schema") != LABEL_SCHEMA or document.get("split") not in SPLITS
                or not document.get("acquisition_group") or not document.get("reviewer")
                or document.get("annotation_source") not in ("manual_review", "AI_visually_verified")):
            raise ValueError(f"Missing full-frame class, group, split or review provenance: {path}")
        capture = Path(document["source_capture"]).resolve(strict=True)
        manifest, images, digest = _source(capture)
        if digest != document["source_manifest_sha256"] or manifest["session_id"] != document["session_id"]:
            raise ValueError("Capture identity changed since annotation")
        if len({f["image"] for f in document["frames"]}) != len(document["frames"]):
            raise ValueError("Duplicate annotation frame")
        sources[str(path.resolve())] = file_hash(path)
        for frame in document["frames"]:
            if frame["image"] not in images or frame["png_sha256"] != images[frame["image"]]["png_sha256"]:
                raise ValueError("Annotation/source RGB disagreement")
            if frame["status"] == "held" or frame.get("review_verified") is not True:
                held.append(dict(session_id=document["session_id"], image=frame["image"], reason=frame.get("reason")))
                continue
            if frame["status"] not in ("complete", "confirmed_empty"):
                raise ValueError("Unrecognized full-frame status")
            instances = frame["instances"]
            if bool(instances) != (frame["status"] == "complete"):
                raise ValueError("Confirmed empty/complete status disagrees with annotations")
            bgr = _image(capture / frame["image"], images[frame["image"]])
            record = dict(source="Real", split=document["split"], group_id="real:"+document["acquisition_group"],
                session_id=document["session_id"], scene_id=images[frame["image"]]["scene_id"],
                camera=document.get("camera"), camera_status=document.get("camera_status"),
                conditions=dict(view_role=document["view_role"], capture_conditions=document["capture_conditions"]),
                annotation_source=document["annotation_source"], reviewer=document["reviewer"],
                annotation_complete=True, human_verified=document["annotation_source"] == "manual_review",
                original_image=str(capture / frame["image"]), original_sha256=frame["png_sha256"],
                negative_reason="confirmed_empty" if not instances else None)
            records.append(_store(out, Path(frame["image"]).stem, bgr, instances, record,
                                  original=(capture / frame["image"]).read_bytes()))
    return _finish(out, records, kind="real", annotation_files_sha256=sources,
                   held_frames=held, status="reviewed_real_source", training_ready=False)


def verify_dataset(data, *, require_training=False, relocated_datasets=None):
    """Verify all bytes, exact class/bbox labels, full-frame/group/session integrity."""
    from .learning import read_yaml

    def recorded_path(value):
        path = Path(value)
        if relocated_datasets is None:
            return path
        # Read archived donor metadata in place. Only the old dataset root may change.
        old_root, local_root = relocated_datasets
        relative = path.relative_to(old_root)
        if require_training or ".." in relative.parts:
            raise ValueError("Dataset relocation is restricted to archived training evidence")
        local = (local_root / relative).resolve(strict=True)
        if not local.is_relative_to(local_root):
            raise ValueError("Archived dataset path escapes the local dataset root")
        return local

    base = Path(data).resolve(strict=True).parent
    definition = read_metadata(base / "data.yaml")
    report = read_yaml(base / "export.yaml")
    names = definition["names"]
    if isinstance(names, dict):
        names = [names[i] for i in range(len(names))]
    if report.get("schema") != LABEL_SCHEMA or names != list(LABEL_CLASSES) or definition.get("nc") != 15:
        raise ValueError("Expected exactly label_N1..N5/H1..H5/F1..F5")
    if recorded_path(definition["path"]).resolve() != base:
        raise ValueError("Dataset path differs from immutable export")
    groups, sessions, pixels, files = {}, {}, {}, set()
    counts = {source: {split: Counter() for split in SPLITS} for source in ("Simulation", "Real")}
    for r in report["records"]:
        split, source = r["split"], r["source"]
        if split not in SPLITS or source not in counts or r.get("annotation_complete") is not True:
            raise ValueError("Unverified frame or invalid domain/split")
        image, label = base / r["image"], base / r["label"]
        if image.resolve().parent != base / "images" / split or label.resolve().parent != base / "labels" / split:
            raise ValueError("Image/label escaped its split")
        if (file_hash(image), file_hash(label)) != (r["image_sha256"], r["label_sha256"]):
            raise ValueError("Dataset image or annotation changed")
        bgr = cv2.imread(str(image))
        if bgr is None or bgr.shape != (r["height"], r["width"], 3) or _pixels(bgr) != r["decoded_rgb_sha256"]:
            raise ValueError("Wrong RGB grid or decoded hash")
        camera = r.get("camera")
        if camera is not None:
            from .camera import validate_camera
            validate_camera(camera, allow_example=source == "Simulation")
            native = camera.get("raw_color", camera) if source == "Real" else camera
            if (native["width"], native["height"]) != (r["width"], r["height"]):
                raise ValueError("Camera intrinsics resolution differs from the source RGB")
        if label.read_bytes() != _label_text(r["instances"], r["width"], r["height"]):
            raise ValueError("YOLO TXT does not match sticker annotation metadata")
        for key, mapping in ((r["group_id"], groups), (r.get("session_id"), sessions)):
            if key is not None and mapping.setdefault(key, split) != split:
                raise ValueError(f"Group/session crosses dataset splits: {key}")
        pixel = r["decoded_rgb_sha256"]
        if pixel in pixels:
            raise ValueError("Duplicate decoded RGB in prepared dataset")
        pixels[pixel] = split
        files.update((image.relative_to(base).as_posix(), label.relative_to(base).as_posix()))
        counts[source][split].update(images=1, instances=len(r["instances"]), negatives=int(not r["instances"]))
        for obj in r["instances"]:
            counts[source][split][obj["class_name"]] += 1
        if source == "Real" and file_hash(recorded_path(r["original_image"])) != r["original_sha256"]:
            raise ValueError("Original real source changed")
    actual = {p.relative_to(base).as_posix() for folder in ("images", "labels") for p in (base / folder).rglob("*") if p.is_file()}
    if actual != files:
        raise ValueError("Untracked image/label or missing file in immutable dataset")
    for path, digest in report.get("annotation_files_sha256", {}).items():
        if file_hash(recorded_path(path)) != digest:
            raise ValueError("Source annotation revision changed; build a new snapshot")
    for path, digest in report.get("render_inputs_sha256", {}).items():
        if file_hash(recorded_path(path)) != digest:
            raise ValueError("Camera background, profile or render asset changed")
    for path, digest in report.get("source_exports_sha256", {}).items():
        export = recorded_path(path)
        if file_hash(export) != digest:
            raise ValueError("A source export changed since dataset integration")
        verify_dataset(export.parent / "data.yaml", relocated_datasets=relocated_datasets)
    counts = {source: {split: dict(c) for split, c in domains.items()} for source, domains in counts.items()}
    if require_training:
        approval = read_metadata(base / "quality.yaml")
        failures = _readiness(report, counts)
        if (failures or approval.get("review_status") != "approved"
                or approval.get("export_sha256") != file_hash(base / "export.yaml")
                or approval.get("training_ready") is not True):
            raise ValueError(f"Dataset quality gate is pending: {failures or ['prototype review approval']}")
    return report, counts


def _readiness(report, counts):
    failures = []
    for source, splits in (("Simulation", ("train", "val")), ("Real", SPLITS)):
        for split in splits:
            missing = [name for name in LABEL_CLASSES if not counts[source][split].get(name, 0)]
            if missing:
                failures.append(f"{source}/{split}: missing {','.join(missing)}")
    if any((r.get("camera") or {}).get("source") != "device" for r in report["records"]):
        failures.append("actual camera intrinsics/identity not recorded for every source")
    if any(r["source"] == "Simulation" and r["split"] == "test" for r in report["records"]):
        failures.append("final test must contain real acquisition groups only")
    return failures


def experimental_training_inputs(data):
    """Research permission never converts missing real evaluation into approval."""
    report, counts = verify_dataset(data)
    quality = read_metadata(Path(data).resolve().parent / "quality.yaml")
    if (quality.get("export_sha256") != file_hash(Path(data).resolve().parent / "export.yaml")
            or not quality.get("loader", {}).get("executed")):
        raise ValueError("Run fresh QA with --loader before experimental training")
    for split in ("train", "val"):
        absent = [name for name in LABEL_CLASSES if not counts["Simulation"][split].get(name, 0)]
        if absent:
            raise ValueError(f"Experimental {split} needs synthetic examples of all 15 classes: {absent}")
    if not counts["Real"]["train"].get("images", 0):
        raise ValueError("Mixed experimental training requires reviewed real train frames")
    if quality.get("near_duplicate_candidates"):
        raise ValueError("Resolve cross-split near-duplicate candidates before experimental training")
    return report, counts


def approve(args):
    """Operator review is the last data gate; this command still never trains."""
    report, counts = verify_dataset(args.data)
    base = args.data.resolve().parent
    quality = read_metadata(base / "quality.yaml")
    if quality.get("export_sha256") != file_hash(base / "export.yaml"):
        raise ValueError("QA belongs to an older export revision; rerun qa --loader")
    failures = _readiness(report, counts)
    if failures:
        raise ValueError("Cannot approve incomplete data: " + "; ".join(failures))
    if not args.accept_domain_differences or not args.reviewed_contact_sheets:
        raise ValueError("Review source textures, contact sheets and Sim/Real statistics before approval")
    if quality.get("near_duplicate_candidates") and not args.reviewed_near_duplicates:
        raise ValueError("Review near-duplicate candidates across splits before approval")
    if quality.get("loader", {}).get("executed") is not True or not args.reviewer.strip():
        raise ValueError("Run QA with --loader and provide the reviewer")
    quality.update(review_status="approved", reviewer=args.reviewer,
        reviewed_at_utc=datetime.now(timezone.utc).isoformat(),
        export_sha256=file_hash(base / "export.yaml"), training_ready=True, bulk_ready=True,
        review_scope="source textures, full-frame boxes, group split, distributions, class imbalance, loader",
        status="reviewed_data_ready_training_not_started")
    atomic_yaml(base / "quality.yaml", quality)
    return dict(status=quality["status"], training_ready=True, training_started=False)


def merge(args):
    """Keep groups intact, final test real-only, and vary train ratio by groups."""
    config = _config(args.config)
    candidates, source_exports = [], {}
    for data in args.data:
        source, _ = verify_dataset(data)
        base = data.resolve().parent
        source_exports[str(base / "export.yaml")] = file_hash(base / "export.yaml")
        candidates.extend((base, deepcopy(r)) for r in source["records"])
    # Detect conflicting sessions/groups/hashes BEFORE ratio filtering or dedup.
    group_splits, session_splits, hashes, selected, duplicates, excluded = {}, {}, {}, [], [], []
    for base, record in candidates:
        split = record["split"]
        for key, mapping in ((record["group_id"], group_splits), (record.get("session_id"), session_splits)):
            if key and mapping.setdefault(key, split) != split:
                raise ValueError("Cross-source group/session split leakage")
        identity = record["decoded_rgb_sha256"]
        if identity in hashes:
            previous = hashes[identity]
            if previous["split"] != split or previous["instances"] != record["instances"]:
                raise ValueError("Repeated RGB has conflicting split or annotations")
            duplicates.append(dict(image=record["image"], reason="exact_RGB_annotation_duplicate"))
            continue
        hashes[identity] = record
        if record["source"] == "Simulation" and split == "test":
            excluded.append(dict(image=record["image"], reason="simulation_test_preserved_in_source_final_test_real_only"))
            continue
        selected.append((base, record))
    fraction = args.real_fraction if args.real_fraction is not None else config["mixing"]["train_real_fraction"]
    ratio_report = dict(requested=fraction, unit="train_images", sampling="whole_groups_without_duplication")
    if fraction is not None:
        if not math.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError("Real train fraction must be in [0,1] or null")
        by_source = {source: defaultdict(list) for source in ("Simulation", "Real")}
        for base, r in selected:
            if r["split"] == "train":
                by_source[r["source"]][r["group_id"]].append((base, r))
        total = {k: sum(map(len, v.values())) for k, v in by_source.items()}
        if 0 < fraction < 1 and (not total["Real"] or not total["Simulation"]):
            raise ValueError("Requested mixed ratio needs verified real and simulation train groups")
        if fraction in (0, 1):
            keep_source = "Real" if fraction else "Simulation"
            keep = {g for g in by_source[keep_source]}
        else:
            actual_fraction = total["Real"]/(total["Real"]+total["Simulation"])
            downsample = "Simulation" if actual_fraction < fraction else "Real"
            target = (total["Real"]*(1-fraction)/fraction if downsample == "Simulation"
                      else total["Simulation"]*fraction/(1-fraction))
            groups = sorted(by_source[downsample], key=lambda g: sha256(f"{config['mixing']['seed']}:{g}".encode()).hexdigest())
            chosen, count = set(), 0
            for group in groups:
                size = len(by_source[downsample][group])
                if abs(count+size-target) <= abs(count-target):
                    chosen.add(group); count += size
            keep = chosen | set(by_source["Real" if downsample == "Simulation" else "Simulation"])
        selected = [(base, r) for base, r in selected if r["split"] != "train" or r["group_id"] in keep]
    out, records = _new_output(args.out), []
    for base, r in selected:
        source_image, source_label = base / r["image"], base / r["label"]
        name = r["source"].lower()+"-"+r["decoded_rgb_sha256"][:24]
        image = f"images/{r['split']}/{name}.png"; label = f"labels/{r['split']}/{name}.txt"
        shutil.copyfile(source_image, out / image); shutil.copyfile(source_label, out / label)
        r.update(source_export=str(base), source_export_image=r["image"], image=image, label=label)
        records.append(r)
    count = Counter(r["source"] for r in records if r["split"] == "train")
    ratio_report["actual"] = count["Real"]/sum(count.values()) if sum(count.values()) else None
    # Readiness is computed by QA with class/domain/group coverage, never inferred
    # from nonempty directories or copied validation frames.
    result = _finish(out, records, kind="combined", source_exports_sha256=source_exports,
                     mixing=ratio_report, duplicates_removed=duplicates, excluded=excluded,
                     status="awaiting_quality_review", training_ready=False,
                     final_test_policy="unseen_real_capture_groups_only")
    qa(argparse.Namespace(data=out / "data.yaml", out=out, loader=True))
    if args.publish:
        link = args.project_root.resolve() / "output/datasets/label_current"
        if link.exists() and not link.is_symlink():
            raise ValueError("Refusing to replace a real dataset directory")
        temporary = link.with_name(".label_current.pending")
        if temporary.is_symlink(): temporary.unlink()
        temporary.symlink_to(os.path.relpath(out, link.parent), target_is_directory=True)
        os.replace(temporary, link)
    return result


def _summary(values):
    return dict(count=len(values), quantiles=dict(zip(("min", "p05", "median", "p95", "max"),
                map(float, np.percentile(values, [0, 5, 50, 95, 100]))))) if len(values) else dict(count=0)


def _write_figures(output, statistics, counts):
    """Reusable QA figures and instance-count CSV, never transformed training data."""
    import csv
    from .learning import configure_runtime_paths
    configure_runtime_paths(resource_root())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with (output / "class-balance.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream); writer.writerow(["source", "split", "class_id", "class_name", "instances", "instance_percent"])
        for source in ("Simulation", "Real"):
            for split in SPLITS:
                n = counts[source][split].get("instances", 0)
                for index, name in enumerate(LABEL_CLASSES):
                    count = counts[source][split].get(name, 0)
                    writer.writerow([source, split, index, name, count, 100*count/n if n else ""])
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), constrained_layout=True)
    for ax, source, color in zip(axes, ("Simulation", "Real"), ("#376f9c", "#b45f3a")):
        values = [sum(counts[source][s].get(name, 0) for s in SPLITS) for name in LABEL_CLASSES]
        total = sum(values)
        ax.bar(range(15), [100*v/total if total else 0 for v in values], color=color)
        ax.axhline(100/15, color="#666666", ls="--", label="Equal-instance target 6.67%")
        ax.set_xticks(range(15), [name[6:] for name in LABEL_CLASSES]); ax.set_ylabel("Instances (%)")
        ax.set_title(f"{source}: {total} verified/visible sticker instances"); ax.legend(loc="upper left", fontsize=8)
    fig.savefig(output / "class-balance.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), constrained_layout=True)
    channels = ("R", "G", "B", "H", "S", "brightness")
    for ax, channel in zip(axes.flat, channels):
        for source, color in (("Simulation", "#376f9c"), ("Real", "#b45f3a")):
            stats = statistics.get(source+"/train")
            if stats:
                values = stats["mean_normalized_histograms"][channel]
                limit = 180 if channel == "H" else 256
                ax.plot((np.arange(32)+.5)*limit/32, values, label=f"{source} train n={stats['images']}", color=color)
        ax.set_title(channel); ax.set_ylabel("Normalized pixel frequency"); ax.legend(fontsize=7)
    fig.suptitle("Prototype domain difference | source RGB, no train augmentation")
    fig.savefig(output / "domain-comparison.png", dpi=160); plt.close(fig)
    return ["class-balance.png", "domain-comparison.png", "class-balance.csv"]


def qa(args):
    """Production dataset QA: same statistics and loader for every domain/split."""
    report, counts = verify_dataset(args.data)
    base = args.data.resolve().parent
    output = args.out.resolve(); output.mkdir(parents=True, exist_ok=True)
    # Contact sheets sample every available domain/split, including real frames
    # appended after a large synthetic source. All records still enter statistics.
    buckets = defaultdict(list)
    for index, record in enumerate(report["records"]):
        buckets[(record["source"], record["split"])].append(index)
    shown_indices = set()
    per_bucket = max(1, 120//max(1, len(buckets)))
    for indices in buckets.values():
        shown_indices.update(indices[int(i)] for i in np.linspace(0, len(indices)-1, min(per_bucket, len(indices))))
    remaining = [i for i in range(len(report["records"])) if i not in shown_indices]
    needed = min(120-len(shown_indices), len(remaining))
    if needed:
        shown_indices.update(remaining[int(i)] for i in np.linspace(0, len(remaining)-1, needed))
    domains, boxes, thumbs, dhashes = defaultdict(list), defaultdict(list), [], defaultdict(list)
    for record_index, r in enumerate(report["records"]):
        bgr = cv2.imread(str(base / r["image"]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        features = np.r_[rgb.mean((0, 1)), hsv.mean((0, 1)), gray.mean(), gray.std(),
                         cv2.Canny(gray, 60, 150).mean()/255, cv2.Laplacian(gray, cv2.CV_64F).var()]
        # Normalized distributions, in addition to moments, are retained below.
        histograms = [np.histogram(rgb[..., i], bins=32, range=(0, 256))[0] for i in range(3)]
        histograms += [np.histogram(hsv[..., i], bins=32, range=(0, 180 if i == 0 else 256))[0] for i in range(3)]
        histograms += [np.histogram(gray, bins=32, range=(0, 256))[0]]
        domains[(r["source"], r["split"])].append((features, np.asarray(histograms)/(r["width"]*r["height"])))
        small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
        dhashes[r["split"]].append((r["image"], int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big")))
        shown = bgr.copy()
        for obj in r["instances"]:
            x0, y0, x1, y1 = map(int, obj["bbox_xyxy"])
            boxes[(r["source"], r["split"])].append([x1-x0, y1-y0, (x1-x0)*(y1-y0),
                  min(x1-x0, y1-y0)*640/max(r["width"], r["height"])])
            cv2.rectangle(shown, (x0, y0), (x1-1, y1-1), (0, 230, 40), 1)
            cv2.putText(shown, obj["class_name"], (x0, max(12, y0-3)), cv2.FONT_HERSHEY_SIMPLEX, .38, (0, 230, 40), 1)
        if record_index in shown_indices:
            tile = cv2.resize(shown, (320, 240))
            tile = cv2.copyMakeBorder(tile, 24, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
            cv2.putText(tile, f"{r['source']} {r['split']} | {Path(r['image']).stem[-15:]}", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
            thumbs.append(tile)
    feature_names = ("R", "G", "B", "H_opencv_0_179", "S", "V", "brightness", "contrast_gray_std", "edge_fraction", "sharpness_laplacian_variance")
    stats = {}
    for (source, split), rows in domains.items():
        values = np.asarray([v[0] for v in rows]); histograms = np.mean([v[1] for v in rows], 0)
        sizes = np.asarray(boxes[(source, split)])
        stats[f"{source}/{split}"] = dict(images=len(rows),
            per_image={name: _summary(values[:, i]) for i, name in enumerate(feature_names)},
            mean_normalized_histograms={name: histograms[i].tolist() for i, name in enumerate(("R", "G", "B", "H", "S", "V", "brightness"))},
            sticker_sizes={name: _summary(sizes[:, i]) if len(sizes) else dict(count=0)
                for i, name in enumerate(("width_px", "height_px", "area_px", "short_side_at_imgsz640_px"))})
    comparisons = {}
    # Hist L1 is descriptive domain shift, not recognition accuracy.
    for split in SPLITS:
        a, b = stats.get(f"Simulation/{split}"), stats.get(f"Real/{split}")
        if a and b:
            comparisons[split] = {name: float(np.abs(np.asarray(a["mean_normalized_histograms"][name])-b["mean_normalized_histograms"][name]).sum())
                                  for name in a["mean_normalized_histograms"]}
    near = []
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i+1:]:
            for name, value in dhashes[left]:
                for other, hashed in dhashes[right]:
                    distance = (value ^ hashed).bit_count()
                    if distance <= 2:
                        near.append(dict(left=name, right=other, dhash_hamming=distance))
    loader = dict(executed=False)
    if args.loader:
        from .learning import configure_runtime_paths, ultralytics_runtime
        configure_runtime_paths(resource_root())
        ultralytics_runtime()
        from ultralytics.cfg import get_cfg
        from ultralytics.data.dataset import YOLODataset
        loader = dict(executed=True, splits={}, training_started=False, model_loaded=False)
        definition = read_metadata(base / "data.yaml")
        for split in SPLITS:
            if not any(r["split"] == split for r in report["records"]):
                loader["splits"][split] = dict(images=0, status="missing_not_fabricated")
                continue
            caches_before = set((base / "labels").glob("*.cache"))
            try:
                dataset = YOLODataset(str(base / "images" / split), data=definition, task="detect", imgsz=640,
                                      augment=False, cache=False, hyp=get_cfg())
                loaded = sum(len(record["cls"]) for record in dataset.labels)
                expected = sum(len(r["instances"]) for r in report["records"] if r["split"] == split)
                if len(dataset) != sum(r["split"] == split for r in report["records"]) or loaded != expected:
                    raise ValueError("YOLO loader removed or changed images/labels")
                sample = dataset[0]
                loader["splits"][split] = dict(images=len(dataset), instances=loaded,
                    sample_tensor_shape=list(sample["img"].shape), status="loaded")
            finally:
                # Remove only the upstream caches created by this QA command.
                for cache in set((base / "labels").glob("*.cache"))-caches_before:
                    cache.unlink()
    missing = []
    for source in ("Simulation", "Real"):
        for split in SPLITS:
            for name in LABEL_CLASSES:
                if not counts[source][split].get(name, 0):
                    missing.append(f"{source}/{split}/{name}")
    sheets = []
    for start in range(0, len(thumbs), 12):
        tiles = thumbs[start:start+12]
        while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[j:j+3]) for j in range(0, len(tiles), 3)])
        name = f"contact-sheet-{start//12+1:02d}.jpg"
        cv2.imwrite(str(output / name), sheet); sheets.append(name)
    balance = {}
    for source in ("Simulation", "Real"):
        total = sum(counts[source][s].get("instances", 0) for s in SPLITS)
        classes = {name: sum(counts[source][s].get(name, 0) for s in SPLITS) for name in LABEL_CLASSES}
        balance[source] = dict(instances=total, by_class=classes,
            instance_percent={name: 100*n/total if total else None for name, n in classes.items()},
            family_percent={family: 100*sum(n for name, n in classes.items() if name.startswith("label_"+family))/total if total else None for family in "NHF"})
    result = dict(schema=LABEL_SCHEMA, status="audited_not_training_approved", counts=counts, balance=balance,
        export_sha256=file_hash(base / "export.yaml"), review_status="pending",
        eligibility_failures=_readiness(report, counts),
        group_split_overlap=0, session_split_overlap=0, exact_RGB_duplicates=0,
        near_duplicate_candidates=near, near_duplicate_policy="review_before_training; perceptual hashes alone do not prove leakage",
        statistics=stats, same_split_domain_histogram_L1=comparisons,
        contact_sheet_images=[r["image"] for i, r in enumerate(report["records"]) if i in shown_indices],
        missing_class_domain_splits=missing, loader=loader, contact_sheets=sheets,
        measured_simulation_camera=all((r.get("camera") or {}).get("source") == "device" for r in report["records"] if r["source"] == "Simulation"),
        training_ready=False, bulk_ready=False,
        pending=["review original PDF textures and all prototype contact sheets", "measured D435/D435i intrinsics",
                 "independent real validation/test coverage of 15 classes", "review Sim/Real distribution differences and near duplicates"],
        augmentation_scope="train_only; shared Shape defaults in learning.py; not applied to raw/split QA")
    result["figures"] = _write_figures(output, stats, counts)
    atomic_yaml(output / "quality.yaml", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=resource_root())
    parser.add_argument("--config", type=Path, default=resource_path("config/label_dataset.yaml"))
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("generate"); p.add_argument("--camera", type=Path, required=True)
    p.add_argument("--allow-example", action="store_true"); p.add_argument("--count", type=int, default=120)
    p.add_argument("--seed", type=int, help="New scene seed; a new root alone does not create new scenes")
    p.add_argument("--view-role", choices=("inspection_side",),
                   help="Render an upright object or an empty inspection turntable from the side")
    p.add_argument("--experimental", action="store_true", help="Finite nominal-camera research collection; production quality remains pending")
    p.add_argument("--out", type=Path, required=True); p.set_defaults(function=generate)
    from .inspection_render import export_camera_side
    p = sub.add_parser("camera-side", help="Render the station STL assets on a verified RGB background")
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261216)
    p.add_argument("--experimental", action="store_true", required=True)
    p.set_defaults(function=export_camera_side)
    p = sub.add_parser("export-sim"); p.add_argument("--data", type=Path, required=True)
    p.add_argument("--train-only", action="store_true", help="Keep validation and test groups in the raw collection")
    p.add_argument("--out", type=Path, required=True); p.set_defaults(function=export_simulation)
    p = sub.add_parser("init-real"); p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--split", choices=SPLITS); p.add_argument("--group")
    p.add_argument("--out", type=Path); p.set_defaults(function=init_real)
    p = sub.add_parser("annotate-real"); p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--reviewer", default="operator"); p.add_argument("--check", action="store_true")
    p.set_defaults(function=annotate_real)
    p = sub.add_parser("export-real"); p.add_argument("--annotations", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True); p.set_defaults(function=export_real)
    p = sub.add_parser("merge"); p.add_argument("--data", type=Path, nargs="+", required=True)
    p.add_argument("--real-fraction", type=float); p.add_argument("--publish", action="store_true")
    p.add_argument("--out", type=Path, required=True); p.set_defaults(function=merge)
    p = sub.add_parser("qa"); p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True); p.add_argument("--loader", action="store_true")
    p.set_defaults(function=qa)
    p = sub.add_parser("approve"); p.add_argument("--data", type=Path, required=True)
    p.add_argument("--reviewer", required=True); p.add_argument("--reviewed-contact-sheets", action="store_true")
    p.add_argument("--accept-domain-differences", action="store_true")
    p.add_argument("--reviewed-near-duplicates", action="store_true"); p.set_defaults(function=approve)
    args = parser.parse_args(argv)
    result = args.function(args)
    # Receipts contain full inventories; terminal output remains readable.
    summary = {k: v for k, v in result.items() if k not in ("records", "statistics", "source_shards", "frames")}
    print(yaml_bytes(summary).decode(), end="")


if __name__ == "__main__":
    main()
