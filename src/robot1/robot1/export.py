"""Export immutable shape segmentation or N/H/F sticker detection datasets."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import os
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np

from .dataset import (CLASSES, atomic_yaml, file_hash, iter_samples, manifest_id, metadata_path,
                      read_manifest, read_metadata, renderer_sources, scan, validate, yaml_bytes)
from .handling import HANDLING_CLASSES, HANDLING_EXPORT_VERSION, HANDLING_SCHEMA, object_crop_box
from .paths import resource_path
from .taxonomy import ASSET_IDS, CLASS_SCHEMA


HANDLING_DESIGN_IDS = tuple(f"{family}{index}" for family in HANDLING_CLASSES for index in range(1, 6))
HANDLING_MINIMUM_SIDE_PX = 8
HANDLING_MINIMUM_PIXELS = 64


def _pixel_summary(values):
    """Keep input-size decisions traceable to original, unresized crop pixels."""
    if not values:
        return {"count": 0}
    quantiles = np.quantile(np.asarray(values, dtype=float), [0, .05, .5, .95, 1])
    return {"count": len(values), **dict(zip(("min", "p05", "median", "p95", "max"),
                                           quantiles.tolist()))}


def source_snapshot(data, manifest, shards):
    """Verify and retain the exact committed inputs selected by one scan."""
    identity = manifest_id(manifest)
    manifest_path = metadata_path(data, "manifest")
    current = read_manifest(data)
    manifest_bytes = manifest_path.read_bytes()
    if (current != manifest or manifest_id(current) != identity
            or sha256(manifest_bytes).hexdigest() != current.file_sha256):
        raise ValueError("source manifest changed while selecting export inputs")
    records = []
    for start, stop, archive in shards:
        receipt_path = metadata_path(archive.parent, "receipt")
        receipt_bytes = receipt_path.read_bytes()
        receipt = read_metadata(receipt_path, contents=receipt_bytes)
        if (receipt["start"] != start or receipt["stop"] != stop
                or receipt["manifest_sha256"] != identity
                or archive.stat().st_size != receipt["bytes"]
                or file_hash(archive) != receipt["sha256"]):
            raise ValueError(f"source shard changed or failed verification: {archive}")
        records.append(dict(start=start, stop=stop,
                            archive=archive.relative_to(data).as_posix(),
                            bytes=receipt["bytes"], sha256=receipt["sha256"],
                            receipt_path=receipt_path.relative_to(data).as_posix(),
                            receipt_file_sha256=sha256(receipt_bytes).hexdigest(), receipt=receipt))
    return dict(format="robot1-export-source-snapshot-v1", source_root=str(data.resolve()),
                captured_at_utc=datetime.now(timezone.utc).isoformat(),
                manifest_sha256=identity, manifest_path=manifest_path.relative_to(data).as_posix(),
                manifest_file_sha256=sha256(manifest_bytes).hexdigest(), manifest=dict(manifest),
                sample_range=[0, shards[-1][1]], samples=shards[-1][1],
                shard_count=len(records), archive_bytes=sum(r["bytes"] for r in records), shards=records)


def segment_label(mask, obj, minimum_iou):
    """Encode exterior contour and verify its round-trip on the original grid."""
    x0, y0, x1, y1 = obj["bbox_xyxy"]
    region = (mask[y0:y1, x0:x1] == obj["instance_id"]).astype(np.uint8)
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("empty instance mask")
    points = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if len(points) < 3:
        raise ValueError("degenerate instance contour")
    dims = np.array([mask.shape[1], mask.shape[0]])
    offset = np.array([x0, y0])
    encoded = " ".join(f"{v:.8f}" for v in ((points + offset) / dims).ravel())
    recovered = np.rint(np.fromstring(encoded, sep=" ").reshape(-1, 2) * dims).astype(np.int32) - offset
    filled = np.zeros(region.shape, dtype=np.uint8)
    cv2.fillPoly(filled, [recovered.astype(np.int32)], 1)
    iou = np.count_nonzero(region & filled) / np.count_nonzero(region | filled)
    if iou < minimum_iou:
        raise ValueError(f"instance {obj['instance_id']} polygon IoU {iou:.4f} is below {minimum_iou}")
    return f"{obj['class_id']} {encoded}", iou


def detect_label(obj, shape):
    x0, y0, x1, y1 = obj["bbox_xyxy"]
    h, w = shape
    return f"{obj['class_id']} {(x0+x1)/(2*w):.8f} {(y0+y1)/(2*h):.8f} {(x1-x0)/w:.8f} {(y1-y0)/h:.8f}"


def export(data, out, minimum_iou=0.98, *, require_complete=False):
    if not 0 < minimum_iou <= 1:
        raise ValueError("minimum IoU must be in (0,1]")
    if out.exists():
        raise FileExistsError(f"choose a new export directory: {out}")
    manifest = read_manifest(data)
    shards = tuple(scan(data, manifest))
    if not shards or shards[0][0] or any(a[1] != b[0] for a, b in zip(shards, shards[1:])):
        raise ValueError("expected contiguous committed shards starting from zero")
    snapshot = source_snapshot(data, manifest, shards)
    out.parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(dir=out.parent, prefix=".yolo-"))
    min_iou, iou_sum, instances = 1.0, 0., 0
    counts = Counter()
    classes = {split: Counter() for split in ("train", "val", "test")}
    assets = {split: Counter() for split in classes}
    try:
        for task in ("detect", "segment"):
            for kind in ("images", "labels"):
                for split in ("train", "val", "test"):
                    (scratch / task / kind / split).mkdir(parents=True)
            # Use the published destination so loading also works from another cwd.
            atomic_yaml(scratch / task / "data.yaml", dict(
                path=str((out / task).resolve()), train="images/train",
                val="images/val", test="images/test", names=list(CLASSES)))
        for sample in iter_samples(data, records=shards, manifest=manifest):
            validate(sample, manifest["camera"], manifest["scene"])
            rgb, _, mask, meta = sample
            if meta.get("body_material_contract") != manifest.get("body_material_contract"):
                raise ValueError(f"sample {meta['sample_id']} uses a different body material policy")
            split = meta["split"]
            name = f"{meta['sample_id']:09d}"
            counts[split] += 1
            img = scratch / "segment" / "images" / split / (name + ".png")
            if not cv2.imwrite(str(img), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 2]):
                raise OSError(f"cannot write {img}")
            os.link(img, scratch / "detect" / "images" / split / img.name)
            detect, segment = [], []
            for obj in meta["objects"]:
                classes[split][obj["class_name"]] += 1
                assets[split][obj["asset_id"]] += 1
                label, iou = segment_label(mask, obj, minimum_iou)
                min_iou = min(min_iou, iou)
                iou_sum += iou
                instances += 1
                segment.append(label)
                detect.append(detect_label(obj, mask.shape))
            for task, lines in (("detect", detect), ("segment", segment)):
                (scratch / task / "labels" / split / (name + ".txt")).write_text(
                    "\n".join(lines) + ("\n" if lines else ""))
        if sum(counts.values()) != snapshot["samples"]:
            raise ValueError("exported sample count differs from the frozen source snapshot")
        missing = {split: [name for name in CLASSES if not classes[split][name]] for split in classes}
        complete = all(counts[split] and not missing[split] for split in classes)
        if require_complete and not complete:
            raise ValueError(f"complete export requires every class in train/val/test; missing: {missing}")
        atomic_yaml(scratch / "source_snapshot.yaml", snapshot)
        report = dict(manifest_sha256=manifest_id(manifest), class_schema=CLASS_SCHEMA,
                      class_names=list(CLASSES), asset_ids=list(ASSET_IDS),
                      counts=dict(counts), instances=instances,
                      training_targets=dict(
                          task="shape_instance_segmentation", shape_classes=list(CLASSES),
                          class_schema=CLASS_SCHEMA,
                          class_id_meaning="0=B rectangular prism, 1=C cylinder, 2=H hexagonal prism",
                          asset_id_meaning="synthetic size-specific source STL; not a predicted size class",
                          center_estimation="mask + calibrated RGB optical depth + geometry; not a YOLO keypoint target",
                          handling_label_training=False,
                          sticker_design_role="appearance variation only; retained in source metadata"),
                      source_snapshot_file="source_snapshot.yaml",
                      source_snapshot_sha256=file_hash(scratch / "source_snapshot.yaml"),
                      source_sample_range=snapshot["sample_range"],
                      source_shard_sha256_checks=len(shards), sample_validation_checks=sum(counts.values()),
                      instances_by_class_by_split={split: dict(value) for split, value in classes.items()},
                      instances_by_asset_by_split={split: dict(value) for split, value in assets.items()},
                      complete_class_coverage_by_split=complete, missing_classes_by_split=missing,
                      require_complete=require_complete,
                      minimum_polygon_iou=min_iou if instances else None,
                      mean_polygon_iou=iou_sum / instances if instances else None)
        atomic_yaml(scratch / "export.yaml", report)
        os.rename(scratch, out)
        return report
    finally:
        if scratch.exists():
            shutil.rmtree(scratch)


def _handling_source(manifest):
    """Recognize the exact renderer and hashed assets whose sticker rule we use."""
    from .render import Mesh

    scene = manifest["scene"]
    backend = scene.get("backend", "cpu")
    if (backend not in ("cpu", "mujoco")
            or scene.get("geometry_profile", "source_stl") != "source_stl"
            or manifest.get("renderer_sha256") != renderer_sources(scene)):
        raise ValueError("handling export requires the recognized source renderer hashes and source_stl geometry")
    if backend == "mujoco":
        from .mj_backend import backend_contract
        if manifest.get("renderer_backend") != backend_contract(scene):
            raise ValueError("unrecognized MuJoCo sticker compositing provenance")
    probability = scene.get("sticker_probability", 1)
    if (isinstance(probability, bool) or not isinstance(probability, (int, float))
            or not np.isfinite(probability) or not 0 <= probability <= 1):
        raise ValueError("invalid source sticker probability")
    hashes = manifest.get("assets_sha256", {})
    dimensions = {}
    for name in ASSET_IDS:
        relative = f"objects/{name}.stl"
        path = resource_path("assets/reference") / relative
        if hashes.get(relative) != file_hash(path):
            raise ValueError(f"source geometry hash is missing or changed: {relative}")
        vertices = Mesh.load(path).vertices.reshape(-1, 3)
        if abs(vertices[:, 2].min()) > 1e-5:
            raise ValueError(f"source geometry has no recognized upright top plane: {name}")
        dimensions[name] = np.ptp(vertices, axis=0)
    for name in HANDLING_DESIGN_IDS:
        relative = f"stickers/{name}.png"
        path = resource_path("assets") / relative
        if hashes.get(relative) != file_hash(path):
            raise ValueError(f"source sticker hash is missing or changed: {relative}")
    return dimensions


def _rigid_transform(value):
    transform = np.asarray(value, dtype=float)
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1], rtol=0, atol=1e-6)
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), rtol=0, atol=1e-6)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1, rtol=0, atol=1e-6)):
        raise ValueError("invalid rigid transform")
    return transform


def _handling_camera(meta, manifest):
    """Require explicit rectified K and mutually inverse camera/work transforms."""
    camera = manifest["camera"]
    k = np.asarray(meta["K_rect"], dtype=float).reshape(3, 3)
    expected = np.array([[camera["fx"], 0, camera["cx"]],
                         [0, camera["fy"], camera["cy"]], [0, 0, 1]], dtype=float)
    if (not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k, expected, rtol=0, atol=1e-8)
            or np.any(np.asarray(camera.get("coeffs", [0]), dtype=float) != 0)):
        raise ValueError("missing or inconsistent rectified camera intrinsics")
    view = _rigid_transform(meta["T_camera_from_work"])
    mount = _rigid_transform(meta["T_work_from_camera"])
    if (not np.allclose(view @ mount, np.eye(4), rtol=0, atol=1e-6)
            or not np.isclose(mount[2, 3], meta["camera_height_m"], rtol=0, atol=1e-6)
            or mount[2, 2] >= 0 or meta.get("geometry_profile") != "source_stl"):
        raise ValueError("missing or inconsistent camera/geometry provenance")
    if (manifest["scene"].get("backend", "cpu") == "mujoco"
            and meta.get("renderer_backend") != manifest["renderer_backend"]):
        raise ValueError("sample renderer provenance differs from its manifest")
    return view, np.array([k[0, 0], k[1, 1], k[0, 2], k[1, 2]])


def _handling_annotation(obj, mask, view, k, dimensions, sticker_probability):
    """Recover exactly the RGB pixels painted by Renderer._sticker.

    The recognized renderer uses a 35 mm object-top square. Its fixed-point
    polygon raster is clipped by the original visible instance mask. The box is
    the tight, exclusive bbox of those painted pixels, never the object's bbox.
    A reason marks excluded/ambiguous GT; only an explicit absent design is a
    clean negative. Projection masks are retained locally to catch other labels
    appearing in the background of an object's padded RGB crop.
    """
    from .render import _camera_points, _project

    result = dict(reason=None, handling_label=None, sticker_bbox_xyxy=None)
    if "label_design_id" not in obj:
        return {**result, "reason": "missing_label_presence"}
    design = obj["label_design_id"]
    if design is None:
        return {**result, "reason": "label_presence_mismatch" if sticker_probability == 1 else None}
    if not isinstance(design, str) or design not in HANDLING_DESIGN_IDS:
        return {**result, "reason": "unknown_label_design"}
    result["handling_label"] = design[0]
    if sticker_probability == 0:
        return {**result, "reason": "label_presence_mismatch"}
    if type(obj.get("label_quarter_turns")) is not int or obj["label_quarter_turns"] not in range(4):
        return {**result, "reason": "missing_or_invalid_sticker_orientation"}
    try:
        pose = _rigid_transform(obj["T_work_from_object"])
        dims = np.asarray(obj["dimensions_m"], dtype=float)
        if (dims.shape != (3,) or not np.isfinite(dims).all() or np.any(dims <= 0)
                or not np.allclose(dims, dimensions[obj["asset_id"]], rtol=0, atol=1e-7)
                or not np.allclose(pose[2], [0, 0, 1, 0], rtol=0, atol=1e-6)
                or obj.get("geometry_profile") != "source_stl"):
            return {**result, "reason": "inconsistent_object_top_plane"}
    except (KeyError, TypeError, ValueError):
        return {**result, "reason": "missing_or_invalid_object_pose_or_dimensions"}
    d = 0.035 / 2
    points = np.array([[-d, d, dims[2]], [d, d, dims[2]],
                       [d, -d, dims[2]], [-d, -d, dims[2]]])
    camera_points = _camera_points(points, view @ pose)
    if not np.isfinite(camera_points).all() or camera_points[:, 2].min() <= .001:
        return {**result, "reason": "sticker_projection_behind_camera"}
    projected = _project(camera_points, k).astype("float32")
    h, w = mask.shape
    low = np.floor(projected.min(axis=0)).astype(int)
    high = np.ceil(projected.max(axis=0)).astype(int) + 1
    x0, y0 = np.maximum(low, [0, 0])
    x1, y1 = np.minimum(high, [w, h])
    result["projected_quad_xy"] = projected.tolist()
    if x1 <= x0 or y1 <= y0:
        return {**result, "reason": "sticker_outside_image"}
    # Match _sticker's local coordinates and 1/16-pixel polygon raster exactly.
    polygon = np.zeros((y1-y0, x1-x0), np.uint8)
    local_projected = projected.copy()
    local_projected -= [x0, y0]
    cv2.fillConvexPoly(polygon, np.rint(local_projected*16).astype(np.int32), 1, shift=4)
    visible = (polygon == 1) & (mask[y0:y1, x0:x1] == obj["instance_id"])
    total, count = int(np.count_nonzero(polygon)), int(np.count_nonzero(visible))
    result.update(region_xyxy=(int(x0), int(y0), int(x1), int(y1)), visible_mask=visible,
                  projected_pixels_in_image=total, visible_sticker_pixels=count)
    if np.any(projected.min(axis=0) < 0) or np.any(projected.max(axis=0) > [w-1, h-1]):
        return {**result, "reason": "sticker_truncated_by_image"}
    if not count:
        return {**result, "reason": "sticker_not_visible"}
    rows, cols = np.nonzero(visible)
    box = [int(x0+cols.min()), int(y0+rows.min()), int(x0+cols.max()+1), int(y0+rows.max()+1)]
    result["sticker_bbox_xyxy"] = box
    if count != total:
        return {**result, "reason": "sticker_truncated_by_instance_mask"}
    if (min(box[2]-box[0], box[3]-box[1]) < HANDLING_MINIMUM_SIDE_PX
            or count < HANDLING_MINIMUM_PIXELS):
        return {**result, "reason": "sticker_below_readability_threshold"}
    return result


def _foreign_sticker(crop, objects, annotations, target):
    x0, y0, x1, y1 = crop
    for index, (obj, annotation) in enumerate(zip(objects, annotations)):
        if index == target or ("label_design_id" in obj and obj["label_design_id"] is None
                               and annotation["reason"] is None):
            continue
        if "visible_mask" in annotation:
            ax0, ay0, ax1, ay1 = annotation["region_xyxy"]
            ix0, iy0, ix1, iy1 = max(x0, ax0), max(y0, ay0), min(x1, ax1), min(y1, ay1)
            if (ix1 > ix0 and iy1 > iy0
                    and annotation["visible_mask"][iy0-ay0:iy1-ay0, ix0-ax0:ix1-ax0].any()):
                return "other_instance_sticker_in_crop"
        else:
            # Unknown projection/identity cannot silently become background GT.
            bx0, by0, bx1, by1 = obj["bbox_xyxy"]
            if min(x1, bx1) > max(x0, bx0) and min(y1, by1) > max(y0, by0):
                return "ambiguous_other_instance_in_crop"
    return None


def export_handling(data, out, *, require_complete=False):
    """Export original object RGB crops with YOLO N/H/F sticker detection boxes.

    ``data.yaml`` points directly to images/labels/{train,val,test}. ``counts``
    counts accepted crops, while ``instances_by_class_by_split`` counts positive
    sticker boxes. Explicitly unstickered objects have empty label files.
    ``provenance.yaml`` streams one compact record per source object, including
    source sample/scene/split/shard, crop and sticker pixel boxes, or an exclusion
    reason. Full immutable inputs and source hashes live once in the existing
    ``source_snapshot.yaml`` contract. Unknown is an inference result, not a
    fourth trainable class. Publication renames only this export's staging tree.
    """
    data, out = Path(data), Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"choose a new export directory: {out}")
    manifest = read_manifest(data)
    dimensions = _handling_source(manifest)
    shards = tuple(scan(data, manifest))
    if not shards or shards[0][0] or any(a[1] != b[0] for a, b in zip(shards, shards[1:])):
        raise ValueError("expected contiguous committed shards starting from zero")
    snapshot = source_snapshot(data, manifest, shards)
    splits = ("train", "val", "test")
    counts, negatives, excluded, source_counts = (Counter() for _ in range(4))
    source_objects = Counter()
    source_scenes = {split: set() for split in splits}
    accepted_scenes = {split: set() for split in splits}
    classes = {split: Counter() for split in splits}
    excluded_by_split = {split: Counter() for split in splits}
    out.parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(dir=out.parent, prefix=".handling-"))
    sampled, objects_seen, shard_index = 0, 0, 0
    pixel_sizes = {name: [] for name in ("crop_width", "crop_height", "crop_long_side",
                                        "sticker_short_side", "visible_sticker_pixels",
                                        "sticker_short_side_over_crop_long_side")}
    try:
        for kind in ("images", "labels"):
            for split in splits:
                (scratch / kind / split).mkdir(parents=True)
        atomic_yaml(scratch / "data.yaml", dict(
            path=str(out.resolve()), train="images/train", val="images/val", test="images/test",
            names=list(HANDLING_CLASSES)))
        with (scratch / "provenance.yaml").open("wb") as provenance:
            provenance.write(b"format: robot1-handling-provenance-v1\nrecords:\n")
            for sample in iter_samples(data, records=shards, manifest=manifest):
                validate(sample, manifest["camera"], manifest["scene"])
                rgb, _, mask, meta = sample
                if meta.get("body_material_contract") != manifest.get("body_material_contract"):
                    raise ValueError(f"sample {meta['sample_id']} uses a different body material policy")
                sample_id, split = meta["sample_id"], meta["split"]
                sampled += 1
                source_counts[split] += 1
                source_scenes[split].add(meta["scene_id"])
                while sample_id >= shards[shard_index][1]:
                    shard_index += 1
                source_shard = snapshot["shards"][shard_index]["archive"]
                try:
                    view, k = _handling_camera(meta, manifest)
                    annotations = [_handling_annotation(obj, mask, view, k, dimensions,
                                                       manifest["scene"].get("sticker_probability", 1))
                                   for obj in meta["objects"]]
                except (KeyError, TypeError, ValueError):
                    annotations = [dict(reason="missing_or_invalid_camera_provenance") for _ in meta["objects"]]
                for index, (obj, annotation) in enumerate(zip(meta["objects"], annotations)):
                    objects_seen += 1
                    source_objects[split] += 1
                    name = f"{sample_id:09d}-{obj['instance_id']:05d}"
                    record = dict(sample_id=sample_id, scene_id=meta["scene_id"],
                                  variant_id=meta["variant_id"], split=split,
                                  source_shard=source_shard, source_sample_stem=f"{sample_id:09d}",
                                  instance_id=obj["instance_id"], asset_id=obj["asset_id"],
                                  shape_class_name=obj["class_name"],
                                  label_design_id=obj.get("label_design_id"))
                    reason = annotation["reason"]
                    crop = object_crop_box(obj["bbox_xyxy"], rgb.shape)
                    record["crop_xyxy"] = list(crop)
                    if reason is None:
                        reason = _foreign_sticker(crop, meta["objects"], annotations, index)
                    for key in ("handling_label", "projected_quad_xy", "projected_pixels_in_image",
                                "visible_sticker_pixels", "sticker_bbox_xyxy"):
                        if key in annotation:
                            record[key] = annotation[key]
                    if reason:
                        excluded[reason] += 1
                        excluded_by_split[split][reason] += 1
                        record.update(status="excluded", reason=reason)
                    else:
                        x0, y0, x1, y1 = crop
                        for key, value in (("crop_width", x1-x0), ("crop_height", y1-y0),
                                           ("crop_long_side", max(x1-x0, y1-y0))):
                            pixel_sizes[key].append(value)
                        image = scratch / "images" / split / (name + ".png")
                        if not cv2.imwrite(str(image), cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2BGR),
                                           [cv2.IMWRITE_PNG_COMPRESSION, 2]):
                            raise OSError(f"cannot write {image}")
                        label = scratch / "labels" / split / (name + ".txt")
                        family = annotation["handling_label"]
                        if family is None:
                            label.write_text("")
                            negatives[split] += 1
                        else:
                            bx0, by0, bx1, by1 = annotation["sticker_bbox_xyxy"]
                            local = [bx0-x0, by0-y0, bx1-x0, by1-y0]
                            label.write_text(detect_label(dict(class_id=HANDLING_CLASSES.index(family),
                                                               bbox_xyxy=local), (y1-y0, x1-x0)) + "\n")
                            record["sticker_bbox_crop_xyxy"] = local
                            side = min(bx1-bx0, by1-by0)
                            pixel_sizes["sticker_short_side"].append(side)
                            pixel_sizes["visible_sticker_pixels"].append(annotation["visible_sticker_pixels"])
                            pixel_sizes["sticker_short_side_over_crop_long_side"].append(side/max(x1-x0, y1-y0))
                            classes[split][family] += 1
                        counts[split] += 1
                        accepted_scenes[split].add(meta["scene_id"])
                        record.update(status="exported", image=image.relative_to(scratch).as_posix(),
                                      label=label.relative_to(scratch).as_posix())
                    provenance.write(yaml_bytes([record]))
        if sampled != snapshot["samples"] or objects_seen != sum(counts.values()) + sum(excluded.values()):
            raise ValueError("handling export counts differ from the frozen source snapshot")
        missing = {split: [name for name in HANDLING_CLASSES if not classes[split][name]] for split in splits}
        complete = all(counts[split] and not missing[split] for split in splits)
        if require_complete and not complete:
            raise ValueError(f"complete handling export requires all N/H/F classes in train/val/test; missing: {missing}")
        if not sum(counts.values()):
            raise ValueError(f"no unambiguous handling crops are available; exclusions: {dict(excluded)}")
        atomic_yaml(scratch / "source_snapshot.yaml", snapshot)
        report = dict(
            export_version=HANDLING_EXPORT_VERSION, task="detect", class_schema=HANDLING_SCHEMA,
            class_names=list(HANDLING_CLASSES), counts={split: counts[split] for split in splits},
            instances=sum(sum(value.values()) for value in classes.values()),
            instances_by_class_by_split={split: {name: classes[split][name] for name in HANDLING_CLASSES}
                                         for split in splits},
            negative_images_by_split={split: negatives[split] for split in splits},
            excluded_objects=sum(excluded.values()), excluded_by_reason=dict(excluded),
            excluded_by_reason_by_split={split: dict(value) for split, value in excluded_by_split.items()},
            source_images_by_split={split: source_counts[split] for split in splits}, source_objects=objects_seen,
            source_objects_by_split={split: source_objects[split] for split in splits},
            source_scenes_by_split={split: len(source_scenes[split]) for split in splits},
            accepted_scenes_by_split={split: len(accepted_scenes[split]) for split in splits},
            manifest_sha256=manifest_id(manifest), source_snapshot_file="source_snapshot.yaml",
            source_snapshot_sha256=file_hash(scratch / "source_snapshot.yaml"),
            source_sample_range=snapshot["sample_range"], source_shard_sha256_checks=len(shards),
            sample_validation_checks=sampled, source_renderer_sha256=manifest["renderer_sha256"],
            exporter_sha256=file_hash(Path(__file__)), handling_contract_sha256=file_hash(Path(__file__).with_name("handling.py")),
            provenance_file="provenance.yaml", provenance_sha256=file_hash(scratch / "provenance.yaml"),
            complete_class_coverage_by_split=complete, missing_classes_by_split=missing,
            require_complete=require_complete,
            original_pixel_distribution={key: _pixel_summary(value) for key, value in pixel_sizes.items()},
            training_targets=dict(
                task="handling_sticker_detection_on_original_object_crop", class_schema=HANDLING_SCHEMA,
                class_id_meaning="0=N, 1=H, 2=F; handling families independent of B/C/H object shape",
                design_ids=list(HANDLING_DESIGN_IDS), sticker_side_m=0.035,
                projection="render.Renderer._sticker top-plane quad; 1/16-pixel raster intersected with original instance mask",
                bbox="exclusive tight bounds of visible sticker pixels, translated into original RGB crop coordinates",
                crop_padding_px=8, crop_background="original RGB retained without masking or resizing",
                minimum_sticker_side_px=HANDLING_MINIMUM_SIDE_PX,
                minimum_sticker_pixels=HANDLING_MINIMUM_PIXELS,
                truncated_sticker_policy="exclude any sticker pixels clipped by the image or instance mask",
                negative_policy="explicit label_design_id: null only; ambiguous or unreadable stickers are excluded",
                other_instance_policy="exclude crops containing another instance's sticker or ambiguous overlapping instance",
                split_policy="unchanged source scene/sample split, including all appearance variants",
                unknown_policy="runtime fallback only; no fourth training class"))
        atomic_yaml(scratch / "export.yaml", report)
        os.rename(scratch, out)
        return report
    finally:
        if scratch.exists():
            shutil.rmtree(scratch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", choices=("shapes", "handling"), default="shapes",
                        help="shapes exports B/C/H detect+segment; handling exports N/H/F crop detection")
    parser.add_argument("--minimum-iou", type=float, default=0.98)
    parser.add_argument("--require-complete", action="store_true",
                        help="require nonempty train/val/test splits containing every selected task class")
    args = parser.parse_args()
    report = (export_handling(args.data, args.out, require_complete=args.require_complete)
              if args.task == "handling" else
              export(args.data, args.out, args.minimum_iou, require_complete=args.require_complete))
    print(yaml_bytes(report).decode("utf-8"), end="")


if __name__ == "__main__":
    main()
