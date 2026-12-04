"""Export detect and instance segmentation views of committed synthetic samples."""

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
                      read_manifest, read_metadata, scan, validate, yaml_bytes)
from .taxonomy import ASSET_IDS, CLASS_SCHEMA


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--minimum-iou", type=float, default=0.98)
    parser.add_argument("--require-complete", action="store_true",
                        help="require nonempty train/val/test splits containing all B/C/H shape classes")
    args = parser.parse_args()
    print(yaml_bytes(export(args.data, args.out, args.minimum_iou,
                            require_complete=args.require_complete)).decode("utf-8"), end="")


if __name__ == "__main__":
    main()
