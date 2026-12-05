"""Compare decoded C++ DetectionArray receipts against PyTorch on the same bag frames."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment
from .dataset import atomic_yaml, metadata_path, read_metadata
from .replay import prediction_shape, read_inference_config
from .taxonomy import CLASS_SCHEMA, SHAPE_CLASSES


def intersection_over_union(boxes, candidates):
    left = np.maximum(boxes[:, None, :2], candidates[None, :, :2])
    right = np.minimum(boxes[:, None, 2:], candidates[None, :, 2:])
    overlap = np.maximum(right - left, 0).prod(axis=2)
    area = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1)
    other = np.maximum(candidates[:, 2:] - candidates[:, :2], 0).prod(axis=1)
    return overlap / np.maximum(area[:, None] + other[None] - overlap, 1e-12)


def compare(args):
    from .learning import class_names, sha256, load_yolo, configure_runtime_paths

    root = getattr(args, "project_root", None) or Path(__file__).resolve().parents[3]
    if not (root / "src/robot1/package.xml").is_file():
        raise ValueError("Provide --project-root pointing to the Robot1 workspace")
    configure_runtime_paths(root.resolve(strict=True))

    config = read_inference_config(args.config)
    model = load_yolo(args.weights)
    if model.task != "segment" or class_names(model.names) != list(SHAPE_CLASSES):
        raise ValueError("Expected a B/C/H three-class segmentation checkpoint; legacy 13-asset checkpoints require retraining")
    bag = read_metadata(metadata_path(args.bag, "samples"))
    with args.receipts.open() as stream:
        arrays = [value for value in yaml.safe_load_all(stream) if value is not None]
    if len(arrays) != len(bag["sample_ids"]):
        raise ValueError("Receipt count differs from replay sample count")
    metrics = dict(schema="robot1-ros-parity-v2", class_schema=CLASS_SCHEMA,
                   class_names=list(SHAPE_CLASSES),
                   pt_instances=0, ros_instances=0, matched_same_class_at_iou50=0)
    box_ious, mask_ious, score_errors = [], [], []
    for idx, (msg, sample_id) in enumerate(zip(arrays, bag["sample_ids"])):
        stamp = msg["header"]["stamp"]
        if stamp["sec"] * 10**9 + stamp["nanosec"] != 10**9 + round(idx * 10**9 / bag["fps"]):
            raise ValueError("DetectionArray timestamp differs from replay sample")
        img = args.images / f"{sample_id:09d}.png"
        pt = model.predict(img, imgsz=[config["input"]["height"], config["input"]["width"]],
                           rect=False, device="cpu", verbose=False,
                           conf=config["inference"]["threshold"], iou=config["inference"]["iou"])[0]
        detections = msg["detections"] or []
        for detection in detections:
            prediction_shape(detection["class_id"], detection["class_name"])
        metrics["pt_instances"] += len(pt.boxes)
        metrics["ros_instances"] += len(detections)
        if not (len(pt.boxes) and detections):
            continue
        cpp_boxes = []
        for det in detections:
            center = det["bbox"]["center"]["position"]
            size = det["bbox"]["size"]
            cpp_boxes.append([center["x"]-size["x"]/2, center["y"]-size["y"]/2,
                              center["x"]+size["x"]/2, center["y"]+size["y"]/2])
        iou = intersection_over_union(pt.boxes.xyxy.numpy(), np.array(cpp_boxes))
        same_class = pt.boxes.cls.numpy()[:, None] == np.array([d["class_id"] for d in detections])
        rows, cols = linear_sum_assignment(-(iou * same_class))
        pt_polygons = pt.masks.xy if pt.masks is not None else []
        for row, col in zip(rows, cols):
            if not same_class[row, col] or iou[row, col] < .5:
                continue
            det = detections[col]
            metrics["matched_same_class_at_iou50"] += 1
            box_ious.append(float(iou[row, col]))
            score_errors.append(abs(float(pt.boxes.conf[row]) - det["score"]))
            pt_polygon = pt_polygons[row] if row < len(pt_polygons) else []
            cpp_polygon = [[p["x"], p["y"]] for p in (det["mask"]["data"] or [])]
            masks = []
            for polygon in [pt_polygon, cpp_polygon]:
                mask = np.zeros(pt.orig_shape, dtype=np.uint8)
                if len(polygon) >= 3:
                    cv2.fillPoly(mask, [np.rint(polygon).astype(np.int32)], 1)
                masks.append(mask)
            union = np.count_nonzero(masks[0] | masks[1])
            if union:
                mask_ious.append(np.count_nonzero(masks[0] & masks[1]) / union)
    metrics.update(frames=len(arrays), confidence=config["inference"]["threshold"],
                   iou_nms=config["inference"]["iou"], matched_box_iou_mean=np.mean(box_ious) if box_ious else None,
                   matched_polygon_iou_mean=np.mean(mask_ious) if mask_ious else None,
                   compared_nonempty_mask_pairs=len(mask_ious), max_score_error=max(score_errors, default=None),
                   weights_sha256=sha256(args.weights), onnx_sha256=sha256(config["model"]["path"]))
    atomic_yaml(args.out, metrics)
    print(args.out.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, help="Required outside the source checkout")
    for name in ("weights", "bag", "receipts", "images", "config", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    compare(p.parse_args())


if __name__ == "__main__":
    main()
