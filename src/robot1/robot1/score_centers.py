"""Score C++ ROS predicted-mask centers against held-out synthetic objects.

Fits receive predicted shape/polygon, replay depth/K/TF and an explicit synthetic
support-plane contract. Ground-truth masks/centers and size-specific asset IDs are
used only after fitting, for matching, error measurement and coverage.
"""
import argparse
from collections import Counter
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import yaml

from .center import estimate
from .dataset import (atomic_yaml, file_hash, iter_samples, manifest_id, read_manifest,
                      metadata_path, read_metadata, yaml_bytes)
from .replay import DEPTH, INFO, prediction_shape, read_inference_config
from .taxonomy import ASSET_IDS, CLASS_SCHEMA, SHAPE_CLASSES


def support_plane(manifest, args):
    """Use the dataset's declared plane or an explicit legacy synthetic contract."""
    scene = manifest["scene"]
    supplied_z = args.support_plane_z_m
    supplied_source = args.support_plane_source
    if scene.get("support_plane_verified") is True:
        z, source = scene.get("support_plane_z_m"), scene.get("support_plane_source")
        if supplied_z is not None or supplied_source:
            raise ValueError("Use the manifest support plane without CLI overrides")
        if source != "synthetic_work_surface":
            raise ValueError("Scoring requires a declared synthetic_work_surface plane")
    else:
        if (manifest.get("classes") != list(ASSET_IDS) or supplied_z is None
                or supplied_source != "legacy_robot1_synthetic_work_surface"):
            raise ValueError("Legacy synthetic data requires --support-plane-z-m 0 --support-plane-source legacy_robot1_synthetic_work_surface")
        z, source = supplied_z, supplied_source
    if isinstance(z, bool) or not isinstance(z, (int, float)) or not math.isfinite(z) or z != 0:
        raise ValueError("Synthetic work_surface support plane must be explicit finite z=0 m")
    return float(z), source


def stats(values):
    if not values:
        return {"count": 0, "mean": None, "median": None, "p95": None, "maximum": None}
    return dict(count=len(values), mean=float(np.mean(values)), median=float(np.median(values)),
                p95=float(np.percentile(values, 95)), maximum=float(np.max(values)))


def read_bag(path):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CameraInfo, Image
    from tf2_msgs.msg import TFMessage
    from .camera_adapter import stamp_ns

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="sqlite3"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    frames, transforms = {}, {}
    while reader.has_next():
        topic, raw, record_ns = reader.read_next()
        if topic in (DEPTH, INFO):
            message = deserialize_message(raw, Image if topic == DEPTH else CameraInfo)
            ns = stamp_ns(message.header)
            if ns != record_ns:
                raise ValueError("Replay record/header timestamp mismatch")
            key = "depth" if topic == DEPTH else "info"
            frame = frames.setdefault(ns, {})
            if key in frame:
                raise ValueError("Duplicate bag input timestamp")
            frame[key] = message
        elif topic == "/tf":
            for transform in deserialize_message(raw, TFMessage).transforms:
                ns = stamp_ns(transform.header)
                key = (ns, transform.header.frame_id, transform.child_frame_id)
                if key in transforms:
                    raise ValueError("Duplicate bag TF timestamp/frame")
                transforms[key] = transform
    return frames, transforms


def score(args):
    from rosidl_runtime_py.set_message import set_message_fields
    from yolo_msgs.msg import DetectionArray
    from .camera_adapter import decode_depth, detection_mask, rectified_intrinsics, stamp_ns, transform_matrix

    manifest = read_manifest(args.data)
    support_z, support_source = support_plane(manifest, args)
    identity = manifest_id(manifest)
    bag = read_metadata(metadata_path(args.bag, "samples"))
    if bag["manifest_sha256"] != identity:
        raise ValueError("Replay bag and evaluation dataset have different manifests")
    ids = bag["sample_ids"]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate sample IDs in bag")
    with args.receipts.open() as stream:
        receipts = [m for m in yaml.safe_load_all(stream) if m is not None]
    if len(receipts) != len(ids):
        raise ValueError("Receipt count differs from replay sample count")
    inference_config = read_inference_config(args.config) if args.config else None
    needed, samples = set(ids), {}
    for _, _, gt_mask, meta in iter_samples(args.data, split=bag["split"]):
        if meta["sample_id"] in needed:
            samples[meta["sample_id"]] = (gt_mask, meta)
            if len(samples) == len(needed):
                break
    if set(samples) != needed:
        raise ValueError("Replay samples missing from dataset split")
    frames, transforms = read_bag(args.bag)
    totals = Counter(frames=len(ids), ground_truth_instances=0, predictions=0, predicted_valid_centers=0,
                     matched_same_class_mask_iou50=0, matched_valid_centers=0,
                     empty_ground_truth_frames=0, empty_frames_with_predictions=0,
                     predictions_on_empty_frames=0, nonempty_frames_without_predictions=0)
    rejected, matched_rejected, errors, ious, frame_reports = Counter(), Counter(), [], [], []
    asset_truths, asset_matches, asset_valid_centers = Counter(), Counter(), Counter()
    for idx, (sample_id, receipt) in enumerate(zip(ids, receipts)):
        message = DetectionArray()
        set_message_fields(message, receipt)
        ns = 10**9 + round(idx * 10**9 / bag["fps"])
        if stamp_ns(message.header) != ns:
            raise ValueError("DetectionArray timestamp differs from replay sample")
        gt_mask, meta = samples[sample_id]
        if message.header.frame_id != meta["optical_frame"]:
            raise ValueError("DetectionArray frame differs from dataset")
        frame = frames.get(ns, {})
        if "depth" not in frame or "info" not in frame:
            raise ValueError("Replay is missing synchronized depth/CameraInfo")
        depth_message, info = frame["depth"], frame["info"]
        if depth_message.header != message.header or info.header != message.header:
            raise ValueError("Replay inputs have different headers")
        depth, k = decode_depth(depth_message), rectified_intrinsics(info)
        transform = transforms.get((ns, meta["work_frame"], meta["optical_frame"]))
        if transform is None:
            raise ValueError("Replay is missing work-from-optical TF at detection stamp")
        tf = transform_matrix(transform)
        if (depth.shape != gt_mask.shape or depth.shape != (info.height, info.width)
                or not np.allclose(k, np.asarray(meta["K_rect"]).reshape(3, 3))
                or not np.allclose(tf, meta["T_work_from_camera"], atol=1e-6)):
            raise ValueError("Replay calibration/grid differs from the selected synthetic sample")
        truths = meta["objects"]
        asset_truths.update(truth["asset_id"] for truth in truths)
        predictions, masks = [], []
        for detection in message.detections:
            # Reject old or ambiguous decoder vocabularies for the entire run.
            name = prediction_shape(detection.class_id, detection.class_name)
            result, mask = None, None
            try:
                mask = detection_mask(detection, depth.shape)
                if not math.isfinite(detection.score) or not 0 <= detection.score <= 1:
                    raise ValueError("invalid_confidence")
                # No GT asset, dimensions, mask, yaw, pose or center enters fitting.
                result = estimate(depth, mask, k, tf, name, support_plane_z_m=support_z)
            except ValueError as exc:
                result = dict(valid=False, reason=str(exc))
            if result["valid"]:
                totals["predicted_valid_centers"] += 1
            else:
                rejected[result["reason"]] += 1
            predictions.append(dict(geometry_id=name, class_id=detection.class_id,
                                    confidence=detection.score, estimate=result))
            masks.append(mask)
        # Association is evaluated after the independent fitting step.
        overlaps = np.zeros((len(predictions), len(truths)))
        for p, (prediction, mask) in enumerate(zip(predictions, masks)):
            if mask is None:
                continue
            for g, truth in enumerate(truths):
                if (prediction["class_id"] != truth["class_id"]
                        or prediction["geometry_id"] != truth["class_name"]):
                    continue
                gt = gt_mask == truth["instance_id"]
                union = np.count_nonzero(mask | gt)
                if union:
                    overlaps[p, g] = np.count_nonzero(mask & gt) / union
        if overlaps.size:
            # Maximize the number of eligible pairs first, then their IoU.
            eligible = overlaps >= .5
            merit = eligible * (min(overlaps.shape) + 1 + overlaps)
            rows, cols = linear_sum_assignment(-merit)
            for p, g in zip(rows, cols):
                if not eligible[p, g]:
                    continue
                prediction, truth = predictions[p], truths[g]
                totals["matched_same_class_mask_iou50"] += 1
                asset_matches[truth["asset_id"]] += 1
                ious.append(float(overlaps[p, g]))
                prediction.update(matched_gt_instance_id=truth["instance_id"],
                                  matched_gt_asset_id=truth["asset_id"], mask_iou=float(overlaps[p, g]))
                result = prediction["estimate"]
                if result["valid"]:
                    delta = np.asarray(result["center_world_m"]) - truth["center_world_m"]
                    error_mm = float(np.linalg.norm(delta) * 1000)
                    errors.append(error_mm)
                    prediction["center_error_mm"] = error_mm
                    totals["matched_valid_centers"] += 1
                    asset_valid_centers[truth["asset_id"]] += 1
                else:
                    matched_rejected[result["reason"]] += 1
        totals["ground_truth_instances"] += len(truths)
        totals["predictions"] += len(predictions)
        if not truths:
            totals["empty_ground_truth_frames"] += 1
            totals["empty_frames_with_predictions"] += bool(predictions)
            totals["predictions_on_empty_frames"] += len(predictions)
            observation_case = "false_positive_on_empty" if predictions else "correct_empty"
        elif not predictions:
            totals["nonempty_frames_without_predictions"] += 1
            observation_case = "missed_all_objects"
        else:
            observation_case = "object_predictions"
        frame_reports.append(dict(sample_id=sample_id, timestamp_ns=ns, ground_truth_instances=len(truths),
                                  camera_height_m=float(tf[2, 3]), observation_case=observation_case,
                                  predictions=predictions))
    totals["unmatched_predictions"] = totals["predictions"] - totals["matched_same_class_mask_iou50"]
    totals["missed_ground_truth_instances"] = totals["ground_truth_instances"] - totals["matched_same_class_mask_iou50"]
    result = dict(schema="robot1-center-score-v2", class_schema=CLASS_SCHEMA,
                  class_names=list(SHAPE_CLASSES), manifest_sha256=identity, receipts_sha256=file_hash(args.receipts),
                  replay_sample_receipt_sha256=file_hash(metadata_path(args.bag, "samples")),
                  bag_file_sha256={p.name: file_hash(p) for p in sorted(args.bag.glob("*.db3"))},
                  dimensions_source="rgbd_shape_fit_verified_support_plane",
                  support_plane_z_m=support_z, support_plane_source=support_source,
                  camera_source=manifest["camera"]["source"],
                  masks="predicted_C++_yolo_ros_DetectionArray_polygons", ids="predicted_3_shape_classes_B_C_H",
                  ground_truth_asset_role="coverage_and_postfit_matching_only",
                  coverage_by_asset={asset: dict(ground_truth_instances=asset_truths[asset],
                      matched_same_class_mask_iou50=asset_matches[asset],
                      matched_valid_centers=asset_valid_centers[asset]) for asset in ASSET_IDS},
                  depth="replay_bag_32FC1_axial_m_ideal_synthetic", calibration="replay_CameraInfo_and_timestamped_TF",
                  matching="one_to_one_same_class_polygon_mask_IoU>=0.5; applied_after_center_fitting",
                  counts=dict(totals), rejected_all_predictions=dict(rejected), rejected_matched_predictions=dict(matched_rejected),
                  matched_center_error_mm=stats(errors), matched_mask_iou=stats(ious),
                  detection_coverage_fraction=totals["matched_same_class_mask_iou50"] / totals["ground_truth_instances"]
                      if totals["ground_truth_instances"] else None,
                  valid_center_coverage_fraction=totals["matched_valid_centers"] / totals["ground_truth_instances"]
                      if totals["ground_truth_instances"] else None,
                  empty_frame_false_positive_fraction=totals["empty_frames_with_predictions"]
                      / totals["empty_ground_truth_frames"] if totals["empty_ground_truth_frames"] else None,
                  physical_validation=False, frames=frame_reports)
    if inference_config:
        config = inference_config
        result["provided_inference_config"] = dict(path=str(args.config), sha256=file_hash(args.config),
            onnx_path=config["model"]["path"], onnx_sha256=file_hash(config["model"]["path"]),
            confidence=config["inference"]["threshold"], iou_nms=config["inference"]["iou"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_yaml(args.out, result)
    print(yaml_bytes({k: v for k, v in result.items() if k != "frames"}).decode(), end="")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "bag", "receipts", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--support-plane-z-m", type=float,
                   help="Explicit z=0 m for immutable legacy synthetic datasets only")
    p.add_argument("--support-plane-source", default="",
                   help="Legacy data requires legacy_robot1_synthetic_work_surface")
    p.add_argument("--config", type=Path)
    score(p.parse_args())


if __name__ == "__main__":
    main()
