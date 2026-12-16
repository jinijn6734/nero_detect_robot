"""Offline B/C/H segmentation followed by N/H/F detection on raw RGB crops.

Detection indices identify observations in this image, never physical objects.
The shape mask assigns a label to its object; it does not replace crop pixels.
"""

from datetime import datetime, timezone
from functools import lru_cache
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from .handling import (HANDLING_CLASSES, HANDLING_SCHEMA, OBJECT_FACES, capture_context,
                       face_observation, merge_face_observation, object_crop_box, replay_face_observation)
from .taxonomy import CLASS_SCHEMA, SHAPE_CLASSES
from .label_stickers import LABEL_CLASSES, LABEL_SCHEMA
from .paths import resource_path


MIN_MASK_OVERLAP = 0.8
LABEL_OWNERSHIP_POLICY = "exclusive_foreground_share_v2"
MIN_INFERENCE_CONF = 0.7
MIN_LABEL15_CONF = 0.6


def _probability(value, name):
    number = float(value)
    if not np.isfinite(number) or not 0 <= number <= 1:
        raise ValueError(f"{name} must be finite and between 0 and 1")
    return number


def inference_confidence(value, name="conf", *, label15=False):
    """Use the model's detection floor when no operating point was requested."""
    minimum = MIN_LABEL15_CONF if label15 else MIN_INFERENCE_CONF
    if value is None:
        return minimum
    number = _probability(value, name)
    if number < minimum:
        raise ValueError(f"{name} must be at least {minimum} for actual YOLO inference")
    return number


def _is_label15(model):
    from .learning import class_names
    return (model is not None and model.task == "detect"
            and class_names(model.names) == list(LABEL_CLASSES))


def _box(value, image_shape):
    box = np.asarray(value, dtype=float)
    height, width = image_shape[:2]
    if box.shape != (4,) or not np.all(np.isfinite(box)):
        raise ValueError("Expected four finite xyxy coordinates")
    x0, y0, x1, y1 = box.tolist()
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"Invalid xyxy box {box.tolist()} for image {width}x{height}")
    return box.tolist()


def assign_label_candidate(candidate, owner_mask, other_masks=(), crop_box_xyxy=None,
                           min_mask_overlap=MIN_MASK_OVERLAP):
    """Map one crop-local label box to source pixels and check mask ownership.

    ``candidate`` contains label, confidence and bbox_crop_xyxy. Its center must
    belong only to this object, and at least 80% of the object-mask pixels in
    its rectangle must belong exclusively to the owner. Background corners of
    an axis-aligned box do not describe the footprint of a rotated sticker.
    The returned candidate retains rejected evidence for YAML inspection.
    """
    minimum = _probability(min_mask_overlap, "min_mask_overlap")
    mask = np.asarray(owner_mask)
    if mask.ndim != 2:
        raise ValueError("owner_mask must use the original two-dimensional image grid")
    mask = mask.astype(bool)
    height, width = mask.shape
    if crop_box_xyxy is None:
        crop_box_xyxy = (0, 0, width, height)
    crop = _box(crop_box_xyxy, mask.shape)
    if any(coordinate != int(coordinate) for coordinate in crop):
        raise ValueError("Crop bounds must be integer source-image coordinates")
    crop_x0, crop_y0, crop_x1, crop_y1 = map(int, crop)
    local_box = _box(candidate["bbox_crop_xyxy"],
                     (crop_y1 - crop_y0, crop_x1 - crop_x0))
    label = str(candidate["label"])
    if label not in (*HANDLING_CLASSES, *LABEL_CLASSES):
        raise ValueError(f"Unknown sticker candidate {label!r}")
    confidence = _probability(candidate["confidence"], "label confidence")
    source = [local_box[0] + crop_x0, local_box[1] + crop_y0,
              local_box[2] + crop_x0, local_box[3] + crop_y0]
    x0, y0 = np.floor(source[:2]).astype(int)
    x1, y1 = np.ceil(source[2:]).astype(int)
    center_x = min(width - 1, int((source[0] + source[2]) / 2))
    center_y = min(height - 1, int((source[1] + source[3]) / 2))
    area = (x1 - x0) * (y1 - y0)
    overlap = float(np.count_nonzero(mask[y0:y1, x0:x1]) / area)
    center_in_owner = bool(mask[center_y, center_x])
    other_region = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    center_in_other = False
    for other in other_masks:
        other = np.asarray(other)
        if other.shape != mask.shape:
            raise ValueError("All object masks must share the original image grid")
        other_region |= other[y0:y1, x0:x1].astype(bool)
        center_in_other |= bool(other[center_y, center_x])
    other_overlap = float(np.count_nonzero(other_region) / area)
    owner_region = mask[y0:y1, x0:x1]
    foreground_pixels = int(np.count_nonzero(owner_region | other_region))
    exclusive_owner_pixels = int(np.count_nonzero(owner_region & ~other_region))
    foreground_share = exclusive_owner_pixels / foreground_pixels if foreground_pixels else 0.0
    if not center_in_owner:
        reason = "center_outside_object_mask"
    elif center_in_other:
        reason = "overlaps_other_object_mask"
    elif foreground_share < minimum:
        reason = "insufficient_exclusive_foreground_share"
    else:
        reason = None
    return {
        **candidate, "label": label, "confidence": confidence,
        "bbox_crop_xyxy": local_box, "bbox_source_xyxy": source,
        "center_source_xy": [(source[0] + source[2]) / 2,
                             (source[1] + source[3]) / 2],
        "mask_overlap": overlap, "other_mask_overlap": other_overlap,
        "ownership_policy": LABEL_OWNERSHIP_POLICY,
        "exclusive_foreground_share": foreground_share,
        "center_in_owner_mask": center_in_owner,
        "center_in_other_mask": center_in_other,
        "owned": reason is None, "rejection_reason": reason,
    }


def resolve_handling(candidates, confidence_threshold=0.7):
    """Resolve owned N/H/F candidates without inventing N from missing evidence.

    The pure helper accepts dictionaries with label/confidence and optional
    owned (default True). More than one qualifying detection is ambiguous,
    including two separate detections of the same label on a single object.
    """
    threshold = _probability(confidence_threshold, "label_conf")
    evidence = list(candidates)
    owned = []
    for candidate in evidence:
        if candidate["label"] not in HANDLING_CLASSES:
            raise ValueError(f"Unknown handling label: {candidate['label']!r}")
        confidence = _probability(candidate["confidence"], "label confidence")
        if candidate.get("owned", True):
            owned.append((candidate, confidence))
    accepted = [(candidate, score) for candidate, score in owned if score >= threshold]
    result = {
        "handling_label": "UNKNOWN", "label_confidence": None,
        "best_candidate_confidence": max((score for _, score in owned), default=None),
        "accepted_candidate_count": len(accepted),
    }
    if not evidence:
        status, reason = "not_detected", "no_label_detection_above_candidate_floor"
    elif not owned:
        status, reason = "ownership_rejected", "no_candidate_belongs_to_this_object"
    elif not accepted:
        status, reason = "low_confidence", "no_owned_candidate_reaches_label_conf"
    elif len(accepted) > 1:
        status, reason = "ambiguous", "multiple_owned_label_detections"
    else:
        candidate, confidence = accepted[0]
        status, reason = "recognized", "one_owned_label_detection"
        result.update(handling_label=candidate["label"], label_confidence=confidence)
    result.update(label_status=status, label_reason=reason)
    return result


def resolve_label_observation(candidates, confidence_threshold=.7):
    """Keep all 15 appearances through association; semantics belong to decision."""
    threshold = _probability(confidence_threshold, "label_conf")
    if any(c["label"] not in LABEL_CLASSES for c in candidates):
        raise ValueError("Expected 15-class label appearances")
    owned = [c for c in candidates if c["owned"]]
    accepted = [c for c in owned if c["confidence"] >= threshold]
    result = dict(label_class_id=None, label_class_name=None, label_confidence=None,
                  handling_label="UNKNOWN", semantic_decision="pending_robot_decision",
                  best_candidate_confidence=max((c["confidence"] for c in owned), default=None),
                  accepted_candidate_count=len(accepted))
    if not candidates:
        status, reason = "not_detected", "no_full_RGB_label_detection"
    elif not owned:
        status, reason = "ownership_rejected", "no_full_RGB_candidate_associated_with_object"
    elif not accepted:
        status, reason = "low_confidence", "no_owned_candidate_reaches_label_conf"
    elif len(accepted) != 1:
        status, reason = "ambiguous", "multiple_owned_label_detections"
    else:
        c = accepted[0]
        status, reason = "recognized", "one_owned_15_class_label_detection"
        result.update(label_class_id=LABEL_CLASSES.index(c["label"]), label_class_name=c["label"],
                      label_confidence=c["confidence"])
    result.update(label_status=status, label_reason=reason)
    return result


def _array(tensor):
    return tensor.detach().cpu().numpy()


def _prediction(model, bgr, *, device, confidence, imgsz, segment=False, timings=None):
    # Ultralytics treats NumPy inputs as BGR, unlike PIL RGB inputs.
    confidence = inference_confidence(confidence, label15=not segment and _is_label15(model))
    started = perf_counter()
    results = model.predict(source=bgr, device=device, conf=confidence, imgsz=imgsz,
                            rect=False, iou=0.45, retina_masks=segment, save=False, save_txt=False,
                            save_conf=False, save_crop=False, save_json=False,
                            verbose=False, stream=False)
    if len(results) != 1 or tuple(results[0].orig_shape) != bgr.shape[:2]:
        raise ValueError("Expected one prediction on the unchanged original pixel grid")
    if timings is not None:
        speed = getattr(results[0], "speed", None) or {}
        timings.update(call_wall_ms=(perf_counter() - started) * 1000,
                       preprocess_ms=speed.get("preprocess"),
                       inference_ms=speed.get("inference"),
                       postprocess_ms=speed.get("postprocess"))
    return results[0]


def restore_roi_prediction(shapes, masks, roi, image_shape):
    """Translate original ROI predictions without resizing mask pixels."""
    bounds = _box(roi, image_shape)
    if any(coordinate != int(coordinate) for coordinate in bounds):
        raise ValueError("ROI bounds must be integer source-image coordinates")
    x0, y0, x1, y1 = map(int, bounds)
    height, width = image_shape[:2]
    local_masks = np.asarray(masks)
    if local_masks.shape != (len(shapes), y1 - y0, x1 - x0):
        raise ValueError("ROI masks must match the original unresized ROI pixel grid")
    restored = np.zeros((len(shapes), height, width), dtype=bool)
    restored[:, y0:y1, x0:x1] = local_masks.astype(bool)
    records = []
    for shape in shapes:
        local = _box(shape["bbox_xyxy"], (y1 - y0, x1 - x0))
        records.append({**shape, "bbox_xyxy": [local[0]+x0, local[1]+y0,
                                                local[2]+x0, local[3]+y0]})
    return records, restored


def _ledger_options(args, image_sha256):
    names = ("object_id", "object_detection_index", "face", "capture_context", "observation_ledger")
    values = {name: getattr(args, name, None) for name in names}
    if all(value is None for value in values.values()):
        return None
    if any(value is None for value in values.values()):
        raise ValueError("observation ledger requires explicit object-id, object-detection-index, face, capture-context and observation-ledger")
    if type(values["object_detection_index"]) is not int or values["object_detection_index"] < 0:
        raise ValueError("object-detection-index must be a nonnegative explicit image detection index")
    if values["face"] not in OBJECT_FACES:
        raise ValueError("face must be original_top or original_bottom")
    from .learning import read_yaml
    values["context"] = capture_context(read_yaml(values["capture_context"]),
                                        object_id=values["object_id"], image_sha256=image_sha256)
    values["path"] = Path(values["observation_ledger"]).expanduser().absolute()
    if values["path"].suffix not in (".yaml", ".yml") or values["path"].is_symlink():
        raise ValueError("observation ledger must be a regular YAML path")
    return values


def _save_replay(output, ledger_options, association, *, inference_executed=False):
    """Return only canonical saved evidence, never a new prediction or timing."""
    from .learning import write_yaml
    result = {"schema": "robot1-face-observation-replay-v1", "status": "replayed",
              "purpose": "stored_face_observation", "inference_executed": inference_executed,
              "new_inference_discarded": inference_executed,
              "object_face_association": {"ledger": str(ledger_options["path"]), **association}}
    output.mkdir(parents=True, exist_ok=False)
    write_yaml(output / "predictions.yaml", result)
    return result


def _save_result(output, result, ledger_options, selected_record, request, annotated):
    import cv2
    from .learning import read_yaml, write_yaml

    def save_prediction():
        output.mkdir(parents=True, exist_ok=False)
        if not cv2.imwrite(str(output / "annotated.png"), annotated):
            raise OSError(f"Failed to write prediction image: {output / 'annotated.png'}")
        write_yaml(output / "predictions.yaml", result)

    if ledger_options is None:
        save_prediction()
        return result
    # Lock the existing parent directory inode, avoiding lock-file debris and
    # races caused by locking a YAML inode that atomic replacement discards.
    import fcntl
    import os
    ledger_path = ledger_options["path"]
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    directory = os.open(ledger_path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        previous = read_yaml(ledger_path) if ledger_path.exists() else None
        if ledger_path.exists() and previous is None:
            raise ValueError("existing observation ledger is empty; reconciliation required")
        context = ledger_options["context"]
        observation = face_observation(selected_record, context)
        updated, association = merge_face_observation(
            previous, object_id=ledger_options["object_id"], face=ledger_options["face"],
            request=request, observation=observation)
        if association["replayed"]:
            # Another process may have committed this ID during inference.
            return _save_replay(output, ledger_options, association, inference_executed=True)
        result["object_face_association"] = {"ledger": str(ledger_path), **association}
        write_yaml(ledger_path, updated)
        save_prediction()
        return result
    finally:
        fcntl.flock(directory, fcntl.LOCK_UN)
        os.close(directory)


def _detections(result, expected_names):
    if result.boxes is None:
        return []
    coordinates = _array(result.boxes.xyxy)
    classes = _array(result.boxes.cls)
    confidences = _array(result.boxes.conf)
    if (coordinates.ndim != 2 or coordinates.shape[1] != 4
            or classes.shape != (len(coordinates),)
            or confidences.shape != classes.shape):
        raise ValueError("Malformed detector box/class/confidence arrays")
    detections = []
    for index, (box, class_id, confidence) in enumerate(zip(coordinates, classes, confidences)):
        if not np.isfinite(class_id) or int(class_id) != class_id or not 0 <= class_id < len(expected_names):
            raise ValueError(f"Invalid predicted class ID: {class_id}")
        class_id = int(class_id)
        detections.append({
            "detection_index": index, "class_id": class_id,
            "class_name": expected_names[class_id],
            "confidence": _probability(confidence, "detection confidence"),
            "bbox_xyxy": _box(box, result.orig_shape),
        })
    return detections


def _model_record(path, model, weights_sha256):
    # Finalization is a checkpoint storage property, not a completed-run receipt.
    # This file-inference path does not verify receipts or authorize deployment.
    checkpoint = getattr(model, "ckpt", None)
    epoch = checkpoint.get("epoch") if isinstance(checkpoint, dict) else None
    finalized = (epoch == -1 and checkpoint.get("optimizer") is None) if epoch is not None else None
    return {
        "path": str(path), "sha256": weights_sha256, "task": model.task,
        "checkpoint_epoch": int(epoch) if epoch is not None else None,
        "checkpoint_finalized": finalized,
        "training_completion_verified": False,
        "diagnostic_only": True,
    }


def _caption_box(bbox, image_shape, caption_size, occupied):
    """Choose the nearest free caption row above or below this object."""
    height, width = image_shape[:2]
    caption_width, caption_height = caption_size
    x0 = max(0, min(bbox[0], width - caption_width))
    row_step = caption_height + 4
    positions = []
    for step in range(height // row_step + 1):
        for y0 in (bbox[1] - caption_height - 4 - step * row_step,
                   bbox[3] + 4 + step * row_step):
            y0 = max(0, min(y0, height - caption_height))
            rectangle = (x0, y0, min(width - 1, x0 + caption_width), y0 + caption_height)
            overlap = sum(max(0, min(rectangle[2], other[2] + 2) - max(rectangle[0], other[0] - 2))
                          * max(0, min(rectangle[3], other[3] + 2) - max(rectangle[1], other[1] - 2))
                          for other in occupied)
            if overlap == 0:
                return rectangle
            positions.append((overlap, rectangle))
    return min(positions, key=lambda item: item[0])[1]


def hsv_candidates(source_bgr, roi):
    """Independent black/white candidates inside an explicit supply-board ROI.

    These are observations for inspection, never shape classes, object IDs or
    grasp targets. Thresholds are an initial teal-board appearance hypothesis.
    Shadows and touching objects may remain or merge and require RGB-D review.
    """
    import cv2

    bounds = _box(roi, source_bgr.shape)
    if any(v != int(v) for v in bounds):
        raise ValueError("Candidate ROI must use integer source-image coordinates")
    x0, y0, x1, y1 = map(int, bounds)
    hsv = cv2.cvtColor(source_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    saturation, value = hsv[:, :, 1], hsv[:, :, 2]
    candidate = (((value <= 95) & (saturation <= 150)) |
                 ((value >= 145) & (saturation <= 70))).astype(np.uint8)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, components, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    minimum = max(32, round(candidate.size * .001))
    records = []
    for index in range(1, count):
        x, y, w, h, area = map(int, stats[index])
        if not minimum <= area <= candidate.size * .5:
            continue
        mask = (components[y:y+h, x:x+w] == index).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea).reshape(-1, 2) + [x+x0, y+y0]
        clipped = x == 0 or y == 0 or x+w == x1-x0 or y+h == y1-y0
        records.append(dict(candidate_index=len(records), source="hsv", status="UNKNOWN",
                            shape_class=None, handling_label="UNKNOWN", grasp_ready=False,
                            reason="roi_boundary_or_occlusion" if clipped else "shape_and_depth_unverified",
                            bbox_source_xyxy=[x+x0, y+y0, x+x0+w, y+y0+h],
                            polygon_source_xy=contour.tolist(), mask_pixel_count=area,
                            touches_roi_boundary=clipped))
    return dict(enabled=True, roi_source_xyxy=list(map(int, bounds)),
                scope="independent appearance candidates; excluded from YOLO detection counts",
                thresholds_opencv_hsv=dict(black_max_v=95, black_max_s=150,
                                           white_min_v=145, white_max_s=70),
                minimum_component_pixels=minimum, candidates=records)


def infer_label_roi(source_bgr, label_model, roi, *, device="cpu", confidence=.7, imgsz=640):
    """Inspect N/H/F on an operator-selected object crop, without shape ownership.

    The ROI encloses one complete object; it is not a segmentation mask or a
    verified object association. Keep these diagnostics outside object records.
    """
    import cv2

    if (not isinstance(source_bgr, np.ndarray) or source_bgr.dtype != np.uint8
            or source_bgr.ndim != 3 or source_bgr.shape[2] != 3):
        raise ValueError("Expected a uint8 BGR image")
    bounds = _box(roi, source_bgr.shape)
    if any(value != int(value) for value in bounds):
        raise ValueError("Label ROI must use integer original-image coordinates")
    if label_model is None or type(imgsz) is not int or imgsz < 1:
        raise ValueError("Label diagnostics require an N/H/F model and positive imgsz")
    threshold = inference_confidence(confidence, "label_conf")
    crop = object_crop_box(bounds, source_bgr.shape, padding=8)
    x0, y0, x1, y1 = crop
    timing = {}
    prediction = _prediction(label_model, source_bgr[y0:y1, x0:x1].copy(),
                             device=device, confidence=threshold,
                             imgsz=imgsz, timings=timing)
    candidates = []
    annotated = source_bgr.copy()
    for detection in _detections(prediction, HANDLING_CLASSES):
        box = detection["bbox_xyxy"]
        source_box = [box[0]+x0, box[1]+y0, box[2]+x0, box[3]+y0]
        candidates.append(dict(label=detection["class_name"], confidence=detection["confidence"],
                               bbox_crop_xyxy=box, bbox_source_xyxy=source_box))
        if detection["confidence"] >= threshold:
            a, b, c, d = map(int, source_box)
            cv2.rectangle(annotated, (a, b), (c, d), (50, 210, 50), 2)
    decision = resolve_handling(candidates, threshold)
    record = dict(roi_source_xyxy=list(map(int, bounds)), crop_source_xyxy=list(crop),
                  ownership_status="not_evaluated_manual_roi", shape_class=None,
                  grasp_ready=False, **decision, label_candidates=candidates)
    cv2.rectangle(annotated, (x0, y0), (x1-1, y1-1), (0, 170, 255), 1)
    cv2.putText(annotated, "ROI label: " + decision["handling_label"],
                (x0, max(18, y0-6)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 170, 255), 1)
    return dict(objects=[], label_diagnostics=[record], annotated_bgr=annotated,
                timings=dict(handling=[timing]), fallback=dict(enabled=False, candidates=[]),
                recognition_mode="label_roi_diagnostic")


def _detect_label15(source_bgr, model, device, confidence, imgsz, timings):
    timing = {"input": "original_full_RGB", "model_calls_per_frame": 1}
    result = _prediction(model, source_bgr.copy(), device=device, confidence=confidence,
                         imgsz=imgsz, timings=timing)
    timings["full_RGB_label"] = timing
    return _detections(result, LABEL_CLASSES)


def _sticker_features(gray):
    # Ignore the shared rounded border. Normalized correlation tolerates changes in exposure.
    pixels = gray[4:-4, 4:-4].astype(np.float32)
    pixels -= pixels.mean()
    return pixels / max(float(np.linalg.norm(pixels)), 1.)


def _cylinder_maps():
    """Approximate a 35 mm print on a 64 mm diameter cylinder, in camera pixels."""
    # Work in radii at a nominal six-radius viewing distance. This is a template
    # for visual matching only, never an estimate of the observed object's size.
    distance, half_arc = 6., .55
    limit = np.arccos(1 / distance)
    for angle in (-.80, -.44, 0., .44, .80):
        phi = np.linspace(max(angle - half_arc, -limit), min(angle + half_arc, limit), 128)
        x = np.sin(phi) / (distance - np.cos(phi))
        theta = np.interp(np.linspace(x[0], x[-1], 40), x, phi)
        u = 19.5 * ((theta - angle) / half_arc + 1)
        scale = (distance - np.cos(theta)) / (distance - np.cos(theta).max())
        v = 19.5 + (np.arange(40)[:, None] - 19.5) * scale
        yield np.broadcast_to(u, v.shape).astype(np.float32), v.astype(np.float32)


@lru_cache(maxsize=1)
def _sticker_references():
    import cv2

    bank, inks = [], []
    maps = list(_cylinder_maps())
    for name in LABEL_CLASSES:
        path = resource_path(f"assets/stickers/{name.removeprefix('label_')}.png")
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        color = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if gray is None or color is None:
            raise ValueError(f"Missing sticker reference: {path}")
        hue, sat, val = cv2.split(cv2.cvtColor(color, cv2.COLOR_BGR2HSV))
        ink = hue[(sat >= 80) & (val >= 70)]
        inks.append((int(np.bincount(ink, minlength=180).argmax()), ink.size / hue.size))
        tile = cv2.resize(gray, (40, 40), interpolation=cv2.INTER_AREA)
        tile = cv2.GaussianBlur(tile, (5, 5), .85)
        for turn in range(4):
            flat = np.rot90(tile, turn)
            bank.append(_sticker_features(flat))
            for u, v in maps:
                bent = cv2.remap(flat, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                bank.extend((_sticker_features(bent), _sticker_features(np.rot90(bent))))
    return np.asarray(bank), inks


def _sticker_iou(a, b):
    x, y, r, d = a
    u, v, s, t = b
    overlap = max(0., min(r, s) - max(x, u)) * max(0., min(d, t) - max(y, v))
    return overlap / ((r-x)*(d-y) + (s-u)*(t-v) - overlap)


def match_sticker_references(bgr):
    """Find flat and curved prints for the monitor. Keep correlation separate from YOLO."""
    import cv2

    bank, inks = _sticker_references()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), .7), 35, 95)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    chroma = cv2.inRange(hsv, (0, 65, 58), (179, 255, 255))
    paper = cv2.inRange(hsv, (0, 0, 113), (179, 110, 255))
    light = cv2.threshold(gray, 75, 255, cv2.THRESH_BINARY)[1]
    corners = np.float32([[0, 0], [39, 0], [39, 39], [0, 39]])
    height, width = gray.shape
    candidates = []
    for mask in (edges, chroma, paper, light):
        for contour in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(contour)
            if not 380 <= area <= .60 * height * width:
                continue
            rect = cv2.minAreaRect(contour)
            short, long = sorted(rect[1])
            if short < 18 or short / long < .32 or area < .63 * short * long:
                continue
            points = cv2.boxPoints(rect)
            x, y = points.min(axis=0)
            r, d = points.max(axis=0)
            if x < 0 or y < 0 or r > width or d > height:
                continue
            transform = cv2.getPerspectiveTransform(points, corners)
            patch = cv2.warpPerspective(gray, transform, (40, 40))
            patch = cv2.GaussianBlur(patch, (5, 5), .7)
            if patch[4:-4, 4:-4].std() < 12:
                continue
            # Keep confident flat reads. More warped templates can narrow the
            # margin between classes even when the original design is clear.
            corr = np.einsum("ijk,jk->i", bank, _sticker_features(patch)).reshape(len(LABEL_CLASSES), 4, -1)
            scores = corr[:, :, 0].max(1)
            runner_up, top = np.sort(scores)[-2:]
            if top < .72 or top - runner_up < .10:
                scores = corr.max(axis=(1, 2))
            second, best = np.argsort(scores)[-2:]
            margin = float(scores[best] - scores[second])
            # Broad silhouettes on the mat can resemble a large icon. Require
            # clearer separation and some of the design's ink, including hue wrap.
            min_margin = .20 if short >= 48 and short / long >= .8 else .10
            if scores[best] >= .72 and margin >= min_margin:
                hue, fraction = inks[best]
                if fraction >= .08:
                    tile = cv2.warpPerspective(bgr, transform, (40, 40))
                    h, s, v = cv2.split(cv2.cvtColor(tile, cv2.COLOR_BGR2HSV))
                    distance = np.abs(h.astype(np.int16) - hue)
                    ink = (np.minimum(distance, 180-distance) <= 18) & (s >= 40) & (v >= 45)
                    if ink.mean() < .20 * fraction:
                        continue
                candidates.append(dict(class_name=LABEL_CLASSES[best], similarity=float(scores[best]),
                                       margin=margin, bbox_source_xyxy=list(map(float, (x, y, r, d)))))
    matches = []
    for candidate in sorted(candidates, key=lambda item: -item["similarity"]):
        if not any(_sticker_iou(candidate["bbox_source_xyxy"], other["bbox_source_xyxy"]) > .35
                   for other in matches):
            matches.append(candidate)
    return matches


def side_preview_candidates(bgr, model, primary, *, device, confidence):
    """Supplement the GUI only. Never add these observations to object association."""
    matches = match_sticker_references(bgr)
    extra = []
    close = None
    for ref in matches:
        box = ref["bbox_source_xyxy"]
        overlaps = [p for p in primary if _sticker_iou(box, p["bbox_source_xyxy"]) >= .35]
        if any(p["class_name"] == ref["class_name"] for p in overlaps):
            continue
        # Large prints occupy roughly a quarter of the short side of the current RGB frame.
        if not overlaps and min(box[2]-box[0], box[3]-box[1]) >= min(bgr.shape[:2]) / 4:
            if close is None:
                close = _detect_label15(bgr, model, device, confidence, 192, {})
            same = [p for p in close if p["class_name"] == ref["class_name"]
                    and _sticker_iou(box, p["bbox_xyxy"]) >= .50]
            if same:
                prediction = max(same, key=lambda p: p["confidence"])
                close.remove(prediction)
                ref.update(confidence=prediction["confidence"], reference_bbox_xyxy=box,
                           bbox_source_xyxy=prediction["bbox_xyxy"])
        # The close-up prediction can cover a different area than its reference contour.
        final_box = ref["bbox_source_xyxy"]
        neighbors = [item for item in (*primary, *extra)
                     if _sticker_iou(final_box, item["bbox_source_xyxy"]) >= .35]
        if any(item["class_name"] == ref["class_name"] for item in neighbors):
            continue
        ref["conflict"] = bool(neighbors)
        for item in extra:
            if _sticker_iou(final_box, item["bbox_source_xyxy"]) >= .35:
                item["conflict"] = True
        extra.append(ref)
    return dict(candidates=extra, close_pass=close is not None, diagnostic_only=True)


def infer_label15_frame(source_bgr, model, *, device="cpu", confidence=MIN_LABEL15_CONF, imgsz=640):
    """Display fine sticker classes on the full camera grid without inferring ownership."""
    import cv2

    if (not isinstance(source_bgr, np.ndarray) or source_bgr.dtype != np.uint8
            or source_bgr.ndim != 3 or source_bgr.shape[2] != 3 or not all(source_bgr.shape[:2])):
        raise ValueError("Expected a nonempty uint8 BGR image")
    if not _is_label15(model) or type(imgsz) is not int or imgsz < 1:
        raise ValueError("Full RGB preview requires a Label15 detector and positive imgsz")
    threshold = inference_confidence(confidence, "label_conf", label15=True)
    timings = {}
    detections = _detect_label15(source_bgr, model, device, threshold, imgsz, timings)
    annotated = source_bgr.copy()
    occupied = []
    color = (255, 220, 50)
    for detection in detections:
        detection.update(bbox_source_xyxy=detection["bbox_xyxy"], associated_shape_indices=[],
                         association_status="not_evaluated")
        box = tuple(map(int, detection["bbox_xyxy"]))
        cv2.rectangle(annotated, box[:2], box[2:], color, 2)
        text = f"{detection['class_name']} {detection['confidence']:.2f}"
        (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .5, 1)
        caption = _caption_box(box, annotated.shape, (width + 8, height + baseline + 6), occupied)
        occupied.append(caption)
        cv2.rectangle(annotated, caption[:2], caption[2:], (22, 25, 30), -1)
        cv2.putText(annotated, text, (caption[0] + 4, caption[1] + height + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)
    return dict(objects=[], label_detections=detections, annotated_bgr=annotated,
                timings=timings, fallback=dict(enabled=False, candidates=[]),
                recognition_mode="label15_full_rgb")


def infer_frame(source_bgr, shape_model, label_model=None, *, device="cpu", conf=MIN_INFERENCE_CONF,
                label_conf=None, imgsz=640, label_imgsz=640, roi=None, candidate_roi=None,
                shape_only=False, return_masks=False):
    """Infer and annotate one uint8 BGR frame without file or ledger writes.

    Callers own class-validated B/C/H and optional Label15 or legacy N/H/F models.
    Returns objects, annotated_bgr, timings and original-pixel ROI metadata.
    Input pixels stay unchanged; detection indices refer only to this frame.
    return_masks exposes the aligned masks in memory for the interactive viewer.
    shape_only skips handling inference and shows shape class/confidence alone.
    """
    import cv2

    if (not isinstance(source_bgr, np.ndarray) or source_bgr.dtype != np.uint8
            or source_bgr.ndim != 3 or source_bgr.shape[2] != 3
            or not all(source_bgr.shape[:2])):
        raise ValueError("source_bgr must be a nonempty uint8 HxWx3 BGR image")
    confidence = inference_confidence(conf, "conf")
    full_label = not shape_only and _is_label15(label_model)
    label_confidence = inference_confidence(label_conf, "label_conf", label15=full_label)
    # Low-confidence stickers stay visible without promoting uncertain object labels.
    association_confidence = max(MIN_INFERENCE_CONF, label_confidence)
    image_size, label_size = imgsz, label_imgsz
    if any(type(size) is not int or size < 1 for size in (image_size, label_size)):
        raise ValueError("imgsz and label_imgsz must be positive integers")
    source_rgb = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2RGB)
    height, width = source_rgb.shape[:2]
    requested_roi = roi
    roi = [0, 0, width, height] if roi is None else _box(roi, source_rgb.shape)
    if any(coordinate != int(coordinate) for coordinate in roi):
        raise ValueError("ROI must use integer source-image coordinates")
    roi = list(map(int, roi))
    rx0, ry0, rx1, ry1 = roi
    inference_bgr = source_bgr[ry0:ry1, rx0:rx1].copy()
    timings = {"unit": "milliseconds", "shape": {}, "handling": [],
               "scope": "one in-memory frame; cold first calls include predictor setup; excludes acquisition, display and model loading",
               "ultralytics_speed_scope": "per-call model-reported preprocess/inference/postprocess; excluded Python crop/ownership/caption and model loading"}
    pipeline_started = perf_counter()
    # Independent full-frame input, even if shape prediction later returns zero.
    # Legacy 3-class crop checkpoints remain explicitly readable for old runs.
    full_detections = []
    if full_label:
        full_detections = _detect_label15(source_bgr, label_model, device, label_confidence, label_size, timings)
    shape_result = _prediction(shape_model, inference_bgr, device=device, confidence=confidence,
                               imgsz=image_size, segment=True, timings=timings["shape"])
    shape_post_started = perf_counter()
    shapes = _detections(shape_result, SHAPE_CLASSES)
    roi_height, roi_width = inference_bgr.shape[:2]
    if shapes:
        if shape_result.masks is None:
            raise ValueError("Shape detections have no instance masks")
        mask_data = _array(shape_result.masks.data)
        if mask_data.shape != (len(shapes), roi_height, roi_width) or not np.all(np.isfinite(mask_data)):
            raise ValueError("retina_masks must return one finite mask per object on the original RGB grid")
        masks = mask_data > 0.5
        if any(not mask.any() for mask in masks):
            raise ValueError("A shape detection has an empty mask")
    else:
        masks = np.empty((0, roi_height, roi_width), dtype=bool)
    shapes, masks = restore_roi_prediction(shapes, masks, roi, source_rgb.shape)
    timings["shape_source_grid_postprocess_ms"] = (perf_counter() - shape_post_started) * 1000

    records, captions = [], []
    annotated = source_bgr.copy()
    shape_colors = ((70, 200, 70), (230, 180, 20), (190, 60, 220))
    if shape_only:
        for shape, mask in zip(shapes, masks):
            color = shape_colors[shape["class_id"]]
            annotated[mask] = (annotated[mask].astype(float) * .65 + np.asarray(color) * .35).astype(np.uint8)
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(annotated, contours, -1, color, 1)
    for index, shape in enumerate(shapes):
        crop_started = perf_counter()
        crop_box = object_crop_box(shape["bbox_xyxy"], source_rgb.shape, padding=8)
        x0, y0, x1, y1 = crop_box
        mask = masks[index]
        candidates = []
        label_timing = {"detection_index": index,
                        "crop_preparation_ms": (perf_counter() - crop_started) * 1000}
        if shape_only:
            handling = {"handling_label": "UNKNOWN", "label_status": "disabled",
                        "label_reason": "shape_only_requested", "label_confidence": None,
                        "best_candidate_confidence": None, "accepted_candidate_count": 0}
        elif label_model is None:
            handling = {"handling_label": "UNKNOWN", "label_status": "model_not_ready",
                        "label_reason": "label_model_not_configured", "label_confidence": None,
                        "best_candidate_confidence": None, "accepted_candidate_count": 0}
        elif full_label:
            for detection in full_detections:
                candidate = dict(detection_index=detection["detection_index"],
                    label_class_id=detection["class_id"], label=detection["class_name"],
                    confidence=detection["confidence"], bbox_crop_xyxy=detection["bbox_xyxy"],
                    input="original_full_RGB")
                candidates.append(assign_label_candidate(candidate, mask,
                    (other for j, other in enumerate(masks) if j != index), [0, 0, width, height], MIN_MASK_OVERLAP))
            handling = resolve_label_observation(candidates, association_confidence)
        else:
            crop_rgb = source_rgb[y0:y1, x0:x1].copy()
            label_timing["crop_preparation_ms"] = (perf_counter() - crop_started) * 1000
            label_result = _prediction(label_model, cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR),
                                       device=device, confidence=label_confidence, imgsz=label_size,
                                       timings=label_timing)
            post_started = perf_counter()
            for detection in _detections(label_result, HANDLING_CLASSES):
                candidate = {"detection_index": detection["detection_index"],
                             "label_class_id": detection["class_id"],
                             "label": detection["class_name"],
                             "confidence": detection["confidence"],
                             "bbox_crop_xyxy": detection["bbox_xyxy"]}
                candidates.append(assign_label_candidate(
                    candidate, mask, (other for j, other in enumerate(masks) if j != index),
                    crop_box, MIN_MASK_OVERLAP))
            handling = resolve_handling(candidates, label_confidence)
            label_timing["ownership_resolution_ms"] = (perf_counter() - post_started) * 1000
        label_timing["model_status"] = ("disabled" if shape_only else
                                        "supplied" if label_model is not None else "model_not_ready")
        timings["handling"].append(label_timing)
        records.append({
            "detection_index": shape["detection_index"],
            "shape_class_id": shape["class_id"], "shape_class": shape["class_name"],
            "shape_confidence": shape["confidence"], "bbox_source_xyxy": shape["bbox_xyxy"],
            "crop_source_xyxy": list(crop_box),
            "mask_pixel_count": int(np.count_nonzero(mask)),
            "mask_grid": "source_rgb", "handling_schema": LABEL_SCHEMA if full_label else HANDLING_SCHEMA,
            **handling, "label_candidates": candidates,
        })
        bx0, by0, bx1, by1 = map(int, shape["bbox_xyxy"])
        color = (shape_colors[shape["class_id"]] if shape_only else
                 (50, 210, 50) if handling["handling_label"] != "UNKNOWN" else (0, 170, 255))
        cv2.rectangle(annotated, (bx0, by0), (bx1, by1), color, 2)
        display_label = handling.get("label_class_name") or handling["handling_label"]
        text = (f"{shape['class_name']} {shape['confidence']:.2f}" if shape_only else
                f"{shape['class_name']} | label: {display_label}")
        if not shape_only and handling["label_confidence"] is not None:
            text += f" ({handling['label_confidence']:.2f})"
        captions.append(((bx0, by0, bx1, by1), text, color))

    fallback = dict(enabled=False, candidates=[])
    if candidate_roi is not None:
        fallback = hsv_candidates(source_bgr, candidate_roi)
        for item in fallback["candidates"]:
            bx0, by0, bx1, by1 = item["bbox_source_xyxy"]
            cv2.rectangle(annotated, (bx0, by0), (bx1-1, by1-1), (255, 180, 40), 1)
            captions.append(((bx0, by0, bx1, by1),
                             f"HSV candidate {item['candidate_index']} | UNKNOWN", (255, 180, 40)))

    occupied_captions = []
    for bbox, text, color in captions:
        (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        caption = _caption_box(bbox, source_rgb.shape, (text_width + 4, text_height + baseline + 6),
                               occupied_captions)
        occupied_captions.append(caption)
        cx0, cy0, cx1, cy1 = caption
        anchor_x = max(bbox[0], min((cx0 + cx1) // 2, bbox[2]))
        if cy0 >= bbox[3]:
            cv2.line(annotated, (anchor_x, bbox[3]), (anchor_x, cy0), color, 1)
        elif cy1 < bbox[1] - 5:
            cv2.line(annotated, (anchor_x, bbox[1]), (anchor_x, cy1), color, 1)
        cv2.rectangle(annotated, (cx0, cy0), (cx1, cy1), (20, 20, 20), -1)
        cv2.putText(annotated, text, (cx0 + 2, cy0 + text_height + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
                    cv2.LINE_AA)

    for detection in full_detections:
        if detection["confidence"] < association_confidence:
            associations, status = [], "low_confidence"
        else:
            associations = [r["detection_index"] for r in records if any(
                c["detection_index"] == detection["detection_index"] and c["owned"] for c in r["label_candidates"])]
            status = "unique" if len(associations) == 1 else "unassociated" if not associations else "ambiguous"
        detection.update(bbox_source_xyxy=detection["bbox_xyxy"], associated_shape_indices=associations,
                         association_status=status)
        if detection["confidence"] >= label_confidence:
            x0, y0, x1, y1 = map(int, detection["bbox_xyxy"])
            cv2.rectangle(annotated, (x0, y0), (x1, y1), (255, 210, 0), 1)
            cv2.putText(annotated, f"{detection['class_name']} {detection['confidence']:.2f}",
                        (x0, max(12, y0-3)), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 210, 0), 1, cv2.LINE_AA)

    timings["frame_pipeline_wall_ms"] = (perf_counter() - pipeline_started) * 1000
    return {"objects": records, "annotated_bgr": annotated, "timings": timings, "fallback": fallback,
            **({"shape_masks": masks} if return_masks else {}),
            "label_detections": full_detections, "label_association_conf": association_confidence,
            "recognition_mode": "shape_only" if shape_only else "independent_full_RGB_shape_and_label15" if full_label else "legacy_shape_and_handling_crop",
            "shape_roi_source_xyxy": roi, "roi_used": requested_roi is not None}


def run(args):
    """Run actual local-file inference and write a new annotated/YAML result.

    Required args: image, shape_model, out. Optional args: label_model=None,
    device='cpu', conf=.7, label_conf=None (model default), imgsz=640, label_imgsz=640.
    A supplied label checkpoint must be detect with exact Label15 or legacy N/H/F class order.
    An omitted checkpoint produces UNKNOWN/model_not_ready for every object.
    """
    # Keep these imports local: learning's CLI imports this module on demand.
    from .learning import class_names, configure_runtime_paths, load_yolo

    configure_runtime_paths(args.project_root)
    import cv2

    image_path = Path(args.image).expanduser().resolve()
    shape_path = Path(args.shape_model).expanduser().resolve()
    label_path = (Path(args.label_model).expanduser().resolve()
                  if getattr(args, "label_model", None) is not None else None)
    output = Path(args.out).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Prediction output already exists: {output}")
    for path in (image_path, shape_path, label_path):
        if path is not None and not path.is_file():
            raise FileNotFoundError(path)
    confidence = inference_confidence(getattr(args, "conf", None), "conf")
    requested_label_conf = getattr(args, "label_conf", None)
    image_size = getattr(args, "imgsz", 640)
    label_size = getattr(args, "label_imgsz", 640)
    if any(type(size) is not int or size < 1 for size in (image_size, label_size)):
        raise ValueError("imgsz and label_imgsz must be positive integers")
    device = getattr(args, "device", "cpu")
    timings = {"unit": "milliseconds", "shape": {}, "handling": [],
               "scope": "single offline frame; cold first calls include predictor setup; no warmup or camera/ROS latency",
               "ultralytics_speed_scope": "per-call model-reported preprocess/inference/postprocess; excluded Python crop/ownership/caption and model loading"}
    preparation_started = perf_counter()
    image_bytes = image_path.read_bytes()
    image_sha = hashlib.sha256(image_bytes).hexdigest()
    ledger_options = _ledger_options(args, image_sha)
    if ledger_options is not None:
        forbidden = {image_path, shape_path, label_path, Path(args.capture_context).expanduser().resolve(),
                     (output / "predictions.yaml").resolve()}
        if ledger_options["path"].resolve() in forbidden:
            raise ValueError("observation ledger must differ from all input and prediction paths")
        if output.resolve() == ledger_options["path"].resolve() or output.resolve() in ledger_options["path"].resolve().parents:
            raise ValueError("use a fixed observation ledger outside the new per-run prediction output")
    source_bgr = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if source_bgr is None:
        raise ValueError(f"Could not decode image: {image_path}")
    height, width = source_bgr.shape[:2]
    requested_roi = getattr(args, "roi", None)
    roi = [0, 0, width, height] if requested_roi is None else _box(requested_roi, source_bgr.shape)
    if any(coordinate != int(coordinate) for coordinate in roi):
        raise ValueError("ROI must use integer source-image coordinates")
    roi = list(map(int, roi))
    timings["input_preparation_ms"] = (perf_counter() - preparation_started) * 1000
    load_started = perf_counter()
    shape_sha = hashlib.sha256(shape_path.read_bytes()).hexdigest()
    label_sha = hashlib.sha256(label_path.read_bytes()).hexdigest() if label_path is not None else None
    request = None
    if ledger_options is not None:
        # Only legacy N/H/F observations can use the face ledger, including replays.
        legacy_conf = inference_confidence(requested_label_conf, "label_conf")
        request = {"image_sha256": image_sha, "shape_model_sha256": shape_sha,
                   "label_model_sha256": label_sha, "shape_roi_source_xyxy": roi,
                   "object_detection_index": ledger_options["object_detection_index"],
                   "conf": confidence, "label_conf": legacy_conf, "label_candidate_conf": legacy_conf,
                   "min_label_mask_overlap": MIN_MASK_OVERLAP, "label_ownership_policy": LABEL_OWNERSHIP_POLICY,
                   "imgsz": image_size, "label_imgsz": label_size, "device": str(device),
                   "letterbox": "square", "nms_iou": 0.45, "candidate_roi": getattr(args, "candidate_roi", None)}
    if ledger_options is not None and ledger_options["path"].exists():
        from .learning import read_yaml
        # The writer replaces a whole YAML atomically; readers see one snapshot.
        _, association = replay_face_observation(
            read_yaml(ledger_options["path"]), object_id=ledger_options["object_id"],
            face=ledger_options["face"], request=request, context=ledger_options["context"])
        if association is not None:
            result = _save_replay(output, ledger_options, association)
            print(f"Stored observation: {output / 'predictions.yaml'}")
            return result
    shape_model = load_yolo(shape_path)
    if hashlib.sha256(shape_path.read_bytes()).hexdigest() != shape_sha:
        raise ValueError("Shape checkpoint changed while loading; retry with a stable local file")
    if shape_model.task != "segment" or class_names(shape_model.names) != list(SHAPE_CLASSES):
        raise ValueError("shape_model must segment exact B/C/H classes in taxonomy order")
    label_model = load_yolo(label_path) if label_path is not None else None
    if label_path is not None and hashlib.sha256(label_path.read_bytes()).hexdigest() != label_sha:
        raise ValueError("Label checkpoint changed while loading; retry with a stable local file")
    if label_model is not None and (label_model.task != "detect"
            or class_names(label_model.names) not in (list(LABEL_CLASSES), list(HANDLING_CLASSES))):
        raise ValueError("label_model must detect label15, or an explicit legacy N/H/F checkpoint")
    full_label = _is_label15(label_model)
    if full_label and ledger_options is not None:
        raise ValueError("label15 observations retain fine classes; legacy N/H/F face ledger requires the Robot Decision adapter")
    label_confidence = inference_confidence(requested_label_conf, "label_conf", label15=full_label)
    timings["model_load_and_sha256_ms"] = (perf_counter() - load_started) * 1000
    frame = infer_frame(source_bgr, shape_model, label_model, device=device,
                        conf=confidence, label_conf=label_confidence,
                        imgsz=image_size, label_imgsz=label_size, roi=requested_roi,
                        candidate_roi=getattr(args, "candidate_roi", None))
    records, annotated = frame["objects"], frame["annotated_bgr"]
    for key in ("shape", "handling", "shape_source_grid_postprocess_ms", "frame_pipeline_wall_ms"):
        timings[key] = frame["timings"][key]
    if ledger_options is not None:
        if ledger_options["object_detection_index"] >= len(records):
            raise ValueError("explicit object-detection-index has no shape detection; object association is not observed")
        records[ledger_options["object_detection_index"]].update(
            object_id=ledger_options["object_id"], face=ledger_options["face"],
            association_source="explicit_cli_and_capture_context",
            observed_at_utc=ledger_options["context"]["observed_at_utc"])

    result = {
        "schema": "robot1-two-stage-prediction-v1", "status": "completed",
        "purpose": "offline_file_inference", "deployment_readiness": "not_assessed",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "image": str(image_path), "image_sha256": image_sha,
        "image_width": width, "image_height": height, "coordinate_grid": "source_rgb",
        "coordinate_convention": "xyxy_pixels_with_exclusive_upper_bounds",
        "shape_schema": CLASS_SCHEMA, "shape_classes": list(SHAPE_CLASSES),
        "handling_schema": HANDLING_SCHEMA, "handling_classes": list(HANDLING_CLASSES),
        "shape_model": _model_record(shape_path, shape_model, shape_sha),
        "label_model": _model_record(label_path, label_model, label_sha) if label_model is not None else None,
        "label_model_status": "supplied" if label_model is not None else "model_not_ready",
        "conf": confidence, "label_conf": label_confidence,
        "label_candidate_conf": label_confidence, "label_association_conf": frame["label_association_conf"],
        "min_label_mask_overlap": MIN_MASK_OVERLAP,
        "label_ownership_policy": LABEL_OWNERSHIP_POLICY,
        "crop_padding_pixels": 8, "imgsz": image_size, "label_imgsz": label_size,
        "letterbox": "square", "nms_iou": 0.45,
        "shape_roi_source_xyxy": roi, "roi_used": requested_roi is not None,
        "fallback": frame["fallback"],
        "recognition_mode": frame["recognition_mode"], "label_detections": frame["label_detections"],
        "label_schema": LABEL_SCHEMA if frame["recognition_mode"] == "independent_full_RGB_shape_and_label15" else HANDLING_SCHEMA,
        "label_classes": list(class_names(label_model.names)) if label_model is not None else list(LABEL_CLASSES),
        "roi_policy": "original pixels; shape boxes and masks translated exactly to source RGB; handling crops use source RGB",
        "device": device, "object_count": len(records), "objects": records,
        "annotated_image": "annotated.png",
    }
    result["timings"] = timings
    selected = records[ledger_options["object_detection_index"]] if ledger_options is not None else None
    result = _save_result(output, result, ledger_options, selected, request, annotated)
    print(f"Prediction: {output / 'predictions.yaml'}")
    return result
