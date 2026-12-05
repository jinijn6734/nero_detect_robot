"""Shared N/H/F detection classes and original RGB crop coordinates.

N/H/F describe handling stickers, independently of the B/C/H object shapes.
Crop boxes use original image pixels with an exclusive right/bottom endpoint;
both synthetic export and inference retain the RGB background inside this box.
"""

import math
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from numbers import Integral

import numpy as np


HANDLING_CLASSES = ("N", "H", "F")
HANDLING_SCHEMA = "robot1-handling-v1"
HANDLING_EXPORT_VERSION = "robot1-handling-export-v1"
OBJECT_FACES = ("original_top", "original_bottom")
OBSERVATION_SCHEMA = "robot1-handling-observations-v1"


def object_crop_box(bbox_xyxy, image_shape, padding=8):
    """Validate, round outward and clip an object bbox to its original RGB grid.

    ``image_shape`` accepts ``(height, width)`` or an image's full ``shape``.
    Fractional detector coordinates are rounded outward before integer padding.
    Empty, nonfinite or completely off-image boxes are rejected, not fabricated.
    """
    try:
        image_shape = tuple(image_shape)
    except TypeError as exc:
        raise ValueError("image_shape must contain height and width") from exc
    if (len(image_shape) < 2
            or any(not isinstance(v, Integral) or isinstance(v, bool) or v <= 0
                   for v in image_shape[:2])):
        raise ValueError("image_shape must begin with positive integer height and width")
    if not isinstance(padding, Integral) or isinstance(padding, bool) or padding < 0:
        raise ValueError("crop padding must be a nonnegative integer")
    padding = int(padding)
    try:
        box = np.asarray(bbox_xyxy, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("object bbox must contain four finite pixel coordinates") from exc
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError("object bbox must contain four finite pixel coordinates")
    x0, y0, x1, y1 = box
    h, w = image_shape[:2]
    if x1 <= x0 or y1 <= y0 or x1 <= 0 or y1 <= 0 or x0 >= w or y0 >= h:
        raise ValueError("object bbox must have positive area overlapping the image")
    return (max(0, math.floor(x0) - padding), max(0, math.floor(y0) - padding),
            min(int(w), math.ceil(x1) + padding), min(int(h), math.ceil(y1) + padding))


def _required_text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be an explicit nonempty string")
    return value


def capture_context(value, *, object_id, image_sha256):
    """Validate externally supplied identity and acquisition evidence.

    Face names describe the object's original orientation; a camera view role
    never determines or flips them. This is an offline record, not ROS capture
    completion or physical ownership evidence.
    """
    if not isinstance(value, dict):
        raise ValueError("capture context must be a YAML mapping")
    context = deepcopy(value)
    for key in ("object_instance_id", "task_id", "capture_request_id",
                "coordinator_epoch", "coordinator_boot_id", "participant_boot_id",
                "calibration_id", "view_role", "image_frame_id", "image_sha256",
                "observed_at_utc", "association_evidence"):
        _required_text(context.get(key), key)
    if context["object_instance_id"] != _required_text(object_id, "object_id"):
        raise ValueError("capture object_instance_id differs from explicit object_id")
    if context["image_sha256"] != image_sha256:
        raise ValueError("capture image_sha256 differs from the actual source RGB file")
    attempt = context.get("attempt_seq")
    if type(attempt) is not int or attempt < 1:
        raise ValueError("capture attempt_seq must be a positive integer")
    try:
        stamp = datetime.fromisoformat(context["observed_at_utc"].replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("observed_at_utc must be an ISO 8601 timestamp with timezone") from exc
    if stamp.tzinfo is None or stamp.utcoffset().total_seconds() != 0:
        raise ValueError("observed_at_utc must include a UTC timezone")
    context["observed_at_utc"] = stamp.astimezone(timezone.utc).isoformat()
    for key in ("index_seq", "view_seq"):
        if key in context and (type(context[key]) is not int or context[key] < 0):
            raise ValueError(f"{key} must be a nonnegative integer")
    review = context.get("face_observation")
    if review is not None:
        if not isinstance(review, dict) or review.get("status") not in ("not_present", "occluded", "unreadable"):
            raise ValueError("face_observation status must be not_present, occluded or unreadable")
        if review.get("source") != "manual_review" or review.get("manually_confirmed") is not True:
            raise ValueError("face_observation requires source: manual_review and manually_confirmed: true")
        _required_text(review.get("evidence"), "face_observation.evidence")
    return context


def face_observation(record, context):
    """Keep absence, occlusion and unreadable evidence separate from a label."""
    inferred = record["handling_label"]
    status = "recognized" if inferred in HANDLING_CLASSES else "unreadable"
    reason = record["label_reason"]
    review = context.get("face_observation")
    if review is not None:
        status, reason = review["status"], review["evidence"]
        if status == "not_present" and inferred in HANDLING_CLASSES:
            status, reason = "conflict", "manual_absence_disagrees_with_owned_label_detection"
    label = inferred if status == "recognized" else "UNKNOWN"
    return {"status": status, "handling_label": label,
            "confidence": record["label_confidence"] if status == "recognized" else None,
            "reason": reason, "inference_status": record["label_status"],
            "inferred_label": inferred, "inferred_confidence": record["label_confidence"],
            "observed_at_utc": context["observed_at_utc"],
            "capture_request_id": context["capture_request_id"],
            "attempt_seq": context["attempt_seq"], "capture_context": deepcopy(context)}


def _face_summary(observations):
    if not observations:
        return {"status": "not_observed", "handling_label": "UNKNOWN", "confidence": None,
                "latest_observation": None, "capture_request_ids": []}
    labels = {item["handling_label"] for item in observations if item["status"] == "recognized"}
    absent = any(item["status"] == "not_present" for item in observations)
    conflict = (any(item["status"] == "conflict" for item in observations)
                or len(labels) > 1 or bool(labels and absent))
    latest = observations[-1]
    if conflict:
        status, label, confidence = "conflict", "UNKNOWN", None
    elif labels:
        status, label = "recognized", next(iter(labels))
        confidence = max(item["confidence"] for item in observations if item["status"] == "recognized")
    elif absent:
        status, label, confidence = "not_present", "UNKNOWN", None
    else:
        status, label, confidence = latest["status"], "UNKNOWN", None
    return {"status": status, "handling_label": label, "confidence": confidence,
            "latest_observation": deepcopy(latest),
            "capture_request_ids": [item["capture_request_id"] for item in observations]}


def replay_face_observation(ledger, *, object_id, face, request, context):
    """Read a saved capture without running inference again."""
    import yaml

    if (not isinstance(ledger, dict) or ledger.get("schema") != OBSERVATION_SCHEMA
            or not isinstance(ledger.get("objects"), dict) or not isinstance(ledger.get("captures"), dict)):
        raise ValueError("unsupported or malformed observation ledger")
    digest = sha256(yaml.safe_dump({"object_id": object_id, "face": face, "request": request,
                                    "capture_context": context}, sort_keys=True).encode()).hexdigest()
    previous = ledger["captures"].get(context["capture_request_id"])
    if previous is not None and previous["request_sha256"] != digest:
        raise ValueError("capture_request_id reused with different identity, face or request context")
    association = ({"replayed": True, "observation": deepcopy(previous["observation"]),
                    "current_object": deepcopy(ledger["objects"][object_id])} if previous is not None else None)
    return digest, association


def merge_face_observation(ledger, *, object_id, face, request, observation):
    """Return a copied YAML ledger with one explicit physical-object association.

    Capture IDs are globally unique within this ledger. A replay returns the
    saved observation; context, identity, model or input changes under that ID
    are rejected. Reboots/epoch changes and old attempts require reconciliation.
    Opposing readable labels remain conflict rather than being overwritten.
    """
    _required_text(object_id, "object_id")
    if face not in OBJECT_FACES:
        raise ValueError("face must name original_top or original_bottom")
    context = observation["capture_context"]
    if context["object_instance_id"] != object_id:
        raise ValueError("observation identity differs from explicit object_id")
    if observation["status"] not in ("recognized", "not_present", "occluded", "unreadable", "conflict"):
        raise ValueError("unsupported face observation status")
    if (observation["status"] == "recognized") != (observation["handling_label"] in HANDLING_CLASSES):
        raise ValueError("only recognized observations may carry N/H/F")
    if observation["status"] == "recognized":
        score = observation["confidence"]
        if not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("recognized confidence must be finite and between zero and one")
    value = deepcopy(ledger) if ledger is not None else {
        "schema": OBSERVATION_SCHEMA, "purpose": "offline_explicit_object_face_observations",
        "objects": {}, "captures": {}}
    digest, replayed = replay_face_observation(value, object_id=object_id, face=face,
                                               request=request, context=context)
    capture_id = context["capture_request_id"]
    if replayed is not None:
        return value, replayed
    identity_keys = ("task_id", "coordinator_epoch", "coordinator_boot_id", "participant_boot_id")
    identity = {key: context[key] for key in identity_keys}
    obj = value["objects"].get(object_id)
    if obj is None:
        obj = {"object_id": object_id, "identity_context": identity, "observations": [],
               "faces": {name: _face_summary([]) for name in OBJECT_FACES}}
        value["objects"][object_id] = obj
    elif obj["identity_context"] != identity:
        raise ValueError("object task/epoch/boot context changed; explicit reconciliation required")
    same_face = [item for item in obj["observations"] if item["face"] == face]
    if same_face:
        previous_observation = same_face[-1]
        if context["attempt_seq"] <= previous_observation["attempt_seq"]:
            raise ValueError("new capture_request_id requires a larger attempt_seq for this face")
        if datetime.fromisoformat(context["observed_at_utc"]) <= datetime.fromisoformat(previous_observation["observed_at_utc"]):
            raise ValueError("new face observation is not newer than the stored acquisition time")
    stored = {**deepcopy(observation), "face": face, "request": deepcopy(request)}
    obj["observations"].append(stored)
    obj["faces"][face] = _face_summary(same_face + [stored])
    summaries = list(obj["faces"].values())
    labels = {item["handling_label"] for item in summaries if item["status"] == "recognized"}
    if any(item["status"] == "conflict" for item in summaries) or len(labels) > 1:
        status, label = "conflict", "UNKNOWN"
    elif labels:
        status, label = "recognized", next(iter(labels))
    elif all(item["status"] == "not_present" for item in summaries):
        status, label = "not_present", "UNKNOWN"
    elif all(item["status"] == "not_observed" for item in summaries):
        status, label = "not_observed", "UNKNOWN"
    elif any(item["status"] == "unreadable" for item in summaries):
        status, label = "unreadable", "UNKNOWN"
    elif any(item["status"] == "occluded" for item in summaries):
        status, label = "occluded", "UNKNOWN"
    else:
        status, label = "incomplete", "UNKNOWN"
    obj.update(status=status, handling_label=label,
               confidence=max((item["confidence"] for item in summaries if item["status"] == "recognized"), default=None)
               if status == "recognized" else None,
               both_faces_observed=all(item["status"] != "not_observed" for item in summaries))
    value["captures"][capture_id] = {"request_sha256": digest, "object_id": object_id,
                                      "face": face, "observation": stored}
    return value, {"replayed": False, "observation": deepcopy(stored), "current_object": deepcopy(obj)}
