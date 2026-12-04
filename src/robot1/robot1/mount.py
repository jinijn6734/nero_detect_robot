"""Estimate an overhead mount from measured tabletop points in a rectified RGB image."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from .camera import load_camera, pinhole


def _pixels(camera, values, count):
    uv = np.asarray(values, np.float64)
    if uv.shape != (count, 2) or not np.isfinite(uv).all():
        raise ValueError("Expected one finite rectified RGB UV pair per reference point")
    if np.any(uv < 0) or np.any(uv >= [camera["width"], camera["height"]]):
        raise ValueError("Pixels must lie in the calibrated RGB image")
    return uv


def _unvalidated():
    return dict(status="NOT_READY", reasons=["independent_validation_missing"],
                xy_error_m=None, z_error_m=None, direction_error_rad=None,
                max_direction_error_rad=None, per_height=None,
                acceptance=dict(evaluated=False, passed=None, limits=None))


def _point_set_rotation(reference, observed):
    ref = reference - reference.mean(axis=0)
    obs = observed - observed.mean(axis=0)
    if np.linalg.matrix_rank(ref) < 2 or np.linalg.matrix_rank(obs) < 2:
        return None, None
    # Translation is removed only for this rotation diagnostic. The original
    # fixed-fit XYZ delta remains the source of all position errors.
    u, _, vt = np.linalg.svd(ref.T @ obs)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ correction @ u.T
    rvec = cv2.Rodrigues(rotation)[0][:, 0]
    return float(np.linalg.norm(rvec)), rvec.tolist()


def _summary(values):
    largest = float(values.max())
    rms = largest * np.sqrt(np.mean(np.square(values / largest))) if largest else 0.0
    return dict(rms=float(rms), max=largest)


def _validate_holdout(camera, transform, fit_xy, measured):
    """Diagnose fixed-fit errors; the point-set rotation never corrects the fit."""
    if not isinstance(measured, dict):
        raise ValueError("validation must be an object")
    for name in ("calibration_id", "camera_optical_frame", "observed_utc"):
        if not isinstance(measured.get(name), str) or not measured[name].strip():
            raise ValueError(f"validation requires {name}")
    try:
        stamp = datetime.fromisoformat(measured["observed_utc"].replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("validation observed_utc must be an ISO 8601 timestamp") from exc
    if stamp.tzinfo is None:
        raise ValueError("validation observed_utc requires an explicit UTC offset")
    if measured.get("source") not in ("measured", "synthetic"):
        raise ValueError("validation source must be measured or synthetic")
    if measured.get("work_frame") != "work_surface":
        raise ValueError("The planar fit defines work_surface, not a cell, robot or TCP frame")
    if measured.get("units") != dict(position="m", pixel="rectified_rgb_pixel", direction="rad"):
        raise ValueError("validation units must declare m, rectified_rgb_pixel and rad")
    if measured.get("depth_semantics") != "rectified_rgb_optical_z":
        raise ValueError("validation depth_m must be rectified RGB optical Z, not native depth Z")
    reference = np.asarray(measured.get("reference_xyz_m"), np.float64)
    if reference.ndim != 2 or reference.shape[1] != 3 or len(reference) < 1 or not np.isfinite(reference).all():
        raise ValueError("validation requires finite reference_xyz_m points")
    uv = _pixels(camera, measured.get("pixel_uv"), len(reference))
    depth = np.asarray(measured.get("depth_m"), np.float64)
    if depth.shape != (len(reference),) or not np.isfinite(depth).all() or np.any(depth <= 0):
        raise ValueError("validation requires positive finite color optical depth_m per point")
    # These tolerances only detect numerical duplicates, never physical acceptance.
    if any(np.allclose(reference[i], reference[j], rtol=0, atol=1e-9)
           for i in range(len(reference)) for j in range(i)):
        raise ValueError("Independent reference points must not be duplicates")
    if any(np.allclose(point[:2], xy, rtol=0, atol=1e-9) for point in reference for xy in fit_xy):
        raise ValueError("Independent reference XY positions must not reuse fitting points, even at another height")
    if len(np.unique(np.column_stack((uv, depth)), axis=0)) != len(uv):
        raise ValueError("Independent UV/depth observations must not be duplicates")
    xyz_camera = np.column_stack(((uv - [camera["cx"], camera["cy"]]) /
                                  [camera["fx"], camera["fy"]] * depth[:, None], depth))
    observed = xyz_camera @ transform[:3, :3].T + transform[:3, 3]
    if not np.isfinite(observed).all():
        raise ValueError("validation deprojection overflowed")
    delta = observed - reference
    xy_error = np.hypot(delta[:, 0], delta[:, 1])
    z_error = np.abs(delta[:, 2])
    if not np.isfinite(xy_error).all() or not np.isfinite(z_error).all():
        raise ValueError("validation errors overflowed")
    ref_centered = reference - reference.mean(axis=0)
    reasons = []
    if len(reference) < 4:
        reasons.append("fewer_than_four_independent_points")
    if np.linalg.matrix_rank(ref_centered[:, :2]) < 2:
        reasons.append("independent_xy_does_not_span_area")
    rounded_heights = np.round(reference[:, 2], 9)
    heights = np.unique(rounded_heights)
    if len(heights) < 2:
        reasons.append("independent_points_need_at_least_two_heights")
    direction, rotation_vector = _point_set_rotation(reference, observed)
    if direction is None:
        reasons.append("point_set_direction_unobservable")
    per_height = []
    directions = [] if direction is None else [direction]
    for height in heights:
        selected = rounded_heights == height
        angle, vector = _point_set_rotation(reference[selected], observed[selected])
        if angle is None:
            reasons.append(f"height_{height:g}_point_set_direction_unobservable")
        else:
            directions.append(angle)
        per_height.append(dict(reference_z_m=float(height), correspondences=int(selected.sum()),
            xy_error_m=_summary(xy_error[selected]), z_error_m=_summary(z_error[selected]),
            direction_error_rad=angle, direction_rotation_vector_rad=vector))
    max_direction = max(directions) if direction is not None and all(
        item["direction_error_rad"] is not None for item in per_height) else None
    limits = measured.get("limits")
    acceptance = dict(evaluated=False, passed=None, limits=limits)
    if limits is None:
        reasons.append("acceptance_limits_missing")
    else:
        names = ("max_xy_m", "max_z_m", "max_direction_rad")
        if not isinstance(limits, dict) or set(limits) != set(names):
            raise ValueError("validation limits require max_xy_m, max_z_m and max_direction_rad together")
        if any(isinstance(limits[n], bool) or not isinstance(limits[n], (int, float)) or
               not np.isfinite(limits[n]) or limits[n] <= 0 for n in names):
            raise ValueError("validation limits must be positive finite m/rad values")
        if not reasons:
            acceptance.update(evaluated=True, passed=bool(xy_error.max() <= limits["max_xy_m"] and
                              z_error.max() <= limits["max_z_m"] and max_direction <= limits["max_direction_rad"]))
    if measured["source"] != "measured" or camera.get("source") != "device":
        reasons.append("synthetic_or_example_input_is_not_measured_calibration")
    status = "NOT_READY" if reasons else "PASS" if acceptance["passed"] else "FAIL"
    return dict(status=status, reasons=reasons, correspondences=len(reference),
                scope="camera_optical_to_work_surface_only", provenance={
                    key: measured[key] for key in ("calibration_id", "source", "work_frame",
                        "camera_optical_frame", "observed_utc", "units", "depth_semantics")},
                reference_heights_m=heights.tolist(), reference_xy_span_m=np.ptp(reference[:, :2], axis=0).tolist(),
                xy_error_m=_summary(xy_error), z_error_m=_summary(z_error),
                direction_error_rad=direction, direction_rotation_vector_rad=rotation_vector,
                max_direction_error_rad=max_direction, per_height=per_height,
                direction_definition="reference_to_observed_point_set_rotation; diagnostic_only; not_object_or_TCP_pose",
                observed_work_xyz_m=observed.tolist(), error_work_xyz_m=delta.tolist(), acceptance=acceptance)


def fit(camera, xy_m, pixel_uv, max_rms_px=1.0, *, validation=None):
    xy = np.asarray(xy_m, np.float64)
    uv = np.asarray(pixel_uv, np.float64)
    if not (xy.ndim == 2 and xy.shape[1] == 2 and xy.shape == uv.shape and len(xy) >= 4):
        raise ValueError("Provide at least four corresponding XY (m) and UV (rectified pixels) pairs")
    if not np.isfinite(xy).all() or not np.isfinite(uv).all() or not np.isfinite(max_rms_px) or max_rms_px <= 0:
        raise ValueError("Expected finite measurements and a positive RMS threshold")
    _pixels(camera, uv, len(xy))
    if len(np.unique(xy, axis=0)) != len(xy) or len(np.unique(uv, axis=0)) != len(uv):
        raise ValueError("Fitting XY and pixel correspondences must not contain duplicates")
    if np.linalg.matrix_rank(xy - xy.mean(axis=0)) < 2:
        raise ValueError("Tabletop points must span an area")
    points = np.column_stack((xy, np.zeros(len(xy))))
    k = pinhole(camera)
    candidates = []
    # IPPE can degenerate for an exactly frontal, symmetric planar target.
    # Retain its solution preference; use OpenCV's planar iterative initializer
    # only when IPPE yields no valid overhead pose.
    for method in (cv2.SOLVEPNP_IPPE, cv2.SOLVEPNP_ITERATIVE):
        ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(points, uv, k, None, flags=method)
        if not ok:
            continue
        for r, t in zip(rvecs, tvecs):
            # A planar fit can have two pose solutions. Choose a front-facing,
            # downward-looking solution using image residuals after refinement.
            if not np.isfinite(r).all() or not np.isfinite(t).all():
                continue
            r, t = cv2.solvePnPRefineLM(points, uv, k, None, r.copy(), t.copy())
            rot = cv2.Rodrigues(r)[0]
            origin = -rot.T @ t[:, 0]
            if (not np.isfinite(rot).all() or not np.isfinite(origin).all() or
                    origin[2] <= 0 or rot[2, 2] >= 0 or np.any((points @ rot.T + t[:, 0])[:, 2] <= 0)):
                continue
            reproj = cv2.projectPoints(points, r, t, k, None)[0].reshape(-1, 2)
            rms = np.sqrt(np.square(reproj - uv).sum(axis=1).mean())
            if not np.isfinite(rms):
                continue
            camera_to_work = np.eye(4)
            camera_to_work[:3, :3], camera_to_work[:3, 3] = rot.T, origin
            candidates.append((rms, camera_to_work))
        if candidates:
            break
    if not candidates:
        raise ValueError("Camera is not above the work surface looking down")
    rms, transform = min(candidates, key=lambda item: item[0])
    if rms > max_rms_px:
        raise ValueError(f"Reprojection RMS {rms:.2f} px exceeds {max_rms_px:.2f} px")
    result = dict(T_work_from_camera=transform.tolist(), reprojection_rms_px=float(rms),
                  nominal_optical_height_m=float(transform[2, 3]), correspondences=len(xy))
    if validation is not None:
        result["validation"] = _validate_holdout(camera, transform, xy, validation)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--points", type=Path, required=True,
                        help="YAML (legacy JSON accepted) with xy_m/pixel_uv and optional independent validation observations")
    parser.add_argument("--max-rms-px", type=float, default=1.0)
    parser.add_argument("--allow-example", action="store_true", help="Allow a simulation-only camera profile")
    a = parser.parse_args()
    profile = load_camera(a.camera, allow_example=a.allow_example)
    raw = a.points.read_text()
    try:
        measured = json.loads(raw)
    except json.JSONDecodeError:
        measured = yaml.safe_load(raw)
    result = fit(profile, measured["xy_m"], measured["pixel_uv"], a.max_rms_px,
                 validation=measured.get("validation"))
    result.setdefault("validation", _unvalidated())
    result["provenance"] = dict(camera_profile_path=str(a.camera.resolve()),
        camera_profile_sha256=hashlib.sha256(a.camera.read_bytes()).hexdigest(),
        camera_profile_source=profile["source"], camera_serial=profile.get("serial"),
        points_path=str(a.points.resolve()), points_sha256=hashlib.sha256(a.points.read_bytes()).hexdigest(),
        fit_frame="work_surface", fit_input_units=dict(xy_m="m", pixel_uv="rectified_rgb_pixel"),
        fit_xy_span_m=np.ptp(np.asarray(measured["xy_m"], np.float64), axis=0).tolist(),
        reprojection_scope="fitting_points_only; not_independent_metric_accuracy")
    print(yaml.safe_dump(result, allow_unicode=True, sort_keys=False), end="")


if __name__ == "__main__":
    main()
