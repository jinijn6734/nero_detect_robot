"""Explicit, provenance-preserving metre profiles; never infer units at runtime."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
from datetime import datetime

import numpy as np
import yaml
from robot1.taxonomy import ASSET_IDS
from robot1.support_plane import plane_frame


def load_support_plane_profile(path, *, work_frame, calibration_id, camera_profile="", allow_synthetic=False):
    """Load A-validated empty-board RANSAC evidence; caller checks runtime K/TF."""
    try:
        raw = Path(path).read_bytes()
        data = yaml.safe_load(raw)
        if (data["schema"] != "robot1-support-plane-v1" or data["units"] != "m"
                or data["work_frame"] != work_frame or data["calibration_id"] != calibration_id
                or not data["camera_optical_frame"].strip() or data["empty_board_confirmed"] is not True):
            raise ValueError("support_plane_context_mismatch")
        moment = datetime.fromisoformat(data["observed_utc"].replace("Z", "+00:00"))
        if moment.utcoffset() is None:
            raise ValueError("support_plane_timestamp_missing_timezone")
        source = data["source"]
        validation = data["independent_validation"]
        if (source not in ("measured", "synthetic") or validation["status"] != "PASS"
                or validation["source"] != source or (source == "synthetic" and not allow_synthetic)):
            raise ValueError("support_plane_independent_validation_not_ready")
        alignment = data["plane_alignment"]
        limits = alignment["limits"]
        plane_frame(data["plane"])
        normal, offset = np.asarray(data["plane"]["normal_work"]), float(data["plane"]["offset_m"])
        distance, tilt = abs(offset), float(np.arccos(np.clip(normal[2], -1, 1)))
        numbers = [limits["max_origin_distance_m"], limits["max_normal_tilt_rad"],
                   alignment["distance_from_work_origin_m"], alignment["normal_tilt_rad"]]
        if (not np.isfinite(numbers).all() or min(numbers[:2]) <= 0
                or alignment["passed"] is not True or distance > numbers[0] or tilt > numbers[1]
                or not np.isclose(distance, numbers[2], atol=1e-8)
                or not np.isclose(tilt, numbers[3], atol=1e-8)):
            raise ValueError("support_plane_A_B_alignment_failed")
        fit = data["fit"]
        fit_values = [fit["inlier_fraction"], fit["residual_rms_m"], fit["residual_p95_m"],
                      fit["distance_threshold_m"], fit["min_inlier_ratio"], fit["max_rms_m"]]
        if (fit["method"] != "ransac" or not np.isfinite(fit_values).all()
                or not 0 < fit["min_inlier_ratio"] <= fit["inlier_fraction"] <= 1
                or not 0 <= fit["residual_rms_m"] <= fit["max_rms_m"]
                or not 0 <= fit["residual_p95_m"] <= fit["distance_threshold_m"]
                or min(fit["distance_threshold_m"], fit["max_rms_m"]) <= 0
                or not 32 <= fit["inliers"] <= fit["points"]):
            raise ValueError("support_plane_fit_quality_failed")
        k, tf = np.asarray(data["K_rect"], float).reshape(3, 3), np.asarray(data["T_work_from_camera"], float)
        if (not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
                or not np.allclose(k, [[k[0, 0], 0, k[0, 2]], [0, k[1, 1], k[1, 2]], [0, 0, 1]])
                or tf.shape != (4, 4) or not np.isfinite(tf).all()
                or not np.allclose(tf[3], [0, 0, 0, 1])
                or not np.allclose(tf[:3, :3].T @ tf[:3, :3], np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(tf[:3, :3]), 1, atol=1e-6)
                or len(data["rgb_grid"]) != 2
                or any(type(n) is not int or n <= 0 for n in data["rgb_grid"])):
            raise ValueError("support_plane_invalid_camera_context")
        if not camera_profile:
            raise ValueError("support_plane_camera_profile_missing")
        from robot1.camera import load_camera, pinhole
        camera_raw = Path(camera_profile).read_bytes()
        camera = load_camera(camera_profile, allow_example=source == "synthetic" and allow_synthetic)
        if (hashlib.sha256(camera_raw).hexdigest() != data["camera_profile_sha256"]
                or (source == "measured" and camera["source"] != "device")
                or data["rgb_grid"] != [camera["width"], camera["height"]]
                or not np.allclose(k, pinhole(camera), atol=1e-4, rtol=0)):
            raise ValueError("support_plane_camera_profile_mismatch")
        data["profile_sha256"] = hashlib.sha256(raw).hexdigest()
        return data, ""
    except FileNotFoundError:
        return None, "support_plane_profile_missing"
    except ValueError as error:
        return None, str(error)
    except (OSError, KeyError, TypeError, AttributeError, yaml.YAMLError):
        return None, "support_plane_profile_invalid"


def load_profile(path):
    if not path:
        return {}, "", "", "", "missing_geometry_profile"
    try:
        raw = Path(path).read_bytes()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = yaml.safe_load(raw)
        if (data["schema"] != "robot1-dimensions-v1" or data["units"] != "m"
                or data["profile_type"] not in ("source_stl", "measured")
                or not isinstance(data["source"], str) or not data["source"].strip()):
            raise ValueError("Invalid profile metadata")
        dims = {}
        for name, values in data["dimensions_m"].items():
            a = np.asarray(values, dtype=float)
            if name not in ASSET_IDS or a.shape != (3,) or not np.isfinite(a).all() or min(a) <= 0:
                raise ValueError("Invalid dimensions")
            dims[name] = a
        return dims, data["profile_type"], data["source"], hashlib.sha256(raw).hexdigest(), ""
    except FileNotFoundError:
        return {}, "", "", "", "missing_geometry_profile"
    except (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError):
        return {}, "", "", "", "invalid_geometry_profile"


def source_stl_profile(reference):
    dimensions, hashes = {}, {}
    dtype = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("tag", "<u2")])
    for name in ASSET_IDS:
        raw = (reference / "objects" / f"{name}.stl").read_bytes()
        count, = struct.unpack_from("<I", raw, 80)
        if not count or len(raw) != 84 + count * 50:
            raise ValueError(f"Invalid binary STL: {name}")
        points = np.frombuffer(raw, dtype=dtype, offset=84)["v"].reshape(-1, 3).astype(float)
        if not np.isfinite(points).all():
            raise ValueError(f"Nonfinite STL coordinates: {name}")
        dimensions[name] = (np.ptp(points, axis=0) * .001).tolist()
        hashes[name] = hashlib.sha256(raw).hexdigest()
    return dict(schema="robot1-dimensions-v1", units="m", profile_type="source_stl",
                source=f"{reference}/objects/*.stl; source coordinates assumed mm; physical dimensions unverified",
                dimensions_m=dimensions, source_stl_sha256=hashes)


def main():
    p = argparse.ArgumentParser(description="Create a source-STL profile, preserving source hashes and mm assumption.")
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="Output YAML profile (.yaml/.yml)")
    args = p.parse_args()
    if args.out.resolve().suffix.lower() not in (".yaml", ".yml"):
        p.error("--out must end in .yaml or .yml; legacy JSON profiles are read-only")
    profile = source_stl_profile(args.reference)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(yaml.safe_dump(profile, allow_unicode=True, sort_keys=False))


if __name__ == "__main__":
    main()
