"""Import native D435i RGB CameraInfo; native depth remains NOT_READY."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from .camera import validate_camera


CONVENTIONS = ("none", "brown_conrady", "modified_brown_conrady", "inverse_brown_conrady")


def _numbers(values, size, name):
    if (not isinstance(values, (list, tuple)) or len(values) != size
            or any(isinstance(v, (bool, str)) or not isinstance(v, (int, float)) for v in values)):
        raise ValueError(f"{name} must contain {size} numeric values in row-major order")
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains nonfinite values")
    return array


def _pinhole(k, width, height, name):
    expected = np.array([[k[0, 0], 0, k[0, 2]], [0, k[1, 1], k[1, 2]], [0, 0, 1]])
    if (not np.array_equal(k, expected) or min(k[0, 0], k[1, 1]) <= 0
            or not 0 <= k[0, 2] < width or not 0 <= k[1, 2] < height):
        raise ValueError(f"{name} must be a calibrated zero-skew pinhole matrix with an in-image principal point")


def validate_info(info):
    """Restrict CameraInfo to the native-size, monocular optical-frame contract."""
    width, height = info["width"], info["height"]
    if any(type(v) is not int or v <= 0 for v in (width, height)):
        raise ValueError("CameraInfo width/height must be positive native RGB integers")
    if "header" in info and (not isinstance(info["header"], dict)
                             or not isinstance(info["header"].get("frame_id"), str)):
        raise ValueError("CameraInfo header must contain a string optical frame_id")
    k = _numbers(info["k"], 9, "K").reshape(3, 3)
    d = _numbers(info["d"], 5, "D")
    r = _numbers(info["r"], 9, "R").reshape(3, 3)
    p = _numbers(info["p"], 12, "P").reshape(3, 4)
    _pinhole(k, width, height, "K")
    _pinhole(p[:, :3], width, height, "P[:, :3]")
    if not np.array_equal(r, np.eye(3)):
        raise ValueError("Only identity CameraInfo.R is supported; rotated axial depth needs a different adapter")
    if np.any(p[:, 3] != 0):
        raise ValueError("Only monocular RGB P with Tx=Ty=Tz=0 is supported")
    if info["distortion_model"] not in ("plumb_bob", "none", *CONVENTIONS[1:]):
        raise ValueError("Only five-coefficient Brown RGB distortion or none is supported")
    if info["distortion_model"] == "none" and np.any(d):
        raise ValueError("CameraInfo distortion_model=none cannot have nonzero D")
    if any(type(info[key]) is not int or info[key] not in (0, 1) for key in ("binning_x", "binning_y")):
        raise ValueError("Binned CameraInfo is unsupported; provide the native RGB mode")
    roi = info["roi"]
    if (not isinstance(roi, dict)
            or any(type(roi.get(key)) is not int for key in ("x_offset", "y_offset", "width", "height"))
            or roi["x_offset"] != 0 or roi["y_offset"] != 0
            or (roi["width"], roi["height"]) not in ((0, 0), (width, height))
            or roi.get("do_rectify") is not False):
        raise ValueError("Cropped/rectified ROI is unsupported; provide full native RGB CameraInfo")
    return info


def parse_camera_info(document):
    """Accept one ROS 1/2 echo object or camera_calibration_parsers YAML object."""
    if not isinstance(document, dict):
        raise ValueError("Expected one CameraInfo mapping")
    calibration = "camera_matrix" in document
    if calibration and any(key in document for key in ("k", "K", "d", "D", "r", "R", "p", "P", "width", "height")):
        raise ValueError("Mixed ROS echo and calibration YAML fields are ambiguous")
    if not calibration and any(key in document for key in
                               ("image_width", "image_height", "distortion_coefficients",
                                "rectification_matrix", "projection_matrix")):
        raise ValueError("Mixed ROS echo and calibration YAML fields are ambiguous")
    if calibration:
        def matrix(name, rows, cols):
            value = document[name]
            if not isinstance(value, dict) or (value.get("rows"), value.get("cols")) != (rows, cols):
                raise ValueError(f"{name} must declare rows={rows}, cols={cols}")
            return value["data"]

        info = dict(width=document["image_width"], height=document["image_height"],
                    k=matrix("camera_matrix", 3, 3), d=matrix("distortion_coefficients", 1, 5),
                    r=matrix("rectification_matrix", 3, 3), p=matrix("projection_matrix", 3, 4))
    else:
        info = dict(width=document["width"], height=document["height"])
        for key in ("k", "d", "r", "p"):
            if key in document and key.upper() in document:
                raise ValueError(f"Duplicate {key}/{key.upper()} fields are ambiguous")
            info[key] = document[key] if key in document else document[key.upper()]
    info.update(distortion_model=document["distortion_model"],
                binning_x=document.get("binning_x", 0), binning_y=document.get("binning_y", 0),
                roi=document.get("roi", dict(x_offset=0, y_offset=0, width=0, height=0, do_rectify=False)))
    for key in ("header", "camera_name"):
        if key in document:
            info[key] = document[key]
    return validate_info(info)


def _unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"Duplicate input key {key!r}")
        out[key] = value
    return out


def _finite_metadata(value):
    if isinstance(value, dict):
        for item in value.values():
            _finite_metadata(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _finite_metadata(item)
    elif isinstance(value, float) and not np.isfinite(value):
        raise ValueError("CameraInfo metadata must not contain nonfinite numbers")


def _read_document(payload):
    try:
        return json.loads(payload, object_pairs_hook=_unique_pairs)
    except json.JSONDecodeError:
        class UniqueLoader(yaml.SafeLoader):
            pass

        def mapping(loader, node):
            return _unique_pairs((loader.construct_object(key), loader.construct_object(value))
                                 for key, value in node.value)

        UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
        try:
            documents = [doc for doc in yaml.load_all(payload, Loader=UniqueLoader) if doc is not None]
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid CameraInfo YAML: {exc}") from exc
        if len(documents) != 1:
            raise ValueError("Expected exactly one CameraInfo message; use ros2 topic echo --once")
        return documents[0]


def import_profile(path, *, serial, device_name, distortion_convention, native_rgb,
                   depth_unit_m=None, captured_utc=None, source_topic=None, measurement_note=None):
    """The caller attests source identity/native RGB; no hardware is opened here."""
    if not native_rgb:
        raise ValueError("Attest that CameraInfo describes native, unrectified color/image_raw with --native-rgb")
    if not isinstance(serial, str) or not serial.strip():
        raise ValueError("Supply the actual unit serial; CameraInfo does not contain it")
    if not isinstance(device_name, str) or "D435I" not in device_name.upper():
        raise ValueError("Supply the actual D435i device name")
    if distortion_convention not in CONVENTIONS:
        raise ValueError("Supply an explicit supported native RGB distortion convention")
    path = Path(path).resolve()
    before = path.stat()
    payload = path.read_bytes()
    after = path.stat()
    if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
        raise ValueError("Source file changed while importing")
    document = _read_document(payload.decode("utf-8-sig"))
    info = parse_camera_info(document)
    if info["distortion_model"] in CONVENTIONS and info["distortion_model"] != distortion_convention:
        raise ValueError("Explicit CameraInfo native distortion model disagrees with --distortion-convention")
    if captured_utc is not None:
        moment = datetime.fromisoformat(captured_utc.replace("Z", "+00:00"))
        if moment.utcoffset() is None:
            raise ValueError("--captured-utc must include a timezone")
        captured_utc = moment.astimezone(timezone.utc).isoformat()
    k = np.asarray(info["k"]).reshape(3, 3)
    rect = np.asarray(info["p"]).reshape(3, 4)[:, :3]

    def intrinsics(matrix):
        return dict(width=info["width"], height=info["height"], fx=float(matrix[0, 0]),
                    fy=float(matrix[1, 1]), cx=float(matrix[0, 2]), cy=float(matrix[1, 2]))

    camera = dict(intrinsics(rect), schema=1, model="D435i", source="device",
                  acquisition_method="ros_camera_info", device_name=device_name.strip(), serial=serial.strip(),
                  device_identity_evidence="operator supplied; not checked against hardware by this importer",
                  captured_utc=captured_utc, K_rect=rect.ravel().tolist(),
                  distortion_model="none", coeffs=[0.] * 5,
                  raw_color=dict(intrinsics(k), distortion_model=distortion_convention, coeffs=list(info["d"])),
                  ros_camera_info=info, distortion_convention=distortion_convention,
                  rectification_policy="native RGB size, supplied CameraInfo.P unchanged; identity R",
                  raw_depth=None, depth_scale_m=None, depth_to_color_rotation=None,
                  depth_to_color_translation_m=None, depth_calibration_status="unknown_not_in_color_camera_info",
                  aligned_depth_unit_m=depth_unit_m,
                  provenance=dict(source_path=str(path), source_sha256=hashlib.sha256(payload).hexdigest(),
                                  source_mtime_utc=datetime.fromtimestamp(after.st_mtime, timezone.utc).isoformat(),
                                  imported_utc=datetime.now(timezone.utc).isoformat(),
                                  source_format="calibration_yaml" if "camera_matrix" in document
                                  else "ros_camera_info", source_topic=source_topic, measurement_note=measurement_note))
    return validate_camera(camera)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="One native RGB CameraInfo YAML/JSON file")
    parser.add_argument("--out", type=Path, required=True, help="New camera YAML (.yaml/.yml); existing files are never overwritten")
    parser.add_argument("--serial", required=True, help="Actual D435i unit serial, supplied by operator")
    parser.add_argument("--device-name", required=True, help="Actual device model/name containing D435i")
    parser.add_argument("--native-rgb", action="store_true", required=True,
                        help="Attest source is full native color/image_raw CameraInfo, before rectification")
    parser.add_argument("--distortion-convention", choices=CONVENTIONS, required=True,
                        help="Verified native RGB projection convention; plumb_bob alone may not identify an SDK convention")
    parser.add_argument("--depth-unit-m", type=float,
                        help="Record known legacy aligned-depth m/count; does not supply native depth calibration")
    parser.add_argument("--captured-utc", help="Known acquisition timestamp with timezone; omitted means unknown")
    parser.add_argument("--source-topic", help="Original CameraInfo topic, if known")
    parser.add_argument("--measurement-note", help="Source device/mode/convention evidence or synthetic test label")
    args = parser.parse_args()
    try:
        if args.out.resolve().suffix.lower() not in (".yaml", ".yml"):
            raise ValueError("--out must end in .yaml or .yml; legacy JSON profiles are read-only")
        camera = import_profile(args.input, serial=args.serial, device_name=args.device_name,
                                distortion_convention=args.distortion_convention, native_rgb=args.native_rgb,
                                depth_unit_m=args.depth_unit_m, captured_utc=args.captured_utc,
                                source_topic=args.source_topic, measurement_note=args.measurement_note)
        # Check serializability before opening the output, including optional ROS header metadata.
        _finite_metadata(camera)
        encoded = yaml.safe_dump(camera, allow_unicode=True, sort_keys=False)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as output:
            output.write(encoded)
        print(args.out)
    except (ImportError, OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"CameraInfo import failed: {exc}\n")


if __name__ == "__main__":
    main()
