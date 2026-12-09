"""Capture D435i calibration and map native depth to rectified RGB optical Z."""
import argparse
from datetime import datetime, timezone
import json
import re
from pathlib import Path

import cv2
import numpy as np
import yaml


def realsense_model(device_name):
    """Preserve the actual D435/D435i identity; RGB-D calibration is per unit."""
    if not isinstance(device_name, str):
        raise ValueError("Supply the actual D435 or D435i device name")
    match = re.search(r"\bD435(I)?\b", device_name.upper())
    if match is None:
        raise ValueError("Supply the actual D435 or D435i device name")
    return "D435i" if match.group(1) else "D435"


def pinhole(profile):
    return np.array([[profile["fx"], 0, profile["cx"]],
                     [0, profile["fy"], profile["cy"]], [0, 0, 1]], dtype=np.float64)


def _check_intrinsics(stream):
    k = pinhole(stream)
    if not np.isfinite(k).all() or min(stream["fx"], stream["fy"]) <= 0:
        raise ValueError("Expected finite intrinsics and positive focal lengths")
    if any(type(stream[key]) is not int or stream[key] <= 0 for key in ("width", "height")):
        raise ValueError("Invalid image size")
    if not (0 <= stream["cx"] < stream["width"] and 0 <= stream["cy"] < stream["height"]):
        raise ValueError("Principal point outside the image")
    d = np.asarray(stream["coeffs"], dtype=float)
    if d.shape != (5,) or not np.isfinite(d).all():
        raise ValueError("Expected five finite D435i distortion coefficients")


def require_native_depth_calibration(camera):
    """Fail closed for real depth; color-only CameraInfo cannot supply these inputs."""
    keys = ("raw_depth", "depth_scale_m", "depth_to_color_rotation", "depth_to_color_translation_m")
    if camera.get("source") != "device" or any(camera.get(key) is None for key in keys):
        raise ValueError("NOT_READY: native depth K/D, scale and depth-to-color extrinsics are required")
    raw = camera["raw_depth"]
    try:
        if not isinstance(raw, dict):
            raise ValueError("expected a native depth intrinsics mapping")
        _check_intrinsics(raw)
        model = raw["distortion_model"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"NOT_READY: invalid native depth K/D: {error}") from error
    if model not in (
            "none", "brown_conrady", "inverse_brown_conrady"):
        raise ValueError("NOT_READY: unsupported native depth deprojection convention")
    scale = camera["depth_scale_m"]
    if (isinstance(scale, bool) or not isinstance(scale, (int, float, np.integer, np.floating))
            or not np.isfinite(scale) or scale <= 0):
        raise ValueError("NOT_READY: native depth scale must be finite and positive")
    try:
        rotation = np.asarray(camera["depth_to_color_rotation"], dtype=np.float64)
        translation = np.asarray(camera["depth_to_color_translation_m"], dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("NOT_READY: depth-to-color extrinsics must contain numeric values") from error
    if (rotation.shape != (3, 3) or translation.shape != (3,)
            or not np.isfinite(rotation).all() or not np.isfinite(translation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5, rtol=0)):
        raise ValueError("NOT_READY: depth-to-color extrinsics must be a finite rigid transform")
    if model == "none" and any(raw["coeffs"]):
        raise ValueError("NOT_READY: nonzero depth coefficients with distortion_model=none")
    return rotation, translation


def native_depth_rays(camera):
    """Cache unit-Z native rays; nonzero distortion uses the official SDK."""
    require_native_depth_calibration(camera)
    raw = camera["raw_depth"]
    v, u = np.indices((raw["height"], raw["width"]), dtype=np.float64)
    if not any(raw["coeffs"]):
        return np.stack(((u-raw["cx"])/raw["fx"], (v-raw["cy"])/raw["fy"], np.ones_like(u)), axis=-1)
    try:
        import pyrealsense2 as rs
    except ImportError as error:
        raise ValueError("NOT_READY: nonzero native depth distortion requires installed pyrealsense2") from error
    try:
        intr = rs.intrinsics()
        intr.width, intr.height = raw["width"], raw["height"]
        intr.fx, intr.fy, intr.ppx, intr.ppy = raw["fx"], raw["fy"], raw["cx"], raw["cy"]
        intr.model, intr.coeffs = getattr(rs.distortion, raw["distortion_model"]), list(raw["coeffs"])
        rays = np.asarray([rs.rs2_deproject_pixel_to_point(intr, [float(x), float(y)], 1.)
                           for x, y in zip(u.ravel(), v.ravel())], dtype=np.float64).reshape(*u.shape, 3)
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"NOT_READY: installed SDK cannot deproject native depth: {error}") from error
    if not np.isfinite(rays).all() or not np.allclose(rays[:, :, 2], 1):
        raise ValueError("NOT_READY: SDK native depth rays are invalid")
    return rays


def native_depth_to_color_z(depth_m, camera, rays=None):
    """Reproject native XYZ to K_rect; nearest color-Z wins, holes remain zero."""
    rotation, translation = require_native_depth_calibration(camera)
    raw = camera["raw_depth"]
    shape = (raw["height"], raw["width"])
    if depth_m.shape != shape or depth_m.dtype != np.float32:
        raise ValueError("Expected native-size float32 depth optical Z in meters")
    if rays is None:
        rays = native_depth_rays(camera)
    if (rays.shape != (*shape, 3) or not np.isfinite(rays).all()
            or not np.allclose(rays[:, :, 2], 1, rtol=0, atol=1e-12)):
        raise ValueError("Invalid native depth rays")
    valid = np.isfinite(depth_m) & (depth_m > 0)
    xyz = (rays[valid] * depth_m[valid, None]) @ rotation.T + translation
    xyz = xyz[np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0)
              & (xyz[:, 2] <= np.finfo(np.float32).max)]
    height, width = camera["height"], camera["width"]
    zbuffer = np.full(height * width, np.inf, dtype=np.float64)
    if len(xyz):
        uv = xyz[:, :2] / xyz[:, 2, None] * [camera["fx"], camera["fy"]] + [camera["cx"], camera["cy"]]
        visible = (np.isfinite(uv).all(axis=1) & (uv[:, 0] >= -.5) & (uv[:, 0] < width-.5)
                   & (uv[:, 1] >= -.5) & (uv[:, 1] < height-.5))
        pixels = np.floor(uv[visible] + .5).astype(np.int64)
        np.minimum.at(zbuffer, pixels[:, 1] * width + pixels[:, 0], xyz[visible, 2])
    zbuffer[~np.isfinite(zbuffer)] = 0
    return zbuffer.reshape(height, width).astype(np.float32)


def _validate_camera_info_profile(camera):
    """Check the restricted monocular ROS contract without inventing depth calibration."""
    from .import_camera_info import validate_info

    info = camera["ros_camera_info"]
    validate_info(info)
    raw = camera["raw_color"]
    if (info["width"], info["height"]) != (raw["width"], raw["height"]):
        raise ValueError("CameraInfo dimensions differ from native RGB")
    if not np.array_equal(np.asarray(info["k"]).reshape(3, 3), pinhole(raw)):
        raise ValueError("CameraInfo.K differs from raw RGB intrinsics")
    if not np.array_equal(info["d"], raw["coeffs"]):
        raise ValueError("CameraInfo.D differs from raw RGB distortion")
    if not np.array_equal(np.asarray(info["p"]).reshape(3, 4)[:, :3], pinhole(camera)):
        raise ValueError("K_rect must retain the supplied CameraInfo.P unchanged")
    if camera["distortion_convention"] != raw["distortion_model"]:
        raise ValueError("Raw RGB distortion convention differs from import attestation")
    if info["distortion_model"] == "none" and raw["distortion_model"] != "none":
        raise ValueError("CameraInfo distortion model none requires convention none")
    if (info["distortion_model"] not in ("plumb_bob", "none")
            and info["distortion_model"] != raw["distortion_model"]):
        raise ValueError("CameraInfo native distortion model differs from import convention")
    if raw["distortion_model"] == "none" and any(info["d"]):
        raise ValueError("Nonzero CameraInfo.D requires an explicit Brown convention")
    provenance = camera["provenance"]
    digest = provenance.get("source_sha256", "")
    if (not provenance.get("source_path") or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)):
        raise ValueError("CameraInfo profile requires a source path and SHA256")
    for key in ("source_mtime_utc", "imported_utc"):
        moment = datetime.fromisoformat(provenance[key].replace("Z", "+00:00"))
        if moment.utcoffset() is None:
            raise ValueError("CameraInfo provenance times require an explicit timezone")
    if camera.get("depth_calibration_status") != "unknown_not_in_color_camera_info":
        raise ValueError("Color CameraInfo cannot supply native depth calibration")
    for key in ("raw_depth", "depth_scale_m", "depth_to_color_rotation", "depth_to_color_translation_m"):
        if camera.get(key) is not None:
            raise ValueError(f"Color-only CameraInfo import must leave {key} unknown")
    unit = camera.get("aligned_depth_unit_m")
    if unit is not None and (isinstance(unit, bool) or not np.isfinite(unit) or unit <= 0):
        raise ValueError("Invalid ROS aligned-depth unit")


def validate_camera(camera, allow_example=False):
    if camera["schema"] != 1 or camera["model"] not in ("D435", "D435i"):
        raise ValueError("Expected a Robot 1 schema 1 D435/D435i camera profile")
    if camera["source"] == "device":
        if not camera.get("serial") or realsense_model(camera.get("device_name")) != camera["model"]:
            raise ValueError("Device calibration model/name/serial must match the actual D435/D435i")
        method = camera.get("acquisition_method", "librealsense")
        if method == "ros_camera_info":
            _validate_camera_info_profile(camera)
        elif method == "librealsense":
            require_native_depth_calibration(camera)
        else:
            raise ValueError(f"Unsupported device acquisition method {method}")
    elif camera["source"] != "example" or not allow_example:
        raise ValueError("Example calibration requires --allow-example. Capture the active D435i profile for production.")
    raw = camera["raw_color"]
    _check_intrinsics(raw)
    _check_intrinsics(camera)
    if raw["distortion_model"] not in ("none", "brown_conrady", "inverse_brown_conrady", "modified_brown_conrady"):
        raise ValueError(f"Unsupported D435i color distortion model {raw['distortion_model']}")
    if raw["distortion_model"] == "none" and any(raw["coeffs"]):
        raise ValueError("Nonzero raw coefficients with distortion_model=none")
    if (raw["width"], raw["height"]) != (camera["width"], camera["height"]):
        raise ValueError("The rectified grid must retain the native RGB resolution")
    if camera["distortion_model"] != "none" or any(camera["coeffs"]):
        raise ValueError("Canonical RGB requires rectification and D=0")
    if not np.array_equal(np.array(camera["K_rect"]).reshape(3, 3), pinhole(camera)):
        raise ValueError("K_rect does not match canonical intrinsics")
    return camera


def load_camera(path, allow_example=False):
    raw = Path(path).read_text()
    try:
        profile = json.loads(raw)
    except json.JSONDecodeError:
        try:
            profile = yaml.safe_load(raw)
        except yaml.YAMLError as error:
            raise ValueError(f"Invalid camera profile YAML: {error}") from error
    return validate_camera(profile, allow_example)


def rectify_maps(camera):
    """Map canonical RGB pixel centers to raw RGB positions (librealsense projection)."""
    raw = camera["raw_color"]
    if not any(raw["coeffs"]) and np.array_equal(pinhole(raw), pinhole(camera)):
        return None
    if raw["distortion_model"] in ("none", "brown_conrady"):
        return cv2.initUndistortRectifyMap(pinhole(raw), np.asarray(raw["coeffs"]), np.eye(3),
                                           pinhole(camera), (camera["width"], camera["height"]), cv2.CV_32FC1)
    # rs2_project_point_to_pixel applies the radial term before the tangential
    # terms for these two RealSense models. OpenCV's standard Brown map differs.
    if raw["distortion_model"] not in ("modified_brown_conrady", "inverse_brown_conrady"):
        raise ValueError("Unsupported distortion model")
    v, u = np.indices((camera["height"], camera["width"]), dtype=np.float32)
    x, y = (u - camera["cx"]) / camera["fx"], (v - camera["cy"]) / camera["fy"]
    r2 = x*x + y*y
    k1, k2, p1, p2, k3 = raw["coeffs"]
    radial = 1 + r2 * (k1 + r2 * (k2 + r2*k3))
    xr, yr = x * radial, y * radial
    xy = xr * yr
    xd = xr + 2*p1*xy + p2*(r2 + 2*xr*xr)
    yd = yr + 2*p2*xy + p1*(r2 + 2*yr*yr)
    return xd * raw["fx"] + raw["cx"], yd * raw["fy"] + raw["cy"]


def rectify_pair(rgb, aligned_depth_m, camera, maps):
    """Rectify a pair already using RGB optical Z; native sensor Z must use the 3D adapter."""
    shape = (camera["height"], camera["width"])
    if rgb.shape != (*shape, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected native-size RGB8")
    if aligned_depth_m.shape != shape or aligned_depth_m.dtype != np.float32:
        raise ValueError("Expected aligned float32 axial depth (meters)")
    if maps is None:
        return rgb, aligned_depth_m
    return (cv2.remap(rgb, *maps, cv2.INTER_LINEAR),
            cv2.remap(aligned_depth_m, *maps, cv2.INTER_NEAREST))


def rectified_profile(raw):
    """Keep native pixel count and principal point. Zoom only to exclude unmapped borders."""
    out = dict(raw, raw_color=raw, distortion_model="none", coeffs=[0.] * 5)
    # Fix the canonical field of view at capture time for both synthesis and ROS.
    for _ in range(75):
        out["K_rect"] = pinhole(out).ravel().tolist()
        maps = rectify_maps(out)
        if maps is None or all(np.isfinite(axis).all() and axis.min() >= -1e-4
                               and axis.max() <= size - 1 + 1e-4
                               for axis, size in zip(maps, [out["width"], out["height"]])):
            return out
        out["fx"] *= 1.01
        out["fy"] *= 1.01
    raise ValueError("Cannot obtain a fully mapped native-size rectified image from this profile")


def _intrinsics(stream):
    intr = stream.as_video_stream_profile().get_intrinsics()
    return dict(width=intr.width, height=intr.height, fx=intr.fx, fy=intr.fy, cx=intr.ppx, cy=intr.ppy,
                distortion_model=str(intr.model).split(".")[-1], coeffs=list(intr.coeffs))


def capture(args):
    path = Path(args.out)
    if path.resolve().suffix.lower() not in (".yaml", ".yml"):
        raise ValueError("--out must end in .yaml or .yml; legacy JSON profiles are read-only")
    import pyrealsense2 as rs
    pipe = rs.pipeline()
    cfg = rs.config()
    if args.serial:
        cfg.enable_device(args.serial)
    cfg.enable_stream(rs.stream.color, *args.rgb, rs.format.rgb8, args.fps)
    cfg.enable_stream(rs.stream.depth, *args.depth, rs.format.z16, args.fps)
    profile = pipe.start(cfg)
    try:
        device = profile.get_device()
        name = device.get_info(rs.camera_info.name)
        model = realsense_model(name)
        frames = pipe.wait_for_frames(10000)
        color, depth = frames.get_color_frame(), frames.get_depth_frame()
        if not color or not depth or (depth.get_width(), depth.get_height()) != tuple(args.depth):
            raise ValueError("No native RGB/depth pair at requested resolution")
        color_stream = profile.get_stream(rs.stream.color)
        depth_stream = profile.get_stream(rs.stream.depth)
        raw = _intrinsics(color_stream)
        extr = depth_stream.get_extrinsics_to(color_stream)
        camera = dict(rectified_profile(raw), schema=1, model=model, source="device", device_name=name,
                      acquisition_method="librealsense",
                      serial=device.get_info(rs.camera_info.serial_number),
                      firmware=device.get_info(rs.camera_info.firmware_version),
                      captured_utc=datetime.now(timezone.utc).isoformat(), fps=color_stream.fps(),
                      raw_depth=_intrinsics(depth_stream),
                      depth_fps=depth_stream.fps(), depth_scale_m=depth.get_units(),
                      depth_to_color_rotation=np.array(extr.rotation).reshape(3, 3, order="F").tolist(),
                      depth_to_color_translation_m=list(extr.translation),
                      rectification_policy="native RGB size, original principal point, fully mapped pixels")
        if device.supports(rs.camera_info.usb_type_descriptor):
            camera["usb_type"] = device.get_info(rs.camera_info.usb_type_descriptor)
        validate_camera(camera)
        maps = rectify_maps(camera)
        # Verify this SDK's distortion convention before exporting a device profile.
        intr = color_stream.as_video_stream_profile().get_intrinsics()
        for u in (0, camera["width"] // 2, camera["width"] - 1):
            for v in (0, camera["height"] // 2, camera["height"] - 1):
                ray = [(u-camera["cx"])/camera["fx"], (v-camera["cy"])/camera["fy"], 1.0]
                actual = rs.rs2_project_point_to_pixel(intr, ray)
                mapped = [u, v] if maps is None else [axis[v, u] for axis in maps]
                if not np.allclose(actual, mapped, atol=0.02, rtol=0):
                    raise ValueError("RGB rectification map differs from the connected device SDK projection")
        # Native samples are transformed in 3D before being projected to K_rect.
        native_depth_to_color_z(np.asanyarray(depth.get_data()).astype(np.float32) * camera["depth_scale_m"], camera)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as f:
            yaml.safe_dump(camera, f, allow_unicode=True, sort_keys=False)
        print(path)
    finally:
        pipe.stop()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--rgb", type=int, nargs=2, default=[1280, 720], metavar=("W", "H"))
    p.add_argument("--depth", type=int, nargs=2, default=[848, 480], metavar=("W", "H"))
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--serial")
    args = p.parse_args()
    try:
        capture(args)
    except (ImportError, RuntimeError, OSError, ValueError) as exc:
        p.exit(1, f"D435i capture failed: {exc}\n")


if __name__ == "__main__":
    main()
