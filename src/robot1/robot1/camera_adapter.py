"""ROS 2 Humble adapter from native D435i depth to rectified RGB optical Z."""
import argparse
from copy import deepcopy
import sys

import cv2
import numpy as np

from .camera import (load_camera, native_depth_rays, native_depth_to_color_z, pinhole,
                     rectify_maps, require_native_depth_calibration)

PREFIX = "/pbl/source_camera"


def stamp_ns(header):
    return header.stamp.sec * 10**9 + header.stamp.nanosec


def transform_matrix(message):
    t, q = message.transform.translation, message.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    values = np.array([t.x, t.y, t.z, x, y, z, w])
    if not np.isfinite(values).all() or not np.isclose(x*x+y*y+z*z+w*w, 1, atol=1e-5):
        raise ValueError("invalid_tf")
    result = np.eye(4)
    result[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                      [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                      [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    result[:3, 3] = [t.x, t.y, t.z]
    return result


def decode_depth(message):
    if message.encoding != "32FC1":
        raise ValueError("unsupported_depth_encoding")
    if (min(message.height, message.width) <= 0 or message.step < 4 * message.width
            or message.step % 4 or len(message.data) != message.step * message.height):
        raise ValueError("invalid_depth_layout")
    dtype = ">f4" if message.is_bigendian else "<f4"
    return np.ndarray((message.height, message.width), dtype=dtype,
                      buffer=message.data, strides=(message.step, 4)).astype(np.float32)


def rectified_intrinsics(info):
    k, p = np.array(info.k).reshape(3, 3), np.array(info.p).reshape(3, 4)
    if (not np.isfinite(k).all() or not np.isfinite(p).all()
            or min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1])
            or not np.isclose(k[0, 1], 0) or not np.isclose(k[1, 0], 0)):
        raise ValueError("invalid_calibration")
    # Canonical CameraInfo carries K_rect in both K and P, with no crop,
    # binning, stereo baseline or remaining distortion.
    if (not np.isfinite(info.d).all() or np.any(np.asarray(info.d) != 0)
            or not np.allclose(info.r, np.eye(3).ravel())
            or not np.allclose(p[:, :3], k) or not np.allclose(p[:, 3], 0)
            or info.binning_x not in (0, 1) or info.binning_y not in (0, 1)
            or any((info.roi.x_offset, info.roi.y_offset, info.roi.width, info.roi.height))):
        raise ValueError("noncanonical_calibration")
    return k


def detection_mask(detection, shape):
    mask = detection.mask
    if (mask.height, mask.width) != shape:
        raise ValueError("grid_mismatch")
    polygon = np.array([[p.x, p.y] for p in mask.data], dtype=float)
    if len(polygon) < 3:
        raise ValueError("missing_mask")
    if (not np.isfinite(polygon).all() or polygon.min() < 0
            or np.any(polygon[:, 0] > shape[1]-1) or np.any(polygon[:, 1] > shape[0]-1)):
        raise ValueError("invalid_mask_polygon")
    result = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(result, [np.rint(polygon).astype(np.int32)], 1)
    return result.astype(bool)


def _check_imported_camera_info(raw_info, profile):
    from .import_camera_info import parse_camera_info

    current = parse_camera_info(dict(width=raw_info.width, height=raw_info.height,
                                    k=list(raw_info.k), d=list(raw_info.d), r=list(raw_info.r), p=list(raw_info.p),
                                    distortion_model=raw_info.distortion_model,
                                    binning_x=raw_info.binning_x, binning_y=raw_info.binning_y,
                                    roi={key: getattr(raw_info.roi, key) for key in
                                         ("x_offset", "y_offset", "width", "height", "do_rectify")}))
    stored = profile["ros_camera_info"]
    for key, tolerance in (("k", 1e-4), ("d", 1e-6), ("r", 1e-9), ("p", 1e-4)):
        if not np.allclose(current[key], stored[key], rtol=0, atol=tolerance):
            raise ValueError(f"Received CameraInfo.{key.upper()} differs from imported CameraInfo")
    for key in ("distortion_model", "binning_x", "binning_y", "roi"):
        if current[key] != stored[key]:
            raise ValueError(f"Received CameraInfo.{key} differs from imported CameraInfo")
    frame = stored.get("header", {}).get("frame_id")
    if frame and raw_info.header.frame_id != frame:
        raise ValueError("Received CameraInfo optical frame differs from imported CameraInfo")


def _check_native_depth_info(depth, info, profile):
    from .import_camera_info import parse_camera_info

    if info is None:
        raise ValueError("NOT_READY: native depth CameraInfo is required; aligned depth is unsupported")
    raw = profile["raw_depth"]
    if (not depth.header.frame_id or depth.header.frame_id != info.header.frame_id
            or any((msg.width, msg.height) != (raw["width"], raw["height"]) for msg in (depth, info))):
        raise ValueError("Native depth and CameraInfo must share the captured native grid and optical frame")
    current = parse_camera_info(dict(width=info.width, height=info.height, k=list(info.k), d=list(info.d),
                                    r=list(info.r), p=list(info.p), distortion_model=info.distortion_model,
                                    binning_x=info.binning_x, binning_y=info.binning_y,
                                    roi={key: getattr(info.roi, key) for key in
                                         ("x_offset", "y_offset", "width", "height", "do_rectify")}))
    if (not np.allclose(current["k"], pinhole(raw).ravel(), atol=1e-4, rtol=0)
            or not np.allclose(current["d"], raw["coeffs"], atol=1e-6, rtol=0)
            or not np.allclose(np.asarray(current["p"]).reshape(3, 4)[:, :3], pinhole(raw), atol=1e-4, rtol=0)
            or current["distortion_model"] not in ("plumb_bob", raw["distortion_model"])):
        raise ValueError("Native depth CameraInfo differs from captured native K/D/convention")


def adapt_messages(color, depth, raw_info, profile, maps, bridge, depth_unit_m=None,
                   depth_info=None, rays=None):
    from sensor_msgs.msg import CameraInfo
    from .import_camera_info import parse_camera_info

    require_native_depth_calibration(profile)
    frame = color.header.frame_id
    if not frame or frame != raw_info.header.frame_id:
        raise ValueError("RGB and its CameraInfo must use the same color optical frame")
    if frame == depth.header.frame_id:
        raise ValueError("NOT_READY: depth must be the native depth optical frame, not aligned color depth")
    if any((msg.width, msg.height) != (profile["width"], profile["height"])
           for msg in (color, raw_info)):
        raise ValueError("Stream dimensions disagree with captured RGB profile")
    _check_native_depth_info(depth, depth_info, profile)
    if profile.get("acquisition_method") == "ros_camera_info":
        _check_imported_camera_info(raw_info, profile)
    else:
        current = parse_camera_info(dict(width=raw_info.width, height=raw_info.height,
                                        k=list(raw_info.k), d=list(raw_info.d), r=list(raw_info.r), p=list(raw_info.p),
                                        distortion_model=raw_info.distortion_model,
                                        binning_x=raw_info.binning_x, binning_y=raw_info.binning_y,
                                        roi={key: getattr(raw_info.roi, key) for key in
                                             ("x_offset", "y_offset", "width", "height", "do_rectify")}))
        if (current["distortion_model"] not in ("plumb_bob", profile["raw_color"]["distortion_model"])
                or not np.allclose(np.asarray(current["p"]).reshape(3, 4)[:, :3],
                                   pinhole(profile["raw_color"]), atol=1e-4, rtol=0)):
            raise ValueError("RGB CameraInfo mode differs from native captured RGB")
    raw = profile["raw_color"]
    if not np.allclose(raw_info.k, pinhole(raw).ravel(), rtol=0, atol=1e-4):
        raise ValueError("Received CameraInfo.K differs from the captured profile")
    coeffs = list(raw_info.d)
    if not coeffs:
        coeffs = [0.] * 5
    if len(coeffs) != 5 or not np.allclose(coeffs, raw["coeffs"], rtol=0, atol=1e-6):
        raise ValueError("Received CameraInfo.D differs from the captured profile")
    if color.encoding not in ("rgb8", "bgr8"):
        raise ValueError("Expected rgb8 or bgr8")
    rgb = bridge.imgmsg_to_cv2(color, "rgb8")
    z = bridge.imgmsg_to_cv2(depth, "passthrough")
    if depth.encoding == "16UC1":
        if depth_unit_m is None:
            raise ValueError("NOT_READY: supply verified --depth-unit-m for native ROS 16UC1 counts")
        if isinstance(depth_unit_m, bool) or not np.isfinite(depth_unit_m) or depth_unit_m <= 0:
            raise ValueError("16UC1 depth unit must be finite and positive")
        z = z.astype(np.float32) * depth_unit_m
    elif depth.encoding != "32FC1":
        raise ValueError("Expected native 16UC1 depth or 32FC1 depth optical Z in meters")
    z = native_depth_to_color_z(z, profile, rays)
    if rgb.shape != (profile["height"], profile["width"], 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected native-size RGB8")
    if maps is not None:
        rgb = cv2.remap(rgb, *maps, cv2.INTER_LINEAR)
    rgb_msg = bridge.cv2_to_imgmsg(np.ascontiguousarray(rgb), "rgb8", header=color.header)
    depth_header = deepcopy(depth.header)
    depth_header.frame_id = frame
    z_msg = bridge.cv2_to_imgmsg(np.ascontiguousarray(z), "32FC1", header=depth_header)
    info = CameraInfo()
    info.header = color.header
    info.height, info.width = rgb.shape[:2]
    k = pinhole(profile)
    info.k = k.ravel().tolist()
    info.r = np.eye(3).ravel().tolist()
    info.p = np.column_stack((k, np.zeros(3))).ravel().tolist()
    info.distortion_model, info.d = "plumb_bob", [0.] * 5
    return rgb_msg, z_msg, info


def main():
    from cv_bridge import CvBridge, CvBridgeError
    from message_filters import ApproximateTimeSynchronizer, Subscriber
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, CameraInfo

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera", required=True)
    p.add_argument("--input-prefix", default="/camera/camera")
    p.add_argument("--depth-unit-m", type=float,
                   help="Verified meters per native ROS 16UC1 count (required for 16UC1; SDK scale is separate)")
    p.add_argument("--slop-ms", type=float, default=20)
    args = p.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    values = [args.slop_ms] + ([] if args.depth_unit_m is None else [args.depth_unit_m])
    if min(values) <= 0 or not np.isfinite(values).all():
        p.error("Depth unit and sync window must be positive finite numbers")
    try:
        profile = load_camera(args.camera)
        maps = rectify_maps(profile)
        rays = native_depth_rays(profile)
    except (ValueError, OSError, KeyError, TypeError) as error:
        p.exit(1, f"Camera adapter {error}\n")
    bridge = CvBridge()
    rclpy.init()
    node = Node("pbl_camera_adapter")
    topics = ("color/image_raw", "depth/image_rect_raw", "color/camera_info", "depth/camera_info")
    types = (Image, Image, CameraInfo, CameraInfo)
    subs = [Subscriber(node, msg_type, f"{args.input_prefix.rstrip('/')}/{topic}", qos_profile=qos_profile_sensor_data)
            for msg_type, topic in zip(types, topics)]
    output_topics = ("color/image_rect", "aligned_depth_to_color/image_raw", "color/camera_info")
    pubs = [node.create_publisher(msg_type, f"{PREFIX}/{topic}", 5)
            for msg_type, topic in zip(types[:3], output_topics)]

    def callback(color, depth, info, depth_info):
        try:
            trio = adapt_messages(color, depth, info, profile, maps, bridge, args.depth_unit_m, depth_info, rays)
        except (ValueError, cv2.error, CvBridgeError) as error:
            node.get_logger().error(str(error), throttle_duration_sec=2)
            return
        for pub, msg in zip(pubs, trio):
            pub.publish(msg)

    sync = ApproximateTimeSynchronizer(subs, 10, args.slop_ms / 1000)
    sync.registerCallback(callback)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
