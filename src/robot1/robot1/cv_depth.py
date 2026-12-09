"""Preview UNKNOWN depth candidates against an explicitly captured empty board.

Input is camera_adapter's rectified RGB grid and RGB optical axial Z in metres.
The camera and board must remain fixed after B captures the empty background.
Depth differences are axial Z differences, not distances normal to the board.
"""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import yaml

from .camera import load_camera, pinhole, require_native_depth_calibration
from .camera_adapter import PREFIX, decode_depth, rectified_intrinsics, stamp_ns


def decode_frame(color, depth, info, bridge, profile, *, now_ns, slop_ms=20, max_age_ms=500):
    """Accept only a fresh, calibrated canonical adapter trio, with no depth scaling."""
    messages = (color, depth, info)
    stamps = [stamp_ns(message.header) for message in messages]
    if (min(stamps) <= 0 or max(stamps)-min(stamps) > slop_ms*1e6
            or any(not 0 <= now_ns-stamp <= max_age_ms*1e6 for stamp in stamps)):
        raise ValueError("waiting for fresh synchronized RGB/depth/CameraInfo")
    frame = color.header.frame_id
    if not frame or any(message.header.frame_id != frame for message in messages):
        raise ValueError("RGB/depth/CameraInfo must share one RGB optical frame")
    grid = (profile["height"], profile["width"])
    if any((message.height, message.width) != grid for message in messages):
        raise ValueError("stream grid differs from the camera profile")
    if color.encoding != "rgb8":
        raise ValueError("expected canonical rectified rgb8")
    k = rectified_intrinsics(info)
    if not np.allclose(k, pinhole(profile), rtol=0, atol=1e-4):
        raise ValueError("CameraInfo K differs from the loaded projection profile")
    z = decode_depth(depth)  # Only canonical 32FC1 RGB optical Z, already in metres.
    bgr = bridge.imgmsg_to_cv2(color, "bgr8")
    if bgr.dtype != np.uint8 or bgr.shape != (*grid, 3):
        raise ValueError("invalid canonical RGB layout")
    return bgr, z, k, frame, stamps[0], min(stamps)


def depth_candidates(depth, background, k, roi, *, min_delta_m=.004,
                     max_delta_m=.3, min_pixels=64):
    """Connected valid-depth components; points describe visible surfaces only."""
    if depth.shape != background.shape or depth.ndim != 2:
        raise ValueError("background and current depth grids differ; capture B again")
    x0, y0, x1, y1 = roi
    if not (0 <= x0 < x1 <= depth.shape[1] and 0 <= y0 < y1 <= depth.shape[0]):
        raise ValueError("ROI must lie inside the original RGB grid")
    if (not np.isfinite([min_delta_m, max_delta_m]).all()
            or not 0 < min_delta_m < max_delta_m or min_pixels < 3):
        raise ValueError("invalid depth difference or component limits")
    current, empty = depth[y0:y1, x0:x1], background[y0:y1, x0:x1]
    valid = np.isfinite(current) & np.isfinite(empty) & (current > 0) & (empty > 0)
    delta = empty-current
    binary = (valid & (delta >= min_delta_m) & (delta <= max_delta_m)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    candidates = []
    for label in range(1, count):
        x, y, width, height, pixels = map(int, stats[label])
        if pixels < min_pixels:
            continue
        v, u = np.nonzero(labels[y:y+height, x:x+width] == label)
        v, u = v+y+y0, u+x+x0
        z = depth[v, u].astype(float)
        points = np.column_stack(((u-k[0, 2])*z/k[0, 0],
                                  (v-k[1, 2])*z/k[1, 1], z))
        candidates.append(dict(candidate_index=len(candidates), status="UNKNOWN",
            bbox_xyxy_px=[x+x0, y+y0, x+x0+width, y+y0+height],
            visible_depth_pixels=pixels, surface_uv_px=np.median(np.column_stack((u, v)), axis=0).tolist(),
            visible_surface_median_camera_m=np.median(points, axis=0).tolist(),
            depth_difference_m=float(np.median(background[v, u]-depth[v, u])),
            point_semantics="visible_surface_median_camera_optical"))
    return candidates, float(np.count_nonzero(valid)/valid.size)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera", type=Path, required=True, help="Same measured device YAML used by camera_adapter")
    p.add_argument("--roi", type=int, nargs=4, required=True, metavar=("X0", "Y0", "X1", "Y1"),
                   help="Board ROI on the original rectified RGB grid; exclusive right/bottom")
    p.add_argument("--input-prefix", default=PREFIX, help="Canonical camera_adapter output prefix")
    p.add_argument("--slop-ms", type=float, default=20)
    p.add_argument("--max-age-ms", type=float, default=500)
    p.add_argument("--min-delta-mm", type=float, default=4)
    p.add_argument("--max-delta-mm", type=float, default=300)
    p.add_argument("--min-pixels", type=int, default=64)
    p.add_argument("--seconds", type=float, default=0, help="Stop after this duration; zero waits for Q/Escape")
    # Delay ROS imports so --help and numerical helpers do not require an overlay.
    args, ros_args = p.parse_known_args()
    if ros_args and ros_args[0] != "--ros-args":
        p.error("unrecognized arguments: " + " ".join(ros_args))
    values = [args.slop_ms, args.max_age_ms, args.min_delta_mm, args.max_delta_mm, args.seconds]
    if (not np.isfinite(values).all() or args.slop_ms <= 0 or args.max_age_ms < args.slop_ms
            or not 0 < args.min_delta_mm < args.max_delta_mm or args.min_pixels < 3 or args.seconds < 0):
        p.error("Invalid synchronization, depth difference, component or duration limits")
    try:
        profile_path = args.camera.expanduser().resolve(strict=True)
        profile_sha = sha256(profile_path.read_bytes()).hexdigest()
        profile = load_camera(profile_path)
        require_native_depth_calibration(profile)
    except (ValueError, OSError, KeyError, TypeError) as error:
        p.exit(1, f"CV depth camera profile: {error}\n")
    x0, y0, x1, y1 = args.roi
    if not (0 <= x0 < x1 <= profile["width"] and 0 <= y0 < y1 <= profile["height"]):
        p.error("--roi must lie inside the measured rectified RGB grid")
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        p.exit(1, "CV depth preview requires a desktop display\n")

    from cv_bridge import CvBridge, CvBridgeError
    from message_filters import ApproximateTimeSynchronizer, Subscriber
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, CameraInfo

    rclpy.init(args=[sys.argv[0], *ros_args])
    node = Node("nero_cv_depth_preview")
    if node.get_parameter("use_sim_time").value:
        node.destroy_node()
        rclpy.try_shutdown()
        p.error("Live depth preview requires use_sim_time=false")
    bridge = CvBridge()
    latest, background, background_stamp, signature = None, None, None, None
    status = "Waiting for canonical RGB-D"

    def receive(color, depth, info):
        nonlocal latest, background, background_stamp, signature, status
        try:
            frame = decode_frame(color, depth, info, bridge, profile,
                                 now_ns=node.get_clock().now().nanoseconds,
                                 slop_ms=args.slop_ms, max_age_ms=args.max_age_ms)
        except (ValueError, cv2.error, CvBridgeError) as error:
            latest, background, background_stamp = None, None, None
            status = str(error)
            return
        current_signature = (frame[3], tuple(frame[2].ravel()), frame[1].shape)
        if current_signature != signature:
            background, background_stamp, signature = None, None, current_signature
        latest = (*frame, time.monotonic())

    topics = ("color/image_rect", "aligned_depth_to_color/image_raw", "color/camera_info")
    subscribers = [Subscriber(node, kind, f"{args.input_prefix.rstrip('/')}/{topic}",
                              qos_profile=qos_profile_sensor_data)
                   for kind, topic in zip((Image, Image, CameraInfo), topics)]
    sync = ApproximateTimeSynchronizer(subscribers, 5, args.slop_ms/1000)
    sync.registerCallback(receive)
    window, started, last_print = "NERO CV + depth", time.monotonic(), 0.
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        print(f"Canonical input: {args.input_prefix}; 32FC1 RGB optical Z [m]\n"
              f"Projection profile: {profile_path} SHA256={profile_sha}\n"
              "Keep camera/board fixed. Empty the ROI, then B: capture background; Q/Escape: close.", flush=True)
        while rclpy.ok() and (not args.seconds or time.monotonic()-started < args.seconds):
            rclpy.spin_once(node, timeout_sec=.02)
            now = time.monotonic()
            if latest is not None and (now-latest[-1] > args.max_age_ms/1000
                    or not 0 <= node.get_clock().now().nanoseconds-latest[5] <= args.max_age_ms*1e6):
                latest, background, background_stamp = None, None, None
                status = "Stale RGB-D; waiting for fresh input, then capture B again"
            candidates = []
            if latest is None:
                image = np.zeros((profile["height"], profile["width"], 3), np.uint8)
            else:
                bgr, depth, k, frame_id, stamp, _, _ = latest
                image = bgr.copy()
                cv2.rectangle(image, (x0, y0), (x1-1, y1-1), (255, 255, 255), 1)
                status = "Empty ROI, then press B to capture background"
                if background is not None:
                    candidates, fraction = depth_candidates(depth, background, k, args.roi,
                        min_delta_m=args.min_delta_mm/1000, max_delta_m=args.max_delta_mm/1000,
                        min_pixels=args.min_pixels)
                    status = f"UNKNOWN candidates: {len(candidates)} | paired valid depth: {fraction:.0%}"
                    for item in candidates:
                        a, b, c, d = item["bbox_xyxy_px"]
                        cv2.rectangle(image, (a, b), (c-1, d-1), (0, 230, 255), 2)
                        point = tuple(np.rint(item["surface_uv_px"]).astype(int))
                        cv2.circle(image, point, 3, (0, 230, 255), -1)
                        text = "UNKNOWN " + ",".join(f"{v:.3f}" for v in item["visible_surface_median_camera_m"]) + " m"
                        cv2.putText(image, text, (a, max(42, b-5)), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 230, 255), 1)
                    if now-last_print >= 1:
                        print(yaml.safe_dump(dict(frame_id=frame_id, rgb_stamp_ns=stamp, units="m",
                            depth_semantics="rectified_rgb_optical_z", background_stamp_ns=background_stamp,
                            valid_depth_fraction=fraction, candidate_count=len(candidates), candidates=candidates),
                            explicit_start=True, sort_keys=False), end="", flush=True)
                        last_print = now
            cv2.putText(image, status, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 230, 255), 1)
            cv2.putText(image, "B: empty background | Q: close | camera optical XYZ [m]", (8, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 230, 255), 1)
            cv2.imshow(window, image)
            key = cv2.waitKey(1) & 0xff
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("b"), ord("B")) and latest is not None:
                valid = np.isfinite(latest[1][y0:y1, x0:x1]) & (latest[1][y0:y1, x0:x1] > 0)
                if np.count_nonzero(valid) < args.min_pixels:
                    node.get_logger().warning("Empty background lacks enough valid depth pixels")
                else:
                    background, background_stamp = latest[1].copy(), latest[4]
                    print(f"Empty-board background captured at {background_stamp}; ROI={args.roi}", flush=True)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
