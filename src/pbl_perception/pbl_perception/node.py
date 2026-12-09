"""Publish calibrated, timestamped geometry centers, with explicit invalid results."""
from collections import deque
import copy
import math
import time

import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformException, TransformListener
from yolo_msgs.msg import DetectionArray

from pbl_interfaces.msg import ObjectEstimate, ObjectEstimateArray
from robot1.center import DIMENSIONS_SOURCE, estimate
from robot1.taxonomy import SHAPE_CLASSES
from robot1.camera_adapter import (stamp_ns, transform_matrix, decode_depth,
                                   rectified_intrinsics, detection_mask)
from .profiles import load_support_plane_profile


class CenterNode(Node):
    def __init__(self, **kwargs):
        super().__init__("pbl_center_node", **kwargs)
        defaults = dict(detections_topic="/yolo/cam0/detections",
                        depth_topic="/pbl/source_camera/aligned_depth_to_color/image_raw",
                        camera_info_topic="/pbl/source_camera/color/camera_info",
                        output_topic="/pbl/perception/objects", work_frame="work_surface",
                        dimensions_profile="", calibration_source="unspecified",
                        support_plane_verified=False, support_plane_z_m=0.0, support_plane_source="",
                        support_plane_profile="", camera_profile="", allow_synthetic_support_plane=False,
                        support_tf_translation_tolerance_m=.002, support_tf_rotation_tolerance_rad=.002,
                        sync_tolerance_sec=.02, input_wait_sec=.5, cache_size=120)
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.config = {name: self.get_parameter(name).value for name in defaults}
        if self.config["dimensions_profile"]:
            raise ValueError("dimensions_profile is retired: B/C/H dimensions are fitted from RGB-D, not STL size classes")
        if not math.isfinite(self.config["support_plane_z_m"]):
            raise ValueError("support_plane_z_m must be finite metres in work_frame")
        if (self.config["support_plane_verified"] and not self.config["support_plane_profile"]
                and not self.config["support_plane_source"].strip()):
            raise ValueError("verified support plane requires an explicit calibration/source identity")
        tolerances = [self.config["support_tf_translation_tolerance_m"],
                      self.config["support_tf_rotation_tolerance_rad"]]
        if not np.isfinite(tolerances).all() or min(tolerances) <= 0:
            raise ValueError("support TF comparison tolerances must be finite and positive")
        self.support_profile, self.support_error = None, ""
        if self.config["support_plane_profile"]:
            self.support_profile, self.support_error = load_support_plane_profile(
                self.config["support_plane_profile"], work_frame=self.config["work_frame"],
                calibration_id=self.config["calibration_source"],
                camera_profile=self.config["camera_profile"],
                allow_synthetic=self.config["allow_synthetic_support_plane"])
            if self.support_error:
                self.get_logger().warning("NOT_READY: " + self.support_error)
        self.tolerance_ns = round(self.config["sync_tolerance_sec"] * 1e9)
        self.wait_sec = float(self.config["input_wait_sec"])
        size = int(self.config["cache_size"])
        if (self.tolerance_ns < 0 or self.tolerance_ns > 10**8 or not math.isfinite(self.wait_sec)
                or not 0 < self.wait_sec <= 10 or size < 1 or not self.config["work_frame"]):
            raise ValueError("Invalid sync, wait, cache or work-frame parameters")
        self.depths, self.infos, self.pending = deque(maxlen=size), deque(maxlen=size), deque()
        self.max_pending = size
        if not self.config["support_plane_verified"] and not self.support_profile:
            self.get_logger().warning("support_plane_not_verified: observations remain NOT_READY")
        self.buffer = Buffer(cache_time=Duration(seconds=30.))
        self.listener = TransformListener(self.buffer, self, spin_thread=False)
        self.publisher = self.create_publisher(ObjectEstimateArray, self.config["output_topic"], 10)
        self._input_subscriptions = [
            self.create_subscription(Image, self.config["depth_topic"], self._depth, qos_profile_sensor_data),
            self.create_subscription(CameraInfo, self.config["camera_info_topic"], self._info, qos_profile_sensor_data),
            self.create_subscription(DetectionArray, self.config["detections_topic"], self._detections,
                                     qos_profile_sensor_data)]
        self._watchdog_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.timer = self.create_timer(.02, self._drain, clock=self._watchdog_clock)
        self.get_logger().info("Publishing geometry observations on " + self.config["output_topic"])

    def _depth(self, message):
        self.depths.append(message)
        self._drain()

    def _info(self, message):
        self.infos.append(message)
        self._drain()

    def _detections(self, message):
        if len(self.pending) >= self.max_pending:
            old, _ = self.pending.popleft()
            self.publisher.publish(self._make_array(old, None, None, None, "input_queue_overflow"))
        self.pending.append((message, time.monotonic() + self.wait_sec))
        self._drain()

    def _match(self, cache, source, kind):
        if not cache:
            return None, "missing_" + kind
        stamp = stamp_ns(source.header)
        close = [m for m in cache if abs(stamp_ns(m.header) - stamp) <= self.tolerance_ns]
        if not close:
            return None, "stale_" + kind
        same_frame = [m for m in close if m.header.frame_id == source.header.frame_id]
        if not same_frame:
            return None, "frame_mismatch"
        return min(same_frame, key=lambda m: abs(stamp_ns(m.header) - stamp)), ""

    def _inputs(self, detections):
        if not detections.header.frame_id:
            return None, None, None, "missing_camera_frame"
        if stamp_ns(detections.header) <= 0:
            return None, None, None, "missing_timestamp"
        depth, depth_error = self._match(self.depths, detections, "depth")
        info, info_error = self._match(self.infos, detections, "calibration")
        if info_error or depth_error:
            return depth, info, None, info_error or depth_error
        try:
            # Time zero/latest is forbidden above: variable overhead poses must
            # use the transform at the RGB/detection exposure stamp.
            tf = self.buffer.lookup_transform(self.config["work_frame"], detections.header.frame_id,
                                              Time.from_msg(detections.header.stamp))
        except TransformException:
            return depth, info, None, "missing_tf"
        return depth, info, tf, ""

    def _drain(self):
        remaining = deque()
        while self.pending:
            detections, deadline = self.pending.popleft()
            depth, info, tf, reason = self._inputs(detections)
            if reason and detections.detections and time.monotonic() < deadline:
                remaining.append((detections, deadline))
                continue
            self.publisher.publish(self._make_array(detections, depth, info, tf, reason))
        self.pending = remaining

    def _make_array(self, detections, depth_message, info, tf_message, reason):
        array = ObjectEstimateArray()
        array.header = Header(stamp=copy.deepcopy(detections.header.stamp), frame_id=self.config["work_frame"])
        array.source_header = copy.deepcopy(detections.header)
        array.calibration_source = self.config["calibration_source"]
        array.dimensions_profile_type = "rgbd_shape_fit"
        if self.support_profile:
            array.dimensions_source = (DIMENSIONS_SOURCE + ":" + self.support_profile["calibration_id"]
                                       + ";support_profile=" + self.support_profile["profile_sha256"])
        elif self.config["support_plane_verified"] and not self.config["support_plane_profile"]:
            array.dimensions_source = (DIMENSIONS_SOURCE + ":" + self.config["support_plane_source"]
                + ";z_m=" + str(self.config["support_plane_z_m"])
                + ";calibration=" + self.config["calibration_source"])
        array.dimensions_profile_sha256 = (self.support_profile["profile_sha256"]
                                          if self.support_profile else "")
        array.camera_height_m = math.nan
        if depth_message is not None:
            array.depth_header = copy.deepcopy(depth_message.header)
        if info is not None:
            array.camera_info_header = copy.deepcopy(info.header)
        depth, k, tf = None, None, None
        if not reason:
            try:
                depth, k, tf = decode_depth(depth_message), rectified_intrinsics(info), transform_matrix(tf_message)
                if depth.shape != (info.height, info.width):
                    raise ValueError("grid_mismatch")
                array.transform_valid = True
                array.work_from_camera = copy.deepcopy(tf_message)
                array.camera_height_m = float(tf[2, 3])
            except ValueError as exc:
                reason = str(exc)
        if not reason and self.support_error:
            reason = self.support_error
        if not reason and self.support_profile:
            profile = self.support_profile
            saved_tf = np.asarray(profile["T_work_from_camera"], float)
            rotation_delta = saved_tf[:3, :3].T @ tf[:3, :3]
            angle = float(np.arccos(np.clip((np.trace(rotation_delta)-1)/2, -1, 1)))
            if (detections.header.frame_id != profile["camera_optical_frame"]
                    or list(depth.shape[::-1]) != profile["rgb_grid"]
                    or not np.allclose(k, np.asarray(profile["K_rect"]).reshape(3, 3), atol=1e-4, rtol=0)):
                reason = "support_plane_camera_context_mismatch"
            elif (np.linalg.norm(saved_tf[:3, 3]-tf[:3, 3]) > self.config["support_tf_translation_tolerance_m"]
                    or angle > self.config["support_tf_rotation_tolerance_rad"]):
                reason = "support_plane_tf_changed_recalibration_required"
        if not reason and not self.config["support_plane_verified"] and not self.support_profile:
            reason = "support_plane_not_verified"
        if not reason and (not self.config["calibration_source"].strip()
                           or self.config["calibration_source"] == "unspecified"):
            reason = "missing_calibration_source"
        for index, detection in enumerate(detections.detections):
            obj = ObjectEstimate(detection_index=index, class_id=detection.class_id,
                                 tracking_id=detection.id, confidence=detection.score,
                                 yaw_rad=math.nan, top_height_m=math.nan, observed_to_prior_area=math.nan,
                                 observed_to_fit_area=math.nan, outline_resolution_m=math.nan,
                                 yaw_period_rad=math.nan)
            for point in (obj.center_work_m, obj.center_camera_m, obj.dimensions_m):
                point.x = point.y = point.z = math.nan
            name = detection.class_name
            obj.geometry_id = name
            result = None
            failure = reason
            if name not in SHAPE_CLASSES or not 0 <= detection.class_id < len(SHAPE_CLASSES):
                failure = "unknown_geometry"
            elif SHAPE_CLASSES[detection.class_id] != name:
                failure = "class_id_name_mismatch"
            elif not math.isfinite(detection.score) or not 0 <= detection.score <= 1:
                failure = "invalid_confidence"
            else:
                if not failure:
                    try:
                        mask = detection_mask(detection, depth.shape)
                        support = ({"support_plane": self.support_profile["plane"]} if self.support_profile else
                                   {"support_plane_z_m": self.config["support_plane_z_m"]})
                        result = estimate(depth, mask, k, tf, name, **support)
                        if not result["valid"]:
                            failure = result["reason"]
                    except ValueError as exc:
                        failure = str(exc)
            if failure:
                obj.invalid_reason = failure
            else:
                obj.valid = True
                obj.center_work_m.x, obj.center_work_m.y, obj.center_work_m.z = result["center_world_m"]
                obj.center_camera_m.x, obj.center_camera_m.y, obj.center_camera_m.z = result["center_camera_m"]
                obj.dimensions_m.x, obj.dimensions_m.y, obj.dimensions_m.z = result["dimensions_m"]
                obj.dimensions_source = result["dimensions_source"]
                obj.yaw_observable = result["yaw_rad"] is not None
                obj.yaw_rad = float(result["yaw_rad"]) if obj.yaw_observable else math.nan
                obj.top_height_m = result["top_height_m"]
                obj.support_widths_m = result["support_widths_m"]
                obj.observed_to_fit_area = result["observed_to_fit_area"]
                obj.outline_resolution_m = result["outline_resolution_m"]
                obj.yaw_period_rad = result["yaw_period_rad"] if obj.yaw_observable else math.nan
                obj.top_plane_points = result["top_plane_points"]
            array.objects.append(obj)
        return array


def main(args=None):
    rclpy.init(args=args)
    node = CenterNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
