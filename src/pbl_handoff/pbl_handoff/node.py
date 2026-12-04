"""NERO action preflight and durable status. Physical execution is NOT_READY.

No SDK, enable, joint, gripper, power or coordinator implementation is provided.
Outbound reservation and capture readiness checks never reserve, move or capture.
"""
from copy import deepcopy
import math
import threading
import time

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rclpy.task import Future
from rosidl_runtime_py.convert import message_to_ordereddict
from robot1.taxonomy import CLASS_SCHEMA, SHAPE_CLASSES

from pbl_interfaces.action import PickToInspection
from pbl_interfaces.msg import CellState, HandoffRecord
from pbl_interfaces.srv import ReserveInput, CaptureObservation
from .runtime import ContractError, NeroLedger, stamp_ns, CONTEXT, CAPTURE_CONTEXT, fingerprint


class NeroHandoffNode(Node):
    def __init__(self):
        super().__init__("nero_handoff")
        defaults = {"state_path": "", "action_name": "/pbl/robot1/pick_to_inspection",
                    "reserve_service": "/pbl/inspection/reserve_input",
                    "capture_service": "/pbl/inspection/capture_observation",
                    "cell_state_topic": "/pbl/cell/state", "status_topic": "/pbl/robot1/handoff",
                    "calibration_id": "", "service_timeout_sec": 2.0,
                    "snapshot_timeout_sec": 2.0, "observation_max_age_sec": 0.5}
        for name, default in defaults.items():
            self.declare_parameter(name, default)
        self.options = {name: self.get_parameter(name).value for name in defaults}
        for name in ("service_timeout_sec", "snapshot_timeout_sec", "observation_max_age_sec"):
            if not math.isfinite(self.options[name]) or self.options[name] <= 0:
                raise ValueError(name + " must be finite and positive")
        self.ledger = NeroLedger(self.options["state_path"])
        self.group = ReentrantCallbackGroup()
        self.main_state = None
        self.main_generation = 0
        self.snapshot_lock = threading.RLock()
        self.watchdog_clock = Clock(clock_type=ClockType.STEADY_TIME)
        status_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.publisher = self.create_publisher(HandoffRecord, self.options["status_topic"], status_qos)
        self.subscription = self.create_subscription(CellState, self.options["cell_state_topic"],
                                                      self._main_snapshot, status_qos,
                                                      callback_group=self.group)
        self.reserve_client = self.create_client(ReserveInput, self.options["reserve_service"],
                                                  callback_group=self.group)
        self.capture_client = self.create_client(CaptureObservation, self.options["capture_service"],
                                                  callback_group=self.group)
        self.server = ActionServer(self, PickToInspection, self.options["action_name"],
                                   execute_callback=self._execute, callback_group=self.group,
                                   goal_callback=lambda _: GoalResponse.ACCEPT,
                                   cancel_callback=lambda _: CancelResponse.ACCEPT)
        self.timer = self.create_timer(0.2, self._publish, callback_group=self.group,
                                      clock=self.watchdog_clock)
        self.get_logger().info("NERO preflight active; motion/gripper/TCP integration NOT_READY; boot="
                               + self.ledger.boot_id)

    def _main_snapshot(self, message):
        value = message_to_ordereddict(message)
        try:
            observed = stamp_ns(value["header"]["stamp"])
            age_ns = self.get_clock().now().nanoseconds - observed
            if (not value["header"]["frame_id"].strip() or observed <= 0 or age_ns < 0
                    or age_ns > self.options["snapshot_timeout_sec"] * 1e9):
                raise ContractError("main_snapshot_timestamp_not_current")
            with self.snapshot_lock:
                previous = self.main_state
                if previous and (value["coordinator_epoch"], value["coordinator_boot_id"]) == (
                        previous[0]["coordinator_epoch"], previous[0]["coordinator_boot_id"]):
                    old_stamp = stamp_ns(previous[0]["header"]["stamp"])
                    if observed < old_stamp:
                        raise ContractError("out_of_order_main_snapshot")
                    if observed == old_stamp:
                        if fingerprint(value) != fingerprint(previous[0]):
                            self.main_state = None
                            for task in self.ledger.snapshot()["tasks"].values():
                                if not task["terminal"] and task["phase"] != "HOLD":
                                    self.ledger.hold(task["task_id"], "conflicting_main_snapshot")
                            raise ContractError("same_main_stamp_different_snapshot")
                        return  # Reliable re-delivery must not renew heartbeat freshness.
                self.ledger.observe_main(value)
                self.main_generation += 1
                self.main_state = (deepcopy(value), time.monotonic(), self.main_generation)
        except (ContractError, KeyError, RuntimeError) as error:
            self.get_logger().warning(str(error))
            return

    def _record(self, task=None):
        record = HandoffRecord()
        record.header.stamp = self.get_clock().now().to_msg()
        record.header.frame_id = "nero_task_state"
        record.participant_boot_id = self.ledger.boot_id
        record.publisher_boot_id = self.ledger.boot_id
        if task is None:
            snapshot = self.ledger.snapshot()
            record.state = record.HOLD if snapshot["hold"] else record.NOT_READY
            record.phase = "HOLD" if snapshot["hold"] else "NOT_READY"
            record.detail = snapshot["hold_reason"] or "physical_driver_tool_tcp_path_not_ready"
            return record
        for name in ("task_id", "object_instance_id", "geometry_id", "geometry_profile", "input_slot_id",
                     "station_id", "reservation_token", "coordinator_epoch", "coordinator_boot_id", "participant_boot_id",
                     "index_seq", "view_seq", "observation_id", "calibration_id", "phase", "custody",
                     "capture_request_id", "attempt_seq", "detail"):
            if name in task:
                setattr(record, name, task[name])
        record.handling_label = task.get("handling_label") or "UNKNOWN"
        record.intent_in_progress = bool(task["intent"])
        record.released = task["placed"]
        record.robot_clear = task["arm_clear"]
        record.occupancy_confirmed = task["occupancy_confirmed"]
        record.object_held = task["custody"] == "GRIPPER"
        record.recheck_required = task["phase"] == "HOLD"
        for key, attribute in (("placed_ns", "placed_at"), ("arm_clear_ns", "arm_clear_at"),
                               ("occupancy_ns", "occupancy_at")):
            if key in task:
                stamp = getattr(record, attribute)
                stamp.sec, stamp.nanosec = divmod(task[key], 10**9)
        record.state = {"HOLD": record.HOLD, "NOT_READY": record.NOT_READY,
                        "COMMITTED": record.COMMITTED}.get(task["phase"], record.WAITING_RESERVATION)
        if task.get("geometry_schema") != CLASS_SCHEMA:
            # Historical asset IDs remain in the durable record for reconciliation.
            # Never publish one as a current three-shape observation or replay clear.
            record.geometry_id = ""
            record.geometry_profile = ""
            record.state = record.HOLD
            record.phase = "HOLD"
            record.recheck_required = True
            record.robot_clear = False
            record.detail = "legacy_request_or_geometry_contract_requires_reconciliation"
        return record

    def _publish(self):
        state = self.ledger.snapshot()
        for task in state["tasks"].values():
            if not task["terminal"] and task["phase"] != "HOLD" and (task.get("reservation_token") or task["intent"]):
                try:
                    self._check_context(task)
                except ContractError as error:
                    self.ledger.hold(task["task_id"], str(error))
        state = self.ledger.snapshot()
        tasks = state["tasks"]
        active = next((task for task in tasks.values() if not task["terminal"]), None)
        task = active or (next(reversed(tasks.values())) if tasks and not state["hold"] else None)
        self.publisher.publish(self._record(task))

    def _validate(self, goal):
        for name in ("task_id", "geometry_profile", "input_slot_id", "station_id", "observation_id",
                     "calibration_id", "coordinator_epoch", "coordinator_boot_id", "participant_boot_id"):
            if not goal[name].strip():
                raise ContractError(name + "_required")
        if goal["geometry_id"] not in SHAPE_CLASSES or goal["handling_label"] != "UNKNOWN":
            raise ContractError("three_shape_classes_B_C_H_and_unknown_initial_handling_required")
        if not goal["geometry_profile"].startswith("rgbd_shape_fit_verified_support_plane:"):
            raise ContractError("observed_rgbd_shape_fit_source_required")
        if goal["participant_boot_id"] != self.ledger.boot_id:
            raise ContractError("nero_boot_changed")
        if goal["reservation_token"]:
            raise ContractError("runtime_requires_selected_observation_not_prior_reservation")
        if not (goal["identity_confirmed"] and goal["depth_valid"] and goal["transform_valid"]):
            raise ContractError("selected_identity_depth_transform_not_confirmed")
        if not math.isfinite(goal["timeout_sec"]) or goal["timeout_sec"] <= 0:
            raise ContractError("positive_action_timeout_required")
        center = goal["object_center"]
        observed = stamp_ns(center["header"]["stamp"])
        age = self.get_clock().now().nanoseconds - observed
        if (not center["header"]["frame_id"].strip() or observed <= 0 or age < 0
                or age > self.options["observation_max_age_sec"] * 1e9
                or not all(math.isfinite(value) for value in center["point"].values())):
            raise ContractError("selected_observation_old_or_invalid")
        if (not self.options["calibration_id"].strip()
                or goal["calibration_id"] != self.options["calibration_id"]):
            raise ContractError("measured_calibration_not_configured_or_mismatched")

    def _check_context(self, task):
        snapshot = self.main_state
        if snapshot is None or time.monotonic() - snapshot[1] >= self.options["snapshot_timeout_sec"]:
            raise ContractError("main_snapshot_missing_or_expired")
        main = snapshot[0]
        age_ns = self.get_clock().now().nanoseconds - stamp_ns(main["header"]["stamp"])
        if not 0 <= age_ns < self.options["snapshot_timeout_sec"] * 1e9:
            raise ContractError("main_snapshot_ros_stamp_expired_or_future")
        for key in ("coordinator_epoch", "coordinator_boot_id", "input_slot_id", "station_id", "index_seq", "view_seq"):
            if task[key] != main[key]:
                raise ContractError("main_context_mismatch_" + key)
        if not (main["turntable_stopped"] and main["support_stopped"]
                and main["panda_clear"] and main["nero_input_phase"]):
            raise ContractError("main_not_in_stationary_nero_input_phase")
        if task.get("reservation_token") and (main["rotation_permitted"]
                or main["reservation_token"] != task["reservation_token"]):
            raise ContractError("main_reservation_or_rotation_interlock_lost")
        return snapshot[2]

    async def _wait_reply(self, client, request, task, goal_handle, deadline):
        """Only short local locks; steady-clock polling works with paused ROS time."""
        self._check_context(task)
        if goal_handle.is_cancel_requested:
            raise ContractError("canceled_no_motion")
        if time.monotonic() >= deadline:
            raise ContractError("main_readiness_timeout")
        if not client.service_is_ready():
            raise ContractError("main_readiness_service_unavailable:" + client.srv_name)
        future = client.call_async(request)
        done = Future(executor=self.executor)
        poll_lock = threading.Lock()

        def poll():
            if not poll_lock.acquire(blocking=False):
                return
            try:
                if done.done():
                    return
                self._check_context(task)
                current = self.ledger.task(task["task_id"])
                if current["phase"] == "HOLD":
                    raise ContractError(current["detail"])
                elif goal_handle.is_cancel_requested:
                    raise ContractError("canceled_no_motion")
                elif time.monotonic() >= deadline:
                    raise ContractError("main_readiness_timeout")
                elif future.done():
                    done.set_result(future.result())
                else:
                    return
            except Exception as error:
                done.set_exception(error)
            finally:
                poll_lock.release()

        timer = self.create_timer(0.05, poll, callback_group=self.group, clock=self.watchdog_clock)
        try:
            return await done
        finally:
            self.destroy_timer(timer)
            if not future.done():
                client.remove_pending_request(future)

    async def _check_main(self, task, goal_handle, deadline):
        request = ReserveInput.Request()
        request.operation = request.READINESS_CHECK
        request.request_id = task["task_id"] + ":reserve-readiness:1"
        for name in CONTEXT + ("geometry_id", "geometry_profile", "observation_id"):
            setattr(request, name, task[name])
        response = await self._wait_reply(self.reserve_client, request, task, goal_handle, deadline)
        echo = message_to_ordereddict(response.handoff)
        NeroLedger._same_context(task, echo, CONTEXT + ("geometry_id", "geometry_profile", "observation_id"))
        if response.reservation_token or response.rotation_locked:
            raise ContractError("readiness_check_must_not_create_reservation")
        if not (response.accepted and response.code == response.ACCEPTED
                and response.turntable_stopped and response.support_stopped):
            raise ContractError("main_reserve_readiness_denied:" + response.detail)

        capture = CaptureObservation.Request()
        capture.operation = capture.READINESS_CHECK
        capture.capture_request_id = task["task_id"] + ":capture-readiness:1"
        capture.view_role = "supply_bottom"
        for name in CONTEXT:
            setattr(capture, name, task[name])
        response = await self._wait_reply(self.capture_client, capture, task, goal_handle, deadline)
        expected = message_to_ordereddict(capture)
        actual = message_to_ordereddict(response)
        NeroLedger._same_context(expected, actual, CAPTURE_CONTEXT)
        if (response.saved or response.saved_uri or response.bottom_visible
                or response.image_header.frame_id or stamp_ns(actual["image_header"]["stamp"])):
            raise ContractError("capture_readiness_must_not_capture_or_save")
        if not (response.code == response.OK and response.camera_ready and response.storage_ready
                and response.turntable_stopped and response.support_stopped):
            raise ContractError("main_capture_readiness_denied:" + response.detail)
        self._check_context(task)
        return "physical_driver_tool_tcp_path_not_ready"

    async def _execute(self, goal_handle):
        request = message_to_ordereddict(goal_handle.request)
        result = PickToInspection.Result()
        task = None
        try:
            status, task = self.ledger.submit(request)
            if status == "conflict":
                result.code, result.detail = result.ID_CONFLICT, "same_task_id_different_content"
            elif status == "legacy":
                result.code, result.detail = result.RECHECK_REQUIRED, "legacy_request_or_geometry_contract_requires_reconciliation"
            elif status == "busy":
                result.code, result.detail = result.BUSY, "one_physical_task_or_recovery_hold_active"
            elif status == "replay":
                result.code, result.detail = task["result_code"], task["detail"]
            elif task["phase"] == "HOLD":
                result.code, result.detail = result.RECHECK_REQUIRED, task["detail"]
            else:
                self._validate(request)
                goal_handle.publish_feedback(PickToInspection.Feedback(handoff=self._record(task),
                                                                        detail="checking_main_readiness_no_motion"))
                deadline = time.monotonic() + min(request["timeout_sec"], self.options["service_timeout_sec"])
                detail = await self._check_main(task, goal_handle, deadline)
                code = result.CANCELED if detail == "canceled_no_motion" else result.NOT_READY
                task = self.ledger.not_ready(task["task_id"], detail, code=code)
                result.code, result.detail = task["result_code"], task["detail"]
        except Exception as error:
            result.code = result.CANCELED if str(error) == "canceled_no_motion" else result.NOT_READY
            result.detail = str(error)
            if self.ledger.storage_error:
                result.code = result.RECHECK_REQUIRED
                result.detail = "durable_state_failed:" + self.ledger.storage_error
                if task is None:
                    task = self.ledger.snapshot()["tasks"].get(request["task_id"])
            if task is not None:
                try:
                    task = self.ledger.not_ready(task["task_id"], result.detail, code=result.code)
                    result.code, result.detail = task["result_code"], task["detail"]
                except Exception as storage_error:
                    task = self.ledger.task(task["task_id"])
                    result.code = result.RECHECK_REQUIRED
                    result.detail = "durable_state_failed:" + str(storage_error)
                    self.get_logger().error(result.detail)
        if task is not None:
            result.handoff = self._record(task)
        if goal_handle.is_cancel_requested:
            goal_handle.canceled()
        else:
            goal_handle.abort()
        return result


def main(args=None):
    rclpy.init(args=args)
    node = None
    executor = MultiThreadedExecutor(num_threads=4)
    try:
        node = NeroHandoffNode()
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            try:
                for task in node.ledger.snapshot()["tasks"].values():
                    if not task["terminal"] and task["phase"] != "HOLD":
                        node.ledger.hold(task["task_id"], "nero_shutdown_resynchronization_required")
            except Exception as error:
                node.get_logger().error("shutdown_state_preservation_failed:" + str(error))
            finally:
                executor.shutdown(timeout_sec=2.0)
                node.server.destroy()
                node.ledger.close()
                node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
