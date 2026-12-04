"""NERO-owned durable task records and evidence checks; never issues motion.

The main coordinator owns reservations, occupancy and rotation. This module only
consumes that authority. ROS stamps are nanoseconds; local deadlines use monotonic
time and are deliberately never restored across a process restart.
"""
from copy import deepcopy
from collections.abc import Mapping
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import uuid

import yaml

from robot1.taxonomy import CLASS_SCHEMA, SHAPE_CLASSES


CONTEXT = ("task_id", "object_instance_id", "coordinator_epoch", "coordinator_boot_id",
           "participant_boot_id", "input_slot_id", "station_id", "index_seq", "view_seq",
           "calibration_id", "reservation_token")
CAPTURE_CONTEXT = CONTEXT + ("operation", "capture_request_id", "attempt_seq", "view_role")


class ContractError(ValueError):
    pass


def stamp_ns(value):
    sec, nano = value["sec"], value["nanosec"]
    if type(sec) is not int or type(nano) is not int or not 0 <= sec < 2**31 or not 0 <= nano < 10**9:
        raise ContractError("invalid_ros_stamp")
    return sec * 10**9 + nano


def _time_ns(value):
    if type(value) is not int or not 0 < value < 2**31 * 10**9:
        raise ContractError("positive_integer_ros_nanoseconds_required")
    return value


def _plain(value):
    """Keep ROS ordered mappings portable and reject nonfinite persisted numbers."""
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite_state_or_request_value")
    return value


def fingerprint(value):
    encoded = yaml.safe_dump(_plain(value), allow_unicode=True, sort_keys=True)
    return hashlib.sha256(encoded.encode()).hexdigest()


class NeroLedger:
    """One process per explicitly configured stable state path.

    All public results are copies. Locks protect only local transitions and disk
    persistence, never an external service wait. Invalid/corrupt files fail startup.
    """
    def __init__(self, state_path):
        requested_path = Path(state_path)
        if not requested_path.is_absolute():
            raise ValueError("state_path must be absolute and stable across restarts")
        self.path = requested_path.resolve()
        if self.path.suffix not in (".yaml", ".yml"):
            raise ValueError("state_path must end in .yaml or .yml; a same-stem legacy .json is imported read-only")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        legacy_path = self.path.with_suffix(".json")
        self._file_locks = []
        # Share the old lock as well: an older process must not keep writing the
        # JSON ledger while this process migrates or owns its YAML replacement.
        try:
            for path in (legacy_path, self.path.with_suffix(".yaml"), self.path.with_suffix(".yml")):
                stream = path.with_suffix(path.suffix + ".lock").open("a+")
                self._file_locks.append(stream)
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.close()
            raise RuntimeError("another NERO process owns this state_path")
        except Exception:
            self.close()
            raise
        self.boot_id = uuid.uuid4().hex
        self.storage_error = ""
        self._persisted_tasks = {}
        self.state = {"schema": "nero-task-ledger-v1", "boot_id": self.boot_id,
                      "fingerprint_version": "yaml-v1",
                      "coordinator_epoch": "", "coordinator_boot_id": "", "hold": False,
                      "hold_reason": "", "tasks": {}}
        try:
            alternate_path = self.path.with_suffix(".yml" if self.path.suffix == ".yaml" else ".yaml")
            if alternate_path.exists():
                raise ValueError("both YAML state suffixes exist; reconcile the ledgers before startup")
            source = self.path if self.path.exists() else legacy_path
            if source.exists():
                raw = source.read_bytes()
                try:
                    saved = json.loads(raw)
                except json.JSONDecodeError:
                    saved = yaml.safe_load(raw)
                if (not isinstance(saved, dict) or saved.get("schema") != self.state["schema"]
                        or not isinstance(saved.get("tasks"), dict)):
                    raise ValueError("invalid NERO state schema; preserve the file for recovery")
                if source == legacy_path:
                    saved["legacy_json_source"] = {"path": str(legacy_path),
                        "sha256": hashlib.sha256(raw).hexdigest()}
                elif legacy_path.exists():
                    origin = saved.get("legacy_json_source", {})
                    if (origin.get("path") != str(legacy_path)
                            or origin.get("sha256") != hashlib.sha256(legacy_path.read_bytes()).hexdigest()):
                        raise ValueError("YAML and legacy JSON state disagree; reconcile both preserved files")
                self._persisted_tasks = deepcopy(saved["tasks"])
                self.state = saved
                self.state.update(boot_id=self.boot_id, fingerprint_version="yaml-v1", hold=True,
                                  hold_reason="nero_restarted_resynchronization_required")
                for task in self.state["tasks"].values():
                    task.setdefault("goal_fingerprint_version", "json-v1")
                    if task.get("geometry_schema") != CLASS_SCHEMA:
                        self.state["hold_reason"] = "legacy_geometry_contract_requires_reconciliation"
                        # Preserve the historical geometry and result. It must not
                        # be replayed as a new B/C/H request, including terminal tasks.
                        if not task["terminal"]:
                            self._hold(task, "legacy_geometry_contract_requires_reconciliation")
                    if task["goal_fingerprint_version"] != "yaml-v1":
                        self.state["hold_reason"] = "legacy_request_fingerprint_requires_reconciliation"
                    if not task["terminal"] and task["phase"] != "HOLD":
                        self._hold(task, "unfinished_task_on_nero_restart")
            self._save()
        except Exception:
            self.close()
            raise

    def close(self):
        for stream in self._file_locks:
            stream.close()

    def _save(self):
        self._writable()
        temporary = self.path.with_name("." + self.path.name + "." + self.boot_id + ".tmp")
        try:
            with temporary.open("x") as stream:
                yaml.safe_dump(_plain(self.state), stream, allow_unicode=True, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
            descriptor = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            self._persisted_tasks = deepcopy(self.state["tasks"])
        except Exception as error:
            # The rename may already have happened: never continue from an ambiguous write.
            self.storage_error = str(error)
            self.state.update(hold=True, hold_reason="durable_state_failed")
            for task_id, task in self.state["tasks"].items():
                if not task["terminal"] or self._persisted_tasks.get(task_id) != task:
                    self._hold(task, "durable_state_failed")
            raise
        finally:
            if temporary.exists():
                temporary.unlink()

    def _writable(self):
        if self.storage_error:
            raise RuntimeError("durable_state_failed_restart_and_reconcile_required:" + self.storage_error)

    @staticmethod
    def _hold(task, reason):
        if task.get("intent") in ("PICK", "PLACE"):
            task["custody"] = "UNKNOWN"
        task.update(phase="HOLD", detail=reason, arm_clear=False, terminal=False,
                    result_code=11, entry_validated=False)

    def snapshot(self):
        with self.lock:
            return deepcopy(self.state)

    def task(self, task_id):
        with self.lock:
            return deepcopy(self.state["tasks"][task_id])

    def observe_main(self, snapshot):
        """Consume identity changes; a snapshot never clears a recovery HOLD."""
        epoch, boot = snapshot["coordinator_epoch"], snapshot["coordinator_boot_id"]
        if not epoch.strip() or not boot.strip():
            raise ContractError("main_epoch_and_boot_required")
        with self.lock:
            self._writable()
            old = (self.state["coordinator_epoch"], self.state["coordinator_boot_id"])
            new = (epoch, boot)
            changed = old != new
            if old[0] and changed:
                self.state.update(hold=True, hold_reason="main_restarted_or_epoch_changed")
            for task in self.state["tasks"].values():
                if task["terminal"] or task["phase"] == "HOLD":
                    continue
                keys = ("coordinator_epoch", "coordinator_boot_id", "input_slot_id", "station_id",
                        "index_seq", "view_seq")
                if any(task.get(key) != snapshot.get(key) for key in keys):
                    self._hold(task, "main_context_changed")
                    changed = True
                elif task.get("reservation_token"):
                    if (not snapshot["turntable_stopped"] or not snapshot["support_stopped"]
                            or snapshot["rotation_permitted"]
                            or snapshot.get("reservation_token") != task["reservation_token"]
                            or not snapshot.get("panda_clear") or not snapshot.get("nero_input_phase")):
                        self._hold(task, "main_motion_or_interlock_lost")
                        changed = True
            self.state.update(coordinator_epoch=epoch, coordinator_boot_id=boot)
            if changed:
                self._save()

    def submit(self, goal):
        """Persist task->object before any external call. Return new/replay/conflict/busy."""
        digest = fingerprint(goal)
        task_id = goal["task_id"]
        if not isinstance(task_id, str) or not task_id.strip():
            raise ContractError("task_id_required")
        with self.lock:
            self._writable()
            existing = self.state["tasks"].get(task_id)
            if existing:
                if (existing.get("goal_fingerprint_version") != "yaml-v1"
                        or existing.get("geometry_schema") != CLASS_SCHEMA):
                    return "legacy", deepcopy(existing)
                return ("replay" if existing["goal_sha256"] == digest else "conflict", deepcopy(existing))
            if goal.get("geometry_id") not in SHAPE_CLASSES:
                raise ContractError("three_shape_classes_B_C_H_required")
            if not str(goal.get("geometry_profile", "")).startswith("rgbd_shape_fit_verified_support_plane:"):
                raise ContractError("observed_rgbd_shape_fit_source_required")
            if self.state["hold"] or any(not entry["terminal"] for entry in self.state["tasks"].values()):
                return "busy", None
            task = {key: deepcopy(goal[key]) for key in CONTEXT if key in goal}
            task.update(task_id=task_id, object_instance_id=goal.get("object_instance_id") or uuid.uuid4().hex,
                        participant_boot_id=self.boot_id, goal_sha256=digest,
                        goal_fingerprint_version="yaml-v1", geometry_schema=CLASS_SCHEMA, phase="SELECTED",
                        custody="SUPPLY", intent="", placed=False, arm_clear=False,
                        occupancy_confirmed=False, terminal=False, result_code=13,
                        detail="selected_observation_no_motion", attempts={}, capture_request_id="",
                        attempt_seq=0, entry_validated=False)
            task["selected_observation"] = deepcopy(goal.get("object_center"))
            for key in ("geometry_id", "geometry_profile", "handling_label", "observation_id"):
                task[key] = goal.get(key, "")
            self.state["tasks"][task_id] = task
            self._save()
            return "new", deepcopy(task)

    def not_ready(self, task_id, detail, *, code=13):
        with self.lock:
            self._writable()
            task = self.state["tasks"][task_id]
            if task["phase"] == "HOLD" or task["terminal"]:
                return deepcopy(task)
            if task["intent"] or task.get("reservation_token"):
                self._hold(task, detail)
            else:
                task.update(phase="NOT_READY", detail=detail, terminal=True, result_code=code)
            self._save()
            return deepcopy(task)

    def hold(self, task_id, detail):
        with self.lock:
            self._writable()
            task = self.state["tasks"][task_id]
            if task["terminal"]:
                return deepcopy(task)
            self._hold(task, detail)
            self._save()
            return deepcopy(task)

    @staticmethod
    def _same_context(task, response, keys=CONTEXT):
        if any(task.get(key) != response.get(key) for key in keys):
            raise ContractError("response_context_mismatch")

    def reservation(self, task_id, response, *, now_ros_ns, validation=False):
        """Store a main-issued token; main must atomically block rotation first."""
        with self.lock:
            self._writable()
            task = self.state["tasks"][task_id]
            if task["phase"] == "HOLD" or task["terminal"]:
                raise ContractError("task_not_active")
            _time_ns(now_ros_ns)
            if (validation and task["phase"] not in ("RESERVED", "CAPTURED")
                    or not validation and task["phase"] != "SELECTED"):
                raise ContractError("reservation_operation_out_of_phase")
            keys = tuple(key for key in CONTEXT if key != "reservation_token")
            keys = (CONTEXT if validation else keys) + ("geometry_id", "geometry_profile", "observation_id")
            self._same_context(task, response["handoff"], keys)
            if not (response["accepted"] is True and type(response["code"]) is int and response["code"] == 0
                    and response["rotation_locked"] is True and response["turntable_stopped"] is True
                    and response["support_stopped"] is True
                    and response["reservation_token"].strip()
                    and stamp_ns(response["expires_at"]) > now_ros_ns
                    and response["handoff"]["reservation_token"] == response["reservation_token"]):
                raise ContractError("reservation_not_authorized")
            task["reservation_token"] = response["reservation_token"]
            task["entry_validated"] = bool(validation)
            task["reservation_expires_ns"] = stamp_ns(response["expires_at"])
            task["entry_validated_ns"] = now_ros_ns if validation else 0
            if not validation:
                task["phase"] = "RESERVED"
            self._save()

    def intent(self, task_id, operation, *, now_ros_ns, entry_validation_max_age_ns=500_000_000):
        """Durably acknowledge intent before a caller may issue a physical command."""
        expected = {"PICK": ("RESERVED", "SUPPLY"), "BOTTOM_VIEW": ("HELD", "GRIPPER"),
                    "PLACE": ("CAPTURED", "GRIPPER"), "CLEAR": ("PLACED", "SLOT")}
        with self.lock:
            self._writable()
            _time_ns(now_ros_ns)
            _time_ns(entry_validation_max_age_ns)
            task = self.state["tasks"][task_id]
            if (operation not in expected or (task["phase"], task["custody"]) != expected[operation]
                    or task["intent"] or task["terminal"]):
                raise ContractError("invalid_physical_phase")
            if operation in ("PICK", "PLACE"):
                age = now_ros_ns - task["entry_validated_ns"]
                if (not task["entry_validated"] or not 0 <= age < entry_validation_max_age_ns
                        or now_ros_ns >= task["reservation_expires_ns"]):
                    raise ContractError("fresh_unexpired_entry_validation_required")
            if now_ros_ns < task.get("last_evidence_ns", 0):
                raise ContractError("intent_precedes_last_physical_evidence")
            task.update(intent=operation, intent_started_ns=now_ros_ns, arm_clear=False, entry_validated=False)
            self._save()

    def confirm(self, task_id, operation, *, observed_ns, now_ros_ns, evidence_id, confirmed):
        """Explicit observer evidence only; command acceptance is insufficient."""
        with self.lock:
            self._writable()
            _time_ns(observed_ns)
            _time_ns(now_ros_ns)
            task = self.state["tasks"][task_id]
            evidence = dict(observed_ns=observed_ns, evidence_id=evidence_id)
            previous = task.get("physical_evidence", {})
            if (task["phase"] != "HOLD" and confirmed is True
                    and previous.get(operation) == evidence and observed_ns <= now_ros_ns):
                return
            if (task["phase"] == "HOLD" or task["intent"] != operation or confirmed is not True
                    or not evidence_id.strip()
                    or any(item["evidence_id"] == evidence_id for item in previous.values())
                    or not max(task.get("last_evidence_ns", 0), task.get("intent_started_ns", 0)) < observed_ns <= now_ros_ns):
                raise ContractError("fresh_physical_evidence_required")
            phase, custody = {"PICK": ("HELD", "GRIPPER"),
                              "BOTTOM_VIEW": ("BOTTOM_STOPPED", "GRIPPER"),
                              "PLACE": ("PLACED", "SLOT"), "CLEAR": ("CLEAR", "SLOT")}[operation]
            task.update(phase=phase, custody=custody, intent="", last_evidence_ns=observed_ns,
                        evidence_id=evidence_id)
            task.setdefault("physical_evidence", {})[operation] = evidence
            if operation == "BOTTOM_VIEW":
                task["bottom_stopped_ns"] = observed_ns
            if operation == "PLACE":
                task.update(placed=True, placed_ns=observed_ns)
            if operation == "CLEAR":
                task.update(arm_clear=True, arm_clear_ns=observed_ns)
            self._save()

    def begin_capture(self, task_id, request, *, maximum_attempts):
        with self.lock:
            self._writable()
            if type(maximum_attempts) is not int or not 0 < maximum_attempts < 2**32:
                raise ContractError("positive_capture_attempt_limit_required")
            task = self.state["tasks"][task_id]
            self._same_context(task, request)
            capture_id = request["capture_request_id"]
            digest = fingerprint(request)
            existing = task["attempts"].get(capture_id)
            if existing:
                if existing.get("fingerprint_version") != "yaml-v1":
                    raise ContractError("legacy_capture_fingerprint_requires_reconciliation")
                if existing["sha256"] != digest:
                    raise ContractError("capture_id_content_conflict")
                return deepcopy(existing.get("result"))
            if (task["phase"] != "BOTTOM_STOPPED" or task["custody"] != "GRIPPER" or request["operation"] != 0
                    or not capture_id.strip() or request["view_role"] != "supply_bottom"
                    or type(request["attempt_seq"]) is not int
                    or request["attempt_seq"] != task["attempt_seq"] + 1
                    or request["attempt_seq"] > maximum_attempts
                    or stamp_ns(request["stopped_at"]) != task["bottom_stopped_ns"]
                    or stamp_ns(request["not_before"]) < task["bottom_stopped_ns"]):
                raise ContractError("invalid_capture_phase_attempt_or_stop")
            task.update(capture_request_id=capture_id, attempt_seq=request["attempt_seq"], phase="WAITING_CAPTURE")
            task["attempts"][capture_id] = {"sha256": digest, "fingerprint_version": "yaml-v1",
                                            "request": deepcopy(request)}
            self._save()
            return None

    def capture_result(self, task_id, response, *, now_ros_ns, maximum_attempts):
        with self.lock:
            self._writable()
            _time_ns(now_ros_ns)
            if type(maximum_attempts) is not int or not 0 < maximum_attempts < 2**32:
                raise ContractError("positive_capture_attempt_limit_required")
            task = self.state["tasks"][task_id]
            current = task["capture_request_id"]
            if response.get("capture_request_id") != current:
                raise ContractError("obsolete_capture_attempt")
            attempt = task["attempts"][current]
            if "result" in attempt:
                if fingerprint(attempt["result"]) != fingerprint(response):
                    raise ContractError("capture_result_conflict")
                return attempt["accepted"]
            if task["phase"] != "WAITING_CAPTURE":
                raise ContractError("capture_phase_changed")
            self._same_context(attempt["request"], response, CAPTURE_CONTEXT)
            image_ns = stamp_ns(response["image_header"]["stamp"])
            previous = max((entry.get("image_ns", 0) for entry in task["attempts"].values()), default=0)
            accepted = (response["code"] == 0 and response["saved"] is True
                        and bool(response["saved_uri"].strip()) and response["bottom_visible"] is True
                        and response["turntable_stopped"] is True and response["support_stopped"] is True
                        and bool(response["image_header"]["frame_id"].strip())
                        and max(stamp_ns(attempt["request"]["not_before"]), previous) < image_ns <= now_ros_ns
                        and response["label_observation"] in ("DETECTED", "NOT_PRESENT", "UNREADABLE")
                        and response["handling_label"] in ("N", "H", "F", "UNKNOWN")
                        and (response["label_observation"] == "DETECTED" or response["handling_label"] == "UNKNOWN"))
            attempt.update(result=deepcopy(response), accepted=accepted,
                           image_ns=image_ns if 0 < image_ns <= now_ros_ns else 0)
            if accepted:
                task.update(phase="CAPTURED", handling_label=response["handling_label"])
            elif task["attempt_seq"] >= maximum_attempts:
                self._hold(task, "capture_attempts_exhausted")
            else:
                task["phase"] = "BOTTOM_STOPPED"
            self._save()
            return accepted

    def occupancy(self, task_id, evidence, *, now_ros_ns):
        with self.lock:
            self._writable()
            _time_ns(now_ros_ns)
            task = self.state["tasks"][task_id]
            self._same_context(task, evidence)
            _time_ns(evidence["observed_ns"])
            if (task["phase"] == "COMMITTED" and task.get("occupancy_evidence") == evidence
                    and evidence["observed_ns"] <= now_ros_ns):
                return
            if (task["phase"] != "CLEAR" or not task["placed"] or not task["arm_clear"]
                    or evidence["occupancy_confirmed"] is not True
                    or not task["arm_clear_ns"] < evidence["observed_ns"] <= now_ros_ns):
                raise ContractError("fresh_main_occupancy_after_clear_required")
            task.update(phase="COMMITTED", occupancy_confirmed=True,
                        occupancy_ns=evidence["observed_ns"], occupancy_evidence=deepcopy(evidence),
                        terminal=True, result_code=0)
            self._save()
