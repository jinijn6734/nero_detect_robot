"""Preview recognition or collect unlabelled RGB from the existing ROS camera."""

# ==================== 사용자 자동 실물 수집 설정 ====================
# learning.py capture / source의 capture 모드 기본값. CLI와 NERO_CAPTURE_*가 우선.
CAPTURE_PARAMS = {
    "interval": 2.0,       # 저장 검사 간격 [초]; 첫 fresh 프레임은 즉시 검사
    "max_images": 300,     # 실제 저장 장수 상한; 0=장수 제한 없음
    "min_change": 2.0,     # 마지막 저장 영상과 축소 grayscale 평균 절대차 [0..255]; 0=유사도 필터 끔
    "seconds": 0.0,        # 총 실행시간 [초]; 0=시간 제한 없음
    "wait_seconds": 30.0,  # 새 RGB가 없을 때 종료까지 기다리는 시간 [초]
    "split": "train",     # 세션 전체 예정 split; 정답 작성 후 별도 학습 자료로 구성
}
# 비교 영상만 160×120으로 축소한다. 저장 PNG는 원본 해상도·픽셀이다.
# ================================================================

# RealSense SDK 시리얼 → 자주 쓰는 카메라 기종. 선행 0을 보존한다.
CAMERA_MODELS = {
    "013222070162": "D435",
    "263722071793": "D435i",
    "263822078177": "D435i",
}

import os
from pathlib import Path
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time

# Local socket only: height, width, byte count, frame-id bytes, arrival, ROS stamp.
_HEADER = struct.Struct("<IIIIdqI")


def _camera_filter(name, serial, device_type, requested):
    """Use the same serial/model pairing for SDK discovery and ROS DeviceInfo."""
    name = name.replace("_", " ").strip()
    if not serial or (requested and serial != requested):
        return None
    if device_type and not re.search(device_type, name, re.I):
        return None
    if serial in CAMERA_MODELS:
        expected = CAMERA_MODELS[serial]
        pattern = re.escape(expected.lower()) + "$"
        if not re.search(pattern, name, re.I):
            raise ValueError(f"SDK serial {serial} is registered as {expected}, got {name}")
        return pattern
    # Unlisted cameras remain available through an explicit SDK serial or type.
    if device_type:
        return device_type
    if requested and re.search(r"d435i?$", name, re.I):
        return r"d435i?$"
    return None


def connected_cameras():
    """Return local RealSense SDK names, serial strings and firmware, including new devices."""
    result = subprocess.run(["rs-enumerate-devices", "-s", "--no-eth"], timeout=10,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    listing = result.stdout
    if result.returncode and "No device detected" not in listing:
        raise RuntimeError(listing.strip() or "RealSense SDK lookup failed")
    devices = []
    for line in listing.splitlines():
        fields = line.rsplit(None, 2)
        if len(fields) != 3 or "realsense" not in fields[0].lower():
            continue
        name, serial, firmware = fields
        if re.fullmatch(r"[0-9A-Za-z_-]+", serial) and re.match(r"\d+\.", firmware):
            devices.append((name.strip(), serial, firmware))
    return devices


def _select_camera(device_type, requested):
    """Never guess which of two matching cameras to open."""
    matches = []
    devices = connected_cameras()
    for name, serial, _ in devices:
        pattern = _camera_filter(name, serial, device_type, requested)
        if pattern:
            matches.append((serial, pattern))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one matching RealSense, found {len(matches)}. "
                           f"Check NERO_CAMERA_SERIAL against rs-enumerate-devices -s:\n{devices}")
    return matches[0]


def _verify_camera(node, publisher, topic, device_type, serial, destination):
    """Check the identity of the node actually sending RGB, including reused drivers."""
    import rclpy
    import yaml
    from realsense2_camera_msgs.srv import DeviceInfo

    service = f"{publisher.node_namespace.rstrip('/')}/{publisher.node_name}/device_info"
    client = node.create_client(DeviceInfo, service)
    if not client.wait_for_service(timeout_sec=3.0):
        raise RuntimeError(f"Cannot verify the RGB camera via {service}")
    future = client.call_async(DeviceInfo.Request())
    rclpy.spin_until_future_complete(node, future, timeout_sec=3.0)
    info = future.result() if future.done() else None
    if info is None or not _camera_filter(info.device_name, info.serial_number, device_type, serial):
        raise RuntimeError(f"RGB device mismatch: expected {device_type} {serial}, received {info}")
    with Path(destination).open("x") as stream:
        yaml.safe_dump(dict(topic=topic, service=service, serial_number=info.serial_number,
                            publisher_gid=bytes(publisher.endpoint_gid).hex(),
                            device_name=info.device_name, physical_port=info.physical_port,
                            firmware_version=info.firmware_version), stream)


def _probe_rgb(topic, seconds, mode, *camera):
    """Launcher probe: distinguish absent publishers from ROS errors or stale RGB."""
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    if mode not in ("publishers", "frame") or not 0 < seconds <= 60:
        raise ValueError("RGB probe needs publishers/frame mode and a timeout in (0, 60]")
    # Fast DDS can print a transport error yet expose an empty graph. Check the
    # required local UDP access first so a denied query never means "no camera".
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as transport:
        transport.bind(("0.0.0.0", 0))
    rclpy.init()
    node = rclpy.create_node(f"nero_rgb_probe_{os.getpid()}")
    received = False

    def receive(msg):
        nonlocal received
        if (msg.encoding not in ("rgb8", "bgr8") or msg.height <= 0 or msg.width <= 0
                or msg.step < msg.width * 3 or len(msg.data) != msg.height * msg.step):
            raise ValueError("Camera topic must publish valid rgb8/bgr8 image frames")
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        age = (node.get_clock().now().nanoseconds - stamp) / 1e9
        received = stamp > 0 and 0 <= age <= 2

    try:
        if mode == "frame":
            node.create_subscription(Image, topic, receive, qos_profile_sensor_data)
        deadline = time.monotonic() + seconds
        publishers = []
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.1)
            publishers = node.get_publishers_info_by_topic(topic)
            if len(publishers) > 1:
                raise RuntimeError(f"Multiple RGB publishers on {topic}; choose one camera topic")
            if any(info.topic_type != "sensor_msgs/msg/Image" for info in publishers):
                raise ValueError(f"Unexpected message type on {topic}")
            if mode == "frame" and received and publishers:
                if camera:
                    _verify_camera(node, publishers[0], topic, *camera)
                print(1, flush=True)
                return
        if mode == "publishers":
            print(len(publishers), flush=True)
        else:
            raise TimeoutError(f"No fresh RGB frame on {topic} within {seconds:g} seconds")
    finally:
        node.destroy_node()
        rclpy.shutdown()


def _ros_reader(fd, topic, verified_camera=None):
    """System Python ROS subscriber; no user-site ML imports or camera ownership."""
    import numpy as np
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy._rclpy_pybind11 import RCLError
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from sensor_msgs.msg import Image

    expected_gid = None
    if verified_camera:
        import yaml
        info = yaml.safe_load(Path(verified_camera).read_text())
        if info["topic"] != topic or not info["publisher_gid"]:
            raise ValueError("Missing verified RGB publisher identity")
        expected_gid = info["publisher_gid"]
    channel = socket.socket(fileno=fd)
    rclpy.init()
    node = rclpy.create_node(f"nero_rgb_preview_{os.getpid()}")
    qos = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                     reliability=ReliabilityPolicy.BEST_EFFORT)
    last_stamp = 0

    def receive(msg):
        nonlocal last_stamp
        arrived = time.monotonic()
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        age = (node.get_clock().now().nanoseconds - stamp) / 1e9
        if (stamp <= last_stamp or not 0 <= msg.header.stamp.nanosec < 1_000_000_000
                or not 0 <= age <= 2):
            return
        if expected_gid:
            publishers = node.get_publishers_info_by_topic(topic)
            if not publishers:
                return
            if len(publishers) != 1 or bytes(publishers[0].endpoint_gid).hex() != expected_gid:
                raise RuntimeError("RGB publisher changed. Reconnect and confirm the camera serial.")
        if msg.encoding not in ("rgb8", "bgr8"):
            raise ValueError(f"Expected rgb8/bgr8, received {msg.encoding}")
        if (msg.width <= 0 or msg.height <= 0 or not msg.header.frame_id
                or msg.step < msg.width * 3 or len(msg.data) != msg.height * msg.step):
            raise ValueError("Invalid RGB row stride or payload")
        rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
        bgr = rows[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        if msg.encoding == "rgb8":
            bgr = bgr[:, :, ::-1]
        payload = bgr.tobytes()
        frame_id = msg.header.frame_id.encode("utf-8")
        channel.sendall(_HEADER.pack(msg.height, msg.width, len(payload), len(frame_id),
                                     arrived, msg.header.stamp.sec, msg.header.stamp.nanosec))
        channel.sendall(frame_id)
        channel.sendall(payload)
        last_stamp = stamp

    node.create_subscription(Image, topic, receive, qos)
    print(f"ROS reader: {topic}; user_site={__import__('site').ENABLE_USER_SITE}; numpy={np.__file__}",
          file=sys.stderr, flush=True)
    try:
        rclpy.spin(node)
    except (BrokenPipeError, ConnectionResetError):
        print("RGB preview connection closed; stopping ROS reader.", file=sys.stderr, flush=True)
    except (ExternalShutdownException, KeyboardInterrupt):
        pass
    except RCLError:
        if rclpy.ok():
            raise
    finally:
        channel.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def _read_exact(channel, count):
    result = bytearray()
    while len(result) < count:
        part = channel.recv(count - len(result))
        if not part:
            raise EOFError("ROS RGB reader disconnected")
        result.extend(part)
    return result


class RosRgbStream:
    """Share the existing system-Python ROS reader between preview and capture."""

    def __init__(self, topic, log_directory, stderr=None, *, monitor=None, verified_camera=None):
        self.frame, self.error = None, None
        self.lock = threading.Lock()
        self.parent, child = socket.socketpair()
        environment = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1",
                           ROS_LOG_DIR=str(log_directory))
        environment.pop("PYTHONHOME", None)
        self.monitor = monitor is not None
        try:
            if self.monitor:
                monitor_launcher, serial, device_type = monitor
                # The existing launcher owns discovery, DeviceInfo and driver cleanup.
                # Use stdin for the reader socket so the launcher's flock fd stays independent.
                environment.update(NERO_CAMERA_MODE="monitor", NERO_SHAPE_DIAGNOSTIC="0",
                                   NERO_CAMERA_SERIAL=serial, NERO_CAMERA_DEVICE_TYPE=device_type,
                                   NERO_MONITOR_SESSION=str(Path(log_directory).parent))
                environment.setdefault("ROS_LOCALHOST_ONLY", "1")
                self.process = subprocess.Popen(
                    ["/bin/bash", str(monitor_launcher)], env=environment, stdin=child,
                    stdout=stderr, stderr=stderr, start_new_session=True)
            else:
                camera_args = [str(verified_camera)] if verified_camera is not None else []
                self.process = subprocess.Popen(
                    ["/usr/bin/python3", "-s", str(Path(__file__).resolve()), "--ros-reader",
                     str(child.fileno()), topic, *camera_args], env=environment, pass_fds=(child.fileno(),),
                    start_new_session=True, stderr=stderr)
        except BaseException:
            self.parent.close()
            raise
        finally:
            child.close()
        self.reader = threading.Thread(target=self._receive_latest, daemon=True)
        self.reader.start()

    def _receive_latest(self):
        import numpy as np
        try:
            sequence = 0
            while True:
                height, width, size, frame_len, arrival, sec, nsec = _HEADER.unpack(
                    _read_exact(self.parent, _HEADER.size))
                if not (0 < size <= 32 * 1024 * 1024 and size == height * width * 3
                        and 0 < frame_len <= 1024):
                    raise ValueError("Invalid local RGB frame")
                frame_id = _read_exact(self.parent, frame_len).decode("utf-8")
                frame = np.frombuffer(_read_exact(self.parent, size), np.uint8).reshape(height, width, 3)
                sequence += 1
                with self.lock:
                    self.frame = (sequence, frame, arrival, sec, nsec, frame_id)
        except Exception as exc:
            with self.lock:
                self.error = f"{type(exc).__name__}: {exc}"

    def latest(self):
        with self.lock:
            return self.frame, self.error

    def close(self):
        if self.process.poll() is None:
            if self.monitor:
                # Only this new session. The launcher's EXIT trap owns its separate driver.
                try:
                    os.killpg(self.process.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
            else:
                self.process.terminate()
            try:
                self.process.wait(timeout=8 if self.monitor else 3)
            except subprocess.TimeoutExpired:
                if self.monitor:
                    try:
                        os.killpg(self.process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                else:
                    self.process.kill()
                self.process.wait(timeout=7 if self.monitor else 3)
        self.parent.close()
        self.reader.join(timeout=1)


def capture_thumbnail(bgr):
    """Similarity input only; never used as the saved image."""
    import cv2
    return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (160, 120), interpolation=cv2.INTER_AREA)


def capture_difference(current, previous):
    import numpy as np
    if previous is None:
        return None
    return float(np.abs(current.astype(np.float32) - previous.astype(np.float32)).mean())


def save_capture_frame(directory, manifest, frame, scene_id):
    """Save one fresh, unmodified RGB frame for human annotation.

    ``frame`` is the reader tuple (sequence, BGR, arrival, sec, nsec, frame_id).
    The PNG is committed before its manifest record; no annotation is inferred.
    """
    from datetime import datetime, timezone
    from hashlib import sha256
    from copy import deepcopy
    import tempfile
    import cv2
    import numpy as np
    from .learning import read_yaml, write_yaml

    sequence, bgr, arrival, sec, nsec, frame_id = frame
    age = time.monotonic() - arrival
    if not 0 <= age <= 2:
        raise ValueError("Raw capture requires a frame received within two seconds")
    if sec < 0 or not 0 <= nsec < 1_000_000_000 or sec * 1_000_000_000 + nsec <= 0 or not frame_id:
        raise ValueError("Raw capture requires a valid positive ROS stamp and frame_id")
    if (bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3
            or not all(bgr.shape[:2])):
        raise ValueError("Raw capture requires a nonempty uint8 BGR frame")
    if manifest.get("camera"):
        native = manifest["camera"]["raw_color"]
        if bgr.shape[:2] != (native["height"], native["width"]):
            raise ValueError("Captured RGB resolution differs from the recorded camera intrinsics")
    directory = Path(directory)
    # Include the original grid, then RGB channel bytes, independent of PNG encoding.
    digest = sha256(str(bgr.shape).encode() + bgr[:, :, ::-1].tobytes()).hexdigest()
    for record in manifest["records"]:
        if record["decoded_rgb_sha256"] == digest:
            updated = deepcopy(manifest)
            updated["duplicate_captures"] += 1
            write_yaml(directory / "capture_manifest.yaml", updated)
            manifest.update(updated)
            return dict(status="duplicate", image=record["image"],
                        scene_id=record["scene_id"], duplicate_captures=manifest["duplicate_captures"])
    image = Path("images") / f"{manifest['session_id']}-frame-{len(manifest['records']) + 1:06d}.png"
    destination = directory / image
    if destination.exists():
        raise FileExistsError(f"Refusing to replace a captured image: {destination}")
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".capture-", suffix=".png", delete=False) as file:
        temporary = Path(file.name)
    published = False
    try:
        if not cv2.imwrite(str(temporary), bgr):
            raise OSError(f"Could not save raw RGB: {destination}")
        record = dict(image=image.as_posix(), annotation_status="unlabelled",
                      session_id=manifest["session_id"], preview_session_id=manifest["preview_session_id"],
                      scene_id=scene_id, split=manifest["split"], topic=manifest["topic"],
                      source_sequence=sequence, ros_stamp=dict(sec=sec, nanosec=nsec), frame_id=frame_id,
                      image_width=bgr.shape[1], image_height=bgr.shape[0],
                      saved_at_utc=datetime.now(timezone.utc).isoformat(),
                      rgb_age_ms=age * 1000, decoded_rgb_sha256=digest,
                      png_sha256=sha256(temporary.read_bytes()).hexdigest())
        updated = deepcopy(manifest)
        updated["records"].append(record)
        updated["images_saved"] = len(updated["records"])
        os.replace(temporary, destination)
        published = True
        write_yaml(directory / "capture_manifest.yaml", updated)
    except (Exception, KeyboardInterrupt):
        if published or destination.exists():
            # Cancellation can arrive just after write_yaml's atomic replace.
            # Keep the PNG if its record already reached the manifest.
            try:
                committed = read_yaml(directory / "capture_manifest.yaml") == updated
            except (OSError, ValueError):
                committed = False
            if committed:
                manifest.update(updated)
            else:
                destination.unlink(missing_ok=True)
        raise
    finally:
        temporary.unlink(missing_ok=True)
    manifest.update(updated)
    return dict(status="saved", image=record["image"], scene_id=scene_id,
                images_saved=manifest["images_saved"])


def run_capture(args):
    """Collect original RGB independently of YOLO and of camera ownership."""
    from datetime import datetime, timezone
    import math
    import cv2
    import numpy as np
    import yaml
    from .learning import write_yaml
    from .taxonomy import CLASS_SCHEMA, SHAPE_CLASSES
    from .handling import HANDLING_SCHEMA, HANDLING_CLASSES
    from .label_stickers import LABEL_SCHEMA, LABEL_CLASSES

    if (not all(math.isfinite(x) for x in (args.interval, args.min_change, args.seconds, args.wait_seconds))
            or args.interval <= 0 or not 0 <= args.min_change <= 255
            or args.max_images < 0 or args.seconds < 0 or args.wait_seconds <= 0):
        raise ValueError("Invalid interval, image count, difference, duration or waiting limit")
    if not args.topic.startswith("/"):
        raise ValueError("Use an absolute ROS RGB topic")
    root = args.project_root.expanduser().resolve()
    destination = args.capture_dir or root / ("output/datasets/real/label" if args.target == "label" else
                                             "output/datasets/real/handling" if args.target == "handling"
                                             else "output/datasets/real/d435")
    camera_profile = None
    if getattr(args, "camera_profile", None):
        from .camera import load_camera
        camera_profile = load_camera(args.camera_profile, allow_example=False)
    destination = destination.expanduser()
    if not destination.is_absolute():
        destination = root / destination
    settings = dict(interval_seconds=args.interval, max_images=args.max_images,
                    min_change_mae=args.min_change, comparison_grid=[160, 120],
                    comparison_reference="last_successfully_saved_frame", seconds=args.seconds,
                    wait_seconds=args.wait_seconds, headless=args.headless)
    if args.check:
        print(yaml.safe_dump(dict(status="configuration_checked", topic=args.topic,
              directory=str(destination.resolve()), target=args.target, split=args.split, settings=settings,
              camera=camera_profile, camera_status="measured" if camera_profile else "missing",
              model_required=False, camera_started=False), sort_keys=False), end="")
        return
    if not args.headless and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise RuntimeError("No desktop display; use --headless for automatic capture without a window")
    session = "capture-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    directory = destination.resolve() / session
    runtime = root / "output/runs/perception" / session
    runtime.mkdir(parents=True, exist_ok=False)
    (directory / "images").mkdir(parents=True, exist_ok=False)
    manifest = dict(schema="robot1-real-rgb-capture-v1", session_id=session,
        preview_session_id=session, preview_directory=str(runtime),
        started_at_utc=datetime.now(timezone.utc).isoformat(), topic=args.topic,
        split=args.split, split_policy="one split for the complete capture session",
        target=args.target,
        class_schema=LABEL_SCHEMA if args.target == "label" else HANDLING_SCHEMA if args.target == "handling" else CLASS_SCHEMA,
        classes=list(LABEL_CLASSES if args.target == "label" else HANDLING_CLASSES if args.target == "handling" else SHAPE_CLASSES), annotation_status="unlabelled",
        camera=camera_profile, camera_status="measured" if camera_profile else "not_recorded",
        acquisition_group=getattr(args, "acquisition_group", None) or session,
        view_role=getattr(args, "view_role", "unconfirmed"),
        capture_mode="automatic_original_rgb", status="waiting", settings=settings,
        current_scene_id=0, images_saved=0, duplicate_captures=0, similar_frames_skipped=0,
        frames_considered=0, records=[])
    manifest_path = directory / "capture_manifest.yaml"
    write_yaml(manifest_path, manifest)
    controls = ("Ctrl+C: stop" if args.headless else
                "P: pause/resume | C: capture fresh frame | N: new scene after rearrangement | Q: stop")
    print(f"Original RGB dataset: {directory}\nSettings: {settings}\n{controls}\n"
          "Saving unlabelled original PNGs from the ROS camera; YOLO is not required.", flush=True)
    stream = None
    title = f"NERO | {args.target} real RGB dataset"
    started = last_report = last_fresh = time.monotonic()
    next_capture, last_sequence, scene_id = started, 0, 0
    reference, grid, paused, force = None, None, False, False
    scene_started = started
    stop_reason = "operator"
    try:
        environment = dict(os.environ, PYTHONNOUSERSITE="1", ROS_LOG_DIR=str(runtime / "ros_log"))
        environment.pop("PYTHONHOME", None)
        probe = subprocess.run(["/usr/bin/python3", "-s", str(Path(__file__).resolve()),
                                "--probe-rgb", args.topic, "2", "publishers"],
                               env=environment, capture_output=True, text=True, timeout=8)
        (runtime / "discovery.log").write_text(probe.stdout + probe.stderr)
        if probe.returncode:
            raise RuntimeError(f"ROS publisher query failed; see {runtime / 'discovery.log'}")
        if probe.stdout.strip() != "1":
            raise RuntimeError(
                f"No running RGB publisher on {args.topic} in ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '0')}. "
                "Direct capture subscribes to an existing ROS camera. To start the camera and capture together, run: "
                f"NERO_CAMERA_MODE=capture source {root / 'src/robot1/scripts/run-shape-camera.sh'}; "
                f"details: {runtime / 'discovery.log'}")
        with (runtime / "reader.log").open("x") as log:
            stream = RosRgbStream(args.topic, runtime / "ros_log", stderr=log)
            if not args.headless:
                cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            while True:
                now = time.monotonic()
                frame, error = stream.latest()
                if error:
                    raise RuntimeError(f"RGB reader failed: {error}; see {runtime / 'reader.log'}")
                fresh = frame is not None and 0 <= now-frame[2] <= 2
                if fresh:
                    last_fresh = frame[2]
                if now-last_fresh >= args.wait_seconds:
                    raise TimeoutError(f"No fresh RGB for {args.wait_seconds:g} seconds; keep the camera running")
                if args.seconds and now-started >= args.seconds:
                    stop_reason = "duration_limit"
                    break
                if fresh and frame[0] != last_sequence:
                    last_sequence, bgr, *_ = frame
                    if camera_profile is not None:
                        native = camera_profile["raw_color"]
                        if bgr.shape[:2] != (native["height"], native["width"]):
                            raise ValueError("Camera profile does not describe this native RGB resolution")
                    if grid is not None and grid != bgr.shape:
                        raise ValueError("RGB grid changed during capture; start a new capture session")
                    grid = bgr.shape
                    manifest["status"] = "paused" if paused else "running"
                    if frame[2] >= scene_started and (force or (not paused and now >= next_capture)):
                        thumbnail = capture_thumbnail(bgr)
                        difference = capture_difference(thumbnail, reference)
                        manifest["frames_considered"] += 1
                        if not force and difference is not None and difference < args.min_change:
                            manifest["similar_frames_skipped"] += 1
                        else:
                            saved = save_capture_frame(directory, manifest, frame, scene_id)
                            if saved["status"] == "saved":
                                reference = thumbnail
                                print(f"Saved {manifest['images_saved']}: {saved['image']} | scene={scene_id}", flush=True)
                        next_capture, force = now+args.interval, False
                    if not args.headless:
                        shown = bgr.copy()
                        cv2.putText(shown, f"{'PAUSED' if paused else 'AUTO'} | saved {manifest['images_saved']} | similar skips {manifest['similar_frames_skipped']}",
                                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 230, 255), 2)
                        cv2.putText(shown, "P pause | C save | N next scene | Q stop", (8, 44),
                                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 230, 255), 1)
                        cv2.imshow(title, shown)
                    if args.max_images and manifest["images_saved"] >= args.max_images:
                        stop_reason = "image_limit"
                        break
                if not fresh and not args.headless:
                    waiting = np.zeros(grid if grid is not None else (480, 640, 3), np.uint8)
                    cv2.putText(waiting, "WAITING / STALE RGB - not saving", (8, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 230, 255), 1)
                    cv2.imshow(title, waiting)
                if now-last_report >= 5:
                    write_yaml(manifest_path, manifest)
                    print(f"saved={manifest['images_saved']} similar_skips={manifest['similar_frames_skipped']} RGB={'fresh' if fresh else 'waiting'}", flush=True)
                    last_report = now
                if args.headless:
                    time.sleep(.02)
                    continue
                key = cv2.waitKey(20) & 0xff
                if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key in (ord("p"), ord("P")):
                    paused = not paused
                if key in (ord("c"), ord("C")):
                    force = True
                if key in (ord("n"), ord("N")):
                    scene_id += 1
                    scene_started = time.monotonic()
                    manifest["current_scene_id"] = scene_id
                    write_yaml(manifest_path, manifest)
            manifest.update(status="stopped", stop_reason=stop_reason)
    except KeyboardInterrupt:
        manifest.update(status="stopped", stop_reason="keyboard_interrupt")
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if stream is not None:
            stream.close()
        if not args.headless:
            cv2.destroyAllWindows()
        manifest["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_yaml(manifest_path, manifest)
        print(f"Capture {manifest['status']}: {manifest['images_saved']} PNGs | {directory}", flush=True)


def label15_preview_receipt(path):
    """A named research candidate is usable for preview without publishing a best link."""
    from .learning import read_yaml, sha256, training_contract

    path = Path(path).resolve(strict=True)
    record = read_yaml(path.parent.parent / "training.yaml")
    contract = training_contract("label")
    if (record.get("status") != "completed" or record.get("target") != "label"
            or record.get("classes") != contract["classes"]
            or record.get("class_schema") != contract["schema"]
            or record.get("best_sha256") != sha256(path)):
        raise ValueError(f"Expected a completed, unchanged Label15 best checkpoint: {path}")
    return record


def run(args):
    from datetime import datetime, timezone
    import numpy as np
    from .learning import (configure_runtime_paths, selected_checkpoint, completed_checkpoint,
                           load_yolo, class_names, sha256, write_yaml, read_yaml)
    from .recognition import (infer_frame, infer_label_roi, infer_label15_frame,
                              _model_record, inference_confidence)
    from .taxonomy import CLASS_SCHEMA, SHAPE_CLASSES
    from .handling import HANDLING_CLASSES
    from .label_stickers import LABEL_CLASSES

    configure_runtime_paths(args.project_root)
    import cv2

    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise RuntimeError("A desktop display is required for the live recognition window")
    if (any(size is not None and size < 1 for size in (args.imgsz, args.label_imgsz))
            or not np.isfinite(args.seconds) or args.seconds < 0):
        raise ValueError("Image sizes must be positive; seconds must be nonnegative")
    if any(conf is not None and not 0 <= conf <= 1 for conf in (args.conf, args.label_conf)):
        raise ValueError("Confidence must be within [0, 1]")
    if (args.capture_dir is None) != (args.capture_split is None):
        raise ValueError("Raw capture requires both --capture-dir and --capture-split")
    if args.capture_first and args.capture_dir is None:
        raise ValueError("--capture-first requires --capture-dir and --capture-split")
    without_shape = args.label_only or args.label15_only
    if without_shape and (args.shape_only or args.shape_model or args.roi or args.candidate_roi):
        raise ValueError("Label-only preview cannot be combined with shape-model/shape-only/roi/candidate-roi")
    if args.label15_only and (not args.label_model or args.capture_dir is not None):
        raise ValueError("--label15-only requires --label-model and does not collect Shape training images")
    if args.label_roi is not None and not args.label_only:
        raise ValueError("--label-roi requires --label-only")
    diagnostic = args.diagnostic_checkpoint
    if diagnostic and (not args.shape_model or not args.shape_only or args.label_only):
        raise ValueError("--diagnostic-checkpoint requires explicit --shape-model and --shape-only")
    models, records = [], []
    label_target = "handling" if args.label_only else "label"
    label_names = HANDLING_CLASSES if args.label_only else LABEL_CLASSES
    if args.label15_only:
        receipt = label15_preview_receipt(args.label_model.expanduser())
    elif args.label_model and not args.label_only and not args.shape_only:
        receipt_path = args.label_model.expanduser().resolve(strict=True).parent.parent / "training.yaml"
        receipt = read_yaml(receipt_path) if receipt_path.is_file() else {"target": "handling"}
        if receipt.get("target") == "handling":
            label_target, label_names = "handling", HANDLING_CLASSES
    for target, explicit, task, names in (
            ("shape", args.shape_model, "segment", SHAPE_CLASSES),
            (label_target, args.label_model, "detect", label_names)):
        if (target in ("handling", "label") and args.shape_only) or (target == "shape" and without_shape):
            models.append(None)
            records.append(None)
            continue
        if explicit:
            path = explicit.expanduser().resolve(strict=True)
            selection = dict(status="explicit_candidate", reason="Model supplied by operator; independent evaluation not implied")
        else:
            path, selection = selected_checkpoint(args.project_root, target=target)
        if path is None:
            if target == "shape" or without_shape:
                raise ValueError(f"No completed {target} model; specify a completed checkpoint for this task")
            models.append(None)
            records.append(None)
            continue
        digest = sha256(path)
        receipt_path = path.parent.parent / "training.yaml"
        receipt_digest = None
        if diagnostic:
            receipt_digest = sha256(receipt_path)
            receipt = read_yaml(receipt_path)
            if (receipt.get("status") != "interrupted" or receipt.get("target") != "shape"
                    or receipt.get("class_schema") != CLASS_SCHEMA or receipt.get("classes") != list(SHAPE_CLASSES)):
                raise ValueError("Diagnostic checkpoint must belong to an explicitly interrupted B/C/H shape run")
        else:
            completed_checkpoint(path, target=target)
        model = load_yolo(path)
        if sha256(path) != digest or model.task != task or class_names(model.names) != list(names):
            raise ValueError(f"Changed or incompatible {target} checkpoint: {path}")
        models.append(model)
        if diagnostic:
            epoch = model.ckpt.get("epoch")
            if type(epoch) is not int or epoch < 0 or sha256(receipt_path) != receipt_digest:
                raise ValueError("Diagnostic requires a stable interrupted receipt and an unfinalized training checkpoint")
            provenance = _model_record(path, model, digest)
            provenance.update(training_status="interrupted", training_receipt_sha256=receipt_digest,
                              deployment_selection=selection)
            records.append(provenance)
        else:
            records.append(dict(path=str(path), sha256=digest, training_completion_verified=True,
                                deployment_selection=selection))

    # Default operating points follow the evaluation used to select each model.
    # Explicit model/options still support candidate inspection before promotion.
    for index, confidence_name, size_name in ((0, "conf", "imgsz"), (1, "label_conf", "label_imgsz")):
        settings = records[index]["deployment_selection"].get("settings", {}) if records[index] else {}
        label15 = index == 1 and models[1] is not None and label_target == "label"
        confidence = getattr(args, confidence_name)
        if confidence is None and settings:
            minimum = inference_confidence(None, label15=label15)
            confidence = max(minimum, settings.get("decision_confidence", minimum))
        setattr(args, confidence_name, inference_confidence(confidence, confidence_name, label15=label15))
        if getattr(args, size_name) is None:
            setattr(args, size_name, settings.get("input_size", 640))
        if records[index]:
            records[index]["operating_point_matches_evaluation"] = bool(settings) and (
                getattr(args, confidence_name) == settings["decision_confidence"]
                and getattr(args, size_name) == settings["input_size"]
                and (index == 1 or args.roi is None))

    import torch
    device = ("0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    output = args.out or (args.project_root / "output/runs/perception" /
                          datetime.now().strftime("d435-%Y%m%d-%H%M%S-%f"))
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    summary = dict(schema="robot1-camera-preview-v1", status="starting",
                   started_at_utc=datetime.now(timezone.utc).isoformat(),
                   topic=args.topic, ros_domain_id=os.environ.get("ROS_DOMAIN_ID", "0"),
                   shape_model=records[0], label_model=records[1], device=device,
                   recognition_mode=("label15_full_rgb" if args.label15_only else
                                     "label_roi_diagnostic" if args.label_only else
                                     "shape_only" if args.shape_only else "shape_and_handling"),
                   label_model_status=("disabled" if args.shape_only else
                                       "ready" if models[1] else "model_not_ready"),
                   conf=args.conf, label_conf=args.label_conf, imgsz=args.imgsz,
                   letterbox="square", nms_iou=0.45,
                   shape_mask_overlay=bool(args.shape_only),
                   shape_roi_source_xyxy=args.roi, candidate_roi_source_xyxy=args.candidate_roi,
                   label_imgsz=args.label_imgsz, frames_processed=0, rgb_status="waiting",
                   diagnostic_only=diagnostic or args.label15_only,
                   scope="Live RGB preview; pixel coordinates only; no depth or robot commands")
    if args.label15_only:
        records[1].update(training_scope=receipt["training_scope"],
                          production_approved=receipt.get("production_approved", False),
                          classes=list(LABEL_CLASSES), class_schema=receipt["class_schema"])
        summary.update(ownership_status="not_evaluated", latest_label_detections=[],
                       fresh_frames=0, frames_with_labels=0)
    if args.label_only:
        summary.update(label_roi_source_xyxy=args.label_roi,
                       ownership_status="not_evaluated_manual_roi")
    capture_directory, capture_manifest = None, None
    scene_id = 0
    if args.capture_dir is not None:
        capture_directory = args.capture_dir.expanduser().resolve() / output.name
        capture_directory.mkdir(parents=True, exist_ok=False)
        (capture_directory / "images").mkdir()
        capture_manifest = dict(schema="robot1-real-rgb-capture-v1", session_id=output.name,
                                preview_session_id=output.name, preview_directory=str(output),
                                started_at_utc=summary["started_at_utc"], topic=args.topic,
                                split=args.capture_split, split_policy="one split for the complete capture session",
                                class_schema=CLASS_SCHEMA, classes=list(SHAPE_CLASSES),
                                annotation_status="unlabelled", current_scene_id=scene_id,
                                images_saved=0, duplicate_captures=0, records=[])
        write_yaml(capture_directory / "capture_manifest.yaml", capture_manifest)
        summary["capture"] = dict(directory=str(capture_directory), split=args.capture_split,
                                  scene_id=scene_id, images_saved=0, duplicate_captures=0)
    write_yaml(output / "session.yaml", summary)
    print(f"Preview: {output}\nShape: {records[0]['path'] if records[0] else 'disabled'}\n"
          f"Labels: {summary['label_model_status']} | Device: {device}\n"
          "Q / Escape / close: exit preview only. S: save current annotated frame.", flush=True)
    if capture_directory is not None:
        print(f"Raw capture: {capture_directory} | split={args.capture_split}\n"
              "C: save unlabelled original RGB. N: next scene after rearranging objects.", flush=True)
    for name, record in zip(("Shape", "Labels"), records):
        if record is not None:
            print(f"{name} selection: {record['deployment_selection']['status']}", flush=True)

    def capture(processed_frame):
        try:
            saved = save_capture_frame(capture_directory, capture_manifest, processed_frame, scene_id)
        finally:
            summary["capture"].update(scene_id=scene_id, images_saved=capture_manifest["images_saved"],
                                      duplicate_captures=capture_manifest["duplicate_captures"])
        print(f"Raw {saved['status']}: {capture_directory / saved['image']} "
              f"| scene={saved['scene_id']} | duplicates={capture_manifest['duplicate_captures']}", flush=True)
        write_yaml(output / "session.yaml", summary)

    stream = RosRgbStream(args.topic, output / "ros_log")
    title = "NERO | Label15 | Full RGB preview" if args.label15_only else "NERO | D435 | B/C/H recognition"
    if diagnostic:
        title += " | INTERRUPTED CHECKPOINT DIAGNOSTIC"
    started = last_report = rate_start = time.monotonic()
    last_sequence, rate_count, fps = 0, 0, 0.0
    first_saved = first_captured = False
    processed_frame = None
    label_roi = args.label_roi
    capture_after_sequence = 0
    shown = np.zeros((480, 850, 3), np.uint8)
    cv2.putText(shown, "Waiting for RGB: " + args.topic, (15, 50),
                cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
    try:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.imshow(title, shown)
        while True:
            now = time.monotonic()
            frame, error = stream.latest()
            if error:
                raise RuntimeError(error)
            summary["rgb_status"] = ("waiting" if frame is None else
                                      "stale" if now - frame[2] > 2 else "ready")
            summary["rgb_age_ms"] = (now - frame[2]) * 1000 if frame else None
            if summary["rgb_status"] != "ready":
                summary["latest_objects"] = []
                summary["latest_fallback_candidates"] = []
                summary["latest_label_diagnostics"] = []
                summary["latest_label_detections"] = []
            if frame is not None and frame[0] != last_sequence and now - frame[2] <= 2:
                last_sequence, bgr, arrival, sec, nsec, frame_id = frame
                if args.label15_only:
                    result = infer_label15_frame(bgr, models[1], device=device,
                                                 confidence=args.label_conf, imgsz=args.label_imgsz)
                elif args.label_only:
                    if label_roi is None:
                        print("Select one whole object, then Enter/Space; C cancels. R selects again.", flush=True)
                        x, y, w, h = cv2.selectROI(title, bgr, showCrosshair=True)
                        if not w or not h:
                            break
                        label_roi = [x, y, x+w, y+h]
                        summary["label_roi_source_xyxy"] = label_roi
                        # Mouse selection may take seconds; infer a subsequent fresh frame.
                        continue
                    result = infer_label_roi(bgr, models[1], label_roi, device=device,
                                             confidence=args.label_conf, imgsz=args.label_imgsz)
                else:
                    result = infer_frame(bgr, *models, device=device, conf=args.conf,
                                         label_conf=args.label_conf, imgsz=args.imgsz,
                                         label_imgsz=args.label_imgsz, roi=args.roi,
                                         candidate_roi=args.candidate_roi, shape_only=args.shape_only)
                if not args.label_only:
                    summary["recognition_mode"] = result["recognition_mode"]
                if result["recognition_mode"] == "independent_full_RGB_shape_and_label15":
                    summary["label_association_conf"] = result["label_association_conf"]
                shown = cv2.copyMakeBorder(result["annotated_bgr"], 54, 0, 0, 0,
                                           cv2.BORDER_CONSTANT, value=(25, 25, 25))
                rate_count += 1
                finished = time.monotonic()
                if finished - rate_start >= 1:
                    fps = rate_count / (finished - rate_start)
                    rate_count, rate_start = 0, finished
                delay_ms = (finished - arrival) * 1000
                fresh = delay_ms <= 2000
                summary["latest_label_detections"] = result.get("label_detections", []) if fresh else []
                processed_frame = frame if fresh else None
                mode_caption = (f"Shape conf >= {args.conf:.2f}" if args.shape_only
                                else f"Labels: {summary['label_model_status']}")
                lines = [f"B/C/H | {device} | {fps:.1f} FPS | YOLO {len(result['objects'])} | HSV {len(result['fallback']['candidates'])} | Q: exit",
                         f"RGB receive-to-display {delay_ms:.0f} ms | {mode_caption}"]
                if diagnostic:
                    lines[1] = f"DIAGNOSTIC | interrupted | epoch {records[0]['checkpoint_epoch'] + 1} | RGB {delay_ms:.0f} ms"
                if args.label15_only:
                    count = len(summary["latest_label_detections"])
                    if fresh:
                        summary["fresh_frames"] += 1
                        summary["frames_with_labels"] += int(count > 0)
                    lines = [f"Label15 | Full RGB | {count} stickers | conf >= {args.label_conf:.2f} | {fps:.1f} FPS",
                             f"Research preview | RGB {delay_ms:.0f} ms | S: save | Q: exit"]
                if args.label_only:
                    label = result["label_diagnostics"][0]["handling_label"]
                    lines = [f"N/H/F manual ROI | {label} | {fps:.1f} FPS | R: select | Q: exit",
                             "Whole-object crop; ownership not evaluated"]
                for i, line in enumerate(lines):
                    cv2.putText(shown, line, (10, 21 + i * 24), cv2.FONT_HERSHEY_SIMPLEX,
                                .5, (240, 240, 240), 1, cv2.LINE_AA)
                summary.update(status="running", frames_processed=summary["frames_processed"] + 1,
                               image_width=bgr.shape[1], image_height=bgr.shape[0],
                               frame_id=frame_id, ros_stamp=dict(sec=sec, nanosec=nsec),
                               latest_objects=result["objects"] if fresh else [], display_fps=fps,
                               latest_label_diagnostics=result.get("label_diagnostics", []) if fresh else [],
                               latest_fallback_candidates=result["fallback"]["candidates"] if fresh else [],
                               rgb_status="ready" if fresh else "stale", rgb_age_ms=delay_ms,
                               receive_to_display_ms=delay_ms)
                if fresh and not first_saved:
                    if not cv2.imwrite(str(output / "first-frame.png"), shown):
                        raise OSError("Could not save first annotated frame")
                    first_saved = True
                    write_yaml(output / "session.yaml", summary)
                if fresh:
                    cv2.imshow(title, shown)
                    if args.capture_first and not first_captured:
                        capture(processed_frame)
                        first_captured = True
            if summary["rgb_status"] == "stale" or (frame is None and now - started > 2):
                stale = np.zeros_like(shown)
                cv2.putText(stale, "WAITING / STALE RGB: " + args.topic, (15, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 170, 255), 1)
                cv2.imshow(title, stale)
            if now - last_report > 5:
                print(f"frames={summary['frames_processed']} fps={fps:.1f} topic={args.topic}", flush=True)
                write_yaml(output / "session.yaml", summary)
                last_report = now
            key = cv2.waitKey(10) & 0xFF
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r") and args.label_only:
                label_roi = None
                processed_frame = None
            processed_fresh = (processed_frame is not None
                               and time.monotonic() - processed_frame[2] <= 2)
            if key == ord("s") and processed_fresh:
                snapshot = output / datetime.now().strftime("frame-%H%M%S-%f.png")
                if not cv2.imwrite(str(snapshot), shown):
                    raise OSError(f"Could not save {snapshot}")
                print(f"Saved: {snapshot}", flush=True)
            if key == ord("n") and capture_manifest is not None:
                scene_id += 1
                capture_after_sequence = last_sequence
                capture_manifest["current_scene_id"] = scene_id
                summary["capture"]["scene_id"] = scene_id
                write_yaml(capture_directory / "capture_manifest.yaml", capture_manifest)
                write_yaml(output / "session.yaml", summary)
                print(f"Raw capture scene: {scene_id}; waiting for the next processed frame", flush=True)
            if key == ord("c") and capture_manifest is not None:
                if processed_fresh and processed_frame[0] > capture_after_sequence:
                    capture(processed_frame)
                else:
                    print("Raw capture skipped: waiting for a fresh processed frame", flush=True)
            if args.seconds and time.monotonic() - started >= args.seconds:
                break
        summary["status"] = "stopped"
    except KeyboardInterrupt:
        summary["status"] = "stopped"
    except Exception as exc:
        summary.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        stream.close()
        cv2.destroyAllWindows()
        summary["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_yaml(output / "session.yaml", summary)


if __name__ == "__main__":
    if len(sys.argv) in (4, 5) and sys.argv[1] == "--ros-reader":
        _ros_reader(int(sys.argv[2]), *sys.argv[3:])
    elif len(sys.argv) == 4 and sys.argv[1] == "--select-camera":
        print(*_select_camera(sys.argv[2], sys.argv[3]))
    elif len(sys.argv) in (5, 8) and sys.argv[1] == "--probe-rgb":
        _probe_rgb(sys.argv[2], float(sys.argv[3]), sys.argv[4], *sys.argv[5:])
    else:
        raise SystemExit("Use learning.py preview or the run-shape-camera.sh launcher")
