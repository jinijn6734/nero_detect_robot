"""Make a ROS 2 Humble RGB-D rosbag or configure local C++ yolo_ros inference."""
import argparse
import ast
from hashlib import sha256
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from .taxonomy import CLASS_SCHEMA, SHAPE_CLASSES

PREFIX = "/pbl/source_camera"
RGB = PREFIX + "/color/image_rect"
DEPTH = PREFIX + "/aligned_depth_to_color/image_raw"
INFO = PREFIX + "/color/camera_info"


def prediction_shape(class_id, class_name):
    """Decode an explicit three-shape prediction; numeric IDs alone are ambiguous."""
    if (type(class_id) is not int or not 0 <= class_id < len(SHAPE_CLASSES)
            or class_name != SHAPE_CLASSES[class_id]):
        raise ValueError("Prediction requires explicit 0:B, 1:C, 2:H names; legacy 13-asset predictions must be regenerated")
    return class_name


def onnx_shape_contract(model):
    """Inspect the actual local graph before accepting it as a shape decoder."""
    try:
        import onnx
    except ImportError as exc:
        raise RuntimeError("Run replay config with the existing learning Python that provides onnx") from exc

    model_bytes = Path(model).read_bytes()
    graph = onnx.load_model_from_string(model_bytes)
    metadata = {item.key: item.value for item in graph.metadata_props}
    try:
        names = ast.literal_eval(metadata["names"])
        # The installed C++ decoder reads the exporter's integer-keyed dict.
        if (not isinstance(names, dict) or any(type(key) is not int for key in names)
                or set(names) != set(range(len(SHAPE_CLASSES)))
                or [names[i] for i in range(len(SHAPE_CLASSES))] != list(SHAPE_CLASSES)
                or metadata["task"] != "segment"):
            raise ValueError("wrong names or task")
    except (KeyError, TypeError, ValueError, SyntaxError) as exc:
        raise ValueError("Expected a B/C/H three-class segmentation ONNX; legacy 13-asset checkpoints require retraining") from exc
    inputs = graph.graph.input
    if len(inputs) != 1:
        raise ValueError("Expected one static NCHW RGB ONNX input")
    dimensions = [dim.dim_value for dim in inputs[0].type.tensor_type.shape.dim]
    if (len(dimensions) != 4 or dimensions[:2] != [1, 3]
            or any(size <= 0 or size % 32 for size in dimensions[2:])):
        raise ValueError("ROS decoder requires static [1,3,H,W] input with H/W multiples of 32")
    return dict(class_schema=CLASS_SCHEMA, class_names=list(SHAPE_CLASSES),
                input_height=dimensions[2], input_width=dimensions[3],
                model_sha256=sha256(model_bytes).hexdigest())


def read_inference_config(path):
    document = yaml.safe_load(Path(path).read_text())
    try:
        config = document["/yolo/yolo_node"]["ros__parameters"]["detection"]
        model = Path(config["model"]["path"])
        if (config["model"]["type"] != "segment" or not model.is_absolute()
                or model.suffix != ".onnx" or not model.is_file()):
            raise ValueError("Expected an absolute local segmentation ONNX path")
    except (TypeError, KeyError) as exc:
        raise ValueError("Missing /yolo/yolo_node detection model configuration") from exc
    actual = onnx_shape_contract(model)
    contract = document.get("/pbl_replay_check", {}).get("ros__parameters", {})
    if (contract.get("class_schema") != CLASS_SCHEMA
            or contract.get("class_names") != list(SHAPE_CLASSES)
            or contract.get("model_sha256") != actual["model_sha256"]):
        raise ValueError("Missing or stale B/C/H ONNX contract; regenerate the config with robot1.replay config")
    if config.get("input") != {"width": actual["input_width"], "height": actual["input_height"]}:
        raise ValueError("YOLO input grid differs from the actual ONNX; regenerate the config")
    if config["model"].get("repo") or config["model"].get("filename"):
        raise ValueError("Remote model repo/filename must not override the local verified ONNX")
    from .recognition import inference_confidence
    inference_confidence(config.get("inference", {}).get("threshold", 0), "replay threshold")
    return config


def yolo_config(args):
    model = args.model.resolve(strict=True)
    if model.suffix != ".onnx" or not .7 <= args.threshold <= 1:
        raise ValueError("Specify a local .onnx and threshold within [0.7,1]")
    if args.out.suffix.lower() not in (".yaml", ".yml"):
        raise ValueError("YOLO replay configuration must use .yaml or .yml")
    contract = onnx_shape_contract(model)
    params = {
        "plugins": ["detection", "debug"], "cameras": ["cam0"],
        "cam0": {"rgb": {"topic": RGB, "reliability": 2},
                 "depth": {"topic": DEPTH, "info_topic": INFO, "reliability": 2}},
        "detection": {"plugin": "yolo_ros/DetectionPlugin", "cameras": ["cam0"],
                      "model": {"type": "segment", "path": str(model), "repo": "", "filename": ""},
                      "inference": {"threshold": args.threshold, "iou": 0.45},
                      "provider": "cpu", "device": "cpu", "cpu": {"n_threads": 4},
                      "input": {"width": contract["input_width"], "height": contract["input_height"]}},
        "debug": {"plugin": "yolo_ros/DebugPlugin", "cameras": ["cam0"]},
    }
    for key, default in (("rgb_topic", RGB), ("depth_topic", DEPTH), ("info_topic", INFO)):
        topic = getattr(args, key, default)
        if not topic.startswith("/") or any(c.isspace() for c in topic):
            raise ValueError(f"{key} must be an absolute ROS topic")
        if key == "rgb_topic":
            params["cam0"]["rgb"]["topic"] = topic
        else:
            params["cam0"]["depth"]["topic" if key == "depth_topic" else "info_topic"] = topic
    if getattr(args, "enable_3d", False):
        target = args.target_frame
        if not target or target.startswith("/") or any(c.isspace() for c in target):
            raise ValueError("--enable-3d requires a nonempty target frame without a leading slash")
        params["plugins"].insert(1, "detection3d")
        params["detection3d"] = dict(plugin="yolo_ros/Detect3DPlugin", cameras=["cam0"],
                                     target_frame=target,
                                     orientation=dict(enable=True, min_seg_points=20))
        contract["upstream_3d_scope"] = "observed surface bbox/PCA only; not geometric center or grasp"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(yaml.safe_dump({"/yolo/yolo_node": {"ros__parameters": params},
                                      "/pbl_replay_check": {"ros__parameters": contract}}, sort_keys=False))


def to_messages(rgb, depth_m, meta, timestamp_ns):
    from builtin_interfaces.msg import Time
    from geometry_msgs.msg import TransformStamped
    from sensor_msgs.msg import CameraInfo, Image
    from scipy.spatial.transform import Rotation
    from std_msgs.msg import Header
    from tf2_msgs.msg import TFMessage

    seconds, nanos = divmod(timestamp_ns, 10**9)
    stamp = Time(sec=seconds, nanosec=nanos)
    header = Header(stamp=stamp, frame_id=meta["optical_frame"])
    h, w = rgb.shape[:2]
    if rgb.dtype != np.uint8 or rgb.shape != (h, w, 3) or depth_m.shape != (h, w) or depth_m.dtype != np.float32:
        raise ValueError("Invalid RGB-D sample")
    color = Image(header=header, height=h, width=w, encoding="rgb8", is_bigendian=0, step=3 * w,
                  data=rgb.tobytes())
    depth = Image(header=header, height=h, width=w, encoding="32FC1", is_bigendian=0, step=4 * w,
                  data=np.asarray(depth_m, dtype="<f4").tobytes())
    k = np.array(meta["K_rect"], dtype=float).reshape(3, 3)
    info = CameraInfo(header=header, height=h, width=w, distortion_model="plumb_bob",
                      d=[0.] * 5, k=k.ravel(), r=np.eye(3).ravel(),
                      p=np.column_stack([k, np.zeros(3)]).ravel())
    tf = TransformStamped(header=Header(stamp=stamp, frame_id=meta["work_frame"]),
                          child_frame_id=meta["optical_frame"])
    matrix = np.array(meta["T_work_from_camera"])
    tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = map(float, matrix[:3, 3])
    q = tf.transform.rotation
    q.x, q.y, q.z, q.w = map(float, Rotation.from_matrix(matrix[:3, :3]).as_quat())
    return [("/tf", TFMessage(transforms=[tf])), (INFO, info), (DEPTH, depth), (RGB, color)]


def make_bag(args):
    import rosbag2_py
    from rclpy.serialization import serialize_message
    from .dataset import iter_samples, read_manifest, manifest_id, atomic_yaml, yaml_bytes

    if args.out.exists():
        raise FileExistsError(f"Choose a new bag directory: {args.out}")
    if args.limit < 1 or not 0 < args.fps <= 1000:
        raise ValueError("Expected positive limit and 0 < fps <= 1000")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as scratch:
        dest = Path(scratch) / args.out.name
        writer = rosbag2_py.SequentialWriter()
        writer.open(rosbag2_py.StorageOptions(uri=str(dest), storage_id="sqlite3"),
                    rosbag2_py.ConverterOptions("cdr", "cdr"))
        for topic, kind in [(RGB, "sensor_msgs/msg/Image"), (DEPTH, "sensor_msgs/msg/Image"),
                            (INFO, "sensor_msgs/msg/CameraInfo"), ("/tf", "tf2_msgs/msg/TFMessage")]:
            writer.create_topic(rosbag2_py.TopicMetadata(name=topic, type=kind, serialization_format="cdr"))
        ids = []
        for idx, (rgb, depth, _, meta) in enumerate(islice(iter_samples(args.data, split=args.split), args.limit)):
            # Repository passes bag record and message header times together.
            ns = 10**9 + round(idx * 10**9 / args.fps)
            for topic, message in to_messages(rgb, depth, meta, ns):
                writer.write(topic, serialize_message(message), ns)
            ids.append(meta["sample_id"])
        # Humble finalizes metadata.yaml and db3 in SequentialWriter's destructor.
        del writer
        if not ids:
            raise ValueError(f"No samples in requested split {args.split}")
        report = {"schema": "robot1-replay-samples-v2", "class_schema": CLASS_SCHEMA,
                  "class_names": list(SHAPE_CLASSES),
                  "manifest_sha256": manifest_id(read_manifest(args.data)), "split": args.split,
                  "sample_ids": ids, "fps": args.fps, "messages": 4 * len(ids)}
        atomic_yaml(dest / "samples.yaml", report)
        dest.rename(args.out)
        print(yaml_bytes(report).decode(), end="")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    b = sub.add_parser("bag")
    b.add_argument("--data", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--limit", type=int, default=3)
    b.add_argument("--split", choices=["train", "val", "test"], default="val")
    b.add_argument("--fps", type=float, default=2.0)
    b.set_defaults(run=make_bag)
    c = sub.add_parser("config")
    c.add_argument("--model", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--threshold", type=float, default=0.7)
    c.add_argument("--rgb-topic", default=RGB)
    c.add_argument("--depth-topic", default=DEPTH)
    c.add_argument("--info-topic", default=INFO)
    c.add_argument("--enable-3d", action="store_true", help="Enable installed yolo_ros observed-surface bbox/PCA")
    c.add_argument("--target-frame", default="work_surface", help="Existing calibrated TF frame; no transform is inferred")
    c.set_defaults(run=yolo_config)
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
