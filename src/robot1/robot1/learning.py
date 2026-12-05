"""Train shape segmentation or handling-label detection; predict both on one RGB image."""

import numpy as np
# ==================== 사용자 학습 설정: 이 블록만 수정 ====================
# 설치된 Ultralytics 버전은 시작 요약에 표시한다. 물체 클래스는 B/C/H 3개다.
# 우선순위: TRAIN_PARAMS < 명시 --config YAML < 명령줄 key=value.
# 첫 학습은 initial_model로 3클래스 출력층을 재구성한다. 이후 완료 best 자동 선택.
# B1..H3은 크기별 STL 자산이며 학습 클래스가 아니다. N/H/F는 별도 detect task다.
TRAIN_PARAMS = {
    # 모델·데이터·결과 경로 (프로젝트 루트 기준; 자동 선택 경로는 유지 권장)
    "model": "output/runs/mujoco/best.pt", # 같은 task의 정상 완료 best 자동 선택
    "initial_model": "output/runs/mujoco/train_16e640/weights/best.pt",  # 최초 초기화용
    "data": "output/datasets/current/segment/data.yaml", # 자동 누적 데이터; --data로 고정 snapshot 선택
    "project": "output/runs/mujoco", # task별 학습 결과의 상위 경로
    "name": "train",                # 기존 결과가 있으면 train2, train3, ...

    # 학습 길이·입력·장치
    "epochs": 500,                   # 시간 모드가 아닐 때의 최대 epoch
    "time": None,                 # None=epochs 상한. 시간(h)을 지정하면 epochs보다 우선
    "patience": 30,               # 검증 fitness가 30 epoch 개선되지 않으면 종료; 0=비활성
    "batch": -1,                    # 양의 정수; -1=자동, 0~1 실수=GPU 메모리 비율
    "imgsz": 640,                   # 학습은 정수 정사각 입력; ONNX 배포 경로는 640
    "device": 'cuda',                 # 자동 / 0 / "cpu" / "mps"; 현재 진입점은 단일 장치
    "workers": 0,                   # 데이터 로더 작업자 수
    "cache": 'ram',                 # False / "ram" / "disk"
    "fraction": 1.0,                # 사용할 데이터 비율/장수; 지원되는 split별 목록도 가능
    "seed": 20261202,             # 같은 설정 비교를 위한 고정 시드
    "deterministic": True,           # 재현 가능한 연산 우선; 일부 연산은 느려질 수 있음
    "verbose": True,                 # 학습 진행과 상세 설정 출력

    # 초기화·정밀도·성능
    "pretrained": True,             # False=구조만 사용, 문자열=별도 로컬 .pt 초기 가중치
    "cls_remap": True,              # 이전/새 클래스 이름이 같을 때 출력 가중치 대응
    "freeze": None,                 # 고정할 앞쪽 층 수 또는 층 번호/이름 목록
    "amp": False,                   # False/"fp32", True/"fp16", "bf16"
    "compile": False,               # True 또는 torch.compile 모드 문자열
    "channels_last": None,          # None=라이브러리 자동 선택
    "multi_scale": 0.0,             # imgsz 대비 다중 크기 학습 범위
    "profile": False,               # 외부 logger용 속도 측정. 현재 logger 비활성으로 효과 없음
    "quantize": None,               # None / 8("int8")=QAT; FP16 학습은 amp로 지정
    "distill_model": None,          # 지식 증류용 로컬 teacher 가중치 경로
    "dis": 6.0,                     # 증류 loss 가중치, teacher 지정 시 적용

    # Optimizer·학습률
    # optimizer="auto"는 Ultralytics가 lr0/momentum을 다시 선택한다.
    # lr0/momentum을 직접 적용하려면 SGD/Adam/AdamW/MuSGD 등을 명시한다.
    "optimizer": "auto",            # SGD/MuSGD/Adam/Adamax/AdamW/NAdam/RAdam/RMSProp/auto
    "lr0": 0.01,                    # 시작 학습률
    "lrf": 0.01,                    # 최종 학습률 비율: lr0*lrf
    "momentum": 0.937,               # SGD 운동량 또는 Adam 계열의 beta1
    "weight_decay": 0.0005,          # 가중치 크기 규제 강도
    "cos_lr": False,                 # cosine 학습률 감소 사용
    "warmup_epochs": 3.0,            # 초기 학습률/운동량을 서서히 올리는 epoch
    "warmup_momentum": 0.8,          # warmup 시작 운동량
    "warmup_bias_lr": 0.1,           # warmup 시작 bias 학습률
    "nbs": 64,                      # gradient accumulation 기준 배치 크기

    # Segmentation·loss: cls는 B/C/H 분류, 스티커 판독 loss가 아님
    "overlap_mask": True,            # 겹친 instance 정답 mask의 배치 표현
    "mask_ratio": 1,                # 학습 정답 mask 축소율: 640/1=640; 추론 출력 해상도와 별개
    "box": 7.5,                      # bbox 회귀 loss 가중치
    "cls": 0.5,                      # 선택한 task의 클래스 loss 가중치
    "cls_pw": 0.0,                  # 클래스 불균형 가중치 지수; 0=미사용
    "dfl": 1.5,                      # bbox 분포 회귀 loss 가중치

    # 색상·기하·복합 증강 (기존 baseline의 비활성 기하 증강 유지)
    "hsv_h": 0.015,                  # 색상 변동 범위; 스티커 색에도 적용
    "hsv_s": 0.7,                    # 채도 변동 범위
    "hsv_v": 0.4,                    # 밝기 변동 범위
    "degrees": 0.0,                  # 영상 평면 회전 증강 최대 각도(deg)
    "translate": 0.0,                # 영상 폭/높이 대비 평행이동 범위
    "scale": 0.0,                   # 범위 실수 또는 (최소, 최대) tuple
    "shear": 0.0,                    # shear 증강 최대 각도(deg)
    "perspective": 0.0,              # 원근 변환 증강 강도
    "flipud": 0.0,                   # 상하 반전 확률
    "fliplr": 0.0,                   # 좌우 반전 확률
    "bgr": 0.0,                      # RGB/BGR 채널 순서 뒤집기 확률
    "mosaic": 0.0,                   # 여러 영상을 합치는 증강 확률
    "close_mosaic": 10,             # 마지막 N epoch에서 mosaic 중단
    "mixup": 0.0,                    # 영상/정답 혼합 증강 확률
    "cutmix": 0.0,                   # 다른 영상의 영역을 붙이는 증강 확률
    "copy_paste": 0.0,               # instance 복사·붙여넣기 증강 확률
    "copy_paste_mode": "flip",      # flip / mixup
    "augmentations": None,         # Albumentations 설치 필요; None=기본, []=해제, YAML 변환 목록
    "rect": False,                   # 종횡비를 묶어 사각 배치 사용

    # 학습 중/마지막 검증과 시각화·체크포인트
    "conf": None,                   # 검증 기본 0.001; AP와 현장 추론 threshold는 별도
    "iou": None,                    # 검증 NMS 기본 0.7
    "max_det": 300,                  # 검증 영상당 최대 검출 수
    "nms": None,                    # 모델이 지원하는 경우 검증의 NMS/e2e 선택
    "tile": False,                  # 검증 tiling; True 또는 tile 크기
    "agnostic_nms": False,           # 서로 다른 클래스끼리도 NMS 적용
    "augment": False,               # 마지막 독립 검증의 TTA; 학습 증강과 별도
    "plots": True,                   # 학습 곡선·검증 그림 저장
    "visualize": True,             # 검증 TP/FP/FN 그림
    "show_labels": True,             # 그림에 클래스 이름 표시
    "show_conf": True,               # 그림에 confidence 표시
    "save_txt": False,              # 검증 예측 TXT
    "save_conf": False,             # 검증 TXT에 confidence 포함
    "save_period": -1,              # N epoch마다 checkpoint; -1=추가 저장 안 함

    # 프로젝트 계약값도 여기에 표시한다. 바꾸면 조용히 덮어쓰지 않고 거절한다.
    # 3클래스 유지, 독립 test 누출 방지, 완료 best 보존, JSON 금지에 필요하다.
    "task": "segment",               # 물체는 segmentation, handling은 detect로 override
    "mode": "train",                 # 학습 모드
    "single_cls": False,             # 모든 형상을 한 클래스로 합치지 않음
    "classes": None,                # B/C/H 전체 사용
    "split": "val",                # 학습 중 검증은 val; test는 별도 evaluate에서만 사용
    "resume": False,                # 완료 best에서 새 run 시작
    "exist_ok": False,              # 이전 run 덮어쓰기 금지
    "save": True,                    # 학습 checkpoint 저장
    "val": True,                     # 학습 중 검증·조기 종료 지표 계산
    "save_json": False,              # 프로젝트 JSON 저장 금지
}
# --target handling: 공통 하이퍼파라미터는 위 TRAIN_PARAMS를 사용한다.
# 아래는 라벨 task에 필요한 차이만 덮어쓴다. UNKNOWN은 학습 클래스가 아니다.
# 첫 라벨 학습은 설치된 YOLO11n detect 구조에 기존 로컬 모델의 호환 가중치만
# 옮겨 시작한다. 초기화된 모델은 N/H/F 학습 완료 모델이 아니다.
HANDLING_TRAIN_PARAMS = {
    "task": "detect",                # 물체는 segmentation, handling은 detect로 override
    "model": "output/runs/handling/best.pt", # 같은 task의 정상 완료 best 자동 선택
    "initial_model": "output/runs/mujoco/train_16e640/weights/best.pt",
    "initial_architecture": "yolo11n.yaml", # 설치된 YOLO11n detection 구조; 다운로드 없음
    "data": "output/datasets/handling_current/data.yaml", # 자동 누적 데이터; --data로 고정 snapshot 선택
    "project": "output/runs/handling", # task별 학습 결과의 상위 경로
}
# 다른 작업 전용(pose/kobj/rle, angle, depth loss, dropout/auto_augment/erasing),
# 영상 스트리밍·tracking·export 전용 인자는 segment 학습 하이퍼파라미터가 아니다.
# ================================================================
import argparse
import ast
from contextlib import contextmanager
from copy import deepcopy
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import os
from pathlib import Path
import sys
import uuid

if not __package__:
    # File execution (including debugpy/F5 and spawn) still uses this package.
    # Bind its explicit source location without modifying sys.path or needing ROS.
    import importlib.util
    _package_dir = Path(__file__).resolve().parent
    _package_init = _package_dir / "__init__.py"
    _package = sys.modules.get("robot1")
    if _package is not None:
        if (not getattr(_package, "__file__", None)
                or Path(_package.__file__).resolve() != _package_init):
            raise RuntimeError("A different robot1 package is already loaded; start a fresh Python process")
    else:
        _spec = importlib.util.spec_from_file_location(
            "robot1", _package_init, submodule_search_locations=[str(_package_dir)])
        _package = importlib.util.module_from_spec(_spec)
        sys.modules["robot1"] = _package
        _spec.loader.exec_module(_package)
    __package__ = "robot1"

from .taxonomy import CLASS_SCHEMA, SHAPE_CLASSES, ASSET_IDS


CLASSES = list(SHAPE_CLASSES)
_yaml_storage_enabled = False


def training_contract(target):
    if target == "shape":
        return dict(classes=CLASSES, schema=CLASS_SCHEMA, task="segment", runs="output/runs/mujoco",
                    current="current", data_suffix="segment/data.yaml")
    if target == "handling":
        from .handling import HANDLING_CLASSES, HANDLING_SCHEMA
        return dict(classes=list(HANDLING_CLASSES), schema=HANDLING_SCHEMA, task="detect",
                    runs="output/runs/handling", current="handling_current", data_suffix="data.yaml")
    raise ValueError(f"Unknown training target: {target}")


def read_yaml(path):
    import yaml
    return yaml.safe_load(Path(path).read_text())


def yaml_value(value):
    if isinstance(value, dict):
        return {str(k): yaml_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [yaml_value(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_yaml(path, value):
    import yaml
    path = Path(path)
    if path.suffix not in (".yaml", ".yml"):
        raise ValueError(f"YAML output requires a .yaml or .yml suffix: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x") as stream:
            yaml.safe_dump(yaml_value(value), stream, allow_unicode=True, sort_keys=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def enable_yaml_storage():
    """Forbid JSON file writes, including optional dependency settings/caches."""
    global _yaml_storage_enabled
    if _yaml_storage_enabled:
        return

    def reject_json_write(event, arguments):
        if event != "open" or not isinstance(arguments[0], (str, bytes, os.PathLike)):
            return
        path, mode, flags = arguments
        if Path(os.fsdecode(path)).suffix.lower() in (".json", ".jsonl", ".ndjson"):
            if (mode and any(c in mode for c in "wax+")) or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
                raise PermissionError(f"JSON writes are disabled; use YAML: {os.fsdecode(path)}")

    sys.addaudithook(reject_json_write)
    _yaml_storage_enabled = True


def load_yolo(weights):
    """Load local weights with YAML persistence at Ultralytics' dictionary seam."""
    enable_yaml_storage()
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import YOLO
    from ultralytics.utils import JSONDict, SETTINGS, USER_CONFIG_DIR

    # Initial dependency import may attempt settings.json; the audit hook rejects
    # that write. Subsequent settings and cache writes use the existing seam.
    if not getattr(JSONDict, "_robot1_yaml", False):
        original_load = JSONDict._load

        def load_yaml_dictionary(self):
            path = self.file_path.with_suffix(".yaml")
            if path.is_file():
                value = read_yaml(path)
                if not isinstance(value, dict):
                    raise ValueError(f"Expected a YAML mapping: {path}")
                dict.update(self, value)
            else:
                original_load(self)  # Legacy JSON is read-only.

        JSONDict._load = load_yaml_dictionary
        JSONDict._save = lambda self: write_yaml(self.file_path.with_suffix(".yaml"), dict(self))
        JSONDict._robot1_yaml = True
        settings_yaml = SETTINGS.file_path.with_suffix(".yaml")
        if settings_yaml.is_file():
            previous = read_yaml(settings_yaml)
            if isinstance(previous, dict):
                dict.update(SETTINGS, {k: v for k, v in previous.items()
                                      if k in SETTINGS.defaults and isinstance(v, type(SETTINGS.defaults[k]))})
    dict.update(SETTINGS, {key: False for key in (
        "sync", "clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb")})
    SETTINGS._save()
    fallback = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    cached_font = USER_CONFIG_DIR / "Arial.ttf"
    if fallback.is_file() and not cached_font.exists():
        try:
            cached_font.symlink_to(fallback)
        except FileExistsError:
            pass
    return YOLO(str(weights))


@contextmanager
def exclusive_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process owns {path}; retry after it finishes") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def atomic_symlink(link, target):
    link, target = Path(link), Path(target).resolve(strict=True)
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.exists() and not link.is_symlink():
        raise FileExistsError(f"Preserving existing non-symlink: {link}")
    temporary = link.with_name(f".{link.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.symlink_to(os.path.relpath(target, link.parent), target_is_directory=target.is_dir())
        os.replace(temporary, link)
    finally:
        temporary.unlink(missing_ok=True)


def export_report(directory):
    for suffix in (".yaml", ".json"):
        path = directory / ("export" + suffix)
        if path.is_file():
            report = read_yaml(path)
            if not isinstance(report, dict):
                raise ValueError(f"Expected an export mapping: {path}")
            snapshot_name = report.get("source_snapshot_file")
            if snapshot_name:
                snapshot = directory / snapshot_name
                if sha256(snapshot) != report["source_snapshot_sha256"]:
                    raise ValueError(f"Changed export source snapshot: {snapshot}")
            return path, report
    raise ValueError(f"No completed export report: {directory}")


def validate_training_data(data, *, splits=("train", "val"), target="shape", required_splits=None):
    """Check the selected task's classes, coordinates and actual labelled inputs."""
    contract = training_contract(target)
    names = contract["classes"]
    data = Path(data).resolve(strict=True)
    definition = read_yaml(data)
    if class_names(definition["names"]) != names:
        raise ValueError(f"{target} data.yaml must use {names} in that order")
    base = Path(definition.get("path", data.parent))
    base = (data.parent / base).resolve() if not base.is_absolute() else base.resolve()
    if base != data.parent:
        raise ValueError(f"data.yaml must refer to its immutable export directory: {data}")
    counts = {}
    required_splits = splits if required_splits is None else required_splits
    for split in splits:
        images = base / definition[split]
        labels = base / "labels" / split
        if not images.is_dir() or not labels.is_dir():
            raise ValueError(f"Missing {split} images/labels in {base}")
        files = sorted(path for path in images.iterdir() if path.suffix.lower() in (".png", ".jpg", ".jpeg"))
        instances = 0
        per_class = dict.fromkeys(names, 0)
        for image in files:
            label = labels / (image.stem + ".txt")
            for line in label.read_text().splitlines():
                values = np.asarray([float(value) for value in line.split()])
                correct_length = (len(values) == 5 if target == "handling"
                                  else len(values) >= 7 and len(values) % 2 == 1)
                if (not correct_length or not np.isfinite(values).all()
                        or values[0] != int(values[0]) or not 0 <= values[0] < len(names)
                        or np.any(values[1:] < 0) or np.any(values[1:] > 1)):
                    raise ValueError(f"Invalid {target} label: {label}")
                if target == "handling" and (np.any(values[3:] <= 0)
                        or np.any(values[1:3] - values[3:]/2 < -1e-7)
                        or np.any(values[1:3] + values[3:]/2 > 1+1e-7)):
                    raise ValueError(f"Detection box is empty or outside crop: {label}")
                instances += 1
                per_class[names[int(values[0])]] += 1
        if split in required_splits and (not files or not instances):
            raise ValueError(f"{split} needs images and at least one labelled instance: {base}")
        counts[split] = dict(images=len(files), instances=instances, instances_by_class=per_class)
    return counts


def prepare_training(project_root, collection_root=None, *, target="shape"):
    """Collection completion prepares both tasks; neither task starts training."""
    from .training_data import prepare_accumulated
    if collection_root is None:
        return prepare_accumulated(project_root, target=target)
    result = _prepare_training(project_root, collection_root, target=target)
    if result.get("data"):
        data = Path(result["data"])
        result = prepare_accumulated(project_root, data.parent if target == "handling" else data.parent.parent,
                                     target=target)
    if target == "shape" and collection_root is not None:
        try:
            result["handling"] = prepare_training(project_root, collection_root, target="handling")
        except ValueError as exc:
            result["handling"] = dict(promoted=False, status="NOT_READY", reason=str(exc))
    return result


def _prepare_training(project_root, collection_root, *, target="shape"):
    """Export one collection; only the accumulated publisher may change current."""
    from .dataset import metadata_path, read_manifest, scan, writer_lock
    from .export import export, export_handling
    enable_yaml_storage()
    contract = training_contract(target)
    project_root = Path(project_root).resolve(strict=True)
    datasets = project_root / "output/datasets"
    with exclusive_lock(datasets / ".prepare.lock"):
        collection_root = Path(collection_root)
        if not collection_root.is_absolute():
            collection_root = project_root / collection_root
        collection_root = collection_root.resolve(strict=True)
        with writer_lock(collection_root):
            manifest = read_manifest(collection_root)
            shards = tuple(scan(collection_root, manifest))
            if not shards:
                return dict(promoted=False, reason="No committed samples; previous dataset retained")
            manifest_path = metadata_path(collection_root, "manifest")
            policy = contract["schema"]
            if target == "handling":
                from .handling import HANDLING_EXPORT_VERSION
                policy += ":" + str(HANDLING_EXPORT_VERSION)
            digest = hashlib.sha256(policy.encode() + b"\n" + manifest_path.read_bytes())
            receipt_hashes = []
            for _, _, archive in shards:
                receipt = metadata_path(archive.parent, "receipt")
                digest.update(receipt.read_bytes())
                receipt_hashes.append(sha256(receipt))
            prefix = "handling-" if target == "handling" else ""
            destination = datasets / "prepared" / f"{prefix}{collection_root.name}-{digest.hexdigest()[:20]}"
            if not destination.exists():
                (export_handling if target == "handling" else export)(collection_root, destination)
            _, report = export_report(destination)
            snapshot = read_yaml(destination / report["source_snapshot_file"])
            if (report["source_sample_range"] != [0, shards[-1][1]]
                    or snapshot["source_root"] != str(collection_root)
                    or snapshot["manifest_file_sha256"] != sha256(manifest_path)
                    or [record["receipt_file_sha256"] for record in snapshot["shards"]] != receipt_hashes):
                raise ValueError(f"Prepared export differs from selected source: {destination}")
        # A small new collection can contribute even when it has no val images;
        # train/val sufficiency is checked on the union, never on this batch alone.
        return dict(promoted=False, prepared=str(destination),
                    data=str((destination / contract["data_suffix"]).resolve()))


def completed_checkpoint(weights, *, target="shape"):
    """Require finished-run evidence in addition to a compatible model file."""
    contract = training_contract(target)
    weights = weights.resolve(strict=True)
    run = weights.parent.parent
    receipt = run / "training.yaml"
    if receipt.is_file():
        record = read_yaml(receipt)
        if (record.get("status") != "completed" or record.get("best_sha256") != sha256(weights)
                or record.get("class_schema") != contract["schema"]):
            raise ValueError(f"No successful completion receipt: {run}")
        completed = datetime.fromisoformat(record["completed_at_utc"]).timestamp()
    else:
        args = read_yaml(run / "args.yaml")
        with (run / "results.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        if (args.get("task") != contract["task"] or args.get("mode") != "train" or not rows
                or max(float(row["epoch"]) for row in rows) < int(args["epochs"])
                or not all(np.isfinite(float(v)) for row in rows for v in row.values() if v)):
            raise ValueError(f"Legacy run has no complete finite epoch results: {run}")
        completed = None
    model = load_yolo(weights)
    if model.task != contract["task"] or class_names(model.names) != contract["classes"]:
        raise ValueError(f"Expected a completed {target} checkpoint with {contract['classes']}: {weights}")
    if model.ckpt.get("epoch") != -1 or model.ckpt.get("optimizer") is not None:
        raise ValueError(f"Checkpoint has not completed finalization: {weights}")
    if completed is None:
        completed = datetime.fromisoformat(model.ckpt["date"]).timestamp()
        if max(model.ckpt["train_results"]["epoch"]) < int(args["epochs"]):
            raise ValueError(f"Checkpoint lacks the completed epoch results: {weights}")
    return completed


def latest_checkpoint(project_root, *, target="shape", promote=True):
    runs = project_root / training_contract(target)["runs"]
    valid, rejected = [], []
    candidates = set(runs.glob("*/weights/best.pt"))
    if (runs / "best.pt").is_symlink():
        candidates.add(runs / "best.pt")
    for weights in candidates:
        try:
            valid.append((completed_checkpoint(weights, target=target), str(weights.resolve()), weights.resolve()))
        except Exception as exc:
            rejected.append(str(exc))
    if not valid:
        return None  # First three-shape training uses an explicitly separate initializer.
    weights = max(valid)[2]
    if promote:
        atomic_symlink(runs / "best.pt", weights)
    return weights


def configure_runtime_paths(project_root):
    """Keep library settings/cache in the selected workspace, including file inference."""
    project_root = Path(project_root).resolve(strict=True)
    for key, folder in (("YOLO_CONFIG_DIR", "learning_settings"), ("MPLCONFIGDIR", "learning_mpl")):
        if not os.environ.get(key):
            os.environ[key] = str(project_root / "output/runs/mujoco" / folder)
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
    enable_yaml_storage()


def configured_train(args):
    project_root = args.project_root.resolve(strict=True)
    target = getattr(args, "target", "shape")
    contract = training_contract(target)
    configure_runtime_paths(project_root)
    # This lock covers preparation, selection and the entire actual training.
    with exclusive_lock(project_root / contract["runs"] / ".training.lock"):
        if args.prepare is not None or args.prepare_only:
            prepared = prepare_training(project_root, args.prepare, target=target)
            if args.prepare_only:
                import yaml
                print(yaml.safe_dump(prepared, sort_keys=False), end="")
                return
            if not prepared["promoted"]:
                raise ValueError(prepared["reason"])
        options = deepcopy(TRAIN_PARAMS)
        if target == "handling":
            options.update(deepcopy(HANDLING_TRAIN_PARAMS))
        data_explicit = False
        if args.config is not None:
            config = args.config if args.config.is_absolute() else project_root / args.config
            custom = read_yaml(config)
            if not isinstance(custom, dict):
                raise ValueError("--config must contain a YAML mapping of training overrides")
            options.update(custom)
            data_explicit = "data" in custom
        for override in args.overrides:
            key, separator, value = override.partition("=")
            if not separator or not key or key == "cfg":
                raise ValueError(f"Expected key=value override (cfg is fixed): {override}")
            import yaml
            options[key] = yaml.safe_load(value)
            data_explicit |= key == "data"
        if getattr(args, "data", None) is not None:
            if any(override.partition("=")[0] == "data" for override in args.overrides):
                raise ValueError("Specify data once: use --data PATH or data=PATH")
            options["data"] = str(args.data)
            data_explicit = True
        initial_model = options.pop("initial_model", None)
        initial_architecture = options.pop("initial_architecture", None)
        if target == "handling":
            for key in ("overlap_mask", "mask_ratio"):
                options.pop(key, None)  # Detection has box targets, not mask targets.
        required = dict(task=contract["task"], mode="train", resume=False, exist_ok=False,
                        single_cls=False, classes=None, split="val", save=True, save_json=False, val=True)
        for key, value in required.items():
            if options.get(key, value) != value:
                raise ValueError(f"{target} warm-start training requires {key}={value}")
        options.update(required)
        if type(options.get("workers")) is not int or options["workers"] < 0:
            raise ValueError("workers must be 0 or a positive integer; -1 is not automatic worker selection")
        device = options.get("device")
        if (isinstance(device, (list, tuple)) and len(device) > 1
                or isinstance(device, str) and "," in device):
            raise ValueError("Multi-device DDP is not supported by this entry point: worker JSON guards and completion callbacks must be integrated first")
        if (int(os.environ.get("WORLD_SIZE", "1")) > 1 or int(os.environ.get("LOCAL_RANK", "-1")) >= 0
                or int(os.environ.get("RANK", "-1")) >= 0):
            raise ValueError("Start this guarded training entry point directly on one device, not through torchrun/DDP")
        if "save_dir" in options:
            raise ValueError("save_dir is an internal option; use project and name to preserve run isolation")
        if "cfg" in options:
            raise ValueError("Use this command's --config option; nested Ultralytics cfg files are not supported")
        for key in ("pretrained", "distill_model"):
            if isinstance(options.get(key), (str, Path)):
                local = Path(options[key])
                local = local if local.is_absolute() else project_root / local
                if local.suffix != ".pt" or not local.is_file():
                    raise ValueError(f"{key} must be an existing local .pt file: {local}")
                options[key] = str(local.resolve())
        if options.get("augmentations"):
            import importlib.util
            if importlib.util.find_spec("albumentations") is None:
                raise ValueError("Requested augmentations require Albumentations in LEARN_PY; it will not be installed automatically")
        default_data = f"output/datasets/{contract['current']}/{contract['data_suffix']}"
        selection = None
        if options["data"] == default_data and not data_explicit and not args.dry_run:
            selection = prepare_training(project_root, target=target)
            if not selection["promoted"]:
                raise ValueError(selection.get("reason", "Accumulated training data is not ready"))
        automatic_model = options["model"] == contract["runs"] + "/best.pt"
        for key in ("data", "model", "project"):
            path = Path(options[key])
            options[key] = str((project_root / path).resolve() if not path.is_absolute() else path.resolve())
        counts = validate_training_data(Path(options["data"]), splits=("train", "val", "test"),
                                        required_splits=("train", "val"), target=target)
        from .training_data import scene_coverage
        coverage = scene_coverage(options["data"], target=target)
        initialization_only = False
        if automatic_model:
            completed = latest_checkpoint(project_root, target=target, promote=not args.dry_run)
            if completed is None:
                if not initial_model:
                    raise ValueError(f"No completed {target} checkpoint; configure a local initial_model")
                bootstrap = Path(initial_model)
                options["model"] = str((project_root / bootstrap).resolve() if not bootstrap.is_absolute() else bootstrap.resolve())
                initialization_only = True
            else:
                options["model"] = str(completed)
        if not Path(options["model"]).is_file() or Path(options["model"]).suffix != ".pt":
            raise ValueError("model/initial_model must be an existing local .pt checkpoint")
        initialization = "completed_checkpoint"
        if not initialization_only:
            completed_checkpoint(Path(options["model"]), target=target)
        donor = load_yolo(options["model"])
        if initialization_only and target == "handling":
            if donor.task not in ("segment", "detect"):
                raise ValueError("handling initial_model must provide local detect/segment initialization weights")
            if initial_architecture != "yolo11n.yaml":
                raise ValueError("handling initialization currently requires initial_architecture=yolo11n.yaml")
            import ultralytics
            model_dir = Path(ultralytics.__file__).parent / "cfg/models/11"
            if not (model_dir / "yolo11.yaml").is_file():
                raise ValueError("Installed Ultralytics is missing the local YOLO11 detection architecture")
            # The library resolves n to the installed base YAML and sets scale=n.
            model = load_yolo(model_dir / initial_architecture).load(donor.model)
            if model.task != "detect" or model.model.yaml.get("scale") != "n":
                raise ValueError("Expected the local YOLO11n detection architecture")
            initialization = ("architecture_only" if options.get("pretrained") is False
                              else "compatible_weight_transfer_into_new_detect_model")
        else:
            model = donor
            expected_names = (contract["classes"], list(ASSET_IDS)) if initialization_only else (contract["classes"],)
            if model.task != contract["task"] or class_names(model.names) not in expected_names:
                raise ValueError(f"model must predict {contract['classes']}; other weights are initializer-only")
            if initialization_only:
                initialization = ("legacy_shape_initializer" if class_names(model.names) == list(ASSET_IDS)
                                  else "explicit_shape_initializer")
        from ultralytics.cfg import get_cfg
        effective = get_cfg(overrides=options)  # Canonicalize e.g. quantize='int8'.
        options = {key: getattr(effective, key) for key in options}
        if options.get("quantize") not in (None, 8):
            raise ValueError("Training quantize supports None or 8/QAT; set amp for floating-point training precision")
        if options.get("quantize") == 8:
            import importlib.util
            if options.get("compile"):
                raise ValueError("QAT and torch.compile cannot be enabled together")
            if any(importlib.util.find_spec(module) is None for module in ("modelopt", "huggingface_hub")):
                raise ValueError("QAT requires locally installed nvidia-modelopt and huggingface_hub; automatic installation is disabled")
        if (options["epochs"] < 1 or options["patience"] < 0
                or options.get("time") is not None and
                (not np.isfinite(options["time"]) or options["time"] <= 0)):
            raise ValueError("Use epochs>=1, patience>=0, and time=null or a positive finite hour limit")
        stop_policy = (dict(mode="hours", hours=options["time"], epochs_is_limit=False,
                            configured_epochs=options["epochs"],
                            behavior="Ultralytics re-estimates epochs from elapsed time; patience also applies")
                       if options.get("time") else dict(mode="epochs", maximum=options["epochs"],
                                                        behavior="epoch limit or early stopping, whichever occurs first"))
        stop_policy["early_stopping"] = dict(enabled=bool(options["patience"]),
                                             patience_epochs=options["patience"],
                                             metric="validation fitness reported by the installed Ultralytics trainer")
        notices = []
        if counts["train"]["images"] < 1000:
            notices.append("Small training set: inspect unique scenes and validation performance before increasing epochs")
        if options.get("time"):
            notices.append("time overrides epochs; the epoch count can exceed the configured value")
        if options.get("patience") == 0:
            notices.append("Early stopping is disabled")
        missing_label_sources = []
        if target == "handling":
            registry = project_root / "output/datasets/collections.yaml"
            if registry.is_file():
                missing_label_sources = [source for source, tasks in read_yaml(registry)["collections"].items()
                                         if "shape" in tasks and "handling" not in tasks]
            if missing_label_sources:
                notices.append("Some shape collections have no verified handling export; listed in missing_label_sources")
        summary = dict(status="dry_run" if args.dry_run else "ready", target=target, data=options["data"],
                       model=options["model"], class_schema=contract["schema"], classes=contract["classes"],
                       architecture_task=model.task, architecture=str(model.model.yaml.get("yaml_file", "")),
                       data_selection=("explicit_data" if data_explicit else "existing_current_read_only"
                                       if args.dry_run else "accumulated_collections"),
                       collection_sources=coverage.get("collection_sources", []),
                       scene_groups=coverage.get("total_groups"), scene_coverage=coverage,
                       missing_label_sources=missing_label_sources,
                       settings_source=str(Path(__file__).resolve()),
                       initialization_only=initialization_only, initialization=initialization,
                       resume=False, optimizer_state="fresh; selected weights initialize a new run",
                       initial_architecture=initial_architecture if initialization_only else None,
                       handling_label_training=target == "handling", stop_policy=stop_policy,
                       early_stopping_patience=options["patience"], notices=notices,
                       center_estimation="RGB-D shape fitting with verified support plane",
                       counts=counts,
                       counts_scope="complete selected export before any training fraction override",
                       totals=dict(images=sum(c["images"] for c in counts.values()),
                                   instances=sum(c["instances"] for c in counts.values()),
                                   instances_by_class={name: sum(c["instances_by_class"][name] for c in counts.values())
                                                       for name in contract["classes"]}),
                       ultralytics_version=__import__("ultralytics").__version__, options=options)
        import yaml
        print(yaml.safe_dump(summary, sort_keys=False), end="", flush=True)
        if args.dry_run:
            return
        record = dict(status="in_progress", started_at_utc=datetime.now(timezone.utc).isoformat(),
                      target=target, class_schema=contract["schema"], classes=contract["classes"],
                      initialization_only=initialization_only, initialization=initialization,
                      initial_architecture=initial_architecture if initialization_only else None,
                      data=options["data"], initial_weights=options["model"],
                      initial_weights_sha256=sha256(options["model"]), options=options)
        end_received = False

        def started(trainer):
            write_yaml(Path(trainer.save_dir) / "training.yaml", record)

        def ended(trainer):
            nonlocal end_received
            end_received = True

        model.add_callback("on_pretrain_routine_start", started)
        model.add_callback("on_train_end", ended)
        try:
            model.train(**options)
            best = Path(model.trainer.best).resolve(strict=True)
            if not end_received:
                raise RuntimeError("Training returned without its completion callback")
            trained = load_yolo(best)
            if trained.task != contract["task"] or class_names(trained.names) != contract["classes"]:
                raise ValueError(f"Finished checkpoint violates the {target} model contract")
            if trained.ckpt.get("epoch") != -1 or trained.ckpt.get("optimizer") is not None:
                raise ValueError("Finished checkpoint has not been finalized")
            record.update(status="completed", completed_at_utc=datetime.now(timezone.utc).isoformat(),
                          best=str(best), best_sha256=sha256(best))
            write_yaml(Path(model.trainer.save_dir) / "training.yaml", record)
            atomic_symlink(project_root / contract["runs"] / "best.pt", best)
            print(f"Checkpoint: {best}")
        except BaseException as exc:
            record.update(status="interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed",
                          error=f"{type(exc).__name__}: {exc}")
            if getattr(model, "trainer", None) is not None:
                write_yaml(Path(model.trainer.save_dir) / "training.yaml", record)
            raise


def class_names(names):
    if isinstance(names, dict):
        return [names[i] if i in names else names[str(i)] for i in range(len(names))]
    return list(names)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train(args):
    """Compatibility CLI: use the same top-level settings and completion path."""
    from .paths import resource_root
    project_root = args.project_root or resource_root()
    if args.project_root is None and not (project_root / "src/robot1/package.xml").is_file():
        raise ValueError("Installed train requires --project-root pointing to the workspace")
    overrides = [f"data={args.data.resolve()}", f"project={args.out.resolve().parent}", f"name={args.out.name}"]
    for key in ("model", "device", "imgsz", "epochs", "batch", "seed", "time", "patience"):
        value = getattr(args, key)
        if value is not None:
            overrides.append(f"{key}={value}")
    if args.threads is not None:
        if args.threads < 1:
            raise ValueError("--threads must be positive")
        enable_yaml_storage()
        import torch
        torch.set_num_threads(args.threads)
    configured_train(argparse.Namespace(project_root=project_root, config=None, prepare=None,
                                        prepare_only=False, dry_run=args.dry_run, target=args.target,
                                        overrides=overrides))


def export_and_compare(args):
    configure_runtime_paths(args.project_root.resolve(strict=True))
    enable_yaml_storage()
    import onnx
    import onnxruntime as ort
    import torch
    from PIL import Image
    net = load_yolo(args.weights)
    from ultralytics.data.augment import LetterBox

    torch.set_num_threads(args.threads)
    if net.task != "segment" or class_names(net.names) != CLASSES:
        raise ValueError("Expected the trained three-shape B/C/H segmentation checkpoint")
    path = Path(net.export(format="onnx", opset=12, simplify=False, imgsz=640, batch=1, dynamic=False,
                           device="cpu", half=False, nms=False))
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    shapes = [item.shape for item in session.get_outputs()]
    if inp.shape != [1, 3, 640, 640] or inp.type != "tensor(float)" or shapes != [[1, 39, 8400], [1, 32, 160, 160]]:
        raise ValueError(f"Unexpected FP32 segmentation graph: {inp.shape}, {shapes}")
    metadata = session.get_modelmeta().custom_metadata_map
    if class_names(ast.literal_eval(metadata["names"])) != CLASSES:
        raise ValueError("Wrong ONNX names metadata")
    # Identical RGB letterbox tensor for both engines. Compare pre-NMS boxes,
    # all three scores, 32 mask coefficients and the complete prototype map.
    rgb = np.asarray(Image.open(args.image).convert("RGB"))
    padded = LetterBox(new_shape=(640, 640), auto=False)(image=rgb)
    tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    with torch.inference_mode():
        model = load_yolo(args.weights).model.float().eval().fuse()
        head = model.model[-1]
        head.export, head.format, head.dynamic = True, "onnx", False
        expected = model(torch.from_numpy(tensor))
    actual = session.run(None, {inp.name: tensor})
    errors = []
    for reference, observed in zip(expected, actual):
        ref = reference.detach().cpu().numpy()
        if not np.isfinite(observed).all() or not np.isfinite(ref).all():
            raise ValueError("Nonfinite segmentation output")
        np.testing.assert_allclose(observed, ref, rtol=2e-4, atol=5e-4)
        errors.append(float(np.max(np.abs(ref - observed))))
    report = dict(model=str(path), weights_sha256=sha256(args.weights), onnx_sha256=sha256(path),
                  sample=str(args.image), sample_sha256=sha256(args.image), classes=CLASSES,
                  input_shape=inp.shape, output_shapes=shapes, opset=12, provider=session.get_providers(),
                  max_abs_error=errors, atol=5e-4, rtol=2e-4, onnxruntime=ort.__version__)
    report_path = path.with_suffix(".parity.yaml")
    write_yaml(report_path, report)
    print(report_path.read_text())


def evaluate_handling_decisions(model, args):
    """Measure the fixed-threshold label decision on GT object crops only."""
    from collections import Counter
    from time import perf_counter
    import cv2
    from .handling import HANDLING_CLASSES
    from .recognition import LABEL_CANDIDATE_CONF, _detections, resolve_handling

    names = list(HANDLING_CLASSES)
    matrix = {truth: dict.fromkeys([*names, "UNKNOWN"], 0) for truth in [*names, "NO_LABEL"]}
    reasons, wall_ms = Counter(), []
    data = args.data.resolve()
    definition = read_yaml(data)
    for image in sorted((data.parent / definition["test"]).iterdir()):
        if image.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        label = data.parent / "labels/test" / (image.stem + ".txt")
        rows = [line.split() for line in label.read_text().splitlines() if line.strip()]
        if len(rows) > 1:
            raise ValueError(f"Fixed label-decision evaluation requires 0 or 1 GT label per object crop: {label}")
        truth = names[int(float(rows[0][0]))] if rows else "NO_LABEL"
        bgr = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Could not decode handling crop: {image}")
        started = perf_counter()
        results = model.predict(source=bgr, device=args.device,
                                conf=min(LABEL_CANDIDATE_CONF, args.label_conf),
                                iou=args.iou, imgsz=args.imgsz, save=False, save_txt=False,
                                save_conf=False, save_crop=False, save_json=False,
                                verbose=False, stream=False)
        if len(results) != 1 or tuple(results[0].orig_shape) != bgr.shape[:2]:
            raise ValueError("Expected one prediction on the unchanged crop pixel grid")
        detections = _detections(results[0], HANDLING_CLASSES)
        decision = resolve_handling([dict(label=d["class_name"], confidence=d["confidence"])
                                     for d in detections], args.label_conf)
        wall_ms.append((perf_counter() - started) * 1000)
        matrix[truth][decision["handling_label"]] += 1
        if decision["handling_label"] == "UNKNOWN":
            reasons[decision["label_status"]] += 1
    positives = sum(sum(matrix[name].values()) for name in names)
    unknown = sum(matrix[name]["UNKNOWN"] for name in names)
    correct = sum(matrix[name][name] for name in names)
    misclassified = positives - unknown - correct
    negatives = sum(matrix["NO_LABEL"].values())
    negative_fp = negatives - matrix["NO_LABEL"]["UNKNOWN"]

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    return dict(scope="exported GT object-crop class decisions; excludes shape misses, source-mask ownership and box localization",
                confidence_threshold=args.label_conf, candidate_confidence_floor=min(LABEL_CANDIDATE_CONF, args.label_conf),
                decision_policy="same resolve_handling as file inference; multiple accepted candidates become UNKNOWN",
                decision_matrix=matrix, unknown_reasons=dict(reasons),
                counts=dict(positive_crops=positives, correct=correct, misclassified=misclassified,
                            unknown=unknown, negative_crops=negatives, negative_false_accepts=negative_fp),
                rates=dict(unread_among_positive=ratio(unknown, positives),
                           misclassified_among_positive=ratio(misclassified, positives),
                           misclassified_among_accepted_positive=ratio(misclassified, positives - unknown),
                           correct_among_positive=ratio(correct, positives),
                           false_accept_among_negative=ratio(negative_fp, negatives)),
                crop_decision_latency_ms=dict(samples=len(wall_ms), mean=float(np.mean(wall_ms)),
                                              p50=float(np.percentile(wall_ms, 50)),
                                              p95=float(np.percentile(wall_ms, 95))),
                latency_scope="predict plus class decision per crop; includes first predictor setup, excludes disk read, model loading and full RGB pipeline")


def evaluate(args):
    configure_runtime_paths(args.project_root.resolve(strict=True))
    if args.out.suffix not in (".yaml", ".yml"):
        raise ValueError("Evaluation --out must end in .yaml or .yml")
    contract = training_contract(args.target)
    # Reject incompatible labels before loading a model or producing metrics.
    counts = validate_training_data(args.data, splits=("test",), target=args.target)
    from .training_data import scene_coverage
    coverage = scene_coverage(args.data, target=args.target, splits=("test",))
    enable_yaml_storage()
    import torch

    if (args.threads < 1 or args.imgsz < 1 or not 0 < args.conf < 1
            or not 0 < args.iou <= 1 or not 0 <= args.label_conf <= 1):
        raise ValueError("Evaluation needs positive threads/imgsz, 0<conf<1, 0<iou<=1 and 0<=label-conf<=1")
    torch.set_num_threads(args.threads)
    weights_sha = sha256(args.weights)
    model = load_yolo(args.weights)
    if class_names(model.names) != contract["classes"] or model.task != contract["task"]:
        raise ValueError(f"Expected {args.target} {contract['task']} checkpoint with {contract['classes']}")
    finalized = model.ckpt.get("epoch") == -1 and model.ckpt.get("optimizer") is None
    try:
        completed_checkpoint(args.weights, target=args.target)
        completion = dict(confirmed=True, reason="Completed checkpoint contract verified")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        completion = dict(confirmed=False, reason=str(exc))
    result = model.val(data=str(args.data.resolve()), split="test", imgsz=args.imgsz, rect=False,
                       batch=1, device=args.device, conf=args.conf, iou=args.iou, plots=False, workers=0,
                       save_json=False,
                       project=str(args.out.resolve().parent), name=args.out.stem, exist_ok=True)
    decisions = evaluate_handling_decisions(model, args) if args.target == "handling" else None
    if sha256(args.weights) != weights_sha:
        raise ValueError(f"Checkpoint changed during evaluation: {args.weights}")
    report = dict(target=args.target, class_schema=contract["schema"], classes=contract["classes"],
                  data=str(args.data.resolve()), input_counts=counts, scene_coverage=coverage,
                  ultralytics_version=__import__("ultralytics").__version__,
                  split="test", input_size=args.imgsz, device=args.device, threads=args.threads,
                  ap_confidence_floor=args.conf, nms_iou=args.iou,
                  weights=str(args.weights.resolve()), weights_sha256=weights_sha,
                  checkpoint_finalized=finalized, completion=completion,
                  diagnostic_only=not completion["confirmed"],
                  metric_scope=("N/H/F on exported ground-truth object crops; excludes upstream shape misses and crop/ownership rejection"
                                if args.target == "handling" else "B/C/H boxes and masks on the selected test split"),
                  precision_recall_basis="Ultralytics maximum mean-F1 confidence curve point; not a fixed deployment threshold",
                  speed_ms_per_image=result.speed,
                  latency_scope="Ultralytics validation stage means; excludes loading, warmup, image reading and the two-stage RGB pipeline",
                  instances=int(sum(result.nt_per_class)),
                  handling_decisions=decisions,
                  metrics=result.results_dict, per_class=result.summary())
    write_yaml(args.out, report)
    print(args.out)


def parse_args(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0].startswith("-") or "=" in arguments[0]:
        arguments.insert(0, "configured-train")
    if arguments[0] in ("configured-train", "predict", "evaluate", "export") and not any(
            arg == "--project-root" or arg.startswith("--project-root=") for arg in arguments):
        workspace = Path(__file__).resolve().parents[3]
        if (workspace / "src/robot1/package.xml").is_file():
            arguments[1:1] = ["--project-root", str(workspace)]
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    configured = sub.add_parser("configured-train", help="Select prepared data and completed weights; train only when requested")
    configured.add_argument("--project-root", type=Path, required=True)
    configured.add_argument("--target", choices=("shape", "handling"), default="shape",
                            help="shape=B/C/H segmentation; handling=N/H/F crop detection")
    configured.add_argument("--config", type=Path, help="Optional YAML overrides; defaults are TRAIN_PARAMS at the top of learning.py")
    configured.add_argument("--data", type=Path,
                            help="Use this immutable data.yaml explicitly; preserves current and bypasses accumulated selection")
    configured.add_argument("--prepare", type=Path, help="Prepare this committed collection before selection")
    configured.add_argument("--prepare-only", action="store_true", help="Prepare/select data without loading a model or training")
    configured.add_argument("--dry-run", action="store_true", help="Resolve and validate inputs; do not train")
    configured.add_argument("overrides", nargs="*", help="key=value arguments override TRAIN_PARAMS and optional YAML")
    configured.set_defaults(run=configured_train)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True, help="Exported segment/data.yaml")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--model", help="Optional completed local B/C/H checkpoint; normally selected automatically")
    t.add_argument("--project-root", type=Path)
    t.add_argument("--target", choices=("shape", "handling"), default="shape")
    t.add_argument("--dry-run", action="store_true")
    t.add_argument("--device")
    t.add_argument("--imgsz", type=int, help="Overrides TRAIN_PARAMS; deployment export is 640")
    t.add_argument("--epochs", type=int)
    t.add_argument("--batch", type=int)
    t.add_argument("--seed", type=int)
    t.add_argument("--time", type=float, help="Optional hours mode; overrides the epoch limit")
    t.add_argument("--patience", type=int)
    t.set_defaults(run=train)
    e = sub.add_parser("export")
    e.add_argument("--project-root", type=Path, required=True)
    e.add_argument("--weights", type=Path, required=True)
    e.add_argument("--image", type=Path, required=True, help="Held-out validation RGB")
    e.set_defaults(run=export_and_compare)
    v = sub.add_parser("evaluate", help="Evaluate shape masks or handling crop boxes on the selected test split")
    v.add_argument("--project-root", type=Path, required=True)
    v.add_argument("--weights", type=Path, required=True)
    v.add_argument("--data", type=Path, required=True)
    v.add_argument("--out", type=Path, required=True)
    v.add_argument("--target", choices=("shape", "handling"), default="shape")
    v.add_argument("--imgsz", type=int, default=640)
    v.add_argument("--device", default="cpu")
    v.add_argument("--conf", type=float, default=.001, help="AP candidate floor; reported P/R uses the F1 curve optimum")
    v.add_argument("--iou", type=float, default=.7, help="NMS IoU threshold")
    v.add_argument("--label-conf", type=float, default=.5,
                   help="handling only: fixed decision threshold for UNKNOWN/misclassification rates")
    v.set_defaults(run=evaluate)
    from .recognition import run as recognize
    p = sub.add_parser("predict", help="Object segmentation -> original RGB crops -> N/H/F bbox status")
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--shape-model", type=Path, required=True, help="Local B/C/H segmentation .pt")
    p.add_argument("--label-model", type=Path, help="Local N/H/F detection .pt; absent -> UNKNOWN/model_not_ready")
    p.add_argument("--out", type=Path, required=True,
                   help="New output directory; capture replay returns only saved-observation predictions.yaml")
    p.add_argument("--device", default="cpu")
    p.add_argument("--conf", type=float, default=.25)
    p.add_argument("--label-conf", type=float, default=.5)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--label-imgsz", type=int, default=640)
    p.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                   help="Optional original RGB crop; bbox/masks are restored to the full image")
    p.add_argument("--object-id", help="Explicit process object ID for one selected detection")
    p.add_argument("--object-detection-index", type=int,
                   help="Detection index explicitly associated with --object-id in this frame")
    p.add_argument("--face", choices=("original_top", "original_bottom"))
    p.add_argument("--capture-context", type=Path, help="Observed capture identity/time/calibration YAML")
    p.add_argument("--observation-ledger", type=Path, help="Fixed YAML path for same-object face observations")
    p.set_defaults(run=recognize)
    for p in (t, e, v):
        p.add_argument("--threads", type=int, default=None if p is t else 4)
    return parser.parse_args(arguments)

def main():
    args = parse_args()
    args.run(args)

if __name__ == "__main__":
    main()
