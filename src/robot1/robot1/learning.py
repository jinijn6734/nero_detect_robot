"""Train shape segmentation or handling-label detection; predict both on one RGB image."""

# ==================== 사용자 학습 설정: 이 블록만 수정 ====================
# F5 / 이 파일 직접 실행 / train.sh의 기본 학습 대상. --target 인자가 우선한다.
TRAIN_TARGET = "handling"  # 현재 학습 대상: 물체 RGB crop의 N/H/F 라벨 검출
AUTO_UPDATE_BEST = True    # 정상 완료 뒤 해당 task의 best.pt 링크 갱신; 이전 run은 보존

# Shape와 Label15는 TRAIN_PARAMS + SHAPE_TRAIN_PARAMS의 공통 학습 조건을 사용한다.
# learning_label.py의 LABEL_TRAIN_PARAMS는 Label15 전용 설정, TRAIN_PARAMS는 독립 N/H/F 설정이다.
# 우선순위: 공통값 < 대상별 설정 < --config YAML < key=value.
# 첫 학습은 initial_model로 출력층을 재구성한다. 이후 최신 완료 후보로 새 학습을 시작한다.
# 자동 best 갱신은 최신 완료 모델 선택이다. 실물 성능 검증은 evaluate/select-model로 별도 기록한다.
# B1..H3은 크기별 STL 자산이며 학습 클래스가 아니다. N/H/F는 별도 detect task다.
# 수집 종료 후 data의 current 링크가 자동 갱신된다. 최신 자료 사용 시 --data는 생략한다.
TRAIN_PARAMS = {
    # 모델·데이터·결과 경로 (프로젝트 루트 기준; 자동 선택 경로는 유지 권장)
    "model": "output/runs/mujoco/best.pt", # 학습 시 최신 완료 후보 자동 선택; 배포 링크와 분리
    "initial_model": "output/runs/mujoco/train_16e640/weights/best.pt",  # 최초 초기화용
    "data": "output/datasets/current/segment/data.yaml", # 자동 누적 데이터; --data로 고정 snapshot 선택
    "project": "output/runs/mujoco", # task별 학습 결과의 상위 경로
    "name": "train",                # 기존 결과가 있으면 train2, train3, ...

    # 학습 길이·입력·장치
    "epochs": 500,                   # 시간 모드가 아닐 때의 최대 epoch
    "time": None,                 # None=epochs 상한. 시간(h)을 지정하면 epochs보다 우선
    "patience": 100,              # 검증 fitness가 100 epoch 개선되지 않으면 종료; 0=비활성
    "batch": -1,                    # 양의 정수; -1=자동, 0~1 실수=GPU 메모리 비율
    "imgsz": 640,                   # 학습은 정수 정사각 입력; ONNX 배포 경로는 640
    "device": 'cuda',                 # 자동 / 0 / "cpu" / "mps"; 현재 진입점은 단일 장치
    "workers": 0,                   # 데이터 로더 작업자 수
    "cache": 'ram',                 # False / "ram" / "disk"
    "fraction": 1.0,                # 사용할 데이터 비율/장수; 지원되는 split별 목록도 가능
    "seed": 20261205,             # 같은 설정 비교를 위한 고정 시드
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

    # Loss: cls는 shape에서 B/C/H, handling에서 N/H/F 분류 손실이다.
    # overlap_mask/mask_ratio는 shape만 사용하고 handling에서는 자동 제외한다.
    "overlap_mask": True,            # 겹친 instance 정답 mask의 배치 표현
    "mask_ratio": 1,                # 학습 정답 mask 축소율: 640/1=640; 추론 출력 해상도와 별개
    "box": 7.5,                      # bbox 회귀 loss 가중치
    "cls": 0.5,                      # 선택한 task의 클래스 loss 가중치
    "cls_pw": 0.0,                  # 클래스 불균형 가중치 지수; 0=미사용
    "dfl": 1.5,                      # 거리 손실 가중치. reg_max>1이면 DFL, YOLO26 reg_max=1이면 L1

    # 공통 증강. 현재 shape 설정은 아래 SHAPE_TRAIN_PARAMS가 우선한다.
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
# 현재 형상 sim-to-real 실험의 증강값. 초기 비교값이며 최적값으로 검증되지 않았다.
# 학습 중 RGB와 polygon을 함께 변환한다. 원본 파일은 늘리지 않으며 val/test에는 적용하지 않는다.
# 실물 원본만 수집한 상태에서는 정답 polygon을 먼저 작성해야 한다.
SHAPE_TRAIN_PARAMS = {
    "model_family": "yolo26n-seg", # 완료 후보도 실제26n-seg 구조를 확인해 선택
    "initial_model": "output/runs/mujoco/yolo26n-seg.pt", # 공식 COCO 사전학습 가중치, 최초 초기화용
    "initial_architecture": "yolo26n-seg.yaml",
    "dfl": 0.0,          # 기존 Shape 실험 유지. 거리 L1은 끄고 CIoU 박스 손실은 유지
    "hsv_h": 0.005,       # 작은 색상 변화: 흑백 물체와 공급판의 원래 색 관계 유지
    "hsv_s": 0.20,        # 채도 변화
    "hsv_v": 0.25,        # 밝기 변화
    # 추가 광학 증강: 원본 파일/정답 좌표는 보존하며 train에만 적용한다.
    # off=HSV만 / gamma·contrast·shadow·noise=단독 비교 / oneof=한 종류만 선택.
    # p는 추가 증강 확률이다. 나머지 영상에도 기존 HSV는 별도로 적용된다.
    "photometric": {
        "mode": "oneof",
        "p": 0.70,
        "gamma": [0.70, 1.40],           # I'=I^gamma, <1은 밝게 / >1은 어둡게
        "contrast": [0.80, 1.20],        # 채널별 평균을 기준으로 대비 배율
        "shadow_transmission": [0.55, 0.85], # 국소 암부 중심의 투과율
        "shadow_sigma": [0.20, 0.50],    # Gaussian 폭 / 영상의 짧은 변
        "noise_std": [1.0, 5.0],        # 8-bit RGB 근사 노이즈; 센서 실측값 아님
        "weights": {"gamma": 1.0, "contrast": 1.0, "shadow": 1.0, "noise": 0.0},
    },  # 초기 실험값이며 D435i 실물 성능으로 검증한 최적값은 아니다.
    "augmentations": [], # 선택 패키지 설치 여부에 따른 기본 CLAHE/Blur 혼입 방지
    "degrees": 10.0,      # 영상 평면 회전 ±10도; 새로운 3D 시점을 만드는 것은 아님
    "translate": 0.05,    # 가로·세로 위치 변화 ±5%
    "scale": 0.20,        # 배율 약0.8–1.2
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.0,        # 문자와 작업대 외관의 비현실적인 반전을 피함
    "fliplr": 0.0,
    "bgr": 0.0,
    "mosaic": 0.0,        # 초기 실험은 단일 실물 구도의 변환부터 비교
    "mixup": 0.0,
    "cutmix": 0.0,
    "copy_paste": 0.0,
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
from functools import cache
import hashlib
import logging
import os
from pathlib import Path
import shlex
import sys
from time import perf_counter
import uuid

import numpy as np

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
    if target == "label":
        from .label_stickers import LABEL_CLASSES, LABEL_SCHEMA
        return dict(classes=list(LABEL_CLASSES), schema=LABEL_SCHEMA, task="detect",
                    runs="output/runs/label", current="label_current", data_suffix="data.yaml")
    raise ValueError(f"Unknown training target: {target}")


def training_defaults(target):
    training_contract(target)
    if target == "handling":
        from .learning_label import TRAIN_PARAMS as label_params
        return deepcopy(label_params)
    options = deepcopy(TRAIN_PARAMS)
    options.update(deepcopy(SHAPE_TRAIN_PARAMS))
    if target == "label":
        from .learning_label import LABEL_TRAIN_PARAMS
        options.pop("overlap_mask", None)
        options.pop("mask_ratio", None)
        options.update(deepcopy(LABEL_TRAIN_PARAMS))
    return options


def read_yaml(path):
    import yaml
    return yaml.load(Path(path).read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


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


@cache
def ultralytics_runtime():
    """Initialize YAML-backed Ultralytics settings before loading a model or dataset."""
    if not os.environ.get("YOLO_CONFIG_DIR"):
        from .paths import resource_root
        configure_runtime_paths(resource_root())
    enable_yaml_storage()
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")

    # SettingsManager runs during import, before JSONDict can use YAML. The audit
    # hook blocks its reset writes. Keep unrelated failures and fallback paths visible.
    settings = Path(os.environ["YOLO_CONFIG_DIR"]).expanduser() / "Ultralytics/settings.json"

    def keep_message(record):
        message = record.getMessage()
        if record.levelno == logging.INFO and record.funcName == "__init__":
            return not (message.startswith("Creating new Ultralytics Settings v") and f"'{settings}'" in message)
        return not (record.levelno == logging.ERROR and record.funcName == "_save" and
                    message == f"Error writing to {settings}: JSON writes are disabled; use YAML: {settings}")

    logger = logging.getLogger("ultralytics")
    logger.addFilter(keep_message)
    try:
        import ultralytics
        from ultralytics.utils import JSONDict, SETTINGS, USER_CONFIG_DIR
    finally:
        logger.removeFilter(keep_message)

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

        settings_yaml = SETTINGS.file_path.with_suffix(".yaml")
        if settings_yaml.is_file():
            previous = read_yaml(settings_yaml)
            if not isinstance(previous, dict):
                raise ValueError(f"Expected a YAML mapping: {settings_yaml}")
            dict.update(SETTINGS, {k: v for k, v in previous.items()
                                   if k in SETTINGS.defaults and isinstance(v, type(SETTINGS.defaults[k]))})
        dict.update(SETTINGS, {key: False for key in (
            "sync", "clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb")})
        write_yaml(settings_yaml, dict(SETTINGS))
        JSONDict._load = load_yaml_dictionary
        JSONDict._save = lambda self: write_yaml(self.file_path.with_suffix(".yaml"), dict(self))
        JSONDict._robot1_yaml = True
    fallback = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    cached_font = USER_CONFIG_DIR / "Arial.ttf"
    if fallback.is_file() and not cached_font.exists():
        try:
            cached_font.symlink_to(fallback)
        except FileExistsError:
            pass
    return ultralytics


def load_yolo(weights):
    """Load local weights with the project's YAML settings."""
    return ultralytics_runtime().YOLO(str(weights))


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
                correct_length = (len(values) == 5 if contract["task"] == "detect"
                                  else len(values) >= 7 and len(values) % 2 == 1)
                if (not correct_length or not np.isfinite(values).all()
                        or values[0] != int(values[0]) or not 0 <= values[0] < len(names)
                        or np.any(values[1:] < 0) or np.any(values[1:] > 1)):
                    raise ValueError(f"Invalid {target} label: {label}")
                if contract["task"] == "detect" and (np.any(values[3:] <= 0)
                        or np.any(values[1:3] - values[3:]/2 < -1e-7)
                        or np.any(values[1:3] + values[3:]/2 > 1+1e-7)):
                    raise ValueError(f"Detection box is empty or outside crop: {label}")
                instances += 1
                per_class[names[int(values[0])]] += 1
        if split in required_splits and (not files or not instances):
            raise ValueError(f"{split} needs images and at least one labelled instance: {base}")
        counts[split] = dict(images=len(files), instances=instances, instances_by_class=per_class)
    return counts


def preview_photometric(args):
    configure_runtime_paths(args.project_root.resolve(strict=True))
    from .photometric import preview
    preview(args)


def prepare_real(args):
    """Publish reviewed real train frames without loading a model or starting training."""
    configure_runtime_paths(args.project_root.resolve(strict=True))
    from .training_data import import_reviewed_real
    import yaml
    print(yaml.safe_dump(import_reviewed_real(args.project_root, args.annotations), sort_keys=False), end="")


def prepare_training(project_root, collection_root=None, *, target="shape"):
    """Collection completion prepares both tasks; neither task starts training."""
    if target == "label":
        raise ValueError("Prepare label15 with learning_label.py dataset merge; legacy crop accumulation is separate")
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


def project_label_pretrain(weights, project_root):
    """Explicit research initializer; an interrupted donor stays interrupted."""
    from .label_data import verify_dataset

    weights = Path(weights).resolve(strict=True)
    run = weights.parent.parent
    receipt = run / "training.yaml"
    source = read_yaml(receipt)
    contract = training_contract("label")
    lineage = source.get("project_pretrain") or {}
    if (not run.is_relative_to(project_root / "output/runs/label")
            or source.get("status") not in ("completed", "interrupted")
            or source.get("target") != "label" or source.get("class_schema") != contract["schema"]
            or source.get("classes") != contract["classes"] or source.get("model_family") != "yolo26n"
            or source.get("training_scope") != "experimental_simval_realtrain"
            or source.get("coco_weights_loaded") is not False
            or source.get("initialization_mode") != "scratch" and lineage.get("coco_weights_loaded") is not False
            or source.get("options", {}).get("distill_model") is not None):
        raise ValueError("Experimental Label initialization requires a recorded COCO-free project Label15 pretrain")
    digest = sha256(weights)
    if source["status"] == "completed":
        completed_checkpoint(weights, target="label")
    model = load_yolo(weights)
    if (model.task != "detect" or class_names(model.names) != contract["classes"]
            or not matches_model_family(model, "yolo26n")):
        raise ValueError("Project pretrain must contain the 15-class YOLO26n detection head")
    if source["status"] == "interrupted" and (model.ckpt.get("epoch", -1) < 0 or model.ckpt.get("optimizer") is None):
        raise ValueError("Interrupted project pretrain lacks its original training-state evidence")
    recorded_data = Path(source["data"])
    if Path(model.ckpt.get("train_args", {}).get("data", "")) != recorded_data:
        raise ValueError("Project pretrain checkpoint and receipt name different input snapshots")
    relocated = None
    source_data = recorded_data
    if not recorded_data.is_file():
        # The completed checkpoint and its original input tree moved together.
        # Derive the old workspace from the receipt, never from a guessed user name.
        original_best = Path(source.get("best", ""))
        suffix = weights.relative_to(project_root)
        if (source["status"] != "completed" or not original_best.is_absolute()
                or original_best.parts[-len(suffix.parts):] != suffix.parts
                or ".." in original_best.parts or ".." in recorded_data.parts):
            raise ValueError("Cannot identify the archived Label15 project root from its completed best.pt")
        old_root = original_best.parents[len(suffix.parts)-1] / "output/datasets"
        local_root = (project_root / "output/datasets").resolve(strict=True)
        relative = recorded_data.relative_to(old_root / "prepared")
        source_data = (local_root / "prepared" / relative).resolve(strict=True)
        if source_data.name != "data.yaml" or not source_data.is_relative_to(local_root / "prepared"):
            raise ValueError("Archived pretrain inputs must be a local prepared dataset")
        relocated = (old_root, local_root)
        if read_yaml(source_data.parent / "quality.yaml").get("export_sha256") != sha256(source_data.parent / "export.yaml"):
            raise ValueError("Archived pretrain export no longer matches its QA record")
    source_data = source_data.resolve(strict=True)
    verify_dataset(source_data, relocated_datasets=relocated)
    if sha256(weights) != digest:
        raise ValueError("Project pretrain changed while loading its weights")
    return model, dict(source_status=source["status"], weights=str(weights), weights_sha256=digest,
        checkpoint_epoch=int(model.ckpt["epoch"]),
        checkpoint_epoch_one_based=int(model.ckpt["epoch"])+1 if model.ckpt["epoch"] >= 0 else None,
        source_receipt_sha256=sha256(receipt), data=str(source_data), recorded_data=str(recorded_data),
        data_yaml_sha256=sha256(source_data), export_sha256=sha256(source_data.parent / "export.yaml"),
        coco_weights_loaded=False, optimizer_state_reused=False,
        scope="explicit project weights initialize a new research run; no completion or production approval inherited")


def matches_model_family(model, family):
    if family is None:
        return True
    if family not in ("yolo26n-seg", "yolo26n"):
        raise ValueError(f"Unsupported model_family: {family}")
    architecture = model.model.yaml
    return (model.task == ("segment" if family == "yolo26n-seg" else "detect") and architecture.get("scale") == "n"
            and architecture.get("reg_max") == 1
            and model.model.model[-1].__class__.__name__ == ("Segment26" if family == "yolo26n-seg" else "Detect"))


def fetch_model(args):
    """Explicitly prepare the official initializer; training stays local-only."""
    from urllib.request import Request, urlopen
    import yaml

    project_root = args.project_root.resolve(strict=True)
    destination = args.out or Path(SHAPE_TRAIN_PARAMS["initial_model"])
    destination = (project_root / destination).absolute() if not destination.is_absolute() else destination
    if destination.suffix != ".pt":
        raise ValueError(f"Initializer destination must end in .pt: {destination}")
    url = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt"
    configure_runtime_paths(project_root)

    def verify(path):
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Expected a nonempty local initializer; existing paths are not replaced: {path}")
        model = load_yolo(path)
        if not matches_model_family(model, "yolo26n-seg") or len(class_names(model.names)) != 80:
            raise ValueError(f"Expected a YOLO26n-seg COCO initializer with 80 classes: {path}")

    with exclusive_lock(project_root / training_contract("shape")["runs"] / ".training.lock"):
        if destination.exists() or destination.is_symlink():
            verify(destination)  # Never replace an existing file, including an invalid one.
            status = "existing_verified"
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(f".{destination.stem}.{uuid.uuid4().hex}.pt")
            try:
                print(f"[모델 준비] 공식 YOLO26n-seg 다운로드: {url}", file=sys.stderr, flush=True)
                with urlopen(Request(url, headers={"User-Agent": "nero-model-setup"}), timeout=30) as response:
                    expected = response.headers.get("Content-Length")
                    with temporary.open("xb") as stream:
                        while chunk := response.read(1024 * 1024):
                            stream.write(chunk)
                        stream.flush()
                        os.fsync(stream.fileno())
                if not temporary.stat().st_size or (expected is not None and temporary.stat().st_size != int(expected)):
                    raise ValueError("Incomplete YOLO26n-seg download; no initializer was published")
                print("[모델 준비] YOLO26n-seg 구조와 COCO 클래스 확인", file=sys.stderr, flush=True)
                verify(temporary)
                os.link(temporary, destination)  # Atomic publication without overwriting another file.
                status = "downloaded_verified"
            except Exception as exc:
                raise RuntimeError(
                    f"YOLO26n-seg preparation failed: {exc}\n"
                    f"URL: {url}\nRequired local file: {destination}\n"
                    "다운로드는 인터넷이 연결된 사용자 터미널에서 다시 실행하세요. 기존 가중치는 유지됩니다."
                ) from exc
            finally:
                temporary.unlink(missing_ok=True)
        print(yaml.safe_dump(dict(status=status, model=str(destination), model_family="yolo26n-seg",
                                  classes=80, sha256=sha256(destination), official_download_url=url,
                                  actual_training_started=False), sort_keys=False), end="", flush=True)


def latest_checkpoint(project_root, *, target="shape", model_family=None):
    """Choose warm-start weights by completion time without changing deployment."""
    runs = project_root / training_contract(target)["runs"]
    valid, rejected = [], []
    candidates = set(runs.glob("*/weights/best.pt"))
    if (runs / "best.pt").is_symlink():
        candidates.add(runs / "best.pt")
    for weights in candidates:
        try:
            receipt = weights.resolve().parent.parent / "training.yaml"
            if receipt.is_file() and read_yaml(receipt).get("training_scope", "production") != "production":
                continue
            completed = completed_checkpoint(weights, target=target)
            if model_family is not None and not matches_model_family(load_yolo(weights), model_family):
                continue
            valid.append((completed, str(weights.resolve()), weights.resolve()))
        except Exception as exc:
            rejected.append(str(exc))
    if not valid:
        return None  # First three-shape training uses an explicitly separate initializer.
    weights = max(valid)[2]
    return weights


def selected_checkpoint(project_root, *, target="shape"):
    """Read the fixed deployment link; never substitute a newer training run."""
    runs = Path(project_root) / training_contract(target)["runs"]
    link = runs / "best.pt"
    if not link.exists():
        if link.is_symlink():
            raise ValueError(f"Selected {target} checkpoint link is broken: {link}")
        return None, dict(status="not_selected")
    weights = link.resolve(strict=True)
    completed_checkpoint(weights, target=target)
    receipt = weights.parent.parent / "training.yaml"
    if receipt.is_file() and read_yaml(receipt).get("training_scope", "production") != "production":
        raise ValueError("Experimental pretraining is preserved as a candidate; automatic best publication is disabled")
    receipt = weights.parent.parent / "selection.yaml"
    if not receipt.is_file():
        return weights, dict(status="legacy_selection_unverified", weights_sha256=sha256(weights),
                             reason="Preserved existing best.pt; independent real evaluation has not been recorded")
    record = read_yaml(receipt)
    if (record.get("schema") != "robot1-model-selection-v1" or record.get("target") != target
            or record.get("weights_sha256") != sha256(weights)):
        raise ValueError(f"Selected checkpoint differs from its evaluation receipt: {receipt}")
    return weights, record


def publish_completed_best(project_root, weights, *, target):
    """Select finalized weights while the caller holds the task training lock.

    Training completion is required; real-world evaluation is not implied.
    Only the task link changes. Previous run files remain available.
    """
    contract = training_contract(target)
    weights = Path(weights).resolve(strict=True)
    completed_checkpoint(weights, target=target)
    completion = weights.parent.parent / "training.yaml"
    if completion.is_file() and read_yaml(completion).get("training_scope", "production") != "production":
        raise ValueError("Experimental pretraining cannot automatically publish the production best.pt")
    link = Path(project_root) / contract["runs"] / "best.pt"
    if link.exists() and not link.is_symlink():
        raise FileExistsError(f"Preserving existing non-symlink: {link}")
    previous = str(link.resolve()) if link.is_symlink() else None
    record = dict(schema="robot1-model-selection-v1", status="training_completed_auto_selected",
                  selected_at_utc=datetime.now(timezone.utc).isoformat(), target=target,
                  task=contract["task"], class_schema=contract["schema"], classes=contract["classes"],
                  weights=str(weights), weights_sha256=sha256(weights), previous_weights=previous,
                  real_evaluation_verified=False, settings={},
                  reason="Latest normally completed training; real held-out performance is not verified")
    write_yaml(weights.parent.parent / "selection.yaml", record)
    atomic_symlink(link, weights)
    return record


def configure_runtime_paths(project_root):
    """Keep library settings/cache in the selected workspace, including file inference."""
    project_root = Path(project_root).resolve(strict=True)
    for key, folder in (("YOLO_CONFIG_DIR", "learning_settings"), ("MPLCONFIGDIR", "learning_mpl")):
        if not os.environ.get(key):
            os.environ[key] = str(project_root / "output/runs/mujoco" / folder)
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
    enable_yaml_storage()


def configured_train(args):
    preparation_started = perf_counter()
    project_root = args.project_root.resolve(strict=True)
    target = getattr(args, "target", TRAIN_TARGET)
    contract = training_contract(target)
    experimental = getattr(args, "experimental", False)
    if experimental and target != "label":
        raise ValueError("--experimental is limited to the explicit Label15 mixed-data workflow")
    training_scope = "experimental_simval_realtrain" if experimental else "production"
    if target in ("handling", "label"):
        from .learning_label import AUTO_UPDATE_BEST as auto_update_best
    else:
        auto_update_best = AUTO_UPDATE_BEST
    if type(auto_update_best) is not bool:
        raise ValueError("AUTO_UPDATE_BEST must be True or False")
    configure_runtime_paths(project_root)
    if getattr(args, "threads", None) is not None:
        if args.threads < 1:
            raise ValueError("--threads must be positive")
        import torch
        torch.set_num_threads(args.threads)
    if experimental:
        auto_update_best = False
    # This lock covers preparation, selection and the entire actual training.
    with exclusive_lock(project_root / contract["runs"] / ".training.lock"):
        print(f"[학습 준비] {target}: 설정과 입력 경로 확인", file=sys.stderr, flush=True)
        if args.prepare is not None or args.prepare_only:
            print("[학습 준비] 지정 수집본 준비", file=sys.stderr, flush=True)
            prepared = prepare_training(project_root, args.prepare, target=target)
            if args.prepare_only:
                import yaml
                print(yaml.safe_dump(prepared, sort_keys=False), end="")
                return
            if not prepared["promoted"]:
                raise ValueError(prepared["reason"])
        options = training_defaults(target)
        explicit = set()
        if args.config is not None:
            config = args.config if args.config.is_absolute() else project_root / args.config
            custom = read_yaml(config)
            if not isinstance(custom, dict):
                raise ValueError("--config must contain a YAML mapping of training overrides")
            options.update(custom)
            explicit.update(custom)
        for override in args.overrides:
            key, separator, value = override.partition("=")
            if not separator or not key or key == "cfg":
                raise ValueError(f"Expected key=value override (cfg is fixed): {override}")
            import yaml
            options[key] = yaml.safe_load(value)
            explicit.add(key)
        if getattr(args, "data", None) is not None:
            if any(override.partition("=")[0] == "data" for override in args.overrides):
                raise ValueError("Specify data once: use --data PATH or data=PATH")
            options["data"] = str(args.data)
            explicit.add("data")
        data_explicit = "data" in explicit
        model_explicit = "model" in explicit
        initial_model = options.pop("initial_model", None)
        initial_architecture = options.pop("initial_architecture", None)
        initialization_mode = options.pop("initialization_mode", "warm_start")
        if initialization_mode not in ("scratch", "warm_start"):
            raise ValueError("initialization_mode must be scratch or warm_start")
        model_family = options.pop("model_family", None)
        photometric = options.pop("photometric", None)
        if photometric is not None:
            if target not in ("shape", "label"):
                raise ValueError("photometric is supported for shape and Label15")
            from .photometric import validate_config
            photometric = validate_config(photometric)
        if contract["task"] == "detect":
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
        if target != "label" and options["data"] == default_data and not data_explicit and not args.dry_run:
            print("[학습 준비] 등록된 수집본과 누적 데이터 검사", file=sys.stderr, flush=True)
            selection = prepare_training(project_root, target=target)
            if not selection["promoted"]:
                raise ValueError(selection.get("reason", "Accumulated training data is not ready"))
        automatic_model = not model_explicit and options["model"] == contract["runs"] + "/best.pt"
        for key in ("data", "model", "project"):
            path = Path(options[key])
            options[key] = str((project_root / path).resolve() if not path.is_absolute() else path.resolve())
        print("[학습 준비] train/val/test 라벨과 클래스 확인", file=sys.stderr, flush=True)
        counts = validate_training_data(Path(options["data"]), splits=("train", "val", "test"),
                                        required_splits=("train", "val"), target=target)
        print("[학습 준비] 수집 출처와 장면별 분할 집계", file=sys.stderr, flush=True)
        if target == "label":
            from .label_data import verify_dataset, experimental_training_inputs
            label_export, domain_counts = (experimental_training_inputs(options["data"]) if experimental else
                verify_dataset(options["data"], require_training=not args.dry_run))
            # Inspect the actual camera role. An overhead view of a side sticker
            # must not select the inspection-camera initializer.
            if experimental and any(
                r["split"] == "train" and r["source"] == "Simulation"
                and ((r.get("conditions") or {}).get("camera") or {}).get("view_role") == "inspection_side"
                for r in label_export["records"]
            ):
                from .learning_label import INSPECTION_SIDE_WEIGHTS
                if "initialization_mode" not in explicit:
                    initialization_mode = "warm_start"
                if initialization_mode == "warm_start":
                    if not model_explicit:
                        options["model"] = str((project_root / INSPECTION_SIDE_WEIGHTS).resolve(strict=True))
                        model_explicit = True
                        automatic_model = False
                    if "pretrained" not in explicit:
                        options["pretrained"] = True
                    if "name" not in explicit:
                        options["name"] = "finetune-label15-inspection-side"
            coverage = dict(total_groups=len({r["group_id"] for r in label_export["records"]}),
                            domain_counts=domain_counts, quality_status=label_export["status"],
                            training_ready=label_export["training_ready"],
                            source="label15 full-frame acquisition groups; no crop preparation")
        else:
            from .training_data import scene_coverage
            coverage = scene_coverage(options["data"], target=target)
        print("[학습 준비] 완료 가중치 선택과 모델 설정 확인", file=sys.stderr, flush=True)
        scratch = initialization_mode == "scratch"
        transferred_tensors = 0 if scratch else None
        architecture_source = None
        pretrain_source = None
        if scratch:
            if target != "label" or model_family != "yolo26n" or initial_architecture != "yolo26n.yaml":
                raise ValueError("Scratch initialization currently uses Label15 YOLO26n detection")
            if (model_explicit or initial_model is not None or options.get("pretrained") is not False
                    or options.get("distill_model") is not None):
                raise ValueError("Scratch mode requires pretrained=False, initial_model=null, distill_model=null and no model checkpoint override")
            ultralytics = ultralytics_runtime()
            model_dir = Path(ultralytics.__file__).parent / "cfg/models/26"
            architecture_source = model_dir / "yolo26.yaml"
            if not architecture_source.is_file():
                raise ValueError("Installed YOLO26 architecture is missing; no pretrained download is used")
            options["model"] = str(model_dir / initial_architecture)
            model = load_yolo(options["model"])
            if getattr(model, "ckpt", None) or not matches_model_family(model, "yolo26n"):
                raise ValueError("Scratch initialization must create a random YOLO26n detect model without a checkpoint")
            initialization_only = True
            initialization = "random_from_local_YOLO26_architecture"
        else:
            initialization_only = False
            if automatic_model:
                completed = latest_checkpoint(project_root, target=target, model_family=model_family)
                if completed is None:
                    if not initial_model:
                        raise ValueError(f"No completed {target} checkpoint; configure a local initial_model")
                    bootstrap = Path(initial_model)
                    options["model"] = str((project_root / bootstrap).resolve() if not bootstrap.is_absolute() else bootstrap.resolve())
                    initialization_only = True
                else:
                    options["model"] = str(completed)
            if not Path(options["model"]).is_file() or Path(options["model"]).suffix != ".pt":
                message = f"model/initial_model must be an existing local .pt checkpoint: {options['model']}"
                if initialization_only and model_family == "yolo26n-seg":
                    command = shlex.join(["env", "-u", "PYTHONHOME", "-u", "PYTHONPATH", "-u", "PYTHONNOUSERSITE",
                                          "/usr/bin/python3", "-B", str(Path(__file__).resolve()),
                                          "fetch-model", "--project-root", str(project_root), "--out", options["model"]])
                    message += f"\n공식 사전학습 가중치를 먼저 준비하세요(학습은 실행하지 않음):\n{command}"
                raise ValueError(message)
            initialization = "completed_checkpoint"
            donor = None
            if not initialization_only:
                if target == "label" and experimental and model_explicit:
                    if options.get("pretrained") is not True or options.get("distill_model") is not None:
                        raise ValueError("Project pretrain warm-start requires pretrained=True and distill_model=null")
                    donor, pretrain_source = project_label_pretrain(options["model"], project_root)
                    initialization = "explicit_COCO_free_project_pretrain"
                else:
                    completed_checkpoint(Path(options["model"]), target=target)
            donor = donor if donor is not None else load_yolo(options["model"])
            if not matches_model_family(donor, model_family):
                raise ValueError(f"Expected {model_family}; a different architecture will not be used automatically")
            if initialization_only and target == "handling":
                if donor.task not in ("segment", "detect"):
                    raise ValueError("handling initial_model must provide local detect/segment initialization weights")
                if initial_architecture != "yolo11n.yaml":
                    raise ValueError("handling initialization currently requires initial_architecture=yolo11n.yaml")
                ultralytics = ultralytics_runtime()
                model_dir = Path(ultralytics.__file__).parent / "cfg/models/11"
                if not (model_dir / "yolo11.yaml").is_file():
                    raise ValueError("Installed Ultralytics is missing the local YOLO11 detection architecture")
                # The library resolves n to the installed base YAML and sets scale=n.
                model = load_yolo(model_dir / initial_architecture).load(donor.model)
                if model.task != "detect" or model.model.yaml.get("scale") != "n":
                    raise ValueError("Expected the local YOLO11n detection architecture")
                initialization = ("architecture_only" if options.get("pretrained") is False
                                  else "compatible_weight_transfer_into_new_detect_model")
            elif initialization_only and target == "shape" and model_family == "yolo26n-seg":
                if initial_architecture != "yolo26n-seg.yaml" or len(class_names(donor.names)) not in (3, 80):
                    raise ValueError("YOLO26n-seg initialization requires the official COCO model or a B/C/H initializer")
                model = donor
                initialization = "yolo26n_seg_pretrained_initializer"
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
        if model_family in ("yolo26n", "yolo26n-seg") and options["dfl"] == 0:
            notices.append("YOLO26 reg_max=1: dfl=0 disables distance L1 loss. The box gain controls CIoU separately.")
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
                       training_scope=training_scope, production_approved=False,
                       initialization_transferred_tensors=transferred_tensors,
                       initialization_mode=initialization_mode,
                       coco_weights_loaded=False if scratch or pretrain_source else None,
                       project_pretrain=pretrain_source,
                       model=options["model"], class_schema=contract["schema"], classes=contract["classes"],
                       architecture_task=model.task, architecture=str(model.model.yaml.get("yaml_file", "")),
                       data_selection=("explicit_data" if data_explicit else "existing_current_read_only"
                                       if args.dry_run else "accumulated_collections"),
                       collection_sources=coverage.get("collection_sources", []),
                       scene_groups=coverage.get("total_groups"), scene_coverage=coverage,
                       missing_label_sources=missing_label_sources,
                       settings_source=str(Path(__file__).resolve().with_name("learning_label.py")
                                           if target in ("handling", "label") else Path(__file__).resolve()),
                       initialization_only=initialization_only, initialization=initialization,
                       model_selection="random_architecture" if scratch else "latest_completed_candidate" if automatic_model else "explicit_checkpoint",
                       auto_update_best=auto_update_best,
                       deployment_selection=("update best.pt after normal completion; real evaluation remains separate"
                                             if auto_update_best else "unchanged; automatic best update disabled"),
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
                       ultralytics_version=__import__("ultralytics").__version__,
                       model_family=model_family, photometric=photometric, options=options)
        if target == "label":
            summary["shared_settings_source"] = str(Path(__file__).resolve())
        import yaml
        print(f"[학습 준비] 준비 완료 ({perf_counter() - preparation_started:.1f}초)",
              file=sys.stderr, flush=True)
        print(yaml.safe_dump(summary, sort_keys=False), end="", flush=True)
        if args.dry_run:
            return
        record = dict(status="in_progress", started_at_utc=datetime.now(timezone.utc).isoformat(),
                      training_scope=training_scope, production_approved=False,
                      initialization_transferred_tensors=transferred_tensors,
                      deployment_confidence_minimum=.7,
                      target=target, class_schema=contract["schema"], classes=contract["classes"],
                      auto_update_best=auto_update_best,
                      initialization_only=initialization_only, initialization=initialization,
                      model_family=model_family,
                      photometric=photometric,
                      photometric_implementation_sha256=(sha256(Path(__file__).with_name("photometric.py"))
                                                         if photometric is not None else None),
                      initial_architecture=initial_architecture if initialization_only else None,
                      data=options["data"], initial_weights=None if scratch else options["model"],
                      initial_weights_sha256=None if scratch else sha256(options["model"]),
                      initialization_mode=initialization_mode,
                      coco_weights_loaded=False if scratch or pretrain_source else None,
                      project_pretrain=pretrain_source,
                      architecture_source=str(architecture_source) if architecture_source else None,
                      architecture_sha256=sha256(architecture_source) if architecture_source else None, options=options)
        end_received = False

        def started(trainer):
            write_yaml(Path(trainer.save_dir) / "training.yaml", record)

        def prepared_model(trainer):
            import torch
            # Upstream CPU device selection resets its thread count after the
            # entry point setting; apply an explicit limit once loaders exist.
            requested_threads = getattr(args, "threads", None)
            if requested_threads is not None:
                torch.set_num_threads(requested_threads)
            record["torch_threads"] = dict(requested=requested_threads,
                                           actual_intra_op=torch.get_num_threads())
            head = trainer.model.model[-1]
            record["actual_head"] = dict(type=type(head).__name__, nc=int(head.nc), reg_max=int(head.reg_max))
            if target == "label" and (head.nc != 15 or model_family == "yolo26n" and head.reg_max != 1):
                raise ValueError("Training model violates the 15-class YOLO26 contract")
            if photometric is not None and photometric["mode"] != "off":
                from .photometric import Photometric
                train_transforms = trainer.train_loader.dataset.transforms.transforms
                val_transforms = trainer.test_loader.dataset.transforms.transforms
                record["photometric_train_only_verified"] = (sum(isinstance(t, Photometric) for t in train_transforms) == 1
                                                           and not any(isinstance(t, Photometric) for t in val_transforms))
                if not record["photometric_train_only_verified"]:
                    raise ValueError("Photometric augmentation must appear exactly once in train and never in validation")
            write_yaml(Path(trainer.save_dir) / "training.yaml", record)

        def ended(trainer):
            nonlocal end_received
            end_received = True

        model.add_callback("on_pretrain_routine_start", started)
        model.add_callback("on_pretrain_routine_end", prepared_model)
        model.add_callback("on_train_end", ended)
        label_cache_dir = Path(options["data"]).parent / "labels"
        label_caches_before = set(label_cache_dir.glob("*.cache")) if target == "label" else set()
        try:
            trainer_options = {}
            if photometric is not None and photometric["mode"] != "off":
                from .photometric import segmentation_trainer, detection_trainer
                trainer_options["trainer"] = (segmentation_trainer if contract["task"] == "segment" else detection_trainer)(photometric)
            model.train(**trainer_options, **options)
            if pretrain_source and sha256(pretrain_source["weights"]) != pretrain_source["weights_sha256"]:
                raise ValueError("Project pretrain donor changed during training")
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
        except BaseException as exc:
            record.update(status="interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed",
                          error=f"{type(exc).__name__}: {exc}")
            if getattr(model, "trainer", None) is not None:
                write_yaml(Path(model.trainer.save_dir) / "training.yaml", record)
            raise
        finally:
            if target == "label":
                # Upstream caches are disposable loader state, not immutable
                # dataset records. Preserve every cache that predates this run.
                for cache in set(label_cache_dir.glob("*.cache")) - label_caches_before:
                    cache.unlink(missing_ok=True)
        # Publishing failure must not turn a successfully completed run into a
        # failed training record. The previous best link remains the fallback.
        if auto_update_best:
            try:
                selection = publish_completed_best(project_root, best, target=target)
            except Exception as exc:
                print(f"Training completed: {best}\nAutomatic best.pt update failed: {exc}", file=sys.stderr)
                raise
            print(f"Updated {project_root / contract['runs'] / 'best.pt'} -> {best}\n"
                  f"Selection: {selection['status']} (real evaluation not verified)")
        else:
            print(f"Candidate checkpoint: {best}\nAutomatic best.pt update disabled.")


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
    ultralytics_runtime()
    from shutil import copyfile
    from tempfile import TemporaryDirectory
    import onnx
    import onnxruntime as ort
    import torch
    from PIL import Image
    from ultralytics.data.augment import LetterBox

    if args.threads < 1:
        raise ValueError("--threads must be positive")
    weights = args.weights.resolve(strict=True)
    image = args.image.resolve(strict=True)
    weights_sha, image_sha = sha256(weights), sha256(image)
    completed = completed_checkpoint(weights, target="shape")
    path = (args.out if args.out is not None else weights.with_suffix(".onnx")).resolve()
    if path.suffix != ".onnx":
        raise ValueError("ONNX output requires an .onnx suffix")
    report_path = path.with_suffix(".parity.yaml")
    if path.exists() or report_path.exists():
        raise FileExistsError(f"Choose new ONNX and parity output paths: {path}")
    torch.set_num_threads(args.threads)
    # Ultralytics writes beside the checkpoint it loads. Stage one temporary
    # copy so neither the source weights directory nor an existing ONNX changes.
    with TemporaryDirectory(prefix="robot1-export-") as temporary:
        staged_weights = Path(temporary) / weights.name
        copyfile(weights, staged_weights)
        if sha256(staged_weights) != weights_sha:
            raise ValueError("Checkpoint changed while staging ONNX export")
        net = load_yolo(staged_weights)
        exported = Path(net.export(format="onnx", opset=12, simplify=False, imgsz=640, batch=1,
                                   dynamic=False, device="cpu", half=False, nms=False))
        graph = onnx.load(exported)
        onnx.checker.check_model(graph)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = args.threads
        session = ort.InferenceSession(str(exported), opts, providers=["CPUExecutionProvider"])
        inp = session.get_inputs()[0]
        shapes = [item.shape for item in session.get_outputs()]
        if inp.shape != [1, 3, 640, 640] or inp.type != "tensor(float)" or shapes != [[1, 39, 8400], [1, 32, 160, 160]]:
            raise ValueError(f"Unexpected FP32 segmentation graph: {inp.shape}, {shapes}")
        metadata = session.get_modelmeta().custom_metadata_map
        if metadata.get("task") != "segment" or class_names(ast.literal_eval(metadata["names"])) != CLASSES:
            raise ValueError("Wrong ONNX task or names metadata")
        # Identical RGB letterbox tensor for both engines: pre-NMS boxes,
        # three scores, 32 mask coefficients and the complete prototype map.
        rgb = np.asarray(Image.open(image).convert("RGB"))
        padded = LetterBox(new_shape=(640, 640), auto=False)(image=rgb)
        tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) / 255
        with torch.inference_mode():
            model = load_yolo(weights).model.float().eval().fuse()
            head = model.model[-1]
            head.export, head.format, head.dynamic = True, "onnx", False
            expected = model(torch.from_numpy(tensor))
        actual = session.run(None, {inp.name: tensor})
        if len(expected) != len(actual):
            raise ValueError("PyTorch and ONNX output counts differ")
        errors = []
        for reference, observed in zip(expected, actual):
            ref = reference.detach().cpu().numpy()
            if not np.isfinite(observed).all() or not np.isfinite(ref).all():
                raise ValueError("Nonfinite segmentation output")
            np.testing.assert_allclose(observed, ref, rtol=2e-4, atol=5e-4)
            errors.append(float(np.max(np.abs(ref - observed))))
        if sha256(weights) != weights_sha or sha256(image) != image_sha:
            raise ValueError("Checkpoint or RGB input changed during export/parity")
        report = dict(schema="robot1-onnx-parity-v1", passed=True, model=str(path),
                      weights=str(weights), weights_sha256=weights_sha, onnx_sha256=sha256(exported),
                      training_completion_verified=True,
                      training_completed_at_utc=datetime.fromtimestamp(completed, timezone.utc).isoformat(),
                      sample=str(image), sample_sha256=image_sha, sample_width=rgb.shape[1], sample_height=rgb.shape[0],
                      class_schema=CLASS_SCHEMA, classes=CLASSES, task="segment",
                      preprocessing="RGB uint8 -> centered LetterBox640 auto=False -> FP32 NCHW /255",
                      comparison_scope="same RGB tensor; raw pre-NMS detection head and mask prototypes",
                      input_shape=inp.shape, output_shapes=shapes, opset=12, provider=session.get_providers(),
                      max_abs_error=errors, atol=5e-4, rtol=2e-4, onnxruntime=ort.__version__)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation protects previous outputs even if another export
        # selected the same destination while this one was computing parity.
        with exported.open("rb") as source, path.open("xb") as destination:
            from shutil import copyfileobj
            copyfileobj(source, destination)
    write_yaml(report_path, report)
    print(report_path.read_text())


def evaluate_handling_decisions(model, args):
    """Measure the fixed-threshold label decision on GT object crops only."""
    from collections import Counter
    from time import perf_counter
    import cv2
    from .handling import HANDLING_CLASSES
    from .recognition import _detections, inference_confidence, resolve_handling

    label_conf = inference_confidence(args.label_conf)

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
                                conf=label_conf,
                                iou=.45, rect=False, imgsz=args.imgsz, save=False, save_txt=False,
                                save_conf=False, save_crop=False, save_json=False,
                                verbose=False, stream=False)
        if len(results) != 1 or tuple(results[0].orig_shape) != bgr.shape[:2]:
            raise ValueError("Expected one prediction on the unchanged crop pixel grid")
        detections = _detections(results[0], HANDLING_CLASSES)
        decision = resolve_handling([dict(label=d["class_name"], confidence=d["confidence"])
                                     for d in detections], label_conf)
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
                confidence_threshold=label_conf, nms_iou=.45,
                candidate_confidence_floor=label_conf,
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


def evaluation_inputs(data, *, target, project_root, weights):
    """Bind metrics to the complete test RGB/GT and check training overlap."""
    import cv2
    data = Path(data).resolve(strict=True)
    definition = read_yaml(data)

    def inventory(definition_path, splits):
        spec = read_yaml(definition_path)
        pixels, entries = set(), []
        for split in splits:
            images = definition_path.parent / spec[split]
            for image in sorted(images.iterdir()):
                if image.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                    continue
                bgr = cv2.imread(str(image), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError(f"Could not decode evaluation/training image: {image}")
                pixels.add(hashlib.sha256(str(bgr.shape).encode() + bgr.tobytes()).hexdigest())
                label = definition_path.parent / "labels" / split / (image.stem + ".txt")
                entries.append((split, image.name, sha256(image), sha256(label)))
        return pixels, entries

    test_pixels, entries = inventory(data, ("test",))
    other_splits = tuple(s for s in ("train", "val") if s in definition)
    overlap = bool(test_pixels & inventory(data, other_splits)[0]) if other_splits else False
    if overlap:
        raise ValueError("Test RGB also occurs in this dataset's train/val split")
    weights = Path(weights).resolve(strict=True)
    run = weights.parent.parent
    receipt = run / "training.yaml"
    receipt = receipt if receipt.is_file() else run / "args.yaml"
    recorded = read_yaml(receipt) if receipt.is_file() else {}
    training_data = Path(recorded["data"]) if recorded.get("data") else None
    if training_data is not None and not training_data.is_absolute():
        training_data = Path(project_root) / training_data
    if training_data is not None and not training_data.is_file() and "/output/datasets/" in str(training_data):
        # Read-only relocation of a receipt from the previous workspace root.
        training_data = Path(project_root) / "output/datasets" / str(training_data).split("/output/datasets/", 1)[1]
    independence = dict(confirmed=False, training_data=str(training_data),
                        scope="exact decoded RGB excluded from recorded model train/val; scene/session separation is declared by dataset author")
    if training_data is not None and training_data.is_file():
        training_pixels, training_entries = inventory(training_data.resolve(), ("train", "val"))
        independence.update(confirmed=bool(training_pixels) and not bool(test_pixels & training_pixels),
                            overlapping_rgb=len(test_pixels & training_pixels),
                            training_inputs_sha256=hashlib.sha256(repr(training_entries).encode()).hexdigest())
    else:
        independence["reason"] = "Recorded training data is unavailable; cannot check holdout overlap"
    declaration = definition.get("evaluation", {})
    return dict(schema="robot1-evaluation-inputs-v1", split="test", sample_range=[0, len(entries)],
                test_sha256=hashlib.sha256(repr(entries).encode()).hexdigest(),
                data_yaml_sha256=sha256(data), images=len(entries),
                first_image=entries[0][1], last_image=entries[-1][1],
                domain=declaration.get("domain", "unspecified"),
                annotation_status=declaration.get("annotation_status", "unspecified"),
                split_unit=declaration.get("split_unit", "unspecified"),
                declaration_source="data.yaml evaluation mapping; supplied by dataset author",
                independence=independence)


def evaluate_shape_decisions(model, args):
    """Count class-correct mask matches and empty-frame FP at preview settings."""
    import cv2
    from .recognition import _array, _detections, _prediction, inference_confidence
    deployment_conf = inference_confidence(args.deployment_conf)
    data = args.data.resolve()
    definition = read_yaml(data)
    instances = matched = empty = empty_fp = predictions = 0
    for image in sorted((data.parent / definition["test"]).iterdir()):
        if image.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        bgr = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Could not decode shape image: {image}")
        rows = [list(map(float, line.split())) for line in
                (data.parent / "labels/test" / (image.stem + ".txt")).read_text().splitlines() if line.strip()]
        result = _prediction(model, bgr, device=args.device, confidence=deployment_conf,
                             imgsz=args.imgsz, segment=True)
        detections = _detections(result, CLASSES)
        masks = (_array(result.masks.data) >= .5 if result.masks is not None
                 else np.zeros((0, *bgr.shape[:2]), dtype=bool))
        if masks.shape != (len(detections), *bgr.shape[:2]):
            raise ValueError("Shape evaluation requires one original-grid mask per detection")
        instances += len(rows)
        predictions += len(detections)
        if not rows:
            empty += 1
            empty_fp += bool(detections)
            continue
        overlaps = []
        height, width = bgr.shape[:2]
        for truth_index, row in enumerate(rows):
            polygon = np.asarray(row[1:]).reshape(-1, 2) * [width, height]
            truth = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(truth, [np.rint(polygon).astype(np.int32)], 1)
            truth = truth.astype(bool)
            for prediction_index, detection in enumerate(detections):
                if detection["class_id"] == int(row[0]):
                    union = np.count_nonzero(truth | masks[prediction_index])
                    overlap = np.count_nonzero(truth & masks[prediction_index]) / union if union else 0
                    if overlap >= .5:
                        overlaps.append((overlap, truth_index, prediction_index))
        used_truth, used_predictions = set(), set()
        for _, truth_index, prediction_index in sorted(overlaps, reverse=True):
            if truth_index not in used_truth and prediction_index not in used_predictions:
                used_truth.add(truth_index)
                used_predictions.add(prediction_index)
        matched += len(used_truth)
    return dict(scope="class-correct one-to-one mask IoU>=0.5 on all test instances; empty frames have no GT polygons",
                confidence_threshold=deployment_conf, nms_iou=.45,
                counts=dict(instances=instances, matched_instances=matched, predictions=predictions,
                            empty_frames=empty, empty_frames_with_false_positive=empty_fp),
                rates=dict(detection_coverage=matched / instances if instances else None,
                           empty_frame_false_positive_rate=empty_fp / empty if empty else None))


def evaluate(args):
    configure_runtime_paths(args.project_root.resolve(strict=True))
    from .recognition import inference_confidence

    args.label_conf = inference_confidence(args.label_conf)
    args.deployment_conf = inference_confidence(args.deployment_conf)
    if args.out.suffix not in (".yaml", ".yml"):
        raise ValueError("Evaluation --out must end in .yaml or .yml")
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(f"Preserving existing evaluation; choose a new --out: {args.out}")
    contract = training_contract(args.target)
    # Reject incompatible labels before loading a model or producing metrics.
    counts = validate_training_data(args.data, splits=("test",), target=args.target)
    from .training_data import scene_coverage
    coverage = scene_coverage(args.data, target=args.target, splits=("test",))
    enable_yaml_storage()
    import torch

    if (args.threads < 1 or args.imgsz < 1 or not 0 < args.conf < 1
            or not 0 < args.iou <= 1):
        raise ValueError("Evaluation needs positive threads/imgsz, 0<conf<1 and 0<iou<=1")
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
    inputs = evaluation_inputs(args.data, target=args.target, project_root=args.project_root, weights=args.weights)
    result = model.val(data=str(args.data.resolve()), split="test", imgsz=args.imgsz, rect=False,
                       batch=1, device=args.device, conf=args.conf, iou=args.iou, plots=False, workers=0,
                       save_json=False,
                       project=str(args.out.resolve().parent), name=args.out.stem, exist_ok=True)
    decisions = evaluate_handling_decisions(model, args) if args.target == "handling" else None
    shape_decisions = evaluate_shape_decisions(model, args) if args.target == "shape" else None
    if sha256(args.weights) != weights_sha:
        raise ValueError(f"Checkpoint changed during evaluation: {args.weights}")
    if evaluation_inputs(args.data, target=args.target, project_root=args.project_root, weights=args.weights) != inputs:
        raise ValueError("Evaluation RGB/GT or recorded training inputs changed during evaluation")
    report = dict(schema="robot1-model-evaluation-v1", target=args.target, task=contract["task"],
                  class_schema=contract["schema"], classes=contract["classes"], evaluation_inputs=inputs,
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
                  handling_decisions=decisions, shape_decisions=shape_decisions,
                  metrics=result.results_dict, per_class=result.summary())
    write_yaml(args.out, report)
    print(args.out)


def select_model(args):
    """Promote a completed model using comparable, labelled real holdout results."""
    project_root = args.project_root.resolve(strict=True)
    contract = training_contract(args.target)
    configure_runtime_paths(project_root)
    limits = (args.min_map, args.min_coverage, args.max_negative_fp_rate)
    if not all(np.isfinite(value) and 0 <= value <= 1 for value in limits):
        raise ValueError("Selection thresholds must be finite probabilities within [0, 1]")

    def checked_report(path):
        report = read_yaml(path)
        if (report.get("schema") != "robot1-model-evaluation-v1" or report.get("target") != args.target
                or report.get("task") != contract["task"] or report.get("class_schema") != contract["schema"]
                or report.get("classes") != contract["classes"] or report.get("split") != "test"
                or not report.get("completion", {}).get("confirmed") or report.get("diagnostic_only")
                or not report.get("checkpoint_finalized")):
            raise ValueError(f"Selection requires a completed, compatible test evaluation: {path}")
        weights = Path(report["weights"]).resolve(strict=True)
        if sha256(weights) != report["weights_sha256"]:
            raise ValueError(f"Evaluation checkpoint SHA no longer matches: {weights}")
        completed_checkpoint(weights, target=args.target)
        inputs = evaluation_inputs(Path(report["data"]), target=args.target,
                                   project_root=project_root, weights=weights)
        if inputs != report.get("evaluation_inputs"):
            raise ValueError(f"Evaluation data, scope or training inputs changed: {path}")
        if (inputs["domain"] != "real" or inputs["annotation_status"] != "human_verified"
                or inputs["split_unit"] not in ("scene", "session") or not inputs["independence"]["confirmed"]):
            raise ValueError("No verified real held-out evaluation; retain this candidate and best.pt. "
                             "Label a separate scene/session test set and declare data.yaml evaluation: "
                             "{domain: real, annotation_status: human_verified, split_unit: session}")
        counts = report["input_counts"]["test"]
        if any(counts["instances_by_class"].get(name, 0) < 1 for name in contract["classes"]):
            raise ValueError(f"Real test set must include all {contract['classes']}: {path}")
        if args.target == "shape":
            decisions = report["shape_decisions"]
            rates = decisions["rates"]
            scores = dict(map50_95=report["metrics"]["metrics/mAP50-95(M)"],
                          coverage=rates["detection_coverage"],
                          negative_false_positive_rate=rates["empty_frame_false_positive_rate"])
        else:
            decisions = report["handling_decisions"]
            rates = decisions["rates"]
            scores = dict(map50_95=report["metrics"]["metrics/mAP50-95(B)"],
                          coverage=rates["correct_among_positive"],
                          negative_false_positive_rate=rates["false_accept_among_negative"])
        if any(value is None or not np.isfinite(value) or not 0 <= value <= 1 for value in scores.values()):
            raise ValueError("Selection needs finite AP/coverage and negative examples (shape: empty board; handling: no-label crops)")
        settings = {key: report[key] for key in ("input_size", "ap_confidence_floor", "nms_iou", "ultralytics_version")}
        settings["decision_confidence"] = decisions["confidence_threshold"]
        settings["decision_nms_iou"] = decisions["nms_iou"]
        return report, weights, inputs, scores, settings

    with exclusive_lock(project_root / contract["runs"] / ".training.lock"):
        evaluation = args.evaluation.expanduser().resolve(strict=True)
        evaluation_sha = sha256(evaluation)
        report, weights, inputs, scores, settings = checked_report(evaluation)
        if (scores["map50_95"] < args.min_map or scores["coverage"] < args.min_coverage
                or scores["negative_false_positive_rate"] > args.max_negative_fp_rate):
            raise ValueError(f"Candidate failed selection thresholds; best.pt unchanged: {scores}")
        current, _ = selected_checkpoint(project_root, target=args.target)
        baseline = None
        if current is not None and sha256(current) != report["weights_sha256"]:
            if args.baseline_evaluation is None:
                raise ValueError("Evaluate the current best.pt on the same real test set and pass --baseline-evaluation")
            baseline_path = args.baseline_evaluation.expanduser().resolve(strict=True)
            baseline_sha = sha256(baseline_path)
            baseline_report, baseline_weights, baseline_inputs, baseline_scores, baseline_settings = checked_report(baseline_path)
            comparable = ("schema", "split", "sample_range", "test_sha256", "data_yaml_sha256", "images",
                          "first_image", "last_image", "domain", "annotation_status", "split_unit")
            if (sha256(baseline_weights) != sha256(current) or baseline_settings != settings
                    or any(inputs[key] != baseline_inputs[key] for key in comparable)):
                raise ValueError("Baseline must describe current best.pt with identical test RGB/GT, split scope and evaluation settings")
            if (scores["map50_95"] < baseline_scores["map50_95"] or scores["coverage"] < baseline_scores["coverage"]
                    or scores["negative_false_positive_rate"] > baseline_scores["negative_false_positive_rate"]):
                raise ValueError(f"Candidate regressed against current best.pt; deployment unchanged: {scores}")
            if sha256(baseline_path) != baseline_sha:
                raise ValueError("Baseline evaluation changed during selection")
            baseline = dict(evaluation=str(baseline_path), evaluation_sha256=baseline_sha,
                            weights_sha256=baseline_report["weights_sha256"], scores=baseline_scores)
        if sha256(evaluation) != evaluation_sha or sha256(weights) != report["weights_sha256"]:
            raise ValueError("Candidate evaluation or checkpoint changed during selection")
        receipt = weights.parent.parent / "selection.yaml"
        record = dict(schema="robot1-model-selection-v1", status="independent_evaluation_passed",
                      selected_at_utc=datetime.now(timezone.utc).isoformat(), target=args.target,
                      task=contract["task"], class_schema=contract["schema"], classes=contract["classes"],
                      weights=str(weights), weights_sha256=report["weights_sha256"],
                      evaluation=str(evaluation), evaluation_sha256=evaluation_sha,
                      evaluation_inputs=inputs, settings=settings, scores=scores, baseline=baseline,
                      thresholds=dict(min_map50_95=args.min_map, min_coverage=args.min_coverage,
                                      max_negative_false_positive_rate=args.max_negative_fp_rate))
        write_yaml(receipt, record)
        atomic_symlink(project_root / contract["runs"] / "best.pt", weights)
        print(f"Selected {args.target}: {weights}\nEvidence: {receipt}")


def preview_augmentation(args):
    """Audit captured RGB, preview shape augmentation and package originals for annotation."""
    import random
    import zipfile
    from collections import Counter
    import cv2

    root = args.project_root.resolve(strict=True)
    capture = args.capture.expanduser().resolve(strict=True)
    receipt = capture / "capture_manifest.yaml"
    receipt_sha = sha256(receipt)
    manifest = read_yaml(receipt)
    records = manifest.get("records", [])
    if (manifest.get("schema") != "robot1-real-rgb-capture-v1" or manifest.get("status") != "stopped"
            or not records or len(records) != manifest.get("images_saved")):
        raise ValueError("Select a stopped, nonempty RGB capture with a consistent manifest")
    if not 1 <= args.samples <= 32 or not 1 <= args.variants <= 8:
        raise ValueError("Use samples 1..32 and variants 1..8")
    paths, scene_counts = [], Counter()
    for record in records:
        path = (capture / record["image"]).resolve(strict=True)
        if not path.is_relative_to(capture / "images") or path.suffix.lower() != ".png":
            raise ValueError(f"Expected a captured PNG below images/: {path}")
        image = cv2.imread(str(path))
        if image is None or sha256(path) != record["png_sha256"]:
            raise ValueError(f"Unreadable or changed source image: {path}")
        digest = hashlib.sha256(str(image.shape).encode() + image[:, :, ::-1].tobytes()).hexdigest()
        if (digest != record["decoded_rgb_sha256"] or record["split"] != manifest["split"]
                or image.shape[:2] != (record["image_height"], record["image_width"])):
            raise ValueError(f"Capture pixels, grid or split differ from the manifest: {path}")
        paths.append(path)
        scene_counts[record["scene_id"]] += 1
    if len(set(paths)) != len(paths) or set((capture / "images").glob("*.png")) != set(paths):
        raise ValueError("Manifest images are duplicated or differ from the PNG inventory")
    expected_hashes = {path: record["png_sha256"] for path, record in zip(paths, records)}
    reviewed = None
    if args.reviewed_annotations:
        reviewed = read_yaml(args.reviewed_annotations)
        if (reviewed.get("annotation_source") != "AI-reviewed CV-derived annotations"
                or Path(reviewed["source_capture"]).resolve() != capture):
            raise ValueError("Reviewed polygons must refer to this exact captured session")
        reviewed = {item["image"]: item for item in reviewed["records"]}
        paths = [path for path in paths if path.name in reviewed]
        if not paths:
            raise ValueError("No reviewed images available for augmentation preview")
    options = training_defaults("shape")
    unsupported = ("mosaic", "mixup", "cutmix", "copy_paste", "bgr", "flipud", "fliplr")
    if any(options[key] != 0 for key in unsupported) or options.get("augmentations"):
        raise ValueError("Image-only preview supports affine and HSV only; disable composite/flip/custom transforms")
    keys = ("hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective")
    settings = {key: options[key] for key in keys}
    configure_runtime_paths(root)
    ultralytics = ultralytics_runtime()
    from ultralytics.data.augment import LetterBox, RandomHSV, RandomPerspective

    output = args.out or root / "output/runs/perception" / datetime.now().strftime("augmentation-%Y%m%d-%H%M%S-%f")
    output = output.expanduser().resolve()
    archive = args.annotation_zip.expanduser().resolve() if args.annotation_zip else None
    if archive is not None and (archive.exists() or archive.suffix.lower() != ".zip"):
        raise ValueError("--annotation-zip must be a new .zip path; existing files are preserved")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(schema="robot1-real-augmentation-preview-v1", status="preparing",
        capture_directory=str(capture), capture_manifest_sha256=receipt_sha,
        source_images=len(records), preview_eligible_images=len(paths), source_integrity_verified=True,
        annotation_status="ai_reviewed_provisional" if reviewed else manifest["annotation_status"],
        source_annotation_status=manifest["annotation_status"], class_schema=CLASS_SCHEMA, classes=CLASSES,
        annotation_instructions=dict(class_ids={0: "B", 1: "C", 2: "H"},
            shape="One polygon per visible object instance; exclude shadows, hands and background",
            format="Ultralytics YOLO Segmentation", preserve_original_filenames=True),
        split=manifest["split"], scene_counts=dict(scene_counts), train_ready=False,
        blocking_requirements=(["Manually reviewed B/C/H polygons"] if not reviewed else [])
            + ["Independent validation and test capture sessions", "Requested model initializer"],
        scope=("Affine+HSV preview with AI-reviewed polygon inputs; not the complete training pipeline"
               if reviewed else "Image-only augmentation preview; no GT masks, training dataset or model update"),
        polygons_transformed=reviewed is not None,
        ultralytics_version=ultralytics.__version__, settings=settings,
        input_size=options["imgsz"], seed=args.seed, selected_images=[], sheets=[])
    write_yaml(output / "augmentation.yaml", report)
    rng, np_rng = random.getstate(), np.random.get_state()
    try:
        random.seed(args.seed)
        np.random.seed(args.seed)
        affine = RandomPerspective(size=(options["imgsz"], options["imgsz"]),
            **{key: options[key] for key in ("degrees", "translate", "scale", "shear", "perspective")})
        hsv = RandomHSV(options["hsv_h"], options["hsv_s"], options["hsv_v"])
        rows = []
        indices = np.linspace(0, len(paths)-1, min(args.samples, len(paths)), dtype=int)
        for index in indices:
            path = paths[index]
            labels = {"img": cv2.imread(str(path))}
            if reviewed:
                from ultralytics.utils.instance import Instances
                from ultralytics.utils.ops import resample_segments
                objects = reviewed[path.name]["objects"]
                labels.update(cls=np.array([CLASSES.index(o["shape"]) for o in objects], dtype=np.float32).reshape(-1, 1),
                    instances=Instances(np.array([o["bbox_xyxy"] for o in objects], dtype=np.float32),
                        segments=np.array(resample_segments([np.array(o["polygon_px"], dtype=np.float32) for o in objects])),
                        bbox_format="xyxy", normalized=False))
                original = LetterBox(new_shape=(options["imgsz"], options["imgsz"]))(labels)
            else:
                original = {"img": LetterBox(new_shape=(options["imgsz"], options["imgsz"]))(image=labels["img"])}
            cells, variants = [], []
            for variant in range(args.variants+1):
                labels = deepcopy(original)
                if variant:
                    params = affine.get_params(labels)
                    labels = affine.apply_image(labels, params)
                    if reviewed:
                        labels = affine.apply_instances(labels, params)
                    labels = hsv.apply_image(labels)
                    variants.append(dict(affine_matrix=params["M"].tolist(), scale=float(params["scale"])))
                shown = labels["img"]
                if reviewed:
                    for segment, class_id in zip(labels["instances"].segments, labels["cls"].reshape(-1)):
                        color = ((50, 220, 50), (240, 170, 20), (200, 50, 220))[int(class_id)]
                        cv2.polylines(shown, [np.rint(segment).astype(np.int32)], True, color, 2)
                cell = cv2.copyMakeBorder(cv2.resize(shown, (320, 320)), 26, 0, 0, 0,
                                          cv2.BORDER_CONSTANT, value=(30, 30, 30))
                label_note = "AI polygons" if reviewed else "no GT"
                text = f"{index+1:03d} " + (f"original / {label_note}" if not variant else f"aug {variant} / {label_note}")
                cv2.putText(cell, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
                cells.append(cell)
            rows.append(np.hstack(cells))
            report["selected_images"].append(dict(image=str(path), png_sha256=sha256(path), variants=variants))
            if len(rows) == 4 or index == indices[-1]:
                name = f"preview-{len(report['sheets'])+1:02d}.jpg"
                if not cv2.imwrite(str(output / name), np.vstack(rows)):
                    raise OSError(f"Could not save {output / name}")
                report["sheets"].append(name)
                rows = []
        if archive is not None:
            archive.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_STORED) as bundle:
                for path in paths:
                    bundle.write(path, arcname=path.name)
            with zipfile.ZipFile(archive) as bundle:
                if bundle.testzip() is not None or len(bundle.namelist()) != len(paths):
                    raise ValueError("Annotation ZIP integrity check failed")
            report["annotation_archive"] = dict(path=str(archive), images=len(paths), sha256=sha256(archive),
                                                 contents="Original PNGs only; no labels or augmented copies")
        if sha256(receipt) != receipt_sha or any(sha256(path) != expected_hashes[path] for path in paths):
            raise ValueError("Capture changed during preparation")
        report["status"] = "ready_for_annotation"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        random.setstate(rng)
        np.random.set_state(np_rng)
        write_yaml(output / "augmentation.yaml", report)
    pending = "independent validation/test sessions and model weights" if reviewed else "B/C/H polygons and independent validation/test sessions"
    print(f"Verified {len(records)} originals; {len(paths)} eligible images. Preview: {output}\n"
          f"Annotation ZIP: {archive}\nTraining pending {pending}.")


def parse_args(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0].startswith("-") or "=" in arguments[0]:
        arguments.insert(0, "configured-train")
    if arguments[0] in ("configured-train", "fetch-model", "predict", "preview", "capture", "annotate-handling", "export-handling-real", "annotate-real", "review-real", "prepare-real", "photometric-preview", "augment-preview", "evaluate", "select-model", "export") and not any(
            arg == "--project-root" or arg.startswith("--project-root=") for arg in arguments):
        workspace = Path(__file__).resolve().parents[3]
        if (workspace / "src/robot1/package.xml").is_file():
            arguments[1:1] = ["--project-root", str(workspace)]
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    fetch = sub.add_parser("fetch-model", help="Download and verify the official YOLO26n-seg initializer without training")
    fetch.add_argument("--project-root", type=Path, required=True)
    fetch.add_argument("--out", type=Path, help="Local .pt destination; defaults to SHAPE_TRAIN_PARAMS.initial_model")
    fetch.set_defaults(run=fetch_model)
    from .real_handling import annotate as annotate_handling, export as export_real_handling
    handling = sub.add_parser("annotate-handling", help="Manually annotate object crops and N/H/F sticker boxes; resume saved YAML")
    handling.add_argument("--project-root", type=Path, required=True)
    handling.add_argument("--capture", type=Path, help="Stopped RGB session; default: latest stopped output/datasets/real/handling/capture-*")
    handling.add_argument("--check", action="store_true", help="Verify source and saved annotations without opening a window or writing files")
    handling.set_defaults(run=annotate_handling)
    handling_export = sub.add_parser("export-handling-real", help="Export manually annotated sessions to a new YOLO N/H/F crop dataset; never train")
    handling_export.add_argument("--project-root", type=Path, required=True)
    handling_export.add_argument("--annotations", type=Path, nargs="+", required=True, help="Session handling_annotations.yaml files; each keeps its capture split")
    handling_export.add_argument("--out", type=Path, required=True, help="New immutable dataset directory; existing output is preserved")
    handling_export.set_defaults(run=export_real_handling)
    from .real_annotation import run as annotate_real, finalize as finalize_real
    annotation = sub.add_parser("annotate-real", help="Generate inspectable HSV/contour annotation drafts for a stopped fixed-board capture")
    annotation.add_argument("--project-root", type=Path, required=True)
    annotation.add_argument("--capture", type=Path, required=True)
    annotation.add_argument("--out", type=Path, required=True)
    annotation.set_defaults(run=annotate_real)
    review = sub.add_parser("review-real", help="Apply explicit reviewed class/layout decisions and export complete real annotation frames")
    review.add_argument("--project-root", type=Path, required=True)
    review.add_argument("--annotations", type=Path, required=True)
    review.add_argument("--review", type=Path, required=True)
    review.add_argument("--out", type=Path, required=True)
    review.set_defaults(run=finalize_real)
    real = sub.add_parser("prepare-real", help="Verify reviewed real train frames and register them in accumulated shape data; never train")
    real.add_argument("--project-root", type=Path, required=True)
    real.add_argument("--annotations", type=Path, required=True, help="Reviewed train annotations.yaml; held frames remain excluded")
    real.set_defaults(run=prepare_real)
    photo = sub.add_parser("photometric-preview", help="Inspect image-only illumination changes and digital brightness; never train")
    photo.add_argument("--project-root", type=Path, required=True)
    photo.add_argument("--annotations", type=Path, required=True)
    photo.add_argument("--out", type=Path, required=True, help="New preview directory; existing previews are preserved")
    photo.add_argument("--samples", type=int, default=8)
    photo.add_argument("--seed", type=int, default=20261211)
    photo.set_defaults(run=preview_photometric)
    augmentation = sub.add_parser("augment-preview", help="Check captured originals, preview shape augmentation and optionally package PNGs for annotation")
    augmentation.add_argument("--project-root", type=Path, required=True)
    augmentation.add_argument("--capture", type=Path, required=True, help="Stopped capture session containing capture_manifest.yaml")
    augmentation.add_argument("--out", type=Path, help="New preview directory below output/runs/perception by default")
    augmentation.add_argument("--samples", type=int, default=8)
    augmentation.add_argument("--variants", type=int, default=3)
    augmentation.add_argument("--seed", type=int, default=20261211)
    augmentation.add_argument("--annotation-zip", type=Path, help="New ZIP of original PNGs for a manual annotation task")
    augmentation.add_argument("--reviewed-annotations", type=Path, help="Optional reviewed annotations.yaml to preview polygons with the same affine transform")
    augmentation.set_defaults(run=preview_augmentation)
    configured = sub.add_parser("configured-train", help="Select prepared data and completed weights; train only when requested")
    configured.add_argument("--project-root", type=Path, required=True)
    configured.add_argument("--target", choices=("shape", "handling", "label"), default=TRAIN_TARGET,
                            help=f"shape=B/C/H segmentation; handling=N/H/F crop detection (TRAIN_TARGET={TRAIN_TARGET})")
    configured.add_argument("--config", type=Path, help="YAML overrides; shape defaults in learning.py, handling defaults in learning_label.py")
    configured.add_argument("--data", type=Path,
                            help="Use this immutable data.yaml explicitly; preserves current and bypasses accumulated selection")
    configured.add_argument("--prepare", type=Path, help="Prepare this committed collection before selection")
    configured.add_argument("--prepare-only", action="store_true", help="Prepare/select data without loading a model or training")
    configured.add_argument("--dry-run", action="store_true", help="Resolve and validate inputs; do not train")
    configured.add_argument("--experimental", action="store_true", help="Label15 mixed-data research run; no production best publication")
    configured.add_argument("--threads", type=int, help="Bound CPU intra-op threads")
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
    e.add_argument("--out", type=Path, help="New .onnx output path; default is beside the checkpoint")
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
    v.add_argument("--label-conf", type=float, default=.7,
                   help="handling only: fixed decision threshold for UNKNOWN/misclassification rates")
    v.add_argument("--deployment-conf", type=float, default=.7,
                   help="shape only: fixed mask coverage/empty-board FP threshold; NMS IoU=0.45 as in preview")
    v.set_defaults(run=evaluate)
    selection = sub.add_parser("select-model", help="Select best.pt after independent real test evaluation; never trains")
    selection.add_argument("--project-root", type=Path, required=True)
    selection.add_argument("--target", choices=("shape", "handling"), default="shape")
    selection.add_argument("--evaluation", type=Path, required=True, help="Candidate evaluate YAML")
    selection.add_argument("--baseline-evaluation", type=Path, help="Current best.pt evaluated on identical test data/settings")
    selection.add_argument("--min-map", type=float, required=True, help="Minimum mask AP50-95 (shape) or box AP50-95 (handling)")
    selection.add_argument("--min-coverage", type=float, required=True, help="Minimum correct mask/crop coverage among GT instances")
    selection.add_argument("--max-negative-fp-rate", type=float, required=True, help="Maximum false-positive fraction among empty-board/no-label images")
    selection.set_defaults(run=select_model)
    from .recognition import run as recognize, inference_confidence, MIN_INFERENCE_CONF
    p = sub.add_parser("predict", help="Independent full-RGB Shape + Label15; legacy N/H/F crops remain supported")
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--shape-model", type=Path, required=True, help="Local B/C/H segmentation .pt")
    p.add_argument("--label-model", type=Path, help="Local Label15 or legacy N/H/F detection .pt; absent -> UNKNOWN/model_not_ready")
    p.add_argument("--out", type=Path, required=True,
                   help="New output directory; capture replay returns only saved-observation predictions.yaml")
    p.add_argument("--device", default="cpu")
    p.add_argument("--conf", type=inference_confidence, default=MIN_INFERENCE_CONF,
                   help="Shape detection threshold (default and minimum 0.7)")
    label_conf_help = "Detection threshold (default and minimum: Label15 0.6, legacy N/H/F 0.7)"
    p.add_argument("--label-conf", type=float, help=label_conf_help)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--label-imgsz", type=int, default=640)
    p.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                   help="Optional Shape ROI; bbox/masks return to the full grid and Label15 keeps the full original RGB")
    p.add_argument("--object-id", help="Explicit process object ID for one selected detection")
    p.add_argument("--candidate-roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                   help="Explicit supply-board ROI for independent HSV UNKNOWN candidates; never counted as YOLO objects")
    p.add_argument("--object-detection-index", type=int,
                   help="Detection index explicitly associated with --object-id in this frame")
    p.add_argument("--face", choices=("original_top", "original_bottom"))
    p.add_argument("--capture-context", type=Path, help="Observed capture identity/time/calibration YAML")
    p.add_argument("--observation-ledger", type=Path, help="Fixed YAML path for same-object face observations")
    p.set_defaults(run=recognize)
    from .camera_preview import run as preview_camera, run_capture, CAPTURE_PARAMS
    capture = sub.add_parser("capture", help="Automatically save unlabelled original RGB from an already running camera; no YOLO")
    capture.add_argument("--project-root", type=Path, required=True)
    capture.add_argument("--topic", default="/camera/camera/color/image_raw")
    capture.add_argument("--target", choices=("shape", "handling", "label"), default="shape", help="Dataset purpose; does not load a model or infer labels")
    capture.add_argument("--camera-profile", type=Path, help="Measured profile imported from this unit's CameraInfo")
    capture.add_argument("--acquisition-group", help="Same unchanged scene across camera sessions must share this group")
    capture.add_argument("--view-role", choices=("top", "side", "bottom", "unconfirmed"), default="unconfirmed")
    capture.add_argument("--capture-dir", type=Path, help="Dataset root; default: output/datasets/real/d435 (shape), real/handling (N/H/F)")
    capture.add_argument("--split", choices=("train", "val", "test"), default=CAPTURE_PARAMS["split"])
    capture.add_argument("--interval", type=float, default=CAPTURE_PARAMS["interval"], help="Seconds between automatic save attempts")
    capture.add_argument("--max-images", type=int, default=CAPTURE_PARAMS["max_images"], help="Stop after this many saved PNGs; 0 means unlimited")
    capture.add_argument("--min-change", type=float, default=CAPTURE_PARAMS["min_change"], help="Minimum grayscale MAE against last saved frame [0..255]; 0 disables near-duplicate filtering")
    capture.add_argument("--seconds", type=float, default=CAPTURE_PARAMS["seconds"], help="Duration limit; 0 means unlimited")
    capture.add_argument("--wait-seconds", type=float, default=CAPTURE_PARAMS["wait_seconds"], help="Fail after this long without fresh RGB")
    capture.add_argument("--headless", action="store_true", help="Collect without GUI; Ctrl+C stops")
    capture.add_argument("--check", action="store_true", help="Check configuration only; no ROS connection or file creation")
    capture.set_defaults(run=run_capture)
    preview = sub.add_parser("preview", help="Display recognition on RGB from the existing ROS camera workspace")
    preview.add_argument("--project-root", type=Path, required=True)
    preview.add_argument("--topic", default="/camera/camera/color/image_raw")
    preview.add_argument("--shape-model", type=Path, help="Explicit completed B/C/H candidate; default: fixed best.pt selection")
    preview.add_argument("--diagnostic-checkpoint", action="store_true",
                         help="With explicit --shape-model and --shape-only: inspect an interrupted run without marking training complete")
    label_mode = preview.add_mutually_exclusive_group()
    label_mode.add_argument("--label-model", type=Path, help="Completed Label15 or legacy N/H/F checkpoint")
    label_mode.add_argument("--shape-only", action="store_true",
                            help="Run only B/C/H segmentation; do not select, load or infer a handling model")
    label_preview = preview.add_mutually_exclusive_group()
    label_preview.add_argument("--label-only", action="store_true",
                               help="Inspect N/H/F on one manual object ROI without loading the shape model; R selects ROI")
    label_preview.add_argument("--label15-only", action="store_true",
                               help="Inspect an explicit Label15 --label-model on the full RGB frame without Shape or ROI")
    preview.add_argument("--label-roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                         help="With --label-only: fixed original-pixel object box; otherwise select with the mouse")
    preview.add_argument("--out", type=Path, help="New session directory; default: output/runs/perception/d435-<time>")
    preview.add_argument("--device", default="auto", help="auto selects CUDA when available; cpu or 0 also supported")
    preview.add_argument("--conf", type=inference_confidence, help="Inference threshold >=0.7; default clamps prior selections to 0.7")
    preview.add_argument("--label-conf", type=float, help=label_conf_help)
    preview.add_argument("--imgsz", type=int, help="Default: selected evaluation input size, otherwise 640")
    preview.add_argument("--label-imgsz", type=int, help="Default: selected evaluation input size, otherwise 640")
    preview.add_argument("--seconds", type=float, default=0, help="Stop after this many seconds; 0 keeps window open")
    preview.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                         help="Optional shape inference ROI in original RGB pixels")
    preview.add_argument("--candidate-roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                         help="Explicit supply-board ROI for independent HSV UNKNOWN candidates")
    preview.add_argument("--capture-dir", type=Path,
                         help="Save unannotated raw RGB with C into a new session below this directory")
    preview.add_argument("--capture-split", choices=("train", "val", "test"),
                         help="Fixed intended split for this entire capture session; required with --capture-dir")
    preview.add_argument("--capture-first", action="store_true",
                         help="With --capture-dir: save the first fresh raw RGB once, then continue preview")
    preview.set_defaults(run=preview_camera)
    for p in (t, e, v):
        p.add_argument("--threads", type=int, default=None if p is t else 4)
    return parser.parse_args(arguments)

def main():
    args = parse_args()
    args.run(args)

if __name__ == "__main__":
    main()
