"""Label 15종 full-RGB 검출. --dry-run은 검사만, dataset 하위 명령은 데이터 구축.

Label15 검사대 측면 연구 학습은 프로젝트 완료 가중치로 미세조정한다.
기존 기본 사전학습은 YOLO26n 무작위 초기화로 유지한다.
실측 K·독립 실물 평가가 없는 연구 학습은 --experimental로 구분한다.
기존 실물 crop: prepare-real → --target handling --real-data --dry-run
기존 N/H/F crop은 --target handling 및 prepare-real 경로로 보존한다.
공통 학습 실행·완료 검사는 learning.py를 재사용한다. --dry-run은 학습하지 않는다.
"""

# ==================== 사용자 라벨 학습 설정 ====================
AUTO_UPDATE_BEST = True

# 측면 카메라로 생성한 inspection_side 학습 장면이 있는 --experimental 입력 전용.
# 기존 실행의 optimizer와 epoch를 이어받지 않는다. YAML과 CLI 명시값이 우선한다.
INSPECTION_SIDE_WEIGHTS = "output/runs/label/train-wsl-label15-l1/weights/best.pt"

# Label15 전용 항목. 학습 길이, 배치, 캐시, 최적화와 증강은 Shape 설정을 따른다.
LABEL_TRAIN_PARAMS = {
    "task": "detect",
    "model": "yolo26n.yaml",
    "model_family": "yolo26n",
    "initialization_mode": "scratch",
    "pretrained": False,
    "initial_model": None,
    "initial_architecture": "yolo26n.yaml",
    "distill_model": None,
    "dfl": 1.5,  # YOLO26 reg_max=1에서 박스 경계 거리 L1에 곱하는 가중치
    "data": "output/datasets/label_current/data.yaml",
    "project": "output/runs/label",
}

# 형상 learning.py의 TRAIN_PARAMS/SHAPE_TRAIN_PARAMS와 독립된 N/H/F 기본값.
# epochs/batch/imgsz/device/optimizer/lr0/증강 등을 아래에서 변경한다.
# CLI key=value, --data 및 --config YAML이 이 기본값을 덮어쓴다.
# task=detect, classes=N/H/F. UNKNOWN은 학습 클래스가 아니다.
# 자동 모델 선택: 정상 완료 N/H/F → 없으면 initial_model 호환 가중치 초기화.
# train/val 분리·실패 run 보존·JSON 금지·완료 best 검사 엔진은 공유한다.
TRAIN_PARAMS = {
    'model': 'output/runs/handling/best.pt',
    'initial_model': 'output/runs/mujoco/train_16e640/weights/best.pt',
    'data': 'output/datasets/handling_current/data.yaml',
    'project': 'output/runs/handling',
    'name': 'train',
    'epochs': 500,
    'time': None,
    'patience': 100,
    'batch': -1,
    'imgsz': 640,
    'device': 'cuda',
    'workers': 0,
    'cache': 'ram',
    'fraction': 1.0,
    'seed': 20261205,
    'deterministic': True,
    'verbose': True,
    'pretrained': True,
    'cls_remap': True,
    'freeze': None,
    'amp': False,
    'compile': False,
    'channels_last': None,
    'multi_scale': 0.0,
    'profile': False,
    'quantize': None,
    'distill_model': None,
    'dis': 6.0,
    'optimizer': 'auto',
    'lr0': 0.01,
    'lrf': 0.01,
    'momentum': 0.937,
    'weight_decay': 0.0005,
    'cos_lr': False,
    'warmup_epochs': 3.0,
    'warmup_momentum': 0.8,
    'warmup_bias_lr': 0.1,
    'nbs': 64,
    'box': 7.5,
    'cls': 0.5,
    'cls_pw': 0.0,
    'dfl': 1.5,
    'hsv_h': 0.015,
    'hsv_s': 0.7,
    'hsv_v': 0.4,
    'degrees': 0.0,
    'translate': 0.0,
    'scale': 0.0,
    'shear': 0.0,
    'perspective': 0.0,
    'flipud': 0.0,
    'fliplr': 0.0,
    'bgr': 0.0,
    'mosaic': 0.0,
    'close_mosaic': 10,
    'mixup': 0.0,
    'cutmix': 0.0,
    'copy_paste': 0.0,
    'copy_paste_mode': 'flip',
    'augmentations': None,
    'rect': False,
    'conf': None,
    'iou': None,
    'max_det': 300,
    'nms': None,
    'tile': False,
    'agnostic_nms': False,
    'augment': False,
    'plots': True,
    'visualize': True,
    'show_labels': True,
    'show_conf': True,
    'save_txt': False,
    'save_conf': False,
    'save_period': -1,
    'task': 'detect',
    'mode': 'train',
    'single_cls': False,
    'classes': None,
    'split': 'val',
    'resume': False,
    'exist_ok': False,
    'save': True,
    'val': True,
    'save_json': False,
    'initial_architecture': 'yolo11n.yaml',
}
# =============================================================

import argparse
from pathlib import Path
import sys

if not __package__:
    # Direct file execution/F5 works without a ROS overlay or a sys.path change.
    import importlib.util
    package_dir = Path(__file__).resolve().parent
    package_init = package_dir / "__init__.py"
    package = sys.modules.get("robot1")
    if package is not None:
        if not getattr(package, "__file__", None) or Path(package.__file__).resolve() != package_init:
            raise RuntimeError("A different robot1 package is already loaded; start a fresh Python process")
    else:
        spec = importlib.util.spec_from_file_location("robot1", package_init,
                                                    submodule_search_locations=[str(package_dir)])
        package = importlib.util.module_from_spec(spec)
        sys.modules["robot1"] = package
        spec.loader.exec_module(package)
    __package__ = "robot1"
    # The shared engine must use the settings of this executing file.
    sys.modules["robot1.learning_label"] = sys.modules[__name__]


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    root = Path(__file__).resolve().parents[3]
    if arguments and arguments[0] == "gui":
        from .label_gui import main as show_monitor
        return show_monitor(arguments[1:])
    if arguments and arguments[0] == "wsp":
        from .label_wsp import main as edit_classifier
        return edit_classifier(arguments[1:], root)
    if arguments and arguments[0] == "dataset":
        from .label_data import main as dataset_main
        dataset_main(arguments[1:])
        return
    if arguments and arguments[0] == "prepare-real":
        from .real_handling import prepare
        parser = argparse.ArgumentParser(description="Prepare annotated real N/H/F sessions for learning_label.py --real-data; never train")
        parser.add_argument("--project-root", type=Path, default=root)
        parser.add_argument("--annotations", type=Path, nargs="+", help="Default: all manually annotated real/handling capture sessions")
        parser.add_argument("--out", type=Path, help="New immutable dataset directory; default: prepared/real-handling-<time>")
        prepare(parser.parse_args(arguments[1:]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("label", "handling"), default="label",
                        help="label=15-class full RGB; handling=legacy N/H/F object crops")
    parser.add_argument("--project-root", type=Path, default=root)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--data", type=Path, help="Explicit YOLO data.yaml for the selected target")
    selection.add_argument("--real-data", action="store_true", help="Use the real_handling_current prepared by prepare-real")
    parser.add_argument("--config", type=Path, help="Optional label training overrides in YAML")
    parser.add_argument("--prepare", type=Path, help="Prepare a committed simulation collection before label training")
    parser.add_argument("--prepare-only", action="store_true", help="Prepare accumulated synthetic label inputs, never train")
    parser.add_argument("--dry-run", action="store_true", help="Validate data and initialization settings; never train")
    parser.add_argument("--experimental", action="store_true",
                        help="Research run. Inspection-side train frames select project fine-tuning by default. No best publication.")
    parser.add_argument("--threads", type=int, help="Bound CPU intra-op threads for this run")
    parser.add_argument("overrides", nargs="*", help="key=value overrides for the selected target's training settings")
    args = parser.parse_args(arguments)
    args.project_root = args.project_root.expanduser().resolve(strict=True)
    if args.real_data:
        if args.target != "handling":
            parser.error("--real-data is the legacy crop export; select --target handling. Label15 uses dataset merge")
        if args.prepare is not None or args.prepare_only:
            parser.error("--real-data cannot be combined with simulation --prepare/--prepare-only")
        from .real_handling import verify_export
        args.data = verify_export(args.project_root / "output/datasets/real_handling_current/data.yaml")
    from .learning import configured_train
    configured_train(args)


if __name__ == "__main__":
    main()
