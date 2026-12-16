"""Interactive RGB monitor for the independent NERO Label15 and B/C/H models."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import os
from pathlib import Path
import re
import time

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QImage, QPixmap
from PyQt5.QtWidgets import (QApplication, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
    QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QPushButton,
    QSizePolicy, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from .camera_preview import CAMERA_MODELS, RosRgbStream, connected_cameras, label15_preview_receipt
from .label_stickers import LABEL_CLASSES
from .learning import (class_names, completed_checkpoint, configure_runtime_paths, load_yolo,
                       project_label_pretrain, read_yaml, sha256, training_contract, write_yaml)
from .learning_label import INSPECTION_SIDE_WEIGHTS
from .paths import resource_root
from .recognition import (MIN_INFERENCE_CONF, MIN_LABEL15_CONF, _caption_box, infer_frame,
                          infer_label15_frame, side_preview_candidates)
from .taxonomy import SHAPE_CLASSES

LABEL_GROUP = {name: name.removeprefix("label_")[0] for name in LABEL_CLASSES}
SHAPES = dict(zip(SHAPE_CLASSES, ("직육면체", "원기둥", "육각기둥")))
HANDLING = {"N": "일반", "H": "중량물", "F": "취급주의"}
COLORS = {"label": "#08786F", "shape": "#365BCB", "near": "#08786F", "reference": "#9B5800"}
SOURCES = {"label": "Label", "shape": "Shape", "near": "근접", "reference": "도안"}
VIEWS = {"normal": ("기본 · YOLO 640", 640), "near": ("근접 · YOLO 192", 192),
         "side": ("측면 보완 · YOLO 512 + 도안", 512)}
MAX_AGE = 2.0


def checkpoints(root, target):
    """List finished project runs without loading every .pt into GPU memory."""
    contract = training_contract(target)
    paths = sorted((root / contract["runs"]).glob("*/weights/best.pt"))
    if target == "shape":
        paths = sorted((root / "output/runs/perception/archive").glob("shape-*/weights/best.pt")) + paths
    else:
        paths.sort(key=lambda p: p != root / INSPECTION_SIDE_WEIGHTS)
    found = {}
    for path in paths:
        receipt = path.parent.parent / "training.yaml"
        if not receipt.is_file():
            continue
        record = read_yaml(receipt)
        if (isinstance(record, dict) and record.get("status") == "completed"
                and record.get("class_schema") == contract["schema"]
                and record.get("classes") == contract["classes"] and record.get("best_sha256")):
            found.setdefault(record["best_sha256"], path)
    return list(found.values())


class Detector:
    """One thread owns both models. Only swap them after all requested loads succeed."""
    def __init__(self, device, *, root=None, diagnostic_label=None, weight_edit=None):
        self.device = device
        self.root = root
        self.diagnostic_label = diagnostic_label
        self.weight_edit = weight_edit
        self.loaded = {}

    def _diagnostic_best(self, path):
        """Reuse the interrupted Label15 checkpoint and dataset checks without starting training."""
        run = path.parent.parent
        if (run.parent != self.root / training_contract("label")["runs"]
                or path != run / "weights/best.pt" or path.resolve(strict=True) != path):
            raise ValueError("이 프로젝트의 Label 학습 폴더에서 weights/best.pt를 지정하세요.")
        receipt = run / "training.yaml"
        receipt_hash = sha256(receipt)
        if read_yaml(receipt).get("status") != "interrupted":
            raise ValueError("중단된 학습만 진단할 수 있습니다. 완료한 모델은 일반 목록에서 선택하세요.")
        model, evidence = project_label_pretrain(path, self.root)
        ckpt = model.ckpt
        if (evidence["source_status"] != "interrupted" or evidence["source_receipt_sha256"] != receipt_hash
                or Path(ckpt["train_args"]["save_dir"]) != run
                or ckpt["train_metrics"]["fitness"] != ckpt["best_fitness"]):
            raise ValueError("학습 기록과 best 가중치가 일치하지 않습니다.")
        return model, dict(path=str(path), sha256=evidence["weights_sha256"], diagnostic_only=True,
                           training_status=evidence["source_status"], training_receipt_sha256=receipt_hash,
                           checkpoint_epoch_one_based=evidence["checkpoint_epoch_one_based"])

    def apply(self, paths):
        staged = {}
        for target, path in paths.items():
            if path is None:
                continue
            try:
                edited = target == "label" and path == self.weight_edit
                previous = self.loaded.get(target)
                if previous and previous[0] == path:
                    if not edited or (previous[2]["edit_sha256"] == sha256(path)
                                      and previous[2]["sha256"] == sha256(self.diagnostic_label)):
                        staged[target] = previous
                        continue
                if edited:
                    from .label_wsp import apply_edit

                    digest = sha256(path)
                    edit = read_yaml(path)
                    model, info = self._diagnostic_best(self.diagnostic_label)
                    if digest != sha256(path):
                        raise ValueError("불러오는 동안 WSP 설정이 변경되었습니다.")
                    apply_edit(model, edit, info["sha256"])
                    info.update(weight_edit=str(path), edit_sha256=digest)
                    staged[target] = (path, model, info)
                    continue
                if target == "label" and path == self.diagnostic_label:
                    model, info = self._diagnostic_best(path)
                    staged[target] = (path, model, info)
                    continue
                contract = training_contract(target)
                if target == "label":
                    label15_preview_receipt(path)
                digest = sha256(path)
                completed_checkpoint(path, target=target)
                model = load_yolo(path)
                if (model.task != contract["task"] or class_names(model.names) != contract["classes"]
                        or sha256(path) != digest):
                    raise ValueError("가중치 또는 클래스 불일치")
                staged[target] = (path, model, dict(path=str(path), sha256=digest))
            except Exception as exc:
                raise RuntimeError(f"{target} / {path.parent.parent.name} · {exc}") from exc
        if self.device == "auto":
            import torch
            self.device = "0" if torch.cuda.is_available() else "cpu"
        self.loaded = staged
        return self.device, {k: info for k, (_, _, info) in staged.items()}

    def predict(self, bgr, label_conf, shape_conf, view="normal"):
        label = self.loaded["label"][1] if "label" in self.loaded else None
        size = VIEWS[view][1]
        if "shape" in self.loaded:
            result = infer_frame(bgr, self.loaded["shape"][1], label, device=self.device,
                                 conf=shape_conf, label_conf=label_conf if label is not None else None,
                                 shape_only=label is None, return_masks=True, label_imgsz=size)
        elif label is not None:
            result = infer_label15_frame(bgr, label, device=self.device, confidence=label_conf, imgsz=size)
        else:
            return dict(objects=[], label_detections=[])
        if label is not None and view == "side":
            result["side_preview"] = side_preview_candidates(
                bgr, label, result["label_detections"], device=self.device, confidence=label_conf)
        return result


def overlay(bgr, result, visible):
    """Apply one display filter to both the original-grid overlay and the list."""
    image = bgr.copy()
    rows = []
    for i, obj in enumerate(result["objects"]):
        code = obj["shape_class"]
        if ("shape", code) not in visible:
            continue
        mask = result["shape_masks"][i]
        image[mask] = (.72 * image[mask] + .28 * np.array([255, 140, 60])).astype(np.uint8)
        rows.append(("shape", code, SHAPES[code], obj["shape_confidence"], obj["bbox_source_xyxy"], code))
    for det in result["label_detections"]:
        code = LABEL_GROUP[det["class_name"]]
        if ("label", code) in visible:
            name = HANDLING[code] + (" · 후보" if det["confidence"] < MIN_INFERENCE_CONF else "")
            rows.append(("label", code, name, det["confidence"], det["bbox_source_xyxy"], det["class_name"]))
    for det in result.get("side_preview", {}).get("candidates", []):
        code = LABEL_GROUP[det["class_name"]]
        if ("label", code) not in visible:
            continue
        kind = "near" if "confidence" in det else "reference"
        score = det.get("confidence", det["similarity"])
        name = HANDLING[code]
        if det["conflict"]:
            name += " · 불일치"
        elif kind == "near" and score < MIN_INFERENCE_CONF:
            name += " · 후보"
        rows.append((kind, code, name, score, det["bbox_source_xyxy"], det["class_name"]))
    occupied = []
    for kind, code, _, conf, box, _ in rows:
        color = (255, 153, 69) if kind == "shape" else (194, 232, 47)
        if kind == "reference":
            color = (89, 191, 255)
        x, y, right, bottom = map(int, box)
        cv2.rectangle(image, (x, y), (right, bottom), color, 2, cv2.LINE_AA)
        caption = f"{'Shape ' if kind == 'shape' else ''}{code}  {conf:.0%}"
        if kind == "reference":
            caption = f"{code}  REF {conf:.2f}"
        width = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, .48, 1)[0][0] + 12
        rect = _caption_box((x, y, right, bottom), image.shape, (width, 21), occupied)
        occupied.append(rect)
        x, y = rect[:2]
        cv2.rectangle(image, (x, y), (x+width, y+21), color, -1)
        cv2.putText(image, caption, (x+6, y+15), cv2.FONT_HERSHEY_SIMPLEX, .48,
                    (32, 26, 11), 1, cv2.LINE_AA)
    return image, rows


def row(*widgets, gap=8):
    layout = QHBoxLayout()
    layout.setSpacing(gap)
    for widget in widgets:
        if widget is None:
            layout.addStretch()
        else:
            layout.addWidget(widget)
    return layout


def text(value, role=""):
    item = QLabel(value)
    item.setTextFormat(Qt.PlainText)
    item.setObjectName(role)
    return item


def button(value, action, role=""):
    item = QPushButton(value)
    item.setCursor(Qt.PointingHandCursor)
    item.setObjectName(role)
    item.clicked.connect(action)
    return item


def panel():
    block = QFrame()
    block.setObjectName("card")
    layout = QVBoxLayout(block)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(10)
    return block, layout


class CameraChoice(QDialog):
    """Never open a camera on discovery or on Enter. Require the user's Yes."""
    def __init__(self, devices, parent):
        super().__init__(parent)
        self.setWindowTitle("USB 카메라 확인")
        self.setMinimumWidth(435)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 22)
        layout.setSpacing(14)
        layout.addWidget(text("이 카메라를 연결할까요?", "title"))
        self.combo = QComboBox()
        for name, serial, fw in devices:
            self.combo.addItem(f"{name}   ·   {serial}", (name, serial, fw))
        layout.addWidget(self.combo)
        self.number = text("", "serial")
        self.info = text("", "sub")
        layout.addWidget(self.number)
        layout.addWidget(self.info)
        self.combo.currentIndexChanged.connect(self.describe)
        self.describe()
        deny = button("아니요", self.reject)
        deny.setDefault(True)
        allow = button("예, 연결", self.accept, "primary")
        allow.setAutoDefault(False)
        layout.addLayout(row(None, deny, allow))

    def describe(self):
        name, serial, fw = self.combo.currentData()
        self.number.setText(f"S/N   {serial}")
        self.info.setText(f"{CAMERA_MODELS.get(serial, '새 장치')}    ·    펌웨어 {fw}")


STYLE = """
QWidget {color:#17293e; font-size:14px;}
QWidget#monitor, QDialog {background:#f0f4f8;}
QFrame#card, QFrame#bar {background:white; border:1px solid #d9e2ec; border-radius:12px;}
QFrame#bar {border-radius:0px; border-width:0 0 1px 0;}
QLabel#brand {font-size:20px; font-weight:900; letter-spacing:2px; color:#08786f;}
QLabel#title {font-size:19px; font-weight:700;}
QLabel#heading {font-size:16px; font-weight:700;}
QLabel#serial {font-size:23px; font-weight:700; color:#08786f; padding:12px; background:#def6ee; border-radius:8px;}
QLabel#sub {color:#556a80; font-size:13px;}
QLabel#hint {color:#586f85; font-size:12px;}
QLabel#alert {color:#af4219; background:#ffeddd; padding:8px; border-radius:6px;}
QLabel#screen {background:#0f1b29; color:#cedceb; font-size:16px; border-radius:8px;}
QLabel#badge {color:#08736b; background:#e2f6f2; padding:5px 10px; border-radius:6px; font-weight:600;}
QPushButton, QComboBox, QDoubleSpinBox {background:#fff; border:1px solid #c8d5e2; border-radius:7px; min-height:30px; padding:2px 11px; font-weight:500;}
QPushButton:hover, QComboBox:hover {background:#edf3fa; border-color:#8097b0;}
QPushButton:disabled, QDoubleSpinBox:disabled {background:#f1f4f8; color:#94a3b8;}
QPushButton#primary {background:#08786f; border-color:#08786f; color:white; font-weight:bold; padding:3px 17px;}
QPushButton#primary:hover {background:#08635d;}
QPushButton#primary:disabled {background:#668d92;}
QPushButton#small {padding:1px 7px; min-height:23px; border:none; color:#52667d; font-size:12px;}
QPushButton[labelClass="true"] {min-height:25px; padding:1px 3px; color:#8090a1; font-size:13px;}
QPushButton[labelClass="true"]:checked {background:#e3f7f3; border-color:#a9dcd4; color:#086e66; font-weight:600;}
QPushButton#shape:checked {background:#edf1ff; border-color:#c0cdf8; color:#3154b5;}
QPushButton[labelClass="true"]:hover {border-color:#08786f;}
QComboBox {padding:1px 8px; min-height:31px;}
QComboBox QAbstractItemView {background:white; selection-background-color:#d4eee9; selection-color:#152538;}
QDoubleSpinBox {padding:1px 5px; min-height:28px;}
QTreeWidget {border:0; background:white; outline:none; alternate-background-color:#f6f9fc;}
QTreeWidget::item {height:31px; padding:0 2px;}
QTreeWidget::item:selected {background:#e6f0fa; color:#17293e;}
QHeaderView::section {background:#eff4f8; border:0; padding:5px; color:#52687e; font-size:12px; font-weight:600;}
"""


class Monitor(QWidget):
    def __init__(self, root, device, *, diagnostic_label=None, label_view="normal", weight_edit=None):
        super().__init__()
        self.root = root
        self.setObjectName("monitor")
        self.setWindowTitle("NERO  ·  Label / Shape 비전 모니터")
        self.resize(1230, 816)
        self.setMinimumSize(950, 680)
        self.diagnostic_label = diagnostic_label.resolve(strict=True) if diagnostic_label else None
        self.weight_edit = weight_edit.resolve(strict=True) if weight_edit else None
        self.detector = Detector(device, root=root, diagnostic_label=self.diagnostic_label,
                                 weight_edit=self.weight_edit)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nero-inference")
        self.discovery = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nero-usb")
        self.job = self.scan = self.closing = self.stream = None
        self.photo = self.result = self.pixmap = None
        self.source = self.camera = None
        self.generation = self.sequence = 0
        self.loaded = self.blocked = False
        self.models, self.thresholds, self.filters = {}, {}, {}
        self._build()
        self.label_view.setCurrentIndex(self.label_view.findData(label_view))
        self.refresh()
        self.last_usb = ()
        self.bus = QTimer(self)
        self.bus.timeout.connect(self.watch_usb)
        self.bus.start(1500)
        self.clock = QTimer(self)
        self.clock.timeout.connect(self.tick)
        self.clock.start(20)

    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        bar = QFrame()
        bar.setObjectName("bar")
        self.connect_btn = button("카메라 연결", self.toggle_camera, "primary")
        self.open_btn = button("이미지 열기", self.open_photo)
        self.save_btn = button("화면 저장", self.save)
        self.save_btn.setEnabled(False)
        header = row(text("NERO", "brand"), text("   /   ", "sub"), text("비전 모니터", "title"),
                     None, self.save_btn, self.open_btn, self.connect_btn, gap=10)
        header.setContentsMargins(22, 12, 22, 12)
        bar.setLayout(header)
        outer.addWidget(bar)
        body = QHBoxLayout()
        body.setContentsMargins(18, 16, 18, 16)
        body.setSpacing(16)
        outer.addLayout(body, 1)

        preview, left = panel()
        self.mode = text("대기", "badge")
        self.source_name = text("RGB 카메라", "heading")
        self.stats = text("", "sub")
        left.addLayout(row(self.mode, self.source_name, None, self.stats))
        self.screen = text("", "screen")
        self.screen.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.screen.setAlignment(Qt.AlignCenter)
        left.addWidget(self.screen, 1)
        self.details = text("", "sub")
        self.compute = text("", "sub")
        left.addLayout(row(self.details, None, self.compute))
        self.alert = text("", "alert")
        self.alert.setWordWrap(True)
        self.alert.hide()
        left.addWidget(self.alert)
        body.addWidget(preview, 1)
        sidebar = QVBoxLayout()
        sidebar.setSpacing(12)
        body.addLayout(sidebar)
        settings, controls = panel()
        settings.setFixedWidth(362)
        sidebar.addWidget(settings)
        self.model_status = text("불러오는 중", "sub")
        controls.addLayout(row(text("모델 설정", "heading"), None, self.model_status,
                               button("새로고침", self.refresh, "small")))
        for target, threshold, classes in (("label", MIN_LABEL15_CONF, HANDLING),
                                           ("shape", MIN_INFERENCE_CONF, SHAPES)):
            title = text(f"{target.title()}   ·   {len(classes)}종")
            title.setStyleSheet(f"font-weight:700;color:{COLORS[target]}")
            spinner = self.thresholds[target] = QDoubleSpinBox()
            spinner.setRange(threshold, 1.)
            spinner.setDecimals(2)
            spinner.setValue(threshold)
            spinner.setSingleStep(.05)
            spinner.setKeyboardTracking(False)
            spinner.valueChanged.connect(self.reconfigure)
            toggle = button("전체 전환", lambda _, kind=target: self.toggle_classes(kind), "small")
            controls.addLayout(row(title, None, toggle, text("Conf", "hint"), spinner))
            box = self.models[target] = QComboBox()
            box.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            box.currentIndexChanged.connect(self.reconfigure)
            controls.addWidget(box)
            if target == "label":
                self.label_view = QComboBox()
                for view, (caption, _) in VIEWS.items():
                    self.label_view.addItem(caption, view)
                self.label_view.setToolTip("측면 보완은 원본 도안 15종을 대조하고 큰 라벨을 192로 다시 확인합니다.")
                self.label_view.currentIndexChanged.connect(self.reconfigure)
                controls.addWidget(self.label_view)
            grid = QGridLayout()
            grid.setSpacing(5)
            for i, (code, description) in enumerate(classes.items()):
                name = f"{code}  {description}"
                # H means Heavy for Label and hexagonal prism for Shape.
                chip = self.filters[target, code] = button(name, self.draw, target)
                chip.setProperty("labelClass", True)
                chip.setCheckable(True)
                chip.setChecked(True)
                chip.setToolTip(f"{target.title()}  {name} 표시")
                grid.addWidget(chip, 0, i)
            controls.addLayout(grid)
        results, right = panel()
        sidebar.addWidget(results, 1)
        self.counts = text("", "sub")
        right.addLayout(row(text("현재 탐지", "heading"), None, self.counts))
        self.table = QTreeWidget()
        self.table.setHeaderLabels(["출처", "클래스", "분류", "점수"])
        self.table.setRootIsDecorated(False)
        self.table.setAlternatingRowColors(True)
        self.table.setMinimumHeight(80)
        self.table.setFocusPolicy(Qt.NoFocus)
        self.table.header().setStretchLastSection(False)
        for col, width in ((0, 66), (1, 60), (3, 70)):
            self.table.header().resizeSection(col, width)
            self.table.header().setSectionResizeMode(col, QHeaderView.Fixed)
        self.table.header().setSectionResizeMode(2, QHeaderView.Stretch)
        right.addWidget(self.table)
        right.addWidget(text("후보는 0.70 미만  ·  도안은 유사도입니다.", "hint"))

    def refresh(self):
        for key, combo in self.models.items():
            selected, first = combo.currentData(), combo.count() == 0
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("사용 안 함", None)
            if key == "label" and self.diagnostic_label:
                if self.weight_edit:
                    combo.addItem("WSP 진단  ·  측면 보정", self.weight_edit)
                    combo.setItemData(1, str(self.weight_edit), Qt.ToolTipRole)
                combo.addItem("진단용 best  ·  중단된 학습", self.diagnostic_label)
                combo.setItemData(combo.count()-1, str(self.diagnostic_label), Qt.ToolTipRole)
            for path in checkpoints(self.root, key):
                name = path.parent.parent.name
                if path.parent.parent.parent.name == "archive":
                    name = "train-5   ·   보관 모델" if name.startswith("shape-train5-") else name
                combo.addItem(name, path)
                combo.setItemData(combo.count()-1, str(path), Qt.ToolTipRole)
            # Path is a Python object in QVariant. Compare values, not object identity.
            idx = next((i for i in range(combo.count()) if combo.itemData(i) == selected), 0)
            combo.setCurrentIndex(1 if first and combo.count() > 1 else idx)
            combo.blockSignals(False)
        self.reconfigure()

    def toggle_classes(self, target):
        buttons = [btn for (kind, _), btn in self.filters.items() if kind == target]
        value = not all(btn.isChecked() for btn in buttons)
        for btn in buttons:
            btn.setChecked(value)
        self.draw()

    def clear_frame(self, message):
        self.result = self.pixmap = None
        self.screen.setText(message)
        self.table.clear()
        self.counts.setText("—")
        self.stats.clear()
        self.details.clear()
        self.save_btn.setEnabled(False)

    def reconfigure(self):
        self.generation += 1
        self.loaded = self.blocked = False
        self.sequence = 0
        self.alert.hide()
        selected = self.models["label"].currentData()
        diagnostic = selected is not None and selected in (self.diagnostic_label, self.weight_edit)
        self.title = "NERO  ·  Label / Shape 비전 모니터"
        if self.label_view.currentData() == "side" and self.models["label"].currentData():
            self.title += "  ·  측면 보완"
        kind = "WSP" if selected == self.weight_edit else "best"
        self.setWindowTitle(self.title + (f"  ·  {kind} 진단" if diagnostic else ""))
        self.model_status.setText("진단 모델 확인 중…" if diagnostic else "적용 중…")
        self.compute.clear()
        self.clear_frame("모델을 준비하고 있습니다")
        self.label_view.setEnabled(self.models["label"].currentData() is not None)
        for key, combo in self.models.items():
            combo.setToolTip(str(combo.currentData() or "사용 안 함"))
            self.thresholds[key].setEnabled(combo.currentData() is not None)

    def report(self, message):
        self.alert.setText(str(message)[:240])
        self.alert.setToolTip(str(message))
        self.alert.show()

    def open_photo(self):
        path, _ = QFileDialog.getOpenFileName(self, "RGB 이미지 열기", str(self.root),
                                               "이미지 (*.png *.jpg *.jpeg *.bmp *.webp)")
        if path:
            self.show_photo(Path(path))

    def show_photo(self, path):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            self.report(f"읽을 수 없는 이미지입니다. {path}")
            return
        self.stop_camera()
        self.alert.hide()
        self.photo = image
        self.source = {"image": str(path.resolve())}
        self.source_name.setText(path.name if len(path.name) < 35 else path.name[:15]+"…"+path.name[-16:])
        self.source_name.setToolTip(str(path))
        self.mode.setText("저장 이미지")
        self.clear_frame("이미지 분석 중…")

    def watch_usb(self):
        # sysfs is only a hotplug trigger. USB descriptor serials are not SDK serials.
        if self.photo is not None or self.stream or self.scan or self.closing or QApplication.activeModalWidget():
            return
        current = []
        for product in Path("/sys/bus/usb/devices").glob("*/product"):
            try:
                if "realsense" in product.read_text().lower():
                    current.append((product.parent.name, product.with_name("devnum").read_text()))
            except OSError:
                continue
        current = tuple(sorted(current))
        if current and set(current) - set(self.last_usb):
            self.toggle_camera()
        self.last_usb = current

    def toggle_camera(self):
        if self.stream:
            self.stop_camera()
            return
        if self.scan is None and self.closing is None:
            self.connect_btn.setEnabled(False)
            self.connect_btn.setText("USB 검색 중…")
            self.scan = self.discovery.submit(connected_cameras)

    def choose_camera(self):
        scan, self.scan = self.scan, None
        self.connect_btn.setEnabled(True)
        self.connect_btn.setText("카메라 연결")
        try:
            devices = scan.result()
            if not devices:
                self.report("연결된 RealSense가 없습니다. USB를 확인하고 카메라 연결을 다시 눌러 주세요.")
                return
            dialog = CameraChoice(devices, self)
            if dialog.exec_() != QDialog.Accepted:
                return
            name, serial, _ = dialog.combo.currentData()
            device_type = re.escape(name.split()[-1].lower()) + "$"
            self.start_camera(serial, device_type)
        except Exception as exc:
            self.report(f"카메라 연결 실패 · {exc}")

    def start_camera(self, serial, device_type):
        self.session = (self.root / "output/runs/perception" /
                        datetime.now().strftime("monitor-%Y%m%d-%H%M%S-%f"))
        self.session.mkdir(parents=True, exist_ok=False)
        launcher = self.root / "src/robot1/scripts/run-shape-camera.sh"
        with (self.session / "launcher.log").open("xb") as log:
            self.stream = RosRgbStream(None, self.session / "ros_log", stderr=log,
                                       monitor=(launcher, serial, device_type))
        self.wait_for_rgb(serial)

    def follow_session(self, session):
        """Subscribe only to the publisher already confirmed by the camera owner's dialog."""
        session = session.resolve(strict=True)
        if session.parent != self.root / "output/runs/perception" or not session.name.startswith("monitor-"):
            raise ValueError("비전 모니터에서 이미 연결한 카메라 세션을 지정하세요.")
        receipt = session / "camera.yaml"
        info = read_yaml(receipt)
        if not info.get("serial_number") or not info.get("publisher_gid") or not info.get("topic"):
            raise ValueError("카메라 시리얼과 RGB 발행자 확인 기록이 필요합니다.")
        self.session = session
        self.stream = RosRgbStream(info["topic"], session / "ros_log", verified_camera=receipt)
        self.wait_for_rgb(info["serial_number"])

    def wait_for_rgb(self, serial):
        self.serial = serial
        self.connected_at = time.monotonic()
        self.photo = self.camera = None
        self.generation += 1
        self.sequence = 0
        self.source = None
        self.alert.hide()
        self.mode.setText("연결 중")
        self.source_name.setText(f"S/N   {serial}")
        self.source_name.setToolTip(str(self.session))
        self.connect_btn.setText("연결 해제")
        self.clear_frame("선택한 카메라와 RGB 발행 장치를 확인하고 있습니다")

    def stop_camera(self):
        self.generation += 1
        self.photo = self.source = self.camera = None
        self.sequence = 0
        self.mode.setText("대기")
        self.source_name.setText("RGB 카메라")
        self.source_name.setToolTip("")
        self.clear_frame("카메라를 연결하거나 이미지를 열어 주세요")
        if self.stream:
            self.connect_btn.setText("연결 해제 중…")
            self.connect_btn.setEnabled(False)
            self.closing = self.discovery.submit(self.stream.close)
            self.stream = None


    def tick(self):
        if self.closing and self.closing.done():
            try:
                self.closing.result()
            except Exception as exc:
                self.report(f"카메라 종료 확인 실패 · {exc}")
            self.closing = None
            self.connect_btn.setText("카메라 연결")
            self.connect_btn.setEnabled(True)
        if self.scan and self.scan.done() and not QApplication.activeModalWidget():
            self.choose_camera()
            return
        now = time.monotonic()
        frame = None
        if self.stream:
            frame, error = self.stream.latest()
            if not self.stream.monitor and now - (frame[2] if frame else self.connected_at) > 8.:
                self.stop_camera()
                self.report("확인한 발행자의 RGB가 도착하지 않습니다. 원래 카메라 창의 연결을 확인하세요.")
                return
            if error or self.stream.process.poll() is not None:
                self.stop_camera()
                self.report(f"카메라가 종료됐습니다. 시리얼과 USB 연결을 확인하세요.\n{self.session}/launcher.log")
                return
            if frame and self.camera is None:
                try:
                    info = read_yaml(self.session / "camera.yaml")
                    if info["serial_number"] != self.serial:
                        raise ValueError("확인한 시리얼과 RGB 발행 장치의 시리얼이 다릅니다.")
                    self.camera = info
                    prefix = "" if self.stream.monitor else "구독 전용   ·   "
                    self.source_name.setText(f"{prefix}{info['device_name']}   ·   {self.serial}")
                    self.rate_start, self.nframes, self.fps = now, 0, 0.
                except Exception as exc:
                    self.stop_camera()
                    self.report(exc)
                    return
            if self.result is not None and now - self.result[0][2] > MAX_AGE:
                self.mode.setText("신호 지연")
                self.clear_frame("새 RGB 프레임을 기다리고 있습니다")
            if frame and now - frame[2] > MAX_AGE:
                self.mode.setText("신호 지연")
                frame = None
        elif self.photo is not None:
            frame = (1, self.photo, None)
        if self.job:
            future, generation, processed = self.job
            if not future.done():
                return
            self.job = None
            if generation != self.generation:
                return
            try:
                value = future.result()
                if processed is None:
                    device, self.active = value
                    self.loaded = True
                    self.model_status.setText(f"{len(self.active)}개 적용" if self.active else "원본 보기")
                    epoch = self.active.get("label", {}).get("checkpoint_epoch_one_based")
                    if epoch is not None:
                        kind = "WSP" if self.active["label"].get("weight_edit") else "best"
                        self.model_status.setText(f"{kind} 진단 · {epoch} epoch")
                        self.setWindowTitle(f"{self.title}  ·  {kind} 진단 {epoch} epoch")
                    self.compute.setText("CPU" if device == "cpu" else f"GPU {device}")
                    if not self.stream and self.photo is None:
                        self.clear_frame("카메라를 연결하거나 이미지를 열어 주세요")
                elif processed[2] is None or now - processed[2] <= MAX_AGE:
                    if processed[2] is not None:
                        self.mode.setText("실시간")
                        self.nframes += 1
                        if now - self.rate_start >= 1.:
                            self.fps = self.nframes / (now - self.rate_start)
                            self.rate_start, self.nframes = now, 0
                        self.source = dict(camera=self.camera, frame=processed[0], frame_id=processed[5],
                                           sec=processed[3], nanosec=processed[4])
                        self.stats.setText(f"{self.fps:.1f} FPS    ·    {(now-processed[2])*1000:.0f} ms")
                    self.result = processed, value
                    self.draw()
                else:
                    self.mode.setText("신호 지연")
                    self.clear_frame("새 RGB 프레임을 기다리고 있습니다")
            except Exception as exc:
                self.blocked = True
                self.model_status.setText("오류")
                self.clear_frame("모델을 선택한 뒤 새로고침해 주세요")
                self.report(exc)
                return
        if self.blocked:
            return
        if not self.loaded:
            paths = {k: v.currentData() for k, v in self.models.items()}
            self.job = self.worker.submit(self.detector.apply, paths), self.generation, None
        elif frame and frame[0] != self.sequence:
            self.sequence = frame[0]
            self.job = (self.worker.submit(self.detector.predict, frame[1],
                                           self.thresholds["label"].value(), self.thresholds["shape"].value(),
                                           self.label_view.currentData()),
                        self.generation, frame)

    def draw(self):
        if self.result is None:
            return
        frame, result = self.result
        if frame[2] is not None and time.monotonic() - frame[2] > MAX_AGE:
            self.clear_frame("새 RGB 프레임을 기다리고 있습니다")
            return
        visible = {c for c, btn in self.filters.items() if btn.isChecked()}
        self.image, self.rows = overlay(frame[1], result, visible)
        h, w, _ = self.image.shape
        self.pixmap = QPixmap.fromImage(QImage(self.image.data, w, h, self.image.strides[0],
                                               QImage.Format_BGR888).copy())
        self.fit()
        self.table.setUpdatesEnabled(False)
        self.table.clear()
        for kind, code, name, conf, box, _ in self.rows:
            score = f"{conf:.3f}" if kind == "reference" else f"{conf:.1%}"
            item = QTreeWidgetItem([SOURCES[kind], code, name, score])
            item.setForeground(0, QColor(COLORS[kind]))
            item.setTextAlignment(3, Qt.AlignCenter)
            self.table.addTopLevelItem(item)
            for col in range(4):
                item.setToolTip(col, f"{SOURCES[kind]}   {code}    ·    RGB xyxy    " +
                                ", ".join(str(round(v)) for v in box))
        self.table.setUpdatesEnabled(True)
        labels = sum(r[0] in ("label", "near") for r in self.rows)
        refs = sum(r[0] == "reference" for r in self.rows)
        side = result.get("side_preview", {})
        total = len(result["objects"])+len(result.get("label_detections", []))+len(side.get("candidates", []))
        self.counts.setText(f"Label {labels}    Shape {len(self.rows)-labels-refs}" + (f"    도안 {refs}" if refs else ""))
        caption = f"{w} × {h}   ·   RGB    /    "
        if not self.active:
            caption += "모델 꺼짐"
        elif not total:
            caption += "검출 없음"
        else:
            caption += f"전체 {total}개 중 {len(self.rows)}개 표시"
        if side:
            caption += "   ·   Label " + ("512 + 192" if side["close_pass"] else "512")
        self.details.setText(caption)
        self.save_btn.setEnabled(True)

    def fit(self):
        if self.pixmap:
            self.screen.setPixmap(self.pixmap.scaled(self.screen.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()

    def save(self):
        if self.result is None:
            return
        frame = self.result[0]
        if frame[2] is not None and time.monotonic()-frame[2] > MAX_AGE:
            self.clear_frame("새 RGB 프레임을 기다리고 있습니다")
            return
        destination = self.root / "output/runs/perception" / datetime.now().strftime("monitor-frame-%Y%m%d-%H%M%S-%f")
        try:
            destination.mkdir(parents=True, exist_ok=False)
            if not cv2.imwrite(str(destination / "rgb.png"), frame[1]):
                raise OSError(f"원본 저장 실패 · {destination}")
            if not cv2.imwrite(str(destination / "annotated.png"), self.image):
                raise OSError(f"이미지 저장 실패 · {destination}")
            write_yaml(destination / "detections.yaml", dict(
                source=self.source, models=self.active, ownership="not_evaluated_in_monitor",
                label_view=self.label_view.currentData() if "label" in self.active else None,
                side_preview=self.result[1].get("side_preview"),
                thresholds={k: item.value() for k, item in self.thresholds.items()},
                visible_classes={target: [code for (kind, code), btn in self.filters.items()
                                          if kind == target and btn.isChecked()] for target in self.models},
                detections=[dict(model="label" if kind == "near" else kind, source=kind,
                                 code=code, class_name=raw, description=name, bbox_xyxy=box,
                                 **({"similarity": conf} if kind == "reference" else {"confidence": conf}))
                            for kind, code, name, conf, box, raw in self.rows]))
            self.save_btn.setText("저장 완료")
            self.save_btn.setToolTip(str(destination))
            QTimer.singleShot(1600, lambda: self.save_btn.setText("화면 저장"))
        except Exception as exc:
            self.report(exc)

    def closeEvent(self, event):
        self.clock.stop()
        self.bus.stop()
        self.stop_camera()
        self.worker.shutdown(wait=False, cancel_futures=True)
        # Do not cancel the teardown queued by stop_camera.
        self.discovery.shutdown(wait=False)
        super().closeEvent(event)


def application():
    # QWidget/QPixmap only need raster painting. Loading Mesa's LLVM via XCB/GLX
    # before Triton's bundled LLVM can crash the process during model loading.
    os.environ["QT_XCB_GL_INTEGRATION"] = "none"
    # The OpenCV wheel exports its own Qt plugins. PyQt5 must use the system Qt build.
    for key in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
        if "/cv2/qt/" in os.environ.get(key, ""):
            os.environ.pop(key)
    app = QApplication.instance() or QApplication(["NERO"])
    app.setStyle("Fusion")
    app.setFont(QFont("Noto Sans CJK KR", 10))
    app.setStyleSheet(STYLE)
    return app


def main(argv=None):
    parser = argparse.ArgumentParser(description="NERO Label15 / Shape live detection monitor")
    parser.add_argument("--project-root", type=Path, default=resource_root())
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--image", type=Path, help="Open an RGB image instead of waiting for USB")
    source.add_argument("--follow-session", type=Path,
                        help="Subscribe to the confirmed RGB publisher of an active monitor session")
    parser.add_argument("--diagnostic-label-model", type=Path, metavar="BEST_PT",
                        help="Preview an interrupted experimental Label15 run's weights/best.pt for this session")
    parser.add_argument("--weight-edit", type=Path, metavar="YAML",
                        help="Add an explicit Label15 WSP candidate alongside its diagnostic best")
    parser.add_argument("--label-view", choices=VIEWS, default="normal",
                        help="Use the standard, close-up or reference-assisted label preview")
    parser.add_argument("--device", default="auto", help="auto, cpu or a CUDA index")
    args = parser.parse_args(argv)
    if args.weight_edit and (not args.diagnostic_label_model or args.weight_edit.suffix != ".yaml"):
        parser.error("--weight-edit requires a YAML file and --diagnostic-label-model")
    root = args.project_root.resolve(strict=True)
    configure_runtime_paths(root)
    app = application()
    monitor = Monitor(root, args.device, diagnostic_label=args.diagnostic_label_model,
                      weight_edit=args.weight_edit, label_view=args.label_view)
    area = app.primaryScreen().availableGeometry()
    monitor.resize(min(1230, area.width()-36), min(816, area.height()-50))
    if args.image:
        monitor.show_photo(args.image)
    elif args.follow_session:
        monitor.follow_session(args.follow_session)
    monitor.show()
    return app.exec_()

