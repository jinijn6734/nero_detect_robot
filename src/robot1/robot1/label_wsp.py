"""Gradient-free Label15 classifier edit for the side camera, restricted to preview.

Adaptation of arXiv:2611.29882, section 4.2, equations 7–8. The project uses
one-to-many classification and NMS. Keep the box tower and all other layers fixed.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import random

import cv2
import numpy as np

from .label_stickers import LABEL_CLASSES
from .learning import (class_names, configure_runtime_paths, project_label_pretrain,
                       read_yaml, sha256, training_contract, ultralytics_runtime, write_yaml)

SCHEMA = "robot1-label15-wsp-cv3-v1"
# Limit the 8-pixel stride correction to retain small prints on the real camera.
GAINS = (.2, .65, 1.)
RIDGE = 5.


def camera_subset(row):
    """Within a single synthetic acquisition only. These are all train images."""
    asset = row["conditions"]["asset"]
    if not asset:
        return "calibrate" if row["scene_id"] % 2 == 0 else "compare"
    if asset in ("C1", "C2", "B1", "B2", "H2"):
        return "calibrate"
    return "choose" if asset in ("C3", "B3") else "compare"


def _layers(model):
    import torch

    head = model.model.model[-1]
    if (model.task != "detect" or class_names(model.names) != list(LABEL_CLASSES)
            or model.predictor is not None or head.end2end or head.xyxy
            or head.stride.tolist() != [8., 16., 32.]):
        raise ValueError("WSP requires the unfused one-to-many Label15 detector")
    layers = [branch[-1] for branch in head.cv3]
    if any(len(branch) != 3 for branch in head.cv3) or len(layers) != 3:
        raise ValueError("Expected three YOLO26n classifier branches ending at index 2")
    if any(not isinstance(layer, torch.nn.Conv2d) or layer.weight.shape != (15, 64, 1, 1)
           or layer.bias is None or layer.bias.shape != (15,) for layer in layers):
        raise ValueError("Unexpected YOLO26n classifier layout")
    return layers


def apply_edit(model, edit, source_sha):
    """Only numeric deltas from YAML may enter a freshly verified donor in the GUI."""
    import torch

    layers = _layers(model)
    if (edit.get("schema") != SCHEMA or edit.get("source_sha256") != source_sha
            or edit.get("classes") != list(LABEL_CLASSES) or edit.get("diagnostic_only") is not True
            or edit.get("layers") != [f"cv3.{i}.2" for i in range(3)]
            or getattr(model, "_label_wsp_applied", False)):
        raise ValueError("WSP source, classes or edit contract mismatch")
    delta = np.asarray(edit["delta_weight_bias"], dtype=np.float64)
    if (delta.shape != (3, 15, 65) or not np.isfinite(delta).all()
            or (np.linalg.norm(delta, axis=2) > np.asarray(GAINS)[:, None] + 1e-6).any()):
        raise ValueError("Invalid or excessive WSP delta")
    with torch.no_grad():
        for layer, d in zip(layers, delta):
            layer.weight.add_(torch.as_tensor(d[:, :-1, None, None]).to(layer.weight))
            layer.bias.add_(torch.as_tensor(d[:, -1]).to(layer.bias))
    model._label_wsp_applied = True


def _observations(y, features, scale, labels, size):
    """Keep hard background anchors. Ignore overlapping siblings for the same class."""
    import torch
    from ultralytics.utils.metrics import box_iou
    from ultralytics.utils.ops import xywh2xyxy

    gt = torch.tensor(labels, dtype=torch.float32).reshape(-1, 5)
    boxes = xywh2xyxy(gt[:, 1:] * torch.tensor([size, .75*size, size, .75*size]))
    boxes[:, [1, 3]] += size / 8  # square letterbox of the verified 640 x 480 input
    ious = box_iou(xywh2xyxy(y[:, :4]), boxes)
    p = y[:, 4:]
    score = p.amax(1)
    keep = score > .015
    keep[score.topk(22).indices] = True
    mask, q = torch.ones_like(p), torch.zeros_like(p)
    used = []
    for j, c in enumerate(gt[:, 0].int().tolist()):
        overlap = ious[:, j]
        rank = p[:, c].sqrt() * overlap**6
        rank[used] = -1.
        best = int(rank.argmax())
        mask[overlap >= .40, c] = 0.
        if overlap[best] >= .40:
            used.append(best)
            keep[best] = True
            keep[overlap.topk(6).indices] = True
            q[best, c] = overlap[best]**.8
    mask[q > 0] = 1.
    return tuple(a[keep].numpy() for a in (features, scale, p, mask, q))


def _collect(model, rows, size):
    import torch
    from ultralytics.data.augment import LetterBox

    cache = {}
    hooks = [layer.register_forward_pre_hook(lambda _, x, k=k: cache.update({k: x[0]}))
             for k, layer in enumerate(_layers(model))]
    results = []
    try:
        resize = LetterBox(new_shape=(size, size), auto=False, stride=32)
        with torch.inference_mode():
            for start in range(0, len(rows), 8):
                images, labels = [], []
                for base, row in rows[start:start+8]:
                    image, label = base / row["image"], base / row["label"]
                    if sha256(image) != row["image_sha256"] or sha256(label) != row["label_sha256"]:
                        raise ValueError("WSP calibration file changed")
                    bgr = cv2.imread(str(image))
                    if bgr is None or bgr.shape != (480, 640, 3) or row["split"] != "train":
                        raise ValueError("Expected full 640 x 480 train frames")
                    images.append(resize(image=bgr))
                    labels.append([list(map(float, line.split())) for line in label.read_text().splitlines()])
                batch = np.stack(images)[..., ::-1].transpose(0, 3, 1, 2)
                output = model.model(torch.from_numpy(np.ascontiguousarray(batch)).float()/255.)[0].transpose(1, 2)
                features = torch.cat([cache[k].flatten(2).transpose(1, 2) for k in range(3)], dim=1)
                scales = torch.cat([torch.full((cache[k].shape[-1]**2,), k) for k in range(3)])
                for y, x, refs in zip(output, features, labels):
                    results.append(_observations(y, x, scales, refs, size))
    finally:
        for hook in hooks:
            hook.remove()
    return results


def _solve(samples):
    # Binary cross-entropy curvature (focal exponent zero). Bias is column 65.
    x, scales, p, mask, q = (np.concatenate(parts) for parts in zip(*samples))
    x = np.column_stack((x, np.ones(len(x))))
    p = p.astype(np.float64)
    delta = np.zeros((3, 15, 65))
    for k, gain in enumerate(GAINS):
        ix = scales == k
        a = x[ix]
        for c in range(15):
            y, v, m = q[ix, c], p[ix, c], mask[ix, c]
            if (y > 0).sum() < 3:
                continue
            h = a.T @ ((m*v*(1.-v))[:, None]*a)
            g = a.T @ (m*(y-v))
            d = np.linalg.solve(h + RIDGE*np.eye(len(g)), g)
            delta[k, c] = gain * d / max(1., np.linalg.norm(d))
    return delta


def main(arguments, root):
    from .label_data import verify_dataset

    parser = argparse.ArgumentParser(description="Create a diagnostic Label15 classifier edit on CPU")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path, help="camera-side train snapshot data.yaml")
    parser.add_argument("--name", required=True, help="new directory name under output/runs/label")
    args = parser.parse_args(arguments)
    configure_runtime_paths(root)
    program_digest = sha256(__file__)
    import torch
    ultralytics = ultralytics_runtime()

    runs = root / training_contract("label")["runs"]
    out = runs / args.name
    source = args.model.resolve(strict=True)
    if (not args.name.startswith("wsp-") or Path(args.name).name != args.name or out.exists()
            or source.parent.parent.parent != runs or source.parts[-2:] != ("weights", "best.pt")):
        parser.error("Use a new wsp-* name and a project Label15 weights/best.pt")
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    model, evidence = project_label_pretrain(source, root)
    if (evidence["source_status"] != "interrupted"
            or model.ckpt["train_metrics"]["fitness"] != model.ckpt["best_fitness"]
            or Path(model.ckpt["train_args"]["save_dir"]) != source.parent.parent):
        raise ValueError("Use the recorded interrupted Label15 best for this diagnostic")
    model.model.float().cpu().eval()
    _layers(model)
    station = args.data.resolve(strict=True).parent
    report, _ = verify_dataset(args.data)
    if (report.get("generation_scope") != "experimental_camera_plate"
            or any(r["source"] != "Simulation" or r["split"] != "train" for r in report["records"])):
        raise ValueError("Expected a camera-side simulation train snapshot")
    subset = [(station, r) for r in report["records"] if camera_subset(r) == "calibrate"]
    old = Path(evidence["data"]).parent
    prior = []
    records = read_yaml(old / "export.yaml")["records"]
    for domain in ("Simulation", "Real"):
        pool = [r for r in records if r["source"] == domain and r["split"] == "train"]
        random.Random(145).shuffle(pool)
        prior.extend((old, r) for r in pool[:105])
    if set(r["decoded_rgb_sha256"] for _, r in subset) & {r["decoded_rgb_sha256"] for r in records}:
        raise ValueError("Camera calibration duplicates donor data")
    samples = []
    for size in (512, 640, 320):
        rows = subset + prior if size != 320 else subset
        print(f"WSP calibration {size}px / {len(rows)} frames", flush=True)
        samples.extend(_collect(model, rows, size))
    edit = dict(schema=SCHEMA, diagnostic_only=True, source_sha256=evidence["weights_sha256"],
                classes=list(LABEL_CLASSES), layers=[f"cv3.{i}.2" for i in range(3)],
                delta_weight_bias=_solve(samples).tolist())
    if sha256(source) != edit["source_sha256"] or sha256(__file__) != program_digest:
        raise ValueError("Donor or WSP program changed during calibration")
    apply_edit(model, edit, edit["source_sha256"])
    out.mkdir()
    weights = out / "weights"
    weights.mkdir()
    pt = weights / "candidate.pt"
    torch.save(dict(model=model.model, epoch=-1, ema=None, optimizer=None, version=ultralytics.__version__,
                    train_args={"task": "detect", "imgsz": 640}, diagnostic_only=True,
                    source_sha256=edit["source_sha256"]), pt)
    write_yaml(out / "weight_edit.yaml", dict(edit, candidate_sha256=sha256(pt),
        created_at=datetime.now(timezone.utc).isoformat(), source=evidence, production_approved=False,
        camera_data=station, camera_export_sha256=sha256(station / "export.yaml"),
        camera_subsets=dict(Counter(camera_subset(r) for r in report["records"])),
        calibration_images=[r["image"] for _, r in subset + prior],
        sizes=[512, 640, 320], prior_sizes=[512, 640], ridge=RIDGE, gains=GAINS,
        program_sha256=program_digest, torch=str(torch.__version__), ultralytics=ultralytics.__version__,
        opencv=cv2.__version__, numpy=np.__version__))
    print(f"Diagnostic only: {pt}")
