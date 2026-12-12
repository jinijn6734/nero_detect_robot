"""Image-only photometric augmentation and inspectable real-image previews."""

from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np


MODES = ("off", "gamma", "contrast", "shadow", "noise", "oneof")
OPERATIONS = ("gamma", "contrast", "shadow", "noise")


def validate_config(parameters):
    parameters = deepcopy(parameters)
    keys = {"mode", "p", "gamma", "contrast", "shadow_transmission", "shadow_sigma", "noise_std", "weights"}
    if not isinstance(parameters, dict) or set(parameters) != keys or parameters["mode"] not in MODES:
        raise ValueError(f"photometric requires exactly {sorted(keys)}; mode must be one of {MODES}")
    probability = parameters["p"]
    if type(probability) not in (int, float) or not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("photometric.p must be a finite probability in [0,1]")
    for key in ("gamma", "contrast", "shadow_transmission", "shadow_sigma", "noise_std"):
        limits = parameters[key]
        if (not isinstance(limits, (list, tuple)) or len(limits) != 2
                or any(type(v) not in (int, float) or not np.isfinite(v) for v in limits)
                or limits[0] > limits[1] or limits[0] < 0):
            raise ValueError(f"photometric.{key} needs finite ordered [minimum, maximum]")
        if key in ("gamma", "contrast", "shadow_sigma") and limits[0] <= 0:
            raise ValueError(f"photometric.{key} must be positive")
        if key == "shadow_transmission" and limits[1] > 1:
            raise ValueError("shadow_transmission must be within [0,1]")
        parameters[key] = list(limits)
    weights = parameters["weights"]
    if (not isinstance(weights, dict) or set(weights) != set(OPERATIONS)
            or any(type(v) not in (int, float) or not np.isfinite(v) or v < 0 for v in weights.values())
            or parameters["mode"] == "oneof" and sum(weights.values()) <= 0):
        raise ValueError("photometric.weights needs nonnegative gamma/contrast/shadow/noise weights")
    return parameters


class Photometric:
    """Keep polygons/classes/instances untouched; return a fresh uint8 BGR image."""

    def __init__(self, parameters):
        self.parameters = validate_config(parameters)

    def apply(self, image, *, force=None):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Photometric expects an HxWx3 uint8 BGR image")
        p = self.parameters
        mode = p["mode"] if force is None else force
        if mode not in MODES:
            raise ValueError(f"Unknown photometric mode: {mode}")
        if mode == "off" or force is None and np.random.random() >= p["p"]:
            return image.copy(), dict(operation="off")
        if mode == "oneof":
            weights = np.array([p["weights"][key] for key in OPERATIONS], dtype=np.float64)
            mode = str(np.random.choice(OPERATIONS, p=weights / weights.sum()))
        values = image.astype(np.float32) / 255.0
        event = dict(operation=mode)
        if mode == "gamma":
            gamma = float(np.random.uniform(*p["gamma"]))
            values = np.power(values, gamma)
            event["gamma_exponent"] = gamma  # exponent <1 brightens; no inverse-gamma convention
        elif mode == "contrast":
            alpha = float(np.random.uniform(*p["contrast"]))
            mean = values.mean(axis=(0, 1), keepdims=True)
            values = alpha * (values - mean) + mean
            event["contrast_gain"] = alpha
        elif mode == "shadow":
            height, width = image.shape[:2]
            cx, cy = float(np.random.uniform(0, width)), float(np.random.uniform(0, height))
            sigma = float(np.random.uniform(*p["shadow_sigma"])) * min(height, width)
            transmission = float(np.random.uniform(*p["shadow_transmission"]))
            yy, xx = np.ogrid[:height, :width]
            illumination = 1.0 - (1.0 - transmission) * np.exp(
                -((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
            values *= illumination[..., None].astype(np.float32)
            event.update(center_px=[cx, cy], sigma_px=sigma, center_transmission=transmission)
        elif mode == "noise":
            sigma = float(np.random.uniform(*p["noise_std"]))
            values += np.random.normal(0, sigma / 255.0, values.shape).astype(np.float32)
            event["noise_std_8bit"] = sigma
        event["clipped_value_fraction"] = float(np.mean((values < 0) | (values > 1)))
        return np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8), event

    def __call__(self, labels):
        labels["img"], _ = self.apply(labels["img"])
        return labels


def install(dataset, parameters):
    """Install before HSV, after geometry, before DataLoader workers are created."""
    if not dataset.augment:
        return
    from ultralytics.data.augment import RandomHSV
    transforms = dataset.transforms.transforms
    transforms[:] = [t for t in transforms if not isinstance(t, Photometric)]
    if parameters["mode"] == "off":
        return
    positions = [i for i, t in enumerate(transforms) if isinstance(t, RandomHSV)]
    if len(positions) != 1:
        raise ValueError("Expected exactly one training RandomHSV stage for photometric insertion")
    transforms.insert(positions[0], Photometric(parameters))


def segmentation_trainer(parameters):
    """Use the installed segmentation trainer; preserve augmentation on loader rebuilds."""
    from ultralytics.models.yolo.segment import SegmentationTrainer
    return _photometric_trainer(SegmentationTrainer, parameters)


def detection_trainer(parameters):
    """Same image-only recipe for label boxes; validation remains unaugmented."""
    from ultralytics.models.yolo.detect import DetectionTrainer
    return _photometric_trainer(DetectionTrainer, parameters)


def _photometric_trainer(base_trainer, parameters):
    parameters = validate_config(parameters)

    class PhotometricTrainer(base_trainer):
        def build_dataset(self, img_path, mode="train", batch=None):
            dataset = super().build_dataset(img_path, mode, batch)
            if mode == "train":
                install(dataset, parameters)
            return dataset

        def _close_dataloader_mosaic(self):
            super()._close_dataloader_mosaic()
            install(self.train_loader.dataset, parameters)

    return PhotometricTrainer


def digital_statistics(image, mask=None):
    """8-bit gray-code statistics, without claiming physical luminance or lux."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    values = gray.reshape(-1) if mask is None else gray[mask]
    return dict(mean_gray=float(values.mean()), p01=float(np.percentile(values, 1)),
                p99=float(np.percentile(values, 99)), near_black_fraction=float(np.mean(values <= 5)),
                near_white_fraction=float(np.mean(values >= 250)))


def preview(args):
    from .learning import read_yaml, write_yaml, sha256, training_defaults
    annotation_path = args.annotations.resolve(strict=True)
    annotation = read_yaml(annotation_path)
    if annotation.get("schema") != "robot1-real-reviewed-annotations-v1" or not annotation.get("annotation_ready"):
        raise ValueError("Photometric preview requires reviewed annotations")
    if args.samples < 1:
        raise ValueError("--samples must be positive")
    parameters = validate_config(training_defaults("shape")["photometric"])
    transform = Photometric(parameters)
    output = args.out.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    np.random.seed(args.seed)
    records = annotation["records"]
    indices = np.linspace(0, len(records) - 1, min(args.samples, len(records)), dtype=int)
    examples, objects = [], []
    for record_index, record in enumerate(records):
        name = record["image"]
        image_path = annotation_path.parent / "images" / annotation["split"] / name
        image = cv2.imread(str(image_path))
        if image is None or sha256(image_path) != record["source_png_sha256"]:
            raise ValueError(f"Changed reviewed image: {image_path}")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        foreground = np.zeros(gray.shape, np.uint8)
        masks = []
        for obj in record["objects"]:
            mask = np.zeros(gray.shape, np.uint8)
            cv2.fillPoly(mask, [np.array(obj["polygon_px"], np.int32)], 1)
            foreground |= mask
            masks.append(mask)
        for obj, mask in zip(record["objects"], masks):
            ring = (cv2.dilate(mask, np.ones((11, 11), np.uint8)) > 0) & (foreground == 0)
            stats = digital_statistics(image, mask > 0)
            stats.update(shape=obj["shape"], body_color=obj["body_color"], image=name,
                         local_background_gray=float(gray[ring].mean()) if np.any(ring) else None)
            stats["local_mean_contrast"] = (abs(stats["mean_gray"] - stats["local_background_gray"])
                                             if stats["local_background_gray"] is not None else None)
            objects.append(stats)
        if record_index not in indices:
            continue
        cells, variants = [], []
        for mode in ("off", "gamma", "contrast", "shadow"):
            changed, event = transform.apply(image, force=mode)
            # Outline only: filling the masks would hide the brightness being inspected.
            shown = changed.copy()
            for obj in record["objects"]:
                points = np.asarray(obj["polygon_px"], np.int32)
                cv2.polylines(shown, [points], True, (0, 180, 255), 1)
            cell = cv2.copyMakeBorder(shown, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
            cv2.putText(cell, f"{mode} | unchanged polygons", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
            cells.append(cell)
            variants.append(dict(**event, digital=digital_statistics(changed)))
        sheet = np.vstack([np.hstack(cells[:2]), np.hstack(cells[2:])])
        filename = Path(name).stem + "-photometric.jpg"
        if not cv2.imwrite(str(output / filename), sheet):
            raise OSError(f"Could not save photometric preview: {filename}")
        examples.append(dict(image=name, source_sha256=record["source_png_sha256"], sheet=filename, variants=variants))
    grouped = {}
    for color in sorted({o["body_color"] for o in objects}):
        selected = [o for o in objects if o["body_color"] == color]
        grouped[color] = dict(instances=len(selected),
            median_mean_gray=float(np.median([o["mean_gray"] for o in selected])),
            median_local_contrast=float(np.median([o["local_mean_contrast"] for o in selected
                                                   if o["local_mean_contrast"] is not None])),
            median_near_black_fraction=float(np.median([o["near_black_fraction"] for o in selected])))
    report = dict(schema="robot1-photometric-preview-v1", parameters=parameters, source_annotations=str(annotation_path),
                  source_annotations_sha256=sha256(annotation_path), seed=args.seed, images=len(records),
                  instance_count=len(objects), grouped_original_statistics=grouped, examples=examples,
                  original_objects=objects, coordinates_unchanged=True,
                  scope="Forced individual photometric diagnostics; geometry and subsequent training HSV are not shown",
                  units="8-bit digital gray 0..255, not lux or cd/m2",
                  actual_training_started=False)
    write_yaml(output / "photometric.yaml", report)
    print(f"Photometric preview: {output}\n{len(records)} originals / {len(objects)} instances; {len(examples)} sheets. No training.")
