"""Human N/H/F sticker annotation on original RGB object crops; no model needed."""

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import os
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np
import yaml

from .handling import HANDLING_CLASSES, HANDLING_SCHEMA, object_crop_box

ANNOTATION_SCHEMA = "robot1-real-handling-annotations-v1"
SPLITS = ("train", "val", "test")


def _path(root, value):
    value = Path(value).expanduser()
    return (value if value.is_absolute() else root / value).resolve()


def _image(path, record):
    # Decode the same verified bytes so an in-place edit cannot change crop provenance.
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != record["png_sha256"]:
        raise ValueError(f"Changed source PNG: {path}")
    bgr = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED)
    if bgr is None or bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"Expected original 8-bit RGB: {path}")
    pixels = sha256(str(bgr.shape).encode() + bgr[:, :, ::-1].tobytes()).hexdigest()
    if (pixels != record["decoded_rgb_sha256"]
            or bgr.shape[:2] != (record["image_height"], record["image_width"])):
        raise ValueError(f"Changed capture pixels or dimensions: {path}")
    return bgr


def _yaml(path):
    payload = path.read_bytes()
    value = yaml.safe_load(payload)
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return value, sha256(payload).hexdigest()


def _source(capture):
    receipt = capture / "capture_manifest.yaml"
    manifest, receipt_sha = _yaml(receipt)
    records = manifest.get("records", [])
    if (manifest.get("schema") != "robot1-real-rgb-capture-v1" or manifest.get("status") != "stopped"
            or not records or len(records) != manifest.get("images_saved")
            or manifest.get("split") not in SPLITS or not manifest.get("session_id")):
        raise ValueError(f"Use a stopped, nonempty capture with one preserved split: {capture}")
    images = {}
    for record in records:
        relative = Path(record["image"])
        image = (capture / relative).resolve(strict=True)
        if relative.is_absolute() or not image.is_relative_to(capture) or record["image"] in images:
            raise ValueError("Capture image paths must be unique and inside their session")
        _image(image, record)
        if (record["split"] != manifest["split"] or record["session_id"] != manifest["session_id"]
                or type(record["scene_id"]) is not int or record["scene_id"] < 0):
            raise ValueError(f"Changed capture pixels, dimensions, split or provenance: {image}")
        images[record["image"]] = record
    return manifest, images, receipt_sha


def _box(value, shape):
    if (not isinstance(value, (list, tuple)) or len(value) != 4
            or any(type(v) is not int for v in value)):
        raise ValueError("Annotation boxes must contain four integer source pixel coordinates")
    if tuple(value) != object_crop_box(value, shape, padding=0):
        raise ValueError("Annotation box must be fully inside the source image")
    return list(value)


def _object(item, shape):
    box = _box(item["object_bbox_xyxy"], shape)
    crop = list(object_crop_box(box, shape, padding=8))
    if item.get("crop_bbox_xyxy") != crop or item.get("human_verified") is not True:
        raise ValueError("Use an explicitly human-confirmed object and the shared 8px crop rule")
    label = item.get("handling_label")
    sticker = item.get("sticker_bbox_source_xyxy")
    if label == "NONE":
        if sticker is not None:
            raise ValueError("An explicitly sticker-free crop cannot have a sticker box")
        return box, crop, ""
    if label not in HANDLING_CLASSES:
        raise ValueError("Only N/H/F or explicitly confirmed NONE may be exported; uncertain crops are omitted")
    sticker = _box(sticker, shape)
    x0, y0, x1, y1 = sticker
    # The selected sticker belongs to this object, rather than a neighbour in padding.
    if not (box[0] <= x0 < x1 <= box[2] and box[1] <= y0 < y1 <= box[3]):
        raise ValueError("Sticker box must be inside its selected object bbox")
    w, h = crop[2]-crop[0], crop[3]-crop[1]
    values = ((x0+x1-2*crop[0])/(2*w), (y0+y1-2*crop[1])/(2*h), (x1-x0)/w, (y1-y0)/h)
    return box, crop, f"{HANDLING_CLASSES.index(label)} " + " ".join(f"{v:.10f}" for v in values) + "\n"


def _annotations(path, capture):
    manifest, sources, receipt_sha = _source(capture)
    annotation_sha = None
    if path.exists():
        result, annotation_sha = _yaml(path)
        if (result.get("schema") != ANNOTATION_SCHEMA or result.get("source_capture") != str(capture)
                or result.get("source_manifest_sha256") != receipt_sha
                or result.get("class_schema") != HANDLING_SCHEMA
                or result.get("classes") != list(HANDLING_CLASSES)
                or result.get("split") != manifest["split"]
                or result.get("session_id") != manifest["session_id"]):
            raise ValueError(f"Saved annotations refer to a different capture: {path}")
    else:
        result = dict(schema=ANNOTATION_SCHEMA, class_schema=HANDLING_SCHEMA, classes=list(HANDLING_CLASSES),
                      source_capture=str(capture), source_manifest_sha256=receipt_sha,
                      session_id=manifest["session_id"], split=manifest["split"],
                      annotation_source="human_manual_object_and_sticker_boxes",
                      crop_padding_px=8, records=[])
    seen = set()
    if result.get("crop_padding_px") != 8 or result.get("annotation_source") != "human_manual_object_and_sticker_boxes":
        raise ValueError("Saved annotations must use the manual annotation source and shared 8px padding")
    for record in result["records"]:
        source = sources.get(record["image"])
        if source is None or record["image"] in seen or record.get("source_png_sha256") != source["png_sha256"]:
            raise ValueError("Saved annotation image provenance is invalid or duplicated")
        seen.add(record["image"])
        boxes = set()
        for item in record["objects"]:
            box, _, _ = _object(item, (source["image_height"], source["image_width"]))
            if tuple(box) in boxes:
                raise ValueError("Duplicate object bbox in a frame")
            boxes.add(tuple(box))
    # Bind the editable YAML to a stopped original manifest, never to model predictions.
    return result, manifest, sources, annotation_sha


def _select(title, bgr, scale=1):
    shown = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST) if scale != 1 else bgr
    x, y, w, h = cv2.selectROI(title, shown, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(title)
    if not w or not h:
        return None
    return [x//scale, y//scale, min(bgr.shape[1], (x+w+scale-1)//scale),
            min(bgr.shape[0], (y+h+scale-1)//scale)]


def annotate(args):
    """Resume an operator's annotations; save each confirmed object immediately."""
    from .learning import read_yaml, write_yaml, exclusive_lock
    root = args.project_root.expanduser().resolve(strict=True)
    if args.capture is None:
        candidates = sorted((root / "output/datasets/real/handling").glob("capture-*/capture_manifest.yaml"), reverse=True)
        capture = next((p.parent for p in candidates if read_yaml(p).get("status") == "stopped"
                        and read_yaml(p).get("images_saved", 0) > 0), None)
        if capture is None:
            raise ValueError("No stopped N/H/F capture. Collect first with NERO_CAPTURE_TARGET=handling")
    else:
        capture = _path(root, args.capture)
    path = capture / "handling_annotations.yaml"
    if args.check:
        report, manifest, _, _ = _annotations(path, capture)
        print(f"Verified {len(manifest['records'])} originals, {sum(len(r['objects']) for r in report['records'])} annotated objects | {path}")
        return
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise RuntimeError("Open annotate-handling in a desktop terminal; --check works without a display")
    with exclusive_lock(capture / ".handling-annotation.lock"):
        report, manifest, sources, _ = _annotations(path, capture)
        by_image = {r["image"]: r for r in report["records"]}
        index, pending, crop_visible = 0, None, False
        title = "NERO | human N/H/F annotation"
        print(f"Annotations: {path}\nO: object box; N/H/F: sticker box; 0: confirmed no sticker; S: save object\n"
              "SPACE: next image; B: previous; D: undo last object; Q: exit. ROI: drag + Enter, Esc cancels.\n"
              "Select one complete object. Include only its sticker; exclude unreadable/occluded crops and neighbours in padding.", flush=True)
        try:
            cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
            while True:
                source = manifest["records"][index]
                image = source["image"]
                bgr = _image(capture / image, source)
                record = by_image.get(image, dict(image=image, source_png_sha256=source["png_sha256"], objects=[]))
                shown = bgr.copy()
                for item in record["objects"]:
                    x0, y0, x1, y1 = item["object_bbox_xyxy"]
                    cv2.rectangle(shown, (x0, y0), (x1-1, y1-1), (0, 220, 0), 1)
                    cv2.putText(shown, item["handling_label"], (x0, max(14, y0-3)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 220, 0), 1)
                    if item["sticker_bbox_source_xyxy"] is not None:
                        sx0, sy0, sx1, sy1 = item["sticker_bbox_source_xyxy"]
                        cv2.rectangle(shown, (sx0, sy0), (sx1-1, sy1-1), (255, 180, 0), 1)
                if pending:
                    x0, y0, x1, y1 = pending["object_bbox_xyxy"]
                    cv2.rectangle(shown, (x0, y0), (x1-1, y1-1), (0, 230, 255), 2)
                    cx0, cy0, cx1, cy1 = pending["crop_bbox_xyxy"]
                    preview = bgr[cy0:cy1, cx0:cx1].copy()
                    if pending["sticker_bbox_source_xyxy"] is not None:
                        sx0, sy0, sx1, sy1 = pending["sticker_bbox_source_xyxy"]
                        cv2.rectangle(preview, (sx0-cx0, sy0-cy0), (sx1-cx0-1, sy1-cy0-1), (0, 230, 255), 1)
                    scale = max(1, min(4, 800//max(preview.shape[:2])))
                    cv2.imshow("Crop to save | exclude neighbour stickers", cv2.resize(preview, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST))
                    crop_visible = True
                elif crop_visible:
                    cv2.destroyWindow("Crop to save | exclude neighbour stickers")
                    crop_visible = False
                status = pending.get("handling_label", "choose N/H/F/0") if pending else "O: select object"
                canvas = cv2.copyMakeBorder(shown, 72, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
                for y, text in ((18, f"{index+1}/{len(manifest['records'])} | {manifest['split']} | saved {len(record['objects'])} | {status}"),
                                (39, "O object | N/H/F sticker | 0 no sticker | S save object"),
                                (60, "SPACE next | B previous | D undo last | Q exit")):
                    cv2.putText(canvas, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
                cv2.imshow(title, canvas)
                key = cv2.waitKey(30) & 0xff
                if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
                key = ord(chr(key).lower()) if key < 128 else key
                if key == ord("o"):
                    box = _select("Select complete object | Enter accepts", bgr)
                    if box:
                        pending = dict(object_bbox_xyxy=box, crop_bbox_xyxy=list(object_crop_box(box, bgr.shape)),
                                       sticker_bbox_source_xyxy=None, human_verified=True)
                elif key in tuple(ord(c.lower()) for c in HANDLING_CLASSES) and pending:
                    x0, y0, x1, y1 = pending["object_bbox_xyxy"]
                    scale = max(1, min(4, 800//max(x1-x0, y1-y0)))
                    sticker = _select("Select sticker only | Enter accepts", bgr[y0:y1, x0:x1], scale)
                    if sticker:
                        pending.update(handling_label=chr(key).upper(),
                                       sticker_bbox_source_xyxy=[sticker[0]+x0, sticker[1]+y0, sticker[2]+x0, sticker[3]+y0])
                elif key == ord("0") and pending:
                    pending.update(handling_label="NONE", sticker_bbox_source_xyxy=None)
                elif key == ord("s") and pending and "handling_label" in pending:
                    _object(pending, bgr.shape)
                    if any(o["object_bbox_xyxy"] == pending["object_bbox_xyxy"] for o in record["objects"]):
                        print("Object already annotated. D undoes the last saved object.", flush=True)
                        continue
                    record["objects"].append(dict(pending, confirmed_at_utc=datetime.now(timezone.utc).isoformat()))
                    by_image[image] = record
                    pending = None
                    report.update(records=list(by_image.values()), updated_at_utc=datetime.now(timezone.utc).isoformat())
                    write_yaml(path, report)
                    print(f"Saved {image}: {len(record['objects'])} objects", flush=True)
                elif key == ord("d") and record["objects"]:
                    record["objects"].pop()
                    report.update(records=list(by_image.values()), updated_at_utc=datetime.now(timezone.utc).isoformat())
                    write_yaml(path, report)
                elif key in (ord(" "), ord("b")):
                    index = min(len(manifest["records"])-1, index+1) if key == ord(" ") else max(0, index-1)
                    pending = None
        finally:
            cv2.destroyAllWindows()
        print(f"Saved annotations: {path}. Export with export-handling-real --annotations PATH --out NEW_DIRECTORY")


def export(args):
    """Publish crop PNG/YOLO TXT pairs from explicit human annotations only."""
    from .learning import read_yaml, write_yaml, sha256 as file_hash
    root = args.project_root.expanduser().resolve(strict=True)
    output = _path(root, args.out)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Preserving existing dataset: {output}")
    plans, sessions, frames, crops, inputs = [], {}, {}, {}, []
    counts, positives, negatives = Counter(), Counter(), Counter()
    for argument in args.annotations:
        path = _path(root, argument)
        raw = read_yaml(path)
        capture = Path(raw["source_capture"]).resolve(strict=True)
        report, manifest, sources, annotation_sha = _annotations(path, capture)
        session, split = manifest["session_id"], manifest["split"]
        if session in sessions:
            raise ValueError("Each source session may be supplied only once; it cannot cross splits")
        sessions[session] = split
        inputs.append(dict(annotations=str(path), annotations_sha256=annotation_sha,
                           source_capture=str(capture), source_manifest_sha256=report["source_manifest_sha256"],
                           session_id=session, split=split))
        for record in report["records"]:
            source = sources[record["image"]]
            frame_sha = source["decoded_rgb_sha256"]
            if frame_sha in frames and frames[frame_sha] != split:
                raise ValueError("Identical original RGB occurs in different splits")
            frames[frame_sha] = split
            bgr = _image(capture / record["image"], source)
            for item in record["objects"]:
                _, box, label = _object(item, bgr.shape)
                x0, y0, x1, y1 = box
                crop = bgr[y0:y1, x0:x1].copy()
                rgb_sha = sha256(str(crop.shape).encode() + crop.tobytes()).hexdigest()
                if rgb_sha in crops:
                    if crops[rgb_sha] != (split, label):
                        raise ValueError("Identical crop crosses splits or has conflicting annotations")
                    continue
                crops[rgb_sha] = (split, label)
                name = "real-" + rgb_sha
                plans.append(dict(name=name, split=split, crop=crop, label=label,
                    provenance=dict(session_id=session, scene_id=source["scene_id"], source_image=record["image"],
                        source_capture=str(capture), source_png_sha256=source["png_sha256"],
                        object_bbox_xyxy=item["object_bbox_xyxy"], crop_bbox_xyxy=box,
                        sticker_bbox_source_xyxy=item["sticker_bbox_source_xyxy"], handling_label=item["handling_label"])))
                counts[split] += 1
                if label:
                    positives[split] += 1
                else:
                    negatives[split] += 1
    if not plans:
        raise ValueError("No human-confirmed object annotations; save objects with S in annotate-handling first")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".handling-export-", dir=output.parent))
    try:
        records = []
        for split in SPLITS:
            for folder in ("images", "labels"):
                (stage / folder / split).mkdir(parents=True)
        for plan in plans:
            relative = f"images/{plan['split']}/{plan['name']}.png"
            label_path = f"labels/{plan['split']}/{plan['name']}.txt"
            if not cv2.imwrite(str(stage / relative), plan["crop"]):
                raise OSError(f"Could not save crop: {relative}")
            (stage / label_path).write_text(plan["label"])
            records.append(dict(image=relative, label=label_path, image_sha256=file_hash(stage / relative),
                                label_sha256=file_hash(stage / label_path), **plan["provenance"]))
        definition = dict(path=str(output), names=list(HANDLING_CLASSES),
                          **{s: f"images/{s}" for s in SPLITS},
                          evaluation=dict(domain="real", annotation_status="human_verified", split_unit="session"))
        write_yaml(stage / "data.yaml", definition)
        receipt = dict(schema="robot1-real-handling-export-v1", class_schema=HANDLING_SCHEMA,
            class_names=list(HANDLING_CLASSES), annotation_source="human_manual_object_and_sticker_boxes",
            human_verified=True, split_policy="preserved source session; no random frame splitting",
            crop_padding_px=8, counts={s: counts[s] for s in SPLITS},
            positives={s: positives[s] for s in SPLITS}, negatives={s: negatives[s] for s in SPLITS},
            training_ready=all(positives[s] > 0 for s in ("train", "val")),
            current_updated=False, actual_training_started=False, sources=inputs, records=records)
        write_yaml(stage / "export.yaml", receipt)
        for source in inputs:
            if (file_hash(Path(source["annotations"])) != source["annotations_sha256"]
                    or file_hash(Path(source["source_capture"]) / "capture_manifest.yaml") != source["source_manifest_sha256"]):
                raise ValueError("Source annotation/capture changed during export; retry after annotation finishes")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Preserving existing output: {output}")
        os.rename(stage, output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(f"Exported {len(plans)} human-confirmed crops: {output / 'data.yaml'}\n"
          f"Positive crops: {dict(positives)} | confirmed no-sticker crops: {dict(negatives)}\n"
          f"Training ready (positive train + separate val): {receipt['training_ready']}; current and models unchanged.")
    return dict(data=output / "data.yaml", training_ready=receipt["training_ready"])


def verify_export(data):
    """Verify a prepared real dataset and its annotation inputs before selecting it."""
    from .learning import sha256 as file_hash, validate_training_data
    data = Path(data).expanduser().resolve(strict=True)
    directory = data.parent
    report, _ = _yaml(directory / "export.yaml")
    if (report.get("schema") != "robot1-real-handling-export-v1"
            or report.get("class_schema") != HANDLING_SCHEMA
            or report.get("class_names") != list(HANDLING_CLASSES)
            or report.get("training_ready") is not True or not report.get("records")
            or not report.get("sources")):
        raise ValueError("Prepare real N/H/F annotations with positive train and separate val first")
    definition, _ = _yaml(data)
    if (definition.get("path") != str(directory) or definition.get("names") != list(HANDLING_CLASSES)
            or any(definition.get(s) != f"images/{s}" for s in SPLITS)
            or definition.get("evaluation") != dict(domain="real", annotation_status="human_verified", split_unit="session")):
        raise ValueError("Real data.yaml must preserve its export path, N/H/F classes and session split paths")
    for source in report["sources"]:
        if (file_hash(Path(source["annotations"])) != source["annotations_sha256"]
                or file_hash(Path(source["source_capture"]) / "capture_manifest.yaml") != source["source_manifest_sha256"]):
            raise ValueError("Real annotations/capture changed; run learning_label.py prepare-real again")
    checked = set()
    expected = {(kind, split): set() for kind in ("images", "labels") for split in SPLITS}
    counts, positives, negatives = Counter(), Counter(), Counter()
    for record in report["records"]:
        image = Path(record["image"])
        if (len(image.parts) != 3 or image.parts[0] != "images" or image.parts[1] not in SPLITS
                or image.suffix != ".png" or record["label"] != f"labels/{image.parts[1]}/{image.stem}.txt"):
            raise ValueError("Real export records must use matching images/labels split paths")
        split = image.parts[1]
        if image.name in expected[("images", split)] or record["handling_label"] not in (*HANDLING_CLASSES, "NONE"):
            raise ValueError("Duplicate image or invalid real handling class")
        expected[("images", split)].add(image.name)
        expected[("labels", split)].add(image.stem+".txt")
        counts[split] += 1
        (negatives if record["handling_label"] == "NONE" else positives)[split] += 1
        for key in ("image", "label"):
            relative = Path(record[key])
            path = (directory / relative).resolve(strict=True)
            if relative.is_absolute() or not path.is_relative_to(directory) or file_hash(path) != record[key+"_sha256"]:
                raise ValueError(f"Changed real export {key}: {path}")
        original = Path(record["source_capture"]) / record["source_image"]
        if original not in checked:
            if file_hash(original) != record["source_png_sha256"]:
                raise ValueError(f"Changed original RGB: {original}")
            checked.add(original)
    for (kind, split), files in expected.items():
        folder = directory / kind / split
        if (not folder.is_dir() or {p.name for p in folder.iterdir()} != files
                or any(not p.is_file() for p in folder.iterdir())):
            raise ValueError(f"Added, missing or unexpected real export files: {folder}")
    for key, actual in (("counts", counts), ("positives", positives), ("negatives", negatives)):
        if report.get(key) != {s: actual[s] for s in SPLITS}:
            raise ValueError(f"Changed real export {key}")
    actual = validate_training_data(data, splits=SPLITS, required_splits=("train", "val"), target="handling")
    if any(actual[s]["images"] != counts[s] or actual[s]["instances"] != positives[s] for s in SPLITS):
        raise ValueError("Real export positive/negative declarations differ from YOLO labels")
    return data


def prepare(args):
    """Explicitly publish a separate real-data selection; preserve synthetic current."""
    from types import SimpleNamespace
    from .learning import atomic_symlink, exclusive_lock
    root = args.project_root.expanduser().resolve(strict=True)
    datasets = root / "output/datasets"
    annotations = args.annotations
    if annotations is None:
        annotations = sorted((datasets / "real/handling").glob("capture-*/handling_annotations.yaml"))
    if not annotations:
        raise ValueError("No real N/H/F annotations. Run capture and annotate-handling first")
    output = args.out or datasets / "prepared" / ("real-handling-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    with exclusive_lock(datasets / ".real-handling-prepare.lock"):
        result = export(SimpleNamespace(project_root=root, annotations=annotations, out=output))
        if not result["training_ready"]:
            raise ValueError(f"Saved {result['data']}, but positive train and a separately captured positive val are needed; real selection unchanged")
        data = verify_export(result["data"])
        atomic_symlink(datasets / "real_handling_current", data.parent)
    print(f"Real data selected: {data}\nTrain: /usr/bin/python3 -B {root / 'src/robot1/robot1/learning_label.py'} --real-data\n"
          "Synthetic handling_current and all model links are preserved; training has not started.")
