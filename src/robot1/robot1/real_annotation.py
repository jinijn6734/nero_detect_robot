"""Prepare inspectable RGB-derived B/C/H annotation drafts on a fixed teal board.

The fixed ROI and colour thresholds are camera-session assumptions. Generated
classes/masks are proposals until their overlays have been reviewed. This does
not estimate depth, infer object dimensions or operate the robot.
"""
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ANNOTATION_PARAMS = {
    "board_polygon": [[154, 117], [518, 103], [529, 380], [168, 393]],
    "black_search_xyxy": [145, 80, 537, 399],
    "black_max_s": 140, "black_max_v": 90,
    "white_max_s": 75, "white_min_v": 125,
    "minimum_pixels": 240, "minimum_side": 16,
    "maximum_side": 140, "polygon_roundtrip_iou": .99,
    "grabcut_iterations": 5, "grabcut_padding": 10,
}


def refine_foreground(bgr, contour):
    """Refine a colour seed using local RGB foreground/background distributions."""
    x, y, w, h = cv2.boundingRect(contour)
    if max(w, h) > ANNOTATION_PARAMS["maximum_side"]:
        return [contour]  # Large merged/occluded proposals remain explicitly reviewable.
    pad = ANNOTATION_PARAMS["grabcut_padding"]
    x0, y0 = max(0, x-pad), max(0, y-pad)
    x1, y1 = min(bgr.shape[1], x+w+pad), min(bgr.shape[0], y+h+pad)
    crop = bgr[y0:y1, x0:x1].copy()
    seed = np.zeros(crop.shape[:2], np.uint8)
    cv2.drawContours(seed, [contour - [x0, y0]], -1, 1, -1)
    labels = np.full(seed.shape, cv2.GC_PR_BGD, np.uint8)
    labels[seed > 0] = cv2.GC_PR_FGD
    labels[cv2.erode(seed, np.ones((7, 7), np.uint8)) > 0] = cv2.GC_FGD
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    labels[(hsv[:, :, 1] > 160) & (hsv[:, :, 2] > 35)] = cv2.GC_BGD
    labels[[0, -1], :] = cv2.GC_BGD
    labels[:, [0, -1]] = cv2.GC_BGD
    if not np.any(labels == cv2.GC_FGD):
        return [contour]
    cv2.grabCut(crop, labels, None, np.zeros((1, 65)), np.zeros((1, 65)),
                ANNOTATION_PARAMS["grabcut_iterations"], cv2.GC_INIT_WITH_MASK)
    mask = np.isin(labels, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    mask &= cv2.dilate(opened, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c + [x0, y0] for c in contours if cv2.contourArea(c) >= ANNOTATION_PARAMS["minimum_pixels"]]


def propose_instances(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    saturation, value = hsv[:, :, 1], hsv[:, :, 2]
    p = ANNOTATION_PARAMS
    board = np.zeros(bgr.shape[:2], np.uint8)
    cv2.fillPoly(board, [np.array(p["board_polygon"], np.int32)], 1)
    search = np.zeros_like(board)
    x0, y0, x1, y1 = p["black_search_xyxy"]
    search[y0:y1, x0:x1] = 1
    masks = {
        "black": (saturation < p["black_max_s"]) & (value < p["black_max_v"]) & (search > 0),
        "white": (saturation < p["white_max_s"]) & (value > p["white_min_v"]) & (board > 0),
    }
    objects = []
    for body_color, foreground in masks.items():
        binary = cv2.morphologyEx(foreground.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [part for c in contours if cv2.contourArea(c) >= p["minimum_pixels"]
                    for part in refine_foreground(bgr, c)]
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            if (area < p["minimum_pixels"] or min(w, h) < p["minimum_side"]
                    or board[y+h//2, x+w//2] == 0):
                continue
            perimeter = cv2.arcLength(contour, True)
            rect = cv2.minAreaRect(contour)
            rect_fill = area / max(1, rect[1][0]*rect[1][1])
            approx = cv2.approxPolyDP(contour, perimeter*.02, True)
            mask = np.zeros_like(board)
            cv2.drawContours(mask, [contour], -1, 1, -1)
            ellipse_mask = np.zeros_like(board)
            if len(contour) >= 5:
                cv2.ellipse(ellipse_mask, cv2.fitEllipse(contour), 1, -1)
            ellipse_iou = float(np.count_nonzero(mask & ellipse_mask) / max(1, np.count_nonzero(mask | ellipse_mask)))
            aspect = max(rect[1]) / max(1, min(rect[1]))
            if rect_fill >= .86 or (rect_fill >= .80 and aspect >= 1.20):
                shape = "B"
            elif ellipse_iou >= .945 and len(approx) >= 8:
                shape = "C"
            else:
                shape = "H"
            points, roundtrip = None, 0.
            for epsilon in (.006, .003, .001, 0.):
                candidate = cv2.approxPolyDP(contour, perimeter*epsilon, True).reshape(-1, 2)
                raster = np.zeros_like(board)
                cv2.fillPoly(raster, [candidate], 1)
                score = np.count_nonzero(mask & raster) / max(1, np.count_nonzero(mask | raster))
                if score >= p["polygon_roundtrip_iou"]:
                    points, roundtrip = candidate, float(score)
                    break
            if points is None:
                raise ValueError("Cannot encode a proposed contour accurately")
            objects.append(dict(body_color=body_color, shape=shape, bbox_xyxy=[x, y, x+w, y+h],
                polygon_px=points.tolist(), pixels=int(mask.sum()), polygon_roundtrip_iou=roundtrip,
                features=dict(rect_fill=float(rect_fill), ellipse_iou=ellipse_iou,
                              approx_vertices=len(approx), aspect=float(aspect)),
                review_required=True, reasons=["oversized_or_touching"] if max(w, h) > p["maximum_side"] else []))
    objects.sort(key=lambda obj: (obj["bbox_xyxy"][1], obj["bbox_xyxy"][0]))
    for index, obj in enumerate(objects):
        obj["instance_index"] = index
    return objects


def render_annotation(bgr, objects):
    image = bgr.copy()
    colors = {"B": (50, 220, 50), "C": (240, 170, 20), "H": (200, 50, 220)}
    for obj in objects:
        color = colors[obj["shape"]]
        points = np.array(obj["polygon_px"], np.int32)
        mask = np.zeros(image.shape[:2], np.uint8)
        cv2.fillPoly(mask, [points], 1)
        image[mask > 0] = (image[mask > 0]*.65 + np.array(color)*.35).astype(np.uint8)
        cv2.polylines(image, [points], True, color, 1)
        x, y, _, _ = obj["bbox_xyxy"]
        cv2.putText(image, f"{obj['instance_index']}:{obj['shape']}", (x, max(12, y-3)),
                    cv2.FONT_HERSHEY_SIMPLEX, .43, color, 1)
    return image


def run(args):
    from .learning import read_yaml, write_yaml, sha256
    capture = args.capture.expanduser().resolve(strict=True)
    source = read_yaml(capture / "capture_manifest.yaml")
    if source.get("status") != "stopped" or not source.get("records"):
        raise ValueError("Use a stopped capture with committed source images")
    output = args.out.expanduser().resolve()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(20261211)
    output.mkdir(parents=True, exist_ok=False)
    (output / "overlays").mkdir()
    records, counts, rows = [], Counter(), []
    for i, item in enumerate(source["records"]):
        path = capture / item["image"]
        if sha256(path) != item["png_sha256"]:
            raise ValueError(f"Changed source: {path}")
        bgr = cv2.imread(str(path))
        objects = propose_instances(bgr)
        counts.update(obj["shape"] for obj in objects)
        record = dict(image=item["image"], source_png_sha256=item["png_sha256"],
                      split=item["split"], scene_id=item["scene_id"], objects=objects,
                      annotation_status="draft_requires_review")
        records.append(record)
        shown = render_annotation(bgr, objects)
        cv2.imwrite(str(output / "overlays" / path.name), shown)
        cell = cv2.copyMakeBorder(shown, 24, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
        cv2.putText(cell, f"Frame {i+1:03d} | draft | {len(objects)} instances", (8, 17),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
        rows.append(cell)
        if len(rows) == 9 or i == len(source["records"])-1:
            while len(rows) % 3:
                rows.append(np.zeros_like(cell))
            sheet = np.vstack([np.hstack(rows[j:j+3]) for j in range(0, len(rows), 3)])
            cv2.imwrite(str(output / f"review-{i//9+1:02d}.jpg"), sheet)
            rows = []
    report = dict(schema="robot1-real-annotation-draft-v1", status="draft_requires_review",
        source_capture=str(capture), source_manifest_sha256=sha256(capture / "capture_manifest.yaml"),
        parameters=ANNOTATION_PARAMS, classes=["B", "C", "H"], images=len(records),
        proposed_instances_by_class=dict(counts), independent_ground_truth_available=False,
        classification_method="RGB silhouette heuristics; requires visual review",
        records=records)
    write_yaml(output / "annotations.yaml", report)
    print(f"Drafts: {len(records)} images, {sum(counts.values())} objects. Review: {output}")


def finalize(args):
    """Apply explicit visual-review decisions and export only complete reviewed frames."""
    import shutil
    from .learning import read_yaml, write_yaml, sha256
    draft_path, review_path = args.annotations.resolve(strict=True), args.review.resolve(strict=True)
    draft, review = read_yaml(draft_path), read_yaml(review_path)
    if review.get("source_annotations_sha256") != sha256(draft_path):
        raise ValueError("Review must refer to the exact inspected annotation draft")
    if review.get("reviewer") != "assistant_visual_review" or not review.get("accepted_groups"):
        raise ValueError("Explicit visual-review decisions are required; automatic drafts are not ground truth")
    splits = {record["split"] for record in draft["records"]}
    if len(splits) != 1 or not splits <= {"train", "val", "test"}:
        raise ValueError("Preserve a single valid source-session split")
    split = next(iter(splits))
    output = args.out.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    for folder in (f"images/{split}", f"labels/{split}", f"instance_masks/{split}", "overlays"):
        (output / folder).mkdir(parents=True)
    capture = Path(draft["source_capture"])
    accepted, held, counts, cells = [], [], Counter(), []
    for number, record in enumerate(draft["records"], 1):
        groups = [g for g in review["accepted_groups"] if g["frames"][0] <= number <= g["frames"][1]]
        if not groups:
            held.append(dict(frame=number, image=record["image"], reason=review["hold_reasons"].get(number, "not_approved_for_training")))
            continue
        if len(groups) != 1:
            raise ValueError(f"Overlapping review groups for frame {number}")
        group = groups[0]
        objects = [dict(o) for o in record["objects"]]
        expected = group["objects"]
        if len(objects) != len(expected):
            held.append(dict(frame=number, image=record["image"], reason="instance_count_differs_from_visual_review"))
            continue
        centers = np.array([[(o["bbox_xyxy"][0]+o["bbox_xyxy"][2])/2,
                             (o["bbox_xyxy"][1]+o["bbox_xyxy"][3])/2] for o in objects])
        from scipy.optimize import linear_sum_assignment
        distances = np.linalg.norm(centers[:, None, :] - np.array([o["near_px"] for o in expected])[None, :, :], axis=2)
        rows, columns = linear_sum_assignment(distances)
        if any(distances[i, j] > group.get("maximum_center_distance_px", 30) for i, j in zip(rows, columns)):
            held.append(dict(frame=number, image=record["image"], reason="layout_differs_from_visual_review"))
            continue
        for i, j in zip(rows, columns):
            shape = expected[j]["shape"]
            if shape not in ("B", "C", "H"):
                raise ValueError("Review classes must be B/C/H")
            objects[i].update(shape=shape, review_required=False, class_source="assistant_visual_review")
        source = capture / record["image"]
        if sha256(source) != record["source_png_sha256"]:
            raise ValueError(f"Changed source: {source}")
        bgr = cv2.imread(str(source))
        height, width = bgr.shape[:2]
        instance = np.zeros((height, width), np.uint16)
        lines = []
        overlap_pixels = 0
        for index, obj in enumerate(objects, 1):
            points = np.array(obj["polygon_px"], np.int32)
            if len(points) < 3 or np.any(points < 0) or np.any(points >= [width, height]):
                raise ValueError("Invalid original-pixel polygon")
            mask = np.zeros((height, width), np.uint8)
            cv2.fillPoly(mask, [points], 1)
            overlap_pixels += int(np.count_nonzero((instance > 0) & (mask > 0)))
            instance[mask > 0] = index
            normalized = (points / [width, height]).reshape(-1)
            lines.append(str(("B", "C", "H").index(obj["shape"])) + " " + " ".join(f"{v:.8f}" for v in normalized))
        if overlap_pixels:
            held.append(dict(frame=number, image=record["image"], reason="overlapping_instance_polygons", pixels=overlap_pixels))
            continue
        shutil.copyfile(source, output / f"images/{split}" / source.name)
        (output / f"labels/{split}" / f"{source.stem}.txt").write_text("\n".join(lines)+"\n")
        if not cv2.imwrite(str(output / f"instance_masks/{split}" / source.name), instance):
            raise OSError("Could not write instance mask PNG")
        counts.update(o["shape"] for o in objects)
        accepted.append(dict(frame=number, image=source.name, source_png_sha256=record["source_png_sha256"],
                             source_split=record["split"], source_scene_id=record["scene_id"], objects=objects))
        shown = render_annotation(bgr, objects)
        cv2.imwrite(str(output / "overlays" / source.name), shown)
        cell = cv2.copyMakeBorder(shown, 24, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
        cv2.putText(cell, f"{number:03d} | AI reviewed | {len(objects)} instances", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
        cells.append(cell)
        if len(cells) == 9:
            cv2.imwrite(str(output / f"review-{(len(accepted)-1)//9+1:02d}.jpg"),
                        np.vstack([np.hstack(cells[i:i+3]) for i in range(0, 9, 3)]))
            cells = []
    if cells:
        while len(cells) % 3:
            cells.append(np.zeros_like(cells[0]))
        cv2.imwrite(str(output / f"review-{(len(accepted)-1)//9+1:02d}.jpg"),
                    np.vstack([np.hstack(cells[i:i+3]) for i in range(0, len(cells), 3)]))
    report = dict(schema="robot1-real-reviewed-annotations-v1", annotation_source="AI-reviewed CV-derived annotations",
        independent_ground_truth_available=False, human_verified=False, source_capture=str(capture),
        source_annotations_sha256=sha256(draft_path), review_decisions_sha256=sha256(review_path),
        annotation_ready=bool(accepted), training_ready=False, classes=["B", "C", "H"],
        split=split, split_policy="Preserve source session split; no random frame split",
        missing_requirements=["Combine independent reviewed train/val/test sessions", "YOLO26n-seg pretrained weights"],
        images=len(accepted), held_images=len(held), instances=sum(counts.values()), instances_by_class=dict(counts),
        records=accepted, held=held)
    write_yaml(output / "annotations.yaml", report)
    print(f"Reviewed export: {len(accepted)} images / {sum(counts.values())} objects; {len(held)} complete frames held. {output}")
