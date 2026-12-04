"""Audit committed samples, reproduce selected seeds, and save RGB/depth/mask contact sheets."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sqlite3
import tempfile

import cv2
import numpy as np

from .dataset import (CLASSES, atomic_yaml, build_manifest, check_manifest_compatibility, iter_samples,
                      yaml_bytes, make_renderer, manifest_id, read_manifest, render_sample, renderer_runtime,
                      scan, validate)
from .export import segment_label
from .raster import draw
from .paths import resource_path
from .taxonomy import ASSET_IDS, CLASS_SCHEMA

COLORS = np.array([(18, 18, 22), (0, 156, 236), (57, 204, 117), (228, 129, 45), (189, 105, 219),
                   (232, 205, 58), (206, 76, 112)], np.uint8)


def contact_tile(rgb, depth, mask, meta):
    # Show the same image-space region in all three views.
    overlay = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for obj in meta["objects"]:
        x0, y0, x1, y1 = obj["bbox_xyxy"]
        u, v = (int(round(n)) for n in obj["center_uv"])
        cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), (35, 220, 255), 1)
        cv2.drawMarker(overlay, (u, v), (240, 235, 20), cv2.MARKER_CROSS, 9, 2)
        cv2.putText(overlay, obj["class_name"], (x0, max(y0 - 3, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (25, 25, 25), 3, cv2.LINE_AA)
        cv2.putText(overlay, obj["class_name"], (x0, max(y0 - 3, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    h = meta["camera_height_m"]
    valid = np.isfinite(depth) & (depth > 0)
    relative = np.zeros(depth.shape, np.uint8)
    relative[valid] = (np.clip((h - depth[valid] + 0.025) / 0.16, 0, 1) * 255).astype(np.uint8)
    colored = cv2.applyColorMap(relative, cv2.COLORMAP_VIRIDIS)
    colored[~valid] = 0
    width = 256
    size = (width, round(width * mask.shape[0] / mask.shape[1]))
    body = np.hstack([cv2.resize(view, size, interpolation=cv2.INTER_AREA) for view in
                      (overlay, colored, COLORS[mask % len(COLORS)])])
    head = np.zeros((22, body.shape[1], 3), np.uint8)
    caption = f"#{meta['sample_id']}   scene {meta['scene_id']}   {meta['split']}   height {h:.3f} m"
    cv2.putText(head, caption, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack((head, body))


def write_sheet(folder, page, tiles):
    path = folder / f"contact-{page:03d}.jpg"
    if not cv2.imwrite(str(path), np.vstack(tiles)):
        raise OSError(f"cannot write {path}")


def unoccluded_pixels(obj, cam_from_work, camera, renderer):
    """Render this mesh alone in a tight pixel crop for a visible-fraction reference."""
    mesh = renderer.meshes[obj["asset_id"]]
    T = cam_from_work @ obj["T_work_from_object"]
    xyz = mesh.vertices.reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]
    uv = (xyz[:, :2] / xyz[:, 2, None]) * [camera["fx"], camera["fy"]] + [camera["cx"], camera["cy"]]
    x0, y0 = np.floor(uv.min(axis=0)).astype(int) - 1
    x1, y1 = np.ceil(uv.max(axis=0)).astype(int) + 2
    dims = (y1 - y0, x1 - x0)
    ids = np.zeros(dims, np.uint16)
    k = np.array([camera["fx"], camera["fy"], camera["cx"] - x0, camera["cy"] - y0])
    draw(mesh.vertices, np.zeros((len(mesh.vertices), 3), np.uint8), T, k, 1,
         np.zeros((*dims, 3), np.uint8), np.full(dims, np.inf, np.float32), ids)
    return np.count_nonzero(ids)


def check_geometry(depth, mask, meta, camera, scene):
    work_from_cam = np.asarray(meta["T_work_from_camera"])
    cam_from_work = np.asarray(meta["T_camera_from_work"])
    if (not np.allclose(work_from_cam @ cam_from_work, np.eye(4), atol=1e-7) or
            not np.allclose(meta["K_rect"], camera["K_rect"]) or
            abs(work_from_cam[2, 3] - meta["camera_height_m"]) > 1e-7):
        raise ValueError("inconsistent camera pose or calibration")
    footprints = []
    for obj in meta["objects"]:
        T = np.asarray(obj["T_work_from_object"])
        height = obj["dimensions_m"][2]
        yaw = obj["yaw_rad"]
        cs, sn = np.cos(yaw), np.sin(yaw)
        expected_R = [[cs, -sn, 0], [sn, cs, 0], [0, 0, 1]]
        if not np.allclose(T[:3, :3], expected_R) or abs(T[2, 3]) > 1e-7:
            raise ValueError("object is not resting upright on the surface")
        center = T @ [0, 0, height / 2, 1]
        if (not np.allclose(center[:3], obj["center_world_m"], atol=1e-7) or
                not np.allclose((cam_from_work @ center)[:3], obj["center_camera_m"], atol=1e-7)):
            raise ValueError("object center disagrees with CAD height and frames")
        fp = np.asarray(obj["footprint_work_m"], dtype=np.float32)
        if np.any(np.abs(fp) > np.array([0.25, 0.175]) - scene.get("edge_margin_m", 0.006) + 1e-6):
            raise ValueError("footprint exceeds placement ROI")
        for other in footprints:
            area, _ = cv2.intersectConvexConvex(fp, other)
            if area > 1e-8:
                raise ValueError("two physical footprints intersect")
        footprints.append(fp)
        v, u = np.nonzero(mask == obj["instance_id"])
        step = max(1, len(v) // 150)
        v, u = v[::step], u[::step]
        z = depth[v, u]
        points = np.column_stack(((u-camera["cx"])*z / camera["fx"],
                                  (v-camera["cy"])*z / camera["fy"], z))
        work = points @ work_from_cam[:3, :3].T + work_from_cam[:3, 3]
        tolerance = 0.0001
        if (work[:, 2].min() < -tolerance or work[:, 2].max() > height + tolerance or
                np.min(np.abs(work[:, 2] - height)) > tolerance):
            raise ValueError("backprojected ideal depth misses the object top or exceeds CAD bounds")
        if any(cv2.pointPolygonTest(fp, (float(x), float(y)), True) < -tolerance for x, y in work[:, :2]):
            raise ValueError("instance depth backprojects outside the object footprint")


def audit(data, out, expected, ref, min_iou=0.98, *, boundary_only=False):
    if type(expected) is not int or expected < 1 or not 0 < min_iou <= 1:
        raise ValueError("expected count must be positive and minimum IoU in (0,1]")
    manifest = read_manifest(data)
    records = scan(data, manifest, deep=True)
    if not records or records[0][0] != 0 or records[-1][1] != expected or any(
            a[1] != b[0] for a, b in zip(records, records[1:])):
        raise ValueError(f"expected exactly {expected} contiguous complete samples")
    local_manifest = build_manifest(manifest["camera"], manifest["scene"], ref.resolve(), manifest["seed"],
                                    manifest["shard_size"], manifest["variants"])
    compatibility = check_manifest_compatibility(manifest, local_manifest)
    renderer = make_renderer(manifest, ref)
    out.mkdir(parents=True, exist_ok=True)
    camera, scene = manifest["camera"], manifest["scene"]
    lo, hi = scene["height_min_m"], scene["height_max_m"]
    counts, splits, designs, asset_counts = Counter(), Counter(), Counter(), Counter()
    object_counts = Counter()
    body_colors = Counter()
    material = manifest.get("body_material_contract")
    height_min, height_max = float("inf"), 0.0
    poly_min, poly_sum, count = 1.0, 0.0, 0
    exposure_min, exposure_max = float("inf"), 0.0
    visible_min, partially_occluded = 1.0, 0
    scenes = images = 0
    empty_scenes = repeated_class_scenes = 0
    reproduce = sorted({0, expected // 2, expected - 1})
    show = set(np.linspace(0, expected - 1, min(expected, 100), dtype=int).tolist())
    tiles, page = [], 0
    prev_scene = prev_sig = prev_split = None
    with tempfile.TemporaryDirectory() as scratch, sqlite3.connect(str(Path(scratch) / "scene.db")) as unique:
        unique.execute("CREATE TABLE seen (signature BLOB PRIMARY KEY)")
        for sample in iter_samples(data):
            validate(sample, camera, scene)
            rgb, depth, mask, meta = sample
            if meta.get("body_material_contract") != material:
                raise ValueError(f"sample {meta['sample_id']} uses a different body material policy")
            check_geometry(depth, mask, meta, camera, scene)
            idx, scene_id = meta["sample_id"], meta["scene_id"]
            if idx != images:
                raise ValueError(f"sample sequence skipped or repeated {idx}")
            images += 1
            object_counts[len(meta["objects"])] += 1
            splits[meta["split"]] += 1
            h = meta["camera_height_m"]
            if not lo <= h <= hi or h + 1e-10 < scene["robot_max_height_m"] + scene["clearance_m"]:
                raise ValueError(f"camera height outside scene constraints at {idx}")
            height_min, height_max = min(height_min, h), max(height_max, h)
            # Geometry equality includes mask and ideal depth, so a camera or pose
            # change in an appearance variant is also detected.
            sig = sha256(yaml_bytes(meta["T_work_from_camera"]) + mask.tobytes() + depth.tobytes()).digest()
            if scene_id != prev_scene:
                try:
                    layout = sorted((o["asset_id"], o["T_work_from_object"]) for o in meta["objects"])
                    # Empty layouts all serialize as []; camera pose and
                    # ideal geometry distinguish their physical views. An
                    # identical empty view must stay within one scene's variants.
                    identity = (sha256(yaml_bytes(layout)).digest() if layout else
                                sha256(b"empty:" + yaml_bytes(meta["T_work_from_camera"]) + sig).digest())
                    unique.execute("INSERT INTO seen VALUES (?)", (identity,))
                except sqlite3.IntegrityError as exc:
                    raise ValueError(f"duplicate physical scene at {idx}") from exc
                scenes += 1
                empty_scenes += int(not layout)
                repeated_class_scenes += int(len({o["class_name"] for o in meta["objects"]}) < len(layout))
            elif sig != prev_sig or meta["split"] != prev_split:
                raise ValueError(f"variant changed physical scene/split at {idx}")
            prev_scene, prev_sig, prev_split = scene_id, sig, meta["split"]
            exposure_min, exposure_max = min(exposure_min, meta["exposure_gain"]), max(exposure_max, meta["exposure_gain"])
            for obj in meta["objects"]:
                if material is not None:
                    color = obj.get("body_color")
                    if color not in material["palette_rgb"] or obj["material_rgb"] != material["palette_rgb"][color]:
                        raise ValueError(f"sample {idx}, instance {obj['instance_id']} has an invalid body material")
                    body_colors[color] += 1
                if scene.get("backend", "cpu") == "mujoco":
                    area = renderer.unoccluded_pixels(obj, meta)
                else:
                    area = unoccluded_pixels(obj, np.asarray(meta["T_camera_from_work"]), camera, renderer)
                visible = obj["visible_pixels"] / area
                if visible > 1.00001:
                    raise ValueError("visible mask exceeds independently rendered full silhouette")
                visible_min = min(visible_min, visible)
                partially_occluded += int(visible < 0.99999)
                _, iou = segment_label(mask, obj, min_iou)
                counts[obj["class_name"]] += 1
                asset_counts[obj["asset_id"]] += 1
                designs[str(obj.get("label_design_id"))] += 1
                count += 1
                poly_min = min(poly_min, iou)
                poly_sum += iou
            if idx in reproduce:
                replay = render_sample(renderer, manifest, idx)
                if any(not np.array_equal(a, b, equal_nan=True) for a, b in zip(sample[:3], replay[:3])) or (
                        yaml_bytes(replay[3]) != yaml_bytes(meta)):
                    raise ValueError(f"seed reproduction failed at {idx}")
            if idx in show:
                tiles.append(contact_tile(rgb, depth, mask, meta))
                if len(tiles) == 5:
                    write_sheet(out, page, tiles)
                    tiles, page = [], page + 1
        if tiles:
            write_sheet(out, page, tiles)
    missing_classes = sorted(set(CLASSES) - set(counts))
    missing_splits = sorted({"train", "val", "test"} - set(splits))
    if not boundary_only and missing_classes:
        raise ValueError("missing classes: " + str(set(CLASSES) - set(counts)))
    if not boundary_only and missing_splits:
        raise ValueError("at least one dataset split is empty")
    if scenes > 1 and lo < hi and height_min == height_max:
        raise ValueError("configured variable height did not vary")
    report = dict(passed=True, validation_scope="boundary_only" if boundary_only else "full_dataset",
                  full_dataset_qa_passed=not boundary_only,
                  missing_classes=missing_classes, missing_splits=missing_splits,
                  class_schema=CLASS_SCHEMA, class_names=list(CLASSES),
                  support_plane_verified=scene["support_plane_verified"],
                  support_plane_z_m=scene["support_plane_z_m"],
                  support_plane_source=scene["support_plane_source"],
                  asset_coverage_required=False, asset_ids=list(ASSET_IDS), instances_by_asset=dict(asset_counts),
                  missing_assets=sorted(set(ASSET_IDS) - set(asset_counts)),
                  all_source_assets_observed=not bool(set(ASSET_IDS) - set(asset_counts)),
                  camera_source=camera["source"], manifest_sha256=manifest_id(manifest),
                  renderer_sha256=local_manifest["renderer_sha256"], renderer_runtime=renderer_runtime(),
                  manifest_compatibility=compatibility,
                  image_size=[camera["width"], camera["height"]], images=images, physical_scenes=scenes,
                  appearance_variants_per_scene=manifest["variants"], instances=count, instances_by_class=counts,
                  images_by_split=splits, images_by_object_count=dict(object_counts),
                  empty_physical_scenes=empty_scenes, repeated_class_physical_scenes=repeated_class_scenes,
                  duplicate_layout_checks=scenes,
                  empty_layout_identity="camera_transform_and_ideal_depth_mask",
                  instances_by_label_design=designs,
                  camera_height_observed_m=[height_min, height_max],
                  minimum_polygon_iou=poly_min if count else None,
                  mean_polygon_iou=poly_sum / count if count else None, reproduced_sample_ids=reproduce,
                  minimum_visible_fraction=visible_min if count else None,
                  partially_occluded_instances=partially_occluded,
                  exposure_gain_observed=[exposure_min, exposure_max],
                  grid_checks=images, depth_backprojection_and_pose_checks=count,
                  shard_sha256_checks=len(records), contact_sheet_images=len(show))
    if material is not None:
        report.update(body_material_contract=material, instances_by_body_color=dict(body_colors))
    atomic_yaml(out / "report.yaml", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--reference", type=Path, default=resource_path("assets/reference"))
    p.add_argument("--minimum-iou", type=float, default=0.98)
    p.add_argument("--boundary-only", action="store_true",
                   help="validate a scoped boundary set; does not grant full-dataset QA or require all 3 shapes/3 splits")
    args = p.parse_args()
    print(yaml_bytes(audit(args.data, args.out, args.count, args.reference, args.minimum_iou,
                           boundary_only=args.boundary_only)).decode("utf-8"), end="")


if __name__ == "__main__":
    main()
