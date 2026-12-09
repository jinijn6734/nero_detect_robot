"""Estimate geometric centers from aligned depth, an instance mask and a calibrated work frame."""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .paths import resource_path
from .taxonomy import ASSET_IDS, SHAPE_CLASSES


DIMENSIONS_SOURCE = "rgbd_shape_fit_verified_support_plane"
DIMENSION_MEASURE_AXES = {
    "B": {"length": 0, "width": 1, "height": 2},
    "C": {"diameter": 0, "height": 2},
    "H": {"across_flats": 0, "across_corners": 1, "height": 2},
}


def _reject(reason):
    return {"valid": False, "reason": reason}


def _hexagon(contour):
    # Opposite support lines of a regular hexagon form three strips.
    # Mesh H1..H3 have one pair of flats normal to the object x-axis.
    angles = np.deg2rad(np.arange(0, 60, 0.5))[:, None] + np.arange(3)[None, :] * np.pi/3
    normals = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    projected = np.einsum("vd,akd->avk", contour, normals)
    low, high = projected.min(axis=1), projected.max(axis=1)
    widths = high - low
    best = int(widths.sum(axis=1).argmin())
    mid = (low[best] + high[best]) / 2
    xy = np.linalg.lstsq(normals[best], mid, rcond=None)[0]
    return xy, float(angles[best, 0]), widths[best]


def _fit_outline(contour, family, resolution):
    if family == "B":
        (x, y), (w, h), deg = cv2.minAreaRect(contour.astype("float32"))
        yaw = np.deg2rad(deg if w >= h else deg+90)
        xy = np.array([x, y])
        widths = np.array(sorted((w, h)))
        period = np.pi/2 if abs(w - h) <= 2*resolution else np.pi
        axes = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        local = (contour - xy) @ axes.T
        residual = np.min(abs(abs(local) - widths[::-1]/2), axis=1)
        corners = cv2.boxPoints(((x, y), (w, h), deg)).astype(float)
        dims_xy, area = widths[::-1], w*h
        yaw = float(yaw % period)
    if family == "C":
        # Fit circle to samples on the exterior only. Centering improves conditioning
        # when the work frame is far from the optical axis.
        origin = contour.mean(axis=0)
        p = contour - origin
        fit = np.linalg.lstsq(np.column_stack([2*p, np.ones(len(p))]),
                              np.einsum("ij,ij->i", p, p), rcond=None)[0]
        xy = origin + fit[:2]
        diameter = 2 * np.median(np.linalg.norm(contour - xy, axis=1))
        angles = np.sort(np.arctan2(contour[:, 1]-xy[1], contour[:, 0]-xy[0]))
        if np.max(np.diff(np.r_[angles, angles[0]+2*np.pi])) > .30:
            return _reject("incomplete_circle_outline")
        widths = np.array([diameter])
        residual = abs(np.linalg.norm(contour - xy, axis=1) - diameter/2)
        corners, dims_xy, area, yaw, period = None, [diameter]*2, np.pi*(diameter/2)**2, None, None
    if family == "H":
        xy, yaw, widths = _hexagon(contour)
        across_flats = float(np.mean(widths))
        if np.ptp(widths) > max(2*resolution, .035*across_flats):
            return _reject("irregular_hexagon_outline")
        normals = np.column_stack((np.cos(yaw + np.arange(3)*np.pi/3),
                                   np.sin(yaw + np.arange(3)*np.pi/3)))
        residual = np.min(abs(abs((contour - xy) @ normals.T) - across_flats/2), axis=1)
        angles = yaw + np.pi/6 + np.arange(6)*np.pi/3
        corners = xy + across_flats/np.sqrt(3)*np.column_stack((np.cos(angles), np.sin(angles)))
        dims_xy, area, period = [across_flats, 2*across_flats/np.sqrt(3)], np.sqrt(3)/2*across_flats**2, np.pi/3
    if min(widths) < 6*resolution:
        return _reject("outline_below_resolution")
    # These are estimator quality gates, not measured physical accuracy limits.
    if np.percentile(residual, 95) > max(1.75*resolution, .025*min(widths)):
        return _reject("outline_fit_residual")
    if corners is not None and any(np.linalg.norm(contour - p, axis=1).min() >
                                  max(3*resolution, .05*min(widths)) for p in corners):
        return _reject("missing_outline_corners")
    return dict(valid=True, xy=xy, yaw=yaw, widths=widths, dimensions_xy=dims_xy,
                fitted_area=area, yaw_period=period, fit_residual_p95_m=float(np.percentile(residual, 95)))


def estimate(depth_m, instance_mask, k_rect, T_work_from_camera, class_name, dimensions_m=None,
             *, support_plane_z_m=None, support_plane=None):
    """Measure a supported shape; a supplied plane uses its normal as the height axis.

    A box can rest on any complete rectangular face. C/H require their observed
    end-face outline; curved or side-facing observations remain invalid. This
    returns measured geometry, never an asset identity, mass center or grasp.
    """
    if support_plane is None:
        return _estimate_horizontal(depth_m, instance_mask, k_rect, T_work_from_camera,
                                    class_name, dimensions_m, support_plane_z_m=support_plane_z_m)
    if support_plane_z_m is not None:
        return _reject("conflicting_support_plane_inputs")
    from .support_plane import plane_frame
    try:
        work_from_plane = plane_frame(support_plane)
        work_from_camera = np.asarray(T_work_from_camera, float)
        if work_from_camera.shape != (4, 4):
            return _reject("missing_calibration")
        plane_from_work = np.linalg.inv(work_from_plane)
    except (ValueError, TypeError, KeyError, np.linalg.LinAlgError):
        return _reject("invalid_support_plane")
    result = _estimate_horizontal(depth_m, instance_mask, k_rect,
                                  plane_from_work @ work_from_camera, class_name,
                                  dimensions_m, support_plane_z_m=0.)
    if not result["valid"]:
        return result
    center_plane = np.asarray(result["center_world_m"])
    center_work = work_from_plane[:3, :3] @ center_plane + work_from_plane[:3, 3]
    top_plane = center_plane.copy()
    top_plane[2] = result["top_height_m"]
    top_work = work_from_plane[:3, :3] @ top_plane + work_from_plane[:3, 3]
    result["center_world_m"] = center_work.tolist()
    result["top_height_m"] = float(top_work[2])
    if result["yaw_rad"] is not None:
        yaw = result["yaw_rad"]
        direction = work_from_plane[:3, :3] @ [np.cos(yaw), np.sin(yaw), 0]
        result["yaw_rad"] = float(np.arctan2(direction[1], direction[0]) % result["yaw_period_rad"])
    result["support_plane"] = dict(normal_work=list(support_plane["normal_work"]),
                                    offset_m=float(support_plane["offset_m"]))
    result["support_pose_scope"] = ("observed_rectangular_support_face" if class_name == "B"
                                     else "verified_end_face_outline_required")
    return result


def _estimate_horizontal(depth_m, instance_mask, k_rect, T_work_from_camera, class_name, dimensions_m=None,
                         *, support_plane_z_m=None):
    """Fit an upright B/C/H shape without a CAD size prior, in metres.

    The caller must verify the horizontal support plane in the calibrated work
    frame and pass its Z explicitly. Height is observed top Z minus support Z.
    Shape-fit agreement cannot prove the absence of every possible occlusion.
    The optional legacy dimensions argument is rejected rather than used.
    """
    if class_name not in SHAPE_CLASSES:
        return _reject("unknown_geometry")
    if dimensions_m is not None:
        return _reject("catalog_dimension_prior_not_supported")
    if support_plane_z_m is None:
        return _reject("missing_support_plane")
    if (isinstance(support_plane_z_m, bool) or not isinstance(support_plane_z_m, (int, float))
            or not np.isfinite(support_plane_z_m)):
        return _reject("invalid_support_plane")
    k = np.asarray(k_rect, dtype=float)
    tf = np.asarray(T_work_from_camera, dtype=float)
    if k.size != 9 or tf.shape != (4, 4):
        return _reject("missing_calibration")
    k = k.reshape(3, 3)
    if (not np.isfinite(k).all() or not np.isfinite(tf).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k, [[k[0, 0], 0, k[0, 2]], [0, k[1, 1], k[1, 2]], [0, 0, 1]])
            or not np.allclose(tf[3], [0, 0, 0, 1])
            or not np.allclose(tf[:3, :3].T @ tf[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(tf[:3, :3]), 1)):
        return _reject("invalid_calibration")
    if tf[2, 3] <= support_plane_z_m:
        return _reject("invalid_work_plane")
    if depth_m.ndim != 2 or depth_m.shape != instance_mask.shape:
        return _reject("grid_mismatch")
    v, u = np.nonzero(instance_mask)
    if len(v) < 32:
        return _reject("insufficient_mask")
    # Crop before filtering to keep computation proportional to instance size.
    x0, x1, y0, y1 = u.min(), u.max()+1, v.min(), v.max()+1
    if x0 == 0 or y0 == 0 or x1 == depth_m.shape[1] or y1 == depth_m.shape[0]:
        return _reject("truncated_mask")
    mask = instance_mask[y0:y1, x0:x1].astype("uint8")
    components, _ = cv2.connectedComponents(mask)
    if components != 2:
        return _reject("disconnected_mask")
    inner = cv2.erode(mask, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    z = depth_m[v, u].astype(float)
    ok = np.isfinite(z) & (z > 0)
    if ok.sum() < max(32, .65*len(z)):
        return _reject("insufficient_depth")
    u, v, z = u[ok], v[ok], z[ok]
    sunits = np.column_stack([(u-k[0, 2])/k[0, 0], (v-k[1, 2])/k[1, 1], np.ones(len(z))])
    world = (sunits*z[:, None]) @ tf[:3, :3].T + tf[:3, 3]
    inners = inner[v-y0, u-x0].astype(bool)
    inner_z = world[inners, 2]
    if len(inner_z) < 20:
        return _reject("insufficient_interior")
    # A broad upper quantile ignores vertical sides and isolated flying pixels.
    level = np.quantile(inner_z, .75)
    plane = inners & (abs(world[:, 2] - level) < .003)
    if plane.sum() < max(20, .65*inners.sum()):
        return _reject("weak_top_plane")
    P = world[plane]
    origin_xy = P[:, :2].mean(axis=0)
    A = np.column_stack([P[:, :2]-origin_xy, np.ones(len(P))])
    if np.linalg.matrix_rank(A) < 3:
        return _reject("insufficient_top_plane_span")
    slope_x, slope_y, plane_height = np.linalg.lstsq(A, P[:, 2], rcond=None)[0]
    if np.hypot(slope_x, slope_y) > np.tan(np.deg2rad(6)):
        return _reject("tilted_top")
    slopes = np.array([slope_x, slope_y])
    plane_intercept = plane_height - origin_xy @ slopes
    plane_residual = world[:, 2] - world[:, :2] @ slopes - plane_intercept
    if np.sqrt(np.mean(plane_residual[plane]**2)) > .0015:
        return _reject("top_plane_fit_residual")
    top = abs(plane_residual) <= .003
    top_image = np.zeros_like(mask)
    top_image[v[top]-y0, u[top]-x0] = 1
    outlines, _ = cv2.findContours(top_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not outlines:
        return _reject("insufficient_top_outline")
    largest = max(outlines, key=cv2.contourArea)
    if cv2.contourArea(largest) < .90*sum(cv2.contourArea(item) for item in outlines):
        return _reject("fragmented_top_outline")
    boundary = largest.reshape(-1, 2)
    if len(boundary) < 12:
        return _reject("insufficient_top_outline")
    # Intersect contour rays with the fitted top plane. This avoids using
    # mixed depths where the visible top meets a side or a hole.
    pixels = boundary + [x0, y0]
    def intersect(uv):
        rays = np.column_stack([(uv[:, 0]-k[0, 2])/k[0, 0], (uv[:, 1]-k[1, 2])/k[1, 1],
                                np.ones(len(uv))]) @ tf[:3, :3].T
        denominator = rays[:, 2] - rays[:, :2] @ slopes
        if np.any(denominator >= -.01):
            raise ValueError("invalid_work_plane")
        distance = (plane_intercept - tf[2, 3] + tf[:2, 3] @ slopes) / denominator
        if np.any(distance <= 0):
            raise ValueError("invalid_work_plane")
        return tf[:2, 3] + rays[:, :2]*distance[:, None]
    try:
        contour = intersect(pixels)
        resolution = max(float(np.linalg.norm(intersect(pixels + delta) - contour, axis=1).max())
                         for delta in ([1, 0], [0, 1]))
    except ValueError as error:
        return _reject(str(error))
    fitted = _fit_outline(contour, class_name, resolution)
    if not fitted["valid"]:
        return fitted
    area = cv2.contourArea(contour.astype("float32"))
    area_fraction = area/fitted["fitted_area"]
    convex_area = cv2.contourArea(cv2.convexHull(contour.astype("float32")))
    if area_fraction < .90 or area_fraction > 1.10 or area < .95*convex_area:
        return _reject("incomplete_or_inconsistent_outline")
    xy, yaw = fitted["xy"], fitted["yaw"]
    top_height = float(xy @ slopes + plane_intercept)
    height = top_height - support_plane_z_m
    if height <= .003:
        return _reject("top_not_above_support_plane")
    center = np.r_[xy, support_plane_z_m + height/2]
    camera_center = tf[:3, :3].T @ (center - tf[:3, 3])
    return dict(valid=True, class_name=class_name, center_world_m=center.tolist(),
                center_camera_m=camera_center.tolist(), yaw_rad=yaw, top_height_m=float(top_height),
                dimensions_m=[float(value) for value in (*fitted["dimensions_xy"], height)],
                dimensions_source=DIMENSIONS_SOURCE, support_plane_z_m=float(support_plane_z_m),
                support_widths_m=np.asarray(fitted["widths"]).tolist(), observed_to_fit_area=float(area_fraction),
                observed_to_prior_area=None, outline_resolution_m=resolution,
                yaw_period_rad=fitted["yaw_period"], outline_fit_residual_p95_m=fitted["fit_residual_p95_m"],
                top_plane_residual_rms_m=float(np.sqrt(np.mean(plane_residual[plane]**2))),
                top_plane_points=int(plane.sum()))


def geometry_errors(result, truth):
    """Compare a completed fit with GT; no reference value enters estimation."""
    delta = (np.asarray(result["center_world_m"]) - truth["center_world_m"]) * 1000
    measured = dict(center_error_mm=float(np.linalg.norm(delta)), center_error_xyz_mm=delta.tolist())
    dimensions = np.asarray(truth["dimensions_m"], dtype=float).copy() if "dimensions_m" in truth else None
    truth_yaw = truth.get("yaw_rad")
    if truth.get("stable_pose_id"):
        # Source dimensions and pre-settling yaw remain immutable GT metadata.
        # Only the evaluator projects the final CAD pose into the support frame.
        rotation = np.asarray(truth["T_work_from_object"], float)[:3, :3]
        if result.get("support_plane"):
            from .support_plane import plane_frame
            rotation_support = plane_frame(result["support_plane"])[:3, :3].T @ rotation
        else:
            rotation_support = rotation
        vertical = int(np.argmax(abs(rotation_support[2])))
        if abs(rotation_support[2, vertical]) < .999 or (
                result["class_name"] in ("C", "H") and vertical != 2):
            dimensions, truth_yaw = None, None
            measured["geometry_metric_status"] = "unsupported_GT_support_pose; center_error_still_evaluated"
        elif dimensions is not None:
            horizontal = [axis for axis in range(3) if axis != vertical]
            if result["class_name"] == "B":
                horizontal.sort(key=lambda axis: dimensions[axis], reverse=True)
            dimensions = dimensions[horizontal + [vertical]]
            direction = rotation[:, horizontal[0]]
            truth_yaw = float(np.arctan2(direction[1], direction[0]))
            measured["geometry_metric_status"] = "final_CAD_pose_in_support_frame"
    if dimensions is not None:
        if result["class_name"] == "B":
            dimensions[:2] = np.sort(dimensions[:2])[::-1]
        delta = (np.asarray(result["dimensions_m"]) - dimensions) * 1000
        measured["max_axis_dimension_error_mm"] = float(np.max(abs(delta)))
        measured["dimension_error_mm"] = {name: float(delta[axis]) for name, axis in
                                           DIMENSION_MEASURE_AXES[result["class_name"]].items()}
    if result["yaw_rad"] is not None and truth_yaw is not None:
        if (result["class_name"] == "B" and "dimensions_m" in truth
                and not truth.get("stable_pose_id")
                and truth["dimensions_m"][1] > truth["dimensions_m"][0]):
            # B yaw follows the fitted long axis, not the source asset's X axis.
            truth_yaw += np.pi / 2
        period = result["yaw_period_rad"]
        delta = result["yaw_rad"] - truth_yaw
        measured["yaw_error_deg_modulo_shape_symmetry"] = float(abs(
            np.rad2deg((delta + period / 2) % period - period / 2)))
    return measured


def evaluate(data, reference):
    from .dataset import iter_samples, read_manifest, manifest_id
    manifest = read_manifest(data)
    scene = manifest.get("scene", {})
    support = None
    support_mode = "missing_support_plane"
    if scene.get("support_plane_verified") is True and scene.get("support_plane_source"):
        support = scene.get("support_plane_z_m")
        support_mode = "explicit_synthetic_support_plane"
    elif ("support_plane_verified" not in scene and manifest.get("format") == "robot1-rgbd-v1"
          and manifest.get("classes") == list(ASSET_IDS)
          and scene.get("backend", "cpu") in ("cpu", "mujoco")):
        # This adapter applies only to the preserved Robot 1 synthetic format;
        # it never registers a physical camera/support plane as verified.
        support, support_mode = 0.0, "legacy_robot1_synthetic_work_surface_z0"
    reasons = Counter()
    errors = []
    yaws = []
    per_class = {name: [] for name in SHAPE_CLASSES}
    per_asset = {name: [] for name in ASSET_IDS}
    class_totals, asset_totals = Counter(), Counter()
    class_rejections = {name: Counter() for name in SHAPE_CLASSES}
    dimension_errors = []
    center_axis_errors = {axis: [] for axis in ("x", "y", "z")}
    dimension_axis_errors = {name: {axis: [] for axis in DIMENSION_MEASURE_AXES[name]} for name in SHAPE_CLASSES}
    images = 0
    for _, depth, mask, meta in iter_samples(data):
        images += 1
        for truth in meta["objects"]:
            asset = truth.get("asset_id", truth["class_name"])
            name = truth["class_name"]
            if name in ASSET_IDS:
                name = name[0]
            class_totals[name] += 1
            asset_totals[asset] += 1
            result = estimate(depth, mask == truth["instance_id"], meta["K_rect"],
                              meta["T_work_from_camera"], name, support_plane_z_m=support)
            if not result["valid"]:
                reasons[result["reason"]] += 1
                class_rejections[name][result["reason"]] += 1
                continue
            measured = geometry_errors(result, truth)
            error = measured["center_error_mm"]
            errors.append(error)
            for axis, value in zip(center_axis_errors, measured["center_error_xyz_mm"]):
                center_axis_errors[axis].append(value)
            per_class[name].append(error)
            if asset in per_asset:
                per_asset[asset].append(error)
            if "max_axis_dimension_error_mm" in measured:
                dimension_errors.append(measured["max_axis_dimension_error_mm"])
                for axis, value in measured["dimension_error_mm"].items():
                    dimension_axis_errors[name][axis].append(value)
            if "yaw_error_deg_modulo_shape_symmetry" in measured:
                yaws.append(measured["yaw_error_deg_modulo_shape_symmetry"])
    if not images:
        raise ValueError("No committed samples found")
    def stats(values):
        if not values:
            return {"count": 0}
        return dict(count=len(values), mean=float(np.mean(values)), median=float(np.median(values)),
                    p95=float(np.percentile(values, 95)), minimum=float(np.min(values)), maximum=float(np.max(values)))
    instances = len(errors) + sum(reasons.values())
    def coverage(total, valid):
        return dict(ground_truth_instances=total, valid_centers=valid,
                    valid_center_fraction=valid / total if total else None)
    return dict(manifest_sha256=manifest_id(manifest), images=images, instances=instances,
                valid_centers=len(errors), valid_center_fraction=len(errors) / instances if instances else None,
                coverage_by_class={name: coverage(class_totals[name], len(per_class[name])) for name in SHAPE_CLASSES},
                coverage_by_asset={name: coverage(asset_totals[name], len(per_asset[name])) for name in ASSET_IDS},
                input_masks="synthetic_ground_truth", input_ids="synthetic_shape_ground_truth",
                depth="ideal_axial_m", dimensions_source=DIMENSIONS_SOURCE,
                support_plane_mode=support_mode, support_plane_z_m=support,
                quality_gate_scope="estimator configuration; not measured physical accuracy",
                occlusion_limit="A straight occlusion can form a smaller valid rectangle; fit agreement cannot prove full visibility.",
                camera_source=manifest["camera"]["source"], rejected_by_reason=dict(reasons),
                rejected_by_reason_and_class={name: dict(counts) for name, counts in class_rejections.items()},
                center_error_mm=stats(errors), center_error_mm_by_class={k: stats(v) for k,v in per_class.items()},
                center_error_mm_by_asset={k: stats(v) for k,v in per_asset.items()},
                center_axis_error_mm={axis: dict(signed=stats(values), absolute=stats(np.abs(values).tolist()))
                                      for axis, values in center_axis_errors.items()},
                dimension_measure_axes=DIMENSION_MEASURE_AXES,
                dimension_error_mm_by_class={name: {
                    axis: dict(signed=stats(values), absolute=stats(np.abs(values).tolist()))
                    for axis, values in axes.items()} for name, axes in dimension_axis_errors.items()},
                max_axis_dimension_error_mm=stats(dimension_errors),
                yaw_error_deg_modulo_shape_symmetry=stats(yaws))


def main():
    from .dataset import atomic_yaml, yaml_bytes
    p = argparse.ArgumentParser(description="Evaluate center fitting using ground-truth ID and mask.")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--reference", type=Path, default=resource_path("assets/reference"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = evaluate(args.data, args.reference)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_yaml(args.out, report)
    print(yaml_bytes(report).decode(), end="")


if __name__ == "__main__":
    main()
