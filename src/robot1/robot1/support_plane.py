"""Supply-plane fitting and unclassified depth candidates on canonical RGB pixels."""
import cv2
import numpy as np


def _reject(reason):
    return dict(valid=False, reason=reason)


def plane_frame(plane):
    """Return work-from-plane: +Z is the upward unit normal, +X follows work X."""
    normal = np.asarray(plane["normal_work"], dtype=float)
    offset = float(plane["offset_m"])
    if (normal.shape != (3,) or not np.isfinite(normal).all() or not np.isfinite(offset)
            or not np.isclose(np.linalg.norm(normal), 1, atol=1e-6) or normal[2] <= 0):
        raise ValueError("invalid_support_plane")
    x = np.array([1., 0., 0.]) - normal * normal[0]
    x /= np.linalg.norm(x)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack((x, np.cross(normal, x), normal))
    transform[:3, 3] = -offset * normal
    return transform


def _points(depth_m, k_rect, transform, roi_polygon_px):
    depth = np.asarray(depth_m)
    k, tf = np.asarray(k_rect, dtype=float), np.asarray(transform, dtype=float)
    if depth.ndim != 2 or min(depth.shape) <= 0 or k.size != 9 or tf.shape != (4, 4):
        raise ValueError("grid_or_calibration_mismatch")
    k = k.reshape(3, 3)
    expected = [[k[0, 0], 0, k[0, 2]], [0, k[1, 1], k[1, 2]], [0, 0, 1]]
    if (not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k, expected) or not np.isfinite(tf).all()
            or not np.allclose(tf[3], [0, 0, 0, 1])
            or not np.allclose(tf[:3, :3].T @ tf[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(tf[:3, :3]), 1, atol=1e-6)):
        raise ValueError("invalid_calibration")
    polygon = np.asarray(roi_polygon_px, dtype=float)
    if (polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3
            or not np.isfinite(polygon).all() or polygon.min() < 0
            or np.any(polygon[:, 0] > depth.shape[1]-1)
            or np.any(polygon[:, 1] > depth.shape[0]-1)
            or cv2.contourArea(polygon.astype(np.float32)) < 1):
        raise ValueError("invalid_support_roi")
    roi = np.zeros(depth.shape, np.uint8)
    cv2.fillPoly(roi, [np.rint(polygon).astype(np.int32)], 1)
    valid = roi.astype(bool) & np.isfinite(depth) & (depth > 0)
    v, u = np.nonzero(valid)
    z = depth[v, u].astype(float)
    camera = np.column_stack(((u-k[0, 2])*z/k[0, 0], (v-k[1, 2])*z/k[1, 1], z))
    world = camera @ tf[:3, :3].T + tf[:3, 3]
    return world, v, u, roi


def fit_support_plane(depth_m, k_rect, T_work_from_camera, roi_polygon_px, *,
                      distance_threshold_m=.003, min_inlier_ratio=.8, max_rms_m=.002,
                      max_tilt_rad=np.deg2rad(15), max_points=12000, iterations=160, seed=0):
    """RANSAC on an operator-confirmed empty ROI; no X/Y origin or yaw is inferred.

    These defaults are numerical fit gates. The caller records empty-board and
    calibration evidence and independently checks the resulting plane against A.
    """
    values = [distance_threshold_m, min_inlier_ratio, max_rms_m, max_tilt_rad]
    if (not np.isfinite(values).all() or min(distance_threshold_m, max_rms_m) <= 0
            or not 0 < min_inlier_ratio <= 1 or not 0 < max_tilt_rad < np.pi/2
            or type(max_points) is not int or max_points < 32
            or type(iterations) is not int or not 1 <= iterations <= 10000):
        return _reject("invalid_plane_fit_limits")
    try:
        points, _, _, roi = _points(depth_m, k_rect, T_work_from_camera, roi_polygon_px)
    except (ValueError, TypeError, KeyError) as error:
        return _reject(str(error))
    fraction = float(len(points) / max(1, np.count_nonzero(roi)))
    if len(points) < 32 or fraction < .6:
        return _reject("insufficient_support_depth")
    rng = np.random.default_rng(seed)
    count = len(points)
    if count > max_points:
        points = points[rng.choice(count, max_points, replace=False)]
    best, score = None, 0
    for _ in range(iterations):
        sample = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(sample[1]-sample[0], sample[2]-sample[0])
        length = np.linalg.norm(normal)
        if length <= 1e-10:
            continue
        normal /= length
        if normal[2] < 0:
            normal *= -1
        if normal[2] < np.cos(max_tilt_rad):
            continue
        selected = abs(np.einsum("ij,j->i", points-sample[0], normal)) <= distance_threshold_m
        if int(selected.sum()) > score:
            best, score = selected, int(selected.sum())
    if best is None or score < max(32, min_inlier_ratio * len(points)):
        return _reject("support_plane_inliers_insufficient")
    for _ in range(3):
        centroid = points[best].mean(axis=0)
        centered = points[best]-centroid
        if np.linalg.matrix_rank(centered) < 2:
            return _reject("support_plane_span_insufficient")
        normal = np.linalg.svd(centered, full_matrices=False)[2][-1]
        if normal[2] < 0:
            normal *= -1
        offset = -float(centroid @ normal)
        residual = abs(np.einsum("ij,j->i", points, normal)+offset)
        best = residual <= distance_threshold_m
        if best.sum() < max(32, min_inlier_ratio * len(points)):
            return _reject("support_plane_inliers_insufficient")
    rms = float(np.sqrt(np.mean(residual[best]**2)))
    tilt = float(np.arccos(np.clip(normal[2], -1, 1)))
    if tilt > max_tilt_rad:
        return _reject("support_plane_tilt_exceeded")
    if rms > max_rms_m:
        return _reject("support_plane_residual_exceeded")
    return dict(valid=True, reason="", normal_work=normal.tolist(), offset_m=offset,
                method="ransac", points=len(points), input_valid_points=count,
                inliers=int(best.sum()), inlier_fraction=float(best.mean()),
                valid_depth_fraction=fraction, residual_rms_m=rms,
                residual_p95_m=float(np.percentile(residual[best], 95)), normal_tilt_rad=tilt,
                distance_threshold_m=float(distance_threshold_m), min_inlier_ratio=float(min_inlier_ratio),
                max_rms_m=float(max_rms_m), max_tilt_rad=float(max_tilt_rad),
                roi_polygon_px=np.asarray(roi_polygon_px, float).tolist())


def depth_candidates(depth_m, k_rect, T_work_from_camera, plane, roi_polygon_px, *,
                     min_height_m=.004, max_height_m=.3, min_component_pixels=32):
    """Remove a verified plane without YOLO; components remain UNKNOWN candidates."""
    if (not np.isfinite([min_height_m, max_height_m]).all()
            or not 0 < min_height_m < max_height_m
            or type(min_component_pixels) is not int or min_component_pixels < 3):
        return _reject("invalid_depth_candidate_limits")
    try:
        plane_frame(plane)
        points, v, u, roi = _points(depth_m, k_rect, T_work_from_camera, roi_polygon_px)
        normal, offset = np.asarray(plane["normal_work"]), float(plane["offset_m"])
    except (ValueError, TypeError, KeyError) as error:
        return _reject(str(error))
    heights = points @ normal + offset
    above = (heights >= min_height_m) & (heights <= max_height_m)
    binary = np.zeros(roi.shape, np.uint8)
    binary[v[above], u[above]] = 1
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    candidates = []
    for label in range(1, count):
        x, y, width, height, pixels = map(int, stats[label])
        if pixels < min_component_pixels:
            continue
        selected = labels[v, u] == label
        candidates.append(dict(candidate_index=len(candidates), status="UNKNOWN",
            reason="unclassified_depth_component;shape_support_pose_and_grasp_unverified",
            bbox_xyxy_px=[x, y, x+width, y+height], valid_depth_pixels=pixels,
            height_range_m=np.percentile(heights[selected], [5, 95]).tolist(),
            observed_surface_center_work_m=np.median(points[selected], axis=0).tolist(),
            center_semantics="visible_surface_median_not_geometric_center_or_TCP"))
    return dict(valid=True, reason="", method="plane_removal_connected_components",
                candidates=candidates, candidate_count=len(candidates),
                valid_depth_fraction=float(len(points) / max(1, np.count_nonzero(roi))),
                limitations=["touching_objects_can_merge", "depth_holes_can_split_or_hide_objects"],
                min_height_m=float(min_height_m), max_height_m=float(max_height_m))
