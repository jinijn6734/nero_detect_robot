"""15 original sticker appearances and native, non-colliding MuJoCo decals."""
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from .paths import resource_path

LABEL_CLASSES = tuple(f"label_{family}{i}" for family in "NHF" for i in range(1, 6))
LABEL_SCHEMA = "robot1-label15-full-rgb-v1"
STICKER_SIDE_M = .035


def decision_label(class_name, confidence, threshold=.7):
    """Robot decision boundary; missing/uncertain observations stay UNKNOWN."""
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("decision threshold must be within [0,1]")
    if class_name is None or confidence is None:
        return "UNKNOWN"
    if class_name not in LABEL_CLASSES or not np.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("invalid 15-class label observation")
    return {"N": "Normal", "H": "Heavy", "F": "Fragile"}[class_name[6]] if confidence >= threshold else "UNKNOWN"


def _plane_patch(mesh, rng, *, side_only=False):
    """Choose only STL faces containing the complete rotated 35 mm square."""
    vertices = mesh.vertices.reshape(-1, 3).astype(float)
    normals = np.unique(np.round(mesh.normals, 5), axis=0)
    candidates = []
    for normal in normals:
        if np.linalg.norm(normal) < .99 or (side_only and abs(normal[2]) > .01):
            continue
        normal /= np.linalg.norm(normal)
        distances = vertices @ normal
        face = vertices[distances > distances.max()-2e-6]
        if len(face) < 3:
            continue
        axis = np.array([0., 0., 1.]) if side_only else np.eye(3)[np.argmin(abs(normal))]
        u = np.cross(axis, normal); u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        points = np.column_stack((face @ u, face @ v)).astype(np.float32)
        hull = cv2.convexHull(points).reshape(-1, 2)
        if cv2.contourArea(hull) < STICKER_SIDE_M**2:
            continue
        center = (points.min(0)+points.max(0))/2
        for attempt in range(24):
            theta = rng.uniform(-.20, .20) if side_only else rng.uniform(-np.pi, np.pi)
            if side_only and attempt == 23:
                theta = 0.
            a, b = np.cos(theta)*u+np.sin(theta)*v, -np.sin(theta)*u+np.cos(theta)*v
            # The 50 mm C1 end face fits a 35 mm square only near its centre.
            centered = attempt == (23 if side_only else 0)
            offset = center if centered else center + rng.uniform(-.012, .012, 2)
            origin = offset[0]*u+offset[1]*v+distances.max()*normal
            quad = origin + STICKER_SIDE_M/2 * np.array([-a+b, a+b, a-b, -a-b])
            if all(cv2.pointPolygonTest(hull, (float(p @ u), float(p @ v)), True) >= .0001 for p in quad):
                role = "original_top" if normal[2] > .99 else "original_bottom" if normal[2] < -.99 else "original_side"
                candidates.append((quad, normal, role, float(theta)))
                break
    if not candidates:
        raise ValueError("No STL face can contain a 35 mm sticker")
    return candidates[int(rng.integers(len(candidates)))]


def _perimeter_patch(mesh, rng, *, upright=False):
    """Wrap a 35 mm paper square along a cylinder or narrow prism's STL perimeter."""
    vertices = mesh.vertices.reshape(-1, 3).astype(float)
    hull = cv2.convexHull(vertices[:, :2].astype(np.float32)).reshape(-1, 2).astype(float)
    lengths = np.linalg.norm(np.roll(hull, -1, axis=0)-hull, axis=1)
    cumulative = np.r_[0., np.cumsum(lengths)]
    start = rng.uniform(0, cumulative[-1]); stop = start+STICKER_SIDE_M
    knots = np.r_[cumulative, cumulative[1:]+cumulative[-1]]
    samples = np.r_[start, knots[(knots > start+1e-8) & (knots < stop-1e-8)], stop]
    z0 = rng.uniform(vertices[:, 2].min()+.0005, vertices[:, 2].max()-STICKER_SIDE_M-.0005)
    xy = []
    for distance in samples:
        distance %= cumulative[-1]
        index = min(len(hull)-1, np.searchsorted(cumulative, distance, side="right")-1)
        fraction = (distance-cumulative[index])/lengths[index]
        xy.append(hull[index]*(1-fraction)+hull[(index+1)%len(hull)]*fraction)
    xy = np.asarray(xy)
    radial = xy-vertices[:, :2].mean(0); radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    front = np.concatenate((np.column_stack((xy+.0002*radial, np.full(len(xy), z0+STICKER_SIDE_M))),
                            np.column_stack((xy+.0002*radial, np.full(len(xy), z0)))))
    back = front.copy(); back[:, :2] -= .0001*np.vstack((radial, radial))
    n = len(xy); faces = []
    for i in range(n-1):
        faces.extend([[i, i+1, n+i+1], [i, n+i+1, n+i],
                      [2*n+i, 3*n+i+1, 2*n+i+1], [2*n+i, 3*n+i, 3*n+i+1],
                      [i, 2*n+i+1, i+1], [i, 2*n+i, 2*n+i+1],
                      [n+i, n+i+1, 3*n+i+1], [n+i, 3*n+i+1, 3*n+i]])
    faces.extend([[0, n, 3*n], [0, 3*n, 2*n], [n-1, 3*n-1, 4*n-1], [n-1, 4*n-1, 2*n-1]])
    # Hull order is CCW in XY; the first surface must face radially outward.
    faces = [face[::-1] for face in faces]
    u = (samples-start)/STICKER_SIDE_M
    uv = np.vstack((np.column_stack((u, np.ones(n))), np.column_stack((u, np.zeros(n)))))
    for _ in range(0 if upright else int(rng.integers(4))):
        uv = np.column_stack((uv[:, 1], 1-uv[:, 0]))
    return dict(surface="wrapped_source_STL_cylinder_perimeter", face="original_side",
                mesh_vertices_local_m=np.vstack((front, back)).tolist(), mesh_faces=faces,
                mesh_texcoord=np.vstack((uv, uv)).tolist(),
                quad_local_m=front[[0, n-1, 2*n-1, n]].tolist(),
                normal_local=[0., 0., 0.], rotation_rad=None,
                surface_width_m=float(samples[-1]-samples[0]), surface_height_m=STICKER_SIDE_M)


def _inspection_target(renderer, meta, rng, settings):
    """Aim at a possible side decal even when generating a bare object."""
    if not meta["objects"]:
        return np.array([0., 0., .025]), rng.uniform(-np.pi, np.pi)
    obj, = meta["objects"]
    mesh = renderer.meshes[obj["asset_id"]]
    # H1 has a 30 mm face, too narrow for a flat 35 mm sticker.
    if obj["asset_id"].startswith("C") or obj["asset_id"] == "H1":
        surface = _perimeter_patch(mesh, rng, upright=True)
        if obj["asset_id"] == "H1":
            surface["surface"] = "wrapped_source_STL_prism_perimeter"
        quad = np.asarray(surface["quad_local_m"])
        normal = quad.mean(0) - np.asarray(obj["center_source_m"])
        normal[2] = 0.
    else:
        quad, normal, face, rotation = _plane_patch(mesh, rng, side_only=True)
        surface = dict(quad_local_m=quad.tolist(), normal_local=normal.tolist(),
                       face=face, rotation_rad=rotation, surface="planar_source_STL_face")
    pose = np.asarray(obj["T_work_from_object"])
    target = pose[:3, :3] @ quad.mean(0) + pose[:3, 3]
    direction = pose[:3, :3] @ normal
    if rng.random() < settings["sticker_probability"]:
        index = int(rng.integers(len(LABEL_CLASSES)))
        obj["label_sticker"] = dict(class_id=index, class_name=LABEL_CLASSES[index],
            side_m=STICKER_SIDE_M, geom_name=f"label_sticker_{obj['instance_id']}", **surface)
    return target, np.arctan2(direction[1], direction[0])


def prepare_labels(renderer, prepared, seed):
    """Opt-in only: existing stable poses/materials/settling remain shared."""
    from .render import _camera_points, _project
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1515]))
    meta = prepared["metadata"]
    settings = renderer.config["label_dataset"]
    side = settings.get("view_role") == "inspection_side"
    if not side and rng.random() < settings["empty_scene_probability"]:
        meta["objects"] = []
        prepared["object_colors"] = {}
    # A looking-down inspection view; bottom faces are seen after stable-pose
    # inversion of the object, rather than through an opaque worktable.
    tilt = np.deg2rad(rng.uniform(*settings["camera_tilt_deg"]))
    if side:
        target, azimuth = _inspection_target(renderer, meta, rng, settings)
        oblique = rng.uniform(*settings["oblique_deg"])
        azimuth += np.deg2rad(oblique)
        # Sample near and far sticker sizes on a logarithmic distance scale.
        distance = np.exp(rng.uniform(*np.log(settings["camera_distance_m"])))
        target += rng.uniform(-.18, .18)*distance*np.array([-np.sin(azimuth), np.cos(azimuth), 0.])
        target[2] += max(-.012, rng.uniform(-.10, .10)*distance)
        jitter = settings["roll_jitter_deg"]
        roll = rng.uniform(-jitter, jitter)
        if rng.random() < settings["quarter_turn_probability"]:
            roll += 90.
    else:
        azimuth = rng.uniform(-np.pi, np.pi)
        distance = rng.uniform(*settings["camera_distance_m"])
        target = np.array([0., 0., .045])
    position = target + distance*np.array([np.sin(tilt)*np.cos(azimuth), np.sin(tilt)*np.sin(azimuth), np.cos(tilt)])
    z = (target-position)/distance
    x = np.cross(z, [0., 0., 1.] if side else [0., 1., 0.]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    if side:
        angle = np.deg2rad(roll)
        x, y = np.cos(angle)*x-np.sin(angle)*y, np.sin(angle)*x+np.cos(angle)*y
    mount = np.eye(4); mount[:3, :3] = np.column_stack((x, y, z)); mount[:3, 3] = position
    view = np.linalg.inv(mount)
    meta.update(T_work_from_camera=mount.tolist(), T_camera_from_work=view.tolist(),
                camera_height_m=float(position[2]), label_schema=LABEL_SCHEMA,
                label_camera=dict(distance_m=float(distance), tilt_deg=float(np.rad2deg(tilt)),
                                  azimuth_rad=float(azimuth)),
                label_annotation_policy=settings["annotation"],
                label_texture_source=str(Path(settings["texture_dir"]).resolve()))
    if side:
        backdrop = [18, 80, 90] if rng.random() < .6 else [180, 186, 190]
        meta["label_camera"].update(view_role="inspection_side", target_m=target.tolist(),
            position_m=position.tolist(), roll_deg=float(roll), oblique_deg=float(oblique),
            backdrop_rgb=(np.array(backdrop)*rng.uniform(.65, 1.15)).tolist(),
            rail_offsets_m=[float(rng.uniform(-.48, -.12)), float(rng.uniform(.12, .48))],
            platform_rgb=meta["table_material_rgb"], platform=meta["inspection_platform"])
    # Do not inherit the legacy top-face assignment/composite.
    for obj in meta["objects"]:
        obj["label_design_id"] = None
        center = _camera_points(np.asarray(obj["center_world_m"]), view)
        obj.update(center_camera_m=center.tolist(), center_uv=_project(center, renderer.k).tolist())
        if side or rng.random() >= settings["sticker_probability"]:
            continue
        prefer_visible = rng.random() < settings.get("visible_surface_probability", 0.)
        pose = np.asarray(obj["T_work_from_object"])
        for attempt in range(24 if prefer_visible else 1):
            if obj["asset_id"].startswith("C") and rng.random() < .5:
                surface = _perimeter_patch(renderer.meshes[obj["asset_id"]], rng)
                front = np.asarray(surface["mesh_vertices_local_m"])
                center = front[:len(front)//2].mean(0)
                normal = np.r_[center[:2], 0.]; normal /= np.linalg.norm(normal)
            else:
                quad, normal, face, rotation = _plane_patch(renderer.meshes[obj["asset_id"]], rng)
                center = quad.mean(0)
                surface = dict(quad_local_m=quad.tolist(), normal_local=normal.tolist(),
                               face=face, rotation_rad=rotation, surface="planar_source_STL_face")
            normal_world = pose[:3, :3] @ normal
            center_world = pose[:3, :3] @ center + pose[:3, 3]
            if not prefer_visible or np.dot(normal_world, position-center_world) > .02:
                break
        name = LABEL_CLASSES[int(rng.integers(15))]
        # The quad is a paper-thickness shell offset from its actual STL face.
        obj["label_sticker"] = dict(class_id=LABEL_CLASSES.index(name), class_name=name,
            side_m=STICKER_SIDE_M, geom_name=f"label_sticker_{obj['instance_id']}", **surface)
    # Renderer lighting and post-sensor exposure are recorded independently.
    cast = rng.uniform(.94, 1.0, 3)
    if "lighting" in meta:
        meta["lighting"].update(rgb=cast.tolist())
    meta["exposure_gain"] *= float(rng.uniform(*settings["exposure_multiplier"]))
    meta["label_rendering"] = "native_MuJoCo_texture_mesh_with_depth_occlusion_and_shadows"
    meta["label_generation_scope"] = settings.get("generation_scope", "prototype")
    meta["label_ambient_policy"] = "unshadowed_fill" if settings.get("unshadowed_ambient") else "legacy_key_light"


def add_native_sticker(asset, body, obj, texture_dir, *, cast_shadow=True):
    label = obj.get("label_sticker")
    if label is None:
        return
    name = label["geom_name"]
    quad = np.asarray(label["quad_local_m"])
    normal = np.asarray(label["normal_local"])
    vertices = np.vstack((quad+.00020*normal, quad+.00010*normal))
    # Front order is clockwise as viewed from outside; reverse for outward normals.
    faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
             [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
             [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    texcoords = [[0, 1], [1, 1], [1, 0], [0, 0]]*2
    if "mesh_vertices_local_m" in label:
        vertices, faces, texcoords = (label["mesh_vertices_local_m"], label["mesh_faces"], label["mesh_texcoord"])
    # MuJoCo's PNG row convention puts v=0 at the source image's top.
    # Align the printed text with the saved top-left/top-right quad order.
    texcoords = np.asarray(texcoords, dtype=float).copy()
    texcoords[:, 1] = 1-texcoords[:, 1]
    numbers = lambda a: " ".join(format(float(x), ".12g") for x in np.asarray(a).ravel())
    ET.SubElement(asset, "texture", name=name, type="2d",
                  file=str(Path(texture_dir).resolve() / (label["class_name"]+".png")))
    ET.SubElement(asset, "material", name=name, texture=name, texuniform="false",
                  rgba="1 1 1 1", specular="0.08", shininess="0.15")
    ET.SubElement(asset, "mesh", name=name, vertex=numbers(vertices),
                  face=" ".join(str(i) for i in np.asarray(faces).ravel()),
                  texcoord=numbers(texcoords), inertia="shell")
    ET.SubElement(body, "geom", name=name, type="mesh", mesh=name, material=name,
                  contype="0", conaffinity="0", mass="0", group="1", castshadow="true" if cast_shadow else "false")


def annotate_native_stickers(renderer, segmentation, model, meta):
    """Tight *visible* bounds; reject whole frames with an unlabelled visible decal."""
    from .render import _camera_points, _project
    mj = renderer.engine
    policy = meta["label_annotation_policy"]
    view = np.asarray(meta["T_camera_from_work"])
    complete = True
    for obj in meta["objects"]:
        label = obj.get("label_sticker")
        if label is None:
            continue
        geom = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, label["geom_name"])
        visible = segmentation[..., 0] == geom
        rows, cols = np.nonzero(visible)
        label["visible_pixels"] = len(rows)
        pose = np.asarray(obj["T_work_from_object"])
        quad = np.asarray(label.get("mesh_vertices_local_m", label["quad_local_m"]))
        projected = _project(_camera_points(quad, view @ pose), renderer.k)
        # Unclipped polygon area measures in-image truncation and occlusion jointly.
        area = abs(cv2.contourArea(cv2.convexHull(projected.astype(np.float32))))
        fraction = min(1., len(rows)/max(1., area))
        label.update(projected_quad_px=projected.tolist(), projected_area_px=area,
                     visible_fraction=fraction, bbox_xyxy=None)
        if not len(rows):
            label.update(status="not_visible", reason="backface_or_depth_occluded_or_outside_image")
            continue
        box = [int(cols.min()), int(rows.min()), int(cols.max()+1), int(rows.max()+1)]
        label["bbox_xyxy"] = box
        if (len(rows) < policy["minimum_pixels"] or min(box[2]-box[0], box[3]-box[1]) < policy["minimum_side_px"]
                or fraction < policy["minimum_visible_fraction"]):
            label.update(status="held", reason="visible_sticker_below_annotation_policy")
            complete = False
        else:
            label.update(status="annotated", reason="tight_visible_sticker_bbox")
    meta["label_frame_complete"] = complete
