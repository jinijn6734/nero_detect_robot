"""Train-only inspection RGB from a fixed camera plate and the source STL surfaces."""
from pathlib import Path

import cv2
import numpy as np

from .camera import load_camera
from .dataset import file_hash, read_metadata
from .label_stickers import LABEL_CLASSES, STICKER_SIDE_M
from .raster import draw
from .render import Mesh
from .taxonomy import ASSET_IDS


def _surface(mesh):
    """The supplied objects are vertical extrusions. Unroll their convex STL perimeter."""
    v = mesh.vertices.reshape(-1, 3)
    hull = cv2.convexHull(v[:, :2].copy()).reshape(-1, 2).astype(float)
    phi = np.arctan2(hull[:, 1], hull[:, 0])
    order = phi.argsort()
    hull, phi = hull[order], phi[order]
    sides = np.roll(hull, -1, axis=0) - hull
    lengths = np.linalg.norm(sides, axis=1)
    tangents = sides / lengths[:, None]
    normals = np.column_stack((tangents[:, 1], -tangents[:, 0]))
    if (np.any((normals * hull).sum(1) <= 0) or abs(v[:, 2].min()) > 1e-6
            or v[:, 2].max() < STICKER_SIDE_M):
        raise ValueError("Expected a centered upright STL with room for a 35 mm sticker")
    # A wide flat face for boxes, one facet for a cylinder or a hexagonal prism.
    k = int(lengths.argmax())
    perimeter = np.r_[0., lengths.cumsum()]
    return dict(hull=hull, angles=phi, tangent=tangents, normal=normals, arc=perimeter,
                middle=perimeter[k] + lengths[k]/2, face=k, height=float(v[:, 2].max()))


def _pose(surface, intrinsics, angle, rng):
    """Synthetic optical-frame pose, anchored to the red platform in the 640x480 plate."""
    k = surface["face"]
    tangent, normal = surface["tangent"][k], surface["normal"][k]
    basis = np.array([[*tangent, 0.], [0., 0., 1.], [*normal, 0.]])
    # In this mount the object's upwards axis points towards increasing image u.
    a = np.deg2rad(angle)
    turn = np.array([[0., 1., 0.], [np.cos(a), 0., np.sin(a)], [np.sin(a), 0., -np.cos(a)]])
    tilt = cv2.Rodrigues(np.deg2rad([0., rng.uniform(-1, 7), rng.uniform(-4, 4)]))[0]
    transform = np.eye(4)
    transform[:3, :3] = tilt @ turn @ basis
    z = rng.uniform(.157, .246)
    u, v = rng.uniform(128, 165), rng.uniform(216, 282)
    fx, fy, cx, cy = intrinsics
    transform[:3, 3] = [(u-cx)*z/fx, (v-cy)*z/fy, z]
    return transform


def _draw_body(image, mesh, surface, camera, pose, body, texture, rng):
    """Back-project the nearest rasterized surface, then sample its paper texture in metres."""
    h, w = image.shape[:2]
    depth = np.full((h, w), np.inf, np.float32)
    ids = np.zeros((h, w), np.uint16)
    draw(mesh.vertices, np.zeros((len(mesh.vertices), 3), np.uint8), pose, camera, 1,
         np.zeros_like(image), depth, ids)
    y, x = np.nonzero(ids)
    z = depth[y, x]
    fx, fy, cx, cy = camera
    xyz = np.column_stack(((x-cx)*z/fx, (y-cy)*z/fy, z))
    local = np.einsum("ij,jk->ik", xyz-pose[:3, 3], pose[:3, :3])
    height = local[:, 2]
    lid = height >= surface["height"]-1e-6
    base = height <= 1e-6
    xy = local[:, :2]
    face = np.searchsorted(surface["angles"], np.arctan2(xy[:, 1], xy[:, 0]), side="right") - 1
    face %= len(surface["angles"])
    direction = surface["normal"][face]
    normals = np.column_stack((direction, np.zeros(len(x))))
    normals[lid], normals[base] = [0, 0, 1], [0, 0, -1]
    light = np.array([.52, rng.uniform(-.65, .65), -.85])
    light /= np.linalg.norm(light)
    diffuse = np.clip(np.einsum("ij,j->i", normals, pose[:3, :3].T @ light), 0, 1)
    shade = .66 + .34*diffuse
    reflectance = rng.uniform(20, 34) if body == "black" else rng.uniform(199, 235)
    pixels = (reflectance * shade[:, None] + 8*diffuse[:, None]**16) * np.array([1.02, 1., .99])
    pixels[:, 2] += 12*np.exp(-np.maximum(height, 0.)/.009)

    sticker = np.zeros_like(ids)
    center = rng.uniform(.5*STICKER_SIDE_M+.001, surface["height"]-.5*STICKER_SIDE_M-.001)
    if texture is not None:
        offset = xy - surface["hull"][face]
        arc = surface["arc"][face] + np.einsum("ij,ij->i", offset, surface["tangent"][face])
        length = surface["arc"][-1]
        s = (arc-surface["middle"] + length/2) % length - length/2
        u = s / STICKER_SIDE_M + .5
        v = .5 - (height-center) / STICKER_SIDE_M
        # The printed stock has rounded corners. Do not label the cut-away paper.
        du, dv = np.maximum(abs(u-.5)-.28, 0), np.maximum(abs(v-.5)-.28, 0)
        keep = ~(lid | base) & (du*du+dv*dv <= .22**2)
        sticker[y[keep], x[keep]] = 1
        if keep.any():
            # A long strip can exceed OpenCV remap's 32767 row limit. Sample in image space.
            uv = np.full((h, w, 2), -1., np.float32)
            uv[y[keep], x[keep], 0] = u[keep]*(texture.shape[1]-1)
            uv[y[keep], x[keep], 1] = v[keep]*(texture.shape[0]-1)
            ink = cv2.remap(texture, uv, None, cv2.INTER_LINEAR)[sticker != 0]
            pixels[keep] = (ink*.89+6.)*shade[keep, None] + 9*diffuse[keep, None]**14
    # Contact shadow remains on the platform. Its extent is only a rendering assumption.
    shadow = np.zeros_like(ids)
    cv2.ellipse(shadow, (int(x.min()), int(np.median(y))), (12, int(np.ptp(y)*.46)), 0, 0, 360, 255, -1)
    image[:] = image * (1. - .30*cv2.GaussianBlur(shadow, (35, 35), 7)[:, :, None]/255.)
    image[y, x] = np.clip(pixels, 0, 255).astype(np.uint8)
    return sticker, float(center)


def _schedule(rng):
    jobs = []
    for asset in ASSET_IDS:
        for color in ("black", "white"):
            for name in LABEL_CLASSES:
                angles = (-44, -22, 0, 22, 44) if asset.startswith("C") else (rng.uniform(-32, 32),)
                for angle in angles:
                    jobs.append((asset, color, name, angle))
            jobs.extend((asset, color, None, 0.) for _ in range(2))
    jobs.extend((None, None, None, 0.) for _ in range(8))
    rng.shuffle(jobs)
    return jobs


def export_camera_side(args):
    """Make a separate simulation snapshot. No publishing, training or ROS access."""
    from .label_data import _config, _finish, _new_output, _resolve, _store

    root = args.project_root.resolve(strict=True)
    cfg = _config(args.config)
    scene = read_metadata(args.scene)
    inputs = {str(args.scene.resolve()): file_hash(args.scene)}
    for path, digest in scene["inputs_sha256"].items():
        original = _resolve(root, path)
        if file_hash(original) != digest:
            raise ValueError(f"Changed background input: {original}")
        inputs[str(original.resolve())] = digest
    profile = _resolve(root, scene["profile"]).resolve()
    background = _resolve(root, scene["background"]).resolve()
    if not all(str(p) in inputs for p in (profile, background)):
        raise ValueError("Background and camera profile must be covered by the scene inventory")
    camera = load_camera(profile)
    plate = cv2.imread(str(background))
    if (camera["serial"] != scene["serial"] or plate is None or plate.shape != (480, 640, 3)
            or (camera["width"], camera["height"]) != (640, 480) or any(camera["raw_color"]["coeffs"])):
        raise ValueError("Expected the matching full 640x480 inspection camera plate and undistorted K")
    cv2.setNumThreads(1)
    intrinsics = np.array([camera[k] for k in ("fx", "fy", "cx", "cy")], dtype=float)
    meshes, surfaces, textures = {}, {}, {}
    for key in ASSET_IDS:
        path = root / "assets/reference/objects" / f"{key}.stl"
        inputs[str(path)] = file_hash(path)
        meshes[key] = Mesh.load(path)
        surfaces[key] = _surface(meshes[key])
    for name in LABEL_CLASSES:
        path = root / "assets/stickers" / (name.removeprefix("label_") + ".png")
        inputs[str(path)] = file_hash(path)
        textures[name] = cv2.imread(str(path))
        if textures[name] is None:
            raise ValueError(f"Cannot decode original sticker: {path}")
    rng = np.random.default_rng(args.seed)
    jobs = _schedule(rng)
    if not args.experimental or len(jobs) > cfg["quality"]["experimental_max_images"]:
        raise ValueError("Inspection collection exceeds the configured experimental limit")
    out = _new_output(args.out)
    records = []
    for i, (asset, body, name, target) in enumerate(jobs):
        frame, instances = plate.copy(), []
        conditions = dict(camera=dict(view_role="inspection_side", extrinsics="synthetic_unmeasured"),
                          asset=asset, body_color=body)
        if asset:
            surface = surfaces[asset]
            for attempt in range(20):
                angle = float(target + rng.uniform(-5, 5))
                transform = _pose(surface, intrinsics, angle, rng)
                frame = plate.copy()
                visible, center = _draw_body(frame, meshes[asset], surface, intrinsics, transform,
                                             body, textures.get(name), rng)
                y, x = np.nonzero(visible)
                if not name or (len(x) >= 350 and min(np.ptp(x), np.ptp(y)) >= 17 and
                                x.min() > 0 and x.max() < 639 and y.min() > 0 and y.max() < 479):
                    break
            else:
                raise ValueError(f"No complete visible sticker for {asset} / {name}")
            conditions.update(T_optical_from_asset_m=transform.tolist(), yaw_deg=angle)
            if name:
                kind = "cylinder" if asset.startswith("C") else "corner" if asset == "H1" else "flat"
                instances.append(dict(class_id=LABEL_CLASSES.index(name), class_name=name, object_shape_id=asset,
                                      surface=kind, face="original_side", body_color=body, side_m=STICKER_SIDE_M,
                                      center_height_m=center, visible_pixels=len(x),
                                      bbox_xyxy=[int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)]))
        blur = float(rng.uniform(.55, 1.17))
        gain = float(rng.uniform(.84, 1.12))
        frame = cv2.GaussianBlur(frame, (7, 7), blur)
        frame = np.clip(frame.astype(np.float32)*gain + rng.normal(0, 1.6, frame.shape[:2])[:, :, None],
                        0, 255).astype(np.uint8)
        conditions.update(blur_sigma=blur, exposure_gain=gain)
        rec = dict(source="Simulation", split="train", group_id=scene["acquisition_group"],
                   session_id=scene["session"], scene_id=i, camera=camera, conditions=conditions,
                   annotation_source="source_STL_zbuffer_visible_paper", annotation_complete=True,
                   negative_reason=None if instances else "bare_body" if asset else "empty_station")
        records.append(_store(out, f"station-{args.seed}-{i:04d}", frame, instances, rec))
        if (i+1) % 100 == 0:
            print(f"Rendered {i+1}/{len(jobs)}", flush=True)
    return _finish(out, records, kind="simulation", seed=args.seed, render_inputs_sha256=inputs,
                   generation_scope="experimental_camera_plate", training_ready=False,
                   status="synthetic_train_only", camera_measured=True, extrinsics_measured=False)
