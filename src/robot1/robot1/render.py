"""Static tabletop CAD renderer. All frame transforms and depths use metres."""
from dataclasses import dataclass
from pathlib import Path
import math
import struct

import cv2
import numpy as np

from .raster import draw
from .paths import resource_path
from .taxonomy import ASSET_IDS, CLASS_SCHEMA, shape_class_id, shape_for_asset
TABLE_ORIGIN_MM = np.array([254.600005, 245.30436, 724.51398])
HALF_TABLE = np.array([0.250, 0.175])
STL_RECORD = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("tag", "<u2")])
STICKERS = resource_path("assets/stickers")
BODY_COLOR_POLICY = "black_white_v1"
BODY_COLORS_RGB = {"black": (24, 24, 24), "white": (230, 230, 230)}
REALSIM_POLICY = "stable_support_realsim_v1"


def realsim_policy(config):
    policy = config.get("scene_policy", "upright_xy_yaw_asset_sampling_v1")
    if policy not in ("upright_xy_yaw_asset_sampling_v1", REALSIM_POLICY):
        raise ValueError(f"Unsupported scene_policy: {policy}")
    return policy == REALSIM_POLICY


def support_poses(mesh, asset_id):
    """Planar STL support faces; cylinder side supports remain explicitly neutral.

    Opposite end faces retain their identity because the label is on source +Z.
    Rotationally equivalent cylinder side facets collapse to one candidate.
    """
    vertices = mesh.vertices.reshape(-1, 3).astype(float)
    center = (vertices.min(0) + vertices.max(0)) / 2
    normals = []
    for normal in mesh.normals:
        if np.linalg.norm(normal) < .9 or any(np.dot(normal, n) > .99999 for n in normals):
            continue
        normal = np.asarray(normal, dtype=float)
        normal /= np.linalg.norm(normal)
        # These assets are convex prisms. Keep real end/side faces, not bevels.
        if abs(normal[2]) < .99999 and abs(normal[2]) > 1e-5:
            continue
        if asset_id.startswith("C") and abs(normal[2]) < .1 and any(abs(n[2]) < .1 for n in normals):
            continue
        normals.append(normal)
    candidates = []
    for normal in normals:
        target = np.array([0., 0., -1.])
        cross = np.cross(normal, target)
        cosine = float(np.dot(normal, target))
        if cosine > 1 - 1e-9:
            rotation = np.eye(3)
        elif cosine < -1 + 1e-9:
            rotation = np.diag([1., -1., -1.])
        else:
            skew = np.array([[0, -cross[2], cross[1]], [cross[2], 0, -cross[0]],
                             [-cross[1], cross[0], 0]])
            rotation = np.eye(3) + skew + skew @ skew / (1 + cosine)
        points = vertices @ rotation.T
        bottom = float(points[:, 2].min())
        contact = points[points[:, 2] <= bottom + 2e-6, :2].astype(np.float32)
        hull = cv2.convexHull(contact).reshape(-1, 2)
        neutral = asset_id.startswith("C") and abs(normal[2]) < .1
        projected = center @ rotation.T
        margin = cv2.pointPolygonTest(hull, tuple(projected[:2]), True) if len(hull) >= 3 else 0.
        if not neutral and (len(hull) < 3 or margin <= 1e-6):
            continue
        role = "upright" if normal[2] < -.9 else "upside_down" if normal[2] > .9 else "side"
        extent_xy = cv2.minAreaRect(points[:, :2].astype(np.float32))[1]
        key = (role, *np.round(sorted(extent_xy), 6), round(float(np.ptp(points[:, 2])), 6))
        equivalent = next((p for p in candidates if p["symmetry_key"] == key), None)
        if equivalent is not None:
            equivalent["equivalent_support_faces"] += 1
            continue
        candidates.append(dict(stable_pose_id=f"{asset_id}_{role}_{len(candidates)}", role=role,
                               rotation=rotation, support_normal_source=normal.tolist(),
                               stability="neutral_rolling" if neutral else "planar_support",
                               support_margin_m=float(margin), symmetry_key=key, equivalent_support_faces=1))
    if not candidates:
        raise ValueError(f"No supported source-STL poses for {asset_id}")
    return candidates


def footprint_gap(first, second):
    """Minimum distance between two disjoint convex projected source meshes."""
    a, b = (np.asarray(p, np.float32) for p in (first, second))
    area, _ = cv2.intersectConvexConvex(a, b)
    if area > 1e-10:
        return -float(np.sqrt(area))
    return min([-cv2.pointPolygonTest(b, (float(p[0]), float(p[1])), True) for p in a] +
               [-cv2.pointPolygonTest(a, (float(p[0]), float(p[1])), True) for p in b])


def scene_object_policy(config):
    """Object count and size-specific asset sampling are immutable scene policy."""
    minimum, maximum = config.get("min_objects", 4), config.get("max_objects", 6)
    sampling = config.get("asset_sampling", config.get("class_sampling", "unique"))
    if ("asset_sampling" in config and "class_sampling" in config
            and config["asset_sampling"] != config["class_sampling"]):
        raise ValueError("asset_sampling and its legacy class_sampling alias disagree")
    if (type(minimum) is not int or type(maximum) is not int
            or not 0 <= minimum <= maximum <= len(ASSET_IDS)):
        raise ValueError("min_objects / max_objects must be integers in 0..13")
    if sampling not in ("unique", "with_replacement"):
        raise ValueError("asset_sampling must be unique or with_replacement")
    return minimum, maximum, sampling


def support_plane_contract(config):
    """Synthetic contact references the work-surface z=0 plane, never a real calibration."""
    expected = dict(support_plane_verified=True, support_plane_z_m=0.0,
                    support_plane_source="synthetic_work_surface")
    for key, value in expected.items():
        if key in config and (config[key] != value
                              or (key == "support_plane_verified" and type(config[key]) is not bool)):
            raise ValueError(f"synthetic upright renderer requires {key}={value!r}")
    return expected


def body_material_contract(config):
    """An omitted policy preserves the historical unrestricted-color renderer."""
    policy = config.get("body_color_policy")
    if policy is None:
        return None
    if policy != BODY_COLOR_POLICY:
        raise ValueError(f"Unsupported body_color_policy: {policy}")
    return dict(policy=BODY_COLOR_POLICY,
                palette_rgb={name: list(rgb) for name, rgb in BODY_COLORS_RGB.items()},
                assignment="independent_per_instance_equal_probability",
                illumination="neutral_base_reflectance_before_lighting_and_exposure")


@dataclass
class Mesh:
    vertices: np.ndarray
    normals: np.ndarray

    @classmethod
    def load(cls, path, origin_mm=None):
        with path.open("rb") as f:
            f.seek(80)
            count, = struct.unpack("<I", f.read(4))
            records = np.fromfile(f, STL_RECORD)
        if count == 0 or len(records) != count:
            raise ValueError(f"Invalid binary STL: {path}")
        vertices = np.ascontiguousarray(records["v"])
        if origin_mm is not None:
            vertices -= origin_mm
        vertices *= 0.001
        normals = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
        normals /= np.maximum(1e-20, np.linalg.norm(normals, axis=1, keepdims=True))
        return cls(vertices, normals)


def _pose(yaw, xy):
    cs, sn = math.cos(yaw), math.sin(yaw)
    return np.array([[cs, -sn, 0, xy[0]], [sn, cs, 0, xy[1]],
                     [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)


def _camera_points(world, transform):
    return world @ transform[:3, :3].T + transform[:3, 3]


def _project(camera_points, k):
    return camera_points[..., :2] / camera_points[..., 2:3] * k[:2] + k[2:]


def _shading(normals, light):
    return 0.61 + 0.39 * np.maximum(0, np.einsum("ij,j->i", normals, light))


class Renderer:
    def __init__(self, camera, config, reference_dir=None):
        cv2.setNumThreads(1)
        self.config = config
        self.realsim = realsim_policy(config)
        if self.realsim and config.get("backend") != "mujoco":
            raise ValueError("stable support scenes require the MuJoCo settling backend")
        self.body_material = body_material_contract(config)
        self.support_plane = support_plane_contract(config)
        if config.get("geometry_profile", "source_stl") != "source_stl":
            raise ValueError("Only the source_stl profile has renderable meshes")
        self.h, self.w = int(camera["height"]), int(camera["width"])
        self.k = np.array([camera[key] for key in ("fx", "fy", "cx", "cy")], dtype=float)
        if (min(self.w, self.h) <= 0 or not np.isfinite(self.k).all() or min(self.k[:2]) <= 0
                or np.any(np.asarray(camera.get("coeffs", [0]), dtype=float) != 0)):
            raise ValueError("Renderer requires rectified pinhole intrinsics and zero distortion")
        self.cam = camera
        self.height_range = np.array([config["height_min_m"], config["height_max_m"]], float)
        robot_z = float(config.get("robot_max_height_m", 0))
        clearance = float(config.get("clearance_m", 0))
        if (not np.isfinite([*self.height_range, robot_z, clearance]).all()
                or min(clearance, robot_z) < 0 or self.height_range[0] <= 0.11
                or (not self.realsim and self.height_range[0] + 1e-9 < robot_z + clearance)
                or self.height_range[1] < self.height_range[0]):
            raise ValueError("Height range must clear the robot envelope and clearance above the work surface")
        minimum, maximum, self.asset_sampling = scene_object_policy(config)
        self.count_range = (minimum, maximum)
        self.edge = float(config.get("edge_margin_m", 0.006))
        self.gap = float(config.get("object_gap_m", 0.004))
        self.sticker_probability = float(config.get("sticker_probability", 1))
        if not (0 <= self.edge < min(HALF_TABLE) and 0 <= self.gap < 1
                and 0 <= self.sticker_probability <= 1):
            raise ValueError("Invalid placement margin, gap or sticker probability")
        if self.realsim:
            self.supply_half = np.asarray(config["supply_plate_size_m"], float) / 2
            self.center_half = np.asarray(config["object_center_roi_size_m"], float) / 2
            if (self.supply_half.shape != (2,) or self.center_half.shape != (2,)
                    or not np.isfinite([*self.supply_half, *self.center_half]).all()
                    or np.any(self.center_half <= 0) or np.any(self.center_half > self.supply_half)
                    or self.edge >= self.supply_half.min()):
                raise ValueError("Invalid supply plate/center ROI dimensions")

        # The first two translation components and orientation are kept fixed.
        mount = config.get("T_work_from_camera", np.diag([1., -1., -1., 1.]))
        self.mount = np.array(mount, dtype=float)
        if self.mount.shape != (4, 4) or not np.isfinite(self.mount).all():
            raise ValueError("Expected a finite 4x4 T_work_from_camera")
        rot = self.mount[:3, :3]
        if (not np.allclose(rot.T @ rot, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(rot), 1) or rot[2, 2] >= 0
                or not np.allclose(self.mount[3], [0, 0, 0, 1])):
            raise ValueError("Expected a downward-facing rigid optical camera mount")
        # Check optical ray directions also at the image edges for a finite floor.
        yy, xx = np.ogrid[:self.h, :self.w]
        ray_z = (rot[2, 0] * (xx-self.k[2])/self.k[0] + rot[2, 1] * (yy-self.k[3])/self.k[1]
                 + rot[2, 2])
        if np.max(ray_z) >= -0.01:
            raise ValueError("Camera must look down on the worktable")
        self.inverse_ray_z = (-1 / ray_z).astype("float32")
        ref = resource_path("assets/reference") if reference_dir is None else Path(reference_dir)
        self.table = Mesh.load(ref / "VIsion_Test_Worktable_ASM.STL", TABLE_ORIGIN_MM)
        self.is_top = self.table.vertices[:, :, 2].min(axis=1) > -0.0001
        self.meshes, self.tops, self.hulls, self.radii, self.dims = {}, {}, {}, {}, {}
        for name in ASSET_IDS:
            mesh = Mesh.load(ref / "objects" / (name + ".stl"))
            v = mesh.vertices.reshape(-1, 3)
            if abs(v[:, 2].min()) > 1e-5:
                raise ValueError(f"{name} is not in a z=0 upright stable pose")
            self.meshes[name] = mesh
            self.dims[name] = np.ptp(v, axis=0)
            self.tops[name] = float(v[:, 2].max())
            hull = cv2.convexHull(v[v[:, 2] < 1e-5, :2]).reshape(-1, 2)
            self.hulls[name] = hull
            self.radii[name] = float(np.linalg.norm(hull, axis=1).max())
        self.stickers = {}
        if self.realsim:
            self.support_candidates = {name: support_poses(mesh, name) for name, mesh in self.meshes.items()}
        if self.sticker_probability > 0:
            for family in "NHF":
                for index in range(1, 6):
                    key = f"{family}{index}"
                    tex = cv2.imread(str(STICKERS / (key + ".png")), cv2.IMREAD_COLOR)
                    if tex is None:
                        raise FileNotFoundError(STICKERS / (key + ".png"))
                    self.stickers[key] = cv2.cvtColor(tex, cv2.COLOR_BGR2RGB)

    def _body_color(self, appearance):
        # Consume the same three draws as the original colored renderer. This
        # preserves geometry, labels, exposure and the legacy byte sequence.
        legacy_color = appearance.uniform(64, 237, 3)
        if self.body_material is None:
            return legacy_color, {}
        name = "black" if legacy_color[0] < (64+237)/2 else "white"
        return np.asarray(BODY_COLORS_RGB[name], dtype=float), {"body_color": name}

    def _layout(self, rng, view):
        names = rng.choice(ASSET_IDS, int(rng.integers(self.count_range[0], self.count_range[1]+1)),
                           replace=self.asset_sampling == "with_replacement")
        for _ in range(24):
            placed = []
            for name in names:
                h, hull = self.tops[name], self.hulls[name]
                for _ in range(80):
                    yaw = rng.uniform(-np.pi, np.pi)
                    pose = _pose(yaw, [0, 0])
                    corners = hull @ pose[:2, :2].T
                    low = -HALF_TABLE + self.edge - corners.min(axis=0)
                    high = HALF_TABLE - self.edge - corners.max(axis=0)
                    if np.any(low >= high):
                        continue
                    xy = rng.uniform(low, high)
                    if any(np.linalg.norm(xy - other[1][:2, 3]) <
                           self.radii[name] + self.radii[other[0]] + self.gap for other in placed):
                        continue
                    corners += xy
                    points = np.vstack([np.column_stack([corners, np.full(len(corners), z)])
                                        for z in (0, h)])
                    pc = _camera_points(points, view)
                    pix = _project(pc, self.k)
                    if (np.min(pc[:, 2]) <= .001 or np.min(pix) < 1
                            or np.any(pix.max(axis=0) >= [self.w-1, self.h-1])):
                        continue
                    pose[:2, 3] = xy
                    placed.append((str(name), pose, yaw, corners))
                    break
                else:
                    break
            if len(placed) == len(names):
                return placed
        raise ValueError("Cannot fit the upright objects in table ROI and camera FOV; check height, K and mount")

    def _sticker(self, rgb, mask, instance, name, pose, view, texture, light):
        # The 35 mm square follows the object's top plane, including its yaw.
        d = 0.035 / 2
        points = np.array([[-d, d, self.tops[name]], [d, d, self.tops[name]],
                           [d, -d, self.tops[name]], [-d, -d, self.tops[name]]])
        proj = _project(_camera_points(points, view @ pose), self.k).astype("float32")
        x, y = np.floor(proj.min(axis=0)).astype(int)
        xmax, ymax = np.ceil(proj.max(axis=0)).astype(int) + 1
        x, y = max(x, 0), max(y, 0)
        xmax, ymax = min(xmax, self.w), min(ymax, self.h)
        th, tw = texture.shape[:2]
        src = np.float32([[0, 0], [tw-1, 0], [tw-1, th-1], [0, th-1]])
        proj -= [x, y]
        matrix = cv2.getPerspectiveTransform(src, proj)
        warped = cv2.warpPerspective(texture, matrix, (xmax-x, ymax-y), borderMode=cv2.BORDER_REPLICATE)
        region = np.zeros(warped.shape[:2], np.uint8)
        cv2.fillConvexPoly(region, np.rint(proj*16).astype(np.int32), 1, shift=4)
        covered = (region == 1) & (mask[y:ymax, x:xmax] == instance)
        rgb[y:ymax, x:xmax][covered] = np.uint8(np.clip(warped[covered] * light, 0, 255))

    def render(self, seed, appearance_seed=None):
        rng = np.random.default_rng(seed)
        appearance = np.random.default_rng(np.random.SeedSequence(
            [int(seed), 1] if appearance_seed is None else [int(appearance_seed), 2]))
        height = float(rng.uniform(*self.height_range))
        mount = self.mount.copy()
        mount[2, 3] = height
        view = np.eye(4)
        view[:3, :3] = mount[:3, :3].T
        view[:3, 3] = -view[:3, :3] @ mount[:3, 3]
        layout = self._layout(rng, view)

        light = np.r_[appearance.uniform(-.75, .75, 2), 1.]
        light /= np.linalg.norm(light)
        ambient_gain = appearance.uniform(.86, 1.10)
        table_color = appearance.uniform([154, 145, 127], [211, 207, 198])
        frame_color = appearance.uniform([103, 107, 110], [167, 171, 174])
        floor_color = appearance.uniform([64, 66, 66], [131, 130, 132])
        depth = np.float32(height + TABLE_ORIGIN_MM[2]*.001 - .004514) * self.inverse_ray_z
        rgb = np.full((self.h, self.w, 3), floor_color, dtype="uint8")
        mask = np.zeros((self.h, self.w), dtype="uint16")
        table_material = np.where(self.is_top[:, None], table_color, frame_color)
        table_rgb = np.uint8(table_material * _shading(self.table.normals, light)[:, None])
        draw(self.table.vertices, table_rgb, view, self.k, 0, rgb, depth, mask)

        shadow = np.zeros_like(mask, dtype=np.uint8)
        for name, _, _, footprint in layout:
            tips = footprint - self.tops[name]*light[:2]/light[2]
            xy = np.vstack([footprint, tips])
            hull = cv2.convexHull(xy.astype("float32")).reshape(-1, 2)
            points = np.column_stack([hull, np.zeros(len(hull))])
            pixels = _project(_camera_points(points, view), self.k)
            cv2.fillConvexPoly(shadow, np.rint(pixels*16).astype(np.int32), 255, shift=4)
        shadow = cv2.GaussianBlur(shadow, (0, 0), max(.8, self.k[0]*.002/height))
        # Only the z=0 work surface receives this planar shadow approximation.
        shadow[abs(depth - height*self.inverse_ray_z) > .001] = 0
        rgb = (rgb * (1-shadow[..., None].astype("float32")*.00085)).astype("uint8")

        objects = []
        for instance, (name, pose, yaw, corners) in enumerate(layout, 1):
            mesh = self.meshes[name]
            color, material_metadata = self._body_color(appearance)
            local_light = pose[:3, :3].T @ light
            colors = np.uint8(_shading(mesh.normals, local_light)[:, None] * color)
            draw(mesh.vertices, colors, view @ pose, self.k, instance, rgb, depth, mask)
            center = np.r_[pose[:2, 3], self.tops[name]/2]
            camera_center = _camera_points(center, view)
            objects.append(dict(instance_id=instance, class_id=shape_class_id(shape_for_asset(name)),
                                class_name=shape_for_asset(name), asset_id=name, geometry_profile="source_stl", yaw_rad=float(yaw),
                                dimensions_m=self.dims[name].tolist(), footprint_work_m=corners.tolist(),
                                T_work_from_object=pose.tolist(), center_world_m=center.tolist(),
                                center_camera_m=camera_center.tolist(),
                                center_uv=_project(camera_center, self.k).tolist(),
                                material_rgb=np.rint(color).astype(int).tolist(), label_design_id=None,
                                **material_metadata))
        for obj, (name, pose, _, _) in zip(objects, layout):
            instance = obj["instance_id"]
            if appearance.random() < self.sticker_probability:
                key = str(appearance.choice(tuple(self.stickers)))
                orientation = int(appearance.integers(4))
                tex = np.ascontiguousarray(np.rot90(self.stickers[key], orientation))
                self._sticker(rgb, mask, instance, name, pose, view, tex, .61+.39*light[2])
                obj.update(label_design_id=key, label_quarter_turns=orientation)
            iy, ix = np.nonzero(mask == instance)
            if not len(ix):
                raise ValueError(f"{name} has no visible mask")
            obj.update(bbox_xyxy=[int(ix.min()), int(iy.min()), int(ix.max()+1), int(iy.max()+1)],
                       visible_centroid_px=[float(ix.mean()), float(iy.mean())], visible_pixels=len(ix))
        texture = appearance.normal(1, .025, (12, 16)).astype("float32")
        gain = cv2.resize(texture, (self.w, self.h), interpolation=cv2.INTER_CUBIC)*ambient_gain
        rgb = np.clip(rgb * gain[..., None], 0, 255).astype("uint8")
        meta = dict(class_schema=CLASS_SCHEMA, **self.support_plane, objects=objects, camera_height_m=height, T_work_from_camera=mount.tolist(),
                    T_camera_from_work=view.tolist(), K_rect=self.cam["K_rect"], depth_unit="m",
                    light_direction_work=light.tolist(), exposure_gain=float(ambient_gain),
                    work_frame="work_surface", optical_frame="camera_color_optical_frame",
                    geometry_profile="source_stl", geometry_status="unverified_mm",
                    mount_status=self.config.get("mount_status", "simulation_assumption"))
        if self.body_material is not None:
            meta["body_material_contract"] = self.body_material
        return rgb, depth, mask, meta
