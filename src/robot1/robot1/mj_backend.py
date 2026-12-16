"""Optional MuJoCo 4.0.1 static RGB-D backend; source assets remain read-only.

Camera signs/frustum and Renderer output contracts were checked against:
https://mujoco.readthedocs.io/en/4.0.1/modeling.html#cameras
https://github.com/google-deepmind/mujoco/blob/4.0.1/src/engine/engine_vis_visualize.c
https://github.com/google-deepmind/mujoco/blob/4.0.1/python/mujoco/rendering/classic/renderer.py

The engine performs geometry rendering. Stickers retain the existing projective
RGB-only appearance layer; they do not change ideal depth or object dimensions.
"""
import argparse
import copy
import yaml
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from .render import (BODY_COLOR_POLICY, REALSIM_POLICY, Renderer, TABLE_ORIGIN_MM,
                     _camera_points, _project, _pose, realsim_policy, footprint_gap)
from .taxonomy import CLASS_SCHEMA, shape_class_id, shape_for_asset
from .paths import resource_path
from .workshop_light import (PROFILE as PANEL_PROFILE, add_panel_lights, integrate_panel,
                             panel_light_ids, panel_rig, panel_state, quadrature_offsets)

ENGINE_VERSION = "4.0.1"
BACKEND_VERSION = 2
OPTICAL_FROM_GL = np.diag([1., -1., -1.])
MAT_DETAIL = "materials/d435_mat_detail.png"
WORKSHOP_TEXTURES = (
    ("body_texture", "flat", [.995, .995, .995], [.995, .995, .995], [.93, .93, .93], .035),
    ("floor_texture", "flat", [.94, .94, .94], [.94, .94, .94], [.48, .49, .49], .10))


class BackendUnavailable(RuntimeError):
    def __init__(self, stage, detail):
        self.stage, self.detail = stage, detail
        super().__init__(f"MuJoCo {stage}: {detail}")

    def __reduce__(self):
        # ProcessPool workers must preserve the actual renderer failure.
        return type(self), (self.stage, self.detail)


def backend_contract(scene):
    if scene.get("mujoco_version", ENGINE_VERSION) != ENGINE_VERSION:
        raise ValueError(f"This backend requires MuJoCo {ENGINE_VERSION}")
    gl = scene.get("mujoco_gl", "egl")
    if gl not in ("egl", "osmesa", "glfw"):
        raise ValueError("mujoco_gl must be egl, osmesa or glfw")
    return dict(name="mujoco", implementation_version=BACKEND_VERSION,
                engine_version_required=ENGINE_VERSION, gl_backend=gl,
                depth="Renderer_metric_optical_axial_Z", image_origin="top_left_pixel_center",
                stickers=("native_label15_surface_textures" if scene.get("label_dataset") else
                          "source_top_face_depth_and_normal_checked_RGB_composite" if realsim_policy(scene)
                          else "existing_mask_clipped_top_plane_RGB_composite"))


def camera_attributes(camera, work_from_optical):
    """Convert ROS optical +Z/down-Y to MuJoCo -Z/up-Y, including pixel centers."""
    tf = np.asarray(work_from_optical, dtype=float)
    if (tf.shape != (4, 4) or not np.isfinite(tf).all()
            or not np.allclose(tf[3], [0, 0, 0, 1])
            or not np.allclose(tf[:3, :3].T @ tf[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(tf[:3, :3]), 1)):
        raise ValueError("Expected a rigid work-from-optical camera transform")
    width, height = int(camera["width"]), int(camera["height"])
    fx, fy, cx, cy = (float(camera[k]) for k in ("fx", "fy", "cx", "cy"))
    if min(width, height, fx, fy) <= 0 or not np.isfinite([fx, fy, cx, cy]).all():
        raise ValueError("Invalid camera grid or intrinsics")
    gl_rotation = tf[:3, :3] @ OPTICAL_FROM_GL
    return dict(name="rgb_rect", mode="fixed", pos=_numbers(tf[:3, 3]),
                xyaxes=_numbers(np.r_[gl_rotation[:, 0], gl_rotation[:, 1]]),
                resolution=f"{width} {height}", sensorsize="1 1", focalpixel=_numbers([fx, fy]),
                # The normalized 1x1 sensor only fixes ratios; it is not a
                # measurement of a physical D435i sensor. OpenGL window centers
                # are half-integers; our pixel indices have centers at integers.
                principalpixel=_numbers([(width-1)/2-cx, (height-1)/2-cy]), ipd="0")


def _numbers(values):
    return " ".join(format(float(v), ".17g") for v in np.asarray(values).ravel())


def instance_mask(segmentation, geom_to_instance, geom_type):
    """MuJoCo returns (object ID, object type), not an instance ID image."""
    if segmentation.ndim != 3 or segmentation.shape[2] != 2:
        raise ValueError("Unexpected MuJoCo segmentation output")
    result = np.zeros(segmentation.shape[:2], dtype=np.uint16)
    geoms = segmentation[..., 1] == geom_type
    for geom_id, instance_id in geom_to_instance.items():
        if not 1 <= instance_id <= np.iinfo(np.uint16).max:
            raise ValueError("Invalid instance ID")
        result[geoms & (segmentation[..., 0] == geom_id)] = instance_id
    return result


class SceneBuilder(Renderer):
    """Library-independent scene description, sharing the existing placement policy."""
    def __init__(self, camera, config, reference_dir=None):
        if reference_dir is None:
            reference_dir = resource_path("assets/reference")
        self.contract = backend_contract(config)
        super().__init__(camera, config, reference_dir)
        self.reference_dir = Path(reference_dir).resolve()
        appearance = config.get("appearance_profile")
        if appearance not in (None, "workshop_reference_v2", PANEL_PROFILE):
            raise ValueError(f"Unsupported appearance_profile: {appearance}")
        self.workshop = appearance is not None
        self.panel = appearance == PANEL_PROFILE
        if self.workshop and not self.realsim:
            raise ValueError(f"{appearance} requires the stable support scene")

    def prepare(self, seed, appearance_seed=None):
        if self.realsim:
            return self._prepare_realsim(seed, appearance_seed)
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
        gain = float(appearance.uniform(.86, 1.10))
        table_color = appearance.uniform([154, 145, 127], [211, 207, 198])
        frame_color = appearance.uniform([103, 107, 110], [167, 171, 174])
        floor_color = appearance.uniform([64, 66, 66], [131, 130, 132])
        objects, colors = [], {}
        for instance, (name, pose, yaw, corners) in enumerate(layout, 1):
            color, material_metadata = self._body_color(appearance)
            colors[instance] = color
            center = np.r_[pose[:2, 3], self.tops[name]/2]
            camera_center = _camera_points(center, view)
            objects.append(dict(instance_id=instance, class_id=shape_class_id(shape_for_asset(name)),
                class_name=shape_for_asset(name), asset_id=name, geometry_profile="source_stl", yaw_rad=float(yaw),
                dimensions_m=self.dims[name].tolist(), footprint_work_m=corners.tolist(),
                T_work_from_object=pose.tolist(), center_world_m=center.tolist(),
                center_camera_m=camera_center.tolist(), center_uv=_project(camera_center, self.k).tolist(),
                material_rgb=np.rint(color).astype(int).tolist(), label_design_id=None,
                **material_metadata))
        # Preserve the existing draw order of appearance RNG, independently of
        # geometry ID and before the exposure texture is sampled.
        for obj in objects:
            if appearance.random() < self.sticker_probability:
                obj.update(label_design_id=str(appearance.choice(tuple(self.stickers))),
                           label_quarter_turns=int(appearance.integers(4)))
        texture = appearance.normal(1, .025, (12, 16)).astype("float32")
        metadata = dict(class_schema=CLASS_SCHEMA, **self.support_plane, objects=objects, camera_height_m=height, T_work_from_camera=mount.tolist(),
            T_camera_from_work=view.tolist(), K_rect=self.cam["K_rect"], depth_unit="m",
            light_direction_work=light.tolist(), exposure_gain=gain,
            work_frame="work_surface", optical_frame="camera_color_optical_frame",
            geometry_profile="source_stl", geometry_status="unverified_mm",
            mount_status=self.config.get("mount_status", "simulation_assumption"),
            renderer_backend=copy.deepcopy(self.contract), static_scene=True,
            table_material_rgb=table_color.tolist(), frame_material_rgb=frame_color.tolist(),
            table_material_policy="one_material_for_source_assembly; frame_color_draw_retained_for_CPU_RNG_compatibility",
            floor_material_rgb=floor_color.tolist())
        if self.body_material is not None:
            metadata["body_material_contract"] = copy.deepcopy(self.body_material)
        return dict(metadata=metadata, object_colors=colors, exposure_texture=texture)

    def _prepare_realsim(self, seed, appearance_seed):
        rng = np.random.default_rng(seed)
        appearance = np.random.default_rng(np.random.SeedSequence(
            [int(seed), 1] if appearance_seed is None else [int(appearance_seed), 2]))
        height = float(rng.uniform(*self.height_range))
        mount = self.mount.copy()
        mount[2, 3] = height
        from scipy.spatial.transform import Rotation
        jitter = float(self.config["camera_tilt_jitter_deg"])
        mount[:3, :3] = Rotation.from_euler("xy", rng.uniform(-jitter, jitter, 2), degrees=True).as_matrix() @ mount[:3, :3]
        view = np.linalg.inv(mount)
        objects = self._stable_layout(rng, view)
        colors = {}
        for obj in objects:
            color, material = self._body_color(appearance)
            colors[obj["instance_id"]] = color
            obj.update(material_rgb=np.rint(color).astype(int).tolist(), label_design_id=None, **material)
            if appearance.random() < self.sticker_probability:
                obj.update(label_design_id=str(appearance.choice(tuple(self.stickers))),
                           label_quarter_turns=int(appearance.integers(4)))
        light_angle = np.deg2rad(float(self.config["light_direction_jitter_deg"]))
        light = np.r_[appearance.uniform(-np.tan(light_angle), np.tan(light_angle), 2), 1.]
        if self.workshop:
            base = np.asarray(self.config.get("lighting", {}).get("direction_work", [-.35, -.45, 1.]), float)
            if base.shape != (3,) or not np.isfinite(base).all() or base[2] <= 0:
                raise ValueError("Workshop light direction must point above the support plane")
            light = base/np.linalg.norm(base) + np.r_[light[:2], 0.]
        light /= np.linalg.norm(light)
        gain = float(appearance.uniform(*self.config["light_intensity_range"]))
        table_color = np.asarray(self.config["supply_plate_rgb"], float) * appearance.uniform(.90, 1.10)
        metadata = dict(class_schema=CLASS_SCHEMA, **self.support_plane, scene_policy=REALSIM_POLICY,
            objects=objects, camera_height_m=height, T_work_from_camera=mount.tolist(),
            T_camera_from_work=view.tolist(), K_rect=self.cam["K_rect"], depth_unit="m",
            depth_definition="rectified_RGB_optical_axial_Z", light_direction_work=light.tolist(),
            exposure_gain=gain, work_frame="work_surface", optical_frame="camera_color_optical_frame",
            geometry_profile="source_stl", geometry_status="unverified_mm",
            mount_status=self.config["mount_status"], camera_profile_status=self.cam.get("calibration_status", self.cam["source"]),
            robot_clearance_status="unmeasured_not_evaluated", simulation_only=True,
            renderer_backend=copy.deepcopy(self.contract), static_scene=True,
            supply_plate_size_m=(2*self.supply_half).tolist(), object_center_roi_size_m=(2*self.center_half).tolist(),
            table_material_rgb=table_color.tolist(), frame_material_rgb=[155, 160, 165],
            floor_material_rgb=[52, 56, 59], table_material_policy="teal_plate_with_aluminium_grooves",
            rgb_augmentation_seed=int(appearance.integers(0, 2**63)),
            body_material_contract=copy.deepcopy(self.body_material))
        if self.workshop:
            metadata["appearance_profile"] = self.config["appearance_profile"]
            metadata["workshop"] = self._workshop_settings()
            metadata["world_textures"] = [dict(name=name, type="2d", builtin=builtin,
                rgb1=list(rgb1), rgb2=list(rgb2), mark="random", markrgb=list(marks),
                random=probability, width=1024, height=1024)
                for name, builtin, rgb1, rgb2, marks, probability in WORKSHOP_TEXTURES]
            metadata["procedural_textures"] = dict(
                recipe="workshop_multiscale_wear_and_brushing_v1", calibrated=False,
                seed=metadata["rgb_augmentation_seed"], resolution=1024,
                source="deterministic_synthetic_surface_only_no_reference_photo_pixels",
                plate=dict(file="plate_surface.png", multiplier_range=[.75, 1.10],
                           encoding_divisor=1.10, mottle_sigma=[.045, .014, .005],
                           worn_patches=7, scratches=65),
                aluminium=dict(file="aluminium_surface.png", multiplier_range=[.92, 1.04],
                               encoding_divisor=1.04, brushing_sigma=.009, blemishes=4))
            settings = self.config.get("lighting", {})
            levels = {key: float(settings.get(key, default)) for key, default in (
                ("ambient", .22), ("key_diffuse", .72),
                ("fill_diffuse", .30), ("key_specular", .28))}
            if any(not np.isfinite(value) or value < 0 for value in levels.values()):
                raise ValueError("Workshop light levels must be finite and nonnegative")
            light_rgb = np.asarray(settings.get("rgb", [.88, 1., 1.]), float)
            if light_rgb.shape != (3,) or not np.isfinite(light_rgb).all() or np.any((light_rgb < 0) | (light_rgb > 1)):
                raise ValueError("Workshop lighting.rgb must contain three values in 0..1")
            exposure_range = np.asarray(self.config.get("exposure_gain_range", [.94, 1.06]), float)
            if (exposure_range.shape != (2,) or not np.isfinite(exposure_range).all()
                    or exposure_range[0] <= 0 or exposure_range[1] < exposure_range[0]):
                raise ValueError("Invalid exposure_gain_range")
            metadata.update(
                light_intensity_multiplier=gain,
                exposure_gain=float(appearance.uniform(*exposure_range)),
                lighting=dict(calibrated=False, units="relative_renderer_intensity_not_lux",
                    intensity_multiplier=gain, key_direction_work=light.tolist(),
                    rgb=light_rgb.tolist(), base_direction_work=base.tolist(),
                    color_source="reference_photo_cast_assumption_not_measured_CCT",
                    key_diffuse=levels["key_diffuse"]*gain,
                    fill_diffuse=levels["fill_diffuse"]*gain,
                    ambient=levels["ambient"]*gain,
                    key_specular=levels["key_specular"]*gain,
                    fill_direction_work=[.55, .25, 1.],
                    exposure_gain_range=exposure_range.tolist(),
                    antialias_samples=4, shadow_map_size=4096),
                table_material_policy="native_world_textures_teal_mat_T_slot_aluminium",
                frame_material_rgb=metadata["workshop"]["aluminium_rgb"],
                floor_material_rgb=metadata["workshop"]["floor_rgb"],
                material_calibrated=False,
                illumination_calibrated=False,
                camera_optics=dict(width=self.w, height=self.h, source=self.cam["source"],
                    K_status=self.cam.get("calibration_status", "example_unmeasured" if self.cam["source"] == "example" else "unspecified"), rectified=True,
                    model="native_MuJoCo_rectified_pinhole_no_added_lens_distortion",
                    fov_x_deg=float(np.rad2deg(np.arctan((self.k[2]+.5)/self.k[0])
                                              + np.arctan((self.w-.5-self.k[2])/self.k[0]))),
                    fov_y_deg=float(np.rad2deg(np.arctan((self.k[3]+.5)/self.k[1])
                                              + np.arctan((self.h-.5-self.k[3])/self.k[1])))),
                scene_context_geometry="visual_and_RGB_depth_occlusion_only_no_dynamic_contacts")
            if self.panel:
                mat = metadata["procedural_textures"]["plate"]
                mat.update(mottle_sigma=[.018, .008, .003], worn_patches=3, scratches=22,
                           detail_asset=MAT_DETAIL, detail_pixel_pitch_m=.001,
                           mat_size_m=[float(2*self.supply_half[0]), float(2*self.supply_half[1]
                                       + metadata["workshop"]["mat_extension_towards_negative_y_m"])])
                metadata["procedural_textures"].update(recipe="D435_mat_detail_and_seeded_brushed_metal_v3",
                    source="mat_high_frequency_from_unoccupied_D435_patch_other_textures_procedural",
                    mat_detail_source_rgb_sha256="586b9ebe49d5f73872e1e0723fcdb22a83457ca08a5441015ac409b42285a597",
                    mat_detail_source_xyxy=[305, 361, 447, 464])
                rig = panel_rig(settings, seed, seed if appearance_seed is None else appearance_seed,
                                float(self.config["light_direction_jitter_deg"]))
                center, _ = panel_state(rig)
                direction = (center/np.linalg.norm(center)).tolist()
                metadata["light_direction_work"] = direction
                # Room bounce and exposure are independent of the panel power.
                metadata["lighting"].update(panel=rig, shutter_center_work_m=center.tolist(),
                    key_direction_work=direction, fill_direction_work=rig["fill_direction_work"],
                    ambient=levels["ambient"], fill_diffuse=levels["fill_diffuse"],
                    rgb_supersample_axis=2, framebuffer_msaa_samples=0,
                    shadow_map_size=1536, attenuation="inverse_square_relative_to_reference_distance")
        label = self.config.get("label_dataset", {})
        if label.get("view_role") == "inspection_side":
            radius = float(label["platform_radius_m"])
            if not self.workshop or not np.isfinite(radius) or radius <= 0:
                raise ValueError("Side views need a workshop scene and a positive platform radius")
            metadata.update(inspection_platform=dict(radius_m=radius, measured=False),
                            table_material_policy="synthetic_red_turntable",
                            table_material_rgb=appearance.integers([165, 15, 18], [250, 60, 58]).tolist())
        return dict(metadata=metadata, object_colors=colors,
                    exposure_texture=appearance.normal(1, .025, (12, 16)).astype("float32"))

    def _workshop_settings(self):
        """Small, explicit reference-workshop model; dimensions remain assumptions."""
        source = self.config.get("workshop", {})
        settings = dict(
            table_size_m=[float(v) for v in source.get("table_size_m", [.76, .64])],
            extrusion_pitch_m=float(source.get("extrusion_pitch_m", .04)),
            plate_thickness_m=float(source.get("plate_thickness_m", .003)),
            aluminium_rgb=[float(v) for v in source.get("aluminium_rgb", [178, 183, 186])],
            fixture_rgb=[float(v) for v in source.get("fixture_rgb", [24, 27, 29])],
            floor_rgb=[float(v) for v in source.get("floor_rgb", [108, 110, 110])],
            body_specular=float(source.get("body_specular", .12)),
            plate_specular=float(source.get("plate_specular", .15)),
            aluminium_specular=float(source.get("aluminium_specular", .65)),
            calibrated=False, geometry_source="reference_photo_visual_model_unmeasured",
            texture_coordinates="native_geom_local_metre_scale",
            plate_texture="native_seeded_multiscale_wear_and_scratches",
            body_shininess=.12, plate_shininess=.12, aluminium_shininess=.45,
            fixture_specular=.12, fixture_shininess=.15, floor_specular=.03,
            aluminium_slot_width_m=.004, floor_height_m=-.72)
        table = np.asarray(settings["table_size_m"])
        if (table.shape != (2,) or not np.isfinite(table).all()
                or np.any(table < 2*self.supply_half+.08)):
            raise ValueError("Workshop table must surround the supply plate")
        if not (.025 <= settings["extrusion_pitch_m"] <= .08
                and .001 <= settings["plate_thickness_m"] <= .015):
            raise ValueError("Invalid workshop extrusion pitch or plate thickness")
        for name in ("aluminium_rgb", "fixture_rgb", "floor_rgb"):
            value = np.asarray(settings[name])
            if value.shape != (3,) or not np.isfinite(value).all() or np.any((value < 0) | (value > 255)):
                raise ValueError(f"Invalid workshop {name}")
        for name in ("body_specular", "plate_specular", "aluminium_specular"):
            if not np.isfinite(settings[name]) or not 0 <= settings[name] <= 1:
                raise ValueError(f"Invalid workshop {name}")
        if self.panel:
            extension = float(source["mat_extension_towards_negative_y_m"])
            if not 0 <= extension <= table[1]/2-self.supply_half[1]:
                raise ValueError("Photo-framed mat must fit on the table")
            settings.update(mat_extension_towards_negative_y_m=extension,
                            mat_extent_source="D435_lower_edge_out_of_frame_visual_estimate",
                            plate_shininess=.19)
        return settings

    def texture_assets(self, prepared):
        """PNG virtual assets: the same native surfaces for generation and GUI.

        Cache only the current appearance. Neither dataset generation nor the
        viewer writes texture assets; the standalone XML command exports them.
        """
        if not self.workshop:
            return {}
        recipe = prepared["metadata"]["procedural_textures"]
        signature = yaml.safe_dump(recipe, sort_keys=True)
        if getattr(self, "_texture_asset_signature", None) == signature:
            return self._texture_asset_cache
        rng = np.random.default_rng(np.random.SeedSequence([int(recipe["seed"]), 7301]))
        size = int(recipe["resolution"])

        def field(rows, columns, sigma):
            return cv2.resize(rng.normal(0, sigma, (rows, columns)).astype(np.float32),
                              (size, size), interpolation=cv2.INTER_CUBIC)

        def patches(count, low, high):
            image = np.zeros((size, size), np.float32)
            for _ in range(count):
                center = tuple(int(v) for v in rng.integers(0, size, 2))
                axes = tuple(int(v) for v in rng.integers(size//35, size//9, 2))
                cv2.ellipse(image, center, axes, float(rng.uniform(0, 180)), 0, 360,
                            float(rng.uniform(low, high)), -1)
            return cv2.GaussianBlur(image, (0, 0), size/90)

        plate = recipe["plate"]
        surface = np.full((size, size), .94, np.float32)
        for shape, sigma in zip(((5, 7), (31, 45), (256, 256)), plate["mottle_sigma"]):
            surface += field(*shape, sigma)
        surface += patches(plate["worn_patches"], -.025, .055)
        scratches = np.zeros_like(surface)
        for _ in range(plate["scratches"]):
            start = rng.integers(0, size, 2)
            direction = rng.uniform(-np.pi, np.pi)
            end = start + rng.uniform(size/50, size/5)*np.array([np.cos(direction), np.sin(direction)])
            cv2.line(scratches, tuple(int(v) for v in start), tuple(int(v) for v in end),
                     float(rng.uniform(-.025, .045)), 1)
        surface += cv2.GaussianBlur(scratches, (0, 0), .7)
        if self.panel:
            # This tile contains only local surface contrast, with broad lighting
            # removed. Sample it in mat coordinates to keep wear on the surface.
            tile = cv2.imread(str(resource_path("assets") / plate["detail_asset"]), cv2.IMREAD_UNCHANGED)
            if tile is None or tile.ndim != 2 or tile.dtype != np.uint16:
                raise ValueError("Expected the 16-bit D435 mat surface detail tile")
            extent = np.asarray(plate["mat_size_m"])/plate["detail_pixel_pitch_m"]
            offset = rng.uniform([0, 0], [tile.shape[1], tile.shape[0]])
            x, y = np.meshgrid(*(np.linspace(start, start+span, size, dtype=np.float32)
                                 for start, span in zip(offset, extent)))
            detail = cv2.remap(tile, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            surface *= detail.astype(np.float32)/32768.
        aluminium = recipe["aluminium"]
        brushing = rng.normal(0, aluminium["brushing_sigma"], (1, size)).astype(np.float32)
        metal = .99 + np.repeat(brushing, size, axis=0) + field(8, 13, .009)
        metal += patches(aluminium["blemishes"], -.022, .008)
        assets = {}
        for values, settings in ((surface, plate), (metal, aluminium)):
            values = np.clip(values, *settings["multiplier_range"])/settings["encoding_divisor"]
            pixels = np.repeat(np.rint(values*255).astype(np.uint8)[..., None], 3, axis=2)
            success, encoded = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            if not success:
                raise OSError("Could not encode native workshop surface texture")
            assets[settings["file"]] = encoded.tobytes()
        self._texture_asset_signature, self._texture_asset_cache = signature, assets
        return assets

    def compile_model(self, engine, prepared, *, dynamic=False):
        return engine.MjModel.from_xml_string(self.xml(prepared, dynamic=dynamic),
                                             assets=self.texture_assets(prepared))

    def _stable_layout(self, rng, view):
        """Place transformed footprints first; contact dynamics is evaluated by the engine."""
        label = self.config.get("label_dataset", {})
        inspection_side = label.get("view_role") == "inspection_side"
        if inspection_side and rng.random() < label["empty_scene_probability"]:
            return []
        minimum = max(self.count_range[0], label.get("layout_min_objects", 0))
        if not 0 <= minimum <= self.count_range[1]:
            raise ValueError("label layout_min_objects exceeds the scene count range")
        names = rng.choice(tuple(self.meshes), int(rng.integers(*[minimum, self.count_range[1]+1])),
                           replace=self.asset_sampling == "with_replacement")
        for _ in range(60):
            objects = []
            for name in names:
                candidates = self.support_candidates[name]
                # Give upright, upside-down and side roles equal opportunity;
                # many tessellated side faces must not dominate the dataset.
                roles = sorted({c["role"] for c in candidates})
                role = "upright" if inspection_side else str(rng.choice(roles))
                choices = [c for c in candidates if c["role"] == role]
                candidate = choices[int(rng.integers(len(choices)))]
                vertices = self.meshes[name].vertices.reshape(-1, 3)
                for _ in range(100):
                    yaw = float(rng.uniform(-np.pi, np.pi))
                    pose = _pose(yaw, [0, 0])
                    pose[:3, :3] = pose[:3, :3] @ candidate["rotation"]
                    rotated = vertices @ pose[:3, :3].T
                    center_source = (vertices.min(0)+vertices.max(0))/2
                    rotated_center = pose[:3, :3] @ center_source
                    pose[2, 3] = -float(rotated[:, 2].min()) + self.config["settling"]["initial_drop_m"]
                    hull = cv2.convexHull(rotated[:, :2].astype(np.float32)).reshape(-1, 2)
                    low = np.maximum(-self.supply_half + self.edge - hull.min(0), -self.center_half-rotated_center[:2])
                    high = np.minimum(self.supply_half - self.edge - hull.max(0), self.center_half-rotated_center[:2])
                    if np.any(low >= high):
                        continue
                    xy = rng.uniform(low, high)
                    footprint = hull + xy
                    if any(footprint_gap(footprint, o["footprint_work_m"]) < self.gap for o in objects):
                        continue
                    pose[:2, 3] = xy
                    points = rotated + pose[:3, 3]
                    pc = _camera_points(points, view)
                    uv = _project(pc, self.k)
                    if pc[:, 2].min() <= .001 or np.any(uv.min(0) < 1) or np.any(uv.max(0) >= [self.w-1, self.h-1]):
                        continue
                    center = pose[:3, :3] @ center_source + pose[:3, 3]
                    center_camera = _camera_points(center, view)
                    from scipy.spatial.transform import Rotation
                    objects.append(dict(instance_id=len(objects)+1, class_id=shape_class_id(shape_for_asset(name)),
                        class_name=shape_for_asset(name), asset_id=str(name), geometry_profile="source_stl",
                        yaw_rad=yaw, stable_pose_id=candidate["stable_pose_id"], stable_pose_role=candidate["role"],
                        support_stability=candidate["stability"], support_normal_source=candidate["support_normal_source"],
                        symmetry_equivalent_support_faces=candidate["equivalent_support_faces"],
                        support_margin_m=candidate["support_margin_m"], dimensions_m=self.dims[name].tolist(),
                        footprint_work_m=footprint.tolist(),
                        center_source_m=center_source.tolist(), center_definition="source_mesh_AABB_geometric_center_symmetric_prism",
                        T_work_from_object=pose.tolist(), T_work_from_object_initial=pose.tolist(),
                        orientation_xyzw=Rotation.from_matrix(pose[:3, :3]).as_quat().tolist(),
                        center_world_m=center.tolist(), center_camera_m=center_camera.tolist(),
                        center_uv=_project(center_camera, self.k).tolist()))
                    break
                else:
                    break
            if len(objects) == len(names):
                return objects
        raise ValueError("Cannot fit stable-pose objects on supply plate/center ROI with configured gap/FOV")

    def xml(self, prepared, *, dynamic=False):
        meta = prepared["metadata"]
        root = ET.Element("mujoco", model="robot1_static_rgbd")
        ET.SubElement(root, "compiler", angle="radian", fusestatic="false")
        ET.SubElement(root, "option", gravity="0 0 -9.81" if dynamic else "0 0 0", timestep="0.002")
        # Explicit extent keeps clipping planes in metres, independent of meshes.
        ET.SubElement(root, "statistic", extent="1", center="0 0 0")
        visual = ET.SubElement(root, "visual")
        rgb_scale = meta.get("lighting", {}).get("rgb_supersample_axis", 1)
        ET.SubElement(visual, "global", offwidth=str(self.w*rgb_scale), offheight=str(self.h*rgb_scale))
        if self.workshop:
            ET.SubElement(visual, "quality", offsamples=str(meta["lighting"].get("framebuffer_msaa_samples", 4)),
                          shadowsize=str(meta["lighting"]["shadow_map_size"]))
        else:
            ET.SubElement(visual, "quality", offsamples="0")
        ET.SubElement(visual, "map", znear="0.01", zfar="5", **({"shadowscale": "1"} if self.panel else {}))
        ET.SubElement(visual, "headlight", active="0")
        default = ET.SubElement(root, "default")
        ET.SubElement(default, "geom", contype="1" if dynamic else "0", conaffinity="1" if dynamic else "0", group="0",
                      friction="0.8 0.01 0.001", solref="0.01 1", solimp="0.95 0.99 0.001")
        asset = ET.SubElement(root, "asset")
        ET.SubElement(asset, "mesh", name="worktable_source",
            file=str(self.reference_dir / "VIsion_Test_Worktable_ASM.STL"), scale="0.001 0.001 0.001")
        # Instances may share an asset; declare each source mesh once while
        # preserving the historical asset order for unique-asset scenes.
        for name in dict.fromkeys(obj["asset_id"] for obj in meta["objects"]):
            ET.SubElement(asset, "mesh", name="mesh_"+name,
                file=str(self.reference_dir / "objects" / (name+".stl")), scale="0.001 0.001 0.001")
        world = ET.SubElement(root, "worldbody")
        light = np.asarray(meta["light_direction_work"])
        if self.panel:
            add_panel_lights(world, meta["lighting"])
        elif self.workshop:
            lights = meta["lighting"]
            cast = np.asarray(lights["rgb"])
            ambient_on_fill = self.config.get("label_dataset", {}).get("unshadowed_ambient", False)
            ET.SubElement(world, "light", name="sample_light", type="directional", pos=_numbers(2*light),
                          dir=_numbers(-light), ambient="0 0 0" if ambient_on_fill else _numbers(cast*lights["ambient"]),
                          diffuse=_numbers(cast*lights["key_diffuse"]),
                          specular=_numbers(cast*lights["key_specular"]), castshadow="true")
            fill = np.asarray(lights["fill_direction_work"])
            fill /= np.linalg.norm(fill)
            ET.SubElement(world, "light", name="workshop_fill", type="directional", pos=_numbers(2*fill),
                          dir=_numbers(-fill), ambient=_numbers(cast*lights["ambient"]) if ambient_on_fill else "0 0 0", diffuse=_numbers(cast*lights["fill_diffuse"]),
                          specular="0 0 0", castshadow="false")
        else:
            ET.SubElement(world, "light", name="sample_light", type="directional", pos=_numbers(2*light),
                          dir=_numbers(-light), ambient="0.2 0.2 0.2", diffuse="0.8 0.8 0.8",
                          specular="0.1 0.1 0.1", castshadow="true")
        ET.SubElement(world, "camera", **camera_attributes(self.cam, meta["T_work_from_camera"]))
        rgba = lambda color: _numbers(np.r_[np.asarray(color)/255., 1.])
        if self.workshop:
            self._workshop_world(asset, world, meta, rgba)
        else:
            ET.SubElement(world, "geom", name="floor", type="plane", size="3 3 0.1",
                          pos=_numbers([0, 0, -TABLE_ORIGIN_MM[2]*.001+.004514]),
                          # The lowest receiver has nothing below it to shadow.
                          # Exclude its own shadow-map pass to prevent plane acne;
                          # it still receives shadows from the table and objects.
                          castshadow="false", rgba=rgba(meta["floor_material_rgb"]))
        # Original assembled STL, including its frame, translated into the same
        # work-surface frame as the CPU backend. No source mesh is rewritten.
        if "inspection_platform" in meta:
            # The contact model and the rendered support share the z=0 top face.
            ET.SubElement(world, "geom", name="worktable", type="cylinder",
                          size=_numbers([meta["inspection_platform"]["radius_m"], .005]),
                          pos="0 0 -0.005", rgba=rgba(meta["table_material_rgb"]))
        elif self.workshop:
            thickness = meta["workshop"]["plate_thickness_m"]
            half_extension = meta["workshop"].get("mat_extension_towards_negative_y_m", 0.)/2
            ET.SubElement(world, "geom", name="worktable", type="box",
                          size=_numbers([self.supply_half[0], self.supply_half[1]+half_extension, thickness/2]),
                          pos=_numbers([0, -half_extension if half_extension else 0, -thickness/2]), material="plate_material")
        elif self.realsim:
            ET.SubElement(asset, "material", name="plate_material", rgba=rgba(meta["table_material_rgb"]),
                          specular="0.25", shininess="0.35")
            ET.SubElement(asset, "material", name="aluminium_material", rgba="0.58 0.62 0.65 1",
                          specular="0.65", shininess="0.7")
            ET.SubElement(world, "geom", name="worktable", type="box", size=_numbers([*self.supply_half, .005]),
                          pos="0 0 -0.005", material="plate_material")
            # Extrusion-like aluminium bars/slots surround the model supply plate.
            # They are appearance context, not additional dynamic supports.
            for index, x in enumerate(np.arange(-.30, .301, .04)):
                ET.SubElement(world, "geom", name=f"aluminium_{index}", type="box", size="0.018 0.23 0.01",
                              pos=_numbers([x, 0, -.025]), material="aluminium_material",
                              contype="0", conaffinity="0")
        else:
            ET.SubElement(world, "geom", name="worktable", type="mesh", mesh="worktable_source",
                          pos=_numbers(-TABLE_ORIGIN_MM*.001), rgba=rgba(meta["table_material_rgb"]))
        for obj in meta["objects"]:
            instance, name, yaw = obj["instance_id"], obj["asset_id"], obj["yaw_rad"]
            pose = np.asarray(obj["T_work_from_object"])
            if self.realsim:
                from scipy.spatial.transform import Rotation
                q = Rotation.from_matrix(pose[:3, :3]).as_quat()
                quat = np.r_[q[3], q[:3]]
            else:
                quat = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
            body = ET.SubElement(world, "body", name=f"object_{instance}", pos=_numbers(pose[:3, 3]), quat=_numbers(quat))
            if dynamic:
                ET.SubElement(body, "freejoint", name=f"free_{instance}")
            attributes = dict(name=f"instance_{instance}", type="mesh", mesh="mesh_"+name,
                              rgba=rgba(prepared["object_colors"][instance]))
            if self.workshop:
                attributes["material"] = "body_material"
            ET.SubElement(body, "geom", **attributes)
            if self.config.get("label_dataset") and not dynamic:
                from .label_stickers import add_native_sticker
                add_native_sticker(asset, body, obj, self.config["label_dataset"]["texture_dir"],
                                   cast_shadow=self.config["label_dataset"].get("paper_cast_shadow", True))
        return ET.tostring(root, encoding="unicode")

    def _workshop_world(self, asset, world, meta, rgba):
        """Reference workshop context, rendered by the same engine as RGB-D.

        Seeded surface PNGs are virtual MuJoCo assets shared with the viewer;
        the standalone XML exporter writes the identical referenced bytes.
        Context geoms affect visibility/depth but never settling contacts.
        """
        settings = meta["workshop"]
        for texture in meta["world_textures"]:
            ET.SubElement(asset, "texture", **{name: _numbers(value) if isinstance(value, list) else str(value)
                                              for name, value in texture.items()})
        surfaces = meta["procedural_textures"]
        for name, key in (("plate_texture", "plate"), ("aluminium_texture", "aluminium")):
            ET.SubElement(asset, "texture", name=name, type="2d", file=surfaces[key]["file"])
        ET.SubElement(asset, "material", name="plate_material", texture="plate_texture",
                      texuniform="false", texrepeat="1 1",
                      rgba=rgba(np.asarray(meta["table_material_rgb"])*surfaces["plate"]["encoding_divisor"]),
                      specular=str(settings["plate_specular"]), shininess=str(settings["plate_shininess"]))
        ET.SubElement(asset, "material", name="aluminium_material", texture="aluminium_texture",
                      texuniform="true", texrepeat="6 1",
                      rgba=rgba(np.asarray(settings["aluminium_rgb"])*surfaces["aluminium"]["encoding_divisor"]),
                      specular=str(settings["aluminium_specular"]), shininess=str(settings["aluminium_shininess"]))
        ET.SubElement(asset, "material", name="body_material", texture="body_texture",
                      texuniform="true", texrepeat="12 12", rgba="1 1 1 1",
                      specular=str(settings["body_specular"]), shininess=str(settings["body_shininess"]))
        ET.SubElement(asset, "material", name="fixture_material", rgba=rgba(settings["fixture_rgb"]),
                      specular=str(settings["fixture_specular"]), shininess=str(settings["fixture_shininess"]))
        ET.SubElement(asset, "material", name="slot_material", rgba="0.13 0.15 0.16 1", specular="0.18")
        ET.SubElement(asset, "material", name="floor_material", texture="floor_texture",
                      texuniform="true", texrepeat="1 1", rgba=rgba(settings["floor_rgb"]), specular=str(settings["floor_specular"]))

        def geom(name, kind, material, *, pos=None, size=None, **attributes):
            attrs = dict(name=name, type=kind, material=material, contype="0", conaffinity="0")
            if pos is not None:
                attrs["pos"] = _numbers(pos)
            if size is not None:
                attrs["size"] = _numbers(size)
            attrs.update(attributes)
            return ET.SubElement(world, "geom", **attrs)

        geom("floor", "plane", "floor_material", pos=[0, 0, settings["floor_height_m"]],
             size=[3, 3, .1], castshadow="false")
        if "inspection_platform" in meta:
            geom("pedestal", "cylinder", "slot_material", pos=[0, 0, -.045], size=[.035, .035])
            geom("base", "cylinder", "fixture_material", pos=[0, 0, -.095], size=[.22, .015])
            for i, angle in enumerate(np.arange(12) * np.pi / 6):
                geom(f"bolt_{i}", "cylinder", "aluminium_material",
                     pos=[.18*np.cos(angle), .18*np.sin(angle), -.078], size=[.008, .002])
            if "label_camera" in meta:
                # Vary the background independently of the sticker class.
                camera = meta["label_camera"]
                a = camera["azimuth_rad"]
                axis = np.array([np.cos(a), np.sin(a), 0.])
                right = np.array([-np.sin(a), np.cos(a), 0.])
                origin = -.45*axis + [0., 0., .10]
                yaw = _numbers([0., 0., a])
                geom("backdrop", "box", "plate_material", pos=origin, size=[.005, 1., .65],
                     euler=yaw, rgba=rgba(camera["backdrop_rgb"]))
                for i, u in enumerate(camera["rail_offsets_m"]):
                    geom(f"rail_{i}", "box", "aluminium_material", pos=origin+.02*axis+u*right,
                         size=[.015, .018, .65], euler=yaw)
            return
        half = np.asarray(settings["table_size_m"])/2
        thickness = settings["plate_thickness_m"]
        top = -thickness
        pitch = settings["extrusion_pitch_m"]
        # Real, open 4 mm throats with recessed channels and raised lips. The
        # underside of the mat rests on the extrusion shoulders at z=-thickness.
        count = max(1, int(np.ceil(2*half[0]/pitch)))
        for index in range(count):
            x = -half[0]+(index+.5)*(2*half[0]/count)
            actual_pitch = 2*half[0]/count
            outer = actual_pitch/2-.0007
            geom(f"extrusion_core_{index}", "box", "aluminium_material",
                 pos=[x, 0, top-.016], size=[outer, half[1], .010])
            geom(f"slot_recess_{index}", "box", "slot_material",
                 pos=[x, 0, top-.007], size=[.003, half[1], .001])
            width = (outer-.002)/2
            for side in (-1, 1):
                offset = side*(.002+width)
                geom(f"extrusion_shoulder_{index}_{side}", "box", "aluminium_material",
                     pos=[x+offset, 0, top-.003-(.00045 if self.panel else 0.)], size=[width, half[1], .003],
                     **({"euler": _numbers([0, side*.045, 0])} if self.panel else {}))
                geom(f"extrusion_lip_{index}_{side}", "box", "aluminium_material",
                     pos=[x+side*.0025, 0, top-.0007], size=[.0005, half[1], .0007])
            for end in (-1, 1):
                geom(f"table_end_bolt_{index}_{end}", "cylinder", "fixture_material",
                     pos=[x+.010, end*(half[1]-.013), top+.0006], size=[.0025, .0006])
        for side in (-1, 1):
            geom(f"table_side_frame_{side}", "box", "aluminium_material",
                 pos=[side*(half[0]+.006), 0, top-.026], size=[.006, half[1]+.01, .026])
            geom(f"table_end_frame_{side}", "box", "aluminium_material",
                 pos=[0, side*(half[1]+.006), top-.026], size=[half[0], .006, .026])
            for end in (-1, 1):
                geom(f"table_leg_{side}_{end}", "box", "aluminium_material",
                     pos=[side*(half[0]-.025), end*(half[1]-.025), -.39], size=[.02, .02, .31])
        left = max(-half[0]+.04, -self.supply_half[0]-.065)
        for index, y in enumerate((.153,) if self.panel else (-.10, .11)):
            geom(f"rubber_pad_{index}", "cylinder", "fixture_material",
                 pos=[left, y, top+.005], size=[.052 if self.panel else .030, .005])
            if self.panel:
                continue
            geom(f"rubber_pad_washer_{index}", "cylinder", "aluminium_material",
                 pos=[left, y, top+.0105], size=[.0055, .0005])
            geom(f"rubber_pad_bolt_{index}", "cylinder", "slot_material",
                 pos=[left, y, top+.0112], size=[.0024, .0007])
        if self.panel:
            # The fixed camera shows a bolted black foot and a loop of cable at
            # the lower left, and a single larger rubber pad above it.
            geom("left_mount_foot", "box", "fixture_material",
                 pos=[left-.018, -.085, top+.009], size=[.047, .057, .009])
            geom("left_mount_block", "box", "slot_material",
                 pos=[left-.031, -.085, top+.025], size=[.019, .045, .007])
            for dx in (-.035, .035):
                for dy in (-.044, .044):
                    pos = [left-.018+dx, -.085+dy, top+.019]
                    geom(f"left_screw_{dx}_{dy}", "cylinder", "aluminium_material", pos=pos, size=[.003, .001])
            t = np.linspace(0., np.pi, 15)
            cable = np.column_stack([left-.025+.023*np.cos(t), -.046+.033*np.sin(t),
                                     top+.019+.016*np.sin(t)])
            for index, (a, b) in enumerate(zip(cable[:-1], cable[1:])):
                geom(f"left_cable_{index}", "capsule", "fixture_material", size=[.0024], fromto=_numbers(np.r_[a, b]))
        right = min(half[0]-.045, self.supply_half[0]+.075)
        rail_y = min(.25, half[1]-.05)
        geom("right_rail_core", "box", "aluminium_material",
             pos=[right, .015, top+.015], size=[.021, rail_y, .015])
        geom("right_rail_slot", "box", "slot_material",
             pos=[right, .015, top+.0302], size=[.003, rail_y, .0002])
        for side in (-1, 1):
            geom(f"right_rail_lip_{side}", "box", "aluminium_material",
                 pos=[right+side*.011, .015, top+.031], size=[.008, rail_y, .001])
        for index, y in enumerate((-.19, .19)):
            geom(f"right_mount_foot_{index}", "box", "fixture_material",
                 pos=[right, y, top+.018], size=[.034, .028, .018])
            geom(f"right_mount_bolt_{index}", "cylinder", "aluminium_material",
                 pos=[right-.020, y, top+.037], size=[.004, .001])
        geom("right_upright", "box", "aluminium_material",
             pos=[right, .22, top+.15], size=[.02, .02, .15])
        geom("right_upright_front_slot", "box", "slot_material",
             pos=[right, .1996, top+.15], size=[.003, .0004, .146])
        geom("right_upright_cap", "box", "fixture_material",
             pos=[right, .22, top+.302], size=[.021, .021, .002])
        # A short, spatial cable loop stays outside the supply plate footprint.
        theta = np.linspace(-1.2, 2.3, 15)
        cable = np.column_stack([right+.018+.025*np.cos(theta), -.23+.045*np.sin(theta),
                                 top+.013+.006*np.sin(theta)**2])
        for index, (start, end) in enumerate(zip(cable[:-1], cable[1:])):
            geom(f"workshop_cable_{index}", "capsule", "fixture_material", size=[.0022],
                 fromto=_numbers(np.r_[start, end]))


def load_engine(scene):
    contract = backend_contract(scene)
    gl = contract["gl_backend"]
    existing = os.environ.get("MUJOCO_GL")
    if existing and existing != gl:
        raise BackendUnavailable("gl_selection", f"MUJOCO_GL={existing} differs from scene {gl}")
    if "mujoco" in sys.modules and existing != gl:
        raise BackendUnavailable("gl_selection", "select MUJOCO_GL before importing mujoco")
    os.environ["MUJOCO_GL"] = gl
    try:
        import mujoco
    except (ImportError, OSError) as exc:
        raise BackendUnavailable("import", str(exc)) from exc
    if mujoco.__version__ != ENGINE_VERSION:
        raise BackendUnavailable("version", f"expected {ENGINE_VERSION}, found {mujoco.__version__}")
    return mujoco


class MuJoCoRenderer(SceneBuilder):
    def __init__(self, camera, config, reference_dir=None):
        self.engine = load_engine(config)
        super().__init__(camera, config, reference_dir)

    def render(self, seed, appearance_seed=None):
        prepared = self.prepare(seed, appearance_seed)
        return self.render_prepared(prepared)

    def render_prepared(self, prepared):
        mj = self.engine
        if self.realsim and "settling" not in prepared["metadata"]:
            prepared = copy.deepcopy(prepared)
            self.settle(prepared)
        if self.config.get("label_dataset"):
            prepared = copy.deepcopy(prepared)
            from .label_stickers import prepare_labels
            prepare_labels(self, prepared, prepared["metadata"]["rgb_augmentation_seed"])
        model, data = self._compile(prepared)
        meta = copy.deepcopy(prepared["metadata"])
        meta["compiled_mesh_bounds_checks"] = self._check_mesh_poses(model, data, meta)
        camera_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, "rgb_rect")
        mount = np.asarray(meta["T_work_from_camera"])
        if (not np.allclose(data.cam_xpos[camera_id], mount[:3, 3], atol=1e-8)
                or not np.allclose(data.cam_xmat[camera_id].reshape(3, 3), mount[:3, :3]@OPTICAL_FROM_GL,
                                   atol=1e-8)):
            raise ValueError("Compiled MuJoCo camera differs from the optical extrinsic")
        geom_ids = {mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, f"instance_{o['instance_id']}"):
                    o["instance_id"] for o in meta["objects"]}
        if any(g < 0 for g in geom_ids):
            raise ValueError("Compiled instance geometry is missing")
        if self.config.get("label_dataset"):
            for obj in meta["objects"]:
                if obj.get("label_sticker"):
                    label_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, obj["label_sticker"]["geom_name"])
                    if label_id < 0:
                        raise ValueError("Compiled sticker geometry is missing")
                    geom_ids[label_id] = obj["instance_id"]
        renderer = None
        try:
            rgb_scale = meta.get("lighting", {}).get("rgb_supersample_axis", 1)
            renderer = mj.Renderer(model, height=self.h*rgb_scale, width=self.w*rgb_scale)
            renderer.update_scene(data, camera="rgb_rect")
            self._check_frustum(renderer.scene.camera[0])
            if self.panel:
                rig = meta["lighting"]["panel"]
                rgb = integrate_panel(renderer.scene, panel_light_ids(mj, model),
                                      quadrature_offsets(rig), renderer.render)
                # A fixed 2x2 grid avoids driver-dependent MSAA resolve values
                # when accumulating several shadow passes on the NVIDIA GPU.
                rgb = cv2.resize(rgb, (self.w, self.h), interpolation=cv2.INTER_AREA)
            else:
                rgb = renderer.render().copy()
            # MSAA resolves RGB samples by blending. Blending encoded geom IDs
            # can create another object's ID at an edge on NVIDIA OpenGL, and
            # multisampled depth need not describe that pixel's centre ray.
            # Keep RGB antialiasing, but use one shared single-sample grid for
            # ideal depth and categorical instance labels.
            if rgb_scale != 1 or model.vis.quality.offsamples:
                renderer.close()
                renderer = None
                renderer = self._annotation_renderer(model)
                renderer.update_scene(data, camera="rgb_rect")
                self._check_frustum(renderer.scene.camera[0])
            renderer.enable_depth_rendering()
            # Official 4.0.1 Renderer already returns metres along the camera
            # axis and flips EGL/OSMesa images. Do not linearize or flip again.
            depth = renderer.render().copy().astype(np.float32)
            renderer.disable_depth_rendering()
            renderer.enable_segmentation_rendering()
            segmentation = renderer.render().copy()
        except Exception as exc:
            raise BackendUnavailable("render_context_or_render", str(exc)) from exc
        finally:
            if renderer is not None:
                renderer.close()
        mask = instance_mask(segmentation, geom_ids, int(mj.mjtObj.mjOBJ_GEOM))
        depth[(segmentation[..., 0] < 0) | ~np.isfinite(depth) | (depth <= 0)] = 0
        view = np.asarray(meta["T_camera_from_work"])
        if self.config.get("label_dataset"):
            from .label_stickers import annotate_native_stickers
            annotate_native_stickers(self, segmentation, model, meta)
        for obj in meta["objects"]:
            instance, name, key = obj["instance_id"], obj["asset_id"], obj["label_design_id"]
            if key is not None:
                tex = np.ascontiguousarray(np.rot90(self.stickers[key], obj["label_quarter_turns"]))
                if self.realsim:
                    obj["label_visible_pixels"] = self._visible_face_sticker(rgb, depth, mask, obj, view, tex,
                        .61+.39*meta["light_direction_work"][2])
                else:
                    self._sticker(rgb, mask, instance, name, np.asarray(obj["T_work_from_object"]), view,
                                  tex, .61+.39*meta["light_direction_work"][2])
            rows, columns = np.nonzero(mask == instance)
            if not len(rows):
                raise ValueError(f"MuJoCo has no visible pixels for {name}")
            obj.update(bbox_xyxy=[int(columns.min()), int(rows.min()), int(columns.max()+1), int(rows.max()+1)],
                       visible_centroid_px=[float(columns.mean()), float(rows.mean())], visible_pixels=len(rows))
        if self.workshop:
            rgb = np.clip(rgb.astype(np.float32)*meta["exposure_gain"], 0, 255).astype(np.uint8)
            meta["exposure_processing"] = "uniform_post_sensor_gain_native_materials_and_lights_retained_in_XML"
            if self.panel:
                meta["sticker_lighting"] = "projected_paper_modulated_by_native_face_RGB_over_body_albedo"
        else:
            gain = cv2.resize(prepared["exposure_texture"], (self.w, self.h), interpolation=cv2.INTER_CUBIC)
            rgb = np.clip(rgb * (gain*meta["exposure_gain"])[..., None], 0, 255).astype(np.uint8)
        if self.realsim:
            meta["annotation_rasterization"] = dict(
                antialias_samples=0, sampling="pixel_center",
                shared_grid="ideal_RGB_optical_depth_and_instance_mask")
            rgb, augmentation = self._augment_rgb(rgb, segmentation, model, meta)
            meta["rgb_augmentation"] = augmentation
            meta["instance_counts"] = self._counts(meta)
            for obj in meta["objects"]:
                obj["unoccluded_pixels"] = self.unoccluded_pixels(obj, meta)
                obj["visible_fraction"] = obj["visible_pixels"] / obj["unoccluded_pixels"]
        meta["renderer_engine_version"] = mj.__version__
        return rgb, depth, mask, meta

    @staticmethod
    def _counts(meta):
        from collections import Counter
        return {field: dict(Counter(str(o.get(field)) for o in meta["objects"]))
                for field in ("class_name", "asset_id", "stable_pose_role", "body_color", "label_design_id")}

    def settle(self, prepared):
        """Advance a separate collision model, then freeze only verified final poses."""
        mj = self.engine
        settings = self.config["settling"]
        model = self.compile_model(mj, prepared, dynamic=True)
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        required_steps = max(1, int(settings["quiet_window_s"] / model.opt.timestep))
        maximum_steps = int(settings["max_seconds"] / model.opt.timestep)
        quiet = 0
        for step in range(maximum_steps):
            mj.mj_step(model, data)
            velocity = data.qvel.reshape(-1, 6)
            linear = float(np.max(np.linalg.norm(velocity[:, :3], axis=1))) if len(velocity) else 0.
            angular = float(np.max(np.linalg.norm(velocity[:, 3:], axis=1))) if len(velocity) else 0.
            quiet = quiet + 1 if linear <= settings["linear_speed_max_m_s"] and angular <= settings["angular_speed_max_rad_s"] else 0
            if quiet >= required_steps:
                break
        if quiet < required_steps:
            raise ValueError("Stable-pose scene did not settle inside the finite settling budget")
        mj.mj_forward(model, data)
        meta = prepared["metadata"]
        view = np.asarray(meta["T_camera_from_work"])
        footprints, contact_counts = [], []
        support = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "worktable")
        maximum_penetration = max([max(0., -float(c.dist)) for c in data.contact], default=0.)
        if maximum_penetration > settings["penetration_max_m"]:
            raise ValueError("Settled collision penetration exceeds configured tolerance")
        from scipy.spatial.transform import Rotation
        for obj in meta["objects"]:
            body = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, f"object_{obj['instance_id']}")
            geom = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, f"instance_{obj['instance_id']}")
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = data.xmat[body].reshape(3, 3), data.xpos[body]
            vertices = self.meshes[obj["asset_id"]].vertices.reshape(-1, 3)
            work = vertices @ pose[:3, :3].T + pose[:3, 3]
            center = pose[:3, :3] @ np.asarray(obj["center_source_m"]) + pose[:3, 3]
            footprint = cv2.convexHull(work[:, :2].astype(np.float32)).reshape(-1, 2)
            if ("inspection_platform" in meta and np.linalg.norm(footprint, axis=1).max()
                    > meta["inspection_platform"]["radius_m"] - self.edge):
                raise ValueError("Object footprint extends beyond the inspection platform")
            gap = min((footprint_gap(footprint, other) for other in footprints), default=None)
            if (np.any(abs(footprint) > self.supply_half-self.edge+settings["penetration_max_m"])
                    or np.any(abs(center[:2]) > self.center_half+settings["penetration_max_m"])
                    or (gap is not None and gap < self.gap-settings["penetration_max_m"])):
                raise ValueError("Settled source footprint violates supply boundary/center ROI/object gap")
            contacts = [c for c in data.contact if {int(c.geom1), int(c.geom2)} == {support, geom}]
            if not contacts or abs(float(work[:, 2].min())) > settings["contact_height_max_m"]:
                raise ValueError("Settled object lacks verified contact with the supply plate")
            pc = _camera_points(work, view)
            uv = _project(pc, self.k)
            if pc[:, 2].min() <= .001 or np.any(uv.min(0) < 1) or np.any(uv.max(0) >= [self.w-1, self.h-1]):
                raise ValueError("Settled source mesh exceeds the camera FOV")
            camera_center = _camera_points(center, view)
            obj.update(T_work_from_object=pose.tolist(), orientation_xyzw=Rotation.from_matrix(pose[:3, :3]).as_quat().tolist(),
                       footprint_work_m=footprint.tolist(), center_world_m=center.tolist(),
                       center_camera_m=camera_center.tolist(), center_uv=_project(camera_center, self.k).tolist(),
                       support_contact_count=len(contacts), minimum_vertex_height_m=float(work[:, 2].min()),
                       settled_height_m=float(np.ptp(work[:, 2])), settled=True)
            footprints.append(footprint)
            contact_counts.append(len(contacts))
        meta["settling"] = dict(passed=True, method="MuJoCo_freejoint_gravity_contact_then_frozen_render",
            simulation_seconds=float(data.time), simulation_steps=step+1, quiet_steps=quiet,
            maximum_linear_speed_m_s=linear, maximum_angular_speed_rad_s=angular,
            maximum_penetration_m=maximum_penetration, support_contact_counts=contact_counts,
            thresholds=copy.deepcopy(settings), physical_robot_validation=False)

    def _visible_face_sticker(self, rgb, depth, mask, obj, view, texture, light):
        """Only source +Z carries a label. Hide it when back-facing or behind depth."""
        pose = np.asarray(obj["T_work_from_object"])
        center = pose[:3, :3] @ [0, 0, self.tops[obj["asset_id"]]] + pose[:3, 3]
        camera = np.asarray(view)
        normal_camera = camera[:3, :3] @ pose[:3, 2]
        center_camera = _camera_points(center, camera)
        if np.dot(normal_camera, -center_camera) <= 1e-8:
            return 0
        v, u = np.nonzero(mask == obj["instance_id"])
        rays = np.column_stack([(u-self.k[2])/self.k[0], (v-self.k[3])/self.k[1], np.ones(len(v))])
        camera_points = rays * depth[v, u, None]
        work = (camera_points-camera[:3, 3]) @ camera[:3, :3]
        local = (work-pose[:3, 3]) @ pose[:3, :3]
        face = (abs(local[:, 2]-self.tops[obj["asset_id"]]) < .0005)
        face_mask = np.zeros_like(mask)
        face_mask[v[face], u[face]] = obj["instance_id"]
        if not face.any():
            return 0
        before = rgb.copy()
        self._sticker(rgb, face_mask, obj["instance_id"], obj["asset_id"], pose, view, texture,
                      1. if self.panel else light)
        covered = np.any(rgb != before, axis=2)
        if self.panel:
            # Preserve the projected paper footprint used by handling export.
            # Read local shaded RGB before applying the ink so a shadow or a
            # grazing angle on the source face also affects the paper.
            local_light = before[covered].astype(np.float32)/np.maximum(obj["material_rgb"], 1)
            rgb[covered] = np.clip(rgb[covered]*local_light, 0, 255).astype(np.uint8)
        return int(np.count_nonzero(covered))

    def _augment_rgb(self, rgb, segmentation, model, meta):
        settings = self.config["rgb_noise"]
        rng = np.random.default_rng(meta["rgb_augmentation_seed"])
        image = rgb.astype(np.float32)
        plate_id = self.engine.mj_name2id(model, self.engine.mjtObj.mjOBJ_GEOM, "worktable")
        plate = segmentation[..., 0] == plate_id
        if not self.workshop:
            # Legacy screen-space effects remain byte-compatible. Workshop
            # surfaces instead carry native, geometry-anchored MJCF textures.
            texture = cv2.resize(rng.normal(1., settings["plate_texture_sigma"], (20, 30)).astype(np.float32),
                                 (self.w, self.h), interpolation=cv2.INTER_CUBIC)
            image[plate] *= texture[plate, None]
            scratches = np.zeros((self.h, self.w), np.float32)
            for _ in range(settings["plate_scratch_count"]):
                start = rng.integers([0, 0], [self.w, self.h])
                end = start + rng.integers(-45, 46, 2)
                cv2.line(scratches, tuple(start.tolist()), tuple(end.tolist()), float(rng.uniform(-10, 10)), 1)
            image[plate] += scratches[plate, None]
        contrast = float(rng.uniform(*settings["contrast_range"]))
        image = (image-127.5)*contrast+127.5
        gamma = 1.
        if self.workshop:
            gamma_range = np.asarray(settings.get("gamma_range", [1., 1.]), float)
            if (gamma_range.shape != (2,) or not np.isfinite(gamma_range).all()
                    or gamma_range[0] <= 0 or gamma_range[1] < gamma_range[0]):
                raise ValueError("Invalid rgb_noise.gamma_range")
            gamma = float(rng.uniform(*gamma_range))
            if gamma != 1.:
                image = 255*np.power(np.clip(image/255, 0, 1), 1/gamma)
        sigma = float(rng.uniform(0, settings["sensor_sigma_max_rgb"]))
        image += rng.normal(0, sigma, image.shape).astype(np.float32)
        blur_min = float(settings.get("blur_sigma_min_px", 0))
        if not np.isfinite(blur_min) or not 0 <= blur_min <= settings["blur_sigma_max_px"]:
            raise ValueError("Invalid lower optical blur sigma")
        blur = float(rng.uniform(blur_min, settings["blur_sigma_max_px"]))
        if blur > .05:
            image = cv2.GaussianBlur(image, (0, 0), blur)
        metadata = dict(
            calibrated=False, seed=meta["rgb_augmentation_seed"], contrast=contrast,
            sensor_sigma_rgb=sigma, blur_sigma_px=blur, plate_scratch_count=0 if self.workshop else settings["plate_scratch_count"],
            geometry_unchanged=True)
        if self.workshop:
            metadata.update(post_processing="contrast_then_camera_response_then_sensor_noise_and_blur",
                            camera_response_gamma=gamma,
                            camera_response_formula="255*(rendered_RGB_over_255)**(1/gamma)_uncalibrated",
                            surface_appearance="native_MJCF_geometry_anchored_textures",
                            plate_texture_sigma_applied_in_screen_space=False)
        return np.clip(image, 0, 255).astype(np.uint8), metadata

    def _compile(self, prepared):
        try:
            model = self.compile_model(self.engine, prepared)
            data = self.engine.MjData(model)
            self.engine.mj_forward(model, data)  # Static transforms only; never mj_step.
            return model, data
        except Exception as exc:
            raise BackendUnavailable("mjcf_compile_or_forward", str(exc)) from exc

    def _check_mesh_poses(self, model, data, meta):
        """MuJoCo composes mesh PCA offsets into geom poses; do not apply them twice."""
        references = [] if self.realsim else [("worktable", self.table.vertices.reshape(-1, 3))]
        for obj in meta["objects"]:
            pose = np.asarray(obj["T_work_from_object"])
            source = self.meshes[obj["asset_id"]].vertices.reshape(-1, 3)
            references.append((f"instance_{obj['instance_id']}", source@pose[:3, :3].T+pose[:3, 3]))
        reports = []
        for name, expected in references:
            geom = self.engine.mj_name2id(model, self.engine.mjtObj.mjOBJ_GEOM, name)
            if geom < 0:
                raise ValueError(f"Compiled source mesh geometry is missing: {name}")
            mesh = model.geom_dataid[geom]
            if mesh < 0:
                raise ValueError(f"Compiled geometry is not a source mesh: {name}")
            first, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            vertices = model.mesh_vert[first:first+count]
            rotation = data.geom_xmat[geom].reshape(3, 3)
            world = vertices@rotation.T+data.geom_xpos[geom]
            expected_bounds = np.array([expected.min(axis=0), expected.max(axis=0)])
            actual_bounds = np.array([world.min(axis=0), world.max(axis=0)])
            error = float(np.max(abs(actual_bounds-expected_bounds)))
            if error > 2e-6:
                raise ValueError(f"Compiled mesh frame or units differ from source STL: {name} ({error} m)")
            reports.append(dict(geometry=name, maximum_world_aabb_error_m=error))
        return reports

    def _annotation_renderer(self, model):
        """Create a categorical/depth framebuffer without changing RGB quality."""
        rgb_samples = int(model.vis.quality.offsamples)
        framebuffer = model.vis.global_
        rgb_size = framebuffer.offwidth, framebuffer.offheight
        try:
            model.vis.quality.offsamples = 0
            framebuffer.offwidth, framebuffer.offheight = self.w, self.h
            return self.engine.Renderer(model, height=self.h, width=self.w)
        finally:
            model.vis.quality.offsamples = rgb_samples
            framebuffer.offwidth, framebuffer.offheight = rgb_size

    def unoccluded_pixels(self, obj, meta):
        """Same-engine isolated silhouette, with identical camera and model topology.

        Hide other object geoms through visualization groups. Keeping all meshes
        and geom IDs in the model also keeps compiler/PCA and raster edge rules
        identical to the full image. Cache only the current physical scene.
        """
        signature = yaml.safe_dump([meta["T_work_from_camera"], [
            [o["instance_id"], o["asset_id"], o["T_work_from_object"]] for o in meta["objects"]]])
        if self.config.get("label_dataset"):
            signature += yaml.safe_dump([o.get("label_sticker") for o in meta["objects"]])
        if getattr(self, "_qa_scene_signature", None) != signature:
            prepared = dict(metadata=copy.deepcopy(meta), object_colors={
                o["instance_id"]: np.asarray(o["material_rgb"]) for o in meta["objects"]})
            model, data = self._compile(prepared)
            self._check_mesh_poses(model, data, meta)
            self._qa_scene_signature, self._qa_scene = signature, (model, data)
        model, data = self._qa_scene
        target = self.engine.mj_name2id(model, self.engine.mjtObj.mjOBJ_GEOM, f"instance_{obj['instance_id']}")
        target_geoms = {target: obj["instance_id"]}
        for other in meta["objects"]:
            geom = self.engine.mj_name2id(model, self.engine.mjtObj.mjOBJ_GEOM, f"instance_{other['instance_id']}")
            model.geom_group[geom] = 0 if geom == target else 1
            if self.config.get("label_dataset") and other.get("label_sticker"):
                sticker = self.engine.mj_name2id(model, self.engine.mjtObj.mjOBJ_GEOM, other["label_sticker"]["geom_name"])
                model.geom_group[sticker] = 0 if geom == target else 1
                if geom == target:
                    target_geoms[sticker] = obj["instance_id"]
        option = self.engine.MjvOption()
        option.geomgroup[1] = 0
        renderer = None
        try:
            renderer = self._annotation_renderer(model)
            renderer.update_scene(data, camera="rgb_rect", scene_option=option)
            self._check_frustum(renderer.scene.camera[0])
            renderer.enable_segmentation_rendering()
            segmentation = renderer.render().copy()
        except Exception as exc:
            raise BackendUnavailable("isolated_silhouette_render", str(exc)) from exc
        finally:
            if renderer is not None:
                renderer.close()
        mask = instance_mask(segmentation, target_geoms, int(self.engine.mjtObj.mjOBJ_GEOM))
        count = int(np.count_nonzero(mask))
        if count < obj["visible_pixels"]:
            raise ValueError("MuJoCo visible mask exceeds the same-engine isolated silhouette")
        return count

    def _check_frustum(self, camera):
        n, left, right = camera.frustum_near, camera.frustum_center-camera.frustum_width, camera.frustum_center+camera.frustum_width
        top, bottom = camera.frustum_top, camera.frustum_bottom
        recovered = [self.w*n/(right-left), self.h*n/(top-bottom),
                     -self.w*left/(right-left)-.5, self.h*top/(top-bottom)-.5]
        if not np.allclose(recovered, self.k, atol=2e-4, rtol=0):
            raise ValueError(f"MuJoCo render frustum differs from K_rect: {recovered}, {self.k.tolist()}")


def geometry_check(sample, camera, scene=None, renderer=None):
    """Check real rendered pixel rays against source-body extents and top planes."""
    from .dataset import validate
    validate(sample, camera)
    _, depth, mask, meta = sample
    if meta.get("scene_policy") == REALSIM_POLICY:
        from .qa import check_geometry
        check_geometry(depth, mask, meta, camera, scene, renderer)
        return [dict(asset_id=o["asset_id"], stable_pose_id=o["stable_pose_id"],
                     source_mesh_depth_and_pose_checked=True, support_contact_count=o["support_contact_count"])
                for o in meta["objects"]]
    tf = np.asarray(meta["T_work_from_camera"])
    reports = []
    for obj in meta["objects"]:
        inner = cv2.erode((mask == obj["instance_id"]).astype(np.uint8), np.ones((3, 3), np.uint8))
        v, u = np.nonzero(inner)
        if len(v) < 20:
            raise ValueError("Too few visible interior pixels for projection validation")
        rays = np.column_stack([(u-camera["cx"])/camera["fx"],
                                (v-camera["cy"])/camera["fy"], np.ones(len(v))])
        world = (rays*depth[v, u, None]) @ tf[:3, :3].T + tf[:3, 3]
        pose = np.asarray(obj["T_work_from_object"])
        local = (world-pose[:3, 3]) @ pose[:3, :3]
        dims = np.asarray(obj["dimensions_m"])
        inside = ((abs(local[:, :2]) <= dims[:2]/2+.0003).all(axis=1)
                  & (local[:, 2] >= -.0003) & (local[:, 2] <= dims[2]+.0003))
        top = abs(local[:, 2]-dims[2]) < .0003
        if inside.mean() < .99 or top.sum() < 20:
            raise ValueError(f"MuJoCo calibrated rays disagree with {obj['asset_id']} source geometry")
        reports.append(dict(asset_id=obj["asset_id"], checked_interior_pixels=len(v),
                            fraction_inside_source_body_aabb=float(inside.mean()), top_plane_pixels=int(top.sum()),
                            top_height_error_p95_m=float(np.percentile(abs(local[top, 2]-dims[2]), 95))))
    return reports


def main():
    from .camera import load_camera
    from .dataset import atomic_yaml, read_metadata, yaml_bytes
    p = argparse.ArgumentParser(description="Check MuJoCo import/GL, export static MJCF and optionally render real RGB-D.")
    p.add_argument("--camera", type=Path, required=True)
    p.add_argument("--scene", type=Path, default=resource_path("config/scene_mujoco.yaml"))
    p.add_argument("--reference", type=Path, default=resource_path("assets/reference"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--allow-example", action="store_true")
    p.add_argument("--xml-only", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--appearance-seed", type=int, default=1)
    args = p.parse_args()
    camera = load_camera(args.camera, allow_example=args.allow_example)
    scene = read_metadata(args.scene)
    if scene.get("body_color_policy") is None:
        scene["body_color_policy"] = BODY_COLOR_POLICY
    if scene.get("backend") != "mujoco":
        raise ValueError("Select scene backend=mujoco explicitly")
    builder = SceneBuilder(camera, scene, args.reference)
    prepared = builder.prepare(args.seed, args.appearance_seed)
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, contents in builder.texture_assets(prepared).items():
        (args.out / filename).write_bytes(contents)
    (args.out / "scene.xml").write_text(builder.xml(prepared))
    report = dict(backend=builder.contract, camera_source=camera["source"], xml_written=True,
                  runtime_rendered=False, seed=args.seed, appearance_seed=args.appearance_seed,
                  xml_poses="prepared_initial_unsettled_object_poses" if builder.realsim else "prepared_static_object_poses",
                  physical_validation=False)
    if builder.workshop:
        report["native_texture_files"] = sorted(builder.texture_assets(prepared))
    exit_code = 0
    if not args.xml_only:
        try:
            renderer = MuJoCoRenderer(camera, scene, args.reference)
            sample = renderer.render_prepared(prepared)
            report.update(runtime_rendered=True, engine_version=renderer.engine.__version__, geometry_checks_passed=False)
            report["geometry_checks"] = geometry_check(sample, camera, scene, renderer)
            rgb, depth, mask, meta = sample
            report["same_engine_silhouette_checks"] = [dict(instance_id=o["instance_id"],
                visible_pixels=o["visible_pixels"], unoccluded_pixels=renderer.unoccluded_pixels(o, meta))
                for o in meta["objects"]]
            cv2.imwrite(str(args.out / "rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(args.out / "mask.png"), mask)
            np.save(args.out / "depth_m.npy", depth, allow_pickle=False)
            atomic_yaml(args.out / "sample.yaml", meta)
            final_prepared = dict(metadata=meta, object_colors={
                obj["instance_id"]: np.asarray(obj["material_rgb"]) for obj in meta["objects"]})
            (args.out / "scene.xml").write_text(renderer.xml(final_prepared))
            report["xml_poses"] = "rendered_final_static_object_poses"
            report["geometry_checks_passed"] = True
        except BackendUnavailable as exc:
            report.update(failed_stage=exc.stage, error=str(exc))
            exit_code = 1
        except Exception as exc:
            report.update(failed_stage="geometry_or_output_validation", error=f"{type(exc).__name__}: {exc}")
            exit_code = 1
    atomic_yaml(args.out / "check.yaml", report)
    print(yaml_bytes(report).decode(), end="")
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
