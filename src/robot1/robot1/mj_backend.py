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

from .render import BODY_COLOR_POLICY, Renderer, TABLE_ORIGIN_MM, _camera_points, _project
from .taxonomy import CLASS_SCHEMA, shape_class_id, shape_for_asset
from .paths import resource_path

ENGINE_VERSION = "4.0.1"
BACKEND_VERSION = 2
OPTICAL_FROM_GL = np.diag([1., -1., -1.])


class BackendUnavailable(RuntimeError):
    def __init__(self, stage, detail):
        self.stage = stage
        super().__init__(f"MuJoCo {stage}: {detail}")


def backend_contract(scene):
    if scene.get("mujoco_version", ENGINE_VERSION) != ENGINE_VERSION:
        raise ValueError(f"This backend requires MuJoCo {ENGINE_VERSION}")
    gl = scene.get("mujoco_gl", "egl")
    if gl not in ("egl", "osmesa", "glfw"):
        raise ValueError("mujoco_gl must be egl, osmesa or glfw")
    return dict(name="mujoco", implementation_version=BACKEND_VERSION,
                engine_version_required=ENGINE_VERSION, gl_backend=gl,
                depth="Renderer_metric_optical_axial_Z", image_origin="top_left_pixel_center",
                stickers="existing_mask_clipped_top_plane_RGB_composite")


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

    def prepare(self, seed, appearance_seed=None):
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

    def xml(self, prepared):
        meta = prepared["metadata"]
        root = ET.Element("mujoco", model="robot1_static_rgbd")
        ET.SubElement(root, "compiler", angle="radian", fusestatic="false")
        ET.SubElement(root, "option", gravity="0 0 0")
        # Explicit extent keeps clipping planes in metres, independent of meshes.
        ET.SubElement(root, "statistic", extent="1", center="0 0 0")
        visual = ET.SubElement(root, "visual")
        ET.SubElement(visual, "global", offwidth=str(self.w), offheight=str(self.h))
        ET.SubElement(visual, "quality", offsamples="0")
        ET.SubElement(visual, "map", znear="0.01", zfar="5")
        ET.SubElement(visual, "headlight", active="0")
        default = ET.SubElement(root, "default")
        ET.SubElement(default, "geom", contype="0", conaffinity="0", group="0")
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
        ET.SubElement(world, "light", name="sample_light", type="directional", pos=_numbers(2*light),
                      dir=_numbers(-light), ambient="0.2 0.2 0.2", diffuse="0.8 0.8 0.8",
                      specular="0.1 0.1 0.1", castshadow="true")
        ET.SubElement(world, "camera", **camera_attributes(self.cam, meta["T_work_from_camera"]))
        rgba = lambda color: _numbers(np.r_[np.asarray(color)/255., 1.])
        ET.SubElement(world, "geom", name="floor", type="plane", size="3 3 0.1",
                      pos=_numbers([0, 0, -TABLE_ORIGIN_MM[2]*.001+.004514]),
                      # The lowest receiver has nothing below it to shadow.
                      # Exclude its own shadow-map pass to prevent plane acne;
                      # it still receives shadows from the table and objects.
                      castshadow="false", rgba=rgba(meta["floor_material_rgb"]))
        # Original assembled STL, including its frame, translated into the same
        # work-surface frame as the CPU backend. No source mesh is rewritten.
        ET.SubElement(world, "geom", name="worktable", type="mesh", mesh="worktable_source",
                      pos=_numbers(-TABLE_ORIGIN_MM*.001), rgba=rgba(meta["table_material_rgb"]))
        for obj in meta["objects"]:
            instance, name, yaw = obj["instance_id"], obj["asset_id"], obj["yaw_rad"]
            pose = np.asarray(obj["T_work_from_object"])
            body = ET.SubElement(world, "body", name=f"object_{instance}", pos=_numbers(pose[:3, 3]),
                quat=_numbers([np.cos(yaw/2), 0, 0, np.sin(yaw/2)]))
            ET.SubElement(body, "geom", name=f"instance_{instance}", type="mesh", mesh="mesh_"+name,
                          rgba=rgba(prepared["object_colors"][instance]))
        return ET.tostring(root, encoding="unicode")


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
        renderer = None
        try:
            renderer = mj.Renderer(model, height=self.h, width=self.w)
            renderer.update_scene(data, camera="rgb_rect")
            self._check_frustum(renderer.scene.camera[0])
            rgb = renderer.render().copy()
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
        for obj in meta["objects"]:
            instance, name, key = obj["instance_id"], obj["asset_id"], obj["label_design_id"]
            if key is not None:
                tex = np.ascontiguousarray(np.rot90(self.stickers[key], obj["label_quarter_turns"]))
                self._sticker(rgb, mask, instance, name, np.asarray(obj["T_work_from_object"]), view,
                              tex, .61+.39*meta["light_direction_work"][2])
            rows, columns = np.nonzero(mask == instance)
            if not len(rows):
                raise ValueError(f"MuJoCo has no visible pixels for {name}")
            obj.update(bbox_xyxy=[int(columns.min()), int(rows.min()), int(columns.max()+1), int(rows.max()+1)],
                       visible_centroid_px=[float(columns.mean()), float(rows.mean())], visible_pixels=len(rows))
        gain = cv2.resize(prepared["exposure_texture"], (self.w, self.h), interpolation=cv2.INTER_CUBIC)
        rgb = np.clip(rgb * (gain*meta["exposure_gain"])[..., None], 0, 255).astype(np.uint8)
        meta["renderer_engine_version"] = mj.__version__
        return rgb, depth, mask, meta

    def _compile(self, prepared):
        try:
            model = self.engine.MjModel.from_xml_string(self.xml(prepared))
            data = self.engine.MjData(model)
            self.engine.mj_forward(model, data)  # Static transforms only; never mj_step.
            return model, data
        except Exception as exc:
            raise BackendUnavailable("mjcf_compile_or_forward", str(exc)) from exc

    def _check_mesh_poses(self, model, data, meta):
        """MuJoCo composes mesh PCA offsets into geom poses; do not apply them twice."""
        references = [("worktable", self.table.vertices.reshape(-1, 3))]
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

    def unoccluded_pixels(self, obj, meta):
        """Same-engine isolated silhouette, with identical camera and model topology.

        Hide other object geoms through visualization groups. Keeping all meshes
        and geom IDs in the model also keeps compiler/PCA and raster edge rules
        identical to the full image. Cache only the current physical scene.
        """
        signature = yaml.safe_dump([meta["T_work_from_camera"], [
            [o["instance_id"], o["asset_id"], o["T_work_from_object"]] for o in meta["objects"]]])
        if getattr(self, "_qa_scene_signature", None) != signature:
            prepared = dict(metadata=copy.deepcopy(meta), object_colors={
                o["instance_id"]: np.asarray(o["material_rgb"]) for o in meta["objects"]})
            model, data = self._compile(prepared)
            self._check_mesh_poses(model, data, meta)
            self._qa_scene_signature, self._qa_scene = signature, (model, data)
        model, data = self._qa_scene
        target = self.engine.mj_name2id(model, self.engine.mjtObj.mjOBJ_GEOM, f"instance_{obj['instance_id']}")
        for other in meta["objects"]:
            geom = self.engine.mj_name2id(model, self.engine.mjtObj.mjOBJ_GEOM, f"instance_{other['instance_id']}")
            model.geom_group[geom] = 0 if geom == target else 1
        option = self.engine.MjvOption()
        option.geomgroup[1] = 0
        renderer = None
        try:
            renderer = self.engine.Renderer(model, height=self.h, width=self.w)
            renderer.update_scene(data, camera="rgb_rect", scene_option=option)
            self._check_frustum(renderer.scene.camera[0])
            renderer.enable_segmentation_rendering()
            segmentation = renderer.render().copy()
        except Exception as exc:
            raise BackendUnavailable("isolated_silhouette_render", str(exc)) from exc
        finally:
            if renderer is not None:
                renderer.close()
        mask = instance_mask(segmentation, {target: obj["instance_id"]}, int(self.engine.mjtObj.mjOBJ_GEOM))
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


def geometry_check(sample, camera):
    """Check real rendered pixel rays against source-body extents and top planes."""
    from .dataset import validate
    validate(sample, camera)
    _, depth, mask, meta = sample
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
    (args.out / "scene.xml").write_text(builder.xml(prepared))
    report = dict(backend=builder.contract, camera_source=camera["source"], xml_written=True,
                  runtime_rendered=False, seed=args.seed, appearance_seed=args.appearance_seed,
                  physical_validation=False)
    exit_code = 0
    if not args.xml_only:
        try:
            renderer = MuJoCoRenderer(camera, scene, args.reference)
            sample = renderer.render_prepared(prepared)
            report.update(runtime_rendered=True, engine_version=renderer.engine.__version__, geometry_checks_passed=False)
            report["geometry_checks"] = geometry_check(sample, camera)
            rgb, depth, mask, meta = sample
            report["same_engine_silhouette_checks"] = [dict(instance_id=o["instance_id"],
                visible_pixels=o["visible_pixels"], unoccluded_pixels=renderer.unoccluded_pixels(o, meta))
                for o in meta["objects"]]
            cv2.imwrite(str(args.out / "rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(args.out / "mask.png"), mask)
            np.save(args.out / "depth_m.npy", depth, allow_pickle=False)
            atomic_yaml(args.out / "sample.yaml", meta)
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
