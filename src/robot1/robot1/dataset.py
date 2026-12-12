"""Generate and stream immutable RGB-D shards. Sample ids start at zero."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
import ctypes
import fcntl
from hashlib import sha256
import io
import inspect
from itertools import chain
import json
import math
import multiprocessing
from multiprocessing.reduction import DupFd
import os
import resource
from pathlib import Path
import shutil
import signal
import tempfile
import time
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import yaml

from .paths import resource_path
from .taxonomy import ASSET_IDS, CLASS_SCHEMA, SHAPE_CLASSES, normalize_object

CLASSES = SHAPE_CLASSES
PACKAGE = Path(__file__).resolve().parent
FORMAT = "robot1-rgbd-v2"
LEGACY_FORMAT = "robot1-rgbd-v1"
_RENDERER = None
_WORKER_WRITER_LOCK_FD = None
# Historical size-labelled manifests remain immutable read/export inputs. Their
# renderer transitions do not authorize appending the new shape-class schema.


def _yaml_value(value):
    """Use standard YAML data types and keep non-finite metadata out of storage."""
    if isinstance(value, dict):
        return {_yaml_value(key): _yaml_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_yaml_value(item) for item in value]
    if isinstance(value, np.generic):
        return _yaml_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("metadata must contain only finite numbers")
    return value


def yaml_bytes(value):
    """Canonical UTF-8 YAML for persisted metadata and new content identities."""
    return yaml.safe_dump(_yaml_value(value), allow_unicode=True, sort_keys=True,
                          default_flow_style=False).encode("utf-8")


def metadata_path(directory, stem):
    """Prefer YAML while keeping immutable legacy JSON assets readable."""
    directory = Path(directory)
    current = directory / (stem + ".yaml")
    legacy = directory / (stem + ".json")
    return current if current.exists() or not legacy.exists() else legacy


def read_metadata(path, *, contents=None):
    path = Path(path)
    if contents is None:
        contents = path.read_bytes()
    return json.loads(contents) if path.suffix.lower() == ".json" else yaml.safe_load(contents)


def read_sample_metadata(store, stem):
    """Read new YAML or legacy JSON metadata from an immutable sample archive."""
    try:
        store.getinfo(stem + ".yaml")
    except KeyError:
        return json.loads(store.read(stem + ".json"))
    return yaml.safe_load(store.read(stem + ".yaml"))


def file_hash(path):
    digest = sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_bytes(path, contents):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f"{path.suffix}-", delete=False) as out:
        temp = Path(out.name)
        try:
            out.write(contents)
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
        sync_dir(path.parent)
    finally:
        temp.unlink(missing_ok=True)


def atomic_yaml(path, value):
    path = Path(path)
    if path.suffix.lower() != ".yaml":
        raise ValueError(f"new metadata requires a .yaml output path: {path}")
    atomic_bytes(path, yaml_bytes(value))


@contextmanager
def writer_lock(root):
    with open(root / ".writer.lock", "a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"generation already active at {root}") from exc
        yield lock.fileno()


def _detach_writer_lock(shared):
    return shared.detach()


class _SpawnWriterLock:
    """Duplicate the same locked open-file description into each new worker."""
    def __init__(self, fd):
        self.fd = fd

    def __reduce__(self):
        # ProcessPoolExecutor serializes its initializer arguments once per
        # worker. Each spawn needs its own DupFd; a shared token is one-shot.
        return _detach_writer_lock, (DupFd(self.fd),)


def seed_for(master, domain, index):
    digest = sha256(f"robot1-v1/{master}/{domain}/{index}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def sample_keys(manifest, index):
    variants = manifest["variants"]
    scene, variant = divmod(index, variants)
    master = manifest["seed"]
    bucket = seed_for(master, "split", scene) % 100
    return dict(sample_id=index, scene_id=scene, variant_id=variant,
                seed=seed_for(master, "scene", scene),
                appearance_seed=seed_for(master, "appearance", index),
                split="train" if bucket < 80 else "val" if bucket < 90 else "test")


def generation_policy(scene=None):
    """Fingerprint seed and split code in addition to the renderer scene code."""
    from .render import scene_object_policy, realsim_policy, REALSIM_POLICY
    minimum, maximum, sampling = scene_object_policy({} if scene is None else scene)
    policy = dict(version="robot1-generation-v3", class_schema=CLASS_SCHEMA,
                  scene_policy=REALSIM_POLICY if realsim_policy(scene or {}) else "upright_xy_yaw_asset_sampling_v1",
                  object_count_range=[minimum, maximum], asset_sampling=sampling,
                  source_sha256={fn.__name__: sha256(inspect.getsource(fn).encode()).hexdigest()
                                 for fn in (seed_for, sample_keys)})
    if realsim_policy(scene or {}):
        policy["source_sha256"]["illustrative_depth"] = sha256(inspect.getsource(illustrative_depth).encode()).hexdigest()
    return policy


def renderer_sources(scene):
    """Fingerprint actual source bytes, including the optional backend only if used."""
    sources = {p.name: file_hash(p) for p in sorted(PACKAGE.iterdir())
               if p.is_file() and (p.name.startswith(("render", "geometry", "raster")) or p.suffix in (".c", ".cpp"))}
    sources["paths.py"] = file_hash(PACKAGE / "paths.py")
    sources["taxonomy.py"] = file_hash(PACKAGE / "taxonomy.py")
    if scene.get("backend", "cpu") == "mujoco":
        sources["mj_backend.py"] = file_hash(PACKAGE / "mj_backend.py")
        if scene.get("label_dataset"):
            sources["label_stickers.py"] = file_hash(PACKAGE / "label_stickers.py")
        from .workshop_light import PROFILE
        if scene.get("appearance_profile") == PROFILE:
            sources["workshop_light.py"] = file_hash(PACKAGE / "workshop_light.py")
    return sources


def renderer_runtime():
    return {"numpy": np.__version__, "opencv": cv2.__version__}


def check_manifest_compatibility(stored, current):
    """New shape-class roots resume only their exact immutable contract."""
    if (stored.get("format") != FORMAT or stored.get("class_schema") != CLASS_SCHEMA
            or stored.get("classes") != list(CLASSES)
            or stored.get("asset_ids") != list(ASSET_IDS)):
        raise ValueError("legacy size-labelled datasets are read/export-only; choose a new output root for B/C/H collection")
    if stored != current:
        raise ValueError("dataset manifest, renderer, runtime or generation policy changed; choose a new output root")
    return None


def build_manifest(camera, scene, ref, seed, shard_size, variants):
    from .render import body_material_contract, support_plane_contract
    scene = {**scene, **support_plane_contract(scene)}
    material_contract = body_material_contract(scene)
    assets = {p.relative_to(ref).as_posix(): file_hash(p) for p in sorted(ref.rglob("*"))
              if p.is_file() and p.suffix.lower() == ".stl"}
    for p in sorted(resource_path("assets/stickers").glob("*.png")):
        assets["stickers/" + p.name] = file_hash(p)
    if scene.get("label_dataset"):
        texture_dir = Path(scene["label_dataset"]["texture_dir"])
        for p in sorted(texture_dir.glob("*")):
            if p.is_file():
                assets["label15/" + p.name] = file_hash(p)
    if scene.get("appearance_profile") == "workshop_panel_v3":
        from .mj_backend import MAT_DETAIL
        assets[MAT_DETAIL] = file_hash(resource_path("assets") / MAT_DETAIL)
    sources = renderer_sources(scene)
    manifest = dict(format=FORMAT, camera=camera, scene=scene, seed=seed, shard_size=shard_size,
                    variants=variants, class_schema=CLASS_SCHEMA, classes=list(CLASSES),
                    asset_ids=list(ASSET_IDS), assets_sha256=assets,
                    renderer_sha256=sources, renderer_runtime=renderer_runtime(),
                    generation_policy=generation_policy(scene))
    if material_contract is not None:
        manifest["body_material_contract"] = material_contract
    # Actual source hashes include taxonomy. Legacy roots remain read/export-only.
    if scene.get("backend", "cpu") == "mujoco":
        from .mj_backend import backend_contract
        manifest["renderer_backend"] = backend_contract(scene)
    return manifest


class _StoredManifest(dict):
    """Retain the original identity of canonical legacy JSON without rewriting it."""

    def __init__(self, value, source_bytes, legacy=False):
        super().__init__(value)
        self.file_sha256 = sha256(source_bytes).hexdigest()
        self.loaded_yaml_sha256 = sha256(yaml_bytes(value)).hexdigest()
        self.legacy_identity = self.file_sha256 if legacy else None


def manifest_id(manifest):
    identity = sha256(yaml_bytes(manifest)).hexdigest()
    if (isinstance(manifest, _StoredManifest) and manifest.legacy_identity is not None
            and identity == manifest.loaded_yaml_sha256):
        return manifest.legacy_identity
    return identity


def read_manifest(root):
    path = metadata_path(root, "manifest")
    contents = path.read_bytes()
    legacy = path.suffix.lower() == ".json"
    value = read_metadata(path, contents=contents)
    if not isinstance(value, dict) or value.get("format") not in (FORMAT, LEGACY_FORMAT):
        raise ValueError("unknown dataset format")
    if value["format"] == LEGACY_FORMAT:
        if value.get("classes") != list(ASSET_IDS):
            raise ValueError("legacy dataset has an unknown asset-class order")
    elif (value.get("class_schema") != CLASS_SCHEMA or value.get("classes") != list(CLASSES)
          or value.get("asset_ids") != list(ASSET_IDS)):
        raise ValueError("dataset must use B/C/H shape classes with separate source asset_ids")
    return _StoredManifest(value, contents, legacy=legacy)


def scan(root, manifest, deep=False):
    """Return committed [start,end) shards, excluding interrupted temporary writes."""
    root = Path(root)
    records = []
    identity = manifest_id(manifest)
    for path in sorted((root / "shards").glob("shard-*")):
        receipt = read_metadata(metadata_path(path, "receipt"))
        start, stop = receipt["start"], receipt["stop"]
        archive = path / "samples.zip"
        if (path.name != shard_name(start, stop) or not 0 <= start < stop
                or stop - start > manifest["shard_size"] or receipt["manifest_sha256"] != identity
                or archive.stat().st_size != receipt["bytes"]):
            raise ValueError(f"inconsistent shard receipt: {path}")
        if deep and file_hash(archive) != receipt["sha256"]:
            raise ValueError(f"shard sha256 mismatch: {path}")
        records.append((start, stop, archive))
    records.sort()
    for prev, curr in zip(records, records[1:]):
        if prev[1] > curr[0]:
            raise ValueError(f"overlapping committed shards: {prev[2]}, {curr[2]}")
    return records


def shard_name(start, stop):
    return f"shard-{start:09d}-{stop:09d}"


def plan_shards(records, count, size):
    if records and records[-1][1] > count:
        raise ValueError("target is below an already committed id")
    pos = 0
    for start, stop, _ in [*records, (count, count, None)]:
        while pos < start:
            next_pos = min(start, pos + size)
            yield pos, next_pos
            pos = next_pos
        pos = stop


def png_bytes(data):
    ok, buf = cv2.imencode(".png", data, [cv2.IMWRITE_PNG_COMPRESSION, 2])
    if not ok:
        raise OSError("PNG encode failed")
    return buf.tobytes()


def validate(sample, camera, scene=None):
    rgb, depth, mask, meta = sample
    shape = (camera["height"], camera["width"])
    if (rgb.shape != (*shape, 3) or depth.shape != shape or mask.shape != shape
            or rgb.dtype != np.uint8 or depth.dtype != np.float32 or mask.dtype != np.uint16):
        raise ValueError("RGB/depth/mask grid or dtype mismatch")
    if not np.isfinite(depth).all() or np.any(depth < 0):
        raise ValueError("ideal axial depth must be finite and nonnegative; zero marks invalid background")
    ids = set(int(i) for i in np.unique(mask) if i)
    objects = meta["objects"]
    from .render import scene_object_policy
    minimum, maximum, sampling = ((0, len(ASSET_IDS), None) if scene is None else scene_object_policy(scene))
    if not minimum <= len(objects) <= maximum:
        raise ValueError("object count is outside the configured scene policy")
    if sampling == "unique" and len({o["asset_id"] for o in objects}) != len(objects):
        raise ValueError("duplicate assets violate unique asset_sampling")
    if any(type(o["instance_id"]) is not int or not 1 <= o["instance_id"] <= 65535 for o in objects):
        raise ValueError("instance ids must be positive uint16 integers")
    if len(ids) != len(objects) or ids != {o["instance_id"] for o in objects}:
        raise ValueError("visible instance ids disagree with object records")
    if not np.isfinite(meta["camera_height_m"]) or meta["camera_height_m"] <= 0:
        raise ValueError("invalid camera height")
    if meta.get("class_schema") != CLASS_SCHEMA:
        raise ValueError("sample must declare the B/C/H shape class schema")
    plane_fields = ("support_plane_verified", "support_plane_z_m", "support_plane_source")
    if any(key in meta or (scene is not None and key in scene) for key in plane_fields):
        from .render import support_plane_contract
        plane = support_plane_contract({} if scene is None else scene)
        if any(meta.get(key) != value for key, value in plane.items()) or type(meta.get("support_plane_verified")) is not bool:
            raise ValueError("sample support-plane evidence disagrees with the synthetic upright scene")
    for obj in objects:
        if normalize_object(obj) != obj:
            raise ValueError("stored sample must use shape classes and explicit asset_id")
        if not 0 <= obj["class_id"] < len(CLASSES) or CLASSES[obj["class_id"]] != obj["class_name"]:
            raise ValueError("inconsistent B/C/H shape class")
        row, col = np.nonzero(mask == obj["instance_id"])
        if list(obj["bbox_xyxy"]) != [col.min(), row.min(), col.max() + 1, row.max() + 1]:
            raise ValueError("visible mask and exclusive bbox disagree")
        z = depth[row, col]
        if not np.isfinite(z).all() or z.min() <= 0:
            raise ValueError("object mask has invalid axial depth")
        x, y, z = obj["center_camera_m"]
        uv = [camera["fx"] * x / z + camera["cx"], camera["fy"] * y / z + camera["cy"]]
        if z <= 0 or not np.allclose(obj["center_uv"], uv, rtol=0, atol=0.05):
            raise ValueError("center projection disagrees with rectified intrinsics")


def render_sample(renderer, manifest, index):
    keys = sample_keys(manifest, index)
    rgb, depth, mask, meta = renderer.render(keys["seed"], appearance_seed=keys["appearance_seed"])
    sample = (rgb, depth, mask, {**meta, **keys})
    if meta.get("scene_policy") == "stable_support_realsim_v1":
        sample[3]["depth_layers"] = dict(ideal="metric_RGB_optical_axial_Z_without_noise",
                                        noisy="illustrative_uncalibrated_aligned_depth" if manifest["scene"].get("noisy_depth") else None,
                                        noise_model=manifest["scene"].get("depth_noise"))
    validate(sample, manifest["camera"], manifest["scene"])
    return sample


def make_renderer(manifest, ref):
    cv2.setNumThreads(1)
    backend = manifest["scene"].get("backend", "cpu")
    if backend == "mujoco":
        from .mj_backend import MuJoCoRenderer
        return MuJoCoRenderer(manifest["camera"], manifest["scene"], reference_dir=str(ref))
    if backend != "cpu":
        raise ValueError(f"Unknown renderer backend: {backend}")
    from .render import Renderer
    return Renderer(manifest["camera"], manifest["scene"], reference_dir=str(ref))


def init_worker(manifest, ref, parent_pid=None, writer_lock_fd=None):
    global _RENDERER, _WORKER_WRITER_LOCK_FD
    # Hold the duplicated flock descriptor until this process exits, including
    # the interval between parent death and PR_SET_PDEATHSIG delivery.
    _WORKER_WRITER_LOCK_FD = writer_lock_fd
    if parent_pid is not None:
        # A parent-only SIGKILL must stop workers and release their lock too.
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # Linux PR_SET_PDEATHSIG
            raise OSError(ctypes.get_errno(), "cannot bind worker lifetime to generator")
        if os.getppid() != parent_pid:
            raise RuntimeError("generator exited during worker startup")
    _RENDERER = make_renderer(manifest, ref)


def illustrative_depth(ideal, mask, seed, scene=None, metadata=None):
    """Uncalibrated depth augmentation. Zero marks invalid depth on the same RGB grid."""
    rng = np.random.default_rng(seed)
    boundary = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) != 0
    if scene is not None and scene.get("depth_noise") is not None:
        settings = scene["depth_noise"]
        probability = np.full(ideal.shape, settings["background_dropout_probability"], np.float32)
        for obj in (metadata or {}).get("objects", []):
            if obj.get("body_color") == "black":
                probability[mask == obj["instance_id"]] = settings["black_object_dropout_probability"]
        probability[boundary] = settings["edge_dropout_probability"]
        sigma = settings["sigma_base_m"] + settings["sigma_per_m2"] * ideal**2
        noisy = ideal + rng.normal(0, 1, ideal.shape).astype(np.float32) * sigma
        missing = rng.random(ideal.shape) < probability
        noisy[missing | (ideal <= 0) | ~np.isfinite(ideal) | (noisy <= 0)] = 0
        return noisy.astype(np.float32)
    missing = rng.random(ideal.shape) < np.where(boundary, 0.20, 0.005)
    noisy = ideal + rng.normal(0, 0.001, ideal.shape).astype(np.float32)
    noisy[missing | (ideal <= 0) | ~np.isfinite(ideal) | (noisy <= 0)] = 0
    return noisy


def write_depth(store, name, array):
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    store.writestr(name, buffer.getvalue(), compress_type=ZIP_DEFLATED, compresslevel=1)


def write_shard(root, manifest, start, stop):
    actual_sources = renderer_sources(manifest["scene"])
    compatibility = check_manifest_compatibility(manifest, {**manifest, "renderer_sha256": actual_sources,
                                                          "renderer_runtime": renderer_runtime(),
                                                          "generation_policy": generation_policy(manifest["scene"])})
    folder = root / "shards"
    temp = Path(tempfile.mkdtemp(prefix=".pending-", dir=folder))
    began = time.monotonic()
    try:
        archive = temp / "samples.zip"
        class_counts, asset_counts = Counter(), Counter()
        with ZipFile(archive, "w", allowZip64=True) as store:
            for idx in range(start, stop):
                rgb, depth, mask, meta = render_sample(_RENDERER, manifest, idx)
                stem = f"{idx:09d}"
                store.writestr(stem + ".rgb.png", png_bytes(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)))
                write_depth(store, stem + ".depth.npy", depth)
                if manifest["scene"].get("noisy_depth", False):
                    noisy = illustrative_depth(depth, mask, seed_for(manifest["seed"], "noise", idx),
                                               manifest["scene"], meta)
                    write_depth(store, stem + ".noisy_depth.npy", noisy)
                store.writestr(stem + ".mask.png", png_bytes(mask))
                store.writestr(stem + ".yaml", yaml_bytes(meta), compress_type=ZIP_DEFLATED, compresslevel=1)
                class_counts.update(o["class_name"] for o in meta["objects"])
                asset_counts.update(o["asset_id"] for o in meta["objects"])
        with archive.open("rb") as fh:
            os.fsync(fh.fileno())
        receipt = dict(start=start, stop=stop, bytes=archive.stat().st_size, sha256=file_hash(archive),
                       manifest_sha256=manifest_id(manifest), worker_seconds=time.monotonic() - began,
                       renderer_sha256=actual_sources, renderer_runtime=renderer_runtime(),
                       generation_policy=generation_policy(manifest["scene"]),
                       class_schema=CLASS_SCHEMA, instances_by_class=dict(class_counts),
                       instances_by_asset=dict(asset_counts),
                       worker_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if compatibility is not None:
            receipt["manifest_compatibility"] = compatibility
        atomic_yaml(temp / "receipt.yaml", receipt)
        os.rename(temp, folder / shard_name(start, stop))
        sync_dir(folder)
        return receipt
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def read_archived_sample(store, manifest, index, depth_suffix=".depth.npy"):
    """Return the original PNG bytes and the decoded sample on its native RGB grid."""
    stem = f"{index:09d}"
    rgb_bytes = store.read(stem + ".rgb.png")
    rgb = cv2.imdecode(np.frombuffer(rgb_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    mask = cv2.imdecode(np.frombuffer(store.read(stem + ".mask.png"), np.uint8), cv2.IMREAD_UNCHANGED)
    depth = np.load(io.BytesIO(store.read(stem + depth_suffix)), allow_pickle=False)
    meta = read_sample_metadata(store, stem)
    if manifest["format"] == LEGACY_FORMAT:
        meta = {**meta, "class_schema": CLASS_SCHEMA,
                "objects": [normalize_object(obj) for obj in meta["objects"]]}
    elif meta.get("class_schema") != CLASS_SCHEMA:
        raise ValueError(f"sample shape schema mismatch at {index}")
    if any(meta[k] != v for k, v in sample_keys(manifest, index).items()):
        raise ValueError(f"scene assignment mismatch at {index}")
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3 or mask is None:
        raise ValueError(f"unreadable RGB or instance mask at {index}")
    return rgb_bytes, (cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), depth, mask, meta)


def iter_samples(root, split=None, depth_key="ideal", *, records=None, manifest=None):
    """Read samples, optionally from an already scanned immutable shard snapshot.

    Supplying both ``records`` and ``manifest`` reuses a caller's frozen view
    while a producer may append new committed shards to the dataset.
    """
    root = Path(root)
    if manifest is None:
        manifest = read_manifest(root)
    if depth_key not in ("ideal", "noisy") or (depth_key == "noisy" and not manifest["scene"].get("noisy_depth")):
        raise ValueError(f"unavailable depth layer: {depth_key}")
    suffix = ".depth.npy" if depth_key == "ideal" else ".noisy_depth.npy"
    records = scan(root, manifest) if records is None else tuple(records)
    for start, stop, path in records:
        with ZipFile(path) as store:
            for idx in range(start, stop):
                if split is not None and split != sample_keys(manifest, idx)["split"]:
                    continue
                _, sample = read_archived_sample(store, manifest, idx, suffix)
                yield sample


def run_jobs(jobs, root, manifest, ref, workers, writer_lock_fd=None):
    """Keep at most one shard per worker in flight, including during cancellation."""
    engine = manifest["scene"].get("backend", "cpu") == "mujoco"
    if workers == 1 and not engine:
        init_worker(manifest, ref)
        for start, stop in jobs:
            yield write_shard(root, manifest, start, stop)
        return
    # EGL/Mesa contexts and their threads cannot safely survive fork. Use a
    # clean interpreter even for one engine worker and for GL-initialized callers.
    if engine and writer_lock_fd is None:
        raise ValueError("MuJoCo workers require the generator's writer-lock descriptor")
    lock = _SpawnWriterLock(writer_lock_fd) if engine else None
    context = multiprocessing.get_context("spawn" if engine else "fork")
    with ProcessPoolExecutor(workers, mp_context=context, initializer=init_worker,
                             initargs=(manifest, ref, os.getpid(), lock)) as pool:
        active = set()
        while True:
            while len(active) < workers:
                interval = next(jobs, None)
                if interval is None:
                    break
                active.add(pool.submit(write_shard, root, manifest, *interval))
            if not active:
                break
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()


def generate(args, *, on_ready=None, on_commit=None, on_finish=None, label_view=None):
    """Generate durable shards, optionally observing them while holding the writer lock.

    ``on_ready(root, manifest, records)`` runs after existing shards are checked;
    ``on_commit(root, manifest, receipt)`` runs after each complete shard is
    published. ``on_finish(root)`` also runs on interruption, before the writer
    lock is released, so an observer can capture a consistent final snapshot.
    Observer failures propagate without rolling back committed data.
    """
    from .camera import load_camera
    from .export import ShapeLabelView
    from .render import BODY_COLOR_POLICY
    if min(args.count, args.shard_size, args.workers, args.variants) < 1:
        raise ValueError("count, shard size, workers and variants must be positive")
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    ref = args.reference.resolve()
    if not ref.is_dir():
        raise ValueError(f"reference folder missing: {ref}")
    scene = read_metadata(args.scene)
    for field in ("min_objects", "max_objects"):
        override = getattr(args, field, None)
        if override is not None:
            scene[field] = override
    sampling = getattr(args, "asset_sampling", getattr(args, "class_sampling", None))
    if sampling is not None:
        scene["asset_sampling"] = sampling
        scene.pop("class_sampling", None)
    sticker_probability = getattr(args, "sticker_probability", None)
    if sticker_probability is not None:
        scene["sticker_probability"] = sticker_probability
    if args.noisy_depth:
        scene["noisy_depth"] = True
    camera = load_camera(args.camera, allow_example=args.allow_example)
    labels = label_view if label_view is not None else ShapeLabelView(root)
    with writer_lock(root) as writer_lock_fd:
        label_folders_ready = False
        try:
            stored = read_manifest(root) if metadata_path(root, "manifest").exists() else None
            if stored is not None and stored["format"] != FORMAT:
                check_manifest_compatibility(stored, {})
            # New collections use black/white; historical palettes are read-only.
            if scene.get("body_color_policy") is None:
                scene["body_color_policy"] = BODY_COLOR_POLICY
            manifest = build_manifest(camera, scene, ref, args.seed, args.shard_size, args.variants)
            (root / "shards").mkdir(exist_ok=True)
            # Workers retain the writer lock. After an interrupted process tree
            # releases it, its unpublished scratch directories are safe to reclaim.
            for temp in (root / "shards").glob(".pending-*"):
                shutil.rmtree(temp)
            compatibility = None
            actual_sources = manifest["renderer_sha256"]
            if stored is not None:
                compatibility = check_manifest_compatibility(stored, manifest)
                # Keep logical scene identity and all existing receipts attached to
                # the original immutable manifest. New receipts identify actual code.
                manifest = stored
            elif any((root / "shards").glob("shard-*")):
                raise ValueError("committed shards have no manifest")
            else:
                atomic_yaml(root / "manifest.yaml", manifest)
            records = scan(root, manifest, deep=args.verify_existing)
            jobs = plan_shards(records, args.count, args.shard_size)
            first_job = next(jobs, None)  # Validate the target before publishing any derived files.
            labels.prepare_folders()
            label_folders_ready = True
            labels.publish(manifest, records)
            if on_ready is not None:
                on_ready(root, manifest, records)
            began = time.monotonic()
            generated = written = peak_rss = 0
            if first_job is not None:
                remaining = chain((first_job,), jobs)
                for receipt in run_jobs(remaining, root, manifest, ref, args.workers, writer_lock_fd):
                    generated += receipt["stop"] - receipt["start"]
                    written += receipt["bytes"]
                    peak_rss = max(peak_rss, receipt["worker_peak_rss_kib"])
                    start, stop = receipt["start"], receipt["stop"]
                    labels.publish(manifest, [(start, stop, root / "shards" / shard_name(start, stop) / "samples.zip")])
                    print(f"committed [{receipt['start']}, {receipt['stop']})", flush=True)
                    if on_commit is not None:
                        on_commit(root, manifest, receipt)
            elapsed = time.monotonic() - began
            final = scan(root, manifest)
            if list(plan_shards(final, args.count, args.shard_size)):
                raise RuntimeError("dataset has missing sample ids")
            report = dict(target=args.count, generated_this_run=generated, committed_images=args.count,
                          manifest_sha256=manifest_id(manifest), class_schema=CLASS_SCHEMA,
                          classes=list(CLASSES), renderer_sha256=actual_sources,
                          renderer_runtime=renderer_runtime(), manifest_compatibility=compatibility,
                          unique_scenes=(args.count + args.variants - 1) // args.variants,
                          workers=args.workers, seconds=elapsed, images_per_second=generated / elapsed if generated else None,
                          archive_bytes_per_new_sample=written / generated if generated else None,
                          max_worker_peak_rss_kib=peak_rss if generated else None,
                          shards=len(final), archive_bytes=sum(p.stat().st_size for _, _, p in final),
                          shape_ground_truth=labels.summary())
            if generated:
                report["estimates"] = {str(n): {"seconds": n * elapsed / generated, "archive_bytes": round(n * written / generated)}
                                       for n in (100_000, 500_000, 1_000_000)}
            # Preserve measured runs, including no-op resume, as discrete records.
            atomic_yaml(root / f"generation-{time.time_ns()}.yaml", report)
            print(yaml_bytes(report).decode("utf-8"), end="")
            return report
        except KeyboardInterrupt:
            if label_folders_ready:
                # A worker may have renamed its durable shard before delivering its receipt.
                labels.publish(manifest, scan(root, manifest))
            raise
        finally:
            if on_finish is not None:
                on_finish(root)


class _GenerationParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        parsed = super().parse_args(args, namespace)
        try:
            return normalize_generation_args(parsed)
        except ValueError as exc:
            self.error(str(exc))


def generation_parser(description=__doc__):
    parser = _GenerationParser(description=description)
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--allow-example", action="store_true")
    parser.add_argument("--verify-existing", action="store_true", help="rehash committed archives before resume")
    parser.add_argument("--noisy-depth", action="store_true", help="also preserve illustrative, uncalibrated noisy depth")
    parser.add_argument("--scene", type=Path, default=metadata_path(resource_path("config"), "scene"))
    parser.add_argument("--min-objects", type=int,
                        help="override scene minimum (0..13); changed policies require a new output root")
    parser.add_argument("--max-objects", type=int, help="override scene maximum (0..13)")
    parser.add_argument("--sticker-probability", type=float,
                        help="0..1 probability of a sticker; use a new root when changing this policy")
    parser.add_argument("--asset-sampling", "--class-sampling", dest="asset_sampling",
                        choices=("unique", "with_replacement"),
                        help="sample 13 size-specific assets; replacement permits repeated asset_ids")
    parser.add_argument("--reference", type=Path, default=resource_path("assets/reference"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--training-project", type=Path,
                        help="prepare this project for training after collection; does not start training")
    parser.add_argument("--run-config", type=Path,
                        help="YAML run target with trials and optional variants; explicit CLI values override it")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--trials", type=int,
                        help="cumulative physical layouts; generates trials times variants images")
    target.add_argument("--count", type=int,
                        help="cumulative exact image count; the final layout may have fewer variants")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--variants", type=int,
                        help="images per physical layout (default: run config value, otherwise 1)")
    parser.add_argument("--shard-size", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1)
    return parser


def normalize_generation_args(args):
    """Resolve mutable run targets without adding them to the dataset manifest."""
    probability = getattr(args, "sticker_probability", None)
    if probability is not None and (not math.isfinite(probability) or not 0 <= probability <= 1):
        raise ValueError("--sticker-probability must be finite and in [0,1]")
    config = {}
    path = getattr(args, "run_config", None)
    if path is not None:
        try:
            config = yaml.safe_load(Path(path).read_text())
        except (OSError, yaml.YAMLError) as exc:
            raise ValueError(f"cannot load --run-config {path}: {exc}") from exc
        if not isinstance(config, dict) or "trials" not in config:
            raise ValueError("--run-config must be a YAML map containing trials and optional variants")
        if set(config) - {"trials", "variants"}:
            raise ValueError("--run-config accepts only trials and variants")
        for key, value in config.items():
            if type(value) is not int or value < 1:
                raise ValueError(f"--run-config {key} must be a positive integer")
    variants = getattr(args, "variants", None)
    if variants is None:
        variants = config.get("variants", 1)
    if type(variants) is not int or variants < 1:
        raise ValueError("--variants must be a positive integer")
    count = getattr(args, "count", None)
    trials = getattr(args, "trials", None)
    if count is None:
        if trials is None:
            trials = config.get("trials")
        if trials is None:
            raise ValueError("provide --trials or --count, or supply trials with --run-config")
        if type(trials) is not int or trials < 1:
            raise ValueError("--trials must be a positive integer")
        count = trials * variants
    elif type(count) is not int or count < 1:
        raise ValueError("--count must be a positive integer")
    args.count, args.trials, args.variants = count, trials, variants
    return args


def prepare_training_for_collection(args):
    """Publish explicit CLI collection results after generation and viewer cleanup."""
    project = getattr(args, "training_project", None)
    if project is None:
        return None
    if (not metadata_path(args.out, "manifest").exists()
            or not scan(args.out, read_manifest(args.out))):
        result = dict(status="not_ready", reason="no_committed_samples",
                      collection_root=str(args.out.resolve()))
    else:
        from .learning import prepare_training
        result = prepare_training(project, args.out.resolve())
    print(yaml_bytes(result).decode("utf-8"), end="")
    return result


def main():
    args = generation_parser().parse_args()
    interrupted = False
    try:
        generate(args)
    except KeyboardInterrupt:
        interrupted = True
        print("generation interrupted; committed shards are retained", flush=True)
    # generate() has closed workers and released its writer lock at this point.
    # Do not publish after arbitrary generation failures; only a normal stop.
    try:
        prepare_training_for_collection(args)
    finally:
        if interrupted:
            raise SystemExit(130)


if __name__ == "__main__":
    main()
