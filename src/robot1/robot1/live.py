"""Show each generated MuJoCo scene and publish its RGB PNG and shape ground truth.

The immutable one-frame shards remain the dataset of record: RGB, metric axial
depth, instance masks, camera transforms and centers are committed together.
``images/``, ``labels/`` and ``labels_bbox/`` are recoverable from those archives.
"""

import math
from pathlib import Path
import time
from zipfile import ZipFile

from . import dataset
from .export import ShapeLabelView
from .live_view import ViewerClosed, ViewerError
from .paths import resource_path


class LiveRun:
    """Observe generation without altering rendering, sample ids or split assignment."""

    def __init__(self, args):
        self.args = args
        self.viewer = None
        self.labels = ShapeLabelView(args.out)
        self.catch_up_writes = 0
        self.ready = False
        self.final_snapshot = None
        self.viewer_mode = "disabled"
        self.viewer_engine_version = None
        self.viewer_gl_renderer = None
        self.viewer_displayed_count = 0
        self.viewer_last_ack = None
        self.viewer_min_simulation_time_seconds = None
        self.viewer_min_simulation_steps = None
        self.viewer_max_static_position_change_m = None
        self.viewer_max_static_rotation_change = None
        self.offscreen_path = ((args.out / "viewer" / "last.png").resolve()
                               if getattr(args, "offscreen_preview", False) else None)

    def on_ready(self, root, manifest, records):
        if manifest["scene"].get("backend") != "mujoco":
            raise ValueError("live generation requires a MuJoCo scene")
        self.catch_up_writes = self.labels.writes["images"]
        committed = sum(stop - start for start, stop, _ in records)
        self.ready = True
        print(f"live RGB: {root / 'images'}; B/C/H polygons: {root / 'labels'}; boxes: {root / 'labels_bbox'} "
              f"({committed} previously committed frames checked)", flush=True)
        if committed == self.args.count:
            print("target already complete; images and ground truth checked", flush=True)
            return
        if not self.args.no_viewer:
            from .live_view import LiveViewer
            if self.offscreen_path is not None:
                self.offscreen_path.parent.mkdir(exist_ok=True)
                dataset.sync_dir(root)
            self.viewer = LiveViewer(manifest, self.args.reference.resolve(),
                                     fps=self.args.viewer_fps,
                                     frame_seconds=self.args.frame_seconds,
                                     startup_timeout=self.args.viewer_startup_timeout,
                                     offscreen_preview=self.offscreen_path)
            self.viewer.__enter__()
            self.viewer_mode = self.viewer.mode
            self.viewer_engine_version = self.viewer.engine_version
            self.viewer_gl_renderer = self.viewer.gl_renderer
            print(f"MuJoCo {self.viewer_engine_version} viewer: {self.viewer_mode} ({self.viewer_gl_renderer})", flush=True)

    def on_commit(self, root, manifest, receipt):
        start, stop = receipt["start"], receipt["stop"]
        archive = root / "shards" / dataset.shard_name(start, stop) / "samples.zip"
        with ZipFile(archive) as store:
            for index in range(start, stop):
                stem = f"{index:09d}"
                print(f"saved images/{stem}.png + labels/{stem}.txt + labels_bbox/{stem}.txt", flush=True)
                if self.viewer is not None:
                    self.viewer.poll()
                    ack = self.viewer.update(dataset.read_sample_metadata(store, stem),
                                             rgb_path=(root / "images" / (stem + ".png")).resolve())
                    self.record_display(index, ack)

    def record_display(self, index, ack):
        seconds, steps = ack.get("simulation_time_seconds"), ack.get("simulation_steps")
        if (ack.get("sample_id") != index or ack.get("mode") != self.viewer_mode
                or ack.get("engine_version") != self.viewer_engine_version
                or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0
                or type(steps) is not int or steps <= 0):
            raise ViewerError("viewer did not confirm positive MuJoCo simulation steps for this saved sample")
        if self.offscreen_path is not None:
            screenshot = ack.get("screenshot_path")
            if not screenshot or Path(screenshot).resolve() != self.offscreen_path or not self.offscreen_path.is_file():
                raise ViewerError("offscreen viewer did not confirm its reserved screenshot")
        self.viewer_displayed_count += 1
        self.viewer_last_ack = ack
        self.viewer_min_simulation_time_seconds = min(seconds, self.viewer_min_simulation_time_seconds or seconds)
        self.viewer_min_simulation_steps = min(steps, self.viewer_min_simulation_steps or steps)
        self.viewer_max_static_position_change_m = max(
            ack["maximum_static_position_change_m"], self.viewer_max_static_position_change_m or 0.)
        self.viewer_max_static_rotation_change = max(
            ack["maximum_static_rotation_change"], self.viewer_max_static_rotation_change or 0.)
        print(f"displayed sample {index}: {steps} MuJoCo simulation steps ({seconds:.3f} s)", flush=True)

    def on_finish(self, root):
        if self.ready:
            # The generator still owns the writer lock. Include durable shards
            # whose rename completed just before an interrupted observer call.
            manifest = dataset.read_manifest(root)
            records = dataset.scan(root, manifest)
            self.final_snapshot = dict(
                manifest_sha256=dataset.manifest_id(manifest),
                committed_images=sum(stop - start for start, stop, _ in records),
                snapshot_time_ns=time.time_ns())

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None


def live_parser():
    parser = dataset.generation_parser(description=__doc__)
    parser.set_defaults(shard_size=1, workers=1, scene=dataset.metadata_path(resource_path("config"), "scene_mujoco"))
    view = parser.add_mutually_exclusive_group()
    view.add_argument("--no-viewer", action="store_true",
                      help="save each PNG without opening the interactive 3D viewer")
    view.add_argument("--offscreen-preview", action="store_true",
                      help="run the real viewer offscreen and save its last frame to OUT/viewer/last.png")
    parser.add_argument("--frame-seconds", type=float, default=0.25,
                        help="minimum display duration per generated scene (default: 0.25)")
    parser.add_argument("--viewer-fps", type=float, default=30,
                        help="interactive viewer refresh rate, 1 to 120 (default: 30)")
    parser.add_argument("--viewer-startup-timeout", type=float, default=20,
                        help="seconds to wait for the 3D window (default: 20)")
    return parser


def run_live(args):
    if args.shard_size != 1 or args.workers != 1:
        raise ValueError("live mode requires --shard-size 1 and --workers 1 so every frame is published in order")
    for name in ("frame_seconds", "viewer_fps", "viewer_startup_timeout"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0 or (name != "frame_seconds" and value == 0):
            raise ValueError(f"--{name.replace('_', '-')} must be finite and {'nonnegative' if name == 'frame_seconds' else 'positive'}")
    if not 1 <= args.viewer_fps <= 120:
        raise ValueError("--viewer-fps must be between 1 and 120")
    if getattr(args, "offscreen_preview", False):
        if args.no_viewer:
            raise ValueError("--offscreen-preview and --no-viewer are mutually exclusive")
        folder = args.out / "viewer"
        target = folder / "last.png"
        if (folder.is_symlink() or target.is_symlink()
                or (folder.exists() and not folder.is_dir())
                or (target.exists() and not target.is_file())):
            raise ValueError("offscreen preview requires a regular OUT/viewer directory and OUT/viewer/last.png file")
    # Fail before creating a dataset when the live entry point was passed a CPU
    # scene. The standard headless generator keeps supporting that backend.
    if dataset.read_metadata(args.scene).get("backend") != "mujoco":
        raise ValueError("live generation requires a MuJoCo scene")
    run = LiveRun(args)
    began = time.monotonic()
    status = "failed"
    error = None
    try:
        report = dataset.generate(args, on_ready=run.on_ready, on_commit=run.on_commit, on_finish=run.on_finish,
                                  label_view=run.labels)
        status = "complete"
        return report
    except KeyboardInterrupt:
        status = "interrupted"
        error = "KeyboardInterrupt"
        raise
    except ViewerClosed as exc:
        status = "viewer_closed"
        error = str(exc)
        raise
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        try:
            run.close()
        finally:
            if run.final_snapshot is not None:
                ack = run.viewer_last_ack or {}
                dataset.atomic_yaml(args.out / f"live-{time.time_ns()}.yaml", dict(
                    status=status, error=error, target=args.count,
                    **run.final_snapshot,
                    pngs_written_this_run=run.labels.writes["images"] - run.catch_up_writes,
                    pngs_restored_this_run=run.catch_up_writes,
                    png_directory=str((args.out / "images").resolve()),
                    shape_ground_truth=run.labels.summary(),
                    viewer_enabled=not args.no_viewer,
                    viewer_requested_mode=("disabled" if args.no_viewer else
                                           "offscreen" if getattr(args, "offscreen_preview", False) else "desktop"),
                    viewer_mode=run.viewer_mode,
                    viewer_engine_version=run.viewer_engine_version,
                    viewer_gl_renderer=run.viewer_gl_renderer,
                    viewer_displayed_count=run.viewer_displayed_count,
                    viewer_last_sample_id=ack.get("sample_id"),
                    viewer_last_simulation_time_seconds=ack.get("simulation_time_seconds"),
                    viewer_last_simulation_steps=ack.get("simulation_steps"),
                    viewer_last_panel_display=ack.get("panel_display"),
                    viewer_min_simulation_time_seconds=run.viewer_min_simulation_time_seconds,
                    viewer_min_simulation_steps=run.viewer_min_simulation_steps,
                    viewer_max_static_position_change_m=run.viewer_max_static_position_change_m,
                    viewer_max_static_rotation_change=run.viewer_max_static_rotation_change,
                    viewer_screenshot_path=ack.get("screenshot_path"),
                    seconds=time.monotonic() - began,
                    originals="shards/shard-*/samples.zip"))


def main():
    args = live_parser().parse_args()
    exit_code = 0
    try:
        run_live(args)
    except KeyboardInterrupt:
        print("live generation interrupted; rerun the same command to resume", flush=True)
        exit_code = 130
    except ViewerClosed:
        print("live viewer closed; committed frames are saved; rerun the same command to resume", flush=True)
        exit_code = 130
    except Exception as exc:
        print(f"live generation stopped: {exc}", flush=True)
        print("committed shards and saved PNGs are retained; rerun to resume", flush=True)
        raise SystemExit(1)
    try:
        dataset.prepare_training_for_collection(args)
    except KeyboardInterrupt:
        exit_code = 130
    except Exception as exc:
        print(f"training data preparation failed: {exc}", flush=True)
        exit_code = exit_code or 1
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
