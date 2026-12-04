"""Time identical sample ids with one and multiple workers on the selected output filesystem."""
from copy import copy
import csv
import math
import multiprocessing
from pathlib import Path
import shutil
import subprocess
import tempfile

from .dataset import atomic_yaml, generate, generation_parser, read_metadata


def renderer_description(scene):
    backend = scene.get("backend", "cpu")
    if backend == "cpu":
        return dict(renderer_backend="cpu", renderer_device="CPU")
    if backend == "mujoco":
        # EGL/GLFW can select hardware or software OpenGL. The requested GL
        # backend, and even a visible NVIDIA card, do not identify the renderer.
        return dict(renderer_backend="mujoco", renderer_device="OpenGL (device unverified)",
                    renderer_gl_backend=scene.get("mujoco_gl", "egl"))
    raise ValueError(f"Unknown renderer backend: {backend}")


class NvidiaMemoryMonitor:
    """Sample whole-device memory, without claiming renderer/process attribution."""
    def __init__(self, interval):
        self.interval = interval
        self.devices = {}
        self.samples = self.errors = 0
        self.sampler_errors = 0
        self.last_error = None
        self.tool = None
        self.stop = self.process = self.pipe = None
        self._result = None

    def _sample(self):
        try:
            result = subprocess.run(
                [self.tool, "--query-gpu=uuid,name,memory.used,memory.total",
                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2, check=False)
            if result.returncode:
                detail = (result.stderr.strip() or result.stdout.strip())[:300]
                raise ValueError(f"nvidia-smi exited {result.returncode}: {detail}")
            readings = []
            for row in csv.reader(result.stdout.splitlines()):
                if not row or not any(value.strip() for value in row):
                    continue
                if len(row) != 4:
                    raise ValueError("Unexpected nvidia-smi CSV columns")
                uuid, name, used, total = (value.strip() for value in row)
                used, total = float(used), float(total)
                valid_memory = all(map(math.isfinite, (used, total))) and 0 <= used <= total and total > 0
                if not uuid or not name or not valid_memory:
                    raise ValueError("Invalid or unavailable NVIDIA memory reading")
                readings.append((uuid, name, used, total))
            if not readings:
                raise ValueError("nvidia-smi returned no GPU rows")
            if len({row[0] for row in readings}) != len(readings):
                raise ValueError("Duplicate NVIDIA device UUID")
            for uuid, name, used, total in readings:
                device = self.devices.setdefault(uuid, dict(uuid=uuid, name=name, memory_total_mib=total,
                    memory_used_first_mib=used, memory_used_sampled_peak_mib=used, observations=0))
                device["memory_used_last_mib"] = used
                device["memory_used_sampled_peak_mib"] = max(device["memory_used_sampled_peak_mib"], used)
                device["observations"] += 1
            self.samples += 1
            return True
        except (OSError, subprocess.TimeoutExpired, ValueError, csv.Error) as exc:
            self.errors += 1
            self.last_error = str(exc)
            return False

    def _poll(self, connection):
        try:
            while not self.stop.wait(self.interval):
                self._sample()
            self._sample()
            connection.send(self.report())
        finally:
            connection.close()

    def __enter__(self):
        self.tool = shutil.which("nvidia-smi")
        if not self.tool:
            self.last_error = "nvidia-smi not found"
        elif self._sample():
            # Keep the generator parent free of a polling thread; a separate
            # POSIX process queries NVIDIA without rendering or GL imports.
            context = multiprocessing.get_context("fork")
            self.stop = context.Event()
            self.pipe, connection = context.Pipe(duplex=False)
            self.process = context.Process(target=self._poll, args=(connection,), daemon=True)
            try:
                self.process.start()
            except (OSError, RuntimeError) as exc:
                self.sampler_errors += 1
                self.last_error = f"NVIDIA sampler could not start: {exc}"
                self.process = None
                self.pipe.close()
            finally:
                connection.close()
        return self

    def __exit__(self, *exc):
        if self.process is not None:
            self.stop.set()
            try:
                if not self.pipe.poll(5):
                    raise TimeoutError("NVIDIA sampler returned no report within 5 seconds")
                self._result = self.pipe.recv()
            except (EOFError, OSError, TimeoutError) as error:
                self.sampler_errors += 1
                self.last_error = f"NVIDIA sampler report failed: {type(error).__name__}: {error}"
            finally:
                self.pipe.close()
                self.process.join(timeout=1)
                if self.process.is_alive():
                    self.process.terminate()
                    self.process.join(timeout=1)

    def report(self):
        if self._result is not None:
            return self._result
        status = "unavailable" if not self.samples else "partial" if self.errors or self.sampler_errors else "measured"
        return dict(status=status,
                    tool=self.tool, poll_delay_s=self.interval, query_timeout_s=2,
                    scope="whole NVIDIA device, all processes",
                    sampling_schedule="before, periodic while generating, after",
                    renderer_device_identified=False, samples=self.samples, query_errors=self.errors,
                    sampler_errors=self.sampler_errors, last_error=self.last_error, devices=list(self.devices.values()))


def main():
    parser = generation_parser(__doc__)
    parser.add_argument("--measure-nvidia-memory", action="store_true",
                        help="MuJoCo only: sample whole-device NVIDIA memory; does not identify the renderer GPU")
    parser.add_argument("--nvidia-memory-interval", type=float, default=1., metavar="SECONDS",
                        help="requested delay between NVIDIA samples (default: 1; minimum: 0.1)")
    args = parser.parse_args()
    if args.workers < 2 or args.count <= args.shard_size:
        parser.error("use at least two workers and more samples than one shard")
    scene = read_metadata(args.scene)
    renderer = renderer_description(scene)
    if args.measure_nvidia_memory and renderer["renderer_backend"] != "mujoco":
        parser.error("--measure-nvidia-memory requires scene.backend=mujoco")
    if not math.isfinite(args.nvidia_memory_interval) or args.nvidia_memory_interval < .1:
        parser.error("--nvidia-memory-interval must be finite and at least 0.1 seconds")
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for workers in (1, args.workers):
        with tempfile.TemporaryDirectory(dir=args.out, prefix="bench-") as scratch:
            run = copy(args)
            run.workers, run.out = workers, Path(scratch)
            if args.measure_nvidia_memory:
                with NvidiaMemoryMonitor(args.nvidia_memory_interval) as monitor:
                    result = dict(generate(run))
                result["nvidia_device_memory"] = monitor.report()
            else:
                # No NVIDIA tool lookup, process or sampler on the CPU/default path.
                result = generate(run)
            results.append(result)
    memory_status = "see_each_run" if args.measure_nvidia_memory else (
        "not_requested" if renderer["renderer_backend"] == "mujoco" else "not_applicable_cpu")
    report = dict(calibration=read_metadata(args.camera), runs=results,
                  seed=args.seed, shard_size=args.shard_size, variants=args.variants,
                  **renderer, noisy_depth=bool(args.noisy_depth or scene.get("noisy_depth")),
                  nvidia_device_memory=dict(requested=args.measure_nvidia_memory, status=memory_status),
                  definition="wall time from worker launch to publication of all sample archives and receipts")
    atomic_yaml(args.out / "benchmark.yaml", report)


if __name__ == "__main__":
    main()
