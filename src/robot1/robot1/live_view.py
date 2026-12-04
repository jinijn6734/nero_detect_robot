"""One interactive, static MuJoCo window for samples committed by a generator.

The GLFW window lives in a fresh process so the generator's EGL renderer never
shares an OpenGL context with it.  Only one metadata record is in flight; an
update returns after that exact sample has been displayed for the requested
minimum duration. MuJoCo advances its clock with real steps; welded static
bodies and archived RGB-D samples stay fixed. No independent layouts run.
"""

import ctypes
import math
import multiprocessing
import os
from pathlib import Path
import signal
import tempfile
import time


class ViewerError(RuntimeError):
    """The live view could not initialize or display the authoritative sample."""


class ViewerClosed(ViewerError):
    """The user closed the live window; the live run should stop cleanly."""


def _prepared_for_sample(builder, manifest, metadata):
    """Recover exact render materials, checking them against saved sample state."""
    from .dataset import sample_keys

    keys = sample_keys(manifest, metadata["sample_id"])
    if any(metadata.get(key) != value for key, value in keys.items()):
        raise ValueError("live sample IDs/seeds disagree with the archived manifest")
    prepared = builder.prepare(metadata["seed"], metadata["appearance_seed"])
    expected = prepared["metadata"]
    # Render-only measurements (visible pixels, bounds, engine version) are
    # additional saved fields. Every field prepared before rendering must match,
    # including camera transforms, instance IDs, object poses and raw materials.
    for key, value in expected.items():
        if key == "objects":
            objects = metadata.get(key, [])
            if len(objects) != len(value):
                raise ValueError("live sample object count differs from saved metadata")
            for actual, wanted in zip(objects, value):
                if any(actual.get(field) != item for field, item in wanted.items()):
                    raise ValueError("live sample object poses/materials differ from saved metadata")
        elif metadata.get(key) != value:
            raise ValueError(f"live sample {key} differs from saved metadata")
    return prepared


class LiveViewer:
    """Context-managed GUI, with synchronous display and explicit close errors.

    Call ``update(saved_metadata)`` after publishing each committed sample and
    ``poll()`` between generator jobs. Closing the GUI raises ``ViewerClosed``;
    a GUI/import/display failure raises ``ViewerError``. The context always
    reaps its own child, including when the caller receives Ctrl-C.
    """

    def __init__(self, manifest, reference, *, fps=30, frame_seconds=0.25,
                 startup_timeout=20, offscreen_preview=None):
        if not math.isfinite(fps) or not 1 <= fps <= 120:
            raise ValueError("viewer fps must be between 1 and 120")
        if not math.isfinite(frame_seconds) or frame_seconds < 0:
            raise ValueError("viewer frame_seconds must be finite and nonnegative")
        if not math.isfinite(startup_timeout) or startup_timeout <= 0:
            raise ValueError("viewer startup_timeout must be positive")
        self.manifest = manifest
        self.reference = str(Path(reference).resolve())
        self.fps = float(fps)
        self.frame_seconds = float(frame_seconds)
        self.startup_timeout = float(startup_timeout)
        self.offscreen_preview = (str(Path(offscreen_preview).resolve())
                                  if offscreen_preview is not None else None)
        self._connection = self._process = None
        self._sequence = 0
        self.last_displayed = None

    def __enter__(self):
        if self._process is not None:
            raise ViewerError("live viewer is already running")
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe(duplex=True)
        self._connection = parent
        self._process = context.Process(
            target=_viewer_process,
            args=(child, self.manifest, self.reference, self.fps,
                  self.frame_seconds, os.getpid(), self.offscreen_preview),
            name="robot1-live-view", daemon=True)
        try:
            self._process.start()
            child.close()
            message = self._wait("ready", self.startup_timeout)
            self.engine_version = message["engine_version"]
            self.mode = message["mode"]
            return self
        except BaseException:
            child.close()
            self.close()
            raise

    def __exit__(self, *_):
        self.close()

    def _receive(self):
        try:
            message = self._connection.recv()
        except (EOFError, OSError) as exc:
            raise ViewerError("live viewer process disconnected") from exc
        if message["kind"] == "closed":
            raise ViewerClosed("live viewer window was closed")
        if message["kind"] == "error":
            raise ViewerError(message["detail"])
        return message

    def _wait(self, kind, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._connection.poll(min(.05, max(0., deadline-time.monotonic()))):
                message = self._receive()
                if message["kind"] == "waiting_for_window" and kind == "displayed":
                    # A minimized zero-size framebuffer pauses publication;
                    # responsive GUI heartbeats keep this deliberate pause
                    # distinct from a frozen renderer or a dead child.
                    deadline = time.monotonic() + timeout
                    continue
                if message["kind"] != kind:
                    raise ViewerError(f"unexpected live viewer response: {message['kind']}")
                return message
            if not self._process.is_alive():
                # The child can exit directly after sending a useful error.
                if self._connection.poll():
                    continue
                raise ViewerError(f"live viewer exited (code {self._process.exitcode})")
        raise ViewerError(f"live viewer timed out waiting for {kind}")

    def poll(self):
        """Raise promptly on window close/failure; never generate a new layout."""
        if self._connection is None or self._process is None:
            raise ViewerError("live viewer is not running")
        if self._connection.poll():
            message = self._receive()
            raise ViewerError(f"unexpected live viewer response: {message['kind']}")
        if not self._process.is_alive():
            raise ViewerError(f"live viewer exited (code {self._process.exitcode})")

    def update(self, metadata, rgb_path=None):
        """Display this committed sample and optionally its exact saved RGB PNG."""
        self.poll()
        self._sequence += 1
        try:
            self._connection.send(dict(kind="sample", sequence=self._sequence,
                                       metadata=metadata,
                                       rgb_path=str(Path(rgb_path).resolve()) if rgb_path is not None else None))
        except (BrokenPipeError, EOFError, OSError) as exc:
            raise ViewerError("cannot send sample to live viewer") from exc
        message = self._wait("displayed", max(30., self.frame_seconds + 30.))
        if (message["sequence"] != self._sequence
                or message["sample_id"] != metadata["sample_id"]):
            raise ViewerError("live viewer acknowledged a different sample")
        self.last_displayed = message
        return message

    def close(self):
        """Close only this viewer and bound cleanup even after an OpenGL crash."""
        connection, process = self._connection, self._process
        self._connection = self._process = None
        if connection is not None:
            try:
                connection.send(dict(kind="close"))
            except (BrokenPipeError, EOFError, OSError):
                pass
            connection.close()
        if process is not None and process.pid is not None:
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join(timeout=2)
            process.close()


def _viewer_process(connection, manifest, reference, fps, frame_seconds, parent_pid,
                    offscreen_preview=None):
    """GLFW runs on this process's main thread, independently of EGL workers."""
    window = context = scene = glfw = egl_context = None
    try:
        # Linux also reaps the window if the generator is killed without finally.
        if os.name == "posix" and hasattr(signal, "SIGTERM"):
            libc = ctypes.CDLL(None, use_errno=True)
            if hasattr(libc, "prctl"):
                if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
                    raise OSError(ctypes.get_errno(), "cannot bind viewer lifetime to generator")
            if os.getppid() != parent_pid:
                return
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        os.environ["MUJOCO_GL"] = "egl" if offscreen_preview is not None else "glfw"
        import glfw
        import mujoco as mj
        import cv2
        import numpy as np
        from .mj_backend import ENGINE_VERSION, SceneBuilder

        if mj.__version__ != ENGINE_VERSION:
            raise RuntimeError(f"expected MuJoCo {ENGINE_VERSION}, found {mj.__version__}")
        errors = []
        glfw.set_error_callback(lambda code, text: errors.append(
            f"GLFW {code}: {text.decode(errors='replace') if isinstance(text, bytes) else text}"))
        if offscreen_preview is not None:
            # This is a real GLFW event loop with its explicit null platform,
            # plus a real MuJoCo EGL framebuffer. It opens no desktop window.
            glfw.init_hint(glfw.PLATFORM, glfw.PLATFORM_NULL)
        if not glfw.init():
            raise RuntimeError("; ".join(errors) or "GLFW initialization failed")
        glfw.window_hint(glfw.VISIBLE, glfw.TRUE)
        glfw.window_hint(glfw.SAMPLES, 0)
        if offscreen_preview is not None:
            glfw.window_hint(glfw.CLIENT_API, glfw.NO_API)
        window = glfw.create_window(1100, 800, "Robot 1 live - waiting for generated sample", None, None)
        if not window:
            raise RuntimeError("; ".join(errors) or "cannot create GLFW window")
        if offscreen_preview is not None:
            from mujoco.egl import GLContext
            egl_context = GLContext(1100, 800)
            egl_context.make_current()
            Path(offscreen_preview).parent.mkdir(parents=True, exist_ok=True)
        else:
            glfw.make_context_current(window)
            glfw.swap_interval(1)

        def render_context(model):
            result = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150)
            if offscreen_preview is not None:
                mj.mjr_resizeOffscreen(1100, 800, result)
                mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, result)
            return result

        def save_preview(width, height):
            pixels = np.empty((height, width, 3), dtype=np.uint8)
            mj.mjr_readPixels(pixels, None, mj.MjrRect(0, 0, width, height), context)
            success, encoded = cv2.imencode(".png", cv2.cvtColor(
                np.flipud(pixels), cv2.COLOR_RGB2BGR))
            if not success:
                raise RuntimeError("cannot encode live offscreen preview")
            target = Path(offscreen_preview)
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".live-preview-",
                                             suffix=".png", delete=False) as stream:
                scratch = Path(stream.name)
                try:
                    stream.write(encoded.tobytes())
                    stream.flush()
                    os.fsync(stream.fileno())
                except BaseException:
                    scratch.unlink(missing_ok=True)
                    raise
            try:
                os.replace(scratch, target)
            finally:
                scratch.unlink(missing_ok=True)
            return str(target.resolve())

        builder = SceneBuilder(manifest["camera"], manifest["scene"], reference)
        model = mj.MjModel.from_xml_string('<mujoco model="waiting"><worldbody/></mujoco>')
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        scene = mj.MjvScene(model, maxgeom=1000)
        context = render_context(model)
        camera, option = mj.MjvCamera(), mj.MjvOption()
        mj.mjv_defaultCamera(camera)
        metadata = pending = saved_rgb = preview = None
        preview_size = None
        first_shown = None
        waiting_notice = 0.
        last_tick = time.monotonic()
        accumulated = 0.
        simulation_steps = 0
        static_positions = static_rotations = None
        position_change = rotation_change = 0.
        mouse = [0., 0.]

        def fixed_camera():
            if metadata is not None:
                camera.type = mj.mjtCamera.mjCAMERA_FIXED
                camera.fixedcamid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, "rgb_rect")

        def free_camera():
            if camera.type != mj.mjtCamera.mjCAMERA_FREE:
                camera.type = mj.mjtCamera.mjCAMERA_FREE
                camera.lookat[:] = [0., 0., 0.]
                camera.distance = max(.65, float(metadata["camera_height_m"])*1.6)
                camera.azimuth, camera.elevation = 90., -65.

        def key_callback(_window, key, _scancode, action, _mods):
            if action != glfw.PRESS:
                return
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(window, True)
            elif metadata is not None:
                if key in (glfw.KEY_C, glfw.KEY_R):
                    fixed_camera()
                elif key in (glfw.KEY_O, glfw.KEY_SPACE):
                    if camera.type == mj.mjtCamera.mjCAMERA_FIXED:
                        free_camera()
                    else:
                        fixed_camera()

        def cursor_callback(_window, x, y):
            dx, dy = x-mouse[0], y-mouse[1]
            mouse[:] = [x, y]
            if metadata is None:
                return
            left = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS
            right = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS
            middle = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_MIDDLE) == glfw.PRESS
            if not (left or right or middle):
                return
            free_camera()
            shift = any(glfw.get_key(window, key) == glfw.PRESS
                        for key in (glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT))
            if right:
                action = mj.mjtMouse.mjMOUSE_MOVE_H if shift else mj.mjtMouse.mjMOUSE_MOVE_V
            elif left:
                action = mj.mjtMouse.mjMOUSE_ROTATE_H if shift else mj.mjtMouse.mjMOUSE_ROTATE_V
            else:
                action = mj.mjtMouse.mjMOUSE_ZOOM
            height = max(1, glfw.get_window_size(window)[1])
            mj.mjv_moveCamera(model, action, dx/height, dy/height, camera)

        def scroll_callback(_window, _x, y):
            if metadata is not None:
                free_camera()
                mj.mjv_moveCamera(model, mj.mjtMouse.mjMOUSE_ZOOM, 0, -.05*y, camera)

        glfw.set_key_callback(window, key_callback)
        glfw.set_cursor_pos_callback(window, cursor_callback)
        glfw.set_scroll_callback(window, scroll_callback)
        ready = False
        period = 1./fps
        while True:
            began = time.monotonic()
            glfw.poll_events()
            if glfw.window_should_close(window):
                connection.send(dict(kind="closed"))
                return
            if connection.poll():
                message = connection.recv()
                if message["kind"] == "close":
                    return
                if message["kind"] != "sample" or pending is not None:
                    raise RuntimeError("invalid live-view message or overlapping update")
                candidate = message["metadata"]
                prepared = _prepared_for_sample(builder, manifest, candidate)
                new_model = mj.MjModel.from_xml_string(builder.xml(prepared))
                if new_model.njnt or new_model.nv:
                    raise RuntimeError("live sample must contain welded static bodies only")
                new_data = mj.MjData(new_model)
                mj.mj_forward(new_model, new_data)
                # Compiled camera must match the very sample stored in the zip.
                from .mj_backend import OPTICAL_FROM_GL
                cam_id = mj.mj_name2id(new_model, mj.mjtObj.mjOBJ_CAMERA, "rgb_rect")
                transform = np.asarray(candidate["T_work_from_camera"])
                if (cam_id < 0
                        or not np.allclose(new_data.cam_xpos[cam_id], transform[:3, 3], atol=1e-8, rtol=0)
                        or not np.allclose(new_data.cam_xmat[cam_id].reshape(3, 3),
                                           transform[:3, :3] @ OPTICAL_FROM_GL, atol=1e-8, rtol=0)):
                    raise RuntimeError("live compiled camera differs from saved sample")
                saved_rgb = None
                if message.get("rgb_path") is not None:
                    saved_bgr = cv2.imread(message["rgb_path"], cv2.IMREAD_COLOR)
                    if (saved_bgr is None or saved_bgr.shape !=
                            (builder.h, builder.w, 3)):
                        raise RuntimeError("live sample RGB PNG is unreadable or has a different camera grid")
                    saved_rgb = cv2.cvtColor(saved_bgr, cv2.COLOR_BGR2RGB)
                preview_size = None
                context.free()
                context = scene = None
                model, data, metadata = new_model, new_data, candidate
                static_positions = data.geom_xpos.copy()
                static_rotations = data.geom_xmat.copy()
                position_change = rotation_change = 0.
                scene = mj.MjvScene(model, maxgeom=1000)
                context = render_context(model)
                fixed_camera()
                pending, first_shown = message, None
                last_tick, accumulated, simulation_steps = time.monotonic(), 0., 0
            width, height = glfw.get_framebuffer_size(window)
            if width > 0 and height > 0 and not glfw.get_window_attrib(window, glfw.ICONIFIED):
                if (offscreen_preview is not None
                        and (context.offWidth < width or context.offHeight < height)):
                    mj.mjr_resizeOffscreen(width, height, context)
                if metadata is not None:
                    now = time.monotonic()
                    # Bound catch-up after a slow draw. A minimized window
                    # pauses the engine instead of accumulating hidden steps.
                    accumulated = min(.1, accumulated+max(0., now-last_tick))
                    last_tick = now
                    step_count = min(100, int(accumulated/model.opt.timestep))
                    if simulation_steps == 0:
                        step_count = max(1, step_count)
                    for _ in range(step_count):
                        mj.mj_step(model, data)
                    position_change = max(position_change, float(np.max(abs(data.geom_xpos-static_positions))))
                    rotation_change = max(rotation_change, float(np.max(abs(data.geom_xmat-static_rotations))))
                    if position_change > 1e-12 or rotation_change > 1e-12:
                        raise RuntimeError("MuJoCo steps moved a static sample geometry")
                    accumulated = max(0., accumulated-step_count*model.opt.timestep)
                    simulation_steps += step_count
                    glfw.set_window_title(window, f"Robot 1 live - sample {metadata['sample_id']} "
                                          f"scene {metadata['scene_id']} variant {metadata['variant_id']} "
                                          f"- simulation {data.time:.3f} s")
                viewport = mj.MjrRect(0, 0, width, height)
                mj.mjr_rectangle(viewport, .02, .02, .02, 1.)
                if metadata is not None and camera.type == mj.mjtCamera.mjCAMERA_FIXED:
                    aspect = manifest["camera"]["width"] / manifest["camera"]["height"]
                    image_width, image_height = min(width, int(height*aspect)), min(height, int(width/aspect))
                    viewport = mj.MjrRect((width-image_width)//2, (height-image_height)//2,
                                          image_width, image_height)
                mj.mjv_updateScene(model, data, option, None, camera, mj.mjtCatBit.mjCAT_ALL, scene)
                mj.mjr_render(viewport, scene, context)
                title = ("Waiting for a committed sample" if metadata is None else
                         f"Sample {metadata['sample_id']}  scene {metadata['scene_id']}  "
                         f"variant {metadata['variant_id']}  simulation {data.time:.3f} s\n" +
                         " ".join(obj["class_name"] for obj in metadata["objects"]))
                mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT,
                               viewport, title, "", context)
                mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                               viewport, "C: camera  O: orbit  left drag: rotate  right drag: pan  wheel: zoom\n"
                               "Static objects; simulation clock running; inset: saved RGB. Esc: stop",
                               "", context)
                if saved_rgb is not None and width >= 320 and height >= 240:
                    pw = min(360, width//3)
                    ph = max(1, round(pw*builder.h/builder.w))
                    if preview_size != (pw, ph):
                        preview = np.ascontiguousarray(np.flipud(cv2.resize(
                            saved_rgb, (pw, ph), interpolation=cv2.INTER_AREA)))
                        preview_size = (pw, ph)
                    x, y = width-pw-12, height-ph-40
                    mj.mjr_rectangle(mj.MjrRect(x-3, y-3, pw+6, ph+42), .05, .05, .05, 1.)
                    mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT,
                                   mj.MjrRect(x, y+ph+4, pw, 32),
                                   f"Saved RGB - sample {metadata['sample_id']}", "", context)
                    mj.mjr_drawPixels(preview.ravel(), None, mj.MjrRect(x, y, pw, ph), context)
                if offscreen_preview is None:
                    glfw.swap_buffers(window)
                now = time.monotonic()
                if not ready:
                    connection.send(dict(kind="ready", engine_version=mj.__version__,
                                         mode="offscreen" if offscreen_preview is not None else "desktop"))
                    ready = True
                if pending is not None:
                    if first_shown is None:
                        first_shown = now
                    if now-first_shown >= frame_seconds:
                        screenshot_path = (save_preview(width, height)
                                           if offscreen_preview is not None else None)
                        connection.send(dict(kind="displayed", sequence=pending["sequence"],
                                             sample_id=metadata["sample_id"],
                                             display_seconds=now-first_shown,
                                             simulation_time_seconds=float(data.time),
                                             simulation_steps=simulation_steps,
                                             simulation_timestep_seconds=float(model.opt.timestep),
                                             maximum_static_position_change_m=position_change,
                                             maximum_static_rotation_change=rotation_change,
                                             engine_version=mj.__version__,
                                             mode="offscreen" if offscreen_preview is not None else "desktop",
                                             screenshot_path=screenshot_path))
                        pending = None
            else:
                last_tick, accumulated = time.monotonic(), 0.
                first_shown = None
                if pending is not None and time.monotonic()-waiting_notice >= 1.:
                    connection.send(dict(kind="waiting_for_window"))
                    waiting_notice = time.monotonic()
            # Events remain responsive between samples, during the minimum hold,
            # and while the main process is rendering/compressing another shard.
            glfw.wait_events_timeout(max(.001, period-(time.monotonic()-began)))
    except (EOFError, BrokenPipeError):
        pass
    except BaseException as exc:
        try:
            connection.send(dict(kind="error", detail=f"live viewer: {type(exc).__name__}: {exc}"))
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        if context is not None:
            context.free()
        # MjvScene owns its C memory through the Python destructor (there is no
        # public .free() method in MuJoCo 4.0.1).
        scene = None
        if egl_context is not None:
            egl_context.free()
        if window is not None and glfw is not None:
            glfw.destroy_window(window)
        if glfw is not None:
            glfw.terminate()
        connection.close()
