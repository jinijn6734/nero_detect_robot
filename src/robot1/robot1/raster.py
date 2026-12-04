"""Load the local triangle rasterizer once per worker; no graphics context required."""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np


@lru_cache(maxsize=1)
def _library():
    with tempfile.TemporaryDirectory(prefix="robot1-raster-") as tmp:
        output = Path(tmp) / "raster.so"
        try:
            subprocess.run(["cc", "-O3", "-std=c99", "-shared", "-fPIC",
                            str(Path(__file__).with_suffix(".c")), "-o", str(output), "-lm"],
                           check=True, capture_output=True)
        except FileNotFoundError as exc:
            raise RuntimeError("Install a C99 compiler providing cc") from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(exc.stderr.decode(errors="replace")) from exc
        lib = ctypes.CDLL(str(output))
    array = np.ctypeslib.ndpointer
    lib.raster.argtypes = [array(np.float32, ndim=3, flags="C_CONTIGUOUS"),
                           array(np.uint8, ndim=2, flags="C_CONTIGUOUS"), ctypes.c_int,
                           array(np.float64, ndim=2, flags="C_CONTIGUOUS"),
                           array(np.float64, ndim=1, flags="C_CONTIGUOUS"), ctypes.c_int,
                           ctypes.c_int, ctypes.c_uint16,
                           array(np.float32, ndim=2, flags="C_CONTIGUOUS"),
                           array(np.uint16, ndim=2, flags="C_CONTIGUOUS"),
                           array(np.uint8, ndim=3, flags="C_CONTIGUOUS")]
    lib.raster.restype = None
    return lib


def draw(vertices, colors, transform, intrinsics, instance_id, rgb, depth, mask):
    """Rasterize one material-colored triangle mesh into shared RGB/Z/ID buffers."""
    _library().raster(vertices, colors, len(vertices), np.ascontiguousarray(transform),
                      intrinsics, depth.shape[1], depth.shape[0], instance_id, depth, mask, rgb)
