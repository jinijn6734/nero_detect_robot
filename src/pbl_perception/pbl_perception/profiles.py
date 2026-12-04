"""Explicit, provenance-preserving metre profiles; never infer units at runtime."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import yaml
from robot1.taxonomy import ASSET_IDS


def load_profile(path):
    if not path:
        return {}, "", "", "", "missing_geometry_profile"
    try:
        raw = Path(path).read_bytes()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = yaml.safe_load(raw)
        if (data["schema"] != "robot1-dimensions-v1" or data["units"] != "m"
                or data["profile_type"] not in ("source_stl", "measured")
                or not isinstance(data["source"], str) or not data["source"].strip()):
            raise ValueError("Invalid profile metadata")
        dims = {}
        for name, values in data["dimensions_m"].items():
            a = np.asarray(values, dtype=float)
            if name not in ASSET_IDS or a.shape != (3,) or not np.isfinite(a).all() or min(a) <= 0:
                raise ValueError("Invalid dimensions")
            dims[name] = a
        return dims, data["profile_type"], data["source"], hashlib.sha256(raw).hexdigest(), ""
    except FileNotFoundError:
        return {}, "", "", "", "missing_geometry_profile"
    except (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError):
        return {}, "", "", "", "invalid_geometry_profile"


def source_stl_profile(reference):
    dimensions, hashes = {}, {}
    dtype = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("tag", "<u2")])
    for name in ASSET_IDS:
        raw = (reference / "objects" / f"{name}.stl").read_bytes()
        count, = struct.unpack_from("<I", raw, 80)
        if not count or len(raw) != 84 + count * 50:
            raise ValueError(f"Invalid binary STL: {name}")
        points = np.frombuffer(raw, dtype=dtype, offset=84)["v"].reshape(-1, 3).astype(float)
        if not np.isfinite(points).all():
            raise ValueError(f"Nonfinite STL coordinates: {name}")
        dimensions[name] = (np.ptp(points, axis=0) * .001).tolist()
        hashes[name] = hashlib.sha256(raw).hexdigest()
    return dict(schema="robot1-dimensions-v1", units="m", profile_type="source_stl",
                source=f"{reference}/objects/*.stl; source coordinates assumed mm; physical dimensions unverified",
                dimensions_m=dimensions, source_stl_sha256=hashes)


def main():
    p = argparse.ArgumentParser(description="Create a source-STL profile, preserving source hashes and mm assumption.")
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="Output YAML profile (.yaml/.yml)")
    args = p.parse_args()
    if args.out.resolve().suffix.lower() not in (".yaml", ".yml"):
        p.error("--out must end in .yaml or .yml; legacy JSON profiles are read-only")
    profile = source_stl_profile(args.reference)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(yaml.safe_dump(profile, allow_unicode=True, sort_keys=False))


if __name__ == "__main__":
    main()
