"""Audit source STLs against the final assignment's dimension table (millimetres assumed)."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from .render import Mesh, TABLE_ORIGIN_MM
from .taxonomy import ASSET_IDS, CLASS_SCHEMA, shape_class_id, shape_for_asset
from .paths import resource_path
from .dataset import read_metadata, yaml_bytes


def audit(reference, spec):
    specifications = read_metadata(spec)
    items = []
    for name in ASSET_IDS:
        v = Mesh.load(reference / "objects" / f"{name}.stl").vertices.reshape(-1, 3) * 1000
        extent = np.ptp(v, axis=0)
        hull = cv2.convexHull(v[:, :2].copy()).reshape(-1, 2)
        if name.startswith("H"):
            # Project on each face normal. Minimum support width is across flats.
            edges = np.roll(hull, -1, axis=0) - hull
            normal = edges[:, [1, 0]] * [1., -1.]
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)
            dimensions = [np.ptp(hull @ normal.T, axis=0).min(), extent[2]]
        elif name.startswith("C"):
            dimensions = [2 * np.linalg.norm(hull - (hull.max(0)+hull.min(0))/2, axis=1).max(), extent[2]]
        else:
            dimensions = list(extent)
        nominal = specifications["items"][name]
        items.append(dict(asset_id=name, class_name=shape_for_asset(name),
                          class_id=shape_class_id(shape_for_asset(name)), source_stl_mm=np.round(dimensions, 3).tolist(),
                          assignment_spec_mm=nominal, measured_mm=None,
                          agrees_with_assignment=bool(np.allclose(dimensions, nominal, atol=0.1, rtol=0))))
    table = Mesh.load(reference / "VIsion_Test_Worktable_ASM.STL").vertices.reshape(-1, 3) * 1000
    top = table[np.isclose(table[:, 2], table[:, 2].max(), atol=0.01)]
    return dict(class_schema=CLASS_SCHEMA, asset_count=len(ASSET_IDS),
                stl_unit_assumption="mm", profile="source_stl", physical_status="unverified",
                dimension_order=specifications["dimension_order"], items=items,
                worktable_extent_mm=np.round(np.ptp(table, axis=0), 2).tolist(),
                work_surface_extent_mm=np.round(np.ptp(top, axis=0)[:2], 2).tolist(),
                work_surface_origin_source_mm=TABLE_ORIGIN_MM.tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, default=resource_path("assets/reference"))
    p.add_argument("--spec", type=Path, default=resource_path("config/assignment_dimensions_mm.yaml"))
    a = p.parse_args()
    print(yaml_bytes(audit(a.reference, a.spec)).decode(), end="")


if __name__ == "__main__":
    main()
