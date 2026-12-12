"""Audit source STLs against the final assignment's dimension table (millimetres assumed)."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from .render import Mesh, TABLE_ORIGIN_MM
from .taxonomy import ASSET_IDS, CLASS_SCHEMA, shape_class_id, shape_for_asset
from .paths import resource_path
from .dataset import read_metadata, yaml_bytes


def extract_stickers(pdf, out):
    """Extract the first printed 35 mm square of each of the PDF's 15 rows.

    Poppler rasterizes the vector original; existing legacy PNGs are untouched.
    Coordinates are PDF points from the supplied A4, five-row print layout.
    """
    import subprocess
    import tempfile
    from PIL import Image
    from .dataset import atomic_yaml, file_hash
    from .label_stickers import LABEL_CLASSES
    pdf, out = Path(pdf).resolve(strict=True), Path(out).absolute()
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    entries = []
    # Print layout: first column x=10 mm, rows at 39, 88, 137, 186, 235 mm.
    with tempfile.TemporaryDirectory(prefix="robot1-stickers-") as temp:
        prefix = Path(temp) / "page"
        subprocess.run(["pdftoppm", "-r", "400", "-png", str(pdf), str(prefix)], check=True,
                       stdout=subprocess.DEVNULL)
        pages = sorted(Path(temp).glob("page-*.png"))
        if len(pages) != 3:
            raise ValueError("Expected the supplied three-page N/H/F sticker PDF")
        for index, name in enumerate(LABEL_CLASSES):
            page, row = divmod(index, 5)
            # Use physical print coordinates, independently of glyph bounds.
            box_mm = [10., 39.+49.*row, 45., 74.+49.*row]
            image = Image.open(pages[page]).convert("RGB")
            box = [round(v*400/25.4) for v in box_mm]
            texture = image.crop(box).resize((512, 512), Image.Resampling.LANCZOS)
            texture.save(out / (name+".png"))
            entries.append(dict(class_id=index, class_name=name, page=page+1, bbox_mm=box_mm,
                                side_m=.035, sha256=file_hash(out / (name+".png"))))
    report = dict(schema="robot1-label15-textures-v1", source=str(pdf), source_sha256=file_hash(pdf),
                  extraction="Poppler 400 dpi vector raster, first of five print copies per design",
                  textures=entries)
    atomic_yaml(out / "textures.yaml", report)
    return report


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
    p.add_argument("--extract-stickers", type=Path, metavar="OUTPUT", help="Extract original 15 PDF textures; never overwrite")
    a = p.parse_args()
    result = (extract_stickers(a.reference / "label_stickers.pdf", a.extract_stickers)
              if a.extract_stickers else audit(a.reference, a.spec))
    print(yaml_bytes(result).decode(), end="")


if __name__ == "__main__":
    main()
