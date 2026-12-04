"""Shape classes for learning/ROS, separate from size-specific simulation assets."""
from copy import deepcopy

CLASS_SCHEMA = "robot1-shape-v1"
SHAPE_CLASSES = ("B", "C", "H")
SHAPE_NAMES = {"B": "rectangular_prism", "C": "cylinder", "H": "hexagonal_prism"}
ASSET_IDS = tuple(f"{family}{number}" for family, count in (("B", 6), ("C", 4), ("H", 3))
                  for number in range(1, count + 1))


def shape_for_asset(asset_id):
    if asset_id not in ASSET_IDS:
        raise ValueError(f"Unknown simulation asset: {asset_id}")
    return asset_id[0]


def shape_class_id(shape):
    if shape not in SHAPE_CLASSES:
        raise ValueError(f"Expected shape B/C/H, received {shape!r}")
    return SHAPE_CLASSES.index(shape)


def normalize_object(value):
    """Read legacy size-labelled metadata without rewriting the source dataset.

    Legacy class numbers are checked against their original 13-asset order before
    mapping. New metadata must already satisfy the three-class contract. Asset
    identity is synthetic ground truth, never a predicted physical object ID.
    """
    obj = deepcopy(value)
    name, index = obj.get("class_name"), obj.get("class_id")
    if type(index) is not int:
        raise ValueError("Object class_id must be an integer")
    if name in ASSET_IDS:
        if index != ASSET_IDS.index(name):
            raise ValueError("Legacy asset class_id/name mismatch")
        asset_id = name
        if obj.get("asset_id", asset_id) != asset_id:
            raise ValueError("Legacy class and asset_id disagree")
    else:
        asset_id = obj.get("asset_id")
        if name not in SHAPE_CLASSES or index != shape_class_id(name):
            raise ValueError("Shape class_id/name mismatch")
        if shape_for_asset(asset_id) != name:
            raise ValueError("Asset and shape class disagree")
    if obj.get("geometry_id", asset_id) != asset_id:
        raise ValueError("Legacy geometry_id and asset_id disagree")
    obj.pop("geometry_id", None)
    obj.update(asset_id=asset_id, class_name=shape_for_asset(asset_id),
               class_id=shape_class_id(shape_for_asset(asset_id)))
    return obj
