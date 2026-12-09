"""Finite ceiling panel for the native MuJoCo Classic renderer.

The MJCF, dataset shutter and live window all sample the same light trajectory.
Distances are in the work-surface frame, with +Z upwards.
"""

import math
import xml.etree.ElementTree as ET

import numpy as np


PROFILE = "workshop_panel_v3"
# Six equal-area strata. Interleave rows so a turning edge does not cross all
# emitters at once. The centroid is exactly the panel centre.
_STRATA = (np.column_stack([np.arange(6), [1, 5, 2, 3, 0, 4]]) + .5) / 6 - .5


def _vector(settings, name, length):
    value = np.asarray(settings[name], dtype=float)
    if value.shape != (length,) or not np.isfinite(value).all():
        raise ValueError(f"lighting.{name} requires {length} finite numbers")
    return value


def panel_rig(settings, scene_seed, shutter_seed, direction_jitter_deg):
    """Draw one fixture per layout and a reproducible shutter phase per appearance."""
    direction = _vector(settings, "direction_work", 3)
    size = _vector(settings, "panel_size_m", 2)
    heights = _vector(settings, "panel_height_range_m", 2)
    travel = _vector(settings, "motion_amplitude_m", 3)
    room_rgb = _vector(settings, "room_rgb", 3)
    fill = _vector(settings, "fill_direction_work", 3)
    bounce = _vector(settings, "bounce_position_work_m", 3)
    bounce_diffuse = float(settings["bounce_diffuse"])
    bounce_specular = float(settings["bounce_specular"])
    period = float(settings["motion_period_s"])
    reference = float(settings["reference_distance_m"])
    yaw = float(settings["panel_yaw_deg"])
    samples = settings["panel_samples"]
    if (not np.isfinite([period, reference, yaw, direction_jitter_deg, bounce_diffuse, bounce_specular]).all()
            or type(samples) is not int or samples not in (6, 24, 48)
            or period <= 0 or reference <= 0 or direction[2] <= 0 or fill[2] <= 0
            or bounce[2] <= 0 or min(bounce_diffuse, bounce_specular) < 0
            or not 0 <= direction_jitter_deg < 80 or np.any(size <= 0)
            or np.any(travel < 0) or heights[1] < heights[0]
            or heights[0] - travel[2] <= .40 or np.any((room_rgb < 0) | (room_rgb > 1))):
        raise ValueError("Invalid workshop panel geometry, motion or room light")
    fixture = np.random.default_rng(np.random.SeedSequence([scene_seed, 317]))
    shutter = np.random.default_rng(np.random.SeedSequence([shutter_seed, 911]))
    height = float(fixture.uniform(*heights))
    slopes = direction[:2]/direction[2] + fixture.uniform(-1., 1., 2)*math.tan(math.radians(direction_jitter_deg))
    return dict(source="photo_guided_unmeasured", model="rectangular_ceiling_panel_spatial_quadrature",
                anchor_work_m=[*(height*slopes).tolist(), height], size_m=size.tolist(),
                yaw_deg=yaw, sample_count=samples, emitters_per_pass=len(_STRATA),
                reference_distance_m=reference,
                motion_amplitude_m=travel.tolist(), period_s=period,
                shutter_phase_rad=float(shutter.uniform(0, 2*math.pi)),
                bounce_position_work_m=bounce.tolist(), bounce_diffuse=bounce_diffuse, bounce_specular=bounce_specular,
                room_rgb=room_rgb.tolist(), fill_direction_work=(fill/np.linalg.norm(fill)).tolist())


def panel_state(rig, seconds=0.):
    """Geometry at a signed time relative to the archived shutter instant."""
    phase = rig["shutter_phase_rad"] + 2*math.pi*seconds/rig["period_s"]
    center = (np.asarray(rig["anchor_work_m"]) + np.asarray(rig["motion_amplitude_m"])
              * [math.sin(phase), math.cos(phase), math.sin(phase + math.pi/4)])
    return center, center + _world_offsets(rig, _STRATA)


def _world_offsets(rig, points):
    yaw = math.radians(rig["yaw_deg"])
    rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    xy = (points * rig["size_m"]) @ rot.T
    return np.column_stack([xy, np.zeros(len(xy))])


def quadrature_offsets(rig):
    """Equal-weight, antipodal light positions for one shutter instant."""
    count = rig["sample_count"]
    if count == len(_STRATA):
        return [_world_offsets(rig, _STRATA)]
    batches = count//len(_STRATA)
    offsets = []
    for i in range(batches):
        half = i + batches*np.arange(len(_STRATA)//2)
        k = np.r_[half, count-1-half]
        points = (np.column_stack([k, (7*k+3) % count]) + .5)/count - .5
        offsets.append(_world_offsets(rig, points))
    return offsets


def panel_light_ids(mj, model):
    ids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_LIGHT, f"ceiling_panel_{i}") for i in range(len(_STRATA))]
    if min(ids) < 0:
        raise ValueError("Compiled workshop is missing a ceiling emitter")
    return ids


def integrate_panel(scene, ids, offsets, draw_rgb):
    """Average native RGB passes before camera response. No spatial image blur.

    Each pass keeps both room lights and one sixth of total key power per
    emitter. Only their positions change. Geometry and time remain fixed.
    """
    by_id = {light.id: light for light in scene.lights[:scene.nlight]}
    lights = [by_id[i] for i in ids]
    original = np.array([light.pos for light in lights])
    center = original.mean(axis=0)
    total = None
    try:
        for group in offsets:
            for light, pos in zip(lights, center + group):
                light.pos[:] = pos
            pixels = draw_rgb()
            if total is None:
                total = pixels.astype(np.uint16)
            else:
                total += pixels
    finally:
        for light, pos in zip(lights, original):
            light.pos[:] = pos
    total += len(offsets)//2
    total //= len(offsets)
    return total.astype(np.uint8)


def _xml_vec(values):
    return " ".join(format(float(value), ".17g") for value in values)


def add_panel_lights(world, lighting):
    rig = lighting["panel"]
    _, positions = panel_state(rig)
    key = np.asarray(lighting["rgb"]) / len(positions)
    # The room illumination is on an unshadowed light. Putting ambient on a
    # shadow-casting light also removes it in shadow in the Classic renderer.
    room = np.asarray(rig["room_rgb"])
    ET.SubElement(world, "light", name="workshop_room", type="directional",
                  dir=_xml_vec(-np.asarray(rig["fill_direction_work"])),
                  ambient=_xml_vec(room*lighting["ambient"]), diffuse=_xml_vec(room*lighting["fill_diffuse"]),
                  specular="0 0 0", castshadow="false")
    # A broad stationary fill from the brighter side of the photographed table.
    # Normalize at the work origin and let distance, surface normal and material
    # produce the spatial gradient and metal highlights.
    bounce = np.asarray(rig["bounce_position_work_m"])
    ET.SubElement(world, "light", name="workshop_side_bounce", type="spot", pos=_xml_vec(bounce),
                  dir=_xml_vec(-bounce/np.linalg.norm(bounce)), cutoff="80", exponent="0", ambient="0 0 0",
                  attenuation=_xml_vec([0, 0, 1/float(bounce @ bounce)]),
                  diffuse=_xml_vec(room*rig["bounce_diffuse"]), specular=_xml_vec(room*rig["bounce_specular"]),
                  castshadow="false")
    for index, position in enumerate(positions):
        ET.SubElement(world, "light", name=f"ceiling_panel_{index}", type="spot",
                      pos=_xml_vec(position), dir="0 0 -1", cutoff="58", exponent="1",
                      attenuation=_xml_vec([0, 0, 1/rig["reference_distance_m"]**2]),
                      ambient="0 0 0", diffuse=_xml_vec(key*lighting["key_diffuse"]),
                      specular=_xml_vec(key*lighting["key_specular"]), castshadow="true")
