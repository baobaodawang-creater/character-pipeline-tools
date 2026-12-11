"""Read and retarget native multi-controller motion capture tracks offline.

Archive inputs are treated as untrusted ZIP data: this module reads a single
validated JSON entry and does not extract or run archive scripts. Quaternions
are serialized in XYZW order.
"""

from __future__ import annotations

import bisect
import copy
import json
import math
from pathlib import Path, PurePosixPath
from typing import Sequence
import zipfile

from .pose_transforms import quat_to_euler_zxy
from .rotation_loop import quat_angle_degrees, quat_from_euler_xyzw, quat_normalize, quat_slerp

TRACK_CONTROLLERS = {
    "hip": "hipControl",
    "chest": "chestControl",
    "head": "headControl",
    "rHand": "rHandControl",
    "lHand": "lHandControl",
    "rFoot": "rFootControl",
    "lFoot": "lFootControl",
    "rKnee": "rKneeControl",
    "lKnee": "lKneeControl",
}
MAX_SCENE_ENTRY_BYTES = 200_000_000


def load_archive_scene(archive_path: str | Path, entry: str) -> dict:
    path = Path(archive_path)
    pure_entry = PurePosixPath(entry)
    if pure_entry.is_absolute() or ".." in pure_entry.parts:
        raise ValueError("Scene entry must be a safe relative ZIP path")
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(entry)
        if info.flag_bits & 1:
            raise ValueError("Encrypted scene entries are not supported")
        if info.file_size > MAX_SCENE_ENTRY_BYTES:
            raise ValueError("Scene entry exceeds the configured size limit")
        with archive.open(info) as stream:
            data = json.load(stream)
    if not isinstance(data, dict) or not isinstance(data.get("atoms"), list):
        raise ValueError("Scene JSON has no atoms array")
    return data


def person_storables(scene: dict) -> tuple[dict, dict[str, dict]]:
    people = [atom for atom in scene.get("atoms", []) if atom.get("type") == "Person"]
    if len(people) != 1:
        raise ValueError("Expected exactly one Person atom")
    person = people[0]
    storables = {}
    for storable in person.get("storables", []):
        sid = storable.get("id")
        if not isinstance(sid, str) or sid in storables:
            raise ValueError("Person has a missing or duplicate storable id")
        storables[sid] = storable
    return person, storables


def vec3(value: dict) -> tuple[float, float, float]:
    result = tuple(float(value[axis]) for axis in ("x", "y", "z"))
    if not all(math.isfinite(item) for item in result):
        raise ValueError("Position contains a non-finite value")
    return result


def quat_xyzw(value: dict) -> tuple[float, float, float, float]:
    return quat_normalize(tuple(float(value[axis]) for axis in ("x", "y", "z", "w")))


def quat_conjugate(q: Sequence[float]) -> tuple[float, float, float, float]:
    x, y, z, w = quat_normalize(q)
    return (-x, -y, -z, w)


def quat_multiply(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float, float]:
    ax, ay, az, aw = quat_normalize(a)
    bx, by, bz, bw = quat_normalize(b)
    return quat_normalize((
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ))


def euler_from_quat(q: Sequence[float]) -> dict[str, str]:
    x, y, z, w = quat_normalize(q)
    ex, ey, ez = quat_to_euler_zxy((w, x, y, z))
    return {axis: format_float(value) for axis, value in zip(("x", "y", "z"), (ex, ey, ez))}


def format_float(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError("Cannot serialize a non-finite number")
    if abs(value) < 0.0000000005:
        value = 0.0
    return f"{value:.9g}"


def extract_retargeted_tracks(
    source: dict,
    target: dict,
    start: float,
    end: float,
    *,
    foot_rotation_mode: str = "reference_to_target",
    loop_blend_seconds: float = 0.0,
) -> tuple[dict[str, list[dict]], dict]:
    if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end - start < 0.1:
        raise ValueError("The selected time range is invalid")
    if foot_rotation_mode not in {"reference_to_target", "source"}:
        raise ValueError("Unknown foot rotation mode")
    _, source_storables = person_storables(source)
    _, target_storables = person_storables(target)
    source_tracks = {}
    for name in TRACK_CONTROLLERS:
        sid = name + "Animation"
        steps = source_storables.get(sid, {}).get("steps")
        if not isinstance(steps, list) or len(steps) < 2:
            raise ValueError(f"Missing native animation track: {sid}")
        source_tracks[name] = steps
    reference_times = [float(step["timeStep"]) for step in source_tracks["hip"]]
    if any(not math.isfinite(time) for time in reference_times) or any(
        b <= a for a, b in zip(reference_times, reference_times[1:])
    ):
        raise ValueError("Source animation times must be finite and strictly increasing")
    for name, steps in source_tracks.items():
        times = [float(step["timeStep"]) for step in steps]
        if times != reference_times:
            raise ValueError(f"Track times do not match hipAnimation: {name}")
    indices = [index for index, time in enumerate(reference_times) if start <= time <= end]
    if len(indices) < 2:
        raise ValueError("The selected range has fewer than two source steps")
    first_index, last_index = indices[0], indices[-1]
    first_hip = source_tracks["hip"][first_index]
    target_hip = target_storables.get("hipControl", {}).get("localPosition")
    if not isinstance(target_hip, dict):
        raise ValueError("Target has no hipControl localPosition")
    source_origin = vec3(first_hip["position"])
    target_origin = vec3(target_hip)
    offset = tuple(t - s for s, t in zip(source_origin, target_origin))
    if any(abs(value) > 5.0 for value in offset):
        raise ValueError("Retarget translation exceeds five metres")

    foot_offsets = {}
    if foot_rotation_mode == "reference_to_target":
        for name in ("rFoot", "lFoot"):
            control_id = TRACK_CONTROLLERS[name]
            target_rotation = target_storables.get(control_id, {}).get("localRotation")
            if not isinstance(target_rotation, dict):
                raise ValueError(f"Target has no {control_id} localRotation")
            neutral = quat_from_euler_xyzw(*(float(target_rotation[axis]) for axis in ("x", "y", "z")))
            source_reference = quat_xyzw(source_tracks[name][first_index]["rotation"])
            foot_offsets[name] = quat_multiply(neutral, quat_conjugate(source_reference))

    def retarget_step(
        name: str, step: dict
    ) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        position = tuple(value + delta for value, delta in zip(vec3(step["position"]), offset))
        rotation = quat_xyzw(step["rotation"])
        if name in foot_offsets:
            rotation = quat_multiply(foot_offsets[name], rotation)
        return position, rotation

    def sample_retargeted(
        name: str, time: float
    ) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        right = bisect.bisect_left(reference_times, time)
        if right >= len(reference_times) or reference_times[right] < time - 1e-7:
            raise ValueError("Cannot sample outside the source animation")
        if abs(reference_times[right] - time) < 1e-7:
            return retarget_step(name, source_tracks[name][right])
        if right == 0:
            raise ValueError("Cannot sample before the source animation")
        left = right - 1
        span = reference_times[right] - reference_times[left]
        alpha = (time - reference_times[left]) / span
        p0, q0 = retarget_step(name, source_tracks[name][left])
        p1, q1 = retarget_step(name, source_tracks[name][right])
        if sum(a * b for a, b in zip(q0, q1)) < 0:
            q1 = tuple(-value for value in q1)
        position = tuple(a + (b - a) * alpha for a, b in zip(p0, p1))
        rotation = quat_slerp(q0, q1, alpha)
        return position, rotation

    output = {name: [] for name in TRACK_CONTROLLERS}
    previous = {}
    for index in indices:
        relative_time = reference_times[index] - reference_times[first_index]
        for name in TRACK_CONTROLLERS:
            position, rotation = retarget_step(name, source_tracks[name][index])
            if name in previous and sum(a * b for a, b in zip(previous[name], rotation)) < 0:
                rotation = tuple(-value for value in rotation)
            previous[name] = rotation
            output[name].append({
                "timeStep": format_float(relative_time),
                "positionOn": "true",
                "rotationOn": "true",
                "position": dict(zip(("x", "y", "z"), (format_float(value) for value in position))),
                "rotation": dict(zip(("x", "y", "z", "w"), (format_float(value) for value in rotation))),
            })

    duration = reference_times[last_index] - reference_times[first_index]
    if not math.isfinite(loop_blend_seconds) or loop_blend_seconds < 0 or loop_blend_seconds > duration:
        raise ValueError("Loop blend must be zero or no longer than the selected clip")
    loop_corrections = {}
    if loop_blend_seconds > 0:
        pre_start = reference_times[first_index] - loop_blend_seconds
        if pre_start < reference_times[0] - 1e-7:
            raise ValueError("Loop blend needs more source animation before the selected start")
        for name in TRACK_CONTROLLERS:
            max_position_correction = 0.0
            max_rotation_correction = 0.0
            for output_index, (source_index, step) in enumerate(zip(indices, output[name])):
                relative_time = reference_times[source_index] - reference_times[first_index]
                blend_start = duration - loop_blend_seconds
                if relative_time < blend_start - 1e-7:
                    continue
                alpha = max(0.0, min(1.0, (relative_time - blend_start) / loop_blend_seconds))
                weight = alpha * alpha * (3.0 - 2.0 * alpha)
                current_position = vec3(step["position"])
                current_rotation = quat_xyzw(step["rotation"])
                pre_position, pre_rotation = sample_retargeted(name, reference_times[source_index] - duration)
                if sum(a * b for a, b in zip(current_rotation, pre_rotation)) < 0:
                    pre_rotation = tuple(-value for value in pre_rotation)
                position = tuple(a + (b - a) * weight for a, b in zip(current_position, pre_position))
                rotation = quat_slerp(current_rotation, pre_rotation, weight)
                if output_index == len(indices) - 1:
                    position = vec3(output[name][0]["position"])
                    rotation = quat_xyzw(output[name][0]["rotation"])
                max_position_correction = max(
                    max_position_correction,
                    math.sqrt(sum((a - b) ** 2 for a, b in zip(current_position, position))),
                )
                max_rotation_correction = max(
                    max_rotation_correction,
                    quat_angle_degrees(current_rotation, rotation),
                )
                step["position"] = dict(zip(("x", "y", "z"), (format_float(value) for value in position)))
                step["rotation"] = dict(zip(("x", "y", "z", "w"), (format_float(value) for value in rotation)))
            previous_q = None
            for step in output[name]:
                rotation = quat_xyzw(step["rotation"])
                if previous_q is not None and sum(a * b for a, b in zip(previous_q, rotation)) < 0:
                    rotation = tuple(-value for value in rotation)
                    step["rotation"] = dict(zip(("x", "y", "z", "w"), (format_float(value) for value in rotation)))
                previous_q = rotation
            loop_corrections[name] = {
                "max_position_metres": max_position_correction,
                "max_rotation_degrees": max_rotation_correction,
            }
    report = {
        "requested_range_seconds": [start, end],
        "source_range_seconds": [reference_times[first_index], reference_times[last_index]],
        "duration_seconds": duration,
        "steps_per_track": len(indices),
        "tracks": list(TRACK_CONTROLLERS),
        "translation_xyz": offset,
        "foot_rotation_mode": foot_rotation_mode,
        "loop_blend_seconds": loop_blend_seconds,
        "loop_pre_source_range_seconds": (
            [reference_times[first_index] - loop_blend_seconds, reference_times[first_index]]
            if loop_blend_seconds > 0
            else None
        ),
        "loop_corrections": loop_corrections,
        "loop_endpoints": (
            "identical positions and SO(3) orientations; shortest-path interpolation handles XYZW sign"
            if loop_blend_seconds > 0
            else None
        ),
        "quaternion_hemisphere": "adjacent XYZW dot products are non-negative",
    }
    return output, report


def build_mocap_scene(
    target: dict,
    source: dict,
    start: float,
    end: float,
    *,
    foot_rotation_mode: str = "reference_to_target",
    loop_blend_seconds: float = 0.0,
    timeline_storable_marker: str = "Timeline",
) -> tuple[dict, dict]:
    scene = copy.deepcopy(target)
    tracks, report = extract_retargeted_tracks(
        source,
        target,
        start,
        end,
        foot_rotation_mode=foot_rotation_mode,
        loop_blend_seconds=loop_blend_seconds,
    )
    person, storables = person_storables(scene)
    for name, control_id in TRACK_CONTROLLERS.items():
        first = tracks[name][0]
        control = storables.get(control_id)
        if control is None:
            raise ValueError(f"Target has no {control_id}")
        control["positionState"] = "On"
        control["rotationState"] = "On"
        control["localPosition"] = copy.deepcopy(first["position"])
        control["localRotation"] = euler_from_quat(
            tuple(float(first["rotation"][axis]) for axis in ("x", "y", "z", "w"))
        )
    animation_storables = [{"id": name + "Animation", "steps": steps} for name, steps in tracks.items()]
    insert_at = next(
        (index for index, item in enumerate(person["storables"]) if item.get("id") == "PluginManager"),
        len(person["storables"]),
    )
    person["storables"][insert_at:insert_at] = animation_storables

    disabled_clips = []
    for storable in person["storables"]:
        if timeline_storable_marker not in storable.get("id", ""):
            continue
        for clip in storable.get("Animation", {}).get("Clips", []):
            if clip.get("AutoPlay") != "0":
                disabled_clips.append(clip.get("AnimationName"))
            clip["AutoPlay"] = "0"
    core = next((atom for atom in scene["atoms"] if atom.get("type") == "CoreControl"), None)
    if core is None:
        raise ValueError("Target has no CoreControl atom")
    master = next((item for item in core.get("storables", []) if item.get("id") == "MotionAnimationMaster"), None)
    if master is None:
        raise ValueError("Target has no MotionAnimationMaster")
    duration = format_float(report["duration_seconds"])
    master["autoPlay"] = "false"
    master["loop"] = "true" if loop_blend_seconds > 0 else "false"
    master["stopTimestep"] = duration
    master["recordedLength"] = duration
    master["triggers"] = []
    report.update({
        "auto_play": False,
        "native_loop": loop_blend_seconds > 0,
        "disabled_timeline_autoplay_clips": disabled_clips,
        "third_party_scripts_imported": False,
        "validation": "native tracks, shared times, finite positions, unit quaternions and adjacent hemispheres passed",
    })
    return scene, report
