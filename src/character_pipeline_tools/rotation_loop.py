"""Quaternion loop-closure baking and controller validation helpers.

Quaternions use serialized XYZW component order. Loop closure and controller
serialization checks run offline without connecting to a host application.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

from .pose_transforms import euler_zxy_to_quat

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]


@dataclass(frozen=True)
class PoseControl:
    position: Vec3
    rotation: Quat
    position_on: bool = True
    rotation_on: bool = True


@dataclass(frozen=True)
class RotationTrack:
    keys: tuple[tuple[float, Quat], ...]
    long_arc_segments: tuple[int, ...]
    max_step_degrees: float


def quat_norm(q: Sequence[float]) -> float:
    return math.sqrt(sum(v * v for v in q))


def quat_normalize(q: Sequence[float]) -> Quat:
    if len(q) != 4:
        raise ValueError("Quaternion must have four XYZW components")
    norm = quat_norm(q)
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError("Quaternion must be finite and non-zero")
    return tuple(float(v) / norm for v in q)  # type: ignore[return-value]


def quat_dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def quat_neg(q: Sequence[float]) -> Quat:
    return tuple(-v for v in q)  # type: ignore[return-value]


def quat_angle_degrees(a: Sequence[float], b: Sequence[float], *, shortest: bool = True) -> float:
    qa = quat_normalize(a)
    qb = quat_normalize(b)
    dot = quat_dot(qa, qb)
    if shortest:
        dot = abs(dot)
    return math.degrees(2.0 * math.acos(max(-1.0, min(1.0, dot))))


def quat_slerp(a: Sequence[float], b: Sequence[float], t: float) -> Quat:
    """Interpolate without implicitly changing the supplied hemisphere."""
    qa = quat_normalize(a)
    qb = quat_normalize(b)
    dot = max(-1.0, min(1.0, quat_dot(qa, qb)))
    if dot > 0.999999:
        return quat_normalize(tuple(x + (y - x) * t for x, y in zip(qa, qb)))
    theta = math.acos(dot)
    sin_theta = math.sin(theta)
    if abs(sin_theta) < 1e-12:
        raise ValueError("Antipodal endpoints need an intermediate quaternion")
    scale_a = math.sin((1.0 - t) * theta) / sin_theta
    scale_b = math.sin(t * theta) / sin_theta
    return quat_normalize(tuple(scale_a * x + scale_b * y for x, y in zip(qa, qb)))


def quat_from_euler_xyzw(x_deg: float, y_deg: float, z_deg: float) -> Quat:
    w, x, y, z = euler_zxy_to_quat(x_deg, y_deg, z_deg)
    return quat_normalize((x, y, z, w))


def _validate_key_inputs(times: Sequence[float], values: Sequence[object]) -> None:
    if len(times) != len(values) or len(times) < 2:
        raise ValueError("Times and values must have the same length of at least two")
    if any(not math.isfinite(t) for t in times):
        raise ValueError("Key times must be finite")
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Key times must be strictly increasing")


def sample_closed_rotations(
    times: Sequence[float],
    rotations: Sequence[Sequence[float]],
    *,
    max_step_degrees: float = 30.0,
) -> RotationTrack:
    """Bake a closed quaternion path with exact XYZW endpoints and safe edges.

    A closed SO(3) path can lift to -q0 when each segment uses its shortest arc.
    In that case one segment must use the complementary long arc; choosing the
    largest shortest segment minimizes that detour. Dense keys make the choice
    explicit instead of hiding a hemisphere jump in component curves.
    """
    _validate_key_inputs(times, rotations)
    if not 1.0 <= max_step_degrees <= 90.0:
        raise ValueError("max_step_degrees must be between 1 and 90")
    quats = [quat_normalize(q) for q in rotations]
    if abs(quat_dot(quats[0], quats[-1])) < 1.0 - 1e-7:
        raise ValueError("First and last rotations must represent the same orientation")
    quats[-1] = quats[0]

    segment_dots = [quat_dot(a, b) for a, b in zip(quats, quats[1:])]
    needs_long_arc = math.prod(1 if dot >= 0.0 else -1 for dot in segment_dots) < 0
    long_arc_segments: tuple[int, ...] = ()
    if needs_long_arc:
        shortest_angles = [quat_angle_degrees(a, b) for a, b in zip(quats, quats[1:])]
        long_arc_segments = (max(range(len(shortest_angles)), key=shortest_angles.__getitem__),)

    oriented = [quats[0]]
    for index, original in enumerate(quats[1:]):
        target = original
        dot = quat_dot(oriented[-1], target)
        if index in long_arc_segments:
            if dot > 0.0:
                target = quat_neg(target)
        elif dot < 0.0:
            target = quat_neg(target)
        oriented.append(target)

    if quat_norm(tuple(a - b for a, b in zip(oriented[0], oriented[-1]))) > 1e-7:
        raise AssertionError("Closed path orientation did not return to the exact first quaternion")

    keys: list[tuple[float, Quat]] = []
    actual_max_step = 0.0
    for index, (a, b) in enumerate(zip(oriented, oriented[1:])):
        angle = quat_angle_degrees(a, b, shortest=False)
        steps = max(1, math.ceil(angle / max_step_degrees))
        actual_max_step = max(actual_max_step, angle / steps)
        for step in range(steps):
            u = step / steps
            t = times[index] + (times[index + 1] - times[index]) * u
            keys.append((t, a if step == 0 else quat_slerp(a, b, u)))
    keys.append((times[-1], quats[0]))
    track = RotationTrack(tuple(keys), long_arc_segments, actual_max_step)
    validate_closed_rotation_track(track.keys, max_step_degrees=max_step_degrees + 1e-6)
    return track


def validate_closed_rotation_track(
    keys: Iterable[tuple[float, Sequence[float]]],
    *,
    max_step_degrees: float = 30.0,
) -> None:
    items = list(keys)
    if len(items) < 2:
        raise ValueError("Rotation track needs at least two keys")
    times = [item[0] for item in items]
    _validate_key_inputs(times, [item[1] for item in items])
    quats = [quat_normalize(item[1]) for item in items]
    if quats[0] != quats[-1]:
        raise ValueError("Loop endpoints must have identical serialized XYZW components")
    for a, b in zip(quats, quats[1:]):
        if quat_dot(a, b) < -1e-8:
            raise ValueError("Adjacent rotation keys cross quaternion hemispheres")
        if quat_angle_degrees(a, b, shortest=False) > max_step_degrees + 1e-6:
            raise ValueError("Adjacent rotation keys exceed the configured angular step")


def load_pose_controls(path: str | Path) -> dict[str, PoseControl]:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    storables = data.get("storables")
    if storables is None:
        actor = next((atom for atom in data.get("atoms", []) if atom.get("type") == "Person"), None)
        if actor is None:
            raise ValueError("Pose JSON has neither top-level storables nor a Person atom")
        storables = actor.get("storables", [])
    controls: dict[str, PoseControl] = {}
    for storable in storables:
        cid = storable.get("id")
        pos = storable.get("localPosition") or storable.get("position")
        rot = storable.get("localRotation") or storable.get("rotation")
        if not cid or not isinstance(pos, dict) or not isinstance(rot, dict):
            continue
        controls[cid] = PoseControl(
            position=(float(pos["x"]), float(pos["y"]), float(pos["z"])),
            rotation=quat_from_euler_xyzw(float(rot["x"]), float(rot["y"]), float(rot["z"])),
            position_on=storable.get("positionState", "On") == "On",
            rotation_on=storable.get("rotationState", "On") == "On",
        )
    return controls


def retarget_control(source: PoseControl, neutral: PoseControl) -> PoseControl:
    """Explicit full-On retarget: disabled source channels inherit neutral reference."""
    return PoseControl(
        position=source.position if source.position_on else neutral.position,
        rotation=source.rotation if source.rotation_on else neutral.rotation,
        position_on=True,
        rotation_on=True,
    )


def validate_controller_serialization(
    controller: dict,
    *,
    max_step_degrees: float = 30.0,
    required_curve_type: int | None = None,
) -> None:
    """Validate one serialized timeline controller, including its loop edge."""
    position_channels = ["X", "Y", "Z"]
    rotation_channels = ["RotX", "RotY", "RotZ", "RotW"]
    channels = position_channels + rotation_channels
    for channel in channels:
        keys = controller.get(channel)
        if not isinstance(keys, list) or len(keys) < 2:
            raise ValueError(f"{controller.get('Controller')} {channel} needs at least two keys")
        if required_curve_type is not None and any(int(key["c"]) != required_curve_type for key in keys):
            raise ValueError(f"{controller.get('Controller')} {channel} has an unexpected curve type")
    reference_times = [float(key["t"]) for key in controller["X"]]
    _validate_key_inputs(reference_times, reference_times)
    for channel in channels[1:]:
        times = [float(key["t"]) for key in controller[channel]]
        if times != reference_times:
            raise ValueError(f"{controller.get('Controller')} {channel} times differ across components")
    for channel in channels:
        keys = controller[channel]
        if float(keys[0]["v"]) != float(keys[-1]["v"]):
            raise ValueError(f"{controller.get('Controller')} {channel} loop values are not identical")
    rotation_keys = [
        (
            float(controller["RotX"][index]["t"]),
            tuple(float(controller[channel][index]["v"]) for channel in rotation_channels),
        )
        for index in range(len(reference_times))
    ]
    validate_closed_rotation_track(rotation_keys, max_step_degrees=max_step_degrees)


def smoothstep(u: float) -> float:
    if not 0.0 <= u <= 1.0:
        raise ValueError("smoothstep input must be in [0, 1]")
    return u * u * (3.0 - 2.0 * u)


def sample_position_segment(a: Sequence[float], b: Sequence[float], u: float) -> Vec3:
    if len(a) != 3 or len(b) != 3:
        raise ValueError("Positions must be XYZ vectors")
    eased = smoothstep(u)
    return tuple(x + (y - x) * eased for x, y in zip(a, b))  # type: ignore[return-value]
