"""Build a multi-segment cyclic motion playlist on a shared timeline.

Layout of the single timeline (all tracks share identical timestamps):

    [P1][T12][P2][T23] ... [PN][TN1]   -> native loop back to 0 (== P1 start)

* Each pose segment ``Pk`` is a loop-closed slice of the source mocap: its last
  frame matches its first frame, so a controller can loop a single segment by
  seeking from ``Pk.end`` back to ``Pk.start`` without a discontinuity.
* Each transition ``Tk`` starts at ``Pk``'s loop pose and ends at ``P(k+1)``'s
  first pose, allowing a runtime playlist controller to route between segments
  through transitions without replaying skipped segments.
* Each segment is yaw-aligned to the reference (first) segment's mean facing
  and recentered on the target hip XZ, with one global vertical offset so floor
  contact stays consistent across segments.
"""

from __future__ import annotations

import bisect
import copy
import math
from dataclasses import dataclass
from typing import Sequence

from .mocap_retarget import (
    TRACK_CONTROLLERS,
    euler_from_quat,
    format_float,
    person_storables,
    quat_conjugate,
    quat_multiply,
    quat_xyzw,
    vec3,
)
from .rotation_loop import quat_angle_degrees, quat_normalize, quat_slerp

FOOT_TRACKS = ("rFoot", "lFoot")

DEFAULT_THIGH_LENGTH = 0.480
DEFAULT_SHIN_LENGTH = 0.469
DEFAULT_KNEE_RETROFIT_SPECS: tuple[tuple[str, str, tuple[float, float, float]], ...] = (
    ("rKnee", "rFoot", (+0.088, -0.046, -0.008)),
    ("lKnee", "lFoot", (-0.088, -0.046, -0.008)),
)

NON_ANIMATED_IK_CONTROLS: tuple[str, ...] = (
    "lowerTorsoControl",
    "abdomenControl",
    "abdomen2Control",
    "neckControl",
    "rThighControl",
    "lThighControl",
    "rShoulderControl",
    "lShoulderControl",
    "rArmControl",
    "lArmControl",
    "rElbowControl",
    "lElbowControl",
)


@dataclass(frozen=True)
class PoseSpec:
    key: str
    label: str
    start: float
    end: float
    loop_blend: float


@dataclass
class SourceTracks:
    times: list[float]
    steps: dict[str, list[tuple[tuple[float, float, float], tuple[float, float, float, float]]]]

    def sample(self, name: str, time: float):
        times = self.times
        if time < times[0] - 1e-7 or time > times[-1] + 1e-7:
            raise ValueError(f"Cannot sample {name} outside the source animation at {time}")
        right = bisect.bisect_left(times, time)
        if right < len(times) and abs(times[right] - time) < 1e-7:
            return self.steps[name][right]
        if right == 0:
            return self.steps[name][0]
        if right >= len(times):
            return self.steps[name][-1]
        left = right - 1
        alpha = (time - times[left]) / (times[right] - times[left])
        p0, q0 = self.steps[name][left]
        p1, q1 = self.steps[name][right]
        if dot(q0, q1) < 0:
            q1 = neg(q1)
        return lerp3(p0, p1, alpha), quat_slerp(q0, q1, alpha)


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def neg(q: Sequence[float]) -> tuple[float, ...]:
    return tuple(-v for v in q)


def lerp3(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def quat_from_yaw(degrees: float) -> tuple[float, float, float, float]:
    half = math.radians(degrees) / 2.0
    return (0.0, math.sin(half), 0.0, math.cos(half))


def yaw_twist_degrees(q: Sequence[float]) -> float:
    """Swing-twist decomposition about world +Y; independent of local axes."""
    x, y, z, w = quat_normalize(q)
    if abs(y) < 1e-12 and abs(w) < 1e-12:
        return 0.0
    angle = math.degrees(2.0 * math.atan2(y, w))
    return (angle + 180.0) % 360.0 - 180.0


def rotate_y(p: Sequence[float], degrees: float) -> tuple[float, float, float]:
    r = math.radians(degrees)
    c, s = math.cos(r), math.sin(r)
    x, y, z = p
    return (c * x + s * z, y, -s * x + c * z)


def circular_mean_degrees(values: Sequence[float]) -> float:
    sx = sum(math.cos(math.radians(v)) for v in values)
    sy = sum(math.sin(math.radians(v)) for v in values)
    if abs(sx) < 1e-12 and abs(sy) < 1e-12:
        raise ValueError("Facing is undefined (opposing yaws cancel)")
    return math.degrees(math.atan2(sy, sx))


def wrap_degrees(value: float) -> float:
    return (value + 180.0) % 360.0 - 180.0


def swing_only_y(q: Sequence[float]) -> tuple[float, float, float, float]:
    """Strip world +Y yaw twist so only pitch/roll swing remains."""
    return quat_multiply(quat_from_yaw(-yaw_twist_degrees(q)), q)


def rotate_vec_by_quat(v: Sequence[float], q: Sequence[float]) -> tuple[float, float, float]:
    qx, qy, qz, qw = q
    vx, vy, vz = v
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


def unit_vec(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    d = math.sqrt(dx * dx + dy * dy + dz * dz)
    return (dx / d, dy / d, dz / d) if d > 1e-9 else (0.0, -1.0, 0.0)


def swing_quat(u0: Sequence[float], u1: Sequence[float]) -> tuple[float, float, float, float]:
    cx = u0[1] * u1[2] - u0[2] * u1[1]
    cy = u0[2] * u1[0] - u0[0] * u1[2]
    cz = u0[0] * u1[1] - u0[1] * u1[0]
    w = 1.0 + (u0[0] * u1[0] + u0[1] * u1[1] + u0[2] * u1[2])
    if w < 1e-6:
        return (0.0, 0.0, 0.0, 1.0)
    return quat_normalize((cx, cy, cz, w))


def project_knee(
    thigh_root: Sequence[float],
    foot: Sequence[float],
    knee_src: Sequence[float],
    l_thigh: float = DEFAULT_THIGH_LENGTH,
    l_shin: float = DEFAULT_SHIN_LENGTH,
) -> tuple[float, float, float]:
    """Project a knee target onto the analytical 2-bone IK circle in the source pole plane."""
    dx, dy, dz = foot[0] - thigh_root[0], foot[1] - thigh_root[1], foot[2] - thigh_root[2]
    d = math.sqrt(dx * dx + dy * dy + dz * dz)
    if d < 1e-6:
        return tuple(knee_src)
    ux, uy, uz = dx / d, dy / d, dz / d
    d_clamped = max(abs(l_thigh - l_shin) + 0.02, min(l_thigh + l_shin - 0.005, d))
    a = (l_thigh * l_thigh - l_shin * l_shin + d_clamped * d_clamped) / (2.0 * d_clamped)
    h = math.sqrt(max(0.0, l_thigh * l_thigh - a * a))
    kx, ky, kz = knee_src[0] - thigh_root[0], knee_src[1] - thigh_root[1], knee_src[2] - thigh_root[2]
    proj = kx * ux + ky * uy + kz * uz
    px, py, pz = kx - proj * ux, ky - proj * uy, kz - proj * uz
    plen = math.sqrt(px * px + py * py + pz * pz)
    if plen < 1e-6:
        return tuple(knee_src)
    nx, ny, nz = px / plen, py / plen, pz / plen
    a_real = a * (d / d_clamped)
    return (
        thigh_root[0] + a_real * ux + h * nx,
        thigh_root[1] + a_real * uy + h * ny,
        thigh_root[2] + a_real * uz + h * nz,
    )


def load_source_tracks(source_scene: dict) -> SourceTracks:
    _, storables = person_storables(source_scene)
    raw = {}
    for name in TRACK_CONTROLLERS:
        steps = storables.get(name + "Animation", {}).get("steps")
        if not isinstance(steps, list) or len(steps) < 2:
            raise ValueError(f"Missing native animation track: {name}Animation")
        raw[name] = steps
    times = [float(s["timeStep"]) for s in raw["hip"]]
    if any(not math.isfinite(t) for t in times) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Source animation times must be finite and strictly increasing")
    parsed = {}
    for name, steps in raw.items():
        if [float(s["timeStep"]) for s in steps] != times:
            raise ValueError(f"Track times do not match hipAnimation: {name}")
        parsed[name] = [(vec3(s["position"]), quat_xyzw(s["rotation"])) for s in steps]
    return SourceTracks(times, parsed)


class SegmentTransform:
    """Source -> target mapping for one pose segment."""

    def __init__(
        self,
        pivot,
        target_origin,
        yaw_degrees,
        foot_local_correction,
        *,
        retouch_knees: bool = False,
        forefoot_ground_lift: float = 0.0,
        l_thigh: float = DEFAULT_THIGH_LENGTH,
        l_shin: float = DEFAULT_SHIN_LENGTH,
        knee_retrofit_specs: Sequence[tuple[str, str, tuple[float, float, float]]] = DEFAULT_KNEE_RETROFIT_SPECS,
    ):
        self.pivot = pivot
        self.target_origin = target_origin
        self.yaw = yaw_degrees
        self.yaw_q = quat_from_yaw(yaw_degrees)
        self.foot = foot_local_correction
        self.retouch_knees = retouch_knees
        self.forefoot_ground_lift = forefoot_ground_lift
        self.l_thigh = l_thigh
        self.l_shin = l_shin
        self.knee_retrofit_specs = tuple(knee_retrofit_specs)

    def apply(self, name, position, rotation):
        rel = tuple(a - b for a, b in zip(position, self.pivot))
        out_p = tuple(a + b for a, b in zip(rotate_y(rel, self.yaw), self.target_origin))
        out_q = quat_multiply(self.yaw_q, rotation)
        if name in self.foot:
            out_q = quat_multiply(out_q, self.foot[name])
        return out_p, out_q

    def retouch_frame(self, frame: dict) -> dict:
        if self.forefoot_ground_lift > 0.0:
            for foot_name in FOOT_TRACKS:
                fp, fq = frame[foot_name]
                rx = wrap_degrees(float(euler_from_quat(fq)["x"]))
                if rx > 3.0:
                    excess = rx - 3.0
                    rx_new = 3.0 + 0.45 * excess
                    delta_rad = math.radians(rx_new - rx)
                    qx = (math.sin(0.5 * delta_rad), 0.0, 0.0, math.cos(0.5 * delta_rad))
                    fq = quat_multiply(fq, qx)
                    fp = (fp[0], fp[1] + self.forefoot_ground_lift * math.sin(math.radians(excess)), fp[2])
                    frame[foot_name] = (fp, fq)
        if not self.retouch_knees:
            return frame
        hp, hq = frame["hip"]
        for knee_name, foot_name, hip_offset in self.knee_retrofit_specs:
            root = tuple(a + b for a, b in zip(hp, rotate_vec_by_quat(hip_offset, hq)))
            fp = frame[foot_name][0]
            kp_old, kq_old = frame[knee_name]
            kp_new = project_knee(root, fp, kp_old, l_thigh=self.l_thigh, l_shin=self.l_shin)
            dq = swing_quat(unit_vec(kp_old, fp), unit_vec(kp_new, fp))
            frame[knee_name] = (kp_new, quat_multiply(dq, kq_old))
        return frame


def segment_mean_yaw(src: SourceTracks, spec: PoseSpec) -> float:
    if "chest" in src.steps and "head" in src.steps:
        yaws = []
        for t, (_, qc), (_, qh) in zip(src.times, src.steps["chest"], src.steps["head"]):
            if spec.start <= t <= spec.end:
                yaws.append(yaw_twist_degrees(qc))
                yaws.append(yaw_twist_degrees(qh))
    else:
        yaws = [
            yaw_twist_degrees(q)
            for t, (_, q) in zip(src.times, src.steps["hip"])
            if spec.start <= t <= spec.end
        ]
    if not yaws:
        raise ValueError(f"Segment {spec.key} has no source steps")
    return circular_mean_degrees(yaws)


def build_transforms(
    src: SourceTracks,
    specs: Sequence[PoseSpec],
    target_hip,
    foot_local_correction,
    *,
    retouch_knees: bool = False,
    forefoot_ground_lift: float = 0.0,
    forefoot_ground_keys: Sequence[str] | None = None,
    l_thigh: float = DEFAULT_THIGH_LENGTH,
    l_shin: float = DEFAULT_SHIN_LENGTH,
):
    """Reference segment = specs[0]: yaw 0, its first hip lands on target_hip."""
    ref = specs[0]
    ref_hip_y = src.sample("hip", ref.start)[0][1]
    ref_yaw = segment_mean_yaw(src, ref)
    lift_keys = None if forefoot_ground_keys is None else set(forefoot_ground_keys)
    transforms = {}
    for spec in specs:
        hip0 = src.sample("hip", spec.start)[0]
        pivot = (hip0[0], ref_hip_y, hip0[2])
        delta = 0.0 if spec is ref else wrap_degrees(ref_yaw - segment_mean_yaw(src, spec))
        seg_lift = forefoot_ground_lift if (lift_keys is None or spec.key in lift_keys) else 0.0
        transforms[spec.key] = SegmentTransform(
            pivot,
            tuple(target_hip),
            delta,
            foot_local_correction,
            retouch_knees=retouch_knees,
            forefoot_ground_lift=seg_lift,
            l_thigh=l_thigh,
            l_shin=l_shin,
        )
    return transforms


def _frame(src, transform, time):
    frame = {name: transform.apply(name, *src.sample(name, time)) for name in TRACK_CONTROLLERS}
    return transform.retouch_frame(frame)


def build_segment_frames(src: SourceTracks, spec: PoseSpec, transform: SegmentTransform):
    """Return [(relative_time, {track: (p, q)})], loop-closed (last == first)."""
    if spec.end - spec.start < 1.0:
        raise ValueError(f"Segment {spec.key} is shorter than one second")
    if not 0 < spec.loop_blend <= (spec.end - spec.start) / 2:
        raise ValueError(f"Segment {spec.key} loop blend must be in (0, duration/2]")
    if spec.start - spec.loop_blend < src.times[0]:
        raise ValueError(f"Segment {spec.key} needs pre-roll before its start")
    times = [t for t in src.times if spec.start <= t <= spec.end]
    if times[0] > spec.start + 1e-7:
        times.insert(0, spec.start)
    duration = times[-1] - times[0]
    blend_start = duration - spec.loop_blend
    frames = []
    blender = ContinuousBlender()
    for t in times:
        rel = t - times[0]
        frame = _frame(src, transform, t)
        if rel >= blend_start - 1e-9:
            w = smoothstep((rel - blend_start) / spec.loop_blend)
            pre = _frame(src, transform, t - duration)
            frame = {n: blender.blend(n, frame[n], pre[n], w) for n in TRACK_CONTROLLERS}
        frames.append((rel, frame))
    frames[-1] = (frames[-1][0], dict(frames[0][1]))
    return frames


def blend_pose(a, b, w):
    (pa, qa), (pb, qb) = a, b
    if dot(qa, qb) < 0:
        qb = neg(qb)
    return lerp3(pa, pb, w), quat_slerp(qa, qb, w)


class ContinuousBlender:
    """Blend two pose streams without hemisphere flips mid-blend.

    Choosing the quaternion sign per frame (shortest path) makes the result
    jump by up to 180 degrees when the two streams drift apart. Instead each
    stream is kept hemisphere-continuous over time and the relative sign is
    fixed once, at the first blended frame.
    """

    def __init__(self):
        self.prev_a = {}
        self.prev_b = {}

    def _continuous(self, store, name, q):
        prev = store.get(name)
        if prev is not None and dot(prev, q) < 0:
            q = neg(q)
        store[name] = q
        return q

    def blend(self, name, a, b, w):
        (pa, qa), (pb, qb) = a, b
        qa = self._continuous(self.prev_a, name, qa)
        if name not in self.prev_b and dot(qa, qb) < 0:
            qb = neg(qb)
        qb = self._continuous(self.prev_b, name, qb)
        return lerp3(pa, pb, w), quat_slerp_unchecked(qa, qb, w)


def quat_slerp_unchecked(a, b, t):
    """Slerp along the arc from a to b exactly as given (no sign flipping)."""
    d = max(-1.0, min(1.0, dot(a, b)))
    if d > 0.9995:
        return quat_normalize(tuple(x + (y - x) * t for x, y in zip(a, b)))
    theta = math.acos(d)
    s = math.sin(theta)
    if abs(s) < 1e-9:
        return quat_normalize(tuple(x + (y - x) * t for x, y in zip(a, b)))
    wa = math.sin((1 - t) * theta) / s
    wb = math.sin(t * theta) / s
    return quat_normalize(tuple(wa * x + wb * y for x, y in zip(a, b)))


def transition_duration(from_frames, to_frames, *, base=1.6, per_metre=2.6, minimum=1.6, maximum=3.4):
    hip_a = from_frames[0][1]["hip"][0]
    hip_b = to_frames[0][1]["hip"][0]
    return max(minimum, min(maximum, base + per_metre * abs(hip_a[1] - hip_b[1])))


def build_transition_frames(src, spec_a, tr_a, spec_b, tr_b, start_a_pose, start_b_pose, duration, step):
    """Crossfade A's natural continuation (from its start) into B's real lead-in.

    Returns frames at relative times (step, ..., duration]; the final frame is
    exactly B's first pose. Relative time 0 (== A's loop pose) is not emitted.
    """
    if duration <= step:
        raise ValueError("Transition must be longer than one step")
    if spec_b.start - duration < src.times[0]:
        raise ValueError(f"Segment {spec_b.key} needs {duration:.2f}s of lead-in")
    count = max(2, int(round(duration / step)))
    frames = []
    blender = ContinuousBlender()
    for i in range(1, count + 1):
        u = duration * i / count
        w = smoothstep(u / duration)
        a_time = min(spec_a.start + u, src.times[-1])
        a = _frame(src, tr_a, a_time)
        b = _frame(src, tr_b, spec_b.start - duration + u)
        frames.append((u, {n: blender.blend(n, a[n], b[n], w) for n in TRACK_CONTROLLERS}))
    frames[-1] = (duration, dict(start_b_pose))
    return frames


def assemble_playlist(src, specs, transforms, *, transition_step=1 / 45):
    seg_frames = {s.key: build_segment_frames(src, s, transforms[s.key]) for s in specs}
    timeline = []  # (abs_time, frame)
    windows = []
    clock = 0.0
    transitions = []
    for index, spec in enumerate(specs):
        frames = seg_frames[spec.key]
        seg_start = clock
        for rel, frame in frames:
            if timeline and rel == 0.0:
                continue  # first frame equals the previous transition's last frame
            timeline.append((seg_start + rel, frame))
        seg_end = seg_start + frames[-1][0]
        windows.append({
            "key": spec.key,
            "label": spec.label,
            "start": seg_start,
            "end": seg_end,
            "source": [spec.start, spec.end],
            "yaw_alignment_degrees": transforms[spec.key].yaw,
        })
        nxt = specs[(index + 1) % len(specs)]
        duration = transition_duration(frames, seg_frames[nxt.key])
        t_frames = build_transition_frames(
            src,
            spec,
            transforms[spec.key],
            nxt,
            transforms[nxt.key],
            frames[0][1],
            seg_frames[nxt.key][0][1],
            duration,
            transition_step,
        )
        for rel, frame in t_frames:
            timeline.append((seg_end + rel, frame))
        transitions.append({"from": spec.key, "to": nxt.key, "start": seg_end, "end": seg_end + duration})
        clock = seg_end + duration
    return timeline, windows, transitions


def timeline_to_tracks(timeline):
    tracks = {n: [] for n in TRACK_CONTROLLERS}
    previous = {}
    for t, frame in timeline:
        for n in TRACK_CONTROLLERS:
            p, q = frame[n]
            if n in previous and dot(previous[n], q) < 0:
                q = neg(q)
            previous[n] = q
            tracks[n].append({
                "timeStep": format_float(t),
                "positionOn": "true",
                "rotationOn": "true",
                "position": dict(zip("xyz", (format_float(v) for v in p))),
                "rotation": dict(zip("xyzw", (format_float(v) for v in q))),
            })
    return tracks


def validate_playlist(timeline, windows, transitions, *, max_step_metres=0.08, max_step_degrees=25.0):
    """Structural checks; returns a metrics dict. Raises on hard failures."""
    times = [t for t, _ in timeline]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Timeline times must be strictly increasing")
    by_time = {round(t, 9): f for t, f in timeline}

    def pose_at(t):
        return by_time[round(t, 9)]

    seam = {}
    for w in windows:
        a, b = pose_at(w["start"]), pose_at(w["end"])
        err_p = max(math.dist(a[n][0], b[n][0]) for n in TRACK_CONTROLLERS)
        err_q = max(quat_angle_degrees(a[n][1], b[n][1]) for n in TRACK_CONTROLLERS)
        if err_p > 1e-6 or err_q > 1e-4:
            raise ValueError(f"Segment {w['key']} is not loop-closed ({err_p}, {err_q})")
        seam[w["key"]] = {"position_error": err_p, "rotation_error_degrees": err_q}
    if math.dist(timeline[0][1]["hip"][0], timeline[-1][1]["hip"][0]) > 1e-6:
        raise ValueError("Timeline end must equal timeline start for the native loop")
    worst = {"position_metres": 0.0, "rotation_degrees": 0.0, "at": None, "rotation_at": None}
    for (t0, f0), (t1, f1) in zip(timeline, timeline[1:]):
        for n in TRACK_CONTROLLERS:
            dp = math.dist(f0[n][0], f1[n][0])
            dq = quat_angle_degrees(f0[n][1], f1[n][1])
            if dp > worst["position_metres"]:
                worst.update(position_metres=dp, at=[t0, n])
            if dq > worst["rotation_degrees"]:
                worst.update(rotation_degrees=dq, rotation_at=[t0, n])
    if worst["position_metres"] > max_step_metres or worst["rotation_degrees"] > max_step_degrees:
        raise ValueError(f"Per-step jump too large: {worst}")
    for n, q in timeline[0][1].items():
        if abs(math.sqrt(dot(q[1], q[1])) - 1.0) > 1e-6:
            raise ValueError("Non-unit quaternion")
    return {
        "seams": seam,
        "max_adjacent_step": worst,
        "steps_per_track": len(timeline),
        "duration_seconds": times[-1],
    }


def segments_string(windows) -> str:
    """Compact table for a runtime playlist controller: key|label|start|end;..."""
    return ";".join(f"{w['key']}|{w['label']}|{w['start']:.6f}|{w['end']:.6f}" for w in windows)


def apply_playlist_to_scene(
    scene: dict,
    tracks: dict,
    duration: float,
    *,
    non_animated_controls: Sequence[str] = NON_ANIMATED_IK_CONTROLS,
) -> dict:
    out = copy.deepcopy(scene)
    _, storables = person_storables(out)
    for name, control_id in TRACK_CONTROLLERS.items():
        first = tracks[name][0]
        anim = storables.get(name + "Animation")
        if anim is None:
            raise ValueError(f"Baseline has no {name}Animation storable")
        anim["steps"] = tracks[name]
        control = storables.get(control_id)
        if control is None:
            raise ValueError(f"Baseline has no {control_id}")
        control["positionState"] = "On"
        control["rotationState"] = "On"
        control["localPosition"] = copy.deepcopy(first["position"])
        control["localRotation"] = euler_from_quat(tuple(float(first["rotation"][a]) for a in "xyzw"))
    for cid in non_animated_controls:
        ctrl = storables.get(cid)
        if ctrl is not None:
            ctrl["positionState"] = "Off"
            ctrl["rotationState"] = "Off"
    core = next((a for a in out["atoms"] if a.get("type") == "CoreControl"), None)
    master = next((s for s in (core or {}).get("storables", []) if s.get("id") == "MotionAnimationMaster"), None)
    if master is None:
        raise ValueError("Baseline has no MotionAnimationMaster")
    master["stopTimestep"] = format_float(duration)
    master["recordedLength"] = format_float(duration)
    master["autoPlay"] = "true"
    master["loop"] = "true"
    return out


def foot_local_corrections_from_reference(src: SourceTracks, reference_time: float, reference_scene: dict):
    """Derive local foot corrections C with q_ref_target == q_src_ref * C.

    ``reference_scene`` is a scene whose foot tracks start at ``reference_time``
    of the same source; C reproduces those first rotations.
    """
    _, storables = person_storables(reference_scene)
    out = {}
    for name in FOOT_TRACKS:
        steps = storables.get(name + "Animation", {}).get("steps")
        if not steps:
            raise ValueError(f"Reference has no {name}Animation")
        target_q = swing_only_y(quat_xyzw(steps[0]["rotation"]))
        src_q = swing_only_y(src.sample(name, reference_time)[1])
        out[name] = quat_multiply(quat_conjugate(src_q), target_q)
    return out
