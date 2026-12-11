"""Clean JSON/ZIP pose presets down to rig controller transforms.

Strips morphs, attachments, materials, plugins, and physics spring/joint
overrides from pose JSON files (on disk or inside ZIP archives), and supports
rigid world-Y yaw rotation and floor-space position calibration using Unity
intrinsic ZXY Euler / quaternion conventions.
"""

from __future__ import annotations

import argparse
import json
import math
import zipfile
from pathlib import Path
from typing import Any, Sequence

DEFAULT_CONTROL_IDS: tuple[str, ...] = (
    "hipControl",
    "lowerTorsoControl",
    "chestControl",
    "headControl",
    "rHandControl",
    "lHandControl",
    "rFootControl",
    "lFootControl",
    "neckControl",
    "eyeTargetControl",
    "rElbowControl",
    "lElbowControl",
    "rKneeControl",
    "lKneeControl",
    "rToeControl",
    "lToeControl",
    "abdomenControl",
    "abdomen2Control",
    "rThighControl",
    "lThighControl",
    "rArmControl",
    "lArmControl",
    "rShoulderControl",
    "lShoulderControl",
)
DEFAULT_CONTROL_ID_SET = frozenset(DEFAULT_CONTROL_IDS)


def _fmt_float(val: float) -> str:
    return f"{val:.7g}"


def _quat_mul(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def euler_zxy_to_quat(x_deg: float, y_deg: float, z_deg: float) -> tuple[float, float, float, float]:
    """Convert Unity intrinsic ZXY Euler angles (degrees) to unit quaternion (w, x, y, z)."""
    hx = math.radians(x_deg) * 0.5
    hy = math.radians(y_deg) * 0.5
    hz = math.radians(z_deg) * 0.5
    qx = (math.cos(hx), math.sin(hx), 0.0, 0.0)
    qy = (math.cos(hy), 0.0, math.sin(hy), 0.0)
    qz = (math.cos(hz), 0.0, 0.0, math.sin(hz))
    # Unity applies Z, then X, then Y in local frame => q = qy * qx * qz
    return _quat_mul(_quat_mul(qy, qx), qz)


def quat_to_euler_zxy(q: tuple[float, float, float, float]) -> tuple[float, float, float]:
    """Convert unit quaternion (w, x, y, z) to Unity intrinsic ZXY Euler degrees (x, y, z)."""
    w, x, y, z = q
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm > 0.0:
        w, x, y, z = w / norm, x / norm, y / norm, z / norm

    # Rotation matrix column entries for ZXY extraction
    sin_x = max(-1.0, min(1.0, 2.0 * (w * x - y * z)))
    x_rad = math.asin(sin_x)
    cos_x = math.cos(x_rad)

    if abs(cos_x) > 1e-6:
        y_rad = math.atan2(2.0 * (w * y + x * z), 1.0 - 2.0 * (x * x + y * y))
        z_rad = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (x * x + z * z))
    else:
        y_rad = math.atan2(2.0 * (w * y - x * z), 1.0 - 2.0 * (y * y + z * z))
        z_rad = 0.0

    return (
        math.degrees(x_rad) % 360.0,
        math.degrees(y_rad) % 360.0,
        math.degrees(z_rad) % 360.0,
    )


def load_pose_data(source: str | Path, inner_entry: str | None = None) -> dict[str, Any]:
    """Load raw JSON dict from a pose file on disk or inside a ZIP archive."""
    src_path = Path(source)
    if inner_entry is not None or zipfile.is_zipfile(src_path):
        if not inner_entry:
            raise ValueError("inner_entry is required when reading from a ZIP archive")
        with zipfile.ZipFile(src_path, "r") as zf:
            matches = [n for n in zf.namelist() if n == inner_entry or n.endswith("/" + inner_entry)]
            if not matches:
                raise FileNotFoundError(f"{inner_entry!r} not found inside {src_path}")
            raw = zf.read(matches[0]).decode("utf-8-sig")
    else:
        raw = src_path.read_text(encoding="utf-8-sig")
    return json.loads(raw)


def _extract_vec3(storable: dict[str, Any], primary: str, fallback: str) -> tuple[float, float, float] | None:
    vec = storable.get(primary) or storable.get(fallback)
    if not isinstance(vec, dict):
        return None
    return (float(vec["x"]), float(vec["y"]), float(vec["z"]))


def clean_pose_data(
    raw_data: dict[str, Any],
    *,
    yaw_deg: float = 0.0,
    offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    center_xz: bool = False,
    control_ids: Sequence[str] = DEFAULT_CONTROL_IDS,
) -> dict[str, Any]:
    """Strip non-control storables & physics fields, optionally rotating around Y and translating."""
    allowed_ids = tuple(control_ids)
    allowed_set = frozenset(allowed_ids)
    by_id: dict[str, dict[str, Any]] = {}
    for st in raw_data.get("storables", []):
        sid = st.get("id")
        if sid in allowed_set:
            by_id[sid] = st

    if "hipControl" not in by_id:
        raise ValueError("Pose does not contain hipControl")

    hip_pos = _extract_vec3(by_id["hipControl"], "localPosition", "position") or (0.0, 0.0, 0.0)
    pivot_x, _, pivot_z = hip_pos
    rad = math.radians(yaw_deg)
    cos_y = math.cos(rad)
    sin_y = math.sin(rad)
    q_yaw = euler_zxy_to_quat(0.0, yaw_deg, 0.0)

    shift_x = (-pivot_x if center_xz else 0.0) + offset_xyz[0]
    shift_y = offset_xyz[1]
    shift_z = (-pivot_z if center_xz else 0.0) + offset_xyz[2]

    cleaned_storables: list[dict[str, Any]] = []
    for cid in allowed_ids:
        src = by_id.get(cid)
        if src is None:
            continue

        entry: dict[str, Any] = {
            "id": cid,
            "positionState": src.get("positionState", "On"),
            "rotationState": src.get("rotationState", "On"),
        }

        pos = _extract_vec3(src, "localPosition", "position")
        if pos is not None:
            px, py, pz = pos
            if yaw_deg != 0.0:
                dx, dz = px - pivot_x, pz - pivot_z
                # Left-handed Unity Y rotation: x' = x*cos + z*sin, z' = -x*sin + z*cos
                rx = dx * cos_y + dz * sin_y
                rz = -dx * sin_y + dz * cos_y
                px, pz = pivot_x + rx, pivot_z + rz
            entry["localPosition"] = {
                "x": _fmt_float(px + shift_x),
                "y": _fmt_float(py + shift_y),
                "z": _fmt_float(pz + shift_z),
            }

        rot = _extract_vec3(src, "localRotation", "rotation")
        if rot is not None:
            if yaw_deg != 0.0:
                q_new = _quat_mul(q_yaw, euler_zxy_to_quat(*rot))
                rot = quat_to_euler_zxy(q_new)
            entry["localRotation"] = {
                "x": _fmt_float(rot[0]),
                "y": _fmt_float(rot[1]),
                "z": _fmt_float(rot[2]),
            }

        cleaned_storables.append(entry)

    return {
        "setUnlistedParamsToDefault": "false",
        "storables": cleaned_storables,
    }


def write_clean_pose(
    source: str | Path,
    dest: str | Path,
    *,
    inner_entry: str | None = None,
    yaw_deg: float = 0.0,
    offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    center_xz: bool = False,
    control_ids: Sequence[str] = DEFAULT_CONTROL_IDS,
) -> dict[str, Any]:
    """Load, clean, transform, and save a pose JSON file with LF newlines."""
    raw = load_pose_data(source, inner_entry=inner_entry)
    cleaned = clean_pose_data(
        raw,
        yaw_deg=yaw_deg,
        offset_xyz=offset_xyz,
        center_xz=center_xz,
        control_ids=control_ids,
    )
    out_path = Path(dest)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cleaned, indent=2) + "\n", encoding="utf-8", newline="\n")
    return cleaned


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean pose JSON preset to rig controller transforms.")
    parser.add_argument("source", help="Path to source pose JSON or ZIP archive")
    parser.add_argument("dest", help="Path to destination cleaned pose JSON file")
    parser.add_argument("--entry", default=None, help="Entry path or filename inside ZIP archive")
    parser.add_argument("--yaw", type=float, default=0.0, help="Rotate pose around world Y (degrees)")
    parser.add_argument("--offset-x", type=float, default=0.0)
    parser.add_argument("--offset-y", type=float, default=0.0)
    parser.add_argument("--offset-z", type=float, default=0.0)
    parser.add_argument("--center-xz", action="store_true", help="Center hipControl XZ to (0, 0) before offset")
    args = parser.parse_args()

    cleaned = write_clean_pose(
        args.source,
        args.dest,
        inner_entry=args.entry,
        yaw_deg=args.yaw,
        offset_xyz=(args.offset_x, args.offset_y, args.offset_z),
        center_xz=args.center_xz,
    )
    print(f"Wrote {len(cleaned['storables'])} controls to {args.dest}")


if __name__ == "__main__":
    main()
