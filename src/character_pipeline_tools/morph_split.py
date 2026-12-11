#!/usr/bin/env python3
"""Split a symmetric binary morph delta file into disjoint X-negative and X-positive halves."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path


class MorphSplitError(ValueError):
    """Raised when morph metadata, binary deltas, or OBJ inputs fail structural checks."""


def parse_obj_vertices(obj_path: Path) -> list[tuple[float, float, float]]:
    """Read `v x y z` vertex coordinates from a Wavefront OBJ file."""
    vertices: list[tuple[float, float, float]] = []
    for line in obj_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("v "):
            parts = line.split()
            if len(parts) < 4:
                raise MorphSplitError(f"Malformed OBJ vertex line: {line!r}")
            vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
    if not vertices:
        raise MorphSplitError(f"No vertices found in OBJ: {obj_path}")
    return vertices


def parse_morph_deltas(binary_path: Path) -> list[tuple[int, float, float, float]]:
    """Parse binary morph deltas (`int32 count` + `count * <i3f>`)."""
    data = binary_path.read_bytes()
    if len(data) < 4:
        raise MorphSplitError(f"Binary delta file too short: {binary_path}")
    count = struct.unpack_from("<i", data, 0)[0]
    expected_bytes = 4 + count * 16
    if count < 0 or len(data) != expected_bytes:
        raise MorphSplitError(
            f"Binary delta byte count mismatch for {binary_path}: got {len(data)}, expected {expected_bytes}"
        )
    deltas: list[tuple[int, float, float, float]] = []
    seen: set[int] = set()
    for i in range(count):
        vid, dx, dy, dz = struct.unpack_from("<i3f", data, 4 + i * 16)
        if vid in seen:
            raise MorphSplitError(f"Duplicate vertex id {vid} in {binary_path}")
        seen.add(vid)
        deltas.append((vid, dx, dy, dz))
    return deltas


def encode_morph_deltas(deltas: list[tuple[int, float, float, float]]) -> bytes:
    """Serialize `(vid, dx, dy, dz)` entries into little-endian binary delta bytes."""
    buf = bytearray(4 + len(deltas) * 16)
    struct.pack_into("<i", buf, 0, len(deltas))
    for i, (vid, dx, dy, dz) in enumerate(deltas):
        struct.pack_into("<i3f", buf, 4 + i * 16, vid, dx, dy, dz)
    return bytes(buf)


def split_deltas_by_x(
    deltas: list[tuple[int, float, float, float]],
    vertices: list[tuple[float, float, float]],
    midline_eps: float = 1e-6,
) -> tuple[list[tuple[int, float, float, float]], list[tuple[int, float, float, float]]]:
    """Partition morph deltas into disjoint X < 0 and X > 0 lists."""
    neg: list[tuple[int, float, float, float]] = []
    pos: list[tuple[int, float, float, float]] = []
    for entry in deltas:
        vid = entry[0]
        if not 0 <= vid < len(vertices):
            raise MorphSplitError(f"Vertex id {vid} out of OBJ range [0, {len(vertices)})")
        x = vertices[vid][0]
        if abs(x) <= midline_eps:
            raise MorphSplitError(f"Midline vertex {vid} (x={x}) cannot be disjoint-split")
        if x < 0:
            neg.append(entry)
        else:
            pos.append(entry)
    return neg, pos


def verify_disjoint_reconstruction(
    original: list[tuple[int, float, float, float]],
    neg: list[tuple[int, float, float, float]],
    pos: list[tuple[int, float, float, float]],
) -> dict:
    """Verify disjoint vertex coverage and exact additive equivalence."""
    neg_ids = {d[0] for d in neg}
    pos_ids = {d[0] for d in pos}
    overlap = neg_ids & pos_ids
    if overlap:
        raise MorphSplitError(f"Non-disjoint vertex overlap: {sorted(overlap)}")

    orig_map = {vid: (dx, dy, dz) for vid, dx, dy, dz in original}
    reconstructed: dict[int, tuple[float, float, float]] = {}
    for vid, dx, dy, dz in neg + pos:
        reconstructed[vid] = (dx, dy, dz)
    if reconstructed != orig_map:
        raise MorphSplitError("Split morphs do not reconstruct original deltas identically")

    return {
        "totalDeltas": len(original),
        "xNegCount": len(neg),
        "xPosCount": len(pos),
        "disjointOverlapCount": 0,
        "exactAdditiveMatch": True,
    }


def build_split_metadata(base_meta: dict, suffix: str, num_deltas: int) -> dict:
    """Create a sibling JSON metadata dict with updated id, displayName, and numDeltas."""
    out = dict(base_meta)
    base_name = base_meta.get("displayName") or str(base_meta.get("id", "")).split("-")[0]
    new_name = f"{base_name}_{suffix}"
    digest = hashlib.sha1(new_name.encode("utf-8")).hexdigest()[:7]
    out["id"] = f"{new_name}-0x{digest}"
    out["displayName"] = new_name
    out["numDeltas"] = str(num_deltas)
    return out


def split_morph_files(
    source_meta: Path,
    source_deltas: Path,
    obj_path: Path,
    output_dir: Path,
    neg_suffix: str = "XNeg",
    pos_suffix: str = "XPos",
) -> dict:
    """Split a metadata + binary morph delta pair and write X-negative and X-positive files."""
    if output_dir.resolve() == source_deltas.parent.resolve():
        raise MorphSplitError("Output directory must differ from source directory")
    vertices = parse_obj_vertices(obj_path)
    deltas = parse_morph_deltas(source_deltas)
    neg, pos = split_deltas_by_x(deltas, vertices)
    stats = verify_disjoint_reconstruction(deltas, neg, pos)

    base_meta = json.loads(source_meta.read_text(encoding="utf-8-sig"))
    stem = source_deltas.stem
    deltas_ext = source_deltas.suffix or ".bin"
    meta_ext = source_meta.suffix or ".json"
    output_dir.mkdir(parents=True, exist_ok=True)

    outputs = {}
    for suffix, part in ((neg_suffix, neg), (pos_suffix, pos)):
        out_stem = f"{stem}_{suffix}"
        deltas_out = output_dir / f"{out_stem}{deltas_ext}"
        meta_out = output_dir / f"{out_stem}{meta_ext}"
        delta_bytes = encode_morph_deltas(part)
        deltas_out.write_bytes(delta_bytes)
        meta_obj = build_split_metadata(base_meta, suffix, len(part))
        meta_out.write_text(json.dumps(meta_obj, indent=3, ensure_ascii=False) + "\n", encoding="utf-8")
        outputs[suffix] = {
            "meta": str(meta_out),
            "deltas": str(deltas_out),
            "displayName": meta_obj["displayName"],
            "deltasSha256": hashlib.sha256(delta_bytes).hexdigest(),
            "count": len(part),
        }

    return {
        "sourceDeltas": str(source_deltas),
        "sourceDeltasSha256": hashlib.sha256(source_deltas.read_bytes()).hexdigest(),
        "objPath": str(obj_path),
        "objVertexCount": len(vertices),
        **stats,
        "outputs": outputs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta", required=True, type=Path, help="Path to JSON morph metadata file")
    parser.add_argument("--deltas", required=True, type=Path, help="Path to binary morph delta file")
    parser.add_argument("--obj", required=True, type=Path, help="Path to reference Wavefront OBJ mesh")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--neg-suffix", default="XNeg")
    parser.add_argument("--pos-suffix", default="XPos")
    args = parser.parse_args()
    manifest = split_morph_files(
        args.meta, args.deltas, args.obj, args.output_dir, args.neg_suffix, args.pos_suffix
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
