"""Byte-level synthetic tests for character_pipeline_tools.skinwrap_mesh."""

from __future__ import annotations

import math
import struct
import tempfile
import unittest
from pathlib import Path

from character_pipeline_tools.skinwrap_mesh import SkinWrapError, SkinWrapMesh


def _encode_dotnet_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    length = len(raw)
    prefix = bytearray()
    while True:
        byte = length & 0x7F
        length >>= 7
        if length:
            prefix.append(byte | 0x80)
        else:
            prefix.append(byte)
            break
    return bytes(prefix) + raw


def build_synthetic_skinwrap_bytes() -> bytes:
    """Construct a minimal valid DynamicStore/DAZMesh/DAZSkinWrap binary buffer.

    Layout: two quads (one on X < 0, one on X > 0) spanning Y in [0.00, 0.20],
    with uniform initial normal projection of 0.005 m across all 8 vertices.
    """
    buf = bytearray()
    for marker in ("DynamicStore", "1.0", "DAZMesh", "1.0"):
        buf += _encode_dotnet_string(marker)
    for gid in ("synthetic_geo", "synthetic_uv", "synthetic_mat", "synthetic_tag"):
        buf += _encode_dotnet_string(gid)

    vertices = [
        # Left quad (X < 0): bottom row y=0.0, top row y=0.20
        (-0.20, 0.00, 0.0),
        (-0.10, 0.00, 0.0),
        (-0.10, 0.20, 0.0),
        (-0.20, 0.20, 0.0),
        # Right quad (X > 0): bottom row y=0.0, top row y=0.20
        (0.10, 0.00, 0.0),
        (0.20, 0.00, 0.0),
        (0.20, 0.20, 0.0),
        (0.10, 0.20, 0.0),
    ]
    buf += struct.pack("<i", len(vertices))
    for v in vertices:
        buf += struct.pack("<3f", *v)

    materials = ["MatDefault"]
    buf += struct.pack("<i", len(materials))
    for m in materials:
        buf += _encode_dotnet_string(m)

    polygons = [[0, 1, 2, 3], [4, 5, 6, 7]]
    buf += struct.pack("<i", len(polygons))
    for poly in polygons:
        buf += struct.pack("<ii", 0, len(poly))
        for idx in poly:
            buf += struct.pack("<i", idx)
    # UV polygons match base polygons 1:1
    for poly in polygons:
        buf += struct.pack("<ii", 0, len(poly))
        for idx in poly:
            buf += struct.pack("<i", idx)

    uvs = [(i / 8.0, v[1]) for i, v in enumerate(vertices)]
    buf += struct.pack("<i", len(uvs))
    for u, v in uvs:
        buf += struct.pack("<2f", u, v)

    # Zero extra mapping records
    buf += struct.pack("<i", 0)

    for marker in ("DAZSkinWrap", "1.0", "Normal", "DAZSkinWrapStore", "1.0"):
        buf += _encode_dotnet_string(marker)

    buf += struct.pack("<i", len(uvs))
    for idx in range(len(uvs)):
        rec = bytearray(40)
        struct.pack_into("<i", rec, 0, idx)
        struct.pack_into("<f", rec, 16, 0.005)  # initial surfaceNormalProjection
        buf += rec

    for marker in ("MaterialOptions", "1.0", "MatDefault"):
        buf += _encode_dotnet_string(marker)
    buf += bytes(9)
    return bytes(buf)


class SkinWrapMeshTests(unittest.TestCase):
    def setUp(self) -> None:
        self.raw = build_synthetic_skinwrap_bytes()
        self.mesh = SkinWrapMesh(data=self.raw)

    def test_parses_synthetic_layout_and_roundtrips_file(self) -> None:
        self.assertEqual(len(self.mesh.vertices), 8)
        self.assertEqual(len(self.mesh.base_polygons), 2)
        self.assertEqual(len(self.mesh.uv_vertices), 8)
        self.assertEqual(self.mesh.wrap_count, 8)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "mesh.bin"
            path.write_bytes(self.raw)
            loaded = SkinWrapMesh(path)
            self.assertEqual(loaded.vertices, self.mesh.vertices)

    def test_only_projection_floats_change(self) -> None:
        output, manifest = self.mesh.with_boundary_projection(0.0002, 0.09, "both")
        self.assertEqual(len(output), len(self.mesh.data))
        changed_offsets = {idx for idx, pair in enumerate(zip(self.mesh.data, output)) if pair[0] != pair[1]}
        self.assertTrue(changed_offsets)
        for offset in changed_offsets:
            relative = offset - self.mesh.wrap_offset
            self.assertGreaterEqual(relative, 0)
            self.assertLess(relative, self.mesh.wrap_count * 40)
            self.assertIn(relative % 40, range(16, 20))
        self.assertFalse(manifest["baseMeshChanged"])
        self.assertFalse(manifest["uvsChanged"])
        self.assertFalse(manifest["topologyChanged"])

    def test_top_edge_is_normalized_and_lower_mesh_is_unchanged(self) -> None:
        output, manifest = self.mesh.with_boundary_projection(0.0002, 0.09, "both")
        updated = SkinWrapMesh(data=output)
        for uv_index, base_index in self.mesh.uv_to_base.items():
            y = self.mesh.vertices[base_index][1]
            if y >= manifest["topY"] - 0.001:
                self.assertTrue(math.isclose(updated.projection(uv_index), 0.0002, abs_tol=1e-7))
            if y < manifest["fadeStartY"]:
                self.assertEqual(updated.projection(uv_index), self.mesh.projection(uv_index))

    def test_left_selection_does_not_change_right(self) -> None:
        output, _ = self.mesh.with_boundary_projection(0.0002, 0.09, "left")
        updated = SkinWrapMesh(data=output)
        for uv_index, base_index in self.mesh.uv_to_base.items():
            if self.mesh.vertices[base_index][0] > 0:
                self.assertEqual(updated.projection(uv_index), self.mesh.projection(uv_index))
        self.assertTrue(
            any(
                self.mesh.vertices[base_index][0] < 0
                and not math.isclose(updated.projection(uv_index), self.mesh.projection(uv_index))
                for uv_index, base_index in self.mesh.uv_to_base.items()
            )
        )

    def test_output_is_deterministic_and_invalid_params_rejected(self) -> None:
        first, first_manifest = self.mesh.with_boundary_projection(0.0002, 0.09, "both")
        second, second_manifest = self.mesh.with_boundary_projection(0.0002, 0.09, "both")
        self.assertEqual(first, second)
        self.assertEqual(first_manifest, second_manifest)
        with self.assertRaises(SkinWrapError):
            self.mesh.with_boundary_projection(0.05, 0.09, "both")
        with self.assertRaises(SkinWrapError):
            SkinWrapMesh(data=self.raw + b"\x00")


if __name__ == "__main__":
    unittest.main()
