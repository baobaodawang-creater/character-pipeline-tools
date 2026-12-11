#!/usr/bin/env python3
"""Inspect and locally normalize binary DAZMesh/DAZSkinWrap projection fields."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path


class SkinWrapError(ValueError):
    """Raised when a binary skin-wrap mesh fails format or parameter validation."""


class BinaryReader:
    """Minimal reader for .NET BinaryWriter streams (7-bit length-prefixed UTF-8 strings)."""

    def __init__(self, data: bytes):
        self.data = data
        self.offset = 0

    def take(self, size: int) -> bytes:
        if size < 0 or self.offset + size > len(self.data):
            raise SkinWrapError(f"Unexpected end of binary store at {self.offset}")
        result = self.data[self.offset : self.offset + size]
        self.offset += size
        return result

    def string(self) -> str:
        length = 0
        shift = 0
        for _ in range(5):
            byte = self.take(1)[0]
            length |= (byte & 0x7F) << shift
            if not byte & 0x80:
                if length > len(self.data) - self.offset:
                    raise SkinWrapError("Invalid .NET string length")
                return self.take(length).decode("utf-8")
            shift += 7
        raise SkinWrapError("Invalid .NET 7-bit string length")

    def int32(self) -> int:
        return struct.unpack("<i", self.take(4))[0]

    def expect_strings(self, expected: list[str]) -> None:
        actual = [self.string() for _ in expected]
        if actual != expected:
            raise SkinWrapError(f"Unexpected binary section header: {actual!r} != {expected!r}")


class SkinWrapMesh:
    """Parsed byte offsets for a DynamicStore / DAZMesh / DAZSkinWrap binary mesh."""

    def __init__(self, path: Path | None = None, *, data: bytes | None = None):
        if data is None:
            if path is None:
                raise SkinWrapError("Either path or data must be supplied")
            data = path.read_bytes()
        self.path = path
        self.data = data
        reader = BinaryReader(self.data)
        reader.expect_strings(["DynamicStore", "1.0", "DAZMesh", "1.0"])
        self.geometry_ids = [reader.string() for _ in range(4)]

        vertex_count = reader.int32()
        self.vertices = [struct.unpack("<3f", reader.take(12)) for _ in range(vertex_count)]
        material_count = reader.int32()
        self.materials = [reader.string() for _ in range(material_count)]

        polygon_count = reader.int32()
        self.base_polygons = self._read_polygons(reader, polygon_count)
        self.uv_polygons = self._read_polygons(reader, polygon_count)
        if any(len(a) != len(b) for a, b in zip(self.base_polygons, self.uv_polygons)):
            raise SkinWrapError("Base and UV polygon topology differ")

        uv_count = reader.int32()
        self.uv_vertices = [struct.unpack("<2f", reader.take(8)) for _ in range(uv_count)]
        self.uv_to_base: dict[int, int] = {}
        for base_poly, uv_poly in zip(self.base_polygons, self.uv_polygons):
            for base_index, uv_index in zip(base_poly, uv_poly):
                if not 0 <= base_index < vertex_count or not 0 <= uv_index < uv_count:
                    raise SkinWrapError("Polygon vertex index out of range")
                previous = self.uv_to_base.setdefault(uv_index, base_index)
                if previous != base_index:
                    raise SkinWrapError("A UV vertex maps to multiple base vertices")

        mapping_count = reader.int32()
        reader.take(mapping_count * 12)
        reader.expect_strings(["DAZSkinWrap", "1.0", "Normal", "DAZSkinWrapStore", "1.0"])
        self.wrap_count = reader.int32()
        if self.wrap_count != uv_count:
            raise SkinWrapError(f"Expected one wrap vertex per UV vertex: {self.wrap_count} != {uv_count}")
        self.wrap_offset = reader.offset
        reader.take(self.wrap_count * 40)
        reader.expect_strings(["MaterialOptions", "1.0"])
        self.material_options_name = reader.string()
        reader.take(9)
        if reader.offset != len(self.data):
            raise SkinWrapError(f"Unsupported trailing binary data at {reader.offset}")

    @staticmethod
    def _read_polygons(reader: BinaryReader, count: int) -> list[list[int]]:
        polygons = []
        for _ in range(count):
            reader.int32()  # Material index; preserved in the original bytes.
            size = reader.int32()
            if size < 3 or size > 16:
                raise SkinWrapError(f"Unsupported polygon size: {size}")
            polygons.append([reader.int32() for _ in range(size)])
        return polygons

    def projection(self, uv_index: int) -> float:
        return struct.unpack_from("<f", self.data, self.wrap_offset + uv_index * 40 + 16)[0]

    def with_boundary_projection(
        self,
        target: float,
        fade_width: float,
        side: str = "both",
        edge_plateau: float = 0.005,
    ) -> tuple[bytes, dict]:
        """Smoothly blend per-UV surfaceNormalProjection near the upper Y boundary."""
        if side not in {"both", "left", "right"}:
            raise SkinWrapError(f"Unsupported side filter: {side!r}")
        if not 0 <= target <= 0.02:
            raise SkinWrapError("target projection must be between 0 and 0.02 metres")
        if not 0.001 <= fade_width <= 0.5:
            raise SkinWrapError("fade width must be between 0.001 and 0.5 metres")
        if not 0 <= edge_plateau < fade_width:
            raise SkinWrapError("edge plateau must be non-negative and smaller than fade width")
        top_y = max(vertex[1] for vertex in self.vertices)
        fade_start = top_y - fade_width
        transition_width = fade_width - edge_plateau
        output = bytearray(self.data)
        changed_uv: set[int] = set()
        changed_base: set[int] = set()
        before = []
        after = []

        for uv_index, base_index in self.uv_to_base.items():
            x, y, _ = self.vertices[base_index]
            if side == "left" and x >= 0 or side == "right" and x <= 0:
                continue
            t = min(1.0, max(0.0, (y - fade_start) / transition_width))
            weight = t * t * (3.0 - 2.0 * t)
            old = self.projection(uv_index)
            new = old + (target - old) * weight
            if new == old:
                continue
            struct.pack_into("<f", output, self.wrap_offset + uv_index * 40 + 16, new)
            changed_uv.add(uv_index)
            changed_base.add(base_index)
            before.append(old)
            after.append(new)

        manifest = {
            "sourceSha256": hashlib.sha256(self.data).hexdigest(),
            "outputSha256": hashlib.sha256(output).hexdigest(),
            "format": "DAZMesh/DAZSkinWrap per-UV surfaceNormalProjection",
            "side": side,
            "topY": top_y,
            "fadeStartY": fade_start,
            "fadeWidth": fade_width,
            "edgePlateau": edge_plateau,
            "targetProjection": target,
            "vertexCount": len(self.vertices),
            "uvVertexCount": len(self.uv_vertices),
            "changedBaseVertexCount": len(changed_base),
            "changedUvVertexCount": len(changed_uv),
            "changedBaseVertices": sorted(changed_base),
            "beforeProjection": _stats(before),
            "afterProjection": _stats(after),
            "baseMeshChanged": False,
            "uvsChanged": False,
            "topologyChanged": False,
        }
        return bytes(output), manifest


def _stats(values: list[float]) -> dict | None:
    if not values:
        return None
    return {"min": min(values), "max": max(values), "mean": sum(values) / len(values)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="Validate a binary skin-wrap mesh and report layout")
    inspect_parser.add_argument("--input", required=True, type=Path)

    fit_parser = subparsers.add_parser(
        "normalize-edge",
        help="Write a new skin-wrap binary with normalized upper-boundary normal projection",
    )
    fit_parser.add_argument("--input", required=True, type=Path)
    fit_parser.add_argument("--output", required=True, type=Path)
    fit_parser.add_argument("--target", required=True, type=float, help="Target projection in metres")
    fit_parser.add_argument("--fade-width", default=0.09, type=float, help="Smooth transition height in metres")
    fit_parser.add_argument("--edge-plateau", default=0.005, type=float, help="Full-target edge height in metres")
    fit_parser.add_argument("--side", choices=("both", "left", "right"), default="both")
    fit_parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()

    mesh = SkinWrapMesh(args.input)
    if args.command == "inspect":
        result = {
            "path": str(args.input),
            "sha256": hashlib.sha256(mesh.data).hexdigest(),
            "geometryIds": mesh.geometry_ids,
            "materials": mesh.materials,
            "vertexCount": len(mesh.vertices),
            "polygonCount": len(mesh.base_polygons),
            "uvVertexCount": len(mesh.uv_vertices),
            "wrapVertexCount": mesh.wrap_count,
            "bounds": [
                [min(v[axis] for v in mesh.vertices), max(v[axis] for v in mesh.vertices)]
                for axis in range(3)
            ],
        }
    else:
        if args.output.resolve() == args.input.resolve():
            raise SkinWrapError("Output path must differ from input path")
        if args.output.exists():
            raise SkinWrapError(f"Refusing to overwrite existing output: {args.output}")
        output_bytes, result = mesh.with_boundary_projection(
            args.target, args.fade_width, args.side, args.edge_plateau
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as handle:
            handle.write(output_bytes)
        if args.manifest is not None:
            if args.manifest.exists():
                raise SkinWrapError(f"Refusing to overwrite existing manifest: {args.manifest}")
            args.manifest.parent.mkdir(parents=True, exist_ok=True)
            with args.manifest.open("x", encoding="utf-8") as handle:
                json.dump(result, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
