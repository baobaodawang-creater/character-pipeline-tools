"""Unit tests for character_pipeline_tools.morph_split."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from character_pipeline_tools.morph_split import (
    MorphSplitError,
    encode_morph_deltas,
    parse_morph_deltas,
    split_morph_files,
    verify_disjoint_reconstruction,
)


class TestMorphSplit(unittest.TestCase):
    def _write_sample(self, root: Path, include_midline: bool = False):
        obj_path = root / "mesh.obj"
        lines = [
            "v -0.10 0.50 0.02",
            "v 0.10 0.50 0.02",
            "v -0.05 0.60 -0.01",
            "v 0.05 0.60 -0.01",
        ]
        if include_midline:
            lines.append("v 0.0 0.55 0.03")
        obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        deltas = [
            (0, 0.001, 0.0, 0.002),
            (1, -0.001, 0.0, 0.002),
            (2, 0.002, -0.001, 0.003),
            (3, -0.002, -0.001, 0.003),
        ]
        if include_midline:
            deltas.append((4, 0.0, 0.0, 0.001))

        src_dir = root / "src"
        src_dir.mkdir()
        deltas_path = src_dir / "morph_a.bin"
        meta_path = src_dir / "morph_a.json"
        deltas_path.write_bytes(encode_morph_deltas(deltas))
        meta_path.write_text(
            json.dumps({
                "id": "morph_a-0x1234",
                "displayName": "morph_a",
                "group": "Morphs/Loader",
                "region": "target_region",
                "min": "-1",
                "max": "1",
                "numDeltas": str(len(deltas)),
                "isPoseControl": "false",
                "formulas": [],
            }),
            encoding="utf-8",
        )
        return obj_path, meta_path, deltas_path, deltas

    def test_roundtrip_and_equal_weight_reconstruction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            obj_path, meta_path, deltas_path, deltas = self._write_sample(root)
            parsed = parse_morph_deltas(deltas_path)
            self.assertEqual(len(parsed), len(deltas))
            for (pvid, pdx, pdy, pdz), (dvid, ddx, ddy, ddz) in zip(parsed, deltas):
                self.assertEqual(pvid, dvid)
                self.assertAlmostEqual(pdx, ddx, places=6)
                self.assertAlmostEqual(pdy, ddy, places=6)
                self.assertAlmostEqual(pdz, ddz, places=6)

            out_dir = root / "out"
            manifest = split_morph_files(meta_path, deltas_path, obj_path, out_dir)
            self.assertEqual(manifest["xNegCount"], 2)
            self.assertEqual(manifest["xPosCount"], 2)
            self.assertTrue(manifest["exactAdditiveMatch"])

            neg = parse_morph_deltas(Path(manifest["outputs"]["XNeg"]["deltas"]))
            pos = parse_morph_deltas(Path(manifest["outputs"]["XPos"]["deltas"]))
            stats = verify_disjoint_reconstruction(parsed, neg, pos)
            self.assertEqual(stats["disjointOverlapCount"], 0)

            w = 0.32
            orig_scaled = {vid: (dx * w, dy * w, dz * w) for vid, dx, dy, dz in parsed}
            comb_scaled = {vid: (dx * w, dy * w, dz * w) for vid, dx, dy, dz in (neg + pos)}
            self.assertEqual(comb_scaled, orig_scaled)

    def test_midline_vertex_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            obj_path, meta_path, deltas_path, _ = self._write_sample(root, include_midline=True)
            with self.assertRaises(MorphSplitError):
                split_morph_files(meta_path, deltas_path, obj_path, root / "out")

    def test_same_output_dir_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            obj_path, meta_path, deltas_path, _ = self._write_sample(root)
            with self.assertRaises(MorphSplitError):
                split_morph_files(meta_path, deltas_path, obj_path, deltas_path.parent)


if __name__ == "__main__":
    unittest.main()
