"""Unit tests for character_pipeline_tools.pose_transforms."""

from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from character_pipeline_tools.pose_transforms import (
    DEFAULT_CONTROL_IDS,
    clean_pose_data,
    euler_zxy_to_quat,
    quat_to_euler_zxy,
    write_clean_pose,
)


class TestPoseTransforms(unittest.TestCase):
    def _sample_raw_pose(self) -> dict:
        storables = [
            {"id": "geometry", "morphs": [{"name": "morph_a", "value": "1"}]},
            {"id": "AttachmentSlotA", "enabled": "true"},
            {
                "id": "hipControl",
                "positionState": "On",
                "rotationState": "On",
                "mass": "5",
                "localPosition": {"x": "1.0", "y": "0.1", "z": "-0.5"},
                "localRotation": {"x": "10.0", "y": "20.0", "z": "30.0"},
            },
            {
                "id": "rFootControl",
                "positionState": "On",
                "rotationState": "On",
                "localPosition": {"x": "1.0", "y": "0.0", "z": "0.5"},
                "localRotation": {"x": "0.0", "y": "0.0", "z": "0.0"},
            },
            {
                "id": "lElbowControl",
                "positionState": "Off",
                "rotationState": "Off",
                "localPosition": {"x": "1.1", "y": "1.2", "z": "-0.4"},
                "localRotation": {"x": "0.0", "y": "0.0", "z": "0.0"},
            },
        ]
        return {"setUnlistedParamsToDefault": "true", "V2": "true", "storables": storables}

    def test_strips_non_controls_and_physics_fields(self) -> None:
        cleaned = clean_pose_data(self._sample_raw_pose())
        self.assertEqual(cleaned["setUnlistedParamsToDefault"], "false")
        self.assertEqual(list(cleaned.keys()), ["setUnlistedParamsToDefault", "storables"])
        ids = [s["id"] for s in cleaned["storables"]]
        self.assertEqual(ids, ["hipControl", "rFootControl", "lElbowControl"])
        for st in cleaned["storables"]:
            self.assertTrue(
                set(st.keys()) <= {"id", "positionState", "rotationState", "localPosition", "localRotation"}
            )
            self.assertNotIn("mass", st)
        self.assertEqual(cleaned["storables"][2]["positionState"], "Off")

    def test_center_xz_and_yaw_rotation_90(self) -> None:
        cleaned = clean_pose_data(
            self._sample_raw_pose(),
            yaw_deg=90.0,
            offset_xyz=(0.0, 0.25, 0.0),
            center_xz=True,
        )
        hip = cleaned["storables"][0]
        rfoot = cleaned["storables"][1]
        self.assertAlmostEqual(float(hip["localPosition"]["x"]), 0.0, places=5)
        self.assertAlmostEqual(float(hip["localPosition"]["y"]), 0.35, places=5)
        self.assertAlmostEqual(float(hip["localPosition"]["z"]), 0.0, places=5)
        # rFoot was +1.0 in +Z relative to hip -> +90 deg Unity Y turns +Z into +X
        self.assertAlmostEqual(float(rfoot["localPosition"]["x"]), 1.0, places=5)
        self.assertAlmostEqual(float(rfoot["localPosition"]["y"]), 0.25, places=5)
        self.assertAlmostEqual(float(rfoot["localPosition"]["z"]), 0.0, places=5)

    def test_euler_quaternion_roundtrip(self) -> None:
        for xyz in [(15.0, 42.0, 330.0), (328.8, 352.6, 359.3), (63.9, 11.4, 6.2), (90.0, 45.0, 0.0)]:
            q = euler_zxy_to_quat(*xyz)
            back = quat_to_euler_zxy(q)
            q2 = euler_zxy_to_quat(*back)
            dot = abs(sum(a * b for a, b in zip(q, q2)))
            self.assertAlmostEqual(dot, 1.0, places=5)

    def test_read_from_zip_archive_and_write_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            zip_path = Path(td) / "sample_pack.zip"
            out_path = Path(td) / "clean_pose.json"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("Poses/Sample/PoseA.json", json.dumps(self._sample_raw_pose()))
            res = write_clean_pose(zip_path, out_path, inner_entry="PoseA.json")
            self.assertTrue(out_path.exists())
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded, res)
            self.assertEqual(len(DEFAULT_CONTROL_IDS), 24)


if __name__ == "__main__":
    unittest.main()
