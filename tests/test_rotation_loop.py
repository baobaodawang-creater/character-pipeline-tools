"""Unit tests for character_pipeline_tools.rotation_loop."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from character_pipeline_tools.rotation_loop import (
    PoseControl,
    load_pose_controls,
    quat_angle_degrees,
    quat_dot,
    quat_from_euler_xyzw,
    quat_neg,
    retarget_control,
    sample_closed_rotations,
    sample_position_segment,
    validate_closed_rotation_track,
    validate_controller_serialization,
)


class TestRotationLoop(unittest.TestCase):
    def test_closed_loop_with_double_cover_lift_selects_long_arc_and_closes(self) -> None:
        # Full 360-degree rotation around Y in three 120-degree steps lifts to -q0
        # if each segment follows its shortest arc.
        times = [0.0, 1.0, 2.0, 3.0]
        rotations = [
            quat_from_euler_xyzw(0.0, 0.0, 0.0),
            quat_from_euler_xyzw(0.0, 120.0, 0.0),
            quat_from_euler_xyzw(0.0, 240.0, 0.0),
            quat_from_euler_xyzw(0.0, 0.0, 0.0),
        ]
        track = sample_closed_rotations(times, rotations, max_step_degrees=25.0)
        self.assertEqual(len(track.long_arc_segments), 1)
        self.assertEqual(track.keys[0][1], track.keys[-1][1])
        self.assertLessEqual(track.max_step_degrees, 25.0 + 1e-6)
        validate_closed_rotation_track(track.keys, max_step_degrees=25.0)

    def test_simple_closed_loop_uses_no_long_arc(self) -> None:
        times = [0.0, 1.0, 2.0]
        q0 = quat_from_euler_xyzw(0.0, 0.0, 0.0)
        q1 = quat_from_euler_xyzw(0.0, 45.0, 0.0)
        track = sample_closed_rotations(times, [q0, quat_neg(q1), q0], max_step_degrees=20.0)
        self.assertEqual(track.long_arc_segments, ())
        self.assertEqual(track.keys[0][1], track.keys[-1][1])
        for (_, qa), (_, qb) in zip(track.keys, track.keys[1:]):
            self.assertGreaterEqual(quat_dot(qa, qb), 0.0)
            self.assertLessEqual(quat_angle_degrees(qa, qb, shortest=False), 20.0 + 1e-5)

    def test_validate_controller_serialization_accepts_baked_track_and_rejects_mismatch(self) -> None:
        times = [0.0, 1.0, 2.0]
        q0 = quat_from_euler_xyzw(0.0, 0.0, 0.0)
        q1 = quat_from_euler_xyzw(15.0, 30.0, 0.0)
        track = sample_closed_rotations(times, [q0, q1, q0], max_step_degrees=20.0)
        controller = {
            "Controller": "hipControl",
            "X": [{"t": str(t), "v": "0", "c": "2"} for t, _ in track.keys],
            "Y": [{"t": str(t), "v": "1", "c": "2"} for t, _ in track.keys],
            "Z": [{"t": str(t), "v": "0", "c": "2"} for t, _ in track.keys],
            "RotX": [{"t": str(t), "v": repr(q[0]), "c": "2"} for t, q in track.keys],
            "RotY": [{"t": str(t), "v": repr(q[1]), "c": "2"} for t, q in track.keys],
            "RotZ": [{"t": str(t), "v": repr(q[2]), "c": "2"} for t, q in track.keys],
            "RotW": [{"t": str(t), "v": repr(q[3]), "c": "2"} for t, q in track.keys],
        }
        validate_controller_serialization(controller, max_step_degrees=20.0, required_curve_type=2)

        broken = dict(controller)
        broken["X"] = list(controller["X"])
        broken["X"][-1] = {"t": broken["X"][-1]["t"], "v": "0.5", "c": "2"}
        with self.assertRaises(ValueError):
            validate_controller_serialization(broken)

    def test_load_pose_controls_and_retarget_control(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "pose.json"
            path.write_text(
                json.dumps(
                    {
                        "storables": [
                            {
                                "id": "hipControl",
                                "positionState": "Off",
                                "rotationState": "On",
                                "localPosition": {"x": "9", "y": "9", "z": "9"},
                                "localRotation": {"x": "0", "y": "45", "z": "0"},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            controls = load_pose_controls(path)
            neutral = PoseControl((0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))
            merged = retarget_control(controls["hipControl"], neutral)
            self.assertEqual(merged.position, neutral.position)
            self.assertEqual(merged.rotation, controls["hipControl"].rotation)
            self.assertTrue(merged.position_on and merged.rotation_on)

    def test_sample_position_segment_smoothstep(self) -> None:
        self.assertEqual(sample_position_segment((0.0, 0.0, 0.0), (2.0, 4.0, 6.0), 0.0), (0.0, 0.0, 0.0))
        self.assertEqual(sample_position_segment((0.0, 0.0, 0.0), (2.0, 4.0, 6.0), 0.5), (1.0, 2.0, 3.0))
        self.assertEqual(sample_position_segment((0.0, 0.0, 0.0), (2.0, 4.0, 6.0), 1.0), (2.0, 4.0, 6.0))


if __name__ == "__main__":
    unittest.main()
