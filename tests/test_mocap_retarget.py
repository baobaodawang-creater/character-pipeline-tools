"""Unit tests for character_pipeline_tools.mocap_retarget."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from character_pipeline_tools.mocap_retarget import (
    TRACK_CONTROLLERS,
    build_mocap_scene,
    extract_retargeted_tracks,
    load_archive_scene,
    quat_multiply,
    quat_xyzw,
)
from character_pipeline_tools.rotation_loop import quat_angle_degrees, quat_from_euler_xyzw


def vec(values):
    return dict(zip(("x", "y", "z"), (str(value) for value in values)))


def quat(values):
    return dict(zip(("x", "y", "z", "w"), (str(value) for value in values)))


def synthetic_scene(source=True):
    storables = []
    for index, (name, control_id) in enumerate(TRACK_CONTROLLERS.items()):
        storables.append({
            "id": control_id,
            "localPosition": vec((index * 0.01, 1.0 - index * 0.05, 0.2 if source else 0.0)),
            "localRotation": {"x": "70" if name == "rFoot" and source else "0", "y": "10" if source else "0", "z": "0"},
        })
        if source:
            steps = []
            for step_index, time in enumerate((8.0, 9.0, 10.0, 10.5, 11.0)):
                q = quat_from_euler_xyzw(70 + step_index if name == "rFoot" else step_index, 10, 0)
                if step_index == 2:
                    q = tuple(-value for value in q)
                steps.append({
                    "timeStep": str(time),
                    "positionOn": "true",
                    "rotationOn": "true",
                    "position": vec((index * 0.01 + step_index * 0.001, 1.0 - index * 0.05 + step_index * 0.002, 0.2)),
                    "rotation": quat(q),
                })
            storables.append({"id": name + "Animation", "steps": steps})
    if source:
        storables.append({"id": "geometry", "rigProfile": "source-must-not-be-copied"})
    else:
        storables.extend([
            {"id": "geometry", "rigProfile": "target_rig_a"},
            {"id": "plugin#9_Timeline.AtomPlugin", "Animation": {"Clips": [{"AnimationName": "ClipA", "AutoPlay": "1"}]}},
        ])
    atoms = [{"id": "Person", "type": "Person", "storables": storables}]
    if not source:
        atoms.append({"id": "CoreControl", "type": "CoreControl", "storables": [{"id": "MotionAnimationMaster", "triggers": []}]})
    return {"atoms": atoms}


class MocapRetargetTests(unittest.TestCase):
    def test_retarget_translates_and_preserves_target_rig(self):
        source = synthetic_scene(True)
        target = synthetic_scene(False)
        original_target = copy.deepcopy(target)
        scene, report = build_mocap_scene(target, source, 10, 11)
        self.assertEqual(target, original_target)
        person = next(atom for atom in scene["atoms"] if atom["type"] == "Person")
        geometry = next(item for item in person["storables"] if item["id"] == "geometry")
        self.assertEqual(geometry["rigProfile"], "target_rig_a")
        self.assertFalse(any(item.get("rigProfile") == "source-must-not-be-copied" for item in person["storables"]))
        self.assertEqual(report["steps_per_track"], 3)
        self.assertAlmostEqual(report["duration_seconds"], 1.0)
        self.assertEqual(report["disabled_timeline_autoplay_clips"], ["ClipA"])
        self.assertFalse(report["third_party_scripts_imported"])

    def test_first_hip_matches_target_and_times_start_at_zero(self):
        tracks, report = extract_retargeted_tracks(synthetic_scene(True), synthetic_scene(False), 10, 11)
        first = tracks["hip"][0]
        self.assertEqual(first["timeStep"], "0")
        self.assertEqual(first["position"], {"x": "0", "y": "1", "z": "0"})
        self.assertEqual(tracks["hip"][-1]["timeStep"], "1")
        self.assertEqual(len(report["tracks"]), 9)

    def test_foot_reference_maps_exactly_to_target_neutral(self):
        tracks, _ = extract_retargeted_tracks(synthetic_scene(True), synthetic_scene(False), 10, 11)
        actual = quat_xyzw(tracks["rFoot"][0]["rotation"])
        expected = quat_from_euler_xyzw(0, 0, 0)
        self.assertLess(quat_angle_degrees(actual, expected), 0.0001)
        moved = quat_xyzw(tracks["rFoot"][-1]["rotation"])
        self.assertGreater(quat_angle_degrees(actual, moved), 0.1)

    def test_quaternion_signs_are_made_continuous(self):
        tracks, _ = extract_retargeted_tracks(synthetic_scene(True), synthetic_scene(False), 10, 11)
        for steps in tracks.values():
            quats = [quat_xyzw(step["rotation"]) for step in steps]
            for a, b in zip(quats, quats[1:]):
                self.assertGreaterEqual(sum(x * y for x, y in zip(a, b)), 0)

    def test_native_master_and_timeline_are_paused(self):
        scene, report = build_mocap_scene(synthetic_scene(False), synthetic_scene(True), 10, 11)
        person = next(atom for atom in scene["atoms"] if atom["type"] == "Person")
        timeline = next(item for item in person["storables"] if "Timeline" in item["id"])
        self.assertEqual(timeline["Animation"]["Clips"][0]["AutoPlay"], "0")
        core = next(atom for atom in scene["atoms"] if atom["type"] == "CoreControl")
        master = core["storables"][0]
        self.assertEqual(master["autoPlay"], "false")
        self.assertEqual(master["loop"], "false")
        self.assertEqual(master["stopTimestep"], "1")
        self.assertFalse(report["auto_play"])

    def test_mismatched_track_times_are_rejected(self):
        source = synthetic_scene(True)
        person = next(atom for atom in source["atoms"] if atom["type"] == "Person")
        track = next(item for item in person["storables"] if item["id"] == "chestAnimation")
        track["steps"][1]["timeStep"] = "10.6"
        with self.assertRaisesRegex(ValueError, "times do not match"):
            extract_retargeted_tracks(source, synthetic_scene(False), 10, 11)

    def test_archive_loader_reads_only_selected_json_and_blocks_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "sample_archive.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("meta.json", json.dumps({"creator": "synthetic"}))
                archive.writestr("scenes/test.json", json.dumps(synthetic_scene(True)))
                archive.writestr("scripts/untrusted.txt", "ignored")
            loaded = load_archive_scene(archive_path, "scenes/test.json")
            self.assertEqual(loaded["atoms"][0]["type"], "Person")
            with self.assertRaises(KeyError):
                load_archive_scene(archive_path, "missing.json")
            with self.assertRaises(ValueError):
                load_archive_scene(archive_path, "../escape.json")

    def test_quaternion_multiplication_uses_xyzw(self):
        identity = (0, 0, 0, 1)
        rotation = quat_from_euler_xyzw(10, 20, 30)
        result = quat_multiply(identity, rotation)
        self.assertLess(quat_angle_degrees(result, rotation), 0.0001)

    def test_loop_crossfade_uses_pre_roll_and_closes_every_track(self):
        source = synthetic_scene(True)
        target = synthetic_scene(False)
        scene, report = build_mocap_scene(target, source, 10, 11, loop_blend_seconds=1.0)
        self.assertEqual(report["loop_pre_source_range_seconds"], [9.0, 10.0])
        self.assertTrue(report["native_loop"])
        self.assertEqual(set(report["loop_corrections"]), set(TRACK_CONTROLLERS))
        person = next(atom for atom in scene["atoms"] if atom["type"] == "Person")
        for name in TRACK_CONTROLLERS:
            track = next(item for item in person["storables"] if item["id"] == name + "Animation")
            first, last = track["steps"][0], track["steps"][-1]
            self.assertEqual(first["position"], last["position"])
            self.assertLess(quat_angle_degrees(quat_xyzw(first["rotation"]), quat_xyzw(last["rotation"])), 0.0001)


if __name__ == "__main__":
    unittest.main()
