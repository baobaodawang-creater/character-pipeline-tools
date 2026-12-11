"""Unit tests for character_pipeline_tools.motion_playlist."""

from __future__ import annotations

import copy
import math
import unittest

from character_pipeline_tools.mocap_retarget import TRACK_CONTROLLERS
from character_pipeline_tools import motion_playlist as mp
from character_pipeline_tools.rotation_loop import quat_angle_degrees, quat_from_euler_xyzw


def vec(values):
    return dict(zip("xyz", (repr(float(v)) for v in values)))


def quat(values):
    return dict(zip("xyzw", (repr(float(v)) for v in values)))


def synthetic_source(duration=40.0, rate=30.0):
    """Synthetic multi-segment mocap: facing yaw 0 for t<20, yaw 90 after; lHand spins slowly."""
    count = int(duration * rate) + 1
    storables = []
    for index, name in enumerate(TRACK_CONTROLLERS):
        steps = []
        for i in range(count):
            t = i / rate
            yaw = 0.0 if t < 20 else 90.0
            hip_y = 1.0 if t < 30 else 0.5
            spin = 6.0 * t if name == "lHand" else 0.0
            q = mp.quat_multiply(mp.quat_from_yaw(yaw), quat_from_euler_xyzw(spin, 0, 0))
            pos = (0.3 + 0.01 * index + 0.02 * math.sin(t), hip_y - 0.05 * index, -0.1 + 0.01 * math.cos(t))
            if i % 7 == 3:
                q = tuple(-v for v in q)  # arbitrary hemisphere in source
            steps.append({
                "timeStep": repr(t),
                "positionOn": "true",
                "rotationOn": "true",
                "position": vec(pos),
                "rotation": quat(q),
            })
        storables.append({"id": name + "Animation", "steps": steps})
    return {"atoms": [{"id": "Person", "type": "Person", "storables": storables}]}


def synthetic_baseline_scene():
    src = mp.load_source_tracks(synthetic_source())
    storables = []
    for name, control in TRACK_CONTROLLERS.items():
        _, q = src.sample(name, 5.0)
        storables.append({"id": control, "localPosition": vec((0, 1, 0)), "localRotation": {"x": "0", "y": "0", "z": "0"}})
        storables.append({
            "id": name + "Animation",
            "steps": [{
                "timeStep": "0",
                "positionOn": "true",
                "rotationOn": "true",
                "position": vec((0.0, 1.0 - 0.05 * list(TRACK_CONTROLLERS).index(name), 0.0)),
                "rotation": quat(q),
            }],
        })
    storables.append({"id": "lowerTorsoControl", "positionState": "On", "rotationState": "On"})
    storables.append({"id": "rThighControl", "positionState": "On", "rotationState": "On"})
    storables.append({"id": "geometry", "morphs": [{"name": "morph_a", "value": "1"}]})
    return {
        "atoms": [
            {"id": "Person", "type": "Person", "storables": storables},
            {
                "id": "CoreControl",
                "type": "CoreControl",
                "storables": [
                    {"id": "MotionAnimationMaster", "autoPlay": "true", "loop": "true", "stopTimestep": "9", "recordedLength": "9"}
                ],
            },
        ]
    }


POSES = (
    mp.PoseSpec("P1", "SegmentA", 5.0, 12.0, 1.5),
    mp.PoseSpec("P2", "SegmentB", 23.0, 28.0, 1.0),
    mp.PoseSpec("P3", "SegmentC", 33.0, 38.0, 1.0),
)


def build(poses=POSES):
    src = mp.load_source_tracks(synthetic_source())
    tr = mp.build_transforms(src, poses, (0.0, 1.0, 0.0), {})
    return src, tr, mp.assemble_playlist(src, poses, tr, transition_step=1 / 30)


class PlaylistTests(unittest.TestCase):
    def test_segments_loop_closed_and_transitions_land_on_next_start(self):
        _, _, (timeline, windows, transitions) = build()
        metrics = mp.validate_playlist(timeline, windows, transitions)
        for seam in metrics["seams"].values():
            self.assertEqual(seam["position_error"], 0.0)
        by_t = {round(t, 9): f for t, f in timeline}
        for tr, nxt in zip(transitions, windows[1:] + windows[:1]):
            end = by_t[round(tr["end"], 9)] if tr["end"] < timeline[-1][0] else timeline[-1][1]
            start = by_t[round(nxt["start"], 9)]
            for n in TRACK_CONTROLLERS:
                self.assertLess(math.dist(end[n][0], start[n][0]), 1e-9)
        self.assertEqual([w["key"] for w in windows], ["P1", "P2", "P3"])
        self.assertLess(math.dist(timeline[0][1]["hip"][0], timeline[-1][1]["hip"][0]), 1e-9)

    def test_yaw_alignment_and_recentring(self):
        _, tr, (timeline, windows, _) = build()
        self.assertAlmostEqual(tr["P1"].yaw, 0.0, places=6)
        self.assertAlmostEqual(tr["P2"].yaw, -90.0, places=3)
        by_t = {round(t, 9): f for t, f in timeline}
        for w in windows:
            hip_p, hip_q = by_t[round(w["start"], 9)]["hip"]
            self.assertAlmostEqual(hip_p[0], 0.0, places=6)
            self.assertAlmostEqual(hip_p[2], 0.0, places=6)
            self.assertLess(abs(mp.yaw_twist_degrees(hip_q)), 1.0)
        p3 = by_t[round(windows[2]["start"], 9)]["hip"][0][1]
        self.assertAlmostEqual(p3, 0.5, places=6)

    def test_no_hemisphere_flip_in_blends(self):
        _, _, (timeline, windows, transitions) = build()
        metrics = mp.validate_playlist(timeline, windows, transitions, max_step_degrees=12.0)
        self.assertLess(metrics["max_adjacent_step"]["rotation_degrees"], 12.0)

    def test_continuous_blender_keeps_long_arc(self):
        blender = mp.ContinuousBlender()
        prev = None
        for i in range(101):
            w = i / 100
            qa = quat_from_euler_xyzw(0, 0, 0)
            qb = quat_from_euler_xyzw(100 + 0.8 * i, 0, 0)
            if i % 2:
                qb = tuple(-v for v in qb)
            _, q = blender.blend("lHand", ((0, 0, 0), qa), ((0, 0, 0), qb), w)
            if prev is not None:
                self.assertLess(quat_angle_degrees(prev, q), 5.0)
            prev = q

    def test_segments_string_and_scene_application(self):
        _, _, (timeline, windows, _) = build()
        table = mp.segments_string(windows)
        rows = [r.split("|") for r in table.split(";")]
        self.assertEqual([r[0] for r in rows], ["P1", "P2", "P3"])
        self.assertTrue(all(float(r[3]) > float(r[2]) for r in rows))
        baseline = synthetic_baseline_scene()
        original = copy.deepcopy(baseline)
        tracks = mp.timeline_to_tracks(timeline)
        scene = mp.apply_playlist_to_scene(baseline, tracks, timeline[-1][0])
        self.assertEqual(baseline, original)
        master = scene["atoms"][1]["storables"][0]
        self.assertAlmostEqual(float(master["stopTimestep"]), timeline[-1][0], places=6)
        self.assertEqual(master["autoPlay"], "true")
        hip = next(s for s in scene["atoms"][0]["storables"] if s["id"] == "hipAnimation")
        self.assertEqual(len(hip["steps"]), len(timeline))
        by_id = {s["id"]: s for s in scene["atoms"][0]["storables"]}
        for cid in ("lowerTorsoControl", "rThighControl"):
            self.assertEqual(by_id[cid]["positionState"], "Off")
            self.assertEqual(by_id[cid]["rotationState"], "Off")
        for control_id in TRACK_CONTROLLERS.values():
            self.assertEqual(by_id[control_id]["positionState"], "On")
            self.assertEqual(by_id[control_id]["rotationState"], "On")

    def test_project_knee_satisfies_two_bone_triangle(self):
        root = (0.0, 1.0, 0.0)
        foot = (0.0, 0.2, 0.0)
        knee_hint = (0.0, 0.6, 0.3)
        projected = mp.project_knee(root, foot, knee_hint, l_thigh=0.48, l_shin=0.47)
        self.assertAlmostEqual(math.dist(root, projected), 0.48, places=5)
        self.assertAlmostEqual(math.dist(foot, projected), 0.47, places=5)
        self.assertGreater(projected[2], 0.0)

    def test_invalid_specs_rejected(self):
        src = mp.load_source_tracks(synthetic_source())
        tr = mp.build_transforms(src, POSES, (0, 1, 0), {})
        with self.assertRaises(ValueError):
            mp.build_segment_frames(src, mp.PoseSpec("X", "x", 0.2, 5.0, 1.0), tr["P1"])
        with self.assertRaises(ValueError):
            mp.build_segment_frames(src, mp.PoseSpec("X", "x", 5.0, 6.0, 0.8), tr["P1"])


if __name__ == "__main__":
    unittest.main()
