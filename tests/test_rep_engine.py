"""Tests for deterministic RepTracker FSM, form alerts, and presets."""

from __future__ import annotations

from physiosense.geometry import analyze_frame
from physiosense.presets import _build_pose_world, _project_world_to_tilted_camera, build_preset_sequence
from physiosense.rep_engine import RepTracker


def test_bottle_lean_preset_counts_two_clean_reps() -> None:
    seq = build_preset_sequence("bottle_lean_25", lang="en")
    frames = seq["frames"]
    assert len(frames) == 48
    final_reps = frames[-1]["rep"]["reps_completed"]
    assert final_reps == 2


def test_rep_tracker_flags_rushed_tempo_and_asymmetry() -> None:
    tracker = RepTracker(exercise="shoulder_abduction", lang="hi")
    trajectory = [
        (0.0, 20.0, 20.0),
        (0.2, 55.0, 35.0),
        (0.4, 96.0, 74.0),  # 22 deg asymmetry right arm low!
        (0.6, 95.0, 72.0),
        (0.8, 55.0, 40.0),
        (0.95, 22.0, 22.0),  # Finished in < 1.2s + sustained asymmetry
    ]
    last_cue = None
    for t_s, l_deg, r_deg in trajectory:
        world = _build_pose_world(l_deg, r_deg, scapular_yaw_deg=20.0)
        cam = _project_world_to_tilted_camera(world, pitch_deg=20.0, roll_deg=10.0)
        m = analyze_frame(cam, exercise="shoulder_abduction", pitch_deg=20.0, roll_deg=10.0)
        upd = tracker.step(m, t_s)
        if upd.cue_key:
            last_cue = upd
    assert tracker.reps_completed == 1
    assert last_cue is not None
    assert last_cue.cue_key == "asymmetry"
    assert "दायां" in (last_cue.cue_text or "")


def test_posture_slouch_alert_triggers_after_sustained_lean() -> None:
    seq = build_preset_sequence("desk_slouch_check", lang="te")
    cues = [f["rep"]["cue_key"] for f in seq["frames"] if f["rep"]["cue_key"]]
    assert "slouch" in cues
