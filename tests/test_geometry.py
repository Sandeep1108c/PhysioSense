"""Tier A deterministic verification for 3D IMU gravity rectification and joint biomechanics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from physiosense.exercises import (
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from physiosense.geometry import (
    analyze_frame,
    camera_to_world_matrix,
    gravity_to_pitch_roll,
    rectify_landmarks,
    run_tier_a_tilt_verification,
)
from physiosense.presets import _build_pose_world, _project_world_to_tilted_camera
from physiosense.schemas import LandmarkPoint


def test_rotation_matrix_is_orthonormal_special_orthogonal() -> None:
    for pitch in (-35.0, -18.0, 0.0, 25.0, 35.0):
        for roll in (-30.0, 0.0, 12.0, 24.0):
            r = camera_to_world_matrix(pitch, roll)
            assert np.allclose(r.T @ r, np.eye(3), atol=1e-12)
            assert math.isclose(float(np.linalg.det(r)), 1.0, abs_tol=1e-12)


@pytest.mark.parametrize(
    ("pitch", "roll"),
    [(0.0, 0.0), (15.0, 0.0), (25.0, 12.0), (-30.0, -18.0), (32.0, -22.0)],
)
def test_gravity_vector_round_trip(pitch: float, roll: float) -> None:
    # World gravity down (0, +9.81, 0) rotated into tilted camera frame:
    r = camera_to_world_matrix(pitch, roll)
    g_cam = r.T @ np.array([0.0, 9.81, 0.0])
    rec_pitch, rec_roll = gravity_to_pitch_roll(float(g_cam[0]), float(g_cam[1]), float(g_cam[2]))
    assert math.isclose(rec_pitch, pitch, abs_tol=1e-6)
    assert math.isclose(rec_roll, roll, abs_tol=1e-6)

    # Rectifying back produces exact (0, 9.81, 0)
    g_world = camera_to_world_matrix(rec_pitch, rec_roll) @ g_cam
    assert np.allclose(g_world, np.array([0.0, 9.81, 0.0]), atol=1e-9)


def test_crooked_shelf_roll_fixes_phantom_36_degree_asymmetry() -> None:
    # Symmetric 90 deg arms held horizontally while phone is crooked 18 deg sideways (roll = 18 deg)
    world_pts = _build_pose_world(90.0, 90.0, scapular_yaw_deg=0.0)
    cam_pts = _project_world_to_tilted_camera(world_pts, pitch_deg=0.0, roll_deg=18.0)

    metrics = analyze_frame(cam_pts, exercise="shoulder_abduction", pitch_deg=0.0, roll_deg=18.0)
    # Without IMU rectification, left reads ~108° and right reads ~72° => 36° phantom asymmetry!
    assert math.isclose(metrics.raw_symmetry_diff_deg, 36.0, abs_tol=0.1)
    assert math.isclose(metrics.rectified_symmetry_diff_deg, 0.0, abs_tol=0.05)
    assert math.isclose(metrics.primary_rectified_deg, 90.0, abs_tol=0.05)


def test_bottle_lean_pitch_fixes_false_upright_slouch() -> None:
    # Upright user (0 deg spine slouch), phone leaned backward 25 deg against a water bottle
    world_pts = _build_pose_world(15.0, 15.0, trunk_slouch_deg=0.0)
    cam_pts = _project_world_to_tilted_camera(world_pts, pitch_deg=25.0, roll_deg=0.0)

    metrics = analyze_frame(cam_pts, exercise="posture_alignment", pitch_deg=25.0, roll_deg=0.0)
    assert metrics.trunk_lean_raw_deg >= 24.5
    assert metrics.trunk_lean_rectified_deg <= 0.1
    assert "FORWARD_SLOUCH" not in metrics.form_flags


def test_tier_a_matrix_achieves_sub_0_01_residual_across_all_tilts() -> None:
    cases = run_tier_a_tilt_verification()
    assert len(cases) == 4
    for row in cases:
        assert row["residual_error_deg"] < 0.01
        if abs(row["pitch_deg"]) >= 15.0 or abs(row["roll_deg"]) >= 15.0:
            assert row["raw_posture_false_slouch_deg"] > 10.0
            assert row["rectified_posture_deg"] < 0.05
