"""Deterministic 3D IMU gravity-rectification geometry and biomechanical joint angles.

Coordinate convention (matches MediaPipe `poseWorldLandmarks` in meters):
  +X : image right
  +Y : downward along upright world gravity vector g_world = (0, 1, 0)
  +Z : into the screen (away from camera lens)
"""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np

from .exercises import (
    EXERCISES,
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
from .schemas import FrameMetrics, LandmarkPoint, SideMetrics

WORLD_DOWN = np.array([0.0, 1.0, 0.0], dtype=float)
WORLD_UP = np.array([0.0, -1.0, 0.0], dtype=float)


def rotation_matrix_x(pitch_deg: float) -> np.ndarray:
    """Right-handed rotation about X.

    Positive pitch_deg = top of the phone leaned backward against a bottle/stand,
    so the camera lens tilts upward toward the ceiling.
    """
    t = math.radians(pitch_deg)
    c, s = math.cos(t), math.sin(t)
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, c, -s],
            [0.0, s, c],
        ],
        dtype=float,
    )


def rotation_matrix_z(roll_deg: float) -> np.ndarray:
    """Right-handed rotation about Z (sideways sideways roll tilt)."""
    p = math.radians(roll_deg)
    c, s = math.cos(p), math.sin(p)
    return np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def camera_to_world_matrix(pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Return R_cam_to_world = R_x(pitch) @ R_z(roll) with det = +1."""
    return rotation_matrix_x(pitch_deg) @ rotation_matrix_z(roll_deg)


def gravity_to_pitch_roll(gx: float, gy: float, gz: float) -> tuple[float, float]:
    """Recover (pitch_deg, roll_deg) from camera-frame gravity vector.

    Satisfies: camera_to_world_matrix(pitch, roll) @ [gx, gy, gz] == [0, |g|, 0].
    """
    norm = math.sqrt(gx * gx + gy * gy + gz * gz)
    if norm < 1e-8:
        return 0.0, 0.0
    nx, ny, nz = gx / norm, gy / norm, gz / norm
    roll_deg = math.degrees(math.atan2(nx, ny))
    pitch_deg = math.degrees(math.atan2(-nz, math.hypot(nx, ny)))
    return pitch_deg, roll_deg


def _as_vec(pt: LandmarkPoint | tuple[float, float, float] | list[float]) -> np.ndarray:
    if isinstance(pt, LandmarkPoint):
        return np.array([pt.x, pt.y, pt.z], dtype=float)
    return np.array([float(pt[0]), float(pt[1]), float(pt[2])], dtype=float)


def rectify_landmarks(
    landmarks: Mapping[int, LandmarkPoint | tuple[float, float, float] | list[float]],
    pitch_deg: float,
    roll_deg: float,
) -> dict[int, np.ndarray]:
    """Transform camera-frame 3D landmarks into gravity-upright world coordinates."""
    r = camera_to_world_matrix(pitch_deg, roll_deg)
    return {int(idx): (r @ _as_vec(pt)) for idx, pt in landmarks.items()}


def raw_landmarks_np(
    landmarks: Mapping[int, LandmarkPoint | tuple[float, float, float] | list[float]],
) -> dict[int, np.ndarray]:
    return {int(idx): _as_vec(pt) for idx, pt in landmarks.items()}


def angle_between_vectors_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    cos_theta = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cos_theta))


def elevation_from_down_deg(vec: np.ndarray) -> float:
    """Angle in degrees away from hanging straight down (0, +1, 0): 0° = arm down, 90° = horizontal, 180° = overhead."""
    return angle_between_vectors_deg(vec, WORLD_DOWN)


def tilt_from_upright_deg(vec: np.ndarray) -> float:
    """Angle in degrees away from vertical upright (0, -1, 0): 0° = straight spine."""
    return angle_between_vectors_deg(vec, WORLD_UP)


def joint_interior_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Interior angle at vertex b formed by segments b->a and b->c."""
    return angle_between_vectors_deg(a - b, c - b)


def _get_point(pts: Mapping[int, np.ndarray], idx: int, fallback: np.ndarray | None = None) -> np.ndarray:
    if idx in pts:
        return pts[idx]
    if fallback is not None:
        return fallback
    return np.zeros(3, dtype=float)


def _extract_metrics_for_frame(pts: Mapping[int, np.ndarray], exercise: str) -> tuple[float, float, float]:
    """Return (left_metric_deg, right_metric_deg, trunk_lean_deg) in `pts` frame."""
    l_sh = _get_point(pts, LEFT_SHOULDER)
    r_sh = _get_point(pts, RIGHT_SHOULDER)
    l_hp = _get_point(pts, LEFT_HIP)
    r_hp = _get_point(pts, RIGHT_HIP)
    mid_sh = 0.5 * (l_sh + r_sh)
    mid_hp = 0.5 * (l_hp + r_hp)
    trunk_vec = mid_sh - mid_hp
    trunk_lean_deg = tilt_from_upright_deg(trunk_vec) if np.linalg.norm(trunk_vec) > 1e-6 else 0.0

    if exercise == "shoulder_abduction":
        l_wr = _get_point(pts, LEFT_WRIST, _get_point(pts, LEFT_ELBOW))
        r_wr = _get_point(pts, RIGHT_WRIST, _get_point(pts, RIGHT_ELBOW))
        left_deg = elevation_from_down_deg(l_wr - l_sh)
        right_deg = elevation_from_down_deg(r_wr - r_sh)
        return left_deg, right_deg, trunk_lean_deg

    if exercise == "elbow_flexion":
        l_el = _get_point(pts, LEFT_ELBOW)
        r_el = _get_point(pts, RIGHT_ELBOW)
        l_wr = _get_point(pts, LEFT_WRIST)
        r_wr = _get_point(pts, RIGHT_WRIST)
        # Convert anatomical interior angle (180° straight arm, 35° curled) to clinical flexion ROM (0° straight -> 145° curled).
        l_flex = max(0.0, 180.0 - joint_interior_angle_deg(l_sh, l_el, l_wr))
        r_flex = max(0.0, 180.0 - joint_interior_angle_deg(r_sh, r_el, r_wr))
        return l_flex, r_flex, trunk_lean_deg

    # posture_alignment: trunk forward/side lean (left slot) + mid-ear over mid-shoulder cervical lean (right slot).
    l_ear = _get_point(pts, LEFT_EAR, mid_sh + WORLD_UP * 0.20)
    r_ear = _get_point(pts, RIGHT_EAR, mid_sh + WORLD_UP * 0.20)
    mid_ear = 0.5 * (l_ear + r_ear)
    cervical_deg = tilt_from_upright_deg(mid_ear - mid_sh) if np.linalg.norm(mid_ear - mid_sh) > 1e-6 else 0.0
    return trunk_lean_deg, cervical_deg, trunk_lean_deg


def analyze_frame(
    landmarks: Mapping[int, LandmarkPoint | tuple[float, float, float] | list[float]],
    exercise: str = "shoulder_abduction",
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
) -> FrameMetrics:
    """Compare raw tilted-camera angles vs. IMU gravity-rectified biomechanical angles."""
    if exercise not in EXERCISES:
        raise ValueError(f"Unsupported exercise: {exercise}")
    spec = EXERCISES[exercise]

    raw_pts = raw_landmarks_np(landmarks)
    rect_pts = rectify_landmarks(landmarks, pitch_deg, roll_deg)

    raw_l, raw_r, raw_trunk = _extract_metrics_for_frame(raw_pts, exercise)
    rect_l, rect_r, rect_trunk = _extract_metrics_for_frame(rect_pts, exercise)

    if exercise == "posture_alignment":
        # Weighted sagittal/coronal alignment score: max(trunk_lean, avg cervical tilt)
        raw_primary = max(raw_trunk, 0.5 * (raw_l + raw_r))
        rect_primary = max(rect_trunk, 0.5 * (rect_l + rect_r))
    else:
        raw_primary = 0.5 * (raw_l + raw_r)
        rect_primary = 0.5 * (rect_l + rect_r)

    raw_sym = abs(raw_l - raw_r)
    rect_sym = abs(rect_l - rect_r)
    drift_l = abs(raw_l - rect_l)
    drift_r = abs(raw_r - rect_r)
    tilt_error_removed = max(abs(raw_primary - rect_primary), abs(raw_sym - rect_sym), 0.5 * (drift_l + drift_r))

    flags: list[str] = []
    if rect_sym > spec.max_symmetry_diff_deg:
        side = "RIGHT_LOW" if rect_r < rect_l else "LEFT_LOW"
        flags.append(f"ASYMMETRY:{side}")
    if rect_trunk > spec.max_trunk_lean_deg:
        flags.append("TRUNK_COMPENSATION")
    if exercise == "posture_alignment" and rect_primary > spec.target_max_deg:
        flags.append("FORWARD_SLOUCH")

    return FrameMetrics(
        exercise=exercise,  # type: ignore[arg-type]
        left=SideMetrics(
            raw_deg=round(raw_l, 2),
            rectified_deg=round(rect_l, 2),
            drift_removed_deg=round(drift_l, 2),
        ),
        right=SideMetrics(
            raw_deg=round(raw_r, 2),
            rectified_deg=round(rect_r, 2),
            drift_removed_deg=round(drift_r, 2),
        ),
        primary_raw_deg=round(raw_primary, 2),
        primary_rectified_deg=round(rect_primary, 2),
        tilt_error_removed_deg=round(tilt_error_removed, 2),
        raw_symmetry_diff_deg=round(raw_sym, 2),
        rectified_symmetry_diff_deg=round(rect_sym, 2),
        trunk_lean_raw_deg=round(raw_trunk, 2),
        trunk_lean_rectified_deg=round(rect_trunk, 2),
        pitch_deg=round(pitch_deg, 2),
        roll_deg=round(roll_deg, 2),
        tilt_warning=(abs(pitch_deg) > 5.0 or abs(roll_deg) > 5.0),
        form_flags=flags,
    )


def run_tier_a_tilt_verification() -> list[dict]:
    """Run deterministic mathematical matrix proving tilt recovery across standard lean angles."""
    # Upper-body posture & shoulder abduction in upright world coordinates:
    # Arms raised to 90° horizontal in 30° scapular plane so both pitch and roll affect raw camera perspective.
    yaw30 = math.radians(30.0)
    arm_len = 0.52
    dx = arm_len * math.cos(yaw30)
    dz = -arm_len * math.sin(yaw30)

    world_landmarks = {
        LEFT_EAR: LandmarkPoint(x=0.07, y=-0.46, z=0.0),
        RIGHT_EAR: LandmarkPoint(x=-0.07, y=-0.46, z=0.0),
        LEFT_SHOULDER: LandmarkPoint(x=0.18, y=-0.28, z=0.0),
        RIGHT_SHOULDER: LandmarkPoint(x=-0.18, y=-0.28, z=0.0),
        LEFT_ELBOW: LandmarkPoint(x=0.18 + 0.5 * dx, y=-0.28, z=0.5 * dz),
        RIGHT_ELBOW: LandmarkPoint(x=-0.18 - 0.5 * dx, y=-0.28, z=0.5 * dz),
        LEFT_WRIST: LandmarkPoint(x=0.18 + dx, y=-0.28, z=dz),
        RIGHT_WRIST: LandmarkPoint(x=-0.18 - dx, y=-0.28, z=dz),
        LEFT_HIP: LandmarkPoint(x=0.12, y=0.18, z=0.0),
        RIGHT_HIP: LandmarkPoint(x=-0.12, y=0.18, z=0.0),
    }

    cases = [
        ("Tripod Level", 0.0, 0.0),
        ("Notebook Lean", 15.0, 0.0),
        ("Water Bottle Lean", 25.0, 12.0),
        ("Crooked Shelf Tilt", -30.0, -18.0),
    ]

    results = []
    for label, pitch, roll in cases:
        r_world_to_cam = camera_to_world_matrix(pitch, roll).T
        cam_pts = {}
        for idx, pt in world_landmarks.items():
            vec = r_world_to_cam @ np.array([pt.x, pt.y, pt.z], dtype=float)
            cam_pts[idx] = LandmarkPoint(x=float(vec[0]), y=float(vec[1]), z=float(vec[2]))

        arm_metrics = analyze_frame(cam_pts, "shoulder_abduction", pitch_deg=pitch, roll_deg=roll)
        posture_metrics = analyze_frame(cam_pts, "posture_alignment", pitch_deg=pitch, roll_deg=roll)
        results.append(
            {
                "scenario": label,
                "pitch_deg": pitch,
                "roll_deg": roll,
                "expected_arm_deg": 90.0,
                "raw_arm_deg": arm_metrics.primary_raw_deg,
                "rectified_arm_deg": arm_metrics.primary_rectified_deg,
                "raw_symmetry_phantom_deg": arm_metrics.raw_symmetry_diff_deg,
                "rectified_symmetry_diff_deg": arm_metrics.rectified_symmetry_diff_deg,
                "raw_posture_false_slouch_deg": posture_metrics.trunk_lean_raw_deg,
                "rectified_posture_deg": posture_metrics.trunk_lean_rectified_deg,
                "residual_error_deg": round(abs(90.0 - arm_metrics.primary_rectified_deg), 6),
            }
        )
    return results
