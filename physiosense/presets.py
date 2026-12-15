"""1-click realistic tilted-phone biomechanical trajectories generated via exact 3D camera projections."""

from __future__ import annotations

import math

import numpy as np

from .exercises import (
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from .geometry import analyze_frame, camera_to_world_matrix
from .rep_engine import RepTracker
from .schemas import LandmarkPoint


def _build_pose_world(
    left_arm_deg: float,
    right_arm_deg: float,
    elbow_flex_deg: float = 12.0,
    trunk_slouch_deg: float = 0.0,
    scapular_yaw_deg: float = 30.0,
) -> dict[int, np.ndarray]:
    """Generate an anatomically consistent 3D upper-body skeleton in world coordinates."""
    slouch_rad = math.radians(trunk_slouch_deg)
    # Spine rises from hips (0, 0.20, 0) up toward shoulders; positive slouch tilts forward (-Z) and slightly down.
    mid_hip = np.array([0.0, 0.20, 0.0], dtype=float)
    spine_len = 0.46
    mid_sh = mid_hip + np.array([0.0, -spine_len * math.cos(slouch_rad), -spine_len * math.sin(slouch_rad)])
    neck_vec = np.array([0.0, -0.18 * math.cos(slouch_rad * 1.25), -0.18 * math.sin(slouch_rad * 1.25)])

    l_sh = mid_sh + np.array([0.18, 0.0, 0.0])
    r_sh = mid_sh + np.array([-0.18, 0.0, 0.0])
    l_hp = mid_hip + np.array([0.12, 0.0, 0.0])
    r_hp = mid_hip + np.array([-0.12, 0.0, 0.0])
    l_ear = mid_sh + neck_vec + np.array([0.07, 0.0, 0.0])
    r_ear = mid_sh + neck_vec + np.array([-0.07, 0.0, 0.0])
    nose = mid_sh + neck_vec + np.array([0.0, 0.02, -0.09])

    yaw = math.radians(scapular_yaw_deg)
    u_len, f_len = 0.27, 0.25

    def _arm_joints(shoulder: np.ndarray, elev_deg: float, sign_x: float) -> tuple[np.ndarray, np.ndarray]:
        th = math.radians(elev_deg)
        # Unit direction from gravity down (0, +1, 0) swept outward along ±X with scapular yaw toward -Z
        u_dir = np.array(
            [
                sign_x * math.sin(th) * math.cos(yaw),
                math.cos(th),
                -math.sin(th) * math.sin(yaw),
            ],
            dtype=float,
        )
        elbow = shoulder + u_len * u_dir
        if elbow_flex_deg <= 20.0:
            wrist = elbow + f_len * u_dir
        else:
            # Flex forearm up toward shoulder in sagittal/coronal plane
            flex_rad = math.radians(elbow_flex_deg)
            rot_dir = (
                math.cos(math.pi - flex_rad) * (-u_dir)
                + math.sin(math.pi - flex_rad) * np.array([sign_x * 0.15, -0.85, -0.50])
            )
            rot_dir /= np.linalg.norm(rot_dir)
            wrist = elbow + f_len * rot_dir
        return elbow, wrist

    l_el, l_wr = _arm_joints(l_sh, left_arm_deg, +1.0)
    r_el, r_wr = _arm_joints(r_sh, right_arm_deg, -1.0)

    return {
        NOSE: nose,
        LEFT_EAR: l_ear,
        RIGHT_EAR: r_ear,
        LEFT_SHOULDER: l_sh,
        RIGHT_SHOULDER: r_sh,
        LEFT_ELBOW: l_el,
        RIGHT_ELBOW: r_el,
        LEFT_WRIST: l_wr,
        RIGHT_WRIST: r_wr,
        LEFT_HIP: l_hp,
        RIGHT_HIP: r_hp,
    }


def _project_world_to_tilted_camera(
    world_pts: dict[int, np.ndarray],
    pitch_deg: float,
    roll_deg: float,
) -> dict[int, LandmarkPoint]:
    r_cam = camera_to_world_matrix(pitch_deg, roll_deg).T
    projected: dict[int, LandmarkPoint] = {}
    for idx, pt in world_pts.items():
        v = r_cam @ pt
        projected[idx] = LandmarkPoint(x=round(float(v[0]), 5), y=round(float(v[1]), 5), z=round(float(v[2]), 5))
    return projected


PRESET_META: dict[str, dict] = {
    "bottle_lean_25": {
        "id": "bottle_lean_25",
        "label": "Bottle Lean (25°)",
        "badge": "25° Pitch + 12° Roll",
        "description": "Phone leaned against a water bottle at 25° pitch & 12° roll during Shoulder Raises.",
        "exercise": "shoulder_abduction",
        "pitch_deg": 25.0,
        "roll_deg": 12.0,
    },
    "crooked_shelf_18": {
        "id": "crooked_shelf_18",
        "label": "Crooked Shelf (18° Roll)",
        "badge": "36° Phantom Error Fixed",
        "description": "Phone resting crooked sideways at 18° roll makes symmetric 90° arms look asymmetrical without IMU.",
        "exercise": "shoulder_abduction",
        "pitch_deg": 6.0,
        "roll_deg": 18.0,
    },
    "desk_slouch_check": {
        "id": "desk_slouch_check",
        "label": "Desk Posture (24° Tilt)",
        "badge": "Laptop Desk Test",
        "description": "Phone propped back 24° beside your laptop: uncalibrated flags healthy upright sitting as a 24° slouch.",
        "exercise": "posture_alignment",
        "pitch_deg": 24.0,
        "roll_deg": 0.0,
    },
}


def build_preset_sequence(preset_id: str, lang: str = "en") -> dict:
    if preset_id not in PRESET_META:
        raise ValueError(f"Unknown preset: {preset_id}")
    meta = PRESET_META[preset_id]
    exercise = meta["exercise"]
    pitch = meta["pitch_deg"]
    roll = meta["roll_deg"]

    tracker = RepTracker(exercise=exercise, lang=lang)
    frames = []
    num_frames = 48

    for i in range(num_frames):
        t_s = round(i * 0.12, 2)
        phase = i / (num_frames - 1)

        if preset_id == "bottle_lean_25":
            # Smooth 2-rep lateral raise peaking cleanly around 94°
            wave = 0.5 - 0.5 * math.cos(2.0 * math.pi * 2.0 * phase)
            arm_angle = 20.0 + 74.0 * wave
            world_pts = _build_pose_world(arm_angle, arm_angle, scapular_yaw_deg=35.0)
        elif preset_id == "crooked_shelf_18":
            # Rise cleanly to symmetric 90° horizontal hold in the middle third
            if phase < 0.25:
                arm_angle = 22.0 + 68.0 * (phase / 0.25)
            elif phase < 0.65:
                arm_angle = 90.0
            else:
                arm_angle = 90.0 - 68.0 * ((phase - 0.65) / 0.35)
            world_pts = _build_pose_world(arm_angle, arm_angle, scapular_yaw_deg=15.0)
        else:
            # Desk posture: first half sits completely upright (0-3°), second half slouches forward to 20°
            if phase < 0.45:
                slouch = 2.0 * math.sin(phase * math.pi)
            else:
                slouch = 20.0 * math.sin(((phase - 0.45) / 0.55) * math.pi)
            world_pts = _build_pose_world(16.0, 16.0, trunk_slouch_deg=slouch)

        cam_pts = _project_world_to_tilted_camera(world_pts, pitch, roll)
        metrics = analyze_frame(cam_pts, exercise=exercise, pitch_deg=pitch, roll_deg=roll)
        rep_state = tracker.step(metrics, t_s)
        frames.append(
            {
                "t_s": t_s,
                "landmarks": {str(k): v.model_dump() for k, v in cam_pts.items()},
                "world_landmarks": {
                    str(k): {"x": round(float(v[0]), 5), "y": round(float(v[1]), 5), "z": round(float(v[2]), 5)}
                    for k, v in world_pts.items()
                },
                "metrics": metrics.model_dump(),
                "rep": {
                    "phase": rep_state.phase,
                    "reps_completed": rep_state.reps_completed,
                    "cue_key": rep_state.cue_key,
                    "cue_text": rep_state.cue_text,
                },
            }
        )

    return {
        "preset": meta,
        "frames": frames,
    }


def list_presets_payload() -> list[dict]:
    return list(PRESET_META.values())
