"""Exercise definitions and clinical form-threshold bands for 1.5m home/tabletop demos."""

from __future__ import annotations

from dataclasses import dataclass


# MediaPipe Pose 33-landmark indices used across upper-body & desk posture rehab.
NOSE = 0
LEFT_EAR = 7
RIGHT_EAR = 8
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24


@dataclass(frozen=True)
class ExerciseSpec:
    id: str
    title: str
    short_label: str
    metric_label: str
    how_to: str
    target_min_deg: float
    target_max_deg: float
    start_threshold_deg: float
    peak_threshold_deg: float
    max_symmetry_diff_deg: float
    max_trunk_lean_deg: float
    ideal_direction: str  # "higher" (raise arm / flex) or "lower" (upright posture <= 12)


EXERCISES: dict[str, ExerciseSpec] = {
    "shoulder_abduction": ExerciseSpec(
        id="shoulder_abduction",
        title="Shoulder Abduction (Lateral Arm Raise)",
        short_label="Shoulder Raise",
        metric_label="Arm Elevation",
        how_to="Stand or sit 1.5m away. Raise both arms smoothly out to shoulder height (90°), hold briefly, and lower slowly.",
        target_min_deg=85.0,
        target_max_deg=140.0,
        start_threshold_deg=35.0,
        peak_threshold_deg=82.0,
        max_symmetry_diff_deg=12.0,
        max_trunk_lean_deg=15.0,
        ideal_direction="higher",
    ),
    "elbow_flexion": ExerciseSpec(
        id="elbow_flexion",
        title="Elbow Flexion ROM Goniometer",
        short_label="Elbow ROM",
        metric_label="Elbow Flexion",
        how_to="Keep upper arms steady by your sides and curl both forearms smoothly up toward shoulders.",
        target_min_deg=105.0,
        target_max_deg=150.0,
        start_threshold_deg=35.0,
        peak_threshold_deg=105.0,
        max_symmetry_diff_deg=12.0,
        max_trunk_lean_deg=15.0,
        ideal_direction="higher",
    ),
    "posture_alignment": ExerciseSpec(
        id="posture_alignment",
        title="Cervical & Trunk Desk Posture Check",
        short_label="Desk Posture",
        metric_label="Forward Lean",
        how_to="Prop your phone on your desk beside your laptop. PhysioSense removes bottle-lean tilt to measure true spine angle.",
        target_min_deg=0.0,
        target_max_deg=12.0,
        start_threshold_deg=8.0,
        peak_threshold_deg=15.0,
        max_symmetry_diff_deg=10.0,
        max_trunk_lean_deg=12.0,
        ideal_direction="lower",
    ),
}


def list_exercises_payload() -> list[dict]:
    return [
        {
            "id": ex.id,
            "title": ex.title,
            "short_label": ex.short_label,
            "metric_label": ex.metric_label,
            "how_to": ex.how_to,
            "target_min_deg": ex.target_min_deg,
            "target_max_deg": ex.target_max_deg,
            "max_symmetry_diff_deg": ex.max_symmetry_diff_deg,
            "max_trunk_lean_deg": ex.max_trunk_lean_deg,
            "ideal_direction": ex.ideal_direction,
        }
        for ex in EXERCISES.values()
    ]
