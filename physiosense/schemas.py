"""Pydantic schemas for PhysioSense biomechanics analysis and Office Kit reporting."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


ExerciseId = Literal["shoulder_abduction", "elbow_flexion", "posture_alignment"]
LanguageCode = Literal["en", "hi", "te", "ta"]


class LandmarkPoint(BaseModel):
    x: float
    y: float
    z: float
    visibility: float = 1.0


class FrameAnalysisRequest(BaseModel):
    exercise: ExerciseId = "shoulder_abduction"
    landmarks: dict[int, LandmarkPoint]
    pitch_deg: float = Field(0.0, ge=-85.0, le=85.0)
    roll_deg: float = Field(0.0, ge=-85.0, le=85.0)
    timestamp_s: float = Field(0.0, ge=0.0)


class SideMetrics(BaseModel):
    raw_deg: float
    rectified_deg: float
    drift_removed_deg: float


class FrameMetrics(BaseModel):
    exercise: ExerciseId
    left: SideMetrics
    right: SideMetrics
    primary_raw_deg: float
    primary_rectified_deg: float
    tilt_error_removed_deg: float
    raw_symmetry_diff_deg: float
    rectified_symmetry_diff_deg: float
    trunk_lean_raw_deg: float
    trunk_lean_rectified_deg: float
    pitch_deg: float
    roll_deg: float
    tilt_warning: bool
    form_flags: list[str] = Field(default_factory=list)


class FrameSampleSummary(BaseModel):
    t_s: float
    raw_deg: float
    rectified_deg: float
    symmetry_diff_deg: float = 0.0


class SessionReportRequest(BaseModel):
    exercise: ExerciseId = "shoulder_abduction"
    reps_completed: int = Field(0, ge=0)
    peak_rectified_deg: float = 0.0
    mean_symmetry_diff_deg: float = 0.0
    mean_tilt_deg: float = 0.0
    mean_error_removed_deg: float = 0.0
    form_flags: list[str] = Field(default_factory=list)
    samples: list[FrameSampleSummary] = Field(default_factory=list)


class SessionReportResponse(BaseModel):
    exercise_title: str
    origin_notes_markdown: str
    csv_content: str
    summary_stats: dict[str, float | int | str]


class VoiceCueRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=280)
    lang: LanguageCode = "en"
