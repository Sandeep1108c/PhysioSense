"""FastAPI backend serving the PhysioSense PWA, IMU biomechanics API, Office Kit exporter, and hybrid voice cues."""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from physiosense import __version__
from physiosense.exercises import EXERCISES, list_exercises_payload
from physiosense.geometry import analyze_frame, run_tier_a_tilt_verification
from physiosense.presets import build_preset_sequence, list_presets_payload
from physiosense.schemas import (
    FrameAnalysisRequest,
    SessionReportRequest,
    SessionReportResponse,
    VoiceCueRequest,
)
from physiosense.voice import has_elevenlabs_key, synthesize_coach_cue

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="PhysioSense",
    description="IMU-Rectified 3D Physiotherapy & Posture Telemetry Co-Pilot",
    version=__version__,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/manifest.json")
async def serve_manifest() -> FileResponse:
    return FileResponse(STATIC_DIR / "manifest.json", media_type="application/manifest+json")


@app.get("/api/health")
async def health_check() -> dict:
    return {
        "status": "ok",
        "service": "physiosense",
        "version": __version__,
        "elevenlabs_configured": has_elevenlabs_key(),
    }


@app.get("/api/exercises")
async def get_exercises() -> dict:
    return {"exercises": list_exercises_payload()}


@app.get("/api/presets")
async def get_presets() -> dict:
    return {"presets": list_presets_payload()}


@app.get("/api/presets/{preset_id}")
async def get_preset_sequence(preset_id: str, lang: str = "en") -> dict:
    try:
        return build_preset_sequence(preset_id, lang=lang)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/analyze-frame")
async def post_analyze_frame(payload: FrameAnalysisRequest) -> dict:
    metrics = analyze_frame(
        landmarks=payload.landmarks,
        exercise=payload.exercise,
        pitch_deg=payload.pitch_deg,
        roll_deg=payload.roll_deg,
    )
    return {"metrics": metrics.model_dump(), "timestamp_s": payload.timestamp_s}


@app.post("/api/session/report", response_model=SessionReportResponse)
async def post_session_report(payload: SessionReportRequest) -> SessionReportResponse:
    spec = EXERCISES[payload.exercise]
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    unique_flags = sorted(set(payload.form_flags))
    flags_text = ", ".join(unique_flags) if unique_flags else "None (clean form)"

    md_lines = [
        f"# PhysioSense Clinical Session Summary ({spec.short_label})",
        f"- **Timestamp:** {generated_at}",
        f"- **Exercise:** {spec.title}",
        f"- **Reps Completed:** {payload.reps_completed}",
        f"- **Peak IMU-Rectified ROM:** {payload.peak_rectified_deg:.1f}° (Target: {spec.target_min_deg:.0f}°–{spec.target_max_deg:.0f}°)",
        f"- **Mean Bilateral Symmetry Diff:** {payload.mean_symmetry_diff_deg:.1f}°",
        f"- **Average Phone Tilt Compensated:** {payload.mean_tilt_deg:.1f}° (Removed up to {payload.mean_error_removed_deg:.1f}° phantom drift)",
        f"- **Form Alerts:** {flags_text}",
        "",
        "_Exported for OriginOS Notes via iQOO Office Kit Super Clipboard_",
    ]
    markdown_summary = "\n".join(md_lines)

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["t_s", "raw_camera_deg", "imu_rectified_deg", "drift_removed_deg", "symmetry_diff_deg"])
    for sample in payload.samples:
        writer.writerow(
            [
                f"{sample.t_s:.2f}",
                f"{sample.raw_deg:.2f}",
                f"{sample.rectified_deg:.2f}",
                f"{abs(sample.raw_deg - sample.rectified_deg):.2f}",
                f"{sample.symmetry_diff_deg:.2f}",
            ]
        )

    return SessionReportResponse(
        exercise_title=spec.title,
        origin_notes_markdown=markdown_summary,
        csv_content=buf.getvalue(),
        summary_stats={
            "reps_completed": payload.reps_completed,
            "peak_rectified_deg": round(payload.peak_rectified_deg, 1),
            "mean_symmetry_diff_deg": round(payload.mean_symmetry_diff_deg, 1),
            "mean_tilt_deg": round(payload.mean_tilt_deg, 1),
            "mean_error_removed_deg": round(payload.mean_error_removed_deg, 1),
            "sample_count": len(payload.samples),
        },
    )


@app.post("/api/coach-voice")
async def post_coach_voice(payload: VoiceCueRequest):
    audio_bytes, source = await synthesize_coach_cue(payload.text, lang=payload.lang)
    if audio_bytes is not None:
        return Response(
            content=audio_bytes,
            media_type="audio/mpeg",
            headers={"X-Voice-Source": source},
        )
    return JSONResponse(
        content={
            "mode": "browser_tts",
            "source": source,
            "text": payload.text,
            "lang": payload.lang,
        }
    )


@app.get("/api/validation/tier-a")
async def get_tier_a_validation() -> dict:
    return {
        "tier": "Tier A — Deterministic Mathematical Tilt Recovery",
        "cases": run_tier_a_tilt_verification(),
    }
