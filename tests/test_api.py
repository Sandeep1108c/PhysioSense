"""FastAPI endpoint tests verifying PWA host, frame analysis, Office Kit report, and offline voice fallback."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from physiosense.presets import _build_pose_world, _project_world_to_tilted_camera

client = TestClient(app)


def test_health_and_metadata_endpoints() -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert "elevenlabs_configured" in body

    ex = client.get("/api/exercises")
    assert ex.status_code == 200
    assert len(ex.json()["exercises"]) == 3

    pr = client.get("/api/presets")
    assert pr.status_code == 200
    assert len(pr.json()["presets"]) == 3


def test_analyze_frame_endpoint() -> None:
    world = _build_pose_world(90.0, 90.0, scapular_yaw_deg=30.0)
    cam = _project_world_to_tilted_camera(world, pitch_deg=25.0, roll_deg=12.0)
    payload = {
        "exercise": "shoulder_abduction",
        "pitch_deg": 25.0,
        "roll_deg": 12.0,
        "timestamp_s": 1.2,
        "landmarks": {str(k): v.model_dump() for k, v in cam.items()},
    }
    res = client.post("/api/analyze-frame", json=payload)
    assert res.status_code == 200
    metrics = res.json()["metrics"]
    assert abs(metrics["primary_rectified_deg"] - 90.0) < 0.05
    assert metrics["tilt_warning"] is True


def test_session_report_office_kit_exports() -> None:
    payload = {
        "exercise": "shoulder_abduction",
        "reps_completed": 5,
        "peak_rectified_deg": 94.2,
        "mean_symmetry_diff_deg": 2.1,
        "mean_tilt_deg": 27.7,
        "mean_error_removed_deg": 18.4,
        "form_flags": [],
        "samples": [
            {"t_s": 0.0, "raw_deg": 42.1, "rectified_deg": 24.0, "symmetry_diff_deg": 1.8},
            {"t_s": 0.5, "raw_deg": 112.6, "rectified_deg": 94.2, "symmetry_diff_deg": 2.1},
        ],
    }
    res = client.post("/api/session/report", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert "iQOO Office Kit Super Clipboard" in body["origin_notes_markdown"]
    assert "raw_camera_deg,imu_rectified_deg" in body["csv_content"]
    assert body["summary_stats"]["reps_completed"] == 5


def test_coach_voice_falls_back_gracefully_without_key(monkeypatch) -> None:
    monkeypatch.setenv("ELEVENLABS_API_KEY", "")
    res = client.post("/api/coach-voice", json={"text": "Good rep 1", "lang": "en"})
    assert res.status_code == 200
    assert res.json()["mode"] == "browser_tts"
