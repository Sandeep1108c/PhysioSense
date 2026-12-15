# PhysioSense — Zero-Tripod 3D Rehab & Posture Telemetry Co-Pilot

> **Built for iQOO Builders Cup 2026 (`HealthTech` Track) · Team Zero (`Tutika Sandeep`, `Athrava Kanojia`, `Jaydeep Gunji`)**

![PhysioSense Desktop & Mobile Telemetry](docs/hero_desktop.png)

People doing home physiotherapy or desk posture checks lean their phone at `15°–30°` against a water bottle, coffee mug, or laptop edge. Standard 2D/uncalibrated camera pose trackers mistake that camera tilt for asymmetric limbs (up to **`36.0°` phantom left/right asymmetry** at `18°` sideways roll) or false forward slouch (`25.0°` error at `25°` backward lean).

**PhysioSense** fuses on-device **`@mediapipe/tasks-vision` 3D `poseWorldLandmarks`** (`33` keypoints on GPU) with the smartphone's **hardware IMU gravity vector** through a deterministic **`SO(3)` Gravity-Rectification Rotation Matrix ($R_x(\theta_{\text{pitch}}) R_z(\phi_{\text{roll}})$)** — snapping tilted measurements back to true gravity-vertical angles, running deterministic rep/symmetry physics locally, and delivering eyes-free regional audio coaching via **`ElevenLabs Flash v2.5`** (with offline device TTS fallback) plus **`iQOO Office Kit`** `Mirror HUD`, `Super Clipboard`, and `EasyShare` exports.

---

## Quickstart (Local & Docker)

```bash
git clone https://github.com/Sandeep1108c/PhysioSense.git physiosense
cd physiosense
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in any desktop or mobile browser. **Zero API keys required** to test the live **1-Click Tilt Proof** presets (`Bottle Lean 25°`, `Crooked Shelf 18°`, `Desk Posture 24°`), interactive **Phone Tilt Inspector**, and **Session Report**. Set `ELEVENLABS_API_KEY` in a gitignored `.env` file to enable `ElevenLabs Flash v2.5` audio synthesis (cached by SHA-256 hash; falls back cleanly to browser/Android speech synthesis offline).

---

## Architecture

1. **On-Device 3D Vision (`@mediapipe/tasks-vision`):** Extracts `33` 3D `poseWorldLandmarks` in metric hip-centered coordinates at camera frame rate on mobile GPU.
2. **IMU Gravity Rectification (`physiosense/geometry.py`):** Converts `DeviceOrientation` / gravity accelerometer readings into $R = R_x(\theta_{\text{pitch}}) R_z(\phi_{\text{roll}})$ (`det = +1`, $R^T R = I$) to transform tilted camera joints back into world-vertical `(0, +1, 0)` coordinates.
3. **Deterministic Biomechanics & Rep FSM (`physiosense/rep_engine.py`):** Evaluates Shoulder Abduction, Elbow Flexion ROM, and Cervical/Trunk Desk Posture; counts controlled reps; flags rushed tempo (`< 1.2s`), bilateral asymmetry (`> 12°`), and trunk compensation.
4. **Eyes-Free Voice & iQOO Office Kit (`physiosense/voice.py`, `app/main.py`):**
   - **Eyes-Free Audio:** Short corrective cues in **English (`en`), Hindi (`hi`), Telugu (`te`), Tamil (`ta`)** so the user never twists their neck to read a screen mid-rep.
   - **iQOO Office Kit Flow:** Toggle **Mirror HUD** to cast large-font live angles onto your laptop via **Screen Mirror** from `1.5m` away; 1-click **Copy for Origin Notes (`Super Clipboard`)** + **Download ROM CSV (`EasyShare`)**.

---

## Verification Summary (`pytest`)

| Tier | Scope | Command | Outcome |
| :--- | :--- | :--- | :--- |
| **Tier A (Unit & Matrix Math)** | `SO(3)` orthogonality, gravity recovery, `0°/15°/25°/-30°` tilt removal (`<0.01°` residual), `36.0°` phantom asymmetry fix, Rep FSM, FastAPI endpoints | `pytest -v` | Verified locally (`tests/`) |
| **Tier B (Wild Physical Phone + Protractor Protocol)** | Synchronized front-camera recordings against physical protractor benchmarks at `15°–30°` table tilt *(Round 2 hardware phase: Dec 16–20)* | `GET /api/validation/tier-a` | Target protocol scheduled for Round 2 |
