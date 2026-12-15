/* PhysioSense Studio Controller: Sculptural Optical Viewfinder + IMU Horizon + Live Camera + Office Kit */

const POSE_LINKS = [
  [11, 13], [13, 15], [12, 14], [14, 16],
];

const CUE_SAMPLES = {
  en: "Hold at 90 degrees. Keep your shoulders level.",
  hi: "90 डिग्री पर रुकें। अपने कंधों को सीधा रखें।",
  te: "90 డిగ్రీల వద్ద పట్టుకోండి. మీ భుజాలను సమానంగా ఉంచండి.",
  ta: "90 டிகிரியில் பிடிக்கவும். உங்கள் தோள்களை நேராக வைத்திருங்கள்.",
};

const state = {
  view: "coach",
  mode: "preset", // "preset" | "camera"
  presetId: "bottle_lean_25",
  exercise: "shoulder_abduction",
  lang: "en",
  pitchDeg: 25,
  rollDeg: 12,
  playing: true,
  showRawGhost: true,
  muted: false,
  frames: [],
  frameIndex: 0,
  timerId: null,
  history: [],
  repsCompleted: 0,
  peakRectDeg: 0,
  formFlags: new Set(),
  lastCueSpoken: "",
  lastCueTimeMs: 0,
  cameraStream: null,
  poseLandmarker: null,
  rafId: null,
  liveRepPhase: "ready",
  imuBound: false,
};

const el = (id) => document.getElementById(id);

/* --- Exact Client-Side SO(3) IMU Gravity-Rectification Geometry --- */
function toRad(deg) { return (deg * Math.PI) / 180; }
function toDeg(rad) { return (rad * 180) / Math.PI; }

function rotMatrix(pitchDeg, rollDeg) {
  const t = toRad(pitchDeg);
  const p = toRad(rollDeg);
  const ct = Math.cos(t), st = Math.sin(t);
  const cp = Math.cos(p), sp = Math.sin(p);
  return [
    [cp, -sp, 0],
    [ct * sp, ct * cp, -st],
    [st * sp, st * cp, ct],
  ];
}

function matVec(m, v) {
  return [
    m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
    m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
    m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
  ];
}

function vecSub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function vecMid(a, b) { return [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5]; }
function vecNorm(v) { return Math.hypot(v[0], v[1], v[2]); }

function angleBetweenDeg(a, b) {
  const na = vecNorm(a), nb = vecNorm(b);
  if (na < 1e-7 || nb < 1e-7) return 0;
  const dot = Math.max(-1, Math.min(1, (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (na * nb)));
  return toDeg(Math.acos(dot));
}

function computeFrameClientMetrics(worldPtsMap, exercise, pitchDeg, rollDeg) {
  const R = rotMatrix(pitchDeg, rollDeg);
  const RT = [
    [R[0][0], R[1][0], R[2][0]],
    [R[0][1], R[1][1], R[2][1]],
    [R[0][2], R[1][2], R[2][2]],
  ];

  const rawPts = {};
  const rectPts = {};
  for (const [k, pt] of Object.entries(worldPtsMap)) {
    const v = [pt.x, pt.y, pt.z];
    if (state.mode === "preset") {
      rectPts[k] = v;
      rawPts[k] = matVec(RT, v);
    } else {
      rawPts[k] = v;
      rectPts[k] = matVec(R, v);
    }
  }

  const measure = (pts) => {
    const lSh = pts[11] || [0.18, -0.28, 0], rSh = pts[12] || [-0.18, -0.28, 0];
    const lHp = pts[23] || [0.12, 0.18, 0], rHp = pts[24] || [-0.12, 0.18, 0];
    const midSh = vecMid(lSh, rSh), midHp = vecMid(lHp, rHp);
    const trunk = angleBetweenDeg(vecSub(midSh, midHp), [0, -1, 0]);
    if (exercise === "elbow_flexion") {
      const lEl = pts[13] || lSh, rEl = pts[14] || rSh;
      const lWr = pts[15] || lEl, rWr = pts[16] || rEl;
      const lFlex = Math.max(0, 180 - angleBetweenDeg(vecSub(lSh, lEl), vecSub(lWr, lEl)));
      const rFlex = Math.max(0, 180 - angleBetweenDeg(vecSub(rSh, rEl), vecSub(rWr, rEl)));
      return { left: lFlex, right: rFlex, trunk, primary: 0.5 * (lFlex + rFlex) };
    }
    if (exercise === "posture_alignment") {
      const lEar = pts[7] || [0.07, -0.46, 0], rEar = pts[8] || [-0.07, -0.46, 0];
      const midEar = vecMid(lEar, rEar);
      const cervical = angleBetweenDeg(vecSub(midEar, midSh), [0, -1, 0]);
      return { left: trunk, right: cervical, trunk, primary: Math.max(trunk, cervical) };
    }
    const lWr = pts[15] || pts[13] || lSh, rWr = pts[16] || pts[14] || rSh;
    const lElev = angleBetweenDeg(vecSub(lWr, lSh), [0, 1, 0]);
    const rElev = angleBetweenDeg(vecSub(rWr, rSh), [0, 1, 0]);
    return { left: lElev, right: rElev, trunk, primary: 0.5 * (lElev + rElev) };
  };

  const raw = measure(rawPts);
  const rect = measure(rectPts);
  const rawSym = Math.abs(raw.left - raw.right);
  const rectSym = Math.abs(rect.left - rect.right);
  const driftRemoved = Math.max(
    Math.abs(raw.primary - rect.primary),
    Math.abs(rawSym - rectSym),
    0.5 * (Math.abs(raw.left - rect.left) + Math.abs(raw.right - rect.right))
  );

  return { raw, rect, rawSym, rectSym, driftRemoved, rawPts, rectPts };
}

/* --- Sculptural Optical Viewfinder Renderer --- */
function project2D(pt3, cx, cy, scale) {
  const depth = 2.45 + pt3[2];
  const f = 2.45 / Math.max(1.0, depth);
  return [cx + pt3[0] * scale * f, cy + pt3[1] * scale * f];
}

function drawCapsule(ctx, p1, p2, width, fill, stroke, lw = 1.5) {
  const dx = p2[0] - p1[0], dy = p2[1] - p1[1];
  const len = Math.hypot(dx, dy);
  if (len < 1) return;
  const ang = Math.atan2(dy, dx);
  ctx.save();
  ctx.translate(p1[0], p1[1]);
  ctx.rotate(ang);
  ctx.beginPath();
  ctx.roundRect(-width * 0.35, -width * 0.5, len + width * 0.7, width, width * 0.5);
  if (fill) {
    ctx.fillStyle = fill;
    ctx.fill();
  }
  if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lw;
    ctx.stroke();
  }
  ctx.restore();
}

function drawGoniometerArc(ctx, shPt, wrPt, radius, startDownAngle) {
  const dx = wrPt[0] - shPt[0], dy = wrPt[1] - shPt[1];
  const armAngle = Math.atan2(dy, dx);
  const plumbAngle = Math.PI / 2;

  ctx.save();
  // Faint calibration dial ring
  ctx.beginPath();
  ctx.arc(shPt[0], shPt[1], radius * 0.72, 0, Math.PI * 2);
  ctx.strokeStyle = "rgba(128, 213, 203, 0.20)";
  ctx.lineWidth = 1;
  ctx.stroke();

  // Vertical plumb dashed reference line
  ctx.beginPath();
  ctx.setLineDash([3, 4]);
  ctx.moveTo(shPt[0], shPt[1]);
  ctx.lineTo(shPt[0], shPt[1] + radius * 1.15);
  ctx.strokeStyle = "rgba(148, 163, 184, 0.38)";
  ctx.lineWidth = 1.1;
  ctx.stroke();

  // Active sweep arc between vertical down and raised arm
  ctx.beginPath();
  const anticlockwise = dx >= 0; // Right canvas side sweeps up counter-clockwise from +Y down
  ctx.arc(shPt[0], shPt[1], radius, plumbAngle, armAngle, anticlockwise);
  ctx.strokeStyle = "rgba(156, 242, 232, 0.65)";
  ctx.lineWidth = 1.6;
  ctx.stroke();
  ctx.restore();
}

function drawSculpturalBody(ctx, pts, cx, cy, scale) {
  const p = (idx) => pts[idx] ? project2D(pts[idx], cx, cy, scale) : null;
  const nose = p(0), lEar = p(7), rEar = p(8);
  const lSh = p(11), rSh = p(12);
  const lEl = p(13), rEl = p(14);
  const lWr = p(15), rWr = p(16);
  const lHp = p(23), rHp = p(24);
  if (!lSh || !rSh || !lHp || !rHp) return;

  // Sculpted torso silhouette
  ctx.save();
  ctx.beginPath();
  const torsoTopL = [lSh[0] + (rSh[0] - lSh[0]) * 0.04, lSh[1] - 12];
  const torsoTopR = [rSh[0] - (rSh[0] - lSh[0]) * 0.04, rSh[1] - 12];
  ctx.moveTo(torsoTopL[0], torsoTopL[1]);
  ctx.quadraticCurveTo(0.5 * (lSh[0] + rSh[0]), lSh[1] - 20, torsoTopR[0], torsoTopR[1]);
  ctx.lineTo(rHp[0], rHp[1] + 8);
  ctx.quadraticCurveTo(0.5 * (lHp[0] + rHp[0]), lHp[1] + 18, lHp[0], lHp[1] + 8);
  ctx.closePath();
  ctx.fillStyle = "rgba(128, 213, 203, 0.08)";
  ctx.fill();
  ctx.strokeStyle = "rgba(128, 213, 203, 0.55)";
  ctx.lineWidth = 1.6;
  ctx.stroke();

  // Subtle lower legs suggestion for grounding
  ctx.strokeStyle = "rgba(128, 213, 203, 0.28)";
  ctx.lineWidth = 2.2;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(lHp[0] - 12, lHp[1] + 12); ctx.lineTo(lHp[0] - 18, lHp[1] + 95);
  ctx.moveTo(rHp[0] + 12, rHp[1] + 12); ctx.lineTo(rHp[0] + 18, rHp[1] + 95);
  ctx.stroke();

  // Sculpted head
  const headCenter = lEar && rEar ? [0.5 * (lEar[0] + rEar[0]), 0.5 * (lEar[1] + rEar[1]) - 6] : [0.5 * (lSh[0] + rSh[0]), lSh[1] - 58];
  ctx.beginPath();
  ctx.arc(headCenter[0], headCenter[1], 24, 0, Math.PI * 2);
  ctx.fillStyle = "rgba(128, 213, 203, 0.08)";
  ctx.fill();
  ctx.strokeStyle = "rgba(128, 213, 203, 0.65)";
  ctx.lineWidth = 1.6;
  ctx.stroke();
  ctx.restore();

  // Goniometer shoulder arcs
  if (lWr) drawGoniometerArc(ctx, lSh, lWr, 52);
  if (rWr) drawGoniometerArc(ctx, rSh, rWr, 52);

  // Arms: soft outer sleeve + luminous core line + joint anchors
  for (const [a, b] of POSE_LINKS) {
    const pa = p(a), pb = p(b);
    if (!pa || !pb) continue;
    drawCapsule(ctx, pa, pb, 12, "rgba(156, 242, 232, 0.09)", null);
    ctx.save();
    ctx.strokeStyle = "#9CF2E8";
    ctx.lineWidth = 2.8;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(pa[0], pa[1]);
    ctx.lineTo(pb[0], pb[1]);
    ctx.stroke();
    ctx.restore();
  }

  for (const pt of [lSh, rSh, lEl, rEl, lWr, rWr]) {
    if (!pt) continue;
    ctx.beginPath();
    ctx.arc(pt[0], pt[1], 4.5, 0, Math.PI * 2);
    ctx.fillStyle = pt === lSh || pt === rSh ? "#9CF2E8" : "#5EEAD4";
    ctx.fill();
  }
}

function renderStage(computed) {
  const canvas = el("poseCanvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const cx = w * 0.5, cy = h * 0.50;
  const scale = state.mode === "preset" ? 375 : 310;

  // Faint crimson ghost skeleton (uncalibrated tilted camera perspective)
  if (state.showRawGhost) {
    ctx.save();
    ctx.strokeStyle = "rgba(252, 165, 165, 0.36)";
    ctx.lineWidth = 1.8;
    ctx.setLineDash([5, 5]);
    for (const [a, b] of [[11, 13], [13, 15], [12, 14], [14, 16], [11, 12], [11, 23], [12, 24], [23, 24]]) {
      const pa = computed.rawPts[a], pb = computed.rawPts[b];
      if (!pa || !pb) continue;
      const [x1, y1] = project2D(pa, cx, cy, scale);
      const [x2, y2] = project2D(pb, cx, cy, scale);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }
    ctx.restore();
  }

  drawSculpturalBody(ctx, computed.rectPts, cx, cy, scale);
}

/* --- UI & Horizon Sync --- */
function updateHorizonDial() {
  const svg = el("horizonSvg");
  if (!svg) return;
  svg.style.transform = `translateY(${state.pitchDeg * 0.35}px) rotate(${state.rollDeg}deg)`;
}

function updateTelemetryUI(computed, repCount, cueText) {
  const { raw, rect, rawSym, rectSym, driftRemoved } = computed;
  el("valRawAngle").textContent = `${raw.primary.toFixed(1)}°`;
  el("valRectAngle").textContent = `${rect.primary.toFixed(1)}°`;
  el("badgeDriftRemoved").querySelector("span").textContent = `${driftRemoved.toFixed(1)}° Tilt Removed`;
  el("calloutValue").textContent = `${rect.primary.toFixed(1)}°`;

  const tiltTotal = Math.round(Math.hypot(state.pitchDeg, state.rollDeg));
  el("headerImuText").textContent = tiltTotal > 2 ? `IMU Locked · ${tiltTotal}°` : "IMU Locked · Level";
  el("stageStatusChip").textContent = state.mode === "camera"
    ? `Live Camera · ${state.pitchDeg}° Pitch / ${state.rollDeg}° Roll`
    : `Optical Simulation · ${state.pitchDeg}° Pitch / ${state.rollDeg}° Roll`;

  el("kpiRectPrimary").textContent = `${rect.primary.toFixed(1)}°`;
  el("kpiReps").textContent = String(repCount);
  el("symDiffBadge").textContent = `Symmetry Diff: ${rectSym.toFixed(1)}° (Raw Uncalibrated: ${rawSym.toFixed(1)}°)`;

  const maxScale = state.exercise === "posture_alignment" ? 45 : 155;
  el("barLeft").style.width = `${Math.min(100, (rect.left / maxScale) * 100)}%`;
  el("barRight").style.width = `${Math.min(100, (rect.right / maxScale) * 100)}%`;
  el("valLeft").textContent = `${rect.left.toFixed(1)}°`;
  el("valRight").textContent = `${rect.right.toFixed(1)}°`;

  const formChip = el("formStatusChip");
  const hasAsym = rectSym > 12 && state.exercise !== "posture_alignment";
  const hasSlouch = state.exercise === "posture_alignment" && rect.primary > 12;
  if (hasAsym) {
    formChip.className = "form-badge warn";
    formChip.textContent = "Asymmetry Alert";
    state.formFlags.add("ASYMMETRY");
  } else if (hasSlouch) {
    formChip.className = "form-badge warn";
    formChip.textContent = "Forward Slouch";
    state.formFlags.add("FORWARD_SLOUCH");
  } else {
    formChip.className = "form-badge ok";
    formChip.textContent = "Clean Form";
  }

  updateHorizonDial();

  el("mirrorBigAngle").textContent = `${rect.primary.toFixed(1)}°`;
  el("mirrorComparePill").textContent = `Uncalibrated Raw: ${raw.primary.toFixed(1)}° · IMU Fixed ${driftRemoved.toFixed(1)}° Drift`;
  el("mirrorReps").textContent = String(repCount);
  el("mirrorSym").textContent = `${rectSym.toFixed(1)}°`;
  el("mirrorForm").textContent = formChip.textContent;

  if (cueText) {
    el("cueTranscript").textContent = `"${cueText}"`;
    el("mirrorCueText").textContent = `"${cueText}"`;
  }
}

/* --- Hybrid Audio Coach --- */
async function triggerVoiceCue(text) {
  if (!text || state.muted) return;
  const now = Date.now();
  if (text === state.lastCueSpoken && now - state.lastCueTimeMs < 3500) return;
  state.lastCueSpoken = text;
  state.lastCueTimeMs = now;
  el("cueTranscript").textContent = `"${text}"`;
  el("mirrorCueText").textContent = `"${text}"`;

  try {
    const res = await fetch("/api/coach-voice", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, lang: state.lang }),
    });
    const ctype = res.headers.get("content-type") || "";
    if (ctype.includes("audio/mpeg")) {
      const source = res.headers.get("X-Voice-Source") || "elevenlabs";
      el("voiceSourceBadge").textContent = source === "elevenlabs_cached" ? "ElevenLabs (Cached)" : "ElevenLabs Flash v2.5";
      const blob = await res.blob();
      const audio = new Audio(URL.createObjectURL(blob));
      audio.play().catch(() => {});
      return;
    }
  } catch (_) {}

  el("voiceSourceBadge").textContent = "Offline Device TTS";
  if ("speechSynthesis" in window) {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    const langMap = { en: "en-IN", hi: "hi-IN", te: "te-IN", ta: "ta-IN" };
    utter.lang = langMap[state.lang] || "en-US";
    window.speechSynthesis.speak(utter);
  }
}

/* --- Presets & Playback --- */
async function loadPreset(presetId) {
  stopLiveCamera();
  state.mode = "preset";
  state.presetId = presetId;
  state.history = [];
  state.formFlags.clear();

  document.querySelectorAll(".scenario-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.preset === presetId);
  });

  const res = await fetch(`/api/presets/${presetId}?lang=${state.lang}`);
  const data = await res.json();
  state.frames = data.frames || [];
  state.exercise = data.preset.exercise;
  state.pitchDeg = data.preset.pitch_deg;
  state.rollDeg = data.preset.roll_deg;

  el("sliderPitch").value = state.pitchDeg;
  el("sliderRoll").value = state.rollDeg;
  el("lblPitch").textContent = `${state.pitchDeg >= 0 ? "+" : ""}${state.pitchDeg}°`;
  el("lblRoll").textContent = `${state.rollDeg >= 0 ? "+" : ""}${state.rollDeg}°`;

  document.querySelectorAll(".seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.ex === state.exercise);
  });
  updateExerciseCopy();

  state.history = state.frames.map((f) => ({
    t_s: f.t_s,
    raw_deg: f.metrics.primary_raw_deg,
    rectified_deg: f.metrics.primary_rectified_deg,
    symmetry_diff_deg: f.metrics.rectified_symmetry_diff_deg,
  }));
  state.repsCompleted = state.frames.length ? state.frames[state.frames.length - 1].rep.reps_completed : 0;

  state.frameIndex = Math.min(12, Math.max(0, state.frames.length - 1));
  stepPresetFrame(false);
  startPresetLoop();
}

function stepPresetFrame(advance = true) {
  if (!state.frames.length || state.mode !== "preset") return;
  const f = state.frames[state.frameIndex];
  const worldMap = {};
  for (const [k, pt] of Object.entries(f.world_landmarks)) {
    worldMap[Number(k)] = pt;
  }
  const computed = computeFrameClientMetrics(worldMap, state.exercise, state.pitchDeg, state.rollDeg);
  renderStage(computed);
  updateTelemetryUI(computed, f.rep.reps_completed, f.rep.cue_text);
  if (advance) {
    state.frameIndex = (state.frameIndex + 1) % state.frames.length;
  }
}

function startPresetLoop() {
  if (state.timerId) clearInterval(state.timerId);
  state.timerId = setInterval(() => {
    if (state.playing && state.mode === "preset") {
      stepPresetFrame(true);
    }
  }, 120);
}

/* --- Live Camera + MediaPipe GPU + Hardware IMU --- */
function bindImuSensors() {
  if (state.imuBound) return;
  state.imuBound = true;
  if (typeof DeviceOrientationEvent !== "undefined" && typeof DeviceOrientationEvent.requestPermission === "function") {
    DeviceOrientationEvent.requestPermission().catch(() => {});
  }
  window.addEventListener("deviceorientation", (ev) => {
    if (ev.beta === null || ev.gamma === null) return;
    const p = Math.max(-45, Math.min(45, Math.round(90 - ev.beta)));
    const r = Math.max(-45, Math.min(45, Math.round(ev.gamma)));
    state.pitchDeg = p;
    state.rollDeg = r;
    el("sliderPitch").value = p;
    el("sliderRoll").value = r;
    el("lblPitch").textContent = `${p >= 0 ? "+" : ""}${p}°`;
    el("lblRoll").textContent = `${r >= 0 ? "+" : ""}${r}°`;
    updateHorizonDial();
  });
}

async function startLiveCamera() {
  bindImuSensors();
  const btn = el("btnStartCamera");
  el("cameraBtnLabel").textContent = "Loading GPU Pose...";
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    state.cameraStream = stream;
    const video = el("webcamVideo");
    video.srcObject = stream;
    video.classList.remove("hidden");
    await video.play();

    if (!state.poseLandmarker) {
      const vision = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/+esm");
      const fileset = await vision.FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm"
      );
      state.poseLandmarker = await vision.PoseLandmarker.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
          delegate: "GPU",
        },
        runningMode: "VIDEO",
        numPoses: 1,
      });
    }

    state.mode = "camera";
    state.history = [];
    state.repsCompleted = 0;
    btn.classList.add("live-on");
    el("cameraBtnLabel").textContent = "Stop Camera";
    document.querySelectorAll(".scenario-btn").forEach((b) => b.classList.remove("active"));
    runCameraLoop();
  } catch (err) {
    el("cameraBtnLabel").textContent = "Start Live Camera";
    el("stageStatusChip").textContent = "Camera unavailable — Demo Active";
  }
}

function stopLiveCamera() {
  if (state.rafId) cancelAnimationFrame(state.rafId);
  state.rafId = null;
  if (state.cameraStream) {
    state.cameraStream.getTracks().forEach((t) => t.stop());
    state.cameraStream = null;
  }
  el("webcamVideo").classList.add("hidden");
  el("btnStartCamera").classList.remove("live-on");
  el("cameraBtnLabel").textContent = "Start Live Camera";
}

function runCameraLoop() {
  const video = el("webcamVideo");
  const loop = () => {
    if (state.mode !== "camera") return;
    if (video.readyState >= 2 && state.poseLandmarker) {
      const res = state.poseLandmarker.detectForVideo(video, performance.now());
      if (res.worldLandmarks && res.worldLandmarks.length > 0) {
        const wMap = {};
        res.worldLandmarks[0].forEach((pt, idx) => { wMap[idx] = pt; });
        const computed = computeFrameClientMetrics(wMap, state.exercise, state.pitchDeg, state.rollDeg);

        const angle = computed.rect.primary;
        if (state.liveRepPhase === "ready" && angle > 82) {
          state.liveRepPhase = "hold";
        } else if (state.liveRepPhase === "hold" && angle < 35) {
          state.liveRepPhase = "ready";
          state.repsCompleted += 1;
          triggerVoiceCue(`Good rep ${state.repsCompleted}. Controlled pace.`);
        }
        state.peakRectDeg = Math.max(state.peakRectDeg, angle);
        state.history.push({
          t_s: Number((state.history.length * 0.05).toFixed(2)),
          raw_deg: Number(computed.raw.primary.toFixed(2)),
          rectified_deg: Number(computed.rect.primary.toFixed(2)),
          symmetry_diff_deg: Number(computed.rectSym.toFixed(2)),
        });
        if (state.history.length > 160) state.history.shift();
        renderStage(computed);
        updateTelemetryUI(computed, state.repsCompleted, null);
      }
    }
    state.rafId = requestAnimationFrame(loop);
  };
  state.rafId = requestAnimationFrame(loop);
}

/* --- View 2: Light Studio Session Report --- */
function renderSessionChart(samples) {
  const svg = el("sessionChartSvg");
  el("reportSampleCount").textContent = `${samples.length} frames`;
  if (!samples.length) {
    svg.innerHTML = `<text x="340" y="115" fill="#64748B" text-anchor="middle" font-size="13">Run a demo or camera session to plot IMU correction</text>`;
    return;
  }

  const W = 680, H = 230, padL = 44, padR = 16, padT = 16, padB = 28;
  const maxVal = Math.max(120, ...samples.map((s) => Math.max(s.raw_deg, s.rectified_deg)));
  const toX = (i) => padL + (i / Math.max(1, samples.length - 1)) * (W - padL - padR);
  const toY = (v) => padT + (1 - v / maxVal) * (H - padT - padB);

  const rawPath = samples.map((s, i) => `${i === 0 ? "M" : "L"}${toX(i).toFixed(1)},${toY(s.raw_deg).toFixed(1)}`).join(" ");
  const rectPath = samples.map((s, i) => `${i === 0 ? "M" : "L"}${toX(i).toFixed(1)},${toY(s.rectified_deg).toFixed(1)}`).join(" ");
  const rectArea = `${rectPath} L${toX(samples.length - 1).toFixed(1)},${toY(0).toFixed(1)} L${toX(0).toFixed(1)},${toY(0).toFixed(1)} Z`;

  let grid = "";
  for (const val of [0, 30, 60, 90, 120]) {
    if (val > maxVal) continue;
    const y = toY(val).toFixed(1);
    grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#E5E7EB" stroke-width="1"/>`;
    grid += `<text x="${padL - 8}" y="${Number(y) + 4}" fill="#64748B" font-size="10" font-family="JetBrains Mono" text-anchor="end">${val}°</text>`;
  }

  svg.innerHTML = `
    ${grid}
    <path d="${rectArea}" fill="rgba(15, 118, 110, 0.08)" />
    <path d="${rawPath}" fill="none" stroke="#DC2626" stroke-width="2" stroke-dasharray="5 4"/>
    <path d="${rectPath}" fill="none" stroke="#0F766E" stroke-width="3"/>
  `;
}

async function refreshReportView() {
  const samples = state.history.slice(-120);
  const peakRect = samples.length ? Math.max(...samples.map((s) => s.rectified_deg)) : state.peakRectDeg;
  const meanSym = samples.length ? samples.reduce((a, b) => a + b.symmetry_diff_deg, 0) / samples.length : 0;
  const meanRemoved = samples.length ? samples.reduce((a, b) => a + Math.abs(b.raw_deg - b.rectified_deg), 0) / samples.length : 0;

  renderSessionChart(samples);

  const [repRes, tierRes] = await Promise.all([
    fetch("/api/session/report", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        exercise: state.exercise,
        reps_completed: state.repsCompleted,
        peak_rectified_deg: Number(peakRect.toFixed(1)),
        mean_symmetry_diff_deg: Number(meanSym.toFixed(1)),
        mean_tilt_deg: Number(Math.hypot(state.pitchDeg, state.rollDeg).toFixed(1)),
        mean_error_removed_deg: Number(meanRemoved.toFixed(1)),
        form_flags: Array.from(state.formFlags),
        samples,
      }),
    }),
    fetch("/api/validation/tier-a"),
  ]);

  const repData = await repRes.json();
  el("originNotesPreview").textContent = repData.origin_notes_markdown;
  state.latestReport = repData;

  const tierData = await tierRes.json();
  el("tierATableBody").innerHTML = (tierData.cases || []).map((c) => `
    <tr>
      <td><strong>${c.scenario}</strong></td>
      <td class="mono-num">${c.pitch_deg}° / ${c.roll_deg}°</td>
      <td class="mono-num" style="color:#DC2626">${c.raw_arm_deg.toFixed(1)}°</td>
      <td class="mono-num" style="color:#0F766E"><strong>${c.rectified_arm_deg.toFixed(1)}°</strong></td>
      <td class="mono-num">${c.raw_symmetry_phantom_deg.toFixed(1)}° → ${c.rectified_symmetry_diff_deg.toFixed(1)}°</td>
      <td class="mono-num">${c.raw_posture_false_slouch_deg.toFixed(1)}° → ${c.rectified_posture_deg.toFixed(1)}°</td>
      <td class="mono-num">${c.residual_error_deg.toFixed(4)}°</td>
    </tr>
  `).join("");
}

function updateExerciseCopy() {
  const map = {
    shoulder_abduction: ["Arm Elevation", "Shoulder Abduction", "Left Symmetry", "Right Symmetry"],
    elbow_flexion: ["Elbow Flexion", "Elbow Flexion ROM", "Left Elbow", "Right Elbow"],
    posture_alignment: ["Forward Lean", "Desk Posture Check", "Trunk Lean", "Cervical Tilt"],
  };
  const [mLabel, mirrorTitle, lLab, rLab] = map[state.exercise] || map.shoulder_abduction;
  el("primaryMetricLabel").textContent = mLabel;
  el("mirrorExTitle").textContent = mirrorTitle;
  el("leftLabel").textContent = lLab;
  el("rightLabel").textContent = rLab;
}

function switchView(viewName) {
  state.view = viewName;
  el("tabCoach").classList.toggle("active", viewName === "coach");
  el("tabReport").classList.toggle("active", viewName === "report");
  el("viewCoach").classList.toggle("active", viewName === "coach");
  el("viewReport").classList.toggle("active", viewName === "report");
  if (viewName === "report") refreshReportView();
}

/* --- Event Bindings --- */
document.addEventListener("DOMContentLoaded", async () => {
  el("tabCoach").addEventListener("click", () => switchView("coach"));
  el("tabReport").addEventListener("click", () => switchView("report"));

  document.querySelectorAll(".scenario-btn").forEach((btn) => {
    btn.addEventListener("click", () => loadPreset(btn.dataset.preset));
  });

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.exercise = btn.dataset.ex;
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      updateExerciseCopy();
      if (state.mode === "preset") stepPresetFrame(false);
    });
  });

  el("btnStartCamera").addEventListener("click", () => {
    if (state.mode === "camera") loadPreset(state.presetId);
    else startLiveCamera();
  });

  el("btnPlayPause").addEventListener("click", () => {
    state.playing = !state.playing;
    el("iconPause").classList.toggle("hidden", !state.playing);
    el("iconPlay").classList.toggle("hidden", state.playing);
    el("playPauseLabel").textContent = state.playing ? "Pause" : "Play";
  });

  el("chkShowRaw").addEventListener("change", (e) => {
    state.showRawGhost = e.target.checked;
    if (state.mode === "preset") stepPresetFrame(false);
  });

  const onTiltSlide = () => {
    state.pitchDeg = Number(el("sliderPitch").value);
    state.rollDeg = Number(el("sliderRoll").value);
    el("lblPitch").textContent = `${state.pitchDeg >= 0 ? "+" : ""}${state.pitchDeg}°`;
    el("lblRoll").textContent = `${state.rollDeg >= 0 ? "+" : ""}${state.rollDeg}°`;
    if (state.mode === "preset") stepPresetFrame(false);
    updateHorizonDial();
  };
  el("sliderPitch").addEventListener("input", onTiltSlide);
  el("sliderRoll").addEventListener("input", onTiltSlide);
  el("btnSensorRead").addEventListener("click", bindImuSensors);

  document.querySelectorAll(".lang-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.lang = btn.dataset.lang;
      document.querySelectorAll(".lang-btn").forEach((b) => b.classList.toggle("active", b === btn));
      el("cueTranscript").textContent = `"${CUE_SAMPLES[state.lang]}"`;
    });
  });

  el("btnToggleMute").addEventListener("click", () => {
    state.muted = !state.muted;
    el("btnToggleMute").textContent = state.muted ? "Muted" : "Mute";
  });

  el("btnTestCue").addEventListener("click", () => triggerVoiceCue(CUE_SAMPLES[state.lang]));
  el("btnMirrorHud").addEventListener("click", () => el("mirrorOverlay").classList.remove("hidden"));
  el("btnExitMirror").addEventListener("click", () => el("mirrorOverlay").classList.add("hidden"));

  el("btnCopyOriginNotes").addEventListener("click", async () => {
    if (!state.latestReport) await refreshReportView();
    const md = state.latestReport?.origin_notes_markdown || "";
    try { await navigator.clipboard.writeText(md); } catch (_) {}
    el("copyStatusChip").textContent = "Copied";
  });

  el("btnDownloadCsv").addEventListener("click", async () => {
    if (!state.latestReport) await refreshReportView();
    const csvText = state.latestReport?.csv_content || "";
    const blob = new Blob([csvText], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `physiosense_${state.exercise}_rom.csv`;
    a.click();
  });

  const urlParams = new URLSearchParams(window.location.search);
  if (urlParams.get("paused") === "1") {
    state.playing = false;
    el("iconPause").classList.add("hidden");
    el("iconPlay").classList.remove("hidden");
    el("playPauseLabel").textContent = "Play";
  }

  await loadPreset("bottle_lean_25");
  if (window.location.hash === "#report" || urlParams.get("view") === "report") {
    switchView("report");
  }
});
