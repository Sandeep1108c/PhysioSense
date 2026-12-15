"""Deterministic rep-phase Finite State Machine and multilingual eyes-free voice cue generator."""

from __future__ import annotations

from dataclasses import dataclass

from .exercises import EXERCISES
from .schemas import FrameMetrics

VOICE_CUES: dict[str, dict[str, str]] = {
    "en": {
        "rep_good": "Good rep {n}. Controlled pace.",
        "rushed": "Slow down slightly on the way down.",
        "asymmetry": "Lift your {side} arm a little higher to match sides.",
        "trunk_lean": "Keep your chest tall without leaning sideways.",
        "incomplete_rom": "Try lifting a little closer to shoulder height.",
        "slouch": "Sit tall and bring your ears back over your shoulders.",
        "tilt_locked": "Phone tilt detected and auto-corrected. You are ready.",
    },
    "hi": {
        "rep_good": "बहुत अच्छा रैप {n}। गति संतुलित रखें।",
        "rushed": "नीचे लाते समय थोड़ा धीमे चलें।",
        "asymmetry": "दोनों हाथ बराबर रखने के लिए {side} हाथ थोड़ा ऊपर उठाएं।",
        "trunk_lean": "कमर सीधी रखें, शरीर को एक तरफ न झुकाएं।",
        "incomplete_rom": "हाथ थोड़ा और कंधे की ऊंचाई तक उठाएं।",
        "slouch": "सीधे बैठें और सिर को कंधों के ऊपर रखें।",
        "tilt_locked": "फ़ोन का झुकाव अपने आप ठीक हो गया है। शुरू करें।",
    },
    "te": {
        "rep_good": "బాగుంది, రెప్ {n}. వేగం నియంత్రణలో ఉంచండి.",
        "rushed": "చేయి దించేటప్పుడు కొంచెం నెమ్మదిగా చేయండి.",
        "asymmetry": "రెండు భుజాలు సమానంగా ఉండేలా {side} చేతిని కొద్దిగా పైకి ఎత్తండి.",
        "trunk_lean": "వీపు నిటారుగా ఉంచండి, పక్కకు వంగకండి.",
        "incomplete_rom": "భుజం ఎత్తు వరకు ఇంకొంచెం పైకి ఎత్తండి.",
        "slouch": "నిటారుగా కూర్చోండి, తలను భుజాలపై సరిగ్గా ఉంచండి.",
        "tilt_locked": "ఫోన్ వంపు స్వయంచాలకంగా సరిచేయబడింది. ప్రారంభించండి.",
    },
    "ta": {
        "rep_good": "நன்று, ரெப் {n}. வேகத்தைக் கட்டுப்பாட்டில் வையுங்கள்.",
        "rushed": "கீழே இறக்கும்போது சற்று மெதுவாகச் செய்யுங்கள்.",
        "asymmetry": "இரு கைகளும் சமமாக இருக்க {side} கையைச் சற்று மேலே உயர்த்துங்கள்.",
        "trunk_lean": "முதுகை நேராக வைத்திருங்கள், பக்கவாட்டில் சாயாதீர்கள்.",
        "incomplete_rom": "தோள் உயரம் வரை இன்னும் சற்று மேலே தூக்குங்கள்.",
        "slouch": "நேராக உட்காருங்கள், தலையைத் தோள்களுக்கு நேராக வையுங்கள்.",
        "tilt_locked": "தொலைபேசி சாய்வு தானாகச் சரிசெய்யப்பட்டது. தொடங்கலாம்.",
    },
}

SIDE_TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {"left": "left", "right": "right"},
    "hi": {"left": "बायां", "right": "दायां"},
    "te": {"left": "ఎడమ", "right": "కుడి"},
    "ta": {"left": "இடது", "right": "வலது"},
}


@dataclass
class RepUpdate:
    phase: str
    reps_completed: int
    peak_deg_current_rep: float
    last_rep_duration_s: float | None
    cue_key: str | None
    cue_text: str | None


class RepTracker:
    """Deterministic finite-state machine for controlled physiotherapy repetitions."""

    def __init__(self, exercise: str = "shoulder_abduction", lang: str = "en") -> None:
        if exercise not in EXERCISES:
            raise ValueError(f"Unsupported exercise: {exercise}")
        self.exercise = exercise
        self.lang = lang if lang in VOICE_CUES else "en"
        self.spec = EXERCISES[exercise]
        self.phase = "ready"
        self.reps_completed = 0
        self.rep_start_t: float | None = None
        self.peak_deg = 0.0
        self.last_cue_t = -999.0
        self.asym_frames = 0
        self.last_asym_side = "right"
        self.slouch_frames = 0

    def format_cue(self, key: str, side: str = "right") -> str:
        cues = VOICE_CUES.get(self.lang, VOICE_CUES["en"])
        template = cues[key]
        local_side = SIDE_TRANSLATIONS.get(self.lang, SIDE_TRANSLATIONS["en"]).get(side, side)
        return template.format(n=self.reps_completed, side=local_side)

    def step(self, metrics: FrameMetrics, timestamp_s: float) -> RepUpdate:
        angle = metrics.primary_rectified_deg
        cue_key: str | None = None
        last_duration: float | None = None

        if self.exercise == "posture_alignment":
            if "FORWARD_SLOUCH" in metrics.form_flags:
                self.slouch_frames += 1
                self.phase = "slouch_alert"
                if self.slouch_frames >= 3 and (timestamp_s - self.last_cue_t) >= 4.0:
                    cue_key = "slouch"
                    self.last_cue_t = timestamp_s
            else:
                self.slouch_frames = 0
                self.phase = "aligned"
            return RepUpdate(
                phase=self.phase,
                reps_completed=self.reps_completed,
                peak_deg_current_rep=round(angle, 2),
                last_rep_duration_s=None,
                cue_key=cue_key,
                cue_text=self.format_cue(cue_key) if cue_key else None,
            )

        # Dynamic ROM FSM: ready -> lifting -> hold -> lowering -> ready
        if "ASYMMETRY:RIGHT_LOW" in metrics.form_flags:
            self.asym_frames += 1
            self.last_asym_side = "right"
        elif "ASYMMETRY:LEFT_LOW" in metrics.form_flags:
            self.asym_frames += 1
            self.last_asym_side = "left"

        if self.phase == "ready":
            if angle >= self.spec.start_threshold_deg:
                self.phase = "lifting"
                self.rep_start_t = timestamp_s
                self.peak_deg = angle
                self.asym_frames = 0
        elif self.phase == "lifting":
            self.peak_deg = max(self.peak_deg, angle)
            if angle >= self.spec.peak_threshold_deg:
                self.phase = "hold"
            elif angle < self.spec.start_threshold_deg * 0.75:
                # Abandoned before peak threshold
                self.phase = "ready"
                if (timestamp_s - self.last_cue_t) >= 3.0 and self.peak_deg >= self.spec.start_threshold_deg + 10.0:
                    cue_key = "incomplete_rom"
                    self.last_cue_t = timestamp_s
                self.peak_deg = 0.0
                self.asym_frames = 0
        elif self.phase == "hold":
            self.peak_deg = max(self.peak_deg, angle)
            if angle < self.spec.peak_threshold_deg - 8.0:
                self.phase = "lowering"
        elif self.phase == "lowering":
            self.peak_deg = max(self.peak_deg, angle)
            if angle <= self.spec.start_threshold_deg * 0.85:
                self.reps_completed += 1
                duration = (timestamp_s - self.rep_start_t) if self.rep_start_t is not None else 2.0
                last_duration = round(duration, 2)
                self.phase = "ready"
                if "TRUNK_COMPENSATION" in metrics.form_flags:
                    cue_key = "trunk_lean"
                elif self.asym_frames >= 2:
                    cue_key = "asymmetry"
                elif duration < 1.2:
                    cue_key = "rushed"
                else:
                    cue_key = "rep_good"
                self.last_cue_t = timestamp_s
                self.peak_deg = 0.0
                self.asym_frames = 0

        side = self.last_asym_side
        return RepUpdate(
            phase=self.phase,
            reps_completed=self.reps_completed,
            peak_deg_current_rep=round(self.peak_deg, 2),
            last_rep_duration_s=last_duration,
            cue_key=cue_key,
            cue_text=self.format_cue(cue_key, side=side) if cue_key else None,
        )
