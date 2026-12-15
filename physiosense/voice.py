"""Hybrid ElevenLabs Flash v2.5 voice coaching client with SHA-256 disk cache and offline TTS fallback."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

# Load local .env if present (never log or return the secret).
load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)

CACHE_DIR = Path(__file__).resolve().parent.parent / ".audio_cache"
DEFAULT_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")
DEFAULT_MODEL_ID = os.getenv("ELEVENLABS_MODEL_ID", "eleven_flash_v2_5")


def has_elevenlabs_key() -> bool:
    return bool(os.getenv("ELEVENLABS_API_KEY", "").strip())


def _cache_path(text: str, lang: str, voice_id: str, model_id: str) -> Path:
    digest = hashlib.sha256(f"{model_id}|{voice_id}|{lang}|{text}".encode("utf-8")).hexdigest()[:24]
    return CACHE_DIR / f"{digest}.mp3"


async def synthesize_coach_cue(text: str, lang: str = "en") -> tuple[bytes | None, str]:
    """Return `(mp3_bytes, source)` or `(None, 'browser_tts')` when offline or unconfigured."""
    api_key = os.getenv("ELEVENLABS_API_KEY", "").strip()
    if not api_key:
        return None, "browser_tts"

    voice_id = os.getenv("ELEVENLABS_VOICE_ID", DEFAULT_VOICE_ID).strip() or DEFAULT_VOICE_ID
    model_id = os.getenv("ELEVENLABS_MODEL_ID", DEFAULT_MODEL_ID).strip() or DEFAULT_MODEL_ID
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached = _cache_path(text, lang, voice_id, model_id)
    if cached.exists():
        return cached.read_bytes(), "elevenlabs_cached"

    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
    headers = {
        "xi-api-key": api_key,
        "Content-Type": "application/json",
        "Accept": "audio/mpeg",
    }
    payload = {
        "text": text,
        "model_id": model_id,
        "language_code": lang,
        "voice_settings": {"stability": 0.6, "similarity_boost": 0.75},
    }

    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code == 200 and resp.content:
                cached.write_bytes(resp.content)
                return resp.content, "elevenlabs_live"
    except Exception:
        pass
    return None, "browser_tts"
