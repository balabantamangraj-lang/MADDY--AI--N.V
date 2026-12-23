"""
voice_ai.py — Free Neural Voice Co-Pilot ("🔊 Suno") for Maddy AI Tab 7.
Uses free Microsoft Edge Neural TTS (edge-tts, Indian English/Hinglish voice) by default,
with an optional ElevenLabs slot if ELEVENLABS_API_KEY + ELEVENLABS_VOICE_ID are set in Secrets.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
import urllib.request
from typing import Optional, Tuple

try:
    import streamlit as st
    _HAS_STREAMLIT = True
except ImportError:
    _HAS_STREAMLIT = False


DEFAULT_EDGE_VOICE = "en-IN-PrabhatNeural"


def _get_secret(key: str) -> str:
    if _HAS_STREAMLIT:
        try:
            if key in st.secrets:
                return str(st.secrets[key]).strip()
        except Exception:
            pass
    return os.environ.get(key, "").strip()


def _clean_text_for_speech(text: str, max_chars: int = 900) -> str:
    """Strip Markdown symbols, URLs, and emojis so spoken Hinglish sounds natural."""
    s = re.sub(r"```[\s\S]*?```", " ", text or "")
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"[#*`_~>|•📊🛑🟡🎯🤖🧑⚠️✅❌🔒🔊📈📉💼📰🧪]", " ", s)
    s = s.replace("₹", " rupees ").replace("%", " percent ")
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > max_chars:
        s = s[:max_chars].rsplit(" ", 1)[0] + "."
    return s


def _synthesize_elevenlabs(clean_text: str, api_key: str, voice_id: str) -> Optional[bytes]:
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
    payload = json.dumps(
        {
            "text": clean_text,
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {"stability": 0.45, "similarity_boost": 0.75},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read()


async def _edge_tts_bytes(clean_text: str, voice: str = DEFAULT_EDGE_VOICE) -> bytes:
    import edge_tts

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
        tmp_path = tf.name
    try:
        comm = edge_tts.Communicate(clean_text, voice=voice, rate="+4%")
        await comm.save(tmp_path)
        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def synthesize_voice_reply(reply_text: str, voice: str = DEFAULT_EDGE_VOICE) -> Tuple[Optional[bytes], str]:
    """Generate MP3 audio bytes for an AI reply (ElevenLabs if configured, else free edge-tts)."""
    clean = _clean_text_for_speech(reply_text)
    if not clean:
        return None, "Koi text nahi mila bolne ke liye."

    el_key = _get_secret("ELEVENLABS_API_KEY")
    el_vid = _get_secret("ELEVENLABS_VOICE_ID")
    if el_key and el_vid:
        try:
            audio = _synthesize_elevenlabs(clean, el_key, el_vid)
            if audio:
                return audio, "ElevenLabs Neural Voice"
        except Exception:
            pass

    try:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                audio = ex.submit(lambda: asyncio.run(_edge_tts_bytes(clean, voice))).result(timeout=20)
        else:
            audio = asyncio.run(_edge_tts_bytes(clean, voice))
        return audio, "Edge Neural Voice (Free)"
    except Exception as exc:
        return None, f"Voice unavailable: {exc}"
