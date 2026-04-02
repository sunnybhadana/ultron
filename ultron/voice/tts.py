"""Text-to-Speech using pyttsx3 (100% offline, uses OS built-in voices).

Language support:
  Hindi   → macOS: Lekha | Windows: Hemant / Kalpana
  English → macOS: Samantha / Alex | Windows: David / Zira
  Hinglish → auto-detects language of each sentence, switches voice accordingly

Install:
    pip install pyttsx3

On Windows, install Hindi voice first:
    Settings → Time & Language → Speech → Add voices → Hindi (India)
"""

from __future__ import annotations

import logging
import platform
import re
import threading
from typing import Optional

logger = logging.getLogger(__name__)

# ── Voice preference maps ──────────────────────────────────────────────────────
# Ordered by preference. First match found is used.

MACOS_VOICE_PREFS = {
    "hi":  ["Lekha", "Lekha (Enhanced)", "Sangeeta"],   # Hindi
    "en":  ["Samantha", "Alex", "Karen", "Daniel"],       # English
}

WINDOWS_VOICE_PREFS = {
    "hi":  ["Hemant", "Kalpana", "Hindi"],
    "en":  ["David", "Zira", "Mark", "Hazel"],
}

LINUX_VOICE_PREFS = {
    "hi":  ["hi", "hindi"],
    "en":  ["en", "english"],
}


class TextToSpeech:
    """Offline TTS with Hindi, English, and Hinglish support.

    Usage:
        tts = TextToSpeech()
        tts.speak("Hello! Aap kaise hain?")          # auto-detects language
        tts.speak("Namaste", language="hi")           # force Hindi
        tts.speak("Good morning", language="en")      # force English
        tts.stop()
    """

    def __init__(self, rate: int = 175, volume: float = 1.0):
        self._rate   = rate
        self._volume = volume
        self._engine = None
        self._lock   = threading.Lock()
        self._os     = platform.system()

        # Cached voice IDs per language
        self._voice_cache: dict[str, Optional[str]] = {}

        self._init_engine()

    # ── Init ──────────────────────────────────────────────────────────────────

    def _init_engine(self):
        try:
            import pyttsx3
            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", self._rate)
            self._engine.setProperty("volume", self._volume)
            logger.info("pyttsx3 TTS engine initialised")
            self._log_available_voices()
        except ImportError:
            logger.warning(
                "pyttsx3 not installed — TTS disabled.\n"
                "  pip install pyttsx3"
            )
        except Exception as e:
            logger.error(f"TTS init failed: {e}")

    def _log_available_voices(self):
        if not self._engine:
            return
        voices = self._engine.getProperty("voices")
        logger.debug(f"Available TTS voices ({len(voices)}):")
        for v in voices:
            logger.debug(f"  {v.id}  name={v.name}  langs={v.languages}")

    # ── Voice selection ────────────────────────────────────────────────────────

    def _find_voice(self, lang: str) -> Optional[str]:
        """Return the best matching voice ID for the given language code."""
        if lang in self._voice_cache:
            return self._voice_cache[lang]

        if not self._engine:
            return None

        voices = self._engine.getProperty("voices")

        # Get the preference list for this OS and language
        if self._os == "Darwin":
            prefs = MACOS_VOICE_PREFS.get(lang, MACOS_VOICE_PREFS["en"])
        elif self._os == "Windows":
            prefs = WINDOWS_VOICE_PREFS.get(lang, WINDOWS_VOICE_PREFS["en"])
        else:
            prefs = LINUX_VOICE_PREFS.get(lang, LINUX_VOICE_PREFS["en"])

        matched_id = None
        for pref in prefs:
            pref_lower = pref.lower()
            for voice in voices:
                name_lower = voice.name.lower()
                id_lower   = voice.id.lower()
                if pref_lower in name_lower or pref_lower in id_lower:
                    matched_id = voice.id
                    logger.info(f"TTS voice for '{lang}': {voice.name} ({voice.id})")
                    break
            if matched_id:
                break

        if not matched_id and voices:
            # Fallback: first available voice
            matched_id = voices[0].id
            logger.warning(
                f"No voice found for '{lang}' — using fallback: {voices[0].name}"
            )

        self._voice_cache[lang] = matched_id
        return matched_id

    # ── Language detection (simple, no network) ────────────────────────────────

    @staticmethod
    def detect_language(text: str) -> str:
        """Detect if text is primarily Hindi (hi) or English (en).

        Uses Unicode block ranges — Devanagari = Hindi, ASCII letters = English.
        For Hinglish (mixed), returns 'hi' if Hindi chars dominate, else 'en'.
        """
        devanagari = sum(1 for ch in text if "\u0900" <= ch <= "\u097F")
        latin      = sum(1 for ch in text if ch.isalpha() and ord(ch) < 128)
        if devanagari == 0 and latin == 0:
            return "en"
        return "hi" if devanagari >= latin * 0.3 else "en"

    # ── Speaking ───────────────────────────────────────────────────────────────

    def speak(
        self,
        text: str,
        language: Optional[str] = None,
        block: bool = True,
    ):
        """Speak text aloud.

        Args:
            text:     Text to speak. Can be Hindi, English, or Hinglish.
            language: Force 'hi' or 'en'. None = auto-detect per sentence.
            block:    If True, wait until speech is done before returning.
        """
        if not self._engine:
            logger.warning("TTS not available — cannot speak")
            return
        if not text.strip():
            return

        def _run():
            with self._lock:
                if language:
                    # Single language for the whole text
                    self._speak_segment(text, language)
                else:
                    # Hinglish: split into sentences and switch voice per segment
                    for segment, lang in self._split_hinglish(text):
                        if segment.strip():
                            self._speak_segment(segment, lang)

        if block:
            _run()
        else:
            threading.Thread(target=_run, daemon=True).start()

    def _speak_segment(self, text: str, lang: str):
        """Set the appropriate voice and speak a single text segment."""
        voice_id = self._find_voice(lang)
        if voice_id:
            self._engine.setProperty("voice", voice_id)
        try:
            self._engine.say(text)
            self._engine.runAndWait()
        except Exception as e:
            logger.error(f"TTS speak error: {e}")

    def _split_hinglish(self, text: str) -> list[tuple[str, str]]:
        """Split Hinglish text into (segment, language) pairs.

        Splits on sentence boundaries and detects language per chunk.
        This enables natural voice switching mid-conversation.

        Example:
            "Hello! Aap kaise hain? I am fine."
            → [("Hello!", "en"), ("Aap kaise hain?", "hi"), ("I am fine.", "en")]
        """
        # Split on sentence-ending punctuation
        sentences = re.split(r"(?<=[.!?।])\s+", text.strip())
        result: list[tuple[str, str]] = []
        current_lang  = None
        current_chunk = []

        for sentence in sentences:
            lang = self.detect_language(sentence)
            if lang == current_lang:
                current_chunk.append(sentence)
            else:
                if current_chunk:
                    result.append((" ".join(current_chunk), current_lang))
                current_lang  = lang
                current_chunk = [sentence]

        if current_chunk:
            result.append((" ".join(current_chunk), current_lang or "en"))

        return result

    def stop(self):
        """Interrupt any ongoing speech."""
        if self._engine:
            try:
                self._engine.stop()
            except Exception:
                pass

    def set_rate(self, rate: int):
        """Set speech rate (words per minute). Default 175."""
        self._rate = rate
        if self._engine:
            self._engine.setProperty("rate", rate)

    def set_volume(self, volume: float):
        """Set volume 0.0–1.0."""
        self._volume = max(0.0, min(1.0, volume))
        if self._engine:
            self._engine.setProperty("volume", self._volume)

    # ── Info ───────────────────────────────────────────────────────────────────

    @property
    def available_voices(self) -> list[dict]:
        if not self._engine:
            return []
        return [
            {"id": v.id, "name": v.name, "languages": v.languages}
            for v in self._engine.getProperty("voices")
        ]

    @property
    def hindi_voice_available(self) -> bool:
        return self._find_voice("hi") is not None

    @property
    def info(self) -> dict:
        return {
            "engine":              "pyttsx3",
            "rate":                self._rate,
            "volume":              self._volume,
            "hindi_voice":         self.hindi_voice_available,
            "available_voices":    len(self.available_voices),
        }
