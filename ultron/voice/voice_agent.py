"""VoiceAgent — orchestrates the full voice loop for Ultron.

Flow:
    WakeWordDetector hears "Ultron"
        → SpeechToText listens for the command
        → Command sent to Ultron's AgentPipeline
        → Response spoken back by TextToSpeech

Supports Hindi, English, and Hinglish throughout.

Usage:
    agent = VoiceAgent()
    agent.start()        # blocking — use start_background() for non-blocking
"""

from __future__ import annotations

import logging
import threading
from typing import Optional, Callable

logger = logging.getLogger(__name__)

# Phrases Ultron says in response to events
PHRASES = {
    "activated_en":    "Ultron activated. I'm listening.",
    "activated_hi":    "Ultron active hai. Bolo.",
    "not_understood":  "Samajh nahi aaya. Please phir se bolo.",
    "error":           "Kuch galat ho gaya. Please try again.",
    "goodbye_en":      "Ultron deactivating. Goodbye.",
    "goodbye_hi":      "Theek hai. Phir milenge.",
    "thinking":        "Socha ja raha hai...",
}


class VoiceAgent:
    """Full voice loop: wake word → listen → process → speak.

    Args:
        on_command: Optional callback instead of using AgentPipeline.
                    Receives (text, lang) and should return a response string.
        language:   Force language ('hi' / 'en' / None for auto).
        wake_word:  Word to listen for (default: 'ultron').
    """

    def __init__(
        self,
        on_command: Optional[Callable[[str, str], str]] = None,
        language: Optional[str] = None,
        wake_word: str = "ultron",
    ):
        self.on_command = on_command or self._default_pipeline
        self.language   = language
        self.wake_word  = wake_word

        self._active        = False   # True while listening for a command
        self._running       = False
        self._stop_event    = threading.Event()

        # Components (lazy-loaded)
        self._stt: Optional[object] = None
        self._tts: Optional[object] = None
        self._wwd: Optional[object] = None

        # Observers — UI can subscribe to these
        self._on_state_change: Optional[Callable[[str], None]] = None
        self._on_transcript:   Optional[Callable[[str, str], None]] = None
        self._on_response:     Optional[Callable[[str], None]] = None

    # ── Observers (for UI binding) ─────────────────────────────────────────────

    def on_state_change(self, callback: Callable[[str], None]):
        """Register callback for state changes: 'idle'|'listening'|'thinking'|'speaking'."""
        self._on_state_change = callback

    def on_transcript(self, callback: Callable[[str, str], None]):
        """Register callback when a transcript is ready: (text, language)."""
        self._on_transcript = callback

    def on_response(self, callback: Callable[[str], None]):
        """Register callback when Ultron's response is ready: (text,)."""
        self._on_response = callback

    def _emit_state(self, state: str):
        if self._on_state_change:
            try:
                self._on_state_change(state)
            except Exception:
                pass

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def start(self, block: bool = True):
        """Start the voice agent.

        Args:
            block: If True, blocks until stop() is called.
                   If False, runs in a background thread.
        """
        self._stop_event.clear()
        self._running = True

        self._load_components()
        self._speak_startup()
        self._wwd.start()

        self._emit_state("idle")
        logger.info("VoiceAgent started — waiting for wake word")

        if block:
            try:
                self._stop_event.wait()
            except KeyboardInterrupt:
                pass
            finally:
                self.stop()
        else:
            threading.Thread(target=self._stop_event.wait, daemon=True).start()

    def stop(self):
        """Stop the voice agent gracefully."""
        if not self._running:
            return
        self._running = False
        self._stop_event.set()

        if self._wwd:
            self._wwd.stop()
        if self._stt:
            self._stt.stop()
        if self._tts:
            self._tts.stop()

        self._emit_state("stopped")
        logger.info("VoiceAgent stopped")

    # ── Component loading ──────────────────────────────────────────────────────

    def _load_components(self):
        from ultron.voice.stt import SpeechToText
        from ultron.voice.tts import TextToSpeech
        from ultron.voice.wake_word import WakeWordDetector

        if self._tts is None:
            self._tts = TextToSpeech()

        if self._stt is None:
            self._stt = SpeechToText(language=self.language)
            self._stt.load()

        if self._wwd is None:
            self._wwd = WakeWordDetector(
                on_wake=self._on_wake,
                wake_word=self.wake_word,
            )

    # ── Wake → Listen → Respond ────────────────────────────────────────────────

    def _on_wake(self):
        """Called by WakeWordDetector when 'Ultron' is heard."""
        if self._active:
            return  # already handling a command

        self._active = True
        self._emit_state("listening")

        # Greet
        lang = self.language or "en"
        greeting = PHRASES["activated_hi"] if lang == "hi" else PHRASES["activated_en"]
        self._speak(greeting)

        # Listen for the actual command
        command_event = threading.Event()
        captured: dict = {}

        def _got_command(text: str, detected_lang: str):
            captured["text"] = text
            captured["lang"] = detected_lang
            if self._on_transcript:
                self._on_transcript(text, detected_lang)
            command_event.set()

        # Listen with a 10-second timeout
        listen_thread = threading.Thread(
            target=self._stt.listen,
            kwargs={
                "callback":        _got_command,
                "stop_event":      command_event,
                "silence_timeout": 1.5,
                "max_duration":    10.0,
            },
            daemon=True,
        )
        listen_thread.start()

        # Wait for command or timeout
        got_it = command_event.wait(timeout=12.0)

        if not got_it or "text" not in captured:
            self._speak(PHRASES["not_understood"])
            self._active = False
            self._emit_state("idle")
            return

        command_text = captured["text"]
        command_lang = captured.get("lang", "en")

        logger.info(f"Command [{command_lang}]: {command_text!r}")

        # Process
        self._emit_state("thinking")
        self._speak(PHRASES["thinking"])

        try:
            response = self.on_command(command_text, command_lang)
        except Exception as e:
            logger.error(f"Command processing error: {e}")
            response = PHRASES["error"]

        # Speak response
        self._emit_state("speaking")
        if self._on_response:
            self._on_response(response)

        self._speak(response, lang=command_lang)

        self._active = False
        self._emit_state("idle")

    # ── Speech helpers ─────────────────────────────────────────────────────────

    def _speak(self, text: str, lang: Optional[str] = None, block: bool = True):
        if self._tts:
            self._tts.speak(text, language=lang, block=block)

    def _speak_startup(self):
        lang = self.language or "en"
        msg  = "Ultron voice system ready." if lang == "en" else "Ultron voice system taiyaar hai."
        self._speak(msg)

    # ── Default pipeline ───────────────────────────────────────────────────────

    def _default_pipeline(self, text: str, lang: str) -> str:
        """Send command to Ultron's AgentPipeline and return the answer."""
        try:
            from ultron.pipeline.agent_pipeline import AgentPipeline
            pipeline = AgentPipeline()
            result   = pipeline.answer(text)
            return result.answer
        except Exception as e:
            logger.error(f"Pipeline error: {e}")
            return f"Error: {e}"

    # ── Info ───────────────────────────────────────────────────────────────────

    @property
    def info(self) -> dict:
        return {
            "running":    self._running,
            "active":     self._active,
            "wake_word":  self.wake_word,
            "language":   self.language or "auto",
            "stt":        self._stt.info if self._stt else {},
            "tts":        self._tts.info if self._tts else {},
            "wwd":        self._wwd.info if self._wwd else {},
        }
