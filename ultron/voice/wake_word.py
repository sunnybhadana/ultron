"""Wake word detection — listens for "Ultron" using silero-VAD + Whisper.

Strategy:
  1. silero-VAD (tiny 1.8MB model) runs continuously on the mic stream.
     It fires only when it hears speech — near-zero CPU when silent.
  2. On each speech segment, faster-whisper transcribes a short clip.
  3. If "ultron" appears in the transcript → fire the wake callback.

This approach needs no custom model training and works 100% offline.
The VAD model auto-downloads once (~1.8MB from GitHub) on first use.

Install:
    pip install faster-whisper sounddevice torch torchaudio

Alternative keyboard shortcut (always available):
    Ctrl+Shift+U (Windows/Linux) or Cmd+Shift+U (macOS)
"""

from __future__ import annotations

import logging
import platform
import queue
import threading
import time
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE    = 16_000
CHUNK_MS       = 96          # VAD window (must be 32/64/96ms for silero-VAD)
CHUNK_FRAMES   = int(SAMPLE_RATE * CHUNK_MS / 1000)
WAKE_WORD      = "ultron"
CONFIRM_WINDOW = 3.0         # seconds of audio to send to Whisper after VAD trigger
VAD_THRESHOLD  = 0.5         # silero confidence threshold


class WakeWordDetector:
    """Continuously listens for the wake word "Ultron".

    Usage:
        detector = WakeWordDetector(on_wake=lambda: print("Wake!"))
        detector.start()
        # ... later ...
        detector.stop()

    Keyboard shortcut is always registered as a fallback:
        Ctrl+Shift+U  (Windows / Linux)
        Cmd+Shift+U   (macOS)
    """

    def __init__(
        self,
        on_wake: Callable[[], None],
        wake_word: str = WAKE_WORD,
        vad_threshold: float = VAD_THRESHOLD,
        cooldown_seconds: float = 2.0,
    ):
        self.on_wake         = on_wake
        self.wake_word       = wake_word.lower().strip()
        self.vad_threshold   = vad_threshold
        self.cooldown        = cooldown_seconds

        self._stop_event     = threading.Event()
        self._last_triggered = 0.0
        self._running        = False

        # Lazy-loaded models
        self._vad_model      = None
        self._vad_utils      = None
        self._stt            = None

    # ── Model loading ──────────────────────────────────────────────────────────

    def _load_vad(self):
        """Load silero-VAD from torch hub (downloads once, ~1.8MB)."""
        if self._vad_model is not None:
            return
        try:
            import torch
            model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                trust_repo=True,
            )
            self._vad_model = model
            self._vad_utils = utils
            logger.info("silero-VAD loaded ✓")
        except Exception as e:
            logger.warning(
                f"silero-VAD unavailable ({e}). "
                "Wake word detection will use energy-only fallback."
            )

    def _load_stt(self):
        """Load a small Whisper model for wake word verification."""
        if self._stt is not None:
            return
        from ultron.voice.stt import SpeechToText
        # Use small model for wake word — speed matters more than accuracy here
        self._stt = SpeechToText(model_size="small")
        self._stt.load()

    # ── VAD helpers ───────────────────────────────────────────────────────────

    def _vad_confidence(self, chunk: np.ndarray) -> float:
        """Return silero-VAD speech probability for an audio chunk."""
        if self._vad_model is None:
            # Energy fallback: simple RMS threshold
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            return min(1.0, rms * 10)

        try:
            import torch
            tensor = torch.from_numpy(chunk).unsqueeze(0)
            with torch.no_grad():
                conf = self._vad_model(tensor, SAMPLE_RATE).item()
            return conf
        except Exception:
            return 0.0

    # ── Detection loop ────────────────────────────────────────────────────────

    def start(self):
        """Start listening in a background thread."""
        if self._running:
            return
        self._stop_event.clear()
        self._running = True

        self._load_vad()
        self._load_stt()

        t = threading.Thread(target=self._listen_loop, daemon=True)
        t.start()
        logger.info(
            f"Wake word detector started — listening for '{self.wake_word}'"
        )

        # Also register keyboard shortcut as fallback
        self._register_hotkey()

    def stop(self):
        """Stop the detector."""
        self._stop_event.set()
        self._running = False
        logger.info("Wake word detector stopped")

    def _listen_loop(self):
        """Main listening loop: VAD → collect → transcribe → check."""
        try:
            import sounddevice as sd
        except ImportError:
            logger.error(
                "sounddevice not installed — wake word detection disabled.\n"
                "  pip install sounddevice"
            )
            return

        audio_q: queue.Queue[np.ndarray] = queue.Queue()

        def _cb(indata, frames, t, status):
            audio_q.put(indata[:, 0].copy())

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=CHUNK_FRAMES,
            callback=_cb,
        ):
            collect_frames: list[np.ndarray] = []
            collecting      = False
            collect_until   = 0.0

            while not self._stop_event.is_set():
                try:
                    chunk = audio_q.get(timeout=0.2)
                except queue.Empty:
                    continue

                conf = self._vad_confidence(chunk)

                if conf >= self.vad_threshold and not collecting:
                    # Speech detected — start collecting
                    collecting    = True
                    collect_until = time.time() + CONFIRM_WINDOW
                    collect_frames = [chunk]
                    logger.debug(f"VAD: speech start (conf={conf:.2f})")

                elif collecting:
                    collect_frames.append(chunk)
                    if time.time() >= collect_until:
                        # Collected enough — transcribe and check
                        collecting = False
                        self._check_for_wake_word(collect_frames)
                        collect_frames = []

    def _check_for_wake_word(self, frames: list[np.ndarray]):
        """Transcribe collected audio and fire if wake word is present."""
        now = time.time()
        if now - self._last_triggered < self.cooldown:
            return  # still in cooldown

        if self._stt is None:
            return

        try:
            audio = np.concatenate(frames)
            text, lang, conf = self._stt.transcribe_array(audio)
            logger.debug(f"Wake check [{lang}]: {text!r}")

            if self.wake_word in text.lower():
                self._last_triggered = now
                logger.info(f"Wake word '{self.wake_word}' detected!")
                self.on_wake()
        except Exception as e:
            logger.error(f"Wake word check error: {e}")

    # ── Keyboard shortcut fallback ─────────────────────────────────────────────

    def _register_hotkey(self):
        """Register Ctrl+Shift+U (or Cmd+Shift+U on Mac) as wake shortcut."""
        try:
            import keyboard
            modifier = "command" if platform.system() == "Darwin" else "ctrl"
            hotkey   = f"{modifier}+shift+u"
            keyboard.add_hotkey(hotkey, self._on_hotkey_pressed)
            logger.info(f"Wake word keyboard shortcut registered: {hotkey.upper()}")
        except ImportError:
            logger.debug(
                "keyboard module not installed — hotkey fallback unavailable.\n"
                "  pip install keyboard"
            )
        except Exception as e:
            logger.debug(f"Hotkey registration failed: {e}")

    def _on_hotkey_pressed(self):
        now = time.time()
        if now - self._last_triggered < self.cooldown:
            return
        self._last_triggered = now
        logger.info("Wake word triggered via keyboard shortcut")
        self.on_wake()

    # ── Info ──────────────────────────────────────────────────────────────────

    @property
    def info(self) -> dict:
        return {
            "wake_word":     self.wake_word,
            "vad_loaded":    self._vad_model is not None,
            "stt_loaded":    self._stt is not None and self._stt.is_loaded,
            "running":       self._running,
            "cooldown_sec":  self.cooldown,
            "hotkey":        "Cmd+Shift+U" if platform.system() == "Darwin" else "Ctrl+Shift+U",
        }
