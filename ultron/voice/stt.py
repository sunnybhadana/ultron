"""Speech-to-Text using faster-whisper.

Automatically picks the best model and compute device:
  - NVIDIA GPU (CUDA)  → large-v3  (highest accuracy, best Hinglish)
  - Apple Silicon      → medium    (via Metal / CoreML)
  - Intel Mac / CPU    → medium    (CPU, float32)

Supports Hindi, English, and Hinglish (code-switching) out of the box —
Whisper was trained on all three and handles mixed-language input naturally.

Install:
    pip install faster-whisper sounddevice numpy
"""

from __future__ import annotations

import logging
import platform
import queue
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Audio capture settings
SAMPLE_RATE   = 16_000   # Whisper expects 16 kHz
CHUNK_SECONDS = 0.1      # feed audio in 100ms chunks
SILENCE_DB    = -40      # dBFS threshold for silence detection


def _auto_device() -> tuple[str, str]:
    """Return (device, compute_type) best suited for this machine."""
    # Try CUDA first
    try:
        import torch
        if torch.cuda.is_available():
            logger.info("CUDA available — using GPU")
            return "cuda", "float16"
    except ImportError:
        pass

    # Apple Silicon MPS
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        logger.info("Apple Silicon — using CPU with int8")
        return "cpu", "int8"

    # Intel Mac / generic CPU
    logger.info("Using CPU")
    return "cpu", "int8"


def _auto_model(device: str) -> str:
    """Return the Whisper model size for the given device."""
    if device == "cuda":
        return "large-v3"       # Best Hinglish accuracy on GPU
    return "medium"             # Good balance on CPU


class SpeechToText:
    """Offline speech-to-text using faster-whisper.

    Usage:
        stt = SpeechToText()
        text, lang, confidence = stt.transcribe_file("audio.wav")

        # Or stream from microphone:
        stt.listen(callback=lambda text, lang: print(f"[{lang}] {text}"))
    """

    def __init__(
        self,
        model_size: Optional[str] = None,
        device: Optional[str] = None,
        compute_type: Optional[str] = None,
        language: Optional[str] = None,  # None = auto-detect (handles Hinglish)
    ):
        auto_device, auto_compute = _auto_device()
        self.device       = device       or auto_device
        self.compute_type = compute_type or auto_compute
        self.model_size   = model_size   or _auto_model(self.device)
        self.language     = language     # None lets Whisper detect Hindi/English/Hinglish

        self._model      = None
        self._model_lock = threading.Lock()
        self._listening  = False

        logger.info(
            f"STT configured: model={self.model_size} "
            f"device={self.device} compute={self.compute_type} "
            f"language={self.language or 'auto'}"
        )

    # ── Model loading ──────────────────────────────────────────────────────────

    def load(self) -> "SpeechToText":
        """Load the Whisper model into memory. Safe to call multiple times."""
        with self._model_lock:
            if self._model is not None:
                return self
            try:
                from faster_whisper import WhisperModel
                logger.info(f"Loading faster-whisper {self.model_size}…")
                self._model = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                )
                logger.info("Whisper model loaded ✓")
            except ImportError:
                raise ImportError(
                    "faster-whisper not installed.\n"
                    "  pip install faster-whisper"
                )
        return self

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    # ── Transcription ──────────────────────────────────────────────────────────

    def transcribe_array(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
    ) -> tuple[str, str, float]:
        """Transcribe a numpy audio array (float32, 16kHz, mono).

        Returns:
            (text, detected_language, avg_log_prob)
        """
        if self._model is None:
            self.load()

        lang = language or self.language  # None = auto-detect

        segments, info = self._model.transcribe(
            audio,
            language=lang,
            beam_size=5,
            vad_filter=True,          # skip silent segments
            vad_parameters={"min_silence_duration_ms": 500},
            without_timestamps=True,
        )

        text_parts = [seg.text.strip() for seg in segments]
        text = " ".join(text_parts).strip()
        detected_lang = info.language
        confidence    = info.language_probability

        logger.debug(f"Transcribed [{detected_lang} {confidence:.0%}]: {text!r}")
        return text, detected_lang, confidence

    def transcribe_file(self, path: str | Path) -> tuple[str, str, float]:
        """Transcribe a WAV / MP3 / etc. file.

        Returns:
            (text, detected_language, avg_log_prob)
        """
        if self._model is None:
            self.load()

        segments, info = self._model.transcribe(
            str(path),
            language=self.language,
            beam_size=5,
            vad_filter=True,
            without_timestamps=True,
        )

        text = " ".join(seg.text.strip() for seg in segments).strip()
        return text, info.language, info.language_probability

    # ── Streaming microphone input ─────────────────────────────────────────────

    def listen(
        self,
        callback: Callable[[str, str], None],
        stop_event: Optional[threading.Event] = None,
        silence_timeout: float = 1.5,
        max_duration: float = 10.0,
    ):
        """Record from the microphone until silence, then transcribe.

        Args:
            callback:        Called with (text, language) after each utterance.
            stop_event:      Set this to stop the listener.
            silence_timeout: Seconds of silence before ending an utterance.
            max_duration:    Maximum recording length per utterance.
        """
        try:
            import sounddevice as sd
        except ImportError:
            raise ImportError(
                "sounddevice not installed.\n"
                "  pip install sounddevice"
            )

        if self._model is None:
            self.load()

        if stop_event is None:
            stop_event = threading.Event()

        self._listening = True
        audio_queue: queue.Queue[np.ndarray] = queue.Queue()

        def _sd_callback(indata, frames, time_info, status):
            if status:
                logger.warning(f"sounddevice status: {status}")
            audio_queue.put(indata[:, 0].copy())  # mono

        logger.info("Microphone listener started")

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=int(SAMPLE_RATE * CHUNK_SECONDS),
            callback=_sd_callback,
        ):
            while not stop_event.is_set() and self._listening:
                self._record_utterance(
                    audio_queue, callback, silence_timeout, max_duration, stop_event
                )

        self._listening = False
        logger.info("Microphone listener stopped")

    def _record_utterance(
        self,
        audio_queue: queue.Queue,
        callback: Callable,
        silence_timeout: float,
        max_duration: float,
        stop_event: threading.Event,
    ):
        """Record one utterance (speech followed by silence) and transcribe it."""
        chunks: list[np.ndarray] = []
        silent_for   = 0.0
        recording    = False
        total_dur    = 0.0

        while not stop_event.is_set():
            try:
                chunk = audio_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            rms    = float(np.sqrt(np.mean(chunk ** 2)))
            db     = 20 * np.log10(rms + 1e-10)
            is_speech = db > SILENCE_DB

            if is_speech:
                recording = True
                silent_for = 0.0
                chunks.append(chunk)
            elif recording:
                chunks.append(chunk)
                silent_for  += CHUNK_SECONDS
                total_dur   += CHUNK_SECONDS
                if silent_for >= silence_timeout or total_dur >= max_duration:
                    break
            else:
                # Still waiting for speech to start — drain the queue
                continue

        if chunks and recording:
            audio = np.concatenate(chunks)
            try:
                text, lang, _ = self.transcribe_array(audio)
                if text:
                    callback(text, lang)
            except Exception as e:
                logger.error(f"Transcription error: {e}")

    def stop(self):
        """Signal the listener to stop."""
        self._listening = False

    # ── Info ───────────────────────────────────────────────────────────────────

    @property
    def info(self) -> dict:
        return {
            "model":        self.model_size,
            "device":       self.device,
            "compute_type": self.compute_type,
            "language":     self.language or "auto-detect",
            "loaded":       self.is_loaded,
        }
