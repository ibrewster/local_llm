import contextlib
import functools
import logging
import math
import multiprocessing
from pathlib import Path
import threading
import time

import setproctitle

import numpy
from scipy.signal import resample_poly
import soundfile as sf

import mlx.core as mx
from mlx_audio.tts import load_model

from services import wyoming_tts
from . import audio_stream

MODEL_NAME = "mlx-community/Kokoro-82M-bf16"
SAMPLE_RATE = 24000
SOUNDS_DIR = Path(__file__).resolve().parent / "Sounds"
SOUND_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3")
SOUND_TARGET_PEAK = 0.85


def make_start_chime(sample_rate: int = SAMPLE_RATE) -> numpy.ndarray:
    """Create a prominent but pleasant alert chime that cuts through background music."""
    notes = ((440.0, 0.4), (660.0, 0.9))
    segments: list[numpy.ndarray] = []

    for frequency, duration in notes:
        samples_count = max(1, int(sample_rate * duration))
        attack_samples = min(int(sample_rate * 0.05), samples_count // 2)
        t = numpy.arange(samples_count, dtype=numpy.float64) / sample_rate
        two_pi_f = 2.0 * math.pi * frequency

        # 3rd harmonic acts as an acoustic "highlighter" to cut through music
        note = (
            numpy.sin(two_pi_f * t)
            + 0.20 * numpy.sin(2.0 * two_pi_f * t)
            + 0.10 * numpy.sin(3.0 * two_pi_f * t)
        )
        envelope = numpy.exp(-2.0 * t)
        if attack_samples > 0:
            envelope[:attack_samples] *= numpy.arange(attack_samples, dtype=numpy.float64) / attack_samples

        # Stays safely below clipping (1.0 + 0.2 + 0.1 = 1.3 max * 0.7 = 0.91)
        segments.append((note * envelope * 0.70).astype(numpy.float32))

    # 600ms trailing silence gives the receiver's ducker time to settle before TTS starts
    segments.append(numpy.zeros(int(sample_rate * 0.6), dtype=numpy.float32))
    return numpy.concatenate(segments)


def resolve_sound_path(name: str, sounds_dir: Path = SOUNDS_DIR) -> Path | None:
    """Safely resolve a sound asset name inside ``sounds_dir``."""
    cleaned = name.strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        return None

    base_dir = Path(sounds_dir).resolve()
    candidates = [base_dir / cleaned] if Path(cleaned).suffix else [
        base_dir / f"{cleaned}{ext}" for ext in SOUND_EXTENSIONS
    ]

    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_relative_to(base_dir) and resolved.is_file():
            return resolved
    return None


def load_sound_file(
    path: Path,
    target_rate: int = SAMPLE_RATE,
    target_peak: float = SOUND_TARGET_PEAK,
) -> numpy.ndarray:
    """Load an audio file as 1D mono float32 at ``target_rate`` Hz, peak-normalized."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    audio = numpy.asarray(audio, dtype=numpy.float32)

    if audio.ndim > 1:
        audio = audio.mean(axis=1, dtype=numpy.float32)

    if sr != target_rate and len(audio) > 0:
        g = math.gcd(target_rate, sr)
        audio = resample_poly(audio, target_rate // g, sr // g).astype(numpy.float32)

    if len(audio) > 0:
        peak = float(numpy.max(numpy.abs(audio)))
        if peak > 0:
            audio = (audio * (target_peak / peak)).astype(numpy.float32)

    return numpy.ascontiguousarray(audio, dtype=numpy.float32)


@functools.lru_cache(maxsize=32)
def get_sound(name: str | None, sounds_dir: Path = SOUNDS_DIR) -> numpy.ndarray | None:
    """Resolve and cache a sound effect as 24 kHz mono float32 samples."""
    if not isinstance(name, str):
        return None
    key = name.strip()
    if not key or key.lower() == "none":
        return None

    path = resolve_sound_path(key, sounds_dir)
    if path is not None:
        return load_sound_file(path)

    if key.lower() == "default":
        return make_start_chime()

    logging.warning("Sound %r not found in %s", key, sounds_dir)
    return None


spawn_context = multiprocessing.get_context('spawn')
class TTSStreamer(spawn_context.Process):
    def __init__(
        self,
        queue: multiprocessing.Queue,
        wyoming_uri: str | None = wyoming_tts.URI,
        sounds_dir: Path = SOUNDS_DIR,
    ):
        super().__init__(daemon=True, name="Hermes Speaker")

        self.TARGET_GAIN = 3.0
        self._queue = queue
        self._msgs_streamed = 0
        self._packetizer = None
        self._audio_model = None
        self._model_lock = None
        self._wyoming_uri = wyoming_uri
        self._wyoming_thread = None
        self._sounds_dir = Path(sounds_dir)
        self._next_sound = None

    def run(self):
        setproctitle.setproctitle("Hermes Speaker")
        self._model_lock = threading.Lock()
        self._packetizer = audio_stream.AudioStreamer()
        logging.info("Loading Audio model")
        #self._audio_model =  load_model("nativ-community/phonon")
        self._audio_model = load_model(MODEL_NAME)
        # self._audio_model = load_model("mlx-community/orpheus-3b-0.1-ft-6bit")
        # self._audio_model = load_model("mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-6bit")
        
        dummy = "Warming up."
        try:
            for _ in self._audio_model.generate(dummy, voice='af_sarah', lang="a", speed=1.0, stream=True):
                pass  # consume and discard
        except RuntimeError as e:
            logging.error(f"TTS warm-up failed: {e}")

        if self._wyoming_uri:
            sample_rate = getattr(self._audio_model, "sample_rate", wyoming_tts.SAMPLE_RATE)
            self._wyoming_thread = wyoming_tts.start_wyoming_tts_thread(
                self.synthesize_chunks,
                uri=self._wyoming_uri,
                sample_rate=sample_rate,
                model_name=MODEL_NAME,
            )
        
        logging.info("TTS Streamer process running")
        try:
            while True:
                msg = self._queue.get()
                try:
                    self.process_message(msg)
                except Exception:
                    logging.exception("Failed to process TTS queue message; continuing")
                    continue

        except KeyboardInterrupt:
            logging.info("TTS Streamer process exiting")

    def send_sound(self) -> bool:
        """Push a sound effect directly to the packetizer."""
        if self._next_sound is None:
            return False
        sound_name, self._next_sound = self._next_sound, None
        try:
            audio_np = get_sound(sound_name, self._sounds_dir)
            if audio_np is None or len(audio_np) == 0:
                return False
            self._packetizer.push(audio_np)
        except Exception:
            logging.exception("Failed to send sound %r", sound_name)
            return False
        return True

    def process_message(self, msg) -> bool:
        """Process a single message popped from the TTS queue."""
        if msg == "__FLUSH__":
            self._packetizer.flush()
            self._msgs_streamed = 0
            self._next_sound = None
            return False

        elif not isinstance(msg, dict):
            msg = {"text": msg}

        if "sound" in msg:
            self._next_sound = msg.pop("sound")

        text = msg.get("text")
        if isinstance(text, str) and text.strip():
            self.send_tts(**msg)
            sent_any = True
        else:
            sent_any = self.send_sound()

        if sent_any:
            self._msgs_streamed += 1
        return sent_any

    def synthesize_chunks(self, text, speed=1.1, voice="af_sarah"):
        try:
            if isinstance(speed, bool):
                raise ValueError("speed must be numeric")
            speed = float(speed)
            if not numpy.isfinite(speed) or speed <= 0:
                raise ValueError("speed must be a positive finite number")
        except (TypeError, ValueError, OverflowError):
            logging.warning("Invalid TTS speed %r; using default speed 1.1", speed)
            speed = 1.1

        replacements = {
            # Sky / skies fixes (most important for you)
            "skies": "skize",
            "Skies": "Skize",
            "sky": "skai",
            "Sky": "Skai",
            "Tanana": "tan-uh-nuh",
            "tanana": "tan-uh-nuh",
            "Nenana": "knee-nann-uh",
            # ",": "-",
        }

        for old, new in replacements.items():
            text = text.replace(old, new)

        lang_code = "b" if isinstance(voice, str) and voice.startswith(("bf_", "bm_")) else "a"

        t0 = time.time()
        lock = self._model_lock if self._model_lock is not None else contextlib.nullcontext()
        with lock:
            try:
                for chunk in self._audio_model.generate(
                    text,
                    voice=voice,
                    lang=lang_code,
                    lang_code=lang_code,
                    speed=speed,
                    stream=True,
                ):
                    logging.info(f"Streamed sentence after {time.time() - t0} (length: {len(text)})")
                    audio = chunk.audio
                    rms = mx.sqrt(mx.mean(audio**2))
                    curr_db = 20 * numpy.log10(rms) if rms > 0 else -100
                    gain = 10**((-12 - curr_db) / 20)
                    normalized_mx = mx.tanh(audio * gain)
                    # normalized_mx = mx.tanh(chunk.audio * self.TARGET_GAIN)
                    audio_np = numpy.array(normalized_mx).astype(numpy.float32)
                    ####### DEBUG REMOVE #######
                    # logging.info(text)
                    # continue
                    ##################
                    yield audio_np
            except RuntimeError as e:
                logging.error(f"TTS generation failed for voice '{voice}': {e}")

    def send_tts(self, text, speed=1.1, voice="af_sarah"):
        for audio_np in self.synthesize_chunks(text, speed=speed, voice=voice):
            self.send_sound()
            self._packetizer.push(audio_np)
