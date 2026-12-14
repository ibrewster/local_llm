import contextlib
import logging
import multiprocessing
import threading
import time

import setproctitle

import numpy

import mlx.core as mx
from mlx_audio.tts import load_model

from services import wyoming_tts
from . import audio_stream

MODEL_NAME = "mlx-community/Kokoro-82M-bf16"

spawn_context = multiprocessing.get_context('spawn')
class TTSStreamer(spawn_context.Process):
    def __init__(self, queue:multiprocessing.Queue, wyoming_uri: str | None = wyoming_tts.URI):
        super().__init__(daemon=True, name="Hermes Speaker")

        self.TARGET_GAIN = 3.0
        self._queue = queue
        self._msgs_streamed = 0
        self._packetizer = None
        self._audio_model = None
        self._model_lock = None
        self._wyoming_uri = wyoming_uri
        self._wyoming_thread = None

    def run(self):
        setproctitle.setproctitle("Hermes Speaker")
        self._model_lock = threading.Lock()
        self._packetizer = audio_stream.AudioPacketizer()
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
                if msg == "__FLUSH__":
                    self._packetizer.flush()
                    self._msgs_streamed = 0
                    continue

                if not isinstance(msg, (tuple, list)):
                    msg = (msg, )

                try:
                    self.send_tts(*msg)
                except Exception:
                    logging.exception("Failed to process TTS queue message; continuing")
                    continue
                self._msgs_streamed += 1


        except KeyboardInterrupt:
            logging.info("TTS Streamer process exiting")

    def synthesize_chunks(self, data, speed=1.1, voice="af_sarah"):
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
            data = data.replace(old, new)

        lang_code = "b" if isinstance(voice, str) and voice.startswith(("bf_", "bm_")) else "a"

        t0 = time.time()
        lock = self._model_lock if self._model_lock is not None else contextlib.nullcontext()
        with lock:
            try:
                for chunk in self._audio_model.generate(
                    data,
                    voice=voice,
                    lang=lang_code,
                    lang_code=lang_code,
                    speed=speed,
                    stream=True,
                ):
                    logging.info(f"Streamed sentence after {time.time() - t0} (length: {len(data)})")
                    audio = chunk.audio
                    rms = mx.sqrt(mx.mean(audio**2))
                    curr_db = 20 * numpy.log10(rms) if rms > 0 else -100
                    gain = 10**((-12 - curr_db) / 20)
                    normalized_mx = mx.tanh(audio * gain)
                    # normalized_mx = mx.tanh(chunk.audio * self.TARGET_GAIN)
                    audio_np = numpy.array(normalized_mx).astype(numpy.float32)
                    ####### DEBUG REMOVE #######
                    # logging.info(data)
                    # continue
                    ##################
                    yield audio_np
            except RuntimeError as e:
                logging.error(f"TTS generation failed for voice '{voice}': {e}")

    def send_tts(self, data, speed=1.1, voice="af_sarah"):
        for audio_np in self.synthesize_chunks(data, speed=speed, voice=voice):
            self._packetizer.push(audio_np)
