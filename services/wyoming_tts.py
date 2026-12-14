import asyncio
import logging
import re
import threading
from functools import partial
from typing import Callable, Iterable, Optional

import numpy as np
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import Attribution, Describe, Info, TtsProgram, TtsVoice
from wyoming.server import AsyncEventHandler, AsyncServer
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
    SynthesizeVoice,
)

URI = "tcp://0.0.0.0:10200"
MODEL_NAME = "mlx-community/Kokoro-82M-bf16"
DEFAULT_VOICE = "af_sarah"
DEFAULT_BRITISH_VOICE = "bf_emma"
DEFAULT_SPEED = 1.1
SAMPLE_RATE = 24000
SAMPLE_WIDTH = 2  # 16-bit signed PCM
CHANNELS = 1
SAMPLES_PER_CHUNK = 1024

# Full English voice catalog for Kokoro-82M.
# Ordered with DEFAULT_VOICE first so clients that default to the first listed voice pick it.
KOKORO_ENGLISH_VOICES: tuple[tuple[str, str, str], ...] = (
    # American English — Female
    ("af_sarah", "en_US", "American English (Female) - Sarah"),
    ("af_heart", "en_US", "American English (Female) - Heart"),
    ("af_alloy", "en_US", "American English (Female) - Alloy"),
    ("af_aoede", "en_US", "American English (Female) - Aoede"),
    ("af_bella", "en_US", "American English (Female) - Bella"),
    ("af_jessica", "en_US", "American English (Female) - Jessica"),
    ("af_kore", "en_US", "American English (Female) - Kore"),
    ("af_nicole", "en_US", "American English (Female) - Nicole"),
    ("af_nova", "en_US", "American English (Female) - Nova"),
    ("af_river", "en_US", "American English (Female) - River"),
    ("af_sky", "en_US", "American English (Female) - Sky"),
    # American English — Male
    ("am_adam", "en_US", "American English (Male) - Adam"),
    ("am_echo", "en_US", "American English (Male) - Echo"),
    ("am_eric", "en_US", "American English (Male) - Eric"),
    ("am_fenrir", "en_US", "American English (Male) - Fenrir"),
    ("am_liam", "en_US", "American English (Male) - Liam"),
    ("am_michael", "en_US", "American English (Male) - Michael"),
    ("am_onyx", "en_US", "American English (Male) - Onyx"),
    ("am_puck", "en_US", "American English (Male) - Puck"),
    ("am_santa", "en_US", "American English (Male) - Santa"),
    # British English — Female
    ("bf_emma", "en_GB", "British English (Female) - Emma"),
    ("bf_alice", "en_GB", "British English (Female) - Alice"),
    ("bf_isabella", "en_GB", "British English (Female) - Isabella"),
    ("bf_lily", "en_GB", "British English (Female) - Lily"),
    # British English — Male
    ("bm_daniel", "en_GB", "British English (Male) - Daniel"),
    ("bm_fable", "en_GB", "British English (Male) - Fable"),
    ("bm_george", "en_GB", "British English (Male) - George"),
    ("bm_lewis", "en_GB", "British English (Male) - Lewis"),
)

KNOWN_VOICES: frozenset[str] = frozenset(name for name, _, _ in KOKORO_ENGLISH_VOICES)

_VOICE_ID_RE = re.compile(r"^[a-z]{2}_[a-z0-9_]+$")

# Split on sentence-ending punctuation followed by whitespace (avoiding decimals,
# single-letter abbreviations, and common titles) or on newlines.
_SENTENCE_BOUNDARY_RE = re.compile(
    r"(?:"
    r"(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bProf)"
    r"(?<!\bSr)(?<!\bJr)(?<!\bSt)(?<!\bvs)(?<!\betc)"
    r"(?<!\b[A-Za-z])"
    r"[.!?]+[\"'\)\]\u201d\u2019]*"
    r"\s+"
    r"|\n+"
    r")"
)

SynthesizeFn = Callable[[str, float, str], Iterable[np.ndarray]]


def build_wyoming_info(model_name: str = MODEL_NAME) -> Info:
    """Build Wyoming service Info advertising all English Kokoro voices."""
    voice_attribution = Attribution(
        name="MLX Community",
        url=f"https://huggingface.co/{model_name}",
    )
    voices = [
        TtsVoice(
            name=voice_id,
            description=description,
            attribution=voice_attribution,
            installed=True,
            languages=[language],
            version="0.1.0",
        )
        for voice_id, language, description in KOKORO_ENGLISH_VOICES
    ]

    return Info(
        tts=[
            TtsProgram(
                name="mlx-audio-tts",
                description="Text-to-speech via mlx-audio on Apple Silicon",
                attribution=Attribution(
                    name="Blaizzy",
                    url="https://github.com/Blaizzy/mlx-audio",
                ),
                installed=True,
                version="0.1.0",
                voices=voices,
                supports_synthesize_streaming=True,
            )
        ]
    )


def _is_valid_voice_spec(name: str) -> bool:
    parts = [p.strip() for p in name.split(",")]
    return bool(parts) and all(
        part in KNOWN_VOICES or bool(_VOICE_ID_RE.match(part))
        for part in parts
    )


def resolve_voice(voice: Optional[SynthesizeVoice]) -> str:
    """Map a Wyoming SynthesizeVoice request to a Kokoro voice id."""
    if voice is None:
        return DEFAULT_VOICE

    for candidate in (voice.name, voice.speaker):
        if candidate:
            if candidate in KNOWN_VOICES or _is_valid_voice_spec(candidate):
                return candidate
            logging.warning(
                "Unknown Wyoming TTS voice %r; falling back to default", candidate
            )

    if voice.language:
        lang = voice.language.lower().replace("_", "-")
        if lang.startswith("en-gb"):
            return DEFAULT_BRITISH_VOICE

    return DEFAULT_VOICE


class SentenceBuffer:
    """Incrementally extracts complete sentences from streamed text chunks."""

    def __init__(self) -> None:
        self._buffer = ""

    def add(self, text: str) -> list[str]:
        if not text:
            return []
        self._buffer += text
        sentences: list[str] = []
        last_end = 0
        for match in _SENTENCE_BOUNDARY_RE.finditer(self._buffer):
            sentence = self._buffer[last_end : match.end()].strip()
            if sentence:
                sentences.append(sentence)
            last_end = match.end()
        if last_end:
            self._buffer = self._buffer[last_end:]
        return sentences

    def flush(self) -> Optional[str]:
        remainder = self._buffer.strip()
        self._buffer = ""
        return remainder or None


class TtsEventHandler(AsyncEventHandler):
    """Handles Wyoming TTS events (both single-shot and streaming synthesis)."""

    def __init__(
        self,
        wyoming_info: Info,
        synthesize_fn: SynthesizeFn,
        sample_rate: int = SAMPLE_RATE,
        default_speed: float = DEFAULT_SPEED,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.wyoming_info_event = wyoming_info.event()
        self.synthesize_fn = synthesize_fn
        self.sample_rate = sample_rate
        self.default_speed = default_speed

        self._is_streaming = False
        self._stream_voice = DEFAULT_VOICE
        self._sentence_buffer = SentenceBuffer()
        self._audio_started = False
        self._samples_sent = 0

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self.wyoming_info_event)
            return True

        if Synthesize.is_type(event.type):
            if self._is_streaming:
                # Ignore legacy Synthesize event during an active streaming session.
                return True
            synthesize = Synthesize.from_event(event)
            voice = resolve_voice(synthesize.voice)
            self._reset_audio_state()
            try:
                await self._synthesize_text(synthesize.text, voice)
            except Exception:
                logging.exception("Error during Wyoming TTS synthesis")
            finally:
                await self._finish_audio_stream()
            return True

        if SynthesizeStart.is_type(event.type):
            start = SynthesizeStart.from_event(event)
            self._is_streaming = True
            self._stream_voice = resolve_voice(start.voice)
            self._sentence_buffer = SentenceBuffer()
            self._reset_audio_state()
            return True

        if SynthesizeChunk.is_type(event.type):
            if not self._is_streaming:
                return True
            chunk = SynthesizeChunk.from_event(event)
            for sentence in self._sentence_buffer.add(chunk.text):
                try:
                    await self._synthesize_text(sentence, self._stream_voice)
                except Exception:
                    logging.exception("Error during Wyoming streaming TTS chunk")
            return True

        if SynthesizeStop.is_type(event.type):
            if not self._is_streaming:
                return True
            try:
                remainder = self._sentence_buffer.flush()
                if remainder:
                    await self._synthesize_text(remainder, self._stream_voice)
            except Exception:
                logging.exception("Error flushing Wyoming streaming TTS")
            finally:
                await self._finish_audio_stream()
                self._is_streaming = False
                self._stream_voice = DEFAULT_VOICE
                self._sentence_buffer = SentenceBuffer()
                await self.write_event(SynthesizeStopped().event())
            return True

        return True

    def _reset_audio_state(self) -> None:
        self._audio_started = False
        self._samples_sent = 0

    async def _ensure_audio_started(self) -> None:
        if not self._audio_started:
            await self.write_event(
                AudioStart(
                    rate=self.sample_rate,
                    width=SAMPLE_WIDTH,
                    channels=CHANNELS,
                    timestamp=0,
                ).event()
            )
            self._audio_started = True

    async def _finish_audio_stream(self) -> None:
        await self._ensure_audio_started()
        timestamp = (self._samples_sent * 1_000) // self.sample_rate
        await self.write_event(AudioStop(timestamp=timestamp).event())
        self._reset_audio_state()

    async def _write_float32_audio(self, audio_np: np.ndarray) -> None:
        flat = np.asarray(audio_np, dtype=np.float32).flatten()
        if flat.size == 0:
            return

        await self._ensure_audio_started()
        pcm = (np.clip(flat, -1.0, 1.0) * 32767.0).astype("<i2")

        for start in range(0, len(pcm), SAMPLES_PER_CHUNK):
            sub = pcm[start : start + SAMPLES_PER_CHUNK]
            timestamp = (self._samples_sent * 1_000) // self.sample_rate
            await self.write_event(
                AudioChunk(
                    rate=self.sample_rate,
                    width=SAMPLE_WIDTH,
                    channels=CHANNELS,
                    audio=sub.tobytes(),
                    timestamp=timestamp,
                ).event()
            )
            self._samples_sent += len(sub)

    async def _synthesize_text(self, text: str, voice: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            return

        loop = asyncio.get_running_loop()
        chunk_queue: asyncio.Queue[Optional[object]] = asyncio.Queue()
        stop_event = threading.Event()

        def _produce() -> None:
            try:
                for audio_np in self.synthesize_fn(cleaned, self.default_speed, voice):
                    if stop_event.is_set():
                        break
                    loop.call_soon_threadsafe(chunk_queue.put_nowait, audio_np)
            except BaseException as exc:
                loop.call_soon_threadsafe(chunk_queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(chunk_queue.put_nowait, None)

        producer_task = asyncio.create_task(asyncio.to_thread(_produce))
        try:
            while True:
                item = await chunk_queue.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                await self._write_float32_audio(item)
        finally:
            stop_event.set()
            await producer_task


async def serve_wyoming_tts(
    synthesize_fn: SynthesizeFn,
    uri: str = URI,
    sample_rate: int = SAMPLE_RATE,
    model_name: str = MODEL_NAME,
    default_speed: float = DEFAULT_SPEED,
) -> None:
    """Run the Wyoming TTS AsyncServer until cancelled."""
    info = build_wyoming_info(model_name=model_name)
    server = AsyncServer.from_uri(uri)
    logging.info(f"Wyoming TTS listening on {uri}")
    await server.run(
        partial(
            TtsEventHandler,
            info,
            synthesize_fn,
            sample_rate,
            default_speed,
        )
    )


def start_wyoming_tts_thread(
    synthesize_fn: SynthesizeFn,
    uri: str = URI,
    sample_rate: int = SAMPLE_RATE,
    model_name: str = MODEL_NAME,
    default_speed: float = DEFAULT_SPEED,
) -> threading.Thread:
    """Start the Wyoming TTS server in a background daemon thread."""

    def _run() -> None:
        try:
            asyncio.run(
                serve_wyoming_tts(
                    synthesize_fn,
                    uri=uri,
                    sample_rate=sample_rate,
                    model_name=model_name,
                    default_speed=default_speed,
                )
            )
        except Exception:
            logging.exception("Wyoming TTS server thread exited with error")

    thread = threading.Thread(target=_run, name="WYOMING_TTS", daemon=True)
    thread.start()
    return thread
