"""Unit and Wyoming-protocol tests for services/wyoming_tts.py."""
import asyncio
from typing import Iterable

import numpy as np
import pytest
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import Event, async_read_event, async_write_event
from wyoming.info import Describe, Info
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
    SynthesizeVoice,
)

from services import wyoming_tts


class _PipeWriter:
    """Minimal StreamWriter stand-in that feeds bytes into an asyncio.StreamReader."""

    def __init__(self, peer: asyncio.StreamReader) -> None:
        self._peer = peer
        self.closed = False

    def write(self, data: bytes) -> None:
        self._peer.feed_data(data)

    def writelines(self, lines: Iterable[bytes]) -> None:
        for line in lines:
            self._peer.feed_data(line)

    async def drain(self) -> None:
        await asyncio.sleep(0)

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._peer.feed_eof()


def _sine(freq: float = 440.0, samples: int = 2500, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(samples, dtype=np.float32) / wyoming_tts.SAMPLE_RATE
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


async def _read_until(reader: asyncio.StreamReader, stop_check) -> list[Event]:
    events: list[Event] = []
    while True:
        event = await asyncio.wait_for(async_read_event(reader), timeout=2.0)
        assert event is not None, "Unexpected EOF before stop event"
        events.append(event)
        if stop_check(event):
            return events


class _HandlerSession:
    """Drives TtsEventHandler over real Wyoming wire framing in-memory."""

    def __init__(self, synthesize_fn, sample_rate: int = wyoming_tts.SAMPLE_RATE):
        self.c2s_reader = asyncio.StreamReader()
        self.c2s_writer = _PipeWriter(self.c2s_reader)
        self.s2c_reader = asyncio.StreamReader()
        self.s2c_writer = _PipeWriter(self.s2c_reader)
        self.info = wyoming_tts.build_wyoming_info()
        self.handler = wyoming_tts.TtsEventHandler(
            self.info,
            synthesize_fn,
            sample_rate,
            wyoming_tts.DEFAULT_SPEED,
            self.c2s_reader,
            self.s2c_writer,
        )
        self._task: asyncio.Task | None = None

    async def __aenter__(self):
        self._task = asyncio.create_task(self.handler.run())
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self.c2s_writer.close()
        if self._task is not None:
            await asyncio.wait_for(self._task, timeout=2.0)

    async def send(self, event: Event) -> None:
        await async_write_event(event, self.c2s_writer)

    async def read(self) -> Event:
        event = await asyncio.wait_for(async_read_event(self.s2c_reader), timeout=2.0)
        assert event is not None
        return event

    async def read_until(self, stop_check) -> list[Event]:
        return await _read_until(self.s2c_reader, stop_check)


# --------------------------------------------------------------------------- info & voices


def test_wyoming_info_advertises_english_voices_and_streaming():
    info = wyoming_tts.build_wyoming_info()
    assert len(info.tts) == 1
    program = info.tts[0]
    assert program.supports_synthesize_streaming is True
    voice_names = [v.name for v in program.voices]
    assert voice_names[0] == wyoming_tts.DEFAULT_VOICE
    assert len(voice_names) == len(wyoming_tts.KOKORO_ENGLISH_VOICES)
    assert {"af_sarah", "af_bella", "am_adam", "am_liam", "bf_emma", "bm_george"} <= set(voice_names)

    us_voices = [v for v in program.voices if "en_US" in v.languages]
    gb_voices = [v for v in program.voices if "en_GB" in v.languages]
    assert len(us_voices) == 20
    assert len(gb_voices) == 8


@pytest.mark.parametrize(
    ("voice_req", "expected"),
    [
        (None, "af_sarah"),
        (SynthesizeVoice(name="am_adam"), "am_adam"),
        (SynthesizeVoice(name="bf_lily"), "bf_lily"),
        (SynthesizeVoice(speaker="af_bella"), "af_bella"),
        (SynthesizeVoice(name="af_bella,af_sarah"), "af_bella,af_sarah"),
        (SynthesizeVoice(language="en_GB"), "bf_emma"),
        (SynthesizeVoice(language="en-gb"), "bf_emma"),
        (SynthesizeVoice(language="en_US"), "af_sarah"),
        (SynthesizeVoice(name="not a real voice"), "af_sarah"),
        (SynthesizeVoice(name="invalid!", language="en-GB"), "bf_emma"),
    ],
)
def test_resolve_voice(voice_req, expected):
    assert wyoming_tts.resolve_voice(voice_req) == expected


# --------------------------------------------------------------------------- sentence buffer


def test_sentence_buffer_handles_streaming_tokens_and_decimals():
    buf = wyoming_tts.SentenceBuffer()
    emitted = []
    for token in ["The ", "temp ", "is ", "72.", "5 ", "degrees. ", "Dr. ", "Smith ", "smiled!"]:
        emitted.extend(buf.add(token))
    assert emitted == ["The temp is 72.5 degrees."]
    assert buf.flush() == "Dr. Smith smiled!"
    assert buf.flush() is None


def test_sentence_buffer_handles_newlines_and_multiple_sentences():
    buf = wyoming_tts.SentenceBuffer()
    emitted = buf.add("First line\nSecond sentence. Third sentence? Trailing")
    assert emitted == ["First line", "Second sentence.", "Third sentence?"]
    assert buf.flush() == "Trailing"


# --------------------------------------------------------------------------- protocol tests


def test_describe_and_single_shot_synthesize():
    calls: list[tuple[str, float, str]] = []
    expected_audio = _sine(samples=2500)

    def fake_synth(text: str, speed: float, voice: str):
        calls.append((text, speed, voice))
        yield expected_audio

    async def run():
        async with _HandlerSession(fake_synth) as sess:
            await sess.send(Describe().event())
            info_event = await sess.read()
            info = Info.from_event(info_event)
            assert info.tts[0].supports_synthesize_streaming is True
            assert len(info.tts[0].voices) == len(wyoming_tts.KOKORO_ENGLISH_VOICES)

            await sess.send(
                Synthesize(text="Hello from Home Assistant.", voice=SynthesizeVoice(name="bm_george")).event()
            )
            events = await sess.read_until(lambda e: AudioStop.is_type(e.type))

            assert AudioStart.is_type(events[0].type)
            start = AudioStart.from_event(events[0])
            assert (start.rate, start.width, start.channels) == (24000, 2, 1)

            chunks = [AudioChunk.from_event(e) for e in events[1:-1]]
            assert len(chunks) == 3  # 2500 samples / 1024 samples per chunk -> 1024 + 1024 + 452
            assert [c.timestamp for c in chunks] == [0, 42, 85]

            pcm = np.frombuffer(b"".join(c.audio for c in chunks), dtype="<i2")
            assert len(pcm) == len(expected_audio)
            assert np.allclose(pcm / 32767.0, expected_audio, atol=1 / 32767.0)

            stop = AudioStop.from_event(events[-1])
            assert stop.timestamp == (2500 * 1000) // 24000

    asyncio.run(run())
    assert calls == [("Hello from Home Assistant.", wyoming_tts.DEFAULT_SPEED, "bm_george")]


def test_single_shot_empty_text_still_emits_start_and_stop():
    calls = []

    def fake_synth(text: str, speed: float, voice: str):
        calls.append(text)
        yield _sine(samples=100)

    async def run():
        async with _HandlerSession(fake_synth) as sess:
            await sess.send(Synthesize(text="   ").event())
            events = await sess.read_until(lambda e: AudioStop.is_type(e.type))
            assert [e.type for e in events] == ["audio-start", "audio-stop"]

    asyncio.run(run())
    assert calls == []


def test_streaming_synthesis_emits_audio_before_stop_and_ignores_legacy_synthesize():
    calls: list[tuple[str, float, str]] = []
    chunk_samples = 1024

    def fake_synth(text: str, speed: float, voice: str):
        calls.append((text, speed, voice))
        yield _sine(samples=chunk_samples)

    async def run():
        async with _HandlerSession(fake_synth) as sess:
            await sess.send(SynthesizeStart(voice=SynthesizeVoice(name="bf_emma")).event())
            # Legacy Synthesize during an active stream must be ignored.
            await sess.send(Synthesize(text="Should be ignored.").event())

            await sess.send(SynthesizeChunk(text="First sentence. ").event())
            # Audio for the first sentence should arrive immediately, before SynthesizeStop.
            first_start = await sess.read()
            first_chunk = await sess.read()
            assert AudioStart.is_type(first_start.type)
            assert AudioChunk.is_type(first_chunk.type)
            assert AudioChunk.from_event(first_chunk).samples == chunk_samples

            await sess.send(SynthesizeChunk(text="Second part").event())
            await sess.send(SynthesizeStop().event())

            tail = await sess.read_until(lambda e: SynthesizeStopped.is_type(e.type))
            assert [e.type for e in tail] == ["audio-chunk", "audio-stop", "synthesize-stopped"]
            assert AudioStop.from_event(tail[1]).timestamp == (2 * chunk_samples * 1000) // 24000

    asyncio.run(run())
    assert calls == [
        ("First sentence.", wyoming_tts.DEFAULT_SPEED, "bf_emma"),
        ("Second part", wyoming_tts.DEFAULT_SPEED, "bf_emma"),
    ]


def test_streaming_empty_session_finishes_cleanly():
    def fake_synth(text: str, speed: float, voice: str):
        raise AssertionError("Should not synthesize empty text")

    async def run():
        async with _HandlerSession(fake_synth) as sess:
            await sess.send(SynthesizeStart().event())
            await sess.send(SynthesizeChunk(text="   ").event())
            await sess.send(SynthesizeStop().event())
            events = await sess.read_until(lambda e: SynthesizeStopped.is_type(e.type))
            assert [e.type for e in events] == ["audio-start", "audio-stop", "synthesize-stopped"]

    asyncio.run(run())


def test_synthesis_error_does_not_break_connection():
    attempt = 0

    def flaky_synth(text: str, speed: float, voice: str):
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            raise RuntimeError("boom")
        yield _sine(samples=512)

    async def run():
        async with _HandlerSession(flaky_synth) as sess:
            await sess.send(Synthesize(text="First fails.").event())
            first_events = await sess.read_until(lambda e: AudioStop.is_type(e.type))
            assert [e.type for e in first_events] == ["audio-start", "audio-stop"]

            await sess.send(Synthesize(text="Second succeeds.").event())
            second_events = await sess.read_until(lambda e: AudioStop.is_type(e.type))
            assert [e.type for e in second_events] == ["audio-start", "audio-chunk", "audio-stop"]

    asyncio.run(run())
    assert attempt == 2
