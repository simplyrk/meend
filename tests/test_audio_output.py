"""Tests for the native audio output: the sound card's callback and what the HUD and recorder read from it.

No sound card is opened. The callback is entered the way PortAudio enters it, with a buffer to fill.
"""

from __future__ import annotations

import inspect
import math
import time

import numpy as np
import sounddevice as sd

from meend.audio_engine import MeendAudioEngine, write_stereo_wav
from meend.config import AppConfig
from meend.dsp_bridge import MEEND_RECORD_RING_FRAMES, MEEND_SCOPE_LEN, NativeAudioOutput, NativeMeendSynth
from meend.pitch_engine import MeendPitchEngine, RawTouch

SR = 48000


def _playing_synth() -> NativeMeendSynth:
    """A synth holding one bowed note over the drone. Two of them render the same samples."""
    cfg = AppConfig(preset="bowed_cello", rounding_mode="unrounded", drone_enabled=True)
    synth = NativeMeendSynth(SR)
    touch = RawTouch(1, 3, 0.4, 0.5, z_raw=0.8, direct_z=True)
    synth.push_state(MeendPitchEngine(cfg).process_frame([touch], now=1.0), cfg)
    return synth


def _mono(stereo: np.ndarray) -> np.ndarray:
    return np.float32(0.5) * (stereo[:, 0] + stereo[:, 1])


def test_callback_plays_what_the_engine_renders_and_keeps_level_and_scope():
    played, reference = _playing_synth(), _playing_synth()
    out = NativeAudioOutput(played)

    heard = []
    for frames in [64] * 30 + [100, 1500]:  # ends off a block boundary, then a block longer than the scope
        block = np.full((frames, 2), 9.0, dtype=np.float32)
        out.process(block)
        expected = np.empty((frames, 2), dtype=np.float32)
        level = reference.render_into(expected)
        assert np.array_equal(block.view(np.uint32), expected.view(np.uint32))
        assert out.rms == level > 0.0
        heard.append(block)
        recent = np.concatenate(heard)[-MEEND_SCOPE_LEN:]
        scope = out.read_scope()
        assert np.array_equal(scope[-len(recent) :], _mono(recent))
        assert not scope[: -len(recent)].any()  # nothing older has been played yet
    assert math.isfinite(out.cpu_pct) and out.cpu_pct > 0.0

    out.close()
    played.close()
    reference.close()


def test_muted_callback_writes_silence_and_leaves_the_engine_where_it_is():
    played, reference = _playing_synth(), _playing_synth()
    out = NativeAudioOutput(played)
    block = np.empty((64, 2), dtype=np.float32)
    expected = np.empty((64, 2), dtype=np.float32)
    for _ in range(20):
        out.process(block)
        reference.render_into(expected)
    scope_before = out.read_scope()

    out.set_muted(True)
    for _ in range(20):
        block.fill(9.0)
        out.process(block)
        assert not block.any()
    assert out.rms == 0.0 and out.cpu_pct == 0.0
    assert np.array_equal(out.read_scope(), scope_before)

    out.set_muted(False)
    out.process(block)
    reference.render_into(expected)  # the reference never rendered the muted stretch
    assert np.array_equal(block.view(np.uint32), expected.view(np.uint32))

    out.close()
    played.close()
    reference.close()


def test_recorder_hands_over_each_frame_once_and_counts_what_it_had_no_room_for():
    played = _playing_synth()
    out = NativeAudioOutput(played)

    def play(n_blocks: int, frames: int = 64) -> np.ndarray:
        blocks = []
        for _ in range(n_blocks):
            block = np.empty((frames, 2), dtype=np.float32)
            out.process(block)
            blocks.append(block)
        return np.concatenate(blocks)

    play(5)  # not recording yet
    assert len(out.read_recording()) == 0

    out.set_recording(True)
    first = play(7)
    assert np.array_equal(out.read_recording(), first)  # collected part way through the take
    second = play(3, frames=100)
    out.set_recording(False)
    play(4)  # after the take
    assert np.array_equal(out.read_recording(), second)
    assert len(out.read_recording()) == 0
    assert out.recording_dropped == 0

    # A take nobody collects in time: the ring keeps its first 65536 frames and counts the rest
    out.set_recording(True)
    play(2)
    out.set_recording(False)
    out.set_recording(True)  # a new take discards what the last one left behind
    long_take = play(MEEND_RECORD_RING_FRAMES // 1024 + 3, frames=1024)
    kept = out.read_recording()
    assert np.array_equal(kept, long_take[:MEEND_RECORD_RING_FRAMES])
    assert out.recording_dropped == len(long_take) - MEEND_RECORD_RING_FRAMES == 3 * 1024

    # Once read, the ring has room again
    more = play(2)
    assert np.array_equal(out.read_recording(), more)

    out.close()
    played.close()


def test_closed_synth_plays_silence_instead_of_being_rendered():
    synth = _playing_synth()
    out = NativeAudioOutput(synth)
    synth.close()
    assert not out.alive
    block = np.full((64, 2), 9.0, dtype=np.float32)
    out.process(block)
    assert not block.any()
    out.close()


class _FakeStream:
    """Stands in for a PortAudio stream: keeps what it was opened with and never touches a sound card."""

    latency = 0.004
    opened: list["_FakeStream"] = []

    def __init__(self, **settings) -> None:
        self.settings = settings
        self.started = False
        _FakeStream.opened.append(self)

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    def close(self) -> None:
        pass


def test_stream_is_opened_with_the_native_callback(monkeypatch):
    """PortAudio must be handed the C function itself, so no block ever waits for the interpreter."""
    _FakeStream.opened = []
    monkeypatch.setattr(sd, "_StreamBase", _FakeStream)
    monkeypatch.setattr(sd, "OutputStream", None)  # must not be needed
    played, reference = _playing_synth(), _playing_synth()
    engine = MeendAudioEngine(config=AppConfig(block_size=64), synth=played)

    assert engine.start() is True
    assert engine.callback_in_python is False
    (stream,) = _FakeStream.opened
    opened_with = stream.settings
    assert stream.started
    assert opened_with["kind"] == "output" and opened_with["wrap_callback"] is None
    assert (opened_with["samplerate"], opened_with["blocksize"], opened_with["channels"]) == (SR, 64, 2)
    assert (opened_with["dtype"], opened_with["latency"]) == ("float32", "low")

    # Call it as PortAudio will: through sounddevice's own declaration of a stream callback
    callback, userdata = opened_with["callback"], opened_with["userdata"]
    assert sd._ffi.typeof(callback) is sd._ffi.typeof("PaStreamCallback*")
    block = np.full((64, 2), 9.0, dtype=np.float32)
    expected = np.empty((64, 2), dtype=np.float32)
    for _ in range(10):
        result = callback(sd._ffi.NULL, sd._ffi.cast("void*", block.ctypes.data), 64, sd._ffi.NULL, 0, userdata)
        assert result == sd._lib.paContinue
        reference.render_into(expected)
        assert np.array_equal(block.view(np.uint32), expected.view(np.uint32))
    assert engine.get_status()["rms"] > 0.0
    wave, bars = engine.get_scope_and_spectrum(110)
    assert any(wave) and any(bars)

    engine.muted = True
    callback(sd._ffi.NULL, sd._ffi.cast("void*", block.ctypes.data), 64, sd._ffi.NULL, 0, userdata)
    assert not block.any()
    assert engine.get_status()["rms"] == 0.0 and engine.get_status()["muted"] is True

    engine.stop()
    played.close()
    reference.close()


def test_stream_falls_back_to_the_python_callback_when_sounddevice_has_no_raw_one(monkeypatch):
    def changed(**_settings):
        raise TypeError("unexpected keyword argument 'wrap_callback'")

    _FakeStream.opened = []
    monkeypatch.setattr(sd, "_StreamBase", changed)
    monkeypatch.setattr(sd, "OutputStream", _FakeStream)
    played, reference = _playing_synth(), _playing_synth()
    engine = MeendAudioEngine(config=AppConfig(block_size=64), synth=played)

    assert engine.start() is True
    assert engine.callback_in_python is True
    (stream,) = _FakeStream.opened
    assert stream.settings["callback"] == engine._output_callback
    block = np.empty((64, 2), dtype=np.float32)
    expected = np.empty((64, 2), dtype=np.float32)
    stream.settings["callback"](block, 64, None, None)
    reference.render_into(expected)
    assert np.array_equal(block.view(np.uint32), expected.view(np.uint32))

    engine.stop()
    played.close()
    reference.close()


def test_sounddevice_base_stream_still_takes_a_c_callback():
    """The native path leans on a class sounddevice keeps for libraries with their own callback.
    If a new release changes it, this fails here rather than the instrument quietly falling back."""
    accepted = set(inspect.signature(sd._StreamBase.__init__).parameters)
    needed = {"kind", "samplerate", "blocksize", "device", "channels", "dtype", "latency", "callback", "userdata", "wrap_callback"}
    assert needed <= accepted
    address = 0x1000
    assert int(sd._ffi.cast("uintptr_t", sd._ffi.cast("PaStreamCallback*", address))) == address


def test_recording_saves_exactly_what_was_played_while_it_ran(tmp_path):
    played, reference = _playing_synth(), _playing_synth()
    engine = MeendAudioEngine(config=AppConfig(), synth=played)
    block = np.empty((64, 2), dtype=np.float32)
    expected = np.empty((64, 2), dtype=np.float32)

    def play(n_blocks: int) -> np.ndarray:
        blocks = []
        for _ in range(n_blocks):
            engine._output_callback(block, 64, None, None)
            reference.render_into(expected)
            blocks.append(expected.copy())
        return np.concatenate(blocks)

    play(10)  # before the take
    engine.start_recording()
    take = [play(25)]
    time.sleep(0.15)  # long enough for the collecting thread to empty the ring at least once
    take.append(play(25))
    result = engine.stop_recording(output_dir=tmp_path)
    play(10)  # after it

    assert result["saved"] is True and result["duration_s"] == round(50 * 64 / SR, 2)
    want = tmp_path / "want.wav"
    write_stereo_wav(want, np.concatenate(take), SR)
    assert (tmp_path / result["filename"]).read_bytes() == want.read_bytes()
    assert engine.stop_recording(output_dir=tmp_path)["saved"] is False  # nothing is left for a second stop

    played.close()
    reference.close()
