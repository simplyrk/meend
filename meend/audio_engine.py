"""Low-latency 64-sample CoreAudio OutputStream, live oscilloscope/FFT, and WAV recorder."""

from __future__ import annotations

import logging
import struct
import threading
import time
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd

from .config import AUDITIONS_DIR, AppConfig
from .dsp_bridge import NativeMeendSynth

logger = logging.getLogger(__name__)


def list_output_devices() -> list[dict]:
    """Return available CoreAudio output devices."""
    outputs: list[dict] = []
    try:
        devices = sd.query_devices()
        default_out = sd.default.device[1]
        for idx, dev in enumerate(devices):
            if dev["max_output_channels"] > 0:
                outputs.append(
                    {
                        "index": idx,
                        "name": str(dev["name"]),
                        "channels": int(dev["max_output_channels"]),
                        "sample_rate": float(dev["default_samplerate"]),
                        "low_latency_ms": round(float(dev["default_low_output_latency"]) * 1000.0, 2),
                        "default": idx == default_out,
                    }
                )
    except Exception as exc:
        logger.warning("Failed to query audio output devices: %s", exc)
    return outputs


class MeendAudioEngine:
    """Real-time 48 kHz / 64-sample CoreAudio stream backed by C++ NativeMeendSynth."""

    def __init__(self, config: AppConfig, synth: NativeMeendSynth) -> None:
        self.config = config
        self.synth = synth

        self._stream: Optional[sd.OutputStream] = None
        self._lock = threading.Lock()
        self.running = False
        self.output_active = False
        self.output_error: Optional[str] = None
        self.output_latency_ms: float = 0.0
        self.muted = False
        self.callback_cpu_pct: float = 0.0

        # Lock-free-ish circular oscilloscope buffer (1024 mono samples for waveform + FFT spectrum)
        self._scope_len = 1024
        self._scope_buf = np.zeros(self._scope_len, dtype=np.float32)
        self._scope_pos = 0
        self._scope_lock = threading.Lock()
        self._fft_win = np.hanning(self._scope_len).astype(np.float32)
        # Precompute 36 logarithmic frequency bins spanning 55 Hz .. 10 kHz
        freqs = np.fft.rfftfreq(self._scope_len, 1.0 / float(config.sample_rate))
        edges = np.geomspace(55.0, min(10500.0, 0.48 * config.sample_rate), 37)
        self._spec_slices: list[tuple[int, int]] = []
        for i in range(36):
            lo = int(np.searchsorted(freqs, edges[i]))
            hi = max(lo + 1, int(np.searchsorted(freqs, edges[i + 1])))
            self._spec_slices.append((lo, min(hi, len(freqs))))

        # Optional live stereo WAV session recorder
        self._rec_lock = threading.Lock()
        self.recording: bool = False
        self._rec_chunks: list[np.ndarray] = []
        self._rec_started_t: float = 0.0
        self.last_recording_path: Optional[str] = None

    def start(self) -> bool:
        with self._lock:
            self._stop_locked()
            self.running = True
            self.output_error = None
            try:
                stream = sd.OutputStream(
                    device=self.config.output_device,
                    samplerate=int(self.config.sample_rate),
                    blocksize=int(self.config.block_size),
                    channels=2,
                    dtype="float32",
                    latency="low",
                    callback=self._output_callback,
                )
                stream.start()
                self._stream = stream
                self.output_active = True
                self.output_latency_ms = float(stream.latency) * 1000.0
                logger.info(
                    "CoreAudio output started (dev=%s, sr=%d, block=%d, latency=%.2f ms)",
                    self.config.output_device,
                    self.config.sample_rate,
                    self.config.block_size,
                    self.output_latency_ms,
                )
                return True
            except Exception as exc:
                self.output_error = str(exc)
                self.output_active = False
                logger.error("CoreAudio output failed: %s", exc)
                return False

    def restart(self) -> bool:
        return self.start()

    def stop(self) -> None:
        with self._lock:
            self.running = False
            self._stop_locked()

    def _stop_locked(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self.output_active = False

    def _output_callback(self, outdata: np.ndarray, frames: int, _time_info, _status) -> None:
        t0 = time.perf_counter()
        if self.muted:
            outdata.fill(0.0)
            self.synth.last_rms = 0.0
            self.callback_cpu_pct = 0.0
            return

        self.synth.render_into(outdata)

        # Record stereo chunk if active
        if self.recording:
            with self._rec_lock:
                if self.recording:
                    self._rec_chunks.append(outdata.copy())

        # Copy mono mix into circular scope buffer
        mono = 0.5 * (outdata[:, 0] + outdata[:, 1])
        n = min(frames, self._scope_len)
        pos = self._scope_pos
        end = pos + n
        if end <= self._scope_len:
            self._scope_buf[pos:end] = mono[-n:]
        else:
            first = self._scope_len - pos
            self._scope_buf[pos:] = mono[-n : -n + first]
            self._scope_buf[: n - first] = mono[-n + first :]
        self._scope_pos = end % self._scope_len

        budget_s = frames / float(self.config.sample_rate)
        cpu = ((time.perf_counter() - t0) / max(1e-6, budget_s)) * 100.0
        self.callback_cpu_pct = 0.92 * self.callback_cpu_pct + 0.08 * cpu

    def get_scope_and_spectrum(self, wave_points: int = 128) -> tuple[list[float], list[float]]:
        """Return (downsampled_waveform, 36-band_log_spectrum) for 60fps HUD rendering."""
        pos = self._scope_pos
        # Reorder circular buffer chronologically
        ordered = np.concatenate((self._scope_buf[pos:], self._scope_buf[:pos]))
        # Downsample waveform cleanly
        step = max(1, len(ordered) // wave_points)
        wave_out = [round(float(v), 4) for v in ordered[::step][:wave_points]]

        # 36-band log-spaced dB-scaled spectrum in [0..1]
        spec_mag = np.abs(np.fft.rfft(ordered * self._fft_win)) / (self._scope_len * 0.25)
        bars: list[float] = []
        for lo, hi in self._spec_slices:
            val = float(np.max(spec_mag[lo:hi])) if hi > lo else 0.0
            db = 20.0 * np.log10(val + 1e-5)
            norm = max(0.0, min(1.0, (db + 54.0) / 52.0))
            bars.append(round(norm, 3))
        return wave_out, bars

    def start_recording(self) -> dict:
        with self._rec_lock:
            self._rec_chunks.clear()
            self.recording = True
            self._rec_started_t = time.perf_counter()
        return {"recording": True, "duration_s": 0.0}

    def stop_recording(self, output_dir: Path = AUDITIONS_DIR) -> dict:
        with self._rec_lock:
            was = self.recording
            self.recording = False
            chunks = list(self._rec_chunks)
            self._rec_chunks.clear()
        if not was or not chunks:
            return {"recording": False, "saved": False, "path": None, "duration_s": 0.0}

        audio = np.concatenate(chunks, axis=0)
        duration_s = len(audio) / float(self.config.sample_rate)
        output_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out_path = output_dir / f"meend-{self.config.preset}-{stamp}.wav"
        write_stereo_wav(out_path, audio, int(self.config.sample_rate))
        self.last_recording_path = str(out_path)
        logger.info("Saved Meend recording: %s (%.2f s)", out_path, duration_s)
        return {
            "recording": False,
            "saved": True,
            "path": str(out_path),
            "filename": out_path.name,
            "duration_s": round(duration_s, 2),
        }

    def get_status(self) -> dict:
        rec_dur = (time.perf_counter() - self._rec_started_t) if self.recording else 0.0
        return {
            "output_active": self.output_active,
            "output_error": self.output_error,
            "output_latency_ms": round(self.output_latency_ms, 2),
            "block_size": int(self.config.block_size),
            "sample_rate": int(self.config.sample_rate),
            "muted": self.muted,
            "rms": round(self.synth.last_rms, 4),
            "cpu_pct": round(self.callback_cpu_pct, 1),
            "active_voices": self.synth.active_voice_count,
            "recording": self.recording,
            "recording_duration_s": round(rec_dur, 1),
            "last_recording": self.last_recording_path,
        }


def write_stereo_wav(
    path: Path,
    stereo_f32: np.ndarray,
    sample_rate: int = 48000,
    bit_depth: int = 16,
    dither: bool = True,
) -> None:
    """Write float32 stereo array in [-1, 1] as 16-bit PCM, 24-bit PCM, or 32-bit IEEE float WAV."""
    arr = np.asarray(stereo_f32, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.column_stack((arr, arr))
    arr = np.clip(arr, -1.0, 1.0)
    n_frames = arr.shape[0]
    n_channels = 2

    if bit_depth == 16:
        scale = 32767.0
        scaled = arr * scale
        if dither:
            rng = np.random.default_rng(1337)
            scaled = scaled + (rng.uniform(-0.5, 0.5, scaled.shape) + rng.uniform(-0.5, 0.5, scaled.shape))
        pcm = np.clip(np.rint(scaled), -32768.0, 32767.0).astype("<i2")
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(n_channels)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm.tobytes())
        return

    if bit_depth == 24:
        # True 24-bit signed little-endian PCM with 1-LSB TPDF dithering for audiophile tails
        scale = 8388607.0
        scaled = arr * scale
        if dither:
            rng = np.random.default_rng(1337)
            scaled = scaled + (rng.uniform(-0.5, 0.5, scaled.shape) + rng.uniform(-0.5, 0.5, scaled.shape))
        ints = np.clip(np.rint(scaled), -8388608.0, 8388607.0).astype("<i4")
        raw4 = ints.view(np.uint8).reshape(-1, 4)
        raw3 = np.ascontiguousarray(raw4[:, :3])
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(n_channels)
            wf.setsampwidth(3)
            wf.setframerate(int(sample_rate))
            wf.writeframes(raw3.tobytes())
        return

    if bit_depth == 32:
        # Standard RIFF WAVE IEEE Float (format tag = 3, 32-bit float stereo)
        payload = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        data_size = len(payload)
        byte_rate = int(sample_rate) * n_channels * 4
        block_align = n_channels * 4
        # fmt chunk (18 bytes with cbSize=0) + fact chunk (4 bytes) + data chunk
        fmt_chunk = struct.pack(
            "<4sIHHIIHHH",
            b"fmt ", 18, 3, n_channels, int(sample_rate), byte_rate, block_align, 32, 0
        )
        fact_chunk = struct.pack("<4sII", b"fact", 4, n_frames)
        data_hdr = struct.pack("<4sI", b"data", data_size)
        riff_size = 4 + len(fmt_chunk) + len(fact_chunk) + len(data_hdr) + data_size
        riff_hdr = struct.pack("<4sI4s", b"RIFF", riff_size, b"WAVE")
        with open(path, "wb") as f:
            f.write(riff_hdr)
            f.write(fmt_chunk)
            f.write(fact_chunk)
            f.write(data_hdr)
            f.write(payload)
        return

    raise ValueError(f"Unsupported bit_depth={bit_depth}; choose 16, 24, or 32.")
