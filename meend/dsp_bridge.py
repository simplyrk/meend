"""ctypes bridge to the native C++17 physical-modeling DSP engine."""

from __future__ import annotations

import ctypes
import logging
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from .config import AppConfig, NATIVE_DIR
from .pitch_engine import VoiceOutput

logger = logging.getLogger(__name__)

MEEND_MAX_VOICES = 16


class MeendVoiceCmd(ctypes.Structure):
    _fields_ = [
        ("finger_id", ctypes.c_int32),
        ("active", ctypes.c_int32),
        ("freq_hz", ctypes.c_float),
        ("z", ctypes.c_float),
        ("y", ctypes.c_float),
        ("strike_vel", ctypes.c_float),
        ("pan", ctypes.c_float),
        ("slide_speed", ctypes.c_float),
        ("trigger_seq", ctypes.c_int32),
        ("preset_override", ctypes.c_int32),
    ]


class MeendGlobalParams(ctypes.Structure):
    _fields_ = [
        ("preset", ctypes.c_int32),
        ("master_volume", ctypes.c_float),
        ("brightness", ctypes.c_float),
        ("z_sensitivity", ctypes.c_float),
        ("attack_ms", ctypes.c_float),
        ("release_ms", ctypes.c_float),
        ("reverb_wet", ctypes.c_float),
        ("reverb_size", ctypes.c_float),
        ("chorus_wet", ctypes.c_float),
        ("stereo_width", ctypes.c_float),
        ("drone_enabled", ctypes.c_int32),
        ("drone_hz", ctypes.c_float),
        ("drone_volume", ctypes.c_float),
    ]


def _load_native_library() -> ctypes.CDLL:
    if str(NATIVE_DIR) not in sys.path:
        sys.path.insert(0, str(NATIVE_DIR))
    import build as native_build  # type: ignore

    lib_path: Path = native_build.build_native_dsp(force=False)
    lib = ctypes.CDLL(str(lib_path))

    lib.meend_create.argtypes = [ctypes.c_int32]
    lib.meend_create.restype = ctypes.c_void_p

    lib.meend_destroy.argtypes = [ctypes.c_void_p]
    lib.meend_destroy.restype = None

    lib.meend_reset.argtypes = [ctypes.c_void_p]
    lib.meend_reset.restype = None

    lib.meend_push_state.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(MeendVoiceCmd),
        ctypes.c_int32,
        ctypes.POINTER(MeendGlobalParams),
    ]
    lib.meend_push_state.restype = None

    lib.meend_render.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
    ]
    lib.meend_render.restype = ctypes.c_float

    lib.meend_active_voice_count.argtypes = [ctypes.c_void_p]
    lib.meend_active_voice_count.restype = ctypes.c_int32
    return lib


class NativeMeendSynth:
    """Zero-GIL native C++17 real-time synthesizer wrapper."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = int(sample_rate)
        self._lib = _load_native_library()
        self._handle = self._lib.meend_create(self.sample_rate)
        if not self._handle:
            raise RuntimeError("meend_create returned NULL")

        self._voice_buf = (MeendVoiceCmd * MEEND_MAX_VOICES)()
        self._params = MeendGlobalParams()
        self.last_rms: float = 0.0

    def close(self) -> None:
        if self._handle:
            self._lib.meend_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def reset(self) -> None:
        if self._handle:
            self._lib.meend_reset(self._handle)

    def push_state(self, voices: Sequence[VoiceOutput], config: AppConfig) -> None:
        """Push continuous voice targets + global synth params atomically to C++ audio thread."""
        if not self._handle:
            return

        for i in range(MEEND_MAX_VOICES):
            slot_cmd = self._voice_buf[i]
            slot_cmd.finger_id = 0
            slot_cmd.active = 0
            slot_cmd.z = 0.0

        for v in voices:
            if 0 <= v.slot < MEEND_MAX_VOICES:
                slot_cmd = self._voice_buf[v.slot]
                slot_cmd.finger_id = int(v.finger_id)
                slot_cmd.active = 1 if v.active else 0
                slot_cmd.freq_hz = float(v.freq_hz)
                slot_cmd.z = float(v.z)
                slot_cmd.y = float(v.y)
                slot_cmd.strike_vel = float(v.strike_vel)
                slot_cmd.pan = float(v.pan)
                slot_cmd.slide_speed = float(v.slide_speed)
                slot_cmd.trigger_seq = int(v.trigger_seq)
                slot_cmd.preset_override = int(v.preset_override)

        p = self._params
        p.preset = int(config.preset_id)
        p.master_volume = float(config.master_volume)
        p.brightness = float(config.brightness)
        p.z_sensitivity = float(config.z_sensitivity)
        p.attack_ms = float(config.attack_ms)
        p.release_ms = float(config.release_ms)
        p.reverb_wet = float(config.reverb_wet)
        p.reverb_size = float(config.reverb_size)
        p.chorus_wet = float(config.chorus_wet)
        p.stereo_width = float(config.stereo_width)
        p.drone_enabled = 1 if config.drone_enabled else 0
        p.drone_hz = float(config.drone_hz)
        p.drone_volume = float(config.drone_volume)

        self._lib.meend_push_state(
            self._handle,
            self._voice_buf,
            MEEND_MAX_VOICES,
            ctypes.byref(p),
        )

    def render_into(self, out_stereo: np.ndarray) -> float:
        """Render stereo float32 audio directly into a contiguous (n_frames, 2) buffer."""
        if not self._handle:
            out_stereo.fill(0.0)
            return 0.0
        n_frames = int(out_stereo.shape[0])
        ptr = out_stereo.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        rms = float(self._lib.meend_render(self._handle, ptr, n_frames))
        self.last_rms = rms
        return rms

    def render(self, n_frames: int) -> np.ndarray:
        buf = np.empty((n_frames, 2), dtype=np.float32)
        self.render_into(buf)
        return buf

    @property
    def active_voice_count(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.meend_active_voice_count(self._handle))
