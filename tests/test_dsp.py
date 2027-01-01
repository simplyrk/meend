"""Tests for the native C++17 physical-modeling DSP engine."""

from __future__ import annotations

import math

import numpy as np

from meend.config import AppConfig, INSTRUMENTS, midi_to_hz
from meend.dsp_bridge import NativeMeendSynth
from meend.pitch_engine import MeendPitchEngine, RawTouch


def _spectral_centroid(mono: np.ndarray, sr: int = 48000) -> float:
    win = np.hanning(len(mono))
    mag = np.abs(np.fft.rfft(mono * win))
    freqs = np.fft.rfftfreq(len(mono), 1.0 / sr)
    return float(np.sum(freqs * mag) / (np.sum(mag) + 1e-12))


def _render_steady_note(preset: str, midi: float, y: float, z: float, duration_s: float = 0.45, sr: int = 48000) -> np.ndarray:
    cfg = AppConfig(
        preset=preset,
        reverb_wet=0.0,
        chorus_wet=0.0,
        rounding_mode="unrounded",
        center_octave=4,
        octave_span=8.0,  # C0 (12) .. C8 (108)
        edge_margin_x=0.0,
        edge_margin_y=0.0,
    )
    synth = NativeMeendSynth(sr)
    pe = MeendPitchEngine(cfg)
    x = (midi - cfg.base_midi) / (cfg.octave_span * 12.0)
    voices = pe.process_frame([RawTouch(1, 3, x, y, z_raw=z, direct_z=True)], now=1.0)
    synth.push_state(voices, cfg)
    n_blocks = int(round(duration_s * sr / 64))
    audio = np.concatenate([synth.render(64) for _ in range(n_blocks)], axis=0)
    synth.close()
    return audio


def test_all_8_instruments_stable_audible_and_tuned_across_registers():
    sr = 48000
    for inst in INSTRUMENTS:
        for midi in (48.0, 60.0, 76.0, 96.0):  # C3, C4, E5, and high C7!
            audio = _render_steady_note(inst["key"], midi=midi, y=0.45, z=0.68, duration_s=0.35, sr=sr)
            assert np.all(np.isfinite(audio)), f"Non-finite audio in {inst['key']} @ MIDI {midi}"
            rms = float(np.sqrt(np.mean(audio**2)))
            peak = float(np.max(np.abs(audio)))
            assert rms > 0.012, f"{inst['key']} too quiet @ MIDI {midi}: rms={rms:.4f}"
            assert peak <= 0.995, f"{inst['key']} clipped @ MIDI {midi}: peak={peak:.4f}"

            mono = audio[len(audio) // 2 :, 0]
            spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), n=65536))
            freqs = np.fft.rfftfreq(65536, 1.0 / sr)
            f0 = midi_to_hz(midi)
            band = (freqs >= f0 * 0.7) & (freqs <= min(sr * 0.44, f0 * 6.5))
            peak_hz = float(freqs[band][np.argmax(spec[band])])
            ratios = [abs(peak_hz / (k * f0) - 1.0) for k in range(1, 7)]
            assert min(ratios) < 0.035, f"{inst['key']} out of tune: target f0={f0:.1f}Hz, peak={peak_hz:.1f}Hz"


def test_z_pressure_controls_loudness_and_brightness():
    for preset in ("bowed_cello", "modal_brass", "wavefold_fm", "celestial_pad"):
        soft = _render_steady_note(preset, midi=57.0, y=0.5, z=0.18, duration_s=0.4)
        firm = _render_steady_note(preset, midi=57.0, y=0.5, z=0.90, duration_s=0.4)
        rms_soft = float(np.sqrt(np.mean(soft[4000:] ** 2)))
        rms_firm = float(np.sqrt(np.mean(firm[4000:] ** 2)))
        assert rms_firm > rms_soft * 1.8, f"{preset}: firm Z not louder ({rms_soft:.3f} vs {rms_firm:.3f})"

        cent_soft = _spectral_centroid(soft[4000:, 0])
        cent_firm = _spectral_centroid(firm[4000:, 0])
        assert cent_firm > cent_soft * 1.15, f"{preset}: firm Z did not brighten ({cent_soft:.0f} vs {cent_firm:.0f}Hz)"


def test_y_axis_morphs_timbre_across_physical_models():
    tasto = _render_steady_note("bowed_cello", midi=55.0, y=0.05, z=0.72)
    pont = _render_steady_note("bowed_cello", midi=55.0, y=0.95, z=0.72)
    assert _spectral_centroid(pont[4000:, 0]) > _spectral_centroid(tasto[4000:, 0]) * 1.15

    oo = _render_steady_note("vocal_choir", midi=57.0, y=0.0, z=0.75)
    ee = _render_steady_note("vocal_choir", midi=57.0, y=1.0, z=0.75)
    assert _spectral_centroid(ee[4000:, 0]) > _spectral_centroid(oo[4000:, 0]) * 1.35

    horn = _render_steady_note("modal_brass", midi=57.0, y=0.05, z=0.75)
    flare = _render_steady_note("modal_brass", midi=57.0, y=0.95, z=0.75)
    assert _spectral_centroid(flare[4000:, 0]) > _spectral_centroid(horn[4000:, 0]) * 1.25


def test_bansuri_flute_physical_octave_overblow():
    sr = 48000
    f0 = midi_to_hz(60.0)
    normal = _render_steady_note("bansuri_flute", midi=60.0, y=0.5, z=0.45, duration_s=0.45, sr=sr)
    overblown = _render_steady_note("bansuri_flute", midi=60.0, y=0.65, z=1.00, duration_s=0.45, sr=sr)

    def _band_energy(sig: np.ndarray, target_hz: float) -> float:
        spec = np.abs(np.fft.rfft(sig * np.hanning(len(sig)), n=65536))
        freqs = np.fft.rfftfreq(65536, 1.0 / sr)
        mask = (freqs >= target_hz * 0.92) & (freqs <= target_hz * 1.08)
        return float(np.max(spec[mask]))

    e1_norm = _band_energy(normal[8000:, 0], f0)
    e2_norm = _band_energy(normal[8000:, 0], 2 * f0)
    e1_over = _band_energy(overblown[8000:, 0], f0)
    e2_over = _band_energy(overblown[8000:, 0], 2 * f0)

    assert e1_norm > e2_norm
    assert e2_over > e1_over


def test_smooth_glissando_is_click_free_and_polyphonic_chord_never_clips():
    sr = 48000
    cfg = AppConfig(
        preset="bowed_cello",
        rounding_mode="unrounded",
        reverb_wet=0.35,
        chorus_wet=0.25,
        drone_enabled=True,
        drone_volume=0.25,
        edge_margin_x=0.0,
        edge_margin_y=0.0,
    )
    synth = NativeMeendSynth(sr)
    pe = MeendPitchEngine(cfg)

    chunks = []
    t = 1.0
    for step in range(40):
        x = 0.25 + 0.50 * (step / 39.0)
        y = 0.25 + 0.50 * math.sin(step * 0.15)
        voices = pe.process_frame([RawTouch(1, 4, x, y, z_raw=0.72, direct_z=True)], now=t)
        synth.push_state(voices, cfg)
        for _ in range(7):
            chunks.append(synth.render(64))
        t += 0.01

    glide = np.concatenate(chunks, axis=0)
    max_diff = float(np.max(np.abs(np.diff(glide[2000:, 0]))))
    assert max_diff < 0.22, f"Glissando click detected: max sample jump={max_diff:.3f}"

    chord_touches = [
        RawTouch(i + 1, 4, i / 9.0, 0.55, z_raw=0.98, direct_z=True) for i in range(10)
    ]
    voices = pe.process_frame(chord_touches, now=t + 0.01)
    assert len(voices) == 10
    synth.push_state(voices, cfg)
    chord_audio = np.concatenate([synth.render(64) for _ in range(250)], axis=0)
    assert np.all(np.isfinite(chord_audio))
    assert float(np.max(np.abs(chord_audio))) <= 0.995
    assert synth.active_voice_count == 10

    cfg.release_ms = 120.0
    cfg.drone_enabled = False
    cfg.reverb_wet = 0.0
    voices_off = pe.process_frame([], now=t + 0.5)
    synth.push_state(voices_off, cfg)
    tail = np.concatenate([synth.render(64) for _ in range(900)], axis=0)
    assert float(np.max(np.abs(tail[-512:]))) < 0.003
    assert synth.active_voice_count == 0
    synth.close()
