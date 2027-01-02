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


def _breath_under_tone_db(mono: np.ndarray, f0: float, sr: int = 48000) -> float:
    """How far a steady note's breath (everything that is not a harmonic) sits under its harmonics, in dB."""
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1.0 / sr)
    near = np.flatnonzero((freqs > f0 * 0.97) & (freqs < f0 * 1.03))
    i = int(near[np.argmax(spec[near])])
    # The voice plays a touch sharp with pressure, so read the pitch off the peak before placing the harmonics
    a, b, c = np.log(spec[i - 1 : i + 2])
    f_played = freqs[i] + 0.5 * (a - c) / (a - 2.0 * b + c) * freqs[1]
    k = np.maximum(1.0, np.rint(freqs / f_played))
    harmonic = np.abs(freqs - k * f_played) <= 8.0
    heard = freqs >= 60.0
    return float(10.0 * np.log10(spec[harmonic & heard].sum() / spec[~harmonic & heard].sum()))


def test_bansuri_flute_breath_stays_far_under_the_held_note():
    sr = 48000

    def breath_db(midi: float, y: float) -> float:
        audio = _render_steady_note("bansuri_flute", midi=midi, y=y, z=0.65, duration_s=1.5, sr=sr)
        return _breath_under_tone_db(audio[sr // 2 :, 0], midi_to_hz(midi), sr)

    # Mid Y is what a render uses unless told otherwise: a held note there is nearly all tone, in every register
    for midi in (57.0, 69.0, 81.0):
        db = breath_db(midi, 0.5)
        assert db > 30.0, f"breath only {db:.1f} dB under a held flute note @ MIDI {midi}"

    # The top of the Y axis still brings the breath in
    assert breath_db(69.0, 1.0) < breath_db(69.0, 0.5) - 6.0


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


def _play_script(call_frames) -> tuple[np.ndarray, int]:
    """Play a short scripted performance; `call_frames(remaining)` picks the size of each render call."""
    sr = 48000
    cfg = AppConfig(preset="bowed_cello", rounding_mode="unrounded", release_ms=60.0, edge_margin_x=0.0, edge_margin_y=0.0)
    synth = NativeMeendSynth(sr)
    pe = MeendPitchEngine(cfg)
    finger = lambda fid, state, x, z: RawTouch(fid, state, x, 0.5, z_raw=z, direct_z=True)  # noqa: E731
    # (touches, settings to change first, frames to render)
    script = [
        ([], {}, 2400),                                                   # nothing has played yet
        ([finger(1, 3, 0.40, 0.7)], {}, 4800),
        ([finger(1, 4, 0.45, 0.9), finger(2, 3, 0.60, 0.5)], {}, 4800),
        ([], {}, 24000),                                                  # release tails ring out...
        ([], {}, 48000),                                                  # ...into a second of silence
        ([finger(3, 3, 0.30, 0.8)], {"preset": "bansuri_flute", "drone_enabled": True}, 4800),
        ([], {"preset": "glass_harmonica"}, 24000),
    ]
    out = np.zeros((sum(n for _, _, n in script), 2), dtype=np.float32)
    pos = 0
    now = 1.0
    for touches, changes, frames in script:
        for key, val in changes.items():
            setattr(cfg, key, val)
        now += 0.01
        synth.push_state(pe.process_frame(touches, now=now), cfg)
        end = pos + frames
        while pos < end:
            n = min(call_frames(end - pos), end - pos)
            synth.render_into(out[pos : pos + n])
            pos += n
    voices_left = synth.active_voice_count
    synth.close()
    return out, voices_left


def test_audio_does_not_depend_on_how_rendering_is_split_into_calls():
    """Silent voices are stepped once per call and the composer renders whole control steps in one call:
    both rely on the samples being the same however a stretch of audio is divided into calls."""
    sizes = iter([1, 2, 3, 5, 17, 31, 100, 257, 480, 1024] * 2000)
    reference, voices_ref = _play_script(lambda rem: 64)
    assert float(np.max(np.abs(reference))) > 0.05
    for name, call_frames in (
        ("whole steps", lambda rem: rem),
        ("odd sizes", lambda rem: next(sizes)),
        ("single frames", lambda rem: 1),
    ):
        audio, voices = _play_script(call_frames)
        assert np.array_equal(audio.view(np.uint32), reference.view(np.uint32)), f"{name} changed the samples"
        assert voices == voices_ref


def _tanpura_by_its_formula(sa_hz: float, volume: float, sr: int, n_frames: int) -> np.ndarray:
    """The tanpura drone as its definition reads: 4 strings of 8 harmonics, each string plucked every 5 s,
    each harmonic decaying as exp(-dec * age), jawari shimmer on harmonics 4 and up. What the drone
    carries from one sample to the next (phases, ages, clock, gain) is kept in single precision as the
    engine keeps it, because that rounding is part of the sound: the gain, for one, settles 0.003% short
    of its target. Everything else is double."""
    f32, f64 = np.float32, np.float64
    dt = f32(1.0) / f32(sr)
    ratios = np.array([0.75, 1.0007, 0.9994, 0.50], dtype=f32)
    amps = np.array([0.36, 0.28, 0.23, 0.20, 0.16, 0.12, 0.08, 0.05], dtype=f64)
    dec = np.array([0.38 + h * (0.04 if h < 3 else 0.14) for h in range(8)], dtype=f64)
    pans_l = np.array([0.64, 0.54, 0.46, 0.37])
    pans_r = np.array([0.36, 0.46, 0.54, 0.63])
    fh = (f32(sa_hz) * ratios)[:, None] * np.arange(1, 9, dtype=f32)[None, :]          # float32, (4, 8)
    phases = np.zeros((4, 8), dtype=f32)
    ages = np.array([0.0, 1.25, 2.5, 3.75], dtype=f32)
    clock = f32(0.0)
    a_gain = f32(1.0) - np.exp(f32(-1.0) / (f32(0.06) * f32(sr)))
    target = f32(volume)
    gain = f32(0.0)
    dc_x = np.zeros(2)
    dc_y = np.zeros(2)
    out = np.zeros((n_frames, 2))
    for n in range(n_frames):
        gain = f32(gain + a_gain * (target - gain))
        raw = np.zeros(2)
        if gain >= f32(1e-4):
            clock = f32(clock + dt)
            ages = (ages + dt).astype(f32)
            ages = np.where(ages >= f32(5.0), (ages - f32(5.0)).astype(f32), ages)
            stepped = (phases.astype(f64) + fh.astype(f64) * f64(dt)).astype(f32)   # rounded once, then wrapped
            phases = stepped - np.floor(stepped)
            age = ages.astype(f64)
            env = np.minimum(1.0, age / 0.045) * np.minimum(1.0, (5.0 - age) / 0.14)
            jawari = 0.55 + 0.45 * np.sin(2 * np.pi * (0.28 * f64(clock) + 0.21 * np.arange(4)))
            shimmer = np.where(np.arange(8)[None, :] >= 3, (0.45 + 0.55 * jawari)[:, None], 1.0)
            modes = np.sin(2 * np.pi * phases.astype(f64)) * amps[None, :] * np.exp(-dec[None, :] * age[:, None]) * shimmer
            strings = modes.sum(axis=1) * env
            raw = np.array([np.dot(strings, pans_l), np.dot(strings, pans_r)]) * f64(gain) * 0.26
        dc_y = raw - dc_x + 0.9976 * dc_y          # the engine's master DC blocker
        dc_x = raw
        out[n] = dc_y * 0.85                       # master volume
    return out


def test_tanpura_drone_matches_its_formula():
    """The drone carries each harmonic's decay forward by multiplication and evaluates its own sine;
    the result must still be the waveform the formula describes, through a pluck and beyond."""
    sr = 16000                                     # low rate keeps the reference loop quick
    n_frames = int(1.6 * sr)                       # the fourth string is re-plucked after 1.25 s
    cfg = AppConfig(sample_rate=sr, drone_enabled=True, drone_volume=0.24, reverb_wet=0.0, chorus_wet=0.0, master_volume=0.85)
    synth = NativeMeendSynth(sr)
    synth.push_state([], cfg)
    audio = synth.render(n_frames).astype(np.float64)
    synth.close()

    expected = _tanpura_by_its_formula(cfg.drone_hz, 0.24, sr, n_frames)
    assert float(np.max(np.abs(expected))) > 0.03
    pluck = int(1.25 * sr)
    assert float(np.max(np.abs(expected[pluck : pluck + 800]))) > 0.01
    # The two agree to about 3e-8 (single-precision rounding of the sums); a decay 1% too fast is 1.5e-4 out
    assert float(np.max(np.abs(audio - expected))) < 5e-7
