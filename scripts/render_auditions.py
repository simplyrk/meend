"""Generate offline expressive audition WAV showcasing the Meend DSP engines."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from meend.audio_engine import write_stereo_wav
from meend.config import AUDITIONS_DIR, AppConfig
from meend.dsp_bridge import NativeMeendSynth
from meend.pitch_engine import MeendPitchEngine, RawTouch


def _render_segment(
    synth: NativeMeendSynth,
    pe: MeendPitchEngine,
    cfg: AppConfig,
    duration_s: float,
    touch_fn,
    sr: int = 48000,
    tail_s: float = 0.65,
) -> np.ndarray:
    """Drive the real PitchEngine -> C++ DSP pipeline at 100 Hz trackpad cadence."""
    pe.reset()
    synth.reset()
    chunks: list[np.ndarray] = []
    frame_dt = 0.01
    samples_per_frame = int(round(sr * frame_dt))
    total_frames = int(round(duration_s / frame_dt))
    t = 0.0

    for i in range(total_frames):
        u = i / max(1, total_frames - 1)
        touches = touch_fn(u, t)
        voices = pe.process_frame(touches, now=10.0 + t)
        synth.push_state(voices, cfg)
        rem = samples_per_frame
        while rem > 0:
            blk = min(64, rem)
            chunks.append(synth.render(blk))
            rem -= blk
        t += frame_dt

    voices = pe.process_frame([], now=10.0 + t + 0.02)
    synth.push_state(voices, cfg)
    tail_blocks = int(round(tail_s * sr / 64))
    for _ in range(tail_blocks):
        chunks.append(synth.render(64))

    return np.concatenate(chunks, axis=0)


def render_showcase(out_path: Path = AUDITIONS_DIR / "meend-showcase.wav") -> Path:
    sr = 48000
    synth = NativeMeendSynth(sr)
    segments: list[np.ndarray] = []

    def midi_to_x(midi: float, cfg: AppConfig) -> float:
        return (midi - cfg.base_midi) / (cfg.octave_span * 12.0)

    # 1. Bowed Cello: Flautando swell -> glissando C3..G3..E3 with vibrato & sul tasto->ponticello Y sweep
    cfg1 = AppConfig(
        preset="bowed_cello",
        center_octave=4,
        octave_span=2.0,
        rounding_mode="unrounded",
        reverb_wet=0.38,
        chorus_wet=0.18,
        edge_margin_x=0.0,
        edge_margin_y=0.0,
    )
    pe1 = MeendPitchEngine(cfg1)

    def cello_phrase(u: float, t: float) -> list[RawTouch]:
        if u < 0.35:
            midi = 48.0 + 0.14 * math.sin(2 * math.pi * 5.2 * t) * (u / 0.35)
            z = 0.15 + 0.65 * (u / 0.35)
            y = 0.15 + 0.45 * (u / 0.35)
        elif u < 0.68:
            g = (u - 0.35) / 0.33
            midi = 48.0 + 7.0 * (0.5 - 0.5 * math.cos(math.pi * g))
            z = 0.80 + 0.12 * math.sin(math.pi * g)
            y = 0.60 + 0.32 * g
        else:
            g = (u - 0.68) / 0.32
            midi = 55.0 - 3.0 * min(1.0, g * 2.2) + 0.18 * math.sin(2 * math.pi * 5.6 * t)
            z = 0.82 * (1.0 - 0.65 * g)
            y = 0.90 * (1.0 - 0.6 * g)
        return [RawTouch(1, 4, midi_to_x(midi, cfg1), y, z_raw=z, direct_z=True)]

    segments.append(_render_segment(synth, pe1, cfg1, 2.8, cello_phrase, sr, tail_s=0.55))

    # 2. Modal Brass: Just-Intonation horn dyad blooming into cuivré forte
    cfg2 = AppConfig(
        preset="modal_brass",
        center_octave=4,
        octave_span=2.0,
        scale="just_major",
        rounding_mode="round_initial",
        round_rate=1.0,
        reverb_wet=0.40,
        edge_margin_x=0.0,
        edge_margin_y=0.0,
    )
    pe2 = MeendPitchEngine(cfg2)

    def brass_phrase(u: float, _t: float) -> list[RawTouch]:
        z = 0.16 + 0.78 * math.sin(math.pi * u) ** 0.85
        y = 0.15 + 0.80 * u
        return [
            RawTouch(1, 4, midi_to_x(53.0, cfg2), y, z_raw=z, direct_z=True),
            RawTouch(2, 4, midi_to_x(60.0, cfg2), y, z_raw=z * 0.92, direct_z=True),
        ]

    segments.append(_render_segment(synth, pe2, cfg2, 2.3, brass_phrase, sr, tail_s=0.55))

    # 3. Bamboo Bansuri (Raga Yaman) with Root Drone & physical octave overblow
    cfg3 = AppConfig(
        preset="bansuri_flute",
        center_octave=5,
        octave_span=2.0,
        scale="raga_yaman",
        rounding_mode="continuous",
        round_rate=0.55,
        drone_enabled=True,
        drone_volume=0.22,
        reverb_wet=0.42,
        edge_margin_x=0.0,
        edge_margin_y=0.0,
    )
    pe3 = MeendPitchEngine(cfg3)

    def bansuri_phrase(u: float, t: float) -> list[RawTouch]:
        if u < 0.25:
            midi = 60.0 + 4.0 * (u / 0.25)
            z = 0.55
            y = 0.45
        elif u < 0.55:
            g = (u - 0.25) / 0.30
            midi = 64.0 + 2.0 * math.sin(0.5 * math.pi * g) + 0.12 * math.sin(2 * math.pi * 4.8 * t)
            z = 0.62
            y = 0.55
        else:
            g = (u - 0.55) / 0.45
            midi = 66.0 + 1.02 * min(1.0, g * 2.0)
            z = 0.62 + 0.42 * math.sin(math.pi * g)
            y = 0.68
        return [RawTouch(1, 4, midi_to_x(midi, cfg3), y, z_raw=min(1.0, z), direct_z=True)]

    segments.append(_render_segment(synth, pe3, cfg3, 2.7, bansuri_phrase, sr, tail_s=0.6))

    # 4. Formant Choir: Just-Intonation triad morphing OO -> OH -> AH -> EH -> EE along Y
    cfg4 = AppConfig(
        preset="vocal_choir",
        center_octave=4,
        octave_span=2.0,
        scale="just_major",
        rounding_mode="round_initial",
        round_rate=1.0,
        reverb_wet=0.48,
        chorus_wet=0.35,
        edge_margin_x=0.0,
        edge_margin_y=0.0,
    )
    pe4 = MeendPitchEngine(cfg4)

    def choir_phrase(u: float, _t: float) -> list[RawTouch]:
        z = 0.28 + 0.64 * math.sin(math.pi * u) ** 0.7
        y = u
        return [
            RawTouch(1, 4, midi_to_x(48.0, cfg4), y, z_raw=z, direct_z=True),
            RawTouch(2, 4, midi_to_x(55.0, cfg4), y, z_raw=z * 0.9, direct_z=True),
            RawTouch(3, 4, midi_to_x(64.0, cfg4), y, z_raw=z * 0.95, direct_z=True),
        ]

    segments.append(_render_segment(synth, pe4, cfg4, 2.6, choir_phrase, sr, tail_s=0.75))

    # 5. Fretless Sarod pluck + immediate sliding meend bend
    cfg5 = AppConfig(
        preset="sarod_harp",
        center_octave=4,
        octave_span=2.0,
        rounding_mode="unrounded",
        reverb_wet=0.36,
        edge_margin_x=0.0,
        edge_margin_y=0.0,
    )
    pe5 = MeendPitchEngine(cfg5)

    def sarod_phrase(u: float, _t: float) -> list[RawTouch]:
        if u < 0.50:
            g = u / 0.50
            midi = 50.0 + 7.0 * (g ** 1.4)
            return [RawTouch(1, 4, midi_to_x(midi, cfg5), 0.35 + 0.55 * g, z_raw=0.85, direct_z=True)]
        g = (u - 0.50) / 0.50
        midi = 55.0 + 5.0 * math.sin(0.5 * math.pi * g)
        return [RawTouch(2, 4, midi_to_x(midi, cfg5), 0.72, z_raw=0.90, direct_z=True)]

    segments.append(_render_segment(synth, pe5, cfg5, 2.2, sarod_phrase, sr, tail_s=0.85))

    # 6. Glass Harmonica & Singing Bowl shimmering 4-note chord
    cfg6 = AppConfig(
        preset="glass_harmonica",
        center_octave=5,
        octave_span=2.0,
        scale="just_major",
        rounding_mode="round_initial",
        round_rate=1.0,
        reverb_wet=0.52,
        chorus_wet=0.28,
        edge_margin_x=0.0,
        edge_margin_y=0.0,
    )
    pe6 = MeendPitchEngine(cfg6)

    def glass_phrase(u: float, _t: float) -> list[RawTouch]:
        notes = [60.0, 64.0, 67.0, 74.0]
        touches = []
        for idx, m in enumerate(notes):
            start_u = idx * 0.14
            if u >= start_u:
                loc = min(1.0, (u - start_u) / 0.35)
                touches.append(
                    RawTouch(
                        idx + 1,
                        4,
                        midi_to_x(m, cfg6),
                        0.15 + 0.78 * u,
                        z_raw=0.78 * loc,
                        direct_z=True,
                    )
                )
        return touches

    segments.append(_render_segment(synth, pe6, cfg6, 2.4, glass_phrase, sr, tail_s=1.2))

    synth.close()
    full = np.concatenate(segments, axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_stereo_wav(out_path, full, sr)
    return out_path


if __name__ == "__main__":
    p = render_showcase()
    print(f"Rendered expressive showcase: {p}")
