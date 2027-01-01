"""Render an expressive Raga Bihag Alap using Meend's real pitch engine and C++ physical models.

Demonstrates authentic Raga Bihag phrases in 22-Shruti Just Intonation over a Tanpura drone:
  - Aroha:  Ni(low) - Sa - Ga - Ma - Pa - Ni - Sa'
  - Pakad:  Ni(low) Sa Ga Ma | Pa Ma'(tivra) Ga Ma Ga Re Sa
  - Vadi:   Shuddha Ga (5/4), Samvadi: Shuddha Ni (15/8)
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from meend.audio_engine import write_stereo_wav
from meend.config import AUDITIONS_DIR, AppConfig
from meend.dsp_bridge import NativeMeendSynth
from meend.pitch_engine import MeendPitchEngine, RawTouch

# Exact 22-Shruti Just Intonation swara offsets (semitones relative to Sa = 0)
SWARA = {
    "Pa_": 12.0 * math.log2(3 / 4),     # Mandra Pa
    "Ni_": 12.0 * math.log2(15 / 16),   # Mandra Ni (-1.117 st)
    "Sa":  0.0,                         # Madhya Sa
    "Re":  12.0 * math.log2(9 / 8),     # Shuddha Re
    "Ga":  12.0 * math.log2(5 / 4),     # Shuddha Ga (Vadi)
    "Ma":  12.0 * math.log2(4 / 3),     # Shuddha Ma
    "Ma#": 12.0 * math.log2(45 / 32),   # Tivra Ma (signature grace)
    "Pa":  12.0 * math.log2(3 / 2),     # Pa
    "Dha": 12.0 * math.log2(5 / 3),     # Shuddha Dha
    "Ni":  12.0 * math.log2(15 / 8),    # Shuddha Ni (Samvadi)
    "Sa'": 12.0,                        # Tar Sa
    "Ga'": 12.0 + 12.0 * math.log2(5 / 4),
}


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _render_gesture_phrase(
    synth: NativeMeendSynth,
    pe: MeendPitchEngine,
    cfg: AppConfig,
    waypoints: list[tuple[float, str, float, float, float]],
    sr: int = 48000,
    pause_after_s: float = 0.75,
    t_clock: float = 10.0,
) -> tuple[np.ndarray, float]:
    """Play a continuous single-finger meend phrase through MeendPitchEngine -> NativeMeendSynth.

    waypoints: list of (time_s, swara_name, z_pressure, y_timbre, andolan_cents)
    """
    sa_midi = cfg.center_midi  # Sa = C#4 (MIDI 61)
    span_st = cfg.octave_span * 12.0

    def swara_to_x(semi_rel_sa: float) -> float:
        midi = sa_midi + semi_rel_sa
        return max(0.0, min(1.0, (midi - cfg.base_midi) / span_st))

    total_s = waypoints[-1][0]
    dt = 0.01  # 100 Hz trackpad cadence
    samps_per_step = int(round(sr * dt))
    n_steps = int(round(total_s / dt))
    chunks: list[np.ndarray] = []

    wp_idx = 0
    for step in range(n_steps + 1):
        t = step * dt
        while wp_idx < len(waypoints) - 2 and t > waypoints[wp_idx + 1][0]:
            wp_idx += 1
        t0, s0, z0, y0, v0 = waypoints[wp_idx]
        t1, s1, z1, y1, v1 = waypoints[wp_idx + 1]
        u = _smoothstep((t - t0) / max(1e-4, t1 - t0))

        semi = SWARA[s0] + (SWARA[s1] - SWARA[s0]) * u
        z = z0 + (z1 - z0) * u
        y = y0 + (y1 - y0) * u
        vib_c = v0 + (v1 - v0) * u
        if vib_c > 0.5:
            # Gentle Indian classical andolan (~4.6 Hz expressive micro-oscillation)
            semi += (vib_c / 100.0) * math.sin(2.0 * math.pi * 4.6 * t)

        touches = (
            [RawTouch(1, 4, swara_to_x(semi), y, z_raw=z, direct_z=True)]
            if z > 0.02
            else []
        )
        voices = pe.process_frame(touches, now=t_clock + t)
        synth.push_state(voices, cfg)

        rem = samps_per_step
        while rem > 0:
            blk = min(64, rem)
            chunks.append(synth.render(blk))
            rem -= blk

    # Lift finger cleanly and let concert hall & Tanpura breathe
    t_end = t_clock + total_s + 0.02
    voices = pe.process_frame([], now=t_end)
    synth.push_state(voices, cfg)
    for _ in range(int(round(pause_after_s * sr / 64))):
        chunks.append(synth.render(64))

    return np.concatenate(chunks, axis=0), t_end + pause_after_s


def render_raga_bihag(out_path: Path = AUDITIONS_DIR / "raga-bihag.wav") -> Path:
    sr = 48000
    # C#4 (Kali 1) is the classic concert Sa for Hindustani Bansuri & vocal Bihag!
    cfg = AppConfig(
        preset="bansuri_flute",
        root_note="C#",
        center_octave=4,
        octave_span=3.0,          # F#2..F#5 -> comfortable room for Mandra Ni up to Tar Ga'
        scale="raga_bihag",
        rounding_mode="continuous",
        round_rate=0.45,          # Gentle shruti guidance preserving authentic meend glides
        drone_enabled=True,
        drone_volume=0.26,
        reverb_wet=0.46,
        reverb_size=0.84,
        chorus_wet=0.18,
        brightness=0.58,
        edge_margin_x=0.0,
        edge_margin_y=0.0,
    )
    synth = NativeMeendSynth(sr)
    pe = MeendPitchEngine(cfg)

    pieces: list[np.ndarray] = []
    clock = 10.0

    # Brief 1.0s Tanpura atmosphere opener (establishing Sa-Pa bed)
    synth.push_state([], cfg)
    pieces.append(np.concatenate([synth.render(64) for _ in range(int(1.0 * sr / 64))], axis=0))
    clock += 1.0

    # Phrase 1 (Bamboo Bansuri): Mandra Ni -> Sa -> lingering Vadi Ga -> Ma -> Ga -> Re -> Sa
    p1, clock = _render_gesture_phrase(
        synth, pe, cfg,
        waypoints=[
            (0.00, "Ni_", 0.25, 0.35, 0.0),
            (0.55, "Ni_", 0.50, 0.40, 0.0),
            (1.10, "Sa",  0.58, 0.42, 8.0),
            (1.75, "Sa",  0.55, 0.42, 6.0),
            (2.55, "Ga",  0.66, 0.50, 14.0),  # Iconic Bihag leap Sa -> Ga (skipping Re!)
            (3.60, "Ga",  0.62, 0.48, 16.0),  # Rest on luminous Vadi Ga
            (4.15, "Ma",  0.68, 0.54, 10.0),
            (4.75, "Ga",  0.60, 0.46, 12.0),
            (5.30, "Re",  0.48, 0.38, 0.0),   # Delicate touch of Shuddha Re in descent
            (5.95, "Sa",  0.52, 0.36, 6.0),
            (6.85, "Sa",  0.22, 0.30, 0.0),
        ],
        sr=sr, pause_after_s=0.65, t_clock=clock,
    )
    pieces.append(p1)

    # Phrase 2 (Bamboo Bansuri): Classic Bihag Pakad! Ni_ -> Sa -> Ga -> Ma -> Pa -> Ma# -> Ga -> Ma -> Ga -> Re -> Sa
    p2, clock = _render_gesture_phrase(
        synth, pe, cfg,
        waypoints=[
            (0.00, "Ni_", 0.30, 0.40, 0.0),
            (0.45, "Sa",  0.56, 0.44, 0.0),
            (1.05, "Ga",  0.64, 0.50, 10.0),
            (1.60, "Ma",  0.68, 0.54, 0.0),
            (2.25, "Pa",  0.72, 0.58, 12.0),  # Bloom onto Pa
            (3.15, "Pa",  0.68, 0.56, 14.0),
            (3.70, "Ma#", 0.64, 0.52, 8.0),   # Signature Tivra Ma!
            (4.15, "Pa",  0.70, 0.56, 0.0),   # Brief kiss back to Pa
            (4.75, "Ma#", 0.62, 0.50, 0.0),
            (5.45, "Ga",  0.66, 0.48, 15.0),  # Meend glide Ma# -> Ga -> Ma -> Ga
            (6.00, "Ma",  0.64, 0.50, 0.0),
            (6.60, "Ga",  0.58, 0.44, 14.0),
            (7.15, "Re",  0.46, 0.36, 0.0),
            (7.75, "Sa",  0.52, 0.34, 8.0),
            (8.60, "Sa",  0.18, 0.28, 0.0),
        ],
        sr=sr, pause_after_s=0.75, t_clock=clock,
    )
    pieces.append(p2)

    # Phrase 3 (Bowed Cello / Sarangi answer): Ascending Aroha Ga -> Ma -> Pa -> Samvadi Ni -> Tar Sa' -> Avaroha!
    cfg.preset = "bowed_cello"
    cfg.brightness = 0.52
    pe.reset()
    p3, clock = _render_gesture_phrase(
        synth, pe, cfg,
        waypoints=[
            (0.00, "Ga",  0.22, 0.25, 0.0),
            (0.65, "Ga",  0.62, 0.40, 12.0),
            (1.25, "Ma",  0.68, 0.48, 0.0),
            (1.85, "Pa",  0.74, 0.56, 10.0),
            (2.65, "Ni",  0.80, 0.68, 16.0),  # Soaring leap Pa -> Samvadi Ni (skipping Dha!)
            (3.45, "Sa'", 0.86, 0.74, 18.0),  # Peak Tar Sa'
            (4.35, "Sa'", 0.78, 0.66, 16.0),
            (4.95, "Ni",  0.72, 0.58, 12.0),
            (5.55, "Dha", 0.64, 0.48, 0.0),   # Graceful Shuddha Dha in avaroha
            (6.20, "Pa",  0.68, 0.50, 10.0),
            (6.85, "Ma#", 0.62, 0.46, 0.0),   # Tivra Ma grace in descent
            (7.55, "Ga",  0.64, 0.42, 16.0),
            (8.25, "Re",  0.50, 0.34, 0.0),
            (9.05, "Sa",  0.54, 0.28, 10.0),
            (10.2, "Sa",  0.14, 0.20, 0.0),
        ],
        sr=sr, pause_after_s=1.4, t_clock=clock,
    )
    pieces.append(p3)

    synth.close()
    full = np.concatenate(pieces, axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_stereo_wav(out_path, full, sr)
    return out_path


if __name__ == "__main__":
    p = render_raga_bihag()
    print(f"Rendered Raga Bihag Alap: {p}")
