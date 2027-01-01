"""Tests for Meend continuous pitch rounding, One-Euro filtering, center-octave zoom, and voice modes."""

from __future__ import annotations

import math

from meend.config import AppConfig, SCALES
from meend.pitch_engine import MeendPitchEngine, OneEuroFilter, RawTouch, ScaleGrid


def test_one_euro_filter_suppresses_stationary_jitter_and_tracks_ramps():
    flt = OneEuroFilter(min_cutoff=2.2, beta=20.0)
    t = 0.0
    dt = 0.01  # 100 Hz trackpad rate
    raw_vals = [0.5 + (0.01 if i % 2 == 0 else -0.01) for i in range(60)]
    out_vals = []
    for v in raw_vals:
        t += dt
        out_vals.append(flt.filter(v, t))
    steady = out_vals[15:]
    jitter_amp = max(abs(v - 0.5) for v in steady)
    assert jitter_amp < 0.0035, f"Expected heavy jitter suppression, got {jitter_amp}"

    ramp_errs = []
    for i in range(1, 35):
        t += dt
        target = 0.5 + i * 0.012
        y = flt.filter(target, t)
        if i > 8:
            ramp_errs.append(abs(target - y))
    assert sum(ramp_errs) / len(ramp_errs) < 0.015


def test_center_octave_and_octave_zoom_span():
    # Center C5 with 4.0 octave span -> exact ±2 octaves: C3 (48) .. C7 (96), center C5 (72)
    cfg = AppConfig(root_note="C", center_octave=5, octave_span=4.0, edge_margin_x=0.0, edge_margin_y=0.0)
    assert cfg.center_midi == 72.0
    assert cfg.base_midi == 48.0
    assert cfg.top_midi == 96.0

    # Higher center C6 with 4.0 octave span -> exact ±2 octaves: C4 (60) .. C8 (108)!
    cfg_hi = AppConfig(root_note="C", center_octave=6, octave_span=4.0)
    assert cfg_hi.center_midi == 84.0
    assert cfg_hi.base_midi == 60.0
    assert cfg_hi.top_midi == 108.0

    # Full 8-octave zoom-out centered at C4 -> C0 (12) .. C8 (108) squeezed onto trackpad!
    cfg_8 = AppConfig(root_note="C", center_octave=4, octave_span=8.0, rounding_mode="unrounded", edge_margin_x=0.0, edge_margin_y=0.0)
    assert cfg_8.base_midi == 12.0
    assert cfg_8.top_midi == 108.0
    pe = MeendPitchEngine(cfg_8)
    # Moving finger by just 12.5% of trackpad crosses a full octave!
    o1 = pe.process_frame([RawTouch(1, 3, 0.500, 0.5, z_raw=0.7, direct_z=True)], now=1.0)
    o2 = pe.process_frame([RawTouch(2, 3, 0.625, 0.5, z_raw=0.7, direct_z=True)], now=1.01)
    by_id = {v.finger_id: v for v in o2}
    assert abs(o1[0].midi - 60.0) < 0.01
    assert abs(by_id[2].midi - 72.0) < 0.01


def test_scales_just_intonation_ragas_and_microtonal_grids():
    cfg = AppConfig(scale="just_major", root_note="C", center_octave=4, octave_span=2.0)
    grid = ScaleGrid(cfg)
    nearest_m3, _, _ = grid.nearest_note(64.0)
    assert abs(nearest_m3 - (60.0 + 12.0 * math.log2(5 / 4))) < 1e-4
    nearest_p5, _, _ = grid.nearest_note(67.0)
    assert abs(nearest_p5 - (60.0 + 12.0 * math.log2(3 / 2))) < 1e-4

    cfg_darbari = AppConfig(scale="raga_darbari", root_note="C", center_octave=4, octave_span=2.0)
    grid_d = ScaleGrid(cfg_darbari)
    ga, _, _ = grid_d.nearest_note(63.0)
    assert abs(ga - (60.0 + 12.0 * math.log2(32 / 27))) < 1e-4

    # Raga Bihag includes BOTH Shuddha Ma (4/3) and Tivra Ma (45/32) plus pure Vadi Ga (5/4)
    cfg_bihag = AppConfig(scale="raga_bihag", root_note="C", center_octave=4, octave_span=2.0)
    grid_b = ScaleGrid(cfg_bihag)
    ma_shuddha, _, _ = grid_b.nearest_note(65.0)
    ma_tivra, _, _ = grid_b.nearest_note(66.0)
    assert abs(ma_shuddha - (60.0 + 12.0 * math.log2(4 / 3))) < 1e-4
    assert abs(ma_tivra - (60.0 + 12.0 * math.log2(45 / 32))) < 1e-4

    assert abs(SCALES["bohlen_pierce"]["period"] - 12.0 * math.log2(3.0)) < 1e-6


def test_scale_fold_maps_scale_degrees_evenly_and_glides_between_them():
    # Center C4, span 2.0 -> C3 (48) .. C5 (72); 2 octaves of major pentatonic = 11 notes
    cfg = AppConfig(
        scale="pentatonic_major",
        root_note="C",
        center_octave=4,
        octave_span=2.0,
        scale_fold=True,
        rounding_mode="unrounded",
        edge_margin_x=0.0,
        edge_margin_y=0.0,
    )
    grid = ScaleGrid(cfg)
    assert len(grid.surface_notes) == 11
    assert abs(grid.x_to_midi(0.0, cfg) - 48.0) < 1e-5
    assert abs(grid.x_to_midi(0.5, cfg) - 60.0) < 1e-5
    assert abs(grid.x_to_midi(1.0, cfg) - 72.0) < 1e-5
    # Halfway between C4 (idx 5 -> x=0.5) and D4 (idx 6 -> x=0.6) -> C#4 (61.0)
    assert abs(grid.x_to_midi(0.55, cfg) - 61.0) < 1e-4


def test_round_initial_snaps_touchdown_and_preserves_relative_glide():
    cfg = AppConfig(
        scale="chromatic",
        root_note="C",
        center_octave=4,
        octave_span=2.0,  # C3(48) .. C5(72)
        rounding_mode="round_initial",
        round_rate=1.0,
        edge_margin_x=0.0,
        edge_margin_y=0.0,
    )
    pe = MeendPitchEngine(cfg)
    # Land 30 cents sharp of E4 (MIDI 64.3 -> 16.3 / 24)
    t = 1.0
    x0 = 16.30 / 24.0
    out0 = pe.process_frame([RawTouch(1, 3, x0, 0.5, z_raw=0.7, direct_z=True)], now=t)
    assert len(out0) == 1
    assert abs(out0[0].midi - 64.0) < 0.01, f"Expected snap to 64.0, got {out0[0].midi}"

    for i in range(1, 20):
        t += 0.01
        x = (16.30 + 0.20 * (i / 19.0)) / 24.0
        out = pe.process_frame([RawTouch(1, 4, x, 0.5, z_raw=0.7, direct_z=True)], now=t)
    assert 64.12 < out[0].midi < 64.26


def test_continuous_rounding_pulls_in_tune_yet_preserves_vibrato_and_glides():
    cfg = AppConfig(
        scale="chromatic",
        root_note="C",
        center_octave=4,
        octave_span=2.0,  # C3(48) .. C5(72)
        rounding_mode="continuous",
        round_rate=0.75,
        edge_margin_x=0.0,
        edge_margin_y=0.0,
    )
    pe = MeendPitchEngine(cfg)
    t = 1.0
    pe.process_frame([RawTouch(1, 3, 0.5, 0.5, z_raw=0.7, direct_z=True)], now=t)

    # Apply 6 Hz sinusoidal vibrato of +-0.35 semitones around E4 (offset 16 from C3)
    vib_pitches = []
    for i in range(1, 90):
        t += 0.01
        semi = 16.0 + 0.35 * math.sin(2.0 * math.pi * 6.0 * (i * 0.01))
        out = pe.process_frame([RawTouch(1, 4, semi / 24.0, 0.5, z_raw=0.7, direct_z=True)], now=t)
        if i > 25:
            vib_pitches.append(out[0].midi)

    vib_span = max(vib_pitches) - min(vib_pitches)
    assert vib_span > 0.35, f"Continuous rounding flattened vibrato too much: span={vib_span:.3f} st"

    # Hold steady 28 cents sharp of G4 (offset 19.28 from C3) -> pulls cleanly toward 67.0
    for _ in range(60):
        t += 0.01
        out = pe.process_frame([RawTouch(1, 4, 19.28 / 24.0, 0.5, z_raw=0.7, direct_z=True)], now=t)
    assert abs(out[0].midi - 67.0) < 0.08, f"Expected resting finger pulled to 67.0, got {out[0].midi}"


def test_round_via_y_snaps_at_bottom_and_frees_at_top():
    cfg = AppConfig(
        scale="chromatic",
        root_note="C",
        center_octave=4,
        octave_span=2.0,
        rounding_mode="round_y",
        round_rate=1.0,
        edge_margin_x=0.0,
        edge_margin_y=0.0,
    )
    pe = MeendPitchEngine(cfg)
    out_bot = pe.process_frame([RawTouch(1, 3, 16.35 / 24.0, 0.02, z_raw=0.7, direct_z=True)], now=1.0)
    assert abs(out_bot[0].midi - 64.0) < 0.05

    pe.reset()
    out_top = pe.process_frame([RawTouch(2, 3, 16.35 / 24.0, 0.95, z_raw=0.7, direct_z=True)], now=2.0)
    assert abs(out_top[0].midi - 64.35) < 0.02


def test_release_pitch_lock_prevents_liftoff_chirp():
    cfg = AppConfig(
        scale="chromatic",
        root_note="C",
        center_octave=4,
        octave_span=2.0,
        rounding_mode="unrounded",
        release_pitch_lock=True,
        release_rounding=0.0,
        edge_margin_x=0.0,
        edge_margin_y=0.0,
    )
    pe = MeendPitchEngine(cfg)
    t = 1.0
    out1 = pe.process_frame([RawTouch(1, 4, 0.5, 0.5, z_raw=0.75, direct_z=True)], now=t)
    pitch_held = out1[0].midi

    t += 0.01
    out2 = pe.process_frame([RawTouch(1, 4, 0.62, 0.5, z_raw=0.03, direct_z=True)], now=t)
    assert abs(out2[0].midi - pitch_held) < 0.01, "Lift-off jump leaked into pitch!"


def test_sustain_sostenuto_mono_legato_split_and_palm_rejection():
    cfg = AppConfig(sustain_mode="sostenuto", edge_margin_x=0.0, edge_margin_y=0.0)
    pe = MeendPitchEngine(cfg)
    pe.process_frame([RawTouch(1, 4, 0.25, 0.5, z_raw=0.7, direct_z=True)], now=1.0)
    pe.set_sustain(True)
    pe.process_frame(
        [
            RawTouch(1, 4, 0.25, 0.5, z_raw=0.7, direct_z=True),
            RawTouch(2, 4, 0.75, 0.5, z_raw=0.7, direct_z=True),
        ],
        now=1.02,
    )
    out = pe.process_frame([], now=1.05)
    assert [v.finger_id for v in out] == [1]
    assert out[0].sustained is True
    assert pe.set_sustain(False) == []

    cfg_mono = AppConfig(mono_mode=True, mono_glide_ms=25.0, edge_margin_x=0.0, edge_margin_y=0.0)
    pe_mono = MeendPitchEngine(cfg_mono)
    o1 = pe_mono.process_frame([RawTouch(1, 3, 0.2, 0.5, z_raw=0.7, direct_z=True)], now=1.0)
    seq1 = o1[0].trigger_seq
    o2 = pe_mono.process_frame(
        [
            RawTouch(1, 4, 0.2, 0.5, z_raw=0.7, direct_z=True),
            RawTouch(2, 3, 0.7, 0.5, z_raw=0.8, direct_z=True),
        ],
        now=1.02,
    )
    assert len(o2) == 1
    assert o2[0].trigger_seq == seq1
    assert o2[0].midi > o1[0].midi

    cfg_split = AppConfig(
        split_enabled=True,
        split_point=0.35,
        split_octave_offset=-1,
        center_octave=4,
        octave_span=2.0,
        edge_margin_x=0.0,
        edge_margin_y=0.0,
    )
    pe_sp = MeendPitchEngine(cfg_split)
    out_sp = pe_sp.process_frame(
        [
            RawTouch(1, 4, 0.10, 0.5, z_raw=0.7, direct_z=True),
            RawTouch(2, 4, 0.80, 0.5, z_raw=0.7, direct_z=True),
        ],
        now=1.0,
    )
    by_id = {v.finger_id: v for v in out_sp}
    assert by_id[1].zone == "bass"
    assert by_id[1].preset_override == cfg_split.split_bass_preset_id
    assert by_id[1].midi < cfg_split.base_midi
    assert by_id[2].zone == "main"
    assert by_id[2].preset_override == -1

    cfg_palm = AppConfig(palm_rejection=True, palm_max_mm=28.0)
    pe_palm = MeendPitchEngine(cfg_palm)
    out_palm = pe_palm.process_frame(
        [
            RawTouch(10, 4, 0.3, 0.2, z_raw=2.0, major_mm=38.0, minor_mm=26.0, direct_z=False),
            RawTouch(11, 4, 0.6, 0.5, z_raw=1.4, major_mm=11.0, minor_mm=9.0, direct_z=False),
        ],
        now=1.0,
    )
    assert [v.finger_id for v in out_palm] == [11]


def test_haptic_frets_fire_with_hysteresis_and_mode_filtering():
    ticks: list[bool] = []
    cfg = AppConfig(
        scale="major",
        root_note="C",
        center_octave=4,
        octave_span=2.0,  # C3 .. C5 -> crosses C4 and C5 (2 new roots)
        haptic_frets="root",
        edge_margin_x=0.0,
        edge_margin_y=0.0,
    )
    pe = MeendPitchEngine(cfg, on_haptic_tick=ticks.append)
    t = 1.0
    for i in range(161):
        t += 0.01
        pe.process_frame([RawTouch(1, 4, i / 160.0, 0.5, z_raw=0.7, direct_z=True)], now=t)
    assert len(ticks) == 2 and all(ticks)

    ticks.clear()
    cfg.haptic_frets = "scale"
    pe.reset()
    for i in range(161):
        t += 0.01
        pe.process_frame([RawTouch(1, 4, i / 160.0, 0.5, z_raw=0.7, direct_z=True)], now=t)
    assert len(ticks) >= 12
