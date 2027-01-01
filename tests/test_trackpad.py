"""Tests for macOS MTTouch struct layout, pressure fusion, validation, and Z calibration."""

from __future__ import annotations

import ctypes
import math

from meend.config import AppConfig
from meend.pitch_engine import RawTouch
from meend.server import PressureCalibrator
from meend.trackpad import MTTouch, fuse_touch_pressure, parse_mt_touch


def test_mt_touch_struct_is_96_bytes_and_parses_cleanly():
    assert ctypes.sizeof(MTTouch) == 96

    raw = MTTouch()
    raw.frame = 42
    raw.timestamp = 123.456
    raw.identifier = 7
    raw.state = 4
    raw.finger_id = 3
    raw.normalized.position.x = 0.62
    raw.normalized.position.y = 0.34
    raw.normalized.velocity.x = 0.15
    raw.normalized.velocity.y = -0.05
    raw.z_total = 1.45
    raw.major_axis = 12.0
    raw.minor_axis = 9.0
    raw.z_density = 0.85

    parsed = parse_mt_touch(raw, now=1.0)
    assert parsed is not None
    assert parsed.finger_id == 7
    assert parsed.state == 4
    assert abs(parsed.x - 0.62) < 1e-5
    assert abs(parsed.y - 0.34) < 1e-5
    assert parsed.direct_z is False
    assert parsed.z_raw > 1.0

    bad = MTTouch()
    bad.state = 99
    assert parse_mt_touch(bad, now=1.0) is None

    nan_touch = MTTouch()
    nan_touch.state = 4
    nan_touch.normalized.position.x = math.nan
    assert parse_mt_touch(nan_touch, now=1.0) is None


def test_pressure_fusion_is_monotonic():
    soft = fuse_touch_pressure(z_total=0.4, major_mm=7.0, minor_mm=6.0, z_density=0.2)
    med = fuse_touch_pressure(z_total=1.2, major_mm=11.0, minor_mm=9.0, z_density=0.6)
    firm = fuse_touch_pressure(z_total=2.6, major_mm=16.0, minor_mm=13.0, z_density=1.4)
    assert 0.0 < soft < med < firm


def test_two_stage_pressure_calibrator_updates_and_persists_range(isolated_config):
    cfg = AppConfig()
    cal = PressureCalibrator(cfg)
    st = cal.start()
    assert st["active"] is True and st["stage"] == "soft"

    t = 1.0
    for i in range(40):
        t += 0.01
        cal.feed([RawTouch(1, 4, 0.5, 0.5, z_raw=0.52 + (i % 5) * 0.02, direct_z=False)], now=t)
    assert cal.stage == "firm"

    done = False
    for i in range(40):
        t += 0.01
        if cal.feed([RawTouch(1, 4, 0.5, 0.5, z_raw=2.70 + (i % 5) * 0.08, direct_z=False)], now=t):
            done = True
            break
    assert done is True
    assert cal.active is False
    assert 0.45 <= cfg.z_floor <= 0.65
    assert 2.65 <= cfg.z_ceil <= 3.15
    assert isolated_config.exists()
