"""Test fixtures isolating persistent calibration state to a temporary directory."""

from __future__ import annotations

import pytest

from meend import config as cfg_mod


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    cfg_file = tmp_path / "calibration.json"
    monkeypatch.setattr(cfg_mod, "CONFIG_PATH", cfg_file)
    return cfg_file
