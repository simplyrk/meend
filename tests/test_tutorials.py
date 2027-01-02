"""Tests for Meend's illustrated guided tutorial engine, Ragamalika lessons, and live demo player."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from meend.config import AppConfig, SCALES
from meend.pitch_engine import MeendPitchEngine, RawTouch, ScaleGrid
from meend.server import create_app
from meend.tutorials import TUTORIAL_LESSONS, TutorialSession, resolve_note_targets


def test_all_tutorial_lessons_valid_and_in_surface_bounds():
    assert len(TUTORIAL_LESSONS) >= 5
    ids = [ls.id for ls in TUTORIAL_LESSONS]
    assert "bhaja_govindam" in ids
    assert "raga_bihag" in ids

    for ls in TUTORIAL_LESSONS:
        assert ls.scale in SCALES
        assert len(ls.phrases) >= 2
        for phrase in ls.phrases:
            scale_key = phrase.scale_override or ls.scale
            assert scale_key in SCALES
            cfg = AppConfig(
                scale=scale_key,
                root_note=ls.root_note,
                center_octave=ls.center_octave,
                octave_span=ls.octave_span,
                scale_fold=ls.scale_fold,
            )
            grid = ScaleGrid(cfg)
            targets = resolve_note_targets(phrase, cfg, grid)
            assert len(targets) >= 5
            for nt in targets:
                assert 0.0 <= nt["x"] <= 1.0, f"{ls.id}/{phrase.id} note {nt['label']} out of X bounds: {nt['x']}"
                assert 0.0 <= nt["y"] <= 1.0
                assert 0.1 <= nt["z"] <= 1.0
                assert nt["hz"] > 50.0


def test_bhaja_govindam_guided_progression_loop_and_ragamalika_shift():
    cfg = AppConfig(edge_margin_x=0.0, edge_margin_y=0.0)
    pe = MeendPitchEngine(cfg)
    demo_events: list[tuple[bool, float, float, float]] = []

    def apply_patch(patch: dict) -> None:
        for k, v in patch.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        pe.grid.sync(cfg)

    sess = TutorialSession(
        on_demo_touch=lambda a, x, y, z: demo_events.append((a, x, y, z)),
        on_apply_lesson_config=apply_patch,
    )

    st = sess.start_lesson("bhaja_govindam", cfg, pe.grid)
    assert st["active"] is True
    assert st["lesson_id"] == "bhaja_govindam"
    assert cfg.scale == "raga_yamuna_kalyani"
    assert st["phrase_index"] == 0

    # Play every note of Phrase 1 ("Bhaja Govindam, Bhaja Govindam") in order!
    notes = st["phrase"]["notes"]
    t = 1.0
    for idx, nt in enumerate(notes):
        # Hold finger cleanly on target X for ~200 ms (hold_required_s = 140 ms)
        for _ in range(18):
            t += 0.015
            voices = pe.process_frame([RawTouch(1, 4, nt["x"], nt["y"], z_raw=nt["z"], direct_z=True)], now=t)
            sess.evaluate_live_voices(voices, cfg, pe.grid, now=t)
        assert sess.step_index >= idx + 1 or sess.phrase_completed

    assert sess.phrase_completed is True
    assert 0 in sess.completed_phrases

    # Wait past celebratory pause -> auto-advances smoothly to Phrase 2 ("Govindam Bhaja Moodhamate")
    sess.evaluate_live_voices([], cfg, pe.grid, now=t + 1.3)
    assert sess.phrase_index == 1
    assert sess.step_index == 0
    assert sess.phrase_completed is False

    # Jump to Phrase 6 ("Geyam Gita Nama Sahasram") -> Ragamalika shifts scale to Mohanam (pentatonic_major)!
    st6 = sess.select_phrase(5, cfg, pe.grid)
    assert st6["phrase_index"] == 5
    assert cfg.scale == "pentatonic_major"


def test_tutorial_demo_player_streams_touches_and_yields_to_player():
    cfg = AppConfig(edge_margin_x=0.0, edge_margin_y=0.0)
    pe = MeendPitchEngine(cfg)
    demo_frames: list[tuple[bool, float, float, float]] = []

    def apply_patch(patch: dict) -> None:
        for k, v in patch.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        pe.grid.sync(cfg)

    sess = TutorialSession(
        on_demo_touch=lambda a, x, y, z: demo_frames.append((a, x, y, z)),
        on_apply_lesson_config=apply_patch,
    )
    sess.start_lesson("bhaja_govindam", cfg, pe.grid)
    sess.start_demo(cfg, pe.grid)
    time.sleep(0.12)
    assert sess.demo_playing is True
    assert any(a is True for a, _, _, _ in demo_frames)

    # Touching with a real player finger immediately stops demo cleanly
    voices = pe.process_frame([RawTouch(1, 4, 0.5, 0.5, z_raw=0.7, direct_z=True)], now=5.0)
    sess.evaluate_live_voices(voices, cfg, pe.grid, now=5.0)
    assert sess.demo_playing is False
    assert demo_frames[-1][0] is False
    sess.stop_tutorial(cfg, pe.grid)


def test_tutorial_rest_endpoints_do_not_clobber_saved_calibration(isolated_config):
    app = create_app(start_hardware=False)
    with TestClient(app) as client:
        # Save a personal setting first
        client.post("/api/config", json={"preset": "celestial_pad", "scale": "chromatic"})
        assert isolated_config.exists()
        saved_before = isolated_config.read_text(encoding="utf-8")

        # List tutorials
        lst = client.get("/api/tutorials").json()
        assert len(lst["lessons"]) >= 5

        # Start Bhaja Govindam lesson
        boot = client.post("/api/tutorial/start", json={"lesson_id": "bhaja_govindam"}).json()
        assert boot["tutorial"]["active"] is True
        assert boot["config"]["scale"] == "raga_yamuna_kalyani"
        # Saved user calibration file must remain untouched by tutorial preview!
        assert isolated_config.read_text(encoding="utf-8") == saved_before

        # Phrase navigation (Phrase 6 = Ragamalika shift to Mohanam), loop, retry, full-song demo start/stop, exit
        p6 = client.post("/api/tutorial/phrase", json={"phrase_index": 5}).json()
        assert p6["config"]["scale"] == "pentatonic_major"
        assert client.post("/api/tutorial/loop", json={"enabled": True}).json()["loop_phrase"] is True
        assert client.post("/api/tutorial/retry").json()["step_index"] == 0

        d_full = client.post("/api/tutorial/demo/full").json()
        assert d_full["demo"]["playing"] is True
        assert d_full["demo"]["full_song"] is True
        assert d_full["demo"]["total_s"] > 25.0
        time.sleep(0.06)
        d_off = client.post("/api/tutorial/demo/stop").json()
        assert d_off["demo"]["playing"] is False

        stopped = client.post("/api/tutorial/stop").json()
        assert stopped["tutorial"]["active"] is False


def test_lesson_list_comes_with_the_first_load_and_not_with_every_telemetry_packet():
    """The HUD builds its lesson pickers once, from /api/state. The list is half of a telemetry packet's
    bytes if it rides along 60 times a second, so it must not."""
    app = create_app(start_hardware=False)
    with TestClient(app) as client:
        assert len(client.get("/api/state").json()["tutorial"]["lessons"]) == len(TUTORIAL_LESSONS)
        with client.websocket_connect("/ws") as ws:
            idle = ws.receive_json()
            assert idle["type"] == "telemetry"
            assert idle["tutorial"] == {"active": False, "lesson_id": None}

            started = client.post("/api/tutorial/start", json={"lesson_id": "bhaja_govindam"}).json()
            assert len(started["tutorial"]["lessons"]) == len(TUTORIAL_LESSONS)  # REST replies still carry it
            for _ in range(20):
                live = ws.receive_json()
                if live["tutorial"]["active"]:
                    break
            assert live["tutorial"]["active"] is True
            assert live["tutorial"]["phrase"]["notes"]  # what the HUD draws from each packet is all there
            assert "lessons" not in live["tutorial"]
            client.post("/api/tutorial/stop")
