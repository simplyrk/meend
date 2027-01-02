"""Tests for the Meend offline composer, notation parser, 96kHz/24-bit/32-bit WAV output, and CLI."""

from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
import wave
from pathlib import Path

from meend import composer
from meend.composer import (
    ScoreSection,
    ScoreSpec,
    parse_note_string,
    parse_pitch_to_midi,
    render_score,
    score_from_json_dict,
)


def test_pitch_parser_sargam_carnatic_western_hz_and_raga_shrutis():
    sa = 61.0  # C#4

    # 22-shruti Hindustani Sargam
    assert abs(parse_pitch_to_midi("Sa", sa) - 61.0) < 1e-5
    assert abs(parse_pitch_to_midi("Ga", sa) - (sa + 12 * math.log2(5 / 4))) < 1e-4
    assert abs(parse_pitch_to_midi("Ma#", sa) - (sa + 12 * math.log2(45 / 32))) < 1e-4
    assert abs(parse_pitch_to_midi("Ma'", sa) - (sa + 12 * math.log2(45 / 32))) < 1e-4
    assert abs(parse_pitch_to_midi("Ni_", sa) - (sa + 12 * math.log2(15 / 16))) < 1e-4
    assert abs(parse_pitch_to_midi(".Ni", sa) - (sa + 12 * math.log2(15 / 16))) < 1e-4
    assert abs(parse_pitch_to_midi("Sa'", sa) - (sa + 12.0)) < 1e-5
    assert abs(parse_pitch_to_midi("Ga^", sa) - (sa + 12.0 + 12 * math.log2(5 / 4))) < 1e-4

    # Raga Darbari context uses authentic ati-komal Ga (32/27) instead of generic 6/5
    assert abs(parse_pitch_to_midi("ga", sa, scale_key="raga_darbari") - (sa + 12 * math.log2(32 / 27))) < 1e-4

    # Carnatic swarasthanas (M2 works everywhere; G3 resolves as Antara Ga in raga scales, Western G3 in chromatic!)
    assert abs(parse_pitch_to_midi("M2", sa) - (sa + 12 * math.log2(45 / 32))) < 1e-4
    assert abs(parse_pitch_to_midi("G3", sa, scale_key="raga_yamuna_kalyani") - (sa + 12 * math.log2(5 / 4))) < 1e-4
    assert abs(parse_pitch_to_midi("G3", sa, scale_key="chromatic") - 55.0) < 1e-5

    # Western + microtonal cent offset + Hz + MIDI
    assert abs(parse_pitch_to_midi("A4", sa) - 69.0) < 1e-5
    assert abs(parse_pitch_to_midi("E4-14c", sa) - 63.86) < 1e-4
    assert abs(parse_pitch_to_midi("440Hz", sa) - 69.0) < 1e-4
    assert abs(parse_pitch_to_midi("m60.5", sa) - 60.5) < 1e-5


def test_inline_note_string_parser_handles_chords_swells_glides_and_rests():
    evs = parse_note_string(
        "# Bihag test\nNi_:0.8 Sa -> Ga:1.5@z=0.3..0.85,y=0.2..0.7,v=14 ~:0.5 | [Sa Ga Pa]:2.0@z=0.7"
    )
    assert len(evs) == 5
    assert evs[0].pitches == ["Ni_"] and evs[0].beats == 0.8 and evs[0].glide is False
    assert evs[1].pitches == ["Sa"] and evs[1].glide is True
    assert evs[2].pitches == ["Ga"] and evs[2].z_start == 0.3 and evs[2].z_end == 0.85
    assert evs[2].y_start == 0.2 and evs[2].y_end == 0.7 and evs[2].andolan_cents == 14.0
    assert evs[2].glide_s == -1.0  # Slow explicit -> meend
    assert evs[3].pitches == [] and evs[3].beats == 0.5  # Rest
    assert evs[4].pitches == ["Sa", "Ga", "Pa"] and evs[4].beats == 2.0 and evs[4].glide is False


def test_render_hires_96khz_24bit_and_32bit_float_and_tanpura_toggle(tmp_path):
    # 1. 96 kHz / 24-bit PCM Hi-Res render WITH Tanpura
    p_96 = tmp_path / "bihag_96k_24b.wav"
    spec_on = ScoreSpec(
        sections=[ScoreSection(events=parse_note_string("Sa:0.4 Ga:0.4 Pa:0.4"))],
        sample_rate=96000,
        bit_depth=24,
        scale="raga_bihag",
        root="C#",
        instrument="bansuri_flute",
        tanpura=True,
        intro_s=0.3,
        outro_s=0.4,
    )
    res_on = render_score(spec_on, p_96)
    assert res_on["sample_rate"] == 96000
    assert res_on["bit_depth"] == 24
    assert res_on["peak_dbfs"] > -2.5 and res_on["peak_dbfs"] <= 0.0
    with wave.open(str(p_96), "rb") as wf:
        assert wf.getframerate() == 96000
        assert wf.getsampwidth() == 3  # 24-bit PCM!
        assert wf.getnchannels() == 2
        assert wf.getnframes() > 96000

    # 2. 48 kHz / 32-bit IEEE Float WAV WITHOUT Tanpura -> verify RIFF IEEE Float tag (3) & silent intro
    p_32 = tmp_path / "chord_32f.wav"
    spec_off = ScoreSpec(
        sections=[ScoreSection(events=parse_note_string("[Sa Ga Pa]:0.6@z=0.7"))],
        sample_rate=48000,
        bit_depth=32,
        scale="just_major",
        root="C",
        instrument="vocal_choir",
        tanpura=False,
        intro_s=0.3,
        outro_s=0.3,
    )
    res_off = render_score(spec_off, p_32)
    assert res_off["bit_depth"] == 32
    raw = p_32.read_bytes()
    assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"
    fmt_tag, n_ch, sr, _, _, bits = struct.unpack_from("<HHIIHH", raw, 20)
    assert fmt_tag == 3 and n_ch == 2 and sr == 48000 and bits == 32

    # 3. Verify Tanpura OFF produces silence during intro whereas Tanpura ON produces drone energy
    p_dry = tmp_path / "rest_no_tanpura.wav"
    p_wet = tmp_path / "rest_with_tanpura.wav"
    r_dry = render_score(
        ScoreSpec(sections=[ScoreSection(events=[])], tanpura=False, intro_s=0.4, outro_s=0.3, normalize_dbfs=None),
        p_dry,
    )
    r_wet = render_score(
        ScoreSpec(sections=[ScoreSection(events=[])], tanpura=True, intro_s=0.4, outro_s=0.3, normalize_dbfs=None),
        p_wet,
    )
    assert r_wet["rms_dbfs"] > r_dry["rms_dbfs"] + 30.0


def test_cli_list_and_render_notes_stdin_json_and_lesson(tmp_path):
    # 1. `meend list --json`
    r_list = subprocess.run(
        [sys.executable, "-m", "meend.main", "list", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    catalog = json.loads(r_list.stdout)
    assert len(catalog["instruments"]) == 8
    assert "raga_bihag" in catalog["scales"]
    assert "raga_yamuna_kalyani" in catalog["scales"]

    # 2. `meend render --notes ... --hires --no-tanpura --json`
    out1 = tmp_path / "cli_notes.wav"
    r_notes = subprocess.run(
        [
            sys.executable, "-m", "meend.main", "render",
            "--notes", "Sa:0.35 Ga:0.45@v=12 Pa:0.45 Ma#:0.3 -> Ga:0.4 Sa:0.5",
            "--instrument", "bowed_cello",
            "--scale", "raga_bihag",
            "--root", "D",
            "--no-tanpura",
            "--hires",
            "-o", str(out1),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    rep1 = json.loads(r_notes.stdout)
    assert rep1["ok"] is True and rep1["sample_rate"] == 96000 and rep1["bit_depth"] == 24
    assert rep1["tanpura"] is False and out1.exists()

    # 3. `meend render --stdin` with multi-section JSON Ragamalika score
    out2 = tmp_path / "cli_json.wav"
    json_score = {
        "title": "Mini Ragamalika",
        "bpm": 90,
        "root": "C#",
        "tanpura": True,
        "intro_s": 0.2,
        "outro_s": 0.3,
        "sections": [
            {"instrument": "bansuri_flute", "scale": "raga_yaman", "notes": "Ni_:0.5 Re:0.5 Ga:0.8 Ma#:0.5 Pa:0.8"},
            {"instrument": "sarod_harp", "scale": "raga_bihag", "notes": [{"pitch": "Pa", "beats": 0.5, "glide": False}, {"pitch": "Ga", "beats": 0.8}, {"pitch": "Sa", "beats": 1.0}]},
        ],
    }
    r_stdin = subprocess.run(
        [sys.executable, "-m", "meend.main", "render", "--stdin", "-o", str(out2), "--json"],
        input=json.dumps(json_score),
        capture_output=True,
        text=True,
        check=True,
    )
    rep2 = json.loads(r_stdin.stdout)
    assert rep2["ok"] is True and rep2["notes_rendered"] == 8 and rep2["tanpura"] is True
    assert out2.exists()


def test_full_ui_parity_multitrack_bend_sustain_custom_scale_and_cli_subcommands(tmp_path):
    from meend.composer import parse_custom_scale
    from meend.server import create_app

    # 1. Custom microtonal scale parser supports ratios, cents, and semitones
    custom = parse_custom_scale("1/1, 6/5, 498c, 7.0, 15/8")
    assert len(custom) == 5
    assert abs(custom[0] - 0.0) < 1e-6
    assert abs(custom[1] - 12 * math.log2(6 / 5)) < 1e-4
    assert abs(custom[2] - 4.98) < 1e-4
    assert abs(custom[3] - 7.0) < 1e-6
    assert abs(custom[4] - 12 * math.log2(15 / 8)) < 1e-4

    # 2. Inline notation supports pitch-bend curves, glide curves, and sustain pedal tokens
    evs = parse_note_string(
        "SUS_ON Sa:0.6@curve=meend,bend=-45..0..20..0 ga:0.8@sus=off,bend=30..0 ~:0.3 SUS_OFF Ga:0.6"
    )
    assert evs[0].sustain is True and evs[0].glide_curve == "meend" and evs[0].bend_cents == [-45.0, 0.0, 20.0, 0.0]
    assert evs[1].sustain is False and evs[1].bend_cents == [30.0, 0.0]
    assert evs[3].sustain is False

    # 3. Multi-track Nattai / Kurinji render with full UI parity flags (A4=432, mono, split, custom scale)
    out_mt = tmp_path / "multitrack_nattai.wav"
    mt_score = {
        "title": "Nattai Kurinji Multi-Track",
        "root": "A",
        "octave": 3,
        "a4_hz": 432.0,
        "scale": "raga_nattai_kurinji",
        "tanpura": True,
        "intro_s": 0.2,
        "outro_s": 0.3,
        "tracks": [
            {
                "name": "Drone Bed",
                "instrument": "celestial_pad",
                "gain": 0.35,
                "pan": -0.25,
                "notes": "[Sa_ Pa_]:1.6@z=0.3,sus=on",
            },
            {
                "name": "Nattai Lead",
                "instrument": "bansuri_flute",
                "gain": 1.0,
                "pan": 0.15,
                "notes": "Sa:0.4 ga:0.4@curve=meend,bend=-30..0..15..0 Pa:0.4 Ni:0.4 -> Sa':0.5",
            },
        ],
    }
    r_mt = subprocess.run(
        [
            sys.executable, "-m", "meend.main", "render",
            "--stdin",
            "--attack-ms", "12",
            "--release-ms", "500",
            "--stereo-width", "0.8",
            "--a4", "432",
            "-o", str(out_mt),
            "--json",
        ],
        input=json.dumps(mt_score),
        capture_output=True,
        text=True,
        check=True,
    )
    rep_mt = json.loads(r_mt.stdout)
    assert rep_mt["ok"] is True and rep_mt["tracks"] == 2 and rep_mt["a4_hz"] == 432.0
    assert rep_mt["tanpura"] is True and out_mt.exists()

    # 4. `--no-tanpura` overrides multi-track JSON tanpura cleanly
    out_notanp = tmp_path / "no_tanp.wav"
    r_nt = subprocess.run(
        [sys.executable, "-m", "meend.main", "render", "--stdin", "--no-tanpura", "-o", str(out_notanp), "--json"],
        input=json.dumps(mt_score),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(r_nt.stdout)["tanpura"] is False

    # 5. `meend devices --json` and `meend config show --json`
    r_dev = subprocess.run(
        [sys.executable, "-m", "meend.main", "devices", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert isinstance(json.loads(r_dev.stdout), list)

    r_cfg = subprocess.run(
        [sys.executable, "-m", "meend.main", "config", "show", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    cfg_payload = json.loads(r_cfg.stdout)
    assert "config" in cfg_payload and "root_note" in cfg_payload["config"]

    # 6. `create_app` respects CLI startup config_overrides (full parity for `meend serve`)
    app = create_app(
        start_hardware=False,
        config_overrides={
            "preset": "sarod_harp",
            "scale": "raga_nattai_kurinji",
            "root_note": "A",
            "center_octave": 3,
            "drone_enabled": True,
            "a4_hz": 432.0,
            "split_enabled": True,
        },
    )
    rt = app.state.runtime
    assert rt.config.preset == "sarod_harp"
    assert rt.config.scale == "raga_nattai_kurinji"
    assert rt.config.root_note == "A"
    assert rt.config.center_octave == 3
    assert rt.config.drone_enabled is True
    assert rt.config.a4_hz == 432.0
    assert rt.config.split_enabled is True
    rt.synth.close()


def test_tanpura_bed_steady_part_ends_at_the_first_block_inside_the_fade():
    """The bed renders its steady part in one call. That part must end exactly where the block-by-block
    walk would first see fewer than `fade` frames remaining."""
    block = composer.TANPURA_BED_BLOCK

    def walk(n_frames: int, fade: int) -> int:
        pos = 0
        while pos < n_frames and n_frames - pos >= fade:
            pos += min(block, n_frames - pos)
        return pos

    for fade in (1, block - 1, block, block + 1, 24255, 26400, 52800):
        for n_frames in (0, 1, fade - 1, fade, fade + 1, fade + block - 1, fade + block, fade + block + 1,
                         fade + 10 * block, fade + 10 * block + 7, 3 * fade + 5):
            if n_frames >= 0:
                assert composer._tanpura_bed_steady_frames(n_frames, fade) == walk(n_frames, fade), (n_frames, fade)


def test_tracks_rendered_side_by_side_give_the_same_file_as_one_after_another(tmp_path, monkeypatch):
    score = {
        "title": "Three tracks", "root": "D", "octave": 3, "scale": "raga_yaman", "bpm": 120,
        "tanpura": True, "intro_s": 0.1, "outro_s": 0.3,
        "tracks": [
            {"instrument": "celestial_pad", "gain": 0.4, "pan": -0.5, "notes": "[Sa_ Pa_]:1.5@z=0.3"},
            {"instrument": "bansuri_flute", "gain": 1.0, "pan": 0.2, "delay_s": 0.2, "notes": "Sa:0.5 Ga:0.5 -> Pa:1"},
            {"instrument": "sarod_harp", "gain": 0.8, "pan": 0.6, "delay_s": 0.4, "notes": "Pa:0.5 Ma:0.5 Ga:0.5"},
        ],
    }
    together = tmp_path / "together.wav"
    rep = render_score(score_from_json_dict(score), together)
    assert rep["tracks"] == 3

    monkeypatch.setattr(composer.os, "cpu_count", lambda: 1)   # one worker: tracks render in turn
    in_turn = tmp_path / "in_turn.wav"
    render_score(score_from_json_dict(score), in_turn)
    assert together.read_bytes() == in_turn.read_bytes()


def _cli_render(tmp_path: Path, capsys, source: dict | str, *flags: str) -> tuple[bytes, dict]:
    """Render a score (or, given its id, a built-in lesson) through `meend render` itself. It runs in
    this process, because the tests below make some fifty renders between them."""
    from meend.main import main

    if isinstance(source, dict):
        score_file = tmp_path / "score.json"
        score_file.write_text(json.dumps(source))
        what = ["--score", str(score_file)]
    else:
        what = ["--lesson", source]
    out = tmp_path / "out.wav"
    capsys.readouterr()
    main(["render", *what, "-o", str(out), "--json", *flags])
    return out.read_bytes(), json.loads(capsys.readouterr().out)


def test_a_render_flag_replaces_what_a_one_line_score_says(tmp_path, capsys):
    """A score written as one line of notes states its settings for the whole piece. A flag has to
    replace them for the notes, the drone and the report alike: the same file, and the same report,
    as a score that says so itself."""
    settings = [
        # the flag, the score's key for it, what the score says, what the flag asks for
        (["--instrument", "bowed_cello"], "instrument", "bansuri_flute", "bowed_cello"),
        (["--scale", "raga_darbari"], "scale", "raga_yaman", "raga_darbari"),
        (["--root", "E"], "root", "D", "E"),
        (["--octave", "3"], "octave", 4, 3),
        (["--span", "4"], "octave_span", 8.0, 4.0),
        (["--a4", "432"], "a4_hz", 440.0, 432.0),
        (["--bpm", "120"], "bpm", 90.0, 120.0),
        (["--no-tanpura"], "tanpura", True, False),
        (["--tanpura-vol", "0.5"], "tanpura_volume", 0.24, 0.5),
        (["--brightness", "0.9"], "brightness", 0.58, 0.9),
        (["--z-sensitivity", "1.6"], "z_sensitivity", 1.05, 1.6),
        (["--attack-ms", "60"], "attack_ms", 8.0, 60.0),
        (["--release-ms", "1500"], "release_ms", 420.0, 1500.0),
        (["--reverb", "0.1"], "reverb", 0.44, 0.1),
        (["--reverb-size", "0.5"], "reverb_size", 0.84, 0.5),
        (["--chorus", "0.6"], "chorus", 0.2, 0.6),
        (["--stereo-width", "0.1"], "stereo_width", 0.65, 0.1),
        (["--rounding-mode", "continuous"], "rounding_mode", "unrounded", "continuous"),
        (["--mono"], "mono_mode", False, True),
        (["--scale-fold"], "scale_fold", False, True),
        (["--sustain-mode", "sostenuto"], "sustain_mode", "sustain", "sostenuto"),
        (["--split"], "split_enabled", False, True),
    ]
    score = {
        "notes": "SUS_ON Sa:0.5 Re:0.5 | ga:1@z=0.5..0.9 SUS_OFF [Sa Pa]:0.5 -> Dha:0.5 Sa:0.5",
        "intro_s": 0.3,
        "outro_s": 0.6,
        **{key: says for _, key, says, _ in settings},
    }
    as_written, _ = _cli_render(tmp_path, capsys, score)

    for flag, key, _, asked in settings:
        restated, expected = _cli_render(tmp_path, capsys, {**score, key: asked})
        flagged, report = _cli_render(tmp_path, capsys, score, *flag)
        assert restated != as_written, flag   # the piece is one that shows this setting
        assert flagged == restated, flag
        assert report == expected, flag

    # A drone the score switches off comes back with the flag, for the whole piece.
    no_drone = {**score, "tanpura": False}
    assert _cli_render(tmp_path, capsys, no_drone)[0] != as_written
    assert _cli_render(tmp_path, capsys, no_drone, "--tanpura")[0] == as_written


def test_a_section_that_names_its_own_tempo_keeps_it_under_a_flag(tmp_path, capsys):
    """Flags stand in for the score's settings, not for a section's own."""
    score = {
        "bpm": 60, "tanpura": False, "intro_s": 0.3, "outro_s": 0.6,
        "sections": [{"notes": "Sa Re Ga Ma"}, {"bpm": 120, "notes": "Pa Dha Ni Sa'"}],
    }
    # intro, four beats at the score's tempo, four at the section's own, outro
    assert _cli_render(tmp_path, capsys, score)[1]["duration_s"] == 6.9                  # 0.3 + 4.0 + 2.0 + 0.6
    assert _cli_render(tmp_path, capsys, score, "--bpm", "240")[1]["duration_s"] == 3.9  # 0.3 + 1.0 + 2.0 + 0.6


def test_a_scale_flag_reaches_a_lesson_unless_the_lesson_changes_raga_on_the_way(tmp_path, capsys):
    as_taught, _ = _cli_render(tmp_path, capsys, "raga_yaman")
    assert _cli_render(tmp_path, capsys, "raga_yaman", "--scale", "raga_bhairavi")[0] != as_taught

    # Bhaja Govindam moves to another raga for its last phrase, so each of its phrases names its own.
    ragamalika, _ = _cli_render(tmp_path, capsys, "bhaja_govindam")
    assert _cli_render(tmp_path, capsys, "bhaja_govindam", "--scale", "raga_bhairavi")[0] == ragamalika
