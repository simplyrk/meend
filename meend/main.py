"""CLI entry point for Meend — full-parity live 3D trackpad studio & high-definition offline composer CLI."""

from __future__ import annotations

import argparse
import json
import logging
import select
import sys
import termios
import threading
import time
import tty
import webbrowser
from pathlib import Path
from typing import Any, Optional

import uvicorn

from .audio_engine import list_output_devices
from .composer import (
    GLIDE_CURVES,
    ScoreSection,
    ScoreSpec,
    load_score_file,
    parse_custom_scale,
    parse_note_string,
    render_score,
    score_from_json_dict,
    score_from_lesson,
)
from .config import AppConfig, CONFIG_PATH, INSTRUMENTS, NATIVE_DIR, NOTE_NAMES, ROUNDING_MODES, SCALES
from .server import ConfigPatchRequest, MeendRuntime, create_app
from .tutorials import list_lessons_summary


def _ensure_native_dsp() -> None:
    if str(NATIVE_DIR) not in sys.path:
        sys.path.insert(0, str(NATIVE_DIR))
    import build as native_build  # type: ignore

    if native_build.needs_rebuild():
        print("  → Compiling native C++17 physical-modeling DSP core (clang++ -O3)…", file=sys.stderr)
        native_build.build_native_dsp(force=False)


def _start_terminal_hotkeys(runtime: MeendRuntime, stop_event: threading.Event) -> Optional[threading.Thread]:
    """Optional eyes-free terminal hotkey loop when running with --no-browser on a TTY."""
    if not sys.stdin.isatty():
        return None

    def _worker() -> None:
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        haptics = ["off", "root", "scale"]
        modes = list(ROUNDING_MODES.keys())
        try:
            tty.setcbreak(fd)
            while not stop_event.is_set():
                r, _, _ = select.select([sys.stdin], [], [], 0.15)
                if not r:
                    continue
                ch = sys.stdin.read(1)
                if not ch:
                    continue
                low = ch.lower()
                if ch == "\x1b":
                    runtime.set_capture_lock(False)
                    print("\r  [Unlocked] Trackpad cursor restored.                      ", flush=True)
                elif low == "l":
                    nxt = not runtime.capture_lock.engaged
                    res = runtime.set_capture_lock(nxt)
                    st = "LOCKED (Esc unlocks)" if res["engaged"] else "UNLOCKED"
                    print(f"\r  [Trackpad] {st}                                           ", flush=True)
                elif ch == " ":
                    nxt = not runtime.pitch_engine.sustain_engaged
                    runtime.set_sustain(nxt)
                    print(f"\r  [Sustain] {'ON' if nxt else 'OFF'}                        ", flush=True)
                elif low in "12345678":
                    inst = INSTRUMENTS[int(low) - 1]
                    runtime.apply_config_patch(ConfigPatchRequest(preset=inst["key"]))
                    print(f"\r  [Instrument] {inst['name']} — Y: {inst['y_label']}        ", flush=True)
                elif ch == "[":
                    oct_v = max(1, runtime.config.center_octave - 1)
                    runtime.apply_config_patch(ConfigPatchRequest(center_octave=oct_v))
                    print(f"\r  [Center Octave] {runtime.config.root_note}{oct_v} (span {runtime.config.octave_span:.1f} oct) ", flush=True)
                elif ch == "]":
                    oct_v = min(7, runtime.config.center_octave + 1)
                    runtime.apply_config_patch(ConfigPatchRequest(center_octave=oct_v))
                    print(f"\r  [Center Octave] {runtime.config.root_note}{oct_v} (span {runtime.config.octave_span:.1f} oct) ", flush=True)
                elif ch == "-":
                    span_v = min(8.0, round(runtime.config.octave_span + 0.5, 1))
                    runtime.apply_config_patch(ConfigPatchRequest(octave_span=span_v))
                    print(f"\r  [Zoom Out] {span_v:.1f} octaves across trackpad           ", flush=True)
                elif ch in ("=", "+"):
                    span_v = max(0.5, round(runtime.config.octave_span - 0.5, 1))
                    runtime.apply_config_patch(ConfigPatchRequest(octave_span=span_v))
                    print(f"\r  [Zoom In] {span_v:.1f} octaves across trackpad            ", flush=True)
                elif low == "r":
                    cur = runtime.config.rounding_mode
                    nxt = modes[(modes.index(cur) + 1) % len(modes)]
                    runtime.apply_config_patch(ConfigPatchRequest(rounding_mode=nxt))
                    print(f"\r  [Rounding] {ROUNDING_MODES[nxt]['name']}                  ", flush=True)
                elif low in ("d", "n"):
                    nxt = not runtime.config.drone_enabled
                    runtime.apply_config_patch(ConfigPatchRequest(drone_enabled=nxt))
                    print(f"\r  [Tanpura] {'ON' if nxt else 'OFF'}                        ", flush=True)
                elif low == "m":
                    nxt = not runtime.config.mono_mode
                    runtime.apply_config_patch(ConfigPatchRequest(mono_mode=nxt))
                    print(f"\r  [Mono Legato] {'ON' if nxt else 'OFF'}                    ", flush=True)
                elif low == "s":
                    nxt = not runtime.config.split_enabled
                    runtime.apply_config_patch(ConfigPatchRequest(split_enabled=nxt))
                    print(f"\r  [Split Zone] {'ON' if nxt else 'OFF'}                     ", flush=True)
                elif low == "h":
                    cur = runtime.config.haptic_frets
                    nxt = haptics[(haptics.index(cur) + 1) % len(haptics)]
                    runtime.apply_config_patch(ConfigPatchRequest(haptic_frets=nxt))
                    print(f"\r  [Taptic Frets] {nxt.upper()}                              ", flush=True)
                elif low == "p":
                    runtime.panic()
                    print("\r  [Panic] All notes off.                                    ", flush=True)
        except Exception:
            pass
        finally:
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, old)
            except Exception:
                pass

    t = threading.Thread(target=_worker, name="TerminalHotkeys", daemon=True)
    t.start()
    return t


def _collect_serve_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """Translate full-parity CLI flags into live AppConfig overrides for `meend serve`."""
    mapping = {
        "preset": getattr(args, "instrument", None),
        "scale": getattr(args, "scale", None),
        "root_note": getattr(args, "root", None),
        "center_octave": getattr(args, "octave", None),
        "octave_span": getattr(args, "span", None),
        "a4_hz": getattr(args, "a4", None),
        "scale_fold": getattr(args, "scale_fold", None),
        "drone_enabled": getattr(args, "tanpura", None),
        "drone_volume": getattr(args, "tanpura_vol", None),
        "brightness": getattr(args, "brightness", None),
        "z_sensitivity": getattr(args, "z_sensitivity", None),
        "attack_ms": getattr(args, "attack_ms", None),
        "release_ms": getattr(args, "release_ms", None),
        "reverb_wet": getattr(args, "reverb", None),
        "reverb_size": getattr(args, "reverb_size", None),
        "chorus_wet": getattr(args, "chorus", None),
        "stereo_width": getattr(args, "stereo_width", None),
        "rounding_mode": getattr(args, "rounding_mode", None),
        "round_rate": getattr(args, "round_rate", None),
        "release_pitch_lock": getattr(args, "release_pitch_lock", None),
        "release_rounding": getattr(args, "release_rounding", None),
        "mono_mode": getattr(args, "mono", None),
        "mono_glide_ms": getattr(args, "mono_glide_ms", None),
        "sustain_mode": getattr(args, "sustain_mode", None),
        "split_enabled": getattr(args, "split", None),
        "split_bass_preset": getattr(args, "split_instrument", None),
        "split_point": getattr(args, "split_point", None),
        "split_octave_offset": getattr(args, "split_octave_offset", None),
        "haptic_frets": getattr(args, "haptic_frets", None),
        "mpe_enabled": getattr(args, "mpe", None),
        "output_device": getattr(args, "device", None),
    }
    return {k: v for k, v in mapping.items() if v is not None}


def _run_serve(args: argparse.Namespace) -> None:
    _ensure_native_dsp()
    overrides = _collect_serve_overrides(args)

    url = f"http://{args.host}:{args.port}"
    print("\n  ◈ MEEND — Continuous 3D Trackpad Instrument · Physical Modeling · Pitch Rounding · MPE")
    print(f"  → Studio HUD: {url}")
    print("  → Hotkeys: [L] Lock Trackpad · [Esc] Unlock · [Space] Sustain · [1–8] Instruments · [[ / ]] Center Oct · [- / =] Zoom Octaves")
    if args.no_browser:
        print("  → Eyes-Free Mode: [D/N] Tanpura · [M] Mono · [S] Split · [R] Rounding · [H] Taptic Frets · [P] Panic · [Ctrl+C] Quit")
    if args.lock:
        print("  → Trackpad Performance Lock active on start — press [Esc] anytime to unlock cursor.")
    if overrides:
        summary = ", ".join(f"{k}={v}" for k, v in overrides.items())
        print(f"  → Startup Overrides: {summary}")
    print("")

    if not args.no_browser:
        def _open_browser() -> None:
            time.sleep(0.9)
            webbrowser.open(url)

        threading.Thread(target=_open_browser, daemon=True).start()

    app = create_app(start_hardware=True, auto_lock=args.lock, config_overrides=overrides)
    stop_ev = threading.Event()
    tty_thread = None
    if args.no_browser:
        tty_thread = _start_terminal_hotkeys(app.state.runtime, stop_ev)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        stop_ev.set()
        if tty_thread is not None:
            tty_thread.join(timeout=0.5)


def _run_list(args: argparse.Namespace) -> None:
    payload = {
        "instruments": [
            {"key": i["key"], "name": i["name"], "y": i["y_label"], "z": i["z_label"], "desc": i["desc"]}
            for i in INSTRUMENTS
        ],
        "scales": {k: {"name": v["name"], "desc": v["desc"]} for k, v in SCALES.items()},
        "rounding_modes": ROUNDING_MODES,
        "glide_curves": list(GLIDE_CURVES),
        "lessons": list_lessons_summary(),
        "roots": list(NOTE_NAMES),
        "sample_rates": [44100, 48000, 88200, 96000],
        "bit_depths": [16, 24, 32],
        "notation": {
            "sargam": "Sa re Re ga Ga Ma Ma# Pa dha Dha ni Ni (lower: Ni_ or .Ni, upper: Sa' or Sa^)",
            "carnatic": "S R1 R2 R3 G1 G2 G3 M1 M2 P D1 D2 D3 N1 N2 N3",
            "western": "C4 C#4 Eb4 F#5 E4-14c G4+2c | Hz: 440Hz | MIDI: m60.5",
            "modifiers": (
                "note[:beats][@z=0.3..0.8,y=0.2..0.7,v=14,vhz=4.8,g=0.25,curve=meend,bend=-60..0..20..0,sus=on,jump] "
                "| chords: [Sa Ga Pa]:2 | rest: ~:0.8 | slow glide: -> | separate: | | pedal: SUS_ON / SUS_OFF"
            ),
            "multi_track_json": "JSON supports top-level 'tracks': [{name, instrument, gain, pan, delay_s, notes|sections}]",
            "custom_scale": "--custom-scale '1/1, 6/5, 4/3, 3/2, 15/8' (ratios, cents '315.6c', or semitones)",
        },
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return

    print("\n  ◈ MEEND — Available Instruments, Scales/Ragas, Rounding Modes & Notation\n")
    print("  INSTRUMENTS (--instrument / --split-instrument):")
    for i in INSTRUMENTS:
        print(f"    {i['key']:18s} {i['name']:18s} · Y: {i['y_label']} | Z: {i['z_label']}")
    print("\n  SCALES & RAGAS (--scale, or --custom-scale):")
    for k, v in SCALES.items():
        print(f"    {k:22s} {v['name']}")
    print("\n  PITCH ROUNDING MODES (--rounding-mode):")
    for k, v in ROUNDING_MODES.items():
        print(f"    {k:22s} {v['name']} — {v['desc']}")
    print("\n  BUILT-IN LESSONS (--lesson):")
    for ls in payload["lessons"]:
        print(f"    {ls['id']:18s} {ls['title']} ({ls['phrase_count']} phrases · Root {ls['root_note']})")
    print("\n  INLINE NOTATION (--notes):")
    for k, v in payload["notation"].items():
        print(f"    {k:16s}: {v}")
    print("")


def _run_devices(args: argparse.Namespace) -> None:
    devs = list_output_devices()
    if args.json:
        print(json.dumps(devs, indent=2))
        return
    print("\n  ◈ MEEND — CoreAudio Output Devices (--device ID)\n")
    for d in devs:
        mark = "*" if d.get("default") else " "
        print(
            f"  {mark} [{d['index']:2d}] {d['name']} "
            f"({d['channels']} ch · {int(d['sample_rate'])} Hz · {d['low_latency_ms']:.1f} ms)"
        )
    print("")


def _coerce_config_value(current: Any, raw: str) -> Any:
    if isinstance(current, bool):
        low = raw.strip().lower()
        if low in ("1", "true", "on", "yes"):
            return True
        if low in ("0", "false", "off", "no"):
            return False
        raise ValueError(f"Expected boolean (true/false), got '{raw}'")
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if current is None:
        if raw.strip().lower() in ("none", "null", ""):
            return None
        try:
            return int(raw)
        except ValueError:
            return raw
    return raw


def _run_config(args: argparse.Namespace) -> None:
    action = args.config_action
    if action == "reset":
        cfg = AppConfig()
        cfg.save()
        if args.json:
            print(json.dumps({"ok": True, "path": str(CONFIG_PATH), "config": cfg.to_dict()}, indent=2))
        else:
            print(f"  ✓ Reset Meend config to defaults ({CONFIG_PATH})")
        return

    cfg = AppConfig.load()
    if action == "set":
        if not args.pairs:
            raise SystemExit("Error: pass one or more key=value pairs, e.g. `meend config set root_note=A drone_enabled=true`.")
        updated: dict[str, Any] = {}
        for pair in args.pairs:
            if "=" not in pair:
                raise SystemExit(f"Error: expected key=value, got '{pair}'.")
            k, raw_v = pair.split("=", 1)
            k = k.strip()
            if not hasattr(cfg, k):
                raise SystemExit(f"Error: unknown config key '{k}'. Run `meend config show` to see all keys.")
            val = _coerce_config_value(getattr(cfg, k), raw_v.strip())
            setattr(cfg, k, val)
            updated[k] = val
        cfg.save()
        if args.json:
            print(json.dumps({"ok": True, "path": str(CONFIG_PATH), "updated": updated, "config": cfg.to_dict()}, indent=2))
        else:
            print(f"  ✓ Saved {len(updated)} setting(s) to {CONFIG_PATH}:")
            for k, v in updated.items():
                print(f"    {k} = {v}")
        return

    # Default: show
    if args.json:
        print(json.dumps({"path": str(CONFIG_PATH), "config": cfg.to_dict()}, indent=2))
    else:
        print(f"\n  ◈ MEEND — Saved Studio Configuration ({CONFIG_PATH})\n")
        for k, v in cfg.to_dict().items():
            print(f"    {k:24s} = {v}")
        print("")


def _run_render(args: argparse.Namespace) -> None:
    _ensure_native_dsp()

    # Load base ScoreSpec from --score, --lesson, --stdin, or --notes
    if args.score:
        spec = load_score_file(Path(args.score))
    elif args.lesson:
        spec = score_from_lesson(args.lesson)
    elif args.stdin:
        raw_in = sys.stdin.read().strip()
        if not raw_in:
            raise SystemExit("Error: --stdin received empty input.")
        if raw_in.startswith("{"):
            spec = score_from_json_dict(json.loads(raw_in))
        else:
            spec = ScoreSpec(sections=[ScoreSection(events=parse_note_string(raw_in))])
    elif args.notes:
        spec = ScoreSpec(sections=[ScoreSection(events=parse_note_string(args.notes))])
    else:
        raise SystemExit("Error: provide one of --notes, --score, --lesson, or --stdin.")

    # Apply explicit CLI overrides cleanly on top of JSON/lesson defaults
    if args.instrument is not None:
        spec.instrument = args.instrument
    if args.scale is not None:
        spec.scale = args.scale
    if args.custom_scale is not None:
        spec.custom_scale = parse_custom_scale(args.custom_scale)
    if args.scale_fold is not None:
        spec.scale_fold = args.scale_fold
    if args.root is not None:
        spec.root = args.root
    if args.octave is not None:
        spec.octave = args.octave
    if args.span is not None:
        spec.octave_span = max(0.5, min(8.0, args.span))
    if args.a4 is not None:
        spec.a4_hz = max(400.0, min(480.0, args.a4))
    if args.bpm is not None:
        spec.bpm = args.bpm
    if args.tanpura is not None:
        spec.tanpura = args.tanpura
        if args.tanpura is False:
            # Explicit --no-tanpura silences Tanpura across every section & track
            for sec in spec.sections:
                sec.tanpura = False
            for tr in spec.tracks:
                tr.tanpura = False
                for sec in tr.sections:
                    sec.tanpura = False
    if args.tanpura_vol is not None:
        spec.tanpura_volume = max(0.0, min(0.8, args.tanpura_vol))
    if args.brightness is not None:
        spec.brightness = max(0.05, min(1.0, args.brightness))
    if args.z_sensitivity is not None:
        spec.z_sensitivity = max(0.3, min(2.2, args.z_sensitivity))
    if args.attack_ms is not None:
        spec.attack_ms = max(0.5, min(250.0, args.attack_ms))
    if args.release_ms is not None:
        spec.release_ms = max(15.0, min(4000.0, args.release_ms))
    if args.reverb is not None:
        spec.reverb = max(0.0, min(0.9, args.reverb))
    if args.reverb_size is not None:
        spec.reverb_size = max(0.3, min(0.98, args.reverb_size))
    if args.chorus is not None:
        spec.chorus = max(0.0, min(0.75, args.chorus))
    if args.stereo_width is not None:
        spec.stereo_width = max(0.0, min(1.0, args.stereo_width))
    if args.rounding_mode is not None:
        spec.rounding_mode = args.rounding_mode
    if args.round_rate is not None:
        spec.round_rate = max(0.0, min(1.0, args.round_rate))
    if args.release_pitch_lock is not None:
        spec.release_pitch_lock = args.release_pitch_lock
    if args.release_rounding is not None:
        spec.release_rounding = max(0.0, min(1.0, args.release_rounding))
    if args.mono is not None:
        spec.mono_mode = args.mono
    if args.mono_glide_ms is not None:
        spec.mono_glide_ms = max(2.0, min(400.0, args.mono_glide_ms))
    if args.sustain_mode is not None:
        spec.sustain_mode = args.sustain_mode
    if args.split is not None:
        spec.split_enabled = args.split
    if args.split_instrument is not None:
        spec.split_bass_preset = args.split_instrument
    if args.split_point is not None:
        spec.split_point = max(0.2, min(0.6, args.split_point))
    if args.split_octave_offset is not None:
        spec.split_octave_offset = max(-3, min(1, args.split_octave_offset))
    if args.intro is not None:
        spec.intro_s = max(0.0, args.intro)
    if args.outro is not None:
        spec.outro_s = max(0.2, args.outro)

    if args.hires:
        spec.sample_rate = 96000
        spec.bit_depth = 24
    if args.sample_rate is not None:
        spec.sample_rate = args.sample_rate
    if args.bit_depth is not None:
        spec.bit_depth = args.bit_depth
    if args.no_normalize:
        spec.normalize_dbfs = None
    elif args.normalize is not None:
        spec.normalize_dbfs = args.normalize

    out_path = Path(args.output)
    result = render_score(spec, out_path, play=bool(args.play), output_device=args.device)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        tanp = f"Tanpura ON ({spec.root})" if result["tanpura"] else "Tanpura OFF"
        trk_info = f" · {result['tracks']} tracks" if result["tracks"] > 1 else ""
        print(
            f"  ✓ Rendered {result['path']}\n"
            f"    {result['duration_s']:.2f}s · {result['sample_rate']} Hz / {result['bit_depth']}-bit stereo WAV "
            f"({result['size_bytes'] / 1024:.0f} KB){trk_info}\n"
            f"    {result['instrument']} · {result['scale']} · {tanp} · A4={result['a4_hz']:.1f} Hz · "
            f"Peak {result['peak_dbfs']:.1f} dBFS / RMS {result['rms_dbfs']:.1f} dBFS"
        )


def _add_engine_parity_args(p: argparse.ArgumentParser) -> None:
    """Shared full-UI-parity musical, DSP, rounding, split, and tuning flags for both `serve` and `render`."""
    p.add_argument("-i", "--instrument", default=None, help="Lead instrument key (e.g. bansuri_flute, bowed_cello, sarod_harp)")
    p.add_argument("-s", "--scale", default=None, help="Raga or scale key (e.g. raga_nattai_kurinji, raga_bihag, raga_yaman)")
    p.add_argument("-r", "--root", default=None, help="Root note / Sa (C, C#, D, ..., A, B)")
    p.add_argument("--octave", type=int, default=None, help="Center octave for Sa (1..7)")
    p.add_argument("--span", type=float, default=None, help="Trackpad/surface octave span zoom (0.5..8.0)")
    p.add_argument("--a4", type=float, default=None, help="Concert A4 reference frequency in Hz (default: 440.0, e.g. 432.0)")
    p.add_argument("--scale-fold", action=argparse.BooleanOptionalAction, default=None, help="Fold scale degrees evenly across X")
    p.add_argument(
        "--tanpura",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable (--tanpura) or disable (--no-tanpura) the 4-string synthesized Tanpura drone",
    )
    p.add_argument("--tanpura-vol", type=float, default=None, help="Tanpura drone level (0.0..0.8)")
    p.add_argument("--brightness", type=float, default=None, help="Timbral brightness (0.05..1.0)")
    p.add_argument("--z-sensitivity", type=float, default=None, help="Pressure Z dynamic sensitivity (0.3..2.2)")
    p.add_argument("--attack-ms", type=float, default=None, help="Envelope attack time in ms (0.5..250)")
    p.add_argument("--release-ms", type=float, default=None, help="Envelope release tail time in ms (15..4000)")
    p.add_argument("--reverb", type=float, default=None, help="Concert hall FDN reverb wet mix (0.0..0.9)")
    p.add_argument("--reverb-size", type=float, default=None, help="Concert hall size (0.3..0.98)")
    p.add_argument("--chorus", type=float, default=None, help="Stereo micro-chorus mix (0.0..0.75)")
    p.add_argument("--stereo-width", type=float, default=None, help="Stereo image width (0.0..1.0)")
    p.add_argument("--rounding-mode", default=None, choices=list(ROUNDING_MODES.keys()), help="Pitch rounding mode")
    p.add_argument("--round-rate", type=float, default=None, help="Pitch rounding pull strength (0.0..1.0)")
    p.add_argument("--release-pitch-lock", action=argparse.BooleanOptionalAction, default=None, help="Freeze pitch on finger lift-off")
    p.add_argument("--release-rounding", type=float, default=None, help="Gentle pitch resolution during release tail (0.0..1.0)")
    p.add_argument("--mono", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable monophonic legato mode")
    p.add_argument("--mono-glide-ms", type=float, default=None, help="Monophonic legato portamento time in ms (2..400)")
    p.add_argument("--sustain-mode", default=None, choices=["sustain", "sostenuto"], help="Pedal mode: sustain or sostenuto")
    p.add_argument("--split", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable split bass + lead keyboard zones")
    p.add_argument("--split-instrument", default=None, help="Left-hand split bass instrument key (default: celestial_pad)")
    p.add_argument("--split-point", type=float, default=None, help="Normalized split point X position (0.2..0.6)")
    p.add_argument("--split-octave-offset", type=int, default=None, help="Split bass octave transpose (-3..+1)")
    p.add_argument("--device", type=int, default=None, help="CoreAudio output device ID (run `meend devices` to list)")


def _add_serve_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8766, help="Bind port (default: 8766)")
    p.add_argument("--no-browser", action="store_true", help="Eyes-free mode: do not open browser HUD (enables terminal hotkeys)")
    p.add_argument("--lock", action="store_true", help="Engage macOS Trackpad Performance Lock on startup (Esc unlocks)")
    p.add_argument("--haptic-frets", default=None, choices=["off", "root", "scale"], help="Taptic Engine fret feedback mode")
    p.add_argument("--mpe", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable CoreMIDI MPE output")
    _add_engine_parity_args(p)
    p.add_argument("--debug", action="store_true", help="Enable verbose logging")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="meend",
        description=(
            "Meend — continuous 3D X/Y/Z trackpad instrument & full-parity high-definition offline composer CLI.\n"
            "Subcommands: serve (default), render, list, devices, config."
        ),
    )
    _add_serve_args(parser)
    sub = parser.add_subparsers(dest="command")

    # `meend serve` (live trackpad studio with full startup configuration flags)
    p_serve = sub.add_parser("serve", help="Launch live macOS trackpad Studio HUD (with full instrument/scale/DSP flags)")
    _add_serve_args(p_serve)

    # `meend list` (discover instruments, scales, rounding modes, lessons & notation)
    p_list = sub.add_parser("list", help="List available instruments, ragas/scales, rounding modes, lessons, and notation")
    p_list.add_argument("--json", action="store_true", help="Emit machine-readable JSON catalog (ideal for LLMs)")

    # `meend devices` (list CoreAudio output devices)
    p_dev = sub.add_parser("devices", help="List macOS CoreAudio output devices for --device selection")
    p_dev.add_argument("--json", action="store_true", help="Emit JSON device list")

    # `meend config` (inspect, edit, or reset ~/.meend_config.json)
    p_cfg = sub.add_parser("config", help="Inspect, modify, or reset saved Meend studio configuration")
    p_cfg.add_argument("config_action", nargs="?", default="show", choices=["show", "set", "reset"], help="Config action")
    p_cfg.add_argument("pairs", nargs="*", help="key=value pairs for `meend config set`")
    p_cfg.add_argument("--json", action="store_true", help="Emit JSON output")

    # `meend render` (full-parity high-definition offline WAV renderer + optional live speaker playback)
    p_ren = sub.add_parser(
        "render",
        help="Synthesize notes, ragas, multi-track JSON scores, or lessons into studio stereo WAV (full UI parity)",
    )
    src = p_ren.add_mutually_exclusive_group(required=True)
    src.add_argument("--notes", help='Inline Sargam/Carnatic/Western notation, e.g. "Sa ga Ma Pa Ni Sa\' -> Ni Dha Pa Ma Ga Re Sa"')
    src.add_argument("--score", help="Path to a single- or multi-track JSON score file")
    src.add_argument("--lesson", help="Render a built-in tutorial song (e.g. bhaja_govindam, raga_bihag)")
    src.add_argument("--stdin", action="store_true", help="Read inline notation or JSON score from stdin")

    p_ren.add_argument("-o", "--output", default="meend-render.wav", help="Output WAV file path (default: meend-render.wav)")
    p_ren.add_argument("--bpm", type=float, default=None, help="Tempo in BPM (default: 60 -> 1 beat = 1.0 s)")
    p_ren.add_argument("--custom-scale", default=None, help="Custom microtonal scale offsets (ratios '1/1,6/5,4/3,3/2,15/8', cents, or semitones)")
    _add_engine_parity_args(p_ren)
    p_ren.add_argument("--intro", type=float, default=None, help="Tanpura/ambience intro seconds before first note")
    p_ren.add_argument("--outro", type=float, default=None, help="Reverb/Tanpura fade-out tail seconds after final note")
    p_ren.add_argument("--hires", action="store_true", help="Studio Hi-Res mastering preset: 96 kHz / 24-bit stereo WAV")
    p_ren.add_argument("--sample-rate", type=int, default=None, choices=[44100, 48000, 88200, 96000], help="Sample rate in Hz (default: 48000)")
    p_ren.add_argument("--bit-depth", type=int, default=None, choices=[16, 24, 32], help="WAV bit depth: 16/24-bit PCM or 32-bit float (default: 24)")
    p_ren.add_argument("--normalize", type=float, default=None, help="Peak master normalization target in dBFS (default: -1.0)")
    p_ren.add_argument("--no-normalize", action="store_true", help="Disable automatic peak mastering normalization")
    p_ren.add_argument("--play", action="store_true", help="Also audition the rendered audio immediately through speakers")
    p_ren.add_argument("--json", action="store_true", help="Emit structured JSON render report to stdout")
    p_ren.add_argument("--debug", action="store_true", help="Enable verbose logging")

    return parser


def main(argv: Optional[list[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if getattr(args, "debug", False) else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.command == "list":
        _run_list(args)
    elif args.command == "devices":
        _run_devices(args)
    elif args.command == "config":
        _run_config(args)
    elif args.command == "render":
        _run_render(args)
    else:
        _run_serve(args)


if __name__ == "__main__":
    main()
