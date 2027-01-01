"""Render a complete, synchronized 1280x720 30fps MP4 visual + audio demo of any Meend tutorial song.

Drives the EXACT MeendPitchEngine + NativeMeendSynth C++17 DSP pipeline end-to-end across every
phrase of the selected lesson (zero fake animation — real synthesized audio, real pitch tracking,
real oscilloscope & 36-band harmonic FFT spectrum!) and muxes into an H.264/AAC MP4 via ffmpeg.

Usage:
    uv run python scripts/render_visual_demo.py bhaja_govindam
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from meend.audio_engine import write_stereo_wav
from meend.config import AUDITIONS_DIR, AppConfig, INSTRUMENT_BY_KEY, SCALES
from meend.dsp_bridge import NativeMeendSynth
from meend.pitch_engine import MeendPitchEngine, RawTouch
from meend.tutorials import (
    LESSON_BY_ID,
    TutorialSession,
    build_phrase_segments,
    resolve_note_targets,
    sample_phrase_segments,
)

SCRIPTS_DIR = Path(__file__).resolve().parent
SWIFT_SRC = SCRIPTS_DIR / "render_hud_frames.swift"


def _compute_scope_and_spectrum(
    audio_mono_ring: np.ndarray,
    sr: int,
    spec_slices: list[tuple[int, int]],
    fft_win: np.ndarray,
    wave_points: int = 110,
) -> tuple[list[float], list[float]]:
    step = max(1, len(audio_mono_ring) // wave_points)
    wave_out = [round(float(v), 4) for v in audio_mono_ring[::step][:wave_points]]
    spec_mag = np.abs(np.fft.rfft(audio_mono_ring * fft_win)) / (len(audio_mono_ring) * 0.25)
    bars: list[float] = []
    for lo, hi in spec_slices:
        val = float(np.max(spec_mag[lo:hi])) if hi > lo else 0.0
        db = 20.0 * np.log10(val + 1e-5)
        bars.append(round(max(0.0, min(1.0, (db + 54.0) / 52.0)), 3))
    return wave_out, bars


def render_lesson_mp4(
    lesson_id: str = "bhaja_govindam",
    out_mp4: Path | None = None,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    sr: int = 48000,
) -> Path:
    lesson = LESSON_BY_ID[lesson_id]
    if out_mp4 is None:
        out_mp4 = AUDITIONS_DIR / f"{lesson_id.replace('_', '-')}-demo.mp4"

    cfg = AppConfig(
        scale=lesson.scale,
        root_note=lesson.root_note,
        center_octave=lesson.center_octave,
        octave_span=lesson.octave_span,
        preset=lesson.preset,
        rounding_mode=lesson.rounding_mode,
        round_rate=lesson.round_rate,
        scale_fold=lesson.scale_fold,
        mono_mode=lesson.mono_mode,
        drone_enabled=lesson.drone_enabled,
        drone_volume=0.25,
        reverb_wet=0.44,
        reverb_size=0.84,
        chorus_wet=0.20,
        edge_margin_x=0.0,
        edge_margin_y=0.0,
    )
    synth = NativeMeendSynth(sr)
    pe = MeendPitchEngine(cfg)

    # Precompute 36-band log FFT bins (exact match with MeendAudioEngine)
    scope_len = 1024
    scope_ring = np.zeros(scope_len, dtype=np.float32)
    fft_win = np.hanning(scope_len).astype(np.float32)
    freqs = np.fft.rfftfreq(scope_len, 1.0 / sr)
    edges = np.geomspace(55.0, min(10500.0, 0.48 * sr), 37)
    spec_slices = [
        (int(np.searchsorted(freqs, edges[i])), min(len(freqs), max(int(np.searchsorted(freqs, edges[i])) + 1, int(np.searchsorted(freqs, edges[i + 1])))))
        for i in range(36)
    ]

    breath_s = TutorialSession.PHRASE_BREATH_S
    intro_s = 0.80
    outro_s = 1.35

    # Compute exact total duration
    phrase_durs = [sum(max(0.28, n.duration_s) for n in ph.notes) for ph in lesson.phrases]
    total_s = intro_s + sum(phrase_durs) + breath_s * max(0, len(lesson.phrases) - 1) + outro_s

    audio_chunks: list[np.ndarray] = []
    frames_meta: list[dict] = []

    frame_dt = 1.0 / fps
    samples_per_frame = sr // fps  # 1600 samples exact @ 48 kHz / 30 fps!
    total_frames = int(round(total_s * fps))
    inst_name = INSTRUMENT_BY_KEY.get(cfg.preset, {}).get("name", cfg.preset)

    # Build flat phrase schedule
    schedule: list[dict] = []
    cursor = intro_s
    for idx, ph in enumerate(lesson.phrases):
        cfg.scale = ph.scale_override or lesson.scale
        pe.grid.sync(cfg)
        targets = resolve_note_targets(ph, cfg, pe.grid)
        segs, dur = build_phrase_segments(targets)
        schedule.append(
            {
                "idx": idx,
                "phrase": ph,
                "scale_key": cfg.scale,
                "scale_name": SCALES[cfg.scale]["name"],
                "markers": pe.grid.surface_markers(cfg),
                "targets": targets,
                "segments": segs,
                "t0": cursor,
                "t1": cursor + dur,
                "dur": dur,
            }
        )
        cursor += dur + (breath_s if idx < len(lesson.phrases) - 1 else 0.0)

    # Render frame-by-frame (driving pitch engine + C++ synth at 120 Hz = 4 substeps per video frame!)
    cur_phrase_idx = -1
    for f_idx in range(total_frames):
        t_frame = f_idx * frame_dt

        # Locate active or nearest schedule entry for display
        entry = schedule[0]
        playing_now = False
        for s in schedule:
            if t_frame >= s["t0"]:
                entry = s
            if s["t0"] <= t_frame < s["t1"]:
                entry = s
                playing_now = True
                break

        if entry["idx"] != cur_phrase_idx:
            cur_phrase_idx = entry["idx"]
            cfg.scale = entry["scale_key"]
            pe.grid.sync(cfg)

        # Render 1600 samples in 4 substeps (400 samples = 8.33 ms = 120 Hz, matching real MacBook trackpad!)
        sub_samps = samples_per_frame // 4
        last_voices = []
        last_note_idx = 0
        last_x, last_y, last_z = 0.5, 0.5, 0.0

        for sub in range(4):
            t_sub = t_frame + (sub / 4.0) * frame_dt
            if entry["t0"] <= t_sub < entry["t1"]:
                p_elapsed = t_sub - entry["t0"]
                n_idx, gx, gy, gz = sample_phrase_segments(
                    entry["segments"], entry["dur"], p_elapsed, cfg.octave_span
                )
                last_note_idx = n_idx
                last_x, last_y, last_z = gx, gy, gz
                touches = [RawTouch(1, 4, gx, gy, z_raw=gz, direct_z=True)]
            else:
                if t_sub >= entry["t1"]:
                    last_note_idx = len(entry["targets"])
                touches = []
                last_z = 0.0

            last_voices = pe.process_frame(touches, now=10.0 + t_sub)
            synth.push_state(last_voices, cfg)

            rem = sub_samps
            while rem > 0:
                blk = min(64, rem)
                chunk = synth.render(blk)
                audio_chunks.append(chunk)
                mono = 0.5 * (chunk[:, 0] + chunk[:, 1])
                scope_ring = np.roll(scope_ring, -len(mono))
                scope_ring[-len(mono):] = mono
                rem -= blk

        wave_pts, spec_bars = _compute_scope_and_spectrum(scope_ring, sr, spec_slices, fft_win)
        v0 = last_voices[0] if last_voices else None

        frames_meta.append(
            {
                "elapsed_s": round(t_frame, 3),
                "total_s": round(total_s, 3),
                "phrase_index": entry["idx"],
                "phrase_count": len(schedule),
                "phrase_title": entry["phrase"].title,
                "phrase_subtitle": entry["phrase"].subtitle,
                "scale_name": entry["scale_name"],
                "instrument_name": inst_name,
                "active": bool(playing_now and v0 is not None),
                "note_index": last_note_idx,
                "x": round(v0.x, 4) if v0 else round(last_x, 4),
                "rx": round(v0.rounded_x, 4) if v0 else round(last_x, 4),
                "y": round(v0.y, 4) if v0 else round(last_y, 4),
                "z": round(v0.z, 4) if v0 else 0.0,
                "note_name": v0.note_name if v0 else "",
                "cents": round(v0.cents, 1) if v0 else 0.0,
                "hz": round(v0.freq_hz, 1) if v0 else 0.0,
                "markers": entry["markers"],
                "notes": entry["targets"],
                "wave": wave_pts,
                "spectrum": spec_bars,
            }
        )

    synth.close()
    full_audio = np.concatenate(audio_chunks, axis=0)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="meend_demo_") as tmp:
        tmp_dir = Path(tmp)
        wav_path = tmp_dir / "audio.wav"
        json_path = tmp_dir / "timeline.json"
        renderer_bin = tmp_dir / "render_hud_frames"

        write_stereo_wav(wav_path, full_audio, sr)
        json_path.write_text(
            json.dumps(
                {
                    "width": width,
                    "height": height,
                    "fps": fps,
                    "title": lesson.title,
                    "artist": lesson.artist_or_tradition,
                    "frames": frames_meta,
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )

        # Compile Swift CoreGraphics frame renderer
        comp = subprocess.run(
            ["swiftc", "-O", str(SWIFT_SRC), "-o", str(renderer_bin)],
            capture_output=True,
            text=True,
        )
        if comp.returncode != 0:
            raise RuntimeError(f"swiftc failed:\n{comp.stderr}")

        # Pipe raw 1280x720 RGBA frames straight into ffmpeg muxed with exact 48 kHz stereo WAV!
        render_proc = subprocess.Popen(
            [str(renderer_bin), str(json_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        ff_proc = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-loglevel", "error",
                "-f", "rawvideo",
                "-pix_fmt", "rgba",
                "-s", f"{width}x{height}",
                "-r", str(fps),
                "-i", "pipe:0",
                "-i", str(wav_path),
                "-c:v", "libx264",
                "-preset", "medium",
                "-crf", "20",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-b:a", "192k",
                "-movflags", "+faststart",
                "-shortest",
                str(out_mp4),
            ],
            stdin=render_proc.stdout,
            stderr=subprocess.PIPE,
        )
        assert render_proc.stdout is not None
        render_proc.stdout.close()
        _, ff_err = ff_proc.communicate()
        _, r_err = render_proc.communicate()
        if render_proc.returncode != 0:
            raise RuntimeError(f"Frame renderer failed:\n{r_err.decode()}")
        if ff_proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed:\n{ff_err.decode()}")

    return out_mp4


if __name__ == "__main__":
    lesson_arg = sys.argv[1] if len(sys.argv) > 1 else "bhaja_govindam"
    mp4 = render_lesson_mp4(lesson_arg)
    print(f"Rendered full visual + audio demo: {mp4} ({mp4.stat().st_size / 1_000_000:.2f} MB)")
