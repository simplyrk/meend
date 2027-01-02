"""Offline high-definition composer, notation parser, multi-track renderer, and speaker player for Meend CLI.

Full parity with Meend's live Studio HUD plus studio-only capabilities:
- All 8 C++17 physical-modeling instruments, 21 scales/ragas, plus arbitrary custom microtonal tunings
- Split-keyboard bass/lead zones, mono legato glide, sustain/sostenuto pedal, pitch rounding & A4 tuning
- Explicit multi-point pitch-bend / gamaka curves, customizable portamento/meend curves, and andolan vibrato
- True multi-track layering (e.g. left-hand harmonic drone + right-hand bansuri/cello lead + 4-string Tanpura)
- Studio Hi-Res export (44.1 / 48 / 88.2 / 96 kHz, 16/24-bit TPDF-dithered PCM or 32-bit IEEE float)
"""

from __future__ import annotations

import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .audio_engine import write_stereo_wav
from .config import AppConfig, INSTRUMENT_BY_KEY, NOTE_NAMES, ROUNDING_MODES, SCALES, hz_to_midi
from .dsp_bridge import NativeMeendSynth
from .pitch_engine import MeendPitchEngine, RawTouch
from .tutorials import LESSON_BY_ID, _SWARA_OFFSETS as _TUTORIAL_SWARAS

# Base 22-Shruti Just Intonation swara offsets (semitones relative to Sa = 0)
SWARA_BASE_OFFSETS: dict[str, float] = {
    # Hindustani Sargam (lowercase = komal, TitleCase = shuddha, # / t / ' = tivra Ma)
    "Sa":  0.0,
    "re":  12.0 * math.log2(16 / 15),   # Komal Re
    "Re":  12.0 * math.log2(9 / 8),     # Shuddha Re
    "ga":  12.0 * math.log2(6 / 5),     # Komal Ga
    "Ga":  12.0 * math.log2(5 / 4),     # Shuddha Ga
    "Ma":  12.0 * math.log2(4 / 3),     # Shuddha Ma
    "Ma#": 12.0 * math.log2(45 / 32),   # Tivra Ma
    "tMa": 12.0 * math.log2(45 / 32),
    "Pa":  12.0 * math.log2(3 / 2),     # Pa
    "dha": 12.0 * math.log2(8 / 5),     # Komal Dha
    "Dha": 12.0 * math.log2(5 / 3),     # Shuddha Dha
    "ni":  12.0 * math.log2(9 / 5),     # Komal Ni
    "Ni":  12.0 * math.log2(15 / 8),    # Shuddha Ni
    # Explicit komal aliases
    "kRe":  12.0 * math.log2(16 / 15),
    "kGa":  12.0 * math.log2(6 / 5),
    "kDha": 12.0 * math.log2(8 / 5),
    "kNi":  12.0 * math.log2(9 / 5),
    # Carnatic Melakarta swarasthanas
    "S":  0.0,
    "R1": 12.0 * math.log2(16 / 15),
    "R2": 12.0 * math.log2(9 / 8),
    "R3": 12.0 * math.log2(6 / 5),
    "G1": 12.0 * math.log2(9 / 8),
    "G2": 12.0 * math.log2(6 / 5),
    "G3": 12.0 * math.log2(5 / 4),
    "M1": 12.0 * math.log2(4 / 3),
    "M2": 12.0 * math.log2(45 / 32),
    "P":  12.0 * math.log2(3 / 2),
    "D1": 12.0 * math.log2(8 / 5),
    "D2": 12.0 * math.log2(5 / 3),
    "D3": 12.0 * math.log2(9 / 5),
    "N1": 12.0 * math.log2(5 / 3),
    "N2": 12.0 * math.log2(9 / 5),
    "N3": 12.0 * math.log2(15 / 8),
}

# Raga-specific shruti refinements (e.g. Darbari ati-komal Ga/Dha, Yaman Kalyan Dha 27/16)
_RAGA_SHRUTI_OVERRIDES: dict[str, dict[str, float]] = {
    "raga_yaman": {
        "Dha": 12.0 * math.log2(27 / 16),
        "D2":  12.0 * math.log2(27 / 16),
    },
    "raga_darbari": {
        "ga":  12.0 * math.log2(32 / 27),   # Ati-komal Gandhar
        "kGa": 12.0 * math.log2(32 / 27),
        "G2":  12.0 * math.log2(32 / 27),
        "dha": 12.0 * math.log2(128 / 81),  # Ati-komal Dhaivat
        "kDha": 12.0 * math.log2(128 / 81),
        "D1":  12.0 * math.log2(128 / 81),
        "ni":  12.0 * math.log2(16 / 9),    # Pythagorean Komal Nishad
        "kNi": 12.0 * math.log2(16 / 9),
        "N2":  12.0 * math.log2(16 / 9),
    },
}

_WESTERN_PC: dict[str, int] = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4, "E#": 5, "F": 5, "F#": 6, "Gb": 6,
    "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11, "B#": 0,
}

_WESTERN_RE = re.compile(r"^([A-G][#b]?)(-?\d)(?:([+-]\d+(?:\.\d+)?)c)?$")
_HZ_RE = re.compile(r"^(\d+(?:\.\d+)?)hz$", re.IGNORECASE)
_MIDI_RE = re.compile(r"^(?:midi:|m)(\d+(?:\.\d+)?)$")

GLIDE_CURVES = ("smooth", "meend", "ease_in", "ease_out", "linear")


def parse_custom_scale(raw: str | list[Any]) -> list[float]:
    """Parse custom scale offsets from semitones, cents ('315.6c'), or ratios ('6/5', '15/8')."""
    if isinstance(raw, str):
        items = [t.strip() for t in re.split(r"[\s,]+", raw.strip()) if t.strip()]
    else:
        items = list(raw)
    if not items:
        raise ValueError("Custom scale must contain at least one interval (e.g. '1/1, 6/5, 4/3, 3/2, 15/8').")
    offsets: list[float] = []
    for item in items:
        if isinstance(item, (int, float)):
            offsets.append(float(item))
            continue
        s = str(item).strip()
        if "/" in s:
            num_s, den_s = s.split("/", 1)
            ratio = float(num_s) / float(den_s)
            if ratio <= 0:
                raise ValueError(f"Invalid frequency ratio '{s}' in custom scale")
            offsets.append(12.0 * math.log2(ratio))
        elif s.lower().endswith("c"):
            offsets.append(float(s[:-1]) / 100.0)
        else:
            offsets.append(float(s))
    return sorted(offsets)


def parse_pitch_to_midi(
    token: str | float | int,
    sa_midi: float,
    scale_key: str = "chromatic",
    a4_hz: float = 440.0,
) -> float:
    """Resolve a Sargam swara, Carnatic swara, Western note (+cents), Hz, or MIDI number."""
    if isinstance(token, (int, float)):
        return float(token)

    s = str(token).strip()
    if not s:
        raise ValueError("Empty pitch token")

    # 1. Exact Hz (e.g. "440Hz", "277.18hz")
    m_hz = _HZ_RE.match(s)
    if m_hz:
        return hz_to_midi(float(m_hz.group(1)), a4_hz=a4_hz)

    # 2. Explicit fractional MIDI (e.g. "m60", "m63.86", "midi:60")
    m_mid = _MIDI_RE.match(s)
    if m_mid:
        return float(m_mid.group(1))

    # 3. Western note with optional cent shift (e.g. "C#4", "Eb5", "E4-14c", "G4+2c").
    # In raga_* scales, Carnatic swaras G1..G3 / D1..D3 take precedence over Western octave 1..3.
    m_w = _WESTERN_RE.match(s)
    if m_w and not (scale_key.startswith("raga_") and s in SWARA_BASE_OFFSETS):
        pc = _WESTERN_PC[m_w.group(1)]
        oct_num = int(m_w.group(2))
        cents = float(m_w.group(3)) if m_w.group(3) else 0.0
        return float((oct_num + 1) * 12 + pc) + cents / 100.0

    # 4. Sargam / Carnatic swara with octave & cent modifiers
    cents_extra = 0.0
    m_c = re.search(r"([+-]\d+(?:\.\d+)?)c$", s)
    if m_c:
        cents_extra = float(m_c.group(1))
        s = s[: m_c.start()]

    # Normalize unicode primes/ticks
    s = s.replace("′", "'").replace("’", "'")

    # Leading dots denote lower octaves (e.g. ".Ni", "..Pa")
    oct_shift = 0
    while s.startswith("."):
        oct_shift -= 1
        s = s[1:]

    # Special unambiguous handling for "Ma'" (Tivra Ma in middle octave) vs "Ma''" (upper Tivra Ma)
    if s == "Ma'":
        core = "Ma#"
    elif s.startswith("Ma'") and set(s[3:]) <= {"'", "^"}:
        core = "Ma#"
        oct_shift += len(s) - 3
    else:
        # Trailing '_' -> lower octave; trailing "'" or "^" -> upper octave
        while s.endswith("_"):
            oct_shift -= 1
            s = s[:-1]
        while s.endswith("'") or s.endswith("^"):
            oct_shift += 1
            s = s[:-1]
        core = s

    overrides = _RAGA_SHRUTI_OVERRIDES.get(scale_key, {})
    if core in overrides:
        return sa_midi + overrides[core] + oct_shift * 12.0 + cents_extra / 100.0
    if core in SWARA_BASE_OFFSETS:
        return sa_midi + SWARA_BASE_OFFSETS[core] + oct_shift * 12.0 + cents_extra / 100.0
    if core in _TUTORIAL_SWARAS:
        return sa_midi + _TUTORIAL_SWARAS[core] + oct_shift * 12.0 + cents_extra / 100.0

    raise ValueError(
        f"Unrecognized pitch '{token}'. Use Sargam (Sa, re, Re, ga, Ga, Ma, Ma#, Pa, dha, Dha, ni, Ni "
        f"with _/. for low or '/^ for high octave), Carnatic (S, R1..N3), Western (C4, F#5, E4-14c), or Hz (440Hz)."
    )


@dataclass
class ScoreEvent:
    """Single melodic note, polyphonic chord, or rest inside a section."""

    pitches: list[str | float] = field(default_factory=list)  # empty => rest
    beats: float = 1.0
    z_start: float = 0.65
    z_end: float = 0.65
    y_start: float = 0.50
    y_end: float = 0.50
    glide: bool = True
    glide_s: Optional[float] = None
    glide_curve: str = "smooth"  # smooth | meend | ease_in | ease_out | linear
    andolan_cents: float = 6.0
    andolan_hz: float = 4.7
    bend_cents: Optional[list[float]] = None  # multi-point pitch-bend / gamaka contour in cents
    sustain: Optional[bool] = None            # True=pedal down, False=pedal up, None=unchanged


@dataclass
class ScoreSection:
    """Musical section with full engine/UI parameter overrides."""

    events: list[ScoreEvent]
    instrument: Optional[str] = None
    scale: Optional[str] = None
    custom_scale: Optional[list[float]] = None
    root: Optional[str] = None
    octave: Optional[int] = None
    octave_span: Optional[float] = None
    a4_hz: Optional[float] = None
    bpm: Optional[float] = None
    tanpura: Optional[bool] = None
    tanpura_volume: Optional[float] = None
    brightness: Optional[float] = None
    z_sensitivity: Optional[float] = None
    attack_ms: Optional[float] = None
    release_ms: Optional[float] = None
    reverb: Optional[float] = None
    reverb_size: Optional[float] = None
    chorus: Optional[float] = None
    stereo_width: Optional[float] = None
    rounding_mode: Optional[str] = None
    round_rate: Optional[float] = None
    release_pitch_lock: Optional[bool] = None
    release_rounding: Optional[float] = None
    mono_mode: Optional[bool] = None
    mono_glide_ms: Optional[float] = None
    scale_fold: Optional[bool] = None
    sustain_mode: Optional[str] = None
    split_enabled: Optional[bool] = None
    split_point: Optional[float] = None
    split_octave_offset: Optional[int] = None
    split_bass_preset: Optional[str] = None


@dataclass
class ScoreTrack:
    """Simultaneous stereo track for multi-instrument layering (e.g. left-hand drone + lead)."""

    sections: list[ScoreSection]
    name: str = "Track"
    instrument: Optional[str] = None
    octave: Optional[int] = None
    gain: float = 1.0
    pan: float = 0.0        # [-1.0 left .. +1.0 right]
    delay_s: float = 0.0    # Optional offset before this track enters
    tanpura: Optional[bool] = None
    tanpura_volume: Optional[float] = None


@dataclass
class ScoreSpec:
    """Full offline rendering specification with complete Studio HUD parity."""

    sections: list[ScoreSection] = field(default_factory=list)
    tracks: list[ScoreTrack] = field(default_factory=list)
    title: str = "Meend Render"
    sample_rate: int = 48000
    bit_depth: int = 24
    bpm: float = 60.0
    root: str = "C#"
    octave: int = 4
    octave_span: Optional[float] = None  # None -> 8.0 full canvas (or 4.0 when split_enabled=True)
    a4_hz: float = 440.0
    scale: str = "raga_bihag"
    custom_scale: Optional[list[float]] = None
    scale_fold: bool = False
    instrument: str = "bansuri_flute"
    tanpura: bool = True
    tanpura_volume: float = 0.24
    brightness: float = 0.58
    z_sensitivity: float = 1.05
    attack_ms: float = 8.0
    release_ms: float = 420.0
    reverb: float = 0.44
    reverb_size: float = 0.84
    chorus: float = 0.20
    stereo_width: float = 0.65
    rounding_mode: str = "unrounded"
    round_rate: float = 0.50
    release_pitch_lock: bool = True
    release_rounding: float = 0.25
    mono_mode: bool = False
    mono_glide_ms: float = 28.0
    sustain_mode: str = "sustain"
    split_enabled: bool = False
    split_point: float = 0.35
    split_octave_offset: int = -1
    split_bass_preset: str = "celestial_pad"
    intro_s: float = 0.60
    outro_s: float = 1.40
    normalize_dbfs: Optional[float] = -1.0


def _parse_range_pair(raw: Any, default: float, lo: float = 0.0, hi: float = 1.0) -> tuple[float, float]:
    if raw is None:
        return default, default
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        a = max(lo, min(hi, float(raw[0])))
        b = max(lo, min(hi, float(raw[1])))
        return a, b
    if isinstance(raw, str) and ".." in raw:
        left, right = raw.split("..", 1)
        a = max(lo, min(hi, float(left)))
        b = max(lo, min(hi, float(right)))
        return a, b
    v = max(lo, min(hi, float(raw)))
    return v, v


def _parse_bend_list(raw: Any) -> Optional[list[float]]:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return [float(raw)]
    if isinstance(raw, (list, tuple)):
        return [max(-2400.0, min(2400.0, float(v))) for v in raw]
    if isinstance(raw, str):
        parts = [p.strip() for p in re.split(r"\.\.|;", raw.strip()) if p.strip()]
        if not parts:
            return None
        return [max(-2400.0, min(2400.0, float(p))) for p in parts]
    return None


def parse_note_string(text: str, default_beats: float = 1.0) -> list[ScoreEvent]:
    """Parse concise inline Sargam / Carnatic / Western notation into ScoreEvents.

    Examples:
        "Ni_:0.8 Sa:1.0 Ga:1.6@z=0.7,v=14,bend=-40..0..15..0 Ma:0.7 Pa:1.2 | Pa Ma#:0.6 -> Ga:1.2 Re:0.5 Sa:1.8"
        "SUS_ON [A2 E3]:2.0@z=0.45 [A3 C4 E4]:2.5@z=0.3..0.8,y=0.2..0.75 SUS_OFF ~:0.5"
    """
    # Strip # line comments ONLY when '#' is at start of line or preceded by whitespace
    # (preserves sharp notes like C#4 and Ma#!)
    clean_lines = [re.sub(r"(^|\s)#.*$", "", line) for line in text.splitlines()]
    joined = " ".join(clean_lines)

    # Tokenize preserving bracketed chords like "[Sa Ga Pa]:2.0@z=0.7"
    raw_tokens = re.findall(r"\[[^\]]+\][^\s]*|\S+", joined)

    events: list[ScoreEvent] = []
    next_glide = True
    next_slow_glide = False
    pending_sustain: Optional[bool] = None

    for tok in raw_tokens:
        if tok == "|":
            next_glide = False
            next_slow_glide = False
            continue
        if tok in ("->", "~>"):
            next_glide = True
            next_slow_glide = True
            continue
        up = tok.upper()
        if up in ("SUS_ON", "PED_ON", "PEDAL_ON"):
            pending_sustain = True
            continue
        if up in ("SUS_OFF", "PED_OFF", "PEDAL_OFF"):
            pending_sustain = False
            continue

        # Split optional @modifiers
        if "@" in tok:
            head, mod_str = tok.split("@", 1)
        else:
            head, mod_str = tok, ""

        # Split optional :beats
        beats = default_beats
        if ":" in head:
            pitch_part, dur_part = head.rsplit(":", 1)
            beats = max(0.05, float(dur_part))
        else:
            pitch_part = head

        # Parse modifiers (z=, y=, v=, vhz=, g=, curve=, bend=, sus=, jump/pluck)
        z0, z1 = 0.65, 0.65
        y0, y1 = 0.50, 0.50
        andolan = 8.0
        andolan_hz = 4.7
        glide = next_glide
        glide_s: Optional[float] = None
        glide_curve = "smooth"
        bend_cents: Optional[list[float]] = None
        sustain_val = pending_sustain
        pending_sustain = None

        if mod_str:
            for item in mod_str.split(","):
                item = item.strip()
                if not item:
                    continue
                low = item.lower()
                if low in ("jump", "pluck", "sep", "detach"):
                    glide = False
                elif low in ("meend", "glide"):
                    glide = True
                    glide_curve = "meend"
                elif "=" in item:
                    k, v = item.split("=", 1)
                    k = k.strip().lower()
                    v = v.strip()
                    if k == "z":
                        z0, z1 = _parse_range_pair(v, 0.65, 0.02, 1.0)
                    elif k == "y":
                        y0, y1 = _parse_range_pair(v, 0.50, 0.0, 1.0)
                    elif k in ("v", "vib", "andolan"):
                        andolan = max(0.0, min(80.0, float(v)))
                    elif k in ("vhz", "vrate"):
                        andolan_hz = max(0.5, min(14.0, float(v)))
                    elif k in ("g", "glide", "glide_s"):
                        glide = True
                        glide_s = max(0.0, float(v))
                    elif k in ("curve", "glide_curve"):
                        if v.lower() in GLIDE_CURVES:
                            glide_curve = v.lower()
                    elif k in ("bend", "pb", "gamaka"):
                        bend_cents = _parse_bend_list(v)
                    elif k in ("sus", "sustain", "ped"):
                        sustain_val = v.lower() in ("1", "true", "on", "yes", "down")

        # Rest token?
        if pitch_part.lower() in ("~", "-", "rest", "r"):
            events.append(ScoreEvent(pitches=[], beats=beats, glide=False, sustain=sustain_val))
            next_glide = False
            next_slow_glide = False
            continue

        # Chord or single pitch
        if pitch_part.startswith("[") and pitch_part.endswith("]"):
            pitches = [p for p in re.split(r"[\s,]+", pitch_part[1:-1].strip()) if p]
        else:
            pitches = [pitch_part]

        if not events:
            glide = False
        if next_slow_glide and glide_s is None:
            glide_s = -1.0  # Sentinel for slow expressive meend (48% of note duration)
            if glide_curve == "smooth":
                glide_curve = "meend"

        events.append(
            ScoreEvent(
                pitches=pitches,
                beats=beats,
                z_start=z0,
                z_end=z1,
                y_start=y0,
                y_end=y1,
                glide=glide,
                glide_s=glide_s,
                glide_curve=glide_curve,
                andolan_cents=andolan,
                andolan_hz=andolan_hz,
                bend_cents=bend_cents,
                sustain=sustain_val,
            )
        )
        next_glide = True
        next_slow_glide = False

    return events


def _parse_json_event(item: dict[str, Any], is_first: bool) -> ScoreEvent:
    sustain_val = bool(item["sustain"]) if "sustain" in item and item["sustain"] is not None else None
    if "rest" in item:
        return ScoreEvent(pitches=[], beats=max(0.05, float(item["rest"])), glide=False, sustain=sustain_val)
    beats = float(item.get("beats", item.get("duration", item.get("dur", 1.0))))
    if "chord" in item:
        pitches = list(item["chord"])
    elif "pitches" in item:
        pitches = list(item["pitches"])
    elif "pitch" in item or "note" in item or "swara" in item:
        pitches = [item.get("pitch", item.get("note", item.get("swara")))]
    else:
        raise ValueError(f"Score event missing 'pitch', 'chord', or 'rest': {item}")

    z0, z1 = _parse_range_pair(item.get("z", item.get("pressure")), 0.65, 0.02, 1.0)
    y0, y1 = _parse_range_pair(item.get("y", item.get("timbre")), 0.50, 0.0, 1.0)
    glide = bool(item.get("glide", not is_first))
    glide_s = float(item["glide_s"]) if "glide_s" in item and item["glide_s"] is not None else None
    glide_curve = str(item.get("glide_curve", item.get("curve", "smooth"))).lower()
    if glide_curve not in GLIDE_CURVES:
        glide_curve = "smooth"
    andolan = float(item.get("andolan", item.get("vibrato", 8.0)))
    andolan_hz = float(item.get("andolan_hz", item.get("vibrato_hz", 4.7)))
    bend_cents = _parse_bend_list(item.get("bend", item.get("bend_cents", item.get("gamaka"))))
    return ScoreEvent(
        pitches=pitches,
        beats=max(0.05, beats),
        z_start=z0,
        z_end=z1,
        y_start=y0,
        y_end=y1,
        glide=glide,
        glide_s=glide_s,
        glide_curve=glide_curve,
        andolan_cents=max(0.0, min(80.0, andolan)),
        andolan_hz=max(0.5, min(14.0, andolan_hz)),
        bend_cents=bend_cents,
        sustain=sustain_val,
    )


def _parse_json_section(sec: dict[str, Any]) -> ScoreSection:
    raw_notes = sec.get("notes", [])
    if isinstance(raw_notes, str):
        evs = parse_note_string(raw_notes)
    else:
        evs = [_parse_json_event(it, i == 0) for i, it in enumerate(raw_notes)]
    custom_sc = parse_custom_scale(sec["custom_scale"]) if sec.get("custom_scale") else None
    return ScoreSection(
        events=evs,
        instrument=sec.get("instrument", sec.get("preset")),
        scale=sec.get("scale"),
        custom_scale=custom_sc,
        root=sec.get("root", sec.get("root_note")),
        octave=int(sec["octave"]) if "octave" in sec else None,
        octave_span=float(sec["octave_span"]) if "octave_span" in sec else None,
        a4_hz=float(sec["a4_hz"]) if "a4_hz" in sec else None,
        bpm=float(sec["bpm"]) if "bpm" in sec else None,
        tanpura=bool(sec["tanpura"]) if "tanpura" in sec else None,
        tanpura_volume=float(sec["tanpura_volume"]) if "tanpura_volume" in sec else None,
        brightness=float(sec["brightness"]) if "brightness" in sec else None,
        z_sensitivity=float(sec["z_sensitivity"]) if "z_sensitivity" in sec else None,
        attack_ms=float(sec["attack_ms"]) if "attack_ms" in sec else None,
        release_ms=float(sec["release_ms"]) if "release_ms" in sec else None,
        reverb=float(sec["reverb"]) if "reverb" in sec else None,
        reverb_size=float(sec["reverb_size"]) if "reverb_size" in sec else None,
        chorus=float(sec["chorus"]) if "chorus" in sec else None,
        stereo_width=float(sec["stereo_width"]) if "stereo_width" in sec else None,
        rounding_mode=sec.get("rounding_mode"),
        round_rate=float(sec["round_rate"]) if "round_rate" in sec else None,
        release_pitch_lock=bool(sec["release_pitch_lock"]) if "release_pitch_lock" in sec else None,
        release_rounding=float(sec["release_rounding"]) if "release_rounding" in sec else None,
        mono_mode=bool(sec["mono_mode"]) if "mono_mode" in sec else None,
        mono_glide_ms=float(sec["mono_glide_ms"]) if "mono_glide_ms" in sec else None,
        scale_fold=bool(sec["scale_fold"]) if "scale_fold" in sec else None,
        sustain_mode=sec.get("sustain_mode"),
        split_enabled=bool(sec["split_enabled"]) if "split_enabled" in sec else None,
        split_point=float(sec["split_point"]) if "split_point" in sec else None,
        split_octave_offset=int(sec["split_octave_offset"]) if "split_octave_offset" in sec else None,
        split_bass_preset=sec.get("split_bass_preset", sec.get("split_instrument")),
    )


def score_from_json_dict(data: dict[str, Any]) -> ScoreSpec:
    """Build a ScoreSpec from a structured JSON score dictionary (single- or multi-track)."""
    sections: list[ScoreSection] = []
    tracks: list[ScoreTrack] = []

    if "tracks" in data and data["tracks"]:
        for idx, tr in enumerate(data["tracks"]):
            if "sections" in tr:
                t_secs = [_parse_json_section(s) for s in tr["sections"]]
            elif "notes" in tr:
                t_secs = [_parse_json_section(tr)]
            else:
                raise ValueError(f"Track {idx} must contain 'notes' or 'sections'.")
            tracks.append(
                ScoreTrack(
                    sections=t_secs,
                    name=str(tr.get("name", f"Track {idx + 1}")),
                    instrument=tr.get("instrument", tr.get("preset")),
                    octave=int(tr["octave"]) if "octave" in tr else None,
                    gain=float(tr.get("gain", 1.0)),
                    pan=max(-1.0, min(1.0, float(tr.get("pan", 0.0)))),
                    delay_s=max(0.0, float(tr.get("delay_s", 0.0))),
                    tanpura=bool(tr["tanpura"]) if "tanpura" in tr else None,
                    tanpura_volume=float(tr["tanpura_volume"]) if "tanpura_volume" in tr else None,
                )
            )
    elif "sections" in data:
        sections = [_parse_json_section(s) for s in data["sections"]]
    elif "notes" in data:
        # A score written as one line of notes is one section, and its settings are the score's own
        # (read below). Held as that section's, they would outrank the command line's flags.
        sections = [_parse_json_section({"notes": data["notes"]})]
    else:
        raise ValueError("JSON score must contain 'notes', 'sections', or 'tracks'.")

    custom_sc = parse_custom_scale(data["custom_scale"]) if data.get("custom_scale") else None
    oct_span = float(data["octave_span"]) if "octave_span" in data and data["octave_span"] is not None else None

    return ScoreSpec(
        sections=sections,
        tracks=tracks,
        title=str(data.get("title", "Meend Score")),
        sample_rate=int(data.get("sample_rate", 48000)),
        bit_depth=int(data.get("bit_depth", 24)),
        bpm=float(data.get("bpm", 60.0)),
        root=str(data.get("root", data.get("root_note", "C#"))),
        octave=int(data.get("octave", data.get("center_octave", 4))),
        octave_span=oct_span,
        a4_hz=float(data.get("a4_hz", data.get("a4", 440.0))),
        scale=str(data.get("scale", "raga_bihag")),
        custom_scale=custom_sc,
        scale_fold=bool(data.get("scale_fold", False)),
        instrument=str(data.get("instrument", data.get("preset", "bansuri_flute"))),
        tanpura=bool(data.get("tanpura", data.get("drone", True))),
        tanpura_volume=float(data.get("tanpura_volume", data.get("drone_volume", 0.24))),
        brightness=float(data.get("brightness", 0.58)),
        z_sensitivity=float(data.get("z_sensitivity", 1.05)),
        attack_ms=float(data.get("attack_ms", 8.0)),
        release_ms=float(data.get("release_ms", 420.0)),
        reverb=float(data.get("reverb", 0.44)),
        reverb_size=float(data.get("reverb_size", 0.84)),
        chorus=float(data.get("chorus", 0.20)),
        stereo_width=float(data.get("stereo_width", 0.65)),
        rounding_mode=str(data.get("rounding_mode", "unrounded")),
        round_rate=float(data.get("round_rate", 0.50)),
        release_pitch_lock=bool(data.get("release_pitch_lock", True)),
        release_rounding=float(data.get("release_rounding", 0.25)),
        mono_mode=bool(data.get("mono_mode", False)),
        mono_glide_ms=float(data.get("mono_glide_ms", 28.0)),
        sustain_mode=str(data.get("sustain_mode", "sustain")),
        split_enabled=bool(data.get("split_enabled", False)),
        split_point=float(data.get("split_point", 0.35)),
        split_octave_offset=int(data.get("split_octave_offset", -1)),
        split_bass_preset=str(data.get("split_bass_preset", data.get("split_instrument", "celestial_pad"))),
        intro_s=float(data.get("intro_s", 0.60)),
        outro_s=float(data.get("outro_s", 1.40)),
        normalize_dbfs=data.get("normalize_dbfs", -1.0),
    )


def score_from_lesson(lesson_id: str) -> ScoreSpec:
    """Convert any built-in illustrated tutorial lesson into a ScoreSpec."""
    lesson = LESSON_BY_ID.get(lesson_id)
    if lesson is None:
        raise KeyError(f"Unknown lesson '{lesson_id}'. Available: {', '.join(LESSON_BY_ID.keys())}")
    # Only a lesson that changes raga on the way names a scale phrase by phrase. Named on every phrase
    # of every lesson, it would outrank --scale.
    changes_raga = any(p.scale_override for p in lesson.phrases)
    sections: list[ScoreSection] = []
    for idx, phrase in enumerate(lesson.phrases):
        evs: list[ScoreEvent] = []
        for n_i, n in enumerate(phrase.notes):
            evs.append(
                ScoreEvent(
                    pitches=[n.swara],
                    beats=n.duration_s,
                    z_start=n.z,
                    z_end=n.z,
                    y_start=n.y,
                    y_end=n.y,
                    glide=n.glide if n_i > 0 else False,
                    andolan_cents=n.andolan_cents,
                )
            )
        if idx < len(lesson.phrases) - 1:
            evs.append(ScoreEvent(pitches=[], beats=0.65, glide=False))
        own_scale = (phrase.scale_override or lesson.scale) if changes_raga else None
        sections.append(ScoreSection(events=evs, scale=own_scale))

    return ScoreSpec(
        sections=sections,
        title=lesson.title,
        bpm=60.0,
        root=lesson.root_note,
        octave=lesson.center_octave,
        scale=lesson.scale,
        instrument=lesson.preset,
        tanpura=lesson.drone_enabled,
        rounding_mode=lesson.rounding_mode,
        round_rate=lesson.round_rate,
    )


def _eval_glide_curve(t: float, curve: str) -> float:
    u = max(0.0, min(1.0, t))
    if curve == "linear":
        return u
    if curve == "ease_in":
        return u * u * u
    if curve == "ease_out":
        inv = 1.0 - u
        return 1.0 - inv * inv * inv
    if curve == "meend":
        # Expressive vocal meend: lingers briefly on origin note, then sweeps gracefully into destination
        s = u * u * (3.0 - 2.0 * u)
        return math.pow(s, 1.35)
    # Default "smooth": smoothstep
    return u * u * (3.0 - 2.0 * u)


def _eval_bend_curve(points: list[float], u: float) -> float:
    """Cosine-interpolated multi-point pitch-bend contour in cents across normalized time u in [0..1]."""
    if not points:
        return 0.0
    if len(points) == 1:
        return points[0]
    u = max(0.0, min(1.0, u))
    pos = u * (len(points) - 1)
    idx = min(len(points) - 2, int(math.floor(pos)))
    frac = pos - idx
    # Cosine ease between consecutive keyframes for fluid gamaka/pitch-wheel motion
    mu = 0.5 * (1.0 - math.cos(math.pi * frac))
    return points[idx] * (1.0 - mu) + points[idx + 1] * mu


def _render_single_track(
    spec: ScoreSpec,
    sections: list[ScoreSection],
    *,
    track_instrument: Optional[str] = None,
    track_octave: Optional[int] = None,
    track_tanpura: bool = False,
    track_tanpura_volume: float = 0.24,
    delay_s: float = 0.0,
) -> tuple[np.ndarray, int]:
    """Render one voice/section stream through its own isolated NativeMeendSynth + MeendPitchEngine."""
    sr = int(spec.sample_rate)
    ctrl_hz = 200
    ctrl_dt = 1.0 / ctrl_hz
    samps_per_step = int(round(sr / ctrl_hz))

    eff_span = spec.octave_span if spec.octave_span is not None else (4.0 if spec.split_enabled else 8.0)

    cfg = AppConfig(
        sample_rate=sr,
        preset=track_instrument or spec.instrument,
        split_bass_preset=spec.split_bass_preset,
        root_note=spec.root,
        center_octave=max(1, min(7, track_octave if track_octave is not None else spec.octave)),
        octave_span=max(0.5, min(8.0, eff_span)),
        scale=spec.scale,
        scale_fold=spec.scale_fold,
        a4_hz=spec.a4_hz,
        rounding_mode=spec.rounding_mode,
        round_rate=spec.round_rate,
        release_pitch_lock=spec.release_pitch_lock,
        release_rounding=spec.release_rounding,
        mono_mode=spec.mono_mode,
        mono_glide_ms=spec.mono_glide_ms,
        split_enabled=spec.split_enabled,
        split_point=spec.split_point,
        split_octave_offset=spec.split_octave_offset,
        sustain_mode=spec.sustain_mode,
        drone_enabled=track_tanpura,
        drone_volume=track_tanpura_volume,
        brightness=spec.brightness,
        z_sensitivity=spec.z_sensitivity,
        attack_ms=spec.attack_ms,
        release_ms=spec.release_ms,
        reverb_wet=spec.reverb,
        reverb_size=spec.reverb_size,
        chorus_wet=spec.chorus,
        stereo_width=spec.stereo_width,
        edge_margin_x=0.0,
        edge_margin_y=0.0,
    )

    synth = NativeMeendSynth(sr)
    pe = MeendPitchEngine(cfg)
    if spec.custom_scale:
        pe.grid.set_custom_scale(spec.custom_scale)
        pe.grid.sync(cfg)

    chunks: list[np.ndarray] = []
    clock = 10.0
    next_finger_seq = 10
    total_notes = 0

    def _render_samples(n_samples: int) -> None:
        # The engine's output does not depend on how a stretch is split into calls, so each control
        # step is a single call.
        if n_samples > 0:
            chunks.append(synth.render(n_samples))

    def _midi_to_x(midi_val: float) -> float:
        return pe.grid.midi_to_x(midi_val, cfg)

    # Intro Tanpura / ambience swell + optional track entry delay
    lead_in_s = spec.intro_s + max(0.0, delay_s)
    if lead_in_s > 0.01:
        synth.push_state([], cfg)
        _render_samples(int(round(lead_in_s * sr)))
        clock += lead_in_s

    for sec in sections:
        if sec.instrument and sec.instrument in INSTRUMENT_BY_KEY:
            cfg.preset = sec.instrument
        if sec.scale and sec.scale in SCALES:
            cfg.scale = sec.scale
        if sec.custom_scale is not None:
            pe.grid.set_custom_scale(sec.custom_scale)
        if sec.root and sec.root in NOTE_NAMES:
            cfg.root_note = sec.root
        if sec.octave is not None:
            cfg.center_octave = max(1, min(7, sec.octave))
        if sec.octave_span is not None:
            cfg.octave_span = max(0.5, min(8.0, sec.octave_span))
        if sec.a4_hz is not None:
            cfg.a4_hz = max(400.0, min(480.0, sec.a4_hz))
        if sec.tanpura is not None:
            cfg.drone_enabled = sec.tanpura
        if sec.tanpura_volume is not None:
            cfg.drone_volume = sec.tanpura_volume
        if sec.brightness is not None:
            cfg.brightness = sec.brightness
        if sec.z_sensitivity is not None:
            cfg.z_sensitivity = sec.z_sensitivity
        if sec.attack_ms is not None:
            cfg.attack_ms = sec.attack_ms
        if sec.release_ms is not None:
            cfg.release_ms = sec.release_ms
        if sec.reverb is not None:
            cfg.reverb_wet = sec.reverb
        if sec.reverb_size is not None:
            cfg.reverb_size = sec.reverb_size
        if sec.chorus is not None:
            cfg.chorus_wet = sec.chorus
        if sec.stereo_width is not None:
            cfg.stereo_width = sec.stereo_width
        if sec.rounding_mode is not None:
            cfg.rounding_mode = sec.rounding_mode
        if sec.round_rate is not None:
            cfg.round_rate = sec.round_rate
        if sec.release_pitch_lock is not None:
            cfg.release_pitch_lock = sec.release_pitch_lock
        if sec.release_rounding is not None:
            cfg.release_rounding = sec.release_rounding
        if sec.mono_mode is not None:
            cfg.mono_mode = sec.mono_mode
        if sec.mono_glide_ms is not None:
            cfg.mono_glide_ms = sec.mono_glide_ms
        if sec.scale_fold is not None:
            cfg.scale_fold = sec.scale_fold
        if sec.sustain_mode is not None:
            cfg.sustain_mode = sec.sustain_mode
        if sec.split_enabled is not None:
            cfg.split_enabled = sec.split_enabled
        if sec.split_point is not None:
            cfg.split_point = sec.split_point
        if sec.split_octave_offset is not None:
            cfg.split_octave_offset = sec.split_octave_offset
        if sec.split_bass_preset is not None and sec.split_bass_preset in INSTRUMENT_BY_KEY:
            cfg.split_bass_preset = sec.split_bass_preset

        pe.grid.sync(cfg)

        sec_bpm = sec.bpm if sec.bpm is not None else spec.bpm
        sec_per_beat = 60.0 / max(10.0, sec_bpm)
        sa_midi = cfg.center_midi

        prev_midis: list[float] = []
        prev_z: float = 0.0
        prev_y: float = 0.5
        active_fids: list[int] = []

        for ev in sec.events:
            if ev.sustain is not None:
                pe.set_sustain(ev.sustain)

            dur_s = max(0.04, ev.beats * sec_per_beat)
            n_steps = max(1, int(round(dur_s / ctrl_dt)))

            if not ev.pitches:
                prev_midis = []
                active_fids = []
                for _ in range(n_steps):
                    clock += ctrl_dt
                    voices = pe.process_frame([], now=clock)
                    synth.push_state(voices, cfg)
                    _render_samples(samps_per_step)
                continue

            target_midis = [
                parse_pitch_to_midi(p, sa_midi=sa_midi, scale_key=cfg.scale, a4_hz=cfg.a4_hz)
                for p in ev.pitches
            ]
            total_notes += len(target_midis)

            can_glide = bool(ev.glide and len(prev_midis) == len(target_midis) and len(active_fids) == len(target_midis))
            if not can_glide:
                if active_fids:
                    for _ in range(2):
                        clock += ctrl_dt
                        voices = pe.process_frame([], now=clock)
                        synth.push_state(voices, cfg)
                        _render_samples(samps_per_step)
                active_fids = []
                for _ in target_midis:
                    next_finger_seq += 1
                    active_fids.append(next_finger_seq)
                start_midis = target_midis
                glide_dur = 0.0
            else:
                start_midis = prev_midis
                if ev.glide_s is None:
                    glide_dur = min(0.24, dur_s * 0.34)
                elif ev.glide_s < 0:
                    glide_dur = min(0.55, dur_s * 0.48)
                else:
                    glide_dur = min(dur_s * 0.85, ev.glide_s)

            for step in range(n_steps):
                t_local = step * ctrl_dt
                u_note = t_local / max(1e-4, dur_s)
                if glide_dur > 1e-4 and t_local < glide_dur:
                    ug = _eval_glide_curve(t_local / glide_dur, ev.glide_curve)
                else:
                    ug = 1.0

                z_val = ev.z_start + (ev.z_end - ev.z_start) * u_note
                y_val = ev.y_start + (ev.y_end - ev.y_start) * u_note
                if not can_glide and t_local < 0.035:
                    z_val *= max(0.35, t_local / 0.035)
                if can_glide and ug < 1.0:
                    y_val = prev_y + (ev.y_start - prev_y) * ug
                    z_val = prev_z + (ev.z_start - prev_z) * ug

                bend_semi = (_eval_bend_curve(ev.bend_cents, u_note) / 100.0) if ev.bend_cents else 0.0

                touches: list[RawTouch] = []
                for fid, m0, m1 in zip(active_fids, start_midis, target_midis):
                    m = m0 + (m1 - m0) * ug + bend_semi
                    if ug >= 0.99 and ev.andolan_cents > 0.2:
                        vib_env = min(1.0, (t_local - glide_dur) / 0.12)
                        m += (ev.andolan_cents / 100.0) * vib_env * math.sin(2.0 * math.pi * ev.andolan_hz * t_local)
                    touches.append(
                        RawTouch(
                            finger_id=fid,
                            state=3 if (not can_glide and step == 0) else 4,
                            x=_midi_to_x(m),
                            y=y_val,
                            z_raw=z_val,
                            timestamp=clock,
                            direct_z=True,
                        )
                    )

                clock += ctrl_dt
                voices = pe.process_frame(touches, now=clock)
                synth.push_state(voices, cfg)
                _render_samples(samps_per_step)

            prev_midis = target_midis
            prev_z = ev.z_end
            prev_y = ev.y_end

    # Release sustain pedal and fingers, then capture concert-hall + Tanpura tail
    pe.set_sustain(False)
    outro_steps = max(1, int(round(max(0.2, spec.outro_s) / ctrl_dt)))
    init_drone_vol = cfg.drone_volume
    for s_i in range(outro_steps):
        clock += ctrl_dt
        rem_s = (outro_steps - s_i) * ctrl_dt
        if cfg.drone_enabled and rem_s < 0.55:
            cfg.drone_volume = init_drone_vol * max(0.0, rem_s / 0.55)
        voices = pe.process_frame([], now=clock)
        synth.push_state(voices, cfg)
        _render_samples(samps_per_step)

    synth.close()
    return np.concatenate(chunks, axis=0), total_notes


TANPURA_BED_BLOCK = 64   # the bed's closing fade steps its level once per block of this many frames
TANPURA_BED_FADE_S = 0.55


def _tanpura_bed_steady_frames(n_frames: int, fade_samps: int) -> int:
    """Frames of the bed that come before the first block starting inside its closing fade."""
    if n_frames < fade_samps:
        return 0
    return min(n_frames, ((n_frames - fade_samps) // TANPURA_BED_BLOCK + 1) * TANPURA_BED_BLOCK)


def _render_tanpura_bed(spec: ScoreSpec, n_frames: int) -> np.ndarray:
    """Render the centred tanpura bed for a multi-track score: steady, then faded out at the very end."""
    sr = int(spec.sample_rate)
    drone_cfg = AppConfig(
        sample_rate=sr,
        preset=spec.instrument,
        root_note=spec.root,
        center_octave=max(1, min(7, spec.octave)),
        a4_hz=spec.a4_hz,
        drone_enabled=True,
        drone_volume=spec.tanpura_volume,
        reverb_wet=spec.reverb,
        reverb_size=spec.reverb_size,
        chorus_wet=spec.chorus,
        stereo_width=spec.stereo_width,
    )
    bed = np.empty((n_frames, 2), dtype=np.float32)
    fade_samps = int(TANPURA_BED_FADE_S * sr)
    drone_synth = NativeMeendSynth(sr)
    drone_synth.push_state([], drone_cfg)

    # Nothing changes until the first block that starts inside the fade, so everything before it is
    # one native call.
    pos = _tanpura_bed_steady_frames(n_frames, fade_samps)
    if pos > 0:
        drone_synth.render_into(bed[:pos])

    while pos < n_frames:
        blk = min(TANPURA_BED_BLOCK, n_frames - pos)
        rem = n_frames - pos
        if rem < fade_samps:
            drone_cfg.drone_volume = spec.tanpura_volume * max(0.0, rem / float(fade_samps))
        drone_synth.push_state([], drone_cfg)
        drone_synth.render_into(bed[pos : pos + blk])
        pos += blk
    drone_synth.close()
    return bed


def render_score(spec: ScoreSpec, out_path: Path, play: bool = False, output_device: Optional[int] = None) -> dict[str, Any]:
    """Render a single- or multi-track ScoreSpec through Meend's C++17 DSP engine into a studio stereo WAV."""
    if spec.instrument not in INSTRUMENT_BY_KEY:
        raise ValueError(f"Unknown instrument '{spec.instrument}'. Available: {', '.join(INSTRUMENT_BY_KEY.keys())}")
    if spec.split_bass_preset not in INSTRUMENT_BY_KEY:
        raise ValueError(f"Unknown split_bass_preset '{spec.split_bass_preset}'.")
    if spec.scale not in SCALES:
        raise ValueError(f"Unknown scale '{spec.scale}'. Available: {', '.join(SCALES.keys())}")
    if spec.root not in NOTE_NAMES:
        raise ValueError(f"Unknown root note '{spec.root}'. Choose from: {', '.join(NOTE_NAMES)}")
    if spec.rounding_mode not in ROUNDING_MODES:
        raise ValueError(f"Unknown rounding_mode '{spec.rounding_mode}'.")
    if spec.sample_rate not in (44100, 48000, 88200, 96000):
        raise ValueError(f"Unsupported sample_rate={spec.sample_rate}; choose 44100, 48000, 88200, or 96000.")
    if spec.bit_depth not in (16, 24, 32):
        raise ValueError(f"Unsupported bit_depth={spec.bit_depth}; choose 16, 24, or 32.")

    sr = int(spec.sample_rate)
    total_notes = 0
    track_count = 1

    if spec.tracks:
        track_count = len(spec.tracks)
        rendered_tracks: list[tuple[np.ndarray, float, float]] = []
        any_explicit_tanpura = any(tr.tanpura is True for tr in spec.tracks)

        def _render_track(tr: ScoreTrack) -> tuple[np.ndarray, int]:
            use_tanp = bool(tr.tanpura is True and spec.tanpura)
            tanp_vol = tr.tanpura_volume if tr.tanpura_volume is not None else spec.tanpura_volume
            return _render_single_track(
                spec,
                tr.sections,
                track_instrument=tr.instrument,
                track_octave=tr.octave,
                track_tanpura=use_tanp,
                track_tanpura_volume=tanp_vol,
                delay_s=tr.delay_s,
            )

        # Each track has its own engine and pitch engine, and the native render releases the GIL, so
        # tracks render side by side. They are mixed in score order afterwards, as before.
        workers = min(len(spec.tracks), os.cpu_count() or 1)
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="meend-track") as pool:
                track_results = list(pool.map(_render_track, spec.tracks))
        else:
            track_results = [_render_track(tr) for tr in spec.tracks]
        for tr, (arr, n_notes) in zip(spec.tracks, track_results):
            total_notes += n_notes
            rendered_tracks.append((arr, tr.gain, tr.pan))

        max_len = max(len(a) for a, _, _ in rendered_tracks)
        mix = np.zeros((max_len, 2), dtype=np.float64)
        for arr, gain, pan in rendered_tracks:
            # Equal-power stereo pan placement
            angle = (pan * 0.5 + 0.5) * (math.pi * 0.5)
            l_gain = gain * math.cos(angle) * math.sqrt(2.0)
            r_gain = gain * math.sin(angle) * math.sqrt(2.0)
            n = len(arr)
            mix[:n, 0] += arr[:, 0].astype(np.float64) * l_gain
            mix[:n, 1] += arr[:, 1].astype(np.float64) * r_gain

        # Dedicated centered full-length Tanpura bed so it spans every track and never cuts off early!
        if spec.tanpura and not any_explicit_tanpura:
            mix += _render_tanpura_bed(spec, max_len)

        audio = mix.astype(np.float32)
    else:
        audio, total_notes = _render_single_track(
            spec,
            spec.sections,
            track_tanpura=spec.tanpura,
            track_tanpura_volume=spec.tanpura_volume,
        )

    # Gentle 15 ms fade-in / 40 ms fade-out safety edge
    fade_in = min(len(audio), int(0.015 * sr))
    fade_out = min(len(audio), int(0.040 * sr))
    if fade_in > 1:
        audio[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)[:, None]
    if fade_out > 1:
        audio[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)[:, None]

    # Transparent peak mastering normalization (default -1.0 dBFS)
    peak = float(np.max(np.abs(audio)))
    if spec.normalize_dbfs is not None and peak > 1e-6:
        target_lin = 10.0 ** (float(spec.normalize_dbfs) / 20.0)
        gain = min(8.0, target_lin / peak)
        audio = np.clip(audio * gain, -0.999, 0.999)

    final_peak = float(np.max(np.abs(audio)))
    final_rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    peak_db = 20.0 * math.log10(max(1e-9, final_peak))
    rms_db = 20.0 * math.log10(max(1e-9, final_rms))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_stereo_wav(out_path, audio, sample_rate=sr, bit_depth=spec.bit_depth, dither=True)

    if play:
        play_audio_array(audio, sr, device=output_device)

    return {
        "ok": True,
        "path": str(out_path.resolve()),
        "title": spec.title,
        "duration_s": round(len(audio) / float(sr), 3),
        "sample_rate": sr,
        "bit_depth": spec.bit_depth,
        "channels": 2,
        "tracks": track_count,
        "tanpura": spec.tanpura,
        "instrument": spec.instrument,
        "scale": spec.scale,
        "root": spec.root,
        "octave": spec.octave,
        "a4_hz": spec.a4_hz,
        "notes_rendered": total_notes,
        "peak_dbfs": round(peak_db, 2),
        "rms_dbfs": round(rms_db, 2),
        "size_bytes": out_path.stat().st_size,
    }


def play_audio_array(audio: np.ndarray, sample_rate: int, device: Optional[int] = None) -> None:
    """Play a float32 stereo array directly through macOS CoreAudio speakers."""
    import sounddevice as sd

    sd.play(audio, samplerate=int(sample_rate), device=device, blocking=True)


def load_score_file(path: Path) -> ScoreSpec:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return score_from_json_dict(raw)
