"""Illustrated guided tutorial library, pitch-matching tracker, and live 100 Hz demo player."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from .config import AppConfig, midi_to_hz, midi_to_name
from .pitch_engine import ScaleGrid, VoiceOutput

# Exact 22-Shruti Just Intonation offsets (semitones relative to Sa = 0)
_SWARA_OFFSETS: dict[str, float] = {
    "Pa_":  12.0 * math.log2(3 / 4),
    "Dha_": 12.0 * math.log2(5 / 6),
    "Ni_":  12.0 * math.log2(15 / 16),
    "Sa":   0.0,
    "re":   12.0 * math.log2(16 / 15),   # Komal Re
    "Re":   12.0 * math.log2(9 / 8),     # Shuddha Re
    "ga":   12.0 * math.log2(6 / 5),     # Komal Ga
    "Ga":   12.0 * math.log2(5 / 4),     # Shuddha / Antara Ga
    "Ma":   12.0 * math.log2(4 / 3),     # Shuddha Ma
    "Ma#":  12.0 * math.log2(45 / 32),   # Tivra / Prati Ma
    "Pa":   12.0 * math.log2(3 / 2),     # Pa
    "dha":  12.0 * math.log2(8 / 5),     # Komal Dha
    "Dha":  12.0 * math.log2(5 / 3),     # Shuddha Dha
    "DhaK": 12.0 * math.log2(27 / 16),   # Kalyan Shuddha Dha
    "ni":   12.0 * math.log2(9 / 5),     # Komal Ni
    "Ni":   12.0 * math.log2(15 / 8),    # Shuddha / Kakali Ni
    "Sa'":  12.0,
    "Re'":  12.0 + 12.0 * math.log2(9 / 8),
    "Ga'":  12.0 + 12.0 * math.log2(5 / 4),
}


@dataclass(frozen=True)
class TutorialNote:
    """Single target beacon along an illustrated continuous-pitch phrase."""

    swara: str             # Key in _SWARA_OFFSETS (e.g. "Ga", "Ma#", "Ni_")
    label: str             # Short swara badge shown on beacon (e.g. "Ga", "Ma′", "Ṇi")
    lyric: str = ""        # Optional song syllable / coaching cue beneath beacon
    y: float = 0.48        # Suggested timbre Y [0..1]
    z: float = 0.62        # Suggested pressure Z [0..1]
    duration_s: float = 0.72  # Demo hold + glide timing in seconds
    glide: bool = True     # True = unbroken continuous meend from previous note
    andolan_cents: float = 8.0  # Gentle micro-vibrato during demo hold


@dataclass(frozen=True)
class TutorialPhrase:
    """One illustrated melodic phrase inside a tutorial lesson."""

    id: str
    title: str
    subtitle: str
    tip: str
    notes: tuple[TutorialNote, ...]
    scale_override: Optional[str] = None  # Optional ragamalika raga switch for this phrase


@dataclass(frozen=True)
class TutorialLesson:
    """Complete interactive guided tutorial for a song, raga, or technique."""

    id: str
    title: str
    artist_or_tradition: str
    difficulty: str        # "Beginner" | "Intermediate" | "Expressive"
    summary: str
    scale: str
    root_note: str
    center_octave: int
    octave_span: float
    preset: str
    rounding_mode: str = "continuous"
    round_rate: float = 0.58
    scale_fold: bool = False
    mono_mode: bool = True
    drone_enabled: bool = True
    phrases: tuple[TutorialPhrase, ...] = field(default_factory=tuple)


# =============================================================================
# CURATED ILLUSTRATED TUTORIAL LIBRARY
# =============================================================================
TUTORIAL_LESSONS: tuple[TutorialLesson, ...] = (
    TutorialLesson(
        id="bhaja_govindam",
        title="Bhaja Govindam",
        artist_or_tradition="M.S. Subbulakshmi · Yamuna Kalyani & Mohanam Ragamalika",
        difficulty="Beginner",
        summary=(
            "Learn Adi Shankaracharya's timeless devotional refrain as rendered in "
            "M.S. Subbulakshmi's iconic Ragamalika — flowing across Yamuna Kalyani's "
            "gentle Prati Ma′ glides into sunlit Raga Mohanam."
        ),
        scale="raga_yamuna_kalyani",
        root_note="G",
        center_octave=4,
        octave_span=2.0,
        preset="bansuri_flute",
        rounding_mode="continuous",
        round_rate=0.60,
        scale_fold=False,
        mono_mode=True,
        drone_enabled=True,
        phrases=(
            TutorialPhrase(
                id="bg_1",
                title="Bhaja Govindam, Bhaja Govindam",
                subtitle="Opening Refrain · Raga Yamuna Kalyani",
                tip=(
                    "Keep one fingertip resting on the trackpad and glide softly through "
                    "Pa → Ma′ → Ga → Re → Sa without lifting — let Z swell gently on 'Go-vin-dam'."
                ),
                notes=(
                    TutorialNote("Sa",  "Sa",  "Bha-", 0.36, 0.52, 0.55, glide=False, andolan_cents=4.0),
                    TutorialNote("Re",  "Re",  "ja",   0.42, 0.56, 0.50, glide=True,  andolan_cents=4.0),
                    TutorialNote("Ga",  "Ga",  "Go-",  0.50, 0.66, 0.72, glide=True,  andolan_cents=10.0),
                    TutorialNote("Pa",  "Pa",  "vin-", 0.60, 0.72, 0.78, glide=True,  andolan_cents=12.0),
                    TutorialNote("Ma#", "Ma′", "dam",  0.54, 0.64, 0.68, glide=True,  andolan_cents=8.0),
                    TutorialNote("Ga",  "Ga",  "Bha-", 0.46, 0.58, 0.58, glide=True,  andolan_cents=8.0),
                    TutorialNote("Re",  "Re",  "ja",   0.40, 0.54, 0.52, glide=True,  andolan_cents=6.0),
                    TutorialNote("Sa",  "Sa",  "Go…",  0.34, 0.58, 0.95, glide=True,  andolan_cents=6.0),
                ),
            ),
            TutorialPhrase(
                id="bg_2",
                title="Govindam Bhaja Moodhamate",
                subtitle="Mandra Ṇi Dip & Resolution · Yamuna Kalyani",
                tip=(
                    "Dip gently left to lower Ṇi, rise cleanly into Ga–Pa, then descend "
                    "through Shuddha Ma and Re to settle peacefully on Sa."
                ),
                notes=(
                    TutorialNote("Ni_", "Ṇi",  "Go-",   0.32, 0.48, 0.58, glide=False, andolan_cents=4.0),
                    TutorialNote("Sa",  "Sa",  "vin-",  0.40, 0.58, 0.62, glide=True,  andolan_cents=6.0),
                    TutorialNote("Ga",  "Ga",  "dam",   0.52, 0.68, 0.72, glide=True,  andolan_cents=10.0),
                    TutorialNote("Pa",  "Pa",  "Bha-",  0.60, 0.72, 0.62, glide=True,  andolan_cents=8.0),
                    TutorialNote("Ma",  "Ma",  "ja",    0.52, 0.64, 0.58, glide=True,  andolan_cents=8.0),
                    TutorialNote("Ga",  "Ga",  "Moo-",  0.46, 0.62, 0.64, glide=True,  andolan_cents=10.0),
                    TutorialNote("Re",  "Re",  "dha-",  0.40, 0.56, 0.56, glide=True,  andolan_cents=6.0),
                    TutorialNote("Sa",  "Sa",  "mate",  0.34, 0.54, 1.00, glide=True,  andolan_cents=6.0),
                ),
            ),
            TutorialPhrase(
                id="bg_3",
                title="Samprapte Sannihite Kale",
                subtitle="Verse 1a · Soaring Upper Octave (Pa → Dha → Ṡa′)",
                tip=(
                    "Move slightly upward in Y as you climb to Tar Ṡa′ for a radiant open tone, "
                    "then ease Z pressure softly as you float back down to Ga."
                ),
                notes=(
                    TutorialNote("Ga",  "Ga",  "Sam-", 0.46, 0.58, 0.56, glide=False, andolan_cents=6.0),
                    TutorialNote("Ma#", "Ma′", "prap-",0.54, 0.64, 0.56, glide=True,  andolan_cents=6.0),
                    TutorialNote("Pa",  "Pa",  "te",   0.60, 0.70, 0.68, glide=True,  andolan_cents=10.0),
                    TutorialNote("Dha", "Dha", "San-", 0.68, 0.74, 0.62, glide=True,  andolan_cents=10.0),
                    TutorialNote("Sa'", "Ṡa′", "ni-",  0.76, 0.80, 0.86, glide=True,  andolan_cents=12.0),
                    TutorialNote("Dha", "Dha", "hi-",  0.66, 0.70, 0.56, glide=True,  andolan_cents=8.0),
                    TutorialNote("Pa",  "Pa",  "te",   0.58, 0.66, 0.64, glide=True,  andolan_cents=8.0),
                    TutorialNote("Ma#", "Ma′", "Kaa-", 0.50, 0.60, 0.60, glide=True,  andolan_cents=8.0),
                    TutorialNote("Ga",  "Ga",  "le",   0.44, 0.58, 0.92, glide=True,  andolan_cents=10.0),
                ),
            ),
            TutorialPhrase(
                id="bg_4",
                title="Nahi Nahi Rakshati Dukrinkarane",
                subtitle="Verse 1b · Flowing Descent Back to Sa",
                tip=(
                    "Let the melody cascade naturally through Ga → Ma′ → Pa → Ma′ → Ga → Re → Sa "
                    "in one unbroken breath before returning to the refrain."
                ),
                notes=(
                    TutorialNote("Sa",  "Sa",  "Na-",  0.40, 0.54, 0.48, glide=False, andolan_cents=4.0),
                    TutorialNote("Ga",  "Ga",  "hi",   0.48, 0.62, 0.48, glide=True,  andolan_cents=6.0),
                    TutorialNote("Ga",  "Ga",  "Na-",  0.52, 0.66, 0.52, glide=True,  andolan_cents=8.0),
                    TutorialNote("Ma#", "Ma′", "hi",   0.58, 0.68, 0.52, glide=True,  andolan_cents=6.0),
                    TutorialNote("Pa",  "Pa",  "Rak-", 0.64, 0.74, 0.64, glide=True,  andolan_cents=10.0),
                    TutorialNote("Ma#", "Ma′", "sha-", 0.56, 0.66, 0.54, glide=True,  andolan_cents=6.0),
                    TutorialNote("Ga",  "Ga",  "ti",   0.48, 0.62, 0.58, glide=True,  andolan_cents=8.0),
                    TutorialNote("Re",  "Re",  "Duk-", 0.42, 0.56, 0.54, glide=True,  andolan_cents=6.0),
                    TutorialNote("Ga",  "Ga",  "rin-", 0.46, 0.58, 0.52, glide=True,  andolan_cents=8.0),
                    TutorialNote("Re",  "Re",  "ka-",  0.38, 0.52, 0.50, glide=True,  andolan_cents=4.0),
                    TutorialNote("Sa",  "Sa",  "rane", 0.34, 0.56, 0.96, glide=True,  andolan_cents=6.0),
                ),
            ),
            TutorialPhrase(
                id="bg_5",
                title="Bhaja Govindam · Refrain Reprise",
                subtitle="Chorus Return · Luminous Devotional Cadence",
                tip=(
                    "Bring back the opening refrain with slightly warmer pressure on Pa and Ga, "
                    "resolving softly onto Sa as the Tanpura shimmers underneath."
                ),
                notes=(
                    TutorialNote("Sa",  "Sa",  "Bha-", 0.38, 0.54, 0.52, glide=False, andolan_cents=4.0),
                    TutorialNote("Ga",  "Ga",  "ja",   0.50, 0.64, 0.54, glide=True,  andolan_cents=8.0),
                    TutorialNote("Pa",  "Pa",  "Go-",  0.62, 0.74, 0.74, glide=True,  andolan_cents=12.0),
                    TutorialNote("Ma#", "Ma′", "vin-", 0.54, 0.66, 0.62, glide=True,  andolan_cents=8.0),
                    TutorialNote("Ga",  "Ga",  "dam",  0.48, 0.62, 0.64, glide=True,  andolan_cents=10.0),
                    TutorialNote("Ma",  "Ma",  "Bha-", 0.52, 0.64, 0.54, glide=True,  andolan_cents=6.0),
                    TutorialNote("Ga",  "Ga",  "ja",   0.46, 0.58, 0.54, glide=True,  andolan_cents=8.0),
                    TutorialNote("Re",  "Re",  "Moo-", 0.40, 0.54, 0.52, glide=True,  andolan_cents=6.0),
                    TutorialNote("Sa",  "Sa",  "dha-", 0.36, 0.52, 0.54, glide=True,  andolan_cents=6.0),
                    TutorialNote("Ni_", "Ṇi",  "ma-",  0.30, 0.46, 0.52, glide=True,  andolan_cents=4.0),
                    TutorialNote("Sa",  "Sa",  "te",   0.36, 0.58, 1.05, glide=True,  andolan_cents=8.0),
                ),
            ),
            TutorialPhrase(
                id="bg_6",
                title="Geyam Gita Nama Sahasram",
                subtitle="Ragamalika Shift · Raga Mohanam (Pentatonic)",
                tip=(
                    "Raga Mohanam skips Ma and Ni completely — watch the grid morph into pure "
                    "pentatonic swaras across Sa, Re, Ga, Pa, and Dha."
                ),
                scale_override="pentatonic_major",
                notes=(
                    TutorialNote("Sa",  "Sa",  "Ge-",  0.40, 0.56, 0.58, glide=False, andolan_cents=6.0),
                    TutorialNote("Re",  "Re",  "yam",  0.46, 0.60, 0.54, glide=True,  andolan_cents=6.0),
                    TutorialNote("Ga",  "Ga",  "Gi-",  0.54, 0.68, 0.66, glide=True,  andolan_cents=10.0),
                    TutorialNote("Pa",  "Pa",  "taa",  0.64, 0.74, 0.74, glide=True,  andolan_cents=10.0),
                    TutorialNote("Dha", "Dha", "Naa-", 0.70, 0.76, 0.68, glide=True,  andolan_cents=10.0),
                    TutorialNote("Pa",  "Pa",  "ma",   0.62, 0.68, 0.58, glide=True,  andolan_cents=8.0),
                    TutorialNote("Ga",  "Ga",  "Sa-",  0.52, 0.62, 0.56, glide=True,  andolan_cents=8.0),
                    TutorialNote("Re",  "Re",  "ha-",  0.44, 0.56, 0.52, glide=True,  andolan_cents=6.0),
                    TutorialNote("Sa",  "Sa",  "sram", 0.36, 0.54, 1.05, glide=True,  andolan_cents=8.0),
                ),
            ),
        ),
    ),
    TutorialLesson(
        id="raga_bihag",
        title="Raga Bihag — Night Alap",
        artist_or_tradition="Hindustani Classical · Bilawal–Kalyan (22-Shruti JI)",
        difficulty="Beginner",
        summary=(
            "Master Bihag's romantic signature: skipping Re on the ascent to bloom directly "
            "into pure Vadi Ga (5/4), then gliding off Pa through shimmering Tivra Ma′."
        ),
        scale="raga_bihag",
        root_note="C#",
        center_octave=4,
        octave_span=2.5,
        preset="bansuri_flute",
        rounding_mode="continuous",
        round_rate=0.52,
        scale_fold=False,
        mono_mode=True,
        drone_enabled=True,
        phrases=(
            TutorialPhrase(
                id="bihag_1",
                title="Aroha Entry · Ṇi → Sa → Ga → Ma → Pa",
                subtitle="Skip Re completely while ascending",
                tip=(
                    "Glide straight from Sa to Vadi Ga (skipping Re!) and hold gently — "
                    "hear how the 5/4 Just third rings beatless against the Tanpura."
                ),
                notes=(
                    TutorialNote("Ni_", "Ṇi", "Ṇi", 0.34, 0.48, 0.66, glide=False, andolan_cents=6.0),
                    TutorialNote("Sa",  "Sa", "Sa", 0.42, 0.58, 0.78, glide=True,  andolan_cents=8.0),
                    TutorialNote("Ga",  "Ga", "Ga (Vadi)", 0.52, 0.68, 0.98, glide=True, andolan_cents=14.0),
                    TutorialNote("Ma",  "Ma", "Ma", 0.58, 0.66, 0.68, glide=True,  andolan_cents=8.0),
                    TutorialNote("Pa",  "Pa", "Pa", 0.64, 0.72, 0.95, glide=True,  andolan_cents=12.0),
                ),
            ),
            TutorialPhrase(
                id="bihag_2",
                title="Bihag Pakad · Pa → Ma′ → Ga → Ma → Ga → Re → Sa",
                subtitle="The unmistakable Tivra Ma′ grace glide",
                tip=(
                    "Kiss Tivra Ma′ softly off Pa, then slide directly down into Ga → Ma → Ga "
                    "before touching Re lightly on the way home to Sa."
                ),
                notes=(
                    TutorialNote("Pa",  "Pa",  "Pa",   0.62, 0.70, 0.74, glide=False, andolan_cents=10.0),
                    TutorialNote("Ma#", "Ma′", "Ma′",  0.56, 0.64, 0.58, glide=True,  andolan_cents=8.0),
                    TutorialNote("Ga",  "Ga",  "Ga",   0.50, 0.66, 0.74, glide=True,  andolan_cents=12.0),
                    TutorialNote("Ma",  "Ma",  "Ma",   0.54, 0.64, 0.60, glide=True,  andolan_cents=6.0),
                    TutorialNote("Ga",  "Ga",  "Ga",   0.46, 0.60, 0.70, glide=True,  andolan_cents=12.0),
                    TutorialNote("Re",  "Re",  "Re",   0.38, 0.50, 0.56, glide=True,  andolan_cents=4.0),
                    TutorialNote("Sa",  "Sa",  "Sa",   0.34, 0.54, 1.00, glide=True,  andolan_cents=8.0),
                ),
            ),
            TutorialPhrase(
                id="bihag_3",
                title="Tar Saptak Soar · Ga → Pa → Ni → Ṡa′ → Dha → Pa → Ga",
                subtitle="Skip Dha rising to Samvadi Ni, include Dha descending",
                tip=(
                    "Leap smoothly from Pa straight to Samvadi Ni, swell Z into Tar Ṡa′, "
                    "then trace the graceful descent through Dha, Pa, Ma′, and Ga."
                ),
                notes=(
                    TutorialNote("Ga",  "Ga",  "Ga",  0.48, 0.60, 0.62, glide=False, andolan_cents=8.0),
                    TutorialNote("Pa",  "Pa",  "Pa",  0.58, 0.70, 0.68, glide=True,  andolan_cents=8.0),
                    TutorialNote("Ni",  "Ni",  "Ni (Samvadi)", 0.70, 0.76, 0.80, glide=True, andolan_cents=14.0),
                    TutorialNote("Sa'", "Ṡa′", "Ṡa′", 0.78, 0.82, 0.96, glide=True,  andolan_cents=14.0),
                    TutorialNote("Ni",  "Ni",  "Ni",  0.68, 0.70, 0.56, glide=True,  andolan_cents=8.0),
                    TutorialNote("Dha", "Dha", "Dha", 0.60, 0.64, 0.58, glide=True,  andolan_cents=6.0),
                    TutorialNote("Pa",  "Pa",  "Pa",  0.56, 0.66, 0.68, glide=True,  andolan_cents=8.0),
                    TutorialNote("Ma#", "Ma′", "Ma′", 0.50, 0.60, 0.56, glide=True,  andolan_cents=6.0),
                    TutorialNote("Ga",  "Ga",  "Ga",  0.44, 0.58, 0.94, glide=True,  andolan_cents=12.0),
                ),
            ),
        ),
    ),
    TutorialLesson(
        id="raga_yaman",
        title="Raga Yaman — Evening Alap",
        artist_or_tradition="Hindustani Classical · Kalyan Thaat (Sarangi / Cello)",
        difficulty="Beginner",
        summary=(
            "Experience the serene twilight glow of Raga Yaman on bowed strings — "
            "entering from Mandra Ṇi directly into Re and blooming across Tivra Ma′."
        ),
        scale="raga_yaman",
        root_note="C#",
        center_octave=4,
        octave_span=2.0,
        preset="bowed_cello",
        rounding_mode="continuous",
        round_rate=0.55,
        scale_fold=False,
        mono_mode=True,
        drone_enabled=True,
        phrases=(
            TutorialPhrase(
                id="yam_1",
                title="Yaman Entry · Ṇi → Re → Ga → Ma′ → Pa",
                subtitle="Classic twilight ascent skipping Sa on entry",
                tip=(
                    "Start soft (*flautando*) on lower Ṇi, swell bow pressure Z as you glide "
                    "through Re and Vadi Ga into the radiant Tivra Ma′ and Pa."
                ),
                notes=(
                    TutorialNote("Ni_", "Ṇi",  "Ṇi",  0.25, 0.42, 0.72, glide=False, andolan_cents=6.0),
                    TutorialNote("Re",  "Re",  "Re",  0.38, 0.58, 0.72, glide=True,  andolan_cents=8.0),
                    TutorialNote("Ga",  "Ga",  "Ga",  0.50, 0.68, 0.88, glide=True,  andolan_cents=14.0),
                    TutorialNote("Ma#", "Ma′", "Ma′", 0.60, 0.72, 0.72, glide=True,  andolan_cents=10.0),
                    TutorialNote("Pa",  "Pa",  "Pa",  0.70, 0.78, 0.96, glide=True,  andolan_cents=14.0),
                ),
            ),
            TutorialPhrase(
                id="yam_2",
                title="Kalyan Descent · Pa → Ma′ → Ga → Re → Sa",
                subtitle="Warm bow release back to sul tasto",
                tip=(
                    "Draw your finger smoothly down-left (both X and Y!) from bright Pa "
                    "back into velvety sul tasto warmth on Sa."
                ),
                notes=(
                    TutorialNote("Pa",  "Pa",  "Pa",  0.72, 0.76, 0.76, glide=False, andolan_cents=10.0),
                    TutorialNote("Ma#", "Ma′", "Ma′", 0.60, 0.68, 0.66, glide=True,  andolan_cents=8.0),
                    TutorialNote("Ga",  "Ga",  "Ga",  0.48, 0.64, 0.78, glide=True,  andolan_cents=12.0),
                    TutorialNote("Re",  "Re",  "Re",  0.34, 0.54, 0.68, glide=True,  andolan_cents=8.0),
                    TutorialNote("Sa",  "Sa",  "Sa",  0.22, 0.50, 1.00, glide=True,  andolan_cents=8.0),
                ),
            ),
            TutorialPhrase(
                id="yam_3",
                title="Soaring Kalyan · Ga → Ma′ → Dha → Ni → Ṡa′ → Pa → Ga → Sa",
                subtitle="Upper-register climax & peaceful resolution",
                tip=(
                    "Hold firm Z pressure on Samvadi Ni before resolving into Tar Ṡa′, "
                    "then cascade gently back down to Sa."
                ),
                notes=(
                    TutorialNote("Ga",   "Ga",  "Ga",  0.46, 0.60, 0.62, glide=False, andolan_cents=8.0),
                    TutorialNote("Ma#",  "Ma′", "Ma′", 0.56, 0.66, 0.60, glide=True,  andolan_cents=6.0),
                    TutorialNote("DhaK", "Dha", "Dha", 0.68, 0.74, 0.68, glide=True,  andolan_cents=10.0),
                    TutorialNote("Ni",   "Ni",  "Ni",  0.78, 0.80, 0.82, glide=True,  andolan_cents=14.0),
                    TutorialNote("Sa'",  "Ṡa′", "Ṡa′", 0.84, 0.86, 0.96, glide=True,  andolan_cents=14.0),
                    TutorialNote("Pa",   "Pa",  "Pa",  0.62, 0.68, 0.68, glide=True,  andolan_cents=8.0),
                    TutorialNote("Ga",   "Ga",  "Ga",  0.44, 0.60, 0.70, glide=True,  andolan_cents=10.0),
                    TutorialNote("Sa",   "Sa",  "Sa",  0.24, 0.48, 1.00, glide=True,  andolan_cents=6.0),
                ),
            ),
        ),
    ),
    TutorialLesson(
        id="raga_bhairav",
        title="Raga Bhairav — Dawn Meditation",
        artist_or_tradition="Hindustani Classical · Bhairav Thaat (Komal Re & Dha)",
        difficulty="Intermediate",
        summary=(
            "Explore Bhairav's grave, devotional dawn mood with slow microtonal andolan "
            "oscillations around Komal Re (16/15) and Komal Dha (8/5)."
        ),
        scale="raga_bhairav",
        root_note="D",
        center_octave=4,
        octave_span=2.0,
        preset="bansuri_flute",
        rounding_mode="round_y",
        round_rate=0.65,
        scale_fold=False,
        mono_mode=True,
        drone_enabled=True,
        phrases=(
            TutorialPhrase(
                id="bhv_1",
                title="Dawn Awakening · Sa → re (komal) → Ga → Ma → Ga → re → Sa",
                subtitle="Round-via-Y active: slide up in Y for free komal Re andolan",
                tip=(
                    "Notice the haunting tension between Komal re (16/15) and bright Shuddha Ga (5/4). "
                    "Wiggle your fingertip slowly left-right on Komal re for authentic dawn andolan."
                ),
                notes=(
                    TutorialNote("Sa", "Sa", "Sa",  0.32, 0.52, 0.76, glide=False, andolan_cents=6.0),
                    TutorialNote("re", "re", "re (komal)", 0.48, 0.58, 0.90, glide=True, andolan_cents=18.0),
                    TutorialNote("Ga", "Ga", "Ga",  0.56, 0.68, 0.76, glide=True,  andolan_cents=10.0),
                    TutorialNote("Ma", "Ma", "Ma",  0.62, 0.72, 0.80, glide=True,  andolan_cents=10.0),
                    TutorialNote("Ga", "Ga", "Ga",  0.52, 0.62, 0.64, glide=True,  andolan_cents=8.0),
                    TutorialNote("re", "re", "re",  0.44, 0.54, 0.80, glide=True,  andolan_cents=18.0),
                    TutorialNote("Sa", "Sa", "Sa",  0.30, 0.50, 1.00, glide=True,  andolan_cents=6.0),
                ),
            ),
            TutorialPhrase(
                id="bhv_2",
                title="Vadi Komal Dha · Ga → Ma → dha → Pa → Ma → Ga → re → Sa",
                subtitle="Sighing descent from Komal dha onto Pa",
                tip=(
                    "Lean gently into Komal dha (Vadi!) with warm Z breath, then exhale softly "
                    "through Pa → Ma → Ga → re → Sa."
                ),
                notes=(
                    TutorialNote("Ga",  "Ga",  "Ga",  0.46, 0.58, 0.62, glide=False, andolan_cents=8.0),
                    TutorialNote("Ma",  "Ma",  "Ma",  0.56, 0.68, 0.66, glide=True,  andolan_cents=8.0),
                    TutorialNote("dha", "dha", "dha (Vadi)", 0.68, 0.76, 0.96, glide=True, andolan_cents=18.0),
                    TutorialNote("Pa",  "Pa",  "Pa",  0.60, 0.68, 0.76, glide=True,  andolan_cents=10.0),
                    TutorialNote("Ma",  "Ma",  "Ma",  0.52, 0.62, 0.62, glide=True,  andolan_cents=8.0),
                    TutorialNote("Ga",  "Ga",  "Ga",  0.46, 0.58, 0.62, glide=True,  andolan_cents=8.0),
                    TutorialNote("re",  "re",  "re",  0.38, 0.50, 0.74, glide=True,  andolan_cents=16.0),
                    TutorialNote("Sa",  "Sa",  "Sa",  0.30, 0.46, 1.00, glide=True,  andolan_cents=6.0),
                ),
            ),
        ),
    ),
    TutorialLesson(
        id="cello_cantabile",
        title="3D Fretless Cello Essentials",
        artist_or_tradition="Expressive Technique · Just Intonation (X · Y · Z)",
        difficulty="Beginner",
        summary=(
            "Build instant muscle memory for Meend's three dimensions: Z bow pressure swells, "
            "Y sul tasto → sul ponticello tone sweeps, and pure Just-Intonation glides."
        ),
        scale="just_major",
        root_note="C",
        center_octave=4,
        octave_span=2.0,
        preset="bowed_cello",
        rounding_mode="round_initial",
        round_rate=0.85,
        scale_fold=False,
        mono_mode=True,
        drone_enabled=False,
        phrases=(
            TutorialPhrase(
                id="cel_1",
                title="Y Timbre & Z Bow Arc · C4 → G4 → E4 → C4",
                subtitle="Follow the glowing curve vertically (Y) as you glide horizontally (X)",
                tip=(
                    "Start near the bottom (warm sul tasto) on C4, climb both right AND upward "
                    "into bright sul ponticello on G4, then melt back down to warm C4."
                ),
                notes=(
                    TutorialNote("Sa", "C4", "Sul Tasto",      0.16, 0.35, 0.85, glide=False, andolan_cents=6.0),
                    TutorialNote("Ga", "E4", "Warm Swell",     0.46, 0.62, 0.80, glide=True,  andolan_cents=10.0),
                    TutorialNote("Pa", "G4", "Sul Ponticello", 0.84, 0.86, 0.96, glide=True,  andolan_cents=14.0),
                    TutorialNote("Ga", "E4", "Ease Bow",       0.48, 0.58, 0.78, glide=True,  andolan_cents=10.0),
                    TutorialNote("Sa", "C4", "Resolve",        0.18, 0.36, 1.00, glide=True,  andolan_cents=6.0),
                ),
            ),
            TutorialPhrase(
                id="cel_2",
                title="Cantabile Octave Sweep · C4 → E4 → G4 → C5 → G4 → C4",
                subtitle="Pure 5-Limit Just Intonation arpeggio with singing vibrato",
                tip=(
                    "Because Round Initial snaps your landing dead-in-tune, try adding a relaxed "
                    "side-to-side fingertip vibrato on C5 before gliding all the way home."
                ),
                notes=(
                    TutorialNote("Sa",  "C4", "C4", 0.28, 0.52, 0.72, glide=False, andolan_cents=8.0),
                    TutorialNote("Ga",  "E4", "E4", 0.44, 0.64, 0.72, glide=True,  andolan_cents=10.0),
                    TutorialNote("Pa",  "G4", "G4", 0.60, 0.74, 0.76, glide=True,  andolan_cents=12.0),
                    TutorialNote("Sa'", "C5", "C5 (Vibrato)", 0.78, 0.86, 1.05, glide=True, andolan_cents=16.0),
                    TutorialNote("Pa",  "G4", "G4", 0.56, 0.68, 0.72, glide=True,  andolan_cents=10.0),
                    TutorialNote("Ga",  "E4", "E4", 0.40, 0.56, 0.70, glide=True,  andolan_cents=10.0),
                    TutorialNote("Sa",  "C4", "C4", 0.24, 0.44, 1.05, glide=True,  andolan_cents=6.0),
                ),
            ),
        ),
    ),
)

LESSON_BY_ID: dict[str, TutorialLesson] = {lesson.id: lesson for lesson in TUTORIAL_LESSONS}


def list_lessons_summary() -> list[dict[str, Any]]:
    return [
        {
            "id": ls.id,
            "title": ls.title,
            "artist_or_tradition": ls.artist_or_tradition,
            "difficulty": ls.difficulty,
            "summary": ls.summary,
            "scale": ls.scale,
            "root_note": ls.root_note,
            "preset": ls.preset,
            "phrase_count": len(ls.phrases),
        }
        for ls in TUTORIAL_LESSONS
    ]


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def resolve_note_targets(
    phrase: TutorialPhrase,
    config: AppConfig,
    grid: ScaleGrid,
) -> list[dict[str, Any]]:
    """Resolve every TutorialNote in a phrase into exact MIDI, Hz, and normalized surface (x, y, z)."""
    sa_midi = config.center_midi
    resolved: list[dict[str, Any]] = []
    for idx, n in enumerate(phrase.notes):
        off = _SWARA_OFFSETS.get(n.swara, 0.0)
        midi = sa_midi + off
        x = grid.midi_to_x(midi, config)
        hz = midi_to_hz(midi, config.a4_hz)
        name, cents = midi_to_name(midi)
        resolved.append(
            {
                "index": idx,
                "swara": n.swara,
                "label": n.label,
                "lyric": n.lyric,
                "midi": round(midi, 3),
                "hz": round(hz, 2),
                "note_name": name,
                "cents": round(cents, 1),
                "x": round(x, 4),
                "y": round(n.y, 3),
                "z": round(n.z, 3),
                "duration_s": n.duration_s,
                "glide": n.glide,
                "andolan_cents": n.andolan_cents,
            }
        )
    return resolved


def build_phrase_segments(targets: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float]:
    """Build smoothstep glide+hold timing segments for one phrase."""
    cursor_t = 0.0
    segments: list[dict[str, Any]] = []
    for i, nt in enumerate(targets):
        dur = max(0.28, float(nt["duration_s"]))
        glide_s = 0.0 if (i == 0 or not nt["glide"]) else min(0.24, dur * 0.38)
        prev = targets[i - 1] if i > 0 else nt
        segments.append(
            {
                "idx": i,
                "t0": cursor_t,
                "t_arrive": cursor_t + glide_s,
                "t1": cursor_t + dur,
                "prev": prev,
                "curr": nt,
            }
        )
        cursor_t += dur
    return segments, cursor_t


def sample_phrase_segments(
    segments: list[dict[str, Any]],
    total_dur: float,
    elapsed: float,
    octave_span: float,
) -> tuple[int, float, float, float]:
    """Sample continuous (note_index, x, y, z) along a phrase at `elapsed` seconds."""
    seg = segments[-1]
    for s in segments:
        if elapsed < s["t1"]:
            seg = s
            break
    curr = seg["curr"]
    prev = seg["prev"]
    if elapsed < seg["t_arrive"] and seg["t_arrive"] > seg["t0"]:
        u = _smoothstep((elapsed - seg["t0"]) / (seg["t_arrive"] - seg["t0"]))
        x = prev["x"] + (curr["x"] - prev["x"]) * u
        y = prev["y"] + (curr["y"] - prev["y"]) * u
        z = prev["z"] + (curr["z"] - prev["z"]) * u
    else:
        x = curr["x"]
        y = curr["y"]
        z = curr["z"]
        and_c = float(curr.get("andolan_cents", 0.0))
        if and_c > 0.5 and octave_span > 0:
            dx_semi = (and_c / 100.0) * math.sin(2.0 * math.pi * 4.7 * elapsed)
            x = max(0.0, min(1.0, x + dx_semi / (octave_span * 12.0)))

    # Soft attack bloom on first 80 ms and graceful release taper on last 150 ms
    if elapsed < 0.08:
        z *= max(0.20, elapsed / 0.08)
    rem = total_dur - elapsed
    if rem < 0.15:
        z *= max(0.10, rem / 0.15)
    return seg["idx"], x, y, z


class TutorialSession:
    """Stateful guided practice tracker + live 100 Hz phrase & full-song demo controller."""

    DEMO_FINGER_ID = 9000
    PHRASE_BREATH_S = 0.70  # Natural Tanpura breath between phrases during full-song watch mode

    def __init__(
        self,
        on_demo_touch: Callable[[bool, float, float, float], None],
        on_apply_lesson_config: Callable[[dict[str, Any]], None],
    ) -> None:
        self._on_demo_touch = on_demo_touch
        self._on_apply_lesson_config = on_apply_lesson_config
        self._lock = threading.Lock()

        self.active: bool = False
        self.lesson: Optional[TutorialLesson] = None
        self.phrase_index: int = 0
        self.step_index: int = 0
        self.loop_phrase: bool = False
        self.tolerance_cents: float = 48.0
        self.hold_required_s: float = 0.14

        self._hold_accum_s: float = 0.0
        self._last_eval_t: float = 0.0
        self._phrase_completed_t: float = 0.0
        self.phrase_completed: bool = False
        self.completed_phrases: set[int] = set()
        self.last_cents_error: Optional[float] = None
        self.on_target: bool = False

        # Live demo playback state (supports both single-phrase & full-song watch mode!)
        self.demo_playing: bool = False
        self.demo_full_song: bool = False
        self.demo_note_index: int = 0
        self.demo_elapsed_s: float = 0.0
        self.demo_total_s: float = 0.0
        self.demo_x: float = 0.5
        self.demo_y: float = 0.5
        self.demo_z: float = 0.0
        self._demo_stop = threading.Event()
        self._demo_thread: Optional[threading.Thread] = None

    def start_lesson(self, lesson_id: str, config: AppConfig, grid: ScaleGrid) -> dict[str, Any]:
        lesson = LESSON_BY_ID.get(lesson_id)
        if lesson is None:
            raise KeyError(f"Unknown tutorial lesson: {lesson_id}")
        self.stop_demo()
        with self._lock:
            self.active = True
            self.lesson = lesson
            self.phrase_index = 0
            self.step_index = 0
            self._hold_accum_s = 0.0
            self.phrase_completed = False
            self.completed_phrases.clear()
            self.last_cents_error = None
            self.on_target = False

        self._apply_phrase_settings(lesson, 0)
        return self.get_state(config, grid)

    def _apply_phrase_settings(self, lesson: TutorialLesson, phrase_idx: int) -> None:
        phrase = lesson.phrases[phrase_idx]
        patch = {
            "scale": phrase.scale_override or lesson.scale,
            "root_note": lesson.root_note,
            "center_octave": lesson.center_octave,
            "octave_span": lesson.octave_span,
            "preset": lesson.preset,
            "rounding_mode": lesson.rounding_mode,
            "round_rate": lesson.round_rate,
            "scale_fold": lesson.scale_fold,
            "mono_mode": lesson.mono_mode,
            "drone_enabled": lesson.drone_enabled,
        }
        self._on_apply_lesson_config(patch)

    def select_phrase(self, phrase_index: int, config: AppConfig, grid: ScaleGrid) -> dict[str, Any]:
        self.stop_demo()
        with self._lock:
            if not self.active or self.lesson is None:
                return self.get_state(config, grid)
            idx = max(0, min(len(self.lesson.phrases) - 1, int(phrase_index)))
            self.phrase_index = idx
            self.step_index = 0
            self._hold_accum_s = 0.0
            self.phrase_completed = False
            self.last_cents_error = None
            self.on_target = False
            lesson = self.lesson
        self._apply_phrase_settings(lesson, idx)
        return self.get_state(config, grid)

    def retry_phrase(self, config: AppConfig, grid: ScaleGrid) -> dict[str, Any]:
        self.stop_demo()
        with self._lock:
            self.step_index = 0
            self._hold_accum_s = 0.0
            self.phrase_completed = False
            self.last_cents_error = None
            self.on_target = False
        return self.get_state(config, grid)

    def set_loop(self, enabled: bool, config: AppConfig, grid: ScaleGrid) -> dict[str, Any]:
        with self._lock:
            self.loop_phrase = bool(enabled)
        return self.get_state(config, grid)

    def stop_tutorial(self, config: AppConfig, grid: ScaleGrid) -> dict[str, Any]:
        self.stop_demo()
        with self._lock:
            self.active = False
            self.lesson = None
            self.phrase_index = 0
            self.step_index = 0
            self._hold_accum_s = 0.0
            self.phrase_completed = False
            self.completed_phrases.clear()
            self.last_cents_error = None
            self.on_target = False
        return self.get_state(config, grid)

    def start_demo(
        self,
        config: AppConfig,
        grid: ScaleGrid,
        full_song: bool = False,
        from_start: bool = False,
    ) -> dict[str, Any]:
        """Play current phrase or full multi-phrase song hands-free with live ghost visual orb."""
        self.stop_demo()
        with self._lock:
            if not self.active or self.lesson is None:
                return self.get_state(config, grid)
            lesson = self.lesson
            start_idx = 0 if (full_song and from_start) else self.phrase_index
            phrase_indices = (
                list(range(start_idx, len(lesson.phrases))) if full_song else [self.phrase_index]
            )
            self.phrase_index = start_idx
            self.step_index = 0
            self.phrase_completed = False
            self.demo_playing = True
            self.demo_full_song = bool(full_song)
            self.demo_note_index = 0
            self.demo_elapsed_s = 0.0
            self._demo_stop.clear()

        # Precompute total duration across scheduled phrases
        total_song_s = 0.0
        for pos, p_i in enumerate(phrase_indices):
            ph = lesson.phrases[p_i]
            dur_p = sum(max(0.28, n.duration_s) for n in ph.notes)
            total_song_s += dur_p
            if pos < len(phrase_indices) - 1:
                total_song_s += self.PHRASE_BREATH_S

        with self._lock:
            self.demo_total_s = total_song_s

        def _worker() -> None:
            dt = 0.01  # 100 Hz smooth glide updates
            song_t0 = time.perf_counter()
            try:
                for pos, p_idx in enumerate(phrase_indices):
                    if self._demo_stop.is_set():
                        break
                    with self._lock:
                        self.phrase_index = p_idx
                        self.step_index = 0
                        self.phrase_completed = False
                        self.demo_note_index = 0

                    self._apply_phrase_settings(lesson, p_idx)
                    grid.sync(config)
                    targets = resolve_note_targets(lesson.phrases[p_idx], config, grid)
                    if not targets:
                        continue
                    segments, phrase_dur = build_phrase_segments(targets)

                    phrase_t0 = time.perf_counter()
                    while not self._demo_stop.is_set():
                        p_elapsed = time.perf_counter() - phrase_t0
                        if p_elapsed >= phrase_dur:
                            break
                        note_idx, x, y, z = sample_phrase_segments(
                            segments, phrase_dur, p_elapsed, config.octave_span
                        )
                        with self._lock:
                            self.demo_note_index = note_idx
                            self.demo_x = x
                            self.demo_y = y
                            self.demo_z = z
                            self.demo_elapsed_s = min(total_song_s, time.perf_counter() - song_t0)
                        self._on_demo_touch(True, x, y, z)
                        time.sleep(dt)

                    # Release finger cleanly for natural Tanpura breath between phrases
                    self._on_demo_touch(False, 0.5, 0.5, 0.0)
                    with self._lock:
                        self.demo_z = 0.0

                    if pos < len(phrase_indices) - 1 and not self._demo_stop.is_set():
                        breath_t0 = time.perf_counter()
                        while not self._demo_stop.is_set() and (time.perf_counter() - breath_t0) < self.PHRASE_BREATH_S:
                            with self._lock:
                                self.demo_elapsed_s = min(total_song_s, time.perf_counter() - song_t0)
                            time.sleep(0.02)
            finally:
                self._on_demo_touch(False, 0.5, 0.5, 0.0)
                with self._lock:
                    self.demo_playing = False
                    self.demo_full_song = False
                    self.demo_z = 0.0

        self._demo_thread = threading.Thread(target=_worker, name="TutorialDemo", daemon=True)
        self._demo_thread.start()
        return self.get_state(config, grid)

    def stop_demo(self) -> None:
        self._demo_stop.set()
        t = self._demo_thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=1.0)
        self._demo_thread = None
        with self._lock:
            was = self.demo_playing
            self.demo_playing = False
            self.demo_full_song = False
            self.demo_z = 0.0
        if was:
            self._on_demo_touch(False, 0.5, 0.5, 0.0)

    def evaluate_live_voices(
        self,
        voices: Sequence[VoiceOutput],
        config: AppConfig,
        grid: ScaleGrid,
        now: Optional[float] = None,
    ) -> None:
        """Compare live player fingers against the current tutorial beacon and advance seamlessly."""
        if not self.active:
            return
        if now is None:
            now = time.perf_counter()

        # Filter out demo's own ghost voice; if the user touches the trackpad while demo is running, stop demo!
        player_voices = [v for v in voices if v.active and v.finger_id != self.DEMO_FINGER_ID and v.z > 0.03]
        if player_voices and self.demo_playing:
            self.stop_demo()

        advance_to_next_phrase: Optional[tuple[TutorialLesson, int]] = None

        with self._lock:
            if not self.active or self.lesson is None:
                return
            phrase = self.lesson.phrases[self.phrase_index]
            targets = resolve_note_targets(phrase, config, grid)
            if not targets:
                return

            dt = max(0.0, min(0.10, now - self._last_eval_t)) if self._last_eval_t > 0 else 0.01
            self._last_eval_t = now

            if self.phrase_completed:
                # Pause 1.1s for celebratory flash, then loop or advance to next phrase
                if now - self._phrase_completed_t >= 1.10:
                    self.phrase_completed = False
                    self.step_index = 0
                    self._hold_accum_s = 0.0
                    if not self.loop_phrase and self.phrase_index + 1 < len(self.lesson.phrases):
                        self.phrase_index += 1
                        advance_to_next_phrase = (self.lesson, self.phrase_index)
                return

            if self.step_index >= len(targets):
                self.phrase_completed = True
                self._phrase_completed_t = now
                self.completed_phrases.add(self.phrase_index)
                return

            if not player_voices:
                self._hold_accum_s = max(0.0, self._hold_accum_s - dt * 1.6)
                self.on_target = False
                self.last_cents_error = None
                return

            target_midi = float(targets[self.step_index]["midi"])
            # Pick the player voice closest in pitch to the current target beacon
            best_err = min(((v.midi - target_midi) * 100.0 for v in player_voices), key=lambda e: abs(e))
            self.last_cents_error = best_err

            if abs(best_err) <= self.tolerance_cents:
                self.on_target = True
                self._hold_accum_s += dt
                if self._hold_accum_s >= self.hold_required_s:
                    self.step_index += 1
                    self._hold_accum_s = 0.0
                    self.on_target = False
                    if self.step_index >= len(targets):
                        self.phrase_completed = True
                        self._phrase_completed_t = now
                        self.completed_phrases.add(self.phrase_index)
            else:
                self.on_target = False
                self._hold_accum_s = max(0.0, self._hold_accum_s - dt * 0.9)

        if advance_to_next_phrase is not None:
            lesson_obj, next_idx = advance_to_next_phrase
            self._apply_phrase_settings(lesson_obj, next_idx)

    def get_state(self, config: AppConfig, grid: ScaleGrid, include_lessons: bool = True) -> dict[str, Any]:
        """The tutorial's state for the HUD. The lesson list never changes while the app runs, so the
        60-times-a-second telemetry leaves it out (`include_lessons=False`); the HUD has it from its first load."""
        state = self._progress_state(config, grid)
        if include_lessons:
            state["lessons"] = list_lessons_summary()
        return state

    def _progress_state(self, config: AppConfig, grid: ScaleGrid) -> dict[str, Any]:
        with self._lock:
            if not self.active or self.lesson is None:
                return {
                    "active": False,
                    "lesson_id": None,
                }
            lesson = self.lesson
            p_idx = self.phrase_index
            phrase = lesson.phrases[p_idx]
            targets = resolve_note_targets(phrase, config, grid)
            hold_frac = min(1.0, self._hold_accum_s / max(0.02, self.hold_required_s))
            return {
                "active": True,
                "lesson_id": lesson.id,
                "title": lesson.title,
                "artist_or_tradition": lesson.artist_or_tradition,
                "difficulty": lesson.difficulty,
                "summary": lesson.summary,
                "phrase_index": p_idx,
                "phrase_count": len(lesson.phrases),
                "completed_phrases": sorted(self.completed_phrases),
                "phrase": {
                    "id": phrase.id,
                    "title": phrase.title,
                    "subtitle": phrase.subtitle,
                    "tip": phrase.tip,
                    "notes": targets,
                },
                "step_index": self.step_index,
                "hold_progress": round(hold_frac, 3),
                "on_target": self.on_target,
                "cents_error": round(self.last_cents_error, 1) if self.last_cents_error is not None else None,
                "tolerance_cents": self.tolerance_cents,
                "phrase_completed": self.phrase_completed,
                "loop_phrase": self.loop_phrase,
                "demo": {
                    "playing": self.demo_playing,
                    "full_song": self.demo_full_song,
                    "note_index": self.demo_note_index,
                    "elapsed_s": round(self.demo_elapsed_s, 2),
                    "total_s": round(self.demo_total_s, 2),
                    "progress": round(self.demo_elapsed_s / max(0.1, self.demo_total_s), 3) if self.demo_total_s > 0 else 0.0,
                    "x": round(self.demo_x, 4),
                    "y": round(self.demo_y, 4),
                    "z": round(self.demo_z, 4),
                },
            }
