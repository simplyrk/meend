"""Configuration, scales/tunings, physical-modeling instruments, and persistent calibration."""

from __future__ import annotations

import json
import math
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

_PKG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _PKG_DIR.parent
NATIVE_DIR = (
    (PROJECT_ROOT / "native")
    if (PROJECT_ROOT / "native" / "meend_dsp.cpp").exists()
    else (_PKG_DIR / "native")
)
WEB_DIR = (
    (PROJECT_ROOT / "web")
    if (PROJECT_ROOT / "web" / "index.html").exists()
    else (_PKG_DIR / "web")
)
AUDITIONS_DIR = PROJECT_ROOT / "auditions"
CONFIG_PATH = PROJECT_ROOT / "calibration.json"
_SAVE_LOCK = threading.Lock()

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def midi_to_hz(midi_note: float, a4_hz: float = 440.0) -> float:
    """Convert fractional MIDI note number to frequency in Hz."""
    return a4_hz * (2.0 ** ((midi_note - 69.0) / 12.0))


def hz_to_midi(hz: float, a4_hz: float = 440.0) -> float:
    """Convert frequency in Hz to fractional MIDI note number."""
    return 69.0 + 12.0 * math.log2(max(1.0, hz) / a4_hz)


def midi_to_name(midi_note: float) -> tuple[str, float]:
    """Return (nearest_note_label, cents_offset) for a fractional MIDI note."""
    nearest = int(round(midi_note))
    cents = (midi_note - nearest) * 100.0
    name = NOTE_NAMES[nearest % 12]
    octave = (nearest // 12) - 1
    return f"{name}{octave}", cents


# Scale & microtonal tuning definitions.
# Offsets are in fractional semitones within a period (usually 12.0 semitones = 1 octave).
# Supports standard 12-TET, Just Intonation, Indian Ragas/Shrutis, 19-TET, 24-TET, Bohlen-Pierce.
SCALES: dict[str, dict[str, Any]] = {
    "chromatic": {
        "name": "12-TET Chromatic",
        "period": 12.0,
        "offsets": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
        "desc": "Classic chromatic fingerboard surface (equal temperament)",
    },
    "just_chromatic": {
        "name": "Just Intonation (5-Limit)",
        "period": 12.0,
        "offsets": [
            0.0,
            12.0 * math.log2(16 / 15),
            12.0 * math.log2(9 / 8),
            12.0 * math.log2(6 / 5),
            12.0 * math.log2(5 / 4),
            12.0 * math.log2(4 / 3),
            12.0 * math.log2(45 / 32),
            12.0 * math.log2(3 / 2),
            12.0 * math.log2(8 / 5),
            12.0 * math.log2(5 / 3),
            12.0 * math.log2(9 / 5),
            12.0 * math.log2(15 / 8),
        ],
        "desc": "Pure harmonic integer-ratio intervals relative to root — beatless chords",
    },
    "major": {
        "name": "Major (Ionian)",
        "period": 12.0,
        "offsets": [0.0, 2.0, 4.0, 5.0, 7.0, 9.0, 11.0],
        "desc": "Diatonic major scale",
    },
    "just_major": {
        "name": "Just Major (Pure Triads)",
        "period": 12.0,
        "offsets": [
            0.0,
            12.0 * math.log2(9 / 8),
            12.0 * math.log2(5 / 4),
            12.0 * math.log2(4 / 3),
            12.0 * math.log2(3 / 2),
            12.0 * math.log2(5 / 3),
            12.0 * math.log2(15 / 8),
        ],
        "desc": "Pure 5-limit Just Intonation major scale",
    },
    "minor": {
        "name": "Natural Minor (Aeolian)",
        "period": 12.0,
        "offsets": [0.0, 2.0, 3.0, 5.0, 7.0, 8.0, 10.0],
        "desc": "Expressive natural minor scale",
    },
    "dorian": {
        "name": "Dorian",
        "period": 12.0,
        "offsets": [0.0, 2.0, 3.0, 5.0, 7.0, 9.0, 10.0],
        "desc": "Cinematic minor with bright sixth",
    },
    "lydian": {
        "name": "Lydian",
        "period": 12.0,
        "offsets": [0.0, 2.0, 4.0, 6.0, 7.0, 9.0, 11.0],
        "desc": "Luminous raised-fourth film score scale",
    },
    "pentatonic_minor": {
        "name": "Minor Pentatonic",
        "period": 12.0,
        "offsets": [0.0, 3.0, 5.0, 7.0, 10.0],
        "desc": "Effortless expressive 5-note minor scale",
    },
    "pentatonic_major": {
        "name": "Major Pentatonic",
        "period": 12.0,
        "offsets": [0.0, 2.0, 4.0, 7.0, 9.0],
        "desc": "Open singing 5-note major scale",
    },
    "raga_yamuna_kalyani": {
        "name": "Raga Yamuna Kalyani (Shruti JI)",
        "period": 12.0,
        "offsets": [
            0.0,                        # Sa (1/1)
            12.0 * math.log2(9 / 8),    # Chatushruti Re (9/8)
            12.0 * math.log2(5 / 4),    # Antara Ga (5/4)
            12.0 * math.log2(4 / 3),    # Shuddha Ma (4/3, graceful descent)
            12.0 * math.log2(45 / 32),  # Prati Ma (45/32, luminous Kalyan hue)
            12.0 * math.log2(3 / 2),    # Pa (3/2)
            12.0 * math.log2(5 / 3),    # Chatushruti Dha (5/3)
            12.0 * math.log2(15 / 8),   # Kakali Ni (15/8)
        ],
        "desc": "Carnatic Kalyan-family raga (Bhaja Govindam opening) with both Shuddha & Prati Ma",
    },
    "raga_bihag": {
        "name": "Raga Bihag (Shruti JI)",
        "period": 12.0,
        "offsets": [
            0.0,                        # Sa (1/1)
            12.0 * math.log2(9 / 8),    # Shuddha Re (9/8, descent)
            12.0 * math.log2(5 / 4),    # Shuddha Ga (5/4, Vadi)
            12.0 * math.log2(4 / 3),    # Shuddha Ma (4/3)
            12.0 * math.log2(45 / 32),  # Tivra Ma (45/32, iconic Pa-Ma'-Ga glide)
            12.0 * math.log2(3 / 2),    # Pa (3/2)
            12.0 * math.log2(5 / 3),    # Shuddha Dha (5/3, descent)
            12.0 * math.log2(15 / 8),   # Shuddha Ni (15/8, Samvadi)
        ],
        "desc": "Late-night romantic raga with pure Ga (Vadi), Ni (Samvadi) & dual Shuddha/Tivra Ma",
    },
    "raga_yaman": {
        "name": "Raga Yaman (Shruti JI)",
        "period": 12.0,
        "offsets": [
            0.0,                        # Sa (1/1)
            12.0 * math.log2(9 / 8),    # Re (9/8)
            12.0 * math.log2(5 / 4),    # Ga (5/4)
            12.0 * math.log2(45 / 32),  # Tivra Ma (45/32)
            12.0 * math.log2(3 / 2),    # Pa (3/2)
            12.0 * math.log2(27 / 16),  # Dha (27/16)
            12.0 * math.log2(15 / 8),   # Ni (15/8)
        ],
        "desc": "Evening raga with pure 22-shruti Just Intonation & Tivra Ma",
    },
    "raga_bhairav": {
        "name": "Raga Bhairav (Shruti JI)",
        "period": 12.0,
        "offsets": [
            0.0,                        # Sa (1/1)
            12.0 * math.log2(16 / 15),  # Komal Re (16/15)
            12.0 * math.log2(5 / 4),    # Shuddha Ga (5/4)
            12.0 * math.log2(4 / 3),    # Ma (4/3)
            12.0 * math.log2(3 / 2),    # Pa (3/2)
            12.0 * math.log2(8 / 5),    # Komal Dha (8/5)
            12.0 * math.log2(15 / 8),   # Shuddha Ni (15/8)
        ],
        "desc": "Dawn raga with devotional komal Re & komal Dha",
    },
    "raga_bhairavi": {
        "name": "Raga Bhairavi (Shruti JI)",
        "period": 12.0,
        "offsets": [
            0.0,
            12.0 * math.log2(16 / 15),
            12.0 * math.log2(6 / 5),
            12.0 * math.log2(4 / 3),
            12.0 * math.log2(3 / 2),
            12.0 * math.log2(8 / 5),
            12.0 * math.log2(9 / 5),
        ],
        "desc": "Deeply lyrical all-komal raga for long meend glides",
    },
    "raga_darbari": {
        "name": "Raga Darbari Kanada",
        "period": 12.0,
        "offsets": [
            0.0,
            12.0 * math.log2(9 / 8),
            12.0 * math.log2(32 / 27),  # Ati-komal Ga (Pythagorean flat 3rd, iconic Darbari!)
            12.0 * math.log2(4 / 3),
            12.0 * math.log2(3 / 2),
            12.0 * math.log2(128 / 81), # Ati-komal Dha
            12.0 * math.log2(16 / 9),   # Komal Ni
        ],
        "desc": "Midnight raga with authentic ati-komal Gandhar & Dhaivat for deep andolan",
    },
    "raga_nattai": {
        "name": "Raga Nattai (Shruti JI)",
        "period": 12.0,
        "offsets": [
            0.0,                        # Sa (1/1)
            12.0 * math.log2(6 / 5),    # Komal ga / Shatshruti Ri (6/5, bright minor 3rd leap)
            12.0 * math.log2(4 / 3),    # Shuddha Ma (4/3)
            12.0 * math.log2(3 / 2),    # Pa (3/2)
            12.0 * math.log2(15 / 8),   # Kakali / Shuddha Ni (15/8, leading tone)
        ],
        "desc": "Auspicious Carnatic raga with bright ascending Sa-ga-Ma-Pa-Ni-Sa' leaps",
    },
    "raga_kurinji": {
        "name": "Raga Kurinji (Shruti JI)",
        "period": 12.0,
        "offsets": [
            0.0,                        # Sa (1/1)
            12.0 * math.log2(9 / 8),    # Shuddha Re (9/8)
            12.0 * math.log2(5 / 4),    # Shuddha Ga (5/4)
            12.0 * math.log2(4 / 3),    # Shuddha Ma (4/3)
            12.0 * math.log2(3 / 2),    # Pa (3/2)
            12.0 * math.log2(5 / 3),    # Shuddha Dha (5/3)
            12.0 * math.log2(15 / 8),   # Shuddha Ni (15/8)
        ],
        "desc": "Serene devotional raga with gentle downward Ni-Dha-Pa-Ma-Ga-Re-Sa curls",
    },
    "raga_nattai_kurinji": {
        "name": "Raga Nattai / Kurinji (Shruti JI)",
        "period": 12.0,
        "offsets": [
            0.0,                        # Sa (1/1)
            12.0 * math.log2(9 / 8),    # Shuddha Re (9/8, Kurinji descent)
            12.0 * math.log2(6 / 5),    # Komal ga (6/5, Nattai ascent)
            12.0 * math.log2(5 / 4),    # Shuddha Ga (5/4, Kurinji descent)
            12.0 * math.log2(4 / 3),    # Shuddha Ma (4/3)
            12.0 * math.log2(3 / 2),    # Pa (3/2)
            12.0 * math.log2(5 / 3),    # Shuddha Dha (5/3, Kurinji descent)
            12.0 * math.log2(15 / 8),   # Shuddha Ni (15/8)
        ],
        "desc": "Hybrid Nattai ascent (komal ga + shuddha Ni) & Kurinji descent (shuddha Ga, Dha, Re)",
    },
    "tet_19": {
        "name": "19-TET Microtonal",
        "period": 12.0,
        "offsets": [i * (12.0 / 19.0) for i in range(19)],
        "desc": "19 equal divisions of the octave — ultra-sweet thirds",
    },
    "tet_24": {
        "name": "24-TET Quarter-Tone",
        "period": 12.0,
        "offsets": [i * 0.5 for i in range(24)],
        "desc": "Quarter-tone Maqam & microtonal continuous grid",
    },
    "bohlen_pierce": {
        "name": "Bohlen-Pierce (13-ED3)",
        "period": 12.0 * math.log2(3.0),  # Tritave (~19.01955 semitones)
        "offsets": [i * (12.0 * math.log2(3.0) / 13.0) for i in range(13)],
        "desc": "Alien tritave-based scale (13 divisions of 3:1)",
    },
}

# 8 C++ physical-modeling & expressive instruments
INSTRUMENTS: list[dict[str, Any]] = [
    {
        "id": 0,
        "key": "bowed_cello",
        "name": "Bowed Cello",
        "short": "CELLO",
        "hotkey": "1",
        "color": "#FF8559",
        "y_label": "Sul Tasto → Sul Ponticello",
        "z_label": "Flautando → Rosin Forte",
        "desc": "Helmholtz stick-slip waveguide string with 4-mode wooden body resonance",
    },
    {
        "id": 1,
        "key": "modal_brass",
        "name": "Modal Brass",
        "short": "BRASS",
        "hotkey": "2",
        "color": "#FFCA57",
        "y_label": "Cup Mute → Trumpet Flare",
        "z_label": "Velvet Horn → Cuivré Bloom",
        "desc": "Nonlinear lip-reed wave-steepening horn with dynamic 3-formant brass bell",
    },
    {
        "id": 2,
        "key": "bansuri_flute",
        "name": "Bamboo Bansuri",
        "short": "FLUTE",
        "hotkey": "3",
        "color": "#4EF5B4",
        "y_label": "Warm Wood → Breathy Chiff",
        "z_label": "Whisper → Octave Overblow",
        "desc": "Air-jet bore waveguide with natural physical octave overblow at firm Z",
    },
    {
        "id": 3,
        "key": "vocal_choir",
        "name": "Formant Choir",
        "short": "VOICE",
        "hotkey": "4",
        "color": "#F082FF",
        "y_label": "OO → OH → AH → EH → EE",
        "z_label": "Whisper → Operatic Belt",
        "desc": "Glottal pulse source driving a 5-formant continuously morphing vocal tract",
    },
    {
        "id": 4,
        "key": "glass_harmonica",
        "name": "Glass & Bowl",
        "short": "GLASS",
        "hotkey": "5",
        "color": "#48F0E2",
        "y_label": "Pure Crystal → Tibetan Bowl",
        "z_label": "Friction Bloom → Shimmer",
        "desc": "12 coupled complex modal resonators with friction excitation & long crystal tail",
    },
    {
        "id": 5,
        "key": "sarod_harp",
        "name": "Fretless Sarod",
        "short": "SAROD",
        "hotkey": "6",
        "color": "#FFA64D",
        "y_label": "Warm Neck → Jawari Bridge",
        "z_label": "Strike Velocity + E-Bow Sustain",
        "desc": "Karplus-Strong plucked waveguide with post-pluck fretless slides & jawari buzz",
    },
    {
        "id": 6,
        "key": "wavefold_fm",
        "name": "Wavefold FM",
        "short": "FM·FOLD",
        "hotkey": "7",
        "color": "#73D4FF",
        "y_label": "Ratio Morph + Resonance",
        "z_label": "FM Index + Wavefold + Ladder",
        "desc": "Bicameral phase modulation + trigonometric wavefolder + 4-pole ZDF resonant ladder",
    },
    {
        "id": 7,
        "key": "celestial_pad",
        "name": "Celestial Pad",
        "short": "PAD",
        "hotkey": "8",
        "color": "#CBA0FF",
        "y_label": "Hollow Organ → Cathedral Halo",
        "z_label": "Harmonic Swell + Ensemble",
        "desc": "10-partial detuned stereo additive ensemble for sweeping polyphonic chords",
    },
]

INSTRUMENT_BY_KEY = {inst["key"]: inst for inst in INSTRUMENTS}
INSTRUMENT_BY_ID = {inst["id"]: inst for inst in INSTRUMENTS}

ROUNDING_MODES: dict[str, dict[str, str]] = {
    "unrounded": {
        "name": "Unrounded (Fretless)",
        "desc": "Pure continuous pitch with zero quantization — like a violin or theremin",
    },
    "round_initial": {
        "name": "Round Initial",
        "desc": "Snaps touchdown cleanly to the nearest scale note, then glides freely relative to landing",
    },
    "continuous": {
        "name": "Dynamic Rounding",
        "desc": "Pulls resting fingers smoothly in tune while yielding during glides and vibrato",
    },
    "round_y": {
        "name": "Round via Y",
        "desc": "Bottom edge (Y=0) snaps strictly in tune; slide upward (Y→1) to release into pure fretless",
    },
}


@dataclass
class AppConfig:
    """Persistent Meend configuration & trackpad pressure calibration."""

    # Audio & DSP
    sample_rate: int = 48000
    block_size: int = 64
    output_device: int | None = None
    master_volume: float = 0.85
    preset: str = "bowed_cello"
    split_bass_preset: str = "celestial_pad"

    # Expressive Macro Controls
    brightness: float = 0.55
    z_sensitivity: float = 1.05
    attack_ms: float = 8.0
    release_ms: float = 420.0
    reverb_wet: float = 0.34
    reverb_size: float = 0.78
    chorus_wet: float = 0.22
    stereo_width: float = 0.65

    # Fingerboard Pitch, Center Octave & Zoom (Octave Span)
    root_note: str = "C"        # C .. B
    center_octave: int = 4      # Center octave (1..7 -> C1..C7); e.g. C5 + 4.0 span = C3..C7 (±2 oct)
    octave_span: float = 2.0    # Zoom: 0.5 (macro microtonal) .. 8.0 octaves squeezed onto trackpad
    scale: str = "chromatic"
    scale_fold: bool = False    # False = spatial chromatic; True = equal-width scale slots
    a4_hz: float = 440.0

    # Continuous Pitch Rounding Engine
    rounding_mode: str = "round_initial"  # unrounded | round_initial | continuous | round_y
    round_rate: float = 0.68              # 0.0 .. 1.0 pull speed / strength
    release_pitch_lock: bool = True       # Freeze pitch during finger lift-off to prevent chirp
    release_rounding: float = 0.25        # Gentle resolution toward scale note during tail

    # Playing Modes
    mono_mode: bool = False
    mono_glide_ms: float = 28.0
    split_enabled: bool = False
    split_point: float = 0.35             # X position [0.2..0.5]
    split_octave_offset: int = -1         # Shift left zone down 1 octave
    sustain_mode: str = "sustain"         # sustain | sostenuto

    # Trackpad Sensor & Calibration
    z_floor: float = 0.42
    z_ceil: float = 2.55
    z_gamma: float = 1.15
    palm_rejection: bool = True
    palm_max_mm: float = 29.0
    edge_margin_x: float = 0.03
    edge_margin_y: float = 0.04
    haptic_frets: str = "off"             # off | root | scale
    haptic_actuation_id: int = 3          # Subtle Force Touch tick ID

    # Drone & MPE CoreMIDI
    drone_enabled: bool = False
    drone_volume: float = 0.24
    mpe_enabled: bool = True
    mpe_bend_range: int = 48              # MPE standard ±48 semitones

    @property
    def root_pc(self) -> int:
        try:
            return NOTE_NAMES.index(self.root_note)
        except ValueError:
            return 0

    @property
    def center_midi(self) -> float:
        return float((self.center_octave + 1) * 12 + self.root_pc)

    @property
    def base_midi(self) -> float:
        # Center-anchored span: half the octaves below center, half above!
        span_semi = max(6.0, min(96.0, self.octave_span * 12.0))
        low = self.center_midi - 0.5 * span_semi
        return max(12.0, min(108.0 - span_semi, low))

    @property
    def top_midi(self) -> float:
        return self.base_midi + max(6.0, min(96.0, self.octave_span * 12.0))

    @property
    def drone_hz(self) -> float:
        # Warm root drone one octave below center (kept in rich C1..C4 bass/baritone bed)
        midi = max(24.0, min(60.0, self.center_midi - 12.0))
        return midi_to_hz(midi, self.a4_hz)

    @property
    def preset_id(self) -> int:
        inst = INSTRUMENT_BY_KEY.get(self.preset, INSTRUMENTS[0])
        return int(inst["id"])

    @property
    def split_bass_preset_id(self) -> int:
        inst = INSTRUMENT_BY_KEY.get(self.split_bass_preset, INSTRUMENTS[7])
        return int(inst["id"])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path | None = None) -> None:
        path = path or CONFIG_PATH
        with _SAVE_LOCK:
            file = NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8")
            tmp = Path(file.name)
            try:
                with file:
                    json.dump(self.to_dict(), file, indent=2, allow_nan=False)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path | None = None) -> AppConfig:
        path = path or CONFIG_PATH
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            valid = cls.__dataclass_fields__.keys()
            return cls(**{k: v for k, v in raw.items() if k in valid})
        except Exception:
            return cls()
