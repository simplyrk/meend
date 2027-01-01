"""Continuous pitch-rounding engine, One-Euro kinematics, and polyphonic voice allocation."""

from __future__ import annotations

import bisect
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from .config import AppConfig, SCALES, midi_to_hz, midi_to_name


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = _clamp((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class OneEuroFilter:
    """Adaptive 1-Euro low-pass filter: rock-solid when still, ultra-low lag during motion."""

    def __init__(self, min_cutoff: float = 2.4, beta: float = 20.0, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev: Optional[float] = None

    @staticmethod
    def _alpha(dt: float, cutoff: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(1e-4, cutoff))
        return 1.0 / (1.0 + tau / max(1e-6, dt))

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def filter(self, x: float, t: float) -> float:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            self._t_prev = t
            return x

        dt = t - self._t_prev
        if dt <= 1e-6:
            return self._x_prev
        if dt > 0.25:
            # Long gap: snap cleanly without stale derivative spike
            self._x_prev = x
            self._dx_prev = 0.0
            self._t_prev = t
            return x

        a_d = self._alpha(dt, self.d_cutoff)
        dx = (x - self._x_prev) / dt
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(dt, cutoff)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat


@dataclass(frozen=True)
class RawTouch:
    """Single finger contact frame from trackpad (or pointer/keyboard fallback)."""

    finger_id: int
    state: int            # 3=MakeTouch, 4=Touching, 5=BreakTouch, 6=Linger, 7=OutOfRange
    x: float              # [0..1] left -> right
    y: float              # [0..1] bottom -> top
    vx: float = 0.0       # normalized units/s
    vy: float = 0.0
    z_raw: float = 1.0    # calibrated/fused pressure raw metric (or pre-normalized if direct_z)
    major_mm: float = 10.0
    minor_mm: float = 8.0
    angle: float = 0.0
    timestamp: float = 0.0
    direct_z: bool = False  # True if z_raw is already normalized in [0..1] (e.g. pointer/MIDI test)


@dataclass
class VoiceOutput:
    """Resolved continuous voice state ready for C++ DSP, MPE MIDI, and HUD."""

    slot: int
    finger_id: int
    active: bool
    sustained: bool
    x: float                 # filtered surface X [0..1]
    rounded_x: float         # surface X corresponding to post-rounding pitch [0..1]
    y: float                 # filtered surface Y [0..1]
    z: float                 # calibrated pressure [0..1]
    raw_midi: float          # unrounded continuous pitch in MIDI semitones
    midi: float              # post-rounding pitch in MIDI semitones
    freq_hz: float
    note_name: str
    cents: float             # deviation from nearest 12-TET semitone
    rounding_pull_cents: float  # (midi - raw_midi) * 100
    strike_vel: float        # initial touchdown velocity [0..1]
    pan: float               # [-1..+1]
    slide_speed: float
    trigger_seq: int
    preset_override: int     # -1 = global preset
    zone: str                # "main" | "bass"
    vibrato: float           # detected vibrato activity [0..1]

    def to_hud_dict(self) -> dict:
        return {
            "slot": self.slot,
            "id": self.finger_id,
            "active": self.active,
            "sustained": self.sustained,
            "x": round(self.x, 4),
            "rx": round(self.rounded_x, 4),
            "y": round(self.y, 4),
            "z": round(self.z, 4),
            "raw_midi": round(self.raw_midi, 3),
            "midi": round(self.midi, 3),
            "hz": round(self.freq_hz, 2),
            "note": self.note_name,
            "cents": round(self.cents, 1),
            "pull_cents": round(self.rounding_pull_cents, 1),
            "vel": round(self.strike_vel, 3),
            "zone": self.zone,
            "vib": round(self.vibrato, 2),
        }


class ScaleGrid:
    """Continuous pitch & microtonal scale grid for the touch surface."""

    def __init__(self, config: AppConfig) -> None:
        self.scale_key: str = ""
        self.root_pc: int = -1
        self.base_midi: float = -1.0
        self.center_midi: float = -1.0
        self.octave_span: float = -1.0
        self.scale_fold: bool = False
        self.custom_offsets: Optional[tuple[float, ...]] = None
        self.custom_period: float = 12.0
        self._applied_custom: Optional[tuple[float, ...]] = None
        self.notes: list[float] = []           # All scale pitches covering wide range
        self.is_root: list[bool] = []          # True where note is root degree (offset == 0)
        self.surface_notes: list[float] = []   # Notes spanning [base_midi .. top_midi]
        self.surface_is_root: list[bool] = []
        self.sync(config)

    def set_custom_scale(
        self, offsets: Optional[list[float]], period: float = 12.0
    ) -> None:
        self.custom_offsets = tuple(float(o) for o in offsets) if offsets else None
        self.custom_period = float(period)

    def sync(self, config: AppConfig) -> None:
        if (
            config.scale == self.scale_key
            and config.root_pc == self.root_pc
            and abs(config.base_midi - self.base_midi) < 1e-6
            and abs(config.center_midi - self.center_midi) < 1e-6
            and abs(config.octave_span - self.octave_span) < 1e-6
            and config.scale_fold == self.scale_fold
            and self.custom_offsets == self._applied_custom
        ):
            return

        self.scale_key = config.scale
        self.root_pc = config.root_pc
        self.base_midi = config.base_midi
        self.center_midi = config.center_midi
        self.octave_span = config.octave_span
        self.scale_fold = config.scale_fold
        self._applied_custom = self.custom_offsets

        if self.custom_offsets:
            period = self.custom_period
            offsets = list(self.custom_offsets)
        else:
            spec = SCALES.get(config.scale, SCALES["chromatic"])
            period = float(spec["period"])
            offsets = [float(o) for o in spec["offsets"]]

        base = config.base_midi
        top = config.top_midi
        # Anchor scale periods on center_midi (always an exact root octave!) so fractional spans stay aligned!
        ref_root = config.center_midi

        notes: list[float] = []
        roots: list[bool] = []
        k_min = int(math.floor((base - ref_root - 24.0) / period)) - 1
        k_max = int(math.ceil((top - ref_root + 24.0) / period)) + 1
        for k in range(k_min, k_max + 1):
            anchor = ref_root + k * period
            for deg_i, off in enumerate(offsets):
                m = anchor + off
                notes.append(m)
                roots.append(deg_i == 0)

        self.notes = notes
        self.is_root = roots

        # Build surface notes inside [base - 1e-4, top + 1e-4]
        s_notes: list[float] = []
        s_roots: list[bool] = []
        for m, is_r in zip(notes, roots):
            if base - 1e-4 <= m <= top + 1e-4:
                s_notes.append(m)
                s_roots.append(is_r)
        if len(s_notes) < 2:
            s_notes = [base, top]
            s_roots = [True, True]
        self.surface_notes = s_notes
        self.surface_is_root = s_roots

    def x_to_midi(self, x: float, config: AppConfig) -> float:
        x = _clamp(x, 0.0, 1.0)
        if not config.scale_fold:
            return config.base_midi + x * (config.octave_span * 12.0)

        n = len(self.surface_notes)
        u = x * (n - 1)
        idx = min(n - 2, max(0, int(math.floor(u))))
        frac = u - idx
        return self.surface_notes[idx] + frac * (self.surface_notes[idx + 1] - self.surface_notes[idx])

    def midi_to_x(self, midi: float, config: AppConfig) -> float:
        if not config.scale_fold:
            span = max(1.0, config.octave_span * 12.0)
            return _clamp((midi - config.base_midi) / span, 0.0, 1.0)

        n = len(self.surface_notes)
        if midi <= self.surface_notes[0]:
            return 0.0
        if midi >= self.surface_notes[-1]:
            return 1.0
        idx = bisect.bisect_right(self.surface_notes, midi) - 1
        idx = max(0, min(n - 2, idx))
        lo = self.surface_notes[idx]
        hi = self.surface_notes[idx + 1]
        frac = (midi - lo) / max(1e-6, hi - lo)
        return _clamp((idx + frac) / (n - 1), 0.0, 1.0)

    def nearest_note(self, midi: float) -> tuple[float, int, bool]:
        """Return (nearest_scale_midi, grid_index, is_root)."""
        idx = bisect.bisect_left(self.notes, midi)
        if idx <= 0:
            return self.notes[0], 0, self.is_root[0]
        if idx >= len(self.notes):
            last = len(self.notes) - 1
            return self.notes[last], last, self.is_root[last]
        prev_m = self.notes[idx - 1]
        next_m = self.notes[idx]
        if abs(midi - prev_m) <= abs(next_m - midi):
            return prev_m, idx - 1, self.is_root[idx - 1]
        return next_m, idx, self.is_root[idx]

    def surface_markers(self, config: AppConfig) -> list[dict]:
        """Return note guide positions in normalized surface X [0..1] for HUD rendering."""
        markers: list[dict] = []
        base = config.base_midi
        top = base + config.octave_span * 12.0

        if config.scale_fold:
            n = len(self.surface_notes)
            for i, (m, is_r) in enumerate(zip(self.surface_notes, self.surface_is_root)):
                name, cents = midi_to_name(m)
                markers.append({
                    "x": round(i / max(1, n - 1), 4),
                    "midi": round(m, 3),
                    "name": name,
                    "cents": round(cents, 1),
                    "in_scale": True,
                    "is_root": is_r,
                    "is_black": (int(round(m)) % 12) in (1, 3, 6, 8, 10),
                })
            return markers

        # Chromatic spatial layout: include all scale notes + subtle 12-TET piano guides
        scale_set = [round(m, 2) for m in self.surface_notes]
        emitted: set[int] = set()
        # First emit every scale degree (handles microtonal / JI exact positions!)
        for m, is_r in zip(self.surface_notes, self.surface_is_root):
            x = self.midi_to_x(m, config)
            name, cents = midi_to_name(m)
            markers.append({
                "x": round(x, 4),
                "midi": round(m, 3),
                "name": name,
                "cents": round(cents, 1),
                "in_scale": True,
                "is_root": is_r,
                "is_black": (int(round(m)) % 12) in (1, 3, 6, 8, 10),
            })
            if abs(cents) < 18.0:
                emitted.add(int(round(m)))

        # Add subtle chromatic backdrop frets for out-of-scale semitones on non-microtonal grids
        if len(scale_set) <= 36:
            m_int = int(math.ceil(base - 1e-4))
            while m_int <= int(math.floor(top + 1e-4)):
                if m_int not in emitted:
                    x = self.midi_to_x(float(m_int), config)
                    name, _ = midi_to_name(float(m_int))
                    markers.append({
                        "x": round(x, 4),
                        "midi": float(m_int),
                        "name": name,
                        "cents": 0.0,
                        "in_scale": False,
                        "is_root": False,
                        "is_black": (m_int % 12) in (1, 3, 6, 8, 10),
                    })
                m_int += 1

        markers.sort(key=lambda item: item["x"])
        return markers


@dataclass
class _FingerTrack:
    """Internal per-finger kinematic and pitch-rounding state."""

    finger_id: int
    slot: int
    trigger_seq: int
    born_t: float
    last_t: float
    zone: str  # "main" | "bass"
    preset_override: int

    x_filter: OneEuroFilter = field(default_factory=lambda: OneEuroFilter(min_cutoff=2.4, beta=22.0))
    y_filter: OneEuroFilter = field(default_factory=lambda: OneEuroFilter(min_cutoff=2.0, beta=10.0))
    z_filter: OneEuroFilter = field(default_factory=lambda: OneEuroFilter(min_cutoff=5.0, beta=18.0))

    x: float = 0.5
    y: float = 0.5
    z: float = 0.0
    prev_z: float = 0.0
    peak_z_initial: float = 0.0
    strike_vel: float = 0.65

    raw_midi: float = 60.0
    prev_raw_midi: float = 60.0
    rounded_midi: float = 60.0
    initial_offset: float = 0.0
    landing_raw_midi: float = 60.0
    initial_locked: bool = False

    # Velocity & smart vibrato detector
    vel_semi: float = 0.0
    last_vel_sign: int = 0
    last_reversal_t: float = 0.0
    vib_energy: float = 0.0
    slide_speed: float = 0.0

    # Release pitch lock & sustain state
    pitch_frozen: bool = False
    sustained: bool = False
    active: bool = True

    # Haptic fret state (grid index with hysteresis)
    last_fret_idx: Optional[int] = None


class MeendPitchEngine:
    """Transforms raw multi-finger trackpad frames into expressive, pitch-rounded voices."""

    MAX_VOICES = 16

    def __init__(
        self,
        config: AppConfig,
        on_haptic_tick: Optional[Callable[[bool], None]] = None,
    ) -> None:
        self.config = config
        self.grid = ScaleGrid(config)
        self._on_haptic_tick = on_haptic_tick

        self._tracks: dict[int, _FingerTrack] = {}
        self._slot_owner: list[Optional[int]] = [None] * self.MAX_VOICES
        self._trigger_counter: int = 0

        self.sustain_engaged: bool = False
        self._last_haptic_t: float = 0.0

        # Mono legato state
        self._mono_trigger_seq: int = 0
        self._mono_last_active: bool = False
        self._mono_freq_midi: Optional[float] = None
        self._mono_last_t: float = 0.0

        # Latest resolved outputs (indexed by slot)
        self._latest_outputs: list[VoiceOutput] = []

    def reset(self) -> None:
        self._tracks.clear()
        self._slot_owner = [None] * self.MAX_VOICES
        self.sustain_engaged = False
        self._mono_last_active = False
        self._mono_freq_midi = None
        self._latest_outputs = []

    def set_sustain(self, engaged: bool) -> list[VoiceOutput]:
        """Engage or release Sustain / Sostenuto pedal."""
        engaged = bool(engaged)
        if engaged == self.sustain_engaged:
            return self._latest_outputs
        self.sustain_engaged = engaged

        if engaged and self.config.sustain_mode == "sostenuto":
            # Latch ONLY fingers currently down right now
            for tr in self._tracks.values():
                if tr.active:
                    tr.sustained = True
        elif not engaged:
            # Release all sustained (lifted) voices
            to_drop = [fid for fid, tr in self._tracks.items() if tr.sustained and not tr.active]
            for fid in to_drop:
                self._release_track(fid)
            for tr in self._tracks.values():
                tr.sustained = False

        self._latest_outputs = self._build_outputs(time.perf_counter())
        return self._latest_outputs

    def _allocate_slot(self, finger_id: int) -> int:
        # 1. Free slot
        for i, owner in enumerate(self._slot_owner):
            if owner is None:
                self._slot_owner[i] = finger_id
                return i
        # 2. Steal oldest sustained (lifted) slot first
        sustained_tracks = [tr for tr in self._tracks.values() if tr.sustained and not tr.active]
        if sustained_tracks:
            victim = min(sustained_tracks, key=lambda t: t.born_t)
            slot = victim.slot
            self._tracks.pop(victim.finger_id, None)
            self._slot_owner[slot] = finger_id
            return slot
        # 3. Steal oldest active slot
        victim = min(self._tracks.values(), key=lambda t: t.born_t)
        slot = victim.slot
        self._tracks.pop(victim.finger_id, None)
        self._slot_owner[slot] = finger_id
        return slot

    def _release_track(self, finger_id: int) -> None:
        tr = self._tracks.pop(finger_id, None)
        if tr is not None and 0 <= tr.slot < self.MAX_VOICES:
            if self._slot_owner[tr.slot] == finger_id:
                self._slot_owner[tr.slot] = None

    def _map_surface_xy(self, raw_x: float, raw_y: float) -> tuple[float, float]:
        mx = _clamp(self.config.edge_margin_x, 0.0, 0.15)
        my = _clamp(self.config.edge_margin_y, 0.0, 0.15)
        x = _clamp((raw_x - mx) / max(0.1, 1.0 - 2.0 * mx), 0.0, 1.0)
        y = _clamp((raw_y - my) / max(0.1, 1.0 - 2.0 * my), 0.0, 1.0)
        return x, y

    def calibrate_pressure(self, z_raw: float, direct_z: bool = False) -> float:
        """Map fused trackpad pressure metric into expressive Z in [0..1]."""
        if direct_z:
            return _clamp(z_raw, 0.0, 1.0)
        lo = self.config.z_floor
        hi = max(lo + 0.15, self.config.z_ceil)
        norm = _clamp((z_raw - lo) / (hi - lo), 0.0, 1.0)
        # Keep a whisper floor (0.04) once a finger genuinely touches the glass so flautando speaks cleanly
        shaped = norm ** _clamp(self.config.z_gamma, 0.4, 2.5)
        return _clamp(0.04 + 0.96 * shaped, 0.0, 1.0) if z_raw > lo * 0.65 else 0.0

    def _is_palm(self, touch: RawTouch) -> bool:
        if not self.config.palm_rejection or touch.direct_z:
            return False
        # Never retroactively drop an already-tracked valid finger unless absurdly huge
        if touch.finger_id in self._tracks:
            return touch.major_mm > self.config.palm_max_mm * 1.45
        if touch.major_mm > self.config.palm_max_mm:
            return True
        if touch.z_raw > max(6.8, self.config.z_ceil * 2.8):
            return True
        return False

    def _maybe_fire_haptic(self, tr: _FingerTrack, now: float) -> None:
        mode = self.config.haptic_frets
        if mode == "off" or self._on_haptic_tick is None:
            return
        nearest_m, grid_idx, is_root = self.grid.nearest_note(tr.raw_midi)
        if tr.last_fret_idx is None:
            tr.last_fret_idx = grid_idx
            return
        if grid_idx == tr.last_fret_idx:
            return
        # Hysteresis deadband: must actually pass into the interior of the new scale degree
        # (within 0.36 semitones of the new note center) so sitting on a boundary never buzzes!
        if abs(tr.raw_midi - nearest_m) > 0.36:
            return
        tr.last_fret_idx = grid_idx
        if mode == "root" and not is_root:
            return
        if now - self._last_haptic_t >= 0.045:
            self._last_haptic_t = now
            try:
                self._on_haptic_tick(is_root)
            except Exception:
                pass

    def _update_rounding(self, tr: _FingerTrack, dt: float, breaking: bool) -> None:
        """Apply continuous pitch-rounding algorithm for this finger."""
        cfg = self.config
        mode = cfg.rounding_mode
        rate = _clamp(cfg.round_rate, 0.0, 1.0)

        # If lifting finger and Release Pitch Lock is enabled: freeze raw pitch updates
        # and optionally apply gentle Release Rounding so the tail resolves cleanly!
        if breaking and cfg.release_pitch_lock:
            tr.pitch_frozen = True
            if cfg.release_rounding > 0.01 and mode != "unrounded":
                target_m, _, _ = self.grid.nearest_note(tr.rounded_midi)
                tau = 0.04 + 0.25 * (1.0 - _clamp(cfg.release_rounding, 0.0, 1.0))
                alpha = 1.0 - math.exp(-dt / max(0.008, tau))
                tr.rounded_midi += alpha * (target_m - tr.rounded_midi)
            return

        if mode == "unrounded" or rate <= 0.001:
            tr.rounded_midi = tr.raw_midi
            return

        nearest_m, _, _ = self.grid.nearest_note(tr.raw_midi)

        if mode == "round_initial":
            # Lock initial offset at touchdown (once finger settles ~8ms, or immediately on first frame)
            if not tr.initial_locked:
                tr.initial_offset = _clamp(nearest_m - tr.raw_midi, -1.5, 1.5) * rate
                tr.landing_raw_midi = tr.raw_midi
                tr.initial_locked = True
            else:
                # If the player glided far (>0.65 st) from their landing note and then slowed down
                # without vibrato, smoothly re-center offset onto the destination scale note!
                dist_from_landing = abs(tr.raw_midi - tr.landing_raw_midi)
                if dist_from_landing > 0.65 and abs(tr.vel_semi) < 1.2 and tr.vib_energy < 0.22:
                    desired_offset = nearest_m - tr.raw_midi
                    tau = 0.025 + 0.22 * (1.0 - rate)
                    alpha = 1.0 - math.exp(-dt / tau)
                    tr.initial_offset += alpha * (desired_offset - tr.initial_offset)
            tr.rounded_midi = tr.raw_midi + tr.initial_offset
            return

        # Dynamic Continuous Rounding or Round-via-Y
        eff_rate = rate
        if mode == "round_y":
            # Bottom of trackpad (Y=0) -> full rounding; top of trackpad (Y->1) -> pure fretless!
            y_factor = _clamp(1.0 - tr.y * 1.15, 0.0, 1.0)
            eff_rate = rate * y_factor

        if not tr.initial_locked:
            # Clean touchdown snap proportional to eff_rate
            tr.rounded_midi = tr.raw_midi + (nearest_m - tr.raw_midi) * eff_rate
            tr.initial_locked = True
            return

        # Follow raw finger motion directly first, then apply intelligent magnetic pull!
        delta_raw = tr.raw_midi - tr.prev_raw_midi
        tr.rounded_midi += delta_raw

        # Smart glide & vibrato yielding:
        # 1. Fast glissando -> rounding yields so glides NEVER staircase/ratchet
        glide_yield = 1.0 - _smoothstep(1.8, 6.0, abs(tr.vel_semi))
        # 2. Active vibrato -> rounding relaxes so expressive pitch oscillation stays natural
        vib_yield = 1.0 - 0.85 * _clamp(tr.vib_energy, 0.0, 1.0)

        pull_strength = eff_rate * glide_yield * vib_yield
        if pull_strength > 0.002:
            target_m, _, _ = self.grid.nearest_note(tr.rounded_midi)
            if pull_strength >= 0.985:
                tr.rounded_midi = target_m
            else:
                # Nonlinear magnetic pull time constant: gentle at low rate, crisp snap at high rate
                tau = 0.012 + 0.34 * ((1.0 - pull_strength) ** 1.65)
                alpha = 1.0 - math.exp(-dt / tau)
                tr.rounded_midi += alpha * (target_m - tr.rounded_midi)

    def process_frame(self, touches: list[RawTouch], now: Optional[float] = None) -> list[VoiceOutput]:
        """Process one full multitouch frame (all fingers currently on the trackpad)."""
        if now is None:
            now = time.perf_counter()

        self.grid.sync(self.config)
        cfg = self.config

        seen_ids: set[int] = set()

        # Scale One-Euro stationary smoothing gently when zoomed out to 4–8 octaves so held notes stay rock-solid
        x_min_cut = max(1.15, 2.4 * math.sqrt(2.0 / max(2.0, cfg.octave_span)))
        x_beta = 22.0 * (2.0 / max(1.5, cfg.octave_span)) ** 0.35

        for touch in touches:
            # Ignore completely inactive / out-of-range states that aren't even tracked
            if touch.state in (0, 1, 2) and touch.finger_id not in self._tracks:
                continue
            if self._is_palm(touch):
                continue

            fid = touch.finger_id
            breaking = touch.state in (5, 6, 7)
            if breaking and fid not in self._tracks:
                continue

            seen_ids.add(fid)
            sx, sy = self._map_surface_xy(touch.x, touch.y)
            z_cal = 0.0 if breaking else self.calibrate_pressure(touch.z_raw, direct_z=touch.direct_z)

            tr = self._tracks.get(fid)
            if tr is None:
                if breaking or z_cal <= 0.001:
                    continue
                slot = self._allocate_slot(fid)
                self._trigger_counter += 1

                # Split mode: left region becomes bass voice with optional alternate preset
                if cfg.split_enabled and sx < cfg.split_point:
                    zone = "bass"
                    preset_ov = cfg.split_bass_preset_id
                else:
                    zone = "main"
                    preset_ov = -1

                tr = _FingerTrack(
                    finger_id=fid,
                    slot=slot,
                    trigger_seq=self._trigger_counter,
                    born_t=now,
                    last_t=now,
                    zone=zone,
                    preset_override=preset_ov,
                    x_filter=OneEuroFilter(min_cutoff=x_min_cut, beta=x_beta),
                )
                tr.x = tr.x_filter.filter(sx, now)
                tr.y = tr.y_filter.filter(sy, now)
                tr.z = tr.z_filter.filter(z_cal, now)
                tr.prev_z = tr.z
                tr.peak_z_initial = tr.z
                tr.strike_vel = _clamp(0.28 + 0.72 * (tr.z ** 0.7), 0.15, 1.0)

                raw_m = self._surface_x_to_zone_midi(tr.x, tr.zone)
                tr.raw_midi = raw_m
                tr.prev_raw_midi = raw_m
                tr.rounded_midi = raw_m
                self._update_rounding(tr, 0.008, breaking=False)
                # Initialize fret index without firing a spurious tick on landing
                _, g_idx, _ = self.grid.nearest_note(tr.raw_midi)
                tr.last_fret_idx = g_idx
                self._tracks[fid] = tr
                continue

            # Existing tracked finger
            dt = max(1e-4, min(0.10, now - tr.last_t))
            tr.last_t = now
            tr.active = not breaking
            if self.sustain_engaged and cfg.sustain_mode == "sustain":
                tr.sustained = True

            # Detect rapid lift-off Z drop BEFORE updating X (prevents capacitive centroid chirp!)
            dz_dt = (z_cal - tr.prev_z) / dt
            tr.prev_z = z_cal
            lifting_fast = breaking or (z_cal < 0.09 and dz_dt < -1.8)

            # Update Z & initial touchdown velocity during first 18 ms
            tr.z = tr.z_filter.filter(z_cal, now)
            if now - tr.born_t <= 0.018:
                tr.peak_z_initial = max(tr.peak_z_initial, tr.z)
                rise_boost = _clamp(dz_dt * 0.04, 0.0, 0.45)
                tr.strike_vel = _clamp(max(tr.strike_vel, 0.25 + 0.75 * tr.peak_z_initial + rise_boost), 0.15, 1.0)

            if not (lifting_fast and cfg.release_pitch_lock):
                tr.pitch_frozen = False
                tr.x_filter.min_cutoff = x_min_cut
                tr.x_filter.beta = x_beta
                prev_x, prev_y = tr.x, tr.y
                tr.x = tr.x_filter.filter(sx, now)
                tr.y = tr.y_filter.filter(sy, now)
                tr.slide_speed = math.hypot((tr.x - prev_x) / dt, (tr.y - prev_y) / dt)

                tr.prev_raw_midi = tr.raw_midi
                tr.raw_midi = self._surface_x_to_zone_midi(tr.x, tr.zone)

                inst_vel = (tr.raw_midi - tr.prev_raw_midi) / dt
                tr.vel_semi += (1.0 - math.exp(-dt / 0.020)) * (inst_vel - tr.vel_semi)

                # Smart vibrato reversal detector (2..14 Hz oscillations)
                v_sign = 1 if tr.vel_semi > 0.35 else (-1 if tr.vel_semi < -0.35 else 0)
                if v_sign != 0 and tr.last_vel_sign != 0 and v_sign != tr.last_vel_sign:
                    interval = now - tr.last_reversal_t
                    if 0.032 <= interval <= 0.28:
                        tr.vib_energy = min(1.0, tr.vib_energy + 0.55)
                    tr.last_reversal_t = now
                elif v_sign != 0 and tr.last_vel_sign == 0:
                    tr.last_reversal_t = now
                if v_sign != 0:
                    tr.last_vel_sign = v_sign
                tr.vib_energy *= math.exp(-dt / 0.24)

                self._maybe_fire_haptic(tr, now)

            self._update_rounding(tr, dt, breaking=lifting_fast)

            if breaking:
                if tr.sustained and self.sustain_engaged:
                    tr.active = False
                    tr.z = max(tr.z, 0.28)
                else:
                    self._release_track(fid)

        # Clean up any previously tracked finger absent from this frame
        missing = [fid for fid in list(self._tracks.keys()) if fid not in seen_ids]
        for fid in missing:
            tr = self._tracks[fid]
            if self.sustain_engaged and (cfg.sustain_mode == "sustain" or tr.sustained):
                tr.active = False
                tr.sustained = True
                tr.pitch_frozen = True
                tr.z = max(0.24, tr.z)
            else:
                self._release_track(fid)

        self._latest_outputs = self._build_outputs(now)
        return self._latest_outputs

    def _surface_x_to_zone_midi(self, x: float, zone: str) -> float:
        cfg = self.config
        if not cfg.split_enabled:
            return self.grid.x_to_midi(x, cfg)
        sp = _clamp(cfg.split_point, 0.18, 0.55)
        if zone == "bass":
            local_x = _clamp(x / sp, 0.0, 1.0)
            # Left zone spans 1 octave shifted by split_octave_offset
            return cfg.base_midi + cfg.split_octave_offset * 12.0 + local_x * 12.0
        local_x = _clamp((x - sp) / max(0.2, 1.0 - sp), 0.0, 1.0)
        return self.grid.x_to_midi(local_x, cfg)

    def _zone_midi_to_surface_x(self, midi: float, zone: str) -> float:
        cfg = self.config
        if not cfg.split_enabled:
            return self.grid.midi_to_x(midi, cfg)
        sp = _clamp(cfg.split_point, 0.18, 0.55)
        if zone == "bass":
            bass_base = cfg.base_midi + cfg.split_octave_offset * 12.0
            local_x = _clamp((midi - bass_base) / 12.0, 0.0, 1.0)
            return local_x * sp
        local_x = self.grid.midi_to_x(midi, cfg)
        return sp + local_x * (1.0 - sp)

    def _build_outputs(self, now: float) -> list[VoiceOutput]:
        cfg = self.config
        active_tracks = list(self._tracks.values())

        # Mono / Legato collapse mode: sing through slot 0 with smooth portamento!
        if cfg.mono_mode:
            if not active_tracks:
                self._mono_last_active = False
                self._mono_freq_midi = None
                return []

            # Most recently touched active finger takes priority (fallback to sustained)
            live = [t for t in active_tracks if t.active] or active_tracks
            lead = max(live, key=lambda t: t.born_t)

            if not self._mono_last_active:
                self._mono_trigger_seq += 1
                self._mono_freq_midi = lead.rounded_midi
                self._mono_last_t = now
            else:
                dt = max(1e-4, min(0.1, now - self._mono_last_t))
                self._mono_last_t = now
                glide_s = max(0.001, cfg.mono_glide_ms * 0.001)
                if self._mono_freq_midi is None:
                    self._mono_freq_midi = lead.rounded_midi
                else:
                    alpha = 1.0 - math.exp(-dt / glide_s)
                    self._mono_freq_midi += alpha * (lead.rounded_midi - self._mono_freq_midi)
            self._mono_last_active = True

            m = self._mono_freq_midi
            hz = midi_to_hz(m, cfg.a4_hz)
            name, cents = midi_to_name(m)
            return [
                VoiceOutput(
                    slot=0,
                    finger_id=lead.finger_id,
                    active=True,
                    sustained=lead.sustained and not lead.active,
                    x=lead.x,
                    rounded_x=self._zone_midi_to_surface_x(m, "main"),
                    y=lead.y,
                    z=lead.z,
                    raw_midi=lead.raw_midi,
                    midi=m,
                    freq_hz=hz,
                    note_name=name,
                    cents=cents,
                    rounding_pull_cents=(m - lead.raw_midi) * 100.0,
                    strike_vel=lead.strike_vel,
                    pan=(lead.x * 2.0 - 1.0) * 0.85,
                    slide_speed=lead.slide_speed,
                    trigger_seq=self._mono_trigger_seq,
                    preset_override=-1,
                    zone="main",
                    vibrato=lead.vib_energy,
                )
            ]

        self._mono_last_active = False
        self._mono_freq_midi = None
        outputs: list[VoiceOutput] = []
        for tr in active_tracks:
            hz = midi_to_hz(tr.rounded_midi, cfg.a4_hz)
            name, cents = midi_to_name(tr.rounded_midi)
            outputs.append(
                VoiceOutput(
                    slot=tr.slot,
                    finger_id=tr.finger_id,
                    active=True,
                    sustained=tr.sustained and not tr.active,
                    x=tr.x,
                    rounded_x=self._zone_midi_to_surface_x(tr.rounded_midi, tr.zone),
                    y=tr.y,
                    z=tr.z,
                    raw_midi=tr.raw_midi,
                    midi=tr.rounded_midi,
                    freq_hz=hz,
                    note_name=name,
                    cents=cents,
                    rounding_pull_cents=(tr.rounded_midi - tr.raw_midi) * 100.0,
                    strike_vel=tr.strike_vel,
                    pan=(tr.x * 2.0 - 1.0) * 0.85,
                    slide_speed=tr.slide_speed,
                    trigger_seq=tr.trigger_seq,
                    preset_override=tr.preset_override,
                    zone=tr.zone,
                    vibrato=tr.vib_energy,
                )
            )
        outputs.sort(key=lambda v: v.slot)
        return outputs

    @property
    def latest_outputs(self) -> list[VoiceOutput]:
        return self._latest_outputs
