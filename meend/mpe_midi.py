"""Spec-compliant CoreMIDI MPE (MIDI Polyphonic Expression) virtual controller bridge."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from .pitch_engine import VoiceOutput

logger = logging.getLogger(__name__)

try:
    import rtmidi
except Exception:  # pragma: no cover
    rtmidi = None


@dataclass
class _MpeChannelState:
    channel: int          # 1..15 (MIDI channels 2..16, Lower Zone member channels)
    finger_id: int
    base_note: int        # 0..127 integer MIDI note sent in Note-On
    last_bend: int = 8192
    last_pressure: int = -1
    last_cc74: int = -1
    last_used_seq: int = 0


class CoreMidiMpeBridge:
    """Turns the MacBook trackpad into a 15-voice hardware-grade MPE virtual controller.

    Protocol (MIDI MPE Specification v1.0, Lower Zone):
      - Master Channel: Channel 1 (0x00) -> MCM (RPN 00 06 = 15), Sustain CC64
      - Member Channels: Channels 2..16 (0x01..0x0F) -> 1 dedicated channel per active finger!
        * Note-On with initial strike velocity (from dZ/dt)
        * Continuous 14-bit Per-Note Pitch Bend (+/-48 semitones default)
        * Continuous Per-Note Channel Pressure (Aftertouch 0xD0) from Z
        * Continuous Per-Note Slide/Timbre (CC74) from Y
    """

    MEMBER_CHANNELS = tuple(range(1, 16))  # 0-based channels 1..15 (MIDI 2..16)

    def __init__(
        self,
        port_name: str = "Meend (MPE)",
        bend_range: int = 48,
        send_hook: Optional[Callable[[list[int]], None]] = None,
    ) -> None:
        self._port_name = port_name
        self.bend_range = max(2, min(96, int(bend_range)))
        self._send_hook = send_hook
        self._midi_out = None
        self._enabled = False
        self._lock = threading.Lock()
        self.available = (rtmidi is not None) or (send_hook is not None)

        self._active_by_finger: dict[int, _MpeChannelState] = {}
        self._free_channels: list[int] = list(self.MEMBER_CHANNELS)
        self._seq: int = 0
        self._sustain_sent: bool = False

    def _emit(self, msg: list[int]) -> None:
        if self._send_hook is not None:
            self._send_hook(msg)
            return
        if self._midi_out is not None:
            try:
                self._midi_out.send_message(msg)
            except Exception:
                pass

    def _send_mpe_configuration(self) -> None:
        """Send MPE Lower Zone MCM (15 member channels) and Pitch Bend Sensitivity RPN."""
        # Lower Zone MCM on Master Channel 1 (0xB0): RPN 00 06, Data Entry MSB = 15
        self._emit([0xB0, 101, 0])
        self._emit([0xB0, 100, 6])
        self._emit([0xB0, 6, len(self.MEMBER_CHANNELS)])
        self._emit([0xB0, 101, 127])
        self._emit([0xB0, 100, 127])

        # Set Pitch Bend Range (RPN 00 00) on all member channels (and Master Ch 1 -> +/-2)
        for ch in self.MEMBER_CHANNELS:
            self._emit([0xB0 | ch, 101, 0])
            self._emit([0xB0 | ch, 100, 0])
            self._emit([0xB0 | ch, 6, self.bend_range])
            self._emit([0xB0 | ch, 38, 0])
            self._emit([0xB0 | ch, 101, 127])
            self._emit([0xB0 | ch, 100, 127])

    def start(self) -> bool:
        if not self.available:
            return False
        with self._lock:
            if self._send_hook is not None:
                self._enabled = True
                self._send_mpe_configuration()
                return True
            if self._midi_out is not None:
                self._enabled = True
                self._send_mpe_configuration()
                return True
            try:
                mo = rtmidi.MidiOut()
                mo.open_virtual_port(self._port_name)
                self._midi_out = mo
                self._enabled = True
                self._send_mpe_configuration()
                logger.info("Opened CoreMIDI MPE virtual port '%s' (±%d st)", self._port_name, self.bend_range)
                return True
            except Exception as exc:  # pragma: no cover
                logger.warning("Could not open CoreMIDI MPE port: %s", exc)
                self._midi_out = None
                self._enabled = False
                return False

    def set_enabled(self, enabled: bool) -> bool:
        if enabled:
            return self.start()
        with self._lock:
            if self._enabled:
                self._all_notes_off_locked()
            self._enabled = False
            return True

    def set_bend_range(self, semitones: int) -> None:
        with self._lock:
            self.bend_range = max(2, min(96, int(semitones)))
            if self._enabled:
                self._send_mpe_configuration()

    def send_sustain(self, engaged: bool) -> None:
        with self._lock:
            if not self._enabled:
                return
            engaged = bool(engaged)
            if engaged == self._sustain_sent:
                return
            self._sustain_sent = engaged
            # MPE Master Channel 1 carries global Sustain (CC64)
            self._emit([0xB0, 64, 127 if engaged else 0])

    def _allocate_channel_locked(self) -> int:
        if self._free_channels:
            return self._free_channels.pop(0)
        # LRU channel stealing
        victim_fid, victim = min(self._active_by_finger.items(), key=lambda kv: kv[1].last_used_seq)
        self._emit([0x80 | victim.channel, victim.base_note, 64])
        del self._active_by_finger[victim_fid]
        return victim.channel

    def _encode_pitch_bend(self, delta_semitones: float) -> int:
        norm = max(-1.0, min(1.0, delta_semitones / float(self.bend_range)))
        val = int(round(8192 + norm * 8191))
        return max(0, min(16383, val))

    def update_voices(self, voices: Sequence[VoiceOutput]) -> None:
        """Diff current active voices and emit minimal, high-precision MPE MIDI messages."""
        with self._lock:
            if not self._enabled:
                return

            seen: set[int] = set()
            for v in voices:
                if not v.active:
                    continue
                fid = v.finger_id
                seen.add(fid)
                st = self._active_by_finger.get(fid)

                if st is None:
                    ch = self._allocate_channel_locked()
                    self._seq += 1
                    base_note = max(0, min(127, int(round(v.midi))))
                    st = _MpeChannelState(
                        channel=ch,
                        finger_id=fid,
                        base_note=base_note,
                        last_used_seq=self._seq,
                    )
                    self._active_by_finger[fid] = st

                    # Per MPE spec: set initial Pitch Bend & CC74 BEFORE Note-On!
                    bend = self._encode_pitch_bend(v.midi - base_note)
                    st.last_bend = bend
                    self._emit([0xE0 | ch, bend & 0x7F, (bend >> 7) & 0x7F])

                    cc74 = max(0, min(127, int(round(v.y * 127.0))))
                    st.last_cc74 = cc74
                    self._emit([0xB0 | ch, 74, cc74])

                    vel = max(1, min(127, int(round(v.strike_vel * 127.0))))
                    self._emit([0x90 | ch, base_note, vel])

                    press = max(0, min(127, int(round(v.z * 127.0))))
                    st.last_pressure = press
                    self._emit([0xD0 | ch, press])
                else:
                    ch = st.channel
                    bend = self._encode_pitch_bend(v.midi - st.base_note)
                    if abs(bend - st.last_bend) >= 2:
                        st.last_bend = bend
                        self._emit([0xE0 | ch, bend & 0x7F, (bend >> 7) & 0x7F])

                    cc74 = max(0, min(127, int(round(v.y * 127.0))))
                    if cc74 != st.last_cc74:
                        st.last_cc74 = cc74
                        self._emit([0xB0 | ch, 74, cc74])

                    press = max(0, min(127, int(round(v.z * 127.0))))
                    if press != st.last_pressure:
                        st.last_pressure = press
                        self._emit([0xD0 | ch, press])

            # Release Note-Off for lifted fingers
            lifted = [fid for fid in list(self._active_by_finger.keys()) if fid not in seen]
            for fid in lifted:
                st = self._active_by_finger.pop(fid)
                self._emit([0xD0 | st.channel, 0])
                self._emit([0x80 | st.channel, st.base_note, 64])
                # Return channel to back of free list (round-robin protects release tails!)
                self._free_channels.append(st.channel)

    def _all_notes_off_locked(self) -> None:
        for st in list(self._active_by_finger.values()):
            self._emit([0xD0 | st.channel, 0])
            self._emit([0x80 | st.channel, st.base_note, 64])
        self._active_by_finger.clear()
        self._free_channels = list(self.MEMBER_CHANNELS)
        for ch in self.MEMBER_CHANNELS:
            self._emit([0xB0 | ch, 123, 0])
        if self._sustain_sent:
            self._emit([0xB0, 64, 0])
            self._sustain_sent = False

    def all_notes_off(self) -> None:
        with self._lock:
            if self._enabled:
                self._all_notes_off_locked()

    def close(self) -> None:
        with self._lock:
            if self._enabled:
                self._all_notes_off_locked()
            if self._midi_out is not None:
                try:
                    self._midi_out.close_port()
                except Exception:
                    pass
                self._midi_out = None
            self._enabled = False

    def get_status(self) -> dict:
        with self._lock:
            return {
                "available": self.available,
                "enabled": self._enabled,
                "port_name": self._port_name,
                "bend_range": self.bend_range,
                "active_channels": len(self._active_by_finger),
            }
