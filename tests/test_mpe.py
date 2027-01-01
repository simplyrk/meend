"""Tests for spec-compliant CoreMIDI MPE (MIDI Polyphonic Expression) bridge."""

from __future__ import annotations

from meend.config import AppConfig
from meend.mpe_midi import CoreMidiMpeBridge
from meend.pitch_engine import MeendPitchEngine, RawTouch


def test_mpe_configuration_and_per_finger_channel_expression():
    sent: list[list[int]] = []
    mpe = CoreMidiMpeBridge(bend_range=48, send_hook=sent.append)
    assert mpe.start() is True

    assert [0xB0, 101, 0] in sent
    assert [0xB0, 100, 6] in sent
    assert [0xB0, 6, 15] in sent
    assert [0xB1, 101, 0] in sent
    assert [0xB1, 100, 0] in sent
    assert [0xB1, 6, 48] in sent
    sent.clear()

    cfg = AppConfig(
        rounding_mode="unrounded",
        center_octave=4,
        octave_span=2.0,  # C3(48) .. C5(72)
        edge_margin_x=0.0,
        edge_margin_y=0.0,
    )
    pe = MeendPitchEngine(cfg)

    voices = pe.process_frame(
        [
            RawTouch(1, 3, 0.5, 0.5, z_raw=0.6, direct_z=True),
            RawTouch(2, 3, 19.0 / 24.0, 0.8, z_raw=0.9, direct_z=True),
        ],
        now=1.0,
    )
    mpe.update_voices(voices)

    note_ons = [m for m in sent if (m[0] & 0xF0) == 0x90]
    assert len(note_ons) == 2
    ch1, note1, _ = note_ons[0][0] & 0x0F, note_ons[0][1], note_ons[0][2]
    ch2, note2, _ = note_ons[1][0] & 0x0F, note_ons[1][1], note_ons[1][2]
    assert ch1 != ch2 and ch1 >= 1 and ch2 >= 1
    assert note1 == 60  # C4
    assert note2 == 67  # G4

    assert any(m[0] == (0xB0 | ch1) and m[1] == 74 for m in sent)
    assert any(m[0] == (0xD0 | ch2) and m[1] > 100 for m in sent)

    sent.clear()
    t = 1.0
    for i in range(1, 35):
        t += 0.01
        x = 0.5 + 0.5 * (i / 34.0)
        voices = pe.process_frame(
            [
                RawTouch(1, 4, x, 0.9, z_raw=0.85, direct_z=True),
                RawTouch(2, 4, 19.0 / 24.0, 0.8, z_raw=0.9, direct_z=True),
            ],
            now=t,
        )
        mpe.update_voices(voices)

    bends_ch1 = [m[1] | (m[2] << 7) for m in sent if m[0] == (0xE0 | ch1)]
    assert bends_ch1
    assert abs(bends_ch1[-1] - 10240) < 120

    sent.clear()
    voices = pe.process_frame([RawTouch(2, 4, 19.0 / 24.0, 0.8, z_raw=0.9, direct_z=True)], now=t + 0.02)
    mpe.update_voices(voices)
    assert any(m[0] == (0x80 | ch1) and m[1] == note1 for m in sent)
    assert not any(m[0] == (0x80 | ch2) for m in sent)

    sent.clear()
    mpe.send_sustain(True)
    mpe.send_sustain(False)
    assert [0xB0, 64, 127] in sent
    assert [0xB0, 64, 0] in sent
    mpe.close()
