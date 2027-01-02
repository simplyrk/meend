# Meend

**Continuous 3D X / Y / Z trackpad fingerboard synthesizer and MPE controller for macOS.**

*In Indian classical music, a **meend** is an unbroken, expressive pitch glide between notes.*

Meend turns a MacBook Force Touch trackpad into a fretless polyphonic musical surface combining 120 Hz multi-finger capacitive sensing, center-anchored continuous octave zoom (from macro 0.5-octave microtonal detail all the way out to 8 full octaves squeezed onto the trackpad), adaptive pitch rounding, a native **C++17 physical-modeling DSP core** running in 64-sample CoreAudio blocks (1.33 ms), optional **Taptic Engine micro-frets**, safe **Performance Lock**, and **CoreMIDI MPE** output.

## Requirements

- **macOS** (Apple Silicon or Intel) with a built-in MacBook Trackpad or Magic Trackpad
- **Xcode Command Line Tools** (`clang++`) for compiling the native C++17 DSP library on first run
- **[uv](https://docs.astral.sh/uv/)** (Python 3.12)

## Quick Start

```sh
git clone https://github.com/simplyrk/meend.git
cd meend
uv run meend
```

The Studio HUD opens at <http://127.0.0.1:8766>. For **eyes-free terminal play** (zero visual cues, terminal hotkeys enabled):

```sh
uv run meend --no-browser --lock
```

1. **Engage Trackpad Lock (`L`)** to suppress macOS cursor movement, clicks, scrolling, and 3-finger gestures while playing multi-finger chords and glides. **Press `Esc` anytime** to unlock immediately. *(Requires Accessibility permission for your Terminal app in System Settings → Privacy & Security → Accessibility.)*
2. **Play in 3D (up to 16 simultaneous voices):**
   - **X (Left → Right):** Continuous microtonal pitch across **0.5 to 8.0 octaves** centered around any octave (`C1`–`C7`).
   - **Y (Bottom → Top):** Continuous timbre morphing per instrument (bow position, mute→flare, vowel morph, bridge buzz, FM ratio).
   - **Z (Finger Pressure / Contact Footprint):** Independent per-finger continuous dynamics — whisper *flautando* to *forte*, brass *cuivré*, or bamboo flute physical octave overblow.
3. **Center Octave & Octave Zoom (`[` / `]` and `-` / `=`):**
   - Pick any **Center Octave** (`Oct 1`–`Oct 7`), then **Zoom Out** (`-` or `Zoom` slider / `1 · 2 · 4 · 6 · 8` presets) to squeeze more octaves symmetrically around it — e.g. `Center C5` + `4.0 oct` gives **`C3–C7`** (±2 octaves around C5), and `8.0 oct` fits **`C0–C8`** onto your trackpad so small finger movements reach across the entire orchestra.
4. **Calibrate Z Pressure:** Click **Calibrate Z** once to adapt the whisper floor and forte ceiling to your fingertips (saved locally in `calibration.json`).
5. **Eyes-Closed Taptic Frets:** Cycle **Taptic** (`Off → Root → Scale`) to feel subtle Force Touch actuator micro-ticks when gliding across Root/Sa or scale degrees.

## Core Architecture

### 1. Continuous Pitch Rounding & Touch Kinematics (`meend/pitch_engine.py`)
- **Zoom-Adaptive One-Euro Filter** per finger eliminates stationary capacitive jitter (< 0.3 cents, automatically tightening stability when zoomed out to 4–8 octaves) while keeping sub-2 ms tracking during fast glides and vibrato.
- **Release Pitch Lock** freezes pitch updates during rapid lift-off (`BreakTouch` or steep negative `dZ/dt`), preventing capacitive centroid lift-off chirps.
- **Four Pitch-Rounding Modes:**
  | Mode | Behavior |
  | --- | --- |
  | **Unrounded (Fretless)** | Pure continuous pitch with zero quantization. |
  | **Round Initial** | Captures exact scale pitch at touchdown, then glides and vibrates freely relative to landing (re-centering smoothly after settling from long slides). |
  | **Dynamic Rounding** | Pulls resting fingers smoothly in tune at `Round Rate`, while automatically **yielding during fast glides (no ratcheting)** and **preserving vibrato**. |
  | **Round via Y** | Bottom edge (`Y = 0`) snaps tightly in tune; slide upward (`Y → 1`) to dissolve into pure unquantized fretless bending. |
- **18 Scales & Microtonal Tunings:** 12-TET Chromatic, 5-Limit Just Intonation, Major/Minor/Dorian/Lydian/Pentatonic, **Indian Ragas in 22-Shruti Just Intonation** (*Yamuna Kalyani, Bihag, Yaman, Bhairav, Bhairavi, Darbari Kanada*), **19-TET**, **24-TET Quarter-Tone**, and **Bohlen-Pierce (13-ED3)** — plus **Scale Fold**, **Mono Legato**, **Split Bass**, and **Sustain / Sostenuto**.

### 4. Illustrated Raga & Song Tutorial Mode (`meend/tutorials.py`)
Click **`♫ Learn`** in the HUD to open interactive illustrated lessons drawn directly over the live fingerboard:
- **Bhaja Govindam** (*M.S. Subbulakshmi · Yamuna Kalyani & Mohanam Ragamalika*)
- **Raga Bihag** (*Late-Night Alap & Pakad · 22-Shruti JI*)
- **Raga Yaman** (*Evening Alap · Kalyan Thaat*)
- **Raga Bhairav** (*Dawn Meditation · Komal Re & Dha Andolan*)
- **3D Fretless Cello Essentials** (*Just Intonation X / Y / Z expression*)

Each phrase draws a glowing continuous *meend* glide curve with swara beacons, lyric syllables, directional arrows, real-time intonation feedback, and both **`▶ Phrase`** and hands-free **`▶ Full Song`** modes that glide an animated ghost orb across the surface while playing through the C++ DSP engine.

Render a standalone 1280×720 MP4 visual + audio concert demo for any lesson ([auditions/bhaja-govindam-demo.mp4](auditions/bhaja-govindam-demo.mp4)):

```sh
uv run python scripts/render_visual_demo.py bhaja_govindam
```

### 2. Native C++17 Physical-Modeling DSP Engine (`native/meend_dsp.cpp`)
Compiled natively with `clang++ -O3` and called lock-free (seqlock, zero Python GIL, zero allocations) inside the 64-sample CoreAudio callback (~0.02–0.03 ms per block on Apple Silicon). The callback itself is native as well: PortAudio calls it directly, so the Python interpreter is never on the audio thread.

| # | Instrument | Y-Axis (Timbre) | Z-Axis (Pressure) |
| --- | --- | --- | --- |
| `1` | **Bowed Cello** | *Sul tasto* → *Sul ponticello* (Helmholtz bow profile + 4-mode wood body) | *Flautando* whisper → Rosin *forte* |
| `2` | **Modal Brass** | Cup mute → Orchestral horn → Trumpet flare | Velvet horn → Nonlinear *cuivré* harmonic bloom |
| `3` | **Bamboo Bansuri** | Warm wood → Breathy air-jet chiff | Breath swell → **Physical octave overblow** |
| `4` | **Formant Choir** | Continuous 5-formant vowel morph (**OO → OH → AH → EH → EE**) | Breathy falsetto → Operatic belt |
| `5` | **Glass & Bowl** | Pure crystal harmonica → Tibetan singing bowl (12 coupled modes) | Continuous friction bloom + long shimmer tail |
| `6` | **Fretless Sarod** | Neck pluck → Curved *jawari* bridge buzz | Initial strike velocity + post-pluck slides & e-bow sustain |
| `7` | **Wavefold FM** | Smooth FM ratio morph + ZDF filter resonance | FM index + trigonometric wavefolder + 4-pole ladder |
| `8` | **Celestial Pad** | Hollow organ → Strings → Cathedral halo (10 stereo partials) | Harmonic bloom + ensemble swell |

Master chain includes an **8-channel modulated Hadamard FDN Concert Reverb**, **Stereo Quadrature Micro-Chorus**, built-in **4-String Tanpura / Root Drone**, live stereo WAV recorder, DC blocker, and soft-knee limiter.

### 3. CoreMIDI MPE Virtual Controller (`meend/mpe_midi.py`)
Opens virtual CoreMIDI port **`Meend (MPE)`** implementing MIDI MPE v1.0 Lower Zone (Master Ch 1 + 15 Member Channels 2..16, ±48 semitone 14-bit pitch bend, per-note Z Channel Pressure, per-note Y CC74, and master Sustain CC64) for driving any MPE-capable DAW or synthesizer.

## Shortcuts

| Key | Action |
| --- | --- |
| `L` | Engage / release macOS Trackpad Performance Lock |
| `Esc` | Instant unlock (works globally while locked) |
| `Space` | Sustain / Sostenuto pedal |
| `1` – `8` | Switch instrument |
| `[` / `]` | Shift Center Octave down / up (`Oct 1`–`Oct 7`) |
| `-` / `=` | Zoom Out (more octaves, up to `8.0`) / Zoom In (down to `0.5`) |
| `N` | Toggle 4-string Tanpura drone ON / OFF (`D` in `--no-browser` mode) |
| `R` | Cycle pitch-rounding mode |
| `A` – `K` | 1-octave keyboard audition fallback (mouse drag on canvas also works) |

## Full-Parity Studio & Composer CLI (`meend`)

Every Studio HUD setting — instruments, 21 scales/ragas + arbitrary custom microtonal tunings, A4 reference pitch, attack/release envelopes, pitch rounding, mono legato, split keyboard zones, sustain/sostenuto pedal, multi-point pitch-bend/*gamaka* curves, multi-track layering, and 4-string Tanpura — is controllable directly from the CLI:

```sh
# Inspect all instruments, ragas/scales, rounding modes, lessons & notation (LLM-ready JSON)
uv run meend list --json

# List CoreAudio output devices and inspect/update saved studio configuration
uv run meend devices
uv run meend config show
uv run meend config set root_note=A scale=raga_nattai_kurinji drone_enabled=true

# Launch live trackpad studio preconfigured directly from the CLI (eyes-free or with HUD)
uv run meend serve --no-browser --lock \
  --instrument bansuri_flute --scale raga_nattai_kurinji --root A --octave 3 \
  --tanpura --rounding-mode round_initial --haptic-frets scale

# Render Nattai / Kurinji (Sa = A) with portamento & pitch-bend curves in 96 kHz / 24-bit WAV
uv run meend render \
  --instrument bansuri_flute --scale raga_nattai_kurinji --root A --octave 3 \
  --tanpura --hires \
  --notes "Sa:1.0 ga:1.1@curve=meend,bend=-40..0..14..0 Ma:0.8 Pa:1.2 Ni:1.1@bend=-32..0..16..0 Sa':1.6 -> Ni:0.7 Dha:0.9 Pa:0.9 Ma:0.7 Ga:1.4@bend=32..0..20..-8..0 Re:0.8 Sa:1.8" \
  -o nattai-kurinji-96k.wav

# Render a multi-track JSON score (left-hand drone bed + lead bansuri/cello + Tanpura) & audition live (--play)
uv run meend render --score auditions/nattai-kurinji-A.json --hires -o nattai-kurinji-A-96k.wav --play

# Render with a custom microtonal scale and 432 Hz reference WITHOUT Tanpura (32-bit float WAV)
uv run meend render \
  --instrument vocal_choir --custom-scale "1/1, 9/8, 6/5, 5/4, 4/3, 3/2, 5/3, 15/8" --root A --a4 432 \
  --no-tanpura --bit-depth 32 \
  --notes "SUS_ON [A2 E3]:2.0@z=0.35 [A3 C4 E4]:2.5@z=0.25..0.85,y=0.2..0.8 SUS_OFF" \
  -o choir.wav

# Pipe a structured single- or multi-track JSON score from an LLM via stdin
cat score.json | uv run meend render --stdin --hires -o raga.wav --json

# Render any built-in tutorial song directly to Hi-Res WAV
uv run meend render --lesson bhaja_govindam --hires -o bhaja-govindam-96k.wav
```

A flag replaces what a score or lesson says for the whole piece (`--bpm`, `--root`, `--instrument` and the rest). What a single section, track or lesson phrase says for itself stays; only `--no-tanpura` reaches those too.

## Sound Check, Tests & Packaging

Render the offline expressive showcase ([auditions/meend-showcase.wav](auditions/meend-showcase.wav)):

```sh
uv run python scripts/render_auditions.py
```

Run tests, syntax checks, and build distributable sdist/wheel packages:

```sh
uv run --locked pytest -q
node --check web/app.js
uv build
```

## Notes & License

- Independent open-source project inspired by continuous-pitch multi-dimensional fingerboard instruments; unaffiliated with any hardware manufacturer or Apple Inc.
- Uses macOS's `MultitouchSupport.framework` locally via `ctypes` for raw multi-finger touch coordinates (unsandboxed local execution).
- Licensed under the [MIT License](LICENSE).
