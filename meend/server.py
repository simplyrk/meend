"""FastAPI + WebSocket runtime uniting Trackpad, Pitch Rounding, C++ DSP, CoreAudio & MPE."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import __version__
from .audio_engine import MeendAudioEngine, list_output_devices
from .config import (
    AppConfig,
    INSTRUMENTS,
    INSTRUMENT_BY_KEY,
    NOTE_NAMES,
    ROUNDING_MODES,
    SCALES,
    WEB_DIR,
)
from .dsp_bridge import NativeMeendSynth
from .mpe_midi import CoreMidiMpeBridge
from .pitch_engine import MeendPitchEngine, RawTouch, VoiceOutput
from .trackpad import MacTrackpadReader, TrackpadCaptureLock
from .tutorials import TutorialSession, list_lessons_summary

logger = logging.getLogger(__name__)


class ConfigPatchRequest(BaseModel):
    output_device: Optional[int] = None
    master_volume: Optional[float] = None
    muted: Optional[bool] = None
    preset: Optional[str] = None
    split_bass_preset: Optional[str] = None
    brightness: Optional[float] = None
    z_sensitivity: Optional[float] = None
    attack_ms: Optional[float] = None
    release_ms: Optional[float] = None
    reverb_wet: Optional[float] = None
    reverb_size: Optional[float] = None
    chorus_wet: Optional[float] = None
    stereo_width: Optional[float] = None
    root_note: Optional[str] = None
    center_octave: Optional[int] = None
    octave_span: Optional[float] = None
    scale: Optional[str] = None
    scale_fold: Optional[bool] = None
    a4_hz: Optional[float] = None
    rounding_mode: Optional[str] = None
    round_rate: Optional[float] = None
    release_pitch_lock: Optional[bool] = None
    release_rounding: Optional[float] = None
    mono_mode: Optional[bool] = None
    mono_glide_ms: Optional[float] = None
    split_enabled: Optional[bool] = None
    split_point: Optional[float] = None
    split_octave_offset: Optional[int] = None
    sustain_mode: Optional[str] = None
    z_floor: Optional[float] = None
    z_ceil: Optional[float] = None
    z_gamma: Optional[float] = None
    palm_rejection: Optional[bool] = None
    palm_max_mm: Optional[float] = None
    haptic_frets: Optional[str] = None
    haptic_actuation_id: Optional[int] = None
    drone_enabled: Optional[bool] = None
    drone_volume: Optional[float] = None
    mpe_enabled: Optional[bool] = None
    mpe_bend_range: Optional[int] = None


class VirtualTouchRequest(BaseModel):
    finger_id: int = 1001
    active: bool = True
    x: float = 0.5
    y: float = 0.5
    z: float = 0.7


class SustainRequest(BaseModel):
    engaged: bool


class LockRequest(BaseModel):
    engaged: bool


class TutorialStartRequest(BaseModel):
    lesson_id: str
    auto_play_full: bool = False


class TutorialDemoRequest(BaseModel):
    full_song: bool = False
    from_start: bool = False


class TutorialPhraseRequest(BaseModel):
    phrase_index: int


class TutorialLoopRequest(BaseModel):
    enabled: bool


class PressureCalibrator:
    """Two-stage 3-second trackpad Z-pressure calibrator (soft whisper -> firm forte)."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self.active = False
        self.stage = "idle"  # idle | soft | firm | done
        self.started_t = 0.0
        self.stage_started_t = 0.0
        self.soft_samples: list[float] = []
        self.firm_samples: list[float] = []
        self.last_raw_z = 0.0
        self.message = ""

    def start(self) -> dict:
        with self._lock:
            now = time.perf_counter()
            self.active = True
            self.stage = "soft"
            self.started_t = now
            self.stage_started_t = now
            self.soft_samples.clear()
            self.firm_samples.clear()
            self.message = "Rest one fingertip VERY LIGHTLY on the trackpad…"
            return self._status_locked()

    def cancel(self) -> dict:
        with self._lock:
            self.active = False
            self.stage = "idle"
            self.message = ""
            return self._status_locked()

    def feed(self, touches: list[RawTouch], now: float) -> bool:
        """Consume raw touches during calibration. Returns True if calibration just completed."""
        with self._lock:
            if not self.active:
                return False
            vals = [t.z_raw for t in touches if t.state in (3, 4) and not t.direct_z and t.z_raw > 0.05]
            if vals:
                z = max(vals)
                self.last_raw_z = z
                if self.stage == "soft":
                    self.soft_samples.append(z)
                    if len(self.soft_samples) >= 35 or (len(self.soft_samples) >= 12 and now - self.stage_started_t > 2.0):
                        self.stage = "firm"
                        self.stage_started_t = now
                        self.message = "Now press FIRMLY into the trackpad (forte!)…"
                elif self.stage == "firm":
                    self.firm_samples.append(z)
                    if len(self.firm_samples) >= 35 or (len(self.firm_samples) >= 12 and now - self.stage_started_t > 2.0):
                        self._finalize_locked()
                        return True
            return False

    def apply_now(self) -> dict:
        with self._lock:
            if not self.active:
                return self._status_locked()
            self._finalize_locked()
            return self._status_locked()

    def _finalize_locked(self) -> None:
        if self.soft_samples:
            soft = float(np.percentile(self.soft_samples, 20))
        else:
            soft = self.config.z_floor
        if self.firm_samples:
            firm = float(np.percentile(self.firm_samples, 88))
        else:
            firm = max(soft + 1.2, self.config.z_ceil)

        if firm < soft + 0.35:
            firm = soft + 0.85

        self.config.z_floor = round(max(0.10, soft), 3)
        self.config.z_ceil = round(max(self.config.z_floor + 0.35, firm), 3)
        self.config.save()
        self.active = False
        self.stage = "done"
        self.message = f"Calibrated Z range: {self.config.z_floor:.2f} → {self.config.z_ceil:.2f}"

    def get_status(self) -> dict:
        with self._lock:
            return self._status_locked()

    def _status_locked(self) -> dict:
        return {
            "active": self.active,
            "stage": self.stage,
            "soft_count": len(self.soft_samples),
            "firm_count": len(self.firm_samples),
            "target_count": 35,
            "last_raw_z": round(self.last_raw_z, 3),
            "z_floor": self.config.z_floor,
            "z_ceil": self.config.z_ceil,
            "message": self.message,
        }


class MeendRuntime:
    """Core orchestrator uniting Trackpad -> Pitch Rounding -> C++ DSP -> CoreAudio & MPE."""

    def __init__(
        self,
        start_hardware: bool = True,
        auto_lock: bool = False,
        config_overrides: Optional[dict[str, Any]] = None,
    ) -> None:
        self.start_hardware = start_hardware
        self.auto_lock = auto_lock
        self.config = AppConfig.load()
        if config_overrides:
            for k, v in config_overrides.items():
                if v is not None and hasattr(self.config, k):
                    setattr(self.config, k, v)

        self.synth = NativeMeendSynth(sample_rate=self.config.sample_rate)
        self.audio = MeendAudioEngine(config=self.config, synth=self.synth)
        self.mpe = CoreMidiMpeBridge(bend_range=self.config.mpe_bend_range)
        self.calibrator = PressureCalibrator(self.config)

        self._state_lock = threading.Lock()
        self._hw_touches: list[RawTouch] = []
        self._virtual_touches: dict[int, RawTouch] = {}

        self.trackpad = MacTrackpadReader(on_frame=self._on_trackpad_frame)
        self.capture_lock = TrackpadCaptureLock(on_unlock=self._on_lock_changed)

        self.pitch_engine = MeendPitchEngine(
            config=self.config,
            on_haptic_tick=self._on_haptic_tick,
        )
        self.tutorial = TutorialSession(
            on_demo_touch=self._on_demo_touch,
            on_apply_lesson_config=self._apply_tutorial_config,
        )

        # Latest voices for HUD broadcast
        self._latest_voices: list[VoiceOutput] = []
        self._clients: set[WebSocket] = set()
        self._clients_lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._hud_dirty = threading.Event()

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def _on_haptic_tick(self, is_root: bool) -> None:
        self.trackpad.fire_haptic(is_root=is_root, actuation_id=self.config.haptic_actuation_id)

    def _on_lock_changed(self) -> None:
        self._hud_dirty.set()

    def _on_demo_touch(self, active: bool, x: float, y: float, z: float) -> None:
        self.set_virtual_touch(TutorialSession.DEMO_FINGER_ID, active, x, y, z)

    def _apply_tutorial_config(self, patch_dict: dict[str, Any]) -> None:
        self.apply_config_patch(ConfigPatchRequest(**patch_dict), persist=False)

    def _on_trackpad_frame(self, touches: list[RawTouch], now: float) -> None:
        if self.calibrator.active:
            self.calibrator.feed(touches, now)
        with self._state_lock:
            self._hw_touches = touches
            voices = self._process_combined_locked(now)
        if self.tutorial.active:
            self.tutorial.evaluate_live_voices(voices, self.config, self.pitch_engine.grid, now=now)

    def set_virtual_touch(self, finger_id: int, active: bool, x: float, y: float, z: float) -> list[dict]:
        """Inject pointer/keyboard/demo touch (finger_id >= 1000) for HUD play or testing."""
        now = time.perf_counter()
        with self._state_lock:
            if active:
                self._virtual_touches[finger_id] = RawTouch(
                    finger_id=finger_id,
                    state=4,
                    x=max(0.0, min(1.0, float(x))),
                    y=max(0.0, min(1.0, float(y))),
                    z_raw=max(0.0, min(1.0, float(z))),
                    timestamp=now,
                    direct_z=True,
                )
            else:
                self._virtual_touches.pop(finger_id, None)
            voices = self._process_combined_locked(now)
        if self.tutorial.active and finger_id != TutorialSession.DEMO_FINGER_ID:
            self.tutorial.evaluate_live_voices(voices, self.config, self.pitch_engine.grid, now=now)
        return [v.to_hud_dict() for v in voices]

    def clear_virtual_touches(self) -> None:
        now = time.perf_counter()
        with self._state_lock:
            self._virtual_touches.clear()
            self._process_combined_locked(now)

    def set_sustain(self, engaged: bool) -> bool:
        with self._state_lock:
            voices = self.pitch_engine.set_sustain(engaged)
            self._latest_voices = voices
            self.synth.push_state(voices, self.config)
            self.mpe.send_sustain(engaged)
            self.mpe.update_voices(voices)
        self._hud_dirty.set()
        return self.pitch_engine.sustain_engaged

    def set_capture_lock(self, engaged: bool) -> dict:
        if engaged:
            ok = self.capture_lock.engage()
        else:
            self.capture_lock.release()
            ok = False
        self._hud_dirty.set()
        return self.get_lock_status() | {"requested": engaged, "ok": ok or not engaged}

    def panic(self) -> None:
        """All notes off + reset DSP tails."""
        self.tutorial.stop_demo()
        with self._state_lock:
            self._hw_touches = []
            self._virtual_touches.clear()
            self.pitch_engine.reset()
            self._latest_voices = []
            self.synth.push_state([], self.config)
            self.synth.reset()
            self.mpe.all_notes_off()
        self._hud_dirty.set()

    def _process_combined_locked(self, now: float) -> list[VoiceOutput]:
        combined = list(self._hw_touches)
        if self._virtual_touches:
            combined.extend(self._virtual_touches.values())
        voices = self.pitch_engine.process_frame(combined, now=now)
        self._latest_voices = voices
        self.synth.push_state(voices, self.config)
        self.mpe.update_voices(voices)
        self._hud_dirty.set()
        return voices

    def start(self) -> None:
        # Push initial global parameters immediately (even before any touch)
        self.synth.push_state([], self.config)
        if not self.start_hardware:
            return
        self.audio.start()
        if self.config.mpe_enabled:
            self.mpe.start()
        self.trackpad.start()
        if self.auto_lock:
            self.capture_lock.engage()

    def stop(self) -> None:
        self.tutorial.stop_demo()
        self.capture_lock.release()
        self.trackpad.stop()
        self.audio.stop()
        self.mpe.close()
        self.synth.close()

    def apply_config_patch(self, patch: ConfigPatchRequest, persist: bool = True) -> dict[str, Any]:
        data = patch.model_dump(exclude_none=True)
        restart_audio = False

        if "muted" in data:
            self.audio.muted = bool(data.pop("muted"))

        with self._state_lock:
            for key, val in data.items():
                if key == "preset" and val in INSTRUMENT_BY_KEY:
                    self.config.preset = str(val)
                elif key == "split_bass_preset" and val in INSTRUMENT_BY_KEY:
                    self.config.split_bass_preset = str(val)
                elif key == "scale" and val in SCALES:
                    self.config.scale = str(val)
                elif key == "root_note" and val in NOTE_NAMES:
                    self.config.root_note = str(val)
                elif key == "rounding_mode" and val in ROUNDING_MODES:
                    self.config.rounding_mode = str(val)
                elif key == "center_octave":
                    self.config.center_octave = max(1, min(7, int(val)))
                elif key == "octave_span":
                    self.config.octave_span = max(0.5, min(8.0, float(val)))
                elif key == "round_rate":
                    self.config.round_rate = max(0.0, min(1.0, float(val)))
                elif key == "release_rounding":
                    self.config.release_rounding = max(0.0, min(1.0, float(val)))
                elif key == "master_volume":
                    self.config.master_volume = max(0.0, min(1.5, float(val)))
                elif key == "brightness":
                    self.config.brightness = max(0.05, min(1.0, float(val)))
                elif key == "z_sensitivity":
                    self.config.z_sensitivity = max(0.3, min(2.5, float(val)))
                elif key == "attack_ms":
                    self.config.attack_ms = max(1.5, min(300.0, float(val)))
                elif key == "release_ms":
                    self.config.release_ms = max(20.0, min(4000.0, float(val)))
                elif key == "reverb_wet":
                    self.config.reverb_wet = max(0.0, min(0.90, float(val)))
                elif key == "reverb_size":
                    self.config.reverb_size = max(0.3, min(0.98, float(val)))
                elif key == "chorus_wet":
                    self.config.chorus_wet = max(0.0, min(0.75, float(val)))
                elif key == "stereo_width":
                    self.config.stereo_width = max(0.0, min(1.0, float(val)))
                elif key == "drone_volume":
                    self.config.drone_volume = max(0.0, min(0.8, float(val)))
                elif key == "split_point":
                    self.config.split_point = max(0.18, min(0.55, float(val)))
                elif key == "split_octave_offset":
                    self.config.split_octave_offset = max(-2, min(2, int(val)))
                elif key == "sustain_mode" and val in ("sustain", "sostenuto"):
                    self.config.sustain_mode = str(val)
                elif key == "haptic_frets" and val in ("off", "root", "scale"):
                    self.config.haptic_frets = str(val)
                elif key == "haptic_actuation_id":
                    self.config.haptic_actuation_id = max(1, min(16, int(val)))
                elif key == "mpe_enabled":
                    self.config.mpe_enabled = bool(val)
                    if self.start_hardware:
                        self.mpe.set_enabled(self.config.mpe_enabled)
                elif key == "mpe_bend_range":
                    self.config.mpe_bend_range = max(2, min(96, int(val)))
                    self.mpe.set_bend_range(self.config.mpe_bend_range)
                elif key == "output_device":
                    self.config.output_device = int(val)
                    restart_audio = True
                elif hasattr(self.config, key):
                    setattr(self.config, key, val)

            self.pitch_engine.grid.sync(self.config)
            self.synth.push_state(self._latest_voices, self.config)

        if persist:
            self.config.save()
        if restart_audio and self.start_hardware:
            self.audio.restart()
        self._hud_dirty.set()
        return self.get_bootstrap_state()

    def get_lock_status(self) -> dict:
        return {
            "engaged": self.capture_lock.engaged,
            "trusted": self.capture_lock.trusted,
        }

    def get_bootstrap_state(self) -> dict[str, Any]:
        return {
            "version": __version__,
            "config": self.config.to_dict(),
            "instruments": INSTRUMENTS,
            "scales": {
                k: {"name": v["name"], "desc": v["desc"], "count": len(v["offsets"])}
                for k, v in SCALES.items()
            },
            "rounding_modes": ROUNDING_MODES,
            "notes": list(NOTE_NAMES),
            "range": {
                "base_midi": round(self.config.base_midi, 2),
                "center_midi": round(self.config.center_midi, 2),
                "top_midi": round(self.config.top_midi, 2),
            },
            "markers": self.pitch_engine.grid.surface_markers(self.config),
            "devices": list_output_devices(),
            "trackpad": self.trackpad.get_status(),
            "audio": self.audio.get_status(),
            "mpe": self.mpe.get_status(),
            "lock": self.get_lock_status(),
            "sustain": self.pitch_engine.sustain_engaged,
            "calibration": self.calibrator.get_status(),
            "tutorial": self.tutorial.get_state(self.config, self.pitch_engine.grid),
            "voices": [v.to_hud_dict() for v in self._latest_voices],
        }

    def build_telemetry_packet(self) -> dict[str, Any]:
        wave_pts, spec_bars = self.audio.get_scope_and_spectrum(110)
        with self._state_lock:
            voices_copy = list(self._latest_voices)
            voices_hud = [v.to_hud_dict() for v in voices_copy]
        if self.tutorial.active:
            # Advance phrase celebration timer cleanly even after user lifts finger
            self.tutorial.evaluate_live_voices(voices_copy, self.config, self.pitch_engine.grid)
        return {
            "type": "telemetry",
            "ts": round(time.perf_counter(), 4),
            "voices": voices_hud,
            "wave": wave_pts,
            "spectrum": spec_bars,
            "audio": self.audio.get_status(),
            "trackpad": self.trackpad.get_status(),
            "mpe": self.mpe.get_status(),
            "lock": self.get_lock_status(),
            "sustain": self.pitch_engine.sustain_engaged,
            "calibration": self.calibrator.get_status(),
            "tutorial": self.tutorial.get_state(self.config, self.pitch_engine.grid, include_lessons=False),
        }


def create_app(
    start_hardware: bool = True,
    auto_lock: bool = False,
    config_overrides: Optional[dict[str, Any]] = None,
) -> FastAPI:
    runtime = MeendRuntime(
        start_hardware=start_hardware,
        auto_lock=auto_lock,
        config_overrides=config_overrides,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        runtime.bind_loop(asyncio.get_running_loop())
        runtime.start()
        try:
            yield
        finally:
            runtime.stop()

    app = FastAPI(title="Meend", version=__version__, lifespan=lifespan)
    app.state.runtime = runtime

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "ok": True,
            "version": __version__,
            "trackpad_running": runtime.trackpad.running,
            "audio_active": runtime.audio.output_active,
        }

    @app.get("/api/state")
    async def state() -> dict[str, Any]:
        return runtime.get_bootstrap_state()

    @app.post("/api/config")
    async def update_config(patch: ConfigPatchRequest) -> dict[str, Any]:
        return runtime.apply_config_patch(patch)

    @app.post("/api/sustain")
    async def toggle_sustain(req: SustainRequest) -> dict[str, Any]:
        engaged = runtime.set_sustain(req.engaged)
        return {"sustain": engaged}

    @app.post("/api/lock")
    async def toggle_lock(req: LockRequest) -> dict[str, Any]:
        return runtime.set_capture_lock(req.engaged)

    @app.post("/api/panic")
    async def panic() -> dict[str, Any]:
        runtime.panic()
        return {"ok": True}

    @app.post("/api/touch")
    async def virtual_touch(req: VirtualTouchRequest) -> dict[str, Any]:
        voices = runtime.set_virtual_touch(req.finger_id, req.active, req.x, req.y, req.z)
        return {"ok": True, "voices": voices}

    @app.post("/api/calibrate/{action}")
    async def calibrate(action: str) -> dict[str, Any]:
        if action == "start":
            return runtime.calibrator.start()
        if action == "apply":
            return runtime.calibrator.apply_now()
        if action == "cancel":
            return runtime.calibrator.cancel()
        raise HTTPException(404, "Unknown calibration action")

    @app.post("/api/record/{action}")
    async def record(action: str) -> dict[str, Any]:
        if action == "start":
            return runtime.audio.start_recording()
        if action == "stop":
            return runtime.audio.stop_recording()
        raise HTTPException(404, "Unknown recording action")

    @app.get("/api/tutorials")
    async def list_tutorials() -> dict[str, Any]:
        return {
            "lessons": list_lessons_summary(),
            "tutorial": runtime.tutorial.get_state(runtime.config, runtime.pitch_engine.grid),
        }

    @app.post("/api/tutorial/start")
    async def tutorial_start(req: TutorialStartRequest) -> dict[str, Any]:
        try:
            runtime.tutorial.start_lesson(req.lesson_id, runtime.config, runtime.pitch_engine.grid)
            if req.auto_play_full:
                runtime.tutorial.start_demo(
                    runtime.config, runtime.pitch_engine.grid, full_song=True, from_start=True
                )
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        return runtime.get_bootstrap_state()

    @app.post("/api/tutorial/phrase")
    async def tutorial_phrase(req: TutorialPhraseRequest) -> dict[str, Any]:
        runtime.tutorial.select_phrase(req.phrase_index, runtime.config, runtime.pitch_engine.grid)
        return runtime.get_bootstrap_state()

    @app.post("/api/tutorial/retry")
    async def tutorial_retry() -> dict[str, Any]:
        return runtime.tutorial.retry_phrase(runtime.config, runtime.pitch_engine.grid)

    @app.post("/api/tutorial/loop")
    async def tutorial_loop(req: TutorialLoopRequest) -> dict[str, Any]:
        return runtime.tutorial.set_loop(req.enabled, runtime.config, runtime.pitch_engine.grid)

    @app.post("/api/tutorial/demo/{action}")
    async def tutorial_demo(action: str, req: Optional[TutorialDemoRequest] = None) -> dict[str, Any]:
        if action == "start":
            full = bool(req.full_song) if req else False
            from_start = bool(req.from_start) if req else False
            return runtime.tutorial.start_demo(
                runtime.config, runtime.pitch_engine.grid, full_song=full, from_start=from_start
            )
        if action == "full":
            return runtime.tutorial.start_demo(
                runtime.config, runtime.pitch_engine.grid, full_song=True, from_start=True
            )
        if action == "stop":
            runtime.tutorial.stop_demo()
            return runtime.tutorial.get_state(runtime.config, runtime.pitch_engine.grid)
        raise HTTPException(404, "Unknown demo action")

    @app.post("/api/tutorial/stop")
    async def tutorial_stop() -> dict[str, Any]:
        runtime.tutorial.stop_tutorial(runtime.config, runtime.pitch_engine.grid)
        return runtime.get_bootstrap_state()

    @app.websocket("/ws")
    async def telemetry_ws(ws: WebSocket) -> None:
        await ws.accept()
        with runtime._clients_lock:
            runtime._clients.add(ws)

        await ws.send_json(runtime.build_telemetry_packet())

        async def sender() -> None:
            try:
                while True:
                    # 60 fps while voices/audio active, 15 fps when idle to stay feather-light
                    active = (
                        bool(runtime._latest_voices)
                        or runtime.audio.rms > 0.002
                        or runtime.calibrator.active
                        or runtime.tutorial.active
                    )
                    interval = 1.0 / 60.0 if active else 1.0 / 15.0
                    await asyncio.sleep(interval)
                    await ws.send_json(runtime.build_telemetry_packet())
            except (WebSocketDisconnect, asyncio.CancelledError, RuntimeError):
                return

        async def receiver() -> None:
            try:
                while True:
                    msg = await ws.receive_json()
                    action = msg.get("action")
                    if action == "touch":
                        runtime.set_virtual_touch(
                            int(msg.get("id", 1001)),
                            bool(msg.get("active", True)),
                            float(msg.get("x", 0.5)),
                            float(msg.get("y", 0.5)),
                            float(msg.get("z", 0.7)),
                        )
                    elif action == "clear_virtual":
                        runtime.clear_virtual_touches()
                    elif action == "sustain":
                        runtime.set_sustain(bool(msg.get("engaged", False)))
                    elif action == "lock":
                        runtime.set_capture_lock(bool(msg.get("engaged", False)))
                    elif action == "panic":
                        runtime.panic()
            except (WebSocketDisconnect, asyncio.CancelledError, RuntimeError):
                return

        send_task = asyncio.create_task(sender())
        recv_task = asyncio.create_task(receiver())
        try:
            _done, pending = await asyncio.wait(
                [send_task, recv_task], return_when=asyncio.FIRST_COMPLETED
            )
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        finally:
            with runtime._clients_lock:
                runtime._clients.discard(ws)
            runtime.clear_virtual_touches()
            for t in (send_task, recv_task):
                if not t.done():
                    t.cancel()

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

        @app.get("/")
        async def index():
            return FileResponse(str(WEB_DIR / "index.html"))
    else:
        @app.get("/")
        async def missing_web():
            return JSONResponse({"error": "Web HUD directory missing"}, status_code=500)

    return app
