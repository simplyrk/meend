"""macOS raw multitouch trackpad reader, Taptic Engine micro-frets, and safe Performance Lock."""

from __future__ import annotations

import atexit
import ctypes
import logging
import math
import platform
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

from .pitch_engine import RawTouch

logger = logging.getLogger(__name__)


class MTPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float)]


class MTVector(ctypes.Structure):
    _fields_ = [("position", MTPoint), ("velocity", MTPoint)]


class MTTouch(ctypes.Structure):
    """Apple MultitouchSupport.framework 96-byte touch contact struct (arm64 / x86_64)."""

    _fields_ = [
        ("frame", ctypes.c_int32),
        # 4-byte alignment padding inserted automatically before c_double on 64-bit
        ("timestamp", ctypes.c_double),
        ("identifier", ctypes.c_int32),
        ("state", ctypes.c_int32),
        ("finger_id", ctypes.c_int32),
        ("hand_id", ctypes.c_int32),
        ("normalized", MTVector),
        ("z_total", ctypes.c_float),
        ("field9", ctypes.c_int32),
        ("angle", ctypes.c_float),
        ("major_axis", ctypes.c_float),
        ("minor_axis", ctypes.c_float),
        ("absolute", MTVector),
        ("field14", ctypes.c_int32),
        ("field15", ctypes.c_int32),
        ("z_density", ctypes.c_float),
    ]


assert ctypes.sizeof(MTTouch) == 96, f"Expected 96-byte MTTouch struct, got {ctypes.sizeof(MTTouch)}"

_MT_CALLBACK_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(MTTouch),
    ctypes.c_int,
    ctypes.c_double,
    ctypes.c_int,
)


def fuse_touch_pressure(z_total: float, major_mm: float, minor_mm: float, z_density: float) -> float:
    """Fuse capacitive signal strength, contact ellipse footprint, and density into a smooth pressure metric."""
    size = max(0.0, min(12.0, z_total)) if math.isfinite(z_total) else 0.0
    maj = max(0.0, min(60.0, major_mm)) if math.isfinite(major_mm) else 0.0
    mn = max(0.0, min(60.0, minor_mm)) if math.isfinite(minor_mm) else 0.0
    area_term = math.sqrt(maj * mn) / 10.0
    dens = max(0.0, min(4.0, z_density)) if math.isfinite(z_density) else 0.0
    return 0.62 * size + 0.28 * area_term + 0.10 * dens


def parse_mt_touch(t: MTTouch, now: float) -> Optional[RawTouch]:
    """Safely parse and validate one MTTouch C struct into a RawTouch."""
    state = int(t.state)
    if state < 0 or state > 7:
        return None
    x = float(t.normalized.position.x)
    y = float(t.normalized.position.y)
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    if x < -0.25 or x > 1.25 or y < -0.25 or y > 1.25:
        return None
    vx = float(t.normalized.velocity.x) if math.isfinite(t.normalized.velocity.x) else 0.0
    vy = float(t.normalized.velocity.y) if math.isfinite(t.normalized.velocity.y) else 0.0
    major_mm = float(t.major_axis) if math.isfinite(t.major_axis) else 10.0
    minor_mm = float(t.minor_axis) if math.isfinite(t.minor_axis) else 8.0
    angle = float(t.angle) if math.isfinite(t.angle) else 0.0
    z_raw = fuse_touch_pressure(float(t.z_total), major_mm, minor_mm, float(t.z_density))

    # `identifier` (transducer path index) is persistent across the touch lifetime on Apple trackpads
    fid = int(t.identifier) if int(t.identifier) > 0 else int(t.finger_id)
    if fid <= 0:
        fid = 1

    return RawTouch(
        finger_id=fid,
        state=state,
        x=max(0.0, min(1.0, x)),
        y=max(0.0, min(1.0, y)),
        vx=vx,
        vy=vy,
        z_raw=z_raw,
        major_mm=max(0.0, major_mm),
        minor_mm=max(0.0, minor_mm),
        angle=angle,
        timestamp=now,
        direct_z=False,
    )


@dataclass
class TrackpadDeviceInfo:
    device_id: int
    family_id: int
    built_in: bool
    width_mm: float
    height_mm: float
    supports_force: bool
    supports_actuation: bool


class TapticActuator:
    """Optional macOS Force Touch Taptic Engine micro-haptic fret clicker."""

    def __init__(self, mt_lib: ctypes.CDLL, device_id: int) -> None:
        self._mt = mt_lib
        self._device_id = device_id
        self._handle: Optional[int] = None
        self._available = False
        self._event = threading.Event()
        self._pending_id: int = 3
        self._stop = False
        self._thread: Optional[threading.Thread] = None

        if not all(
            hasattr(mt_lib, fn)
            for fn in ("MTActuatorCreateFromDeviceID", "MTActuatorOpen", "MTActuatorActuate", "MTActuatorClose")
        ):
            return

        mt_lib.MTActuatorCreateFromDeviceID.argtypes = [ctypes.c_uint64]
        mt_lib.MTActuatorCreateFromDeviceID.restype = ctypes.c_void_p
        mt_lib.MTActuatorOpen.argtypes = [ctypes.c_void_p]
        mt_lib.MTActuatorOpen.restype = ctypes.c_int
        mt_lib.MTActuatorClose.argtypes = [ctypes.c_void_p]
        mt_lib.MTActuatorClose.restype = ctypes.c_int
        mt_lib.MTActuatorActuate.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_float,
        ]
        mt_lib.MTActuatorActuate.restype = ctypes.c_int

    @property
    def available(self) -> bool:
        return self._available

    def start(self) -> bool:
        if self._handle is not None:
            return True
        try:
            ref = self._mt.MTActuatorCreateFromDeviceID(ctypes.c_uint64(self._device_id))
            if not ref:
                return False
            rc = self._mt.MTActuatorOpen(ref)
            if rc != 0:
                return False
            self._handle = ref
            self._available = True
            self._stop = False
            self._thread = threading.Thread(target=self._worker, name="TapticFrets", daemon=True)
            self._thread.start()
            return True
        except Exception as exc:
            logger.debug("Taptic actuator unavailable: %s", exc)
            return False

    def trigger(self, actuation_id: int = 3) -> None:
        if not self._available or not self._handle:
            return
        self._pending_id = int(actuation_id)
        self._event.set()

    def _worker(self) -> None:
        while not self._stop:
            if not self._event.wait(timeout=0.25):
                continue
            self._event.clear()
            if self._stop or not self._handle:
                break
            try:
                self._mt.MTActuatorActuate(
                    self._handle,
                    ctypes.c_int32(self._pending_id),
                    ctypes.c_uint32(0),
                    ctypes.c_float(0.0),
                    ctypes.c_float(0.0),
                )
            except Exception:
                pass

    def stop(self) -> None:
        self._stop = True
        self._event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._handle is not None:
            try:
                self._mt.MTActuatorClose(self._handle)
            except Exception:
                pass
            self._handle = None
        self._available = False


class TrackpadCaptureLock:
    """Safe macOS CGEventTap that suppresses cursor/scroll/gestures while playing.

    Always leaves keyboard events untouched and IMMEDIATELY unlocks on Escape (keycode 53)
    or process exit. Requires standard macOS Accessibility trust; degrades cleanly if absent.
    """

    # Event mask covering mouse movement, clicks, drags, scroll wheel, and trackpad gestures
    _SUPPRESS_TYPES = (
        1,   # kCGEventLeftMouseDown
        2,   # kCGEventLeftMouseUp
        3,   # kCGEventRightMouseDown
        4,   # kCGEventRightMouseUp
        5,   # kCGEventMouseMoved
        6,   # kCGEventLeftMouseDragged
        7,   # kCGEventRightMouseDragged
        22,  # kCGEventScrollWheel
        25,  # kCGEventOtherMouseDown
        26,  # kCGEventOtherMouseUp
        27,  # kCGEventOtherMouseDragged
        29,  # NSEventTypeGesture (trackpad swipe/pinch/mission control)
        30,  # NSEventTypeMagnify / SmartMagnify
        31,  # NSEventTypeSwipe / Rotate
    )
    _KEY_DOWN_TYPE = 10
    _ESC_KEYCODE = 53
    _TAP_DISABLED_TIMEOUT = 0xFFFFFFFE
    _TAP_DISABLED_USER = 0xFFFFFFFF

    def __init__(self, on_unlock: Optional[Callable[[], None]] = None) -> None:
        self._on_unlock = on_unlock
        self._lock = threading.Lock()
        self._engaged = False
        self._thread: Optional[threading.Thread] = None
        self._run_loop: Optional[int] = None
        self._tap: Optional[int] = None
        self._cb_ref = None
        self._ready = threading.Event()
        self._start_ok = False
        self._trusted = self._check_accessibility()
        atexit.register(self.release)

    @staticmethod
    def _check_accessibility() -> bool:
        if platform.system() != "Darwin":
            return False
        try:
            app_svc = ctypes.CDLL(
                "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
            )
            app_svc.AXIsProcessTrusted.restype = ctypes.c_bool
            return bool(app_svc.AXIsProcessTrusted())
        except Exception:
            return False

    @property
    def trusted(self) -> bool:
        self._trusted = self._check_accessibility()
        return self._trusted

    @property
    def engaged(self) -> bool:
        with self._lock:
            return self._engaged

    def engage(self) -> bool:
        """Start suppressing macOS trackpad cursor/gesture events until release() or Esc."""
        with self._lock:
            if self._engaged:
                return True
            if not self.trusted:
                logger.info("Accessibility permission not granted; using browser pointer lock fallback.")
                return False

            self._ready.clear()
            self._start_ok = False
            self._thread = threading.Thread(target=self._run_tap_loop, name="TrackpadLock", daemon=True)
            self._thread.start()

        self._ready.wait(timeout=1.5)
        with self._lock:
            return self._engaged

    def release(self) -> None:
        """Immediately restore normal macOS trackpad cursor & gesture behavior."""
        notify = False
        with self._lock:
            if not self._engaged and self._thread is None:
                return
            was_engaged = self._engaged
            self._engaged = False
            rl = self._run_loop
            self._run_loop = None
            t = self._thread
            self._thread = None
            notify = was_engaged

        if rl:
            try:
                cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
                cf.CFRunLoopStop.argtypes = [ctypes.c_void_p]
                cf.CFRunLoopStop(rl)
            except Exception:
                pass
        if t is not None and t is not threading.current_thread():
            t.join(timeout=1.0)
        if notify and self._on_unlock is not None:
            try:
                self._on_unlock()
            except Exception:
                pass

    def _run_tap_loop(self) -> None:
        try:
            cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
            cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")

            TAP_CB = ctypes.CFUNCTYPE(
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_void_p,
            )

            cg.CGEventTapCreate.argtypes = [
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint64,
                TAP_CB,
                ctypes.c_void_p,
            ]
            cg.CGEventTapCreate.restype = ctypes.c_void_p
            cg.CGEventTapEnable.argtypes = [ctypes.c_void_p, ctypes.c_bool]
            cg.CGEventTapEnable.restype = None
            cg.CGEventGetIntegerValueField.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            cg.CGEventGetIntegerValueField.restype = ctypes.c_int64

            cf.CFMachPortCreateRunLoopSource.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long]
            cf.CFMachPortCreateRunLoopSource.restype = ctypes.c_void_p
            cf.CFRunLoopGetCurrent.restype = ctypes.c_void_p
            cf.CFRunLoopAddSource.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            cf.CFRunLoopRun.restype = None
            cf.CFRunLoopStop.argtypes = [ctypes.c_void_p]
            cf.CFRelease.argtypes = [ctypes.c_void_p]

            kCFRunLoopCommonModes = ctypes.c_void_p.in_dll(cf, "kCFRunLoopCommonModes")

            suppress_set = set(self._SUPPRESS_TYPES)
            mask = 1 << self._KEY_DOWN_TYPE
            for et in self._SUPPRESS_TYPES:
                mask |= 1 << et

            def _tap_callback(proxy, ev_type, event, _refcon):
                if ev_type in (self._TAP_DISABLED_TIMEOUT, self._TAP_DISABLED_USER):
                    if self._tap and self._engaged:
                        cg.CGEventTapEnable(self._tap, True)
                    return event
                if ev_type == self._KEY_DOWN_TYPE:
                    # kCGKeyboardEventKeycode = 9
                    keycode = cg.CGEventGetIntegerValueField(event, 9)
                    if keycode == self._ESC_KEYCODE:
                        threading.Thread(target=self.release, daemon=True).start()
                    return event
                if ev_type in suppress_set:
                    return None
                return event

            cb = TAP_CB(_tap_callback)
            self._cb_ref = cb
            # kCGSessionEventTap=1, kCGHeadInsertEventTap=0, kCGEventTapOptionDefault=0
            tap = cg.CGEventTapCreate(1, 0, 0, mask, cb, None)
            if not tap:
                self._ready.set()
                return

            src = cf.CFMachPortCreateRunLoopSource(None, tap, 0)
            rl = cf.CFRunLoopGetCurrent()
            cf.CFRunLoopAddSource(rl, src, kCFRunLoopCommonModes)
            cg.CGEventTapEnable(tap, True)

            with self._lock:
                self._tap = tap
                self._run_loop = rl
                self._engaged = True
                self._start_ok = True
            self._ready.set()

            cf.CFRunLoopRun()

            cg.CGEventTapEnable(tap, False)
            cf.CFRelease(src)
            cf.CFRelease(tap)
            self._tap = None
            self._cb_ref = None
        except Exception as exc:
            logger.warning("TrackpadCaptureLock failed: %s", exc)
            with self._lock:
                self._engaged = False
            self._ready.set()


class MacTrackpadReader:
    """Reads real-time multi-finger contact frames from macOS MultitouchSupport.framework."""

    def __init__(self, on_frame: Callable[[list[RawTouch], float], None]) -> None:
        self._on_frame = on_frame
        self._mt: Optional[ctypes.CDLL] = None
        self._cf: Optional[ctypes.CDLL] = None
        self._devices: list[int] = []
        self._callbacks: list = []
        self.device_infos: list[TrackpadDeviceInfo] = []
        self.actuator: Optional[TapticActuator] = None

        self.running = False
        self.available = False
        self.error: Optional[str] = None
        self.frame_rate_hz: float = 0.0
        self.total_frames: int = 0
        self.last_raw_z_sample: float = 0.0
        self.last_touch_count: int = 0
        self._last_frame_t: float = 0.0

        self._load_framework()

    def _load_framework(self) -> None:
        if platform.system() != "Darwin":
            self.error = "macOS trackpad requires Darwin"
            return
        path = "/System/Library/PrivateFrameworks/MultitouchSupport.framework/MultitouchSupport"
        try:
            mt = ctypes.CDLL(path)
            cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
            cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
            cf.CFArrayGetCount.restype = ctypes.c_long
            cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
            cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p

            mt.MTDeviceCreateList.restype = ctypes.c_void_p
            mt.MTDeviceStart.argtypes = [ctypes.c_void_p, ctypes.c_int]
            mt.MTDeviceStart.restype = ctypes.c_int
            mt.MTDeviceStop.argtypes = [ctypes.c_void_p]
            mt.MTDeviceStop.restype = ctypes.c_int
            mt.MTRegisterContactFrameCallback.argtypes = [ctypes.c_void_p, _MT_CALLBACK_TYPE]
            mt.MTRegisterContactFrameCallback.restype = None
            mt.MTUnregisterContactFrameCallback.argtypes = [ctypes.c_void_p, _MT_CALLBACK_TYPE]
            mt.MTUnregisterContactFrameCallback.restype = None
            mt.MTDeviceIsBuiltIn.argtypes = [ctypes.c_void_p]
            mt.MTDeviceIsBuiltIn.restype = ctypes.c_bool
            mt.MTDeviceGetSensorSurfaceDimensions.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
            ]
            mt.MTDeviceGetSensorSurfaceDimensions.restype = ctypes.c_int
            mt.MTDeviceGetDeviceID.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
            mt.MTDeviceGetDeviceID.restype = ctypes.c_int
            mt.MTDeviceGetFamilyID.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
            mt.MTDeviceGetFamilyID.restype = ctypes.c_int
            if hasattr(mt, "MTDeviceSupportsForce"):
                mt.MTDeviceSupportsForce.argtypes = [ctypes.c_void_p]
                mt.MTDeviceSupportsForce.restype = ctypes.c_bool
            if hasattr(mt, "MTDeviceSupportsActuation"):
                mt.MTDeviceSupportsActuation.argtypes = [ctypes.c_void_p]
                mt.MTDeviceSupportsActuation.restype = ctypes.c_bool

            self._mt = mt
            self._cf = cf
            self.available = True
        except Exception as exc:
            self.error = str(exc)
            self.available = False
            logger.warning("MultitouchSupport.framework unavailable: %s", exc)

    def start(self) -> bool:
        if self.running:
            return True
        if not self.available or self._mt is None or self._cf is None:
            return False

        mt, cf = self._mt, self._cf
        devs_arr = mt.MTDeviceCreateList()
        count = cf.CFArrayGetCount(devs_arr) if devs_arr else 0
        if count <= 0:
            self.error = "No macOS multitouch trackpad detected"
            return False

        self._devices.clear()
        self._callbacks.clear()
        self.device_infos.clear()

        def _make_callback():
            def _on_mt_frame(_device, touches_ptr, n_fingers, _mt_ts, _frame_id):
                now = time.perf_counter()
                if self._last_frame_t > 0:
                    dt = now - self._last_frame_t
                    if 0.001 < dt < 0.25:
                        inst_hz = 1.0 / dt
                        self.frame_rate_hz = (
                            inst_hz if self.frame_rate_hz <= 0 else 0.9 * self.frame_rate_hz + 0.1 * inst_hz
                        )
                self._last_frame_t = now
                self.total_frames += 1

                parsed: list[RawTouch] = []
                max_z = 0.0
                if touches_ptr and n_fingers > 0:
                    n_safe = min(int(n_fingers), 16)
                    for i in range(n_safe):
                        rt = parse_mt_touch(touches_ptr[i], now)
                        if rt is not None:
                            parsed.append(rt)
                            if rt.z_raw > max_z:
                                max_z = rt.z_raw
                self.last_touch_count = len(parsed)
                if max_z > 0.0:
                    self.last_raw_z_sample = max_z

                try:
                    self._on_frame(parsed, now)
                except Exception:
                    logger.exception("Error inside trackpad frame consumer")
                return 0

            return _MT_CALLBACK_TYPE(_on_mt_frame)

        primary_act_dev_id: Optional[int] = None
        for idx in range(count):
            dev = cf.CFArrayGetValueAtIndex(devs_arr, idx)
            if not dev:
                continue
            w = ctypes.c_int(0)
            h = ctypes.c_int(0)
            dev_id = ctypes.c_uint64(0)
            fam_id = ctypes.c_int(0)
            mt.MTDeviceGetSensorSurfaceDimensions(dev, ctypes.byref(w), ctypes.byref(h))
            mt.MTDeviceGetDeviceID(dev, ctypes.byref(dev_id))
            mt.MTDeviceGetFamilyID(dev, ctypes.byref(fam_id))
            built_in = bool(mt.MTDeviceIsBuiltIn(dev))
            force = bool(mt.MTDeviceSupportsForce(dev)) if hasattr(mt, "MTDeviceSupportsForce") else False
            act = bool(mt.MTDeviceSupportsActuation(dev)) if hasattr(mt, "MTDeviceSupportsActuation") else False

            info = TrackpadDeviceInfo(
                device_id=int(dev_id.value),
                family_id=int(fam_id.value),
                built_in=built_in,
                width_mm=round(w.value / 100.0, 1),
                height_mm=round(h.value / 100.0, 1),
                supports_force=force,
                supports_actuation=act,
            )
            self.device_infos.append(info)
            if act and primary_act_dev_id is None:
                primary_act_dev_id = info.device_id

            cb = _make_callback()
            mt.MTRegisterContactFrameCallback(dev, cb)
            rc = mt.MTDeviceStart(dev, 0)
            if rc == 0:
                self._devices.append(dev)
                self._callbacks.append(cb)
            else:
                mt.MTUnregisterContactFrameCallback(dev, cb)

        if not self._devices:
            self.error = "Failed to start MultitouchSupport device"
            return False

        if primary_act_dev_id is not None:
            self.actuator = TapticActuator(mt, primary_act_dev_id)
            self.actuator.start()

        self.running = True
        self.error = None
        logger.info(
            "Started macOS Multitouch trackpad (%d device(s), primary %.1f×%.1f mm, force=%s, taptic=%s)",
            len(self._devices),
            self.device_infos[0].width_mm,
            self.device_infos[0].height_mm,
            self.device_infos[0].supports_force,
            self.actuator is not None and self.actuator.available,
        )
        return True

    def fire_haptic(self, is_root: bool, actuation_id: int = 3) -> None:
        if self.actuator is not None and self.actuator.available:
            # Distinct crisp pulse for Root notes vs whisper-soft tick for other scale degrees
            aid = int(actuation_id) if is_root else max(1, int(actuation_id) - 2)
            self.actuator.trigger(aid)

    def stop(self) -> None:
        if self.actuator is not None:
            self.actuator.stop()
            self.actuator = None
        if not self.running or self._mt is None:
            self.running = False
            return
        mt = self._mt
        for dev, cb in zip(self._devices, self._callbacks):
            try:
                mt.MTUnregisterContactFrameCallback(dev, cb)
            except Exception:
                pass
        # Brief settle before MTDeviceStop avoids race inside Apple's MT worker thread
        time.sleep(0.03)
        for dev in self._devices:
            try:
                mt.MTDeviceStop(dev)
            except Exception:
                pass
        self._devices.clear()
        self._callbacks.clear()
        self.running = False

    def get_status(self) -> dict:
        primary = self.device_infos[0] if self.device_infos else None
        return {
            "available": self.available,
            "running": self.running,
            "error": self.error,
            "device_count": len(self.device_infos),
            "width_mm": primary.width_mm if primary else 0.0,
            "height_mm": primary.height_mm if primary else 0.0,
            "supports_force": primary.supports_force if primary else False,
            "taptic_available": self.actuator is not None and self.actuator.available,
            "rate_hz": round(self.frame_rate_hz, 1),
            "total_frames": self.total_frames,
            "touch_count": self.last_touch_count,
        }
