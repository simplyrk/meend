"""Integration tests for FastAPI REST endpoints, WebSocket HUD telemetry, and WAV recording."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from meend.server import create_app


def test_rest_api_config_touch_sustain_calibration_and_recording(tmp_path):
    app = create_app(start_hardware=False)
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["ok"] is True

        idx = client.get("/")
        assert idx.status_code == 200
        assert "MEEND" in idx.text

        st = client.get("/api/state").json()
        assert len(st["instruments"]) == 8
        assert len(st["scales"]) >= 15
        assert len(st["markers"]) > 10
        assert st["range"]["center_midi"] == 60.0

        # Patch config: higher center octave (C5) + 4.0 octave zoom (±2 oct: C3..C7) + Raga Yaman
        patched = client.post(
            "/api/config",
            json={
                "preset": "bansuri_flute",
                "scale": "raga_yaman",
                "rounding_mode": "round_y",
                "scale_fold": True,
                "center_octave": 5,
                "octave_span": 4.0,
                "drone_enabled": True,
            },
        ).json()
        assert patched["config"]["preset"] == "bansuri_flute"
        assert patched["config"]["center_octave"] == 5
        assert patched["config"]["octave_span"] == 4.0
        assert patched["range"]["base_midi"] == 48.0   # C3
        assert patched["range"]["center_midi"] == 72.0 # C5
        assert patched["range"]["top_midi"] == 96.0    # C7

        # Zoom out to 6 octaves around C5 -> C2..C8
        z6 = client.post("/api/config", json={"octave_span": 6.0}).json()
        assert z6["range"]["base_midi"] == 36.0
        assert z6["range"]["top_midi"] == 108.0

        t_on = client.post(
            "/api/touch",
            json={"finger_id": 1001, "active": True, "x": 0.5, "y": 0.4, "z": 0.8},
        ).json()
        assert len(t_on["voices"]) == 1
        assert "rx" in t_on["voices"][0]

        client.post("/api/sustain", json={"engaged": True})
        t_off = client.post(
            "/api/touch",
            json={"finger_id": 1001, "active": False, "x": 0.5, "y": 0.4, "z": 0.0},
        ).json()
        assert len(t_off["voices"]) == 1 and t_off["voices"][0]["sustained"] is True

        client.post("/api/panic")
        assert client.get("/api/state").json()["voices"] == []

        c1 = client.post("/api/calibrate/start").json()
        assert c1["active"] is True
        c2 = client.post("/api/calibrate/cancel").json()
        assert c2["active"] is False

        client.post("/api/record/start")
        runtime = app.state.runtime
        runtime.set_virtual_touch(1002, True, 0.5, 0.5, 0.75)
        import numpy as np

        buf = np.zeros((64, 2), dtype=np.float32)
        for _ in range(40):
            runtime.audio._output_callback(buf, 64, None, None)
        rec = runtime.audio.stop_recording(output_dir=tmp_path)
        assert rec["saved"] is True
        assert Path(rec["path"]).exists()
        assert Path(rec["path"]).stat().st_size > 2000


def test_websocket_telemetry_and_virtual_touch_roundtrip():
    app = create_app(start_hardware=False)
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            first = ws.receive_json()
            assert first["type"] == "telemetry"
            assert "wave" in first and "spectrum" in first

            ws.send_json({"action": "touch", "id": 1500, "active": True, "x": 0.5, "y": 0.6, "z": 0.8})
            saw_voice = False
            for _ in range(6):
                pkt = ws.receive_json()
                if pkt.get("voices"):
                    saw_voice = True
                    break
            assert saw_voice is True
            ws.send_json({"action": "clear_virtual"})
