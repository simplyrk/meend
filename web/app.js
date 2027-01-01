/* Meend — 60fps Interactive 3D Trackpad Fingerboard HUD & Studio Controller */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const state = {
    bootstrap: null,
    config: null,
    instruments: [],
    markers: [],
    voices: [],
    wave: [],
    spectrum: [],
    audio: {},
    trackpad: {},
    mpe: {},
    lock: { engaged: false, trusted: false },
    sustain: false,
    calibration: { active: false },
    tutorial: { active: false, lessons: [] },
    lastTutorialPhraseId: null,
    ws: null,
    wsOpen: false,
    trails: new Map(),
    pointerDown: false,
    pointerId: 1001,
    virtualZ: 0.72,
    heldKeys: new Map(),
    toastTimer: null,
  };

  // Full 1-octave chromatic computer keyboard fallback (A..K) — leaves L free for Trackpad Lock
  const KEY_TO_SEMI = {
    a: 0, w: 1, s: 2, e: 3, d: 4, f: 5, t: 6, g: 7,
    y: 8, h: 9, u: 10, j: 11, k: 12,
  };

  const ROUND_SHORT = {
    unrounded: "FREE",
    round_initial: "INIT",
    continuous: "DYN",
    round_y: "Y-RND",
  };

  const HAPTIC_ORDER = ["off", "root", "scale"];
  const HAPTIC_LABEL = {
    off: "✦ Taptic: Off",
    root: "✦ Taptic: Root",
    scale: "✦ Taptic: Scale",
  };

  function showToast(msg, durationMs = 2400) {
    const el = $("statusToast");
    if (!el) return;
    el.textContent = msg;
    if (state.toastTimer) clearTimeout(state.toastTimer);
    if (msg) {
      state.toastTimer = setTimeout(() => {
        el.textContent = "";
      }, durationMs);
    }
  }

  function activeInstrument() {
    if (!state.config || !state.instruments.length) {
      return { color: "#FF8559", y_label: "Timbre", z_label: "Pressure", desc: "" };
    }
    return (
      state.instruments.find((i) => i.key === state.config.preset) ||
      state.instruments[0]
    );
  }

  async function apiPost(path, body = {}) {
    const res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(txt || `HTTP ${res.status}`);
    }
    return res.json();
  }

  async function patchConfig(patch) {
    try {
      const data = await apiPost("/api/config", patch);
      applyBootstrap(data);
    } catch (err) {
      showToast(`Config error: ${err.message}`, 3000);
    }
  }

  function sendWs(payload) {
    if (state.ws && state.wsOpen) {
      state.ws.send(JSON.stringify(payload));
    }
  }

  function midiToLabel(midi) {
    const names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
    const n = Math.round(midi);
    return `${names[((n % 12) + 12) % 12]}${Math.floor(n / 12) - 1}`;
  }

  function buildStaticControls(boot) {
    // 8 Instrument Pads
    const grid = $("instrumentGrid");
    grid.innerHTML = "";
    boot.instruments.forEach((inst) => {
      const btn = document.createElement("button");
      btn.className = "inst-btn";
      btn.dataset.key = inst.key;
      btn.title = inst.desc;
      btn.innerHTML = `
        <div class="inst-top">
          <span class="inst-short" style="color:${inst.color}">${inst.short}</span>
          <span class="inst-key">${inst.hotkey}</span>
        </div>
        <div class="inst-name">${inst.name}</div>
        <div class="inst-bar" style="background:${inst.color}"></div>
      `;
      btn.addEventListener("click", () => patchConfig({ preset: inst.key }));
      grid.appendChild(btn);
    });

    // Rounding Modes
    const rSel = $("roundingModeSelect");
    rSel.innerHTML = "";
    Object.entries(boot.rounding_modes).forEach(([k, info]) => {
      const opt = document.createElement("option");
      opt.value = k;
      opt.textContent = info.name;
      rSel.appendChild(opt);
    });

    // Scales
    const sSel = $("scaleSelect");
    sSel.innerHTML = "";
    Object.entries(boot.scales).forEach(([k, info]) => {
      const opt = document.createElement("option");
      opt.value = k;
      opt.textContent = info.name;
      sSel.appendChild(opt);
    });

    // Root notes
    const rootSel = $("rootSelect");
    rootSel.innerHTML = "";
    boot.notes.forEach((n) => {
      const opt = document.createElement("option");
      opt.value = n;
      opt.textContent = n;
      rootSel.appendChild(opt);
    });

    // Output Audio Devices
    const devSel = $("outputDevSelect");
    devSel.innerHTML = "";
    const defOpt = document.createElement("option");
    defOpt.value = "";
    defOpt.textContent = "System Default Output";
    devSel.appendChild(defOpt);
    (boot.devices || []).forEach((d) => {
      const opt = document.createElement("option");
      opt.value = String(d.index);
      opt.textContent = `${d.name} (${d.low_latency_ms}ms)`;
      devSel.appendChild(opt);
    });
  }

  function applyBootstrap(boot) {
    const firstTime = !state.bootstrap;
    state.bootstrap = boot;
    state.config = boot.config;
    state.instruments = boot.instruments || [];
    state.markers = boot.markers || [];
    state.trackpad = boot.trackpad || {};
    state.audio = boot.audio || {};
    state.mpe = boot.mpe || {};
    state.lock = boot.lock || state.lock;
    state.sustain = Boolean(boot.sustain);
    state.calibration = boot.calibration || { active: false };
    state.tutorial = boot.tutorial || { active: false, lessons: [] };

    if (firstTime) {
      buildStaticControls(boot);
      buildTutorialPickers(state.tutorial.lessons || []);
    }
    syncControlsFromConfig();
  }

  function buildTutorialPickers(lessons) {
    const sel = $("tutLessonSelect");
    const grid = $("tutCardGrid");
    if (sel) {
      sel.innerHTML = "";
      lessons.forEach((ls) => {
        const opt = document.createElement("option");
        opt.value = ls.id;
        opt.textContent = `${ls.title} (${ls.phrase_count} phrases)`;
        sel.appendChild(opt);
      });
    }
    if (grid) {
      grid.innerHTML = "";
      lessons.forEach((ls) => {
        const card = document.createElement("div");
        card.className = "tut-lesson-card";
        card.innerHTML = `
          <div class="tut-lesson-head">
            <span class="tut-lesson-title">${ls.title}</span>
            <span class="tut-diff">${ls.difficulty}</span>
          </div>
          <div class="tut-lesson-artist">${ls.artist_or_tradition}</div>
          <div class="tut-lesson-desc">${ls.summary}</div>
          <div class="tut-lesson-foot">${ls.phrase_count} guided phrases · Root ${ls.root_note}</div>
          <div class="tut-card-actions">
            <button type="button" class="btn-chip tut-full-btn" data-mode="watch">▶ Watch Full Song</button>
            <button type="button" class="btn-chip" data-mode="practice">✎ Practice</button>
          </div>
        `;
        card.querySelector('[data-mode="watch"]').addEventListener("click", async () => {
          $("tutModal").classList.add("hidden");
          const data = await apiPost("/api/tutorial/start", { lesson_id: ls.id, auto_play_full: true });
          applyBootstrap(data);
          showToast(`Playing Full Visual Demo: ${ls.title}`, 3000);
        });
        card.querySelector('[data-mode="practice"]').addEventListener("click", async () => {
          $("tutModal").classList.add("hidden");
          const data = await apiPost("/api/tutorial/start", { lesson_id: ls.id, auto_play_full: false });
          applyBootstrap(data);
          showToast(`Practice Mode: ${ls.title}`, 2600);
        });
        grid.appendChild(card);
      });
    }
  }

  async function refreshBootstrapState() {
    try {
      const res = await fetch("/api/state");
      const boot = await res.json();
      applyBootstrap(boot);
    } catch (_) {}
  }

  function syncControlsFromConfig() {
    const cfg = state.config;
    if (!cfg) return;
    const inst = activeInstrument();

    document.querySelectorAll(".inst-btn").forEach((el) => {
      const isAct = el.dataset.key === cfg.preset;
      el.classList.toggle("active", isAct);
      el.style.borderColor = isAct ? inst.color : "";
    });
    $("presetDescMeta").textContent = inst.desc;
    $("yAxisDesc").textContent = inst.y_label;
    $("zAxisDesc").textContent = inst.z_label;

    // Range & Center display (e.g. C3–C7 · C5 for ±2 octaves around C5)
    const rng = state.bootstrap.range || {};
    const rootPc = Math.max(0, state.bootstrap.notes.indexOf(cfg.root_note));
    const ctrMidi = rng.center_midi !== undefined ? rng.center_midi : (cfg.center_octave + 1) * 12 + rootPc;
    const baseMidi = rng.base_midi !== undefined ? rng.base_midi : ctrMidi - cfg.octave_span * 6;
    const topMidi = rng.top_midi !== undefined ? rng.top_midi : baseMidi + cfg.octave_span * 12;
    $("rangeDisplay").textContent = `${midiToLabel(baseMidi)}–${midiToLabel(topMidi)} · ${midiToLabel(ctrMidi)}`;
    $("roundBadge").textContent = ROUND_SHORT[cfg.rounding_mode] || "INIT";

    // Selects & Zoom
    $("roundingModeSelect").value = cfg.rounding_mode;
    $("scaleSelect").value = cfg.scale;
    $("rootSelect").value = cfg.root_note;
    $("centerOctSelect").value = String(cfg.center_octave);
    const spanNum = Number(cfg.octave_span);
    $("zoomSlider").value = spanNum.toFixed(1);
    const halfOct = spanNum * 0.5;
    const halfTxt = Number.isInteger(halfOct) ? `±${halfOct}` : `±${halfOct.toFixed(1)}`;
    $("zoomVal").textContent = `${spanNum.toFixed(1)} oct (${halfTxt})`;
    document.querySelectorAll(".z-chip").forEach((btn) => {
      btn.classList.toggle("active", Math.abs(Number(btn.dataset.span) - spanNum) < 0.05);
    });
    if (cfg.output_device !== null && cfg.output_device !== undefined) {
      $("outputDevSelect").value = String(cfg.output_device);
    }

    // Sliders
    $("roundRateSlider").value = Math.round(cfg.round_rate * 100);
    $("roundRateVal").textContent = `${Math.round(cfg.round_rate * 100)}%`;

    $("zSensSlider").value = Math.round(cfg.z_sensitivity * 100);
    $("zSensVal").textContent = `${Math.round(cfg.z_sensitivity * 100)}%`;

    $("brightSlider").value = Math.round(cfg.brightness * 100);
    $("brightVal").textContent = `${Math.round(cfg.brightness * 100)}%`;

    $("reverbSlider").value = Math.round(cfg.reverb_wet * 100);
    $("reverbVal").textContent = `${Math.round(cfg.reverb_wet * 100)}%`;

    $("attackSlider").value = Math.round(cfg.attack_ms);
    $("attackVal").textContent = `${Math.round(cfg.attack_ms)} ms`;

    $("releaseSlider").value = Math.round(cfg.release_ms);
    $("releaseVal").textContent = `${Math.round(cfg.release_ms)} ms`;

    $("chorusSlider").value = Math.round(cfg.chorus_wet * 100);
    $("chorusVal").textContent = `${Math.round(cfg.chorus_wet * 100)}%`;

    $("droneVolSlider").value = Math.round((cfg.drone_volume ?? 0.24) * 100);
    $("droneVolVal").textContent = `${Math.round((cfg.drone_volume ?? 0.24) * 100)}%`;

    $("volSlider").value = Math.round(cfg.master_volume * 100);
    $("volVal").textContent = `${Math.round(cfg.master_volume * 100)}%`;

    // Toggles
    $("scaleFoldBtn").classList.toggle("active", Boolean(cfg.scale_fold));
    $("monoBtn").classList.toggle("active", Boolean(cfg.mono_mode));
    $("splitBtn").classList.toggle("active", Boolean(cfg.split_enabled));
    $("droneBtn").classList.toggle("active", Boolean(cfg.drone_enabled));
    $("mpeBtn").classList.toggle("active", Boolean(cfg.mpe_enabled));

    const hMode = cfg.haptic_frets || "off";
    $("hapticBtn").textContent = HAPTIC_LABEL[hMode] || "✦ Taptic: Off";
    $("hapticBtn").classList.toggle("active", hMode !== "off");

    syncDynamicTelemetryUI();
  }

  function syncDynamicTelemetryUI() {
    const tp = state.trackpad || {};
    const au = state.audio || {};
    const mpe = state.mpe || {};

    $("tpLiveDot").classList.toggle("offline", !tp.running);
    if (tp.running) {
      const dimTxt = tp.width_mm ? `${tp.width_mm}×${tp.height_mm}mm` : "Multitouch";
      const ft = tp.supports_force ? " · Force Touch" : "";
      $("tpMetaLabel").textContent = `MacBook Trackpad · ${dimTxt}${ft}`;
    } else {
      $("tpMetaLabel").textContent = tp.error || "Pointer / Keyboard Mode";
    }

    $("tpRatePill").textContent = `${Math.round(tp.rate_hz || 0)} Hz`;
    $("cpuPill").textContent = `${(au.cpu_pct || 0).toFixed(1)}% DSP`;
    $("latencyPill").textContent = `${(au.output_latency_ms || 0).toFixed(1)} ms`;
    $("voiceCounter").textContent = String(au.active_voices ?? state.voices.length);

    if (mpe.enabled) {
      $("mpeMetaLabel").textContent = `CoreMIDI MPE · ±${mpe.bend_range} st · ${mpe.active_channels || 0} ch`;
    } else {
      $("mpeMetaLabel").textContent = "CoreMIDI MPE · Paused";
    }

    // Lock, Sustain, Record, Mute, Learn
    const locked = Boolean(state.lock && state.lock.engaged);
    $("lockBtn").classList.toggle("active", locked);
    $("lockBtn").innerHTML = locked
      ? `🔓 Unlock <kbd>Esc</kbd>`
      : `🔒 Lock <kbd>L</kbd>`;
    $("surfacePanel").classList.toggle("locked", locked);
    $("lockBanner").classList.toggle("hidden", !locked);

    const tut = state.tutorial || { active: false };
    $("learnBtn").classList.toggle("active", Boolean(tut.active));
    syncTutorialDock(tut);

    $("sustainBtn").classList.toggle("active", Boolean(state.sustain));

    const rec = Boolean(au.recording);
    $("recordBtn").classList.toggle("active", rec);
    $("recordBtn").textContent = rec ? `■ ${(au.recording_duration_s || 0).toFixed(1)}s` : "● Rec";

    const muted = Boolean(au.muted);
    $("muteBtn").classList.toggle("active", muted);
    $("muteBtn").textContent = muted ? "🔇" : "🔊";

    // Active Voice Telemetry Strip
    const strip = $("voiceStrip");
    if (!state.voices.length) {
      strip.innerHTML = `<span class="voice-placeholder">Touch your MacBook trackpad (or drag surface / press A–K) · Press L to Lock cursor while playing</span>`;
    } else {
      const inst = activeInstrument();
      strip.innerHTML = state.voices
        .map((v) => {
          const sign = v.cents >= 0 ? "+" : "";
          const vib = v.vib > 0.25 ? " · VIB" : "";
          const zPct = Math.round(v.z * 100);
          const yPct = Math.round(v.y * 100);
          return `
            <span class="voice-pill ${v.sustained ? "sustained" : ""}" style="border-color:${inst.color}aa">
              <span class="voice-note" style="color:${inst.color}">${v.note}</span>
              <span class="voice-meta">${sign}${v.cents.toFixed(0)}¢ · ${v.hz.toFixed(0)}Hz · Z:${zPct}% Y:${yPct}%${vib}</span>
            </span>
          `;
        })
        .join("");
    }

    // Calibration Modal sync
    const cal = state.calibration || {};
    const modal = $("calModal");
    if (cal.active) {
      modal.classList.remove("hidden");
      $("calMessage").textContent = cal.message || "";
      $("calStageBadge").textContent =
        cal.stage === "soft" ? "STEP 1 · WHISPER TOUCH" : "STEP 2 · FIRM FORTE PRESS";
      $("calRawZ").textContent = (cal.last_raw_z || 0).toFixed(2);
      const count = cal.stage === "soft" ? cal.soft_count || 0 : cal.firm_count || 0;
      const pct = Math.min(100, Math.round((count / Math.max(1, cal.target_count || 35)) * 100));
      $("calProgressFill").style.width = `${pct}%`;
      $("calRangeInfo").textContent = `Current floor ${(cal.z_floor || 0.42).toFixed(2)} → ceiling ${(cal.z_ceil || 2.55).toFixed(2)}`;
    } else if (!modal.classList.contains("hidden")) {
      modal.classList.add("hidden");
      if (cal.stage === "done" && cal.message) {
        showToast(cal.message, 3200);
      }
    }
  }

  function syncTutorialDock(tut) {
    const dock = $("tutorialDock");
    if (!dock) return;
    if (!tut || !tut.active || !tut.phrase) {
      dock.classList.add("hidden");
      state.lastTutorialPhraseId = null;
      return;
    }
    dock.classList.remove("hidden");

    // If the server auto-advanced to a new phrase (e.g. Ragamalika scale shift), refresh scale markers!
    if (state.lastTutorialPhraseId && state.lastTutorialPhraseId !== tut.phrase.id) {
      refreshBootstrapState();
    }
    state.lastTutorialPhraseId = tut.phrase.id;

    if ($("tutLessonSelect").value !== tut.lesson_id) {
      $("tutLessonSelect").value = tut.lesson_id;
    }
    $("tutPhraseLabel").textContent = `${tut.phrase_index + 1} / ${tut.phrase_count} · ${tut.phrase.title}`;
    $("tutTip").textContent = tut.phrase.tip || tut.phrase.subtitle || "";

    const demoPlaying = Boolean(tut.demo && tut.demo.playing);
    const demoFull = Boolean(tut.demo && tut.demo.full_song);
    const fullBtn = $("tutFullSongBtn");
    const demoBtn = $("tutDemoBtn");
    fullBtn.classList.toggle("playing", demoPlaying && demoFull);
    fullBtn.textContent = demoPlaying && demoFull ? "■ Stop Song" : "▶ Full Song";
    demoBtn.classList.toggle("playing", demoPlaying && !demoFull);
    demoBtn.textContent = demoPlaying && !demoFull ? "■ Stop" : "▶ Phrase";

    // Full-song timeline progress bar
    const pRow = $("tutProgressRow");
    if (demoPlaying && tut.demo.total_s > 0) {
      pRow.classList.remove("hidden");
      $("tutProgressFill").style.width = `${Math.min(100, Math.round((tut.demo.progress || 0) * 100))}%`;
      const fmtT = (sec) => {
        const s = Math.max(0, Math.round(sec));
        return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
      };
      $("tutTimeLabel").textContent = `${fmtT(tut.demo.elapsed_s || 0)} / ${fmtT(tut.demo.total_s || 0)}`;
    } else {
      pRow.classList.add("hidden");
    }

    $("tutLoopBtn").classList.toggle("active", Boolean(tut.loop_phrase));

    const notes = tut.phrase.notes || [];
    const ribbon = $("tutRibbon");
    ribbon.innerHTML = notes
      .map((n, idx) => {
        const isDone = idx < tut.step_index || tut.phrase_completed;
        const isCurr = !tut.phrase_completed && idx === tut.step_index;
        const isDemo = demoPlaying && idx === tut.demo.note_index;
        const cls = isDemo ? "demo-now" : isDone ? "done" : isCurr ? "current" : "";
        const tick = isDone ? "✓ " : "";
        const lyr = n.lyric && n.lyric !== n.label ? `<span class="lyric">${n.lyric}</span>` : "";
        return `<span class="tut-step-chip ${cls}"><span class="swara">${tick}${n.label}</span>${lyr}</span>`;
      })
      .join("");

    const fb = $("tutFeedback");
    fb.classList.remove("good");
    if (tut.phrase_completed) {
      fb.textContent = "✨ PHRASE COMPLETE!";
      fb.classList.add("good");
    } else if (demoPlaying) {
      const dn = notes[tut.demo.note_index];
      fb.textContent = dn ? `DEMO: ${dn.label}${dn.lyric ? " · " + dn.lyric : ""}` : "PLAYING DEMO…";
    } else if (tut.on_target) {
      fb.textContent = "✓ IN TUNE — HOLD!";
      fb.classList.add("good");
    } else if (tut.cents_error !== null && tut.cents_error !== undefined) {
      const err = Math.round(tut.cents_error);
      fb.textContent = err < 0 ? `→ GLIDE RIGHT (${Math.abs(err)}¢ flat)` : `← GLIDE LEFT (${err}¢ sharp)`;
    } else {
      const cur = notes[tut.step_index];
      fb.textContent = cur ? `TOUCH ${cur.label} (${cur.note_name})` : "FOLLOW THE GLOWING PATH";
    }
  }

  function updateTrails(voices) {
    const now = performance.now();
    const activeIds = new Set();
    for (const v of voices) {
      activeIds.add(v.id);
      let pts = state.trails.get(v.id);
      if (!pts) {
        pts = [];
        state.trails.set(v.id, pts);
      }
      const roundedX = v.rx !== undefined ? v.rx : v.x;
      pts.push({ x: roundedX, rawX: v.x, y: v.y, z: v.z, t: now });
      if (pts.length > 72) pts.shift();
    }

    for (const [fid, pts] of state.trails.entries()) {
      const kept = pts.filter((p) => now - p.t < 1100);
      if (kept.length === 0 && !activeIds.has(fid)) {
        state.trails.delete(fid);
      } else {
        state.trails.set(fid, kept);
      }
    }
  }

  // =========================================================================
  // 60 FPS RENDERING: 01 MEEND SURFACE + 02 OSCILLOSCOPE & SPECTRUM
  // =========================================================================
  function fitCanvas(canvas) {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width * dpr));
    const h = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    return { w, h, dpr };
  }

  function renderSurface() {
    const canvas = $("surfaceCanvas");
    if (!canvas) return;
    const { w, h, dpr } = fitCanvas(canvas);
    const ctx = canvas.getContext("2d");
    const cfg = state.config;
    const inst = activeInstrument();
    const now = performance.now();

    // Rich dark obsidian surface backdrop
    const bgGrad = ctx.createLinearGradient(0, 0, 0, h);
    bgGrad.addColorStop(0, "#0c101a");
    bgGrad.addColorStop(0.5, "#120d16");
    bgGrad.addColorStop(1, "#090c14");
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, w, h);

    // Subtle horizontal Y-axis guide bands
    ctx.strokeStyle = "rgba(255, 255, 255, 0.065)";
    ctx.lineWidth = 1;
    for (let i = 1; i < 4; i++) {
      const yy = Math.round((h * i) / 4) + 0.5;
      ctx.beginPath();
      ctx.moveTo(0, yy);
      ctx.lineTo(w, yy);
      ctx.stroke();
    }

    // Subtle etched MEEND monogram watermark when no voices and no tutorial active
    if (!state.voices.length && !(state.tutorial && state.tutorial.active)) {
      ctx.save();
      ctx.fillStyle = "rgba(255, 255, 255, 0.04)";
      ctx.font = `800 ${Math.round(Math.min(w, h) * 0.16)}px -apple-system, BlinkMacSystemFont, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("MEEND", w * 0.5, h * 0.52);
      ctx.restore();
    }

    // Round-via-Y zone hint gradient at bottom of surface
    if (cfg && cfg.rounding_mode === "round_y") {
      const yGrad = ctx.createLinearGradient(0, h, 0, h * 0.35);
      yGrad.addColorStop(0, "rgba(72, 240, 226, 0.14)");
      yGrad.addColorStop(1, "rgba(72, 240, 226, 0)");
      ctx.fillStyle = yGrad;
      ctx.fillRect(0, h * 0.35, w, h * 0.65);
    }

    // Split Bass divider
    if (cfg && cfg.split_enabled) {
      const sx = cfg.split_point * w;
      ctx.fillStyle = "rgba(203, 160, 255, 0.09)";
      ctx.fillRect(0, 0, sx, h);
      ctx.strokeStyle = "rgba(203, 160, 255, 0.72)";
      ctx.setLineDash([6 * dpr, 5 * dpr]);
      ctx.lineWidth = 1.6 * dpr;
      ctx.beginPath();
      ctx.moveTo(sx, 44 * dpr);
      ctx.lineTo(sx, h - 40 * dpr);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = "#d9baff";
      ctx.font = `700 ${10.5 * dpr}px ui-monospace, Menlo, monospace`;
      ctx.fillText("BASS ZONE", 14 * dpr, 64 * dpr);
    }

    // Pitch / Scale Vertical Guide Lines (high-contrast legible labels)
    const padTop = 48 * dpr;
    const padBot = 40 * dpr;
    const markers = state.markers || [];
    const showAllInScaleLabels = markers.filter((m) => m.in_scale).length <= 28;
    for (const mk of markers) {
      const mx = mk.x * w;
      const isCenterRoot = mk.is_root && Math.abs(mk.x - 0.5) < 0.025;
      if (isCenterRoot) {
        ctx.strokeStyle = "rgba(72, 240, 226, 0.65)";
        ctx.lineWidth = 2.2 * dpr;
      } else if (mk.is_root) {
        ctx.strokeStyle = "rgba(255, 202, 87, 0.56)";
        ctx.lineWidth = 1.8 * dpr;
      } else if (mk.in_scale) {
        ctx.strokeStyle = mk.is_black
          ? "rgba(235, 242, 252, 0.22)"
          : "rgba(235, 242, 252, 0.34)";
        ctx.lineWidth = 1 * dpr;
      } else {
        ctx.strokeStyle = "rgba(255, 255, 255, 0.09)";
        ctx.lineWidth = 1 * dpr;
      }
      ctx.beginPath();
      ctx.moveTo(mx, padTop);
      ctx.lineTo(mx, h - padBot);
      ctx.stroke();

      // Subtle black-key vertical tint band for visual orientation
      if (mk.is_black && mk.in_scale && !cfg.scale_fold) {
        ctx.fillStyle = "rgba(242, 87, 116, 0.065)";
        ctx.fillRect(mx - 6 * dpr, padTop, 12 * dpr, h - padTop - padBot);
      }

      // High-contrast note labels at top of fingerboard
      if (mk.is_root || (mk.in_scale && showAllInScaleLabels)) {
        const lx = Math.max(18 * dpr, Math.min(w - 18 * dpr, mx));
        ctx.fillStyle = isCenterRoot
          ? "#7cfaf0"
          : mk.is_root
            ? "#ffd269"
            : "rgba(235, 242, 252, 0.84)";
        ctx.font = `${mk.is_root ? "700" : "600"} ${(mk.is_root ? 11 : 10) * dpr}px ui-monospace, Menlo, monospace`;
        ctx.textAlign = "center";
        ctx.fillText(mk.name, lx, padTop - 7 * dpr);
        if (Math.abs(mk.cents) >= 3) {
          ctx.fillStyle = "#6bf5e9";
          ctx.font = `600 ${8.5 * dpr}px ui-monospace, Menlo, monospace`;
          const sgn = mk.cents > 0 ? "+" : "";
          ctx.fillText(`${sgn}${Math.round(mk.cents)}¢`, lx, padTop + 11 * dpr);
        }
      }
    }
    ctx.textAlign = "left";

    // Draw illustrated guided tutorial ribbon, beacons, directional arrows & ghost demo orb
    if (state.tutorial && state.tutorial.active && state.tutorial.phrase) {
      renderTutorialOverlay(ctx, w, h, dpr, now, state.tutorial);
    }

    // Draw glowing pitch-ribbon trails
    for (const pts of state.trails.values()) {
      if (pts.length < 2) continue;
      for (let i = 1; i < pts.length; i++) {
        const a = pts[i - 1];
        const b = pts[i];
        const age = Math.max(0, 1 - (now - b.t) / 1100);
        const ax = a.x * w;
        const ay = (1 - a.y) * h;
        const bx = b.x * w;
        const by = (1 - b.y) * h;
        ctx.strokeStyle = inst.color;
        ctx.globalAlpha = age * age * (0.28 + 0.65 * b.z);
        ctx.lineWidth = (2.5 + 12 * b.z * age) * dpr;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;

    // Draw live active fingers with X/Y/Z pressure halos & raw-vs-rounded tethers
    if (cfg) {
      const demoActive = Boolean(state.tutorial && state.tutorial.demo && state.tutorial.demo.playing);
      for (const v of state.voices) {
        if (demoActive && v.id === 9000) continue;
        const rawX = v.x * w;
        const rndX = (v.rx !== undefined ? v.rx : v.x) * w;
        const fy = (1 - v.y) * h;
        const color = v.zone === "bass" ? "#CBA0FF" : inst.color;
        const radius = (12 + 44 * v.z) * dpr;

        // Ambient pressure bloom
        const glow = ctx.createRadialGradient(rndX, fy, 2 * dpr, rndX, fy, radius * 2.1);
        glow.addColorStop(0, `${color}72`);
        glow.addColorStop(0.5, `${color}28`);
        glow.addColorStop(1, "rgba(0,0,0,0)");
        ctx.fillStyle = glow;
        ctx.beginPath();
        ctx.arc(rndX, fy, radius * 2.1, 0, Math.PI * 2);
        ctx.fill();

        // Magnetic tether showing pitch-rounding pull (raw finger -> rounded pitch)
        if (Math.abs(rawX - rndX) > 2 * dpr) {
          ctx.strokeStyle = "rgba(72, 240, 226, 0.88)";
          ctx.lineWidth = 1.6 * dpr;
          ctx.beginPath();
          ctx.moveTo(rawX, fy);
          ctx.lineTo(rndX, fy);
          ctx.stroke();

          ctx.strokeStyle = "#7cfaf0";
          ctx.beginPath();
          ctx.arc(rawX, fy, 4 * dpr, 0, Math.PI * 2);
          ctx.stroke();
        }

        // Outer Z ring
        ctx.strokeStyle = color;
        ctx.lineWidth = (v.sustained ? 1.8 : 2.6) * dpr;
        if (v.sustained) ctx.setLineDash([4 * dpr, 4 * dpr]);
        ctx.beginPath();
        ctx.arc(rndX, fy, radius, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);

        // Inner core fingertip dot
        ctx.fillStyle = "#ffffff";
        ctx.beginPath();
        ctx.arc(rndX, fy, (4.5 + 4 * v.z) * dpr, 0, Math.PI * 2);
        ctx.fill();

        // Floating high-contrast pitch tag right above finger
        const sign = v.cents >= 0 ? "+" : "";
        const label = `${v.note} ${sign}${Math.round(v.cents)}¢`;
        ctx.font = `700 ${11.5 * dpr}px ui-monospace, Menlo, monospace`;
        const tw = ctx.measureText(label).width;
        const bx = Math.max(8 * dpr, Math.min(w - tw - 16 * dpr, rndX - tw / 2 - 6 * dpr));
        const by = Math.max(50 * dpr, fy - radius - 26 * dpr);
        ctx.fillStyle = "rgba(10, 14, 22, 0.94)";
        ctx.fillRect(bx, by, tw + 14 * dpr, 20 * dpr);
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.2 * dpr;
        ctx.strokeRect(bx, by, tw + 14 * dpr, 20 * dpr);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(label, bx + 7 * dpr, by + 14 * dpr);
      }
    }
  }

  function renderTutorialOverlay(ctx, w, h, dpr, now, tut) {
    const notes = tut.phrase.notes || [];
    if (!notes.length) return;
    const padTop = 58 * dpr;
    const padBot = 52 * dpr;
    const usableH = Math.max(40 * dpr, h - padTop - padBot);

    const toPt = (n) => ({
      x: n.x * w,
      y: padTop + (1 - n.y) * usableH,
      z: n.z || 0.6,
      n,
    });
    const pts = notes.map(toPt);
    const stepIdx = Math.min(notes.length - 1, tut.step_index || 0);
    const demoPlaying = Boolean(tut.demo && tut.demo.playing);

    // 1. Target pitch tolerance corridor (±48 cents sweet spot)
    if (!tut.phrase_completed && state.config) {
      const targetPt = pts[stepIdx];
      const tolFrac = (tut.tolerance_cents || 48) / 100 / Math.max(6, state.config.octave_span * 12);
      const bandW = Math.max(14 * dpr, tolFrac * 2 * w);
      const grad = ctx.createLinearGradient(targetPt.x - bandW / 2, 0, targetPt.x + bandW / 2, 0);
      const col = tut.on_target ? "78, 245, 180" : "255, 202, 87";
      grad.addColorStop(0, `rgba(${col}, 0)`);
      grad.addColorStop(0.5, `rgba(${col}, 0.22)`);
      grad.addColorStop(1, `rgba(${col}, 0)`);
      ctx.fillStyle = grad;
      ctx.fillRect(targetPt.x - bandW / 2, 48 * dpr, bandW, h - 88 * dpr);
    }

    // 2. Curved continuous meend path connecting every beacon in the phrase
    for (let i = 0; i < pts.length - 1; i++) {
      const a = pts[i];
      const b = pts[i + 1];
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      // Gentle artistic arc so repeated/horizontal notes still show readable flow
      const arch = Math.abs(dx) < 12 * dpr ? -24 * dpr : -Math.sign(dx || 1) * Math.min(26 * dpr, Math.abs(dx) * 0.14);
      const cx = (a.x + b.x) * 0.5;
      const cy = (a.y + b.y) * 0.5 + arch;

      const segDone = i + 1 < tut.step_index || tut.phrase_completed;
      const segActive = !tut.phrase_completed && i + 1 === tut.step_index;
      const segDemo = demoPlaying && i + 1 === tut.demo.note_index;

      ctx.save();
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.quadraticCurveTo(cx, cy, b.x, b.y);
      ctx.lineCap = "round";
      if (segDone) {
        ctx.strokeStyle = "rgba(78, 245, 180, 0.85)";
        ctx.lineWidth = (3.5 + 4 * b.z) * dpr;
      } else if (segActive || segDemo) {
        ctx.strokeStyle = segDemo ? "#48f0e2" : "#ffca57";
        ctx.lineWidth = (4 + 4.5 * b.z) * dpr;
        ctx.shadowColor = segDemo ? "#48f0e2" : "#ffca57";
        ctx.shadowBlur = 12 * dpr;
      } else {
        ctx.strokeStyle = "rgba(150, 215, 255, 0.42)";
        ctx.lineWidth = (2.2 + 2.5 * b.z) * dpr;
        ctx.setLineDash([6 * dpr, 5 * dpr]);
      }
      ctx.stroke();
      ctx.restore();

      // Animated flowing chevron on the active glide segment showing direction
      if (segActive || segDemo) {
        const phase = ((now * 0.0014) % 1);
        const t = 0.2 + 0.65 * phase;
        const omt = 1 - t;
        const px = omt * omt * a.x + 2 * omt * t * cx + t * t * b.x;
        const py = omt * omt * a.y + 2 * omt * t * cy + t * t * b.y;
        const tx = 2 * omt * (cx - a.x) + 2 * t * (b.x - cx);
        const ty = 2 * omt * (cy - a.y) + 2 * t * (b.y - cy);
        const ang = Math.atan2(ty, tx);

        ctx.save();
        ctx.translate(px, py);
        ctx.rotate(ang);
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2.2 * dpr;
        ctx.beginPath();
        ctx.moveTo(-5 * dpr, -5 * dpr);
        ctx.lineTo(3 * dpr, 0);
        ctx.lineTo(-5 * dpr, 5 * dpr);
        ctx.stroke();
        ctx.restore();
      }
    }

    // 3. Swara + Lyric beacons along the curve
    pts.forEach((pt, idx) => {
      const isDone = idx < tut.step_index || tut.phrase_completed;
      const isCurr = !tut.phrase_completed && idx === tut.step_index;
      const isDemo = demoPlaying && idx === tut.demo.note_index;
      const r = (isCurr || isDemo ? 16 : 12.5) * dpr;

      // Pulsing target ring
      if (isCurr && !demoPlaying) {
        const pulse = (now * 0.0022) % 1;
        ctx.strokeStyle = tut.on_target
          ? `rgba(78, 245, 180, ${(1 - pulse) * 0.85})`
          : `rgba(255, 202, 87, ${(1 - pulse) * 0.85})`;
        ctx.lineWidth = 2.2 * dpr;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, r + pulse * 24 * dpr, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Medallion body
      ctx.fillStyle = isDone
        ? "rgba(16, 46, 36, 0.95)"
        : isDemo
          ? "rgba(12, 46, 50, 0.95)"
          : isCurr
            ? "rgba(52, 36, 8, 0.96)"
            : "rgba(14, 20, 34, 0.92)";
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = isDone
        ? "#4ef5b4"
        : isDemo
          ? "#48f0e2"
          : isCurr
            ? "#ffca57"
            : "rgba(173, 187, 212, 0.72)";
      ctx.lineWidth = (isCurr || isDemo ? 2.6 : 1.6) * dpr;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
      ctx.stroke();

      // Hold-progress emerald arc around current beacon
      if (isCurr && tut.hold_progress > 0.01) {
        ctx.strokeStyle = "#4ef5b4";
        ctx.lineWidth = 3.5 * dpr;
        ctx.beginPath();
        ctx.arc(
          pt.x,
          pt.y,
          r + 4 * dpr,
          -Math.PI / 2,
          -Math.PI / 2 + Math.PI * 2 * Math.min(1, tut.hold_progress)
        );
        ctx.stroke();
      }

      // Swara badge text inside medallion
      ctx.fillStyle = "#ffffff";
      ctx.font = `800 ${(isCurr ? 10.5 : 9.5) * dpr}px ui-monospace, Menlo, monospace`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(isDone ? "✓" : pt.n.label, pt.x, pt.y + 0.5 * dpr);

      // Lyric syllable pill neatly beneath beacon (staggered slightly on alternating indices to stay crisp)
      const lyricTxt = pt.n.lyric || `${idx + 1}`;
      const lyOff = r + (idx % 2 === 0 ? 14 : 26) * dpr;
      ctx.font = `700 ${9.5 * dpr}px ui-monospace, Menlo, monospace`;
      const tw = ctx.measureText(lyricTxt).width;
      const lx = Math.max(tw / 2 + 8 * dpr, Math.min(w - tw / 2 - 8 * dpr, pt.x));
      const ly = Math.min(h - 46 * dpr, pt.y + lyOff);
      ctx.fillStyle = "rgba(10, 14, 24, 0.9)";
      ctx.fillRect(lx - tw / 2 - 5 * dpr, ly - 7 * dpr, tw + 10 * dpr, 14 * dpr);
      ctx.fillStyle = isCurr ? "#ffe8a8" : isDone ? "#9ffbd8" : "#cfd9ea";
      ctx.fillText(lyricTxt, lx, ly + 0.5 * dpr);
    });
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    // 4. Live directional arrow from player's fingertip toward target beacon
    if (!tut.phrase_completed && !demoPlaying) {
      const targetPt = pts[stepIdx];
      const playerVoice = state.voices.find((v) => v.active && v.id !== 9000);
      if (playerVoice) {
        const vx = (playerVoice.rx !== undefined ? playerVoice.rx : playerVoice.x) * w;
        const vy = (1 - playerVoice.y) * h;
        const dist = Math.hypot(targetPt.x - vx, targetPt.y - vy);
        if (dist > 26 * dpr) {
          ctx.save();
          ctx.strokeStyle = tut.on_target ? "#4ef5b4" : "#ffca57";
          ctx.lineWidth = 2 * dpr;
          ctx.setLineDash([5 * dpr, 4 * dpr]);
          ctx.beginPath();
          ctx.moveTo(vx, vy);
          ctx.lineTo(targetPt.x, targetPt.y);
          ctx.stroke();
          ctx.restore();
        }
      }
    }

    // 5. Animated luminous Ghost Guide Orb + Concert Lyric Banner during ▶ Demo / ▶ Full Song
    if (demoPlaying && tut.demo) {
      const dn = notes[tut.demo.note_index];
      const bannerTxt = `${tut.title.toUpperCase()}  ·  ${tut.phrase.title}${dn && dn.lyric ? "  —  " + dn.lyric : ""}`;
      ctx.save();
      ctx.font = `700 ${11.5 * dpr}px ui-monospace, Menlo, monospace`;
      const btw = ctx.measureText(bannerTxt).width;
      const bx = Math.max(12 * dpr, (w - btw - 24 * dpr) * 0.5);
      const by = h - 74 * dpr;
      ctx.fillStyle = "rgba(10, 16, 28, 0.92)";
      ctx.fillRect(bx, by, btw + 24 * dpr, 24 * dpr);
      ctx.strokeStyle = "rgba(72, 240, 226, 0.72)";
      ctx.lineWidth = 1.2 * dpr;
      ctx.strokeRect(bx, by, btw + 24 * dpr, 24 * dpr);
      ctx.fillStyle = "#ffe8a8";
      ctx.fillText(bannerTxt, bx + 12 * dpr, by + 16 * dpr);
      ctx.restore();

      if (tut.demo.z > 0.01) {
        const gx = tut.demo.x * w;
        const gy = padTop + (1 - tut.demo.y) * usableH;
        const gr = (14 + 36 * tut.demo.z) * dpr;
        const gGlow = ctx.createRadialGradient(gx, gy, 2 * dpr, gx, gy, gr * 2.0);
        gGlow.addColorStop(0, "rgba(72, 240, 226, 0.92)");
        gGlow.addColorStop(0.5, "rgba(255, 202, 87, 0.32)");
        gGlow.addColorStop(1, "rgba(72, 240, 226, 0)");
        ctx.fillStyle = gGlow;
        ctx.beginPath();
        ctx.arc(gx, gy, gr * 2.0, 0, Math.PI * 2);
        ctx.fill();

        ctx.strokeStyle = "#93fbf2";
        ctx.lineWidth = 2.8 * dpr;
        ctx.beginPath();
        ctx.arc(gx, gy, gr, 0, Math.PI * 2);
        ctx.stroke();

        ctx.fillStyle = "#ffffff";
        ctx.beginPath();
        ctx.arc(gx, gy, 6.5 * dpr, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  function renderAcoustics() {
    const canvas = $("acousticsCanvas");
    if (!canvas) return;
    const { w, h, dpr } = fitCanvas(canvas);
    const ctx = canvas.getContext("2d");
    const inst = activeInstrument();

    ctx.fillStyle = "#080b12";
    ctx.fillRect(0, 0, w, h);

    const top = 38 * dpr;
    const bot = h - 36 * dpr;
    const midY = top + (bot - top) * 0.5;
    const splitX = Math.round(w * 0.46);

    ctx.strokeStyle = "rgba(255, 255, 255, 0.14)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(splitX + 0.5, top);
    ctx.lineTo(splitX + 0.5, bot);
    ctx.stroke();

    // Left: Glowing Oscilloscope
    ctx.strokeStyle = "rgba(255, 255, 255, 0.11)";
    ctx.beginPath();
    ctx.moveTo(12 * dpr, midY);
    ctx.lineTo(splitX - 10 * dpr, midY);
    ctx.stroke();

    const wave = state.wave || [];
    if (wave.length > 2) {
      const spanW = splitX - 24 * dpr;
      const ampH = (bot - top) * 0.44;
      ctx.strokeStyle = inst.color;
      ctx.lineWidth = 2.2 * dpr;
      ctx.shadowColor = inst.color;
      ctx.shadowBlur = 8 * dpr;
      ctx.beginPath();
      for (let i = 0; i < wave.length; i++) {
        const x = 12 * dpr + (i / (wave.length - 1)) * spanW;
        const y = midY - Math.max(-1, Math.min(1, wave[i] * 1.45)) * ampH;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.shadowBlur = 0;
    }

    // Right: 36-Band Log Harmonic Spectrum
    const spec = state.spectrum || [];
    if (spec.length > 0) {
      const sx0 = splitX + 14 * dpr;
      const sw = w - sx0 - 14 * dpr;
      const barW = sw / spec.length;
      const barH = bot - top;
      for (let i = 0; i < spec.length; i++) {
        const v = Math.max(0, Math.min(1, spec[i]));
        const bh = Math.max(2.5 * dpr, v * barH);
        const bx = sx0 + i * barW;
        const by = bot - bh;
        const grad = ctx.createLinearGradient(0, bot, 0, by);
        grad.addColorStop(0, "rgba(72, 240, 226, 0.45)");
        grad.addColorStop(0.6, `${inst.color}dd`);
        grad.addColorStop(1, "#ffffff");
        ctx.fillStyle = grad;
        ctx.fillRect(bx + 1 * dpr, by, Math.max(1.5 * dpr, barW - 2.5 * dpr), bh);
      }
    }
  }

  function animLoop() {
    renderSurface();
    renderAcoustics();
    requestAnimationFrame(animLoop);
  }

  // =========================================================================
  // INTERACTIVE POINTER + KEYBOARD FALLBACK & GLOBAL HOTKEYS
  // =========================================================================
  function bindSurfacePointer() {
    const canvas = $("surfaceCanvas");
    const emitFromEvent = (e, active) => {
      const rect = canvas.getBoundingClientRect();
      const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
      const y = Math.max(0, Math.min(1, 1 - (e.clientY - rect.top) / Math.max(1, rect.height)));
      let z = state.virtualZ;
      if (e.shiftKey) z = 0.96;
      else if (e.altKey) z = 0.25;
      sendWs({ action: "touch", id: state.pointerId, active, x, y, z });
    };

    canvas.addEventListener("pointerdown", (e) => {
      if (state.lock && state.lock.engaged) return;
      state.pointerDown = true;
      canvas.setPointerCapture(e.pointerId);
      emitFromEvent(e, true);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!state.pointerDown) return;
      emitFromEvent(e, true);
    });
    const endPointer = (e) => {
      if (!state.pointerDown) return;
      state.pointerDown = false;
      emitFromEvent(e, false);
    };
    canvas.addEventListener("pointerup", endPointer);
    canvas.addEventListener("pointercancel", endPointer);
    canvas.addEventListener(
      "wheel",
      (e) => {
        if (!state.pointerDown) return;
        e.preventDefault();
        state.virtualZ = Math.max(0.1, Math.min(1.0, state.virtualZ - e.deltaY * 0.002));
        emitFromEvent(e, true);
      },
      { passive: false }
    );
  }

  function bindControls() {
    $("lockBtn").addEventListener("click", async () => {
      const next = !(state.lock && state.lock.engaged);
      try {
        const res = await apiPost("/api/lock", { engaged: next });
        state.lock = { engaged: Boolean(res.engaged), trusted: Boolean(res.trusted) };
        if (next && !res.engaged) {
          showToast("Grant Accessibility to Terminal for native trackpad lock", 4000);
        } else if (res.engaged) {
          showToast("Trackpad locked — press Esc anytime to unlock", 2600);
        } else {
          showToast("Trackpad unlocked", 1600);
        }
        syncDynamicTelemetryUI();
      } catch (err) {
        showToast(`Lock error: ${err.message}`, 3000);
      }
    });

    $("sustainBtn").addEventListener("click", async () => {
      const next = !state.sustain;
      const res = await apiPost("/api/sustain", { engaged: next });
      state.sustain = Boolean(res.sustain);
      syncDynamicTelemetryUI();
    });

    $("recordBtn").addEventListener("click", async () => {
      const isRec = Boolean(state.audio && state.audio.recording);
      if (!isRec) {
        await apiPost("/api/record/start");
        showToast("Recording 48 kHz stereo WAV…", 2000);
      } else {
        const res = await apiPost("/api/record/stop");
        if (res.saved) {
          showToast(`Saved ${res.filename} (${res.duration_s}s)`, 4000);
        }
      }
    });

    $("panicBtn").addEventListener("click", async () => {
      await apiPost("/api/panic");
      showToast("All notes off", 1400);
    });

    $("muteBtn").addEventListener("click", () => {
      patchConfig({ muted: !(state.audio && state.audio.muted) });
    });

    // Selects, Center Octave steppers (1..7), and Continuous Zoom (0.5..8.0 octaves)
    $("roundingModeSelect").addEventListener("change", (e) => patchConfig({ rounding_mode: e.target.value }));
    $("scaleSelect").addEventListener("change", (e) => patchConfig({ scale: e.target.value }));
    $("rootSelect").addEventListener("change", (e) => patchConfig({ root_note: e.target.value }));
    $("centerOctSelect").addEventListener("change", (e) => patchConfig({ center_octave: Number(e.target.value) }));
    $("octDownBtn").addEventListener("click", () => {
      if (!state.config) return;
      patchConfig({ center_octave: Math.max(1, state.config.center_octave - 1) });
    });
    $("octUpBtn").addEventListener("click", () => {
      if (!state.config) return;
      patchConfig({ center_octave: Math.min(7, state.config.center_octave + 1) });
    });
    $("zoomSlider").addEventListener("input", (e) => {
      const span = Number(e.target.value);
      const halfOct = span * 0.5;
      const halfTxt = Number.isInteger(halfOct) ? `±${halfOct}` : `±${halfOct.toFixed(1)}`;
      $("zoomVal").textContent = `${span.toFixed(1)} oct (${halfTxt})`;
      patchConfig({ octave_span: span });
    });
    document.querySelectorAll(".z-chip").forEach((btn) => {
      btn.addEventListener("click", () => patchConfig({ octave_span: Number(btn.dataset.span) }));
    });
    $("outputDevSelect").addEventListener("change", (e) => {
      if (e.target.value !== "") patchConfig({ output_device: Number(e.target.value) });
    });

    // Sliders
    const bindSlider = (id, key, scale, valId, fmt) => {
      const el = $(id);
      el.addEventListener("input", () => {
        const raw = Number(el.value);
        $(valId).textContent = fmt(raw);
        patchConfig({ [key]: raw * scale });
      });
    };
    bindSlider("roundRateSlider", "round_rate", 0.01, "roundRateVal", (v) => `${v}%`);
    bindSlider("zSensSlider", "z_sensitivity", 0.01, "zSensVal", (v) => `${v}%`);
    bindSlider("brightSlider", "brightness", 0.01, "brightVal", (v) => `${v}%`);
    bindSlider("reverbSlider", "reverb_wet", 0.01, "reverbVal", (v) => `${v}%`);
    bindSlider("attackSlider", "attack_ms", 1.0, "attackVal", (v) => `${v} ms`);
    bindSlider("releaseSlider", "release_ms", 1.0, "releaseVal", (v) => `${v} ms`);
    bindSlider("chorusSlider", "chorus_wet", 0.01, "chorusVal", (v) => `${v}%`);
    bindSlider("droneVolSlider", "drone_volume", 0.01, "droneVolVal", (v) => `${v}%`);
    bindSlider("volSlider", "master_volume", 0.01, "volVal", (v) => `${v}%`);

    // Feature Toggles
    $("scaleFoldBtn").addEventListener("click", () => patchConfig({ scale_fold: !state.config.scale_fold }));
    $("monoBtn").addEventListener("click", () => patchConfig({ mono_mode: !state.config.mono_mode }));
    $("splitBtn").addEventListener("click", () => patchConfig({ split_enabled: !state.config.split_enabled }));
    $("droneBtn").addEventListener("click", () => patchConfig({ drone_enabled: !state.config.drone_enabled }));
    $("mpeBtn").addEventListener("click", () => patchConfig({ mpe_enabled: !state.config.mpe_enabled }));
    $("hapticBtn").addEventListener("click", () => {
      const cur = state.config.haptic_frets || "off";
      const nxt = HAPTIC_ORDER[(HAPTIC_ORDER.indexOf(cur) + 1) % HAPTIC_ORDER.length];
      patchConfig({ haptic_frets: nxt });
      showToast(`Taptic Engine frets: ${nxt.toUpperCase()}`, 1800);
    });

    // Illustrated Tutorial Mode controls
    $("learnBtn").addEventListener("click", () => {
      $("tutModal").classList.remove("hidden");
    });
    $("tutModalCloseBtn").addEventListener("click", () => {
      $("tutModal").classList.add("hidden");
    });
    $("tutModal").addEventListener("click", (e) => {
      if (e.target === $("tutModal")) $("tutModal").classList.add("hidden");
    });
    $("tutLessonSelect").addEventListener("change", async (e) => {
      const data = await apiPost("/api/tutorial/start", { lesson_id: e.target.value });
      applyBootstrap(data);
    });
    $("tutPrevBtn").addEventListener("click", async () => {
      if (!state.tutorial || !state.tutorial.active) return;
      const idx = Math.max(0, state.tutorial.phrase_index - 1);
      const data = await apiPost("/api/tutorial/phrase", { phrase_index: idx });
      applyBootstrap(data);
    });
    $("tutNextBtn").addEventListener("click", async () => {
      if (!state.tutorial || !state.tutorial.active) return;
      const idx = Math.min(state.tutorial.phrase_count - 1, state.tutorial.phrase_index + 1);
      const data = await apiPost("/api/tutorial/phrase", { phrase_index: idx });
      applyBootstrap(data);
    });
    $("tutFullSongBtn").addEventListener("click", async () => {
      const playingFull = Boolean(state.tutorial && state.tutorial.demo && state.tutorial.demo.playing && state.tutorial.demo.full_song);
      const st = playingFull
        ? await apiPost("/api/tutorial/demo/stop")
        : await apiPost("/api/tutorial/demo/full");
      state.tutorial = st;
      syncDynamicTelemetryUI();
    });
    $("tutDemoBtn").addEventListener("click", async () => {
      const playing = Boolean(state.tutorial && state.tutorial.demo && state.tutorial.demo.playing && !state.tutorial.demo.full_song);
      const st = await apiPost(
        playing ? "/api/tutorial/demo/stop" : "/api/tutorial/demo/start",
        { full_song: false }
      );
      state.tutorial = st;
      syncDynamicTelemetryUI();
    });
    $("tutRetryBtn").addEventListener("click", async () => {
      const st = await apiPost("/api/tutorial/retry");
      state.tutorial = st;
      syncDynamicTelemetryUI();
    });
    $("tutLoopBtn").addEventListener("click", async () => {
      const next = !(state.tutorial && state.tutorial.loop_phrase);
      const st = await apiPost("/api/tutorial/loop", { enabled: next });
      state.tutorial = st;
      syncDynamicTelemetryUI();
    });
    $("tutCloseBtn").addEventListener("click", async () => {
      const data = await apiPost("/api/tutorial/stop");
      applyBootstrap(data);
      showToast("Exited guided tutorial mode", 1600);
    });

    // Pressure Calibration Modal
    $("calZBtn").addEventListener("click", async () => {
      const st = await apiPost("/api/calibrate/start");
      state.calibration = st;
      syncDynamicTelemetryUI();
    });
    $("calCancelBtn").addEventListener("click", async () => {
      const st = await apiPost("/api/calibrate/cancel");
      state.calibration = st;
      syncDynamicTelemetryUI();
    });
    $("calApplyBtn").addEventListener("click", async () => {
      const st = await apiPost("/api/calibrate/apply");
      state.calibration = st;
      syncDynamicTelemetryUI();
    });
  }

  function bindKeyboard() {
    window.addEventListener("keydown", (e) => {
      if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) return;
      if (e.metaKey || e.ctrlKey) return;

      const key = e.key.toLowerCase();

      if (key === "escape") {
        if (!$("tutModal").classList.contains("hidden")) {
          $("tutModal").classList.add("hidden");
          return;
        }
        if (state.lock && state.lock.engaged) {
          apiPost("/api/lock", { engaged: false }).then((res) => {
            state.lock = { engaged: Boolean(res.engaged), trusted: Boolean(res.trusted) };
            syncDynamicTelemetryUI();
          });
        }
        return;
      }

      if (e.repeat) return;

      if (e.code === "Space") {
        e.preventDefault();
        sendWs({ action: "sustain", engaged: true });
        state.sustain = true;
        syncDynamicTelemetryUI();
        return;
      }

      if (key === "l" && !e.altKey) {
        $("lockBtn").click();
        return;
      }

      if (key >= "1" && key <= "8") {
        const idx = Number(key) - 1;
        if (state.instruments[idx]) {
          patchConfig({ preset: state.instruments[idx].key });
          showToast(state.instruments[idx].name, 1400);
        }
        return;
      }

      if (key === "[") {
        patchConfig({ center_octave: Math.max(1, state.config.center_octave - 1) });
        return;
      }
      if (key === "]") {
        patchConfig({ center_octave: Math.min(7, state.config.center_octave + 1) });
        return;
      }
      if (key === "-") {
        const nxt = Math.min(8.0, Math.round((state.config.octave_span + 0.5) * 2) / 2);
        patchConfig({ octave_span: nxt });
        showToast(`Zoom Out · ${nxt.toFixed(1)} octaves`, 1400);
        return;
      }
      if (key === "=" || key === "+") {
        const nxt = Math.max(0.5, Math.round((state.config.octave_span - 0.5) * 2) / 2);
        patchConfig({ octave_span: nxt });
        showToast(`Zoom In · ${nxt.toFixed(1)} octaves`, 1400);
        return;
      }

      if (key === "n") {
        const next = !state.config.drone_enabled;
        patchConfig({ drone_enabled: next });
        showToast(`Tanpura ${next ? "ON" : "OFF"}`, 1500);
        return;
      }

      if (key === "r") {
        const modes = ["unrounded", "round_initial", "continuous", "round_y"];
        const nxt = modes[(modes.indexOf(state.config.rounding_mode) + 1) % modes.length];
        patchConfig({ rounding_mode: nxt });
        showToast(`Rounding: ${state.bootstrap.rounding_modes[nxt].name}`, 1800);
        return;
      }

      if (key in KEY_TO_SEMI && key !== "l") {
        const semi = KEY_TO_SEMI[key];
        const span = Math.max(12, (state.config ? state.config.octave_span : 2) * 12);
        const x = Math.max(0, Math.min(1, semi / span));
        const fid = 2000 + semi;
        state.heldKeys.set(key, fid);
        const z = e.shiftKey ? 0.94 : e.altKey ? 0.28 : 0.72;
        sendWs({ action: "touch", id: fid, active: true, x, y: 0.45, z });
      }
    });

    window.addEventListener("keyup", (e) => {
      if (e.code === "Space") {
        sendWs({ action: "sustain", engaged: false });
        state.sustain = false;
        syncDynamicTelemetryUI();
        return;
      }
      const key = e.key.toLowerCase();
      if (state.heldKeys.has(key)) {
        const fid = state.heldKeys.get(key);
        state.heldKeys.delete(key);
        sendWs({ action: "touch", id: fid, active: false, x: 0.5, y: 0.45, z: 0 });
      }
    });

    window.addEventListener("blur", () => {
      if (state.heldKeys.size > 0 || state.pointerDown) {
        state.heldKeys.clear();
        state.pointerDown = false;
        sendWs({ action: "clear_virtual" });
      }
    });
  }

  function connectWebSocket() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    state.ws = ws;

    ws.onopen = () => {
      state.wsOpen = true;
    };
    ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.type === "telemetry") {
          state.voices = msg.voices || [];
          state.wave = msg.wave || [];
          state.spectrum = msg.spectrum || [];
          state.audio = msg.audio || state.audio;
          state.trackpad = msg.trackpad || state.trackpad;
          state.mpe = msg.mpe || state.mpe;
          state.lock = msg.lock || state.lock;
          state.sustain = Boolean(msg.sustain);
          state.calibration = msg.calibration || state.calibration;
          state.tutorial = msg.tutorial || state.tutorial;
          updateTrails(msg.voices || []);
          syncDynamicTelemetryUI();
        }
      } catch (_) {}
    };
    ws.onclose = () => {
      state.wsOpen = false;
      setTimeout(connectWebSocket, 900);
    };
  }

  async function init() {
    bindControls();
    bindSurfacePointer();
    bindKeyboard();
    try {
      const res = await fetch("/api/state");
      const boot = await res.json();
      applyBootstrap(boot);
    } catch (err) {
      showToast(`Failed to load Meend state: ${err.message}`, 4000);
    }
    connectWebSocket();
    requestAnimationFrame(animLoop);
  }

  init();
})();
