/* ==========================================================================
   Zack AI Video Translator Studio v2.0 — Core Application Controller (app.js)
   Coordinates:
     - 6-Step Horizontal Workflow Stepper (Import -> Transcribe -> Translate -> Voice -> Subtitles -> Export)
     - Smart Contextual Selection State (video | segment | speaker | subtitle | export)
     - Multi-Track Timeline zoom/expand sync + Resizable Script columns
     - Background job tracking, Undo/Redo, Keyboard Shortcuts & Telemetry
   ========================================================================== */

window.StudioApp = (function () {
  const STEPS = [
    { key: "import", num: 1, label: "Import", panel: "project_browser", ctx: "video" },
    { key: "transcribe", num: 2, label: "Transcribe", panel: "transcription", ctx: "segment" },
    { key: "translate", num: 3, label: "Translate", panel: "translation", ctx: "segment" },
    { key: "voice", num: 4, label: "Voice", panel: "speaker_manager", ctx: "speaker" },
    { key: "subtitles", num: 5, label: "Subtitles", panel: "subtitle_editor", ctx: "subtitle" },
    { key: "export", num: 6, label: "Export", panel: "export_settings", ctx: "export" },
  ];

  const state = {
    meta: null,
    settings: null,
    project: null,
    projectsList: [],
    templates: [],
    waveform: null,
    metrics: null,
    jobs: [],
    diagnostics: null,
    logs: [],
    activeJob: null,
    activeStep: "import",
    selectionContext: "video", // "video" | "segment" | "speaker" | "subtitle" | "export"
    selectedSegmentId: null,
    selectedSpeakerId: null,
    checkedSegIds: new Set(),
    undoStack: [],
    redoStack: [],
    searchQuery: "",
    replaceQuery: "",
    translationMode: "side",
    segDisplayLimit: 150,
    timelineZoom: 1,
    timelineExpanded: false,
    previewQuality: "auto",
    origColPct: 48,
    speakerFilter: "all", // all | female | male | uncertain | unassigned | needs_review
    expandedSpeakerIds: new Set(),
    overriddenCompatSpeakers: new Set(),
    lastMixStats: null,
    lastStemsInfo: null,
    settingsTab: "ai",
    sysPopoverOpen: false,
    _autosaveTimer: null,
  };

  async function api(path, options = {}) {
    const opts = { ...options };
    if (opts.body && !(opts.body instanceof FormData) && typeof opts.body === "object") {
      opts.headers = { "Content-Type": "application/json", ...(opts.headers || {}) };
      opts.body = JSON.stringify(opts.body);
    }
    const resp = await fetch(path, opts);
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try { const j = await resp.json(); detail = j.detail || j.message || detail; } catch (_) {}
      throw new Error(detail);
    }
    const ct = resp.headers.get("content-type") || "";
    return ct.includes("application/json") ? resp.json() : resp.text();
  }

  function esc(v) {
    return String(v ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function formatDuration(sec, withTenths = false) {
    const s = Math.max(0, Number(sec || 0));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const r = Math.floor(s % 60);
    const tenths = Math.floor((s - Math.floor(s)) * 10);
    const base = h > 0
      ? `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`
      : `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
    return withTenths ? `${base}.${tenths}` : base;
  }

  function formatBytes(b) {
    if (!b) return "0 B";
    const u = ["B", "KB", "MB", "GB"];
    let val = b, i = 0;
    while (val >= 1024 && i < u.length - 1) { val /= 1024; i++; }
    return `${val.toFixed(i >= 2 ? 1 : 0)} ${u[i]}`;
  }

  function toast(msg, type = "info") {
    const stack = document.getElementById("toast-stack");
    if (!stack) return;
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = msg;
    stack.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 0.22s ease";
      setTimeout(() => el.remove(), 240);
    }, 3600);
  }

  function stopAllAudioPlayers(exceptEl = null) {
    // Prevent double-voice playback: never play two preview/video audio streams at once!
    const vid = document.getElementById("studio-video");
    if (vid && vid !== exceptEl && !vid.paused) {
      try { vid.pause(); } catch (_) {}
    }
    document.querySelectorAll("audio").forEach((aud) => {
      if (aud !== exceptEl && !aud.paused) {
        try { aud.pause(); } catch (_) {}
      }
    });
  }

  function playAudioUrl(url, label = "Voice Preview") {
    const dock = document.getElementById("audio-dock");
    const player = document.getElementById("global-audio-player");
    const lbl = document.getElementById("audio-dock-label");
    if (!player) return;
    stopAllAudioPlayers(player);
    if (dock) dock.classList.remove("hidden");
    if (lbl) lbl.textContent = label;
    const sep = url.includes("?") ? "&" : "?";
    player.src = `${url}${sep}_t=${Date.now()}`;
    player.play().catch(() => {});
  }

  function applyTheme(theme) {
    const t = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", t);
    const btn = document.getElementById("hdr-theme");
    if (btn) btn.textContent = t === "dark" ? "☀️" : "🌙";
  }

  function setSaveStatus(text) {
    const el = document.getElementById("hdr-save-status");
    if (el) el.textContent = text;
  }

  // ------------------------------------------------------------------------
  // Smart Contextual Selection Controller
  // ------------------------------------------------------------------------
  function setSelectionContext(ctx, id = null, focusInspector = false) {
    state.selectionContext = ctx;
    if (ctx === "segment" && id != null) state.selectedSegmentId = id;
    if (ctx === "speaker" && id != null) state.selectedSpeakerId = id;
    if (focusInspector) {
      window.StudioWorkspace.showPanel("smart_inspector", "right");
    } else {
      window.StudioWorkspace.refreshVisiblePanels(["smart_inspector"]);
    }
  }

  // ------------------------------------------------------------------------
  // 6-Step Horizontal Workflow Stepper
  // ------------------------------------------------------------------------
  function computeWorkflowStatuses() {
    const p = state.project;
    const job = state.activeJob && ["queued", "running"].includes(state.activeJob.status) ? state.activeJob : null;
    const failedJob = state.activeJob && state.activeJob.status === "failed" ? state.activeJob : null;

    const hasVideo = Boolean(p?.video?.source_path);
    const segs = p?.segments || [];
    const hasSegs = segs.length > 0;
    const translatedCount = segs.filter((s) => (s.translated_text || "").trim().length > 0).length;
    const voicedCount = segs.filter((s) => s.voice_audio_path && s.status === "voiced").length;
    const errVoiced = segs.filter((s) => s.status === "error").length;
    const hasExports = (p?.exports || []).length > 0;

    function statusFor(stepKey) {
      if (job) {
        if (stepKey === "transcribe" && job.task_type === "transcribe") return "processing";
        if (stepKey === "translate" && job.task_type === "translate") return "processing";
        if (stepKey === "voice" && job.task_type === "generate_voices") return "processing";
        if (stepKey === "export" && job.task_type === "render") return "processing";
      }
      if (failedJob) {
        if (stepKey === "transcribe" && failedJob.task_type === "transcribe") return "failed";
        if (stepKey === "translate" && failedJob.task_type === "translate") return "failed";
        if (stepKey === "voice" && failedJob.task_type === "generate_voices") return "failed";
        if (stepKey === "export" && failedJob.task_type === "render") return "failed";
      }
      if (stepKey === "import") return hasVideo ? "completed" : "waiting";
      if (stepKey === "transcribe") return hasSegs ? "completed" : "waiting";
      if (stepKey === "translate") {
        if (!hasSegs) return "waiting";
        return translatedCount === segs.length ? "completed" : translatedCount > 0 ? "warning" : "waiting";
      }
      if (stepKey === "voice") {
        if (!hasSegs) return "waiting";
        if (errVoiced > 0) return "warning";
        return voicedCount === segs.length ? "completed" : voicedCount > 0 ? "warning" : "waiting";
      }
      if (stepKey === "subtitles") return hasSegs && translatedCount > 0 ? "completed" : "waiting";
      if (stepKey === "export") return hasExports ? "completed" : "waiting";
      return "waiting";
    }
    return Object.fromEntries(STEPS.map((st) => [st.key, statusFor(st.key)]));
  }

  function renderWorkflowRibbon() {
    const stepsEl = document.getElementById("workflow-steps");
    if (!stepsEl) return;
    const statuses = computeWorkflowStatuses();
    const icons = { completed: "✓", processing: "⟳", warning: "!", failed: "✕", waiting: "" };

    stepsEl.innerHTML = STEPS.map((st, idx) => {
      const s = statuses[st.key];
      const numContent = s === "completed" ? "✓" : s === "processing" ? "⟳" : s === "failed" ? "✕" : st.num;
      const connector = idx < STEPS.length - 1 ? `<span class="wf-connector ${s === "completed" ? "done" : ""}"></span>` : "";
      return `
        <button class="wf-step state-${s} ${state.activeStep === st.key ? "active" : ""}" data-step="${st.key}" data-panel="${st.panel}" data-ctx="${st.ctx}">
          <span class="wf-num">${numContent}</span>
          <span>${st.label}</span>
          <span class="wf-badge ${s}">${icons[s] ? `${icons[s]} ` : ""}${s}</span>
        </button>${connector}`;
    }).join("");

    stepsEl.querySelectorAll(".wf-step").forEach((b) => {
      b.onclick = () => activateStep(b.dataset.step);
    });
  }

  function activateStep(stepKey) {
    const st = STEPS.find((x) => x.key === stepKey);
    if (!st) return;
    state.activeStep = st.key;
    state.selectionContext = st.ctx;

    if (st.key === "import") {
      window.StudioWorkspace.showPanel("project_browser", "left");
      window.StudioWorkspace.showPanel("smart_inspector", "right");
    } else if (st.key === "voice") {
      window.StudioWorkspace.showPanel("speaker_manager", "right");
      window.StudioWorkspace.showPanel("voice_library", "bottom");
    } else if (st.key === "subtitles") {
      window.StudioWorkspace.showPanel("subtitle_editor", "bottom");
      window.StudioWorkspace.showPanel("smart_inspector", "right");
    } else if (st.key === "export") {
      window.StudioWorkspace.showPanel("export_settings", "bottom");
      window.StudioWorkspace.showPanel("smart_inspector", "right");
    } else {
      window.StudioWorkspace.showPanel(st.panel, "bottom");
    }
    renderWorkflowRibbon();
    window.StudioWorkspace.refreshVisiblePanels(["smart_inspector"]);
  }

  // ------------------------------------------------------------------------
  // Project & Data Management
  // ------------------------------------------------------------------------
  async function refreshLists() {
    const [pr, tr, jr] = await Promise.all([
      api("/api/projects"),
      api("/api/voice-templates"),
      api("/api/jobs"),
    ]);
    state.projectsList = pr.projects || [];
    state.templates = tr.templates || [];
    state.jobs = jr.jobs || [];
  }

  async function loadProject(projectId) {
    try {
      // STRICT SESSION ISOLATION: stop all audio/video playback & wipe every per-project UI cache before loading!
      stopAllAudioPlayers();
      const dockPl = document.getElementById("global-audio-player");
      if (dockPl) { dockPl.pause(); dockPl.removeAttribute("src"); }
      const mainVid = document.getElementById("studio-video");
      if (mainVid) { mainVid.pause(); mainVid.removeAttribute("src"); mainVid.load(); }

      state.project = await api(`/api/projects/${projectId}`);
      state.undoStack = [];
      state.redoStack = [];
      state.checkedSegIds = new Set();
      state.overriddenCompatSpeakers = new Set();
      state.expandedSpeakerIds = new Set();
      state.lastMixStats = null;
      state.searchQuery = "";
      state.replaceQuery = "";
      state.selectedSegmentId = state.project.segments?.[0]?.id || null;
      state.selectedSpeakerId = state.project.speakers?.[0]?.speaker_id || null;
      state.waveform = null;
      state.translatedWaveform = null;

      // Auto-select the next logical workflow step for immediate clarity!
      const p = state.project;
      if (!p.video?.source_path) { state.activeStep = "import"; state.selectionContext = "video"; }
      else if (!p.segments?.length) { state.activeStep = "transcribe"; state.selectionContext = "video"; }
      else if (!p.segments.some((s) => (s.translated_text || "").trim())) { state.activeStep = "translate"; state.selectionContext = "segment"; }
      else { state.activeStep = "voice"; state.selectionContext = "speaker"; }

      if (p.video?.source_path) {
        api(`/api/projects/${projectId}/waveform`)
          .then((wf) => { if (state.project?.id === projectId) { state.waveform = wf; drawStudioWaveform(); } })
          .catch(() => {});
        api(`/api/projects/${projectId}/waveform/translated`)
          .then((twf) => { if (state.project?.id === projectId) { state.translatedWaveform = twf; drawStudioWaveform(); } })
          .catch(() => {});
      }

      await refreshLists();
      renderAll();
    } catch (err) {
      toast(`Failed to open project: ${err.message}`, "err");
    }
  }

  async function refreshAndRevalidateProject() {
    if (!state.project) { toast("No active project to refresh.", "warn"); return; }
    try {
      const res = await api(`/api/projects/${state.project.id}/refresh`, { method: "POST" });
      state.project = res.project;
      state.lastMixStats = null;
      await refreshLists();
      renderAll();
      const v = res.validation || {};
      if (v.warnings?.length) {
        toast(`Refreshed with warnings: ${v.warnings[0]}`, "warn");
      } else {
        toast(`Refreshed "${state.project.name}" — source fingerprint & all references valid!`, "ok");
      }
    } catch (err) {
      toast(`Refresh failed: ${err.message}`, "err");
    }
  }

  async function refreshTranslatedWaveform() {
    if (!state.project) return;
    const pid = state.project.id;
    try {
      const twf = await api(`/api/projects/${pid}/waveform/translated`);
      if (state.project?.id === pid) {
        state.translatedWaveform = twf;
        drawStudioWaveform();
      }
    } catch (_) {}
  }

  async function refreshCurrentProject() {
    if (!state.project) return;
    state.project = await api(`/api/projects/${state.project.id}`);
    await refreshLists();
    renderHeader();
    renderWorkflowRibbon();
    window.StudioWorkspace.refreshVisiblePanels([
      "video_preview", "project_browser", "smart_inspector", "transcription", "translation", "voice_library",
      "speaker_manager", "audio_editor", "subtitle_editor", "export_settings", "processing_monitor",
    ]);
    updateLiveSubtitleOverlay();
    refreshTranslatedWaveform();
  }

  async function quickImportVideoPath(videoPath) {
    if (!videoPath) return;
    try {
      toast("Importing video & extracting waveform...", "info");
      if (!state.project) {
        const fname = videoPath.split(/[\\/]/).pop().replace(/\.[^.]+$/, "") || "Video Project";
        const created = await api("/api/projects", {
          method: "POST",
          body: {
            name: fname,
            source_language: "auto",
            target_language: "km",
            whisper_model: state.settings?.whisper_model || "large-v3-turbo",
            translation_style: "movie_dubbing",
            video_path: videoPath,
          },
        });
        toast(`Imported "${created.video.filename}"!`, "ok");
        await loadProject(created.id);
        return;
      }
      state.project = await api(`/api/projects/${state.project.id}/import`, { method: "POST", body: { video_path: videoPath } });
      toast(`Loaded "${state.project.video.filename}"!`, "ok");
      await loadProject(state.project.id);
    } catch (err) { toast(`Import failed: ${err.message}`, "err"); }
  }

  async function quickUploadVideoFile(file) {
    if (!file) return;
    try {
      toast(`Uploading "${file.name}"...`, "info");
      if (!state.project) {
        const fname = file.name.replace(/\.[^.]+$/, "") || "Uploaded Project";
        state.project = await api("/api/projects", { method: "POST", body: { name: fname, source_language: "auto", target_language: "km" } });
      }
      const fd = new FormData();
      fd.append("file", file);
      state.project = await api(`/api/projects/${state.project.id}/upload`, { method: "POST", body: fd });
      toast(`Uploaded "${file.name}"!`, "ok");
      await loadProject(state.project.id);
    } catch (err) { toast(`Upload failed: ${err.message}`, "err"); }
  }

  function pushUndo() {
    if (!state.project) return;
    state.undoStack.push(JSON.stringify(state.project.segments));
    if (state.undoStack.length > 50) state.undoStack.shift();
    state.redoStack = [];
    updateUndoRedoButtons();
  }

  function updateUndoRedoButtons() {
    const u = document.getElementById("hdr-undo");
    const r = document.getElementById("hdr-redo");
    if (u) u.disabled = state.undoStack.length === 0;
    if (r) r.disabled = state.redoStack.length === 0;
  }

  async function undo() {
    if (!state.project || !state.undoStack.length) return;
    state.redoStack.push(JSON.stringify(state.project.segments));
    state.project.segments = JSON.parse(state.undoStack.pop());
    updateUndoRedoButtons();
    await saveSegmentsImmediate();
    window.StudioWorkspace.refreshVisiblePanels(["transcription", "translation", "subtitle_editor", "smart_inspector"]);
    drawStudioWaveform();
    toast("Undo applied", "info");
  }

  async function redo() {
    if (!state.project || !state.redoStack.length) return;
    state.undoStack.push(JSON.stringify(state.project.segments));
    state.project.segments = JSON.parse(state.redoStack.pop());
    updateUndoRedoButtons();
    await saveSegmentsImmediate();
    window.StudioWorkspace.refreshVisiblePanels(["transcription", "translation", "subtitle_editor", "smart_inspector"]);
    drawStudioWaveform();
    toast("Redo applied", "info");
  }

  function scheduleAutosave() {
    setSaveStatus("Saving...");
    clearTimeout(state._autosaveTimer);
    state._autosaveTimer = setTimeout(saveSegmentsImmediate, 750);
  }

  async function saveSegmentsImmediate() {
    if (!state.project) return;
    try {
      state.project = await api(`/api/projects/${state.project.id}/segments`, {
        method: "PUT",
        body: { segments: state.project.segments },
      });
      setSaveStatus("✓ Saved");
      renderWorkflowRibbon();
      updateLiveSubtitleOverlay();
    } catch (err) {
      setSaveStatus("Save error");
      toast(`Save failed: ${err.message}`, "err");
    }
  }

  async function saveProjectConfig(partial) {
    if (!state.project) return;
    setSaveStatus("Saving...");
    state.project = await api(`/api/projects/${state.project.id}`, { method: "PUT", body: partial });
    setSaveStatus("✓ Saved");
    renderHeader();
    renderWorkflowRibbon();
    updateLiveSubtitleOverlay();
    drawStudioWaveform();
  }

  // ------------------------------------------------------------------------
  // Background Job Tracker
  // ------------------------------------------------------------------------
  function trackJob(jobObj, onDone) {
    state.activeJob = jobObj;
    updateJobStrip(jobObj);
    renderWorkflowRibbon();

    const timer = setInterval(async () => {
      try {
        const j = await api(`/api/jobs/${jobObj.job_id}`);
        state.activeJob = j;
        updateJobStrip(j);
        window.StudioWorkspace.refreshVisiblePanels(["processing_monitor", "export_settings"]);

        if (["completed", "failed", "cancelled"].includes(j.status)) {
          clearInterval(timer);
          if (j.status === "completed") {
            toast(j.message || `${j.task_type} completed!`, "ok");
            if (state.project && j.project_id === state.project.id) await refreshCurrentProject();
            if (onDone) onDone(j);
          } else if (j.status === "failed") {
            toast(`Error: ${j.error || j.message}`, "err");
            renderWorkflowRibbon();
          } else {
            toast("Processing cancelled.", "warn");
            renderWorkflowRibbon();
          }
          setTimeout(() => {
            if (state.activeJob && state.activeJob.job_id === j.job_id) {
              document.getElementById("job-strip")?.classList.add("hidden");
            }
          }, 3400);
        }
      } catch (_) { clearInterval(timer); }
    }, 650);
  }

  function updateJobStrip(j) {
    const strip = document.getElementById("job-strip");
    if (!strip || !j) return;
    strip.classList.remove("hidden");
    document.getElementById("job-title").textContent = j.task_type.replace(/_/g, " ").toUpperCase();
    document.getElementById("job-msg").textContent = j.message || j.stage || "";
    document.getElementById("job-pct").textContent = `${Math.round(j.progress || 0)}%`;
    document.getElementById("job-bar").style.width = `${Math.min(100, Math.max(0, j.progress || 0))}%`;
    const spd = document.getElementById("job-speed");
    spd.textContent = j.speed || "";
    spd.style.display = j.speed ? "inline-flex" : "none";
    document.getElementById("job-eta").textContent = j.eta_seconds > 0 ? `ETA ~${Math.ceil(j.eta_seconds)}s` : "";
  }

  // ------------------------------------------------------------------------
  // Video, Subtitle Overlay & Multi-Track Waveform Sync
  // ------------------------------------------------------------------------
  function seekVideo(sec) {
    const vid = document.getElementById("studio-video");
    if (!vid) return;
    vid.currentTime = Math.max(0, Number(sec || 0));
    updateLiveSubtitleOverlay();
    drawStudioWaveform();
  }

  function updateLiveSubtitleOverlay() {
    const p = state.project;
    const overlay = document.getElementById("live-sub-overlay");
    const pill = document.getElementById("live-sub-text");
    const vid = document.getElementById("studio-video");
    if (!p || !overlay || !pill) return;

    const cfg = p.subtitles;
    if (!cfg?.enabled) { overlay.style.display = "none"; return; }
    overlay.style.display = "block";
    overlay.className = `live-subtitle-overlay pos-${cfg.position || "bottom"}`;

    const t = (vid ? vid.currentTime : 0) - (cfg.timing_offset_ms || 0) / 1000.0;
    const active = (p.segments || []).find((x) => t >= x.start && t <= x.end);
    if (!active) { pill.style.display = "none"; return; }
    pill.style.display = "inline-block";
    if (cfg.track_mode === "original") pill.textContent = active.original_text;
    else if (cfg.track_mode === "bilingual") pill.innerHTML = `<div>${esc(active.translated_text || active.original_text)}</div><div style="font-size:0.8em;color:${esc(cfg.secondary_color || "#FFD54F")}">${esc(active.original_text)}</div>`;
    else pill.textContent = active.translated_text || active.original_text;

    pill.style.fontFamily = `"${cfg.font_name || "Noto Sans Khmer"}", sans-serif`;
    pill.style.fontSize = `${Math.max(13, Math.round((cfg.font_size || 24) * 0.72))}px`;
    pill.style.color = cfg.primary_color || "#FFFFFF";
    pill.style.textShadow = `0 0 ${(cfg.outline_width || 2) * 2}px ${cfg.outline_color || "#000000"}`;
    if (cfg.background_enabled) {
      const h = (cfg.background_color || "#000000").replace("#", "");
      pill.style.backgroundColor = `rgba(${parseInt(h.slice(0,2),16)||0},${parseInt(h.slice(2,4),16)||0},${parseInt(h.slice(4,6),16)||0},${cfg.background_opacity ?? 0.55})`;
    } else pill.style.backgroundColor = "transparent";
  }

  function drawStudioWaveform() {
    const canvas = document.getElementById("studio-waveform");
    const vid = document.getElementById("studio-video");
    const p = state.project;
    if (!canvas || !p) return;

    const opts = {
      peaks: state.waveform?.peaks || [],
      translatedPeaks: state.translatedWaveform?.peaks || [],
      duration: p.video?.duration || 0,
      segments: p.segments || [],
      speakers: p.speakers || [],
      audioMix: p.audio_mix || null,
      subtitlesEnabled: Boolean(p.subtitles?.enabled),
      currentTime: vid?.currentTime || 0,
      selectedSegmentId: state.selectedSegmentId,
      zoom: state.timelineZoom,
      expanded: state.timelineExpanded,
    };
    window.StudioWaveform.draw(canvas, opts);
    window.StudioWaveform.bindInteraction(
      canvas,
      opts,
      (t, seg, clicked) => {
        seekVideo(t);
        if (clicked && seg) {
          state.selectedSegmentId = seg.id;
          setSelectionContext("segment", seg.id, false);
          window.StudioWorkspace.refreshVisiblePanels(["transcription", "translation"]);
          window.StudioViews?.updateTimelineClipBar?.();
        }
      },
      async (segId, newStart) => {
        try {
          const res = await api(`/api/projects/${p.id}/segments/${segId}/move-clip`, {
            method: "POST",
            body: { new_start: newStart },
          });
          state.project = res.project;
          toast(`Moved clip #${segId} to ${res.segment.start.toFixed(2)}s`, "ok");
          refreshTranslatedWaveform();
          window.StudioWorkspace.refreshVisiblePanels(["transcription", "translation", "audio_editor"]);
          window.StudioViews?.updateTimelineClipBar?.();
        } catch (err) {
          toast(err.message, "err");
          drawStudioWaveform();
        }
      }
    );
  }

  function renderHeader() {
    const lbl = document.getElementById("hdr-project-label");
    if (lbl) lbl.textContent = state.project ? state.project.name : "No Project";
    const wfSel = document.getElementById("wf-mode-select");
    if (wfSel && state.project?.workflow_mode) wfSel.value = state.project.workflow_mode;
    updateUndoRedoButtons();
  }

  async function clearWorkspaceSession(saveFirst = false) {
    const pid = state.project?.id || null;
    if (saveFirst && pid) {
      await saveSegmentsImmediate();
    }
    // Pause & detach any playing video or preview audio cleanly first
    const vid = document.getElementById("studio-video");
    if (vid) { try { vid.pause(); vid.removeAttribute("src"); vid.load(); } catch (_) {} }
    const pl = document.getElementById("global-audio-player");
    if (pl) { try { pl.pause(); pl.src = ""; } catch (_) {} }
    document.getElementById("audio-dock")?.classList.add("hidden");
    document.getElementById("job-strip")?.classList.add("hidden");

    const res = await api("/api/workspace/clear", {
      method: "POST",
      body: { project_id: pid, save_before_clear: Boolean(saveFirst) },
    });

    if (!res?.cleared) {
      throw new Error("Workspace clear did not complete.");
    }

    // Reset all active session editing state (NEVER touches saved projects or Voice Library!)
    state.project = null;
    state.waveform = null;
    state.activeJob = null;
    state.selectedSegmentId = null;
    state.selectedSpeakerId = null;
    state.checkedSegIds = new Set();
    state.undoStack = [];
    state.redoStack = [];
    state.searchQuery = "";
    state.replaceQuery = "";
    state.lastMixStats = null;
    state.lastStemsInfo = null;
    state.activeStep = "import";
    state.selectionContext = "video";
    setSaveStatus("");

    await refreshLists();
    renderAll();
    return res;
  }
  function renderAll() {
    renderHeader();
    renderWorkflowRibbon();
    window.StudioWorkspace.renderLayout();
  }

  // ------------------------------------------------------------------------
  // Modals, Context Menu, Telemetry & Shortcuts
  // ------------------------------------------------------------------------
  function openModal(title, renderFn) {
    document.getElementById("modal-title").textContent = title;
    const body = document.getElementById("modal-body");
    body.innerHTML = "";
    document.getElementById("modal-backdrop").classList.remove("hidden");
    renderFn(body);
  }

  function closeModal() {
    document.getElementById("modal-backdrop")?.classList.add("hidden");
  }

  function showSegmentContextMenu(x, y, segId) {
    const menu = document.getElementById("context-menu");
    const p = state.project;
    if (!menu || !p) return;
    const idx = p.segments.findIndex((s) => s.id === segId);
    const nextSeg = idx >= 0 ? p.segments[idx + 1] : null;
    const seg = p.segments[idx];

    menu.innerHTML = `
      <button class="context-item" data-act="orig">▶ Play Original Audio</button>
      <button class="context-item" data-act="dub" ${seg?.voice_audio_path ? "" : "disabled"}>🔊 Play Translated Dub</button>
      <button class="context-item" data-act="regen">✨ Regenerate Segment Voice</button>
      <button class="context-item" data-act="inspect">🎛 Open Segment Inspector</button>
      <div style="height:1px;background:var(--border);margin:4px 0;"></div>
      <button class="context-item" data-act="split">✂ Split Segment</button>
      ${nextSeg ? `<button class="context-item" data-act="merge">🔗 Merge with #${nextSeg.id}</button>` : ""}
      <button class="context-item" data-act="add">＋ Insert Segment After</button>
      <div style="height:1px;background:var(--border);margin:4px 0;"></div>
      <button class="context-item danger" data-act="delete">🗑 Delete Segment</button>
    `;
    menu.style.left = `${Math.min(x, window.innerWidth - 210)}px`;
    menu.style.top = `${Math.min(y, window.innerHeight - 250)}px`;
    menu.classList.remove("hidden");

    menu.querySelectorAll(".context-item").forEach((b) => {
      b.onclick = async () => {
        menu.classList.add("hidden");
        const act = b.dataset.act;
        if (act === "orig") playAudioUrl(`/api/projects/${p.id}/segments/${segId}/orig-audio`, `Original #${segId}`);
        else if (act === "dub") playAudioUrl(`/api/projects/${p.id}/segments/${segId}/voice-audio`, `Dub #${segId}`);
        else if (act === "regen") window.StudioViews?.regenerateSingleSegment(segId);
        else if (act === "inspect") setSelectionContext("segment", segId, true);
        else if (act === "split") window.StudioViews?.splitSegment(segId);
        else if (act === "merge" && nextSeg) window.StudioViews?.mergeSegments(segId, nextSeg.id);
        else if (act === "add") window.StudioViews?.addSegmentAfter(segId);
        else if (act === "delete") window.StudioViews?.deleteSegment(segId);
      };
    });
  }

  async function pollSystemMetrics() {
    try {
      const m = await api("/api/system/metrics");
      state.metrics = m;
      const dot = document.getElementById("sys-dot");
      if (dot) dot.className = `status-dot ${m.queue_count > 0 ? "busy" : "ok"}`;
      const gpuTxt = m.gpu?.available ? `GPU ${Math.round(m.gpu.vram_used_mb)}M` : "CPU";
      const txt = document.getElementById("sys-pill-text");
      if (txt) txt.textContent = `CPU ${Math.round(m.cpu_percent)}% · ${gpuTxt}`;
      if (state.sysPopoverOpen) renderSysPopover();
      window.StudioWorkspace.refreshVisiblePanels(["system_performance"]);
    } catch (_) {}
  }

  function renderSysPopover() {
    const pop = document.getElementById("sys-popover");
    const m = state.metrics;
    if (!pop || !m) return;
    const gpuName = m.gpu?.available ? m.gpu.name : "CPU Mode";
    const vramTxt = m.gpu?.available ? `${Math.round(m.gpu.vram_used_mb)} / ${Math.round(m.gpu.vram_total_mb)} MB` : "N/A";
    pop.innerHTML = `
      <div class="section-heading"><span>System Monitor</span><button class="btn btn-xs" id="pop-free-vram">Free VRAM</button></div>
      <div class="meta-kv"><span>CPU</span><strong>${m.cpu_percent}% (${m.cpu_cores} threads)</strong></div>
      <div class="meta-kv"><span>RAM</span><strong>${m.ram_used_gb} / ${m.ram_total_gb} GB</strong></div>
      <div class="meta-kv"><span>GPU</span><strong>${esc(gpuName.slice(0, 28))}</strong></div>
      <div class="meta-kv"><span>VRAM</span><strong>${vramTxt}</strong></div>
      <div class="meta-kv"><span>Disk Free</span><strong>${m.disk.free_gb} GB</strong></div>
    `;
    document.getElementById("pop-free-vram").onclick = async () => {
      await api("/api/system/models/unload", { method: "POST" });
      toast("Unloaded AI models from VRAM.", "ok");
      pollSystemMetrics();
    };
  }

  function setupKeyboardShortcuts() {
    document.addEventListener("keydown", (e) => {
      const tag = (e.target?.tagName || "").toLowerCase();
      const typing = tag === "input" || tag === "textarea" || tag === "select" || e.target?.isContentEditable;
      if (e.key === "Escape") {
        closeModal();
        window.StudioWorkspace.closeVoiceLibraryDrawer();
        document.getElementById("context-menu")?.classList.add("hidden");
        state.sysPopoverOpen = false;
        document.getElementById("sys-popover")?.classList.add("hidden");
        return;
      }
      if (e.ctrlKey && e.key.toLowerCase() === "o") { e.preventDefault(); window.StudioViews?.openProjectsModal(); }
      else if (e.ctrlKey && e.key.toLowerCase() === "s") { e.preventDefault(); saveSegmentsImmediate().then(() => toast("Project saved!", "ok")); }
      else if (e.ctrlKey && e.key.toLowerCase() === "z" && !typing) { e.preventDefault(); undo(); }
      else if (e.ctrlKey && e.key.toLowerCase() === "y" && !typing) { e.preventDefault(); redo(); }
      else if (e.ctrlKey && e.key === "Enter") { e.preventDefault(); window.StudioViews?.runCurrentStepAction(); }
      else if (e.code === "Space" && !typing) {
        const vid = document.getElementById("studio-video");
        if (vid && state.project?.video?.source_path) {
          e.preventDefault();
          if (vid.paused) vid.play(); else vid.pause();
        }
      }
    });
  }

  async function init() {
    try {
      const [meta, settings] = await Promise.all([api("/api/meta"), api("/api/settings")]);
      state.meta = meta;
      state.settings = settings;
      applyTheme(settings.theme || "dark");
      await Promise.all([refreshLists(), window.StudioVoiceLibrary.refresh()]);

      window.StudioViews.registerAllPanels();

      const recentVid = state.projectsList.find((p) => p.video_filename);
      if (recentVid) {
        state.project = await api(`/api/projects/${recentVid.id}`);
        state.selectedSegmentId = state.project.segments?.[0]?.id || null;
        state.selectedSpeakerId = state.project.speakers?.[0]?.speaker_id || null;
        state.activeStep = state.project.segments?.length ? "transcribe" : "import";
        api(`/api/projects/${recentVid.id}/waveform`).then((wf) => { state.waveform = wf; drawStudioWaveform(); }).catch(() => {});
      }

      await window.StudioWorkspace.init();
      renderHeader();
      renderWorkflowRibbon();
      window.StudioCompositing?.applyUiLanguage(localStorage.getItem("zack_ui_lang") || "en");
    } catch (err) {
      toast(`Startup error: ${err.message}`, "err");
    }

    document.getElementById("hdr-project-name").onclick = () => window.StudioViews.openProjectsModal();
    document.getElementById("hdr-undo").onclick = undo;
    document.getElementById("hdr-redo").onclick = redo;
    document.getElementById("hdr-clear-ws").onclick = () => window.StudioViews.openClearWorkspaceDialog();
    document.getElementById("hdr-settings").onclick = () => window.StudioViews.openSettingsModal();
    document.getElementById("hdr-lang")?.addEventListener("click", () => window.StudioCompositing?.toggleUiLanguage());
    document.getElementById("hdr-perf")?.addEventListener("click", () => window.StudioViews.openPerformanceDashboardModal());
    document.getElementById("hdr-refresh")?.addEventListener("click", () => refreshAndRevalidateProject());
    document.getElementById("hdr-cache")?.addEventListener("click", () => window.StudioViews.openCacheManagerModal());
    document.getElementById("hdr-theme").onclick = async () => {
      if (!state.settings) return;
      state.settings.theme = state.settings.theme === "dark" ? "light" : "dark";
      applyTheme(state.settings.theme);
      await api("/api/settings", { method: "PUT", body: state.settings }).catch(() => {});
      drawStudioWaveform();
    };
    document.getElementById("btn-sys-status").onclick = (e) => {
      e.stopPropagation();
      state.sysPopoverOpen = !state.sysPopoverOpen;
      document.getElementById("sys-popover").classList.toggle("hidden", !state.sysPopoverOpen);
      if (state.sysPopoverOpen) renderSysPopover();
    };
    document.getElementById("wf-mode-select").onchange = async (e) => {
      const m = e.target.value;
      if (state.project) await saveProjectConfig({ workflow_mode: m });
      toast(
        m === "auto"
          ? "Full Auto Mode: detects speakers, translates, matches voices & generates audio automatically."
          : m === "auto_review"
          ? "Auto + Review Mode (Recommended): detects & matches voices, then pauses for your review."
          : "Manual Mode: full manual control over speakers, voice templates & segments.",
        "info"
      );
    };
    document.getElementById("btn-run-auto").onclick = async () => {
      if (!state.project || !state.project.video?.source_path) {
        toast("Import a video first!", "warn");
        return;
      }
      const mode = document.getElementById("wf-mode-select").value;
      if (mode === "manual") {
        activateStep("voice");
        toast("Manual Mode active — use Speaker Manager to add, edit, merge, or split speakers.", "info");
        return;
      }
      try {
        const job = await api(`/api/projects/${state.project.id}/auto-pipeline`, {
          method: "POST",
          body: { mode, resume: true, force_rediarize: false },
        });
        trackJob(job, () => {
          window.StudioViews?.openReviewSummaryModal();
        });
      } catch (err) {
        toast(`Auto pipeline failed: ${err.message}`, "err");
      }
    };
    document.getElementById("btn-open-review").onclick = () => window.StudioViews?.openReviewSummaryModal();
    document.getElementById("btn-next-step").onclick = () => {
      const idx = STEPS.findIndex((s) => s.key === state.activeStep);
      const next = STEPS[(idx + 1) % STEPS.length];
      activateStep(next.key);
    };
    document.getElementById("btn-cancel-job").onclick = async () => {
      if (state.activeJob) await api(`/api/jobs/${state.activeJob.job_id}/cancel`, { method: "POST" });
    };
    document.getElementById("btn-close-audio-dock").onclick = () => {
      const pl = document.getElementById("global-audio-player");
      if (pl) { pl.pause(); pl.src = ""; }
      document.getElementById("audio-dock").classList.add("hidden");
    };
    document.getElementById("modal-close").onclick = closeModal;
    document.getElementById("modal-backdrop").onclick = (e) => { if (e.target.id === "modal-backdrop") closeModal(); };
    document.addEventListener("click", (e) => {
      document.getElementById("context-menu")?.classList.add("hidden");
      if (state.sysPopoverOpen && !e.target.closest("#sys-popover") && !e.target.closest("#btn-sys-status")) {
        state.sysPopoverOpen = false;
        document.getElementById("sys-popover")?.classList.add("hidden");
      }
    });

    // Global single-source playback mutex: never play video + preview audio or two previews at once!
    document.addEventListener("play", (e) => {
      const target = e.target;
      if (target && (target.tagName === "AUDIO" || target.tagName === "VIDEO")) {
        stopAllAudioPlayers(target);
      }
    }, true);

    setupKeyboardShortcuts();
    pollSystemMetrics();
    setInterval(pollSystemMetrics, 3000);
  }

  document.addEventListener("DOMContentLoaded", init);

  return {
    STEPS,
    state,
    api,
    esc,
    toast,
    formatDuration,
    formatBytes,
    stopAllAudioPlayers,
    playAudioUrl,
    applyTheme,
    setSelectionContext,
    activateStep,
    computeWorkflowStatuses,
    renderWorkflowRibbon,
    refreshLists,
    loadProject,
    refreshCurrentProject,
    refreshAndRevalidateProject,
    quickImportVideoPath,
    quickUploadVideoFile,
    pushUndo,
    undo,
    redo,
    scheduleAutosave,
    saveSegmentsImmediate,
    saveProjectConfig,
    trackJob,
    seekVideo,
    updateLiveSubtitleOverlay,
    drawStudioWaveform,
    refreshTranslatedWaveform,
    renderAll,
    clearWorkspaceSession,
    openModal,
    closeModal,
    showSegmentContextMenu,
  };
})();
