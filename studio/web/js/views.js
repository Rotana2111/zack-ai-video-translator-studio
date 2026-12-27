/* ==========================================================================
   Zack AI Video Translator Studio v2.0 — Complete Redesigned Studio Panels
   12 Modular Panels:
     1. video_preview       (Centered video stage + Expandable 5-Track Timeline)
     2. project_browser     (Project actions, Drag-drop Import, Media Info, Recent)
     3. smart_inspector     (Contextual Right Inspector: Video/Segment/Speaker/Sub/Export)
     4. speaker_manager     (Spacious Speaker Cards + Gender Compatibility Checker)
     5. transcription       (Comfortable Script & Timing Editor + Resizable Columns)
     6. translation         (Side-by-Side Resizable Translation + Bulk Script Editor)
     7. voice_library       (Dedicated Voice Character Library via StudioVoiceLibrary)
     8. audio_editor        (5-Track Audio Mixer + Sync & Fade Controls)
     9. subtitle_editor     (Live Styled Subtitle Appearance + SRT/ASS/VTT Export)
    10. export_settings     (Structured 2x2 Export Grid + Live Render Status)
    11. processing_monitor  (Active Job Queue & History)
    12. system_performance  (Live CPU / RAM / GPU / VRAM & Loaded AI Models)
   ========================================================================== */

window.StudioViews = (function () {
  const A = () => window.StudioApp;
  const W = () => window.StudioWorkspace;
  const esc = (v) => A().esc(v);

  function langOptions(selected, includeAuto = false) {
    return Object.entries(A().state.meta?.languages || {})
      .filter(([code]) => includeAuto || code !== "auto")
      .map(([code, info]) => `<option value="${esc(code)}" ${code === selected ? "selected" : ""}>${esc(info.label)}</option>`)
      .join("");
  }

  function whisperOptions(selected) {
    return (A().state.meta?.whisper_models || [])
      .map((m) => `<option value="${esc(m.id)}" ${m.id === selected ? "selected" : ""}>${esc(m.label)}</option>`)
      .join("");
  }

  function styleOptions(selected) {
    return Object.entries(A().state.meta?.translation_styles || {})
      .map(([k, v]) => `<option value="${esc(k)}" ${k === selected ? "selected" : ""}>${esc(v.label)}</option>`)
      .join("");
  }

  function round2(n) { return Math.round(Number(n || 0) * 100) / 100; }

  function allLibraryCharacters() {
    const vl = window.StudioVoiceLibrary?.vl?.characters || [];
    return vl.length ? vl : (A().state.meta?.voice_characters || []);
  }

  function pickCompatibleCharacter(gender, targetLang, excludeIds = new Set()) {
    const chars = allLibraryCharacters();
    const g = (gender || "").toLowerCase();
    if (g === "uncertain" || g === "unknown") return null;
    const lang = (targetLang || "km").toLowerCase();
    if (g === "neutral") {
      return (
        chars.find((c) => c.language === lang && !excludeIds.has(c.id)) ||
        chars.find((c) => !excludeIds.has(c.id)) ||
        chars[0]
      );
    }
    return (
      chars.find((c) => c.gender === g && c.language === lang && !excludeIds.has(c.id)) ||
      chars.find((c) => c.gender === g && !excludeIds.has(c.id)) ||
      chars.find((c) => c.gender === g) ||
      chars[0]
    );
  }

  function checkSpeakerCompat(spk, charObj) {
    if (!spk || !charObj) return { ok: true };
    const sg = (spk.gender || "").toLowerCase();
    const cg = (charObj.gender || "").toLowerCase();
    if ((sg === "female" || sg === "male") && (cg === "female" || cg === "male") && sg !== cg) {
      return {
        ok: false,
        message: `Detected ${sg === "female" ? "Female" : "Male"} speaker is assigned a ${cg === "female" ? "Female" : "Male"} character (${charObj.name}).`,
      };
    }
    return { ok: true };
  }

  function bindResizableScriptColumns(container) {
    container.querySelectorAll(".col-split-handle").forEach((handle) => {
      handle.onmousedown = (e) => {
        e.preventDefault();
        handle.classList.add("dragging");
        const rowWrap = handle.closest(".script-cols-wrap");
        const rect = rowWrap.getBoundingClientRect();
        const onMove = (mv) => {
          const pct = Math.max(25, Math.min(75, Math.round(((mv.clientX - rect.left) / rect.width) * 100)));
          A().state.origColPct = pct;
          document.documentElement.style.setProperty("--orig-col-pct", `${pct}%`);
        };
        const onUp = () => {
          handle.classList.remove("dragging");
          document.removeEventListener("mousemove", onMove);
          document.removeEventListener("mouseup", onUp);
        };
        document.addEventListener("mousemove", onMove);
        document.addEventListener("mouseup", onUp);
      };
    });
  }

  // ------------------------------------------------------------------------
  // Shared Segment Operations
  // ------------------------------------------------------------------------
  async function splitSegment(segId) {
    const p = A().state.project;
    if (!p) return;
    A().pushUndo();
    A().state.project = await A().api(`/api/projects/${p.id}/segments/${segId}/split`, { method: "POST", body: { split_ratio: 0.5 } });
    W().refreshVisiblePanels(["transcription", "translation", "subtitle_editor", "smart_inspector"]);
    A().drawStudioWaveform();
    A().toast(`Split segment #${segId}`, "ok");
  }

  async function mergeSegments(id1, id2) {
    const p = A().state.project;
    if (!p) return;
    A().pushUndo();
    A().state.project = await A().api(`/api/projects/${p.id}/segments/merge`, { method: "POST", body: { first_id: id1, second_id: id2 } });
    W().refreshVisiblePanels(["transcription", "translation", "subtitle_editor", "smart_inspector"]);
    A().drawStudioWaveform();
    A().toast(`Merged segments #${id1} & #${id2}`, "ok");
  }

  async function addSegmentAfter(afterId = null) {
    const p = A().state.project;
    if (!p) return;
    A().pushUndo();
    const segs = [...p.segments];
    let idx = segs.length;
    let startT = 0.0;
    if (afterId != null) {
      const f = segs.findIndex((s) => s.id === afterId);
      if (f >= 0) { idx = f + 1; startT = segs[f].end; }
    } else if (segs.length) startT = segs[segs.length - 1].end;

    segs.splice(idx, 0, {
      id: 0, speaker_id: p.speakers?.[0]?.speaker_id || "SPEAKER_01",
      start: round2(startT), end: round2(startT + 2.5),
      original_language: p.detected_language || "auto", original_text: "New dialogue line...",
      confidence: 1.0, translated_text: "", voice_assignment: "", status: "edited",
      user_edited_orig: true, user_edited_trans: false, incomplete_sentence: false,
      timing_offset_ms: 0, speed_override: null, voice_audio_path: null, voice_duration: null, voice_engine_used: null, error_message: null,
    });
    segs.forEach((s, i) => { s.id = i + 1; });
    p.segments = segs;
    await A().saveSegmentsImmediate();
    W().refreshVisiblePanels(["transcription", "translation", "smart_inspector"]);
    A().drawStudioWaveform();
    A().toast("Added segment.", "ok");
  }

  async function deleteSegment(segId) {
    const p = A().state.project;
    if (!p || !confirm(`Delete segment #${segId}?`)) return;
    A().pushUndo();
    p.segments = p.segments.filter((s) => s.id !== segId);
    p.segments.forEach((s, i) => { s.id = i + 1; });
    await A().saveSegmentsImmediate();
    W().refreshVisiblePanels(["transcription", "translation", "subtitle_editor", "smart_inspector"]);
    A().drawStudioWaveform();
  }

  async function regenerateSingleSegment(segId) {
    const p = A().state.project;
    if (!p) return;
    try {
      A().toast(`Regenerating voice #${segId}...`, "info");
      await A().saveSegmentsImmediate();
      const res = await A().api(`/api/projects/${p.id}/segments/${segId}/regenerate-voice`, { method: "POST" });
      await A().refreshCurrentProject();
      A().toast(`Segment #${segId} voiced via ${res.engine_used}`, "ok");
    } catch (err) { A().toast(err.message, "err"); }
  }

  // ========================================================================
  // PANEL 1: VIDEO PREVIEW + EXPANDABLE 5-TRACK TIMELINE
  // ========================================================================
  function renderVideoPreview(el, state) {
    const p = state.project;
    const hasVid = Boolean(p?.video?.source_path);
    const streamUrl = hasVid ? `/api/media/stream?path=${encodeURIComponent(p.video.playable_path || p.video.source_path)}` : "";

    if (!hasVid) {
      const recent = (state.projectsList || []).slice(0, 4);
      el.innerHTML = `
        <div class="video-panel-wrap" style="align-items:center; justify-content:center; padding:24px;" id="vp-dropzone">
          <div class="welcome-inline">
            <div class="brand-mark" style="width:52px;height:52px;font-size:26px;margin:0 auto 14px;">Z</div>
            <h2 style="margin:0 0 8px; font-size:20px;">Welcome to Zack AI Video Translator Studio</h2>
            <p class="muted" style="margin:0 0 18px; font-size:14px;">
              Import a video to start a new AI translation &amp; dubbing session, or open an existing project.
            </p>
            <div class="toolbar-group" style="justify-content:center; gap:10px; margin-bottom:14px;">
              <button class="btn btn-lg btn-primary" id="vp-welcome-import">🎬 IMPORT YOUR VIDEO</button>
              <label class="btn btn-lg" style="cursor:pointer;">⬆ Upload File<input type="file" id="vp-welcome-upload" accept="video/*,audio/*" style="display:none;" /></label>
            </div>
            <div class="toolbar-group" style="justify-content:center; gap:8px;">
              <button class="btn btn-sm" id="vp-welcome-open">📂 Open Existing Project</button>
              <button class="btn btn-sm" id="vp-welcome-vl">🎭 Voice Character Library</button>
            </div>
            ${
              recent.length
                ? `<div style="margin-top:16px;padding-top:12px;border-top:1px solid var(--border);">
                     <div class="small muted" style="margin-bottom:8px;font-weight:700;">Recent Projects</div>
                     <div class="toolbar-group" style="justify-content:center;gap:6px;">
                       ${recent.map((rp) => `<button class="btn btn-xs" data-wl-open="${esc(rp.id)}">📁 ${esc(rp.name)}</button>`).join("")}
                     </div>
                   </div>`
                : ""
            }
          </div>
        </div>
      `;
      document.getElementById("vp-welcome-import").onclick = async () => {
        const r = await A().api("/api/dialogs/pick-video");
        if (r.path) await A().quickImportVideoPath(r.path);
      };
      document.getElementById("vp-welcome-upload").onchange = (e) => A().quickUploadVideoFile(e.target.files?.[0]);
      document.getElementById("vp-welcome-open").onclick = () => openProjectsModal();
      document.getElementById("vp-welcome-vl").onclick = () => W().openVoiceLibraryDrawer();
      el.querySelectorAll("[data-wl-open]").forEach((b) => { b.onclick = () => A().loadProject(b.dataset.wlOpen); });
      const dz = document.getElementById("vp-dropzone");
      dz.ondragover = (e) => { e.preventDefault(); };
      dz.ondrop = (e) => { e.preventDefault(); if (e.dataTransfer.files?.length) A().quickUploadVideoFile(e.dataTransfer.files[0]); };
      return;
    }

    const spks = p.speakers || [];
    el.innerHTML = `
      <div class="video-panel-wrap">
        <div class="video-viewport" id="video-viewport" title="Click video to inspect properties">
          <video id="studio-video" playsinline preload="metadata" poster="/api/projects/${esc(p.id)}/thumbnail?_t=${encodeURIComponent(p.updated_at || "1")}" src="${streamUrl}"></video>
          <canvas id="overlay-edit-canvas" style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:6;"></canvas>
          <div class="live-subtitle-overlay pos-${esc(p.subtitles?.position || "bottom")}" id="live-sub-overlay">
            <span class="live-sub-text" id="live-sub-text"></span>
          </div>
        </div>

        <!-- Clean Video Player Transport Bar -->
        <div class="transport-bar">
          <div class="transport-group">
            <button class="play-btn-main" id="vp-play" title="Play / Pause (Space)">▶</button>
            <button class="icon-btn" id="vp-back5" title="Back 5s">⏪</button>
            <button class="icon-btn" id="vp-fwd5" title="Forward 5s">⏩</button>
            <span class="time-readout" id="vp-time">00:00.0 / ${A().formatDuration(p.video.duration, true)}</span>
          </div>
          <div class="transport-group">
            <button class="btn btn-xs" id="vp-preview-dub" title="Preview synchronized dubbed audio mix">🎧 Dub Mix</button>
            <select class="compact-select adv-only" id="vp-qual" title="Preview Quality" style="height:28px;padding:2px 6px;font-size:12px;">
              <option value="auto" ${state.previewQuality === "auto" ? "selected" : ""}>Auto</option>
              <option value="high" ${state.previewQuality === "high" ? "selected" : ""}>Full HD</option>
              <option value="fast" ${state.previewQuality === "fast" ? "selected" : ""}>Fast</option>
            </select>
            <select class="compact-select" id="vp-speed" title="Playback Speed" style="height:28px;padding:2px 6px;font-size:12px;">
              <option value="0.5">0.5×</option><option value="0.75">0.75×</option><option value="1" selected>1.0×</option><option value="1.25">1.25×</option><option value="1.5">1.5×</option><option value="2">2.0×</option>
            </select>
            <button class="icon-btn" id="vp-mute" title="Mute / Unmute" style="width:28px;height:28px;">🔊</button>
            <input type="range" id="vp-vol" min="0" max="1" step="0.05" value="1" class="vol-slider" title="Volume" />
            <button class="icon-btn" id="vp-fs" title="Fullscreen" style="width:28px;height:28px;">⛶</button>
          </div>
        </div>

        <!-- Multi-Track Expandable Studio Timeline -->
        <div class="timeline-dock ${state.timelineExpanded ? "expanded" : ""}" id="timeline-dock">
          <div class="timeline-toolbar">
            <div class="toolbar-group" style="gap:6px;">
              <strong style="font-size:12px;">Timeline</strong>
              ${spks.slice(0, 5).map((s) => `<span class="tag" style="border-left:3px solid ${esc(s.color)};padding-left:6px;">${esc(s.display_name)}</span>`).join("")}
            </div>
            <div class="toolbar-group" style="gap:5px;">
              <button class="btn btn-xs" id="tl-sync-report" title="Open 7-Point Synchronization Validation Report">📊 Sync Report</button>
              <button class="btn btn-xs adv-only" id="tl-z-out" title="Zoom Out">－</button>
              <span class="small muted mono adv-only" id="tl-z-lbl">${state.timelineZoom}×</span>
              <button class="btn btn-xs adv-only" id="tl-z-in" title="Zoom In">＋</button>
              <button class="btn btn-xs adv-only" id="tl-z-fit" title="Fit Timeline">Fit</button>
              <button class="btn btn-xs ${state.timelineExpanded ? "btn-primary" : ""}" id="tl-expand" title="Switch between Compact and 5-Track Expanded Timeline">
                ${state.timelineExpanded ? "⇕ Compact" : "⇕ 5-Track Timeline"}
              </button>
            </div>
          </div>
          <div id="tl-clip-bar" class="timeline-toolbar" style="padding:4px 8px;border-top:1px solid var(--border);gap:5px;flex-wrap:wrap;"></div>
          <div class="timeline-scroll-wrap" id="timeline-scroll-wrap">
            <canvas id="studio-waveform" class="studio-waveform-canvas" title="Click or drag playhead · Drag clips on Translated track to move"></canvas>
          </div>
        </div>
      </div>
    `;

    const vid = document.getElementById("studio-video");
    const playBtn = document.getElementById("vp-play");
    const timeEl = document.getElementById("vp-time");
    const updTime = () => {
      if (timeEl) timeEl.textContent = `${A().formatDuration(vid.currentTime, true)} / ${A().formatDuration(vid.duration || p.video.duration, true)}`;
    };

    document.getElementById("video-viewport").onclick = (e) => {
      if (e.target === vid || e.target.id === "video-viewport") A().setSelectionContext("video", null, false);
    };
    playBtn.onclick = () => { if (vid.paused) vid.play(); else vid.pause(); };
    document.getElementById("vp-back5").onclick = () => A().seekVideo(vid.currentTime - 5);
    document.getElementById("vp-fwd5").onclick = () => A().seekVideo(vid.currentTime + 5);
    document.getElementById("vp-speed").onchange = (e) => { vid.playbackRate = parseFloat(e.target.value) || 1; };
    document.getElementById("vp-qual")?.addEventListener("change", (e) => {
      state.previewQuality = e.target.value;
      vid.style.imageRendering = state.previewQuality === "fast" ? "pixelated" : "auto";
    });
    document.getElementById("vp-vol").oninput = (e) => { vid.volume = parseFloat(e.target.value); vid.muted = vid.volume === 0; };
    document.getElementById("vp-mute").onclick = () => { vid.muted = !vid.muted; document.getElementById("vp-mute").textContent = vid.muted ? "🔇" : "🔊"; };
    document.getElementById("vp-fs").onclick = () => {
      const vp = document.getElementById("video-viewport");
      if (document.fullscreenElement) document.exitFullscreen(); else vp?.requestFullscreen?.();
    };
    document.getElementById("vp-preview-dub").onclick = async (e) => {
      e.target.disabled = true;
      try {
        const t = Math.max(0, Math.floor(vid.currentTime || 0));
        const res = await A().api(`/api/projects/${p.id}/audio/preview-mix`, { method: "POST", body: { start_sec: t, end_sec: t + 18 } });
        A().playAudioUrl(res.audio_url, `Synced Dub Mix (${t}s–${t + 18}s)`);
      } catch (err) { A().toast(err.message, "err"); }
      finally { e.target.disabled = false; }
    };

    // Multi-track timeline zoom & expand controls
    const setZoom = (nz) => {
      state.timelineZoom = Math.max(1, Math.min(8, nz));
      const lbl = document.getElementById("tl-z-lbl");
      if (lbl) lbl.textContent = `${state.timelineZoom}×`;
      A().drawStudioWaveform();
    };
    document.getElementById("tl-sync-report")?.addEventListener("click", () => openSyncValidationModal());
    document.getElementById("tl-z-out")?.addEventListener("click", () => setZoom(state.timelineZoom - 1));
    document.getElementById("tl-z-in")?.addEventListener("click", () => setZoom(state.timelineZoom + 1));
    document.getElementById("tl-z-fit")?.addEventListener("click", () => setZoom(1));
    document.getElementById("tl-expand").onclick = () => {
      state.timelineExpanded = !state.timelineExpanded;
      const dock = document.getElementById("timeline-dock");
      dock?.classList.toggle("expanded", state.timelineExpanded);
      document.getElementById("tl-expand").textContent = state.timelineExpanded ? "⇕ Compact" : "⇕ 5-Track Timeline";
      document.getElementById("tl-expand").classList.toggle("btn-primary", state.timelineExpanded);
      A().drawStudioWaveform();
    };

    updateTimelineClipBar();
    vid.addEventListener("play", () => { playBtn.textContent = "⏸"; });
    vid.addEventListener("pause", () => { playBtn.textContent = "▶"; });
    vid.addEventListener("timeupdate", () => { updTime(); A().updateLiveSubtitleOverlay(); A().drawStudioWaveform(); window.StudioCompositing?.drawVideoOverlayCanvas(); });
    vid.addEventListener("loadedmetadata", () => { updTime(); A().updateLiveSubtitleOverlay(); A().drawStudioWaveform(); window.StudioCompositing?.drawVideoOverlayCanvas(); });
    window.StudioCompositing?.bindOverlayCanvasEvents();
    setTimeout(() => { A().updateLiveSubtitleOverlay(); A().drawStudioWaveform(); window.StudioCompositing?.drawVideoOverlayCanvas(); }, 50);
  }

  // ========================================================================
  // PANEL 2: PROJECT & MEDIA BROWSER (LEFT SIDEBAR ~18%)
  // ========================================================================
  function renderProjectBrowser(el, state) {
    const p = state.project;
    const v = p?.video;
    const hasVid = Boolean(v?.source_path);
    const recent = (state.projectsList || []).slice(0, 7);

    el.innerHTML = `
      <div style="display:flex;gap:5px;margin-bottom:10px;">
        <button class="btn btn-sm btn-primary" id="pb-new" style="flex:1;padding:0 8px;">＋ New</button>
        <button class="btn btn-sm" id="pb-open" style="flex:1;padding:0 8px;">📂 Open</button>
        <button class="btn btn-sm" id="pb-save" title="Save Project (Ctrl+S)" style="padding:0 9px;">💾</button>
      </div>

      <div class="drop-compact" id="pb-drop">
        <div style="font-weight:700;font-size:14px;">🎬 Import Video</div>
        <div class="small muted" style="margin:3px 0 9px;">Drop video file or browse disk</div>
        <div class="toolbar-group" style="justify-content:center;">
          <button class="btn btn-sm btn-primary" id="pb-browse">Browse</button>
          <label class="btn btn-sm" style="cursor:pointer;">Upload<input type="file" id="pb-upload" accept="video/*,audio/*" style="display:none;" /></label>
        </div>
      </div>

      ${
        hasVid
          ? `<div class="video-thumb-card" id="pb-media-card" style="cursor:pointer;" title="Click to inspect video details">
               <img class="video-thumb-img" src="/api/projects/${esc(p.id)}/thumbnail?_t=${encodeURIComponent(p.updated_at || "1")}" onerror="this.style.display='none'" />
               <div class="video-meta-body">
                 <div style="font-weight:700;font-size:13px;margin-bottom:6px;word-break:break-word;">${esc(v.filename)}</div>
                 <div class="meta-kv"><span>Duration</span><strong>${A().formatDuration(v.duration)}</strong></div>
                 <div class="meta-kv"><span>Size</span><strong>${A().formatBytes(v.file_size_bytes)}</strong></div>
                 <div class="meta-kv"><span>Video</span><strong>${v.width}×${v.height} · ${v.fps}fps</strong></div>
                 <div class="meta-kv"><span>Audio</span><strong>${esc((v.audio_codec || "").toUpperCase())} ${v.audio_sample_rate}Hz</strong></div>
                 <div class="toolbar-group" style="margin-top:8px;">
                   <button class="btn btn-xs" id="pb-folder">📂 Folder</button>
                   <button class="btn btn-xs" id="pb-assets" title="Inspect project assets, missing-file alerts &amp; render history">📦 Assets</button>
                   <a class="btn btn-xs" href="/api/projects/${esc(p.id)}/subtitles/download/srt" download>⬇ SRT</a>
                   <a class="btn btn-xs" href="/api/projects/${esc(p.id)}/subtitles/download/ass" download>⬇ ASS</a>
                 </div>
               </div>
             </div>`
          : ""
      }

      <div class="section-heading" style="margin-top:12px;">
        <span>Recent Projects</span>
        <button class="btn btn-xs btn-ghost" id="pb-all">Manage</button>
      </div>
      ${
        recent.length === 0
          ? `<div class="small muted">No saved projects yet.</div>`
          : recent.map((rp) => `
              <div class="recent-item ${p && p.id === rp.id ? "active" : ""}" data-pb-open="${esc(rp.id)}">
                <div style="font-weight:700;font-size:13px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(rp.name)}</div>
                <div class="small muted" style="display:flex;justify-content:space-between;margin-top:2px;">
                  <span>${esc(rp.status)} · ${rp.segment_count} lines</span>
                  <span>${A().formatDuration(rp.video_duration)}</span>
                </div>
              </div>`).join("")
      }
    `;

    document.getElementById("pb-new").onclick = () => openNewProjectModal();
    document.getElementById("pb-open").onclick = () => openProjectsModal();
    document.getElementById("pb-save").onclick = () => A().saveSegmentsImmediate().then(() => A().toast("Project saved!", "ok"));
    document.getElementById("pb-browse").onclick = async () => { const r = await A().api("/api/dialogs/pick-video"); if (r.path) await A().quickImportVideoPath(r.path); };
    document.getElementById("pb-upload").onchange = (e) => A().quickUploadVideoFile(e.target.files?.[0]);
    const dz = document.getElementById("pb-drop");
    dz.ondragover = (e) => { e.preventDefault(); dz.classList.add("dragover"); };
    dz.ondragleave = () => dz.classList.remove("dragover");
    dz.ondrop = (e) => { e.preventDefault(); dz.classList.remove("dragover"); if (e.dataTransfer.files?.length) A().quickUploadVideoFile(e.dataTransfer.files[0]); };
    document.getElementById("pb-media-card")?.addEventListener("click", (e) => {
      if (!e.target.closest("button,a")) A().setSelectionContext("video", null, true);
    });
    document.getElementById("pb-folder")?.addEventListener("click", () => A().api(`/api/projects/${p.id}/open-folder`, { method: "POST" }));
    document.getElementById("pb-assets")?.addEventListener("click", async () => {
      try {
        const rep = await A().api(`/api/projects/${p.id}/assets/audit`);
        const html = `
          <div style="display:grid;gap:10px;">
            <div class="toolbar-group" style="gap:8px;flex-wrap:wrap;">
              <span class="tag ${rep.healthy ? "tag-ok" : "tag-danger"}">${rep.healthy ? "✓ All Assets Healthy" : `⚠ ${rep.missing_count} Missing File(s)`}</span>
              <span class="tag">📦 ${rep.total_assets} Tracked Assets</span>
              <span class="tag">💾 Project Disk: ${rep.project_disk_mb} MB</span>
              <span class="tag">🎬 ${rep.render_history.length} Render Export(s)</span>
            </div>
            ${rep.missing_files.length ? `<div class="compat-warning"><strong>Missing Files Detected:</strong><ul>${rep.missing_files.map((x) => `<li><strong>[${esc(x.category)}]</strong> ${esc(x.label)} — <span class="mono small">${esc(x.path)}</span></li>`).join("")}</ul></div>` : ""}
            <div class="studio-card" style="margin:0;">
              <div class="small" style="font-weight:700;margin-bottom:6px;">Project Media &amp; Overlay Assets</div>
              <table class="seg-table"><thead><tr><th>Type</th><th>Name</th><th>Status</th><th>Size</th></tr></thead>
                <tbody>${rep.assets.map((a) => `<tr><td>${esc(a.category)}</td><td>${esc(a.label)}</td><td>${a.exists ? '<span class="tag tag-ok">OK</span>' : '<span class="tag tag-danger">MISSING</span>'}</td><td class="mono small">${A().formatBytes(a.size_bytes)}</td></tr>`).join("")}</tbody>
              </table>
            </div>
            <div class="studio-card" style="margin:0;">
              <div class="small" style="font-weight:700;margin-bottom:6px;">Render Export History</div>
              ${rep.render_history.length ? `<table class="seg-table"><thead><tr><th>File</th><th>Format</th><th>Profile</th><th>Size</th></tr></thead><tbody>${rep.render_history.map((r) => `<tr><td>${esc(r.filename)}</td><td>${esc(r.format.toUpperCase())}</td><td>${esc(r.profile)}</td><td class="mono small">${A().formatBytes(r.size_bytes)}</td></tr>`).join("")}</tbody></table>` : `<div class="small muted">No exports yet.</div>`}
            </div>
          </div>`;
        A().openModal("📦 Project Assets, Missing-File Audit & Render History", html);
      } catch (err) { A().toast(err.message, "err"); }
    });
    document.getElementById("pb-all").onclick = () => openProjectsModal();
    el.querySelectorAll("[data-pb-open]").forEach((i) => { i.onclick = () => A().loadProject(i.dataset.pbOpen); });
  }

  // ========================================================================
  // PANEL 3: SMART CONTEXTUAL INSPECTOR (ADAPTS TO SELECTION!)
  // ========================================================================
  function renderSmartInspector(el, state) {
    const p = state.project;
    if (!p) {
      el.innerHTML = `<div class="studio-card"><div class="section-heading"><span>Contextual Inspector</span></div><p class="muted small">Import or open a project. This panel automatically adapts to whatever you select — Video, Segment, Speaker, Subtitle, or Export.</p></div>`;
      return;
    }

    const ctx = state.selectionContext || "video";
    const pills = [
      ["video", "🎬 Video"],
      ["segment", "🎙 Segment"],
      ["speaker", "🗣 Speaker"],
      ["subtitle", "💬 Subtitles"],
      ["export", "🚀 Export"],
    ];

    const headerBar = `
      <div class="toolbar-group" style="margin-bottom:12px;gap:4px;">
        ${pills.map(([k, lbl]) => `<button class="btn btn-xs ${ctx === k ? "btn-primary" : "btn-ghost"}" data-ictx="${k}">${lbl}</button>`).join("")}
      </div>
    `;

    let bodyHtml = "";

    if (ctx === "segment") {
      const seg = p.segments.find((s) => s.id === state.selectedSegmentId) || p.segments[0];
      if (!seg) {
        bodyHtml = `<div class="studio-card"><p class="muted small">No transcription segments yet. Run Step 2 (Transcribe) first.</p></div>`;
      } else {
        const spks = p.speakers || [];
        bodyHtml = `
          <div class="studio-card">
            <div class="section-heading">
              <span>Segment #${seg.id}</span>
              <span class="tag ${seg.status === "voiced" ? "tag-ok" : "tag-accent"}">${esc(seg.status)}</span>
            </div>
            <div class="grid-2" style="gap:8px;">
              <div class="field"><label>Start (sec)</label><input type="number" step="0.05" id="ins-seg-start" value="${seg.start}" /></div>
              <div class="field"><label>End (sec)</label><input type="number" step="0.05" id="ins-seg-end" value="${seg.end}" /></div>
            </div>
            <div class="toolbar-group" style="margin-bottom:10px;">
              <button class="btn btn-xs" id="ins-nudge-l">−0.1s</button>
              <button class="btn btn-xs" id="ins-nudge-r">+0.1s</button>
              <span class="small muted">Duration: <strong>${Math.max(0, seg.end - seg.start).toFixed(2)}s</strong> · Conf ${Math.round((seg.confidence || 0) * 100)}%</span>
            </div>
            <div class="field">
              <label>Speaker</label>
              <select id="ins-seg-spk">
                ${(spks.length ? spks : [{ speaker_id: "SPEAKER_0001", display_name: "Speaker 1", gender: "male" }])
                  .map((s) => `<option value="${esc(s.speaker_id)}" ${s.speaker_id === seg.speaker_id ? "selected" : ""}>${s.gender === "female" ? "♀" : "♂"} ${esc(s.display_name)} (${esc(s.speaker_id)})</option>`).join("")}
              </select>
            </div>
            <div class="field">
              <label>TTS Engine (Per-Segment Override)</label>
              <select id="ins-seg-eng">
                <option value="" ${!seg.tts_engine_override ? "selected" : ""}>Inherit Speaker / Project Default</option>
                <option value="edge_tts" ${seg.tts_engine_override === "edge_tts" ? "selected" : ""}>⚡ Standard TTS (Primary)</option>
                <option value="voxcpm2" ${seg.tts_engine_override === "voxcpm2" ? "selected" : ""}>🧬 VoxCPM2 Cloning (Secondary)</option>
              </select>
            </div>
            ${
              seg.selection_reason || seg.error_message
                ? `<div class="small ${seg.error_message ? "compat-warning" : "muted"}" style="margin-bottom:8px;">
                     ${seg.error_message ? `<strong>⚠ ${esc(seg.validation_status || "error")}:</strong> ${esc(seg.error_message)}` : `<strong>Voice:</strong> ${esc(seg.selection_reason)}`}
                     ${seg.generation_time_ms ? ` · ${seg.generation_time_ms}ms` : ""}
                   </div>`
                : ""
            }
            <div class="field"><label>Original Text</label><textarea id="ins-seg-orig" rows="3">${esc(seg.original_text)}</textarea></div>
            <div class="field"><label>Translated Dialogue</label><textarea id="ins-seg-trans" rows="3">${esc(seg.translated_text)}</textarea></div>
            <div class="grid-2 adv-only" style="gap:8px;">
              <div class="field"><label>Timing Offset (ms)</label><input type="number" step="50" id="ins-seg-off" value="${seg.timing_offset_ms || 0}" /></div>
              <div class="field"><label>Speed Override</label><input type="number" step="0.05" min="0.7" max="1.4" id="ins-seg-spd" value="${seg.speed_override || ""}" placeholder="Auto" /></div>
            </div>
            <div class="toolbar-group" style="margin-top:8px;">
              <button class="btn btn-sm" id="ins-play-orig">▶ Original</button>
              <button class="btn btn-sm" id="ins-play-dub" ${seg.voice_audio_path ? "" : "disabled"}>🔊 Dub</button>
              <button class="btn btn-sm btn-primary" id="ins-regen">🔄 Regen Voice</button>
            </div>
          </div>
        `;
      }
    } else if (ctx === "speaker") {
      const spk = (p.speakers || []).find((s) => s.speaker_id === state.selectedSpeakerId) || p.speakers?.[0];
      if (!spk) {
        bodyHtml = `<div class="studio-card"><p class="muted small">No speakers detected yet. Run Transcription or switch to Single Voice in the Speakers tab.</p><button class="btn btn-sm btn-primary" id="ins-goto-spk">Open Speakers</button></div>`;
      } else {
        const chars = allLibraryCharacters();
        const curChar = chars.find((c) => c.id === spk.voice_character_id);
        const compat = checkSpeakerCompat(spk, curChar);
        bodyHtml = `
          <div class="studio-card">
            <div class="section-heading">
              <span>${esc(spk.display_name)}</span>
              <span class="tag ${spk.gender === "female" ? "tag-female" : spk.gender === "male" ? "tag-male" : spk.gender === "neutral" ? "tag-accent" : "tag-warn"}">${spk.gender === "female" ? "♀ Female" : spk.gender === "male" ? "♂ Male" : spk.gender === "neutral" ? "⚪ Neutral" : "❓ Unknown"} · ${spk.avg_pitch_hz}Hz</span>
            </div>
            ${
              !compat.ok
                ? `<div class="compat-warning"><strong>⚠ Gender Mismatch:</strong> ${esc(compat.message)}
                     <div class="toolbar-group" style="margin-top:6px;"><button class="btn btn-xs btn-primary" id="ins-fix-compat">Fix Automatically</button></div>
                   </div>`
                : ""
            }
            <div class="field"><label>Assigned Voice Character</label>
              <select id="ins-spk-char">
                <option value="">Cloned from Video / Auto</option>
                ${chars.map((c) => `<option value="${esc(c.id)}" ${spk.voice_character_id === c.id ? "selected" : ""}>${c.gender === "female" ? "♀" : "♂"} ${esc(c.name)} (${esc(c.language.toUpperCase())})</option>`).join("")}
              </select>
            </div>
            <div class="grid-2" style="gap:8px;">
              <div class="field"><label>AI Engine</label><select id="ins-spk-eng"><option value="edge_tts" ${(spk.voice_engine || "edge_tts") === "edge_tts" ? "selected" : ""}>⚡ Standard TTS</option><option value="voxcpm2" ${spk.voice_engine === "voxcpm2" ? "selected" : ""}>🧬 VoxCPM2 Clone</option></select></div>
              <div class="field"><label>Presentation</label><select id="ins-spk-gen">
                <option value="male" ${spk.gender === "male" ? "selected" : ""}>♂ Male Voice</option>
                <option value="female" ${spk.gender === "female" ? "selected" : ""}>♀ Female Voice</option>
                <option value="neutral" ${spk.gender === "neutral" ? "selected" : ""}>⚪ Neutral Voice</option>
                <option value="uncertain" ${spk.gender === "uncertain" || spk.gender === "unknown" ? "selected" : ""}>❓ Unknown / Auto</option>
              </select></div>
            </div>
            <div class="field adv-only"><label>VoxCPM2 Style / Emotion Prompt</label><input type="text" id="ins-spk-prompt" value="${esc(spk.voxcpm_style_prompt || "")}" placeholder="e.g., warm expressive storyteller" /></div>
            <div class="toolbar-group" style="margin-top:8px;">
              <button class="btn btn-sm" id="ins-spk-orig" ${spk.reference_audio_path ? "" : "disabled"}>▶ Original</button>
              <button class="btn btn-sm btn-primary" id="ins-spk-prev">🔊 Preview Voice</button>
              <button class="btn btn-sm" id="ins-spk-lib">🎭 Browse Library</button>
            </div>
          </div>
        `;
      }
    } else if (ctx === "subtitle") {
      const s = p.subtitles;
      bodyHtml = `
        <div class="studio-card">
          <div class="section-heading"><span>Subtitle Appearance</span><span class="tag ${s.enabled ? "tag-ok" : ""}">${s.enabled ? "ON (Manual)" : "OFF (Default)"}</span></div>
          <label class="toggle-line"><span>Enable Subtitles (Manual)</span><input type="checkbox" id="ins-sub-en" ${s.enabled ? "checked" : ""} /></label>
          <label class="toggle-line"><span>Burn into Exported Video</span><input type="checkbox" id="ins-sub-burn" ${s.enabled && s.burn_into_video ? "checked" : ""} /></label>
          <div class="field"><label>Track Mode</label><select id="ins-sub-tr"><option value="translated" ${s.track_mode === "translated" ? "selected" : ""}>Translated</option><option value="original" ${s.track_mode === "original" ? "selected" : ""}>Original</option><option value="bilingual" ${s.track_mode === "bilingual" ? "selected" : ""}>Bilingual Dual</option></select></div>
          <div class="grid-2" style="gap:8px;">
            <div class="field"><label>Font Size</label><input type="number" id="ins-sub-sz" min="12" max="54" value="${s.font_size}" /></div>
            <div class="field"><label>Position</label><select id="ins-sub-pos"><option value="bottom" ${s.position === "bottom" ? "selected" : ""}>Bottom</option><option value="middle" ${s.position === "middle" ? "selected" : ""}>Middle</option><option value="top" ${s.position === "top" ? "selected" : ""}>Top</option></select></div>
          </div>
          <div class="field"><label>Text Color</label><input type="color" id="ins-sub-col" value="${esc(s.primary_color)}" style="height:36px;padding:3px;" /></div>
          <button class="btn btn-sm btn-primary" id="ins-sub-save" style="width:100%;">💾 Apply Subtitle Style</button>
        </div>
      `;
    } else if (ctx === "export") {
      const m = p.audio_mix;
      const r = p.render;
      const gpuReady = state.metrics?.gpu?.available;
      bodyHtml = `
        <div class="studio-card">
          <div class="section-heading"><span>Export Summary</span><span class="tag ${gpuReady ? "tag-ok" : "tag-accent"}">${gpuReady ? "NVENC GPU" : "CPU"}</span></div>
          <div class="meta-kv"><span>Format</span><strong>${esc((r.export_format || "mp4").toUpperCase())}</strong></div>
          <div class="meta-kv"><span>Resolution</span><strong>${esc(r.resolution)} @ ${esc(r.fps)} FPS</strong></div>
          <div class="meta-kv"><span>Translated Voice</span><strong>${m.dub_voice_enabled ? "ON" : "OFF"}</strong></div>
          <div class="meta-kv"><span>Original Voice</span><strong>${m.original_vocals_enabled ? "ON" : "OFF"}</strong></div>
          <div class="meta-kv"><span>BGM / Source FX</span><strong>${m.bgm_enabled ? "BGM" : "—"} / ${m.sfx_enabled ? "SFX" : "—"}</strong></div>
          <div class="meta-kv"><span>Subtitles</span><strong>${!p.subtitles?.enabled ? "OFF (Manual)" : p.subtitles?.burn_into_video ? "Burned Into Video" : "Soft / External"}</strong></div>
          <button class="btn btn-lg btn-primary" id="ins-export-now" style="width:100%;margin-top:12px;">🚀 Start Rendering &amp; Export</button>
        </div>
      `;
    } else {
      // Video Context
      const v = p.video || {};
      bodyHtml = `
        <div class="studio-card">
          <div class="section-heading"><span>Video Properties</span><span class="tag tag-accent">${v.source_path ? "Loaded" : "Empty"}</span></div>
          ${
            v.source_path
              ? `<div class="meta-kv"><span>File</span><strong style="max-width:170px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(v.filename)}</strong></div>
                 <div class="meta-kv"><span>Duration</span><strong>${A().formatDuration(v.duration, true)}</strong></div>
                 <div class="meta-kv"><span>Resolution</span><strong>${v.width}×${v.height}</strong></div>
                 <div class="meta-kv"><span>Frame Rate</span><strong>${v.fps} fps</strong></div>
                 <div class="meta-kv"><span>Video Codec</span><strong>${esc((v.video_codec || "").toUpperCase())}</strong></div>
                 <div class="meta-kv"><span>Audio</span><strong>${esc((v.audio_codec || "").toUpperCase())} · ${v.audio_sample_rate} Hz</strong></div>
                 <div class="toolbar-group" style="margin-top:12px;">
                   <button class="btn btn-sm btn-primary" id="ins-vid-tr" style="flex:1;">🎙 Go to Transcribe</button>
                   <button class="btn btn-sm" id="ins-vid-dir">📂 Folder</button>
                 </div>`
              : `<p class="muted small">No video imported yet. Drop a video into the left panel or center stage to begin.</p>`
          }
        </div>
      `;
    }

    el.innerHTML = headerBar + bodyHtml;

    el.querySelectorAll("[data-ictx]").forEach((b) => {
      b.onclick = () => { state.selectionContext = b.dataset.ictx; renderSmartInspector(el, state); };
    });

    if (ctx === "segment") {
      const seg = p.segments.find((s) => s.id === state.selectedSegmentId) || p.segments[0];
      if (seg) {
        const saveSeg = () => {
          A().pushUndo();
          seg.start = Math.max(0, parseFloat(document.getElementById("ins-seg-start").value) || 0);
          seg.end = Math.max(seg.start + 0.1, parseFloat(document.getElementById("ins-seg-end").value) || seg.start + 1);
          seg.speaker_id = document.getElementById("ins-seg-spk").value;
          const engEl = document.getElementById("ins-seg-eng");
          if (engEl) seg.tts_engine_override = engEl.value || null;
          seg.original_text = document.getElementById("ins-seg-orig").value;
          seg.translated_text = document.getElementById("ins-seg-trans").value;
          seg.user_edited_orig = true;
          seg.user_edited_trans = true;
          const offEl = document.getElementById("ins-seg-off");
          if (offEl) seg.timing_offset_ms = parseInt(offEl.value, 10) || 0;
          const spdEl = document.getElementById("ins-seg-spd");
          if (spdEl) seg.speed_override = spdEl.value ? parseFloat(spdEl.value) : null;
          A().scheduleAutosave();
          W().refreshVisiblePanels(["transcription", "translation"]);
          A().drawStudioWaveform();
        };
        ["ins-seg-start","ins-seg-end","ins-seg-spk","ins-seg-eng","ins-seg-orig","ins-seg-trans","ins-seg-off","ins-seg-spd"].forEach((id) => {
          document.getElementById(id)?.addEventListener("change", saveSeg);
        });
        document.getElementById("ins-nudge-l").onclick = () => { document.getElementById("ins-seg-start").value = round2(Math.max(0, seg.start - 0.1)); saveSeg(); };
        document.getElementById("ins-nudge-r").onclick = () => { document.getElementById("ins-seg-start").value = round2(seg.start + 0.1); saveSeg(); };
        document.getElementById("ins-play-orig").onclick = () => { A().seekVideo(seg.start); A().playAudioUrl(`/api/projects/${p.id}/segments/${seg.id}/orig-audio`, `Original #${seg.id}`); };
        document.getElementById("ins-play-dub")?.addEventListener("click", () => A().playAudioUrl(`/api/projects/${p.id}/segments/${seg.id}/voice-audio`, `Dub #${seg.id}`));
        document.getElementById("ins-regen").onclick = () => regenerateSingleSegment(seg.id);
      }
    } else if (ctx === "speaker") {
      document.getElementById("ins-goto-spk")?.addEventListener("click", () => W().showPanel("speaker_manager", "right"));
      const spk = (p.speakers || []).find((s) => s.speaker_id === state.selectedSpeakerId) || p.speakers?.[0];
      if (spk) {
        document.getElementById("ins-fix-compat")?.addEventListener("click", async () => {
          const match = pickCompatibleCharacter(spk.gender, p.target_language);
          if (!match) return;
          A().state.project = await A().api(`/api/projects/${p.id}/speakers/${spk.speaker_id}/apply-character`, { method: "POST", body: { character_id: match.id } });
          A().toast(`Fixed! Assigned ${match.name} (${match.gender}) to ${spk.display_name}.`, "ok");
          W().refreshVisiblePanels(["speaker_manager", "smart_inspector"]);
        });
        document.getElementById("ins-spk-char").onchange = async (e) => {
          if (!e.target.value) return;
          A().state.project = await A().api(`/api/projects/${p.id}/speakers/${spk.speaker_id}/apply-character`, { method: "POST", body: { character_id: e.target.value } });
          W().refreshVisiblePanels(["speaker_manager", "smart_inspector"]);
        };
        document.getElementById("ins-spk-eng").onchange = async (e) => {
          spk.voice_engine = e.target.value;
          A().state.project = await A().api(`/api/projects/${p.id}/speakers`, { method: "PUT", body: { speakers: p.speakers } });
          W().refreshVisiblePanels(["speaker_manager"]);
        };
        document.getElementById("ins-spk-gen").onchange = async (e) => {
          spk.gender = e.target.value;
          A().state.project = await A().api(`/api/projects/${p.id}/speakers`, { method: "PUT", body: { speakers: p.speakers } });
          W().refreshVisiblePanels(["speaker_manager", "smart_inspector"]);
        };
        document.getElementById("ins-spk-prompt")?.addEventListener("change", async (e) => {
          spk.voxcpm_style_prompt = e.target.value;
          A().state.project = await A().api(`/api/projects/${p.id}/speakers`, { method: "PUT", body: { speakers: p.speakers } });
        });
        document.getElementById("ins-spk-orig")?.addEventListener("click", () => A().playAudioUrl(`/api/projects/${p.id}/speakers/${spk.speaker_id}/preview-original`, `${spk.display_name} Original`));
        document.getElementById("ins-spk-prev").onclick = async (e) => {
          e.target.disabled = true;
          try {
            const res = await A().api(`/api/projects/${p.id}/speakers/${spk.speaker_id}/preview-target`, { method: "POST", body: { sample_text: "" } });
            A().playAudioUrl(res.audio_url, `${spk.display_name} (${res.engine_used})`);
          } catch (err) { A().toast(err.message, "err"); }
          finally { e.target.disabled = false; }
        };
        document.getElementById("ins-spk-lib").onclick = () => W().openVoiceLibraryDrawer();
      }
    } else if (ctx === "subtitle") {
      const enEl = document.getElementById("ins-sub-en");
      const burnEl = document.getElementById("ins-sub-burn");
      const syncSub = async (persist, changedId) => {
        if (changedId === "ins-sub-burn" && burnEl.checked) enEl.checked = true;
        if (changedId === "ins-sub-en" && !enEl.checked) burnEl.checked = false;
        p.subtitles = {
          ...p.subtitles,
          enabled: enEl.checked,
          burn_into_video: enEl.checked && burnEl.checked,
          track_mode: document.getElementById("ins-sub-tr").value,
          font_size: parseInt(document.getElementById("ins-sub-sz").value, 10) || 24,
          position: document.getElementById("ins-sub-pos").value,
          primary_color: document.getElementById("ins-sub-col").value,
        };
        A().updateLiveSubtitleOverlay();
        if (persist) { await A().saveProjectConfig({ subtitles: p.subtitles }); A().toast("Subtitles saved!", "ok"); W().refreshVisiblePanels(["subtitle_editor", "export_settings"]); }
      };
      ["ins-sub-en","ins-sub-burn","ins-sub-tr","ins-sub-sz","ins-sub-pos","ins-sub-col"].forEach((id) => document.getElementById(id).oninput = () => syncSub(false, id));
      document.getElementById("ins-sub-save").onclick = () => syncSub(true, "");
    } else if (ctx === "export") {
      document.getElementById("ins-export-now").onclick = async () => {
        const job = await A().api(`/api/projects/${p.id}/render`, { method: "POST", body: { render: p.render, audio_mix: p.audio_mix, auto_voice_if_missing: true } });
        A().trackJob(job);
      };
    } else {
      document.getElementById("ins-vid-tr")?.addEventListener("click", () => A().activateStep("transcribe"));
      document.getElementById("ins-vid-dir")?.addEventListener("click", () => A().api(`/api/projects/${p.id}/open-folder`, { method: "POST" }));
    }
  }

  // ========================================================================
  // PANEL 4: INTELLIGENT SPEAKER MANAGER (Filters, Confidence, Manual CRUD, Auto-Match)
  // ========================================================================
  function renderSpeakerManager(el, state) {
    const p = state.project;
    if (!p) { el.innerHTML = `<div class="muted" style="padding:18px;">Import a video to detect and configure speakers.</div>`; return; }
    const spks = p.speakers || [];
    const segs = p.segments || [];
    const allChars = allLibraryCharacters();
    const templates = state.templates || [];
    const isSingle = (p.voice_mode || "multi") === "single";
    const activeSingle = allChars.find((c) => c.id === p.single_voice_character_id) || allChars[0];
    const filter = state.speakerFilter || "all";

    const assignedCnt = spks.filter((s) => s.assignment_status === "assigned" || (s.voice_character_id && s.gender !== "uncertain")).length;
    const reviewCnt = spks.filter((s) => s.needs_review || s.gender === "uncertain" || s.assignment_status === "incompatible" || s.assignment_status === "unassigned").length;
    const filteredSpks = spks.filter((s) => {
      if (filter === "female") return s.gender === "female";
      if (filter === "male") return s.gender === "male";
      if (filter === "uncertain") return s.gender === "uncertain" || s.detected_gender === "uncertain";
      if (filter === "unassigned") return !s.voice_character_id || s.assignment_status === "unassigned";
      if (filter === "needs_review") return s.needs_review || s.gender === "uncertain" || s.assignment_status === "incompatible" || s.confidence_level === "low";
      return true;
    });

    const filterChips = [
      ["all", `All (${spks.length})`],
      ["female", `♀ Female (${spks.filter((s) => s.gender === "female").length})`],
      ["male", `♂ Male (${spks.filter((s) => s.gender === "male").length})`],
      ["uncertain", `❓ Uncertain (${spks.filter((s) => s.gender === "uncertain").length})`],
      ["unassigned", `Unassigned (${spks.filter((s) => !s.voice_character_id || s.assignment_status === "unassigned").length})`],
      ["needs_review", `⚠ Review (${reviewCnt})`],
    ];

    const totalMissingCnt = segs.filter((x) => !x.voice_audio_path || x.status !== "voiced").length;

    el.innerHTML = `
      <div class="toolbar" style="margin-bottom:8px;flex-wrap:wrap;gap:6px;">
        <button class="btn btn-sm btn-primary" id="sm-gen-all">✨ Generate Voices</button>
        ${
          totalMissingCnt > 0 && totalMissingCnt < segs.length
            ? `<button class="btn btn-sm btn-warn" id="sm-fill-missing" title="Generate only the ${totalMissingCnt} missing/failed voice line(s) without regenerating voiced clips">🔧 Fill Missing (${totalMissingCnt})</button>`
            : ""
        }
        <button class="btn btn-sm" id="sm-regen-failed" title="Regenerate ONLY failed/missing voice lines">♻ Retry Failed</button>
        <button class="btn btn-sm" id="sm-clear-vcache" title="Clear voice audio cache for selected or all segments">🧹 Clear Voice Cache</button>
        <button class="btn btn-sm" id="sm-open-lib">🎭 Voice Library</button>
        <button class="btn btn-sm" id="sm-episodes-btn" title="Sequential Multi-Episode Queue (1 episode at a time with consistent character voices)">📺 Episodes${(p.episodes || []).length ? ` (${p.episodes.length})` : ""}</button>
        <button class="btn btn-sm" id="sm-checkpoints-btn" title="Versioned Project Checkpoints, Crash Recovery &amp; Backup ZIP">💾 Checkpoints</button>
      </div>

      <div class="mode-pair">
        <div class="mode-pill ${!isSingle ? "active" : ""}" id="sm-m-multi">
          <div style="font-weight:700;">🎭 Multi-Voice</div>
          <div class="small muted">Distinct per speaker</div>
        </div>
        <div class="mode-pill ${isSingle ? "active" : ""}" id="sm-m-single">
          <div style="font-weight:700;">🎙 Single Voice</div>
          <div class="small muted">One voice all lines</div>
        </div>
      </div>

      ${
        isSingle
          ? `<div class="spk-card" id="sm-single-drop" style="border-left-color:var(--accent);" title="Drag any character from Voice Library here">
               <div class="spk-header">
                 <strong style="font-size:14.5px;">${esc(activeSingle?.name || "Select Voice Character")}</strong>
                 <span class="tag tag-accent">Single Voice</span>
               </div>
               <div class="field">
                 <label>Voice Character</label>
                 <select id="sm-single-char">${allChars.map((c) => `<option value="${esc(c.id)}" ${c.id === p.single_voice_character_id ? "selected" : ""}>${c.gender === "female" ? "♀" : "♂"} ${esc(c.name)} (${esc(c.language.toUpperCase())} · ${esc(c.speaking_style)})</option>`).join("")}</select>
               </div>
               <div class="field">
                 <label>TTS Engine</label>
                 <select id="sm-single-eng"><option value="edge_tts" ${(p.single_voice_engine || "edge_tts") === "edge_tts" ? "selected" : ""}>⚡ Standard TTS (Primary)</option><option value="voxcpm2" ${p.single_voice_engine === "voxcpm2" ? "selected" : ""}>🧬 VoxCPM2 Cloning (Secondary)</option></select>
               </div>
               <div class="toolbar" style="margin:6px 0 0;">
                 <button class="btn btn-sm btn-primary" id="sm-single-prev" style="flex:1;">🔊 Preview Voice</button>
               </div>
               <div id="sm-single-slot"></div>
             </div>`
          : `
            <!-- Multi-Engine Status & Project Default Engine Bar -->
            <div class="studio-card" style="padding:10px 12px;margin-bottom:10px;">
              <div class="meta-kv" style="padding:0 0 6px;">
                <strong>Detected Speakers: ${spks.length}</strong>
                <span class="tag ${reviewCnt === 0 && spks.length > 0 ? "tag-ok" : "tag-warn"}">
                  ${spks.length === 0 ? "Not Detected" : reviewCnt === 0 ? `✓ ${assignedCnt}/${spks.length} Ready` : `⚠ ${reviewCnt} Needs Review`}
                </span>
              </div>
              <div class="field" style="margin-bottom:6px;">
                <label>Project Default TTS Engine</label>
                <select id="sm-proj-eng">
                  <option value="edge_tts" ${(p.default_tts_engine || "edge_tts") === "edge_tts" ? "selected" : ""}>⚡ Standard TTS Engine — PRIMARY (Fast &amp; Consistent)</option>
                  <option value="voxcpm2" ${p.default_tts_engine === "voxcpm2" ? "selected" : ""}>🧬 VoxCPM2 Cloning — SECONDARY (Reference Audio)</option>
                </select>
              </div>
              <div id="sm-eng-status" class="small muted" style="margin-bottom:8px;">Loading engine status...</div>
              <div class="toolbar-group" style="gap:5px;flex-wrap:wrap;">
                <button class="btn btn-xs btn-primary" id="sm-redetect-spk" ${segs.length === 0 ? "disabled" : ""} title="Re-detect speakers with ECAPA-TDNN & Wav2Vec2 neural voice classifier (preserves locked speakers)">🔄 Re-detect Speakers</button>
                <button class="btn btn-xs" id="sm-force-reanalyze" ${spks.length === 0 ? "disabled" : ""} title="Invalidate cached voice classifications and force-reanalyze directly from original audio">🧠 Force Re-Analyze</button>
                <button class="btn btn-xs" id="sm-diag-lab" title="Upload an audio sample to inspect waveform, pitch distribution, Masculine/Feminine probabilities & verify against manual labels">🧪 Voice Classifier Lab</button>
                <button class="btn btn-xs" id="sm-add-spk" title="Manually add a new speaker">＋ Add</button>
                <button class="btn btn-xs" id="sm-auto-match" title="Intelligently match speakers to Voice Library">⚡ Auto-Match</button>
                <button class="btn btn-xs" id="sm-merge-spk" ${spks.length < 2 ? "disabled" : ""} title="Merge two duplicate speakers">🔗 Merge</button>
                <button class="btn btn-xs" id="sm-clear-cache" title="Clear this project's isolated audio, speaker & TTS cache">🧹 Clear Project Cache</button>
                <button class="btn btn-xs" id="sm-review-btn" title="Open full Review Summary">📋 Review</button>
                <button class="btn btn-xs" id="sm-validate-btn" title="Validate all speaker & voice assignments">✓ Validate</button>
                <button class="btn btn-xs" id="sm-debug-btn" title="Inspect per-segment TTS selection & debug log">🔍 Debug Log</button>
                <button class="btn btn-xs" id="sm-asr-report-btn" title="Real Audio Validation & 10-Metric ASR/Speaker Report">🔬 ASR Report</button>
              </div>
            </div>

            ${
              spks.length > 0
                ? `<div class="studio-card" style="padding:8px 10px;margin-bottom:10px;overflow-x:auto;">
                     <div class="section-heading" style="margin-bottom:6px;">
                       <span>🎙 Speaker Detection &amp; Voice Management</span>
                       <span class="small muted">${esc(spks[0]?.voice_characteristics?.classifier_model ? "Wav2Vec2-AgeGender + ECAPA-TDNN + Silero VAD" : "ECAPA-TDNN + Silero VAD")}</span>
                     </div>
                     <table class="seg-table" style="font-size:12px;">
                       <thead>
                         <tr>
                           <th>Speaker</th>
                           <th>Voice Profile</th>
                           <th>Prob (M / F)</th>
                           <th>Assigned TTS</th>
                           <th>Controls</th>
                         </tr>
                       </thead>
                       <tbody>
                         ${spks.map((s, si) => {
                           const vc = s.voice_characteristics || {};
                           const vpLabel = s.gender === "male"
                             ? "♂ Masculine-sounding"
                             : s.gender === "female"
                             ? "♀ Feminine-sounding"
                             : s.gender === "neutral"
                             ? "⚪ Neutral"
                             : "❓ Unknown";
                           const vpCls = s.gender === "male" ? "tag-male" : s.gender === "female" ? "tag-female" : s.gender === "neutral" ? "tag-accent" : "tag-warn";
                           const cPct = Math.round((s.gender_confidence || 0.5) * 100);
                           const cLvl = s.confidence_level || (cPct >= 78 ? "high" : cPct >= 58 ? "medium" : "low");
                           const cCls = cLvl === "high" ? "tag-ok" : cLvl === "medium" ? "tag-accent" : "tag-warn";
                           const pm = vc.masculine_prob != null ? Math.round(vc.masculine_prob * 100) : null;
                           const pf = vc.feminine_prob != null ? Math.round(vc.feminine_prob * 100) : null;
                           const probTxt = pm != null && pf != null ? `${cPct}% (${pm}M/${pf}F)` : `${cPct}%`;
                           const confConflicts = (vc.conflicting_segment_ids || []).length;
                           const ttsName = s.assigned_character_name || (s.voice_engine === "voxcpm2" && s.reference_audio_path ? "🧬 VoxCPM2 Clone" : "⚠ Manual Selection");
                           return `
                             <tr>
                               <td style="white-space:nowrap;">
                                 <span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:${esc(s.color)};margin-right:5px;"></span>
                                 <strong>Speaker ${String(si + 1).padStart(2, "0")}</strong>${s.locked ? " 🔒" : ""}${confConflicts ? ` <span class="tag tag-warn" title="${confConflicts} conflicting segment(s) flagged for review">⚠ ${confConflicts}</span>` : ""}
                               </td>
                               <td><span class="tag ${vpCls}">${vpLabel}</span></td>
                               <td class="mono"><span class="tag ${cCls}">${probTxt}</span></td>
                               <td class="small" style="max-width:130px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${esc(ttsName)}">${esc(ttsName)}</td>
                               <td style="white-space:nowrap;">
                                 <button class="btn btn-xs" data-smt-act="analyze" data-smt-id="${esc(s.speaker_id)}" title="Analyze Voice (Wav2Vec2 Probabilities + F0/F1/F2/F3/VTL/HNR)">🔬</button>
                                 <button class="btn btn-xs" data-smt-act="preview" data-smt-id="${esc(s.speaker_id)}" title="Preview Voice">🔊</button>
                                 <button class="btn btn-xs" data-smt-act="change" data-smt-id="${esc(s.speaker_id)}" title="Change Voice">🎭</button>
                                 <button class="btn btn-xs ${s.locked ? "btn-primary" : ""}" data-smt-act="lock" data-smt-id="${esc(s.speaker_id)}" title="${s.locked ? "Unlock Speaker Voice" : "Lock Speaker Voice"}">${s.locked ? "🔒" : "🔓"}</button>
                                 <button class="btn btn-xs" data-smt-act="reset" data-smt-id="${esc(s.speaker_id)}" title="Reset Speaker Assignment">↺</button>
                               </td>
                             </tr>`;
                         }).join("")}
                       </tbody>
                     </table>
                   </div>`
                : ""
            }

            <!-- Speaker Filter Chips -->
            <div class="toolbar-group" style="gap:4px;margin-bottom:10px;">
              ${filterChips.map(([k, lbl]) => `<button class="btn btn-xs ${filter === k ? "btn-primary" : "btn-ghost"}" data-sf="${k}" style="height:25px;font-size:11.5px;padding:0 8px;">${lbl}</button>`).join("")}
            </div>

            ${
              spks.length === 0
                ? `<div class="studio-card"><p class="muted">No speakers detected yet. Click <strong>⚡ Auto Run</strong> above or <strong>＋ Add</strong> to create speakers manually.</p></div>`
                : filteredSpks.length === 0
                ? `<div class="studio-card"><p class="muted small">No speakers match the selected filter.</p></div>`
                : `
                  <div class="toolbar adv-only" style="margin-bottom:8px;">
                    <button class="btn btn-xs" id="sm-vox">🧬 All VoxCPM2</button>
                    <button class="btn btn-xs" id="sm-fast">⚡ All Fast Neural</button>
                  </div>
                  ${filteredSpks
                    .map((s) => {
                      const idx = spks.findIndex((x) => x.speaker_id === s.speaker_id);
                      const cObj = allChars.find((c) => c.id === s.voice_character_id);
                      const compat = checkSpeakerCompat(s, cObj);
                      const spkSegs = segs.filter((x) => x.speaker_id === s.speaker_id);
                      const voicedCnt = spkSegs.filter((x) => x.voice_audio_path && x.status === "voiced").length;
                      const missingCnt = Math.max(0, spkSegs.length - voicedCnt);
                      const statusBadge = spkSegs.length > 0 && voicedCnt === spkSegs.length
                        ? `<span class="tag tag-ok">✓ Voiced ${voicedCnt}/${spkSegs.length}</span>`
                        : voicedCnt > 0
                        ? `<span class="tag tag-warn">Voiced ${voicedCnt}/${spkSegs.length}</span>`
                        : `<span class="tag">Pending</span>`;
                      const confLvl = s.confidence_level || (s.gender_confidence >= 0.78 ? "high" : s.gender_confidence >= 0.58 ? "medium" : "low");
                      const confTag = confLvl === "high" ? "tag-ok" : confLvl === "medium" ? "tag-accent" : "tag-warn";
                      const gTag = s.gender === "female" ? "tag-female" : s.gender === "male" ? "tag-male" : s.gender === "neutral" ? "tag-accent" : "tag-warn";
                      const gTxt = s.gender === "female" ? "♀ Female" : s.gender === "male" ? "♂ Male" : s.gender === "neutral" ? "⚪ Neutral" : "❓ Unknown";
                      const tone = s.voice_characteristics?.tone_summary ? ` · ${s.voice_characteristics.tone_summary}` : "";
                      const isMoreOpen = state.expandedSpeakerIds.has(s.speaker_id);
                      const isSel = state.selectedSpeakerId === s.speaker_id;

                      return `
                      <div class="spk-card ${isSel ? "selected" : ""}" style="border-left-color:${esc(s.color)}" data-drop-spk="${esc(s.speaker_id)}">
                        <div class="spk-header">
                          <div style="display:flex;align-items:center;gap:6px;min-width:0;">
                            <span class="tag" style="background:${esc(s.color)};color:#fff;">#${idx + 1}</span>
                            <input type="text" class="spk-name-input" value="${esc(s.display_name)}" title="Rename speaker" />
                          </div>
                          ${statusBadge}
                        </div>

                        <div class="toolbar-group" style="margin-bottom:6px;gap:5px;">
                          <span class="tag ${gTag}">${gTxt}</span>
                          <span class="tag ${confTag}">${confLvl.toUpperCase()} ${Math.round((s.gender_confidence || 0.5) * 100)}%</span>
                          <span class="tag">${s.segment_count} lines · ${Math.round(s.total_duration || 0)}s</span>
                        </div>
                        <div class="small muted" style="margin-bottom:8px;">
                          ${A().formatDuration(s.first_appearance || 0)} → ${A().formatDuration(s.last_appearance || 0)} · ${s.avg_pitch_hz ? `${s.avg_pitch_hz}Hz` : "Pitch N/A"}${esc(tone)}
                        </div>

                        ${
                          s.gender === "uncertain" || s.gender === "unknown"
                            ? `<div class="compat-warning">
                                 <strong>❓ Unknown / Uncertain Voice Presentation</strong><br/>
                                 ${esc(s.recommendation || "Confirm Male, Female, or Neutral presentation below, or switch TTS Engine to VoxCPM2 to clone original audio.")}
                                 <div class="toolbar-group" style="margin-top:8px;gap:6px;flex-wrap:wrap;">
                                   <button class="btn btn-xs btn-primary" data-sma="confirm-male">♂ Confirm Male</button>
                                   <button class="btn btn-xs btn-primary" data-sma="confirm-female">♀ Confirm Female</button>
                                   <button class="btn btn-xs" data-sma="confirm-neutral">⚪ Neutral</button>
                                   <button class="btn btn-xs" data-sma="use-vox-clone" title="Clone original voice directly using VoxCPM2">🧬 Clone Audio</button>
                                 </div>
                               </div>`
                            : !compat.ok
                            ? `<div class="compat-warning">
                                 <strong>⚠ Incompatible Voice Presentation</strong><br/>
                                 ${esc(compat.message)}
                                 <div class="toolbar-group" style="margin-top:8px;">
                                   <button class="btn btn-xs btn-primary" data-sma="fix-compat">✓ Fix Automatically (${s.gender === "female" ? "Female" : "Male"})</button>
                                   <button class="btn btn-xs" data-sma="keep-compat">Keep Override</button>
                                 </div>
                               </div>`
                            : s.assignment_status === "unassigned"
                            ? `<div class="compat-warning">
                                 <strong>⚠ Unassigned Voice Character</strong><br/>
                                 ${esc(s.recommendation || "Select a compatible character from Voice Library or clone this speaker.")}
                               </div>`
                            : ""
                        }

                        <div class="field">
                          <label>Assigned AI Voice Character</label>
                          <select class="sm-char">
                            <option value="">${(s.voice_engine || "edge_tts") === "voxcpm2" ? "🧬 Clone Original Speaker Audio (VoxCPM2)" : "⚠ Select a Voice Character (Required for Standard TTS)"}</option>
                            ${allChars.map((c) => `<option value="${esc(c.id)}" ${s.voice_character_id === c.id ? "selected" : ""}>${c.gender === "female" ? "♀" : "♂"} ${esc(c.name)} (${esc(c.language.toUpperCase())})</option>`).join("")}
                          </select>
                        </div>

                        <div class="grid-2" style="gap:8px;margin-bottom:8px;">
                          <div class="field" style="margin-bottom:0;">
                            <label>TTS Engine</label>
                            <select class="sm-e">
                              <option value="edge_tts" ${(s.voice_engine || "edge_tts") === "edge_tts" ? "selected" : ""}>⚡ Standard TTS (Primary)</option>
                              <option value="voxcpm2" ${s.voice_engine === "voxcpm2" ? "selected" : ""}>🧬 VoxCPM2 (Secondary)</option>
                            </select>
                          </div>
                          <div class="field" style="margin-bottom:0;">
                            <label>Gender Presentation</label>
                            <select class="sm-g">
                              <option value="male" ${s.gender === "male" ? "selected" : ""}>♂ Male Voice</option>
                              <option value="female" ${s.gender === "female" ? "selected" : ""}>♀ Female Voice</option>
                              <option value="neutral" ${s.gender === "neutral" ? "selected" : ""}>⚪ Neutral Voice</option>
                              <option value="uncertain" ${s.gender === "uncertain" || s.gender === "unknown" ? "selected" : ""}>❓ Unknown / Auto</option>
                            </select>
                          </div>
                        </div>

                        <div class="toolbar" style="margin:4px 0 0;">
                          <div class="toolbar-group" style="gap:5px;flex-wrap:wrap;">
                            <button class="btn btn-sm" data-sma="orig" ${s.reference_audio_path ? "" : "disabled"} title="Play original speaker voice">▶ Orig</button>
                            <button class="btn btn-sm btn-primary" data-sma="prev" title="Preview assigned AI voice">🔊 Preview</button>
                            ${
                              voicedCnt > 0 && missingCnt > 0
                                ? `<button class="btn btn-sm btn-warn" data-sma="fix-missing" title="Generate only the ${missingCnt} missing/failed line(s) for this speaker">🔧 Fix ${missingCnt}</button>`
                                : ""
                            }
                            <button class="btn btn-sm" data-sma="regen" title="Regenerate all lines for this speaker">🔄</button>
                          </div>
                          <button class="btn btn-xs btn-ghost" data-sma="more">${isMoreOpen ? "▲ Less" : "⚙ Edit"}</button>
                        </div>

                        ${
                          isMoreOpen
                            ? `<div class="spk-more-box">
                                 <div class="field"><label>Saved Voice Template</label>
                                   <select class="sm-tpl">
                                     <option value="">None (Use Character / Direct Clone)</option>
                                     ${templates.map((t) => `<option value="${esc(t.id)}" ${s.voice_template_id === t.id ? "selected" : ""}>${esc(t.name)} (${esc(t.gender)})</option>`).join("")}
                                   </select>
                                 </div>
                                 <div class="field"><label>VoxCPM2 Mode</label>
                                   <select class="sm-vmode">
                                     <option value="clone" ${s.voxcpm_mode === "clone" ? "selected" : ""}>Zero-Shot Clone (Recommended)</option>
                                     <option value="ultimate_clone" ${s.voxcpm_mode === "ultimate_clone" ? "selected" : ""}>Ultimate Clone (Audio + Prompt)</option>
                                     <option value="voice_design" ${s.voxcpm_mode === "voice_design" ? "selected" : ""}>Voice Design (Style Prompt)</option>
                                   </select>
                                 </div>
                                 <div class="field"><label>Style / Emotion Prompt</label><input type="text" class="sm-prompt" value="${esc(s.voxcpm_style_prompt || "")}" /></div>
                                 <div class="grid-2" style="gap:8px;">
                                   <div class="field"><label>Pitch Shift (Hz)</label><input type="number" class="sm-pitch" value="${s.pitch_shift_hz || 0}" /></div>
                                   <div class="field"><label>Rate (%)</label><input type="number" class="sm-rate" value="${s.rate_percent || 0}" /></div>
                                 </div>
                                 <div class="toolbar-group" style="gap:5px;">
                                   <button class="btn btn-xs" data-sma="save-tpl" style="flex:1;">💾 Save Template</button>
                                   <button class="btn btn-xs" data-sma="split" ${s.segment_count < 2 ? "disabled" : ""} title="Split incorrectly merged speaker">✂ Split</button>
                                   <button class="btn btn-xs btn-danger" data-sma="del-spk" ${spks.length <= 1 ? "disabled" : ""} title="Delete speaker">🗑</button>
                                 </div>
                               </div>`
                            : ""
                        }

                        <div class="sm-slot"></div>
                      </div>`;
                    })
                    .join("")}`
            }`
      }

      <!-- Collapsible Scene-Aware Character Detection & Scene Timeline -->
      <details class="studio-card" style="padding:10px 12px;margin-top:10px;" ${(p.scenes || []).length ? "open" : ""}>
        <summary style="cursor:pointer;font-weight:700;font-size:13px;">
          🎬 Scene-Aware Characters &amp; Scene Timeline (${(p.characters || []).length} char · ${(p.scenes || []).length} scenes)
        </summary>
        <div style="margin-top:10px;">
          <div class="toolbar" style="margin-bottom:8px;">
            <span class="small muted">Returning speakers keep the same Character ID across scenes. Lock a character to prevent automatic overrides.</span>
            <div class="toolbar-group" style="gap:5px;">
              <button class="btn btn-xs btn-primary" id="sc-analyze">🎬 Analyze Scenes</button>
              <button class="btn btn-xs" id="sc-merge-ch" ${(p.characters || []).length < 2 ? "disabled" : ""}>🔗 Merge Characters</button>
            </div>
          </div>

          ${
            (p.characters || []).length
              ? `<div style="display:flex;flex-direction:column;gap:6px;margin-bottom:10px;">
                  ${(p.characters || []).map((ch) => `
                    <div class="studio-card" style="margin:0;padding:8px 10px;border-left:3px solid ${esc(ch.color || "#6366f1")};">
                      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
                        <div>
                          <strong>${esc(ch.display_name)}</strong>
                          <span class="tag">${esc(ch.character_id)}</span>
                          <span class="tag">${ch.gender === "female" ? "♀ Female" : ch.gender === "male" ? "♂ Male" : "❓ Uncertain"}</span>
                          ${ch.locked ? `<span class="tag tag-ok">🔒 Locked</span>` : ""}
                        </div>
                        <button class="btn btn-xs ${ch.locked ? "btn-primary" : ""}" data-ch-lock="${esc(ch.character_id)}" title="Lock or unlock character identity">${ch.locked ? "🔒 Unlock" : "🔓 Lock"}</button>
                      </div>
                      <div class="small muted" style="margin-top:4px;">
                        Speaker: <strong>${esc((ch.speaker_ids || []).join(", "))}</strong> ·
                        Voice: <strong>${esc(ch.voice_profile_name || (ch.voice_engine === "voxcpm2" ? "VoxCPM2 Clone" : "Unassigned"))}</strong> ·
                        Scenes: <strong>${(ch.scene_ids || []).length ? esc(ch.scene_ids.join(", ")) : "None"}</strong> (${(ch.segment_ids || []).length} lines)
                      </div>
                    </div>`).join("")}
                </div>`
              : `<div class="small muted" style="margin-bottom:8px;">Click <strong>🎬 Analyze Scenes</strong> to map visual scenes and recurring characters.</div>`
          }

          ${
            (p.scenes || []).length
              ? `<div style="max-height:200px;overflow:auto;">
                  <table class="seg-table">
                    <thead><tr><th>Scene</th><th>Time</th><th>Shots</th><th>Mapping</th></tr></thead>
                    <tbody>
                      ${(p.scenes || []).map((sc) => `
                        <tr data-sc-seek="${sc.start}" style="cursor:pointer;" title="Click to seek video to ${A().formatDuration(sc.start, true)}">
                          <td><strong>${esc(sc.scene_id)}</strong></td>
                          <td class="mono small">${A().formatDuration(sc.start)}–${A().formatDuration(sc.end)}</td>
                          <td class="small">${sc.shot_count}</td>
                          <td class="small">${esc(sc.summary)}</td>
                        </tr>`).join("")}
                    </tbody>
                  </table>
                </div>`
              : ""
          }
        </div>
      </details>
    `;

    document.getElementById("sm-open-lib").onclick = () => W().openVoiceLibraryDrawer();
    document.getElementById("sm-episodes-btn")?.addEventListener("click", () => openEpisodeQueueModal());
    document.getElementById("sm-checkpoints-btn")?.addEventListener("click", () => openCheckpointsModal());
    document.getElementById("sm-regen-failed")?.addEventListener("click", async (e) => {
      e.target.disabled = true;
      A().toast("Regenerating failed/missing voice segments...", "info");
      try {
        const res = await A().api(`/api/projects/${p.id}/voices/regenerate-failed`, { method: "POST" });
        A().state.project = res.project;
        A().toast(`Targeted ${res.targeted}, recovered ${res.recovered}, still failed ${res.still_failed}.`, res.still_failed ? "warn" : "ok");
        W().refreshVisiblePanels(["speaker_manager", "translation", "transcription"]);
      } catch (err) { A().toast(err.message, "err"); }
      finally { e.target.disabled = false; }
    });
    document.getElementById("sm-clear-vcache")?.addEventListener("click", async () => {
      const selIds = state.checkedSegIds?.size ? Array.from(state.checkedSegIds) : null;
      const msg = selIds ? `Clear cached voice audio for ${selIds.length} selected segment(s)?` : "Clear ALL generated voice cache for this project? (Transcript, translation & video are preserved.)";
      if (!confirm(msg)) return;
      try {
        const res = await A().api(`/api/projects/${p.id}/voices/clear-selected-cache`, { method: "POST", body: { segment_ids: selIds } });
        A().state.project = res.project;
        A().toast(`Cleared ${res.cleared_count} segment voice cache (${res.removed_files} files).`, "ok");
        W().refreshVisiblePanels(["speaker_manager", "translation", "transcription"]);
      } catch (err) { A().toast(err.message, "err"); }
    });
    document.getElementById("sc-analyze")?.addEventListener("click", async () => {
      const job = await A().api(`/api/projects/${p.id}/scenes/analyze`, { method: "POST" });
      A().trackJob(job);
    });
    document.getElementById("sc-merge-ch")?.addEventListener("click", () => {
      const chs = p.characters || [];
      if (chs.length < 2) return;
      A().openModal("Merge Duplicate Characters", (mb) => {
        mb.innerHTML = `
          <p class="muted">Merge two duplicate character identities into one persistent character across all scenes.</p>
          <div class="grid-2">
            <div class="field"><label>Duplicate Character (removed)</label><select id="mch-src">${chs.map((c) => `<option value="${esc(c.character_id)}">${esc(c.display_name)} (${c.character_id})</option>`).join("")}</select></div>
            <div class="field"><label>Keep Character</label><select id="mch-tgt">${chs.map((c, i) => `<option value="${esc(c.character_id)}" ${i === 1 ? "selected" : ""}>${esc(c.display_name)} (${c.character_id})</option>`).join("")}</select></div>
          </div>
          <div class="toolbar" style="justify-content:flex-end;margin:12px 0 0;">
            <button class="btn" onclick="StudioApp.closeModal()">Cancel</button>
            <button class="btn btn-primary" id="mch-go">🔗 Merge</button>
          </div>`;
        document.getElementById("mch-go").onclick = async () => {
          const src = document.getElementById("mch-src").value;
          const tgt = document.getElementById("mch-tgt").value;
          if (src === tgt) { A().toast("Choose two different characters.", "warn"); return; }
          A().state.project = await A().api(`/api/projects/${p.id}/characters/merge`, { method: "POST", body: { source_character_id: src, target_character_id: tgt } });
          A().closeModal();
          A().toast(`Merged ${src} into ${tgt}!`, "ok");
          W().refreshVisiblePanels(["speaker_manager", "transcription", "translation"]);
        };
      });
    });
    el.querySelectorAll("[data-ch-lock]").forEach((btn) => {
      btn.onclick = async () => {
        const cid = btn.dataset.chLock;
        const ch = (p.characters || []).find((c) => c.character_id === cid);
        if (!ch) return;
        A().state.project = await A().api(`/api/projects/${p.id}/characters/${cid}`, { method: "PUT", body: { locked: !ch.locked } });
        A().toast(`${ch.display_name} ${!ch.locked ? "LOCKED — automatic passes will not alter it." : "unlocked."}`, "ok");
        renderSpeakerManager(el, state);
      };
    });
    el.querySelectorAll("[data-sc-seek]").forEach((row) => {
      row.onclick = () => A().seekVideo(parseFloat(row.dataset.scSeek) || 0);
    });
    document.getElementById("sm-gen-all").onclick = async () => {
      // Pre-validate speaker assignments so users get an instant clear message instead of 1000 blocked errors
      try {
        const rep = await A().api(`/api/projects/${p.id}/assignments/validate`);
        if (!rep.valid && rep.invalid_segments > 0) {
          A().toast(`Cannot generate voices yet: ${rep.issues[0]?.error || "Confirm Uncertain/Unassigned speaker first."}`, "err");
          return;
        }
      } catch (_) {}
      const job = await A().api(`/api/projects/${p.id}/generate-voices`, { method: "POST", body: { only_missing: false } });
      A().trackJob(job);
    };
    document.getElementById("sm-fill-missing")?.addEventListener("click", async () => {
      const job = await A().api(`/api/projects/${p.id}/generate-voices`, { method: "POST", body: { only_missing: true } });
      A().trackJob(job);
    });
    document.getElementById("sm-m-multi").onclick = async () => { await A().saveProjectConfig({ voice_mode: "multi" }); renderSpeakerManager(el, state); };
    document.getElementById("sm-m-single").onclick = async () => {
      await A().saveProjectConfig({ voice_mode: "single", single_voice_character_id: p.single_voice_character_id || activeSingle?.id || "" });
      renderSpeakerManager(el, state);
    };

    // Filter chips & Manual speaker toolbar actions
    el.querySelectorAll("[data-sf]").forEach((b) => {
      b.onclick = () => { state.speakerFilter = b.dataset.sf; renderSpeakerManager(el, state); };
    });
    document.getElementById("sm-add-spk")?.addEventListener("click", async () => {
      const name = prompt("New Speaker Name:", `Speaker ${spks.length + 1}`);
      if (name === null) return;
      const g = confirm("Click OK for Female voice presentation, or Cancel for Male.") ? "female" : "male";
      const res = await A().api(`/api/projects/${p.id}/speakers/add`, { method: "POST", body: { display_name: name, gender: g } });
      A().state.project = res.project;
      A().toast(`Added ${res.speaker.display_name}!`, "ok");
      renderSpeakerManager(el, state);
    });
    document.getElementById("sm-auto-match")?.addEventListener("click", async () => {
      A().state.project = await A().api(`/api/projects/${p.id}/speakers/auto-match?force_reassign=true`, { method: "POST" });
      A().toast("Matched all speakers to compatible Voice Library characters!", "ok");
      renderSpeakerManager(el, state);
    });
    document.getElementById("sm-proj-eng")?.addEventListener("change", async (e) => {
      await A().saveProjectConfig({ default_tts_engine: e.target.value });
      A().toast(`Project default TTS engine set to ${e.target.value === "edge_tts" ? "Standard TTS (Primary)" : "VoxCPM2 (Secondary)"}.`, "ok");
    });
    document.getElementById("sm-validate-btn")?.addEventListener("click", async () => {
      const rep = await A().api(`/api/projects/${p.id}/assignments/validate`);
      if (rep.valid) A().toast(`All ${rep.valid_segments} segment assignments validated OK!`, "ok");
      else A().toast(`Validation found ${rep.invalid_segments} issue(s): ${rep.issues[0]?.error || "Check Speaker Manager"}`, "warn");
    });
    document.getElementById("sm-debug-btn")?.addEventListener("click", () => openTtsDebugLogModal());
    document.getElementById("sm-asr-report-btn")?.addEventListener("click", () => openAudioValidationReportModal());
    document.getElementById("sm-clear-cache")?.addEventListener("click", () => openCacheManagerModal());
    document.getElementById("sm-diag-lab")?.addEventListener("click", () => openVoiceClassifierLabModal());
    document.getElementById("sm-force-reanalyze")?.addEventListener("click", async (e) => {
      e.target.disabled = true;
      A().toast("Force re-analyzing all speakers from original audio with Wav2Vec2...", "info");
      try {
        const res = await A().api(`/api/projects/${p.id}/speakers/reanalyze-voices?force_reanalyze=true`, { method: "POST" });
        A().state.project = res.project;
        A().toast(`Re-analyzed ${(res.results || []).length} speaker(s) directly from original audio!`, "ok");
        W().refreshVisiblePanels(["speaker_manager", "transcription", "translation", "smart_inspector"]);
      } catch (err) {
        A().toast(`Force re-analyze failed: ${err.message}`, "err");
      } finally {
        e.target.disabled = false;
      }
    });
    document.getElementById("sm-redetect-spk")?.addEventListener("click", async (e) => {
      e.target.disabled = true;
      A().toast("Re-detecting speakers with ECAPA-TDNN & Silero VAD...", "info");
      try {
        A().state.project = await A().api(`/api/projects/${p.id}/speakers/rediarize`, { method: "POST", body: { num_speakers: null } });
        A().toast(`Detected ${(A().state.project.speakers || []).length} speaker(s)! Locked speakers preserved.`, "ok");
        W().refreshVisiblePanels(["speaker_manager", "transcription", "translation", "smart_inspector"]);
        A().drawStudioWaveform();
      } catch (err) {
        A().toast(`Re-detect failed: ${err.message}`, "err");
      } finally {
        e.target.disabled = false;
      }
    });

    // Speaker Detection & Voice Management table row actions
    el.querySelectorAll("[data-smt-act]").forEach((btn) => {
      btn.onclick = async () => {
        const act = btn.dataset.smtAct;
        const sid = btn.dataset.smtId;
        const spkObj = spks.find((x) => x.speaker_id === sid);
        if (!spkObj) return;
        if (act === "analyze") {
          btn.disabled = true;
          try {
            const res = await A().api(`/api/projects/${p.id}/speakers/${sid}/analyze`, { method: "POST" });
            A().state.project = res.project;
            renderSpeakerManager(el, state);
            openSpeakerAcousticModal(res.result);
          } catch (err) { A().toast(err.message, "err"); }
          finally { btn.disabled = false; }
        } else if (act === "preview") {
          btn.disabled = true;
          try {
            const res = await A().api(`/api/projects/${p.id}/speakers/${sid}/preview-target`, { method: "POST", body: { sample_text: "" } });
            A().playAudioUrl(res.audio_url, `${spkObj.display_name} (${res.engine_used})`);
          } catch (err) { A().toast(err.message, "err"); }
          finally { btn.disabled = false; }
        } else if (act === "change") {
          A().setSelectionContext("speaker", sid, false);
          W().openVoiceLibraryDrawer();
        } else if (act === "lock") {
          const nextLock = !spkObj.locked;
          A().state.project = await A().api(`/api/projects/${p.id}/speakers/${sid}/lock`, { method: "POST", body: { locked: nextLock } });
          A().toast(`${spkObj.display_name} ${nextLock ? "LOCKED — voice profile & TTS assignment preserved." : "unlocked."}`, "ok");
          renderSpeakerManager(el, state);
        } else if (act === "reset") {
          if (!confirm(`Reset ${spkObj.display_name} to automatic detected voice profile and re-match Voice Library?`)) return;
          A().state.project = await A().api(`/api/projects/${p.id}/speakers/${sid}/reset`, { method: "POST" });
          A().toast(`Reset ${spkObj.display_name} assignment!`, "ok");
          renderSpeakerManager(el, state);
          W().refreshVisiblePanels(["smart_inspector"]);
        }
      };
    });

    // Fetch live Multi-Engine status badges asynchronously (non-blocking)
    A().api("/api/tts/engines").then((res) => {
      const box = document.getElementById("sm-eng-status");
      if (!box || !res?.engines) return;
      const e1 = res.engines.edge_tts;
      const e2 = res.engines.voxcpm2;
      const badge = (st) => st === "ready" || st === "available" ? "tag-ok" : st === "processing" || st === "loading" ? "tag-accent" : "tag-warn";
      box.innerHTML = `<span class="tag ${badge(e1.status)}">PRIMARY Standard TTS: ${esc(e1.status)}</span> <span class="tag ${badge(e2.status)}">SECONDARY VoxCPM2: ${esc(e2.status)}</span>`;
    }).catch(() => {});

    document.getElementById("sm-review-btn")?.addEventListener("click", () => openReviewSummaryModal());
    document.getElementById("sm-merge-spk")?.addEventListener("click", () => {
      if (spks.length < 2) return;
      A().openModal("Merge Duplicate Speakers", (mb) => {
        mb.innerHTML = `
          <p class="muted">Combine all dialogue segments from a duplicate speaker into the target speaker.</p>
          <div class="grid-2">
            <div class="field"><label>Duplicate Speaker (will be removed)</label><select id="mg-src">${spks.map((s) => `<option value="${esc(s.speaker_id)}">${esc(s.display_name)} (${s.segment_count}L)</option>`).join("")}</select></div>
            <div class="field"><label>Keep &amp; Merge Into</label><select id="mg-tgt">${spks.map((s, i) => `<option value="${esc(s.speaker_id)}" ${i === 1 ? "selected" : ""}>${esc(s.display_name)} (${s.segment_count}L)</option>`).join("")}</select></div>
          </div>
          <div class="toolbar" style="justify-content:flex-end;margin:12px 0 0;">
            <button class="btn" onclick="StudioApp.closeModal()">Cancel</button>
            <button class="btn btn-primary" id="mg-go">🔗 Merge Speakers</button>
          </div>`;
        document.getElementById("mg-go").onclick = async () => {
          const srcId = document.getElementById("mg-src").value;
          const tgtId = document.getElementById("mg-tgt").value;
          if (srcId === tgtId) { A().toast("Choose two different speakers.", "warn"); return; }
          A().state.project = await A().api(`/api/projects/${p.id}/speakers/merge`, { method: "POST", body: { source_speaker_id: srcId, target_speaker_id: tgtId } });
          A().closeModal();
          A().toast(`Merged ${srcId} into ${tgtId}!`, "ok");
          W().refreshVisiblePanels(["speaker_manager", "transcription", "translation", "smart_inspector"]);
          A().drawStudioWaveform();
        };
      });
    });

    document.getElementById("sm-vox")?.addEventListener("click", async () => {
      spks.forEach((s) => { s.voice_engine = "voxcpm2"; });
      A().state.project = await A().api(`/api/projects/${p.id}/speakers`, { method: "PUT", body: { speakers: spks } });
      renderSpeakerManager(el, state);
    });
    document.getElementById("sm-fast")?.addEventListener("click", async () => {
      spks.forEach((s) => { s.voice_engine = "edge_tts"; });
      A().state.project = await A().api(`/api/projects/${p.id}/speakers`, { method: "PUT", body: { speakers: spks } });
      renderSpeakerManager(el, state);
    });

    if (isSingle) {
      const sdrop = document.getElementById("sm-single-drop");
      sdrop.ondragover = (e) => { e.preventDefault(); sdrop.classList.add("drop-ready"); };
      sdrop.ondragleave = () => sdrop.classList.remove("drop-ready");
      sdrop.ondrop = async (e) => {
        e.preventDefault();
        sdrop.classList.remove("drop-ready");
        const cid = e.dataTransfer.getData("text/voice-character-id");
        if (cid) {
          await A().saveProjectConfig({ voice_mode: "single", single_voice_character_id: cid });
          A().toast("Assigned dropped character to Single Voice!", "ok");
          renderSpeakerManager(el, state);
        }
      };
      document.getElementById("sm-single-char").onchange = async (e) => { await A().saveProjectConfig({ single_voice_character_id: e.target.value }); renderSpeakerManager(el, state); };
      document.getElementById("sm-single-eng").onchange = async (e) => { await A().saveProjectConfig({ single_voice_engine: e.target.value }); };
      document.getElementById("sm-single-prev").onclick = async (e) => {
        const cid = document.getElementById("sm-single-char").value;
        e.target.disabled = true;
        try {
          const res = await A().api(`/api/voice-characters/${cid}/preview`, { method: "POST", body: { engine: document.getElementById("sm-single-eng").value, sample_text: "" } });
          document.getElementById("sm-single-slot").innerHTML = `<div class="inline-player-wrap"><audio controls src="${res.audio_url}&_t=${Date.now()}"></audio></div>`;
          A().playAudioUrl(res.audio_url, `Single Voice (${res.engine_used})`);
        } catch (err) { A().toast(err.message, "err"); }
        finally { e.target.disabled = false; }
      };
    }

    el.querySelectorAll("[data-drop-spk]").forEach((card) => {
      const spkId = card.dataset.dropSpk;
      const spk = spks.find((x) => x.speaker_id === spkId);
      const slot = card.querySelector(".sm-slot");

      card.onclick = (e) => {
        if (!e.target.closest("button,select,input")) {
          A().setSelectionContext("speaker", spkId, false);
          el.querySelectorAll(".spk-card").forEach((c) => c.classList.toggle("selected", c.dataset.dropSpk === spkId));
        }
      };

      // Drag-and-Drop from Voice Library with Gender Compatibility Guard!
      card.ondragover = (e) => {
        if (e.dataTransfer.types.includes("text/voice-character-id")) {
          e.preventDefault();
          card.classList.add("drop-ready");
        }
      };
      card.ondragleave = () => card.classList.remove("drop-ready");
      card.ondrop = async (e) => {
        card.classList.remove("drop-ready");
        const cid = e.dataTransfer.getData("text/voice-character-id");
        if (!cid) return;
        e.preventDefault();
        const droppedChar = allChars.find((c) => c.id === cid);
        const compat = checkSpeakerCompat(spk, droppedChar);
        if (!compat.ok) {
          const ok = confirm(`⚠ ${compat.message}\n\nKeep as a manual gender override?`);
          if (!ok) return;
        }
        A().state.project = await A().api(`/api/projects/${p.id}/speakers/${spkId}/apply-character`, { method: "POST", body: { character_id: cid } });
        A().toast(`Assigned "${droppedChar?.name || cid}" to ${spk.display_name}!`, "ok");
        renderSpeakerManager(el, state);
      };

      card.querySelector(".spk-name-input").onchange = async (e) => {
        spk.display_name = e.target.value.trim() || spk.speaker_id;
        A().state.project = await A().api(`/api/projects/${p.id}/speakers`, { method: "PUT", body: { speakers: spks } });
        W().refreshVisiblePanels(["transcription", "smart_inspector"]);
      };
      card.querySelector(".sm-g").onchange = async (e) => {
        spk.gender = e.target.value;
        // Never silently force-assign a gender-specific character when set to Unknown/Uncertain!
        const usedIds = new Set(spks.filter((x) => x.speaker_id !== spkId).map((x) => x.voice_character_id));
        const match = (spk.gender === "uncertain" || spk.gender === "unknown")
          ? null
          : pickCompatibleCharacter(spk.gender, p.target_language, usedIds);
        A().state.project = await A().api(`/api/projects/${p.id}/speakers`, { method: "PUT", body: { speakers: spks } });
        if (match) {
          A().state.project = await A().api(`/api/projects/${p.id}/speakers/${spkId}/apply-character`, { method: "POST", body: { character_id: match.id } });
        }
        renderSpeakerManager(el, state);
        W().refreshVisiblePanels(["smart_inspector"]);
      };
      card.querySelector(".sm-e").onchange = async (e) => {
        spk.voice_engine = e.target.value;
        A().state.project = await A().api(`/api/projects/${p.id}/speakers`, { method: "PUT", body: { speakers: spks } });
        renderSpeakerManager(el, state);
      };
      const confirmGender = async (g) => {
        spk.gender = g;
        if ((spk.display_name || "").includes("(Uncertain)")) {
          const lbl = g === "female" ? "(Female)" : g === "male" ? "(Male)" : "(Neutral)";
          spk.display_name = spk.display_name.replace("(Uncertain)", lbl);
        }
        const usedIds = new Set(spks.filter((x) => x.speaker_id !== spkId).map((x) => x.voice_character_id));
        const match = pickCompatibleCharacter(g, p.target_language, usedIds);
        A().state.project = await A().api(`/api/projects/${p.id}/speakers`, { method: "PUT", body: { speakers: spks } });
        if (match) {
          A().state.project = await A().api(`/api/projects/${p.id}/speakers/${spkId}/apply-character`, { method: "POST", body: { character_id: match.id } });
          A().toast(`Confirmed ${g} & assigned "${match.name}"! Ready to generate voices.`, "ok");
        } else {
          A().toast(`Confirmed ${g} presentation!`, "ok");
        }
        renderSpeakerManager(el, state);
        W().refreshVisiblePanels(["smart_inspector"]);
      };
      card.querySelector("[data-sma='confirm-male']")?.addEventListener("click", () => confirmGender("male"));
      card.querySelector("[data-sma='confirm-female']")?.addEventListener("click", () => confirmGender("female"));
      card.querySelector("[data-sma='confirm-neutral']")?.addEventListener("click", () => confirmGender("neutral"));
      card.querySelector("[data-sma='use-vox-clone']")?.addEventListener("click", async () => {
        spk.voice_engine = "voxcpm2";
        spk.voxcpm_mode = "clone";
        spk.voice_character_id = null;
        A().state.project = await A().api(`/api/projects/${p.id}/speakers`, { method: "PUT", body: { speakers: spks } });
        A().toast(`Switched ${spk.display_name} to VoxCPM2 original voice cloning!`, "ok");
        renderSpeakerManager(el, state);
      });
      card.querySelector(".sm-char").onchange = async (e) => {
        if (!e.target.value) return;
        const chosen = allChars.find((c) => c.id === e.target.value);
        const compat = checkSpeakerCompat(spk, chosen);
        if (!compat.ok) {
          A().toast(`Warning: ${compat.message}`, "warn");
        }
        A().state.project = await A().api(`/api/projects/${p.id}/speakers/${spkId}/apply-character`, { method: "POST", body: { character_id: e.target.value } });
        renderSpeakerManager(el, state);
        W().refreshVisiblePanels(["smart_inspector"]);
      };
      card.querySelector("[data-sma='fix-compat']")?.addEventListener("click", async () => {
        const usedIds = new Set(spks.filter((x) => x.speaker_id !== spkId).map((x) => x.voice_character_id));
        const match = pickCompatibleCharacter(spk.gender, p.target_language, usedIds);
        if (!match) return;
        A().state.project = await A().api(`/api/projects/${p.id}/speakers/${spkId}/apply-character`, { method: "POST", body: { character_id: match.id } });
        A().toast(`Auto-fixed! Assigned ${match.name} (${match.gender}) to ${spk.display_name}.`, "ok");
        renderSpeakerManager(el, state);
      });
      card.querySelector("[data-sma='keep-compat']")?.addEventListener("click", () => {
        state.overriddenCompatSpeakers.add(spkId);
        card.querySelector(".compat-warning")?.remove();
        A().toast(`Manual gender override kept for ${spk.display_name}.`, "info");
      });
      card.querySelector("[data-sma='orig']")?.addEventListener("click", () => {
        const u = `/api/projects/${p.id}/speakers/${spkId}/preview-original`;
        slot.innerHTML = `<div class="inline-player-wrap"><audio controls src="${u}?_t=${Date.now()}"></audio></div>`;
        A().playAudioUrl(u, `${spk.display_name} (Original Voice)`);
      });
      card.querySelector("[data-sma='prev']").onclick = async (e) => {
        e.target.disabled = true;
        try {
          const res = await A().api(`/api/projects/${p.id}/speakers/${spkId}/preview-target`, { method: "POST", body: { sample_text: "" } });
          slot.innerHTML = `<div class="inline-player-wrap"><audio controls src="${res.audio_url}&_t=${Date.now()}"></audio></div>`;
          A().playAudioUrl(res.audio_url, `${spk.display_name} (${res.engine_used})`);
        } catch (err) { A().toast(err.message, "err"); }
        finally { e.target.disabled = false; }
      };
      card.querySelector("[data-sma='fix-missing']")?.addEventListener("click", async () => {
        const job = await A().api(`/api/projects/${p.id}/generate-voices`, { method: "POST", body: { only_missing: true, speaker_id: spkId } });
        A().trackJob(job);
      });
      card.querySelector("[data-sma='regen']").onclick = async () => {
        const job = await A().api(`/api/projects/${p.id}/generate-voices`, { method: "POST", body: { only_missing: false, speaker_id: spkId } });
        A().trackJob(job);
      };
      card.querySelector("[data-sma='more']")?.addEventListener("click", () => {
        if (state.expandedSpeakerIds.has(spkId)) state.expandedSpeakerIds.delete(spkId);
        else state.expandedSpeakerIds.add(spkId);
        renderSpeakerManager(el, state);
      });

      // Expanded More Settings controls (Voice Template, Split Speaker, Delete Speaker)
      card.querySelector(".sm-tpl")?.addEventListener("change", async (e) => {
        spk.voice_template_id = e.target.value || null;
        A().state.project = await A().api(`/api/projects/${p.id}/speakers`, { method: "PUT", body: { speakers: spks } });
        A().toast("Voice template updated!", "ok");
      });
      card.querySelector(".sm-vmode")?.addEventListener("change", async (e) => {
        spk.voxcpm_mode = e.target.value;
        A().state.project = await A().api(`/api/projects/${p.id}/speakers`, { method: "PUT", body: { speakers: spks } });
      });
      card.querySelector(".sm-prompt")?.addEventListener("change", async (e) => {
        spk.voxcpm_style_prompt = e.target.value;
        A().state.project = await A().api(`/api/projects/${p.id}/speakers`, { method: "PUT", body: { speakers: spks } });
      });
      card.querySelector(".sm-pitch")?.addEventListener("change", async (e) => {
        spk.pitch_shift_hz = parseInt(e.target.value, 10) || 0;
        A().state.project = await A().api(`/api/projects/${p.id}/speakers`, { method: "PUT", body: { speakers: spks } });
      });
      card.querySelector(".sm-rate")?.addEventListener("change", async (e) => {
        spk.rate_percent = parseInt(e.target.value, 10) || 0;
        A().state.project = await A().api(`/api/projects/${p.id}/speakers`, { method: "PUT", body: { speakers: spks } });
      });
      card.querySelector("[data-sma='save-tpl']")?.addEventListener("click", async () => {
        const name = prompt("Template Name:", `${p.name} - ${spk.display_name}`);
        if (!name) return;
        await A().api("/api/voice-templates/from-speaker", { method: "POST", body: { project_id: p.id, speaker_id: spkId, name } });
        await A().refreshLists();
        A().toast(`Saved reusable template "${name}"!`, "ok");
      });
      card.querySelector("[data-sma='split']")?.addEventListener("click", async () => {
        if (!confirm(`Split ${spk.display_name} into two distinct speakers using acoustic clustering?`)) return;
        const res = await A().api(`/api/projects/${p.id}/speakers/${spkId}/split`, { method: "POST", body: {} });
        A().state.project = res.project;
        A().toast(`Split into ${spk.display_name} & ${res.new_speaker.display_name}!`, "ok");
        W().refreshVisiblePanels(["speaker_manager", "transcription", "translation"]);
        A().drawStudioWaveform();
      });
      card.querySelector("[data-sma='del-spk']")?.addEventListener("click", async () => {
        if (!confirm(`Delete ${spk.display_name}? Its dialogue lines will be reassigned.`)) return;
        A().state.project = await A().api(`/api/projects/${p.id}/speakers/${spkId}`, { method: "DELETE" });
        A().toast(`Deleted ${spk.display_name}.`, "info");
        W().refreshVisiblePanels(["speaker_manager", "transcription", "translation"]);
        A().drawStudioWaveform();
      });
    });
  }

  // ========================================================================
  // PANEL 5: ADVANCED SMART TWO-PASS TRANSCRIPTION EDITOR
  // ========================================================================
  function renderTranscription(el, state) {
    const p = state.project;
    if (!p) { el.innerHTML = `<div class="muted" style="padding:18px;">Import a video first to transcribe dialogue.</div>`; return; }
    const spks = p.speakers || [];
    const spkColors = Object.fromEntries(spks.map((s) => [s.speaker_id, s.color || "#6366f1"]));
    const q = (state.searchQuery || "").toLowerCase();
    const filtered = q
      ? p.segments.filter((s) => s.original_text.toLowerCase().includes(q) || (s.translated_text || "").toLowerCase().includes(q) || s.speaker_id.toLowerCase().includes(q))
      : p.segments;
    const visible = filtered.slice(0, state.segDisplayLimit);
    const trMode = p.transcription_mode || p.processing_profile || "balanced";
    const isoMode = p.speech_isolation_mode || "standard";
    const allowSing = Boolean(p.transcribe_singing);
    const evtRep = p.audio_event_report || {};
    const evtDurs = evtRep.class_durations_sec || {};
    const reviewCnt = p.segments.filter((s) => s.needs_review || s.confidence_color === "yellow" || s.confidence_color === "red").length;

    document.documentElement.style.setProperty("--orig-col-pct", `${state.origColPct || 48}%`);

    el.innerHTML = `
      <div class="toolbar" style="margin-bottom:8px;">
        <div class="toolbar-group" style="flex-wrap:wrap;gap:6px;">
          <select id="tr-profile" class="compact-select" title="Transcription Accuracy Profile">
            <option value="fast" ${trMode === "fast" ? "selected" : ""}>⚡ Fast Mode</option>
            <option value="balanced" ${trMode === "balanced" ? "selected" : ""}>⚖ Balanced (2-Pass)</option>
            <option value="high_accuracy" ${trMode === "high_accuracy" ? "selected" : ""}>🎯 High Accuracy (Fast Speech)</option>
          </select>
          <select id="tr-iso" class="compact-select" title="Speech Isolation Mode (Standard vs Advanced Music Suppression for ASR)">
            <option value="standard" ${isoMode === "standard" ? "selected" : ""}>🎙 Standard Audio</option>
            <option value="advanced" ${isoMode === "advanced" ? "selected" : ""}>🎚 Advanced Isolation (BGM)</option>
          </select>
          <select id="tr-model" class="compact-select">${whisperOptions(p.whisper_model)}</select>
          <select id="tr-src" class="compact-select" title="Source Language (Auto or Manual)">${langOptions(p.source_language, true)}</select>
          <button class="btn btn-sm btn-primary" id="tr-go">${p.segments.length ? "🔄 Re-Transcribe" : "🎙 Transcribe"}</button>
          <button class="btn btn-sm" id="tr-reanalyze-audio" title="Classify Speech vs Background Music, Sound Effects, Noise &amp; Silence (Silero VAD + MIT AST)">🎵 Re-analyze Audio</button>
          ${p.segments.length ? `<button class="btn btn-sm" id="tr-targeted-scan" title="Targeted Scan &amp; Repair (Selected Segment, All Unclear, Missing Speech, or Custom Range) with Diff Comparison">🎯 Targeted Scan</button>` : ""}
          ${p.segments.length ? `<button class="btn btn-sm" id="tr-recheck" title="Recheck unclear &amp; low-confidence segments in High Accuracy mode (preserves manual edits)">🔍 Recheck Unclear</button>` : ""}
          ${p.segments.length ? `<a class="btn btn-sm" href="/api/projects/${esc(p.id)}/subtitles/download?fmt=srt" download title="Export independent SRT subtitle file">⬇ Export SRT</a>` : ""}
          ${p.segments.length ? `<button class="btn btn-sm" id="tr-quality" title="Open 12-Metric Quality Control Dashboard">🛡 Quality Panel</button>` : ""}
          ${p.segments.length ? `<button class="btn btn-sm btn-danger" id="tr-clear" title="Clear transcription &amp; speech detection cache (keeps video &amp; settings)">🗑 Clear Transcription</button>` : ""}
          <button class="btn btn-sm" id="tr-add">＋ Add</button>
          <input type="text" id="tr-find" placeholder="Search script..." value="${esc(state.searchQuery)}" style="width:145px;height:32px;" />
          ${p.segments.length ? `<span class="tag ${reviewCnt === 0 ? "tag-ok" : "tag-warn"}">${reviewCnt === 0 ? "✓ All Clear" : `⚠ ${reviewCnt} Review`}</span>` : ""}
          ${evtRep.total_duration_sec ? `<span class="tag" title="Silero VAD + MIT AST Audio Event Breakdown">🎙 ${Math.round(evtRep.speech_total_sec || 0)}s · 🎵 ${Math.round(evtDurs.BACKGROUND_MUSIC || 0)}s · 💥 ${Math.round(evtDurs.SOUND_EFFECT || 0)}s</span>` : ""}
        </div>
      </div>

      <!-- Expandable Advanced Transcription Tools (Range Re-Transcribe, Replay Range, Search & Replace) -->
      <details class="studio-card" style="padding:8px 12px;margin-bottom:10px;">
        <summary style="cursor:pointer;font-weight:700;font-size:12.5px;color:var(--text-muted);">⚙ Advanced Transcription — Speech/Music Filtering, Range Re-Transcribe &amp; Search/Replace</summary>
        <div class="toolbar-group" style="margin-top:10px;gap:8px;flex-wrap:wrap;">
          <label class="small"><input type="checkbox" id="tr-diar" checked /> Detect Speakers</label>
          <label class="small"><input type="checkbox" id="tr-autotr" checked /> Auto-Translate</label>
          <label class="small" title="Keep OFF to prevent singing/vocals in BGM from generating dialogue subtitles"><input type="checkbox" id="tr-singing" ${allowSing ? "checked" : ""} /> Transcribe Singing</label>
          <select id="tr-nspk" class="compact-select" style="height:28px;">
            <option value="">Auto Speakers</option><option value="1">1 Speaker</option><option value="2">2 Speakers</option><option value="3">3 Speakers</option><option value="4">4 Speakers</option><option value="5">5 Speakers</option>
          </select>
          <span class="header-sep"></span>
          <span class="small muted">Range (s):</span>
          <input type="number" step="0.5" min="0" id="tr-rstart" value="0" style="width:68px;height:28px;" />
          <span class="muted">→</span>
          <input type="number" step="0.5" min="0.5" id="tr-rend" value="${Math.min(10, Math.round(p.video?.duration || 10))}" style="width:68px;height:28px;" />
          <button class="btn btn-xs" id="tr-rplay" title="Replay selected audio range">▶ Replay Range</button>
          <button class="btn btn-xs btn-primary" id="tr-rgo" title="Re-transcribe only this time range in High Accuracy mode">🎯 Re-Transcribe Range</button>
          <span class="header-sep"></span>
          <input type="text" id="tr-rep-txt" placeholder="Replace with..." value="${esc(state.replaceQuery)}" style="width:125px;height:28px;" />
          <button class="btn btn-xs" id="tr-rep-go">Replace</button>
        </div>
        <div class="toolbar-group" style="margin-top:8px;gap:8px;flex-wrap:wrap;padding-top:6px;border-top:1px solid var(--border);">
          <span class="small muted"><strong>High-Recall VAD:</strong></span>
          <label class="small" title="Lower = higher sensitivity to quiet/whispered speech (0.08–0.65)">Sens: <input type="number" step="0.02" min="0.08" max="0.65" id="tr-vad-th" value="${p.vad_threshold ?? 0.20}" style="width:58px;height:26px;" /></label>
          <label class="small" title="Minimum speech duration in ms (captures short single words)">MinSpeech(ms): <input type="number" step="10" min="40" max="500" id="tr-vad-ms" value="${p.vad_min_speech_ms ?? 80}" style="width:58px;height:26px;" /></label>
          <label class="small" title="Pre/post speech padding in ms">Pad(ms): <input type="number" step="20" min="120" max="800" id="tr-vad-pad" value="${p.vad_speech_pad_ms ?? 340}" style="width:62px;height:26px;" /></label>
          <label class="small" title="Boost quiet/whispered dialogue during ASR analysis only"><input type="checkbox" id="tr-vad-boost" ${p.vad_low_volume_boost !== false ? "checked" : ""} /> Quiet-Speech Boost</label>
        </div>
      </details>

      ${
        p.segments.length === 0
          ? `<div class="studio-card" style="text-align:center;padding:30px;">
               <div style="font-size:15px;font-weight:700;margin-bottom:6px;">Ready for Smart Two-Pass Transcription</div>
               <div class="muted" style="margin-bottom:14px;">Choose <strong>High Accuracy (Fast Speech)</strong> for rapid dialogue, then click <strong>🎙 Transcribe</strong>.</div>
             </div>`
          : `<div class="script-list">
              ${visible.map((seg) => {
                const idx = p.segments.findIndex((x) => x.id === seg.id);
                const nextSeg = p.segments[idx + 1];
                const col = spkColors[seg.speaker_id] || "#6366f1";
                const cCol = seg.confidence_color || (seg.confidence >= 0.78 ? "green" : seg.confidence >= 0.55 ? "yellow" : "red");
                const confTagCls = cCol === "green" ? "tag-ok" : cCol === "yellow" ? "tag-warn" : "tag-err";
                const confDot = cCol === "green" ? "🟢" : cCol === "yellow" ? "🟡" : "🔴";
                const spdBadge = seg.speed_label === "very_fast"
                  ? `<span class="tag tag-warn" title="Very fast speech (${seg.speech_speed_wps} w/s)">⚡ Very Fast</span>`
                  : seg.speed_label === "fast"
                  ? `<span class="tag tag-accent" title="Fast speech (${seg.speech_speed_wps} w/s)">⚡ Fast</span>`
                  : "";
                return `
                <div class="script-row ${state.selectedSegmentId === seg.id ? "selected" : ""}" style="border-left-color:${esc(col)};" data-seg-id="${seg.id}">
                  <div class="script-row-meta">
                    <div class="script-row-left">
                      <strong>#${seg.id}</strong>
                      <input type="number" step="0.05" class="time-inp" data-tf="start" value="${seg.start}" title="Start time (s)" />
                      <span class="muted">→</span>
                      <input type="number" step="0.05" class="time-inp" data-tf="end" value="${seg.end}" title="End time (s)" />
                      <select class="seg-spk-dd compact-select" style="height:28px;font-size:12px;">
                        ${(spks.length ? spks : [{ speaker_id: "SPEAKER_01", display_name: "Speaker 1", gender: "male" }])
                          .map((s) => `<option value="${esc(s.speaker_id)}" ${s.speaker_id === seg.speaker_id ? "selected" : ""}>${s.gender === "female" ? "♀" : "♂"} ${esc(s.display_name)}</option>`).join("")}
                      </select>
                      <span class="tag ${confTagCls}" title="Recognition confidence (advisory)">${confDot} ${Math.round((seg.confidence || 0) * 100)}%</span>
                      ${seg.detected_segment_lang ? `<span class="tag" title="Detected speech language">${esc(seg.detected_segment_lang.toUpperCase())}</span>` : ""}
                      ${seg.audio_event_class === "OVERLAPPING_SPEECH" ? `<span class="tag tag-warn" title="Overlapping dialogue detected">👥 Overlap</span>` : ""}
                      ${spdBadge}
                      ${seg.audio_quality === "noisy" ? `<span class="tag tag-warn">Noisy</span>` : ""}
                      ${seg.missing_speech_warning ? `<span class="tag tag-err" title="Active speech detected in nearby gap — review!">⚠ Missed Speech?</span>` : ""}
                      ${seg.refined_pass2 ? `<span class="tag tag-ok" title="Refined by Pass 2">P2</span>` : ""}
                      ${seg.scene_id ? `<span class="tag">${esc(seg.scene_id)}</span>` : ""}
                      ${seg.unclear_flag ? `<span class="tag tag-err" title="Low-confidence or unclear speech — review manually or click Recheck Unclear">⚠ Unclear</span>` : ""}
                      ${seg.unclear_words?.length ? `<span class="tag tag-warn" title="Unclear words: ${esc(seg.unclear_words.join(", "))}">? ${seg.unclear_words.length} unclear</span>` : ""}
                    </div>
                    <div class="script-row-actions">
                      <button class="btn btn-xs" data-ra="play" title="Play original audio">▶ Orig</button>
                      ${seg.voice_audio_path ? `<button class="btn btn-xs" data-ra="dub" title="Play dubbed audio">🔊 Dub</button>` : ""}
                      <button class="btn btn-xs ${seg.manually_verified ? "btn-primary" : ""}" data-ra="verify" title="Mark segment manually verified on Completeness Timeline">${seg.manually_verified ? "✓ Verified" : "✓ Verify"}</button>
                      <button class="btn btn-xs" data-ra="retrans" title="Re-transcribe just this segment in High Accuracy mode">🎯</button>
                      <button class="btn btn-xs" data-ra="regen" title="Regenerate voice for this line">🔄</button>
                      <button class="btn btn-xs" data-ra="split" title="Split segment">✂</button>
                      ${nextSeg ? `<button class="btn btn-xs" data-ra="merge" data-next="${nextSeg.id}" title="Merge with next">🔗</button>` : ""}
                      <button class="btn btn-xs btn-danger" data-ra="del" title="Delete segment">✕</button>
                    </div>
                  </div>
                  <div class="script-cols-wrap">
                    <textarea class="script-ta" data-tf="original_text" rows="2" placeholder="Original dialogue...">${esc(seg.original_text)}</textarea>
                    <div class="col-split-handle" title="Drag to resize Original / Translated column width"></div>
                    <textarea class="script-ta" data-tf="translated_text" rows="2" placeholder="Translated dialogue (editable)...">${esc(seg.translated_text || "")}</textarea>
                  </div>
                  ${
                    seg.words?.length
                      ? `<details style="margin-top:5px;"><summary class="small muted" style="cursor:pointer;">Word Timestamps (${seg.words.length})</summary>
                           <div style="display:flex;flex-wrap:wrap;gap:4px;margin-top:4px;">
                             ${seg.words.slice(0, 40).map((w) => `<span class="tag ${w.prob < 0.55 ? "tag-warn" : ""}" style="font-size:10.5px;" title="${w.start}s–${w.end}s (${Math.round((w.prob||0)*100)}%)">${esc(w.word)}</span>`).join("")}
                           </div>
                         </details>`
                      : ""
                  }
                </div>`;
              }).join("")}
            </div>`
      }
    `;

    document.getElementById("tr-go").onclick = async () => {
      if (p.segments.some((s) => s.user_edited_orig) && !confirm("Some segments have manually edited transcripts. Re-transcribing the full video will replace them. Continue?")) {
        return;
      }
      const n = document.getElementById("tr-nspk")?.value || "";
      const job = await A().api(`/api/projects/${p.id}/transcribe`, {
        method: "POST",
        body: {
          whisper_model: document.getElementById("tr-model").value,
          source_language: document.getElementById("tr-src").value,
          transcription_mode: document.getElementById("tr-profile").value,
          run_diarization: document.getElementById("tr-diar")?.checked ?? true,
          clean_vocals_first: true,
          num_speakers: n ? parseInt(n, 10) : null,
          auto_translate_after: document.getElementById("tr-autotr")?.checked ?? true,
        },
      });
      A().trackJob(job);
    };
    document.getElementById("tr-profile").onchange = async (e) => {
      await A().saveProjectConfig({ transcription_mode: e.target.value, processing_profile: e.target.value });
    };
    document.getElementById("tr-iso")?.addEventListener("change", async (e) => {
      await A().saveProjectConfig({ speech_isolation_mode: e.target.value });
      A().toast(`Speech isolation mode: ${e.target.value === "advanced" ? "Advanced (Music Isolation for ASR)" : "Standard (Fast)"}.`, "info");
    });
    document.getElementById("tr-singing")?.addEventListener("change", async (e) => {
      await A().saveProjectConfig({ transcribe_singing: e.target.checked });
      A().toast(`Singing transcription ${e.target.checked ? "ENABLED" : "DISABLED (default)"}.`, "info");
    });
    document.getElementById("tr-reanalyze-audio")?.addEventListener("click", async (e) => {
      e.target.disabled = true;
      A().toast("Analyzing Speech vs Background Music, SFX, Noise & Silence (Silero VAD + MIT AST)...", "info");
      try {
        const res = await A().api(`/api/projects/${p.id}/audio/reanalyze?force_reanalyze=true`, { method: "POST" });
        A().state.project = res.project;
        const cd = res.report?.class_durations_sec || {};
        A().toast(`Audio analyzed: Speech ${Math.round(res.report?.speech_total_sec || 0)}s · Music ${Math.round(cd.BACKGROUND_MUSIC || 0)}s · SFX ${Math.round(cd.SOUND_EFFECT || 0)}s · Noise ${Math.round(cd.ENVIRONMENTAL_NOISE || 0)}s`, "ok");
        renderTranscription(el, state);
      } catch (err) { A().toast(err.message, "err"); }
      finally { e.target.disabled = false; }
    });
    document.getElementById("tr-quality")?.addEventListener("click", () => openQualityPanelModal());
    document.getElementById("tr-targeted-scan")?.addEventListener("click", () => openTargetedScanModal(state.selectedSegmentId));
    document.getElementById("tr-clear")?.addEventListener("click", async () => {
      if (!confirm("Clear current transcription segments & speech-detection cache? Your original video, Voice Library, and settings will NOT be deleted.")) return;
      const res = await A().api(`/api/projects/${p.id}/clear-transcription`, { method: "POST" });
      A().state.project = res.project;
      A().toast("Transcription & speech cache cleared!", "ok");
      W().refreshVisiblePanels(["transcription", "translation", "subtitle_editor"]);
      A().drawStudioWaveform();
    });
    document.getElementById("tr-recheck")?.addEventListener("click", async () => {
      const job = await A().api(`/api/projects/${p.id}/transcription/recheck-unclear`, {
        method: "POST",
        body: { segment_ids: null, respect_user_edits: true },
      });
      A().trackJob(job);
    });
    document.getElementById("tr-add").onclick = () => addSegmentAfter(state.selectedSegmentId);
    document.getElementById("tr-find").oninput = (e) => { state.searchQuery = e.target.value; renderTranscription(el, state); };
    document.getElementById("tr-rplay")?.addEventListener("click", () => {
      const rs = parseFloat(document.getElementById("tr-rstart").value) || 0;
      const re = parseFloat(document.getElementById("tr-rend").value) || (rs + 5);
      A().seekVideo(rs);
      A().playAudioUrl(`/api/projects/${p.id}/audio/range-preview?start_sec=${rs}&end_sec=${re}`, `Range ${rs}s–${re}s`);
    });
    document.getElementById("tr-rgo")?.addEventListener("click", async (e) => {
      const rs = parseFloat(document.getElementById("tr-rstart").value) || 0;
      const re = parseFloat(document.getElementById("tr-rend").value) || (rs + 5);
      e.target.disabled = true;
      try {
        A().toast(`Re-transcribing ${rs}s–${re}s in High Accuracy mode...`, "info");
        const res = await A().api(`/api/projects/${p.id}/transcribe-range`, { method: "POST", body: { start_sec: rs, end_sec: re } });
        A().state.project = res.project;
        A().toast(`Updated ${res.added} segment(s) in range!`, "ok");
        W().refreshVisiblePanels(["transcription", "translation", "smart_inspector"]);
        A().drawStudioWaveform();
      } catch (err) { A().toast(err.message, "err"); }
      finally { e.target.disabled = false; }
    });
    const saveVadCfg = () => A().saveProjectConfig({
      vad_threshold: parseFloat(document.getElementById("tr-vad-th")?.value) || 0.20,
      vad_min_speech_ms: parseInt(document.getElementById("tr-vad-ms")?.value, 10) || 80,
      vad_speech_pad_ms: parseInt(document.getElementById("tr-vad-pad")?.value, 10) || 340,
      vad_low_volume_boost: document.getElementById("tr-vad-boost")?.checked ?? true,
    });
    ["tr-vad-th", "tr-vad-ms", "tr-vad-pad", "tr-vad-boost"].forEach((id) => {
      document.getElementById(id)?.addEventListener("change", saveVadCfg);
    });
    document.getElementById("tr-rep-go")?.addEventListener("click", async () => {
      const f = document.getElementById("tr-find").value;
      const r = document.getElementById("tr-rep-txt").value;
      state.replaceQuery = r;
      if (!f) return;
      A().pushUndo();
      p.segments.forEach((s) => {
        if (s.original_text.includes(f)) { s.original_text = s.original_text.split(f).join(r); s.user_edited_orig = true; }
      });
      await A().saveSegmentsImmediate();
      renderTranscription(el, state);
      A().toast(`Replaced "${f}" → "${r}"`, "ok");
    });

    bindResizableScriptColumns(el);

    el.querySelectorAll(".script-row[data-seg-id]").forEach((row) => {
      const id = parseInt(row.dataset.segId, 10);
      const seg = p.segments.find((s) => s.id === id);
      if (!seg) return;
      row.onclick = (e) => {
        if (!e.target.closest("button,select,input,textarea,.col-split-handle,details,summary")) {
          A().setSelectionContext("segment", id, false);
          A().seekVideo(seg.start);
          el.querySelectorAll(".script-row").forEach((r) => r.classList.toggle("selected", parseInt(r.dataset.segId, 10) === id));
        }
      };
      row.oncontextmenu = (e) => { e.preventDefault(); state.selectedSegmentId = id; A().showSegmentContextMenu(e.clientX, e.clientY, id); };
      row.querySelectorAll("[data-tf]").forEach((inp) => {
        inp.onchange = () => {
          A().pushUndo();
          const f = inp.dataset.tf;
          if (f === "start" || f === "end") seg[f] = Math.max(0, parseFloat(inp.value) || 0);
          else if (f === "original_text") { seg.original_text = inp.value; seg.user_edited_orig = true; }
          else if (f === "translated_text") { seg.translated_text = inp.value; seg.user_edited_trans = true; }
          A().scheduleAutosave();
          W().refreshVisiblePanels(["smart_inspector"]);
        };
      });
      row.querySelector(".seg-spk-dd").onchange = (e) => { A().pushUndo(); seg.speaker_id = e.target.value; A().scheduleAutosave(); A().drawStudioWaveform(); };
      row.querySelector("[data-ra='play']").onclick = () => { A().seekVideo(seg.start); A().playAudioUrl(`/api/projects/${p.id}/segments/${id}/orig-audio`, `Original #${id}`); };
      row.querySelector("[data-ra='dub']")?.addEventListener("click", () => A().playAudioUrl(`/api/projects/${p.id}/segments/${id}/voice-audio`, `Dub #${id}`));
      row.querySelector("[data-ra='verify']")?.addEventListener("click", async () => {
        try {
          const res = await A().api(`/api/projects/${p.id}/segments/${id}/verify`, { method: "POST", body: {} });
          A().state.project = res.project;
          A().toast(`Segment #${id} ${res.segment.manually_verified ? "marked Verified ✓" : "unmarked"}`, "ok");
          renderTranscription(el, A().state);
        } catch (err) { A().toast(err.message, "err"); }
      });
      row.querySelector("[data-ra='retrans']").onclick = async (e) => {
        e.target.disabled = true;
        try {
          const res = await A().api(`/api/projects/${p.id}/segments/${id}/retranscribe`, { method: "POST" });
          A().state.project = res.project;
          A().toast(`Re-transcribed segment #${id} in High Accuracy mode (timestamps preserved)!`, "ok");
          W().refreshVisiblePanels(["transcription", "translation"]);
        } catch (err) { A().toast(err.message, "err"); }
        finally { e.target.disabled = false; }
      };
      row.querySelector("[data-ra='regen']").onclick = () => regenerateSingleSegment(id);
      row.querySelector("[data-ra='split']").onclick = () => splitSegment(id);
      row.querySelector("[data-ra='merge']")?.addEventListener("click", (e) => mergeSegments(id, parseInt(e.target.dataset.next, 10)));
      row.querySelector("[data-ra='del']").onclick = () => deleteSegment(id);
    });
  }

  // ========================================================================
  // PANEL 6: TRANSLATION EDITOR (RESIZABLE SIDE-BY-SIDE & BULK SCRIPT)
  // ========================================================================
  function renderTranslation(el, state) {
    const p = state.project;
    if (!p) { el.innerHTML = `<div class="muted" style="padding:18px;">Import and transcribe a video first.</div>`; return; }
    const isBulk = state.translationMode === "bulk";
    const spkColors = Object.fromEntries((p.speakers || []).map((s) => [s.speaker_id, s.color || "#6366f1"]));
    const origBulk = p.segments.map((s) => `${s.id}. [${s.start.toFixed(2)}s - ${s.end.toFixed(2)}s] ${s.original_text}`).join("\n");
    const transBulk = p.segments.map((s) => `${s.id}. ${s.translated_text}`).join("\n");
    const overflowSegIds = p.segments.filter((s) => s.autofit_status === "OVERFLOW").map((s) => s.id);

    document.documentElement.style.setProperty("--orig-col-pct", `${state.origColPct || 48}%`);

    el.innerHTML = `
      <div class="toolbar">
        <div class="toolbar-group" style="flex-wrap:wrap;gap:6px;">
          <select id="tl-tgt" class="compact-select">${langOptions(p.target_language, false)}</select>
          <select id="tl-sty" class="compact-select" title="Khmer / Dubbing Translation Style">${styleOptions(p.translation_style)}</select>
          <label class="small" title="Automatically pick the best Khmer translation style from video dialogue"><input type="checkbox" id="tl-autosty" ${p.auto_translation_style ? "checked" : ""} /> Auto Style</label>
          <select id="tl-numsty" class="compact-select" title="Khmer Number Localization Format (consistent project-wide)">
            <option value="khmer" ${(p.khmer_numeral_style || "khmer") === "khmer" ? "selected" : ""}>Numerals: ១ លាន (Khmer)</option>
            <option value="western" ${p.khmer_numeral_style === "western" ? "selected" : ""}>Numerals: 1 លាន (Western)</option>
          </select>
          <button class="btn btn-sm btn-primary" id="tl-all">🌐 Translate All</button>
          <button class="btn btn-sm" id="tl-verify-repair" title="Run automated Verify -> Repair -> 5-Level Fallback + Smart Khmer Dubbing Compression (never replaces good translations with worse ones)">🩺 Verify &amp; Repair</button>
          <button class="btn btn-sm" id="tl-quality" title="Open 12-Metric Quality Control Dashboard">🛡 Quality Panel</button>
          <button class="btn btn-sm" id="tl-sel" ${state.checkedSegIds.size ? "" : "disabled"}>✨ Selected (${state.checkedSegIds.size})</button>
          ${
            overflowSegIds.length > 0
              ? `<button class="btn btn-sm btn-warn" id="tl-fit-ov" title="Fit all ${overflowSegIds.length} overflowing line(s) to the exact video timeline using Timeline Lock">⚡ Fit Overflow (${overflowSegIds.length})</button>`
              : ""
          }
          <button class="btn btn-sm adv-only" id="tl-regen">🔄 Regenerate</button>
        </div>
        <div class="toolbar-group">
          <input type="text" id="tl-f" placeholder="Find..." value="${esc(state.searchQuery)}" style="width:115px;height:32px;" />
          <input type="text" id="tl-r" placeholder="Replace..." value="${esc(state.replaceQuery)}" style="width:115px;height:32px;" />
          <button class="btn btn-sm" id="tl-rep">Replace</button>
          <button class="btn btn-sm ${!isBulk ? "btn-primary" : ""}" id="tl-m-side">Side-by-Side</button>
          <button class="btn btn-sm ${isBulk ? "btn-primary" : ""}" id="tl-m-bulk">Bulk Script</button>
        </div>
      </div>

      ${
        isBulk
          ? `<div class="grid-2"><textarea id="tl-bo" class="bulk-ta">${esc(origBulk)}</textarea><textarea id="tl-bt" class="bulk-ta">${esc(transBulk)}</textarea></div>
             <button class="btn btn-sm btn-primary" id="tl-bsave" style="margin-top:10px;">💾 Apply Numbered Script</button>`
          : `<div class="script-list">
              ${p.segments.slice(0, state.segDisplayLimit).map((s) => {
                const col = spkColors[s.speaker_id] || "#6366f1";
                return `
                <div class="script-row ${state.selectedSegmentId === s.id ? "selected" : ""}" style="border-left-color:${esc(col)};" data-tl-row="${s.id}">
                  <div class="script-row-meta">
                    <div class="script-row-left">
                      <input type="checkbox" class="tl-ck" data-id="${s.id}" ${state.checkedSegIds.has(s.id) ? "checked" : ""} />
                      <strong>#${s.id}</strong>
                      <span class="small mono muted">${A().formatDuration(s.start, true)} → ${A().formatDuration(s.end, true)}</span>
                      <select class="compact-select tl-spk-sel" data-id="${s.id}" style="height:24px;font-size:11px;padding:0 6px;max-width:125px;" title="Change speaker">
                        ${(p.speakers || []).map((sp) => `<option value="${esc(sp.speaker_id)}" ${sp.speaker_id === s.speaker_id ? "selected" : ""}>${esc(sp.display_name || sp.speaker_id)}</option>`).join("") || `<option value="${esc(s.speaker_id)}">${esc(s.speaker_id)}</option>`}
                      </select>
                      <span class="tag ${s.confidence >= 0.72 ? "tag-ok" : s.confidence >= 0.50 ? "tag-warn" : "tag-err"}" title="ASR confidence">${Math.round((s.confidence || 0) * 100)}%</span>
                      ${s.emotion && s.emotion !== "neutral" ? `<span class="tag tag-accent" title="Detected emotion (${Math.round((s.emotion_confidence || 0.5) * 100)}%)">🎭 ${esc(s.emotion)}</span>` : ""}
                      ${s.voice_duration ? `<span class="tag mono" title="Raw TTS -> Adjusted audio duration">${Number(s.voice_duration).toFixed(1)}s${s.autofit_adjusted_duration && Math.abs(s.autofit_adjusted_duration - s.voice_duration) > 0.05 ? ` → ${Number(s.autofit_adjusted_duration).toFixed(1)}s` : ""}</span>` : ""}
                      ${s.language_warning ? `<span class="tag tag-err" title="${esc(s.language_warning)}">⚠ Lang?</span>` : ""}
                      ${s.duplicate_transcript_warning ? `<span class="tag tag-warn" title="Duplicate transcript detected">⚠ Dup ASR</span>` : ""}
                      ${s.user_edited_trans ? `<span class="tag tag-ok">🔒 Edited</span>` : ""}
                      ${s.translation_approved ? `<span class="tag tag-ok" title="Approved by reviewer">✓ Approved</span>` : ""}
                      ${(s.translation_qa_warnings || []).length ? `<span class="tag tag-warn" title="${esc((s.translation_qa_warnings || []).join(" | "))}">⚠ QA ${s.translation_qa_score ?? 100}% (${s.translation_qa_warnings.length})</span>` : (s.translated_text ? `<span class="tag tag-ok" title="Passed 9-point Translation QA">QA ${s.translation_qa_score ?? 100}%</span>` : "")}
                      ${s.duplicate_suspect ? `<span class="tag tag-warn" title="Adjacent identical line — flagged for review (never auto-deleted)">⚠ Dup?</span>` : ""}
                      ${
                        s.autofit_status === "MATCHED"
                          ? `<span class="tag tag-ok" title="Fits cleanly inside available dialogue window (${s.autofit_available_sec || 0}s)">✓ MATCHED</span>`
                          : s.autofit_status === "AUTO-FITTED"
                          ? `<span class="tag tag-accent" title="Auto-fitted at ${(s.autofit_applied_speed || 1).toFixed(2)}x (${s.autofit_adjusted_duration || 0}s / ${s.autofit_available_sec || 0}s)">⏱ AUTO-FITTED ${(s.autofit_applied_speed || 1).toFixed(2)}x</span>`
                          : s.autofit_status === "OVERFLOW"
                          ? `<span class="tag tag-err" title="Needs +${(s.autofit_overflow_sec || 0).toFixed(2)}s beyond available window (${s.autofit_available_sec || 0}s)">⚠ OVERFLOW +${(s.autofit_overflow_sec || 0).toFixed(1)}s</span>`
                          : s.autofit_status === "NEEDS REVIEW"
                          ? `<span class="tag tag-warn" title="Missing audio or text edited since last generation">⚠ NEEDS REVIEW</span>`
                          : s.sync_overflow
                          ? `<span class="tag tag-warn" title="Longer than original slot">⚠ Sync</span>`
                          : ""
                      }
                    </div>
                    <div class="script-row-actions">
                      <button class="btn btn-xs" data-tla="play" data-id="${s.id}">▶ Orig</button>
                      ${s.voice_audio_path || s.autofit_audio_path ? `<button class="btn btn-xs btn-primary" data-tla="afprev" data-id="${s.id}" title="Preview Adjusted Khmer Voice">🔊 Adjusted</button>` : ""}
                      <button class="btn btn-xs" data-tla="candprev" data-id="${s.id}" title="Generate &amp; preview NEW candidate voice before replacing current audio (Keep / Replace / Restore Previous)">🎧 Preview New</button>
                      ${s.autofit_status === "OVERFLOW" ? `<button class="btn btn-xs btn-warn" data-tla="shorten" data-id="${s.id}" title="Suggest shorter spoken wording (requires your approval)">✨ Shorten</button><button class="btn btn-xs" data-tla="fitone" data-id="${s.id}" title="Fit this line to its timeline window using Timeline Lock">🎯 Fit</button>` : ""}
                      <button class="btn btn-xs" data-tla="reproc" data-id="${s.id}" title="Reprocess this segment (re-translate + voice + timeline fit)">♻</button>
                      <button class="btn btn-xs" data-tla="regen" data-id="${s.id}" title="Regenerate & auto-fit voice for this line">🔄 Voice</button>
                    </div>
                  </div>
                  <div class="script-cols-wrap">
                    <div class="orig-box">${esc(s.original_text)}</div>
                    <div class="col-split-handle" title="Drag to resize column split"></div>
                    <textarea class="script-ta" data-tli="${s.id}" rows="2" placeholder="Translated text...">${esc(s.translated_text)}</textarea>
                  </div>
                  ${
                    s.translated_text
                      ? `<details style="margin-top:5px;">
                           <summary class="small muted" style="cursor:pointer;">🔎 Khmer Review, Alternative &amp; QA${(s.translation_qa_warnings || []).length ? ` (${s.translation_qa_warnings.length} warning)` : ""}${(s.translation_history || []).length ? ` · ${s.translation_history.length} prev` : ""}</summary>
                           <div style="margin-top:6px;padding:7px 9px;background:var(--bg-subtle,rgba(255,255,255,0.03));border-radius:6px;border:1px solid var(--border);display:grid;gap:5px;">
                             ${s.literal_translation ? `<div class="small"><span class="muted">Literal ref:</span> ${esc(s.literal_translation)}</div>` : ""}
                             ${s.shortened_dubbing_translation ? `<div class="small" style="padding:5px 7px;border-radius:5px;background:rgba(99,102,241,0.08);border:1px solid rgba(99,102,241,0.22);">
                               <span class="muted">Shortened Dubbing (${s.est_full_speech_sec || 0}s → <strong>${s.est_short_speech_sec || 0}s</strong>):</span>
                               <strong>${esc(s.shortened_dubbing_translation)}</strong>
                               <label style="margin-left:8px;cursor:pointer;"><input type="checkbox" data-tldub-short="${s.id}" ${s.use_shortened_for_dub ? "checked" : ""} /> Use Short for Dub</label>
                             </div>` : ""}
                             ${s.alternative_translation ? `<div class="small"><span class="muted">Alternative Khmer:</span> <strong>${esc(s.alternative_translation)}</strong> <button class="btn btn-xs" data-tlrev="use_alternative" data-id="${s.id}" style="margin-left:6px;">Use Alternative</button></div>` : ""}
                             ${(s.translation_qa_warnings || []).length ? `<div class="small" style="color:var(--warn);">⚠ ${(s.translation_qa_warnings || []).map((w) => esc(w)).join(" · ")}</div>` : `<div class="small" style="color:var(--ok);">✓ Passed 9-point Khmer QA (meaning, numbers, grammar, pronouns, pacing)</div>`}
                             <div class="toolbar-group" style="gap:5px;margin-top:2px;">
                               <button class="btn btn-xs btn-primary" data-tlrev="approve" data-id="${s.id}">✓ Approve</button>
                               <button class="btn btn-xs" data-tlrev="compress_khmer" data-id="${s.id}" title="Generate concise Khmer dubbing version without altering original transcript">✂ Compress for Dub</button>
                               <button class="btn btn-xs" data-tlrev="regenerate" data-id="${s.id}">🔄 Regenerate</button>
                               ${(s.translation_history || []).length ? `<button class="btn btn-xs" data-tlrev="restore_previous" data-id="${s.id}">↩ Restore Previous</button>` : ""}
                             </div>
                           </div>
                         </details>`
                      : ""
                  }
                </div>`;
              }).join("")}
            </div>`
      }
    `;

    const saveKhmerOpts = () => A().saveProjectConfig({
      auto_translation_style: document.getElementById("tl-autosty")?.checked ?? false,
      khmer_numeral_style: document.getElementById("tl-numsty")?.value || "khmer",
    });
    document.getElementById("tl-autosty")?.addEventListener("change", saveKhmerOpts);
    document.getElementById("tl-numsty")?.addEventListener("change", saveKhmerOpts);

    const runTr = async (force, onlySel) => {
      await saveKhmerOpts();
      const job = await A().api(`/api/projects/${p.id}/translate`, {
        method: "POST",
        body: {
          target_language: document.getElementById("tl-tgt").value,
          translation_style: document.getElementById("tl-sty").value,
          force_overwrite_edited: force,
          segment_ids: onlySel ? Array.from(state.checkedSegIds) : null,
        },
      });
      A().trackJob(job);
    };
    document.getElementById("tl-all").onclick = () => runTr(false, false);
    document.getElementById("tl-verify-repair")?.addEventListener("click", async (e) => {
      e.target.disabled = true;
      A().toast("Running Translation Verify -> Repair -> 5-Level Fallback & Khmer Compression...", "info");
      try {
        const res = await A().api(`/api/projects/${p.id}/translation/verify-repair`, {
          method: "POST",
          body: { segment_ids: state.checkedSegIds.size ? Array.from(state.checkedSegIds) : null, auto_compress_khmer: true, respect_user_edits: true },
        });
        A().state.project = res.project;
        const r = res.report || {};
        A().toast(`Verified ${r.checked}: repaired ${r.repaired}, QA ${r.avg_score_before} → ${r.avg_score_after}, compressed ${r.compressed_count}, unresolved ${r.unresolved_ids?.length || 0}.`, r.unresolved_ids?.length ? "warn" : "ok");
        renderTranslation(el, A().state);
      } catch (err) { A().toast(err.message, "err"); }
      finally { e.target.disabled = false; }
    });
    document.getElementById("tl-quality")?.addEventListener("click", () => openQualityPanelModal());
    document.getElementById("tl-sel").onclick = () => runTr(true, true);
    document.getElementById("tl-fit-ov")?.addEventListener("click", async () => {
      try {
        await A().saveProjectConfig({ audio_mix: { ...p.audio_mix, autofit_preset: "timeline_lock", max_speed_factor: 2.20, sync_mode: "auto" } });
        const job = await A().api(`/api/projects/${p.id}/autofit/run`, {
          method: "POST",
          body: { preset: "timeline_lock", segment_ids: overflowSegIds, allow_gap_extension: true, allow_tts_regen: true },
        });
        A().trackJob(job);
      } catch (err) { A().toast(err.message, "err"); }
    });
    document.getElementById("tl-regen")?.addEventListener("click", () => { if (confirm("Overwrite all translations?")) runTr(true, false); });
    document.getElementById("tl-m-side").onclick = () => { state.translationMode = "side"; renderTranslation(el, state); };
    document.getElementById("tl-m-bulk").onclick = () => { state.translationMode = "bulk"; renderTranslation(el, state); };
    document.getElementById("tl-rep").onclick = async () => {
      const f = document.getElementById("tl-f").value, r = document.getElementById("tl-r").value;
      if (!f) return;
      A().pushUndo();
      p.segments.forEach((s) => { if (s.translated_text.includes(f)) { s.translated_text = s.translated_text.split(f).join(r); s.user_edited_trans = true; } });
      await A().saveSegmentsImmediate();
      renderTranslation(el, state);
    };

    if (isBulk) {
      document.getElementById("tl-bsave").onclick = async () => {
        A().pushUndo();
        A().state.project = await A().api(`/api/projects/${p.id}/bulk-script`, {
          method: "POST",
          body: { orig_text: document.getElementById("tl-bo").value, trans_text: document.getElementById("tl-bt").value },
        });
        A().toast("Applied numbered script edits!", "ok");
      };
    } else {
      bindResizableScriptColumns(el);
      el.querySelectorAll(".tl-ck").forEach((c) => {
        c.onchange = () => {
          const id = parseInt(c.dataset.id, 10);
          if (c.checked) state.checkedSegIds.add(id); else state.checkedSegIds.delete(id);
          const b = document.getElementById("tl-sel");
          if (b) { b.disabled = !state.checkedSegIds.size; b.textContent = `✨ Selected (${state.checkedSegIds.size})`; }
        };
      });
      el.querySelectorAll("[data-tli]").forEach((ta) => {
        ta.onchange = () => {
          const seg = p.segments.find((s) => s.id === parseInt(ta.dataset.tli, 10));
          if (!seg) return;
          A().pushUndo();
          seg.translated_text = ta.value;
          seg.user_edited_trans = true;
          A().scheduleAutosave();
        };
      });
      el.querySelectorAll("[data-tla='play']").forEach((b) => {
        b.onclick = () => {
          const id = parseInt(b.dataset.id, 10);
          const seg = p.segments.find((s) => s.id === id);
          if (seg) A().seekVideo(seg.start);
          A().playAudioUrl(`/api/projects/${p.id}/segments/${id}/orig-audio`, `Original #${id}`);
        };
      });
      el.querySelectorAll("[data-tla='afprev']").forEach((b) => {
        b.onclick = () => {
          const id = parseInt(b.dataset.id, 10);
          A().playAudioUrl(`/api/projects/${p.id}/segments/${id}/autofit-audio`, `Adjusted Voice #${id}`);
        };
      });
      el.querySelectorAll("[data-tla='candprev']").forEach((b) => {
        b.onclick = () => openCandidateVoiceModal(parseInt(b.dataset.id, 10));
      });
      el.querySelectorAll("[data-tldub-short]").forEach((cb) => {
        cb.onchange = async () => {
          const id = parseInt(cb.dataset.tldubShort, 10);
          try {
            const res = await A().api(`/api/projects/${p.id}/segments/${id}/toggle-shortened`, {
              method: "POST",
              body: { use_shortened_for_dub: cb.checked },
            });
            A().state.project = res.project;
            A().toast(`Segment #${id}: ${cb.checked ? "Using Shortened Dubbing text" : "Using Full Translation"} for voice generation.`, "ok");
          } catch (err) { A().toast(err.message, "err"); }
        };
      });
      el.querySelectorAll("[data-tlrev='compress_khmer']").forEach((b) => {
        b.onclick = async () => {
          const id = parseInt(b.dataset.id, 10);
          b.disabled = true;
          try {
            const res = await A().api(`/api/projects/${p.id}/segments/${id}/compress-khmer`, { method: "POST" });
            A().state.project = res.project;
            const c = res.compression || {};
            A().toast(`Compressed #${id}: ${c.est_full_sec}s → ${c.est_short_sec}s (avail ${c.available_sec}s).`, "ok");
            renderTranslation(el, A().state);
          } catch (err) { A().toast(err.message, "err"); b.disabled = false; }
        };
      });
      el.querySelectorAll("[data-tla='fitone']").forEach((b) => {
        b.onclick = async () => {
          const id = parseInt(b.dataset.id, 10);
          b.disabled = true;
          try {
            await A().saveProjectConfig({ audio_mix: { ...p.audio_mix, autofit_preset: "timeline_lock", max_speed_factor: 2.20, sync_mode: "auto" } });
            const job = await A().api(`/api/projects/${p.id}/autofit/run`, {
              method: "POST",
              body: { preset: "timeline_lock", segment_ids: [id], allow_gap_extension: true, allow_tts_regen: true },
            });
            A().trackJob(job);
          } catch (err) { A().toast(err.message, "err"); }
          finally { b.disabled = false; }
        };
      });
      el.querySelectorAll("[data-tla='shorten']").forEach((b) => {
        b.onclick = async () => {
          const id = parseInt(b.dataset.id, 10);
          b.disabled = true;
          try {
            const res = await A().api(`/api/projects/${p.id}/segments/${id}/suggest-rewrite`, { method: "POST" });
            const modal = document.createElement("div");
            modal.className = "modal-backdrop";
            modal.innerHTML = `
              <div class="modal-card" style="max-width:600px;">
                <div class="section-heading"><span>✨ Shorten Overflow Line #${id} (Approval Required)</span><button class="btn btn-xs btn-ghost" id="tlrw-x">✕</button></div>
                <div class="small muted" style="margin-bottom:8px;">
                  Available: <strong>${(res.available_sec || 0).toFixed(2)}s</strong> · Current audio: <strong style="color:var(--err);">${(res.actual_dur_sec || 0).toFixed(2)}s</strong> · Method: ${esc(res.method || "")}
                </div>
                <div class="field"><label>Current Translation</label><textarea rows="2" readonly style="opacity:0.75;">${esc(res.current_text || "")}</textarea></div>
                <div class="field"><label>Proposed Shorter Translation (Editable)</label><textarea id="tlrw-new" rows="3">${esc(res.suggestion || res.current_text || "")}</textarea></div>
                <div class="toolbar" style="margin-top:10px;">
                  <button class="btn btn-sm" id="tlrw-cancel">Cancel</button>
                  <button class="btn btn-sm btn-primary" id="tlrw-ok">✓ Approve, Re-Voice &amp; Fit</button>
                </div>
              </div>`;
            document.body.appendChild(modal);
            const close = () => modal.remove();
            modal.querySelector("#tlrw-x").onclick = close;
            modal.querySelector("#tlrw-cancel").onclick = close;
            modal.querySelector("#tlrw-ok").onclick = async (ev) => {
              const txt = modal.querySelector("#tlrw-new").value.trim();
              if (!txt) return;
              ev.target.disabled = true;
              try {
                const up = await A().api(`/api/projects/${p.id}/segments/${id}/approve-rewrite`, { method: "POST", body: { rewritten_text: txt } });
                A().state.project = up.project;
                close();
                await regenerateSingleSegment(id);
                renderTranslation(el, A().state);
              } catch (e2) { A().toast(e2.message, "err"); ev.target.disabled = false; }
            };
          } catch (err) { A().toast(err.message, "err"); }
          finally { b.disabled = false; }
        };
      });
      el.querySelectorAll(".tl-spk-sel").forEach((sel) => {
        sel.onchange = async () => {
          const id = parseInt(sel.dataset.id, 10);
          const seg = p.segments.find((x) => x.id === id);
          if (!seg) return;
          A().pushUndo();
          seg.speaker_id = sel.value;
          seg.manual_speaker_override = true;
          await A().saveSegmentsImmediate();
          A().toast(`Segment #${id} reassigned to ${sel.value}`, "ok");
        };
      });
      el.querySelectorAll("[data-tlrev]").forEach((b) => {
        b.onclick = async () => {
          const id = parseInt(b.dataset.id, 10);
          const action = b.dataset.tlrev;
          b.disabled = true;
          try {
            const res = await A().api(`/api/projects/${p.id}/segments/${id}/translation-review`, {
              method: "POST",
              body: { action },
            });
            A().state.project = res.project;
            A().toast(`Segment #${id}: ${action.replace("_", " ")} applied (QA ${res.qa?.score ?? 100}%).`, "ok");
            renderTranslation(el, A().state);
          } catch (err) { A().toast(err.message, "err"); }
          finally { b.disabled = false; }
        };
      });
      el.querySelectorAll("[data-tla='reproc']").forEach((b) => {
        b.onclick = async () => {
          const id = parseInt(b.dataset.id, 10);
          b.disabled = true;
          try {
            const res = await A().api(`/api/projects/${p.id}/segments/${id}/reprocess`, {
              method: "POST",
              body: { re_translate: true, re_voice: true, force_overwrite_edited: false },
            });
            A().state.project = res.project;
            A().toast(`Segment #${id} reprocessed & synced!`, "ok");
            renderTranslation(el, A().state);
          } catch (err) { A().toast(err.message, "err"); }
          finally { b.disabled = false; }
        };
      });
      el.querySelectorAll("[data-tla='regen']").forEach((b) => { b.onclick = () => regenerateSingleSegment(parseInt(b.dataset.id, 10)); });
      el.querySelectorAll("[data-tl-row]").forEach((row) => {
        row.onclick = (e) => {
          if (!e.target.closest("button,input,textarea,.col-split-handle")) {
            A().setSelectionContext("segment", parseInt(row.dataset.tlRow, 10), false);
          }
        };
      });
    }
  }

  // ========================================================================
  // PANEL 8: PRO 4-TRACK AUDIO MIXER & 3-STEM SEPARATION QUALITY CHECK
  // ========================================================================
  function renderAudioEditor(el, state) {
    const p = state.project;
    if (!p) { el.innerHTML = `<div class="muted" style="padding:18px;">Import a video to separate &amp; mix audio tracks.</div>`; return; }
    const m = p.audio_mix;
    const rep = p.separation_report || {};
    const tracksRep = rep.tracks || {};
    const stats = state.lastMixStats;

    const dlgMode = (m.original_dialogue_mode || "removed").toLowerCase();

    el.innerHTML = `
      <!-- Top Mixer Control Bar: Auto/Manual Mix, Original Dialogue Mode, Master Volume, Peak/Clip Meter & A/B Compare -->
      <div class="toolbar" style="margin-bottom:10px;">
        <div class="toolbar-group">
          <select id="ae-mmode" class="compact-select" title="Smart Auto Mixing vs Manual">
            <option value="auto" ${(m.mixing_mode || "auto") === "auto" ? "selected" : ""}>✨ Smart Auto Mix</option>
            <option value="manual" ${m.mixing_mode === "manual" ? "selected" : ""}>🎛 Manual Mix</option>
          </select>
          <select id="ae-dlg-mode" class="compact-select" title="Choose whether original dialogue is cleanly removed or kept softly in the background">
            <option value="removed" ${dlgMode === "removed" ? "selected" : ""}>🔇 Mode A: Original Voice Removed</option>
            <option value="background" ${dlgMode === "background" ? "selected" : ""}>🔉 Mode B: Original Voice Background</option>
          </select>
          <span class="small muted">Master:</span>
          <input type="range" id="ae-master" min="0" max="1.8" step="0.05" value="${m.master_volume ?? 1.0}" style="width:90px;" />
          <span class="small mono" id="ae-master-lbl">${Math.round((m.master_volume ?? 1.0) * 100)}%</span>
          ${
            stats
              ? `<span class="tag ${stats.clipping_detected ? "tag-err" : "tag-ok"}" title="Peak ${stats.peak_db} dBFS · RMS ${stats.rms_db} dBFS">
                   ${stats.clipping_detected ? `⚠ CLIP (${stats.raw_peak_db}dB)` : `Peak ${stats.peak_db}dB · Clean`}
                 </span>`
              : `<span class="tag">Peak Meter Ready</span>`
          }
        </div>
        <div class="toolbar-group">
          <span class="tag ${rep.method === "hdemucs_neural" ? "tag-ok" : "tag-warn"}" title="Current 3-Stem Separation Engine">${rep.method === "hdemucs_neural" ? "🧠 HDemucs Neural" : rep.method ? `⚡ ${esc(rep.method)}` : "Stems Not Separated"}</span>
          <button class="btn btn-sm" id="ae-qc" title="Run pre-export Audio Quality Control report">🩺 Audio QC</button>
          <button class="btn btn-sm" id="ae-quick-sep" title="Separate Original Dialogue, Background Music & SFX cleanly using HDemucs Neural GPU">🎛 Separate Stems</button>
          <button class="btn btn-sm" id="ae-ab-orig" title="Play untouched Original video audio">▶ A: Original</button>
          <button class="btn btn-sm btn-primary" id="ae-prev" title="Preview 20s Dubbed Mix from current video playhead">🎧 B: Dubbed Mix</button>
          <button class="btn btn-sm" id="ae-save">💾 Save</button>
        </div>
      </div>

      <!-- 4 Dedicated Pro Tracks (Enable / Mute / Solo / Volume / Stem Preview / Export) -->
      <div class="grid-2" style="margin-bottom:10px;">
        <!-- Track 1: Original Dialogue -->
        <div class="studio-card" style="margin-bottom:0;">
          <div class="section-heading">
            <label><input type="checkbox" id="ae-voc" ${m.original_vocals_enabled ? "checked" : ""} /> 1. Original Dialogue</label>
            <div class="toolbar-group" style="gap:4px;">
              <button class="btn btn-xs ${m.original_vocals_muted ? "btn-danger" : ""}" data-mute="original_vocals" title="Mute">M</button>
              <button class="btn btn-xs ${m.solo_track === "original_vocals" ? "btn-warn" : ""}" data-solo="original_vocals" title="Solo">S</button>
              <span class="tag">${esc(tracksRep.vocals?.status || "Ready")}</span>
            </div>
          </div>
          <div class="input-row" style="margin-bottom:8px;">
            <input type="range" id="ae-voc-v" min="0" max="1.5" step="0.05" value="${m.original_vocals_volume}" />
            <span class="small mono" style="width:42px;">${Math.round((m.original_vocals_volume || 0) * 100)}%</span>
          </div>
          <div class="toolbar" style="margin:0;">
            <label class="small"><input type="checkbox" id="ae-voc-dn" ${m.original_voice_denoise ? "checked" : ""} /> Denoise</label>
            <div class="toolbar-group" style="gap:4px;">
              <button class="btn btn-xs" data-sprev="vocals">▶ Preview</button>
              <a class="btn btn-xs" href="/api/projects/${esc(p.id)}/audio/stems/vocals/download" download>⬇ WAV</a>
            </div>
          </div>
        </div>

        <!-- Track 2: Translated Voice -->
        <div class="studio-card" style="margin-bottom:0;">
          <div class="section-heading">
            <label><input type="checkbox" id="ae-dub" ${m.dub_voice_enabled ? "checked" : ""} /> 2. Translated AI Voice</label>
            <div class="toolbar-group" style="gap:4px;">
              <button class="btn btn-xs ${m.dub_voice_muted ? "btn-danger" : ""}" data-mute="dub_voice" title="Mute">M</button>
              <button class="btn btn-xs ${m.solo_track === "dub_voice" ? "btn-warn" : ""}" data-solo="dub_voice" title="Solo">S</button>
              <span class="tag tag-accent">${p.default_tts_engine === "voxcpm2" ? "VoxCPM2" : "Standard TTS"}</span>
            </div>
          </div>
          <div class="input-row" style="margin-bottom:8px;">
            <input type="range" id="ae-dub-v" min="0" max="2.0" step="0.05" value="${m.dub_voice_volume}" />
            <span class="small mono" style="width:42px;">${Math.round((m.dub_voice_volume || 0) * 100)}%</span>
          </div>
          <div class="toolbar-group" style="gap:10px;flex-wrap:wrap;">
            <label class="small"><input type="checkbox" id="ae-duck" ${m.auto_duck_background !== false ? "checked" : ""} /> Auto-Duck BGM &amp; SFX</label>
            <label class="small"><input type="checkbox" id="ae-norm" ${m.normalize_dub_loudness !== false ? "checked" : ""} /> Normalize Loudness</label>
            <label class="small" title="Disable auto-ducking and hold exact manual track levels"><input type="checkbox" id="ae-duck-man" ${m.duck_manual_override ? "checked" : ""} /> Manual Override</label>
          </div>
          <details style="margin-top:6px;">
            <summary class="small muted" style="cursor:pointer;">🎚 Ducking Envelope (BGM ${Math.round((m.duck_strength ?? 0.45) * 100)}% · SFX ${Math.round((m.duck_sfx_strength ?? 0.25) * 100)}% · ${m.duck_attack_ms ?? 120}ms / ${m.duck_release_ms ?? 340}ms)</summary>
            <div class="grid-2" style="gap:6px;margin-top:6px;">
              <label class="small">BGM Duck % <input type="range" id="ae-duck-bgm" min="0" max="0.90" step="0.05" value="${m.duck_strength ?? 0.45}" /><span class="mono">${Math.round((m.duck_strength ?? 0.45) * 100)}%</span></label>
              <label class="small">SFX Duck % <input type="range" id="ae-duck-sfx" min="0" max="0.75" step="0.05" value="${m.duck_sfx_strength ?? 0.25}" /><span class="mono">${Math.round((m.duck_sfx_strength ?? 0.25) * 100)}%</span></label>
              <label class="small">Attack (ms) <input type="number" id="ae-duck-att" min="20" max="600" step="20" value="${m.duck_attack_ms ?? 120}" style="width:68px;height:26px;" /></label>
              <label class="small">Release (ms) <input type="number" id="ae-duck-rel" min="60" max="1500" step="20" value="${m.duck_release_ms ?? 340}" style="width:68px;height:26px;" /></label>
              <label class="small">Fade (ms) <input type="number" id="ae-duck-fade" min="40" max="800" step="20" value="${m.duck_fade_ms ?? 180}" style="width:68px;height:26px;" /></label>
            </div>
          </details>
        </div>

        <!-- Track 3: Background Music -->
        <div class="studio-card" style="margin-bottom:0;">
          <div class="section-heading">
            <label><input type="checkbox" id="ae-bgm" ${m.bgm_enabled ? "checked" : ""} /> 3. Background Music</label>
            <div class="toolbar-group" style="gap:4px;">
              <button class="btn btn-xs ${m.bgm_muted ? "btn-danger" : ""}" data-mute="bgm" title="Mute">M</button>
              <button class="btn btn-xs ${m.solo_track === "bgm" ? "btn-warn" : ""}" data-solo="bgm" title="Solo">S</button>
              <span class="tag">${esc(tracksRep.bgm?.status || "Harmonic")}</span>
            </div>
          </div>
          <div class="input-row" style="margin-bottom:8px;">
            <input type="range" id="ae-bgm-v" min="0" max="1.5" step="0.05" value="${m.bgm_volume}" />
            <span class="small mono" style="width:42px;">${Math.round((m.bgm_volume || 0) * 100)}%</span>
          </div>
          <div class="toolbar" style="margin:0;">
            <div class="toolbar-group" style="gap:6px;">
              <label class="small"><input type="checkbox" id="ae-bgm-loop" ${m.bgm_loop_enabled ? "checked" : ""} /> Loop</label>
              <span class="small muted">Fade:</span>
              <input type="number" step="0.5" min="0" id="ae-bgm-fi" value="${m.bgm_fade_in_sec || 0}" style="width:48px;height:26px;padding:2px 4px;" title="BGM Fade In (s)" />
              <input type="number" step="0.5" min="0" id="ae-bgm-fo" value="${m.bgm_fade_out_sec || 0}" style="width:48px;height:26px;padding:2px 4px;" title="BGM Fade Out (s)" />
            </div>
            <div class="toolbar-group" style="gap:4px;">
              <button class="btn btn-xs" data-sprev="bgm">▶ Preview</button>
              <a class="btn btn-xs" href="/api/projects/${esc(p.id)}/audio/stems/bgm/download" download>⬇ WAV</a>
            </div>
          </div>
        </div>

        <!-- Track 4: Sound Effects -->
        <div class="studio-card" style="margin-bottom:0;">
          <div class="section-heading">
            <label><input type="checkbox" id="ae-sfx" ${m.sfx_enabled ? "checked" : ""} /> 4. Sound Effects (SFX)</label>
            <div class="toolbar-group" style="gap:4px;">
              <button class="btn btn-xs ${m.sfx_muted ? "btn-danger" : ""}" data-mute="sfx" title="Mute">M</button>
              <button class="btn btn-xs ${m.solo_track === "sfx" ? "btn-warn" : ""}" data-solo="sfx" title="Solo">S</button>
              <span class="tag">${esc(tracksRep.sfx?.status || "Transient")}</span>
            </div>
          </div>
          <div class="input-row" style="margin-bottom:8px;">
            <input type="range" id="ae-sfx-v" min="0" max="1.5" step="0.05" value="${m.sfx_volume}" />
            <span class="small mono" style="width:42px;">${Math.round((m.sfx_volume || 0) * 100)}%</span>
          </div>
          <div class="toolbar" style="margin:0;">
            <label class="small"><input type="checkbox" id="ae-orig" ${m.original_audio_enabled ? "checked" : ""} /> Raw Full Original</label>
            <div class="toolbar-group" style="gap:4px;">
              <button class="btn btn-xs" data-sprev="sfx">▶ Preview</button>
              <a class="btn btn-xs" href="/api/projects/${esc(p.id)}/audio/stems/sfx/download" download>⬇ WAV</a>
            </div>
          </div>
        </div>

        <!-- Track 5: Ambient / Environmental Audio (Part 6) -->
        <div class="studio-card" style="margin-bottom:0;grid-column:1 / -1;">
          <div class="section-heading">
            <label><input type="checkbox" id="ae-amb" ${m.ambient_enabled !== false ? "checked" : ""} /> 5. Ambient / Environmental Audio</label>
            <div class="toolbar-group" style="gap:4px;">
              <button class="btn btn-xs ${m.ambient_muted ? "btn-danger" : ""}" data-mute="ambient" title="Mute">M</button>
              <button class="btn btn-xs ${m.solo_track === "ambient" ? "btn-warn" : ""}" data-solo="ambient" title="Solo">S</button>
              <span class="tag">${esc(tracksRep.ambient?.status || "Room Tone")}</span>
              <button class="btn btn-xs" data-sprev="ambient">▶ Preview</button>
              <a class="btn btn-xs" href="/api/projects/${esc(p.id)}/audio/stems/ambient/download" download>⬇ WAV</a>
            </div>
          </div>
          <div class="input-row" style="margin-bottom:0;">
            <input type="range" id="ae-amb-v" min="0" max="1.5" step="0.05" value="${m.ambient_volume ?? 0.45}" />
            <span class="small mono" style="width:42px;">${Math.round((m.ambient_volume ?? 0.45) * 100)}%</span>
          </div>
        </div>
      </div>

      <div id="ae-slot"></div>

      <!-- Khmer Auto-Fit Speech Duration & Timeline Preview Studio -->
      <details class="studio-card" style="padding:10px 13px;margin-top:10px;" open>
        <summary style="cursor:pointer;font-weight:700;font-size:13px;">
          ⏱ Auto-Fit Long Khmer Speech to Video Timing (${(m.autofit_preset || "timeline_lock") === "timeline_lock" ? "TIMELINE LOCK · Fit Video" : `${(m.autofit_preset || "maximum").toUpperCase()} · ≤${m.autofit_preset === "natural" ? "1.05x" : m.autofit_preset === "balanced" ? "1.10x" : "1.15x"}`})
        </summary>
        <div style="margin-top:10px;">
          <div class="toolbar" style="margin-bottom:8px;">
            <div class="toolbar-group" style="gap:6px;">
              <select id="af-preset" class="compact-select" title="Choose Timeline Lock to keep long Khmer videos locked to exact scene timestamps">
                <option value="timeline_lock" ${(m.autofit_preset || "timeline_lock") === "timeline_lock" ? "selected" : ""}>⚡ Timeline Lock (Fit Video · Recommended)</option>
                <option value="natural" ${m.autofit_preset === "natural" ? "selected" : ""}>Natural (Max 1.05x)</option>
                <option value="balanced" ${m.autofit_preset === "balanced" ? "selected" : ""}>Balanced (Max 1.10x)</option>
                <option value="maximum" ${m.autofit_preset === "maximum" ? "selected" : ""}>Maximum (Max 1.15x)</option>
              </select>
              <span class="small muted">Margin(ms):</span>
              <input type="number" id="af-margin" min="20" max="400" step="10" value="${m.autofit_safety_margin_ms ?? 80}" style="width:62px;height:30px;" title="Safety gap before next speaker (ms)" />
              <label class="small" title="Borrow safe silent gap before next dialogue"><input type="checkbox" id="af-gap" ${m.autofit_allow_gap_extension !== false ? "checked" : ""} /> Safe Gap</label>
              <label class="small" title="Regenerate with slightly faster native TTS rate before time stretching"><input type="checkbox" id="af-regen" ${m.autofit_allow_tts_regen !== false ? "checked" : ""} /> Native Rate Regen</label>
            </div>
            <div class="toolbar-group" style="gap:6px;">
              <button class="btn btn-sm btn-primary" id="af-run-all" title="Auto-fit all voiced segments into their dialogue timing windows">⚡ Auto-Fit All</button>
              <button class="btn btn-sm" id="af-run-sel" ${state.checkedSegIds.size ? "" : "disabled"} title="Auto-fit checked segments from Translation/Auto-Fit table">🎯 Auto-Fit Selected (${state.checkedSegIds.size})</button>
              <button class="btn btn-sm" id="af-reset-all" title="Restore original unmodified voice speed for all segments">↩ Reset Original Speed</button>
            </div>
          </div>

          <div id="af-summary-bar" class="toolbar-group" style="gap:6px;margin-bottom:8px;">
            <span class="small muted">Loading live duration &amp; timing window analysis...</span>
          </div>
          <div id="af-table-wrap" style="max-height:240px;overflow:auto;"></div>
        </div>
      </details>

      <!-- Expandable Audio Separation, Quality Check & Sync Settings -->
      <details class="studio-card" style="padding:10px 13px;margin-top:10px;">
        <summary style="cursor:pointer;font-weight:700;font-size:13px;">🎛 Audio Separation Quality Check &amp; Sync Settings ${rep.method ? `(${esc(rep.method)})` : ""}</summary>
        <div style="margin-top:10px;">
          <div class="toolbar" style="margin-bottom:8px;">
            <div class="toolbar-group">
              <select id="ae-sep-model" class="compact-select">
                <option value="auto" ${(m.separation_model || "auto") === "auto" ? "selected" : ""}>Auto (Best Available)</option>
                <option value="spectral_hpss" ${m.separation_model === "spectral_hpss" ? "selected" : ""}>Spectral Vocal-Mask + HPSS (Fast Offline)</option>
                <option value="hdemucs_neural" ${m.separation_model === "hdemucs_neural" ? "selected" : ""}>HDemucs Neural 4-Stem (High Quality GPU)</option>
              </select>
              <button class="btn btn-sm btn-primary" id="ae-run-sep">🎛 Separate / Retry Stems</button>
            </div>
            <div class="toolbar-group">
              <select id="ae-sync" class="compact-select"><option value="auto" ${m.sync_mode === "auto" ? "selected" : ""}>Sync: Auto Formant-Safe</option><option value="manual" ${m.sync_mode === "manual" ? "selected" : ""}>Sync: Manual</option><option value="none" ${m.sync_mode === "none" ? "selected" : ""}>Sync: Off</option></select>
              <input type="number" step="0.05" min="1.05" max="2.40" id="ae-mxs" value="${m.max_speed_factor}" style="width:65px;height:30px;" title="Max Auto Speed" />
              <input type="number" step="50" id="ae-off" value="${m.global_offset_ms}" style="width:72px;height:30px;" title="Global Offset (ms)" />
              <input type="number" step="0.2" min="0" id="ae-fi" value="${m.fade_in_sec}" style="width:55px;height:30px;" title="Master Fade In (s)" />
              <input type="number" step="0.2" min="0" id="ae-fo" value="${m.fade_out_sec}" style="width:55px;height:30px;" title="Master Fade Out (s)" />
              <input type="hidden" id="ae-orig-v" value="${m.original_audio_volume}" />
            </div>
          </div>

          <div class="studio-card" style="margin:0 0 10px;padding:8px 10px;">
            <div class="small" style="font-weight:700;margin-bottom:6px;">🎛 V3 Pro Audio Mastering (3-Band Parametric EQ &amp; Dynamic Compressor)</div>
            <div class="toolbar-group small" style="gap:10px;flex-wrap:wrap;margin-bottom:6px;">
              <label><input type="checkbox" id="ae-eq-en" ${m.eq_enabled ? "checked" : ""} /> <strong>3-Band EQ</strong></label>
              <label>HPF(Hz) <input type="number" min="0" max="250" step="10" id="ae-eq-hp" value="${m.eq_highpass_hz ?? 80}" style="width:56px;height:24px;" /></label>
              <label>Low(dB) <input type="number" min="-12" max="12" step="0.5" id="ae-eq-lo" value="${m.eq_low_db ?? 0}" style="width:54px;height:24px;" /></label>
              <label>Vocal Mid(dB) <input type="number" min="-12" max="12" step="0.5" id="ae-eq-md" value="${m.eq_mid_db ?? 0}" style="width:54px;height:24px;" /></label>
              <label>High(dB) <input type="number" min="-12" max="12" step="0.5" id="ae-eq-hi" value="${m.eq_high_db ?? 0}" style="width:54px;height:24px;" /></label>
            </div>
            <div class="toolbar-group small" style="gap:10px;flex-wrap:wrap;">
              <label><input type="checkbox" id="ae-cmp-en" ${m.compressor_enabled ? "checked" : ""} /> <strong>Broadcast Compressor</strong></label>
              <label>Thresh(dB) <input type="number" min="-40" max="-2" step="1" id="ae-cmp-th" value="${m.compressor_threshold_db ?? -16}" style="width:56px;height:24px;" /></label>
              <label>Ratio <input type="number" min="1" max="10" step="0.5" id="ae-cmp-ra" value="${m.compressor_ratio ?? 3}" style="width:52px;height:24px;" /></label>
              <label>Makeup(dB) <input type="number" min="-4" max="12" step="0.5" id="ae-cmp-mk" value="${m.compressor_makeup_db ?? 2}" style="width:52px;height:24px;" /></label>
            </div>
          </div>

          ${
            rep.warnings?.length
              ? `<div class="compat-warning" style="margin-bottom:8px;"><strong>Separation Quality Notes:</strong> ${rep.warnings.map((w) => esc(w)).join(" · ")}</div>`
              : ""
          }
          ${
            Object.keys(tracksRep).length
              ? `<table class="seg-table">
                   <thead><tr><th>Stem</th><th>Status</th><th>Energy Share</th><th>RMS / Peak</th></tr></thead>
                   <tbody>
                     ${["original", "vocals", "bgm", "sfx"].filter((k) => tracksRep[k]).map((k) => {
                       const t = tracksRep[k];
                       return `<tr><td><strong>${esc(t.label)}</strong></td><td><span class="tag tag-accent">${esc(t.status)}</span></td><td>${t.share_pct}%</td><td class="mono small">${t.rms_db} dB / ${t.peak_db} dB</td></tr>`;
                     }).join("")}
                   </tbody>
                 </table>`
              : `<div class="small muted">Click <strong>🎛 Separate / Retry Stems</strong> to run 3-stem separation and inspect quality metrics.</div>`
          }
        </div>
      </details>
    `;

    const readMix = () => ({
      ...p.audio_mix,
      mixing_mode: document.getElementById("ae-mmode").value,
      original_dialogue_mode: document.getElementById("ae-dlg-mode").value,
      master_volume: parseFloat(document.getElementById("ae-master").value) || 1.0,
      original_audio_enabled: document.getElementById("ae-orig").checked,
      original_audio_volume: parseFloat(document.getElementById("ae-orig-v").value) || 0.0,
      original_vocals_enabled: document.getElementById("ae-dlg-mode").value === "background" ? true : document.getElementById("ae-voc").checked,
      original_vocals_volume: parseFloat(document.getElementById("ae-voc-v").value),
      original_voice_denoise: document.getElementById("ae-voc-dn").checked,
      bgm_enabled: document.getElementById("ae-bgm").checked,
      bgm_volume: parseFloat(document.getElementById("ae-bgm-v").value),
      bgm_loop_enabled: document.getElementById("ae-bgm-loop").checked,
      bgm_fade_in_sec: parseFloat(document.getElementById("ae-bgm-fi").value) || 0,
      bgm_fade_out_sec: parseFloat(document.getElementById("ae-bgm-fo").value) || 0,
      sfx_enabled: document.getElementById("ae-sfx").checked,
      sfx_volume: parseFloat(document.getElementById("ae-sfx-v").value),
      ambient_enabled: document.getElementById("ae-amb")?.checked ?? true,
      ambient_volume: parseFloat(document.getElementById("ae-amb-v")?.value ?? 0.45),
      dub_voice_enabled: document.getElementById("ae-dub").checked,
      dub_voice_volume: parseFloat(document.getElementById("ae-dub-v").value),
      auto_duck_background: document.getElementById("ae-duck").checked,
      duck_strength: parseFloat(document.getElementById("ae-duck-bgm")?.value ?? m.duck_strength ?? 0.45),
      duck_sfx_strength: parseFloat(document.getElementById("ae-duck-sfx")?.value ?? m.duck_sfx_strength ?? 0.25),
      duck_attack_ms: parseInt(document.getElementById("ae-duck-att")?.value ?? m.duck_attack_ms ?? 120, 10) || 120,
      duck_release_ms: parseInt(document.getElementById("ae-duck-rel")?.value ?? m.duck_release_ms ?? 340, 10) || 340,
      duck_fade_ms: parseInt(document.getElementById("ae-duck-fade")?.value ?? m.duck_fade_ms ?? 180, 10) || 180,
      duck_manual_override: document.getElementById("ae-duck-man")?.checked ?? false,
      normalize_dub_loudness: document.getElementById("ae-norm").checked,
      separation_model: document.getElementById("ae-sep-model").value,
      sync_mode: document.getElementById("ae-sync").value,
      max_speed_factor: parseFloat(document.getElementById("ae-mxs").value) || 1.22,
      global_offset_ms: parseInt(document.getElementById("ae-off").value, 10) || 0,
      fade_in_sec: parseFloat(document.getElementById("ae-fi").value) || 0,
      fade_out_sec: parseFloat(document.getElementById("ae-fo").value) || 0,
      eq_enabled: document.getElementById("ae-eq-en")?.checked ?? false,
      eq_highpass_hz: parseInt(document.getElementById("ae-eq-hp")?.value ?? 80, 10) || 80,
      eq_low_db: parseFloat(document.getElementById("ae-eq-lo")?.value ?? 0) || 0,
      eq_mid_db: parseFloat(document.getElementById("ae-eq-md")?.value ?? 0) || 0,
      eq_high_db: parseFloat(document.getElementById("ae-eq-hi")?.value ?? 0) || 0,
      compressor_enabled: document.getElementById("ae-cmp-en")?.checked ?? false,
      compressor_threshold_db: parseFloat(document.getElementById("ae-cmp-th")?.value ?? -16),
      compressor_ratio: parseFloat(document.getElementById("ae-cmp-ra")?.value ?? 3) || 3,
      compressor_makeup_db: parseFloat(document.getElementById("ae-cmp-mk")?.value ?? 2) || 0,
    });

    const bindRangeLabel = (inputId) => {
      const inp = document.getElementById(inputId);
      if (!inp) return;
      const lbl = inp.nextElementSibling;
      inp.oninput = () => {
        if (lbl) lbl.textContent = `${Math.round(parseFloat(inp.value || 0) * 100)}%`;
      };
      inp.onchange = () => A().saveProjectConfig({ audio_mix: readMix() });
    };
    ["ae-voc-v", "ae-dub-v", "ae-bgm-v", "ae-sfx-v", "ae-amb-v", "ae-duck-bgm", "ae-duck-sfx"].forEach(bindRangeLabel);

    const masterInp = document.getElementById("ae-master");
    masterInp.oninput = (e) => {
      document.getElementById("ae-master-lbl").textContent = `${Math.round(parseFloat(e.target.value) * 100)}%`;
    };
    masterInp.onchange = () => A().saveProjectConfig({ audio_mix: readMix() });

    // Auto-save track checkboxes & mode selects immediately so changes stay synced with Export & Preview!
    ["ae-mmode", "ae-voc", "ae-voc-dn", "ae-dub", "ae-duck", "ae-duck-man", "ae-duck-att", "ae-duck-rel", "ae-duck-fade", "ae-norm", "ae-bgm", "ae-bgm-loop", "ae-sfx", "ae-amb", "ae-orig", "ae-sep-model", "ae-sync", "ae-eq-en", "ae-eq-hp", "ae-eq-lo", "ae-eq-md", "ae-eq-hi", "ae-cmp-en", "ae-cmp-th", "ae-cmp-ra", "ae-cmp-mk"].forEach((id) => {
      const node = document.getElementById(id);
      if (node) node.onchange = () => A().saveProjectConfig({ audio_mix: readMix() });
    });
    document.getElementById("ae-dlg-mode").onchange = async (e) => {
      const next = readMix();
      next.original_dialogue_mode = e.target.value;
      if (e.target.value === "removed") {
        next.original_vocals_enabled = false;
        next.original_audio_enabled = false;
      } else {
        next.original_vocals_enabled = true;
        next.original_vocals_volume = Math.min(Math.max(next.original_vocals_volume || 0.15, 0.10), 0.22);
      }
      await A().saveProjectConfig({ audio_mix: next });
      renderAudioEditor(el, state);
    };
    document.getElementById("ae-qc").onclick = () => openAudioQcModal();

    el.querySelectorAll("[data-mute]").forEach((b) => {
      b.onclick = async () => {
        const key = `${b.dataset.mute}_muted`;
        const next = readMix();
        next[key] = !p.audio_mix[key];
        await A().saveProjectConfig({ audio_mix: next });
        renderAudioEditor(el, state);
      };
    });
    el.querySelectorAll("[data-solo]").forEach((b) => {
      b.onclick = async () => {
        const next = readMix();
        next.solo_track = p.audio_mix.solo_track === b.dataset.solo ? "" : b.dataset.solo;
        await A().saveProjectConfig({ audio_mix: next });
        renderAudioEditor(el, state);
      };
    });
    const runSepNow = async () => {
      const model = document.getElementById("ae-sep-model")?.value || p.audio_mix.separation_model || "auto";
      const job = await A().api(`/api/projects/${p.id}/audio/separate`, { method: "POST", body: { separation_model: model, force_recompute: true } });
      A().trackJob(job);
    };
    el.querySelectorAll("[data-sprev]").forEach((b) => {
      b.onclick = async () => {
        const stemsInfo = await A().api(`/api/projects/${p.id}/audio/stems`);
        const info = stemsInfo.stems?.[b.dataset.sprev];
        if (!info?.exists) {
          A().toast("Separating Original Dialogue, BGM & SFX stems now...", "info");
          await runSepNow();
          return;
        }
        // Always bust cache so re-separated stems play fresh immediately!
        A().playAudioUrl(`${info.audio_url}&_t=${Date.now()}`, `Stem: ${b.dataset.sprev.toUpperCase()}`);
      };
    });
    document.getElementById("ae-ab-orig").onclick = async () => {
      const stemsInfo = await A().api(`/api/projects/${p.id}/audio/stems`);
      if (stemsInfo.stems?.original?.exists) A().playAudioUrl(`${stemsInfo.stems.original.audio_url}&_t=${Date.now()}`, "A: Original Source Audio");
      else A().playAudioUrl(`/api/projects/${p.id}/audio/range-preview?start_sec=0&end_sec=20&_t=${Date.now()}`, "A: Original Source Audio");
    };
    document.getElementById("ae-quick-sep").onclick = runSepNow;
    document.getElementById("ae-run-sep").onclick = runSepNow;
    document.getElementById("ae-save").onclick = async () => { await A().saveProjectConfig({ audio_mix: readMix() }); A().toast("Audio mixer saved!", "ok"); };
    document.getElementById("ae-prev").onclick = async (e) => {
      e.target.disabled = true;
      try {
        await A().saveProjectConfig({ audio_mix: readMix() });
        const vid = document.getElementById("studio-video");
        const curT = vid && Number.isFinite(vid.currentTime) ? Math.max(0, Math.floor(vid.currentTime)) : 0;
        const dur = p.video?.duration || 20;
        const startSec = curT + 2 < dur ? curT : 0;
        const endSec = Math.min(dur, startSec + 20);
        const res = await A().api(`/api/projects/${p.id}/audio/preview-mix`, { method: "POST", body: { start_sec: startSec, end_sec: endSec } });
        state.lastMixStats = res.stats;
        renderAudioEditor(el, state);
        document.getElementById("ae-slot").innerHTML = `<div class="inline-player-wrap"><span class="small muted">Mix ${A().formatDuration(startSec)}–${A().formatDuration(endSec)}</span><audio controls autoplay src="${res.audio_url}&_t=${Date.now()}"></audio></div>`;
      } catch (err) { A().toast(err.message, "err"); }
      finally { e.target.disabled = false; }
    };

    // Wire Khmer Auto-Fit Speech Timing Controls & Live Timeline Preview Table
    const readAutofitOpts = () => ({
      preset: document.getElementById("af-preset")?.value || "timeline_lock",
      safety_margin_ms: parseInt(document.getElementById("af-margin")?.value, 10) || 80,
      allow_gap_extension: document.getElementById("af-gap")?.checked ?? true,
      allow_tts_regen: document.getElementById("af-regen")?.checked ?? true,
    });
    const syncAutofitSettings = async () => {
      const opts = readAutofitOpts();
      const maxMap = { timeline_lock: 2.20, natural: 1.05, balanced: 1.10, maximum: 1.15 };
      const newMax = maxMap[opts.preset] || 2.20;
      const mxsEl = document.getElementById("ae-mxs");
      if (mxsEl) mxsEl.value = String(newMax);
      await A().saveProjectConfig({
        audio_mix: {
          ...readMix(),
          autofit_preset: opts.preset,
          autofit_safety_margin_ms: opts.safety_margin_ms,
          autofit_allow_gap_extension: opts.allow_gap_extension,
          autofit_allow_tts_regen: opts.allow_tts_regen,
          max_speed_factor: newMax,
        },
      });
    };
    ["af-preset", "af-margin", "af-gap", "af-regen"].forEach((id) => {
      document.getElementById(id)?.addEventListener("change", () => syncAutofitSettings().then(loadAutofitTable));
    });

    const runAutoFit = async (segIds = null) => {
      await syncAutofitSettings();
      const opts = readAutofitOpts();
      const job = await A().api(`/api/projects/${p.id}/autofit/run`, {
        method: "POST",
        body: { ...opts, segment_ids: segIds },
      });
      A().trackJob(job, () => loadAutofitTable());
    };
    document.getElementById("af-run-all")?.addEventListener("click", () => runAutoFit(null));
    document.getElementById("af-run-sel")?.addEventListener("click", () => runAutoFit(Array.from(state.checkedSegIds)));
    document.getElementById("af-reset-all")?.addEventListener("click", async () => {
      if (!confirm("Reset all segments back to their original unmodified TTS speed?")) return;
      const res = await A().api(`/api/projects/${p.id}/autofit/reset`, { method: "POST", body: { segment_ids: null } });
      A().state.project = res.project;
      A().toast(`Reset ${res.report.reset_count} segment(s) to original speed.`, "ok");
      renderAudioEditor(el, state);
    });

    async function loadAutofitTable() {
      const bar = document.getElementById("af-summary-bar");
      const wrap = document.getElementById("af-table-wrap");
      if (!bar || !wrap) return;
      try {
        const rep = await A().api(`/api/projects/${p.id}/autofit/status`);
        const c = rep.counts || {};
        bar.innerHTML = `
          <span class="tag tag-ok">✓ MATCHED: ${c["MATCHED"] || 0}</span>
          <span class="tag tag-accent">⏱ AUTO-FITTED: ${c["AUTO-FITTED"] || 0}</span>
          <span class="tag ${(c["OVERFLOW"] || 0) > 0 ? "tag-err" : "tag-ok"}">⚠ OVERFLOW: ${c["OVERFLOW"] || 0}</span>
          <span class="tag ${(c["NEEDS REVIEW"] || 0) > 0 ? "tag-warn" : ""}">📝 NEEDS REVIEW: ${c["NEEDS REVIEW"] || 0}</span>
        `;
        const rows = (rep.segments || []).slice(0, 80);
        if (!rows.length) {
          wrap.innerHTML = `<div class="small muted">Generate voices first to inspect Auto-Fit durations &amp; timing windows.</div>`;
          return;
        }
        const badgeCls = (st) => st === "MATCHED" ? "tag-ok" : st === "AUTO-FITTED" ? "tag-accent" : st === "OVERFLOW" ? "tag-err" : "tag-warn";
        wrap.innerHTML = `
          <table class="seg-table">
            <thead>
              <tr>
                <th></th><th>#</th><th>Orig Dur</th><th>Window</th><th>Khmer Audio</th><th>Adjusted</th><th>Speed</th><th>Status</th><th>Actions</th>
              </tr>
            </thead>
            <tbody>
              ${rows.map((r) => `
                <tr>
                  <td><input type="checkbox" class="af-ck" data-id="${r.segment_id}" ${state.checkedSegIds.has(r.segment_id) ? "checked" : ""} /></td>
                  <td><strong>#${r.segment_id}</strong></td>
                  <td class="mono small">${r.orig_duration.toFixed(2)}s</td>
                  <td class="mono small">${r.available_duration.toFixed(2)}s</td>
                  <td class="mono small">${r.raw_voice_duration.toFixed(2)}s</td>
                  <td class="mono small"><strong>${r.adjusted_duration.toFixed(2)}s</strong></td>
                  <td class="mono small">${r.applied_speed.toFixed(2)}x</td>
                  <td>
                    <span class="tag ${badgeCls(r.status)}" title="${esc((r.steps_applied || []).join(" → "))}">
                      ${esc(r.status)}${r.status === "OVERFLOW" ? ` +${r.overflow_sec.toFixed(2)}s` : ""}
                    </span>
                  </td>
                  <td style="white-space:nowrap;">
                    <button class="btn btn-xs btn-primary" data-afa="prev" data-id="${r.segment_id}" ${r.raw_voice_duration > 0 ? "" : "disabled"} title="Preview Adjusted Voice">▶</button>
                    <button class="btn btn-xs" data-afa="fit" data-id="${r.segment_id}" ${r.raw_voice_duration > 0 ? "" : "disabled"} title="Auto-Fit this segment">🎯</button>
                    ${r.status === "OVERFLOW" ? `<button class="btn btn-xs btn-warn" data-afa="rewrite" data-id="${r.segment_id}" title="Suggest optional AI concise rewrite (requires your approval)">✨ Shorten</button>` : ""}
                    <button class="btn btn-xs" data-afa="rst" data-id="${r.segment_id}" ${r.has_adjusted_audio ? "" : "disabled"} title="Reset Original Speed">↩</button>
                  </td>
                </tr>`).join("")}
            </tbody>
          </table>
        `;
        wrap.querySelectorAll(".af-ck").forEach((ck) => {
          ck.onchange = () => {
            const id = parseInt(ck.dataset.id, 10);
            if (ck.checked) state.checkedSegIds.add(id); else state.checkedSegIds.delete(id);
            const btn = document.getElementById("af-run-sel");
            if (btn) { btn.disabled = !state.checkedSegIds.size; btn.textContent = `🎯 Auto-Fit Selected (${state.checkedSegIds.size})`; }
          };
        });
        wrap.querySelectorAll("[data-afa='prev']").forEach((b) => {
          b.onclick = () => A().playAudioUrl(`/api/projects/${p.id}/segments/${b.dataset.id}/autofit-audio`, `Adjusted Voice #${b.dataset.id}`);
        });
        wrap.querySelectorAll("[data-afa='fit']").forEach((b) => {
          b.onclick = () => runAutoFit([parseInt(b.dataset.id, 10)]);
        });
        wrap.querySelectorAll("[data-afa='rewrite']").forEach((b) => {
          b.onclick = async () => {
            const id = parseInt(b.dataset.id, 10);
            b.disabled = true;
            try {
              const res = await A().api(`/api/projects/${p.id}/segments/${id}/suggest-rewrite`, { method: "POST" });
              A().openModal(`✨ Optional Concise Rewrite — Segment #${id}`, (mb) => {
                mb.innerHTML = `
                  <div class="small muted" style="margin-bottom:8px;">
                    Available window: <strong>${res.available_duration.toFixed(2)}s</strong> · Current audio: <strong>${res.current_audio_duration.toFixed(2)}s</strong> · Method: ${esc(res.method)}
                  </div>
                  <div class="field"><label>Current Translation (Untouched)</label><textarea rows="2" readonly>${esc(res.current_text)}</textarea></div>
                  <div class="field"><label>Proposed Concise Translation (Editable Before Approval)</label><textarea id="rw-cand" rows="3">${esc(res.suggestion)}</textarea></div>
                  <div class="toolbar" style="justify-content:flex-end;margin:10px 0 0;gap:8px;">
                    <button class="btn" onclick="StudioApp.closeModal()">Cancel</button>
                    <button class="btn btn-primary" id="rw-approve">✓ Approve &amp; Apply Rewrite</button>
                  </div>`;
                document.getElementById("rw-approve").onclick = async () => {
                  const txt = document.getElementById("rw-cand").value.trim();
                  if (!txt) return;
                  const applied = await A().api(`/api/projects/${p.id}/segments/${id}/approve-rewrite`, { method: "POST", body: { rewritten_text: txt } });
                  A().state.project = applied.project;
                  A().closeModal();
                  A().toast(`Approved rewrite for #${id}! Click 🔄 Voice then 🎯 Fit to apply.`, "ok");
                  W().refreshVisiblePanels(["translation", "transcription", "audio_editor"]);
                };
              });
            } catch (err) { A().toast(err.message, "err"); }
            finally { b.disabled = false; }
          };
        });
        wrap.querySelectorAll("[data-afa='rst']").forEach((b) => {
          b.onclick = async () => {
            const id = parseInt(b.dataset.id, 10);
            const res = await A().api(`/api/projects/${p.id}/autofit/reset`, { method: "POST", body: { segment_ids: [id] } });
            A().state.project = res.project;
            A().toast(`Reset #${id} to original speed.`, "info");
            loadAutofitTable();
          };
        });
      } catch (err) {
        bar.innerHTML = `<span class="small muted">Auto-Fit status unavailable: ${esc(err.message)}</span>`;
      }
    }
    loadAutofitTable();
  }

  // ========================================================================
  // PANEL 9: SUBTITLE EDITOR
  // ========================================================================
  function renderSubtitleEditor(el, state) {
    const p = state.project;
    if (!p) { el.innerHTML = `<div class="muted" style="padding:18px;">Import a video to style subtitles.</div>`; return; }
    const s = p.subtitles;

    el.innerHTML = `
      <div class="toolbar">
        <div class="toolbar-group">
          <label><input type="checkbox" id="sb-en" ${s.enabled ? "checked" : ""} /> Subtitles ON (Manual)</label>
          <label><input type="checkbox" id="sb-burn" ${s.enabled && s.burn_into_video ? "checked" : ""} /> Burn Into Video</label>
          <button class="btn btn-sm btn-primary" id="sb-save">💾 Save Subtitles</button>
        </div>
        <div class="toolbar-group">
          <a class="btn btn-sm" href="/api/projects/${esc(p.id)}/subtitles/download/srt" download>⬇ SRT</a>
          <a class="btn btn-sm" href="/api/projects/${esc(p.id)}/subtitles/download/ass" download>⬇ ASS</a>
          <a class="btn btn-sm" href="/api/projects/${esc(p.id)}/subtitles/download/vtt" download>⬇ VTT</a>
        </div>
      </div>

      <div class="grid-4">
        <div class="field"><label>Track</label><select id="sb-tr"><option value="translated" ${s.track_mode === "translated" ? "selected" : ""}>Translated</option><option value="original" ${s.track_mode === "original" ? "selected" : ""}>Original</option><option value="bilingual" ${s.track_mode === "bilingual" ? "selected" : ""}>Bilingual Dual</option></select></div>
        <div class="field"><label>Font</label><input type="text" id="sb-fn" value="${esc(s.font_name)}" /></div>
        <div class="field"><label>Size</label><input type="number" id="sb-sz" min="12" max="54" value="${s.font_size}" /></div>
        <div class="field"><label>Position</label><select id="sb-pos"><option value="bottom" ${s.position === "bottom" ? "selected" : ""}>Bottom</option><option value="middle" ${s.position === "middle" ? "selected" : ""}>Middle</option><option value="top" ${s.position === "top" ? "selected" : ""}>Top</option></select></div>
        <div class="field"><label>Color</label><input type="color" id="sb-col" value="${esc(s.primary_color)}" style="height:36px;padding:3px;" /></div>
        <div class="field"><label>Background Box</label><div class="input-row"><input type="checkbox" id="sb-bge" ${s.background_enabled ? "checked" : ""} /><input type="color" id="sb-bgc" value="${esc(s.background_color)}" style="height:36px;padding:3px;" /></div></div>
        <div class="field"><label>BG Opacity</label><input type="range" id="sb-bgo" min="0" max="1" step="0.05" value="${s.background_opacity}" /></div>
        <div class="field"><label>Timing Offset (ms)</label><input type="number" step="50" id="sb-off" value="${s.timing_offset_ms}" /></div>
      </div>
      <textarea id="sb-raw" rows="5" readonly style="font-family:var(--mono);font-size:12px;"></textarea>
    `;

    const sync = async (persist, changedId) => {
      const sbEn = document.getElementById("sb-en");
      const sbBurn = document.getElementById("sb-burn");
      if (changedId === "sb-burn" && sbBurn.checked) sbEn.checked = true;
      if (changedId === "sb-en" && !sbEn.checked) sbBurn.checked = false;
      p.subtitles = {
        ...p.subtitles,
        enabled: sbEn.checked,
        burn_into_video: sbEn.checked && sbBurn.checked,
        track_mode: document.getElementById("sb-tr").value,
        font_name: document.getElementById("sb-fn").value || "Noto Sans Khmer",
        font_size: parseInt(document.getElementById("sb-sz").value, 10) || 24,
        position: document.getElementById("sb-pos").value,
        primary_color: document.getElementById("sb-col").value,
        background_enabled: document.getElementById("sb-bge").checked,
        background_color: document.getElementById("sb-bgc").value,
        background_opacity: parseFloat(document.getElementById("sb-bgo").value),
        timing_offset_ms: parseInt(document.getElementById("sb-off").value, 10) || 0,
      };
      A().updateLiveSubtitleOverlay();
      if (persist) { await A().saveProjectConfig({ subtitles: p.subtitles }); A().toast("Subtitle settings saved!", "ok"); W().refreshVisiblePanels(["export_settings"]); }
    };
    ["sb-en","sb-burn","sb-tr","sb-fn","sb-sz","sb-pos","sb-col","sb-bge","sb-bgc","sb-bgo","sb-off"].forEach((id) => document.getElementById(id).oninput = () => sync(false, id));
    document.getElementById("sb-save").onclick = () => sync(true, "");
    A().api(`/api/projects/${p.id}/subtitles/preview?fmt=srt`).then((r) => { const t = document.getElementById("sb-raw"); if (t) t.value = r.content; }).catch(() => {});
  }

  // ========================================================================
  // PANEL 10: REDESIGNED 2x2 EXPORT STUDIO PANEL (ZERO WASTED SPACE!)
  // ========================================================================
  function renderExportSettings(el, state) {
    const p = state.project;
    if (!p) { el.innerHTML = `<div class="muted" style="padding:18px;">Import a video to configure export settings.</div>`; return; }
    const r = p.render;
    const m = p.audio_mix;
    const profiles = state.meta?.render_profiles || {};
    const job = state.activeJob && state.activeJob.task_type === "render" ? state.activeJob : null;

    el.innerHTML = `
      <div class="export-grid">
        <!-- GROUP A: Audio Tracks -->
        <div class="studio-card" style="margin-bottom:0;">
          <div class="section-heading">
            <span>A. Audio Tracks</span>
            <div class="toolbar-group" style="gap:4px;">
              <button class="btn btn-xs" id="ex-sync-check" title="Run 7-Point Pre-Export Synchronization Validation">📊 Sync Check</button>
              <button class="btn btn-xs" id="ex-qc">🩺 Audio QC</button>
              <button class="btn btn-xs btn-primary" id="ex-pmix">🎧 Preview 15s</button>
            </div>
          </div>
          <div class="field" style="margin-bottom:8px;">
            <label>Original Dialogue Mode</label>
            <select id="ex-dlg-mode">
              <option value="removed" ${(m.original_dialogue_mode || "removed") === "removed" ? "selected" : ""}>Mode A: Original Voice Removed (Clean Dub)</option>
              <option value="background" ${m.original_dialogue_mode === "background" ? "selected" : ""}>Mode B: Original Voice Soft Background</option>
            </select>
          </div>
          <div class="field" style="margin-bottom:8px;">
            <label>Khmer Audio Timeline Fit</label>
            <select id="ex-af-preset">
              <option value="timeline_lock" ${(m.autofit_preset || "timeline_lock") === "timeline_lock" ? "selected" : ""}>⚡ Timeline Lock (Fit Video · 0s Drift)</option>
              <option value="maximum" ${m.autofit_preset === "maximum" ? "selected" : ""}>Strict Maximum (Max 1.15x)</option>
              <option value="balanced" ${m.autofit_preset === "balanced" ? "selected" : ""}>Strict Balanced (Max 1.10x)</option>
              <option value="natural" ${m.autofit_preset === "natural" ? "selected" : ""}>Strict Natural (Max 1.05x)</option>
            </select>
            ${
              (m.autofit_preset || "timeline_lock") !== "timeline_lock" && (p.segments || []).filter((s) => s.autofit_status === "OVERFLOW").length >= 5
                ? `<div class="compat-warning" style="margin-top:6px;padding:6px 8px;font-size:11.5px;">
                     ⚠ <strong>${(p.segments || []).filter((s) => s.autofit_status === "OVERFLOW").length} lines overflow</strong> under strict speed limit (causes audio drift).
                     <button class="btn btn-xs btn-primary" id="ex-switch-tl" style="margin-left:6px;">⚡ Switch to Timeline Lock</button>
                   </div>`
                : ""
            }
          </div>
          <label class="toggle-line"><span>Original Voice</span><input type="checkbox" id="ex-ov" ${m.original_vocals_enabled ? "checked" : ""} /></label>
          <label class="toggle-line"><span>Translated AI Voice</span><input type="checkbox" id="ex-dub" ${m.dub_voice_enabled ? "checked" : ""} /></label>
          <label class="toggle-line"><span>Background Music (BGM)</span><input type="checkbox" id="ex-bgm" ${m.bgm_enabled ? "checked" : ""} /></label>
          <label class="toggle-line" style="margin-bottom:0;"><span>Sound Effects (SFX)</span><input type="checkbox" id="ex-sfx" ${m.sfx_enabled ? "checked" : ""} /></label>
          <div id="ex-slot"></div>
        </div>

        <!-- GROUP B: Video Output -->
        <div class="studio-card" style="margin-bottom:0;">
          <div class="section-heading"><span>B. Video Output</span></div>
          <div class="grid-2" style="gap:8px;">
            <div class="field"><label>Format</label><select id="ex-fmt">${["mp4","mkv","wav","mp3","srt","ass","vtt"].map((f) => `<option value="${f}" ${r.export_format === f ? "selected" : ""}>${f.toUpperCase()}</option>`).join("")}</select></div>
            <div class="field"><label>Quality Profile</label><select id="ex-prof">${Object.entries(profiles).map(([k, v]) => `<option value="${esc(k)}" ${r.profile === k ? "selected" : ""}>${esc(v.label)}</option>`).join("")}</select></div>
            <div class="field"><label>Resolution</label><select id="ex-res">${["original","2160p","1440p","1080p","720p","480p"].map((x) => `<option value="${x}" ${r.resolution === x ? "selected" : ""}>${x}</option>`).join("")}</select></div>
            <div class="field"><label>FPS</label><select id="ex-fps">${["original","24","25","30","60"].map((x) => `<option value="${x}" ${r.fps === x ? "selected" : ""}>${x}</option>`).join("")}</select></div>
          </div>
          <div class="field adv-only" style="margin-bottom:0;"><label>Video Codec</label><select id="ex-vc"><option value="auto" ${r.video_codec === "auto" ? "selected" : ""}>Auto (NVENC GPU / Copy)</option><option value="h264_nvenc" ${r.video_codec === "h264_nvenc" ? "selected" : ""}>H.264 NVENC</option><option value="libx264" ${r.video_codec === "libx264" ? "selected" : ""}>H.264 CPU</option><option value="hevc_nvenc" ${r.video_codec === "hevc_nvenc" ? "selected" : ""}>H.265 NVENC</option><option value="copy" ${r.video_codec === "copy" ? "selected" : ""}>Stream Copy (Fastest)</option></select></div>
        </div>

        <!-- GROUP C: Audio Output -->
        <div class="studio-card" style="margin-bottom:0;">
          <div class="section-heading"><span>C. Audio Output</span></div>
          <div class="grid-2" style="gap:8px;">
            <div class="field"><label>Audio Codec</label><select id="ex-ac">${["aac","libopus","flac","pcm_s16le","libmp3lame"].map((c) => `<option value="${c}" ${r.audio_codec === c ? "selected" : ""}>${c.toUpperCase()}</option>`).join("")}</select></div>
            <div class="field"><label>Bitrate</label><select id="ex-ab">${["128k","192k","256k","320k"].map((b) => `<option value="${b}" ${r.audio_bitrate === b ? "selected" : ""}>${b}</option>`).join("")}</select></div>
          </div>
          <div class="meta-kv"><span>Sample Rate</span><strong>${state.settings?.audio_sample_rate || 24000} Hz</strong></div>
          <div class="meta-kv"><span>Subtitles</span><strong id="ex-sub-status">${!p.subtitles?.enabled ? "OFF (Manual)" : p.subtitles?.burn_into_video ? "Burned Into Video" : "Soft / External"}</strong></div>
          <label class="toggle-line" style="margin-top:6px;"><span>Enable Subtitles (Manual)</span><input type="checkbox" id="ex-sub-en" ${p.subtitles?.enabled ? "checked" : ""} /></label>
          <label class="toggle-line" style="margin-bottom:0;"><span>Burn Subtitles Into Video</span><input type="checkbox" id="ex-sub-burn" ${p.subtitles?.enabled && p.subtitles?.burn_into_video ? "checked" : ""} /></label>
        </div>

        <!-- GROUP D: Output Location & Render -->
        <div class="studio-card export-cta-card" style="margin-bottom:0;">
          <div>
            <div class="section-heading"><span>D. Output Location &amp; Render</span><button class="btn btn-xs" id="ex-open">📂 Open Folder</button></div>
            <div class="field">
              <label>Destination Folder</label>
              <div class="input-row">
                <input type="text" id="ex-dir" value="${esc(r.output_dir)}" placeholder="Default project exports folder" />
                <button class="btn btn-sm" id="ex-pdir">Browse</button>
              </div>
            </div>
            ${
              job && ["queued", "running"].includes(job.status)
                ? `<div style="margin:8px 0;">
                     <div class="meta-kv"><span>${esc(job.message || "Rendering...")}</span><strong>${Math.round(job.progress || 0)}% ${job.speed ? `· ${esc(job.speed)}` : ""}</strong></div>
                     <div class="progress-rail"><div class="progress-bar" style="width:${Math.round(job.progress || 0)}%"></div></div>
                     ${job.eta_seconds > 0 ? `<div class="small muted" style="margin-top:4px;">Estimated remaining: ~${Math.ceil(job.eta_seconds)}s</div>` : ""}
                   </div>`
                : `<div class="small muted" style="margin:6px 0;">Ready to render with GPU hardware acceleration when supported.</div>`
            }
          </div>
          <button class="btn btn-lg btn-primary" id="ex-go" style="width:100%;margin-top:10px;">🚀 Start Rendering &amp; Export</button>
        </div>
      </div>
    `;

    const collectMix = () => {
      const dm = document.getElementById("ex-dlg-mode").value;
      const afp = document.getElementById("ex-af-preset")?.value || p.audio_mix.autofit_preset || "timeline_lock";
      const spdMap = { timeline_lock: 2.20, maximum: 1.15, balanced: 1.10, natural: 1.05 };
      return {
        ...p.audio_mix,
        original_dialogue_mode: dm,
        autofit_preset: afp,
        max_speed_factor: spdMap[afp] || 2.20,
        original_vocals_enabled: dm === "background" ? true : document.getElementById("ex-ov").checked,
        sfx_enabled: document.getElementById("ex-sfx").checked,
        bgm_enabled: document.getElementById("ex-bgm").checked,
        dub_voice_enabled: document.getElementById("ex-dub").checked,
      };
    };
    ["ex-dlg-mode", "ex-af-preset", "ex-ov", "ex-dub", "ex-bgm", "ex-sfx"].forEach((id) => {
      const cb = document.getElementById(id);
      if (cb) cb.onchange = () => A().saveProjectConfig({ audio_mix: collectMix() });
    });
    document.getElementById("ex-switch-tl")?.addEventListener("click", async () => {
      const sel = document.getElementById("ex-af-preset");
      if (sel) sel.value = "timeline_lock";
      await A().saveProjectConfig({ audio_mix: { ...collectMix(), autofit_preset: "timeline_lock", max_speed_factor: 2.20, sync_mode: "auto" } });
      A().toast("Switched to Timeline Lock (Fit Video · 0s Drift)! Ready to export.", "ok");
      renderExportSettings(el, A().state);
    });
    const syncExportSubs = async (changedId) => {
      const en = document.getElementById("ex-sub-en");
      const burn = document.getElementById("ex-sub-burn");
      if (!en || !burn) return;
      if (changedId === "ex-sub-burn" && burn.checked) en.checked = true;
      if (changedId === "ex-sub-en" && !en.checked) burn.checked = false;
      p.subtitles = { ...p.subtitles, enabled: en.checked, burn_into_video: en.checked && burn.checked };
      const stEl = document.getElementById("ex-sub-status");
      if (stEl) stEl.textContent = !p.subtitles.enabled ? "OFF (Manual)" : p.subtitles.burn_into_video ? "Burned Into Video" : "Soft / External";
      A().updateLiveSubtitleOverlay();
      await A().saveProjectConfig({ subtitles: p.subtitles });
      W().refreshVisiblePanels(["subtitle_editor"]);
    };
    document.getElementById("ex-sub-en")?.addEventListener("change", () => syncExportSubs("ex-sub-en"));
    document.getElementById("ex-sub-burn")?.addEventListener("change", () => syncExportSubs("ex-sub-burn"));
    document.getElementById("ex-sync-check")?.addEventListener("click", () => openSyncValidationModal());
    document.getElementById("ex-qc").onclick = () => openAudioQcModal();

    document.getElementById("ex-pdir").onclick = async () => { const d = await A().api("/api/dialogs/pick-folder"); if (d.path) document.getElementById("ex-dir").value = d.path; };
    document.getElementById("ex-open").onclick = () => A().api(`/api/projects/${p.id}/open-folder?subfolder=exports`, { method: "POST" });
    document.getElementById("ex-pmix").onclick = async (e) => {
      e.target.disabled = true;
      try {
        await A().saveProjectConfig({ audio_mix: collectMix() });
        const res = await A().api(`/api/projects/${p.id}/audio/preview-mix`, { method: "POST", body: { start_sec: 0, end_sec: 15 } });
        document.getElementById("ex-slot").innerHTML = `<div class="inline-player-wrap"><audio controls autoplay src="${res.audio_url}&_t=${Date.now()}"></audio></div>`;
      } catch (err) { A().toast(err.message, "err"); }
      finally { e.target.disabled = false; }
    };
    document.getElementById("ex-go").onclick = async () => {
      const renderCfg = {
        ...p.render,
        export_format: document.getElementById("ex-fmt").value,
        profile: document.getElementById("ex-prof").value,
        resolution: document.getElementById("ex-res").value,
        fps: document.getElementById("ex-fps").value,
        video_codec: document.getElementById("ex-vc")?.value || r.video_codec || "auto",
        audio_codec: document.getElementById("ex-ac").value,
        audio_bitrate: document.getElementById("ex-ab").value,
        output_dir: document.getElementById("ex-dir").value.trim(),
      };
      const j = await A().api(`/api/projects/${p.id}/render`, { method: "POST", body: { render: renderCfg, audio_mix: collectMix(), auto_voice_if_missing: true } });
      A().trackJob(j);
    };
  }

  // ========================================================================
  // PANEL 11 & 12: 10-STAGE LIVE PROCESSING DASHBOARD + CACHE CONTROLS
  // ========================================================================
  function renderProcessingMonitor(el, state) {
    const p = state.project;
    const j = state.activeJob;
    const jobs = state.jobs || [];
    const stages = [
      ["audio_extraction", "1. Audio Extraction"],
      ["speech_detection", "2. Speech Detection"],
      ["transcription", "3. Transcription"],
      ["transcription_verification", "4. Transcript Verify"],
      ["speaker_detection", "5. Speaker Detection"],
      ["translation", "6. Translation"],
      ["voice_generation", "7. Voice Generation"],
      ["timeline_sync", "8. Timeline Sync"],
      ["audio_mixing", "9. Audio Mixing"],
      ["final_export", "10. Final Export"],
    ];
    const hist = j?.stage_history || {};
    const stageState = (key) => {
      if (hist[key]) return hist[key].status;
      if (!p) return "waiting";
      if (key === "audio_extraction" && p.waveform_ready) return "completed";
      if (["speech_detection", "transcription", "transcription_verification"].includes(key) && (p.segments || []).length > 0) return "completed";
      if (key === "speaker_detection" && p.diarization_done) return "completed";
      if (key === "translation" && (p.segments || []).some((s) => s.translated_text)) return "completed";
      if (key === "voice_generation" && (p.segments || []).some((s) => s.voice_audio_path)) return "completed";
      if (key === "timeline_sync" && (p.segments || []).some((s) => s.autofit_status === "MATCHED" || s.autofit_status === "AUTO-FITTED")) return "completed";
      if (["audio_mixing", "final_export"].includes(key) && (p.exports || []).length > 0) return "completed";
      return "waiting";
    };

    el.innerHTML = `
      ${
        j && ["queued", "running"].includes(j.status)
          ? `<div class="studio-card">
               <div class="section-heading"><span>⚡ ${esc(j.task_type.toUpperCase())}</span><button class="btn btn-xs btn-danger" id="pm-cancel">Cancel</button></div>
               <div class="small muted" style="margin-bottom:6px;">${esc(j.message)}</div>
               <div class="progress-rail"><div class="progress-bar" style="width:${Math.min(99, Math.round(j.progress || 0))}%"></div></div>
               <div class="meta-kv" style="margin-top:6px;"><span>Real Progress</span><strong>${Math.min(99, Math.round(j.progress || 0))}% ${j.speed ? `· ${esc(j.speed)}` : ""}</strong></div>
             </div>`
          : `<div class="studio-card" style="padding:10px 12px;"><div class="small muted">Queue idle · Ready for processing.</div></div>`
      }

      <div class="studio-card" style="padding:10px 12px;">
        <div class="section-heading">
          <span>10-Stage AI Pipeline</span>
          ${p ? `<button class="btn btn-xs btn-primary" id="pm-sync-repair" title="Verify all segments & auto-repair missing/clipped/overflowing audio">🩺 Verify &amp; Repair Sync</button>` : ""}
        </div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px 8px;">
          ${stages.map(([k, lbl]) => {
            const st = stageState(k);
            const cls = st === "completed" ? "tag-ok" : st === "running" ? "tag-accent" : st === "failed" ? "tag-err" : "";
            const ic = st === "completed" ? "✓" : st === "running" ? "⏳" : st === "failed" ? "✕" : "○";
            return `<div class="small" style="display:flex;justify-content:space-between;align-items:center;padding:3px 0;border-bottom:1px solid var(--border);"><span>${esc(lbl)}</span><span class="tag ${cls}" style="font-size:10px;padding:1px 6px;">${ic}</span></div>`;
          }).join("")}
        </div>
      </div>

      ${
        p
          ? `<div class="studio-card" style="padding:10px 12px;">
               <div class="section-heading"><span>Cache &amp; Reprocess Controls</span></div>
               <div class="toolbar-group" style="gap:5px;flex-wrap:wrap;">
                 <button class="btn btn-xs" data-pm-cache="transcription">🗑 Clear ASR Cache</button>
                 <button class="btn btn-xs" data-pm-cache="translation">🗑 Clear Trans Cache</button>
                 <button class="btn btn-xs" data-pm-cache="tts">🗑 Clear TTS Cache</button>
                 <button class="btn btn-xs btn-warn" data-pm-cache="all">🧹 Clear All Cache</button>
                 <button class="btn btn-xs" id="pm-reproc-seg" ${state.selectedSegmentId ? "" : "disabled"}>♻ Reprocess Seg #${state.selectedSegmentId || "—"}</button>
                 <button class="btn btn-xs btn-danger" id="pm-reproc-all">🔄 Reprocess Project</button>
               </div>
             </div>`
          : ""
      }

      ${
        (j?.logs || []).length
          ? `<div class="studio-card" style="padding:8px 10px;">
               <div class="section-heading"><span>Live Processing Logs</span></div>
               <pre class="small mono" style="max-height:110px;overflow:auto;margin:0;white-space:pre-wrap;opacity:0.85;">${esc((j.logs || []).slice(-12).join("\n"))}</pre>
             </div>`
          : ""
      }

      <div class="section-heading"><span>Recent Jobs (${jobs.length})</span></div>
      ${jobs.slice(0, 6).map((item) => `
        <div class="meta-kv" style="padding:5px 0;border-bottom:1px solid var(--border);">
          <span>${esc(item.task_type)}</span>
          <span class="tag ${item.status === "completed" ? "tag-ok" : item.status === "failed" ? "tag-err" : "tag-accent"}">${esc(item.status)}</span>
        </div>`).join("") || `<div class="small muted">No completed jobs yet.</div>`}
    `;

    document.getElementById("pm-cancel")?.addEventListener("click", () => A().api(`/api/jobs/${j.job_id}/cancel`, { method: "POST" }));
    el.querySelectorAll("[data-pm-cache]").forEach((btn) => {
      btn.onclick = async () => {
        const st = btn.dataset.pmCache;
        if (!confirm(`Clear '${st}' cache for this project? Original video & Voice Library will NOT be deleted.`)) return;
        try {
          const res = await A().api(`/api/projects/${p.id}/cache/clear-stage`, { method: "POST", body: { stage: st } });
          A().state.project = res.project;
          A().toast(`Cleared ${st} cache (${res.removed_files} files, ${res.freed_human}).`, "ok");
          W().refreshVisiblePanels(["translation", "transcription", "speaker_manager", "audio_editor", "processing_monitor"]);
        } catch (err) { A().toast(err.message, "err"); }
      };
    });
    document.getElementById("pm-reproc-seg")?.addEventListener("click", async () => {
      const sid = state.selectedSegmentId;
      if (!sid) return;
      try {
        const res = await A().api(`/api/projects/${p.id}/segments/${sid}/reprocess`, { method: "POST", body: { re_translate: true, re_voice: true } });
        A().state.project = res.project;
        A().toast(`Reprocessed segment #${sid} cleanly!`, "ok");
        W().refreshVisiblePanels(["translation", "transcription", "audio_editor"]);
      } catch (err) { A().toast(err.message, "err"); }
    });
    document.getElementById("pm-reproc-all")?.addEventListener("click", async () => {
      if (!confirm("Clear stale project data & reprocess this entire project from scratch? Your original video is safe.")) return;
      try {
        const job = await A().api(`/api/projects/${p.id}/reprocess`, { method: "POST" });
        A().trackJob(job);
      } catch (err) { A().toast(err.message, "err"); }
    });
    document.getElementById("pm-sync-repair")?.addEventListener("click", async (ev) => {
      ev.target.disabled = true;
      try {
        const res = await A().api(`/api/projects/${p.id}/sync-report/repair`, { method: "POST" });
        A().state.project = res.project;
        const r = res.report || {};
        A().toast(`Sync verified: repaired ${r.repaired_missing_ids?.length || 0} missing + ${r.repaired_autofit_ids?.length || 0} overflow/clipped clips.`, "ok");
        W().refreshVisiblePanels(["translation", "audio_editor", "processing_monitor"]);
      } catch (err) { A().toast(err.message, "err"); }
      finally { ev.target.disabled = false; }
    });
  }

  function renderSystemPerformance(el, state) {
    const m = state.metrics;
    if (!m) { el.innerHTML = `<div class="small muted">Collecting telemetry...</div>`; return; }
    el.innerHTML = `
      <div class="studio-card">
        <div class="section-heading"><span>Hardware Telemetry</span><button class="btn btn-xs" id="sp-free">Free VRAM</button></div>
        <div class="meta-kv"><span>CPU Usage</span><strong>${m.cpu_percent}% (${m.cpu_cores} cores)</strong></div>
        <div class="meta-kv"><span>RAM</span><strong>${m.ram_used_gb} / ${m.ram_total_gb} GB (${m.ram_percent}%)</strong></div>
        <div class="meta-kv"><span>GPU</span><strong>${esc((m.gpu?.name || "CPU").slice(0, 26))}</strong></div>
        <div class="meta-kv"><span>VRAM</span><strong>${m.gpu?.available ? `${Math.round(m.gpu.vram_used_mb)} / ${Math.round(m.gpu.vram_total_mb)} MB` : "N/A"}</strong></div>
        <div class="meta-kv"><span>Disk Free</span><strong>${m.disk.free_gb} GB</strong></div>
        <div class="meta-kv"><span>Render Speed</span><strong>${esc(m.render_speed || "Idle")}</strong></div>
      </div>
      <div class="studio-card">
        <div class="section-heading"><span>Loaded AI Models</span></div>
        <div class="meta-kv"><span>Whisper</span><strong>${m.models?.whisper?.loaded ? `${esc(m.models.whisper.model)} (${esc(m.models.whisper.device)})` : "Idle"}</strong></div>
        <div class="meta-kv"><span>VoxCPM2</span><strong>${m.models?.voxcpm2?.loaded ? `Loaded (${esc(m.models.voxcpm2.device)})` : "Idle"}</strong></div>
      </div>
    `;
    document.getElementById("sp-free").onclick = async () => {
      await A().api("/api/system/models/unload", { method: "POST" });
      A().toast("AI models unloaded from VRAM!", "ok");
    };
  }

  function registerAllPanels() {
    W().registerPanelRenderer("video_preview", renderVideoPreview);
    W().registerPanelRenderer("project_browser", renderProjectBrowser);
    W().registerPanelRenderer("smart_inspector", renderSmartInspector);
    W().registerPanelRenderer("speaker_manager", renderSpeakerManager);
    W().registerPanelRenderer("transcription", renderTranscription);
    W().registerPanelRenderer("translation", renderTranslation);
    W().registerPanelRenderer("review_qa", (c, st) => window.StudioReview?.renderPanel(c, st));
    W().registerPanelRenderer("voice_library", (c, st) => window.StudioVoiceLibrary.renderPanel(c, st));
    W().registerPanelRenderer("audio_editor", renderAudioEditor);
    W().registerPanelRenderer("video_overlays", (c, st) => window.StudioCompositing?.renderPanel(c, st));
    W().registerPanelRenderer("subtitle_editor", renderSubtitleEditor);
    W().registerPanelRenderer("export_settings", renderExportSettings);
    W().registerPanelRenderer("processing_monitor", renderProcessingMonitor);
    W().registerPanelRenderer("system_performance", renderSystemPerformance);
  }

  function runCurrentStepAction() {
    const step = A().state.activeStep;
    if (step === "import") document.getElementById("pb-browse")?.click();
    else if (step === "transcribe") document.getElementById("tr-go")?.click();
    else if (step === "translate") document.getElementById("tl-all")?.click();
    else if (step === "voice") document.getElementById("sm-gen-all")?.click();
    else if (step === "subtitles") document.getElementById("sb-save")?.click();
    else if (step === "export") document.getElementById("ex-go")?.click();
  }

  // ========================================================================
  // MODALS: New Project, Open Project, Settings/Diagnostics/Models/Logs
  // ========================================================================
  function openNewProjectModal() {
    const st = A().state;
    A().openModal("Create New Project", (body) => {
      body.innerHTML = `
        <div class="grid-2">
          <div class="field"><label>Project Name</label><input type="text" id="m-np-name" placeholder="My Video Project" /></div>
          <div class="field"><label>Whisper Model</label><select id="m-np-wh">${whisperOptions(st.settings?.whisper_model || "large-v3-turbo")}</select></div>
          <div class="field"><label>Source Language</label><select id="m-np-src">${langOptions("auto", true)}</select></div>
          <div class="field"><label>Target Language</label><select id="m-np-tgt">${langOptions("km", false)}</select></div>
          <div class="field"><label>Translation Style</label><select id="m-np-style">${styleOptions("movie_dubbing")}</select></div>
          <div class="field"><label>Output Folder</label><div class="input-row"><input type="text" id="m-np-out" value="${esc(st.settings?.default_output_dir || "")}" /><button class="btn btn-sm" id="m-np-pdir">Browse</button></div></div>
        </div>
        <div class="field"><label>Source Video (optional)</label><div class="input-row"><input type="text" id="m-np-vid" /><button class="btn btn-sm" id="m-np-pvid">Browse Video</button></div></div>
        <div class="toolbar" style="justify-content:flex-end;margin:14px 0 0;">
          <button class="btn" onclick="StudioApp.closeModal()">Cancel</button>
          <button class="btn btn-primary" id="m-np-create">Create Project</button>
        </div>
      `;
      document.getElementById("m-np-pdir").onclick = async () => { const r = await A().api("/api/dialogs/pick-folder"); if (r.path) document.getElementById("m-np-out").value = r.path; };
      document.getElementById("m-np-pvid").onclick = async () => {
        const r = await A().api("/api/dialogs/pick-video");
        if (r.path) {
          document.getElementById("m-np-vid").value = r.path;
          const nm = document.getElementById("m-np-name");
          if (!nm.value.trim()) nm.value = r.path.split(/[\\/]/).pop().replace(/\.[^.]+$/, "");
        }
      };
      document.getElementById("m-np-create").onclick = async () => {
        const proj = await A().api("/api/projects", {
          method: "POST",
          body: {
            name: document.getElementById("m-np-name").value.trim() || "Untitled Project",
            source_language: document.getElementById("m-np-src").value,
            target_language: document.getElementById("m-np-tgt").value,
            whisper_model: document.getElementById("m-np-wh").value,
            translation_style: document.getElementById("m-np-style").value,
            output_dir: document.getElementById("m-np-out").value.trim(),
            video_path: document.getElementById("m-np-vid").value.trim(),
          },
        });
        A().closeModal();
        await A().loadProject(proj.id);
      };
    });
  }

  async function openProjectsModal() {
    await A().refreshLists();
    const list = A().state.projectsList || [];
    A().openModal(`Projects (${list.length})`, (body) => {
      body.innerHTML = `
        <div class="toolbar" style="margin-bottom:12px;">
          <span class="muted">Select a project to open or create a new one.</span>
          <button class="btn btn-sm btn-primary" id="mp-new">＋ New Project</button>
        </div>
        ${list.length === 0
          ? `<div class="muted" style="text-align:center;padding:28px;">No saved projects yet.</div>`
          : `<table class="seg-table"><thead><tr><th>Project</th><th>Video</th><th>Status</th><th>Actions</th></tr></thead><tbody>
              ${list.map((p) => `
                <tr>
                  <td><strong>${esc(p.name)}</strong><div class="small muted">${p.segment_count} lines · ${p.speaker_count} speakers</div></td>
                  <td>${esc(p.video_filename || "—")}</td>
                  <td><span class="tag tag-accent">${esc(p.status)}</span></td>
                  <td><div class="toolbar-group">
                    <button class="btn btn-xs btn-primary" data-mp-o="${esc(p.id)}">Open</button>
                    <button class="btn btn-xs" data-mp-f="${esc(p.id)}">Folder</button>
                    <button class="btn btn-xs btn-danger" data-mp-d="${esc(p.id)}">Delete</button>
                  </div></td>
                </tr>`).join("")}
            </tbody></table>`}
      `;
      document.getElementById("mp-new").onclick = () => openNewProjectModal();
      body.querySelectorAll("[data-mp-o]").forEach((b) => { b.onclick = async () => { A().closeModal(); await A().loadProject(b.dataset.mpO); }; });
      body.querySelectorAll("[data-mp-f]").forEach((b) => { b.onclick = () => A().api(`/api/projects/${b.dataset.mpF}/open-folder`, { method: "POST" }); });
      body.querySelectorAll("[data-mp-d]").forEach((b) => {
        b.onclick = async () => {
          if (!confirm("Delete this project folder?")) return;
          await A().api(`/api/projects/${b.dataset.mpD}`, { method: "DELETE" });
          if (A().state.project?.id === b.dataset.mpD) A().state.project = null;
          await A().refreshLists();
          A().renderAll();
          openProjectsModal();
        };
      });
    });
  }

  async function openSettingsModal(initialTab = null) {
    const st = A().state;
    if (initialTab) st.settingsTab = initialTab;
    st.settings = await A().api("/api/settings");
    if (["diagnostics", "models"].includes(st.settingsTab)) st.diagnostics = await A().api("/api/system/diagnostics");
    if (st.settingsTab === "logs") st.logs = (await A().api("/api/system/logs")).logs || [];

    A().openModal("Settings, Diagnostics & AI Models", (body) => {
      const cfg = st.settings;
      const tab = st.settingsTab;
      const tabs = [["ai", "🤖 AI & VoxCPM2"], ["diagnostics", "🩺 Diagnostics"], ["models", "📦 Model Manager"], ["logs", "📜 Logs"]];
      let content = "";

      if (tab === "ai") {
        content = `
          <div class="grid-2">
            <div>
              <div class="field"><label>Whisper Model</label><select id="ms-wh">${whisperOptions(cfg.whisper_model)}</select></div>
              <div class="field"><label>AI Device</label><select id="ms-dev"><option value="auto" ${cfg.ai_device === "auto" ? "selected" : ""}>Auto</option><option value="cuda" ${cfg.ai_device === "cuda" ? "selected" : ""}>CUDA GPU</option><option value="cpu" ${cfg.ai_device === "cpu" ? "selected" : ""}>CPU</option></select></div>
              <div class="field"><label>Translation Provider</label><select id="ms-tr"><option value="smart_free" ${cfg.translation_provider === "smart_free" ? "selected" : ""}>Smart Free Natural v2 (No API Key)</option><option value="openai_compatible" ${cfg.translation_provider === "openai_compatible" ? "selected" : ""}>AI LLM API (Gemini / Groq / DeepSeek / OpenAI)</option><option value="ollama" ${cfg.translation_provider === "ollama" ? "selected" : ""}>Local Ollama LLM</option></select></div>
              <div class="field">
                <label>Quick LLM Presets (Optional Cinema-Grade Dubbing)</label>
                <div class="toolbar-group" style="flex-wrap:wrap;gap:4px;">
                  <button type="button" class="btn btn-xs" data-lpre="gemini" title="Free Google Gemini API key">✨ Gemini</button>
                  <button type="button" class="btn btn-xs" data-lpre="groq" title="Free ultra-fast Groq Llama-3.3">⚡ Groq</button>
                  <button type="button" class="btn btn-xs" data-lpre="deepseek">🧠 DeepSeek</button>
                  <button type="button" class="btn btn-xs" data-lpre="openai">🤖 OpenAI</button>
                  <button type="button" class="btn btn-xs" data-lpre="ollama">🖥 Ollama</button>
                </div>
              </div>
              <div class="field"><label>LLM Base URL / Model</label><div class="input-row"><input type="text" id="ms-lurl" value="${esc(cfg.llm_base_url)}" /><input type="text" id="ms-lmdl" value="${esc(cfg.llm_model)}" style="width:155px;" /></div></div>
              <div class="field"><label>LLM API Key (only for Gemini / Groq / OpenAI / DeepSeek)</label><input type="password" id="ms-lkey" value="${esc(cfg.llm_api_key || "")}" placeholder="Optional — leave empty for Smart Free or Ollama" /></div>
            </div>
            <div>
              <div class="field"><label>VoxCPM2 Model ID</label><input type="text" id="ms-vid" value="${esc(cfg.voxcpm2_model_id)}" /></div>
              <div class="grid-2">
                <div class="field"><label>Default Primary Engine</label><select id="ms-vp"><option value="edge_tts" ${(cfg.default_tts_engine || cfg.voxcpm2_prefer_engine || "edge_tts") === "edge_tts" ? "selected" : ""}>⚡ Standard TTS (Primary)</option><option value="voxcpm2" ${(cfg.default_tts_engine || cfg.voxcpm2_prefer_engine) === "voxcpm2" ? "selected" : ""}>🧬 VoxCPM2 (Secondary)</option></select></div>
                <div class="field"><label>VoxCPM2 Device</label><select id="ms-vd"><option value="auto" ${cfg.voxcpm2_device === "auto" ? "selected" : ""}>Auto</option><option value="cuda" ${cfg.voxcpm2_device === "cuda" ? "selected" : ""}>CUDA</option><option value="cpu" ${cfg.voxcpm2_device === "cpu" ? "selected" : ""}>CPU</option></select></div>
                <div class="field"><label>CFG</label><input type="number" step="0.1" id="ms-cfg" value="${cfg.voxcpm2_cfg_value}" /></div>
                <div class="field"><label>Steps (4=Fast, 6=Balanced)</label><input type="number" id="ms-stp" value="${cfg.voxcpm2_inference_timesteps}" /></div>
              </div>
              <label class="small"><input type="checkbox" id="ms-fb" ${cfg.voxcpm2_allow_fallback ? "checked" : ""} /> Allow automatic fallback if selected engine fails (OFF recommended)</label>
            </div>
          </div>
          <div class="toolbar" style="margin:14px 0 0;">
            <button class="btn btn-sm" id="ms-hw">⚡ Auto-Optimize Hardware</button>
            <button class="btn btn-primary" id="ms-save">💾 Save Settings</button>
          </div>
        `;
      } else if (tab === "diagnostics") {
        const d = st.diagnostics;
        content = `<table class="seg-table"><thead><tr><th>Component</th><th>Status</th><th>Detail</th></tr></thead><tbody>
          ${d.checks.map((c) => `<tr><td><strong>${esc(c.name)}</strong></td><td><span class="tag ${c.status === "ok" ? "tag-ok" : "tag-warn"}">${esc(c.status.toUpperCase())}</span></td><td>${esc(c.detail)}</td></tr>`).join("")}
        </tbody></table>`;
      } else if (tab === "models") {
        const d = st.diagnostics;
        content = `<table class="seg-table"><thead><tr><th>Model</th><th>Status</th><th>Size</th><th>Action</th></tr></thead><tbody>
          ${d.models.map((m) => `<tr><td><strong>${esc(m.name)}</strong></td><td><span class="tag ${m.cached ? "tag-ok" : "tag-warn"}">${m.cached ? "Cached Ready" : "Not Downloaded"}</span></td><td>${m.size_mb > 0 ? `${m.size_mb} MB` : "—"}</td><td><button class="btn btn-xs btn-primary" data-dl="${esc(m.id)}">${m.cached ? "Verify" : "⬇ Download"}</button></td></tr>`).join("")}
        </tbody></table>`;
      } else {
        content = `<div class="log-pre">${esc((st.logs || []).map((l) => `[${l.time}] ${l.level}: ${l.message}`).join("\n"))}</div>`;
      }

      body.innerHTML = `<div class="tab-strip">${tabs.map(([k, l]) => `<button class="btn btn-sm ${tab === k ? "btn-primary" : "btn-ghost"}" data-st="${k}">${l}</button>`).join("")}</div>${content}`;
      body.querySelectorAll("[data-st]").forEach((b) => { b.onclick = () => openSettingsModal(b.dataset.st); });

      if (tab === "ai") {
        const LLM_PRESETS = {
          gemini: { provider: "openai_compatible", url: "https://generativelanguage.googleapis.com/v1beta/openai", model: "gemini-2.5-flash" },
          groq: { provider: "openai_compatible", url: "https://api.groq.com/openai/v1", model: "llama-3.3-70b-versatile" },
          deepseek: { provider: "openai_compatible", url: "https://api.deepseek.com/v1", model: "deepseek-chat" },
          openai: { provider: "openai_compatible", url: "https://api.openai.com/v1", model: "gpt-4o-mini" },
          ollama: { provider: "ollama", url: "http://127.0.0.1:11434/v1", model: "qwen2.5:7b" },
        };
        body.querySelectorAll("[data-lpre]").forEach((b) => {
          b.onclick = () => {
            const p = LLM_PRESETS[b.dataset.lpre];
            if (!p) return;
            document.getElementById("ms-tr").value = p.provider;
            document.getElementById("ms-lurl").value = p.url;
            document.getElementById("ms-lmdl").value = p.model;
            A().toast(`Preset applied: ${b.textContent.trim()} — enter your API key (if required) and Save.`, "info");
          };
        });
        document.getElementById("ms-hw").onclick = async () => { const r = await A().api("/api/settings/auto-hardware", { method: "POST" }); st.settings = r.settings; A().toast(`Optimized: ${r.recommendation.tier}`, "ok"); openSettingsModal("ai"); };
        document.getElementById("ms-save").onclick = async () => {
          const next = {
            ...cfg,
            whisper_model: document.getElementById("ms-wh").value,
            ai_device: document.getElementById("ms-dev").value,
            translation_provider: document.getElementById("ms-tr").value,
            llm_base_url: document.getElementById("ms-lurl").value.trim(),
            llm_model: document.getElementById("ms-lmdl").value.trim(),
            llm_api_key: document.getElementById("ms-lkey").value.trim(),
            voxcpm2_model_id: document.getElementById("ms-vid").value.trim(),
            default_tts_engine: document.getElementById("ms-vp").value,
            voxcpm2_prefer_engine: document.getElementById("ms-vp").value,
            voxcpm2_device: document.getElementById("ms-vd").value,
            voxcpm2_cfg_value: parseFloat(document.getElementById("ms-cfg").value) || 2.0,
            voxcpm2_inference_timesteps: parseInt(document.getElementById("ms-stp").value, 10) || 4,
            voxcpm2_allow_fallback: document.getElementById("ms-fb").checked,
          };
          st.settings = await A().api("/api/settings", { method: "PUT", body: next });
          A().toast("Settings saved!", "ok");
        };
      } else if (tab === "models") {
        body.querySelectorAll("[data-dl]").forEach((b) => {
          b.onclick = async () => { const j = await A().api("/api/system/models/download", { method: "POST", body: { repo_id: b.dataset.dl } }); A().closeModal(); A().trackJob(j); };
        });
      }
    });
  }

  async function openReviewSummaryModal() {
    const p = A().state.project;
    if (!p) { A().toast("Open or import a project first.", "warn"); return; }
    const sum = await A().api(`/api/projects/${p.id}/review-summary`);
    A().openModal("Character Detection & Dubbing Review", (body) => {
      body.innerHTML = `
        <div class="grid-3" style="margin-bottom:14px;">
          <div class="studio-card" style="margin:0;text-align:center;">
            <div class="small muted">Original Speakers</div>
            <div style="font-size:24px;font-weight:800;">${sum.original_speakers}</div>
            <div class="small muted">♀ ${sum.female_speakers} Female · ♂ ${sum.male_speakers} Male · ❓ ${sum.uncertain_speakers} Uncertain</div>
          </div>
          <div class="studio-card" style="margin:0;text-align:center;">
            <div class="small muted">Translated Segments</div>
            <div style="font-size:24px;font-weight:800;">${sum.translated_segments} / ${sum.total_segments}</div>
            <div class="small muted">${sum.voiced_segments} voiced · ${sum.overlapping_segments} overlaps</div>
          </div>
          <div class="studio-card" style="margin:0;text-align:center;">
            <div class="small muted">Assigned Voice Characters</div>
            <div style="font-size:24px;font-weight:800;color:${sum.ready_for_dub ? "var(--ok)" : "var(--warn)"};">${sum.assigned_voices} / ${sum.original_speakers}</div>
            <div class="small muted">Confidence: ${sum.confidence_breakdown.high} High · ${sum.confidence_breakdown.medium} Med · ${sum.confidence_breakdown.low} Low</div>
          </div>
        </div>

        ${
          sum.uncertain_speakers > 0 || sum.incompatible_speakers > 0 || sum.unassigned_speakers > 0
            ? `<div class="compat-warning" style="margin-bottom:14px;">
                 <strong>⚠ Review Required Before Final Dubbing:</strong>
                 ${sum.uncertain_speakers ? `${sum.uncertain_speakers} uncertain gender speaker(s). ` : ""}
                 ${sum.unassigned_speakers ? `${sum.unassigned_speakers} unassigned speaker(s). ` : ""}
                 ${sum.incompatible_speakers ? `${sum.incompatible_speakers} incompatible voice assignment(s). ` : ""}
                 Confirm or adjust them in Speaker Manager before generating final audio.
               </div>`
            : `<div class="studio-card" style="border-color:var(--ok);margin-bottom:14px;">
                 <strong style="color:var(--ok);">✓ All Detected Speakers Verified &amp; Matched</strong> — Consistent AI voice characters are assigned and ready.
               </div>`
        }

        <table class="seg-table" style="margin-bottom:14px;">
          <thead><tr><th>Speaker</th><th>Presentation &amp; Conf</th><th>Timeline</th><th>Assigned AI Voice</th><th>Status</th></tr></thead>
          <tbody>
            ${(sum.speakers || []).map((s) => `
              <tr>
                <td><strong>${esc(s.display_name)}</strong><div class="small muted">${esc(s.voice_characteristics?.tone_summary || "")} · ${s.avg_pitch_hz || 0}Hz</div></td>
                <td>
                  <span class="tag ${s.gender === "female" ? "tag-female" : s.gender === "male" ? "tag-male" : "tag-warn"}">${esc(s.gender)}</span>
                  <span class="tag ${s.confidence_level === "high" ? "tag-ok" : s.confidence_level === "medium" ? "tag-accent" : "tag-warn"}">${esc(s.confidence_level)} ${Math.round((s.gender_confidence || 0) * 100)}%</span>
                </td>
                <td class="small mono">${A().formatDuration(s.first_appearance)} → ${A().formatDuration(s.last_appearance)}<div class="muted">${s.segment_count} lines (${Math.round(s.total_duration)}s)</div></td>
                <td><strong>${esc(s.assigned_character_name || (s.reference_audio_path ? "VoxCPM2 Original Clone" : "Unassigned"))}</strong><div class="small muted">${esc(s.voice_engine)}</div></td>
                <td><span class="tag ${s.assignment_status === "assigned" && !s.needs_review ? "tag-ok" : "tag-warn"}">${esc(s.assignment_status)}</span></td>
              </tr>`).join("")}
          </tbody>
        </table>

        <div class="toolbar" style="justify-content:flex-end;margin:0;">
          <button class="btn" id="rv-edit-spk">🗣 Edit Speakers</button>
          <button class="btn btn-primary" id="rv-gen-voices">✨ Approve &amp; Generate Voices</button>
          <button class="btn btn-primary" id="rv-go-export">🚀 Proceed to Export</button>
        </div>
      `;
      document.getElementById("rv-edit-spk").onclick = () => { A().closeModal(); A().activateStep("voice"); };
      document.getElementById("rv-gen-voices").onclick = async () => {
        await A().saveProjectConfig({ review_approved: true });
        A().closeModal();
        const job = await A().api(`/api/projects/${p.id}/generate-voices`, { method: "POST", body: { only_missing: false } });
        A().trackJob(job);
      };
      document.getElementById("rv-go-export").onclick = () => { A().closeModal(); A().activateStep("export"); };
    });
  }

  async function openTtsDebugLogModal() {
    const p = A().state.project;
    if (!p) { A().toast("Open a project first.", "warn"); return; }
    const [valRep, logRep] = await Promise.all([
      A().api(`/api/projects/${p.id}/assignments/validate`),
      A().api(`/api/projects/${p.id}/tts-debug-log?limit=150`),
    ]);
    const rows = logRep.entries || [];
    A().openModal("TTS Voice Assignment & Debug Inspector", (body) => {
      body.innerHTML = `
        <div class="studio-card" style="margin-bottom:12px;">
          <div class="section-heading"><span>Pre-Generation Validation</span><span class="tag ${valRep.valid ? "tag-ok" : "tag-warn"}">${valRep.valid ? "✓ All Valid" : `⚠ ${valRep.invalid_segments} Blocked`}</span></div>
          <div class="small muted">Valid Segments: <strong>${valRep.valid_segments} / ${valRep.total_segments}</strong> · Primary Engine: <strong>Standard TTS (edge_tts)</strong> · Secondary Engine: <strong>VoxCPM2</strong></div>
        </div>
        ${
          rows.length === 0
            ? `<div class="muted" style="padding:18px;text-align:center;">No voice generation log entries yet. Generate voices or preview segments to record audit traces.</div>`
            : `<div style="max-height:420px;overflow:auto;">
                <table class="seg-table">
                  <thead><tr><th>Seg</th><th>Speaker</th><th>Character</th><th>Engine &amp; Voice/Ref</th><th>Valid / Status</th><th>Time</th><th>Reason / Error</th></tr></thead>
                  <tbody>
                    ${rows.map((r) => `
                      <tr>
                        <td class="mono">#${r.segment_id}</td>
                        <td><strong>${esc(r.speaker_id)}</strong><div class="small muted">${esc(r.speaker_gender)}</div></td>
                        <td>${esc(r.character_name)}<div class="small muted">${esc(r.character_id)}</div></td>
                        <td class="small"><strong>${esc(r.selected_engine)}</strong><div class="muted">${esc((r.voice_reference || "").split(/[\\/]/).pop() || "-")}</div></td>
                        <td><span class="tag ${r.generation_status === "voiced" ? "tag-ok" : "tag-err"}">${esc(r.validation_status)} / ${esc(r.generation_status)}</span></td>
                        <td class="mono small">${r.processing_time_ms}ms</td>
                        <td class="small">${esc(r.error_message || r.selection_reason)}</td>
                      </tr>`).join("")}
                  </tbody>
                </table>
               </div>`
        }
      `;
    });
  }

  function openClearWorkspaceDialog() {
    const p = A().state.project;
    A().openModal("Clear Current Workspace?", (body) => {
      body.innerHTML = `
        <p style="font-size:14px;margin:0 0 12px;">
          This will clear the current editing session and remove the loaded video and temporary editing content from the workspace.
        </p>
        <div class="studio-card" style="border-color:var(--ok);margin-bottom:16px;">
          <strong style="color:var(--ok);">Safe — Will NOT Be Deleted:</strong>
          <div class="small muted" style="margin-top:4px;">
            Saved projects, Voice Character Library, cloned voice profiles, templates, application settings, workspace layouts, original video files, and exported videos remain untouched.
          </div>
        </div>
        <div class="toolbar" style="justify-content:flex-end;margin:0;gap:8px;">
          <button class="btn" id="cw-cancel">Cancel</button>
          ${p ? `<button class="btn btn-primary" id="cw-save-clear">💾 Save &amp; Clear</button>` : ""}
          <button class="btn btn-danger" id="cw-nosave-clear">🧹 Clear Without Saving</button>
        </div>
      `;
      document.getElementById("cw-cancel").onclick = () => A().closeModal();
      document.getElementById("cw-save-clear")?.addEventListener("click", async (e) => {
        e.target.disabled = true;
        try {
          await A().clearWorkspaceSession(true);
          A().closeModal();
          A().toast("Project saved and workspace cleared — ready for a new video!", "ok");
        } catch (err) { A().toast(`Clear failed: ${err.message}`, "err"); e.target.disabled = false; }
      });
      document.getElementById("cw-nosave-clear").onclick = async (e) => {
        e.target.disabled = true;
        try {
          await A().clearWorkspaceSession(false);
          A().closeModal();
          A().toast("Workspace cleared — ready for a new video!", "ok");
        } catch (err) { A().toast(`Clear failed: ${err.message}`, "err"); e.target.disabled = false; }
      };
    });
  }

  async function openAudioQcModal() {
    const p = A().state.project;
    if (!p) { A().toast("Open a project first.", "warn"); return; }
    A().openModal("🩺 Pre-Export Audio Quality Control (QC) Report", async (body) => {
      body.innerHTML = `<div class="muted" style="padding:16px;">Analyzing peaks, clipping, loudness, overlaps, sync drift, duplicates &amp; stem isolation...</div>`;
      try {
        const rep = await A().api(`/api/projects/${p.id}/audio/qc-report`);
        const s = rep.summary || {};
        const gradeCls = rep.grade === "PASS" ? "tag-ok" : rep.grade === "WARN" ? "tag-warn" : "tag-err";
        body.innerHTML = `
          <div class="studio-card" style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
            <div>
              <div style="font-size:15px;font-weight:700;">Overall Audio QC: <span class="tag ${gradeCls}">${esc(rep.grade)} (${rep.score}/100)</span></div>
              <div class="small muted" style="margin-top:4px;">
                Mode: <strong>${s.original_dialogue_mode === "background" ? "Mode B (Original Voice Background)" : "Mode A (Original Voice Removed)"}</strong> ·
                Separation: <strong>${esc(s.separation_method || "pending")}</strong>
              </div>
            </div>
            <button class="btn btn-sm" id="qc-refresh">🔄 Re-Check</button>
          </div>

          <div class="grid-4" style="gap:8px;margin-bottom:12px;">
            <div class="studio-card" style="margin:0;padding:8px 10px;"><div class="small muted">Voiced Clips</div><strong>${s.voiced_segments || 0} / ${s.total_segments || 0}</strong></div>
            <div class="studio-card" style="margin:0;padding:8px 10px;"><div class="small muted">Peak / Est. LUFS</div><strong>${s.peak_db ?? "--"} dB / ${s.est_lufs ?? "--"} LUFS</strong></div>
            <div class="studio-card" style="margin:0;padding:8px 10px;"><div class="small muted">Sync Overflows</div><strong style="color:${(s.sync_overflows || 0) > 0 ? "var(--warn)" : "var(--ok)"}">${s.sync_overflows || 0}</strong></div>
            <div class="studio-card" style="margin:0;padding:8px 10px;"><div class="small muted">Dup Files / Text</div><strong>${s.duplicate_files || 0} / ${s.duplicate_text_suspects || 0}</strong></div>
          </div>

          <div class="section-heading"><span>Diagnostic Findings (${(rep.issues || []).length})</span></div>
          ${
            (rep.issues || []).length === 0
              ? `<div class="studio-card" style="border-color:var(--ok);color:var(--ok);">✅ No audio quality, overlap, clipping, or routing issues detected! Ready for professional export.</div>`
              : (rep.issues || []).map((it) => `
                  <div class="studio-card" style="margin-bottom:8px;border-left:3px solid ${it.severity === "error" ? "var(--err)" : it.severity === "warning" ? "var(--warn)" : "var(--accent)"};">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                      <strong>${esc(it.title)}</strong>
                      <span class="tag ${it.severity === "error" ? "tag-err" : it.severity === "warning" ? "tag-warn" : "tag-accent"}">${esc(it.severity.toUpperCase())}</span>
                    </div>
                    <div class="small" style="margin-top:4px;">${esc(it.detail)}</div>
                    ${it.recommendation ? `<div class="small muted" style="margin-top:4px;">💡 ${esc(it.recommendation)}</div>` : ""}
                  </div>`).join("")
          }

          ${
            (rep.flagged_segments || []).length
              ? `<div class="section-heading" style="margin-top:12px;"><span>Flagged Segments (${rep.flagged_segments.length}) — Preview &amp; Verify</span></div>
                 <div style="max-height:240px;overflow:auto;">
                   <table class="seg-table">
                     <thead><tr><th>#</th><th>Time</th><th>Dialogue</th><th>QC Notes</th><th>Preview</th></tr></thead>
                     <tbody>
                       ${rep.flagged_segments.map((f) => `
                         <tr>
                           <td><strong>#${f.segment_id}</strong></td>
                           <td class="mono small">${A().formatDuration(f.start, true)}</td>
                           <td class="small">${esc(f.text)}</td>
                           <td class="small">${f.reasons.map((r) => `<span class="tag tag-warn">${esc(r)}</span>`).join(" ")}</td>
                           <td style="white-space:nowrap;">
                             <button class="btn btn-xs" data-qc-orig="${f.segment_id}">▶ Orig</button>
                             ${f.has_audio ? `<button class="btn btn-xs btn-primary" data-qc-dub="${f.segment_id}">🔊 Dub</button>` : ""}
                           </td>
                         </tr>`).join("")}
                     </tbody>
                   </table>
                 </div>`
              : ""
          }
        `;
        document.getElementById("qc-refresh")?.addEventListener("click", () => openAudioQcModal());
        body.querySelectorAll("[data-qc-orig]").forEach((b) => {
          b.onclick = () => A().playAudioUrl(`/api/projects/${p.id}/segments/${b.dataset.qcOrig}/orig-audio`, `QC Original #${b.dataset.qcOrig}`);
        });
        body.querySelectorAll("[data-qc-dub]").forEach((b) => {
          b.onclick = () => A().playAudioUrl(`/api/projects/${p.id}/segments/${b.dataset.qcDub}/voice-audio`, `QC Dubbed #${b.dataset.qcDub}`);
        });
      } catch (err) {
        body.innerHTML = `<div class="compat-warning">Failed to load Audio QC Report: ${esc(err.message)}</div>`;
      }
    });
  }

  async function openCacheManagerModal() {
    const p = A().state.project;
    A().openModal("🗄 Cache & Project Data Manager", async (body) => {
      body.innerHTML = `<div class="muted" style="padding:16px;">Calculating safe-to-clear cache storage...</div>`;
      const loadInfo = async () => {
        const q = p ? `?project_id=${encodeURIComponent(p.id)}` : "";
        const info = await A().api(`/api/cache/info${q}`);
        body.innerHTML = `
          <div class="studio-card" style="border-color:var(--ok);margin-bottom:12px;">
            <strong style="color:var(--ok);">Safe Storage Isolation</strong>
            <div class="small muted" style="margin-top:4px;">${esc(info.safe_note)}</div>
          </div>

          <div class="grid-2" style="gap:10px;margin-bottom:12px;">
            <div class="studio-card" style="margin:0;">
              <div class="small muted">Selected Project Cache ${p ? `(${esc(p.name)})` : ""}</div>
              <div style="font-size:18px;font-weight:700;margin:4px 0;">${esc(info.project_cache_human || "0 B")}</div>
              <div class="small muted">${info.project_cache_files || 0} cache/temp file(s)</div>
            </div>
            <div class="studio-card" style="margin:0;">
              <div class="small muted">All Application Cache</div>
              <div style="font-size:18px;font-weight:700;margin:4px 0;">${esc(info.app_cache_human || "0 B")}</div>
              <div class="small muted">${info.app_cache_files || 0} cache/temp file(s)</div>
            </div>
          </div>

          <div class="studio-card" style="margin-bottom:10px;">
            <div class="section-heading"><span>A. Clear Cache</span></div>
            <label class="small" style="display:block;margin-bottom:8px;">
              <input type="checkbox" id="cm-stems" /> Also clear cached separated audio stems (vocals/BGM/SFX) for selected project
            </label>
            <div class="toolbar-group" style="gap:8px;">
              <button class="btn btn-sm btn-primary" id="cm-clr-proj" ${p ? "" : "disabled"}>🧹 Clear Project Cache (${esc(info.project_cache_human || "0 B")})</button>
              <button class="btn btn-sm btn-danger" id="cm-clr-all">🗑 Clear All App Cache (${esc(info.app_cache_human || "0 B")})</button>
            </div>
          </div>

          <div class="studio-card" style="margin-bottom:10px;">
            <div class="section-heading"><span>B. Clear Current Project Data</span></div>
            <div class="small muted" style="margin-bottom:8px;">
              Clears this project's transcription, translation, speakers, characters, scenes, and generated voice WAVs. Keeps original video, saved projects, Voice Library, templates, settings, and exports intact.
            </div>
            <button class="btn btn-sm btn-danger" id="cm-clr-data" ${p ? "" : "disabled"}>♻ Clear Current Project Data</button>
          </div>

          <div class="studio-card" style="margin-bottom:0;">
            <div class="section-heading"><span>C. Refresh &amp; Revalidate Project</span></div>
            <div class="small muted" style="margin-bottom:8px;">
              Reloads saved project data from disk, verifies source video/audio fingerprints, and strips any missing or foreign audio references.
            </div>
            <button class="btn btn-sm" id="cm-refresh" ${p ? "" : "disabled"}>🔄 Refresh Project Now</button>
          </div>
          <div id="cm-result" class="small" style="margin-top:10px;"></div>
        `;

        document.getElementById("cm-clr-proj")?.addEventListener("click", async () => {
          if (!confirm(`Clear ${info.project_cache_human} of cache & temporary files for "${p.name}"?`)) return;
          const res = await A().api("/api/cache/clear", {
            method: "POST",
            body: { scope: "project", project_id: p.id, clear_stems: document.getElementById("cm-stems")?.checked || false },
          });
          A().toast(`Cleared ${res.removed_files} file(s) (${res.freed_human})!`, "ok");
          await loadInfo();
        });
        document.getElementById("cm-clr-all")?.addEventListener("click", async () => {
          if (!confirm(`Clear ALL application cache (${info.app_cache_human}) across temporary & cache directories? Saved projects and Voice Library will NOT be deleted.`)) return;
          const res = await A().api("/api/cache/clear", { method: "POST", body: { scope: "all", project_id: p?.id || null } });
          A().toast(`Cleared all app cache: ${res.removed_files} file(s) (${res.freed_human})!`, "ok");
          await loadInfo();
        });
        document.getElementById("cm-clr-data")?.addEventListener("click", async () => {
          if (!confirm(`Clear current transcription, translation, voices, scenes & characters for "${p.name}"?\n\nYour original video, Voice Library, settings, and exports will NOT be deleted.`)) return;
          const res = await A().api(`/api/projects/${p.id}/clear-data`, { method: "POST" });
          A().state.project = res.project;
          A().state.lastMixStats = null;
          A().renderAll();
          A().toast(`Cleared project data (${res.result.removed_files} files, ${res.result.freed_human})! Ready to transcribe fresh.`, "ok");
          await loadInfo();
        });
        document.getElementById("cm-refresh")?.addEventListener("click", async () => {
          await A().refreshAndRevalidateProject();
          await loadInfo();
        });
      };
      try { await loadInfo(); }
      catch (err) { body.innerHTML = `<div class="compat-warning">Failed to inspect cache: ${esc(err.message)}</div>`; }
    });
  }

  function openSpeakerAcousticModal(result) {
    if (!result) return;
    const a = result.analysis || {};
    const af = a.acoustic_features || {};
    const pd = a.pitch_distribution || {};
    const vc = result.voice_characteristics || {};
    const pm = Math.round(((a.masculine_prob ?? vc.masculine_prob ?? 0) * 100));
    const pf = Math.round(((a.feminine_prob ?? vc.feminine_prob ?? 0) * 100));
    const pc = Math.round(((a.child_prob ?? vc.child_prob ?? 0) * 100));
    const clsLbl = a.final_classification || vc.classification_label || "UNKNOWN";
    const conflicts = a.conflicting_segment_ids || vc.conflicting_segment_ids || [];
    A().openModal(`🔬 Neural Voice Analysis — ${result.display_name || result.speaker_id}`, (body) => {
      body.innerHTML = `
        <div class="studio-card" style="margin-bottom:10px;">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
            <div>
              <strong style="font-size:15px;">${esc(clsLbl)}</strong>
              <span class="tag ${a.confidence_level === "high" ? "tag-ok" : a.confidence_level === "medium" ? "tag-accent" : "tag-warn"}" style="margin-left:6px;">${a.confidence_pct ?? 50}% (${esc((a.confidence_level || "low").toUpperCase())})</span>
              ${result.locked ? `<span class="tag tag-ok" style="margin-left:6px;">🔒 Locked</span>` : ""}
            </div>
            <span class="tag">Est. Age ~${a.estimated_age ?? vc.estimated_age ?? "--"}y · ${esc(a.vocal_age_profile || "adult")}</span>
          </div>
          <div class="grid-3" style="gap:8px;margin-top:8px;">
            <div><div class="small muted">Masculine Prob</div><strong class="mono" style="color:#60a5fa;">${pm}% (${(a.masculine_prob ?? 0).toFixed(2)})</strong></div>
            <div><div class="small muted">Feminine Prob</div><strong class="mono" style="color:#f472b6;">${pf}% (${(a.feminine_prob ?? 0).toFixed(2)})</strong></div>
            <div><div class="small muted">Child Prob</div><strong class="mono">${pc}% (${(a.child_prob ?? 0).toFixed(2)})</strong></div>
          </div>
          <div class="small muted" style="margin-top:6px;">${esc(a.reason || "")}</div>
          ${conflicts.length ? `<div class="compat-warning" style="margin-top:8px;">⚠ ${conflicts.length} individual segment(s) conflicted with speaker classification and were flagged for review (IDs: ${conflicts.join(", ")}). Speaker identity was preserved.</div>` : ""}
        </div>
        <div class="grid-4" style="gap:8px;margin-bottom:10px;">
          <div class="studio-card" style="margin:0;padding:8px 10px;"><div class="small muted">F0 p25 / Median / p75</div><strong class="mono">${pd.p25_hz || vc.f0_p25_hz || 0} / ${pd.median_hz || af.f0_median_hz || 0} / ${pd.p75_hz || vc.f0_p75_hz || 0} Hz</strong></div>
          <div class="studio-card" style="margin:0;padding:8px 10px;"><div class="small muted">Formants F1/F2/F3</div><strong class="mono">${af.formant_f1_hz || vc.formant_f1_hz || 0} / ${af.formant_f2_hz || vc.formant_f2_hz || 0} / ${af.formant_f3_hz || vc.formant_f3_hz || 0} Hz</strong></div>
          <div class="studio-card" style="margin:0;padding:8px 10px;"><div class="small muted">Vocal Tract (VTL)</div><strong class="mono">${af.vtl_cm || vc.vtl_cm || 0} cm</strong></div>
          <div class="studio-card" style="margin:0;padding:8px 10px;"><div class="small muted">Usable Speech / Segs</div><strong class="mono">${a.usable_speech_sec ?? vc.usable_speech_sec ?? 0}s (${a.analyzed_segment_count ?? vc.analyzed_segment_count ?? 0} segs)</strong></div>
          <div class="studio-card" style="margin:0;padding:8px 10px;"><div class="small muted">HNR / H1–H2</div><strong class="mono">${af.hnr_db ?? vc.hnr_db ?? 0} dB / ${af.h1_h2_db ?? vc.h1_h2_db ?? 0} dB</strong></div>
          <div class="studio-card" style="margin:0;padding:8px 10px;"><div class="small muted">Estimated SNR</div><strong class="mono">${af.snr_db ?? vc.snr_db ?? 0} dB</strong></div>
          <div class="studio-card" style="margin:0;padding:8px 10px;"><div class="small muted">Model &amp; Version</div><strong class="small">${esc(a.model_name || vc.classifier_model || "wav2vec2")}</strong></div>
          <div class="studio-card" style="margin:0;padding:8px 10px;"><div class="small muted">Inference Time</div><strong class="mono">${a.processing_time_ms ?? vc.classification_time_ms ?? 0} ms (${esc(a.device || "cuda")})</strong></div>
        </div>
        <div class="small muted">Audio waveform analysis only — transcript text &amp; subtitles are never used to classify voice characteristics.</div>
      `;
    });
  }

  function openVoiceClassifierLabModal() {
    if (!window._voiceDiagHistory) window._voiceDiagHistory = [];
    A().openModal("🧪 Voice Characteristic Classifier — Diagnostic Testing Lab", (body) => {
      const renderLab = (lastRes) => {
        const hist = window._voiceDiagHistory || [];
        const labeled = hist.filter((h) => h.expected_label);
        let tpM = 0, fnM = 0, fpM = 0, tpF = 0, unkM = 0, unkF = 0;
        labeled.forEach((h) => {
          if (h.expected_label === "MASCULINE_SOUNDING") {
            if (h.final_classification === "MASCULINE_SOUNDING") tpM++;
            else if (h.final_classification === "FEMININE_SOUNDING") fnM++;
            else unkM++;
          } else if (h.expected_label === "FEMININE_SOUNDING") {
            if (h.final_classification === "FEMININE_SOUNDING") tpF++;
            else if (h.final_classification === "MASCULINE_SOUNDING") fpM++;
            else unkF++;
          }
        });
        const totM = tpM + fnM + unkM;
        const totF = tpF + fpM + unkF;
        const precM = (tpM + fpM) ? ((tpM / (tpM + fpM)) * 100).toFixed(1) : "--";
        const recM = totM ? ((tpM / totM) * 100).toFixed(1) : "--";
        const precF = (tpF + fnM) ? ((tpF / (tpF + fnM)) * 100).toFixed(1) : "--";
        const recF = totF ? ((tpF / totF) * 100).toFixed(1) : "--";

        body.innerHTML = `
          <div class="studio-card" style="margin-bottom:10px;">
            <div class="grid-3" style="gap:8px;align-items:end;">
              <div class="field" style="margin:0;">
                <label>Upload Original Audio / Video Sample</label>
                <input type="file" id="vcl-file" accept="audio/*,video/*" />
              </div>
              <div class="field" style="margin:0;">
                <label>Manual Ground-Truth Label (Test Mode)</label>
                <select id="vcl-exp">
                  <option value="">None (Inspect Only)</option>
                  <option value="MASCULINE_SOUNDING">MASCULINE_SOUNDING</option>
                  <option value="FEMININE_SOUNDING">FEMININE_SOUNDING</option>
                  <option value="UNKNOWN">UNKNOWN</option>
                </select>
              </div>
              <div>
                <button class="btn btn-primary" id="vcl-run" style="width:100%;">🔬 Analyze Sample</button>
              </div>
            </div>
            <div id="vcl-status" class="small muted" style="margin-top:6px;">
              Uses Silero VAD + pretrained <strong>audeering/wav2vec2-large-robust-24-ft-age-gender</strong> + full F0/F1/F2/F3/VTL/HNR acoustics directly on raw 16 kHz audio.
            </div>
          </div>

          ${
            lastRes
              ? (() => {
                  const pm = (lastRes.masculine_prob * 100).toFixed(1);
                  const pf = (lastRes.feminine_prob * 100).toFixed(1);
                  const pc = (lastRes.child_prob * 100).toFixed(1);
                  const af = lastRes.acoustic_features || {};
                  const pd = lastRes.pitch_distribution || {};
                  const segs = lastRes.detected_speech_segments || [];
                  const ph = lastRes.pitch_histogram || [];
                  const clsCls = lastRes.final_classification === "MASCULINE_SOUNDING" ? "tag-male" : lastRes.final_classification === "FEMININE_SOUNDING" ? "tag-female" : "tag-warn";
                  return `
                    <div class="studio-card" style="margin-bottom:10px;">
                      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
                        <div>
                          <strong>${esc(lastRes.filename || "Sample")}</strong>
                          <span class="tag ${clsCls}" style="margin-left:6px;">${esc(lastRes.final_classification)}</span>
                          ${lastRes.expected_label ? `<span class="tag ${lastRes.verification_match ? "tag-ok" : "tag-err"}" style="margin-left:6px;">${lastRes.verification_match ? "✅ MATCH" : "❌ MISMATCH"} vs ${esc(lastRes.expected_label)}</span>` : ""}
                        </div>
                        <span class="small mono muted">${esc(lastRes.model_name)} (${esc(lastRes.model_version)}) · ${lastRes.processing_time_ms}ms · ${esc(lastRes.device)}</span>
                      </div>

                      <canvas id="vcl-wave" width="760" height="74" style="width:100%;height:74px;background:rgba(15,23,42,0.55);border-radius:6px;margin-bottom:8px;"></canvas>

                      <div class="grid-3" style="gap:8px;margin-bottom:8px;">
                        <div class="studio-card" style="margin:0;padding:8px;">
                          <div class="small muted">Masculine Probability</div>
                          <div style="font-size:18px;font-weight:700;color:#60a5fa;">${pm}% <span class="small mono">(${lastRes.masculine_prob.toFixed(3)})</span></div>
                          <div style="height:6px;background:rgba(255,255,255,0.1);border-radius:4px;margin-top:4px;"><div style="height:100%;width:${pm}%;background:#3b82f6;border-radius:4px;"></div></div>
                        </div>
                        <div class="studio-card" style="margin:0;padding:8px;">
                          <div class="small muted">Feminine Probability</div>
                          <div style="font-size:18px;font-weight:700;color:#f472b6;">${pf}% <span class="small mono">(${lastRes.feminine_prob.toFixed(3)})</span></div>
                          <div style="height:6px;background:rgba(255,255,255,0.1);border-radius:4px;margin-top:4px;"><div style="height:100%;width:${pf}%;background:#ec4899;border-radius:4px;"></div></div>
                        </div>
                        <div class="studio-card" style="margin:0;padding:8px;">
                          <div class="small muted">Child Prob / Est. Age</div>
                          <div style="font-size:18px;font-weight:700;">${pc}% · ~${lastRes.estimated_age}y</div>
                          <div class="small muted">${lastRes.usable_speech_sec}s clean / ${lastRes.original_duration_sec}s total (${lastRes.original_sample_rate_hz}Hz)</div>
                        </div>
                      </div>

                      <div class="grid-4" style="gap:6px;margin-bottom:8px;">
                        <div class="studio-card" style="margin:0;padding:6px 8px;"><div class="small muted">F0 p10/p50/p90</div><strong class="mono small">${pd.p10_hz || 0} / ${pd.median_hz || 0} / ${pd.p90_hz || 0} Hz</strong></div>
                        <div class="studio-card" style="margin:0;padding:6px 8px;"><div class="small muted">Formants F1/F2/F3</div><strong class="mono small">${af.formant_f1_hz || 0}/${af.formant_f2_hz || 0}/${af.formant_f3_hz || 0} Hz</strong></div>
                        <div class="studio-card" style="margin:0;padding:6px 8px;"><div class="small muted">VTL / HNR / H1–H2</div><strong class="mono small">${af.vtl_cm || 0}cm · ${af.hnr_db ?? 0}dB · ${af.h1_h2_db ?? 0}dB</strong></div>
                        <div class="studio-card" style="margin:0;padding:6px 8px;"><div class="small muted">Chest Ratio / SNR</div><strong class="mono small">${af.low_hi_f0_ratio ?? 0} · ${af.snr_db ?? 0} dB</strong></div>
                      </div>

                      ${
                        ph.length
                          ? `<div class="small muted" style="margin-bottom:4px;">Pitch Distribution (Hz): ${ph.map((b) => `<span class="tag">${b.range_hz}Hz: ${b.pct}%</span>`).join(" ")}</div>`
                          : ""
                      }

                      <details>
                        <summary style="cursor:pointer;font-weight:600;font-size:12px;">Detected Speech Segments (${segs.length})</summary>
                        <div style="max-height:150px;overflow:auto;margin-top:6px;">
                          <table class="seg-table">
                            <thead><tr><th>#</th><th>Time</th><th>Speech</th><th>SNR</th><th>P(M)</th><th>P(F)</th><th>P(C)</th></tr></thead>
                            <tbody>
                              ${segs.map((sg) => `
                                <tr>
                                  <td>#${sg.segment_id}</td>
                                  <td class="mono small">${sg.start}s–${sg.end}s</td>
                                  <td class="mono small">${sg.usable_speech_sec}s</td>
                                  <td class="mono small">${sg.snr_db} dB</td>
                                  <td class="mono small">${(sg.masculine_prob * 100).toFixed(1)}%</td>
                                  <td class="mono small">${(sg.feminine_prob * 100).toFixed(1)}%</td>
                                  <td class="mono small">${(sg.child_prob * 100).toFixed(1)}%</td>
                                </tr>`).join("")}
                            </tbody>
                          </table>
                        </div>
                      </details>
                    </div>`;
                })()
              : ""
          }

          ${
            labeled.length
              ? `<div class="studio-card" style="margin:0;">
                   <div class="section-heading"><span>📊 Manual Verification Session Metrics (${labeled.length} labeled sample(s))</span><button class="btn btn-xs" id="vcl-clr-hist">Clear</button></div>
                   <div class="grid-4" style="gap:6px;">
                     <div class="small">M Precision / Recall: <strong>${precM}% / ${recM}%</strong></div>
                     <div class="small">F Precision / Recall: <strong>${precF}% / ${recF}%</strong></div>
                     <div class="small">False M→F: <strong>${fnM}/${totM}</strong></div>
                     <div class="small">False F→M: <strong>${fpM}/${totF}</strong></div>
                   </div>
                 </div>`
              : ""
          }
        `;

        // Draw waveform canvas + highlight detected VAD speech regions
        if (lastRes && Array.isArray(lastRes.waveform_peaks)) {
          const cv = document.getElementById("vcl-wave");
          if (cv) {
            const ctx = cv.getContext("2d");
            const W = cv.width, H = cv.height;
            ctx.clearRect(0, 0, W, H);
            const dur = Math.max(0.1, lastRes.original_duration_sec || 1);
            ctx.fillStyle = "rgba(59,130,246,0.18)";
            (lastRes.detected_speech_segments || []).forEach((sg) => {
              const x0 = (sg.start / dur) * W;
              const x1 = (sg.end / dur) * W;
              ctx.fillRect(x0, 0, Math.max(2, x1 - x0), H);
            });
            const pks = lastRes.waveform_peaks;
            const bw = W / Math.max(1, pks.length);
            ctx.fillStyle = "#93c5fd";
            pks.forEach((v, idx) => {
              const bh = Math.max(2, v * (H - 8));
              ctx.fillRect(idx * bw, (H - bh) / 2, Math.max(1, bw - 1), bh);
            });
          }
        }

        document.getElementById("vcl-clr-hist")?.addEventListener("click", () => { window._voiceDiagHistory = []; renderLab(lastRes); });
        document.getElementById("vcl-run").onclick = async () => {
          const inp = document.getElementById("vcl-file");
          if (!inp?.files?.length) { A().toast("Choose an audio or video file first.", "warn"); return; }
          const exp = document.getElementById("vcl-exp").value;
          const btn = document.getElementById("vcl-run");
          const st = document.getElementById("vcl-status");
          btn.disabled = true;
          st.textContent = "Running Silero VAD + Wav2Vec2 neural voice classifier + acoustic analysis...";
          try {
            const fd = new FormData();
            fd.append("file", inp.files[0]);
            const resp = await fetch(`/api/diagnostics/classify-voice-audio?expected_label=${encodeURIComponent(exp)}`, { method: "POST", body: fd });
            const data = await resp.json();
            if (!resp.ok) throw new Error(data.detail || "Classification failed");
            window._voiceDiagHistory.push(data);
            renderLab(data);
          } catch (err) {
            A().toast(err.message, "err");
            st.textContent = `Error: ${err.message}`;
            btn.disabled = false;
          }
        };
      };
      renderLab(window._voiceDiagHistory[window._voiceDiagHistory.length - 1] || null);
    });
  }

  async function openAudioValidationReportModal() {
    const p = A().state.project;
    if (!p) { A().toast("Open a project first.", "warn"); return; }
    A().openModal("🔬 Real Audio Validation & Pre-Translation Verification Report", async (body) => {
      body.innerHTML = `<div class="muted" style="padding:16px;">Analyzing real audio duration, VAD speech regions, suspicious gaps, and speaker acoustic features...</div>`;
      try {
        const rep = await A().api(`/api/projects/${p.id}/audio-validation-report?recompute=true`);
        const gaps = rep.suspicious_speech_gaps || [];
        const spks = rep.speaker_classification_results || [];
        const errs = rep.processing_errors || [];
        const segs = rep.segment_verifications || [];

        body.innerHTML = `
          ${rep.audio_quality_warning ? `<div class="compat-warning" style="margin-bottom:10px;"><strong>⚠ Audio / Coverage Notice:</strong> ${esc(rep.audio_quality_warning)}</div>` : ""}

          <div class="grid-4" style="gap:8px;margin-bottom:10px;">
            <div class="studio-card" style="margin:0;padding:8px 10px;"><div class="small muted">1. Audio Duration</div><strong>${A().formatDuration(rep.original_audio_duration_sec || 0, true)}</strong></div>
            <div class="studio-card" style="margin:0;padding:8px 10px;"><div class="small muted">2. Sample Rate</div><strong>${rep.audio_sample_rate_hz || 0} Hz</strong></div>
            <div class="studio-card" style="margin:0;padding:8px 10px;"><div class="small muted">3. VAD Speech</div><strong>${rep.vad_speech_duration_sec || 0}s (${rep.speech_coverage_pct || 0}% cov)</strong></div>
            <div class="studio-card" style="margin:0;padding:8px 10px;"><div class="small muted">4. VAD Regions</div><strong>${rep.total_detected_speech_segments || 0}</strong></div>
            <div class="studio-card" style="margin:0;padding:8px 10px;"><div class="small muted">5. ASR Segments</div><strong>${rep.total_asr_segments || 0} (${rep.manually_verified_count || 0} verified)</strong></div>
            <div class="studio-card" style="margin:0;padding:8px 10px;"><div class="small muted">6. Suspicious Gaps</div><strong style="color:${gaps.length > 0 ? "var(--warn)" : "var(--ok)"}">${rep.suspicious_speech_gaps_count || 0}</strong></div>
            <div class="studio-card" style="margin:0;padding:8px 10px;"><div class="small muted">7. Low-Conf / Overlap</div><strong style="color:${(rep.low_confidence_segments_count || 0) > 0 ? "var(--warn)" : "var(--ok)"}">${rep.low_confidence_segments_count || 0} / ${rep.overlapping_segments_count || 0} ov</strong></div>
            <div class="studio-card" style="margin:0;padding:8px 10px;"><div class="small muted">9. Status / Unknown</div><strong style="color:${rep.verification_status === "verified" ? "var(--ok)" : "var(--warn)"}">${esc((rep.verification_status || "review").toUpperCase())} · ${rep.unknown_speakers_count || 0} unk</strong></div>
          </div>

          ${
            (rep.completeness_timeline || []).length && (rep.original_audio_duration_sec || 0) > 0
              ? `<div class="studio-card" style="padding:8px 10px;margin-bottom:10px;">
                   <div class="section-heading" style="margin-bottom:6px;"><span>Transcription Completeness Timeline</span><span class="small muted">${A().formatDuration(rep.transcribed_speech_duration_sec || 0, true)} transcribed / ${A().formatDuration(rep.vad_speech_duration_sec || 0, true)} speech</span></div>
                   <div style="display:flex;height:18px;border-radius:5px;overflow:hidden;border:1px solid var(--border);background:#0f172a;">
                     ${(rep.completeness_timeline || []).map((blk) => {
                       const pct = Math.max(0.4, ((blk.end - blk.start) / Math.max(0.1, rep.original_audio_duration_sec)) * 100);
                       const colMap = {
                         detected_speech: "#22c55e",
                         manually_verified: "#06b6d4",
                         overlapping_dialogue: "#a855f7",
                         uncertain_speech: "#f59e0b",
                         background_audio: "#3b82f6",
                         silence: "#1e293b",
                       };
                       return `<div style="width:${pct.toFixed(2)}%;background:${colMap[blk.category] || "#334155"};" title="${esc(blk.category)}: ${blk.start}s–${blk.end}s"></div>`;
                     }).join("")}
                   </div>
                   <div class="toolbar-group small muted" style="gap:10px;margin-top:6px;flex-wrap:wrap;font-size:11px;">
                     <span><span style="color:#22c55e;">■</span> Detected Speech</span>
                     <span><span style="color:#06b6d4;">■</span> Manually Verified</span>
                     <span><span style="color:#a855f7;">■</span> Overlapping</span>
                     <span><span style="color:#f59e0b;">■</span> Uncertain / Gap</span>
                     <span><span style="color:#3b82f6;">■</span> Background Audio</span>
                     <span><span style="color:#475569;">■</span> Silence</span>
                   </div>
                 </div>`
              : ""
          }

          <div class="section-heading"><span>8. Speaker Acoustic Classification Results (${spks.length})</span><button class="btn btn-xs" id="avr-refresh">🔄 Re-Run</button></div>
          <div style="overflow:auto;margin-bottom:10px;">
            <table class="seg-table">
              <thead><tr><th>Speaker</th><th>Detected → Effective</th><th>Conf</th><th>F0 p50 / p25</th><th>LPC F3</th><th>Low/Hi F0</th><th>Lines</th><th>Assigned</th></tr></thead>
              <tbody>
                ${spks.map((s) => `
                  <tr>
                    <td><strong>${esc(s.display_name)}</strong> <span class="mono small muted">${esc(s.speaker_id)}</span></td>
                    <td><span class="tag">${esc(s.detected_gender)}</span> → <span class="tag ${s.effective_gender === "male" ? "tag-male" : s.effective_gender === "female" ? "tag-female" : "tag-warn"}">${esc(s.effective_gender)}</span>${s.manual_override ? ` <span class="tag tag-accent">Manual</span>` : ""}</td>
                    <td>${Math.round((s.confidence || 0) * 100)}% (${esc(s.confidence_level || "")})</td>
                    <td class="mono small">${s.avg_pitch_hz || 0}Hz / ${s.f0_p25_hz || 0}Hz</td>
                    <td class="mono small">${s.lpc_f3_hz || 0}Hz</td>
                    <td class="mono small">${s.low_hi_f0_ratio ?? 0}</td>
                    <td>${s.segment_count} (${s.total_duration_sec}s)</td>
                    <td class="small">${esc(s.assigned_character || s.assignment_status)}</td>
                  </tr>`).join("") || `<tr><td colspan="8" class="muted">No speakers detected.</td></tr>`}
              </tbody>
            </table>
          </div>

          ${
            gaps.length
              ? `<div class="section-heading"><span>6. Suspicious Active-Speech Gaps (${gaps.length})</span></div>
                 <div style="max-height:160px;overflow:auto;margin-bottom:10px;">
                   <table class="seg-table">
                     <thead><tr><th>Start</th><th>End</th><th>Duration</th><th>SNR</th><th>Actions</th></tr></thead>
                     <tbody>
                       ${gaps.map((g) => `
                         <tr>
                           <td class="mono small">${A().formatDuration(g.start, true)}</td>
                           <td class="mono small">${A().formatDuration(g.end, true)}</td>
                           <td class="mono small">${round2(g.end - g.start)}s</td>
                           <td class="mono small">${g.snr_db} dB</td>
                           <td style="white-space:nowrap;">
                             <button class="btn btn-xs" data-gap-play="${g.start},${g.end}">▶ Play</button>
                             <button class="btn btn-xs btn-primary" data-gap-re="${g.start},${g.end}">🎙 Re-Transcribe</button>
                           </td>
                         </tr>`).join("")}
                     </tbody>
                   </table>
                 </div>`
              : ""
          }

          <div class="section-heading"><span>10. Processing Errors (${errs.length})</span></div>
          ${errs.length ? `<div class="compat-warning" style="margin-bottom:10px;">${errs.map((e) => `<div>• ${esc(e)}</div>`).join("")}</div>` : `<div class="small muted" style="margin-bottom:10px;">✅ Zero processing errors recorded.</div>`}

          <details>
            <summary style="cursor:pointer;font-weight:700;font-size:12.5px;">Pre-Translation Segment Verification Table (${rep.verified_segments_count || 0} verified / ${rep.needs_review_segments_count || 0} needs review)</summary>
            <div style="max-height:220px;overflow:auto;margin-top:8px;">
              <table class="seg-table">
                <thead><tr><th>#</th><th>Time</th><th>Speaker</th><th>Class</th><th>ASR Conf</th><th>Status</th><th>Original Transcript</th></tr></thead>
                <tbody>
                  ${segs.slice(0, 150).map((r) => `
                    <tr>
                      <td>#${r.segment_id}</td>
                      <td class="mono small">${A().formatDuration(r.start_time, true)}–${A().formatDuration(r.end_time, true)}</td>
                      <td class="mono small">${esc(r.speaker_id)}</td>
                      <td class="small">${esc(r.voice_classification)} (${Math.round((r.classification_confidence || 0) * 100)}%)</td>
                      <td class="mono small">${Math.round((r.asr_confidence || 0) * 100)}%</td>
                      <td><span class="tag ${r.verification_status === "verified" ? "tag-ok" : "tag-warn"}">${esc(r.verification_status)}</span></td>
                      <td class="small">${esc((r.original_transcript || "").slice(0, 90))}</td>
                    </tr>`).join("")}
                </tbody>
              </table>
            </div>
          </details>
        `;

        document.getElementById("avr-refresh")?.addEventListener("click", () => openAudioValidationReportModal());
        body.querySelectorAll("[data-gap-play]").forEach((b) => {
          b.onclick = () => {
            const [s, e] = b.dataset.gapPlay.split(",").map(Number);
            A().playAudioUrl(`/api/projects/${p.id}/audio/range-preview?start_sec=${s}&end_sec=${e}`, `Gap ${s}s–${e}s`);
          };
        });
        body.querySelectorAll("[data-gap-re]").forEach((b) => {
          b.onclick = async () => {
            const [s, e] = b.dataset.gapRe.split(",").map(Number);
            b.disabled = true;
            try {
              const res = await A().api(`/api/projects/${p.id}/transcribe-range`, { method: "POST", body: { start_sec: s, end_sec: e } });
              A().state.project = res.project;
              A().toast(`Recovered ${res.added} segment(s) in ${s}s–${e}s!`, "ok");
              W().refreshVisiblePanels(["transcription", "translation", "speaker_manager"]);
              openAudioValidationReportModal();
            } catch (err) { A().toast(err.message, "err"); b.disabled = false; }
          };
        });
      } catch (err) {
        body.innerHTML = `<div class="compat-warning">Failed to load Audio Validation Report: ${esc(err.message)}</div>`;
      }
    });
  }

  function updateTimelineClipBar() {
    const bar = document.getElementById("tl-clip-bar");
    const p = A().state.project;
    if (!bar || !p) return;
    const segs = p.segments || [];
    if (!segs.length) {
      bar.innerHTML = `<span class="small muted">Transcribe dialogue to use Timeline Clip Controls (Auto-Fit, Speed, Extend, Split, Merge, Move, Lock, Reset).</span>`;
      return;
    }
    const selId = A().state.selectedSegmentId || segs[0].id;
    const idx = segs.findIndex((s) => s.id === selId);
    const seg = idx >= 0 ? segs[idx] : segs[0];
    const nextSeg = idx >= 0 && idx + 1 < segs.length ? segs[idx + 1] : null;
    const origDur = Math.max(0, (seg.end || 0) - (seg.start || 0));
    const ttsDur = Number(seg.autofit_adjusted_duration || seg.voice_duration || 0);
    const diff = ttsDur > 0 ? ttsDur - origDur : 0;
    const spd = Number(seg.actual_playback_speed || seg.autofit_applied_speed || 1.0);
    const stTag = seg.timing_locked
      ? `<span class="tag tag-accent">🔒 Locked</span>`
      : seg.autofit_status === "OVERFLOW"
        ? `<span class="tag tag-err">⚠ Overflow +${Number(seg.autofit_overflow_sec || 0).toFixed(2)}s</span>`
        : seg.autofit_status === "AUTO-FITTED"
          ? `<span class="tag tag-accent">✓ Fitted ${spd.toFixed(2)}x</span>`
          : `<span class="tag tag-ok">✓ ${esc(seg.autofit_status || "Ready")}</span>`;

    bar.innerHTML = `
      <div class="toolbar-group" style="gap:5px;flex-wrap:wrap;">
        <span class="small mono"><strong>#${seg.id}</strong> ${seg.start.toFixed(1)}–${seg.end.toFixed(1)}s (${origDur.toFixed(1)}s${ttsDur > 0 ? ` → TTS ${ttsDur.toFixed(1)}s ${diff >= 0 ? "+" : ""}${diff.toFixed(1)}s` : ""})</span>
        ${stTag}
      </div>
      <div class="toolbar-group" style="gap:4px;flex-wrap:wrap;">
        <button class="btn btn-xs btn-primary" id="tlc-autofit" title="Auto-Fit selected voice to its timing window" ${seg.voice_audio_path ? "" : "disabled"}>🎯 Auto-Fit</button>
        <button class="btn btn-xs" id="tlc-regen" title="Re-Generate voice for selected segment">🔄 Re-Gen</button>
        <select id="tlc-speed" class="compact-select" style="height:24px;padding:1px 4px;font-size:11px;" title="Adjust Speaking Speed (Rubber Band Pitch-Preserved)" ${seg.voice_audio_path && !seg.timing_locked ? "" : "disabled"}>
          ${[0.85, 0.95, 1.0, 1.05, 1.1, 1.15, 1.25, 1.35, 1.5].map((v) => `<option value="${v}" ${Math.abs(spd - v) < 0.04 ? "selected" : ""}>${v.toFixed(2)}×</option>`).join("")}
        </select>
        <button class="btn btn-xs" id="tlc-extend" title="Extend dialogue window into safe silent gap" ${seg.timing_locked ? "disabled" : ""}>↔ Extend</button>
        <button class="btn btn-xs" id="tlc-split" title="Split dialogue safely at natural linguistic boundary">✂ Split</button>
        <button class="btn btn-xs" id="tlc-merge" title="Merge with next dialogue segment" ${nextSeg ? "" : "disabled"}>🔗 Merge</button>
        <button class="btn btn-xs" id="tlc-move-l" title="Move clip -200ms earlier" ${seg.timing_locked ? "disabled" : ""}>◀ -0.2s</button>
        <button class="btn btn-xs" id="tlc-move-r" title="Move clip +200ms later" ${seg.timing_locked ? "disabled" : ""}>+0.2s ▶</button>
        <button class="btn btn-xs ${seg.timing_locked ? "btn-warn" : ""}" id="tlc-lock" title="Lock / Unlock segment timing">${seg.timing_locked ? "🔓 Unlock" : "🔒 Lock"}</button>
        <button class="btn btn-xs" id="tlc-reset" title="Reset timing, speed & offset back to original">↩ Reset</button>
      </div>
    `;

    const refreshAfter = () => {
      updateTimelineClipBar();
      A().refreshTranslatedWaveform();
      W().refreshVisiblePanels(["transcription", "translation", "audio_editor"]);
    };

    document.getElementById("tlc-autofit")?.addEventListener("click", async () => {
      try {
        const job = await A().api(`/api/projects/${p.id}/autofit/run`, { method: "POST", body: { segment_ids: [seg.id] } });
        A().trackJob(job, refreshAfter);
      } catch (err) { A().toast(err.message, "err"); }
    });
    document.getElementById("tlc-regen")?.addEventListener("click", () => regenerateSingleSegment(seg.id));
    document.getElementById("tlc-speed")?.addEventListener("change", async (e) => {
      const val = parseFloat(e.target.value);
      try {
        const res = await A().api(`/api/projects/${p.id}/segments/${seg.id}/speed`, { method: "POST", body: { speed: val } });
        A().state.project = res.project;
        A().toast(`Applied ${res.measured_speed.toFixed(2)}× speed to #${seg.id} (${res.adjusted_duration.toFixed(2)}s)`, "ok");
        refreshAfter();
      } catch (err) { A().toast(err.message, "err"); }
    });
    document.getElementById("tlc-extend")?.addEventListener("click", async () => {
      try {
        const res = await A().api(`/api/projects/${p.id}/segments/${seg.id}/extend-window`, { method: "POST", body: {} });
        A().state.project = res.project;
        A().toast(res.added_sec > 0 ? `Extended #${seg.id} window by +${res.added_sec.toFixed(2)}s (to ${res.new_end.toFixed(2)}s)` : `No extra silent gap available after #${seg.id}`, res.added_sec > 0 ? "ok" : "info");
        refreshAfter();
      } catch (err) { A().toast(err.message, "err"); }
    });
    document.getElementById("tlc-split")?.addEventListener("click", () => splitSegment(seg.id));
    document.getElementById("tlc-merge")?.addEventListener("click", () => { if (nextSeg) mergeSegments(seg.id, nextSeg.id); });
    const nudge = async (deltaMs) => {
      try {
        const res = await A().api(`/api/projects/${p.id}/segments/${seg.id}/move-clip`, { method: "POST", body: { delta_ms: deltaMs } });
        A().state.project = res.project;
        A().toast(`Moved #${seg.id} to ${res.segment.start.toFixed(2)}s–${res.segment.end.toFixed(2)}s`, "ok");
        refreshAfter();
      } catch (err) { A().toast(err.message, "err"); }
    };
    document.getElementById("tlc-move-l")?.addEventListener("click", () => nudge(-200));
    document.getElementById("tlc-move-r")?.addEventListener("click", () => nudge(200));
    document.getElementById("tlc-lock")?.addEventListener("click", async () => {
      try {
        const res = await A().api(`/api/projects/${p.id}/segments/${seg.id}/timing-lock`, { method: "POST", body: {} });
        A().state.project = res.project;
        A().toast(`Segment #${seg.id} timing ${res.locked ? "locked 🔒" : "unlocked 🔓"}`, "info");
        refreshAfter();
      } catch (err) { A().toast(err.message, "err"); }
    });
    document.getElementById("tlc-reset")?.addEventListener("click", async () => {
      try {
        const res = await A().api(`/api/projects/${p.id}/segments/${seg.id}/reset-timing`, { method: "POST" });
        A().state.project = res.project;
        A().toast(`Reset #${seg.id} timing & speed back to original.`, "ok");
        refreshAfter();
      } catch (err) { A().toast(err.message, "err"); }
    });
  }

  async function openSyncValidationModal() {
    const p = A().state.project;
    if (!p) return;
    A().openModal("📊 Pre-Export Synchronization Validation Report", async (body) => {
      body.innerHTML = `<div class="muted">Validating timestamps, measured audio durations, overlaps, clipping &amp; BGM/SFX stems...</div>`;
      try {
        const rep = await A().api(`/api/projects/${p.id}/sync-report`);
        const ch = rep.checks || {};
        const checkItems = [
          ["valid_timestamps", "Valid Timestamps"],
          ["no_unintended_overlaps", "Zero Unintended Overlaps"],
          ["no_clipped_speech", "Zero Clipped Speech"],
          ["within_video_duration", "Inside Video Duration"],
          ["consistent_speakers", "Consistent Speakers"],
          ["clips_fit_windows", "Clips Fit Windows"],
          ["bgm_sfx_preserved", "BGM & SFX Preserved"],
        ];
        const rows = rep.segments || [];
        const stCls = (lbl) =>
          lbl === "Matched" || lbl === "Fitted" ? "tag-ok"
          : lbl === "Locked" ? "tag-accent"
          : "tag-err";

        body.innerHTML = `
          <div class="toolbar" style="justify-content:space-between;margin:0 0 10px;">
            <span class="tag ${rep.passed ? "tag-ok" : "tag-warn"}" style="font-size:12px;">
              ${rep.passed ? "✓ ALL 7 SYNC CHECKS PASSED" : "⚠ SYNC ADJUSTMENTS RECOMMENDED"}
            </span>
            <button class="btn btn-sm btn-primary" id="sv-repair-btn">🩺 Auto-Repair All Sync Issues</button>
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(175px,1fr));gap:6px;margin-bottom:12px;">
            ${checkItems.map(([k, lbl]) => `
              <div class="studio-card" style="padding:6px 8px;margin:0;display:flex;justify-content:space-between;align-items:center;">
                <span class="small">${esc(lbl)}</span>
                <span class="tag ${ch[k] ? "tag-ok" : "tag-err"}">${ch[k] ? "PASS" : "FAIL"}</span>
              </div>`).join("")}
          </div>
          <div style="max-height:330px;overflow:auto;">
            <table class="seg-table">
              <thead>
                <tr>
                  <th>Speaker</th><th>Segment</th><th>Original Duration</th><th>TTS Duration</th><th>Adjusted</th><th>Speed</th><th>Status</th>
                </tr>
              </thead>
              <tbody>
                ${rows.map((r) => `
                  <tr>
                    <td><strong>${esc(r.speaker_name || r.speaker_id)}</strong></td>
                    <td class="mono">#${r.segment_number}</td>
                    <td class="mono">${Number(r.original_duration ?? (r.original_end - r.original_start)).toFixed(2)}s</td>
                    <td class="mono">${Number(r.generated_duration || 0).toFixed(2)}s</td>
                    <td class="mono"><strong>${Number(r.final_duration || 0).toFixed(2)}s</strong></td>
                    <td class="mono ${r.exceeds_natural_limit ? "text-warn" : ""}">${Number(r.speed_adjustment || 1).toFixed(2)}×</td>
                    <td><span class="tag ${stCls(r.status_label)}">${esc(r.status_label || r.sync_status)}</span></td>
                  </tr>`).join("")}
              </tbody>
            </table>
          </div>
        `;
        document.getElementById("sv-repair-btn")?.addEventListener("click", async (ev) => {
          ev.target.disabled = true;
          try {
            const res = await A().api(`/api/projects/${p.id}/sync-report/repair`, { method: "POST" });
            A().state.project = res.project;
            A().toast(`Repaired ${res.report.repaired_missing_ids?.length || 0} missing + ${res.report.repaired_autofit_ids?.length || 0} overflow/clipped segments!`, "ok");
            A().refreshTranslatedWaveform();
            W().refreshVisiblePanels(["audio_editor", "translation", "transcription"]);
            openSyncValidationModal();
          } catch (err) { A().toast(err.message, "err"); ev.target.disabled = false; }
        });
      } catch (err) {
        body.innerHTML = `<div class="compat-warning">Failed to load Sync Report: ${esc(err.message)}</div>`;
      }
    });
  }

  function jumpToSegmentFromDashboard(segId, startSec) {
    A().closeModal();
    if (segId != null) {
      A().state.selectedSegmentId = segId;
      const seg = (A().state.project?.segments || []).find((s) => s.id === segId);
      if (seg) A().seekVideo(seg.start);
      W().refreshVisiblePanels(["transcription", "translation", "smart_inspector"]);
      setTimeout(() => {
        const row = document.querySelector(`[data-seg-id="${segId}"], [data-tl-row="${segId}"]`);
        if (row) row.scrollIntoView({ behavior: "smooth", block: "center" });
      }, 80);
    } else if (startSec != null) {
      A().seekVideo(startSec);
    }
  }

  async function openTargetedScanModal(defaultSegId) {
    const p = A().state.project;
    if (!p) return;
    const selSeg = (p.segments || []).find((s) => s.id === defaultSegId) || (p.segments || [])[0];
    A().openModal("🎯 Targeted Transcription Scan & Repair", (body) => {
      body.innerHTML = `
        <p class="small muted" style="margin-top:0;">Re-scan ONLY the problematic audio slice (±context margin) without reprocessing the full video. Compare diffs before accepting.</p>
        <div class="grid-2" style="gap:8px;margin-bottom:10px;">
          <div class="field"><label>Scan Mode</label>
            <select id="ts-mode">
              <option value="selected_segment">Selected Segment (#${selSeg?.id || 1})</option>
              <option value="all_unclear">All Unclear / Low-Confidence Segments</option>
              <option value="missing_speech">Missing Speech Gaps Only</option>
              <option value="custom_range">Custom Time Range (s)</option>
            </select>
          </div>
          <div class="field"><label>Context Margin (s)</label><input type="number" id="ts-margin" step="0.05" min="0.1" max="1.5" value="0.45" /></div>
          <div class="field"><label>Segment ID</label><input type="number" id="ts-segid" min="1" value="${selSeg?.id || 1}" /></div>
          <div class="field"><label>Custom Range Start → End (s)</label>
            <div style="display:flex;gap:6px;"><input type="number" id="ts-s" step="0.1" value="${selSeg?.start ?? 0}" style="width:50%;" /><input type="number" id="ts-e" step="0.1" value="${selSeg?.end ?? 5}" style="width:50%;" /></div>
          </div>
        </div>
        <div class="toolbar" style="margin:0 0 10px;">
          <button class="btn btn-sm btn-primary" id="ts-run">🔍 Scan Targeted Audio</button>
          <button class="btn btn-sm" id="ts-restore" title="Undo the last applied targeted repair on Segment ID">↩ Restore Previous (#${selSeg?.id || 1})</button>
        </div>
        <div id="ts-results" class="small muted">Choose a scan mode and click <strong>Scan Targeted Audio</strong>.</div>
      `;

      const renderDiffHtml = (diffs) => (diffs || []).map((d) => {
        if (d.op === "delete") return `<span style="background:rgba(239,68,68,0.22);text-decoration:line-through;padding:0 2px;border-radius:3px;">${esc(d.text)}</span>`;
        if (d.op === "insert") return `<span style="background:rgba(34,197,94,0.24);font-weight:700;padding:0 2px;border-radius:3px;">${esc(d.text)}</span>`;
        return `<span>${esc(d.text)}</span>`;
      }).join(" ");

      document.getElementById("ts-restore").onclick = async () => {
        const sid = parseInt(document.getElementById("ts-segid").value, 10);
        if (!sid) return;
        try {
          const res = await A().api(`/api/projects/${p.id}/transcription/targeted-apply`, { method: "POST", body: { decision: "restore", repairs: [{ segment_id: sid }] } });
          A().state.project = res.project;
          A().toast(res.restored_ids?.length ? `Restored previous transcript for #${sid}!` : `No repair history found for #${sid}.`, res.restored_ids?.length ? "ok" : "warn");
          W().refreshVisiblePanels(["transcription", "translation"]);
        } catch (err) { A().toast(err.message, "err"); }
      };

      document.getElementById("ts-run").onclick = async (ev) => {
        const out = document.getElementById("ts-results");
        ev.target.disabled = true;
        out.innerHTML = `<div class="muted">Scanning targeted audio slice(s)...</div>`;
        try {
          const scan = await A().api(`/api/projects/${p.id}/transcription/targeted-scan`, {
            method: "POST",
            body: {
              scan_mode: document.getElementById("ts-mode").value,
              segment_id: parseInt(document.getElementById("ts-segid").value, 10) || null,
              start_sec: parseFloat(document.getElementById("ts-s").value),
              end_sec: parseFloat(document.getElementById("ts-e").value),
              context_margin_sec: parseFloat(document.getElementById("ts-margin").value) || 0.45,
            },
          });
          const cands = scan.candidates || [];
          if (!cands.length) {
            out.innerHTML = `<div class="studio-card">Scanned ${scan.scanned_slices} slice(s) (${scan.total_audio_scanned_sec}s / ${scan.total_video_duration_sec}s). No changes or missing dialogue detected.</div>`;
            return;
          }
          out.innerHTML = `
            <div style="margin-bottom:8px;">Scanned <strong>${scan.scanned_slices}</strong> slice(s) (<strong>${scan.total_audio_scanned_sec}s</strong> of ${scan.total_video_duration_sec}s) via <code>${esc(scan.model_used)}</code></div>
            <div style="max-height:280px;overflow:auto;display:grid;gap:8px;">
              ${cands.map((c, i) => `
                <div class="studio-card" style="margin:0;padding:8px 10px;">
                  <div class="toolbar" style="margin:0 0 6px;justify-content:space-between;">
                    <label><input type="checkbox" class="ts-pick" data-idx="${i}" ${c.changed && !c.protected_by_user ? "checked" : ""} /> <strong>${c.action === "insert" ? "＋ Insert Missing Speech" : `Update #${c.segment_id}`}</strong> · <span class="mono">${c.old_start}–${c.old_end}s → ${c.new_start}–${c.new_end}s</span></label>
                    <span><span class="tag">${Math.round((c.confidence_before || 0) * 100)}% → ${Math.round((c.confidence_after || 0) * 100)}%</span>${c.protected_by_user ? ` <span class="tag tag-warn">🔒 Verified/Edited</span>` : ""}</span>
                  </div>
                  <div class="small" style="line-height:1.55;">${renderDiffHtml(c.word_diff)}</div>
                </div>`).join("")}
            </div>
            <div class="toolbar" style="justify-content:flex-end;gap:6px;margin-top:10px;">
              <button class="btn btn-sm" id="ts-reject">✕ Reject</button>
              <button class="btn btn-sm btn-primary" id="ts-accept">✓ Accept Selected Repairs</button>
            </div>
          `;
          document.getElementById("ts-reject").onclick = () => A().closeModal();
          document.getElementById("ts-accept").onclick = async () => {
            const picked = Array.from(out.querySelectorAll(".ts-pick:checked")).map((cb) => cands[parseInt(cb.dataset.idx, 10)]);
            if (!picked.length) { A().toast("Select at least one repair candidate.", "warn"); return; }
            const hasProt = picked.some((c) => c.protected_by_user);
            const force = hasProt ? confirm("One or more selected segments were manually edited/verified. Overwrite them?") : false;
            const res = await A().api(`/api/projects/${p.id}/transcription/targeted-apply`, {
              method: "POST",
              body: { decision: "accept", repairs: picked, force_overwrite_verified: force },
            });
            A().state.project = res.project;
            A().closeModal();
            A().toast(`Applied repairs: ${res.updated_ids.length} updated, ${res.inserted_ids.length} inserted (speakers & approved translations preserved).`, "ok");
            W().refreshVisiblePanels(["transcription", "translation", "subtitle_editor"]);
            A().drawStudioWaveform();
          };
        } catch (err) {
          out.innerHTML = `<div class="compat-warning">${esc(err.message)}</div>`;
        } finally {
          ev.target.disabled = false;
        }
      };
    });
  }

  async function openCandidateVoiceModal(segId) {
    const p = A().state.project;
    if (!p) return;
    A().openModal(`🎧 Preview Candidate Voice — Segment #${segId}`, async (body) => {
      body.innerHTML = `<div class="muted">Synthesizing new candidate audio (current audio is NOT replaced yet)...</div>`;
      try {
        const res = await A().api(`/api/projects/${p.id}/segments/${segId}/voice/preview-candidate`, { method: "POST", body: {} });
        body.innerHTML = `
          <div class="small muted" style="margin-bottom:8px;">Engine: <strong>${esc(res.engine_used)}</strong> · Text: "${esc(res.text_used)}"</div>
          <div class="grid-2" style="gap:10px;margin-bottom:12px;">
            <div class="studio-card" style="margin:0;padding:9px;">
              <div class="small" style="font-weight:700;margin-bottom:6px;">Current Audio (${res.current_duration}s)</div>
              ${res.has_current_audio ? `<audio controls src="${res.current_audio_url}&_t=${Date.now()}" style="width:100%;"></audio>` : `<div class="small muted">No existing audio.</div>`}
            </div>
            <div class="studio-card" style="margin:0;padding:9px;border-color:var(--accent);">
              <div class="small" style="font-weight:700;margin-bottom:6px;">New Candidate (${res.candidate_duration}s)</div>
              <audio controls autoplay src="${res.audio_url}&_t=${Date.now()}" style="width:100%;"></audio>
            </div>
          </div>
          <div class="toolbar" style="justify-content:flex-end;gap:6px;">
            ${res.has_previous_audio ? `<button class="btn btn-sm" id="cv-restore">↩ Restore Previous</button>` : ""}
            <button class="btn btn-sm" id="cv-keep">Keep Current</button>
            <button class="btn btn-sm btn-primary" id="cv-replace">✓ Replace Current Audio</button>
          </div>
        `;
        const doAct = async (action) => {
          const out = await A().api(`/api/projects/${p.id}/segments/${segId}/voice/apply-candidate`, { method: "POST", body: { action } });
          A().state.project = out.project || A().state.project;
          A().closeModal();
          A().toast(`Voice #${segId}: ${action} complete.`, "ok");
          W().refreshVisiblePanels(["translation", "transcription", "speaker_manager"]);
        };
        document.getElementById("cv-replace").onclick = () => doAct("replace");
        document.getElementById("cv-keep").onclick = () => doAct("keep_current");
        document.getElementById("cv-restore")?.addEventListener("click", () => doAct("restore_previous"));
      } catch (err) {
        body.innerHTML = `<div class="compat-warning">${esc(err.message)}</div>`;
      }
    });
  }

  async function openEpisodeQueueModal() {
    const p = A().state.project;
    if (!p) return;
    A().openModal("📺 Multi-Episode Sequential Queue (1 Episode at a Time)", async (body) => {
      const renderQueue = async () => {
        const q = await A().api(`/api/projects/${p.id}/episodes`);
        const eps = q.episodes || [];
        const vmap = Object.values(q.series_voice_map || {});
        body.innerHTML = `
          <div class="toolbar" style="margin:0 0 10px;flex-wrap:wrap;gap:6px;justify-content:space-between;">
            <div class="toolbar-group" style="gap:6px;">
              <span class="tag tag-accent">State: ${esc((q.queue_state || "idle").toUpperCase())}</span>
              <span class="tag">Completed: ${q.completed_episodes}/${q.total_episodes}</span>
              <span class="tag">Progress: ${q.overall_progress_pct}%</span>
            </div>
            <div class="toolbar-group" style="gap:6px;">
              <button class="btn btn-xs btn-primary" id="eq-add">＋ Add Video Episode</button>
              <button class="btn btn-xs btn-primary" id="eq-start" ${eps.length ? "" : "disabled"}>▶ Start / Resume</button>
              <button class="btn btn-xs" id="eq-pause">⏸ Pause</button>
              <button class="btn btn-xs btn-danger" id="eq-stop">⏹ Stop</button>
              <button class="btn btn-xs" id="eq-refresh">🔄</button>
            </div>
          </div>
          ${vmap.length ? `<div class="small muted" style="margin-bottom:8px;">Consistent Series Voices: ${vmap.map((v) => `<strong>${esc(v.speaker_id)}</strong>→${esc(v.assigned_character_name || v.voice_character_id)}`).join(" · ")}</div>` : ""}
          ${
            eps.length
              ? `<div style="max-height:280px;overflow:auto;display:grid;gap:6px;">
                  ${eps.map((ep, idx) => `
                    <div class="studio-card" style="margin:0;padding:8px 10px;">
                      <div class="toolbar" style="margin:0;justify-content:space-between;">
                        <div><strong>#${idx + 1} ${esc(ep.title)}</strong> <span class="tag ${ep.status === "completed" ? "tag-ok" : ep.status === "failed" ? "tag-err" : ep.status === "processing" ? "tag-accent" : ""}">${esc(ep.status)}</span> <span class="small muted">Stage: ${esc(ep.current_stage)} (${ep.progress}%)</span></div>
                        <div class="toolbar-group" style="gap:4px;">
                          ${ep.status === "failed" ? `<button class="btn btn-xs btn-warn" data-eq-retry="${esc(ep.episode_id)}">♻ Retry</button>` : ""}
                          ${ep.child_project_id ? `<button class="btn btn-xs" data-eq-open="${esc(ep.child_project_id)}">📂 Open</button>` : ""}
                          <button class="btn btn-xs btn-danger" data-eq-del="${esc(ep.episode_id)}">✕</button>
                        </div>
                      </div>
                      ${ep.error_message ? `<div class="small" style="color:var(--err);margin-top:4px;">${esc(ep.error_message)}</div>` : ""}
                    </div>`).join("")}
                </div>`
              : `<div class="studio-card small muted">No episodes queued yet. Click <strong>＋ Add Video Episode</strong> to queue multiple episodes sequentially.</div>`
          }
        `;
        document.getElementById("eq-add").onclick = async () => {
          const picked = await A().api("/api/dialogs/pick-video");
          if (!picked.path) return;
          const res = await A().api(`/api/projects/${p.id}/episodes`, { method: "POST", body: { episodes: [{ video_path: picked.path }] } });
          A().state.project = res.project;
          A().toast("Added episode to sequential queue.", "ok");
          await renderQueue();
        };
        document.getElementById("eq-start").onclick = async () => { await A().api(`/api/projects/${p.id}/episodes/control/start`, { method: "POST" }); A().toast("Sequential episode queue started (1 episode at a time).", "ok"); await renderQueue(); };
        document.getElementById("eq-pause").onclick = async () => { await A().api(`/api/projects/${p.id}/episodes/control/pause`, { method: "POST" }); A().toast("Episode queue paused safely at checkpoint.", "info"); await renderQueue(); };
        document.getElementById("eq-stop").onclick = async () => { await A().api(`/api/projects/${p.id}/episodes/control/stop`, { method: "POST" }); A().toast("Episode queue stopped.", "info"); await renderQueue(); };
        document.getElementById("eq-refresh").onclick = renderQueue;
        body.querySelectorAll("[data-eq-retry]").forEach((b) => { b.onclick = async () => { await A().api(`/api/projects/${p.id}/episodes/${b.dataset.eqRetry}/retry`, { method: "POST" }); await renderQueue(); }; });
        body.querySelectorAll("[data-eq-open]").forEach((b) => { b.onclick = () => { A().closeModal(); A().loadProject(b.dataset.eqOpen); }; });
        body.querySelectorAll("[data-eq-del]").forEach((b) => { b.onclick = async () => { await A().api(`/api/projects/${p.id}/episodes/${b.dataset.eqDel}`, { method: "DELETE" }); await renderQueue(); }; });
      };
      await renderQueue();
    });
  }

  async function openCheckpointsModal() {
    const p = A().state.project;
    if (!p) return;
    A().openModal("💾 Project Checkpoints, Crash Recovery & Backup", async (body) => {
      const loadView = async () => {
        const res = await A().api(`/api/projects/${p.id}/checkpoints`);
        const cps = res.checkpoints || [];
        body.innerHTML = `
          <div class="toolbar" style="margin:0 0 10px;justify-content:space-between;flex-wrap:wrap;gap:6px;">
            <div class="toolbar-group" style="gap:6px;">
              <input type="text" id="cp-label" placeholder="Checkpoint label..." value="manual_snapshot" style="width:170px;height:30px;" />
              <button class="btn btn-sm btn-primary" id="cp-save">💾 Save Checkpoint</button>
            </div>
            <a class="btn btn-sm" href="/api/projects/${esc(p.id)}/backup-zip" download>📦 Download Backup ZIP</a>
          </div>
          ${
            cps.length
              ? `<div style="max-height:280px;overflow:auto;display:grid;gap:6px;">
                  ${cps.map((c) => `
                    <div class="studio-card" style="margin:0;padding:8px 10px;display:flex;justify-content:space-between;align-items:center;gap:8px;">
                      <div class="small">
                        <strong>${esc(c.label)}</strong> <span class="tag">${esc(c.status || "saved")}</span>
                        <div class="muted">${esc(c.created_at)} · ${c.segment_count} segs · ${c.voiced_count} voiced</div>
                      </div>
                      <button class="btn btn-xs btn-warn" data-cp-restore="${esc(c.checkpoint_id)}">↩ Restore</button>
                    </div>`).join("")}
                </div>`
              : `<div class="small muted">No checkpoints saved yet. Click <strong>💾 Save Checkpoint</strong> to create a versioned snapshot.</div>`
          }
        `;
        document.getElementById("cp-save").onclick = async () => {
          const lbl = document.getElementById("cp-label").value || "manual";
          await A().api(`/api/projects/${p.id}/checkpoints`, { method: "POST", body: { label: lbl } });
          A().toast(`Checkpoint '${lbl}' saved!`, "ok");
          await loadView();
        };
        body.querySelectorAll("[data-cp-restore]").forEach((b) => {
          b.onclick = async () => {
            if (!confirm("Restore project to this checkpoint? A safety backup of your current state will be saved automatically first.")) return;
            const out = await A().api(`/api/projects/${p.id}/checkpoints/${b.dataset.cpRestore}/restore`, { method: "POST" });
            A().state.project = out.project;
            A().closeModal();
            A().toast("Project restored from checkpoint!", "ok");
            W().refreshVisiblePanels(["transcription", "translation", "speaker_manager", "subtitle_editor"]);
          };
        });
      };
      await loadView();
    });
  }

  async function openQualityPanelModal() {
    const p = A().state.project;
    if (!p) return;
    A().openModal("🛡 Quality Control Dashboard (12 Metrics & Clickable Navigation)", async (body) => {
      body.innerHTML = `<div class="muted">Running full 12-metric speech, translation, voice, timeline &amp; export audit...</div>`;
      try {
        const q = await A().api(`/api/projects/${p.id}/quality-dashboard`);
        const m = q.qc_metrics || {};
        const stCls = (lbl) => lbl === "Completed" || lbl === "Ready" ? "tag-ok" : lbl === "Failed" ? "tag-err" : lbl === "Processing" ? "tag-accent" : "tag-warn";
        const renderJumpList = (items, emptyMsg) =>
          items && items.length
            ? `<div style="max-height:110px;overflow:auto;display:grid;gap:4px;">${items.slice(0, 15).map((x) => {
                const sid = x.segment_id;
                return `<div class="small" style="display:flex;justify-content:space-between;align-items:center;gap:6px;color:var(--warn);">
                  <span>• ${sid ? `<strong>#${sid}</strong> ` : ""}${esc(x.warning || x)}</span>
                  ${sid ? `<button class="btn btn-xs" data-qa-jump-seg="${sid}">Go →</button>` : ""}
                </div>`;
              }).join("")}</div>`
            : `<div class="small" style="color:var(--ok);">✓ ${esc(emptyMsg)}</div>`;

        body.innerHTML = `
          <div class="toolbar" style="justify-content:space-between;margin:0 0 10px;flex-wrap:wrap;gap:6px;">
            <div class="toolbar-group" style="gap:6px;">
              <span class="tag ${stCls(q.overall_status)}">Status: ${esc(q.overall_status || "Ready")}</span>
              <span class="tag ${q.completeness_gate_passed ? "tag-ok" : "tag-warn"}">${q.completeness_gate_passed ? "✓ Completeness Passed" : "⚠ Needs Review"}</span>
              <span class="tag ${stCls(m.export_status)}">Export: ${esc(m.export_status || "Pending")}</span>
            </div>
            <div class="toolbar-group" style="gap:6px;">
              <button class="btn btn-xs ${q.transcript_completeness_approved ? "btn-primary" : ""}" id="qa-app-orig">${q.transcript_completeness_approved ? "✓ Original Approved" : "✓ Approve Original"}</button>
              <button class="btn btn-xs ${q.translation_review_approved ? "btn-primary" : ""}" id="qa-app-tr">${q.translation_review_approved ? "✓ Translation Approved" : "✓ Approve Translation"}</button>
            </div>
          </div>

          <div class="grid-3" style="gap:6px;margin-bottom:10px;">
            <div class="studio-card" style="margin:0;padding:7px 9px;"><div class="small muted">1. Video Duration</div><strong>${A().formatDuration(m.video_duration_sec || 0, true)}</strong></div>
            <div class="studio-card" style="margin:0;padding:7px 9px;"><div class="small muted">2. Speech Segments</div><strong>${m.detected_speech_segments || 0}</strong></div>
            <div class="studio-card" style="margin:0;padding:7px 9px;"><div class="small muted">3. Detected Speakers</div><strong>${m.detected_speakers || 0}</strong></div>
            <div class="studio-card" style="margin:0;padding:7px 9px;"><div class="small muted">4. Transcription %</div><strong>${m.transcription_completion_pct || 0}%</strong></div>
            <div class="studio-card" style="margin:0;padding:7px 9px;"><div class="small muted">5. Unclear Segments</div><strong style="color:${(m.unclear_segments_count || 0) ? "var(--warn)" : "var(--ok)"};">${m.unclear_segments_count || 0}</strong></div>
            <div class="studio-card" style="margin:0;padding:7px 9px;"><div class="small muted">6. Missing Dialogue</div><strong style="color:${(m.missing_dialogue_warnings_count || 0) ? "var(--warn)" : "var(--ok)"};">${m.missing_dialogue_warnings_count || 0}</strong></div>
            <div class="studio-card" style="margin:0;padding:7px 9px;"><div class="small muted">7. Translation Errors</div><strong style="color:${(m.translation_errors_count || 0) ? "var(--err)" : "var(--ok)"};">${m.translation_errors_count || 0}</strong></div>
            <div class="studio-card" style="margin:0;padding:7px 9px;"><div class="small muted">8. Review Status</div><strong>${esc(m.translation_review_status || "Ready")}</strong></div>
            <div class="studio-card" style="margin:0;padding:7px 9px;"><div class="small muted">9. Voice Progress</div><strong>${m.voice_generation_progress_pct || 0}% (${m.voice_generated_count || 0}/${m.detected_speech_segments || 0})</strong></div>
            <div class="studio-card" style="margin:0;padding:7px 9px;"><div class="small muted">10. Timeline Fit Errors</div><strong style="color:${(m.timeline_fitting_errors_count || 0) ? "var(--err)" : "var(--ok)"};">${m.timeline_fitting_errors_count || 0}</strong></div>
            <div class="studio-card" style="margin:0;padding:7px 9px;"><div class="small muted">11. Overlap Warnings</div><strong style="color:${(m.audio_overlap_warnings_count || 0) ? "var(--warn)" : "var(--ok)"};">${m.audio_overlap_warnings_count || 0}</strong></div>
            <div class="studio-card" style="margin:0;padding:7px 9px;"><div class="small muted">12. Export Status</div><strong>${esc(m.export_status || "Pending")} (${m.export_count || 0})</strong></div>
          </div>

          <div class="grid-2" style="gap:8px;">
            <div class="studio-card" style="margin:0;padding:8px 10px;">
              <div class="section-heading"><span>Unclear / Low-Confidence</span><span class="tag ${(q.low_confidence_segments?.count || 0) ? "tag-warn" : "tag-ok"}">${q.low_confidence_segments?.count || 0}</span></div>
              ${(q.low_confidence_segments?.segment_ids || []).length
                ? `<div style="display:flex;flex-wrap:wrap;gap:4px;">${q.low_confidence_segments.segment_ids.slice(0, 16).map((sid) => `<button class="btn btn-xs" data-qa-jump-seg="${sid}">#${sid}</button>`).join("")}</div>`
                : `<div class="small" style="color:var(--ok);">✓ All segments have healthy confidence.</div>`}
            </div>
            <div class="studio-card" style="margin:0;padding:8px 10px;">
              <div class="section-heading"><span>Possible Missing Dialogue</span><span class="tag ${(q.possible_missing_dialogue?.count || 0) ? "tag-warn" : "tag-ok"}">${q.possible_missing_dialogue?.count || 0}</span></div>
              ${(q.possible_missing_dialogue?.gaps || []).length
                ? `<div style="display:flex;flex-wrap:wrap;gap:4px;">${q.possible_missing_dialogue.gaps.slice(0, 8).map((g) => `<button class="btn btn-xs" data-qa-jump-time="${g.start}">▶ ${A().formatDuration(g.start, true)}–${A().formatDuration(g.end, true)}</button>`).join("")}</div>`
                : `<div class="small" style="color:var(--ok);">✓ No suspicious missing-speech intervals.</div>`}
            </div>
            <div class="studio-card" style="margin:0;padding:8px 10px;">
              <div class="section-heading"><span>Translation Accuracy &amp; Numbers</span><span class="tag ${((q.translation_accuracy_warnings?.count || 0) + (q.number_conversion_warnings?.count || 0)) ? "tag-err" : "tag-ok"}">${(q.translation_accuracy_warnings?.count || 0) + (q.number_conversion_warnings?.count || 0)}</span></div>
              ${renderJumpList([...(q.translation_accuracy_warnings?.items || []), ...(q.number_conversion_warnings?.items || [])], "Meaning & numbers verified.")}
            </div>
            <div class="studio-card" style="margin:0;padding:8px 10px;">
              <div class="section-heading"><span>Timeline Overflow &amp; Overlap</span><span class="tag ${((m.timeline_fitting_errors_count || 0) + (m.audio_overlap_warnings_count || 0)) ? "tag-err" : "tag-ok"}">${(m.timeline_fitting_errors_count || 0) + (m.audio_overlap_warnings_count || 0)}</span></div>
              ${renderJumpList([...(m.timeline_fitting_errors || []), ...(m.audio_overlap_warnings || [])], "All dialogue fits timeline cleanly with zero overlap.")}
            </div>
            <div class="studio-card" style="margin:0;padding:8px 10px;">
              <div class="section-heading"><span>Unnatural Khmer Expressions</span><span class="tag ${(q.unnatural_khmer_warnings?.count || 0) ? "tag-warn" : "tag-ok"}">${q.unnatural_khmer_warnings?.count || 0}</span></div>
              ${renderJumpList(q.unnatural_khmer_warnings?.items, "Natural Cambodian Khmer phrasing.")}
            </div>
            <div class="studio-card" style="margin:0;padding:8px 10px;">
              <div class="section-heading"><span>Speaker Identification</span><span class="tag ${(q.speaker_identification_warnings?.count || 0) ? "tag-warn" : "tag-ok"}">${q.speaker_identification_warnings?.count || 0}</span></div>
              ${renderJumpList(q.speaker_identification_warnings?.items, "All speakers identified & assigned cleanly.")}
            </div>
          </div>
        `;

        body.querySelectorAll("[data-qa-jump-seg]").forEach((b) => {
          b.onclick = () => jumpToSegmentFromDashboard(parseInt(b.dataset.qaJumpSeg, 10), null);
        });
        body.querySelectorAll("[data-qa-jump-time]").forEach((b) => {
          b.onclick = () => jumpToSegmentFromDashboard(null, parseFloat(b.dataset.qaJumpTime));
        });
        document.getElementById("qa-app-orig")?.addEventListener("click", async () => {
          const res = await A().api(`/api/projects/${p.id}/approve-review`, {
            method: "POST",
            body: { transcript_completeness_approved: !q.transcript_completeness_approved },
          });
          A().state.project = res.project;
          A().toast(res.transcript_completeness_approved ? "Original transcript completeness approved ✓" : "Original approval cleared", "ok");
          openQualityPanelModal();
        });
        document.getElementById("qa-app-tr")?.addEventListener("click", async () => {
          const res = await A().api(`/api/projects/${p.id}/approve-review`, {
            method: "POST",
            body: { translation_review_approved: !q.translation_review_approved },
          });
          A().state.project = res.project;
          A().toast(res.translation_review_approved ? "Translated script approved ✓" : "Translation approval cleared", "ok");
          openQualityPanelModal();
        });
      } catch (err) {
        body.innerHTML = `<div class="compat-warning">Failed to load Quality Panel: ${esc(err.message)}</div>`;
      }
    });
  }

  async function openPerformanceDashboardModal() {
    A().openModal("📊 Real-Time Performance Dashboard & AI Model Manager", async (body) => {
      const renderPerf = async () => {
        const [perf, mdl] = await Promise.all([A().api("/api/performance"), A().api("/api/models/status")]);
        const sys = perf.system || {};
        const gpu = sys.gpu || {};
        const act = perf.active || {};
        const cache = perf.cache || {};
        const stages = perf.stages || {};
        const curProf = A().state.project?.processing_profile || A().state.settings?.processing_profile || "balanced";

        const stageRows = [
          ["transcription", "1. Transcription (ASR)"],
          ["diarization", "2. Speaker Diarization"],
          ["translation", "3. Translation"],
          ["voice_generation", "4. Voice Generation (TTS)"],
          ["audio_processing", "5. Audio Mixing & Ducking"],
          ["video_rendering", "6. Video Rendering"],
        ].map(([k, lbl]) => {
          const s = stages[k] || {};
          return `<tr>
            <td><strong>${lbl}</strong></td>
            <td class="mono">${s.runs || 0}</td>
            <td class="mono">${s.last_elapsed_sec ? `${s.last_elapsed_sec}s` : "—"}</td>
            <td class="mono">${esc(s.last_speed_label || "Idle")}</td>
            <td class="mono">${s.last_items || 0}</td>
          </tr>`;
        }).join("");

        body.innerHTML = `
          <div class="toolbar" style="margin:0 0 10px;justify-content:space-between;flex-wrap:wrap;gap:6px;">
            <div class="toolbar-group" style="gap:6px;">
              <span class="tag tag-accent">Stage: ${esc((act.stage || "idle").toUpperCase())}</span>
              ${act.elapsed_sec ? `<span class="tag">Elapsed: ${act.elapsed_sec}s</span>` : ""}
              ${act.eta_sec != null ? `<span class="tag">ETA: ${act.eta_sec}s</span>` : ""}
              <span class="tag ${cache.hit_rate_pct > 0 ? "tag-ok" : ""}">Cache Hit Rate: ${cache.hit_rate_pct || 0}% (${cache.total_hits || 0}/${(cache.total_hits || 0) + (cache.total_misses || 0)})</span>
            </div>
            <div class="toolbar-group" style="gap:6px;">
              <button class="btn btn-xs" id="pf-unload-vram" title="Unload idle AI models from GPU VRAM">🧹 Free VRAM</button>
              <button class="btn btn-xs" id="pf-reset">↺ Reset Stats</button>
              <button class="btn btn-xs btn-primary" id="pf-refresh">🔄 Refresh</button>
            </div>
          </div>

          <div class="grid-3" style="gap:6px;margin-bottom:10px;">
            <div class="studio-card" style="margin:0;padding:7px 9px;"><div class="small muted">CPU Usage</div><strong>${sys.cpu_percent || 0}% (${sys.cpu_cores || 0} cores)</strong></div>
            <div class="studio-card" style="margin:0;padding:7px 9px;"><div class="small muted">RAM Usage</div><strong>${sys.ram_used_gb || 0} / ${sys.ram_total_gb || 0} GB (${sys.ram_percent || 0}%)</strong></div>
            <div class="studio-card" style="margin:0;padding:7px 9px;"><div class="small muted">GPU / VRAM</div><strong>${gpu.available ? `${gpu.utilization_percent}% · ${Math.round(gpu.vram_used_mb)}/${Math.round(gpu.vram_total_mb)} MB` : "CPU Mode"}</strong></div>
          </div>

          <div class="studio-card" style="margin:0 0 10px;padding:8px 10px;">
            <div class="section-heading" style="margin-bottom:6px;"><span>Processing Profile</span><span class="small muted">Applies consistent speed/quality settings across pipeline</span></div>
            <div class="toolbar-group" style="gap:6px;flex-wrap:wrap;">
              ${[["fast", "⚡ Fast Mode"], ["balanced", "⚖ Balanced Mode (Recommended)"], ["high_quality", "🎯 High Quality Mode"]].map(([pk, pl]) =>
                `<button class="btn btn-xs ${curProf === pk ? "btn-primary" : ""}" data-pf-prof="${pk}">${pl}</button>`
              ).join("")}
            </div>
          </div>

          <table class="seg-table" style="margin-bottom:10px;">
            <thead><tr><th>Pipeline Stage</th><th>Runs</th><th>Last Time</th><th>Measured Speed / RTF</th><th>Items</th></tr></thead>
            <tbody>${stageRows}</tbody>
          </table>

          <div class="studio-card" style="margin:0;padding:8px 10px;">
            <div class="section-heading" style="margin-bottom:6px;">
              <span>External AI Models (${mdl.ready_count || 0}/${mdl.total_catalog || 0} Cached Locally)</span>
              <span class="tag ${mdl.offline_ready ? "tag-ok" : "tag-warn"}">${mdl.offline_ready ? "✓ Offline Ready" : "⚠ Required Model Missing"}</span>
            </div>
            ${(mdl.warnings || []).map((w) => `<div class="small" style="color:var(--warn);margin-bottom:4px;">⚠ ${esc(w)}</div>`).join("")}
            <div style="display:grid;gap:4px;">
              ${(mdl.models || []).map((x) => `<div class="small" style="display:flex;justify-content:space-between;gap:8px;">
                <span>${x.cached ? "🟢" : "⚪"} <strong>${esc(x.name)}</strong></span>
                <span class="mono muted">${x.cached ? `${x.size_mb} MB local` : `~${x.approx_size_mb} MB on demand`}</span>
              </div>`).join("")}
            </div>
          </div>
          ${(perf.errors || []).length ? `<div class="compat-warning" style="margin-top:8px;">Recent Errors: ${perf.errors.slice(0, 3).map((e) => `[${esc(e.stage)}] ${esc(e.message)}`).join(" · ")}</div>` : ""}
        `;

        document.getElementById("pf-refresh").onclick = renderPerf;
        document.getElementById("pf-reset").onclick = async () => { await A().api("/api/performance/reset", { method: "POST" }); await renderPerf(); };
        document.getElementById("pf-unload-vram").onclick = async () => {
          const r = await A().api("/api/models/unload-all", { method: "POST" });
          A().toast(`Unloaded ${(r.unloaded || []).length} AI model(s) from VRAM.`, "ok");
          await renderPerf();
        };
        body.querySelectorAll("[data-pf-prof]").forEach((b) => {
          b.onclick = async () => {
            const r = await A().api("/api/profiles/apply", { method: "POST", body: { profile: b.dataset.pfProf, project_id: A().state.project?.id || null } });
            if (r.settings) A().state.settings = r.settings;
            if (r.project) A().state.project = r.project;
            A().toast(`Applied ${r.profile?.label || b.dataset.pfProf}!`, "ok");
            await renderPerf();
          };
        });
      };
      await renderPerf();
    });
  }

  return {
    registerAllPanels,
    runCurrentStepAction,
    updateTimelineClipBar,
    openSyncValidationModal,
    openQualityPanelModal,
    openPerformanceDashboardModal,
    openNewProjectModal,
    openProjectsModal,
    openSettingsModal,
    openReviewSummaryModal,
    openClearWorkspaceDialog,
    openAudioQcModal,
    openCacheManagerModal,
    openAudioValidationReportModal,
    splitSegment,
    mergeSegments,
    addSegmentAfter,
    deleteSegment,
    regenerateSingleSegment,
  };
})();
