/* ==========================================================================
   Zack AI Video Translator Studio — Video Overlays, Compositing & 8-Track Studio
   Features:
     1. Interactive Draw / Drag / Resize Overlay Canvas directly on #studio-video
     2. Multi-Box Blur / Pixel Mosaic / Solid Blackout Masks + Keyframe Tracking
     3. Logo Overlays (PNG/JPG) + Chroma Key + Position Presets + Opacity
     4. Green/Blue-Screen KOL Video Banners + Despill + Edge Feathering + Loop + Audio
     5. Sponsor Mid-Roll Advertisements (1x/2x/3x Auto or Manual, strict overlay exclusion)
     6. Real FFmpeg Single-Frame Composited Preview & 8-Track Timeline + Conflict Viewer
     7. EN / ខ្មែរ (Khmer) Interface Language Switcher
   ========================================================================== */

window.StudioCompositing = (function () {
  const A = () => window.StudioApp;
  const W = () => window.StudioWorkspace;
  const esc = (s) => (window.StudioApp ? window.StudioApp.escapeHtml(s) : String(s || ""));

  const st = {
    activeTab: "masks", // masks | logos | kols | sponsors
    editOverlayOnVideo: false,
    drawNewMaskMode: false,
    selectedItem: null, // {kind: 'mask'|'logo'|'kol', id}
    dragState: null,
    uiLang: localStorage.getItem("zack_ui_lang") || "en",
  };

  // Clean EN <-> Khmer UI localization dictionary for top header, stepper & tabs
  const I18N = {
    en: {
      "hdr-undo": "↩ Undo",
      "hdr-redo": "↪ Redo",
      "hdr-refresh": "🔄 Refresh",
      "hdr-cache": "🗄 Cache",
      "hdr-clear-ws": "🧹 Clear",
      "hdr-perf": "📊 Perf",
      "hdr-settings": "⚙ Settings",
      "btn-run-auto": "⚡ Auto Run",
      "btn-open-review": "📋 Review",
      "btn-open-vl-drawer": "🎭 Voices",
      "btn-next-step": "Next →",
      "hdr-lang": "🌐 EN",
    },
    km: {
      "hdr-undo": "↩ ត្រឡប់ក្រោយ",
      "hdr-redo": "↪ ធ្វើវិញ",
      "hdr-refresh": "🔄 ផ្ទុកឡើងវិញ",
      "hdr-cache": "🗄 ឃ្លាំងសម្ងាត់",
      "hdr-clear-ws": "🧹 សម្អាត",
      "hdr-perf": "📊 ល្បឿន",
      "hdr-settings": "⚙ ការកំណត់",
      "btn-run-auto": "⚡ ដំណើរការស្វ័យប្រវត្តិ",
      "btn-open-review": "📋 ពិនិត្យ",
      "btn-open-vl-drawer": "🎭 សំឡេង",
      "btn-next-step": "បន្ទាប់ →",
      "hdr-lang": "🌐 ខ្មែរ",
    },
  };

  function applyUiLanguage(lang) {
    st.uiLang = lang === "km" ? "km" : "en";
    localStorage.setItem("zack_ui_lang", st.uiLang);
    const dict = I18N[st.uiLang] || I18N.en;
    Object.entries(dict).forEach(([id, txt]) => {
      const node = document.getElementById(id);
      if (node) node.textContent = txt;
    });
  }

  function toggleUiLanguage() {
    applyUiLanguage(st.uiLang === "en" ? "km" : "en");
    A()?.toast(st.uiLang === "km" ? "បានប្តូរភាសាផ្ទាំងប្រើប្រាស់ទៅជា ភាសាខ្មែរ" : "Switched UI language to English", "info");
  }

  function ensureComp(p) {
    if (!p.compositing) {
      p.compositing = { masks: [], logos: [], kols: [], sponsors: [], exclude_overlays_during_sponsors: true, stage_order: ["masks", "subtitles", "logos", "kols", "sponsors"] };
    }
    p.compositing.masks = p.compositing.masks || [];
    p.compositing.logos = p.compositing.logos || [];
    p.compositing.kols = p.compositing.kols || [];
    p.compositing.sponsors = p.compositing.sponsors || [];
    p.compositing.enhance = Object.assign(
      { enabled: false, denoise_strength: 0, sharpen_strength: 0, upscale_mode: "original", brightness: 0, contrast: 1, saturation: 1, aspect_ratio: "original", aspect_fill_mode: "pad_black", stabilize: false },
      p.compositing.enhance || {}
    );
    return p.compositing;
  }

  let _saveTimer = null;
  function saveCompositing(immediate = false) {
    const p = A()?.state?.project;
    if (!p) return;
    const run = async () => {
      try {
        await A().api(`/api/projects/${p.id}/compositing`, { method: "PUT", body: ensureComp(p) });
        drawVideoOverlayCanvas();
      } catch (err) {
        A().toast(`Save compositing failed: ${err.message}`, "err");
      }
    };
    if (immediate) {
      clearTimeout(_saveTimer);
      run();
    } else {
      clearTimeout(_saveTimer);
      _saveTimer = setTimeout(run, 300);
    }
  }

  function _videoDisplayRect(videoEl) {
    if (!videoEl) return null;
    const vw = videoEl.videoWidth || 16;
    const vh = videoEl.videoHeight || 9;
    const cw = videoEl.clientWidth || 1;
    const ch = videoEl.clientHeight || 1;
    const vr = vw / vh;
    const cr = cw / ch;
    let rw = cw, rh = ch, rx = 0, ry = 0;
    if (vr > cr) {
      rh = cw / vr;
      ry = (ch - rh) / 2;
    } else {
      rw = ch * vr;
      rx = (cw - rw) / 2;
    }
    return { x: rx, y: ry, w: rw, h: rh, cw, ch };
  }

  function _presetXY(preset, x, y, w, h) {
    const pad = 0.03;
    if (preset === "top_left") return [pad, pad];
    if (preset === "top_right") return [Math.max(0, 1 - w - pad), pad];
    if (preset === "bottom_left") return [pad, Math.max(0, 1 - h - pad)];
    if (preset === "bottom_right") return [Math.max(0, 1 - w - pad), Math.max(0, 1 - h - pad)];
    if (preset === "center") return [Math.max(0, 0.5 - w / 2), Math.max(0, 0.5 - h / 2)];
    return [x, y];
  }

  function drawVideoOverlayCanvas() {
    const canvas = document.getElementById("overlay-edit-canvas");
    const vid = document.getElementById("studio-video");
    const p = A()?.state?.project;
    if (!canvas || !vid || !p) return;

    const comp = ensureComp(p);
    const dpr = window.devicePixelRatio || 1;
    const cw = vid.clientWidth || canvas.parentElement?.clientWidth || 640;
    const ch = vid.clientHeight || canvas.parentElement?.clientHeight || 360;
    if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
      canvas.width = Math.round(cw * dpr);
      canvas.height = Math.round(ch * dpr);
    }
    canvas.style.pointerEvents = st.editOverlayOnVideo ? "auto" : "none";
    canvas.style.cursor = st.drawNewMaskMode ? "crosshair" : (st.editOverlayOnVideo ? "grab" : "default");

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);

    const rect = _videoDisplayRect(vid);
    if (!rect || rect.w < 10) return;
    const nowT = Number.isFinite(vid.currentTime) ? vid.currentTime : 0;
    const dur = p.video?.duration || 9999;

    const drawBox = (x, y, w, h, stroke, fill, label, selected) => {
      const px = rect.x + x * rect.w;
      const py = rect.y + y * rect.h;
      const pw = Math.max(12, w * rect.w);
      const ph = Math.max(12, h * rect.h);
      ctx.save();
      ctx.fillStyle = fill;
      ctx.fillRect(px, py, pw, ph);
      ctx.strokeStyle = stroke;
      ctx.lineWidth = selected ? 2.5 : 1.6;
      ctx.setLineDash(selected ? [] : [5, 3]);
      ctx.strokeRect(px, py, pw, ph);
      ctx.setLineDash([]);
      ctx.fillStyle = stroke;
      ctx.font = "bold 11px system-ui, sans-serif";
      const tw = ctx.measureText(label).width + 8;
      ctx.fillRect(px, Math.max(rect.y, py - 16), tw, 15);
      ctx.fillStyle = "#fff";
      ctx.fillText(label, px + 4, Math.max(rect.y + 11, py - 5));
      if (st.editOverlayOnVideo) {
        ctx.fillStyle = "#fff";
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1.5;
        ctx.fillRect(px + pw - 9, py + ph - 9, 9, 9);
        ctx.strokeRect(px + pw - 9, py + ph - 9, 9, 9);
      }
      ctx.restore();
    };

    const inTime = (s, e) => nowT >= (s || 0) && nowT <= (e && e > (s || 0) ? e : dur);

    // 1. Masks
    comp.masks.forEach((m) => {
      if (!m.enabled || (!st.editOverlayOnVideo && !inTime(m.start_sec, m.end_sec))) return;
      const col = m.mode === "blackout" ? "#ef4444" : m.mode === "mosaic" ? "#f59e0b" : "#3b82f6";
      const fill = m.mode === "blackout" ? "rgba(0,0,0,0.72)" : m.mode === "mosaic" ? "rgba(245,158,11,0.22)" : "rgba(59,130,246,0.22)";
      const sel = st.selectedItem?.kind === "mask" && st.selectedItem?.id === m.id;
      drawBox(m.x, m.y, m.w, m.h, col, fill, `🔲 ${m.label} (${m.mode})`, sel);
    });

    // 2. Logos
    comp.logos.forEach((l) => {
      if (!l.enabled || (!st.editOverlayOnVideo && !inTime(l.start_sec, l.end_sec))) return;
      const lh = l.h > 0.01 ? l.h : Math.max(0.08, l.w * 0.6);
      const [lx, ly] = _presetXY(l.preset, l.x, l.y, l.w, lh);
      const sel = st.selectedItem?.kind === "logo" && st.selectedItem?.id === l.id;
      drawBox(lx, ly, l.w, lh, "#10b981", "rgba(16,185,129,0.20)", `🖼 ${l.label}`, sel);
    });

    // 3. KOL Banners
    comp.kols.forEach((k) => {
      if (!k.enabled || (!st.editOverlayOnVideo && !inTime(k.start_sec, k.end_sec))) return;
      const kw = k.scale || 0.30;
      const kh = kw * 0.72;
      const sel = st.selectedItem?.kind === "kol" && st.selectedItem?.id === k.id;
      drawBox(k.x, k.y, kw, kh, "#a855f7", "rgba(168,85,247,0.20)", `🎥 ${k.label}`, sel);
    });
  }

  function bindOverlayCanvasEvents() {
    const canvas = document.getElementById("overlay-edit-canvas");
    const vid = document.getElementById("studio-video");
    if (!canvas || !vid || canvas.dataset.boundOverlay === "1") return;
    canvas.dataset.boundOverlay = "1";

    vid.addEventListener("timeupdate", () => drawVideoOverlayCanvas());
    vid.addEventListener("loadedmetadata", () => drawVideoOverlayCanvas());
    window.addEventListener("resize", () => drawVideoOverlayCanvas());

    const getNormPt = (ev) => {
      const br = canvas.getBoundingClientRect();
      const vr = _videoDisplayRect(vid);
      if (!vr || vr.w < 10) return null;
      const lx = ev.clientX - br.left;
      const ly = ev.clientY - br.top;
      return {
        nx: Math.max(0, Math.min(1, (lx - vr.x) / vr.w)),
        ny: Math.max(0, Math.min(1, (ly - vr.y) / vr.h)),
        lx,
        ly,
        vr,
      };
    };

    canvas.addEventListener("mousedown", (ev) => {
      if (!st.editOverlayOnVideo) return;
      const p = A()?.state?.project;
      if (!p) return;
      const comp = ensureComp(p);
      const pt = getNormPt(ev);
      if (!pt) return;

      if (st.drawNewMaskMode) {
        A().pushUndo();
        const newMask = {
          id: `mask_${Date.now().toString(36)}`,
          label: `Mask ${comp.masks.length + 1}`,
          enabled: true,
          mode: "blur",
          x: pt.nx,
          y: pt.ny,
          w: 0.04,
          h: 0.04,
          blur_strength: 22,
          mosaic_size: 16,
          start_sec: 0,
          end_sec: 0,
          keyframes: [],
        };
        comp.masks.push(newMask);
        st.selectedItem = { kind: "mask", id: newMask.id };
        st.dragState = { mode: "draw", kind: "mask", obj: newMask, startNx: pt.nx, startNy: pt.ny };
        drawVideoOverlayCanvas();
        return;
      }

      // Hit-test existing items (top-most first: KOL -> Logo -> Mask)
      const candidates = [
        ...comp.kols.filter((k) => k.enabled).map((k) => ({ kind: "kol", obj: k, x: k.x, y: k.y, w: k.scale || 0.3, h: (k.scale || 0.3) * 0.72 })),
        ...comp.logos.filter((l) => l.enabled).map((l) => {
          const lh = l.h > 0.01 ? l.h : Math.max(0.08, l.w * 0.6);
          const [lx, ly] = _presetXY(l.preset, l.x, l.y, l.w, lh);
          return { kind: "logo", obj: l, x: lx, y: ly, w: l.w, h: lh };
        }),
        ...comp.masks.filter((m) => m.enabled).map((m) => ({ kind: "mask", obj: m, x: m.x, y: m.y, w: m.w, h: m.h })),
      ];

      for (const c of candidates) {
        const rx = pt.vr.x + c.x * pt.vr.w;
        const ry = pt.vr.y + c.y * pt.vr.h;
        const rw = c.w * pt.vr.w;
        const rh = c.h * pt.vr.h;
        const onCorner = Math.abs(pt.lx - (rx + rw)) <= 14 && Math.abs(pt.ly - (ry + rh)) <= 14;
        const inside = pt.lx >= rx && pt.lx <= rx + rw && pt.ly >= ry && pt.ly <= ry + rh;
        if (onCorner || inside) {
          A().pushUndo();
          if (c.kind === "logo") {
            c.obj.preset = "custom";
            c.obj.x = c.x;
            c.obj.y = c.y;
          }
          st.selectedItem = { kind: c.kind, id: c.obj.id };
          st.dragState = {
            mode: onCorner ? "resize" : "move",
            kind: c.kind,
            obj: c.obj,
            startNx: pt.nx,
            startNy: pt.ny,
            origX: c.x,
            origY: c.y,
            origW: c.w,
            origH: c.h,
          };
          drawVideoOverlayCanvas();
          return;
        }
      }
    });

    window.addEventListener("mousemove", (ev) => {
      if (!st.dragState) return;
      const pt = getNormPt(ev);
      if (!pt) return;
      const d = st.dragState;
      if (d.mode === "draw") {
        d.obj.x = round3(Math.min(d.startNx, pt.nx));
        d.obj.y = round3(Math.min(d.startNy, pt.ny));
        d.obj.w = round3(Math.max(0.03, Math.abs(pt.nx - d.startNx)));
        d.obj.h = round3(Math.max(0.03, Math.abs(pt.ny - d.startNy)));
      } else if (d.mode === "move") {
        const dx = pt.nx - d.startNx;
        const dy = pt.ny - d.startNy;
        d.obj.x = round3(Math.max(0, Math.min(0.95, d.origX + dx)));
        d.obj.y = round3(Math.max(0, Math.min(0.95, d.origY + dy)));
      } else if (d.mode === "resize") {
        const nw = round3(Math.max(0.04, Math.min(1.0 - d.origX, d.origW + (pt.nx - d.startNx))));
        const nh = round3(Math.max(0.04, Math.min(1.0 - d.origY, d.origH + (pt.ny - d.startNy))));
        if (d.kind === "kol") {
          d.obj.scale = round3(Math.max(0.10, Math.min(1.0, nw)));
        } else {
          d.obj.w = nw;
          if (d.kind === "mask" || d.obj.h > 0.01) d.obj.h = nh;
        }
      }
      drawVideoOverlayCanvas();
    });

    window.addEventListener("mouseup", () => {
      if (!st.dragState) return;
      const wasDraw = st.dragState.mode === "draw";
      st.dragState = null;
      if (wasDraw) st.drawNewMaskMode = false;
      saveCompositing(true);
      W()?.refreshVisiblePanels(["video_overlays"]);
    });
  }

  function round3(n) {
    return Math.round(n * 1000) / 1000;
  }

  async function uploadOverlayAsset(projectId, kind, file) {
    const fd = new FormData();
    fd.append("file", file);
    const resp = await fetch(`/api/projects/${projectId}/compositing/upload-asset?kind=${encodeURIComponent(kind)}`, { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Upload failed");
    return data;
  }

  async function openLivePreviewModal() {
    const p = A()?.state?.project;
    if (!p) return;
    const vid = document.getElementById("studio-video");
    const ts = vid && Number.isFinite(vid.currentTime) ? Math.round(vid.currentTime * 10) / 10 : 0;
    A().openModal(`👁 Exact FFmpeg Composited Frame Preview (${ts.toFixed(1)}s)`, async (body) => {
      body.innerHTML = `<div class="muted">Rendering real FFmpeg composited frame (Masks + Chroma Key + Despill + Feathering) at ${ts.toFixed(1)}s...</div>`;
      try {
        const res = await A().api(`/api/projects/${p.id}/compositing/preview-frame`, {
          method: "POST",
          body: { timestamp_sec: ts, compositing: ensureComp(p) },
        });
        body.innerHTML = `
          <div style="text-align:center;">
            <img src="${res.image_url}" style="max-width:100%;max-height:460px;border-radius:8px;border:1px solid var(--border);" />
            <div class="small muted" style="margin-top:8px;">Rendered directly through FFmpeg filter graph at <strong>${ts.toFixed(2)}s</strong>.</div>
          </div>`;
      } catch (err) {
        body.innerHTML = `<div class="compat-warning">${esc(err.message)}</div>`;
      }
    });
  }

  async function open8TrackTimelineModal() {
    const p = A()?.state?.project;
    if (!p) return;
    A().openModal("📊 Advanced 8-Track Studio Timeline & Overlay Conflicts", async (body) => {
      body.innerHTML = `<div class="muted">Loading 8-track timeline & checking overlay conflicts...</div>`;
      try {
        const tl = await A().api(`/api/projects/${p.id}/compositing/timeline`);
        const dur = Math.max(1, tl.duration_sec || 1);
        const tracks = tl.tracks || {};
        const defs = [
          ["video", "1. Video", "#6366f1"],
          ["original_audio", "2. Original Audio", "#0ea5e9"],
          ["translated_audio", "3. Translated Audio", "#22c55e"],
          ["subtitles", "4. Subtitles", "#eab308"],
          ["masks", "5. Masks", "#3b82f6"],
          ["logos", "6. Logos", "#10b981"],
          ["kols", "7. KOL Banners", "#a855f7"],
          ["sponsors", "8. Sponsor Mid-Rolls", "#f97316"],
        ];
        const conflicts = tl.conflicts || [];
        body.innerHTML = `
          <div class="toolbar" style="margin:0 0 10px;justify-content:space-between;flex-wrap:wrap;gap:6px;">
            <div class="toolbar-group" style="gap:6px;">
              <span class="tag">Main: ${A().formatDuration(dur, true)}</span>
              <span class="tag tag-accent">With Sponsors: ${A().formatDuration(tl.total_with_sponsors_sec || dur, true)}</span>
              <span class="tag ${conflicts.length ? "tag-warn" : "tag-ok"}">${conflicts.length ? `⚠ ${conflicts.length} Conflict(s)` : "✓ No Conflicts"}</span>
            </div>
            <label class="small">Zoom: <input type="range" id="tl8-zoom" min="1" max="4" step="0.5" value="1" style="width:90px;" /></label>
          </div>
          ${conflicts.length ? `<div class="compat-warning" style="margin-bottom:8px;">${conflicts.map((c) => `• ${esc(c.message)}`).join("<br/>")}</div>` : ""}
          <div id="tl8-scroll" style="overflow-x:auto;border:1px solid var(--border);border-radius:8px;padding:8px;background:var(--bg-subtle,rgba(0,0,0,0.2));">
            <div id="tl8-inner" style="min-width:100%;display:grid;gap:6px;">
              ${defs.map(([k, lbl, col]) => {
                const items = tracks[k] || [];
                return `<div style="display:grid;grid-template-columns:145px 1fr;align-items:center;gap:8px;">
                  <div class="small" style="font-weight:700;white-space:nowrap;">${lbl} (${items.length})</div>
                  <div style="position:relative;height:24px;background:rgba(255,255,255,0.04);border-radius:4px;overflow:hidden;">
                    ${items.slice(0, 120).map((it) => {
                      const left = Math.max(0, Math.min(99, (it.start / dur) * 100));
                      const width = Math.max(1.2, Math.min(100 - left, ((it.end - it.start) / dur) * 100));
                      return `<div data-tl8-seek="${it.start}" title="${esc(it.label)} (${it.start}s–${it.end}s)" style="position:absolute;left:${left}%;width:${width}%;top:2px;bottom:2px;background:${col};opacity:${it.enabled === false ? 0.25 : 0.82};border-radius:3px;padding:0 4px;font-size:10px;line-height:20px;color:#fff;overflow:hidden;white-space:nowrap;cursor:pointer;">${esc(it.label)}</div>`;
                    }).join("")}
                  </div>
                </div>`;
              }).join("")}
            </div>
          </div>
        `;
        document.getElementById("tl8-zoom").oninput = (e) => {
          document.getElementById("tl8-inner").style.minWidth = `${Math.round(parseFloat(e.target.value) * 100)}%`;
        };
        body.querySelectorAll("[data-tl8-seek]").forEach((node) => {
          node.onclick = () => { A().seekVideo(parseFloat(node.dataset.tl8Seek) || 0); A().closeModal(); };
        });
      } catch (err) {
        body.innerHTML = `<div class="compat-warning">${esc(err.message)}</div>`;
      }
    });
  }

  function renderPanel(el, state) {
    const p = state.project;
    if (!p) {
      el.innerHTML = `<div class="muted" style="padding:18px;">Import a video to add Blur/Mosaic Masks, Chroma-Key Logos, KOL Banners, and Sponsor Mid-Roll Ads.</div>`;
      return;
    }
    const comp = ensureComp(p);
    const vid = document.getElementById("studio-video");
    const curT = vid && Number.isFinite(vid.currentTime) ? Math.round(vid.currentTime * 100) / 100 : 0;

    el.innerHTML = `
      <div class="toolbar" style="margin-bottom:8px;flex-wrap:wrap;gap:6px;justify-content:space-between;">
        <div class="toolbar-group" style="gap:5px;flex-wrap:wrap;">
          <button class="btn btn-sm ${st.activeTab === "masks" ? "btn-primary" : ""}" data-ov-tab="masks">🔲 Masks (${comp.masks.length})</button>
          <button class="btn btn-sm ${st.activeTab === "logos" ? "btn-primary" : ""}" data-ov-tab="logos">🖼 Logos (${comp.logos.length})</button>
          <button class="btn btn-sm ${st.activeTab === "kols" ? "btn-primary" : ""}" data-ov-tab="kols">🎥 KOL Banners (${comp.kols.length})</button>
          <button class="btn btn-sm ${st.activeTab === "sponsors" ? "btn-primary" : ""}" data-ov-tab="sponsors">📢 Sponsors (${comp.sponsors.length})</button>
          <button class="btn btn-sm ${st.activeTab === "enhance" ? "btn-primary" : ""}" data-ov-tab="enhance">✨ Video Enhance${comp.enhance?.enabled ? " ●" : ""}</button>
        </div>
        <div class="toolbar-group" style="gap:5px;flex-wrap:wrap;">
          <button class="btn btn-sm ${st.editOverlayOnVideo ? "btn-warn" : ""}" id="ov-toggle-edit" title="Enable direct dragging & resizing of Masks, Logos & KOL on the Video Preview">✏ ${st.editOverlayOnVideo ? "Editing On Video" : "Edit On Video"}</button>
          <button class="btn btn-sm" id="ov-live-prev" title="Render exact real FFmpeg composited preview frame at current playhead">👁 FFmpeg Preview</button>
          <button class="btn btn-sm" id="ov-8track" title="Inspect all 8 Timeline Tracks & Overlay Conflicts">📊 8-Track Timeline</button>
        </div>
      </div>

      <div id="ov-tab-body"></div>
    `;

    el.querySelectorAll("[data-ov-tab]").forEach((b) => {
      b.onclick = () => { st.activeTab = b.dataset.ovTab; renderPanel(el, state); };
    });
    document.getElementById("ov-toggle-edit").onclick = () => {
      st.editOverlayOnVideo = !st.editOverlayOnVideo;
      if (!st.editOverlayOnVideo) st.drawNewMaskMode = false;
      drawVideoOverlayCanvas();
      renderPanel(el, state);
    };
    document.getElementById("ov-live-prev").onclick = () => openLivePreviewModal();
    document.getElementById("ov-8track").onclick = () => open8TrackTimelineModal();

    const body = document.getElementById("ov-tab-body");

    // ------------------ TAB 1: MULTI-BOX MASKS ------------------
    if (st.activeTab === "masks") {
      body.innerHTML = `
        <div class="toolbar-group" style="gap:6px;margin-bottom:8px;flex-wrap:wrap;">
          <button class="btn btn-xs btn-primary" id="mk-draw">✏ Draw Box on Video</button>
          <button class="btn btn-xs" id="mk-add-sub">＋ Hide Bottom Subtitles</button>
          <button class="btn btn-xs" id="mk-add-logo">＋ Hide Top-Right Logo</button>
        </div>
        ${
          comp.masks.length === 0
            ? `<div class="studio-card small muted">No masks added. Click <strong>Draw Box on Video</strong> or a quick preset to hide Chinese subtitles, old logos, or unwanted objects.</div>`
            : `<div style="display:grid;gap:8px;">
                ${comp.masks.map((m, i) => `
                  <div class="studio-card" style="margin:0;padding:8px 10px;">
                    <div class="toolbar" style="margin:0 0 6px;justify-content:space-between;flex-wrap:wrap;gap:6px;">
                      <div class="toolbar-group" style="gap:6px;">
                        <input type="checkbox" data-mk-f="enabled" data-i="${i}" ${m.enabled ? "checked" : ""} />
                        <input type="text" data-mk-f="label" data-i="${i}" value="${esc(m.label)}" style="width:120px;height:26px;" />
                        <select data-mk-f="mode" data-i="${i}" class="compact-select" style="height:26px;">
                          <option value="blur" ${m.mode === "blur" ? "selected" : ""}>Blur</option>
                          <option value="mosaic" ${m.mode === "mosaic" ? "selected" : ""}>Pixel Mosaic</option>
                          <option value="blackout" ${m.mode === "blackout" ? "selected" : ""}>Solid Black</option>
                        </select>
                      </div>
                      <div class="toolbar-group" style="gap:5px;">
                        <button class="btn btn-xs" data-mk-kf="${i}" title="Record current X/Y position as keyframe at playhead (${curT}s) for motion tracking">📍 +Keyframe (${(m.keyframes || []).length})</button>
                        <button class="btn btn-xs btn-danger" data-mk-del="${i}">✕</button>
                      </div>
                    </div>
                    <div class="toolbar-group small" style="gap:8px;flex-wrap:wrap;">
                      <label>X <input type="number" step="0.01" min="0" max="1" data-mk-f="x" data-i="${i}" value="${m.x}" style="width:58px;height:24px;" /></label>
                      <label>Y <input type="number" step="0.01" min="0" max="1" data-mk-f="y" data-i="${i}" value="${m.y}" style="width:58px;height:24px;" /></label>
                      <label>W <input type="number" step="0.01" min="0.02" max="1" data-mk-f="w" data-i="${i}" value="${m.w}" style="width:58px;height:24px;" /></label>
                      <label>H <input type="number" step="0.01" min="0.02" max="1" data-mk-f="h" data-i="${i}" value="${m.h}" style="width:58px;height:24px;" /></label>
                      ${m.mode === "blur" ? `<label>Blur <input type="number" min="2" max="50" data-mk-f="blur_strength" data-i="${i}" value="${m.blur_strength}" style="width:54px;height:24px;" /></label>` : ""}
                      ${m.mode === "mosaic" ? `<label>Px <input type="number" min="4" max="48" data-mk-f="mosaic_size" data-i="${i}" value="${m.mosaic_size}" style="width:54px;height:24px;" /></label>` : ""}
                      <label>Start(s) <input type="number" step="0.5" min="0" data-mk-f="start_sec" data-i="${i}" value="${m.start_sec}" style="width:60px;height:24px;" /></label>
                      <label>End(s,0=all) <input type="number" step="0.5" min="0" data-mk-f="end_sec" data-i="${i}" value="${m.end_sec}" style="width:64px;height:24px;" /></label>
                    </div>
                  </div>`).join("")}
              </div>`
        }
      `;
      document.getElementById("mk-draw").onclick = () => {
        st.editOverlayOnVideo = true;
        st.drawNewMaskMode = true;
        drawVideoOverlayCanvas();
        A().toast("Click and drag directly on the Video Preview to draw a new mask box!", "info");
      };
      const addPresetMask = (label, x, y, w, h, mode) => {
        A().pushUndo();
        comp.masks.push({ id: `mask_${Date.now().toString(36)}`, label, enabled: true, mode, x, y, w, h, blur_strength: 22, mosaic_size: 16, start_sec: 0, end_sec: 0, keyframes: [] });
        st.editOverlayOnVideo = true;
        saveCompositing(true);
        renderPanel(el, state);
      };
      document.getElementById("mk-add-sub").onclick = () => addPresetMask("Subtitle Mask", 0.08, 0.80, 0.84, 0.14, "blur");
      document.getElementById("mk-add-logo").onclick = () => addPresetMask("Logo Mask", 0.78, 0.03, 0.19, 0.11, "mosaic");
      body.querySelectorAll("[data-mk-f]").forEach((inp) => {
        inp.onchange = () => {
          const m = comp.masks[parseInt(inp.dataset.i, 10)];
          const f = inp.dataset.mkF;
          m[f] = inp.type === "checkbox" ? inp.checked : inp.type === "number" ? parseFloat(inp.value) || 0 : inp.value;
          saveCompositing(false);
          if (f === "mode") renderPanel(el, state);
        };
      });
      body.querySelectorAll("[data-mk-kf]").forEach((b) => {
        b.onclick = () => {
          const m = comp.masks[parseInt(b.dataset.mkKf, 10)];
          const v = document.getElementById("studio-video");
          const t = v && Number.isFinite(v.currentTime) ? Math.round(v.currentTime * 100) / 100 : 0;
          m.keyframes = (m.keyframes || []).filter((k) => Math.abs(k.t - t) > 0.05);
          m.keyframes.push({ t, x: m.x, y: m.y, w: m.w, h: m.h });
          saveCompositing(true);
          A().toast(`Added motion keyframe at ${t}s for '${m.label}'.`, "ok");
          renderPanel(el, state);
        };
      });
      body.querySelectorAll("[data-mk-del]").forEach((b) => {
        b.onclick = () => { A().pushUndo(); comp.masks.splice(parseInt(b.dataset.mkDel, 10), 1); saveCompositing(true); renderPanel(el, state); };
      });
    }

    // ------------------ TAB 2: LOGOS + CHROMA KEY ------------------
    else if (st.activeTab === "logos") {
      body.innerHTML = `
        <div class="toolbar-group" style="gap:6px;margin-bottom:8px;flex-wrap:wrap;">
          <label class="btn btn-xs btn-primary" style="cursor:pointer;">⬆ Upload Logo (PNG/JPG)<input type="file" id="lg-up" accept="image/*" style="display:none;" /></label>
          <button class="btn btn-xs" id="lg-pick">📂 Pick Logo File</button>
        </div>
        ${
          comp.logos.length === 0
            ? `<div class="studio-card small muted">No logos added. Upload a transparent PNG or green-screen JPG logo and drag it on the preview.</div>`
            : `<div style="display:grid;gap:8px;">
                ${comp.logos.map((l, i) => `
                  <div class="studio-card" style="margin:0;padding:8px 10px;">
                    <div class="toolbar" style="margin:0 0 6px;justify-content:space-between;flex-wrap:wrap;gap:6px;">
                      <div class="toolbar-group" style="gap:6px;">
                        <input type="checkbox" data-lg-f="enabled" data-i="${i}" ${l.enabled ? "checked" : ""} />
                        <input type="text" data-lg-f="label" data-i="${i}" value="${esc(l.label)}" style="width:120px;height:26px;" />
                        <select data-lg-f="preset" data-i="${i}" class="compact-select" style="height:26px;">
                          <option value="top_right" ${l.preset === "top_right" ? "selected" : ""}>Top Right</option>
                          <option value="top_left" ${l.preset === "top_left" ? "selected" : ""}>Top Left</option>
                          <option value="bottom_right" ${l.preset === "bottom_right" ? "selected" : ""}>Bottom Right</option>
                          <option value="bottom_left" ${l.preset === "bottom_left" ? "selected" : ""}>Bottom Left</option>
                          <option value="center" ${l.preset === "center" ? "selected" : ""}>Center</option>
                          <option value="custom" ${l.preset === "custom" ? "selected" : ""}>Custom (Drag)</option>
                        </select>
                      </div>
                      <button class="btn btn-xs btn-danger" data-lg-del="${i}">✕</button>
                    </div>
                    <div class="toolbar-group small" style="gap:8px;flex-wrap:wrap;">
                      <label>Width <input type="number" step="0.02" min="0.03" max="0.8" data-lg-f="w" data-i="${i}" value="${l.w}" style="width:58px;height:24px;" /></label>
                      <label>Opacity <input type="number" step="0.05" min="0.05" max="1" data-lg-f="opacity" data-i="${i}" value="${l.opacity}" style="width:58px;height:24px;" /></label>
                      <label>Start(s) <input type="number" step="0.5" min="0" data-lg-f="start_sec" data-i="${i}" value="${l.start_sec}" style="width:58px;height:24px;" /></label>
                      <label>End(s) <input type="number" step="0.5" min="0" data-lg-f="end_sec" data-i="${i}" value="${l.end_sec}" style="width:58px;height:24px;" /></label>
                      <label><input type="checkbox" data-lg-f="chroma_key_enabled" data-i="${i}" ${l.chroma_key_enabled ? "checked" : ""} /> Chroma Key</label>
                      ${l.chroma_key_enabled ? `
                        <input type="color" data-lg-f="chroma_color" data-i="${i}" value="${esc(l.chroma_color || "#00ff00")}" style="width:30px;height:24px;padding:0;" />
                        <label>Sim <input type="number" step="0.02" min="0.01" max="0.5" data-lg-f="chroma_similarity" data-i="${i}" value="${l.chroma_similarity}" style="width:54px;height:24px;" /></label>
                        <label>Blend <input type="number" step="0.02" min="0" max="0.5" data-lg-f="chroma_blend" data-i="${i}" value="${l.chroma_blend}" style="width:54px;height:24px;" /></label>
                        <label>Smooth <input type="number" step="0.05" min="0" max="1" data-lg-f="chroma_smoothness" data-i="${i}" value="${l.chroma_smoothness}" style="width:54px;height:24px;" /></label>
                      ` : ""}
                    </div>
                  </div>`).join("")}
              </div>`
        }
      `;
      const addLogoPath = (label, path) => {
        A().pushUndo();
        comp.logos.push({ id: `logo_${Date.now().toString(36)}`, label, enabled: true, image_path: path, x: 0.82, y: 0.04, w: 0.15, h: 0.0, opacity: 0.95, preset: "top_right", start_sec: 0, end_sec: 0, chroma_key_enabled: false, chroma_color: "#00ff00", chroma_similarity: 0.18, chroma_blend: 0.08, chroma_smoothness: 0.20 });
        saveCompositing(true);
        renderPanel(el, state);
      };
      document.getElementById("lg-up").onchange = async (e) => {
        const f = e.target.files?.[0];
        if (!f) return;
        try {
          const up = await uploadOverlayAsset(p.id, "logo", f);
          addLogoPath(f.name.replace(/\.[^.]+$/, "").slice(0, 20), up.path);
          A().toast(`Logo '${f.name}' imported!`, "ok");
        } catch (err) { A().toast(err.message, "err"); }
      };
      document.getElementById("lg-pick").onclick = async () => {
        const r = await A().api("/api/dialogs/pick-image");
        if (r.path) addLogoPath(r.path.split(/[\\/]/).pop().slice(0, 20), r.path);
      };
      body.querySelectorAll("[data-lg-f]").forEach((inp) => {
        inp.onchange = () => {
          const l = comp.logos[parseInt(inp.dataset.i, 10)];
          const f = inp.dataset.lgF;
          l[f] = inp.type === "checkbox" ? inp.checked : inp.type === "number" ? parseFloat(inp.value) || 0 : inp.value;
          saveCompositing(false);
          if (f === "chroma_key_enabled") renderPanel(el, state);
        };
      });
      body.querySelectorAll("[data-lg-del]").forEach((b) => {
        b.onclick = () => { A().pushUndo(); comp.logos.splice(parseInt(b.dataset.lgDel, 10), 1); saveCompositing(true); renderPanel(el, state); };
      });
    }

    // ------------------ TAB 3: KOL VIDEO BANNERS ------------------
    else if (st.activeTab === "kols") {
      body.innerHTML = `
        <div class="toolbar-group" style="gap:6px;margin-bottom:8px;flex-wrap:wrap;">
          <label class="btn btn-xs btn-primary" style="cursor:pointer;">⬆ Upload KOL Video (Green/Blue Screen)<input type="file" id="kl-up" accept="video/*" style="display:none;" /></label>
          <button class="btn btn-xs" id="kl-pick">📂 Pick KOL Video</button>
        </div>
        ${
          comp.kols.length === 0
            ? `<div class="studio-card small muted">No KOL presenter overlays added. Import a green-screen or blue-screen video for automatic Chroma Key + Despill + Edge Feathering + Loop playback.</div>`
            : `<div style="display:grid;gap:8px;">
                ${comp.kols.map((k, i) => `
                  <div class="studio-card" style="margin:0;padding:8px 10px;">
                    <div class="toolbar" style="margin:0 0 6px;justify-content:space-between;flex-wrap:wrap;gap:6px;">
                      <div class="toolbar-group" style="gap:6px;">
                        <input type="checkbox" data-kl-f="enabled" data-i="${i}" ${k.enabled ? "checked" : ""} />
                        <input type="text" data-kl-f="label" data-i="${i}" value="${esc(k.label)}" style="width:125px;height:26px;" />
                        <select data-kl-f="despill_type" data-i="${i}" class="compact-select" style="height:26px;">
                          <option value="green" ${k.despill_type === "green" ? "selected" : ""}>🟢 Green Screen</option>
                          <option value="blue" ${k.despill_type === "blue" ? "selected" : ""}>🔵 Blue Screen</option>
                        </select>
                        <label class="small"><input type="checkbox" data-kl-f="loop_enabled" data-i="${i}" ${k.loop_enabled ? "checked" : ""} /> Loop</label>
                        <label class="small"><input type="checkbox" data-kl-f="despill_enabled" data-i="${i}" ${k.despill_enabled ? "checked" : ""} /> Despill</label>
                      </div>
                      <button class="btn btn-xs btn-danger" data-kl-del="${i}">✕</button>
                    </div>
                    <div class="toolbar-group small" style="gap:8px;flex-wrap:wrap;">
                      <label>Scale <input type="number" step="0.02" min="0.1" max="1.0" data-kl-f="scale" data-i="${i}" value="${k.scale}" style="width:56px;height:24px;" /></label>
                      <label>X <input type="number" step="0.02" min="0" max="0.95" data-kl-f="x" data-i="${i}" value="${k.x}" style="width:54px;height:24px;" /></label>
                      <label>Y <input type="number" step="0.02" min="0" max="0.95" data-kl-f="y" data-i="${i}" value="${k.y}" style="width:54px;height:24px;" /></label>
                      <label>Sim <input type="number" step="0.02" min="0.01" max="0.55" data-kl-f="chroma_similarity" data-i="${i}" value="${k.chroma_similarity}" style="width:54px;height:24px;" /></label>
                      <label>Blend <input type="number" step="0.02" min="0" max="0.5" data-kl-f="chroma_blend" data-i="${i}" value="${k.chroma_blend}" style="width:54px;height:24px;" /></label>
                      <label>Feather <input type="number" step="0.5" min="0" max="6" data-kl-f="edge_feather" data-i="${i}" value="${k.edge_feather}" style="width:50px;height:24px;" /></label>
                      <label>Start(s) <input type="number" step="0.5" min="0" data-kl-f="start_sec" data-i="${i}" value="${k.start_sec}" style="width:56px;height:24px;" /></label>
                      <label>End(s) <input type="number" step="0.5" min="0" data-kl-f="end_sec" data-i="${i}" value="${k.end_sec}" style="width:56px;height:24px;" /></label>
                      <label><input type="checkbox" data-kl-f="audio_enabled" data-i="${i}" ${k.audio_enabled ? "checked" : ""} /> KOL Audio</label>
                      ${k.audio_enabled ? `<label>Vol <input type="number" step="0.1" min="0" max="2" data-kl-f="audio_volume" data-i="${i}" value="${k.audio_volume}" style="width:50px;height:24px;" /></label>` : ""}
                    </div>
                  </div>`).join("")}
              </div>`
        }
      `;
      const addKolPath = (label, path) => {
        A().pushUndo();
        comp.kols.push({ id: `kol_${Date.now().toString(36)}`, label, enabled: true, video_path: path, x: 0.66, y: 0.56, scale: 0.32, start_sec: 0, end_sec: 0, loop_enabled: true, chroma_key_enabled: true, chroma_color: "#00ff00", chroma_similarity: 0.22, chroma_blend: 0.10, despill_enabled: true, despill_type: "green", edge_feather: 1.5, audio_enabled: false, audio_volume: 0.8, opacity: 1.0 });
        saveCompositing(true);
        renderPanel(el, state);
      };
      document.getElementById("kl-up").onchange = async (e) => {
        const f = e.target.files?.[0];
        if (!f) return;
        try {
          const up = await uploadOverlayAsset(p.id, "kol", f);
          addKolPath(f.name.replace(/\.[^.]+$/, "").slice(0, 20), up.path);
          A().toast(`KOL banner '${f.name}' imported!`, "ok");
        } catch (err) { A().toast(err.message, "err"); }
      };
      document.getElementById("kl-pick").onclick = async () => {
        const r = await A().api("/api/dialogs/pick-video");
        if (r.path) addKolPath(r.path.split(/[\\/]/).pop().slice(0, 20), r.path);
      };
      body.querySelectorAll("[data-kl-f]").forEach((inp) => {
        inp.onchange = () => {
          const k = comp.kols[parseInt(inp.dataset.i, 10)];
          const f = inp.dataset.klF;
          k[f] = inp.type === "checkbox" ? inp.checked : inp.type === "number" ? parseFloat(inp.value) || 0 : inp.value;
          if (f === "despill_type") k.chroma_color = k.despill_type === "blue" ? "#0000ff" : "#00ff00";
          saveCompositing(false);
          if (f === "audio_enabled") renderPanel(el, state);
        };
      });
      body.querySelectorAll("[data-kl-del]").forEach((b) => {
        b.onclick = () => { A().pushUndo(); comp.kols.splice(parseInt(b.dataset.klDel, 10), 1); saveCompositing(true); renderPanel(el, state); };
      });
    }

    // ------------------ TAB 4: SPONSOR MID-ROLL ADS ------------------
    else if (st.activeTab === "sponsors") {
      body.innerHTML = `
        <div class="toolbar-group" style="gap:6px;margin-bottom:8px;flex-wrap:wrap;">
          <label class="btn btn-xs btn-primary" style="cursor:pointer;">⬆ Upload Sponsor Ad Video<input type="file" id="sp-up" accept="video/*" style="display:none;" /></label>
          <button class="btn btn-xs" id="sp-pick">📂 Pick Sponsor Video</button>
          <span class="tag tag-ok" title="Stage B clean concatenation guarantees ZERO masks, logos, or KOL banners ever cover sponsor frames">🛡 Overlays Automatically Excluded During Sponsors</span>
        </div>
        ${
          comp.sponsors.length === 0
            ? `<div class="studio-card small muted">No sponsor ads configured. Import one or more sponsor video clips to insert automatically 1×, 2×, or 3× (or at manual timestamps) with clean overlay restoration after each break.</div>`
            : `<div style="display:grid;gap:8px;">
                ${comp.sponsors.map((s, i) => `
                  <div class="studio-card" style="margin:0;padding:8px 10px;">
                    <div class="toolbar" style="margin:0 0 6px;justify-content:space-between;flex-wrap:wrap;gap:6px;">
                      <div class="toolbar-group" style="gap:6px;">
                        <input type="checkbox" data-sp-f="enabled" data-i="${i}" ${s.enabled ? "checked" : ""} />
                        <input type="text" data-sp-f="label" data-i="${i}" value="${esc(s.label)}" style="width:130px;height:26px;" />
                        <select data-sp-f="insert_mode" data-i="${i}" class="compact-select" style="height:26px;">
                          <option value="auto" ${s.insert_mode === "auto" ? "selected" : ""}>Auto Mid-Roll</option>
                          <option value="manual" ${s.insert_mode === "manual" ? "selected" : ""}>Manual Timestamps</option>
                        </select>
                        ${s.insert_mode === "auto" ? `
                          <select data-sp-f="insert_count" data-i="${i}" class="compact-select" style="height:26px;">
                            <option value="1" ${Number(s.insert_count) === 1 ? "selected" : ""}>Insert 1× (50%)</option>
                            <option value="2" ${Number(s.insert_count) === 2 ? "selected" : ""}>Insert 2× (33%, 67%)</option>
                            <option value="3" ${Number(s.insert_count) === 3 ? "selected" : ""}>Insert 3× (25%, 50%, 75%)</option>
                          </select>` : `
                          <input type="text" data-sp-times="${i}" placeholder="e.g. 15, 45, 90" value="${esc((s.insert_timestamps || []).join(", "))}" style="width:140px;height:26px;" title="Comma-separated insertion timestamps in seconds" />`}
                      </div>
                      <button class="btn btn-xs btn-danger" data-sp-del="${i}">✕</button>
                    </div>
                    <div class="toolbar-group small" style="gap:8px;flex-wrap:wrap;">
                      <label>Max Dur(s,0=full) <input type="number" step="0.5" min="0" data-sp-f="duration_sec" data-i="${i}" value="${s.duration_sec}" style="width:62px;height:24px;" /></label>
                      <label>Ad Vol <input type="number" step="0.1" min="0" max="2" data-sp-f="audio_volume" data-i="${i}" value="${s.audio_volume}" style="width:54px;height:24px;" /></label>
                      <label><input type="checkbox" data-sp-f="preserve_aspect" data-i="${i}" ${s.preserve_aspect !== false ? "checked" : ""} /> Preserve Aspect Ratio</label>
                    </div>
                  </div>`).join("")}
              </div>`
        }
      `;
      const addSponsorPath = (label, path) => {
        A().pushUndo();
        comp.sponsors.push({ id: `ad_${Date.now().toString(36)}`, label, enabled: true, video_path: path, insert_mode: "auto", insert_count: 1, insert_timestamps: [], duration_sec: 0, audio_volume: 1.0, preserve_aspect: true });
        saveCompositing(true);
        renderPanel(el, state);
      };
      document.getElementById("sp-up").onchange = async (e) => {
        const f = e.target.files?.[0];
        if (!f) return;
        try {
          const up = await uploadOverlayAsset(p.id, "sponsor", f);
          addSponsorPath(f.name.replace(/\.[^.]+$/, "").slice(0, 20), up.path);
          A().toast(`Sponsor ad '${f.name}' imported!`, "ok");
        } catch (err) { A().toast(err.message, "err"); }
      };
      document.getElementById("sp-pick").onclick = async () => {
        const r = await A().api("/api/dialogs/pick-video");
        if (r.path) addSponsorPath(r.path.split(/[\\/]/).pop().slice(0, 20), r.path);
      };
      body.querySelectorAll("[data-sp-f]").forEach((inp) => {
        inp.onchange = () => {
          const s = comp.sponsors[parseInt(inp.dataset.i, 10)];
          const f = inp.dataset.spF;
          s[f] = inp.type === "checkbox" ? inp.checked : (f === "insert_count" ? parseInt(inp.value, 10) : inp.type === "number" ? parseFloat(inp.value) || 0 : inp.value);
          saveCompositing(false);
          if (f === "insert_mode") renderPanel(el, state);
        };
      });
      body.querySelectorAll("[data-sp-times]").forEach((inp) => {
        inp.onchange = () => {
          const s = comp.sponsors[parseInt(inp.dataset.spTimes, 10)];
          s.insert_timestamps = inp.value.split(",").map((x) => parseFloat(x.trim())).filter((n) => Number.isFinite(n) && n > 0);
          saveCompositing(false);
        };
      });
      body.querySelectorAll("[data-sp-del]").forEach((b) => {
        b.onclick = () => { A().pushUndo(); comp.sponsors.splice(parseInt(b.dataset.spDel, 10), 1); saveCompositing(true); renderPanel(el, state); };
      });
    }

    // ------------------ TAB 5: V3 VIDEO QUALITY ENHANCEMENT ------------------
    else if (st.activeTab === "enhance") {
      const e = comp.enhance;
      body.innerHTML = `
        <div class="studio-card" style="margin:0;padding:10px 12px;display:grid;gap:10px;">
          <div class="toolbar" style="margin:0;justify-content:space-between;flex-wrap:wrap;gap:8px;">
            <label style="font-weight:700;"><input type="checkbox" id="en-enabled" ${e.enabled ? "checked" : ""} /> ✨ Enable V3 Video Quality Enhancement (Zero overhead when OFF)</label>
            <div class="toolbar-group" style="gap:6px;">
              <button class="btn btn-xs" id="en-preview">👁 Preview Enhanced Frame</button>
              <button class="btn btn-xs" id="en-reset">↺ Reset Neutral</button>
            </div>
          </div>
          <div class="toolbar-group small" style="gap:12px;flex-wrap:wrap;">
            <label>Denoise <input type="range" min="0" max="1" step="0.05" id="en-dn" value="${e.denoise_strength}" style="width:90px;" /> <span class="mono">${Math.round(e.denoise_strength * 100)}%</span></label>
            <label>Sharpen <input type="range" min="0" max="1" step="0.05" id="en-sh" value="${e.sharpen_strength}" style="width:90px;" /> <span class="mono">${Math.round(e.sharpen_strength * 100)}%</span></label>
            <label>Brightness <input type="range" min="-0.4" max="0.4" step="0.02" id="en-br" value="${e.brightness}" style="width:90px;" /> <span class="mono">${Number(e.brightness).toFixed(2)}</span></label>
            <label>Contrast <input type="range" min="0.5" max="1.8" step="0.05" id="en-ct" value="${e.contrast}" style="width:90px;" /> <span class="mono">${Number(e.contrast).toFixed(2)}×</span></label>
            <label>Saturation <input type="range" min="0" max="2.2" step="0.05" id="en-st" value="${e.saturation}" style="width:90px;" /> <span class="mono">${Number(e.saturation).toFixed(2)}×</span></label>
          </div>
          <div class="toolbar-group small" style="gap:12px;flex-wrap:wrap;">
            <label>Lanczos Upscale
              <select id="en-up" class="compact-select" style="height:26px;">
                <option value="original" ${e.upscale_mode === "original" ? "selected" : ""}>Original (No Upscale)</option>
                <option value="1080p" ${e.upscale_mode === "1080p" ? "selected" : ""}>1080p Full HD</option>
                <option value="1440p" ${e.upscale_mode === "1440p" ? "selected" : ""}>1440p QHD</option>
                <option value="2160p" ${e.upscale_mode === "2160p" ? "selected" : ""}>2160p 4K UHD</option>
              </select>
            </label>
            <label>Aspect Ratio
              <select id="en-ar" class="compact-select" style="height:26px;">
                <option value="original" ${e.aspect_ratio === "original" ? "selected" : ""}>Original</option>
                <option value="16:9" ${e.aspect_ratio === "16:9" ? "selected" : ""}>16:9 YouTube / Landscape</option>
                <option value="9:16" ${e.aspect_ratio === "9:16" ? "selected" : ""}>9:16 TikTok / Reels / Shorts</option>
                <option value="1:1" ${e.aspect_ratio === "1:1" ? "selected" : ""}>1:1 Square</option>
                <option value="4:5" ${e.aspect_ratio === "4:5" ? "selected" : ""}>4:5 Social Feed</option>
              </select>
            </label>
            <label>Fill Mode
              <select id="en-fill" class="compact-select" style="height:26px;">
                <option value="pad_blur" ${e.aspect_fill_mode === "pad_blur" ? "selected" : ""}>Blurred Background Fit</option>
                <option value="pad_black" ${e.aspect_fill_mode === "pad_black" ? "selected" : ""}>Clean Black Bars</option>
                <option value="crop_fill" ${e.aspect_fill_mode === "crop_fill" ? "selected" : ""}>Center Crop Fill</option>
              </select>
            </label>
            <label><input type="checkbox" id="en-stab" ${e.stabilize ? "checked" : ""} /> 🎥 Video Stabilization (Deshake)</label>
          </div>
        </div>
      `;
      const syncEnh = (rerender = false) => {
        comp.enhance.enabled = document.getElementById("en-enabled").checked;
        comp.enhance.denoise_strength = parseFloat(document.getElementById("en-dn").value) || 0;
        comp.enhance.sharpen_strength = parseFloat(document.getElementById("en-sh").value) || 0;
        comp.enhance.brightness = parseFloat(document.getElementById("en-br").value) || 0;
        comp.enhance.contrast = parseFloat(document.getElementById("en-ct").value) || 1;
        comp.enhance.saturation = parseFloat(document.getElementById("en-st").value) || 1;
        comp.enhance.upscale_mode = document.getElementById("en-up").value;
        comp.enhance.aspect_ratio = document.getElementById("en-ar").value;
        comp.enhance.aspect_fill_mode = document.getElementById("en-fill").value;
        comp.enhance.stabilize = document.getElementById("en-stab").checked;
        saveCompositing(false);
        if (rerender) renderPanel(el, state);
      };
      ["en-dn", "en-sh", "en-br", "en-ct", "en-st"].forEach((id) => {
        const node = document.getElementById(id);
        node.oninput = () => {
          const v = parseFloat(node.value);
          node.nextElementSibling.textContent = (id === "en-dn" || id === "en-sh") ? `${Math.round(v * 100)}%` : id === "en-br" ? v.toFixed(2) : `${v.toFixed(2)}×`;
        };
        node.onchange = () => syncEnh(false);
      });
      ["en-enabled", "en-up", "en-ar", "en-fill", "en-stab"].forEach((id) => {
        document.getElementById(id).onchange = () => syncEnh(id === "en-enabled");
      });
      document.getElementById("en-preview").onclick = () => { syncEnh(false); setTimeout(() => openLivePreviewModal(), 150); };
      document.getElementById("en-reset").onclick = () => {
        comp.enhance = { enabled: false, denoise_strength: 0, sharpen_strength: 0, upscale_mode: "original", brightness: 0, contrast: 1, saturation: 1, aspect_ratio: "original", aspect_fill_mode: "pad_black", stabilize: false };
        saveCompositing(true);
        renderPanel(el, state);
      };
    }

    drawVideoOverlayCanvas();
  }

  return {
    renderPanel,
    drawVideoOverlayCanvas,
    bindOverlayCanvasEvents,
    applyUiLanguage,
    toggleUiLanguage,
    openLivePreviewModal,
    open8TrackTimelineModal,
  };
})();
