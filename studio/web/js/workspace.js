/* ==========================================================================
   Zack AI Video Translator Studio — Dynamic Docking & Floating Workspace Engine
   Supports:
     - 11 independently movable panels across 5 dock zones + Floating Windows
     - Drag-and-drop panel headers with live docking drop-zone guides
     - Tab reordering, double-click header to maximize/restore, collapse, hide
     - Horizontal & vertical splitters with min/max bounds
     - 7 predefined workspace presets + Save/Save As/Reset/Import/Export layouts
     - Custom accent colors + full persistence across restarts
   ========================================================================== */

window.StudioWorkspace = (function () {
  const ACCENTS = [
    { name: "Indigo", hex: "#6366f1" },
    { name: "Blue", hex: "#3b82f6" },
    { name: "Emerald", hex: "#10b981" },
    { name: "Violet", hex: "#8b5cf6" },
    { name: "Rose", hex: "#ec4899" },
    { name: "Amber", hex: "#f59e0b" },
  ];

  const ws = {
    panelsMeta: [],
    presets: [],
    customLayouts: [],
    activeLayoutId: "default",
    accentColor: "#6366f1",
    uiMode: "advanced", // "easy" | "advanced"
    layout: null,
    maximizedPanelId: null,
    draggingPanelId: null,
    vlDrawerOpen: false,
    zCounter: 210,
    _saveTimer: null,
    panelRenderers: {},
  };

  function setUiMode(mode, persist = true) {
    const m = mode === "easy" ? "easy" : "advanced";
    ws.uiMode = m;
    document.documentElement.setAttribute("data-mode", m);
    document.getElementById("mode-btn-easy")?.classList.toggle("active", m === "easy");
    document.getElementById("mode-btn-adv")?.classList.toggle("active", m === "advanced");
    if (persist) schedulePersist();
    renderLayout();
    window.StudioApp.toast(
      m === "easy" ? "Easy Mode enabled — streamlined studio view." : "Advanced Mode enabled — full timeline, docking & pro controls.",
      "info"
    );
  }

  function applyProportionalSizes() {
    if (!ws.layout || !ws.layout.sizes) return;
    const vw = window.innerWidth || 1440;
    const vh = window.innerHeight || 900;
    // Balanced default proportions: ~18% Left, ~57% Center, ~25% Right
    if (vw <= 1380) {
      ws.layout.sizes.left_w = Math.round(Math.max(200, Math.min(245, vw * 0.175)));
      ws.layout.sizes.right_w = Math.round(Math.max(280, Math.min(340, vw * 0.245)));
      ws.layout.sizes.bottom_h = Math.round(Math.max(230, Math.min(290, vh * 0.36)));
    } else if (vw >= 2200) {
      ws.layout.sizes.left_w = Math.round(Math.min(400, vw * 0.17));
      ws.layout.sizes.right_w = Math.round(Math.min(520, vw * 0.23));
      ws.layout.sizes.bottom_h = Math.round(Math.min(460, vh * 0.34));
    }
  }

  async function openVoiceLibraryDrawer() {
    ws.vlDrawerOpen = true;
    const backdrop = document.getElementById("vl-drawer-backdrop");
    const body = document.getElementById("vl-drawer-body");
    if (!backdrop || !body) return;
    backdrop.classList.remove("hidden");
    await window.StudioVoiceLibrary.refresh();
    window.StudioVoiceLibrary.renderPanel(body, window.StudioApp.state);
  }

  function closeVoiceLibraryDrawer() {
    ws.vlDrawerOpen = false;
    document.getElementById("vl-drawer-backdrop")?.classList.add("hidden");
  }

  function registerPanelRenderer(panelId, fn) {
    ws.panelRenderers[panelId] = fn;
  }

  function getPanelMeta(panelId) {
    return ws.panelsMeta.find((p) => p.id === panelId) || { id: panelId, title: panelId, icon: "▢" };
  }

  function applyAccentColor(hex) {
    ws.accentColor = hex || "#6366f1";
    document.documentElement.style.setProperty("--accent", ws.accentColor);
    document.documentElement.style.setProperty("--accent-hover", ws.accentColor);
    // Soft translucent accent
    const h = ws.accentColor.replace("#", "");
    if (h.length === 6) {
      const r = parseInt(h.slice(0, 2), 16);
      const g = parseInt(h.slice(2, 4), 16);
      const b = parseInt(h.slice(4, 6), 16);
      document.documentElement.style.setProperty("--accent-soft", `rgba(${r},${g},${b},0.16)`);
      document.documentElement.style.setProperty("--bg-hover", `rgba(${r},${g},${b},0.11)`);
    }
  }

  async function init() {
    const data = await window.StudioApp.api("/api/workspace/layouts");
    ws.panelsMeta = data.panels || [];
    ws.presets = data.presets || [];
    ws.customLayouts = data.custom_layouts || [];
    ws.activeLayoutId = data.active_layout_id || "default";
    ws.layout = data.current_layout;
    ws.uiMode = data.ui_mode === "easy" ? "easy" : "advanced";
    document.documentElement.setAttribute("data-mode", ws.uiMode);
    document.getElementById("mode-btn-easy")?.classList.toggle("active", ws.uiMode === "easy");
    document.getElementById("mode-btn-adv")?.classList.toggle("active", ws.uiMode === "advanced");
    applyAccentColor(data.accent_color || "#6366f1");

    document.getElementById("mode-btn-easy")?.addEventListener("click", () => setUiMode("easy"));
    document.getElementById("mode-btn-adv")?.addEventListener("click", () => setUiMode("advanced"));
    document.getElementById("btn-open-vl-drawer")?.addEventListener("click", () => openVoiceLibraryDrawer());
    document.getElementById("vl-drawer-close")?.addEventListener("click", () => closeVoiceLibraryDrawer());
    document.getElementById("vl-drawer-backdrop")?.addEventListener("click", (e) => {
      if (e.target.id === "vl-drawer-backdrop") closeVoiceLibraryDrawer();
    });
    document.getElementById("vl-drawer-dock")?.addEventListener("click", () => {
      closeVoiceLibraryDrawer();
      showPanel("voice_library", "bottom");
    });

    if (ws.activeLayoutId === "default") applyProportionalSizes();
    renderWorkspaceSwitcher();
    setupSplitters();
    setupDockDropOverlay();
    setupHeaderMenus();
    setupResponsiveGuards();
    renderLayout();
  }

  function schedulePersist() {
    clearTimeout(ws._saveTimer);
    ws._saveTimer = setTimeout(async () => {
      try {
        await window.StudioApp.api("/api/workspace/state", {
          method: "PUT",
          body: {
            active_layout_id: ws.activeLayoutId,
            accent_color: ws.accentColor,
            ui_mode: ws.uiMode,
            current_layout: ws.layout,
          },
        });
      } catch (_) {}
    }, 350);
  }

  function removePanelFromAllLocations(panelId) {
    const L = ws.layout;
    Object.keys(L.docks).forEach((z) => {
      L.docks[z] = (L.docks[z] || []).filter((id) => id !== panelId);
      if (L.active_tabs[z] === panelId) {
        L.active_tabs[z] = L.docks[z][0] || "";
      }
    });
    if (L.floating && L.floating[panelId]) delete L.floating[panelId];
    L.hidden_panels = (L.hidden_panels || []).filter((id) => id !== panelId);
  }

  function movePanelToZone(panelId, targetZone, beforePanelId = null) {
    removePanelFromAllLocations(panelId);
    const L = ws.layout;
    if (targetZone === "float") {
      const rootRect = document.getElementById("dock-root").getBoundingClientRect();
      L.floating = L.floating || {};
      L.floating[panelId] = {
        x: Math.max(24, Math.round(rootRect.width * 0.22 + (Object.keys(L.floating).length * 24))),
        y: Math.max(24, Math.round(rootRect.height * 0.14 + (Object.keys(L.floating).length * 20))),
        w: Math.min(640, Math.round(rootRect.width * 0.48)),
        h: Math.min(460, Math.round(rootRect.height * 0.56)),
        collapsed: false,
      };
    } else {
      const list = L.docks[targetZone] || [];
      if (beforePanelId && list.includes(beforePanelId)) {
        list.splice(list.indexOf(beforePanelId), 0, panelId);
      } else {
        list.push(panelId);
      }
      L.docks[targetZone] = list;
      L.active_tabs[targetZone] = panelId;
      if (L.collapsed_docks) L.collapsed_docks[targetZone] = false;
    }
    if (ws.maximizedPanelId === panelId) ws.maximizedPanelId = null;
    schedulePersist();
    renderLayout();
  }

  function hidePanel(panelId) {
    removePanelFromAllLocations(panelId);
    ws.layout.hidden_panels = ws.layout.hidden_panels || [];
    if (!ws.layout.hidden_panels.includes(panelId)) ws.layout.hidden_panels.push(panelId);
    if (ws.maximizedPanelId === panelId) ws.maximizedPanelId = null;
    schedulePersist();
    renderLayout();
  }

  function showPanel(panelId, preferredZone = "bottom") {
    // If already visible somewhere, focus it!
    const L = ws.layout;
    for (const z of Object.keys(L.docks)) {
      if ((L.docks[z] || []).includes(panelId)) {
        L.active_tabs[z] = panelId;
        if (L.collapsed_docks) L.collapsed_docks[z] = false;
        schedulePersist();
        renderLayout();
        return;
      }
    }
    if (L.floating && L.floating[panelId]) {
      L.floating[panelId].collapsed = false;
      schedulePersist();
      renderLayout();
      return;
    }
    const zone = panelId === "video_preview" ? "center" : panelId === "project_browser" ? "left" : preferredZone;
    movePanelToZone(panelId, zone);
  }

  function toggleMaximize(panelId) {
    ws.maximizedPanelId = ws.maximizedPanelId === panelId ? null : panelId;
    renderLayout();
  }

  function switchLayoutPreset(layoutId) {
    const found = [...ws.presets, ...ws.customLayouts].find((x) => x.id === layoutId);
    if (!found) return;
    ws.activeLayoutId = found.id;
    ws.layout = JSON.parse(JSON.stringify(found));
    ws.maximizedPanelId = null;
    renderWorkspaceSwitcher();
    schedulePersist();
    renderLayout();
    window.StudioApp.toast(`Switched to "${found.name}"`, "ok");
  }

  function renderWorkspaceSwitcher() {
    const sel = document.getElementById("hdr-workspace-select");
    if (!sel) return;
    const esc = window.StudioApp.esc;
    sel.innerHTML = `
      <optgroup label="Predefined Workspaces">
        ${ws.presets.map((p) => `<option value="${esc(p.id)}" ${p.id === ws.activeLayoutId ? "selected" : ""}>${esc(p.name)}</option>`).join("")}
      </optgroup>
      ${
        ws.customLayouts.length
          ? `<optgroup label="My Custom Layouts">
              ${ws.customLayouts.map((c) => `<option value="${esc(c.id)}" ${c.id === ws.activeLayoutId ? "selected" : ""}>★ ${esc(c.name)}</option>`).join("")}
            </optgroup>`
          : ""
      }
    `;
    sel.onchange = (e) => switchLayoutPreset(e.target.value);
  }

  // ------------------------------------------------------------------------
  // Render All 5 Docks + Floating Windows + Maximized Overlay
  // ------------------------------------------------------------------------
  function renderLayout() {
    if (!ws.layout) return;
    const L = ws.layout;
    const esc = window.StudioApp.esc;

    // Preserve active video playback state across panel docking/tab switches
    let savedVideo = null;
    const prevVid = document.getElementById("studio-video");
    if (prevVid && prevVid.src) {
      savedVideo = {
        src: prevVid.src,
        time: prevVid.currentTime || 0,
        paused: prevVid.paused,
        volume: prevVid.volume,
        rate: prevVid.playbackRate,
      };
    }

    // Apply zone dimensions safely
    const leftEl = document.getElementById("dock-left");
    const rightEl = document.getElementById("dock-right");
    const topEl = document.getElementById("dock-top");
    const bottomEl = document.getElementById("dock-bottom");
    const centerEl = document.getElementById("dock-center");

    const sizes = L.sizes || { left_w: 252, right_w: 315, top_h: 210, bottom_h: 340 };
    const hasLeft = (L.docks.left || []).length > 0;
    const hasRight = (L.docks.right || []).length > 0;
    const hasTop = (L.docks.top || []).length > 0;
    const hasCenter = (L.docks.center || []).length > 0;
    const hasBottom = (L.docks.bottom || []).length > 0;

    if (leftEl) leftEl.style.width = `${Math.max(190, Math.min(480, sizes.left_w || 252))}px`;
    if (rightEl) rightEl.style.width = `${Math.max(220, Math.min(540, sizes.right_w || 315))}px`;
    if (topEl) {
      topEl.style.flex = !hasCenter && !hasBottom ? "1" : "0 0 auto";
      topEl.style.height = !hasCenter && !hasBottom ? "auto" : `${Math.max(120, Math.min(440, sizes.top_h || 210))}px`;
    }
    if (bottomEl) {
      bottomEl.style.flex = !hasCenter ? "1" : "0 0 auto";
      bottomEl.style.height = !hasCenter ? "auto" : `${Math.max(160, Math.min(560, sizes.bottom_h || 340))}px`;
    }

    // Toggle resizer visibility based on populated docks
    document.getElementById("resizer-left")?.classList.toggle("hidden", !hasLeft);
    document.getElementById("resizer-right")?.classList.toggle("hidden", !hasRight);
    document.getElementById("resizer-top")?.classList.toggle("hidden", !(hasTop && (hasCenter || hasBottom)));
    document.getElementById("resizer-bottom")?.classList.toggle("hidden", !(hasBottom && (hasCenter || hasTop)));

    ["left", "top", "center", "bottom", "right"].forEach((zone) => {
      const el = document.getElementById(`dock-${zone}`);
      if (!el) return;
      const list = L.docks[zone] || [];
      el.classList.toggle("empty", list.length === 0);
      if (list.length === 0) {
        el.innerHTML = "";
        return;
      }

      const isEasy = ws.uiMode === "easy";
      const easyHidden = new Set(["processing_monitor", "system_performance", "audio_editor"]);
      const visibleList = isEasy ? list.filter((pid) => !easyHidden.has(pid)) : list;
      el.classList.toggle("empty", visibleList.length === 0);
      if (visibleList.length === 0) {
        el.innerHTML = "";
        return;
      }

      const activeId = visibleList.includes(L.active_tabs[zone]) ? L.active_tabs[zone] : visibleList[0];
      L.active_tabs[zone] = activeId;
      const collapsed = Boolean(L.collapsed_docks?.[zone]);
      el.classList.toggle("dock-collapsed", collapsed && zone !== "center");

      el.innerHTML = `
        <div class="dock-header" data-hdr-zone="${zone}" data-hdr-panel="${esc(activeId)}" title="Drag tab to move panel · Double-click to maximize">
          <div class="dock-tabs">
            ${visibleList
              .map((pid) => {
                const m = getPanelMeta(pid);
                return `<button class="dock-tab ${pid === activeId ? "active" : ""}" draggable="${!isEasy}" data-tab-pid="${esc(pid)}" data-tab-zone="${zone}">
                  <span>${m.icon}</span><span>${esc(m.title)}</span>
                </button>`;
              })
              .join("")}
          </div>
          <div class="dock-controls">
            ${zone !== "center" ? `<button class="icon-btn" data-act="collapse" title="${collapsed ? "Expand Panel" : "Collapse Panel"}">${collapsed ? "＋" : "–"}</button>` : ""}
            <button class="icon-btn" data-act="max" title="Maximize / Restore Panel">□</button>
            <button class="icon-btn adv-only" data-act="float" title="Undock as Floating Window">❐</button>
            <button class="icon-btn adv-only" data-act="hide" title="Hide Panel">✕</button>
          </div>
        </div>
        <div class="dock-body ${activeId === "video_preview" ? "flush" : ""}" id="panel-slot-${esc(activeId)}"></div>
      `;

      // Tab clicks + Drag-and-drop reordering & re-docking
      el.querySelectorAll(".dock-tab").forEach((tab) => {
        const pid = tab.dataset.tabPid;
        tab.onclick = () => {
          L.active_tabs[zone] = pid;
          if (L.collapsed_docks) L.collapsed_docks[zone] = false;
          schedulePersist();
          renderLayout();
        };
        tab.ondblclick = (e) => { e.stopPropagation(); toggleMaximize(pid); };
        tab.ondragstart = (e) => {
          ws.draggingPanelId = pid;
          e.dataTransfer.setData("text/studio-panel", pid);
          e.dataTransfer.effectAllowed = "move";
          setTimeout(() => document.getElementById("dock-drop-overlay")?.classList.remove("hidden"), 20);
        };
        tab.ondragend = () => {
          ws.draggingPanelId = null;
          document.getElementById("dock-drop-overlay")?.classList.add("hidden");
        };
        tab.ondragover = (e) => {
          if (!ws.draggingPanelId || ws.draggingPanelId === pid) return;
          e.preventDefault();
          tab.classList.add("drag-over-tab");
        };
        tab.ondragleave = () => tab.classList.remove("drag-over-tab");
        tab.ondrop = (e) => {
          tab.classList.remove("drag-over-tab");
          const dragged = ws.draggingPanelId;
          if (dragged && dragged !== pid) {
            e.preventDefault();
            e.stopPropagation();
            movePanelToZone(dragged, zone, pid);
          }
        };
      });

      const hdr = el.querySelector(".dock-header");
      hdr.ondblclick = (e) => {
        if (!e.target.closest("button.icon-btn")) toggleMaximize(activeId);
      };
      el.querySelector("[data-act='collapse']")?.addEventListener("click", () => {
        L.collapsed_docks = L.collapsed_docks || {};
        L.collapsed_docks[zone] = !L.collapsed_docks[zone];
        schedulePersist();
        renderLayout();
      });
      el.querySelector("[data-act='max']")?.addEventListener("click", () => toggleMaximize(activeId));
      el.querySelector("[data-act='float']")?.addEventListener("click", () => movePanelToZone(activeId, "float"));
      el.querySelector("[data-act='hide']")?.addEventListener("click", () => hidePanel(activeId));

      // Render active panel content (unless maximized elsewhere)
      if (!collapsed && ws.maximizedPanelId !== activeId) {
        mountPanelContent(activeId, document.getElementById(`panel-slot-${activeId}`));
      }
    });

    // Render Floating Windows
    const flLayer = document.getElementById("floating-layer");
    if (flLayer) {
      flLayer.innerHTML = "";
      Object.entries(L.floating || {}).forEach(([pid, geom]) => {
        const m = getPanelMeta(pid);
        const win = document.createElement("div");
        win.className = `float-win ${geom.collapsed ? "minimized" : ""}`;
        win.style.left = `${geom.x}px`;
        win.style.top = `${geom.y}px`;
        win.style.width = `${geom.w}px`;
        win.style.height = `${geom.h}px`;
        win.style.zIndex = String(++ws.zCounter);

        win.innerHTML = `
          <div class="float-header" title="Drag to move · Double-click to maximize">
            <div class="toolbar-group"><strong>${m.icon} ${esc(m.title)}</strong></div>
            <div class="dock-controls">
              <button class="icon-btn" data-fa="min" title="Minimize / Expand">${geom.collapsed ? "＋" : "–"}</button>
              <button class="icon-btn" data-fa="dock" title="Re-Dock into Workspace">◧</button>
              <button class="icon-btn" data-fa="max" title="Maximize">□</button>
              <button class="icon-btn" data-fa="hide" title="Close / Hide">✕</button>
            </div>
          </div>
          <div class="dock-body ${pid === "video_preview" ? "flush" : ""}" id="float-slot-${esc(pid)}"></div>
          <div class="float-resize-handle" title="Drag to resize window"></div>
        `;

        win.onmousedown = () => { win.style.zIndex = String(++ws.zCounter); };

        // Draggable Floating Window with Snap-to-Edge!
        const fhdr = win.querySelector(".float-header");
        fhdr.ondblclick = (e) => { if (!e.target.closest("button")) toggleMaximize(pid); };
        fhdr.onmousedown = (e) => {
          if (e.target.closest("button")) return;
          e.preventDefault();
          const rootRect = document.getElementById("dock-root").getBoundingClientRect();
          const offX = e.clientX - geom.x;
          const offY = e.clientY - geom.y;
          const onMove = (mv) => {
            let nx = mv.clientX - offX;
            let ny = mv.clientY - offY;
            const maxX = Math.max(0, rootRect.width - geom.w);
            const maxY = Math.max(0, rootRect.height - 40);
            // Snap-to-edge within 14px
            if (nx < 14) nx = 6;
            if (Math.abs(nx - maxX) < 14) nx = maxX - 6;
            if (ny < 14) ny = 6;
            geom.x = Math.max(0, Math.min(maxX, Math.round(nx)));
            geom.y = Math.max(0, Math.min(maxY, Math.round(ny)));
            win.style.left = `${geom.x}px`;
            win.style.top = `${geom.y}px`;
          };
          const onUp = () => {
            document.removeEventListener("mousemove", onMove);
            document.removeEventListener("mouseup", onUp);
            schedulePersist();
          };
          document.addEventListener("mousemove", onMove);
          document.addEventListener("mouseup", onUp);
        };

        // 2D Resizable Floating Window handle
        const rh = win.querySelector(".float-resize-handle");
        rh.onmousedown = (e) => {
          e.preventDefault();
          e.stopPropagation();
          const sx = e.clientX;
          const sy = e.clientY;
          const sw = geom.w;
          const sh = geom.h;
          const onMove = (mv) => {
            geom.w = Math.max(280, Math.min(window.innerWidth - 40, Math.round(sw + (mv.clientX - sx))));
            geom.h = Math.max(180, Math.min(window.innerHeight - 90, Math.round(sh + (mv.clientY - sy))));
            win.style.width = `${geom.w}px`;
            win.style.height = `${geom.h}px`;
          };
          const onUp = () => {
            document.removeEventListener("mousemove", onMove);
            document.removeEventListener("mouseup", onUp);
            schedulePersist();
            window.StudioApp.drawStudioWaveform();
          };
          document.addEventListener("mousemove", onMove);
          document.addEventListener("mouseup", onUp);
        };

        win.querySelector("[data-fa='min']").onclick = () => { geom.collapsed = !geom.collapsed; schedulePersist(); renderLayout(); };
        win.querySelector("[data-fa='dock']").onclick = () => movePanelToZone(pid, pid === "video_preview" ? "center" : "bottom");
        win.querySelector("[data-fa='max']").onclick = () => toggleMaximize(pid);
        win.querySelector("[data-fa='hide']").onclick = () => hidePanel(pid);

        flLayer.appendChild(win);
        if (!geom.collapsed && ws.maximizedPanelId !== pid) {
          mountPanelContent(pid, win.querySelector(`#float-slot-${pid}`));
        }
      });
    }

    // Maximized Panel Overlay
    const maxLayer = document.getElementById("maximized-layer");
    if (maxLayer) {
      if (ws.maximizedPanelId) {
        const pid = ws.maximizedPanelId;
        const m = getPanelMeta(pid);
        maxLayer.classList.remove("hidden");
        maxLayer.innerHTML = `
          <div class="dock-header" title="Double-click to restore">
            <div class="toolbar-group"><strong>${m.icon} ${esc(m.title)} (Maximized)</strong></div>
            <div class="dock-controls">
              <button class="btn btn-xs" id="btn-restore-max">❐ Restore</button>
            </div>
          </div>
          <div class="dock-body ${pid === "video_preview" ? "flush" : ""}" id="max-slot-${esc(pid)}"></div>
        `;
        maxLayer.querySelector(".dock-header").ondblclick = () => toggleMaximize(pid);
        document.getElementById("btn-restore-max").onclick = () => toggleMaximize(pid);
        mountPanelContent(pid, document.getElementById(`max-slot-${pid}`));
      } else {
        maxLayer.classList.add("hidden");
        maxLayer.innerHTML = "";
      }
    }

    // Restore preserved video playback state if video panel was re-mounted
    if (savedVideo) {
      const nextVid = document.getElementById("studio-video");
      if (nextVid) {
        nextVid.volume = savedVideo.volume;
        nextVid.playbackRate = savedVideo.rate;
        const restorePos = () => {
          try {
            if (savedVideo.time > 0) nextVid.currentTime = savedVideo.time;
            if (!savedVideo.paused) nextVid.play().catch(() => {});
          } catch (_) {}
        };
        if (nextVid.readyState >= 1) restorePos();
        else nextVid.addEventListener("loadedmetadata", restorePos, { once: true });
      }
    }
  }

  function mountPanelContent(panelId, container) {
    if (!container) return;
    const fn = ws.panelRenderers[panelId];
    if (fn) fn(container, window.StudioApp.state);
    else container.innerHTML = `<div class="small muted">Panel '${panelId}' loading...</div>`;
  }

  function refreshVisiblePanels(onlyIds = null) {
    if (!ws.layout) return;
    const targets = onlyIds ? new Set(onlyIds) : null;
    const tryMount = (pid, slot) => {
      if (!slot) return;
      if (targets && !targets.has(pid)) return;
      mountPanelContent(pid, slot);
    };
    if (ws.maximizedPanelId) {
      tryMount(ws.maximizedPanelId, document.getElementById(`max-slot-${ws.maximizedPanelId}`));
    }
    ["left", "top", "center", "bottom", "right"].forEach((z) => {
      const pid = ws.layout.active_tabs?.[z];
      if (pid && !ws.layout.collapsed_docks?.[z] && ws.maximizedPanelId !== pid) {
        tryMount(pid, document.getElementById(`panel-slot-${pid}`));
      }
    });
    Object.entries(ws.layout.floating || {}).forEach(([pid, g]) => {
      if (!g.collapsed && ws.maximizedPanelId !== pid) {
        tryMount(pid, document.getElementById(`float-slot-${pid}`));
      }
    });
    if (ws.vlDrawerOpen && (!targets || targets.has("voice_library"))) {
      const body = document.getElementById("vl-drawer-body");
      if (body) window.StudioVoiceLibrary.renderPanel(body, window.StudioApp.state);
    }
  }

  // ------------------------------------------------------------------------
  // Splitters, Drop Zones, Layout Menu & Panels Menu
  // ------------------------------------------------------------------------
  function setupSplitters() {
    function bind(resizerId, axis, sizeKey, invert = false) {
      const r = document.getElementById(resizerId);
      if (!r) return;
      r.onmousedown = (e) => {
        e.preventDefault();
        r.classList.add("dragging");
        const startPos = axis === "x" ? e.clientX : e.clientY;
        const startVal = ws.layout.sizes[sizeKey] || 280;
        const onMove = (mv) => {
          const cur = axis === "x" ? mv.clientX : mv.clientY;
          const delta = invert ? startPos - cur : cur - startPos;
          const minV = axis === "x" ? 190 : 120;
          const maxV = axis === "x" ? 560 : 580;
          ws.layout.sizes[sizeKey] = Math.max(minV, Math.min(maxV, Math.round(startVal + delta)));
          const dockId = sizeKey.startsWith("left") ? "dock-left" : sizeKey.startsWith("right") ? "dock-right" : sizeKey.startsWith("top") ? "dock-top" : "dock-bottom";
          const el = document.getElementById(dockId);
          if (el) el.style[axis === "x" ? "width" : "height"] = `${ws.layout.sizes[sizeKey]}px`;
        };
        const onUp = () => {
          r.classList.remove("dragging");
          document.removeEventListener("mousemove", onMove);
          document.removeEventListener("mouseup", onUp);
          schedulePersist();
          window.StudioApp.drawStudioWaveform();
        };
        document.addEventListener("mousemove", onMove);
        document.addEventListener("mouseup", onUp);
      };
    }
    bind("resizer-left", "x", "left_w", false);
    bind("resizer-right", "x", "right_w", true);
    bind("resizer-top", "y", "top_h", false);
    bind("resizer-bottom", "y", "bottom_h", true);
  }

  function setupDockDropOverlay() {
    const ov = document.getElementById("dock-drop-overlay");
    if (!ov) return;
    ov.querySelectorAll(".drop-target").forEach((dt) => {
      dt.ondragover = (e) => {
        if (!ws.draggingPanelId) return;
        e.preventDefault();
        dt.classList.add("over");
      };
      dt.ondragleave = () => dt.classList.remove("over");
      dt.ondrop = (e) => {
        e.preventDefault();
        dt.classList.remove("over");
        ov.classList.add("hidden");
        const pid = ws.draggingPanelId;
        ws.draggingPanelId = null;
        if (pid) movePanelToZone(pid, dt.dataset.dropZone);
      };
    });
  }

  function setupHeaderMenus() {
    const wsPop = document.getElementById("ws-popover");
    const panPop = document.getElementById("panels-popover");

    document.getElementById("hdr-ws-menu").onclick = (e) => {
      e.stopPropagation();
      panPop.classList.add("hidden");
      const open = wsPop.classList.toggle("hidden");
      if (!open) renderWsPopover(wsPop, e.target.getBoundingClientRect());
    };

    document.getElementById("hdr-panels-menu").onclick = (e) => {
      e.stopPropagation();
      wsPop.classList.add("hidden");
      const open = panPop.classList.toggle("hidden");
      if (!open) renderPanelsPopover(panPop, e.target.getBoundingClientRect());
    };

    document.addEventListener("click", (e) => {
      if (!e.target.closest("#ws-popover") && !e.target.closest("#hdr-ws-menu")) wsPop.classList.add("hidden");
      if (!e.target.closest("#panels-popover") && !e.target.closest("#hdr-panels-menu")) panPop.classList.add("hidden");
    });
  }

  function renderWsPopover(pop, rect) {
    pop.style.left = `${Math.min(rect.left, window.innerWidth - 280)}px`;
    pop.innerHTML = `
      <div class="insp-title"><span>Workspace Layout</span></div>
      <div class="toolbar-group" style="flex-direction:column; align-items:stretch;">
        <button class="btn btn-sm btn-primary" id="wsp-save">💾 Save Current Layout</button>
        <button class="btn btn-sm" id="wsp-save-as">★ Save Layout As...</button>
        <button class="btn btn-sm" id="wsp-reset">↺ Reset to Default Workspace</button>
        <button class="btn btn-sm btn-warn" id="wsp-clear-ws" title="Clear active editing session without deleting saved projects or voices">🧹 Clear Workspace</button>
        <div class="grid-2" style="gap:5px;">
          <button class="btn btn-xs" id="wsp-export">⬇ Export JSON</button>
          <label class="btn btn-xs" style="cursor:pointer;">⬆ Import JSON<input type="file" id="wsp-import" accept=".json" style="display:none;" /></label>
        </div>
      </div>
      <div style="margin-top:10px; border-top:1px solid var(--border); padding-top:8px;">
        <div class="small muted" style="font-weight:700;">Accent Color</div>
        <div class="accent-swatches">
          ${ACCENTS.map((a) => `<span class="swatch ${a.hex === ws.accentColor ? "active" : ""}" data-acc="${a.hex}" title="${a.name}" style="background:${a.hex};"></span>`).join("")}
        </div>
      </div>
      ${
        ws.customLayouts.length
          ? `<div style="margin-top:10px; border-top:1px solid var(--border); padding-top:8px;">
               <div class="small muted" style="font-weight:700; margin-bottom:4px;">Delete Custom Layout</div>
               ${ws.customLayouts.map((c) => `<div class="meta-kv"><span>${window.StudioApp.esc(c.name)}</span><button class="btn btn-xs btn-danger" data-del-lay="${window.StudioApp.esc(c.id)}">✕</button></div>`).join("")}
             </div>`
          : ""
      }
    `;

    document.getElementById("wsp-save").onclick = async () => {
      await window.StudioApp.api("/api/workspace/state", {
        method: "PUT",
        body: { active_layout_id: ws.activeLayoutId, accent_color: ws.accentColor, current_layout: ws.layout },
      });
      window.StudioApp.toast("Workspace layout saved!", "ok");
      pop.classList.add("hidden");
    };
    document.getElementById("wsp-save-as").onclick = async () => {
      const name = prompt("Custom Workspace Name:", "My Custom Workspace");
      if (!name || !name.trim()) return;
      const res = await window.StudioApp.api("/api/workspace/layouts", {
        method: "POST",
        body: { name: name.trim(), layout: ws.layout },
      });
      ws.customLayouts = res.workspace.custom_layouts || [];
      ws.activeLayoutId = res.saved.id;
      renderWorkspaceSwitcher();
      window.StudioApp.toast(`Saved layout "${name.trim()}"!`, "ok");
      pop.classList.add("hidden");
    };
    document.getElementById("wsp-reset").onclick = async () => {
      const res = await window.StudioApp.api("/api/workspace/reset?preset_id=default", { method: "POST" });
      ws.activeLayoutId = res.active_layout_id;
      ws.layout = res.current_layout;
      ws.maximizedPanelId = null;
      renderWorkspaceSwitcher();
      renderLayout();
      window.StudioApp.toast("Restored Default Workspace!", "ok");
      pop.classList.add("hidden");
    };
    document.getElementById("wsp-clear-ws").onclick = () => {
      pop.classList.add("hidden");
      window.StudioViews?.openClearWorkspaceDialog();
    };
    document.getElementById("wsp-export").onclick = () => {
      const blob = new Blob([JSON.stringify({ accent_color: ws.accentColor, layout: ws.layout }, null, 2)], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `zack_studio_layout_${ws.activeLayoutId}.json`;
      a.click();
    };
    document.getElementById("wsp-import").onchange = async (e) => {
      const f = e.target.files?.[0];
      if (!f) return;
      try {
        const parsed = JSON.parse(await f.text());
        ws.layout = parsed.layout || parsed;
        if (parsed.accent_color) applyAccentColor(parsed.accent_color);
        schedulePersist();
        renderLayout();
        window.StudioApp.toast("Imported workspace layout!", "ok");
        pop.classList.add("hidden");
      } catch (err) { window.StudioApp.toast(`Invalid layout JSON: ${err.message}`, "err"); }
    };
    pop.querySelectorAll("[data-acc]").forEach((sw) => {
      sw.onclick = () => {
        applyAccentColor(sw.dataset.acc);
        schedulePersist();
        renderWsPopover(pop, rect);
      };
    });
    pop.querySelectorAll("[data-del-lay]").forEach((b) => {
      b.onclick = async () => {
        const res = await window.StudioApp.api(`/api/workspace/layouts/${b.dataset.delLay}`, { method: "DELETE" });
        ws.customLayouts = res.workspace.custom_layouts || [];
        ws.activeLayoutId = res.workspace.active_layout_id;
        ws.layout = res.workspace.current_layout;
        renderWorkspaceSwitcher();
        renderLayout();
        pop.classList.add("hidden");
      };
    });
  }

  function renderPanelsPopover(pop, rect) {
    pop.style.left = `${Math.min(rect.left, window.innerWidth - 260)}px`;
    const hidden = new Set(ws.layout?.hidden_panels || []);
    const esc = window.StudioApp.esc;
    pop.innerHTML = `
      <div class="insp-title"><span>Show / Hide Panels</span></div>
      ${ws.panelsMeta
        .map((m) => {
          const isHidden = hidden.has(m.id);
          return `<label class="toggle-line" style="cursor:pointer;">
            <span>${m.icon} ${esc(m.title)}</span>
            <input type="checkbox" data-pan-vis="${esc(m.id)}" ${!isHidden ? "checked" : ""} />
          </label>`;
        })
        .join("")}
      <div class="small muted" style="margin-top:6px;">Tip: Drag any panel tab header to dock Left, Right, Top, Bottom, Center, or Float.</div>
    `;
    pop.querySelectorAll("[data-pan-vis]").forEach((chk) => {
      chk.onchange = () => {
        if (chk.checked) showPanel(chk.dataset.panVis);
        else hidePanel(chk.dataset.panVis);
      };
    });
  }

  function setupResponsiveGuards() {
    window.addEventListener("resize", () => {
      if (!ws.layout) return;
      // Keep floating windows inside viewport bounds cleanly
      Object.values(ws.layout.floating || {}).forEach((g) => {
        g.x = Math.max(4, Math.min(window.innerWidth - 160, g.x));
        g.y = Math.max(4, Math.min(window.innerHeight - 120, g.y));
      });
      window.StudioApp.drawStudioWaveform();
    });
  }

  return {
    ws,
    init,
    registerPanelRenderer,
    renderLayout,
    refreshVisiblePanels,
    showPanel,
    hidePanel,
    movePanelToZone,
    toggleMaximize,
    switchLayoutPreset,
    applyAccentColor,
    setUiMode,
    openVoiceLibraryDrawer,
    closeVoiceLibraryDrawer,
  };
})();
