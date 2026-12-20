/* ==========================================================================
   Zack AI Video Translator Studio — Advanced AI Voice Character Library UI
   Features:
     - Collections sidebar (Female, Male, Khmer, English, Chinese, Favorites, Custom)
     - Grid / List / Compact views + Search, Language/Gender/Tag filters, Sort
     - Create / Edit Character Wizard: Upload audio, Record Mic (MediaRecorder),
       Import JSON profile, or VoxCPM2 Voice Design / Neural
     - Live Reference Audio Quality Validator (duration, SR, SNR, noise, voice, VoxCPM2)
     - Voice Preview with custom text, regenerate, volume & download WAV
     - A/B Voice Comparison mode
     - Drag-and-drop characters directly onto Speaker cards!
   ========================================================================== */

window.StudioVoiceLibrary = (function () {
  const A = () => window.StudioApp;
  const esc = (v) => A().esc(v);

  const vl = {
    characters: [],
    collections: [],
    styles: ["Natural", "Friendly", "Professional", "Emotional", "Excited", "Calm", "Serious", "Storytelling", "Documentary", "Cinematic"],
    viewMode: "grid", // grid | list | compact
    activeCollection: "all",
    search: "",
    filterLang: "all",
    filterGender: "all",
    filterTag: "",
    sortBy: "recent",
    previewEngine: "edge_tts",
    selectedCharId: null,
  };

  async function refresh() {
    const qs = new URLSearchParams({
      search: vl.search,
      language: vl.filterLang,
      gender: vl.filterGender,
      collection: vl.activeCollection,
      tag: vl.filterTag,
      sort_by: vl.sortBy,
    });
    const res = await A().api(`/api/voice-library?${qs.toString()}`);
    vl.characters = res.characters || [];
    vl.collections = res.collections || [];
    if (res.styles?.length) vl.styles = res.styles;
    // Keep global meta list synchronized
    if (A().state.meta && vl.activeCollection === "all" && !vl.search && vl.filterLang === "all" && vl.filterGender === "all") {
      A().state.meta.voice_characters = vl.characters;
    }
    return vl.characters;
  }

  function langOptions(selected) {
    const langs = A().state.meta?.languages || {};
    return Object.entries(langs)
      .filter(([code]) => code !== "auto")
      .map(([code, info]) => `<option value="${esc(code)}" ${code === selected ? "selected" : ""}>${esc(info.label)}</option>`)
      .join("");
  }

  function renderPanel(container, state) {
    if (!container) return;
    const p = state.project;
    const spks = p?.speakers || [];
    const isSingle = p?.voice_mode === "single";

    container.innerHTML = `
      <div class="vl-shell">
        <!-- Virtual Collections Sidebar (Zero file duplication) -->
        <aside class="vl-collections">
          <div class="small muted" style="font-weight:700; padding:2px 4px 6px;">COLLECTIONS</div>
          ${vl.collections
            .map(
              (col) => `
            <button class="vl-coll-item ${vl.activeCollection === col.name ? "active" : ""}" data-vl-coll="${esc(col.name)}">
              <span>${col.icon} ${esc(col.label)}</span>
              <span class="tag">${col.count}</span>
            </button>`
            )
            .join("")}
        </aside>

        <!-- Library Main Area -->
        <div class="vl-main">
          <div class="toolbar" style="margin-bottom:6px;">
            <div class="toolbar-group">
              <button class="btn btn-xs btn-primary" id="vl-btn-create">＋ Create Character</button>
              <button class="btn btn-xs" id="vl-btn-compare">⚖ Compare Voices</button>
              <label class="btn btn-xs" style="cursor:pointer;">
                ⬆ Import Profile
                <input type="file" id="vl-import-file" accept=".json" style="display:none;" />
              </label>
            </div>
            <div class="toolbar-group">
              <button class="btn btn-xs ${vl.viewMode === "grid" ? "btn-primary" : ""}" data-vl-view="grid" title="Grid View">⊞</button>
              <button class="btn btn-xs ${vl.viewMode === "list" ? "btn-primary" : ""}" data-vl-view="list" title="List View">☰</button>
              <button class="btn btn-xs ${vl.viewMode === "compact" ? "btn-primary" : ""}" data-vl-view="compact" title="Compact View">☷</button>
            </div>
          </div>

          <div class="toolbar" style="margin-bottom:8px;">
            <div class="toolbar-group">
              <input type="text" id="vl-search" placeholder="Search name, style, tag..." value="${esc(vl.search)}" style="width:165px;" />
              <select id="vl-lang" style="width:auto;">
                <option value="all">All Languages</option>
                ${langOptions(vl.filterLang)}
              </select>
              <select id="vl-gender" style="width:auto;">
                <option value="all" ${vl.filterGender === "all" ? "selected" : ""}>All Genders</option>
                <option value="female" ${vl.filterGender === "female" ? "selected" : ""}>♀ Female</option>
                <option value="male" ${vl.filterGender === "male" ? "selected" : ""}>♂ Male</option>
              </select>
              <select id="vl-sort" style="width:auto;">
                <option value="recent" ${vl.sortBy === "recent" ? "selected" : ""}>Sort: Recently Used</option>
                <option value="alpha" ${vl.sortBy === "alpha" ? "selected" : ""}>Sort: A → Z</option>
                <option value="newest" ${vl.sortBy === "newest" ? "selected" : ""}>Sort: Newly Created</option>
              </select>
            </div>
            <div class="toolbar-group">
              <select id="vl-prev-eng" style="width:auto;" title="Engine used for quick preview">
                <option value="edge_tts" ${vl.previewEngine === "edge_tts" ? "selected" : ""}>⚡ Fast Preview</option>
                <option value="voxcpm2" ${vl.previewEngine === "voxcpm2" ? "selected" : ""}>🧬 VoxCPM2 Preview</option>
              </select>
            </div>
          </div>

          <div class="vl-scroll">
            ${
              vl.characters.length === 0
                ? `<div class="muted" style="text-align:center; padding:26px;">No voice characters match this filter. Click <strong>＋ Create Character</strong> to add one.</div>`
                : vl.viewMode === "list"
                ? `<div class="vl-list">${vl.characters.map((c) => renderListItem(c, p, spks, isSingle)).join("")}</div>`
                : vl.viewMode === "compact"
                ? `<div class="vl-compact">${vl.characters.map((c) => renderCompactItem(c, p, isSingle)).join("")}</div>`
                : `<div class="vl-grid">${vl.characters.map((c) => renderGridCard(c, p, spks, isSingle)).join("")}</div>`
            }
          </div>
        </div>
      </div>
    `;

    // Wire sidebar collections & filters
    container.querySelectorAll("[data-vl-coll]").forEach((b) => {
      b.onclick = async () => {
        vl.activeCollection = b.dataset.vlColl;
        await refresh();
        renderPanel(container, state);
      };
    });
    container.querySelectorAll("[data-vl-view]").forEach((b) => {
      b.onclick = () => { vl.viewMode = b.dataset.vlView; renderPanel(container, state); };
    });

    let searchT = null;
    document.getElementById("vl-search").oninput = (e) => {
      vl.search = e.target.value;
      clearTimeout(searchT);
      searchT = setTimeout(async () => { await refresh(); renderPanel(container, state); }, 200);
    };
    document.getElementById("vl-lang").onchange = async (e) => { vl.filterLang = e.target.value; await refresh(); renderPanel(container, state); };
    document.getElementById("vl-gender").onchange = async (e) => { vl.filterGender = e.target.value; await refresh(); renderPanel(container, state); };
    document.getElementById("vl-sort").onchange = async (e) => { vl.sortBy = e.target.value; await refresh(); renderPanel(container, state); };
    document.getElementById("vl-prev-eng").onchange = (e) => { vl.previewEngine = e.target.value; };

    document.getElementById("vl-btn-create").onclick = () => openCharacterWizard(null, container);
    document.getElementById("vl-btn-compare").onclick = () => openCompareModal();
    document.getElementById("vl-import-file").onchange = async (e) => {
      const f = e.target.files?.[0];
      if (!f) return;
      try {
        const bundle = JSON.parse(await f.text());
        const imp = await A().api("/api/voice-library/import", { method: "POST", body: bundle });
        A().toast(`Imported voice character "${imp.name}"!`, "ok");
        await refresh();
        renderPanel(container, state);
      } catch (err) { A().toast(`Import failed: ${err.message}`, "err"); }
    };

    // Wire card actions + Drag-and-Drop onto Speaker cards!
    container.querySelectorAll("[data-vc-id]").forEach((card) => {
      const cid = card.dataset.vcId;
      card.ondragstart = (e) => {
        card.classList.add("dragging");
        e.dataTransfer.setData("text/voice-character-id", cid);
        e.dataTransfer.effectAllowed = "copy";
      };
      card.ondragend = () => card.classList.remove("dragging");
    });

    container.querySelectorAll("[data-vc-fav]").forEach((b) => {
      b.onclick = async (e) => {
        e.stopPropagation();
        const cid = b.dataset.vcFav;
        const c = vl.characters.find((x) => x.id === cid);
        if (!c) return;
        await A().api(`/api/voice-library/${cid}`, { method: "PUT", body: { favorite: !c.favorite } });
        await refresh();
        renderPanel(container, state);
      };
    });

    container.querySelectorAll("[data-vc-prev]").forEach((b) => {
      b.onclick = async (e) => {
        e.stopPropagation();
        const cid = b.dataset.vcPrev;
        const c = vl.characters.find((x) => x.id === cid);
        const origTxt = b.textContent;
        b.disabled = true;
        b.textContent = "⏳...";
        try {
          const eng = c?.has_reference_audio ? "voxcpm2" : vl.previewEngine;
          const res = await A().api(`/api/voice-characters/${cid}/preview`, {
            method: "POST",
            body: { engine: eng, sample_text: "" },
          });
          const slot = container.querySelector(`[data-vc-slot="${cid}"]`);
          if (slot) {
            slot.innerHTML = `<div class="inline-player-wrap"><audio controls autoplay src="${res.audio_url}&_t=${Date.now()}"></audio><a class="btn btn-xs" href="${res.download_url}" download title="Save Preview WAV">⬇</a></div>`;
          }
          A().playAudioUrl(res.audio_url, `${c?.name || cid} (${res.engine_used})`);
        } catch (err) { A().toast(`Preview failed: ${err.message}`, "err"); }
        finally { b.disabled = false; b.textContent = origTxt; }
      };
    });

    container.querySelectorAll("[data-vc-menu]").forEach((b) => {
      b.onclick = (e) => {
        e.stopPropagation();
        const cid = b.dataset.vcMenu;
        const c = vl.characters.find((x) => x.id === cid);
        if (!c) return;
        showCharContextMenu(e.clientX, e.clientY, c, container);
      };
    });

    container.querySelectorAll("[data-vc-use-single]").forEach((b) => {
      b.onclick = async () => {
        const cid = b.dataset.vcUseSingle;
        const c = vl.characters.find((x) => x.id === cid);
        await A().saveProjectConfig({
          voice_mode: "single",
          single_voice_character_id: cid,
          single_voice_engine: c?.has_reference_audio ? "voxcpm2" : vl.previewEngine,
        });
        A().toast(`Single Voice set to "${c?.name || cid}"!`, "ok");
        window.StudioWorkspace.refreshVisiblePanels(["speaker_manager", "voice_library", "export_settings"]);
      };
    });

    container.querySelectorAll("[data-vc-assign]").forEach((b) => {
      b.onclick = async () => {
        const cid = b.dataset.vcAssign;
        const spkSel = container.querySelector(`.vc-spk-sel[data-c="${cid}"]`);
        const spkId = spkSel?.value || A().state.selectedSpeakerId || spks[0]?.speaker_id;
        if (!p || !spkId) return;
        const c = vl.characters.find((x) => x.id === cid);
        const targetSpk = spks.find((s) => s.speaker_id === spkId);
        if (targetSpk && c && targetSpk.gender && c.gender && targetSpk.gender !== c.gender) {
          const ok = confirm(
            `Voice presentation mismatch:\n${targetSpk.display_name} was detected as ${targetSpk.gender.toUpperCase()}, while "${c.name}" is ${c.gender.toUpperCase()}.\n\nAssign anyway as a manual override?`
          );
          if (!ok) return;
          A().state.overriddenCompatSpeakers?.add(spkId);
        }
        A().state.project = await A().api(`/api/projects/${p.id}/speakers/${spkId}/apply-character`, {
          method: "POST",
          body: { character_id: cid, voice_engine: c?.has_reference_audio ? "voxcpm2" : vl.previewEngine },
        });
        A().toast(`Assigned "${c?.name || cid}" to ${targetSpk?.display_name || spkId}!`, "ok");
        window.StudioWorkspace.refreshVisiblePanels(["speaker_manager", "smart_inspector"]);
      };
    });
  }

  function _modelLabel(c) {
    if (c.has_reference_audio || c.engine === "voxcpm2") return "VoxCPM2";
    return "Neural TTS";
  }

  function renderGridCard(c, p, spks, isSingle) {
    const isSel = isSingle && p?.single_voice_character_id === c.id;
    const defaultSpk = A().state.selectedSpeakerId || spks[0]?.speaker_id || "";
    return `
      <div class="vc-card ${isSel ? "selected" : ""}" draggable="true" data-vc-id="${esc(c.id)}" title="Drag onto any Speaker card or click Assign">
        <div class="vc-top">
          <span class="vc-avatar" style="background:${esc(c.avatar_color || "#6366f1")}">${esc(c.avatar_emoji || "🎙")}</span>
          <div class="vc-title-col">
            <div class="vc-name">${esc(c.name)}</div>
            <div class="vc-sub">${esc(c.speaking_style)} · ${esc((c.language || "").toUpperCase())}</div>
          </div>
          <div class="toolbar-group" style="gap:2px;">
            <button class="vc-fav-btn ${c.favorite ? "active" : ""}" data-vc-fav="${esc(c.id)}" title="Favorite">★</button>
            <button class="icon-btn" data-vc-menu="${esc(c.id)}" title="More options">⋯</button>
          </div>
        </div>
        <div class="toolbar-group" style="gap:5px;">
          <span class="tag tag-${c.gender}">${c.gender === "female" ? "♀ Female" : "♂ Male"}</span>
          <span class="tag tag-accent">${c.has_reference_audio ? "🧬 Cloned" : esc(c.voice_type)}</span>
          <span class="tag">${_modelLabel(c)}</span>
        </div>
        <div class="small muted" style="display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;">${esc(c.description || "AI studio voice character")}</div>
        <div class="toolbar" style="margin:4px 0 0;">
          <button class="btn btn-sm btn-primary" data-vc-prev="${esc(c.id)}">▶ Preview</button>
          ${
            p && isSingle
              ? `<button class="btn btn-sm ${isSel ? "btn-primary" : ""}" data-vc-use-single="${esc(c.id)}">${isSel ? "✓ Active" : "Assign"}</button>`
              : p && spks.length
              ? `<div class="toolbar-group" style="gap:4px;">
                   <select class="vc-spk-sel compact-select" data-c="${esc(c.id)}" style="height:30px;padding:2px 6px;font-size:12px;">
                     ${spks.map((s) => `<option value="${esc(s.speaker_id)}" ${s.speaker_id === defaultSpk ? "selected" : ""}>${esc(s.display_name)}</option>`).join("")}
                   </select>
                   <button class="btn btn-sm" data-vc-assign="${esc(c.id)}">Assign</button>
                 </div>`
              : p
              ? `<button class="btn btn-sm" data-vc-use-single="${esc(c.id)}">Assign</button>`
              : ""
          }
        </div>
        <div data-vc-slot="${esc(c.id)}"></div>
      </div>`;
  }

  function renderListItem(c, p, spks, isSingle) {
    return `
      <div class="vc-list-row" draggable="true" data-vc-id="${esc(c.id)}">
        <span class="vc-avatar" style="width:36px;height:36px;font-size:16px;background:${esc(c.avatar_color)}">${esc(c.avatar_emoji)}</span>
        <div style="flex:1;min-width:0;">
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
            <strong style="font-size:14px;">${esc(c.name)}</strong>
            <span class="tag tag-${c.gender}">${c.gender === "female" ? "♀ Female" : "♂ Male"}</span>
            <span class="tag">${esc((c.language || "").toUpperCase())}</span>
            <span class="tag tag-accent">${c.has_reference_audio ? "🧬 Cloned" : esc(c.voice_type)}</span>
            <span class="tag">${_modelLabel(c)}</span>
          </div>
          <div class="small muted">${esc(c.speaking_style)} — ${esc(c.description)}</div>
        </div>
        <div class="toolbar-group">
          <button class="vc-fav-btn ${c.favorite ? "active" : ""}" data-vc-fav="${esc(c.id)}">★</button>
          <button class="btn btn-sm btn-primary" data-vc-prev="${esc(c.id)}">▶ Preview</button>
          ${
            p && isSingle
              ? `<button class="btn btn-sm" data-vc-use-single="${esc(c.id)}">Assign</button>`
              : p && spks.length
              ? `<button class="btn btn-sm" data-vc-assign="${esc(c.id)}">Assign</button>`
              : ""
          }
          <button class="icon-btn" data-vc-menu="${esc(c.id)}">⋯</button>
        </div>
      </div>
      <div data-vc-slot="${esc(c.id)}"></div>`;
  }

  function renderCompactItem(c, p, isSingle) {
    return `
      <div class="vc-compact-card" draggable="true" data-vc-id="${esc(c.id)}">
        <span style="font-size:16px;">${esc(c.avatar_emoji)}</span>
        <div style="flex:1;min-width:0;">
          <div class="vc-name" style="font-size:13px;">${esc(c.name)}</div>
          <div class="small muted">${esc((c.language || "").toUpperCase())} · ${_modelLabel(c)}</div>
        </div>
        <button class="vc-fav-btn ${c.favorite ? "active" : ""}" data-vc-fav="${esc(c.id)}">★</button>
        <button class="btn btn-xs btn-primary" data-vc-prev="${esc(c.id)}">▶</button>
        <button class="icon-btn" data-vc-menu="${esc(c.id)}">⋯</button>
      </div>
      <div data-vc-slot="${esc(c.id)}"></div>`;
  }

  function showCharContextMenu(x, y, c, panelContainer) {
    const menu = document.getElementById("context-menu");
    if (!menu) return;
    menu.innerHTML = `
      <button class="context-item" data-ca="edit">✏ Edit Character</button>
      <button class="context-item" data-ca="rename">🏷 Rename</button>
      <button class="context-item" data-ca="dup">📋 Duplicate Profile</button>
      <button class="context-item" data-ca="export">⬇ Export Profile (.json)</button>
      <div style="height:1px;background:var(--border);margin:4px 0;"></div>
      <button class="context-item danger" data-ca="del">🗑 Delete Character</button>
    `;
    menu.style.left = `${Math.min(x, window.innerWidth - 205)}px`;
    menu.style.top = `${Math.min(y, window.innerHeight - 210)}px`;
    menu.classList.remove("hidden");

    menu.querySelectorAll(".context-item").forEach((b) => {
      b.onclick = async () => {
        menu.classList.add("hidden");
        const act = b.dataset.ca;
        if (act === "edit") openCharacterWizard(c, panelContainer);
        else if (act === "rename") {
          const nn = prompt("New Character Name:", c.name);
          if (nn && nn.trim()) {
            await A().api(`/api/voice-library/${c.id}`, { method: "PUT", body: { name: nn.trim() } });
            await refresh();
            renderPanel(panelContainer, A().state);
          }
        } else if (act === "dup") {
          await A().api(`/api/voice-library/${c.id}/duplicate`, { method: "POST" });
          A().toast(`Duplicated "${c.name}"!`, "ok");
          await refresh();
          renderPanel(panelContainer, A().state);
        } else if (act === "export") {
          window.open(`/api/voice-library/${c.id}/export`, "_blank");
        } else if (act === "del") {
          if (!confirm(`Permanently delete voice character "${c.name}"?`)) return;
          await A().api(`/api/voice-library/${c.id}`, { method: "DELETE" });
          A().toast(`Deleted "${c.name}".`, "info");
          await refresh();
          renderPanel(panelContainer, A().state);
        }
      };
    });
  }

  // ========================================================================
  // CREATE / EDIT VOICE CHARACTER WIZARD (Upload + Mic Record + Validation + Preview)
  // ========================================================================
  function openCharacterWizard(existingChar = null, panelContainer = null) {
    const isEdit = Boolean(existingChar);
    let uploadedRefPath = existingChar?.reference_audio_path || "";
    let mediaRecorder = null;
    let recChunks = [];
    let recInterval = null;
    let recSeconds = 0;

    A().openModal(isEdit ? `Edit Voice Character — ${existingChar.name}` : "Create New AI Voice Character", (body) => {
      const c = existingChar || {
        name: "",
        avatar_emoji: "🎙",
        avatar_color: "#6366f1",
        gender: "female",
        language: A().state.project?.target_language || "km",
        accent: "Standard",
        description: "",
        engine: "voxcpm2",
        voxcpm_mode: "clone",
        speaking_style: "Natural",
        emotion: "Neutral",
        rate_percent: 0,
        pitch_hz: 0,
        expressiveness: 1.0,
        consistency: 2.0,
        quality_steps: 6,
        reference_text: "",
        pronunciation_notes: "",
        sample_text: "",
        tags: [],
        collections: [],
      };

      body.innerHTML = `
        <div class="grid-2">
          <div>
            <div class="insp-card">
              <div class="insp-title"><span>1. Identity &amp; Language</span></div>
              <div class="grid-2">
                <div class="field"><label>Character Name *</label><input type="text" id="cw-name" value="${esc(c.name)}" placeholder="e.g. Sokha Narrator" /></div>
                <div class="field"><label>Avatar Emoji &amp; Color</label>
                  <div class="input-row">
                    <input type="text" id="cw-emoji" value="${esc(c.avatar_emoji)}" style="width:52px;text-align:center;" />
                    <input type="color" id="cw-col" value="${esc(c.avatar_color)}" style="height:30px;padding:2px;" />
                  </div>
                </div>
                <div class="field"><label>Voice Presentation</label>
                  <select id="cw-gender"><option value="female" ${c.gender === "female" ? "selected" : ""}>♀ Female</option><option value="male" ${c.gender === "male" ? "selected" : ""}>♂ Male</option></select>
                </div>
                <div class="field"><label>Language</label><select id="cw-lang">${langOptions(c.language)}</select></div>
                <div class="field"><label>Accent</label><input type="text" id="cw-accent" value="${esc(c.accent)}" placeholder="Standard / Regional" /></div>
                <div class="field"><label>Primary Voice Engine</label>
                  <select id="cw-eng">
                    <option value="voxcpm2" ${c.engine === "voxcpm2" ? "selected" : ""}>VoxCPM2 (Cloning &amp; Voice Design)</option>
                    <option value="edge_tts" ${c.engine === "edge_tts" ? "selected" : ""}>Edge-TTS (Fast Neural)</option>
                  </select>
                </div>
              </div>
              <div class="field"><label>Description</label><input type="text" id="cw-desc" value="${esc(c.description)}" placeholder="Warm documentary narrator voice..." /></div>
              <div class="grid-2">
                <div class="field"><label>Custom Tags (comma separated)</label><input type="text" id="cw-tags" value="${esc((c.tags || []).join(", "))}" placeholder="cinema, warm, khmer" /></div>
                <div class="field"><label>Collections / Folders</label><input type="text" id="cw-colls" value="${esc((c.collections || []).join(", "))}" placeholder="My Cast, Favorites" /></div>
              </div>
            </div>

            <div class="insp-card">
              <div class="insp-title"><span>2. Reference Voice Audio (Upload or Record)</span></div>
              <div class="toolbar-group" style="margin-bottom:6px;">
                <label class="btn btn-xs btn-primary" style="cursor:pointer;">
                  ⬆ Upload Reference Audio
                  <input type="file" id="cw-ref-upload" accept="audio/*,video/*" style="display:none;" />
                </label>
                <button class="btn btn-xs" id="cw-rec-btn">🎤 Record Microphone</button>
                <span id="cw-rec-timer" class="small muted"></span>
              </div>
              <div class="field"><label>Reference Transcript (optional — enables VoxCPM2 Ultimate Cloning)</label><input type="text" id="cw-reftxt" value="${esc(c.reference_text || "")}" placeholder="Exact words spoken in the reference audio" /></div>
              <div id="cw-val-report">
                ${uploadedRefPath ? `<div class="small muted">Attached reference: <code>${esc(uploadedRefPath.split(/[\\/]/).pop())}</code></div>` : `<div class="small muted">Upload or record 4–12s of clean speech for VoxCPM2 cloning, or leave empty for Voice Design.</div>`}
              </div>
            </div>
          </div>

          <div>
            <div class="insp-card">
              <div class="insp-title"><span>3. Voice Style &amp; Engine Customization</span></div>
              <div class="grid-2">
                <div class="field"><label>Speaking Style</label>
                  <select id="cw-style">${vl.styles.map((st) => `<option value="${esc(st)}" ${c.speaking_style === st ? "selected" : ""}>${esc(st)}</option>`).join("")}</select>
                </div>
                <div class="field"><label>Emotion</label>
                  <select id="cw-emo">${["Neutral", "Warm", "Cheerful", "Calm", "Serious", "Dramatic", "Excited", "Empathetic"].map((em) => `<option value="${esc(em)}" ${c.emotion === em ? "selected" : ""}>${esc(em)}</option>`).join("")}</select>
                </div>
                <div class="field"><label>Speaking Speed (%)</label><input type="number" id="cw-rate" min="-30" max="30" step="2" value="${c.rate_percent || 0}" /></div>
                <div class="field" id="cw-pitch-wrap"><label>Pitch Offset (Hz — Neural)</label><input type="number" id="cw-pitch" min="-15" max="15" step="1" value="${c.pitch_hz || 0}" /></div>
                <div class="field" id="cw-cfg-wrap"><label>Voice Consistency (VoxCPM2 CFG)</label><input type="number" id="cw-cfg" min="1.0" max="4.5" step="0.1" value="${c.consistency || 2.0}" /></div>
                <div class="field" id="cw-steps-wrap"><label>Generation Quality (Steps 4–20)</label><input type="number" id="cw-steps" min="4" max="20" step="1" value="${c.quality_steps || 6}" /></div>
              </div>
              <div class="field"><label>VoxCPM2 Mode</label>
                <select id="cw-vmode">
                  <option value="clone" ${c.voxcpm_mode === "clone" ? "selected" : ""}>Isolated Voice Cloning (Reference WAV)</option>
                  <option value="ultimate_clone" ${c.voxcpm_mode === "ultimate_clone" ? "selected" : ""}>Ultimate Cloning (Reference WAV + Transcript)</option>
                  <option value="voice_design" ${c.voxcpm_mode === "voice_design" ? "selected" : ""}>Voice Design (Style Description Only)</option>
                </select>
              </div>
              <div class="field"><label>Pronunciation / Custom Style Notes</label><input type="text" id="cw-pron" value="${esc(c.pronunciation_notes || "")}" placeholder="e.g. crisp diction, natural pauses" /></div>
            </div>

            <div class="insp-card">
              <div class="insp-title"><span>4. Live Preview &amp; Verification</span></div>
              <div class="field"><label>Sample Preview Text</label><textarea id="cw-sample" rows="2" placeholder="Enter text to audition this character...">${esc(c.sample_text || "")}</textarea></div>
              <div class="toolbar-group">
                <button class="btn btn-xs btn-primary" id="cw-save-and-test">🔊 Save &amp; Generate Verified Preview</button>
                <button class="btn btn-xs btn-ok" id="cw-save-only">💾 ${isEdit ? "Save Changes" : "Save Character"}</button>
              </div>
              <div id="cw-preview-slot" style="margin-top:6px;"></div>
            </div>
          </div>
        </div>
      `;

      const syncEngineFields = () => {
        const isVox = document.getElementById("cw-eng").value === "voxcpm2";
        document.getElementById("cw-cfg-wrap").style.display = isVox ? "" : "none";
        document.getElementById("cw-steps-wrap").style.display = isVox ? "" : "none";
        document.getElementById("cw-pitch-wrap").style.display = isVox ? "none" : "";
      };
      document.getElementById("cw-eng").onchange = syncEngineFields;
      syncEngineFields();

      function renderValidation(val) {
        const box = document.getElementById("cw-val-report");
        if (!box || !val) return;
        const gradeTag = val.quality_grade === "Studio" || val.quality_grade === "Good" ? "tag-ok" : val.quality_grade === "Fair" ? "tag-warn" : "tag-err";
        box.innerHTML = `
          <div class="val-report">
            <div class="toolbar-group" style="margin-bottom:5px;">
              <span class="tag ${gradeTag}">Quality: ${esc(val.quality_grade)}</span>
              <span class="tag">${val.duration_sec}s · ${val.sample_rate} Hz</span>
              <span class="tag">Noise: ${esc(val.noise_level)} (${val.snr_db} dB)</span>
              <span class="tag ${val.voice_detected ? "tag-ok" : "tag-err"}">Voice: ${val.voice_detected ? "Detected ✓" : "Not Found ✕"}</span>
              <span class="tag ${val.voxcpm2_compatible ? "tag-ok" : "tag-warn"}">VoxCPM2: ${val.voxcpm2_compatible ? "Compatible ✓" : "Needs Better Clip"}</span>
            </div>
            ${val.issues?.length ? `<div class="small muted">${val.issues.map((i) => `• ${esc(i)}`).join("<br/>")}</div>` : `<div class="small" style="color:var(--ok);">Reference audio looks great for VoxCPM2 cloning!</div>`}
          </div>`;
      }

      async function uploadAudioBlob(blob, filename) {
        const fd = new FormData();
        fd.append("file", blob, filename);
        A().toast("Validating reference audio quality...", "info");
        try {
          const res = await A().api("/api/voice-library/upload-reference", { method: "POST", body: fd });
          uploadedRefPath = res.reference_audio_path;
          renderValidation(res.validation);
          document.getElementById("cw-vmode").value = "clone";
        } catch (err) { A().toast(`Audio validation failed: ${err.message}`, "err"); }
      }

      document.getElementById("cw-ref-upload").onchange = (e) => {
        const f = e.target.files?.[0];
        if (f) uploadAudioBlob(f, f.name);
      };

      // Live Microphone Voice Recorder (MediaRecorder)
      document.getElementById("cw-rec-btn").onclick = async (e) => {
        const btn = e.target;
        const timerEl = document.getElementById("cw-rec-timer");
        if (mediaRecorder && mediaRecorder.state === "recording") {
          mediaRecorder.stop();
          clearInterval(recInterval);
          btn.textContent = "🎤 Record Microphone";
          btn.classList.remove("btn-danger");
          return;
        }
        try {
          const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
          recChunks = [];
          recSeconds = 0;
          mediaRecorder = new MediaRecorder(stream);
          mediaRecorder.ondataavailable = (ev) => { if (ev.data.size > 0) recChunks.push(ev.data); };
          mediaRecorder.onstop = () => {
            stream.getTracks().forEach((t) => t.stop());
            const blob = new Blob(recChunks, { type: "audio/webm" });
            uploadAudioBlob(blob, "mic_recording.webm");
            timerEl.textContent = `Recorded ${recSeconds}s`;
          };
          mediaRecorder.start();
          btn.textContent = "⏹ Stop Recording";
          btn.classList.add("btn-danger");
          recInterval = setInterval(() => { recSeconds++; timerEl.textContent = `● Recording ${recSeconds}s (aim for 5–10s)`; }, 1000);
        } catch (err) {
          A().toast(`Microphone unavailable: ${err.message}`, "err");
        }
      };

      async function saveChar() {
        const payload = {
          name: document.getElementById("cw-name").value.trim() || "Custom Voice Character",
          avatar_emoji: document.getElementById("cw-emoji").value.trim() || "🎙",
          avatar_color: document.getElementById("cw-col").value,
          gender: document.getElementById("cw-gender").value,
          language: document.getElementById("cw-lang").value,
          accent: document.getElementById("cw-accent").value.trim() || "Standard",
          engine: document.getElementById("cw-eng").value,
          voxcpm_mode: document.getElementById("cw-vmode").value,
          voice_type: uploadedRefPath ? "cloned" : (document.getElementById("cw-eng").value === "voxcpm2" ? "voice_design" : "neural"),
          description: document.getElementById("cw-desc").value.trim(),
          reference_audio_path: uploadedRefPath,
          reference_text: document.getElementById("cw-reftxt").value.trim(),
          speaking_style: document.getElementById("cw-style").value,
          emotion: document.getElementById("cw-emo").value,
          rate_percent: parseInt(document.getElementById("cw-rate").value, 10) || 0,
          pitch_hz: parseInt(document.getElementById("cw-pitch").value, 10) || 0,
          consistency: parseFloat(document.getElementById("cw-cfg").value) || 2.0,
          quality_steps: parseInt(document.getElementById("cw-steps").value, 10) || 6,
          pronunciation_notes: document.getElementById("cw-pron").value.trim(),
          sample_text: document.getElementById("cw-sample").value.trim(),
          tags: document.getElementById("cw-tags").value,
          collections: document.getElementById("cw-colls").value,
        };

        let saved;
        if (isEdit) {
          saved = await A().api(`/api/voice-library/${existingChar.id}`, { method: "PUT", body: payload });
        } else {
          saved = await A().api("/api/voice-library", { method: "POST", body: payload });
        }
        await refresh();
        if (panelContainer) renderPanel(panelContainer, A().state);
        return saved;
      }

      document.getElementById("cw-save-only").onclick = async () => {
        try {
          const saved = await saveChar();
          A().toast(`Saved character "${saved.name}"!`, "ok");
          A().closeModal();
        } catch (err) { A().toast(err.message, "err"); }
      };

      document.getElementById("cw-save-and-test").onclick = async (e) => {
        const btn = e.target;
        btn.disabled = true;
        btn.textContent = "⏳ Synthesizing Preview...";
        try {
          const saved = await saveChar();
          const res = await A().api(`/api/voice-characters/${saved.id}/preview`, {
            method: "POST",
            body: { engine: saved.engine, sample_text: document.getElementById("cw-sample").value.trim(), force_regen: true },
          });
          document.getElementById("cw-preview-slot").innerHTML = `
            <div class="inline-player-wrap">
              <span class="tag ${res.voxcpm2_verified ? "tag-ok" : "tag-accent"}">${res.voxcpm2_verified ? "✓ VoxCPM2 Verified" : esc(res.engine_used)}</span>
              <audio controls autoplay src="${res.audio_url}&_t=${Date.now()}"></audio>
              <a class="btn btn-xs" href="${res.download_url}" download>⬇ WAV</a>
            </div>`;
          A().toast(`Preview verified via ${res.engine_used}!`, "ok");
        } catch (err) {
          A().toast(`Preview failed: ${err.message}`, "err");
        } finally {
          btn.disabled = false;
          btn.textContent = "🔊 Save & Generate Verified Preview";
        }
      };
    });
  }

  // ========================================================================
  // A/B VOICE COMPARISON MODAL
  // ========================================================================
  function openCompareModal() {
    const all = vl.characters;
    if (all.length < 2) return A().toast("Need at least 2 characters to compare.", "warn");
    A().openModal("⚖ Compare Two Voice Characters Side-by-Side", (body) => {
      const opts = (selIdx) => all.map((c, i) => `<option value="${esc(c.id)}" ${i === selIdx ? "selected" : ""}>${c.gender === "female" ? "♀" : "♂"} ${esc(c.name)} (${esc(c.language)})</option>`).join("");
      body.innerHTML = `
        <div class="grid-3">
          <div class="field"><label>Voice A</label><select id="cmp-a">${opts(0)}</select></div>
          <div class="field"><label>Voice B</label><select id="cmp-b">${opts(1)}</select></div>
          <div class="field"><label>Engine</label>
            <select id="cmp-eng"><option value="edge_tts">⚡ Fast Neural</option><option value="voxcpm2">🧬 VoxCPM2 AI</option></select>
          </div>
        </div>
        <div class="field"><label>Shared Comparison Text</label><textarea id="cmp-txt" rows="2">${esc(all[0].sample_text || "Hello! Comparing two AI voices side by side.")}</textarea></div>
        <button class="btn btn-primary btn-sm" id="cmp-run">🔊 Generate A/B Comparison</button>
        <div id="cmp-results" class="grid-2" style="margin-top:12px;"></div>
      `;
      document.getElementById("cmp-run").onclick = async (e) => {
        const btn = e.target;
        btn.disabled = true;
        btn.textContent = "⏳ Generating Both Voices...";
        try {
          const res = await A().api("/api/voice-library/compare", {
            method: "POST",
            body: {
              char_a_id: document.getElementById("cmp-a").value,
              char_b_id: document.getElementById("cmp-b").value,
              sample_text: document.getElementById("cmp-txt").value.trim(),
              engine: document.getElementById("cmp-eng").value,
            },
          });
          document.getElementById("cmp-results").innerHTML = `
            <div class="insp-card">
              <div class="insp-title"><span>Voice A: ${esc(res.a.name)}</span><span class="tag tag-accent">${esc(res.a.engine_used)}</span></div>
              <audio controls style="width:100%;" src="${res.a.audio_url}&_t=${Date.now()}"></audio>
            </div>
            <div class="insp-card">
              <div class="insp-title"><span>Voice B: ${esc(res.b.name)}</span><span class="tag tag-accent">${esc(res.b.engine_used)}</span></div>
              <audio controls style="width:100%;" src="${res.b.audio_url}&_t=${Date.now()}"></audio>
            </div>`;
        } catch (err) { A().toast(`Comparison failed: ${err.message}`, "err"); }
        finally { btn.disabled = false; btn.textContent = "🔊 Generate A/B Comparison"; }
      };
    });
  }

  return {
    vl,
    refresh,
    renderPanel,
    openCharacterWizard,
    openCompareModal,
  };
})();
