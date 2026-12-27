/* ==========================================================================
   Zack AI Video Translator Studio V3 — Dedicated Transcription & Translation
   Review, Persistent Character Profiles & 9-Category Quality Control Panel
   ========================================================================== */

window.StudioReview = (function () {
  const A = () => window.StudioApp;
  const esc = (s) => (window.StudioApp ? window.StudioApp.escapeHtml(s) : String(s || ""));

  const st = {
    filterMode: "all", // all | warnings | pronouns | uncertain
    audit: null,
    selectedIds: new Set(),
    lastProjectId: null,
  };

  async function runAudit(projectId) {
    try {
      st.audit = await A().api(`/api/projects/${projectId}/quality-audit`);
    } catch (_) {
      st.audit = null;
    }
  }

  function renderPanel(el, state) {
    const p = state.project;
    if (!p) {
      el.innerHTML = `<div class="muted" style="padding:18px;">Import and transcribe a video to inspect Character Profiles, Pronoun Consistency, Speaker Continuity &amp; Translation Quality.</div>`;
      return;
    }

    if (st.lastProjectId !== p.id) {
      st.lastProjectId = p.id;
      st.selectedIds.clear();
      st.audit = null;
      runAudit(p.id).then(() => renderPanel(el, A().state));
    }

    const segs = p.segments || [];
    const spks = p.speakers || [];
    const chars = p.characters || [];
    const spkMap = Object.fromEntries(spks.map((s) => [s.speaker_id, s]));
    const charBySpk = {};
    chars.forEach((c) => {
      if (c.primary_speaker_id) charBySpk[c.primary_speaker_id] = c;
      (c.speaker_ids || []).forEach((sid) => { charBySpk[sid] = c; });
    });

    const issuesBySeg = {};
    if (st.audit && Array.isArray(st.audit.issues)) {
      st.audit.issues.forEach((iss) => {
        (issuesBySeg[iss.segment_id] = issuesBySeg[iss.segment_id] || []).push(iss);
      });
    }

    const filtered = segs.filter((s) => {
      const segIssues = issuesBySeg[s.id] || [];
      if (st.filterMode === "warnings") return segIssues.length > 0 || s.needs_review || (s.translation_qa_warnings || []).length > 0;
      if (st.filterMode === "pronouns") return segIssues.some((x) => x.category === "pronoun_inconsistency");
      if (st.filterMode === "uncertain") return s.confidence < 0.72 || s.unclear_flag || s.needs_review || (s.translation_qa_score ?? 100) < 88;
      return true;
    });

    const pronPct = st.audit ? st.audit.pronoun_consistency_pct : 100;
    const totalIss = st.audit ? st.audit.total_issues : 0;

    el.innerHTML = `
      <!-- Top Action & QC Summary Bar -->
      <div class="toolbar" style="margin-bottom:8px;flex-wrap:wrap;gap:6px;justify-content:space-between;">
        <div class="toolbar-group" style="gap:5px;flex-wrap:wrap;">
          <button class="btn btn-xs btn-primary" id="rv-run-audit">🔍 Run 9-Pt QC Audit</button>
          <button class="btn btn-xs" id="rv-verify-repair" title="Run Two-Pass Translation Verification & Gender Pronoun Repair">✨ Verify &amp; Repair All</button>
          <button class="btn btn-xs" id="rv-reseg" title="Merge same-speaker mid-sentence fragments while strictly preserving speaker boundaries">📐 Smart Re-Segment</button>
          <button class="btn btn-xs" id="rv-retrans-sel" title="Context-aware retranslate checked rows">🔁 Retranslate (${st.selectedIds.size})</button>
          <button class="btn btn-xs" id="rv-retx-sel" title="Targeted audio retranscription on checked row">🎙 Retranscribe</button>
        </div>
        <div class="toolbar-group" style="gap:5px;flex-wrap:wrap;">
          <span class="tag ${pronPct >= 95 ? "tag-ok" : "tag-danger"}" title="Khmer Male/Female Pronoun Consistency">👤 Pronouns: ${pronPct}%</span>
          <span class="tag ${totalIss === 0 ? "tag-ok" : "tag-warn"}">⚠ Issues: ${totalIss}</span>
          <select id="rv-filter" class="compact-select" style="height:26px;">
            <option value="all" ${st.filterMode === "all" ? "selected" : ""}>Show All (${segs.length})</option>
            <option value="warnings" ${st.filterMode === "warnings" ? "selected" : ""}>Warnings Only</option>
            <option value="pronouns" ${st.filterMode === "pronouns" ? "selected" : ""}>Pronoun Mismatches</option>
            <option value="uncertain" ${st.filterMode === "uncertain" ? "selected" : ""}>Uncertain / Low Conf</option>
          </select>
        </div>
      </div>

      <!-- Persistent Character Profiles (Name, Gender, Relationship, Pronoun Preference, Notes) -->
      <details style="margin-bottom:8px;" ${chars.length > 0 ? "open" : ""}>
        <summary class="small" style="cursor:pointer;font-weight:700;padding:4px 0;">
          🎭 Persistent Character Profiles (${chars.length}) — Set Gender, Relationship &amp; Pronoun Preference (គាត់ / នាង)
        </summary>
        ${
          chars.length === 0
            ? `<div class="studio-card small muted" style="margin-top:4px;">Run Transcription &amp; Diarization to populate Character Profiles automatically.</div>`
            : `<div style="display:grid;gap:6px;margin-top:6px;">
                ${chars.map((c) => `
                  <div class="studio-card" style="margin:0;padding:6px 9px;" data-char-card="${esc(c.character_id)}">
                    <div class="toolbar-group small" style="gap:6px;flex-wrap:wrap;align-items:center;">
                      <span class="tag" style="border-left:3px solid ${esc(c.color || "#3b82f6")};padding-left:6px;">${esc(c.primary_speaker_id || c.character_id)}</span>
                      <input type="text" data-cf="display_name" value="${esc(c.display_name)}" placeholder="Character Name" style="width:125px;height:24px;" />
                      <select data-cf="gender" class="compact-select" style="height:24px;" title="Confirmed Gender">
                        <option value="male" ${c.gender === "male" ? "selected" : ""}>♂ Male</option>
                        <option value="female" ${c.gender === "female" ? "selected" : ""}>♀ Female</option>
                        <option value="uncertain" ${c.gender !== "male" && c.gender !== "female" ? "selected" : ""}>? Unknown</option>
                      </select>
                      <select data-cf="pronoun_preference" class="compact-select" style="height:24px;" title="Khmer Pronoun Preference">
                        <option value="auto" ${(c.pronoun_preference || "auto") === "auto" ? "selected" : ""}>Pronoun: Auto</option>
                        <option value="male" ${c.pronoun_preference === "male" ? "selected" : ""}>Male (គាត់ / បាទ)</option>
                        <option value="female" ${c.pronoun_preference === "female" ? "selected" : ""}>Female (នាង / ចាស)</option>
                        <option value="neutral" ${c.pronoun_preference === "neutral" ? "selected" : ""}>Neutral (គាត់)</option>
                      </select>
                      <input type="text" data-cf="relationship" value="${esc(c.relationship || "")}" placeholder="Role / Relationship" style="width:115px;height:24px;" />
                      <input type="text" data-cf="notes" value="${esc(c.notes || "")}" placeholder="Notes" style="width:115px;height:24px;" />
                      <span class="small muted mono">${Math.round((c.confidence || 0.5) * 100)}%</span>
                      <label class="small"><input type="checkbox" data-cf="locked" ${c.locked ? "checked" : ""} /> Lock</label>
                      <button class="btn btn-xs btn-primary" data-char-save="${esc(c.character_id)}">💾 Save</button>
                    </div>
                  </div>`).join("")}
              </div>`
        }
      </details>

      <!-- Full Review Table -->
      <div style="overflow:auto;max-height:360px;">
        <table class="seg-table" style="width:100%;">
          <thead>
            <tr>
              <th style="width:26px;"><input type="checkbox" id="rv-sel-all" /></th>
              <th style="width:86px;">Time</th>
              <th style="width:145px;">Speaker / Character</th>
              <th>Original Text</th>
              <th>Translated Text</th>
              <th style="width:74px;">Conf / QA</th>
              <th style="width:130px;">Status &amp; QC Alerts</th>
            </tr>
          </thead>
          <tbody>
            ${
              filtered.length === 0
                ? `<tr><td colspan="7" class="muted" style="text-align:center;padding:16px;">No segments match this filter.</td></tr>`
                : filtered.map((s) => {
                    const spk = spkMap[s.speaker_id];
                    const ch = charBySpk[s.speaker_id];
                    const g = (ch?.gender && ch.gender !== "uncertain") ? ch.gender : (spk?.gender || "uncertain");
                    const gIcon = g === "male" ? "♂" : g === "female" ? "♀" : "?";
                    const rowIssues = issuesBySeg[s.id] || [];
                    return `
                      <tr data-rv-row="${s.id}">
                        <td><input type="checkbox" class="rv-chk" data-id="${s.id}" ${st.selectedIds.has(s.id) ? "checked" : ""} /></td>
                        <td class="mono small">
                          <a href="#" data-rv-seek="${s.start}" title="Seek video to ${s.start}s">${A().formatDuration(s.start, true)}</a>
                          <div class="muted">${A().formatDuration(s.end, true)}</div>
                        </td>
                        <td>
                          <select class="compact-select rv-spk-sel" data-id="${s.id}" style="width:135px;height:24px;font-size:11px;">
                            ${spks.map((sp) => `<option value="${esc(sp.speaker_id)}" ${sp.speaker_id === s.speaker_id ? "selected" : ""}>${esc(sp.speaker_id)} · ${esc(sp.display_name)}</option>`).join("") || `<option value="${esc(s.speaker_id)}">${esc(s.speaker_id)}</option>`}
                          </select>
                          <div class="small muted" style="margin-top:2px;">${gIcon} ${esc(ch ? ch.display_name : (spk?.display_name || s.speaker_id))}</div>
                        </td>
                        <td><textarea class="rv-orig" data-id="${s.id}" rows="2" style="width:100%;font-size:12px;">${esc(s.original_text)}</textarea></td>
                        <td><textarea class="rv-trans" data-id="${s.id}" rows="2" style="width:100%;font-size:12px;">${esc(s.translated_text)}</textarea></td>
                        <td class="mono small">
                          <div>ASR ${Math.round((s.confidence || 0) * 100)}%</div>
                          <div>QA ${s.translation_qa_score ?? 100}</div>
                        </td>
                        <td class="small">
                          <span class="tag">${esc(s.status)}</span>
                          ${rowIssues.slice(0, 2).map((iss) => `<div style="margin-top:3px;color:${iss.severity === "high" ? "var(--danger,#ef4444)" : "var(--warn,#f59e0b)"};font-size:11px;">⚠ ${esc(iss.message.slice(0, 65))}</div>`).join("")}
                        </td>
                      </tr>`;
                  }).join("")
            }
          </tbody>
        </table>
      </div>
    `;

    // Bind Controls
    document.getElementById("rv-filter").onchange = (e) => { st.filterMode = e.target.value; renderPanel(el, state); };
    document.getElementById("rv-run-audit").onclick = async () => {
      await runAudit(p.id);
      A().toast(`QC Audit complete: ${st.audit?.total_issues ?? 0} issue(s), Pronouns ${st.audit?.pronoun_consistency_pct ?? 100}%`, "info");
      renderPanel(el, A().state);
    };
    document.getElementById("rv-verify-repair").onclick = async () => {
      try {
        const res = await A().api(`/api/projects/${p.id}/translation/verify-repair`, { method: "POST", body: { respect_user_edits: true } });
        await A().loadProject(p.id);
        await runAudit(p.id);
        A().toast(`Verified ${res.checked} lines, repaired ${res.repaired} (QA ${res.avg_score_before} → ${res.avg_score_after})`, "ok");
        renderPanel(el, A().state);
      } catch (err) { A().toast(err.message, "err"); }
    };
    document.getElementById("rv-reseg").onclick = async () => {
      try {
        const res = await A().api(`/api/projects/${p.id}/segments/smart-resegment`, { method: "POST" });
        await A().loadProject(p.id);
        await runAudit(p.id);
        A().toast(`Smart Re-Segment: ${res.before_count} → ${res.after_count} coherent boxes (merged ${res.merged_count})`, "ok");
        renderPanel(el, A().state);
      } catch (err) { A().toast(err.message, "err"); }
    };
    document.getElementById("rv-retrans-sel").onclick = async () => {
      const ids = Array.from(st.selectedIds);
      if (!ids.length) { A().toast("Check one or more rows to retranslate.", "warn"); return; }
      try {
        const job = await A().api(`/api/projects/${p.id}/translate`, { method: "POST", body: { segment_ids: ids, force_overwrite_edited: true } });
        A().trackJob(job, async () => { await runAudit(p.id); renderPanel(el, A().state); });
      } catch (err) { A().toast(err.message, "err"); }
    };
    document.getElementById("rv-retx-sel").onclick = async () => {
      const ids = Array.from(st.selectedIds);
      if (!ids.length) { A().toast("Check a row to run targeted retranscription.", "warn"); return; }
      try {
        const res = await A().api(`/api/projects/${p.id}/transcription/targeted-scan`, { method: "POST", body: { mode: "selected_segment", segment_id: ids[0] } });
        A().toast(`Targeted scan checked ${res.scanned_seconds}s (${res.candidates?.length || 0} candidate update(s))`, "info");
      } catch (err) { A().toast(err.message, "err"); }
    };

    // Character profile saves
    el.querySelectorAll("[data-char-save]").forEach((btn) => {
      btn.onclick = async () => {
        const cid = btn.dataset.charSave;
        const card = el.querySelector(`[data-char-card="${cid}"]`);
        const payload = {};
        card.querySelectorAll("[data-cf]").forEach((inp) => {
          payload[inp.dataset.cf] = inp.type === "checkbox" ? inp.checked : inp.value;
        });
        try {
          await A().api(`/api/projects/${p.id}/characters/${cid}`, { method: "PUT", body: payload });
          await A().loadProject(p.id);
          await runAudit(p.id);
          A().toast(`Saved character profile '${payload.display_name || cid}'`, "ok");
          renderPanel(el, A().state);
        } catch (err) { A().toast(err.message, "err"); }
      };
    });

    // Row selection, seek, speaker change & inline text edit
    document.getElementById("rv-sel-all")?.addEventListener("change", (e) => {
      if (e.target.checked) filtered.forEach((s) => st.selectedIds.add(s.id));
      else st.selectedIds.clear();
      renderPanel(el, state);
    });
    el.querySelectorAll(".rv-chk").forEach((c) => {
      c.onchange = () => {
        const id = parseInt(c.dataset.id, 10);
        if (c.checked) st.selectedIds.add(id); else st.selectedIds.delete(id);
        const b = document.getElementById("rv-retrans-sel");
        if (b) b.textContent = `🔁 Retranslate (${st.selectedIds.size})`;
      };
    });
    el.querySelectorAll("[data-rv-seek]").forEach((a) => {
      a.onclick = (e) => { e.preventDefault(); A().seekVideo(parseFloat(a.dataset.rvSeek) || 0); };
    });
    el.querySelectorAll(".rv-spk-sel").forEach((sel) => {
      sel.onchange = () => {
        const seg = p.segments.find((x) => x.id === parseInt(sel.dataset.id, 10));
        if (seg) { seg.speaker_id = sel.value; seg.manual_speaker_override = true; A().saveSegmentsDebounced(); }
      };
    });
    el.querySelectorAll(".rv-orig").forEach((ta) => {
      ta.onchange = () => {
        const seg = p.segments.find((x) => x.id === parseInt(ta.dataset.id, 10));
        if (seg) { seg.original_text = ta.value; seg.user_edited_orig = true; A().saveSegmentsDebounced(); }
      };
    });
    el.querySelectorAll(".rv-trans").forEach((ta) => {
      ta.onchange = () => {
        const seg = p.segments.find((x) => x.id === parseInt(ta.dataset.id, 10));
        if (seg) { seg.translated_text = ta.value; seg.user_edited_trans = true; seg.status = "edited"; A().saveSegmentsDebounced(); }
      };
    });
  }

  return { renderPanel, runAudit };
})();
