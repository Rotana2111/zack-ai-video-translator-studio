/* ==========================================================================
   Interactive Multi-Track Studio Timeline & Audio Waveform Renderer (v2.0)
   Supports:
     - Compact mode (crisp waveform + speaker-colored blocks + time ruler)
     - Expanded 5-track mode: Original Audio, Translated Voice, BGM, SFX, Subtitles
     - Zoom 1x - 8x with smooth horizontal scrolling
     - Drag-to-seek playhead scrubbing + click segment selection
     - Consistent speaker color identification
   ========================================================================== */

window.StudioWaveform = (function () {
  const LABEL_W = 82;

  function draw(canvas, options) {
    if (!canvas) return;
    const {
      peaks = [],
      duration = 0,
      segments = [],
      speakers = [],
      audioMix = null,
      subtitlesEnabled = true,
      currentTime = 0,
      selectedSegmentId = null,
      zoom = 1,
      expanded = false,
    } = options || {};

    const wrap = canvas.parentElement;
    const baseW = Math.max(420, Math.floor((wrap?.clientWidth || 820) - 2));
    const z = Math.max(1, Math.min(8, Number(zoom || 1)));
    const w = Math.floor(baseW * z);
    const h = expanded ? 210 : 92;

    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;

    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);

    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);

    const isLight = document.documentElement.getAttribute("data-theme") === "light";
    const bgMain = isLight ? "#f8fafc" : "#0a0e17";
    const bgLabel = isLight ? "#eef2f8" : "#111726";
    const gridCol = isLight ? "#dbe3ef" : "#1c2538";
    const txtMuted = isLight ? "#475569" : "#8e9db5";
    const txtStrong = isLight ? "#0f172a" : "#e2e8f0";

    ctx.fillStyle = bgMain;
    ctx.fillRect(0, 0, w, h);

    const leftPad = expanded ? LABEL_W : 0;
    const trackW = Math.max(100, w - leftPad);
    const totalDur = Math.max(duration || 0, segments.length ? segments[segments.length - 1].end : 1, 1);

    const spkColor = {};
    speakers.forEach((s) => { spkColor[s.speaker_id] = s.color || "#6366f1"; });

    const timeToX = (sec) => leftPad + (Math.max(0, sec) / totalDur) * trackW;

    // ----------------------------------------------------------------------
    // Top Time Ruler (20px)
    // ----------------------------------------------------------------------
    const rulerH = 20;
    ctx.fillStyle = bgLabel;
    ctx.fillRect(0, 0, w, rulerH);
    ctx.strokeStyle = gridCol;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, rulerH);
    ctx.lineTo(w, rulerH);
    ctx.stroke();

    const tickCount = Math.max(6, Math.min(48, Math.round(8 * z)));
    ctx.fillStyle = txtMuted;
    ctx.font = "600 10.5px Consolas, monospace";
    for (let i = 0; i <= tickCount; i++) {
      const sec = (totalDur * i) / tickCount;
      const x = timeToX(sec);
      ctx.strokeStyle = gridCol;
      ctx.beginPath();
      ctx.moveTo(x, rulerH - 5);
      ctx.lineTo(x, h);
      ctx.stroke();
      const mins = Math.floor(sec / 60);
      const secs = Math.floor(sec % 60);
      const lbl = `${mins}:${secs.toString().padStart(2, "0")}`;
      if (x + 28 < w) ctx.fillText(lbl, x + 3, 13);
    }

    if (!expanded) {
      // ====================================================================
      // COMPACT MODE: Clean Waveform + Speaker Segment Overlay
      // ====================================================================
      const waveTop = rulerH + 4;
      const waveH = h - waveTop - 4;
      const midY = waveTop + waveH / 2;

      segments.forEach((seg) => {
        const x1 = timeToX(seg.start);
        const x2 = Math.max(x1 + 3, timeToX(seg.end));
        const col = spkColor[seg.speaker_id] || "#6366f1";
        const isSel = seg.id === selectedSegmentId;

        ctx.fillStyle = col + (isSel ? "44" : "20");
        ctx.fillRect(x1, waveTop, x2 - x1, waveH);

        ctx.fillStyle = col;
        ctx.fillRect(x1, waveTop, Math.max(3, x2 - x1 - 1), 15);
        if (seg.overlap_detected) {
          ctx.fillStyle = "#f59e0b";
          ctx.fillRect(x1, waveTop + 15, Math.max(3, x2 - x1 - 1), 3);
        }
        if (x2 - x1 > 28) {
          ctx.fillStyle = "#ffffff";
          ctx.font = "700 10px Segoe UI, sans-serif";
          ctx.fillText(`${seg.overlap_detected ? "⚠" : ""}#${seg.id}`, x1 + 4, waveTop + 11);
        }
        if (isSel) {
          ctx.strokeStyle = isLight ? "#0f172a" : "#ffffff";
          ctx.lineWidth = 1.6;
          ctx.strokeRect(x1 + 0.5, waveTop + 0.5, x2 - x1 - 1, waveH - 1);
        }
      });

      drawPeaks(ctx, peaks, leftPad, trackW, waveTop + 16, waveH - 18, isLight ? "rgba(79,70,229,0.75)" : "rgba(129,140,248,0.82)");
    } else {
      // ====================================================================
      // EXPANDED 5-TRACK MODE
      // ====================================================================
      const tracks = [
        { key: "orig", label: "Original", h: 46, active: audioMix ? (audioMix.original_audio_enabled || audioMix.original_vocals_enabled) : true },
        { key: "dub", label: "Translated", h: 42, active: audioMix ? audioMix.dub_voice_enabled !== false : true },
        { key: "bgm", label: "BGM Music", h: 28, active: audioMix ? audioMix.bgm_enabled !== false : true },
        { key: "sfx", label: "Sound FX", h: 28, active: audioMix ? audioMix.sfx_enabled !== false : true },
        { key: "sub", label: "Subtitles", h: 44, active: subtitlesEnabled !== false },
      ];

      let y = rulerH;
      tracks.forEach((tr) => {
        // Track label column
        ctx.fillStyle = bgLabel;
        ctx.fillRect(0, y, leftPad, tr.h);
        ctx.strokeStyle = gridCol;
        ctx.beginPath();
        ctx.moveTo(0, y + tr.h);
        ctx.lineTo(w, y + tr.h);
        ctx.stroke();

        // Status dot + label
        ctx.fillStyle = tr.active ? "#10b981" : "#64748b";
        ctx.beginPath();
        ctx.arc(10, y + tr.h / 2, 3.5, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = tr.active ? txtStrong : txtMuted;
        ctx.font = "600 11px Segoe UI, sans-serif";
        ctx.fillText(tr.label, 19, y + tr.h / 2 + 4);

        // Track content
        if (tr.key === "orig") {
          const col = tr.active
            ? (isLight ? "rgba(79,70,229,0.72)" : "rgba(129,140,248,0.78)")
            : "rgba(100,116,139,0.35)";
          drawPeaks(ctx, peaks, leftPad, trackW, y + 4, tr.h - 8, col);
        } else if (tr.key === "dub") {
          segments.forEach((seg) => {
            const x1 = timeToX(seg.start);
            const x2 = Math.max(x1 + 4, timeToX(seg.end));
            const col = spkColor[seg.speaker_id] || "#6366f1";
            const isSel = seg.id === selectedSegmentId;
            ctx.fillStyle = col + (seg.status === "voiced" ? "cc" : "55");
            ctx.fillRect(x1 + 1, y + 5, Math.max(3, x2 - x1 - 2), tr.h - 10);
            if (seg.overlap_detected) {
              ctx.strokeStyle = "#f59e0b";
              ctx.lineWidth = 2;
              ctx.strokeRect(x1 + 1, y + 5, Math.max(3, x2 - x1 - 2), tr.h - 10);
            }
            if (isSel) {
              ctx.strokeStyle = "#ffffff";
              ctx.lineWidth = 1.6;
              ctx.strokeRect(x1 + 1, y + 5, Math.max(3, x2 - x1 - 2), tr.h - 10);
            }
            if (x2 - x1 > 40) {
              ctx.fillStyle = "#ffffff";
              ctx.font = "600 10.5px Segoe UI, sans-serif";
              ctx.fillText(`${seg.overlap_detected ? "⚠ " : ""}#${seg.id} ${seg.speaker_id.replace("SPEAKER_", "S")}`, x1 + 5, y + 24);
            }
          });
        } else if (tr.key === "bgm") {
          const vol = Math.min(1.2, Math.max(0.15, Number(audioMix?.bgm_volume ?? 0.5)));
          ctx.fillStyle = tr.active ? "rgba(16, 185, 129, 0.25)" : "rgba(100,116,139,0.14)";
          ctx.fillRect(leftPad + 2, y + 5, trackW - 4, tr.h - 10);
          ctx.fillStyle = tr.active ? "rgba(16, 185, 129, 0.72)" : "rgba(100,116,139,0.35)";
          ctx.fillRect(leftPad + 2, y + tr.h - 7, trackW - 4, Math.max(2, 4 * vol));
        } else if (tr.key === "sfx") {
          const vol = Math.min(1.2, Math.max(0.15, Number(audioMix?.sfx_volume ?? 0.85)));
          ctx.fillStyle = tr.active ? "rgba(245, 158, 11, 0.22)" : "rgba(100,116,139,0.14)";
          ctx.fillRect(leftPad + 2, y + 5, trackW - 4, tr.h - 10);
          ctx.fillStyle = tr.active ? "rgba(245, 158, 11, 0.75)" : "rgba(100,116,139,0.35)";
          ctx.fillRect(leftPad + 2, y + tr.h - 7, trackW - 4, Math.max(2, 4 * vol));
        } else if (tr.key === "sub") {
          segments.forEach((seg) => {
            const x1 = timeToX(seg.start);
            const x2 = Math.max(x1 + 4, timeToX(seg.end));
            const isSel = seg.id === selectedSegmentId;
            ctx.fillStyle = tr.active
              ? (isSel ? "rgba(99, 102, 241, 0.45)" : (isLight ? "rgba(99, 102, 241, 0.16)" : "rgba(148, 163, 184, 0.16)"))
              : "rgba(100,116,139,0.1)";
            ctx.fillRect(x1 + 1, y + 6, Math.max(3, x2 - x1 - 2), tr.h - 12);
            ctx.strokeStyle = isSel ? "#6366f1" : gridCol;
            ctx.lineWidth = 1;
            ctx.strokeRect(x1 + 1, y + 6, Math.max(3, x2 - x1 - 2), tr.h - 12);
            if (x2 - x1 > 48) {
              const txt = (seg.translated_text || seg.original_text || "").slice(0, Math.floor((x2 - x1) / 7));
              ctx.fillStyle = txtStrong;
              ctx.font = "500 10.5px Segoe UI, sans-serif";
              ctx.fillText(txt, x1 + 5, y + 25);
            }
          });
        }

        y += tr.h;
      });

      // Vertical divider between labels and tracks
      ctx.strokeStyle = gridCol;
      ctx.beginPath();
      ctx.moveTo(leftPad, 0);
      ctx.lineTo(leftPad, h);
      ctx.stroke();
    }

    // ----------------------------------------------------------------------
    // Playhead Indicator
    // ----------------------------------------------------------------------
    if (totalDur > 0) {
      const px = Math.min(w - 1, Math.max(leftPad, timeToX(currentTime || 0)));
      ctx.strokeStyle = "#f43f5e";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, h);
      ctx.stroke();
      // Playhead cap triangle
      ctx.fillStyle = "#f43f5e";
      ctx.beginPath();
      ctx.moveTo(px - 5, 0);
      ctx.lineTo(px + 5, 0);
      ctx.lineTo(px, 9);
      ctx.closePath();
      ctx.fill();
    }
  }

  function drawPeaks(ctx, peaks, leftPad, trackW, topY, height, color) {
    const midY = topY + height / 2;
    if (peaks && peaks.length > 0) {
      const barW = trackW / peaks.length;
      ctx.fillStyle = color;
      for (let i = 0; i < peaks.length; i++) {
        const amp = Math.max(0.03, peaks[i]);
        const bh = amp * (height * 0.9);
        const x = leftPad + i * barW;
        ctx.fillRect(x, midY - bh / 2, Math.max(1, barW - 0.5), bh);
      }
    } else {
      ctx.strokeStyle = "rgba(148,163,184,0.28)";
      ctx.beginPath();
      ctx.moveTo(leftPad, midY);
      ctx.lineTo(leftPad + trackW, midY);
      ctx.stroke();
    }
  }

  function bindInteraction(canvas, options, onSeekOrSelect) {
    if (!canvas) return;
    const { duration = 0, segments = [], expanded = false } = options || {};
    const leftPad = expanded ? LABEL_W : 0;

    function resolveEvent(e) {
      const rect = canvas.getBoundingClientRect();
      const x = Math.max(0, Math.min(rect.width - leftPad, e.clientX - rect.left - leftPad));
      const trackW = Math.max(1, rect.width - leftPad);
      const totalDur = Math.max(duration || 0, segments.length ? segments[segments.length - 1].end : 1, 1);
      const timeSec = (x / trackW) * totalDur;
      const hitSeg = segments.find((s) => timeSec >= s.start && timeSec <= s.end) || null;
      return { timeSec, hitSeg };
    }

    canvas.onmousedown = function (e) {
      e.preventDefault();
      const { timeSec, hitSeg } = resolveEvent(e);
      if (onSeekOrSelect) onSeekOrSelect(timeSec, hitSeg, true);

      const onMove = (mv) => {
        const res = resolveEvent(mv);
        if (onSeekOrSelect) onSeekOrSelect(res.timeSec, null, false);
      };
      const onUp = () => {
        document.removeEventListener("mousemove", onMove);
        document.removeEventListener("mouseup", onUp);
      };
      document.addEventListener("mousemove", onMove);
      document.addEventListener("mouseup", onUp);
    };
  }

  return { draw, bindClick: bindInteraction, bindInteraction };
})();
