/* RoadGuard CV — Detailed Saved Reports Browser (/reports-view) */

(() => {
  "use strict";

  const SEVERITY_RANK = {
    none: 0,
    minor: 1,
    moderate: 2,
    severe: 3,
  };

  const SEVERITY_LABEL = {
    severe: "High (Severe)",
    moderate: "Moderate",
    minor: "Low (Minor)",
    none: "None",
  };

  const state = {
    reports: [],
    search: "",
    severity: "all",
    damageType: "all",
    sortBy: "newest",
  };

  const el = {
    statTotal: document.getElementById("stat-total"),
    statClasses: document.getElementById("stat-classes"),
    statHigh: document.getElementById("stat-high"),
    statModerate: document.getElementById("stat-moderate"),
    statLow: document.getElementById("stat-low"),
    searchInput: document.getElementById("reports-search"),
    severitySelect: document.getElementById("filter-severity"),
    typeSelect: document.getElementById("filter-type"),
    sortSelect: document.getElementById("sort-reports"),
    exportCsvBtn: document.getElementById("reports-export-csv"),
    exportJsonBtn: document.getElementById("reports-export-json"),
    grid: document.getElementById("reports-grid"),
    lightboxModal: document.getElementById("lightbox-modal"),
    lightboxBackdrop: document.getElementById("lightbox-backdrop"),
    lightboxCloseBtn: document.getElementById("lightbox-close-btn"),
    lightboxTitle: document.getElementById("lightbox-title"),
    lightboxImg: document.getElementById("lightbox-img"),
  };

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function formatTimestamp(isoString) {
    if (!isoString) return "Unknown time";
    const dt = new Date(isoString);
    if (Number.isNaN(dt.getTime())) return String(isoString);
    return dt.toLocaleString(undefined, {
      year: "numeric",
      month: "short",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  }

  function updateSummaryStats() {
    const all = state.reports;
    const potholes = all.filter((r) => r.damage_type === "pothole").length;
    const cracks = all.filter((r) => r.damage_type === "crack").length;
    const high = all.filter((r) => r.severity === "severe").length;
    const moderate = all.filter((r) => r.severity === "moderate").length;
    const low = all.filter((r) => r.severity === "minor").length;

    el.statTotal.textContent = String(all.length);
    el.statClasses.textContent = `${potholes} / ${cracks}`;
    el.statHigh.textContent = String(high);
    el.statModerate.textContent = String(moderate);
    el.statLow.textContent = String(low);
  }

  function getFilteredAndSorted() {
    const query = state.search.trim().toLowerCase();
    const filtered = state.reports.filter((r) => {
      if (state.severity !== "all" && r.severity !== state.severity) return false;
      if (state.damageType !== "all" && r.damage_type !== state.damageType) return false;
      if (query) {
        const haystack = [
          `#${r.id}`,
          r.id,
          r.damage_type,
          r.severity,
          SEVERITY_LABEL[r.severity] || "",
          r.lat != null ? Number(r.lat).toFixed(6) : "",
          r.lng != null ? Number(r.lng).toFixed(6) : "",
          r.source || "",
        ]
          .join(" ")
          .toLowerCase();
        if (!haystack.includes(query)) return false;
      }
      return true;
    });

    return filtered.sort((a, b) => {
      if (state.sortBy === "severity") {
        const diff = (SEVERITY_RANK[b.severity] || 0) - (SEVERITY_RANK[a.severity] || 0);
        if (diff !== 0) return diff;
      } else if (state.sortBy === "confidence") {
        const diff = Number(b.confidence || 0) - Number(a.confidence || 0);
        if (diff !== 0) return diff;
      }
      const tb = new Date(b.timestamp).getTime() || 0;
      const ta = new Date(a.timestamp).getTime() || 0;
      if (tb !== ta) return tb - ta;
      return Number(b.id || 0) - Number(a.id || 0);
    });
  }

  function renderCards() {
    const items = getFilteredAndSorted();
    if (items.length === 0) {
      el.grid.innerHTML = `
        <div class="empty-state" style="grid-column: 1 / -1">
          <h4>No matching saved reports</h4>
          <p>Capture defects via Live Camera Scanner or save an upload from Image Upload Tester.</p>
        </div>
      `;
      return;
    }

    el.grid.innerHTML = items
      .map((r) => {
        const hasCoords = r.lat != null && r.lng != null;
        const latStr = hasCoords ? Number(r.lat).toFixed(6) : null;
        const lngStr = hasCoords ? Number(r.lng).toFixed(6) : null;
        const coordsLabel = hasCoords ? `${latStr}, ${lngStr}` : "GPS unavailable";
        const gmapsUrl = hasCoords ? `https://www.google.com/maps?q=${latStr},${lngStr}` : "";

        const sev = r.severity || "minor";
        const sevLabel = SEVERITY_LABEL[sev] || sev;
        const detCount = Number(
          r.detection_count || (Number(r.pothole_count || 0) + Number(r.crack_count || 0)) || 1
        );
        const dets = Array.isArray(r.detections) ? r.detections : [];
        const detBreakdown = dets.length
          ? dets
              .slice(0, 6)
              .map(
                (d) =>
                  `<span class="badge ${escapeHtml(d.class_name)}">${escapeHtml(d.class_name)} ${(Number(d.confidence || 0) * 100).toFixed(0)}%</span>`
              )
              .join("")
          : `<span class="badge ${escapeHtml(r.damage_type)}">${escapeHtml(r.damage_type)} ${(Number(r.confidence || 0) * 100).toFixed(1)}%</span>`;

        const blur = r.privacy_blur || {};
        const blurMeta =
          blur.faces_blurred || blur.plates_blurred
            ? `Blur: ${Number(blur.faces_blurred || 0)}F / ${Number(blur.plates_blurred || 0)}P`
            : "";
        const sourceText = r.source ? `Source: ${escapeHtml(r.source)}` : "";

        return `
          <article class="report-card" data-report-id="${escapeHtml(r.id)}">
            <button
              type="button"
              class="report-img-btn"
              data-lightbox-src="${escapeHtml(r.image_url)}"
              data-lightbox-title="Report #${escapeHtml(r.id)} — ${escapeHtml(r.damage_type)}"
              aria-label="Preview snapshot for Report #${escapeHtml(r.id)}"
            >
              <img class="report-card-img" src="${escapeHtml(r.image_url)}" alt="Snapshot for report #${escapeHtml(r.id)}" loading="lazy" />
            </button>

            <div class="report-card-body">
              <div class="report-card-top">
                <strong class="mono">Report #${escapeHtml(r.id)}</strong>
                <span class="badge ${escapeHtml(sev)}">${escapeHtml(sevLabel)}</span>
              </div>

              <div class="report-timestamp mono">${escapeHtml(formatTimestamp(r.timestamp))}</div>

              <div class="report-det-chips">
                ${detBreakdown}
              </div>

              <div class="report-metrics mono">
                <span>Primary Conf: <strong>${(Number(r.confidence || 0) * 100).toFixed(1)}%</strong></span>
                <span>Coverage: <strong>${Number(r.area_pct || 0).toFixed(2)}%</strong></span>
                <span>Detections: <strong>${detCount}</strong></span>
                <span>Counts: <strong>${Number(r.pothole_count || 0)}P / ${Number(r.crack_count || 0)}C</strong></span>
              </div>

              ${
                sourceText || blurMeta
                  ? `<div class="report-submeta mono">${[sourceText, escapeHtml(blurMeta)].filter(Boolean).join(" &middot; ")}</div>`
                  : ""
              }

              <div class="report-gps mono">${escapeHtml(coordsLabel)}</div>

              <div class="report-card-actions">
                ${
                  hasCoords
                    ? `<a href="${escapeHtml(gmapsUrl)}" target="_blank" rel="noopener noreferrer" class="btn">Google Maps</a>`
                    : `<span class="btn disabled-btn" aria-disabled="true">No GPS</span>`
                }
                <a href="/?report_id=${escapeHtml(r.id)}" class="btn btn-accent active">Show on Map</a>
                <button type="button" class="btn btn-danger delete-report-btn" data-delete-id="${escapeHtml(r.id)}">
                  Delete
                </button>
              </div>
            </div>
          </article>
        `;
      })
      .join("");
  }

  async function loadReports() {
    try {
      const resp = await fetch("/reports");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      state.reports = Array.isArray(data.reports) ? data.reports : [];
      updateSummaryStats();
      renderCards();
    } catch {
      el.grid.innerHTML = `<div class="error-banner">Failed to load saved reports.</div>`;
    }
  }

  async function handleDeleteReport(reportId) {
    const ok = window.confirm(`Delete Report #${reportId} permanently?`);
    if (!ok) return;
    try {
      const resp = await fetch(`/reports/${reportId}`, { method: "DELETE" });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${resp.status}`);
      }
      state.reports = state.reports.filter((r) => r.id !== reportId);
      updateSummaryStats();
      renderCards();
    } catch (err) {
      window.alert(err.message || "Could not delete report.");
    }
  }

  function triggerDownload(filename, content, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  function exportCsv() {
    const rowsData = getFilteredAndSorted();
    const headers = [
      "id",
      "damage_type",
      "severity",
      "confidence",
      "area_pct",
      "detection_count",
      "pothole_count",
      "crack_count",
      "lat",
      "lng",
      "source",
      "timestamp",
      "image_url",
    ];
    const csvCell = (val) => {
      const s = val === null || val === undefined ? "" : String(val);
      return `"${s.replaceAll('"', '""')}"`;
    };
    const rows = rowsData.map((r) => headers.map((h) => csvCell(r[h])).join(","));
    triggerDownload(
      "road_damage_reports.csv",
      [headers.join(","), ...rows].join("\n"),
      "text/csv;charset=utf-8;"
    );
  }

  function exportJson() {
    triggerDownload(
      "road_damage_reports.json",
      JSON.stringify(getFilteredAndSorted(), null, 2),
      "application/json"
    );
  }

  function openLightbox(src, title) {
    el.lightboxImg.src = src;
    el.lightboxTitle.textContent = title || "Snapshot Preview";
    el.lightboxModal.classList.remove("hidden");
  }

  function closeLightbox() {
    el.lightboxModal.classList.add("hidden");
    el.lightboxImg.removeAttribute("src");
  }

  // Event Listeners
  el.searchInput.addEventListener("input", () => {
    state.search = el.searchInput.value;
    renderCards();
  });
  el.severitySelect.addEventListener("change", () => {
    state.severity = el.severitySelect.value;
    renderCards();
  });
  el.typeSelect.addEventListener("change", () => {
    state.damageType = el.typeSelect.value;
    renderCards();
  });
  el.sortSelect.addEventListener("change", () => {
    state.sortBy = el.sortSelect.value;
    renderCards();
  });

  el.exportCsvBtn.addEventListener("click", exportCsv);
  el.exportJsonBtn.addEventListener("click", exportJson);

  el.grid.addEventListener("click", (evt) => {
    const imgBtn = evt.target.closest("[data-lightbox-src]");
    if (imgBtn) {
      openLightbox(imgBtn.dataset.lightboxSrc, imgBtn.dataset.lightboxTitle);
      return;
    }
    const delBtn = evt.target.closest("[data-delete-id]");
    if (delBtn) {
      handleDeleteReport(Number(delBtn.dataset.deleteId));
    }
  });

  el.lightboxBackdrop.addEventListener("click", closeLightbox);
  el.lightboxCloseBtn.addEventListener("click", closeLightbox);
  document.addEventListener("keydown", (evt) => {
    if (evt.key === "Escape" && !el.lightboxModal.classList.contains("hidden")) {
      closeLightbox();
    }
  });

  loadReports();
})();
