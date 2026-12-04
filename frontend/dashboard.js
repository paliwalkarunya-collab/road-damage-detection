/* RoadGuard CV — Live Map Dashboard, WebSocket Sync & Image Upload Tester */

(() => {
  "use strict";

  const DEFAULT_CENTER = [21.1458, 79.0882];
  const DEFAULT_ZOOM = 14;
  const EARTH_RADIUS_M = 6371000;
  const MAX_SEGMENT_METERS = 150;

  const SEVERITY_COLORS = {
    minor: "#EAB308",
    moderate: "#D97706",
    severe: "#D9381E",
    none: "#6B6860",
  };

  const SEVERITY_RANK = {
    none: 0,
    minor: 1,
    moderate: 2,
    severe: 3,
  };

  const state = {
    reports: [],
    activeFilter: "all",
    roadHealthEnabled: true,
    pickingMapCoords: false,
    pickerMarker: null,
    selectedFile: null,
    originalObjectUrl: null,
    annotatedDataUrl: null,
    showingAnnotated: true,
    ws: null,
    wsReconnectAttempt: 0,
    wsPingTimer: null,
    markersById: new Map(),
  };

  // DOM References
  const el = {
    apiHealthDot: document.getElementById("api-health-dot"),
    apiHealthText: document.getElementById("api-health-text"),
    wsStatusDot: document.getElementById("ws-status-dot"),
    wsStatusText: document.getElementById("ws-status-text"),
    benchOverall: document.getElementById("bench-overall"),
    benchPothole: document.getElementById("bench-pothole"),
    benchCrack: document.getElementById("bench-crack"),
    benchFps: document.getElementById("bench-fps"),
    mapPinCount: document.getElementById("map-pin-count"),
    kpiTotal: document.getElementById("kpi-total"),
    kpiPotholes: document.getElementById("kpi-potholes"),
    kpiCracks: document.getElementById("kpi-cracks"),
    kpiSevere: document.getElementById("kpi-severe"),
    toggleRoadHealthBtn: document.getElementById("toggle-road-health-btn"),
    fitBoundsBtn: document.getElementById("fit-bounds-btn"),
    exportCsvBtn: document.getElementById("export-csv-btn"),
    exportJsonBtn: document.getElementById("export-json-btn"),
    clearReportsBtn: document.getElementById("clear-reports-btn"),
    mapPickBanner: document.getElementById("map-pick-banner"),
    feedList: document.getElementById("feed-list"),
    uploadDropzone: document.getElementById("upload-dropzone"),
    dropzoneLabel: document.getElementById("dropzone-label"),
    imageFileInput: document.getElementById("image-file-input"),
    confSlider: document.getElementById("conf-slider"),
    confValue: document.getElementById("conf-value"),
    predictLat: document.getElementById("predict-lat"),
    predictLng: document.getElementById("predict-lng"),
    useGpsBtn: document.getElementById("use-gps-btn"),
    pickMapBtn: document.getElementById("pick-map-btn"),
    pickedCoordsHint: document.getElementById("picked-coords-hint"),
    saveReportCheckbox: document.getElementById("save-report-checkbox"),
    runPredictBtn: document.getElementById("run-predict-btn"),
    predictSaveStatus: document.getElementById("predict-save-status"),
    predictError: document.getElementById("predict-error"),
    predictSkeleton: document.getElementById("predict-skeleton"),
    predictResult: document.getElementById("predict-result"),
    predictSeverityBadge: document.getElementById("predict-severity-badge"),
    viewAnnotatedBtn: document.getElementById("view-annotated-btn"),
    viewOriginalBtn: document.getElementById("view-original-btn"),
    predictPreviewImg: document.getElementById("predict-preview-img"),
    resAreaPct: document.getElementById("res-area-pct"),
    resLatencyMs: document.getElementById("res-latency-ms"),
    resPotholes: document.getElementById("res-potholes"),
    resCracks: document.getElementById("res-cracks"),
    predictDetectionsList: document.getElementById("predict-detections-list"),
  };

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function haversineMeters(lat1, lng1, lat2, lng2) {
    const toRad = (deg) => (deg * Math.PI) / 180;
    const phi1 = toRad(lat1);
    const phi2 = toRad(lat2);
    const dPhi = toRad(lat2 - lat1);
    const dLambda = toRad(lng2 - lng1);
    const a =
      Math.sin(dPhi / 2) ** 2 +
      Math.cos(phi1) * Math.cos(phi2) * Math.sin(dLambda / 2) ** 2;
    return EARTH_RADIUS_M * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(Math.max(0, 1 - a)));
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

  function severityColor(sev) {
    return SEVERITY_COLORS[sev] || SEVERITY_COLORS.none;
  }

  function worseSeverity(a, b) {
    return (SEVERITY_RANK[a] || 0) >= (SEVERITY_RANK[b] || 0) ? a : b;
  }

  // Initialize Leaflet 1.9.4 Map
  const map = L.map("damage-map", {
    center: DEFAULT_CENTER,
    zoom: DEFAULT_ZOOM,
    zoomControl: true,
  });

  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: "&copy; OpenStreetMap contributors",
  }).addTo(map);

  const markersLayer = L.layerGroup().addTo(map);
  const roadHealthLayer = L.layerGroup().addTo(map);

  function setPickerMarker(lat, lng) {
    if (state.pickerMarker) {
      map.removeLayer(state.pickerMarker);
      state.pickerMarker = null;
    }
    if (Number.isFinite(lat) && Number.isFinite(lng)) {
      state.pickerMarker = L.circleMarker([lat, lng], {
        radius: 9,
        color: "#D9381E",
        weight: 2.5,
        dashArray: "4 3",
        fillColor: "#111315",
        fillOpacity: 0.22,
      })
        .bindTooltip(`Selected Pin: ${lat.toFixed(5)}, ${lng.toFixed(5)}`)
        .addTo(map);
      el.pickedCoordsHint.textContent = `Selected: ${lat.toFixed(6)}, ${lng.toFixed(6)}`;
      el.pickedCoordsHint.classList.remove("hidden");
    } else {
      el.pickedCoordsHint.classList.add("hidden");
      el.pickedCoordsHint.textContent = "";
    }
  }

  function focusReportOnMap(reportId) {
    if (!Number.isFinite(reportId)) return;
    const report = state.reports.find((r) => r.id === reportId);
    const marker = state.markersById.get(reportId);
    if (report && marker && report.lat != null && report.lng != null) {
      map.setView([report.lat, report.lng], Math.max(map.getZoom(), 17), { animate: true });
      marker.openPopup();
    }
  }

  map.on("click", (evt) => {
    if (!state.pickingMapCoords) return;
    const lat = Number(evt.latlng.lat.toFixed(6));
    const lng = Number(evt.latlng.lng.toFixed(6));
    el.predictLat.value = lat.toFixed(6);
    el.predictLng.value = lng.toFixed(6);
    setPickerMarker(lat, lng);
    setPickMapMode(false);
  });

  function setPickMapMode(enabled) {
    state.pickingMapCoords = enabled;
    el.mapPickBanner.classList.toggle("hidden", !enabled);
    el.pickMapBtn.classList.toggle("active", enabled);
    el.pickMapBtn.textContent = enabled ? "Click Map..." : "Pick on Map";
  }

  function buildPopupHtml(report) {
    const latStr = report.lat != null ? Number(report.lat).toFixed(6) : "N/A";
    const lngStr = report.lng != null ? Number(report.lng).toFixed(6) : "N/A";
    const confPct = `${(Number(report.confidence || 0) * 100).toFixed(1)}%`;
    const areaStr = `${Number(report.area_pct || 0).toFixed(2)}%`;
    const sev = escapeHtml(report.severity || "minor");
    const dmg = escapeHtml(report.damage_type || "unknown");
    const imgUrl = escapeHtml(report.image_url || "");
    const tsFormatted = escapeHtml(formatTimestamp(report.timestamp));

    return `
      <div class="popup-card">
        <img class="popup-photo" src="${imgUrl}" alt="Masked ${dmg} snapshot" loading="lazy" />
        <div class="popup-row">
          <span class="badge ${dmg}">${dmg}</span>
          <span class="badge ${sev}">${sev}</span>
        </div>
        <div class="popup-kv">
          <div>Confidence: <strong class="mono">${confPct}</strong> &middot; Area: <strong class="mono">${areaStr}</strong></div>
          <div>Time: <span class="mono">${tsFormatted}</span></div>
          <div>GPS: <span class="mono">${latStr}, ${lngStr}</span></div>
        </div>
      </div>
    `;
  }

  function renderMapLayers() {
    markersLayer.clearLayers();
    roadHealthLayer.clearLayers();
    state.markersById.clear();

    const geoReports = state.reports.filter(
      (r) => r.lat !== null && r.lat !== undefined && r.lng !== null && r.lng !== undefined
    );

    for (const report of geoReports) {
      const marker = L.circleMarker([report.lat, report.lng], {
        radius: 8,
        color: "#111315",
        weight: 2,
        fillColor: severityColor(report.severity),
        fillOpacity: 0.92,
      });
      marker.bindPopup(buildPopupHtml(report), { maxWidth: 270 });
      marker.addTo(markersLayer);
      state.markersById.set(report.id, marker);
    }

    // Road Health Segment Polylines (chronological sequential reports < 150m apart)
    const chronological = [...geoReports].sort((a, b) => {
      const ta = new Date(a.timestamp).getTime() || 0;
      const tb = new Date(b.timestamp).getTime() || 0;
      if (ta !== tb) return ta - tb;
      return (a.id || 0) - (b.id || 0);
    });

    for (let i = 1; i < chronological.length; i += 1) {
      const prev = chronological[i - 1];
      const curr = chronological[i];
      const dist = haversineMeters(prev.lat, prev.lng, curr.lat, curr.lng);
      if (dist > 0 && dist < MAX_SEGMENT_METERS) {
        const segSev = worseSeverity(prev.severity, curr.severity);
        L.polyline(
          [
            [prev.lat, prev.lng],
            [curr.lat, curr.lng],
          ],
          {
            color: severityColor(segSev),
            weight: 5,
            opacity: 0.82,
            lineCap: "round",
          }
        ).addTo(roadHealthLayer);
      }
    }

    el.mapPinCount.textContent = `${geoReports.length} ${geoReports.length === 1 ? "pin" : "pins"}`;
  }

  function updateKpis() {
    const total = state.reports.length;
    const potholes = state.reports.filter((r) => r.damage_type === "pothole").length;
    const cracks = state.reports.filter((r) => r.damage_type === "crack").length;
    const severe = state.reports.filter((r) => r.severity === "severe").length;

    el.kpiTotal.textContent = String(total);
    el.kpiPotholes.textContent = String(potholes);
    el.kpiCracks.textContent = String(cracks);
    el.kpiSevere.textContent = String(severe);
  }

  function renderFeed(flashReportId = null) {
    const filtered = state.reports.filter((r) =>
      state.activeFilter === "all" ? true : r.damage_type === state.activeFilter
    );

    if (filtered.length === 0) {
      el.feedList.innerHTML = `
        <div class="empty-state">
          <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
            <path d="M12 21s-6-5.686-6-10a6 6 0 1112 0c0 4.314-6 10-6 10z" />
            <circle cx="12" cy="11" r="2.5" />
          </svg>
          <h4>No matching defect reports</h4>
          <p>Use Live Camera Scanner or Image Upload Tester to inspect road damage.</p>
        </div>
      `;
      return;
    }

    el.feedList.innerHTML = filtered
      .map((r) => {
        const flashCls = flashReportId === r.id ? "flash-arrival" : "";
        const latStr = r.lat != null ? Number(r.lat).toFixed(5) : "No GPS";
        const lngStr = r.lng != null ? Number(r.lng).toFixed(5) : "";
        const coordText = r.lat != null ? `${latStr}, ${lngStr}` : "GPS unavailable";
        return `
          <article class="feed-item ${flashCls}" data-report-id="${escapeHtml(r.id)}">
            <img class="feed-thumb" src="${escapeHtml(r.image_url)}" alt="${escapeHtml(r.damage_type)} thumbnail" loading="lazy" />
            <div>
              <div class="feed-meta-top">
                <span class="feed-type">${escapeHtml(r.damage_type)} #${escapeHtml(r.id)}</span>
                <span class="badge ${escapeHtml(r.severity)}">${escapeHtml(r.severity)}</span>
              </div>
              <div class="feed-details mono">
                <span>${(Number(r.confidence || 0) * 100).toFixed(1)}% conf</span>
                <span>${Number(r.area_pct || 0).toFixed(2)}% area</span>
              </div>
              <div class="feed-coords mono">${escapeHtml(coordText)} &middot; ${escapeHtml(formatTimestamp(r.timestamp))}</div>
            </div>
          </article>
        `;
      })
      .join("");
  }

  function renderAll(flashReportId = null) {
    updateKpis();
    renderMapLayers();
    renderFeed(flashReportId);
  }

  function fitMapToPins() {
    const coords = state.reports
      .filter((r) => r.lat != null && r.lng != null)
      .map((r) => [r.lat, r.lng]);
    if (coords.length === 0) {
      map.setView(DEFAULT_CENTER, DEFAULT_ZOOM);
      return;
    }
    if (coords.length === 1) {
      map.setView(coords[0], 17);
      return;
    }
    map.fitBounds(L.latLngBounds(coords), { padding: [36, 36], maxZoom: 18 });
  }

  async function fetchHealthAndMetrics() {
    try {
      const resp = await fetch("/health");
      const data = await resp.json();
      if (resp.ok && data.status === "ok") {
        el.apiHealthDot.className = "status-dot ok";
        const backendTag = data.models?.live_backend === "onnx" ? "ONNX 416" : "PyTorch";
        el.apiHealthText.textContent = `API: Ready (${backendTag})`;
      } else {
        el.apiHealthDot.className = "status-dot err";
        el.apiHealthText.textContent = "API: Weights Missing";
      }
    } catch {
      el.apiHealthDot.className = "status-dot err";
      el.apiHealthText.textContent = "API: Offline";
    }

    try {
      const mResp = await fetch("/metrics");
      if (!mResp.ok) return;
      const m = await mResp.json();
      const overall50 = m.overall?.mask_map50;
      const pothole50 = m.per_class?.pothole?.mask_map50;
      const crack50 = m.per_class?.crack?.mask_map50;
      const gpuFps = m.inference_fps;
      const cpuFps = m.onnx_cpu_benchmark?.fps;

      if (overall50 != null) el.benchOverall.textContent = `${(overall50 * 100).toFixed(1)}%`;
      if (pothole50 != null) el.benchPothole.textContent = `${(pothole50 * 100).toFixed(1)}%`;
      if (crack50 != null) el.benchCrack.textContent = `${(crack50 * 100).toFixed(1)}%`;
      if (gpuFps != null) {
        const cpuStr = cpuFps != null ? ` / ${Number(cpuFps).toFixed(1)} FPS CPU ONNX` : "";
        el.benchFps.textContent = `${Number(gpuFps).toFixed(1)} FPS GPU${cpuStr}`;
      }
    } catch {
      // Retain default verified values in DOM
    }
  }

  async function hydrateReports(autoFit = false) {
    try {
      const resp = await fetch("/reports");
      if (!resp.ok) return;
      const data = await resp.json();
      state.reports = Array.isArray(data.reports) ? data.reports : [];
      renderAll();
      const requestedId = Number(new URLSearchParams(window.location.search).get("report_id"));
      if (requestedId) {
        focusReportOnMap(requestedId);
      } else if (autoFit && state.reports.some((r) => r.lat != null && r.lng != null)) {
        fitMapToPins();
      }
    } catch {
      // Will retry on WS reconnect
    }
  }

  function setWsBadge(connected, label) {
    el.wsStatusDot.className = connected ? "status-dot ok pulse" : "status-dot warn";
    el.wsStatusText.textContent = label;
  }

  function connectDashboardWs() {
    if (state.ws) {
      state.ws.onclose = null;
      state.ws.close();
      state.ws = null;
    }
    clearInterval(state.wsPingTimer);

    const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${wsProto}//${window.location.host}/ws/dashboard`;
    const ws = new WebSocket(wsUrl);
    state.ws = ws;

    ws.onopen = () => {
      state.wsReconnectAttempt = 0;
      setWsBadge(true, "Dashboard WS: Connected");
      hydrateReports(false);
      state.wsPingTimer = setInterval(() => {
        if (ws.readyState === WebSocket.OPEN) {
          ws.send("ping");
        }
      }, 25000);
    };

    ws.onmessage = (evt) => {
      if (evt.data === "pong") return;
      try {
        const msg = JSON.parse(evt.data);
        if (msg.event === "new_report" && msg.report) {
          const incoming = msg.report;
          const exists = state.reports.some((r) => r.id === incoming.id);
          if (!exists) {
            state.reports.unshift(incoming);
            renderAll(incoming.id);
            const marker = state.markersById.get(incoming.id);
            if (marker) {
              map.panTo([incoming.lat, incoming.lng], { animate: true });
            }
          }
        } else if (msg.event === "report_deleted" && msg.report_id != null) {
          const deletedId = Number(msg.report_id);
          state.reports = state.reports.filter((r) => r.id !== deletedId);
          renderAll();
        } else if (msg.event === "reports_cleared") {
          state.reports = [];
          renderAll();
        }
      } catch {
        // Ignore malformed messages
      }
    };

    ws.onclose = () => {
      clearInterval(state.wsPingTimer);
      setWsBadge(false, "Dashboard WS: Reconnecting");
      const delayMs = Math.min(15000, 1000 * 2 ** state.wsReconnectAttempt);
      state.wsReconnectAttempt += 1;
      setTimeout(connectDashboardWs, delayMs);
    };

    ws.onerror = () => {
      ws.close();
    };
  }

  // Export CSV / JSON & Clear Reports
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
    const headers = [
      "id",
      "damage_type",
      "severity",
      "confidence",
      "area_pct",
      "pothole_count",
      "crack_count",
      "lat",
      "lng",
      "timestamp",
      "image_url",
    ];
    const csvCell = (val) => {
      const s = val === null || val === undefined ? "" : String(val);
      return `"${s.replaceAll('"', '""')}"`;
    };
    const rows = state.reports.map((r) => headers.map((h) => csvCell(r[h])).join(","));
    triggerDownload(
      "road_damage_reports.csv",
      [headers.join(","), ...rows].join("\n"),
      "text/csv;charset=utf-8;"
    );
  }

  function exportJson() {
    triggerDownload(
      "road_damage_reports.json",
      JSON.stringify(state.reports, null, 2),
      "application/json"
    );
  }

  async function clearReports() {
    const ok = window.confirm(
      "Clear all saved road damage reports and snapshots? Run this before starting a fresh 500m road walk."
    );
    if (!ok) return;
    try {
      const resp = await fetch("/reports", { method: "DELETE" });
      if (!resp.ok) throw new Error("Failed to clear reports.");
      state.reports = [];
      renderAll();
    } catch (err) {
      window.alert(err.message || "Unable to clear reports.");
    }
  }

  // Image Upload Tester
  function handleFileSelected(file) {
    if (!file) return;
    state.selectedFile = file;
    if (state.originalObjectUrl) {
      URL.revokeObjectURL(state.originalObjectUrl);
    }
    state.originalObjectUrl = URL.createObjectURL(file);
    el.dropzoneLabel.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
    el.runPredictBtn.disabled = false;
    el.predictError.classList.add("hidden");
  }

  function updatePreviewImageToggle(showAnnotated) {
    state.showingAnnotated = showAnnotated;
    el.viewAnnotatedBtn.classList.toggle("active", showAnnotated);
    el.viewOriginalBtn.classList.toggle("active", !showAnnotated);
    if (showAnnotated && state.annotatedDataUrl) {
      el.predictPreviewImg.src = state.annotatedDataUrl;
    } else if (state.originalObjectUrl) {
      el.predictPreviewImg.src = state.originalObjectUrl;
    }
  }

  async function runImagePrediction() {
    if (!state.selectedFile) return;
    el.predictError.classList.add("hidden");
    el.predictSaveStatus.classList.add("hidden");
    el.predictSaveStatus.classList.remove("warn");
    el.predictSaveStatus.innerHTML = "";
    el.predictResult.classList.add("hidden");
    el.predictSkeleton.classList.remove("hidden");
    el.runPredictBtn.disabled = true;

    try {
      const wantSave = Boolean(el.saveReportCheckbox?.checked);
      const latRaw = el.predictLat.value.trim();
      const lngRaw = el.predictLng.value.trim();
      const params = new URLSearchParams({ conf: el.confSlider.value });
      if (latRaw !== "") params.set("lat", latRaw);
      if (lngRaw !== "") params.set("lon", lngRaw);
      if (wantSave) {
        params.set("save_report", "true");
        params.set("bypass_dedup", "true");
      }

      const formData = new FormData();
      formData.append("file", state.selectedFile);

      const resp = await fetch(`/predict?${params.toString()}`, {
        method: "POST",
        body: formData,
      });
      const rawText = await resp.text();
      let data = null;
      try {
        data = rawText ? JSON.parse(rawText) : null;
      } catch {
        data = null;
      }
      if (!resp.ok) {
        const fallbackMsg = rawText ? rawText.slice(0, 180) : `HTTP ${resp.status}`;
        throw new Error(data?.detail || `Prediction failed (HTTP ${resp.status}): ${fallbackMsg}`);
      }
      if (!data) {
        throw new Error("Prediction failed: server returned an empty response.");
      }

      const sev = data.severity || "none";
      el.predictSeverityBadge.className = `badge ${sev}`;
      el.predictSeverityBadge.textContent = `Severity: ${sev}`;

      el.resAreaPct.textContent = `${Number(data.summary?.total_damage_pct || 0).toFixed(2)}%`;
      el.resLatencyMs.textContent = `${Number(data.summary?.inference_ms || 0).toFixed(1)} ms`;
      el.resPotholes.textContent = String(data.summary?.pothole_count || 0);
      el.resCracks.textContent = String(data.summary?.crack_count || 0);

      state.annotatedDataUrl = `data:image/jpeg;base64,${data.annotated_image_base64}`;
      updatePreviewImageToggle(true);

      const dets = Array.isArray(data.detections) ? data.detections : [];
      if (dets.length === 0) {
        el.predictDetectionsList.innerHTML = `<div class="det-row"><span>No road damage detected above confidence ${escapeHtml(el.confSlider.value)}</span></div>`;
      } else {
        el.predictDetectionsList.innerHTML = dets
          .map(
            (d, i) => `
            <div class="det-row">
              <div>
                <span class="badge ${escapeHtml(d.class_name)}">${escapeHtml(d.class_name)}</span>
                <span class="mono" style="margin-left: 6px; color: var(--text-muted)">#${i + 1}</span>
              </div>
              <div class="mono">
                ${(Number(d.confidence) * 100).toFixed(1)}% &middot; ${Number(d.area_pct).toFixed(2)}% area
              </div>
            </div>
          `
          )
          .join("");
      }

      const saved = data.saved_report || data.report;
      if (wantSave && saved) {
        if (!state.reports.some((r) => r.id === saved.id)) {
          state.reports.unshift(saved);
        }
        renderAll(saved.id);
        setPickerMarker(NaN, NaN);
        focusReportOnMap(saved.id);
        el.predictSaveStatus.innerHTML = `
          <span>Saved as <strong>Report #${escapeHtml(saved.id)}</strong></span>
          <a href="/reports-view" class="save-status-link">View All Reports &rarr;</a>
        `;
        el.predictSaveStatus.classList.remove("hidden");
      } else if (wantSave && dets.length === 0) {
        el.predictSaveStatus.classList.add("warn");
        el.predictSaveStatus.textContent = "No damage detected — report was not saved.";
        el.predictSaveStatus.classList.remove("hidden");
      }

      el.predictResult.classList.remove("hidden");
    } catch (err) {
      el.predictError.textContent = err.message || "Prediction request failed.";
      el.predictError.classList.remove("hidden");
    } finally {
      el.predictSkeleton.classList.add("hidden");
      el.runPredictBtn.disabled = false;
    }
  }

  // Event Wiring
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => {
        const active = b.dataset.tab === target;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", active ? "true" : "false");
      });
      document.getElementById("tab-feed").classList.toggle("active", target === "feed");
      document.getElementById("tab-tester").classList.toggle("active", target === "tester");
    });
  });

  document.querySelectorAll(".filter-pill[data-filter]").forEach((pill) => {
    pill.addEventListener("click", () => {
      state.activeFilter = pill.dataset.filter;
      document.querySelectorAll(".filter-pill[data-filter]").forEach((p) => {
        p.classList.toggle("active", p.dataset.filter === state.activeFilter);
      });
      renderFeed();
    });
  });

  el.feedList.addEventListener("click", (evt) => {
    const item = evt.target.closest(".feed-item[data-report-id]");
    if (!item) return;
    focusReportOnMap(Number(item.dataset.reportId));
  });

  el.toggleRoadHealthBtn.addEventListener("click", () => {
    state.roadHealthEnabled = !state.roadHealthEnabled;
    el.toggleRoadHealthBtn.classList.toggle("active", state.roadHealthEnabled);
    el.toggleRoadHealthBtn.textContent = state.roadHealthEnabled
      ? "Road Health: ON"
      : "Road Health: OFF";
    if (state.roadHealthEnabled) {
      roadHealthLayer.addTo(map);
    } else {
      map.removeLayer(roadHealthLayer);
    }
  });

  el.fitBoundsBtn.addEventListener("click", fitMapToPins);
  el.exportCsvBtn.addEventListener("click", exportCsv);
  el.exportJsonBtn.addEventListener("click", exportJson);
  el.clearReportsBtn.addEventListener("click", clearReports);

  el.confSlider.addEventListener("input", () => {
    el.confValue.textContent = Number(el.confSlider.value).toFixed(2);
  });

  el.uploadDropzone.addEventListener("click", () => el.imageFileInput.click());
  el.uploadDropzone.addEventListener("keydown", (evt) => {
    if (evt.key === "Enter" || evt.key === " ") {
      evt.preventDefault();
      el.imageFileInput.click();
    }
  });
  el.imageFileInput.addEventListener("change", (evt) => {
    handleFileSelected(evt.target.files?.[0]);
  });

  el.uploadDropzone.addEventListener("dragover", (evt) => {
    evt.preventDefault();
    el.uploadDropzone.classList.add("drag-over");
  });
  el.uploadDropzone.addEventListener("dragleave", () => {
    el.uploadDropzone.classList.remove("drag-over");
  });
  el.uploadDropzone.addEventListener("drop", (evt) => {
    evt.preventDefault();
    el.uploadDropzone.classList.remove("drag-over");
    handleFileSelected(evt.dataTransfer?.files?.[0]);
  });

  el.useGpsBtn.addEventListener("click", () => {
    if (!navigator.geolocation) {
      el.predictError.textContent = "Geolocation is not supported by this browser.";
      el.predictError.classList.remove("hidden");
      return;
    }
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        const lat = Number(pos.coords.latitude.toFixed(6));
        const lng = Number(pos.coords.longitude.toFixed(6));
        el.predictLat.value = lat.toFixed(6);
        el.predictLng.value = lng.toFixed(6);
        setPickerMarker(lat, lng);
        map.panTo([lat, lng], { animate: true });
      },
      (err) => {
        el.predictError.textContent = `GPS lookup failed: ${err.message}`;
        el.predictError.classList.remove("hidden");
      },
      { enableHighAccuracy: true, timeout: 8000 }
    );
  });

  el.pickMapBtn.addEventListener("click", () => {
    setPickMapMode(!state.pickingMapCoords);
  });

  function syncManualPickerCoords() {
    const lat = Number.parseFloat(el.predictLat.value.trim());
    const lng = Number.parseFloat(el.predictLng.value.trim());
    if (Number.isFinite(lat) && Number.isFinite(lng) && lat >= -90 && lat <= 90 && lng >= -180 && lng <= 180) {
      setPickerMarker(lat, lng);
    } else {
      setPickerMarker(NaN, NaN);
    }
  }
  el.predictLat.addEventListener("input", syncManualPickerCoords);
  el.predictLng.addEventListener("input", syncManualPickerCoords);

  el.runPredictBtn.addEventListener("click", runImagePrediction);
  el.viewAnnotatedBtn.addEventListener("click", () => updatePreviewImageToggle(true));
  el.viewOriginalBtn.addEventListener("click", () => updatePreviewImageToggle(false));

  // Initial Load
  fetchHealthAndMetrics();
  hydrateReports(true);
  connectDashboardWs();
})();
