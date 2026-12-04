/* RoadGuard CV — Live Rear Camera Scanner (>= 5 FPS WebSocket + IndexedDB Offline Mode) */

(() => {
  "use strict";

  const OFFLINE_DB_NAME = "roadguard_offline_db";
  const OFFLINE_DB_VERSION = 1;
  const OFFLINE_STORE_NAME = "offline_reports";
  const MAX_OFFLINE_ITEMS = 50;
  const OFFLINE_CAPTURE_INTERVAL_MS = 5000;
  const OFFLINE_DEDUP_METERS = 10.0;
  const EARTH_RADIUS_M = 6371000;

  const CAPTURE_MAX_DIM = 416;
  const JPEG_QUALITY = 0.60;
  const OFFLINE_JPEG_QUALITY = 0.72;
  const INFLIGHT_TIMEOUT_MS = 4000;

  const CLASS_STYLES = {
    pothole: { fill: "rgba(239, 68, 68, 0.34)", stroke: "#ef4444", pill: "#ef4444" },
    crack: { fill: "rgba(34, 211, 238, 0.32)", stroke: "#22d3ee", pill: "#0891b2" },
  };

  const state = {
    isScanning: false,
    autoReport: true,
    conf: 0.30,
    inFlight: false,
    inFlightTimer: null,
    ws: null,
    wsFailed: false,
    wsReconnectAttempt: 0,
    wasOfflineScanNotified: false,
    wakeLock: null,
    stream: null,
    gpsWatchId: null,
    lat: null,
    lng: null,
    gpsAccuracy: null,
    frameTimestamps: [],
    lastReportToastAt: 0,
    lastDedupToastAt: 0,
    isFlushingQueue: false,
    offlineTimer: null,
    lastOfflineCoords: null,
    syncedHideTimer: null,
  };

  const el = {
    video: document.getElementById("camera-video"),
    canvas: document.getElementById("mask-canvas"),
    iframeBanner: document.getElementById("iframe-banner"),
    openNewTabLink: document.getElementById("open-new-tab-link"),
    errorNewTabLink: document.getElementById("error-new-tab-link"),
    safetyBanner: document.getElementById("safety-banner"),
    dismissSafetyBtn: document.getElementById("dismiss-safety-btn"),
    wsLiveDot: document.getElementById("ws-live-dot"),
    wsLiveText: document.getElementById("ws-live-text"),
    offlineQueueChip: document.getElementById("offline-queue-chip"),
    offlineQueueText: document.getElementById("offline-queue-text"),
    syncNowBtn: document.getElementById("sync-now-btn"),
    gpsChip: document.getElementById("gps-chip"),
    toastArea: document.getElementById("hud-toast-area"),
    cameraErrorOverlay: document.getElementById("camera-error-overlay"),
    cameraErrorMsg: document.getElementById("camera-error-msg"),
    retryCameraBtn: document.getElementById("retry-camera-btn"),
    hudFps: document.getElementById("hud-fps"),
    hudMs: document.getElementById("hud-ms"),
    hudPotholes: document.getElementById("hud-potholes"),
    hudCracks: document.getElementById("hud-cracks"),
    hudSeverity: document.getElementById("hud-severity"),
    scanToggleBtn: document.getElementById("scan-toggle-btn"),
    autoreportBtn: document.getElementById("autoreport-btn"),
    offlineSnapBtn: document.getElementById("offline-snap-btn"),
    liveConfSlider: document.getElementById("live-conf-slider"),
    liveConfVal: document.getElementById("live-conf-val"),
  };

  const ctx = el.canvas.getContext("2d");
  const offscreenCanvas = document.createElement("canvas");
  const offscreenCtx = offscreenCanvas.getContext("2d");

  function showToast(text, kind = "info") {
    const node = document.createElement("div");
    node.className = `hud-toast ${kind}`;
    node.textContent = text;
    el.toastArea.appendChild(node);
    while (el.toastArea.children.length > 3) {
      el.toastArea.firstChild.remove();
    }
    setTimeout(() => {
      node.remove();
    }, 2600);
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

  function isEmbeddedInIframe() {
    try {
      return window.self !== window.top;
    } catch {
      return true;
    }
  }

  function initIframeBanner() {
    if (!isEmbeddedInIframe()) return;
    const currentUrl = window.location.href;
    if (el.openNewTabLink) el.openNewTabLink.href = currentUrl;
    if (el.iframeBanner) el.iframeBanner.classList.remove("hidden");
    if (el.errorNewTabLink) {
      el.errorNewTabLink.href = currentUrl;
      el.errorNewTabLink.classList.remove("hidden");
    }
  }

  function hasLiveCameraStream() {
    return Boolean(
      state.stream &&
        state.stream.getVideoTracks().some((track) => track.readyState === "live")
    );
  }

  function isConnectingWs() {
    return (
      navigator.onLine &&
      !state.wsFailed &&
      state.ws !== null &&
      state.ws.readyState === WebSocket.CONNECTING
    );
  }

  function isOfflineMode() {
    if (!navigator.onLine) return true;
    if (state.ws && state.ws.readyState === WebSocket.OPEN) return false;
    if (state.ws && state.ws.readyState === WebSocket.CONNECTING && !state.wsFailed) {
      return false;
    }
    return state.wsFailed || !state.ws;
  }

  // Wake Lock Safeguard
  async function requestWakeLock() {
    if (!("wakeLock" in navigator) || state.wakeLock) return;
    try {
      state.wakeLock = await navigator.wakeLock.request("screen");
      state.wakeLock.addEventListener("release", () => {
        state.wakeLock = null;
      });
    } catch {
      // Ignore unsupported or battery-saver rejections cleanly
    }
  }

  async function releaseWakeLock() {
    if (!state.wakeLock) return;
    try {
      await state.wakeLock.release();
    } catch {
      // Ignore release errors
    } finally {
      state.wakeLock = null;
    }
  }

  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible" && state.isScanning) {
      requestWakeLock();
    }
  });

  // Pixel-aligned <canvas> projection for object-fit: cover
  function syncCanvasResolution() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = el.canvas.getBoundingClientRect();
    const targetW = Math.max(1, Math.round(rect.width * dpr));
    const targetH = Math.max(1, Math.round(rect.height * dpr));
    if (el.canvas.width !== targetW || el.canvas.height !== targetH) {
      el.canvas.width = targetW;
      el.canvas.height = targetH;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { cw: rect.width, ch: rect.height };
  }

  function computeCoverRect(cw, ch, vw, vh) {
    if (!vw || !vh) {
      return { offsetX: 0, offsetY: 0, renderedW: cw, renderedH: ch };
    }
    const scale = Math.max(cw / vw, ch / vh);
    const renderedW = vw * scale;
    const renderedH = vh * scale;
    const offsetX = (cw - renderedW) / 2;
    const offsetY = (ch - renderedH) / 2;
    return { offsetX, offsetY, renderedW, renderedH };
  }

  function clearMaskOverlay() {
    const { cw, ch } = syncCanvasResolution();
    ctx.clearRect(0, 0, cw, ch);
  }

  function drawPolygonOverlays(polygons) {
    const { cw, ch } = syncCanvasResolution();
    ctx.clearRect(0, 0, cw, ch);

    if (!Array.isArray(polygons) || polygons.length === 0) return;

    const vw = el.video.videoWidth || cw;
    const vh = el.video.videoHeight || ch;
    const { offsetX, offsetY, renderedW, renderedH } = computeCoverRect(cw, ch, vw, vh);

    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.font = '600 12px "JetBrains Mono", monospace';

    for (const poly of polygons) {
      const style = CLASS_STYLES[poly.class_name] || CLASS_STYLES.crack;
      const points = Array.isArray(poly.points) ? poly.points : [];

      if (points.length >= 3) {
        ctx.beginPath();
        points.forEach(([nx, ny], idx) => {
          const px = offsetX + nx * renderedW;
          const py = offsetY + ny * renderedH;
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.closePath();
        ctx.fillStyle = style.fill;
        ctx.fill();
        ctx.lineWidth = 2.2;
        ctx.strokeStyle = style.stroke;
        ctx.stroke();
      } else if (Array.isArray(poly.bbox_norm) && poly.bbox_norm.length === 4) {
        const [x1, y1, x2, y2] = poly.bbox_norm;
        const rx = offsetX + x1 * renderedW;
        const ry = offsetY + y1 * renderedH;
        const rw = (x2 - x1) * renderedW;
        const rh = (y2 - y1) * renderedH;
        ctx.fillStyle = style.fill;
        ctx.fillRect(rx, ry, rw, rh);
        ctx.lineWidth = 2.2;
        ctx.strokeStyle = style.stroke;
        ctx.strokeRect(rx, ry, rw, rh);
      }

      const anchorX = Array.isArray(poly.bbox_norm)
        ? offsetX + poly.bbox_norm[0] * renderedW
        : offsetX + (points[0]?.[0] || 0.05) * renderedW;
      const anchorY = Array.isArray(poly.bbox_norm)
        ? offsetY + poly.bbox_norm[1] * renderedH
        : offsetY + (points[0]?.[1] || 0.08) * renderedH;

      const label = `${poly.class_name} ${(Number(poly.confidence || 0) * 100).toFixed(0)}%`;
      const tw = ctx.measureText(label).width;
      const pillX = Math.max(6, Math.min(anchorX, cw - tw - 16));
      const pillY = Math.max(24, anchorY);

      ctx.fillStyle = style.pill;
      ctx.fillRect(pillX, pillY - 20, tw + 12, 20);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, pillX + 6, pillY - 6);
    }
  }

  function drawVideoToOffscreen() {
    const vw = el.video.videoWidth;
    const vh = el.video.videoHeight;
    if (!vw || !vh) return false;

    const scale = Math.min(1, CAPTURE_MAX_DIM / Math.max(vw, vh));
    const targetW = Math.max(1, Math.round(vw * scale));
    const targetH = Math.max(1, Math.round(vh * scale));

    if (offscreenCanvas.width !== targetW || offscreenCanvas.height !== targetH) {
      offscreenCanvas.width = targetW;
      offscreenCanvas.height = targetH;
    }

    offscreenCtx.drawImage(el.video, 0, 0, targetW, targetH);
    return true;
  }

  function captureFrameDataUrl() {
    if (!drawVideoToOffscreen()) return null;
    return offscreenCanvas.toDataURL("image/jpeg", JPEG_QUALITY);
  }

  function captureFrameBlob() {
    return new Promise((resolve) => {
      if (!drawVideoToOffscreen()) {
        resolve(null);
        return;
      }
      offscreenCanvas.toBlob((blob) => resolve(blob), "image/jpeg", OFFLINE_JPEG_QUALITY);
    });
  }

  // IndexedDB Queue Helpers (store: offline_reports, max 50 items)
  function openOfflineDb() {
    return new Promise((resolve, reject) => {
      if (!("indexedDB" in window)) {
        reject(new Error("IndexedDB not supported"));
        return;
      }
      const req = indexedDB.open(OFFLINE_DB_NAME, OFFLINE_DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(OFFLINE_STORE_NAME)) {
          db.createObjectStore(OFFLINE_STORE_NAME, { keyPath: "id" });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error || new Error("Failed to open IndexedDB"));
    });
  }

  async function getAllOfflineReports() {
    const db = await openOfflineDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(OFFLINE_STORE_NAME, "readonly");
      const store = tx.objectStore(OFFLINE_STORE_NAME);
      const req = store.getAll();
      req.onsuccess = () => {
        const items = Array.isArray(req.result) ? req.result : [];
        items.sort((a, b) => String(a.timestamp).localeCompare(String(b.timestamp)));
        resolve(items);
      };
      req.onerror = () => reject(req.error || new Error("IndexedDB read failed"));
    });
  }

  async function addOfflineReport(record) {
    const existing = await getAllOfflineReports();
    const db = await openOfflineDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(OFFLINE_STORE_NAME, "readwrite");
      const store = tx.objectStore(OFFLINE_STORE_NAME);
      if (existing.length >= MAX_OFFLINE_ITEMS) {
        const dropCount = existing.length - MAX_OFFLINE_ITEMS + 1;
        for (let i = 0; i < dropCount; i += 1) {
          store.delete(existing[i].id);
        }
      }
      store.put(record);
      tx.oncomplete = () => resolve(Math.min(MAX_OFFLINE_ITEMS, existing.length + 1));
      tx.onerror = () => reject(tx.error || new Error("IndexedDB write failed"));
    });
  }

  async function deleteOfflineReport(id) {
    const db = await openOfflineDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(OFFLINE_STORE_NAME, "readwrite");
      tx.objectStore(OFFLINE_STORE_NAME).delete(id);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error || new Error("IndexedDB delete failed"));
    });
  }

  async function refreshOfflineBadge() {
    try {
      const items = await getAllOfflineReports();
      const count = items.length;
      clearTimeout(state.syncedHideTimer);
      el.offlineQueueChip.classList.remove("synced");
      if (count > 0) {
        el.offlineQueueChip.classList.remove("hidden");
        el.offlineQueueText.textContent = `Offline Queue: ${count} pending`;
        el.syncNowBtn.classList.remove("hidden");
      } else {
        el.offlineQueueChip.classList.add("hidden");
        el.syncNowBtn.classList.add("hidden");
      }
    } catch {
      el.offlineQueueChip.classList.add("hidden");
    }
  }

  async function queueOfflineCapture(isAutoTick = false) {
    if (isAutoTick && state.lat != null && state.lng != null && state.lastOfflineCoords) {
      const dist = haversineMeters(
        state.lastOfflineCoords.lat,
        state.lastOfflineCoords.lon,
        state.lat,
        state.lng
      );
      if (dist < OFFLINE_DEDUP_METERS) {
        return;
      }
    }

    const blob = await captureFrameBlob();
    if (!blob) {
      if (!isAutoTick) showToast("Camera frame not ready yet", "dedup");
      return;
    }

    const record = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      imageBlob: blob,
      lat: state.lat,
      lon: state.lng,
      timestamp: new Date().toISOString(),
      conf: state.conf,
    };

    try {
      const count = await addOfflineReport(record);
      if (state.lat != null && state.lng != null) {
        state.lastOfflineCoords = { lat: state.lat, lon: state.lng };
      }
      await refreshOfflineBadge();
      showToast(
        isAutoTick
          ? `Offline capture saved (${count} pending)`
          : `Captured offline (${count} pending)`,
        "info"
      );
    } catch {
      showToast("Could not save offline report locally", "dedup");
    }
  }

  function updateOfflineCaptureLoop() {
    const connectingNow = isConnectingWs();
    const offlineNow = !connectingNow && isOfflineMode();
    el.offlineSnapBtn.classList.toggle("offline-ready", offlineNow);

    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.wasOfflineScanNotified = false;
      setWsChip("ok pulse", "WS: Connected");
    } else if (connectingNow) {
      setWsChip(
        "warn",
        state.isScanning ? "Connecting to live scanner..." : "WS: Connecting"
      );
    } else if (offlineNow) {
      setWsChip(
        "warn",
        state.isScanning ? "Offline Capture Mode (5s)" : "Offline: Ready to Queue"
      );
    }

    if (state.isScanning && offlineNow) {
      if (!state.wasOfflineScanNotified) {
        state.wasOfflineScanNotified = true;
        showToast("Offline Capture Mode active (saving every 5s)", "dedup");
      }
      if (!state.offlineTimer) {
        clearMaskOverlay();
        el.hudFps.textContent = "OFF";
        state.offlineTimer = setInterval(() => {
          if (state.isScanning && isOfflineMode()) {
            queueOfflineCapture(true);
          }
        }, OFFLINE_CAPTURE_INTERVAL_MS);
      }
    } else if (state.offlineTimer) {
      clearInterval(state.offlineTimer);
      state.offlineTimer = null;
    }
  }

  async function flushOfflineQueue() {
    if (state.isFlushingQueue || !navigator.onLine) return;
    let items = [];
    try {
      items = await getAllOfflineReports();
    } catch {
      return;
    }
    if (items.length === 0) return;

    state.isFlushingQueue = true;
    clearTimeout(state.syncedHideTimer);
    el.offlineQueueChip.classList.remove("hidden", "synced");
    el.syncNowBtn.classList.add("hidden");

    const total = items.length;
    let syncedCount = 0;

    for (let i = 0; i < total; i += 1) {
      const item = items[i];
      el.offlineQueueText.textContent = `Syncing ${i + 1}/${total}...`;

      try {
        const params = new URLSearchParams({
          save_report: "true",
          conf: String(item.conf ?? state.conf),
        });
        if (item.lat !== null && item.lat !== undefined) params.set("lat", String(item.lat));
        if (item.lon !== null && item.lon !== undefined) params.set("lon", String(item.lon));
        if (item.timestamp) params.set("timestamp", String(item.timestamp));

        const formData = new FormData();
        formData.append("file", item.imageBlob, "offline_capture.jpg");

        const resp = await fetch(`/predict?${params.toString()}`, {
          method: "POST",
          body: formData,
        });
        if (!resp.ok) {
          throw new Error(`HTTP ${resp.status}`);
        }
        await deleteOfflineReport(item.id);
        syncedCount += 1;
      } catch {
        state.isFlushingQueue = false;
        await refreshOfflineBadge();
        showToast("Sync paused — remaining items kept in queue", "dedup");
        return;
      }
    }

    state.isFlushingQueue = false;
    el.offlineQueueChip.classList.remove("hidden");
    el.offlineQueueChip.classList.add("synced");
    el.offlineQueueText.textContent = `Synced ${syncedCount} offline report${syncedCount === 1 ? "" : "s"}`;
    el.syncNowBtn.classList.add("hidden");
    showToast(`Synced ${syncedCount} offline report(s)`, "logged");

    state.syncedHideTimer = setTimeout(() => {
      refreshOfflineBadge();
    }, 4000);
  }

  // Camera Initialization
  async function startCamera() {
    el.cameraErrorOverlay.classList.add("hidden");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const iframeHint = isEmbeddedInIframe()
        ? " Open Camera in New Tab because embedded frames block camera access."
        : "";
      el.cameraErrorMsg.textContent =
        "Camera API unavailable (getUserMedia missing). Open over HTTPS/localhost in a mobile browser." +
        iframeHint;
      el.cameraErrorOverlay.classList.remove("hidden");
      return false;
    }

    try {
      if (state.stream) {
        state.stream.getTracks().forEach((t) => t.stop());
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 640 },
          height: { ideal: 480 },
        },
        audio: false,
      });
      state.stream = stream;
      el.video.srcObject = stream;
      await el.video.play();
      syncCanvasResolution();
      return true;
    } catch (err) {
      const errDetail = [err?.name, err?.message].filter(Boolean).join(": ");
      const iframeHint = isEmbeddedInIframe()
        ? " — Embedded iframe detected; tap Open Camera in New Tab."
        : "";
      el.cameraErrorMsg.textContent =
        (errDetail || "Camera permission denied or rear camera unavailable.") + iframeHint;
      el.cameraErrorOverlay.classList.remove("hidden");
      return false;
    }
  }

  // GPS Watcher
  function startGpsWatch() {
    if (!navigator.geolocation) {
      el.gpsChip.textContent = "GPS: Unsupported";
      return;
    }
    state.gpsWatchId = navigator.geolocation.watchPosition(
      (pos) => {
        state.lat = pos.coords.latitude;
        state.lng = pos.coords.longitude;
        state.gpsAccuracy = Math.round(pos.coords.accuracy || 0);
        el.gpsChip.textContent = `GPS: ${state.lat.toFixed(4)}, ${state.lng.toFixed(4)} (±${state.gpsAccuracy}m)`;
      },
      () => {
        el.gpsChip.textContent = "GPS: Unavailable";
      },
      {
        enableHighAccuracy: true,
        maximumAge: 2000,
        timeout: 10000,
      }
    );
  }

  // Live Streaming WebSocket with In-Flight Lock
  function setWsChip(status, text) {
    el.wsLiveDot.className = `status-dot ${status}`;
    el.wsLiveText.textContent = text;
  }

  function updateRollingFps() {
    const now = performance.now();
    state.frameTimestamps.push(now);
    while (state.frameTimestamps.length > 10) {
      state.frameTimestamps.shift();
    }
    if (state.frameTimestamps.length >= 2) {
      const spanSec =
        (state.frameTimestamps[state.frameTimestamps.length - 1] - state.frameTimestamps[0]) /
        1000;
      const fps = spanSec > 0 ? (state.frameTimestamps.length - 1) / spanSec : 0;
      el.hudFps.textContent = fps.toFixed(1);
    }
  }

  function releaseInFlightAndPump() {
    clearTimeout(state.inFlightTimer);
    state.inFlight = false;
    if (state.isScanning) {
      requestAnimationFrame(sendNextFrameIfReady);
    }
  }

  function sendNextFrameIfReady() {
    if (!state.isScanning || state.inFlight) return;
    if (!navigator.onLine || !state.ws || state.ws.readyState !== WebSocket.OPEN) return;

    const frameDataUrl = captureFrameDataUrl();
    if (!frameDataUrl) {
      requestAnimationFrame(sendNextFrameIfReady);
      return;
    }

    state.inFlight = true;
    state.inFlightTimer = setTimeout(() => {
      state.inFlight = false;
      if (state.isScanning) requestAnimationFrame(sendNextFrameIfReady);
    }, INFLIGHT_TIMEOUT_MS);

    state.ws.send(
      JSON.stringify({
        frame: frameDataUrl,
        lat: state.lat,
        lng: state.lng,
        conf: state.conf,
        auto_report: state.autoReport,
      })
    );
  }

  function connectLiveWs() {
    if (state.ws) {
      state.ws.onopen = null;
      state.ws.onmessage = null;
      state.ws.onclose = null;
      state.ws.onerror = null;
      state.ws.close();
      state.ws = null;
    }

    if (!navigator.onLine) {
      state.wsFailed = true;
      updateOfflineCaptureLoop();
      return;
    }

    state.wsFailed = false;
    const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${wsProto}//${window.location.host}/ws/live`);
    state.ws = ws;
    updateOfflineCaptureLoop();

    ws.onopen = () => {
      state.wsFailed = false;
      state.wsReconnectAttempt = 0;
      state.wasOfflineScanNotified = false;
      updateOfflineCaptureLoop();
      flushOfflineQueue();
      if (state.isScanning) {
        releaseInFlightAndPump();
      }
    };

    ws.onmessage = (evt) => {
      try {
        const res = JSON.parse(evt.data);
        if (res.error) {
          releaseInFlightAndPump();
          return;
        }

        updateRollingFps();
        el.hudMs.textContent = `${Math.round(Number(res.inference_ms || 0))} ms`;
        el.hudPotholes.textContent = String(res.pothole_count || 0);
        el.hudCracks.textContent = String(res.crack_count || 0);

        const sev = res.severity || "none";
        el.hudSeverity.className = `badge ${sev}`;
        el.hudSeverity.textContent = sev;

        drawPolygonOverlays(res.polygons || []);

        const now = Date.now();
        if (res.report_created && now - state.lastReportToastAt > 1200) {
          state.lastReportToastAt = now;
          showToast(`New Report Logged (#${res.report_id})`, "logged");
        } else if (res.dedup_skipped && now - state.lastDedupToastAt > 3500) {
          state.lastDedupToastAt = now;
          showToast("Duplicate Suppressed (within 12m / 15s)", "dedup");
        }
      } catch {
        // Ignore malformed payloads
      } finally {
        releaseInFlightAndPump();
      }
    };

    ws.onclose = () => {
      state.wsFailed = true;
      clearTimeout(state.inFlightTimer);
      state.inFlight = false;
      updateOfflineCaptureLoop();
      const delayMs = Math.min(12000, 1000 * 2 ** state.wsReconnectAttempt);
      state.wsReconnectAttempt += 1;
      setTimeout(() => {
        if (!state.ws || state.ws.readyState === WebSocket.CLOSED) {
          connectLiveWs();
        }
      }, delayMs);
    };

    ws.onerror = () => {
      state.wsFailed = true;
      ws.close();
    };
  }

  // UI Event Listeners
  el.dismissSafetyBtn.addEventListener("click", () => {
    el.safetyBanner.classList.add("hidden");
  });

  el.retryCameraBtn.addEventListener("click", startCamera);

  el.scanToggleBtn.addEventListener("click", async () => {
    const nextScanning = !state.isScanning;
    if (nextScanning) {
      if (!hasLiveCameraStream()) {
        const cameraReady = await startCamera();
        if (!cameraReady) {
          return;
        }
      }

      state.isScanning = true;
      state.wasOfflineScanNotified = false;
      el.scanToggleBtn.textContent = "Pause Scan";
      el.scanToggleBtn.classList.remove("paused");
      requestWakeLock();

      if (!navigator.onLine) {
        state.wsFailed = true;
        updateOfflineCaptureLoop();
        queueOfflineCapture(true);
      } else if (state.ws && state.ws.readyState === WebSocket.OPEN) {
        updateOfflineCaptureLoop();
        sendNextFrameIfReady();
      } else {
        if (
          !state.ws ||
          state.ws.readyState === WebSocket.CLOSED ||
          state.ws.readyState === WebSocket.CLOSING ||
          state.wsFailed
        ) {
          connectLiveWs();
        }
        updateOfflineCaptureLoop();
        showToast("Connecting to live scanner...", "info");
      }
    } else {
      state.isScanning = false;
      state.wasOfflineScanNotified = false;
      el.scanToggleBtn.textContent = "Start Scan";
      el.scanToggleBtn.classList.add("paused");
      clearTimeout(state.inFlightTimer);
      state.inFlight = false;
      state.frameTimestamps = [];
      el.hudFps.textContent = "0.0";
      updateOfflineCaptureLoop();
      clearMaskOverlay();
      releaseWakeLock();
    }
  });

  el.autoreportBtn.addEventListener("click", () => {
    state.autoReport = !state.autoReport;
    el.autoreportBtn.classList.toggle("active", state.autoReport);
    el.autoreportBtn.textContent = state.autoReport ? "Auto-Report: ON" : "Auto-Report: OFF";
  });

  el.offlineSnapBtn.addEventListener("click", () => queueOfflineCapture(false));
  el.syncNowBtn.addEventListener("click", flushOfflineQueue);

  el.liveConfSlider.addEventListener("input", () => {
    state.conf = Number(el.liveConfSlider.value);
    el.liveConfVal.textContent = state.conf.toFixed(2);
  });

  el.video.addEventListener("loadedmetadata", syncCanvasResolution);
  window.addEventListener("resize", syncCanvasResolution);
  window.addEventListener("orientationchange", () => setTimeout(syncCanvasResolution, 180));
  window.addEventListener("online", () => {
    if (!state.ws || state.ws.readyState !== WebSocket.OPEN) {
      connectLiveWs();
    } else {
      updateOfflineCaptureLoop();
      flushOfflineQueue();
    }
  });
  window.addEventListener("offline", updateOfflineCaptureLoop);

  // Startup
  initIframeBanner();
  refreshOfflineBadge();
  connectLiveWs();
  updateOfflineCaptureLoop();
  startCamera();
  startGpsWatch();
})();
