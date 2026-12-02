/* RoadGuard CV — Live Rear Camera Scanner (>= 5 FPS WebSocket Streaming + Offline Queue) */

(() => {
  "use strict";

  const OFFLINE_QUEUE_KEY = "roadguard_offline_queue_v1";
  const MAX_OFFLINE_ITEMS = 25;
  const CAPTURE_MAX_DIM = 416;
  const JPEG_QUALITY = 0.60;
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
    wsReconnectAttempt: 0,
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
  };

  const el = {
    video: document.getElementById("camera-video"),
    canvas: document.getElementById("mask-canvas"),
    safetyBanner: document.getElementById("safety-banner"),
    dismissSafetyBtn: document.getElementById("dismiss-safety-btn"),
    wsLiveDot: document.getElementById("ws-live-dot"),
    wsLiveText: document.getElementById("ws-live-text"),
    offlineSyncBadge: document.getElementById("offline-sync-badge"),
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

      // Label tag near top-left of bbox_norm or first polygon vertex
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

  // Capture offscreen compressed JPEG (max 416px)
  function captureFrameDataUrl() {
    const vw = el.video.videoWidth;
    const vh = el.video.videoHeight;
    if (!vw || !vh) return null;

    const scale = Math.min(1, CAPTURE_MAX_DIM / Math.max(vw, vh));
    const targetW = Math.max(1, Math.round(vw * scale));
    const targetH = Math.max(1, Math.round(vh * scale));

    if (offscreenCanvas.width !== targetW || offscreenCanvas.height !== targetH) {
      offscreenCanvas.width = targetW;
      offscreenCanvas.height = targetH;
    }

    offscreenCtx.drawImage(el.video, 0, 0, targetW, targetH);
    return offscreenCanvas.toDataURL("image/jpeg", JPEG_QUALITY);
  }

  // Offline Queue Management
  function readOfflineQueue() {
    try {
      const raw = localStorage.getItem(OFFLINE_QUEUE_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  function writeOfflineQueue(items) {
    try {
      localStorage.setItem(OFFLINE_QUEUE_KEY, JSON.stringify(items));
    } catch {
      showToast("Local storage full — sync online to free space", "dedup");
    }
    updateOfflineBadge(items.length);
  }

  function updateOfflineBadge(count) {
    if (count > 0) {
      el.offlineSyncBadge.classList.remove("hidden");
      el.offlineSyncBadge.textContent = `Pending Offline Sync (${count})`;
    } else {
      el.offlineSyncBadge.classList.add("hidden");
    }
  }

  function queueOfflineSnap() {
    const dataUrl = captureFrameDataUrl();
    if (!dataUrl) {
      showToast("Camera frame not ready yet", "dedup");
      return;
    }
    const queue = readOfflineQueue();
    if (queue.length >= MAX_OFFLINE_ITEMS) {
      queue.shift();
    }
    queue.push({
      image_base64: dataUrl,
      lat: state.lat,
      lng: state.lng,
      timestamp: new Date().toISOString(),
      conf: state.conf,
    });
    writeOfflineQueue(queue);
    showToast(`Saved offline snap (${queue.length} pending)`, "info");
  }

  async function flushOfflineQueue() {
    if (state.isFlushingQueue || !navigator.onLine) return;
    const queue = readOfflineQueue();
    if (queue.length === 0) return;

    state.isFlushingQueue = true;
    const remaining = [];
    let syncedCount = 0;

    for (let i = 0; i < queue.length; i += 1) {
      const item = queue[i];
      try {
        const resp = await fetch("/reports/sync", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(item),
        });
        if (!resp.ok) {
          remaining.push(...queue.slice(i));
          break;
        }
        const data = await resp.json();
        if (data.accepted) syncedCount += 1;
      } catch {
        remaining.push(...queue.slice(i));
        break;
      }
    }

    writeOfflineQueue(remaining);
    state.isFlushingQueue = false;
    if (syncedCount > 0) {
      showToast(`Synced ${syncedCount} offline report(s)`, "logged");
    }
  }

  // Camera Initialization
  async function startCamera() {
    el.cameraErrorOverlay.classList.add("hidden");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      el.cameraErrorMsg.textContent =
        "Camera API unavailable. Open this URL over HTTPS (or localhost) on a modern mobile browser.";
      el.cameraErrorOverlay.classList.remove("hidden");
      return;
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
    } catch (err) {
      el.cameraErrorMsg.textContent =
        err?.message || "Camera permission denied or rear camera unavailable.";
      el.cameraErrorOverlay.classList.remove("hidden");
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
    if (!state.ws || state.ws.readyState !== WebSocket.OPEN) return;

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
      state.ws.onclose = null;
      state.ws.close();
      state.ws = null;
    }

    const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${wsProto}//${window.location.host}/ws/live`);
    state.ws = ws;

    ws.onopen = () => {
      state.wsReconnectAttempt = 0;
      setWsChip("ok pulse", "WS: Connected");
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
      clearTimeout(state.inFlightTimer);
      state.inFlight = false;
      setWsChip("warn", "WS: Offline / Reconnecting");
      const delayMs = Math.min(12000, 1000 * 2 ** state.wsReconnectAttempt);
      state.wsReconnectAttempt += 1;
      setTimeout(connectLiveWs, delayMs);
    };

    ws.onerror = () => {
      ws.close();
    };
  }

  // UI Event Listeners
  el.dismissSafetyBtn.addEventListener("click", () => {
    el.safetyBanner.classList.add("hidden");
  });

  el.retryCameraBtn.addEventListener("click", startCamera);

  el.scanToggleBtn.addEventListener("click", () => {
    state.isScanning = !state.isScanning;
    if (state.isScanning) {
      el.scanToggleBtn.textContent = "Pause Scan";
      el.scanToggleBtn.classList.remove("paused");
      requestWakeLock();
      if (!state.ws || state.ws.readyState !== WebSocket.OPEN) {
        showToast("Offline mode: tap Queue Snap to save locally", "dedup");
      }
      sendNextFrameIfReady();
    } else {
      el.scanToggleBtn.textContent = "Start Scan";
      el.scanToggleBtn.classList.add("paused");
      clearTimeout(state.inFlightTimer);
      state.inFlight = false;
      state.frameTimestamps = [];
      el.hudFps.textContent = "0.0";
      clearMaskOverlay();
      releaseWakeLock();
    }
  });

  el.autoreportBtn.addEventListener("click", () => {
    state.autoReport = !state.autoReport;
    el.autoreportBtn.classList.toggle("active", state.autoReport);
    el.autoreportBtn.textContent = state.autoReport ? "Auto-Report: ON" : "Auto-Report: OFF";
  });

  el.offlineSnapBtn.addEventListener("click", queueOfflineSnap);
  el.offlineSyncBadge.addEventListener("click", flushOfflineQueue);

  el.liveConfSlider.addEventListener("input", () => {
    state.conf = Number(el.liveConfSlider.value);
    el.liveConfVal.textContent = state.conf.toFixed(2);
  });

  el.video.addEventListener("loadedmetadata", syncCanvasResolution);
  window.addEventListener("resize", syncCanvasResolution);
  window.addEventListener("orientationchange", () => setTimeout(syncCanvasResolution, 180));
  window.addEventListener("online", flushOfflineQueue);

  // Startup
  updateOfflineBadge(readOfflineQueue().length);
  startCamera();
  startGpsWatch();
  connectLiveWs();
})();
