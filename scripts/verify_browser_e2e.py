"""End-to-end Playwright browser verification suite for RoadGuard CV."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Page, expect, sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_URL = "http://127.0.0.1:7860"
SCREENSHOT_DIR = REPO_ROOT / "tmp_browser_verify"
SAMPLE_IMAGE = REPO_ROOT / "data" / "val_samples" / "pothole_sample_1.png"


def _http_json(url: str, method: str = "GET") -> tuple[int, dict]:
    req = urllib.request.Request(url, method=method)
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _wait_for_server(timeout_s: float = 45.0) -> dict:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            status, payload = _http_json(f"{BASE_URL}/health")
            if status == 200:
                return payload
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_err = exc
        time.sleep(0.5)
    raise RuntimeError(f"Server did not become healthy within {timeout_s}s: {last_err}")


class DiagnosticsMonitor:
    """Tracks console errors, uncaught pageerrors, 5xx responses, and banned map requests."""

    def __init__(self) -> None:
        self.console_errors: list[str] = []
        self.page_errors: list[str] = []
        self.server_500s: list[str] = []
        self.banned_tile_requests: list[str] = []
        self.osm_tile_count: int = 0
        self.allow_offline_disconnect_logs: bool = False

    def attach(self, page: Page) -> None:
        def _on_console(msg) -> None:
            if msg.type != "error":
                return
            text = msg.text
            if self.allow_offline_disconnect_logs and (
                "ERR_INTERNET_DISCONNECTED" in text
                or "WebSocket connection" in text
                or "Failed to load resource" in text
            ):
                return
            self.console_errors.append(f"[{page.url}] console.error: {text}")

        def _on_pageerror(err) -> None:
            self.page_errors.append(f"[{page.url}] pageerror: {err}")

        def _on_response(resp) -> None:
            if resp.status >= 500:
                self.server_500s.append(f"[{resp.status}] {resp.url}")
            if "cartocdn.com" in resp.url:
                self.banned_tile_requests.append(resp.url)
            if "tile.openstreetmap.org" in resp.url and resp.status == 200:
                self.osm_tile_count += 1

        def _on_request(req) -> None:
            if "cartocdn.com" in req.url:
                self.banned_tile_requests.append(req.url)

        page.on("console", _on_console)
        page.on("pageerror", _on_pageerror)
        page.on("response", _on_response)
        page.on("request", _on_request)

    def assert_clean(self) -> None:
        problems: list[str] = []
        if self.console_errors:
            problems.append("Console errors:\n  " + "\n  ".join(self.console_errors))
        if self.page_errors:
            problems.append("Page errors:\n  " + "\n  ".join(self.page_errors))
        if self.server_500s:
            problems.append("HTTP >= 500 responses:\n  " + "\n  ".join(self.server_500s))
        if self.banned_tile_requests:
            problems.append("CARTO requests found:\n  " + "\n  ".join(self.banned_tile_requests))
        if problems:
            raise AssertionError("\n".join(problems))


def _assert_no_horizontal_overflow(page: Page, label: str) -> None:
    metrics = page.evaluate(
        "() => ({ scrollWidth: document.documentElement.scrollWidth, innerWidth: window.innerWidth })"
    )
    if metrics["scrollWidth"] > metrics["innerWidth"]:
        raise AssertionError(
            f"Horizontal overflow on {label}: scrollWidth={metrics['scrollWidth']} > innerWidth={metrics['innerWidth']}"
        )


def main() -> int:
    if not SAMPLE_IMAGE.exists():
        raise FileNotFoundError(f"Missing sample test image: {SAMPLE_IMAGE}")

    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    server_env = os.environ.copy()
    server_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            "7860",
        ],
        cwd=str(REPO_ROOT),
        env=server_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    created_report_ids: list[int] = []
    initial_report_ids: set[int] = set()

    try:
        health = _wait_for_server(45.0)
        cascades = health.get("privacy_cascades_loaded", {})
        assert health.get("status") == "ok", f"Unexpected /health status: {health}"
        assert cascades.get("face", 0) > 0, f"Face cascades missing: {cascades}"
        assert cascades.get("plate", 0) > 0, f"Plate cascades missing: {cascades}"
        print(f"[PASS] 1. /health OK, privacy cascades loaded: {cascades}")

        _, before_reports = _http_json(f"{BASE_URL}/reports")
        initial_report_ids = {int(r["id"]) for r in before_reports.get("reports", [])}

        monitor = DiagnosticsMonitor()

        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=[
                    "--use-fake-ui-for-media-stream",
                    "--use-fake-device-for-media-stream",
                ],
            )
            try:
                # ---------------------------------------------------------------
                # 2. Desktop Dashboard (/) + OSM Tiles + Map Pick + Upload Predict
                # ---------------------------------------------------------------
                ctx = browser.new_context(viewport={"width": 1440, "height": 900})
                page = ctx.new_page()
                monitor.attach(page)

                page.goto(f"{BASE_URL}/", wait_until="domcontentloaded")
                expect(page.locator("#api-health-text")).to_contain_text("API: Ready", timeout=15000)
                expect(page.locator("#ws-status-text")).to_have_text(
                    "Dashboard WS: Connected", timeout=15000
                )

                expect(page.locator("#damage-map")).to_be_visible()
                page.wait_for_function(
                    """() => {
                        const tiles = Array.from(document.querySelectorAll('#damage-map img.leaflet-tile'));
                        return tiles.some(img => img.complete && img.naturalWidth > 0 && img.src.includes('tile.openstreetmap.org'));
                    }""",
                    timeout=20000,
                )
                assert monitor.osm_tile_count > 0, "Expected OpenStreetMap tiles to load"
                assert not monitor.banned_tile_requests, "Found cartocdn.com requests"

                cam_cta = page.locator("a.cta-camera")
                expect(cam_cta).to_have_attribute("target", "_blank")
                expect(cam_cta).to_have_attribute("href", "/camera")

                pin_text_before = page.locator("#map-pin-count").inner_text()
                pins_before = int(re.search(r"\d+", pin_text_before).group())
                kpi_before = int(page.locator("#kpi-total").inner_text().strip())

                page.locator('.tab-btn[data-tab="tester"]').click()
                expect(page.locator("#tab-tester")).to_be_visible()

                page.locator("#pick-map-btn").click()
                expect(page.locator("#map-pick-banner")).to_be_visible()
                map_box = page.locator("#damage-map").bounding_box()
                assert map_box is not None
                page.mouse.click(
                    map_box["x"] + map_box["width"] * 0.28,
                    map_box["y"] + map_box["height"] * 0.35,
                )

                expect(page.locator("#predict-lat")).not_to_have_value("")
                expect(page.locator("#predict-lng")).not_to_have_value("")
                lat_val = float(page.locator("#predict-lat").input_value())
                lng_val = float(page.locator("#predict-lng").input_value())
                assert -90.0 <= lat_val <= 90.0 and -180.0 <= lng_val <= 180.0
                expect(page.locator("#picked-coords-hint")).to_be_visible()

                page.locator("#save-report-checkbox").check()
                page.locator("#image-file-input").set_input_files(str(SAMPLE_IMAGE))
                expect(page.locator("#run-predict-btn")).to_be_enabled()

                with page.expect_response(
                    lambda r: "/predict" in r.url and r.request.method == "POST",
                    timeout=30000,
                ) as predict_resp_info:
                    page.locator("#run-predict-btn").click()

                predict_resp = predict_resp_info.value
                assert predict_resp.status == 200, f"/predict returned {predict_resp.status}"
                predict_json = predict_resp.json()
                saved_obj = predict_json.get("saved_report") or predict_json.get("report")
                assert saved_obj and saved_obj.get("id"), f"Report not saved: {predict_json}"
                saved_id = int(saved_obj["id"])
                created_report_ids.append(saved_id)

                expect(page.locator("#predict-result")).to_be_visible()
                expect(page.locator("#predict-save-status")).to_be_visible()
                expect(page.locator("#predict-save-status")).to_contain_text(f"Report #{saved_id}")
                page.wait_for_function(
                    "() => { const img = document.getElementById('predict-preview-img'); return img && img.complete && img.naturalWidth > 0; }"
                )

                pins_after = int(re.search(r"\d+", page.locator("#map-pin-count").inner_text()).group())
                kpi_after = int(page.locator("#kpi-total").inner_text().strip())
                assert pins_after == pins_before + 1, f"Expected {pins_before + 1} pins, got {pins_after}"
                assert kpi_after == kpi_before + 1, f"Expected {kpi_before + 1} KPI total, got {kpi_after}"

                page.locator('.tab-btn[data-tab="feed"]').click()
                expect(page.locator(f'#feed-list .feed-item[data-report-id="{saved_id}"]')).to_be_visible()

                page.screenshot(path=str(SCREENSHOT_DIR / "dashboard_desktop.png"))
                print(f"[PASS] 2. Dashboard OSM tiles, map picker, upload predict & save (#{saved_id})")

                # ---------------------------------------------------------------
                # 3. Reports Ledger (/reports-view) + Lightbox + Cross-Nav + Delete
                # ---------------------------------------------------------------
                page.locator("a.nav-reports-btn").click()
                page.wait_for_url("**/reports-view")
                card = page.locator(f'article.report-card[data-report-id="{saved_id}"]')
                expect(card).to_be_visible(timeout=10000)
                expect(card.locator(".report-gps")).to_contain_text(f"{lat_val:.4f}")
                expect(card.locator('a:has-text("Google Maps")')).to_have_attribute(
                    "href", re.compile(r"^https://www\.google\.com/maps\?q=")
                )
                expect(card.locator('a:has-text("Show on Map")')).to_have_attribute(
                    "href", f"/?report_id={saved_id}"
                )
                page.wait_for_function(
                    f"""() => {{
                        const img = document.querySelector('article.report-card[data-report-id="{saved_id}"] .report-card-img');
                        return img && img.complete && img.naturalWidth > 0;
                    }}"""
                )
                page.screenshot(path=str(SCREENSHOT_DIR / "reports_desktop.png"))

                # Open & close Lightbox
                card.locator(".report-img-btn").click()
                expect(page.locator("#lightbox-modal")).to_be_visible()
                page.wait_for_function(
                    "() => { const img = document.getElementById('lightbox-img'); return img && img.complete && img.naturalWidth > 0; }"
                )
                page.locator("#lightbox-close-btn").click()
                expect(page.locator("#lightbox-modal")).to_be_hidden()

                # Show on Map cross-navigation
                card.locator('a:has-text("Show on Map")').click()
                page.wait_for_url(f"**/?report_id={saved_id}")
                expect(page.locator("#damage-map .leaflet-popup").first).to_be_visible(timeout=10000)

                # Return to /reports-view & delete test report
                page.goto(f"{BASE_URL}/reports-view", wait_until="domcontentloaded")
                expect(card).to_be_visible(timeout=10000)
                page.once("dialog", lambda dialog: dialog.accept())
                with page.expect_response(
                    lambda r: f"/reports/{saved_id}" in r.url and r.request.method == "DELETE",
                    timeout=10000,
                ) as del_resp:
                    card.locator(f'button.delete-report-btn[data-delete-id="{saved_id}"]').click()
                assert del_resp.value.status == 200
                expect(card).to_have_count(0)
                created_report_ids.remove(saved_id)
                print(f"[PASS] 3. Reports ledger, lightbox, Show on Map & delete (#{saved_id})")
                ctx.close()

                # ---------------------------------------------------------------
                # 4. Live Camera Scanner (/camera) + Fake Webcam + Offline IDB + Sync
                # ---------------------------------------------------------------
                cam_ctx = browser.new_context(
                    viewport={"width": 1280, "height": 800},
                    permissions=["camera", "geolocation"],
                    geolocation={"latitude": 21.1458, "longitude": 79.0882},
                )
                cam_page = cam_ctx.new_page()
                monitor.attach(cam_page)

                active_ws_routes = []

                def _ws_proxy(ws_route) -> None:
                    server_ws = ws_route.connect_to_server()
                    active_ws_routes.append(ws_route)
                    ws_route.on_message(lambda msg: server_ws.send(msg))
                    server_ws.on_message(lambda msg: ws_route.send(msg))

                cam_page.route_web_socket("**/ws/live", _ws_proxy)

                cam_page.goto(f"{BASE_URL}/camera", wait_until="domcontentloaded")
                expect(cam_page.locator("#iframe-banner")).to_be_hidden()
                expect(cam_page.locator("#safety-banner")).to_be_visible()
                cam_page.locator("#dismiss-safety-btn").click()
                expect(cam_page.locator("#safety-banner")).to_be_hidden()

                cam_page.wait_for_function(
                    """() => {
                        const v = document.getElementById('camera-video');
                        return v && v.readyState >= 2 && v.videoWidth > 0;
                    }""",
                    timeout=15000,
                )
                expect(cam_page.locator("#camera-error-overlay")).to_be_hidden()
                expect(cam_page.locator("#gps-chip")).to_contain_text("21.1458, 79.0882", timeout=10000)
                expect(cam_page.locator("#ws-live-text")).to_have_text("WS: Connected", timeout=10000)

                # Start Scan online -> verify it stays on live WS and never flips to offline mode
                cam_page.locator("#scan-toggle-btn").click()
                expect(cam_page.locator("#scan-toggle-btn")).to_have_text("Pause Scan")
                cam_page.wait_for_function(
                    "() => document.getElementById('hud-ms').textContent !== '0 ms' || document.getElementById('hud-fps').textContent !== '0.0'",
                    timeout=10000,
                )
                expect(cam_page.locator("#ws-live-text")).to_have_text("WS: Connected")
                cam_page.screenshot(path=str(SCREENSHOT_DIR / "camera_desktop.png"))

                # Pause Scan before offline queue test
                cam_page.locator("#scan-toggle-btn").click()
                expect(cam_page.locator("#scan-toggle-btn")).to_have_text("Start Scan")

                # Go offline -> Queue Snap -> verify IndexedDB queue badge -> Go online -> Sync
                monitor.allow_offline_disconnect_logs = True
                cam_ctx.set_offline(True)
                cam_page.evaluate("() => window.dispatchEvent(new Event('offline'))")
                for ws_r in active_ws_routes:
                    try:
                        ws_r.close(code=1001, reason="offline")
                    except PlaywrightError as exc:
                        print(f"[INFO] Ignored expected WS close error while offline: {exc}")
                expect(cam_page.locator("#ws-live-text")).to_contain_text("Offline", timeout=10000)

                cam_page.locator("#offline-snap-btn").click()
                expect(cam_page.locator("#offline-queue-chip")).to_be_visible(timeout=10000)
                expect(cam_page.locator("#offline-queue-text")).to_contain_text("1 pending")

                idb_count = cam_page.evaluate(
                    """async () => {
                        const db = await new Promise((res, rej) => {
                            const r = indexedDB.open('roadguard_offline_db', 1);
                            r.onsuccess = () => res(r.result);
                            r.onerror = () => rej(r.error);
                        });
                        return await new Promise((res, rej) => {
                            const tx = db.transaction('offline_reports', 'readonly');
                            const req = tx.objectStore('offline_reports').count();
                            req.onsuccess = () => res(req.result);
                            req.onerror = () => rej(req.error);
                        });
                    }"""
                )
                assert idb_count == 1, f"Expected 1 record in IndexedDB, found {idb_count}"

                # Restore connectivity & verify queue auto-flushes via /predict
                with cam_page.expect_response(
                    lambda r: "/predict" in r.url and r.request.method == "POST",
                    timeout=20000,
                ) as sync_resp_info:
                    cam_ctx.set_offline(False)
                    cam_page.evaluate("() => window.dispatchEvent(new Event('online'))")

                assert sync_resp_info.value.status == 200
                sync_data = sync_resp_info.value.json()
                synced_rep = sync_data.get("saved_report") or sync_data.get("report")
                if synced_rep and synced_rep.get("id"):
                    created_report_ids.append(int(synced_rep["id"]))

                expect(cam_page.locator("#offline-queue-chip")).to_be_hidden(timeout=10000)
                monitor.allow_offline_disconnect_logs = False

                # Verify iframe warning banner renders inside an <iframe>
                iframe_page = cam_ctx.new_page()
                monitor.attach(iframe_page)
                iframe_page.set_content(
                    f'<iframe src="{BASE_URL}/camera" style="width:100%;height:700px;border:0"></iframe>'
                )
                expect(iframe_page.frame_locator("iframe").locator("#iframe-banner")).to_be_visible(
                    timeout=10000
                )
                cam_ctx.close()
                print("[PASS] 4. Camera live stream, WS scan, offline IDB queue & sync, iframe alert")

                # ---------------------------------------------------------------
                # 5. Mobile Viewport (390x844) Zero Horizontal Overflow
                # ---------------------------------------------------------------
                mob_ctx = browser.new_context(
                    viewport={"width": 390, "height": 844},
                    is_mobile=True,
                    has_touch=True,
                    permissions=["camera", "geolocation"],
                    geolocation={"latitude": 21.1458, "longitude": 79.0882},
                )
                mob_page = mob_ctx.new_page()
                monitor.attach(mob_page)

                mob_page.goto(f"{BASE_URL}/", wait_until="domcontentloaded")
                expect(mob_page.locator("#ws-status-text")).to_have_text(
                    "Dashboard WS: Connected", timeout=15000
                )
                mob_page.wait_for_function(
                    """() => {
                        const tiles = Array.from(document.querySelectorAll('#damage-map img.leaflet-tile'));
                        return tiles.some(img => img.complete && img.naturalWidth > 0);
                    }""",
                    timeout=15000,
                )
                _assert_no_horizontal_overflow(mob_page, "dashboard_mobile_390")
                mob_page.screenshot(path=str(SCREENSHOT_DIR / "dashboard_mobile_390.png"))

                mob_page.goto(f"{BASE_URL}/reports-view", wait_until="domcontentloaded")
                expect(mob_page.locator("#reports-grid")).to_be_visible()
                _assert_no_horizontal_overflow(mob_page, "reports_mobile_390")
                mob_page.screenshot(path=str(SCREENSHOT_DIR / "reports_mobile_390.png"))

                mob_page.goto(f"{BASE_URL}/camera", wait_until="domcontentloaded")
                mob_page.wait_for_function(
                    "() => { const v = document.getElementById('camera-video'); return v && v.readyState >= 2 && v.videoWidth > 0; }",
                    timeout=15000,
                )
                _assert_no_horizontal_overflow(mob_page, "camera_mobile_390")
                mob_page.screenshot(path=str(SCREENSHOT_DIR / "camera_mobile_390.png"))
                mob_ctx.close()
                print("[PASS] 5. Mobile 390x844 zero horizontal overflow & screenshots saved")

                monitor.assert_clean()
                print("[PASS] 6. Zero uncaught JS errors, console errors, or HTTP >= 500 responses")
            finally:
                browser.close()
    finally:
        # Clean up any leftover test reports created during E2E run
        try:
            _, after_reports = _http_json(f"{BASE_URL}/reports")
            for rep in after_reports.get("reports", []):
                rid = int(rep["id"])
                if rid not in initial_report_ids or rid in created_report_ids:
                    _http_json(f"{BASE_URL}/reports/{rid}", method="DELETE")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            print(f"[WARN] Cleanup skipped: {exc}")

        if server_proc.poll() is None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server_proc.kill()
                server_proc.wait(timeout=5)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
