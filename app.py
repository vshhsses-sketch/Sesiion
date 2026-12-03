import asyncio
import base64
import hashlib
import os
import queue
import re
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
from flask import Flask, Response, jsonify, render_template, request
import requests

try:
    import cv2
    import numpy as np
    HAS_CV = True
except Exception:
    HAS_CV = False

try:
    from playwright.async_api import async_playwright
    HAS_PLAYWRIGHT = True
except Exception:
    HAS_PLAYWRIGHT = False

app = Flask(__name__)

COMMON_SUBDOMAINS = [
    "www", "mail", "webmail", "smtp", "pop", "imap", "ns1", "ns2", "ns3",
    "api", "api-v1", "api-v2", "dev", "staging", "stage", "test", "testing",
    "beta", "alpha", "demo", "sandbox", "admin", "administrator", "panel",
    "portal", "dashboard", "cpanel", "whm", "blog", "news", "shop", "store",
    "app", "m", "mobile", "cdn", "static", "assets", "img", "images", "media",
    "docs", "help", "support", "status", "auth", "login", "sso", "accounts",
    "cloud", "vpn", "remote", "git", "gitlab", "github", "jenkins", "jira",
    "db", "mysql", "postgres", "redis", "backup", "ftp", "sftp", "ssh",
    "mx", "autodiscover", "autoconfig", "owa", "exchange", "vpn2", "gw",
    "gateway", "internal", "intranet", "corp", "secure", "payments", "pay",
    "checkout", "billing", "invoice", "careers", "jobs", "events", "forum"
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
}


# ==========================================
# BOT CONTROLLER (ASYNC PLAYWRIGHT + OPENCV)
# ==========================================
class GameBotManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.cmd_queue = queue.Queue()
        self.loop_thread = None
        self.current_url = ""
        self.auto_playing = False
        self.prev_gray = None
        self.clicks_count = 0
        self.last_status = "Bot idle hai. Pehle URL open karo."
        self.last_targets = []
        self.last_screenshot_b64 = ""
        self._start_worker_if_needed()

    def _start_worker_if_needed(self):
        if self.loop_thread is not None and self.loop_thread.is_alive():
            return

        def _runner():
            asyncio.run(self._async_bot_loop())

        self.loop_thread = threading.Thread(target=_runner, daemon=True)
        self.loop_thread.start()

    async def _async_bot_loop(self):
        pw = None
        browser = None
        context = None
        page = None

        async def ensure_page():
            nonlocal pw, browser, context, page
            if not HAS_PLAYWRIGHT:
                raise RuntimeError("Playwright available nahi hai is server par.")
            if browser is None:
                pw = await async_playwright().start()
                browser = await pw.chromium.launch(
                    headless=True,
                    args=[
                        "--no-sandbox",
                        "--disable-dev-shm-usage",
                        "--disable-gpu",
                        "--autoplay-policy=no-user-gesture-required",
                    ],
                )
                context = await browser.new_context(
                    viewport={"width": 800, "height": 450},
                    user_agent=HEADERS["User-Agent"],
                )
                page = await context.new_page()
            return page

        async def capture_and_analyze(click_targets: bool = False):
            pg = await ensure_page()
            png_bytes = await pg.screenshot(type="png")
            targets = []
            b64_img = ""

            if HAS_CV:
                np_arr = np.frombuffer(png_bytes, np.uint8)
                img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

                if self.prev_gray is not None and self.prev_gray.shape == gray.shape:
                    diff = cv2.absdiff(self.prev_gray, gray)
                    blur = cv2.GaussianBlur(diff, (5, 5), 0)
                    _, thresh = cv2.threshold(blur, 24, 255, cv2.THRESH_BINARY)
                    dilated = cv2.dilate(thresh, np.ones((5, 5), np.uint8), iterations=2)
                    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    h, w = gray.shape
                    for cnt in contours:
                        area = cv2.contourArea(cnt)
                        if 200 <= area <= (w * h * 0.25):
                            x, y, bw, bh = cv2.boundingRect(cnt)
                            cx, cy = int(x + bw / 2), int(y + bh / 2)
                            if 15 < cy < (h - 15):
                                targets.append({
                                    "x": cx,
                                    "y": cy,
                                    "w": int(bw),
                                    "h": int(bh),
                                    "area": int(area),
                                })
                    targets.sort(key=lambda t: t["area"], reverse=True)
                    targets = targets[:6]

                self.prev_gray = gray

                annotated = img_bgr.copy()
                for idx, t in enumerate(targets, start=1):
                    x1 = max(0, t["x"] - t["w"] // 2)
                    y1 = max(0, t["y"] - t["h"] // 2)
                    x2 = min(annotated.shape[1] - 1, t["x"] + t["w"] // 2)
                    y2 = min(annotated.shape[0] - 1, t["y"] + t["h"] // 2)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 80), 2)
                    cv2.circle(annotated, (t["x"], t["y"]), 5, (0, 0, 255), -1)
                    cv2.putText(
                        annotated,
                        f"#{idx}",
                        (x1, max(14, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 255, 80),
                        1,
                    )

                _, enc_png = cv2.imencode(".png", annotated)
                b64_img = base64.b64encode(enc_png.tobytes()).decode("ascii")
            else:
                b64_img = base64.b64encode(png_bytes).decode("ascii")

            if click_targets:
                for t in targets:
                    try:
                        await pg.mouse.click(t["x"], t["y"])
                        with self.lock:
                            self.clicks_count += 1
                    except Exception:
                        pass
                with self.lock:
                    self.last_status = f"Targets detected: {len(targets)} | Total taps: {self.clicks_count}"

            with self.lock:
                self.last_targets = targets
                self.last_screenshot_b64 = b64_img
                return {
                    "url": pg.url,
                    "auto_playing": self.auto_playing,
                    "status": self.last_status,
                    "clicks_count": self.clicks_count,
                    "texts": [],
                    "targets_count": len(targets),
                    "targets": targets,
                    "screenshot_b64": b64_img,
                }

        while True:
            processed_cmd = False
            while not self.cmd_queue.empty():
                processed_cmd = True
                action, payload, resp_ev, holder = self.cmd_queue.get_nowait()
                try:
                    if action == "open":
                        with self.lock:
                            self.auto_playing = False
                            self.prev_gray = None
                            self.clicks_count = 0
                            self.current_url = payload
                        pg = await ensure_page()
                        await pg.goto(payload, wait_until="domcontentloaded", timeout=25000)
                        await pg.wait_for_timeout(1200)
                        with self.lock:
                            self.last_status = f"Loaded: {pg.url}"
                        res = await capture_and_analyze(click_targets=False)
                        holder["data"] = res
                    elif action == "screenshot":
                        res = await capture_and_analyze(click_targets=False)
                        holder["data"] = res
                except Exception as exc:
                    holder["error"] = str(exc)
                finally:
                    resp_ev.set()

            with self.lock:
                is_play = self.auto_playing

            if is_play:
                try:
                    await capture_and_analyze(click_targets=True)
                except Exception as exc:
                    with self.lock:
                        self.last_status = f"Auto-play error: {exc}"
                await asyncio.sleep(0.35)
            elif not processed_cmd:
                await asyncio.sleep(0.15)

    def _send_and_wait(self, action: str, payload=None, timeout: float = 30.0) -> dict:
        self._start_worker_if_needed()
        ev = threading.Event()
        holder = {}
        self.cmd_queue.put((action, payload, ev, holder))
        if not ev.wait(timeout=timeout):
            raise RuntimeError("Bot worker response timeout ho gaya.")
        if "error" in holder:
            raise RuntimeError(holder["error"])
        return holder["data"]

    def open_url(self, url: str) -> dict:
        return self._send_and_wait("open", url, timeout=30.0)

    def refresh_snapshot(self) -> dict:
        return self._send_and_wait("screenshot", None, timeout=20.0)

    def start_auto_play(self):
        with self.lock:
            self.auto_playing = True
            self.last_status = "Auto-Play chalu!"

    def stop_auto_play(self):
        with self.lock:
            self.auto_playing = False
            self.last_status = f"Auto-Play roka gaya. Total taps: {self.clicks_count}"

    def get_state(self) -> dict:
        with self.lock:
            return {
                "url": self.current_url,
                "auto_playing": self.auto_playing,
                "status": self.last_status,
                "clicks_count": self.clicks_count,
                "texts": [],
                "targets_count": len(self.last_targets),
                "targets": self.last_targets,
                "screenshot_b64": self.last_screenshot_b64,
            }


bot_manager = GameBotManager()


# ==========================================
# SUBDOMAIN & URL INSPECTOR HELPERS
# ==========================================
def clean_domain(raw_domain: str) -> str:
    d = raw_domain.strip().lower()
    d = re.sub(r"^https?://", "", d)
    d = d.split("/")[0]
    d = d.split(":")[0]
    d = d.lstrip("*.")
    return d


def is_valid_domain(domain: str) -> bool:
    pattern = r"^(?!-)[A-Za-z0-9-]{1,63}(?<!-)(\.[A-Za-z0-9-]{1,63})+$"
    return bool(re.match(pattern, domain))


def normalize_url(raw_url: str) -> str | None:
    u = raw_url.strip()
    if not u:
        return None
    if not re.match(r"^https?://", u, re.IGNORECASE):
        u = "https://" + u
    parsed = urlparse(u)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    return u


def fetch_crtsh(domain: str) -> set[str]:
    found = set()
    try:
        resp = requests.get(
            "https://crt.sh/",
            params={"q": f"%.{domain}", "output": "json"},
            headers=HEADERS,
            timeout=15,
        )
        if resp.status_code == 200:
            for entry in resp.json():
                for line in (entry.get("name_value") or "").splitlines():
                    sub = clean_domain(line)
                    if (sub == domain or sub.endswith("." + domain)) and is_valid_domain(sub):
                        found.add(sub)
    except Exception:
        pass
    return found


def fetch_hackertarget(domain: str) -> set[str]:
    found = set()
    try:
        resp = requests.get(
            "https://api.hackertarget.com/hostsearch/",
            params={"q": domain},
            headers=HEADERS,
            timeout=12,
        )
        if resp.status_code == 200 and "error" not in resp.text.lower():
            for line in resp.text.splitlines():
                parts = line.split(",")
                if parts:
                    sub = clean_domain(parts[0])
                    if (sub == domain or sub.endswith("." + domain)) and is_valid_domain(sub):
                        found.add(sub)
    except Exception:
        pass
    return found


def resolve_dns(candidate: str) -> tuple[str, str | None]:
    try:
        return candidate, socket.gethostbyname(candidate)
    except socket.gaierror:
        return candidate, None


def probe_http(sub: str, ip: str | None) -> dict:
    if not ip:
        return {
            "domain": sub,
            "ip": None,
            "alive": False,
            "status_code": None,
            "label": "DNS Not Found",
            "category": "dead",
            "url": None,
        }

    for scheme in ("https", "http"):
        try:
            resp = requests.get(
                f"{scheme}://{sub}",
                headers=HEADERS,
                timeout=5,
                allow_redirects=True,
                verify=False,
            )
            code = resp.status_code
            if 200 <= code < 300:
                label, cat = f"{code} Working", "ok"
            elif 300 <= code < 400:
                label, cat = f"{code} Redirect", "redirect"
            elif code == 403:
                label, cat = "403 Forbidden", "restricted"
            elif code == 404:
                label, cat = "404 Not Found", "notfound"
            elif 400 <= code < 500:
                label, cat = f"{code} Client Err", "restricted"
            elif 500 <= code < 600:
                label, cat = f"{code} Server Err", "error"
            else:
                label, cat = f"HTTP {code}", "other"

            return {
                "domain": sub,
                "ip": ip,
                "alive": code < 500,
                "status_code": code,
                "label": label,
                "category": cat,
                "url": resp.url,
            }
        except requests.exceptions.RequestException:
            continue

    return {
        "domain": sub,
        "ip": ip,
        "alive": False,
        "status_code": None,
        "label": "No HTTP / Timeout",
        "category": "dns_only",
        "url": None,
    }


def scan_domain_advanced(domain: str) -> list[dict]:
    requests.packages.urllib3.disable_warnings()
    candidates = {domain}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for fut in as_completed([pool.submit(fetch_crtsh, domain), pool.submit(fetch_hackertarget, domain)]):
            candidates.update(fut.result())

    for word in COMMON_SUBDOMAINS:
        candidates.add(f"{word}.{domain}")

    resolved_map = {}
    with ThreadPoolExecutor(max_workers=20) as pool:
        for fut in as_completed({pool.submit(resolve_dns, s): s for s in candidates}):
            sub, ip = fut.result()
            resolved_map[sub] = ip

    results = []
    with ThreadPoolExecutor(max_workers=15) as pool:
        for fut in as_completed({pool.submit(probe_http, s, resolved_map[s]): s for s in sorted(resolved_map)}):
            results.append(fut.result())

    priority = {
        "ok": 1,
        "redirect": 2,
        "restricted": 3,
        "notfound": 4,
        "error": 5,
        "dns_only": 6,
        "dead": 7,
    }
    results.sort(key=lambda item: (priority.get(item["category"], 9), item["domain"]))
    return results


def quick_url_status(url: str) -> dict:
    try:
        resp = requests.head(url, headers=HEADERS, timeout=5, allow_redirects=True, verify=False)
        if resp.status_code >= 400:
            resp = requests.get(url, headers=HEADERS, timeout=5, allow_redirects=True, verify=False)
        xfo = resp.headers.get("X-Frame-Options", "Not Set")
        csp = resp.headers.get("Content-Security-Policy", "Not Set")
        return {
            "status_code": resp.status_code,
            "final_url": resp.url,
            "x_frame_options": xfo,
            "csp_frame_ancestors": csp if "frame-ancestors" in csp.lower() else "Not Restricted",
        }
    except Exception as exc:
        return {"status_code": None, "final_url": url, "error": str(exc)}


def inspect_url_details(target_url: str) -> dict:
    requests.packages.urllib3.disable_warnings()
    start_t = time.time()
    resp = requests.get(target_url, headers=HEADERS, timeout=10, allow_redirects=True, verify=False)
    elapsed_ms = int((time.time() - start_t) * 1000)

    raw_html = resp.text or ""
    content_hash = hashlib.sha256(raw_html.encode("utf-8", errors="ignore")).hexdigest()[:16]
    soup = BeautifulSoup(raw_html, "html.parser")
    title = soup.title.string.strip() if soup.title and soup.title.string else "No Title"

    iframes = []
    for idx, tag in enumerate(soup.find_all("iframe"), start=1):
        raw_src = tag.get("src") or tag.get("data-src") or ""
        resolved_src = urljoin(resp.url, raw_src) if raw_src else None
        probe = (
            quick_url_status(resolved_src)
            if resolved_src and resolved_src.startswith(("http://", "https://"))
            else None
        )
        iframes.append({
            "index": idx,
            "raw_src": raw_src or "(inline / empty src)",
            "resolved_url": resolved_src,
            "width": tag.get("width") or "auto",
            "height": tag.get("height") or "auto",
            "sandbox": tag.get("sandbox") if tag.has_attr("sandbox") else "none",
            "probe": probe,
        })

    scripts = list(dict.fromkeys(urljoin(resp.url, sc["src"]) for sc in soup.find_all("script", src=True)))

    downloadable_files = []
    for f_url in scripts:
        fname = urlparse(f_url).path.split("/")[-1] or "script.js"
        downloadable_files.append({"name": fname, "type": "Script (.js)", "url": f_url})

    canvases = [
        {
            "id": cv.get("id") or "(no id)",
            "width": cv.get("width") or "auto",
            "height": cv.get("height") or "auto",
        }
        for cv in soup.find_all("canvas")
    ]

    links = []
    for a in soup.find_all("a", href=True):
        full_href = urljoin(resp.url, a["href"])
        if full_href.startswith(("http://", "https://")) and full_href not in links:
            links.append(full_href)
        if len(links) >= 40:
            break

    return {
        "requested_url": target_url,
        "final_url": resp.url,
        "status_code": resp.status_code,
        "response_time_ms": elapsed_ms,
        "content_hash": content_hash,
        "x_frame_options": resp.headers.get("X-Frame-Options", "Not Set"),
        "title": title,
        "iframes_count": len(iframes),
        "iframes": iframes,
        "canvas_count": len(canvases),
        "canvases": canvases,
        "scripts_count": len(scripts),
        "downloadable_files": downloadable_files[:60],
        "links_count": len(links),
    }


# ==========================================
# ROUTES
# ==========================================
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/scan")
def api_scan():
    domain = clean_domain(request.args.get("domain", ""))
    if not domain or not is_valid_domain(domain):
        return jsonify({"error": "Sahi domain name daalo (jaise: example.com)"}), 400
    items = scan_domain_advanced(domain)
    return jsonify({
        "domain": domain,
        "total": len(items),
        "live_200": sum(1 for x in items if x["category"] == "ok"),
        "not_found_404": sum(1 for x in items if x["category"] == "notfound"),
        "results": items,
    })


@app.route("/api/inspect")
def api_inspect():
    url = normalize_url(request.args.get("url", ""))
    if not url:
        return jsonify({"error": "Sahi URL daalo"}), 400
    try:
        return jsonify(inspect_url_details(url))
    except requests.exceptions.Timeout:
        return jsonify({"error": "Target URL timeout ho gaya."}), 504
    except requests.exceptions.RequestException as exc:
        return jsonify({"error": f"URL fetch nahi ho paya: {exc}"}), 502


@app.route("/api/download")
def api_download():
    requests.packages.urllib3.disable_warnings()
    target = normalize_url(request.args.get("url", ""))
    if not target:
        return jsonify({"error": "Valid file URL zaroori hai."}), 400
    try:
        resp = requests.get(target, headers=HEADERS, timeout=15, allow_redirects=True, verify=False)
        resp.raise_for_status()
        filename = re.sub(r"[^A-Za-z0-9._-]", "_", urlparse(resp.url).path.split("/")[-1] or "file.txt")
        return Response(
            resp.content,
            status=200,
            headers={
                "Content-Type": resp.headers.get("Content-Type", "application/octet-stream"),
                "Content-Disposition": f'attachment; filename="{filename}"',
            },
        )
    except Exception as exc:
        return jsonify({"error": f"Download fail: {exc}"}), 502


@app.route("/api/bot/open", methods=["POST"])
def api_bot_open():
    url = normalize_url((request.get_json(silent=True) or {}).get("url", ""))
    if not url:
        return jsonify({"error": "Sahi game URL daalo."}), 400
    try:
        return jsonify(bot_manager.open_url(url))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/bot/screenshot")
def api_bot_screenshot():
    try:
        return jsonify(bot_manager.refresh_snapshot())
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/bot/play", methods=["POST"])
def api_bot_play():
    try:
        bot_manager.start_auto_play()
        return jsonify(bot_manager.get_state())
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/bot/stop", methods=["POST"])
def api_bot_stop():
    bot_manager.stop_auto_play()
    return jsonify(bot_manager.get_state())


@app.route("/api/bot/state")
def api_bot_state():
    return jsonify(bot_manager.get_state())


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
