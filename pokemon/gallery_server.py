"""Serve a verified publication on loopback for a private Tailscale Serve path."""

import argparse
import gzip
import hashlib
import json
import mimetypes
import re
import threading
import time
from collections import deque
from functools import cache, partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

MOUNT = "/pokemon/"
WATCH = """<script>
(() => {
  const current = 'VERSION_TOKEN';
  let busy = false;
  async function check() {
    if (busy || document.hidden || document.activeElement?.matches('textarea, input, select')
        || document.querySelector('#practice[open]')) return;
    busy = true;
    try {
      const response = await fetch('/pokemon/version', {cache:'no-store'});
      if (response.ok && (await response.text()).trim() !== current) location.reload();
    } catch {} finally {busy = false}
  }
  window.addEventListener('pageshow', check);
  document.addEventListener('visibilitychange', check);
  setInterval(check, 5000);
})();
</script>"""


def digest(body):
    return hashlib.sha256(body).hexdigest()


def snapshot(base, receipt):
    """Only allow named, checksum-verified gallery outputs. No filesystem fallback."""
    version = digest(receipt)
    files = {
        "version": ("text/plain", version.encode()),
        "source.json": ("application/json", receipt),
    }
    for name, expected in json.loads(receipt)["outputs"].items():
        if not re.fullmatch(
            r"(?:(?:plot-review/(?:history/)?|coverage/)[a-zA-Z0-9_-]+\.(?:html|png|json|md|csv)"
            r"|plot-review/papers/[a-z0-9_-]+\.(?:pdf|html))",
            name,
        ):
            raise ValueError("Unexpected publication path")
        path = base / name
        if path.resolve() != path:
            raise ValueError("Unexpected link")
        body = path.read_bytes()
        if digest(body) != expected:
            raise ValueError("Partial publication")
        route = name.removeprefix("plot-review/")
        if route in files:
            raise ValueError("Duplicate route")
        if route.endswith(".html"):
            page = body.decode().replace("../coverage/", "coverage/")
            page = page.replace('<a href="../Frontier-guide.html">Open the field guide</a>', "")
            # The archive selector references older snapshots outside this publication.
            page = re.sub(
                r'<details class="review"><summary>Compare earlier windows</summary>',
                "<details hidden><summary>Compare earlier windows</summary>",
                page,
            )
            body = (page + WATCH.replace("VERSION_TOKEN", version)).encode()
        files[route] = (mimetypes.guess_type(name)[0] or "application/octet-stream", body)
    if "index.html" not in files:
        raise ValueError("Missing index")
    return version, {
        key: (
            kind,
            body,
            # Compression belongs to this exact verified body. Drop the cached
            # bytes with the snapshot and never read a file during a request.
            cache(partial(gzip.compress, body, compresslevel=2, mtime=0))
            if len(body) > 2048 and kind not in {"image/png", "application/pdf"}
            else None,
        )
        for key, (kind, body) in files.items()
    }


class Gallery:
    def __init__(self, base, mirror=False):
        self.mirror = mirror
        self.base = base.resolve()
        self.lock = threading.Lock()
        self.current = None
        self.last = None
        self.get()

    def get(self):
        with self.lock:
            try:
                base = self.base
                if self.mirror:
                    version = (base / "current").read_text()
                    if not re.fullmatch("[a-f0-9]{64}", version):
                        raise ValueError("Invalid version")
                    base = base / version
                source = base / "plot-review/source.json"
                stat = source.stat()
                token = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
                if self.last != token:
                    receipt = source.read_bytes()
                    if self.mirror and digest(receipt) != base.name:
                        raise ValueError("Wrong publication")
                    self.current = snapshot(base, receipt)
                    self.last = token
            except (OSError, ValueError, KeyError, TypeError):
                if self.current is None:
                    raise
            return self.current


def progress_bytes(store):
    """Only public counters from the fixed replay panel may cross this boundary."""
    path = store / "replay-progress.json"
    try:
        if path.is_symlink() or path.stat().st_size > 512:
            return None
        data = json.loads(path.read_bytes())
        keys = {"done", "total", "alternatives", "rescues", "risks", "updated"}
        if not isinstance(data, dict) or set(data) != keys | {"status"}:
            return None
        if any(type(data[k]) is not int or not 0 <= data[k] < 2**40 for k in keys):
            return None
        if data["status"] not in ("running", "complete", "stopped"):
            return None
        if not data["rescues"] + data["risks"] <= data["done"] <= data["total"] == 320:
            return None
        return json.dumps(data).encode()
    except (OSError, ValueError):
        return None


def census_progress_bytes(store):
    """Expose bounded public counts for the exhaustive trio study."""
    path = store / "census-progress.json"
    try:
        if path.is_symlink() or path.stat().st_size > 512:
            return None
        data = json.loads(path.read_bytes())
        keys = {"done", "total", "games", "updated", "screened", "field"}
        if not isinstance(data, dict) or set(data) != keys | {"stage"}:
            return None
        if any(type(data[k]) is not int or not 0 <= data[k] < 2**40 for k in keys):
            return None
        limits = {1499784: (1819400, 127358000), 8998704: (10300000, 721000000)}
        if data["field"] not in limits:
            return None
        attempts, battles = limits[data["field"]]
        stages = {
            "preparing",
            "queued",
            "screen",
            "retest",
            "test",
            "complete",
            "failed",
            "stopped",
        }
        if data["field"] == 8998704:
            stages.add("orders")
        if not isinstance(data["stage"], str) or data["stage"] not in stages:
            return None
        if not data["screened"] <= data["field"]:
            return None
        if not data["done"] <= data["total"] <= attempts or data["games"] > battles:
            return None
        return json.dumps(data).encode()
    except (OSError, ValueError):
        return None


def order_trends_bytes(store):
    """Expose only aggregate counts from complete consecutive order blocks."""
    path = store / "order-trends.json"
    try:
        if path.is_symlink() or path.stat().st_size > 512 * 1024:
            return None
        raw = path.read_bytes()
        if len(raw) > 512 * 1024:
            return None
        data = json.loads(raw)
        if not isinstance(data, dict) or set(data) != {"updated", "blocks", "totals"}:
            return None
        if type(data["updated"]) is not int or not 0 <= data["updated"] < 2**40:
            return None
        blocks, totals = data["blocks"], data["totals"]
        if not isinstance(blocks, list) or not 1 <= len(blocks) <= 1465:
            return None
        for i, row in enumerate(blocks):
            n = (i + 1) * 1499784 // 1465 - i * 1499784 // 1465
            if (
                not isinstance(row, list)
                or len(row) != 3
                or any(type(x) is not int for x in row)
                or row[0] != n
                or not 0 <= row[1] <= 6 * n
                or not 0 <= row[2] <= 3 * n
            ):
                return None
        if (
            not isinstance(totals, list)
            or len(totals) != 360
            or any(type(x) is not int or not 0 <= x <= 10**12 for x in totals)
        ):
            return None
        return json.dumps(data).encode()
    except (OSError, ValueError):
        return None


class CensusRates:
    """Sample only the approved counters. Elapsed time includes idle periods."""

    def __init__(self, store):
        self.store = store
        self.samples = deque(maxlen=61)
        self.latest = None

    def tick(self, now):
        if self.samples and 0 <= now - self.samples[-1][0] < 15:
            return
        raw = census_progress_bytes(self.store)
        data = json.loads(raw) if raw else None
        if (
            not data
            or data["stage"] not in {"screen", "retest", "test"}
            or not 0 <= now - data["updated"] <= 600
        ):
            self.samples.clear()
            self.latest = None
            return
        if self.samples:
            last, prev = self.samples[-1]
            if (
                not 0 < now - last <= 60
                or any(data[k] != prev[k] for k in ("field", "stage", "total"))
                or any(data[k] < prev[k] for k in ("done", "games", "updated"))
            ):
                self.samples.clear()
        self.samples.append((now, data))
        while now - self.samples[0][0] > 900:
            self.samples.popleft()
        start, base = self.samples[0]
        seconds = now - start
        self.latest = None
        if seconds >= 180:
            self.latest = json.dumps(
                dict(
                    stage=data["stage"],
                    field=data["field"],
                    asof=now,
                    seconds=seconds,
                    attempts=data["done"] - base["done"],
                    games=data["games"] - base["games"],
                    done=data["done"],
                )
            ).encode()


class GalleryServer(ThreadingHTTPServer):
    def __init__(self, address, gallery):
        self.rates = CensusRates(gallery.base) if gallery.mirror else None
        super().__init__(address, handler(gallery))

    def service_actions(self):
        if self.rates is not None:
            self.rates.tick(int(time.time()))


def handler(gallery):
    practice_slot = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_HEAD(self):
            self.respond(False)

        def do_GET(self):
            self.respond(True)

        def reply(self, status, result):
            body = json.dumps(result, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "private, no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path not in ("/practice", MOUNT + "practice") or not gallery.mirror:
                return self.reply(404, dict(error="Practice requires the private gallery."))
            try:
                settings = json.loads((gallery.base / "practice.json").read_bytes())
                if (
                    not settings.get("origin")
                    or self.headers.get("Origin") != settings["origin"]
                    or self.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin"
                    or self.headers.get("X-Pokemon-Practice") != "1"
                ):
                    return self.reply(403, dict(error="Open practice from the private gallery."))
                if (
                    self.headers.get_content_type() != "application/json"
                    or self.headers.get("Transfer-Encoding")
                    or len(self.headers.get_all("Content-Length", [])) != 1
                    or not 0 < int(self.headers["Content-Length"]) <= 131072
                ):
                    return self.reply(400, dict(error="Expected JSON up to 128 KiB."))
                if not practice_slot.acquire(blocking=False):
                    return self.reply(
                        429, dict(error="A simulation is already running. Try again shortly.")
                    )
                try:
                    from pokemon.practice import simulate

                    self.connection.settimeout(15)
                    raw = self.rfile.read(int(self.headers["Content-Length"]))
                    request = json.loads(raw)
                    result = simulate(
                        request, Path(settings["deps"]), node=settings["node"], web=True
                    )
                finally:
                    practice_slot.release()
            except (UnicodeError, json.JSONDecodeError, RecursionError):
                return self.reply(400, dict(error="Malformed practice request."))
            except ValueError as exc:
                return self.reply(400, dict(error=str(exc)[:450]))
            except RuntimeError:
                return self.reply(
                    503, dict(error="The engine stopped or exceeded 80 seconds. Try fewer battles.")
                )
            except (OSError, KeyError, TypeError):
                return self.reply(
                    503, dict(error="Practice is unavailable. Save the request for local play.")
                )
            self.reply(200, result)

        def respond(self, send_body):
            path = urlsplit(self.path).path
            route = path.removeprefix(MOUNT) if path.startswith(MOUNT) else path.removeprefix("/")
            version, files = gallery.get()
            item = files.get(route or "index.html")
            if route == "replay-progress.json" and gallery.mirror:
                progress = progress_bytes(gallery.base)
                if progress is not None:
                    item = ("application/json", progress, None)
            if route == "census-progress.json":
                progress = census_progress_bytes(gallery.base) if gallery.mirror else None
                item = ("application/json", progress, None) if progress is not None else None
            if route == "order-trends.json":
                trends = order_trends_bytes(gallery.base) if gallery.mirror else None
                item = ("application/json", trends, None) if trends is not None else None
            if route == "census-rates.json":
                rates = getattr(self.server, "rates", None) if gallery.mirror else None
                latest = rates.latest if rates else None
                item = ("application/json", latest, None) if latest else None
            if item is None:
                self.send_error(404)
                return
            kind, body, compressed = item
            use_gzip = compressed is not None and "gzip" in self.headers.get(
                "Accept-Encoding", ""
            ).split(", ")
            payload = compressed() if use_gzip else body
            self.send_response(200)
            self.send_header(
                "Content-Type", kind + ("; charset=utf-8" if kind.startswith("text/") else "")
            )
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "private, no-store")
            self.send_header("X-Build-Rev", version[:16])
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; img-src 'self' data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; base-uri 'self'; frame-ancestors 'none'; form-action 'none'",
            )
            self.send_header("Vary", "Accept-Encoding")
            if use_gzip:
                self.send_header("Content-Encoding", "gzip")
            self.end_headers()
            if send_body:
                self.wfile.write(payload)

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--port", type=int, default=18472)
    parser.add_argument("--mirror", action="store_true")
    args = parser.parse_args()
    with GalleryServer(("127.0.0.1", args.port), Gallery(args.base, args.mirror)) as server:
        print("Serving verified gallery on", server.server_address, flush=True)
        server.serve_forever()
