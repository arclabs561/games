"""Loopback-only human Tower play with bounded disposable engine sessions."""

import argparse
import base64
import json
import selectors
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.national_review import portraits

HERE = Path(__file__).parent
# Third-party art, kept out of the repository. Pages go without it when it is missing.
BANNER = Path.home() / "Data/Pokemon/Assets/tower-reference.png"


def banner():
    if not BANNER.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(BANNER.read_bytes()).decode()


def variants():
    study = json.loads((HERE / "results/p71.json").read_bytes())
    return {
        f"p67-{r['i']}": [
            dict(
                team=b["team"],
                op=b["op"],
                index=j,
                winners=[method for method, winner in r["winners"].items() if winner == j],
                scores=r["test"].get(str(j)),
            )
            for j, b in enumerate(r["builds"])
        ]
        for r in study["rows"]
    }


def rosters():
    rows = []
    for study in ("p67", "p62"):
        data = json.loads((HERE / "results" / f"{study}.json").read_bytes())
        for i, row in enumerate(data["teams"]):
            rows.append(
                dict(
                    id=f"{study}-{i}",
                    label=study.upper() + " · " + " / ".join(m["species"] for m in row["team"]),
                    team=row["team"],
                )
            )
    return rows


class Sessions:
    def __init__(self, root, sim):
        self.root, self.sim = root, sim
        self.teams = rosters()
        self.variants = variants()
        for row in self.teams:
            choices = self.variants.get(row["id"])
            if choices:
                row["team"] = choices[0]["team"]
                row["variants"] = len(choices)
        self.tower = Streak(root)
        self.sessions = {}
        self.lock = threading.RLock()

    def close(self, key):
        s = self.sessions.pop(key, None)
        if s:
            p = s["proc"]
            p.terminate()
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=2)
            for stream in (p.stdin, p.stdout):
                if stream:
                    stream.close()

    def prune(self):
        for key, s in list(self.sessions.items()):
            if time.monotonic() - s["last"] > 900:
                self.close(key)

    def exchange(self, s, msg):
        p = s["proc"]
        if p.poll() is not None:
            raise ValueError("Battle engine stopped")
        assert p.stdin and p.stdout
        p.stdin.write(json.dumps(msg) + "\n")
        p.stdin.flush()
        with selectors.DefaultSelector() as selector:
            selector.register(p.stdout, selectors.EVENT_READ)
            if not selector.select(15):
                raise ValueError("Battle engine timed out")
        line = p.stdout.readline(1_000_001)
        if len(line) > 1_000_000 or not line.endswith("\n"):
            raise ValueError("Invalid engine reply")
        state = json.loads(line)
        if state.get("error"):
            raise ValueError(state["error"])
        s["state"] = state
        s["last"] = time.monotonic()
        return state

    def envelope(self, key):
        s = self.sessions[key]
        state = s["state"]
        ended = state.get("ended", False)
        won = ended and state.get("winner") == "p1"
        finished = ended and (not won or s["index"] == 69)
        return dict(
            session=key,
            winStreak=s["index"] + int(won),
            battleNumber=s["index"] + 1,
            state=state,
            finished=finished,
            canNext=won and not finished,
        )

    def request(self, path, q):
        with self.lock:
            self.prune()
            if path == "/api/start":
                if len(self.sessions) >= 4:
                    raise ValueError("Four sessions are already active. Close one first.")
                choices = {r["id"]: r for r in self.teams}
                if q.get("teamId") not in choices:
                    raise ValueError("Unknown team")
                lead = q.get("lead", 0)
                seed = q.get("seed", "1")
                if (
                    type(lead) is not int
                    or lead not in range(3)
                    or not isinstance(seed, str)
                    or len(seed) > 80
                ):
                    raise ValueError("Invalid lead or seed")
                team = choices[q["teamId"]]["team"]
                options = self.variants.get(q["teamId"])
                build = q.get("build", 0)
                if type(build) is not int or not 0 <= build < (len(options) if options else 1):
                    raise ValueError("Unknown build")
                if options:
                    team = options[build]["team"]
                trial = q.get("trial")
                if trial is not None and (
                    type(trial) is not int or trial not in range(12) or not options
                ):
                    raise ValueError("Invalid confirmation schedule")
                order = [lead, *[i for i in range(3) if i != lead]]
                label = "human-tower-" + seed if trial is None else f"P71-test-{trial}"
                panel = schedule(self.tower, label, 70, streak=True)
                p = subprocess.Popen(
                    ["node", str(HERE / "tower_play.js"), str(self.sim), str(self.root)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                )
                key = uuid.uuid4().hex
                self.sessions[key] = dict(
                    proc=p,
                    panel=panel,
                    team=[team[i] for i in order],
                    index=0,
                    last=time.monotonic(),
                )
                try:
                    self.exchange(
                        self.sessions[key],
                        dict(start=dict(panel[0], team=self.sessions[key]["team"])),
                    )
                except BaseException:
                    self.close(key)
                    raise
                return self.envelope(key)
            key = q.get("session")
            if key not in self.sessions:
                raise ValueError("Unknown or expired session")
            s = self.sessions[key]
            if path == "/api/close":
                self.close(key)
                return dict(closed=True)
            if path == "/api/next":
                if not self.envelope(key)["canNext"]:
                    raise ValueError("Next battle is unavailable")
                s["index"] += 1
                self.exchange(s, dict(start=dict(s["panel"][s["index"]], team=s["team"])))
            elif path == "/api/action":
                choice = q.get("choice")
                if not isinstance(choice, str) or len(choice) > 40:
                    raise ValueError("Invalid action")
                self.exchange(s, dict(choice=choice))
            else:
                raise ValueError("Unknown endpoint")
            return self.envelope(key)


def handler(sessions, port):
    allowed = {f"localhost:{port}", f"127.0.0.1:{port}"}
    pictures = portraits(sessions.root)
    from pokemon.emerald_pool import name
    from pokemon.tower_catalog import catalog

    backs = {}
    for token in {m["species"] for m in catalog(sessions.root)[0].values()}:
        folder = {"UNOWN": "unown/a", "CASTFORM": "castform/normal"}.get(token, token.lower())
        data = (sessions.root / "graphics/pokemon" / folder / "back.png").read_bytes()
        backs[name(token)] = "data:image/png;base64," + base64.b64encode(data).decode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def trusted(self):
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            return (
                host in allowed
                and (origin is None or origin == "http://" + host)
                and (
                    self.headers.get("Sec-Fetch-Site", "same-origin") in ("same-origin", "none")
                    or (
                        self.command == "GET"
                        and self.path == "/"
                        and self.headers.get("Sec-Fetch-Mode") == "navigate"
                    )
                )
            )

        def send(self, data, status=200, kind="application/json"):
            body = data if isinstance(data, bytes) else json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'self'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self.trusted():
                return self.send(dict(error="Local same-origin access required"), 403)
            if self.path == "/":
                return self.send(
                    (HERE / "tower_play.html")
                    .read_bytes()
                    .replace(
                        b"__TOWER__",
                        banner().encode(),
                        1,
                    ),
                    kind="text/html; charset=utf-8",
                )
            if self.path.startswith("/api/builds/"):
                choices = sessions.variants.get(self.path.removeprefix("/api/builds/"))
                if choices is None:
                    return self.send(dict(error="Unknown lineup"), 404)
                return self.send(choices)
            if self.path == "/api/teams":
                return self.send(dict(teams=sessions.teams, portraits=pictures, backs=backs))
            self.send(dict(error="Not found"), 404)

        def do_POST(self):
            if not self.trusted():
                return self.send(dict(error="Local same-origin access required"), 403)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4096 or self.headers.get_content_type() != "application/json":
                    raise ValueError("JSON request required, maximum 4096 bytes")
                self.connection.settimeout(20)
                q = json.loads(self.rfile.read(length))
                if not isinstance(q, dict):
                    raise ValueError("Object required")
                self.send(sessions.request(self.path, q))
            except (ValueError, KeyError, TypeError, TimeoutError, BrokenPipeError) as e:
                self.send(dict(error=str(e)), 400)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    root, sim, _ = verified_inputs(args.deps)
    sessions = Sessions(root, sim)
    done = threading.Event()

    def reap():
        while not done.wait(30):
            with sessions.lock:
                sessions.prune()

    threading.Thread(target=reap, daemon=True).start()
    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler(sessions, args.port)) as server:
            print(f"http://127.0.0.1:{args.port}/", flush=True)
            server.serve_forever()
    finally:
        done.set()
        with sessions.lock:
            for key in list(sessions.sessions):
                sessions.close(key)


if __name__ == "__main__":
    main()
