"""Small web server for the prototype: python -m spendit.server"""
from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import copilot

ROOT = Path(__file__).resolve().parent.parent
STATIC = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css")}
MAX_BODY = 20_000


def clean_state(state) -> dict:
    """The browser holds the state, so check every field before using it."""
    brief = state.get("brief") if isinstance(state, dict) else None
    if not isinstance(brief, dict):
        return {"brief": {}}
    out = {}
    if isinstance(brief.get("goal"), str):
        out["goal"] = brief["goal"][:500]
    budget = brief.get("budget")
    if isinstance(budget, int) and 0 < budget <= 10**10:
        out["budget"] = budget
    out["mode"] = brief.get("mode") if brief.get("mode") in ("balanced", "safe", "reach") else "balanced"
    for key in ("categories", "avoid", "include", "exclude"):
        values = brief.get(key)
        out[key] = [v for v in values if isinstance(v, str)][:50] if isinstance(values, list) else []
    return {"brief": out}


def make_handler(catalog: dict):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, kind: str):
            self.send_response(status)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, status: int = 200):
            self._send(status, json.dumps(data).encode(), "application/json")

        def do_GET(self):
            if self.path == "/api/meta":
                return self._json({"as_of": catalog["as_of"], "creators": len(catalog["creators"]),
                                   "source": catalog.get("source", "not recorded")})
            if self.path in STATIC:
                name, kind = STATIC[self.path]
                return self._send(200, (ROOT / "web" / name).read_bytes(), kind)
            self._send(404, b"Not found", "text/plain")

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= MAX_BODY:
                    return self._json({"error": "Message too long or empty."}, 413)
                data = json.loads(self.rfile.read(length))
                state = clean_state(data.get("state", {}))
                if self.path == "/api/message":
                    text = str(data.get("text", "")).strip()[:500]
                    return self._json(copilot.handle(catalog, state, text))
                if self.path == "/api/reality" and state["brief"].get("budget"):
                    return self._json(copilot.reality(catalog, state))
                self._json({"error": "Unknown request."}, 404)
            except (ValueError, KeyError, TypeError, AttributeError):
                self._json({"error": "I could not read that request."}, 400)

        def log_message(self, *args):
            pass

    return Handler


def main():
    path = Path(os.getenv("CATALOG", ROOT / "artifacts" / "catalog.json"))
    if not path.exists():
        raise SystemExit(f"{path} not found. Build it first: python scripts/train.py --data <posts.csv>")
    catalog = json.loads(path.read_text())
    host, port = os.getenv("HOST", "127.0.0.1"), int(os.getenv("PORT", "8000"))
    print(f"Open http://{host}:{port}")
    ThreadingHTTPServer((host, port), make_handler(catalog)).serve_forever()


if __name__ == "__main__":
    main()
