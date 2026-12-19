"""StreamX web application exposing the recommender over HTTP.

Built on the Python standard library only (``http.server``) so the project has
no web-framework dependency: the Docker image needs just torch + numpy, and the
container cannot break because of a missing or mismatched framework package.

Run with:
    python -m app.server                      # http://127.0.0.1:8000
    python -m app.server --host 0.0.0.0 --port 9000
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import posixpath
import re
import sys
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from src.config import ROOT
from src.recommender import Recommender

STATIC_DIR = Path(__file__).resolve().parent / "static"
FIGURES_DIR = ROOT / "docs" / "figures"

_REC: Recommender | None = None


def get_recommender() -> Recommender:
    """Load the checkpoint lazily, on the first request."""
    global _REC
    if _REC is None:
        _REC = Recommender()
    return _REC


class StreamXHandler(BaseHTTPRequestHandler):
    server_version = "StreamX/1.0"
    protocol_version = "HTTP/1.1"

    # ---------------------------------------------------------------- output
    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, base: Path, rel: str) -> None:
        # Resolve and make sure the target stays inside the base directory.
        target = (base / rel).resolve()
        try:
            target.relative_to(base.resolve())
        except ValueError:
            self._send_json({"error": "forbidden"}, 403)
            return
        if not target.is_file():
            self._send_json({"error": "not found"}, 404)
            return

        data = target.read_bytes()
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in {"application/javascript", "application/json"}:
            ctype += "; charset=utf-8"

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt: str, *args) -> None:
        sys.stdout.write("[http] " + (fmt % args) + "\n")
        sys.stdout.flush()

    # ---------------------------------------------------------------- routing
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query)

        try:
            if path == "/" or path == "/index.html":
                self._send_file(STATIC_DIR, "index.html")
            elif path.startswith("/static/"):
                self._send_file(STATIC_DIR, self._safe_rel(path[len("/static/"):]))
            elif path.startswith("/docs/figures/"):
                self._send_file(FIGURES_DIR, self._safe_rel(path[len("/docs/figures/"):]))
            elif path.startswith("/api/"):
                self._handle_api(path, query)
            else:
                self._send_json({"error": "not found"}, 404)
        except BrokenPipeError:
            pass
        except Exception as exc:  # pragma: no cover - defensive
            traceback.print_exc()
            self._send_json({"error": f"internal error: {exc}"}, 500)

    @staticmethod
    def _safe_rel(rel: str) -> str:
        rel = posixpath.normpath("/" + rel).lstrip("/")
        return rel.replace("\\", "/")

    # -------------------------------------------------------------------- API
    def _handle_api(self, path: str, query: dict) -> None:
        def arg(name: str, default: str = "") -> str:
            return query.get(name, [default])[0]

        rec = get_recommender()

        if path == "/api/health":
            self._send_json({"status": "ok", "model": "NeuMF",
                             "users": rec.n_users, "items": rec.n_items})
            return

        if path == "/api/overview":
            self._send_json(rec.overview())
            return

        if path == "/api/recommend":
            try:
                user_id = int(arg("user_id", ""))
            except ValueError:
                self._send_json({"error": "user_id must be an integer"}, 400)
                return
            top_n = _clamp_int(arg("top_n", "10"), 1, 50, 10)
            include_seen = arg("include_seen", "0") == "1"
            try:
                self._send_json(rec.recommend(user_id, top_n=top_n,
                                              include_seen=include_seen))
            except KeyError as exc:
                self._send_json({"error": str(exc)}, 404)
            return

        m = re.fullmatch(r"/api/user/(\d+)/history", path)
        if m:
            user_id = int(m.group(1))
            limit = _clamp_int(arg("limit", "60"), 1, 500, 60)
            try:
                self._send_json(rec.user_history(user_id, limit=limit))
            except KeyError as exc:
                self._send_json({"error": str(exc)}, 404)
            return

        if path == "/api/movies/search":
            q = arg("q", "")
            limit = _clamp_int(arg("limit", "20"), 1, 100, 20)
            self._send_json({"query": q, "results": rec.search_movies(q, limit=limit)})
            return

        if path == "/api/movies/popular":
            limit = _clamp_int(arg("limit", "24"), 1, 100, 24)
            self._send_json({"results": rec.popular_movies(limit=limit)})
            return

        m = re.fullmatch(r"/api/movie/(\d+)", path)
        if m:
            try:
                self._send_json(rec.movie_detail(int(m.group(1))))
            except KeyError as exc:
                self._send_json({"error": str(exc)}, 404)
            return

        if path == "/api/random-user":
            self._send_json({"user_id": rec.random_user()})
            return

        self._send_json({"error": "not found"}, 404)


def _clamp_int(raw: str, lo: int, hi: int, default: int) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, value))


def main() -> None:
    ap = argparse.ArgumentParser(description="StreamX recommender web UI")
    ap.add_argument("--host", default=os.environ.get("STREAMX_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("STREAMX_PORT", "8000")))
    args = ap.parse_args()

    # Fail fast with a clear message if the checkpoint is missing.
    get_recommender()

    httpd = ThreadingHTTPServer((args.host, args.port), StreamXHandler)
    print(f"StreamX UI listening on http://{args.host}:{args.port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", flush=True)
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
