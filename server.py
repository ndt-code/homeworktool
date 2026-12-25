"""
Localhost HTTP server for ImageSearch Solver.
Loads API keys & provider settings from .env (never exposed to frontend).
"""

import argparse
import json
import mimetypes
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

from providers import ProviderError, extract_keywords, run_ocr, solve_problem
from rate_limiter import consume_solve_quota, get_quota_status

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


def load_dotenv(env_path: Path) -> None:
    """Load key=value pairs from .env into os.environ if not already set."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


class AppHandler(BaseHTTPRequestHandler):
    server_version = "ImageSearchSolver/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[HTTP] {self.address_string()} - {format % args}")

    def _send_json(self, status_code: int, data: Dict[str, Any]) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        if length > 25 * 1024 * 1024:
            raise ProviderError("Payload too large (max 25MB).", 413)
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            raise ProviderError("Invalid JSON payload.", 400)

    def _serve_static(self, rel_path: str) -> None:
        clean = rel_path.split("?", 1)[0].lstrip("/")
        if not clean:
            clean = "index.html"
        target = (STATIC_DIR / clean).resolve()
        if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
            self._send_json(404, {"error": "Resource not found."})
            return

        mime, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".js":
            mime = "application/javascript; charset=utf-8"
        elif target.suffix == ".css":
            mime = "text/css; charset=utf-8"
        elif target.suffix == ".html":
            mime = "text/html; charset=utf-8"

        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/api/health":
            self._send_json(200, {"status": "ok"})
            return
        if self.path == "/api/quota":
            self._send_json(200, get_quota_status())
            return
        self._serve_static(self.path)

    def do_POST(self) -> None:
        try:
            body = self._read_json_body()

            if self.path == "/api/ocr":
                result = run_ocr(
                    image_base64=body.get("imageBase64", ""),
                    mime_type=body.get("mimeType", "image/png"),
                )
                self._send_json(200, result)
                return

            if self.path == "/api/keywords":
                result = extract_keywords(text=body.get("text", ""))
                self._send_json(200, result)
                return

            if self.path == "/api/solve":
                status = get_quota_status()
                if status["remaining"] <= 0:
                    raise ProviderError(
                        f"Solve limit reached ({status['limit']}/{status['limit']}). Try again later.",
                        429,
                    )
                result = solve_problem(
                    text=body.get("text", ""),
                    keywords=body.get("keywords", ""),
                    image_base64=body.get("imageBase64", ""),
                    mime_type=body.get("mimeType", "image/jpeg"),
                )
                result["quota"] = consume_solve_quota()
                self._send_json(200, result)
                return

            self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})
        except ProviderError as e:
            self._send_json(e.status_code, {"error": e.message})
        except Exception as e:
            self._send_json(500, {"error": f"Internal server error: {e}"})


def main() -> None:
    load_dotenv(BASE_DIR / ".env")

    parser = argparse.ArgumentParser(description="ImageSearch Solver Server")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")))
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), AppHandler)
    print(f"Server running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()


if __name__ == "__main__":
    main()
