"""Tiny stdlib web server for the live dashboard."""
from __future__ import annotations
import json
import os
import threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

HERE = os.path.dirname(__file__)


def serve(runner, host="127.0.0.1", port=8000):
    html = open(os.path.join(HERE, "static", "index.html"), "rb").read()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, html, "text/html; charset=utf-8")
            elif self.path.startswith("/api/state"):
                self._send(200, json.dumps(runner.state(), default=str).encode())
            else:
                self._send(404, b"{}")

        def do_POST(self):
            if self.path != "/api/cmd":
                return self._send(404, b"{}")
            n = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                res = runner.command(body.get("cmd"), body.get("arg"))
            except Exception as ex:
                res = {"ok": False, "error": repr(ex)}
            self._send(200, json.dumps(res).encode())

    srv = ThreadingHTTPServer((host, port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
