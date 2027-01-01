"""Small web server (Python standard library only) for the browser GUI and JSON API.

Routes
  GET  /                      GUI
  GET  /static/<file>         GUI assets
  GET  /stream.mjpg           live annotated video (MJPEG); only encoded while someone watches
  GET  /frame.jpg             newest camera picture without any drawing (for calibration)
  GET  /api/status            live status
  GET  /api/config            editable settings
  POST /api/config            {section: {key: value}} -> saves config.json
  POST /api/calibration       {"points": [[x,y], ...]}  (normalised 0..1, [] clears)
  POST /api/monitor           {"on": true|false}
  POST /api/gc/check          test the TCP connection to the GameController (sends no goal)
  GET  /api/events            goal events, newest first
  GET  /api/events/<id>/<n>.jpg
  POST /api/events/clear
  POST /api/restart           restart the service (systemd or run.sh brings it back)
"""

import json
import logging
import mimetypes
import os
import re
import socket
import socketserver
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2

log = logging.getLogger("web")

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


class _Server(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        server_version = "GoalDetector"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # keep the console quiet
            log.debug("%s %s", self.address_string(), fmt % args)

        # ---------------- helpers
        def _send(self, code, body, ctype="application/json", extra=None):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode("utf-8")
            elif isinstance(body, str):
                body = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json_body(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > 1024 * 1024:
                raise ValueError("request too large")
            raw = self.rfile.read(n) if n else b"{}"
            return json.loads(raw.decode("utf-8") or "{}")

        def _file(self, path):
            if not path or not os.path.isfile(path):
                return self._send(404, {"error": "not found"})
            ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
            with open(path, "rb") as f:
                self._send(200, f.read(), ctype)

        # ---------------- GET
        def do_GET(self):
            p = self.path.split("?")[0]
            try:
                if p in ("/", "/index.html"):
                    return self._file(os.path.join(STATIC_DIR, "index.html"))
                if p == "/favicon.ico":
                    return self._send(204, b"", "image/x-icon")
                if p.startswith("/static/"):
                    name = os.path.basename(p)
                    return self._file(os.path.join(STATIC_DIR, name))
                if p == "/stream.mjpg":
                    return self._stream()
                if p == "/frame.jpg":
                    return self._frame()
                if p == "/api/status":
                    return self._send(200, app.pipeline.status())
                if p == "/api/config":
                    return self._send(200, app.store.file_config())
                if p == "/api/events":
                    return self._send(200, app.pipeline.events.list())
                m = re.match(r"^/api/events/(\d+)/(\d+)\.jpg$", p)
                if m:
                    return self._file(app.pipeline.events.frame_path(m.group(1), m.group(2)))
                self._send(404, {"error": "not found"})
            except (BrokenPipeError, ConnectionResetError, socket.timeout):
                pass

        def _frame(self):
            try:
                frame = app.pipeline.ring[-1][0]
            except IndexError:
                return self._send(503, {"error": "no camera picture yet"})
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if not ok:
                return self._send(500, {"error": "could not encode the picture"})
            self._send(200, buf.tobytes(), "image/jpeg")

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            pipe = app.pipeline
            with app.lock:
                pipe.stream_clients += 1
            seq = 0
            try:
                while not app.stopping.is_set():
                    jpeg, new_seq = pipe.wait_jpeg(seq, timeout=2.0)
                    if jpeg is None or new_seq == seq:
                        continue
                    seq = new_seq
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, socket.timeout, OSError):
                pass
            finally:
                with app.lock:
                    pipe.stream_clients -= 1
                self.close_connection = True

        # ---------------- POST
        def do_POST(self):
            p = self.path.split("?")[0]
            try:
                body = self._json_body()
            except ValueError as e:
                return self._send(400, {"error": "bad request: %s" % e})
            try:
                if p == "/api/config":
                    changed, restart = app.store.update(body)
                    return self._send(200, {"ok": True, "changed": ["%s.%s" % c for c in changed],
                                            "restart_required": restart})
                if p == "/api/calibration":
                    data = app.store.set_calibration(body.get("points") or [])
                    if app.pipeline.logic.armed:
                        app.pipeline.set_armed(True)  # re-lock with the new zone
                    return self._send(200, {"ok": True, "calibration": data})
                if p == "/api/monitor":
                    app.pipeline.set_armed(bool(body.get("on")))
                    return self._send(200, {"ok": True, "armed": app.pipeline.logic.armed})
                if p == "/api/gc/check":
                    return self._send(200, app.pipeline.check_gc())
                if p == "/api/events/clear":
                    app.pipeline.events.clear()
                    return self._send(200, {"ok": True})
                if p == "/api/restart":
                    self._send(200, {"ok": True})
                    threading.Timer(0.5, app.on_restart).start()
                    return
                self._send(404, {"error": "not found"})
            except ValueError as e:
                self._send(400, {"error": str(e)})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                log.exception("request failed")
                self._send(500, {"error": str(e)})

    return Handler


class WebServer(object):
    def __init__(self, store, pipeline, on_restart):
        self.store = store
        self.pipeline = pipeline
        self.on_restart = on_restart
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.httpd = None
        self.thread = None

    def start(self):
        w = self.store.get()["web"]
        self.httpd = _Server((w["host"], int(w["port"])), _make_handler(self))
        self.thread = threading.Thread(target=self.httpd.serve_forever, name="web", daemon=True)
        self.thread.start()
        log.info("GUI ready: http://%s:%s/", _guess_ip() if w["host"] in ("0.0.0.0", "") else w["host"], w["port"])

    def stop(self):
        self.stopping.set()
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()


def _guess_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"
