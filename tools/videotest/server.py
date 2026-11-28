#!/usr/bin/env python3
"""Video upload test page + same-origin proxy to OpenAI-compatible endpoints.

Stdlib only. Serves index.html and forwards POST /proxy and GET /models to the
chosen endpoint. Every /v1/* path (GET, POST, PUT, PATCH, DELETE, OPTIONS) is
an OpenAI-compatible pass-through to the "home" endpoint (base URL
https://<host>/v1). Streaming replies (text/event-stream, or no
Content-Length) are relayed chunk by chunk and flushed at once, so
"stream": true works. API keys come from env VIDEOTEST_KEY_<NAME> (never files) or,
for the "custom" endpoint, the X-Custom-Key request header (held in memory only).
Request/response bodies are never logged. Redirects are not followed.
"""
import http.client
import json
import os
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_BODY = 200 * 1024 * 1024
TIMEOUT = 300
PORT = int(os.environ.get("VIDEOTEST_PORT", "18810"))
# OpenAI-style paths (with or without a trailing slash) forwarded to "home".
V1_ENDPOINT = {"endpoint": ["home"]}
READ_CHUNK = 64 * 1024


# Optional, read on every request: {"<name>": {"base": "http(s)://..."}}.
# Beats VIDEOTEST_BASE_<NAME>, which beats endpoints.json. Not in git.
OVERRIDE_FILE = os.path.join(HERE, "endpoints.override.json")


class OverrideError(ValueError):
    """endpoints.override.json exists but is unusable (never fall back)."""


def _http_base(base):
    u = urllib.parse.urlsplit(base) if isinstance(base, str) else None
    return bool(u and u.scheme in ("http", "https") and u.hostname)


def load_overrides():
    """Return {name: base} from OVERRIDE_FILE ({} if it does not exist)."""
    try:
        with open(OVERRIDE_FILE) as f:
            raw = f.read()
    except FileNotFoundError:
        return {}
    except OSError as e:
        reason = "unreadable (%s)" % type(e).__name__
    else:
        try:
            ov = json.loads(raw)
        except ValueError:
            ov, reason = None, "not valid JSON"
        else:
            reason = None
            if not isinstance(ov, dict):
                reason = "top level must be an object"
            else:
                out = {}
                for n, v in ov.items():
                    if not isinstance(v, dict):
                        reason = "entry %r must be an object" % n
                        break
                    b = v.get("base")
                    if b is None:
                        continue
                    if not _http_base(b):
                        reason = "base for %r must be an http(s) URL" % n
                        break
                    out[n] = b
                if reason is None:
                    return out
    msg = "endpoints.override.json invalid: " + reason
    sys.stderr.write("videotest: %s\n" % msg)  # never the file content
    raise OverrideError(msg)


def load_endpoints():
    with open(os.path.join(HERE, "endpoints.json")) as f:
        eps = json.load(f)
    # VIDEOTEST_BASE_<NAME> overrides a preset's base URL (e.g. in a container).
    for n, v in eps.items():
        o = os.environ.get("VIDEOTEST_BASE_" + n.upper().replace("-", "_"))
        if o and v.get("base") is not None:
            v["base"] = o
    # endpoints.override.json beats both (a rental relay writes/deletes it).
    for n, b in load_overrides().items():
        if n in eps:
            eps[n]["base"] = b
    return eps


def resolve(ep_name, query, headers):
    """Return (scheme, host, port, path_prefix, key) or raise ValueError."""
    eps = load_endpoints()
    if ep_name not in eps:
        raise ValueError("unknown endpoint")
    base = eps[ep_name].get("base")
    key = os.environ.get("VIDEOTEST_KEY_" + ep_name.upper().replace("-", "_"))
    if base is None:  # user-supplied
        base = (query.get("base") or [""])[0]
        key = headers.get("X-Custom-Key") or key
    u = urllib.parse.urlsplit(base)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError("base URL must be http(s)")
    port = u.port or (443 if u.scheme == "https" else 80)
    return u.scheme, u.hostname, port, u.path.rstrip("/"), key


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "videotest/1"

    def log_message(self, fmt, *args):  # request line only, never bodies
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _err(self, code, msg):
        self._send(code, json.dumps({"error": {"message": msg}}))

    def do_GET(self):
        u = urllib.parse.urlsplit(self.path)
        q = urllib.parse.parse_qs(u.query)
        if u.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if u.path == "/app.js":
            with open(os.path.join(HERE, "app.js"), "rb") as f:
                return self._send(200, f.read(), "text/javascript; charset=utf-8")
        if u.path == "/endpoints":
            try:
                eps = load_endpoints()
            except OverrideError as e:
                return self._err(502, str(e))
            return self._send(200, json.dumps(
                [{"name": n, "custom": v.get("base") is None} for n, v in eps.items()]))
        if u.path == "/models":
            return self._forward("GET", "/models", q, None)
        if self._is_v1(u.path):
            return self._v1("GET")
        self._err(404, "not found")

    def do_POST(self):
        u = urllib.parse.urlsplit(self.path)
        if self._is_v1(u.path):
            return self._v1("POST")
        if u.path != "/proxy":
            return self._err(404, "not found")
        q = urllib.parse.parse_qs(u.query)
        try:
            n = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self._err(411, "Content-Length required")
        if n > MAX_BODY:
            return self._err(413, "body exceeds %d MB" % (MAX_BODY >> 20))
        self._forward("POST", "/chat/completions", q, n)

    def do_PUT(self):
        self._v1_or_404("PUT")

    def do_PATCH(self):
        self._v1_or_404("PATCH")

    def do_DELETE(self):
        self._v1_or_404("DELETE")

    def do_OPTIONS(self):
        self._v1_or_404("OPTIONS")

    @staticmethod
    def _is_v1(path):
        return path == "/v1" or path.startswith("/v1/")

    def _v1_or_404(self, method):
        if self._is_v1(urllib.parse.urlsplit(self.path).path):
            return self._v1(method)
        self._err(404, "not found")

    def _v1(self, method):
        """Pass /v1/<rest> to the "home" endpoint as <base>/<rest>. The
        request body (if any) is read into memory first, capped at MAX_BODY."""
        u = urllib.parse.urlsplit(self.path)
        sub = u.path[len("/v1"):].rstrip("/")
        if u.query:
            sub += "?" + u.query
        cl = self.headers.get("Content-Length")
        if cl is None:
            if method in ("POST", "PUT", "PATCH"):
                return self._err(411, "Content-Length required")
            body = None
        else:
            try:
                n = int(cl)
            except ValueError:
                return self._err(411, "Content-Length required")
            if n > MAX_BODY:
                return self._err(413, "body exceeds %d MB" % (MAX_BODY >> 20))
            body = self.rfile.read(n)
            if len(body) < n:
                return self._err(400, "client closed during upload")
        if body is not None and u.path.rstrip("/") == "/v1/chat/completions":
            try:
                json.loads(body)
            except ValueError:
                return self._err(400, "body must be JSON")
        self._forward(method, sub, V1_ENDPOINT, None if body is None else len(body), body,
                      ctype=self.headers.get("Content-Type", "application/json"),
                      accept=self.headers.get("Accept", "application/json"))

    def _forward(self, method, sub, q, length, body=None,
                 ctype="application/json", accept="application/json"):
        """Forward to the endpoint named in q. The request body is streamed
        from the client (length bytes) unless it was already read (body).
        A streaming reply is relayed chunk by chunk; any other reply is read
        whole and sent with a Content-Length."""
        try:
            scheme, host, port, prefix, key = resolve(
                (q.get("endpoint") or [""])[0], q, self.headers)
        except ValueError as e:
            if length and body is None:  # drain so the connection stays sane
                self.rfile.read(length)
            return self._err(502 if isinstance(e, OverrideError) else 400, str(e))
        cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        conn = cls(host, port, timeout=TIMEOUT)
        started = False
        try:
            conn.putrequest(method, prefix + sub)
            conn.putheader("Accept", accept)
            if key:
                conn.putheader("Authorization", "Bearer " + key)
            if length is not None:
                conn.putheader("Content-Type", ctype)
                conn.putheader("Content-Length", str(length))
            conn.endheaders()
            if body is not None:
                conn.send(body)
            left = 0 if body is not None else (length or 0)
            while left:  # stream-forward in chunks, no full buffering
                chunk = self.rfile.read(min(1 << 20, left))
                if not chunk:
                    raise ConnectionError("client closed during upload")
                conn.send(chunk)
                left -= len(chunk)
            r = conn.getresponse()  # 3xx are returned as-is, not followed
            rtype = r.getheader("Content-Type", "application/json")
            if rtype.lower().startswith("text/event-stream") or r.getheader("Content-Length") is None:
                started = True  # headers go out now; no 502 after this point
                return self._relay(r, rtype)
            data = r.read()
            self._send(r.status, data, rtype)
        except Exception as e:
            if started:
                return
            try:
                self._err(502, "upstream error: %s" % type(e).__name__ + (": %s" % e if str(e) else ""))
            except Exception:
                pass
        finally:
            conn.close()  # also drops the upstream stream if the client left

    def _relay(self, r, rtype):
        """Send r's body as it arrives, flushing each piece. HTTP/1.1 clients
        get chunked encoding; HTTP/1.0 clients get the raw body and a close."""
        chunked = self.request_version != "HTTP/1.0"
        self.send_response(r.status)
        self.send_header("Content-Type", rtype)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        if chunked:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        try:
            while True:
                piece = r.read1(READ_CHUNK)  # returns as soon as any bytes arrive
                if not piece:
                    break
                if chunked:
                    piece = b"%x\r\n%s\r\n" % (len(piece), piece)
                self.wfile.write(piece)
                self.wfile.flush()
            if chunked:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
        except (OSError, http.client.HTTPException):
            # Client went away or upstream broke mid-stream: stop, and make
            # sure this connection is not reused with a half-sent body.
            self.close_connection = True


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    srv.daemon_threads = True
    print("videotest listening on 0.0.0.0:%d" % PORT, flush=True)
    srv.serve_forever()
