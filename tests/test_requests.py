"""Malformed requests are answered, never dropped; a busy port is said plainly."""

import http.client
import json
from pathlib import Path
import shutil
import socket
import tempfile
import threading
import unittest
from unittest import mock

from zimage_consumer import server
from zimage_consumer.engine import Request
from zimage_consumer.server import App, Handler, ThreadingHTTPServer

GOOD = {"prompt": "a cat", "width": 256, "height": 256, "seed": 1, "vram_gib": 5.0, "ram_gib": 8.0, "mode": "exact"}


class Malformed(unittest.TestCase):
    def test_refused_with_a_value_error(self):
        for change in ({"prompt": 123}, {"prompt": None}, {"prompt": ["a"]}, {"prompt": "  "},
                       {"ram_gib": "inf"}, {"ram_gib": float("inf")}, {"vram_gib": "nan"}, {"vram_gib": float("nan")},
                       {"ram_gib": True}, {"ram_gib": "abc"}, {"vram_gib": 0}, {"vram_gib": -1},
                       {"mode": 1}, {"mode": "fast"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                Request.from_dict({**GOOD, **change})
        for data in ([GOOD], "a cat", 7, None):
            with self.subTest(data=data), self.assertRaises(ValueError):
                Request.from_dict(data)

    def test_good_requests_still_pass(self):
        self.assertEqual(Request.from_dict(GOOD).ram_gib, 8.0)
        self.assertEqual(Request.from_dict({**GOOD, "ram_gib": "8", "vram_gib": 5}).vram_gib, 5.0)


class Endpoints(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        app = App.__new__(App)
        app.engine = mock.Mock()
        app.engine.plan.side_effect = RuntimeError("a bug below")
        app.out = self.tmp
        app.queue, app.recent, app.current = [], [], None
        app.changed = threading.Condition()
        app.notify = lambda: None
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        for patch in (mock.patch.object(Handler, "app", app, create=True),
                      mock.patch.object(Handler, "hosts", {f"127.0.0.1:{self.port}"}, create=True)):
            patch.start()
            self.addCleanup(patch.stop)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def post(self, path, body):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        connection.request("POST", path, data, {"Content-Type": "application/json"})
        response = connection.getresponse()
        answer = json.loads(response.read())
        connection.close()
        return response.status, answer

    def test_malformed_requests_get_400(self):
        for path, body in (("/api/generate", {**GOOD, "prompt": 123}), ("/api/plan", {**GOOD, "prompt": 123}),
                           ("/api/generate", b'{"prompt": "a cat", "ram_gib": Infinity}'),
                           ("/api/plan", b'{"prompt": "a cat", "ram_gib": NaN}'),
                           ("/api/generate", [GOOD]), ("/api/plan", [GOOD]),
                           ("/api/cancel", b'{"job": Infinity}'), ("/api/cancel", {"job": "x"}),
                           ("/api/cancel", {}), ("/api/generate", b"{not json")):
            with self.subTest(path=path, body=body):
                status, answer = self.post(path, body)
                self.assertEqual(status, 400)
                self.assertTrue(answer["error"])

    def test_a_bug_is_answered_with_500(self):
        status, answer = self.post("/api/plan", GOOD)
        self.assertEqual(status, 500)
        self.assertIn("a bug below", answer["error"])


class BusyPort(unittest.TestCase):
    def refused(self, taken, port):
        make_engine = mock.Mock()
        bound = AssertionError("the server bound a port in use")  # fail at once, never serve
        try:
            with mock.patch.object(server, "App"), mock.patch.object(server.Server, "serve_forever", side_effect=bound), \
                    mock.patch.object(server.webbrowser, "open"), self.assertRaises(SystemExit) as stop:
                server.serve(make_engine, "127.0.0.1", port, out=tempfile.gettempdir())
        finally:
            taken.close() if hasattr(taken, "close") else taken.server_close()
        self.assertIn(f"--port {port + 1}", str(stop.exception.code))
        self.assertIn("start.bat", str(stop.exception.code))
        make_engine.assert_not_called()  # nothing built for a port it cannot have

    def test_a_busy_port_says_what_to_do(self):
        taken = socket.socket()
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        self.refused(taken, taken.getsockname()[1])

    def test_another_python_http_server_on_the_port(self):
        # The standard library's server sets SO_REUSEADDR: on Windows a second one with it
        # would bind the same port without an error.
        from http.server import BaseHTTPRequestHandler
        taken = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
        self.refused(taken, taken.server_address[1])

    def test_a_running_server_keeps_its_port(self):
        from http.server import BaseHTTPRequestHandler
        ours = server.Server(("127.0.0.1", 0), BaseHTTPRequestHandler)
        try:
            with self.assertRaises(OSError):
                ThreadingHTTPServer(("127.0.0.1", ours.server_address[1]), BaseHTTPRequestHandler).server_close()
        finally:
            ours.server_close()


class ClosedByThePage(unittest.TestCase):
    """0.2.0's laptop acceptance: each reload of the page while it polled printed a
    30-line ConnectionAbortedError traceback in the start.bat window."""

    def errors(self, error):
        import contextlib
        import io
        from http.server import BaseHTTPRequestHandler
        ours = server.Server(("127.0.0.1", 0), BaseHTTPRequestHandler)
        printed = io.StringIO()
        try:
            with contextlib.redirect_stderr(printed):
                try:
                    raise error
                except Exception:
                    ours.handle_error(None, ("127.0.0.1", 1))
        finally:
            ours.server_close()
        return printed.getvalue()

    def test_a_connection_the_page_closed_is_not_printed(self):
        for error in (ConnectionAbortedError(10053, "aborted"), ConnectionResetError(), BrokenPipeError()):
            self.assertEqual(self.errors(error), "", type(error).__name__)

    def test_other_errors_still_are(self):
        self.assertIn("ValueError: a bug", self.errors(ValueError("a bug")))


if __name__ == "__main__":
    unittest.main()
