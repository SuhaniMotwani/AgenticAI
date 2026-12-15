"""D6d: PUT, DELETE and PATCH (and OPTIONS) have no route. The server drains the unused request body
with the POST rules (D6c) and then sends the standard library's own 501 reply, unchanged, so the
connection is never reset before the client has read it (Windows: WinError 10053/10054).
No real model is loaded; no file is written."""

from __future__ import annotations

import http.client
import json
import socket
import threading
from pathlib import Path
from typing import Any

import pytest

from vaani.demo import server as S

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "demo" / "web"
CONFIGS = ROOT / "configs"
LOOPS = 30
BODY = json.dumps({"kind": "fuzz", "pad": "x" * 2000}).encode("utf-8")  # a real body the server does not use


@pytest.fixture
def port():
    sess = S.Session(S.SessionInfo("replay", None, notes=["test stand-in"]), lambda e, s: None)
    srv = S.make_server(0, sess, WEB, ROOT / "demo" / "no-scenes.json", configs_dir=CONFIGS, probe=False)
    srv.realtime = False
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    yield srv.server_address[1]
    for s in srv.all_sessions():
        s.stop()
    srv.shutdown()
    srv.server_close()


def send(port: int, method: str, path: str = "/probe", body: bytes = BODY) -> tuple[int, str, str]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        c.request(method, path, body=body, headers={"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, r.read().decode("utf-8", "replace"), r.getheader("Connection") or ""
    finally:
        c.close()


@pytest.mark.parametrize("method", ["PUT", "DELETE", "PATCH"])
def test_a_method_with_a_body_is_a_clean_501_every_time(port: int, method: str) -> None:
    for i in range(LOOPS):  # a connection error raises here and fails the test
        status, text, conn = send(port, method)
        assert status == 501, (method, i, status)
        assert f"Unsupported method ('{method}')" in text  # the standard library's text, unchanged
        assert conn.lower() == "close"


def test_options_with_a_body_is_a_clean_501(port: int) -> None:
    status, text, _ = send(port, "OPTIONS", "/")
    assert status == 501 and "Unsupported method ('OPTIONS')" in text


def test_a_body_above_the_cap_is_not_read_and_the_reply_says_connection_close(port: int) -> None:
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:  # headers only, a huge declared body
        s.sendall((f"PUT /probe HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                   f"Content-Length: {S.DRAIN_MAX_BYTES + 1}\r\n\r\n").encode("ascii"))
        head = b""
        while b"</html>" not in head:
            part = s.recv(4096)
            if not part:
                break
            head += part
    assert head.startswith(b"HTTP/1.1 501") and b"Connection: close" in head, head
