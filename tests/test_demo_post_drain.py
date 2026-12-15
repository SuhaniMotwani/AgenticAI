"""D6c: a refused POST is answered cleanly. The server reads and discards the unused request body
before an early refusal, so closing the connection never resets it before the client has read the
reply (Windows: ConnectionAbortedError, WinError 10053). Status codes and texts are unchanged.
No real model is loaded; no file is written."""

from __future__ import annotations

import http.client
import json
import socket
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from vaani.demo import server as S

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "demo" / "web"
CONFIGS = ROOT / "configs"
LOOPS = 30
BODY = json.dumps({"kind": "fuzz", "pad": "x" * 2000}).encode("utf-8")  # a real body the server does not use


@pytest.fixture
def serve():
    made: list[S.DemoServer] = []

    def start(*, probe: bool, browser: Any = None) -> S.DemoServer:
        sess = S.Session(S.SessionInfo("replay", None, notes=["test stand-in"]), lambda e, s: None)
        srv = S.make_server(0, sess, WEB, ROOT / "demo" / "no-scenes.json", browser=browser, configs_dir=CONFIGS,
                            probe=probe)
        srv.realtime = False
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        made.append(srv)
        return srv

    yield start
    for srv in made:
        for s in srv.all_sessions():
            s.stop()
        srv.shutdown()
        srv.server_close()


def post(port: int, path: str, *, token: str | None, origin: str | None, body: bytes = BODY) -> tuple[int, dict, str]:
    h = {"Content-Type": "application/json"}
    if origin is not None:
        h["Origin"] = origin
    if token is not None:
        h[S.TOKEN_HEADER] = token
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        c.request("POST", path, body=body, headers=h)
        r = c.getresponse()
        return r.status, json.loads(r.read()), r.getheader("Connection") or ""
    finally:
        c.close()


def loop(port: int, path: str, expected: int, code: str, **kw: Any) -> None:
    for i in range(LOOPS):  # a connection error raises here and fails the test
        status, d, _ = post(port, path, **kw)
        assert status == expected and d.get("code") == code, (path, i, status, d)


def test_probe_off_is_a_clean_404_every_time(serve: Any) -> None:
    port = serve(probe=False).server_address[1]
    loop(port, "/probe", 404, "off", token="", origin=f"http://127.0.0.1:{port}")
    status, d, _ = post(port, "/probe", token="", origin=f"http://127.0.0.1:{port}")
    assert d["error"] == S.PROBE_OFF  # the text is unchanged


def test_probe_wrong_token_is_a_clean_403_every_time(serve: Any) -> None:
    port = serve(probe=True).server_address[1]
    loop(port, "/probe", 403, "refused", token="wrong", origin=f"http://127.0.0.1:{port}")


def test_probe_wrong_origin_is_a_clean_403_every_time(serve: Any) -> None:
    srv = serve(probe=True)
    port = srv.server_address[1]
    loop(port, "/probe", 403, "refused", token=srv.probe_token, origin="http://example.invalid")


def test_another_route_with_a_wrong_token_is_a_clean_403_every_time(serve: Any) -> None:
    hub = SimpleNamespace(token="t" * 43)  # stands in for the browser-input hub (only its token is read)
    port = serve(probe=False, browser=hub).server_address[1]
    loop(port, "/live/chunk", 403, "refused", token="wrong", origin=f"http://127.0.0.1:{port}")


def test_unknown_post_path_is_a_clean_404_and_keeps_the_connection_usable(serve: Any) -> None:
    port = serve(probe=False).server_address[1]
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        for _ in range(3):  # the drained body cannot be misread as the next request on the same connection
            c.request("POST", "/nowhere", body=BODY, headers={"Content-Type": "application/json"})
            r = c.getresponse()
            assert r.status == 404 and json.loads(r.read()) == {"error": "not found"}
    finally:
        c.close()


def test_a_body_above_the_cap_is_not_read_and_the_reply_says_connection_close(serve: Any) -> None:
    port = serve(probe=False).server_address[1]
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:  # headers only, a huge declared body
        s.sendall((f"POST /probe HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: http://127.0.0.1:{port}\r\n"
                   f"Content-Length: {S.DRAIN_MAX_BYTES + 1}\r\n\r\n").encode("ascii"))
        head = b""
        while b"}" not in head:
            part = s.recv(4096)
            if not part:
                break
            head += part
    assert head.startswith(b"HTTP/1.1 404") and b"Connection: close" in head, head
