"""Unit tests for outbound allow-list HTTPS client (transport mocked)."""

from __future__ import annotations

import ssl
from collections.abc import Mapping

import pytest

from sentinel.net import (
    AllowListedHttpClient,
    DisallowedHostError,
    HttpStatusError,
    NetworkPolicyError,
    NetworkTransportError,
    RateLimitError,
    parse_retry_after,
    validate_url,
)


class _MockHttpResponse:
    """Mock ``http.client.HTTPResponse`` for unit tests."""

    def __init__(
        self,
        status: int,
        body: bytes,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status = status
        self._body = body
        self._headers = headers or {"Content-Type": "application/json"}

    def read(self) -> bytes:
        return self._body

    def getheaders(self) -> list[tuple[str, str]]:
        return list(self._headers.items())


class _MockHttpsConnection:
    """Mock ``http.client.HTTPSConnection`` recording outbound target & headers."""

    def __init__(self, responder: list[tuple[int, bytes, dict[str, str] | None]]) -> None:
        self._responder = responder
        self.requests: list[tuple[str, str, bytes | None, dict[str, str]]] = []
        self.closed = False

    def request(
        self,
        method: str,
        url: str,
        body: bytes | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        hdrs = dict(headers) if headers is not None else {}
        self.requests.append((method, url, body, hdrs))

    def getresponse(self) -> _MockHttpResponse:
        status, body, headers = self._responder.pop(0)
        return _MockHttpResponse(status, body, headers)

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://evil.example.com/exfiltrate",
        "http://api.superlinked.com/v1/encode",
        "file:///etc/passwd",
        "ftp://api.github.com/file",
        "https://127.0.0.1/status",
        "https://localhost/status",
        "https://user:secret@api.github.com/repos/a/b",
        "https://api.github.com:8443/repos/a/b",
    ],
)
def test_disallowed_urls_blocked(bad_url: str) -> None:
    client = AllowListedHttpClient()
    with pytest.raises(NetworkPolicyError):
        client.request("GET", bad_url)


def test_allowed_host_request_and_logging_redacts_headers() -> None:
    queue: list[tuple[int, bytes, dict[str, str] | None]] = [
        (200, b'{"ok": true}', {"Content-Type": "application/json"})
    ]
    conn = _MockHttpsConnection(queue)

    def factory(
        _host: str, _port: int, _timeout: float, _ctx: ssl.SSLContext
    ) -> _MockHttpsConnection:
        return conn

    client = AllowListedHttpClient(connection_factory=factory)
    resp = client.request(
        "GET",
        "https://api.github.com/repos/octocat/Hello-World?per_page=10",
        headers={"Authorization": "Bearer super-secret-token"},
    )
    assert resp.status_code == 200
    assert resp.json() == {"ok": True}
    assert conn.closed is True
    assert conn.requests[0][1] == "/repos/octocat/Hello-World?per_page=10"
    assert len(client.records) == 1
    assert client.records[0].host == "api.github.com"
    assert client.records[0].path == "/repos/octocat/Hello-World"
    assert "super-secret-token" not in repr(client.records)


def test_extra_llm_host_allowed_and_validated() -> None:
    client = AllowListedHttpClient(extra_allowed_hosts=["api.anthropic.com"])
    host, path = validate_url("https://api.anthropic.com/v1/messages", client.allowed_hosts)
    assert host == "api.anthropic.com"
    assert path == "/v1/messages"

    with pytest.raises(NetworkPolicyError):
        AllowListedHttpClient(extra_allowed_hosts=["127.0.0.1"])


def test_redirect_to_disallowed_host_is_blocked() -> None:
    queue: list[tuple[int, bytes, dict[str, str] | None]] = [
        (302, b"", {"Location": "https://attacker.example.com/steal"})
    ]

    def factory(
        _host: str, _port: int, _timeout: float, _ctx: ssl.SSLContext
    ) -> _MockHttpsConnection:
        return _MockHttpsConnection(queue)

    client = AllowListedHttpClient(connection_factory=factory)
    with pytest.raises(DisallowedHostError):
        client.request("GET", "https://api.github.com/test")


def test_retry_after_429_succeeds_then_exhausts() -> None:
    sleeps: list[float] = []
    queue: list[tuple[int, bytes, dict[str, str] | None]] = [
        (429, b"rate limited", {"Retry-After": "7"}),
        (200, b'{"status":"ok"}', None),
    ]

    def factory(
        _host: str, _port: int, _timeout: float, _ctx: ssl.SSLContext
    ) -> _MockHttpsConnection:
        return _MockHttpsConnection(queue)

    client = AllowListedHttpClient(
        max_retries=2,
        sleep_fn=sleeps.append,
        connection_factory=factory,
    )
    resp = client.request("POST", "https://api.superlinked.com/v1/encode", body=b"{}")
    assert resp.status_code == 200
    assert sleeps == [7.0]

    always_429: list[tuple[int, bytes, dict[str, str] | None]] = [
        (429, b"rate limited", {"Retry-After": "2"}),
        (429, b"rate limited", {"Retry-After": "2"}),
        (429, b"rate limited", {"Retry-After": "2"}),
    ]

    def factory_429(
        _host: str, _port: int, _timeout: float, _ctx: ssl.SSLContext
    ) -> _MockHttpsConnection:
        return _MockHttpsConnection(always_429)

    exhausted_client = AllowListedHttpClient(
        max_retries=2,
        sleep_fn=sleeps.append,
        connection_factory=factory_429,
    )
    with pytest.raises(RateLimitError):
        exhausted_client.request("POST", "https://api.superlinked.com/v1/encode", body=b"{}")


def test_transport_error_and_http_404_raise_loudly() -> None:
    def failing_factory(
        _host: str, _port: int, _timeout: float, _ctx: ssl.SSLContext
    ) -> _MockHttpsConnection:
        raise OSError("connection refused")

    client = AllowListedHttpClient(
        max_retries=1,
        sleep_fn=lambda _s: None,
        connection_factory=failing_factory,
    )
    with pytest.raises(NetworkTransportError):
        client.request("GET", "https://api.github.com/zen")

    queue_404: list[tuple[int, bytes, dict[str, str] | None]] = [(404, b"not found", None)]
    client_404 = AllowListedHttpClient(
        connection_factory=lambda *_: _MockHttpsConnection(queue_404)
    )
    with pytest.raises(HttpStatusError) as exc_info:
        client_404.request("GET", "https://api.github.com/missing")
    assert exc_info.value.status_code == 404


def test_parse_retry_after_clamps() -> None:
    assert parse_retry_after("15", max_seconds=10.0) == 10.0
    assert parse_retry_after("3") == 3.0
    assert parse_retry_after("invalid") is None


def test_allowed_host_suffix_strips_auth_on_redirect() -> None:
    queue: list[tuple[int, bytes, dict[str, str] | None]] = [
        (302, b"", {"Location": "https://productionresultssa9.blob.core.windows.net/logs/1.txt"}),
        (200, b"log line", None),
    ]
    conn = _MockHttpsConnection(queue)
    client = AllowListedHttpClient(
        extra_allowed_host_suffixes=[".blob.core.windows.net"],
        connection_factory=lambda *_: conn,
    )
    resp = client.request(
        "GET",
        "https://api.github.com/repos/org/repo/actions/jobs/1/logs",
        headers={"Authorization": "Bearer secret-gh-token"},
    )
    assert resp.status_code == 200
    assert resp.body == b"log line"
    assert "Authorization" in conn.requests[0][3]
    assert "Authorization" not in conn.requests[1][3]
    with pytest.raises(NetworkPolicyError):
        AllowListedHttpClient(extra_allowed_host_suffixes=["blob.core.windows.net"])
