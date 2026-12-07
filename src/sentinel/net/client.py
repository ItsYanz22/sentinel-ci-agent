"""Outbound-only allow-listed HTTPS client for SENTINEL.

All external network requests must pass through ``AllowListedHttpClient`` so that:
- Only HTTPS is permitted (no HTTP, file://, ftp://, or custom schemes).
- Only explicitly allow-listed hostnames are reachable (including redirects).
- Every request has a finite timeout and bounded retries with ``Retry-After`` support.
- Every outbound host contacted is recorded without logging secrets, headers, or query params.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import os
import ssl
import time
import urllib.parse
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Protocol

DEFAULT_ALLOWED_HOSTS: frozenset[str] = frozenset(
    {
        "api.superlinked.com",
        "api.github.com",
    }
)

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 502, 503, 504})
_REDIRECT_STATUS_CODES: frozenset[int] = frozenset({301, 302, 303, 307, 308})


class NetworkPolicyError(ValueError):
    """Raised when a URL or host violates the outbound allow-list policy."""


class DisallowedHostError(NetworkPolicyError):
    """Raised when attempting to contact a host outside the allow-list."""


class NetworkTransportError(RuntimeError):
    """Raised on network failures after retries are exhausted."""


class RateLimitError(NetworkTransportError):
    """Raised when HTTP 429 persists beyond max_retries."""


class HttpStatusError(NetworkTransportError):
    """Raised on non-retryable HTTP 4xx/5xx responses."""

    def __init__(self, status_code: int, host: str, path: str, body_preview: str = "") -> None:
        self.status_code = status_code
        self.host = host
        self.path = path
        self.body_preview = body_preview
        super().__init__(f"HTTP {status_code} from {host}{path}")


class HttpResponseLike(Protocol):
    """Structural protocol for HTTP response objects."""

    status: int

    def read(self) -> bytes: ...

    def getheaders(self) -> list[tuple[str, str]]: ...


class HttpsConnectionLike(Protocol):
    """Structural protocol for HTTPS connection objects (enables clean unit-test doubles)."""

    def request(
        self,
        method: str,
        url: str,
        body: bytes | None,
        headers: Mapping[str, str],
    ) -> None: ...

    def getresponse(self) -> HttpResponseLike: ...

    def close(self) -> None: ...


ConnectionFactory = Callable[[str, int, float, ssl.SSLContext], HttpsConnectionLike]


def _default_connection_factory(
    host: str,
    port: int,
    timeout: float,
    context: ssl.SSLContext,
) -> HttpsConnectionLike:
    return http.client.HTTPSConnection(host, port=port, timeout=timeout, context=context)


@dataclass(frozen=True)
class OutboundCallRecord:
    """Metadata recorded for every outbound HTTP attempt (secrets excluded)."""

    timestamp: str
    method: str
    host: str
    path: str
    status_code: int | None
    duration_ms: float


@dataclass(frozen=True)
class HttpResponseData:
    """Parsed HTTP response returned by ``AllowListedHttpClient``."""

    status_code: int
    headers: dict[str, str]
    body: bytes
    host: str
    path: str

    def json(self) -> Any:
        """Decode the response body as UTF-8 JSON."""
        return json.loads(self.body.decode("utf-8"))


def _is_ip_or_local(host: str) -> bool:
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        return True
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def validate_allowed_host(
    host: str,
    allowed_hosts: Iterable[str],
    allowed_suffixes: Iterable[str] = (),
) -> str:
    """Validate and normalize a hostname against the allow-list (and optional domain suffixes)."""
    normalized = host.strip().lower().rstrip(".")
    if not normalized or _is_ip_or_local(normalized):
        raise DisallowedHostError(f"Host {host!r} is local or an IP literal and is forbidden.")
    allowed_normalized = {h.strip().lower().rstrip(".") for h in allowed_hosts if h.strip()}
    if normalized in allowed_normalized:
        return normalized
    suffixes_normalized = [
        s.strip().lower().rstrip(".") for s in allowed_suffixes if s.strip().startswith(".")
    ]
    if any(
        normalized.endswith(suffix) and len(normalized) > len(suffix)
        for suffix in suffixes_normalized
    ):
        return normalized
    raise DisallowedHostError(
        f"Host {normalized!r} is not in outbound allow-list: {sorted(allowed_normalized)}"
    )


def validate_url(
    url: str,
    allowed_hosts: Iterable[str],
    allowed_suffixes: Iterable[str] = (),
) -> tuple[str, str]:
    """Validate that ``url`` uses HTTPS on an allow-listed host without credentials.

    Returns ``(normalized_host, path_without_query)``.
    """
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != "https":
        raise NetworkPolicyError(f"Only https:// URLs are allowed, got scheme {parsed.scheme!r}.")
    if parsed.username is not None or parsed.password is not None:
        raise NetworkPolicyError("URLs containing embedded userinfo credentials are forbidden.")
    if parsed.hostname is None:
        raise NetworkPolicyError(f"URL {url!r} is missing a hostname.")
    if parsed.port not in (None, 443):
        raise NetworkPolicyError(f"Non-standard port {parsed.port} is forbidden; only 443 allowed.")
    host = validate_allowed_host(parsed.hostname, allowed_hosts, allowed_suffixes)
    path = parsed.path or "/"
    return host, path


def _path_and_query(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    path = parsed.path or "/"
    return f"{path}?{parsed.query}" if parsed.query else path


def parse_retry_after(header_value: str | None, *, max_seconds: float = 120.0) -> float | None:
    """Parse an HTTP ``Retry-After`` header (seconds or HTTP-date) clamped to ``max_seconds``."""
    if not header_value:
        return None
    stripped = header_value.strip()
    try:
        seconds = float(stripped)
    except ValueError:
        try:
            target = parsedate_to_datetime(stripped)
        except (TypeError, ValueError):
            return None
        if target.tzinfo is None:
            target = target.replace(tzinfo=UTC)
        seconds = (target - datetime.now(UTC)).total_seconds()
    return max(0.0, min(seconds, max_seconds))


@dataclass
class AllowListedHttpClient:
    """Outbound-only HTTPS client restricted to an explicit host allow-list."""

    extra_allowed_hosts: Iterable[str] = ()
    extra_allowed_host_suffixes: Iterable[str] = ()
    default_timeout: float = 30.0
    max_retries: int = 3
    max_redirects: int = 5
    max_retry_after_seconds: float = 120.0
    sleep_fn: Callable[[float], None] = field(default=time.sleep)
    connection_factory: ConnectionFactory = field(default=_default_connection_factory)
    on_record: Callable[[OutboundCallRecord], None] | None = None
    _records: list[OutboundCallRecord] = field(default_factory=list, init=False, repr=False)
    _ssl_context: ssl.SSLContext = field(init=False, repr=False)
    allowed_hosts: frozenset[str] = field(init=False)
    allowed_suffixes: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        if self.default_timeout <= 0:
            raise ValueError("default_timeout must be positive.")
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative.")
        if self.max_redirects < 0:
            raise ValueError("max_redirects must be non-negative.")
        hosts = set(DEFAULT_ALLOWED_HOSTS)
        env_llm_host = os.environ.get("LLM_ALLOWED_HOST", "").strip()
        if env_llm_host:
            hosts.add(self._normalize_extra_host(env_llm_host))
        for host in self.extra_allowed_hosts:
            if host.strip():
                hosts.add(self._normalize_extra_host(host))
        suffixes: set[str] = set()
        for suffix in self.extra_allowed_host_suffixes:
            cleaned = suffix.strip().lower().rstrip(".")
            if cleaned:
                if not cleaned.startswith(".") or cleaned.count(".") < 2 or "/" in cleaned:
                    raise NetworkPolicyError(f"Invalid allow-list host suffix: {suffix!r}")
                suffixes.add(cleaned)
        self.allowed_hosts = frozenset(hosts)
        self.allowed_suffixes = frozenset(suffixes)
        self._ssl_context = ssl.create_default_context()

    @staticmethod
    def _normalize_extra_host(host: str) -> str:
        normalized = host.strip().lower().rstrip(".")
        if not normalized or "/" in normalized or ":" in normalized or _is_ip_or_local(normalized):
            raise NetworkPolicyError(f"Invalid allow-list hostname: {host!r}")
        return normalized

    @property
    def records(self) -> list[OutboundCallRecord]:
        """Return a shallow copy of recorded outbound call metadata."""
        return list(self._records)

    def _record(
        self,
        *,
        method: str,
        host: str,
        path: str,
        status_code: int | None,
        duration_ms: float,
    ) -> None:
        entry = OutboundCallRecord(
            timestamp=datetime.now(UTC).isoformat(),
            method=method,
            host=host,
            path=path,
            status_code=status_code,
            duration_ms=round(duration_ms, 2),
        )
        self._records.append(entry)
        if self.on_record is not None:
            self.on_record(entry)

    def _single_hop(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponseData:
        host, log_path = validate_url(url, self.allowed_hosts, self.allowed_suffixes)
        target = _path_and_query(url)
        start = time.monotonic()
        conn: HttpsConnectionLike | None = None
        try:
            conn = self.connection_factory(host, 443, timeout, self._ssl_context)
            conn.request(method, target, body=body, headers=dict(headers))
            resp = conn.getresponse()
            raw = resp.read()
            elapsed_ms = (time.monotonic() - start) * 1000.0
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            self._record(
                method=method,
                host=host,
                path=log_path,
                status_code=resp.status,
                duration_ms=elapsed_ms,
            )
            return HttpResponseData(
                status_code=resp.status,
                headers=resp_headers,
                body=raw,
                host=host,
                path=log_path,
            )
        except (http.client.HTTPException, OSError, TimeoutError) as exc:
            elapsed_ms = (time.monotonic() - start) * 1000.0
            self._record(
                method=method,
                host=host,
                path=log_path,
                status_code=None,
                duration_ms=elapsed_ms,
            )
            raise NetworkTransportError(
                f"Network error contacting {host}{log_path}: {exc}"
            ) from exc
        finally:
            if conn is not None:
                conn.close()

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        body: bytes | None = None,
        timeout: float | None = None,
    ) -> HttpResponseData:
        """Execute an allow-listed HTTPS request with redirect checks and Retry-After."""
        effective_timeout = self.default_timeout if timeout is None else timeout
        if effective_timeout <= 0:
            raise ValueError("timeout must be positive.")

        current_url = url
        current_method = method.upper()
        current_body = body
        req_headers = dict(headers) if headers else {}

        attempt = 0
        redirects = 0
        while True:
            try:
                response = self._single_hop(
                    current_method,
                    current_url,
                    headers=req_headers,
                    body=current_body,
                    timeout=effective_timeout,
                )
            except NetworkTransportError:
                if attempt < self.max_retries:
                    self.sleep_fn(float(2**attempt))
                    attempt += 1
                    continue
                raise

            if response.status_code in _REDIRECT_STATUS_CODES:
                location = response.headers.get("location")
                if not location:
                    raise HttpStatusError(
                        response.status_code,
                        response.host,
                        response.path,
                        "Redirect response missing Location header.",
                    )
                if redirects >= self.max_redirects:
                    raise NetworkTransportError(
                        f"Exceeded max_redirects ({self.max_redirects}) from {response.host}."
                    )
                next_url = urllib.parse.urljoin(current_url, location)
                next_host, _ = validate_url(next_url, self.allowed_hosts, self.allowed_suffixes)
                # Strip Authorization header if redirecting across allow-listed hosts.
                if next_host != response.host:
                    req_headers = {
                        k: v for k, v in req_headers.items() if k.lower() != "authorization"
                    }
                if response.status_code in {301, 302, 303} and current_method not in {
                    "GET",
                    "HEAD",
                }:
                    current_method = "GET"
                    current_body = None
                current_url = next_url
                redirects += 1
                continue

            if response.status_code in _RETRYABLE_STATUS_CODES:
                if attempt < self.max_retries:
                    retry_after = parse_retry_after(
                        response.headers.get("retry-after"),
                        max_seconds=self.max_retry_after_seconds,
                    )
                    delay = retry_after if retry_after is not None else float(2**attempt)
                    self.sleep_fn(delay)
                    attempt += 1
                    continue
                if response.status_code == 429:
                    raise RateLimitError(
                        f"Rate limited (HTTP 429) by {response.host}{response.path} "
                        f"after {attempt + 1} attempts."
                    )
                raise HttpStatusError(
                    response.status_code,
                    response.host,
                    response.path,
                    response.body[:512].decode("utf-8", errors="replace"),
                )

            if response.status_code >= 400:
                raise HttpStatusError(
                    response.status_code,
                    response.host,
                    response.path,
                    response.body[:512].decode("utf-8", errors="replace"),
                )

            return response
