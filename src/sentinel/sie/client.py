"""Central SIE Serverless wrapper for SENTINEL.

This is the ONLY module in the repository permitted to import and construct ``SIEClient``.
All calls go over HTTPS to ``https://api.superlinked.com`` (verified via the outbound allow-list),
respect concurrency caps, wait for cold-start provisioning, never silently truncate inputs,
and record every invocation + SDK ``request`` metadata to SQLite.
"""

from __future__ import annotations

import os
import re
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, cast

import httpx
from sie_sdk import SIEClient
from sie_sdk.client.errors import (
    ModelLoadFailedError,
    ModelLoadingError,
    ProvisioningError,
    RateLimitError,
    ServerError,
    SIEConnectionError,
    SIEError,
)
from sie_sdk.types import Item

from sentinel.net import DEFAULT_ALLOWED_HOSTS, validate_url
from sentinel.sie.config import DEFAULT_MODELS_PATH, ModelsConfig, load_models_config
from sentinel.store import SentinelStore

SIE_SERVERLESS_BASE_URL = "https://api.superlinked.com"
_SAFETY_RE = re.compile(r"Safety:\s*(Safe|Unsafe|Controversial)", re.IGNORECASE)
_CATEGORIES_RE = re.compile(r"Categories:\s*(.+)", re.IGNORECASE)

_REALTIME_SEM = threading.BoundedSemaphore(16)
_GEN_SEM = threading.BoundedSemaphore(2)


class SIEUnavailableError(RuntimeError):
    """Raised loudly when an SIE capability fails or is unavailable (never guesses)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
        model_id: str | None = None,
    ) -> None:
        self.status_code = status_code
        self.error_code = error_code
        self.model_id = model_id
        super().__init__(message)


class RawSIEClientLike(Protocol):
    """Structural protocol for ``SIEClient`` (enables clean unit-test doubles)."""

    def encode(self, model: str, items: Item | list[Item], **kwargs: Any) -> Any: ...

    def score(self, model: str, query: Item, items: list[Item], **kwargs: Any) -> Any: ...

    def extract(self, model: str, items: Item | list[Item], **kwargs: Any) -> Any: ...

    def generate(self, model: str, prompt: str, **kwargs: Any) -> Any: ...

    def chat_completions(
        self, model: str, messages: list[dict[str, Any]], **kwargs: Any
    ) -> Any: ...

    def list_models(self) -> Any: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class SIECallRecord:
    """Metadata captured for each SIE call."""

    timestamp: str
    stage: str
    model_id: str
    task: str
    num_items: int
    latency_ms: float
    http_outcome: str
    served_by: str | None = None
    upstream: str | None = None
    fallback_reason: str | None = None


@dataclass(frozen=True)
class GuardVerdict:
    """Parsed safety verdict from ``Qwen/Qwen3Guard-Gen-4B``."""

    verdict: str | None
    categories: list[str]
    raw_text: str
    request_meta: dict[str, Any]


def load_dotenv_safe(env_path: Path = Path(".env")) -> None:
    """Populate missing ``os.environ`` entries from ``.env`` without printing or logging values."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        clean_key = key.strip()
        clean_val = val.strip().strip('"').strip("'")
        if clean_key and clean_key not in os.environ and clean_val:
            os.environ[clean_key] = clean_val


def _jsonable(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _extract_request_meta(obj: Any) -> dict[str, Any]:
    if isinstance(obj, Mapping):
        req = obj.get("request")
        if isinstance(req, Mapping):
            return {
                "served_by": req.get("served_by"),
                "upstream": req.get("upstream"),
                "fallback_reason": req.get("fallback_reason"),
                "credits_debited": req.get("credits_debited"),
                "credits_debited_decimal": req.get("credits_debited_decimal"),
                "id": req.get("id"),
            }
    if isinstance(obj, list) and obj:
        return _extract_request_meta(obj[0])
    req_attr = getattr(obj, "request", None)
    if isinstance(req_attr, Mapping):
        return {
            "served_by": req_attr.get("served_by"),
            "upstream": req_attr.get("upstream"),
            "fallback_reason": req_attr.get("fallback_reason"),
            "credits_debited": req_attr.get("credits_debited"),
            "credits_debited_decimal": req_attr.get("credits_debited_decimal"),
            "id": req_attr.get("id"),
        }
    return {}


def _resolve_serverless_base_url() -> str:
    raw = os.environ.get("SIE_BASE_URL", "").strip()
    target = raw or SIE_SERVERLESS_BASE_URL
    host, _ = validate_url(target, DEFAULT_ALLOWED_HOSTS)
    if host != "api.superlinked.com":
        raise SIEUnavailableError(
            f"Refusing non-SIE Serverless base URL host {host!r}; local servers are forbidden."
        )
    return f"https://{host}"


def _build_allowlisted_httpx_client(
    *,
    base_url: str,
    connect_timeout_s: float,
    read_timeout_s: float,
    store: SentinelStore | None,
) -> httpx.Client:
    def _on_request(request: httpx.Request) -> None:
        validate_url(str(request.url), DEFAULT_ALLOWED_HOSTS)

    def _on_response(response: httpx.Response) -> None:
        host, path = validate_url(str(response.request.url), DEFAULT_ALLOWED_HOSTS)
        if store is not None:
            elapsed = 0.0
            try:
                elapsed = response.elapsed.total_seconds() * 1000.0
            except RuntimeError:
                elapsed = 0.0
            store.record_outbound_call(
                timestamp=datetime.now(UTC).isoformat(),
                method=response.request.method,
                host=host,
                path=path,
                status_code=response.status_code,
                duration_ms=round(elapsed, 2),
            )

    return httpx.Client(
        base_url=base_url,
        timeout=httpx.Timeout(read_timeout_s, connect=connect_timeout_s),
        follow_redirects=False,
        event_hooks={"request": [_on_request], "response": [_on_response]},
    )


def _default_sie_client_factory(
    *,
    api_key: str,
    base_url: str,
    connect_timeout_s: float,
    read_timeout_s: float,
    http_client: httpx.Client,
) -> RawSIEClientLike:
    # Single authorized construction site for SIEClient across the entire repository.
    return cast(
        RawSIEClientLike,
        SIEClient(
            base_url=base_url,
            api_key=api_key,
            connect_timeout_s=connect_timeout_s,
            read_timeout_s=read_timeout_s,
            http_client=http_client,
        ),
    )


@dataclass
class SentinelSIE:
    """Central, allow-listed, SQLite-metered wrapper around ``SIEClient``."""

    store: SentinelStore | None = None
    models_path: Path = DEFAULT_MODELS_PATH
    env_path: Path = Path(".env")
    connect_timeout_s: float = 10.0
    read_timeout_s: float = 180.0
    provision_timeout_s: float = 900.0
    max_retries: int = 3
    max_retry_after_s: float = 120.0
    sleep_fn: Callable[[float], None] = field(default=time.sleep)
    client_factory: Callable[..., RawSIEClientLike] | None = None
    _config: ModelsConfig = field(init=False)
    _client: RawSIEClientLike = field(init=False, repr=False)
    _http_client: httpx.Client | None = field(default=None, init=False, repr=False)
    _records: list[SIECallRecord] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self._config = load_models_config(self.models_path)
        if self.client_factory is not None:
            self._client = self.client_factory()
            return

        load_dotenv_safe(self.env_path)
        api_key = os.environ.get("SIE_API_KEY", "").strip()
        if not api_key:
            raise SIEUnavailableError(
                "SIE_API_KEY is not set in environment or .env. "
                "Add a US-region Inference key to .env first."
            )
        base_url = _resolve_serverless_base_url()
        self._http_client = _build_allowlisted_httpx_client(
            base_url=base_url,
            connect_timeout_s=self.connect_timeout_s,
            read_timeout_s=self.read_timeout_s,
            store=self.store,
        )
        self._client = _default_sie_client_factory(
            api_key=api_key,
            base_url=base_url,
            connect_timeout_s=self.connect_timeout_s,
            read_timeout_s=self.read_timeout_s,
            http_client=self._http_client,
        )

    def __enter__(self) -> SentinelSIE:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying SDK and HTTP clients."""
        try:
            self._client.close()
        finally:
            if self._http_client is not None:
                self._http_client.close()
                self._http_client = None

    @property
    def config(self) -> ModelsConfig:
        """Return loaded ``config/models.yaml`` configuration."""
        return self._config

    @property
    def call_records(self) -> list[SIECallRecord]:
        """Return recorded SIE calls in this session."""
        return list(self._records)

    def _record_call(
        self,
        *,
        stage: str,
        model_id: str,
        task: str,
        num_items: int,
        latency_ms: float,
        http_outcome: str,
        request_meta: Mapping[str, Any],
    ) -> None:
        served_by = (
            str(request_meta["served_by"]) if request_meta.get("served_by") is not None else None
        )
        upstream = (
            str(request_meta["upstream"]) if request_meta.get("upstream") is not None else None
        )
        fallback_reason = (
            str(request_meta["fallback_reason"])
            if request_meta.get("fallback_reason") is not None
            else None
        )
        ts = datetime.now(UTC).isoformat()
        rounded_ms = round(latency_ms, 2)
        record = SIECallRecord(
            timestamp=ts,
            stage=stage,
            model_id=model_id,
            task=task,
            num_items=num_items,
            latency_ms=rounded_ms,
            http_outcome=http_outcome,
            served_by=served_by,
            upstream=upstream,
            fallback_reason=fallback_reason,
        )
        self._records.append(record)
        if self.store is not None:
            self.store.record_sie_call(
                timestamp=ts,
                stage=stage,
                model_id=model_id,
                task=task,
                num_items=num_items,
                latency_ms=rounded_ms,
                http_outcome=http_outcome,
                served_by=served_by,
                upstream=upstream,
                fallback_reason=fallback_reason,
            )

    @staticmethod
    def _is_retryable_sie_error(exc: SIEError) -> bool:
        if isinstance(exc, (RateLimitError, ProvisioningError, ModelLoadingError)):
            return True
        if isinstance(exc, SIEConnectionError):
            return True
        if isinstance(exc, ModelLoadFailedError):
            return not bool(exc.permanent)
        if isinstance(exc, ServerError):
            return exc.status_code in (500, 502, 503, 504)
        return False

    def _call_with_policy(
        self,
        *,
        stage: str,
        model_id: str,
        task: str,
        num_items: int,
        is_generation: bool,
        fn: Callable[[], Any],
    ) -> Any:
        semaphore = _GEN_SEM if is_generation else _REALTIME_SEM
        attempt = 0
        while True:
            start = time.monotonic()
            try:
                with semaphore:
                    result = fn()
                elapsed_ms = (time.monotonic() - start) * 1000.0
                req_meta = _extract_request_meta(result)
                self._record_call(
                    stage=stage,
                    model_id=model_id,
                    task=task,
                    num_items=num_items,
                    latency_ms=elapsed_ms,
                    http_outcome="200 OK",
                    request_meta=req_meta,
                )
                return result
            except SIEError as exc:
                elapsed_ms = (time.monotonic() - start) * 1000.0
                status = getattr(exc, "status_code", None)
                code = getattr(exc, "code", None)
                outcome_parts = [type(exc).__name__]
                if status is not None:
                    outcome_parts.append(f"HTTP_{status}")
                if code is not None:
                    outcome_parts.append(str(code))
                outcome = ":".join(outcome_parts)
                req_meta = _extract_request_meta(exc)
                self._record_call(
                    stage=stage,
                    model_id=model_id,
                    task=task,
                    num_items=num_items,
                    latency_ms=elapsed_ms,
                    http_outcome=outcome,
                    request_meta=req_meta,
                )
                if self._is_retryable_sie_error(exc) and attempt < self.max_retries:
                    retry_after = getattr(exc, "retry_after", None)
                    delay = (
                        min(float(retry_after), self.max_retry_after_s)
                        if isinstance(retry_after, (int, float))
                        else float(2**attempt)
                    )
                    self.sleep_fn(max(0.0, delay))
                    attempt += 1
                    continue
                raise SIEUnavailableError(
                    f"SIE {task} failed for {model_id} ({outcome}): {exc}",
                    status_code=status,
                    error_code=str(code) if code is not None else None,
                    model_id=model_id,
                ) from exc

    def list_models(self, *, stage: str = "doctor") -> list[dict[str, Any]]:
        """List models visible on the configured SIE endpoint."""
        raw = self._call_with_policy(
            stage=stage,
            model_id="catalog",
            task="list_models",
            num_items=1,
            is_generation=False,
            fn=self._client.list_models,
        )
        return cast(list[dict[str, Any]], _jsonable(raw))

    def embed(
        self,
        texts: Sequence[str],
        *,
        stage: str = "localise",
        model_id: str | None = None,
        output_types: list[str] | None = None,
        is_query: bool | None = None,
        instruction: str | None = None,
    ) -> list[dict[str, Any]]:
        """Batch-encode texts using SIE ``encode``."""
        if not texts:
            return []
        resolved_model = model_id or self._config.get_model("embed")
        items = [Item(text=t) for t in texts]
        kwargs: dict[str, Any] = {
            "wait_for_capacity": True,
            "provision_timeout_s": self.provision_timeout_s,
        }
        if output_types is not None:
            kwargs["output_types"] = output_types
        if is_query is not None:
            kwargs["is_query"] = is_query
        if instruction is not None:
            kwargs["instruction"] = instruction

        raw = self._call_with_policy(
            stage=stage,
            model_id=resolved_model,
            task="encode",
            num_items=len(items),
            is_generation=False,
            fn=lambda: self._client.encode(resolved_model, items, **kwargs),
        )
        raw_list = raw if isinstance(raw, list) else [raw]
        return cast(list[dict[str, Any]], _jsonable(raw_list))

    def rerank(
        self,
        query: str,
        candidates: Sequence[str],
        *,
        stage: str = "localise",
        model_id: str | None = None,
        instruction: str | None = None,
    ) -> list[dict[str, Any]]:
        """Rerank ``candidates`` against ``query`` using SIE ``score``."""
        if not candidates:
            return []
        resolved_model = model_id or self._config.get_model("rerank")
        query_item = Item(text=query)
        cand_items = [Item(id=str(i), text=c) for i, c in enumerate(candidates)]
        kwargs: dict[str, Any] = {
            "wait_for_capacity": True,
            "provision_timeout_s": self.provision_timeout_s,
        }
        if instruction is not None:
            kwargs["instruction"] = instruction

        raw = self._call_with_policy(
            stage=stage,
            model_id=resolved_model,
            task="score",
            num_items=len(cand_items),
            is_generation=False,
            fn=lambda: self._client.score(resolved_model, query_item, cand_items, **kwargs),
        )
        plain = _jsonable(raw)
        scores = plain.get("scores") if isinstance(plain, dict) else None
        if not isinstance(scores, list):
            raise SIEUnavailableError(
                f"SIE score response missing 'scores' list for {resolved_model}",
                model_id=resolved_model,
            )
        return cast(list[dict[str, Any]], scores)

    def extract(
        self,
        texts: str | Sequence[str],
        labels: Sequence[str],
        *,
        stage: str = "triage",
        model_id: str | None = None,
        overflow_policy: str | None = None,
    ) -> list[dict[str, Any]]:
        """Extract named entities using SIE ``extract``."""
        resolved_model = model_id or self._config.get_model("extract")
        is_single = isinstance(texts, str)
        payload: Item | list[Item] = (
            Item(text=texts) if is_single else [Item(text=t) for t in texts]
        )
        num_items = 1 if is_single else len(texts)
        if num_items == 0:
            return []
        kwargs: dict[str, Any] = {
            "labels": list(labels),
            "wait_for_capacity": True,
            "provision_timeout_s": self.provision_timeout_s,
        }
        if overflow_policy is not None:
            kwargs["options"] = {"overflow_policy": overflow_policy}

        raw = self._call_with_policy(
            stage=stage,
            model_id=resolved_model,
            task="extract",
            num_items=num_items,
            is_generation=False,
            fn=lambda: self._client.extract(resolved_model, payload, **kwargs),
        )
        raw_list = raw if isinstance(raw, list) else [raw]
        return cast(list[dict[str, Any]], _jsonable(raw_list))

    def decide(
        self,
        text: str,
        schema: dict[str, Any],
        *,
        stage: str = "triage",
        model_id: str | None = None,
        overflow_policy: str = "error",
    ) -> dict[str, Any]:
        """Run typed decision / classification via SIE ``extract(..., output_schema=...)``."""
        resolved_model = model_id or self._config.get_model("decide")
        raw = self._call_with_policy(
            stage=stage,
            model_id=resolved_model,
            task="decide",
            num_items=1,
            is_generation=False,
            fn=lambda: self._client.extract(
                resolved_model,
                Item(text=text),
                output_schema=schema,
                options={"overflow_policy": overflow_policy},
                wait_for_capacity=True,
                provision_timeout_s=self.provision_timeout_s,
            ),
        )
        plain = _jsonable(raw)
        if not isinstance(plain, dict):
            raise SIEUnavailableError(
                f"SIE decide returned unexpected payload type for {resolved_model}",
                model_id=resolved_model,
            )
        return plain

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        stage: str = "agent",
        model_id: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        max_completion_tokens: int = 512,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Run chat completion (optionally with tool schemas) via SIE ``chat_completions``."""
        resolved_model = model_id or self._config.get_model("chat")
        kwargs: dict[str, Any] = {
            "max_completion_tokens": max_completion_tokens,
            "temperature": temperature,
            "wait_for_capacity": True,
            "provision_timeout_s": self.provision_timeout_s,
        }
        if tools is not None:
            kwargs["tools"] = tools

        raw = self._call_with_policy(
            stage=stage,
            model_id=resolved_model,
            task="chat_completions",
            num_items=len(messages),
            is_generation=True,
            fn=lambda: self._client.chat_completions(resolved_model, messages, **kwargs),
        )
        plain = _jsonable(raw)
        if not isinstance(plain, dict):
            raise SIEUnavailableError(
                f"SIE chat_completions returned unexpected shape for {resolved_model}",
                model_id=resolved_model,
            )
        return plain

    def generate(
        self,
        prompt: str,
        *,
        stage: str = "doctor",
        model_id: str | None = None,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Run blocking text generation via SIE ``generate``."""
        resolved_model = model_id or self._config.get_model("chat")
        raw = self._call_with_policy(
            stage=stage,
            model_id=resolved_model,
            task="generate",
            num_items=1,
            is_generation=True,
            fn=lambda: self._client.generate(
                resolved_model,
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                wait_for_capacity=True,
                provision_timeout_s=self.provision_timeout_s,
            ),
        )
        plain = _jsonable(raw)
        if not isinstance(plain, dict):
            raise SIEUnavailableError(
                f"SIE generate returned unexpected shape for {resolved_model}",
                model_id=resolved_model,
            )
        return plain

    def guard(
        self,
        text: str,
        *,
        stage: str = "gatekeeper",
        model_id: str | None = None,
        max_completion_tokens: int = 64,
    ) -> GuardVerdict:
        """Screen untrusted text with SIE guard model (``Safety:`` / ``Categories:``)."""
        resolved_model = model_id or self._config.get_model("guard")
        reply = self.chat(
            [{"role": "user", "content": text}],
            stage=stage,
            model_id=resolved_model,
            max_completion_tokens=max_completion_tokens,
            temperature=0.0,
        )
        try:
            content = str(reply["choices"][0]["message"]["content"] or "")
        except (KeyError, IndexError, TypeError) as exc:
            raise SIEUnavailableError(
                f"Guard model {resolved_model} returned unreadable chat response.",
                model_id=resolved_model,
            ) from exc

        verdict_match = _SAFETY_RE.search(content)
        verdict = verdict_match.group(1).capitalize() if verdict_match else None
        categories: list[str] = []
        cat_match = _CATEGORIES_RE.search(content)
        if cat_match:
            categories = [
                c.strip()
                for c in cat_match.group(1).split(",")
                if c.strip() and c.strip().lower() != "none"
            ]
        return GuardVerdict(
            verdict=verdict,
            categories=categories,
            raw_text=content,
            request_meta=_extract_request_meta(reply),
        )


def check_required_sie_models(
    available_models: Iterable[Mapping[str, Any]],
    config: ModelsConfig,
) -> dict[str, bool]:
    """Check whether configured model IDs appear in the catalog list."""
    names = {str(m.get("name", "")) for m in available_models}
    return {role: model_id in names for role, model_id in config.models.items()}
