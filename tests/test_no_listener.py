"""Verify SENTINEL never binds or listens on any socket (Recheck Protocol F)."""

from __future__ import annotations

import socket
from collections.abc import Mapping
from pathlib import Path

import pytest

from sentinel.cli import main as cli_main
from sentinel.net import AllowListedHttpClient
from sentinel.store import AuditLog


class _StubResp:
    status = 200

    def read(self) -> bytes:
        return b"{}"

    def getheaders(self) -> list[tuple[str, str]]:
        return []


class _StubConn:
    def request(
        self,
        method: str,
        url: str,
        body: bytes | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        return None

    def getresponse(self) -> _StubResp:
        return _StubResp()

    def close(self) -> None:
        return None


def _forbid_socket_listener(*_args: object, **_kwargs: object) -> None:
    raise AssertionError("Listening or binding a socket is strictly forbidden in SENTINEL.")


def test_no_listening_sockets_in_cli_or_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(socket.socket, "listen", _forbid_socket_listener)
    monkeypatch.setattr(socket.socket, "bind", _forbid_socket_listener)
    if hasattr(socket, "create_server"):
        monkeypatch.setattr(socket, "create_server", _forbid_socket_listener)

    db_path = tmp_path / "sentinel.sqlite"
    backup_path = tmp_path / "sentinel.backup.sqlite"
    audit_path = tmp_path / "audit.jsonl"

    assert cli_main(["init-db", "--db", str(db_path)]) == 0
    assert cli_main(["backup-db", "--db", str(db_path), "--dest", str(backup_path)]) == 0
    assert cli_main(["check-env"]) == 0

    audit = AuditLog(audit_path)
    audit.append(event_type="test", actor="pytest", tier=0, payload={"ok": True})
    assert cli_main(["audit-verify", "--log", str(audit_path)]) == 0

    client = AllowListedHttpClient(connection_factory=lambda *_: _StubConn())
    resp = client.request("GET", "https://api.superlinked.com/health")
    assert resp.status_code == 200
