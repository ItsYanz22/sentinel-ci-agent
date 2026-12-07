"""Tests for SENTINEL WorktreeSandbox, DockerSandbox, and patch verifier."""

from __future__ import annotations

import os
import shutil
import subprocess  # nosec B404
from pathlib import Path

import pytest

from sentinel.cli import main as cli_main
from sentinel.sandbox import (
    DockerSandbox,
    PatchEdit,
    WorktreeSandbox,
    parse_pytest_output,
    verify_patch,
)
from sentinel.store import AuditLog, SentinelStore, verify_audit_log


def _init_mini_git_repo(repo_dir: Path, *, expr: str = "a - b") -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "calc.py").write_text(
        f"def add(a: int, b: int) -> int:\n    return {expr}\n",
        encoding="utf-8",
    )
    (repo_dir / "test_calc.py").write_text(
        "from calc import add\n\n\ndef test_add() -> None:\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    git_exe = shutil.which("git") or "git"
    for args in (
        ["init"],
        ["config", "user.email", "test@sentinel.local"],
        ["config", "user.name", "Sentinel Test"],
        ["add", "calc.py", "test_calc.py"],
        ["commit", "-m", "initial"],
    ):
        proc = subprocess.run(  # noqa: S603  # nosec B603
            [git_exe, "-C", str(repo_dir), *args],
            capture_output=True,
            text=True,
            shell=False,
            check=False,
        )
        assert proc.returncode == 0, f"git {args} failed: {proc.stderr}"


def test_worktree_sandbox_blocks_network_and_strips_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_mini_git_repo(repo)
    (repo / "test_probe.py").write_text(
        "import os\n"
        "import socket\n"
        "import pytest\n\n"
        "def test_sandbox_isolation() -> None:\n"
        "    assert 'SIE_API_KEY' not in os.environ\n"
        "    assert 'GITHUB_TOKEN' not in os.environ\n"
        "    with pytest.raises(PermissionError):\n"
        "        socket.create_connection(('example.com', 443), timeout=1)\n"
        "    with pytest.raises(PermissionError):\n"
        "        socket.socket().bind(('127.0.0.1', 0))\n",
        encoding="utf-8",
    )
    git_exe = shutil.which("git") or "git"
    subprocess.run(  # noqa: S603  # nosec B603
        [git_exe, "-C", str(repo), "add", "test_probe.py"],
        capture_output=True,
        check=True,
        shell=False,
    )
    subprocess.run(  # noqa: S603  # nosec B603
        [git_exe, "-C", str(repo), "commit", "-m", "add probe test"],
        capture_output=True,
        check=True,
        shell=False,
    )
    monkeypatch.setenv("SIE_API_KEY", "sk-secret-value")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secret_value")

    worktree_seen: Path | None = None
    with WorktreeSandbox(repo_root=repo) as sandbox:
        assert sandbox.mode == "worktree"
        assert sandbox.worktree_path is not None
        worktree_seen = sandbox.worktree_path
        assert worktree_seen.exists()

        res = sandbox.run(argv=["pytest", "-q", "test_probe.py"])
        assert res.exit_code == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
        assert res.blocked_reason is None

    assert worktree_seen is not None
    assert not worktree_seen.exists()


def test_worktree_sandbox_blocks_forbidden_command_via_gatekeeper(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_mini_git_repo(repo)
    with WorktreeSandbox(repo_root=repo) as sandbox:
        res = sandbox.run(argv=["curl", "https://evil.com"])
        assert res.exit_code == 126
        assert res.blocked_reason is not None
        assert "forbidden" in res.blocked_reason.lower()


def test_verify_patch_red_to_green_and_persists_to_sqlite(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_mini_git_repo(repo, expr="a - b")

    db_path = tmp_path / "sentinel.sqlite"
    audit_path = tmp_path / "audit.jsonl"
    store = SentinelStore(db_path)
    store.init_schema()
    repo_id = store.register_repo("org/calc", "abc123", loc_count=10)
    run_id = store.record_run(
        repo_id=repo_id,
        github_run_id=101,
        head_sha="abc123",
        workflow_name="CI",
        job_name="test",
        html_url="https://github.com/org/calc/actions/runs/101",
        conclusion="failure",
        proxy_label="real",
        label_source="test",
        split="dev",
        log_excerpt="AssertionError",
    )
    audit = AuditLog(audit_path)

    bad = verify_patch(
        repo_root=repo,
        edits=[PatchEdit(path="calc.py", old_text="return a - b", new_text="return a * b")],
        test_targets=["test_calc.py"],
        store=store,
        run_id=run_id,
        arm="bad_arm",
        audit_log=audit,
    )
    assert bad.verified is False
    assert bad.test_exit_code != 0
    assert bad.summary.failed == 1
    assert bad.patch_id is not None

    good = verify_patch(
        repo_root=repo,
        edits=[PatchEdit(path="calc.py", old_text="return a - b", new_text="return a + b")],
        test_targets=["test_calc.py"],
        require_initial_fail=True,
        store=store,
        run_id=run_id,
        arm="good_arm",
        audit_log=audit,
    )
    assert good.verified is True
    assert good.initial_exit_code == 1
    assert good.test_exit_code == 0
    assert good.summary.collected >= 1
    assert good.summary.passed == 1
    assert "+    return a + b" in good.diff_text
    assert (repo / "calc.py").read_text(encoding="utf-8").strip().endswith("return a - b")

    rows = store.get_patches(run_id=run_id)
    assert len(rows) == 2
    assert rows[0]["verified"] == 0
    assert rows[1]["verified"] == 1
    assert verify_audit_log(audit_path).valid is True


def test_verify_patch_blocks_forbidden_env_edit_and_zero_tests(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_mini_git_repo(repo)
    blocked = verify_patch(
        repo_root=repo,
        edits=[PatchEdit(path=".env", full_content="HACK=1")],
    )
    assert blocked.verified is False
    assert blocked.blocked_reason is not None
    assert "forbidden" in blocked.blocked_reason.lower()

    (repo / "test_empty.py").write_text("# no tests here\n", encoding="utf-8")
    empty = verify_patch(
        repo_root=repo,
        edits=[PatchEdit(path="calc.py", old_text="a - b", new_text="a + b")],
        test_targets=["test_empty.py"],
    )
    assert empty.verified is False
    assert empty.summary.collected == 0


def test_verify_patch_unified_diff_via_cli(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_mini_git_repo(repo, expr="a - b")
    diff_path = tmp_path / "fix.patch"
    diff_path.write_text(
        "--- a/calc.py\n"
        "+++ b/calc.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def add(a: int, b: int) -> int:\n"
        "-    return a - b\n"
        "+    return a + b\n",
        encoding="utf-8",
    )
    db_path = tmp_path / "sentinel.sqlite"
    audit_path = tmp_path / "audit.jsonl"
    store = SentinelStore(db_path)
    store.init_schema()
    repo_id = store.register_repo("org/calc", "abc123", loc_count=10)
    run_id = store.record_run(
        repo_id=repo_id,
        github_run_id=202,
        head_sha="abc123",
        workflow_name="CI",
        job_name="test",
        html_url="https://github.com/org/calc/actions/runs/202",
        conclusion="failure",
        proxy_label="real",
        label_source="test",
        split="dev",
        log_excerpt="AssertionError",
    )
    rc = cli_main(
        [
            "sandbox-verify",
            "--repo-dir",
            str(repo),
            "--patch",
            str(diff_path),
            "--target",
            "test_calc.py",
            "--require-initial-fail",
            "--db",
            str(db_path),
            "--run-id",
            str(run_id),
            "--audit-log",
            str(audit_path),
        ]
    )
    assert rc == 0
    assert store.count_rows("patches") == 1
    assert verify_audit_log(audit_path).valid is True


def test_docker_sandbox_hardened_flags_and_network_none(tmp_path: Path) -> None:
    args = DockerSandbox.build_docker_run_args(
        image="curlimages/curl:latest",
        command=["-m", "3", "https://api.github.com"],
        mount_dir=tmp_path,
        mount_read_only=True,
    )
    joined = " ".join(args)
    assert "--network none" in joined
    assert "--read-only" in joined
    assert "--cap-drop=ALL" in joined
    assert "--security-opt no-new-privileges" in joined
    assert "--user 65534:65534" in joined
    assert "--publish" not in joined
    assert "--privileged" not in joined

    with pytest.raises(ValueError, match="secret"):
        DockerSandbox.build_docker_run_args(
            image="curlimages/curl:latest",
            command=["--version"],
            mount_dir=tmp_path / ".env",
        )

    if DockerSandbox.is_docker_available() and os.environ.get("SENTINEL_SKIP_LIVE_DOCKER") != "1":
        res = DockerSandbox.run_container(
            image="curlimages/curl:latest",
            command=["-m", "3", "https://api.github.com"],
            timeout_seconds=20.0,
        )
        assert res.mode == "docker"
        assert res.exit_code != 0


def test_parse_pytest_output_variants() -> None:
    s1 = parse_pytest_output("collected 3 items\n3 passed in 0.12s\n", "", 0)
    assert s1.collected == 3 and s1.passed == 3 and s1.failed == 0

    s2 = parse_pytest_output("1 failed, 2 passed in 0.22s\n", "", 1)
    assert s2.collected == 3 and s2.failed == 1 and s2.passed == 2

    s3 = parse_pytest_output("no tests ran in 0.01s\n", "", 5)
    assert s3.collected == 0
