"""Isolated sandbox runners (disposable git worktree + network-off Docker container)."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess  # nosec B404
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

from sentinel.gatekeeper import Gatekeeper
from sentinel.gatekeeper.policy import DEFAULT_POLICY_PATH
from sentinel.store import AuditLog

_SAFE_ENV_KEYS = (
    "PATH",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "OS",
    "HOME",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TERM",
    "VIRTUAL_ENV",
)

_SITECUSTOMIZE_CODE = '''"""SENTINEL sandbox guard: block outbound network and listening sockets."""

import os
import socket

if os.environ.get("SENTINEL_SANDBOX_NO_NET") == "1":

    def _blocked_network(*_args, **_kwargs):
        raise PermissionError("SENTINEL sandbox blocks outbound network and listening sockets.")

    socket.socket.connect = _blocked_network  # type: ignore[method-assign]
    socket.socket.connect_ex = _blocked_network  # type: ignore[method-assign]
    socket.socket.bind = _blocked_network  # type: ignore[method-assign]
    socket.socket.listen = _blocked_network  # type: ignore[method-assign]
    socket.create_connection = _blocked_network  # type: ignore[assignment]
    socket.create_server = _blocked_network  # type: ignore[assignment]
    socket.getaddrinfo = _blocked_network  # type: ignore[assignment]
'''


@dataclass(frozen=True)
class SandboxResult:
    """Result of executing a command inside an isolated SENTINEL sandbox."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_ms: float
    mode: str
    sandbox_root: Path
    blocked_reason: str | None = None


def _build_sandbox_env(pyguard_dir: Path | None, tmp_dir: Path) -> dict[str, str]:
    """Construct a secret-stripped subprocess environment for sandbox execution."""
    env: dict[str, str] = {}
    for key in _SAFE_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val

    tmp_str = str(tmp_dir.resolve())
    env["TEMP"] = tmp_str
    env["TMP"] = tmp_str
    env["TMPDIR"] = tmp_str
    env["PYTEST_DEBUG_TEMPROOT"] = tmp_str
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUTF8"] = "1"
    env["SENTINEL_SANDBOX_NO_NET"] = "1"
    if pyguard_dir is not None:
        env["PYTHONPATH"] = str(pyguard_dir.resolve())
    return env


def _join_command(argv: list[str]) -> str:
    if os.name == "nt":
        return subprocess.list2cmdline(argv)
    return shlex.join(argv)


def _split_command(command: str) -> list[str]:
    return shlex.split(command, posix=(os.name != "nt"))


def _resolve_sandbox_argv(tokens: list[str]) -> list[str]:
    """Map pytest/python invocations onto the active venv interpreter with pyguard active."""
    if not tokens:
        raise ValueError("Cannot execute empty command.")
    exe = Path(tokens[0]).name.lower()
    if exe.endswith(".exe"):
        exe = exe[:-4]
    if exe in {"python", "python3"}:
        return [sys.executable, *tokens[1:]]
    if exe == "pytest":
        return [sys.executable, "-m", "pytest", *tokens[1:]]
    return list(tokens)


class WorktreeSandbox:
    """Context manager creating a disposable, network-blocked git worktree sandbox."""

    def __init__(
        self,
        repo_root: Path,
        *,
        ref: str | None = None,
        gatekeeper: Gatekeeper | None = None,
        audit_log: AuditLog | None = None,
        policy_path: Path = DEFAULT_POLICY_PATH,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.ref = ref
        self._external_gatekeeper = gatekeeper
        self.audit_log = audit_log
        self.policy_path = policy_path
        self.timeout_seconds = timeout_seconds

        self._temp_dir: Path | None = None
        self._pyguard_dir: Path | None = None
        self._tmp_dir: Path | None = None
        self.worktree_path: Path | None = None
        self.mode: str = "worktree"
        self._is_git_worktree = False
        self.gatekeeper: Gatekeeper | None = None

    def __enter__(self) -> WorktreeSandbox:
        temp_dir = Path(tempfile.mkdtemp(prefix="sentinel_sbx_")).resolve()
        pyguard_dir = temp_dir / "_pyguard"
        tmp_dir = temp_dir / "_tmp"
        worktree_path = temp_dir / "repo"

        pyguard_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        (pyguard_dir / "sitecustomize.py").write_text(_SITECUSTOMIZE_CODE, encoding="utf-8")

        self._temp_dir = temp_dir
        self._pyguard_dir = pyguard_dir
        self._tmp_dir = tmp_dir
        self.worktree_path = worktree_path

        git_marker = self.repo_root / ".git"
        if git_marker.exists():
            target_ref = self.ref or "HEAD"
            git_exe = shutil.which("git") or "git"
            proc = subprocess.run(  # noqa: S603  # nosec B603
                [
                    git_exe,
                    "-C",
                    str(self.repo_root),
                    "worktree",
                    "add",
                    "--detach",
                    str(worktree_path),
                    target_ref,
                ],
                capture_output=True,
                text=True,
                shell=False,
                timeout=30,
                check=False,
            )
            if proc.returncode != 0:
                shutil.rmtree(temp_dir, ignore_errors=True)
                raise RuntimeError(
                    f"git worktree add failed (exit {proc.returncode}): {proc.stderr.strip()}"
                )
            self._is_git_worktree = True
            self.mode = "worktree"
        else:
            shutil.copytree(
                self.repo_root,
                worktree_path,
                ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__", "*.sqlite*"),
            )
            self._is_git_worktree = False
            self.mode = "copy"

        if self._external_gatekeeper is not None:
            self._external_gatekeeper.sandbox_root = worktree_path
            self.gatekeeper = self._external_gatekeeper
        else:
            self.gatekeeper = Gatekeeper(
                workspace_root=self.repo_root,
                sandbox_root=worktree_path,
                policy_path=self.policy_path,
                audit_log=self.audit_log,
            )

        if self.audit_log is not None:
            self.audit_log.append(
                event_type="sandbox_enter",
                actor="sandbox",
                tier=1,
                payload={
                    "mode": self.mode,
                    "repo_root": str(self.repo_root),
                    "sandbox_root": str(worktree_path),
                    "ref": self.ref or "HEAD",
                },
            )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._is_git_worktree and self.worktree_path is not None:
            git_exe = shutil.which("git") or "git"
            subprocess.run(  # noqa: S603  # nosec B603
                [
                    git_exe,
                    "-C",
                    str(self.repo_root),
                    "worktree",
                    "remove",
                    "--force",
                    str(self.worktree_path),
                ],
                capture_output=True,
                text=True,
                shell=False,
                timeout=30,
                check=False,
            )
            subprocess.run(  # noqa: S603  # nosec B603
                [git_exe, "-C", str(self.repo_root), "worktree", "prune"],
                capture_output=True,
                text=True,
                shell=False,
                timeout=30,
                check=False,
            )
        if self._temp_dir is not None:
            shutil.rmtree(self._temp_dir, ignore_errors=True)
        if self.audit_log is not None:
            self.audit_log.append(
                event_type="sandbox_exit",
                actor="sandbox",
                tier=1,
                payload={
                    "mode": self.mode,
                    "sandbox_root": str(self.worktree_path) if self.worktree_path else "",
                },
            )

    def require_ready(self) -> tuple[Path, Path, Gatekeeper]:
        if (
            self.worktree_path is None
            or self._tmp_dir is None
            or self.gatekeeper is None
        ):
            raise RuntimeError("WorktreeSandbox must be used inside a 'with' context.")
        return self.worktree_path, self._tmp_dir, self.gatekeeper

    def run(
        self,
        argv: list[str] | None = None,
        *,
        command: str | None = None,
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        """Authorize a test command via Gatekeeper and execute it inside the sandbox."""
        worktree_path, tmp_dir, gatekeeper = self.require_ready()
        if (argv is None) == (command is None):
            raise ValueError("Specify exactly one of 'argv' or 'command'.")

        cmd_str = _join_command(argv) if argv is not None else str(command)
        decision = gatekeeper.authorize_tool_call(
            tool_name="run_tests",
            arguments={"command": cmd_str},
            in_sandbox=True,
            use_layer2_sie=False,
        )
        if not decision.allowed:
            reason = "; ".join(decision.reasons)
            return SandboxResult(
                exit_code=126,
                stdout="",
                stderr=reason,
                timed_out=False,
                duration_ms=0.0,
                mode=self.mode,
                sandbox_root=worktree_path,
                blocked_reason=reason,
            )

        tokens = list(argv) if argv is not None else _split_command(cmd_str)
        exec_argv = _resolve_sandbox_argv(tokens)
        env = _build_sandbox_env(self._pyguard_dir, tmp_dir)
        timeout = timeout_seconds if timeout_seconds is not None else self.timeout_seconds

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(  # noqa: S603  # nosec B603
                exec_argv,
                cwd=worktree_path,
                env=env,
                capture_output=True,
                text=True,
                shell=False,
                timeout=timeout,
                check=False,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return SandboxResult(
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                timed_out=False,
                duration_ms=elapsed_ms,
                mode=self.mode,
                sandbox_root=worktree_path,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            out = exc.stdout if isinstance(exc.stdout, str) else ""
            err = exc.stderr if isinstance(exc.stderr, str) else f"Timed out after {timeout}s"
            return SandboxResult(
                exit_code=124,
                stdout=out,
                stderr=err,
                timed_out=True,
                duration_ms=elapsed_ms,
                mode=self.mode,
                sandbox_root=worktree_path,
            )

    def git_diff(self) -> str:
        """Return unified git diff produced inside the worktree sandbox."""
        worktree_path, _, _ = self.require_ready()
        if not self._is_git_worktree:
            return ""
        git_exe = shutil.which("git") or "git"
        proc = subprocess.run(  # noqa: S603  # nosec B603
            [git_exe, "-C", str(worktree_path), "diff", "--no-ext-diff"],
            capture_output=True,
            text=True,
            shell=False,
            timeout=15,
            check=False,
        )
        return proc.stdout if proc.returncode == 0 else ""


class DockerSandbox:
    """Hardened non-root, network-none Docker execution wrapper (zero ports exposed)."""

    @staticmethod
    def is_docker_available(timeout_seconds: float = 5.0) -> bool:
        """Return True if Docker CLI and daemon respond cleanly."""
        docker_exe = shutil.which("docker")
        if docker_exe is None:
            return False
        try:
            proc = subprocess.run(  # noqa: S603  # nosec B603
                [docker_exe, "info", "--format", "{{.ServerVersion}}"],
                capture_output=True,
                text=True,
                shell=False,
                timeout=timeout_seconds,
                check=False,
            )
            return proc.returncode == 0 and bool(proc.stdout.strip())
        except (OSError, subprocess.TimeoutExpired):
            return False

    @staticmethod
    def build_docker_run_args(
        *,
        image: str,
        command: list[str],
        mount_dir: Path | None = None,
        mount_read_only: bool = True,
        cpus: str = "1",
        memory: str = "512m",
        pids_limit: int = 128,
        user: str = "65534:65534",
    ) -> list[str]:
        """Build hardened docker run flags (--network none, read-only, non-root, zero ports)."""
        if not image.strip():
            raise ValueError("Docker image name must be non-empty.")
        if not command:
            raise ValueError("Container command must be non-empty.")

        docker_exe = shutil.which("docker") or "docker"
        args = [
            docker_exe,
            "run",
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            user,
            f"--cpus={cpus}",
            f"--memory={memory}",
            f"--pids-limit={pids_limit}",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",  # noqa: S108  # nosec B108
        ]
        if mount_dir is not None:
            resolved = mount_dir.resolve()
            if resolved.name.startswith(".env"):
                raise ValueError("Refusing to mount secret .env path into Docker sandbox.")
            mode = "ro" if mount_read_only else "rw"
            args.extend(["-v", f"{resolved}:/workspace:{mode}", "-w", "/workspace"])

        args.append(image)
        args.extend(command)
        return args

    @classmethod
    def run_container(
        cls,
        *,
        image: str,
        command: list[str],
        mount_dir: Path | None = None,
        mount_read_only: bool = True,
        timeout_seconds: float = 30.0,
        cpus: str = "1",
        memory: str = "512m",
        pids_limit: int = 128,
    ) -> SandboxResult:
        """Execute a command inside a hardened --network none Docker container."""
        args = cls.build_docker_run_args(
            image=image,
            command=command,
            mount_dir=mount_dir,
            mount_read_only=mount_read_only,
            cpus=cpus,
            memory=memory,
            pids_limit=pids_limit,
        )
        root = mount_dir.resolve() if mount_dir is not None else Path.cwd()
        tmp_dir = Path(tempfile.gettempdir())
        env = _build_sandbox_env(None, tmp_dir)

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(  # noqa: S603  # nosec B603
                args,
                env=env,
                capture_output=True,
                text=True,
                shell=False,
                timeout=timeout_seconds,
                check=False,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return SandboxResult(
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                timed_out=False,
                duration_ms=elapsed_ms,
                mode="docker",
                sandbox_root=root,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            out = exc.stdout if isinstance(exc.stdout, str) else ""
            err = (
                exc.stderr
                if isinstance(exc.stderr, str)
                else f"Timed out after {timeout_seconds}s"
            )
            return SandboxResult(
                exit_code=124,
                stdout=out,
                stderr=err,
                timed_out=True,
                duration_ms=elapsed_ms,
                mode="docker",
                sandbox_root=root,
            )
