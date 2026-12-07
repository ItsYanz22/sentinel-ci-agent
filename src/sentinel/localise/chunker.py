"""Repository walker and line-bounded code chunker respecting .gitignore and size caps."""

from __future__ import annotations

import fnmatch
import hashlib
from dataclasses import dataclass
from pathlib import Path

_ALWAYS_IGNORE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".tox",
        ".nox",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "node_modules",
        "dist",
        "build",
    }
)

DEFAULT_CODE_EXTENSIONS: frozenset[str] = frozenset(
    {".py", ".pyi", ".toml", ".ini", ".cfg", ".yaml", ".yml"}
)


@dataclass(frozen=True)
class CodeChunk:
    """Line-bounded chunk of a repository source file."""

    file_path: str
    start_line: int
    end_line: int
    content_sha256: str
    text: str


def _parse_gitignore(gitignore_path: Path) -> list[str]:
    if not gitignore_path.exists():
        return []
    patterns: list[str] = []
    for raw in gitignore_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("!"):
            continue
        patterns.append(line.rstrip("/"))
    return patterns


def _is_gitignored(rel_posix: str, patterns: list[str]) -> bool:
    parts = rel_posix.split("/")
    name = parts[-1]
    if any(p in _ALWAYS_IGNORE_DIRS for p in parts):
        return True
    for pat in patterns:
        clean = pat.lstrip("/")
        if fnmatch.fnmatch(name, clean) or fnmatch.fnmatch(rel_posix, clean):
            return True
        if any(fnmatch.fnmatch(part, clean) for part in parts[:-1]):
            return True
    return False


def _is_binary_bytes(raw: bytes) -> bool:
    return b"\x00" in raw[:4096]


def chunk_repository(
    repo_root: Path,
    *,
    extensions: frozenset[str] = DEFAULT_CODE_EXTENSIONS,
    chunk_lines: int = 85,
    overlap_lines: int = 15,
    max_file_bytes: int = 256_000,
    max_chunk_chars: int = 3200,
) -> list[CodeChunk]:
    """Walk ``repo_root`` respecting ``.gitignore`` and split source files into chunks."""
    if not repo_root.exists():
        raise FileNotFoundError(f"Repository directory does not exist: {repo_root}")
    patterns = _parse_gitignore(repo_root / ".gitignore")
    step = max(1, chunk_lines - overlap_lines)
    chunks: list[CodeChunk] = []

    for path in sorted(repo_root.rglob("*")):
        rel_posix = path.relative_to(repo_root).as_posix()
        if path.is_dir():
            continue
        if _is_gitignored(rel_posix, patterns=patterns):
            continue
        if path.suffix.lower() not in extensions:
            continue
        try:
            if path.stat().st_size > max_file_bytes:
                continue
            raw_bytes = path.read_bytes()
        except OSError:
            continue
        if not raw_bytes or _is_binary_bytes(raw_bytes):
            continue

        text = raw_bytes.decode("utf-8", errors="replace")
        lines = text.splitlines()
        if not lines:
            continue

        for start_idx in range(0, len(lines), step):
            end_idx = min(len(lines), start_idx + chunk_lines)
            body = "\n".join(lines[start_idx:end_idx])
            header = f"# file: {rel_posix} (lines {start_idx + 1}-{end_idx})\n"
            chunk_text = f"{header}{body}"[:max_chunk_chars]
            digest = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()
            chunks.append(
                CodeChunk(
                    file_path=rel_posix,
                    start_line=start_idx + 1,
                    end_line=end_idx,
                    content_sha256=digest,
                    text=chunk_text,
                )
            )
            if end_idx >= len(lines):
                break
    return chunks
