"""File permission helpers for sensitive local store files."""

from __future__ import annotations

import getpass
import os
import re
import shutil
import stat

# Fixed-executable ACL tightening on Windows (always shell=False).
import subprocess  # nosec B404
from pathlib import Path

_SAFE_USERNAME_RE = re.compile(r"^[A-Za-z0-9._ -]+$")


def restrict_owner_only(path: Path) -> None:
    """Restrict file permissions on ``path`` to the current owner only.

    Uses ``os.chmod(0o600)`` on all platforms and tightens NTFS ACLs via
    ``icacls`` on Windows without invoking a shell.
    """
    if not path.exists():
        raise FileNotFoundError(f"Cannot restrict permissions on missing file: {path}")

    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)

    if os.name == "nt":
        icacls_exe = shutil.which("icacls")
        if icacls_exe is None:
            return
        username = os.environ.get("USERNAME") or getpass.getuser()
        if not _SAFE_USERNAME_RE.match(username):
            raise ValueError(f"Refusing unexpected OS username format: {username!r}")
        # Fixed system binary and validated local username, shell=False.
        # Include Delete (D) so owner can rotate/remove/restore local DB files.
        result = subprocess.run(  # noqa: S603  # nosec B603
            [
                icacls_exe,
                str(path),
                "/inheritance:r",
                "/grant:r",
                f"{username}:(R,W,D)",
            ],
            shell=False,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise PermissionError(
                f"Failed to set owner-only ACL on {path}: {result.stderr or result.stdout}"
            )
