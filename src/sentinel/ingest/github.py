"""Read-only GitHub Actions ingestion through ``AllowListedHttpClient``."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sentinel.ingest.labels import assign_proxy_label
from sentinel.ingest.redact import redact_log_text
from sentinel.ingest.split import assign_dev_heldout_split
from sentinel.net import AllowListedHttpClient, DisallowedHostError, HttpStatusError
from sentinel.sie import SentinelSIE, load_dotenv_safe
from sentinel.store import SentinelStore

GITHUB_API_BASE = "https://api.github.com"
GITHUB_LOG_REDIRECT_SUFFIXES: tuple[str, ...] = (
    ".blob.core.windows.net",
    ".actions.githubusercontent.com",
)
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_GH_TS_PREFIX_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+Z\s*")


class GitHubAuthError(RuntimeError):
    """Raised loudly when ``GITHUB_TOKEN`` is missing or rejected."""


@dataclass(frozen=True)
class IngestedRun:
    """Redacted, proxy-labelled CI failure record."""

    github_run_id: int
    head_sha: str
    workflow_name: str
    job_name: str
    html_url: str
    conclusion: str
    proxy_label: str
    label_source: str
    label_reason: str
    split: str
    log_excerpt: str
    fix_commit_sha: str | None
    fix_files: list[str]


class GitHubIngestor:
    """Read-only GitHub Actions REST client constrained to ``api.github.com``."""

    def __init__(
        self,
        *,
        store: SentinelStore | None = None,
        http_client: AllowListedHttpClient | None = None,
        env_path: Path = Path(".env"),
        require_token: bool = True,
    ) -> None:
        load_dotenv_safe(env_path)
        token = os.environ.get("GITHUB_TOKEN", "").strip()
        if require_token and not token:
            raise GitHubAuthError(
                "GITHUB_TOKEN is not set in environment or .env. "
                "Create a read-only fine-grained token and add it to .env."
            )
        self._token = token
        self._store = store
        self._commit_files_cache: dict[str, list[str]] = {}
        self._blocked_redirect_hosts: set[str] = set()
        record_cb = (
            (
                lambda rec: store.record_outbound_call(
                    timestamp=rec.timestamp,
                    method=rec.method,
                    host=rec.host,
                    path=rec.path,
                    status_code=rec.status_code,
                    duration_ms=rec.duration_ms,
                )
            )
            if store is not None
            else None
        )
        if http_client is not None:
            self._http = http_client
            self._log_http = http_client
        else:
            self._http = AllowListedHttpClient(on_record=record_cb)
            # Separate client used ONLY for GitHub /actions/jobs/{id}/logs signed redirects.
            # AllowListedHttpClient strips Authorization header on cross-host redirects.
            self._log_http = AllowListedHttpClient(
                extra_allowed_host_suffixes=GITHUB_LOG_REDIRECT_SUFFIXES,
                on_record=record_cb,
            )

    @property
    def blocked_redirect_hosts(self) -> list[str]:
        """Hosts outside the allow-list that GitHub redirects attempted to reach."""
        return sorted(self._blocked_redirect_hosts)

    def _headers(self) -> dict[str, str]:
        hdrs = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "sentinel-ci-agent",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self._token:
            hdrs["Authorization"] = f"Bearer {self._token}"
        return hdrs

    def _get_json(self, path: str) -> Any:
        url = f"{GITHUB_API_BASE}{path}"
        return self._http.request("GET", url, headers=self._headers()).json()

    def get_repo_info(self, owner_repo: str) -> dict[str, Any]:
        """Fetch repository metadata (default branch, visibility, etc.)."""
        data = self._get_json(f"/repos/{owner_repo}")
        if not isinstance(data, dict):
            raise RuntimeError(f"Unexpected repo response shape for {owner_repo}")
        return data

    def get_branch_head_sha(self, owner_repo: str, branch: str) -> str:
        """Fetch the current commit SHA of ``branch``."""
        data = self._get_json(f"/repos/{owner_repo}/commits/{branch}")
        sha = data.get("sha") if isinstance(data, dict) else None
        if not sha:
            raise RuntimeError(f"Could not resolve head SHA for {owner_repo}@{branch}")
        return str(sha)

    def list_failed_runs(
        self,
        owner_repo: str,
        *,
        limit: int = 40,
        max_pages: int = 10,
    ) -> list[dict[str, Any]]:
        """Collect up to ``limit`` failed/timed_out completed workflow runs."""
        collected: list[dict[str, Any]] = []
        for page in range(1, max_pages + 1):
            data = self._get_json(
                f"/repos/{owner_repo}/actions/runs?status=completed&per_page=100&page={page}"
            )
            runs = data.get("workflow_runs") if isinstance(data, dict) else None
            if not isinstance(runs, list) or not runs:
                break
            for run in runs:
                conclusion = str(run.get("conclusion") or "")
                if conclusion in {"failure", "timed_out"}:
                    collected.append(run)
                    if len(collected) >= limit:
                        return collected
        return collected

    def has_passing_same_sha_rerun(self, owner_repo: str, head_sha: str) -> bool:
        """Check whether a completed run on the exact same ``head_sha`` succeeded."""
        data = self._get_json(
            f"/repos/{owner_repo}/actions/runs?head_sha={head_sha}&status=completed&per_page=20"
        )
        runs = data.get("workflow_runs") if isinstance(data, dict) else None
        if not isinstance(runs, list):
            return False
        return any(str(r.get("conclusion") or "") == "success" for r in runs)

    def get_commit_changed_files(self, owner_repo: str, sha: str) -> list[str]:
        """Fetch changed file paths for commit ``sha`` (cached)."""
        if sha in self._commit_files_cache:
            return self._commit_files_cache[sha]
        data = self._get_json(f"/repos/{owner_repo}/commits/{sha}")
        files = data.get("files") if isinstance(data, dict) else None
        paths = (
            [str(f["filename"]) for f in files if isinstance(f, dict) and f.get("filename")]
            if isinstance(files, list)
            else []
        )
        self._commit_files_cache[sha] = paths
        return paths

    def list_recent_branch_commits(
        self, owner_repo: str, branch: str, *, pages: int = 2
    ) -> list[str]:
        """Return recent commit SHAs on ``branch`` in reverse chronological order."""
        shas: list[str] = []
        for page in range(1, pages + 1):
            data = self._get_json(
                f"/repos/{owner_repo}/commits?sha={branch}&per_page=100&page={page}"
            )
            if not isinstance(data, list) or not data:
                break
            for entry in data:
                if isinstance(entry, dict) and entry.get("sha"):
                    shas.append(str(entry["sha"]))
        return shas

    def list_pr_commits(self, owner_repo: str, pr_number: int) -> list[str]:
        """Return commit SHAs for pull request ``pr_number`` in chronological order."""
        data = self._get_json(f"/repos/{owner_repo}/pulls/{pr_number}/commits?per_page=100")
        if not isinstance(data, list):
            return []
        return [str(entry["sha"]) for entry in data if isinstance(entry, dict) and entry.get("sha")]

    def list_recent_pulls(self, owner_repo: str, *, pages: int = 2) -> list[dict[str, Any]]:
        """Return recent pull requests (open + closed) for branch/title matching."""
        pulls: list[dict[str, Any]] = []
        for page in range(1, pages + 1):
            data = self._get_json(
                f"/repos/{owner_repo}/pulls?state=all&sort=updated&direction=desc&per_page=100&page={page}"
            )
            if not isinstance(data, list) or not data:
                break
            pulls.extend(p for p in data if isinstance(p, dict))
        return pulls

    def _fetch_job_diagnostics(self, owner_repo: str, run_id: int) -> tuple[str, str]:
        """Return ``(failing_job_name, raw_diagnostic_text)`` staying within allow-list."""
        jobs_data = self._get_json(f"/repos/{owner_repo}/actions/runs/{run_id}/jobs?per_page=100")
        jobs = jobs_data.get("jobs") if isinstance(jobs_data, dict) else None
        if not isinstance(jobs, list) or not jobs:
            return "unknown", ""

        failed_jobs = [j for j in jobs if j.get("conclusion") in {"failure", "timed_out"}]
        target_job = failed_jobs[0] if failed_jobs else jobs[0]
        job_id = int(target_job["id"])
        job_name = str(target_job.get("name") or "unknown")

        lines: list[str] = [f"Job: {job_name} (conclusion={target_job.get('conclusion')})"]
        for step in target_job.get("steps") or []:
            if isinstance(step, dict) and step.get("conclusion") in {"failure", "timed_out"}:
                lines.append(
                    f"Failed step #{step.get('number')}: {step.get('name')} "
                    f"(conclusion={step.get('conclusion')})"
                )

        # Fetch check-run annotations (stays on api.github.com).
        try:
            ann_data = self._get_json(f"/repos/{owner_repo}/check-runs/{job_id}/annotations")
            if isinstance(ann_data, list):
                for ann in ann_data[:15]:
                    if isinstance(ann, dict):
                        path = ann.get("path") or ""
                        line = ann.get("start_line") or ""
                        msg = ann.get("message") or ann.get("title") or ""
                        lines.append(f"Annotation {path}:{line}: {msg}")
        except HttpStatusError:
            pass

        # Fetch signed job log tail via _log_http (Authorization is stripped on redirect).
        try:
            resp = self._log_http.request(
                "GET",
                f"{GITHUB_API_BASE}/repos/{owner_repo}/actions/jobs/{job_id}/logs",
                headers=self._headers(),
            )
            raw_log = resp.body.decode("utf-8", errors="replace")
            cleaned_lines = [
                _GH_TS_PREFIX_RE.sub("", _ANSI_ESCAPE_RE.sub("", ln)).strip()
                for ln in raw_log.splitlines()
            ]
            non_empty = [
                ln
                for ln in cleaned_lines
                if ln
                and "Cleaning up orphan processes" not in ln
                and "Removing includeIf entries" not in ln
                and "http.https://github.com/.extraheader" not in ln
            ]
            selected: list[str] = []
            # Prefer pytest FAILURES/ERRORS/summary sections or explicit ##[error] lines.
            anchor_indices = [
                idx
                for idx, ln in enumerate(non_empty)
                if any(
                    tok in ln
                    for tok in (
                        "=== FAILURES ===",
                        "=== ERRORS ===",
                        "short test summary info",
                        "FAILED ",
                        "##[error]",
                        "Traceback (most recent call last)",
                        "Could not resolve",
                        "Temporary failure in name resolution",
                        "timed out",
                        "ECONNRESET",
                        "502 Bad Gateway",
                        "503 Service Unavailable",
                    )
                )
            ]
            if anchor_indices:
                first = max(0, anchor_indices[0] - 2)
                selected.extend(non_empty[first : first + 45])
                if len(anchor_indices) > 1:
                    last = max(0, anchor_indices[-1] - 2)
                    if last >= first + 45:
                        selected.extend(non_empty[last : last + 20])
            else:
                selected.extend(non_empty[-40:])
            lines.extend(list(dict.fromkeys(selected))[:60])
        except DisallowedHostError as exc:
            self._blocked_redirect_hosts.add(str(exc))
        except HttpStatusError:
            pass

        return job_name, "\n".join(lines)


def ingest_target_runs(
    *,
    owner_repo: str,
    store: SentinelStore,
    ingestor: GitHubIngestor,
    sie: SentinelSIE | None = None,
    use_sie_pii: bool = True,
    limit: int = 35,
    seed: int = 42,
    heldout_ratio: float = 0.4,
    out_jsonl_path: Path = Path("data/runs.jsonl"),
    loc_count: int | None = None,
    pinned_sha: str | None = None,
) -> list[IngestedRun]:
    """Ingest failed GitHub Actions runs, redact logs, assign proxy labels & split."""
    store.init_schema()
    repo_info = ingestor.get_repo_info(owner_repo)
    default_branch = str(repo_info.get("default_branch") or "main")
    resolved_sha = pinned_sha or ingestor.get_branch_head_sha(owner_repo, default_branch)
    repo_id = store.register_repo(owner_repo, resolved_sha, loc_count=loc_count)

    branch_commits = ingestor.list_recent_branch_commits(owner_repo, default_branch, pages=5)
    commit_index = {sha: idx for idx, sha in enumerate(branch_commits)}
    try:
        recent_pulls = ingestor.list_recent_pulls(owner_repo, pages=2)
    except HttpStatusError:
        recent_pulls = []
    pulls_by_branch = {
        str((p.get("head") or {}).get("ref") or ""): p
        for p in recent_pulls
        if (p.get("head") or {}).get("ref")
    }
    raw_runs = ingestor.list_failed_runs(owner_repo, limit=limit)

    drafts: list[dict[str, Any]] = []
    for run in raw_runs:
        run_id = int(run["id"])
        head_sha = str(run.get("head_sha") or "")
        head_branch = str(run.get("head_branch") or "")
        workflow_name = str(run.get("name") or "unknown")
        html_url = str(run.get("html_url") or "")
        conclusion = str(run.get("conclusion") or "failure")

        job_name, raw_diag = ingestor._fetch_job_diagnostics(owner_repo, run_id)
        commit_title = str((run.get("head_commit") or {}).get("message") or "").splitlines()[0:1]
        # Keep diagnostic excerpt compact from the extracted failure section.
        combined_text = (
            f"Workflow: {workflow_name}\nCommit msg: {commit_title[0] if commit_title else ''}\n"
            f"{raw_diag[:2800]}"
        )
        redacted_excerpt, _warnings = redact_log_text(
            combined_text,
            sie=sie,
            use_sie_pii=use_sie_pii,
        )

        same_sha_pass = (
            ingestor.has_passing_same_sha_rerun(owner_repo, head_sha) if head_sha else False
        )
        candidate_fixes: list[tuple[str, list[str]]] = []
        if not same_sha_pass and head_sha in commit_index:
            pos = commit_index[head_sha]
            # Commits newer than head_sha sit at lower indices (0 .. pos-1).
            newer_shas = branch_commits[max(0, pos - 3) : pos]
            for fix_sha in reversed(newer_shas):
                files = ingestor.get_commit_changed_files(owner_repo, fix_sha)
                if files:
                    candidate_fixes.append((fix_sha, files))
        elif not same_sha_pass:
            prs = run.get("pull_requests") or []
            if isinstance(prs, list) and prs and isinstance(prs[0], dict) and prs[0].get("number"):
                pr_num = int(prs[0]["number"])
                try:
                    pr_shas = ingestor.list_pr_commits(owner_repo, pr_num)
                except HttpStatusError:
                    pr_shas = []
                if head_sha in pr_shas:
                    idx = pr_shas.index(head_sha)
                    for fix_sha in pr_shas[idx + 1 : idx + 4]:
                        files = ingestor.get_commit_changed_files(owner_repo, fix_sha)
                        if files:
                            candidate_fixes.append((fix_sha, files))
            if not candidate_fixes and head_branch and head_branch in pulls_by_branch:
                matched_pr = pulls_by_branch[head_branch]
                pr_sha = str(
                    matched_pr.get("merge_commit_sha")
                    or (matched_pr.get("head") or {}).get("sha")
                    or ""
                )
                if pr_sha and pr_sha != head_sha:
                    try:
                        files = ingestor.get_commit_changed_files(owner_repo, pr_sha)
                        if files:
                            candidate_fixes.append((pr_sha, files))
                    except HttpStatusError:
                        pass

        label_res = assign_proxy_label(
            has_passing_same_sha_rerun=same_sha_pass,
            log_text=redacted_excerpt,
            candidate_fix_commits=candidate_fixes,
        )
        drafts.append(
            {
                "github_run_id": run_id,
                "head_sha": head_sha,
                "workflow_name": workflow_name,
                "job_name": job_name,
                "html_url": html_url,
                "conclusion": conclusion,
                "proxy_label": label_res.proxy_label,
                "label_source": label_res.label_source,
                "label_reason": label_res.reason,
                "log_excerpt": redacted_excerpt[-4000:],
                "fix_commit_sha": label_res.fix_commit_sha,
                "fix_files": list(label_res.fix_files),
            }
        )

    splits = assign_dev_heldout_split(
        drafts,
        key_fn=lambda d: d["github_run_id"],
        label_fn=lambda d: d["proxy_label"],
        seed=seed,
        heldout_ratio=heldout_ratio,
    )

    ingested: list[IngestedRun] = []
    out_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl_path.open("w", encoding="utf-8") as handle:
        for idx, item in enumerate(drafts):
            split_name = splits[idx]
            record = IngestedRun(
                github_run_id=int(item["github_run_id"]),
                head_sha=str(item["head_sha"]),
                workflow_name=str(item["workflow_name"]),
                job_name=str(item["job_name"]),
                html_url=str(item["html_url"]),
                conclusion=str(item["conclusion"]),
                proxy_label=str(item["proxy_label"]),
                label_source=str(item["label_source"]),
                label_reason=str(item["label_reason"]),
                split=split_name,
                log_excerpt=str(item["log_excerpt"]),
                fix_commit_sha=item["fix_commit_sha"],
                fix_files=list(item["fix_files"]),
            )
            store.record_run(
                repo_id=repo_id,
                github_run_id=record.github_run_id,
                head_sha=record.head_sha,
                workflow_name=record.workflow_name,
                job_name=record.job_name,
                html_url=record.html_url,
                conclusion=record.conclusion,
                proxy_label=record.proxy_label,
                label_source=record.label_source,
                split=record.split,
                log_excerpt=record.log_excerpt,
                fix_commit_sha=record.fix_commit_sha,
                fix_files=record.fix_files,
            )
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
            ingested.append(record)
    return ingested
