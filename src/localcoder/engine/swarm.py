"""LocalKoder Parallel Git-Worktree Coding Swarm Engine (Zero-Bloat · Flight Mode + Multi-Vendor).

Runs multiple isolated coding agents in parallel git worktrees sharing one `.git` store:
  - Flight Mode (100% offline local LLM via LocalKoder's OpenAI /v1 endpoint)
  - Multi-Vendor mode (Claude Code CLI, Codex CLI, Gemini/agy, OpenCode, or LocalKoder CLI)
  - Dependency-ordered dry-run merge conflict check (`git merge-tree`) + optional test gate
  - Zero background daemon RAM when idle; persists compact swarm ledger in `~/.localkoder/swarms/`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

SWARMS_DIR = Path.home() / ".localkoder" / "swarms"


def _run_git(cwd: Path, args: list[str], timeout: float = 30.0) -> tuple[int, str, str]:
    p = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()


def _is_git_repo(cwd: Path) -> bool:
    rc, out, _ = _run_git(cwd, ["rev-parse", "--is-inside-work-tree"])
    return rc == 0 and out == "true"


def _swarm_state_file(swarm_id: str) -> Path:
    SWARMS_DIR.mkdir(parents=True, exist_ok=True)
    return SWARMS_DIR / f"{swarm_id}.json"


def _save_swarm(data: dict[str, Any]) -> None:
    _swarm_state_file(str(data["id"])).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def list_swarms(cwd: Path | None = None) -> dict[str, Any]:
    SWARMS_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for p in sorted(SWARMS_DIR.glob("swarm_*.json"), key=lambda x: x.stat().st_mtime, reverse=True)[:20]:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if cwd and str(Path(d.get("repo", "")).resolve()) != str(cwd.resolve()):
                continue
            rows.append(d)
        except Exception:
            continue
    return {
        "ok": True,
        "git_ready": _is_git_repo(cwd) if cwd else False,
        "swarms": rows,
        "available_backends": {
            "local_lk": bool(shutil.which("lk") or (Path.home() / ".local/bin/lk").is_file()),
            "claude": bool(shutil.which("claude")),
            "codex": bool(shutil.which("codex")),
            "agy": bool(shutil.which("agy")),
            "opencode": bool(shutil.which("opencode")),
        },
    }


def create_worktree_swarm(
    cwd: Path,
    tasks: list[dict[str, Any]],
    *,
    flight_mode: bool = True,
    backend: str = "local_lk",
    api_base: str = "http://127.0.0.1:8897/v1",
    model: str = "qwen4-35b-a3b",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Create isolated git worktrees (one branch per subtask) for parallel coding agents."""
    root = cwd.resolve()
    if not _is_git_repo(root):
        return {"ok": False, "error": f"Not a git repository: {root}. Run `git init` first."}
    if not tasks:
        return {"ok": False, "error": "Provide at least 1 task ({id, title, prompt, depends_on?})."}

    rc_b, base_branch, err_b = _run_git(root, ["rev-parse", "--abbrev-ref", "HEAD"])
    if rc_b != 0 or not base_branch:
        return {"ok": False, "error": f"Could not determine current git branch: {err_b}"}

    swarm_id = f"swarm_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    wt_root = root / ".lk-worktrees" / swarm_id
    workers: list[dict[str, Any]] = []

    for idx, t in enumerate(tasks[:8], 1):
        tid = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(t.get("id") or f"task-{idx}")).strip("-").lower() or f"task-{idx}"
        branch = f"lk/{swarm_id}/{tid}"
        wt_path = wt_root / tid
        w_entry = {
            "id": tid,
            "title": str(t.get("title") or tid),
            "prompt": str(t.get("prompt") or ""),
            "depends_on": list(t.get("depends_on") or []),
            "branch": branch,
            "worktree": str(wt_path),
            "backend": "local_lk" if flight_mode else str(t.get("backend") or backend),
            "status": "planned" if dry_run else "ready",
            "created_at": time.time(),
        }
        if not dry_run:
            wt_root.mkdir(parents=True, exist_ok=True)
            rc, out, err = _run_git(root, ["worktree", "add", "-b", branch, str(wt_path), base_branch])
            if rc != 0:
                w_entry["status"] = "error"
                w_entry["error"] = err or out
        workers.append(w_entry)

    swarm = {
        "id": swarm_id,
        "repo": str(root),
        "base_branch": base_branch,
        "flight_mode": bool(flight_mode),
        "api_base": api_base,
        "model": model,
        "dry_run": bool(dry_run),
        "created_at": time.time(),
        "workers": workers,
    }
    if not dry_run:
        _save_swarm(swarm)
    return {"ok": True, "swarm": swarm}


def _topo_sort_workers(workers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {w["id"]: w for w in workers}
    visited: set[str] = set()
    order: list[dict[str, Any]] = []

    def dfs(wid: str) -> None:
        if wid in visited or wid not in by_id:
            return
        visited.add(wid)
        for dep in by_id[wid].get("depends_on") or []:
            dfs(str(dep))
        order.append(by_id[wid])

    for w in workers:
        dfs(w["id"])
    return order


def check_and_merge_swarm(
    swarm_id: str,
    *,
    apply_merge: bool = False,
    test_cmd: str = "",
) -> dict[str, Any]:
    """Dependency-ordered dry-run conflict detection (`git merge-tree`) and optional gated merge."""
    sf = _swarm_state_file(swarm_id)
    if not sf.is_file():
        return {"ok": False, "error": f"Swarm not found: {swarm_id}"}
    swarm = json.loads(sf.read_text(encoding="utf-8"))
    root = Path(swarm["repo"])
    base = str(swarm["base_branch"])
    ordered = _topo_sort_workers(swarm.get("workers") or [])
    checks: list[dict[str, Any]] = []
    has_conflict = False

    for w in ordered:
        br = str(w["branch"])
        rc_d, diff_stat, _ = _run_git(root, ["diff", "--stat", f"{base}...{br}"])
        rc_m, m_out, m_err = _run_git(root, ["merge-tree", "--write-tree", base, br])
        conflict = rc_m != 0
        if conflict:
            has_conflict = True
        checks.append({
            "worker": w["id"],
            "branch": br,
            "has_changes": bool(diff_stat.strip()),
            "diff_stat": diff_stat,
            "conflict": conflict,
            "conflict_detail": (m_err or m_out)[:300] if conflict else "",
        })

    merged: list[str] = []
    test_result: dict[str, Any] | None = None
    if apply_merge and not has_conflict:
        for w in ordered:
            rc, out, err = _run_git(root, ["merge", "--no-ff", "-m", f"Merge swarm {swarm_id}/{w['id']}", str(w["branch"])])
            if rc != 0:
                return {"ok": False, "error": f"Merge failed on {w['branch']}: {err or out}", "checks": checks}
            merged.append(w["id"])
            w["status"] = "merged"
        if test_cmd.strip():
            p = subprocess.run(test_cmd, cwd=str(root), shell=True, capture_output=True, text=True, timeout=180)
            test_result = {"ok": p.returncode == 0, "returncode": p.returncode, "output": (p.stdout + "\n" + p.stderr)[-1200:]}
        _save_swarm(swarm)

    return {
        "ok": not has_conflict,
        "swarm_id": swarm_id,
        "order": [w["id"] for w in ordered],
        "has_conflict": has_conflict,
        "checks": checks,
        "merged": merged,
        "test_result": test_result,
    }


def cleanup_swarm(swarm_id: str, *, delete_branches: bool = False) -> dict[str, Any]:
    """Remove isolated git worktrees cleanly and free disk space."""
    sf = _swarm_state_file(swarm_id)
    if not sf.is_file():
        return {"ok": False, "error": f"Swarm not found: {swarm_id}"}
    swarm = json.loads(sf.read_text(encoding="utf-8"))
    root = Path(swarm["repo"])
    removed: list[str] = []
    for w in swarm.get("workers") or []:
        wt = Path(w["worktree"])
        if wt.exists():
            _run_git(root, ["worktree", "remove", "--force", str(wt)])
            removed.append(str(wt))
        if delete_branches:
            _run_git(root, ["branch", "-D", str(w["branch"])])
        w["status"] = "cleaned"
    wt_dir = root / ".lk-worktrees" / swarm_id
    if wt_dir.is_dir():
        shutil.rmtree(wt_dir, ignore_errors=True)
    _save_swarm(swarm)
    return {"ok": True, "swarm_id": swarm_id, "removed_worktrees": removed}
