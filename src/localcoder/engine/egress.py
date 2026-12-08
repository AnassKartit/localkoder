"""LocalKoder Zero-Trust Egress Policy Guard (`~/.localkoder/egress.json`) & Tier-1 Reflex Router.

Gives users transparent, auditable control over every outbound network/action path
(just like an enterprise air-gapped studio) plus <50ms zero-LLM Reflex routing for
deterministic hardware/workspace/Blender/WordPress commands.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

EGRESS_PATH = Path.home() / ".localkoder" / "egress.json"

DEFAULT_EGRESS_POLICY: dict[str, Any] = {
    "version": 1,
    "air_gapped_offline": False,
    "require_approval_for": [
        "social_post",
        "voice_clone",
        "paid_cloud_gpu",
        "git_push",
    ],
    "allowed_outbound_domains": [
        "huggingface.co",
        "api.modal.com",
        "api.runpod.io",
        "generativelanguage.googleapis.com",
        "api.github.com",
        "mcp.context7.com",
    ],
    "mcp_default_deny_groups": ["desktop_control", "shell_unrestricted"],
    "updated_at": 0,
}


def get_egress_policy() -> dict[str, Any]:
    if EGRESS_PATH.is_file():
        try:
            d = json.loads(EGRESS_PATH.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return {**DEFAULT_EGRESS_POLICY, **d}
        except Exception:
            pass
    return dict(DEFAULT_EGRESS_POLICY)


def save_egress_policy(patch: dict[str, Any]) -> dict[str, Any]:
    cur = get_egress_policy()
    for k in ("air_gapped_offline", "require_approval_for", "allowed_outbound_domains", "mcp_default_deny_groups"):
        if k in patch:
            cur[k] = patch[k]
    cur["updated_at"] = round(time.time(), 1)
    EGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    EGRESS_PATH.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(EGRESS_PATH, 0o600)
    except OSError:
        pass
    return cur


def check_egress_allowed(action: str = "", domain: str = "") -> dict[str, Any]:
    pol = get_egress_policy()
    if pol.get("air_gapped_offline") and domain and domain not in ("127.0.0.1", "localhost"):
        return {"allowed": False, "reason": f"Air-gapped offline mode blocks outbound domain '{domain}'."}
    if action and action in (pol.get("require_approval_for") or []):
        return {"allowed": False, "requires_approval": True, "reason": f"Action '{action}' requires explicit human approval per egress.json."}
    if domain and domain not in ("127.0.0.1", "localhost"):
        allowed_list = [str(d).lower() for d in (pol.get("allowed_outbound_domains") or [])]
        dom_low = domain.lower()
        if not any(dom_low == a or dom_low.endswith("." + a) for a in allowed_list):
            return {"allowed": False, "reason": f"Domain '{domain}' is not allowlisted in ~/.localkoder/egress.json."}
    return {"allowed": True}


def try_tier1_reflex(prompt: str, cwd: Path) -> dict[str, Any] | None:
    """Tier-1 Reflex (<50ms, 0 LLM calls) for deterministic studio commands."""
    t0 = time.perf_counter()
    raw = (prompt or "").strip()
    low = re.sub(r"\s+", " ", raw.lower()).strip(" .!?")
    if not low or len(low) > 64:
        return None

    if low in ("evict gpu", "unload model", "unload models", "free gpu", "clear gpu"):
        from localcoder.engine.hardware import evict_local_models, get_live_memory
        ev = evict_local_models(wait=True, timeout_s=4.0)
        mem = get_live_memory()
        return {
            "tier": 1,
            "name": "reflex_evict_gpu",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "text": f"⚡ **Reflex (0 LLM calls)** — Evicted local models. Live Metal wired GPU: **{mem.get('wired_gib', 0):.1f} GiB**, Disk free: **{mem.get('disk_free_gib', 0):.1f} GiB**.",
            "data": {"evicted": ev, "memory": mem},
        }

    if low in ("gpu status", "ram status", "hardware status", "status"):
        from localcoder.engine.hardware import get_hardware_profile, get_live_memory
        hw = get_hardware_profile()
        mem = get_live_memory()
        return {
            "tier": 1,
            "name": "reflex_gpu_status",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "text": (
                f"⚡ **Reflex (0 LLM calls)** — **{hw.get('chip')}** ({hw.get('total_ram_gb')} GB RAM · Budget {hw.get('gpu_budget_gb')} GB)\n"
                f"- Wired GPU: **{mem.get('wired_gib', 0):.2f} GiB** · Swap: **{mem.get('swap_gib', 0):.2f} GiB** ({mem.get('pressure', 'normal')}) · Disk Free: **{mem.get('disk_free_gib', 0):.1f} GiB**"
            ),
            "data": {"hardware": hw, "memory": mem},
        }

    if low in ("index workspace", "rag index", "reindex files", "index files"):
        from localcoder.engine.rag import index_workspace_rag
        res = index_workspace_rag(cwd)
        return {
            "tier": 1,
            "name": "reflex_rag_index",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "text": f"⚡ **Reflex (0 LLM calls)** — Indexed **{res['total_files']} files** ({res['total_chunks']} AST/section chunks, {res['db_kb']} KB SQLite FTS5) in **{res['elapsed_ms']} ms**.",
            "data": res,
        }

    if low in ("system map", "code map", "architecture map", "show system map"):
        from localcoder.engine.sysmap import build_system_map
        sm = build_system_map(cwd)
        top = ", ".join(f"`{h['id']}`" for h in (sm.get("hotspots") or [])[:5])
        return {
            "tier": 1,
            "name": "reflex_system_map",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "text": f"⚡ **Reflex (0 LLM calls)** — Scanned **{sm['node_count']} modules** and **{sm['edge_count']} import edges** in **{sm['elapsed_ms']} ms**. Top hubs: {top}",
            "data": sm,
        }

    return None
