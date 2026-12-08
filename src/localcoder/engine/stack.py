"""Unified per-modality runtime stack registry (~/.localcoder/stack.json + ~/.localfit/stack.json).

Allows localcoder, openlocal-media, hermes, pi, and opencode to share a single live view
of which backend (`local`, `modal`, `runpod`, `cloud`) serves each modality:
  - llm   (OpenAI-compatible /v1 endpoint)
  - image (local mflux or remote endpoint)
  - audio (local sa3/acestep or remote endpoint)
  - video (local ltx-2.5 or remote Modal/RunPod endpoint)
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

LOCALCODER_STACK = Path.home() / ".localcoder" / "stack.json"
LOCALFIT_STACK = Path.home() / ".localfit" / "stack.json"


def _read_json(p: Path) -> dict[str, Any]:
    if not p.is_file():
        return {}
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _write_json_0600(p: Path, data: dict[str, Any]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(p)


def load_stack() -> dict[str, Any]:
    """Load merged stack (localcoder overrides localfit when newer)."""
    s_lf = _read_json(LOCALFIT_STACK)
    s_lc = _read_json(LOCALCODER_STACK)
    if not s_lf:
        return s_lc
    if not s_lc:
        return s_lf
    # Merge modality-by-modality, picking newer updated_at
    merged = dict(s_lf)
    for k, v in s_lc.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            if float(v.get("updated_at") or 0) >= float(merged[k].get("updated_at") or 0):
                merged[k] = v
        else:
            merged[k] = v
    return merged


def save_stack(stack: dict[str, Any], sync_localfit: bool = True) -> Path:
    stack["updated_at"] = time.time()
    _write_json_0600(LOCALCODER_STACK, stack)
    if sync_localfit and LOCALFIT_STACK.parent.exists():
        _write_json_0600(LOCALFIT_STACK, stack)
    return LOCALCODER_STACK


def set_modality_endpoint(
    modality: str,
    backend: str,
    url: str,
    model: str = "",
    ctx: int = 0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Register a live local or remote endpoint for `llm`, `image`, `audio`, or `video`."""
    st = load_stack()
    entry: dict[str, Any] = {
        "backend": backend,
        "url": url,
        "model": model,
        "updated_at": time.time(),
    }
    if ctx > 0:
        entry["ctx"] = int(ctx)
    if extra:
        entry.update(extra)
    st[modality] = entry
    save_stack(st)
    return entry


def get_active_llm() -> dict[str, Any] | None:
    st = load_stack()
    llm = st.get("llm")
    return llm if isinstance(llm, dict) and llm.get("url") else None
