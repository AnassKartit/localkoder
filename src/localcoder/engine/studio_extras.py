"""Wave 3.5 Studio Extras: Lesson Pearls, Self-Improvement Engine (Codebase Lock), Cast Library & 4K Upscaling.

Zero external DB / zero background RAM overhead: pure stdlib Python + JSON persistence in ~/.localkoder/.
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


def _lk_dir() -> Path:
    d = Path.home() / ".localkoder"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# 1. Lesson Pearls (Bracketed teachable runs -> Remember / Avoid -> MEMORY.md)
# ---------------------------------------------------------------------------

def _lessons_path() -> Path:
    return _lk_dir() / "lesson_pearls.json"


def _load_lessons() -> dict[str, Any]:
    p = _lessons_path()
    if p.is_file():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return d
        except Exception:
            pass
    return {"active": None, "pearls": []}


def _save_lessons(data: dict[str, Any]) -> None:
    p = _lessons_path()
    p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def lesson_pearl_action(
    action: str,
    *,
    title: str = "",
    step: str = "",
    kind: str = "remember",
    summary: str = "",
    cwd: Path | None = None,
) -> dict[str, Any]:
    """Manage Lesson Pearls: status | begin | step | end | list."""
    act = (action or "list").strip().lower()
    st = _load_lessons()

    if act == "begin":
        lid = f"pearl_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        st["active"] = {
            "id": lid,
            "title": (title or "Untitled Lesson").strip(),
            "started_at": time.time(),
            "steps": [],
            "cwd": str(cwd.resolve()) if cwd else "",
        }
        _save_lessons(st)
        return {"ok": True, "active": st["active"], "count": len(st.get("pearls") or [])}

    if act == "step":
        active = st.get("active")
        if not active:
            return {"ok": False, "error": "No active lesson. Call action='begin' first."}
        k = kind if kind in ("remember", "avoid", "action", "thumbs_up", "thumbs_down") else "remember"
        active.setdefault("steps", []).append({
            "kind": k,
            "text": (step or "").strip(),
            "ts": time.time(),
        })
        _save_lessons(st)
        return {"ok": True, "active": active}

    if act == "end":
        active = st.get("active")
        if not active:
            return {"ok": False, "error": "No active lesson to distill."}
        steps = active.get("steps") or []
        remembers = [s["text"] for s in steps if s.get("kind") in ("remember", "thumbs_up", "action") and s.get("text")]
        avoids = [s["text"] for s in steps if s.get("kind") in ("avoid", "thumbs_down") and s.get("text")]
        distilled = (summary or "").strip()
        if not distilled:
            parts = []
            if remembers:
                parts.append("Remember: " + "; ".join(remembers[:6]))
            if avoids:
                parts.append("Avoid: " + "; ".join(avoids[:6]))
            distilled = " | ".join(parts) or f"Completed workflow: {active['title']}"
        pearl = {
            "id": active["id"],
            "title": active["title"],
            "distilled": distilled,
            "steps": steps,
            "created_at": time.time(),
        }
        st.setdefault("pearls", []).insert(0, pearl)
        st["pearls"] = st["pearls"][:100]
        st["active"] = None
        _save_lessons(st)
        # Persist into project MEMORY.md so future turns inherit the distilled pearl automatically
        if cwd is not None:
            mem_p = cwd.resolve() / "MEMORY.md"
            line = f"\n- [Lesson Pearl: {pearl['title']}] {distilled}\n"
            try:
                existing = mem_p.read_text(encoding="utf-8") if mem_p.is_file() else "# Project Memory\n"
                mem_p.write_text(existing.rstrip() + "\n" + line.lstrip("\n"), encoding="utf-8")
            except OSError:
                pass
        return {"ok": True, "pearl": pearl, "total_pearls": len(st["pearls"])}

    return {
        "ok": True,
        "active": st.get("active"),
        "pearls": (st.get("pearls") or [])[:25],
        "total": len(st.get("pearls") or []),
    }


# ---------------------------------------------------------------------------
# 2. Self-Improvement Engine with Codebase Lock & PendingFix Review Gate
# ---------------------------------------------------------------------------

def _si_path() -> Path:
    return _lk_dir() / "self_improve.json"


def _load_si() -> dict[str, Any]:
    p = _si_path()
    if p.is_file():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return d
        except Exception:
            pass
    return {"codebase_locked": True, "last_diagnose": None, "pending_fixes": []}


def _save_si(d: dict[str, Any]) -> None:
    _si_path().write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")


def self_improve_status() -> dict[str, Any]:
    d = _load_si()
    return {"ok": True, **d}


def set_codebase_lock(locked: bool) -> dict[str, Any]:
    d = _load_si()
    d["codebase_locked"] = bool(locked)
    _save_si(d)
    return {"ok": True, "codebase_locked": d["codebase_locked"]}


def run_self_improve_diagnose(
    cwd: Path,
    *,
    test_cmd: str = "",
    timeout_s: int = 45,
) -> dict[str, Any]:
    """Read-only diagnostic run (pytest / unittest): never mutates files when codebase_locked=True."""
    t0 = time.perf_counter()
    root = cwd.resolve()
    d = _load_si()

    if test_cmd.strip():
        cmd = test_cmd.strip()
    elif (root / "tests").is_dir():
        py = shutil.which("pytest")
        cmd = "pytest -q" if py else "python3 -m unittest discover -s tests -q"
    else:
        return {"ok": False, "error": f"No tests/ directory found in {root} and no test_cmd provided."}

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            shell=True,
            capture_output=True,
            text=True,
            timeout=max(5, min(180, int(timeout_s))),
        )
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"Diagnostic test command timed out after {timeout_s}s: {cmd}"}

    failed_lines = [
        ln.strip()
        for ln in out.splitlines()
        if re.search(r"\b(FAILED|ERROR:|AssertionError|Traceback)\b", ln)
    ][:20]

    report = {
        "cmd": cmd,
        "cwd": str(root),
        "returncode": rc,
        "passed": rc == 0,
        "failed_count": len(failed_lines),
        "failures": failed_lines,
        "output_tail": out.strip()[-1200:],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "codebase_locked": bool(d.get("codebase_locked", True)),
        "checked_at": time.time(),
    }
    d["last_diagnose"] = report
    if rc != 0:
        fix_id = f"fix_{int(time.time())}_{uuid.uuid4().hex[:5]}"
        d.setdefault("pending_fixes", []).insert(0, {
            "id": fix_id,
            "status": "awaiting_human_approval",
            "cmd": cmd,
            "failures": failed_lines[:6],
            "created_at": time.time(),
        })
        d["pending_fixes"] = d["pending_fixes"][:20]
    _save_si(d)
    return {"ok": True, "report": report, "pending_fixes": d.get("pending_fixes") or []}


# ---------------------------------------------------------------------------
# 3. Cast Library (Consistent Characters / LoRA Registry) + 4K Upscaling
# ---------------------------------------------------------------------------

def _cast_path() -> Path:
    return _lk_dir() / "cast_library.json"


def _load_cast() -> list[dict[str, Any]]:
    p = _cast_path()
    if p.is_file():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, list):
                return d
        except Exception:
            pass
    return []


def _save_cast(items: list[dict[str, Any]]) -> None:
    _cast_path().write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")


def manage_cast_library(
    action: str = "list",
    *,
    name: str = "",
    kind: str = "character",
    style_prompt: str = "",
    reference_images: list[str] | None = None,
    lora_path: str = "",
    seed: int = 42,
    consent_confirmed: bool = False,
) -> dict[str, Any]:
    """Create/list consistent Cast members (characters, props, environments) + LoRA training recipes."""
    act = (action or "list").strip().lower()
    items = _load_cast()

    if act == "upsert":
        clean_name = (name or "").strip()
        if not clean_name:
            return {"ok": False, "error": "Provide a cast member name."}
        refs = [str(r) for r in (reference_images or []) if str(r).strip()]
        cid = re.sub(r"[^a-z0-9_-]+", "-", clean_name.lower()).strip("-") or uuid.uuid4().hex[:6]
        entry = {
            "id": cid,
            "name": clean_name,
            "kind": kind if kind in ("character", "environment", "prop") else "character",
            "style_prompt": style_prompt.strip(),
            "reference_images": refs,
            "lora_path": lora_path.strip(),
            "seed": int(seed or 42),
            "consent_confirmed": bool(consent_confirmed),
            "lora_train_targets": {
                "local_apple_silicon": "mlx_lora / mflux-lora (bfloat16, 400 steps, rank=16 -> ~33 MB .safetensors)",
                "modal_serverless": "Scale-to-zero Modal L4/A100 LoRA train ($30/mo starter credits, 0 local RAM)",
                "runpod_reaper": "Auto-reaper capped A100/L40S LoRA train (<4 min, $0.35 cap)",
            },
            "updated_at": time.time(),
        }
        items = [x for x in items if x.get("id") != cid]
        items.insert(0, entry)
        _save_cast(items)
        return {"ok": True, "member": entry, "total": len(items)}

    if act == "delete":
        before = len(items)
        items = [x for x in items if x.get("id") != name and x.get("name") != name]
        _save_cast(items)
        return {"ok": True, "deleted": before - len(items), "total": len(items)}

    return {"ok": True, "members": items, "total": len(items)}


def upscale_media_file(
    cwd: Path,
    input_path: str,
    *,
    scale: int = 2,
    out_path: str = "",
) -> dict[str, Any]:
    """Upscale an image or video locally (Real-ESRGAN NCNN/PyTorch if installed, else crisp Lanczos+unsharp ffmpeg 4K)."""
    root = cwd.resolve()
    src = (root / input_path).resolve()
    if not str(src).startswith(str(root)) or not src.is_file():
        return {"ok": False, "error": f"Input file not found inside workspace: {input_path}"}

    sc = 4 if int(scale or 2) >= 4 else 2
    rel_out = out_path.strip() or f"{src.parent.relative_to(root).as_posix()}/{src.stem}_{sc}x{src.suffix}"
    dst = (root / rel_out).resolve()
    if not str(dst).startswith(str(root)):
        return {"ok": False, "error": "Output path must stay inside workspace."}
    dst.parent.mkdir(parents=True, exist_ok=True)

    realesrgan = shutil.which("realesrgan-ncnn-vulkan")
    if realesrgan and src.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
        r = subprocess.run(
            [realesrgan, "-i", str(src), "-o", str(dst), "-s", str(sc), "-n", "realesrgan-x4plus"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if r.returncode == 0 and dst.is_file():
            return {"ok": True, "engine": "realesrgan-ncnn-vulkan", "scale": sc, "path": dst.relative_to(root).as_posix(), "bytes": dst.stat().st_size}

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return {"ok": False, "error": "Neither realesrgan-ncnn-vulkan nor ffmpeg is installed."}

    vf = f"scale=iw*{sc}:ih*{sc}:flags=lanczos,unsharp=5:5:0.75:5:5:0.0"
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-vf", vf]
    if src.suffix.lower() in (".mp4", ".mov", ".webm"):
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "copy"]
    cmd.append(str(dst))
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if r.returncode != 0 or not dst.is_file():
        return {"ok": False, "error": (r.stderr or "Upscale failed")[:300]}
    return {
        "ok": True,
        "engine": "ffmpeg-lanczos-unsharp",
        "scale": sc,
        "path": dst.relative_to(root).as_posix(),
        "bytes": dst.stat().st_size,
    }
