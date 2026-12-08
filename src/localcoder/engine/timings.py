"""On-device execution timing profiler & hardware/quant-aware ETA estimator.

Measures actual wall-clock durations on THIS exact machine (keyed by chip/RAM
fingerprint) across every stage of an agentic + GPU swap workflow:
  - `evict`:    local LLM server eviction + Metal wired RAM drop
  - `load_llm`: local GGUF server boot (by model/quant/size_gb)
  - `llm_turn`: prefill TTFT + decode tok/s per model/quant
  - `media`:    image / video_i2v / video_t2v / music / sfx generation per model/quant
  - `tool`:     every agentic tool call (`write_file`, `bash`, `media_edit_ffmpeg`, ...)

When a model/quant has not yet been measured on this device (`samples == 0`),
estimates are synthesized from hardware memory bandwidth, quant bit-width factor,
model size, and live GPU/swap pressure. Once measured (`samples >= 1`), an
exponential moving average (EMA) adapts immediately to real on-device performance.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from localcoder.engine.hardware import get_hardware_profile, get_live_memory

TIMINGS_PATH = Path.home() / ".localcoder" / "device_timings.json"
LEGACY_MEDIA_ETA_PATH = Path.home() / ".localcoder" / "media_eta.json"

# Reference benchmarks calibrated on Apple M4 Pro (24 GB, 273 GB/s, stock iogpu)
REFERENCE_BW_GBPS = 273.0

# Quant compute/memory scaling relative to Q4/IQ4 baseline (1.0)
QUANT_SPEED_FACTORS: dict[str, float] = {
    "iq1": 0.72,
    "q2": 0.78,
    "iq2": 0.78,
    "q3": 0.88,
    "iq3": 0.88,
    "q4": 1.00,
    "iq4": 1.00,
    "mxfp4": 0.96,
    "q5": 1.18,
    "q6": 1.32,
    "q8": 1.55,
    "fp8": 1.45,
    "bf16": 2.05,
    "fp16": 2.05,
    "f16": 2.05,
}

# Rich media model catalog with explicit quant, peak GPU GB, baseline M4 Pro ETAs per task
MEDIA_MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "klein-4b": {
        "label": "FLUX.2 Klein 4B",
        "quant": "Q4 (mflux-q4)",
        "kind": "image",
        "tasks": ["image", "edit_image"],
        "peak_gb": 13.9,
        "disk_gb": 4.3,
        "base_eta_s": {"image": 95, "edit_image": 100},
        "notes": "Fast photorealistic 1024×576 · auto-wipes 4.3G cache after run",
    },
    "klein-9b": {
        "label": "FLUX.2 Klein 9B",
        "quant": "Q4 (mflux-q4)",
        "kind": "image",
        "tasks": ["image", "edit_image"],
        "peak_gb": 15.8,
        "disk_gb": 7.5,
        "base_eta_s": {"image": 175, "edit_image": 185},
        "notes": "Higher composition & typography detail · tighter on 24G Mac",
    },
    "ltx-2.5-22b": {
        "label": "LTX-2.5 22B Distilled",
        "quant": "Q4 (MLX distilled)",
        "kind": "video",
        "tasks": ["video", "video_i2v", "video_t2v"],
        "peak_gb": 16.2,
        "disk_gb": 12.8,
        "base_eta_s": {"video_i2v": 140, "video_t2v": 195, "video": 165},
        "notes": "Real AI motion + 48kHz audio · supports Image-to-Video & Video Extend",
    },
    "acestep-1.5-turbo": {
        "label": "ACE-Step 1.5 Turbo",
        "quant": "BF16/Q8 (MLX)",
        "kind": "music",
        "tasks": ["music"],
        "peak_gb": 6.4,
        "disk_gb": 3.2,
        "base_eta_s": {"music": 38},
        "notes": "Fast full-song music & ambient soundscapes",
    },
    "sa3-medium": {
        "label": "Stable Audio 3 Medium",
        "quant": "FP16 (MLX)",
        "kind": "music",
        "tasks": ["music"],
        "peak_gb": 7.2,
        "disk_gb": 3.8,
        "base_eta_s": {"music": 52},
        "notes": "Clean instrumental loops & cinematic ambient tracks",
    },
    "sa3-sm-sfx": {
        "label": "Stable Audio 3 Small SFX",
        "quant": "FP16 (MLX)",
        "kind": "sfx",
        "tasks": ["sfx"],
        "peak_gb": 3.1,
        "disk_gb": 1.2,
        "base_eta_s": {"sfx": 16},
        "notes": "Ultra-fast foley & UI/ambient sound effects",
    },
    "remote-image": {
        "label": "Remote GPU Image (FLUX / SDXL)",
        "quant": "FP8/BF16 Cloud",
        "kind": "image",
        "tasks": ["image", "edit_image"],
        "peak_gb": 0.0,
        "disk_gb": 0.0,
        "base_eta_s": {"image": 12, "edit_image": 14},
        "notes": "0 Mac RAM · keeps local LLM hot (Modal / RunPod)",
    },
    "remote-video": {
        "label": "Remote GPU Video (Wan 2.2 / LTX-2.3 I2V)",
        "quant": "FP8 Cloud",
        "kind": "video",
        "tasks": ["video", "video_i2v", "video_t2v"],
        "peak_gb": 0.0,
        "disk_gb": 0.0,
        "base_eta_s": {"video_i2v": 35, "video_t2v": 45, "video": 40},
        "notes": "0 Mac RAM · keeps local LLM hot (Modal / RunPod)",
    },
    "remote-audio": {
        "label": "Remote GPU Audio (ACE-Step / MusicGen)",
        "quant": "FP16 Cloud",
        "kind": "music",
        "tasks": ["music", "sfx"],
        "peak_gb": 0.0,
        "disk_gb": 0.0,
        "base_eta_s": {"music": 10, "sfx": 6},
        "notes": "0 Mac RAM · keeps local LLM hot",
    },
}

DEFAULT_TOOL_PRIORS_S: dict[str, float] = {
    "list_files": 0.1,
    "read_file": 0.1,
    "write_file": 0.2,
    "edit_file": 0.2,
    "bash": 2.5,
    "media_edit_ffmpeg": 4.5,
    "web_search": 2.0,
    "load_skill": 0.1,
    "save_memory": 0.1,
    "clinical_score_calc": 0.1,
}


def format_duration_human(seconds: float) -> str:
    """Format seconds cleanly for UI/CLI: `1.4s`, `38s`, `1m 35s`, `3m 15s`."""
    s = max(0.0, float(seconds))
    if s < 10.0:
        return f"{s:.1f}s"
    sec_i = int(round(s))
    if sec_i < 60:
        return f"{sec_i}s"
    mins, rem = divmod(sec_i, 60)
    if rem == 0:
        return f"{mins}m"
    return f"{mins}m {rem:02d}s"


def detect_quant_factor(quant: str) -> float:
    """Map a GGUF/MLX quant string (e.g. `UD-IQ3_XXS`, `Q4_K_M`, `Q8_0`, `BF16`) to a relative speed factor."""
    q = (quant or "").lower()
    if not q:
        return 1.0
    for token in ("iq1", "iq2", "q2", "iq3", "q3", "mxfp4", "iq4", "q4", "q5", "q6", "fp8", "q8", "bf16", "fp16", "f16"):
        if token in q:
            return QUANT_SPEED_FACTORS[token]
    return 1.0


def device_fingerprint(hw: dict[str, Any] | None = None) -> str:
    """Stable identifier for this machine's GPU/RAM class."""
    h = hw or get_hardware_profile()
    chip = str(h.get("chip") or "Unknown").strip()
    ram = int(round(float(h.get("total_ram_gb") or h.get("ram_gb") or 0)))
    bw = int(round(float(h.get("bandwidth_gbps") or 0)))
    return f"{chip} · {ram}G · {bw}GB/s"


def _load_store() -> dict[str, Any]:
    data: dict[str, Any] = {}
    if TIMINGS_PATH.is_file():
        try:
            raw = json.loads(TIMINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                data = raw
        except Exception:
            data = {}
    # One-time migration of legacy media_eta.json observations into current device bucket
    if LEGACY_MEDIA_ETA_PATH.is_file():
        try:
            legacy = json.loads(LEGACY_MEDIA_ETA_PATH.read_text(encoding="utf-8"))
            if isinstance(legacy, dict) and legacy:
                fp = device_fingerprint()
                dev = data.setdefault("devices", {}).setdefault(fp, {})
                media_cat = dev.setdefault("media", {})
                for k, v in legacy.items():
                    if isinstance(v, (int, float)) and v > 0 and k not in media_cat:
                        media_cat[k] = {
                            "count": 1,
                            "ema_s": round(float(v), 2),
                            "last_s": round(float(v), 2),
                            "min_s": round(float(v), 2),
                            "max_s": round(float(v), 2),
                            "avg_gpu_gb": 0.0,
                            "updated_at": time.time(),
                        }
        except Exception:
            pass
    return data


def _save_store(data: dict[str, Any]) -> None:
    try:
        TIMINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        TIMINGS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass


def normalize_model_key(model: str, quant: str = "") -> str:
    """Compact stable key for LLM or media model + quant."""
    m = (model or "").strip().split("/")[-1]
    m = re.sub(r"-GGUF(?=:|$)", "", m, flags=re.IGNORECASE)
    if quant and quant.lower() not in m.lower():
        m = f"{m}:{quant}"
    return m.lower()[:80] or "default"


def record_timing(
    category: str,
    key: str,
    seconds: float,
    *,
    gpu_gb: float = 0.0,
    quant: str = "",
    size_gb: float = 0.0,
    tokens: int = 0,
    tps: float = 0.0,
    ok: bool = True,
) -> dict[str, Any]:
    """Record a measured wall-clock execution sample for this device."""
    sec = max(0.01, round(float(seconds), 3))
    data = _load_store()
    hw = get_hardware_profile()
    fp = device_fingerprint(hw)
    dev = data.setdefault("devices", {}).setdefault(fp, {})
    dev["_hardware"] = {
        "chip": hw.get("chip", ""),
        "ram_gb": hw.get("total_ram_gb") or hw.get("ram_gb", 0),
        "gpu_budget_gb": hw.get("gpu_budget_gb", 0),
        "bandwidth_gbps": hw.get("bandwidth_gbps", 0),
    }
    cat = dev.setdefault(category, {})
    k_norm = str(key or "default").strip().lower()
    prev = cat.get(k_norm)
    if isinstance(prev, dict) and prev.get("count", 0) >= 1:
        n = int(prev["count"]) + 1
        alpha = 0.35
        ema = round(float(prev["ema_s"]) * (1.0 - alpha) + sec * alpha, 2)
        min_s = round(min(float(prev.get("min_s", sec)), sec), 2)
        max_s = round(max(float(prev.get("max_s", sec)), sec), 2)
        prev_gpu = float(prev.get("avg_gpu_gb") or 0.0)
        avg_gpu = round((prev_gpu * (1.0 - alpha) + gpu_gb * alpha) if gpu_gb > 0 and prev_gpu > 0 else (gpu_gb or prev_gpu), 2)
        prev_tps = float(prev.get("avg_tps") or 0.0)
        avg_tps = round((prev_tps * (1.0 - alpha) + tps * alpha) if tps > 0 and prev_tps > 0 else (tps or prev_tps), 1)
    else:
        n = 1
        ema = round(sec, 2)
        min_s = round(sec, 2)
        max_s = round(sec, 2)
        avg_gpu = round(gpu_gb, 2) if gpu_gb > 0 else 0.0
        avg_tps = round(tps, 1) if tps > 0 else 0.0

    rec = {
        "count": n,
        "ema_s": ema,
        "last_s": round(sec, 2),
        "min_s": min_s,
        "max_s": max_s,
        "avg_gpu_gb": avg_gpu,
        "avg_tps": avg_tps,
        "quant": quant or (prev.get("quant", "") if isinstance(prev, dict) else ""),
        "size_gb": round(size_gb, 2) if size_gb > 0 else (prev.get("size_gb", 0.0) if isinstance(prev, dict) else 0.0),
        "last_ok": bool(ok),
        "updated_at": round(time.time(), 1),
    }
    cat[k_norm] = rec
    _save_store(data)
    return rec


def compute_pressure_factor(
    gpu_used_gb: float = 0.0,
    gpu_budget_gb: float = 0.0,
    swap_gb: float = 0.0,
    needed_gb: float = 0.0,
) -> tuple[float, str]:
    """Compute live GPU/swap slowdown factor (>=1.0) and a short human label."""
    factor = 1.0
    notes: list[str] = []
    if swap_gb >= 1.2:
        add = min(0.85, (swap_gb - 1.0) * 0.22)
        factor += add
        notes.append(f"swap {swap_gb:.1f}G (+{int(round(add*100))}%)")
    if gpu_budget_gb > 0:
        if needed_gb > gpu_budget_gb:
            over_ratio = min(0.7, (needed_gb - gpu_budget_gb) / max(4.0, gpu_budget_gb))
            factor += over_ratio
            notes.append(f"tight GPU ({needed_gb:.1f}G/{gpu_budget_gb:.1f}G)")
        elif gpu_used_gb / gpu_budget_gb >= 0.88:
            factor += 0.12
            notes.append("high wired GPU")
    return round(factor, 2), (", ".join(notes) if notes else "clean GPU")


def estimate_eta(
    category: str,
    key: str,
    *,
    task: str = "",
    quant: str = "",
    size_gb: float = 0.0,
    gpu_used_gb: float | None = None,
    gpu_budget_gb: float | None = None,
    swap_gb: float | None = None,
    count: int = 1,
    seconds_clip: int = 3,
    is_remote: bool = False,
) -> dict[str, Any]:
    """Estimate execution seconds using measured on-device EMA first, or hardware+quant physics fallback."""
    hw = get_hardware_profile()
    bw = float(hw.get("bandwidth_gbps") or REFERENCE_BW_GBPS)
    budget = float(gpu_budget_gb if gpu_budget_gb is not None else (hw.get("gpu_budget_gb") or 17.8))
    if gpu_used_gb is None or swap_gb is None:
        mem = get_live_memory()
        if gpu_used_gb is None:
            gpu_used_gb = float(mem.get("wired_gib") or 0.0)
        if swap_gb is None:
            swap_gb = float(mem.get("swap_gib") or 0.0)

    data = _load_store()
    fp = device_fingerprint(hw)
    cat_map = data.get("devices", {}).get(fp, {}).get(category, {})
    k_norm = str(key or "default").strip().lower()

    # Check exact task-qualified key first (e.g. `ltx-2.5-22b:video_i2v`), then bare model key (`ltx-2.5-22b`)
    candidates = [f"{k_norm}:{task.lower()}"] if task else []
    candidates.append(k_norm)
    rec = None
    for ck in candidates:
        if isinstance(cat_map.get(ck), dict) and cat_map[ck].get("count", 0) >= 1:
            rec = cat_map[ck]
            break

    needed_gb = size_gb
    if category == "media" and k_norm in MEDIA_MODEL_CATALOG:
        needed_gb = float(MEDIA_MODEL_CATALOG[k_norm].get("peak_gb") or 0.0)

    pressure, pressure_note = (1.0, "remote GPU") if is_remote else compute_pressure_factor(
        gpu_used_gb=gpu_used_gb or 0.0,
        gpu_budget_gb=budget,
        swap_gb=swap_gb or 0.0,
        needed_gb=needed_gb,
    )

    if rec is not None:
        base_s = float(rec["ema_s"])
        source = "measured"
        samples = int(rec["count"])
    else:
        source = "estimated"
        samples = 0
        bw_scale = max(0.45, min(3.2, REFERENCE_BW_GBPS / max(80.0, bw)))
        q_scale = detect_quant_factor(quant)
        if category == "evict":
            base_s = 1.5
        elif category == "load_llm":
            # Empirical NVMe/mmap + Metal warmup on Apple Silicon: ~1.2s overhead + size_gb / 1.5 GB/s
            sz = max(1.0, float(size_gb or 6.0))
            base_s = 1.2 + (sz / 1.5) * (0.7 + 0.3 * bw_scale)
        elif category == "media":
            meta = MEDIA_MODEL_CATALOG.get(k_norm)
            if meta:
                bmap = meta.get("base_eta_s") or {}
                raw_b = float(bmap.get(task) or bmap.get(meta.get("kind", "")) or next(iter(bmap.values()), 90))
                if k_norm.startswith("remote-") or is_remote:
                    base_s = raw_b
                else:
                    base_s = raw_b * bw_scale * (q_scale if quant else 1.0)
                    if "video" in (task or meta.get("kind", "")) and seconds_clip and seconds_clip != 3:
                        base_s *= max(0.65, min(2.6, seconds_clip / 3.0))
            else:
                base_s = 90.0 * bw_scale * q_scale
        elif category == "tool":
            base_s = float(DEFAULT_TOOL_PRIORS_S.get(k_norm, 1.0))
        else:
            base_s = 5.0

    # Batch amortization: 2nd+ item in same loaded model skips cold load (~18% faster per subsequent item)
    n_items = max(1, int(count))
    if category == "media" and n_items > 1:
        total_s = base_s + base_s * 0.82 * (n_items - 1)
    else:
        total_s = base_s * n_items

    total_s = round(max(0.1, total_s * pressure), 1)
    return {
        "eta_s": total_s,
        "eta_human": format_duration_human(total_s),
        "source": source,
        "samples": samples,
        "pressure_factor": pressure,
        "pressure_note": pressure_note,
        "peak_gb": round(needed_gb, 1),
    }


def estimate_swap_plan(
    llm_model: str,
    media_model: str,
    media_task: str,
    *,
    count: int = 1,
    llm_quant: str = "",
    llm_size_gb: float = 0.0,
    media_quant: str = "",
    seconds_clip: int = 3,
    safe_swap: bool = True,
    is_remote: bool = False,
) -> dict[str, Any]:
    """Compute exact multi-phase ETA breakdown (Evict -> Generate -> Reload) on this device."""
    hw = get_hardware_profile()
    mem = get_live_memory()
    wired = float(mem.get("wired_gib") or 0.0)
    swap = float(mem.get("swap_gib") or 0.0)
    budget = float(hw.get("gpu_budget_gb") or 17.8)

    if is_remote:
        rem_key = "remote-video" if "video" in media_task else ("remote-audio" if media_task in ("music", "sfx") else "remote-image")
        gen = estimate_eta("media", rem_key, task=media_task, count=count, is_remote=True, seconds_clip=seconds_clip)
        return {
            "evict_s": 0.0,
            "generate_s": gen["eta_s"],
            "reload_s": 0.0,
            "total_s": gen["eta_s"],
            "total_human": gen["eta_human"],
            "generate_source": gen["source"],
            "generate_samples": gen["samples"],
            "pressure_factor": 1.0,
            "pressure_note": "remote GPU (0 Mac RAM)",
            "summary": f"Remote GPU · ~{gen['eta_human']} (LLM stays hot)",
        }

    ev = estimate_eta("evict", "local_llm", gpu_used_gb=wired, gpu_budget_gb=budget, swap_gb=swap) if safe_swap else {"eta_s": 0.0, "source": "skip", "samples": 0}
    # After eviction, wired GPU drops dramatically (~2-3G OS baseline)
    post_evict_wired = min(wired, 3.0) if safe_swap else wired
    gen = estimate_eta(
        "media",
        media_model,
        task=media_task,
        quant=media_quant,
        count=count,
        seconds_clip=seconds_clip,
        gpu_used_gb=post_evict_wired,
        gpu_budget_gb=budget,
        swap_gb=swap,
    )
    llm_k = normalize_model_key(llm_model, llm_quant)
    rel = estimate_eta(
        "load_llm",
        llm_k,
        quant=llm_quant,
        size_gb=llm_size_gb or max(4.0, wired * 0.75),
        gpu_used_gb=post_evict_wired,
        gpu_budget_gb=budget,
        swap_gb=swap,
    ) if safe_swap else {"eta_s": 0.0, "source": "skip", "samples": 0}

    total = round(float(ev["eta_s"]) + float(gen["eta_s"]) + float(rel["eta_s"]), 1)
    src_tag = f"measured n={gen['samples']}" if gen["source"] == "measured" else "est"
    if safe_swap:
        summary = (
            f"Evict ~{format_duration_human(ev['eta_s'])} → "
            f"Generate ~{gen['eta_human']} ({src_tag}) → "
            f"Reload ~{format_duration_human(rel['eta_s'])} · "
            f"Total ~{format_duration_human(total)}"
        )
    else:
        summary = f"Generate ~{gen['eta_human']} ({src_tag})"

    return {
        "evict_s": round(float(ev["eta_s"]), 1),
        "generate_s": round(float(gen["eta_s"]), 1),
        "reload_s": round(float(rel["eta_s"]), 1),
        "total_s": total,
        "total_human": format_duration_human(total),
        "generate_source": gen["source"],
        "generate_samples": gen["samples"],
        "pressure_factor": gen["pressure_factor"],
        "pressure_note": gen["pressure_note"],
        "summary": summary,
    }


def get_device_timing_profile() -> dict[str, Any]:
    """Return full calibrated timing profile + hardware fingerprint for UI & MCP tools."""
    hw = get_hardware_profile()
    mem = get_live_memory()
    fp = device_fingerprint(hw)
    data = _load_store()
    dev = data.get("devices", {}).get(fp, {})
    return {
        "device": fp,
        "hardware": {
            "chip": hw.get("chip", ""),
            "ram_gb": hw.get("total_ram_gb") or hw.get("ram_gb", 0),
            "gpu_budget_gb": hw.get("gpu_budget_gb", 0),
            "bandwidth_gbps": hw.get("bandwidth_gbps", 0),
        },
        "live_memory": {
            "wired_gib": round(float(mem.get("wired_gib") or 0.0), 2),
            "swap_gib": round(float(mem.get("swap_gib") or 0.0), 2),
        },
        "timings": {k: v for k, v in dev.items() if not k.startswith("_")},
        "path": str(TIMINGS_PATH),
    }
