"""Self-contained hardware probe, bandwidth-calibrated tok/s estimator, and 4D llmfit-style scorer.

Zero external dependencies — runs in <5ms so LocalCoder works 100% independently of localfit or llmfit,
while combining localfit's real Apple Silicon safety (Metal 1.154x peak + iogpu.wired_limit_mb + MoE mmap)
with llmfit's 4-dimensional scoring (Fit, Speed tok/s, Quality, Context).
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

CALIBRATION_FILE = Path.home() / ".localcoder" / "calibration.json"
_HW_PROFILE_CACHE: tuple[float, dict[str, Any]] | None = None
_HW_PROFILE_TTL_S = 15.0

# Empirically measured Metal peak multiplier (weights + runtime buffers + overhead)
METAL_PEAK_MULTIPLIER = 1.154

# Published memory bandwidths (GB/s) for accurate token-generation tok/s modeling
_CHIP_BANDWIDTH_GBPS: list[tuple[str, float]] = [
    # Apple Silicon (ordered specific -> general)
    ("m4 ultra", 819.0),
    ("m4 max", 546.0),
    ("m4 pro", 273.0),
    ("m4", 120.0),
    ("m3 ultra", 800.0),
    ("m3 max", 400.0),
    ("m3 pro", 150.0),
    ("m3", 100.0),
    ("m2 ultra", 800.0),
    ("m2 max", 400.0),
    ("m2 pro", 200.0),
    ("m2", 100.0),
    ("m1 ultra", 800.0),
    ("m1 max", 400.0),
    ("m1 pro", 200.0),
    ("m1", 68.0),
    # NVIDIA GPUs (local & cloud)
    ("h200", 4800.0),
    ("h100", 3350.0),
    ("a100", 2039.0),
    ("5090", 1792.0),
    ("4090", 1008.0),
    ("3090", 936.0),
    ("l40s", 864.0),
    ("a5000", 768.0),
    ("4080", 717.0),
    ("a40", 696.0),
    ("4070", 504.0),
    ("3080", 760.0),
    ("3070", 448.0),
    ("3060", 360.0),
    ("l4", 300.0),
    ("t4", 300.0),
]


def lookup_memory_bandwidth_gbps(chip: str = "", gpu_name: str = "", gpu_kind: str = "cpu") -> float:
    """Resolve approximate memory bandwidth (GB/s) from chip / GPU string."""
    hay = f"{gpu_name} {chip}".lower()
    for pat, bw in _CHIP_BANDWIDTH_GBPS:
        if pat in hay:
            return bw
    if gpu_kind == "metal":
        return 150.0
    if gpu_kind == "cuda":
        return 450.0
    return 65.0


def get_hardware_profile(force_refresh: bool = False) -> dict[str, Any]:
    """Detect OS, chip/GPU, RAM/VRAM, memory bandwidth, wired_limit_mb, and safe GPU model budget (GiB)."""
    global _HW_PROFILE_CACHE
    now = time.monotonic()
    if not force_refresh and _HW_PROFILE_CACHE is not None:
        ts, cached = _HW_PROFILE_CACHE
        if (now - ts) < _HW_PROFILE_TTL_S:
            return dict(cached)
    sys_name = platform.system()
    arch = platform.machine()
    chip = platform.processor() or arch
    total_ram_gb = 0.0
    gpu_kind = "cpu"
    gpu_name = "CPU"
    gpu_budget_gb = 0.0
    wired_limit_mb = 0
    perf_cores = max(1, (os.cpu_count() or 4) // 2)

    if sys_name == "Darwin":
        try:
            mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=1).strip())
            total_ram_gb = round(mem_bytes / (1024**3), 1)
        except Exception:
            total_ram_gb = 16.0
        try:
            chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=1).strip()
        except Exception:
            chip = f"Apple Silicon ({arch})"
        try:
            wl = subprocess.check_output(["sysctl", "-n", "iogpu.wired_limit_mb"], text=True, timeout=1).strip()
            wired_limit_mb = int(wl) if wl.isdigit() else 0
        except Exception:
            wired_limit_mb = 0
        try:
            pc = subprocess.check_output(["sysctl", "-n", "hw.perflevel0.physicalcpu"], text=True, timeout=1).strip()
            if pc.isdigit() and int(pc) > 0:
                perf_cores = int(pc)
        except Exception:
            pass
        if arch == "arm64":
            gpu_kind = "metal"
            gpu_name = chip
            # Respect explicitly raised iogpu.wired_limit_mb if set, else safe stock ~74% cap
            if wired_limit_mb > 0:
                gpu_budget_gb = round(min(total_ram_gb * 0.88, wired_limit_mb / 1024.0), 1)
            else:
                gpu_budget_gb = round(total_ram_gb * 0.74, 1)
        else:
            gpu_budget_gb = round(total_ram_gb * 0.5, 1)
    else:
        try:
            if os.path.isfile("/proc/meminfo"):
                txt = open("/proc/meminfo").read()
                m = re.search(r"MemTotal:\s+(\d+)\s+kB", txt)
                if m:
                    total_ram_gb = round(int(m.group(1)) / (1024**2), 1)
        except Exception:
            total_ram_gb = 16.0
        if shutil.which("nvidia-smi"):
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                    text=True, timeout=2,
                ).strip().splitlines()
                if out:
                    names = []
                    vram_mb = 0.0
                    for line in out:
                        parts = [p.strip() for p in line.split(",")]
                        if len(parts) >= 2:
                            names.append(parts[0])
                            vram_mb += float(parts[1])
                    if vram_mb > 0:
                        gpu_kind = "cuda"
                        gpu_name = f"{len(names)}x {names[0]}" if len(names) > 1 else names[0]
                        gpu_budget_gb = round((vram_mb / 1024.0) * 0.90, 1)
            except Exception:
                pass
        if gpu_budget_gb <= 0:
            gpu_budget_gb = round(total_ram_gb * 0.65, 1)

    bw = lookup_memory_bandwidth_gbps(chip=chip, gpu_name=gpu_name, gpu_kind=gpu_kind)
    profile = {
        "os": sys_name,
        "arch": arch,
        "chip": chip,
        "total_ram_gb": total_ram_gb,
        "gpu_kind": gpu_kind,
        "gpu_name": gpu_name,
        "gpu_budget_gb": gpu_budget_gb,
        "wired_limit_mb": wired_limit_mb,
        "perf_cores": perf_cores,
        "bandwidth_gbps": bw,
        "has_llmfit": bool(shutil.which("llmfit")),
    }
    _HW_PROFILE_CACHE = (now, profile)
    return dict(profile)


def get_live_memory() -> dict[str, Any]:
    """Snapshot live wired/compressed/free RAM, swap, VM pressure level, and root disk free (GiB)."""
    wired_gib = 0.0
    active_gib = 0.0
    compressed_gib = 0.0
    free_gib = 0.0
    swap_gib = 0.0
    swap_total_gib = 0.0
    pressure = "normal"
    disk_free_gib = 0.0
    try:
        st = shutil.disk_usage(os.path.expanduser("~"))
        disk_free_gib = round(st.free / (1024**3), 1)
    except Exception:
        pass
    if sys.platform == "darwin":
        page_sz = 16384
        try:
            ps_out = subprocess.check_output(["sysctl", "-n", "hw.pagesize"], text=True, timeout=1).strip()
            if ps_out.isdigit():
                page_sz = int(ps_out)
        except Exception:
            pass
        try:
            vm = subprocess.check_output(["vm_stat"], text=True, timeout=1)
            for key, pat in (
                ("wired", r"Pages wired down:\s+(\d+)"),
                ("active", r"Pages active:\s+(\d+)"),
                ("compressed", r"Pages occupied by compressor:\s+(\d+)"),
                ("free", r"Pages free:\s+(\d+)"),
            ):
                m = re.search(pat, vm)
                if m:
                    val = round(int(m.group(1)) * page_sz / (1024**3), 2)
                    if key == "wired":
                        wired_gib = val
                    elif key == "active":
                        active_gib = val
                    elif key == "compressed":
                        compressed_gib = val
                    elif key == "free":
                        free_gib = val
        except Exception:
            pass
        try:
            sw = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=1)
            ms = re.search(r"used\s*=\s*([\d.]+)M", sw)
            mt = re.search(r"total\s*=\s*([\d.]+)M", sw)
            if ms:
                swap_gib = round(float(ms.group(1)) / 1024.0, 2)
            if mt:
                swap_total_gib = round(float(mt.group(1)) / 1024.0, 2)
        except Exception:
            pass
        try:
            pl = subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True, timeout=1).strip()
            pressure = {"1": "normal", "2": "warn", "4": "critical"}.get(pl, "normal")
        except Exception:
            pass
    return {
        "wired_gib": wired_gib,
        "active_gib": active_gib,
        "compressed_gib": compressed_gib,
        "free_gib": free_gib,
        "swap_gib": swap_gib,
        "swap_total_gib": swap_total_gib,
        "pressure": pressure,
        "disk_free_gib": disk_free_gib,
    }


def _load_calibration() -> dict[str, Any]:
    if not CALIBRATION_FILE.is_file():
        return {"moe": {"factor": 1.0, "samples": []}, "dense": {"factor": 1.0, "samples": []}}
    try:
        d = json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))
        if isinstance(d, dict):
            d.setdefault("moe", {"factor": 1.0, "samples": []})
            d.setdefault("dense", {"factor": 1.0, "samples": []})
            return d
    except Exception:
        pass
    return {"moe": {"factor": 1.0, "samples": []}, "dense": {"factor": 1.0, "samples": []}}


def get_calibration_factor(is_moe: bool = False) -> float:
    """Return architecture-scoped measured tok/s calibration multiplier (never mixes MoE & dense)."""
    d = _load_calibration()
    bucket = d.get("moe" if is_moe else "dense") or {}
    val = float(bucket.get("factor") or 1.0)
    return max(0.45, min(1.55, val))


def record_measured_speed(
    model_id: str,
    measured_tps: float,
    theoretical_tps: float,
    *,
    is_moe: bool = False,
    ttft_ms: float = 0.0,
) -> dict[str, Any]:
    """Record a real local tok/s benchmark sample to calibrate future predictions on this exact machine."""
    if measured_tps <= 0 or theoretical_tps <= 0:
        return {"ok": False}
    d = _load_calibration()
    key = "moe" if is_moe else "dense"
    bucket = d.setdefault(key, {"factor": 1.0, "samples": []})
    ratio = max(0.45, min(1.55, measured_tps / theoretical_tps))
    samples = list(bucket.get("samples") or [])
    samples.append({
        "ts": int(time.time()),
        "model": model_id,
        "measured_tps": round(measured_tps, 1),
        "theoretical_tps": round(theoretical_tps, 1),
        "ttft_ms": round(ttft_ms, 0),
        "ratio": round(ratio, 3),
    })
    samples = samples[-12:]
    avg_ratio = sum(s["ratio"] for s in samples) / len(samples)
    bucket["samples"] = samples
    bucket["factor"] = round(avg_ratio, 3)
    try:
        CALIBRATION_FILE.parent.mkdir(parents=True, exist_ok=True)
        CALIBRATION_FILE.write_text(json.dumps(d, indent=2), encoding="utf-8")
    except Exception:
        pass
    return {"ok": True, "bucket": key, "factor": bucket["factor"], "samples": len(samples)}


def is_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """Return True if a TCP listener is already active on `(host, port)` or binding fails."""
    import socket

    try:
        with socket.create_connection((host, int(port)), timeout=0.08):
            return True
    except OSError:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind((host, int(port)))
            return False
    except OSError:
        return True


def pick_free_port(preferred: int | tuple[int, ...] = (8089, 8897, 8110, 8190, 8191, 8192, 8193), host: str = "127.0.0.1") -> int:
    """Return the first truly free localhost TCP port from `preferred`, else an OS-assigned ephemeral free port."""
    import socket

    ports = (
        tuple(int(preferred) + i for i in range(12))
        if isinstance(preferred, int)
        else tuple(int(p) for p in preferred)
    )
    for port in ports:
        if port <= 0:
            continue
        if not is_port_in_use(port, host=host):
            return port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def build_optimal_launch_cmd(
    repo_id: str,
    quant: str = "",
    *,
    ctx: int = 32768,
    is_moe: bool = False,
    verdict: str = "ok",
    port: int | None = None,
) -> dict[str, Any]:
    """Generate the highest-efficiency llama-server launch flags with automatic free-port selection."""
    hw = get_hardware_profile()
    p_cores = int(hw.get("perf_cores") or 4)
    chosen_port = int(port) if port is not None else pick_free_port()
    q_suffix = f":{quant}" if quant else ""
    tight_kv = (ctx >= 24576) or (verdict in ("warn", "mmap"))
    kv_q = "q4_0" if tight_kv else "q8_0"
    flags = [
        f"llama-server -hf {repo_id}{q_suffix}",
        f"--port {chosen_port}",
        "-ngl 99",
        f"-t {p_cores}",
        f"-c {ctx}",
        "-fa on",
        f"-ctk {kv_q} -ctv {kv_q}",
        "--cache-reuse 256",
        "--jinja",
    ]
    notes = [
        f"--port {chosen_port} (auto-verified free localhost port)",
        f"-t {p_cores} (P-cores only — avoids E-core stall)",
        f"-fa on -ctk {kv_q} -ctv {kv_q} (quantized KV saves {'~4x' if kv_q == 'q4_0' else '~2x'} context RAM)",
        "--cache-reuse 256 (skips re-prefilling unchanged coding context)",
    ]
    if (is_moe and verdict == "mmap") or ("qwen4" in repo_id.lower() and float(hw.get("total_ram_gb") or 24.0) <= 36.0):
        flags.append("--fit on --load-mode mmap --no-mmproj-offload")
        notes.append("--fit on --load-mode mmap --no-mmproj-offload (benchmark-verified 0-panic 24 GB Apple Silicon profile)")
    return {
        "cmd": " ".join(flags),
        "port": chosen_port,
        "kv_quant": kv_q,
        "perf_cores": p_cores,
        "notes": notes,
    }


def max_safe_model_gb(budget_gb: float | None = None) -> float:
    """Maximum GGUF total size (weights + mmproj) that stays cleanly out of GPU panic territory."""
    hw = get_hardware_profile()
    cap = float(budget_gb) if budget_gb is not None else float(hw["gpu_budget_gb"])
    usable = max(1.0, cap - 1.2)
    return round(usable / METAL_PEAK_MULTIPLIER, 1)


def estimate_tok_s(
    size_gb: float,
    *,
    bandwidth_gbps: float | None = None,
    gpu_kind: str = "metal",
    verdict: str = "ok",
    is_moe: bool = False,
    total_params_b: float | None = None,
    active_params_b: float | None = None,
) -> float:
    """Memory-bandwidth token/s estimator (accounts for MoE active-parameter ratio & mmap/swap penalties)."""
    if size_gb <= 0:
        return 0.0
    bw = float(bandwidth_gbps) if bandwidth_gbps else float(get_hardware_profile().get("bandwidth_gbps", 150.0))
    # Compute active bytes read per generated token
    if active_params_b and total_params_b and total_params_b > 0 and active_params_b < total_params_b:
        # Factor 1.35 captures shared embeddings, router, attention & KV read overhead
        active_gb = max(0.8, size_gb * (active_params_b / total_params_b) * 1.35)
    elif is_moe:
        active_gb = max(1.2, size_gb * 0.22)
    else:
        active_gb = float(size_gb)

    eff = {"cuda": 0.70, "metal": 0.62, "cpu": 0.42}.get(gpu_kind, 0.55)
    tps = (bw * eff) / active_gb
    if verdict == "warn":
        tps *= 0.88
    elif verdict == "mmap":
        tps *= 0.76
    elif verdict == "over":
        tps *= 0.14
    tps *= get_calibration_factor(is_moe=is_moe)
    return round(max(1.0, min(tps, 220.0)), 1)


def evaluate_quant_fit(
    size_gb: float,
    mmproj_gb: float = 0.0,
    ctx: int = 16384,
    budget_gb: float | None = None,
    is_moe: bool = False,
    total_ram_gb: float | None = None,
    quality_score: int = 70,
    total_params_b: float | None = None,
    active_params_b: float | None = None,
    bandwidth_gbps: float | None = None,
) -> dict[str, Any]:
    """Predict peak GPU occupancy, tok/s, and llmfit-style 4D score (Fit, Speed, Quality, Context)."""
    hw = get_hardware_profile()
    cap = float(budget_gb) if budget_gb is not None else float(hw["gpu_budget_gb"])
    total_ram = float(total_ram_gb) if total_ram_gb is not None else float(hw["total_ram_gb"])
    bw = float(bandwidth_gbps) if bandwidth_gbps is not None else float(hw.get("bandwidth_gbps", 150.0))
    gpu_kind = str(hw.get("gpu_kind", "metal"))

    total_gb = round(float(size_gb) + float(mmproj_gb), 2)
    kv_gb = round(max(0.25, (ctx / 16384.0) * 0.45), 2)
    peak_gb = round(total_gb * METAL_PEAK_MULTIPLIER + kv_gb, 1)
    pct = int(round((peak_gb / cap) * 100)) if cap > 0 else 999

    if pct <= 75:
        verdict = "ok"
        fit_label = "PERFECT"
        fit_score = 98
    elif pct <= 88:
        verdict = "ok"
        fit_label = "GOOD"
        fit_score = 88
    elif pct <= 103:
        verdict = "warn"
        fit_label = "TIGHT"
        fit_score = 68
    elif is_moe and total_gb <= total_ram * 1.18:
        verdict = "mmap"
        fit_label = "MMAP"
        fit_score = 72
    else:
        verdict = "over"
        fit_label = "OVER"
        fit_score = max(5, int(round(40 * (cap / max(peak_gb, 1.0)))))

    est_tps = estimate_tok_s(
        size_gb,
        bandwidth_gbps=bw,
        gpu_kind=gpu_kind,
        verdict=verdict,
        is_moe=is_moe,
        total_params_b=total_params_b,
        active_params_b=active_params_b,
    )
    # 4D llmfit-style sub-scores (0..100)
    speed_score = min(100, int(round(est_tps * 1.85)))
    ctx_score = 100 if ctx >= 65536 else (90 if ctx >= 32768 else (75 if ctx >= 16384 else 55))
    if verdict == "over":
        ctx_score = min(ctx_score, 30)
    q_clamped = max(5, min(100, int(quality_score)))

    # Weighted composite (Fit 35%, Quality 30%, Speed 25%, Context 10%)
    composite = int(round(fit_score * 0.35 + q_clamped * 0.30 + speed_score * 0.25 + ctx_score * 0.10))
    if verdict == "over":
        composite = min(composite, 39)

    cloud_hint = ""
    best_target = "local"
    if verdict == "mmap":
        cloud_hint = "Fits w/ --fit on --load-mode mmap"
    elif verdict == "over":
        if total_gb <= 29.0:
            cloud_hint = "Fits Modal L4/A10G ($30/mo free credits)"
            best_target = "modal"
        elif total_gb <= 44.0:
            cloud_hint = "Fits RunPod L40S/A40 (48GB)"
            best_target = "runpod"
        elif total_gb <= 74.0:
            cloud_hint = "Fits RunPod A100/H100 (80GB)"
            best_target = "runpod"
        else:
            cloud_hint = "Multi-GPU RunPod/Modal required"
            best_target = "modal"

    return {
        "size_gb": round(float(size_gb), 2),
        "total_gb": total_gb,
        "peak_gb": peak_gb,
        "budget_gb": round(cap, 1),
        "pct": pct,
        "verdict": verdict,
        "fit_label": fit_label,
        "est_tps": est_tps,
        "scores": {
            "fit": fit_score,
            "speed": speed_score,
            "quality": q_clamped,
            "context": ctx_score,
            "composite": composite,
        },
        "best_target": best_target,
        "cloud_hint": cloud_hint,
    }


def _find_local_server_pids() -> list[tuple[int, str]]:
    """Find running local LLM server processes (llama-server, mlx_lm.server) without matching CLI/test wrappers."""
    my_pid = os.getpid()
    parent_pid = os.getppid()
    found: list[tuple[int, str]] = []
    if sys.platform == "win32":
        return found
    try:
        out = subprocess.check_output(
            ["ps", "-axo", "pid=,comm=,args="],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
    except Exception:
        return found
    for raw_ln in out.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        parts = ln.split(None, 2)
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid in (my_pid, parent_pid) or pid <= 1:
            continue
        comm = Path(parts[1]).name.lower()
        args = parts[2] if len(parts) > 2 else parts[1]
        args_low = args.lower()
        if comm == "llama-server" or re.search(r"(^|/)llama-server(\s|$)", args_low):
            found.append((pid, "llama-server"))
        elif re.search(r"\bmlx_lm(\.server|\s+server)\b", args_low) and "python" in (comm + " " + args_low):
            found.append((pid, "mlx_lm.server"))
    return found


def capture_local_server_cmd() -> tuple[str, int] | None:
    """Capture the exact running llama-server or mlx_lm.server command & port so Safe GPU Swap can reload it cleanly."""
    if sys.platform == "win32":
        return None
    my_pid = os.getpid()
    parent_pid = os.getppid()
    try:
        out = subprocess.check_output(
            ["ps", "-axo", "pid=,comm=,args="],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
    except Exception:
        return None
    for raw_ln in out.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        parts = ln.split(None, 2)
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid in (my_pid, parent_pid) or pid <= 1:
            continue
        comm = Path(parts[1]).name.lower()
        args = parts[2].strip()
        args_low = args.lower()
        if comm == "llama-server" or re.search(r"(^|/)llama-server(\s|$)", args_low) or (
            re.search(r"\bmlx_lm(\.server|\s+server)\b", args_low) and "python" in (comm + " " + args_low)
        ):
            mp = re.search(r"--port(?:\s+|=)(\d+)", args)
            port = int(mp.group(1)) if mp else 8089
            return args, port
    return None


def _unload_ollama_gpu_models() -> list[str]:
    """Ask a running Ollama daemon to evict any resident GPU models (keep_alive=0) without killing Ollama."""
    unloaded: list[str] = []
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=0.35) as r:
            data = json.loads(r.read().decode("utf-8", errors="replace"))
        models = data.get("models") or []
    except Exception:
        return unloaded
    for m in models:
        name = str(m.get("name") or m.get("model") or "").strip()
        if not name:
            continue
        try:
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/generate",
                data=json.dumps({"model": name, "keep_alive": 0}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2.0):
                unloaded.append(name)
        except Exception:
            pass
    return unloaded


def evict_local_models(wait: bool = True, timeout_s: float = 6.0) -> dict[str, Any]:
    """Stop running local model servers & unload Ollama GPU models, waiting until GPU/RAM is actually freed."""
    before_mem = get_live_memory()
    avail_before = float(before_mem.get("available_gb") or 0.0)

    ollama_unloaded = _unload_ollama_gpu_models()
    targets = _find_local_server_pids()
    stopped_names: list[str] = []
    killed_pids: list[int] = []

    for pid, name in targets:
        try:
            os.kill(pid, signal.SIGTERM)
            killed_pids.append(pid)
            if name not in stopped_names:
                stopped_names.append(name)
        except ProcessLookupError:
            pass
        except PermissionError:
            pass

    if wait and killed_pids:
        t0 = time.time()
        kill_after = min(4.0, max(1.5, timeout_s * 0.7))
        escalated = False
        while time.time() - t0 < timeout_s:
            alive = []
            for pid in killed_pids:
                try:
                    os.kill(pid, 0)
                    alive.append(pid)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    pass
            if not alive:
                break
            if not escalated and (time.time() - t0) >= kill_after:
                escalated = True
                for pid in alive:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except Exception:
                        pass
            time.sleep(0.15)
        # Brief pause so macOS Metal / CUDA finishes reclaiming wired GPU pages before the next model allocates
        time.sleep(0.25)

    after_mem = get_live_memory()
    avail_after = float(after_mem.get("available_gb") or 0.0)
    freed_gb = max(0.0, round(avail_after - avail_before, 2))

    parts: list[str] = []
    if stopped_names:
        parts.append(", ".join(stopped_names))
    if ollama_unloaded:
        parts.append(f"ollama:{', '.join(ollama_unloaded)}")
    if parts:
        freed_txt = f" (+{freed_gb:.1f} GB reclaimed, {avail_after:.1f} GB free)" if freed_gb >= 0.1 else f" ({avail_after:.1f} GB free)"
        msg = f"Evicted {' & '.join(parts)} — GPU RAM freed{freed_txt}"
    else:
        msg = f"No local model server running ({avail_after:.1f} GB free)."

    return {
        "ok": True,
        "stopped": stopped_names,
        "pids": killed_pids,
        "ollama_unloaded": ollama_unloaded,
        "freed_gb": freed_gb,
        "available_gb": avail_after,
        "message": msg,
    }


def probe_active_download_bytes(repo_id: str = "") -> int:
    """Return total bytes downloaded so far in active HF/llama.cpp .downloadInProgress/.incomplete files."""
    total = 0
    now = time.time()
    dirs: list[Path] = []
    if repo_id and "/" in repo_id:
        slug = repo_id.strip().replace("/", "--")
        hf_blobs = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{slug}" / "blobs"
        if hf_blobs.is_dir():
            dirs.append(hf_blobs)
    for d in (
        Path.home() / "Library" / "Caches" / "llama.cpp",
        Path.home() / ".cache" / "llama.cpp",
    ):
        if d.is_dir():
            dirs.append(d)

    seen: set[Path] = set()
    for d in dirs:
        try:
            for p in d.iterdir():
                if p in seen or not p.is_file():
                    continue
                nm = p.name
                if nm.endswith(".downloadInProgress") or nm.endswith(".incomplete") or nm.endswith(".part"):
                    st = p.stat()
                    # Ignore stale abandoned temp files older than 5 minutes
                    if (now - st.st_mtime) < 300:
                        seen.add(p)
                        total += st.st_size
        except Exception:
            continue
    return total
