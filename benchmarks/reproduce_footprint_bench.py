#!/usr/bin/env python3
"""Reproducible Memory, CPU, Startup & GPU-Awareness Benchmark across 5 Local AI Coding Harnesses.

Measures live on the host machine (macOS / Linux):
  1. Cold CLI startup latency (ms) & peak resident memory (max RSS, MB) via /usr/bin/time -l (median of 3).
  2. Live idle interactive/server process-tree RSS (MB) & steady idle CPU (%) sampled over 5 intervals in a PTY.
  3. Built-in GPU/VRAM awareness, quant fit scoring, Safe GPU Swap, and native multi-modality capabilities.

Run on your own machine:
  python3 benchmarks/reproduce_footprint_bench.py
"""
from __future__ import annotations

import json
import os
import platform
import pty
import re
import select
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def _resolve_localkoder_cmd() -> list[str]:
    """Use the local v1.0 checkout/venv if present, else `lk` on PATH."""
    venv_py = ROOT / ".venv-desktop" / "bin" / "python"
    if venv_py.is_file() and (ROOT / "src" / "localcoder").is_dir():
        return [str(venv_py), "-m", "localcoder.cli"]
    lk = shutil.which("lk") or shutil.which("localkoder")
    if lk:
        return [lk]
    return [sys.executable, "-m", "localcoder.cli"]


def _time_l_once(cmd: list[str], env: dict[str, str], timeout_s: float = 20.0) -> dict[str, Any]:
    """Run a command under /usr/bin/time -l (macOS) or /usr/bin/time -v (Linux) for peak RSS + wall ms."""
    t0 = time.perf_counter()
    if platform.system() == "Darwin":
        full = ["/usr/bin/time", "-l", *cmd]
    else:
        full = ["/usr/bin/time", "-v", *cmd]
    p = subprocess.run(full, capture_output=True, text=True, env=env, timeout=timeout_s)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    stderr = p.stderr or ""
    rss_mb = 0.0
    if platform.system() == "Darwin":
        m = re.search(r"(\d+)\s+maximum resident set size", stderr)
        if m:
            # macOS ru_maxrss is in bytes
            rss_mb = int(m.group(1)) / (1024 * 1024)
    else:
        m = re.search(r"Maximum resident set size.*?:\s*(\d+)", stderr)
        if m:
            # Linux is in KiB
            rss_mb = int(m.group(1)) / 1024.0
    out_line = (p.stdout or "").strip().splitlines()
    ver = out_line[0][:80] if out_line else ""
    return {"rc": p.returncode, "wall_ms": round(wall_ms, 1), "peak_rss_mb": round(rss_mb, 1), "out": ver}


def _measure_tree_rss_cpu(root_pid: int) -> tuple[float, float, int]:
    """Sum RSS (MB) and CPU (%) across root_pid and all descendant processes."""
    out = subprocess.check_output(["ps", "-axo", "pid=,ppid=,rss=,pcpu="], text=True)
    children: dict[int, list[int]] = {}
    stats: dict[int, tuple[float, float]] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            pid, ppid = int(parts[0]), int(parts[1])
            rss_kb, pcpu = float(parts[2]), float(parts[3])
        except ValueError:
            continue
        children.setdefault(ppid, []).append(pid)
        stats[pid] = (rss_kb, pcpu)

    if root_pid not in stats:
        return 0.0, 0.0, 0
    seen: set[int] = set()
    stack = [root_pid]
    total_kb = 0.0
    total_cpu = 0.0
    while stack:
        cur = stack.pop()
        if cur in seen or cur not in stats:
            continue
        seen.add(cur)
        kb, cpu = stats[cur]
        total_kb += kb
        total_cpu += cpu
        stack.extend(children.get(cur, []))
    return round(total_kb / 1024.0, 1), round(total_cpu, 2), len(seen)


def _measure_idle_pty(
    cmd: list[str],
    env: dict[str, str],
    cwd: str,
    warmup_s: float = 2.8,
    samples: int = 5,
    interval_s: float = 0.5,
) -> dict[str, Any]:
    """Spawn a harness inside a real PTY, wait for idle settle, sample RSS & CPU, then terminate cleanly."""
    master_fd, slave_fd = pty.openpty()
    proc = subprocess.Popen(
        cmd,
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        cwd=cwd,
        env=env,
        start_new_session=True,
        close_fds=True,
    )
    os.close(slave_fd)
    rss_vals: list[float] = []
    cpu_vals: list[float] = []
    alive = True
    try:
        # Drain PTY output during warmup so the process never blocks on stdout buffer
        end_warm = time.monotonic() + warmup_s
        while time.monotonic() < end_warm:
            if proc.poll() is not None:
                alive = False
                break
            r, _, _ = select.select([master_fd], [], [], 0.1)
            if r:
                try:
                    os.read(master_fd, 4096)
                except OSError:
                    break

        if alive and proc.poll() is None:
            for _ in range(samples):
                if proc.poll() is not None:
                    alive = False
                    break
                r, _, _ = select.select([master_fd], [], [], 0.05)
                if r:
                    try:
                        os.read(master_fd, 4096)
                    except OSError:
                        pass
                rss, cpu, nprocs = _measure_tree_rss_cpu(proc.pid)
                if rss > 0:
                    rss_vals.append(rss)
                    cpu_vals.append(cpu)
                time.sleep(interval_s)
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except OSError:
            pass
        try:
            proc.wait(timeout=2.0)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                pass
        try:
            os.close(master_fd)
        except OSError:
            pass

    return {
        "stayed_alive": bool(alive and rss_vals),
        "idle_rss_mb": round(statistics.median(rss_vals), 1) if rss_vals else None,
        "peak_idle_rss_mb": round(max(rss_vals), 1) if rss_vals else None,
        "idle_cpu_pct": round(statistics.mean(cpu_vals), 2) if cpu_vals else None,
        "samples": len(rss_vals),
    }


def _probe_help_capabilities(cmd: list[str], env: dict[str, str]) -> dict[str, Any]:
    """Objectively inspect each harness's --help output for native GPU awareness & media-swap commands."""
    try:
        p = subprocess.run([*cmd, "--help"], capture_output=True, text=True, env=env, timeout=10)
        txt = ((p.stdout or "") + "\n" + (p.stderr or "")).lower()
    except Exception:
        txt = ""
    return {
        "native_gpu_probe": any(k in txt for k in ("gpu", "vram", "metal", "wired", "quant", "fit")),
        "native_gpu_swap": any(k in txt for k in ("evict", "swap", "unload", "remote gpu")),
        "native_media_studio": any(k in txt for k in ("media", "blender", "voice", "realtime", "wordpress")),
    }


def _benchmark_localkoder_gpu_probes() -> dict[str, Any]:
    """Measure LocalKoder's live GPU awareness & native multi-modality probe timings."""
    sys.path.insert(0, str(ROOT / "src"))
    from localcoder.engine.catalog import get_media_compatibility, list_picker_entries
    from localcoder.engine.hardware import get_hardware_profile
    from localcoder.engine.monitor import collect_live_snapshot
    from localcoder.engine.realtime_voice import get_realtime_status

    t0 = time.perf_counter()
    hw_cold = get_hardware_profile(force_refresh=True)
    t1 = time.perf_counter()
    _ = get_hardware_profile()
    t2 = time.perf_counter()
    snap = collect_live_snapshot()
    t3 = time.perf_counter()
    entries = list_picker_entries(include_live=True)
    t4 = time.perf_counter()
    media = get_media_compatibility(modality="media")
    t5 = time.perf_counter()
    rt = get_realtime_status()
    t6 = time.perf_counter()

    return {
        "chip": hw_cold.get("chip"),
        "total_ram_gb": hw_cold.get("total_ram_gb"),
        "gpu_budget_gb": hw_cold.get("gpu_budget_gb"),
        "bandwidth_gbps": hw_cold.get("bandwidth_gbps"),
        "wired_limit_mb": hw_cold.get("wired_limit_mb"),
        "live_wired_gib": snap.get("memory", {}).get("wired_gib"),
        "live_swap_gib": snap.get("memory", {}).get("swap_gib"),
        "hw_probe_cold_ms": round((t1 - t0) * 1000.0, 2),
        "hw_probe_warm_ms": round((t2 - t1) * 1000.0, 3),
        "live_gpu_telemetry_ms": round((t3 - t2) * 1000.0, 2),
        "model_fit_picker_ms": round((t4 - t3) * 1000.0, 2),
        "models_scored": len(entries),
        "media_compat_ms": round((t5 - t4) * 1000.0, 2),
        "media_models_scored": len(media.get("rows", [])),
        "realtime_voice_probe_ms": round((t6 - t5) * 1000.0, 2),
        "realtime_top_model": (rt.get("recommended_local_model") or {}).get("label")
        or ((rt.get("ranked_models") or [{}])[0].get("label", "")),
    }


def main() -> int:
    base_env = dict(os.environ)
    base_env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + base_env.get("PYTHONPATH", "")
    base_env["TERM"] = "xterm-256color"

    lk_cmd = _resolve_localkoder_cmd()
    harnesses: list[tuple[str, str, list[str], list[str], list[str]]] = [
        # (id, display, base_cmd, version_args, idle_args)
        ("localkoder_cli", "LocalKoder v1.0 (Full Server)", lk_cmd, ["--version"], ["web", "--no-open"]),
        ("pi", "Pi 0.75.5", [shutil.which("pi") or "pi"], ["--version"], ["--no-extensions", "--no-skills"]),
        ("pi_rust", "Pi-Rust 0.1.23", [shutil.which("pi-rust") or "pi-rust"], ["--version"], ["--no-extensions", "--no-skills"]),
        ("qwen_code", "Qwen Code 0.29.7", [shutil.which("qwen") or "qwen"], ["--version"], []),
        ("opencode", "OpenCode 2.0.32", [shutil.which("opencode") or "opencode"], ["--version"], []),
        ("claude_code", "Claude Code CLI", [shutil.which("claude") or "claude"], ["--version"], []),
        ("codex_cli", "OpenAI Codex CLI", [shutil.which("codex") or "codex"], ["--version"], []),
        ("copilot_cli", "GitHub Copilot CLI", [shutil.which("copilot") or "copilot"], ["--version"], []),
    ]

    results: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "platform": f"{platform.system()} {platform.mac_ver()[0] or platform.release()} ({platform.machine()})",
        "gpu_probes": _benchmark_localkoder_gpu_probes(),
        "harnesses": {},
    }

    with tempfile.TemporaryDirectory(prefix="lk-footbench-") as tmp_ws:
        for hid, label, base_cmd, ver_args, idle_args in harnesses:
            if not base_cmd or not (Path(base_cmd[0]).is_file() or shutil.which(base_cmd[0])):
                results["harnesses"][hid] = {"label": label, "installed": False}
                continue

            runs = [_time_l_once([*base_cmd, *ver_args], base_env) for _ in range(3)]
            boot_ms = round(statistics.median(r["wall_ms"] for r in runs), 1)
            boot_rss_mb = round(statistics.median(r["peak_rss_mb"] for r in runs), 1)
            version_str = runs[0]["out"]

            idle = _measure_idle_pty([*base_cmd, *idle_args], base_env, cwd=tmp_ws, warmup_s=6.0, samples=6, interval_s=0.5)
            caps = _probe_help_capabilities(base_cmd, base_env)

            row = {
                "label": label,
                "installed": True,
                "version_output": version_str,
                "cold_boot_ms": boot_ms,
                "cold_boot_peak_rss_mb": boot_rss_mb,
                **idle,
                "help_capabilities": caps,
            }
            results["harnesses"][hid] = row
            print(
                f"  {label:28s} | boot={boot_ms:6.1f}ms ({boot_rss_mb:5.1f} MB) "
                f"| idle_rss={str(idle['idle_rss_mb']):>6s} MB | idle_cpu={str(idle['idle_cpu_pct']):>5s}%"
            )

    out_path = ROOT / "benchmarks" / "live_footprint_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved live benchmark JSON -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
