"""Real-time GPU / Memory Bandwidth / MoE Efficiency Monitor & Auto-Calibrating Micro-Benchmark.

Zero external dependencies beyond stdlib + Rich. Works on Apple Silicon (Metal), NVIDIA (CUDA), and CPU.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from typing import Any

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from localcoder.engine.catalog import LOCAL_SCAN_PORTS, discover_live_local_models, parse_params_from_repo
from localcoder.engine.hardware import (
    _load_calibration,
    estimate_tok_s,
    get_hardware_profile,
    get_live_memory,
    record_measured_speed,
)


def _bar(pct: float, width: int = 18) -> str:
    p = max(0.0, min(100.0, float(pct)))
    filled = int(round((p / 100.0) * width))
    col = "green" if p < 70 else ("yellow" if p < 88 else "red")
    return f"[{col}]{'█' * filled}[/][dim]{'░' * (width - filled)}[/] {p:4.0f}%"


def _top_memory_processes(limit: int = 6) -> list[dict[str, Any]]:
    """Aggregate resident memory (GiB) by process name using `ps` (<20ms)."""
    try:
        out = subprocess.check_output(["ps", "-axo", "rss=,comm="], text=True, timeout=2)
    except Exception:
        return []
    totals: dict[str, list[float]] = {}
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        rss_kb = int(parts[0])
        name = parts[1].rsplit("/", 1)[-1].strip()
        if not name:
            continue
        rec = totals.setdefault(name, [0.0, 0])
        rec[0] += rss_kb / (1024 * 1024)
        rec[1] += 1
    ranked = sorted(totals.items(), key=lambda kv: kv[1][0], reverse=True)[:limit]
    return [
        {"name": name, "gib": round(vals[0], 2), "procs": int(vals[1])}
        for name, vals in ranked
        if vals[0] >= 0.08
    ]


def _probe_nvidia_live() -> dict[str, Any] | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=1.5,
        ).strip().splitlines()
        if not out:
            return None
        p = [x.strip() for x in out[0].split(",")]
        return {
            "name": p[0],
            "util_pct": float(p[1]),
            "vram_used_gb": round(float(p[2]) / 1024.0, 2),
            "vram_total_gb": round(float(p[3]) / 1024.0, 2),
            "temp_c": float(p[4]),
            "power_w": float(p[5]) if len(p) > 5 and p[5].replace(".", "", 1).isdigit() else 0.0,
        }
    except Exception:
        return None


def _probe_server_telemetry(port: int, timeout: float = 0.5) -> dict[str, Any]:
    """Read live llama-server `/slots` and optional `/metrics` for KV utilization & real tok/s."""
    base = f"http://127.0.0.1:{port}"
    info: dict[str, Any] = {"busy_slots": 0, "total_slots": 0, "n_ctx": 0, "pred_tps": 0.0, "prompt_tps": 0.0}
    try:
        with urllib.request.urlopen(f"{base}/slots", timeout=timeout) as r:
            slots = json.loads(r.read().decode("utf-8", errors="replace"))
        if isinstance(slots, list):
            info["total_slots"] = len(slots)
            for s in slots:
                if not isinstance(s, dict):
                    continue
                if s.get("is_processing"):
                    info["busy_slots"] += 1
                info["n_ctx"] = max(info["n_ctx"], int(s.get("n_ctx") or 0))
    except Exception:
        pass
    try:
        with urllib.request.urlopen(f"{base}/metrics", timeout=timeout) as r:
            txt = r.read().decode("utf-8", errors="replace")
        m_pred = re.search(r"llamacpp:predicted_tokens_seconds\s+([\d.]+)", txt)
        m_prmt = re.search(r"llamacpp:prompt_tokens_seconds\s+([\d.]+)", txt)
        if m_pred:
            info["pred_tps"] = round(float(m_pred.group(1)), 1)
        if m_prmt:
            info["prompt_tps"] = round(float(m_prmt.group(1)), 1)
    except Exception:
        pass
    return info


def collect_live_snapshot() -> dict[str, Any]:
    """Gather a full live efficiency snapshot (hardware, memory/swap/pressure, servers, processes, advisor)."""
    hw = get_hardware_profile()
    mem = get_live_memory()
    nvidia = _probe_nvidia_live()
    servers = discover_live_local_models(timeout=0.5)
    for srv in servers:
        telem = _probe_server_telemetry(srv["port"], timeout=0.4)
        srv.update(telem)
        tot_b, act_b, is_moe = parse_params_from_repo(srv["model"])
        srv["is_moe"] = is_moe
        srv["total_params_b"] = tot_b
        srv["active_params_b"] = act_b

    procs = _top_memory_processes(limit=6)
    cal = _load_calibration()

    tips: list[tuple[str, str]] = []
    if mem["swap_gib"] >= 2.0:
        tips.append(("red", f"Swap is {mem['swap_gib']:.2f} GiB — close idle browsers/apps or reboot before large 35B MoE runs."))
    elif mem["swap_gib"] >= 1.0:
        tips.append(("yellow", f"Swap is {mem['swap_gib']:.2f} GiB — mild paging; closing heavy apps will boost tok/s."))
    else:
        tips.append(("green", f"Swap is clean ({mem['swap_gib']:.2f} GiB) — optimal unified memory latency."))

    if mem["pressure"] != "normal":
        tips.append(("red", f"macOS VM pressure is {mem['pressure'].upper()} — reduce context (-c 16384) or use Q4_0 KV cache."))

    if mem["disk_free_gib"] < 15.0:
        tips.append(("yellow", f"Low free disk ({mem['disk_free_gib']:.1f} GiB) — keep >=15 GiB free for GGUF downloads & swap."))

    p_cores = hw.get("perf_cores", 4)
    tips.append((
        "cyan",
        f"Max efficiency flags on {hw['chip']}: -t {p_cores} -fa on -ctk q4_0 -ctv q4_0 --cache-reuse 256"
        + (" --fit on --load-mode mmap (for 35B MoE)" if hw["total_ram_gb"] <= 32 else ""),
    ))

    if not servers:
        tips.append(("dim", "No local inference server running right now. Start llama-server / Ollama or launch Modal/RunPod with `lk remote`."))

    return {
        "ts": time.strftime("%H:%M:%S"),
        "hardware": hw,
        "memory": mem,
        "nvidia": nvidia,
        "servers": servers,
        "processes": procs,
        "calibration": cal,
        "tips": tips,
    }


def render_monitor_view(snap: dict[str, Any]) -> Group:
    """Render crisp Rich dashboard panels for live GPU / Bandwidth / MoE monitoring."""
    hw = snap["hardware"]
    mem = snap["memory"]
    nv = snap.get("nvidia")
    bw = int(round(hw.get("bandwidth_gbps", 0)))
    total_ram = max(1.0, float(hw.get("total_ram_gb") or 16.0))
    budget = max(1.0, float(hw.get("gpu_budget_gb") or 12.0))

    # 1) Hardware & Memory Gauge Panel
    wired_pct = (mem["wired_gib"] / budget) * 100.0 if mem["wired_gib"] > 0 else 0.0
    used_est = mem["wired_gib"] + mem["active_gib"] + mem["compressed_gib"]
    ram_pct = (used_est / total_ram) * 100.0 if used_est > 0 else 0.0
    swap_pct = min(100.0, (mem["swap_gib"] / 4.0) * 100.0)
    p_col = {"normal": "green", "warn": "yellow", "critical": "red"}.get(mem["pressure"], "dim")

    g_tbl = Table.grid(padding=(0, 2))
    g_tbl.add_column(style="bold", width=18)
    g_tbl.add_column()
    g_tbl.add_column(style="dim")
    g_tbl.add_row(
        "Chip / Roofline",
        f"[bold cyan]{hw['chip']}[/]  [green]{bw} GB/s[/]  [dim]({hw.get('perf_cores', '?')} P-cores · {hw['gpu_kind'].upper()})[/]",
        f"updated {snap['ts']}",
    )
    if nv:
        v_pct = (nv["vram_used_gb"] / max(0.1, nv["vram_total_gb"])) * 100.0
        g_tbl.add_row(
            "CUDA GPU",
            _bar(v_pct),
            f"{nv['vram_used_gb']:.1f}/{nv['vram_total_gb']:.1f}G VRAM · {nv['util_pct']:.0f}% util · {nv['temp_c']:.0f}°C",
        )
    else:
        wl_str = f"wired_limit={hw['wired_limit_mb']}MB" if hw.get("wired_limit_mb") else "stock wired_limit"
        g_tbl.add_row(
            "Metal Wired / Cap",
            _bar(wired_pct),
            f"{mem['wired_gib']:.2f}G / {budget:.1f}G safe GPU budget ({wl_str})",
        )
        g_tbl.add_row(
            "Unified RAM",
            _bar(ram_pct),
            f"active {mem['active_gib']:.1f}G · comp {mem['compressed_gib']:.1f}G · free {mem['free_gib']:.1f}G / {total_ram:.0f}G",
        )
    g_tbl.add_row(
        "Swap / Pressure",
        _bar(swap_pct),
        f"swap {mem['swap_gib']:.2f}G · VM pressure [{p_col}]{mem['pressure'].upper()}[/] · disk free {mem['disk_free_gib']:.0f}G",
    )

    cal = snap.get("calibration") or {}
    moe_c = cal.get("moe") or {}
    den_c = cal.get("dense") or {}
    g_tbl.add_row(
        "Speed Calibration",
        f"MoE ×[cyan]{moe_c.get('factor', 1.0):.2f}[/] ({len(moe_c.get('samples') or [])} runs)  ·  "
        f"Dense ×[cyan]{den_c.get('factor', 1.0):.2f}[/] ({len(den_c.get('samples') or [])} runs)",
        "run `lc bench` to calibrate live",
    )

    hw_panel = Panel(
        g_tbl,
        title="[bold cyan]◆ LK · LocalKoder Live GPU · Bandwidth · MoE Monitor[/]",
        border_style="cyan",
        box=box.ROUNDED,
        padding=(0, 1),
    )

    # 2) Live Inference Servers Table
    srv_tbl = Table(
        title="Live Inference Endpoints",
        box=box.ROUNDED,
        border_style="bright_black",
        header_style="bold cyan",
        expand=True,
    )
    srv_tbl.add_column("Port / Engine", style="cyan", no_wrap=True)
    srv_tbl.add_column("Model", style="bold white")
    srv_tbl.add_column("Arch", no_wrap=True)
    srv_tbl.add_column("Ctx", justify="right", no_wrap=True)
    srv_tbl.add_column("Slots", justify="right", no_wrap=True)
    srv_tbl.add_column("Live tok/s", justify="right", style="green", no_wrap=True)

    servers = snap.get("servers") or []
    if servers:
        for s in servers:
            arch = "MoE" if s.get("is_moe") else "Dense"
            ctx_k = f"{int(s.get('n_ctx') or s.get('ctx') or 0) // 1024}K"
            sl = f"{s.get('busy_slots', 0)}/{s.get('total_slots', 0)}" if s.get("total_slots") else "—"
            tps_s = f"{s['pred_tps']:.1f}/s" if s.get("pred_tps", 0) > 0 else "idle"
            srv_tbl.add_row(f":{s['port']} ({s['engine']})", s["model"], arch, ctx_k, sl, tps_s)
    else:
        srv_tbl.add_row("—", "[dim]No active local server (GPU idle)[/]", "—", "—", "—", "—")

    # 3) Top RAM Consumers + Efficiency Advisor
    p_tbl = Table(
        title="Top Memory Processes",
        box=box.ROUNDED,
        border_style="bright_black",
        header_style="bold yellow",
        expand=True,
    )
    p_tbl.add_column("Process", style="bold")
    p_tbl.add_column("RSS", justify="right", style="yellow", no_wrap=True)
    p_tbl.add_column("Procs", justify="right", style="dim", no_wrap=True)
    for pr in snap.get("processes") or []:
        p_tbl.add_row(pr["name"], f"{pr['gib']:.2f}G", str(pr["procs"]))

    tip_lines = "\n".join(f"  [{col}]•[/] {msg}" for col, msg in (snap.get("tips") or []))
    tip_panel = Panel(
        tip_lines,
        title="[bold]Efficiency Advisor[/]",
        border_style="bright_black",
        box=box.ROUNDED,
        padding=(0, 1),
    )
    return Group(hw_panel, srv_tbl, p_tbl, tip_panel)


def run_live_monitor(console: Console | None = None, interval: float = 0.9, once: bool = False) -> None:
    """Run live-refreshing GPU/bandwidth/MoE monitor (Ctrl+C to exit) or single snapshot (`once=True`)."""
    con = console or Console()
    if once or not (sys.stdin.isatty() and sys.stdout.isatty()):
        con.print(render_monitor_view(collect_live_snapshot()))
        return
    con.print("  [dim]Live monitor running (Ctrl+C to exit)...[/]")
    try:
        with Live(render_monitor_view(collect_live_snapshot()), console=con, refresh_per_second=2) as live:
            while True:
                time.sleep(max(0.3, interval))
                live.update(render_monitor_view(collect_live_snapshot()))
    except KeyboardInterrupt:
        pass


def run_live_bench(
    api_base: str | None = None,
    model: str | None = None,
    max_tokens: int = 64,
    timeout: float = 45.0,
) -> dict[str, Any]:
    """Run a quick 64-token streaming micro-benchmark against the active local server & auto-calibrate."""
    url_base = api_base
    mod_id = model
    if not url_base:
        live = discover_live_local_models(timeout=0.8)
        if not live:
            return {"ok": False, "error": "No running local server found. Start llama-server/Ollama first (or pass --api)."}
        url_base = live[0]["api_base"]
        mod_id = mod_id or live[0]["model"]

    payload = json.dumps({
        "model": mod_id or "local",
        "messages": [{"role": "user", "content": "Write a 5-line Python function to compute Fibonacci numbers iteratively."}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{url_base.rstrip('/')}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunks = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw_line in r:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    ev = json.loads(body)
                except Exception:
                    continue
                delta = ((ev.get("choices") or [{}])[0]).get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks += 1
    except Exception as e:
        return {"ok": False, "error": f"Benchmark failed on {url_base}: {e}"}

    t1 = time.perf_counter()
    ttft_ms = round(((first_tok_t or t1) - t0) * 1000.0, 1)
    gen_s = max(0.05, t1 - (first_tok_t or t0))
    measured_tps = round(chunks / gen_s, 1)

    tot_b, act_b, is_moe = parse_params_from_repo(mod_id or "")
    hw = get_hardware_profile()
    # Approximate size for theoretical baseline comparison
    est_size = (tot_b * 0.55) if tot_b else 12.0
    theo_tps = estimate_tok_s(
        est_size,
        bandwidth_gbps=hw["bandwidth_gbps"],
        gpu_kind=hw["gpu_kind"],
        verdict="ok",
        is_moe=is_moe,
        total_params_b=tot_b,
        active_params_b=act_b,
    )
    bw_eff_pct = min(150, int(round((measured_tps / max(1.0, theo_tps)) * 100)))
    cal = record_measured_speed(mod_id or "local", measured_tps, theo_tps, is_moe=is_moe, ttft_ms=ttft_ms)
    return {
        "ok": True,
        "api_base": url_base,
        "model": mod_id,
        "is_moe": is_moe,
        "tokens": chunks,
        "ttft_ms": ttft_ms,
        "measured_tps": measured_tps,
        "theoretical_tps": theo_tps,
        "roofline_eff_pct": bw_eff_pct,
        "bandwidth_gbps": hw["bandwidth_gbps"],
        "calibration": cal,
    }
