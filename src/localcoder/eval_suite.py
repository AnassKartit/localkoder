"""LocalCoder Eval Suite — Terminal-Bench + Artificial-Analysis-style Local Intelligence Index.

Usage:
  localcoder eval                         # auto-detects running Qwen4/:8897 or :8089 or Ollama
  localcoder eval --api http://127.0.0.1:8897/v1 -m qwen4-35b-a3b --effort low
  localcoder eval --compare               # show side-by-side leaderboard of all saved runs
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

EVAL_LOG = Path.home() / ".localcoder" / "eval_results.jsonl"
console = Console()


def _wired_gib() -> float:
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=2).stdout
        m = re.search(r"Pages wired down:\s+(\d+)", out)
        return round(int(m.group(1)) * 16384 / (1024**3), 2) if m else 0.0
    except Exception:
        return 0.0


def _chat(api_base: str, model: str, messages: list[dict], *, effort: str = "low", max_tokens: int = 2048, tools=None, api_key: str | None = None) -> dict:
    is_q4 = "qwen4" in model.lower() or "qwen-4" in model.lower()
    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "seed": 42,
        "stream": False,
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    if is_q4:
        body["top_k"] = 20
        if effort == "off":
            body["temperature"] = 0.7
            body["top_p"] = 0.80
            body["presence_penalty"] = 1.5
            body["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": "off"}
        else:
            body["temperature"] = 1.0
            body["top_p"] = 0.95
            body["presence_penalty"] = 0.0
            body["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": effort}
    else:
        body["temperature"] = 0.2
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(f"{api_base.rstrip('/')}/chat/completions", data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode("utf-8", errors="replace"))


def _extract_code(text: str, lang: str = "") -> str:
    if lang:
        m = re.search(rf"```{lang}\s*\n(.*?)```", text, re.S | re.I)
        if m:
            return m.group(1).strip()
    m = re.search(r"```\w*\s*\n(.*?)```", text, re.S)
    return m.group(1).strip() if m else text.strip()


def _timings(resp: dict, wall: float) -> dict:
    tm = resp.get("timings") or {}
    usage = resp.get("usage") or {}
    pred_n = tm.get("predicted_n") or usage.get("completion_tokens") or 0
    tg = round(tm.get("predicted_per_second") or (pred_n / wall if wall > 0 else 0), 2)
    pp = round(tm.get("prompt_per_second") or 0.0, 1)
    return {"wall_s": round(wall, 1), "gen_tok_s": tg, "pp_tok_s": pp, "pred_n": pred_n}


def _test_terminal_debug(api_base: str, model: str, effort: str, api_key: str | None) -> dict:
    """Terminal-Bench style: diagnose & fix a subtle multi-bug Python CLI parser & verify with pytest-like assertions."""
    buggy = '''def parse_csv_totals(lines: list[str]) -> dict[str, float]:
    """Sum amounts per category, ignoring blank lines, comments (#), and whitespace; skip negative refunds only if 'REFUND' tag present."""
    totals = {}
    for line in lines[1:]:
        parts = line.split(",")
        cat, amt = parts[0], float(parts[1])
        totals[cat] = amt
    return totals
'''
    prompt = (
        "Fix all bugs in this Python function so it handles:\n"
        "1. Header row 'category,amount,tag' skipped, PLUS empty/whitespace lines and '#' comment lines ignored.\n"
        "2. Category whitespace stripped and normalized to lowercase.\n"
        "3. Multiple rows for the same category SUMMED (rounded to 2 decimals) instead of overwritten.\n"
        "4. Rows whose optional 3rd column (stripped, uppercase) == 'REFUND' are ignored.\n"
        f"```python\n{buggy}```\n"
        "Output ONLY the corrected Python function inside a ```python code block."
    )
    t0 = time.time()
    d = _chat(api_base, model, [{"role": "user", "content": prompt}], effort=effort, max_tokens=1536, api_key=api_key)
    wall = time.time() - t0
    code = _extract_code((d["choices"][0]["message"].get("content") or ""), "python")
    harness = code + """\n
rows = [
    "category,amount,tag",
    "# monthly export",
    "  ",
    " Cloud , 12.50 , ok ",
    "cloud, 7.25, ok",
    "GPU, 100.00, ok",
    "gpu, -25.00, REFUND",
    "gpu, 5.10",
]
res = parse_csv_totals(rows)
assert res == {"cloud": 19.75, "gpu": 105.1}, f"Got {res}"
print("PASS")
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(harness)
        tp = tf.name
    try:
        p = subprocess.run(["python3", tp], capture_output=True, text=True, timeout=10)
        ok = (p.returncode == 0 and "PASS" in p.stdout)
        err = "" if ok else (p.stderr or p.stdout).strip()[:120]
    finally:
        os.unlink(tp)
    return {"pass": ok, "detail": "PASS" if ok else err, **_timings(d, wall)}


def _test_async_concurrency(api_base: str, model: str, effort: str, api_key: str | None) -> dict:
    """LiveCodeBench style: fix asyncio TokenBucket race & pass live 20-caller stress test."""
    prompt = (
        "Write a thread/task-safe Python `asyncio` `TokenBucket(rate: float, capacity: int)` using `asyncio.Lock` "
        "and `time.monotonic()` with `async def acquire(self)` so 20 concurrent calls at `rate=20/s, capacity=2` "
        "take at least `0.85s`. Include `async def main()` that runs the 20 concurrent calls, asserts elapsed >= 0.85, "
        "and prints PASS, ending with `asyncio.run(main())`. Output ONLY runnable Python inside ```python."
    )
    t0 = time.time()
    d = _chat(api_base, model, [{"role": "user", "content": prompt}], effort=effort, max_tokens=2048, api_key=api_key)
    wall = time.time() - t0
    code = _extract_code((d["choices"][0]["message"].get("content") or ""), "python")
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        tp = tf.name
    try:
        p = subprocess.run(["python3", tp], capture_output=True, text=True, timeout=15)
        ok = (p.returncode == 0 and "PASS" in p.stdout and "Lock" in code)
        err = "" if ok else (p.stderr or p.stdout).strip()[:120]
    except subprocess.TimeoutExpired:
        ok, err = False, "TIMEOUT"
    finally:
        os.unlink(tp)
    return {"pass": ok, "detail": "PASS" if ok else err, **_timings(d, wall)}


def _test_bfcl_tool_calling(api_base: str, model: str, effort: str, api_key: str | None) -> dict:
    """BFCL style: verify exact structured tool calling + typed arguments."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "deploy_service",
                "description": "Deploy a containerized service to a region with replica count and memory cap.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service": {"type": "string"},
                        "region": {"type": "string", "enum": ["us-east-1", "eu-west-1", "ap-northeast-1"]},
                        "replicas": {"type": "integer"},
                        "memory_mb": {"type": "integer"},
                        "canary": {"type": "boolean"},
                    },
                    "required": ["service", "region", "replicas", "memory_mb"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "delete_cluster",
                "description": "Permanently delete a cluster.",
                "parameters": {"type": "object", "properties": {"cluster": {"type": "string"}}, "required": ["cluster"]},
            },
        },
    ]
    prompt = "Deploy the 'billing-api' service to eu-west-1 with 3 replicas, 2048 MB RAM, and canary rollout enabled."
    t0 = time.time()
    d = _chat(api_base, model, [{"role": "user", "content": prompt}], effort=effort, max_tokens=512, tools=tools, api_key=api_key)
    wall = time.time() - t0
    msg = d["choices"][0]["message"]
    tcs = msg.get("tool_calls") or []
    ok, detail = False, "no tool call"
    if tcs:
        fn = tcs[0].get("function") or {}
        name = fn.get("name")
        try:
            a = json.loads(fn.get("arguments") or "{}")
            ok = (
                name == "deploy_service"
                and a.get("service") == "billing-api"
                and a.get("region") == "eu-west-1"
                and int(a.get("replicas", -1)) == 3
                and int(a.get("memory_mb", -1)) == 2048
                and bool(a.get("canary")) is True
            )
            detail = "exact tool+args" if ok else f"got {name}({a})"
        except Exception as e:
            detail = f"bad JSON: {e}"
    return {"pass": ok, "detail": detail, **_timings(d, wall)}


def _test_needle_haystack(api_base: str, model: str, effort: str, api_key: str | None) -> dict:
    """Long-context retrieval (~4,500 tokens): exact secret-free config extraction from noisy logs."""
    filler = "[INFO] worker=node-04 latency_ms=14.2 status=200 cache=HIT region=eu-west-1 queue_depth=3\n"
    needle = "[CONFIG] PRIMARY_SHARD_PORT=7429 BACKUP_TOKEN=ORBIT-9941-KILO MAX_WIRED_GIB=19.6\n"
    haystack = (filler * 110) + needle + (filler * 110)
    prompt = (
        f"Read the logs below and return ONLY a raw JSON object with keys `port` (int), `token` (str), "
        f"and `wired_gib` (float) extracted from the `[CONFIG]` line:\n\n{haystack}"
    )
    t0 = time.time()
    d = _chat(api_base, model, [{"role": "user", "content": prompt}], effort="off", max_tokens=256, api_key=api_key)
    wall = time.time() - t0
    txt = _extract_code(d["choices"][0]["message"].get("content") or "", "json")
    ok, detail = False, txt[:80]
    try:
        m = re.search(r"\{.*\}", txt, re.S)
        obj = json.loads(m.group(0) if m else txt)
        ok = (int(obj.get("port", 0)) == 7429 and obj.get("token") == "ORBIT-9941-KILO" and abs(float(obj.get("wired_gib", 0)) - 19.6) < 0.05)
        detail = "exact needle" if ok else f"got {obj}"
    except Exception as e:
        detail = f"parse err: {e}"
    return {"pass": ok, "detail": detail, **_timings(d, wall)}


def _test_iac_security(api_base: str, model: str, effort: str, api_key: str | None) -> dict:
    """DevOps / Terraform compliance check."""
    prompt = (
        "Write concise valid Terraform HCL defining: an `aws_vpc`, an `aws_security_group` allowing ONLY TCP 443 "
        "from 0.0.0.0/0 (NO SSH 22), an `aws_s3_bucket` with `aws_s3_bucket_public_access_block` and "
        "`aws_s3_bucket_server_side_encryption_configuration`, and `output \"vpc_id\"`. Output ONLY HCL in ```hcl."
    )
    t0 = time.time()
    d = _chat(api_base, model, [{"role": "user", "content": prompt}], effort=effort, max_tokens=2048, api_key=api_key)
    wall = time.time() - t0
    code = _extract_code(d["choices"][0]["message"].get("content") or "", "hcl")
    checks = {
        "braces": code.count("{") == code.count("}") and code.count("{") >= 6,
        "vpc": "aws_vpc" in code,
        "443": "443" in code,
        "no_ssh": not bool(re.search(r"from_port\s*=\s*22\b", code)),
        "s3_sec": "aws_s3_bucket_public_access_block" in code and "aws_s3_bucket_server_side_encryption_configuration" in code,
        "output": "vpc_id" in code and "output " in code,
    }
    ok = all(checks.values())
    missing = [k for k, v in checks.items() if not v]
    return {"pass": ok, "detail": "all 6 checks" if ok else f"missed: {missing}", **_timings(d, wall)}


def _test_visual_svg(api_base: str, model: str, effort: str, api_key: str | None) -> dict:
    """Visual coding check: concise valid XML animated SVG."""
    prompt = (
        "Generate a clean, concise self-contained animated SVG (`viewBox='0 0 400 260'`, <= 70 lines) of a futuristic "
        "neon rocket lifting off with glowing exhaust flame animation (`@keyframes` or `<animateTransform>`) and "
        "twinkling stars. Output ONLY valid `<svg>...</svg>` inside ```svg."
    )
    t0 = time.time()
    d = _chat(api_base, model, [{"role": "user", "content": prompt}], effort="off", max_tokens=2048, api_key=api_key)
    wall = time.time() - t0
    code = _extract_code(d["choices"][0]["message"].get("content") or "", "svg")
    m = re.search(r"<svg\b.*</svg>", code, re.S | re.I)
    if m:
        code = m.group(0)
    xml_ok = False
    try:
        ET.fromstring(code)
        xml_ok = True
    except Exception:
        pass
    has_anim = any(k in code for k in ("@keyframes", "<animate", "animateTransform"))
    shapes = len(re.findall(r"<(path|circle|ellipse|rect|line|polygon|polyline)\b", code))
    ok = xml_ok and has_anim and shapes >= 8
    return {"pass": ok, "detail": f"xml={xml_ok} anim={has_anim} shapes={shapes}", **_timings(d, wall)}


SUITE = [
    ("terminal_debug", "Terminal-Bench Debug", _test_terminal_debug),
    ("async_concurrency", "LiveCodeBench Async", _test_async_concurrency),
    ("tool_bfcl", "BFCL Tool Calling", _test_bfcl_tool_calling),
    ("needle_context", "Long-Context Needle", _test_needle_haystack),
    ("iac_security", "Terraform Security", _test_iac_security),
    ("visual_svg", "Animated SVG XML", _test_visual_svg),
]


def show_leaderboard():
    if not EVAL_LOG.is_file():
        console.print("[yellow]No eval runs saved yet. Run `localcoder eval` first.[/]")
        return
    rows = [json.loads(l) for l in EVAL_LOG.read_text().splitlines() if l.strip()]
    t = Table(title="LocalCoder Intelligence & Speed Leaderboard (Artificial-Analysis Style)", box=box.ROUNDED)
    t.add_column("Model / Quant", style="bold cyan")
    t.add_column("Effort", style="dim")
    t.add_column("Index (0-100)", justify="right", style="bold green")
    t.add_column("Passed", justify="right")
    t.add_column("Avg Gen tok/s", justify="right", style="bold yellow")
    t.add_column("Avg PP tok/s", justify="right")
    t.add_column("Peak Wired", justify="right")
    t.add_column("Time", style="dim")
    for r in sorted(rows, key=lambda x: (-x.get("index_score", 0), -x.get("avg_gen_tok_s", 0))):
        t.add_row(
            str(r.get("model", ""))[:32],
            str(r.get("effort", "")),
            f"{r.get('index_score', 0):.1f}",
            str(r.get("passed", "")),
            f"{r.get('avg_gen_tok_s', 0):.1f}",
            f"{r.get('avg_pp_tok_s', 0):.1f}",
            f"{r.get('peak_wired_gib', 0):.1f} GiB",
            str(r.get("time", ""))[:16],
        )
    console.print(t)


def run_eval_cli(argv: list[str]):
    import argparse

    p = argparse.ArgumentParser(prog="localcoder eval", description="Terminal-Bench + Local Intelligence Index")
    p.add_argument("--api", default=None, help="OpenAI-compatible base URL")
    p.add_argument("-m", "--model", default=None, help="Model ID")
    p.add_argument("--label", default=None, help="Display label (e.g. Qwen4-UD-IQ3_XXS)")
    p.add_argument("--effort", default="low", choices=["off", "low", "high", "xhigh"], help="Reasoning effort")
    p.add_argument("--compare", action="store_true", help="Show leaderboard of past runs")
    args = p.parse_args(argv)

    if args.compare:
        show_leaderboard()
        return

    api_base = args.api
    model = args.model
    if not api_base:
        for url in ("http://127.0.0.1:8897/v1", "http://127.0.0.1:8089/v1", "http://127.0.0.1:11434/v1"):
            try:
                with urllib.request.urlopen(f"{url}/models", timeout=2) as r:
                    data = json.loads(r.read())
                ids = [m.get("id") for m in data.get("data", []) if m.get("id")]
                if ids:
                    api_base = url
                    model = model or ids[0]
                    break
            except Exception:
                continue
    if not api_base or not model:
        console.print("[red]No running local LLM found on :8897, :8089, or :11434. Start one first (e.g. `localcoder qwen4`).[/]")
        return

    label = args.label or model
    console.print(Panel(f"[bold cyan]LocalCoder Intelligence Eval[/]\nModel: [bold]{label}[/]  ·  API: {api_base}  ·  Effort: {args.effort}", box=box.ROUNDED))

    results = {}
    peak_wired = _wired_gib()
    t = Table(box=box.SIMPLE_HEAVY)
    t.add_column("Benchmark", style="bold")
    t.add_column("Result")
    t.add_column("Gen tok/s", justify="right")
    t.add_column("PP tok/s", justify="right")
    t.add_column("Wall", justify="right")
    t.add_column("Detail", style="dim")

    for key, title, fn in SUITE:
        console.print(f"  [dim]Running {title}...[/]", end="\r")
        try:
            r = fn(api_base, model, args.effort, os.environ.get("LOCALCODER_API_KEY"))
        except Exception as e:
            r = {"pass": False, "detail": str(e)[:120], "wall_s": 0.0, "gen_tok_s": 0.0, "pp_tok_s": 0.0, "pred_n": 0}
        peak_wired = max(peak_wired, _wired_gib())
        results[key] = r
        badge = "[bold green]PASS[/]" if r["pass"] else "[bold red]FAIL[/]"
        t.add_row(title, badge, f"{r['gen_tok_s']:.1f}", f"{r['pp_tok_s']:.1f}", f"{r['wall_s']:.1f}s", str(r["detail"])[:48])

    console.print(t)
    n_pass = sum(1 for r in results.values() if r["pass"])
    avg_tg = round(sum(r["gen_tok_s"] for r in results.values()) / len(SUITE), 2)
    pp_vals = [r["pp_tok_s"] for r in results.values() if r["pp_tok_s"] > 0]
    avg_pp = round(sum(pp_vals) / len(pp_vals), 1) if pp_vals else 0.0
    # Composite index: 80% accuracy + 20% speed efficiency (capped at 40 tok/s = full speed points)
    index_score = round((n_pass / len(SUITE)) * 80.0 + min(1.0, avg_tg / 40.0) * 20.0, 1)

    rec = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": label,
        "api": api_base,
        "effort": args.effort,
        "passed": f"{n_pass}/{len(SUITE)}",
        "index_score": index_score,
        "avg_gen_tok_s": avg_tg,
        "avg_pp_tok_s": avg_pp,
        "peak_wired_gib": peak_wired,
        "tasks": results,
    }
    EVAL_LOG.parent.mkdir(parents=True, exist_ok=True)
    with EVAL_LOG.open("a") as f:
        f.write(json.dumps(rec) + "\n")

    console.print(
        Panel(
            f"[bold green]LocalCoder Intelligence Index: {index_score}/100[/]  "
            f"([bold]{n_pass}/{len(SUITE)}[/] passed · [bold yellow]{avg_tg} tok/s[/] gen · "
            f"{avg_pp} tok/s pp · peak wired [bold]{peak_wired} GiB[/])\n"
            f"[dim]Saved to {EVAL_LOG} — run `localcoder eval --compare` for the full leaderboard.[/]",
            box=box.ROUNDED,
        )
    )
