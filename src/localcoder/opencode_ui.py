"""OpenCode x Hermes sleek interactive TUI & inline autocomplete engine for LK (LocalKoder) v0.5.

Provides:
  - Minimalist OpenCode-inspired session header & live hardware/bandwidth/stack strip
  - Inline dropdown autocomplete (`build_inline_completions`) for:
      * /model <provider>/<model> (provider dropdown filter + live/pre-tested models + tok/s badges)
      * /quants <repo_id> (pre-tested + recently searched HuggingFace GGUF repos)
      * /remote modal|runpod|status|login|down <repo:quant>
      * /compat all|coding|reasoning|vision|fast|moe
  - All-in-one interactive `Ctrl+P` / `/model` modal with:
      * Category tabs (`All | Pre-Tested | Local | HuggingFace | Remote GPU | Cloud API`)
      * Provider dropdown filter pill bar (`Ctrl+F` or typing `modal/` / `@runpod`)
      * Use-case filter (`Ctrl+U`: `all | coding | reasoning | vision | fast | moe`)
      * Live online HuggingFace GGUF search RIGHT INSIDE the modal (`Ctrl+S` or bottom search row)
      * Seamless drill-down into interactive Quant + Target picker (`↑/↓` quants, `L` Local / `M` Modal / `R` RunPod)
  - llmfit-style 4D hardware compatibility leaderboard (`render_compat_table`)
"""
from __future__ import annotations

import shutil
import sys
from typing import Any

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from localcoder.engine.catalog import (
    PRETESTED_MODELS,
    PROVIDER_LIST,
    get_recent_hf_repos,
    list_picker_entries,
    search_hf_gguf,
    survey_hf_quants,
)
from localcoder.engine.hardware import get_hardware_profile, get_live_memory
from localcoder.engine.remote_gpu import get_remote_status
from localcoder.engine.stack import load_stack

TABS = ("All", "Pre-Tested", "Local", "HuggingFace", "Remote GPU", "Cloud API")
PROVIDER_FILTERS = (
    "all",
    "local",
    "ollama",
    "huggingface",
    "modal",
    "runpod",
    "openrouter",
    "openai",
    "anthropic",
    "gemini",
)
USE_CASE_FILTERS = ("all", "coding", "reasoning", "vision", "medical", "gemma", "mistral", "fast", "moe")


def fuzzy_filter_entries(
    entries: list[dict[str, Any]],
    query: str = "",
    tab: str = "All",
    provider_filter: str = "all",
    use_case: str = "all",
) -> list[dict[str, Any]]:
    """Fast multi-token fuzzy filter supporting category tab, provider dropdown filter, and use-case filter."""
    raw_q = (query or "").strip().lower()
    # Inline provider shorthand inside query: e.g. "@modal qwen4" or "modal/qwen4" or "provider:runpod"
    eff_provider = (provider_filter or "all").lower()
    q_tokens: list[str] = []
    for tok in raw_q.split():
        if tok.startswith("@") and tok[1:] in PROVIDER_FILTERS:
            eff_provider = tok[1:]
            continue
        if tok.startswith("provider:") and tok.split(":", 1)[1] in PROVIDER_FILTERS:
            eff_provider = tok.split(":", 1)[1]
            continue
        if "/" in tok:
            head, tail = tok.split("/", 1)
            head_norm = "huggingface" if head == "hf" else head
            if head_norm in PROVIDER_FILTERS and head_norm != "all":
                eff_provider = head_norm
                if tail:
                    q_tokens.append(tail)
                continue
        q_tokens.append(tok)

    want_uc = (use_case or "all").lower()
    out: list[dict[str, Any]] = []
    for e in entries:
        if tab != "All" and e.get("tab") != tab:
            continue
        if eff_provider != "all" and (e.get("provider") or "").lower() != eff_provider:
            continue
        if want_uc != "all":
            ucs = [u.lower() for u in (e.get("use_cases") or [])]
            if want_uc not in ucs:
                continue
        if not q_tokens:
            out.append(e)
            continue
        hay = " ".join(
            str(e.get(k) or "") for k in ("id", "label", "provider", "model", "repo_id", "quant", "badge", "short_note", "meta", "tab")
        ).lower()
        if all(tok in hay for tok in q_tokens):
            out.append(e)
    return out


def build_inline_completions(
    text_before_cursor: str,
    slash_commands: dict[str, str],
    entries: list[dict[str, Any]] | None = None,
    cwd: str | None = None,
) -> list[tuple[str, int, str, str]]:
    """Pure completion generator returning `(insert_text, start_position, label, meta)` tuples.

    Powers prompt_toolkit dropdown autocomplete for:
      - `@path` OpenCode-style workspace file attachment anywhere in the prompt
      - `/` top-level slash commands
      - `/model <provider>/<model>` (provider dropdown + fuzzy model suggestions with fit & tok/s)
      - `/quants <repo_id>` (pre-tested + recent HF repos)
      - `/remote <subcmd> <repo:quant>` (modal / runpod / status / login / down)
      - `/compat <use_case>` (all / coding / reasoning / vision / medical / gemma / mistral / fast / moe)
    """
    text = text_before_cursor or ""
    # 0) OpenCode-style `@file` autocomplete anywhere in the prompt!
    import re as _re
    from pathlib import Path as _Path

    m_at = _re.search(r"(?:^|\s)@([A-Za-z0-9_./-]*)$", text)
    if m_at and not text.startswith("/"):
        from localcoder.engine.harness import list_workspace_files_for_at

        frag = m_at.group(1)
        root = _Path(cwd) if cwd else _Path.cwd()
        files = list_workspace_files_for_at(root, query=frag, limit=14)
        return [(f"@{f}", -(len(frag) + 1), f"@{f}", "Attach workspace file") for f in files]

    if not text.startswith("/"):
        return []

    # 1) Top-level slash command name (no space yet)
    if " " not in text:
        low = text.lower()
        out = []
        for cmd, desc in slash_commands.items():
            if low in cmd.lower() or cmd.startswith(text):
                out.append((cmd, -len(text), cmd, desc))
        return out

    head, rest = text.split(" ", 1)
    cmd_low = head.lower()
    arg_low = rest.lower()

    # 2) `/model ...` or `/models ...`: provider dropdown + fuzzy models
    if cmd_low in ("/model", "/models"):
        pool = entries if entries is not None else list_picker_entries(include_live=False)
        out: list[tuple[str, int, str, str]] = []
        # If user hasn't typed `/` inside arg yet, surface provider dropdown pills first!
        if "/" not in rest:
            for prov, desc in PROVIDER_LIST:
                if not arg_low or arg_low in prov or arg_low in desc.lower():
                    out.append((f"{prov}/", -len(rest), f"{prov}/", f"Filter provider · {desc}"))
            # Also surface top matching models right below providers
            for e in fuzzy_filter_entries(pool, query=rest)[:10]:
                out.append((e["id"], -len(rest), e["id"], f"[{e['badge']}] {e['meta']}"))
            return out
        # User typed `<provider>/<partial>` -> filter models for that exact provider!
        prov_part, mod_part = rest.split("/", 1)
        prov_norm = "huggingface" if prov_part.lower() == "hf" else prov_part.lower()
        matched = fuzzy_filter_entries(pool, query=mod_part, provider_filter=prov_norm)
        for e in matched[:14]:
            out.append((e["id"], -len(rest), e["id"], f"[{e['badge']}] {e['meta']}"))
        # For modal/runpod/local/huggingface, also offer pre-tested repos with provider prefix
        if prov_norm in ("local", "modal", "runpod", "huggingface"):
            seen_ids = {x[0] for x in out}
            for pm in PRETESTED_MODELS:
                cand_q = (
                    "UD-Q4_K_XL" if prov_norm == "modal" and pm["size_gb"] > 18
                    else ("UD-Q5_K_M" if prov_norm == "runpod" and pm["size_gb"] < 35 else pm["recommended_quant"])
                )
                cid = f"{prov_part}/{pm['repo_id']}" + ("" if prov_norm == "huggingface" else f":{cand_q}")
                if cid in seen_ids:
                    continue
                if not mod_part or mod_part.lower() in pm["repo_id"].lower() or mod_part.lower() in pm["alias"]:
                    out.append((cid, -len(rest), cid, pm["tag"]))
        return out[:18]

    # 3) `/quants <repo_id>`
    if cmd_low == "/quants":
        out = []
        seen: set[str] = set()
        for r in get_recent_hf_repos():
            rid = r["repo_id"]
            if rid not in seen and (not arg_low or arg_low in rid.lower()):
                seen.add(rid)
                out.append((rid, -len(rest), rid, f"Recent HF · {r['downloads']:,} dl"))
        for pm in PRETESTED_MODELS:
            rid = pm["repo_id"]
            if rid not in seen and (not arg_low or arg_low in rid.lower() or arg_low in pm["alias"]):
                seen.add(rid)
                out.append((rid, -len(rest), rid, f"Pre-Tested · {pm['tag']}"))
        return out[:14]

    # 4) `/compat <use_case>`
    if cmd_low == "/compat":
        out = []
        uc_desc = {
            "all": "All pre-tested verified models ranked by 4D score",
            "coding": "Best agentic & code-editing models for this machine",
            "reasoning": "Chain-of-thought & complex reasoning models",
            "vision": "Multimodal image + scanner + UI understanding models",
            "medical": "Google MedGemma 2 medical imaging/audio/FHIR models (research only)",
            "gemma": "Full Google Gemma 4 / MedGemma 2 / Gemma 3 local family",
            "fast": "High tok/s snappy daily drivers",
            "moe": "Sparse Mixture-of-Experts (high tok/s per GB)",
        }
        for uc in USE_CASE_FILTERS:
            if not arg_low or arg_low in uc:
                out.append((uc, -len(rest), uc, uc_desc.get(uc, "")))
        return out

    # 5) `/remote <subcommand> [repo:quant]`
    if cmd_low == "/remote":
        subs = [
            ("status", "Show active remote pods, Modal URLs & detected provider keys"),
            ("modal", "Deploy/connect Modal Serverless GPU ($30/mo free credits, scale-to-zero)"),
            ("runpod", "Launch GGUF on RunPod GPU with hard auto-terminate budget"),
            ("login", "Save provider key securely (chmod 0600 ~/.localcoder/keys.json)"),
            ("down", "Terminate all tracked remote GPU pods immediately"),
        ]
        if " " not in rest:
            return [(s, -len(rest), s, d) for s, d in subs if not arg_low or arg_low in s]
        sub, sub_arg = rest.split(" ", 1)
        sub_low = sub.lower()
        if sub_low in ("modal", "runpod"):
            out = []
            for pm in PRETESTED_MODELS:
                q = "UD-Q4_K_XL" if sub_low == "modal" and pm["size_gb"] > 18 else (
                    "UD-Q5_K_M" if sub_low == "runpod" and pm["size_gb"] < 35 else pm["recommended_quant"]
                )
                val = f"{pm['repo_id']}:{q}"
                if not sub_arg.strip() or sub_arg.strip().lower() in val.lower() or sub_arg.strip().lower() in pm["alias"]:
                    out.append((val, -len(sub_arg), val, pm["tag"]))
            return out[:12]
        if sub_low == "login":
            return [
                (p, -len(sub_arg), p, f"Save {p} credential (mode 0600)")
                for p in ("modal", "runpod", "openrouter", "openai", "anthropic", "gemini")
                if not sub_arg.strip() or sub_arg.strip().lower() in p
            ]
        return []

    return []


def render_opencode_header(
    console: Console,
    model_id: str,
    api_base: str,
    ctx_tokens: int = 32768,
    effort: str = "auto",
    cwd: str = "",
    agent_mode: str = "build",
) -> None:
    """Render a crisp, low-clutter OpenCode x Hermes welcome banner & status header."""
    hw = get_hardware_profile()
    mem = get_live_memory()
    stack = load_stack()

    if not api_base:
        mode_badge = "[bold yellow]○ NO MODEL[/]"
    elif any(h in (api_base or "").lower() for h in ("127.0.0.1", "localhost", "0.0.0.0")):
        mode_badge = "[bold green]● LOCAL[/]"
    else:
        mode_badge = "[bold cyan]● REMOTE[/]"
    amode = (agent_mode or "build").lower()
    amode_badge = "[bold magenta]◇ PLAN[/]" if amode == "plan" else "[bold cyan]● BUILD[/]"
    ctx_k = f"{ctx_tokens // 1024}K" if ctx_tokens >= 1024 else str(ctx_tokens)

    line1 = (
        f"[bold cyan]◆ LK · LocalKoder[/]  {mode_badge}  {amode_badge}  "
        f"[bold white]{model_id}[/]  [dim]· {ctx_k} ctx · effort:{effort}[/]"
    )
    mem_str = (
        f"wired {mem['wired_gib']:.1f}G · swap {mem['swap_gib']:.1f}G · disk {mem['disk_free_gib']:.0f}G"
        if mem["wired_gib"] > 0
        else f"disk {mem['disk_free_gib']:.0f}G"
    )
    bw = int(round(hw.get("bandwidth_gbps", 0)))
    bw_str = f" · {bw} GB/s" if bw else ""
    line2 = f"[dim]{hw['chip']} ({hw['total_ram_gb']}G{bw_str} · {hw['gpu_budget_gb']}G GPU)  ·  {mem_str}[/]"
    if cwd:
        line2 += f"\n[dim]cwd: {cwd}[/]"

    routes = []
    for mod in ("llm", "image", "audio", "video"):
        info = stack.get(mod)
        if isinstance(info, dict) and info.get("backend"):
            routes.append(f"{mod}:{info['backend']}")
    if routes:
        line2 += f"\n[dim]stack: {' · '.join(routes)}[/]"

    line3 = (
        "[dim]Ctrl+P /model  ·  /web Studio UI  ·  /plan /build  ·  "
        "/compat  ·  /remote  ·  /skills  ·  /memory  ·  @file[/]"
    )
    console.print(
        Panel(
            f"{line1}\n{line2}\n{line3}",
            border_style="#334155",
            box=box.ROUNDED,
            padding=(0, 2),
        )
    )


def _pad_cell(text: str, width: int, align: str = "<") -> str:
    s = str(text or "")
    if len(s) > width:
        s = (s[: max(1, width - 1)] + "…") if width > 1 else s[:width]
    if align == ">":
        return s.rjust(width)
    return s.ljust(width)


def _modal_width() -> int:
    cols = shutil.get_terminal_size((108, 30)).columns
    return max(78, min(cols - 2, 114))


def open_quant_picker(
    repo_id: str,
    console: Console | None = None,
    ctx: int = 32768,
    budget_gb: float | None = None,
) -> dict[str, Any] | None:
    """Interactive quant + execution target picker (`↑/↓` quants, `Enter` auto-best, `L` Local, `M` Modal, `R` RunPod)."""
    con = console or Console()
    con.print(f"  [dim]Fetching GGUF quants & 4D compatibility scores for {repo_id}...[/]")
    survey = survey_hf_quants(repo_id, ctx=ctx, budget_gb=budget_gb)
    if survey.get("error"):
        con.print(f"  [red]Quant survey error: {survey['error']}[/]")
        return None
    rows = survey.get("rows") or []
    if not rows:
        con.print(f"  [yellow]No standalone .gguf files found in {repo_id}.[/]")
        return None

    rec = survey.get("recommended")
    default_idx = 0
    if rec:
        for i, r in enumerate(rows):
            if r["quant"] == rec["quant"]:
                default_idx = i
                break

    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        render_quant_survey(con, survey)
        best = rec or rows[0]
        target = best["best_target"] if best["verdict"] == "over" else "local"
        return {
            "provider": target,
            "model": repo_id,
            "repo_id": repo_id,
            "quant": best["quant"],
            "id": f"{target}/{repo_id}:{best['quant']}",
            "api_base": None,
            "ctx": ctx,
            "fit": best,
        }

    try:
        from prompt_toolkit.application import Application
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.layout import Dimension, HSplit, Layout, Window
        from prompt_toolkit.layout.controls import FormattedTextControl
        from prompt_toolkit.styles import Style
        from prompt_toolkit.widgets import Frame
    except Exception:
        render_quant_survey(con, survey)
        return None

    state = {"cursor": default_idx, "result": None}
    modal_w = _modal_width()
    inner_w = modal_w - 2

    def _render_hdr():
        mm = f" · mmproj +{survey['mmproj_gb']}G" if survey.get("mmproj_gb") else ""
        moe = " · MoE" if survey.get("is_moe") else ""
        left_a = " ◆ LK  "
        left_b = f"{repo_id}"
        right = f"{survey['chip']} · {survey['budget_gb']}G GPU{mm}{moe} "
        gap = max(2, inner_w - len(left_a) - len(left_b) - len(right))
        return [
            ("class:brand", left_a),
            ("class:title", left_b),
            ("class:dim", " " * gap + right),
        ]

    def _render_rows():
        max_rows = 12
        start = max(0, state["cursor"] - max_rows + 3)
        end = min(len(rows), start + max_rows)
        w_q, w_sz, w_pk, w_sp, w_fit = 15, 6, 6, 7, 11
        fixed = 3 + w_q + 1 + w_sz + 2 + w_pk + 2 + w_sp + 2 + w_fit + 2
        w_note = max(12, inner_w - fixed)

        hdr = (
            f"   {_pad_cell('Quant', w_q)} {_pad_cell('Size', w_sz, '>')}  "
            f"{_pad_cell('Peak', w_pk, '>')}  {_pad_cell('Speed', w_sp, '>')}  "
            f"{_pad_cell('Fit', w_fit)}  {_pad_cell('Notes', w_note)}\n"
        )
        lines: list[tuple[str, str]] = [("class:hdr", hdr)]
        for idx in range(start, end):
            r = rows[idx]
            sel = idx == state["cursor"]
            prefix = " ▸ " if sel else "   "
            rcls = "class:row.selected" if sel else "class:row"
            shards = f" ({r['shards']}sh)" if r["shards"] > 1 else ""
            qcol = _pad_cell(f"{r['quant']}{shards}", w_q)
            bbase = {
                "ok": "green",
                "warn": "yellow",
                "mmap": "cyan",
                "over": "red",
            }.get(r["verdict"], "dim")
            vcls = f"class:badge.{bbase}.sel" if sel else f"class:badge.{bbase}"
            dot = {"ok": "●", "warn": "◐", "mmap": "◈", "over": "↗"}.get(r["verdict"], "○")
            fit_s = _pad_cell(f"{dot} {r['fit_label']} {r['score_4d']}", w_fit)
            tps_s = _pad_cell(f"~{r['est_tps']:.0f} t/s" if r["verdict"] != "over" else "cloud", w_sp, ">")
            star = " * best" if rec and r["quant"] == rec["quant"] else ""
            note = _pad_cell((r["cloud_hint"] or "Local ready") + star, w_note)
            sz_s = _pad_cell(f"{r['size_gb']:.1f}G", w_sz, ">")
            pk_s = _pad_cell(f"{r['peak_gb']:.1f}G", w_pk, ">")
            lines.append((rcls, f"{prefix}{qcol} {sz_s}  {pk_s}  {tps_s}  "))
            lines.append((vcls, fit_s))
            lines.append((rcls if sel else "class:meta", f"  {note}\n"))
        if len(rows) > max_rows:
            lines.append(("class:dim", f"   Showing {start+1}-{end} of {len(rows)} quants"))
        return lines

    def _render_footer():
        return [
            ("class:key", " Enter "), ("class:dim", "best target  "),
            ("class:key", "L "), ("class:dim", "Local  "),
            ("class:key", "M "), ("class:dim", "Modal ($30/mo Free)  "),
            ("class:key", "R "), ("class:dim", "RunPod  "),
            ("class:key", "Esc "), ("class:dim", "back"),
        ]

    def _finish(target: str):
        r = rows[state["cursor"]]
        prov = target
        if prov == "auto":
            prov = r["best_target"] if r["verdict"] == "over" else "local"
        state["result"] = {
            "provider": prov,
            "model": repo_id,
            "repo_id": repo_id,
            "quant": r["quant"],
            "id": f"{prov}/{repo_id}:{r['quant']}",
            "api_base": None,
            "ctx": ctx,
            "fit": r,
            "action_kind": "quant_selected",
        }

    kb = KeyBindings()

    @kb.add("escape")
    @kb.add("c-c")
    @kb.add("backspace")
    def _cancel(event):
        state["result"] = None
        event.app.exit()

    @kb.add("up")
    @kb.add("k")
    def _up(event):
        state["cursor"] = (state["cursor"] - 1) % len(rows)

    @kb.add("down")
    @kb.add("j")
    def _down(event):
        state["cursor"] = (state["cursor"] + 1) % len(rows)

    @kb.add("enter")
    def _enter(event):
        _finish("auto")
        event.app.exit()

    @kb.add("l")
    @kb.add("L")
    def _pick_local(event):
        _finish("local")
        event.app.exit()

    @kb.add("r")
    @kb.add("R")
    def _pick_runpod(event):
        _finish("runpod")
        event.app.exit()

    @kb.add("m")
    @kb.add("M")
    def _pick_modal(event):
        _finish("modal")
        event.app.exit()

    style = Style.from_dict({
        "frame.border": "#334155",
        "frame.label": "#94a3b8 bold",
        "brand": "#38bdf8 bold",
        "title": "#f8fafc bold",
        "hdr": "#64748b bold",
        "key": "#38bdf8 bold",
        "row.selected": "bg:#1e293b #f8fafc bold",
        "row": "#cbd5e1",
        "meta": "#64748b",
        "dim": "#64748b",
        "badge.green": "#34d399 bold",
        "badge.green.sel": "bg:#1e293b #34d399 bold",
        "badge.cyan": "#38bdf8 bold",
        "badge.cyan.sel": "bg:#1e293b #38bdf8 bold",
        "badge.yellow": "#fbbf24 bold",
        "badge.yellow.sel": "bg:#1e293b #fbbf24 bold",
        "badge.red": "#f87171 bold",
        "badge.red.sel": "bg:#1e293b #f87171 bold",
        "badge.dim": "#64748b",
        "badge.dim.sel": "bg:#1e293b #94a3b8",
    })
    body = HSplit([
        Window(FormattedTextControl(_render_hdr), height=1),
        Window(height=1, char="─", style="class:frame.border"),
        Window(FormattedTextControl(_render_rows), height=14),
        Window(height=1, char="─", style="class:frame.border"),
        Window(FormattedTextControl(_render_footer), height=1),
    ])
    layout = Layout(Frame(body, title=" Quant & Target ", width=Dimension(max=modal_w)))
    Application(layout=layout, key_bindings=kb, style=style, full_screen=False, erase_when_done=True).run()
    return state["result"]


def open_model_picker(
    entries: list[dict[str, Any]] | None = None,
    current_model: str = "",
    console: Console | None = None,
    allow_quant_drilldown: bool = True,
    subtitle: str = "",
) -> dict[str, Any] | None:
    """OpenCode-style all-in-one fuzzy picker: category tabs + provider dropdown filter + use-case filter + live HF search + quant drill-down."""
    con = console or Console()
    all_entries = list(entries) if entries is not None else list_picker_entries(include_live=True)
    if not all_entries:
        con.print("  [yellow]No models found.[/]")
        return None

    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return _numbered_fallback_picker(all_entries, con)

    try:
        from prompt_toolkit.application import Application
        from prompt_toolkit.buffer import Buffer
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.layout import Dimension, HSplit, Layout, Window
        from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
        from prompt_toolkit.styles import Style
        from prompt_toolkit.widgets import Frame
    except Exception:
        return _numbered_fallback_picker(all_entries, con)

    hw = get_hardware_profile()
    modal_w = _modal_width()
    inner_w = modal_w - 2

    state: dict[str, Any] = {
        "tab_idx": 0,
        "prov_idx": 0,
        "uc_idx": 0,
        "cursor": 0,
        "result": None,
        "status_msg": subtitle or "",
        "hf_entries": [],
        "drill_repo": None,
    }
    search_buf = Buffer(multiline=False)

    def _combined_entries() -> list[dict[str, Any]]:
        return state["hf_entries"] + all_entries

    def _filtered() -> list[dict[str, Any]]:
        items = fuzzy_filter_entries(
            _combined_entries(),
            query=search_buf.text,
            tab=TABS[state["tab_idx"]],
            provider_filter=PROVIDER_FILTERS[state["prov_idx"]],
            use_case=USE_CASE_FILTERS[state["uc_idx"]],
        )
        # Strictly 1-cell Unicode glyphs only (zero double-width emojis) -> zero terminal redraw ghosting
        q = search_buf.text.strip()
        if q and not q.startswith("@"):
            items = list(items) + [{
                "tab": "HuggingFace",
                "provider": "huggingface",
                "model": q,
                "label": f"Search HF: '{q[:13]}'",
                "repo_id": "",
                "quant": "online",
                "size_str": "live",
                "tps_str": "Ctrl+S",
                "id": f"hf-search:{q}",
                "api_base": None,
                "ctx": 32768,
                "badge": "◆ HF Search",
                "badge_style": "cyan",
                "short_note": "Fetch GGUF repos & score",
                "meta": f"Search HuggingFace Hub live for '{q}' and score every quant against your Mac/GPU",
                "action_kind": "hf_search_trigger",
            }]
        return items

    def _do_hf_search(query: str) -> None:
        q = (query or "").strip()
        if not q:
            state["status_msg"] = "Type a model name first (gemma, medgemma, glm, qwen4), then press Ctrl+S"
            return
        state["status_msg"] = f"Searching HuggingFace GGUFs for '{q}'..."
        res = search_hf_gguf(q, limit=12)
        if not res:
            state["status_msg"] = f"No HuggingFace GGUF repos found for '{q}'."
            return
        if "error" in res[0]:
            state["status_msg"] = f"HF search error: {res[0]['error']}"
            return
        hf_items = []
        for r in res:
            rid = r["repo_id"]
            short = rid.split("/")[-1].replace("-GGUF", "").replace("-gguf", "")[:24]
            dl_s = f"{r['downloads']//1000}K dl" if r["downloads"] >= 1000 else f"{r['downloads']} dl"
            hf_items.append({
                "tab": "HuggingFace",
                "provider": "huggingface",
                "model": rid,
                "label": short,
                "repo_id": rid,
                "quant": "MoE" if r.get("is_moe") else "GGUF",
                "size_str": f"*{r['likes']}",
                "tps_str": dl_s,
                "id": f"hf/{rid}",
                "api_base": None,
                "ctx": 32768,
                "use_cases": ["moe"] if r.get("is_moe") else [],
                "badge": "◆ HF GGUF",
                "badge_style": "cyan",
                "short_note": "Enter to inspect quants",
                "meta": f"{rid}  ({r['downloads']:,} downloads · {r['likes']} likes)",
                "action_kind": "quant_drilldown",
            })
        state["hf_entries"] = hf_items
        state["tab_idx"] = TABS.index("HuggingFace")
        state["prov_idx"] = 0
        state["uc_idx"] = 0
        state["cursor"] = 0
        state["status_msg"] = f"Loaded {len(hf_items)} HuggingFace repos for '{q}' — press Enter to pick quant"

    def _on_text_changed(_):
        state["cursor"] = 0
        if state["status_msg"] == subtitle:
            state["status_msg"] = ""

    search_buf.on_text_changed += _on_text_changed

    def _render_brand_bar():
        left = " ◆ LK · LocalKoder"
        hw_pill = f"{hw['chip']} · {hw['total_ram_gb']}G · {hw['gpu_budget_gb']}G GPU "
        gap = max(2, inner_w - len(left) - len(hw_pill))
        return [
            ("class:brand", left),
            ("class:dim", " " * gap + hw_pill),
        ]

    def _render_tabs():
        out: list[tuple[str, str]] = [("", " ")]
        used = 1
        short_tabs = ("All", "Pre-Tested", "Local", "HF", "Remote", "Cloud")
        for i, label in enumerate(short_tabs):
            piece = f" {label} "
            out.append(("class:tab.active" if i == state["tab_idx"] else "class:tab", piece))
            out.append(("", " "))
            used += len(piece) + 1
        prov = PROVIDER_FILTERS[state["prov_idx"]]
        uc = USE_CASE_FILTERS[state["uc_idx"]]
        if prov != "all":
            p = f" prov:{prov} "
            out.append(("class:pill.active", p))
            out.append(("", " "))
            used += len(p) + 1
        if uc != "all":
            u = f" focus:{uc} "
            out.append(("class:pill.active", u))
            out.append(("", " "))
            used += len(u) + 1
        cnt = f"{len(_filtered())} models "
        gap = max(1, inner_w - used - len(cnt))
        out.append(("class:dim", " " * gap + cnt))
        return out

    def _render_list():
        items = _filtered()
        if not items:
            return [("class:dim", "\n   No matches. Press Ctrl+S to search HuggingFace online, or Ctrl+F to reset filter.\n")]
        if state["cursor"] >= len(items):
            state["cursor"] = max(0, len(items) - 1)
        max_rows = 11
        start = max(0, state["cursor"] - max_rows + 3)
        end = min(len(items), start + max_rows)

        w_lbl, w_q, w_sz, w_tps, w_bdg = 23, 11, 6, 8, 11
        fixed = 3 + w_lbl + 1 + w_q + 1 + w_sz + 2 + w_tps + 2 + w_bdg + 2
        w_note = max(12, inner_w - fixed)

        hdr = (
            f"   {_pad_cell('Model', w_lbl)} {_pad_cell('Quant', w_q)} "
            f"{_pad_cell('Size', w_sz, '>')}  {_pad_cell('Speed', w_tps, '>')}  "
            f"{_pad_cell('Status', w_bdg)}  {_pad_cell('Details', w_note)}\n"
        )
        lines: list[tuple[str, str]] = [("class:hdr", hdr)]
        for idx in range(start, end):
            it = items[idx]
            sel = idx == state["cursor"]
            prefix = " ▸ " if sel else "   "
            rcls = "class:row.selected" if sel else "class:row"
            lbl = _pad_cell(it.get("label") or it["id"], w_lbl)
            qcol = _pad_cell(it.get("quant") or "—", w_q)
            sz = _pad_cell(it.get("size_str") or "—", w_sz, ">")
            tps = _pad_cell(it.get("tps_str") or "—", w_tps, ">")
            badge = _pad_cell(it.get("badge") or "", w_bdg)
            bbase = it.get("badge_style", "dim")
            bcls = f"class:badge.{bbase}.sel" if sel else f"class:badge.{bbase}"
            mark = " *" if current_model and current_model in it["id"] else ""
            snote = _pad_cell(str(it.get("short_note") or it.get("meta") or "") + mark, w_note)
            lines.append((rcls, f"{prefix}{lbl} {qcol} {sz}  {tps}  "))
            lines.append((bcls, badge))
            lines.append((rcls if sel else "class:meta", f"  {snote}\n"))
        return lines

    def _render_detail_and_keys():
        items = _filtered()
        detail = state["status_msg"]
        if not detail and items and 0 <= state["cursor"] < len(items):
            cur = items[state["cursor"]]
            detail = f"{cur.get('repo_id') or cur.get('id')}  ·  {cur.get('meta') or ''}"
        detail = _pad_cell(detail or "", inner_w - 2)
        return [
            ("class:detail", f" {detail}\n"),
            ("class:key", " ↑↓ "), ("class:dim", "move  "),
            ("class:key", "Enter "), ("class:dim", "quants  "),
            ("class:key", "Tab "), ("class:dim", "tabs  "),
            ("class:key", "Ctrl+S "), ("class:dim", "HF online  "),
            ("class:key", "Ctrl+F "), ("class:dim", "provider  "),
            ("class:key", "Ctrl+U "), ("class:dim", "focus  "),
            ("class:key", "Esc "), ("class:dim", "prompt"),
        ]

    kb = KeyBindings()

    @kb.add("escape")
    @kb.add("c-c")
    def _cancel(event):
        state["result"] = None
        state["drill_repo"] = None
        event.app.exit()

    @kb.add("enter")
    def _accept(event):
        items = _filtered()
        if not items or not (0 <= state["cursor"] < len(items)):
            event.app.exit()
            return
        picked = items[state["cursor"]]
        if picked.get("action_kind") == "hf_search_trigger":
            _do_hf_search(picked["model"])
            return
        if allow_quant_drilldown and picked.get("action_kind") == "quant_drilldown" and picked.get("repo_id"):
            state["drill_repo"] = picked["repo_id"]
            state["result"] = picked
            event.app.exit()
            return
        state["result"] = picked
        event.app.exit()

    @kb.add("c-q")
    def _force_quants(event):
        items = _filtered()
        if items and 0 <= state["cursor"] < len(items):
            picked = items[state["cursor"]]
            repo = picked.get("repo_id") or (picked.get("model") if "/" in str(picked.get("model", "")) else "")
            if repo:
                state["drill_repo"] = repo
                state["result"] = picked
                event.app.exit()

    @kb.add("c-s")
    def _hf_search_key(event):
        _do_hf_search(search_buf.text)

    @kb.add("c-f")
    def _cycle_provider(event):
        state["prov_idx"] = (state["prov_idx"] + 1) % len(PROVIDER_FILTERS)
        state["cursor"] = 0

    @kb.add("c-u")
    def _cycle_use_case(event):
        state["uc_idx"] = (state["uc_idx"] + 1) % len(USE_CASE_FILTERS)
        state["cursor"] = 0

    @kb.add("up")
    @kb.add("c-p")
    def _up(event):
        items = _filtered()
        if items:
            state["cursor"] = (state["cursor"] - 1) % len(items)

    @kb.add("down")
    @kb.add("c-n")
    def _down(event):
        items = _filtered()
        if items:
            state["cursor"] = (state["cursor"] + 1) % len(items)

    @kb.add("tab")
    def _next_tab(event):
        state["tab_idx"] = (state["tab_idx"] + 1) % len(TABS)
        state["cursor"] = 0

    @kb.add("s-tab")
    def _prev_tab(event):
        state["tab_idx"] = (state["tab_idx"] - 1) % len(TABS)
        state["cursor"] = 0

    style = Style.from_dict({
        "frame.border": "#334155",
        "frame.label": "#94a3b8 bold",
        "brand": "#38bdf8 bold",
        "tab.active": "bg:#1e293b #38bdf8 bold",
        "tab": "#64748b",
        "pill.active": "bg:#064e3b #34d399 bold",
        "hdr": "#64748b bold",
        "key": "#38bdf8 bold",
        "detail": "#94a3b8",
        "row.selected": "bg:#1e293b #f8fafc bold",
        "row": "#cbd5e1",
        "meta": "#64748b",
        "dim": "#64748b",
        "prompt": "#38bdf8 bold",
        "badge.green": "#34d399 bold",
        "badge.green.sel": "bg:#1e293b #34d399 bold",
        "badge.cyan": "#38bdf8 bold",
        "badge.cyan.sel": "bg:#1e293b #38bdf8 bold",
        "badge.yellow": "#fbbf24 bold",
        "badge.yellow.sel": "bg:#1e293b #fbbf24 bold",
        "badge.red": "#f87171 bold",
        "badge.red.sel": "bg:#1e293b #f87171 bold",
        "badge.magenta": "#c084fc bold",
        "badge.magenta.sel": "bg:#1e293b #c084fc bold",
        "badge.blue": "#60a5fa bold",
        "badge.blue.sel": "bg:#1e293b #60a5fa bold",
        "badge.dim": "#64748b",
        "badge.dim.sel": "bg:#1e293b #94a3b8",
    })

    while True:
        state["drill_repo"] = None
        body = HSplit([
            Window(FormattedTextControl(_render_brand_bar), height=1),
            Window(FormattedTextControl(_render_tabs), height=1),
            Window(height=1, char="─", style="class:frame.border"),
            Window(
                BufferControl(buffer=search_buf),
                height=1,
                get_line_prefix=lambda _ln, _wc: [("class:prompt", " / Filter › ")],
            ),
            Window(height=1, char="─", style="class:frame.border"),
            Window(FormattedTextControl(_render_list), height=12),
            Window(height=1, char="─", style="class:frame.border"),
            Window(FormattedTextControl(_render_detail_and_keys), height=2),
        ])
        layout = Layout(Frame(body, title=" Model Switcher ", width=Dimension(max=modal_w)))
        Application(layout=layout, key_bindings=kb, style=style, full_screen=False, erase_when_done=True).run()
        if state["drill_repo"]:
            q_choice = open_quant_picker(state["drill_repo"], console=con)
            if q_choice is not None:
                return q_choice
            continue
        return state["result"]


def _numbered_fallback_picker(entries: list[dict[str, Any]], console: Console) -> dict[str, Any] | None:
    tbl = Table(show_header=True, header_style="bold", box=box.SIMPLE, padding=(0, 1))
    tbl.add_column("#", justify="right", style="cyan")
    tbl.add_column("Provider / Model")
    tbl.add_column("Status")
    tbl.add_column("Details", style="dim")
    for i, e in enumerate(entries, 1):
        tbl.add_row(str(i), e["id"], f"[{e['badge_style']}]{e['badge']}[/]", e["meta"])
    console.print(tbl)
    try:
        raw = input("  Pick # (Enter to cancel): ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    if raw.isdigit() and 1 <= int(raw) <= len(entries):
        return entries[int(raw) - 1]
    return None


def render_compat_table(console: Console, compat: dict[str, Any]) -> None:
    """Render llmfit-style 4D hardware compatibility leaderboard for this exact machine."""
    hw = compat["hardware"]
    bw = int(round(hw.get("bandwidth_gbps", 0)))
    llmfit_note = " · llmfit detected" if hw.get("has_llmfit") else ""
    tbl = Table(
        title=(
            f"4D Compatibility Matrix — {hw['chip']} "
            f"({hw['total_ram_gb']}G · {bw} GB/s · {compat['budget_gb']}G GPU budget{llmfit_note})"
        ),
        box=box.ROUNDED,
        border_style="bright_black",
        header_style="bold cyan",
    )
    tbl.add_column("Model", style="bold white", no_wrap=True)
    tbl.add_column("Params", justify="right", style="dim", no_wrap=True)
    tbl.add_column("Quant", style="cyan", no_wrap=True)
    tbl.add_column("Size", justify="right", no_wrap=True)
    tbl.add_column("Est tok/s", justify="right", style="green", no_wrap=True)
    tbl.add_column("4D Score", justify="right", no_wrap=True)
    tbl.add_column("Fit", no_wrap=True)
    tbl.add_column("Best Target / Notes", style="dim")

    vcolors = {"ok": "green", "warn": "yellow", "mmap": "cyan", "over": "red"}
    for r in compat.get("rows") or []:
        vc = vcolors.get(r["verdict"], "dim")
        sc = r["scores"]
        sc_color = "green" if sc["composite"] >= 78 else ("yellow" if sc["composite"] >= 55 else "red")
        tps_str = f"{r['est_tps']:.1f}/s" if r["verdict"] != "over" else "cloud"
        target_str = (
            r["cloud_hint"]
            if r["cloud_hint"]
            else f"local ({r['pct']}% GPU · F{sc['fit']} S{sc['speed']} Q{sc['quality']})"
        )
        tbl.add_row(
            r["alias"],
            r["params"],
            r["quant"],
            f"{r['size_gb']:.1f}G",
            tps_str,
            f"[{sc_color}]{sc['composite']}/100[/]",
            f"[{vc}]{r['fit_label']}[/]",
            target_str,
        )
    console.print(tbl)
    console.print(
        "  [dim]Filter by use-case:[/] [cyan]lk compat coding|reasoning|vision|medical|gemma|fast|moe[/]  ·  "
        "[dim]Cross-check llmfit DB:[/] [cyan]lk compat --llmfit[/]  ·  "
        "[dim]Inspect any HF repo:[/] [cyan]lk quants <repo_id>[/]"
    )


def render_llmfit_bridge_table(console: Console, res: dict[str, Any]) -> None:
    """Render optional llmfit DB recommendations clamped to our safe Metal GPU budget."""
    if not res.get("ok"):
        console.print(f"  [dim]{res.get('error', 'llmfit unavailable')}[/]")
        return
    rows = res.get("rows") or []
    if not rows:
        console.print("  [dim]No llmfit recommendations returned.[/]")
        return
    tbl = Table(
        title=f"llmfit DB Cross-Check (clamped to safe {res['budget_gb']}G Metal budget · {res['ctx']//1024}K ctx)",
        box=box.ROUNDED,
        border_style="bright_black",
        header_style="bold magenta",
    )
    tbl.add_column("Model", style="bold white")
    tbl.add_column("Params", justify="right", style="dim", no_wrap=True)
    tbl.add_column("Quant", style="cyan", no_wrap=True)
    tbl.add_column("Req RAM", justify="right", no_wrap=True)
    tbl.add_column("Est tok/s", justify="right", style="green", no_wrap=True)
    tbl.add_column("Fit", no_wrap=True)
    tbl.add_column("Category", style="dim", no_wrap=True)
    for r in rows:
        tbl.add_row(
            r["name"],
            str(r["params"]),
            str(r["quant"]),
            f"{r['req_gb']:.1f}G",
            f"{r['est_tps']:.1f}/s",
            str(r["fit_label"]),
            str(r["category"]),
        )
    console.print(tbl)


def render_media_compat_table(console: Console, res: dict[str, Any]) -> None:
    """Render all-modality (Image / Voice / Video) hardware fit table for Mac vs Modal/RunPod."""
    hw = res["hardware"]
    tbl = Table(
        title=f"All-Modality Fit ({res['modality'].upper()}) — {hw['chip']} ({hw['total_ram_gb']}G · {res['budget_gb']}G GPU budget)",
        box=box.ROUNDED,
        border_style="bright_black",
        header_style="bold cyan",
    )
    tbl.add_column("Type", style="magenta", no_wrap=True)
    tbl.add_column("Model", style="bold white", no_wrap=True)
    tbl.add_column("Quant / Format", style="cyan", no_wrap=True)
    tbl.add_column("Size", justify="right", no_wrap=True)
    tbl.add_column("Fit", no_wrap=True)
    tbl.add_column("Runtime / Target", style="dim")
    tbl.add_column("Notes", style="dim")

    vcolors = {"ok": "green", "warn": "yellow", "mmap": "cyan", "over": "red"}
    for r in res.get("rows") or []:
        vc = vcolors.get(r["verdict"], "dim")
        tgt = r["cloud_hint"] if r["cloud_hint"] else f"local · {r['runtime']} ({r['pct']}% GPU)"
        tbl.add_row(
            r["modality"].upper(),
            r["alias"],
            r["quant"],
            f"{r['size_gb']:.1f}G",
            f"[{vc}]{r['fit_label']}[/]",
            tgt,
            r["notes"],
        )
    console.print(tbl)
    console.print(
        "  [dim]Search HF online by modality:[/] [cyan]lc search --type image|voice|video <query>[/]  ·  "
        "[dim]Auto-find best online quant:[/] [cyan]lc best <query>[/]"
    )


def render_best_online_quants(console: Console, res: dict[str, Any]) -> None:
    """Render automatic online HF search -> best local + Modal + RunPod quant matches."""
    if res.get("error"):
        console.print(f"  [red]{res['error']}[/]")
        return
    matches = res.get("matches") or []
    if not matches:
        console.print(f"  [yellow]No GGUF quants found online for '{res.get('query')}'.[/]")
        return
    hw = res["hardware"]
    tbl = Table(
        title=f"Best Online Quant Matches for '{res['query']}' — {hw['chip']} ({res['budget_gb']}G safe budget)",
        box=box.ROUNDED,
        border_style="bright_black",
        header_style="bold cyan",
    )
    tbl.add_column("HuggingFace Repo", style="bold white", min_width=24)
    tbl.add_column("Best Local", style="green")
    tbl.add_column("tok/s", justify="right", style="green", no_wrap=True)
    tbl.add_column("Modal 24G+", style="cyan")
    tbl.add_column("RunPod 48G+", style="magenta")
    for m in matches:
        lb = m.get("local_best")
        mb = m.get("modal_best")
        rb = m.get("runpod_best")
        lb_s = f"{lb['quant']} ({lb['size_gb']:.1f}G · {lb['fit_label']})" if lb else "[red]cloud only[/]"
        tps_s = f"{lb['est_tps']:.1f}/s" if lb else "—"
        mb_s = f"{mb['quant']} ({mb['size_gb']:.1f}G)" if mb else "—"
        rb_s = f"{rb['quant']} ({rb['size_gb']:.1f}G)" if rb else "—"
        tbl.add_row(m["repo_id"], lb_s, tps_s, mb_s, rb_s)
    console.print(tbl)
    top = matches[0]
    console.print(f"  [dim]Inspect & launch interactively:[/] [cyan]lc quants {top['repo_id']} --pick[/]")


def render_hf_search_results(console: Console, query: str, results: list[dict[str, Any]]) -> None:
    if not results:
        console.print(f"  [yellow]No GGUF repos found on HuggingFace for '{query}'.[/]")
        return
    if "error" in results[0]:
        console.print(f"  [red]HuggingFace search error: {results[0]['error']}[/]")
        return
    title_lbl = f"HuggingFace Search: {query}" if "[" in query else f"HuggingFace GGUF Search: {query}"
    tbl = Table(title=title_lbl, box=box.ROUNDED, border_style="bright_black", header_style="bold cyan")
    tbl.add_column("#", justify="right", style="dim")
    tbl.add_column("Repository", style="bold white")
    tbl.add_column("Type", style="cyan")
    tbl.add_column("Downloads", justify="right", style="green")
    tbl.add_column("Likes", justify="right", style="yellow")
    for idx, r in enumerate(results, 1):
        arch = (
            r["modality"].upper()
            if r.get("modality") and r["modality"] != "llm"
            else ("MoE" if r.get("is_moe") else (f"{r['total_params_b']:g}B" if r.get("total_params_b") else "GGUF"))
        )
        tbl.add_row(str(idx), r["repo_id"], arch, f"{r['downloads']:,}", str(r["likes"]))
    console.print(tbl)
    console.print("  [dim]Inspect quants & fit:[/] [cyan]lk quants <repo_id> --pick[/]  or press [cyan]Ctrl+P[/] inside [cyan]lk[/]")


def render_quant_survey(console: Console, survey: dict[str, Any]) -> None:
    if survey.get("error"):
        console.print(f"  [red]Quant survey error: {survey['error']}[/]")
        return
    rows = survey.get("rows") or []
    if not rows:
        console.print(f"  [yellow]No .gguf files found in {survey.get('repo_id')}.[/]")
        return
    rec = survey.get("recommended")
    mm_str = f" · mmproj +{survey['mmproj_gb']}G" if survey.get("mmproj_gb") else ""
    bw_str = f" · {int(round(survey.get('bandwidth_gbps', 0)))} GB/s" if survey.get("bandwidth_gbps") else ""
    tbl = Table(
        title=f"{survey['repo_id']}  (GPU budget {survey['budget_gb']}G{bw_str}{mm_str})",
        box=box.ROUNDED,
        border_style="bright_black",
        header_style="bold cyan",
    )
    tbl.add_column("Quant", style="bold")
    tbl.add_column("Size", justify="right")
    tbl.add_column("Peak", justify="right")
    tbl.add_column("Est tok/s", justify="right", style="green")
    tbl.add_column("4D", justify="right")
    tbl.add_column("Quality")
    tbl.add_column("Verdict")
    tbl.add_column("Overflow / Notes", style="dim")

    vcolors = {"ok": "green", "warn": "yellow", "mmap": "cyan", "over": "red"}
    for r in rows:
        vc = vcolors.get(r["verdict"], "dim")
        shards = f" ({r['shards']}sh)" if r["shards"] > 1 else ""
        star = " [bold green]← best fit[/]" if rec and r["quant"] == rec["quant"] else ""
        tps = r.get("est_tps", 0.0)
        sc4 = r.get("score_4d", 0)
        sc_col = "green" if sc4 >= 75 else ("yellow" if sc4 >= 50 else "red")
        tbl.add_row(
            r["quant"] + shards,
            f"{r['size_gb']:.1f}G",
            f"{r['peak_gb']:.1f}G",
            f"{tps:.1f}/s" if r["verdict"] != "over" else "—",
            f"[{sc_col}]{sc4}[/]",
            f"[{r['quality_color']}]{r['quality']} ({r['quality_label']})[/]",
            f"[{vc}]{r.get('fit_label', r['verdict'].upper())}[/]",
            (r["cloud_hint"] or "Local ready") + star,
        )
    console.print(tbl)
    if rec:
        console.print(
            f"  [green]Recommended local:[/] [cyan]lk run {survey['repo_id']}:{rec['quant']}[/]"
        )
    modal_cands = [r for r in rows if r["size_gb"] <= 29.0]
    runpod_cands = [r for r in rows if r["size_gb"] <= 44.0] or [r for r in rows if r["size_gb"] <= 76.0]
    m_q = max(modal_cands, key=lambda r: r["quality"])["quant"] if modal_cands else "Q4_K_M"
    r_q = max(runpod_cands, key=lambda r: r["quality"])["quant"] if runpod_cands else "Q6_K"
    console.print(
        f"  [cyan]Or run larger quant remotely:[/] "
        f"[cyan]lk -m modal/{survey['repo_id']}:{m_q}[/]  ·  "
        f"[cyan]lk -m runpod/{survey['repo_id']}:{r_q}[/]"
    )


def render_stack_and_remote_status(console: Console) -> None:
    st = load_stack()
    rem = get_remote_status()
    tbl = Table(title="◆ LK · LocalKoder Unified Stack & Remote GPUs", box=box.ROUNDED, border_style="bright_black", header_style="bold cyan")
    tbl.add_column("Modality", style="bold")
    tbl.add_column("Backend")
    tbl.add_column("Model / Endpoint")
    tbl.add_column("Ctx / Status", style="dim")
    for mod in ("llm", "image", "audio", "video"):
        info = st.get(mod)
        if isinstance(info, dict) and info.get("url"):
            ctx_s = f"{int(info['ctx'])//1024}K" if info.get("ctx") else "active"
            tbl.add_row(mod.upper(), f"[green]{info.get('backend', 'local')}[/]", f"{info.get('model') or ''} ({info.get('url')})", ctx_s)
        else:
            tbl.add_row(mod.upper(), "[dim]local (default)[/]", "[dim]auto-detect[/]", "—")
    console.print(tbl)

    creds = rem["credentials"]
    cred_pills = "  ".join(
        f"[green]✓ {k}[/]" if v else f"[dim]○ {k}[/]" for k, v in creds.items()
    )
    console.print(f"  [bold]Keys:[/] {cred_pills}")
    pods = rem["active_runpod_pods"]
    if pods:
        console.print(f"  [magenta]Active RunPod pods ({len(pods)}):[/]")
        for p in pods:
            console.print(f"    • {p.get('pod_id')} · {p.get('gpu')} · {p.get('model')}:{p.get('quant')} → {p.get('api_base')}")
    else:
        console.print("  [dim]No active remote pods. Launch with: lk remote modal <repo>  or  lk remote runpod <repo> --budget 1h[/]")
