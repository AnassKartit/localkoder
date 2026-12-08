"""◆ LK · LocalKoder — Fixed-Bottom Full-Screen Agentic Studio TUI (Textual 8).

Design principles:
  - Input bar ALWAYS pinned at the bottom (never scrolls or jumps)
  - Clean single-line in-place status strip above input (NEVER appends duplicate spinner lines)
  - Lower-left corner: subtle tips & quick menus (clickable + keyboard)
  - Lower-right corner: active model, mode & GPU badge (clickable -> opens Studio Drawer)
  - While generating: Enter queues your next message; Ctrl+M / Alt+M interrupts & steers immediately; Esc interrupts
  - Ctrl+O expands/collapses thinking & tool details (collapsed by default so chat stays calm)
  - Ctrl+P opens the full 5-Tab Studio Modal:
      [1] Local & Fit      (live servers + 4D VRAM/KV fit + live download/boot ProgressBar)
      [2] HuggingFace      (live HF Hub search across LLM/Image/Video/Voice + Quant Fit Matrix)
      [3] Remote GPUs      (Modal Serverless $30/mo Free · RunPod Time+$ Money Cap Auto-Reaper for LLM/Img/Vid/Voice)
      [4] Cloud APIs       (inline masked API key paste chmod 0600 -> connect immediately)
      [5] Keys & Monitor   (API Key Vault, default $ / Time caps, live GPU/RAM/Swap/Stack telemetry)
"""
from __future__ import annotations

import base64
import http.client
import io
import json
import mimetypes
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from textual import events, on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Collapsible,
    DataTable,
    Input,
    Label,
    Markdown,
    ProgressBar,
    RichLog,
    Select,
    Static,
    TabbedContent,
    TabPane,
)

from localcoder.engine.catalog import (
    CLOUD_PROVIDER_DEFAULTS,
    discover_live_local_models,
    fetch_hf_trending_models,
    list_picker_entries,
    parse_params_from_repo,
    search_hf_gguf,
    search_hf_models,
    survey_hf_quants,
)
from localcoder.engine.hardware import (
    build_optimal_launch_cmd,
    evict_local_models,
    get_hardware_profile,
    get_live_memory,
    probe_active_download_bytes,
)
from localcoder.engine.harness import CheckpointManager, MemoryStore, SkillCatalog, expand_at_file_mentions
from localcoder.engine.remote_gpu import (
    REMOTE_MEDIA_PRESETS,
    compute_remote_guard,
    get_credential,
    get_remote_status,
    get_spending_limits,
    modal_connect,
    modal_deploy_llm,
    modal_deploy_media,
    runpod_launch,
    runpod_launch_media,
    save_credential,
    save_spending_limits,
    stop_all_remote,
)
from localcoder.engine.stack import load_stack, set_modality_endpoint


# Clean, balanced system prompt — NEVER paralyzes the model on simple "hi" or questions!
LK_SYSTEM_PROMPT_BUILD = (
    "You are LK (LocalKoder), a calm, precise local-and-remote AI coding and multimodal assistant. "
    "Working directory: {cwd}.\n"
    "Rules:\n"
    "1. For greetings, questions, or explanations, reply naturally and concisely in plain text / Markdown without calling unnecessary tools.\n"
    "2. For coding, file inspection, edits, commands, or media creation tasks, use your tools directly (list_files, read_file, write_file, edit_file, bash, generate_media, edit_image, media_edit_ffmpeg, memory_save, load_skill, delegate_subagent).\n"
    "3. Keep answers crisp, structured, and helpful."
)

LK_SYSTEM_PROMPT_PLAN = (
    "You are LK (LocalKoder) in PLAN (READ-ONLY) mode. Working directory: {cwd}.\n"
    "You may inspect files, search memory, and load skills, but MUST NOT modify files or run shell commands. "
    "Reply clearly with concrete file paths, risks, and step-by-step plans."
)


LK_CSS = """
Screen {
    background: #07090d;
    color: #e2e8f0;
}

/* ── Main Chat Layout (Pinned Bottom Input!) ── */
#chat-scroll {
    height: 1fr;
    padding: 1 3;
    background: #07090d;
}

#welcome-card {
    height: auto;
    background: #0d111a;
    border: round #1e293b;
    padding: 0 2;
    margin-bottom: 1;
}

.w-brand {
    color: #f59e0b;
    text-style: bold;
}

.w-sub {
    color: #94a3b8;
    margin-top: 0;
}

.turn-user {
    border-top: solid #1e293b;
    padding: 1 0 0 0;
    margin-top: 1;
    color: #93c5fd;
    text-style: bold;
}

.turn-think-bar {
    color: #64748b;
    padding: 0 0 0 0;
    margin-top: 0;
}

.turn-tool-bar {
    color: #f59e0b;
    padding: 0 0 0 0;
}

.turn-detail-box {
    background: #0c1018;
    border-left: heavy #334155;
    padding: 0 2;
    margin: 0 0 1 1;
    color: #94a3b8;
}

.turn-detail-box.hidden {
    display: none;
}

.turn-assistant {
    padding: 0 0 1 0;
    margin: 0;
    background: transparent;
}

.turn-meta {
    color: #475569;
    margin-bottom: 1;
}

.turn-sys {
    color: #34d399;
    padding: 0 0 1 0;
}

.turn-err {
    color: #f87171;
    padding: 0 0 1 0;
}

/* ── Live Attachments, 2-Line Thinking (agy-style) & Queue Strip (NEVER adds duplicate lines!) ── */
#live-strip {
    height: auto;
    max-height: 5;
    padding: 0 3;
    background: #07090d;
}

#attach-line {
    height: 1;
    color: #38bdf8;
    display: none;
    text-wrap: nowrap;
    overflow: hidden;
}

#attach-line.active {
    display: block;
}

#status-line {
    height: 1;
    color: #94a3b8;
    display: none;
    text-wrap: nowrap;
    overflow: hidden;
}

#status-line.active {
    display: block;
    color: #94a3b8;
}

#thought-line {
    height: 1;
    color: #64748b;
    text-style: italic;
    display: none;
    text-wrap: nowrap;
    overflow: hidden;
}

#thought-line.active {
    display: block;
}

#queue-line {
    height: 1;
    color: #38bdf8;
    display: none;
    text-wrap: nowrap;
    overflow: hidden;
}

#queue-line.active {
    display: block;
}

/* ── Pinned Bottom Composer Box (Antigravity-Clean!) ── */
#composer-wrap {
    height: 3;
    background: #07090d;
    border-top: solid #2a3347;
    border-bottom: solid #1b2230;
    padding: 0 2;
}

#composer-row {
    height: 1;
    align: left middle;
}

#prompt-glyph {
    width: 2;
    height: 1;
    content-align: left middle;
    color: #f59e0b;
    text-style: bold;
}

#chat-input {
    width: 1fr;
    height: 1;
    background: #07090d;
    border: none;
    color: #f8fafc;
    padding: 0;
}

#chat-input:focus {
    border: none;
}

/* ── Bottom Status Bar: Tips/Menus Left · Model & Mode Lower-Right! ── */
#bottom-bar {
    height: 1;
    background: #07090d;
    padding: 0 2;
    align: left middle;
}

#tips-left {
    width: 1fr;
    height: 1;
    color: #64748b;
    content-align: left middle;
}

#model-right {
    width: auto;
    height: 1;
    color: #e2e8f0;
    text-style: bold;
    content-align: right middle;
    padding: 0 0 0 2;
}

#model-right:hover {
    color: #38bdf8;
}

/* ── Studio Modal Overlay (Ctrl+P / Click Model Lower-Right) ── */
StudioModal, QuantModal, LaunchProgressModal, KeyPromptModal, ScriptPreviewModal {
    align: center middle;
    background: rgba(4, 6, 11, 0.82);
}

#studio-modal-box {
    width: 96%;
    max-width: 130;
    height: 90%;
    max-height: 40;
    background: #0c1018;
    border: round #334155;
    padding: 0 1;
}

#modal-box {
    width: 92%;
    max-width: 112;
    height: 82%;
    max-height: 34;
    background: #0f131d;
    border: round #f59e0b;
    padding: 1 2;
}

#small-modal {
    width: 76;
    max-width: 94%;
    height: auto;
    max-height: 26;
    background: #0f131d;
    border: round #38bdf8;
    padding: 1 2;
}

#studio-topbar {
    height: 2;
    padding: 0 1;
    border-bottom: solid #1e293b;
    align: left middle;
}

#studio-brand {
    width: auto;
    color: #f59e0b;
    text-style: bold;
    padding-right: 2;
}

#studio-hw {
    width: 1fr;
    color: #64748b;
}

#studio-close {
    min-width: 10;
    height: 1;
    border: none;
    background: #1e293b;
    color: #cbd5e1;
}

TabbedContent {
    height: 1fr;
}

Tabs {
    background: #0c1018;
    border-bottom: solid #1e293b;
}

Tab {
    color: #64748b;
    padding: 0 2;
}

Tab.-active {
    color: #f59e0b;
    text-style: bold;
    background: #131926;
}

Underline > .underline--bar {
    color: #f59e0b;
    background: #1e293b;
}

TabPane {
    padding: 1 1;
}

.split {
    height: 1fr;
}

.left-pane {
    width: 2fr;
    height: 1fr;
    padding-right: 1;
}

.right-pane {
    width: 1fr;
    min-width: 36;
    max-width: 52;
    height: 1fr;
    background: #101521;
    border: round #1e293b;
    padding: 1 2;
}

.card {
    background: #101521;
    border: round #1e293b;
    padding: 1 2;
    margin-bottom: 1;
}

.card-title {
    color: #38bdf8;
    text-style: bold;
    margin-bottom: 1;
}

.gold-title {
    color: #f59e0b;
    text-style: bold;
    margin-bottom: 1;
}

.muted {
    color: #94a3b8;
}

.filter-row {
    height: 3;
    margin-bottom: 1;
    align: left middle;
}

.filter-row Input {
    width: 1fr;
    background: #101521;
    border: round #1e293b;
    color: #f8fafc;
}

.filter-row Input:focus {
    border: round #f59e0b;
}

.filter-row Select {
    width: 20;
    margin-left: 1;
}

.filter-row Button {
    margin-left: 1;
    min-width: 12;
}

DataTable {
    height: 1fr;
    background: #090c12;
    border: round #1e293b;
}

DataTable > .datatable--header {
    background: #131926;
    color: #94a3b8;
    text-style: bold;
}

DataTable > .datatable--cursor {
    background: #1e293b;
    color: #f8fafc;
    text-style: bold;
}

DataTable:focus {
    border: round #38bdf8;
}

.btn-row {
    height: 3;
    margin-top: 1;
    align: left middle;
}

.btn-row Button {
    margin-right: 1;
}

Button.accent {
    background: #f59e0b;
    color: #07090d;
    text-style: bold;
    border: none;
}

Button.accent:hover {
    background: #fbbf24;
}

Button.cyan {
    background: #0284c7;
    color: #ffffff;
    text-style: bold;
    border: none;
}

Button.cyan:hover {
    background: #0ea5e9;
}

Button.subtle {
    background: #1e293b;
    color: #e2e8f0;
    border: none;
}

Button.subtle:hover {
    background: #334155;
}

Button.danger {
    background: #991b1b;
    color: #ffffff;
    border: none;
}

.guard-box {
    background: #0a1929;
    border: round #0284c7;
    padding: 0 1;
    margin: 1 0;
    color: #7dd3fc;
}

.vram-bar {
    margin: 1 0;
}

.kv-line {
    color: #cbd5e1;
}

.status-msg {
    color: #34d399;
    margin-top: 1;
}

#launch-log {
    height: 10;
    background: #070a10;
    border: round #1e293b;
    margin: 1 0;
    padding: 0 1;
}

#script-box {
    height: 1fr;
    background: #070a10;
    border: round #1e293b;
    margin: 1 0;
    padding: 1;
}
"""


# ---------------------------------------------------------------------------
# Sub-Modals: Key Prompt, Script Preview, Quant Matrix, Live Download/Boot
# ---------------------------------------------------------------------------

class KeyPromptModal(ModalScreen[str | None]):
    """Inline masked API key onboarding modal (saves chmod 0600)."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, provider: str, hint: str = "") -> None:
        super().__init__()
        self.provider = provider
        self.hint = hint

    def compose(self) -> ComposeResult:
        ph = f"Paste {self.provider} API key..."
        with Vertical(id="small-modal"):
            yield Static(f"◆ Connect {self.provider.upper()} Account", classes="gold-title")
            yield Static(
                self.hint or "Saved locally to ~/.localcoder/keys.json (chmod 0600, never logged).",
                classes="muted",
            )
            yield Input(placeholder=ph, password=True, id="key-input")
            with Horizontal(classes="btn-row"):
                yield Button("Save & Continue", id="save-key", classes="accent")
                yield Button("Cancel", id="cancel-key", classes="subtle")

    def on_mount(self) -> None:
        self.query_one("#key-input", Input).focus()

    def action_cancel(self) -> None:
        self.dismiss(None)

    @on(Input.Submitted, "#key-input")
    @on(Button.Pressed, "#save-key")
    def _save(self) -> None:
        val = self.query_one("#key-input", Input).value.strip()
        if not val:
            self.dismiss(None)
            return
        save_credential(self.provider, val)
        self.dismiss(val)

    @on(Button.Pressed, "#cancel-key")
    def _cancel(self) -> None:
        self.dismiss(None)


class ScriptPreviewModal(ModalScreen[None]):
    """Preview generated Modal Serverless App / RunPod Command cleanly."""

    BINDINGS = [Binding("escape", "close", "Close"), Binding("q", "close", "Close")]

    def __init__(self, title: str, subtitle: str, body: str) -> None:
        super().__init__()
        self.m_title = title
        self.m_sub = subtitle
        self.m_body = body

    def compose(self) -> ComposeResult:
        with Vertical(id="modal-box"):
            yield Static(f"◆ {self.m_title}", classes="gold-title")
            yield Static(self.m_sub, classes="muted")
            yield RichLog(id="script-box", wrap=True, highlight=True)
            with Horizontal(classes="btn-row"):
                yield Button("Copy to Clipboard", id="copy-script", classes="cyan")
                yield Button("Close", id="close-script", classes="subtle")

    def on_mount(self) -> None:
        self.query_one("#script-box", RichLog).write(self.m_body)

    def action_close(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#copy-script")
    def _copy(self) -> None:
        try:
            if shutil.which("pbcopy"):
                subprocess.run(["pbcopy"], input=self.m_body.encode("utf-8"), timeout=2)
                self.notify("Copied to clipboard!")
        except Exception:
            pass

    @on(Button.Pressed, "#close-script")
    def _close(self) -> None:
        self.dismiss(None)


class QuantModal(ModalScreen[dict[str, Any] | None]):
    """Interactive HuggingFace Quant Fit Matrix Modal."""

    BINDINGS = [
        Binding("escape", "cancel", "Back"),
        Binding("l", "pick_local", "Local"),
        Binding("m", "pick_modal", "Modal Serverless"),
        Binding("r", "pick_runpod", "RunPod"),
    ]

    def __init__(self, repo_id: str, ctx: int = 32768) -> None:
        super().__init__()
        self.repo_id = repo_id
        self.ctx = ctx
        self.rows: list[dict[str, Any]] = []

    def compose(self) -> ComposeResult:
        with Vertical(id="modal-box"):
            yield Static(f"◆ Quant Matrix · {self.repo_id}", classes="gold-title", id="qm-title")
            yield Static("Loading HuggingFace GGUF quants and scoring VRAM + KV fit...", classes="muted", id="qm-sub")
            yield DataTable(id="qm-table", cursor_type="row")
            with Horizontal(classes="btn-row"):
                yield Button("▶ Launch Local (L)", id="qm-local", classes="accent")
                yield Button("Web Studio", id="qm-web", classes="cyan")
                yield Button("Modal $30/mo Free (M)", id="qm-modal", classes="cyan")
                yield Button("RunPod $-Cap (R)", id="qm-runpod", classes="subtle")
                yield Button("Back (Esc)", id="qm-back", classes="subtle")

    def on_mount(self) -> None:
        tbl = self.query_one("#qm-table", DataTable)
        tbl.add_columns("Quant", "Weights", "Peak RAM", "Est tok/s", "4D Score", "Fit", "Best Target")
        self._load_quants()

    @work(thread=True)
    def _load_quants(self) -> None:
        surv = survey_hf_quants(self.repo_id, ctx=self.ctx)
        self.app.call_from_thread(self._populate, surv)

    def _populate(self, surv: dict[str, Any]) -> None:
        if surv.get("error"):
            self.query_one("#qm-sub", Static).update(f"Error: {surv['error']}")
            return
        self.rows = surv.get("rows") or []
        rec = surv.get("recommended")
        mm = f" · mmproj +{surv['mmproj_gb']}G" if surv.get("mmproj_gb") else ""
        moe = " · MoE" if surv.get("is_moe") else ""
        self.query_one("#qm-sub", Static).update(
            f"{surv['chip']} · {surv['budget_gb']}G safe GPU budget{mm}{moe} · {len(self.rows)} quants found"
        )
        tbl = self.query_one("#qm-table", DataTable)
        tbl.clear()
        rec_idx = 0
        for i, r in enumerate(self.rows):
            is_best = bool(rec and r["quant"] == rec["quant"])
            if is_best:
                rec_idx = i
            q_lbl = f"{r['quant']} *" if is_best else r["quant"]
            tps = f"~{r['est_tps']:.0f} t/s" if r["verdict"] != "over" else "cloud"
            fit_dot = {"ok": "●", "warn": "◐", "mmap": "◈", "over": "↗"}.get(r["verdict"], "○")
            if r.get("loaded"):
                target_col = f"● LOADED :{r.get('live_port') or ''}"
            elif r.get("downloaded"):
                target_col = "✓ ON DISK (Instant)"
            else:
                target_col = r.get("cloud_hint") or "↓ Download"
            tbl.add_row(
                q_lbl,
                f"{r['size_gb']:.1f}G",
                f"{r['peak_gb']:.1f}G",
                tps,
                f"{r['score_4d']}/100",
                f"{fit_dot} {r['fit_label']}",
                target_col,
                key=str(i),
            )
        if self.rows:
            tbl.move_cursor(row=rec_idx)
            tbl.focus()

    def _selected_row(self) -> dict[str, Any] | None:
        if not self.rows:
            return None
        idx = self.query_one("#qm-table", DataTable).cursor_row
        return self.rows[idx] if 0 <= idx < len(self.rows) else self.rows[0]

    def _choose(self, target: str, open_web: bool = False) -> None:
        r = self._selected_row()
        if not r:
            self.dismiss(None)
            return
        prov = r["best_target"] if target == "auto" and r["verdict"] == "over" else ("local" if target == "auto" else target)
        self.dismiss({
            "provider": prov,
            "model": self.repo_id,
            "repo_id": self.repo_id,
            "quant": r["quant"],
            "id": f"{prov}/{self.repo_id}:{r['quant']}",
            "ctx": self.ctx,
            "fit": r,
            "open_web": open_web,
        })

    def action_cancel(self) -> None:
        self.dismiss(None)

    def action_pick_local(self) -> None:
        self._choose("local")

    def action_pick_runpod(self) -> None:
        self._choose("runpod")

    def action_pick_modal(self) -> None:
        self._choose("modal")

    @on(DataTable.RowSelected, "#qm-table")
    def _row_enter(self) -> None:
        self._choose("auto")

    @on(Button.Pressed, "#qm-local")
    def _btn_local(self) -> None:
        self._choose("local")

    @on(Button.Pressed, "#qm-web")
    def _btn_web(self) -> None:
        self._choose("local", open_web=True)

    @on(Button.Pressed, "#qm-runpod")
    def _btn_runpod(self) -> None:
        self._choose("runpod")

    @on(Button.Pressed, "#qm-modal")
    def _btn_modal(self) -> None:
        self._choose("modal")

    @on(Button.Pressed, "#qm-back")
    def _btn_back(self) -> None:
        self.dismiss(None)


class LaunchProgressModal(ModalScreen[dict[str, Any] | None]):
    """Live in-place GPU eviction, HF download (GB + MB/s + %), & Metal/CUDA boot progress modal."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(
        self,
        repo_id: str,
        quant: str,
        cmd: str,
        port: int,
        open_web: bool = False,
        *,
        expected_gb: float = 0.0,
        ctx: int = 32768,
        is_moe: bool = False,
        verdict: str = "ok",
        auto_evict: bool = True,
    ) -> None:
        super().__init__()
        self.repo_id = repo_id
        self.quant = quant
        self.cmd = cmd
        self.port = port
        self.open_web = open_web
        self.expected_gb = float(expected_gb or 0.0)
        self.ctx = int(ctx or 32768)
        self.is_moe = bool(is_moe)
        self.verdict = str(verdict or "ok")
        self.auto_evict = bool(auto_evict)
        self._cancelled = False
        self._proc: subprocess.Popen | None = None
        self._log_stage_hint = ""

    def compose(self) -> ComposeResult:
        with Vertical(id="small-modal"):
            yield Static(f"◆ Booting {self.repo_id.split('/')[-1]} ({self.quant})", classes="gold-title")
            yield Static("Preparing GPU memory & checking local cache...", classes="muted", id="lp-stage")
            yield ProgressBar(total=100, show_eta=False, id="lp-bar")
            yield RichLog(id="launch-log", wrap=True, min_width=20)
            with Horizontal(classes="btn-row"):
                yield Button("Cancel Launch", id="lp-cancel", classes="danger")

    def on_mount(self) -> None:
        self.query_one("#lp-bar", ProgressBar).update(total=None)
        self._boot_server()

    def _safe_ui(self, fn, *args) -> None:
        if not self.is_mounted or not self.app.is_running:
            return
        try:
            self.app.call_from_thread(fn, *args)
        except Exception:
            pass

    @work(thread=True)
    def _boot_server(self) -> None:
        # 1. Auto-evict previous local model FIRST so GPU VRAM is freed and :8089 is reused cleanly!
        if self.auto_evict and not self._cancelled:
            self._safe_ui(self._set_stage, "Evicting previous local model & freeing GPU RAM...", None)
            ev = evict_local_models(wait=True, timeout_s=6.0)
            self._safe_ui(self._write_log, f"◆ {ev.get('message') or 'GPU memory ready.'}")
            if self.repo_id and self.cmd.startswith("llama-server "):
                opt = build_optimal_launch_cmd(
                    self.repo_id,
                    quant=self.quant,
                    ctx=self.ctx,
                    is_moe=self.is_moe,
                    verdict=self.verdict,
                )
                self.cmd = opt["cmd"]
                self.port = opt["port"]
                self._safe_ui(self._write_log, f"◆ Launching on free port :{self.port} ({self.quant})")

        if self._cancelled:
            return

        req_bin = shlex.split(self.cmd)[0]
        if not shutil.which(req_bin):
            hint = "pip install mlx-lm" if "mlx" in req_bin else "brew install llama.cpp"
            self._safe_ui(self._fail, f"'{req_bin}' not installed. Run: {hint}")
            return
        log_dir = Path.home() / ".localcoder" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"lk_server_{self.port}.log"
        log_f = open(log_path, "wb")
        try:
            self._proc = subprocess.Popen(shlex.split(self.cmd), stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
        except Exception as e:
            log_f.close()
            self._safe_ui(self._fail, f"Failed to start {req_bin}: {e}")
            return

        t0 = time.time()
        last_pos = 0
        prev_dl_bytes = 0
        prev_dl_t = t0
        smooth_mbps = 0.0
        saw_download = False
        health_urls = [f"http://127.0.0.1:{self.port}/health", f"http://127.0.0.1:{self.port}/v1/models"]
        while not self._cancelled and (time.time() - t0) < 1800:
            now = time.time()
            elapsed = int(now - t0)
            try:
                if log_path.is_file():
                    with open(log_path, "rb") as rf:
                        rf.seek(last_pos)
                        chunk = rf.read(8192)
                        last_pos = rf.tell()
                    if chunk:
                        text = chunk.decode("utf-8", errors="replace")
                        lines = [ln.strip() for ln in re.split(r"[\r\n]+", text) if ln.strip()]
                        if lines:
                            self._safe_ui(self._append_logs, lines[-5:])
            except Exception:
                pass

            if self._proc.poll() is not None:
                self._safe_ui(self._fail, f"{req_bin} exited early (code {self._proc.returncode}). Log: {log_path}")
                log_f.close()
                return

            # Live download tracker (updates EVERY 0.5s even while llama-server downloads silently to HF cache!)
            dl_bytes = probe_active_download_bytes(self.repo_id)
            if dl_bytes > 0:
                saw_download = True
                dt = max(0.2, now - prev_dl_t)
                if dl_bytes >= prev_dl_bytes and prev_dl_bytes > 0:
                    inst_mbps = ((dl_bytes - prev_dl_bytes) / (1024 * 1024)) / dt
                    smooth_mbps = inst_mbps if smooth_mbps <= 0.1 else (smooth_mbps * 0.65 + inst_mbps * 0.35)
                prev_dl_bytes = dl_bytes
                prev_dl_t = now
                dl_gb = dl_bytes / (1024**3)
                spd = f" · {smooth_mbps:.1f} MB/s" if smooth_mbps >= 0.2 else ""
                if self.expected_gb > 0.05:
                    pct = max(1, min(99, int(round((dl_gb / self.expected_gb) * 100))))
                    eta_s = int(((self.expected_gb - dl_gb) * 1024) / smooth_mbps) if (smooth_mbps >= 0.5 and self.expected_gb > dl_gb) else 0
                    eta_txt = f" · ETA {eta_s}s" if eta_s > 0 else f" · {elapsed}s"
                    stage = f"Downloading {self.quant} · {dl_gb:.2f} / {self.expected_gb:.2f} GB ({pct}%){spd}{eta_txt}"
                    self._safe_ui(self._set_stage, stage, pct)
                else:
                    stage = f"Downloading {self.quant} · {dl_gb:.2f} GB{spd} ({elapsed}s)"
                    self._safe_ui(self._set_stage, stage, None)
            else:
                if saw_download:
                    stage = f"Download complete — loading layers onto GPU on :{self.port} ({elapsed}s)..."
                elif self._log_stage_hint == "gpu":
                    stage = f"Loading layers onto GPU on :{self.port} ({elapsed}s)..."
                else:
                    stage = f"Loading on :{self.port} ({elapsed}s)..."
                self._safe_ui(self._set_stage, stage, None)

            for hu in health_urls:
                try:
                    with urllib.request.urlopen(hu, timeout=0.8) as hr:
                        if hr.status == 200:
                            log_f.close()
                            api_base = f"http://127.0.0.1:{self.port}/v1"
                            set_modality_endpoint("llm", "local", api_base, model=self.repo_id, ctx=self.ctx)
                            self._safe_ui(
                                self._finish_ok,
                                {
                                    "action": "web" if self.open_web else "connect",
                                    "api_base": api_base,
                                    "model": self.repo_id,
                                    "quant": self.quant,
                                    "provider": "local",
                                },
                            )
                            return
                except Exception:
                    pass
            time.sleep(0.5)

        log_f.close()
        if not self._cancelled:
            self._safe_ui(self._fail, f"Timed out waiting on :{self.port}. Check {log_path}")

    def _write_log(self, msg: str) -> None:
        if self.is_mounted:
            self.query_one("#launch-log", RichLog).write(msg)

    def _set_stage(self, stage: str, pct: int | None) -> None:
        if not self.is_mounted:
            return
        self.query_one("#lp-stage", Static).update(stage)
        bar = self.query_one("#lp-bar", ProgressBar)
        if pct is not None:
            bar.update(total=100, progress=pct)
        elif bar.total is not None:
            bar.update(total=None)

    def _append_logs(self, lines: list[str]) -> None:
        if not self.is_mounted:
            return
        rl = self.query_one("#launch-log", RichLog)
        for ln in lines:
            rl.write(ln)
            low = ln.lower()
            if "metal" in low or "offloaded" in low or "kv" in low or "loading model" in low:
                self._log_stage_hint = "gpu"

    def _finish_ok(self, payload: dict[str, Any]) -> None:
        """Non-awaitable wrapper so call_from_thread never awaits Screen.dismiss() (avoids Textual ScreenError)."""
        if self.is_mounted:
            self.dismiss(payload)

    def _fail(self, msg: str) -> None:
        if not self.is_mounted:
            return
        self.query_one("#lp-stage", Static).update(f"Error: {msg}")
        self.query_one("#launch-log", RichLog).write(msg)

    def action_cancel(self) -> None:
        self._cancelled = True
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except Exception:
                pass
        self.dismiss(None)

    @on(Button.Pressed, "#lp-cancel")
    def _btn_cancel(self) -> None:
        self.action_cancel()


# ---------------------------------------------------------------------------
# 5-Tab Studio Modal Overlay (Opens via Ctrl+P, /model, /remote, /keys, or clicking Model lower-right!)
# ---------------------------------------------------------------------------

class StudioModal(ModalScreen[dict[str, Any] | None]):
    """Full 5-Tab LK Studio Modal: Local | HuggingFace | Remote GPUs | Cloud APIs | Keys & Monitor."""

    BINDINGS = [
        Binding("escape", "close", "Close"),
        Binding("1", "tab('tab-local')", "Local"),
        Binding("2", "tab('tab-hf')", "HuggingFace"),
        Binding("3", "tab('tab-remote')", "Remote GPUs"),
        Binding("4", "tab('tab-cloud')", "Cloud APIs"),
        Binding("5", "tab('tab-vault')", "Keys & Caps"),
    ]

    def __init__(self, initial_tab: str = "tab-local") -> None:
        super().__init__()
        self.initial_tab = initial_tab
        self.hw = get_hardware_profile()
        self.limits = get_spending_limits()
        self.local_entries: list[dict[str, Any]] = []
        self.filtered_local: list[dict[str, Any]] = []
        self.hf_results: list[dict[str, Any]] = []
        self.remote_items: list[dict[str, Any]] = []
        self.cloud_items: list[dict[str, Any]] = []

    def compose(self) -> ComposeResult:
        with Vertical(id="studio-modal-box"):
            with Horizontal(id="studio-topbar"):
                yield Static("◆ LK · LocalKoder Studio", id="studio-brand")
                yield Static("", id="studio-hw")
                yield Button("Esc Close", id="studio-close")

            with TabbedContent(initial=self.initial_tab, id="studio-tabs"):
                # TAB 1: Local & Fit
                with TabPane("1 Local & Fit", id="tab-local"):
                    with Horizontal(classes="split"):
                        with Vertical(classes="left-pane"):
                            with Horizontal(classes="filter-row"):
                                yield Input(placeholder="Filter local models (gemma, medgemma, glm, qwen4, deepseek)...", id="local-filter")
                                yield Select(
                                    [("All Focus", "all"), ("Coding", "coding"), ("Vision", "vision"), ("Medical", "medical"), ("Gemma", "gemma"), ("Reasoning", "reasoning"), ("Fast", "fast"), ("MoE", "moe")],
                                    value="all",
                                    id="local-focus",
                                )
                            yield DataTable(id="local-table", cursor_type="row")
                        with VerticalScroll(classes="right-pane"):
                            yield Static("◆ Model Inspector", classes="gold-title", id="loc-title")
                            yield Static("Select a model on the left.", classes="muted", id="loc-repo")
                            yield ProgressBar(total=100, show_eta=False, id="loc-vram-bar", classes="vram-bar")
                            yield Static("", id="loc-stats", classes="kv-line")
                            yield Static("", id="loc-notes", classes="muted")
                            with Horizontal(classes="btn-row"):
                                yield Button("▶ Use / Launch", id="loc-launch", classes="accent")
                                yield Button("◈ Quants", id="loc-quants", classes="cyan")
                            with Horizontal(classes="btn-row"):
                                yield Button("Web Studio", id="loc-web", classes="subtle")
                                yield Button("Remote GPU", id="loc-remote", classes="subtle")
                                yield Button("Unload RAM", id="loc-unload", classes="danger")

                # TAB 2: HuggingFace Live + Trending Scorecard
                with TabPane("2 HuggingFace", id="tab-hf"):
                    with Horizontal(classes="filter-row"):
                        yield Input(placeholder="Search HF or paste repo/URL (e.g. AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)...", id="hf-query")
                        yield Select(
                            [("Trending", "trending"), ("Most Liked", "likes"), ("Downloads", "downloads")],
                            value="trending",
                            id="hf-sort",
                        )
                        yield Select(
                            [("LLMs (GGUF)", "llm"), ("Image", "image"), ("Video", "video"), ("Voice", "voice")],
                            value="llm",
                            id="hf-modality",
                        )
                        yield Button("Search / Refresh", id="hf-search-btn", classes="accent")
                    yield Static("Live HuggingFace Scorecard (Trending / Likes / Downloads) — press Enter on any repo to score quants.", classes="muted", id="hf-status")
                    yield DataTable(id="hf-table", cursor_type="row")
                    with Horizontal(classes="btn-row"):
                        yield Button("◈ Inspect Quants & Launch", id="hf-inspect-btn", classes="accent")
                        yield Button("Deploy on Remote GPU", id="hf-remote-btn", classes="cyan")

                # TAB 3: Remote GPUs (LLM + Image + Video + Voice with Time + $ Spending Cap!)
                with TabPane("3 Remote GPUs", id="tab-remote"):
                    with Horizontal(classes="split"):
                        with Vertical(classes="left-pane"):
                            with Horizontal(classes="filter-row"):
                                yield Select(
                                    [("All Modalities", "all"), ("LLMs (Large)", "llm"), ("Image Gen/Edit", "image"), ("Video Gen", "video"), ("Voice & Music", "audio")],
                                    value="all",
                                    id="rem-mod-filter",
                                )
                                yield Static("", id="rem-key-status", classes="muted")
                            yield DataTable(id="remote-table", cursor_type="row")
                        with VerticalScroll(classes="right-pane"):
                            yield Static("No Good GPU? Run Remotely", classes="gold-title", id="rem-title")
                            yield Static("Pick any LLM, Image, Video, or Voice model.", classes="muted", id="rem-desc")
                            yield Label("Cloud GPU Provider:")
                            yield Select(
                                [("Modal Serverless ($30/mo Free · Zero Idle)", "modal"), ("RunPod (Auto-Reaper $-Cap)", "runpod")],
                                value="modal",
                                id="rem-provider",
                            )
                            yield Label("Time Limit (Auto-Kill):")
                            yield Select(
                                [("30 minutes", "30m"), ("1 hour", "1h"), ("2 hours", "2h"), ("4 hours", "4h")],
                                value=self.limits.get("max_budget", "1h") if self.limits.get("max_budget") in ("30m", "1h", "2h", "4h") else "1h",
                                id="rem-time",
                            )
                            yield Label("Spending Limit Cap ($ USD):")
                            yield Select(
                                [("$0.50 max", "0.5"), ("$1.00 max", "1.0"), ("$2.00 max", "2.0"), ("$5.00 max", "5.0"), ("$10.00 max", "10.0")],
                                value="1.0",
                                id="rem-usd",
                            )
                            yield Static("", id="rem-guard", classes="guard-box")
                            with Horizontal(classes="btn-row"):
                                yield Button("Deploy Remote", id="rem-deploy", classes="accent")
                                yield Button("Preview Script", id="rem-preview", classes="cyan")
                            yield Label("Or Paste Live Tunnel / Modal URL:")
                            yield Input(placeholder="https://...modal.run or https://...proxy.runpod.net", id="rem-connect-url")
                            with Horizontal(classes="btn-row"):
                                yield Button("Connect URL", id="rem-connect-btn", classes="subtle")
                                yield Button("Stop All Pods", id="rem-stop-all", classes="danger")
                            yield Static("", id="rem-result", classes="status-msg")

                # TAB 4: Cloud APIs
                with TabPane("4 Cloud APIs", id="tab-cloud"):
                    with Horizontal(classes="split"):
                        with Vertical(classes="left-pane"):
                            yield DataTable(id="cloud-table", cursor_type="row")
                        with VerticalScroll(classes="right-pane"):
                            yield Static("◆ Instant Cloud API Connect", classes="gold-title", id="cld-title")
                            yield Static("Pick a model — paste your key once (0600) and connect.", classes="muted", id="cld-desc")
                            yield Label("API Key (masked, chmod 0600):")
                            yield Input(placeholder="Paste API key (sk-..., AIza..., sk-or-...)", password=True, id="cld-key-in")
                            with Horizontal(classes="btn-row"):
                                yield Button("▶ Connect", id="cld-connect", classes="accent")
                                yield Button("Web Studio", id="cld-web", classes="cyan")

                # TAB 5: Keys, Caps & Monitor
                with TabPane("5 Keys & Monitor", id="tab-vault"):
                    with Horizontal(classes="split"):
                        with VerticalScroll(classes="left-pane"):
                            with Container(classes="card"):
                                yield Static("Secure API Key Vault (chmod 0600)", classes="card-title")
                                yield Static("", id="vault-pills", classes="kv-line")
                                yield Select(
                                    [
                                        ("Modal Token", "modal"),
                                        ("RunPod API Key", "runpod"),
                                        ("OpenRouter API Key", "openrouter"),
                                        ("Google Gemini API Key", "gemini"),
                                        ("Anthropic API Key", "anthropic"),
                                        ("OpenAI API Key", "openai"),
                                        ("HuggingFace Token", "hf"),
                                    ],
                                    value="modal",
                                    id="vault-prov",
                                )
                                yield Input(placeholder="Paste key here (never echoed or logged)...", password=True, id="vault-key")
                                with Horizontal(classes="btn-row"):
                                    yield Button("Save Key Securely", id="vault-save-key", classes="accent")
                            with Container(classes="card"):
                                yield Static("Default Remote Spending & Time Caps", classes="card-title")
                                with Horizontal(classes="filter-row"):
                                    yield Input(value=str(self.limits.get("max_usd", 1.0)), placeholder="Max USD", id="cap-usd-in")
                                    yield Input(value=str(self.limits.get("max_budget", "1h")), placeholder="Max time (1h)", id="cap-time-in")
                                    yield Button("Save Caps", id="cap-save-btn", classes="cyan")
                                yield Static("", id="vault-msg", classes="status-msg")
                        with VerticalScroll(classes="right-pane"):
                            yield Static("◆ Live Hardware & Stack", classes="gold-title")
                            yield Static("", id="mon-details", classes="kv-line")
                            yield Static("", id="mon-stack", classes="muted")

    def on_mount(self) -> None:
        self._refresh_hw()
        self._init_tables()
        if self.initial_tab == "tab-local":
            self.query_one("#local-table", DataTable).focus()
        elif self.initial_tab == "tab-hf":
            self.query_one("#hf-query", Input).focus()
            self._hf_search()
        elif self.initial_tab == "tab-remote":
            self.query_one("#remote-table", DataTable).focus()

    def _refresh_hw(self) -> None:
        mem = get_live_memory()
        bw = int(round(self.hw.get("bandwidth_gbps", 0)))
        bw_s = f" · {bw} GB/s" if bw else ""
        self.query_one("#studio-hw", Static).update(
            f"{self.hw['chip']} ({self.hw['total_ram_gb']}G{bw_s} · {self.hw['gpu_budget_gb']}G GPU · Swap {mem['swap_gib']:.1f}G)"
        )
        try:
            st = get_remote_status()
            creds = st.get("credentials") or {}
            self.query_one("#vault-pills", Static).update("  ".join(f"{'●' if v else '○'} {k}" for k, v in creds.items()))
            self.query_one("#rem-key-status", Static).update(
                f"Modal:{'●' if creds.get('modal') else '○'}  RunPod:{'●' if creds.get('runpod') else '○'}  Pods:{len(st.get('active_runpod_pods') or [])}"
            )
            self.query_one("#mon-details", Static).update(
                f"Chip:       {self.hw['chip']}\n"
                f"Total RAM:  {self.hw['total_ram_gb']} GB\n"
                f"Safe GPU:   {self.hw['gpu_budget_gb']} GB\n"
                f"Bandwidth:  {bw} GB/s\n"
                f"Wired RAM:  {mem['wired_gib']:.2f} GB\n"
                f"Swap Used:  {mem['swap_gib']:.2f} GB\n"
                f"Free SSD:   {mem['disk_free_gib']:.1f} GB\n"
                f"Caps:       ${self.limits.get('max_usd', 1.0):.2f} / {self.limits.get('max_budget', '1h')}"
            )
            stack = load_stack()
            s_lines = [
                f"● {m:<6} {stack[m].get('backend','?'):<8} {stack[m].get('model','')}"
                if isinstance(stack.get(m), dict) and stack[m].get("url")
                else f"○ {m:<6} not connected"
                for m in ("llm", "image", "video", "audio")
            ]
            self.query_one("#mon-stack", Static).update("\nModality Stack:\n" + "\n".join(s_lines))
        except Exception:
            pass

    def _init_tables(self) -> None:
        lt = self.query_one("#local-table", DataTable)
        lt.add_columns("Model", "Quant", "Size", "Speed", "Status", "Focus")
        all_p = list_picker_entries(include_live=True)
        self.local_entries = [e for e in all_p if e.get("tab") in ("Local", "Downloaded", "Pre-Tested")]
        self._render_local_table()

        hft = self.query_one("#hf-table", DataTable)
        hft.add_columns("#", "Repository", "Downloads", "Likes", "Arch")

        rt = self.query_one("#remote-table", DataTable)
        rt.add_columns("Type", "Model", "VRAM", "Best Cloud", "Notes")
        self._build_remote_items()
        self._render_remote_table()

        ct = self.query_one("#cloud-table", DataTable)
        ct.add_columns("Provider", "Model", "Status", "Notes")
        self.cloud_items = [e for e in all_p if e.get("tab") == "Cloud API"]
        self._render_cloud_table()

    def _render_local_table(self) -> None:
        q = self.query_one("#local-filter", Input).value.strip().lower()
        focus = str(self.query_one("#local-focus", Select).value or "all")
        items = []
        for e in self.local_entries:
            if focus != "all" and focus not in [u.lower() for u in (e.get("use_cases") or [])]:
                continue
            if q:
                hay = " ".join(str(e.get(k) or "") for k in ("label", "id", "repo_id", "quant", "short_note", "meta")).lower()
                if not all(tok in hay for tok in q.split()):
                    continue
            items.append(e)
        self.filtered_local = items
        lt = self.query_one("#local-table", DataTable)
        lt.clear()
        for i, e in enumerate(items):
            lt.add_row(
                str(e.get("label") or e["id"])[:24],
                str(e.get("quant") or "—")[:11],
                str(e.get("size_str") or "—"),
                str(e.get("tps_str") or "—"),
                str(e.get("badge") or ""),
                str(e.get("short_note") or "")[:22],
                key=str(i),
            )
        if items:
            self._update_local_inspector(items[0])

    def _update_local_inspector(self, item: dict[str, Any]) -> None:
        self.query_one("#loc-title", Static).update(f"◆ {item.get('label') or item['id']}")
        self.query_one("#loc-repo", Static).update(item.get("repo_id") or item.get("api_base") or item["id"])
        sz_s = str(item.get("size_str") or "0").replace("G", "").replace("K", "")
        try:
            sz_gb = float(sz_s) if "G" in str(item.get("size_str") or "") else 0.0
        except Exception:
            sz_gb = 0.0
        cap = float(self.hw["gpu_budget_gb"])
        pct = min(100, int(round(((sz_gb + 1.5) / max(1.0, cap)) * 100))) if sz_gb > 0 else 15
        self.query_one("#loc-vram-bar", ProgressBar).update(total=100, progress=pct)
        self.query_one("#loc-stats", Static).update(
            f"Quant:   {item.get('quant') or '—'}\n"
            f"Budget:  {item.get('size_str') or '—'} / {cap}G GPU ({pct}%)\n"
            f"Speed:   {item.get('tps_str') or '—'}\n"
            f"Status:  {item.get('badge') or '—'}"
        )
        self.query_one("#loc-notes", Static).update(str(item.get("meta") or ""))

    def _build_remote_items(self) -> None:
        items: list[dict[str, Any]] = [
            {"modality": "llm", "alias": "medgemma-2-26b-q8", "name": "MedGemma 2 26B (Q8)", "repo_id": "unsloth/medgemma-2-26B-A4B-it-GGUF", "quant": "UD-Q8_K_XL", "min_vram_gb": 28, "recommended_provider": "modal", "notes": "Near-lossless medical vision/audio · Modal L40S"},
            {"modality": "llm", "alias": "qwen4-35b-q3", "name": "Qwen4 35B-A3B (Q3)", "repo_id": "unsloth/Qwen4-35B-A3B-GGUF", "quant": "UD-Q3_K_XL", "min_vram_gb": 24, "recommended_provider": "modal", "notes": "Top coding MoE · Modal L4/A10G ($30/mo free)"},
            {"modality": "llm", "alias": "qwen4-35b-q5", "name": "Qwen4 35B-A3B (Q5)", "repo_id": "unsloth/Qwen4-35B-A3B-GGUF", "quant": "UD-Q5_K_M", "min_vram_gb": 44, "recommended_provider": "runpod", "notes": "Full Q5 precision · RunPod L40S 48GB"},
            {"modality": "llm", "alias": "gemma-4-31b-q4", "name": "Gemma 4 31B Dense", "repo_id": "unsloth/gemma-4-31B-it-GGUF", "quant": "UD-Q4_K_XL", "min_vram_gb": 24, "recommended_provider": "modal", "notes": "Google Gemma 4 31B · Modal L40S / RunPod"},
            {"modality": "llm", "alias": "qwen4-122b-q4", "name": "Qwen4 122B-A10B MoE", "repo_id": "unsloth/Qwen4-122B-A10B-GGUF", "quant": "UD-Q4_K_XL", "min_vram_gb": 72, "recommended_provider": "runpod", "notes": "Frontier 122B MoE · RunPod A100/H100 80GB"},
        ]
        for alias, cfg in REMOTE_MEDIA_PRESETS.items():
            items.append({"alias": alias, **cfg})
        self.remote_items = items

    def _render_remote_table(self) -> None:
        mod_f = str(self.query_one("#rem-mod-filter", Select).value or "all")
        rt = self.query_one("#remote-table", DataTable)
        rt.clear()
        self._shown_remote = [x for x in self.remote_items if mod_f == "all" or x["modality"] == mod_f]
        tag_map = {"llm": "LLM", "image": "IMAGE", "video": "VIDEO", "audio": "VOICE"}
        for i, it in enumerate(self._shown_remote):
            rt.add_row(tag_map.get(it["modality"], it["modality"].upper()), it["name"][:24], f"{it['min_vram_gb']}G+", it["recommended_provider"].title(), it["notes"][:34], key=str(i))
        if self._shown_remote:
            self._update_remote_inspector(self._shown_remote[0])

    def _update_remote_inspector(self, item: dict[str, Any]) -> None:
        self._cur_remote = item
        self.query_one("#rem-title", Static).update(f"◆ {item['name']} ({item['modality'].upper()})")
        self.query_one("#rem-desc", Static).update(f"{item['repo_id']}\n{item['notes']}")
        self._update_guard_preview()

    def _update_guard_preview(self) -> None:
        item = getattr(self, "_cur_remote", None)
        prov = str(self.query_one("#rem-provider", Select).value or "modal")
        tcap = str(self.query_one("#rem-time", Select).value or "1h")
        ucap = float(str(self.query_one("#rem-usd", Select).value or "1.0"))
        if prov == "modal":
            txt = "Modal Serverless ($30/mo Free Credits) · Pay per second (60s auto-scale-to-zero)"
        else:
            vram = int((item or {}).get("min_vram_gb") or 24)
            rate = 0.79 if vram >= 32 else 0.28
            g = compute_remote_guard(budget=tcap, max_usd=ucap, price_hr=rate)
            txt = f"RunPod ~${rate:.2f}/hr · {g['summary']}"
        self.query_one("#rem-guard", Static).update(txt)

    def _render_cloud_table(self) -> None:
        ct = self.query_one("#cloud-table", DataTable)
        ct.clear()
        for i, e in enumerate(self.cloud_items):
            has_k = bool(get_credential(e["provider"]))
            ct.add_row(e["provider"].title(), str(e.get("label") or e["model"])[:26], "● Ready" if has_k else "○ Paste Key", str(e.get("short_note") or "")[:32], key=str(i))
        if self.cloud_items:
            self._update_cloud_inspector(self.cloud_items[0])

    def _update_cloud_inspector(self, item: dict[str, Any]) -> None:
        self._cur_cloud = item
        has_k = bool(get_credential(item["provider"]))
        self.query_one("#cld-title", Static).update(f"◆ {item.get('label') or item['model']}")
        self.query_one("#cld-desc", Static).update(
            f"Provider: {item['provider'].title()}\nModel: {item['model']}\nKey: {'● Saved (0600)' if has_k else '○ Paste API key below'}"
        )

    def action_close(self) -> None:
        self.dismiss(None)

    def action_tab(self, tab_id: str) -> None:
        self.query_one("#studio-tabs", TabbedContent).active = tab_id

    @on(Button.Pressed, "#studio-close")
    def _btn_close(self) -> None:
        self.dismiss(None)

    @on(Input.Changed, "#local-filter")
    @on(Select.Changed, "#local-focus")
    def _filter_local(self) -> None:
        self._render_local_table()

    @on(DataTable.RowHighlighted, "#local-table")
    def _loc_hi(self, ev: DataTable.RowHighlighted) -> None:
        if 0 <= ev.cursor_row < len(self.filtered_local):
            self._update_local_inspector(self.filtered_local[ev.cursor_row])

    def _selected_local(self) -> dict[str, Any] | None:
        idx = self.query_one("#local-table", DataTable).cursor_row
        return self.filtered_local[idx] if 0 <= idx < len(self.filtered_local) else None

    def _launch_local_choice(self, item: dict[str, Any], open_web: bool = False) -> None:
        if item.get("api_base"):
            self.dismiss({"action": "web" if open_web else "connect", "api_base": item["api_base"], "model": item["model"], "provider": item.get("provider", "local")})
            return
        repo = item.get("repo_id") or item.get("model") or ""
        quant = item.get("quant") or "UD-Q4_K_XL"
        _, _, is_moe = parse_params_from_repo(repo)
        fit = item.get("fit") or {}
        verdict = str(fit.get("verdict") or ("mmap" if "MMAP" in str(item.get("badge") or "") else "ok"))
        expected_gb = float(fit.get("total_gb") or fit.get("size_gb") or item.get("size_gb") or 0.0)
        ctx = int(item.get("ctx") or 32768)
        opt = build_optimal_launch_cmd(repo, quant=quant, ctx=ctx, is_moe=is_moe, verdict=verdict)
        def _on_launch_done(res: dict[str, Any] | None) -> None:
            if res and self.is_mounted:
                self.dismiss(res)

        self.app.push_screen(
            LaunchProgressModal(
                repo,
                quant,
                opt["cmd"],
                opt["port"],
                open_web=open_web,
                expected_gb=expected_gb,
                ctx=ctx,
                is_moe=is_moe,
                verdict=verdict,
                auto_evict=True,
            ),
            callback=_on_launch_done,
        )

    @on(DataTable.RowSelected, "#local-table")
    @on(Button.Pressed, "#loc-launch")
    def _loc_launch_btn(self) -> None:
        it = self._selected_local()
        if not it:
            return
        if it.get("provider") in ("runpod", "modal"):
            self.action_tab("tab-remote")
            return
        self._launch_local_choice(it, open_web=False)

    @on(Button.Pressed, "#loc-web")
    def _loc_web_btn(self) -> None:
        it = self._selected_local()
        if it:
            self._launch_local_choice(it, open_web=True)

    @on(Button.Pressed, "#loc-quants")
    def _loc_quants_btn(self) -> None:
        it = self._selected_local()
        if it and it.get("repo_id"):
            self._open_quant_modal(it["repo_id"])

    @on(Button.Pressed, "#loc-remote")
    def _loc_remote_btn(self) -> None:
        self.action_tab("tab-remote")

    @on(Button.Pressed, "#loc-unload")
    def _loc_unload_btn(self) -> None:
        from localcoder.web_ui import stop_local_model_servers

        res = stop_local_model_servers()
        self.dismiss({"action": "unload", "message": res.get("message", "Model unloaded.")})

    def _open_quant_modal(self, repo_id: str) -> None:
        def _after_quant(choice: dict[str, Any] | None) -> None:
            if not choice:
                return
            if choice.get("provider") == "local":
                self._launch_local_choice(choice, open_web=bool(choice.get("open_web")))
            else:
                self.action_tab("tab-remote")
                self._cur_remote = {
                    "modality": "llm",
                    "alias": repo_id.split("/")[-1].lower(),
                    "name": f"{repo_id.split('/')[-1]} ({choice['quant']})",
                    "repo_id": repo_id,
                    "quant": choice["quant"],
                    "min_vram_gb": int((choice.get("fit") or {}).get("size_gb") or 24),
                    "recommended_provider": choice["provider"],
                    "notes": f"Selected quant {choice['quant']} for {choice['provider'].title()}",
                }
                self.query_one("#rem-provider", Select).value = choice["provider"]
                self._update_remote_inspector(self._cur_remote)

        self.app.push_screen(QuantModal(repo_id), callback=_after_quant)

    # HuggingFace Tab (Live Search + Trending / Likes / Downloads Scorecard!)
    @on(Input.Submitted, "#hf-query")
    @on(Select.Changed, "#hf-sort")
    @on(Select.Changed, "#hf-modality")
    @on(Button.Pressed, "#hf-search-btn")
    def _hf_search(self) -> None:
        q = self.query_one("#hf-query", Input).value.strip()
        mod = str(self.query_one("#hf-modality", Select).value or "llm")
        sort = str(self.query_one("#hf-sort", Select).value or "trending")
        lbl = f"Searching HuggingFace ({mod}, {sort}) for '{q}'..." if q else f"Loading HuggingFace {sort} ({mod}) scorecard..."
        self.query_one("#hf-status", Static).update(lbl)
        self._run_hf_search(q, mod, sort)

    @work(thread=True)
    def _run_hf_search(self, q: str, mod: str, sort: str) -> None:
        if not q:
            res = fetch_hf_trending_models(sort=sort, modality=mod, limit=20)
        elif mod == "llm":
            res = search_hf_gguf(q, limit=18, sort=sort)
        else:
            res = search_hf_models(q, modality=mod, limit=18)
        if not self.is_mounted or not self.app.is_running:
            return
        try:
            self.app.call_from_thread(self._populate_hf, q, mod, sort, res)
        except Exception:
            pass

    def _populate_hf(self, q: str, mod: str, sort: str, res: list[dict[str, Any]]) -> None:
        if not self.is_mounted:
            return
        if res and "error" in res[0]:
            self.query_one("#hf-status", Static).update(f"HF search error: {res[0]['error']}")
            return
        self.hf_results = res
        hft = self.query_one("#hf-table", DataTable)
        hft.clear()
        for i, r in enumerate(res):
            hft.add_row(str(i + 1), r["repo_id"], f"{r['downloads']:,}", f"*{r['likes']:,}", "MoE" if r.get("is_moe") else "Dense/Media", key=str(i))
        title = f"for '{q}'" if q else f"({sort} · {mod})"
        self.query_one("#hf-status", Static).update(f"Loaded {len(res)} repos {title} — press Enter to score quants.")
        if res:
            hft.focus()

    @on(DataTable.RowSelected, "#hf-table")
    @on(Button.Pressed, "#hf-inspect-btn")
    def _hf_inspect(self) -> None:
        idx = self.query_one("#hf-table", DataTable).cursor_row
        if 0 <= idx < len(self.hf_results):
            self._open_quant_modal(self.hf_results[idx]["repo_id"])

    @on(Button.Pressed, "#hf-remote-btn")
    def _hf_to_remote(self) -> None:
        idx = self.query_one("#hf-table", DataTable).cursor_row
        if 0 <= idx < len(self.hf_results):
            r = self.hf_results[idx]
            mod = str(self.query_one("#hf-modality", Select).value or "llm")
            mod_n = "audio" if mod == "voice" else mod
            self._cur_remote = {
                "modality": mod_n,
                "alias": r["repo_id"].split("/")[-1].lower(),
                "name": r["repo_id"].split("/")[-1],
                "repo_id": r["repo_id"],
                "quant": "UD-Q4_K_XL",
                "min_vram_gb": 24,
                "recommended_provider": "modal",
                "notes": f"HuggingFace {mod_n} repo ({r['downloads']:,} downloads)",
            }
            self.action_tab("tab-remote")
            self._update_remote_inspector(self._cur_remote)

    # Remote Tab
    @on(Select.Changed, "#rem-mod-filter")
    def _rem_filter(self) -> None:
        self._render_remote_table()

    @on(DataTable.RowHighlighted, "#remote-table")
    def _rem_hi(self, ev: DataTable.RowHighlighted) -> None:
        shown = getattr(self, "_shown_remote", [])
        if 0 <= ev.cursor_row < len(shown):
            self._update_remote_inspector(shown[ev.cursor_row])

    @on(Select.Changed, "#rem-provider")
    @on(Select.Changed, "#rem-time")
    @on(Select.Changed, "#rem-usd")
    def _rem_opts_changed(self) -> None:
        self._update_guard_preview()

    def _run_remote_action(self, preview_only: bool = False) -> None:
        item = getattr(self, "_cur_remote", None)
        if not item:
            return
        prov = str(self.query_one("#rem-provider", Select).value or "modal")
        tcap = str(self.query_one("#rem-time", Select).value or "1h")
        ucap = float(str(self.query_one("#rem-usd", Select).value or "1.0"))

        if not preview_only and prov == "runpod" and not get_credential(prov):
            self.app.push_screen(
                KeyPromptModal(prov, f"Paste your {prov.title()} key to launch '{item['name']}' immediately."),
                callback=lambda val: self._run_remote_action(preview_only=False) if val else None,
            )
            return

        if not preview_only:
            self.query_one("#rem-result", Static).update(f"◆ Deploying {item['name']} on {prov.title()} (serverless/remote)...")
        self._exec_remote_worker(dict(item), prov, tcap, ucap, preview_only)

    @work(thread=True)
    def _exec_remote_worker(self, item: dict[str, Any], prov: str, tcap: str, ucap: float, preview_only: bool) -> None:
        mod = item["modality"]
        if mod == "llm":
            if prov == "runpod":
                res = runpod_launch(item["repo_id"], quant=item.get("quant", "UD-Q4_K_XL"), budget=tcap, max_usd=ucap, min_vram_gb=int(item.get("min_vram_gb", 24)), dry_run=preview_only)
            else:
                res = modal_deploy_llm(item["repo_id"], quant=item.get("quant", "UD-Q4_K_XL"), min_vram_gb=int(item.get("min_vram_gb", 24)), dry_run=preview_only)
        else:
            if prov == "runpod":
                res = runpod_launch_media(item["alias"], modality=mod, budget=tcap, max_usd=ucap, dry_run=preview_only)
            else:
                res = modal_deploy_media(item["alias"], modality=mod, dry_run=preview_only)
        if not self.is_mounted or not self.app.is_running:
            return
        try:
            self.app.call_from_thread(self._finish_remote_action, item, prov, mod, preview_only, res)
        except Exception:
            pass

    def _finish_remote_action(self, item: dict[str, Any], prov: str, mod: str, preview_only: bool, res: dict[str, Any]) -> None:
        if not self.is_mounted:
            return
        if preview_only or (not res.get("ok") and (res.get("code_preview") or res.get("startup_cmd"))):
            code = res.get("code_preview") or res.get("startup_cmd") or json.dumps(res, indent=2)
            sub = res.get("next_step") or res.get("deploy_cmd") or res.get("error") or f"{prov.title()} · {item['name']}"
            self.app.push_screen(ScriptPreviewModal(f"{prov.title()} · {item['name']}", sub, code))
        if res.get("ok"):
            msg = res.get("endpoint") or res.get("api_base") or res.get("note") or f"Ready on {prov.title()}!"
            self.query_one("#rem-result", Static).update(f"✓ {msg}")
            if not preview_only and mod == "llm" and res.get("api_base"):
                self.dismiss({"action": "connect", "api_base": res["api_base"], "model": res.get("model") or item["alias"], "provider": prov})
        elif res.get("error"):
            self.query_one("#rem-result", Static).update(f"! {res['error']}")

    @on(Button.Pressed, "#rem-deploy")
    def _rem_deploy_btn(self) -> None:
        self._run_remote_action(preview_only=False)

    @on(Button.Pressed, "#rem-preview")
    def _rem_preview_btn(self) -> None:
        self._run_remote_action(preview_only=True)

    @on(Button.Pressed, "#rem-connect-btn")
    def _rem_connect_url(self) -> None:
        url = self.query_one("#rem-connect-url", Input).value.strip()
        item = getattr(self, "_cur_remote", None) or {"modality": "llm", "alias": "remote-model"}
        if not url:
            return
        res = modal_connect(url, model=item["alias"], modality=item["modality"])
        self.query_one("#rem-result", Static).update(f"✓ Connected {res['modality']} -> {res['api_base']}")
        self._refresh_hw()
        if res["modality"] == "llm":
            self.dismiss({"action": "connect", "api_base": res["api_base"], "model": res["model"], "provider": res["provider"]})

    @on(Button.Pressed, "#rem-stop-all")
    def _rem_stop_all(self) -> None:
        stopped = stop_all_remote()
        self.query_one("#rem-result", Static).update(f"Stopped {len(stopped)} active pod(s).")
        self._refresh_hw()

    # Cloud API Tab
    @on(DataTable.RowHighlighted, "#cloud-table")
    def _cld_hi(self, ev: DataTable.RowHighlighted) -> None:
        if 0 <= ev.cursor_row < len(self.cloud_items):
            self._update_cloud_inspector(self.cloud_items[ev.cursor_row])

    def _connect_cloud(self, open_web: bool = False) -> None:
        item = getattr(self, "_cur_cloud", None)
        if not item:
            return
        prov = item["provider"]
        typed_key = self.query_one("#cld-key-in", Input).value.strip()
        if typed_key:
            save_credential(prov, typed_key)
            self.query_one("#cld-key-in", Input).value = ""
        key = get_credential(prov)
        if not key:
            self.app.push_screen(
                KeyPromptModal(prov, f"Paste your {prov.title()} API key to connect to {item['model']}."),
                callback=lambda val: self._connect_cloud(open_web=open_web) if val else None,
            )
            return
        self.dismiss({
            "action": "web" if open_web else "connect",
            "api_base": item.get("api_base") or (CLOUD_PROVIDER_DEFAULTS.get(prov) or {}).get("api_base", ""),
            "model": item["model"],
            "api_key": key if isinstance(key, str) else "",
            "provider": prov,
        })

    @on(DataTable.RowSelected, "#cloud-table")
    @on(Button.Pressed, "#cld-connect")
    def _cld_btn_connect(self) -> None:
        self._connect_cloud(open_web=False)

    @on(Button.Pressed, "#cld-web")
    def _cld_btn_web(self) -> None:
        self._connect_cloud(open_web=True)

    # Vault & Caps Tab
    @on(Button.Pressed, "#vault-save-key")
    def _vault_save(self) -> None:
        prov = str(self.query_one("#vault-prov", Select).value or "runpod")
        val = self.query_one("#vault-key", Input).value.strip()
        if not val:
            return
        save_credential(prov, val)
        self.query_one("#vault-key", Input).value = ""
        self.query_one("#vault-msg", Static).update(f"✓ Saved {prov} credential securely (chmod 0600).")
        self._render_cloud_table()
        self._refresh_hw()

    @on(Button.Pressed, "#cap-save-btn")
    def _cap_save(self) -> None:
        try:
            u = float(self.query_one("#cap-usd-in", Input).value.strip())
        except Exception:
            u = 1.0
        t = self.query_one("#cap-time-in", Input).value.strip() or "1h"
        self.limits = save_spending_limits(max_usd=u, max_budget=t)
        self.query_one("#vault-msg", Static).update(f"✓ Saved default caps: ${self.limits['max_usd']:.2f} / {self.limits['max_budget']}.")
        self._refresh_hw()


# ---------------------------------------------------------------------------
# Native Clipboard & Multimodal Attachment Helpers (Images, Finder Files, Drag-Drop, Text)
# ---------------------------------------------------------------------------

_ATTACH_DIR = Path.home() / ".localcoder" / "attachments"
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".heic"}
_MAX_ATTACH_TEXT_CHARS = 24000

_MACOS_CLIPBOARD_JXA = r"""
ObjC.import('AppKit');
ObjC.import('Foundation');
function run(argv) {
  const outPng = argv[0];
  const filesOnly = argv[1] === 'files_only';
  const pb = $.NSPasteboard.generalPasteboard;
  const items = pb.pasteboardItems;
  const files = [];
  if (items && items.count > 0) {
    for (let i = 0; i < items.count; i++) {
      const it = items.objectAtIndex(i);
      const u = it.stringForType('public.file-url');
      if (u) {
        const nsurl = $.NSURL.URLWithString(u);
        if (nsurl) {
          const fp = nsurl.filePathURL ? nsurl.filePathURL.path : nsurl.path;
          if (fp) files.push(ObjC.unwrap(fp));
        }
      }
    }
  }
  if (files.length > 0) {
    return JSON.stringify({kind: 'files', files: files});
  }
  if (filesOnly) {
    return JSON.stringify({kind: 'none'});
  }
  if ($.NSImage.canInitWithPasteboard(pb)) {
    const img = $.NSImage.alloc.initWithPasteboard(pb);
    if (img) {
      const tiff = img.TIFFRepresentation;
      if (tiff) {
        const rep = $.NSBitmapImageRep.imageRepWithData(tiff);
        if (rep) {
          const png = rep.representationUsingTypeProperties($.NSBitmapImageFileTypePNG, $({}));
          if (png && png.writeToFileAtomically(outPng, true)) {
            return JSON.stringify({
              kind: 'image',
              path: outPng,
              width: Number(rep.pixelsWide),
              height: Number(rep.pixelsHigh),
            });
          }
        }
      }
    }
  }
  const txt = pb.stringForType($.NSPasteboardTypeString);
  if (txt) {
    return JSON.stringify({kind: 'text', text: ObjC.unwrap(txt)});
  }
  return JSON.stringify({kind: 'empty'});
}
"""


def _normalize_candidate_path(tok: str) -> Path | None:
    s = (tok or "").strip()
    if not s:
        return None
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        s = s[1:-1]
    if s.startswith("file://"):
        parsed = urllib.parse.urlparse(s)
        s = urllib.parse.unquote(parsed.path)
    # Unescape terminal drag-and-drop backslash escapes (e.g. /Users/you/my\ file.png)
    if "\\" in s and not Path(s).exists():
        unesc = re.sub(r"\\([ \t'\"()&\[\];$!])", r"\1", s)
        s = unesc
    if not (s.startswith("/") or s.startswith("~/") or s.startswith("./") or s.startswith("../")):
        return None
    try:
        p = Path(s).expanduser()
        if p.is_file():
            return p.resolve()
    except Exception:
        return None
    return None


def _parse_pasted_file_paths(raw: str) -> list[Path]:
    """Parse one or more dragged/pasted local file paths; returns [] unless ALL parts are real files."""
    txt = (raw or "").strip()
    if not txt:
        return []
    # 1. Whole string as a single path (handles unescaped spaces in a single file path)
    single = _normalize_candidate_path(txt)
    if single is not None:
        return [single]

    # 2. Multi-line file paths (Finder / multi-file copy)
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if len(lines) > 1:
        line_paths: list[Path] = []
        for ln in lines:
            p = _normalize_candidate_path(ln)
            if p is None:
                line_paths = []
                break
            line_paths.append(p)
        if line_paths:
            return line_paths

    # 3. Shell-style space-separated drag-and-drop paths (e.g. /a/b\ 1.png '/a/c 2.png')
    try:
        tokens = shlex.split(txt)
    except Exception:
        tokens = []
    if tokens:
        tok_paths: list[Path] = []
        for tok in tokens:
            p = _normalize_candidate_path(tok)
            if p is None:
                return []
            tok_paths.append(p)
        return tok_paths
    return []


def _peek_macos_clipboard_files() -> list[Path]:
    """Fast check for Finder public.file-url entries so Cmd+V of copied files resolves full paths."""
    if sys.platform != "darwin":
        return []
    try:
        r = subprocess.run(
            ["osascript", "-l", "JavaScript", "-e", _MACOS_CLIPBOARD_JXA, "", "files_only"],
            capture_output=True,
            text=True,
            timeout=1.2,
        )
        if r.returncode != 0 or not r.stdout.strip():
            return []
        data = json.loads(r.stdout.strip())
        if data.get("kind") == "files":
            out: list[Path] = []
            for fp in data.get("files") or []:
                p = Path(fp)
                if p.is_file():
                    out.append(p.resolve())
            return out
    except Exception:
        return []
    return []


def _read_system_clipboard() -> dict[str, Any]:
    """Read OS clipboard: Finder files -> clipboard image -> plain text (macOS native JXA + cross-platform fallback)."""
    _ATTACH_DIR.mkdir(parents=True, exist_ok=True)
    out_png = _ATTACH_DIR / f"clip_{int(time.time() * 1000)}.png"

    if sys.platform == "darwin":
        try:
            r = subprocess.run(
                ["osascript", "-l", "JavaScript", "-e", _MACOS_CLIPBOARD_JXA, str(out_png), "all"],
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            if r.returncode == 0 and r.stdout.strip():
                return json.loads(r.stdout.strip())
        except Exception:
            pass

    # Cross-platform fallback (Linux / Windows / macOS PIL)
    try:
        from PIL import Image, ImageGrab

        grabbed = ImageGrab.grabclipboard()
        if isinstance(grabbed, list):
            files = [str(Path(f).resolve()) for f in grabbed if Path(f).is_file()]
            if files:
                return {"kind": "files", "files": files}
        elif grabbed is not None and isinstance(grabbed, Image.Image):
            grabbed.save(out_png, format="PNG")
            return {"kind": "image", "path": str(out_png), "width": grabbed.width, "height": grabbed.height}
    except Exception:
        pass

    for cmd in (["pbpaste"], ["wl-paste", "-n"], ["xclip", "-selection", "clipboard", "-o"], ["xsel", "--clipboard", "--output"]):
        if shutil.which(cmd[0]):
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=1.2)
                if r.returncode == 0 and r.stdout:
                    return {"kind": "text", "text": r.stdout}
            except Exception:
                pass
    return {"kind": "empty"}


def _prepare_attachment(path: Path, *, width: int = 0, height: int = 0) -> dict[str, Any]:
    p = path.expanduser().resolve()
    ext = p.suffix.lower()
    size_kb = max(1, int(round(p.stat().st_size / 1024))) if p.is_file() else 0
    if ext in _IMAGE_EXTS:
        if (not width or not height) and p.is_file():
            try:
                from PIL import Image

                with Image.open(p) as im:
                    width, height = im.size
            except Exception:
                pass
        mime = mimetypes.guess_type(str(p))[0] or "image/png"
        return {
            "kind": "image",
            "path": str(p),
            "name": p.name,
            "width": width,
            "height": height,
            "size_kb": size_kb,
            "mime": mime,
        }
    return {
        "kind": "file",
        "path": str(p),
        "name": p.name,
        "size_kb": size_kb,
    }


def _encode_image_data_url(path: Path, max_side: int = 1600) -> str:
    """Encode a local image file as a base64 data URL (auto-resizing huge 4K screenshots for fast VLM inference)."""
    raw_bytes = path.read_bytes()
    mime = "image/png"
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw_bytes)) as im:
            w, h = im.size
            need_resize = max(w, h) > max_side
            need_convert = path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp")
            if need_resize:
                scale = max_side / float(max(w, h))
                im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
            if need_resize or need_convert or len(raw_bytes) > 1_400_000:
                buf = io.BytesIO()
                if len(raw_bytes) > 1_400_000 and im.mode not in ("RGBA", "LA"):
                    im.convert("RGB").save(buf, format="JPEG", quality=88, optimize=True)
                    mime = "image/jpeg"
                else:
                    im.save(buf, format="PNG", optimize=True)
                    mime = "image/png"
                raw_bytes = buf.getvalue()
            else:
                mime = mimetypes.guess_type(str(path))[0] or "image/png"
    except Exception:
        mime = mimetypes.guess_type(str(path))[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(raw_bytes).decode('ascii')}"


def _read_file_attachment_block(path: Path) -> str:
    """Read a text/code/PDF file cleanly into prompt context for the model."""
    p = path.expanduser().resolve()
    name = p.name
    if not p.is_file():
        return f"[Attached file missing: {p}]"
    ext = p.suffix.lower()
    if ext == ".pdf":
        for mod_name in ("pypdf", "fitz"):
            try:
                if mod_name == "pypdf":
                    import pypdf

                    reader = pypdf.PdfReader(str(p))
                    txt = "\n".join((pg.extract_text() or "") for pg in reader.pages[:20]).strip()
                else:
                    import fitz

                    doc = fitz.open(str(p))
                    txt = "\n".join(doc[i].get_text() for i in range(min(20, len(doc)))).strip()
                if txt:
                    return f"[Attached PDF: {name} ({p})]\n{txt[:_MAX_ATTACH_TEXT_CHARS]}"
            except Exception:
                continue
        return f"[Attached PDF: {name} ({p}) — use tools if you need to inspect its contents]"
    try:
        raw = p.read_bytes()
        if b"\x00" in raw[:4096]:
            return f"[Attached binary file: {name} ({p}, {len(raw) // 1024} KB)]"
        txt = raw.decode("utf-8", errors="replace")
        truncated = "\n... [truncated]" if len(txt) > _MAX_ATTACH_TEXT_CHARS else ""
        return f"[Attached file: {name} ({p})]\n```\n{txt[:_MAX_ATTACH_TEXT_CHARS]}{truncated}\n```"
    except Exception as e:
        return f"[Attached file: {name} ({p}) — read error: {e}]"


class LKChatInput(Input):
    """Enhanced bottom composer input: supports Cmd+V & Ctrl+V for images, Finder files, drag-drop, and multi-line text!"""

    BINDINGS = [
        Binding("super+v", "paste", "Paste", show=False),
        Binding("alt+v", "paste", "Paste", show=False),
    ]

    def action_paste(self) -> None:
        if hasattr(self.app, "action_paste_clipboard"):
            self.app.action_paste_clipboard()  # type: ignore[attr-defined]
        else:
            super().action_paste()

    def action_delete_left(self) -> None:
        # Backspace on an empty input pops the most recent attachment chip (ergonomic!)
        if not self.value and hasattr(self.app, "pop_last_attachment"):
            if self.app.pop_last_attachment():  # type: ignore[attr-defined]
                return
        super().action_delete_left()

    def on_paste(self, event: events.Paste) -> None:
        # Must call prevent_default() so Input._on_paste does NOT also insert line 0 into self.value!
        event.prevent_default()
        event.stop()
        raw = event.text or ""
        app = self.app
        if hasattr(app, "_handle_bracketed_paste"):
            app._handle_bracketed_paste(raw)  # type: ignore[attr-defined]
            return
        if raw:
            line = raw.splitlines()[0]
            self.insert_text_at_cursor(line)


# ---------------------------------------------------------------------------
# Main Fixed-Bottom Agentic Chat TUI (`LKApp`) — Antigravity-Clean!
# ---------------------------------------------------------------------------

class LKApp(App[dict[str, Any] | None]):
    """◆ LK · LocalKoder — Fixed-Bottom Full-Screen Agentic Coding & Multimodal TUI."""

    CSS = LK_CSS
    TITLE = "LK · LocalKoder"
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [
        Binding("ctrl+p", "open_studio('tab-local')", "Models", show=False, priority=True),
        Binding("ctrl+r", "open_studio('tab-remote')", "Remote GPUs", show=False, priority=True),
        Binding("ctrl+k", "open_studio('tab-vault')", "Keys & Caps", show=False, priority=True),
        Binding("ctrl+o", "toggle_details", "Expand/Collapse", show=False, priority=True),
        Binding("ctrl+v", "paste_clipboard", "Paste Img/File/Text", show=False, priority=True),
        Binding("alt+v", "paste_clipboard", "Paste Img/File/Text", show=False, priority=True),
        Binding("super+v", "paste_clipboard", "Paste Img/File/Text", show=False, priority=True),
        Binding("alt+m", "steer_now", "Steer / Send Now", show=False, priority=True),
        Binding("ctrl+s", "steer_now", "Steer / Send Now", show=False, priority=True),
        Binding("f2", "steer_now", "Steer / Send Now", show=False, priority=True),
        Binding("escape", "interrupt_gen", "Interrupt", show=False),
        Binding("ctrl+c", "quit_or_interrupt", "Quit", show=False, priority=True),
    ]

    def __init__(
        self,
        *,
        cwd: Path | None = None,
        api_base: str = "",
        model: str = "",
        api_key: str = "",
        sandbox: str = "workspace",
        mode: str = "build",
    ) -> None:
        super().__init__()
        self.cwd = (cwd or Path.cwd()).resolve()
        self.api_base = (api_base or "").rstrip("/")
        self.model = model or ""
        self.api_key = api_key or ""
        self.provider = "local" if self.api_base and ("127.0.0.1" in self.api_base or "localhost" in self.api_base) else ("remote" if self.api_base else "")
        self.sandbox = sandbox
        self.agent_mode = mode  # "build" | "plan"
        self.hw = get_hardware_profile()
        self.memory = MemoryStore(self.cwd)
        self.checkpoints = CheckpointManager(self.cwd)
        self.skills = SkillCatalog(self.cwd)

        self.history: list[dict[str, Any]] = []
        self.queued_messages: list[str] = []
        self.pending_attachments: list[dict[str, Any]] = []
        self.generating = False
        self.abort_evt = threading.Event()
        self._active_conn: http.client.HTTPConnection | None = None
        self._active_resp: http.client.HTTPResponse | None = None
        self._active_sock: socket.socket | None = None
        self._last_ctrl_c = 0.0
        self._ctrl_c_notice_until = 0.0
        self.details_expanded = False
        self._turn_t0 = 0.0
        self._turn_tokens = 0
        self._turn_stage = ""
        self._turn_think_tail = ""
        self._anim_frame = 0
        self._steer_pending = ""
        self._detail_widgets: list[Static] = []
        self._toggle_pairs: dict[int, tuple[Static, Static]] = {}

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="chat-scroll"):
            with Container(id="welcome-card"):
                yield Static("◆ LK · LocalKoder", classes="w-brand")
                bw = int(round(self.hw.get("bandwidth_gbps", 0)))
                yield Static(
                    f"{self.hw['chip']} ({self.hw['total_ram_gb']}G · {bw} GB/s · {self.hw['gpu_budget_gb']}G safe GPU) · cwd: {self.cwd}\n"
                    "Commands: /model · /hf · /remote (Modal/RunPod + LLM/Image/Video/Voice) · /paste · /attach · /keys · /web · /plan · /build · /undo · /clear",
                    classes="w-sub",
                )

        # Live strip directly above composer: Attachments + 2-Line agy-style Thinking + Queue (NEVER appends duplicate lines!)
        with Vertical(id="live-strip"):
            yield Static("", id="attach-line")
            yield Static("", id="status-line")
            yield Static("", id="thought-line")
            yield Static("", id="queue-line")

        # Pinned bottom composer — ALWAYS stays anchored at the bottom!
        with Container(id="composer-wrap"):
            with Horizontal(id="composer-row"):
                yield Static("›", id="prompt-glyph")
                yield LKChatInput(placeholder="Ask anything, Ctrl+V/Cmd+V paste image/file, @file, /model, /remote...", id="chat-input")

        # Bottom status strip: Tips & Menus LOWER-LEFT · Model & Mode LOWER-RIGHT!
        with Horizontal(id="bottom-bar"):
            yield Static(
                "Ctrl+P Models · Ctrl+V Paste Img/File · Ctrl+R Remote · /unload · Ctrl+C×2 Quit",
                id="tips-left",
            )
            yield Static("", id="model-right")

    def on_mount(self) -> None:
        # Auto-discover any already-running local model server (<0.4s)
        if not self.api_base:
            live = discover_live_local_models(timeout=0.4)
            if live:
                self.api_base = live[0]["api_base"]
                self.model = live[0]["model"]
                self.provider = live[0].get("provider", "local")
        self._update_bottom_right()
        self.set_interval(0.11, self._tick_status_line)
        self.query_one("#chat-input", Input).focus()

    def on_unmount(self) -> None:
        self.abort_evt.set()
        self._abort_active_http()

    def _ui(self, fn, *args) -> None:
        """Thread-safe UI callback that never raises if the app is shutting down."""
        if not self.is_running:
            return
        try:
            self.call_from_thread(fn, *args)
        except Exception:
            pass

    def _abort_active_http(self) -> None:
        """Immediately tear down the active TCP socket (during prefill OR SSE streaming) so Esc/Ctrl+C stops in <10ms."""
        conn = self._active_conn
        resp = self._active_resp
        raw_sock = self._active_sock
        self._active_conn = None
        self._active_resp = None
        self._active_sock = None

        socks = []
        if raw_sock is not None:
            socks.append(raw_sock)
        if conn is not None and getattr(conn, "sock", None) is not None:
            socks.append(conn.sock)
        if resp is not None:
            fp = getattr(resp, "fp", None)
            fp_sock = getattr(getattr(fp, "raw", None), "_sock", None) or getattr(fp, "_sock", None)
            if fp_sock is not None:
                socks.append(fp_sock)

        seen: set[int] = set()
        for s in socks:
            if id(s) in seen:
                continue
            seen.add(id(s))
            try:
                s.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                s.close()
            except Exception:
                pass
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass

    def _short_model_name(self) -> str:
        if not self.api_base or not self.model:
            return "No model (Ctrl+P)"
        s = self.model.split("/")[-1]
        s = re.sub(r"-GGUF(?=:|$)", "", s, flags=re.IGNORECASE)
        return s[:32]

    def _update_bottom_right(self) -> None:
        mode_tag = "Plan" if self.agent_mode == "plan" else "Build"
        if self.api_base:
            self.query_one("#model-right", Static).update(
                f"[bold #34d399]●[/] [bold #f8fafc]{self._short_model_name()}[/] [dim]·[/] [#f59e0b]{mode_tag}[/]"
            )
        else:
            self.query_one("#model-right", Static).update(
                f"[bold #f59e0b]○[/] [bold #94a3b8]No model (Ctrl+P)[/] [dim]·[/] [#64748b]{mode_tag}[/]"
            )
        self.query_one("#prompt-glyph", Static).update("◇" if self.agent_mode == "plan" else "›")

    def _refresh_attach_bar(self) -> None:
        al = self.query_one("#attach-line", Static)
        if not self.pending_attachments:
            al.remove_class("active")
            al.update("")
            return
        chips: list[str] = []
        for idx, att in enumerate(self.pending_attachments, 1):
            k = att.get("kind")
            if k == "image":
                dims = f" {att['width']}×{att['height']}" if att.get("width") and att.get("height") else ""
                chips.append(f"[bold #38bdf8]🖼 #{idx} {att['name']}[/][#64748b]{dims}[/]")
            elif k == "text":
                chips.append(f"[bold #a78bfa]📄 #{idx} Pasted ({att.get('lines', 1)} lines)[/]")
            else:
                chips.append(f"[bold #34d399]📎 #{idx} {att['name']}[/][#64748b] {att.get('size_kb', 0)}K[/]")
        al.add_class("active")
        al.update(f"{'  '.join(chips)}   [#64748b](Backspace on empty or /clear-attach to remove)[/]")

    def add_attachment(self, att: dict[str, Any]) -> None:
        self.pending_attachments.append(att)
        self._refresh_attach_bar()

    def pop_last_attachment(self) -> bool:
        if not self.pending_attachments:
            return False
        self.pending_attachments.pop()
        self._refresh_attach_bar()
        return True

    def _insert_into_focused_input(self, text: str) -> None:
        w = self.focused
        if not isinstance(w, Input):
            w = self.query_one("#chat-input", Input)
        sel = w.selection
        if sel.is_empty:
            w.insert_text_at_cursor(text)
        else:
            w.replace(text, *sel)

    def _attach_or_insert_text(self, raw: str) -> None:
        if not raw:
            return
        # 1. Existing local file paths (drag-and-drop, copied path, file:// URL)?
        paths = _parse_pasted_file_paths(raw)
        if paths:
            for p in paths:
                self.add_attachment(_prepare_attachment(p))
            return
        # 2. Multi-line text -> preserve all lines as a clean pasted-text chip (never drop lines 2..N!)
        cleaned = raw.replace("\r\n", "\n").replace("\r", "\n")
        if "\n" in cleaned.strip():
            lines_n = len(cleaned.strip().splitlines())
            self.add_attachment({
                "kind": "text",
                "name": f"pasted_{lines_n}L.txt",
                "text": cleaned,
                "lines": lines_n,
            })
            return
        # 3. Normal single-line text -> insert at cursor cleanly
        self._insert_into_focused_input(cleaned.strip("\n"))

    def _handle_bracketed_paste(self, raw: str) -> None:
        """Called by LKChatInput on Cmd+V or drag-and-drop onto the terminal."""
        # Case A: Terminal sent empty bracketed paste (common when Cmd+V is pressed with an image in clipboard!)
        if not raw.strip():
            self.action_paste_clipboard()
            return
        # Case B: Exact local file paths (drag-and-drop or copied full path)
        paths = _parse_pasted_file_paths(raw)
        if paths:
            for p in paths:
                self.add_attachment(_prepare_attachment(p))
            return
        # Case C: macOS Finder Cmd+C -> Terminal Cmd+V pastes bare filenames (e.g. "xray.png") while
        # Finder also holds the real public.file-url on NSPasteboard! Match & attach the full path!
        if sys.platform == "darwin" and len(raw) < 1024:
            cand_lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            if cand_lines and all("/" not in ln for ln in cand_lines):
                cb_files = _peek_macos_clipboard_files()
                if cb_files:
                    cb_names = {p.name for p in cb_files}
                    if all(ln in cb_names for ln in cand_lines):
                        for p in cb_files:
                            self.add_attachment(_prepare_attachment(p))
                        return
        # Case D: Text (single-line insert or multi-line preserved chip)
        self._attach_or_insert_text(raw)

    def action_paste_clipboard(self) -> None:
        """Ctrl+V / Alt+V / Cmd+V: paste real macOS/OS clipboard images, Finder files, or text!"""
        focused = self.focused
        # Inside modal inputs (API keys, HF search), paste plain text from OS clipboard cleanly
        if isinstance(focused, Input) and not isinstance(focused, LKChatInput):
            cb = _read_system_clipboard()
            if cb.get("kind") == "text" and cb.get("text"):
                self._insert_into_focused_input(cb["text"].splitlines()[0])
            elif cb.get("kind") == "files" and cb.get("files"):
                self._insert_into_focused_input(cb["files"][0])
            return

        cb = _read_system_clipboard()
        kind = cb.get("kind")
        if kind == "files":
            for fp in cb.get("files") or []:
                p = Path(fp)
                if p.is_file():
                    self.add_attachment(_prepare_attachment(p))
            return
        if kind == "image" and cb.get("path"):
            p = Path(cb["path"])
            if p.is_file():
                self.add_attachment(
                    _prepare_attachment(p, width=int(cb.get("width") or 0), height=int(cb.get("height") or 0))
                )
            return
        if kind == "text" and cb.get("text"):
            self._attach_or_insert_text(cb["text"])
            return
        # Nothing in clipboard
        self._ctrl_c_notice_until = time.time() + 2.0
        self._turn_stage = "Clipboard empty (copy an image, Finder file, or text, then press Ctrl+V)"
        self._tick_status_line()

    def _tick_status_line(self) -> None:
        if not self.is_running or isinstance(self.screen, ModalScreen):
            return
        try:
            sl = self.query_one("#status-line", Static)
            tl = self.query_one("#thought-line", Static)
            ql = self.query_one("#queue-line", Static)
        except Exception:
            return
        now = time.time()

        if self.generating:
            self._anim_frame = (self._anim_frame + 1) % 10000
            el = max(0.1, now - self._turn_t0)
            spinners = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
            sp = spinners[self._anim_frame % len(spinners)]
            stage_txt = "Interrupting…" if self.abort_evt.is_set() else (self._turn_stage or "Thinking")
            palette = ("#64748b", "#94a3b8", "#38bdf8", "#f59e0b", "#fde68a", "#f59e0b", "#38bdf8", "#94a3b8")
            wave = [f"[bold {palette[(i - self._anim_frame) % len(palette)]}]{ch}[/]" for i, ch in enumerate(stage_txt)]
            shimmer = "".join(wave)
            tps = f" [#475569]·[/] [#38bdf8]{self._turn_tokens / el:.1f} tok/s[/]" if self._turn_tokens > 0 else ""
            hint = "Ctrl+C again to quit" if self.abort_evt.is_set() else "Esc stop · Alt+M steer · Ctrl+C×2 quit"
            sl.add_class("active")
            sl.update(f"[bold #f59e0b]{sp}[/] {shimmer}  [#94a3b8]{el:.1f}s[/]{tps}   [#64748b]({hint})[/]")

            # Exactly ONE subtle line directly BELOW Thinking (like agy!) — never crammed on the same line, never wraps!
            if self._turn_think_tail and "Thinking" in stage_txt and not self.abort_evt.is_set():
                max_w = max(28, int(getattr(self.size, "width", 100) or 100) - 10)
                snippet = self._turn_think_tail
                if len(snippet) > max_w:
                    snippet = "…" + snippet[-(max_w - 1):]
                safe_tail = snippet.replace("[", "\\[").replace("]", "\\]")
                tl.add_class("active")
                tl.update(f"  [#64748b italic]{safe_tail}[/]")
            else:
                tl.remove_class("active")
                tl.update("")
        elif now < self._ctrl_c_notice_until and self._turn_stage:
            sl.add_class("active")
            sl.update(f"[#94a3b8]{self._turn_stage}[/]")
            tl.remove_class("active")
            tl.update("")
        else:
            sl.remove_class("active")
            sl.update("")
            tl.remove_class("active")
            tl.update("")

        ql = self.query_one("#queue-line", Static)
        if self.queued_messages:
            ql.add_class("active")
            preview = self.queued_messages[0][:72]
            extra = f" (+{len(self.queued_messages)-1} more)" if len(self.queued_messages) > 1 else ""
            ql.update(f"Queued: {preview}{extra}   (press Alt+M or Ctrl+S to steer immediately)")
        else:
            ql.remove_class("active")
            ql.update("")

    def _scroll_bottom(self) -> None:
        self.query_one("#chat-scroll", VerticalScroll).scroll_end(animate=False)

    def _append_widget(self, w) -> None:
        self.query_one("#chat-scroll", VerticalScroll).mount(w)
        self._scroll_bottom()

    # Clicking lower-right model opens Studio; clicking a Thought/Tool header toggles its details!
    def on_click(self, event) -> None:
        w = getattr(event, "widget", None)
        wid = getattr(w, "id", "")
        if wid == "model-right":
            self.action_open_studio("tab-local")
            return
        if wid == "tips-left":
            self.action_open_studio("tab-remote")
            return
        if w is not None and id(w) in self._toggle_pairs:
            hdr, det = self._toggle_pairs[id(w)]
            det.toggle_class("hidden")
            txt = str(getattr(hdr, "content", "") or "")
            if txt.startswith("▸ "):
                hdr.update("▾ " + txt[2:])
            elif txt.startswith("▾ "):
                hdr.update("▸ " + txt[2:])

    def action_open_studio(self, initial_tab: str = "tab-local") -> None:
        def _after_studio(res: dict[str, Any] | None) -> None:
            self.query_one("#chat-input", Input).focus()
            if not res:
                return
            if res.get("action") == "unload":
                self.api_base = ""
                self.model = ""
                self.provider = ""
                self._update_bottom_right()
                self._append_widget(Static(f"■ {res.get('message') or 'Model unloaded — RAM reclaimed!'}", classes="turn-sys"))
                return
            if res.get("action") == "web":
                self.exit({"action": "web", "api_base": res.get("api_base") or self.api_base, "model": res.get("model") or self.model, "api_key": res.get("api_key") or self.api_key})
                return
            if res.get("api_base"):
                self.api_base = str(res["api_base"]).rstrip("/")
                self.model = str(res.get("model") or "local")
                self.api_key = str(res.get("api_key") or "")
                self.provider = str(res.get("provider") or "local")
                self._update_bottom_right()
                self._append_widget(Static(f"✓ Connected to {self.model} ({self.api_base})", classes="turn-sys"))

        self.push_screen(StudioModal(initial_tab=initial_tab), callback=_after_studio)

    def action_toggle_details(self) -> None:
        self.details_expanded = not self.details_expanded
        for w in self._detail_widgets:
            w.set_class(not self.details_expanded, "hidden")

    def action_interrupt_gen(self) -> None:
        if self.generating:
            self.abort_evt.set()
            self._turn_stage = "Interrupting…"
            self._turn_think_tail = ""
            self._abort_active_http()
            self._tick_status_line()

    def action_quit_or_interrupt(self) -> None:
        """Ctrl+C once: abort active stream OR clear input/attachments (or arm quit); Ctrl+C twice within 2.5s: quit."""
        now = time.time()
        if self.generating:
            if self.abort_evt.is_set() or (now - self._last_ctrl_c) < 2.5:
                self.abort_evt.set()
                self._abort_active_http()
                self.exit({"action": "quit"})
                return
            self._last_ctrl_c = now
            self.action_interrupt_gen()
            return

        # Idle: if focused input (main composer or modal input) or pending attachments have content, 1st Ctrl+C clears them!
        focused = self.focused
        cleared = False
        if isinstance(focused, Input) and not isinstance(focused, LKChatInput):
            if focused.value:
                focused.value = ""
                cleared = True
        else:
            inp = self.query_one("#chat-input", Input)
            if inp.value:
                inp.value = ""
                cleared = True
            if self.pending_attachments:
                self.pending_attachments.clear()
                self._refresh_attach_bar()
                cleared = True

        if cleared:
            self._last_ctrl_c = now
            self._ctrl_c_notice_until = now + 2.5
            self._turn_stage = "Cleared input · press Ctrl+C again to quit"
            self._tick_status_line()
            return

        # Empty input: 2nd Ctrl+C within 2.5s quits immediately; 1st Ctrl+C arms quit notice!
        if (now - self._last_ctrl_c) < 2.5:
            self._abort_active_http()
            self.exit({"action": "quit"})
            return

        self._last_ctrl_c = now
        self._ctrl_c_notice_until = now + 2.5
        self._turn_stage = "Press Ctrl+C again to quit"
        self._tick_status_line()

    def action_steer_now(self) -> None:
        """Alt+M / Ctrl+S / F2: immediately interrupt current turn and steer agent with typed/queued message!"""
        inp = self.query_one("#chat-input", Input)
        typed = inp.value.strip()
        if typed:
            inp.value = ""
            if self.generating:
                self._steer_pending = typed
                self.action_interrupt_gen()
            else:
                self._handle_user_input(typed)
        elif self.queued_messages and self.generating:
            self._steer_pending = self.queued_messages.pop(0)
            self.action_interrupt_gen()

    @on(Input.Submitted, "#chat-input")
    def _on_submit(self, ev: Input.Submitted) -> None:
        text = ev.value.strip()
        ev.input.value = ""
        if not text and not self.pending_attachments:
            return
        if text.startswith("/") and not self.pending_attachments:
            self._handle_slash(text)
            return
        if self.generating:
            if text:
                self.queued_messages.append(text)
                self._tick_status_line()
            return
        self._handle_user_input(text)

    def _handle_slash(self, cmd_line: str) -> None:
        parts = cmd_line.strip().split(None, 1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""
        if cmd in ("/model", "/models"):
            self.action_open_studio("tab-local")
        elif cmd in ("/hf", "/search", "/quants", "/trending"):
            self.action_open_studio("tab-hf")
        elif cmd == "/paste":
            self.action_paste_clipboard()
        elif cmd == "/attach":
            if not arg:
                self._append_widget(Static("Usage: /attach /path/to/image_or_file  (or press Ctrl+V / Cmd+V / drag-drop)", classes="turn-sys"))
                return
            paths = _parse_pasted_file_paths(arg)
            if not paths:
                cand = (self.cwd / arg).resolve()
                if cand.is_file():
                    paths = [cand]
            if not paths:
                self._append_widget(Static(f"File not found: {arg}", classes="turn-err"))
                return
            for p in paths:
                self.add_attachment(_prepare_attachment(p))
        elif cmd in ("/clear-attach", "/unattach"):
            self.pending_attachments.clear()
            self._refresh_attach_bar()
        elif cmd in ("/unload", "/stop"):
            from localcoder.web_ui import stop_local_model_servers

            r = stop_local_model_servers()
            self.api_base = ""
            self.model = ""
            self.provider = ""
            self._update_bottom_right()
            self._append_widget(Static(f"■ {r.get('message')}", classes="turn-sys"))
        elif cmd == "/remote":
            self.action_open_studio("tab-remote")
        elif cmd in ("/keys", "/limits", "/caps", "/monitor"):
            self.action_open_studio("tab-vault")
        elif cmd == "/cloud":
            self.action_open_studio("tab-cloud")
        elif cmd == "/web":
            self.exit({"action": "web", "api_base": self.api_base, "model": self.model, "api_key": self.api_key})
        elif cmd == "/plan":
            self.agent_mode = "plan"
            self._update_bottom_right()
            self._append_widget(Static("◇ Switched to PLAN mode (read-only architect).", classes="turn-sys"))
        elif cmd == "/build":
            self.agent_mode = "build"
            self._update_bottom_right()
            self._append_widget(Static("● Switched to BUILD mode (full tools enabled).", classes="turn-sys"))
        elif cmd == "/undo":
            res = self.checkpoints.revert()
            self._append_widget(Static(f"↩ {res.get('restored') or res.get('error')}", classes="turn-sys"))
        elif cmd == "/clear":
            self.history.clear()
            self.pending_attachments.clear()
            self._refresh_attach_bar()
            sc = self.query_one("#chat-scroll", VerticalScroll)
            for child in list(sc.children):
                if child.id != "welcome-card":
                    child.remove()
            self._detail_widgets.clear()
            self._toggle_pairs.clear()
        elif cmd in ("/memory", "/skills"):
            if cmd == "/memory":
                m = self.memory.read_all()
                self._append_widget(Static(m.get("project") or m.get("global") or "(No memory saved yet)", classes="turn-sys"))
            else:
                sks = ", ".join(s["name"] for s in self.skills.list_skills())
                self._append_widget(Static(f"Loaded skills (0 startup tokens): {sks}", classes="turn-sys"))
        elif cmd in ("/exit", "/quit"):
            self._abort_active_http()
            self.exit({"action": "quit"})
        else:
            self._append_widget(
                Static(
                    "Commands: /model  /hf  /remote  /cloud  /paste  /attach  /clear-attach  /keys  /web  /unload  /plan  /build  /undo  /memory  /skills  /clear  /exit",
                    classes="turn-sys",
                )
            )

    def _handle_user_input(self, text: str) -> None:
        attachments = list(self.pending_attachments)
        self.pending_attachments.clear()
        self._refresh_attach_bar()

        if not self.api_base:
            self.pending_attachments = attachments
            self._refresh_attach_bar()
            self._append_widget(Static(f"› {text or '(attachments)'}", classes="turn-user"))
            self._append_widget(Static("No model connected yet — opening Studio (Ctrl+P) to pick Local, Remote GPU, or Cloud API...", classes="turn-err"))
            self.action_open_studio("tab-local")
            return

        expanded, at_attached = expand_at_file_mentions(self.cwd, text)
        badge_parts: list[str] = list(at_attached)
        extra_blocks: list[str] = []
        image_atts: list[dict[str, Any]] = []

        for att in attachments:
            k = att.get("kind")
            if k == "image":
                image_atts.append(att)
                dims = f" {att['width']}×{att['height']}" if att.get("width") and att.get("height") else ""
                badge_parts.append(f"🖼 {att['name']}{dims}")
            elif k == "text":
                badge_parts.append(f"📄 pasted ({att.get('lines', 1)}L)")
                extra_blocks.append(f"[Pasted text]\n{att.get('text', '')}")
            else:
                badge_parts.append(f"📎 {att['name']}")
                extra_blocks.append(_read_file_attachment_block(Path(att["path"])))

        full_text = expanded
        if extra_blocks:
            full_text = (full_text + "\n\n" if full_text else "") + "\n\n".join(extra_blocks)
        if not full_text and image_atts:
            full_text = "Analyze the attached image(s)."

        if image_atts:
            content_parts: list[dict[str, Any]] = [{"type": "text", "text": full_text}]
            for att in image_atts:
                try:
                    data_url = _encode_image_data_url(Path(att["path"]))
                    content_parts.append({"type": "image_url", "image_url": {"url": data_url}})
                except Exception as e:
                    content_parts.append({"type": "text", "text": f"[Failed to read image {att['name']}: {e}]"})
            user_content: Any = content_parts
        else:
            user_content = full_text

        disp_main = text or "Analyze attached image(s)"
        disp = disp_main + (f"  [{', '.join(badge_parts)}]" if badge_parts else "")
        self._append_widget(Static(f"› {disp}", classes="turn-user"))
        self.history.append({"role": "user", "content": user_content})
        self.generating = True
        self.abort_evt.clear()
        self._turn_t0 = time.time()
        self._turn_tokens = 0
        self._turn_stage = "Thinking"
        self._turn_think_tail = ""
        self._tick_status_line()
        self._run_agent_turn()

    def _open_stream_conn(self, url: str, payload_bytes: bytes, headers: dict[str, str]) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        parsed = urllib.parse.urlparse(url)
        is_https = parsed.scheme == "https"
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if is_https else 80)
        path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        conn: http.client.HTTPConnection = (
            http.client.HTTPSConnection(host, port, timeout=180)
            if is_https
            else http.client.HTTPConnection(host, port, timeout=180)
        )
        self._active_conn = conn
        conn.connect()
        self._active_sock = getattr(conn, "sock", None)
        conn.request("POST", path, body=payload_bytes, headers=headers)
        resp = conn.getresponse()
        self._active_resp = resp
        if self._active_sock is None:
            fp = getattr(resp, "fp", None)
            self._active_sock = getattr(getattr(fp, "raw", None), "_sock", None) or getattr(fp, "_sock", None)
        return conn, resp

    @work(thread=True)
    def _run_agent_turn(self) -> None:
        from localcoder.web_ui import AGENT_TOOLS_SCHEMA, PLAN_TOOL_NAMES, _execute_web_tool

        t0 = time.time()
        think_buf: list[str] = []
        reply_buf: list[str] = []
        md_widget: Markdown | None = None
        think_mounted = False
        think_t0: float | None = None
        think_elapsed = 0.0

        def _mount_completed_thought() -> None:
            nonlocal think_mounted, think_elapsed
            if think_mounted or not think_buf:
                return
            think_mounted = True
            think_elapsed = max(0.1, time.time() - (think_t0 or t0))
            self._ui(self._mount_think_summary, think_elapsed, "".join(think_buf))

        def _ensure_md() -> None:
            nonlocal md_widget
            if think_buf and not think_mounted:
                _mount_completed_thought()
            if md_widget is None:
                md_widget = Markdown("", classes="turn-assistant")
                self._ui(self._append_widget, md_widget)

        sys_tmpl = LK_SYSTEM_PROMPT_PLAN if self.agent_mode == "plan" else LK_SYSTEM_PROMPT_BUILD
        sys_txt = sys_tmpl.format(cwd=str(self.cwd))
        mem_ctx = self.memory.build_prompt_block()
        if mem_ctx:
            sys_txt += "\n\n" + mem_ctx
        sys_md = Path.home() / ".localkoder" / "SYSTEM.md"
        if sys_md.is_file():
            extra = sys_md.read_text(encoding="utf-8", errors="replace").strip()
            if extra:
                sys_txt += "\n\n[Custom Instructions]\n" + extra

        tools = [t for t in AGENT_TOOLS_SCHEMA if t["function"]["name"] in PLAN_TOOL_NAMES] if self.agent_mode == "plan" else AGENT_TOOLS_SCHEMA
        msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_txt}] + list(self.history[-24:])

        try:
            for _step in range(8):
                if self.abort_evt.is_set():
                    break
                payload: dict[str, Any] = {
                    "model": self.model or "local",
                    "messages": msgs,
                    "stream": True,
                    "temperature": 0.4,
                    "tools": tools,
                    "tool_choice": "auto",
                }
                headers = {"Content-Type": "application/json", "User-Agent": "localkoder/0.5"}
                if self.api_key:
                    headers["Authorization"] = f"Bearer {self.api_key}"

                step_content = ""
                step_think = ""
                tc_acc: dict[int, dict[str, str]] = {}
                last_ui = 0.0

                conn, resp = self._open_stream_conn(
                    f"{self.api_base}/chat/completions",
                    json.dumps(payload).encode("utf-8"),
                    headers,
                )
                try:
                    if resp.status >= 400:
                        err_body = resp.read(2000).decode("utf-8", errors="replace").strip()
                        hint = ""
                        if "image" in err_body.lower() or "mmproj" in err_body.lower():
                            hint = " (Tip: load a vision model with mmproj like MedGemma 2 / Gemma 4 / Qwen-VL via Ctrl+P)"
                        raise RuntimeError(f"HTTP {resp.status}: {err_body or resp.reason}{hint}")

                    while True:
                        if self.abort_evt.is_set():
                            break
                        raw_ln = resp.readline()
                        if not raw_ln:
                            break
                        if self.abort_evt.is_set():
                            break
                        ln = raw_ln.decode("utf-8", errors="replace").strip()
                        if not ln.startswith("data:"):
                            continue
                        ds = ln[5:].strip()
                        if ds == "[DONE]":
                            break
                        try:
                            chunk = json.loads(ds)
                        except Exception:
                            continue
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        r_tok = delta.get("reasoning_content") or delta.get("reasoning") or ""
                        if r_tok and not self.abort_evt.is_set():
                            if think_t0 is None:
                                think_t0 = time.time()
                            step_think += r_tok
                            think_buf.append(r_tok)
                            self._turn_tokens += 1
                            self._turn_stage = "Thinking"
                            flat_t = " ".join(step_think[-240:].split())
                            self._turn_think_tail = flat_t
                        c_tok = delta.get("content") or ""
                        if c_tok and not self.abort_evt.is_set():
                            step_content += c_tok
                            self._turn_tokens += 1
                            self._turn_stage = "Streaming"
                            self._turn_think_tail = ""
                            now = time.time()
                            if now - last_ui >= 0.08:
                                last_ui = now
                                _ensure_md()
                                cur_txt = "".join(reply_buf) + step_content
                                self._ui(md_widget.update, cur_txt)
                                self._ui(self._scroll_bottom)
                        for tc in delta.get("tool_calls") or []:
                            idx = int(tc.get("index") or 0)
                            cur = tc_acc.setdefault(idx, {"id": tc.get("id") or f"call_{idx}", "name": "", "arguments": ""})
                            if tc.get("id"):
                                cur["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                cur["name"] += fn["name"]
                            if fn.get("arguments"):
                                cur["arguments"] += fn["arguments"]
                finally:
                    self._active_resp = None
                    self._active_conn = None
                    self._active_sock = None
                    try:
                        resp.close()
                    except Exception:
                        pass
                    try:
                        conn.close()
                    except Exception:
                        pass

                if step_content:
                    reply_buf.append(step_content)
                    _ensure_md()
                    self._ui(md_widget.update, "".join(reply_buf))

                if not tc_acc or self.abort_evt.is_set():
                    break

                # Execute tool calls cleanly & show 1-line compact indicator!
                t_calls = [tc_acc[k] for k in sorted(tc_acc)]
                msgs.append({
                    "role": "assistant",
                    "content": step_content or "",
                    "tool_calls": [{"id": t["id"], "type": "function", "function": {"name": t["name"], "arguments": t["arguments"]}} for t in t_calls],
                })
                for tc in t_calls:
                    if self.abort_evt.is_set():
                        break
                    tname = tc["name"]
                    self._turn_stage = f"Running {tname}"
                    self._turn_think_tail = ""
                    try:
                        targs = json.loads(tc["arguments"] or "{}")
                    except Exception:
                        targs = {}
                    res = _execute_web_tool(
                        self.cwd,
                        tname,
                        targs,
                        sandbox=self.sandbox,
                        checkpoints=self.checkpoints,
                        memory=self.memory,
                        skills=self.skills,
                        api_base=self.api_base,
                        api_key=self.api_key,
                        active_model=self.model,
                    )
                    ok_s = "●" if res.get("ok") else "✕"
                    brief = str(targs.get("path") or targs.get("command") or targs.get("prompt") or "")[:48]
                    self._ui(self._mount_tool_line, f"{ok_s} {tname} {brief}", str(res.get("output") or res.get("error") or "")[:800])
                    msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": str(res.get("output") or res.get("error") or "")[:8000]})

            elapsed = max(0.1, time.time() - t0)
            final_reply = "".join(reply_buf).strip()
            if final_reply:
                self.history.append({"role": "assistant", "content": final_reply})
            if think_buf and not think_mounted:
                _mount_completed_thought()
            if self.abort_evt.is_set():
                self._ctrl_c_notice_until = time.time() + 2.5
                self._turn_stage = f"Interrupted after {elapsed:.1f}s · press Ctrl+C again to quit"
                self._ui(self._append_widget, Static(f"Interrupted after {elapsed:.1f}s", classes="turn-meta"))
            else:
                tps_f = self._turn_tokens / elapsed if self._turn_tokens else 0.0
                self._ui(self._append_widget, Static(f"✦ {elapsed:.1f}s · {self._turn_tokens} tok · {tps_f:.1f} tok/s", classes="turn-meta"))
        except Exception as e:
            if self.abort_evt.is_set():
                elapsed = max(0.1, time.time() - t0)
                if think_buf and not think_mounted:
                    _mount_completed_thought()
                self._ctrl_c_notice_until = time.time() + 2.5
                self._turn_stage = f"Interrupted after {elapsed:.1f}s · press Ctrl+C again to quit"
                self._ui(self._append_widget, Static(f"Interrupted after {elapsed:.1f}s", classes="turn-meta"))
            else:
                self._ui(self._append_widget, Static(f"Error: {e}", classes="turn-err"))
        finally:
            self.generating = False
            self._turn_think_tail = ""
            self._ui(self._finish_turn)

    def _mount_think_summary(self, elapsed: float, text: str) -> None:
        glyph = "▾" if self.details_expanded else "▸"
        hdr = Static(f"{glyph} Thought for {elapsed:.1f}s  (Ctrl+O or click to expand)", classes="turn-think-bar")
        det = Static(text.strip()[:2500], classes="turn-detail-box" + ("" if self.details_expanded else " hidden"))
        self._detail_widgets.append(det)
        self._toggle_pairs[id(hdr)] = (hdr, det)
        self._append_widget(hdr)
        self._append_widget(det)

    def _mount_tool_line(self, title: str, output: str) -> None:
        hdr = Static(f"▸ {title}  (Ctrl+O or click for details)", classes="turn-tool-bar")
        det = Static(output.strip()[:1200], classes="turn-detail-box" + ("" if self.details_expanded else " hidden"))
        self._detail_widgets.append(det)
        self._toggle_pairs[id(hdr)] = (hdr, det)
        self._append_widget(hdr)
        self._append_widget(det)

    def _finish_turn(self) -> None:
        self._tick_status_line()
        self._scroll_bottom()
        if self._steer_pending:
            nxt = self._steer_pending
            self._steer_pending = ""
            self._handle_user_input(nxt)
            return
        if self.queued_messages:
            nxt = self.queued_messages.pop(0)
            self._handle_user_input(nxt)


def run_lk_app(
    *,
    cwd: Path | None = None,
    api_base: str = "",
    model: str = "",
    api_key: str = "",
    sandbox: str = "workspace",
    mode: str = "build",
    cleanup_on_exit: bool = True,
) -> dict[str, Any] | None:
    """Launch the ◆ LK · LocalKoder fixed-bottom full-screen TUI (auto-evicts local models on exit)."""
    res: dict[str, Any] | None = None
    try:
        res = LKApp(
            cwd=cwd,
            api_base=api_base,
            model=model,
            api_key=api_key,
            sandbox=sandbox,
            mode=mode,
        ).run()
    finally:
        # Keep model alive ONLY when seamlessly handing off from TUI -> lk web (lk web cleans up on its own exit!)
        handing_off_web = isinstance(res, dict) and res.get("action") == "web"
        if cleanup_on_exit and not handing_off_web:
            ev = evict_local_models(wait=True, timeout_s=4.0)
            print(f"◆ LK exited · {ev.get('message') or 'All local models unloaded.'}")
            try:
                rem = get_remote_status()
                active_rem = [k for k in ("runpod",) if rem.get("active_runpod_pods")]
                if active_rem:
                    print(f"  Note: remote GPU still active ({', '.join(active_rem)}) — run 'lk remote stop' when done.")
            except Exception:
                pass
    return res


def run_lk_studio_tui(current_model: str = "", subtitle: str = "") -> dict[str, Any] | None:
    """Compatibility entry point opening the unified LK TUI."""
    return run_lk_app(model=current_model)
