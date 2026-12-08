"""Live Preview Server Manager (WordPress Playground + Dev Servers), HTTP Range streaming,
and Universal Multi-Client Plugin Installer (Antigravity, Claude Desktop/CLI, Codex App/CLI).
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from localcoder.engine.hardware import pick_free_port


# ---------------------------------------------------------------------------
# HTTP Range Static File Serving (for looping MP4/WebM videos & multi-file sites)
# ---------------------------------------------------------------------------

def serve_file_with_range(
    handler: Any,
    file_path: Path,
    *,
    want_download: bool = False,
    no_cache: bool = True,
) -> None:
    """Serve any workspace file with full HTTP 206 Partial Content Range support."""
    total = file_path.stat().st_size
    ctype = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    if file_path.suffix.lower() == ".mp4":
        ctype = "video/mp4"
    elif file_path.suffix.lower() == ".webm":
        ctype = "video/webm"
    elif file_path.suffix.lower() == ".mjs":
        ctype = "application/javascript"

    range_hdr = (handler.headers.get("Range") or "").strip() if getattr(handler, "headers", None) else ""
    start = 0
    end = max(0, total - 1)
    is_partial = False

    if range_hdr.startswith("bytes=") and total > 0:
        spec = range_hdr[6:].split(",")[0].strip()
        m = re.match(r"^(\d*)-(\d*)$", spec)
        if m:
            s_raw, e_raw = m.group(1), m.group(2)
            if s_raw == "" and e_raw != "":
                suffix_len = int(e_raw)
                start = max(0, total - suffix_len)
                end = total - 1
            else:
                start = int(s_raw) if s_raw else 0
                end = int(e_raw) if e_raw else total - 1
            if start >= total:
                handler.send_response(416)
                handler.send_header("Content-Range", f"bytes */{total}")
                handler.end_headers()
                return
            end = min(end, total - 1)
            is_partial = True

    length = (end - start + 1) if total > 0 else 0
    handler.send_response(206 if is_partial else 200)
    handler.send_header("Content-Type", ctype)
    handler.send_header("Accept-Ranges", "bytes")
    handler.send_header("Content-Length", str(length))
    if is_partial:
        handler.send_header("Content-Range", f"bytes {start}-{end}/{total}")
    if no_cache:
        handler.send_header("Cache-Control", "no-store")
    if want_download:
        handler.send_header("Content-Disposition", f'attachment; filename="{file_path.name}"')
    handler.end_headers()

    if length == 0:
        return
    with file_path.open("rb") as fh:
        fh.seek(start)
        rem = length
        while rem > 0:
            chunk = fh.read(min(65536, rem))
            if not chunk:
                break
            handler.wfile.write(chunk)
            rem -= len(chunk)


# ---------------------------------------------------------------------------
# Live Preview Server Manager (WordPress Playground + Local Full-Stack Dev Servers)
# ---------------------------------------------------------------------------

class PreviewServerManager:
    """Manages one active preview server (WordPress Playground WASM or local dev server)."""

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd.resolve()
        self._proc: subprocess.Popen[bytes] | None = None
        self.kind: str = ""
        self.url: str = ""
        self.port: int = 0
        self.log_path: str = ""
        self.theme_dir: str = ""
        self.started_at: float = 0.0

    def is_running(self) -> bool:
        return bool(self._proc is not None and self._proc.poll() is None)

    def status(self) -> dict[str, Any]:
        alive = self.is_running()
        return {
            "ok": True,
            "running": alive,
            "kind": self.kind if alive else "",
            "url": self.url if alive else "",
            "port": self.port if alive else 0,
            "theme_dir": self.theme_dir if alive else "",
            "log_path": self.log_path if alive else "",
            "npx_available": bool(shutil.which("npx")),
        }

    def stop(self) -> dict[str, Any]:
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        self._proc = None
        self.kind = ""
        self.url = ""
        self.port = 0
        return {"ok": True, "running": False}

    def _ensure_wp_theme_scaffold(self, theme_path: Path, theme_slug: str) -> None:
        """Ensure minimum valid WordPress FSE block theme files exist before mounting."""
        theme_path.mkdir(parents=True, exist_ok=True)
        (theme_path / "templates").mkdir(exist_ok=True)
        (theme_path / "assets").mkdir(exist_ok=True)
        style_css = theme_path / "style.css"
        if not style_css.is_file():
            style_css.write_text(
                f"/*\nTheme Name: {theme_slug.replace('-', ' ').title()}\nAuthor: LocalKoder\nVersion: 1.0.0\n*/\n"
                "body{margin:0;background:#040812;color:#f1f5f9;font-family:-apple-system,BlinkMacSystemFont,Inter,sans-serif}\n",
                encoding="utf-8",
            )
        theme_json = theme_path / "theme.json"
        if not theme_json.is_file():
            theme_json.write_text(
                json.dumps(
                    {
                        "$schema": "https://schemas.wp.org/trunk/theme.json",
                        "version": 3,
                        "settings": {
                            "appearanceTools": True,
                            "layout": {"contentSize": "1160px", "wideSize": "1380px"},
                        },
                    },
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
        idx_html = theme_path / "templates" / "index.html"
        if not idx_html.is_file():
            idx_html.write_text(
                "<!-- wp:group {\"layout\":{\"type\":\"constrained\"}} -->\n"
                "<div class=\"wp-block-group\"><h1>LocalKoder Live WordPress FSE Theme</h1>"
                "<p>Edit templates/front-page.html or generate local AI media into assets/ and reload!</p></div>\n"
                "<!-- /wp:group -->\n",
                encoding="utf-8",
            )

    def start_wordpress(
        self,
        theme_dir: str = "wp-theme",
        theme_slug: str = "lk-custom",
        port: int | None = None,
        wait_s: float = 20.0,
    ) -> dict[str, Any]:
        """Boot real local WordPress Playground via `npx @wp-playground/cli server` (zero MySQL/Docker!)."""
        npx_bin = shutil.which("npx")
        if not npx_bin:
            return {"ok": False, "error": "npx (Node.js) not found on PATH. Install Node 20+ to run WordPress Playground."}

        self.stop()
        slug = re.sub(r"[^a-z0-9_-]", "-", str(theme_slug or "lk-custom").lower()).strip("-") or "lk-custom"
        tdir = (self.cwd / theme_dir).resolve()
        if tdir != self.cwd and self.cwd not in tdir.parents:
            return {"ok": False, "error": f"theme_dir escapes workspace: {theme_dir}"}
        self._ensure_wp_theme_scaffold(tdir, slug)

        chosen_port = int(port) if port else pick_free_port((9400, 9401, 9402, 9403, 9404))
        log_dir = Path.home() / ".localcoder" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        bp_path = log_dir / f"wp_blueprint_{chosen_port}.json"
        bp_path.write_text(
            json.dumps(
                {
                    "landingPage": "/",
                    "steps": [{"step": "activateTheme", "themeFolderName": slug}],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        log_p = log_dir / f"wp_playground_{chosen_port}.log"
        # Prefer already-cached @wp-playground/cli binary for instant offline 2s boot without npx cache lock/EPERM.
        cached_wp = next(Path.home().glob(".npm/_npx/*/node_modules/@wp-playground/cli/wp-playground.js"), None)
        node_bin = shutil.which("node")
        if cached_wp and cached_wp.is_file() and node_bin:
            base_cmd = [node_bin, str(cached_wp)]
        else:
            base_cmd = [npx_bin, "--yes", "@wp-playground/cli"]
        cmd = [
            *base_cmd, "server",
            f"--port={chosen_port}",
            f"--mount={tdir}:/wordpress/wp-content/themes/{slug}",
            f"--blueprint={bp_path}",
        ]
        lf = open(log_p, "wb")
        self._proc = subprocess.Popen(cmd, cwd=str(self.cwd), stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        self.kind = "wordpress"
        self.port = chosen_port
        self.url = f"http://127.0.0.1:{chosen_port}/"
        self.log_path = str(log_p)
        self.theme_dir = str(tdir.relative_to(self.cwd)) if tdir != self.cwd else "."
        self.started_at = time.time()

        deadline = time.time() + max(2.0, float(wait_s))
        ready = False
        while time.time() < deadline:
            if self._proc.poll() is not None:
                tail = log_p.read_text(encoding="utf-8", errors="replace")[-400:] if log_p.is_file() else ""
                return {"ok": False, "error": f"WordPress Playground exited early: {tail}"}
            try:
                with urllib.request.urlopen(self.url, timeout=1.0) as r:
                    if r.status < 500:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(0.5)

        return {
            "ok": True,
            "ready": ready,
            "kind": "wordpress",
            "url": self.url,
            "port": chosen_port,
            "theme_dir": self.theme_dir,
            "theme_slug": slug,
            "log_path": str(log_p),
            "note": (
                f"Live WordPress Playground running at {self.url} (mounted {self.theme_dir} -> themes/{slug})"
                if ready else f"WordPress Playground is booting at {self.url} (first npx download may take ~10-20s)"
            ),
        }

    def start_dev_server(self, command: str, port: int = 3000, wait_s: float = 10.0) -> dict[str, Any]:
        """Launch a local full-stack dev server inside workspace and expose its URL for Live Preview."""
        cmd_s = str(command or "").strip()
        if not cmd_s:
            return {"ok": False, "error": "Provide a command to start the dev server (e.g. 'npm run dev -- --port 5173')."}
        self.stop()
        chosen_port = int(port or 3000)
        log_dir = Path.home() / ".localcoder" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_p = log_dir / f"dev_server_{chosen_port}.log"
        lf = open(log_p, "wb")
        env = {**os.environ, "PORT": str(chosen_port)}
        self._proc = subprocess.Popen(
            ["/bin/zsh", "-lc", cmd_s],
            cwd=str(self.cwd),
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.kind = "dev"
        self.port = chosen_port
        self.url = f"http://127.0.0.1:{chosen_port}/"
        self.log_path = str(log_p)
        self.theme_dir = ""
        self.started_at = time.time()

        deadline = time.time() + max(1.5, float(wait_s))
        ready = False
        while time.time() < deadline:
            if self._proc.poll() is not None:
                tail = log_p.read_text(encoding="utf-8", errors="replace")[-400:] if log_p.is_file() else ""
                return {"ok": False, "error": f"Dev server exited early: {tail}"}
            try:
                with urllib.request.urlopen(self.url, timeout=0.8) as r:
                    if r.status < 500:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(0.4)

        return {
            "ok": True,
            "ready": ready,
            "kind": "dev",
            "url": self.url,
            "port": chosen_port,
            "log_path": str(log_p),
            "note": f"Local app server {'live' if ready else 'booting'} at {self.url}",
        }


# ---------------------------------------------------------------------------
# Universal Multi-Client Plugin Installer (Antigravity, Claude Desktop/CLI, Codex)
# ---------------------------------------------------------------------------

def _resolve_lk_binary() -> str:
    """Resolve absolute path to `lk` so GUI desktop apps (Claude Desktop / Antigravity / Codex) find it."""
    found = shutil.which("lk") or shutil.which("localkoder")
    if found:
        return str(Path(found).expanduser())
    cand = Path.home() / ".local" / "bin" / "lk"
    if cand.exists():
        return str(cand)
    return "lk"


def _plugin_source_dir() -> Path:
    """Locate bundled plugin/ directory across PyInstaller .app bundles, installed wheels, and editable checkouts."""
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "localcoder" / "plugin")
        candidates.append(Path(meipass) / "plugin")
    candidates.extend([
        Path(__file__).resolve().parents[1] / "plugin",  # installed wheel: site-packages/localcoder/plugin
        Path(__file__).resolve().parents[3] / "plugin",  # editable repo checkout: <repo>/plugin
    ])
    for cand in candidates:
        if cand.is_dir():
            return cand
    return candidates[0]


def get_plugins_status(home_dir: Path | None = None) -> dict[str, Any]:
    """Inspect installation state across Antigravity (CLI+Desktop), Claude Desktop, Claude CLI, and Codex (CLI+App)."""
    home = (home_dir or Path.home()).resolve()
    src = _plugin_source_dir()
    agy_dir = home / ".gemini" / "config" / "plugins" / "localmediagen-orchestrator"
    claude_desktop_cfg = home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
    claude_skill = home / ".claude" / "skills" / "localmediagen" / "SKILL.md"
    codex_cfg = home / ".codex" / "config.toml"
    codex_skill = home / ".codex" / "skills" / "localkoder-models" / "SKILL.md"
    codex_plugin_dir = home / ".codex" / "plugins" / "cache" / "personal-plugins" / "localkoder" / "1.5.0"
    cursor_cfg = home / ".cursor" / "mcp.json"
    opencode_cfg = home / ".config" / "opencode" / "opencode.json"

    cd_installed = False
    if claude_desktop_cfg.is_file():
        try:
            d = json.loads(claude_desktop_cfg.read_text(encoding="utf-8"))
            cd_installed = "localmediagen" in (d.get("mcpServers") or {})
        except Exception:
            cd_installed = False

    codex_mcp = False
    if codex_cfg.is_file():
        try:
            codex_mcp = "[mcp_servers.localmediagen]" in codex_cfg.read_text(encoding="utf-8", errors="replace")
        except Exception:
            codex_mcp = False

    cursor_installed = False
    if cursor_cfg.is_file():
        try:
            d = json.loads(cursor_cfg.read_text(encoding="utf-8"))
            cursor_installed = "localmediagen" in (d.get("mcpServers") or {})
        except Exception:
            cursor_installed = False

    opencode_installed = False
    if opencode_cfg.is_file():
        try:
            d = json.loads(opencode_cfg.read_text(encoding="utf-8"))
            opencode_installed = "localmediagen" in (d.get("mcp") or {})
        except Exception:
            opencode_installed = False

    return {
        "source": str(src),
        "lk_bin": _resolve_lk_binary(),
        "targets": {
            "antigravity": {
                "label": "Antigravity CLI & Desktop (MCP App + Skills)",
                "installed": (agy_dir / "plugin.json").exists() and (agy_dir / "ui" / "model_studio.html").exists(),
                "path": str(agy_dir),
            },
            "codex": {
                "label": "Codex App & CLI (Universal Plugin + MCP)",
                "installed": codex_skill.exists() and codex_mcp and (codex_plugin_dir / ".codex-plugin" / "plugin.json").exists(),
                "path": str(codex_cfg),
            },
            "claude_desktop": {
                "label": "Claude Desktop App (macOS MCP + Apps)",
                "installed": cd_installed,
                "path": str(claude_desktop_cfg),
            },
            "claude_cli": {
                "label": "Claude Code CLI Skills",
                "installed": claude_skill.exists(),
                "path": str(claude_skill.parent.parent),
            },
            "cursor": {
                "label": "Cursor IDE (MCP Server)",
                "installed": cursor_installed,
                "path": str(cursor_cfg),
            },
            "opencode": {
                "label": "OpenCode CLI (MCP Server)",
                "installed": opencode_installed,
                "path": str(opencode_cfg),
            },
        },
    }


def install_plugin_target(target: str = "all", *, home_dir: Path | None = None) -> dict[str, Any]:
    """Install LocalMediaGen + WordPress + Lovable Web Builder plugin & MCP server cleanly."""
    home = (home_dir or Path.home()).resolve()
    src = _plugin_source_dir()
    if not src.is_dir():
        return {"ok": False, "error": f"Plugin source directory missing: {src}"}

    lk_bin = _resolve_lk_binary()
    t = (target or "all").lower().strip()
    installed: list[str] = []
    notes: list[str] = []
    skill_dirs = [p for p in (src / "skills").iterdir() if p.is_dir() and (p / "SKILL.md").is_file()] if (src / "skills").is_dir() else []

    # 1. Antigravity CLI & Desktop Plugin (`~/.gemini/config/plugins/localmediagen-orchestrator`)
    if t in ("antigravity", "agy", "all"):
        agy_dest = home / ".gemini" / "config" / "plugins" / "localmediagen-orchestrator"
        agy_dest.parent.mkdir(parents=True, exist_ok=True)
        if agy_dest.is_symlink():
            agy_dest.unlink()
        elif agy_dest.exists():
            shutil.rmtree(agy_dest)
        shutil.copytree(src, agy_dest)
        # Stamp absolute lk binary path so Antigravity Desktop finds `lk` even without shell PATH!
        mcp_p = agy_dest / "mcp_config.json"
        mcp_p.write_text(
            json.dumps({"mcpServers": {"localmediagen": {"command": lk_bin, "args": ["mcp", "serve"]}}}, indent=2) + "\n",
            encoding="utf-8",
        )
        installed.append(f"Antigravity CLI & Desktop -> {agy_dest}")

    # 2. Claude Desktop App (`~/Library/Application Support/Claude/claude_desktop_config.json`)
    if t in ("claude-desktop", "claude_desktop", "claude", "all"):
        cd_cfg = home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
        cd_cfg.parent.mkdir(parents=True, exist_ok=True)
        cur_d: dict[str, Any] = {}
        if cd_cfg.is_file():
            try:
                cur_d = json.loads(cd_cfg.read_text(encoding="utf-8"))
                if not isinstance(cur_d, dict):
                    cur_d = {}
            except Exception:
                cur_d = {}
        srvs = cur_d.setdefault("mcpServers", {})
        if isinstance(srvs, dict):
            srvs["localmediagen"] = {"command": lk_bin, "args": ["mcp", "serve"]}
        cd_cfg.write_text(json.dumps(cur_d, indent=2) + "\n", encoding="utf-8")
        installed.append(f"Claude Desktop MCP -> {cd_cfg}")

    # 3. Claude Code CLI Skills (`~/.claude/skills/*/SKILL.md`)
    if t in ("claude", "claude-cli", "claude_cli", "all"):
        for sd in skill_dirs:
            dst = home / ".claude" / "skills" / sd.name / "SKILL.md"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sd / "SKILL.md", dst)
        installed.append(f"Claude Code Skills ({len(skill_dirs)}) -> {home / '.claude' / 'skills'}")
        notes.append(f"Register MCP in Claude Code CLI: claude mcp add localmediagen -- {lk_bin} mcp serve")

    # 4. Codex App & CLI (`~/.codex/skills/*` + `~/.codex/config.toml` + Universal `.codex-plugin` bundle)
    if t in ("codex", "codex-app", "all"):
        for sd in skill_dirs:
            dst = home / ".codex" / "skills" / sd.name / "SKILL.md"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sd / "SKILL.md", dst)
        codex_plug = home / ".codex" / "plugins" / "cache" / "personal-plugins" / "localkoder" / "1.5.0"
        codex_plug.parent.mkdir(parents=True, exist_ok=True)
        if codex_plug.exists():
            shutil.rmtree(codex_plug)
        shutil.copytree(src, codex_plug)
        (codex_plug / "mcp.json").write_text(
            json.dumps({"mcpServers": {"localmediagen": {"command": lk_bin, "args": ["mcp", "serve"]}}}, indent=2) + "\n",
            encoding="utf-8",
        )
        codex_toml = home / ".codex" / "config.toml"
        codex_toml.parent.mkdir(parents=True, exist_ok=True)
        existing = codex_toml.read_text(encoding="utf-8", errors="replace") if codex_toml.is_file() else ""
        block = f'\n[mcp_servers.localmediagen]\ncommand = "{lk_bin}"\nargs = ["mcp", "serve"]\n'
        if "[mcp_servers.localmediagen]" in existing:
            updated = re.sub(
                r"\n?\[mcp_servers\.localmediagen\][\s\S]*?(?=\n\[|\Z)",
                block,
                existing,
                count=1,
            )
            codex_toml.write_text(updated.rstrip() + "\n", encoding="utf-8")
        else:
            codex_toml.write_text((existing.rstrip() + "\n" if existing.strip() else "") + block.lstrip("\n"), encoding="utf-8")
        installed.append(f"Codex App & CLI (Universal Plugin + Skills + MCP) -> {codex_toml}")

    # 5. Cursor IDE (`~/.cursor/mcp.json`)
    if t in ("cursor", "all"):
        cur_cfg = home / ".cursor" / "mcp.json"
        cur_cfg.parent.mkdir(parents=True, exist_ok=True)
        cur_d2: dict[str, Any] = {}
        if cur_cfg.is_file():
            try:
                cur_d2 = json.loads(cur_cfg.read_text(encoding="utf-8"))
                if not isinstance(cur_d2, dict):
                    cur_d2 = {}
            except Exception:
                cur_d2 = {}
        srvs2 = cur_d2.setdefault("mcpServers", {})
        if isinstance(srvs2, dict):
            srvs2["localmediagen"] = {"command": lk_bin, "args": ["mcp", "serve"]}
        cur_cfg.write_text(json.dumps(cur_d2, indent=2) + "\n", encoding="utf-8")
        installed.append(f"Cursor MCP -> {cur_cfg}")

    # 6. OpenCode (`~/.config/opencode/opencode.json`)
    if t in ("opencode", "all"):
        oc_cfg = home / ".config" / "opencode" / "opencode.json"
        oc_cfg.parent.mkdir(parents=True, exist_ok=True)
        oc_d: dict[str, Any] = {}
        if oc_cfg.is_file():
            try:
                oc_d = json.loads(oc_cfg.read_text(encoding="utf-8"))
                if not isinstance(oc_d, dict):
                    oc_d = {}
            except Exception:
                oc_d = {}
        oc_mcp = oc_d.setdefault("mcp", {})
        if isinstance(oc_mcp, dict):
            oc_mcp["localmediagen"] = {"type": "local", "command": [lk_bin, "mcp", "serve"], "enabled": True}
        oc_cfg.write_text(json.dumps(oc_d, indent=2) + "\n", encoding="utf-8")
        installed.append(f"OpenCode MCP -> {oc_cfg}")

    return {"ok": True, "target": t, "installed": installed, "notes": notes, "status": get_plugins_status(home_dir=home)}
