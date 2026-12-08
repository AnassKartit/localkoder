"""Universal Plugins, 1-Tap MCP Connectors, Dynamic Lazy MCP Client (stdio + Streamable HTTP),
SEP-1865 MCP App Resource Bridge, and Cross-Agent Skill Discovery (Antigravity · Codex · Claude · Cursor).

Zero external dependencies (Python stdlib only). Secrets are read from ~/.localcoder/keys.json
(chmod 0600) at server spawn/request time and are NEVER written in plain text to mcp.json.
"""
from __future__ import annotations

import json
import os
import re
import select
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from localcoder.engine.remote_gpu import get_credential, save_credential

MCP_CONFIG_PATHS = (
    Path.home() / ".localkoder" / "mcp.json",
    Path.home() / ".localcoder" / "mcp.json",
)
PRIMARY_MCP_CONFIG = Path.home() / ".localkoder" / "mcp.json"
MCP_CATALOG_CACHE = Path.home() / ".localkoder" / "mcp_catalog_cache.json"
LOCAL_SKILLS_DIR = Path.home() / ".localkoder" / "skills"
LOCAL_PLUGINS_DIR = Path.home() / ".localkoder" / "plugins"
MCP_PROTOCOL_VERSION = "2024-11-05"
IDLE_REAP_SECONDS = 300.0


def _resolve_lk_bin() -> str:
    found = shutil.which("lk") or shutil.which("localkoder")
    if found:
        return str(Path(found).expanduser())
    cand = Path.home() / ".local" / "bin" / "lk"
    return str(cand) if cand.exists() else "lk"


# ---------------------------------------------------------------------------
# Curated 1-Tap Connectors Gallery (Codex-App-Style Easy Install)
# ---------------------------------------------------------------------------

CURATED_CONNECTORS: list[dict[str, Any]] = [
    {
        "id": "localkoder-models",
        "name": "LocalKoder Models & GPU Studio",
        "category": "Local AI",
        "transport": "stdio",
        "description": "Search, download, run, evict & swap local LLMs + FLUX.2, LTX-2.5, Stable Audio 3, Kokoro Voice & interactive Model Studio MCP App.",
        "mcp_app": True,
        "command": "__LK_BIN__",
        "args": ["mcp", "serve"],
        "env_keys": {},
        "badge": "MCP App · Built-in",
    },
    {
        "id": "openlocalvideos",
        "name": "OpenLocalVideos Studio",
        "category": "Local AI",
        "transport": "stdio",
        "description": "100% local Apple Silicon image & audio-video studio (MLX + sd.cpp SSD streaming) with interactive MCP App gallery.",
        "mcp_app": True,
        "command": "python3",
        "args": [str(Path.home() / ".gemini" / "config" / "plugins" / "openlocalvideos" / "scripts" / "mcp_server.py")],
        "env_keys": {},
        "badge": "MCP App · $0 Local",
    },
    {
        "id": "playwright",
        "name": "Playwright Browser",
        "category": "Browser & QA",
        "transport": "stdio",
        "description": "Navigate live websites, take screenshots, fill forms, test apps, and inspect DOM/console live.",
        "mcp_app": False,
        "command": "npx",
        "args": ["-y", "@playwright/mcp@latest"],
        "env_keys": {},
        "badge": "1-Tap · No Key",
    },
    {
        "id": "github",
        "name": "GitHub",
        "category": "Developer",
        "transport": "stdio",
        "description": "Browse repos, issues, pull requests, diffs, code search, and create PRs directly from LocalKoder.",
        "mcp_app": False,
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-github"],
        "env_keys": {"GITHUB_PERSONAL_ACCESS_TOKEN": "github"},
        "badge": "Token · 0600",
    },
    {
        "id": "supabase",
        "name": "Supabase",
        "category": "Database",
        "transport": "stdio",
        "description": "Query Postgres tables, run migrations, inspect edge functions, and manage Auth & Storage.",
        "mcp_app": False,
        "command": "npx",
        "args": ["-y", "@supabase/mcp-server-supabase@latest"],
        "env_keys": {"SUPABASE_ACCESS_TOKEN": "supabase"},
        "badge": "Token · 0600",
    },
    {
        "id": "cloudflare",
        "name": "Cloudflare Workers & Docs",
        "category": "Cloud",
        "transport": "http",
        "url": "https://docs.mcp.cloudflare.com/mcp",
        "description": "Remote Streamable HTTP MCP for Cloudflare Workers, D1, R2, Durable Objects, and Turnstile docs.",
        "mcp_app": False,
        "env_keys": {},
        "badge": "Remote HTTP · Free",
    },
    {
        "id": "stripe",
        "name": "Stripe",
        "category": "Payments",
        "transport": "stdio",
        "description": "Inspect products, prices, checkout links, subscriptions, and payment intents safely.",
        "mcp_app": False,
        "command": "npx",
        "args": ["-y", "@stripe/mcp", "--tools=all"],
        "env_keys": {"STRIPE_SECRET_KEY": "stripe"},
        "badge": "API Key · 0600",
    },
    {
        "id": "linear",
        "name": "Linear",
        "category": "Productivity",
        "transport": "http",
        "url": "https://mcp.linear.app/mcp",
        "description": "Read & create Linear issues, sprint cycles, and project updates via Streamable HTTP MCP.",
        "mcp_app": False,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        "env_keys": {"LINEAR_API_KEY": "linear"},
        "badge": "Remote HTTP",
    },
    {
        "id": "notion",
        "name": "Notion",
        "category": "Productivity",
        "transport": "stdio",
        "description": "Search pages, read specs, and write docs into your Notion workspace.",
        "mcp_app": False,
        "command": "npx",
        "args": ["-y", "@notionhq/notion-mcp-server"],
        "env_keys": {"NOTION_TOKEN": "notion"},
        "badge": "Token · 0600",
    },
    {
        "id": "brave-search",
        "name": "Brave Web Search",
        "category": "Search",
        "transport": "stdio",
        "description": "Real-time privacy-first web search for docs, prices, APIs, and research.",
        "mcp_app": False,
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-brave-search"],
        "env_keys": {"BRAVE_API_KEY": "brave"},
        "badge": "API Key · 0600",
    },
    {
        "id": "memory",
        "name": "Knowledge Graph Memory",
        "category": "Local AI",
        "transport": "stdio",
        "description": "Persistent local entity/relation memory graph across projects.",
        "mcp_app": False,
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-memory"],
        "env_keys": {},
        "badge": "1-Tap · Local",
    },
    {
        "id": "filesystem",
        "name": "Filesystem Extended",
        "category": "Developer",
        "transport": "stdio",
        "description": "Structured directory tree, batch read, and cross-folder file tools.",
        "mcp_app": False,
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-filesystem", str(Path.home())],
        "env_keys": {},
        "badge": "1-Tap · Local",
    },
    {
        "id": "context7",
        "name": "Context7 Live Docs",
        "category": "Developer",
        "transport": "http",
        "url": "https://mcp.context7.com/mcp",
        "description": "Pull up-to-date library & framework docs directly into your local LLM without stale training data.",
        "mcp_app": False,
        "env_keys": {},
        "badge": "Remote HTTP · Free",
    },
    {
        "id": "blender",
        "name": "Blender 3D Studio",
        "category": "Creative",
        "transport": "stdio",
        "description": "Control Blender 3D scenes, meshes, shaders, lighting, and live viewport renders directly side-by-side via MCP App.",
        "mcp_app": True,
        "command": "uvx",
        "args": ["mcp-for-blender"],
        "env_keys": {},
        "badge": "1-Tap · Live 3D App",
    },
    {
        "id": "llmrun-3d",
        "name": "3D Forge (Image-to-3D · Modal/RunPod)",
        "category": "Creative",
        "transport": "stdio",
        "description": "Generate textured .glb 3D models from any image via TripoSG, TripoSR, TRELLIS.2 & Hunyuan3D on Modal ($30/mo free credits) or RunPod.",
        "mcp_app": False,
        "command": str(Path.home() / "Projects" / "localfit" / ".venv" / "bin" / "python") if (Path.home() / "Projects" / "localfit" / ".venv" / "bin" / "python").is_file() else "python3",
        "args": ["-m", "llmrun.mcp_3d"],
        "env_keys": {},
        "badge": "Image-to-3D · Cloud",
    },
]


# ---------------------------------------------------------------------------
# MCP Config Persistence (~/.localkoder/mcp.json)
# ---------------------------------------------------------------------------

def load_mcp_servers_config() -> dict[str, dict[str, Any]]:
    """Read configured MCP servers (merges ~/.localkoder/mcp.json and legacy ~/.localcoder/mcp.json)."""
    merged: dict[str, dict[str, Any]] = {}
    for p in reversed(MCP_CONFIG_PATHS):
        if not p.is_file():
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            srvs = d.get("servers") or d.get("mcpServers") or {}
            if isinstance(srvs, dict):
                for name, cfg in srvs.items():
                    if isinstance(cfg, dict):
                        merged[str(name)] = dict(cfg)
        except Exception:
            pass
    return merged


def save_mcp_servers_config(servers: dict[str, dict[str, Any]]) -> Path:
    PRIMARY_MCP_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    payload = {"servers": servers}
    PRIMARY_MCP_CONFIG.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(PRIMARY_MCP_CONFIG, 0o600)
    except OSError:
        pass
    return PRIMARY_MCP_CONFIG


def _load_catalog_cache() -> dict[str, Any]:
    try:
        if MCP_CATALOG_CACHE.is_file():
            d = json.loads(MCP_CATALOG_CACHE.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return d
    except Exception:
        pass
    return {}


def _save_catalog_cache(cache: dict[str, Any]) -> None:
    try:
        MCP_CATALOG_CACHE.parent.mkdir(parents=True, exist_ok=True)
        MCP_CATALOG_CACHE.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    except Exception:
        pass


def install_curated_connector(connector_id: str, *, secret_value: str = "") -> dict[str, Any]:
    """One-tap install a curated connector, storing any API key strictly chmod 0600 in KEYS_FILE."""
    spec = next((c for c in CURATED_CONNECTORS if c["id"] == connector_id), None)
    if not spec:
        return {"ok": False, "error": f"Unknown connector: {connector_id}"}
    env_keys = spec.get("env_keys") or {}
    if secret_value and secret_value.strip() and env_keys:
        # Save secret to the first configured key vault slot (never written into mcp.json!)
        slot = next(iter(env_keys.values()))
        save_credential(slot, secret_value.strip())

    servers = load_mcp_servers_config()
    entry: dict[str, Any] = {
        "enabled": True,
        "transport": spec.get("transport") or "stdio",
        "source": "curated",
        "connector_id": spec["id"],
        "name": spec["name"],
        "mcp_app": bool(spec.get("mcp_app")),
    }
    if entry["transport"] == "http":
        entry["url"] = spec["url"]
        if spec.get("auth_header"):
            entry["auth_header"] = spec["auth_header"]
            entry["auth_prefix"] = spec.get("auth_prefix", "Bearer ")
    else:
        cmd = _resolve_lk_bin() if spec.get("command") == "__LK_BIN__" else str(spec.get("command") or "")
        entry["command"] = cmd
        entry["args"] = list(spec.get("args") or [])
    if env_keys:
        entry["env_keys"] = dict(env_keys)

    servers[spec["id"]] = entry
    save_mcp_servers_config(servers)
    return {"ok": True, "id": spec["id"], "entry": entry, "servers": servers}


def upsert_custom_mcp_server(
    *,
    name: str,
    transport: str = "stdio",
    command: str = "",
    args: list[str] | None = None,
    url: str = "",
    auth_token: str = "",
    enabled: bool = True,
) -> dict[str, Any]:
    """Add or update a custom stdio or Streamable HTTP MCP server cleanly."""
    sid = re.sub(r"[^a-zA-Z0-9._-]", "-", str(name or "").strip()).strip("-")
    if not sid:
        return {"ok": False, "error": "Provide a valid MCP server name."}
    tr = "http" if (transport == "http" or (url and not command)) else "stdio"
    servers = load_mcp_servers_config()
    entry: dict[str, Any] = {"enabled": bool(enabled), "transport": tr, "source": "custom"}
    if tr == "http":
        u = str(url or "").strip()
        if not u.startswith(("http://", "https://")):
            return {"ok": False, "error": "HTTP MCP requires a valid http(s):// URL."}
        entry["url"] = u
        if auth_token.strip():
            slot = f"mcp_{sid.lower()}"
            save_credential(slot, auth_token.strip())
            entry["auth_header"] = "Authorization"
            entry["auth_prefix"] = "Bearer "
            entry["env_keys"] = {"MCP_TOKEN": slot}
    else:
        if not command.strip():
            return {"ok": False, "error": "Stdio MCP requires a command (e.g. npx, python3, uvx, lk)."}
        entry["command"] = command.strip()
        entry["args"] = list(args or [])
    servers[sid] = entry
    save_mcp_servers_config(servers)
    return {"ok": True, "id": sid, "entry": entry, "servers": servers}


def toggle_or_remove_mcp_server(name: str, *, enabled: bool | None = None, remove: bool = False) -> dict[str, Any]:
    servers = load_mcp_servers_config()
    if remove:
        servers.pop(name, None)
        save_mcp_servers_config(servers)
        return {"ok": True, "removed": name, "servers": servers}
    if name in servers and enabled is not None:
        servers[name]["enabled"] = bool(enabled)
        save_mcp_servers_config(servers)
    return {"ok": True, "id": name, "servers": servers}


# ---------------------------------------------------------------------------
# Dynamic Lazy MCP Client (stdio + Streamable HTTP + SEP-1865 MCP Apps)
# ---------------------------------------------------------------------------

class _StdioMCPConn:
    """Lazy-spawned stdio JSON-RPC 2.0 MCP connection supporting newline & Content-Length framing."""

    def __init__(self, name: str, command: str, args: list[str], env: dict[str, str]) -> None:
        self.name = name
        self.command = command
        self.args = args
        self.env = env
        self.proc: subprocess.Popen[bytes] | None = None
        self._id = 0
        self._lock = threading.Lock()
        self.last_used = time.time()
        self.server_info: dict[str, Any] = {}
        self.capabilities: dict[str, Any] = {}

    def is_alive(self) -> bool:
        return bool(self.proc is not None and self.proc.poll() is None)

    def ensure_started(self, timeout_s: float = 12.0) -> None:
        if self.is_alive():
            self.last_used = time.time()
            return
        full_env = {**os.environ, **self.env}
        extra_paths = [str(Path.home() / ".local" / "bin"), "/opt/homebrew/bin", "/usr/local/bin"]
        cur_path = full_env.get("PATH") or ""
        full_env["PATH"] = ":".join([*extra_paths, cur_path]) if cur_path else ":".join(extra_paths)
        cmd_bin = shutil.which(self.command, path=full_env["PATH"]) or self.command
        self.proc = subprocess.Popen(
            [cmd_bin, *self.args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=full_env,
        )
        init = self.request(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "extensions": {"io.modelcontextprotocol/ui": {"mimeTypes": ["text/html;profile=mcp-app"]}}
                },
                "clientInfo": {"name": "localkoder", "version": "1.5.0"},
            },
            timeout_s=timeout_s,
        )
        if not isinstance(init, dict):
            self.stop()
            raise RuntimeError(f"MCP '{self.name}' failed to initialize")
        self.server_info = init.get("serverInfo") or {}
        self.capabilities = init.get("capabilities") or {}
        self._write({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.last_used = time.time()

    def _write(self, obj: dict[str, Any]) -> None:
        assert self.proc and self.proc.stdin
        self.proc.stdin.write((json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def _read_msg(self, timeout_s: float) -> dict[str, Any] | None:
        assert self.proc and self.proc.stdout
        fd = self.proc.stdout.fileno()
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            rem = max(0.05, deadline - time.time())
            ready, _, _ = select.select([fd], [], [], min(0.5, rem))
            if not ready:
                if self.proc.poll() is not None:
                    return None
                continue
            line = self.proc.stdout.readline()
            if not line:
                return None
            s = line.decode("utf-8", errors="replace").strip()
            if not s:
                continue
            if s.lower().startswith("content-length:"):
                length = int(s.split(":", 1)[1].strip())
                while True:
                    hdr = self.proc.stdout.readline()
                    if not hdr or hdr in (b"\r\n", b"\n"):
                        break
                body = self.proc.stdout.read(length)
                return json.loads(body.decode("utf-8", errors="replace"))
            if s.startswith("{"):
                return json.loads(s)
        return None

    def request(self, method: str, params: dict[str, Any] | None = None, *, timeout_s: float = 30.0) -> Any:
        with self._lock:
            self._id += 1
            rid = self._id
            msg: dict[str, Any] = {"jsonrpc": "2.0", "id": rid, "method": method}
            if params is not None:
                msg["params"] = params
            self._write(msg)
            deadline = time.time() + timeout_s
            while time.time() < deadline:
                resp = self._read_msg(max(0.2, deadline - time.time()))
                if resp is None:
                    raise TimeoutError(f"MCP '{self.name}' timed out on {method}")
                if resp.get("id") == rid:
                    self.last_used = time.time()
                    if "error" in resp:
                        raise RuntimeError(str(resp["error"].get("message") or resp["error"]))
                    return resp.get("result")
            raise TimeoutError(f"MCP '{self.name}' timed out waiting for {method}")

    def stop(self) -> None:
        p = self.proc
        self.proc = None
        if p and p.poll() is None:
            try:
                p.terminate()
                p.wait(timeout=0.5)
            except BaseException:
                try:
                    p.kill()
                    p.wait(timeout=0.3)
                except BaseException:
                    pass


class _StreamableHTTPMCPConn:
    """Stateless/sessionful MCP Streamable HTTP client (JSON + SSE response parsing, zero deps)."""

    def __init__(self, name: str, url: str, headers: dict[str, str]) -> None:
        self.name = name
        self.url = url
        self.headers = headers
        self.session_id: str = ""
        self._id = 0
        self.initialized = False
        self.last_used = time.time()

    def ensure_started(self, timeout_s: float = 12.0) -> None:
        if self.initialized:
            self.last_used = time.time()
            return
        self.request(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "extensions": {"io.modelcontextprotocol/ui": {"mimeTypes": ["text/html;profile=mcp-app"]}}
                },
                "clientInfo": {"name": "localkoder", "version": "1.5.0"},
            },
            timeout_s=timeout_s,
        )
        self.initialized = True
        self.last_used = time.time()

    def request(self, method: str, params: dict[str, Any] | None = None, *, timeout_s: float = 30.0) -> Any:
        self._id += 1
        rid = self._id
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            payload["params"] = params
        hdrs = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": "LocalKoder-MCP/1.5",
            **self.headers,
        }
        if self.session_id:
            hdrs["Mcp-Session-Id"] = self.session_id
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            sid = resp.headers.get("Mcp-Session-Id") or resp.headers.get("mcp-session-id")
            if sid:
                self.session_id = sid
            ctype = (resp.headers.get("Content-Type") or "").lower()
            raw = resp.read().decode("utf-8", errors="replace")
        self.last_used = time.time()
        if "text/event-stream" in ctype:
            last_obj: dict[str, Any] | None = None
            for line in raw.splitlines():
                if line.startswith("data:"):
                    chunk = line[5:].strip()
                    if not chunk or chunk == "[DONE]":
                        continue
                    try:
                        obj = json.loads(chunk)
                        if isinstance(obj, dict):
                            last_obj = obj
                            if obj.get("id") == rid:
                                break
                    except Exception:
                        pass
            if last_obj is None:
                raise RuntimeError(f"Empty SSE response from {self.name}")
            if "error" in last_obj:
                raise RuntimeError(str(last_obj["error"].get("message") or last_obj["error"]))
            return last_obj.get("result")
        data = json.loads(raw)
        if "error" in data:
            raise RuntimeError(str(data["error"].get("message") or data["error"]))
        return data.get("result")

    def stop(self) -> None:
        self.initialized = False


class DynamicMCPRegistry:
    """Lazy, low-RAM dynamic MCP manager: 0 subprocesses at boot, cached tool search, idle reaper, MCP Apps."""

    def __init__(self) -> None:
        self._conns: dict[str, _StdioMCPConn | _StreamableHTTPMCPConn] = {}
        self._lock = threading.Lock()
        self._cache: dict[str, Any] = _load_catalog_cache()

    def _build_env_and_headers(self, cfg: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
        env: dict[str, str] = dict(cfg.get("env") or {})
        hdrs: dict[str, str] = dict(cfg.get("headers") or {})
        for env_var, slot in (cfg.get("env_keys") or {}).items():
            val = get_credential(str(slot))
            if isinstance(val, str) and val.strip():
                env[str(env_var)] = val.strip()
                if cfg.get("auth_header") and cfg.get("transport") == "http":
                    hdrs[str(cfg["auth_header"])] = f"{cfg.get('auth_prefix', 'Bearer ')}{val.strip()}"
        return env, hdrs

    def _get_conn(self, server_id: str) -> _StdioMCPConn | _StreamableHTTPMCPConn:
        servers = load_mcp_servers_config()
        cfg = servers.get(server_id)
        if not cfg:
            raise KeyError(f"MCP server '{server_id}' is not installed")
        if cfg.get("enabled") is False:
            raise RuntimeError(f"MCP server '{server_id}' is disabled")
        with self._lock:
            existing = self._conns.get(server_id)
            if existing is not None:
                return existing
            env, hdrs = self._build_env_and_headers(cfg)
            tr = str(cfg.get("transport") or ("http" if cfg.get("url") else "stdio")).lower()
            if tr == "http":
                conn: _StdioMCPConn | _StreamableHTTPMCPConn = _StreamableHTTPMCPConn(server_id, str(cfg["url"]), hdrs)
            else:
                conn = _StdioMCPConn(server_id, str(cfg.get("command") or ""), list(cfg.get("args") or []), env)
            self._conns[server_id] = conn
            return conn

    def reap_idle(self, max_idle_s: float = IDLE_REAP_SECONDS) -> int:
        now = time.time()
        reaped = 0
        with self._lock:
            for sid in list(self._conns.keys()):
                c = self._conns[sid]
                if isinstance(c, _StdioMCPConn) and (now - c.last_used) > max_idle_s:
                    c.stop()
                    self._conns.pop(sid, None)
                    reaped += 1
        return reaped

    def stop_all(self) -> None:
        with self._lock:
            conns = list(self._conns.values())
            self._conns.clear()
        for c in conns:
            try:
                c.stop()
            except BaseException:
                pass

    def probe_server(self, server_id: str, *, timeout_s: float = 12.0) -> dict[str, Any]:
        """Lazy-connect, list tools + SEP-1865 MCP App resources, and persist compact catalog cache."""
        try:
            conn = self._get_conn(server_id)
            conn.ensure_started(timeout_s=timeout_s)
            t_res = conn.request("tools/list", {}, timeout_s=timeout_s) or {}
            tools = t_res.get("tools") if isinstance(t_res, dict) else []
            resources: list[dict[str, Any]] = []
            try:
                r_res = conn.request("resources/list", {}, timeout_s=min(6.0, timeout_s)) or {}
                if isinstance(r_res, dict) and isinstance(r_res.get("resources"), list):
                    resources = r_res["resources"]
            except Exception:
                resources = []

            mcp_apps = [
                r for r in resources
                if isinstance(r, dict) and (
                    str(r.get("uri") or "").startswith("ui://")
                    or "mcp-app" in str(r.get("mimeType") or "").lower()
                )
            ]
            compact_tools = []
            for t in (tools or []):
                if not isinstance(t, dict) or not t.get("name"):
                    continue
                meta = t.get("_meta") if isinstance(t.get("_meta"), dict) else {}
                ui_meta = meta.get("ui") if isinstance(meta.get("ui"), dict) else {}
                compact_tools.append({
                    "name": t["name"],
                    "description": str(t.get("description") or "")[:240],
                    "inputSchema": t.get("inputSchema") or {"type": "object", "properties": {}},
                    "ui_uri": str(ui_meta.get("resourceUri") or ""),
                })
            rec = {
                "server": server_id,
                "tools": compact_tools,
                "resources": resources,
                "mcp_apps": mcp_apps,
                "probed_at": round(time.time(), 1),
            }
            self._cache[server_id] = rec
            _save_catalog_cache(self._cache)
            return {"ok": True, **rec, "tool_count": len(compact_tools), "mcp_app_count": len(mcp_apps)}
        except Exception as e:
            return {"ok": False, "server": server_id, "error": str(e)}

    def prompt_index_line(self) -> str:
        """Ultra-compact 1-line dynamic MCP index for local 16K LLM system prompts (0 tool schema bloat!)."""
        servers = load_mcp_servers_config()
        parts: list[str] = []
        for sid, cfg in servers.items():
            if cfg.get("enabled") is False:
                continue
            cached = self._cache.get(sid) or {}
            tc = len(cached.get("tools") or [])
            app_tag = " [MCP App]" if (cached.get("mcp_apps") or cfg.get("mcp_app")) else ""
            parts.append(f"{sid} ({tc} tools{app_tag})" if tc else f"{sid} (lazy{app_tag})")
        if not parts:
            return ""
        return (
            "Dynamic MCP Connectors available (0 tokens loaded until needed; call `discover_mcp_tools(query, server?)` "
            "then `call_mcp_tool(server, tool, arguments)`): " + ", ".join(parts) + "."
        )

    def discover_tools(self, query: str = "", server: str = "", limit: int = 12) -> dict[str, Any]:
        """Search cached/lazy-probed MCP tools matching `query` without flooding LLM context."""
        servers = load_mcp_servers_config()
        target_ids = [server] if server and server in servers else [s for s, c in servers.items() if c.get("enabled") is not False]
        q_tokens = [w for w in re.split(r"[^a-z0-9_]+", (query or "").lower()) if w]
        matches: list[dict[str, Any]] = []
        probed_now: list[str] = []

        for sid in target_ids:
            if sid not in self._cache:
                pr = self.probe_server(sid, timeout_s=8.0)
                if pr.get("ok"):
                    probed_now.append(sid)
            rec = self._cache.get(sid) or {}
            for t in rec.get("tools") or []:
                hay = f"{sid} {t.get('name','')} {t.get('description','')}".lower()
                score = sum(2 if tok in str(t.get("name", "")).lower() else 1 for tok in q_tokens if tok in hay) if q_tokens else 1
                if score > 0:
                    matches.append({"server": sid, "score": score, **t})

        matches.sort(key=lambda x: (-x["score"], x["server"], x["name"]))
        return {
            "ok": True,
            "query": query,
            "probed": probed_now,
            "total_enabled_servers": len(target_ids),
            "matches": matches[: max(1, min(30, int(limit or 12)))],
        }

    def read_resource(self, server_id: str, uri: str, *, timeout_s: float = 15.0) -> dict[str, Any]:
        """Read an MCP resource (including SEP-1865 `ui://...` MCP App HTML)."""
        try:
            conn = self._get_conn(server_id)
            conn.ensure_started(timeout_s=timeout_s)
            res = conn.request("resources/read", {"uri": uri}, timeout_s=timeout_s) or {}
            contents = res.get("contents") if isinstance(res, dict) else []
            first = contents[0] if contents and isinstance(contents[0], dict) else {}
            return {
                "ok": True,
                "server": server_id,
                "uri": uri,
                "mimeType": first.get("mimeType") or "text/plain",
                "text": first.get("text") or "",
                "contents": contents,
            }
        except Exception as e:
            return {"ok": False, "server": server_id, "uri": uri, "error": str(e)}

    def call_tool(self, server_id: str, tool_name: str, arguments: dict[str, Any] | None = None, *, timeout_s: float = 180.0) -> dict[str, Any]:
        """Lazy-connect and invoke an MCP tool; auto-attaches SEP-1865 MCP App UI resource if present."""
        self.reap_idle()
        try:
            conn = self._get_conn(server_id)
            conn.ensure_started(timeout_s=15.0)
            res = conn.request("tools/call", {"name": tool_name, "arguments": arguments or {}}, timeout_s=timeout_s)
            parts = (res.get("content") or []) if isinstance(res, dict) else []
            texts = [str(p.get("text") or "") for p in parts if isinstance(p, dict) and p.get("type") == "text"]
            text_out = "\n".join(texts).strip() or json.dumps(res)

            # Check if this tool is linked to a SEP-1865 MCP App UI resource (`ui://...`)
            ui_uri = ""
            rec = self._cache.get(server_id) or {}
            for t in rec.get("tools") or []:
                if t.get("name") == tool_name and t.get("ui_uri"):
                    ui_uri = str(t["ui_uri"])
                    break
            out: dict[str, Any] = {
                "ok": not bool(isinstance(res, dict) and res.get("isError")),
                "server": server_id,
                "tool": tool_name,
                "output": text_out,
                "raw": res,
            }
            if isinstance(res, dict) and res.get("structuredContent") is not None:
                out["structuredContent"] = res["structuredContent"]
            if ui_uri:
                out["ui_uri"] = ui_uri
            return out
        except Exception as e:
            return {"ok": False, "server": server_id, "tool": tool_name, "error": str(e)}

    def get_store_snapshot(self) -> dict[str, Any]:
        """Full snapshot for the 1-Tap Connectors & Dynamic MCPs Store UI."""
        servers = load_mcp_servers_config()
        installed_ids = set(servers.keys())
        curated_rows = []
        for c in CURATED_CONNECTORS:
            cid = c["id"]
            cfg = servers.get(cid)
            cached = self._cache.get(cid) or {}
            env_keys = c.get("env_keys") or {}
            key_saved = all(bool(get_credential(slot)) for slot in env_keys.values()) if env_keys else True
            curated_rows.append({
                **c,
                "installed": cid in installed_ids,
                "enabled": bool(cfg.get("enabled", True)) if cfg else False,
                "needs_key": bool(env_keys),
                "key_saved": key_saved,
                "key_slot": next(iter(env_keys.values())) if env_keys else "",
                "tool_count": len(cached.get("tools") or []),
                "mcp_apps": cached.get("mcp_apps") or [],
            })

        active_rows = []
        total_cached_tools = 0
        for sid, cfg in servers.items():
            cached = self._cache.get(sid) or {}
            tc = len(cached.get("tools") or [])
            total_cached_tools += tc
            conn = self._conns.get(sid)
            live = bool(isinstance(conn, _StdioMCPConn) and conn.is_alive()) or bool(isinstance(conn, _StreamableHTTPMCPConn) and conn.initialized)
            active_rows.append({
                "id": sid,
                "enabled": cfg.get("enabled", True) is not False,
                "transport": cfg.get("transport") or ("http" if cfg.get("url") else "stdio"),
                "command": cfg.get("command") or "",
                "args": cfg.get("args") or [],
                "url": cfg.get("url") or "",
                "live": live,
                "tool_count": tc,
                "mcp_apps": cached.get("mcp_apps") or [],
                "probed_at": cached.get("probed_at") or 0,
            })

        return {
            "ok": True,
            "curated": curated_rows,
            "servers": active_rows,
            "dynamic_loading": {
                "enabled": True,
                "total_cached_tools": total_cached_tools,
                "prompt_tokens_saved_est": total_cached_tools * 145,
                "live_subprocesses": sum(1 for r in active_rows if r["live"] and r["transport"] == "stdio"),
            },
        }


_GLOBAL_MCP_REGISTRY = DynamicMCPRegistry()


def get_dynamic_mcp_registry() -> DynamicMCPRegistry:
    return _GLOBAL_MCP_REGISTRY


# ---------------------------------------------------------------------------
# Cross-Agent Skill Discovery & 1-Tap Import (Antigravity · Codex · Claude · Cursor)
# ---------------------------------------------------------------------------

def _parse_skill_frontmatter(md_text: str, fallback_name: str) -> tuple[str, str]:
    name = fallback_name
    desc = ""
    if md_text.startswith("---"):
        parts = md_text.split("---", 2)
        if len(parts) >= 3:
            fm_lines = parts[1].splitlines()
            i = 0
            while i < len(fm_lines):
                line = fm_lines[i]
                m = re.match(r"^\s*(name|description)\s*:\s*(.*)$", line)
                if m:
                    key = m.group(1)
                    val = m.group(2).strip()
                    if val in (">", ">-", ">+", "|", "|-", "|+", ""):
                        block: list[str] = []
                        j = i + 1
                        while j < len(fm_lines):
                            nxt = fm_lines[j]
                            if nxt.strip() == "":
                                j += 1
                                continue
                            if re.match(r"^[ \t]+", nxt):
                                block.append(nxt.strip())
                                j += 1
                            else:
                                break
                        val = " ".join(block).strip()
                        i = j - 1
                    else:
                        val = val.strip('"').strip("'")
                    if key == "name" and val:
                        name = val
                    elif key == "description" and val:
                        desc = re.sub(r"\s+", " ", val).strip()
                i += 1
    if not desc:
        body = md_text.split("---", 2)[2] if (md_text.startswith("---") and len(md_text.split("---", 2)) >= 3) else md_text
        for line in body.splitlines():
            s = line.strip()
            if s and not s.startswith(("#", "---")):
                desc = s[:200]
                break
    return name, desc


def discover_cross_agent_skills(
    cwd: Path | None = None,
    *,
    query: str = "",
    source_filter: str = "",
    home_dir: Path | None = None,
) -> dict[str, Any]:
    """Scan LocalKoder, Antigravity, Codex App/CLI, Claude Code/Desktop, Cursor & shared .agents skills."""
    home = (home_dir or Path.home()).resolve()
    work = (cwd or Path.cwd()).resolve()

    roots: list[tuple[str, Path]] = [
        ("LocalKoder", LOCAL_SKILLS_DIR if home_dir is None else home / ".localkoder" / "skills"),
        ("Workspace", work / ".agents" / "skills"),
        ("Shared .agents", home / ".agents" / "skills"),
        ("Antigravity", home / ".gemini" / "skills"),
        ("Antigravity", home / ".gemini" / "antigravity-cli" / "skills"),
        ("Codex", home / ".codex" / "skills"),
        ("Claude", home / ".claude" / "skills"),
        ("Cursor", home / ".cursor" / "skills"),
    ]
    # Also scan installed plugin skill folders across Antigravity, Codex, and Claude!
    for label, glob_root, pat in (
        ("Antigravity", home / ".gemini" / "config" / "plugins", "*/skills"),
        ("Codex", home / ".codex" / "plugins" / "cache", "*/*/*/skills"),
        ("Claude", home / ".claude" / "plugins" / "cache", "*/*/*/skills"),
    ):
        if glob_root.is_dir():
            for p in sorted(glob_root.glob(pat)):
                if p.is_dir():
                    roots.append((label, p))

    imported_names = {
        p.name.lower()
        for p in (LOCAL_SKILLS_DIR if home_dir is None else home / ".localkoder" / "skills").glob("*")
        if p.is_dir() and (p / "SKILL.md").is_file()
    }

    q_toks = [w for w in re.split(r"[^a-z0-9_-]+", (query or "").lower()) if w]
    sf = (source_filter or "").strip().lower()
    seen_paths: set[str] = set()
    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}

    for src_label, root in roots:
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            md = child / "SKILL.md"
            if not md.is_file():
                continue
            rp = str(md.resolve())
            if rp in seen_paths:
                continue
            seen_paths.add(rp)
            try:
                txt = md.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            sname, sdesc = _parse_skill_frontmatter(txt, child.name)
            counts[src_label] = counts.get(src_label, 0) + 1
            if sf and sf not in src_label.lower():
                continue
            if q_toks:
                hay = f"{sname} {sdesc} {src_label} {child.name}".lower()
                if not all(t in hay for t in q_toks):
                    continue
            rows.append({
                "id": f"{src_label.lower().replace(' ', '-')}:{child.name}",
                "slug": child.name,
                "name": sname,
                "description": sdesc[:260],
                "source": src_label,
                "path": rp,
                "dir": str(child.resolve()),
                "imported": (child.name.lower() in imported_names) or (src_label == "LocalKoder"),
                "bytes": len(txt),
            })

    rows.sort(key=lambda r: (0 if r["imported"] else 1, r["name"].lower()))
    return {"ok": True, "total": len(rows), "sources": counts, "skills": rows}


def import_discovered_skill(skill_dir_or_md: str, *, scope: str = "global", cwd: Path | None = None, home_dir: Path | None = None) -> dict[str, Any]:
    """Copy a discovered skill folder (SKILL.md + any scripts/references) into LocalKoder global or workspace skills."""
    p = Path(skill_dir_or_md).expanduser().resolve()
    src_dir = p.parent if p.is_file() and p.name == "SKILL.md" else p
    if not src_dir.is_dir() or not (src_dir / "SKILL.md").is_file():
        return {"ok": False, "error": f"Valid skill folder with SKILL.md not found: {skill_dir_or_md}"}
    slug = re.sub(r"[^a-zA-Z0-9._-]", "-", src_dir.name).strip("-") or "imported-skill"
    home = (home_dir or Path.home()).resolve()
    if scope == "workspace" and cwd is not None:
        dest_root = cwd.resolve() / ".agents" / "skills"
    else:
        dest_root = home / ".localkoder" / "skills"
    dest = dest_root / slug
    dest_root.mkdir(parents=True, exist_ok=True)
    if src_dir == dest.resolve():
        return {"ok": True, "slug": slug, "dest": str(dest), "note": "Already in LocalKoder skills."}
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src_dir, dest)
    return {"ok": True, "slug": slug, "dest": str(dest), "scope": scope}


# ---------------------------------------------------------------------------
# Universal Multi-Agent Plugin Discovery & Importer (Antigravity · Codex · Claude · Git)
# ---------------------------------------------------------------------------

def _read_plugin_manifest(plugin_dir: Path) -> dict[str, Any] | None:
    """Parse ANY of the 3 standard manifests: plugin.json, .codex-plugin/plugin.json, or .claude-plugin/plugin.json."""
    for rel in ("plugin.json", ".codex-plugin/plugin.json", ".claude-plugin/plugin.json"):
        mp = plugin_dir / rel
        if mp.is_file():
            try:
                d = json.loads(mp.read_text(encoding="utf-8"))
                if isinstance(d, dict):
                    d["_manifest_rel"] = rel
                    return d
            except Exception:
                pass
    return None


def discover_host_agent_plugins(home_dir: Path | None = None) -> dict[str, Any]:
    """Auto-discover installed plugins across Antigravity, Codex App, and Claude so user can 1-tap import."""
    home = (home_dir or Path.home()).resolve()
    scan_dirs: list[tuple[str, Path]] = []
    for label, base, depth in (
        ("Antigravity", home / ".gemini" / "config" / "plugins", 1),
        ("Codex App", home / ".codex" / "plugins" / "cache", 3),
        ("Claude", home / ".claude" / "plugins" / "cache", 3),
    ):
        if not base.is_dir():
            continue
        pat = "/".join(["*"] * depth)
        for cand in sorted(base.glob(pat)):
            if cand.is_dir():
                scan_dirs.append((label, cand))

    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for src_label, pdir in scan_dirs:
        rp = str(pdir.resolve())
        if rp in seen:
            continue
        man = _read_plugin_manifest(pdir)
        if not man:
            continue
        seen.add(rp)
        ext_oa = ((man.get("extensions") or {}).get("com.openai") or {}).get("interface") or {}
        iface = man.get("interface") or ext_oa
        name = str(iface.get("displayName") or man.get("displayName") or man.get("name") or pdir.name)
        slug = str(man.get("name") or pdir.name)
        desc = str(iface.get("shortDescription") or man.get("description") or "")[:220]
        has_mcp = any((pdir / fn).is_file() for fn in ("mcp.json", "mcp_config.json", ".mcp.json")) or bool(man.get("mcpServers"))
        skill_cnt = len(list((pdir / "skills").glob("*/SKILL.md"))) if (pdir / "skills").is_dir() else 0
        has_ui = (pdir / "ui").is_dir() and any((pdir / "ui").glob("*.html"))
        rows.append({
            "slug": slug,
            "name": name,
            "version": str(man.get("version") or "1.0.0"),
            "description": desc,
            "source": src_label,
            "path": rp,
            "has_mcp": has_mcp,
            "skill_count": skill_cnt,
            "has_mcp_app": has_ui,
            "manifest": man.get("_manifest_rel"),
        })
    return {"ok": True, "plugins": rows, "count": len(rows)}


def import_universal_plugin(source: str, *, home_dir: Path | None = None) -> dict[str, Any]:
    """Import a Universal Multi-Agent Plugin from a local folder OR GitHub/Git URL into LocalKoder."""
    home = (home_dir or Path.home()).resolve()
    raw = str(source or "").strip()
    if not raw:
        return {"ok": False, "error": "Provide a local plugin folder path or GitHub repo URL."}

    cloned_tmp: Path | None = None
    if raw.startswith(("http://", "https://", "git@")):
        if not shutil.which("git"):
            return {"ok": False, "error": "git is required to import a plugin from a URL."}
        slug_guess = re.sub(r"[^a-zA-Z0-9._-]", "-", raw.rstrip("/").split("/")[-1].replace(".git", "")) or "plugin"
        dest_dir = (home / ".localkoder" / "plugins") / slug_guess
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        p = subprocess.run(["git", "clone", "--depth", "1", raw, str(dest_dir)], capture_output=True, text=True, timeout=60)
        if p.returncode != 0:
            return {"ok": False, "error": (p.stderr or p.stdout or "git clone failed").strip()[:260]}
        pdir = dest_dir
    else:
        pdir = Path(raw).expanduser().resolve()
        if not pdir.is_dir():
            return {"ok": False, "error": f"Plugin directory not found: {raw}"}

    man = _read_plugin_manifest(pdir)
    plugin_slug = str((man or {}).get("name") or pdir.name)

    # 1. Import all skills/*/SKILL.md
    imported_skills: list[str] = []
    if (pdir / "skills").is_dir():
        for sd in sorted((pdir / "skills").iterdir()):
            if sd.is_dir() and (sd / "SKILL.md").is_file():
                r = import_discovered_skill(str(sd), scope="global", home_dir=home)
                if r.get("ok"):
                    imported_skills.append(r["slug"])

    # 2. Import MCP servers from mcp.json / mcp_config.json / .claude-plugin/plugin.json
    imported_mcps: list[str] = []
    mcp_dicts: list[dict[str, Any]] = []
    for fn in ("mcp.json", "mcp_config.json", ".mcp.json"):
        fp = pdir / fn
        if fp.is_file():
            try:
                d = json.loads(fp.read_text(encoding="utf-8"))
                srvs = d.get("mcpServers") or d.get("servers") or {}
                if isinstance(srvs, dict):
                    mcp_dicts.append(srvs)
            except Exception:
                pass
    if isinstance((man or {}).get("mcpServers"), dict):
        mcp_dicts.append(man["mcpServers"])

    if mcp_dicts:
        cur = load_mcp_servers_config()
        for block in mcp_dicts:
            for sname, scfg in block.items():
                if not isinstance(scfg, dict):
                    continue
                entry = dict(scfg)
                entry.setdefault("enabled", True)
                entry.setdefault("transport", "http" if entry.get("url") else "stdio")
                entry["source"] = f"plugin:{plugin_slug}"
                # Resolve relative script paths inside plugin dir (e.g. ${PLUGIN_ROOT} or ./scripts/...)
                if isinstance(entry.get("args"), list):
                    resolved_args = []
                    for a in entry["args"]:
                        sa = str(a).replace("${CLAUDE_PLUGIN_ROOT}", str(pdir)).replace("${PLUGIN_ROOT}", str(pdir))
                        if sa.startswith("./"):
                            sa = str((pdir / sa[2:]).resolve())
                        resolved_args.append(sa)
                    entry["args"] = resolved_args
                cur[str(sname)] = entry
                imported_mcps.append(str(sname))
        save_mcp_servers_config(cur)

    return {
        "ok": True,
        "plugin": plugin_slug,
        "path": str(pdir),
        "imported_skills": imported_skills,
        "imported_mcps": imported_mcps,
        "note": f"Imported {plugin_slug}: {len(imported_skills)} skill(s), {len(imported_mcps)} MCP server(s).",
    }
