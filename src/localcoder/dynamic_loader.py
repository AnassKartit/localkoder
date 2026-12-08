"""Zero-bloat Dynamic Skill Registry, Intelligent Lazy MCP Loader & Sequential Subagent for localcoder.

Designed for 16K–32K local coding models (Qwen4-35B-A3B, Qwen3, Gemma 4):
- Indexes ~100 local SKILL.md files in Python (<10ms, 0 LLM tokens at startup).
- Discovers MCP servers lazily WITHOUT spawning subprocesses or injecting huge
  JSON tool schemas on Turn 1.
- Exposes compact fixed meta-tools (`use_skill`, `use_mcp`, `spawn_subagent` —
  ~330 tokens total) so `body["tools"]` stays immutable across turns, preserving
  100% llama.cpp KV-cache prefix reuse (`f_keep = 1.000`).
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger("localcoder")

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "create", "do",
    "file", "for", "from", "get", "help", "how", "i", "in", "is", "it",
    "make", "me", "my", "need", "of", "on", "or", "please", "run", "show",
    "some", "that", "the", "this", "to", "use", "using", "want", "with", "you",
}

# Generic MCP server discovery matches configured server names only (zero scenario-specific keyword tables).
_SERVER_HINTS: dict[str, tuple[str, ...]] = {}


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9][a-z0-9_-]{1,}", (text or "").lower())
    out: set[str] = set()
    for w in words:
        if w in _STOPWORDS:
            continue
        out.add(w)
        if "-" in w or "_" in w:
            for part in re.split(r"[-_]+", w):
                if len(part) >= 2 and part not in _STOPWORDS:
                    out.add(part)
    return out


@dataclass
class SkillEntry:
    name: str
    description: str
    path: str
    source: str
    tokens: set[str]


def _parse_frontmatter(text: str) -> tuple[str, str]:
    name = ""
    desc = ""
    m = re.match(r"\A---\s*\n(.*?)\n---", text, re.S)
    if not m:
        return name, desc
    fm = m.group(1)
    nm = re.search(r"^name:\s*(.+)$", fm, re.M)
    if nm:
        name = nm.group(1).strip().strip("\"'")
    dm = re.search(r"^description:\s*(.+)$", fm, re.M)
    if dm:
        val = dm.group(1).strip()
        if val in ("|", ">", "|-", ">-"):
            lines = []
            for line in fm[dm.end():].splitlines():
                if line.startswith((" ", "\t")) or not line.strip():
                    lines.append(line.strip())
                else:
                    break
            desc = " ".join(l for l in lines if l)
        else:
            desc = val.strip("\"'")
    return name, desc


class SkillRegistry:
    """Indexes local SKILL.md directories with 0 startup LLM token cost."""

    def __init__(self, cwd: str | None = None, repo_skills_dir: str | None = None):
        self.cwd = cwd or os.getcwd()
        self.repo_skills_dir = repo_skills_dir
        self.skills: dict[str, SkillEntry] = {}
        self.refresh()

    def _search_dirs(self) -> list[tuple[str, Path]]:
        home = Path.home()
        dirs: list[tuple[str, Path]] = [
            ("project", Path(self.cwd) / ".agents" / "skills"),
            ("localcoder", home / ".localcoder" / "skills"),
            ("agents", home / ".agents" / "skills"),
            ("pi", home / ".pi" / "agent" / "skills"),
            ("claude", home / ".claude" / "skills"),
        ]
        if self.repo_skills_dir:
            dirs.append(("bundled", Path(self.repo_skills_dir)))
        return dirs

    def refresh(self) -> int:
        self.skills.clear()
        if os.environ.get("LOCALCODER_NO_SKILLS", "").lower() in ("1", "true", "yes", "on"):
            return 0
        for source, base in self._search_dirs():
            if not base.is_dir():
                continue
            try:
                entries = sorted(base.iterdir())
            except OSError:
                continue
            for item in entries:
                skill_md = item / "SKILL.md" if item.is_dir() else None
                if not skill_md or not skill_md.is_file():
                    continue
                try:
                    head = skill_md.read_text(encoding="utf-8", errors="replace")[:2400]
                except OSError:
                    continue
                fm_name, fm_desc = _parse_frontmatter(head)
                name = (fm_name or item.name).strip()
                key = name.lower()
                if key in self.skills:
                    continue
                if not fm_desc:
                    for line in head.splitlines():
                        s = line.strip()
                        if s and not s.startswith(("#", "---")):
                            fm_desc = s[:220]
                            break
                toks = _tokenize(name + " " + fm_desc)
                self.skills[key] = SkillEntry(
                    name=name,
                    description=fm_desc[:260],
                    path=str(skill_md),
                    source=source,
                    tokens=toks,
                )
        return len(self.skills)

    def score(self, query: str) -> list[tuple[int, SkillEntry]]:
        q_low = (query or "").lower()
        q_toks = _tokenize(q_low)
        if not q_toks:
            return []
        ranked: list[tuple[int, SkillEntry]] = []
        for entry in self.skills.values():
            s = 0
            en = entry.name.lower()
            name_toks = _tokenize(en)
            if re.search(rf"(?<![a-z0-9]){re.escape(en)}(?![a-z0-9])", q_low):
                s += 14
            name_hits = q_toks & name_toks
            s += len(name_hits) * 6
            desc_hits = q_toks & (entry.tokens - name_toks)
            s += len(desc_hits) * 2
            if s > 0:
                ranked.append((s, entry))
        ranked.sort(key=lambda pair: (-pair[0], len(pair[1].name), pair[1].name))
        return ranked

    def search(self, query: str, top_k: int = 6) -> str:
        ranked = self.score(query)[:top_k]
        if not ranked:
            return (
                f"No skills matched '{query}'. "
                f"Indexed {len(self.skills)} skills; call use_skill(action='list') to browse."
            )
        lines = [f"Matched {len(ranked)} skill(s) (of {len(self.skills)} indexed):"]
        for _, e in ranked:
            lines.append(f"- {e.name} [{e.source}]: {e.description[:150]}")
        lines.append("Call use_skill(action='load', query='<name>') to load full instructions.")
        return "\n".join(lines)

    def list_skills(self, limit: int = 40) -> str:
        names = sorted(e.name for e in self.skills.values())
        shown = names[:limit]
        extra = f" (+{len(names) - limit} more; use action='search')" if len(names) > limit else ""
        return f"Available skills ({len(names)}): {', '.join(shown)}{extra}"

    def match_hint(self, prompt: str, top_k: int = 2, min_score: int = 12) -> str:
        ranked = [(sc, e) for sc, e in self.score(prompt) if sc >= min_score][:top_k]
        if not ranked:
            return ""
        names = ", ".join(e.name for _, e in ranked)
        return (
            f"Relevant local skill(s) available: {names}. "
            f"Call use_skill(action='load', query='{ranked[0][1].name}') before acting if you need its rules."
        )

    def load(self, name_or_query: str, max_chars: int = 3800) -> str:
        q = (name_or_query or "").strip().lower()
        entry = self.skills.get(q)
        if entry is None:
            ranked = self.score(name_or_query)
            if not ranked:
                return f"Error: skill '{name_or_query}' not found. Try use_skill(action='search', query='...')."
            entry = ranked[0][1]
        try:
            text = Path(entry.path).read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            return f"Error reading {entry.path}: {e}"
        body = re.sub(r"\A---\s*\n.*?\n---\s*\n?", "", text, count=1, flags=re.S).strip()
        header = f"[SKILL: {entry.name} | path: {entry.path}]\n"
        if len(body) <= max_chars:
            return header + body
        cut = body[:max_chars]
        nl = cut.rfind("\n")
        if nl > int(max_chars * 0.7):
            cut = cut[:nl]
        return (
            header
            + cut
            + f"\n\n[Truncated at {len(cut)}/{len(body)} chars to fit local context. "
            + f"Use read_file on {entry.path} only if a specific detail is missing.]"
        )

    def save(self, name: str, content: str, description: str = "") -> str:
        """Hermes-style self-improving skill writer: saves/updates ~/.localcoder/skills/<name>/SKILL.md."""
        slug = re.sub(r"[^a-z0-9_-]+", "-", (name or "").strip().lower()).strip("-")
        if not slug:
            return "Error: provide a non-empty skill name in 'query'."
        if not (content or "").strip():
            return "Error: provide skill instructions in 'content'."
        skill_dir = Path.home() / ".localcoder" / "skills" / slug
        skill_dir.mkdir(parents=True, exist_ok=True)
        skill_md = skill_dir / "SKILL.md"
        body = content.strip()
        if not body.startswith("---"):
            desc = (description or body.splitlines()[0].lstrip("# ").strip())[:180]
            body = f"---\nname: {slug}\ndescription: {desc}\n---\n\n{body}\n"
        skill_md.write_text(body, encoding="utf-8")
        total = self.refresh()
        return f"Saved self-learned skill '{slug}' to {skill_md} ({len(body)} chars; {total} skills indexed)."

    @staticmethod
    def _memory_path() -> Path:
        p = Path.home() / ".localcoder" / "memory.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def remember(self, topic: str, note: str) -> str:
        """Append a durable cross-session memory note (Hermes persistent memory)."""
        text = (note or topic or "").strip()
        if not text:
            return "Error: provide a memory note in 'content'."
        low = text.lower()
        if any(k in low for k in ("api_key", "sk-", "bearer ", "password=", "secret_key")):
            return "Refused: never store credentials or API keys in persistent memory."
        mp = self._memory_path()
        tag = f"[{topic.strip()}] " if topic and note else ""
        line = f"- {tag}{text}\n"
        with mp.open("a", encoding="utf-8") as f:
            f.write(line)
        return f"Remembered in {mp}: {line.strip()}"

    def recall(self, query: str = "") -> str:
        """Search durable cross-session memory notes in ~/.localcoder/memory.md."""
        mp = self._memory_path()
        if not mp.is_file():
            return "No persistent memory saved yet (~/.localcoder/memory.md)."
        lines = [l.strip() for l in mp.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
        if not query:
            return "\n".join(lines[-25:]) or "Memory file is empty."
        q_toks = _tokenize(query)
        scored = []
        for l in lines:
            sc = len(q_toks & _tokenize(l))
            if sc > 0:
                scored.append((sc, l))
        scored.sort(key=lambda x: -x[0])
        if not scored:
            return f"No memory entries matched '{query}'. Recent:\n" + "\n".join(lines[-8:])
        return "\n".join(l for _, l in scored[:12])


@dataclass
class LazyMCPConfig:
    name: str
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    source: str = "localcoder"
    transport: str = "stdio"  # "stdio" | "http" | "sse" | "oauth"
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    auth: str = ""  # "", "bearer", "api_key", "oauth"


def _expand_env_vars(value: str) -> str:
    """Expand ${VAR} and $VAR references from os.environ without leaking secrets to disk."""
    def _repl(m):
        return os.environ.get(m.group(1) or m.group(2) or "", "")
    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)", _repl, str(value or ""))


class RemoteHTTPMCPServer:
    """Zero-dependency Streamable HTTP / JSON-RPC MCP client with Bearer/API-key/header auth."""

    def __init__(self, name: str, url: str, headers: dict[str, str] | None = None):
        self.name = name
        self.url = url
        self.headers = {k: _expand_env_vars(v) for k, v in (headers or {}).items()}
        self.tools: dict[str, dict[str, Any]] = {}
        self.process = None  # duck-type marker: alive tracked via self._connected
        self._connected = False
        self._session_id: str | None = None
        self._req_id = 0
        self.auth_required_url: str | None = None

    def is_alive(self) -> bool:
        return self._connected

    def _rpc(self, method: str, params: dict[str, Any] | None = None, timeout: int = 30) -> dict[str, Any]:
        import urllib.error
        import urllib.request

        self._req_id += 1
        payload = {"jsonrpc": "2.0", "id": self._req_id, "method": method}
        if params is not None:
            payload["params"] = params
        hdrs = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self.headers,
        }
        if self._session_id:
            hdrs["Mcp-Session-Id"] = self._session_id
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                sid = resp.headers.get("Mcp-Session-Id")
                if sid:
                    self._session_id = sid
                raw = resp.read().decode("utf-8", errors="replace").strip()
        except urllib.error.HTTPError as e:
            if e.code == 401:
                self.auth_required_url = self.url
                raise PermissionError(f"HTTP 401 OAuth/Bearer auth required for {self.url}")
            raise RuntimeError(f"HTTP {e.code} from {self.url}: {e.read().decode('utf-8', errors='replace')[:200]}")

        if not raw:
            return {}
        if raw.startswith("{"):
            return json.loads(raw)
        # Parse SSE streamable-http data: lines
        last_obj: dict[str, Any] = {}
        for line in raw.splitlines():
            if line.startswith("data:"):
                chunk = line[5:].strip()
                if chunk.startswith("{"):
                    try:
                        last_obj = json.loads(chunk)
                    except Exception:
                        pass
        return last_obj

    def start(self) -> bool:
        try:
            self._rpc("initialize", {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "localcoder", "version": "2.0"},
            })
            res = self._rpc("tools/list", {})
            for t in (res.get("result") or {}).get("tools") or []:
                if isinstance(t, dict) and t.get("name"):
                    self.tools[t["name"]] = t
            self._connected = True
            return True
        except Exception as e:
            logger.warning(f"Remote HTTP MCP '{self.name}' connect failed: {e}")
            self._connected = False
            return False

    def stop(self):
        self._connected = False

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        res = self._rpc("tools/call", {"name": tool_name, "arguments": arguments}, timeout=60)
        if "error" in res:
            return f"MCP Error: {res['error']}"
        content = (res.get("result") or {}).get("content") or []
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            else:
                parts.append(json.dumps(item))
        return "\n".join(parts) or json.dumps(res.get("result", {}))


class DynamicMCPLoader:
    """Discovers MCP server configs lazily and connects ONLY on demand."""

    def __init__(self, mcp_manager=None, config_path: str | None = None):
        self.mcp_manager = mcp_manager
        self.configs: dict[str, LazyMCPConfig] = {}
        self.discover(config_path)

    def discover(self, config_path: str | None = None) -> int:
        self.configs.clear()
        if os.environ.get("LOCALCODER_NO_MCP", "").lower() in ("1", "true", "yes", "on"):
            return 0
        home = Path.home()

        primary = Path(config_path) if config_path else (home / ".localcoder" / "mcp.json")
        self._load_standard_json(primary, "localcoder")

        if os.environ.get("LOCALCODER_MCP_DISCOVER_GLOBAL", "1").lower() not in ("0", "false", "no"):
            self._load_opencode_json(home / ".config" / "opencode" / "opencode.json")
            self._load_standard_json(home / ".claude.json", "claude")

        if self.mcp_manager:
            for name, srv in self.mcp_manager.servers.items():
                if name not in self.configs:
                    self.configs[name] = LazyMCPConfig(
                        name=name,
                        command=srv.command,
                        args=list(srv.args),
                        env=dict(srv.env),
                        cwd=srv.cwd,
                        source="active",
                    )
        return len(self.configs)

    def _load_standard_json(self, path: Path, source: str):
        if not path.is_file():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        servers = data.get("servers") or data.get("mcpServers") or {}
        if not isinstance(servers, dict):
            return
        for name, cfg in servers.items():
            if not isinstance(cfg, dict) or name in self.configs:
                continue
            if cfg.get("enabled") is False:
                continue
            url = str(cfg.get("url") or "").strip()
            cmd = str(cfg.get("command") or "").strip()
            auth = str(cfg.get("auth") or ("oauth" if cfg.get("oauth") else "")).lower()
            headers = {str(k): str(v) for k, v in (cfg.get("headers") or {}).items()}
            if url:
                transport = "oauth" if auth == "oauth" else str(cfg.get("transport") or cfg.get("type") or "http").lower()
                self.configs[name] = LazyMCPConfig(
                    name=name,
                    transport=transport,
                    url=url,
                    headers=headers,
                    auth=auth or ("bearer" if any(k.lower() == "authorization" for k in headers) else ""),
                    env={str(k): str(v) for k, v in (cfg.get("env") or {}).items()},
                    source=source,
                )
            elif cmd:
                self.configs[name] = LazyMCPConfig(
                    name=name,
                    command=cmd,
                    args=[str(a) for a in (cfg.get("args") or [])],
                    env={str(k): _expand_env_vars(v) for k, v in (cfg.get("env") or {}).items()},
                    cwd=cfg.get("cwd"),
                    source=source,
                    transport="stdio",
                )

    def _load_opencode_json(self, path: Path):
        if not path.is_file():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        mcps = data.get("mcp") or {}
        if not isinstance(mcps, dict):
            return
        for name, cfg in mcps.items():
            if not isinstance(cfg, dict) or name in self.configs:
                continue
            if cfg.get("enabled") is False:
                continue
            url = str(cfg.get("url") or "").strip()
            cmd = cfg.get("command")
            if url:
                headers = {str(k): str(v) for k, v in (cfg.get("headers") or {}).items()}
                auth = "oauth" if cfg.get("oauth") else ("bearer" if any(k.lower() == "authorization" for k in headers) else "")
                self.configs[name] = LazyMCPConfig(
                    name=name,
                    transport="oauth" if auth == "oauth" else "http",
                    url=url,
                    headers=headers,
                    auth=auth,
                    source="opencode",
                )
            elif isinstance(cmd, list) and cmd:
                self.configs[name] = LazyMCPConfig(
                    name=name,
                    command=str(cmd[0]),
                    args=[str(a) for a in cmd[1:]],
                    env={str(k): _expand_env_vars(v) for k, v in (cfg.get("environment") or cfg.get("env") or {}).items()},
                    cwd=cfg.get("cwd"),
                    source="opencode",
                    transport="stdio",
                )

    def _ensure_server(self, server_name: str):
        from localcoder.mcp_client import MCPServer, get_mcp_manager

        mgr = self.mcp_manager or get_mcp_manager()
        self.mcp_manager = mgr

        resolved = server_name
        if resolved not in self.configs:
            low = (server_name or "").lower()
            for k in self.configs:
                if k.lower() == low or low in k.lower():
                    resolved = k
                    break
        if resolved in mgr.servers:
            srv = mgr.servers[resolved]
            alive = srv.is_alive() if hasattr(srv, "is_alive") else bool(srv.process and srv.process.poll() is None)
            if alive:
                return resolved, srv

        cfg = self.configs.get(resolved)
        if cfg is None:
            return None, f"Error: MCP server '{server_name}' not configured. Available: {', '.join(sorted(self.configs)) or 'none'}"

        if cfg.url and cfg.transport != "oauth":
            srv = RemoteHTTPMCPServer(cfg.name, cfg.url, headers=cfg.headers)
            if srv.start():
                mgr.servers[cfg.name] = srv
                for tname in srv.tools:
                    mgr._tool_map[f"mcp__{cfg.name}__{tname}"] = (cfg.name, tname)
                logger.info(f"Lazy HTTP MCP connected '{cfg.name}': {len(srv.tools)} tools")
                return cfg.name, srv
            if not srv.auth_required_url:
                return None, f"Error: Remote MCP server '{cfg.name}' ({cfg.url}) failed to connect."
            # Auto-fallback on HTTP 401 to OAuth 2.1 / PKCE browser bridge via mcp-remote!
            logger.info(f"HTTP 401 on '{cfg.name}'; falling back to OAuth 2.1 mcp-remote bridge")

        if cfg.url:
            # OAuth 2.1 / PKCE / SSE bridge via official mcp-remote (supports Gmail, Notion, Linear, Sentry, GitHub, Cloudflare)
            bridge_args = ["-y", "mcp-remote", cfg.url]
            for hk, hv in cfg.headers.items():
                bridge_args.extend(["--header", f"{hk}: {_expand_env_vars(hv)}"])
            srv = MCPServer(cfg.name, "npx", args=bridge_args, env=cfg.env, cwd=cfg.cwd)
        else:
            srv = MCPServer(cfg.name, cfg.command, args=cfg.args, env=cfg.env, cwd=cfg.cwd)
        if not srv.start():
            srv.stop()
            return None, f"Error: MCP server '{cfg.name}' failed to start or handshake."
        mgr.servers[cfg.name] = srv
        for tname in srv.tools:
            mgr._tool_map[f"mcp__{cfg.name}__{tname}"] = (cfg.name, tname)
        logger.info(f"Lazy MCP connected '{cfg.name}': {len(srv.tools)} tools")
        return cfg.name, srv

    def list_servers(self) -> str:
        if not self.configs:
            return "No MCP servers configured (~/.localcoder/mcp.json)."
        active = self.mcp_manager.servers if self.mcp_manager else {}
        lines = [f"Configured MCP servers ({len(self.configs)}, lazy — 0 tokens until used):"]
        for name in sorted(self.configs):
            cfg = self.configs[name]
            srv = active.get(name)
            alive = (srv.is_alive() if hasattr(srv, "is_alive") else bool(srv and srv.process and srv.process.poll() is None)) if srv else False
            if alive:
                st = f"connected ({len(srv.tools)} tools)"
            else:
                mode = f"{cfg.transport}" + (f"/{cfg.auth}" if cfg.auth else "")
                st = f"lazy ({mode})"
            lines.append(f"- {name} [{cfg.source}]: {st}")
        lines.append("Call use_mcp(action='search', server='<name>', query='...') to inspect tools.")
        return "\n".join(lines)

    @staticmethod
    def _compact_sig(tname: str, tdef: dict[str, Any]) -> str:
        schema = tdef.get("inputSchema") or {}
        props = schema.get("properties") or {}
        req = set(schema.get("required") or [])
        args = []
        for k, v in list(props.items())[:6]:
            typ = v.get("type", "any") if isinstance(v, dict) else "any"
            mark = "" if k in req else "?"
            args.append(f"{k}{mark}:{typ}")
        if len(props) > 6:
            args.append(f"+{len(props) - 6} more")
        desc = (tdef.get("description") or "").replace("\n", " ").strip()[:110]
        return f"{tname}({', '.join(args)}) — {desc}"

    def search_tools(self, query: str = "", server: str | None = None, top_k: int = 10) -> str:
        targets: list[str] = []
        if server:
            targets = [server]
        else:
            q_low = (query or "").lower()
            for name in self.configs:
                if name.lower() in q_low or any(h in q_low for h in _SERVER_HINTS.get(name.lower(), ())):
                    targets.append(name)
            if not targets and len(self.configs) <= 2:
                targets = list(self.configs.keys())
        if not targets:
            return self.list_servers()

        q_toks = _tokenize(query)
        matches: list[tuple[int, str, str, dict[str, Any]]] = []
        errors: list[str] = []
        for target in targets[:2]:
            sname, srv = self._ensure_server(target)
            if sname is None:
                errors.append(str(srv))
                continue
            for tname, tdef in srv.tools.items():
                if not q_toks:
                    sc = 1
                else:
                    ttoks = _tokenize(tname + " " + (tdef.get("description") or ""))
                    sc = len(q_toks & ttoks) * 3 + (5 if any(t in tname.lower() for t in q_toks) else 0)
                if sc > 0 or not q_toks:
                    matches.append((sc, sname, tname, tdef))

        matches.sort(key=lambda x: (-x[0], x[1], x[2]))
        if not matches:
            return ("\n".join(errors) + "\n" if errors else "") + f"No MCP tools matched '{query}'."
        lines = [f"MCP tools ({min(len(matches), top_k)}/{len(matches)}):"]
        for _, sname, tname, tdef in matches[:top_k]:
            lines.append(f"- [{sname}] {self._compact_sig(tname, tdef)}")
        lines.append("Call use_mcp(action='call', server='<server>', tool='<tool>', arguments={...}) or action='describe'.")
        if errors:
            lines.append("Warnings: " + "; ".join(errors))
        return "\n".join(lines)

    def describe_tool(self, server: str, tool: str) -> str:
        sname, srv = self._ensure_server(server)
        if sname is None:
            return str(srv)
        tdef = srv.tools.get(tool)
        if not tdef:
            avail = ", ".join(sorted(srv.tools)[:20])
            return f"Error: tool '{tool}' not found on '{sname}'. Available: {avail}"
        schema_str = json.dumps(tdef.get("inputSchema", {}), indent=2)[:2500]
        return f"[{sname}] {tool}\nDescription: {tdef.get('description', '')}\nSchema:\n{schema_str}"

    @staticmethod
    def _compact_mcp_result(tool: str, raw: str) -> str:
        """Smart context-preserving compactor for verbose MCP tool responses (e.g. 43KB browser snapshots & multi-monitor screenshots)."""
        if not raw:
            return raw
        tlow = (tool or "").lower()
        if len(raw) <= 3200 and tlow != "browser_screenshot":
            return raw
        try:
            data = json.loads(raw)
        except Exception:
            return raw

        if not isinstance(data, dict):
            return raw

        if tlow == "browser_attach_current_chrome":
            prof = data.get("profile") or {}
            compact = {
                "attached": data.get("attached"),
                "backend": data.get("backend"),
                "profileLabel": prof.get("profileLabel") or prof.get("name"),
                "claimedTab": data.get("claimedTab") or data.get("activeTab"),
                "url": data.get("url"),
                "title": data.get("title"),
            }
            return json.dumps({k: v for k, v in compact.items() if v is not None}, indent=2)

        if tlow == "browser_snapshot":
            elems: list[dict[str, Any]] = []
            def _collect(obj):
                if isinstance(obj, list):
                    for it in obj:
                        if isinstance(it, dict) and (it.get("ref") or it.get("role") or it.get("tag")):
                            elems.append(it)
                        else:
                            _collect(it)
                elif isinstance(obj, dict):
                    for k in ("elements", "items", "nodes", "interactive", "frames"):
                        if k in obj:
                            _collect(obj[k])
            _collect(data)
            if elems:
                def _priority(el: dict[str, Any]) -> tuple[int, int]:
                    role = str(el.get("role") or el.get("tag") or "").lower()
                    txt = " ".join(str(el.get(k) or "") for k in ("name", "label", "text", "placeholder", "ariaLabel", "id", "selector")).lower()
                    if any(k in role for k in ("search", "input", "textbox", "combobox", "select", "textarea")) or "search" in txt:
                        return (0, len(txt))
                    if any(k in role for k in ("button", "checkbox", "radio", "tab", "option")):
                        return (1, len(txt))
                    if any(k in txt for k in ("best seller", "sort", "filter", "next", "cart", "holder", "price")):
                        return (2, len(txt))
                    return (3, len(txt))

                # Skip invisible/collapsed 0x0 or 1x1 elements when geometry is present
                def _is_visible(el: dict[str, Any]) -> bool:
                    if el.get("visible") is False or el.get("hidden") is True:
                        return False
                    box = el.get("bbox") or el.get("rect") or el.get("bounds")
                    if isinstance(box, dict):
                        w = box.get("width", box.get("w", 10))
                        h = box.get("height", box.get("h", 10))
                        if (w is not None and w <= 2) or (h is not None and h <= 2):
                            return False
                    return True

                elems = [e for e in elems if _is_visible(e)] or elems
                elems.sort(key=_priority)
                header = f"URL: {data.get('url', '')} | Title: {data.get('title', '')} | Visible elements: {len(elems)} (compacted)"
                lines = [header]
                total_chars = len(header)
                for el in elems:
                    ref = el.get("ref") or el.get("id") or "?"
                    role = el.get("role") or el.get("tag") or "el"
                    label = (
                        el.get("name") or el.get("ariaLabel") or el.get("label")
                        or el.get("placeholder") or el.get("text") or ""
                    )
                    label = re.sub(r"\s+", " ", str(label)).strip()[:85]
                    sel = str(el.get("selector") or el.get("css") or el.get("id") or "")
                    sel_hint = f" sel={sel[:45]}" if sel and sel not in label else ""
                    line = f"ref={ref} | {role} | {label!r}{sel_hint}"
                    if total_chars + len(line) > 3500:
                        lines.append(f"... (+{len(elems) - len(lines) + 1} more elements omitted)")
                        break
                    lines.append(line)
                    total_chars += len(line) + 1
                return "\n".join(lines)

        if tlow == "browser_read_text":
            txt = str(data.get("text") or data.get("content") or "")
            if txt:
                url_s = str(data.get("url") or "")
                cleaned_lines = []
                seen = set()
                for ln in txt.splitlines():
                    s = re.sub(r"\s+", " ", ln).strip()
                    if not s or len(s) < 2:
                        continue
                    if s in seen and len(s) < 35:
                        continue
                    seen.add(s)
                    cleaned_lines.append(s)
                joined = "\n".join(cleaned_lines)
                header = f"URL: {url_s} | Title: {data.get('title', '')} | Extracted {len(joined)} chars\n"
                return header + joined[:7200]

        if tlow == "browser_screenshot":
            # Keep lossless PNG on disk; compute patch-aligned 768px compressed JPEG & exact click coordinate map!
            saved = str(data.get("path") or data.get("file") or "")
            if saved and Path(saved).is_file():
                try:
                    from localcoder.vision_context import compress_screenshot_for_context, detect_monitors

                    mons = detect_monitors()
                    main_mon = next((m for m in mons if m.is_main), mons[0] if mons else None)
                    vw = int(data.get("vw") or data.get("width") or 0)
                    vh = int(data.get("vh") or data.get("height") or 0)
                    meta = compress_screenshot_for_context(
                        saved,
                        max_side=768,
                        quality=72,
                        monitor=main_mon,
                        logical_viewport=(vw, vh) if (vw > 0 and vh > 0) else None,
                    )
                    if meta.get("ok"):
                        return json.dumps(
                            {
                                "ok": True,
                                "saved_path": saved,
                                "compressed_for_vlm": meta["compressed_path"],
                                "orig_size": meta["orig_size"],
                                "model_size": meta["model_size"],
                                "vision_tokens_before_after": f"{meta['orig_vision_tokens']} -> {meta['model_vision_tokens']} ({meta['token_savings_x']}x smaller)",
                                "coord_map": meta["coord_map"],
                                "monitors_detected": len(mons),
                            },
                            indent=2,
                        )
                except Exception:
                    pass

        return raw

    def call_tool(self, server: str, tool: str, arguments: dict[str, Any] | None = None) -> str:
        if not server and "__" in (tool or ""):
            parts = tool.split("__")
            if len(parts) >= 3 and parts[0] == "mcp":
                server, tool = parts[1], "__".join(parts[2:])
        sname, srv = self._ensure_server(server)
        if sname is None:
            return str(srv)
        if tool not in srv.tools:
            avail = ", ".join(sorted(srv.tools)[:20])
            return f"Error: unknown tool '{tool}' on '{sname}'. Available: {avail}"
        raw = srv.call_tool(tool, arguments or {})
        return self._compact_mcp_result(tool, raw)

    def match_hint(self, prompt: str) -> str:
        q_low = (prompt or "").lower()
        hits = []
        for name in sorted(self.configs):
            nlow = name.lower()
            if nlow in q_low or any(
                re.search(rf"(?<![a-z0-9]){re.escape(h)}(?![a-z0-9])", q_low)
                for h in _SERVER_HINTS.get(nlow, ())
            ):
                hits.append(name)
        if not hits:
            return ""
        shown = ", ".join(hits[:3])
        return (
            f"Lazy MCP server(s) matching request: {shown}. "
            f"Call use_mcp(action='search', server='{hits[0]}', query='...') to inspect or call tools."
        )


DYNAMIC_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "use_skill",
            "description": "Hermes-style dynamic skill & memory tool (0-bloat): search/load/list skills, save a newly learned SKILL.md, or remember/recall durable cross-session facts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["search", "load", "list", "save", "remember", "recall"]},
                    "query": {"type": "string", "description": "Skill name, topic, or search keywords"},
                    "content": {"type": "string", "description": "Skill markdown or memory note (for action='save'|'remember')"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "use_mcp",
            "description": "Discover, inspect, or call configured lazy MCP server tools on demand.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "search", "describe", "call"]},
                    "server": {"type": "string", "description": "MCP server name"},
                    "query": {"type": "string", "description": "Tool search keywords"},
                    "tool": {"type": "string", "description": "Tool name for describe/call"},
                    "arguments": {"type": "object", "description": "JSON arguments for action='call'"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "spawn_subagent",
            "description": "Run a sequential clean-context subagent (research|reviewer|coder) on the same local LLM with 0 extra RAM. Keeps the parent 16K context clean.",
            "parameters": {
                "type": "object",
                "properties": {
                    "role": {"type": "string", "enum": ["research", "reviewer", "coder"]},
                    "task": {"type": "string", "description": "Focused subtask instruction"},
                    "files": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional file paths to preload into the clean subagent context (max 3)",
                    },
                },
                "required": ["role", "task"],
            },
        },
    },
]


def run_sequential_subagent(
    api_base: str,
    model: str,
    role: str,
    task: str,
    files: list[str] | None = None,
    cwd: str | None = None,
    api_key: str | None = None,
) -> str:
    """Execute one clean-context sequential worker call on the live local LLM."""
    import urllib.request

    base_dir = Path(cwd or os.getcwd())
    file_blocks: list[str] = []
    budget = 8000
    for fp in (files or [])[:3]:
        p = Path(fp).expanduser()
        if not p.is_absolute():
            p = base_dir / p
        if p.is_file():
            try:
                txt = p.read_text(encoding="utf-8", errors="replace")[: min(4000, budget)]
                budget -= len(txt)
                file_blocks.append(f"--- FILE: {p} ---\n{txt}")
            except OSError:
                pass
        if budget <= 400:
            break

    role_prompts = {
        "reviewer": (
            "You are a ruthless senior code reviewer subagent. Inspect the code for real bugs, "
            "edge cases, syntax/API mismatches, and security/runtime defects. "
            "Return ONLY a concise bullet list of concrete issues with exact line/fix guidance (or 'NO ISSUES FOUND')."
        ),
        "research": (
            "You are a focused codebase research subagent. Extract exact facts, symbols, line numbers, "
            "and answers from the provided files in <= 10 concise bullets."
        ),
        "coder": (
            "You are a precision implementation subagent. Produce clean, complete, edge-case-safe "
            "code or exact patch instructions concisely with zero filler."
        ),
    }
    sys_txt = role_prompts.get(role, role_prompts["research"])
    user_txt = task + ("\n\n" + "\n\n".join(file_blocks) if file_blocks else "")

    is_q4 = "qwen4" in (model or "").lower() or "qwen-4" in (model or "").lower()
    effort = "low" if role == "reviewer" else "off"
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_txt},
            {"role": "user", "content": user_txt},
        ],
        "max_tokens": 1200,
        "stream": False,
    }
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
            body["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": "low"}
    else:
        body["temperature"] = 0.2

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{api_base.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=240) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        out = (msg.get("content") or msg.get("reasoning_content") or "").strip()
        return f"[SUBAGENT:{role}]\n{out[:2000]}"
    except Exception as e:
        return f"[SUBAGENT:{role} ERROR] {e}"
