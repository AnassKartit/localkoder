"""Hermes x OpenCode hybrid harness primitives for LK (LocalKoder).

Zero external dependencies — provides:
  - Multi-layer persistent memory (`~/.localkoder/MEMORY.md` + `USER.md` + workspace `.localkoder/MEMORY.md`)
  - Automatic provider/model fallback chain (`~/.localkoder/fallbacks.json`)
  - Workspace file checkpoints & instant 1-click undo/revert (`.localkoder/checkpoints/`)
  - Cron / scheduled autonomous task store + emergency pause/resume (`~/.localkoder/cron.json`)
  - Progressive-disclosure SKILL.md catalog (0 startup tokens; built-in Gemma 4 / MedGemma 2 / Media Studio skills)
  - Workspace `@file` fuzzy path resolver & scoped subagent delegation runner
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

LK_HOME = Path.home() / ".localkoder"
LEGACY_HOME = Path.home() / ".localcoder"

MEMORY_FILE = LK_HOME / "MEMORY.md"
USER_PROFILE_FILE = LK_HOME / "USER.md"
FALLBACKS_FILE = LK_HOME / "fallbacks.json"
CRON_FILE = LK_HOME / "cron.json"
PAUSE_FLAG_FILE = LK_HOME / "PAUSED"


# ---------------------------------------------------------------------------
# 1. Persistent Multi-Layer Memory (Hermes-style)
# ---------------------------------------------------------------------------

class MemoryStore:
    """Manages global MEMORY.md, USER.md, and per-project .localkoder/MEMORY.md."""

    def __init__(self, cwd: Path | None = None, home_dir: Path | None = None) -> None:
        self.cwd = (cwd or Path.cwd()).resolve()
        self.home_dir = (home_dir or LK_HOME).resolve()
        self.home_dir.mkdir(parents=True, exist_ok=True)
        self.global_mem = self.home_dir / "MEMORY.md"
        self.user_mem = self.home_dir / "USER.md"
        self.project_mem = self.cwd / ".localkoder" / "MEMORY.md"

    def read_all(self) -> dict[str, str]:
        return {
            "global": self.global_mem.read_text(encoding="utf-8", errors="replace").strip() if self.global_mem.is_file() else "",
            "user": self.user_mem.read_text(encoding="utf-8", errors="replace").strip() if self.user_mem.is_file() else "",
            "project": self.project_mem.read_text(encoding="utf-8", errors="replace").strip() if self.project_mem.is_file() else "",
        }

    def save_fact(self, fact: str, scope: str = "project", category: str = "general") -> dict[str, Any]:
        clean = (fact or "").strip()
        if not clean:
            return {"ok": False, "error": "Empty fact"}
        target = self.project_mem if scope == "project" else (self.user_mem if scope == "user" else self.global_mem)
        target.parent.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d")
        line = f"- [{stamp}] ({category}) {clean}\n"
        existing = target.read_text(encoding="utf-8", errors="replace") if target.is_file() else ""
        if clean.lower() in existing.lower():
            return {"ok": True, "deduped": True, "path": str(target)}
        with target.open("a", encoding="utf-8") as f:
            if not existing:
                f.write(f"# LocalKoder {scope.title()} Memory\n\n")
            f.write(line)
        return {"ok": True, "path": str(target), "scope": scope, "saved": clean}

    def search(self, query: str) -> list[dict[str, str]]:
        toks = [t for t in (query or "").lower().split() if t]
        hits: list[dict[str, str]] = []
        for scope, txt in self.read_all().items():
            for ln in txt.splitlines():
                s = ln.strip()
                if not s or s.startswith("#"):
                    continue
                if not toks or all(t in s.lower() for t in toks):
                    hits.append({"scope": scope, "entry": s})
        return hits[:30]

    def build_prompt_block(self, max_chars: int = 1800) -> str:
        """Compact bounded memory snippet injected into the system prompt."""
        data = self.read_all()
        parts: list[str] = []
        for label, key in (("User Profile", "user"), ("Global Memory", "global"), ("Project Memory", "project")):
            txt = data.get(key) or ""
            if txt:
                parts.append(f"[{label}]\n{txt[-600:]}")
        if not parts:
            return ""
        joined = "\n\n".join(parts)
        return joined[:max_chars]


# ---------------------------------------------------------------------------
# 2. Automatic Provider/Model Fallback Chain (Hermes-style)
# ---------------------------------------------------------------------------

class FallbackStore:
    """Persists ordered fallback targets (e.g. `local -> modal -> openrouter/anthropic/claude-sonnet-4`)."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or FALLBACKS_FILE

    def load(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
            return d if isinstance(d, list) else []
        except Exception:
            return []

    def save(self, chain: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(chain, indent=2), encoding="utf-8")

    def add(self, spec_str: str) -> list[dict[str, Any]]:
        from localcoder.engine.catalog import parse_model_spec

        sp = parse_model_spec(spec_str)
        chain = self.load()
        entry = {"spec": spec_str, "provider": sp.provider, "model": sp.model, "quant": sp.quant or "", "api_base": sp.api_base or ""}
        if not any(c.get("spec") == spec_str for c in chain):
            chain.append(entry)
            self.save(chain)
        return chain

    def clear(self) -> None:
        self.save([])


# ---------------------------------------------------------------------------
# 3. File Checkpoints & Instant Undo/Revert (OpenCode + Hermes --checkpoints)
# ---------------------------------------------------------------------------

class CheckpointManager:
    """Records lightweight before-edit file snapshots inside `<cwd>/.localkoder/checkpoints/` for 1-click undo."""

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd.resolve()
        self.cp_dir = self.cwd / ".localkoder" / "checkpoints"
        self.index_file = self.cp_dir / "index.json"

    def _load_index(self) -> list[dict[str, Any]]:
        if not self.index_file.is_file():
            return []
        try:
            d = json.loads(self.index_file.read_text(encoding="utf-8"))
            return d if isinstance(d, list) else []
        except Exception:
            return []

    def _save_index(self, items: list[dict[str, Any]]) -> None:
        self.cp_dir.mkdir(parents=True, exist_ok=True)
        self.index_file.write_text(json.dumps(items[-60:], indent=2), encoding="utf-8")

    def snapshot_before_write(self, target_path: Path, tool: str = "write_file") -> str:
        rel = str(target_path.resolve().relative_to(self.cwd))
        cp_id = f"cp_{int(time.time()*1000)}_{uuid.uuid4().hex[:5]}"
        self.cp_dir.mkdir(parents=True, exist_ok=True)
        existed = target_path.is_file()
        snap_file = self.cp_dir / f"{cp_id}.bak"
        if existed:
            snap_file.write_bytes(target_path.read_bytes())
        items = self._load_index()
        items.append({
            "id": cp_id,
            "path": rel,
            "existed": existed,
            "tool": tool,
            "ts": int(time.time()),
        })
        self._save_index(items)
        return cp_id

    def list_checkpoints(self, limit: int = 20) -> list[dict[str, Any]]:
        return list(reversed(self._load_index()))[:limit]

    def revert(self, cp_id: str | None = None) -> dict[str, Any]:
        items = self._load_index()
        if not items:
            return {"ok": False, "error": "No checkpoints available to undo."}
        idx = len(items) - 1
        if cp_id:
            found = next((i for i, it in enumerate(items) if it["id"] == cp_id), None)
            if found is None:
                return {"ok": False, "error": f"Checkpoint not found: {cp_id}"}
            idx = found
        rec = items.pop(idx)
        target = (self.cwd / rec["path"]).resolve()
        if self.cwd not in target.parents and target != self.cwd:
            return {"ok": False, "error": "Unsafe checkpoint path"}
        snap_file = self.cp_dir / f"{rec['id']}.bak"
        if rec.get("existed"):
            if not snap_file.is_file():
                return {"ok": False, "error": "Snapshot backup file missing"}
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(snap_file.read_bytes())
            snap_file.unlink(missing_ok=True)
            action = f"Restored {rec['path']}"
        else:
            target.unlink(missing_ok=True)
            action = f"Removed newly created {rec['path']}"
        self._save_index(items)
        return {"ok": True, "id": rec["id"], "path": rec["path"], "action": action}


# ---------------------------------------------------------------------------
# 4. Cron / Scheduled Autonomous Tasks + Emergency Pause (Hermes-style)
# ---------------------------------------------------------------------------

class CronStore:
    """Stores recurring/one-shot scheduled prompts in `~/.localkoder/cron.json` with pause/resume guard."""

    def __init__(self, path: Path | None = None, pause_file: Path | None = None) -> None:
        self.path = path or CRON_FILE
        self.pause_file = pause_file or PAUSE_FLAG_FILE

    def is_paused(self) -> bool:
        return self.pause_file.is_file()

    def pause(self) -> None:
        self.pause_file.parent.mkdir(parents=True, exist_ok=True)
        self.pause_file.write_text(f"paused_at={int(time.time())}\n", encoding="utf-8")

    def resume(self) -> None:
        self.pause_file.unlink(missing_ok=True)

    def list_jobs(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
            return d if isinstance(d, list) else []
        except Exception:
            return []

    def _save(self, jobs: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(jobs, indent=2), encoding="utf-8")

    def add(self, schedule: str, prompt: str, *, model: str = "", cwd: str = "") -> dict[str, Any]:
        jobs = self.list_jobs()
        job = {
            "id": f"cron_{uuid.uuid4().hex[:6]}",
            "schedule": schedule.strip(),
            "prompt": prompt.strip(),
            "model": model,
            "cwd": cwd or str(Path.cwd()),
            "enabled": True,
            "created_at": int(time.time()),
        }
        jobs.append(job)
        self._save(jobs)
        return job

    def remove(self, job_id: str) -> bool:
        jobs = self.list_jobs()
        new_jobs = [j for j in jobs if j.get("id") != job_id]
        if len(new_jobs) == len(jobs):
            return False
        self._save(new_jobs)
        return True


# ---------------------------------------------------------------------------
# 5. Progressive-Disclosure SKILL.md Catalog (0 startup tokens!)
# ---------------------------------------------------------------------------

BUILTIN_SKILLS: dict[str, dict[str, str]] = {
    "gemma4-local": {
        "name": "gemma4-local",
        "description": "Best practices for running Google Gemma 4 (26B-A4B QAT, 12B QAT + Native Audio, E4B/E2B) locally on Apple Silicon.",
        "body": (
            "# Gemma 4 Local Playbook\n"
            "- On 24 GB Macs, prefer `unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL` (13.3G + 1.1G vision, 100% RAM) "
            "or `unsloth/gemma-4-12B-it-qat-GGUF:UD-Q4_K_XL` (6.3G + native audio).\n"
            "- Always launch with `-ngl 99 -fa on -ctk q4_0 -ctv q4_0 --cache-reuse 256 --jinja` and P-core count `-t <perf_cores>`.\n"
            "- One-shot command: `lk run gemma4-26b --web`.\n"
        ),
    },
    "medgemma2-clinical": {
        "name": "medgemma2-clinical",
        "description": "Privacy-first offline workflow for MedGemma 2 (radiology/derm/lab scanner imagery + audio + clinical score calculators).",
        "body": (
            "# MedGemma 2 Air-Gapped Research Playbook\n"
            "- Launch air-gapped: `lk run medgemma2-26b --web --sandbox offline` (or `medgemma2-e4b` on 8-16GB laptops).\n"
            "- Always compute numeric clinical scores deterministically via `clinical_score_calc` (CKD-EPI eGFR, BMI, CURB-65, CHA2DS2-VASc).\n"
            "- Structure responses with: (1) Image/Lab Observations table, (2) Calculated Scores, (3) Differential Considerations, (4) HAI-DEF non-clinical research disclaimer.\n"
        ),
    },
    "openlocal-media-studio": {
        "name": "openlocal-media-studio",
        "description": "Generate and edit local images (FLUX.2-Klein, Qwen-Image-Edit, MiniMax-H3), music, SFX, and video (LTX-2, Wan2.2) + ffmpeg stitching.",
        "body": (
            "# OpenLocalVideos Media Studio Playbook\n"
            "- Use `generate_media` for safe GPU-swapping local generation (never overlap two heavy diffusion runs).\n"
            "- Use `edit_image` to refine existing visuals with `Qwen-Image-Edit`.\n"
            "- Use `media_edit_ffmpeg` (`concat`, `mux_audio`, `trim`, `image_to_video`) to assemble final MP4 videos with soundtracks.\n"
        ),
    },
    "web-artifact-builder": {
        "name": "web-artifact-builder",
        "description": "Build crisp, self-contained HTML/CSS/JS/Three.js interactive apps with instant sandboxed live preview and zero broken dependencies.",
        "body": (
            "# Self-Contained Web Artifact Playbook\n"
            "- Write clean single-file HTML (or workspace modules) with dark modern styling and responsive layout.\n"
            "- Verify JS syntax via `node --check` or browser preview before finishing.\n"
            "- Prefer deterministic local assets over unverified external CDN links.\n"
        ),
    },
    "lovable-web-builder": {
        "name": "lovable-web-builder",
        "description": "Build professional Lovable-grade multi-file websites, SaaS landing pages, and full-stack local apps with live /preview/ auto-refresh and 1-swap local AI images/video/music/SFX/voice.",
        "body": (
            "# Lovable-Grade Offline Multi-Modal Website Playbook\n"
            "1. **Placeholder-First Architecture (LLM stays hot)**: Write `index.html` and `app.js` FIRST.\n"
            "   - Always link `<link rel=\"stylesheet\" href=\"/preview/_lk/pro.css\">` AND override `:root` HSL tokens (`--bg`, `--surface`, `--accent`, `--accent-2`) to fit the brand.\n"
            "   - Also include minimal inline fallback styles for `body`, `.lk-nav`, and `.btn`/`.btn-accent`/`.btn-ghost` so the page looks sharp even if opened standalone.\n"
            "   - Hero: full-bleed `<video class=\"lk-hero-media\" autoplay loop muted playsinline poster=\"media/hero.png\"><source src=\"media/hero.mp4\" type=\"video/mp4\"></video>` with gradient scrim, headline, and primary/secondary CTA buttons.\n"
            "   - Sections: animated stats/metrics strip (`IntersectionObserver`), 3-card Bento visual grid (`media/*.png`), interactive modal/calculator (`app.js`), and a subtle footer badge (`Built 100% locally for $0.00`).\n"
            "   - Audio & Voice (whenever music, voice/narration, or sound effects are requested or elevate the site): include a sleek fixed bottom-right glass audio dock (`.lk-audio-dock`) with glowing pill toggles + animated equalizer bars for Music (`media/bgm.wav`, looping, volume `0.75`) and Voice Guide (`media/voice_guide.wav`, volume `0.95`, auto-resets on `ended`), plus crisp UI tap SFX (`media/sfx_tap.wav`, volume `0.65`) on buttons/cards and a confirmation chime (`media/sfx_reveal.wav`, volume `0.75`) on modal confirm.\n"
            "2. **Instant 0-VRAM Voice**: If a voice guide or narration is needed, call `generate_voice(text=..., filename=\"media/voice_guide.wav\")` (runs offline in <1s with 0 GPU swap!).\n"
            "3. **ONE Single-Swap Media Batch**: Call `generate_media(style_prefix=..., items=[...])` ONCE to generate ALL images (`klein-4b`), chain `source_image` from the hero PNG into the looping hero MP4 (`ltx-2.5-22b`), ambient looping music (`kind=\"music\"`, `model=\"sa3-sm-music\"`, `seconds=18`), and UI SFX (`kind=\"sfx\"`, `model=\"sa3-sm-sfx\"`, `seconds=2`) in ONE single GPU swap!\n"
            "4. **Verify**: Run `node --check app.js` after editing JS. `lk web` auto-refreshes Split Preview.\n"
        ),
    },
    "wordpress-playground": {
        "name": "wordpress-playground",
        "description": "Migrate or build a real standalone WordPress Full-Site Editing (FSE) Block Theme locally in ~3 seconds with zero MySQL/Docker via @wp-playground/cli.",
        "body": (
            "# Live Local WordPress FSE Block Theme Playbook (Zero MySQL / Zero Docker)\n"
            "When migrating an existing workspace website (`index.html`, `app.js`, `media/*`) or building a new live WordPress site:\n"
            "1. **Copy all media assets** into `wp-theme/assets/` (`mkdir -p wp-theme/templates wp-theme/assets && cp media/* wp-theme/assets/`).\n"
            "2. **Write a 100% standalone FSE block theme** in `wp-theme/` (choose a clean lowercase slug like `abyssal-blue`):\n"
            "   - `wp-theme/style.css`: valid WordPress header (`/* Theme Name: ...\\nAuthor: LocalKoder\\nVersion: 1.0.0 */`), full base reset (`*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}`), WordPress FSE wrapper reset (`body,.wp-site-blocks{margin:0!important;padding:0!important;max-width:none!important}`), sticky nav + admin-bar offset (`body.admin-bar .lk-nav{top:32px}` so the real WordPress top admin bar sits cleanly above the navbar), standalone `.lk-nav` / `.lk-brand` / `.lk-nav-links` / `.btn` / `.btn-accent` / `.btn-ghost` / `.btn-lg` styles (do NOT rely on `/preview/_lk/pro.css` inside WordPress!), plus all custom site CSS.\n"
            "   - `wp-theme/theme.json`: valid FSE v3 JSON (`version: 3`, `appearanceTools: true`, brand color palette).\n"
            "   - `wp-theme/functions.php`: enqueue `get_stylesheet_uri()` (`<slug>-style`) and `get_theme_file_uri('assets/app.js')` (`<slug>-app`, loaded in footer `true`), localize `LK_THEME` via `wp_localize_script('<slug>-app', 'LK_THEME', ['assetsUrl' => get_theme_file_uri('assets')])`, and call `add_theme_support('title-tag')`.\n"
            "   - `wp-theme/assets/app.js`: preserve ALL interactive JS (booking modal, live calculator, counters, audio dock, SFX), resolving audio paths from `(window.LK_THEME && window.LK_THEME.assetsUrl || '/wp-content/themes/<slug>/assets') + '/<file>'`.\n"
            "   - `wp-theme/templates/front-page.html` AND identical `wp-theme/templates/index.html`: wrap the complete page body markup inside `<!-- wp:html --> ... <!-- /wp:html -->` with every image/video `src` and `poster` pointing to `/wp-content/themes/<slug>/assets/<file>`.\n"
            "3. **Boot Real Live WordPress**: Call `start_preview_server(kind=\"wordpress\", theme_dir=\"wp-theme\", theme_slug=\"<slug>\")` so real WordPress Playground streams directly into the Split Live Preview pane!\n"
        ),
    },
}


class SkillCatalog:
    """Discovers SKILL.md files from workspace `.agents/skills`, `~/.localkoder/skills`, and built-ins."""

    def __init__(self, cwd: Path | None = None, home_dir: Path | None = None) -> None:
        self.cwd = (cwd or Path.cwd()).resolve()
        self.home_dir = (home_dir or LK_HOME).resolve()

    def list_skills(self) -> list[dict[str, str]]:
        found: dict[str, dict[str, str]] = {}
        for k, v in BUILTIN_SKILLS.items():
            found[k] = {"name": v["name"], "description": v["description"], "source": "builtin"}
        for root in (
            self.home_dir / "skills",
            LEGACY_HOME / "skills",
            self.cwd / ".localkoder" / "skills",
            self.cwd / ".agents" / "skills",
        ):
            if not root.is_dir():
                continue
            for smd in sorted(root.glob("*/SKILL.md")):
                txt = smd.read_text(encoding="utf-8", errors="replace")
                name = smd.parent.name
                desc = ""
                m_n = re.search(r"^name:\s*(.+)$", txt, re.MULTILINE)
                m_d = re.search(r"^description:\s*(.+)$", txt, re.MULTILINE)
                if m_n:
                    name = m_n.group(1).strip().strip("\"'")
                if m_d:
                    desc = m_d.group(1).strip().strip("\"'")
                found[name] = {"name": name, "description": desc or f"Skill at {smd}", "source": str(smd)}
        return sorted(found.values(), key=lambda x: x["name"])

    def load_skill(self, name: str) -> dict[str, Any]:
        want = (name or "").strip().lower()
        for sk in self.list_skills():
            if sk["name"].lower() == want:
                if sk["source"] == "builtin":
                    return {"ok": True, "name": sk["name"], "content": BUILTIN_SKILLS[sk["name"]]["body"]}
                p = Path(sk["source"])
                return {"ok": True, "name": sk["name"], "content": p.read_text(encoding="utf-8", errors="replace")[:12000]}
        return {"ok": False, "error": f"Skill not found: {name}"}


# ---------------------------------------------------------------------------
# 6. Workspace `@file` Resolver (OpenCode-style) & Scoped Subagent Runner
# ---------------------------------------------------------------------------

def list_workspace_files_for_at(cwd: Path, query: str = "", limit: int = 16) -> list[str]:
    """Fast workspace file matcher for OpenCode-style `@path/to/file` autocomplete."""
    root = cwd.resolve()
    q = (query or "").strip().lower()
    out: list[str] = []
    skip = {".git", "node_modules", "__pycache__", ".venv", ".pytest_cache", "dist", ".localkoder"}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in sorted(dirnames) if d not in skip and not d.startswith(".")]
        for fn in sorted(filenames):
            if fn.startswith("."):
                continue
            full = Path(dirpath) / fn
            try:
                rel = str(full.relative_to(root))
            except ValueError:
                continue
            if not q or q in rel.lower():
                out.append(rel)
                if len(out) >= limit:
                    return out
    return out


def expand_at_file_mentions(cwd: Path, text: str, max_file_chars: int = 6000) -> tuple[str, list[str]]:
    """Expand `@relative/path` mentions in a user prompt into attached code blocks cleanly."""
    root = cwd.resolve()
    attached: list[str] = []
    blocks: list[str] = []
    for m in re.finditer(r"(?:^|\s)@([A-Za-z0-9_./-]+\.[A-Za-z0-9_-]+)", text or ""):
        rel = m.group(1)
        cand = (root / rel).resolve()
        if root in cand.parents and cand.is_file() and rel not in attached:
            try:
                raw = cand.read_text(encoding="utf-8", errors="replace")[:max_file_chars]
            except Exception:
                continue
            attached.append(rel)
            blocks.append(f"<attached_file path=\"{rel}\">\n{raw}\n</attached_file>")
    if not blocks:
        return text, []
    return "\n\n".join(blocks) + "\n\n" + text, attached


def run_scoped_subagent(
    api_base: str,
    api_key: str,
    model: str,
    role: str,
    task: str,
    context: str = "",
    timeout: float = 90.0,
) -> dict[str, Any]:
    """Execute a focused single-shot subagent call (Hermes delegate / MoA style) on any OpenAI endpoint."""
    if not api_base:
        return {"ok": False, "error": "No active endpoint for subagent"}
    sys_msg = (
        f"You are a focused LocalKoder subagent acting as: {role}. "
        "Return a concise, actionable, high-precision answer for the coordinator agent."
    )
    user_msg = f"{context}\n\nTask:\n{task}".strip() if context else task
    payload = json.dumps({
        "model": model or "local",
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.3,
        "stream": False,
    }).encode("utf-8")
    hdrs = {"Content-Type": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(f"{api_base.rstrip('/')}/chat/completions", data=payload, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read().decode("utf-8", errors="replace"))
        content = (((d.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
        return {"ok": True, "role": role, "model": model, "output": content}
    except Exception as e:
        return {"ok": False, "role": role, "error": str(e)}
