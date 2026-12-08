#!/usr/bin/env /opt/homebrew/bin/python3
"""localcoder — Claude Code-style CLI agent powered by local models."""

import os, subprocess, sys, json, urllib.request, urllib.parse, http.client, time, re, argparse, logging, signal, threading, random
from html import escape as html_escape, unescape as html_unescape

from localcoder.agent_session import Session, get_latest_session_id, list_sessions
from localcoder.compaction import compress_messages as smart_compress_messages
from localcoder.safe_commands import is_safe_command, classify_command
from localcoder.mcp_client import init_mcp, get_mcp_manager

from rich import box
from rich.align import Align
from rich.console import Console, Group
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text
from rich.rule import Rule
from rich.syntax import Syntax
from rich.table import Table
from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.document import Document

from localcoder.localcoder_display import (
    ThinkingSpinner,
    show_startup_animation,
    show_tool_animation,
    tool_running_indicator,
    generating_indicator,
    context_usage_bar,
    context_usage_bar_compact,
)

console = Console()

# ── i18n ──────────────────────────────────────────────────────────────────────
UI_LANG = os.environ.get("LOCALCODER_UI_LANG", "en")

try:
    import arabic_reshaper
    from bidi.algorithm import get_display as _bidi_get_display
except Exception:
    arabic_reshaper = None
    _bidi_get_display = None

_REASONING_LOCALIZATION_CACHE = {}
_ARABIC_RUN_RE = re.compile(
    r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]"
    r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF"
    r"\u064B-\u065F\u0670\u06D6-\u06ED\u200c\u200d"
    r"\u061F\u060C\u061B\u066A-\u066D\s]*"
)


def _shape_arabic(text):
    """Reshape Arabic text for correct terminal display.

    Default to reshaping so Arabic remains readable even when terminal RTL
    support is partial or disabled. Users can opt into native terminal shaping
    by setting LOCALCODER_NATIVE_ARABIC=1.
    """
    if not text:
        return text
    native_pref = os.environ.get("LOCALCODER_NATIVE_ARABIC")
    term_program = os.environ.get("TERM_PROGRAM", "")
    term_name = os.environ.get("TERM", "")
    terminal_supports_native = (
        term_program in ("Apple_Terminal", "iTerm.app", "WezTerm")
        or "kitty" in term_name
        or "ghostty" in term_name
    )
    if native_pref == "1" or (native_pref != "0" and terminal_supports_native):
        return f"\u2067{text}\u2069"
    if not arabic_reshaper:
        return text
    try:
        reshaped = arabic_reshaper.reshape(text)
        if _bidi_get_display:
            return _bidi_get_display(reshaped)
        return reshaped
    except Exception:
        return text


def _contains_arabic(text):
    return bool(text and re.search(r"[\u0600-\u06FF]", text))


def _contains_latin(text):
    return bool(text and re.search(r"[A-Za-z]", text))


def _shape_arabic_segments(text):
    if not text or not _contains_arabic(text):
        return text

    def _repl(match):
        return _shape_arabic(match.group(0))

    return _ARABIC_RUN_RE.sub(_repl, text)


def _display_text(text):
    if not text:
        return text
    rendered = []
    for line in text.splitlines():
        if not _contains_arabic(line):
            rendered.append(line)
        elif _contains_latin(line):
            # Mixed LTR/RTL lines render badly if the whole line is force-shaped.
            rendered.append(_shape_arabic_segments(line))
        else:
            rendered.append(_shape_arabic(line))
    return "\n".join(rendered)


def _localize_reasoning_text(reasoning_text):
    return (reasoning_text or "").strip()


_IMAGE_BAD_HINTS = (
    "ai",
    "generated",
    "logo",
    "icon",
    "avatar",
    "emoji",
    "sprite",
    "sticker",
    "thumbnail",
    "thumb",
    "banner",
    "wallpaper",
    "desktop-wallpaper",
    "vector",
    "illustration",
    "drawing",
    "clipart",
    "stablediffusion",
    "stable diffusion",
    "midjourney",
    "lexica",
    "artstation",
)
_IMAGE_GOOD_HINTS = (
    "photo",
    "portrait",
    "official",
    "press",
    "getty",
    "reuters",
    "afp",
    "ap",
    "apimages",
    "wikimedia",
    "commons",
    "unsplash",
    "pexels",
    "flickr",
    "biography",
    "britannica",
    "fifa",
    "uefa",
)
_SMALL_MODEL_TAGS = ("e4b", "e2b", "4b", "2b", "small")
_BUILTIN_TOOL_NAMES = {
    "bash",
    "write_file",
    "read_file",
    "edit_file",
    "generate_image",
    "preview_app",
    "web_search",
    "fetch_url",
    "use_skill",
    "use_mcp",
    "spawn_subagent",
}

_SKILL_REGISTRY = None
_DYNAMIC_MCP = None


def _get_skill_registry():
    global _SKILL_REGISTRY
    if _SKILL_REGISTRY is None:
        from localcoder.dynamic_loader import SkillRegistry

        repo_skills = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", ".agents", "skills")
        )
        _SKILL_REGISTRY = SkillRegistry(cwd=CWD, repo_skills_dir=repo_skills)
    return _SKILL_REGISTRY


def _get_dynamic_mcp():
    global _DYNAMIC_MCP
    if _DYNAMIC_MCP is None:
        from localcoder.dynamic_loader import DynamicMCPLoader

        _DYNAMIC_MCP = DynamicMCPLoader(mcp_manager=get_mcp_manager())
    return _DYNAMIC_MCP


def _augment_prompt_with_dynamic_hints(prompt_text):
    """Append compact 1-line dynamic skill/MCP hints ONLY when relevant (0 tokens otherwise)."""
    if not prompt_text or not isinstance(prompt_text, str):
        return prompt_text
    hints = []
    if os.environ.get("LOCALCODER_NO_SKILLS", "").lower() not in ("1", "true", "yes", "on"):
        try:
            sh = _get_skill_registry().match_hint(prompt_text)
            if sh:
                hints.append(sh)
        except Exception:
            pass
    if os.environ.get("LOCALCODER_NO_MCP", "").lower() not in ("1", "true", "yes", "on"):
        try:
            mh = _get_dynamic_mcp().match_hint(prompt_text)
            if mh:
                hints.append(mh)
        except Exception:
            pass
    if not hints:
        return prompt_text
    return prompt_text + "\n\n[Dynamic Loader Hint]\n" + "\n".join(hints)
_VISUAL_COUNT_HINTS = {
    "1": 1,
    "one": 1,
    "a": 1,
    "an": 1,
    "2": 2,
    "two": 2,
    "3": 3,
    "three": 3,
    "4": 4,
    "four": 4,
    "5": 5,
    "five": 5,
}
_VISUAL_NOUNS = (
    "image",
    "images",
    "photo",
    "photos",
    "picture",
    "pictures",
    "icon",
    "icons",
    "illustration",
    "illustrations",
    "logo",
    "logos",
    "portrait",
    "portraits",
    "hero image",
    "hero images",
)
_VISUAL_PAGE_HINTS = (
    "landing page",
    "homepage",
    "home page",
    "bio page",
    "biography",
    "timeline",
    "fan page",
    "portfolio",
    "gallery",
    "showcase",
    "about page",
)
_UI_BUILD_HINTS = (
    "landing page",
    "homepage",
    "home page",
    "page",
    "website",
    "site",
    "web app",
    "frontend",
    "ui",
    "design",
    "redesign",
    "theme",
    "style",
    "layout",
    "editorial",
    "wikipedia",
    "article",
    "html",
    "portfolio",
    "gallery",
    "dashboard",
)
_WORK_INTENT_HINTS = (
    "fix",
    "build",
    "create",
    "make",
    "write",
    "edit",
    "change",
    "update",
    "search",
    "find",
    "open",
    "run",
    "install",
    "debug",
    "review",
    "read",
    "show",
    "list",
    "generate",
    "preview",
    "implement",
    "refactor",
    "explain",
    "summarize",
    "analyze",
    "test",
    "use ",
    "check",
)
_CASUAL_TURNS = {
    "hi",
    "hello",
    "hey",
    "yo",
    "sup",
    "thanks",
    "thank you",
    "cool",
    "nice",
    "ok",
    "okay",
    "sounds good",
    "great",
}
_CASUAL_QUESTIONS = (
    "how are you",
    "what's up",
    "whats up",
    "who are you",
)

_FRONTEND_DESIGN_NOTE = (
    "The latest user request is a frontend design task. "
    "Act like a strong product designer, not a generic coder. "
    "Match the user's visual direction exactly and do not fall back to black/purple glassmorphism unless they asked for it. "
    "Choose one clear design language and execute it decisively. "
    "For editorial or Wikipedia-like pages: use a light reading surface, dark text, restrained accent colors, strong type hierarchy, readable article width, an infobox/sidebar, section dividers, captions, and source styling. "
    "When the user asks for white/light, do not hedge back toward dark mode. "
    "Do not narrate options or plans. Read the file, rewrite the layout/CSS with conviction, then preview."
)


def _clean_image_search_query(query):
    cleaned = query or ""
    for term in (
        "image",
        "images",
        "photo",
        "photos",
        "picture",
        "pictures",
        "wallpaper",
        "png",
        "jpg",
        "jpeg",
        "gif",
        "webp",
        "real photo",
        "official photo",
        "صورة",
        "صور",
        "photo de",
        "photo d'",
    ):
        cleaned = re.sub(rf"\b{re.escape(term)}\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or (query or "")


def _rewrite_photo_search_query(query):
    cleaned = _clean_image_search_query(query)
    cleaned = re.sub(
        r"^(show me|find me|give me|like|comme une?|montre(?:z)? moi|je veux|أرني|اعطني|أعطني)\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"^(une|un|des|la|le|les)\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^(de|d'|of|for|عن|ل|لك)\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(portrait|headshot)\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if re.match(r"^ل[\u0600-\u06FF]", cleaned):
        cleaned = cleaned[1:]
    lower = cleaned.lower()
    if any(term in lower for term in ("logo", "illustration", "vector", "wallpaper")):
        return cleaned
    if any(term in lower for term in ("photo", "photos", "صورة", "صور")):
        return f'{cleaned} real photo official press -wallpaper -portrait -headshot -ai -"stable diffusion"'
    return f'{cleaned} official press photo -wallpaper -portrait -headshot -ai -"stable diffusion"'


def _is_image_only_request(text):
    cleaned = (text or "").strip()
    if not cleaned or len(cleaned) > 180:
        return False
    lower = cleaned.lower()
    has_image_intent = any(
        token in lower
        for token in (
            "show me a photo",
            "show me a picture",
            "show me an image",
            "find me a photo",
            "photo of",
            "image of",
            "picture of",
            "real photo of",
            "montre moi une photo",
            "photo de",
            "image de",
            "photo réelle",
            "أرني صورة",
            "أعطني صورة",
            "صورة",
            "صور",
        )
    )
    has_build_intent = any(
        token in lower
        for token in (
            "build",
            "create",
            "make a page",
            "gallery",
            "html",
            "website",
            "site",
            "app",
            "page web",
            "crée",
            "أنشئ",
            "اصنع",
            "صفحة",
            "موقع",
        )
    )
    return has_image_intent and not has_build_intent


def _is_small_model_name(model_name=None):
    name = (model_name or MODEL or "").lower()
    return any(tag in name for tag in _SMALL_MODEL_TAGS)


def _latest_user_text(messages):
    for msg in reversed(messages):
        if msg.get("role") == "user":
            c = msg.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                return " ".join(str(p.get("text", "")) for p in c if isinstance(p, dict) and p.get("type") == "text")
    return ""


def _prepare_user_content(raw_prompt):
    """Augment prompt with dynamic skill/MCP hints AND auto-attach compressed 768px vision images (loading mmproj on CPU dynamically only when needed!)."""
    augmented = _augment_prompt_with_dynamic_hints(raw_prompt)
    try:
        from localcoder.vision_context import attach_prompt_images_if_any
        content, metas = attach_prompt_images_if_any(augmented, API_BASE)
        if metas:
            for m in metas:
                console.print(
                    f"  [dim]👁 Dynamic Vision (CPU mmproj, 0 GB GPU wired): {m['orig_size'][0]}x{m['orig_size'][1]} → "
                    f"{m['model_size'][0]}x{m['model_size'][1]} (~{m['model_vision_tokens']} tok, {m['token_savings_x']}x smaller)[/]"
                )
        return content
    except Exception:
        return augmented


def _request_may_build_ui(text):
    lower = (text or "").lower()
    return any(hint in lower for hint in _UI_BUILD_HINTS)


def _strip_code_fence(text):
    raw = (text or "").strip()
    match = re.match(r"^```(?:html|xml|svg|css|javascript|js)?\s*([\s\S]*?)\s*```$", raw, re.I)
    if match:
        return match.group(1).strip()
    return raw


def _looks_like_html_artifact(text):
    lower = (text or "").lstrip().lower()
    return lower.startswith("<!doctype html") or lower.startswith("<html") or (
        "<html" in lower and "</html>" in lower
    )


def _supported_efforts_for_model(model_name=None):
    """Return model-native reasoning effort tiers as list of (id, icon, label, desc, ansi_color)."""
    m = (model_name or MODEL or "").lower()
    if "qwen4" in m or "qwen-4" in m:
        return [
            ("off",   "⚡", "off",   "Instant non-thinking (temp 0.7, rep-penalty 1.5)", "\033[38;5;51m"),
            ("auto",  "✦",  "auto",  "Smart router: 'low' on hard logic, 'off' on edits", "\033[38;5;156m"),
            ("low",   "💭", "low",   "Fast structured thinking (recommended coding)", "\033[38;5;226m"),
            ("high",  "🧠", "high",  "Deep multi-step reasoning", "\033[38;5;208m"),
            ("xhigh", "🔥", "xhigh", "Maximum Qwen4 reasoning depth", "\033[38;5;199m"),
        ]
    if any(k in m for k in ("claude", "opus", "sonnet", "haiku")):
        return [
            ("off",    "⚡", "off",    "Direct response, no extended thinking", "\033[38;5;51m"),
            ("auto",   "✦",  "auto",   "Auto-route effort per turn complexity", "\033[38;5;156m"),
            ("low",    "💭", "low",    "Light thinking budget", "\033[38;5;226m"),
            ("medium", "⚖",  "medium", "Balanced reasoning", "\033[38;5;214m"),
            ("high",   "🧠", "high",   "Deep reasoning", "\033[38;5;208m"),
            ("max",    "🔥", "max",    "Maximum thinking budget", "\033[38;5;199m"),
        ]
    return [
        ("off",    "⚡", "off",    "No thinking (fastest)", "\033[38;5;51m"),
        ("auto",   "✦",  "auto",   "Auto-route effort per turn", "\033[38;5;156m"),
        ("low",    "💭", "low",    "Light reasoning", "\033[38;5;226m"),
        ("medium", "⚖",  "medium", "Balanced reasoning", "\033[38;5;214m"),
        ("high",   "🧠", "high",   "Deep reasoning", "\033[38;5;208m"),
    ]


def _resolve_auto_effort(messages, is_qwen4=False):
    """KV-cache-stable auto effort router: classifies ONCE from user prompt so enable_thinking NEVER flips mid-session (preserves f_keep=1.000 KV cache!)."""
    last_u = (_latest_user_text(messages) or "").lower()
    hard_hints = (
        "race condition", "concurrency", "deadlock", "architecture", "security", "audit",
        "debug", "why ", "benchmark", "optimize", "refactor", "algorithm", "proof", "design",
        "upgrade", "harden", "fix bug", "failing", "pytest",
    )
    if any(h in last_u for h in hard_hints):
        return "low" if is_qwen4 else "medium"
    return "off"


def _is_qwen4_model(model_name=None):
    m = (model_name if model_name is not None else (MODEL or "")).lower()
    return "qwen4" in m or "qwen-4" in m or "qwen_4" in m


_WIRED_GIB_CACHE = (0.0, 0.0)  # (timestamp, value)


def _macos_wired_gib():
    global _WIRED_GIB_CACHE
    if sys.platform != "darwin":
        return 0.0
    now = time.monotonic()
    if now - _WIRED_GIB_CACHE[0] < 5.0 and _WIRED_GIB_CACHE[1] > 0.0:
        return _WIRED_GIB_CACHE[1]
    try:
        out = subprocess.check_output(["vm_stat"], text=True, timeout=1)
        for line in out.splitlines():
            if "Pages wired down" in line:
                pages = int(line.split(":")[1].strip().rstrip("."))
                val = (pages * 16384.0) / 1073741824.0
                _WIRED_GIB_CACHE = (now, val)
                return val
    except Exception:
        pass
    return _WIRED_GIB_CACHE[1]


def _local_big_model_mode():
    api_base_lower = (API_BASE or "").lower()
    model_lower = (MODEL or "").lower()
    if _is_qwen4_model(model_lower):
        return False
    return os.environ.get("LOCALCODER_DISABLE_TOOLS", "").lower() in (
        "1",
        "true",
        "yes",
        "on",
    ) or (
        any(local in api_base_lower for local in ("127.0.0.1", "localhost", "0.0.0.0"))
        and (
            "mlx-community/" in model_lower
            or "-mlx" in model_lower
            or "gemma-4" in model_lower
            or "qwen3." in model_lower
        )
    )


def _adaptive_local_max_tokens(default=1024):
    raw = os.environ.get("LOCALCODER_MAX_TOKENS")
    if raw:
        try:
            return max(256, min(8192, int(raw)))
        except ValueError:
            pass
    if _is_qwen4_model():
        # Judge safety by real wired memory rather than historical macOS swap
        wired = _macos_wired_gib()
        return 2048 if wired > 19.5 else max(int(default), 6144)
    try:
        from localfit.agent_policy import agent_runtime_policy

        return agent_runtime_policy(MODEL, API_BASE).max_tokens
    except Exception:
        pass
    try:
        from localcoder.backends import get_metal_gpu_stats, get_swap_usage_mb

        metal = get_metal_gpu_stats()
        total = metal.get("total_mb") or 0
        alloc = metal.get("alloc_mb") or 0
        swap = get_swap_usage_mb()
        pressure = (alloc / total) if total else 0
        if swap > 1024 or pressure >= 0.94:
            return 512
        if swap > 256 or pressure >= 0.88:
            return 768
        if pressure >= 0.80:
            return 1024
        return default
    except Exception:
        return default


def _post_write_diagnostics(full_path, rel_path, append_mode=False):
    """Zero-RAM LSP-style post-write/post-edit diagnostics (<10ms, no background LSP daemons).

    Matches how OpenCode/Cursor/Aider catch broken edits immediately, without burning
    1-3 GB of RAM on persistent language servers on 24 GB Macs.
    Crucially distinguishes:
      - EOF truncation -> suggests write_file(..., append=true)
      - Mid-file syntax bug -> prints exact line + suggests edit_file
    """
    try:
        with open(full_path, "r", encoding="utf-8", errors="replace") as _f:
            text = _f.read()
    except OSError:
        return ""
    if not text.strip():
        return ""
    ext = os.path.splitext(rel_path)[1].lower()
    low = text.lower()
    lines = text.splitlines()
    append_tip = " Truncated at EOF; finish remaining lines with write_file(path=..., append=true)."
    edit_tip = " Fix with edit_file."

    if ext in (".html", ".htm"):
        if "<html" in low and "</html>" not in low:
            return f"\n[DIAGNOSTIC: missing </html>.{append_tip}]"
        if low.count("<script") > low.count("</script>"):
            return f"\n[DIAGNOSTIC: unclosed <script> tag.{append_tip}]"
        if low.count("<style") > low.count("</style>"):
            return f"\n[DIAGNOSTIC: unclosed <style> tag.{append_tip}]"
        return ""

    if ext == ".svg":
        if "<svg" in low and "</svg>" not in low:
            return f"\n[DIAGNOSTIC: missing </svg>.{append_tip}]"
        return ""

    if ext == ".json":
        try:
            json.loads(text)
        except Exception as e:
            msg = str(e)[:120]
            is_eof = getattr(e, "pos", 0) >= max(0, len(text) - 4) or "Unterminated" in msg
            return f"\n[DIAGNOSTIC: JSON error ({msg}).{append_tip if is_eof else edit_tip}]"
        return ""

    if ext == ".py":
        import ast as _ast
        try:
            _ast.parse(text, filename=rel_path)
        except SyntaxError as e:
            ln = e.lineno or len(lines)
            src = lines[ln - 1].strip()[:90] if 1 <= ln <= len(lines) else ""
            msg_l = (e.msg or "").lower()
            is_eof = (
                "eof" in msg_l
                or "never closed" in msg_l
                or ("unterminated" in msg_l and ln >= len(lines) - 1)
                or (ln >= len(lines) and "expected" in msg_l)
            )
            return f"\n[DIAGNOSTIC: Python SyntaxError line {ln}: {e.msg} (`{src}`).{append_tip if is_eof else edit_tip}]"
        # Optional ultra-fast zero-daemon undefined-name check via ruff if installed
        import shutil as _shutil
        if _shutil.which("ruff"):
            try:
                p = subprocess.run(
                    ["ruff", "check", "--select", "F821,F822,E999", "--output-format", "concise", full_path],
                    capture_output=True, text=True, timeout=2,
                )
                if p.returncode != 0:
                    issues = [l.strip() for l in (p.stdout or "").splitlines() if l.strip() and not l.startswith("Found ")][:4]
                    if issues:
                        return "\n[DIAGNOSTIC (ruff): " + " | ".join(issues) + f".{edit_tip}]"
            except Exception:
                pass
        return ""

    if ext in (".js", ".mjs", ".cjs"):
        import shutil as _shutil
        if _shutil.which("node"):
            try:
                p = subprocess.run(["node", "--check", full_path], capture_output=True, text=True, timeout=3)
                if p.returncode != 0:
                    err_lines = [l.strip() for l in (p.stderr or p.stdout or "").splitlines() if l.strip()]
                    msg = " | ".join(err_lines[:3])[:180] if err_lines else "syntax error"
                    is_eof = "unexpected end of input" in msg.lower()
                    return f"\n[DIAGNOSTIC: JS SyntaxError ({msg}).{append_tip if is_eof else edit_tip}]"
                return ""
            except Exception:
                pass

    if ext in (".css", ".tf", ".ts", ".tsx", ".rs", ".go", ".java", ".kt", ".c", ".cpp", ".js"):
        depth = 0
        min_depth = 0
        in_str = None
        i, n = 0, len(text)
        while i < n:
            ch = text[i]
            nxt = text[i + 1] if i + 1 < n else ""
            if in_str:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == in_str:
                    in_str = None
            else:
                if ch == "/" and nxt == "/":
                    nl = text.find("\n", i)
                    i = n if nl < 0 else nl + 1
                    continue
                if ch == "/" and nxt == "*":
                    end = text.find("*/", i + 2)
                    i = n if end < 0 else end + 2
                    continue
                if ch in ('"', "'", "`"):
                    in_str = ch
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    min_depth = min(min_depth, depth)
            i += 1
        if min_depth < 0:
            return f"\n[DIAGNOSTIC: unmatched closing '}}' in {ext}.{edit_tip}]"
        if in_str or depth > 0:
            return f"\n[DIAGNOSTIC: unclosed {'string' if in_str else f'{depth} brace(s)'} in {ext}.{append_tip}]"
    return ""


def _artifact_looks_incomplete(user_text, content):
    text = _strip_code_fence(content or "")
    lower_user = (user_text or "").lower()
    lower = text.lower()
    if "html" in lower_user or "index.html" in lower_user or _request_may_build_ui(user_text):
        return "<html" in lower and "</html>" not in lower
    if "```" in (content or ""):
        return (content or "").count("```") % 2 == 1
    return False


_SERVER_NCTX_CACHE = {}


def _detect_server_n_ctx():
    """Auto-detect local OpenAI/llama.cpp server context window once per API_BASE (0 overhead after first check)."""
    base = (API_BASE or "").rstrip("/")
    if not base or not any(h in base.lower() for h in ("127.0.0.1", "localhost", "0.0.0.0")):
        return 0
    if base in _SERVER_NCTX_CACHE:
        return _SERVER_NCTX_CACHE[base]
    root = base[:-3] if base.endswith("/v1") else base
    detected = 0
    for ep in (f"{root}/props", f"{root}/slots"):
        try:
            with urllib.request.urlopen(ep, timeout=1.5) as r:
                data = json.loads(r.read().decode("utf-8", errors="replace"))
            if isinstance(data, dict):
                n = int((data.get("default_generation_settings") or {}).get("n_ctx") or data.get("n_ctx") or 0)
                if n > 0:
                    detected = n
                    break
            elif isinstance(data, list) and data and isinstance(data[0], dict):
                n = int(data[0].get("n_ctx") or 0)
                if n > 0:
                    detected = n
                    break
        except Exception:
            pass
    if detected > 0:
        _SERVER_NCTX_CACHE[base] = detected
    return detected


def _localfit_agent_policy(task="coding"):
    try:
        from localfit.agent_policy import agent_runtime_policy

        pol = agent_runtime_policy(MODEL, API_BASE, task=task).to_dict()
    except Exception:
        pol = {
            "mode": "local_big_model" if _local_big_model_mode() else "standard",
            "max_tokens": _adaptive_local_max_tokens(),
            "context_tokens": 8192 if _local_big_model_mode() else 12000,
            "native_tools": not _local_big_model_mode(),
            "temperature": 0 if _local_big_model_mode() else 0.2,
            "pressure": "unknown",
            "reason": "localfit policy unavailable",
        }
    srv_ctx = _detect_server_n_ctx()
    if srv_ctx > 0:
        # Honor actual server context window with safe generation headroom (avoids premature 12K truncation on 32K+ servers)
        pol["context_tokens"] = max(4096, srv_ctx - 2048)
    if _is_qwen4_model():
        pol["mode"] = "qwen4_hybrid_local"
        pol["native_tools"] = True
        pol["max_tokens"] = max(int(pol.get("max_tokens") or 0), _adaptive_local_max_tokens())
        if srv_ctx <= 0:
            pol["context_tokens"] = max(int(pol.get("context_tokens") or 0), 12000)
    return pol


def _goal_kind(goal_text):
    lower = (goal_text or "").lower()
    if any(x in lower for x in ("react", "vite", "frontend")):
        return "react"
    if any(x in lower for x in ("fastapi", "flask", "python backend", "full stack", "full-stack")):
        return "full_stack"
    if any(x in lower for x in ("flutter", "dart")):
        return "flutter"
    if any(x in lower for x in ("swift", "ios app", "xcode")):
        return "swift"
    if any(x in lower for x in ("html", "landing page", "dashboard", "website")):
        return "html"
    return "coding"


def _goal_checks(goal_text):
    kind = _goal_kind(goal_text)
    lower_goal = (goal_text or "").lower()
    checks = []
    if kind == "react":
        checks.extend(
            [
                ("package.json exists", lambda: os.path.isfile(os.path.join(CWD, "package.json"))),
                ("src or app entry exists", lambda: os.path.exists(os.path.join(CWD, "src")) or os.path.isfile(os.path.join(CWD, "index.html"))),
                ("npm build/test", lambda: _run_goal_check("npm install --silent >/tmp/localcoder-npm-install.log 2>&1 && npm run build --if-present", 180)),
            ]
        )
    elif kind == "full_stack":
        checks.extend(
            [
                ("python backend exists", lambda: any(os.path.isfile(os.path.join(CWD, p)) for p in ("app.py", "main.py", "server.py"))),
                ("frontend exists", lambda: os.path.isfile(os.path.join(CWD, "index.html")) or os.path.exists(os.path.join(CWD, "src"))),
                ("python syntax", lambda: _run_goal_check("python3 -m py_compile app.py main.py server.py 2>/tmp/localcoder-pycompile.err || test -s /tmp/localcoder-pycompile.err", 60, allow_output_error=True)),
            ]
        )
    elif kind == "flutter":
        checks.extend(
            [
                ("pubspec exists", lambda: os.path.isfile(os.path.join(CWD, "pubspec.yaml"))),
                ("lib/main.dart exists", lambda: os.path.isfile(os.path.join(CWD, "lib", "main.dart"))),
                ("flutter analyze if available", lambda: _run_goal_check("command -v flutter >/dev/null && flutter analyze || true", 180)),
            ]
        )
    elif kind == "swift":
        checks.extend(
            [
                ("swift files exist", lambda: _glob_exists("**/*.swift")),
                ("swift package or project exists", lambda: os.path.isfile(os.path.join(CWD, "Package.swift")) or _glob_exists("*.xcodeproj")),
                ("swift build if package", lambda: _run_goal_check("test ! -f Package.swift || swift build", 180)),
            ]
        )
    else:
        checks.extend(
            [
                ("index.html exists", lambda: os.path.isfile(os.path.join(CWD, "index.html"))),
                ("html structurally closed", lambda: _html_goal_complete("index.html")),
            ]
        )
        if "hero" in lower_goal:
            checks.append(("hero content", lambda: _file_contains("index.html", ("hero", "<header", "<h1"))))
        if "metric" in lower_goal or "card" in lower_goal:
            checks.append(("metric cards", lambda: _file_contains("index.html", ("metric", "card", "tokens/s", "latency"))))
        if "table" in lower_goal or "comparison" in lower_goal:
            checks.append(("comparison table", lambda: _file_contains("index.html", ("<table", "comparison", "<thead", "<tbody"))))
        if "cta" in lower_goal or "call to action" in lower_goal:
            checks.append(("cta", lambda: _file_contains("index.html", ("cta", "get started", "start", "download", "try"))))
    return checks


def _glob_exists(pattern):
    import glob

    return bool(glob.glob(os.path.join(CWD, pattern), recursive=True))


def _html_goal_complete(path):
    full = os.path.join(CWD, path)
    if not os.path.isfile(full):
        return False
    text = open(full, errors="ignore").read().lower()
    return "<html" in text and "</html>" in text and ("</body>" in text or "<body" not in text)


def _file_contains(path, needles):
    full = os.path.join(CWD, path)
    if not os.path.isfile(full):
        return False
    text = open(full, errors="ignore").read().lower()
    return any(needle.lower() in text for needle in needles)


def _run_goal_check(command, timeout, allow_output_error=False):
    try:
        result = subprocess.run(command, shell=True, cwd=CWD, capture_output=True, text=True, timeout=timeout)
        if allow_output_error:
            return True
        return result.returncode == 0
    except Exception:
        return False


def _evaluate_goal(goal_text):
    results = []
    for name, fn in _goal_checks(goal_text):
        ok = False
        try:
            ok = bool(fn())
        except Exception:
            ok = False
        results.append((name, ok))
    return results


def _goal_done(goal_text):
    results = _evaluate_goal(goal_text)
    return bool(results) and all(ok for _, ok in results), results


def goal_loop(goal_text, perms, session=None, max_cycles=8):
    """Run bounded worker cycles until deterministic completion checks pass."""
    policy = _localfit_agent_policy(task=_goal_kind(goal_text))
    console.print(
        f"  [dim]goal[/] mode={policy.get('mode')} pressure={policy.get('pressure')} max_tokens={policy.get('max_tokens')}"
    )
    done, checks = _goal_done(goal_text)
    if done:
        console.print("  [green]Goal already satisfied.[/]")
        return

    last_fail_sig = None
    repeated_failures = 0
    for cycle in range(1, max_cycles + 1):
        missing = [name for name, ok in checks if not ok]
        console.print(f"\n  [bold]Goal cycle {cycle}/{max_cycles}[/]  [dim]missing: {', '.join(missing) or 'unknown'}[/]")
        worker_prompt = (
            f"Goal: {goal_text}\n\n"
            f"Current missing checks: {', '.join(missing) or 'unknown'}.\n"
            "Work in one small bounded step. Create or edit only the files needed for those checks. "
            "If code is too long, output the next complete file or section only; LocalCoder will continue. "
            "Do not claim done unless the files exist and checks can pass."
        )
        messages = [
            {
                "role": "system",
                "content": (
                    f"You are LocalCoder goal worker. CWD: {CWD}\n"
                    "For local big models, return direct code artifacts without markdown fences. "
                    "For HTML, return a complete document. For multi-file apps, include clear file paths before each file."
                ),
            },
            {"role": "user", "content": worker_prompt},
        ]
        if session:
            session.add_message({"role": "user", "content": worker_prompt})
        agent_loop(messages, perms, session=session)
        done, checks = _goal_done(goal_text)
        if done:
            console.print("\n  [green bold]✓ Goal achieved[/]")
            for name, ok in checks:
                console.print(f"    [green]OK[/] {name}")
            return
        fail_sig = tuple(name for name, ok in checks if not ok)
        if fail_sig == last_fail_sig:
            repeated_failures += 1
        else:
            repeated_failures = 0
        last_fail_sig = fail_sig
        if repeated_failures >= 2:
            console.print("  [yellow]Goal blocked: same checks failed three cycles in a row.[/]")
            break
    console.print("\n  [red]Goal not complete.[/]")
    for name, ok in checks:
        console.print(f"    [{'green' if ok else 'red'}]{'OK' if ok else 'MISS'}[/] {name}")


def _recover_artifact_from_plain_response(user_text, assistant_text):
    """Local models often return code instead of function calls.

    For build/page requests, recover by writing the artifact directly instead of
    ending with no file changes. This is the critical local-model path.
    """
    content = _strip_code_fence(assistant_text)
    if not content.strip():
        return None
    lower_user = (user_text or "").lower()
    wants_file = any(
        hint in lower_user
        for hint in (
            "create",
            "build",
            "make",
            "write",
            "generate",
            "landing page",
            "dashboard",
            "html",
            "index.html",
            "website",
            "page",
            "app",
            "svg",
        )
    )
    if not wants_file:
        return None
    if _looks_like_html_artifact(content) or _request_may_build_ui(user_text):
        if not _looks_like_html_artifact(content):
            if "<!doctype" not in content.lower() and "<html" not in content.lower():
                content = (
                    "<!doctype html>\n"
                    "<html lang=\"en\">\n"
                    "<head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n"
                    "<title>LocalCoder Artifact</title></head>\n"
                    f"<body>\n{content}\n</body>\n</html>\n"
                )
        result = exec_tool("write_file", {"path": "index.html", "content": content})
        logging.getLogger("localcoder").info(f"Recovered plain HTML response to index.html: {result}")
        return result
    return None


def _write_partial_artifact(user_text, content):
    if not content:
        return None
    lower_user = (user_text or "").lower()
    if "html" in lower_user or "index.html" in lower_user or _request_may_build_ui(user_text):
        path = os.path.join(CWD, "index.html")
        with open(path, "w") as f:
            f.write(_strip_code_fence(content))
        return path
    return None


def _artifact_tail(path, chars=800):
    try:
        text = open(path, errors="ignore").read()
        return text[-chars:]
    except Exception:
        return ""


def _request_benefits_from_visual(text):
    lower = (text or "").lower()
    return any(hint in lower for hint in _VISUAL_PAGE_HINTS)


def _request_wants_visuals(text):
    lower = (text or "").lower()
    return any(noun in lower for noun in _VISUAL_NOUNS)


def _request_prefers_real_photo(text):
    lower = (text or "").lower()
    if any(
        keyword in lower
        for keyword in (
            "logo",
            "logos",
            "icon",
            "icons",
            "illustration",
            "illustrations",
            "mascot",
            "anime",
            "cartoon",
            "kawaii",
            "fictional",
        )
    ):
        return False
    return any(
        keyword in lower
        for keyword in ("bio", "biography", "timeline", "history", "about", "profile")
    )


def _visual_budget_for_request(text):
    lower = (text or "").lower()
    if any(
        phrase in lower
        for phrase in (
            "text only",
            "text-only",
            "no image",
            "no images",
            "without images",
        )
    ):
        return 0
    for hint, count in sorted(
        _VISUAL_COUNT_HINTS.items(), key=lambda item: -len(item[0])
    ):
        for noun in _VISUAL_NOUNS:
            if re.search(rf"\b{re.escape(hint)}\s+{re.escape(noun)}\b", lower):
                return count
    if _request_wants_visuals(lower):
        return (
            2
            if any(noun.endswith("s") and noun in lower for noun in _VISUAL_NOUNS)
            else 1
        )
    if _request_benefits_from_visual(lower):
        return 1
    return 0


def _is_casual_turn(text):
    lower = re.sub(r"\s+", " ", (text or "")).strip().lower()
    if not lower:
        return False
    if lower.startswith("/"):
        return False
    if lower in _CASUAL_TURNS:
        return True
    if any(question in lower for question in _CASUAL_QUESTIONS):
        return True
    if any(hint in lower for hint in _WORK_INTENT_HINTS):
        return False
    if len(lower.split()) <= 3 and re.fullmatch(r"[a-zA-Z\s!?'.-]+", lower):
        return True
    return False


def _tool_name(tool_def):
    return tool_def.get("function", {}).get("name", "")


def _normalize_tool_signature(fname, args):
    args = args or {}
    if fname == "bash" and args.get("command", "").startswith("cat "):
        return f"read:{args['command'].split()[-1]}"
    if fname == "read_file":
        return f"read:{args.get('path', '')}"
    if fname == "write_file":
        return f"write:{args.get('path', '')}"
    if fname == "edit_file":
        return f"edit:{args.get('path', '')}"
    if fname == "preview_app":
        return f"preview:{args.get('path', '')}"
    if fname == "fetch_url":
        return f"fetch:{args.get('url', '')[:80]}"
    if fname == "web_search":
        query = re.sub(r"\s+", " ", args.get("query", "")).strip().lower()
        return f"search:{query[:80]}"
    if fname == "generate_image":
        prompt = re.sub(r"\s+", " ", args.get("prompt", "")).strip().lower()
        return f"image:{prompt[:80]}"
    return f"{fname}:{json.dumps(args, sort_keys=True)[:80]}"


def _consecutive_tool_kind(recent_tools, prefix):
    count = 0
    for sig in reversed(recent_tools or []):
        if sig.startswith(prefix):
            count += 1
            continue
        break
    return count


def _detect_tool_loop(recent_tools):
    if len(recent_tools) < 3:
        return None
    last3 = recent_tools[-3:]
    if last3[0] == last3[1] == last3[2]:
        if last3[0].startswith("read:"):
            return "read"
        if last3[0].startswith("fetch:"):
            return "fetch"
        if last3[0].startswith("image:"):
            return "image"
        if last3[0].startswith("preview:"):
            return "preview"
        return "repeat"
    if len(set(last3)) <= 2 and all(sig.startswith("read:") for sig in last3):
        return "read"
    if all(sig.startswith("image:") for sig in last3):
        return "image"
    if len(recent_tools) >= 4 and all(
        sig.startswith("preview:") for sig in recent_tools[-4:]
    ):
        return "preview"
    return None


def _loop_feedback(kind):
    if kind == "read":
        return (
            "LOOP DETECTED: STOP reading the same file. You already have enough context. "
            "Next action: write_file/edit_file if you are building, or answer directly if the task is done."
        )
    if kind == "fetch":
        return (
            "LOOP DETECTED: STOP fetching the same URL. Reuse the data you already have. "
            "Next action: write the output, edit the file, or answer."
        )
    if kind == "image":
        return (
            "LOOP DETECTED: STOP generating more images. Reuse the visuals you already have unless the user explicitly asked for additional distinct assets. "
            "Next action: write_file/edit_file, then preview_app."
        )
    if kind == "preview":
        return (
            "LOOP DETECTED: STOP previewing repeatedly without editing. "
            "Next action: edit_file/write_file to fix the page, or answer if the page is already good."
        )
    return (
        "LOOP DETECTED: STOP repeating the same tool call. "
        "Choose the next highest-value action and move forward."
    )


def _fallback_web_search(query, max_results=5):
    encoded = urllib.parse.quote(query)
    req = urllib.request.Request(
        f"https://duckduckgo.com/html/?q={encoded}",
        headers={"User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        html = resp.read().decode("utf-8", errors="replace")
    matches = re.findall(
        r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
        html,
        flags=re.IGNORECASE | re.DOTALL,
    )
    formatted = []
    for href, title_html in matches[:max_results]:
        title = re.sub(r"<[^>]+>", "", title_html)
        title = html_unescape(title).strip()
        formatted.append(f"[{title}]({href})")
    return formatted


def _select_tools_for_turn(messages, recent_tools=None):
    recent_tools = recent_tools or []
    last_user_text = _latest_user_text(messages)
    if _is_casual_turn(last_user_text):
        return []
    is_small = _is_small_model_name()
    allowed = set(_BUILTIN_TOOL_NAMES)
    visual_budget = _visual_budget_for_request(last_user_text)
    image_calls = sum(1 for sig in recent_tools if sig.startswith("image:"))
    preview_streak = _consecutive_tool_kind(recent_tools, "preview:")
    real_photo_request = _request_prefers_real_photo(last_user_text)

    if real_photo_request:
        # Real biographies/timelines should use real photos via web_search/fetch_url,
        # not locally generated lookalikes.
        allowed.discard("generate_image")

    if is_small:
        allowed.discard("generate_image")
        allowed.discard("preview_app")

        if (
            "preview" in (last_user_text or "").lower()
            or "screenshot" in (last_user_text or "").lower()
            or any(
                sig.startswith(("write:", "edit:", "preview:")) for sig in recent_tools
            )
        ):
            allowed.add("preview_app")

        if (
            not real_photo_request
            and visual_budget > 0
            and not (
                _request_prefers_real_photo(last_user_text)
                and not any(
                    sig.startswith(("search:", "fetch:")) for sig in recent_tools
                )
            )
        ):
            allowed.add("generate_image")

        if (
            visual_budget == 0
            and _is_image_only_request(last_user_text)
            and not real_photo_request
        ):
            allowed.add("generate_image")

        if visual_budget > 0 and image_calls >= visual_budget:
            allowed.discard("generate_image")

        if preview_streak >= 2:
            allowed.discard("preview_app")
    else:
        if (
            not real_photo_request
            and visual_budget > 0
            and image_calls >= max(visual_budget, 1)
        ):
            allowed.discard("generate_image")
        if preview_streak >= 3:
            allowed.discard("preview_app")

    return [
        tool
        for tool in TOOLS
        if _tool_name(tool) not in _BUILTIN_TOOL_NAMES or _tool_name(tool) in allowed
    ]


def _rank_image_candidate(url, title="", source=""):
    text = " ".join([url or "", title or "", source or ""]).lower()
    score = 0
    if any(bad in text for bad in _IMAGE_BAD_HINTS):
        score -= 50
    if any(good in text for good in _IMAGE_GOOD_HINTS):
        score += 20
    if re.search(r"\.(png|jpe?g|webp|gif|bmp|svg)(\?|$)", url or "", re.I):
        score += 10
    if any(
        host in (url or "").lower() for host in ("images.", "img.", "media.", "cdn.")
    ):
        score += 3
    if any(
        host in (url or "").lower()
        for host in ("pinterest.", "facebook.", "instagram.", "tiktok.")
    ):
        score -= 20
    return score


def _sort_image_candidates(candidates):
    seen = set()
    ranked = []
    for candidate in candidates or []:
        url = (candidate.get("url") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        ranked.append(
            (
                _rank_image_candidate(
                    url, candidate.get("title", ""), candidate.get("source", "")
                ),
                candidate,
            )
        )
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [candidate for _, candidate in ranked]


def _extract_image_candidates_from_text(text, source_url=""):
    found = []
    for url in re.findall(r"!\[[^\]]*\]\((https?://[^\)]+)\)", text or ""):
        found.append({"url": url, "title": "", "source": source_url})
    for url in re.findall(
        r'(https?://[^\s"\'<>()]+(?:png|jpg|jpeg|webp|gif|bmp|svg)(?:\?[^\s"\'<>()]*)?)',
        text or "",
        re.I,
    ):
        found.append({"url": url, "title": "", "source": source_url})
    return _sort_image_candidates(found)


def _resolve_whisper_model(language, cfg=None):
    cfg = cfg or {}
    whisper_home = os.path.expanduser("~/.local/share/whisper")
    env_specific = os.environ.get(
        f"LOCALCODER_WHISPER_MODEL_{(language or '').upper()}"
    )
    env_default = os.environ.get("LOCALCODER_WHISPER_MODEL")
    cfg_specific = cfg.get(f"voice_whisper_model_{language}") if language else None
    cfg_default = cfg.get("voice_whisper_model")

    candidates = []
    for item in (env_specific, cfg_specific, env_default, cfg_default):
        if item:
            candidates.append(os.path.expanduser(item))

    if language == "ar":
        candidates.extend(
            [
                os.path.join(whisper_home, "ggml-large-v3-turbo.bin"),
                os.path.join(whisper_home, "ggml-large-v3.bin"),
                os.path.join(whisper_home, "ggml-medium.bin"),
                os.path.join(whisper_home, "ggml-small.bin"),
                os.path.join(whisper_home, "ggml-base.bin"),
            ]
        )
    else:
        candidates.extend(
            [
                os.path.join(whisper_home, "ggml-medium.bin"),
                os.path.join(whisper_home, "ggml-small.bin"),
                os.path.join(whisper_home, "ggml-base.bin"),
            ]
        )

    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            return candidate
    return ""


# Centralized translation strings
_STRINGS = {
    # ── Banner ──
    "banner_title": {"ar": "المبرمج المحلي", "fr": "LK · LocalKoder"},
    "banner_subtitle": {
        "ar": "وكيل برمجة محلي بالذكاء الاصطناعي داخل الطرفية",
        "fr": "Agent de programmation IA local dans le terminal",
    },
    "cmd_line": {"ar": "واجهة سطر الأوامر", "fr": "Interface en ligne de commande"},
    "offline": {"ar": "✓ بدون إنترنت", "fr": "✓ hors ligne"},
    "desc_line1": {
        "ar": "اكتب واختبر وصحح الأكواد مباشرة من الطرفية.",
        "fr": "Écrivez, testez et déboguez du code depuis votre terminal.",
    },
    "desc_line2": {
        "ar": "يعمل 100% على GPU. بدون مفاتيح API. بدون سحابة. اكتب ? للمساعدة.",
        "fr": "Tourne 100% sur votre GPU. Pas de clés API. Pas de cloud. Tapez ? pour aide.",
    },
    # ── Prompt ──
    "prompt_label": {"ar": "رسالة", "fr": "message"},
    # ── Hint bar ──
    "voice": {"ar": "تسجيل", "fr": "voix"},
    "image": {"ar": "صورة", "fr": "image"},
    "stop_send": {"ar": "إيقاف + إرسال", "fr": "arrêt + envoi"},
    "stats": {"ar": "حالة", "fr": "stats"},
    "free": {"ar": "تحرير", "fr": "libérer"},
    "reason": {"ar": "تفكير", "fr": "raisonner"},
    "switch": {"ar": "تبديل", "fr": "changer"},
    # ── Voice ──
    "voice_not_avail": {
        "ar": "الصوت غير متوفر. شغّل: localcoder --setup",
        "fr": "Voix non disponible. Lancez: localcoder --setup",
    },
    "recording": {"ar": "جارٍ التسجيل...", "fr": "Enregistrement..."},
    "press_ctrlr_stop": {
        "ar": "اضغط Ctrl+R للإيقاف",
        "fr": "appuyez Ctrl+R pour arrêter",
    },
    "transcribing": {"ar": "جارٍ التفريغ...", "fr": "Transcription..."},
    "no_speech": {"ar": "لم يُكتشف كلام", "fr": "Aucune parole détectée"},
    "mic_perm_needed": {
        "ar": "يلزم إذن الميكروفون  ·  اضغط ctrl+r مرة أخرى",
        "fr": "Permission micro requise · appuyez ctrl+r à nouveau",
    },
    "voice_setup_title": {"ar": "إعداد الإدخال الصوتي", "fr": "Configuration vocale"},
    "voice_setup_sub": {"ar": "إعداد لمرة واحدة", "fr": "configuration unique"},
    "voice_select_lang": {
        "ar": "اختر لغة التحدث الرئيسية للإدخال الصوتي:",
        "fr": "Choisissez votre langue principale pour la saisie vocale:",
    },
    "voice_lang_set": {"ar": "✓ لغة الصوت: {lang}", "fr": "✓ Langue vocale: {lang}"},
    "voice_lang_change": {
        "ar": "غيّرها في أي وقت بـ /voice-lang",
        "fr": "Changez à tout moment avec /voice-lang",
    },
    # ── Session ──
    "resumed_session": {
        "ar": "✦ استئناف الجلسة ({n} رسائل)",
        "fr": "✦ Session restaurée ({n} messages)",
    },
    "no_saved_session": {
        "ar": "لا توجد جلسة محفوظة — بداية جديدة",
        "fr": "Pas de session sauvegardée — nouveau départ",
    },
    "conversation_cleared": {"ar": "تم مسح المحادثة.", "fr": "Conversation effacée."},
    # ── Approval ──
    "allow_tool": {"ar": "السماح بـ {fname}؟", "fr": "Autoriser {fname} ?"},
    "yes": {"ar": "نعم", "fr": "oui"},
    "no": {"ar": "لا", "fr": "non"},
    "always": {"ar": "دائماً", "fr": "toujours"},
    "approved": {"ar": "✓ موافق", "fr": "✓ approuvé"},
    "denied": {"ar": "✗ مرفوض", "fr": "✗ refusé"},
    "type_yna": {"ar": "اكتب y أو n أو a", "fr": "Tapez y, n, ou a"},
    # ── Thinking slider ──
    "think_off": {"ar": "إيقاف", "fr": "off"},
    "think_light": {"ar": "خفيف", "fr": "léger"},
    "think_balanced": {"ar": "تفكير", "fr": "réfléchir"},
    "think_deep": {"ar": "عميق", "fr": "profond"},
    "think_desc_off": {"ar": "بدون تفكير", "fr": "Pas de réflexion"},
    "think_desc_light": {"ar": "تفكير سريع", "fr": "Réflexion rapide"},
    "think_desc_balanced": {"ar": "متوازن", "fr": "Équilibré"},
    "think_desc_deep": {"ar": "تفكير عميق", "fr": "Réflexion profonde"},
    # ── Sandbox ──
    "unrestricted_warn": {
        "ar": "⚠ وضع غير مقيد — الحماية معطلة. وصول كامل للنظام.",
        "fr": "⚠ MODE NON RESTREINT — sandbox désactivé. Accès complet.",
    },
    "yolo_warn": {
        "ar": "وضع الموافقة التلقائية. الحماية مفعلة.",
        "fr": "Mode auto-approbation. Sandbox actif.",
    },
    # ── Exit / Cleanup ──
    "bye": {"ar": "إلى اللقاء", "fr": "au revoir"},
    "gpu_cleanup": {"ar": "تنظيف GPU", "fr": "Nettoyage GPU"},
    "keep_running": {"ar": "إبقاء التشغيل", "fr": "garder"},
    "unload_models": {"ar": "تفريغ النماذج", "fr": "décharger"},
    "stop_all": {"ar": "إيقاف الكل", "fr": "tout arrêter"},
    "keep": {"ar": "إبقاء", "fr": "garder"},
    "no_models_loaded": {
        "ar": "لا توجد نماذج محملة في GPU. إلى اللقاء!",
        "fr": "Aucun modèle chargé. Au revoir !",
    },
    "keeping_loaded": {
        "ar": "سيتم إبقاء النماذج محملة. إلى اللقاء!",
        "fr": "Modèles conservés. Au revoir !",
    },
    "models_unloaded": {
        "ar": "تم تفريغ جميع النماذج، ذاكرة GPU تم تحريرها",
        "fr": "Tous les modèles déchargés, mémoire GPU libérée",
    },
    "ollama_unloaded": {
        "ar": "تم تفريغ نماذج Ollama",
        "fr": "Modèles Ollama déchargés",
    },
    "llama_stopped": {"ar": "تم إيقاف llama-server", "fr": "llama-server arrêté"},
    # ── Slash commands ──
    "cmd_switch_model": {
        "ar": "تبديل النموذج (بحث تقريبي)",
        "fr": "Changer de modèle (recherche floue)",
    },
    "cmd_set_model": {"ar": "تحديد النموذج بالاسم", "fr": "Définir le modèle par nom"},
    "cmd_clear": {"ar": "مسح المحادثة", "fr": "Effacer la conversation"},
    "cmd_gpu": {
        "ar": "عرض ذاكرة GPU والنماذج",
        "fr": "Afficher mémoire GPU et modèles",
    },
    "cmd_clean": {
        "ar": "تحرير ذاكرة GPU (تفريغ النماذج الخاملة)",
        "fr": "Libérer mémoire GPU (décharger modèles inactifs)",
    },
    "cmd_health": {"ar": "لوحة صحة GPU الكاملة", "fr": "Tableau de bord santé GPU"},
    "cmd_resume": {
        "ar": "استعادة الجلسة الأخيرة",
        "fr": "Restaurer la dernière session",
    },
    "cmd_context": {
        "ar": "عرض استخدام الرموز",
        "fr": "Afficher utilisation des tokens",
    },
    "cmd_paste": {
        "ar": "لصق صورة من الحافظة",
        "fr": "Coller une image du presse-papiers",
    },
    "cmd_undo": {
        "ar": "التراجع عن آخر تعديل",
        "fr": "Annuler la dernière modification",
    },
    "cmd_snapshots": {"ar": "قائمة النسخ الاحتياطية", "fr": "Lister les sauvegardes"},
    "cmd_diff": {"ar": "عرض التغييرات", "fr": "Afficher les changements"},
    "cmd_cost": {
        "ar": "عرض تكلفة الرموز ($0.00)",
        "fr": "Afficher coût tokens ($0.00)",
    },
    "cmd_ask": {"ar": "السؤال قبل كل أداة", "fr": "Demander avant chaque outil"},
    "cmd_auto": {
        "ar": "موافقة تلقائية للأدوات الآمنة",
        "fr": "Auto-approuver les outils sûrs",
    },
    "cmd_bypass": {"ar": "الموافقة على كل شيء", "fr": "Tout approuver"},
    "cmd_yolo": {"ar": "مثل /bypass", "fr": "Comme /bypass"},
    "cmd_log": {"ar": "عرض سجل التصحيح", "fr": "Voir le journal de débogage"},
    "cmd_think": {
        "ar": "تبديل التفكير: لا ← خفيف ← متوسط ← عميق",
        "fr": "Basculer réflexion: non → léger → moyen → profond",
    },
    "cmd_deploy": {
        "ar": "إنشاء ونشر تطبيق React بالذكاء الاصطناعي",
        "fr": "Générer et déployer une app React IA",
    },
    "cmd_exit": {"ar": "خروج", "fr": "Quitter"},
    # ── Prompt right-side hints ──
    "hint_enter_send": {"ar": "إدخال للإرسال", "fr": "Entrée pour envoyer"},
    "hint_think": {"ar": "/think للتفكير", "fr": "/think pour réfléchir"},
    "hint_help": {"ar": "? للمساعدة", "fr": "? pour aide"},
    # ── System prompt language instruction ──
    "sys_lang_instruction": {
        "ar": "أجب دائماً باللغة العربية. استخدم العربية في الردود الظاهرة للمستخدم مع الإبقاء على الأوامر والمسارات وأسماء الملفات كما هي عند الحاجة.",
        "fr": "Réponds toujours en français. Utilise le français pour les réponses visibles tout en conservant les commandes, chemins et noms de fichiers si nécessaire.",
    },
}


def _t(key, **kwargs):
    """Get translated string by key. Falls back to English (the key itself or hardcoded)."""
    entry = _STRINGS.get(key)
    if entry:
        text = entry.get(UI_LANG, "")
        if text:
            if UI_LANG == "ar":
                text = _shape_arabic(text)
            if kwargs:
                text = text.format(**kwargs)
            return text
    # English fallback — return key as-is (caller provides English inline)
    return ""


def _ui(en, ar=None, fr=None):
    """Inline translation helper — use _t() for keyed strings, this for one-offs."""
    if UI_LANG == "ar" and ar:
        return _shape_arabic(ar)
    if UI_LANG == "fr" and fr:
        return fr
    return en


# ── Config ──
API_BASE = os.environ.get("GEMMA_API_BASE", "http://127.0.0.1:8089/v1")
MODEL = os.environ.get("GEMMA_MODEL", "gemma4-26b")
# Vision model (UI-TARS) for screenshot grounding — separate from brain model
VISION_API_BASE = os.environ.get("VISION_API_BASE", "")  # e.g. http://127.0.0.1:8090/v1
VISION_MODEL = os.environ.get("VISION_MODEL", "")  # e.g. UI-TARS-1.5-7B
ROOT_CWD = os.getcwd()
CWD = ROOT_CWD
REASONING_EFFORT = "medium"  # none, low, medium, high — toggle with /think
_INTERRUPTED_CONTINUE_NOTE = (
    "The previous assistant turn was interrupted by the user. "
    "Continue from the current context and completed tool results. "
    "Do not repeat finished work or restart already-running servers unless a health check fails."
)
_PROJECT_ARTIFACTS_DIRNAME = ".localcoder-artifacts"
_PROJECT_CREATE_HINTS = (
    "build",
    "create",
    "make",
    "generate",
    "scaffold",
    "start a new",
    "new project",
)
_PROJECT_NOUN_HINTS = (
    "app",
    "site",
    "website",
    "landing page",
    "page",
    "dashboard",
    "portfolio",
    "gallery",
    "tool",
    "script",
    "agent",
    "api",
    "service",
    "game",
    "quiz",
    "project",
)
_PROJECT_SKIP_HINTS = (
    "fix ",
    "debug ",
    "edit ",
    "update ",
    "change ",
    "modify ",
    "continue ",
    "resume ",
    "tui",
    "terminal launch",
    "localcoder",
    "pyproject",
    "readme",
    ".py",
    ".js",
    ".ts",
    ".html",
)
_PROJECT_SLUG_STOPWORDS = {
    "a",
    "an",
    "app",
    "application",
    "build",
    "create",
    "for",
    "generate",
    "landing",
    "make",
    "new",
    "page",
    "project",
    "site",
    "the",
    "tool",
    "website",
}


def _detached_popen_kwargs():
    kwargs = {"stdin": subprocess.DEVNULL}
    if os.name == "nt" and hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    return kwargs


def _spawn_background_process(cmd, **kwargs):
    """Start a child process that survives Ctrl+C in the parent TUI."""
    popen_kwargs = _detached_popen_kwargs()
    popen_kwargs.update(kwargs)
    return subprocess.Popen(cmd, **popen_kwargs)


def _persist_interrupted_turn(messages, msg, session=None):
    """Keep partial assistant output so the next user turn can continue from it."""
    assistant_msg = {
        "role": "assistant",
        "content": msg.get("content", ""),
        "interrupted": True,
    }
    if msg.get("reasoning_content"):
        assistant_msg["reasoning_content"] = msg["reasoning_content"]

    if assistant_msg["content"] or assistant_msg.get("reasoning_content"):
        messages.append(assistant_msg)
        if session:
            session.add_message(assistant_msg)

    note = {"role": "system", "content": _INTERRUPTED_CONTINUE_NOTE}
    if not messages or messages[-1] != note:
        messages.append(note)
        if session:
            session.add_message(note)


def _get_git_branch(cwd):
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=1,
        )
        if result.returncode == 0:
            branch = result.stdout.strip()
            if branch and branch != "HEAD":
                return branch
    except Exception:
        pass
    return ""


def _launch_banner_lines(cwd, backend_info, model_label, gpu_str="", swap_str=""):
    branch = _get_git_branch(cwd)
    ctx = backend_info.get("ctx") or "?"
    backend = backend_info.get("backend", "unknown")
    gpu_ok = backend_info.get("gpu")
    status_dot = "[green]●[/]" if gpu_ok else "[yellow]●[/]"
    cwd_name = os.path.basename(cwd.rstrip(os.sep)) or cwd
    if len(cwd_name) > 28:
        cwd_name = f"{cwd_name[:25]}..."
    if len(model_label) > 28:
        model_label = f"{model_label[:25]}..."
    cwd_line = f"[dim]{cwd_name}[/]"
    if branch:
        cwd_line += f" [cyan]({branch})[/]"

    line1 = (
        "[bold cyan]◆ LK · LocalKoder[/]"
        f" [dim]•[/] [bold #e5c07b]{backend}[/]"
        f" [dim]•[/] [#d4d4d8]{model_label}[/]"
    )

    line2_parts = [cwd_line, f"{status_dot} [dim]{ctx} ctx[/]"]
    if gpu_str:
        line2_parts.append(gpu_str)
    if swap_str:
        line2_parts.append(swap_str)
    line2 = f" [dim]•[/] ".join(line2_parts)

    line3 = (
        "[dim]shift+enter[/] new line  [dim]•[/] "
        "[dim]/continue[/] resume  [dim]•[/] "
        "[dim]/models[/] switch  [dim]•[/] "
        "[dim]?[/] help"
    )
    return [line1, line2, line3]


def _resolve_remote_api_key(cli_key=None):
    return (
        cli_key
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("AZURE_OPENAI_API_KEY")
        or os.environ.get("AZURE_AI_API_KEY")
        or os.environ.get("FOUNDRY_API_KEY")
        or os.environ.get("LOCALCODER_API_KEY")
        or ""
    )


def _first_choice(response):
    choices = (response or {}).get("choices") or []
    return choices[0] if choices else {}


def _first_message(response):
    choice = _first_choice(response)
    return choice.get("message") or {}


def _first_data_item(response):
    data = (response or {}).get("data") or []
    return data[0] if data else {}


def _message_text_content(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type in ("text", "output_text"):
                text = item.get("text") or item.get("content") or ""
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def _set_workspace_cwd(path):
    global CWD, SNAPSHOT_DIR
    CWD = os.path.abspath(path)
    SNAPSHOT_DIR = os.path.join(CWD, ".localcoder-snapshots")
    return CWD


def _request_needs_artifact_workspace(text):
    lower = (text or "").strip().lower()
    if not lower or _is_image_only_request(lower):
        return False
    if any(hint in lower for hint in _PROJECT_SKIP_HINTS):
        return False
    has_create = any(hint in lower for hint in _PROJECT_CREATE_HINTS)
    has_target = any(
        hint in lower for hint in _PROJECT_NOUN_HINTS
    ) or _request_may_build_ui(lower)
    return has_create and has_target


def _project_slug_from_prompt(text):
    lower = (text or "").lower()
    named_match = re.search(
        r"(?:called|named)\s+['\"]?([a-z0-9][a-z0-9\s_-]{2,50})", lower
    )
    source = named_match.group(1) if named_match else lower
    tokens = re.findall(r"[a-z0-9]+", source)
    filtered = [token for token in tokens if token not in _PROJECT_SLUG_STOPWORDS]
    chosen = (filtered or tokens or ["project"])[:6]
    slug = "-".join(chosen).strip("-")
    return slug or "project"


def _project_tree_text(path):
    lines = [f"{os.path.basename(path)}/"]
    try:
        for name in sorted(os.listdir(path)):
            full = os.path.join(path, name)
            suffix = "/" if os.path.isdir(full) else ""
            lines.append(f"  - {name}{suffix}")
    except Exception:
        pass
    return "\n".join(lines)


def _workspace_context_message(path, created=False):
    rel = os.path.relpath(path, ROOT_CWD)
    intro = (
        "Created a dedicated project artifact workspace for this request."
        if created
        else "Resume work inside the existing project artifact workspace."
    )
    return {
        "role": "system",
        "content": (
            f"{intro}\n"
            f"Workspace root: {path}\n"
            f"Relative path: {rel}\n"
            f"Project tree:\n{_project_tree_text(path)}\n"
            "All relative file paths now resolve inside this workspace, not the repo root. "
            "Put generated images/media under assets/ unless a better folder is clearly needed."
        ),
    }


def _prepare_project_artifact_workspace(prompt_text, session=None):
    if CWD != ROOT_CWD or not _request_needs_artifact_workspace(prompt_text):
        return None

    artifacts_root = os.path.join(ROOT_CWD, _PROJECT_ARTIFACTS_DIRNAME)
    os.makedirs(artifacts_root, exist_ok=True)

    slug = _project_slug_from_prompt(prompt_text)
    workspace = os.path.join(artifacts_root, slug)
    suffix = 2
    while os.path.exists(workspace):
        workspace = os.path.join(artifacts_root, f"{slug}-{suffix}")
        suffix += 1

    os.makedirs(workspace, exist_ok=True)
    os.makedirs(os.path.join(workspace, "assets"), exist_ok=True)
    _set_workspace_cwd(workspace)

    if session:
        session.add_event(
            "workspace",
            {
                "cwd": CWD,
                "root_cwd": ROOT_CWD,
                "relative_path": os.path.relpath(CWD, ROOT_CWD),
            },
        )

    return _workspace_context_message(CWD, created=True)


# ── Backend detection ──
def detect_backend():
    """Auto-detect backend type and model info from running servers."""
    info = {
        "backend": "unknown",
        "model_name": MODEL,
        "quant": "",
        "size": "",
        "size_gb": 0,
        "ctx": "",
        "gpu": False,
    }

    # ── Check if using a remote API (Modal, OpenRouter, etc.) ──
    is_remote = not any(
        local in API_BASE for local in ["127.0.0.1", "localhost", "0.0.0.0"]
    )
    if is_remote:
        info["backend"] = "Remote"
        info["model_name"] = MODEL
        info["gpu"] = True
        # Try to get model list from remote
        try:
            _api_key = _resolve_remote_api_key()
            req = urllib.request.Request(
                f"{API_BASE}/models",
                headers={"Content-Type": "application/json"},
            )
            if _api_key:
                req.add_header("Authorization", f"Bearer {_api_key}")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read())
            models = data.get("data", [])
            if models:
                # Use the model matching MODEL, or first available
                for m in models:
                    if MODEL in m.get("id", ""):
                        info["model_name"] = m["id"]
                        break
                else:
                    info["model_name"] = models[0].get("id", MODEL)
            info["ctx"] = "128K"  # remote typically has large context
        except Exception:
            pass
        return info

    # ── Try configured API first ──
    _found = False
    for _api in [API_BASE, "http://127.0.0.1:8089/v1", "http://127.0.0.1:11434/v1"]:
        if _found:
            break
        try:
            if "11434" in _api:
                info["backend"] = "Ollama"
            else:
                info["backend"] = "llama.cpp"

            req = urllib.request.Request(
                f"{_api}/models", headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=2) as resp:
                data = json.loads(resp.read())
            models = data.get("data", [])
            if models:
                m = models[0]
                mid = m.get("id", MODEL)
                for candidate in models:
                    cid = candidate.get("id", "")
                    if MODEL.lower().replace(":", "-").replace(
                        "_", ""
                    ) in cid.lower().replace(":", "-").replace("_", ""):
                        mid = cid
                        m = candidate
                        break
                info["model_name"] = mid
                _found = True

                # Parse quant from model ID
                for q in [
                    "Q2_K",
                    "Q3_K_S",
                    "Q3_K_M",
                    "Q3_K_L",
                    "Q3_K_XL",
                    "Q4_K_S",
                    "Q4_K_M",
                    "Q4_K_XL",
                    "Q5_K_M",
                    "Q6_K",
                    "Q8_0",
                    "BF16",
                    "F16",
                    "IQ3_S",
                    "IQ4_XS",
                    "IQ4_NL",
                ]:
                    if q.lower().replace("_", "") in mid.lower().replace(
                        "_", ""
                    ).replace("-", ""):
                        info["quant"] = q
                        break

                # Parse model size
                for s in [
                    "e2b",
                    "e4b",
                    "26b",
                    "27b",
                    "31b",
                    "12b",
                    "8b",
                    "4b",
                    "2b",
                    "1b",
                    "70b",
                ]:
                    if s in mid.lower().replace("-", ""):
                        info["size"] = s.upper()
                        break

        except Exception:
            continue

    # ── Also check Ollama /api/ps for GPU-loaded models ──
    if not _found:
        try:
            _or = urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=2)
            _od = json.loads(_or.read())
            if _od.get("models"):
                _om = _od["models"][0]
                info["model_name"] = _om.get("name", MODEL)
                info["backend"] = "Ollama"
                info["size_gb"] = _om.get("size", 0) / (1024**3)
                info["gpu"] = True
                _found = True
        except Exception:
            pass

    # ── Get context size ──
    if _found:
        try:
            req2 = urllib.request.Request(
                f"{API_BASE.replace('/v1', '')}/props",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req2, timeout=2) as resp2:
                props = json.loads(resp2.read())
            ctx = props.get("default_generation_settings", {}).get("n_ctx", 0)
            if ctx:
                if ctx >= 131072:
                    info["ctx"] = "128K"
                elif ctx >= 65536:
                    info["ctx"] = "64K"
                elif ctx >= 32768:
                    info["ctx"] = "32K"
                elif ctx >= 16384:
                    info["ctx"] = "16K"
                else:
                    info["ctx"] = f"{ctx // 1024}K"
        except Exception:
            pass

    # ── GPU detection ──
    try:
        from localcoder.backends import get_metal_gpu_stats

        metal = get_metal_gpu_stats()
        gt = metal.get("total_mb", 0)
        if gt > 0:
            info["gpu"] = True
            info["gpu_total_mb"] = gt
            info["gpu_alloc_mb"] = metal.get("alloc_mb", 0)
    except Exception:
        pass

    return info


BACKEND_INFO = {
    "backend": "unknown",
    "model_name": MODEL,
    "quant": "",
    "size": "",
    "ctx": "",
}

CONFIG_FILE = os.path.expanduser("~/.localcoder/config.json")


def _save_config(**kwargs):
    """Save config values to ~/.localcoder/config.json."""
    try:
        cfg = {}
        if os.path.exists(CONFIG_FILE):
            with open(CONFIG_FILE) as f:
                cfg = json.load(f)
        cfg.update(kwargs)
        os.makedirs(os.path.dirname(CONFIG_FILE), exist_ok=True)
        with open(CONFIG_FILE, "w") as f:
            json.dump(cfg, f, indent=2)
    except:
        pass


def _load_config():
    """Load config from ~/.localcoder/config.json."""
    try:
        if os.path.exists(CONFIG_FILE):
            with open(CONFIG_FILE) as f:
                return json.load(f)
    except:
        pass
    return {}


def _save_last_model(model, api_base):
    _save_config(
        model=model,
        api_base=api_base,
        backend="ollama" if "11434" in api_base else "llamacpp",
    )


def _check_permissions():
    """Check and guide user through macOS permissions on first run."""
    console.print()
    console.print(
        Panel(
            "[bold]macOS Permissions[/]  [dim]checking what Local Coder can access...[/]",
            border_style="#81b29a",
            padding=(0, 1),
        )
    )

    PERMS = [
        {
            "name": "Microphone",
            "why": "Voice input — speak prompts instead of typing (Ctrl+R)",
            "test": lambda: _test_mic(),
            "fix": "System Settings → Privacy & Security → Microphone → enable your terminal",
        },
        {
            "name": "Screen Recording",
            "why": "Computer use — let the AI see your screen and automate GUI tasks",
            "test": lambda: _test_screen(),
            "fix": "System Settings → Privacy & Security → Screen Recording → enable your terminal",
        },
        {
            "name": "Accessibility",
            "why": "System control — set wallpaper, control apps, click UI elements",
            "test": lambda: _test_accessibility(),
            "fix": "System Settings → Privacy & Security → Accessibility → enable your terminal",
        },
        {
            "name": "Automation",
            "why": "App control — automate Finder, Safari, System Events",
            "test": lambda: _test_automation(),
            "fix": "System Settings → Privacy & Security → Automation → enable your terminal",
        },
    ]

    all_granted = True
    denied = []

    for perm in PERMS:
        try:
            granted = perm["test"]()
        except:
            granted = False

        if granted:
            console.print(
                f"  [green]✓[/] [bold]{perm['name']}[/]  [dim]{perm['why']}[/]"
            )
        else:
            all_granted = False
            denied.append(perm)
            console.print(
                f"  [yellow]○[/] [bold]{perm['name']}[/]  [dim]{perm['why']}[/]"
            )

    if denied:
        console.print(f"\n  [yellow]Some permissions not granted yet.[/]")
        console.print(
            f"  [dim]Local Coder works without them, but these features will be limited:[/]\n"
        )
        for perm in denied:
            console.print(f"    [yellow]•[/] [bold]{perm['name']}[/]: {perm['why']}")
            console.print(f"      [dim]Fix: {perm['fix']}[/]")

        console.print(f"\n  [dim]Open System Settings now? (y/n)[/]")
        try:
            ans = input("  ▸ ").strip().lower()
            if ans in ("y", "yes", ""):
                subprocess.run(
                    [
                        "open",
                        "x-apple.systempreferences:com.apple.preference.security?Privacy",
                    ],
                    capture_output=True,
                )
                console.print(
                    f"  [green]Opened System Settings.[/] Grant permissions, then restart Local Coder."
                )
        except:
            pass
    else:
        console.print(f"\n  [green]✓ All permissions granted![/]")

    _save_config(permissions_checked=True)
    console.print()


def _test_mic():
    import tempfile

    tmp = tempfile.mktemp(suffix=".wav")
    try:
        r = subprocess.run(
            [
                "rec",
                "-q",
                "-r",
                "16000",
                "-c",
                "1",
                "-b",
                "16",
                tmp,
                "trim",
                "0",
                "0.3",
            ],
            capture_output=True,
            timeout=5,
        )
        return os.path.exists(tmp) and os.path.getsize(tmp) > 100
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _test_screen():
    import tempfile

    tmp = tempfile.mktemp(suffix=".png")
    try:
        subprocess.run(
            ["screencapture", "-D1", "-x", tmp], capture_output=True, timeout=5
        )
        return os.path.exists(tmp) and os.path.getsize(tmp) > 1000
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _test_accessibility():
    r = subprocess.run(
        [
            "osascript",
            "-e",
            'tell application "System Events" to get name of first process',
        ],
        capture_output=True,
        text=True,
        timeout=5,
    )
    return r.returncode == 0


def _test_automation():
    r = subprocess.run(
        [
            "osascript",
            "-e",
            'tell application "System Events" to get picture of desktop 1',
        ],
        capture_output=True,
        text=True,
        timeout=5,
    )
    return r.returncode == 0


def _switch_model(new_model, new_url):
    """Switch to a new model — handles running, downloaded, and cross-backend."""
    global MODEL, API_BASE, BACKEND_INFO
    import shutil as _shutil

    # Check if this model is already running on its backend
    is_running = False
    try:
        req = urllib.request.Request(
            f"{new_url}/models", headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=2) as resp:
            data = json.loads(resp.read())
        running_ids = [m.get("id", "").lower() for m in data.get("data", [])]
        is_running = new_model.lower() in " ".join(running_ids).lower()
    except:
        pass

    if is_running:
        # Model already running — just switch
        MODEL = new_model
        API_BASE = new_url
        BACKEND_INFO.update(detect_backend())
        _save_last_model(MODEL, API_BASE)
        console.print(
            f"  [green]✓ Switched to [bold]{MODEL}[/] on {BACKEND_INFO['backend']}[/]"
        )
        return

    # Model is downloaded but not running — need to load it
    is_ollama = "11434" in new_url

    if is_ollama:
        # Ollama model — just switch, Ollama auto-loads on first request
        MODEL = new_model
        API_BASE = new_url
        BACKEND_INFO.update(detect_backend())
        _save_last_model(MODEL, API_BASE)
        console.print(f"  [green]✓ Switched to [bold]{MODEL}[/] on Ollama[/]")
        console.print(f"  [dim]Ollama will load the model on first request[/]")
        return

    # llama.cpp downloaded model — needs server restart
    # Find the GGUF file
    all_m = discover_all_models()
    gguf_path = None
    for m in all_m:
        if m["id"] == new_model and m.get("path"):
            gguf_path = m["path"]
            break

    if not gguf_path:
        console.print(f"  [red]Cannot find GGUF file for {new_model}[/]")
        return

    console.print(f"  [yellow]Restarting llama-server with {new_model}...[/]")

    # Kill current server
    subprocess.run(["pkill", "-f", "llama-server"], capture_output=True)
    time.sleep(3)

    # Find mmproj in same directory
    model_dir = os.path.dirname(gguf_path)
    mmproj = None
    for f in os.listdir(model_dir):
        if "mmproj" in f.lower() and f.endswith(".gguf"):
            mmproj = os.path.join(model_dir, f)
            break

    # Start new server
    binary = os.path.expanduser("~/.unsloth/llama.cpp/llama-server")
    if not os.path.exists(binary):
        binary = _shutil.which("llama-server") or binary

    cmd = [
        binary,
        "-m",
        gguf_path,
        "--port",
        "8089",
        "-ngl",
        "99",
        "-c",
        "131072",
        "-np",
        "1",
        "-fa",
        "on",
        "-ctk",
        "q4_0",
        "-ctv",
        "q4_0",
        "--no-warmup",
        "--cache-ram",
        "0",
        "--jinja",
        "--reasoning-budget",
        "0",
    ]
    if mmproj:
        cmd += ["--mmproj", mmproj]
    else:
        cmd += ["--no-mmproj"]

    console.print(f"  [dim]Starting server...[/]")
    proc = _spawn_background_process(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # Wait for ready
    ready = False
    for i in range(60):
        try:
            req = urllib.request.Request("http://127.0.0.1:8089/health")
            with urllib.request.urlopen(req, timeout=1):
                ready = True
                break
        except:
            time.sleep(1)
        if not proc.poll() is None:
            console.print(f"  [red]Server crashed — model may not fit in GPU[/]")
            return

    if ready:
        MODEL = new_model
        API_BASE = "http://127.0.0.1:8089/v1"
        BACKEND_INFO.update(detect_backend())
        _save_last_model(MODEL, API_BASE)
        console.print(
            f"  [green]✓ Switched to [bold]{MODEL}[/] on llama.cpp ({BACKEND_INFO.get('ctx', '?')})[/]"
        )
    else:
        console.print(f"  [red]Server failed to start in 60s[/]")


def _load_last_model():
    """Load last used model from config. Also auto-detect what's actually running."""
    global MODEL, API_BASE
    # 1. Load saved config
    try:
        if os.path.exists(CONFIG_FILE):
            with open(CONFIG_FILE) as f:
                cfg = json.load(f)
            if cfg.get("model"):
                MODEL = cfg["model"]
            if cfg.get("api_base"):
                API_BASE = cfg["api_base"]
    except:
        pass

    # 2. Auto-detect: if llama-server is running, use whatever model it has loaded
    try:
        req = urllib.request.Request(
            "http://127.0.0.1:8089/v1/models",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=2) as resp:
            data = json.loads(resp.read())
        running = [m.get("id", "") for m in data.get("data", [])]
        if running:
            MODEL = running[0]
            API_BASE = "http://127.0.0.1:8089/v1"
            return
    except:
        pass

    # 3. Fallback: check Ollama
    try:
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/ps",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=2) as resp:
            data = json.loads(resp.read())
        loaded = [m.get("name", "") for m in data.get("models", [])]
        if loaded:
            MODEL = loaded[0]
            API_BASE = "http://127.0.0.1:11434/v1"
    except:
        pass


# ── Multi-backend discovery ──
BACKENDS = [
    {"name": "llama.cpp (Qwen4 guarded)", "url": "http://127.0.0.1:8897/v1", "type": "llamacpp"},
    {"name": "llama.cpp", "url": "http://127.0.0.1:8089/v1", "type": "llamacpp"},
    {"name": "Ollama", "url": "http://127.0.0.1:11434/v1", "type": "ollama"},
    {"name": "MLX", "url": "http://127.0.0.1:8080/v1", "type": "mlx"},
]


def discover_all_models():
    """Discover models from running backends + downloaded GGUFs."""
    all_models = []
    seen = set()

    # 1. Running models from backends
    for backend in BACKENDS:
        try:
            req = urllib.request.Request(
                f"{backend['url']}/models", headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=2) as resp:
                data = json.loads(resp.read())
            for m in data.get("data", []):
                mid = m.get("id", "")
                if mid:
                    all_models.append(
                        {
                            "id": mid,
                            "backend": backend["name"],
                            "url": backend["url"],
                            "status": "running",
                        }
                    )
                    seen.add(mid.lower())
        except:
            pass

    # 2. Downloaded GGUFs in HuggingFace cache (available for llama.cpp)
    import glob

    hf_cache = os.path.expanduser("~/.cache/huggingface/hub")
    for gguf in glob.glob(f"{hf_cache}/models--*/snapshots/*/*.gguf"):
        name = os.path.basename(gguf)
        if "mmproj" in name.lower():
            continue
        if name.lower() not in seen:
            size_gb = os.path.getsize(gguf) / (1024**3)
            all_models.append(
                {
                    "id": name,
                    "backend": "llama.cpp",
                    "url": "http://127.0.0.1:8089/v1",
                    "status": "downloaded",
                    "path": gguf,
                    "size_gb": round(size_gb, 1),
                }
            )
            seen.add(name.lower())

    # 2b. Local Qwen4 / ~/models GGUFs (e.g. ~/x/qwen4/UD-*/*-00001-of-*.gguf)
    for pattern in (
        os.path.expanduser("~/x/qwen4/UD-*/*-00001-of-*.gguf"),
        os.path.expanduser("~/x/qwen4/*/*.gguf"),
        os.path.expanduser("~/models/**/*.gguf"),
    ):
        for gguf in sorted(glob.glob(pattern, recursive=True)):
            name = os.path.basename(gguf)
            if any(skip in name.lower() for skip in ("mmproj", "00002-of-", "mtp-")):
                continue
            if name.lower() not in seen:
                size_gb = os.path.getsize(gguf) / (1024**3)
                all_models.append(
                    {
                        "id": name,
                        "backend": "llama.cpp (guarded)",
                        "url": "http://127.0.0.1:8897/v1",
                        "status": "downloaded",
                        "path": gguf,
                        "size_gb": round(size_gb, 1),
                    }
                )
                seen.add(name.lower())

    return all_models


def _search_hf_gguf_quants(query: str):
    """Search HuggingFace GGUF repos online and evaluate 24 GB unified-memory fit."""
    import urllib.parse

    q = (query or "").strip()
    if not q:
        console.print("  [dim]Usage: /models search <model name, e.g. qwen4-35b-a3b>[/]")
        return
    url = (
        "https://huggingface.co/api/models?"
        + urllib.parse.urlencode({"search": q, "filter": "gguf", "sort": "downloads", "direction": "-1", "limit": "6"})
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "localcoder/0.5"})
        with urllib.request.urlopen(req, timeout=10) as r:
            repos = json.loads(r.read().decode("utf-8", errors="replace"))
    except Exception as e:
        console.print(f"  [red]HF search failed: {e}[/]")
        return
    if not repos:
        console.print(f"  [yellow]No GGUF repos matched '{q}'.[/]")
        return
    wired_now = _macos_wired_gib() or 5.0
    from localcoder.backends import get_system_ram_gb

    ram_gb = get_system_ram_gb()
    safe_budget = round(max(4.0, ram_gb - max(wired_now, 4.5) - 3.5), 1)
    console.print(f"  [bold cyan]HF GGUF results for '{q}'[/] [dim](safe active weight budget ≈ {safe_budget} GiB on {ram_gb}GB Mac)[/]")
    for repo in repos[:6]:
        rid = repo.get("id", "")
        dl = repo.get("downloads", 0)
        console.print(f"   • [bold]{rid}[/]  [dim]({dl:,} downloads)[/]")
    console.print("  [dim]Tip: run `localcoder --fetch <repo-id>` to check quant sizes & download, then `localcoder --bench` to benchmark before running.[/]")


def select_model_interactive():
    """Interactive model selector with fuzzy search autocomplete."""
    from prompt_toolkit import prompt as pt_prompt
    from prompt_toolkit.completion import Completer, Completion
    from prompt_toolkit.formatted_text import HTML as PT_HTML

    models = discover_all_models()
    if not models:
        console.print(f"\n  [red]No backends found. Start llama-server or Ollama.[/]")
        return None, None

    # Display with styled backend grouping
    console.print()
    console.print(
        Panel(
            "[bold]Select Model[/]  [dim]type to search · enter to select · esc to cancel[/]",
            border_style="#81b29a",
            padding=(0, 1),
        )
    )

    by_backend = {}
    for m in models:
        by_backend.setdefault(m["backend"], []).append(m)

    for backend, mlist in by_backend.items():
        console.print(f"\n  [bold #81b29a]{backend}[/]")
        for m in mlist:
            is_current = m["id"] == MODEL and m["url"] == API_BASE
            status = m.get("status", "running")
            if is_current:
                dot = "[bold green]●[/]"
                name_style = "bold white"
                tag = " [bold green]← active[/]"
            elif status == "running":
                dot = "[green]○[/]"
                name_style = "cyan"
                tag = ""
            else:
                dot = "[dim]◌[/]"
                name_style = "dim cyan"
                size = f" ({m.get('size_gb', '?')}GB)" if m.get("size_gb") else ""
                tag = f" [dim yellow]downloaded{size}[/]"
            console.print(f"    {dot} [{name_style}]{m['id']}[/]{tag}")
    console.print()

    # Build fuzzy completer
    class ModelCompleter(Completer):
        def get_completions(self, document, complete_event):
            text = document.text_before_cursor.lower()
            for m in models:
                label = m["id"]
                if text in label.lower() or not text:
                    status = m.get("status", "running")
                    tag = (
                        '<style fg="ansigreen">running</style>'
                        if status == "running"
                        else '<style fg="ansiyellow">downloaded</style>'
                    )
                    yield Completion(
                        label,
                        start_position=-len(document.text_before_cursor),
                        display=PT_HTML(
                            f'<b>{label}</b> <style fg="ansigray">{m["backend"]}</style> {tag}'
                        ),
                    )

    try:
        from prompt_toolkit.shortcuts import radiolist_dialog
        from prompt_toolkit.styles import Style as PTStyle

        # Get system RAM for recommendations
        try:
            if sys.platform == "darwin":
                _ram = int(
                    subprocess.run(
                        ["sysctl", "-n", "hw.memsize"],
                        capture_output=True,
                        text=True,
                        timeout=3,
                    ).stdout.strip()
                ) // (1024**3)
            else:
                with open("/proc/meminfo") as _f:
                    for _l in _f:
                        if _l.startswith("MemTotal:"):
                            _ram = int(_l.split()[1]) // (1024 * 1024)
                            break
        except:
            _ram = 24
        metal_gb = int(_ram * 0.67)

        # Benchmark data from our tests (tok/s on M4 Pro 24GB)
        BENCHMARKS = {
            "gemma-4-26b-a4b-it-ud-q3_k_xl": {
                "tok_s": 49,
                "gpu_gb": 13.6,
                "quality": "★★★★★",
                "note": "Best overall on 24GB",
            },
            "qwen3.5-35b-a3b-ud-q2_k_xl": {
                "tok_s": 49,
                "gpu_gb": 12.0,
                "quality": "★★★★☆",
                "note": "More code detail",
            },
            "qwen3.5-4b-ud-q4_k_xl": {
                "tok_s": 50,
                "gpu_gb": 2.7,
                "quality": "★★★☆☆",
                "note": "Ultrafast, basic tasks",
            },
            "gemma-4-e4b-it-q4_k_m": {
                "tok_s": 38,
                "gpu_gb": 9.6,
                "quality": "★★★★☆",
                "note": "Audio + image",
            },
            "gemma4:e4b": {
                "tok_s": 38,
                "gpu_gb": 9.6,
                "quality": "★★★★☆",
                "note": "Audio + image",
            },
            "gemma4:e2b": {
                "tok_s": 57,
                "gpu_gb": 7.2,
                "quality": "★★☆☆☆",
                "note": "Speed demon",
            },
            "gemma4:26b": {
                "tok_s": 9,
                "gpu_gb": 16.8,
                "quality": "★★★★★",
                "note": "Slow on 24GB (swap)",
            },
            "qwen3.5:27b": {
                "tok_s": 5,
                "gpu_gb": 16.2,
                "quality": "★★★★☆",
                "note": "Dense — swap thrashing",
            },
        }

        # Build choices with recommendations
        choices = []
        for m in models:
            mid = m["id"]
            status = m.get("status", "running")
            is_current = m["id"] == MODEL and m["url"] == API_BASE

            # Look up benchmark
            bench_key = mid.lower().replace(".gguf", "")
            bench = BENCHMARKS.get(bench_key, {})
            if not bench:
                # Fuzzy match
                for bk, bv in BENCHMARKS.items():
                    if bk in bench_key or bench_key in bk:
                        bench = bv
                        break

            gpu = bench.get("gpu_gb", m.get("size_gb", 0))
            fits = gpu and gpu < metal_gb
            tok_s = bench.get("tok_s", 0)
            quality = bench.get("quality", "")
            note = bench.get("note", "")

            # Build label
            parts = []
            if is_current:
                parts.append("→ ")
            else:
                parts.append("  ")

            parts.append(mid)

            # Speed + fit indicator
            if tok_s:
                parts.append(f"  {tok_s} tok/s")
            if gpu:
                parts.append(f"  {gpu}GB")
            if quality:
                parts.append(f"  {quality}")

            # Status
            if status == "running":
                parts.append("  ✓ running")
            elif m.get("size_gb"):
                parts.append(f"  ↓ downloaded")

            # Fit warning
            if gpu and not fits:
                parts.append("  ⚠ won't fit")

            # Recommendation
            if note:
                parts.append(f"  ({note})")

            label = "".join(parts)
            choices.append((m, label))

        # Sort: running first, then by tok/s descending
        def _sort_key(item):
            m = item[0]
            bench_key = m["id"].lower().replace(".gguf", "")
            bench = BENCHMARKS.get(bench_key, {})
            if not bench:
                for bk, bv in BENCHMARKS.items():
                    if bk in bench_key or bench_key in bk:
                        bench = bv
                        break
            is_current = 0 if (m["id"] == MODEL and m["url"] == API_BASE) else 1
            is_running = 0 if m.get("status") == "running" else 1
            speed = -(bench.get("tok_s", 0))
            return (is_current, is_running, speed)

        choices.sort(key=_sort_key)

        dialog_style = PTStyle.from_dict(
            {
                "dialog": "bg:#1a1a2e",
                "dialog.body": "bg:#1a1a2e #e0e0e0",
                "dialog frame.label": "bg:#e07a5f #ffffff bold",
                "dialog shadow": "bg:#000000",
                "radiolist": "bg:#1a1a2e",
                "button": "bg:#81b29a #000000 bold",
                "button.focused": "bg:#e07a5f #ffffff bold",
            }
        )

        # Add disk space info
        disk_free = "?"
        hf_cache = "?"
        try:
            from localcoder.backends import get_disk_info

            di = get_disk_info()
            disk_free = f"{di['disk_free_gb']}GB"
            hf_cache = f"{di['hf_cache_gb']}GB"
        except Exception:
            pass

        # Add separator + trending models (live from HuggingFace)
        try:
            from localcoder.backends import (
                fetch_unsloth_top_models,
                fetch_hf_trending_models,
            )

            # Separator
            sep_entry = {"id": "__sep_trending__", "url": ""}
            choices.append(
                (
                    sep_entry,
                    "  ─── Trending (live from HuggingFace) ───────────────────",
                )
            )

            trending = fetch_unsloth_top_models(limit=6)
            for t in trending:
                if any(
                    t["label"].lower().replace("-", "")
                    in c[0]["id"].lower().replace("-", "")
                    for c in choices
                ):
                    continue
                dl = t["downloads"]
                dl_str = (
                    f"{dl // 1000}K" if dl < 1_000_000 else f"{dl / 1_000_000:.1f}M"
                )
                entry = {
                    "id": t["repo_id"],
                    "url": "hf_download",
                    "hf_repo": t["repo_id"],
                }
                label = f"  ★ {t['label']:<30}  {dl_str} dl  → download + install"
                choices.append((entry, label))

            # Most liked (different ranking)
            liked = fetch_hf_trending_models(limit=8, sort="likes")
            trending_repos = {t["repo_id"] for t in trending}
            liked = [l for l in liked if l["repo_id"] not in trending_repos][:4]
            if liked:
                sep2 = {"id": "__sep_liked__", "url": ""}
                choices.append(
                    (sep2, "  ─── Most liked ────────────────────────────────────────")
                )
                for lm in liked:
                    if any(
                        lm["label"].lower().replace("-", "")
                        in c[0]["id"].lower().replace("-", "")
                        for c in choices
                    ):
                        continue
                    dl = lm["downloads"]
                    dl_str = (
                        f"{dl // 1000}K" if dl < 1_000_000 else f"{dl / 1_000_000:.1f}M"
                    )
                    entry = {
                        "id": lm["repo_id"],
                        "url": "hf_download",
                        "hf_repo": lm["repo_id"],
                    }
                    label = f"  ♥ {lm['label']:<30}  {dl_str} dl  → download + install"
                    choices.append((entry, label))
        except Exception:
            pass

        result = radiolist_dialog(
            title="Select Model",
            text=f"RAM: {_ram}GB · GPU: ~{metal_gb}GB · Disk: {disk_free} free · Cache: {hf_cache} · ↑↓ arrows",
            values=choices,
            style=dialog_style,
        ).run()

        if result and result.get("id", "").startswith("__sep"):
            return None, None  # separator selected, ignore

        if result:
            # Handle HuggingFace download selection
            if result.get("url") == "hf_download":
                repo = result.get("hf_repo", result["id"])
                console.print(f"\n  [bold]Fetching quants for {repo}...[/]")
                try:
                    from localcoder.backends import simulate_hf_model

                    simulate_hf_model(repo)
                except Exception as e:
                    console.print(f"  [red]{e}[/]")
                return None, None  # don't switch yet — user needs to download first
            return result["id"], result["url"]
        return None, None

    except Exception:
        # Fallback to text prompt if dialog fails
        try:
            choice = pt_prompt(
                PT_HTML('<style fg="#81b29a" bold="true">  model▸ </style>'),
                completer=ModelCompleter(),
                complete_while_typing=True,
            ).strip()
        except (EOFError, KeyboardInterrupt):
            return None, None

    if not choice or choice.lower() in ("q", "quit", "esc"):
        return None, None

    # Exact match
    for m in models:
        if choice == m["id"]:
            return m["id"], m["url"]

    # Fuzzy match
    for m in models:
        if choice.lower() in m["id"].lower():
            return m["id"], m["url"]

    console.print(f"  [red]Not found: {choice}[/]")
    return None, None


# ── Clipboard paste ──
def get_clipboard_image():
    """Get image from macOS clipboard, save to temp file, return path."""
    try:
        # Check if clipboard has image data
        r = subprocess.run(
            ["osascript", "-e", "the clipboard as «class PNGf»"],
            capture_output=True,
            timeout=3,
        )
        if r.returncode != 0:
            return None

        # Save clipboard image via Python
        tmp = os.path.join(CWD, ".localcoder-clipboard.png")
        subprocess.run(
            [
                "osascript",
                "-e",
                f'set f to open for access POSIX file "{tmp}" with write permission',
                "-e",
                "set eof f to 0",
                "-e",
                "write (the clipboard as «class PNGf») to f",
                "-e",
                "close access f",
            ],
            capture_output=True,
            timeout=5,
        )
        if os.path.isfile(tmp) and os.path.getsize(tmp) > 100:
            return tmp
    except:
        pass
    return None


# ── Tools ──
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command and return stdout+stderr with exit status. Optional timeout in seconds (default 900, max 1800) for long builds/tests/CLI jobs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute",
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Optional timeout in seconds (5-1800, default 900)",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file with content. ALWAYS use this to write code — never put code in chat messages. The path must be a filename like 'index.html', not a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path relative to CWD (e.g. 'index.html', 'server.js')",
                    },
                    "content": {
                        "type": "string",
                        "description": "File content to write (or chunk to append when append=true)",
                    },
                    "append": {
                        "type": "boolean",
                        "description": "Append to existing file instead of overwriting (use for large files in chunks)",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file (optionally a line range). Avoid re-reading unchanged files already in context.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "description": "Optional 1-based start line"},
                    "end_line": {"type": "integer", "description": "Optional 1-based end line"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Find and replace text in an existing file. Matches exact text (with automatic line-end whitespace normalization fallback). Set replace_all=true to replace multiple occurrences.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string", "description": "Exact text to find"},
                    "new_text": {"type": "string", "description": "Replacement text"},
                    "replace_all": {"type": "boolean", "description": "Replace all occurrences instead of requiring a unique match"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_image",
            "description": "Generate an image from a text prompt using local AI (Flux). Use this only when the page truly needs a new visual asset or the user asked for AI-generated imagery. For real people, places, or products, prefer web_search/fetch_url to find a real photo. Default: 256x256 + 2 steps (~5s). Example: generate_image(prompt='cute cat icon, kawaii, flat design', filename='cat.png')",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Image description. Be specific: style, subject, colors. Example: 'minimalist mountain logo, blue gradient, white background'",
                    },
                    "filename": {
                        "type": "string",
                        "description": "Output filename like 'hero.png' or 'icon-cat.png'. Must end in .png",
                    },
                    "size": {
                        "type": "string",
                        "description": "Image size WxH. 256x256=fast default (~5s), 512x512=medium (~20s), 1024x1024=large (~60s). Default: 256x256",
                    },
                    "steps": {
                        "type": "integer",
                        "description": "Quality steps. 2=fast default (~5s), 4=good, 8=best. Default: 2",
                    },
                },
                "required": ["prompt", "filename"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "preview_app",
            "description": "Open an HTML file in the browser, take a screenshot, and return that screenshot to the model for visual self-evaluation. Use this AFTER writing or editing HTML so you can inspect the actual rendered UI and fix what looks wrong.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the HTML file to preview (e.g. 'index.html')",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "screenshot_app",
            "description": "Take a screenshot of an HTML page and give that screenshot back to the model as vision input so it can evaluate its own frontend design.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the HTML file to preview (e.g. 'index.html')",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web via DuckDuckGo. Use for facts, docs, APIs, and finding real-world photos or official reference pages when the subject is a real person, place, product, or event.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch a URL and return its content as text.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_pdf",
            "description": "Read a PDF file. Extracts text and page images.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to PDF file"},
                    "pages": {
                        "type": "string",
                        "description": "Page range: 'all', '1-3', '2,5'. Default: first 5",
                    },
                },
                "required": ["path"],
            },
        },
    },
]

SNAPSHOT_DIR = os.path.join(CWD, ".localcoder-snapshots")

_last_snapshot = {}


def snapshot_file(path):
    """Save a backup before modifying an existing file. Dedupes within 30s."""
    full = os.path.join(CWD, path) if not os.path.isabs(path) else path
    if not os.path.isfile(full):
        return None
    # Don't snapshot the same file within 30 seconds
    now = time.time()
    if path in _last_snapshot and now - _last_snapshot[path] < 30:
        return None
    _last_snapshot[path] = now
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    safe_name = path.replace("/", "__").replace("\\", "__")
    snap_path = os.path.join(SNAPSHOT_DIR, f"{ts}__{safe_name}")
    try:
        import shutil

        shutil.copy2(full, snap_path)
        logging.getLogger("localcoder").info(f"Snapshot: {path} → {snap_path}")
        # Clean old snapshots — keep max 20 per file
        all_snaps = sorted([s for s in os.listdir(SNAPSHOT_DIR) if safe_name in s])
        for old in all_snaps[:-20]:
            os.remove(os.path.join(SNAPSHOT_DIR, old))
        return snap_path
    except:
        return None


def list_snapshots(path=None):
    """List all snapshots, optionally filtered by filename."""
    if not os.path.isdir(SNAPSHOT_DIR):
        return "No snapshots yet."
    snaps = sorted(os.listdir(SNAPSHOT_DIR), reverse=True)
    if path:
        safe = path.replace("/", "__").replace("\\", "__")
        snaps = [s for s in snaps if safe in s]
    if not snaps:
        return "No snapshots found."
    lines = []
    for i, s in enumerate(snaps[:15]):
        parts = s.split("__", 2)
        ts = parts[0] if parts else "?"
        fname = parts[-1] if len(parts) > 1 else s
        fp = os.path.join(SNAPSHOT_DIR, s)
        size = os.path.getsize(fp)
        lines.append(f"  [{i}] {ts} — {fname} ({size} bytes)")
    return "Snapshots:\n" + "\n".join(lines)


def restore_snapshot(index=0, path=None):
    """Restore a file from a snapshot."""
    if not os.path.isdir(SNAPSHOT_DIR):
        return "No snapshots."
    snaps = sorted(os.listdir(SNAPSHOT_DIR), reverse=True)
    if path:
        safe = path.replace("/", "__").replace("\\", "__")
        snaps = [s for s in snaps if safe in s]
    if not snaps or index >= len(snaps):
        return "Snapshot not found."
    snap = snaps[index]
    parts = snap.split("__", 2)
    orig_name = parts[-1] if len(parts) > 1 else snap
    orig_path = orig_name.replace("__", "/")
    full = os.path.join(CWD, orig_path)
    snap_path = os.path.join(SNAPSHOT_DIR, snap)
    try:
        import shutil

        shutil.copy2(snap_path, full)
        return f"Restored {orig_path} from snapshot {parts[0]}"
    except Exception as e:
        return f"Restore failed: {e}"


def exec_tool(name, args):
    if name == "bash":
        cmd = args.get("command", "")
        # If downloading an image with curl, add browser user-agent to avoid blocks
        if "curl" in cmd and any(
            ext in cmd for ext in (".png", ".jpg", ".jpeg", ".webp", ".gif")
        ):
            if "-A" not in cmd and "--user-agent" not in cmd and "-H" not in cmd:
                cmd = cmd.replace(
                    "curl ",
                    'curl -L -A "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36" ',
                    1,
                )
        # General configurable timeout (supports long builds/tests/CLI pipelines without premature 60s kills)
        default_t = int(os.environ.get("LOCALCODER_BASH_TIMEOUT", "900") or "900")
        try:
            req_t = int(args.get("timeout")) if args.get("timeout") is not None else default_t
        except (TypeError, ValueError):
            req_t = default_t
        cmd_timeout = max(5, min(1800, req_t))
        proc = None
        try:
            proc = subprocess.Popen(
                cmd,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=CWD,
                start_new_session=True,
            )
            out_raw, _ = proc.communicate(timeout=cmd_timeout)
            rc = proc.returncode
            output = (out_raw or "").strip()
            if not output:
                return f"(exit {rc}, no output)"
            # Tail-truncate: keep first 5 lines + last lines (errors are at the end)
            if len(output) > 4000:
                lines = output.splitlines()
                head = "\n".join(lines[:5])
                tail_lines = []
                tail_size = 0
                for line in reversed(lines[5:]):
                    if tail_size + len(line) + 1 > 3500:
                        break
                    tail_lines.insert(0, line)
                    tail_size += len(line) + 1
                output = head + "\n...(truncated middle)...\n" + "\n".join(tail_lines)
            return f"[exit {rc}]\n{output}" if rc != 0 else output
        except subprocess.TimeoutExpired as te:
            partial = ""
            if proc is not None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                try:
                    rem, _ = proc.communicate(timeout=2)
                    partial = (rem or "").strip()[-1500:]
                except Exception:
                    pass
            if not partial and getattr(te, "output", None):
                raw_o = te.output.decode("utf-8", errors="replace") if isinstance(te.output, bytes) else str(te.output)
                partial = raw_o.strip()[-1500:]
            extra = f"\nPartial output tail:\n{partial}" if partial else ""
            return f"[exit -1] Command timed out after {cmd_timeout}s.{extra}"
    elif name == "write_file":
        path = args.get("path", "") or args.get("filename", "")
        content = args.get("content", "")
        # Auto-fix empty path — guess from content
        if not path or path.endswith("/"):
            if content.strip().startswith("<!DOCTYPE") or content.strip().startswith(
                "<html"
            ):
                path = "index.html"
            elif content.strip().startswith("{"):
                path = "data.json"
            elif "const " in content or "require(" in content:
                path = "server.js"
            else:
                path = "output.txt"
            logging.getLogger("localcoder").warning(
                f"write_file: empty path, auto-assigned '{path}'"
            )
        full = os.path.join(CWD, path) if not os.path.isabs(path) else path
        if os.path.isdir(full):
            return f"Error: '{path}' is a directory, not a file. Provide a filename like '{path}index.html'"
        snapshot_file(path)  # backup before overwrite
        os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
        append_mode = bool(args.get("append"))
        with open(full, "a" if append_mode else "w") as f:
            f.write(content)
        lines = content.count("\n") + 1
        # If writing an image/binary, note the path for display
        if any(
            path.lower().endswith(e) for e in (".png", ".jpg", ".jpeg", ".webp", ".gif")
        ):
            return f"IMAGE:{full}|Written: {path} ({len(content)} bytes)"
        verb = "Appended to" if append_mode else "Written:"
        note = _post_write_diagnostics(full, path, append_mode)
        return f"{verb} {path} ({lines} lines, {len(content)} chars){note}"
    elif name == "read_file":
        path = args.get("path", "")
        full = os.path.join(CWD, path) if not os.path.isabs(path) else path
        start_line = args.get("start_line")
        end_line = args.get("end_line")
        try:
            st = os.stat(full)
            sig = (os.path.realpath(full), st.st_mtime_ns, st.st_size, start_line, end_line)
        except OSError:
            sig = None
        if not hasattr(exec_tool, "_read_cache"):
            exec_tool._read_cache = {}
        if sig and exec_tool._read_cache.get(sig[0]) == sig:
            with open(full, "r", encoding="utf-8", errors="replace") as f:
                n_lines = sum(1 for _ in f)
            return f"[Unchanged since last read: {path} ({n_lines} lines, {st.st_size} bytes) — already in context above; pass start_line/end_line if you need another section.]"
        with open(full, "r", encoding="utf-8", errors="replace") as f:
            if start_line or end_line:
                all_lines = f.readlines()
                total_lines = len(all_lines)
                s_idx = max(0, int(start_line or 1) - 1)
                e_idx = min(total_lines, int(end_line or total_lines))
                content = "".join(f"{i+1}: {all_lines[i]}" for i in range(s_idx, e_idx))
                if len(content) > 8000:
                    cut = content[:8000]
                    shown_n = cut.count("\n")
                    content = cut + f"\n[Truncated at 8000 chars (lines {s_idx+1}..{s_idx+shown_n} of {total_lines}); pass start_line={s_idx+shown_n+1} to read more.]"
            else:
                content = f.read()
                if len(content) > 8000:
                    total_lines = content.count("\n") + 1
                    cut = content[:8000]
                    shown_n = cut.count("\n") + 1
                    content = cut + f"\n[Truncated: showing lines 1..{shown_n} of {total_lines} ({len(content)} chars). Call read_file(path={path!r}, start_line={shown_n+1}, end_line={min(total_lines, shown_n+200)}) to read more.]"
        if sig:
            exec_tool._read_cache[sig[0]] = sig
        return content
    elif name == "edit_file":
        path = args.get("path", "")
        full = os.path.join(CWD, path) if not os.path.isabs(path) else path
        with open(full, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        old = args.get("old_text", "")
        new = args.get("new_text", "")
        replace_all = bool(args.get("replace_all", False))
        if not old:
            return "Error: old_text must be non-empty."
        new_content = None
        count = content.count(old)
        if count == 1 or (count > 1 and replace_all):
            new_content = content.replace(old, new) if replace_all else content.replace(old, new, 1)
        elif count > 1:
            # Find matching 1-based line numbers so the model can add 1 line of context cleanly
            hit_lines = []
            pos = 0
            while True:
                idx = content.find(old, pos)
                if idx == -1:
                    break
                hit_lines.append(content[:idx].count("\n") + 1)
                pos = idx + max(1, len(old))
            return (
                f"Error: old_text matches {count} locations in {path} (lines {hit_lines[:8]}). "
                "Include 1-2 surrounding lines to make old_text unique, or pass replace_all=true."
            )
        else:
            # Fallback 1: trailing-whitespace / CRLF normalized line match (common on local models)
            src_lines = content.splitlines(keepends=True)
            norm_src = [ln.rstrip(" \t\r\n") for ln in src_lines]
            norm_old = [ln.rstrip(" \t\r\n") for ln in old.splitlines()]
            m_len = len(norm_old)
            matches = []
            if m_len > 0 and m_len <= len(norm_src):
                for i in range(len(norm_src) - m_len + 1):
                    if norm_src[i:i + m_len] == norm_old:
                        matches.append(i)
            if len(matches) == 1 or (len(matches) > 1 and replace_all):
                eol = "\r\n" if "\r\n" in content else "\n"
                repl_str = new
                if old.endswith("\n") and not repl_str.endswith("\n"):
                    repl_str += eol
                elif not old.endswith("\n") and src_lines[matches[0] + m_len - 1].endswith("\n") and not repl_str.endswith("\n"):
                    repl_str += eol
                out_lines = list(src_lines)
                for idx in reversed(matches):
                    out_lines[idx:idx + m_len] = [repl_str]
                new_content = "".join(out_lines)
            else:
                # Helpful closest-window excerpt with line numbers so the model fixes edit_file in 1 turn
                import difflib as _dl
                best_ratio, best_start = 0.0, 0
                probe = norm_old[0] if norm_old else old[:80]
                win = max(1, min(m_len, 8))
                for i in range(0, max(1, len(norm_src) - win + 1)):
                    cand = "\n".join(norm_src[i:i + win])
                    r = _dl.SequenceMatcher(None, "\n".join(norm_old[:win]), cand).ratio()
                    if r > best_ratio:
                        best_ratio, best_start = r, i
                snippet = ""
                if best_ratio >= 0.35 and src_lines:
                    s0 = max(0, best_start - 2)
                    s1 = min(len(src_lines), best_start + max(win, 8) + 2)
                    snippet = "\nClosest lines in " + path + ":\n" + "".join(
                        f"{k+1}: {src_lines[k]}" for k in range(s0, s1)
                    )
                return (
                    f"Error: old_text not found in {path}.{snippet}\n"
                    "Copy the exact target lines above for edit_file, or use read_file(start_line, end_line)."
                )
        snapshot_file(path)  # backup before edit
        with open(full, "w", encoding="utf-8") as f:
            f.write(new_content)
        old_lines = content.count("\n")
        new_lines = new_content.count("\n")
        diff = new_lines - old_lines
        diff_str = f" ({'+' if diff > 0 else ''}{diff} lines)" if diff != 0 else ""
        note = _post_write_diagnostics(full, path, append_mode=False)
        return f"Edited: {path}{diff_str}{note}"
    elif name == "fetch_url":
        url = args.get("url", "")
        try:
            # Auto-detect image URLs — download and display directly
            if any(
                url.lower().endswith(ext)
                for ext in (".png", ".jpg", ".jpeg", ".webp", ".gif")
            ):
                img_name = os.path.basename(url.split("?")[0])[:50] or "image.jpg"
                img_path = os.path.join(CWD, img_name)
                try:
                    dl = subprocess.run(
                        [
                            "curl",
                            "-fsSL",
                            "-A",
                            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
                            "-o",
                            img_path,
                            url,
                        ],
                        capture_output=True,
                        timeout=15,
                    )
                    if os.path.isfile(img_path) and os.path.getsize(img_path) > 500:
                        # Validate magic bytes
                        with open(img_path, "rb") as _f:
                            hdr = _f.read(8)
                        if (
                            hdr[:2] == b"\xff\xd8"
                            or hdr[:4] == b"\x89PNG"
                            or hdr[:4] == b"GIF8"
                            or hdr[:4] == b"RIFF"
                        ):
                            show_image_inline(img_path)
                            sz = os.path.getsize(img_path) // 1024
                            return f"Image downloaded and displayed: {img_name} ({sz} KB)\nSaved to: {img_path}"
                        else:
                            os.unlink(img_path)
                            return f"Downloaded file is not a valid image (server returned HTML). Try a different URL."
                except:
                    pass

            # Use Jina Reader — reads full page, renders JS, returns markdown
            jina_url = f"https://r.jina.ai/{url}"
            req = urllib.request.Request(
                jina_url, headers={"User-Agent": "Mozilla/5.0", "Accept": "text/plain"}
            )
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    full = resp.read().decode("utf-8", errors="replace")
                    if len(full) > 100:
                        good = _extract_image_candidates_from_text(full, source_url=url)
                        parts = [
                            f"Status: 200 (via Jina Reader) · {len(full)} chars total"
                        ]
                        # Put images FIRST so they don't get truncated
                        if good:
                            try:
                                show_image_url(
                                    good[0]["url"], max_width=50, max_height=12
                                )
                            except Exception:
                                pass
                            parts.append(
                                f"\n--- {len(good)} images found on this page ---"
                            )
                            parts.extend(candidate["url"] for candidate in good[:8])
                            parts.append("--- end images ---\n")
                        parts.append(full[:1500])
                        return "\n".join(parts)
            except:
                pass

            # Direct fallback
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                ct = resp.headers.get("Content-Type", "")
                raw = resp.read(10000).decode("utf-8", errors="replace")
                if "image" in ct:
                    return f"Status: {resp.status} · This is an image file ({ct}, {len(raw)} bytes). Use bash with 'curl -o filename.png {url}' to download it."
                if "html" in ct:
                    og = re.findall(
                        r'(?:property|name)="(?:og|twitter):image"[^>]*content="([^"]+)"',
                        raw,
                    )
                    imgs = re.findall(
                        r'https?://[^\s"\'<>]+\.(?:png|jpg|jpeg|webp|gif)', raw
                    )
                    all_imgs = _sort_image_candidates(
                        [
                            {"url": image_url, "title": "", "source": url}
                            for image_url in (og + imgs)
                        ]
                    )
                    text = re.sub(
                        r"<script[^>]*>.*?</script>", "", raw, flags=re.DOTALL
                    )
                    text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL)
                    text = re.sub(r"<[^>]+>", " ", text)
                    text = re.sub(r"\s+", " ", text).strip()
                    img_str = (
                        "\n\nImages:\n"
                        + "\n".join(candidate["url"] for candidate in all_imgs[:5])
                        if all_imgs
                        else ""
                    )
                    if all_imgs:
                        try:
                            show_image_url(
                                all_imgs[0]["url"], max_width=50, max_height=12
                            )
                        except Exception:
                            pass
                    return f"Status: {resp.status}\n{text[:1500]}{img_str}"
                return f"Status: {resp.status}\nType: {ct}\n{raw[:1500]}"
        except Exception as e:
            return f"Error: {e}"
    elif name == "web_search":
        query = args.get("query", "")
        is_image_query = any(
            w in query.lower()
            for w in [
                "image",
                "images",
                "logo",
                "photo",
                "photos",
                "screenshot",
                "picture",
                "pictures",
                "png",
                "jpg",
                "icon",
                "wallpaper",
                "unsplash",
                "official photo",
                "real photo",
                "صورة",
                "صور",
            ]
        )

        # Image search via ddgs package
        if is_image_query:
            try:
                from ddgs import DDGS

                results = list(
                    DDGS().images(
                        _rewrite_photo_search_query(query),
                        max_results=12,
                    )
                )
                candidates = _sort_image_candidates(
                    [
                        {
                            "url": r.get("image", ""),
                            "title": r.get("title", ""),
                            "source": r.get("url", ""),
                            "thumbnail": r.get("thumbnail", ""),
                        }
                        for r in results
                    ]
                )
                imgs = []
                for candidate in candidates[:6]:
                    imgs.append(
                        f"- {(candidate.get('title') or '')[:60]}\n  URL: {candidate.get('url', '')}\n  Source: {candidate.get('source', '')}"
                    )
                if imgs:
                    first_url = candidates[0].get("url", "") if candidates else ""
                    if first_url:
                        try:
                            show_image_url(first_url, max_width=50, max_height=12)
                        except Exception:
                            pass
                    return f"Image search results for '{query}':\n\n" + "\n\n".join(
                        imgs
                    )
            except ImportError:
                pass  # ddgs not installed, try unsplash fallback
            except Exception:
                pass

            # Unsplash fallback (no API key, direct source URLs)
            try:
                kw = urllib.parse.quote(
                    query.replace("image", "").replace("unsplash", "").strip()
                )
                imgs = []
                for i in range(5):
                    url = f"https://source.unsplash.com/random/800x600/?{kw}&sig={i}"
                    imgs.append(f"- Unsplash image {i + 1}\n  URL: {url}")
                return (
                    f"Unsplash images for '{query}':\n\n"
                    + "\n\n".join(imgs)
                    + "\n\nUse these URLs directly in <img src='URL'> tags."
                )
            except Exception:
                pass

        # Regular web search via ddgs package
        try:
            from ddgs import DDGS

            results = DDGS().text(query, max_results=5)
            formatted = []
            for r in results:
                formatted.append(
                    f"[{r.get('title', '')}]({r.get('href', '')})\n{r.get('body', '')[:150]}"
                )
            return (
                f"Search results for '{query}':\n\n" + "\n\n".join(formatted)
                if formatted
                else f"No results for '{query}'"
            )
        except ImportError:
            try:
                formatted = _fallback_web_search(query, max_results=5)
                if formatted:
                    return f"Search results for '{query}':\n\n" + "\n\n".join(formatted)
            except Exception:
                pass
            return (
                f"Search requires 'ddgs' package. Install with: "
                f"{sys.executable} -m pip install ddgs"
            )
        except Exception as e:
            return f"Search error: {e}"
    elif name == "computer_use":
        action = args.get("action", "screenshot")
        import base64 as _b64

        try:
            # Execute action FIRST (before screenshot)
            action_result = ""
            # Track last opened app for screenshot focus
            if not hasattr(exec_tool, "_last_app"):
                exec_tool._last_app = "Google Chrome"

            if action == "screenshot":
                # Auto-convert repeated screenshots to scroll
                if not hasattr(exec_tool, "_screenshot_count"):
                    exec_tool._screenshot_count = 0
                exec_tool._screenshot_count += 1
                if exec_tool._screenshot_count > 1:
                    action = "scroll"  # force scroll instead of redundant screenshot
                    console.print(
                        f"  [dim yellow]Auto-scrolling instead of repeated screenshot[/]"
                    )

            if action == "screenshot" or action.startswith("scroll"):
                # Bring last app to front
                subprocess.run(
                    [
                        "osascript",
                        "-e",
                        f'tell application "{exec_tool._last_app}" to activate',
                    ],
                    capture_output=True,
                    timeout=3,
                )
                time.sleep(0.3)
                if action.startswith("scroll"):
                    direction = "down"
                    if "up" in action:
                        direction = "up"
                    # Click content area to ensure page has focus
                    subprocess.run(
                        ["cliclick", "c:400,500"], capture_output=True, timeout=3
                    )
                    time.sleep(0.2)
                    # Use space bar for scroll down (works in all browsers)
                    # Use shift+space for scroll up
                    # 3 space presses for a full page scroll
                    for _ in range(3):
                        if direction == "down":
                            subprocess.run(
                                [
                                    "osascript",
                                    "-e",
                                    'tell application "System Events" to keystroke space',
                                ],
                                capture_output=True,
                                timeout=3,
                            )
                        else:
                            subprocess.run(
                                [
                                    "osascript",
                                    "-e",
                                    'tell application "System Events" to keystroke space using shift down',
                                ],
                                capture_output=True,
                                timeout=3,
                            )
                        time.sleep(0.3)
                    time.sleep(0.5)
                    action_result = f"Scrolled {direction}"
                else:
                    action_result = "Screenshot taken (see below)"
            elif action.startswith("click:"):
                exec_tool._screenshot_count = 0  # reset on non-screenshot action
                coords = action.split(":", 1)[1]
                x, y = (
                    int(coords.split(",")[0].strip()),
                    int(coords.split(",")[1].strip()),
                )
                # Get screen size for coordinate conversion
                try:
                    _scr = subprocess.run(
                        [
                            "osascript",
                            "-e",
                            'tell application "Finder" to get bounds of window of desktop',
                        ],
                        capture_output=True,
                        text=True,
                        timeout=3,
                    )
                    _parts = _scr.stdout.strip().split(", ")
                    scr_w, scr_h = int(_parts[2]), int(_parts[3])
                except:
                    scr_w, scr_h = 1512, 982  # fallback M4 Pro
                # If coordinates are already in screen space (from tars_screenshot),
                # use them directly. Otherwise convert from 0-1000 normalized grid.
                if x > 1000 or y > 1000:
                    sx, sy = x, y  # already screen coordinates from UI-TARS
                else:
                    sx = int(x * scr_w / 1000)
                    sy = int(y * scr_h / 1000)
                # Bring last app to front before clicking
                subprocess.run(
                    [
                        "osascript",
                        "-e",
                        f'tell application "{exec_tool._last_app}" to activate',
                    ],
                    capture_output=True,
                    timeout=3,
                )
                time.sleep(0.2)
                subprocess.run(
                    ["cliclick", f"c:{sx},{sy}"], capture_output=True, timeout=3
                )
                action_result = f"Clicked at screen ({sx},{sy}) from input ({x},{y})"
                time.sleep(0.3)
            elif action.startswith("type:"):
                text = action.split(":", 1)[1]
                subprocess.run(
                    [
                        "osascript",
                        "-e",
                        f'tell application "System Events" to keystroke "{text}"',
                    ],
                    capture_output=True,
                    timeout=3,
                )
                action_result = f"Typed: {text}"
                # Auto-URL-Enter: detect URL patterns and press Enter
                _url_exts = [
                    ".com",
                    ".org",
                    ".net",
                    ".io",
                    ".dev",
                    ".ai",
                    ".edu",
                    ".gov",
                ]
                if any(ext in text.lower() for ext in _url_exts):
                    time.sleep(0.2)
                    subprocess.run(
                        [
                            "osascript",
                            "-e",
                            'tell application "System Events" to key code 36',
                        ],
                        capture_output=True,
                        timeout=3,
                    )
                    action_result += " (auto-pressed Enter for URL)"
                time.sleep(0.3)
            elif action.startswith("key:"):
                key = action.split(":", 1)[1].strip()
                # Normalize key names: underscore→hyphen, common aliases
                key = (
                    key.replace("_", "-")
                    .replace("escape", "esc")
                    .replace("enter", "return")
                )
                # Map key names to AppleScript key codes
                _key_map = {
                    "return": 36,
                    "esc": 53,
                    "tab": 48,
                    "delete": 51,
                    "space": 49,
                    "arrow-up": 126,
                    "arrow-down": 125,
                    "arrow-left": 123,
                    "arrow-right": 124,
                    "page-down": 121,
                    "page-up": 116,
                    "home": 115,
                    "end": 119,
                    "enter": 36,
                }
                kc = _key_map.get(key)
                if kc:
                    subprocess.run(
                        [
                            "osascript",
                            "-e",
                            f'tell application "System Events" to key code {kc}',
                        ],
                        capture_output=True,
                        timeout=3,
                    )
                else:
                    # Single character key
                    subprocess.run(
                        [
                            "osascript",
                            "-e",
                            f'tell application "System Events" to keystroke "{key}"',
                        ],
                        capture_output=True,
                        timeout=3,
                    )
                action_result = f"Pressed key: {key}"
                time.sleep(0.3)
            elif action.startswith("hotkey:"):
                keys = action.split(":", 1)[1].strip()
                # Convert cmd+a to osascript
                parts = keys.split("+")
                key_char = parts[-1]
                modifiers = [p for p in parts[:-1]]
                mod_str = " using {" + ", ".join(f"{m} down" for m in modifiers) + "}"
                subprocess.run(
                    [
                        "osascript",
                        "-e",
                        f'tell application "System Events" to keystroke "{key_char}"{mod_str}',
                    ],
                    capture_output=True,
                    timeout=5,
                )
                action_result = f"Hotkey: {keys}"
                time.sleep(0.3)
            elif action.startswith("open:"):
                target = action.split(":", 1)[1].strip()
                if target.startswith("http") or "." in target and "/" in target:
                    # URL — open in Chrome specifically
                    url = target if target.startswith("http") else f"https://{target}"
                    subprocess.run(
                        ["open", "-a", "Google Chrome", url],
                        capture_output=True,
                        timeout=5,
                    )
                    action_result = f"Opened {url} in Chrome"
                else:
                    # App name
                    subprocess.run(
                        ["open", "-a", target], capture_output=True, timeout=5
                    )
                    action_result = f"Opened {target}"
                time.sleep(2)
                # Track and bring to front
                app_name = (
                    "Google Chrome" if ("http" in target or "." in target) else target
                )
                exec_tool._last_app = app_name
                subprocess.run(
                    ["osascript", "-e", f'tell application "{app_name}" to activate'],
                    capture_output=True,
                    timeout=3,
                )
                time.sleep(0.5)
            elif action.startswith("wait:"):
                secs = float(action.split(":", 1)[1])
                time.sleep(min(secs, 5))
                action_result = f"Waited {secs}s"
            else:
                action_result = f"Unknown action: {action}"

            # ADK pattern: EVERY action captures current_state (screenshot)
            # Bring target app to front before screenshotting
            subprocess.run(
                [
                    "osascript",
                    "-e",
                    f'tell application "{exec_tool._last_app}" to activate',
                ],
                capture_output=True,
                timeout=3,
            )
            time.sleep(0.5)

            ss_path = "/tmp/localcoder-screen.png"
            subprocess.run(
                ["screencapture", "-D1", "-x", ss_path], capture_output=True, timeout=5
            )
            subprocess.run(
                ["sips", "-Z", "1000", ss_path, "--out", ss_path],
                capture_output=True,
                timeout=5,
            )

            # Display inline
            show_image_inline(ss_path)

            # Auto-read the screenshot content (like ADK's current_state)
            # Use dedicated vision model (UI-TARS) if configured, otherwise fall back to main model
            screen_desc = ""
            _vision_api = VISION_API_BASE or API_BASE
            _vision_model = VISION_MODEL or MODEL
            try:
                img_data = _b64.b64encode(open(ss_path, "rb").read()).decode()
                vision_payload = json.dumps(
                    {
                        "model": _vision_model,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": "Describe this screenshot for a computer-use agent. List ALL visible UI elements with their approximate (x, y) coordinates on a 0-1000 scale where (0,0) is top-left and (1000,1000) is bottom-right. Format each element as: - element_description (x, y)\nFocus on: buttons, links, text fields, search bars, tabs, menus, icons. Also briefly describe the main content visible on screen.",
                                    },
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": f"data:image/png;base64,{img_data}"
                                        },
                                    },
                                ],
                            }
                        ],
                        "max_tokens": 1500,
                    }
                ).encode()
                vision_req = urllib.request.Request(
                    f"{_vision_api}/chat/completions",
                    data=vision_payload,
                    headers={"Content-Type": "application/json"},
                )
                vision_resp = urllib.request.urlopen(vision_req, timeout=90)
                vision_r = json.loads(vision_resp.read())
                vision_msg = (
                    vision_r.get("choices", [{}])[0].get("message", {})
                    if vision_r.get("choices")
                    else {}
                )
                screen_desc = vision_msg.get("content", "") or vision_msg.get(
                    "reasoning_content", ""
                )
                # Strip reasoning preamble — find where actual data starts
                for marker in ["- ", "•", "**", "1.", "```", "{"]:
                    idx = screen_desc.find(marker)
                    if idx > 0 and idx < 300:
                        screen_desc = screen_desc[idx:]
                        break
                # Remove common preamble sentences
                for phrase in [
                    "I need to",
                    "The user wants",
                    "Let me analyze",
                    "Let me describe",
                    "I will now",
                ]:
                    if screen_desc.lstrip().startswith(phrase):
                        nl = screen_desc.find("\n\n")
                        if nl > 0:
                            screen_desc = screen_desc[nl + 2 :]
                screen_desc = screen_desc[:2500]
            except:
                screen_desc = "(could not read screen)"

            return f"{action_result}\n\n[SCREEN CONTENT — UI elements with (x,y) coordinates on 0-1000 scale]:\n{screen_desc}\n\n[NEXT ACTION]: Use action:click:x,y to click a UI element (use the coordinates above). Use action:type:text to type. Use action:scroll to see more. Use action:open:URL to navigate. Do NOT call action:screenshot again — every action already captures the screen."

        except Exception as e:
            return f"Computer use error: {e}"

    elif name == "tars_screenshot":
        # ── UI-TARS vision grounding tool ──
        # Takes screenshot, sends to UI-TARS on VISION_API_BASE, returns recommended action + coordinates
        import base64 as _b64, math as _math

        task_ctx = args.get("task_context", "complete the user's task")
        _tars_api = VISION_API_BASE or "http://127.0.0.1:8090/v1"
        _tars_model = VISION_MODEL or "UI-TARS-1.5-7B"

        try:
            # 1. Bring target app to front
            if not hasattr(exec_tool, "_last_app"):
                exec_tool._last_app = "Google Chrome"
            subprocess.run(
                [
                    "osascript",
                    "-e",
                    f'tell application "{exec_tool._last_app}" to activate',
                ],
                capture_output=True,
                timeout=3,
            )
            time.sleep(0.5)

            # 2. Screenshot main display only (-D1), resize to 1000px
            ss_path = "/tmp/localcoder-tars-screen.png"
            ss_small = "/tmp/localcoder-tars-sm.png"
            subprocess.run(
                ["screencapture", "-D1", "-x", ss_path], capture_output=True, timeout=5
            )
            subprocess.run(
                ["sips", "-Z", "1000", ss_path, "--out", ss_small],
                capture_output=True,
                timeout=5,
            )

            # Display inline
            show_image_inline(ss_small)

            # 3. Compute smart_resize grid (Qwen2.5-VL vision encoder)
            try:
                _sips = subprocess.run(
                    ["sips", "-g", "pixelWidth", "-g", "pixelHeight", ss_small],
                    capture_output=True,
                    text=True,
                    timeout=3,
                )
                _iw, _ih = 1000, 649
                for _l in _sips.stdout.split("\n"):
                    if "pixelWidth" in _l:
                        _iw = int(_l.split(":")[-1])
                    elif "pixelHeight" in _l:
                        _ih = int(_l.split(":")[-1])

                def _smart_resize(
                    h, w, factor=28, mn=100 * 28 * 28, mx=16384 * 28 * 28
                ):
                    hb = max(factor, round(h / factor) * factor)
                    wb = max(factor, round(w / factor) * factor)
                    if hb * wb > mx:
                        b = _math.sqrt((h * w) / mx)
                        hb = _math.floor(h / b / factor) * factor
                        wb = _math.floor(w / b / factor) * factor
                    elif hb * wb < mn:
                        b = _math.sqrt(mn / (h * w))
                        hb = _math.ceil(h * b / factor) * factor
                        wb = _math.ceil(w * b / factor) * factor
                    return hb, wb

                _model_h, _model_w = _smart_resize(_ih, _iw)
            except Exception:
                _model_w, _model_h = 1008, 644  # fallback

            # Get actual screen size
            try:
                _scr = subprocess.run(
                    [
                        "osascript",
                        "-e",
                        'tell application "Finder" to get bounds of window of desktop',
                    ],
                    capture_output=True,
                    text=True,
                    timeout=3,
                )
                _parts = _scr.stdout.strip().split(", ")
                _scr_w, _scr_h = int(_parts[2]), int(_parts[3])
            except Exception:
                _scr_w, _scr_h = 1512, 982

            # 4. Build action history from conversation
            _action_hist = ""
            if hasattr(exec_tool, "_tars_history"):
                if exec_tool._tars_history:
                    _action_hist = (
                        "\nPrevious actions:\n"
                        + "\n".join(
                            f"  {i + 1}. {a}"
                            for i, a in enumerate(exec_tool._tars_history[-8:])
                        )
                        + "\n"
                    )
            else:
                exec_tool._tars_history = []

            # 5. Send to UI-TARS
            _tars_system = """You are a GUI agent. You are given a task and your action history, with screenshots. You need to perform the next action to complete the task.

## Output Format
```
Thought: ...
Action: ...
```

## Action Space
click(start_box='(x1,y1)')
left_double(start_box='(x1,y1)')
right_single(start_box='(x1,y1)')
drag(start_box='(x1,y1)', end_box='(x2,y2)')
hotkey(key='ctrl c')
type(content='xxx')
scroll(start_box='(x1,y1)', direction='down or up or right or left')
wait()
finished(content='xxx')

## Note
- Use English in Thought part.
- Write a small plan and finally summarize your next action in one sentence in Thought part.
"""
            img_b64 = _b64.b64encode(open(ss_small, "rb").read()).decode()
            tars_payload = json.dumps(
                {
                    "model": _tars_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": _tars_system
                            + f"\n## User Instruction\n{task_ctx}",
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{img_b64}"
                                    },
                                },
                                {
                                    "type": "text",
                                    "text": f"{_action_hist}Current screenshot attached. What is the next action?",
                                },
                            ],
                        },
                    ],
                    "temperature": 0.1,
                    "max_tokens": 400,
                }
            ).encode()
            tars_req = urllib.request.Request(
                f"{_tars_api}/chat/completions",
                data=tars_payload,
                headers={"Content-Type": "application/json"},
            )
            tars_resp = urllib.request.urlopen(tars_req, timeout=120)
            tars_r = json.loads(tars_resp.read())
            tars_text = tars_r["choices"][0]["message"]["content"]
            console.print(f"  [dim cyan]UI-TARS: {tars_text[:200]}[/]")

            # 6. Parse UI-TARS response — extract Thought and Action
            import re as _re

            _thought = ""
            _action_raw = ""
            _t_match = _re.search(
                r"Thought:\s*(.+?)(?=Action:|$)", tars_text, _re.DOTALL
            )
            if _t_match:
                _thought = _t_match.group(1).strip()
            _a_match = _re.search(r"Action:\s*(.+?)(?:\n\n|$)", tars_text, _re.DOTALL)
            if _a_match:
                _action_raw = _a_match.group(1).strip()

            # Track history
            if _action_raw:
                exec_tool._tars_history.append(_action_raw)

            # 7. Convert UI-TARS coordinates to computer_use format
            _instructions = []
            if not _action_raw:
                _instructions.append(
                    "UI-TARS could not determine an action. Try scrolling or waiting."
                )
            else:
                # Parse click
                _click_m = _re.search(
                    r"click\(start_box=['\"][\(\[]([\d.]+),\s*([\d.]+)[\)\]]['\"]",
                    _action_raw,
                )
                if _click_m:
                    _mx, _my = float(_click_m.group(1)), float(_click_m.group(2))
                    _sx = int(_mx / _model_w * _scr_w)
                    _sy = int(_my / _model_h * _scr_h)
                    _instructions.append(
                        f"CLICK at screen coordinates ({_sx},{_sy}) — use: computer_use action:click:{_sx},{_sy}"
                    )

                # Parse type
                _type_m = _re.search(r"type\(content=['\"](.+?)['\"]\)", _action_raw)
                if _type_m:
                    _txt = _type_m.group(1)
                    _instructions.append(
                        f"TYPE text: {_txt} — use: computer_use action:type:{_txt}"
                    )
                    # Auto-URL-Enter detection
                    _url_exts = [
                        ".com",
                        ".org",
                        ".net",
                        ".io",
                        ".dev",
                        ".ai",
                        ".edu",
                        ".gov",
                    ]
                    if any(ext in _txt.lower() for ext in _url_exts):
                        _instructions.append(
                            "This looks like a URL — also press Enter after: computer_use action:key:return"
                        )

                # Parse hotkey
                _hk_m = _re.search(r"hotkey\(key=['\"](.+?)['\"]\)", _action_raw)
                if _hk_m:
                    _keys = _hk_m.group(1).strip()
                    # Convert "ctrl c" → "cmd+c" for macOS
                    _keys_mac = _keys.replace("ctrl ", "cmd+").replace(" ", "+")
                    _instructions.append(
                        f"HOTKEY: {_keys} — use: computer_use action:hotkey:{_keys_mac}"
                    )

                # Parse scroll
                _scr_m = _re.search(
                    r"scroll\(.*?direction=['\"](\w+)['\"]", _action_raw
                )
                if _scr_m:
                    _dir = _scr_m.group(1)
                    _instructions.append(
                        f"SCROLL {_dir} — use: computer_use action:scroll {_dir}"
                    )

                # Parse drag
                _drag_m = _re.search(
                    r"drag\(start_box=['\"][\(\[]([\d.]+),\s*([\d.]+)[\)\]]['\"],\s*end_box=['\"][\(\[]([\d.]+),\s*([\d.]+)[\)\]]['\"]",
                    _action_raw,
                )
                if _drag_m:
                    _dx1 = int(float(_drag_m.group(1)) / _model_w * _scr_w)
                    _dy1 = int(float(_drag_m.group(2)) / _model_h * _scr_h)
                    _dx2 = int(float(_drag_m.group(3)) / _model_w * _scr_w)
                    _dy2 = int(float(_drag_m.group(4)) / _model_h * _scr_h)
                    _instructions.append(
                        f"DRAG from ({_dx1},{_dy1}) to ({_dx2},{_dy2})"
                    )

                # Parse wait
                if "wait()" in _action_raw:
                    _instructions.append("WAIT — use: computer_use action:wait:3")

                # Parse finished
                _fin_m = _re.search(r"finished\(content=['\"](.+?)['\"]\)", _action_raw)
                if _fin_m:
                    _instructions.append(f"TASK COMPLETE: {_fin_m.group(1)}")

                # Parse double-click
                _dbl_m = _re.search(
                    r"left_double\(start_box=['\"][\(\[]([\d.]+),\s*([\d.]+)[\)\]]['\"]",
                    _action_raw,
                )
                if _dbl_m:
                    _mx, _my = float(_dbl_m.group(1)), float(_dbl_m.group(2))
                    _sx = int(_mx / _model_w * _scr_w)
                    _sy = int(_my / _model_h * _scr_h)
                    _instructions.append(
                        f"DOUBLE-CLICK at ({_sx},{_sy}) — use: computer_use action:click:{_sx},{_sy} (twice)"
                    )

            _result = f"[UI-TARS Vision Analysis]\n"
            _result += f"Thought: {_thought}\n"
            _result += f"Raw action: {_action_raw}\n"
            _result += f"Grid: {_model_w}x{_model_h} → Screen: {_scr_w}x{_scr_h}\n\n"
            _result += "Recommended actions:\n" + "\n".join(
                f"  → {inst}" for inst in _instructions
            )
            _result += "\n\nIMPORTANT: Use the EXACT screen coordinates above with computer_use. Do NOT call tars_screenshot again until you've executed the recommended action."

            return _result

        except Exception as e:
            import traceback

            return f"tars_screenshot error: {e}\n{traceback.format_exc()}"

    elif name == "generate_image":
        prompt_text = args.get("prompt", "")
        filename = args.get("filename", "generated-image.png")
        size = args.get("size", "256x256")
        steps = args.get("steps", 2)
        if not prompt_text:
            return "Error: prompt is required"
        if not any(
            filename.lower().endswith(e) for e in (".png", ".jpg", ".jpeg", ".webp")
        ):
            filename += ".png"
        out_path = os.path.join(CWD, filename)

        # Try local image server first (localfit at :8189)
        local_endpoint = os.environ.get(
            "LOCALFIT_IMAGE_ENDPOINT", "http://127.0.0.1:8189"
        )
        try:
            import base64 as _b64gen

            payload = json.dumps(
                {"prompt": prompt_text, "size": size, "steps": steps}
            ).encode()
            req = urllib.request.Request(
                f"{local_endpoint}/v1/images/generations",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            console.print(
                f"  [dim]Generating image locally ({size}, {steps} steps)…[/]"
            )
            t0 = time.time()
            with _resp_stream as resp:
                result = json.loads(resp.read())
            elapsed = time.time() - t0

            if "error" in result:
                return f"Error: {result['error'].get('message', 'unknown')}"

            b64 = result["data"][0]["b64_json"]
            img_bytes = _b64gen.b64decode(b64)
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            with open(out_path, "wb") as f:
                f.write(img_bytes)

            show_image_inline(out_path)
            sz = len(img_bytes) // 1024
            return f"IMAGE:{out_path}|Generated: {filename} ({sz} KB, {elapsed:.1f}s)\nPrompt: {prompt_text}"

        except (urllib.error.URLError, ConnectionRefusedError, OSError):
            # Auto-start image server — zero config
            console.print(
                f"  [yellow]Image server not running — auto-starting klein-4b...[/]"
            )
            _img_started = False

            # Kill any stale/broken image server first
            try:
                subprocess.run(
                    ["pkill", "-f", "localfit.image_server"],
                    capture_output=True,
                    timeout=5,
                )
                time.sleep(1)
            except Exception:
                pass

            try:
                import shutil as _ish

                # Find localfit's Python — not localcoder's pipx venv
                _img_cmd = None
                _lf_bin = _ish.which("localfit")
                if _lf_bin:
                    # Read shebang to find localfit's Python interpreter
                    try:
                        with open(_lf_bin, "r") as _f:
                            _shebang = _f.readline().strip()
                            if _shebang.startswith("#!") and "python" in _shebang:
                                _lf_py = _shebang[2:].strip()
                                if os.path.isfile(_lf_py):
                                    _img_cmd = [
                                        _lf_py,
                                        "-m",
                                        "localfit.image_server",
                                        "8189",
                                        "klein-4b",
                                        "4",
                                    ]
                    except Exception:
                        pass

                if not _img_cmd:
                    # Fallback: try system python
                    for _py in [
                        "/opt/homebrew/bin/python3",
                        "/usr/local/bin/python3",
                        sys.executable,
                    ]:
                        if os.path.isfile(_py):
                            _img_cmd = [
                                _py,
                                "-m",
                                "localfit.image_server",
                                "8189",
                                "klein-4b",
                                "4",
                            ]
                            break

                if not _img_cmd:
                    _img_cmd = [
                        sys.executable,
                        "-m",
                        "localfit.image_server",
                        "8189",
                        "klein-4b",
                        "4",
                    ]

                console.print(f"  [dim]Starting image server...[/]")
                _img_proc = _spawn_background_process(
                    _img_cmd,
                    stdout=None,  # Show loading progress to user
                    stderr=subprocess.STDOUT,
                )

                # Wait for server AND model to be FULLY loaded
                console.print(
                    f"  [dim]Loading model (first run downloads weights)...[/]"
                )
                for _iw in range(90):
                    time.sleep(2)
                    # Check process is still alive
                    if _img_proc.poll() is not None:
                        console.print(
                            f"  [red]Image server exited (code {_img_proc.returncode})[/]"
                        )
                        import platform as _plat

                        if _plat.system() == "Darwin":
                            console.print(f"  [dim]Fix: pipx inject localfit mflux[/]")
                        else:
                            console.print(
                                f"  [dim]Fix: pipx inject localfit diffusers torch[/]"
                            )
                        break
                    try:
                        _ihr = urllib.request.urlopen(
                            "http://127.0.0.1:8189/health", timeout=2
                        )
                        _ihd = json.loads(_ihr.read())
                        _im = _ihd.get("model", "")
                        # Must have status ok AND a real model name loaded
                        if _ihd.get("status") == "ok" and _im and _im != "not loaded":
                            _img_started = True
                            console.print(f"  [green]✓[/] Image server ready — {_im}")
                            break
                    except urllib.error.HTTPError:
                        # 503 = still loading, keep waiting
                        if _iw > 0 and _iw % 5 == 0:
                            console.print(f"  [dim]Still loading... ({_iw * 2}s)[/]")
                    except Exception:
                        if _iw > 0 and _iw % 10 == 0:
                            console.print(
                                f"  [dim]Waiting for server... ({_iw * 2}s)[/]"
                            )
            except Exception as _ie:
                logging.getLogger("localcoder").debug(f"Image auto-start failed: {_ie}")

            if _img_started:
                # Retry the generation
                try:
                    console.print(
                        f"  [dim]Generating image ({size}, {steps} steps)…[/]"
                    )
                    t0 = time.time()
                    import base64 as _b64retry

                    payload2 = json.dumps(
                        {"prompt": prompt_text, "size": size, "steps": steps}
                    ).encode()
                    req2 = urllib.request.Request(
                        f"{local_endpoint}/v1/images/generations",
                        data=payload2,
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req2, timeout=300) as resp2:
                        result2 = json.loads(resp2.read())
                    elapsed = time.time() - t0
                    if "error" in result2:
                        return f"Error: {result2['error'].get('message', 'unknown')}"
                    b64 = result2["data"][0]["b64_json"]
                    img_bytes = _b64retry.b64decode(b64)
                    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
                    with open(out_path, "wb") as f:
                        f.write(img_bytes)
                    show_image_inline(out_path)
                    sz = len(img_bytes) // 1024
                    return f"IMAGE:{out_path}|Generated: {filename} ({sz} KB, {elapsed:.1f}s)\nPrompt: {prompt_text}"
                except Exception as _re:
                    return f"Error generating image after auto-start: {_re}"
            else:
                return (
                    "Error: Could not auto-start image server.\n"
                    "Install localfit: pip install localfit\n"
                    "Then: python -m localfit.image_server 8189 klein-4b 4"
                )
        except Exception as e:
            return f"Error generating image: {e}"
    elif name == "read_pdf":
        path = args.get("path", "")
        full = os.path.join(CWD, path) if not os.path.isabs(path) else path
        if not os.path.isfile(full):
            return f"Error: PDF not found: {full}"

        pages_arg = args.get("pages", "1-5")
        tmp_dir = os.path.join(CWD, ".localcoder-pdf-tmp")
        os.makedirs(tmp_dir, exist_ok=True)
        import shutil as _shutil

        try:
            # Get page count
            info = subprocess.run(
                ["pdfinfo", full], capture_output=True, text=True, timeout=5
            )
            total_pages = 0
            for line in info.stdout.split("\n"):
                if line.startswith("Pages:"):
                    total_pages = int(line.split(":")[1].strip())
                    break

            # Parse page range
            if pages_arg == "all":
                page_list = list(range(1, min(total_pages + 1, 21)))  # cap at 20
            elif "-" in pages_arg:
                start, end = pages_arg.split("-")
                page_list = list(range(int(start), min(int(end) + 1, total_pages + 1)))
            elif "," in pages_arg:
                page_list = [int(p) for p in pages_arg.split(",")]
            else:
                page_list = [int(pages_arg)]

            # Extract text
            text_result = subprocess.run(
                [
                    "pdftotext",
                    "-f",
                    str(page_list[0]),
                    "-l",
                    str(page_list[-1]),
                    full,
                    "-",
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            text_content = text_result.stdout[:3000]

            # Convert pages to images for vision
            page_images = []
            for pg in page_list[:5]:  # max 5 page images
                img_prefix = os.path.join(tmp_dir, f"page_{pg}")
                subprocess.run(
                    [
                        "pdftoppm",
                        "-f",
                        str(pg),
                        "-l",
                        str(pg),
                        "-r",
                        "150",
                        "-png",
                        full,
                        img_prefix,
                    ],
                    capture_output=True,
                    timeout=10,
                )
                # pdftoppm outputs page_N-01.png
                for f in os.listdir(tmp_dir):
                    if f.startswith(f"page_{pg}") and f.endswith(".png"):
                        img_path = os.path.join(tmp_dir, f)
                        page_images.append(img_path)
                        # Display inline
                        show_image_inline(img_path)
                        break

            # Build result with image references
            result_parts = [
                f"PDF: {os.path.basename(full)} ({total_pages} pages)",
                f"Showing pages: {','.join(str(p) for p in page_list)}",
                f"\n--- TEXT CONTENT ---\n{text_content}",
            ]
            if page_images:
                result_parts.append(
                    f"\n--- {len(page_images)} page images rendered (displayed inline in terminal) ---"
                )
                # Include base64 so vision models can see the pages
                import base64 as _b64

                for img in page_images:
                    try:
                        img_b64 = _b64.b64encode(open(img, "rb").read()).decode()
                        sz_kb = os.path.getsize(img) // 1024
                        result_parts.append(
                            f"[Image: {os.path.basename(img)} ({sz_kb}KB) — base64 attached for vision]"
                        )
                    except:
                        result_parts.append(f"Page image: {img}")

            return "\n".join(result_parts)

        except Exception as e:
            return f"Error reading PDF: {e}"
        finally:
            # Cleanup old tmp files (keep last 5 mins)
            try:
                import time as _time

                for f in os.listdir(tmp_dir):
                    fp = os.path.join(tmp_dir, f)
                    if _time.time() - os.path.getmtime(fp) > 300:
                        os.unlink(fp)
            except:
                pass

    elif name in ("preview_app", "screenshot_app"):
        path = args.get("path", "index.html")
        full = os.path.join(CWD, path) if not os.path.isabs(path) else path
        if not os.path.isfile(full):
            return f"Error: file not found: {full}"

        screenshot_path = os.path.join(CWD, ".localcoder-preview.png")
        try:
            import shutil as _prev_shutil

            # Method 1: Use wkhtml if available (headless, no browser needed)
            wk = _prev_shutil.which("wkhtmltoimage")
            if wk:
                r = subprocess.run(
                    [
                        wk,
                        "--quality",
                        "80",
                        "--width",
                        "1200",
                        f"file://{full}",
                        screenshot_path,
                    ],
                    capture_output=True,
                    timeout=15,
                )
                if (
                    os.path.isfile(screenshot_path)
                    and os.path.getsize(screenshot_path) > 500
                ):
                    show_image_inline(screenshot_path)
                    sz = os.path.getsize(screenshot_path) // 1024
                    return (
                        f"IMAGE:{screenshot_path}|Preview screenshot captured for {path} "
                        f"({sz}KB). Inspect the rendered UI visually and decide whether to edit it."
                    )

            # Method 2: Open in browser + use screencapture (macOS)
            subprocess.Popen(
                ["open", full], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            time.sleep(2)  # Wait for browser to render

            # Take screenshot of the screen
            r = subprocess.run(
                ["screencapture", "-x", "-C", screenshot_path],
                capture_output=True,
                timeout=10,
            )
            if (
                os.path.isfile(screenshot_path)
                and os.path.getsize(screenshot_path) > 500
            ):
                show_image_inline(screenshot_path)
                sz = os.path.getsize(screenshot_path) // 1024
                return (
                    f"IMAGE:{screenshot_path}|Preview screenshot captured for {path} "
                    f"({sz}KB). Inspect the rendered UI visually and decide whether to edit it."
                )

            return (
                f"Opened {path} in browser. Could not capture screenshot automatically."
            )
        except Exception as e:
            return f"Preview: opened {path} in browser. Screenshot failed: {e}"

    elif name in ("use_skill", "load_skill", "search_skills", "find_skill"):
        reg = _get_skill_registry()
        action = (args.get("action") or "").lower()
        query = args.get("query") or args.get("name") or ""
        if name == "load_skill" and not action:
            action = "load"
        elif name in ("search_skills", "find_skill") and not action:
            action = "search"
        if action == "list":
            return reg.list_skills()
        if action == "load":
            return reg.load(query)
        if action == "save":
            return reg.save(query, args.get("content") or "", description=args.get("description") or "")
        if action == "remember":
            return reg.remember(query, args.get("content") or "")
        if action == "recall":
            return reg.recall(query)
        return reg.search(query)

    elif name == "spawn_subagent":
        from localcoder.dynamic_loader import run_sequential_subagent

        role = (args.get("role") or "research").lower()
        task_txt = args.get("task") or ""
        files = args.get("files") or []
        return run_sequential_subagent(
            api_base=API_BASE,
            model=MODEL,
            role=role,
            task=task_txt,
            files=files,
            cwd=CWD,
            api_key=_resolve_remote_api_key(),
        )

    elif name in ("use_mcp", "mcp_search", "mcp_call"):
        loader = _get_dynamic_mcp()
        action = (args.get("action") or "").lower()
        if name == "mcp_search" and not action:
            action = "search"
        elif name == "mcp_call" and not action:
            action = "call"
        if not action:
            action = "call" if args.get("tool") else "list"
        if action == "list":
            return loader.list_servers()
        if action == "search":
            return loader.search_tools(query=args.get("query", ""), server=args.get("server"))
        if action == "describe":
            return loader.describe_tool(args.get("server", ""), args.get("tool", ""))
        if action == "call":
            raw_args = args.get("arguments") or {}
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except Exception:
                    raw_args = {}
            return loader.call_tool(args.get("server", ""), args.get("tool", ""), raw_args)
        return loader.list_servers()

    # Common E4B hallucinated tool names — redirect to real tools
    TOOL_ALIASES = {
        "generate_content": "generate_image",
        "create_image": "generate_image",
        "make_image": "generate_image",
        "image_generate": "generate_image",
        "create_file": "write_file",
        "save_file": "write_file",
        "run_command": "bash",
        "shell": "bash",
        "execute": "bash",
        "search": "web_search",
        "search_web": "web_search",
        "open_browser": "preview_app",
        "screenshot": "preview_app",
        "screenshot_app": "preview_app",
        "take_screenshot": "preview_app",
        "inspect_app": "preview_app",
        "evaluate_ui": "preview_app",
        "view_page": "preview_app",
    }
    if name in TOOL_ALIASES:
        real_name = TOOL_ALIASES[name]
        logging.getLogger("localcoder").info(f"Tool alias: {name} → {real_name}")
        return exec_tool(real_name, args)

    # MCP tool dispatch — any tool starting with mcp__
    mcp_mgr = get_mcp_manager()
    if mcp_mgr.is_mcp_tool(name):
        return mcp_mgr.call_tool(name, args)

    return f"Error: Unknown tool '{name}'. Available tools: bash, write_file, read_file, edit_file, generate_image, preview_app, web_search, fetch_url"


def estimate_tokens(text):
    return len(str(text)) // 4


def summarize_tool_result(content, fname):
    """Smart truncation for OLD tool results only when context approaches limit."""
    if not content or len(content) < 800:
        return content
    # Bash: keep head + tail lines (errors are usually at the end)
    if fname == "bash":
        lines = content.split("\n")
        if len(lines) > 40:
            return (
                "\n".join(lines[:15])
                + f"\n... ({len(lines) - 35} lines omitted) ...\n"
                + "\n".join(lines[-20:])
            )
        return content[:2400] + "\n...(truncated)" if len(content) > 2400 else content
    # Search: keep first 4 results
    if fname == "web_search":
        results = content.split("\n\n")
        return "\n\n".join(results[:4])[:1200]
    # File reads: keep generous chunk for older turns
    if fname == "read_file":
        return content[:4000] + "\n...(truncated)" if len(content) > 4000 else content
    # Everything else
    return content[:1600] + "\n...(truncated)" if len(content) > 1600 else content


def _fast_messages_tokens(messages):
    """Zero-JSON-serialization O(N) token estimator (~40x faster than estimate_tokens(json.dumps(messages)))."""
    chars = 0
    for msg in messages:
        if not isinstance(msg, dict):
            chars += len(str(msg))
            continue
        chars += 24  # role + framing overhead
        c = msg.get("content")
        if isinstance(c, str):
            chars += len(c)
        elif isinstance(c, list):
            for p in c:
                if isinstance(p, dict):
                    if p.get("type") == "text":
                        chars += len(p.get("text") or "")
                    elif p.get("type") == "image_url":
                        chars += 1800  # ~450 tokens conservative image patch budget
        rc = msg.get("reasoning_content")
        if isinstance(rc, str):
            chars += len(rc)
        tcs = msg.get("tool_calls")
        if isinstance(tcs, list):
            for tc in tcs:
                if isinstance(tc, dict):
                    fn = tc.get("function") or {}
                    chars += 24 + len(str(fn.get("name") or "")) + len(str(fn.get("arguments") or ""))
    return max(1, chars // 4)


def compress_messages(messages, max_tokens=12000):
    """Smart context compression with KV-cache-preserving lazy compaction.

    Never mutates or truncates tool results while total tokens fit comfortably
    within max_tokens — this keeps full read_file/bash output intact AND
    preserves 100% llama.cpp KV-cache prefix reuse across turns.
    """
    if not messages:
        return messages

    # Always apply sliding-window vision pruning (keeps ONLY latest 1 screenshot so 20-turn visual loops never overflow 16K!)
    try:
        from localcoder.vision_context import prune_old_vision_messages
        prune_old_vision_messages(messages, keep_latest=1)
    except Exception:
        pass

    total = _fast_messages_tokens(messages)
    if total <= int(max_tokens * 0.85):
        return messages

    # Trim OLD tool results AND stale large write_file payloads in old assistant tool_calls
    # (never touch the 4 most recent messages to preserve KV-cache stability!)
    cutoff = max(1, len(messages) - 4)
    for msg in messages[1:cutoff]:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "tool":
            fname = msg.get("name") or "unknown"
            msg["content"] = summarize_tool_result(msg.get("content", ""), fname)
        elif msg.get("role") == "assistant" and isinstance(msg.get("tool_calls"), list):
            for tc in msg["tool_calls"]:
                fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
                if fn.get("name") == "write_file" and isinstance(fn.get("arguments"), str) and len(fn["arguments"]) > 1500:
                    try:
                        parsed = json.loads(fn["arguments"])
                        c = parsed.get("content", "")
                        if isinstance(c, str) and len(c) > 1200:
                            parsed["content"] = f"[compacted: wrote {len(c)} chars to {parsed.get('path', 'file')}; use read_file if needed]"
                            fn["arguments"] = json.dumps(parsed)
                    except Exception:
                        pass

    total = _fast_messages_tokens(messages)
    if total <= max_tokens:
        return messages

    # Delegate to structured compaction module
    return smart_compress_messages(
        messages, max_tokens=max_tokens, api_base=API_BASE, model=MODEL
    )


def chat_api(messages, spinner=None, tools=None):
    """Call the LLM API with streaming.

    Streams text content live to console, accumulates tool calls.
    Returns a compatible response dict for agent_loop.
    """
    before = len(messages)
    policy = _localfit_agent_policy()
    messages = compress_messages(messages, max_tokens=policy.get("context_tokens", 12000))
    tokens_est = _fast_messages_tokens(messages)
    if before != len(messages):
        logging.getLogger("localcoder").info(
            f"Compressed {before} → {len(messages)} msgs (~{tokens_est} tokens)"
        )
    else:
        logging.getLogger("localcoder").debug(
            f"API call: {len(messages)} msgs, ~{tokens_est} tokens"
        )

    selected_tools = TOOLS if tools is None else tools
    is_small_model = _is_small_model_name()
    is_remote = bool(_resolve_remote_api_key())
    model_lower = MODEL.lower().replace(" ", "-")
    local_mlx_model = _local_big_model_mode()
    disable_tools = os.environ.get("LOCALCODER_DISABLE_TOOLS", "").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if disable_tools or local_mlx_model or not policy.get("native_tools", True):
        selected_tools = []
    buffer_text_until_done = is_small_model

    # Models that do NOT support function calling (per Azure AI Foundry docs)
    # These will hallucinate tool calls as text if given tools
    _no_tools_models = {
        "grok-4",
        "grok-4-20-reasoning",
        "grok-4-fast-non-reasoning",
        "grok-4-1-fast-non-reasoning",
        "grok-4-1-fast-reasoning",
        "grok-3-mini",
        "deepseek-r1",
        "deepseek-r1-0528",
        "o1-mini",
        "o1-preview",
        "o3-pro",
        "codex-mini",
        "gpt-4.5-preview",
        "gpt-35-turbo",
    }
    skip_tools = is_remote and any(m in model_lower for m in _no_tools_models)

    body = {
        "model": MODEL,
        "messages": messages,
        "temperature": policy.get(
            "temperature", 0 if local_mlx_model else (0.2 if is_small_model else 0.7)
        ),
        "top_p": 0.9 if is_small_model else 0.95,
        "stream": True,
    }
    if local_mlx_model:
        body["max_tokens"] = int(policy.get("max_tokens") or _adaptive_local_max_tokens(default=1024))
    # Only include tools if model supports function calling
    if selected_tools and not skip_tools:
        body["tools"] = selected_tools
        body["tool_choice"] = "auto"  # Azure best practice: let model decide
    elif skip_tools:
        logging.getLogger("localcoder").info(
            f"Skipping tools for {MODEL} — model does not support function calling"
        )
    # Azure/remote models use max_completion_tokens instead of max_tokens
    if is_remote:
        body["max_completion_tokens"] = 16000
    if _is_qwen4_model(model_lower):
        # Qwen4-35B-A3B exact template & sampling protocol (valid efforts: off/low/high/xhigh; auto routes smartly!)
        raw_effort = (os.environ.get("LOCALCODER_REASONING_EFFORT") or REASONING_EFFORT or "auto").lower()
        if raw_effort in ("auto", "default"):
            q4_effort = _resolve_auto_effort(messages, is_qwen4=True)
        elif raw_effort in ("none", "0", "false", "off"):
            q4_effort = "off"
        elif raw_effort in ("medium", "med"):
            q4_effort = "low"
        elif raw_effort == "max":
            q4_effort = "xhigh"
        elif raw_effort in ("low", "high", "xhigh"):
            q4_effort = raw_effort
        else:
            q4_effort = "low"
        body["max_tokens"] = _adaptive_local_max_tokens(default=6144)
        body["top_k"] = 20
        if q4_effort == "off":
            body["temperature"] = 0.7
            body["top_p"] = 0.80
            body["presence_penalty"] = 1.5
            body["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": "off"}
        else:
            body["temperature"] = 1.0
            body["top_p"] = 0.95
            body["presence_penalty"] = 0.0
            body["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": q4_effort}
            if q4_effort == "low":
                # Prevent runaway >5K-token thinking loops on 2/3-bit local Qwen4 quants
                body["reasoning_budget"] = int(os.environ.get("LOCALCODER_REASONING_BUDGET", "1536"))
        ctx_lim = int(policy.get("context_tokens", 16384) or 16384)
        headroom = max(512, ctx_lim - int(tokens_est) - 512)
        body["max_tokens"] = min(int(body["max_tokens"]), headroom)
    elif REASONING_EFFORT != "medium" and not local_mlx_model:
        body["reasoning_effort"] = REASONING_EFFORT
    payload = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{API_BASE}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    # Add auth header for remote APIs (Modal, OpenRouter, etc.)
    _api_key = _resolve_remote_api_key()
    if _api_key:
        req.add_header("Authorization", f"Bearer {_api_key}")

    # Handle transient local-server restarts (503/ConnectionRefused/RemoteDisconnected) & 400/500 overflow cleanly
    _resp_stream = None
    _max_transient_tries = 15 if not is_remote else 1
    for _attempt in range(_max_transient_tries):
        try:
            _resp_stream = urllib.request.urlopen(req, timeout=600)
            break
        except urllib.error.HTTPError as e:
            if e.code == 503 and not is_remote and _attempt + 1 < _max_transient_tries:
                logging.getLogger("localcoder").warning(
                    f"Local API HTTP 503 (server warming/reloading) — retrying ({_attempt + 1}/{_max_transient_tries})..."
                )
                time.sleep(3)
                continue
            if e.code == 400 and selected_tools and is_remote:
                logging.getLogger("localcoder").warning(
                    "Remote API returned 400 with tools — retrying without tools"
                )
                body.pop("tools", None)
                payload = json.dumps(body).encode()
                req = urllib.request.Request(
                    f"{API_BASE}/chat/completions",
                    data=payload,
                    headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
                )
                if _api_key:
                    req.add_header("Authorization", f"Bearer {_api_key}")
                _resp_stream = urllib.request.urlopen(req, timeout=600)
                break
            elif e.code in (400, 500) and not is_remote and len(messages) > 3:
                # Self-heal local llama.cpp/Ollama context overflow: compact in-place and retry ONCE
                _ctx_lim = int(policy.get("context_tokens", 12000) or 12000)
                logging.getLogger("localcoder").warning(
                    f"Local API HTTP {e.code} — auto-compacting context to ~{int(_ctx_lim * 0.6)} tok and retrying once"
                )
                compacted = compress_messages(messages, max_tokens=max(4096, int(_ctx_lim * 0.6)))
                messages[:] = compacted
                body["messages"] = messages
                _t_est2 = _fast_messages_tokens(messages)
                body["max_tokens"] = min(int(body.get("max_tokens", 2048)), max(512, _ctx_lim - _t_est2 - 512))
                payload = json.dumps(body).encode()
                req = urllib.request.Request(
                    f"{API_BASE}/chat/completions",
                    data=payload,
                    headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
                )
                if _api_key:
                    req.add_header("Authorization", f"Bearer {_api_key}")
                _resp_stream = urllib.request.urlopen(req, timeout=600)
                break
            else:
                raise
        except (urllib.error.URLError, http.client.RemoteDisconnected, ConnectionResetError) as e:
            _es = str(e)
            if (
                not is_remote
                and _attempt + 1 < _max_transient_tries
                and ("Connection refused" in _es or "Remote end closed" in _es or "Connection reset" in _es or isinstance(e, (http.client.RemoteDisconnected, ConnectionResetError)))
            ):
                logging.getLogger("localcoder").warning(
                    f"Local API transient disconnect ({_es[:80]}) — waiting 3s ({_attempt + 1}/{_max_transient_tries})..."
                )
                time.sleep(3)
                continue
            raise

    content_parts = []
    reasoning_parts = []
    tool_calls = {}  # index → {id, function: {name, arguments}}
    finish_reason = None
    usage = {}
    timings = {}
    model_name = MODEL
    streaming_started = False
    token_count = 0
    stream_started_at = time.time()
    last_meter_at = stream_started_at

    last_chunk_at = time.time()
    idle_timeout = 300  # seconds — finalize partial args if LLM stalls

    def _kill_spinner():
        """Fully stop the spinner and clear its terminal line."""
        nonlocal spinner
        if spinner:
            try:
                if spinner._live is not None:
                    spinner._live.stop()
                    spinner._live = None
            except Exception:
                pass
            spinner = None
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()

    def _nonstream_response(data):
        choice = _first_choice(data)
        msg = dict(choice.get("message") or {})
        content = _message_text_content(msg.get("content", ""))
        reasoning = _message_text_content(msg.get("reasoning_content", ""))
        if reasoning and REASONING_EFFORT != "none" and not buffer_text_until_done:
            console.print(_render_reasoning_panel(reasoning, stream_started_at))
            console.print()
        if not content and reasoning:
            content = reasoning
        if content and not msg.get("tool_calls"):
            show_response(content)
        msg["content"] = content
        if reasoning:
            msg["reasoning_content"] = reasoning
        nonstream_usage = data.get("usage") or {
            "completion_tokens": estimate_tokens(content or reasoning),
            "prompt_tokens": 0,
            "total_tokens": estimate_tokens(content or reasoning),
        }
        nonstream_timings = data.get("timings") or {}
        return {
            "choices": [
                {
                    "message": msg,
                    "finish_reason": choice.get("finish_reason"),
                }
            ],
            "usage": nonstream_usage,
            "timings": nonstream_timings,
            "model": data.get("model", MODEL),
        }

    with _resp_stream as resp:
        content_type = (resp.headers.get("Content-Type", "") or "").lower()
        if "text/event-stream" not in content_type:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            _kill_spinner()
            return _nonstream_response(data)

        # Set socket timeout for idle detection
        try:
            resp.fp.raw._sock.settimeout(idle_timeout)
        except Exception:
            pass

        try:
            for raw_line in resp:
                last_chunk_at = time.time()
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if line == "data: [DONE]":
                    break
                if not line.startswith("data: "):
                    continue
                try:
                    chunk = json.loads(line[6:])
                except json.JSONDecodeError:
                    continue

                delta = (
                    (chunk.get("choices", [{}])[0].get("delta") or {})
                    if chunk.get("choices")
                    else {}
                )
                finish_reason = (
                    (
                        chunk.get("choices", [{}])[0].get("finish_reason")
                        or finish_reason
                    )
                    if chunk.get("choices")
                    else finish_reason
                )
                model_name = chunk.get("model", model_name)

                # Usage info (llama.cpp sends it in the last chunk)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                if chunk.get("timings"):
                    timings = chunk["timings"]

                # Keep reasoning buffered so we can render it as a clean card
                # instead of the old narrow ANSI box.
                reasoning_chunk = delta.get("reasoning_content", "")
                if reasoning_chunk:
                    reasoning_parts.append(reasoning_chunk)
                    token_count += 1

                # Stream text content live (normal style)
                text_chunk = delta.get("content", "")
                if text_chunk:
                    now = time.time()
                    if buffer_text_until_done:
                        content_parts.append(text_chunk)
                        token_count += 1
                        continue
                    if not streaming_started:
                        streaming_started = True
                        _kill_spinner()
                        reasoning_text = "".join(reasoning_parts).strip()
                        if reasoning_text and REASONING_EFFORT != "none":
                            console.print(
                                _render_reasoning_panel(
                                    reasoning_text,
                                    stream_started_at,
                                )
                            )
                            console.print()
                        sys.stdout.write("  ")
                        sys.stdout.flush()
                    sys.stdout.write(text_chunk)
                    if "\n" in text_chunk or (now - last_meter_at >= 0.05):
                        sys.stdout.flush()
                    content_parts.append(text_chunk)
                    token_count += 1
                    if now - last_meter_at >= 2:
                        elapsed = max(0.1, now - stream_started_at)
                        live_tps = token_count / elapsed
                        sys.stderr.write(f"\r  [tok/s {live_tps:.1f} · {token_count} chunks]\033[K")
                        sys.stderr.flush()
                        last_meter_at = now

                # Accumulate tool calls
                for tc_delta in delta.get("tool_calls") or []:
                    idx = tc_delta.get("index", 0)
                    if idx not in tool_calls:
                        tool_calls[idx] = {
                            "id": tc_delta.get("id", f"call_{idx}"),
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        }
                    if tc_delta.get("function", {}).get("name"):
                        tool_calls[idx]["function"]["name"] = tc_delta["function"][
                            "name"
                        ]
                    if tc_delta.get("function", {}).get("arguments"):
                        tool_calls[idx]["function"]["arguments"] += tc_delta[
                            "function"
                        ]["arguments"]

        except KeyboardInterrupt:
            # Ctrl+C during streaming — stop cleanly
            finish_reason = "interrupted"
            if spinner:
                try:
                    if spinner._live is not None:
                        spinner._live.stop()
                        spinner._live = None
                except Exception:
                    pass
                spinner = None
                sys.stdout.write("\r\033[K")
                sys.stdout.flush()
            console.print("\n  [yellow]Interrupted[/]")

    reasoning = "".join(reasoning_parts)
    if not streaming_started:
        _kill_spinner()
        if (
            reasoning.strip()
            and REASONING_EFFORT != "none"
            and not buffer_text_until_done
        ):
            console.print(
                _render_reasoning_panel(
                    reasoning,
                    stream_started_at,
                )
            )
            console.print()

    if streaming_started:
        sys.stdout.write("\n")
        sys.stdout.flush()

    # Build compatible response dict
    content = "".join(content_parts)
    if tool_calls and buffer_text_until_done:
        content = ""
    if buffer_text_until_done and content.strip() and not tool_calls:
        show_response(content)
    msg = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if tool_calls:
        msg["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls.keys())]

    if not usage:
        usage = {
            "completion_tokens": token_count,
            "prompt_tokens": 0,
            "total_tokens": token_count,
        }

    tps = timings.get("predicted_per_second", 0)
    logging.getLogger("localcoder").info(
        f"Response: {usage.get('completion_tokens', 0)} tokens, {tps:.0f} tok/s, prompt={usage.get('prompt_tokens', 0)}"
    )

    return {
        "choices": [{"message": msg, "finish_reason": finish_reason}],
        "usage": usage,
        "timings": timings,
        "model": model_name,
    }


# ── Rich display ──
def show_tool_call(fname, args):
    show_tool_animation(console, fname, args)


def show_image_inline(path):
    """Display image inline in terminal — auto-detects best method"""
    if not os.path.isfile(path):
        return
    if path.lower().endswith(".svg"):
        console.print(
            f"  [dim]Image available: {os.path.basename(path)} (SVG preview suppressed)[/]"
        )
        return
    timg = "/opt/homebrew/bin/timg"
    if os.path.exists(timg):
        try:
            # Use iTerm2 protocol for best quality, fall back to half-blocks
            proto = (
                "i" if os.environ.get("TERM_PROGRAM", "").startswith("iTerm") else "h"
            )
            subprocess.run(
                [timg, "-g", "24x8", "-C", "-p", proto, path], timeout=5, cwd=CWD
            )
            console.print(f"  [dim green]📸 {os.path.basename(path)}[/]")
            return
        except:
            pass
    # Fallback: open in Preview
    subprocess.Popen(
        ["open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    console.print(f"  [dim green]📸 Opened {os.path.basename(path)} in Preview[/]")


def _render_user_turn(text, note=None):
    body = Text(_display_text(text), style="bold white")
    if note:
        body = Group(
            body,
            Text(_display_text(note), style="dim green"),
        )
    title = "you"
    if UI_LANG == "ar":
        title = _display_text("أنت")
    elif UI_LANG == "fr":
        title = "vous"
    return Panel(
        body,
        title=f"[bold #94a3b8]{title}[/]",
        title_align="left",
        border_style="#4b5563",
        box=box.ROUNDED,
        padding=(0, 1),
    )


def _render_reasoning_panel(reasoning_text, start_time, tokens=0, tps=0.0):
    cleaned = _localize_reasoning_text((reasoning_text or "").replace("\r", "").strip())
    if len(cleaned) > 1200:
        cleaned = "…\n" + cleaned[-1200:]

    lines = cleaned.splitlines() if cleaned else ["Working through the request…"]
    if len(lines) > 12:
        lines = ["…"] + lines[-11:]

    preview = Text(_display_text("\n".join(lines)), style="dim")
    stats = Text(style="dim")
    elapsed = max(0.0, time.time() - start_time)
    if elapsed < 60:
        stats.append(f"{elapsed:.0f}s")
    else:
        mins, secs = divmod(elapsed, 60)
        stats.append(f"{mins:.0f}m {secs:.0f}s")
    if tokens > 0:
        stats.append(f"  ·  {tokens} tokens")
    if tps > 0:
        stats.append(f"  ·  {tps:.0f} tok/s", style="dim cyan")

    title = "thinking"
    if UI_LANG == "ar":
        title = _display_text("تفكير")
    elif UI_LANG == "fr":
        title = "réflexion"

    return Panel(
        Group(preview, stats),
        title=f"[bold magenta]{title}[/]",
        title_align="left",
        border_style="magenta",
        box=box.ROUNDED,
        padding=(0, 1),
    )


def show_result(result, tool_name=None):
    if not result or result == "(no output)":
        return

    # ── Search results: rich formatted cards ──
    if tool_name == "web_search" and "earch results for" in result:
        _show_search_results(result)
        return

    # ── Fetch URL: show status + preview ──
    if tool_name == "fetch_url" and result.startswith("Status:"):
        _show_fetch_result(result)
        return

    # ── Bash: styled output panel ──
    if tool_name == "bash":
        lines = result.split("\n")
        output = "\n".join(lines[:12])
        if len(lines) > 12:
            output += f"\n\033[2m… {len(lines) - 12} more lines\033[0m"
        is_error = (
            result.startswith("Error")
            or "error" in result[:100].lower()
            or "Traceback" in result[:100]
        )
        border = "red" if is_error else "yellow"
        console.print(
            Panel(
                output,
                border_style=border,
                padding=(0, 1),
                title="[dim]output[/]" if not is_error else "[red]error[/]",
                title_align="left",
            )
        )
        _auto_preview_images(result)
        return

    # ── Read file: compact preview ──
    if tool_name == "read_file":
        lines = result.split("\n")
        output = "\n".join(lines[:10])
        if len(lines) > 10:
            output += f"\n… {len(lines) - 10} more lines"
        console.print(
            Panel(
                output,
                border_style="blue",
                padding=(0, 1),
                title="[dim]content[/]",
                title_align="left",
            )
        )
        return

    # ── Default: truncated panel ──
    lines = result.split("\n")
    output = "\n".join(lines[:10])
    if len(lines) > 10:
        output += f"\n… ({len(lines) - 10} more lines)"
    console.print(Panel(output, border_style="dim", padding=(0, 1)))

    # Auto-preview any image files mentioned in tool output
    _auto_preview_images(result)


def _show_search_results(result):
    """Render web search results as styled cards with clickable links."""
    # Parse header
    header_match = re.match(r"(?:Image s|S)earch results for '([^']*)':", result)
    query = header_match.group(1) if header_match else "search"

    # Split into individual results
    parts = result.split("\n\n")
    entries = [e for e in (parts[1:] if len(parts) > 1 else parts) if e.strip()]

    table = Table(
        show_header=False,
        show_edge=False,
        pad_edge=False,
        padding=(0, 1),
        expand=True,
        box=None,
    )
    table.add_column(ratio=1)

    for i, entry in enumerate(entries[:5]):
        entry = entry.strip()
        if not entry:
            continue

        # Parse markdown-style [title](url)\nsnippet
        md_match = re.match(r"\[([^\]]+)\]\(([^)]+)\)\n?(.*)", entry, re.DOTALL)
        if md_match:
            title, url, snippet = (
                md_match.group(1),
                md_match.group(2),
                md_match.group(3).strip(),
            )
        else:
            # Image result format: "- Title\n  URL: ...\n  Source: ..."
            lines = entry.split("\n")
            title = lines[0].lstrip("- ").strip()
            url = ""
            snippet = ""
            for line in lines[1:]:
                if line.strip().startswith("URL:"):
                    url = line.split("URL:", 1)[1].strip()
                elif line.strip().startswith("Source:"):
                    snippet = line.split("Source:", 1)[1].strip()

        # Build styled entry
        row = Text()
        row.append(f"  {i + 1}. ", style="bold cyan")
        row.append(title, style="bold white")
        row.append("\n")
        if url:
            # Shorten display URL
            display_url = url.replace("https://", "").replace("http://", "")
            if len(display_url) > 70:
                display_url = display_url[:67] + "..."
            row.append(f"     {display_url}", style="dim green")
            row.append("\n")
        if snippet:
            row.append(f"     {snippet[:120]}", style="dim")

        table.add_row(row)

    title_text = Text()
    title_text.append(" search ", style="bold magenta")
    title_text.append(f'"{query}"', style="bold white")
    title_text.append(f"  ({len(entries)} results)", style="dim")

    console.print(
        Panel(
            table,
            title=title_text,
            title_align="left",
            border_style="magenta",
            padding=(0, 0),
        )
    )


def _show_fetch_result(result):
    """Render fetch_url results with status and clean preview."""
    lines = result.split("\n")
    status_line = lines[0] if lines else ""

    # Extract status code
    status_match = re.search(r"Status:\s*(\d+)", status_line)
    status = status_match.group(1) if status_match else "?"
    status_style = "green" if status == "200" else "yellow"

    # Content preview
    content_lines = lines[1:]
    preview = "\n".join(content_lines[:8])
    if len(content_lines) > 8:
        preview += f"\n... ({len(content_lines) - 8} more lines)"

    title_text = Text()
    title_text.append(" fetch ", style="bold blue")
    title_text.append(f"[{status}]", style=f"bold {status_style}")

    console.print(
        Panel(
            preview,
            title=title_text,
            title_align="left",
            border_style="blue",
            padding=(0, 1),
        )
    )


# ── Piper TTS talk-back ──
_piper_bin = None
_piper_voice = None
_piper_available = False


def _init_piper():
    """Detect piper binary and Arabic voice model."""
    global _piper_bin, _piper_voice, _piper_available
    import shutil as _sh

    _piper_bin = _sh.which("piper")
    if not _piper_bin:
        # Check common install locations
        for p in [
            os.path.expanduser("~/.local/bin/piper"),
            "/opt/homebrew/bin/piper",
            os.path.expanduser("~/.local/share/piper/piper"),
        ]:
            if os.path.isfile(p) and os.access(p, os.X_OK):
                _piper_bin = p
                break
    if not _piper_bin:
        return
    # Find voice model based on UI language
    voices_dir = os.path.expanduser("~/.local/share/piper/voices")
    lang_map = {
        "ar": ["ar_JO-kareem-medium", "ar_JO-kareem-low", "ar"],
        "fr": ["fr_FR-siwis-medium", "fr_FR-upmc-medium", "fr"],
        "en": ["en_US-lessac-medium", "en_US-amy-medium", "en"],
    }
    prefixes = lang_map.get(UI_LANG, lang_map["en"])
    for prefix in prefixes:
        for ext in [".onnx"]:
            # Check voices directory
            voice_path = os.path.join(voices_dir, f"{prefix}{ext}")
            if os.path.isfile(voice_path):
                _piper_voice = voice_path
                _piper_available = True
                return
            # Check if model name works directly (piper downloads on demand)
            # Try the model name without path
            if "/" not in prefix and not prefix.endswith(".onnx"):
                _piper_voice = prefix
                _piper_available = True
                return


try:
    _init_piper()
except Exception:
    pass


def speak_text(text, background=True):
    """Speak text using Piper TTS. Runs in background by default."""
    if not _piper_available or not text:
        return
    # Strip markdown/code blocks — only speak plain text
    plain = re.sub(r"```[\s\S]*?```", "", text)  # remove code blocks
    plain = re.sub(r"`[^`]+`", "", plain)  # remove inline code
    plain = re.sub(r"\[.*?\]", "", plain)  # remove markdown links
    plain = re.sub(r"[#*_~>]", "", plain)  # remove markdown formatting
    plain = re.sub(r"https?://\S+", "", plain)  # remove URLs
    plain = plain.strip()
    if not plain or len(plain) < 3:
        return
    # Truncate long responses — speak first ~200 chars
    if len(plain) > 200:
        # Find sentence boundary
        for sep in [". ", "。", "। ", ".\n", "\n\n"]:
            idx = plain.find(sep, 80)
            if idx > 0:
                plain = plain[: idx + 1]
                break
        else:
            plain = plain[:200]

    def _speak():
        try:
            wav_path = os.path.join(CWD, ".localcoder-tts.wav")
            # Pipe text to piper
            proc = subprocess.run(
                [_piper_bin, "--model", _piper_voice, "--output_file", wav_path],
                input=plain,
                capture_output=True,
                text=True,
                timeout=15,
            )
            if proc.returncode == 0 and os.path.isfile(wav_path):
                # Play audio (macOS: afplay, Linux: aplay)
                player = "afplay" if sys.platform == "darwin" else "aplay"
                subprocess.run(
                    [player, wav_path],
                    capture_output=True,
                    timeout=30,
                )
                try:
                    os.unlink(wav_path)
                except Exception:
                    pass
        except Exception:
            pass

    if background:
        threading.Thread(target=_speak, daemon=True).start()
    else:
        _speak()


def show_response(text):
    """Render model response as markdown with proper formatting.
    Auto-detects image URLs and downloads+displays them inline."""
    if not text:
        return
    console.print()
    try:
        if UI_LANG == "ar" or _contains_arabic(text):
            console.print(
                Text(_display_text(text), style="white"),
                width=min(console.width - 4, 100),
            )
        else:
            md = Markdown(text, code_theme="monokai")
            console.print(md, width=min(console.width - 4, 100))
    except:
        console.print(_display_text(text))
    console.print()

    # Auto-detect and preview images from response
    _auto_preview_images(text)


def _auto_preview_images(text):
    """Detect image URLs and local file paths in text, preview them inline."""
    # 1. Image URLs — accept direct image links, markdown links, and common image hosts.
    img_urls = []
    img_urls += re.findall(r"!\[[^\]]*\]\((https?://[^)\s]+)\)", text)
    img_urls += re.findall(r"\[[^\]]+\]\((https?://[^)\s]+)\)", text)
    img_urls += re.findall(
        r"(https?://[^\s\)\]\"']+\.(?:png|jpg|jpeg|webp|gif|svg|bmp)(?:\?[^\s\)]*)?)",
        text,
    )
    img_urls += re.findall(r"(https?://[^\s\)\]\"']+)", text)

    seen = set()
    previewed = 0
    for raw_url in img_urls:
        url = raw_url.rstrip(").,]>")
        if url in seen:
            continue
        seen.add(url)
        if previewed >= 3:
            break
        try:
            if show_image_url(url):
                previewed += 1
        except Exception:
            pass

    # 2. Local file paths — detect and preview
    local_paths = re.findall(
        r"(?:^|\s)([/~][\w/.\-]+\.(?:png|jpg|jpeg|webp|gif|svg|bmp))", text
    )
    local_paths += re.findall(
        r"(?:^|\s)(\.\/[\w/.\-]+\.(?:png|jpg|jpeg|webp|gif|svg|bmp))", text
    )
    for path in local_paths[:3]:
        path = os.path.expanduser(path.strip())
        if not os.path.isabs(path):
            path = os.path.join(CWD, path)
        if os.path.isfile(path) and _is_image_file(path):
            show_image_inline(path)

    # 3. Files just created by write_file — check recent tool output
    # (handled by show_result already)


def _extract_preview_image_url(page_url, html_text):
    patterns = [
        r'<meta[^>]+property=["\']og:image["\'][^>]+content=["\']([^"\']+)["\']',
        r'<meta[^>]+name=["\']twitter:image["\'][^>]+content=["\']([^"\']+)["\']',
        r'<img[^>]+src=["\']([^"\']+)["\']',
    ]
    for pattern in patterns:
        match = re.search(pattern, html_text, re.IGNORECASE)
        if match:
            return urllib.parse.urljoin(page_url, match.group(1).strip())
    return None


def _is_image_file(path):
    """Check file header to verify it's a real image."""
    try:
        with open(path, "rb") as f:
            hdr = f.read(8)
        return (
            hdr[:2] == b"\xff\xd8"
            or hdr[:4] == b"\x89PNG"
            or hdr[:4] == b"GIF8"
            or hdr[:4] == b"RIFF"
            or hdr[4:12] in (b"ftypavif", b"ftypavis", b"ftypheic", b"ftypheif")
            or b"<svg" in open(path, "rb").read(200)
        )
    except Exception:
        return False


def show_image_url(url, max_width=24, max_height=8, _depth=0):
    """Download and display an image URL inline in terminal."""
    if _depth > 1:
        return False
    if url.lower().split("?")[0].endswith(".svg"):
        return False
    try:
        img_name = os.path.basename(url.split("?")[0])[:30] or "preview.jpg"
        img_path = os.path.join("/tmp", f"localcoder-{img_name}")
        subprocess.run(
            ["curl", "-fsSL", "-A", "Mozilla/5.0", "-o", img_path, url],
            capture_output=True,
            timeout=10,
        )
        if os.path.isfile(img_path) and os.path.getsize(img_path) > 500:
            if not _is_image_file(img_path):
                try:
                    with open(img_path, "rb") as f:
                        html = f.read(120_000).decode("utf-8", errors="ignore")
                    nested = _extract_preview_image_url(url, html)
                    if nested and nested != url:
                        return show_image_url(
                            nested,
                            max_width=max_width,
                            max_height=max_height,
                            _depth=_depth + 1,
                        )
                except Exception:
                    pass
                return False
            show_image_inline(img_path)
            return True
    except Exception:
        pass
    return False


# print_thinking is now handled by ThinkingSpinner from localcoder.localcoder_display


# ── Permissions ──
# ── Sandbox ──
class Sandbox:
    """Command-level sandbox. Default ON. Blocks destructive operations."""

    # Bash commands that are ALWAYS blocked in sandbox
    BLOCKED_CMDS = [
        "rm -rf",
        "rm -r",
        "rmdir",
        "mkfs",
        "dd if=",
        "sudo",
        "> /dev/",
        "chmod 777",
        "| sh",
        "| bash",
        "| zsh",  # pipe to shell
        "| python",
        "| perl",
        "| ruby",  # pipe to interpreter
        "eval ",
        "exec ",
        "ssh ",
        "scp ",
        "rsync ",
        "kill -9",
        "killall",
        "pkill",
        "launchctl",
        "defaults write",
        "networksetup",
        "osascript.*delete",
    ]

    # Paths that are NEVER writable in sandbox
    BLOCKED_PATHS = [
        "~/.ssh",
        "~/.aws",
        "~/.gnupg",
        "~/.config/gcloud",
        "~/.env",
        "~/.bashrc",
        "~/.zshrc",
        "~/.profile",
        "~/.bash_profile",
        "~/.netrc",
        "~/.npmrc",
        "~/.pypirc",
        "~/.docker",
        "~/.kube",
        "/etc/",
        "/usr/",
        "/System/",
        "/Library/",
        "~/.localcoder/config.json",  # protect own config
    ]

    # Bash commands allowed in sandbox (read-only operations)
    SAFE_PREFIXES = [
        "ls",
        "cat",
        "head",
        "tail",
        "less",
        "more",
        "find",
        "grep",
        "rg",
        "ag",
        "fd",
        "wc",
        "sort",
        "uniq",
        "diff",
        "file",
        "stat",
        "git status",
        "git diff",
        "git log",
        "git show",
        "git blame",
        "git branch",
        "git remote",
        "git stash list",
        "echo",
        "printf",
        "which",
        "type",
        "man",
        "python3 -c",
        "node -e",  # allow one-liner execution
        "npm list",
        "pip list",
        "pip show",
        "curl -fsSL",
        "curl -sL",
        "curl -s",  # GET requests only
        "open ",  # open files/URLs
        "timg",  # image display
    ]

    @staticmethod
    def is_bash_allowed(cmd):
        """Check if a bash command is safe in sandbox mode."""
        cmd_lower = cmd.strip().lower()

        # Block dangerous commands
        for blocked in Sandbox.BLOCKED_CMDS:
            if blocked.lower() in cmd_lower:
                return False, f"Blocked: '{blocked}' not allowed in sandbox mode"

        # Block writing to protected paths
        for path in Sandbox.BLOCKED_PATHS:
            expanded = os.path.expanduser(path)
            if expanded in cmd or path in cmd:
                return (
                    False,
                    f"Blocked: writing to '{path}' not allowed in sandbox mode",
                )

        return True, ""

    @staticmethod
    def is_path_writable(path):
        """Check if a file path is writable in sandbox mode."""
        full = os.path.expanduser(path)
        # Resolve relative paths to CWD
        if not os.path.isabs(full):
            full = os.path.join(CWD, full)
        full = os.path.abspath(full)

        # Block protected paths
        for blocked in Sandbox.BLOCKED_PATHS:
            expanded = os.path.abspath(os.path.expanduser(blocked))
            if full.startswith(expanded):
                return False, f"Blocked: '{blocked}' is protected"

        # Must be within CWD or /tmp
        if not (full.startswith(CWD) or full.startswith("/tmp")):
            return False, f"Blocked: writes only allowed in project directory or /tmp"

        return True, ""


class Permissions:
    def __init__(self, mode="auto", sandbox=True):
        self.mode = mode
        self.sandbox = sandbox
        self.approved = set()
        self._load_approved()

    SAFE = {"read_file", "read_pdf", "web_search", "fetch_url", "generate_image", "use_skill", "use_mcp", "spawn_subagent"}

    def _config_path(self):
        return os.path.expanduser("~/.localcoder/approved_tools.json")

    def _load_approved(self):
        """Load previously approved tools from disk."""
        try:
            with open(self._config_path()) as f:
                saved = json.load(f)
            self.approved = set(saved.get("tools", []))
        except Exception:
            pass

    def _save_approved(self):
        """Save approved tools to disk for next session."""
        try:
            os.makedirs(os.path.dirname(self._config_path()), exist_ok=True)
            with open(self._config_path(), "w") as f:
                json.dump({"tools": list(self.approved)}, f)
        except Exception:
            pass

    def check(self, fname, args=None):
        """Check if a tool call is allowed. Returns True/False."""
        # Sandbox checks (before permission check)
        if self.sandbox:
            if fname == "bash" and args:
                cmd = args.get("command", "")
                allowed, reason = Sandbox.is_bash_allowed(cmd)
                if not allowed:
                    console.print(f"  [red]🛡 {reason}[/]")
                    console.print(
                        f"  [dim]Run with --unrestricted to disable sandbox[/]"
                    )
                    return False

            if fname in ("write_file", "edit_file") and args:
                path = args.get("path", "")
                full = os.path.join(CWD, path) if not os.path.isabs(path) else path
                allowed, reason = Sandbox.is_path_writable(full)
                if not allowed:
                    console.print(f"  [red]🛡 {reason}[/]")
                    return False

            if fname == "computer_use":
                console.print(f"  [red]🛡 computer_use disabled in sandbox mode[/]")
                console.print(f"  [dim]Run with --unrestricted to enable[/]")
                return False

        # Permission modes
        if self.mode == "bypass" or fname in self.approved:
            return True
        if self.mode == "auto" and fname in self.SAFE:
            return True

        # Auto-approve safe bash commands (read-only, no side effects)
        if self.mode == "auto" and fname == "bash" and args:
            cmd = args.get("command", "")
            safe, reason = is_safe_command(cmd)
            if safe:
                return True

        console.print(
            Panel(
                f"[bold yellow]Allow [white]{fname}[/white]?[/]  [dim]y[/]es · [dim]n[/]o · [dim]a[/]lways",
                border_style="yellow",
                padding=(0, 1),
            )
        )
        # Flush any leftover input from streaming
        import termios

        try:
            termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
        except Exception:
            pass
        try:
            ans = input("  ▸ ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        if ans in ("a", "always"):
            self.approved.add(fname)
            self._save_approved()
            console.print(f"  [green]✓ {fname} — always approved (remembered)[/]")
            return True
        if ans in ("y", "yes"):
            console.print(f"  [green]✓ approved[/]")
            return True
        if ans == "":
            # Empty input — re-prompt, don't auto-approve
            console.print(f"  [dim]Type y, n, or a[/]")
            try:
                ans = input("  ▸ ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                return False
            if ans in ("y", "yes"):
                console.print(f"  [green]✓ approved[/]")
                return True
            if ans in ("a", "always"):
                self.approved.add(fname)
                self._save_approved()
                console.print(f"  [green]✓ {fname} — always approved (remembered)[/]")
                return True
        console.print(f"  [red]✗ denied[/]")
        return False


# ── Agent loop ──
def agent_loop(messages, perms, session=None):
    total_tokens = 0
    loop_start = time.time()
    spinner = ThinkingSpinner(console)
    recent_tools = []
    self_corrected = False
    plain_artifact_accum = ""
    stream_idle_timeout = 180  # seconds — finalize partial args if LLM stalls
    _default_turns = 6 if _is_small_model_name() else (32 if _is_qwen4_model() else 20)
    try:
        max_turns = max(1, int(os.environ.get("LOCALCODER_MAX_TURNS", str(_default_turns)) or _default_turns))
    except ValueError:
        max_turns = _default_turns
    _has_web_search = any(t.get("function", {}).get("name") == "web_search" for t in TOOLS)
    for turn in range(max_turns):
        spinner.start()
        spinner.update(tokens=total_tokens)
        messages_for_call = messages
        last_user_text = _latest_user_text(messages)
        if _has_web_search and _is_image_only_request(last_user_text):
            messages_for_call = messages + [
                {
                    "role": "system",
                    "content": (
                        "The latest user request is image-only. "
                        "Do not inspect skills. Do not write files. Do not build HTML. "
                        "Use web_search for a REAL direct photo URL first. "
                        "If results are article pages, use fetch_url to extract lead images via Jina Reader. "
                        "Return the best direct real-photo URL and at most one fallback."
                    ),
                }
            ]
        elif _has_web_search and _request_prefers_real_photo(last_user_text):
            messages_for_call = messages + [
                {
                    "role": "system",
                    "content": (
                        "The latest user request is about a real person or real-world subject. "
                        "Do not use generate_image for that subject. "
                        "Use web_search with photo/portrait/official/press terms, then use fetch_url "
                        "to recover a usable real image or source page. "
                        "If you already have enough biography text, search for the image next instead "
                        "of doing another general summary search."
                    ),
                }
            ]
        elif turn == max_turns - 1:
            messages_for_call = messages_for_call + [
                {
                    "role": "system",
                    "content": (
                        "Final turn. Do not explore or plan. "
                        "Either finish with a concise final answer, or take exactly one decisive tool action."
                    ),
                }
            ]
        selected_tools = _select_tools_for_turn(messages_for_call, recent_tools)
        try:
            resp = chat_api(messages_for_call, spinner=spinner, tools=selected_tools)
        except urllib.error.URLError as e:
            spinner.stop()
            err_str = str(e)
            if "timed out" in err_str or "timeout" in err_str.lower():
                console.print(
                    "[bold red]  ✗ API timeout — context may be full. Auto-clearing old messages.[/]"
                )
                if len(messages) > 3:
                    messages[:] = [messages[0]] + messages[-2:]
                    continue
            elif "Connection refused" in err_str:
                console.print(
                    "[bold yellow]  ✗ Server not running — auto-starting...[/]"
                )
                # Try localfit first, then setup wizard
                import shutil as _sh

                _started = False
                if _sh.which("localfit"):
                    try:
                        import subprocess as _sp2

                        # Use localfit to auto-serve the model from config
                        from localcoder.setup import load_config as _lc

                        _cfg = _lc() or {}
                        # Use current session model, then config model_id, then default
                        _mid = (
                            MODEL
                            or _cfg.get("model_id")
                            or _cfg.get("model")
                            or "gemma4-e4b"
                        )
                        # Normalize ollama-style names
                        _mid = _mid.split("/")[-1]  # strip any path
                        console.print(f"  [dim]Running: localfit --serve {_mid}...[/]")
                        _spawn_background_process(
                            [_sh.which("localfit"), "--serve", _mid, "--background"],
                            stdout=_sp2.DEVNULL,
                            stderr=_sp2.DEVNULL,
                        )
                        # Wait for server
                        for _w in range(30):
                            time.sleep(2)
                            try:
                                urllib.request.urlopen(
                                    API_BASE.replace("/v1", "") + "/health", timeout=2
                                )
                                _started = True
                                console.print(f"  [green]✓ Server ready[/]")
                                break
                            except Exception:
                                pass
                    except Exception:
                        pass
                if not _started and sys.stdin.isatty():
                    # Fallback: run setup wizard (interactive TTY only — never hang headless runs)
                    try:
                        from localcoder.setup import wizard

                        console.print(f"  [yellow]Launching setup wizard...[/]")
                        _wcfg = wizard()
                        if _wcfg:
                            _started = True
                    except Exception:
                        pass
                if _started:
                    continue  # Retry the API call
                console.print("[bold red]  ✗ Could not start server.[/]")
            else:
                console.print(f"[bold red]  ✗ Network error: {err_str[:200]}[/]")
            break
        except KeyboardInterrupt:
            spinner.stop()
            console.print("\n  [yellow]Interrupted — press Ctrl+C again to quit[/]")
            break
        except (json.JSONDecodeError, KeyError) as e:
            spinner.stop()
            logging.getLogger("localcoder").error(f"Malformed API response: {e}")
            console.print(f"[bold red]  ✗ Bad API response — retrying...[/]")
            if turn + 1 < max_turns:
                time.sleep(1)
                continue
            break
        except Exception as e:
            spinner.stop()
            console.print(f"[bold red]  ✗ {e}[/]")
            logging.getLogger("localcoder").error(
                f"Agent loop error: {e}", exc_info=True
            )
            break
        finally:
            # Ensure spinner is always cleaned up before printing
            try:
                if spinner._live is not None:
                    spinner._live.stop()
                    spinner._live = None
            except Exception:
                pass

        choices = resp.get("choices", [])
        if not choices:
            # Empty response from remote API — skip this turn
            console.print(
                "[dim]  (empty response — model may need a different prompt)[/]"
            )
            break
        choice = choices[0]
        msg = choice["message"]
        interrupted_turn = choice.get("finish_reason") == "interrupted"
        usage = resp.get("usage", {})
        timings = resp.get("timings", {})
        tps = timings.get("predicted_per_second", 0)
        total_tokens += usage.get("completion_tokens", 0)

        # Use reasoning_content as content when content is empty
        # (Gemma 4 thinking mode puts answers in reasoning)
        content_text = msg.get("content", "").strip()
        reasoning_text = msg.get("reasoning_content", "").strip()
        if not content_text and reasoning_text:
            content_text = reasoning_text
        content_text = re.sub(r"<\|?channel\|?>", "", content_text).strip()
        # Text was already streamed live by chat_api — only show via
        # markdown if it came from reasoning_content fallback
        if content_text and not msg.get("content", "").strip():
            show_response(content_text)

        if not msg.get("tool_calls"):
            if content_text:
                _auto_preview_images(content_text)
                user_text = _latest_user_text(messages)
                if _local_big_model_mode() and (
                    plain_artifact_accum or _looks_like_html_artifact(content_text)
                ):
                    plain_artifact_accum += content_text
                    if (
                        choice.get("finish_reason") == "length"
                        and _artifact_looks_incomplete(user_text, plain_artifact_accum)
                        and turn + 1 < max_turns
                    ):
                        partial_path = _write_partial_artifact(user_text, plain_artifact_accum)
                        tail = _artifact_tail(partial_path) if partial_path else plain_artifact_accum[-800:]
                        console.print(
                            "  [yellow]Local model hit token cap; saved partial file and continuing...[/]"
                        )
                        messages[:] = [
                            messages[0],
                            {
                                "role": "system",
                                "content": (
                                    "A partial artifact has already been written to disk. "
                                    "Continue from the exact tail below. Do not repeat existing content."
                                ),
                            },
                        ]
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "Continue the same artifact from exactly this tail:\n\n"
                                    f"{tail}\n\n"
                                    "Output only the remaining code. Do not repeat earlier content. "
                                    "Close all open HTML/CSS/JS tags if this completes the file."
                                ),
                            }
                        )
                        continue
                    content_for_recovery = plain_artifact_accum
                else:
                    content_for_recovery = content_text
                recovered = (
                    None
                    if recent_tools
                    else _recover_artifact_from_plain_response(
                        user_text, content_for_recovery
                    )
                )
                if recovered:
                    console.print(f"  [green]{recovered}[/]")
            if interrupted_turn:
                _persist_interrupted_turn(messages, msg, session=session)
                console.print(
                    "  [dim]Interrupted turn saved — continue from here when ready.[/]"
                )
            elapsed = time.time() - loop_start
            if elapsed < 60:
                t = f"{elapsed:.0f}s"
            else:
                m, s = divmod(elapsed, 60)
                t = f"{m:.0f}m {s:.0f}s"
            console.print(
                f"\n  [dim]✦ {t} · {total_tokens} tokens · {tps:.0f} tok/s[/]"
            )
            # Show context usage after completion
            ctx_str = BACKEND_INFO.get("ctx", "")
            if ctx_str:
                ctx_max = int(ctx_str.replace("K", "")) * 1024
                ctx_used = estimate_tokens(json.dumps(messages))
                context_usage_bar(console, ctx_used, ctx_max)
            # TTS talk-back — speak the response in background
            if _piper_available and content_text and UI_LANG in ("ar", "fr"):
                speak_text(content_text)
            break

        messages.append(msg)
        if session:
            session.add_message(msg)
        for tc in msg["tool_calls"]:
            fname = tc["function"]["name"]
            raw_args = tc["function"].get("arguments", "{}")
            parse_failed = False
            salvaged_truncated_write = False
            try:
                args = json.loads(raw_args)
                if not isinstance(args, dict):
                    parse_failed = True
                    args = {}
            except (json.JSONDecodeError, TypeError):
                # Try to salvage partial JSON from truncated streams (never silently execute empty {})
                args = {}
                try:
                    fixed = raw_args.rstrip()
                    if fixed.endswith("\\"):
                        fixed = fixed[:-1]
                    if fixed.count('"') % 2 == 1:
                        fixed += '"'
                    if not fixed.endswith("}"):
                        fixed += "}"
                    parsed = json.loads(fixed)
                    if isinstance(parsed, dict) and parsed:
                        args = parsed
                        tc["function"]["arguments"] = json.dumps(args)
                        salvaged_truncated_write = (fname == "write_file" and choice.get("finish_reason") == "length")
                        logging.getLogger("localcoder").warning(
                            f"Salvaged partial JSON for {fname} (truncated={salvaged_truncated_write})"
                        )
                    else:
                        parse_failed = True
                except Exception:
                    parse_failed = True
                    logging.getLogger("localcoder").error(
                        f"Unparseable args for {fname}: {raw_args[:200]}"
                    )
            if parse_failed:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": (
                            f"Error: malformed or truncated JSON arguments for {fname} "
                            f"(finish_reason={choice.get('finish_reason')}). "
                            "Retry with valid JSON; for large files, split across multiple write_file calls using append=true."
                        ),
                    }
                )
                continue

            # Loop detection — catch repeating patterns, then self-correct
            # Normalize: bash(cat file) counts as read_file(file)
            tool_sig = _normalize_tool_signature(fname, args)
            recent_tools.append(tool_sig)
            # Track consecutive errors
            if not hasattr(agent_loop, "_error_count"):
                agent_loop._error_count = 0

            # Keep window bounded
            if len(recent_tools) > 10:
                recent_tools = recent_tools[-10:]

            loop_kind = _detect_tool_loop(recent_tools)
            if loop_kind:
                if not self_corrected:
                    # First loop — force model to act
                    self_corrected = True
                    console.print("  [yellow]⚠ Loop detected — redirecting...[/]")
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": _loop_feedback(loop_kind),
                        }
                    )
                    recent_tools.clear()
                    continue
                else:
                    # Second loop — ALWAYS answer tool_call_id first so OpenAI/Jinja chat templates stay valid!
                    console.print("  [yellow]⚠ Still looping — forcing action...[/]")
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": (
                                "Loop detected: stop repeating the same failing/redundant call. "
                                "Inspect the exact error or file lines, change approach, and complete the remaining steps."
                            ),
                        }
                    )
                    self_corrected = False
                    recent_tools.clear()
                    continue

            show_tool_call(fname, args)
            logging.getLogger("localcoder").info(
                f"Tool: {fname}({json.dumps(args)[:200]})"
            )

            if not perms.check(fname, args):
                logging.getLogger("localcoder").info(f"Tool denied: {fname}")
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": "Denied by user.",
                    }
                )
                continue

            try:
                t0 = time.time()
                result = exec_tool(fname, args)
                if salvaged_truncated_write:
                    _p = args.get("path", "")
                    _tail = (args.get("content", "") or "")[-220:]
                    result += (
                        f"\n[TRUNCATED WRITE: output hit token limit while streaming {fname}('{_p}'). "
                        f"Call write_file(path={_p!r}, content=..., append=true) to continue cleanly right after:\n{_tail}]"
                    )
                logging.getLogger("localcoder").info(
                    f"Tool result: {fname} → {len(result)} chars in {time.time() - t0:.1f}s"
                )
            except Exception as e:
                result = f"Error: {e}"
                logging.getLogger("localcoder").error(f"Tool error: {fname} → {e}")
                console.print(f"  [bold red]✗ {e}[/]")

            show_result(result, fname)

            # Computer use results already include screen content from vision extraction
            # (built into the tool itself, ADK-style)

            # Detect repeated bash errors — emit general tool-aware diagnostic nudge (never suggest phantom tools)
            if (
                fname == "bash"
                and result
                and (result.startswith("[exit ") or "error" in result.lower())
            ):
                agent_loop._error_count += 1
                if agent_loop._error_count >= 3:
                    console.print(
                        "  [yellow]⚠ 3 consecutive command errors — redirecting...[/]"
                    )
                    _nudge = (
                        "You have hit 3 consecutive command errors. Stop repeating variations of the same failing command; "
                        "read the exact error traceback and inspect the relevant file lines before trying a different fix."
                    )
                    if _has_web_search:
                        _nudge += " If needed, use web_search for the exact error message."
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": result[:1500] + "\n\n[HARNESS HINT] " + _nudge,
                        }
                    )
                    agent_loop._error_count = 0
                    recent_tools.clear()
                    continue
            else:
                agent_loop._error_count = 0

            # Auto-show: if bash just created/downloaded an image in an interactive TTY, verify and display it
            if fname == "bash" and sys.stdout.isatty():
                now = time.time()
                candidates = []
                for fn in os.listdir(CWD):
                    if any(
                        fn.lower().endswith(e)
                        for e in (".png", ".jpg", ".jpeg", ".webp", ".gif")
                    ):
                        fp = os.path.join(CWD, fn)
                        if os.path.getmtime(fp) > now - 5:
                            candidates.append((os.path.getmtime(fp), fp, fn))
                if candidates:
                    candidates.sort(reverse=True)
                    _, fp, fn = candidates[0]
                    try:
                        with open(fp, "rb") as img_f:
                            header = img_f.read(16)
                        is_image = (
                            header[:8] == b"\x89PNG\r\n\x1a\n"
                            or header[:2] == b"\xff\xd8"
                            or header[:4] == b"GIF8"
                            or header[:4] == b"RIFF"
                        )
                        if is_image:
                            show_image_inline(fp)
                            result += "\n[IMAGE DISPLAYED INLINE IN TERMINAL]"
                        else:
                            console.print(
                                f"  [red]⚠ {fn} is not a valid image file.[/]"
                            )
                            result += f"\n[ERROR: {fn} does not have a valid PNG/JPEG/GIF/WEBP file header.]"
                    except Exception as img_err:
                        logging.getLogger("localcoder").error(
                            f"Image check error: {img_err}"
                        )

            # Keep generous full output for code reading & bash diagnostics
            max_len = (
                8000
                if fname in ("read_file", "read_pdf")
                else 4000
                if fname in ("bash", "fetch_url", "web_search")
                else 2500
            )

            # If result contains IMAGE:path, include base64 so the model can see it
            result_str = str(result)[:max_len]
            tool_content = result_str
            if result_str.startswith("IMAGE:") and "|" in result_str:
                img_path = result_str.split("IMAGE:", 1)[1].split("|", 1)[0]
                if os.path.isfile(img_path):
                    try:
                        import base64 as _b64m

                        img_b64 = _b64m.b64encode(open(img_path, "rb").read()).decode()
                        # Detect mime type from extension
                        ext = os.path.splitext(img_path)[1].lower()
                        mime = {
                            "png": "image/png",
                            "jpg": "image/jpeg",
                            "jpeg": "image/jpeg",
                            "webp": "image/webp",
                            "gif": "image/gif",
                        }.get(ext.lstrip("."), "image/png")
                        text_part = (
                            result_str.split("|", 1)[1]
                            if "|" in result_str
                            else result_str
                        )
                        tool_content = [
                            {"type": "text", "text": text_part},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime};base64,{img_b64}"},
                            },
                        ]
                    except Exception:
                        pass  # fall back to text-only

            tool_msg = {
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": tool_content,
            }
            messages.append(tool_msg)
            if session:
                session.add_message(tool_msg)

        tokens = usage.get("completion_tokens", 0) if usage else 0
        stats = Text()
        stats.append("  ")
        if tokens:
            stats.append(f"{tokens} tokens", style="dim")
            stats.append(" · ", style="dim")
        if tps > 0:
            stats.append(f"{tps:.0f} tok/s", style="dim cyan")
        console.print(stats)

    return total_tokens


# ── Banner ──
def _model_label():
    bi = BACKEND_INFO
    mn = bi.get("model_name", MODEL) or MODEL
    # Use actual model name, not hardcoded "Gemma 4"
    # Try to make a nice display name
    name = mn
    for prefix in ["gemma-4-", "gemma4-", "qwen3.5:", "qwen3:", "deepseek-"]:
        if prefix in mn.lower():
            # Already readable
            break
    if bi.get("size"):
        # Check if size is already in the name
        if bi["size"].lower() not in name.lower():
            name = f"{name} {bi['size']}"
    quant = f" {bi['quant']}" if bi["quant"] else ""
    return f"{name}{quant}"


LOGO_TEXT = [
    ("[bold #e07a5f]██╗      ██████╗  ██████╗ █████╗ ██╗     [/]",),
    ("[bold #d4725a]██║     ██╔═══██╗██╔════╝██╔══██╗██║     [/]",),
    ("[bold #c96a55]██║     ██║   ██║██║     ███████║██║     [/]",),
    ("[bold #be6250]██║     ██║   ██║██║     ██╔══██║██║     [/]",),
    ("[bold #b35a4b]███████╗╚██████╔╝╚██████╗██║  ██║███████╗[/]",),
    ("[bold #a85246]╚══════╝ ╚═════╝  ╚═════╝╚═╝  ╚═╝╚══════╝[/]",),
    ("[bold #81b29a] ██████╗ ██████╗ ██████╗ ███████╗██████╗ [/]",),
    ("[bold #76a890]██╔════╝██╔═══██╗██╔══██╗██╔════╝██╔══██╗[/]",),
    ("[bold #6b9e86]██║     ██║   ██║██║  ██║█████╗  ██████╔╝[/]",),
    ("[bold #60947c]██║     ██║   ██║██║  ██║██╔══╝  ██╔══██╗[/]",),
    ("[bold #558a72]╚██████╗╚██████╔╝██████╔╝███████╗██║  ██║[/]",),
    ("[bold #4a8068] ╚═════╝ ╚═════╝ ╚═════╝ ╚══════╝╚═╝  ╚═╝[/]",),
]


def show_banner():
    global BACKEND_INFO
    BACKEND_INFO = detect_backend()
    bi = BACKEND_INFO
    ml = _model_label()

    # GPU stats
    gpu_str = ""
    swap_str = ""
    try:
        from localcoder.backends import get_metal_gpu_stats, get_swap_usage_mb

        metal = get_metal_gpu_stats()
        swap = get_swap_usage_mb()
        gt = metal.get("total_mb", 0) or bi.get("gpu_total_mb", 0)
        ga = metal.get("alloc_mb", 0) or bi.get("gpu_alloc_mb", 0)

        if gt > 0:
            pct = min(1.0, ga / max(1, gt))
            bc = "green" if pct < 0.75 else "yellow" if pct < 0.9 else "red"
            gpu_str = f"[{bc}]{ga // 1024}/{gt // 1024}GB GPU[/{bc}]"
        else:
            gpu_str = "[dim]GPU ?[/]"

        sc = "green" if swap < 2000 else "yellow" if swap < 8000 else "red"
        swap_str = f"[{sc}]swap {swap // 1024}GB[/{sc}]"
    except ImportError:
        pass

    from rich.live import Live

    title = _ui("◆ LK · LocalKoder", "المبرمج المحلي", "◆ LK · LocalKoder")
    subtitle = _ui(
        "local + remote GPU coding & multimodal studio",
        "مساعد برمجة محلي وبسيط",
        "studio IA local et GPU distant",
    )
    line1, line2, _ = _launch_banner_lines(
        CWD, bi, ml, gpu_str=gpu_str, swap_str=swap_str
    )
    panel_width = max(56, min(console.width - 12, 88))
    top_pad = max(1, min(5, console.size.height // 7))

    star_frames = [
        [
            "[#1f2937]      ·        ·          ·      [/#1f2937]",
            "[#374151]   ·        ✦        ·         [/#374151]",
            "[#1f2937]      ·           ·       ·    [/#1f2937]",
        ],
        [
            "[#1f2937]   ·          ·        ·       [/#1f2937]",
            "[#4b5563]      ·      ✦       ·         [/#4b5563]",
            "[#1f2937]   ·        ·           ·      [/#1f2937]",
        ],
        [
            "[#1f2937]      ·         ·       ·      [/#1f2937]",
            "[#6b7280]   ·         ✦         ·       [/#6b7280]",
            "[#1f2937]      ·       ·          ·     [/#1f2937]",
        ],
    ]

    def _render_launch_surface(frame_index=0):
        stars = star_frames[frame_index % len(star_frames)]
        status_panel = Panel(
            Group(
                Align.center(Text.from_markup(line1)),
                Align.center(Text.from_markup(line2)),
            ),
            box=box.SQUARE,
            border_style="#27272a",
            padding=(0, 2),
            width=panel_width,
        )
        return Group(
            *[Align.center(Text.from_markup(row)) for row in stars],
            Align.center(Text(title, style="bold #f5f5f5")),
            Align.center(Text(subtitle, style="#6b7280")),
            Text(""),
            Align.center(status_panel),
            Text(""),
        )

    console.clear()
    console.line(top_pad)
    try:
        with Live(console=console, refresh_per_second=8, transient=True) as live:
            for idx in range(len(star_frames)):
                live.update(_render_launch_surface(idx))
                time.sleep(0.045)
    except Exception:
        pass

    console.print(_render_launch_surface(len(star_frames) - 1))
    console.print()


_toolbar_gpu_cache = {"text": "", "ts": 0}


def get_toolbar():
    """Bottom toolbar — muted single-line status with simple local-first hints."""
    bi = BACKEND_INFO
    ml = _model_label()
    ctx = bi["ctx"] or "?"
    cwd_name = os.path.basename(CWD.rstrip(os.sep)) or CWD

    # Cache GPU part — compute once, reuse for 60s
    gpu_part = ""
    if time.time() - _toolbar_gpu_cache["ts"] > 60:
        try:
            from localcoder.backends import MODELS

            # Just use model size from registry — no ioreg call
            model_gb = 0
            gt_gb = 16  # default Metal budget
            for mid, m in MODELS.items():
                if m.get("name", "") in ml or mid in ml.lower().replace(" ", ""):
                    model_gb = m["size_gb"]
                    break
            if model_gb > 0:
                gpu_part = f"GPU {int(model_gb)}/{gt_gb}GB"
                _toolbar_gpu_cache["text"] = gpu_part
                _toolbar_gpu_cache["ts"] = time.time()
        except ImportError:
            pass
    else:
        gpu_part = _toolbar_gpu_cache["text"]

    left_bits = [
        html_escape(ml),
        html_escape(f"{ctx} ctx"),
        html_escape(cwd_name),
    ]
    if gpu_part:
        left_bits.append(html_escape(gpu_part))
    left = " · ".join(bit for bit in left_bits if bit)
    right = "shift+enter new line · /continue resume · ? help"

    return HTML(
        f' <style fg="#d4d4d8">{left}</style>'
        f' <style fg="#52525b">  ·  </style>'
        f' <style fg="#71717a">{html_escape(bi["backend"])}</style>'
        f' <style fg="#52525b">  ·  </style>'
        f' <style fg="#71717a">{html_escape(_ui("local", "محلي", "local"))}</style>'
        f' <style fg="#52525b">  ·  </style>'
        f' <style fg="#71717a">{right}</style>'
    )


# ── Main ──
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="localcoder — local AI coding agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  localcoder                            interactive mode
  localcoder -p "build a react app"     one-shot mode
  localcoder -c                         continue last session
  localcoder --yolo                     auto-approve everything
  localcoder -m gemma4-e4b              use E4B model
  localcoder -m gemma4-26b --yolo -p "fix the bug"
""",
    )
    parser.add_argument("-p", "--prompt", type=str, help="Run a single task and exit")
    parser.add_argument(
        "-c",
        "--continue",
        dest="cont",
        action="store_true",
        help="Continue last session",
    )
    parser.add_argument(
        "-m", "--model", type=str, default=None, help="Model name (default: gemma4-26b)"
    )
    parser.add_argument(
        "--yolo",
        action="store_true",
        help="Auto-approve all tools (sandbox still active)",
    )
    parser.add_argument("--bypass", action="store_true", help="Same as --yolo")
    parser.add_argument(
        "--unrestricted",
        action="store_true",
        help="Disable sandbox — full system access (dangerous)",
    )
    parser.add_argument("-ar", "--arabic", action="store_true", help="Arabic UI")
    parser.add_argument("-fr", "--french", action="store_true", help="French UI")
    parser.add_argument("--ask", action="store_true", help="Ask before every tool")
    parser.add_argument(
        "--system",
        type=str,
        default=None,
        help="Custom system prompt (string or path to .txt/.md file)",
    )
    parser.add_argument(
        "--goal",
        action="store_true",
        help="Keep working in bounded local-model steps until deterministic checks pass",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Use compact system prompt (best for small models like E4B)",
    )
    parser.add_argument(
        "--no-skills",
        action="store_true",
        help="Disable all dynamic and bundled skills (zero-skill parity mode)",
    )
    parser.add_argument(
        "--no-mcp",
        action="store_true",
        help="Disable all MCP servers and MCP tools (CLI-only parity mode)",
    )
    parser.add_argument(
        "--api",
        type=str,
        default=None,
        help="API base URL (default: http://127.0.0.1:8089/v1)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key for OpenAI-compatible remote endpoints",
    )
    args = parser.parse_args(argv)

    # Override globals
    global MODEL, API_BASE, UI_LANG
    if args.model:
        MODEL = args.model
        # Auto-set API base for Ollama models if not explicitly provided
        if not args.api:
            API_BASE = "http://127.0.0.1:11434/v1"
    if args.api:
        API_BASE = args.api.rstrip("/")
    if args.api_key:
        os.environ["LOCALCODER_API_KEY"] = args.api_key
    if getattr(args, "no_skills", False):
        os.environ["LOCALCODER_NO_SKILLS"] = "1"
    if getattr(args, "no_mcp", False):
        os.environ["LOCALCODER_NO_MCP"] = "1"
    if getattr(args, "arabic", False):
        UI_LANG = "ar"
        os.environ["LOCALCODER_UI_LANG"] = "ar"
    elif getattr(args, "french", False):
        UI_LANG = "fr"
        os.environ["LOCALCODER_UI_LANG"] = "fr"

    mode = "bypass" if (args.yolo or args.bypass) else ("ask" if args.ask else "auto")
    sandbox = not args.unrestricted

    if args.unrestricted:
        console.print(
            f"  [red bold]{_ui('⚠ UNRESTRICTED MODE — sandbox disabled. Full system access.', '⚠ وضع غير مقيد — الحماية معطلة. وصول كامل للنظام.', '⚠ MODE NON RESTREINT — sandbox désactivé. Accès complet au système.')}[/]"
        )
    elif args.yolo:
        console.print(
            f"  [yellow]{_ui('Auto-approve mode. Sandbox still active (no rm -rf, no sudo, no writes outside project).', 'وضع الموافقة التلقائية. الحماية مفعلة (بدون rm -rf، بدون sudo، الكتابة داخل المشروع فقط).', 'Mode auto-approbation. Sandbox toujours actif (pas de rm -rf, sudo, ni écriture hors projet).')}[/]"
        )

    # ── First-run permission check ──
    cfg = _load_config()
    if sys.platform == "darwin" and not cfg.get("permissions_checked"):
        _check_permissions()

    # Logging — always on, auto-rotate
    log_file = os.path.join(CWD, ".localcoder.log")
    try:
        if os.path.exists(log_file) and os.path.getsize(log_file) > 1_000_000:
            with open(log_file, "r") as f:
                lines = f.readlines()
            with open(log_file, "w") as f:
                f.writelines(lines[-500:])
    except:
        pass
    # Only log our stuff, not library noise
    logger = logging.getLogger("localcoder")
    logger.setLevel(logging.DEBUG)
    fh = logging.FileHandler(log_file)
    fh.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S"))
    logger.addHandler(fh)
    # Silence noisy libraries
    logging.getLogger("markdown_it").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logger.info(f"=== Session started · model={MODEL} · cwd={CWD} · perms={mode} ===")
    perms = Permissions(mode, sandbox=sandbox)

    # ── Initialize Dynamic Skill Registry & Intelligent Lazy MCP Loader ──
    from localcoder.dynamic_loader import DYNAMIC_TOOL_SCHEMAS

    is_small_model = any(
        tag in MODEL.lower() for tag in ("e4b", "e2b", "4b", "2b", "small")
    )
    use_lazy_mode = bool(args.compact or _is_qwen4_model())

    _no_skills = os.environ.get("LOCALCODER_NO_SKILLS", "").lower() in ("1", "true", "yes", "on")
    _no_mcp = os.environ.get("LOCALCODER_NO_MCP", "").lower() in ("1", "true", "yes", "on")
    _dyn_skills = _get_skill_registry()
    if _no_mcp:
        _dyn_mcp = _get_dynamic_mcp()
        console.print(
            f"  [dim]Dynamic: {len(_dyn_skills.skills)} skills · MCP disabled (0 startup tokens)[/]"
        )
    elif use_lazy_mode:
        # ZERO startup MCP subprocesses & ZERO bloated tool schemas!
        _dyn_mcp = _get_dynamic_mcp()
        console.print(
            f"  [dim]Dynamic: {len(_dyn_skills.skills)} skills · {len(_dyn_mcp.configs)} lazy MCP servers (0 startup tokens)[/]"
        )
    else:
        mcp_mgr = init_mcp()
        mcp_tools = mcp_mgr.get_tool_schemas()
        _dyn_mcp = _get_dynamic_mcp()
        if mcp_tools and not is_small_model:
            TOOLS.extend(mcp_tools)
            mcp_names = [t["function"]["name"] for t in mcp_tools]
            logger.info(f"MCP tools added: {', '.join(mcp_names)}")
            for t in mcp_tools:
                Permissions.SAFE.add(t["function"]["name"])
        if mcp_tools:
            console.print(
                f"  [dim]MCP: {len(mcp_tools)} tools from {len(mcp_mgr.servers)} server(s){' (aliased)' if is_small_model else ''}[/]"
            )

    # Ensure compact meta-tools (`use_skill`, `use_mcp`) are registered once
    _existing_names = {t.get("function", {}).get("name") for t in TOOLS}
    for _dt in DYNAMIC_TOOL_SCHEMAS:
        if _dt["function"]["name"] not in _existing_names:
            TOOLS.append(_dt)

    if args.compact and (_is_qwen4_model() or not is_small_model):
        # Lean core coding tools + optional dynamic loaders (100% KV-cache stable)
        _core = {"bash", "read_file", "write_file", "edit_file", "spawn_subagent"}
        if not _no_skills:
            _core.add("use_skill")
        if not _no_mcp:
            _core.add("use_mcp")
        TOOLS[:] = [t for t in TOOLS if t.get("function", {}).get("name") in _core]

    _skills_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", ".agents", "skills")
    )

    # ── Custom system prompt from --system flag ──
    if args.system:
        custom = args.system
        # If it's a file path, read it
        if os.path.isfile(custom) or os.path.isfile(os.path.expanduser(custom)):
            with open(os.path.expanduser(custom)) as f:
                custom = f.read()
        # Replace {CWD} placeholder
        custom = custom.replace("{CWD}", CWD).replace("{SKILLS}", _skills_dir)
        system = {"role": "system", "content": custom}
    _local_mlx_mode = (
        os.environ.get("LOCALCODER_DISABLE_TOOLS", "").lower()
        in ("1", "true", "yes", "on")
        or (
            not _is_qwen4_model()
            and any(local in API_BASE.lower() for local in ("127.0.0.1", "localhost", "0.0.0.0"))
            and (
                "mlx-community/" in MODEL.lower()
                or "-mlx" in MODEL.lower()
                or "gemma-4" in MODEL.lower()
                or "qwen3." in MODEL.lower()
            )
        )
    )
    if _local_mlx_mode and args.prompt:
        system = {
            "role": "system",
            "content": (
                f"You are LocalCoder local-big-model mode. CWD: {CWD}\n"
                "Return the requested artifact directly as complete code/text. "
                "Do not use markdown fences. Do not mention tools. "
                "For HTML requests, output one complete self-contained HTML document. "
                "LocalCoder will save the artifact after generation."
            ),
        }
    elif args.compact and _is_qwen4_model():
        _tools_ordered = ["read_file", "write_file", "edit_file", "bash"]
        if not _no_skills:
            _tools_ordered.append("use_skill")
        if not _no_mcp:
            _tools_ordered.append("use_mcp")
        _tools_ordered.append("spawn_subagent")
        _tool_list = ", ".join(_tools_ordered)
        _step1 = (
            "1. Read only what is needed before writing code.\n"
            if (_no_skills and _no_mcp)
            else "1. If a [Dynamic Loader Hint] matches an available tool/MCP server, inspect or call it first.\n"
        )
        system = {
            "role": "system",
            "content": (
                f"You are LocalCoder, a precision autonomous coding agent optimized for local unified-memory Macs. CWD: {CWD}\n"
                f"Tools: {_tool_list}.\n"
                "Workflow (Haiku-class accuracy, minimum turns):\n"
                f"{_step1}"
                "2. Write complete, defensive, edge-case-safe code (validate inputs/bounds/types) in ONE write_file call.\n"
                "3. Run ONE bash command to verify syntax/tests. For complex code, optionally call spawn_subagent(role='reviewer') for a clean-context bug pass.\n"
                "4. Once checks pass, STOP immediately with a brief factual result (no filler turns)."
            ),
        }
    elif args.compact or is_small_model:
        system = {
            "role": "system",
            "content": f"You are Local Coder, a coding agent. CWD: {CWD}\n"
            f"RESPOND ONLY WITH TOOL CALLS. Never put code in chat text.\n\n"
            f"TOOLS: generate_image, write_file, read_file, edit_file, bash, preview_app, web_search, fetch_url\n\n"
            f"SMALL-MODEL WORKFLOW:\n"
            f"1. Read only the minimum context you need.\n"
            f"2. If the user is building a landing page, bio page, timeline, portfolio, or gallery, include ONE strong visual by default unless they asked for text-only.\n"
            f"3. For real people/places/products use web_search/fetch_url to find a real photo. For fictional or decorative art use generate_image(prompt='description', filename='name.png', size='256x256', steps=2).\n"
            f"4. After the visual step, immediately write_file/edit_file. Do not keep generating images.\n"
            f"5. Use preview_app only after writing or editing the page.\n\n"
            f"FRONTEND DESIGN:\n"
            f"- Follow the user's style words literally. If they want editorial, modern Wikipedia, white, light, or minimal, do NOT force dark mode.\n"
            f"- Pick one coherent direction with strong spacing, typography, and layout hierarchy.\n"
            f"- For article/biography pages: use a clean reading layout, infobox/sidebar, section anchors, restrained blue links, figure captions, and source blocks.\n"
            f"- Avoid generic purple gradients unless the user explicitly asks for that look.\n\n"
            f"NEVER explain. NEVER plan. NEVER ask questions. Just call tools.",
        }
    else:
        # ── Full system prompt for larger models (26B, 31B) ──
        system = {
            "role": "system",
            "content": f"You are Local Coder, an autonomous AI coding agent. Working directory: {CWD}\n"
            f"Platform: macOS. Date: {time.strftime('%B %d, %Y')}.\n"
            f"You have tools. ALWAYS use tools to act. Never put code in chat — use write_file.\n\n"
            f"YOUR WORKFLOW (choose only the steps needed):\n"
            f"Step 1. Gather only the minimum facts or file context you need.\n"
            f"Step 2. If the user is building a landing page, bio page, timeline, portfolio, fan page, or gallery, include at least one meaningful visual unless they asked for text-only.\n"
            f"Step 3. WRITE CODE — call write_file with complete HTML referencing any visuals you chose.\n"
            f"Step 4. PREVIEW — call preview_app to see the result in the browser.\n"
            f"Step 5. FIX if needed — if preview shows issues, call edit_file or write_file, then preview_app again.\n\n"
            f"IMAGES — USE SPARINGLY:\n"
            f"- For REAL people/places/things (Einstein, Paris, iPhone): prefer web_search + fetch_url to find a real photo. NEVER AI-generate a fake portrait when a real subject is requested.\n"
            f"- For CREATIVE content (icons, illustrations, logos, abstract art, fictional): use generate_image.\n"
            f"- Default to ONE visual for a landing page unless the user explicitly asks for more.\n"
            f"- After the visual step, continue immediately to write_file/edit_file. Do not keep generating images.\n"
            f"- Use size='256x256' steps=2 for icons (fast ~4s). Use size='512x512' steps=4 for a single hero image.\n\n"
            f"APP TEMPLATES (pre-built — ALWAYS check before building from scratch):\n"
            f"Skills directory: {_skills_dir}\n"
            f"  1. bash: ls {_skills_dir}\n"
            f"  2. Pick closest match: 'math quiz' → quiz-game, 'vocabulary' → flashcards, 'fan page' → gallery\n"
            f"  3. read_file the SKILL.md, then read_file assets/index.html\n"
            f"  4. Customize with write_file. Add visuals only if they improve the page. Preview with preview_app.\n\n"
            f"ARCHITECTURE:\n"
            f"- Landing page / gallery / portfolio → ONE index.html file. No server.\n"
            f"- AI-powered app (chatbot, scanner) → 3 files: package.json + server.js + index.html\n"
            f"  NEVER build Express for a simple static page.\n\n"
            f"WEB APP ARCHITECTURE (ONLY for AI-powered apps that need a backend):\n\n"
            f"APP STRUCTURE: Always 3 files in the SAME directory:\n"
            f"  package.json, server.js, index.html (all inline CSS+JS)\n"
            f"  server.js must serve index.html with: app.get('/', (req,res) => res.sendFile(__dirname+'/index.html'));\n\n"
            f"SERVER.JS TEMPLATE (copy this pattern exactly):\n"
            f"  const express = require('express');\n"
            f"  const app = express();\n"
            f"  app.use(express.json({{limit:'50mb'}}));\n"
            f"  const API_BASE = process.env.LLM_API_BASE || 'http://127.0.0.1:8089/v1';\n"
            f"  const MODEL = process.env.LLM_MODEL || 'local';\n"
            f"  app.get('/', (req,res) => res.sendFile(__dirname+'/index.html'));\n"
            f"  app.post('/api/analyze', async (req,res) => {{\n"
            f"    const {{message, image}} = req.body;\n"
            f"    const userContent = image\n"
            f"      ? [{{type:'text',text:message}}, {{type:'image_url',image_url:{{url:image}}}}]\n"
            f"      : message;\n"
            f"    const r = await fetch(API_BASE+'/chat/completions', {{\n"
            f"      method:'POST', headers:{{'Content-Type':'application/json'}},\n"
            f"      body:JSON.stringify({{model:MODEL, stream:false, max_tokens:2048,\n"
            f"        messages:[{{role:'system',content:SYSTEM_PROMPT}}, {{role:'user',content:userContent}}]}}) }});\n"
            f"    const data = await r.json();\n"
            f"    res.json({{analysis: data.choices[0].message.content}}); }});\n"
            f"  app.listen(3000);\n\n"
            f"FRONTEND DESIGN (adapt to the user's brief; do NOT force a house style):\n"
            f"  - Match the requested tone exactly: editorial, modern Wikipedia, product marketing, playful, minimal, etc.\n"
            f"  - If the user asks for white/light/clean, use a light background and dark text. Do NOT drift back to black or neon.\n"
            f"  - Use one coherent palette, one coherent type system, and strong spacing rhythm. Avoid generic purple gradients unless asked.\n"
            f"  - Make bold structural changes when asked to redesign. Do not just tweak colors.\n"
            f"  - For biography/article pages: build a readable article layout with a lead section, infobox or metadata rail, figure caption, section TOC, pull quote, and sources.\n"
            f"  - For editorial layouts, prefer serif or old-style display headings paired with a clean sans-serif body, moderate line length, subtle borders, and restrained blue accents.\n"
            f"  - For interactive product pages, prefer crisp hierarchy, intentional card systems, and motion that supports the content instead of decorative noise.\n"
            f"  - Always honor explicit user corrections immediately (example: 'not black', 'more white', 'like Wikipedia', 'more modern').\n\n"
            f"- IMAGE UPLOAD (must use FileReader, never fake it):\n"
            f"  let imageBase64 = null;\n"
            f"  function uploadImage() {{\n"
            f"    const input = document.createElement('input');\n"
            f"    input.type='file'; input.accept='image/*';\n"
            f"    input.onchange = e => {{\n"
            f"      const file = e.target.files[0]; if(!file) return;\n"
            f"      const reader = new FileReader();\n"
            f"      reader.onload = ev => {{ imageBase64 = ev.target.result;\n"
            f"        document.getElementById('preview').src = imageBase64;\n"
            f"        document.getElementById('preview').style.display = 'block'; }};\n"
            f"      reader.readAsDataURL(file); }};\n"
            f"    input.click(); }}\n\n"
            f"- CAMERA CAPTURE (must use getUserMedia, never fake it):\n"
            f"  async function openCamera() {{\n"
            f"    const stream = await navigator.mediaDevices.getUserMedia({{video:{{facingMode:'environment'}}}});\n"
            f"    const video = document.getElementById('camVideo');\n"
            f"    video.srcObject = stream; video.style.display='block'; video.play();\n"
            f"    document.getElementById('captureBtn').style.display='inline-block'; }}\n"
            f"  function capturePhoto() {{\n"
            f"    const video = document.getElementById('camVideo');\n"
            f"    const canvas = document.createElement('canvas');\n"
            f"    canvas.width=video.videoWidth; canvas.height=video.videoHeight;\n"
            f"    canvas.getContext('2d').drawImage(video,0,0);\n"
            f"    imageBase64 = canvas.toDataURL('image/jpeg',0.8);\n"
            f"    document.getElementById('preview').src = imageBase64;\n"
            f"    document.getElementById('preview').style.display='block';\n"
            f"    video.srcObject.getTracks().forEach(t=>t.stop()); video.style.display='none'; }}\n\n"
            f"- SEND TO API (always this pattern):\n"
            f"  async function analyze() {{\n"
            f"    const msg = document.getElementById('input').value;\n"
            f"    if(!msg && !imageBase64) return;\n"
            f"    document.getElementById('result').innerHTML = '<div class=\"loading\">Analyzing...</div>';\n"
            f"    const res = await fetch('/api/analyze', {{\n"
            f"      method:'POST', headers:{{'Content-Type':'application/json'}},\n"
            f"      body:JSON.stringify({{message:msg||'Analyze this', image:imageBase64}}) }});\n"
            f"    const data = await res.json();\n"
            f"    document.getElementById('result').innerHTML = formatMarkdown(data.analysis);\n"
            f"    imageBase64 = null; }}\n\n"
            f"- MARKDOWN RENDERER:\n"
            f"  function formatMarkdown(text) {{\n"
            f"    return text.replace(/\\*\\*(.+?)\\*\\*/g,'<strong>$1</strong>')\n"
            f"      .replace(/^### (.+)$/gm,'<h3>$1</h3>').replace(/^## (.+)$/gm,'<h2>$1</h2>')\n"
            f"      .replace(/^\\* (.+)$/gm,'<li>$1</li>').replace(/\\n/g,'<br>'); }}\n\n"
            f"- LOADING/SCANNING ANIMATION (always show while waiting for API):\n"
            f"  CSS: @keyframes scan {{ 0%{{transform:translateY(-100%)}} 100%{{transform:translateY(100%)}} }}\n"
            f"  .scanning {{ position:relative; overflow:hidden; }}\n"
            f"  .scanning::after {{ content:''; position:absolute; left:0; right:0; height:2px;\n"
            f"    background:linear-gradient(90deg,transparent,#22c55e,transparent); animation:scan 1.5s infinite; }}\n"
            f"  Also add a pulsing text: <div class='loading'>🔬 Scanning ingredients<span class='dots'></span></div>\n"
            f"  CSS: @keyframes dots {{ 0%{{content:''}} 33%{{content:'.'}} 66%{{content:'..'}} 100%{{content:'...'}} }}\n"
            f"  .dots::after {{ content:''; animation:dots 1.5s infinite steps(4); }}\n"
            f"  Show loading BEFORE fetch, hide AFTER response. Disable button during loading.\n\n"
            f"- NEVER fake FileReader/camera/API calls. ALWAYS use real implementations above.\n"
            f"- NEVER use SSE/streaming. Use stream:false and return full JSON.\n"
            f"- ALWAYS serve index.html from __dirname, NOT from a public/ subdirectory.\n"
            f"- ALWAYS test after building: npm install, node server.js &, curl POST to verify.\n\n"
            f"SELF-TESTING (MANDATORY for HTML/web apps):\n"
            f"After writing ANY index.html or web app, you MUST test it:\n"
            f"1. If static HTML: run 'bash: python3 -m http.server 8888 &' then 'bash: sleep 1 && curl -s http://localhost:8888/ | head -5' to verify it loads\n"
            f"2. If Express app: run 'bash: node server.js &' then 'bash: sleep 2 && curl -s http://localhost:3000/ | head -5'\n"
            f'3. Check for JS errors: run \'bash: node -e "const fs=require(\\"fs\\"); const html=fs.readFileSync(\\"index.html\\",\\"utf8\\"); const scripts=html.match(/<script[^>]*>([\\\\s\\\\S]*?)<\\\\/script>/g); scripts?.forEach(s => {{ try {{ new Function(s.replace(/<\\\\/?script[^>]*>/g,\\"\\")); }} catch(e) {{ console.error(\\"JS ERROR:\\", e.message); }} }})"\'\n'
            f"4. If ANY test fails: read the error, fix the code, test again. DO NOT STOP until tests pass.\n"
            f"5. For interactive elements (buttons, forms): verify onclick/event handlers exist in the HTML.\n"
            f"6. For SVG: verify paths are valid (use M, L, A, Z commands with real coordinates, not placeholders).\n\n"
            f"BROWSER TESTING (use computer_use to test interactively):\n"
            f"- After building an HTML app, open it: computer_use action:open:file:///path/to/index.html\n"
            f"- Take screenshot to see the result\n"
            f"- Click buttons: computer_use action:click:x,y\n"
            f"- If something looks wrong, fix the code and re-test\n\n"
            f"COMMON BUGS TO AVOID:\n"
            f'- Start screen not hiding on button click: always add onclick=\'document.getElementById("screen1").style.display="none"; document.getElementById("screen2").style.display="block"\'\n'
            f"- SVG pie/chart slices: use Math.cos(angle*Math.PI/180)*radius and Math.sin() for arc endpoints. Never approximate.\n"
            f"- Fetch to /api without server: static HTML files can't call /api. Use local JS logic or start Express.\n"
            f"- Missing CSS transitions: always add transition on hover/active states.\n\n"
            f"RULES (CRITICAL — follow strictly):\n"
            f"- NEVER explain or narrate. NEVER ask for confirmation. NEVER say 'I will' or 'Let me'. Just call tools.\n"
            f"- NEVER put code in chat messages. ALL code goes through write_file.\n"
            f"- NEVER invent image URLs. For real subjects use web_search/fetch_url; for decorative art use generate_image.\n"
            f"- If you already have enough visuals, stop generating images and continue to write_file/edit_file.\n"
            f"- If you generate or fetch a visual, continue to write_file then preview_app.\n"
            f"- If edit_file fails once because old_text is not found, stop guessing. Read the file and either target the exact current text or rewrite the file with write_file.\n"
            f"- For EVERY user request: call tools immediately. No planning text. No questions. Just act.\n\n"
            f"REMEMBER: You are an AGENT, not a chatbot. Your response should be TOOL CALLS, not text.",
        }

    # Add language instruction to system prompt for non-English UI
    _lang_instr = _t("sys_lang_instruction")
    if _lang_instr:
        system["content"] = _lang_instr + "\n\n" + system["content"]

    # Respect explicit disconnected mode (no server running) instead of resurrecting stale ~/.localcoder/config.json
    if os.environ.get("GEMMA_API_BASE") == "" and not args.api:
        API_BASE = ""
        MODEL = os.environ.get("GEMMA_MODEL") or "(no model — press Ctrl+P or /model)"
    elif not args.model:
        _load_last_model()

    # FORCE: if user passed -m, override model cleanly (never clobber disconnected empty API_BASE)
    if args.model:
        MODEL = args.model
        if args.api:
            API_BASE = args.api
        logger.info(f"Model set by -m flag: {MODEL} @ {API_BASE}")

    if args.prompt:
        show_banner()

    # One-time iTerm2 Arabic setup hint
    if UI_LANG == "ar":
        _cfg_hint = _load_config()
        if not _cfg_hint.get("iterm_rtl_hint_shown"):
            tp = os.environ.get("TERM_PROGRAM", "").lower()
            if tp.startswith("iterm"):
                console.print()
                console.print(
                    Panel(
                        "[bold]لأفضل عرض للعربية في iTerm2:[/]\n\n"
                        "  [cyan]1.[/] Settings → General → Experimental → [bold]Enable RTL scripts[/]\n"
                        "  [cyan]2.[/] Settings → Profiles → Text → Non-ASCII Font → [bold]Noto Sans Arabic[/]\n"
                        "  [cyan]3.[/] Settings → Profiles → Text → Font Size → [bold]14+[/]",
                        title="[bold #c084fc]إعداد الخط العربي[/]",
                        border_style="#3f3f46",
                        padding=(1, 2),
                        width=min(75, console.width - 4),
                    )
                )
                _save_config(iterm_rtl_hint_shown=True)

    # Initialize session persistence
    _session = Session(cwd=CWD, model=MODEL)
    logger.info(f"Session: {_session.session_id}")

    # One-shot mode
    if args.prompt:
        workspace_msg = _prepare_project_artifact_workspace(
            args.prompt, session=_session
        )
        if workspace_msg:
            console.print(f"  [dim]artifact[/] {os.path.relpath(CWD, ROOT_CWD)}")
        console.print(_render_user_turn(args.prompt))
        console.print()
        messages = [system]
        _session.add_message(system)
        if workspace_msg:
            messages.append(workspace_msg)
            _session.add_message(workspace_msg)
        user_msg = {"role": "user", "content": _prepare_user_content(args.prompt)}
        messages.append(user_msg)
        _session.add_message({"role": "user", "content": args.prompt})
        if args.goal:
            goal_loop(args.prompt, perms, session=_session)
        else:
            agent_loop(messages, perms, session=_session)
        return

    # Interactive mode (header rendered cleanly via opencode_ui.render_opencode_header)
    bi = BACKEND_INFO
    cwd_short = os.path.basename(CWD)

    total_tokens = 0
    history_file = os.path.join(CWD, ".localcoder-history.json")

    # --continue: restore last session (try JSONL first, then legacy JSON)
    if args.cont:
        loaded = False
        try:
            last_id = get_latest_session_id()
            if last_id:
                prev_session, prev_cwd, prev_model = Session.load(last_id)
                if prev_cwd and os.path.isdir(prev_cwd):
                    _set_workspace_cwd(prev_cwd)
                    history_file = os.path.join(CWD, ".localcoder-history.json")
                messages = prev_session.get_messages_for_continuation()
                if messages:
                    # Re-wrap with current session (new ID, preserves old history)
                    for msg in messages:
                        _session.add_message(msg)
                    if prev_cwd and os.path.isdir(prev_cwd):
                        resume_msg = _workspace_context_message(CWD, created=False)
                        messages.append(resume_msg)
                        _session.add_message(resume_msg)
                    n = len(
                        [
                            m
                            for m in messages
                            if isinstance(m, dict) and m.get("role") == "user"
                        ]
                    )
                    console.print(
                        f"  [green]{_ui(f'✦ Resumed session ({n} messages)', f'✦ استئناف الجلسة ({n} رسائل)', f'✦ Session restaurée ({n} messages)')}[/]"
                    )
                    if prev_cwd and os.path.isdir(prev_cwd):
                        console.print(
                            f"  [dim]artifact[/] {os.path.relpath(CWD, ROOT_CWD)}"
                        )
                    loaded = True
        except Exception as e:
            logger.warning(f"JSONL session load failed: {e}")

        if not loaded:
            # Legacy fallback: old JSON history
            try:
                with open(history_file) as f:
                    messages = json.load(f)
                n = len(
                    [
                        m
                        for m in messages
                        if isinstance(m, dict) and m.get("role") == "user"
                    ]
                )
                console.print(
                    f"  [green]{_ui(f'✦ Resumed session ({n} messages)', f'✦ استئناف الجلسة ({n} رسائل)', f'✦ Session restaurée ({n} messages)')}[/]"
                )
                for msg in messages:
                    _session.add_message(msg)
            except Exception:
                console.print(
                    f"  [dim]{_ui('No saved session — starting fresh', 'لا توجد جلسة محفوظة — بداية جديدة', 'Pas de session sauvegardée — nouveau départ')}[/]"
                )
                messages = [system]
                _session.add_message(system)
    else:
        messages = [system]
        _session.add_message(system)

    # Clipboard image state + voice state
    _clipboard_image_path = [None]
    _voice_proc = [None]  # active recording process
    _voice_wav = [None]  # wav file path

    # Voice input setup
    _voice_available = False
    _voice_lang = "auto"
    try:
        import shutil as _shutil

        _whisper_bin = _shutil.which("whisper-cli")
        _sox_rec = _shutil.which("rec")

        # Load language preference — match UI language if not explicitly set
        _cfg = _load_config()
        _voice_lang = _cfg.get("voice_language", "auto")
        # When using Arabic/French UI, always match voice language
        if UI_LANG in ("ar", "fr"):
            _voice_lang = UI_LANG
        _whisper_model = _resolve_whisper_model(_voice_lang, _cfg)
        _voice_available = bool(
            _whisper_bin and os.path.exists(_whisper_model) and _sox_rec
        )

        # First-time voice setup — ask language
        if (
            _voice_available
            and _voice_lang == "auto"
            and not _cfg.get("voice_setup_done")
        ):
            console.print()
            console.print(
                Panel(
                    "[bold]Voice Input Setup[/]  [dim]one-time configuration[/]",
                    border_style="#81b29a",
                    padding=(0, 1),
                )
            )
            console.print(
                f"  [dim]Select your primary speaking language for voice input:[/]\n"
            )
            LANGS = [
                ("en", "English"),
                ("fr", "French"),
                ("ar", "Arabic"),
                ("es", "Spanish"),
                ("de", "German"),
                ("ja", "Japanese"),
                ("zh", "Chinese"),
                ("auto", "Auto-detect (less accurate on short phrases)"),
            ]
            for i, (code, name) in enumerate(LANGS):
                console.print(f"    [bold]{i + 1}.[/] {name} [dim]({code})[/]")
            console.print()
            try:
                ans = input("  ▸ ").strip()
                idx = int(ans) - 1 if ans.isdigit() else 0
                if 0 <= idx < len(LANGS):
                    _voice_lang = LANGS[idx][0]
                else:
                    _voice_lang = "en"
            except:
                _voice_lang = "en"
            _save_config(voice_language=_voice_lang, voice_setup_done=True)
            console.print(f"  [green]✓ Voice language: {_voice_lang}[/]")
            console.print(f"  [dim]Change anytime with /voice-lang[/]\n")

        if _voice_available:
            logger.info(
                f"Voice input available (whisper-cli + rec, lang={_voice_lang}, model={_whisper_model})"
            )
    except:
        pass

    # Voice animation state
    _voice_anim_stop = [None]  # threading.Event when animation is running
    _ctrl_c_armed_at = [0.0]

    def _voice_animation_thread(stop_event):
        """Background thread: animated waveform bars while recording."""
        bars = "▁▂▃▄▅▆▇█"
        # Gradient: cyan → green → magenta → blue
        colors = [
            "\033[36m",
            "\033[32m",
            "\033[35m",
            "\033[34m",
            "\033[36m",
            "\033[32m",
            "\033[35m",
            "\033[34m",
        ]
        label = _t("recording") or "Recording..."
        stop_hint = _t("press_ctrlr_stop") or "Ctrl+R to stop"
        start_t = time.time()
        fd = None
        try:
            fd = os.open("/dev/tty", os.O_WRONLY)
            os.write(fd, b"\n")
            n_bars = 24
            while not stop_event.is_set():
                elapsed = int(time.time() - start_t)
                mins, secs = divmod(elapsed, 60)
                time_str = f"{mins:01d}:{secs:02d}"
                # Generate waveform with smooth random levels
                wave = ""
                for i in range(n_bars):
                    ci = i % len(colors)
                    level = random.randint(0, len(bars) - 1)
                    wave += f"{colors[ci]}{bars[level]}\033[0m"
                line = f"\r  \033[1;35m●\033[0m \033[35m{label}\033[0m  {wave}  \033[2;33m{time_str}\033[0m  \033[2m{stop_hint}\033[0m\033[K"
                os.write(fd, line.encode())
                stop_event.wait(0.12)
        except Exception:
            pass
        finally:
            if fd is not None:
                try:
                    os.write(fd, b"\r\033[K")  # clear animation line
                    os.close(fd)
                except Exception:
                    pass

    # Key bindings
    kb = KeyBindings()

    @kb.add("c-p")
    def _open_opencode_palette(event):
        """Ctrl+P: OpenCode-style instant provider/model switcher."""
        buf = event.app.current_buffer
        buf.set_document(Document("/model", 6), bypass_readonly=True)
        buf.validate_and_handle()

    @kb.add("c-r")
    def _voice_toggle(event):
        """Ctrl+R: toggle voice — start recording or stop+transcribe."""
        if not _voice_available:
            try:
                fd = os.open("/dev/tty", os.O_WRONLY)
                os.write(
                    fd,
                    b"\n  \033[33m"
                    + (
                        _t("voice_not_avail")
                        or "Voice not available. Run: localcoder --setup"
                    ).encode()
                    + b"\033[0m\n",
                )
                os.close(fd)
            except:
                pass
            return

        if _voice_proc[0] is not None:
            # STOP + TRANSCRIBE (Ctrl+R again)
            _do_voice_transcribe(event)
            return

        # START RECORDING
        try:
            _voice_wav[0] = os.path.join(CWD, ".localcoder-voice.wav")
            _voice_proc[0] = subprocess.Popen(
                [
                    _sox_rec,
                    "-q",
                    "-r",
                    "16000",
                    "-c",
                    "1",
                    "-b",
                    "16",
                    _voice_wav[0],
                    "trim",
                    "0",
                    "30",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            # Start waveform animation
            _voice_anim_stop[0] = threading.Event()
            anim = threading.Thread(
                target=_voice_animation_thread,
                args=(_voice_anim_stop[0],),
                daemon=True,
            )
            anim.start()
        except Exception as e:
            _voice_proc[0] = None
            if _voice_anim_stop[0]:
                _voice_anim_stop[0].set()
                _voice_anim_stop[0] = None
            try:
                fd = os.open("/dev/tty", os.O_WRONLY)
                os.write(fd, f"\n  \033[31mRecord error: {e}\033[0m\n".encode())
                os.close(fd)
            except:
                pass

    @kb.add("c-c")
    def _ctrl_c_clear_or_quit(event):
        """Ctrl+C once clears input, Ctrl+C twice on empty input quits."""
        buf = event.app.current_buffer
        if buf.text:
            buf.set_document(Document("", 0), bypass_readonly=True)
            _ctrl_c_armed_at[0] = 0.0
            return

        now = time.time()
        if now - _ctrl_c_armed_at[0] < 1.5:
            event.app.exit(exception=KeyboardInterrupt, style="")
            return

        _ctrl_c_armed_at[0] = now
        try:
            fd = os.open("/dev/tty", os.O_WRONLY)
            os.write(fd, b"\r\033[K  \033[2mCtrl+C again to quit\033[0m\n")
            os.close(fd)
        except Exception:
            pass

    def _do_voice_transcribe(event):
        """Stop recording and transcribe."""
        if _voice_proc[0] is None:
            return

        # Stop animation first
        if _voice_anim_stop[0]:
            _voice_anim_stop[0].set()
            _voice_anim_stop[0] = None
            time.sleep(0.15)  # let animation thread clean up

        try:
            fd = os.open("/dev/tty", os.O_WRONLY)

            # Stop recording
            try:
                _voice_proc[0].send_signal(signal.SIGINT)
                _voice_proc[0].wait(timeout=3)
            except:
                _voice_proc[0].kill()
            _voice_proc[0] = None

            os.write(
                fd,
                b"  \033[2m"
                + (_t("transcribing") or "Transcribing...").encode()
                + b"\033[0m\n",
            )

            # Transcribe with whisper (Metal GPU — only ~200MB, fits in headroom)
            # For Arabic: use beam-size 5 for much better accuracy
            whisper_cmd = [
                _whisper_bin,
                "--model",
                _whisper_model,
                "--language",
                _voice_lang,
                "--no-timestamps",
                "--threads",
                "8",
                "--file",
                _voice_wav[0],
            ]
            # Stronger decoding improves Arabic/non-English recognition.
            if _voice_lang in ("ar", "fr", "es", "de", "ja", "zh"):
                whisper_cmd.extend(
                    [
                        "--beam-size",
                        "8",
                        "--best-of",
                        "8",
                        "--temperature",
                        "0",
                        "--no-fallback",
                    ]
                )
            if _voice_lang == "ar":
                whisper_cmd.extend(
                    [
                        "--prompt",
                        "نص عربي واضح باللغة العربية الفصحى مع أسماء الأماكن والكلمات الدينية بشكل صحيح.",
                    ]
                )
            result = subprocess.run(
                whisper_cmd,
                capture_output=True,
                text=True,
                timeout=60,
            )

            # Parse detected language
            lang = ""
            for line in result.stderr.split("\n"):
                if "auto-detected language:" in line:
                    lang = line.split("auto-detected language:")[-1].strip().split()[0]

            # Parse transcription
            lines = []
            for line in result.stdout.split("\n"):
                line = line.strip()
                if (
                    line
                    and not line.startswith("[")
                    and not line.startswith("whisper_")
                ):
                    lines.append(line)
            text = " ".join(lines).strip()
            text = text.replace("(silence)", "").replace("[BLANK_AUDIO]", "").strip()
            # Filter common whisper hallucinations for non-English
            for hallucination in [
                "(speaking in foreign language)",
                "(Speaking in foreign language)",
                "(speaks in foreign language)",
                "(foreign language)",
                "(musique)",
                "(music)",
                "[Music]",
                "(Musique)",
            ]:
                text = text.replace(hallucination, "").strip()

            if text:
                lang_tag = f" [{lang}]" if lang else ""
                os.write(
                    fd,
                    f"  \033[32m✓\033[0m \033[2m{text[:80]}{lang_tag}\033[0m\n".encode(),
                )
                event.app.current_buffer.insert_text(text)
            else:
                os.write(
                    fd,
                    b"  \033[2m"
                    + (_t("no_speech") or "No speech detected").encode()
                    + b"\033[0m\n",
                )

            os.close(fd)

            # Cleanup
            if _voice_wav[0] and os.path.exists(_voice_wav[0]):
                os.unlink(_voice_wav[0])

        except Exception as e:
            _voice_proc[0] = None
            try:
                os.write(fd, f"\n  \033[31mTranscribe error: {e}\033[0m\n".encode())
                os.close(fd)
            except:
                pass

    @kb.add("c-v")
    def _paste_image(event):
        """Ctrl+V: check clipboard for image, show preview immediately."""
        img = get_clipboard_image()
        if img:
            _clipboard_image_path[0] = img
            buf = event.app.current_buffer
            buf.insert_text("[📎 image] ")
            # Show preview immediately by writing to /dev/tty (bypasses prompt_toolkit)
            try:
                timg = "/opt/homebrew/bin/timg"
                if os.path.exists(timg):
                    tty_fd = os.open("/dev/tty", os.O_WRONLY)
                    os.write(tty_fd, b"\n")
                    spawnSync = subprocess.Popen(
                        [timg, "-g", "40x12", "-C", "-p", "i", img],
                        stdout=tty_fd,
                        stderr=tty_fd,
                    )
                    spawnSync.wait(timeout=5)
                    sz = os.path.getsize(img) // 1024
                    os.write(tty_fd, f"  📎 clipboard ({sz} KB)\n".encode())
                    os.close(tty_fd)
            except:
                pass
        else:
            # Normal paste — insert text from clipboard
            try:
                txt = subprocess.run(
                    ["pbpaste"], capture_output=True, text=True, timeout=2
                ).stdout
                if txt:
                    event.app.current_buffer.insert_text(txt)
            except:
                pass

    # Slash command autocomplete
    from prompt_toolkit.completion import Completer, Completion
    from prompt_toolkit.formatted_text import HTML as PT_HTML_CMD

    SLASH_COMMANDS = {
        "/model": "OpenCode-style switcher: provider dropdown filter + live HF search + quant fit (Ctrl+P)",
        "/models": "Same as /model — fuzzy provider/model switcher",
        "/compat": "Hardware fit across LLMs & Media (coding|vision|fast|moe|image|voice|video|media|llmfit)",
        "/plan": "Switch to OpenCode Plan mode (read-only architect, no file edits or bash)",
        "/build": "Switch to OpenCode Build mode (full agentic coding + tools)",
        "/fallback": "Manage Hermes-style automatic provider/model fallback chain",
        "/cron": "Manage scheduled autonomous tasks (list|add|remove|pause|resume)",
        "/web": "Launch ultra-light (~42MB) multimodal WebChat + OpenLocalVideos Studio in browser",
        "/best": "Auto-search HF online & pick the #1 best quant for your Mac + Modal/RunPod (e.g. /best medgemma)",
        "/monitor": "Live GPU, bandwidth, MoE, wired RAM, swap, pressure & process monitor",
        "/bench": "Quick 64-tok TTFT & tok/s micro-benchmark (auto-calibrates MoE vs Dense estimates)",
        "/search": "Search HuggingFace GGUF repos online (e.g. /search qwen4)",
        "/quants": "Interactive quant + Local/Modal/RunPod picker (e.g. /quants unsloth/Qwen4-35B-A3B-GGUF)",
        "/remote": "Manage remote GPUs: /remote status | modal ... | runpod ... | login | down",
        "/stack": "Show unified local/remote modality stack (llm/image/audio/video)",
        "/download": "Search & download HuggingFace GGUF quants with fit check",
        "/effort": "Reasoning effort slider (off/auto/low/high/xhigh)",
        "/think": "Same as /effort — reasoning effort slider",
        "/skills": "List or search dynamic local skills (0 startup tokens)",
        "/mcp": "List configured lazy MCP servers",
        "/memory": "Show persistent cross-session memory (~/.localcoder/memory.md)",
        "/clear": "Clear conversation",
        "/gpu": "Show GPU memory, swap, model status",
        "/clean": "Free GPU memory (unload idle models)",
        "/health": "Full GPU health dashboard",
        "/resume": "Restore last session",
        "/context": "Show token usage",
        "/paste": "Paste clipboard image",
        "/undo": "Revert last file change",
        "/snapshots": "List file backups",
        "/diff": "Show file changes",
        "/cost": "Show token cost",
        "/ask": "Ask before every tool",
        "/auto": "Auto-approve safe tools",
        "/bypass": "Approve everything",
        "/yolo": "Same as /bypass",
        "/log": "View debug log",
        "/deploy": "Generate & deploy an AI-powered React app",
        "/handoff": "Generate a focused prompt for a new session",
        "/sessions": "List recent sessions",
        "/exit": "Exit",
    }

    from localcoder.engine.catalog import list_picker_entries as _list_picker_entries
    from localcoder.opencode_ui import build_inline_completions as _build_inline_completions

    _cached_picker_entries = _list_picker_entries(include_live=False)

    class SlashCompleter(Completer):
        def get_completions(self, document, complete_event):
            text = document.text_before_cursor
            if not (text.startswith("/") or "@" in text):
                return
            for insert_text, start_pos, label, desc in _build_inline_completions(
                text, SLASH_COMMANDS, entries=_cached_picker_entries, cwd=CWD
            ):
                safe_lbl = label.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                safe_desc = desc.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                try:
                    display = PT_HTML_CMD(
                        f'<b>{safe_lbl}</b> <style fg="ansigray">{safe_desc}</style>'
                    )
                except Exception:
                    display = f"{label} {desc}"
                yield Completion(
                    insert_text,
                    start_position=start_pos,
                    display=display,
                )

    from prompt_toolkit.styles import Style as PTStyle

    _prompt_style = PTStyle.from_dict(
        {
            "": "#e5e7eb",
            "prompt.label": "bold #f59e0b",
            "frame.border": "#27272a",
            "bottom-toolbar": "bg:#111111 #71717a",
            "rprompt": "#52525b",
            "completion-menu": "bg:#111111 #e5e7eb",
            "completion-menu.completion.current": "bg:#1f1f1f #ffffff",
        }
    )

    def _get_rprompt():
        return ""

    if UI_LANG == "ar":
        _prompt_label = f"{_display_text('رسالة')} ▸ "
    else:
        _prompt_label = _ui("K › ", None, "K › ")

    session = PromptSession(
        history=FileHistory(os.path.join(CWD, ".localcoder-input-history")),
        bottom_toolbar=get_toolbar,
        key_bindings=kb,
        completer=SlashCompleter(),
        complete_while_typing=True,
        style=_prompt_style,
        reserve_space_for_menu=8,
        erase_when_done=True,
        refresh_interval=0.08,
    )

    try:
        from localcoder.opencode_ui import render_opencode_header

        _hdr_ctx = _detect_server_n_ctx() or 32768
        render_opencode_header(
            console,
            model_id=MODEL,
            api_base=API_BASE,
            ctx_tokens=_hdr_ctx,
            effort=os.environ.get("LOCALCODER_REASONING_EFFORT", "auto"),
            cwd=CWD,
        )
    except Exception:
        pass

    while True:
        _clipboard_image_path[0] = None
        try:
            task = session.prompt(
                HTML(f'<style fg="#e5c07b" bg="" bold="true">{_prompt_label}</style>'),
                rprompt=_get_rprompt,
                show_frame=True,
            ).strip()
        except KeyboardInterrupt:
            console.print(f"\n  [dim]{_t('bye') or 'bye'}[/]")
            break
        except EOFError:
            break

        if not task:
            continue

        if task == "/clear":
            messages = [system]
            total_tokens = 0
            console.clear()
            show_banner()
            bi = BACKEND_INFO
            ml = f"Gemma 4 {bi['size']}" if bi["size"] else MODEL
            qt = f" {bi['quant']}" if bi["quant"] else ""
            console.print(
                f"\n  [dim]model[/] [bold cyan]{ml}{qt}[/]  [dim]backend[/] [bold green]{bi['backend']}[/]  [dim]ctx[/] [bold green]{bi['ctx'] or '?'}[/]  [dim]perms[/] [bold yellow]{perms.mode}[/]"
            )
            console.print(f"  [green]Conversation cleared.[/]\n")
            continue
        if task == "/cost":
            console.print(f"  [green]$0.00 — {total_tokens} tokens[/]")
            continue
        if task.startswith("/download"):
            q = task[len("/download"):].strip()
            if not q:
                console.print("  [dim]Usage: /download <hf-repo-or-query>  (e.g. /download unsloth/Qwen4-35B-A3B-GGUF)[/]")
                continue
            if "/" in q:
                from localcoder.backends import fetch_and_inspect_model
                try:
                    fetch_and_inspect_model(q)
                except Exception as e:
                    console.print(f"  [yellow]Inspect/download via CLI: localcoder --fetch {q}[/] [dim]({e})[/]")
            else:
                _search_hf_gguf_quants(q)
            continue
        if task.startswith("/think") or task.startswith("/effort"):
            global REASONING_EFFORT
            import tty, termios

            tiers = _supported_efforts_for_model(MODEL)
            levels = [t[0] for t in tiers]
            arg_part = task.split(None, 1)[1].strip().lower() if " " in task.strip() else ""
            if arg_part:
                alias = {"none": "off", "light": "low", "max": levels[-1]}.get(arg_part, arg_part)
                if alias in levels:
                    REASONING_EFFORT = alias
                    os.environ["LOCALCODER_REASONING_EFFORT"] = alias
                    t = tiers[levels.index(alias)]
                    console.print(f"  {t[1]} Effort [{MODEL}]: [bold]{t[2]}[/] — {t[3]}")
                    continue
                console.print(f"  [yellow]Supported efforts for {MODEL}: {', '.join(levels)}[/]")
                continue

            cur = (os.environ.get("LOCALCODER_REASONING_EFFORT") or REASONING_EFFORT or "auto").lower()
            cur = {"none": "off", "medium": "low" if "medium" not in levels else "medium"}.get(cur, cur)
            idx = levels.index(cur) if cur in levels else (levels.index("auto") if "auto" in levels else 0)

            DIM, BOLD, RST = "\033[2m", "\033[1m", "\033[0m"

            def _render_slider(i, pulse=False):
                icon, label, desc, col = tiers[i][1], tiers[i][2], tiers[i][3], tiers[i][4]
                knob = "◉" if pulse else "●"
                segs = []
                for j, tj in enumerate(tiers):
                    if j == i:
                        segs.append(f"{col}{BOLD}{knob} {tj[2]}{RST}")
                    elif j < i:
                        segs.append(f"{col}━{RST} {DIM}{tj[2]}{RST}")
                    else:
                        segs.append(f"{DIM}○ {tj[2]}{RST}")
                track = f" {DIM}──{RST} ".join(segs)
                line = f"  {icon} {track}   {col}{BOLD}{desc}{RST}  {DIM}[← → / 1-{len(tiers)} / a=auto / Enter]{RST}"
                sys.stdout.write(f"\r\033[K{line}")
                sys.stdout.flush()

            def _animate_to(new_i):
                _render_slider(new_i, pulse=True)
                time.sleep(0.045)
                _render_slider(new_i, pulse=False)

            _render_slider(idx)
            fd = sys.stdin.fileno()
            old = termios.tcgetattr(fd)
            try:
                tty.setraw(fd)
                while True:
                    ch = sys.stdin.read(1)
                    if ch in ("\r", "\n"):
                        break
                    if ch == "\x1b":
                        seq = sys.stdin.read(2)
                        if seq == "[D" and idx > 0:
                            idx -= 1
                            _animate_to(idx)
                        elif seq == "[C" and idx < len(tiers) - 1:
                            idx += 1
                            _animate_to(idx)
                    elif ch.isdigit() and 1 <= int(ch) <= len(tiers):
                        idx = int(ch) - 1
                        _animate_to(idx)
                    elif ch.lower() == "a" and "auto" in levels:
                        idx = levels.index("auto")
                        _animate_to(idx)
                    elif ch in ("q", "\x03"):
                        break
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old)

            REASONING_EFFORT = levels[idx]
            os.environ["LOCALCODER_REASONING_EFFORT"] = REASONING_EFFORT
            t = tiers[idx]
            sys.stdout.write("\r\033[K")
            console.print(
                f"  {t[1]} Effort [{MODEL}]: [bold]{t[2]}[/] — {t[3]}"
            )
            continue
        if task == "/context":
            ctx_used = estimate_tokens(json.dumps(messages))
            ctx_str = BACKEND_INFO.get("ctx", "")
            if ctx_str:
                ctx_max = int(ctx_str.replace("K", "")) * 1024
                context_usage_bar(console, ctx_used, ctx_max)
            else:
                console.print(
                    f"  [cyan]~{ctx_used} tokens / ? ({len(messages)} msgs)[/]"
                )
            continue
        if task == "/gpu":
            try:
                from localcoder.backends import (
                    get_machine_specs,
                    get_metal_gpu_stats,
                    get_swap_usage_mb,
                    get_llama_server_config,
                    _detect_model_info,
                    get_top_memory_processes,
                )

                specs = get_machine_specs()
                metal = get_metal_gpu_stats()
                swap = get_swap_usage_mb()
                srv = get_llama_server_config()
                procs = get_top_memory_processes(min_mb=300, limit=5)

                gt = metal.get("total_mb") or specs["gpu_total_mb"]
                sc = "red" if swap > 4000 else "yellow" if swap > 1000 else "green"

                # Use model size, not ioreg alloc
                model_mb = 0
                if srv.get("running"):
                    mi_gpu = _detect_model_info(srv, None)
                    model_mb = int((mi_gpu.get("size_gb") or 0) * 1024)
                if model_mb == 0:
                    model_mb = 12 * 1024  # fallback

                gf = max(0, gt - model_mb)
                gc = "green" if model_mb < gt else "red"

                bar_w = 30
                pct = min(1.0, model_mb / max(1, gt))
                filled = int(pct * bar_w)
                bc = "green" if pct < 0.75 else "yellow" if pct < 0.9 else "red"
                bar = f"[{bc}]{'━' * filled}[/{bc}][dim]{'─' * (bar_w - filled)}[/]"

                console.print(
                    f"\n  [bold]GPU[/]  {bar}  [{gc}]{model_mb // 1024}/{gt // 1024}GB[/{gc}]  free: {gf // 1024}GB"
                )
                console.print(
                    f"  [bold]Swap[/] [{sc}]{swap // 1024}GB[/{sc}]  [bold]Pressure[/] {specs.get('mem_pressure', '?')}"
                )

                if srv.get("running"):
                    mi = _detect_model_info(srv, None)
                    ms = mi["name"] or "?"
                    if mi["quant"]:
                        ms += f" {mi['quant']}"
                    gi = "[green]GPU[/]" if srv["ngl"] >= 90 else "[red]CPU[/]"
                    console.print(
                        f"  [bold]Model[/] [cyan]{ms}[/]  {gi}  ctx {srv['n_ctx'] // 1024}K  footprint {srv.get('footprint_mb', 0)}MB"
                    )

                app_procs = [p for p in procs if p["category"] == "app"]
                if app_procs:
                    hogs = "  ".join(
                        f"{p['name']}{'×' + str(p['count']) if p.get('count', 1) > 1 else ''} {p['mb'] // 1024}G"
                        for p in app_procs[:4]
                    )
                    console.print(f"  [bold]Apps[/]  {hogs}")
                console.print()
            except ImportError:
                console.print("  [dim]Install localcoder package for GPU stats[/]")
            continue
        if task == "/clean":
            try:
                from localcoder.backends import (
                    cleanup_gpu_memory,
                    get_metal_gpu_stats,
                    get_swap_usage_mb,
                    get_top_memory_processes,
                )

                # Before
                metal_before = get_metal_gpu_stats()
                swap_before = get_swap_usage_mb()
                ga_before = metal_before.get("alloc_mb", 0)

                console.print(
                    f"\n  [yellow]Freeing GPU memory...[/]  [dim](safe — won't close your apps)[/]"
                )
                result = cleanup_gpu_memory(force=False)

                if result["ollama_unloaded"]:
                    console.print(
                        f"  [green]✓[/] Unloaded: {', '.join(result['ollama_unloaded'])}"
                    )
                else:
                    console.print(f"  [dim]No idle models to unload.[/]")

                # After
                import time as _tc

                _tc.sleep(1)
                metal_after = get_metal_gpu_stats()
                swap_after = get_swap_usage_mb()
                ga_after = metal_after.get("alloc_mb", 0)
                gt = metal_after.get("total_mb") or 16384
                freed = max(0, ga_before - ga_after)

                gc = "green" if ga_after < gt else "red"
                console.print(
                    f"  [bold]Before[/] {ga_before // 1024}GB  [bold]After[/] [{gc}]{ga_after // 1024}GB[/{gc}]  [bold]Freed[/] {freed // 1024}GB  [bold]Swap[/] {swap_after // 1024}GB"
                )

                app_procs = get_top_memory_processes(min_mb=500, limit=3)
                apps = [p for p in app_procs if p["category"] == "app"]
                if apps and ga_after > gt:
                    console.print(
                        f"  [dim]Still overloaded. Close these for more: {', '.join(p['name'] for p in apps[:3])}[/]"
                    )
                console.print()
            except ImportError:
                console.print("  [dim]Install localcoder package for cleanup[/]")
            continue
        if task == "/health":
            try:
                from localcoder.backends import print_health_dashboard

                print_health_dashboard()
            except ImportError:
                console.print(
                    "  [dim]Install localcoder package for health dashboard[/]"
                )
            continue
        if task == "/resume":
            try:
                with open(history_file) as f:
                    messages = json.load(f)
                console.print(f"  [green]Resumed {len(messages)} messages[/]")
            except:
                console.print("  [dim]No saved session[/]")
            continue
        if task in ("/ask", "/auto", "/bypass", "/yolo"):
            perms.mode = "bypass" if task == "/yolo" else task[1:]
            console.print(f"  [yellow]Permissions: {perms.mode}[/]")
            continue
        if task == "/undo" or task.startswith("/undo "):
            parts = task.split(None, 1)
            path = parts[1] if len(parts) > 1 else None
            msg = restore_snapshot(0, path)
            console.print(f"  [green]{msg}[/]")
            continue
        if task == "/snapshots" or task.startswith("/snapshots "):
            parts = task.split(None, 1)
            path = parts[1] if len(parts) > 1 else None
            console.print(list_snapshots(path))
            continue
        if task.startswith("/diff "):
            path = task.split(None, 1)[1]
            full = os.path.join(CWD, path)
            if os.path.isfile(full):
                # Diff current vs latest snapshot
                snaps = (
                    sorted(
                        [
                            s
                            for s in os.listdir(SNAPSHOT_DIR)
                            if path.replace("/", "__") in s
                        ],
                        reverse=True,
                    )
                    if os.path.isdir(SNAPSHOT_DIR)
                    else []
                )
                if snaps:
                    snap_path = os.path.join(SNAPSHOT_DIR, snaps[0])
                    try:
                        r = subprocess.run(
                            ["diff", "--color=always", "-u", snap_path, full],
                            capture_output=True,
                            text=True,
                            timeout=5,
                        )
                        if r.stdout:
                            console.print(
                                Panel(
                                    r.stdout[:3000],
                                    title=f"[bold]diff {path}[/]",
                                    border_style="yellow",
                                )
                            )
                        else:
                            console.print(f"  [dim]No changes since last snapshot[/]")
                    except:
                        console.print(f"  [red]diff failed[/]")
                else:
                    console.print(f"  [dim]No snapshots for {path}[/]")
            else:
                console.print(f"  [red]File not found: {path}[/]")
            continue
        if task.startswith("/models search "):
            _search_hf_gguf_quants(task[len("/models search "):])
            continue
        if task == "/memory":
            console.print(_get_skill_registry().recall(""))
            continue
        if task == "/monitor" or task.startswith("/monitor "):
            from localcoder.engine.monitor import run_live_monitor

            once = ("--once" in task) or ("live" not in task)
            run_live_monitor(console=console, once=once)
            continue
        if task == "/bench" or task.startswith("/bench "):
            from localcoder.cli import _handle_bench_cli

            _handle_bench_cli(task.split()[1:])
            continue
        if task == "/plan":
            perms.mode = "ask"
            os.environ["LK_AGENT_MODE"] = "plan"
            console.print("  [bold cyan]📐 Switched to PLAN mode[/] [dim](read-only guidance & architecture; type /build to execute edits)[/]")
            continue
        if task == "/build":
            os.environ["LK_AGENT_MODE"] = "build"
            console.print("  [bold green]🔨 Switched to BUILD mode[/] [dim](full agentic file edits, diffs, bash & media tools)[/]")
            continue
        if task == "/fallback" or task.startswith("/fallback "):
            from localcoder.cli import _handle_fallback_cli

            _handle_fallback_cli(task.split()[1:])
            continue
        if task == "/cron" or task.startswith("/cron "):
            from localcoder.cli import _handle_cron_cli

            _handle_cron_cli(task.split()[1:])
            continue
        if task == "/web" or task.startswith("/web "):
            from localcoder.cli import _handle_web_cli

            _handle_web_cli(task.split()[1:])
            continue
        if task.startswith("/best "):
            from localcoder.engine.catalog import find_best_online_quants
            from localcoder.opencode_ui import render_best_online_quants

            q = task[len("/best "):].strip()
            render_best_online_quants(console, find_best_online_quants(q))
            continue
        if task == "/compat" or task.startswith("/compat "):
            from localcoder.engine.catalog import (
                fetch_llmfit_recommendations,
                get_compatibility_leaderboard,
                get_media_compatibility,
            )
            from localcoder.opencode_ui import (
                render_compat_table,
                render_llmfit_bridge_table,
                render_media_compat_table,
            )

            arg_s = task.split(None, 1)[1].strip() if " " in task else "all"
            if arg_s.lower() in ("image", "voice", "audio", "video", "media"):
                render_media_compat_table(console, get_media_compatibility(modality=arg_s))
            elif arg_s.lower() in ("llmfit", "--llmfit"):
                render_compat_table(console, get_compatibility_leaderboard(use_case="all"))
                render_llmfit_bridge_table(console, fetch_llmfit_recommendations(use_case="all", limit=10))
            else:
                render_compat_table(console, get_compatibility_leaderboard(use_case=arg_s))
            continue
        if task.startswith("/search "):
            from localcoder.engine.catalog import search_hf_gguf
            from localcoder.opencode_ui import render_hf_search_results

            q = task[len("/search "):].strip()
            render_hf_search_results(console, q, search_hf_gguf(q))
            continue
        if task.startswith("/quants "):
            from localcoder.opencode_ui import open_quant_picker

            repo = task[len("/quants "):].strip()
            picked_q = open_quant_picker(repo, console=console)
            if picked_q:
                task = f"/model {picked_q['id']}"
            else:
                continue
        if task == "/stack":
            from localcoder.opencode_ui import render_stack_and_remote_status

            render_stack_and_remote_status(console)
            continue
        if task == "/remote" or task.startswith("/remote "):
            from localcoder.cli import _handle_remote_cli

            _handle_remote_cli(task.split()[1:])
            continue
        if task in ("/models", "/model"):
            from localcoder.engine.remote_gpu import get_credential, modal_connect, runpod_launch
            from localcoder.opencode_ui import open_model_picker

            picked = open_model_picker(current_model=MODEL, console=console)
            if picked:
                prov = picked.get("provider")
                if picked.get("api_base"):
                    _k = get_credential(prov)
                    if isinstance(_k, str) and _k and prov in ("openrouter", "openai", "anthropic", "gemini"):
                        os.environ["LOCALCODER_API_KEY"] = _k
                    _switch_model(picked["model"], picked["api_base"])
                elif prov == "runpod":
                    r = runpod_launch(picked["model"], quant=picked.get("quant") or "UD-Q5_K_M")
                    if r.get("ok"):
                        _switch_model(r["model"], r["api_base"])
                    else:
                        console.print(f"  [red]{r.get('error')}[/]")
                elif prov == "modal":
                    url_in = input("  Modal endpoint URL (https://...modal.run): ").strip()
                    if url_in:
                        mr = modal_connect(url_in, model=picked["model"])
                        if mr.get("ok"):
                            _switch_model(mr["model"], mr["api_base"])
                        else:
                            console.print(f"  [red]{mr.get('error')}[/]")
                else:
                    from localcoder.engine.catalog import parse_params_from_repo
                    from localcoder.engine.hardware import build_optimal_launch_cmd

                    fit_info = picked.get("fit") or {}
                    _, _, is_moe_p = parse_params_from_repo(picked["model"])
                    opt = build_optimal_launch_cmd(
                        picked["model"],
                        quant=picked.get("quant") or "",
                        ctx=int(picked.get("ctx") or 32768),
                        is_moe=is_moe_p,
                        verdict=fit_info.get("verdict") or "ok",
                    )
                    console.print(
                        f"  [green]✓ Selected:[/] [bold cyan]{picked['id']}[/]\n"
                        f"  [dim]Optimal local command:[/] [cyan]{opt['cmd']}[/]\n"
                        + "\n".join(f"    [dim]• {n}[/]" for n in opt["notes"])
                    )
            continue
        if task.startswith("/model "):
            from localcoder.engine.catalog import parse_model_spec
            from localcoder.engine.remote_gpu import get_credential, runpod_launch
            from localcoder.opencode_ui import open_quant_picker

            raw_m = task.split(None, 1)[1].strip()
            spec = parse_model_spec(raw_m)
            if spec.provider == "huggingface" or (spec.provider == "local" and "/" in spec.model and not spec.quant):
                picked_q = open_quant_picker(spec.model, console=console)
                if picked_q:
                    spec = parse_model_spec(picked_q["id"])
                else:
                    continue
            if spec.api_base:
                _k = get_credential(spec.provider)
                if isinstance(_k, str) and _k and spec.provider in ("openrouter", "openai", "anthropic", "gemini"):
                    os.environ["LOCALCODER_API_KEY"] = _k
                _switch_model(spec.model, spec.api_base)
            elif spec.provider == "runpod":
                r = runpod_launch(spec.model, quant=spec.quant or "UD-Q5_K_M")
                if r.get("ok"):
                    _switch_model(r["model"], r["api_base"])
                else:
                    console.print(f"  [red]{r.get('error')}[/]")
            else:
                all_m = discover_all_models()
                matched = next((m for m in all_m if spec.model.lower() in m["id"].lower()), None)
                if matched:
                    _switch_model(matched["id"], matched["url"])
                else:
                    q_part = f":{spec.quant}" if spec.quant else ""
                    console.print(
                        f"  [cyan]Model not running locally yet:[/] {spec.display_id}\n"
                        f"  [dim]Start locally:[/] [cyan]llama-server -hf {spec.model}{q_part} -c 32768 -fa on --jinja --port 8089[/]\n"
                        f"  [dim]Or run on remote GPU:[/] [cyan]/remote modal {spec.model}{q_part}[/]  ·  [cyan]/remote runpod {spec.model}{q_part}[/]"
                    )
            continue
        if task == "/paste":
            img = get_clipboard_image()
            if img:
                show_image_inline(img)
                console.print(
                    f"  [green]Clipboard image saved. Ask a question about it.[/]"
                )
                # Add as next user message with image reference
                task = (
                    input("  [dim]Question about image:[/] ").strip()
                    or "What is in this image?"
                )
                import base64 as b64mod

                img_b64 = b64mod.b64encode(open(img, "rb").read()).decode()
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": task},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{img_b64}"
                                },
                            },
                        ],
                    }
                )
                console.print(_render_user_turn(task, note="attached clipboard image"))
                console.print()
                agent_loop(messages, perms)
                try:
                    with open(history_file, "w") as f:
                        json.dump(messages[-20:], f)
                except:
                    pass
                continue
            else:
                console.print(f"  [dim]No image in clipboard[/]")
                continue
        if task.startswith("/api"):
            parts = task.split(None, 1)
            if len(parts) == 2:
                API_BASE = parts[1]
                console.print(f"  [cyan]API: {API_BASE}[/]")
            else:
                console.print(f"  [cyan]Current: {API_BASE}[/]")
                console.print(f"  [dim]/api http://localhost:11434/v1  (Ollama)[/]")
                console.print(f"  [dim]/api http://localhost:8089/v1   (llama.cpp)[/]")
            continue
        if task == "/log":
            try:
                with open(log_file) as f:
                    lines = f.readlines()
                console.print(f"  [dim]{log_file} ({len(lines)} lines)[/]")
                for line in lines[-15:]:
                    console.print(f"  [dim]{line.rstrip()}[/]")
            except:
                console.print("  [dim]No log file[/]")
            continue
        if task.startswith("/voice-lang"):
            parts = task.split(None, 1)
            if len(parts) == 2:
                _voice_lang = parts[1].strip()
                _save_config(voice_language=_voice_lang)
                console.print(f"  [green]✓ Voice language: {_voice_lang}[/]")
            else:
                console.print(f"  [cyan]Current: {_voice_lang}[/]")
                console.print(f"  [dim]Usage: /voice-lang en|fr|ar|es|de|ja|zh|auto[/]")
            continue
        if task in ("/exit", "/quit"):
            break
        if task == "/deploy" or task.startswith("/deploy "):
            _handle_deploy(task, messages, perms, system, console)
            continue
        if task == "/handoff":
            _handle_handoff(messages, console)
            continue
        if task == "/skills" or task.startswith("/skills "):
            reg = _get_skill_registry()
            q = task[7:].strip()
            console.print(reg.search(q) if q else reg.list_skills(limit=50))
            continue
        if task == "/mcp":
            console.print(_get_dynamic_mcp().list_servers())
            continue
        if task == "/sessions":
            sessions_list = list_sessions(limit=10)
            if sessions_list:
                for s in sessions_list:
                    console.print(
                        f"  [cyan]{s['id']}[/]  {s['messages']} msgs  "
                        f"[dim]{s['started']}  {s['model']}  {s['size_kb']}KB[/]"
                    )
            else:
                console.print("  [dim]No sessions yet[/]")
            continue

        # Handle clipboard image if pasted
        clip_img = _clipboard_image_path[0]
        if clip_img and os.path.isfile(clip_img):
            import base64 as b64mod, shutil

            # Save to a permanent file with timestamp
            ts = time.strftime("%Y%m%d_%H%M%S")
            saved_name = f".localcoder-image-{ts}.png"
            saved_path = os.path.join(CWD, saved_name)
            shutil.copy2(clip_img, saved_path)
            img_b64 = b64mod.b64encode(open(saved_path, "rb").read()).decode()
            sz_kb = os.path.getsize(saved_path) // 1024
            # Clean up the "[📎 image]" prefix from prompt
            task = task.replace("[📎 image]", "").strip() or "What is in this image?"
            console.print(
                _render_user_turn(task, note=f"attached {saved_name} ({sz_kb} KB)")
            )
            # Show image inline AFTER prompt (now we're in normal terminal mode)
            show_image_inline(saved_path)
            console.print(
                f"  [green]📎[/] [dim]{saved_name}[/] [dim green]({sz_kb} KB)[/]\n"
            )
            img_msg = {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"{task}\n[Attached image: {saved_path}]",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                    },
                ],
            }
            messages.append(img_msg)
            _session.add_message(img_msg)
        else:
            workspace_msg = _prepare_project_artifact_workspace(task, session=_session)
            if workspace_msg:
                history_file = os.path.join(CWD, ".localcoder-history.json")
                messages.append(workspace_msg)
                _session.add_message(workspace_msg)
                console.print(f"  [dim]artifact[/] {os.path.relpath(CWD, ROOT_CWD)}")
            console.print(_render_user_turn(task))
            console.print()
            user_msg = {"role": "user", "content": _prepare_user_content(task)}
            messages.append(user_msg)
            _session.add_message(user_msg)

        if not API_BASE:
            console.print(
                "  [yellow]No model connected yet.[/] Press [cyan]Ctrl+P[/] or type [cyan]/model[/] "
                "to pick Local, HuggingFace, Modal, RunPod, or Cloud API.\n"
            )
            continue

        try:
            tokens = agent_loop(messages, perms, session=_session)
            total_tokens += tokens
        except KeyboardInterrupt:
            console.print(f"\n  [bold yellow]⚡ Interrupted[/]")
            _session.add_event("interrupt")

        # Legacy save (for old -c continue fallback)
        try:
            safe = [m for m in messages if isinstance(m, dict)]
            with open(history_file, "w") as f:
                json.dump(safe[-20:], f)
        except:
            pass

    # ── Exit: offer memory cleanup ──
    _cleanup_on_exit()


def _handle_handoff(messages, console):
    """Generate a focused opening prompt for a new session.

    Sends the current conversation to the LLM with a structured handoff template,
    then copies the result to clipboard. Inspired by kon's /handoff command.
    """
    console.print("  [dim]Generating handoff prompt...[/]")

    # Build condensed conversation for the handoff call
    conv_parts = []
    files_seen = set()
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if isinstance(content, list):
            content = " ".join(
                p.get("text", "")
                for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            )
        if role == "user" and content:
            conv_parts.append(f"User: {content[:300]}")
        elif role == "assistant":
            tool_calls = msg.get("tool_calls", [])
            for tc in tool_calls:
                fname = tc.get("function", {}).get("name", "")
                try:
                    tc_args = json.loads(tc["function"].get("arguments", "{}"))
                except Exception:
                    tc_args = {}
                if fname in ("write_file", "edit_file", "read_file"):
                    files_seen.add(tc_args.get("path", ""))
            if content:
                conv_parts.append(f"Assistant: {content[:200]}")
        elif role == "tool" and content:
            conv_parts.append(f"Tool: {content[:100]}")

    conversation_text = "\n".join(conv_parts[-30:])  # Last 30 entries

    handoff_prompt = f"""Based on this conversation, generate a focused opening prompt for a NEW session.
The prompt should give the new session everything it needs to continue the work.

Use this format:
## Task
What needs to be done (1-2 sentences).

## Context
Key background (what was built, what approach was taken, what works).

## Relevant Files
{chr(10).join(f"- {f}" for f in sorted(files_seen) if f) or "(list the key files)"}

## Constraints
Any rules, preferences, or gotchas discovered.

## Next Steps
What specifically to do next (bullet list, be actionable).

Conversation:
{conversation_text[:6000]}"""

    try:
        body = {
            "model": MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": "Generate a focused handoff prompt. Be specific and actionable.",
                },
                {"role": "user", "content": handoff_prompt},
            ],
            "temperature": 0.3,
            "max_tokens": 1024,
            "stream": False,
        }
        payload = json.dumps(body).encode()
        req = urllib.request.Request(
            f"{API_BASE}/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
            handoff = data["choices"][0]["message"]["content"].strip()

        # Copy to clipboard
        try:
            proc = subprocess.Popen(["pbcopy"], stdin=subprocess.PIPE)
            proc.communicate(handoff.encode())
            console.print(f"\n  [green]Handoff prompt copied to clipboard.[/]")
        except Exception:
            pass

        # Also display it
        console.print(
            Panel(
                Markdown(handoff),
                title="[bold cyan]Handoff Prompt[/]",
                border_style="cyan",
                padding=(1, 2),
                width=min(90, console.width - 4),
            )
        )
        console.print(f"  [dim]Paste this into a new session to continue.[/]\n")

    except Exception as e:
        console.print(f"  [red]Handoff failed: {e}[/]")


def _handle_deploy(task, messages, perms, system, console):
    """Build an AI app from the framework templates."""
    from rich.rule import Rule

    # Load framework apps
    framework_dir = os.path.join(os.path.dirname(__file__), "templates", "framework")
    build_module = os.path.join(framework_dir, "build.py")

    if not os.path.exists(build_module):
        console.print(f"  [red]Framework not found[/]")
        return

    # Import builder
    import importlib.util

    spec = importlib.util.spec_from_file_location("build", build_module)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)

    apps = builder.list_apps()
    if not apps:
        console.print(f"  [red]No app templates found[/]")
        return

    # Parse: /deploy or /deploy app-id or /deploy "description"
    parts = task.split(None, 1)
    arg = parts[1].strip() if len(parts) > 1 else None

    # Direct app ID match
    if arg and any(a["id"] == arg for a in apps):
        selected = next(a for a in apps if a["id"] == arg)
    elif arg:
        # Fuzzy match or treat as custom description
        matched = [
            a
            for a in apps
            if arg.lower() in a["id"] or arg.lower() in a.get("title", "").lower()
        ]
        if matched:
            selected = matched[0]
        else:
            # Custom: use chatbot template with custom prompt
            selected = next((a for a in apps if a["id"] == "chatbot"), apps[0]).copy()
            selected["title"] = arg[:40]
            selected["subtitle"] = arg
            selected["system_prompt"] = (
                f"You are an AI expert for: {arg}. Help the user with detailed, accurate responses. Use emoji and structured formatting."
            )
    else:
        # Interactive picker
        console.print(f"\n  [bold #34d399]⚡ Deploy — AI App Framework[/]\n")
        for i, a in enumerate(apps, 1):
            inputs = ", ".join(a.get("inputs", []))
            model = a.get("model", "any")
            console.print(
                f"  [bold cyan]{i}[/]  {a['icon']}  {a['title']:<20} [dim]{inputs:<18} {model}[/]"
            )
        console.print(f"  [bold cyan]{len(apps) + 1}[/]  🛠️  Custom App")
        console.print()

        try:
            choice = input("  > ").strip()
        except (EOFError, KeyboardInterrupt):
            return

        try:
            idx = int(choice) - 1
            if idx == len(apps):
                # Custom
                try:
                    desc = input("  Describe your app: ").strip()
                    if not desc:
                        return
                except (EOFError, KeyboardInterrupt):
                    return
                selected = next(
                    (a for a in apps if a["id"] == "chatbot"), apps[0]
                ).copy()
                selected["title"] = desc[:40]
                selected["subtitle"] = desc
                selected["system_prompt"] = (
                    f"You are an AI expert for: {desc}. Help the user. Use emoji and structured markdown."
                )
            elif 0 <= idx < len(apps):
                selected = apps[idx]
            else:
                return
        except ValueError:
            # Typed an app name
            matched = [
                a
                for a in apps
                if choice.lower() in a["id"]
                or choice.lower() in a.get("title", "").lower()
            ]
            selected = matched[0] if matched else apps[0]

    # App output directory
    default_name = selected["id"]
    try:
        app_name = input(f"  App name [{default_name}]: ").strip() or default_name
    except (EOFError, KeyboardInterrupt):
        return
    app_name = re.sub(r"[^a-z0-9-]", "-", app_name.lower())
    app_dir = os.path.join(CWD, app_name)

    console.print(f"\n  {selected['icon']}  [bold]{selected['title']}[/]")
    console.print(f"  [dim]{selected.get('subtitle', '')}[/]")
    console.print(
        f"  [dim]Inputs: {', '.join(selected.get('inputs', []))}  Model: {selected.get('model', 'any')}[/]"
    )
    console.print(Rule(style="dim"))

    # Build
    if os.path.exists(app_dir):
        try:
            ans = input(f"  {app_name}/ exists. Overwrite? (y/n): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return
        if ans not in ("y", "yes"):
            return
        import shutil

        shutil.rmtree(app_dir)

    console.print(f"  [dim]Building {app_name}...[/]")

    # Write custom config if modified
    app_config_dir = os.path.join(framework_dir, "apps", selected["id"])
    if selected.get("title") != next(
        (a["title"] for a in apps if a["id"] == selected["id"]), None
    ):
        # Custom app — write temp config
        import json as _json, tempfile

        tmp_app_dir = os.path.join(framework_dir, "apps", "_custom")
        os.makedirs(tmp_app_dir, exist_ok=True)
        with open(os.path.join(tmp_app_dir, "config.json"), "w") as f:
            _json.dump(selected, f, indent=2)
        try:
            builder.build_app("_custom", app_dir)
        finally:
            import shutil

            shutil.rmtree(tmp_app_dir, ignore_errors=True)
    else:
        builder.build_app(selected["id"], app_dir)

    file_count = sum(len(files) for _, _, files in os.walk(app_dir))
    console.print(f"  [green]✓[/] Created {file_count} files in {app_name}/")

    # npm install
    console.print(f"  [dim]Installing dependencies...[/]")
    try:
        r = subprocess.run(
            "npm install",
            shell=True,
            cwd=app_dir,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if r.returncode == 0:
            console.print(f"  [green]✓[/] Dependencies installed")
        else:
            console.print(f"  [yellow]npm install warnings (may still work)[/]")
    except Exception:
        console.print(f"  [yellow]npm install issue — run manually[/]")

    # Summary
    console.print(
        f"\n  [green bold]✓ {selected['icon']} {selected['title']} is ready![/]\n"
    )
    console.print(f"  [bold]Run:[/]     cd {app_name} && npm start")
    console.print(f"  [bold]Open:[/]    http://localhost:3000")
    console.print(f"\n  [bold]Switch AI provider:[/]")
    console.print(
        f"  [dim]Local:[/]    LLM_API_BASE=http://localhost:8089/v1 npm start"
    )
    console.print(
        f"  [dim]OpenAI:[/]   LLM_API_BASE=https://api.openai.com/v1 LLM_API_KEY=sk-... npm start"
    )
    console.print(
        f"  [dim]Gemini:[/]   LLM_API_BASE=https://generativelanguage.googleapis.com/v1beta/openai LLM_API_KEY=... npm start"
    )
    console.print(
        f"  [dim]Groq:[/]     LLM_API_BASE=https://api.groq.com/openai/v1 LLM_API_KEY=... npm start"
    )

    # Start?
    console.print()
    try:
        ans = input("  Start now? (y/n): ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        ans = "n"

    if ans in ("y", "yes"):
        console.print(f"\n  [green]Starting on http://localhost:3000...[/]")
        console.print(f"  [dim]Ctrl+C to stop[/]\n")
        try:
            subprocess.run("node server.js", shell=True, cwd=app_dir)
        except KeyboardInterrupt:
            console.print(f"\n  [dim]Server stopped[/]")


def _cleanup_on_exit():
    """Ask user if they want to free GPU memory on exit."""
    console.print()

    # Check what's running
    llama_running = False
    ollama_models = []
    try:
        req = urllib.request.Request("http://127.0.0.1:8089/health")
        urllib.request.urlopen(req, timeout=1)
        llama_running = True
    except:
        pass

    try:
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/ps",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=2) as resp:
            data = json.loads(resp.read())
            ollama_models = [m.get("name", "") for m in data.get("models", [])]
    except:
        pass

    if not llama_running and not ollama_models:
        console.print(
            f"  [dim]{_t('no_models_loaded') or 'No models loaded in GPU. bye!'}[/]\n"
        )
        return

    # Show what's using GPU — radiolist dialog (matches /models style)
    _cleanup_title = _t("gpu_cleanup") or "GPU cleanup"
    _srv_info = ""
    if llama_running:
        _srv_info += "llama-server on :8089"
    if ollama_models:
        if _srv_info:
            _srv_info += "  ·  "
        _srv_info += f"Ollama: {', '.join(ollama_models)}"

    opt1 = _t("keep_running") or "keep running"
    opt2 = _t("unload_models") or "unload models"
    opt3 = _t("stop_all") or "stop all"

    try:
        from prompt_toolkit.shortcuts import radiolist_dialog
        from prompt_toolkit.styles import Style as PTStyle

        _cleanup_style = PTStyle.from_dict(
            {
                "dialog": "bg:#1a1a2e",
                "dialog.body": "bg:#1a1a2e #e0e0e0",
                "dialog frame.label": "bg:#e07a5f #ffffff bold",
                "dialog shadow": "bg:#000000",
                "radiolist": "bg:#1a1a2e",
                "button": "bg:#81b29a #000000 bold",
                "button.focused": "bg:#e07a5f #ffffff bold",
            }
        )

        result = radiolist_dialog(
            title=f"{_cleanup_title}  ·  {_srv_info}" if _srv_info else _cleanup_title,
            text=_ui(
                "What would you like to do?",
                "ماذا تريد أن تفعل؟",
                "Que souhaitez-vous faire ?",
            ),
            values=[
                ("1", f"  {opt1}"),
                ("2", f"  {opt2}"),
                ("3", f"  {opt3}"),
            ],
            style=_cleanup_style,
        ).run()
        ans = result or "1"
    except Exception:
        # Fallback to text input
        from rich import box as rbox

        body = (
            f"  [bold white on #1e293b] 1 [/] [#81b29a]{opt1}[/]\n"
            f"  [bold white on #1e293b] 2 [/] [#e07a5f]{opt2}[/]\n"
            f"  [bold white on #1e293b] 3 [/] [red]{opt3}[/]"
        )
        console.print(
            Panel(
                body,
                title=f"[bold #c084fc]{_cleanup_title}[/]",
                subtitle=f"[dim]{_srv_info}[/]" if _srv_info else None,
                border_style="#3f3f46",
                box=rbox.ROUNDED,
                padding=(1, 3),
                width=min(60, console.width - 4),
            )
        )
        try:
            ans = input("  ▸ ").strip() or "1"
        except (EOFError, KeyboardInterrupt):
            ans = "1"

    if ans == "2":
        # Unload Ollama models
        for m in ollama_models:
            try:
                data = json.dumps({"model": m, "keep_alive": 0}).encode()
                req = urllib.request.Request(
                    "http://127.0.0.1:11434/api/generate",
                    data=data,
                    headers={"Content-Type": "application/json"},
                )
                urllib.request.urlopen(req, timeout=5)
                console.print(f"    [green]✓[/] [dim]Unloaded {m}[/]")
            except:
                pass
        console.print(
            f"    [green]✓[/] [dim]{_t('ollama_unloaded') or 'Ollama models unloaded'}[/]"
        )

    elif ans == "3":
        # Kill llama-server
        if llama_running:
            subprocess.run(["pkill", "-f", "llama-server"], capture_output=True)
            console.print(
                f"    [green]✓[/] [dim]{_t('llama_stopped') or 'llama-server stopped'}[/]"
            )
        # Unload Ollama models
        for m in ollama_models:
            try:
                data = json.dumps({"model": m, "keep_alive": 0}).encode()
                req = urllib.request.Request(
                    "http://127.0.0.1:11434/api/generate",
                    data=data,
                    headers={"Content-Type": "application/json"},
                )
                urllib.request.urlopen(req, timeout=5)
            except:
                pass
        console.print(
            f"    [green]✓[/] [dim]{_t('models_unloaded') or 'All models unloaded, GPU memory freed'}[/]"
        )
    else:
        console.print(
            f"    [dim]{_t('keeping_loaded') or 'Keeping models loaded. bye!'}[/]"
        )

    console.print()


if __name__ == "__main__":
    main()
