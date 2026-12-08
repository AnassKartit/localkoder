"""localcoder CLI — main entry point."""

import argparse, json, os, sys, time, shutil, subprocess, uuid
from pathlib import Path

from rich.console import Console
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich import box

console = Console()

DEFAULT_LAUNCH_LOGO = Path.home() / ".localcoder" / "launch-logo.png"
LOCALCODER_HOME = Path.home() / ".localcoder"
DOWNLOADS_DIR = Path.home() / "Downloads"
PACKAGE_LAUNCHERS_DIR = Path(__file__).resolve().parent / "assets" / "launchers"
ITERM2_DYNAMIC_PROFILES_DIR = (
    Path.home() / "Library" / "Application Support" / "iTerm2" / "DynamicProfiles"
)
LOCALCODER_ITERM2_AR_PROFILE = "LocalCoder Arabic"
LANG_LOGO_NAMES = {
    "en": [
        "launch-logo-en.png",
        "LocalCoderEN.png",
        "localCoderEN.png",
        "launch-logo.png",
    ],
    "fr": ["launch-logo-fr.png", "LocalCoderFR.png", "localCoderFR.png"],
    "ar": ["launch-logo-ar.png", "LocalCoderAR.png", "localCoderAR.png"],
}

try:
    import arabic_reshaper
    from bidi.algorithm import get_display as _bidi_get_display
except Exception:
    arabic_reshaper = None
    _bidi_get_display = None


def _shape_arabic(text):
    if not text:
        return text
    try:
        native_pref = os.environ.get("LOCALCODER_NATIVE_ARABIC")
        tp = os.environ.get("TERM_PROGRAM", "")
        term_name = os.environ.get("TERM", "")
        terminal_supports_native = (
            tp in ("Apple_Terminal", "iTerm.app", "WezTerm")
            or "kitty" in term_name
            or "ghostty" in term_name
        )
        if native_pref == "1" or (native_pref != "0" and terminal_supports_native):
            return f"\u2067{text}\u2069"
        if not arabic_reshaper:
            return text
        reshaped = arabic_reshaper.reshape(text)
        if _bidi_get_display:
            return _bidi_get_display(reshaped)
        return reshaped
    except Exception:
        return text


def _ui_text(lang, en, ar):
    return _shape_arabic(ar) if lang == "ar" else en


def _resolve_launch_logo(cfg, lang="en"):
    override = os.environ.get("LOCALCODER_LAUNCH_LOGO") or cfg.get("launch_logo_path")
    candidates = []
    if override:
        candidates.append(Path(os.path.expanduser(override)))
    else:
        lang = (lang or "en").lower()
        for root in (PACKAGE_LAUNCHERS_DIR, LOCALCODER_HOME, DOWNLOADS_DIR):
            for name in LANG_LOGO_NAMES.get(lang, []):
                candidates.append(root / name)
        if lang != "en":
            for root in (PACKAGE_LAUNCHERS_DIR, LOCALCODER_HOME, DOWNLOADS_DIR):
                for name in LANG_LOGO_NAMES["en"]:
                    candidates.append(root / name)
        candidates.extend(
            [
                DEFAULT_LAUNCH_LOGO,
                DEFAULT_LAUNCH_LOGO.with_suffix(".webp"),
                DEFAULT_LAUNCH_LOGO.with_suffix(".jpg"),
            ]
        )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _find_pixterm():
    candidates = [
        shutil.which("pixterm"),
        str(Path.home() / "go" / "bin" / "pixterm"),
        str(Path.home() / ".local" / "bin" / "pixterm"),
    ]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate
    return None


def _find_timg():
    candidates = [
        shutil.which("timg"),
        "/opt/homebrew/bin/timg",
        str(Path.home() / ".local" / "bin" / "timg"),
    ]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate
    return None


def _terminal_program():
    if os.environ.get("TERM_PROGRAM"):
        return os.environ["TERM_PROGRAM"]
    if os.environ.get("WEZTERM_PANE"):
        return "WezTerm"
    term = os.environ.get("TERM", "")
    if "kitty" in term:
        return "kitty"
    if "ghostty" in term:
        return "ghostty"
    return term or "unknown"


def _terminal_supports_inline_images():
    tp = _terminal_program().lower()
    return (
        tp.startswith("iterm")
        or tp.startswith("wezterm")
        or tp.startswith("kitty")
        or tp.startswith("ghostty")
    )


def _launch_inline_images_enabled(cfg):
    raw = os.environ.get("LOCALCODER_LAUNCH_INLINE_IMAGE")
    if raw is not None:
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return bool(cfg.get("launch_inline_image", False))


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


def _terminal_prefers_arabic_rtl():
    tp = _terminal_program().lower()
    return (
        tp.startswith("iterm")
        or tp.startswith("wezterm")
        or tp.startswith("kitty")
        or tp.startswith("ghostty")
    )


def _ensure_macos_arabic_fonts():
    if sys.platform != "darwin":
        return False
    noto_sans = Path.home() / "Library" / "Fonts" / "NotoSansArabic[wdth,wght].ttf"
    noto_naskh = Path.home() / "Library" / "Fonts" / "NotoNaskhArabic[wght].ttf"
    if noto_sans.exists() and noto_naskh.exists():
        return True
    brew = shutil.which("brew")
    if not brew:
        return False
    try:
        subprocess.run(
            [
                brew,
                "install",
                "--cask",
                "font-noto-sans-arabic",
                "font-noto-naskh-arabic",
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return False
    return noto_sans.exists() and noto_naskh.exists()


def _run_osascript(script):
    try:
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=4,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return ""


def _capture_terminal_app_font():
    name = _run_osascript(
        'tell application "Terminal" to tell selected tab of front window to get font name'
    )
    size = _run_osascript(
        'tell application "Terminal" to tell selected tab of front window to get font size'
    )
    try:
        return name, int(size)
    except Exception:
        return None


def _set_terminal_app_font(font_name, font_size):
    _run_osascript(
        f'tell application "Terminal" to set font name of selected tab of front window to "{font_name}"'
    )
    _run_osascript(
        f'tell application "Terminal" to set font size of selected tab of front window to {int(font_size)}'
    )


def _capture_iterm2_profile_name():
    return _run_osascript(
        'tell application "iTerm2" to tell current session of current window to get profile name'
    )


def _emit_iterm2_set_profile(profile_name):
    if not profile_name or not sys.stdout.isatty():
        return
    sys.stdout.write(f"\033]1337;SetProfile={profile_name}\a")
    sys.stdout.flush()


def _ensure_iterm2_arabic_profile(parent_profile="Default"):
    try:
        ITERM2_DYNAMIC_PROFILES_DIR.mkdir(parents=True, exist_ok=True)
        profile = {
            "Name": LOCALCODER_ITERM2_AR_PROFILE,
            "Guid": str(uuid.uuid5(uuid.NAMESPACE_DNS, "localcoder-arabic-profile")),
            "Dynamic Profile Parent Name": parent_profile or "Default",
            "Use Non-ASCII Font": True,
            "Non Ascii Font": "NotoSansArabic-Regular 16",
        }
        profile_path = ITERM2_DYNAMIC_PROFILES_DIR / "localcoder-fonts.json"
        profile_path.write_text(
            json.dumps({"Profiles": [profile]}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return True
    except Exception:
        return False


def _apply_session_font_overrides(ui_lang):
    """Best-effort session-local font switch for Arabic on macOS terminals."""
    if (
        sys.platform != "darwin"
        or ui_lang != "ar"
        or not sys.stdout.isatty()
        or os.environ.get("LOCALCODER_FORCE_TERMINAL_FONT", "1") == "0"
    ):
        return None

    tp = _terminal_program().lower()

    if tp == "apple_terminal":
        previous = _capture_terminal_app_font()
        _set_terminal_app_font("NotoSansArabic-Regular", 16)

        def _restore_terminal():
            if previous:
                _set_terminal_app_font(previous[0], previous[1])

        return _restore_terminal

    if tp.startswith("iterm"):
        previous_profile = _capture_iterm2_profile_name() or "Default"
        if _ensure_iterm2_arabic_profile(parent_profile=previous_profile):
            _emit_iterm2_set_profile(LOCALCODER_ITERM2_AR_PROFILE)

            def _restore_iterm():
                if (
                    previous_profile
                    and previous_profile != LOCALCODER_ITERM2_AR_PROFILE
                ):
                    _emit_iterm2_set_profile(previous_profile)

            return _restore_iterm

    return None


def _render_timg_launch_logo(cfg, lang="en"):
    logo_path = _resolve_launch_logo(cfg, lang=lang)
    timg = _find_timg()
    if not logo_path or not timg or not sys.stdout.isatty():
        return False

    term = shutil.get_terminal_size((100, 32))
    cols = max(50, min(term.columns - 2, 140))
    rows = max(12, min(term.lines - 10, 34))
    proto = "i" if os.environ.get("TERM_PROGRAM", "").startswith("iTerm") else "h"

    try:
        os.system("clear" if os.name != "nt" else "cls")
        subprocess.run(
            [timg, "-g", f"{cols}x{rows}", "-C", "-p", proto, str(logo_path)],
            check=True,
            stdout=sys.stdout,
            stderr=subprocess.DEVNULL,
        )
        return True
    except Exception:
        return False


def _render_pixterm_launch_logo(cfg, lang="en"):
    logo_path = _resolve_launch_logo(cfg, lang=lang)
    pixterm = _find_pixterm()
    if not logo_path or not pixterm or not sys.stdout.isatty():
        return False

    term = shutil.get_terminal_size((100, 32))
    cols = max(46, min(term.columns - 4, 110))
    rows = max(12, min(term.lines // 2, 18))

    try:
        os.system("clear" if os.name != "nt" else "cls")
        subprocess.run(
            [
                pixterm,
                "-d",
                "0",
                "-s",
                "2",
                "-tc",
                str(cols),
                "-tr",
                str(rows),
                "-m",
                "0b1118",
                str(logo_path),
            ],
            check=True,
            stdout=sys.stdout,
            stderr=subprocess.DEVNULL,
        )
        return True
    except Exception:
        return False


def _render_terminal_launch_logo(cfg, lang="en"):
    if not _terminal_supports_inline_images():
        return False
    if os.environ.get("TERM_PROGRAM", "").startswith("iTerm"):
        return _render_timg_launch_logo(cfg, lang=lang) or _render_pixterm_launch_logo(
            cfg, lang=lang
        )
    return _render_pixterm_launch_logo(cfg, lang=lang) or _render_timg_launch_logo(
        cfg, lang=lang
    )


def _launch_style(cfg):
    return (
        (
            os.environ.get("LOCALCODER_LAUNCH_STYLE")
            or cfg.get("launch_style")
            or "retro"
        )
        .strip()
        .lower()
    )


def _retro_bar(used, total, width=26):
    total = max(1, total)
    ratio = max(0.0, min(1.0, used / total))
    filled = int(round(ratio * width))
    return f"[#6CFF6C]{'█' * filled}[/][#17301b]{'░' * (width - filled)}[/]"


def _render_retro_launcher(
    specs,
    srv,
    verdict,
    border_color,
    used_mb,
    gpu_total,
    free_mb,
    swap_mb,
    all_good,
    ui_lang="en",
):
    title = Text(
        _ui_text(ui_lang, "LOCALCODER.EXE", "المبرمج-المحلي.EXE"), style="bold #d7b46a"
    )
    subtitle = Text(
        _ui_text(
            ui_lang,
            "retro boot profile :: local offline coding system",
            "نمط إقلاع كلاسيكي :: نظام برمجة محلي دون اتصال",
        ),
        style="#53d6ff",
    )

    logo_lines = [
        " _     ___   ____   _    _      ____ ___  ____  _____ ____ ",
        "| |   / _ \\ / ___| / \\  | |    / ___/ _ \\|  _ \\| ____|  _ \\",
        "| |  | | | | |    / _ \\ | |   | |  | | | | | | |  _| | |_) |",
        "| |__| |_| | |___/ ___ \\| |___| |__| |_| | |_| | |___|  _ < ",
        "|_____\\___/ \\____/_/   \\_\\_____|\\____\\___/|____/|_____|_| \\_\\",
    ]
    logo = Group(*[Text(line, style="bold #d7b46a") for line in logo_lines])

    status = Table.grid(expand=True)
    status.add_column(style="bold #53d6ff", ratio=18)
    status.add_column(ratio=42)
    status.add_column(style="#f5deb3", ratio=26)

    renderer = (
        _ui_text(ui_lang, "GPU", "معالج رسوم")
        if srv.get("ngl", 0) >= 90
        else _ui_text(ui_lang, "CPU", "معالج")
    )
    status.add_row(
        _ui_text(ui_lang, "MODEL SLOT", "خانة النموذج"),
        f"[#d7b46a]{srv.get('model_path') or _ui_text(ui_lang, 'autodetect', 'اكتشاف تلقائي')}[/]",
        f"[bold {border_color}]{verdict}[/]",
    )
    status.add_row(
        _ui_text(ui_lang, "RENDERER", "المعالجة"),
        f"[#d7b46a]{renderer}[/]  ctx {max(1, srv.get('n_ctx', 0)) // 1024}K",
        f"[#53d6ff]{specs['chip']}[/]",
    )
    status.add_row(
        _ui_text(ui_lang, "VRAM LOAD", "تحميل الذاكرة"),
        _retro_bar(used_mb, gpu_total),
        f"[#f5deb3]{used_mb // 1024}/{gpu_total // 1024} GB[/]  "
        + _ui_text(ui_lang, f"free {free_mb // 1024} GB", f"متاح {free_mb // 1024} GB"),
    )
    status.add_row(
        _ui_text(ui_lang, "SWAP FILE", "ملف المبادلة"),
        _retro_bar(min(swap_mb, 8192), 8192),
        f"[#f5deb3]{swap_mb // 1024} GB[/]  "
        + _ui_text(
            ui_lang,
            "stable" if all_good else "watch apps",
            "مستقر" if all_good else "أغلق بعض التطبيقات",
        ),
    )
    status.add_row(
        _ui_text(ui_lang, "SYSTEM", "النظام"),
        f"[#f5deb3]{specs['ram_gb']} GB RAM[/]  {specs.get('gpu_cores', '?')} GPU cores",
        f"[#53d6ff]{_ui_text(ui_lang, 'offline / agent ready', 'دون اتصال / الوكيل جاهز')}[/]",
    )

    controls = Text()
    controls.append(" [ENTER] ", style="bold black on #d7b46a")
    controls.append(
        _ui_text(ui_lang, "start session  ", "ابدأ الجلسة  "), style="#f5deb3"
    )
    controls.append(" [1-9] ", style="bold black on #53d6ff")
    controls.append(_ui_text(ui_lang, "try models  ", "جرّب النماذج  "), style="#f5deb3")
    controls.append(" [C] ", style="bold black on #c97b36")
    controls.append(_ui_text(ui_lang, "cleanup  ", "تنظيف  "), style="#f5deb3")
    controls.append(" [Q] ", style="bold black on #ff7b72")
    controls.append(_ui_text(ui_lang, "quit", "خروج"), style="#f5deb3")

    return Panel(
        Group(title, subtitle, Text(""), logo, Text(""), status, Text(""), controls),
        title=f"[bold #53d6ff] {_ui_text(ui_lang, 'boot menu', 'قائمة الإقلاع')} [/]",
        subtitle=f"[bold {border_color}] {verdict} [/]",
        border_style=border_color,
        box=box.DOUBLE,
        padding=(1, 2),
        width=min(100, console.width - 2 if console.width > 4 else 100),
    )


def _handle_mcp_cli(argv):
    """Claude-Code-style `localcoder mcp list|add|remove|test` CLI."""
    from localcoder.dynamic_loader import DynamicMCPLoader
    from localcoder.mcp_client import MCP_CONFIG_PATH

    sub = argv[0] if argv else "list"
    if sub == "serve":
        from localcoder.mcp_server import run_mcp_http, run_mcp_stdio

        use_http = "--http" in argv[1:]
        toolset = "all"
        port = 8788
        for idx, tok in enumerate(argv[1:], 1):
            if tok == "--toolset" and idx + 1 < len(argv):
                toolset = argv[idx + 1]
            elif tok.startswith("--toolset="):
                toolset = tok.split("=", 1)[1]
            elif tok == "--port" and idx + 1 < len(argv):
                port = int(argv[idx + 1])
        if use_http:
            raise SystemExit(run_mcp_http(port=port, toolset=toolset))
        raise SystemExit(run_mcp_stdio(toolset=toolset))
    if sub == "doctor":
        from localcoder.mcp_server import run_mcp_doctor

        rep = run_mcp_doctor()
        console.print(f"[bold cyan]◆ LocalKoder MCP Doctor[/] · [green]{rep['tools_count']} tools[/] · [magenta]{rep['mcp_apps_count']} SEP-1865 MCP Apps[/]")
        for _, info in (rep.get("host_agents") or {}).items():
            mark = "[green]● ok[/]" if info.get("installed") else "[dim]○ missing[/]"
            console.print(f"  {info.get('label',''):44s} {mark}")
        bl = rep.get("blender_live") or {}
        console.print(f"  {'Blender 5.x Live TCP (:9876)':44s} {'[green]● connected[/]' if bl.get('connected') else '[dim]○ offline[/]'}")
        console.print(f"  {'Focused toolsets (--toolset ...)':44s} [dim]{', '.join(sorted((rep.get('toolsets') or {}).keys()))}[/]")
        return
    if sub in ("-h", "--help", "help"):
        console.print(
            "Usage:\n"
            "  lk mcp serve                                      run LocalMediaGen GPU orchestrator MCP stdio server\n"
            "  lk mcp list\n"
            "  lk mcp add <name> [--env KEY=VAL ...] -- <command> [args...]\n"
            "  lk mcp remove <name>\n"
            "  lk mcp test <name>\n"
        )
        return

    if sub == "list":
        loader = DynamicMCPLoader()
        t = Table(title=f"◆ LK · LocalKoder Lazy MCP Servers ({len(loader.configs)})", box=box.ROUNDED)
        t.add_column("Server", style="bold cyan")
        t.add_column("Source", style="dim")
        t.add_column("Command")
        for name in sorted(loader.configs):
            c = loader.configs[name]
            cmd_s = f"{c.command} {' '.join(c.args[:3])}".strip()
            t.add_row(name, c.source, cmd_s[:72])
        console.print(t)
        console.print("  [dim]All servers connect lazily on demand (0 startup tokens, 0 idle RAM).[/]")
        return

    if sub == "add":
        rest = argv[1:]
        if not rest:
            console.print("[red]Usage: localcoder mcp add <name> [--env K=V] -- <cmd> [args...][/]")
            sys.exit(2)
        name = rest[0]
        rest = rest[1:]
        env_map = {}
        while rest and rest[0] == "--env" and len(rest) >= 2:
            kv = rest[1]
            if "=" in kv:
                k, v = kv.split("=", 1)
                env_map[k] = v
            rest = rest[2:]
        if rest and rest[0] == "--":
            rest = rest[1:]
        if not rest:
            console.print("[red]Missing command after server name.[/]")
            sys.exit(2)
        MCP_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        data = json.loads(MCP_CONFIG_PATH.read_text()) if MCP_CONFIG_PATH.exists() else {"servers": {}}
        data.setdefault("servers", {})[name] = {
            "command": rest[0],
            "args": rest[1:],
            **({"env": env_map} if env_map else {}),
        }
        MCP_CONFIG_PATH.write_text(json.dumps(data, indent=2) + "\n")
        console.print(f"[green]✓ Added lazy MCP server '{name}' to {MCP_CONFIG_PATH}[/]")
        return

    if sub in ("remove", "rm", "delete"):
        if len(argv) < 2:
            console.print("[red]Usage: localcoder mcp remove <name>[/]")
            sys.exit(2)
        name = argv[1]
        if not MCP_CONFIG_PATH.exists():
            console.print(f"[yellow]No {MCP_CONFIG_PATH} found.[/]")
            return
        data = json.loads(MCP_CONFIG_PATH.read_text())
        servers = data.get("servers", {})
        if name not in servers:
            console.print(f"[yellow]Server '{name}' not found in {MCP_CONFIG_PATH}[/]")
            return
        del servers[name]
        MCP_CONFIG_PATH.write_text(json.dumps(data, indent=2) + "\n")
        console.print(f"[green]✓ Removed MCP server '{name}' from {MCP_CONFIG_PATH}[/]")
        return

    if sub == "test":
        if len(argv) < 2:
            console.print("[red]Usage: localcoder mcp test <name>[/]")
            sys.exit(2)
        loader = DynamicMCPLoader()
        out = loader.search_tools(server=argv[1], query="", top_k=20)
        console.print(out)
        if loader.mcp_manager:
            loader.mcp_manager.stop_all()
        return

    console.print(f"[red]Unknown mcp subcommand '{sub}'. Try: localcoder mcp --help[/]")
    sys.exit(2)


def _handle_skills_cli(argv):
    """Claude-Code-style `localcoder skills list|search|show` CLI."""
    from localcoder.dynamic_loader import SkillRegistry

    repo_skills = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", ".agents", "skills")
    )
    reg = SkillRegistry(cwd=os.getcwd(), repo_skills_dir=repo_skills)
    sub = argv[0] if argv else "list"
    if sub in ("-h", "--help", "help"):
        console.print(
            "Usage:\n"
            "  localcoder skills list\n"
            "  localcoder skills search <query>\n"
            "  localcoder skills show <name>\n"
        )
        return
    if sub == "list":
        t = Table(title=f"◆ LK · LocalKoder Dynamic Skills ({len(reg.skills)}, 0 startup tokens)", box=box.ROUNDED)
        t.add_column("Skill", style="bold green")
        t.add_column("Source", style="dim")
        t.add_column("Description")
        for key in sorted(reg.skills):
            e = reg.skills[key]
            t.add_row(e.name, e.source, e.description[:78])
        console.print(t)
        return
    if sub == "search":
        q = " ".join(argv[1:]).strip()
        console.print(reg.search(q, top_k=10))
        return
    if sub in ("show", "load"):
        q = " ".join(argv[1:]).strip()
        console.print(reg.load(q, max_chars=4000))
        return
    console.print(f"[red]Unknown skills subcommand '{sub}'. Try: localcoder skills --help[/]")
    sys.exit(2)


def _handle_qwen4_one_command(argv):
    """Zero-config 1-command Qwen4 launcher: `localcoder qwen4 [q2|iq3|q3|stop] [extra flags...]`."""
    q4_dir = Path(os.environ.get("LOCALKODER_QWEN4_DIR") or (Path.home() / ".localkoder" / "qwen4")).expanduser()
    if not (q4_dir / "run_safe.sh").is_file() and (Path.home() / "x" / "qwen4" / "run_safe.sh").is_file():
        q4_dir = Path.home() / "x" / "qwen4"
    run_safe = q4_dir / "run_safe.sh"
    if not run_safe.exists():
        console.print(f"[red]Guarded Qwen4 launcher not found at {run_safe} (set LOCALKODER_QWEN4_DIR)[/]")
        sys.exit(1)
    if argv and argv[0] == "stop":
        subprocess.run([str(run_safe), "stop"])
        return
    qmap = {"q2": "UD-Q2_K_XL", "iq3": "UD-IQ3_XXS", "q3": "UD-Q3_K_XL"}
    quant = None
    rest = list(argv)
    if rest and rest[0].lower() in qmap:
        quant = qmap[rest.pop(0).lower()]
    # Check if already running
    st = subprocess.run([str(run_safe), "status"], capture_output=True, text=True).stdout.strip()
    if not st.startswith("RUNNING") or quant is not None:
        if quant is None:
            # Auto-pick best quant based on live macOS wired RAM!
            wired = 5.5
            try:
                vs = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=2).stdout
                for ln in vs.splitlines():
                    if "Pages wired down" in ln:
                        wired = int(ln.split(":")[1].strip().rstrip(".")) * 16384 / (1024**3)
            except Exception:
                pass
            quant = "UD-IQ3_XXS" if wired <= 4.7 else "UD-Q2_K_XL"
        console.print(f"  [bold cyan]⚡ Auto-starting guarded Qwen4 ({quant})...[/]")
        env = {
            **os.environ,
            "Q": quant, "FIT": "1", "FIT_TARGET": "1024", "CTX": "16384",
            "UBATCH": "256", "THREADS": "6", "LOAD_MODE": "mmap",
            "METAL_MAX_WIRED_MB": "19660", "MAX_WIRED_GIB": "19.8", "MIN_FREE_PCT": "6",
            "EXTRA": '--alias qwen4-35b-a3b --chat-template-kwargs {"reasoning_effort":"low"}',
        }
        p = subprocess.run([str(run_safe), "start"], env=env)
        if p.returncode != 0:
            sys.exit(p.returncode)
    os.environ.setdefault("LOCALCODER_REASONING_EFFORT", "auto")
    # Re-enter main() with zero-friction defaults!
    sys.argv = [sys.argv[0], "--api", "http://127.0.0.1:8897/v1", "-m", "qwen4-35b-a3b", "--compact", *rest]
    main()


def _handle_search_cli(argv):
    from localcoder.engine.catalog import search_hf_models
    from localcoder.opencode_ui import render_hf_search_results

    ap = argparse.ArgumentParser(prog="lk search")
    ap.add_argument("query", nargs="*", help="Search query (e.g. qwen4, medgemma, flux, kokoro, ltx)")
    ap.add_argument("--type", "-t", dest="modality", default="llm", choices=["llm", "image", "voice", "audio", "video"], help="Model modality")
    ap.add_argument("--limit", "-n", type=int, default=12, help="Maximum number of results")
    ns = ap.parse_args(argv)
    q = " ".join(ns.query).strip()
    if not q:
        console.print("  [dim]Usage: lk search [--type llm|image|voice|video] <query>[/]")
        return
    console.print(f"  [dim]Searching HuggingFace ({ns.modality}) for '{q}'...[/]")
    render_hf_search_results(console, f"{q} [{ns.modality}]", search_hf_models(q, modality=ns.modality, limit=ns.limit))


def _handle_best_cli(argv):
    from localcoder.engine.catalog import find_best_online_quants
    from localcoder.opencode_ui import render_best_online_quants

    ap = argparse.ArgumentParser(prog="lk best")
    ap.add_argument("query", nargs="*", help="Model family to match online (e.g. qwen4, medgemma, gemma-4)")
    ap.add_argument("--repos", type=int, default=3, help="Top matching HF repos to survey (default 3)")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--gpu-gb", type=float, default=None)
    ns = ap.parse_args(argv)
    q = " ".join(ns.query).strip()
    if not q:
        console.print("  [dim]Usage: lk best <query>  (e.g. lk best medgemma  or  lk best qwen4)[/]")
        return
    console.print(f"  [dim]Scanning top {ns.repos} HuggingFace GGUF repos for '{q}' & matching best quants for your hardware...[/]")
    render_best_online_quants(console, find_best_online_quants(q, top_repos=ns.repos, ctx=ns.ctx, budget_gb=ns.gpu_gb))


def _handle_quants_cli(argv):
    from localcoder.engine.catalog import survey_hf_quants
    from localcoder.opencode_ui import open_quant_picker, render_quant_survey

    ap = argparse.ArgumentParser(prog="lk quants")
    ap.add_argument("repo", help="HuggingFace GGUF repo id (e.g. unsloth/Qwen4-35B-A3B-GGUF)")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--gpu-gb", type=float, default=None)
    ap.add_argument("--pick", action="store_true", help="Open interactive arrow-key quant & Local/Modal/RunPod picker")
    ns = ap.parse_args(argv)
    if ns.pick:
        choice = open_quant_picker(ns.repo, console=console, ctx=ns.ctx, budget_gb=ns.gpu_gb)
        if choice:
            console.print(f"  [green]✓ Selected:[/] [bold cyan]{choice['id']}[/]")
            console.print(f"  [dim]Run with:[/] [cyan]lk run {choice['model']}:{choice['quant']}[/]" if choice.get("provider") == "local" else f"  [dim]Run with:[/] [cyan]lk -m {choice['id']}[/]")
        return
    console.print(f"  [dim]Fetching quants for {ns.repo}...[/]")
    render_quant_survey(console, survey_hf_quants(ns.repo, ctx=ns.ctx, budget_gb=ns.gpu_gb))


def _handle_compat_cli(argv):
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

    ap = argparse.ArgumentParser(prog="lk compat")
    ap.add_argument(
        "use_case",
        nargs="?",
        default="all",
        choices=["all", "coding", "reasoning", "vision", "medical", "gemma", "fast", "moe", "image", "voice", "audio", "video", "media"],
        help="Filter pre-tested verified models by LLM use-case (incl. medical/gemma) or media modality",
    )
    ap.add_argument("--gpu-gb", type=float, default=None, help="Override detected GPU budget (GiB)")
    ap.add_argument("--limit", "-n", type=int, default=20)
    ap.add_argument("--llmfit", action="store_true", help="Cross-check against installed llmfit DB clamped to real safe Metal budget")
    ns = ap.parse_args(argv)
    if ns.use_case in ("image", "voice", "audio", "video", "media"):
        render_media_compat_table(console, get_media_compatibility(modality=ns.use_case, budget_gb=ns.gpu_gb))
        return
    render_compat_table(
        console,
        get_compatibility_leaderboard(use_case=ns.use_case, budget_gb=ns.gpu_gb, limit=ns.limit),
    )
    if ns.use_case == "all":
        render_media_compat_table(console, get_media_compatibility(modality="media", budget_gb=ns.gpu_gb))
    if ns.llmfit:
        render_llmfit_bridge_table(
            console,
            fetch_llmfit_recommendations(use_case=ns.use_case, limit=min(ns.limit, 12), budget_gb=ns.gpu_gb),
        )


def _handle_remote_cli(argv):
    from rich.table import Table
    from localcoder.engine.catalog import parse_model_spec
    from localcoder.engine.remote_gpu import (
        get_spending_limits,
        list_remote_media_presets,
        modal_connect,
        modal_deploy_llm,
        modal_deploy_media,
        runpod_launch,
        runpod_launch_media,
        save_credential,
        save_spending_limits,
        stop_all_remote,
    )
    from localcoder.opencode_ui import render_stack_and_remote_status

    if not argv or argv[0] in ("status", "ls", "list"):
        render_stack_and_remote_status(console)
        return
    cmd = argv[0].lower()
    if cmd in ("down", "stop", "reap"):
        res = stop_all_remote()
        if not res:
            console.print("  [dim]No active remote pods to terminate.[/]")
        else:
            for r in res:
                console.print(f"  [green]✓[/] {r}")
        return
    if cmd == "login" and len(argv) >= 3:
        prov, key = argv[1].lower(), argv[2]
        p = save_credential(prov, key)
        console.print(f"  [green]✓[/] Saved {prov} credential to {p} (mode 0600).")
        return
    if cmd in ("limits", "caps"):
        max_usd = float(argv[argv.index("--max-usd") + 1]) if "--max-usd" in argv else None
        max_budget = argv[argv.index("--budget") + 1] if "--budget" in argv else None
        cur = save_spending_limits(max_usd=max_usd, max_budget=max_budget) if (max_usd is not None or max_budget) else get_spending_limits()
        console.print(f"  [bold cyan]◆ LK Remote Safety Caps[/]  max spend: [bold green]${cur['max_usd']:.2f}[/]  ·  max time: [bold cyan]{cur['max_budget']}[/]")
        return
    if cmd == "media":
        mod_f = argv[1].lower() if len(argv) >= 2 and not argv[1].startswith("-") else "all"
        tbl = Table(title="◆ LK Remote GPU Media Models (No Local GPU Needed!)", header_style="bold cyan")
        tbl.add_column("Type", style="bold magenta", no_wrap=True)
        tbl.add_column("Preset", style="bold green", no_wrap=True)
        tbl.add_column("VRAM", justify="right", no_wrap=True)
        tbl.add_column("Best Cloud", style="cyan", no_wrap=True)
        tbl.add_column("Notes", style="dim")
        for p in list_remote_media_presets(mod_f):
            tbl.add_row(p["modality"].upper(), p["alias"], f"{p['min_vram_gb']}G+", p["recommended_provider"].title(), p["notes"])
        console.print(tbl)
        console.print(
            "  [dim]Deploy 1-click:[/] [cyan]lk remote image flux2-klein-4b --provider modal[/]  ·  "
            "[cyan]lk remote video ltx-2.3-22b --provider runpod --max-usd 1.00[/]  ·  "
            "[cyan]lk remote voice qwen3-tts --provider modal[/]"
        )
        return
    if cmd in ("image", "video", "voice", "audio"):
        target = argv[1] if len(argv) >= 2 and not argv[1].startswith("-") else ""
        prov = argv[argv.index("--provider") + 1].lower() if "--provider" in argv else "modal"
        budget = argv[argv.index("--budget") + 1] if "--budget" in argv else get_spending_limits()["max_budget"]
        max_usd = float(argv[argv.index("--max-usd") + 1]) if "--max-usd" in argv else get_spending_limits()["max_usd"]
        dry = "--dry-run" in argv
        if prov == "runpod":
            res = runpod_launch_media(target, modality=cmd, budget=budget, max_usd=max_usd, dry_run=dry)
        else:
            res = modal_deploy_media(target, modality=cmd, dry_run=dry)
        out = {k: v for k, v in res.items() if k != "code_preview"}
        console.print(json.dumps(out, indent=2))
        return
    if cmd == "runpod" and len(argv) >= 2:
        spec = parse_model_spec(argv[1], default_provider="runpod")
        budget = argv[argv.index("--budget") + 1] if "--budget" in argv else get_spending_limits()["max_budget"]
        max_usd = float(argv[argv.index("--max-usd") + 1]) if "--max-usd" in argv else get_spending_limits()["max_usd"]
        res = runpod_launch(spec.model, quant=spec.quant or "UD-Q4_K_XL", budget=budget, max_usd=max_usd, dry_run=("--dry-run" in argv))
        console.print(json.dumps(res, indent=2))
        return
    if cmd == "modal" and len(argv) >= 2:
        target = argv[1]
        if target.startswith("http://") or target.startswith("https://"):
            model = argv[argv.index("--model") + 1] if "--model" in argv else "qwen4-35b-a3b"
            modality = argv[argv.index("--modality") + 1] if "--modality" in argv else "llm"
            res = modal_connect(target, model=model, modality=modality)
            console.print(json.dumps(res, indent=2))
            return
        spec = parse_model_spec(target, default_provider="modal")
        gpu = argv[argv.index("--gpu") + 1] if "--gpu" in argv else ""
        ctx = int(argv[argv.index("--ctx") + 1]) if "--ctx" in argv else 32768
        dry = "--dry-run" in argv
        res = modal_deploy_llm(spec.model, quant=spec.quant or "UD-Q4_K_XL", ctx=ctx, gpu=gpu, dry_run=dry)
        out = {k: v for k, v in res.items() if k != "code_preview"}
        console.print(json.dumps(out, indent=2))
        return
    console.print(
        "  [dim]Usage: lk remote status | down | limits [--max-usd 1.00 --budget 1h] | login <provider> <key> |\n"
        "         media [image|video|voice] | image|video|voice <preset> --provider modal|runpod [--max-usd 1.00] |\n"
        "         runpod <repo>[:quant] [--budget 1h --max-usd 1.00] |\n"
        "         modal <repo>[:quant] [--gpu L40S|A100-80GB|H100|T4] [--dry-run] | modal <url> [--modality llm|image|video|audio][/]"
    )


def _handle_serve_cli(argv):
    """Host your Home Mac / GPU PC as an ultra-secure self-hosted AI server (`lk serve`)."""
    from rich.table import Table
    from localcoder.engine.remote_gpu import parse_budget_seconds
    from localcoder.engine.remote_host import read_audit_logs, revoke_server_keys
    from localcoder.web_ui import run_headless_server

    if argv and argv[0].lower() in ("revoke", "rotate", "rotate-key"):
        res = revoke_server_keys()
        console.print(f"  [bold green]✓ {res['message']}[/]")
        console.print(f"  [dim]New key fingerprint:[/] [cyan]{res['new_fingerprint']}[/]")
        console.print(f"  [dim]New API key:[/] [bold white]{res['key']}[/]")
        return

    if argv and argv[0].lower() in ("logs", "audit"):
        lim = int(argv[argv.index("-n") + 1]) if "-n" in argv and argv.index("-n") + 1 < len(argv) else 25
        rows = read_audit_logs(limit=lim)
        if not rows:
            console.print("  [dim]No audit entries yet (~/.localcoder/server_audit.jsonl).[/]")
            return
        tbl = Table(title="◆ LK Server Audit Log (chmod 0600)", header_style="bold cyan")
        tbl.add_column("UTC Time", style="dim", no_wrap=True)
        tbl.add_column("Client IP", style="white", no_wrap=True)
        tbl.add_column("Key FP", style="cyan", no_wrap=True)
        tbl.add_column("Scope", style="magenta", no_wrap=True)
        tbl.add_column("Request", style="white")
        tbl.add_column("Status", justify="right", no_wrap=True)
        tbl.add_column("ms", justify="right", style="dim", no_wrap=True)
        for r in rows:
            st = int(r.get("status") or 0)
            sc = "green" if 200 <= st < 300 else ("yellow" if st in (401, 403) else "red")
            tbl.add_row(
                str(r.get("ts") or ""),
                str(r.get("ip") or ""),
                str(r.get("key_fp") or ""),
                str(r.get("scope") or ""),
                f"{r.get('method', '')} {r.get('path', '')}",
                f"[{sc}]{st}[/]",
                str(r.get("ms") or 0),
            )
        console.print(tbl)
        return

    ap = argparse.ArgumentParser(
        prog="lk serve",
        description="Host your Home Mac / GPU PC as an ultra-secure self-hosted compute or managed agent server.",
    )
    ap.add_argument("--managed", action="store_true", help="Enable sandboxed Managed Agent mode (default is safe zero-file-access compute mode)")
    ap.add_argument("--workspace", default="", help="With --managed: dedicated sandbox workspace directory (refuses ~ or /)")
    ap.add_argument("--lan", action="store_true", help="Bind 0.0.0.0 on LAN / WireGuard / Headscale (skip Cloudflare tunnel)")
    ap.add_argument("--no-tunnel", action="store_true", help="Disable Cloudflare Quick Tunnel (use --lan or --public-url)")
    ap.add_argument("--tunnel", default="cloudflare", choices=["cloudflare", "tailscale", "auto", "none"], help="Tunnel provider (default cloudflare)")
    ap.add_argument("--public-url", default="", help="Explicit public URL when behind Headscale / WireGuard / Caddy / frp / Named Tunnel")
    ap.add_argument("--port", type=int, default=None, help="Bind port (auto-picks a free port if omitted)")
    ap.add_argument("--rotate-key", action="store_true", help="Rotate and revoke previous API key before starting")
    ap.add_argument("--ttl", default="", help="Optional key expiry duration (e.g. 8h, 24h)")
    ap.add_argument("--rpm", type=int, default=60, help="Max requests/min per client IP (default 60)")
    ap.add_argument("--no-media", action="store_true", help="Disable remote /v1/media/generate endpoint")
    ap.add_argument("--no-voice", action="store_true", help="Disable remote /v1/audio/* endpoints")
    ap.add_argument("--sandbox", default="offline", choices=["offline", "workspace"], help="With --managed: Seatbelt sandbox mode (default offline)")
    ap.add_argument("--keep-models", action="store_true", help="Keep local LLM loaded after exiting")
    ns = ap.parse_args(argv)

    tunnel_val = "" if (ns.no_tunnel or ns.lan or ns.tunnel == "none" or ns.public_url) else ns.tunnel
    ttl_s = parse_budget_seconds(ns.ttl) if ns.ttl else 0
    ws = Path(ns.workspace).expanduser().resolve() if ns.workspace else Path.cwd()
    run_headless_server(
        cwd=ws,
        mode="managed" if ns.managed else "compute",
        lan=bool(ns.lan),
        tunnel=tunnel_val,
        public_url=ns.public_url,
        port=ns.port,
        rotate_key=bool(ns.rotate_key),
        ttl_s=ttl_s,
        rpm_limit=ns.rpm,
        allow_media=not ns.no_media,
        allow_voice=not ns.no_voice,
        sandbox=ns.sandbox,
        cleanup_on_exit=not ns.keep_models,
    )


def _handle_connect_cli(argv):
    """Connect this Windows/Linux/Mac PC to your Home LocalKoder Server (`lk connect`)."""
    from localcoder.engine.remote_host import (
        connect_remote_host,
        disconnect_remote_host,
        get_connected_remote_host,
        ping_remote_host,
    )

    if not argv or argv[0].lower() in ("status", "ping"):
        saved = get_connected_remote_host()
        if not saved.get("url"):
            console.print("  [dim]Not connected to any Home Server.[/]")
            console.print("  [dim]On Home Mac:[/] [cyan]lk serve[/]   [dim]On this PC:[/] [cyan]lk connect <url> --key <lk_sk_...>[/]")
            return
        res = ping_remote_host()
        if res.get("ok"):
            console.print(
                f"  [bold green]● Home Server Connected[/]  [bold white]{res['chip']}[/] "
                f"([cyan]{res['active_model']}[/] · {res['rtt_ms']} ms · mode:{res['mode']})"
            )
            console.print(
                f"  [dim]Endpoint:[/] {res['url']}  ·  "
                f"[dim]GPU wired:[/] {res['wired_gb']}G/{res['gpu_budget_gb']}G  ·  "
                f"[dim]Media:[/] {'ready' if res['media_ready'] else 'off'}"
            )
        else:
            console.print(f"  [red]✕ {res.get('error')}[/]")
        return

    if argv[0].lower() in ("off", "disconnect", "down", "remove"):
        res = disconnect_remote_host()
        console.print(f"  [green]✓ {res['message']}[/]")
        return

    ap = argparse.ArgumentParser(
        prog="lk connect",
        description="Pair this PC with your Home LocalKoder Server (zero local GPU needed).",
    )
    ap.add_argument("url", help="Home Server URL (e.g. https://xxxx.trycloudflare.com or http://192.168.1.42:8789)")
    ap.add_argument("--key", "-k", required=True, help="Home Server API key (lk_sk_...)")
    ap.add_argument("--managed", action="store_true", help="Route to Home Mac's sandboxed managed agent (default: local tools + Home Mac GPU)")
    ap.add_argument("--cf-id", default="", help="Optional Cloudflare Access CF-Access-Client-Id")
    ap.add_argument("--cf-secret", default="", help="Optional Cloudflare Access CF-Access-Client-Secret")
    ap.add_argument("--web", action="store_true", help="Open Web Studio immediately after connecting")
    ns = ap.parse_args(argv)

    console.print(f"  [dim]Verifying encrypted connection to {ns.url}...[/]")
    res = connect_remote_host(
        ns.url,
        ns.key,
        managed=bool(ns.managed),
        cf_id=ns.cf_id,
        cf_secret=ns.cf_secret,
    )
    if not res.get("ok"):
        console.print(f"  [bold red]✕ Connection failed:[/] {res.get('error')}")
        return
    console.print(f"  [bold green]✓ {res['message']}[/]")
    console.print(f"  [dim]Saved API key strictly chmod 0600 · LLM + Image + Video + Voice wired to Home Server.[/]")
    console.print(f"  [dim]Run[/] [cyan]lk[/] [dim]or[/] [cyan]lk web[/] [dim]or[/] [cyan]lk app[/] [dim]— zero local GPU required![/]")
    if ns.web:
        from localcoder.web_ui import run_web_ui

        run_web_ui(cwd=Path.cwd(), api_base=res["api_base"], model=res["model"], api_key=ns.key, open_browser=True)


def _handle_run_cli(argv):
    """One-shot download + start optimal local server (auto free port, Q4_K_M+ default) + enter LK TUI or WebChat."""
    import shlex as _shlex
    import time as _t_wait
    import urllib.request as _ur
    from rich.table import Table
    from localcoder.engine.catalog import PRETESTED_MODELS, RUN_MODEL_ALIASES, discover_live_local_models, resolve_run_target
    from localcoder.engine.stack import set_modality_endpoint

    ap = argparse.ArgumentParser(prog="lk run")
    ap.add_argument("target", nargs="?", default="", help="Alias (gemma4-26b, medgemma2-26b, glm4.7, qwen4...) or HF repo[:quant]")
    ap.add_argument("--quant", "-q", default=None, help="Explicit quant override (e.g. Q4_K_M, UD-Q4_K_XL, Q8_0)")
    ap.add_argument("--min-quant", default="Q4_K_M", help="Minimum preferred quant floor when auto-picking (default Q4_K_M)")
    ap.add_argument("--ctx", type=int, default=32768, help="Context length (default 32768)")
    ap.add_argument("--web", action="store_true", help="Open LK WebChat multimodal GUI straight onto this model")
    ap.add_argument("--app", action="store_true", help="With --web: open chromeless desktop app window")
    ap.add_argument("--yolo", action="store_true", help="Auto-approve tools in WebChat / TUI")
    ap.add_argument("--sandbox", default="workspace", choices=["workspace", "offline", "off"])
    ap.add_argument("--dry-run", action="store_true", help="Print resolved quant, fit & launch command without downloading/starting")
    ap.add_argument("--force-local", action="store_true", help="Run locally even if quant exceeds safe GPU budget")
    ap.add_argument("--list", "-l", action="store_true", help="List all one-shot Q4+ model aliases")
    ap.add_argument("--modal", action="store_true", help="Deploy & run this model on Modal Serverless GPU (zero idle cost)")
    ap.add_argument("--gpu", default="", help="With --modal: GPU type override (T4, L4, L40S, A100-80GB, H100)")
    ap.add_argument("--serve", action="store_true", help="Expose this model via secure Home GPU Server (`lk serve`)")
    ap.add_argument("--lan", action="store_true", help="With --serve: bind LAN 0.0.0.0 (no Cloudflare tunnel)")
    ap.add_argument("--no-tunnel", action="store_true", help="With --serve: skip Cloudflare tunnel (use --lan or reverse proxy)")
    ap.add_argument("--keep-models", action="store_true", help="Keep local model server loaded after exiting lk")
    ns = ap.parse_args(argv)

    if ns.list or not ns.target:
        tbl = Table(title="◆ LK (LocalKoder) One-Shot Model Aliases (Q4_K_M+ Ready)", header_style="bold cyan")
        tbl.add_column("Alias", style="bold green", no_wrap=True)
        tbl.add_column("Default Quant", style="cyan", no_wrap=True)
        tbl.add_column("HuggingFace Repo", style="white")
        shown_repos = set()
        for alias, (repo, q) in RUN_MODEL_ALIASES.items():
            if repo in shown_repos:
                continue
            shown_repos.add(repo)
            tbl.add_row(alias, q, repo)
        console.print(tbl)
        console.print(
            "  [dim]One-shot terminal:[/] [cyan]lk run gemma4-26b[/]  ·  [cyan]lk run glm4.7[/]  ·  [cyan]lk run medgemma2-26b[/]\n"
            "  [dim]One-shot WebChat: [/] [cyan]lk run medgemma2-26b --web[/]  ·  [cyan]lk run gemma4-12b --web --app[/]"
        )
        return

    console.print(f"  [dim]Resolving '{ns.target}' (min-quant {ns.min_quant}, ctx {ns.ctx})...[/]")
    plan = resolve_run_target(ns.target, quant_override=ns.quant, min_quant=ns.min_quant, ctx=ns.ctx, allow_network=True)
    if not plan.get("ok"):
        console.print(f"  [red]{plan.get('error')}[/]")
        return

    fit = plan.get("fit") or {}
    sz_s = f"{fit.get('size_gb', '?')}G" if fit.get("size_gb") else ""
    tps_s = f" · ~{fit.get('est_tps')} tok/s" if fit.get("est_tps") else ""
    console.print(
        f"\n  [bold cyan]◆ LK LocalKoder One-Shot[/]  [bold white]{plan['repo_id']}:{plan['quant']}[/] "
        f"[dim]({sz_s}{tps_s} · {plan['verdict'].upper()} · runtime:{plan['runtime']})[/]"
    )
    console.print(f"  [dim]Command:[/] [cyan]{plan['cmd']}[/]")
    for n in plan.get("notes") or []:
        console.print(f"    [dim]• {n}[/]")

    if ns.modal:
        from localcoder.engine.remote_gpu import modal_deploy_llm

        vram_need = int(round(float((plan.get("fit") or {}).get("total_gb") or 24) * 1.2))
        console.print(f"  [cyan]Deploying {plan['repo_id']}:{plan['quant']} on Modal Serverless GPU (zero idle cost)...[/]")
        mres = modal_deploy_llm(
            plan["repo_id"],
            quant=plan["quant"],
            ctx=ns.ctx,
            min_vram_gb=vram_need,
            gpu=ns.gpu,
            dry_run=ns.dry_run,
        )
        if not mres.get("ok"):
            console.print(f"  [red]{mres.get('error')}[/]")
            if mres.get("deploy_cmd"):
                console.print(f"  [dim]Manual deploy:[/] [cyan]{mres['deploy_cmd']}[/]")
            return
        if ns.dry_run:
            console.print(json.dumps({k: v for k, v in mres.items() if k != "code_preview"}, indent=2))
            return
        api_base = mres["api_base"]
        model_id = mres["model"]
        console.print(f"  [green]✓ Modal Serverless Ready ({mres['gpu']}):[/] [bold white]{api_base}[/]")
    elif ns.dry_run:
        console.print(json.dumps({k: v for k, v in plan.items() if k != "fit"}, indent=2))
        return

    if not ns.modal and plan["verdict"] == "over" and not ns.force_local:
        console.print(
            f"\n  [yellow]⚠ {plan['repo_id']}:{plan['quant']} exceeds your local safe GPU budget.[/]\n"
            f"  [cyan]Run remotely instead:[/] lk run {ns.target} --modal  ·  "
            f"lk remote runpod {plan['repo_id']}:{plan['quant']} --budget 1h\n"
            f"  [dim]Or pass --force-local if you explicitly want heavy mmap/offload.[/]"
        )
        return

    # 1. Reuse if already running locally (skipped when already deployed on Modal)!
    if not ns.modal:
        api_base = ""
        model_id = plan["repo_id"]
        for lv in discover_live_local_models(timeout=0.6):
            if plan["repo_id"].split("/")[-1].lower().replace("-gguf", "") in lv["model"].lower():
                api_base = lv["api_base"]
                model_id = lv["model"]
                console.print(f"  [green]✓ Already live at {api_base} ({model_id})[/]")
                break

    # 2. Otherwise evict any old local model (free GPU VRAM!), then download & launch directly!
    if not api_base:
        from localcoder.engine.hardware import evict_local_models, pick_free_port, probe_active_download_bytes

        req_bin = "mlx_lm.server" if plan["runtime"] == "mlx" else "llama-server"
        if not shutil.which(req_bin):
            hint = "pip install mlx-lm" if req_bin == "mlx_lm.server" else "brew install llama.cpp"
            console.print(f"  [red]'{req_bin}' not found on PATH.[/] Install with: [cyan]{hint}[/]")
            return
        if not getattr(ns, "keep_existing", False):
            ev = evict_local_models(wait=True, timeout_s=6.0)
            if ev.get("stopped") or ev.get("ollama_unloaded"):
                console.print(f"  [green]✓ {ev['message']}[/]")
                new_port = pick_free_port()
                if new_port != plan["port"]:
                    plan["cmd"] = re.sub(rf"--port\s+{plan['port']}\b", f"--port {new_port}", plan["cmd"])
                    plan["port"] = new_port
                    plan["api_base"] = f"http://127.0.0.1:{new_port}/v1"
        log_dir = Path.home() / ".localcoder" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"lk_server_{plan['port']}.log"
        console.print(f"  [cyan]Downloading (if not cached) & starting {req_bin} on port :{plan['port']}...[/]")
        console.print(f"  [dim]Live log: {log_path}  (Ctrl+C to cancel)[/]")
        log_f = open(log_path, "wb")
        proc = subprocess.Popen(
            _shlex.split(plan["cmd"]),
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        health_urls = [f"http://127.0.0.1:{plan['port']}/health", f"http://127.0.0.1:{plan['port']}/v1/models"]
        ready = False
        exp_gb = float(plan.get("size_gb") or 0.0)
        prev_dl = 0
        try:
            for tick in range(1800):  # up to 30 min for first-time HF download
                if proc.poll() is not None:
                    console.print(f"  [red]{req_bin} exited early (code {proc.returncode}). Check {log_path}[/]")
                    return
                for hu in health_urls:
                    try:
                        with _ur.urlopen(hu, timeout=1.5) as hr:
                            if hr.status == 200:
                                ready = True
                                break
                    except Exception:
                        pass
                if ready:
                    break
                if tick > 0 and tick % 5 == 0:
                    dl_b = probe_active_download_bytes(plan["repo_id"])
                    if dl_b > 0:
                        dl_gb = dl_b / (1024**3)
                        mbps = max(0.0, (dl_b - prev_dl) / (1024 * 1024) / 5.0) if prev_dl > 0 else 0.0
                        prev_dl = dl_b
                        pct_s = f" ({min(99, int(round(dl_gb / exp_gb * 100)))}% of {exp_gb:.1f} GB)" if exp_gb > 0.05 else ""
                        spd_s = f" · {mbps:.1f} MB/s" if mbps >= 0.2 else ""
                        console.print(f"  [cyan]Downloading {plan['quant']}:[/] {dl_gb:.2f} GB{pct_s}{spd_s} ({tick}s)")
                    elif tick % 15 == 0:
                        console.print(f"  [dim]Loading layers onto GPU on :{plan['port']} ({tick}s)... tail -f {log_path}[/]")
                _t_wait.sleep(1.0)
        except KeyboardInterrupt:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
            ev = evict_local_models(wait=True, timeout_s=3.0)
            console.print(f"\n  [yellow]Cancelled startup · {ev.get('message')}[/]")
            return
        if not ready:
            console.print(f"  [red]Timed out waiting for server on :{plan['port']}. Check {log_path}[/]")
            return
        api_base = plan["api_base"]
        console.print(f"  [green]✓ Ready at {api_base}[/]")
        set_modality_endpoint("llm", "local", api_base, model=model_id, ctx=ns.ctx)

    cleanup = not bool(getattr(ns, "keep_models", False))
    # 3. Expose via hardened Home GPU Server (`lk run qwen4 --serve`)
    if getattr(ns, "serve", False):
        from localcoder.web_ui import run_headless_server

        run_headless_server(
            cwd=Path.cwd(),
            mode="compute",
            lan=bool(getattr(ns, "lan", False)),
            tunnel="" if (getattr(ns, "no_tunnel", False) or getattr(ns, "lan", False)) else "cloudflare",
            api_base=api_base,
            model=model_id,
            cleanup_on_exit=cleanup,
        )
        return

    # 4. Drop straight into LK Web Studio OR LK Textual full-screen TUI!
    if ns.web:
        from localcoder.web_ui import run_web_ui

        run_web_ui(
            cwd=Path.cwd(),
            api_base=api_base,
            model=model_id,
            open_browser=True,
            app_mode=ns.app,
            perm_mode="yolo" if ns.yolo else "auto",
            sandbox=ns.sandbox,
            cleanup_on_exit=cleanup,
        )
        return

    if sys.stdin.isatty() and sys.stdout.isatty():
        from localcoder.lk_tui import run_lk_app

        res = run_lk_app(
            cwd=Path.cwd(),
            api_base=api_base,
            model=model_id,
            sandbox=ns.sandbox,
            cleanup_on_exit=cleanup,
        )
        if isinstance(res, dict) and res.get("action") == "web":
            from localcoder.web_ui import run_web_ui

            run_web_ui(
                cwd=Path.cwd(),
                api_base=res.get("api_base") or api_base,
                model=res.get("model") or model_id,
                api_key=res.get("api_key") or "",
                open_browser=True,
                perm_mode="yolo" if ns.yolo else "auto",
                sandbox=ns.sandbox,
                cleanup_on_exit=cleanup,
            )
        return

    from localcoder.agent import run_agent

    os.environ["GEMMA_API_BASE"] = api_base
    os.environ["GEMMA_MODEL"] = model_id
    fake_args = argparse.Namespace(
        prompt=None, cont=False, model=model_id, arabic=False, french=False,
        yolo=ns.yolo, bypass=ns.yolo, ask=False, api=api_base, api_key=None,
        unrestricted=False, compact=False, no_skills=False, no_mcp=False, system=None,
    )
    run_agent(api_base, model_id, fake_args)


def _handle_web_cli(argv):
    from localcoder.engine.catalog import parse_model_spec
    from localcoder.engine.remote_gpu import get_credential
    from localcoder.web_ui import run_web_ui

    ap = argparse.ArgumentParser(prog="lk web")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (127.0.0.1 local only; 0.0.0.0 enables token auth)")
    ap.add_argument("--port", type=int, default=None, help="Port (auto-picks free port if omitted)")
    ap.add_argument("-m", "--model", default=None, help="Model or provider/model (e.g. openrouter/anthropic/claude-sonnet-4)")
    ap.add_argument("--api", default=None, help="Explicit OpenAI-compatible API base URL")
    ap.add_argument("--app", action="store_true", help="Open as a chromeless low-RAM desktop app window")
    ap.add_argument("--no-open", action="store_true", help="Do not auto-open browser")
    ap.add_argument("--yolo", action="store_true", help="Auto-approve all agent tools")
    ap.add_argument("--ask", action="store_true", help="Ask approval before every mutating/shell tool")
    ap.add_argument("--sandbox", default="workspace", choices=["workspace", "offline", "off"], help="Shell sandbox (macOS Seatbelt)")
    ap.add_argument("--resume", default="", help="Resume a saved session id")
    ap.add_argument("--keep-models", action="store_true", help="Keep local model servers running after stopping WebChat")
    ap.add_argument(
        "--tunnel",
        nargs="?",
        const="auto",
        default="",
        help="Expose LocalKoder securely over HTTPS for phone/remote access (auto|cloudflare|tailscale)",
    )
    ns = ap.parse_args(argv)
    api_base = ns.api or ""
    model = ns.model or ""
    api_key = ""
    if model and "/" in model and not api_base:
        sp = parse_model_spec(model)
        if sp.api_base:
            api_base = sp.api_base
            model = sp.model
            k = get_credential(sp.provider)
            if isinstance(k, str):
                api_key = k
    perm_mode = "yolo" if ns.yolo else ("ask" if ns.ask else "auto")
    run_web_ui(
        cwd=Path.cwd(),
        host=ns.host,
        port=ns.port,
        api_base=api_base,
        model=model,
        api_key=api_key,
        open_browser=not ns.no_open,
        app_mode=ns.app,
        perm_mode=perm_mode,
        sandbox=ns.sandbox,
        resume_session=ns.resume,
        cleanup_on_exit=not bool(ns.keep_models),
        tunnel=ns.tunnel or "",
    )


def _handle_memory_cli(argv):
    from localcoder.engine.harness import MemoryStore

    ms = MemoryStore(Path.cwd())
    if not argv or argv[0] in ("show", "list"):
        data = ms.read_all()
        for k in ("user", "global", "project"):
            console.print(f"\n  [bold cyan]── {k.upper()} MEMORY ──[/]")
            console.print(data[k] or "  [dim](empty)[/]")
        return
    sub = argv[0].lower()
    if sub in ("add", "save") and len(argv) >= 2:
        scope = "project"
        rest = argv[1:]
        if "--scope" in rest:
            i = rest.index("--scope")
            if i + 1 < len(rest):
                scope = rest[i + 1]
                rest = rest[:i] + rest[i + 2:]
        res = ms.save_fact(" ".join(rest), scope=scope)
        console.print(f"  [green]✓[/] Saved to {res.get('path')}")
        return
    if sub == "search" and len(argv) >= 2:
        hits = ms.search(" ".join(argv[1:]))
        for h in hits:
            console.print(f"  [cyan][{h['scope']}][/] {h['entry']}")
        if not hits:
            console.print("  [dim]No matching memory entries.[/]")
        return
    console.print("  [dim]Usage: lk memory show | add \"<fact>\" [--scope project|user|global] | search <query>[/]")


def _handle_fallback_cli(argv):
    from localcoder.engine.harness import FallbackStore

    fs = FallbackStore()
    if not argv or argv[0] in ("list", "show"):
        chain = fs.load()
        if not chain:
            console.print("  [dim]No fallback chain set. Add one: lk fallback add openrouter/anthropic/claude-sonnet-4[/]")
            return
        console.print("  [bold cyan]Fallback Chain:[/]")
        for i, c in enumerate(chain, 1):
            console.print(f"    {i}. [white]{c['spec']}[/] [dim]({c['provider']})[/]")
        return
    if argv[0] == "add" and len(argv) >= 2:
        chain = fs.add(argv[1])
        console.print(f"  [green]✓[/] Added fallback ({len(chain)} total).")
        return
    if argv[0] == "clear":
        fs.clear()
        console.print("  [green]✓[/] Cleared fallback chain.")
        return
    console.print("  [dim]Usage: lk fallback list | add <provider/model> | clear[/]")


def _handle_cron_cli(argv):
    from localcoder.engine.harness import CronStore

    cs = CronStore()
    if not argv or argv[0] in ("list", "ls"):
        status = "[red]PAUSED[/]" if cs.is_paused() else "[green]ACTIVE[/]"
        console.print(f"  [bold cyan]LK Cron Scheduler:[/] {status}")
        jobs = cs.list_jobs()
        if not jobs:
            console.print("  [dim]No scheduled tasks. Add one: lk cron add \"0 9 * * *\" \"summarize git status\"[/]")
            return
        for j in jobs:
            console.print(f"    • [cyan]{j['id']}[/]  [yellow]{j['schedule']}[/]  {j['prompt']}  [dim]({j['cwd']})[/]")
        return
    sub = argv[0].lower()
    if sub == "add" and len(argv) >= 3:
        job = cs.add(argv[1], " ".join(argv[2:]))
        console.print(f"  [green]✓[/] Scheduled {job['id']}: `{job['schedule']}` → {job['prompt']}")
        return
    if sub in ("remove", "rm", "del") and len(argv) >= 2:
        ok = cs.remove(argv[1])
        console.print("  [green]✓[/] Removed." if ok else f"  [red]Unknown job: {argv[1]}[/]")
        return
    if sub == "pause":
        cs.pause()
        console.print("  [yellow]⏸ Emergency pause enabled (cron/background dispatch halted).[/]")
        return
    if sub == "resume":
        cs.resume()
        console.print("  [green]▶ Scheduler resumed.[/]")
        return
    console.print("  [dim]Usage: lk cron list | add \"<cron>\" \"<prompt>\" | remove <id> | pause | resume[/]")


def _handle_undo_cli(argv):
    from localcoder.engine.harness import CheckpointManager

    cm = CheckpointManager(Path.cwd())
    if argv and argv[0] in ("list", "ls"):
        for c in cm.list_checkpoints():
            console.print(f"  [cyan]{c['id']}[/]  {c['path']}  [dim]({c['tool']})[/]")
        return
    res = cm.revert(argv[0] if argv else None)
    if res.get("ok"):
        console.print(f"  [green]✓[/] {res['action']}")
    else:
        console.print(f"  [yellow]{res.get('error')}[/]")


def _handle_stack_cli():
    from localcoder.opencode_ui import render_stack_and_remote_status

    render_stack_and_remote_status(console)


def _handle_monitor_cli(argv):
    from localcoder.engine.monitor import run_live_monitor

    ap = argparse.ArgumentParser(prog="lk monitor")
    ap.add_argument("--once", action="store_true", help="Print a single live telemetry snapshot and exit")
    ap.add_argument("--interval", type=float, default=0.9, help="Refresh interval in seconds (default 0.9)")
    ns = ap.parse_args(argv)
    run_live_monitor(console=console, interval=ns.interval, once=ns.once)


def _handle_bench_cli(argv):
    from localcoder.engine.monitor import run_live_bench

    ap = argparse.ArgumentParser(prog="lk bench")
    ap.add_argument("--api", default=None, help="OpenAI-compatible endpoint URL (auto-detects local server by default)")
    ap.add_argument("-m", "--model", default=None, help="Model id")
    ap.add_argument("--tokens", type=int, default=64, help="Tokens to generate for speed/TTFT calibration")
    ns = ap.parse_args(argv)
    console.print("  [dim]Running live TTFT + bandwidth roofline micro-benchmark...[/]")
    res = run_live_bench(api_base=ns.api, model=ns.model, max_tokens=ns.tokens)
    if not res.get("ok"):
        console.print(f"  [yellow]{res.get('error')}[/]")
        return
    arch = "MoE" if res.get("is_moe") else "Dense"
    console.print(
        f"  [green]✓ {res['model']}[/] ({arch})  ·  "
        f"[bold cyan]{res['measured_tps']} tok/s[/]  ·  TTFT [yellow]{res['ttft_ms']}ms[/]  ·  "
        f"Roofline efficiency [bold]{res['roofline_eff_pct']}%[/] ({int(res['bandwidth_gbps'])} GB/s)\n"
        f"  [dim]Saved {arch} calibration factor ×{res['calibration'].get('factor', 1.0)} ({res['calibration'].get('samples', 1)} sample(s)).[/]"
    )


def _handle_trending_cli(argv):
    from rich.table import Table
    from localcoder.engine.catalog import fetch_hf_trending_models

    ap = argparse.ArgumentParser(prog="lk trending")
    ap.add_argument("--sort", "-s", default="trending", choices=["trending", "likes", "downloads"], help="Sort order (default trending)")
    ap.add_argument("--type", "-t", dest="modality", default="llm", choices=["llm", "image", "video", "voice"], help="Modality (default llm)")
    ap.add_argument("--limit", "-n", type=int, default=16, help="Max models (default 16)")
    ns = ap.parse_args(argv)
    rows = fetch_hf_trending_models(sort=ns.sort, modality=ns.modality, limit=ns.limit)
    if rows and "error" in rows[0]:
        console.print(f"  [red]HF Trending error: {rows[0]['error']}[/]")
        return
    tbl = Table(title=f"◆ LK HuggingFace Scorecard ({ns.sort.title()} · {ns.modality.upper()})", header_style="bold cyan")
    tbl.add_column("#", justify="right", style="dim", no_wrap=True)
    tbl.add_column("Repository", style="bold white")
    tbl.add_column("Downloads", justify="right", style="cyan", no_wrap=True)
    tbl.add_column("Likes", justify="right", style="yellow", no_wrap=True)
    tbl.add_column("Arch", style="green", no_wrap=True)
    for i, r in enumerate(rows, 1):
        arch = "MoE" if r.get("is_moe") else (f"{r['total_params_b']:g}B" if r.get("total_params_b") else "GGUF/Media")
        tbl.add_row(str(i), r["repo_id"], f"{r['downloads']:,}", f"*{r['likes']:,}", arch)
    console.print(tbl)
    console.print("  [dim]Inspect quants & fit:[/] [cyan]lk quants <repo_id>[/]  ·  [dim]One-shot run:[/] [cyan]lk run <repo_id>[/]")


def _handle_stop_cli():
    from localcoder.web_ui import stop_local_model_servers

    res = stop_local_model_servers()
    console.print(f"  [green]■[/] {res['message']}")


def _handle_plugin_cli(argv):
    """Install or inspect the universal LocalMediaGen + WordPress + Voice plugin (Antigravity, Claude Desktop/CLI, Codex)."""
    from localcoder.engine.preview import get_plugins_status, install_plugin_target

    sub = (argv[0] if argv else "status").lower()
    target = (argv[1] if len(argv) > 1 else "all").lower()

    if sub == "status":
        st = get_plugins_status()
        console.print("[bold cyan]◆ LocalKoder Universal Plugin Status (MCP + Skills)[/]")
        console.print(f"  Source bundle : [dim]{st['source']}[/]")
        console.print(f"  LK binary     : [dim]{st['lk_bin']}[/]")
        for _, info in st["targets"].items():
            mark = "[green]● installed[/]" if info["installed"] else "[dim]○ not installed[/]"
            console.print(f"  {info['label']:30s}: {mark}  [dim]({info['path']})[/]")
        console.print("  Install with  : [bold]lk plugin install \\[antigravity|codex|claude-desktop|claude|cursor|opencode|all][/]")
        return

    if sub == "install":
        res = install_plugin_target(target)
        if not res.get("ok"):
            console.print(f"[red]Plugin install failed:[/] {res.get('error')}")
            sys.exit(1)
        for line in res.get("installed") or []:
            console.print(f"  [green]✓[/] {line}")
        for note in res.get("notes") or []:
            console.print(f"  [cyan]→[/] {note}")
        return

    console.print("Usage: lk plugin status | lk plugin install [antigravity|codex|claude-desktop|claude|cursor|opencode|all]")


def _handle_timings_cli():
    """Print calibrated on-device execution timings & ETA profile."""
    from localcoder.engine.timings import format_duration_human, get_device_timing_profile

    prof = get_device_timing_profile()
    console.print(f"[bold cyan]◆ On-Device Execution Profile[/] — [bold]{prof['device']}[/]")
    timings = prof.get("timings") or {}
    if not timings:
        console.print("  [dim]No measured runs yet — hardware/quant physics priors are active until your first run.[/]")
        return
    t = Table(box=box.ROUNDED)
    t.add_column("Category", style="cyan")
    t.add_column("Operation / Model")
    t.add_column("EMA", justify="right", style="bold green")
    t.add_column("Last", justify="right")
    t.add_column("Samples", justify="right")
    t.add_column("Peak GPU", justify="right")
    for cat, items in sorted(timings.items()):
        if not isinstance(items, dict):
            continue
        for k, rec in sorted(items.items()):
            if not isinstance(rec, dict):
                continue
            gpu_s = f"{rec.get('avg_gpu_gb', 0):.1f}G" if rec.get("avg_gpu_gb") else "—"
            t.add_row(
                cat,
                k,
                format_duration_human(rec.get("ema_s", 0)),
                format_duration_human(rec.get("last_s", 0)),
                str(rec.get("count", 0)),
                gpu_s,
            )
    console.print(t)


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("-V", "--version"):
        from localcoder import __version__

        print(f"LK (LocalKoder) {__version__}")
        return
    if len(sys.argv) > 1 and sys.argv[1] == "mcp":
        _handle_mcp_cli(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "plugin":
        _handle_plugin_cli(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "timings":
        _handle_timings_cli()
        return
    if len(sys.argv) > 1 and sys.argv[1] == "skills":
        _handle_skills_cli(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "search":
        _handle_search_cli(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] in ("trending", "top"):
        _handle_trending_cli(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] in ("stop", "unload"):
        _handle_stop_cli()
        return
    if len(sys.argv) > 1 and sys.argv[1] == "best":
        _handle_best_cli(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "quants":
        _handle_quants_cli(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "remote":
        _handle_remote_cli(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "compat":
        _handle_compat_cli(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "monitor":
        _handle_monitor_cli(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "bench":
        _handle_bench_cli(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] in ("serve", "server"):
        _handle_serve_cli(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] in ("connect", "client"):
        _handle_connect_cli(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        _handle_run_cli(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "web":
        _handle_web_cli(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "app":
        from localcoder.desktop_app import handle_app_cli
        raise SystemExit(handle_app_cli(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "memory":
        _handle_memory_cli(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "fallback":
        _handle_fallback_cli(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "cron":
        _handle_cron_cli(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "undo":
        _handle_undo_cli(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "pause":
        _handle_cron_cli(["pause"])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "resume":
        _handle_cron_cli(["resume"])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "stack":
        _handle_stack_cli()
        return
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        from localcoder.eval_suite import run_eval_cli
        run_eval_cli(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "qwen4":
        _handle_qwen4_one_command(sys.argv[2:])
        return

    parser = argparse.ArgumentParser(
        description="◆ LK (LocalKoder) — Standalone local + remote GPU AI coding & multimodal studio",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  lk / localkoder                                    full-screen Textual Studio TUI (fixed-bottom chat + Ctrl+P Studio)
  lk run qwen4 --serve                               boot Qwen4 on Home Mac + expose secure zero-file-access GPU server
  lk serve [--lan | --managed --workspace ./box]     host Home Mac as private GPU compute (or sandboxed Managed Agent)
  lk connect https://... --key lk_sk_...             pair Windows PC / thin laptop to your Home Mac ($0/mo compute!)
  lk run gemma4-26b [--web]                          one-shot download & run Gemma 4 QAT 4-bit (TUI or Web Studio)
  lk run medgemma2-26b --web                         one-shot MedGemma 2 Q4_K_XL + Multimodal Scanner Web Studio
  lk run glm4.7 [--web]                              one-shot GLM-4.7-Flash Q4_K_XL coding model
  lk web [--app] [--yolo] [--sandbox offline]        ~25MB multimodal Web Studio + OpenAI /v1 gateway + Remote Media
  lk app [folder] [--install-cli]                    native macOS/desktop app window (pywebview WKWebView, dynamic free port)
  lk remote media                                    list Remote GPU Image, Video & Voice presets (No local GPU needed!)
  lk remote image flux2-klein-4b --provider modal    deploy scale-to-zero Modal image generator ($30/mo free credits)
  lk remote video ltx-2.3-22b --provider runpod --max-usd 1.00 --budget 1h
  lk remote voice qwen3-tts --provider modal         generate zero-idle Modal serverless voice/TTS worker
  lk remote limits --max-usd 1.00 --budget 1h        set global remote dollar spending cap & time limit
  lk best medgemma                                   auto-match #1 best online HF quant for your Mac + Modal/RunPod
  lk monitor [--once]                                live GPU / bandwidth / MoE / swap / process monitor
  lk bench                                           live TTFT & tok/s calibration against chip bandwidth
  lk compat [coding|reasoning|vision|medical|fast]   4D hardware fit leaderboard
  lk search qwen4                                    search HuggingFace GGUF & media repos
  lk quants unsloth/Qwen4-35B-A3B-GGUF               score every quant (tok/s + 4D fit + cloud overflow)
  lk -m openrouter/anthropic/claude-sonnet-4         cloud API via provider/model syntax
  lk stack                                           inspect unified local/remote modality stack
""",
    )
    parser.add_argument("--classic", action="store_true", help="Use classic scrolling terminal REPL instead of Textual TUI")
    parser.add_argument("--keep-models", action="store_true", help="Keep local model servers running after exiting lk")
    parser.add_argument("-p", "--prompt", type=str, help="Run a single task and exit")
    parser.add_argument(
        "-c",
        "--continue",
        dest="cont",
        action="store_true",
        help="Continue last session",
    )
    parser.add_argument("-m", "--model", type=str, default=None, help="Model name")
    parser.add_argument("-ar", "--arabic", action="store_true", help="Arabic UI")
    parser.add_argument("-fr", "--french", action="store_true", help="French launcher")
    parser.add_argument("--yolo", action="store_true", help="Auto-approve everything")
    parser.add_argument("--bypass", action="store_true", help="Same as --yolo")
    parser.add_argument("--ask", action="store_true", help="Ask before every tool")
    parser.add_argument(
        "--effort",
        type=str,
        default=None,
        help="Reasoning effort level: off, auto, low, medium, high, xhigh, max (model-aware)",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Compact system prompt (best for small models)",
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
        "--system",
        type=str,
        default=None,
        help="Custom system prompt (string or path to file)",
    )
    parser.add_argument(
        "--goal",
        action="store_true",
        help="Keep working in bounded local-model steps until deterministic checks pass",
    )
    parser.add_argument("--api", type=str, default=None, help="API base URL")
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key for OpenAI-compatible remote endpoints",
    )
    parser.add_argument(
        "--remote",
        type=str,
        choices=["modal", "runpod"],
        default=None,
        help="Launch or attach directly to a remote GPU backend (modal, runpod)",
    )
    parser.add_argument(
        "--budget",
        type=str,
        default="1h",
        help="Max runtime budget for remote GPU pods/notebooks (e.g. 30m, 1h, 2h)",
    )
    parser.add_argument("--setup", action="store_true", help="Run setup wizard")
    parser.add_argument("--models", action="store_true", help="List and select models")
    parser.add_argument("--status", action="store_true", help="Show backend status")
    parser.add_argument(
        "--specs", action="store_true", help="Show machine specs and GPU memory"
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Free GPU memory (unload models, kill stale servers)",
    )
    parser.add_argument(
        "--health",
        action="store_true",
        help="Diagnose GPU health: offload, KV cache, swap, context",
    )
    parser.add_argument(
        "--debloat",
        action="store_true",
        help="Disable macOS services that steal GPU/memory from your model",
    )
    parser.add_argument(
        "--simulate",
        nargs="?",
        const="__interactive__",
        metavar="MODEL",
        help="Will this model fit? Interactive picker or --simulate '70b q4'",
    )
    parser.add_argument(
        "--bench",
        action="store_true",
        help="Benchmark all installed models (local LM Arena)",
    )
    parser.add_argument("--arena", action="store_true", help="Show model leaderboard")
    parser.add_argument(
        "--force", action="store_true", help="Re-run benchmarks even if cached"
    )
    parser.add_argument(
        "--fetch",
        type=str,
        metavar="URL_OR_NAME",
        help="Fetch model from HuggingFace/Ollama URL and check fit",
    )
    args = parser.parse_args()
    if getattr(args, "effort", None):
        os.environ["LOCALCODER_REASONING_EFFORT"] = args.effort
    if getattr(args, "no_skills", False):
        os.environ["LOCALCODER_NO_SKILLS"] = "1"
    if getattr(args, "no_mcp", False):
        os.environ["LOCALCODER_NO_MCP"] = "1"

    # ── Setup wizard ──
    if args.setup:
        from localcoder.setup import wizard

        wizard()
        return

    # ── Machine specs ──
    if args.specs:
        from localcoder.backends import get_machine_specs, print_machine_specs

        print_machine_specs()
        return

    # ── GPU cleanup wizard ──
    if args.cleanup:
        from localcoder.backends import (
            cleanup_gpu_memory,
            get_machine_specs,
            print_machine_specs,
            get_top_memory_processes,
            print_health_dashboard,
        )
        import signal

        print_health_dashboard()

        procs = get_top_memory_processes(min_mb=200)
        killable = [
            p
            for p in procs
            if p["killable"] and p["category"] in ("app", "bloat") and p["mb"] > 300
        ]

        if not killable:
            console.print("\n  [dim]No heavy apps to clean up.[/]")
        else:
            console.print(f"\n  [bold]Quick cleanup — select apps to quit:[/]\n")
            for i, p in enumerate(killable, 1):
                mb = p["mb"]
                size = f"{mb / 1024:.1f}GB" if mb >= 1024 else f"{mb}MB"
                console.print(
                    f"  [bold]{i}.[/] {p['name']}"
                    + (f" ×{p['count']}" if p.get("count", 1) > 1 else "")
                    + f"  [dim]({size})[/]"
                )
            console.print(f"  [bold]a.[/] All of the above")
            console.print(f"  [bold]0.[/] Skip\n")

            try:
                ans = input("  Choose (e.g. 1,3 or a): ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                ans = "0"

            if ans and ans != "0":
                targets = killable if ans == "a" else []
                if not targets:
                    for part in ans.replace(" ", "").split(","):
                        try:
                            idx = int(part) - 1
                            if 0 <= idx < len(killable):
                                targets.append(killable[idx])
                        except ValueError:
                            pass

                for t in targets:
                    for pid in t.get("pids", [t["pid"]]):
                        try:
                            os.kill(pid, signal.SIGTERM)
                        except (ProcessLookupError, PermissionError):
                            pass
                    console.print(f"  [green]✓ Quit {t['name']}[/]")

                import time as _time

                _time.sleep(2)

        # Also clean ML processes
        console.print("\n  [bold yellow]Cleaning ML backends...[/]")
        result = cleanup_gpu_memory(force=True)
        if result["ollama_unloaded"]:
            console.print(
                f"  [green]Unloaded Ollama: {', '.join(result['ollama_unloaded'])}[/]"
            )
        if result["processes_killed"]:
            for p in result["processes_killed"]:
                console.print(f"  [green]Killed llama-server PID {p['pid']}[/]")
        if not result["ollama_unloaded"] and not result["processes_killed"]:
            console.print("  [dim]No ML backends to clean.[/]")

        console.print()
        print_machine_specs()
        return

    # ── Benchmark / Arena ──
    if args.bench:
        from localcoder.bench import run_full_bench

        run_full_bench(force=args.force)
        return
    if args.arena:
        from localcoder.bench import show_leaderboard

        show_leaderboard()
        return

    # ── Fetch model from HuggingFace ──
    if args.fetch:
        from localcoder.backends import simulate_hf_model

        simulate_hf_model(args.fetch)
        return

    # ── Simulate model fit ──
    if args.simulate:
        from localcoder.backends import simulate_model_fit, MODELS, get_machine_specs

        if args.simulate == "__interactive__":
            # Interactive picker
            specs = get_machine_specs()
            os.system("clear" if os.name != "nt" else "cls")
            console.print(
                f"\n  [bold]Will it fit?[/]  ·  {specs['chip']}  ·  {specs['ram_gb']}GB RAM\n"
            )

            # Known models
            models_list = list(MODELS.items())
            for i, (mid, m) in enumerate(models_list, 1):
                size = m["size_gb"]
                gpu_mb = specs["gpu_total_mb"]
                fits = size * 1024 < gpu_mb
                icon = "[green]✓[/]" if fits else "[red]✗[/]"
                console.print(
                    f"  {icon} [bold]{i:>2}.[/] {m['name']:<30} {size:>5}GB  [dim]{m.get('description', '')[:45]}[/]"
                )

            # Show community coding models by VRAM tier
            from localcoder.backends import COMMUNITY_CODING_MODELS

            gpu_mb = specs["gpu_total_mb"]

            console.print(f"\n  [dim]── r/LocalLLaMA top coding models ──[/]")
            fav_list = list(COMMUNITY_CODING_MODELS.items())
            fav_start = len(models_list) + 1
            for j, (mid, m) in enumerate(fav_list, fav_start):
                # Quick fit check based on smallest likely quant
                fits = (
                    "✓"
                    if any(
                        v * 1024 < gpu_mb
                        for v in [3, 6, 10, 12, 15, 20]
                        if m["vram"].startswith(str(v)[:2]) or m["vram"].startswith("<")
                    )
                    else "?"
                )
                console.print(
                    f"     [bold]{j:>2}.[/] {m['name']:<28}"
                    f" [dim]{m['vram']:>8}[/]"
                    f"  [dim]{m['note'][:40]}[/]"
                )

            console.print(
                f"\n  [bold] s.[/] Search HuggingFace  [dim](paste URL or search term)[/]"
            )
            console.print(f"  [bold] c.[/] Custom  [dim](type size like '13b q4')[/]")
            console.print(f"  [bold] q.[/] Quit\n")

            try:
                choice = input("  > ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                return

            if choice == "q" or not choice:
                return
            elif choice == "s":
                try:
                    q = input("  Search or paste URL: ").strip()
                except (EOFError, KeyboardInterrupt):
                    return
                if q:
                    from localcoder.backends import simulate_hf_model

                    simulate_hf_model(q)
            elif choice == "c":
                try:
                    custom = input("  Model (e.g. '70b q4'): ").strip()
                except (EOFError, KeyboardInterrupt):
                    return
                if custom:
                    simulate_model_fit(custom)
            else:
                try:
                    idx = int(choice) - 1
                    if 0 <= idx < len(models_list):
                        simulate_model_fit(models_list[idx][0])
                    elif idx < len(models_list) + len(fav_list):
                        _, fav = fav_list[idx - len(models_list)]
                        from localcoder.backends import simulate_hf_model

                        simulate_hf_model(fav["hf"])
                except ValueError:
                    # Maybe they typed a model spec or URL
                    if "/" in choice or "huggingface" in choice:
                        from localcoder.backends import simulate_hf_model

                        simulate_hf_model(choice)
                    else:
                        simulate_model_fit(choice)
        else:
            simulate_model_fit(args.simulate)
        return

    # ── Debloat wizard ──
    if args.debloat:
        from localcoder.backends import debloat_wizard

        debloat_wizard()
        return

    # ── GPU health diagnostic (interactive) ──
    if args.health:
        # Try Textual TUI first (fixed layout, keyboard shortcuts)
        try:
            from localcoder.tui import run_tui_dashboard

            result = run_tui_dashboard()
            # Handle exit codes from TUI actions
            if result == 10:  # cleanup
                args.cleanup = True
                # fall through
            elif result == 11:  # debloat
                from localcoder.backends import debloat_wizard

                debloat_wizard()
                return
            elif result == 12:  # simulate
                args.simulate = "__interactive__"
                # fall through to simulate handler below
            else:
                return
        except (ImportError, Exception):
            pass  # Fall back to Rich dashboard

        from localcoder.backends import (
            print_health_dashboard,
            get_top_memory_processes,
            cleanup_gpu_memory,
        )
        import signal

        diag = print_health_dashboard()

        # Interactive kill prompt
        procs = get_top_memory_processes(min_mb=200)
        killable = [
            p
            for p in procs
            if p["killable"] and p["category"] in ("app", "bloat") and p["mb"] > 300
        ]
        if killable and diag["status"] in ("critical", "degraded"):
            console.print(f"  [bold]Kill processes to free memory?[/]")
            for i, p in enumerate(killable, 1):
                mb = p["mb"]
                size = f"{mb / 1024:.1f}GB" if mb >= 1024 else f"{mb}MB"
                tag = "[red]bloat[/]" if p["category"] == "bloat" else "[yellow]app[/]"
                n = p["name"] + (
                    f" ×{p.get('count', 1)}" if p.get("count", 1) > 1 else ""
                )
                console.print(f"    [bold]{i}[/]. {n}  {tag}  [dim]{size}[/]")
            console.print(
                f"    [bold]a[/]. All    [bold]m[/]. ML backends only    [bold]q[/]. Quit\n"
            )

            try:
                ans = input("  > ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                ans = "q"

            if ans == "q" or not ans:
                pass
            elif ans == "m":
                result = cleanup_gpu_memory(force=True)
                if result["ollama_unloaded"]:
                    console.print(
                        f"  [green]Unloaded: {', '.join(result['ollama_unloaded'])}[/]"
                    )
                if result["processes_killed"]:
                    for pk in result["processes_killed"]:
                        console.print(
                            f"  [green]Killed llama-server PID {pk['pid']}[/]"
                        )
            else:
                targets = killable if ans == "a" else []
                if not targets:
                    for part in ans.replace(" ", "").split(","):
                        try:
                            idx = int(part) - 1
                            if 0 <= idx < len(killable):
                                targets.append(killable[idx])
                        except ValueError:
                            pass
                for t in targets:
                    for pid in t.get("pids", [t["pid"]]):
                        try:
                            os.kill(pid, signal.SIGTERM)
                        except (ProcessLookupError, PermissionError):
                            pass
                    console.print(f"  [green]✓[/] Killed {t['name']}")

            if ans and ans != "q":
                import time as _t

                _t.sleep(2)
                console.print()
                print_health_dashboard()
        return

    # ── Status ──
    if args.status:
        from localcoder.backends import discover_all, BACKENDS
        from rich.table import Table

        discovery = discover_all()
        table = Table(
            title="Backend Status", show_header=True, header_style="bold cyan"
        )
        table.add_column("Backend")
        table.add_column("Installed")
        table.add_column("Running")
        table.add_column("Models")
        for d in discovery:
            installed = "[green]✓[/]" if d["installed"] else "[red]✗[/]"
            running = f"[green]:{d['port']}[/]" if d["running"] else "[dim]—[/]"
            models = ", ".join(d["models"][:5]) or "[dim]none[/]"
            table.add_row(d["name"], installed, running, models)
        console.print(table)
        return

    # ── Model selector ──
    if args.models:
        from localcoder.backends import discover_all

        discovery = discover_all()
        for d in discovery:
            if d["models"]:
                console.print(f"\n  [bold]{d['name']}[/] [dim](:{d['port']})[/]")
                for m in d["models"]:
                    console.print(f"    [cyan]{m}[/]")
        if not any(d["models"] for d in discovery):
            console.print("  [dim]No models found — launching setup wizard...[/]")
            from localcoder.setup import wizard

            wizard()
        return

    # ── Resolve OpenCode-style provider/model[:quant] or shared stack.json cleanly ──
    if args.model and "/" in args.model and not args.api:
        from localcoder.engine.catalog import parse_model_spec
        from localcoder.engine.remote_gpu import get_credential, modal_deploy_llm, runpod_launch

        _spec = parse_model_spec(args.model)
        if _spec.provider in ("openrouter", "openai", "anthropic", "gemini", "ollama", "lmstudio") and _spec.api_base:
            args.api = _spec.api_base
            args.model = _spec.model
            if not args.api_key:
                _ck = get_credential(_spec.provider)
                if isinstance(_ck, str) and _ck:
                    args.api_key = _ck
        elif _spec.provider == "local":
            args.model = _spec.model
        elif _spec.provider == "runpod":
            _r = runpod_launch(_spec.model, quant=_spec.quant or "UD-Q4_K_XL", budget=args.budget)
            if not _r.get("ok"):
                console.print(f"  [red]{_r.get('error')}[/]")
                return
            args.api = _r["api_base"]
            args.model = _r["model"]
        elif _spec.provider == "modal":
            _m = modal_deploy_llm(_spec.model, quant=_spec.quant or "UD-Q4_K_XL")
            if not _m.get("ok"):
                console.print(f"  [red]{_m.get('error')}[/]")
                if _m.get("deploy_cmd"):
                    console.print(f"  [dim]Manual deploy:[/] [cyan]{_m['deploy_cmd']}[/]")
                return
            args.api = _m["api_base"]
            args.model = _m["model"]

    if not args.api:
        from localcoder.engine.stack import get_active_llm

        _stack_llm = get_active_llm()
        if _stack_llm and _stack_llm.get("url"):
            args.api = _stack_llm["url"]
            if not args.model and _stack_llm.get("model"):
                args.model = _stack_llm["model"]
            if not args.api_key and _stack_llm.get("backend") == "lk_server":
                from localcoder.engine.remote_gpu import get_credential as _get_cred_srv
                _hk = _get_cred_srv("lk_server")
                if isinstance(_hk, str) and _hk:
                    args.api_key = _hk

    # ── Standalone v0.5 Fast Discovery (ZERO localfit auto-start!) ──
    from localcoder.engine.catalog import discover_live_local_models, parse_params_from_repo
    from localcoder.engine.hardware import build_optimal_launch_cmd
    from localcoder.engine.remote_gpu import get_credential, modal_connect, runpod_launch
    from localcoder.setup import load_config, save_config

    cfg = load_config() or {}
    # ── Modern Full-Screen Textual TUI (fixed-bottom input, Ctrl+P 5-tab Studio, zero duplicate lines!) ──
    if not args.prompt and not getattr(args, "classic", False) and sys.stdin.isatty() and sys.stdout.isatty():
        if not args.api:
            _live_models = discover_live_local_models(timeout=0.5)
            if _live_models:
                chosen_lv = _live_models[0]
                if args.model:
                    for lv in _live_models:
                        if args.model.lower() in lv["model"].lower():
                            chosen_lv = lv
                            break
                args.api = chosen_lv["api_base"]
                args.model = chosen_lv["model"]

        from localcoder.lk_tui import run_lk_app

        cleanup = not bool(getattr(args, "keep_models", False))
        res = run_lk_app(
            cwd=Path.cwd(),
            api_base=(args.api or "").rstrip("/"),
            model=args.model or "",
            api_key=args.api_key or "",
            cleanup_on_exit=cleanup,
        )
        if isinstance(res, dict) and res.get("action") == "web":
            from localcoder.web_ui import run_web_ui

            run_web_ui(
                cwd=Path.cwd(),
                api_base=res.get("api_base") or (args.api or ""),
                model=res.get("model") or (args.model or ""),
                api_key=res.get("api_key") or (args.api_key or ""),
                open_browser=True,
                perm_mode="yolo" if (args.yolo or args.bypass) else ("ask" if args.ask else "auto"),
                cleanup_on_exit=cleanup,
            )
        return

    if not args.api:
        _live_models = discover_live_local_models(timeout=0.5)
        if _live_models:
            chosen_lv = _live_models[0]
            if args.model:
                for lv in _live_models:
                    if args.model.lower() in lv["model"].lower():
                        chosen_lv = lv
                        break
            args.api = chosen_lv["api_base"]
            args.model = chosen_lv["model"]
        elif args.prompt:
            console.print(
                "  [yellow]No running local model server found.[/]\n"
                "  [dim]Run `lk` interactively, `lk run gemma4-26b`, or pass `-m openrouter/...` / `--api http://...`[/]"
            )
            return

    # ── Resolve config (no legacy auto-boot / no localfit dependency!) ──
    api_base = (args.api or "").rstrip("/")
    model = args.model or ("(no model — press Ctrl+P or /model)" if not api_base else "local")
    if args.api_key:
        os.environ["LOCALCODER_API_KEY"] = args.api_key

    from localcoder import localcoder_agent

    localcoder_agent.MODEL = model
    localcoder_agent.API_BASE = api_base
    ui_lang = (
        "ar"
        if args.arabic
        else "fr"
        if args.french
        else (os.environ.get("LOCALCODER_UI_LANG") or cfg.get("ui_lang") or "en")
    )

    if (
        ui_lang == "ar"
        and sys.platform == "darwin"
        and not cfg.get("arabic_font_bootstrap_done")
    ):
        if _ensure_macos_arabic_fonts():
            cfg["arabic_font_bootstrap_done"] = True
            save_config(cfg)

    restore_terminal_font = _apply_session_font_overrides(ui_lang)

    if not args.prompt:
        os.system("clear" if os.name != "nt" else "cls")

    # ── Set env and run the agent ──
    os.environ["GEMMA_API_BASE"] = api_base
    os.environ["GEMMA_MODEL"] = model
    os.environ["LOCALCODER_UI_LANG"] = ui_lang

    from localcoder.agent import run_agent

    try:
        run_agent(api_base, model, args)
    finally:
        if restore_terminal_font:
            try:
                restore_terminal_font()
            except Exception:
                pass
    return

    # (no warning for non-RTL terminals — Arabic reshaping handles display)

    # ── Detect backend from model/api override ──
    from localcoder.backends import (
        check_backend_installed,
        check_backend_running,
        start_llama_server,
        start_ollama_serve,
        stop_conflicting_backends,
        get_system_ram_gb,
        get_gpu_memory_info,
        can_run_simultaneously,
        MODELS,
        BACKENDS,
    )

    backend_id = cfg.get("backend", "llamacpp")

    # If user specified --api with Ollama port, switch backend
    if args.api and "11434" in args.api:
        backend_id = "ollama"
    elif args.api and "8089" in args.api:
        backend_id = "llamacpp"
    # If user specified an Ollama-style model name, switch backend (only when no --api)
    if args.model and ":" in args.model and not args.api:
        backend_id = "ollama"
        api_base = "http://127.0.0.1:11434/v1"

    # ── Detect if this is a remote API (Modal, OpenRouter, etc.) ──
    is_remote = args.api and not any(
        local in args.api for local in ["127.0.0.1", "localhost", "0.0.0.0"]
    )
    external_api = bool(args.api)

    # ── Check backend is running, auto-start if needed (LOCAL only) ──
    if not external_api and not is_remote and not check_backend_running(backend_id):
        ram = get_system_ram_gb()
        gpu = get_gpu_memory_info()
        model_info = MODELS.get(cfg.get("model_id", ""), {})
        model_size = model_info.get("size_gb", 12)

        # Check if another backend is hogging GPU
        other = "ollama" if backend_id == "llamacpp" else "llamacpp"
        other_running = check_backend_running(other)

        if other_running and not can_run_simultaneously(ram, model_size, 0):
            other_name = BACKENDS[other]["name"]
            console.print(f"\n  [yellow]GPU memory conflict detected[/]")
            console.print(
                f"  [dim]RAM: {ram}GB · GPU limit: ~{gpu['total_mb'] // 1024}GB · {other_name} is using GPU[/]"
            )
            console.print(
                f"  [dim]Need ~{model_size}GB for model — not enough with {other_name} loaded.[/]"
            )
            console.print()
            console.print(
                f"  [bold]1.[/] Stop {other_name} and use {BACKENDS[backend_id]['name']} [dim](recommended)[/]"
            )
            console.print(
                f"  [bold]2.[/] Try anyway [dim](will be very slow — swap thrashing)[/]"
            )
            console.print(f"  [bold]3.[/] Cancel")
            try:
                ans = input("\n  Choose (1/2/3): ").strip()
            except (EOFError, KeyboardInterrupt):
                ans = "1"
            if ans == "1":
                stop_conflicting_backends(backend_id)
            elif ans == "3":
                return
            # ans == "2" continues without stopping

        console.print(f"  [yellow]Starting {BACKENDS[backend_id]['name']}...[/]")
        if backend_id == "llamacpp":
            model_id = cfg.get("model_id", "gemma4-26b")
            proc = start_llama_server(model_id)
            if not proc:
                console.print("  [red]Failed to start llama-server.[/]")
                if check_backend_installed("ollama"):
                    console.print("  [yellow]Falling back to Ollama...[/]")
                    backend_id = "ollama"
                    api_base = "http://127.0.0.1:11434/v1"
                    if not check_backend_running("ollama"):
                        start_ollama_serve()
                    ollama_model = MODELS.get(model_id, {}).get("ollama_tag")
                    if ollama_model:
                        model = ollama_model
                else:
                    console.print(
                        "  [yellow]No backend available — launching setup wizard...[/]"
                    )
                    from localcoder.setup import wizard

                    cfg = wizard()
                    if not cfg:
                        return
                    api_base = cfg.get("api_base", "http://127.0.0.1:8089/v1")
                    model = cfg.get("model", model)
                    backend_id = cfg.get("backend", "llamacpp")
        else:
            if not check_backend_running("ollama"):
                if not start_ollama_serve():
                    console.print("  [red]Failed to start Ollama.[/]")
                    if check_backend_running("llamacpp"):
                        console.print("  [yellow]Falling back to llama.cpp...[/]")
                        backend_id = "llamacpp"
                        api_base = "http://127.0.0.1:8089/v1"
                    else:
                        console.print(
                            "  [yellow]No backend available — launching setup wizard...[/]"
                        )
                        from localcoder.setup import wizard

                        cfg = wizard()
                        if not cfg:
                            return
                        api_base = cfg.get("api_base", "http://127.0.0.1:8089/v1")
                        model = cfg.get("model", model)
                        backend_id = cfg.get("backend", "llamacpp")

    # ── Boot sequence (like an OS POST screen) ──
    from localcoder.backends import (
        get_machine_specs,
        diagnose_gpu_health,
        get_swap_usage_mb,
        get_metal_gpu_stats,
        get_llama_server_config,
        _detect_model_info,
        get_top_memory_processes,
        cleanup_gpu_memory,
    )
    import time as _t

    boot_mode = (
        os.environ.get("LOCALCODER_BOOT_MODE")
        or cfg.get("boot_mode")
        or ("fast" if not args.prompt else "full")
    ).strip().lower()
    skip_boot = cfg.get("skip_boot_health", False) or args.api or boot_mode != "full"

    # Ensure cfg reflects current args (not stale config file)
    if args.model:
        cfg["model"] = args.model
        cfg["model_id"] = args.model
    if args.api:
        cfg["api_base"] = args.api

    if skip_boot:
        if not args.prompt:
            if _launch_inline_images_enabled(cfg):
                _render_terminal_launch_logo(cfg, lang=ui_lang)
        # Fast mode — real macOS wired-RAM & GPU health line
        specs = get_machine_specs()
        metal = get_metal_gpu_stats()
        diag = diagnose_gpu_health(cfg.get("model_id"))
        swap_mb = get_swap_usage_mb()
        ram_gb = get_system_ram_gb()
        wired_gib = None
        if sys.platform == "darwin":
            try:
                vs = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=2).stdout
                for ln in vs.splitlines():
                    if "Pages wired down" in ln:
                        wired_gib = int(ln.split(":")[1].strip().rstrip(".")) * 16384 / (1024**3)
                        break
            except Exception:
                pass
        ga = metal.get("alloc_mb", 0) or diag.get("gpu_alloc_mb", 0)
        gt = (
            metal.get("total_mb", 0)
            or specs.get("gpu_total_mb", 0)
            or diag.get("gpu_total_mb", 0)
        )
        if wired_gib is not None:
            headroom = ram_gb - wired_gib
            wc = "green" if headroom >= 5.0 else "yellow" if headroom >= 3.5 else "red"
            w_label = "safe" if headroom >= 4.0 else "tight" if headroom >= 3.0 else "danger"
            console.print(
                f"   [{wc}]●[/{wc}] [{wc}]wired {wired_gib:.1f}/{ram_gb}GB ({w_label})[/{wc}]  "
                f"[dim]GPU {ga / 1024:.1f}GB · swap {swap_mb // 1024}GB[/]"
            )
        else:
            gc = "green" if ga < gt * 0.8 else "yellow" if ga < gt else "red"
            sc = "red" if swap_mb > 4000 else "green"
            sc2 = {"healthy": "green", "degraded": "yellow", "critical": "red"}.get(
                diag["status"], "dim"
            )
            gi = "[green]●[/]" if diag["on_gpu"] else "[red]●[/]"
            console.print(
                f"   {gi} [{gc}]GPU {ga // 1024}/{gt // 1024}GB[/{gc}]  [{sc}]swap {swap_mb // 1024}GB[/{sc}]  [{sc2}]{diag['status']}[/{sc2}]"
            )
    else:
        # Full boot sequence — gather everything first, render once
        with console.status("[bold]  Starting ◆ LK · LocalKoder...", spinner="dots"):
            specs = get_machine_specs()
            metal = get_metal_gpu_stats()
            srv = get_llama_server_config()
            swap_mb = get_swap_usage_mb()
            diag = diagnose_gpu_health(cfg.get("model_id"))
            procs = get_top_memory_processes(min_mb=500, limit=3)

        gpu_total = metal.get("total_mb") or specs["gpu_total_mb"]
        gpu_alloc = metal.get("alloc_mb", 0)
        gpu_free = max(0, gpu_total - gpu_alloc)
        status = diag["status"]
        sc2 = {"healthy": "green", "degraded": "yellow", "critical": "red"}.get(
            status, "dim"
        )

        used_image_logo = False
        if _launch_inline_images_enabled(cfg):
            used_image_logo = _render_terminal_launch_logo(cfg, lang=ui_lang)

        # Calculate model GPU usage
        model_mb = 0
        if srv["running"]:
            mi = _detect_model_info(srv, cfg.get("model_id"))
            model_mb = int((mi.get("size_gb") or 0) * 1024)
        if model_mb == 0:
            mi_fallback = MODELS.get(cfg.get("model_id", ""), {})
            model_mb = int(mi_fallback.get("size_gb", 0) * 1024)
        kv_mb = diag.get("kv_cache_est_mb", 0)
        used_mb = model_mb + kv_mb
        free_mb = max(0, gpu_total - used_mb)
        model_fits = used_mb < gpu_total

        if model_fits and swap_mb < 2000:
            border_color, verdict = "green", _ui_text(ui_lang, "READY", "جاهز")
        elif model_fits:
            border_color, verdict = "yellow", _ui_text(ui_lang, "READY", "جاهز")
        else:
            border_color, verdict = "red", _ui_text(ui_lang, "SLOW", "بطيء")

        # Dashboard table inside a panel (logo stays above)
        t = Table(show_header=False, show_edge=False, box=None, padding=0, expand=False)
        t.add_column(width=9, style="bold dim")
        t.add_column(width=34)
        t.add_column(width=30)

        # GPU bar
        gpu_pct = min(1.0, used_mb / max(1, gpu_total))
        gw = 30
        gf = int(gpu_pct * gw)
        gc = "green" if gpu_pct < 0.75 else "yellow" if gpu_pct < 0.9 else "red"
        t.add_row(
            "GPU",
            f"[{gc}]{'━' * gf}[/{gc}][dim]{'─' * (gw - gf)}[/]",
            f"[{gc}]{used_mb // 1024}/{gpu_total // 1024}GB[/{gc}]  {free_mb // 1024}GB free",
        )

        # Swap bar
        sp = min(1.0, swap_mb / 8192)
        sf = int(sp * gw)
        sc = "green" if swap_mb < 1000 else "yellow" if swap_mb < 4000 else "red"
        t.add_row(
            "Swap",
            f"[{sc}]{'━' * sf}[/{sc}][dim]{'─' * (gw - sf)}[/]",
            f"[{sc}]{swap_mb // 1024}GB[/{sc}]"
            + (" [dim]close apps to fix[/]" if swap_mb > 2000 else ""),
        )
        # Disk bar
        try:
            from localcoder.backends import get_disk_info

            di = get_disk_info()
            dtot = max(1, di["disk_total_gb"])
            dfree = di["disk_free_gb"]
            dused = dtot - dfree
            dpct = min(1.0, dused / dtot)
            dfl = int(dpct * gw)
            dc = "green" if dfree > 50 else "yellow" if dfree > 20 else "red"
            cache_info = (
                f"  [dim]cache {di['hf_cache_gb']}GB[/]"
                if di["hf_cache_gb"] > 0
                else ""
            )
            t.add_row(
                "Disk",
                f"[{dc}]{'━' * dfl}[/{dc}][dim]{'─' * (gw - dfl)}[/]",
                f"[{dc}]{dfree}GB free[/{dc}]{cache_info}",
            )
        except Exception:
            pass
        t.add_row("", "", "")

        # Model
        if srv["running"]:
            mi2 = _detect_model_info(srv, cfg.get("model_id"))
            mn = mi2["name"] or "?"
            mq = f" {mi2['quant']}" if mi2.get("quant") else ""
            ms = f" {mi2['size_gb']}GB" if mi2.get("size_gb") else ""
            gb = "[green]● GPU[/]" if srv["ngl"] >= 90 else "[red]● CPU[/]"
            t.add_row(
                "Model", f"[cyan]{mn}{mq}{ms}[/]", f"{gb}  ctx {srv['n_ctx'] // 1024}K"
            )
        else:
            # Check Ollama for loaded models
            _ollama_model = None
            try:
                import urllib.request as _ur_mdl, json as _j_mdl

                _or = _ur_mdl.urlopen("http://127.0.0.1:11434/api/ps", timeout=2)
                _od = _j_mdl.loads(_or.read())
                if _od.get("models"):
                    _om = _od["models"][0]
                    _ollama_model = _om.get("name", "")
                    _osize = _om.get("size", 0) // (1024**3)
            except Exception:
                pass
            if _ollama_model:
                t.add_row(
                    "Model",
                    f"[cyan]{_ollama_model}[/]",
                    f"[green]● Ollama[/]  {_osize}GB GPU",
                )
            else:
                t.add_row(
                    "Model", "[dim]not running[/]", "[dim]type /models to start[/]"
                )

        # Machine
        t.add_row(
            "Machine",
            f"[dim]{specs['chip']}[/]",
            f"[dim]{specs['ram_gb']}GB  {specs.get('gpu_cores', '?')} GPU cores[/]",
        )

        if used_image_logo:
            # Detect actual connection status - check configured API
            _online = srv["running"]
            if not _online:
                # Check Ollama
                try:
                    import urllib.request as _ur_boot

                    _ur_boot.urlopen("http://127.0.0.1:11434/v1/models", timeout=1)
                    _online = True
                except Exception:
                    pass
            if not _online:
                # Check the API we were launched with
                try:
                    import urllib.request as _ur_boot2

                    _ur_boot2.urlopen(f"{api_base}/models", timeout=1)
                    _online = True
                except Exception:
                    pass
            _status_text = (
                _ui_text(ui_lang, "online", "متصل")
                if _online
                else _ui_text(ui_lang, "offline", "دون اتصال")
            )
            _status_color = "#53d6ff" if _online else "red"
            _dot = "✓" if _online else "✗"
            console.print(
                f"  [#d7b46a]✦[/] [dim]{_ui_text(ui_lang, 'Command-line interface', 'واجهة سطر الأوامر')}[/]  [{_status_color}]{_dot} {_status_text}[/{_status_color}]"
            )
            console.print()
            console.print(
                Panel(
                    t,
                    title=f"[bold #53d6ff] {_ui_text(ui_lang, 'system status', 'حالة النظام')} [/]",
                    subtitle=f"[bold {border_color}] {verdict} [/]",
                    border_style=border_color,
                    box=box.DOUBLE,
                    padding=(1, 2),
                    width=86,
                )
            )
        else:
            console.print(
                _render_retro_launcher(
                    specs,
                    srv,
                    verdict,
                    border_color,
                    used_mb,
                    gpu_total,
                    free_mb,
                    swap_mb,
                    model_fits and swap_mb < 2000,
                    ui_lang=ui_lang,
                )
            )

        # One verdict line
        if model_fits and swap_mb < 2000:
            console.print(
                f"  [green]{_ui_text(ui_lang, 'All good. Full speed.', 'كل شيء جاهز. السرعة كاملة.')}[/]"
            )
        elif model_fits:
            console.print(
                f"  [yellow]{_ui_text(ui_lang, 'AI runs fine. Mac slow from other apps using RAM.', 'الذكاء الاصطناعي يعمل جيداً، لكن الجهاز أبطأ بسبب تطبيقات أخرى تستهلك الذاكرة.')}[/]"
            )
        else:
            console.print(
                f"  [red]{_ui_text(ui_lang, 'Model too big — ~5 tok/s instead of ~49. Try --simulate for alternatives.', 'النموذج كبير جداً — حوالي 5 رمز/ث بدلاً من 49. استخدم --simulate لرؤية البدائل.')}[/]"
            )

        # ── Trending models (fetched live) ──
        try:
            from localcoder.backends import (
                fetch_unsloth_top_models,
                COMMUNITY_CODING_MODELS,
            )
            from rich.markup import escape as _esc
            from localcoder.backends import get_disk_info

            # Detect what's already installed
            di = get_disk_info()
            installed_names = {
                m["name"].lower().replace(".gguf", "").replace("-", "").replace("_", "")
                for m in di.get("models", [])
            }

            all_downloadable = []

            # Show installed models first
            if di.get("models"):
                console.print(
                    f"\n  [dim]── Installed ({len(di['models'])} models, {sum(m['size_gb'] for m in di['models']):.0f}GB) ──[/]"
                )
                for m in di["models"][:5]:
                    name = _esc(m["name"].replace(".gguf", ""))
                    console.print(f"  [green]✓[/]  {name:<28} [dim]{m['size_gb']}GB[/]")

            # Trending
            console.print(f"\n  [dim]── Trending (live from HuggingFace) ──[/]")
            trending = fetch_unsloth_top_models(limit=5)
            num = 1
            for m in trending:
                dl = m["downloads"]
                dl_str = (
                    f"{dl // 1000}K" if dl < 1_000_000 else f"{dl / 1_000_000:.1f}M"
                )
                label = _esc(m["label"])
                # Capability icons
                caps = m.get("caps", [])
                cap_str = ""
                if "vision" in caps:
                    cap_str += " [magenta]img[/]"
                if "code" in caps:
                    cap_str += " [cyan]code[/]"
                if "MoE" in caps:
                    cap_str += " [green]MoE[/]"
                if "audio" in caps:
                    cap_str += " [yellow]audio[/]"

                # Fit check from estimated size
                est = m.get("est_smallest_gb")
                fit_tag = ""
                if est:
                    if est * 1024 > gpu_total:
                        fit_tag = f" [red]~{est}GB min · won't fit[/]"
                    else:
                        fit_tag = f" [green]~{est}GB min · fits[/]"

                # Check if already installed
                base = m["label"].lower().replace("-", "").replace("_", "")
                if any(base in inst for inst in installed_names):
                    console.print(
                        f"  [green]✓[/]  {label:<22}{cap_str}  [dim]{dl_str} dl  installed[/]"
                    )
                else:
                    console.print(
                        f"  [bold cyan]{num}[/]  {label:<22}{cap_str}  [dim]{dl_str} dl[/]{fit_tag}"
                    )
                all_downloadable.append({"label": m["label"], "repo": m["repo_id"]})
                num += 1

            # Community favorites (most liked, deduplicated)
            try:
                from localcoder.backends import fetch_hf_trending_models as _fetch_trend

                liked = _fetch_trend(limit=8, sort="likes")
                trending_repos = {t["repo_id"] for t in trending}
                liked = [l for l in liked if l["repo_id"] not in trending_repos][:4]
                if liked:
                    console.print(f"\n  [dim]── Most liked ──[/]")
                    for lm in liked:
                        label = _esc(lm["label"])
                        dl = lm["downloads"]
                        dl_str = (
                            f"{dl // 1000}K"
                            if dl < 1_000_000
                            else f"{dl / 1_000_000:.1f}M"
                        )
                        caps = lm.get("caps", [])
                        cap_str = ""
                        if "vision" in caps:
                            cap_str += " [magenta]img[/]"
                        if "code" in caps:
                            cap_str += " [cyan]code[/]"
                        if "MoE" in caps:
                            cap_str += " [green]MoE[/]"
                        est = lm.get("est_smallest_gb")
                        fit_tag = ""
                        if est:
                            if est * 1024 > gpu_total:
                                fit_tag = f" [red]~{est}GB min · won't fit[/]"
                            else:
                                fit_tag = f" [green]~{est}GB min · fits[/]"
                        base = lm["label"].lower().replace("-", "").replace("_", "")
                        if any(base in inst for inst in installed_names):
                            console.print(
                                f"  [green]✓[/]  {label:<22}{cap_str}  [dim]{dl_str} dl  installed[/]"
                            )
                        else:
                            console.print(
                                f"  [bold cyan]{num}[/]  {label:<22}{cap_str}  [dim]{dl_str} dl[/]{fit_tag}"
                            )
                        all_downloadable.append(
                            {"label": lm["label"], "repo": lm["repo_id"]}
                        )
                        num += 1
            except Exception:
                pass

        except Exception:
            all_downloadable = []

        console.print(f"\n  [bold]enter[/] start coding")
        console.print(
            f"  [bold]1-{max(1, len(all_downloadable))}[/]   try a model [dim](shows quants, downloads if needed)[/]"
        )
        console.print(
            f"  [bold]c[/]     cleanup GPU  [bold]s[/] skip boot  [bold]q[/] quit"
        )

        try:
            ans = input("  > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return

        if ans == "q":
            return
        elif ans.isdigit() and all_downloadable:
            idx = int(ans) - 1
            if 0 <= idx < len(all_downloadable):
                pick = all_downloadable[idx]
                console.print(f"\n  [bold]Checking {pick['label']}...[/]")

                # Fetch real quants from HuggingFace
                try:
                    from localcoder.backends import simulate_hf_model

                    simulate_hf_model(pick["repo"])
                except Exception as e:
                    console.print(f"  [red]Error: {e}[/]")

                console.print(f"\n  [dim]Press Enter to continue to coding...[/]")
                try:
                    input("  ")
                except (EOFError, KeyboardInterrupt):
                    pass
            else:
                console.print(f"  [dim]Invalid number. Press Enter to start.[/]")
                try:
                    input("  ")
                except (EOFError, KeyboardInterrupt):
                    pass
        elif ans == "c":
            console.print(
                "\n  [bold]Freeing memory...[/]  [dim](only unloading unused AI models — your apps are safe)[/]"
            )
            result = cleanup_gpu_memory(force=False)
            if result["ollama_unloaded"]:
                console.print(
                    f"  [green]✓[/] Unloaded: {', '.join(result['ollama_unloaded'])}"
                )
            else:
                console.print(f"  [dim]No unused models to unload.[/]")

            # Show what user could close
            big_hogs = [
                p for p in procs if p["category"] in ("app", "bloat") and p["mb"] >= 500
            ]
            if big_hogs:
                console.print(
                    f"\n  [bold]{_ui_text(ui_lang, 'Want more speed?', 'هل تريد سرعة أكبر؟')}[/] {_ui_text(ui_lang, 'Close these apps when you do not need them:', 'أغلق هذه التطبيقات عندما لا تحتاجها:')}"
                )
                for p in big_hogs:
                    n = p["name"] + (f" ×{p['count']}" if p.get("count", 1) > 1 else "")
                    console.print(f"    {n}  [dim]({p['mb'] // 1024}GB)[/]")

            console.print(
                f"\n  [dim]{_ui_text(ui_lang, 'Press Enter to start coding...', 'اضغط إدخال لبدء البرمجة...')}[/]"
            )
            try:
                input("  ")
            except (EOFError, KeyboardInterrupt):
                pass
        elif ans == "s":
            config_path = os.path.expanduser("~/.localcoder/config.json")
            try:
                with open(config_path) as f:
                    c = json.load(f)
                c["skip_boot_health"] = True
                with open(config_path, "w") as f:
                    json.dump(c, f, indent=2)
                console.print(
                    f"  [dim]Got it. Run lk --health anytime to see this again.[/]"
                )
                import time as _t2

                _t2.sleep(1)
            except Exception:
                pass

        # Clear boot screen, start fresh
        os.system("clear" if os.name != "nt" else "cls")

    if not args.prompt:
        os.system("clear" if os.name != "nt" else "cls")

    # ── Set env and run the agent ──
    os.environ["GEMMA_API_BASE"] = api_base
    os.environ["GEMMA_MODEL"] = model
    os.environ["LOCALCODER_UI_LANG"] = ui_lang

    from localcoder.agent import run_agent

    try:
        run_agent(api_base, model, args)
    finally:
        if restore_terminal_font:
            try:
                restore_terminal_font()
            except Exception:
                pass


if __name__ == "__main__":
    main()
