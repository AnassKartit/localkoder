"""LocalKoder Native Desktop App (pywebview / macOS Cocoa WKWebView + unified CLI entrypoint).

Why pywebview + PyInstaller instead of Electron?
- ~30-60 MB standalone .app & ~55 MB idle RAM (vs 350-500 MB Electron Chromium!), leaving
  precious unified memory free on 16-24 GB Macs for Qwen4, FLUX.2, LTX-2.5, and Blender.
- Native macOS NSWindow, WKWebView (WebGL2 4D GLB, WebAudio, HTML5 video), native NSOpenPanel
  folder picker, native macOS menu bar, and 1-click "Install 'lk' CLI Command in PATH".
- Dual-mode binary: double-clicking LocalKoder.app launches the desktop GUI on a dynamic free
  port; invoking the same binary via CLI args (or symlinked as `lk`) runs the full LocalKoder CLI.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]


DESKTOP_STATE_FILE = Path.home() / ".localkoder" / "desktop_state.json"
DESKTOP_LOCK_FILE = Path.home() / ".localkoder" / "desktop.lock"


def acquire_desktop_singleton_lock(lock_path: Path = DESKTOP_LOCK_FILE) -> Any | None:
    """Acquire an OS-enforced non-blocking single-instance lock for LocalKoder Desktop.

    Returns an open file handle that must stay open for the lifetime of the GUI process,
    or ``None`` if another LocalKoder Desktop instance already holds the lock.
    """
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "a+", encoding="utf-8")
    if fcntl is not None:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            return None
    try:
        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps({"pid": os.getpid(), "started_at": time.time()}))
        fh.flush()
    except OSError:
        pass
    return fh


def release_desktop_singleton_lock(lock_fh: Any | None) -> None:
    """Release and close a previously acquired desktop singleton lock handle."""
    if lock_fh is None:
        return
    try:
        if fcntl is not None:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    try:
        lock_fh.close()
    except OSError:
        pass


def focus_existing_desktop_instance(
    runtime_file: Path | None = None,
    lock_path: Path = DESKTOP_LOCK_FILE,
) -> bool:
    """Bring an already-running LocalKoder Desktop window to the front."""
    rt_path = runtime_file or (Path.home() / ".localkoder" / "runtime.json")
    focused = False
    existing_pid = 0
    existing_port = 0

    try:
        if rt_path.is_file():
            rt = json.loads(rt_path.read_text(encoding="utf-8"))
            existing_pid = int(rt.get("pid") or 0)
            existing_port = int(rt.get("port") or 0)
    except Exception:
        pass

    if existing_pid <= 0:
        try:
            if Path(lock_path).is_file():
                lk = json.loads(Path(lock_path).read_text(encoding="utf-8"))
                existing_pid = int(lk.get("pid") or 0)
        except Exception:
            pass

    if existing_port > 0:
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{existing_port}/api/focus",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=1.2) as resp:
                if resp.status == 200:
                    focused = True
        except Exception:
            pass

    if platform.system() == "Darwin" and existing_pid > 0:
        try:
            script = (
                f'tell application "System Events" to set frontmost of '
                f'first process whose unix id is {existing_pid} to true'
            )
            r = subprocess.run(["osascript", "-e", script], capture_output=True, timeout=3)
            if r.returncode == 0:
                focused = True
        except Exception:
            pass

    return focused


def _load_desktop_state() -> dict[str, Any]:
    try:
        if DESKTOP_STATE_FILE.is_file():
            return json.loads(DESKTOP_STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def _save_desktop_state(patch: dict[str, Any]) -> dict[str, Any]:
    cur = _load_desktop_state()
    cur.update(patch)
    try:
        DESKTOP_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        DESKTOP_STATE_FILE.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    except Exception:
        pass
    return cur


def resolve_desktop_workspace(explicit_cwd: str | Path | None = None) -> Path:
    """Resolve a safe, writable workspace directory for Finder-launched .app bundles."""
    if explicit_cwd:
        p = Path(explicit_cwd).expanduser().resolve()
        p.mkdir(parents=True, exist_ok=True)
        _save_desktop_state({"last_workspace": str(p)})
        return p

    # If launched from a normal writable terminal directory (not / or inside .app bundle), honor cwd
    try:
        cur = Path.cwd().resolve()
    except OSError:
        cur = Path("/")
    inside_bundle = ".app/Contents" in str(cur)
    if str(cur) != "/" and not inside_bundle and os.access(cur, os.W_OK):
        return cur

    # Otherwise restore last opened workspace or default to ~/LocalKoder-Workspace
    last = str(_load_desktop_state().get("last_workspace") or "").strip()
    if last:
        lp = Path(last).expanduser()
        if lp.is_dir() and os.access(lp, os.W_OK):
            return lp.resolve()

    default_ws = Path.home() / "LocalKoder-Workspace"
    default_ws.mkdir(parents=True, exist_ok=True)
    _save_desktop_state({"last_workspace": str(default_ws)})
    return default_ws


def install_cli_command(target_dir: Path | None = None) -> dict[str, Any]:
    """Install an `lk` (and `localkoder`) CLI wrapper/symlink pointing to this executable (like VS Code / Codex App)."""
    exe = Path(sys.executable).resolve()
    is_frozen = bool(getattr(sys, "frozen", False))

    if target_dir is not None:
        dirs = [Path(target_dir).expanduser()]
    else:
        dirs = [Path("/usr/local/bin"), Path.home() / ".local" / "bin"]

    chosen_dir: Path | None = None
    for d in dirs:
        try:
            d.mkdir(parents=True, exist_ok=True)
            if os.access(d, os.W_OK):
                chosen_dir = d
                break
        except OSError:
            continue
    if chosen_dir is None:
        return {"ok": False, "error": "No writable bin directory found (/usr/local/bin or ~/.local/bin)"}

    installed: list[str] = []
    for name in ("lk", "localkoder"):
        dst = chosen_dir / name
        try:
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            if is_frozen:
                # Tiny POSIX wrapper ensures argv[0] / CLI mode works cleanly even when launched from .app bundle
                wrapper = (
                    "#!/bin/sh\n"
                    "export LOCALKODER_CLI_MODE=1\n"
                    f'exec "{exe}" "$@"\n'
                )
                dst.write_text(wrapper, encoding="utf-8")
                dst.chmod(dst.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            else:
                wrapper = (
                    "#!/bin/sh\n"
                    f'exec "{exe}" -m localcoder.cli "$@"\n'
                )
                dst.write_text(wrapper, encoding="utf-8")
                dst.chmod(dst.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            installed.append(str(dst))
        except OSError as e:
            return {"ok": False, "error": f"Failed writing {dst}: {e}"}

    path_env = os.environ.get("PATH", "")
    in_path = str(chosen_dir) in path_env.split(os.pathsep)
    note = (
        f"Installed `lk` and `localkoder` into {chosen_dir}."
        if in_path
        else f"Installed into {chosen_dir}. Add `export PATH=\"{chosen_dir}:$PATH\"` to ~/.zshrc if needed."
    )
    return {"ok": True, "bin_dir": str(chosen_dir), "installed": installed, "in_path": in_path, "note": note}


def _should_run_cli_mode(argv: list[str]) -> bool:
    """Detect whether this invocation wants the CLI (vs opening the native desktop GUI)."""
    clean_args = [a for a in argv[1:] if not a.startswith("-psn_")]
    if clean_args and clean_args[0] == "app":
        return False
    if os.environ.get("LOCALKODER_CLI_MODE") == "1":
        return True
    raw0 = str(argv[0]) if argv else ""
    prog = Path(raw0).name.lower() if raw0 else ""
    is_app_bundle_bin = ".app/contents/macos/" in raw0.lower()
    if not is_app_bundle_bin and prog in ("lk", "lc", "localkoder", "localcoder"):
        return True
    if not clean_args:
        return False
    return True


def launch_desktop_app(
    cwd: Path | str | None = None,
    *,
    host: str = "127.0.0.1",
    port: int | None = None,
    api_base: str = "",
    model: str = "",
    api_key: str = "",
    perm_mode: str = "auto",
    sandbox: str = "workspace",
    resume_session: str = "",
    cleanup_on_exit: bool = True,
    tunnel: str = "",
    debug: bool = False,
    allow_multiple: bool = False,
) -> int:
    """Boot LocalKoder's local server on a dynamic free port and open the native pywebview window."""
    singleton_lock = None
    if not allow_multiple and os.environ.get("LK_ALLOW_MULTIPLE") != "1":
        singleton_lock = acquire_desktop_singleton_lock()
        if singleton_lock is None:
            focus_existing_desktop_instance()
            return 0

    try:
        import webview  # type: ignore
    except ImportError:
        release_desktop_singleton_lock(singleton_lock)
        from rich.console import Console

        Console().print(
            "\n  [yellow]Native desktop window requires `pywebview`.[/]\n"
            "  Install it with: [bold cyan]pip install 'localkoder[desktop]'[/]\n"
            "  [dim]Falling back to chromeless browser app mode (`lk web --app`)...[/]\n"
        )
        from localcoder.web_ui import run_web_ui

        run_web_ui(
            cwd=resolve_desktop_workspace(cwd),
            host=host,
            port=port,
            api_base=api_base,
            model=model,
            api_key=api_key,
            open_browser=True,
            app_mode=True,
            perm_mode=perm_mode,
            sandbox=sandbox,
            resume_session=resume_session,
            cleanup_on_exit=cleanup_on_exit,
            tunnel=tunnel,
        )
        return 0

    from localcoder.engine.hardware import evict_local_models
    from localcoder.engine.plugins import get_dynamic_mcp_registry
    from localcoder.engine.preview import install_plugin_target
    from localcoder.engine.voice import get_mlx_stt_manager
    from localcoder.web_ui import _clear_runtime_state, _write_runtime_state, make_web_server

    work_dir = resolve_desktop_workspace(cwd)
    srv, state, url = make_web_server(
        cwd=work_dir,
        host=host,
        port=port,
        api_base=api_base,
        model=model,
        api_key=api_key,
        perm_mode=perm_mode,
        sandbox=sandbox,
        resume_session=resume_session,
        tunnel=tunnel,
    )
    _write_runtime_state(state.port, url, state.cwd, mode="desktop")

    if tunnel:
        try:
            state.tunnel_mgr.start(state.port, token=state.token, provider=tunnel)
        except Exception:
            pass

    srv_thread = threading.Thread(target=srv.serve_forever, name="lk-desktop-http", daemon=True)
    srv_thread.start()

    # Wait briefly until dynamic localhost port answers /api/health
    health_url = f"http://127.0.0.1:{state.port}/api/health"
    for _ in range(40):
        try:
            with urllib.request.urlopen(health_url, timeout=0.5):
                break
        except Exception:
            time.sleep(0.05)

    win_ref: dict[str, Any] = {"win": None}

    class DesktopBridge:
        """Safe JS <-> Native macOS bridge exposed as window.pywebview.api."""

        def get_app_info(self) -> dict[str, Any]:
            return {
                "desktop": True,
                "frozen": bool(getattr(sys, "frozen", False)),
                "platform": platform.system(),
                "port": state.port,
                "url": url.split("?", 1)[0],
                "cwd": str(state.cwd),
            }

        def pick_workspace(self) -> dict[str, Any]:
            w = win_ref.get("win")
            if w is None:
                return {"ok": False, "error": "Window not ready"}
            try:
                folder_type = getattr(webview, "FOLDER_DIALOG", None)
                if folder_type is None and hasattr(webview, "FileDialog"):
                    folder_type = webview.FileDialog.FOLDER
                picked = w.create_file_dialog(folder_type, directory=str(state.cwd))
            except Exception as e:
                return {"ok": False, "error": str(e)}
            if not picked:
                return {"ok": False, "cancelled": True}
            folder = Path(picked[0] if isinstance(picked, (list, tuple)) else str(picked)).expanduser().resolve()
            if not folder.is_dir():
                return {"ok": False, "error": f"Invalid folder: {folder}"}
            state.cwd = folder
            if getattr(state, "snapshots", None) is not None:
                state.snapshots.cwd = folder
            if getattr(state, "preview_mgr", None) is not None:
                state.preview_mgr.cwd = folder
            _save_desktop_state({"last_workspace": str(folder)})
            _write_runtime_state(state.port, url, state.cwd, mode="desktop")
            try:
                w.set_title(f"LocalKoder — {folder.name}")
            except Exception:
                pass
            return {"ok": True, "cwd": str(folder), "name": folder.name}

        def install_cli(self) -> dict[str, Any]:
            return install_cli_command()

        def install_all_agent_plugins(self) -> dict[str, Any]:
            return install_plugin_target("all")

        def open_in_browser(self) -> dict[str, Any]:
            webbrowser.open(url)
            return {"ok": True, "url": url}

    bridge = DesktopBridge()

    def _eval_js(code: str) -> None:
        w = win_ref.get("win")
        if w is not None:
            try:
                w.evaluate_js(code)
            except Exception:
                pass

    def _menu_open_workspace() -> None:
        res = bridge.pick_workspace()
        if res.get("ok"):
            name = json.dumps(res.get("name") or "")
            _eval_js(f"if(typeof showToast==='function')showToast('Workspace switched to '+{name},'ok');if(typeof refreshHeader==='function')refreshHeader();location.reload();")

    def _menu_new_chat() -> None:
        _eval_js("if(typeof newChat==='function')newChat();")

    def _menu_open_browser() -> None:
        webbrowser.open(url)

    def _menu_open_models() -> None:
        _eval_js("if(typeof openModelModal==='function')openModelModal('all');")

    def _menu_open_compute() -> None:
        _eval_js("if(typeof openComputeModal==='function')openComputeModal();")

    def _menu_open_studio() -> None:
        _eval_js("if(typeof openPluginsStore==='function')openPluginsStore('studio');")

    def _menu_open_tunnel() -> None:
        _eval_js("if(typeof openTunnelModal==='function')openTunnelModal();")

    def _menu_install_cli() -> None:
        res = install_cli_command()
        msg = json.dumps(res.get("note") or res.get("error") or "Done")
        kind = "'ok'" if res.get("ok") else "'err'"
        _eval_js(f"if(typeof showToast==='function')showToast({msg},{kind});")

    def _menu_install_plugins() -> None:
        res = install_plugin_target("all")
        msg = json.dumps(
            f"Installed LocalKoder plugin into {len(res.get('installed') or [])} AI agents!"
            if res.get("ok")
            else str(res.get("error") or "Install failed")
        )
        kind = "'ok'" if res.get("ok") else "'err'"
        _eval_js(f"if(typeof showToast==='function')showToast({msg},{kind});")

    def _menu_reload() -> None:
        _eval_js("location.reload();")

    window = webview.create_window(
        title=f"LocalKoder — {state.cwd.name}",
        url=url,
        js_api=bridge,
        width=1440,
        height=920,
        min_size=(960, 640),
        resizable=True,
        background_color="#090d16",
        text_select=True,
    )
    win_ref["win"] = window

    def _focus_window() -> None:
        w = win_ref.get("win")
        if w is not None:
            for fn_name in ("restore", "show"):
                fn = getattr(w, fn_name, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:
                        pass
        if platform.system() == "Darwin":
            try:
                from AppKit import NSApplication  # type: ignore

                NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
            except Exception:
                try:
                    subprocess.run(
                        [
                            "osascript",
                            "-e",
                            f'tell application "System Events" to set frontmost of first process whose unix id is {os.getpid()} to true',
                        ],
                        capture_output=True,
                        timeout=2,
                    )
                except Exception:
                    pass

    state._focus_cb = _focus_window  # type: ignore[attr-defined]

    # Inject a subtle clickable Workspace Folder switcher pill in the header when inside the native desktop app
    def _on_loaded() -> None:
        ws_name = json.dumps(state.cwd.name)
        _eval_js(
            f"""(function(){{
              if(document.getElementById('lkDesktopWsBtn')) return;
              const topbar = document.querySelector('.topbar-left') || document.querySelector('header') || document.querySelector('.hdr-l');
              if(!topbar) return;
              const b = document.createElement('button');
              b.id = 'lkDesktopWsBtn';
              b.title = 'Switch Workspace Folder (File → Open Workspace Folder)';
              b.style.cssText = 'margin-left:8px;padding:4px 10px;border-radius:8px;border:1px solid rgba(148,163,184,.28);background:rgba(15,23,42,.72);color:#cbd5e1;font:600 12px/1.2 system-ui,sans-serif;cursor:pointer;display:inline-flex;align-items:center;gap:5px;';
              b.textContent = '📁 ' + {ws_name};
              b.onclick = async () => {{
                if(!window.pywebview || !window.pywebview.api) return;
                const r = await window.pywebview.api.pick_workspace();
                if(r && r.ok){{ b.textContent = '📁 ' + r.name; location.reload(); }}
              }};
              topbar.appendChild(b);
            }})();"""
        )

    try:
        window.events.loaded += _on_loaded
    except Exception:
        pass

    menus = []
    try:
        import webview.menu as wm  # type: ignore

        menus = [
            wm.Menu("File", [
                wm.MenuAction("Open Workspace Folder…", _menu_open_workspace),
                wm.MenuAction("New Chat", _menu_new_chat),
                wm.MenuSeparator(),
                wm.MenuAction("Open in Default Browser", _menu_open_browser),
            ]),
            wm.Menu("Studio", [
                wm.MenuAction("Models & Local LLMs", _menu_open_models),
                wm.MenuAction("Hardware Compute Benchmark", _menu_open_compute),
                wm.MenuAction("Studio Pro (RAG · Swarms · Egress)", _menu_open_studio),
                wm.MenuAction("Phone / Remote Tunnel (QR)", _menu_open_tunnel),
            ]),
            wm.Menu("Tools", [
                wm.MenuAction("Install 'lk' CLI Command in PATH…", _menu_install_cli),
                wm.MenuAction("Install Plugin into All 6 AI Agents", _menu_install_plugins),
                wm.MenuSeparator(),
                wm.MenuAction("Reload Window", _menu_reload),
            ]),
        ]
    except Exception:
        menus = []

    try:
        webview.start(
            menu=menus if menus else None,
            debug=debug,
            private_mode=False,
        )
    finally:
        for _stop_fn in (
            _clear_runtime_state,
            state.tunnel_mgr.stop,
            get_dynamic_mcp_registry().stop_all,
            state.preview_mgr.stop,
            get_mlx_stt_manager().stop,
            srv.shutdown,
            srv.server_close,
        ):
            try:
                _stop_fn()
            except BaseException:
                pass
        if cleanup_on_exit:
            try:
                evict_local_models(wait=True, timeout_s=4.0)
            except BaseException:
                pass
        release_desktop_singleton_lock(singleton_lock)
    return 0


def handle_app_cli(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="lk app",
        description="Launch LocalKoder as a native lightweight desktop app (~55 MB RAM, dynamic free port)",
    )
    ap.add_argument("workspace", nargs="?", default=None, help="Workspace folder to open (optional)")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=None, help="Preferred port (dynamically chooses free port if busy)")
    ap.add_argument("-m", "--model", default=None, help="Initial model")
    ap.add_argument("--api", default=None, help="Explicit OpenAI-compatible API base URL")
    ap.add_argument("--yolo", action="store_true", help="Auto-approve all agent tools")
    ap.add_argument("--ask", action="store_true", help="Ask approval before every mutating tool")
    ap.add_argument("--sandbox", default="workspace", choices=["workspace", "offline", "off"])
    ap.add_argument("--resume", default="", help="Resume a saved session id")
    ap.add_argument("--keep-models", action="store_true", help="Keep local model servers running after closing app")
    ap.add_argument("--tunnel", nargs="?", const="auto", default="", help="Start secure phone/remote tunnel")
    ap.add_argument("--install-cli", action="store_true", help="Install `lk` CLI wrapper into PATH and exit")
    ap.add_argument("--debug", action="store_true", help="Enable WebView developer inspector")
    ns = ap.parse_args(argv)

    if ns.install_cli:
        res = install_cli_command()
        print(res.get("note") or res.get("error") or json.dumps(res))
        return 0 if res.get("ok") else 1

    perm_mode = "yolo" if ns.yolo else ("ask" if ns.ask else "auto")
    return launch_desktop_app(
        cwd=ns.workspace,
        host=ns.host,
        port=ns.port,
        api_base=ns.api or "",
        model=ns.model or "",
        perm_mode=perm_mode,
        sandbox=ns.sandbox,
        resume_session=ns.resume,
        cleanup_on_exit=not bool(ns.keep_models),
        tunnel=ns.tunnel or "",
        debug=bool(ns.debug),
    )


def app_main() -> None:
    """Unified entry point for the PyInstaller LocalKoder.app bundle (Desktop GUI + Full CLI)."""
    try:
        if _should_run_cli_mode(sys.argv):
            # Strip Finder -psn_* if present
            sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:] if not a.startswith("-psn_")]
            from localcoder.cli import main as cli_main

            cli_main()
            return

        clean_args = [a for a in sys.argv[1:] if not a.startswith("-psn_")]
        if clean_args and clean_args[0] == "app":
            clean_args = clean_args[1:]
        raise SystemExit(handle_app_cli(clean_args))
    except SystemExit:
        raise
    except BaseException as exc:
        import traceback

        log_path = Path.home() / ".localkoder" / "desktop.log"
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(traceback.format_exc(), encoding="utf-8")
        except Exception:
            pass
        if getattr(sys, "frozen", False) and not _should_run_cli_mode(sys.argv):
            try:
                import subprocess

                msg = f"LocalKoder failed to start: {exc}\n\nSee {log_path}".replace('"', "'")
                subprocess.run(
                    ["osascript", "-e", f'display dialog "{msg}" buttons {{"OK"}} default button 1 with icon stop with title "LocalKoder"'],
                    timeout=10,
                )
            except Exception:
                pass
        raise


if __name__ == "__main__":
    app_main()
