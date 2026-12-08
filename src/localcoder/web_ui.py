"""Ultra-lightweight (~42 MB RAM) agentic multimodal Web Studio for LK · LocalKoder v0.5.

Zero Electron, zero Node.js, zero external CDN dependencies (works 100% offline in airplane mode).
Supports:
  - Image & Scanner/Medical image input (drag-drop, file pick, Cmd+V paste -> base64 image_url)
  - Video input (inline HTML5 player + automatic ffmpeg keyframe extraction for ANY vision model)
  - Audio input (inline HTML5 player + live mic recording + native input_audio + whisper-cli fallback)
  - Rich Markdown + syntax blocks + 1-click sandboxed live HTML/SVG artifact preview pane
  - Live SSE streaming agentic loop (thinking drawer, tool cards w/ diffs, bash, clinical calculators,
    and safe OpenLocalVideos / `openlocal-media` image/audio/video generation)
  - Full Google Gemma 4 / MedGemma 2 / Gemma 3 + Qwen + online HF search + quant fit + Modal/RunPod
  - Live GPU / Memory Bandwidth / Wired RAM / Swap / Pressure telemetry pill
"""
from __future__ import annotations

import base64
import difflib
import io
import json
import mimetypes
import os
import re
import secrets
import shlex
import copy
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from localcoder.engine.catalog import (
    discover_live_local_models,
    fetch_hf_trending_models,
    find_best_online_quants,
    get_compatibility_leaderboard,
    get_media_compatibility,
    list_picker_entries,
    parse_model_spec,
    parse_params_from_repo,
    search_hf_gguf,
    search_hf_models,
    survey_hf_quants,
)
from localcoder.engine.hardware import (
    build_optimal_launch_cmd,
    capture_local_server_cmd,
    evict_local_models,
    get_hardware_profile,
    get_live_memory,
    pick_free_port,
    probe_active_download_bytes,
)
from localcoder.engine.harness import (
    CheckpointManager,
    CronStore,
    FallbackStore,
    MemoryStore,
    SkillCatalog,
    expand_at_file_mentions,
    run_scoped_subagent,
)
from localcoder.engine.design_kit import GLB_4D_VIEWER_JS, PRO_DESIGN_CSS
from localcoder.engine.monitor import collect_live_snapshot
from localcoder.engine.preview import (
    PreviewServerManager,
    get_plugins_status,
    install_plugin_target,
    serve_file_with_range,
)
from localcoder.engine.timings import (
    MEDIA_MODEL_CATALOG,
    estimate_eta,
    estimate_swap_plan,
    format_duration_human,
    get_device_timing_profile,
    normalize_model_key,
    record_timing,
)
from localcoder.engine.compute import (
    connect_all_in_one_url,
    deploy_all_in_one_stack,
    get_compute_profile,
    run_local_compute_benchmark,
    save_and_verify_provider_credentials,
    save_compute_profile,
)
from localcoder.engine.plugins import (
    discover_cross_agent_skills,
    discover_host_agent_plugins,
    get_dynamic_mcp_registry,
    import_discovered_skill,
    import_universal_plugin,
    install_curated_connector,
    toggle_or_remove_mcp_server,
    upsert_custom_mcp_server,
)
from localcoder.engine.studio3d import (
    capture_blender_live_state,
    control_blender_viewport,
    detect_3d_capabilities,
    export_blender_glb,
    import_glb_into_blender,
    launch_blender_app,
    pick_blender_object,
    run_blender_code_live,
    run_image_to_3d,
)
from localcoder.engine.rag import get_rag_status, index_workspace_rag, query_workspace_rag
from localcoder.engine.realtime_voice import (
    get_realtime_status,
    run_realtime_sms,
    run_realtime_voice_turn,
)
from localcoder.engine.swarm import (
    check_and_merge_swarm,
    cleanup_swarm,
    create_worktree_swarm,
    list_swarms,
)
from localcoder.engine.sysmap import build_system_map
from localcoder.engine.director import (
    approve_storyboard_and_export_orb,
    create_storyboard_plan,
    list_director_projects,
)
from localcoder.engine.egress import (
    check_egress_allowed,
    get_egress_policy,
    save_egress_policy,
    try_tier1_reflex,
)
from localcoder.engine.studio_extras import (
    lesson_pearl_action,
    manage_cast_library,
    run_self_improve_diagnose,
    self_improve_status,
    set_codebase_lock,
    upscale_media_file,
)
from localcoder.engine.tunnel import TunnelManager, qr_to_terminal
from localcoder.engine.voice import (
    MLX_STT_PRESETS,
    get_mlx_stt_manager,
    get_voice_capabilities,
    get_voice_config,
    get_voice_usage,
    save_voice_config,
    synthesize_speech,
    transcribe_audio,
)
from localcoder.engine.wordpress import (
    get_wp_status,
    wp_connect,
    wp_list_content,
    wp_site_info,
    wp_update_site,
    wp_upload_media,
    wp_upsert_page,
)
from localcoder.engine.remote_gpu import (
    compute_remote_guard,
    delete_custom_cloud_model,
    get_credential,
    get_media_policy,
    get_remote_status,
    get_spending_limits,
    list_custom_cloud_models,
    list_remote_media_presets,
    modal_connect,
    modal_deploy_llm,
    modal_deploy_media,
    remote_generate_media,
    route_media_decision,
    runpod_launch,
    runpod_launch_media,
    save_credential,
    save_custom_cloud_model,
    save_media_policy,
    save_spending_limits,
    stop_all_remote,
)
from localcoder.engine.stack import get_active_llm, load_stack
from localcoder.engine.remote_host import (
    COMPUTE_ONLY_GET_PATHS,
    COMPUTE_ONLY_POST_PATHS,
    MAX_JSON_BODY_BYTES,
    ServerSecurityGuard,
    connect_remote_host,
    detect_lan_ip,
    disconnect_remote_host,
    get_connected_remote_host,
    get_or_create_server_key,
    is_safe_managed_workspace,
    key_fingerprint,
    ping_remote_host,
    read_audit_logs,
    revoke_server_keys,
)

# ---------------------------------------------------------------------------
# Workspace-safe path helper, macOS Seatbelt Sandbox & Persistent Sessions
# ---------------------------------------------------------------------------

WEB_SESSIONS_DIR = Path.home() / ".localcoder" / "web_sessions"
_SECRET_ENV_KEYS = (
    "RUNPOD_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "LOCALCODER_API_KEY",
)


def _scrubbed_env() -> dict[str, str]:
    """Strip cloud API credentials from agent shell subprocesses so untrusted code cannot leak keys."""
    return {k: v for k, v in os.environ.items() if k not in _SECRET_ENV_KEYS}


def _build_seatbelt_profile(cwd: Path, offline: bool = False, strict_home: bool = False) -> str:
    """Generate a hardened macOS Seatbelt (sandbox-exec) profile restricting writes to workspace + /tmp & hiding secrets."""
    home = str(Path.home().resolve())
    ws = str(cwd.resolve())
    lines = [
        "(version 1)",
        "(allow default)",
        # Deny all writes by default, then allowlist ONLY workspace, temp dirs, and /dev/null
        "(deny file-write*)",
        f'(allow file-write* (subpath "{ws}"))',
        '(allow file-write* (subpath "/tmp"))',
        '(allow file-write* (subpath "/private/tmp"))',
        '(allow file-write* (subpath "/var/folders"))',
        '(allow file-write* (subpath "/private/var/folders"))',
        '(allow file-write* (literal "/dev/null"))',
        '(allow file-write* (literal "/dev/tty"))',
        # Protect sensitive local credentials, keys, keychains & browser profiles from reads inside agent shell
        f'(deny file-read* (subpath "{home}/.ssh"))',
        f'(deny file-read* (subpath "{home}/.aws"))',
        f'(deny file-read* (subpath "{home}/.gnupg"))',
        f'(deny file-read* (subpath "{home}/.kube"))',
        f'(deny file-read* (subpath "{home}/Library/Keychains"))',
        f'(deny file-read* (subpath "{home}/Library/Application Support/Google/Chrome"))',
        f'(deny file-read* (subpath "{home}/Library/Application Support/Arc"))',
        f'(deny file-read* (subpath "{home}/Library/Application Support/Firefox"))',
        f'(deny file-read* (subpath "{home}/Library/Safari"))',
        f'(deny file-read* (literal "{home}/.localcoder/keys.json"))',
        f'(deny file-read* (literal "{home}/.localcoder/server_key.json"))',
        f'(deny file-read* (literal "{home}/.localcoder/server_audit.jsonl"))',
        f'(deny file-read* (literal "{home}/.modal.toml"))',
        f'(deny file-read* (literal "{home}/.netrc"))',
        f'(deny file-read* (literal "{home}/.npmrc"))',
        f'(deny file-read* (literal "{home}/.pypirc"))',
    ]
    if strict_home:
        for personal in ("Desktop", "Documents", "Downloads"):
            pdir = f"{home}/{personal}"
            if not (ws == pdir or ws.startswith(pdir + "/")):
                lines.append(f'(deny file-read* (subpath "{pdir}"))')
    if offline:
        lines.append("(deny network*)")
    return "\n".join(lines) + "\n"


def _run_shell_command(cwd: Path, cmd: str, *, timeout: int = 60, sandbox: str = "workspace") -> dict[str, Any]:
    """Execute a shell command with optional macOS Seatbelt sandboxing, secret scrubbing, and process-group kill."""
    env = _scrubbed_env()
    sb_mode = (sandbox or "workspace").lower()
    use_seatbelt = (
        sb_mode in ("workspace", "offline")
        and sys.platform == "darwin"
        and bool(shutil.which("sandbox-exec"))
    )
    if use_seatbelt:
        profile = _build_seatbelt_profile(cwd, offline=(sb_mode == "offline"), strict_home=(sb_mode == "offline"))
        argv: Any = ["sandbox-exec", "-p", profile, "/bin/sh", "-lc", cmd]
        use_shell = False
    else:
        argv = cmd
        use_shell = True

    proc = subprocess.Popen(
        argv,
        shell=use_shell,
        cwd=str(cwd),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            proc.kill()
        return {"ok": False, "error": f"Command timed out after {timeout}s", "sandbox": sb_mode}
    out = (out or "")[:8000]
    return {
        "ok": proc.returncode == 0,
        "exit_code": proc.returncode,
        "sandbox": f"seatbelt:{sb_mode}" if use_seatbelt else sb_mode,
        "output": out or f"(exit {proc.returncode})",
    }


class SessionStore:
    """Append-only JSONL persistent resumable session store (~/.localcoder/web_sessions)."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = (base_dir or WEB_SESSIONS_DIR).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, sid: str) -> Path:
        clean = re.sub(r"[^A-Za-z0-9_-]", "", sid or "")
        if not clean:
            raise ValueError("Invalid session id")
        return self.base_dir / f"{clean}.jsonl"

    def create(self, *, title: str = "New Chat", model: str = "", mode: str = "coding", cwd: str = "") -> dict[str, Any]:
        sid = f"s_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        meta = {
            "type": "meta",
            "id": sid,
            "title": title,
            "model": model,
            "mode": mode,
            "cwd": cwd,
            "created_at": int(time.time()),
            "updated_at": int(time.time()),
        }
        self._path(sid).write_text(json.dumps(meta) + "\n", encoding="utf-8")
        return meta

    def append_event(self, sid: str, event: dict[str, Any]) -> None:
        p = self._path(sid)
        if not p.is_file():
            self.create(title="Resumed Chat")
        rec = dict(event)
        rec.setdefault("ts", int(time.time()))
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def list_sessions(self, limit: int = 40) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in self.base_dir.glob("*.jsonl"):
            try:
                lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
                if not lines:
                    continue
                meta = json.loads(lines[0])
                msg_count = 0
                first_user = ""
                last_ts = int(meta.get("updated_at") or meta.get("created_at") or p.stat().st_mtime)
                for ln in lines[1:]:
                    try:
                        ev = json.loads(ln)
                    except Exception:
                        continue
                    if ev.get("ts"):
                        last_ts = max(last_ts, int(ev["ts"]))
                    if ev.get("type") == "message":
                        msg_count += 1
                        if ev.get("role") == "user" and not first_user:
                            first_user = str(ev.get("content") or "")[:64]
                title = first_user or meta.get("title") or p.stem
                out.append({
                    "id": meta.get("id") or p.stem,
                    "title": title,
                    "model": meta.get("model") or "",
                    "mode": meta.get("mode") or "coding",
                    "cwd": meta.get("cwd") or "",
                    "messages": msg_count,
                    "updated_at": last_ts,
                })
            except Exception:
                continue
        out.sort(key=lambda s: s["updated_at"], reverse=True)
        return out[:limit]

    def load(self, sid: str) -> dict[str, Any] | None:
        p = self._path(sid)
        if not p.is_file():
            return None
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        if not lines:
            return None
        meta = json.loads(lines[0])
        messages: list[dict[str, Any]] = []
        for ln in lines[1:]:
            try:
                ev = json.loads(ln)
                if ev.get("type") == "message":
                    messages.append(ev)
            except Exception:
                continue
        return {"meta": meta, "messages": messages}

    def delete(self, sid: str) -> bool:
        p = self._path(sid)
        if p.is_file():
            p.unlink()
            return True
        return False


def _safe_workspace_path(cwd: Path, rel: str) -> Path:
    root = cwd.resolve()
    cand = (root / (rel or "").lstrip("/")).resolve()
    if cand != root and root not in cand.parents:
        raise ValueError(f"Path escapes workspace: {rel}")
    return cand


_SKIP_SEARCH_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache"}


def _resolve_workspace_file(cwd: Path, rel: str) -> Path | None:
    """Resolve a workspace file cleanly; falls back to matching relative suffix inside cwd (e.g. templates/front-page.html -> wp-theme/templates/front-page.html)."""
    raw = (rel or "").strip()
    if not raw:
        return None
    root = cwd.resolve()
    if os.path.isabs(raw):
        cand = Path(raw).resolve()
        if cand != root and root not in cand.parents:
            raise PermissionError(f"Path outside workspace: {raw}")
        return cand if cand.is_file() else None

    exact = _safe_workspace_path(root, raw)
    if exact.is_file():
        return exact

    norm = raw.replace("\\", "/").lstrip("/")
    if not norm or ".." in Path(norm).parts:
        return None
    suffix = "/" + norm
    matches: list[tuple[int, Path]] = []
    for cur_dir, dirs, files in os.walk(root):
        cur_p = Path(cur_dir)
        rel_dir = cur_p.relative_to(root)
        depth = len(rel_dir.parts)
        dirs[:] = [
            d for d in dirs
            if d not in _SKIP_SEARCH_DIRS and not d.startswith(".orb-build-") and depth < 4
        ]
        for fname in files:
            fp = cur_p / fname
            rel_posix = fp.relative_to(root).as_posix()
            if rel_posix == norm or ("/" + rel_posix).endswith(suffix):
                matches.append((len(rel_posix), fp))
    if not matches:
        return None
    matches.sort(key=lambda t: t[0])
    chosen = matches[0][1].resolve()
    if chosen != root and root not in chosen.parents:
        return None
    return chosen if chosen.is_file() else None


def _render_preview_html_bytes(cwd: Path, file_path: Path, raw_bytes: bytes) -> bytes:
    """Prepare workspace HTML / WordPress FSE templates for clean live iframe rendering."""
    try:
        html = raw_bytes.decode("utf-8", errors="replace")
    except Exception:
        return raw_bytes
    root = cwd.resolve()
    rel = file_path.resolve().relative_to(root).as_posix()
    parent_rel = Path(rel).parent.as_posix()
    base_href = f"/preview/{parent_rel}/" if parent_rel and parent_rel != "." else "/preview/"

    # Strip WordPress FSE block wrapper comments (`<!-- wp:html -->`)
    html = re.sub(r"<!--\s*/?wp:[^>]*-->\s*", "", html)

    # Rewrite `/wp-content/themes/<slug>/...` to the workspace theme folder under `/preview/`
    theme_rel = ""
    parts = Path(rel).parts
    if "templates" in parts:
        idx = parts.index("templates")
        theme_rel = "/".join(parts[:idx])
    elif (root / "wp-theme").is_dir():
        theme_rel = "wp-theme"
    if theme_rel:
        theme_prefix = f"/preview/{theme_rel.strip('/')}/"
        html = re.sub(r"/wp-content/themes/[^/\"'\s>]+/", theme_prefix, html)

    # Inject <base> so relative CSS/JS/media resolve via /preview/ instead of /api/
    if "<base " not in html.lower():
        if re.search(r"<head[^>]*>", html, flags=re.IGNORECASE):
            html = re.sub(r"(<head[^>]*>)", rf'\1<base href="{base_href}">', html, count=1, flags=re.IGNORECASE)
        else:
            html = f'<!doctype html><html><head><meta charset="utf-8"><base href="{base_href}"></head><body>{html}</body></html>'
    return html.encode("utf-8")


def _optimize_image_to_data_url(raw_bytes: bytes, filename: str = "image.png", max_dim: int = 1536) -> dict[str, Any]:
    """Keep crisp detail (up to 1536px for scanner/medical text & radiographs) while capping payload size."""
    mime = mimetypes.guess_type(filename)[0] or "image/png"
    w, h = 0, 0
    out_bytes = raw_bytes
    out_mime = mime
    try:
        from PIL import Image  # type: ignore

        im = Image.open(io.BytesIO(raw_bytes))
        w, h = im.size
        if max(w, h) > max_dim or mime in ("image/tiff", "image/bmp"):
            im.thumbnail((max_dim, max_dim))
            w, h = im.size
            if im.mode not in ("RGB", "L"):
                im = im.convert("RGB")
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=90)
            out_bytes = buf.getvalue()
            out_mime = "image/jpeg"
    except Exception:
        pass
    b64 = base64.b64encode(out_bytes).decode("ascii")
    return {
        "kind": "image",
        "name": filename,
        "mime": out_mime,
        "width": w,
        "height": h,
        "size_kb": round(len(out_bytes) / 1024.0, 1),
        "data_url": f"data:{out_mime};base64,{b64}",
    }


def _extract_video_keyframes(video_path: Path, max_frames: int = 5) -> list[dict[str, Any]]:
    """Extract evenly spaced keyframes via ffmpeg so ANY vision model (Gemma 4 / MedGemma 2 / Qwen4) can analyze videos."""
    ff = shutil.which("ffmpeg")
    if not ff:
        return []
    frames: list[dict[str, Any]] = []
    # Probe duration cleanly
    dur = 5.0
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            out = subprocess.check_output(
                [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(video_path)],
                text=True,
                timeout=5,
            ).strip()
            if out:
                dur = max(0.5, float(out))
        except Exception:
            pass

    with tempfile.TemporaryDirectory() as tmp:
        fps_expr = max(0.15, min(2.0, max_frames / max(dur, 0.5)))
        out_pat = str(Path(tmp) / "frame_%02d.jpg")
        try:
            subprocess.run(
                [ff, "-nostdin", "-y", "-i", str(video_path), "-vf", f"fps={fps_expr:.3f},scale=1024:-2", "-frames:v", str(max_frames), "-q:v", "3", out_pat],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=25,
                check=False,
            )
        except Exception:
            return []
        for idx, fp in enumerate(sorted(Path(tmp).glob("frame_*.jpg"))[:max_frames], 1):
            b = fp.read_bytes()
            frames.append({
                "index": idx,
                "data_url": "data:image/jpeg;base64," + base64.b64encode(b).decode("ascii"),
            })
    return frames


def _transcribe_audio_fallback(audio_path: Path) -> str:
    """Optional local whisper-cli transcript fallback when active model doesn't accept native input_audio."""
    wbin = shutil.which("whisper-cli")
    if not wbin:
        return ""
    # Look for any ggml whisper model in common local paths
    model_path = None
    for cand in (
        Path.home() / ".localcoder/whisper/ggml-base.bin",
        Path.home() / ".localcoder/whisper/ggml-small.bin",
        Path.home() / ".cache/whisper/ggml-base.bin",
    ):
        if cand.is_file():
            model_path = cand
            break
    if not model_path:
        return ""
    wav_path = audio_path
    tmp_wav = None
    if audio_path.suffix.lower() != ".wav" and shutil.which("ffmpeg"):
        tmp_wav = Path(tempfile.mktemp(suffix=".wav"))
        subprocess.run(
            [shutil.which("ffmpeg"), "-nostdin", "-y", "-i", str(audio_path), "-ar", "16000", "-ac", "1", str(tmp_wav)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )
        if tmp_wav.is_file():
            wav_path = tmp_wav
    try:
        res = subprocess.run([wbin, "-m", str(model_path), "-f", str(wav_path), "--no-timestamps"], capture_output=True, text=True, timeout=30)
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip() and not ln.startswith("[")]
        return " ".join(lines).strip()
    except Exception:
        return ""
    finally:
        if tmp_wav and tmp_wav.exists():
            tmp_wav.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Deterministic Agentic Tools (coding + clinical calculators + openlocal-media)
# ---------------------------------------------------------------------------

def _clinical_score_calc(args: dict[str, Any]) -> dict[str, Any]:
    """Deterministic clinical calculators for MedGemma 2 GDE research/workflow demos (non-diagnostic)."""
    calc = str(args.get("calculator") or "").lower().strip()
    disclaimer = "Research & educational demo only — not for clinical diagnosis or patient-care decisions."
    if calc == "bmi":
        w = float(args.get("weight_kg") or 0)
        h_cm = float(args.get("height_cm") or 0)
        if w <= 0 or h_cm <= 0:
            return {"error": "Provide positive weight_kg and height_cm"}
        bmi = round(w / ((h_cm / 100.0) ** 2), 1)
        cat = "underweight" if bmi < 18.5 else ("normal" if bmi < 25 else ("overweight" if bmi < 30 else "obesity"))
        return {"calculator": "BMI", "value": bmi, "category": cat, "disclaimer": disclaimer}
    if calc == "egfr":
        # 2021 CKD-EPI race-free creatinine equation
        scr = float(args.get("creatinine_mg_dl") or 0)
        age = float(args.get("age") or 0)
        sex = str(args.get("sex") or "female").lower()
        if scr <= 0 or age <= 0:
            return {"error": "Provide positive creatinine_mg_dl and age"}
        is_f = sex.startswith("f")
        k = 0.7 if is_f else 0.9
        a = -0.241 if is_f else -0.302
        egfr = 142.0 * (min(scr / k, 1.0) ** a) * (max(scr / k, 1.0) ** -1.200) * (0.9938 ** age) * (1.012 if is_f else 1.0)
        return {"calculator": "CKD-EPI 2021 eGFR", "value_ml_min_1_73m2": round(egfr, 1), "disclaimer": disclaimer}
    if calc == "curb65":
        score = sum(
            1 for k in ("confusion", "bun_gt_19", "rr_ge_30", "low_bp", "age_ge_65")
            if bool(args.get(k))
        )
        risk = "low (0-1)" if score <= 1 else ("moderate (2)" if score == 2 else "high (3-5)")
        return {"calculator": "CURB-65", "score": score, "risk_stratum": risk, "disclaimer": disclaimer}
    if calc == "cha2ds2_vasc":
        score = (
            (1 if args.get("chf") else 0)
            + (1 if args.get("hypertension") else 0)
            + (2 if args.get("age_ge_75") else (1 if args.get("age_65_74") else 0))
            + (1 if args.get("diabetes") else 0)
            + (2 if args.get("stroke_tia") else 0)
            + (1 if args.get("vascular") else 0)
            + (1 if args.get("female") else 0)
        )
        return {"calculator": "CHA2DS2-VASc", "score": score, "disclaimer": disclaimer}
    return {"error": f"Unknown calculator '{calc}'. Supported: bmi, egfr, curb65, cha2ds2_vasc"}


MEDIA_ETA_FILE = Path.home() / ".localcoder" / "media_eta.json"

# Empirically tested per-model ETA benchmarks (calibrated on M4 Pro 24GB; auto-updated from real runs!)
MEDIA_MODEL_BENCHMARKS: dict[str, list[dict[str, Any]]] = {
    "image": [
        {
            "id": "klein-4b",
            "label": "FLUX.2 Klein 4B (Q4)",
            "target": "local",
            "eta_cold_s": 95,
            "eta_warm_s": 18,
            "peak_gb": 13.9,
            "wipe_gb": 4.3,
            "badge": "Fast · Local $0",
            "notes": "Measured 94.5s cold / ~18s warm (1024×576) · auto-wipes 4.3G cache",
        },
        {
            "id": "klein-9b",
            "label": "FLUX.2 Klein 9B (Q4)",
            "target": "local",
            "eta_cold_s": 160,
            "eta_warm_s": 34,
            "peak_gb": 16.4,
            "wipe_gb": 8.6,
            "badge": "High Detail · Local $0",
            "notes": "Higher photorealism & typography · tighter on 24G (Safe Swap recommended)",
        },
        {
            "id": "remote",
            "label": "Remote GPU (Modal / RunPod)",
            "target": "remote",
            "eta_cold_s": 12,
            "eta_warm_s": 8,
            "peak_gb": 0.0,
            "wipe_gb": 0.0,
            "badge": "0 Mac RAM · Keeps LLM Hot",
            "notes": "Delegates image gen off your Mac — zero swap, zero LLM reload",
        },
    ],
    "video": [
        {
            "id": "ltx-2.5-22b",
            "label": "LTX-2.5 22B Distilled Q4 (MLX)",
            "target": "local",
            "eta_cold_s": 210,
            "eta_warm_s": 75,
            "peak_gb": 17.2,
            "wipe_gb": 14.5,
            "badge": "3s 832×480 · Local $0",
            "notes": "Heavy video model — Safe GPU Swap strongly recommended on 24G Macs",
        },
        {
            "id": "remote",
            "label": "Remote GPU (Modal L40S / RunPod)",
            "target": "remote",
            "eta_cold_s": 35,
            "eta_warm_s": 22,
            "peak_gb": 0.0,
            "wipe_gb": 0.0,
            "badge": "Fast · 0 Mac RAM",
            "notes": "Delegates video generation to 48GB cloud GPU while keeping your LLM hot",
        },
    ],
    "music": [
        {
            "id": "sa3-sm-music",
            "label": "Stable Audio 3 Small Music (Pure MLX)",
            "target": "local",
            "eta_cold_s": 18,
            "eta_warm_s": 3,
            "peak_gb": 5.7,
            "wipe_gb": 2.1,
            "badge": "Ultra-Fast · 5.7G",
            "notes": "18s stereo looping soundtrack on Apple Silicon MLX (zero memory pressure on 24G)",
        },
        {
            "id": "acestep-1.5-turbo",
            "label": "ACE-Step 1.5 Turbo (MIT · MLX)",
            "target": "local",
            "eta_cold_s": 38,
            "eta_warm_s": 16,
            "peak_gb": 6.8,
            "wipe_gb": 3.2,
            "badge": "Fast · MIT",
            "notes": "10s stereo soundtrack on Apple Silicon MLX",
        },
        {
            "id": "sa3-medium",
            "label": "Stable Audio 3 Medium (MLX)",
            "target": "local",
            "eta_cold_s": 52,
            "eta_warm_s": 24,
            "peak_gb": 8.5,
            "wipe_gb": 4.0,
            "badge": "Rich Stereo",
            "notes": "Higher musical fidelity · ~8.5G peak wired GPU",
        },
        {
            "id": "remote",
            "label": "Remote GPU Audio Worker",
            "target": "remote",
            "eta_cold_s": 14,
            "eta_warm_s": 9,
            "peak_gb": 0.0,
            "wipe_gb": 0.0,
            "badge": "0 Mac RAM",
            "notes": "Runs on configured Remote GPU endpoint",
        },
    ],
    "sfx": [
        {
            "id": "sa3-sm-sfx",
            "label": "Stable Audio 3 Small-SFX (MLX)",
            "target": "local",
            "eta_cold_s": 16,
            "eta_warm_s": 7,
            "peak_gb": 3.8,
            "wipe_gb": 1.4,
            "badge": "Ultra-Fast · 3.8G",
            "notes": "3s sound effects locally in seconds",
        },
        {
            "id": "remote",
            "label": "Remote GPU SFX Worker",
            "target": "remote",
            "eta_cold_s": 10,
            "eta_warm_s": 6,
            "peak_gb": 0.0,
            "wipe_gb": 0.0,
            "badge": "0 Mac RAM",
            "notes": "Runs on configured Remote GPU endpoint",
        },
    ],
}


def _load_media_eta_history() -> dict[str, float]:
    if not MEDIA_ETA_FILE.is_file():
        return {}
    try:
        d = json.loads(MEDIA_ETA_FILE.read_text(encoding="utf-8"))
        return {str(k): float(v) for k, v in d.items()} if isinstance(d, dict) else {}
    except Exception:
        return {}


def _record_media_eta(model_id: str, seconds: float, task: str = "", peak_gb: float = 0.0) -> None:
    if not model_id or seconds <= 1.0 or seconds > 1800:
        return
    # Record into the unified on-device timing profiler (task-specific AND bare model key)
    if task:
        record_timing("media", f"{model_id}:{task}", seconds, gpu_gb=peak_gb)
    record_timing("media", model_id, seconds, gpu_gb=peak_gb)
    hist = _load_media_eta_history()
    prev = hist.get(model_id)
    hist[model_id] = round(seconds if prev is None else (prev * 0.5 + seconds * 0.5), 1)
    try:
        MEDIA_ETA_FILE.parent.mkdir(parents=True, exist_ok=True)
        MEDIA_ETA_FILE.write_text(json.dumps(hist, indent=2) + "\n", encoding="utf-8")
    except Exception:
        pass


def _get_media_options(
    kind: str = "image",
    *,
    task: str = "",
    count: int = 1,
    llm_model: str = "",
    safe_swap: bool = True,
    seconds_clip: int = 3,
) -> list[dict[str, Any]]:
    """Return tested models + calibrated on-device / hardware+quant ETAs + live GPU headroom advice."""
    k = "image" if kind in ("image", "edit_image") else ("video" if kind in ("video", "video_i2v", "video_t2v") else ("music" if kind == "music" else "sfx"))
    eff_task = task or (kind if kind in ("image", "edit_image", "video_i2v", "video_t2v", "music", "sfx") else k)
    mod_norm = "audio" if k in ("music", "sfx") else k
    stack = load_stack()
    remote_slot = stack.get(mod_norm) if isinstance(stack.get(mod_norm), dict) else {}
    has_remote = bool(remote_slot and remote_slot.get("url"))
    has_local = bool(shutil.which("openlocal-media"))
    hw = get_hardware_profile()
    mem = get_live_memory()
    budget_gb = float(hw.get("gpu_budget_gb") or 17.8)
    wired_gb = float(mem.get("wired_gib") or 0.0)
    swap_gb = float(mem.get("swap_gib") or 0.0)
    free_gpu = max(0.0, round(budget_gb - wired_gb, 1))
    tight_mem = (swap_gb >= 1.8) or (free_gpu < 6.0)

    out: list[dict[str, Any]] = []
    for base in MEDIA_MODEL_BENCHMARKS.get(k, MEDIA_MODEL_BENCHMARKS["image"]):
        row = dict(base)
        mid = row["id"]
        is_rem = row["target"] == "remote"
        cat_meta = MEDIA_MODEL_CATALOG.get(
            ("remote-video" if k == "video" else ("remote-audio" if k in ("music", "sfx") else "remote-image")) if is_rem else mid,
            {},
        )
        row["quant"] = str(cat_meta.get("quant") or ("Cloud FP8" if is_rem else "Q4"))
        row["task"] = eff_task
        plan = estimate_swap_plan(
            llm_model=llm_model or "local-llm",
            media_model=mid,
            media_task=eff_task,
            count=max(1, int(count)),
            seconds_clip=seconds_clip,
            safe_swap=(safe_swap and not is_rem),
            is_remote=is_rem,
        )
        row["eta_s"] = int(round(plan["generate_s"]))
        row["eta_human"] = format_duration_human(plan["generate_s"])
        row["swap_total_s"] = int(round(plan["total_s"]))
        row["swap_total_human"] = plan["total_human"]
        row["swap_summary"] = plan["summary"]
        row["eta_measured"] = plan["generate_source"] == "measured"
        row["eta_samples"] = int(plan.get("generate_samples") or 0)
        row["pressure_factor"] = plan["pressure_factor"]
        row["pressure_note"] = plan["pressure_note"]
        row["available"] = has_remote if is_rem else has_local
        row["remote_connected"] = has_remote
        row["remote_backend"] = str(remote_slot.get("backend") or "") if has_remote else ""
        row["needs_swap"] = (not is_rem) and (row["peak_gb"] > free_gpu or swap_gb >= 1.5)
        row["recommended"] = (is_rem and has_remote and tight_mem) or (
            (not is_rem) and mid == MEDIA_MODEL_BENCHMARKS[k][0]["id"] and not (has_remote and tight_mem)
        )
        out.append(row)
    return out


def _run_openlocal_media(cwd: Path, spec: dict[str, Any]) -> dict[str, Any]:
    """Invoke `openlocal-media make --background --json -` safely (one job at a time, never overlapping)."""
    bin_path = shutil.which("openlocal-media")
    if not bin_path:
        return {"ok": False, "error": "openlocal-media CLI not found on PATH. Install OpenLocalVideos or configure a Modal media endpoint via `lc remote modal`."}
    # Normalize relative output paths into workspace `media/` folder
    media_dir = cwd / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    clean_spec: dict[str, Any] = {}
    for key in ("images", "sfx", "music", "videos"):
        items = spec.get(key)
        if not isinstance(items, list) or not items:
            continue
        fixed = []
        for idx, it in enumerate(items):
            if not isinstance(it, dict):
                continue
            row = dict(it)
            out_p = row.get("out") or row.get("output")
            if not out_p:
                ext = ".png" if key == "images" else (".mp4" if key == "videos" else ".wav")
                out_p = str(media_dir / f"{key}_{int(time.time())}_{idx}{ext}")
            elif not os.path.isabs(str(out_p)):
                out_p = str(_safe_workspace_path(cwd, str(out_p)))
            row["out"] = out_p
            fixed.append(row)
        if fixed:
            clean_spec[key] = fixed
    if not clean_spec:
        return {"ok": False, "error": "Empty media spec (provide images, sfx, music, or videos array)."}
    try:
        proc = subprocess.run(
            [bin_path, "make", "--json", "-", "--background"],
            input=json.dumps(clean_spec),
            capture_output=True,
            text=True,
            timeout=25,
        )
        out_txt = (proc.stdout or proc.stderr or "").strip()
        try:
            data = json.loads(out_txt)
        except Exception:
            data = {"ok": proc.returncode == 0, "raw": out_txt}
        data["spec"] = clean_spec
        return data
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _check_openlocal_media_status(job_id: str) -> dict[str, Any]:
    bin_path = shutil.which("openlocal-media")
    if not bin_path:
        return {"ok": False, "error": "openlocal-media not found"}
    try:
        proc = subprocess.run([bin_path, "status", job_id], capture_output=True, text=True, timeout=10)
        return json.loads((proc.stdout or "{}").strip() or "{}")
    except Exception as e:
        return {"ok": False, "error": str(e)}


AGENT_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in the current workspace directory.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string", "default": "."}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file in the workspace (up to 12000 chars).",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file in the workspace (HTML, Python, JS, Markdown, etc.).",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact string in an existing workspace file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}},
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command in the workspace and return stdout/stderr + exit code.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}, "timeout": {"type": "integer", "default": 60}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_media",
            "description": "Generate images (FLUX.2 Klein 4B/9B), real AI videos & Image-to-Video animation (LTX-2.5 22B I2VA / Remote Wan 2.2 / LTX-2.3), SFX, or music (ACE-Step 1.5 Turbo / SA3) locally with Safe GPU Swap or delegated to a Remote GPU. To animate an existing image ('make it move'), set kind='video' AND source_image='<path>'! Also supports a cohesive multi-asset batch (`items` + shared `style_prefix`) in ONE single GPU swap.",
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["image", "sfx", "music", "video"]},
                    "prompt": {"type": "string", "description": "Visual/motion/audio prompt (for I2V, describe the motion & camera movement)."},
                    "source_image": {
                        "type": "string",
                        "description": "For Image-to-Video (kind='video'): path to an existing image (e.g. media/fish.png) to animate with real AI motion (LTX-2.5 I2VA).",
                    },
                    "extend_from": {
                        "type": "string",
                        "description": "For Video Extend (kind='video'): path to an existing video clip to continue forward.",
                    },
                    "seconds": {
                        "type": "integer",
                        "description": "Optional duration in seconds (2-8 for video, default 3).",
                    },
                    "model": {
                        "type": "string",
                        "description": "Optional model override: klein-4b, klein-9b, ltx-2.5-22b, sa3-sm-music, acestep-1.5-turbo, sa3-medium, sa3-sm-sfx, or remote. Leave empty to let the user's policy / chooser decide.",
                    },
                    "filename": {"type": "string", "description": "Optional relative path like media/hero.png or media/fish_anim.mp4"},
                    "style_prefix": {
                        "type": "string",
                        "description": "Shared visual/audio style bible prepended to every prompt in `items` for cohesive pages, decks, or games.",
                    },
                    "items": {
                        "type": "array",
                        "description": "Optional batch list to generate MULTIPLE related images/audio/video in ONE single GPU swap (much faster & cohesive!).",
                        "items": {
                            "type": "object",
                            "properties": {
                                "kind": {"type": "string", "enum": ["image", "sfx", "music", "video"]},
                                "prompt": {"type": "string"},
                                "source_image": {"type": "string"},
                                "filename": {"type": "string"},
                                "model": {"type": "string"},
                                "seconds": {"type": "integer"},
                            },
                            "required": ["kind", "prompt"],
                        },
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_image",
            "description": "Edit an existing workspace image using a local image-edit model (Qwen-Image-Edit / openlocal-media) or configured remote Modal/RunPod image-edit endpoint.",
            "parameters": {
                "type": "object",
                "properties": {
                    "source_image": {"type": "string", "description": "Relative path to input image (e.g. media/scene1.png)"},
                    "instruction": {"type": "string", "description": "Editing instruction (e.g. 'change sky to neon sunset, keep car sharp')"},
                    "out": {"type": "string", "description": "Output image path (e.g. media/scene1_edited.png)"},
                },
                "required": ["source_image", "instruction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "media_edit_ffmpeg",
            "description": "Deterministic ffmpeg editor for concat, mux_audio, trim, or static slideshow. For REAL AI motion animating an image ('make it move' / Image-to-Video), ALWAYS use generate_media(kind='video', source_image=...) instead!",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["concat", "mux_audio", "trim", "image_to_video"]},
                    "inputs": {"type": "array", "items": {"type": "string"}, "description": "Relative workspace paths"},
                    "out": {"type": "string", "description": "Relative output path (e.g. media/final.mp4)"},
                    "start_s": {"type": "number"},
                    "duration_s": {"type": "number"},
                },
                "required": ["action", "inputs", "out"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_save",
            "description": "Save a durable user preference, project rule, or lesson learned into persistent Hermes-style memory (MEMORY.md).",
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {"type": "string"},
                    "scope": {"type": "string", "enum": ["project", "global", "user"], "default": "project"},
                    "category": {"type": "string", "default": "general"},
                },
                "required": ["fact"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_search",
            "description": "Search persistent user, global, and project memory.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_skill",
            "description": "Load a specialized SKILL.md playbook on demand (e.g. gemma4-local, medgemma2-clinical, openlocal-media-studio, web-artifact-builder).",
            "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delegate_subagent",
            "description": "Delegate a focused research, review, planning, or clinical-check subtask to a scoped subagent (Hermes delegate / MoA style).",
            "parameters": {
                "type": "object",
                "properties": {
                    "role": {"type": "string", "description": "e.g. Code Reviewer, Architect, Clinical Verifier"},
                    "task": {"type": "string"},
                    "context": {"type": "string"},
                    "model_spec": {"type": "string", "description": "Optional provider/model override (defaults to active model)"},
                },
                "required": ["role", "task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "start_preview_server",
            "description": "Boot a live preview server and display it in the split Live Preview pane: kind='wordpress' runs real local WordPress Playground (npx @wp-playground/cli) mounting a block theme directory with zero MySQL/Docker; kind='dev' boots a local app server (Vite/Next/FastAPI/Flask); kind='stop' stops the running preview server.",
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["wordpress", "dev", "stop"]},
                    "theme_dir": {"type": "string", "description": "For wordpress: relative theme directory (e.g. wp-theme)"},
                    "theme_slug": {"type": "string", "description": "For wordpress: theme folder slug (e.g. aqualuxe)"},
                    "command": {"type": "string", "description": "For dev: shell command to launch the local app server"},
                    "port": {"type": "integer", "description": "Optional port number"},
                },
                "required": ["kind"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wp_site_info",
            "description": "Inspect the connected live WordPress site (real hosting, LocalWP, or local WordPress): site title, active theme, existing pages, posts, and media library.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wp_upload_media",
            "description": "Upload a local file (e.g. locally generated FLUX.2 image, LTX-2.5 MP4 hero video, or ACE-Step audio) straight into the connected WordPress Media Library and return its live attachment ID and URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Workspace path to the image/video/audio file (e.g. media/aquarium_hero.mp4)"},
                    "alt_text": {"type": "string"},
                    "title": {"type": "string"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wp_upsert_page",
            "description": "Create or update a live WordPress Gutenberg block page or post via WordPress REST API and optionally set it as the site's static Home page.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "content": {"type": "string", "description": "Valid WordPress Gutenberg block markup (e.g. <!-- wp:cover -->, <!-- wp:columns -->, <!-- wp:video -->, <!-- wp:buttons -->)."},
                    "slug": {"type": "string"},
                    "page_id": {"type": "integer"},
                    "status": {"type": "string", "enum": ["publish", "draft"], "default": "publish"},
                    "post_type": {"type": "string", "enum": ["pages", "posts"], "default": "pages"},
                    "set_front_page": {"type": "boolean", "default": False},
                },
                "required": ["title", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wp_update_site",
            "description": "Customize the live WordPress site title, tagline, static front page ID, or Global Styles custom CSS.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "description": {"type": "string"},
                    "front_page_id": {"type": "integer"},
                    "custom_css": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_voice",
            "description": "Generate a natural studio-grade offline 44.1kHz spoken voiceover / tour guide WAV file via local Kokoro-82M neural TTS (0 GPU VRAM, ~1-2s, no GPU swap needed) saved directly into the workspace (e.g. media/voice_guide.wav).",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Spoken script to synthesize clearly (2-5 vivid sentences)."},
                    "filename": {"type": "string", "description": "Relative output WAV path (e.g. media/voice_guide.wav)."},
                    "voice": {"type": "string", "description": "Optional Kokoro neural voice name (default af_heart; also af_bella, am_michael, bm_george)."},
                },
                "required": ["text", "filename"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "discover_mcp_tools",
            "description": "Dynamically search connected MCP servers (lazy-loaded with 0 idle prompt bloat) to find matching tools and schemas before calling `call_mcp_tool`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keyword or capability to search for (e.g. 'github issue', 'local models', 'video', 'supabase')"},
                    "server": {"type": "string", "description": "Optional specific MCP server ID to inspect"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "call_mcp_tool",
            "description": "Invoke a tool on any connected Dynamic MCP server (stdio or Streamable HTTP). Automatically launches interactive SEP-1865 MCP App UIs when returned.",
            "parameters": {
                "type": "object",
                "properties": {
                    "server": {"type": "string", "description": "MCP server ID from `discover_mcp_tools`"},
                    "tool": {"type": "string", "description": "Exact MCP tool name"},
                    "arguments": {"type": "object", "description": "JSON arguments object for the MCP tool"},
                },
                "required": ["server", "tool"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "discover_agent_skills",
            "description": "Search Agent Skills (SKILL.md) installed across Antigravity, Codex App/CLI, Claude Code/Desktop, Cursor, and LocalKoder on this machine.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search keyword"},
                    "source": {"type": "string", "description": "Optional filter: Antigravity, Codex, Claude, Cursor, LocalKoder"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "blender_run_code",
            "description": "Execute Blender Python (bpy / bmesh) code directly inside live Blender 5.x (0-MB TCP) to build/animate 3D & 4D models, lighting, shaders, and keyframe loops. Automatically streams the updated 3D scene LIVE side-by-side into LocalKoder's 3D Live viewer!",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Valid Blender Python code using bpy/bmesh (never call read_factory_settings)."},
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "blender_export_glb",
            "description": "Export the current live animated 4D Blender scene (including keyframe animations and PBR/emissive materials) to a workspace .glb file and copy the offline 60fps glb4d.js viewer alongside it for embedding into HTML or WordPress!",
            "parameters": {
                "type": "object",
                "properties": {
                    "out_path": {"type": "string", "description": "Relative output .glb path (e.g. media/models/abyssal_4d_jellyfish.glb or wp-theme/assets/abyssal_4d_jellyfish.glb)"},
                    "copy_4d_viewer": {"type": "boolean", "description": "Also write offline glb4d.js beside the .glb for standalone WordPress themes (default true)"},
                },
                "required": ["out_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "image_to_3d",
            "description": "Convert a workspace image (e.g. media/jellyfish.png) into a .glb 3D model using automatic Local Apple MPS vs Modal / RunPod / HF Space detection, and optionally import it straight into live Blender 5.x.",
            "parameters": {
                "type": "object",
                "properties": {
                    "image_path": {"type": "string", "description": "Relative workspace image path"},
                    "backend": {"type": "string", "enum": ["auto", "local", "modal", "runpod", "space"]},
                    "model": {"type": "string", "enum": ["triposg", "triposr", "trellis2", "hunyuan21"]},
                    "max_cost": {"type": "number", "description": "Hard spend cap in USD for paid Modal/RunPod backends (default 0.5)"},
                    "import_to_blender": {"type": "boolean", "description": "Automatically import resulting .glb into live Blender (default true)"},
                },
                "required": ["image_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rag_index",
            "description": "Incrementally index workspace code, Markdown, PDF, DOCX, and PPTX into zero-Postgres local SQLite FTS5 + vector hybrid RAG.",
            "parameters": {
                "type": "object",
                "properties": {
                    "force": {"type": "boolean", "description": "Re-index all files even if unchanged (default false)"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rag_query",
            "description": "Hybrid BM25 + vector search over indexed workspace files, docs, PDFs, DOCX, and PPTX returning grounded file:line citations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query or symbol name"},
                    "top_k": {"type": "integer", "description": "Max citations to return (default 6)"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "system_map",
            "description": "Scan workspace code AST/imports (<100ms) and return layered architecture modules, import edges, and complexity hotspots.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "swarm_create",
            "description": "Create isolated parallel git worktree branches for multi-worker coding swarms (Flight Mode offline or multi-vendor) with topological conflict checks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "goal": {"type": "string", "description": "Overall engineering goal"},
                    "tasks": {"type": "array", "items": {"type": "string"}, "description": "List of worker task descriptions"},
                    "mode": {"type": "string", "enum": ["flight_offline", "multi_vendor"], "default": "flight_offline"},
                },
                "required": ["goal", "tasks"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "director_storyboard",
            "description": "Create a 5-role Film Crew beat-synced video storyboard plan (Screenwriter -> Casting -> Cinematographer -> Storyboard -> Editor) awaiting human approval before GPU render.",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "Film/demo topic"},
                    "duration_s": {"type": "integer", "description": "Target runtime in seconds (default 45)"},
                    "bpm": {"type": "integer", "description": "Beat grid tempo in BPM (default 120)"},
                    "style": {"type": "string", "description": "Visual direction"},
                },
                "required": ["topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clinical_score_calc",
            "description": "Deterministic clinical score calculator (bmi, egfr, curb65, cha2ds2_vasc) for MedGemma 2 research demos.",
            "parameters": {
                "type": "object",
                "properties": {
                    "calculator": {"type": "string", "enum": ["bmi", "egfr", "curb65", "cha2ds2_vasc"]},
                    "weight_kg": {"type": "number"},
                    "height_cm": {"type": "number"},
                    "creatinine_mg_dl": {"type": "number"},
                    "age": {"type": "number"},
                    "sex": {"type": "string"},
                },
                "required": ["calculator"],
            },
        },
    },
]


def _ensure_browser_safe_wav(wav_path: Path) -> None:
    """Guarantee every generated WAV is standard 44.1kHz 16-bit PCM with clear audible loudness for Chrome/Safari."""
    if not wav_path.is_file() or wav_path.suffix.lower() != ".wav" or not shutil.which("ffmpeg"):
        return
    try:
        # Check current mean volume so quiet generations get cleanly boosted without clipping or 192kHz upsampling!
        vd = subprocess.run(
            ["ffmpeg", "-i", str(wav_path), "-af", "volumedetect", "-f", "null", "-"],
            capture_output=True, text=True, timeout=15,
        )
        m_mean = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", vd.stderr or "")
        mean_db = float(m_mean.group(1)) if m_mean else -15.0
        af_parts: list[str] = []
        if mean_db < -19.5:
            gain_db = min(14.0, max(4.0, round(-14.5 - mean_db, 1)))
            af_parts.append(f"volume={gain_db}dB")
            af_parts.append("alimiter=limit=0.92")
        tmp_p = wav_path.with_suffix(".lk44k.wav")
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(wav_path)]
        if af_parts:
            cmd += ["-af", ",".join(af_parts)]
        cmd += ["-ar", "44100", "-c:a", "pcm_s16le", str(tmp_p)]
        rc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        if rc.returncode == 0 and tmp_p.is_file() and tmp_p.stat().st_size > 100:
            tmp_p.replace(wav_path)
        elif tmp_p.exists():
            tmp_p.unlink(missing_ok=True)
    except Exception:
        pass


def _compact_turn_messages(msgs: list[dict[str, Any]], max_chars: int = 17500) -> list[dict[str, Any]]:
    """Keep multi-turn tool trajectories safely inside 16K local model context without truncating JSON tool calls."""
    def _len_of(m: dict[str, Any]) -> int:
        c = m.get("content")
        n = len(c) if isinstance(c, str) else len(json.dumps(c, ensure_ascii=False))
        if m.get("tool_calls"):
            n += len(json.dumps(m["tool_calls"], ensure_ascii=False))
        return n

    total = sum(_len_of(m) for m in msgs)
    if total <= max_chars:
        return msgs
    out = [copy.deepcopy(m) for m in msgs]
    keep_tail = 3
    for i in range(1, max(1, len(out) - keep_tail)):
        if total <= max_chars:
            break
        m = out[i]
        # 1. Compact bulky older tool results
        if m.get("role") == "tool" and isinstance(m.get("content"), str) and len(m["content"]) > 400:
            old_n = len(m["content"])
            m["content"] = m["content"][:220] + f"\n... [compacted {old_n} chars from earlier tool output]"
            total -= (old_n - len(m["content"]))
        # 2. Compact bulky older write_file/edit_file assistant tool_call bodies (file is already on disk!)
        if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
            for tc in m["tool_calls"]:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str) and len(fn["arguments"]) > 500:
                    old_a = len(fn["arguments"])
                    try:
                        parsed_a = json.loads(fn["arguments"])
                        if isinstance(parsed_a, dict) and "content" in parsed_a and len(str(parsed_a["content"])) > 300:
                            parsed_a["content"] = f"[wrote {len(str(parsed_a['content']))} bytes to {parsed_a.get('path','file')}]"
                            fn["arguments"] = json.dumps(parsed_a, ensure_ascii=False)
                            total -= (old_a - len(fn["arguments"]))
                    except Exception:
                        pass
    return out


def _execute_web_tool(
    cwd: Path,
    name: str,
    args: dict[str, Any],
    *,
    sandbox: str = "workspace",
    checkpoints: CheckpointManager | None = None,
    memory: MemoryStore | None = None,
    skills: SkillCatalog | None = None,
    api_base: str = "",
    api_key: str = "",
    active_model: str = "",
) -> dict[str, Any]:
    """Execute one agent tool safely inside `cwd`, returning structured output + optional unified diff, checkpoint & artifact."""
    try:
        if name == "list_files":
            p = _safe_workspace_path(cwd, str(args.get("path") or "."))
            if not p.is_dir():
                return {"ok": False, "error": f"Not a directory: {p}"}
            items = []
            for ent in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))[:120]:
                if ent.name.startswith(".git"):
                    continue
                items.append(ent.name + ("/" if ent.is_dir() else ""))
            return {"ok": True, "output": "\n".join(items) or "(empty directory)"}

        if name == "read_file":
            p = _safe_workspace_path(cwd, str(args["path"]))
            if not p.is_file():
                return {"ok": False, "error": f"File not found: {args['path']}"}
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            s = max(1, int(args.get("start_line") or 1))
            e = min(len(lines), int(args.get("end_line") or len(lines)))
            body = "\n".join(f"{i}: {lines[i-1]}" for i in range(s, e + 1))
            if len(body) > 12000:
                body = body[:12000] + f"\n... [truncated at 12000 chars of {len(lines)} lines]"
            return {"ok": True, "output": body}

        if name == "write_file":
            p = _safe_workspace_path(cwd, str(args["path"]))
            cp_id = checkpoints.snapshot_before_write(p, tool="write_file") if checkpoints else ""
            old = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
            new = str(args.get("content") or "")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(new, encoding="utf-8")
            diff = "\n".join(list(difflib.unified_diff(old.splitlines(), new.splitlines(), fromfile=args["path"], tofile=args["path"], lineterm=""))[:60])
            rel = str(p.relative_to(cwd.resolve()))
            res: dict[str, Any] = {"ok": True, "output": f"Wrote {rel} ({len(new)} bytes)", "diff": diff, "checkpoint_id": cp_id}
            if p.suffix.lower() in (".html", ".htm", ".svg", ".png", ".jpg", ".jpeg", ".webp", ".mp4", ".wav", ".mp3"):
                res["artifact"] = rel
            return res

        if name == "edit_file":
            p = _safe_workspace_path(cwd, str(args["path"]))
            if not p.is_file():
                return {"ok": False, "error": f"File not found: {args['path']}"}
            old = p.read_text(encoding="utf-8", errors="replace")
            ot, nt = str(args.get("old_text") or ""), str(args.get("new_text") or "")
            cnt = old.count(ot)
            if cnt == 0:
                return {"ok": False, "error": "old_text not found in file"}
            if cnt > 1:
                return {"ok": False, "error": f"old_text matched {cnt} places; provide more surrounding lines"}
            cp_id = checkpoints.snapshot_before_write(p, tool="edit_file") if checkpoints else ""
            new = old.replace(ot, nt, 1)
            p.write_text(new, encoding="utf-8")
            diff = "\n".join(list(difflib.unified_diff(old.splitlines(), new.splitlines(), fromfile=args["path"], tofile=args["path"], lineterm=""))[:60])
            rel = str(p.relative_to(cwd.resolve()))
            return {"ok": True, "output": f"Edited {rel}", "diff": diff, "checkpoint_id": cp_id, "artifact": rel if p.suffix.lower() in (".html", ".htm", ".svg") else None}

        if name == "bash":
            cmd = str(args.get("command") or "").strip()
            tout = max(1, min(300, int(args.get("timeout") or 60)))
            return _run_shell_command(cwd, cmd, timeout=tout, sandbox=sandbox)

        if name == "generate_media":
            kind = str(args.get("kind") or "image").lower()
            prompt = str(args.get("prompt") or "").strip()
            fname = args.get("filename")
            model_choice = str(args.get("model") or "").strip()
            src_img = str(args.get("source_image") or args.get("image") or args.get("init_image") or "").strip()
            ext_vid = str(args.get("extend_from") or "").strip()
            key_map = {"image": "images", "sfx": "sfx", "music": "music", "video": "videos"}
            arr_k = key_map.get(kind, "images")
            item: dict[str, Any] = {"prompt": prompt}
            if model_choice and model_choice != "remote":
                item["model"] = model_choice
            if fname:
                item["out"] = fname
            if src_img:
                sp = Path(src_img).resolve() if os.path.isabs(src_img) else _safe_workspace_path(cwd, src_img)
                if sp.is_file():
                    item["image"] = str(sp)
            if ext_vid:
                ep = Path(ext_vid).resolve() if os.path.isabs(ext_vid) else _safe_workspace_path(cwd, ext_vid)
                if ep.is_file():
                    item["extend_from"] = str(ep)
            if args.get("seconds"):
                item["seconds"] = max(2, min(8, int(args["seconds"])))
            res = _run_openlocal_media(cwd, {arr_k: [item]})
            return {"ok": bool(res.get("ok", True) and not res.get("error")), "output": json.dumps(res, indent=2), "media_job": res}

        if name == "edit_image":
            src_rel = str(args.get("source_image") or "")
            src_p = _safe_workspace_path(cwd, src_rel)
            if not src_p.is_file():
                return {"ok": False, "error": f"Source image not found: {src_rel}"}
            instr = str(args.get("instruction") or "").strip()
            out_rel = str(args.get("out") or f"media/{src_p.stem}_edited_{int(time.time())}.png")
            out_p = _safe_workspace_path(cwd, out_rel)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            # Route to openlocal-media image edit (or configured remote image endpoint in stack.json)
            spec = {"images": [{"prompt": instr, "init_image": str(src_p), "model": "qwen-image-edit", "out": str(out_p)}]}
            res = _run_openlocal_media(cwd, spec)
            return {
                "ok": bool(res.get("ok", True) and not res.get("error")),
                "output": json.dumps(res, indent=2),
                "artifact": str(out_p.relative_to(cwd.resolve())) if out_p.is_file() else None,
            }

        if name == "media_edit_ffmpeg":
            ff = shutil.which("ffmpeg")
            if not ff:
                return {"ok": False, "error": "ffmpeg not found on PATH (brew install ffmpeg)"}
            action = str(args.get("action") or "").lower()
            ins = [_safe_workspace_path(cwd, str(x)) for x in (args.get("inputs") or [])]
            for ip in ins:
                if not ip.is_file():
                    return {"ok": False, "error": f"Input file not found: {ip}"}
            out_p = _safe_workspace_path(cwd, str(args.get("out") or f"media/edit_{int(time.time())}.mp4"))
            out_p.parent.mkdir(parents=True, exist_ok=True)
            if action == "mux_audio" and len(ins) >= 2:
                cmd = [ff, "-nostdin", "-y", "-i", str(ins[0]), "-i", str(ins[1]), "-c:v", "copy", "-c:a", "aac", "-shortest", str(out_p)]
            elif action == "trim" and ins:
                s = str(float(args.get("start_s") or 0.0))
                d = str(float(args.get("duration_s") or 5.0))
                cmd = [ff, "-nostdin", "-y", "-ss", s, "-i", str(ins[0]), "-t", d, "-c", "copy", str(out_p)]
            elif action == "image_to_video" and ins:
                d = str(float(args.get("duration_s") or 5.0))
                cmd = [ff, "-nostdin", "-y", "-loop", "1", "-framerate", "24", "-i", str(ins[0]), "-t", d, "-vf", "scale=max(16\\,trunc(iw/2)*2):max(16\\,trunc(ih/2)*2)", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_p)]
            elif action == "concat" and len(ins) >= 2:
                lst = out_p.parent / f".concat_{int(time.time()*1000)}.txt"
                lst.write_text("\n".join(f"file '{str(ip)}'" for ip in ins), encoding="utf-8")
                cmd = [ff, "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out_p)]
            else:
                return {"ok": False, "error": f"Invalid ffmpeg action/inputs: {action}"}
            proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
            rel = str(out_p.relative_to(cwd.resolve()))
            if proc.returncode != 0:
                return {"ok": False, "error": (proc.stderr or proc.stdout or "")[-1200:]}
            return {"ok": True, "output": f"Rendered {rel} ({out_p.stat().st_size // 1024} KB)", "artifact": rel}

        if name == "memory_save":
            ms = memory or MemoryStore(cwd)
            r = ms.save_fact(str(args.get("fact") or ""), scope=str(args.get("scope") or "project"), category=str(args.get("category") or "general"))
            return {"ok": bool(r.get("ok")), "output": json.dumps(r, indent=2)}

        if name == "memory_search":
            ms = memory or MemoryStore(cwd)
            hits = ms.search(str(args.get("query") or ""))
            return {"ok": True, "output": json.dumps(hits, indent=2) if hits else "No matching memory entries."}

        if name == "load_skill":
            sc = skills or SkillCatalog(cwd)
            r = sc.load_skill(str(args.get("name") or ""))
            return {"ok": bool(r.get("ok")), "output": r.get("content") or r.get("error", "")}

        if name == "delegate_subagent":
            sub_api, sub_key, sub_mod = api_base, api_key, active_model
            mspec = str(args.get("model_spec") or "").strip()
            if mspec:
                sp = parse_model_spec(mspec)
                if sp.api_base:
                    sub_api = sp.api_base
                    sub_mod = sp.model
                    k = get_credential(sp.provider)
                    sub_key = k if isinstance(k, str) else ""
            r = run_scoped_subagent(
                sub_api, sub_key, sub_mod,
                role=str(args.get("role") or "Specialist"),
                task=str(args.get("task") or ""),
                context=str(args.get("context") or ""),
            )
            return {"ok": bool(r.get("ok")), "output": r.get("output") or r.get("error", "")}

        if name == "wp_site_info":
            res = wp_site_info()
            return {"ok": bool(res.get("ok")), "output": json.dumps(res, indent=2), "error": str(res.get("error") or "")}

        if name == "wp_upload_media":
            raw_p = str(args.get("path") or "").strip()
            fp = Path(raw_p).resolve() if os.path.isabs(raw_p) else _safe_workspace_path(cwd, raw_p)
            res = wp_upload_media(fp, alt_text=str(args.get("alt_text") or ""), title=str(args.get("title") or ""))
            return {"ok": bool(res.get("ok")), "output": json.dumps(res, indent=2), "error": str(res.get("error") or "")}

        if name == "wp_upsert_page":
            res = wp_upsert_page(
                title=str(args.get("title") or "Untitled"),
                content=str(args.get("content") or ""),
                slug=str(args.get("slug") or ""),
                page_id=int(args["page_id"]) if args.get("page_id") else None,
                status=str(args.get("status") or "publish"),
                post_type=str(args.get("post_type") or "pages"),
                set_front_page=bool(args.get("set_front_page", False)),
            )
            return {"ok": bool(res.get("ok")), "output": json.dumps(res, indent=2), "error": str(res.get("error") or ""), "preview_url": res.get("link") or get_wp_status().get("site_url")}

        if name == "wp_update_site":
            res = wp_update_site(
                title=args.get("title"),
                description=args.get("description"),
                front_page_id=int(args["front_page_id"]) if args.get("front_page_id") else None,
                custom_css=args.get("custom_css"),
            )
            return {"ok": bool(res.get("ok")), "output": json.dumps(res, indent=2), "error": str(res.get("error") or ""), "preview_url": get_wp_status().get("site_url")}

        if name == "generate_voice":
            txt_v = str(args.get("text") or "").strip()
            rel_out = str(args.get("filename") or "media/voice_guide.wav").strip()
            if not txt_v:
                return {"ok": False, "error": "Provide spoken text for generate_voice."}
            dest = _safe_workspace_path(cwd, rel_out)
            dest.parent.mkdir(parents=True, exist_ok=True)
            v_res = synthesize_speech(txt_v, dest.parent, engine="auto", voice=str(args.get("voice") or "af_heart"))
            if not v_res.get("ok") or not v_res.get("path"):
                return {"ok": False, "error": str(v_res.get("error") or "Voice synthesis failed")}
            src_v = Path(str(v_res["path"])).resolve()
            if src_v != dest:
                shutil.move(str(src_v), str(dest))
            _ensure_browser_safe_wav(dest)
            rel_art = str(dest.relative_to(cwd.resolve()))
            eng_lbl = str(v_res.get("engine") or "kokoro-82m")
            return {
                "ok": True,
                "output": f"Generated natural offline 44.1kHz voiceover via {eng_lbl} ({dest.stat().st_size // 1024} KB, 0 GPU VRAM) at {rel_art}",
                "artifact": rel_art,
            }

        if name == "discover_mcp_tools":
            reg = get_dynamic_mcp_registry()
            r = reg.discover_tools(query=str(args.get("query") or ""), server=str(args.get("server") or ""))
            return {"ok": True, "output": json.dumps(r, indent=2)}

        if name == "call_mcp_tool":
            reg = get_dynamic_mcp_registry()
            srv_id = str(args.get("server") or "").strip()
            t_name = str(args.get("tool") or "").strip()
            t_args = args.get("arguments") if isinstance(args.get("arguments"), dict) else {}
            r = reg.call_tool(srv_id, t_name, t_args)
            out: dict[str, Any] = {
                "ok": bool(r.get("ok")),
                "output": str(r.get("output") or r.get("error") or ""),
                "error": str(r.get("error") or ""),
            }
            if r.get("ui_uri"):
                out["mcp_app"] = {
                    "server": srv_id,
                    "uri": r["ui_uri"],
                    "tool": t_name,
                    "structuredContent": r.get("structuredContent"),
                }
            if out["ok"] and srv_id == "blender" and t_name in ("execute_blender_code", "import_asset", "generate_3d", "look", "open_viewport"):
                try:
                    snap = capture_blender_live_state(max_size=1100, include_scene=True)
                    if snap.get("ok"):
                        out["blender_live"] = {**snap, "tool": t_name}
                except Exception:
                    pass
            return out

        if name == "blender_run_code":
            res = run_blender_code_live(str(args.get("code") or ""), include_scene=True)
            out_b: dict[str, Any] = {
                "ok": bool(res.get("ok")),
                "output": str(res.get("code_output") or f"Blender live scene updated ({res.get('object_count', 0)} objects)"),
                "error": str(res.get("error") or ""),
            }
            if res.get("ok"):
                out_b["blender_live"] = {**res, "tool": "blender_run_code"}
            return out_b

        if name == "blender_export_glb":
            res = export_blender_glb(
                cwd,
                str(args.get("out_path") or "media/models/blender_scene.glb"),
                copy_4d_viewer=bool(args.get("copy_4d_viewer", True)),
            )
            return {
                "ok": bool(res.get("ok")),
                "output": json.dumps(res, indent=2),
                "error": str(res.get("error") or ""),
                "artifact": res.get("path") if res.get("ok") else None,
            }

        if name == "image_to_3d":
            res = run_image_to_3d(
                cwd,
                str(args.get("image_path") or ""),
                backend=str(args.get("backend") or "auto"),
                model=str(args.get("model") or "triposg"),
                max_cost=float(args.get("max_cost") or 0.5),
                import_to_blender=bool(args.get("import_to_blender", True)),
            )
            return {"ok": bool(res.get("ok")), "output": json.dumps(res, indent=2), "error": str(res.get("error") or "")}

        if name == "discover_agent_skills":
            r = discover_cross_agent_skills(cwd, query=str(args.get("query") or ""), source_filter=str(args.get("source") or ""))
            compact = [{"name": s["name"], "source": s["source"], "description": s["description"], "path": s["path"]} for s in (r.get("skills") or [])[:20]]
            return {"ok": True, "output": json.dumps({"total": r.get("total", 0), "sources": r.get("sources"), "skills": compact}, indent=2)}

        if name == "rag_index":
            res = index_workspace_rag(cwd, force=bool(args.get("force", False)))
            return {"ok": bool(res.get("ok", True)), "output": json.dumps(res, indent=2)}

        if name == "rag_query":
            res = query_workspace_rag(cwd, str(args.get("query") or ""), top_k=int(args.get("top_k") or 6))
            return {"ok": bool(res.get("ok", True)), "output": json.dumps(res, indent=2)}

        if name == "system_map":
            res = build_system_map(cwd)
            return {"ok": bool(res.get("ok", True)), "output": json.dumps(res, indent=2)}

        if name == "swarm_create":
            raw_tasks = args.get("tasks") or []
            tasks_list = [{"id": f"worker-{i+1}", "title": str(t), "prompt": str(t)} if isinstance(t, str) else t for i, t in enumerate(raw_tasks)]
            mode_sw = str(args.get("mode") or "flight_offline")
            res = create_worktree_swarm(
                cwd,
                tasks_list,
                flight_mode=(mode_sw == "flight_offline"),
            )
            return {"ok": bool(res.get("ok")), "output": json.dumps(res, indent=2), "error": str(res.get("error") or "")}

        if name == "director_storyboard":
            dur = int(args.get("duration_s") or 45)
            n_shots = max(3, min(10, round(dur / 7.5)))
            res = create_storyboard_plan(
                str(args.get("topic") or "LocalKoder Showcase"),
                shot_count=n_shots,
                bpm=float(args.get("bpm") or 112.0),
                style=str(args.get("style") or "Cinematic deep-sea neon noir, crisp 35mm anamorphic lens, rich rim light"),
            )
            return {"ok": bool(res.get("ok", True)), "output": json.dumps(res, indent=2)}

        if name == "clinical_score_calc":
            res = _clinical_score_calc(args)
            return {"ok": "error" not in res, "output": json.dumps(res, indent=2)}

        return {"ok": False, "error": f"Unknown tool: {name}"}
    except Exception as e:
        return {"ok": False, "error": str(e)}


# ---------------------------------------------------------------------------
# System Prompts by Mode (Coding / MedGemma 2 Scanner / Multimodal Studio)
# ---------------------------------------------------------------------------

PLAN_TOOL_NAMES = {
    "list_files", "read_file", "memory_search", "load_skill", "delegate_subagent",
    "clinical_score_calc", "discover_mcp_tools", "discover_agent_skills",
    "rag_query", "system_map",
}

_CORE_CODING_TOOLS = {"list_files", "read_file", "write_file", "edit_file", "bash", "start_preview_server"}


def _select_tools_for_turn(mode: str, user_text: str, history: list[dict[str, Any]] | None = None) -> list[dict[str, Any]] | None:
    """Prompt-aware dynamic tool pruning: sends only relevant tool schemas per turn.

    Cuts Turn-1 prompt length by ~45-55% on local LLMs (e.g. Qwen 4 / Gemma 4),
    making TTFT/prefill ~2.2x faster while preserving every capability on demand.
    """
    if mode == "chat":
        return None
    if mode == "plan":
        return [t for t in AGENT_TOOLS_SCHEMA if t["function"]["name"] in PLAN_TOOL_NAMES]
    if mode == "medical":
        allow_med = {"list_files", "read_file", "clinical_score_calc", "rag_query", "memory_search", "memory_save"}
        return [t for t in AGENT_TOOLS_SCHEMA if t["function"]["name"] in allow_med]

    # Tier-2 Instinct (3-Tier AgentBrain): pure conversational greetings/questions skip tools for 1-call instant replies!
    clean_u = (user_text or "").strip()
    if (
        mode == "coding"
        and len(clean_u) <= 72
        and re.match(r"^(?:(?:hi|hello|hey)[,!. ]+)?(?:hi|hello|hey|thanks|thank you|good\s+(?:morning|afternoon|evening)|who are you|what can you do|how does .* work|explain\s+[a-z0-9_ -]+)[?.! ]*$", clean_u, re.I)
        and not re.search(r"\b(file|code|html|css|js|py|build|create|edit|fix|run|test|blender|wordpress|image|video|audio|rag|swarm|mcp)\b", clean_u, re.I)
    ):
        return None

    recent_u = [
        str(m.get("content") or "")[:400]
        for m in (history or [])[-4:]
        if isinstance(m, dict) and m.get("role") == "user"
    ]
    ctx = (user_text + "\n" + "\n".join(recent_u)).lower()
    allowed = set(_CORE_CODING_TOOLS)

    if mode == "multimodal" or re.search(r"\b(image|video|audio|music|sfx|voice|narrat|poster|hero|media|generate|edit_image|ffmpeg|clip|photo|art|sound|tour guide)\b", ctx):
        allowed.update({"generate_media", "generate_voice", "edit_image", "media_edit_ffmpeg"})
    if re.search(r"\b(blender|3d|4d|glb|gltf|mesh|jellyfish|model|sculpt|viewport|animate|keyframe|turntable|triposg|trellis)\b", ctx):
        allowed.update({"blender_run_code", "blender_export_glb", "image_to_3d"})
    if re.search(r"\b(wordpress|wp[\s_-]?theme|gutenberg|fse|wp[\s_-]?upload|wp[\s_-]?site|wp[\s_-]?page)\b", ctx):
        allowed.update({"wp_site_info", "wp_upload_media", "wp_upsert_page", "wp_update_site"})
    if re.search(r"\b(rag|reindex|rag[\s_-]?index|index\s+(?:workspace|codebase|files|docs)|search|citation|pdf|docx|pptx|document|knowledge|system[\s_-]?map|architecture|graph|module|hotspot)\b", ctx):
        allowed.update({"rag_query", "rag_index", "system_map"})
    if re.search(r"\b(swarm|worktree|parallel|multi[\s_-]?agent|delegate|subagent|branch)\b", ctx):
        allowed.update({"swarm_create", "delegate_subagent"})
    if re.search(r"\b(storyboard|director|film|movie|cinema|beat[\s_-]?sync|orb|script|commercial)\b", ctx):
        allowed.update({"director_storyboard"})
    if re.search(r"\b(mcp|connector|plugin|skill|memory|remember|preference)\b", ctx):
        allowed.update({"discover_mcp_tools", "call_mcp_tool", "discover_agent_skills", "load_skill", "memory_save", "memory_search"})
    if re.search(r"\b(clinical|medical|bmi|egfr|curb65|cha2ds2|patient|lab)\b", ctx):
        allowed.add("clinical_score_calc")

    return [t for t in AGENT_TOOLS_SCHEMA if t["function"]["name"] in allowed]

MODE_SYSTEM_PROMPTS = {
    "coding": (
        "You are LK (LocalKoder), a world-class local multi-model web studio & coding engineer. "
        "For simple greetings or questions, respond naturally and concisely without unnecessary tool calls. "
        "For coding, websites, WordPress, or media creation, use your tools directly (list_files, read_file, write_file, edit_file, bash, generate_media, generate_voice, edit_image, media_edit_ffmpeg, start_preview_server, wp_site_info, wp_upload_media, wp_upsert_page, wp_update_site, memory_save, load_skill, delegate_subagent). "
        "CRITICAL DESIGN SYSTEM & MULTI-MODAL RULES whenever building any website, landing page, SaaS app, or showcase: "
        "1. NEVER write generic ugly AI CSS. ALWAYS link `<link rel=\"stylesheet\" href=\"/preview/_lk/pro.css\">` (our built-in offline shadcn/ui + Bento design kit) and override `:root` HSL tokens (`--bg`, `--surface`, `--accent`, `--accent-2`) to match the brand's visual identity. "
        "2. Build rich multi-modal layouts: sticky glass `.lk-nav`, full-bleed `.lk-hero` with `<video class=\"lk-hero-media\" autoplay loop muted playsinline poster=\"media/hero.png\"><source src=\"media/hero.mp4\" type=\"video/mp4\"></video>` + `.lk-hero-scrim`, animated stats strip, `.lk-bento` exhibits with real AI artwork, interactive modal/pricing/booking JS (`app.js`), and when audio/voice/SFX are requested, a fixed bottom-right glass audio dock (Music toggle + Voice Guide toggle with active glow & animated equalizer bars + crisp click/confirm SFX). "
        "3. WRITE ALL HTML/CSS/JS FIRST while the coding LLM is hot so `/preview/index.html` opens live immediately, call `generate_voice` (0 VRAM, <1s) for any voice narration, THEN call `generate_media` ONCE with a unified `style_prefix` and `items[]` batch (chaining `source_image` from the hero PNG into the looping hero MP4 via LTX-2.5 I2VA + images + `sa3-sm-music` + `sa3-sm-sfx`) so all models swap cohesively in ONE GPU cycle! "
        "4. When asked to migrate/convert a website to WordPress or build a live WordPress site, follow the standalone FSE `wp-theme/` playbook (copy `media/*` -> `wp-theme/assets/`, write standalone `style.css` + `theme.json` + `functions.php` + `assets/app.js` + `templates/front-page.html` + `templates/index.html`) and call `start_preview_server(kind=\"wordpress\", theme_dir=\"wp-theme\", theme_slug=...)`! "
        "5. When asked to build/animate 3D or 4D models in Blender and embed them into a website or WordPress theme: call `blender_run_code(code=...)` (which streams LIVE into the side-by-side 3D Live pane!), add smooth looping keyframe animations (`frame_start=1`, `frame_end=120`) for true 4D motion, call `blender_export_glb(out_path=\"media/models/...glb\")` (and copy to `wp-theme/assets/` for WordPress!), and embed `<div class=\"lk-4d-viewer\" data-glb=\"...\" data-height=\"480\" data-title=\"...\"></div><script src=\"/preview/_lk/glb4d.js\"></script>` (or `/wp-content/themes/<slug>/assets/glb4d.js` in WordPress)! Use `image_to_3d(image_path=..., backend=\"auto\")` for image-to-3D meshes. "
        "Never run `bash openlocal-media wait` — `generate_media` already waits, swaps safely, and auto-refreshes Preview."
    ),
    "plan": (
        "You are LK (LocalKoder) in PLAN (READ-ONLY) mode. "
        "You MUST NOT modify files or run shell commands; only inspect files, search memory, load skills, or consult subagents. "
        "Produce a crisp, concrete implementation plan with exact file paths, risks, and verification steps."
    ),
    "medical": (
        "You are LK (LocalKoder) MedGemma 2 / Gemma 4 Multimodal Health-AI Research Assistant running locally for complete privacy. "
        "You can analyze uploaded medical scanner imagery (radiology, dermatology, pathology, ophthalmology, scanned lab sheets), audio notes, and clinical text, "
        "and call `clinical_score_calc` for deterministic scores (BMI, CKD-EPI eGFR, CURB-65, CHA2DS2-VASc). "
        "Structure findings clearly with Markdown tables, observations, differential considerations, and citations where appropriate. "
        "IMPORTANT: Always include a brief note that outputs are for developer/research workflows only and must be verified by a qualified clinician (not for direct diagnosis or treatment)."
    ),
    "multimodal": (
        "You are LK (LocalKoder) Multimodal Studio — expert at analyzing uploaded images, scanned documents, video keyframes, and audio, "
        "and generating/editing images, voice, music, SFX, or video locally or on connected Remote GPUs via `generate_media`, `edit_image`, and `media_edit_ffmpeg`. "
        "When creating multi-asset projects (pages, storyboards, games, articles), FIRST write the full layout/script referencing clean `media/...` paths, "
        "THEN generate all related assets in ONE `generate_media(style_prefix=..., items=[...])` batch call so they share a consistent style in a single GPU swap. "
        "Never run `bash openlocal-media wait` — `generate_media` waits automatically and renders media inline in chat."
    ),
    "chat": (
        "You are LK (LocalKoder), a fast, private AI assistant. Answer clearly using clean Markdown."
    ),
}


def stop_local_model_servers(wait: bool = True) -> dict[str, Any]:
    """Unload / evict running local llama-server, mlx_lm.server, and Ollama GPU models, waiting for RAM reclaim."""
    return evict_local_models(wait=wait)


def _launch_guarded_qwen4(quant: str = "UD-Q2_K_XL", *, timeout_s: int = 120) -> dict[str, Any]:
    """Boot or reload the C-patched Mach-guarded Qwen4-35B-A3B server via ~/x/qwen4/run_safe.sh."""
    qdir = Path.home() / "x" / "qwen4"
    run_safe = qdir / "run_safe.sh"
    if not run_safe.is_file():
        return {"ok": False, "error": "run_safe.sh not found"}
    q = quant if quant and (qdir / quant).is_dir() else "UD-Q2_K_XL"
    if not (qdir / q).is_dir():
        for cand in ("UD-Q2_K_XL", "UD-IQ3_XXS", "UD-Q3_K_XL", "UD-Q4_K_M"):
            if (qdir / cand).is_dir():
                q = cand
                break
    env = os.environ.copy()
    env.update({
        "Q": q,
        "FIT": "1",
        "FIT_TARGET": "1024",
        "SWAP_ADD_GIB": "10.0",
        "MAX_WIRED_GIB": "19.8",
        "METAL_MAX_WIRED_MB": "19660",
        "CTX": "16384",
        "MMPROJ": "1",
        "EXTRA": "--alias qwen4-35b-a3b",
    })
    t0 = time.perf_counter()
    p = subprocess.run([str(run_safe), "start"], env=env, capture_output=True, text=True, timeout=timeout_s)
    if p.returncode != 0:
        return {"ok": False, "error": (p.stderr or p.stdout or f"run_safe.sh failed ({p.returncode})")[-600:]}
    for _ in range(max(10, timeout_s)):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8897/health", timeout=1.0) as hr:
                if hr.status == 200:
                    load_s = round(time.perf_counter() - t0, 2)
                    mem_ld = get_live_memory()
                    record_timing(
                        "load_llm",
                        normalize_model_key("unsloth/Qwen4-35B-A3B-GGUF", q),
                        load_s,
                        gpu_gb=float(mem_ld.get("wired_gib") or 0.0),
                        quant=q,
                    )
                    return {
                        "ok": True,
                        "model": f"unsloth/Qwen4-35B-A3B-GGUF:{q}",
                        "api_base": "http://127.0.0.1:8897/v1",
                        "quant": q,
                        "load_s": load_s,
                    }
        except Exception:
            pass
        time.sleep(0.5)
    return {"ok": False, "error": "Timed out waiting for guarded Qwen4 on :8897"}


# ---------------------------------------------------------------------------
# Single-File Zero-Dependency Obsidian Glass Studio Web UI (LK Signature)
# ---------------------------------------------------------------------------

WEBCHAT_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>LK · LocalKoder Studio</title>
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 128 128'%3E%3Cdefs%3E%3CradialGradient id='g' cx='28%25' cy='22%25' r='88%25'%3E%3Cstop offset='0%25' stop-color='%230ea5e9'/%3E%3Cstop offset='50%25' stop-color='%230d2547'/%3E%3Cstop offset='100%25' stop-color='%2307101f'/%3E%3C/radialGradient%3E%3C/defs%3E%3Crect x='4' y='4' width='120' height='120' rx='28' fill='url(%23g)'/%3E%3Cpath d='M36 29h14v70H36z' fill='%23f8fafc'/%3E%3Cpath d='M50 64L78 29h17L65 66z' fill='%237dd3fc'/%3E%3Cpath d='M55 61h12l29 38H79z' fill='%2334d399'/%3E%3Cpath d='M90 57l6 7-6 7-6-7z' fill='%23fbbf24'/%3E%3C/svg%3E" />
<style>
:root{
  --bg:#111113;--bg-elev:#161619;--bg-card:#1d1d21;--bg-hover:#26262b;
  --border:rgba(255,255,255,0.085);--border-hi:rgba(255,255,255,0.22);
  --text:#f4f4f5;--text-2:#b4b4be;--dim:#71717a;
  --accent:#ff6b57;--accent-2:#a855f7;
  --gold:#f59e0b;--cyan:#60a5fa;--green:#34d399;--yellow:#fbbf24;--red:#f87171;--purple:#c084fc;
  --font:-apple-system,BlinkMacSystemFont,"Inter","SF Pro Display","Segoe UI",system-ui,sans-serif;
  --mono:ui-monospace,"SF Mono",SFMono-Regular,Menlo,Consolas,monospace;
}
*{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%;overflow:hidden;background:var(--bg);color:var(--text);font:13.5px/1.58 var(--font);-webkit-font-smoothing:antialiased}
::-webkit-scrollbar{width:6px;height:6px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:rgba(255,255,255,0.12);border-radius:99px}
::-webkit-scrollbar-thumb:hover{background:rgba(255,255,255,0.24)}

.shell{display:flex;height:100vh;width:100vw;overflow:hidden;background:var(--bg)}
.sidebar{width:248px;min-width:248px;background:#141417;border-right:1px solid var(--border);display:flex;flex-direction:column;transition:width .18s ease,min-width .18s ease}
.sidebar.collapsed{width:0;min-width:0;overflow:hidden;border-right:none}
.sb-head{display:flex;align-items:center;gap:10px;padding:13px 14px 10px}
.lk-logo{width:28px;height:28px;border-radius:8px;background:radial-gradient(circle at 26% 22%,#0ea5e9 0%,#0d2547 52%,#07101f 100%);border:1px solid rgba(125,211,252,0.28);display:grid;place-items:center;flex-shrink:0;box-shadow:0 4px 16px rgba(14,165,233,0.28)}
.brand-txt{display:flex;flex-direction:column;line-height:1.15}
.brand-txt b{font-size:13.5px;letter-spacing:-.2px;color:#fff}
.brand-txt span{font-size:10.5px;color:var(--dim)}
.new-btn{margin:4px 12px 10px;padding:7px 11px;border-radius:8px;background:rgba(255,255,255,0.06);border:1px solid var(--border);color:#f4f4f5;font:600 12px var(--font);cursor:pointer;display:flex;align-items:center;justify-content:center;gap:6px;transition:all .14s}
.new-btn:hover{background:rgba(255,255,255,0.11);border-color:var(--border-hi)}
.sb-sec{padding:8px 12px 4px;font-size:10px;font-weight:600;text-transform:uppercase;letter-spacing:.75px;color:var(--dim)}
.nav-list{padding:0 8px;display:flex;flex-direction:column;gap:2px}
.nav-btn{width:100%;background:transparent;border:1px solid transparent;border-radius:8px;color:var(--text-2);padding:6.5px 10px;font:500 12.5px var(--font);cursor:pointer;display:flex;align-items:center;gap:9px;text-align:left;transition:all .12s}
.nav-btn svg{width:14px;height:14px;opacity:.7;flex-shrink:0}
.nav-btn:hover{background:var(--bg-hover);color:#fff}
.nav-btn.active{background:rgba(255,255,255,0.08);color:#fff}
.nav-btn.active svg{opacity:1;color:#fff}
.sb-sessions{flex:1;overflow-y:auto;padding:2px 8px;display:flex;flex-direction:column;gap:2px}
.sess-item{display:flex;align-items:center;justify-content:space-between;gap:6px;padding:6px 9px;border-radius:7px;cursor:pointer;font-size:12px;color:var(--text-2)}
.sess-dot{width:7px;height:7px;border-radius:50%;flex-shrink:0}
.sess-dot.run{background:#34d399;box-shadow:0 0 8px rgba(52,211,153,0.75);animation:swapPulse 1.3s ease-in-out infinite}
.sess-dot.pause{background:#f59e0b}
.lk-activity{display:flex;flex-direction:column;gap:3px;padding:8px 12px;border-radius:10px;background:#1a1a1e;border:1px solid var(--border);max-width:660px;margin:4px 0}
.lk-act-row{display:flex;align-items:center;gap:8px;font:500 12.5px var(--font);color:#e4e4e7}
.lk-act-sub{font:400 11.5px var(--mono);color:var(--dim);padding-left:22px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-height:15px}
.bg-run-banner{margin:10px 0;padding:11px 14px;border-radius:11px;background:#1c1c21;border:1px solid rgba(96,165,250,0.32);display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
.bg-run-banner.paused{border-color:rgba(245,158,11,0.38)}
.pause-btn{display:none;align-items:center;gap:5px;padding:5px 11px;border-radius:8px;background:rgba(255,255,255,0.08);border:1px solid var(--border);color:#f4f4f5;font:600 11.5px var(--font);cursor:pointer;transition:all .14s}
.pause-btn:hover{background:rgba(255,255,255,0.14)}
.sess-item:hover{background:var(--bg-hover)}
.sess-item.active{background:rgba(255,255,255,0.08);color:#fff}
.sess-item .s-title{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1}
.sess-item button{opacity:0;background:none;border:none;color:var(--dim);cursor:pointer;font-size:11px;padding:2px 4px}
.sess-item:hover button{opacity:1}
.sess-item button:hover{color:var(--red)}
.sb-hw{margin:10px;padding:10px 11px;border-radius:10px;background:#1a1a1e;border:1px solid var(--border);font-size:11px;color:var(--dim)}
.sb-hw-top{display:flex;justify-content:space-between;color:var(--text-2);font-weight:600;margin-bottom:5px}
.hw-bar{height:4px;border-radius:99px;background:rgba(255,255,255,0.08);overflow:hidden;margin:5px 0}
.hw-bar-fill{height:100%;background:linear-gradient(90deg,#60a5fa,#a855f7);border-radius:99px;transition:width .35s}
.sb-hw-meta{display:flex;justify-content:space-between;font-family:var(--mono);font-size:10.5px}

.center{flex:1;display:flex;flex-direction:column;min-width:0;position:relative;background:#09090b;transition:flex .18s ease}
.shell.is-home .center{background:radial-gradient(62% 260px at 50% -20px,rgba(255,136,77,0.24),rgba(52,211,153,0.12) 45%,rgba(168,85,247,0.10) 72%,transparent 100%),#09090b}
.shell.is-home .topbar{height:60px;min-height:60px;padding:0 28px;border-bottom:none;background:transparent}
.shell.is-home #messages{display:none}
.shell.is-home .home-stage{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:0 24px 56px;gap:22px}
.shell:not(.is-home) .home-stage{display:contents}
.shell:not(.is-home) #welcomeHero,.shell:not(.is-home) #homePills{display:none !important}
.shell.is-home .composer-dock{width:100%;max-width:740px;padding:0}
.shell.is-home .composer-box{background:#232429;border:1px solid rgba(255,255,255,0.1);border-radius:16px;padding:14px 16px 11px;box-shadow:0 22px 64px rgba(0,0,0,0.65)}
.shell.is-home textarea#prompt{min-height:76px;font-size:15px}
.shell.split-open .center{flex:0 0 415px;min-width:340px;max-width:460px;background:#141416;border-right:1px solid var(--border)}
.shell.split-open .messages{padding:16px 16px 10px}
.shell.split-open .composer-dock{padding:6px 12px 12px}
.topbar{height:48px;min-height:48px;padding:0 12px;border-bottom:1px solid var(--border);display:flex;align-items:center;gap:6px;background:rgba(17,17,19,0.92);backdrop-filter:blur(12px);overflow-x:auto;overflow-y:hidden;scrollbar-width:none}
.topbar::-webkit-scrollbar{display:none}
.top-nav-link{background:transparent;border:none;color:#a1a1aa;padding:5px 10px;border-radius:7px;font:500 13px var(--font);cursor:pointer;transition:color .12s}
.top-nav-link:hover{color:#fff}
.shell:not(.is-home) .home-only-nav{display:none !important}
.hero{max-width:740px;width:100%;display:flex;flex-direction:column;align-items:center;text-align:center}
.hero-emblem{width:62px;height:62px;border-radius:17px;background:radial-gradient(circle at 26% 20%,#0ea5e9 0%,#0d2547 52%,#07101f 100%);border:1.5px solid rgba(125,211,252,0.34);display:grid;place-items:center;margin-bottom:22px;box-shadow:0 16px 48px rgba(14,165,233,0.32),0 0 28px rgba(52,211,153,0.16)}
.hero h1{font-size:clamp(2.25rem,4.6vw,3.5rem);font-weight:700;letter-spacing:-.04em;color:#fafafa;margin-bottom:10px;line-height:1.06}
.hero p{font-size:15.5px;color:#8e8e99;max-width:560px;margin:0;line-height:1.5}
.home-pills{display:flex;flex-wrap:wrap;justify-content:center;gap:10px;max-width:740px}
.home-pill{background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.11);color:#d4d4d8;border-radius:999px;padding:8px 16px;font:500 12.5px var(--font);cursor:pointer;transition:all .14s;display:inline-flex;align-items:center;gap:7px}
.home-pill:hover{background:rgba(255,255,255,0.09);border-color:rgba(255,255,255,0.24);color:#fff;transform:translateY(-1px)}
.mm-chip{background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.08);color:#c4c4cc;border-radius:7px;padding:3px 7.5px;font:500 11px var(--font);cursor:pointer;display:inline-flex;align-items:center;gap:4px;transition:all .12s;white-space:nowrap}
.mm-chip:hover{background:rgba(255,255,255,0.11);border-color:rgba(255,255,255,0.2);color:#fff}
.mm-chip.active{border-color:rgba(52,211,153,0.45);color:#a7f3d0;background:rgba(52,211,153,0.1)}
.pipe-ribbon{display:flex;align-items:center;gap:6px;padding:6px 12px;background:#141417;border-bottom:1px solid var(--border);font:500 11px var(--mono);color:var(--dim);overflow-x:auto;white-space:nowrap}
.pipe-step{display:inline-flex;align-items:center;gap:5px;padding:2.5px 8px;border-radius:6px;background:rgba(255,255,255,0.03);border:1px solid transparent;cursor:pointer;transition:all .14s}
.pipe-step:hover{background:rgba(255,255,255,0.07);color:#f4f4f5}
.pipe-step.active{background:rgba(255,107,87,0.14);border-color:rgba(255,107,87,0.4);color:#fecaca}
.pipe-step.done{background:rgba(52,211,153,0.12);border-color:rgba(52,211,153,0.3);color:#6ee7b7}
.pipe-arrow{opacity:.35}
.shell.split-open .topbar{background:#141416}
.shell.split-open .model-pill{max-width:190px}
.brand-chip{display:inline-flex;align-items:center;gap:7px;padding:4px 8px 4px 5px;border-radius:8px;background:transparent;border:1px solid transparent;color:#f4f4f5;font:600 12.5px var(--font);cursor:pointer;transition:all .12s}
.brand-chip:hover{background:var(--bg-hover);border-color:var(--border)}
.brand-heart{width:21px;height:21px;border-radius:6px;background:radial-gradient(circle at 26% 22%,#0ea5e9 0%,#0d2547 52%,#07101f 100%);border:1px solid rgba(125,211,252,0.3);display:grid;place-items:center;flex-shrink:0}
.icon-btn{width:29px;height:29px;border-radius:8px;background:transparent;border:1px solid transparent;color:var(--text-2);cursor:pointer;display:grid;place-items:center;transition:all .12s;flex-shrink:0}
.icon-btn:hover{background:var(--bg-hover);color:#fff}
.icon-btn svg{width:15px;height:15px}
.model-pill{background:#1c1c20;border:1px solid var(--border);color:var(--text);padding:4px 9px;border-radius:8px;font:500 12px var(--font);cursor:pointer;display:inline-flex;align-items:center;gap:6px;transition:all .13s;max-width:220px;min-width:86px;flex-shrink:1}
.model-pill:hover{border-color:var(--border-hi);background:var(--bg-hover)}
.model-pill span.m-txt{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.dot{width:6px;height:6px;border-radius:50%;flex-shrink:0}
.model-pill.ok .dot{background:var(--green)}
.model-pill.none .dot{background:var(--gold)}
.unload-btn{background:transparent;border:1px solid var(--border);color:var(--text-2);padding:4px 7px;border-radius:7px;font:500 11px var(--font);cursor:pointer;display:none;align-items:center;gap:4px;transition:all .12s}
.unload-btn:hover{background:rgba(248,113,113,0.14);border-color:rgba(248,113,113,0.35);color:#fecaca}
.unload-btn svg{width:12px;height:12px}
.kbd{font:500 10px var(--mono);color:var(--dim);background:rgba(255,255,255,0.05);border-radius:4px;padding:1px 4px}
.spacer{flex:1}
.seg{display:inline-flex;background:#1a1a1e;border:1px solid var(--border);border-radius:8px;padding:2px;gap:1px}
.seg button{background:transparent;border:none;color:var(--dim);padding:3.5px 9px;border-radius:6px;font:500 11.5px var(--font);cursor:pointer;transition:all .12s}
.seg button:hover{color:var(--text)}
.seg button.active{background:#2a2a30;color:#fff}
.shell.split-open .hide-on-split{display:none !important}
.hdr-pill{background:#1c1c20;border:1px solid var(--border);color:var(--text-2);padding:4.5px 9px;border-radius:8px;font:500 11.5px var(--font);cursor:pointer;display:inline-flex;align-items:center;gap:5px;transition:all .12s;white-space:nowrap}
.hdr-pill:hover{border-color:var(--border-hi);background:var(--bg-hover);color:#fff}
.hdr-pill.primary-pill{background:#f4f4f5;color:#111113;border-color:transparent;font-weight:600}
.hdr-pill.primary-pill:hover{background:#fff;color:#000}
.hdr-pill svg{width:13px;height:13px}

.disclaimer{font-size:12px;color:#fde68a;background:rgba(120,53,15,0.22);border:1px solid rgba(245,158,11,0.26);border-radius:10px;padding:8px 13px;margin:10px auto 0;max-width:760px;display:none}
.messages{flex:1;overflow-y:auto;padding:26px 24px 12px;display:flex;flex-direction:column;gap:18px}
.hero-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;width:100%;text-align:left}
@media(max-width:680px){.hero-grid{grid-template-columns:1fr}}
.h-card{background:#18181b;border:1px solid var(--border);border-radius:12px;padding:13px 15px;cursor:pointer;transition:all .14s ease;display:flex;gap:12px;align-items:flex-start}
.h-card:hover{background:#202024;border-color:rgba(255,255,255,0.18);transform:translateY(-1px)}
.h-ic{width:32px;height:32px;border-radius:9px;background:rgba(255,255,255,0.05);border:1px solid var(--border);display:grid;place-items:center;color:#e4e4e7;flex-shrink:0}
.h-ic.gold{color:#fbbf24}.h-ic.green{color:#34d399}.h-ic.purple{color:#c084fc}
.h-ic svg{width:16px;height:16px}
.h-card b{display:block;font-size:13px;font-weight:600;color:#f4f4f5;margin-bottom:2px}
.h-card span{font-size:12px;color:var(--dim);line-height:1.42}

.insp-wrap{max-width:720px;width:100%;margin-top:20px;text-align:left}
.insp-hdr{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;font-size:11px;font-weight:600;letter-spacing:.3px;color:var(--dim)}
.insp-pills{display:flex;flex-wrap:wrap;gap:6px}
.insp-pill{background:#18181b;border:1px solid var(--border);color:var(--text-2);border-radius:99px;padding:5px 12px;font:500 12px var(--font);cursor:pointer;transition:all .13s}
.insp-pill:hover{border-color:var(--border-hi);color:#fff;background:#232328}
.insp-pill.med{border-color:rgba(52,211,153,0.24);color:#a7f3d0}
.insp-pill.med:hover{background:rgba(52,211,153,0.1);border-color:var(--green)}

.msg{max-width:740px;width:100%;margin:0 auto;display:flex;flex-direction:column;gap:6px}
.msg.user .bubble{align-self:flex-end;background:#26262b;border:1px solid rgba(255,255,255,0.06);border-radius:14px 14px 4px 14px;padding:10px 14px;max-width:86%;color:#f4f4f5;font-size:13.5px}
.msg.assistant .bubble{align-self:flex-start;background:transparent;border:none;padding:2px 0;width:100%}
.msg-asst-hdr{display:flex;align-items:center;gap:7px;margin-bottom:5px;font:600 12.5px var(--font);color:#f4f4f5}
.msg-meta{font:500 11px var(--mono);color:var(--dim);display:flex;gap:8px;align-items:center;margin-top:2px}

.md h1,.md h2,.md h3{margin:12px 0 6px;color:#fff;font-weight:600;letter-spacing:-.02em}
.md h1{font-size:18px}.md h2{font-size:15.5px}.md h3{font-size:14px}
.md p{margin:6px 0;color:#d4d4d8;line-height:1.62}
.md ul,.md ol{margin:6px 0 6px 20px;color:#d4d4d8}
.md blockquote{border-left:2px solid rgba(255,255,255,0.22);padding:4px 12px;color:var(--dim);margin:8px 0;background:rgba(255,255,255,0.025);border-radius:0 8px 8px 0}
.md code{font:12px var(--mono);background:#222226;border:1px solid var(--border);padding:1px 5px;border-radius:5px;color:#e4e4e7}
.md table{border-collapse:collapse;margin:10px 0;width:100%;font-size:12.5px}
.md th,.md td{border:1px solid var(--border);padding:6px 9px;text-align:left}
.md th{background:#1c1c20;color:#f4f4f5}
.code-wrap{margin:10px 0;border:1px solid var(--border);border-radius:10px;overflow:hidden;background:#161619}
.code-hdr{display:flex;justify-content:space-between;align-items:center;padding:6px 12px;background:#1d1d21;font:500 11px var(--mono);color:var(--dim);border-bottom:1px solid var(--border)}
.code-hdr button{background:rgba(255,255,255,0.06);color:var(--text-2);border:1px solid var(--border);border-radius:6px;padding:2px 8px;font-size:11px;cursor:pointer;margin-left:6px}
.code-hdr button:hover{border-color:var(--border-hi);color:#fff}
.code-wrap pre{padding:12px 14px;overflow-x:auto;font:12.5px/1.52 var(--mono);color:#e4e4e7}
details.think{background:#18181c;border:1px solid var(--border);border-radius:10px;padding:7px 11px;margin-bottom:8px;font-size:12px;color:var(--text-2)}
details.think summary{cursor:pointer;color:#a1a1aa;font-weight:500;display:flex;align-items:center;gap:7px;user-select:none}
details.think summary:hover{color:#f4f4f5}
.think-body{margin-top:8px;padding:8px 10px 4px;border-top:1px solid var(--border);max-height:200px;overflow-y:auto;white-space:pre-wrap;word-break:break-word;font:400 12.2px/1.55 var(--font);color:#a1a1aa}
/* Sleek Shimmer & Orbital Thinking Pulse */
@keyframes lkSpin{to{transform:rotate(360deg)}}
@keyframes lkShimmer{0%{background-position:200% 0}100%{background-position:-200% 0}}
@keyframes lkPulseDot{0%,80%,100%{opacity:.25;transform:scale(.85)}40%{opacity:1;transform:scale(1.15)}}
.lk-thinking{display:inline-flex;align-items:center;gap:10px;padding:6px 12px;border-radius:10px;background:#1c1c20;border:1px solid var(--border)}
.lk-orb{width:14px;height:14px;border-radius:50%;border:2px solid rgba(255,255,255,0.14);border-top-color:#ff6b57;border-right-color:#a855f7;animation:lkSpin .85s linear infinite;flex-shrink:0}
.lk-shimmer{font:500 12.5px var(--font);background:linear-gradient(90deg,#71717a 0%,#f4f4f5 45%,#a1a1aa 75%,#71717a 100%);background-size:220% 100%;-webkit-background-clip:text;background-clip:text;color:transparent;animation:lkShimmer 2.2s linear infinite}
.lk-dots{display:inline-flex;gap:3px;align-items:center}
.lk-dots i{width:3.5px;height:3.5px;border-radius:50%;background:#a1a1aa;display:block;animation:lkPulseDot 1.2s ease-in-out infinite}
.lk-dots i:nth-child(2){animation-delay:.18s}
.lk-dots i:nth-child(3){animation-delay:.36s}
.lk-think-tail{font:500 11.5px var(--mono);color:var(--dim);max-width:340px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
details.tool{background:#1b1b1f;border:1px solid var(--border);border-radius:11px;padding:9px 12px;margin:7px 0;font-size:12px;transition:border-color .13s}
details.tool:hover{border-color:rgba(255,255,255,0.16)}
details.tool summary{cursor:pointer;display:flex;align-items:center;gap:8px;color:#f4f4f5;font-weight:500;list-style:none}
details.tool summary::-webkit-details-marker{display:none}
.t-card-foot{display:flex;align-items:center;gap:6px;margin-top:8px;padding-top:7px;border-top:1px solid rgba(255,255,255,0.06)}
.t-card-foot button{background:#25252a;border:1px solid var(--border);color:#d4d4d8;border-radius:7px;padding:3px 9px;font:500 11px var(--font);cursor:pointer;transition:all .12s}
.t-card-foot button:hover{background:#2f2f36;color:#fff;border-color:var(--border-hi)}
.t-badge{padding:1.5px 6px;border-radius:5px;font:600 10px var(--mono)}
.t-badge.ok{background:rgba(52,211,153,0.14);color:var(--green)}.t-badge.err{background:rgba(248,113,113,0.14);color:var(--red)}.t-badge.run{background:rgba(255,255,255,0.1);color:#f4f4f5;animation:lkPulseDot 1.3s ease-in-out infinite}
.diff-box{font:11.5px var(--mono);white-space:pre-wrap;margin-top:8px;background:#121215;padding:9px;border-radius:8px;max-height:240px;overflow:auto;border:1px solid var(--border)}
.d-add{color:#4ade80}.d-del{color:#f87171}.d-hdr{color:#93c5fd}
.media-strip{display:flex;flex-wrap:wrap;gap:8px;margin:6px 0}
.media-strip img{max-height:170px;max-width:260px;border-radius:9px;border:1px solid var(--border);cursor:zoom-in;object-fit:contain;background:#000}
.media-strip video{max-height:200px;max-width:340px;border-radius:9px;border:1px solid var(--border);background:#000}
.media-strip audio{height:36px;max-width:300px}
.kf-strip{display:flex;gap:4px;margin-top:4px;flex-wrap:wrap}
.kf-strip img{height:44px;border-radius:4px;border:1px solid var(--border)}

.composer-dock{padding:10px 20px 18px;background:transparent;position:relative}
.composer-box{max-width:740px;margin:0 auto;background:#1c1c20;border:1px solid rgba(255,255,255,0.1);border-radius:16px;padding:11px 12px 9px;box-shadow:0 12px 36px rgba(0,0,0,0.38);transition:border-color .14s,box-shadow .14s;position:relative}
.composer-box:focus-within{border-color:rgba(255,255,255,0.24);box-shadow:0 12px 42px rgba(0,0,0,0.5)}
.attach-bar{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:6px}
.attach-bar:empty{display:none}
.achip{background:#26262b;border:1px solid var(--border);border-radius:8px;padding:3px 8px;font-size:11.5px;display:inline-flex;align-items:center;gap:6px}
.achip img{height:22px;width:22px;object-fit:cover;border-radius:4px}
.achip button{background:none;border:none;color:var(--red);cursor:pointer;font-weight:700}
textarea#prompt{width:100%;background:transparent;color:#f4f4f5;border:none;font:14px/1.5 var(--font);resize:none;min-height:42px;max-height:180px;outline:none;padding:2px 4px}
textarea#prompt::placeholder{color:#71717a}
.comp-foot{display:flex;align-items:center;gap:5px;margin-top:6px;padding-top:6px;border-top:1px solid rgba(255,255,255,0.06)}
.ctrl-pop-wrap{position:relative}
.ctrl-popover{display:none;position:absolute;bottom:38px;left:0;width:305px;background:#1c1c21;border:1px solid rgba(255,255,255,0.14);border-radius:12px;padding:10px;box-shadow:0 18px 50px rgba(0,0,0,0.65);z-index:45;flex-direction:column;gap:8px}
.shell.split-open .ctrl-popover{left:-72px;width:290px}
.ctrl-popover.open{display:flex}
.ctrl-popover label{font-size:10.5px;font-weight:600;color:var(--dim);text-transform:uppercase;letter-spacing:.5px;display:block;margin-bottom:3px}
.mini-sel{width:100%;background:#131316;border:1px solid var(--border);color:#e4e4e7;border-radius:7px;padding:5px 8px;font:500 11.5px var(--font);cursor:pointer;outline:none}
.mini-sel:hover{border-color:var(--border-hi)}
.mini-sel option{background:#18181b;color:#f4f4f5}
.send-btn{width:30px;height:30px;background:#f4f4f5;color:#111113;border:none;border-radius:999px;padding:0;font:700 14px var(--font);cursor:pointer;display:inline-flex;align-items:center;justify-content:center;transition:all .13s;flex-shrink:0}
.send-btn:hover{background:#fff;transform:scale(1.04)}
.stop-btn{background:#dc2626;color:#fff;border:none;border-radius:8px;padding:5px 11px;font:600 11.5px var(--font);cursor:pointer;display:none}
.icon-btn.rec{background:rgba(248,113,113,0.18);border-color:var(--red);color:#fecaca}

.drawer{width:420px;max-width:46vw;border-left:1px solid var(--border);background:#141417;display:flex;flex-direction:column;transition:all .16s ease}
.drawer.wide{flex:1;width:auto;max-width:none;border-left:none;background:#111113;padding:8px 10px 10px 10px}
.drawer.hidden{display:none}
.drawer-hdr{height:48px;padding:0 14px;border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between;gap:8px}
.drawer.wide .drawer-hdr{display:none}
.drawer-hdr b{font-size:13px;color:#fff}
.drawer-body{flex:1;overflow-y:auto;padding:14px;display:flex;flex-direction:column;gap:12px}
.drawer.wide #drawer-preview{padding:0;gap:0;overflow:hidden;border-radius:12px;border:1px solid rgba(255,255,255,0.1);background:#18181b;box-shadow:0 20px 60px rgba(0,0,0,0.45)}
.prev-toolbar{display:flex;align-items:center;gap:8px;padding:8px 12px;background:#18181b;border-bottom:1px solid var(--border);min-height:46px}
.prev-mode-seg{display:inline-flex;background:#111113;border:1px solid var(--border);border-radius:8px;padding:2px;gap:2px;flex-shrink:0}
.prev-mode-seg button{background:transparent;border:none;color:var(--dim);padding:3.5px 9px;border-radius:6px;font:600 11.5px var(--font);cursor:pointer;display:inline-flex;align-items:center;gap:4px}
.prev-mode-seg button.active{background:#27272b;color:#fff}
.prev-url-pill{flex:1;min-width:140px;max-width:460px;margin:0 auto;display:flex;align-items:center;gap:6px;background:#111113;border:1px solid var(--border);border-radius:9px;padding:3px 8px}
.prev-url{flex:1;min-width:80px;background:transparent;color:#d4d4d8;border:none;padding:2px 4px;font:500 11.5px var(--mono);outline:none;text-align:center}
.prev-url:focus{color:#fff;text-align:left}
.prev-vp{display:inline-flex;gap:1px}
.prev-vp button{background:transparent;border:none;color:var(--dim);padding:3px 5px;border-radius:5px;font-size:12px;cursor:pointer}
.prev-vp button.active,.prev-vp button:hover{background:#27272b;color:#fff}
.prev-stage{flex:1;min-height:420px;display:flex;justify-content:center;align-items:stretch;background:#0e0e10;overflow:hidden;padding:0}
.prev-stage.tablet{padding:14px}.prev-stage.mobile{padding:14px}
.prev-stage.tablet iframe#htmlPreview{width:768px;max-width:100%;border-radius:10px;border:1px solid var(--border);box-shadow:0 16px 40px rgba(0,0,0,0.5)}
.prev-stage.mobile iframe#htmlPreview{width:390px;max-width:100%;border-radius:18px;border:1px solid var(--border);box-shadow:0 16px 40px rgba(0,0,0,0.5)}
iframe#htmlPreview{width:100%;height:100%;min-height:420px;border:none;background:#fff;transition:width .18s ease}
.code-view-pane{display:none;flex:1;min-height:0;background:#0e0e11}
.code-view-pane.open{display:flex}
.cv-tree{width:215px;min-width:175px;border-right:1px solid var(--border);overflow-y:auto;padding:8px 6px;background:#141418;display:flex;flex-direction:column;gap:2px}
.cv-file{padding:5.5px 9px;border-radius:7px;font:500 11.5px var(--mono);color:var(--text-2);cursor:pointer;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;display:flex;align-items:center;gap:7px;transition:all .12s}
.cv-file:hover{background:#202026;color:#fff}
.cv-file.active{background:rgba(56,189,248,0.14);color:#e0f2fe;border:1px solid rgba(56,189,248,0.28)}
.cv-main{flex:1;min-width:0;display:flex;flex-direction:column;background:#0d0e12}
.cv-bar{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:7px 14px;background:#141418;border-bottom:1px solid var(--border);font:500 11.5px var(--mono);color:var(--text-2)}
.cv-bar-left{display:flex;align-items:center;gap:8px;min-width:0}
.cv-lang{padding:1.5px 7px;border-radius:5px;background:rgba(56,189,248,0.14);color:#7dd3fc;font-size:10px;font-weight:700;text-transform:uppercase}
.cv-editor{flex:1;overflow:auto;padding:12px 0;font:12.5px/1.62 var(--mono);color:#d4d4d8;background:#0d0e12;tab-size:2}
.cv-line{display:flex;padding:0 16px 0 0;min-height:20px}
.cv-line:hover{background:rgba(255,255,255,0.035)}
.cv-ln{width:48px;min-width:48px;padding-right:14px;text-align:right;color:#52525b;user-select:none;font-size:11.5px}
.cv-code{white-space:pre;flex:1}
.tok-com{color:#6a9955;font-style:italic}
.tok-str{color:#ce9178}
.tok-kw{color:#c586c0}
.tok-tag{color:#569cd6}
.tok-attr{color:#9cdcfe}
.tok-num{color:#b5cea8}
.tok-fn{color:#dcdcaa}
.tok-punc{color:#808080}
.voice-bar{display:none;align-items:center;gap:8px;flex-wrap:wrap;padding:8px 10px;margin-bottom:8px;border-radius:11px;background:#151519;border:1px solid rgba(255,255,255,0.12)}
.voice-bar.open{display:flex}
.voice-dot{width:8px;height:8px;border-radius:50%;background:var(--dim);flex-shrink:0}
.voice-dot.live{background:#60a5fa;box-shadow:0 0 10px rgba(96,165,250,0.8);animation:lkPulseDot 1s ease-in-out infinite}
.voice-dot.rec{background:#f87171;box-shadow:0 0 10px rgba(248,113,113,0.9);animation:lkPulseDot .8s ease-in-out infinite}
.voice-dot.speak{background:#34d399;box-shadow:0 0 10px rgba(52,211,153,0.8);animation:lkPulseDot .9s ease-in-out infinite}
.voice-meter{display:inline-flex;align-items:center;gap:2px;height:18px;padding:0 5px;border-radius:6px;background:#0e0e11;border:1px solid var(--border)}
.voice-meter i{display:block;width:2.5px;height:4px;border-radius:2px;background:#60a5fa;transition:height .06s linear,background .12s}
.voice-db{font:600 10px var(--mono);color:var(--dim);min-width:42px;text-align:right}
.voice-row2{display:flex;align-items:center;gap:6px;width:100%;flex-wrap:wrap;padding-top:5px;border-top:1px solid rgba(255,255,255,0.06)}
.voice-mini-sel{background:#111113;color:#e4e4e7;border:1px solid var(--border);border-radius:7px;padding:3px 7px;font:500 11px var(--font);outline:none;max-width:205px}
.talk-pill{background:transparent;border:1px solid transparent;color:var(--text-2);border-radius:8px;padding:4px 8px;font:500 12px var(--font);cursor:pointer;display:inline-flex;align-items:center;gap:5px;transition:all .12s}
.talk-pill:hover,.talk-pill.active{background:#26262b;border-color:var(--border);color:#fff}
.speak-mini{background:transparent;border:1px solid var(--border);color:var(--dim);border-radius:6px;padding:1px 7px;font:500 10.5px var(--font);cursor:pointer}
.speak-mini:hover{border-color:var(--border-hi);color:#fff}
.card{background:#1a1a1e;border:1px solid var(--border);border-radius:11px;padding:12px 13px;display:flex;flex-direction:column;gap:8px}
.card-hdr{display:flex;justify-content:space-between;align-items:center;gap:8px}
.card-hdr b{font-size:12.5px;font-weight:600;color:#f4f4f5}
.card input,.card select,.card textarea{background:#111113;color:#f4f4f5;border:1px solid var(--border);border-radius:8px;padding:7px 10px;font:12.5px var(--font);width:100%;outline:none}
.card input:focus,.card select:focus,.card textarea:focus{border-color:var(--border-hi)}
.btn{background:#232328;color:#f4f4f5;border:1px solid var(--border);border-radius:8px;padding:6.5px 11px;cursor:pointer;font:500 12px var(--font);white-space:nowrap;transition:all .12s}
.btn:hover{border-color:var(--border-hi);background:#2c2c33}
.btn.primary{background:#f4f4f5;border-color:transparent;color:#111113;font-weight:600}
.btn.primary:hover{background:#fff}
.btn.gold{background:linear-gradient(135deg,#ff6b57,#a855f7);border-color:transparent;color:#fff;font-weight:600}
.btn.danger{background:rgba(220,38,38,0.16);border-color:rgba(248,113,113,0.32);color:#fecaca}
.pill{background:#222227;border:1px solid var(--border);color:#d4d4d8;padding:3.5px 8.5px;border-radius:7px;font:500 11.5px var(--font);cursor:pointer;transition:all .12s}
.pill:hover{border-color:var(--border-hi);background:#2b2b32;color:#fff}
.file-row{display:flex;justify-content:space-between;align-items:center;padding:6px 9px;border-radius:8px;cursor:pointer;font-size:12.5px;color:var(--text-2)}
.file-row:hover{background:var(--bg-hover);color:#fff}
.guard-pill{background:rgba(96,165,250,0.1);border:1px solid rgba(96,165,250,0.24);border-radius:8px;padding:7px 10px;font:500 11.5px var(--mono);color:#93c5fd}
.demo-chips{display:flex;flex-wrap:wrap;gap:5px}
.demo-chips button{background:#222227;border:1px solid var(--border);color:var(--text-2);border-radius:99px;padding:3px 9px;font-size:11px;cursor:pointer}
.demo-chips button:hover{border-color:var(--border-hi);color:#fff}

/* ═══ Wave 1.5: AnvilTerm-Inspired Floating Voice Pill + Live Transcript ═══ */
@property --lkva{syntax:'<angle>';inherits:false;initial-value:0deg}
@keyframes lkvSheen{to{--lkva:360deg}}
@keyframes lkvBlink{to{visibility:hidden}}
@keyframes lkvBusy{50%{transform:scale(.9);filter:brightness(1.25)}}
@keyframes lkvWordIn{from{opacity:0;filter:blur(3px)}to{opacity:1;filter:none}}
.lkv-overlay{
  --lvl:0;
  position:fixed;bottom:-110px;left:50%;transform:translateX(-50%);
  width:min(620px,calc(100vw - 24px));height:58px;
  background:linear-gradient(180deg,rgba(22,25,36,0.95),rgba(12,14,22,0.97));
  border:1px solid rgba(255,255,255,0.09);border-radius:999px;
  backdrop-filter:blur(22px) saturate(1.4);-webkit-backdrop-filter:blur(22px) saturate(1.4);
  display:flex;align-items:center;gap:10px;padding:0 8px 0 10px;
  transition:bottom .42s cubic-bezier(0.22,1.2,0.36,1),box-shadow .12s linear;
  z-index:260;
  box-shadow:0 18px 50px rgba(0,0,0,0.58),
             0 0 calc(16px + var(--lvl)*46px) rgba(45,212,191,calc(0.14 + var(--lvl)*0.38)),
             inset 0 1px 0 rgba(255,255,255,0.07);
}
.lkv-overlay:not(.active),.lkv-overlay:not(.active) .lkv-transcript{backdrop-filter:none;-webkit-backdrop-filter:none}
.lkv-overlay.active{bottom:22px}
.lkv-overlay::before{
  content:'';position:absolute;inset:-1px;border-radius:inherit;padding:1.2px;pointer-events:none;
  background:conic-gradient(from var(--lkva,0deg),transparent 0 54%,rgba(45,212,191,0.82) 70%,rgba(167,139,250,0.82) 84%,transparent 96%);
  -webkit-mask:linear-gradient(#000 0 0) content-box,linear-gradient(#000 0 0);
  -webkit-mask-composite:xor;mask-composite:exclude;
  opacity:calc(0.35 + var(--lvl)*0.65);
}
.lkv-overlay.active::before{animation:lkvSheen 3.2s linear infinite}
.lkv-transcript{
  position:absolute;bottom:calc(100% + 12px);left:50%;transform:translateX(-50%) translateY(6px);
  width:min(640px,calc(100vw - 24px));box-sizing:border-box;
  max-height:calc(1.52em*4 + 24px);overflow-y:auto;
  font:500 15px/1.52 var(--font);letter-spacing:.005em;color:#f1f5f9;text-align:left;
  background:rgba(13,15,24,0.92);border:1px solid rgba(255,255,255,0.1);border-radius:16px;
  padding:11px 16px;backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);
  box-shadow:0 16px 42px rgba(0,0,0,0.52);opacity:0;pointer-events:none;
  transition:opacity .18s ease,transform .22s ease;
}
.lkv-overlay.has-text .lkv-transcript{opacity:1;transform:translateX(-50%) translateY(0)}
.lkv-transcript .vt-final{color:#f8fafc}
.lkv-transcript .vt-interim{color:rgba(226,232,240,0.56)}
.lkv-transcript .vt-caret{display:inline-block;width:2px;height:1.05em;margin-left:2px;vertical-align:-.15em;background:#2dd4bf;border-radius:1px;animation:lkvBlink 1s steps(2,start) infinite}
.lkv-transcript .vt-word{animation:lkvWordIn .2s ease-out both}
.lkv-orb{
  width:38px;height:38px;border-radius:50%;flex-shrink:0;position:relative;cursor:pointer;
  background:radial-gradient(circle at 35% 30%,#5eead4,#14b8a6 46%,#0f766e 100%);
  box-shadow:0 0 0 calc(var(--lvl)*9px) rgba(45,212,191,0.2),0 4px 14px rgba(20,184,166,0.45);
  transform:scale(calc(1 + var(--lvl)*0.12));transition:transform .08s linear,box-shadow .08s linear;
}
.lkv-orb::after{
  content:'';position:absolute;inset:0;margin:auto;width:18px;height:18px;background:#04221e;
  -webkit-mask:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='9' y='2' width='6' height='12' rx='3'/%3E%3Cpath d='M5 10a7 7 0 0 0 14 0M12 17v5'/%3E%3C/svg%3E") center/contain no-repeat;
  mask:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='9' y='2' width='6' height='12' rx='3'/%3E%3Cpath d='M5 10a7 7 0 0 0 14 0M12 17v5'/%3E%3C/svg%3E") center/contain no-repeat;
}
.lkv-overlay.busy .lkv-orb{animation:lkvBusy 1s ease-in-out infinite}
.lkv-wave{flex:1;min-width:90px;height:40px;display:block}
.lkv-timer{font:600 12px var(--mono);color:rgba(255,255,255,0.68);font-variant-numeric:tabular-nums;flex-shrink:0;min-width:32px;text-align:right}
.lkv-cost{font:500 11px var(--font);color:rgba(255,255,255,0.46);font-variant-numeric:tabular-nums;flex-shrink:0;white-space:nowrap}
.lkv-chip{
  background:rgba(46,232,255,0.09);color:#99f6e4;border:1px solid rgba(45,212,191,0.42);
  border-radius:999px;padding:4px 11px;font:600 11.5px var(--font);cursor:pointer;white-space:nowrap;flex-shrink:0;
  transition:all .14s;
}
.lkv-chip:hover{background:rgba(46,232,255,0.18);border-color:#2dd4bf;color:#fff}
.lkv-chip.cloud{background:rgba(56,189,248,0.12);border-color:rgba(56,189,248,0.5);color:#7dd3fc}
.lkv-chip.live{background:rgba(167,139,250,0.15);border-color:rgba(167,139,250,0.52);color:#ddd6fe}
.lkv-stop{
  width:38px;height:38px;border-radius:50%;background:rgba(255,255,255,0.07);border:1px solid rgba(255,255,255,0.13);
  display:flex;align-items:center;justify-content:center;cursor:pointer;flex-shrink:0;transition:all .14s;
}
.lkv-stop:hover{background:rgba(248,113,113,0.22);border-color:rgba(248,113,113,0.55);transform:scale(1.05)}
.lkv-stop i{display:block;width:11px;height:11px;border-radius:3px;background:#f87171}

/* ═══ Wave 1.5: Lovable-Style Compute Onboarding + Benchmark + Phone Tunnel ═══ */
.top-compute-pill{
  display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;
  background:rgba(45,212,191,0.09);border:1px solid rgba(45,212,191,0.3);color:#99f6e4;
  font:600 11.5px var(--font);cursor:pointer;white-space:nowrap;transition:all .14s;
}
.top-compute-pill:hover{background:rgba(45,212,191,0.18);border-color:rgba(45,212,191,0.6);color:#fff}
.top-compute-pill.cloud{background:rgba(168,85,247,0.14);border-color:rgba(168,85,247,0.45);color:#e9d5ff}
.top-phone-pill{
  display:inline-flex;align-items:center;gap:5px;padding:4px 10px;border-radius:999px;
  background:rgba(255,255,255,0.05);border:1px solid var(--border);color:var(--text-2);
  font:500 11.5px var(--font);cursor:pointer;white-space:nowrap;transition:all .14s;
}
.top-phone-pill:hover,.top-phone-pill.live{background:rgba(52,211,153,0.14);border-color:rgba(52,211,153,0.48);color:#6ee7b7}
.cmp-body{padding:16px 20px 20px;overflow-y:auto;display:flex;flex-direction:column;gap:14px}
.cmp-banner{
  display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;
  padding:12px 14px;border-radius:12px;background:linear-gradient(135deg,rgba(45,212,191,0.11),rgba(99,102,241,0.11));
  border:1px solid rgba(45,212,191,0.32);
}
.cmp-banner.warn{background:linear-gradient(135deg,rgba(245,158,11,0.14),rgba(168,85,247,0.12));border-color:rgba(245,158,11,0.42)}
.cmp-matrix{display:grid;grid-template-columns:repeat(5,1fr);gap:8px}
.cmp-mod{background:#12131a;border:1px solid var(--border);border-radius:10px;padding:9px 10px;display:flex;flex-direction:column;gap:4px}
.cmp-mod b{font-size:11.5px;color:#f8fafc}
.cmp-mod .cm-m{font:500 10.5px var(--mono);color:var(--dim);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.cmp-mod .cm-st{font:600 10px var(--mono);padding:2px 6px;border-radius:99px;align-self:flex-start}
.cm-st.runnable{background:rgba(52,211,153,0.15);color:#6ee7b7;border:1px solid rgba(52,211,153,0.35)}
.cm-st.safe_swap{background:rgba(56,189,248,0.15);color:#7dd3fc;border:1px solid rgba(56,189,248,0.35)}
.cm-st.cloud_needed{background:rgba(245,158,11,0.16);color:#fcd34d;border:1px solid rgba(245,158,11,0.4)}
.cmp-targets{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.cmp-card{
  background:#12131a;border:1.5px solid var(--border);border-radius:12px;padding:12px;cursor:pointer;
  display:flex;flex-direction:column;gap:5px;transition:all .15s;text-align:left;
}
.cmp-card:hover{border-color:rgba(255,255,255,0.28);transform:translateY(-1px);background:#171923}
.cmp-card.selected{border-color:#2dd4bf;background:rgba(45,212,191,0.08);box-shadow:0 0 0 1px rgba(45,212,191,0.25)}
.cmp-card .cc-top{display:flex;justify-content:space-between;align-items:center;gap:6px}
.cmp-card .cc-name{font:700 13px var(--font);color:#f8fafc}
.cmp-card .cc-sub{font-size:11.5px;color:var(--text-2);line-height:1.4}
.cmp-card .cc-tag{font:600 10px var(--mono);padding:2px 6px;border-radius:6px;background:rgba(255,255,255,0.07);color:#cbd5e1;white-space:nowrap;flex-shrink:0}
.cmp-section{background:#12131a;border:1px solid var(--border);border-radius:12px;padding:13px 14px;display:flex;flex-direction:column;gap:9px}
.cmp-dropzone{
  border:1.5px dashed rgba(45,212,191,0.42);border-radius:10px;padding:10px 12px;background:rgba(45,212,191,0.05);
  display:flex;align-items:center;justify-content:space-between;gap:10px;font-size:12px;color:#cbd5e1;cursor:pointer;
}
.cmp-dropzone.over{background:rgba(45,212,191,0.16);border-color:#2dd4bf}
.qr-wrap{display:flex;flex-direction:column;align-items:center;gap:12px;padding:16px;border-radius:14px;background:#0e1018;border:1px solid var(--border)}
.qr-wrap svg{width:210px;height:210px;box-shadow:0 12px 32px rgba(0,0,0,0.45)}
/* ═══ Wave 2: Codex-App-Style Plugins, 1-Tap Connectors, Skills & MCP Apps ═══ */
.plg-tabs{display:flex;gap:6px;padding:10px 18px 0;border-bottom:1px solid rgba(255,255,255,0.07);flex-wrap:wrap}
.plg-tab{background:transparent;border:none;border-bottom:2px solid transparent;color:var(--text-2);padding:8px 12px;font:600 12.5px var(--font);cursor:pointer;transition:all .14s}
.plg-tab:hover{color:#fff}
.plg-tab.active{color:#2dd4bf;border-bottom-color:#2dd4bf}
.plg-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}
.plg-card{background:#12131a;border:1px solid var(--border);border-radius:12px;padding:12px 13px;display:flex;flex-direction:column;gap:7px}
.plg-card.on{border-color:rgba(45,212,191,0.42);background:rgba(45,212,191,0.04)}
.plg-row{display:flex;align-items:center;justify-content:space-between;gap:8px}
.plg-name{font:700 13px var(--font);color:#f8fafc;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.plg-desc{font-size:11.5px;color:var(--text-2);line-height:1.45}
.plg-src-pill{font:600 10px var(--mono);padding:2px 7px;border-radius:99px;background:rgba(56,189,248,0.12);color:#7dd3fc;border:1px solid rgba(56,189,248,0.32);white-space:nowrap}
.plg-src-pill.codex{background:rgba(168,85,247,0.14);color:#e9d5ff;border-color:rgba(168,85,247,0.38)}
.plg-src-pill.claude{background:rgba(245,158,11,0.14);color:#fde68a;border-color:rgba(245,158,11,0.38)}
.plg-src-pill.agy{background:rgba(45,212,191,0.14);color:#99f6e4;border-color:rgba(45,212,191,0.38)}
.mcp-app-frame{width:100%;height:560px;border:none;border-radius:10px;background:#0b0d14}
/* ═══ Side-by-Side Live Blender 3D Viewer & Image-to-3D Studio ═══ */
.s3d-pane,.docked-app-pane{display:none;flex:1;min-height:0;flex-direction:column;background:#0b0d14;overflow:hidden}
.s3d-pane.open,.docked-app-pane.open{display:flex}
.s3d-bar{display:flex;align-items:center;gap:6px;padding:7px 10px;background:#12151f;border-bottom:1px solid var(--border);flex-wrap:wrap}
.s3d-status{display:inline-flex;align-items:center;gap:6px;font:600 11.5px var(--mono);color:#e2e8f0;padding:3px 9px;border-radius:99px;background:rgba(255,255,255,0.05);border:1px solid var(--border)}
.s3d-status.live{color:#6ee7b7;background:rgba(16,185,129,0.12);border-color:rgba(16,185,129,0.4)}
.s3d-status .s3d-dot{width:7px;height:7px;border-radius:50%;background:#64748b}
.s3d-status.live .s3d-dot{background:#34d399;box-shadow:0 0 8px #34d399}
.s3d-seg{display:inline-flex;background:#090b12;border:1px solid var(--border);border-radius:7px;padding:2px;gap:2px}
.s3d-seg button{background:transparent;border:none;color:var(--text-2);font:600 10.5px var(--font);padding:3px 7px;border-radius:5px;cursor:pointer}
.s3d-seg button.active,.s3d-seg button:hover{background:#23283b;color:#fff}
.s3d-btn{background:#181c29;border:1px solid var(--border);color:#cbd5e1;font:600 11px var(--font);padding:3.5px 8px;border-radius:7px;cursor:pointer;display:inline-flex;align-items:center;gap:4px;white-space:nowrap}
.s3d-btn:hover{border-color:#38bdf8;color:#fff}
.s3d-btn.teal{background:rgba(45,212,191,0.14);border-color:rgba(45,212,191,0.45);color:#99f6e4}
.s3d-btn.on{background:rgba(56,189,248,0.18);border-color:rgba(56,189,248,0.5);color:#bae6fd}
.s3d-stage{position:relative;flex:1;min-height:240px;display:flex;align-items:center;justify-content:center;background:radial-gradient(circle at 50% 40%,#151c2e 0%,#080a10 75%);overflow:hidden;touch-action:none}
.s3d-stage img{max-width:100%;max-height:100%;object-fit:contain;cursor:grab;display:block;user-select:none;-webkit-user-drag:none}
.s3d-stage img.dragging{cursor:grabbing}
.s3d-glb-canvas{display:none;width:100%;height:100%;cursor:grab;touch-action:none}
.s3d-glb-canvas.open{display:block}
.s3d-glb-canvas.dragging{cursor:grabbing}
.s3d-hud{position:absolute;top:10px;right:10px;display:none;font:700 11px var(--mono);padding:4px 10px;border-radius:99px;background:rgba(13,18,30,0.88);border:1px solid rgba(45,212,191,0.55);color:#99f6e4;pointer-events:none;backdrop-filter:blur(8px)}
.s3d-hud.show{display:inline-flex}
.s3d-overlay{position:absolute;top:10px;left:10px;display:flex;gap:6px;align-items:center;pointer-events:none}
.s3d-live-tag{font:700 10px var(--mono);padding:3px 8px;border-radius:99px;background:rgba(8,10,16,0.82);border:1px solid rgba(56,189,248,0.45);color:#7dd3fc;backdrop-filter:blur(8px)}
.s3d-pick-pill{position:absolute;bottom:10px;left:10px;right:10px;display:none;align-items:center;justify-content:space-between;gap:8px;padding:7px 11px;border-radius:10px;background:rgba(12,15,24,0.92);border:1px solid rgba(45,212,191,0.45);color:#e2e8f0;font:500 11.5px var(--mono);backdrop-filter:blur(10px)}
.s3d-pick-pill.show{display:flex}
.s3d-dock{border-top:1px solid var(--border);background:#10131c;display:flex;flex-direction:column;max-height:255px}
.s3d-dock-tabs{display:flex;gap:4px;padding:6px 10px 0;border-bottom:1px solid rgba(255,255,255,0.06)}
.s3d-dock-tab{background:transparent;border:none;border-bottom:2px solid transparent;color:var(--text-2);font:600 11.5px var(--font);padding:5px 9px;cursor:pointer}
.s3d-dock-tab.active{color:#2dd4bf;border-bottom-color:#2dd4bf}
.s3d-dock-body{padding:9px 11px;overflow-y:auto;display:flex;flex-direction:column;gap:8px}
.s3d-chips{display:flex;flex-wrap:wrap;gap:5px}
.s3d-chip{background:#181c28;border:1px solid var(--border);border-radius:7px;padding:3px 8px;font:500 11px var(--mono);color:#cbd5e1;cursor:pointer;display:inline-flex;align-items:center;gap:5px}
.s3d-chip:hover{border-color:#38bdf8;color:#fff}
.s3d-prov-grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:6px}
.s3d-prov{background:#151925;border:1px solid var(--border);border-radius:9px;padding:7px 8px;font-size:10.5px;min-width:0}
.s3d-prov.ready{border-color:rgba(45,212,191,0.38)}
.s3d-prov b{display:block;color:#f8fafc;font-size:11px;margin-bottom:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.s3d-form-row{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr) minmax(0,1fr) auto;gap:6px;align-items:center}
.s3d-form-row select,.s3d-form-row input{background:#171b27;border:1px solid var(--border);color:#f8fafc;border-radius:7px;padding:5px 8px;font:500 11.5px var(--font);min-width:0;width:100%}
.docked-app-bar{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:7px 11px;background:#12151f;border-bottom:1px solid var(--border);font:600 12px var(--font)}
.docked-app-frame{flex:1;width:100%;border:none;background:#0b0d14}
.sysmap-pane{display:none;flex:1;min-height:0;flex-direction:column;background:#0b0d14;overflow:hidden}
.sysmap-pane.open{display:flex}
.sysmap-body{flex:1;overflow:auto;padding:12px;display:flex;flex-direction:column;gap:12px}
.sysmap-layers{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px}
.sysmap-layer{background:#121623;border:1px solid var(--border);border-radius:11px;padding:10px;display:flex;flex-direction:column;gap:6px}
.sysmap-layer-hdr{display:flex;align-items:center;justify-content:space-between;font:700 11px var(--mono);color:#7dd3fc;text-transform:uppercase;letter-spacing:.04em}
.sysmap-node{background:#181d2d;border:1px solid rgba(255,255,255,0.08);border-radius:8px;padding:6px 8px;cursor:pointer;display:flex;flex-direction:column;gap:2px;transition:border-color .15s,transform .15s}
.sysmap-node:hover{border-color:#2dd4bf;transform:translateY(-1px)}
.sysmap-node b{font:600 11.5px var(--mono);color:#f8fafc;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.sysmap-node span{font:500 10.5px var(--mono);color:var(--dim)}
.studio-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.studio-card{background:#121623;border:1px solid var(--border);border-radius:11px;padding:11px;display:flex;flex-direction:column;gap:8px}
.studio-card h4{margin:0;font:700 12.5px var(--font);color:#f8fafc;display:flex;align-items:center;justify-content:space-between;gap:6px}
.studio-out{margin:0;padding:8px;border-radius:8px;background:#080a10;border:1px solid rgba(255,255,255,0.08);font:11px var(--mono);color:#cbd5e1;max-height:135px;overflow:auto;white-space:pre-wrap}
@media (max-width:860px){
  .cmp-matrix{grid-template-columns:repeat(2,1fr)}
  .cmp-targets{grid-template-columns:repeat(2,1fr)}
  .plg-grid{grid-template-columns:1fr}
}
@media (max-width:960px){
  .topbar{padding:0 8px;gap:5px}
  .topbar .kbd{display:none}
  .brand-chip{padding:4px 6px 4px 4px;font-size:12px}
  .top-compute-pill,.top-phone-pill,.hdr-pill{padding:4px 8px;font-size:11px}
  .model-pill{max-width:150px;padding:4px 7px;font-size:11.5px}
}
@media (max-width:720px){
  .topbar{padding:6px 8px;gap:5px;flex-wrap:nowrap;overflow-x:auto}
  .home-only-nav{display:none!important}
  .lkv-cost{display:none}
  .cmp-targets{grid-template-columns:1fr}
  .cmp-matrix{grid-template-columns:1fr}
}

.modal-bg{position:fixed;inset:0;background:rgba(0,0,0,0.75);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);display:none;align-items:center;justify-content:center;z-index:60;padding:20px}
.modal-bg.open{display:flex;animation:mFade .14s ease-out}
@keyframes mFade{from{opacity:0;transform:scale(.985)}to{opacity:1;transform:scale(1)}}
.modal{background:#16161a;border:1px solid rgba(255,255,255,0.12);border-radius:16px;width:900px;max-width:96vw;max-height:86vh;display:flex;flex-direction:column;overflow:hidden;box-shadow:0 30px 90px rgba(0,0,0,0.75)}
.modal-top{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:14px 18px 10px;border-bottom:1px solid rgba(255,255,255,0.06)}
.modal-title{display:flex;align-items:center;gap:10px}
.modal-title b{font-size:14.5px;letter-spacing:-.01em;color:#f8fafc}
.modal-title span{font:500 11.5px var(--mono);color:var(--dim)}
.modal-close{width:30px;height:30px;border-radius:9px;background:rgba(255,255,255,0.04);border:1px solid var(--border);color:var(--text-2);display:grid;place-items:center;cursor:pointer;transition:all .14s}
.modal-close:hover{background:rgba(255,255,255,0.1);color:#fff;border-color:var(--border-hi)}
.modal-active-bar{display:flex;align-items:center;justify-content:space-between;gap:12px;margin:10px 16px 0;padding:10px 14px;border-radius:12px;background:rgba(16,185,129,0.08);border:1px solid rgba(52,211,153,0.28)}
.modal-active-bar.idle{background:rgba(255,255,255,0.025);border-color:var(--border)}
.mab-left{display:flex;align-items:center;gap:10px;min-width:0}
.mab-dot{width:9px;height:9px;border-radius:50%;background:#34d399;box-shadow:0 0 10px rgba(52,211,153,0.75);flex-shrink:0}
.modal-active-bar.idle .mab-dot{background:#64748b;box-shadow:none}
.mab-txt{display:flex;flex-direction:column;gap:2px;min-width:0}
.mab-txt b{font-size:12.5px;color:#f8fafc;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.mab-txt span{font:500 11px var(--mono);color:var(--text-2)}
.modal-hdr{display:flex;align-items:center;gap:8px;padding:10px 16px;border-bottom:1px solid rgba(255,255,255,0.06)}
.search-shell{flex:1;display:flex;align-items:center;gap:9px;background:#070a10;border:1px solid var(--border);border-radius:11px;padding:0 12px;transition:border-color .14s}
.search-shell:focus-within{border-color:rgba(56,189,248,0.55);box-shadow:0 0 0 3px rgba(56,189,248,0.1)}
.search-shell svg{width:15px;height:15px;color:var(--dim);flex-shrink:0}
.search-shell input{flex:1;background:transparent;color:#fff;border:none;padding:9px 0;font:13px var(--font);outline:none}
.modal-tabs{display:flex;gap:5px;padding:9px 16px;border-bottom:1px solid rgba(255,255,255,0.06);flex-wrap:wrap;align-items:center;background:rgba(7,10,16,0.55)}
.modal-tabs button{display:inline-flex;align-items:center;gap:6px;background:transparent;color:var(--dim);border:1px solid transparent;border-radius:9px;padding:5px 11px;font:600 12px var(--font);cursor:pointer;transition:all .14s}
.modal-tabs button:hover{color:var(--text);background:rgba(255,255,255,0.04)}
.modal-tabs button.active{background:rgba(56,189,248,0.13);color:#7dd3fc;border-color:rgba(56,189,248,0.34)}
.tab-cnt{font:600 10px var(--mono);padding:1px 6px;border-radius:99px;background:rgba(255,255,255,0.08);color:var(--text-2)}
.modal-tabs button.active .tab-cnt{background:rgba(56,189,248,0.22);color:#bae6fd}
.modal-list{flex:1;overflow:auto;padding:12px 16px 16px;display:flex;flex-direction:column;gap:7px;min-height:440px}
.modal-top-actions{display:flex;align-items:center;gap:6px}
.modal-refresh-btn{height:30px;padding:0 10px;border-radius:9px;background:rgba(255,255,255,0.04);border:1px solid var(--border);color:var(--text-2);display:inline-flex;align-items:center;gap:6px;font:600 11.5px var(--font);cursor:pointer;transition:all .14s}
.modal-refresh-btn:hover{background:rgba(255,255,255,0.1);color:#fff;border-color:var(--border-hi)}
.modal-refresh-btn.spinning{color:#7dd3fc;border-color:rgba(56,189,248,0.4);background:rgba(56,189,248,0.1)}
.modal-refresh-btn.spinning svg{animation:lkSpin .8s linear infinite}
.lk-spin{width:14px;height:14px;border-radius:50%;border:2px solid rgba(56,189,248,0.22);border-top-color:#38bdf8;display:inline-block;flex-shrink:0;animation:lkSpin .75s linear infinite}
@keyframes lkSpin{to{transform:rotate(360deg)}}
@keyframes lkShimmer{0%{background-position:200% 0}100%{background-position:-200% 0}}
.m-loading-bar{display:flex;align-items:center;gap:9px;padding:9px 13px;border-radius:10px;background:rgba(56,189,248,0.07);border:1px solid rgba(56,189,248,0.22);color:#bae6fd;font:500 12px var(--font);margin-bottom:4px}
.m-skel{display:flex;align-items:center;justify-content:space-between;gap:14px;padding:12px 14px;border-radius:12px;background:rgba(13,18,29,0.75);border:1px solid rgba(148,163,184,0.08)}
.m-skel-left{display:flex;align-items:center;gap:11px;flex:1;min-width:0}
.m-skel-dot{width:9px;height:9px;border-radius:50%;background:rgba(148,163,184,0.18);flex-shrink:0}
.m-skel-lines{display:flex;flex-direction:column;gap:7px;flex:1}
.m-skel-bar{height:11px;border-radius:6px;background:linear-gradient(90deg,rgba(255,255,255,0.05) 25%,rgba(56,189,248,0.14) 50%,rgba(255,255,255,0.05) 75%);background-size:200% 100%;animation:lkShimmer 1.3s ease-in-out infinite}
.m-skel-bar.sub{height:9px;opacity:.72}
.m-skel-acts{display:flex;gap:6px;flex-shrink:0}
.m-skel-pill{width:64px;height:26px;border-radius:8px;background:linear-gradient(90deg,rgba(255,255,255,0.05) 25%,rgba(255,255,255,0.12) 50%,rgba(255,255,255,0.05) 75%);background-size:200% 100%;animation:lkShimmer 1.3s ease-in-out infinite}
.cmp-skel,.plg-skel{border-radius:12px;padding:14px;background:rgba(13,18,29,0.72);border:1px solid rgba(148,163,184,0.08);display:flex;flex-direction:column;gap:9px;min-height:112px}
.m-sec{display:flex;align-items:center;justify-content:space-between;margin:8px 2px 2px;font:700 10.5px var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--dim)}
.m-sec:first-child{margin-top:0}
.m-item{display:flex;justify-content:space-between;align-items:center;gap:12px;padding:11px 14px;background:rgba(13,18,29,0.88);border:1px solid rgba(148,163,184,0.12);border-radius:12px;cursor:pointer;transition:all .14s}
.m-item:hover{border-color:rgba(56,189,248,0.36);background:rgba(20,28,44,0.95);transform:translateY(-1px)}
.m-item.is-loaded{border-color:rgba(52,211,153,0.45);background:linear-gradient(90deg,rgba(16,185,129,0.11),rgba(13,18,29,0.92))}
.m-item.is-disk{border-color:rgba(56,189,248,0.26);background:linear-gradient(90deg,rgba(56,189,248,0.07),rgba(13,18,29,0.92))}
.m-left{display:flex;align-items:flex-start;gap:10px;min-width:0;flex:1}
.m-status-dot{width:8px;height:8px;border-radius:50%;margin-top:6px;flex-shrink:0;background:#475569}
.m-status-dot.loaded{background:#34d399;box-shadow:0 0 8px rgba(52,211,153,0.8)}
.m-status-dot.disk{background:#38bdf8;box-shadow:0 0 6px rgba(56,189,248,0.55)}
.m-status-dot.cloud{background:#a78bfa}
.m-body{display:flex;flex-direction:column;gap:4px;min-width:0;flex:1}
.m-id{font-weight:600;color:#f8fafc;font-size:13.2px;display:flex;align-items:center;gap:7px;flex-wrap:wrap}
.m-chips{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.m-chip{font:500 10.8px var(--mono);padding:1.5px 7px;border-radius:6px;background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.07);color:var(--text-2)}
.m-chip.vision{background:rgba(192,132,252,0.13);border-color:rgba(192,132,252,0.28);color:#e9d5ff}
.m-meta{font-size:11.5px;color:var(--dim);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.m-actions{display:flex;align-items:center;gap:6px;flex-shrink:0}
.act-btn{padding:5px 11px;border-radius:8px;font:600 11.5px var(--font);cursor:pointer;border:1px solid var(--border);background:rgba(255,255,255,0.05);color:var(--text);transition:all .14s;white-space:nowrap}
.act-btn:hover{border-color:var(--border-hi);background:rgba(255,255,255,0.12);color:#fff}
.act-btn.load{background:linear-gradient(135deg,#0284c7,#0ea5e9);border-color:transparent;color:#fff}
.act-btn.load:hover{filter:brightness(1.12)}
.act-btn.gold{background:linear-gradient(135deg,#f59e0b,#d97706);border-color:transparent;color:#090b10}
.act-btn.gold:hover{filter:brightness(1.1)}
.act-btn.modal-btn{background:rgba(167,139,250,0.14);border-color:rgba(167,139,250,0.35);color:#ddd6fe}
.act-btn.modal-btn:hover{background:rgba(167,139,250,0.24);color:#fff}
.act-btn.danger{background:rgba(239,68,68,0.14);border-color:rgba(248,113,113,0.35);color:#fca5a5}
.launch-prog-card{padding:18px;border-radius:14px;background:rgba(13,18,29,0.95);border:1px solid rgba(56,189,248,0.32);display:flex;flex-direction:column;gap:12px}
.prog-track{height:8px;border-radius:99px;background:rgba(255,255,255,0.07);overflow:hidden}
.prog-fill{height:100%;border-radius:99px;background:linear-gradient(90deg,#38bdf8,#f59e0b);transition:width .35s ease}
.prog-fill.indet{width:38%;animation:indetSlide 1.3s ease-in-out infinite}
@keyframes indetSlide{0%{transform:translateX(-110%)}100%{transform:translateX(290%)}}
.toast-wrap{position:fixed;bottom:20px;right:20px;z-index:90;display:flex;flex-direction:column;gap:8px;pointer-events:none}
.toast{pointer-events:auto;padding:10px 14px;border-radius:11px;background:#0f1624;border:1px solid rgba(56,189,248,0.35);color:#f8fafc;font:500 12.5px var(--font);box-shadow:0 16px 40px rgba(0,0,0,0.6);max-width:420px;animation:mFade .15s ease-out}
.toast.ok{border-color:rgba(52,211,153,0.45);color:#a7f3d0}
.toast.err{border-color:rgba(248,113,113,0.45);color:#fecaca}
/* Live Sidebar GPU Sparkline */
.hw-spark{width:100%;height:30px;display:block;margin:4px 0 3px;overflow:visible}
.hw-delta{font:600 10px var(--mono);padding:1px 5px;border-radius:5px;margin-left:4px}
.hw-delta.drop{background:rgba(52,211,153,0.16);color:#6ee7b7}
.hw-delta.rise{background:rgba(251,191,36,0.16);color:#fde047}
/* ChatGPT-style Inline Media Cards & Generation Canvas */
.chat-media-grid{display:flex;flex-wrap:wrap;gap:10px;margin:10px 0 4px}
.chat-media-card{position:relative;max-width:520px;width:100%;border-radius:14px;overflow:hidden;border:1px solid rgba(148,163,184,0.2);background:#090d16;box-shadow:0 12px 34px rgba(0,0,0,0.45);transition:border-color .16s,transform .16s}
.chat-media-card:hover{border-color:rgba(56,189,248,0.45)}
.chat-media-card img{display:block;width:100%;max-height:420px;object-fit:contain;background:#05070c;cursor:zoom-in;transition:transform .22s ease}
.chat-media-card:hover img{transform:scale(1.01)}
.chat-media-card video{display:block;width:100%;max-height:400px;background:#000}
.chat-media-card audio{display:block;width:calc(100% - 24px);margin:14px 12px 10px}
.cmc-bar{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:8px 12px;background:rgba(10,14,23,0.94);border-top:1px solid rgba(255,255,255,0.06);font:500 11px var(--mono);color:var(--text-2);flex-wrap:wrap}
.cmc-btns{display:flex;gap:5px;align-items:center;flex-wrap:wrap}
.cmc-btns button,.cmc-btns a,.md .cmc-btns a{background:rgba(255,255,255,0.06);border:1px solid var(--border);color:#e2e8f0;border-radius:7px;padding:3.5px 8px;font:600 11px var(--font);cursor:pointer;text-decoration:none;white-space:nowrap;transition:all .14s}
.cmc-btns button:hover,.cmc-btns a:hover,.md .cmc-btns a:hover{border-color:var(--cyan);color:#fff;background:rgba(56,189,248,0.16)}
/* Animated 4-Stage GPU Swap & Media Generation Card */
.swap-card{margin:8px 0;padding:14px 16px;border-radius:14px;background:linear-gradient(160deg,rgba(14,20,33,0.96),rgba(8,11,19,0.98));border:1px solid rgba(56,189,248,0.32);box-shadow:0 12px 34px rgba(0,0,0,0.45);display:flex;flex-direction:column;gap:10px}
.swap-hdr{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.swap-hdr b{font-size:13px;color:#f8fafc;display:flex;align-items:center;gap:8px}
.swap-steps{display:grid;grid-template-columns:repeat(4,1fr);gap:6px}
.swap-step{padding:7px 8px;border-radius:9px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.06);font:600 10.5px var(--mono);color:var(--dim);display:flex;flex-direction:column;gap:2px;transition:all .2s}
.swap-step span{font-weight:400;font-size:10px;opacity:.85}
.swap-step.active{background:rgba(56,189,248,0.12);border-color:rgba(56,189,248,0.45);color:#7dd3fc;box-shadow:0 0 14px rgba(56,189,248,0.16);animation:swapPulse 1.6s ease-in-out infinite}
.swap-step.done{background:rgba(16,185,129,0.1);border-color:rgba(52,211,153,0.35);color:#6ee7b7}
@keyframes swapPulse{0%,100%{box-shadow:0 0 0 0 rgba(56,189,248,0.22)}50%{box-shadow:0 0 0 4px rgba(56,189,248,0.06)}}
.swap-gpu-row{display:flex;align-items:center;gap:10px;font:500 11px var(--mono);color:var(--text-2)}
.swap-gpu-bar{flex:1;height:7px;border-radius:99px;background:rgba(255,255,255,0.07);overflow:hidden}
.swap-gpu-fill{height:100%;border-radius:99px;background:linear-gradient(90deg,#34d399,#38bdf8,#f59e0b);transition:width .45s cubic-bezier(.22,1,.36,1)}
.gen-canvas-shimmer{height:150px;border-radius:11px;background:linear-gradient(120deg,#0c1220 25%,#16233b 50%,#0c1220 75%);background-size:240% 100%;animation:canvasWave 1.8s linear infinite;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:6px;border:1px solid rgba(56,189,248,0.18)}
@keyframes canvasWave{0%{background-position:200% 0}100%{background-position:-40% 0}}
/* Interactive Media Model Chooser Card in Chat */
.mchoice-card{margin:8px 0;padding:14px 16px;border-radius:14px;background:linear-gradient(180deg,#111827,#0b101b);border:1px solid rgba(245,158,11,0.38);display:flex;flex-direction:column;gap:10px}
.mchoice-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:8px}
.mchoice-opt{text-align:left;padding:10px 12px;border-radius:11px;background:rgba(255,255,255,0.03);border:1px solid var(--border);cursor:pointer;display:flex;flex-direction:column;gap:4px;color:var(--text);transition:all .14s}
.mchoice-opt:hover{border-color:rgba(56,189,248,0.55);background:rgba(56,189,248,0.08);transform:translateY(-1px)}
.mchoice-opt.rec{border-color:rgba(245,158,11,0.45);background:rgba(245,158,11,0.07)}
.mchoice-opt b{font-size:12.5px;color:#fff;display:flex;align-items:center;justify-content:space-between;gap:6px}
.mchoice-opt .mc-eta{font:600 11px var(--mono);color:#7dd3fc}
.mchoice-opt small{font-size:11px;color:var(--dim);line-height:1.35}
.mchoice-foot{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;font-size:11.5px;color:var(--text-2)}
.mchoice-foot label{display:inline-flex;align-items:center;gap:6px;cursor:pointer}
/* Fullscreen Media Lightbox Modal */
.lightbox-bg{position:fixed;inset:0;background:rgba(3,5,10,0.9);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);display:none;align-items:center;justify-content:center;z-index:85;padding:24px}
.lightbox-bg.open{display:flex;animation:mFade .14s ease-out}
.lightbox-box{max-width:92vw;max-height:92vh;display:flex;flex-direction:column;background:#0b0f18;border:1px solid rgba(148,163,184,0.24);border-radius:16px;overflow:hidden;box-shadow:0 32px 100px rgba(0,0,0,0.8)}
.lightbox-body{display:flex;align-items:center;justify-content:center;background:#04060a;max-height:78vh;overflow:hidden}
.lightbox-body img,.lightbox-body video{max-width:90vw;max-height:76vh;object-fit:contain;display:block}
.lightbox-foot{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:11px 16px;border-top:1px solid var(--border);font:500 12px var(--mono);color:var(--text-2)}
.md hr{border:none;border-top:1px solid var(--border);margin:12px 0}
.md ol,.md ul{margin:6px 0 8px 20px}
.md a{color:#7dd3fc;text-decoration:underline;text-underline-offset:2px}
.md-img{display:block;max-width:520px;width:100%;max-height:420px;object-fit:contain;border-radius:12px;border:1px solid var(--border);margin:10px 0;cursor:zoom-in;background:#05070c}
.sc-stats{display:flex;gap:6px;align-items:center;font:600 11px var(--mono);color:var(--text-2)}
.badge{padding:2.5px 8px;border-radius:6px;font:700 10.5px var(--mono);white-space:nowrap}
.badge.green{background:rgba(52,211,153,0.16);color:#6ee7b7;border:1px solid rgba(52,211,153,0.28)}.badge.cyan{background:rgba(56,189,248,0.15);color:#7dd3fc;border:1px solid rgba(56,189,248,0.26)}.badge.yellow{background:rgba(251,191,36,0.15);color:#fde047;border:1px solid rgba(251,191,36,0.25)}.badge.red{background:rgba(248,113,113,0.15);color:#fca5a5;border:1px solid rgba(248,113,113,0.25)}.badge.magenta{background:rgba(192,132,252,0.15);color:#e9d5ff;border:1px solid rgba(192,132,252,0.25)}.badge.dim{background:rgba(148,163,184,0.1);color:var(--dim)}
.drag-over{outline:2px dashed var(--cyan);outline-offset:-6px}
</style>
</head>
<body>
<div class="shell is-home" id="dropZone">

  <aside class="sidebar collapsed" id="sidebar">
    <div class="sb-head">
      <div class="lk-logo">
        <svg width="20" height="20" viewBox="0 0 128 128" fill="none">
          <path d="M32 24h16v80H32z" fill="#f8fafc"/>
          <path d="M48 64L80 24h19L65 66z" fill="#7dd3fc"/>
          <path d="M54 60h14l32 44H80z" fill="#34d399"/>
          <path d="M94 56l7 8-7 8-7-8z" fill="#fbbf24"/>
        </svg>
      </div>
      <div class="brand-txt"><b>LocalKoder</b><span>LK Studio · ~25 MB</span></div>
    </div>
    <button class="new-btn" onclick="newSession()">
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M12 5v14M5 12h14"/></svg>
      New Session
    </button>

    <div class="sb-sec">Workspace</div>
    <div class="nav-list">
      <button class="nav-btn active" id="nav-chat" onclick="focusChat()">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
        Chat &amp; Code
      </button>
      <button class="nav-btn" id="nav-trending" onclick="openModelModal('trending')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/></svg>
        HF Trending Scorecard
      </button>
      <button class="nav-btn" id="nav-media" onclick="openPanel('media','Media Studio')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><rect x="2" y="3" width="20" height="14" rx="2"/><path d="M8 21h8M12 17v4M10 8l5 2.5-5 2.5V8z"/></svg>
        Image · Video · Voice
      </button>
      <button class="nav-btn" id="nav-remote" onclick="openPanel('remote','Remote GPUs · No GPU Needed')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><path d="M18 10h-1.26A8 8 0 1 0 9 20h9a5 5 0 0 0 0-10z"/></svg>
        Remote GPUs ($-Cap)
      </button>
      <button class="nav-btn" id="nav-harness" onclick="openPanel('harness','Skills, Memory & Undo')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5"/></svg>
        Skills &amp; Memory
      </button>
      <button class="nav-btn" id="nav-connect" onclick="openPanel('connect','Keys, Caps & MCP')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><path d="M21 2l-2 2m-7.61 7.61a5.5 5.5 0 1 1-7.778 7.778 5.5 5.5 0 0 1 7.777-7.777zm0 0L15.5 7.5m0 0l3 3L22 7l-3-3m-3.5 3.5L19 4"/></svg>
        Keys &amp; MCP
      </button>
      <button class="nav-btn" id="nav-files" onclick="openPanel('files','Workspace Files')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg>
        Files
      </button>
    </div>

    <div class="sb-sec">Recent Sessions</div>
    <div class="sb-sessions" id="sessionList"></div>

    <div class="sb-hw">
      <div class="sb-hw-top"><span id="hwChip">Probing GPU...</span><span id="hwBw"></span></div>
      <svg class="hw-spark" id="hwSparkSvg" viewBox="0 0 180 30" preserveAspectRatio="none">
        <defs>
          <linearGradient id="gpuSparkGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.38"/>
            <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.02"/>
          </linearGradient>
        </defs>
        <path id="hwSparkArea" d="" fill="url(#gpuSparkGrad)"/>
        <polyline id="hwSparkGpu" points="" fill="none" stroke="#38bdf8" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
        <polyline id="hwSparkSwap" points="" fill="none" stroke="#f87171" stroke-width="1.2" stroke-dasharray="3 2" opacity="0.85"/>
      </svg>
      <div class="hw-bar"><div class="hw-bar-fill" id="hwFill" style="width:20%"></div></div>
      <div class="sb-hw-meta"><span id="hwWired">GPU —</span><span id="hwSwap">swap —</span></div>
    </div>
  </aside>

  <section class="center">
    <header class="topbar">
      <button class="brand-chip" onclick="document.getElementById('sidebar').classList.toggle('collapsed')" title="Sessions, GPU Monitor &amp; Workspace Menu">
        <span class="brand-heart"><svg width="15" height="15" viewBox="0 0 128 128" fill="none"><path d="M32 24h16v80H32z" fill="#f8fafc"/><path d="M48 64L80 24h19L65 66z" fill="#7dd3fc"/><path d="M54 60h14l32 44H80z" fill="#34d399"/><path d="M94 56l7 8-7 8-7-8z" fill="#fbbf24"/></svg></span>
        <span>LocalKoder</span>
        <span style="color:var(--dim);font-size:10px">▾</span>
      </button>
      <button class="top-nav-link home-only-nav" onclick="openModelModal('all')">Models</button>
      <button class="top-nav-link home-only-nav" onclick="openPanel('media','Media Studio')">Media</button>
      <button class="top-nav-link home-only-nav" onclick="openPanel('connect','Keys, Cloud, Voice &amp; Plugins')">WordPress</button>
      <button id="computePill" class="top-compute-pill" onclick="openComputeModal()" title="Self-Hosted Anywhere: Benchmark Local Mac or Deploy to Modal ($30/mo Free) / RunPod">
        <span>⚡</span><span id="computePillLbl">Local Mac</span>
      </button>
      <button id="modelBtn" class="model-pill none" onclick="openModelModal()">
        <span class="dot"></span>
        <span class="m-txt" id="modelLabel">Select Model</span>
        <span class="kbd">⌘K</span>
      </button>
      <button id="unloadBtn" class="unload-btn" onclick="unloadLocalModel()" title="Unload local model &amp; free GPU RAM">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M18.36 6.64a9 9 0 1 1-12.73 0"/><line x1="12" y1="2" x2="12" y2="12"/></svg>
      </button>
      <div class="spacer"></div>
      <div class="seg hide-on-split" id="modeSeg" style="display:none">
        <button class="active" data-mode="coding" onclick="setMode('coding')">Build</button>
        <button data-mode="plan" onclick="setMode('plan')">Plan</button>
        <button data-mode="medical" onclick="setMode('medical')">Medical</button>
        <button data-mode="multimodal" onclick="setMode('multimodal')">Studio</button>
      </div>
      <button id="phonePill" class="top-phone-pill hide-on-split" onclick="openTunnelModal()" title="Host This Mac as Secure GPU Compute (`lk serve`) or Connect to Home Mac (`lk connect`)">🌐 Remote</button>
      <button class="hdr-pill hide-on-split" id="top3dBtn" onclick="openStudio3D()" title="Side-by-Side Live Blender 3D Viewport + Local/Modal/RunPod Image-to-3D">🧊 3D Live</button>
      <button class="hdr-pill hide-on-split" id="topPluginsBtn" onclick="openPluginsStore('connectors')" title="Plugins, 1-Tap Connectors, Dynamic MCPs, MCP Apps &amp; Cross-Agent Skills">🧩 Plugins</button>
      <button class="hdr-pill hide-on-split" onclick="openPanel('connect','Keys, Cloud, Voice &amp; Plugins')">Settings</button>
      <button class="hdr-pill primary-pill hide-on-split" id="topPrevBtn" onclick="togglePreviewPanel()">
        Preview
      </button>
    </header>

    <div id="medDisclaimer" class="disclaimer">
      <b>MedGemma 2 / Gemma 4 Research Mode:</b> Drag-drop or paste scanner imagery, audio notes, or click <i>Load Sample Lab Sheet</i> below. Outputs are for developer/research workflows only — not for clinical diagnosis.
    </div>

    <div class="messages" id="messages"></div>

    <div class="home-stage">
      <div class="hero" id="welcomeHero">
        <div class="hero-emblem">
          <svg width="42" height="42" viewBox="0 0 128 128" fill="none">
            <path d="M32 24h16v80H32z" fill="#f8fafc"/>
            <path d="M48 64L80 24h19L65 66z" fill="#7dd3fc"/>
            <path d="M54 60h14l32 44H80z" fill="#34d399"/>
            <path d="M94 56l7 8-7 8-7-8z" fill="#fbbf24"/>
          </svg>
        </div>
        <h1>Idea to app in seconds.</h1>
        <p>Local multi-model builder — Code LLM, FLUX.2 Images, LTX-2.5 Video &amp; Parakeet Voice on one Mac.</p>
        <div id="inspPills" style="display:none"></div>
        <span id="inspTitle" style="display:none"></span>
      </div>

      <div class="composer-dock">
        <div class="composer-box">
          <div class="voice-bar" id="voiceBar">
            <span class="voice-dot" id="voiceDot"></span>
            <div class="voice-meter" id="voiceMeter" title="Live Microphone Audio Level"><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div>
            <span class="voice-db" id="voiceDb">-- dB</span>
            <span id="voiceStatusTxt" style="font:600 11.5px var(--font);color:#e2e8f0;flex:1;min-width:140px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">Wispr-Flow Live Voice ready — click ✦ Live Flow or hold ⌥Space</span>
            <button class="pill" id="flowRecBtn" onclick="toggleWisprFlow()" style="border-color:rgba(245,158,11,0.55);color:#fde68a;background:rgba(245,158,11,0.12)">✦ Live Flow</button>
            <button class="pill" id="liveDictBtn" onclick="toggleLiveDictation()" style="border-color:rgba(56,189,248,0.35);color:#7dd3fc" title="Browser Web Speech API Dictation">🎙 Browser</button>
            <button class="pill" onclick="stopSpeaking()">■ Mute</button>
            <button class="pill" onclick="toggleVoiceBar(false)">✕</button>
            <div class="voice-row2">
              <select id="micDeviceSel" class="voice-mini-sel" onchange="onMicDeviceChange()" title="Choose your real Microphone (avoids silent virtual mics like BlackHole)"></select>
              <select id="voiceBarEng" class="voice-mini-sel" onchange="onVoiceBarEngineChange(this.value)" title="Select Apple Silicon MLX Parakeet / Whisper / Cloud STT Engine">
                <option value="mlx:parakeet-v3">⚡ Parakeet 0.6B v3 (MLX · ~90ms · 25 langs)</option>
                <option value="mlx:parakeet-v2">⚡ Parakeet 0.6B v2 (MLX · ~75ms · Best EN)</option>
                <option value="mlx:mlx-whisper-turbo">⚡ MLX Whisper Large-v3-Turbo (99 langs)</option>
                <option value="mlx:qwen3-asr">⚡ Qwen3-ASR 0.6B 8-bit (MLX)</option>
                <option value="mlx:voxtral-realtime">⚡ Mistral Voxtral 4B Realtime (MLX)</option>
                <option value="whisper_local">Mac Whisper-CLI (Metal · Local $0)</option>
                <option value="gemini">Cloud · Gemini 2.5 Flash STT</option>
                <option value="mistral_voxtral">Mistral Voxtral Cloud STT</option>
                <option value="groq">Groq Whisper Large v3 Cloud</option>
                <option value="openai">OpenAI GPT-4o Transcribe</option>
              </select>
              <button class="pill" id="mlxUnloadBtn" onclick="unloadMlxSttUI()" style="display:none;font-size:10.5px;border-color:rgba(248,113,113,0.4);color:#fca5a5" title="Unload hot MLX STT model to reclaim RAM">Unload STT</button>
              <label style="display:inline-flex;align-items:center;gap:4px;font-size:11px;color:var(--text-2);cursor:pointer"><input type="checkbox" id="autoSpeakChk" onchange="saveVoiceQuickToggle()"/> Auto-Speak</label>
              <label style="display:inline-flex;align-items:center;gap:4px;font-size:11px;color:var(--text-2);cursor:pointer"><input type="checkbox" id="handsFreeChk" onchange="saveVoiceQuickToggle()"/> Auto-Send</label>
              <button class="pill" style="font-size:10.5px" onclick="openPanel('connect','Keys, Cloud, Voice &amp; Plugins')" title="All Voice &amp; TTS Settings">⚙ Voice</button>
            </div>
          </div>
          <div class="attach-bar" id="attachBar"></div>
          <textarea id="prompt" rows="2" placeholder="Create an ocean aquarium website with a looping AI hero video and coral gallery..." onkeydown="onKey(event)"></textarea>
          <div class="comp-foot">
            <input type="file" id="fileIn" multiple accept="image/*,video/*,audio/*,.tiff,.tif,.bmp" style="display:none" onchange="handleFiles(this.files)" />
            <button class="icon-btn" onclick="document.getElementById('fileIn').click()" title="Attach Screenshot / Image / Video / Audio">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>
            </button>
            <button class="talk-pill" id="talkBtn" onclick="toggleAnvilVoice()" oncontextmenu="event.preventDefault();toggleVoiceBar()" title="AnvilTerm-style Live Voice Pill (click or hold ⌥Space · right-click for mic/options)">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2M12 19v4M8 23h8"/></svg>
              Voice
            </button>
            <div class="ctrl-pop-wrap">
              <button class="mm-chip" id="ctrlPopBtn" onclick="document.getElementById('ctrlPopover').classList.toggle('open')" title="Configure Multi-Model Pipeline (Code LLM · Image · Video I2V · Audio · YOLO)">
                <span>✦ Pipeline:</span>
                <span id="ctrlSummaryLbl">Klein 4B · LTX-2.5 · Ask</span>
              </button>
              <div class="ctrl-popover" id="ctrlPopover">
                <div><label>Image Model (Art &amp; Hero Poster)</label><select id="pipeImgSel" class="mini-sel" onchange="savePipelineModel('image',this.value)"><option value="klein-4b">FLUX.2 Klein 4B Q4 (~1m35s · 13.9G)</option><option value="klein-9b">FLUX.2 Klein 9B Q4 (~2m55s · 15.8G)</option><option value="remote">☁ Remote GPU Image (~12s · 0 RAM)</option></select></div>
                <div><label>Video / Image-to-Video Model</label><select id="pipeVidSel" class="mini-sel" onchange="savePipelineModel('video_i2v',this.value)"><option value="ltx-2.5-22b">LTX-2.5 22B I2VA Q4 (~2m20s · 17.2G)</option><option value="remote">☁ Remote Wan 2.2 / LTX-2.3 (~35s)</option></select></div>
                <div><label>Audio / Soundtrack Model</label><select id="pipeAudSel" class="mini-sel" onchange="savePipelineModel('music',this.value)"><option value="sa3-sm-music">Stable Audio 3 MLX (~18s · 5.7G)</option><option value="acestep-1.5-turbo">ACE-Step 1.5 Turbo (~38s · 6.8G)</option><option value="sa3-medium">Stable Audio 3 Medium (~52s)</option><option value="remote">☁ Remote Audio (~10s)</option></select></div>
                <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px">
                  <div><label>Orchestration</label><select id="mediaOrchSel" class="mini-sel" onchange="syncMediaPolicy(this.value);updateCtrlSummary()"><option value="ask">Ask + ETA</option><option value="yolo">⚡ YOLO Auto</option><option value="auto_smart">✦ Smart Route</option><option value="local_swap">Local Swap</option><option value="remote_first">☁ Remote</option></select></div>
                  <div><label>Tools</label><select id="permSel" class="mini-sel" onchange="STATE.perm_mode=this.value;updateCtrlSummary()"><option value="auto">Auto</option><option value="ask">Ask All</option><option value="yolo">YOLO</option></select></div>
                </div>
                <div><label>Sandbox</label><select id="sbSel" class="mini-sel" onchange="STATE.sandbox=this.value"><option value="workspace">Workspace Only</option><option value="offline">Air-Gapped Offline</option><option value="off">Off</option></select></div>
                <button class="pill" style="align-self:flex-end" onclick="document.getElementById('ctrlPopover').classList.remove('open')">Done</button>
              </div>
            </div>
            <button class="icon-btn" id="micBtn" onclick="toggleMic()" style="display:none" title="Attach audio clip"></button>
            <div class="spacer"></div>
            <button class="pause-btn" id="pauseBtn" onclick="togglePauseChat()">⏸ Pause</button>
            <button class="stop-btn" id="stopBtn" onclick="abortChat()">■ Stop</button>
            <button class="send-btn" id="sendBtn" onclick="sendChat()" title="Send (Enter)">
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="19" x2="12" y2="5"/><polyline points="5 12 12 5 19 12"/></svg>
            </button>
          </div>
        </div>
      </div>

      <div class="home-pills" id="homePills">
        <button class="home-pill" onclick="quickStart('coding','Build a stunning underwater public aquarium website with a looping ocean hero video, glowing jellyfish and coral exhibit photos, interactive ticket booking, ambient ocean music, a voice tour guide, and subtle UI sound effects.')">Aquarium + AI Video</button>
        <button class="home-pill" onclick="quickStart('coding','Migrate this website design into a real live WordPress site and launch it.')">Live WordPress Site</button>
        <button class="home-pill" onclick="quickStart('coding','Build a modern dark SaaS landing page with an interactive pricing calculator, feature showcase, and custom AI hero artwork.')">SaaS Landing &amp; App</button>
        <button class="home-pill" onclick="document.getElementById('fileIn').click()">Clone from Screenshot</button>
      </div>
    </div>
  </section>

  <aside class="drawer hidden" id="drawer">
    <div class="drawer-hdr">
      <b id="drawerTitle">Live Preview</b>
      <button class="icon-btn" onclick="closeDrawer()" title="Close panel">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6L6 18M6 6l12 12"/></svg>
      </button>
    </div>

    <div class="drawer-body" id="drawer-preview">
      <div class="prev-toolbar">
        <div class="prev-mode-seg" id="prevModeSeg">
          <button class="active" data-pm="preview" onclick="setRightPaneMode('preview',this)">Preview</button>
          <button data-pm="code" onclick="setRightPaneMode('code',this)">&lt;/&gt; Code</button>
          <button data-pm="studio3d" onclick="setRightPaneMode('studio3d',this)">🧊 3D Live</button>
          <button data-pm="sysmap" onclick="setRightPaneMode('sysmap',this)" title="Zero-overhead AST System Architecture Map">🗺 Map</button>
          <button data-pm="mcpapp" id="dockedAppTabBtn" onclick="setRightPaneMode('mcpapp',this)" style="display:none">⚡ Live App</button>
        </div>
        <div class="prev-url-pill">
          <span style="color:var(--green);font-size:9px">●</span>
          <input class="prev-url" id="prevUrlInput" value="/preview/index.html" placeholder="/preview/index.html or http://127.0.0.1:9400" onkeydown="if(event.key==='Enter')loadPreviewUrl(this.value)" />
          <div class="prev-vp" id="prevVpBtns">
            <button class="active" data-vp="desktop" onclick="setPreviewViewport('desktop',this)" title="Desktop">🖥</button>
            <button data-vp="tablet" onclick="setPreviewViewport('tablet',this)" title="Tablet 768px">▭</button>
            <button data-vp="mobile" onclick="setPreviewViewport('mobile',this)" title="Mobile 390px">▯</button>
          </div>
          <button class="icon-btn" style="width:22px;height:22px" onclick="reloadLivePreview()" title="Reload Preview">↻</button>
          <button class="icon-btn" style="width:22px;height:22px" onclick="openPreviewNewTab()" title="Open in New Tab">↗</button>
        </div>
        <button class="hdr-pill" id="wpLaunchBtn" onclick="launchWordPressPreviewUI()" title="Live WordPress (zero MySQL/Docker or connect in Settings)">🌐 WordPress</button>
        <button class="hdr-pill" onclick="openPanel('media','Media Studio')">✦ Media</button>
        <button class="hdr-pill" id="prevPluginsBtn" onclick="openPluginsStore('connectors')" title="Plugins, 1-Tap Connectors, Dynamic MCPs, MCP Apps &amp; Cross-Agent Skills">🧩 Plugins</button>
        <button class="hdr-pill" onclick="openPanel('connect','Keys, Cloud, Voice &amp; Plugins')">Settings</button>
        <button class="hdr-pill" id="prevSrvStopBtn" onclick="stopPreviewServerUI()" style="display:none;color:#fca5a5">■ Stop</button>
        <button class="hdr-pill primary-pill" onclick="openPreviewNewTab()" title="Open live site in browser tab">Open ↗</button>
        <button class="icon-btn" onclick="closeDrawer()" title="Close Split Preview">✕</button>
      </div>
      <div class="pipe-ribbon" id="pipelineRibbon" title="Active Multi-Model Switching Pipeline (click any stage to switch model)">
        <span class="pipe-step active" id="ps-llm" onclick="openModelModal()">🧠 Code: <b id="psLlmLbl">Select LLM</b></span>
        <span class="pipe-arrow">→</span>
        <span class="pipe-step" id="ps-img" onclick="openPipelinePicker('pipeImgSel',event)">🎨 Image: <b id="psImgLbl">Klein 4B</b></span>
        <span class="pipe-arrow">→</span>
        <span class="pipe-step" id="ps-vid" onclick="openPipelinePicker('pipeVidSel',event)">🎬 Video I2V: <b id="psVidLbl">LTX-2.5</b></span>
        <span class="pipe-arrow">→</span>
        <span class="pipe-step" id="ps-aud" onclick="openPipelinePicker('pipeAudSel',event)">🎵 Audio: <b id="psAudLbl">ACE-Step</b></span>
        <span class="spacer"></span>
        <span id="psGpuMini" style="color:var(--dim)">Auto GPU Swap</span>
      </div>
      <span id="previewTitle" style="display:none">Live Preview</span>
      <div class="prev-stage" id="prevStage">
        <iframe id="htmlPreview" sandbox="allow-scripts allow-same-origin allow-forms allow-popups"></iframe>
      </div>
      <div class="code-view-pane" id="codeViewPane">
        <div class="cv-tree" id="cvTree"></div>
        <div class="cv-main">
          <div class="cv-bar">
            <div class="cv-bar-left"><span id="cvFilePath">index.html</span><span class="cv-lang" id="cvLangBadge">HTML</span><span id="cvLineCount" style="color:var(--dim)"></span></div>
            <button class="pill" onclick="copyCurrentCodeFile()">Copy Code</button>
          </div>
          <div class="cv-editor" id="cvEditor">// Select a workspace file on the left to inspect code.</div>
        </div>
      </div>

      <div class="s3d-pane" id="studio3dPane">
        <div class="s3d-bar">
          <span class="s3d-status" id="s3dStatus"><span class="s3d-dot"></span><span id="s3dStatusTxt">Probing Blender :9876...</span></span>
          <button class="s3d-btn teal" id="s3dLaunchBtn" onclick="launchBlenderUI()" style="display:none">▶ Launch Blender</button>
          <div class="s3d-seg" title="Switch Blender 3D Viewport Shading">
            <button data-sh="rendered" onclick="setBlenderShading('rendered',this)">Rendered</button>
            <button class="active" data-sh="material" onclick="setBlenderShading('material',this)">Material</button>
            <button data-sh="solid" onclick="setBlenderShading('solid',this)">Solid</button>
            <button data-sh="wireframe" onclick="setBlenderShading('wireframe',this)">Wire</button>
          </div>
          <button class="s3d-btn" onclick="orbitBlender(-30,0,1)" title="Orbit Left">◀</button>
          <button class="s3d-btn" onclick="orbitBlender(30,0,1)" title="Orbit Right">▶</button>
          <button class="s3d-btn" onclick="orbitBlender(0,-15,1)" title="Tilt Up">▲</button>
          <button class="s3d-btn" onclick="orbitBlender(0,15,1)" title="Tilt Down">▼</button>
          <button class="s3d-btn" onclick="orbitBlender(0,0,0.82)" title="Zoom In">＋</button>
          <button class="s3d-btn" onclick="orbitBlender(0,0,1.22)" title="Zoom Out">－</button>
          <button class="s3d-btn" onclick="frameBlenderScene()" title="Frame Scene">🎯 Frame</button>
          <button class="s3d-btn" onclick="refreshBlenderLive(true)" title="Capture Fresh Frame">↻ Snap</button>
          <button class="s3d-btn teal" id="s3dGlbModeBtn" onclick="toggle60fpsGlbMode()" title="Instant 60 FPS offline WebGL2 interactive 3D rotation of live Blender scene or .glb">🌀 60fps 3D</button>
          <button class="s3d-btn" id="s3dAutoBtn" onclick="toggleBlenderAutoSync()" title="Optional background polling (OFF by default for 0% idle CPU)">○ Auto Poll</button>
          <button class="s3d-btn" onclick="openDockedMcpApp('blender','ui://mcp-for-blender/viewport-v2','Blender Native MCP App')" title="Open official mcp-for-blender SEP-1865 Viewport App side-by-side">⚡ Native App</button>
        </div>
        <div class="s3d-stage" id="s3dStage">
          <div class="s3d-overlay">
            <span class="s3d-live-tag" id="s3dLiveTag">BLENDER 5.3 LIVE · DRAG TO ORBIT · SCROLL TO ZOOM · CLICK TO PICK</span>
          </div>
          <span class="s3d-hud" id="s3dDragHud">↻ Orbiting...</span>
          <img id="s3dViewportImg" alt="Live Blender 3D Viewport" draggable="false" style="display:none" />
          <canvas id="s3dGlbCanvas" class="s3d-glb-canvas"></canvas>
          <div id="s3dEmptyState" style="text-align:center;color:var(--text-2);padding:24px;max-width:440px">
            <div style="font-size:30px;margin-bottom:8px">🧊</div>
            <div style="font:700 14px var(--font);color:#f8fafc;margin-bottom:6px">Side-by-Side Live Blender 3D Studio</div>
            <div style="font-size:12px;line-height:1.5;margin-bottom:12px">Watch your coding agent build 3D scenes live in Blender on the right while streaming code on the left — or generate `.glb` models from images via Local MPS, Modal, RunPod, or HF Space.</div>
            <div style="display:flex;gap:8px;justify-content:center">
              <button class="s3d-btn teal" onclick="launchBlenderUI()">▶ Connect / Launch Blender</button>
              <button class="s3d-btn" onclick="switchS3dDockTab('i23d')">✨ Image → 3D</button>
            </div>
          </div>
          <div class="s3d-pick-pill" id="s3dPickPill">
            <span id="s3dPickTxt">Picked: —</span>
            <div style="display:flex;gap:6px">
              <button class="s3d-btn teal" onclick="askAgentAboutPickedObj()">💬 Edit in Chat</button>
              <button class="s3d-btn" onclick="document.getElementById('s3dPickPill').classList.remove('show')">✕</button>
            </div>
          </div>
        </div>
        <div class="s3d-dock">
          <div class="s3d-dock-tabs">
            <button class="s3d-dock-tab active" data-dt="outliner" onclick="switchS3dDockTab('outliner',this)">Scene Outliner</button>
            <button class="s3d-dock-tab" data-dt="i23d" onclick="switchS3dDockTab('i23d',this)">✨ Image → 3D (Local · Modal · RunPod · Space)</button>
            <button class="s3d-dock-tab" data-dt="models" onclick="switchS3dDockTab('models',this)">Workspace 3D (.glb)</button>
          </div>
          <div class="s3d-dock-body" id="s3dDockOutliner">
            <div class="s3d-chips" id="s3dSceneObjects"><span style="color:var(--dim);font-size:11.5px">Connect Blender to inspect live scene objects...</span></div>
          </div>
          <div class="s3d-dock-body" id="s3dDockI23d" style="display:none">
            <div id="s3dHwFitNote" style="font:500 11.5px var(--font);color:#99f6e4">Probing local GPU &amp; remote Modal / RunPod / Space 3D providers...</div>
            <div class="s3d-prov-grid" id="s3dProvidersGrid"></div>
            <div class="s3d-form-row">
              <select id="s3dImgSel" title="Workspace source image"></select>
              <select id="s3dModelSel" title="Image-to-3D Model">
                <option value="triposg">TripoSG (Best Shape · Modal / RunPod)</option>
                <option value="triposr">TripoSR (Fast Local MPS / Modal)</option>
                <option value="trellis2">TRELLIS.2 (Full PBR · Space/Modal/RunPod)</option>
                <option value="hunyuan21">Hunyuan3D-2.1 (Studio PBR · Modal/RunPod)</option>
              </select>
              <select id="s3dBackendSel" title="Compute Target">
                <option value="auto">Auto Detect (Local / Cloud)</option>
                <option value="local">Local Mac MPS ($0 · Safe Swap)</option>
                <option value="modal">Modal Serverless ($30/mo Free · L40S)</option>
                <option value="runpod">RunPod GPU (4090/A100)</option>
                <option value="space">HF ZeroGPU Space (Free)</option>
              </select>
              <button class="s3d-btn teal" onclick="runImageTo3DUI(false)">⚡ Generate 3D</button>
            </div>
            <div id="s3dI23dResult" style="font:500 11px var(--mono);color:#cbd5e1;white-space:pre-wrap;display:none"></div>
          </div>
          <div class="s3d-dock-body" id="s3dDockModels" style="display:none">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px">
              <span style="font-size:11.5px;color:var(--text-2)">Export live Blender scene or import workspace `.glb/.gltf/.obj` straight into Blender:</span>
              <button class="s3d-btn teal" onclick="exportBlenderGlbUI()">⬇ Export Blender → .glb</button>
            </div>
            <div class="s3d-chips" id="s3dGlbList"><span style="color:var(--dim);font-size:11.5px">No .glb/.blend files found yet.</span></div>
          </div>
        </div>
      </div>

      <div class="docked-app-pane" id="dockedAppPane">
        <div class="docked-app-bar">
          <div><span id="dockedAppTitle">Live MCP App</span> <span id="dockedAppMeta" style="font:500 11px var(--mono);color:var(--dim);margin-left:6px"></span></div>
          <div style="display:flex;gap:6px">
            <button class="s3d-btn" onclick="setRightPaneMode('studio3d')">🧊 3D Live</button>
            <button class="s3d-btn" onclick="openMcpAppModal(DOCKED_APP_SERVER, DOCKED_APP_URI, document.getElementById('dockedAppTitle').textContent)">⛶ Pop Out</button>
          </div>
        </div>
        <iframe id="dockedMcpAppFrame" class="docked-app-frame" sandbox="allow-scripts"></iframe>
      </div>

      <div class="sysmap-pane" id="sysmapPane">
        <div class="s3d-bar">
          <span class="s3d-status live"><span class="s3d-dot"></span><span id="sysmapSummary">AST System Map</span></span>
          <button class="s3d-btn teal" onclick="loadSystemMapUI()">↻ Scan AST</button>
          <button class="s3d-btn" onclick="openPluginsStore('studio')">⚡ RAG · Swarms · Egress</button>
        </div>
        <div class="sysmap-body" id="sysmapBody">
          <div style="color:var(--dim);font-size:12px">Click Scan AST to map workspace modules, dependencies &amp; hotspots in &lt;100ms.</div>
        </div>
      </div>
      <div id="mediaPreviewBox"></div>
    </div>

    <div class="drawer-body" id="drawer-media" style="display:none">
      <div class="card">
        <div class="card-hdr"><b>Generate Image · Video · Voice · Music</b><span class="badge cyan" id="mediaRouteBadge">Auto</span></div>
        <div id="olmStatus" style="font-size:11.5px;color:var(--dim)">Checking local &amp; remote engines...</div>
        <select id="mTarget" onchange="updateMediaRouteBadge()">
          <option value="auto">Auto (Local if available, else Remote GPU)</option>
          <option value="remote">Remote GPU (Modal $30/mo Free / RunPod)</option>
          <option value="local">Local Mac (openlocal-media)</option>
        </select>
        <select id="mKind" onchange="document.getElementById('mSrcRow').style.display=(this.value==='edit_image'||this.value==='video')?'block':'none';loadMediaModelOptions()">
          <option value="image">Image (FLUX.2 Klein 4B / 9B / Remote)</option>
          <option value="edit_image">Edit Image (Qwen-Image-Edit)</option>
          <option value="video">Video Clip (LTX-2.5 22B / Wan 2.2)</option>
          <option value="voice">Voice / TTS (Kokoro-82M / Qwen3-TTS)</option>
          <option value="music">Music Soundtrack (ACE-Step 1.5 / SA3)</option>
          <option value="sfx">Sound Effect (Stable Audio 3 Small)</option>
        </select>
        <select id="mModel" title="Choose exact model &amp; see tested ETA"></select>
        <div style="display:flex;gap:6px;align-items:center">
          <select id="mPolicySel" onchange="saveMediaPolicyUI()" title="How LK handles heavy media tools when an LLM is loaded on GPU" style="flex:1">
            <option value="ask">Orchestration: Ask Model &amp; ETA Each Time</option>
            <option value="yolo">Orchestration: ⚡ YOLO (Always Use Defaults · Never Ask)</option>
            <option value="auto_smart">Orchestration: ✦ Smart Auto-Route (GPU / Router)</option>
            <option value="remote_first">Orchestration: ☁ Always Remote GPU (Keep LLM Hot)</option>
            <option value="local_swap">Orchestration: Always Local + Safe GPU Swap</option>
          </select>
        </div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px">
          <select id="mRouterSel" onchange="saveMediaPolicyUI()" title="Optional System-One Decision Model Router">
            <option value="none">Router: Built-in (0 MB RAM)</option>
            <option value="laya_mlx">Router: Laya-MLX (~0.4G · 20ms)</option>
            <option value="kev">Router: Kev /v1/systemone (0.8B/4B)</option>
          </select>
          <input id="mRouterUrl" onchange="saveMediaPolicyUI()" placeholder="Router URL (e.g. http://127.0.0.1:8090)" />
        </div>
        <div class="demo-chips">
          <button onclick="fillDemoMedia('image','Cinematic minimalist glass developer studio at dusk, warm amber key light, ultra sharp 8k')">Demo: Studio Hero</button>
          <button onclick="fillDemoMedia('video','Slow dolly shot through an obsidian server room with glowing code ribbons, 5s cinema')">Demo: 5s Video</button>
          <button onclick="fillDemoMedia('voice','Welcome to LocalKoder. Run local models or capped remote GPUs in one click.')">Demo: Voice TTS</button>
          <button onclick="fillDemoMedia('music','Clean ambient synthwave coding soundtrack, subtle warm analog bass, 110 BPM')">Demo: Music</button>
        </div>
        <div id="mSrcRow" style="display:none"><input id="mSrc" placeholder="Source image path (e.g. media/hero.png)" /></div>
        <textarea id="mPrompt" rows="3" placeholder="Describe your image, video, voice narration, or soundtrack..."></textarea>
        <input id="mOut" placeholder="Output path (optional, e.g. media/demo.png)" />
        <div style="display:flex;gap:6px">
          <button class="btn gold" style="flex:1" onclick="triggerMediaGen()">Generate Media</button>
          <button class="btn" onclick="openPanel('remote','Remote GPUs · No GPU Needed')">Deploy GPU</button>
        </div>
        <div id="mJobOut" style="font:11.5px var(--mono);color:var(--dim);white-space:pre-wrap"></div>
      </div>
      <div class="card">
        <div class="card-hdr"><b>Workspace Media Gallery</b><button class="pill" onclick="loadMediaGallery()">Refresh</button></div>
        <div id="mediaGallery" style="display:flex;flex-direction:column;gap:4px"></div>
      </div>
    </div>

    <div class="drawer-body" id="drawer-remote" style="display:none">
      <div class="card">
        <div class="card-hdr"><b>1-Click Remote GPU Launcher</b><span class="badge green">Auto-Reaper</span></div>
        <div style="font-size:12px;color:var(--dim)">No heavy GPU on your laptop? Deploy any LLM, Image, Video, or Voice model remotely with hard time &amp; dollar caps.</div>
        <select id="remMod" onchange="populateRemotePresets()">
          <option value="image">Image Generation (FLUX.2 / MiniMax-H3 / Qwen-Edit)</option>
          <option value="video">Video Generation (Wan 2.2 / MiniMax-H3 / LTX-2.3)</option>
          <option value="audio">Voice &amp; Music (Kokoro / Qwen3-TTS / ACE-Step)</option>
          <option value="llm">Large LLMs (MedGemma 2 Q8 / Qwen4 35B / Gemma 4 31B)</option>
        </select>
        <select id="remPreset" onchange="updateGuardCalc()"></select>
        <select id="remProv" onchange="updateGuardCalc()">
          <option value="modal">Modal Serverless ($30/mo Free Credits · Scale-to-Zero)</option>
          <option value="runpod">RunPod On-Demand (Hard Time + $ Spending Cap)</option>
        </select>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px">
          <select id="remTime" onchange="updateGuardCalc()">
            <option value="30m">Time cap: 30m</option>
            <option value="1h" selected>Time cap: 1h</option>
            <option value="2h">Time cap: 2h</option>
            <option value="4h">Time cap: 4h</option>
          </select>
          <select id="remUsd" onchange="updateGuardCalc()">
            <option value="0.5">Money cap: $0.50</option>
            <option value="1.0" selected>Money cap: $1.00</option>
            <option value="2.0">Money cap: $2.00</option>
            <option value="5.0">Money cap: $5.00</option>
          </select>
        </div>
        <div class="guard-pill" id="remGuardBox">Modal Serverless ($30/mo Free Credits) · Pay per second only (60s auto-scale-to-zero)</div>
        <div style="display:flex;gap:6px">
          <button class="btn gold" style="flex:1" onclick="launchRemoteUI(false)">Launch Remote GPU</button>
          <button class="btn" onclick="launchRemoteUI(true)">Preview Script</button>
        </div>
        <pre id="remOut" style="display:none;font:11px var(--mono);background:#05070b;border:1px solid var(--border);border-radius:8px;padding:8px;max-height:190px;overflow:auto;white-space:pre-wrap;color:#7dd3fc"></pre>
      </div>
      <div class="card">
        <div class="card-hdr"><b>Connect Live Remote URL</b><button class="btn danger" style="padding:4px 8px;font-size:11px" onclick="stopAllPodsUI()">Stop All Pods</button></div>
        <input id="modalUrl" placeholder="https://your-app.modal.run or https://your-pod-8000.proxy.runpod.net" />
        <div style="display:flex;gap:6px">
          <select id="modalMod"><option value="image">Image</option><option value="video">Video</option><option value="audio">Voice / Audio</option><option value="llm">LLM</option></select>
          <button class="btn primary" onclick="connectModalUI()">Connect</button>
        </div>
        <div id="stackRemoteList" style="font:11.5px var(--mono);color:var(--dim)"></div>
      </div>
    </div>

    <div class="drawer-body" id="drawer-connect" style="display:none">
      <div class="card">
        <div class="card-hdr"><b>API Key Vault (LLMs · Voice · Media · GPUs)</b><span class="badge dim">chmod 0600</span></div>
        <div id="keyPills" style="display:flex;flex-wrap:wrap;gap:5px"></div>
        <select id="keyProv">
          <option value="openrouter">OpenRouter API Key (Claude / GPT / Gemini / Qwen)</option>
          <option value="openai">OpenAI API Key (GPT-5 · Whisper STT · TTS)</option>
          <option value="anthropic">Anthropic API Key (Claude 4)</option>
          <option value="gemini">Google Gemini API Key</option>
          <option value="mistral">Mistral Cloud API Key (Devstral · Voxtral STT)</option>
          <option value="groq">Groq API Key (Ultra-fast Whisper STT &amp; LLMs)</option>
          <option value="deepseek">DeepSeek API Key</option>
          <option value="xai">xAI Grok API Key</option>
          <option value="elevenlabs">ElevenLabs API Key (Cloud Neural TTS)</option>
          <option value="deepgram">Deepgram API Key (Cloud Speech Recognition)</option>
          <option value="fireworks">Fireworks AI API Key</option>
          <option value="together">Together AI API Key</option>
          <option value="modal">Modal Token ($30/mo Free Credits)</option>
          <option value="runpod">RunPod API Key</option>
        </select>
        <input id="keyVal" type="password" placeholder="Paste API key (saved 0600, never logged)" />
        <button class="btn primary" onclick="saveProviderKey()">Save Key Securely</button>
        <div id="keyMsg" style="font-size:11.5px;color:var(--green)"></div>
      </div>
      <div class="card">
        <div class="card-hdr"><b>Add Any Cloud / Custom Model</b><span class="badge cyan">LLM · Voice · Media</span></div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px">
          <select id="cmMod">
            <option value="llm">Chat / Coding LLM</option>
            <option value="tts">Voice / Text-to-Speech</option>
            <option value="stt">Speech Recognition (STT)</option>
            <option value="image">Image Gen Endpoint</option>
            <option value="video">Video Gen Endpoint</option>
          </select>
          <select id="cmPreset" onchange="fillCloudModelPreset(this.value)">
            <option value="">Quick Preset (optional)...</option>
            <option value="mistral">Mistral Cloud (devstral-medium-latest)</option>
            <option value="groq">Groq (llama-3.3-70b-versatile)</option>
            <option value="deepseek">DeepSeek (deepseek-reasoner)</option>
            <option value="xai">xAI Grok (grok-3)</option>
            <option value="openrouter">OpenRouter (anthropic/claude-sonnet-4)</option>
            <option value="openai">OpenAI (gpt-5)</option>
            <option value="kokoro">Local Kokoro TTS (127.0.0.1:8880)</option>
            <option value="voxtral">Local Voxtral STT (127.0.0.1:8000)</option>
          </select>
        </div>
        <input id="cmName" placeholder="Display name (e.g. Mistral Devstral Cloud)" />
        <input id="cmModel" placeholder="Model ID (e.g. devstral-medium-latest or gpt-5)" />
        <input id="cmBase" placeholder="Base URL (e.g. https://api.mistral.ai/v1)" />
        <input id="cmKey" type="password" placeholder="Optional API key (saved 0600)" />
        <button class="btn gold" onclick="saveCustomCloudModelUI()">+ Add Model &amp; Show in Picker</button>
        <div id="customCloudList" style="display:flex;flex-direction:column;gap:4px;font-size:11.5px;color:var(--dim)"></div>
      </div>
      <div class="card">
        <div class="card-hdr"><b>Voice, Speech-to-Text &amp; TTS (Mac Offline + Cloud)</b><span class="badge green" id="voiceCapBadge">Probing...</span></div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px">
          <select id="vSttEng" onchange="saveVoiceConfigUI()">
            <option value="auto">STT: Auto (MLX Parakeet / Mac Whisper)</option>
            <option value="mlx:parakeet-v3">STT: ⚡ Parakeet TDT 0.6B v3 (MLX · ~90ms)</option>
            <option value="mlx:parakeet-v2">STT: ⚡ Parakeet TDT 0.6B v2 (MLX · Best EN)</option>
            <option value="mlx:mlx-whisper-turbo">STT: ⚡ MLX Whisper Large-v3-Turbo (99 langs)</option>
            <option value="mlx:qwen3-asr">STT: ⚡ Qwen3-ASR 0.6B (MLX)</option>
            <option value="mlx:voxtral-realtime">STT: ⚡ Mistral Voxtral 4B Realtime (MLX)</option>
            <option value="whisper_local">STT: Local Mac Metal Whisper-CLI ($0)</option>
            <option value="browser">STT: Live Browser Dictation</option>
            <option value="mistral_voxtral">STT: Mistral Voxtral Cloud</option>
            <option value="groq">STT: Groq Whisper Large v3</option>
            <option value="openai">STT: OpenAI Whisper / GPT-4o</option>
            <option value="custom">STT: Custom / Local Voxtral URL</option>
          </select>
          <select id="vTtsEng" onchange="saveVoiceConfigUI()">
            <option value="auto">TTS: Auto (macOS Neural → Cloud)</option>
            <option value="macos_say">TTS: macOS Neural Voice (0 VRAM)</option>
            <option value="elevenlabs">TTS: ElevenLabs Cloud</option>
            <option value="openai">TTS: OpenAI gpt-4o-mini-tts</option>
            <option value="browser">TTS: Browser SpeechSynthesis</option>
            <option value="custom">TTS: Custom Kokoro / Voxtral URL</option>
          </select>
        </div>
        <div style="display:grid;grid-template-columns:1fr auto;gap:6px">
          <input id="vTtsVoice" onchange="saveVoiceConfigUI()" placeholder="Voice (Samantha, Daniel, alloy, rachel...)" value="Samantha" />
          <button class="btn" onclick="speakText('Hello! LocalKoder voice mode is online and ready to build.')">🔊 Test</button>
        </div>
        <input id="vCustomUrl" onchange="saveVoiceConfigUI()" placeholder="Optional custom local TTS/STT URL (e.g. http://127.0.0.1:8880/v1/audio/speech)" />
      </div>
      <div class="card">
        <div class="card-hdr"><b>Live WordPress Site Connector (REST + MCP)</b><span class="badge dim" id="wpConnBadge">Not connected</span></div>
        <div style="font-size:11.5px;color:var(--dim)">Connect ANY real WordPress site (hosting, LocalWP, Docker, or Playground) so the agent uploads local AI media, builds Gutenberg pages &amp; customizes CSS live.</div>
        <input id="wpSiteUrl" placeholder="Site URL (e.g. https://mysite.com or http://127.0.0.1:9400)" />
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px">
          <input id="wpUser" placeholder="WP Username (e.g. admin)" />
          <input id="wpPass" type="password" placeholder="Application Password (saved 0600)" />
        </div>
        <div style="display:flex;gap:6px">
          <button class="btn primary" style="flex:1" onclick="connectWordPressUI()">Connect &amp; Preview WP</button>
          <button class="btn" onclick="launchWordPressPreviewUI()" title="No WordPress site yet? Boot a local zero-MySQL one">🌐 Local WP</button>
        </div>
      </div>
      <div class="card">
        <div class="card-hdr"><b>Desktop &amp; CLI Plugins (1-Click Install)</b><button class="pill" onclick="installPluginUI('all')">Install All</button></div>
        <div style="font-size:11.5px;color:var(--dim)">Expose LocalKoder GPU-safe media, WordPress &amp; timing tools to Antigravity, Claude Desktop, Claude CLI &amp; Codex App via MCP.</div>
        <div id="pluginStatusList" style="display:flex;flex-direction:column;gap:5px;font-size:12px"></div>
      </div>
      <div class="card">
        <div class="card-hdr"><b>Default Spending &amp; Time Caps</b><span id="podCount" style="font-size:11px;color:var(--dim)">Pods: 0</span></div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px">
          <input id="capUsd" type="number" step="0.25" value="1.00" placeholder="Max USD" />
          <input id="capTime" value="1h" placeholder="Max time (e.g. 1h)" />
        </div>
        <button class="btn" onclick="saveCapsUI()">Save Safety Caps</button>
      </div>
      <div class="card">
        <div class="card-hdr"><b>MCP Tool Connectors</b><button class="pill" onclick="addMcpPreset('openlocal-media','openlocal-media')">+ OpenLocalVideos</button></div>
        <div id="mcpList" style="font-size:12px;color:var(--dim)"></div>
        <input id="mcpName" placeholder="Server name (e.g. playwright)" />
        <input id="mcpCmd" placeholder="Command + args" />
        <button class="btn" onclick="addMcpConnector()">Add MCP Server</button>
      </div>
    </div>

    <div class="drawer-body" id="drawer-harness" style="display:none">
      <div class="card">
        <b>Custom System Instructions (SYSTEM.md)</b>
        <textarea id="sysInstr" rows="2" placeholder="Optional instructions injected into every turn..."></textarea>
        <button class="btn" onclick="saveSysInstructions()">Save Instructions</button>
      </div>
      <div class="card">
        <b>Skills (0 startup tokens) &amp; Easy Import</b>
        <div id="skillList" style="font-size:12px;color:var(--dim);max-height:110px;overflow:auto"></div>
        <input id="skName" placeholder="Skill name (e.g. my-style)" />
        <textarea id="skBody" rows="2" placeholder="Paste SKILL.md markdown or https://...SKILL.md URL"></textarea>
        <button class="btn primary" onclick="importSkillUI()">Import Skill</button>
      </div>
      <div class="card">
        <b>Persistent Memory</b>
        <input id="memFact" placeholder="Save a preference or project rule..." />
        <div style="display:flex;gap:6px">
          <select id="memScope" style="width:110px"><option value="project">Project</option><option value="user">User</option><option value="global">Global</option></select>
          <button class="btn" style="flex:1" onclick="saveMemoryFact()">Save Fact</button>
        </div>
        <div id="memList" style="font-size:11.5px;color:var(--dim);max-height:100px;overflow:auto;white-space:pre-wrap"></div>
      </div>
      <div class="card">
        <div class="card-hdr"><b>File Checkpoints</b><button class="pill" onclick="undoCheckpoint()">Undo Last</button></div>
        <div id="cpList" style="font-size:12px;color:var(--dim)"></div>
      </div>
      <div class="card">
        <b>Fallback Chain</b>
        <div style="display:flex;gap:6px"><input id="fbSpec" placeholder="e.g. openrouter/anthropic/claude-sonnet-4" /><button class="pill" onclick="addFallback()">Add</button></div>
        <div id="fbList" style="font-size:11.5px;color:var(--dim)"></div>
      </div>
    </div>

    <div class="drawer-body" id="drawer-files" style="display:none">
      <div class="card-hdr"><span style="font:11.5px var(--mono);color:var(--dim)" id="cwdLabel"></span><button class="pill" onclick="loadFiles()">Refresh</button></div>
      <div id="fileList"></div>
    </div>
  </aside>
</div>

<!-- Model / Downloaded / HF Trending / Quant Picker Modal -->
<div class="modal-bg" id="modalBg" onclick="if(event.target===this)closeModelModal()">
  <div class="modal">
    <div class="modal-top">
      <div class="modal-title">
        <b>Models &amp; Compute</b>
        <span id="modalHwMeta">Probing GPU &amp; disk cache...</span>
      </div>
      <div class="modal-top-actions">
        <button class="modal-refresh-btn" id="modalRefreshBtn" onclick="refreshModelModalNow()" title="Refresh live GPU servers &amp; disk cache">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-2.64-6.36"/><polyline points="21 3 21 9 15 9"/></svg>
          <span id="modalRefreshLbl">Refresh</span>
        </button>
        <button class="modal-close" onclick="closeModelModal()" title="Close (Esc)">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M18 6L6 18M6 6l12 12"/></svg>
        </button>
      </div>
    </div>
    <div class="modal-active-bar idle" id="modalActiveBar">
      <div class="mab-left">
        <span class="mab-dot"></span>
        <div class="mab-txt"><b id="mabTitle">No model loaded on GPU</b><span id="mabSub">Pick a Downloaded model below for instant boot or search HuggingFace</span></div>
      </div>
      <div id="mabBtns" style="display:flex;gap:6px"></div>
    </div>
    <div class="modal-hdr">
      <div class="search-shell">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><path d="M21 21l-4.35-4.35"/></svg>
        <input id="modalSearch" placeholder="Filter downloaded/local models, search HF, or paste any repo/URL..." oninput="renderModalList()" onkeydown="if(event.key==='Enter')searchHFModal()" />
      </div>
      <button class="btn gold" id="hfSearchBtn" onclick="searchHFModal()">Search HF</button>
    </div>
    <div class="modal-tabs" id="modalTabs">
      <button class="active" data-tab="all" onclick="setModalTab('all',this)">My Models <span class="tab-cnt" id="cnt-mine">0</span></button>
      <button data-tab="downloaded" onclick="setModalTab('downloaded',this)">Downloaded <span class="tab-cnt" id="cnt-dl">0</span></button>
      <button data-tab="trending" onclick="setModalTab('trending',this)">HF Trending</button>
      <button data-tab="gemma" onclick="setModalTab('gemma',this)">Gemma &amp; MedGemma</button>
      <button data-tab="remote" onclick="setModalTab('remote',this)">Remote GPUs</button>
      <button data-tab="cloud" onclick="setModalTab('cloud',this)">Cloud API</button>
      <button data-tab="media" onclick="setModalTab('media',this)">Media</button>
      <div class="spacer"></div>
      <select id="hfSortSel" class="mini-sel" style="display:none" onchange="loadTrendingModal()">
        <option value="trending">Sort: Trending</option>
        <option value="likes">Sort: Most Liked</option>
        <option value="downloads">Sort: Most Downloaded</option>
      </select>
    </div>
    <div class="modal-list" id="modalList"></div>
  </div>
</div>
<div class="toast-wrap" id="toastWrap"></div>
<!-- Fullscreen Media Lightbox Modal -->
<div class="lightbox-bg" id="lightboxBg" onclick="if(event.target===this)closeLightbox()">
  <div class="lightbox-box">
    <div class="lightbox-body" id="lightboxBody"></div>
    <div class="lightbox-foot">
      <span id="lightboxCap"></span>
      <div class="cmc-btns">
        <a id="lightboxDl" download>⬇ Download</a>
        <button onclick="closeLightbox()">Close (Esc)</button>
      </div>
    </div>
  </div>
</div>

<!-- Wave 1.5: AnvilTerm-Inspired Floating Voice Input Pill -->
<div class="lkv-overlay" id="lkVoiceOverlay" role="dialog" aria-label="Live Voice Input">
  <div class="lkv-transcript" id="lkVoiceTranscript"></div>
  <div class="lkv-orb" id="lkVoiceOrb" onclick="toggleVoiceBar()" title="Click to choose Microphone / Auto-Send options"></div>
  <canvas class="lkv-wave" id="lkVoiceWave"></canvas>
  <span class="lkv-timer" id="lkVoiceTimer">0:00</span>
  <span class="lkv-cost" id="lkVoiceCost" title="Voice spend this month">$0.00 local</span>
  <button class="lkv-chip" id="lkVoiceChip" onclick="cycleAnvilVoiceEngine()" title="Click to cycle Local Parakeet / Whisper / Cloud Gemini / Groq / Browser Speech">
    <span id="lkVoiceChipLbl">Local · Parakeet</span>
  </button>
  <button class="lkv-stop" id="lkVoiceStop" onclick="stopAnvilVoice(true)" title="Stop &amp; transcribe"><i></i></button>
</div>

<!-- Local & Remote Compute Hardware Benchmark Modal -->
<div class="modal-bg" id="computeModal" onclick="if(event.target===this)closeComputeModal()">
  <div class="modal" style="width:940px;max-height:90vh">
    <div class="modal-top">
      <div class="modal-title">
        <b>Local &amp; Remote Compute</b>
        <span id="cmpHdrSub">Benchmark this machine · Bring Your Own Cloud GPU (Modal · RunPod)</span>
      </div>
      <div style="display:flex;gap:8px;align-items:center">
        <button class="btn" id="cmpBenchBtn" onclick="runComputeBenchmarkUI()">⚡ Re-Run Benchmark</button>
        <button class="pill" onclick="closeComputeModal()">✕</button>
      </div>
    </div>
    <div class="cmp-body">
      <div class="cmp-banner" id="cmpBanner">
        <div>
          <div style="font:700 13.5px var(--font);color:#f8fafc" id="cmpVerdictTitle">Benchmarking your local hardware...</div>
          <div style="font-size:12px;color:var(--text-2);margin-top:2px" id="cmpVerdictSub">Checking Apple Silicon / CUDA GPU budget, memory bandwidth, disk headroom, and installed models.</div>
        </div>
        <span class="badge cyan" id="cmpVerdictBadge">Probing...</span>
      </div>

      <div class="cmp-matrix" id="cmpMatrix"></div>

      <div>
        <div style="font:600 12px var(--font);color:var(--text-2);margin-bottom:8px;text-transform:uppercase;letter-spacing:.05em">1. Pick Where You Want To Run</div>
        <div class="cmp-targets">
          <button class="cmp-card selected" data-target="local" onclick="pickComputeTarget('local')">
            <div class="cc-top"><span class="cc-name">⚡ This Mac (Local)</span><span class="cc-tag">$0.00</span></div>
            <div class="cc-sub">100% private offline models on your hardware with 4-Stage Safe GPU Swap.</div>
          </button>
          <button class="cmp-card" data-target="modal" onclick="pickComputeTarget('modal')">
            <div class="cc-top"><span class="cc-name">☁ Modal Serverless</span><span class="cc-tag" style="color:#6ee7b7">$30/mo FREE</span></div>
            <div class="cc-sub">Instant L40S / A100 scale-to-zero workers with official starter credits &amp; $0 idle spend.</div>
          </button>
          <button class="cmp-card" data-target="runpod" onclick="pickComputeTarget('runpod')">
            <div class="cc-top"><span class="cc-name">☁ RunPod GPU Pod</span><span class="cc-tag" style="color:#fcd34d">$-Cap</span></div>
            <div class="cc-sub">Dedicated RTX 4090 / A100 pods with hard time &amp; dollar Auto-Reaper caps.</div>
          </button>
        </div>
      </div>

      <div class="cmp-section" id="cmpLocalConfirm">
        <div class="card-hdr"><b>Local Mode Ready</b><span class="badge green">$0.00 Cloud Spend</span></div>
        <div style="font-size:12.5px;color:var(--text-2)">LocalKoder will run Qwen 4, FLUX.2, LTX-2.5, Stable Audio 3, Parakeet MLX &amp; Kokoro-82M right on this machine with automatic Safe GPU Swap.</div>
        <div style="display:flex;gap:8px;justify-content:flex-end">
          <button class="btn primary" onclick="activateLocalComputeUI()">Use This Mac Locally →</button>
        </div>
      </div>

      <div class="cmp-section" id="cmpCloudFlow" style="display:none">
        <div class="card-hdr">
          <b id="cmpByocTitle">2. Bring Your Own Modal Token</b>
          <span class="badge dim" id="cmpCredBadge">Not connected · chmod 0600</span>
        </div>
        <div style="display:flex;gap:8px;align-items:center">
          <input id="cmpCredInput" type="password" style="flex:1;background:#0b0d14;color:#f8fafc;border:1px solid var(--border);border-radius:8px;padding:8px 10px;font:12.5px var(--mono);outline:none" placeholder="Paste token_id:token_secret (from modal.com/settings)..." />
          <button class="btn primary" id="cmpVerifyBtn" onclick="verifyComputeCredUI()">Verify &amp; Save (0600)</button>
        </div>
        <div id="cmpCredMsg" style="font:500 12px var(--font);color:#7dd3fc"></div>

        <div style="border-top:1px solid rgba(255,255,255,0.07);padding-top:10px;display:flex;flex-direction:column;gap:8px">
          <div class="card-hdr"><b id="cmpDeployTitle">3. Deploy &amp; Vibe-Code on Cloud GPU</b><span class="badge cyan">Auto-Reaper Protected</span></div>
          <div style="display:grid;grid-template-columns:1.4fr 1fr 1fr;gap:8px">
            <select id="cmpDeployMode" style="background:#0b0d14;color:#f8fafc;border:1px solid var(--border);border-radius:8px;padding:7px 9px;font:12px var(--font)">
              <option value="all">Full Stack: ALL Models on Cloud (Zero Local GPU)</option>
              <option value="hybrid">Hybrid: Code LLM Local + Heavy Media on Cloud</option>
            </select>
            <select id="cmpBudgetSel" style="background:#0b0d14;color:#f8fafc;border:1px solid var(--border);border-radius:8px;padding:7px 9px;font:12px var(--font)">
              <option value="30m">Time cap: 30m</option>
              <option value="1h" selected>Time cap: 1h</option>
              <option value="2h">Time cap: 2h</option>
              <option value="4h">Time cap: 4h</option>
            </select>
            <select id="cmpUsdSel" style="background:#0b0d14;color:#f8fafc;border:1px solid var(--border);border-radius:8px;padding:7px 9px;font:12px var(--font)">
              <option value="0.50">Cap: $0.50</option>
              <option value="1.00" selected>Cap: $1.00</option>
              <option value="2.00">Cap: $2.00</option>
              <option value="5.00">Cap: $5.00</option>
            </select>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap">
            <button class="btn gold" id="cmpDeployBtn" onclick="deployComputeStackUI(false)">🚀 1-Click Deploy Stack</button>
            <button class="btn" onclick="deployComputeStackUI(true)">Preview Plan</button>
            <a id="cmpPartnerLinkBtn" class="btn" href="https://modal.com/signup" target="_blank" rel="noopener noreferrer" style="text-decoration:none;display:inline-flex;align-items:center">↗ Get $30/mo Free Modal Credits</a>
          </div>
          <pre id="cmpDeployOut" style="display:none;margin:0;padding:10px;border-radius:8px;background:#070910;border:1px solid var(--border);font:11.5px var(--mono);color:#93c5fd;max-height:140px;overflow:auto;white-space:pre-wrap"></pre>
          <div style="display:flex;gap:8px;align-items:center;margin-top:2px">
            <input id="cmpConnectUrl" style="flex:1;background:#0b0d14;color:#f8fafc;border:1px solid var(--border);border-radius:8px;padding:8px 10px;font:12px var(--mono);outline:none" placeholder="Paste live Modal / RunPod endpoint URL (https://...modal.run or .proxy.runpod.net)" />
            <button class="btn primary" onclick="connectComputeUrlUI()">Connect All Models</button>
          </div>
        </div>
      </div>
    </div>
  </div>
</div>

<!-- Secure Home Cloud Host (`lk serve`) & Client Connect (`lk connect`) + Phone QR Modal -->
<div class="modal-bg" id="tunnelModal" onclick="if(event.target===this)closeTunnelModal()">
  <div class="modal" style="width:580px;max-height:90vh">
    <div class="modal-top">
      <div class="modal-title">
        <b>🌐 Remote Home Cloud &amp; Phone</b>
        <span>Zero-File-Access Compute · Scoped Bearer Key · Seatbelt Sandbox</span>
      </div>
      <button class="pill" onclick="closeTunnelModal()">✕</button>
    </div>
    <div class="cmp-body">
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;background:#0b0d14;padding:4px;border-radius:10px;border:1px solid var(--border)">
        <button id="rmTabHost" class="btn primary" style="justify-content:center" onclick="switchRemoteHostTab('host')">🖥 Host This Mac</button>
        <button id="rmTabClient" class="btn" style="justify-content:center" onclick="switchRemoteHostTab('client')">💻 Connect to Home Mac</button>
      </div>

      <!-- TAB 1: Host This Mac (`lk serve`) -->
      <div id="rmPaneHost" style="display:flex;flex-direction:column;gap:10px">
        <div style="font-size:12.5px;color:var(--text-2);line-height:1.5">
          Use this Mac's GPU from your Windows PC, thin laptop, Cursor, OpenCode, or phone. <b>Compute Only</b> blocks all files, shell &amp; UI routes with HTTP 403.
        </div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
          <select id="rmHostScopeSel" style="background:#0b0d14;color:#f8fafc;border:1px solid var(--border);border-radius:8px;padding:8px 10px;font:12px var(--font)">
            <option value="compute">🔒 Compute Only (Safe · Zero File Access)</option>
            <option value="managed">🛡 Phone &amp; Managed Sandbox (QR + Seatbelt)</option>
          </select>
          <select id="tunnelProvSel" style="background:#0b0d14;color:#f8fafc;border:1px solid var(--border);border-radius:8px;padding:8px 10px;font:12px var(--font)">
            <option value="cloudflare">Cloudflare Tunnel (Zero Account)</option>
            <option value="tailscale">Tailscale Funnel (HTTPS :8443)</option>
          </select>
        </div>
        <div style="display:flex;gap:8px;align-items:center">
          <button class="btn gold" id="tunnelStartBtn" style="flex:1" onclick="startTunnelUI()">⚡ Start Secure Host</button>
          <button class="btn danger" id="tunnelStopBtn" style="display:none" onclick="stopTunnelUI()">Stop</button>
          <button class="btn" id="rmRotateBtn" onclick="rotateHostKeyUI()" title="Revoke old keys &amp; mint a new 256-bit lk_sk_ key">↻ Rotate Key</button>
        </div>

        <div id="tunnelStatusBox" class="qr-wrap" style="display:none;align-items:stretch;gap:8px">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px">
            <span style="font:600 12px var(--font);color:#6ee7b7" id="tunnelLiveLbl">✓ Secure Host Live</span>
            <span class="badge cyan" id="rmScopeBadge">COMPUTE-ONLY</span>
          </div>
          <div style="font-size:11px;color:var(--dim)">1. Run on your Windows PC / thin laptop:</div>
          <div style="display:flex;gap:6px;width:100%">
            <input id="rmConnectCmdOut" readonly style="flex:1;background:#070910;color:#6ee7b7;border:1px solid var(--border);border-radius:8px;padding:7px 9px;font:11px var(--mono)" />
            <button class="btn primary" onclick="copyFieldText('rmConnectCmdOut','Connect command copied!')">Copy</button>
          </div>
          <div style="font-size:11px;color:var(--dim)">2. Or paste in Cursor / OpenCode / Cline (OpenAI-compatible):</div>
          <div style="display:flex;gap:6px;width:100%">
            <input id="rmOpenAiBaseOut" readonly style="flex:1;background:#070910;color:#93c5fd;border:1px solid var(--border);border-radius:8px;padding:7px 9px;font:11px var(--mono)" />
            <button class="btn" onclick="copyFieldText('rmOpenAiBaseOut','OpenAI Base URL copied!')">Copy URL</button>
            <button class="btn" onclick="copyFieldText('rmApiKeyOut','API Key copied!')">Copy Key</button>
          </div>
          <input id="rmApiKeyOut" type="hidden" />
          <div id="rmPhoneQrWrap" style="display:none;flex-direction:column;align-items:center;gap:6px;padding-top:6px;border-top:1px solid rgba(255,255,255,0.08)">
            <div id="tunnelQrBox"></div>
            <div style="display:flex;gap:6px;width:100%">
              <input id="tunnelUrlOut" readonly style="flex:1;background:#070910;color:#93c5fd;border:1px solid var(--border);border-radius:8px;padding:7px 9px;font:11px var(--mono)" />
              <button class="btn primary" onclick="copyTunnelUrl()">Copy Phone Link</button>
            </div>
          </div>
        </div>
        <div id="tunnelErrBox" style="display:none;font:12px var(--mono);color:#fca5a5;padding:8px 10px;border-radius:8px;background:rgba(220,38,38,0.14);border:1px solid rgba(248,113,113,0.3)"></div>
      </div>

      <!-- TAB 2: Connect to Home Mac (`lk connect`) -->
      <div id="rmPaneClient" style="display:none;flex-direction:column;gap:10px">
        <div style="font-size:12.5px;color:var(--text-2);line-height:1.5">
          Point this PC to your Home Mac running <code>lk serve</code>. Your files, git &amp; terminal stay <b>100% local on this PC</b>; only GPU inference &amp; media run at home ($0/mo).
        </div>
        <div id="rmClientConnectedBanner" style="display:none;padding:10px 12px;border-radius:10px;background:rgba(16,185,129,0.12);border:1px solid rgba(52,211,153,0.35);font:500 12px var(--font);color:#a7f3d0"></div>
        <input id="rmClientUrlIn" style="background:#0b0d14;color:#f8fafc;border:1px solid var(--border);border-radius:8px;padding:9px 11px;font:12.5px var(--mono);outline:none" placeholder="Home Server URL (https://xxxx.trycloudflare.com or http://192.168.1.42:8789)" />
        <input id="rmClientKeyIn" type="password" style="background:#0b0d14;color:#f8fafc;border:1px solid var(--border);border-radius:8px;padding:9px 11px;font:12.5px var(--mono);outline:none" placeholder="Home Server API Key (lk_sk_... — saved strictly chmod 0600)" />
        <label style="display:flex;align-items:center;gap:8px;font-size:12px;color:var(--text-2);cursor:pointer">
          <input type="checkbox" id="rmClientManagedChk" />
          <span>Managed Agent Mode (execute tasks inside Home Mac's sandbox instead of locally)</span>
        </label>
        <div style="display:flex;gap:8px">
          <button class="btn primary" id="rmClientConnectBtn" style="flex:1" onclick="connectRemoteHostUI()">⚡ Connect to Home Mac</button>
          <button class="btn danger" id="rmClientDisconnectBtn" style="display:none" onclick="disconnectRemoteHostUI()">Disconnect</button>
        </div>
        <div id="rmClientMsg" style="font:500 12px var(--font);color:#7dd3fc"></div>
      </div>
    </div>
  </div>
</div>

<!-- Wave 2: Codex-App-Style 1-Tap Connectors, Dynamic MCPs, Cross-Agent Skills & Universal Plugins Store -->
<div class="modal-bg" id="pluginsModal" onclick="if(event.target===this)closePluginsStore()">
  <div class="modal" style="width:980px;max-height:90vh">
    <div class="modal-top">
      <div class="modal-title">
        <b>🧩 Plugins, Connectors &amp; Cross-Agent Skills</b>
        <span id="plgHdrSub">Dynamic Lazy MCP Loading · SEP-1865 MCP Apps · Antigravity · Codex · Claude</span>
      </div>
      <div style="display:flex;gap:8px;align-items:center">
        <button class="btn" onclick="openMcpAppModal('localkoder-models','ui://localkoder/model-studio.html','LocalKoder Model Studio')">⚡ Open Model Studio App</button>
        <button class="pill" onclick="closePluginsStore()">✕</button>
      </div>
    </div>
    <div class="plg-tabs" id="plgTabs">
      <button class="plg-tab active" data-ptab="connectors" onclick="setPluginsTab('connectors',this)">1-Tap Connectors</button>
      <button class="plg-tab" data-ptab="mcps" onclick="setPluginsTab('mcps',this)">Dynamic MCPs</button>
      <button class="plg-tab" data-ptab="skills" onclick="setPluginsTab('skills',this)">Cross-Agent Skills</button>
      <button class="plg-tab" data-ptab="import" onclick="setPluginsTab('import',this)">Import Plugins</button>
      <button class="plg-tab" data-ptab="export" onclick="setPluginsTab('export',this)">Export To Agents</button>
      <button class="plg-tab" data-ptab="studio" onclick="setPluginsTab('studio',this)">⚡ Studio Pro</button>
    </div>
    <div class="cmp-body" id="plgBody" style="min-height:460px">
      <!-- Tab 1: 1-Tap Connectors -->
      <div id="plg-pane-connectors">
        <div style="display:flex;gap:8px;margin-bottom:10px;flex-wrap:wrap">
          <input id="connSearch" oninput="renderConnectorsGrid()" placeholder="Search connectors (GitHub, Supabase, Cloudflare, Playwright, OpenLocalVideos, Stripe...)" style="flex:1;min-width:220px;background:#0b0d14;color:#f8fafc;border:1px solid var(--border);border-radius:8px;padding:8px 10px;font:12.5px var(--font);outline:none" />
          <span class="badge cyan" id="dynSavedBadge">Dynamic Loading · 0 tokens idle</span>
        </div>
        <div class="plg-grid" id="connectorsGrid"></div>
      </div>

      <!-- Tab 2: Dynamic MCPs (stdio + Streamable HTTP) -->
      <div id="plg-pane-mcps" style="display:none">
        <div class="cmp-section" style="margin-bottom:12px">
          <div class="card-hdr"><b>+ Add Custom MCP Server (Stdio or Streamable HTTP)</b><span class="badge green">Lazy-Loaded · Auto-Reaped</span></div>
          <div style="display:grid;grid-template-columns:1fr 120px 1.6fr;gap:8px">
            <input id="dynMcpName" placeholder="Server name (e.g. my-api)" style="background:#0b0d14;color:#f8fafc;border:1px solid var(--border);border-radius:8px;padding:7px 9px;font:12px var(--mono)" />
            <select id="dynMcpTr" onchange="toggleCustomMcpFields()" style="background:#0b0d14;color:#f8fafc;border:1px solid var(--border);border-radius:8px;padding:7px 9px;font:12px var(--font)">
              <option value="stdio">Stdio CLI</option>
              <option value="http">Remote HTTP</option>
            </select>
            <input id="dynMcpCmd" placeholder="npx -y @modelcontextprotocol/server-..." style="background:#0b0d14;color:#f8fafc;border:1px solid var(--border);border-radius:8px;padding:7px 9px;font:12px var(--mono)" />
          </div>
          <div style="display:flex;gap:8px;align-items:center">
            <input id="dynMcpTok" type="password" placeholder="Optional Bearer token (saved chmod 0600, only for Remote HTTP)" style="flex:1;background:#0b0d14;color:#f8fafc;border:1px solid var(--border);border-radius:8px;padding:7px 9px;font:12px var(--mono)" />
            <button class="btn primary" onclick="addCustomDynamicMcpUI()">Save &amp; Probe MCP</button>
          </div>
        </div>
        <div id="dynamicMcpsList" style="display:flex;flex-direction:column;gap:8px"></div>
      </div>

      <!-- Tab 3: Cross-Agent Skills Discovery & 1-Tap Import -->
      <div id="plg-pane-skills" style="display:none">
        <div style="display:flex;gap:8px;margin-bottom:10px;flex-wrap:wrap;align-items:center">
          <input id="skSearch" oninput="loadCrossAgentSkills()" placeholder="Search skills across Antigravity, Codex App, Claude Code, Cursor &amp; LocalKoder..." style="flex:1;min-width:220px;background:#0b0d14;color:#f8fafc;border:1px solid var(--border);border-radius:8px;padding:8px 10px;font:12.5px var(--font);outline:none" />
          <select id="skSourceSel" onchange="loadCrossAgentSkills()" style="background:#0b0d14;color:#f8fafc;border:1px solid var(--border);border-radius:8px;padding:8px 10px;font:12px var(--font)">
            <option value="">All Agents</option>
            <option value="Antigravity">Antigravity</option>
            <option value="Codex">Codex App / CLI</option>
            <option value="Claude">Claude Code / Desktop</option>
            <option value="Shared">Shared .agents</option>
            <option value="Cursor">Cursor</option>
            <option value="LocalKoder">LocalKoder</option>
          </select>
          <span class="badge cyan" id="skCountBadge">Scanning...</span>
        </div>
        <div id="crossSkillsList" class="plg-grid"></div>
      </div>

      <!-- Tab 4: Import Universal Plugins (Antigravity / Codex / Claude / GitHub URL) -->
      <div id="plg-pane-import" style="display:none">
        <div class="cmp-section" style="margin-bottom:12px">
          <div class="card-hdr"><b>Install Any Universal Multi-Agent Plugin</b><span class="badge cyan">agent-plugins.org · .codex-plugin · .claude-plugin · plugin.json</span></div>
          <div style="display:flex;gap:8px">
            <input id="plugImportSrc" placeholder="Paste GitHub repo URL (https://github.com/...) or local plugin folder path..." style="flex:1;background:#0b0d14;color:#f8fafc;border:1px solid var(--border);border-radius:8px;padding:8px 10px;font:12px var(--mono)" />
            <button class="btn gold" onclick="importUniversalPluginUI()">Import Plugin</button>
          </div>
          <div id="plugImportMsg" style="font:12px var(--mono);color:#6ee7b7"></div>
        </div>
        <div style="font:600 11.5px var(--font);color:var(--text-2);margin-bottom:8px;text-transform:uppercase;letter-spacing:.05em">Discovered Installed Plugins on This Mac (Antigravity · Codex App · Claude)</div>
        <div id="hostPluginsGrid" class="plg-grid"></div>
      </div>

      <!-- Tab 5: Export LocalKoder Into All 6 AI Agents -->
      <div id="plg-pane-export" style="display:none">
        <div class="cmp-banner" style="margin-bottom:12px">
          <div>
            <div style="font:700 13.5px var(--font);color:#f8fafc">Give Antigravity, Codex App, Claude &amp; Cursor Full Local Model Control</div>
            <div style="font-size:12px;color:var(--text-2);margin-top:2px">Installs one Universal Multi-Agent Plugin (`lk mcp serve` + SEP-1865 Model Studio MCP App + Skills) so every agent can search, download, run, evict &amp; swap local AI models on your Mac.</div>
          </div>
          <button class="btn gold" onclick="exportToAgentsUI('all')">🚀 Install Into All 6 Agents</button>
        </div>
        <div id="exportAgentsGrid" class="plg-grid"></div>
      </div>

      <!-- Tab 6: Wave 3 Studio Pro (Zero-Postgres RAG · Git-Worktree Swarms · Film Crew Director · Zero-Trust Egress) -->
      <div id="plg-pane-studio" style="display:none">
        <div class="studio-grid">
          <div class="studio-card">
            <h4><span>📚 Hybrid Local RAG (SQLite FTS5 + Vector)</span><span class="badge green" id="ragStatBadge">0 files</span></h4>
            <div style="display:flex;gap:6px">
              <input id="ragQueryIn" placeholder="Search code, PDF, DOCX, PPTX with citations..." style="flex:1;background:#0b0d14;color:#f8fafc;border:1px solid var(--border);border-radius:7px;padding:6px 8px;font:12px var(--font)" onkeydown="if(event.key==='Enter')runRagQueryUI()" />
              <button class="btn primary" onclick="runRagQueryUI()">Query</button>
              <button class="btn" onclick="runRagIndexUI()">Index</button>
            </div>
            <pre class="studio-out" id="ragOut">Zero-Postgres hybrid BM25 + 128-dim vector index. Click Index or Query.</pre>
          </div>
          <div class="studio-card">
            <h4><span>🐝 Git-Worktree Coding Swarms</span><span class="badge cyan" id="swarmStatBadge">Flight Mode</span></h4>
            <div style="display:flex;gap:6px">
              <input id="swarmGoalIn" placeholder="Swarm goal (e.g. Add auth + tests)" style="flex:1;background:#0b0d14;color:#f8fafc;border:1px solid var(--border);border-radius:7px;padding:6px 8px;font:12px var(--font)" />
              <button class="btn gold" onclick="createSwarmUI()">Spawn</button>
              <button class="btn" onclick="loadSwarmsUI()">↻</button>
            </div>
            <pre class="studio-out" id="swarmOut">Isolated git worktree branches + topological dry-run conflict checks.</pre>
          </div>
          <div class="studio-card">
            <h4><span>🎬 5-Role Film Crew Storyboard</span><span class="badge gold" id="dirStatBadge">Approval Gate</span></h4>
            <div style="display:flex;gap:6px">
              <input id="dirTopicIn" placeholder="Film topic (e.g. Abyssal Aquarium Launch)" style="flex:1;background:#0b0d14;color:#f8fafc;border:1px solid var(--border);border-radius:7px;padding:6px 8px;font:12px var(--font)" />
              <button class="btn primary" onclick="planDirectorUI()">Plan</button>
              <button class="btn" id="dirApproveBtn" style="display:none" onclick="approveDirectorUI()">Approve → .orb</button>
            </div>
            <pre class="studio-out" id="dirOut">Screenwriter → Casting → Cinematographer → Storyboard → Editor (beat-synced).</pre>
          </div>
          <div class="studio-card">
            <h4><span>🛡️ Zero-Trust Egress &amp; Air-Gapped Mode</span><span class="badge green" id="egressBadge">Local Only</span></h4>
            <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
              <label style="display:inline-flex;align-items:center;gap:6px;font-size:12px;color:#e2e8f0;cursor:pointer">
                <input type="checkbox" id="egressAirgapChk" onchange="toggleAirgapUI(this.checked)" />
                Air-Gapped Offline Mode (block all external domains)
              </label>
              <button class="btn" onclick="loadEgressUI()">↻ Policy</button>
            </div>
            <pre class="studio-out" id="egressOut">Policy stored chmod 0600 in ~/.localkoder/egress.json · Tier-1 Reflex &lt;50ms active.</pre>
          </div>
        </div>
      </div>
    </div>
  </div>
</div>

<!-- Wave 2: Sandboxed SEP-1865 MCP App Host Modal -->
<div class="modal-bg" id="mcpAppModal" onclick="if(event.target===this)closeMcpAppModal()">
  <div class="modal" style="width:860px;max-height:92vh">
    <div class="modal-top">
      <div class="modal-title">
        <b id="mcpAppTitle">Interactive MCP App</b>
        <span id="mcpAppMeta">SEP-1865 Sandboxed Host</span>
      </div>
      <button class="pill" onclick="closeMcpAppModal()">✕</button>
    </div>
    <div style="padding:10px 14px 14px">
      <iframe id="mcpAppFrame" class="mcp-app-frame" sandbox="allow-scripts"></iframe>
    </div>
  </div>
</div>

<script>
let TOKEN = new URLSearchParams(location.search).get('token') || '';
const apiHeaders = (extra={}) => Object.assign(TOKEN ? {'X-LocalCoder-Token': TOKEN} : {}, extra);

let STATE = {model:'', api_base:'', mode:'coding', perm_mode:'auto', sandbox:'workspace', session_id:'', cwd:'', history:[], attachments:[], modalTab:'all', entries:[], hfResults:[], trendingResults:[], mediaFit:[], remotePresets:[], stack:{}, modelsLoaded:false, _modelsPromise:null, _inSubView:false, hwMeta:''};
let currentAbort = null, mediaRecorder = null, audioChunks = [], activePanel = '';

const SAMPLE_PROMPTS = {
  medical: [
    {label:'Sample Lab Sheet + Triage', action:'sample_lab', med:true},
    {label:'Clinical Vignette (eGFR + CURB-65)', mode:'medical', med:true, prompt:'Patient: 68yo male, weight 82 kg, height 175 cm, serum creatinine 1.6 mg/dL, fever 38.9C, RR 32/min, BP 88/56, BUN 24 mg/dL, alert. Please compute BMI and CKD-EPI eGFR using clinical_score_calc, summarize CURB-65 risk factors in a table, and outline research-only differential considerations.'},
    {label:'Chest X-Ray Structured Readout', mode:'medical', med:true, prompt:'Analyze the attached medical image using a structured Findings, Impression, and Differential Considerations table. Note image quality and key landmarks (research workflow only).'},
    {label:'SOAP Note -> Structured JSON', mode:'medical', med:true, prompt:'Convert this intake note into a structured SOAP summary and FHIR-inspired JSON: "45yo female presents with 3 days of right knee swelling after hiking, no fever, mild tenderness over medial joint line, full extension, pain with flexion >90 deg."'},
  ],
  coding: [
    {label:'Build Interactive React-Style Dashboard', mode:'coding', prompt:'Build a single-file index.html modern analytics dashboard with dark glassmorphism, interactive KPI cards, live SVG chart filtering, and CSV export, then preview it.'},
    {label:'Playable 60fps Canvas Arcade Game', mode:'coding', prompt:'Build a single-file HTML5 neon vector space shooter game with 60fps canvas loop, WebAudio sound effects, score HUD, and mobile/keyboard controls in game.html.'},
    {label:'Audit Repo & Write Pytest Suite', mode:'coding', prompt:'Inspect the files in this workspace, summarize the architecture in a concise table, spot any edge-case bugs, and suggest targeted pytest tests.'},
    {label:'MedGemma 2 Sample Lab Test', action:'sample_lab', med:true},
  ],
  multimodal: [
    {label:'Storyboard + Hero Image + Video', mode:'multimodal', prompt:'Create a 3-shot launch trailer storyboard for LocalKoder and generate shot 1 hero image via generate_media.'},
    {label:'UI Screenshot -> Clean HTML Clone', mode:'coding', prompt:'I will paste or attach a UI screenshot (Cmd+V). Recreate it cleanly as a responsive single-file HTML/CSS mockup with live preview.'},
    {label:'Sample Lab Sheet Analysis', action:'sample_lab', med:true},
  ],
};

function renderInspirations(){
  const box = document.getElementById('inspPills'); if(!box) return;
  const isMed = STATE.mode==='medical' || /medgemma/i.test(STATE.model||'');
  const key = isMed ? 'medical' : (STATE.mode==='multimodal' ? 'multimodal' : 'coding');
  document.getElementById('inspTitle').textContent = isMed ? 'MedGemma 2 Clinical Sample Inputs (Research Only)' : 'Sample Prompts & Test Inputs';
  box.innerHTML = (SAMPLE_PROMPTS[key] || SAMPLE_PROMPTS.coding).map((it, idx)=>{
    const cls = 'insp-pill' + (it.med ? ' med' : '');
    if(it.action==='sample_lab') return `<button class="${cls}" onclick="loadSampleLabTest()">+ ${esc(it.label)}</button>`;
    return `<button class="${cls}" onclick="useSamplePrompt('${key}',${idx})">${esc(it.label)}</button>`;
  }).join('');
}
function useSamplePrompt(key, idx){
  const it = (SAMPLE_PROMPTS[key]||[])[idx]; if(!it) return;
  if(it.mode) setMode(it.mode);
  const ta = document.getElementById('prompt'); ta.value = it.prompt; ta.focus();
}
async function loadSampleLabTest(){
  setMode('medical');
  const r = await fetch('/api/sample_lab_image', {headers: apiHeaders()});
  const d = await r.json();
  if(d.ok){
    STATE.attachments.push(d); renderAttachments();
    const ta = document.getElementById('prompt');
    ta.value = 'Analyze this synthetic metabolic & CBC lab report image. Extract all out-of-range values into a Markdown table, call clinical_score_calc for CKD-EPI eGFR (age 64, male, creatinine from sheet), and provide research-only structured observations.';
    ta.focus();
  }
}
function showToast(msg, tone='info'){
  const w = document.getElementById('toastWrap'); if(!w) return;
  const el = document.createElement('div'); el.className = 'toast ' + tone; el.textContent = msg;
  w.appendChild(el);
  setTimeout(()=>{el.style.opacity='0'; el.style.transition='opacity .25s'; setTimeout(()=>el.remove(), 260);}, 3600);
}
async function unloadLocalModel(){
  const r = await fetch('/api/model/stop', {method:'POST', headers: apiHeaders()});
  const d = await r.json();
  STATE.api_base = ''; STATE.model = '';
  updateModelPill(); refreshMonitor();
  if(document.getElementById('modalBg').classList.contains('open')) openModelModal(STATE.modalTab||'all');
  showToast(d.message || 'Model unloaded — GPU RAM reclaimed.', 'ok');
}

function esc(s){return String(s||'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function setHomeMode(isHome){
  const sh = document.getElementById('dropZone');
  if(sh) sh.classList.toggle('is-home', !!isHome);
  const h = document.getElementById('welcomeHero');
  if(h) h.style.display = isHome ? 'flex' : 'none';
}
function hideHero(){setHomeMode(false);}

function fileApiUrl(pathStr, download=false, preview=false){
  const p = String(pathStr || '').trim();
  if(!p) return '';
  if(/^https?:\/\/|^data:|^\/api\//i.test(p)) return p;
  let rel = p;
  if(STATE.cwd && p.startsWith(STATE.cwd + '/')) rel = p.slice(STATE.cwd.length + 1);
  return `/api/file?path=${encodeURIComponent(rel)}${download?'&download=1':''}${preview?'&preview=1':''}${TOKEN ? '&token='+encodeURIComponent(TOKEN) : ''}`;
}
function artifactKind(pathStr){
  const low = String(pathStr || '').toLowerCase().split('?')[0];
  if(/\.(png|jpe?g|webp|gif|svg|bmp)$/.test(low)) return 'image';
  if(/\.(mp4|mov|webm|mkv|m4v)$/.test(low)) return 'video';
  if(/\.(mp3|wav|m4a|ogg|flac|aac)$/.test(low)) return 'audio';
  if(/\.pdf$/.test(low)) return 'pdf';
  if(/\.(html|htm)$/.test(low)) return 'html';
  if(/\.(docx|pptx|xlsx|csv|json|md|txt)$/.test(low)) return 'doc';
  return 'file';
}
async function revealInFinder(pathStr){
  try{
    const r = await fetch('/api/file/reveal', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({path:pathStr})});
    const d = await r.json();
    showToast(d.ok ? `Opened in Finder: ${d.name || pathStr}` : (d.error || 'Could not reveal file'), d.ok?'ok':'err');
  }catch(e){showToast('Reveal error: '+e.message,'err');}
}
async function openFileNative(pathStr){
  try{
    const r = await fetch('/api/file/open', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({path:pathStr})});
    const d = await r.json();
    showToast(d.ok ? `Opened: ${d.name || pathStr}` : (d.error || 'Could not open file'), d.ok?'ok':'err');
  }catch(e){showToast('Open error: '+e.message,'err');}
}
function shareArtifact(pathStr){
  const fullUrl = location.origin + fileApiUrl(pathStr, false);
  navigator.clipboard.writeText(fullUrl).then(()=>showToast('Copied shareable link to clipboard!', 'ok')).catch(()=>showToast(pathStr, 'info'));
}
function openLightbox(pathStr, caption=''){
  const url = fileApiUrl(pathStr, false), dlUrl = fileApiUrl(pathStr, true), kind = artifactKind(pathStr);
  const body = document.getElementById('lightboxBody'), cap = document.getElementById('lightboxCap'), dl = document.getElementById('lightboxDl');
  if(!body) return;
  if(kind==='image') body.innerHTML = `<img src="${url}" alt="${esc(caption||pathStr)}"/>`;
  else if(kind==='video') body.innerHTML = `<video src="${url}" controls autoplay playsinline></video>`;
  else if(kind==='audio') body.innerHTML = `<div style="padding:36px 28px;min-width:420px;text-align:center"><div style="font-size:14px;color:#fff;margin-bottom:14px">🎵 ${esc(caption||pathStr)}</div><audio src="${url}" controls autoplay style="width:100%"></audio></div>`;
  else if(kind==='pdf') body.innerHTML = `<iframe src="${fileApiUrl(pathStr, false, true)}" style="width:82vw;height:76vh;border:none;background:#0b0d14"></iframe>`;
  else if(kind==='html') body.innerHTML = `<iframe src="${fileApiUrl(pathStr, false, true)}" sandbox="allow-scripts allow-same-origin" style="width:82vw;height:76vh;border:none;background:#0b0d14"></iframe>`;
  else body.innerHTML = `<div style="padding:32px;color:#cbd5e1;font:13px var(--mono)">${esc(pathStr)}</div>`;
  cap.textContent = caption || pathStr;
  dl.href = dlUrl;
  dl.setAttribute('download', String(pathStr).split('/').pop() || 'file');
  const footBtns = document.querySelector('#lightboxBg .cmc-btns');
  if(footBtns){
    const safeP = esc(pathStr).replace(/'/g, "\\'");
    footBtns.innerHTML = `<a href="${dlUrl}" download="${esc(String(pathStr).split('/').pop()||'file')}">⬇ Save</a>`+
      `<button onclick="revealInFinder('${safeP}')">📂 Finder</button>`+
      `<button onclick="openFileNative('${safeP}')">↗ Open</button>`+
      `<button onclick="shareArtifact('${safeP}')">🔗 Share</button>`+
      `<button onclick="closeLightbox()">Close (Esc)</button>`;
  }
  document.getElementById('lightboxBg').classList.add('open');
}
function closeLightbox(){
  const bg = document.getElementById('lightboxBg'); if(bg) bg.classList.remove('open');
  const body = document.getElementById('lightboxBody'); if(body) body.innerHTML = '';
}
function animateImagePrompt(pathStr){
  const ta = document.getElementById('prompt');
  if(!ta) return;
  ta.value = `Animate ${pathStr} into a realistic moving video using image-to-video (generate_media with kind="video" and source_image="${pathStr}"): smooth natural motion and subtle underwater/ambient movement.`;
  ta.focus();
  showToast('Ready — press Send (or tweak motion prompt) to animate via LTX-2.5 I2V!', 'info');
}
function renderInlineArtifactCard(pathStr, metaText='', isAuto=false){
  const url = fileApiUrl(pathStr, false, false), prevUrl = fileApiUrl(pathStr, false, true), dlUrl = fileApiUrl(pathStr, true, false), kind = artifactKind(pathStr);
  const fname = String(pathStr).split('/').pop() || pathStr;
  const safeP = esc(pathStr).replace(/'/g, "\\'"), safeM = esc(metaText || fname).replace(/'/g, "\\'");
  let previewHtmlBlock = '';
  if(kind==='image'){
    previewHtmlBlock = `<img src="${url}" alt="${esc(fname)}" loading="lazy" onclick="openLightbox('${safeP}','${safeM}')" title="Click to expand fullscreen"/>`;
  } else if(kind==='video'){
    previewHtmlBlock = `<video src="${url}" controls playsinline preload="metadata"></video>`;
  } else if(kind==='audio'){
    previewHtmlBlock = `<div style="padding:12px 14px 4px;display:flex;align-items:center;gap:8px;color:#e2e8f0;font:600 12.5px var(--font)"><span>🎵</span><span>${esc(fname)}</span></div><audio src="${url}" controls preload="metadata"></audio>`;
  } else if(kind==='pdf'){
    previewHtmlBlock = `<iframe src="${prevUrl}" style="width:100%;height:400px;border:none;background:#0b0d14;display:block"></iframe>`;
  } else if(kind==='html'){
    previewHtmlBlock = `<iframe src="${prevUrl}" sandbox="allow-scripts allow-same-origin" style="width:100%;height:360px;border:none;background:#0b0d14;display:block"></iframe>`;
  } else {
    previewHtmlBlock = `<div style="padding:14px 16px;display:flex;align-items:center;gap:10px;color:#e2e8f0;font:600 13px var(--font)"><span>📄</span><span>${esc(fname)}</span></div>`;
  }
  const expandLabel = kind==='image' ? '⛶ Zoom' : (kind==='video' ? '⛶ Fullscreen' : '⛶ Expand');
  const animBtn = kind==='image' ? `<button onclick="animateImagePrompt('${safeP}')" style="border-color:rgba(245,158,11,0.45);color:#fde68a">▶ Animate (I2V)</button>` : '';
  const autoAttr = isAuto ? ` data-auto-artifact="${esc(url)}"` : '';
  return `<div class="chat-media-card"${autoAttr}>${previewHtmlBlock}<div class="cmc-bar">`+
    `<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(metaText || fname)}</span>`+
    `<div class="cmc-btns">`+
    animBtn +
    `<button onclick="openLightbox('${safeP}','${safeM}')">${expandLabel}</button>`+
    `<a href="${dlUrl}" download="${esc(fname)}">⬇ Save</a>`+
    `<button onclick="revealInFinder('${safeP}')">📂 Finder</button>`+
    `<button onclick="openFileNative('${safeP}')">↗ Open</button>`+
    `<button onclick="shareArtifact('${safeP}')">🔗 Share</button>`+
    `</div></div></div>`;
}
(function setupAutoArtifactPruner(){
  const checked = new Map();
  function pruneCard(card){
    const u = card && card.getAttribute && card.getAttribute('data-auto-artifact');
    if(!u || card.dataset.prunedCheck) return;
    card.dataset.prunedCheck = '1';
    const check = checked.has(u) ? checked.get(u) : fetch(u, {method:'HEAD', headers:apiHeaders()}).then(r => r.ok).catch(() => true);
    checked.set(u, check);
    check.then(ok => {
      if(!ok){
        const grid = card.parentElement;
        card.remove();
        if(grid && grid.classList.contains('chat-media-grid') && !grid.children.length) grid.remove();
      }
    });
  }
  const obs = new MutationObserver(muts => {
    for(const m of muts){
      for(const n of m.addedNodes){
        if(n.nodeType !== 1) continue;
        if(n.matches && n.matches('[data-auto-artifact]')) pruneCard(n);
        if(n.querySelectorAll) n.querySelectorAll('[data-auto-artifact]').forEach(pruneCard);
      }
    }
  });
  window.addEventListener('DOMContentLoaded', () => {
    const box = document.getElementById('messages');
    if(box){
      obs.observe(box, {childList:true, subtree:true});
      box.querySelectorAll('[data-auto-artifact]').forEach(pruneCard);
    }
  });
})();
function extractArtifactPathsFromText(raw){
  const found = [];
  const seen = new Set();
  const re = /(?:\/[A-Za-z0-9._\-\/]+|\bmedia\/[A-Za-z0-9._\-\/]+|\b[A-Za-z0-9._\-]+\/[A-Za-z0-9._\-\/]+)\.(?:png|jpe?g|webp|gif|svg|mp4|mov|webm|mp3|wav|m4a|ogg|pdf|html|htm)\b/gi;
  let m;
  while((m = re.exec(String(raw || ''))) !== null){
    const p = m[0];
    if(seen.has(p)) continue;
    // Only auto-render paths inside workspace (relative or matching STATE.cwd)
    if(!p.startsWith('/') || (STATE.cwd && p.startsWith(STATE.cwd + '/'))){
      seen.add(p); found.push(p);
    }
  }
  return found;
}

function renderMarkdown(src){
  let text = String(src || '').replace(/\r\n/g, '\n');
  const codeBlocks = [];
  text = text.replace(/```([a-zA-Z0-9_-]*)[ \t]*\n([\s\S]*?)```/g, (_, lang, code) => {
    const id = codeBlocks.length; codeBlocks.push({lang:(lang||'text').toLowerCase(), code}); return `\u0000CODE${id}\u0000`;
  });
  const mdImages = [];
  text = text.replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, (_, alt, url) => {
    const id = mdImages.length; mdImages.push({alt, url}); return `\u0000IMG${id}\u0000`;
  });
  const mdLinks = [];
  text = text.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, label, url) => {
    const id = mdLinks.length; mdLinks.push({label, url}); return `\u0000LNK${id}\u0000`;
  });
  let html = esc(text);
  html = html.replace(/(^\|.+\|\n\|[-:| ]+\|\n(?:\|.+\|\n?)+)/gm, block => {
    const rows = block.trim().split('\n');
    const hdr = rows[0].slice(1,-1).split('|').map(c=>`<th>${c.trim()}</th>`).join('');
    const body = rows.slice(2).map(r=>'<tr>'+r.slice(1,-1).split('|').map(c=>`<td>${c.trim()}</td>`).join('')+'</tr>').join('');
    return `<table><thead><tr>${hdr}</tr></thead><tbody>${body}</tbody></table>`;
  });
  html = html.replace(/^##### (.+)$/gm,'<h5>$1</h5>').replace(/^#### (.+)$/gm,'<h4>$1</h4>')
             .replace(/^### (.+)$/gm,'<h3>$1</h3>').replace(/^## (.+)$/gm,'<h2>$1</h2>').replace(/^# (.+)$/gm,'<h1>$1</h1>')
             .replace(/^\s*(?:---|\*\*\*|___)\s*$/gm,'<hr>')
             .replace(/^&gt; (.+)$/gm,'<blockquote>$1</blockquote>')
             .replace(/\*\*\*(.+?)\*\*\*/g,'<b><i>$1</i></b>')
             .replace(/\*\*(.+?)\*\*/g,'<b>$1</b>')
             .replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s.,;:!?)]|$)/g,'$1<i>$2</i>')
             .replace(/~~(.+?)~~/g,'<s>$1</s>')
             .replace(/`([^`\n]+)`/g,'<code>$1</code>')
             .replace(/^[ \t]*[-*] (.+)$/gm,'<li data-u="1">$1</li>')
             .replace(/^[ \t]*\d+\. (.+)$/gm,'<li data-o="1">$1</li>');
  html = html.replace(/(<li data-u="1">[\s\S]*?<\/li>)/g,'<ul>$1</ul>').replace(/<\/ul>\s*<ul>/g,'');
  html = html.replace(/(<li data-o="1">[\s\S]*?<\/li>)/g,'<ol>$1</ol>').replace(/<\/ol>\s*<ol>/g,'');
  html = html.split(/\n{2,}/).map(p=>/^\s*<(h\d|ul|ol|hr|table|blockquote|\u0000CODE|\u0000IMG)/.test(p)?p:`<p>${p.replace(/\n/g,'<br>')}</p>`).join('');
  html = html.replace(/\u0000IMG(\d+)\u0000/g, (_, i) => {
    const im = mdImages[Number(i)];
    return `<div class="chat-media-grid">${renderInlineArtifactCard(im.url, im.alt || im.url)}</div>`;
  });
  html = html.replace(/\u0000LNK(\d+)\u0000/g, (_, i) => {
    const lk = mdLinks[Number(i)];
    const href = /^https?:\/\//i.test(lk.url) ? lk.url : fileApiUrl(lk.url, false);
    return `<a href="${esc(href)}" target="_blank" rel="noopener">${esc(lk.label)}</a>`;
  });
  html = html.replace(/\u0000CODE(\d+)\u0000/g, (_, i) => {
    const b = codeBlocks[Number(i)];
    const canPrev = ['html','htm','svg'].includes(b.lang) || /<!doctype html|<html|<svg/i.test(b.code);
    const enc = encodeURIComponent(b.code);
    return `<div class="code-wrap"><div class="code-hdr"><span>${esc(b.lang)}</span><div>` +
      (canPrev ? `<button onclick="previewHtml(decodeURIComponent('${enc}'))">Preview</button>` : '') +
      `<button onclick="navigator.clipboard.writeText(decodeURIComponent('${enc}'));showToast('Copied code','ok')">Copy</button></div></div><pre>${esc(b.code)}</pre></div>`;
  });
  // Auto-render any generated/referenced workspace media or document paths inline as rich ChatGPT-style cards!
  if(!mdImages.length){
    const autoPaths = extractArtifactPathsFromText(src);
    if(autoPaths.length){
      html += `<div class="chat-media-grid">${autoPaths.slice(0,4).map(p=>renderInlineArtifactCard(p, '', true)).join('')}</div>`;
    }
  }
  return html;
}

function setNavActive(id){document.querySelectorAll('.nav-btn').forEach(b=>b.classList.toggle('active', b.id===id));}
function focusChat(){closeDrawer(); setNavActive('nav-chat'); document.getElementById('prompt').focus();}
function closeDrawer(){
  const dr=document.getElementById('drawer'), sh=document.getElementById('dropZone');
  dr.classList.add('hidden'); dr.classList.remove('wide');
  if(sh) sh.classList.remove('split-open');
  activePanel=''; setNavActive('nav-chat');
  const msgBox = document.getElementById('messages');
  if(STATE.history.length === 0 && (!msgBox || !msgBox.children.length)){
    setHomeMode(true);
  }
}
function togglePreviewPanel(){
  if(activePanel==='preview'){closeDrawer();}
  else{
    openPanel('preview','Live Preview');
    const fr = document.getElementById('htmlPreview');
    if(fr && !fr.getAttribute('src') && !fr.getAttribute('srcdoc')){
      loadPreviewUrl(CURRENT_PREVIEW_URL || '/preview/index.html', 'Live Preview');
    }
  }
}
function openPanel(tab, title){
  activePanel = tab;
  const dr = document.getElementById('drawer'), sh = document.getElementById('dropZone');
  dr.classList.remove('hidden');
  const isPrev = tab === 'preview';
  dr.classList.toggle('wide', isPrev);
  if(sh) sh.classList.toggle('split-open', isPrev);
  if(isPrev) setHomeMode(false);
  document.getElementById('drawerTitle').textContent = title || tab;
  for(const t of ['preview','media','remote','connect','harness','files']){
    const el = document.getElementById('drawer-'+t); if(el) el.style.display = t===tab ? 'flex' : 'none';
  }
  setNavActive('nav-'+tab);
  if(isPrev){refreshPreviewServerStatus();}
  if(tab==='connect'){loadConnectors(); loadVoiceConfigUI(); loadPluginsUI(); loadWpStatusUI();}
  if(tab==='remote'){loadRemotePresets(); loadConnectors();}
  if(tab==='harness') loadHarness();
  if(tab==='files') loadFiles();
  if(tab==='media'){loadMediaGallery(); updateMediaRouteBadge(); loadMediaModelOptions();}
}
function toggleDrawer(tab){openPanel(tab, tab);}
function setRightPaneMode(pm, btn){
  document.querySelectorAll('#prevModeSeg button').forEach(b=>b.classList.toggle('active', b===btn || b.dataset.pm===pm));
  const st = document.getElementById('prevStage'), cv = document.getElementById('codeViewPane');
  const s3d = document.getElementById('studio3dPane'), dapp = document.getElementById('dockedAppPane');
  const smap = document.getElementById('sysmapPane');
  if(st) st.style.display = (pm === 'preview') ? 'flex' : 'none';
  if(cv) cv.classList.toggle('open', pm === 'code');
  if(s3d) s3d.classList.toggle('open', pm === 'studio3d');
  if(dapp) dapp.classList.toggle('open', pm === 'mcpapp');
  if(smap) smap.classList.toggle('open', pm === 'sysmap');
  if(pm === 'code') loadCodeViewFiles();
  if(pm === 'sysmap') loadSystemMapUI();
  if(pm === 'studio3d'){ loadStudio3DStatus(); refreshBlenderLive(false); startBlenderAutoSyncTimer(); }
  else { stopBlenderAutoSyncTimer(); }
}
function openStudio3D(dockTab){
  openPanel('preview', 'Live 3D & Blender Studio');
  setRightPaneMode('studio3d');
  if(dockTab) switchS3dDockTab(dockTab);
}
let S3D_LAST_SEQ = 0, S3D_PICKED_NAME = '', S3D_AUTO_SYNC = false, S3D_TIMER = null, S3D_BUSY = false, S3D_GLB_ACTIVE = false;
let DOCKED_APP_SERVER = '', DOCKED_APP_URI = '';
function startBlenderAutoSyncTimer(){
  stopBlenderAutoSyncTimer();
  if(!S3D_AUTO_SYNC) return;
  S3D_TIMER = setInterval(() => {
    if(document.hidden || S3D_GLB_ACTIVE) return;
    const pane = document.getElementById('studio3dPane');
    if(pane && pane.classList.contains('open') && S3D_AUTO_SYNC && !S3D_BUSY){
      refreshBlenderLive(false, true);
    }
  }, 3200);
}
function stopBlenderAutoSyncTimer(){ if(S3D_TIMER){ clearInterval(S3D_TIMER); S3D_TIMER = null; } }
function toggleBlenderAutoSync(){
  S3D_AUTO_SYNC = !S3D_AUTO_SYNC;
  const b = document.getElementById('s3dAutoBtn');
  if(b){ b.classList.toggle('on', S3D_AUTO_SYNC); b.textContent = S3D_AUTO_SYNC ? '● Auto Poll' : '○ Auto Poll'; }
  if(S3D_AUTO_SYNC) startBlenderAutoSyncTimer(); else stopBlenderAutoSyncTimer();
}
function switchS3dDockTab(tab, btn){
  document.querySelectorAll('.s3d-dock-tab').forEach(b => b.classList.toggle('active', b===btn || b.dataset.dt===tab));
  ['outliner','i23d','models'].forEach(k => {
    const el = document.getElementById('s3dDock' + (k==='i23d'?'I23d':(k==='models'?'Models':'Outliner')));
    if(el) el.style.display = (k === tab) ? 'flex' : 'none';
  });
  if(tab === 'i23d' || tab === 'models') loadStudio3DStatus();
}
function applyBlenderLiveFrame(d){
  if(!d) return;
  const st = document.getElementById('s3dStatus'), stTxt = document.getElementById('s3dStatusTxt');
  const lb = document.getElementById('s3dLaunchBtn');
  if(d.connected){
    st?.classList.add('live');
    const objN = (d.object_count || 0) || (Array.isArray(d.objects) ? d.objects.length : 0);
    if(stTxt && (objN || !stTxt.textContent.includes('objs'))){
      stTxt.textContent = objN ? `Blender 5.3 Live :9876 · ${objN} objs` : 'Blender 5.3 Live :9876';
    }
    if(lb) lb.style.display = 'none';
  } else {
    st?.classList.remove('live');
    if(stTxt) stTxt.textContent = 'Blender Offline (:9876)';
    if(lb) lb.style.display = 'inline-flex';
  }
  if(d.image_data_url){
    const img = document.getElementById('s3dViewportImg'), emp = document.getElementById('s3dEmptyState');
    if(img){ img.src = d.image_data_url; img.style.display = 'block'; }
    if(emp) emp.style.display = 'none';
    if(d.seq) S3D_LAST_SEQ = Number(d.seq);
    const tag = document.getElementById('s3dLiveTag');
    if(tag) tag.textContent = `● BLENDER LIVE · ${d.scene || 'Scene'} · ${d.tool ? 'UPDATED BY ' + d.tool.toUpperCase() : 'CLICK OBJECT TO PICK'}`;
  }
  if(Array.isArray(d.objects)){
    const box = document.getElementById('s3dSceneObjects');
    if(box){
      box.innerHTML = d.objects.length ? d.objects.map(o => `<button class="s3d-chip" onclick="frameBlenderScene(${esc(JSON.stringify(o.name))})" title="${esc(o.detail||o.kind)}"><span>${o.kind==='light'?'💡':(o.kind==='camera'?'📷':'🧊')}</span><b>${esc(o.name)}</b><span style="color:var(--dim)">${esc(o.kind)}</span></button>`).join('') : '<span style="color:var(--dim);font-size:11.5px">Scene has no visible objects.</span>';
    }
  }
}
async function loadStudio3DStatus(){
  try{
    const r = await fetch('/api/3d/status', {headers:apiHeaders()});
    const d = await r.json();
    if(!d.ok) return;
    const st = document.getElementById('s3dStatus'), stTxt = document.getElementById('s3dStatusTxt'), lb = document.getElementById('s3dLaunchBtn');
    if(d.blender && d.blender.connected){
      st?.classList.add('live');
      if(stTxt && stTxt.textContent.includes('Probing')) stTxt.textContent = 'Blender 5.3 Live :9876';
      if(lb) lb.style.display = 'none';
    } else {
      st?.classList.remove('live');
      if(stTxt) stTxt.textContent = 'Blender Offline (:9876)';
      if(lb) lb.style.display = 'inline-flex';
    }
    const fitEl = document.getElementById('s3dHwFitNote');
    if(fitEl && d.local_3d) fitEl.textContent = `⚡ ${d.local_3d.summary} · Recommended: ${(d.recommended_backend||'modal').toUpperCase()}`;
    const pg = document.getElementById('s3dProvidersGrid');
    if(pg && Array.isArray(d.providers)){
      pg.innerHTML = d.providers.map(p => `<div class="s3d-prov ${p.ready?'ready':''}"><b>${esc(p.name)}</b><div style="color:${p.ready?'#6ee7b7':'#fbbf24'};font:600 10px var(--mono)">${p.ready?'● READY':'○ ' + esc(p.status)} · ${esc(p.cost)}</div><div style="color:var(--dim);font-size:10.5px;margin-top:2px">${esc((p.models||[]).join(', '))}</div></div>`).join('');
    }
    const imgSel = document.getElementById('s3dImgSel');
    if(imgSel){
      const imgs = d.workspace_images || [];
      const cur = imgSel.value;
      imgSel.innerHTML = imgs.length ? imgs.map(i => `<option value="${esc(i.path)}">${esc(i.path)} (${i.size_kb} KB)</option>`).join('') : '<option value="">No workspace images found</option>';
      if(cur && imgs.some(i => i.path === cur)) imgSel.value = cur;
    }
    const glbBox = document.getElementById('s3dGlbList');
    if(glbBox){
      const mods = d.workspace_models || [];
      glbBox.innerHTML = mods.length ? mods.map(m => `<div class="s3d-chip"><span>🧊 ${esc(m.path)} (${m.size_kb} KB)</span><button class="s3d-btn on" style="padding:1px 6px;font-size:10px" onclick="openGlb60fps(${esc(JSON.stringify(m.path))})">🌀 60fps</button><button class="s3d-btn teal" style="padding:1px 6px;font-size:10px" onclick="importGlbToBlenderUI(${esc(JSON.stringify(m.path))})">→ Blender</button></div>`).join('') : '<span style="color:var(--dim);font-size:11.5px">No .glb/.blend files in workspace yet.</span>';
    }
  }catch(_){}
}
async function launchBlenderUI(){
  showToast('Launching Blender 5.3 & connecting MCP (:9876)...', 'info');
  const r = await fetch('/api/3d/blender/launch', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:'{}'});
  const d = await r.json();
  if(d.ok){ showToast('✓ Blender connected live on :9876!', 'ok'); await loadStudio3DStatus(); await refreshBlenderLive(true); }
  else showToast(d.error || 'Could not connect to Blender', 'err');
}
async function refreshBlenderLive(forceToast=false, silent=false){
  if(S3D_BUSY) return;
  S3D_BUSY = true;
  try{
    const r = await fetch('/api/3d/blender/capture', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({max_size:1100, include_scene:!silent})});
    const d = await r.json();
    applyBlenderLiveFrame(d);
    if(forceToast && d.ok) showToast('Captured live Blender viewport', 'ok');
  }catch(_){}
  finally{ S3D_BUSY = false; }
}
async function orbitBlender(yaw, pitch, zoom, panX=0, panY=0, fast=false){
  if(S3D_GLB_ACTIVE){
    GLB_VIEW.yaw += (yaw||0) * Math.PI / 180;
    GLB_VIEW.pitch = Math.max(-1.45, Math.min(1.45, GLB_VIEW.pitch + (pitch||0) * Math.PI / 180));
    GLB_VIEW.dist = Math.max(0.6, Math.min(35, GLB_VIEW.dist * (zoom||1)));
    renderGlbFrame();
    return;
  }
  S3D_BUSY = true;
  try{
    const r = await fetch('/api/3d/blender/control', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({action:'orbit', yaw_deg:yaw, pitch_deg:pitch, zoom_factor:zoom, pan_x:panX, pan_y:panY, fast})});
    const d = await r.json();
    if(d.ok) applyBlenderLiveFrame(d); else if(!fast) showToast(d.error || 'Orbit failed', 'err');
  }finally{ S3D_BUSY = false; }
}
// ─── Interactive Mouse Drag-to-Orbit / Shift-Pan / Wheel-Zoom on Live Blender Canvas ───
(function setupLiveBlenderPointerControls(){
  window.addEventListener('DOMContentLoaded', () => {
    const img = document.getElementById('s3dViewportImg');
    const hud = document.getElementById('s3dDragHud');
    if(!img) return;
    let dragging = false, moved = false, startX = 0, startY = 0, pendDx = 0, pendDy = 0, totalYaw = 0, totalPitch = 0, shiftPan = false, inflight = false, wheelTimer = null, pendWheel = 1.0;
    const flushDrag = async (isFinal) => {
      if(inflight && !isFinal) return;
      const dx = pendDx, dy = pendDy;
      pendDx = 0; pendDy = 0;
      if(!isFinal && Math.abs(dx) < 3 && Math.abs(dy) < 3) return;
      inflight = true;
      try{
        const yaw = shiftPan ? 0 : (-dx * 0.42);
        const pitch = shiftPan ? 0 : (dy * 0.34);
        const panX = shiftPan ? (-dx * 0.0022) : 0;
        const panY = shiftPan ? (dy * 0.0022) : 0;
        await orbitBlender(yaw, pitch, 1.0, panX, panY, !isFinal);
      }finally{
        inflight = false;
        if(dragging && (Math.abs(pendDx) >= 3 || Math.abs(pendDy) >= 3)) flushDrag(false);
      }
    };
    img.addEventListener('pointerdown', (ev) => {
      if(ev.button !== 0 && ev.button !== 1) return;
      dragging = true; moved = false;
      startX = ev.clientX; startY = ev.clientY;
      pendDx = 0; pendDy = 0; totalYaw = 0; totalPitch = 0;
      shiftPan = ev.shiftKey || ev.button === 1;
      img.classList.add('dragging');
      try{ img.setPointerCapture(ev.pointerId); }catch(_){}
      ev.preventDefault();
    });
    img.addEventListener('pointermove', (ev) => {
      if(!dragging) return;
      const dx = ev.clientX - startX, dy = ev.clientY - startY;
      startX = ev.clientX; startY = ev.clientY;
      if(Math.abs(dx) > 1 || Math.abs(dy) > 1) moved = true;
      pendDx += dx; pendDy += dy;
      totalYaw += -dx * 0.42; totalPitch += dy * 0.34;
      if(hud){ hud.classList.add('show'); hud.textContent = shiftPan ? '✥ Panning Blender...' : `↻ Orbit ${Math.round(totalYaw)}° · ${Math.round(totalPitch)}°`; }
      flushDrag(false);
    });
    const endDrag = async (ev) => {
      if(!dragging) return;
      dragging = false;
      img.classList.remove('dragging');
      if(hud) hud.classList.remove('show');
      if(!moved){
        onBlenderCanvasClick(ev);
      } else {
        // Wait briefly if a fast drag frame is in flight, then snap final crisp HQ frame
        for(let i=0;i<15 && inflight;i++) await new Promise(r=>setTimeout(r,40));
        await flushDrag(true);
      }
    };
    img.addEventListener('pointerup', endDrag);
    img.addEventListener('pointercancel', endDrag);
    img.addEventListener('wheel', (ev) => {
      ev.preventDefault();
      pendWheel *= (ev.deltaY > 0 ? 1.12 : 0.89);
      if(hud){ hud.classList.add('show'); hud.textContent = ev.deltaY > 0 ? '🔍 Zoom Out' : '🔍 Zoom In'; }
      clearTimeout(wheelTimer);
      wheelTimer = setTimeout(async () => {
        const z = Math.max(0.55, Math.min(1.85, pendWheel));
        pendWheel = 1.0;
        await orbitBlender(0, 0, z, 0, 0, false);
        if(hud) hud.classList.remove('show');
      }, 95);
    }, {passive:false});
  });
})();

// ─── Zero-Dependency 60 FPS Offline WebGL2 .GLB Interactive 3D Turntable ───
const GLB_VIEW = { gl:null, prog:null, meshes:[], yaw:0.45, pitch:0.28, dist:5.5, target:[0,1.2,0], radius:2.0, raf:0 };
async function toggle60fpsGlbMode(){
  const btn = document.getElementById('s3dGlbModeBtn');
  const cvs = document.getElementById('s3dGlbCanvas');
  const img = document.getElementById('s3dViewportImg');
  const emp = document.getElementById('s3dEmptyState');
  const tag = document.getElementById('s3dLiveTag');
  if(S3D_GLB_ACTIVE){
    S3D_GLB_ACTIVE = false;
    cvs?.classList.remove('open');
    if(img && img.src) img.style.display = 'block';
    if(btn){ btn.classList.remove('on'); btn.textContent = '🌀 60fps 3D'; }
    if(tag) tag.textContent = 'BLENDER 5.3 LIVE · DRAG TO ORBIT · SCROLL TO ZOOM · CLICK TO PICK';
    return;
  }
  showToast('Syncing live Blender scene to 60 FPS WebGL2 turntable...', 'info');
  const ex = await fetch('/api/3d/blender/export', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({out_path:'media/models/_live_turntable.glb'})}).then(r=>r.json()).catch(()=>({ok:false}));
  if(ex.ok && ex.path){
    await openGlb60fps(ex.path);
  } else {
    // Fallback to any existing workspace .glb
    const st = await fetch('/api/3d/status', {headers:apiHeaders()}).then(r=>r.json()).catch(()=>({}));
    const firstGlb = (st.workspace_models||[]).find(m => m.ext === 'glb');
    if(firstGlb) await openGlb60fps(firstGlb.path);
    else showToast(ex.error || 'No live Blender scene or .glb model found', 'err');
  }
}
async function openGlb60fps(relPath){
  const cvs = document.getElementById('s3dGlbCanvas');
  const img = document.getElementById('s3dViewportImg');
  const emp = document.getElementById('s3dEmptyState');
  const btn = document.getElementById('s3dGlbModeBtn');
  const tag = document.getElementById('s3dLiveTag');
  if(!cvs) return;
  try{
    const resp = await fetch(fileApiUrl(relPath, false, false), {headers:apiHeaders()});
    if(!resp.ok) throw new Error('Could not load ' + relPath);
    const buf = await resp.arrayBuffer();
    const parsed = parseGlbMeshes(buf);
    if(!parsed.meshes.length) throw new Error('No triangles found in ' + relPath);
    initGlbWebGL(cvs, parsed);
    S3D_GLB_ACTIVE = true;
    if(img) img.style.display = 'none';
    if(emp) emp.style.display = 'none';
    cvs.classList.add('open');
    if(btn){ btn.classList.add('on'); btn.textContent = '🧊 Back to Blender'; }
    if(tag) tag.textContent = `● 60 FPS WEBGL2 LIVE · ${relPath.split('/').pop()} · DRAG TO ROTATE · SCROLL ZOOM`;
    renderGlbFrame();
  }catch(e){ showToast('60fps 3D error: ' + e.message, 'err'); }
}
function parseGlbMeshes(buf){
  const dv = new DataView(buf);
  if(dv.getUint32(0, true) !== 0x46546C67) throw new Error('Invalid GLB header');
  const jLen = dv.getUint32(12, true);
  const gltf = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 20, jLen)));
  const binOff = 20 + jLen + 8;
  const bin = new Uint8Array(buf, binOff);
  const accData = (idx) => {
    const a = gltf.accessors[idx], bv = gltf.bufferViews[a.bufferView];
    const off = (bv.byteOffset||0) + (a.byteOffset||0);
    const comps = {SCALAR:1,VEC2:2,VEC3:3,VEC4:4,MAT4:16}[a.type] || 1;
    const n = a.count * comps;
    if(a.componentType===5126) return new Float32Array(bin.buffer, bin.byteOffset+off, n);
    if(a.componentType===5125) return new Uint32Array(bin.buffer, bin.byteOffset+off, n);
    if(a.componentType===5123) return new Uint16Array(bin.buffer, bin.byteOffset+off, n);
    return new Uint8Array(bin.buffer, bin.byteOffset+off, n);
  };
  const m4Mul = (a,b) => { const o=new Float32Array(16); for(let c=0;c<4;c++) for(let r=0;r<4;r++) o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3]; return o; };
  const nodeMat = (nd) => {
    if(nd.matrix) return new Float32Array(nd.matrix);
    const t=nd.translation||[0,0,0], q=nd.rotation||[0,0,0,1], s=nd.scale||[1,1,1];
    const [x,y,z,w]=q, x2=x+x, y2=y+y, z2=z+z, xx=x*x2, xy=x*y2, xz=x*z2, yy=y*y2, yz=y*z2, zz=z*z2, wx=w*x2, wy=w*y2, wz=w*z2;
    return new Float32Array([(1-(yy+zz))*s[0],(xy+wz)*s[0],(xz-wy)*s[0],0,(xy-wz)*s[1],(1-(xx+zz))*s[1],(yz+wx)*s[1],0,(xz+wy)*s[2],(yz-wx)*s[2],(1-(xx+yy))*s[2],0,t[0],t[1],t[2],1]);
  };
  const meshes = [], min=[1e9,1e9,1e9], max=[-1e9,-1e9,-1e9];
  const visit = (ni, parentM) => {
    const nd = (gltf.nodes||[])[ni]; if(!nd) return;
    const wm = m4Mul(parentM, nodeMat(nd));
    if(nd.mesh !== undefined){
      const m = gltf.meshes[nd.mesh];
      for(const pr of (m.primitives||[])){
        if(pr.attributes.POSITION === undefined) continue;
        const pos = accData(pr.attributes.POSITION);
        const norm = pr.attributes.NORMAL !== undefined ? accData(pr.attributes.NORMAL) : null;
        const idx = pr.indices !== undefined ? accData(pr.indices) : null;
        const vCount = pos.length / 3;
        const wp = new Float32Array(pos.length);
        const wn = new Float32Array(pos.length);
        for(let i=0;i<vCount;i++){
          const px=pos[i*3], py=pos[i*3+1], pz=pos[i*3+2];
          const vx=wm[0]*px+wm[4]*py+wm[8]*pz+wm[12], vy=wm[1]*px+wm[5]*py+wm[9]*pz+wm[13], vz=wm[2]*px+wm[6]*py+wm[10]*pz+wm[14];
          wp[i*3]=vx; wp[i*3+1]=vy; wp[i*3+2]=vz;
          if(vx<min[0])min[0]=vx; if(vy<min[1])min[1]=vy; if(vz<min[2])min[2]=vz;
          if(vx>max[0])max[0]=vx; if(vy>max[1])max[1]=vy; if(vz>max[2])max[2]=vz;
          if(norm){
            const nx=norm[i*3], ny=norm[i*3+1], nz=norm[i*3+2];
            const rx=wm[0]*nx+wm[4]*ny+wm[8]*nz, ry=wm[1]*nx+wm[5]*ny+wm[9]*nz, rz=wm[2]*nx+wm[6]*ny+wm[10]*nz;
            const l=Math.hypot(rx,ry,rz)||1; wn[i*3]=rx/l; wn[i*3+1]=ry/l; wn[i*3+2]=rz/l;
          } else { wn[i*3]=0; wn[i*3+1]=1; wn[i*3+2]=0; }
        }
        const mat = pr.material !== undefined ? (gltf.materials||[])[pr.material] : null;
        const pbr = (mat && mat.pbrMetallicRoughness) || {};
        const col = pbr.baseColorFactor || [0.55,0.85,1.0,1.0];
        const em = (mat && mat.emissiveFactor) || [0,0,0];
        meshes.push({pos:wp, norm:wn, idx, color:[col[0],col[1],col[2]], emissive:[em[0],em[1],em[2]]});
      }
    }
    for(const ch of (nd.children||[])) visit(ch, wm);
  };
  const sc = (gltf.scenes||[])[gltf.scene||0];
  const I = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
  for(const rn of ((sc && sc.nodes) || [])) visit(rn, I);
  const center = [(min[0]+max[0])/2, (min[1]+max[1])/2, (min[2]+max[2])/2];
  const radius = Math.max(0.5, Math.hypot(max[0]-min[0], max[1]-min[1], max[2]-min[2]) * 0.5);
  return {meshes, center, radius};
}
function initGlbWebGL(cvs, parsed){
  const gl = cvs.getContext('webgl2', {antialias:true, alpha:false}) || cvs.getContext('webgl', {antialias:true});
  if(!gl) throw new Error('WebGL unavailable');
  GLB_VIEW.gl = gl;
  if(!GLB_VIEW.prog){
    const vs = `attribute vec3 aPos; attribute vec3 aNorm; uniform mat4 uMVP; varying vec3 vN; void main(){ vN = normalize(aNorm); gl_Position = uMVP * vec4(aPos, 1.0); }`;
    const fs = `precision mediump float; varying vec3 vN; uniform vec3 uCol; uniform vec3 uEm; uniform vec3 uEye;
      void main(){
        vec3 n = normalize(vN);
        vec3 l1 = normalize(vec3(-0.6, 0.8, 0.7));
        vec3 l2 = normalize(vec3(0.7, 0.4, -0.5));
        float d1 = max(dot(n, l1), 0.0) * 0.78 + max(dot(-n, l1), 0.0) * 0.28;
        float d2 = max(dot(n, l2), 0.0) * 0.42;
        float rim = pow(1.0 - abs(dot(n, normalize(uEye))), 2.2) * 0.55;
        vec3 c = uCol * (0.24 + d1 + d2) + uEm * 0.85 + vec3(0.14, 0.72, 1.0) * rim;
        gl_FragColor = vec4(c / (c + vec3(0.65)), 1.0);
      }`;
    const comp = (t, s) => { const sh=gl.createShader(t); gl.shaderSource(sh,s); gl.compileShader(sh); return sh; };
    const p = gl.createProgram();
    gl.attachShader(p, comp(gl.VERTEX_SHADER, vs)); gl.attachShader(p, comp(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p); GLB_VIEW.prog = p;
    // Interactive 60fps drag + scroll + double-click reset
    let dr=false, lx=0, ly=0, shPan=false;
    cvs.addEventListener('pointerdown', (e)=>{ dr=true; lx=e.clientX; ly=e.clientY; shPan=e.shiftKey||e.button===1; cvs.classList.add('dragging'); try{cvs.setPointerCapture(e.pointerId);}catch(_){} });
    cvs.addEventListener('pointermove', (e)=>{
      if(!dr) return;
      const dx=e.clientX-lx, dy=e.clientY-ly; lx=e.clientX; ly=e.clientY;
      if(shPan){ GLB_VIEW.target[0] -= dx*0.004*GLB_VIEW.dist; GLB_VIEW.target[1] += dy*0.004*GLB_VIEW.dist; }
      else { GLB_VIEW.yaw -= dx*0.009; GLB_VIEW.pitch = Math.max(-1.45, Math.min(1.45, GLB_VIEW.pitch + dy*0.009)); }
      renderGlbFrame();
    });
    const endD = ()=>{ dr=false; cvs.classList.remove('dragging'); };
    cvs.addEventListener('pointerup', endD); cvs.addEventListener('pointercancel', endD);
    cvs.addEventListener('wheel', (e)=>{ e.preventDefault(); GLB_VIEW.dist = Math.max(0.5, Math.min(40, GLB_VIEW.dist * (e.deltaY>0?1.08:0.92))); renderGlbFrame(); }, {passive:false});
    cvs.addEventListener('dblclick', ()=>{ GLB_VIEW.yaw=0.45; GLB_VIEW.pitch=0.25; GLB_VIEW.dist=GLB_VIEW.radius*2.6; renderGlbFrame(); });
  }
  GLB_VIEW.meshes = parsed.meshes.map(m => {
    const pb=gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER,pb); gl.bufferData(gl.ARRAY_BUFFER,m.pos,gl.STATIC_DRAW);
    const nb=gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER,nb); gl.bufferData(gl.ARRAY_BUFFER,m.norm,gl.STATIC_DRAW);
    let ib=null, itype=0, count=m.pos.length/3;
    if(m.idx){
      ib=gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ib);
      const is32 = m.idx instanceof Uint32Array;
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, m.idx, gl.STATIC_DRAW);
      itype = is32 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT; count = m.idx.length;
    }
    return {pb, nb, ib, itype, count, color:m.color, emissive:m.emissive};
  });
  GLB_VIEW.target = parsed.center.slice();
  GLB_VIEW.radius = parsed.radius;
  GLB_VIEW.dist = parsed.radius * 2.55;
  GLB_VIEW.yaw = 0.45; GLB_VIEW.pitch = 0.22;
}
function renderGlbFrame(){
  const gl = GLB_VIEW.gl, cvs = document.getElementById('s3dGlbCanvas');
  if(!gl || !cvs || !S3D_GLB_ACTIVE) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.max(200, Math.round(cvs.clientWidth * dpr)), h = Math.max(160, Math.round(cvs.clientHeight * dpr));
  if(cvs.width !== w || cvs.height !== h){ cvs.width = w; cvs.height = h; }
  gl.viewport(0, 0, w, h);
  gl.clearColor(0.031, 0.043, 0.078, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);
  gl.useProgram(GLB_VIEW.prog);
  const [tx,ty,tz] = GLB_VIEW.target;
  const ex = tx + GLB_VIEW.dist * Math.cos(GLB_VIEW.pitch) * Math.sin(GLB_VIEW.yaw);
  const ey = ty + GLB_VIEW.dist * Math.sin(GLB_VIEW.pitch);
  const ez = tz + GLB_VIEW.dist * Math.cos(GLB_VIEW.pitch) * Math.cos(GLB_VIEW.yaw);
  // LookAt + Perspective
  const fz = [ex-tx, ey-ty, ez-tz], fl = Math.hypot(...fz)||1; fz[0]/=fl; fz[1]/=fl; fz[2]/=fl;
  const rx = [fz[2], 0, -fz[0]], rl = Math.hypot(...rx)||1; rx[0]/=rl; rx[2]/=rl;
  const uy = [fz[1]*rx[2]-fz[2]*rx[1], fz[2]*rx[0]-fz[0]*rx[2], fz[0]*rx[1]-fz[1]*rx[0]];
  const view = [rx[0],uy[0],fz[0],0, rx[1],uy[1],fz[1],0, rx[2],uy[2],fz[2],0, -(rx[0]*ex+rx[1]*ey+rx[2]*ez), -(uy[0]*ex+uy[1]*ey+uy[2]*ez), -(fz[0]*ex+fz[1]*ey+fz[2]*ez), 1];
  const f = 1 / Math.tan(Math.PI / 7.2), asp = w / Math.max(1, h), n = 0.05, fa = 250;
  const proj = [f/asp,0,0,0, 0,f,0,0, 0,0,(fa+n)/(n-fa),-1, 0,0,(2*fa*n)/(n-fa),0];
  const mvp = new Float32Array(16);
  for(let c=0;c<4;c++) for(let r=0;r<4;r++) mvp[c*4+r]=proj[r]*view[c*4]+proj[4+r]*view[c*4+1]+proj[8+r]*view[c*4+2]+proj[12+r]*view[c*4+3];
  gl.uniformMatrix4fv(gl.getUniformLocation(GLB_VIEW.prog,'uMVP'), false, mvp);
  gl.uniform3f(gl.getUniformLocation(GLB_VIEW.prog,'uEye'), ex-tx, ey-ty, ez-tz);
  const aPos = gl.getAttribLocation(GLB_VIEW.prog,'aPos'), aNorm = gl.getAttribLocation(GLB_VIEW.prog,'aNorm');
  const uCol = gl.getUniformLocation(GLB_VIEW.prog,'uCol'), uEm = gl.getUniformLocation(GLB_VIEW.prog,'uEm');
  for(const m of GLB_VIEW.meshes){
    gl.bindBuffer(gl.ARRAY_BUFFER, m.pb); gl.enableVertexAttribArray(aPos); gl.vertexAttribPointer(aPos,3,gl.FLOAT,false,0,0);
    gl.bindBuffer(gl.ARRAY_BUFFER, m.nb); gl.enableVertexAttribArray(aNorm); gl.vertexAttribPointer(aNorm,3,gl.FLOAT,false,0,0);
    gl.uniform3fv(uCol, m.color); gl.uniform3fv(uEm, m.emissive);
    if(m.ib){ gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.ib); gl.drawElements(gl.TRIANGLES, m.count, m.itype, 0); }
    else gl.drawArrays(gl.TRIANGLES, 0, m.count);
  }
}
async function setBlenderShading(sh, btn){
  document.querySelectorAll('#studio3dPane .s3d-seg button').forEach(b => b.classList.toggle('active', b===btn || b.dataset.sh===sh));
  S3D_BUSY = true;
  try{
    const r = await fetch('/api/3d/blender/control', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({action:'shading', shading:sh})});
    const d = await r.json();
    if(d.ok) applyBlenderLiveFrame(d); else showToast(d.error || 'Shading switch failed', 'err');
  }finally{ S3D_BUSY = false; }
}
async function frameBlenderScene(targetName=''){
  S3D_BUSY = true;
  try{
    const r = await fetch('/api/3d/blender/control', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({action:'frame', target_name:targetName})});
    const d = await r.json();
    if(d.ok) applyBlenderLiveFrame(d);
  }finally{ S3D_BUSY = false; }
}
async function onBlenderCanvasClick(ev){
  const img = ev.currentTarget;
  if(!img || !S3D_LAST_SEQ) return;
  const rect = img.getBoundingClientRect();
  const x = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
  const y = Math.max(0, Math.min(1, (ev.clientY - rect.top) / Math.max(1, rect.height)));
  const r = await fetch('/api/3d/blender/pick', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({seq:S3D_LAST_SEQ, x, y})});
  const d = await r.json();
  const pill = document.getElementById('s3dPickPill'), txt = document.getElementById('s3dPickTxt');
  if(d.ok && d.output){
    const nameMatch = String(d.output).match(/^([^\n|]+)/);
    S3D_PICKED_NAME = (nameMatch ? nameMatch[1] : d.output).trim();
    if(txt) txt.textContent = `🎯 Picked: ${S3D_PICKED_NAME}`;
    pill?.classList.add('show');
  }
}
function askAgentAboutPickedObj(){
  const ta = document.getElementById('prompt');
  if(!ta) return;
  ta.value = `In live Blender, enhance the selected 3D object "${S3D_PICKED_NAME}" with glowing bioluminescent materials and studio rim lighting.`;
  ta.focus();
}
async function importGlbToBlenderUI(rel){
  showToast(`Importing ${rel} into live Blender...`, 'info');
  const r = await fetch('/api/3d/blender/import', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({path:rel})});
  const d = await r.json();
  if(d.ok){ applyBlenderLiveFrame(d); showToast(`✓ Imported ${rel} into Blender!`, 'ok'); }
  else showToast(d.error || 'Import failed', 'err');
}
async function exportBlenderGlbUI(){
  showToast('Exporting live Blender scene to media/models/blender_scene.glb...', 'info');
  const r = await fetch('/api/3d/blender/export', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({out_path:'media/models/blender_scene.glb'})});
  const d = await r.json();
  if(d.ok){ showToast(`✓ Exported ${d.path} (${d.size_kb} KB)`, 'ok'); loadStudio3DStatus(); }
  else showToast(d.error || 'Export failed', 'err');
}
async function runImageTo3DUI(dryRun=false){
  const imgPath = document.getElementById('s3dImgSel')?.value || '';
  const model = document.getElementById('s3dModelSel')?.value || 'triposg';
  const backend = document.getElementById('s3dBackendSel')?.value || 'auto';
  const outEl = document.getElementById('s3dI23dResult');
  if(!imgPath){ showToast('Pick a workspace image first', 'err'); return; }
  if(outEl){ outEl.style.display = 'block'; outEl.textContent = `Routing ${imgPath} -> ${model} (${backend})...`; }
  const r = await fetch('/api/3d/image_to_3d', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({image_path:imgPath, model, backend, import_to_blender:true, dry_run:dryRun})});
  const d = await r.json();
  if(outEl) outEl.textContent = d.ok ? (d.note || d.output || JSON.stringify(d, null, 2)) : `Error: ${d.error}`;
  if(d.ok){ showToast(`✓ Image-to-3D ready (${d.backend} · ${d.model})`, 'ok'); loadStudio3DStatus(); }
  else showToast(d.error || 'Image-to-3D failed', 'err');
}
async function openDockedMcpApp(serverId, uri, title, initialPayload){
  DOCKED_APP_SERVER = serverId;
  DOCKED_APP_URI = uri;
  openPanel('preview', title || serverId);
  const tabBtn = document.getElementById('dockedAppTabBtn');
  if(tabBtn){ tabBtn.style.display = 'inline-block'; tabBtn.textContent = `⚡ ${title ? title.split(' ')[0] : 'Live App'}`; }
  setRightPaneMode('mcpapp');
  document.getElementById('dockedAppTitle').textContent = title || serverId;
  document.getElementById('dockedAppMeta').textContent = `${serverId} · ${uri}`;
  const frame = document.getElementById('dockedMcpAppFrame');
  if(!frame) return;
  frame.srcdoc = '<!doctype html><html><body style="background:#0b0d14;color:#94a3b8;font:13px system-ui;padding:24px">Connecting to Live MCP App...</body></html>';
  try{
    if(serverId === 'localkoder-models' || serverId === 'blender'){
      await fetch('/api/mcp/connector', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({id:serverId})});
    }
    const r = await fetch('/api/mcp/resource', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({server:serverId, uri})});
    const d = await r.json();
    if(d.ok && d.text){
      frame.srcdoc = d.text;
      if(initialPayload){
        frame.onload = () => { try{ frame.contentWindow.postMessage({jsonrpc:'2.0', method:'ui/notifications/tool-result', params:{structuredContent:initialPayload}}, '*'); }catch(_){} };
      }
    } else {
      frame.srcdoc = `<!doctype html><html><body style="background:#0b0d14;color:#fca5a5;font:13px monospace;padding:24px">Could not load MCP App: ${esc(d.error||'unknown error')}</body></html>`;
    }
  }catch(e){
    frame.srcdoc = `<!doctype html><html><body style="background:#0b0d14;color:#fca5a5;font:13px monospace;padding:24px">Error: ${esc(e.message)}</body></html>`;
  }
}
let CURRENT_CODE_RAW = '';
function fileBadgeIcon(p){
  const low = String(p||'').toLowerCase();
  if(/\.html?$/.test(low)) return '🌐';
  if(/\.(js|mjs|ts|tsx|jsx)$/.test(low)) return '⚡';
  if(/\.css$/.test(low)) return '🎨';
  if(/\.py$/.test(low)) return '🐍';
  if(/\.json$/.test(low)) return '📦';
  if(/\.(mp4|mov|webm)$/.test(low)) return '🎬';
  if(/\.(png|jpe?g|webp|svg|gif)$/.test(low)) return '🖼';
  if(/\.(wav|mp3|ogg)$/.test(low)) return '🎵';
  return '📄';
}
function highlightCodeVSCode(raw, ext){
  const e = String(ext||'').toLowerCase();
  const isHtml = e==='html' || e==='htm' || e==='svg' || e==='xml';
  const isCss = e==='css';
  const isJson = e==='json';
  const kwRe = /^(const|let|var|function|return|if|else|for|while|switch|case|break|continue|async|await|try|catch|finally|new|class|extends|import|export|from|default|true|false|null|undefined|typeof|def|elif|pass|with|as|in|not|and|or|yield|lambda|None|True|False)$/;
  const lines = String(raw||'').replace(/\r\n/g,'\n').split('\n');
  const hlLine = (ln) => {
    let s = esc(ln);
    if(isHtml){
      if(/^\s*&lt;!--/.test(s)) return `<span class="tok-com">${s}</span>`;
      s = s.replace(/(&lt;!--[\s\S]*?--&gt;)/g, '<span class="tok-com">$1</span>');
      s = s.replace(/(&lt;\/?)([a-zA-Z][a-zA-Z0-9:-]*)([^&]*?)(&gt;)/g, (m, open, tag, rest, close) => {
        const r2 = rest.replace(/([a-zA-Z_:@-]+)(=)(&quot;[^&]*?&quot;|&#39;[^&]*?&#39;)/g, '<span class="tok-attr">$1</span>$2<span class="tok-str">$3</span>');
        return `<span class="tok-punc">${open}</span><span class="tok-tag">${tag}</span>${r2}<span class="tok-punc">${close}</span>`;
      });
      if(!s.includes('tok-tag') && /^\s*(--?[a-zA-Z-]+)\s*:/.test(s)){
        s = s.replace(/^(\s*)(--?[a-zA-Z-]+)(\s*:\s*)(.+?)(;?)$/, '$1<span class="tok-attr">$2</span>$3<span class="tok-str">$4</span>$5');
      }
      return s;
    }
    if(isCss){
      if(/^\s*\/\*/.test(s)) return `<span class="tok-com">${s}</span>`;
      s = s.replace(/(\/\*.*?\*\/)/g, '<span class="tok-com">$1</span>');
      s = s.replace(/^(\s*)(--?[a-zA-Z-]+)(\s*:\s*)(.+?)(;?)$/, '$1<span class="tok-attr">$2</span>$3<span class="tok-str">$4</span>$5');
      s = s.replace(/^(\s*)([.#@][a-zA-Z0-9_:\-,\s().*]+)(\s*\{)/, '$1<span class="tok-fn">$2</span>$3');
      return s;
    }
    // JS / TS / Python / JSON token pass
    const out = [];
    const rx = /(\/\/.*$|\/\*.*?\*\/|#.*$|&quot;(?:\\.|[^&])*?&quot;|'(?:\\.|[^'])*'|`(?:\\.|[^`])*`|\b\d+(?:\.\d+)?\b|\b[A-Za-z_$][A-Za-z0-9_$]*\b)/g;
    let last = 0, m;
    while((m = rx.exec(s)) !== null){
      if(m.index > last) out.push(s.slice(last, m.index));
      const tk = m[0];
      if(tk.startsWith('//') || tk.startsWith('/*') || (e==='py' && tk.startsWith('#'))){
        out.push(`<span class="tok-com">${tk}</span>`);
      } else if(tk.startsWith('&quot;') || tk.startsWith("'") || tk.startsWith('`')){
        const cls = (isJson && s.slice(rx.lastIndex).trimStart().startsWith(':')) ? 'tok-attr' : 'tok-str';
        out.push(`<span class="${cls}">${tk}</span>`);
      } else if(/^\d/.test(tk)){
        out.push(`<span class="tok-num">${tk}</span>`);
      } else if(kwRe.test(tk)){
        out.push(`<span class="tok-kw">${tk}</span>`);
      } else if(s[rx.lastIndex] === '('){
        out.push(`<span class="tok-fn">${tk}</span>`);
      } else {
        out.push(tk);
      }
      last = rx.lastIndex;
    }
    if(last < s.length) out.push(s.slice(last));
    return out.join('');
  };
  return lines.map((ln, idx) => `<div class="cv-line"><span class="cv-ln">${idx+1}</span><span class="cv-code">${hlLine(ln) || ' '}</span></div>`).join('');
}
function copyCurrentCodeFile(){
  if(!CURRENT_CODE_RAW) return;
  navigator.clipboard.writeText(CURRENT_CODE_RAW).then(()=>showToast('Copied file code to clipboard!', 'ok')).catch(()=>{});
}
async function loadCodeViewFiles(selectRel=''){
  const tree = document.getElementById('cvTree'); if(!tree) return;
  try{
    const r = await fetch('/api/files', {headers:apiHeaders()});
    const d = await r.json();
    const files = (d.files||[]).filter(f=>!f.is_dir && !/^\.localkoder\/|swap_telemetry\.json$|demo_video\//.test(f.path));
    tree.innerHTML = files.map(f=>`<div class="cv-file" data-p="${esc(f.path)}" onclick="openCodeViewFile('${esc(f.path)}',this)"><span>${fileBadgeIcon(f.path)}</span><span>${esc(f.path)}</span></div>`).join('') || '<div style="padding:8px;color:var(--dim);font-size:11.5px">No files yet</div>';
    const target = selectRel || (files.find(f=>/index\.html$/i.test(f.path)) || files[0] || {}).path;
    if(target){
      const row = tree.querySelector(`[data-p="${CSS.escape(target)}"]`);
      openCodeViewFile(target, row);
    }
  }catch(_){}
}
async function openCodeViewFile(rel, rowEl){
  document.querySelectorAll('#cvTree .cv-file').forEach(x=>x.classList.toggle('active', x===rowEl));
  const ed = document.getElementById('cvEditor'); if(!ed) return;
  const fpEl = document.getElementById('cvFilePath'), lbEl = document.getElementById('cvLangBadge'), lcEl = document.getElementById('cvLineCount');
  const ext = (String(rel||'').split('.').pop() || 'txt').toLowerCase();
  if(fpEl) fpEl.textContent = rel;
  if(lbEl) lbEl.textContent = ext.toUpperCase();
  if(/\.(png|jpe?g|webp|gif|mp4|mov|webm|wav|mp3|pdf)$/i.test(rel)){
    CURRENT_CODE_RAW = '';
    if(lcEl) lcEl.textContent = 'media';
    ed.innerHTML = `<div style="padding:20px;display:flex;flex-direction:column;gap:12px;align-items:flex-start"><div style="color:var(--dim)">Binary media asset: <b style="color:#fff">${esc(rel)}</b></div>${renderInlineArtifactCard(rel)}</div>`;
    return;
  }
  ed.innerHTML = '<div style="padding:16px;color:var(--dim)">Loading ' + esc(rel) + '...</div>';
  try{
    const r = await fetch(fileApiUrl(rel, false), {headers:apiHeaders()});
    const txt = await r.text();
    CURRENT_CODE_RAW = txt;
    const lineCnt = txt.split('\n').length;
    if(lcEl) lcEl.textContent = `${lineCnt} lines`;
    ed.innerHTML = highlightCodeVSCode(txt, ext);
  }catch(e){ed.innerHTML = '<div style="padding:16px;color:var(--red)">Error loading file: ' + esc(e.message) + '</div>';}
}
function shortPipeLabel(id, fallback){
  const map = {
    'klein-4b':'Klein 4B',
    'klein-9b':'Klein 9B',
    'ltx-2.5-22b':'LTX-2.5',
    'sa3-sm-music':'SA3 Music',
    'acestep-1.5-turbo':'ACE-Step',
    'sa3-medium':'SA3 Med',
    'sa3-sm-sfx':'SA3 SFX',
    'remote':'Remote GPU',
  };
  return map[id] || (id ? String(id).slice(0,14) : fallback);
}
function openPipelinePicker(selectId, ev){
  if(ev) ev.stopPropagation();
  const pop = document.getElementById('ctrlPopover');
  if(pop) pop.classList.add('open');
  const sel = document.getElementById(selectId);
  if(sel) setTimeout(()=>sel.focus(), 40);
}
function setPipelineStage(stageKey, stateCls='active'){
  const ids = ['llm','img','vid','aud'];
  if(stateCls === 'reset'){
    ids.forEach(k => {
      const el = document.getElementById('ps-'+k);
      if(el){ el.classList.remove('active','done'); if(k==='llm') el.classList.add('active'); }
    });
    return;
  }
  ids.forEach(k => {
    const el = document.getElementById('ps-'+k);
    if(!el) return;
    if(k === stageKey){
      el.classList.remove('active','done');
      el.classList.add(stateCls);
    } else if(stateCls === 'active' && el.classList.contains('active')){
      el.classList.remove('active');
      el.classList.add('done');
    }
  });
}
async function savePipelineModel(taskKey, modelId){
  const models = {[taskKey]: modelId};
  if(taskKey === 'video_i2v') models.video = modelId;
  updateCtrlSummary();
  try{
    const r = await fetch('/api/media/policy', {
      method:'POST',
      headers:apiHeaders({'Content-Type':'application/json'}),
      body:JSON.stringify({models}),
    });
    const d = await r.json();
    if(d.ok) showToast(`Pipeline ${taskKey.replace('_',' ')} → ${shortPipeLabel(modelId, modelId)}`, 'ok');
  }catch(_){}
}
function updateCtrlSummary(){
  const imgV = document.getElementById('pipeImgSel')?.value || 'klein-4b';
  const vidV = document.getElementById('pipeVidSel')?.value || 'ltx-2.5-22b';
  const audV = document.getElementById('pipeAudSel')?.value || 'sa3-sm-music';
  const m = document.getElementById('mediaOrchSel')?.value || 'ask';
  const mLbl = {ask:'Ask', yolo:'YOLO', auto_smart:'Smart', local_swap:'Swap', remote_first:'Remote'}[m] || m;
  const imgS = shortPipeLabel(imgV, 'Klein 4B');
  const vidS = shortPipeLabel(vidV, 'LTX-2.5');
  const audS = shortPipeLabel(audV, 'SA3 Music');
  const el = document.getElementById('ctrlSummaryLbl');
  if(el) el.textContent = `${imgS} · ${vidS} · ${mLbl}`;
  const iEl = document.getElementById('psImgLbl'); if(iEl) iEl.textContent = imgS;
  const vEl = document.getElementById('psVidLbl'); if(vEl) vEl.textContent = vidS;
  const aEl = document.getElementById('psAudLbl'); if(aEl) aEl.textContent = audS;
}
document.addEventListener('click', e => {
  const pop = document.getElementById('ctrlPopover'), btn = document.getElementById('ctrlPopBtn');
  if(pop && pop.classList.contains('open') && !pop.contains(e.target) && (!btn || !btn.contains(e.target)) && !e.target.closest('.pipe-step')){
    pop.classList.remove('open');
  }
});

function setMode(m){
  STATE.mode = m;
  document.querySelectorAll('#modeSeg button').forEach(b=>b.classList.toggle('active', b.dataset.mode===m));
  document.getElementById('medDisclaimer').style.display = m==='medical' ? 'block' : 'none';
  renderInspirations();
}
function quickStart(mode, promptTxt){setMode(mode); const ta=document.getElementById('prompt'); ta.value=promptTxt; ta.focus();}
function fillDemoMedia(kind, text){document.getElementById('mKind').value=kind; document.getElementById('mSrcRow').style.display='none'; document.getElementById('mPrompt').value=text;}

let CURRENT_PREVIEW_URL = '/preview/index.html';
function withTokenParam(u){
  if(!STATE.token || !u || !u.startsWith('/')) return u;
  return u + (u.includes('?') ? '&' : '?') + 'token=' + encodeURIComponent(STATE.token);
}
function setPreviewViewport(vp, btn){
  const st = document.getElementById('prevStage'); if(!st) return;
  st.classList.remove('tablet','mobile');
  if(vp==='tablet') st.classList.add('tablet');
  else if(vp==='mobile') st.classList.add('mobile');
  document.querySelectorAll('#prevVpBtns button').forEach(b=>b.classList.toggle('active', b===btn));
}
function loadPreviewUrl(rawUrl, title=''){
  const u = String(rawUrl || '/preview/index.html').trim();
  CURRENT_PREVIEW_URL = u;
  openPanel('preview', title || 'Live Preview');
  setRightPaneMode('preview');
  const inp = document.getElementById('prevUrlInput'); if(inp) inp.value = u;
  document.getElementById('previewTitle').textContent = title || (`Live Preview · ${u}`);
  const fr = document.getElementById('htmlPreview');
  const st = document.getElementById('prevStage');
  if(st) st.style.display = 'flex';
  fr.style.display = 'block';
  fr.removeAttribute('srcdoc');
  const bust = (u.includes('?') ? '&' : '?') + '_t=' + Date.now();
  fr.src = withTokenParam(u) + (u.startsWith('/') ? bust : '');
  document.getElementById('mediaPreviewBox').innerHTML = '';
}
function reloadLivePreview(){
  const inp = document.getElementById('prevUrlInput');
  loadPreviewUrl((inp && inp.value.trim()) || CURRENT_PREVIEW_URL);
}
function openPreviewNewTab(){
  const inp = document.getElementById('prevUrlInput');
  const u = (inp && inp.value.trim()) || CURRENT_PREVIEW_URL;
  window.open(withTokenParam(u), '_blank', 'noopener');
}
async function refreshPreviewServerStatus(){
  try{
    const r = await fetch('/api/preview/server', {headers:apiHeaders()});
    const d = await r.json();
    const sb = document.getElementById('prevSrvStopBtn');
    if(sb) sb.style.display = d.running ? 'inline-block' : 'none';
  }catch(_){}
}
async function launchWordPressPreviewUI(){
  const btn = document.getElementById('wpLaunchBtn');
  if(btn) btn.textContent = '🌐 Booting...';
  showToast('Booting local WordPress Playground (zero MySQL/Docker)...', 'info');
  try{
    const r = await fetch('/api/preview/server', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({action:'start_wp', theme_dir:'wp-theme', theme_slug:'aqualuxe'})});
    const d = await r.json();
    if(d.ok && d.url){
      loadPreviewUrl(d.url, 'Live WordPress Playground');
      refreshPreviewServerStatus();
      showToast(d.note || ('WordPress live at ' + d.url), 'ok');
    } else {
      showToast(d.error || 'WordPress Playground failed to start', 'err');
    }
  }catch(e){showToast('WordPress launch error: '+e.message, 'err');}
  finally{if(btn) btn.textContent = '🌐 WP';}
}
async function stopPreviewServerUI(){
  await fetch('/api/preview/server', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({action:'stop'})});
  refreshPreviewServerStatus();
  showToast('Stopped local preview server', 'info');
}
function previewHtml(code, title='Live HTML Preview'){
  openPanel('preview', title);
  document.getElementById('previewTitle').textContent = title;
  const st = document.getElementById('prevStage'); if(st) st.style.display = 'flex';
  const fr = document.getElementById('htmlPreview');
  fr.style.display = 'block';
  fr.removeAttribute('src');
  fr.srcdoc = code;
  document.getElementById('mediaPreviewBox').innerHTML = '';
}
function previewWorkspaceArtifact(rel){
  const kind = artifactKind(rel);
  if(kind==='html'){
    const cleanRel = String(rel||'').replace(/^\/+/,'');
    loadPreviewUrl('/preview/' + cleanRel.split('/').map(encodeURIComponent).join('/'), rel);
    return;
  }
  openPanel('preview', rel);
  document.getElementById('previewTitle').textContent = rel;
  const st = document.getElementById('prevStage'); if(st) st.style.display = 'none';
  document.getElementById('mediaPreviewBox').innerHTML = renderInlineArtifactCard(rel);
}
function clearPreview(){const fr=document.getElementById('htmlPreview'); fr.src='about:blank'; fr.removeAttribute('srcdoc'); document.getElementById('mediaPreviewBox').innerHTML='';}

async function loadRemotePresets(){
  const r = await fetch('/api/remote/presets', {headers: apiHeaders()});
  const d = await r.json();
  STATE.remotePresets = d.presets || [];
  STATE.stack = d.stack || {};
  if(d.limits){document.getElementById('capUsd').value=d.limits.max_usd||1.0; document.getElementById('capTime').value=d.limits.max_budget||'1h';}
  populateRemotePresets();
  const sLines = ['llm','image','video','audio'].map(m=>{const s=STATE.stack[m]; return s&&s.url ? `● ${m}: ${s.backend} (${s.model||''})` : `○ ${m}: local / not connected`;});
  document.getElementById('stackRemoteList').innerHTML = sLines.join('<br>');
}
function populateRemotePresets(){
  const mod = document.getElementById('remMod').value;
  const items = STATE.remotePresets.filter(p=>p.modality===mod);
  document.getElementById('remPreset').innerHTML = items.map(p=>`<option value="${esc(p.alias)}">${esc(p.name)} (${p.min_vram_gb}G+ · ${esc(p.recommended_provider)})</option>`).join('');
  updateGuardCalc();
}
function updateGuardCalc(){
  const prov = document.getElementById('remProv').value, t = document.getElementById('remTime').value, usd = parseFloat(document.getElementById('remUsd').value||'1.0');
  const box = document.getElementById('remGuardBox');
  if(prov==='modal'){box.textContent = `Modal Serverless ($30/mo Free Credits) · Pay per second only (60s auto-scale-to-zero)`;}
  else{
    const alias = document.getElementById('remPreset').value;
    const item = STATE.remotePresets.find(x=>x.alias===alias) || {min_vram_gb:24};
    const rate = item.min_vram_gb >= 32 ? 0.79 : 0.28;
    const minsT = t.endsWith('m') ? parseInt(t) : parseFloat(t)*60;
    const minsU = Math.max(5, Math.floor((usd / rate) * 60));
    const eff = Math.min(minsT, minsU);
    box.textContent = `RunPod ~$${rate.toFixed(2)}/hr · Hard Auto-Kill in ${eff}m · Est max $${((eff/60)*rate).toFixed(2)} (${minsU<minsT?'money cap':'time cap'})`;
  }
}
async function launchRemoteUI(dryRun){
  const modality=document.getElementById('remMod').value, preset=document.getElementById('remPreset').value, provider=document.getElementById('remProv').value;
  const budget=document.getElementById('remTime').value, max_usd=parseFloat(document.getElementById('remUsd').value||'1.0');
  const out = document.getElementById('remOut'); out.style.display='block'; out.textContent = dryRun ? 'Generating deploy script...' : `Launching on ${provider}...`;
  const r = await fetch('/api/remote/launch', {method:'POST', headers: apiHeaders({'Content-Type':'application/json'}), body: JSON.stringify({modality, preset, provider, budget, max_usd, dry_run:dryRun})});
  const d = await r.json();
  out.textContent = d.code_preview || d.startup_cmd || JSON.stringify(d, null, 2);
  if(d.ok && d.api_base && modality==='llm'){STATE.model=d.model||preset; STATE.api_base=d.api_base; updateModelPill();}
  loadRemotePresets();
}
function updateMediaRouteBadge(){
  const t = document.getElementById('mTarget').value;
  document.getElementById('mediaRouteBadge').textContent = t==='remote' ? 'Remote GPU' : (t==='local' ? 'Local Mac' : 'Auto Local→Remote');
}

async function loadConnectors(){
  const [cr, mc] = await Promise.all([fetch('/api/connectors',{headers:apiHeaders()}).then(r=>r.json()), fetch('/api/mcp',{headers:apiHeaders()}).then(r=>r.json())]);
  const creds = cr.credentials || {};
  document.getElementById('keyPills').innerHTML = Object.entries(creds).map(([k,v])=>`<span class="badge ${v?'green':'dim'}">${v?'●':'○'} ${esc(k)}</span>`).join('');
  document.getElementById('podCount').textContent = `Pods: ${(cr.active_runpod_pods||[]).length}`;
  if(cr.limits){document.getElementById('capUsd').value=cr.limits.max_usd; document.getElementById('capTime').value=cr.limits.max_budget;}
  const cList = document.getElementById('customCloudList');
  if(cList){
    const cms = cr.custom_models || [];
    cList.innerHTML = cms.map(m=>`<div class="file-row"><span><b>${esc(m.name)}</b> <span class="m-chip">${esc(m.modality)}</span> <code>${esc(m.model)}</code></span><button class="pill" onclick="deleteCustomCloudModelUI('${esc(m.id)}')">✕</button></div>`).join('') || 'No custom cloud models added yet.';
  }
  const srvs = mc.servers || {};
  document.getElementById('mcpList').innerHTML = Object.entries(srvs).map(([n,cfg])=>`<div class="file-row"><span><b>${esc(n)}</b> (${esc(cfg.command||'')})</span><button class="pill" onclick="removeMcp('${esc(n)}')">✕</button></div>`).join('') || 'No MCP servers configured.';
}
function fillCloudModelPreset(p){
  const map = {
    mistral: ['llm','Mistral Devstral Cloud','devstral-medium-latest','https://api.mistral.ai/v1'],
    groq: ['llm','Groq Llama 3.3 70B','llama-3.3-70b-versatile','https://api.groq.com/openai/v1'],
    deepseek: ['llm','DeepSeek Reasoner','deepseek-reasoner','https://api.deepseek.com/v1'],
    xai: ['llm','xAI Grok 3','grok-3','https://api.x.ai/v1'],
    openrouter: ['llm','OpenRouter Claude Sonnet 4','anthropic/claude-sonnet-4','https://openrouter.ai/api/v1'],
    openai: ['llm','OpenAI GPT-5','gpt-5','https://api.openai.com/v1'],
    kokoro: ['tts','Local Kokoro TTS','kokoro','http://127.0.0.1:8880/v1/audio/speech'],
    voxtral: ['stt','Local Voxtral Realtime STT','voxtral-mini-4b-realtime','http://127.0.0.1:8000/v1/audio/transcriptions'],
  };
  const row = map[p]; if(!row) return;
  document.getElementById('cmMod').value = row[0];
  document.getElementById('cmName').value = row[1];
  document.getElementById('cmModel').value = row[2];
  document.getElementById('cmBase').value = row[3];
}
async function saveCustomCloudModelUI(){
  const modality = document.getElementById('cmMod').value;
  const name = document.getElementById('cmName').value.trim();
  const model = document.getElementById('cmModel').value.trim();
  const api_base = document.getElementById('cmBase').value.trim();
  const api_key = document.getElementById('cmKey').value.trim();
  const provider = document.getElementById('cmPreset').value || 'custom';
  if(!model || !api_base){showToast('Enter both Model ID and Base URL', 'err'); return;}
  const r = await fetch('/api/cloud/models', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({name, provider, model, api_base, modality, api_key})});
  const d = await r.json();
  if(d.ok){
    document.getElementById('cmKey').value = '';
    if(modality==='tts' || modality==='stt'){
      const vcBody = modality==='tts' ? {tts_engine:'custom', tts_url:api_base, tts_model:model} : {stt_engine:'custom', stt_url:api_base, stt_model:model};
      await fetch('/api/voice/config', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify(vcBody)});
    }
    showToast(`Added ${name||model} (${modality})`, 'ok');
    loadConnectors(); loadVoiceConfigUI();
  } else showToast(d.error||'Failed to add model', 'err');
}
async function deleteCustomCloudModelUI(id){
  await fetch('/api/cloud/models', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({delete_id:id})});
  loadConnectors();
}
async function loadPluginsUI(){
  const box = document.getElementById('pluginStatusList'); if(!box) return;
  try{
    const r = await fetch('/api/plugins', {headers:apiHeaders()});
    const d = await r.json();
    const tgts = d.targets || {};
    const keys = [['antigravity','antigravity'],['claude_desktop','claude-desktop'],['claude_cli','claude'],['codex','codex']];
    box.innerHTML = keys.map(([k,arg])=>{
      const t = tgts[k] || {};
      return `<div class="file-row"><span><span class="badge ${t.installed?'green':'dim'}">${t.installed?'● Installed':'○ Ready'}</span> <b>${esc(t.label||k)}</b></span><button class="pill" onclick="installPluginUI('${arg}')">${t.installed?'Update':'Install'}</button></div>`;
    }).join('');
  }catch(_){}
}
async function installPluginUI(target){
  const r = await fetch('/api/plugins/install', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({target})});
  const d = await r.json();
  if(d.ok){showToast(`Installed plugin for ${target} (${(d.installed||[]).length} target(s))`, 'ok'); loadPluginsUI();}
  else showToast(d.error||'Plugin install failed', 'err');
}
async function loadWpStatusUI(){
  try{
    const r = await fetch('/api/wordpress/status', {headers:apiHeaders()});
    const d = await r.json();
    const b = document.getElementById('wpConnBadge');
    if(b){b.className = 'badge ' + (d.configured ? 'green' : 'dim'); b.textContent = d.configured ? ('● ' + d.site_url.replace(/^https?:\/\//,'')) : 'Not connected';}
    if(d.site_url && document.getElementById('wpSiteUrl')) document.getElementById('wpSiteUrl').value = d.site_url;
    if(d.username && document.getElementById('wpUser')) document.getElementById('wpUser').value = d.username;
  }catch(_){}
}
async function connectWordPressUI(){
  const site_url = (document.getElementById('wpSiteUrl')?.value || '').trim();
  const username = (document.getElementById('wpUser')?.value || '').trim();
  const app_password = (document.getElementById('wpPass')?.value || '').trim();
  if(!site_url){showToast('Enter your WordPress Site URL', 'err'); return;}
  const r = await fetch('/api/wordpress/connect', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({site_url, username, app_password})});
  const d = await r.json();
  if(d.ok){
    document.getElementById('wpPass').value = '';
    showToast(d.note || d.warning || ('Connected to ' + d.site_url), 'ok');
    loadWpStatusUI();
    loadPreviewUrl(d.site_url, 'Live WordPress Site');
  } else {
    showToast(d.error || 'Could not connect to WordPress REST API', 'err');
  }
}

let SPEECH_REC = null, SPEECH_LIVE = false, ACTIVE_TTS_AUDIO = null;
let FLOW_ACTIVE = false, FLOW_CTX = null, FLOW_STREAM = null, FLOW_PROC = null, FLOW_ANALYSER = null, FLOW_RAF = 0;
let FLOW_SAMPLES = [], FLOW_SR = 16000, FLOW_PREFIX = '', FLOW_PARTIAL_TIMER = null, FLOW_BUSY = false;
let FLOW_HAD_SPEECH = false, FLOW_LAST_VOICE_T = 0, FLOW_START_T = 0, FLOW_MAX_DB = -96;
let SELECTED_MIC_ID = localStorage.getItem('lk_mic_id') || '';

async function refreshMicDevices(requestPerm=false){
  const sel = document.getElementById('micDeviceSel'); if(!sel || !navigator.mediaDevices) return;
  try{
    if(requestPerm){
      const tmp = await navigator.mediaDevices.getUserMedia({audio:true});
      tmp.getTracks().forEach(t=>t.stop());
    }
    const devs = (await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==='audioinput');
    if(!devs.length){sel.innerHTML='<option value="">No microphone found</option>'; return;}
    const virtualRe = /blackhole|zoom|obs|loopback|soundflower|vb-cable|teams|virtual|ndi|iphone/i;
    const hwRe = /macbook|built-in|airpods|microphone|usb|shure|rode|blue|yeti|headset|jabra/i;
    if(!SELECTED_MIC_ID || !devs.some(d=>d.deviceId===SELECTED_MIC_ID)){
      const best = devs.find(d=>d.label && hwRe.test(d.label) && !virtualRe.test(d.label))
        || devs.find(d=>d.label && !virtualRe.test(d.label) && d.deviceId!=='default')
        || devs[0];
      SELECTED_MIC_ID = best ? best.deviceId : '';
    }
    sel.innerHTML = devs.map((d,i)=>{
      const lbl = d.label || (`Microphone ${i+1}`);
      const warn = virtualRe.test(lbl) ? ' (virtual?)' : '';
      return `<option value="${esc(d.deviceId)}" ${d.deviceId===SELECTED_MIC_ID?'selected':''}>🎤 ${esc(lbl)}${warn}</option>`;
    }).join('');
  }catch(_){
    sel.innerHTML = '<option value="">🎤 Default Microphone (grant access)</option>';
  }
}
function onMicDeviceChange(){
  const sel = document.getElementById('micDeviceSel');
  if(!sel) return;
  SELECTED_MIC_ID = sel.value;
  try{localStorage.setItem('lk_mic_id', SELECTED_MIC_ID);}catch(_){}
  if(FLOW_ACTIVE){stopWisprFlow(false).then(()=>startWisprFlow());}
}
function encodeWav16k(floatChunks, inRate){
  let totalLen = 0; for(const c of floatChunks) totalLen += c.length;
  if(!totalLen) return null;
  const merged = new Float32Array(totalLen);
  let off = 0; for(const c of floatChunks){merged.set(c, off); off += c.length;}
  const ratio = inRate / 16000;
  const outLen = Math.max(1, Math.floor(totalLen / ratio));
  const buf = new ArrayBuffer(44 + outLen * 2);
  const view = new DataView(buf);
  const ws = (p, s) => {for(let i=0;i<s.length;i++) view.setUint8(p+i, s.charCodeAt(i));};
  ws(0,'RIFF'); view.setUint32(4, 36 + outLen*2, true); ws(8,'WAVE');
  ws(12,'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, 16000, true); view.setUint32(28, 32000, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  ws(36,'data'); view.setUint32(40, outLen*2, true);
  for(let i=0;i<outLen;i++){
    const idx = i * ratio, i0 = Math.floor(idx), i1 = Math.min(totalLen-1, i0+1), frac = idx - i0;
    const s = Math.max(-1, Math.min(1, merged[i0]*(1-frac) + merged[i1]*frac));
    view.setInt16(44 + i*2, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }
  const bytes = new Uint8Array(buf);
  let bin = '';
  for(let i=0;i<bytes.length;i+=8192){bin += String.fromCharCode.apply(null, bytes.subarray(i, i+8192));}
  return btoa(bin);
}
function updateVoiceMeterBars(rmsDb, peakDb){
  const bars = document.querySelectorAll('#voiceMeter i');
  const dbEl = document.getElementById('voiceDb');
  if(dbEl) dbEl.textContent = (peakDb > -90) ? `${Math.round(peakDb)} dB` : 'silent';
  const norm = Math.max(0, Math.min(1, (rmsDb + 58) / 42));
  bars.forEach((b, i)=>{
    const wave = Math.sin((performance.now()/95) + i*0.7) * 0.25 + 0.75;
    const h = Math.max(3, Math.round(3 + norm * wave * 16));
    b.style.height = h + 'px';
    b.style.background = norm > 0.65 ? '#f59e0b' : (norm > 0.12 ? '#38bdf8' : '#334155');
  });
}
async function onVoiceBarEngineChange(eng){
  const vs = document.getElementById('vSttEng'); if(vs) vs.value = eng;
  await fetch('/api/voice/config', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({stt_engine:eng})});
  if(eng.startsWith('mlx:')){
    const preset = eng.split(':')[1];
    setVoiceDot('live', `Warming ${preset} on Apple Silicon MLX (first run downloads ~0.7G)...`);
    const r = await fetch('/api/voice/mlx/control', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({action:'start', preset})});
    const d = await r.json();
    const ub = document.getElementById('mlxUnloadBtn'); if(ub) ub.style.display = d.running ? 'inline-block' : 'none';
    if(d.ready) setVoiceDot('', `⚡ ${preset} hot & ready (${d.load_s||0}s) — click ✦ Live Flow or hold ⌥Space`);
    else if(d.ok) setVoiceDot('live', `Loading ${preset} in background...`);
    else showToast(d.error || 'Could not start MLX STT worker', 'err');
  } else {
    setVoiceDot('', `STT switched to ${eng}`);
  }
}
async function unloadMlxSttUI(){
  await fetch('/api/voice/mlx/control', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({action:'stop'})});
  const ub = document.getElementById('mlxUnloadBtn'); if(ub) ub.style.display = 'none';
  setVoiceDot('', 'Unloaded hot MLX STT model (RAM reclaimed)');
  showToast('MLX STT model unloaded', 'ok');
}
async function loadVoiceConfigUI(){
  try{
    const r = await fetch('/api/voice/config', {headers:apiHeaders()});
    const d = await r.json();
    const cfg = d.config || {}, loc = d.local || {};
    const badge = document.getElementById('voiceCapBadge');
    const mlxSt = loc.mlx_stt_status || {};
    if(badge){
      badge.textContent = mlxSt.ready ? `⚡ MLX ${mlxSt.preset} HOT` : (loc.mlx_audio_ready ? '⚡ MLX Parakeet + Metal Whisper' : (loc.offline_stt_ready ? '● Mac Whisper + macOS TTS' : 'Cloud / Browser'));
    }
    const ub = document.getElementById('mlxUnloadBtn'); if(ub) ub.style.display = mlxSt.running ? 'inline-block' : 'none';
    const defEng = cfg.stt_engine && cfg.stt_engine !== 'auto' ? cfg.stt_engine : (loc.mlx_audio_ready ? 'mlx:parakeet-v3' : 'whisper_local');
    if(document.getElementById('vSttEng')) document.getElementById('vSttEng').value = cfg.stt_engine || 'auto';
    if(document.getElementById('voiceBarEng')) document.getElementById('voiceBarEng').value = defEng;
    if(document.getElementById('vTtsEng')) document.getElementById('vTtsEng').value = cfg.tts_engine || 'auto';
    if(document.getElementById('vTtsVoice')) document.getElementById('vTtsVoice').value = cfg.tts_voice || 'Samantha';
    if(document.getElementById('vCustomUrl')) document.getElementById('vCustomUrl').value = cfg.tts_url || cfg.stt_url || '';
    if(document.getElementById('autoSpeakChk')) document.getElementById('autoSpeakChk').checked = !!cfg.auto_speak;
    if(document.getElementById('handsFreeChk')) document.getElementById('handsFreeChk').checked = !!cfg.hands_free;
    refreshMicDevices(false);
  }catch(_){}
}
async function saveVoiceConfigUI(){
  const body = {
    stt_engine: document.getElementById('vSttEng')?.value || 'auto',
    tts_engine: document.getElementById('vTtsEng')?.value || 'auto',
    tts_voice: document.getElementById('vTtsVoice')?.value || 'Samantha',
    tts_url: (document.getElementById('vCustomUrl')?.value || '').trim(),
    stt_url: (document.getElementById('vCustomUrl')?.value || '').trim(),
    auto_speak: !!document.getElementById('autoSpeakChk')?.checked,
    hands_free: !!document.getElementById('handsFreeChk')?.checked,
  };
  await fetch('/api/voice/config', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify(body)});
  if(document.getElementById('voiceBarEng') && body.stt_engine !== 'auto') document.getElementById('voiceBarEng').value = body.stt_engine;
  showToast(`Voice saved: STT=${body.stt_engine} · TTS=${body.tts_engine}`, 'ok');
}
function saveVoiceQuickToggle(){
  fetch('/api/voice/config', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({
    auto_speak: !!document.getElementById('autoSpeakChk')?.checked,
    hands_free: !!document.getElementById('handsFreeChk')?.checked,
  })}).catch(()=>{});
}
function toggleVoiceBar(forceOpen){
  const bar = document.getElementById('voiceBar'), btn = document.getElementById('talkBtn');
  if(!bar) return;
  const open = (forceOpen !== undefined) ? !!forceOpen : !bar.classList.contains('open');
  bar.classList.toggle('open', open);
  if(btn) btn.classList.toggle('active', open);
  if(open){loadVoiceConfigUI(); refreshMicDevices(false);}
  else if(FLOW_ACTIVE){stopWisprFlow(false);}
}
function setVoiceDot(stateCls, msg){
  const d = document.getElementById('voiceDot'), t = document.getElementById('voiceStatusTxt');
  if(d) d.className = 'voice-dot ' + (stateCls || '');
  if(t && msg) t.textContent = msg;
}
async function sendFlowChunk(isFinal){
  if(!FLOW_SAMPLES.length) return;
  if(FLOW_BUSY && !isFinal) return;
  FLOW_BUSY = true;
  const eng = document.getElementById('voiceBarEng')?.value || 'mlx:parakeet-v3';
  const wavB64 = encodeWav16k(FLOW_SAMPLES, FLOW_SR);
  if(!wavB64){FLOW_BUSY = false; return;}
  try{
    const r = await fetch('/api/voice/transcribe', {
      method:'POST',
      headers:apiHeaders({'Content-Type':'application/json'}),
      body:JSON.stringify({data_b64:wavB64, ext:'wav', engine:eng}),
    });
    const d = await r.json();
    if(d.ok && d.text){
      const ta = document.getElementById('prompt');
      ta.value = (FLOW_PREFIX ? FLOW_PREFIX + ' ' : '') + d.text;
      ta.focus();
      const ub = document.getElementById('mlxUnloadBtn'); if(ub && String(d.engine||'').startsWith('mlx:')) ub.style.display = 'inline-block';
      setVoiceDot(FLOW_ACTIVE ? 'rec' : '', `${isFinal?'✓':'⚡'} ${d.engine} (${d.latency_ms||0}ms): "${d.text.slice(0,68)}"`);
      if(isFinal && document.getElementById('handsFreeChk')?.checked && ta.value.trim()){
        sendChat();
      }
    } else if(d.loading){
      setVoiceDot('live', d.error || 'Downloading MLX STT model (first run)...');
    } else if(d.silent && isFinal){
      setVoiceDot('', d.error || 'Mic recorded silence — pick your MacBook mic in the dropdown!');
      showToast(d.error || 'Mic recorded silence — switch Mic dropdown!', 'err');
    } else if(!d.ok && isFinal){
      setVoiceDot('', d.error || 'Transcription error');
      showToast(d.error || 'Transcription failed', 'err');
    }
  }catch(e){if(isFinal) setVoiceDot('', 'STT error: '+e.message);}
  finally{FLOW_BUSY = false;}
}
async function startWisprFlow(){
  if(FLOW_ACTIVE) return;
  const bar = document.getElementById('voiceBar');
  if(bar && !bar.classList.contains('open')) toggleVoiceBar(true);
  const btn = document.getElementById('flowRecBtn');
  try{
    const audioConstraint = SELECTED_MIC_ID
      ? {deviceId: {ideal: SELECTED_MIC_ID}, echoCancellation: true, noiseSuppression: true, autoGainControl: true}
      : {echoCancellation: true, noiseSuppression: true, autoGainControl: true};
    FLOW_STREAM = await navigator.mediaDevices.getUserMedia({audio: audioConstraint});
    refreshMicDevices(false);
    const AC = window.AudioContext || window.webkitAudioContext;
    FLOW_CTX = new AC();
    if(FLOW_CTX.state === 'suspended') await FLOW_CTX.resume();
    FLOW_SR = FLOW_CTX.sampleRate || 48000;
    const src = FLOW_CTX.createMediaStreamSource(FLOW_STREAM);
    FLOW_ANALYSER = FLOW_CTX.createAnalyser();
    FLOW_ANALYSER.fftSize = 512;
    FLOW_PROC = FLOW_CTX.createScriptProcessor(4096, 1, 1);
    FLOW_SAMPLES = [];
    FLOW_HAD_SPEECH = false;
    FLOW_MAX_DB = -96;
    FLOW_START_T = performance.now();
    FLOW_LAST_VOICE_T = performance.now();
    FLOW_PREFIX = (document.getElementById('prompt')?.value || '').trim();
    FLOW_PROC.onaudioprocess = (ev) => {
      if(!FLOW_ACTIVE) return;
      const ch = ev.inputBuffer.getChannelData(0);
      FLOW_SAMPLES.push(new Float32Array(ch));
    };
    src.connect(FLOW_ANALYSER);
    FLOW_ANALYSER.connect(FLOW_PROC);
    FLOW_PROC.connect(FLOW_CTX.destination);
    FLOW_ACTIVE = true;
    if(btn){btn.textContent = '■ Stop Flow'; btn.style.borderColor = 'rgba(248,113,113,0.65)'; btn.style.color = '#fecaca';}
    const eng = document.getElementById('voiceBarEng')?.value || 'mlx:parakeet-v3';
    setVoiceDot('rec', `Listening live (${eng}) — speak naturally, pause or click Stop`);

    // 60fps live waveform meter + VAD silence detector!
    const tBuf = new Float32Array(FLOW_ANALYSER.fftSize);
    const tickMeter = () => {
      if(!FLOW_ACTIVE || !FLOW_ANALYSER) return;
      FLOW_ANALYSER.getFloatTimeDomainData(tBuf);
      let sumSq = 0, pk = 0;
      for(let i=0;i<tBuf.length;i++){const a = Math.abs(tBuf[i]); sumSq += a*a; if(a > pk) pk = a;}
      const rms = Math.sqrt(sumSq / tBuf.length);
      const rmsDb = rms > 1e-6 ? 20*Math.log10(rms) : -96;
      const pkDb = pk > 1e-6 ? 20*Math.log10(pk) : -96;
      if(pkDb > FLOW_MAX_DB) FLOW_MAX_DB = pkDb;
      updateVoiceMeterBars(rmsDb, pkDb);
      const now = performance.now();
      if(pkDb > -42){
        FLOW_HAD_SPEECH = true;
        FLOW_LAST_VOICE_T = now;
      } else if(!FLOW_HAD_SPEECH && (now - FLOW_START_T) > 2600 && FLOW_MAX_DB < -55){
        setVoiceDot('live', `⚠ Mic looks silent (${Math.round(FLOW_MAX_DB)} dB) — pick MacBook Microphone below!`);
      } else if(FLOW_HAD_SPEECH && document.getElementById('handsFreeChk')?.checked && (now - FLOW_LAST_VOICE_T) > 1500){
        // Hands-free VAD auto-commit on natural speech pause!
        stopWisprFlow(true);
        return;
      }
      FLOW_RAF = requestAnimationFrame(tickMeter);
    };
    FLOW_RAF = requestAnimationFrame(tickMeter);

    // Wispr-Flow live rolling streaming preview every 1.4s while speaking!
    FLOW_PARTIAL_TIMER = setInterval(()=>{
      if(FLOW_ACTIVE && FLOW_HAD_SPEECH && FLOW_SAMPLES.length >= 4){
        sendFlowChunk(false);
      }
    }, 1400);
  }catch(e){
    FLOW_ACTIVE = false;
    showToast('Microphone error: ' + e.message, 'err');
    setVoiceDot('', 'Mic blocked — allow Microphone in macOS Settings & Browser');
  }
}
async function stopWisprFlow(doTranscribe=true){
  if(!FLOW_ACTIVE) return;
  FLOW_ACTIVE = false;
  if(FLOW_RAF){cancelAnimationFrame(FLOW_RAF); FLOW_RAF = 0;}
  if(FLOW_PARTIAL_TIMER){clearInterval(FLOW_PARTIAL_TIMER); FLOW_PARTIAL_TIMER = null;}
  try{if(FLOW_PROC) FLOW_PROC.disconnect();}catch(_){}
  try{if(FLOW_ANALYSER) FLOW_ANALYSER.disconnect();}catch(_){}
  try{if(FLOW_STREAM) FLOW_STREAM.getTracks().forEach(t=>t.stop());}catch(_){}
  try{if(FLOW_CTX) await FLOW_CTX.close();}catch(_){}
  FLOW_PROC = null; FLOW_ANALYSER = null; FLOW_STREAM = null; FLOW_CTX = null;
  updateVoiceMeterBars(-96, -96);
  const btn = document.getElementById('flowRecBtn');
  if(btn){btn.textContent = '✦ Live Flow'; btn.style.borderColor = 'rgba(245,158,11,0.55)'; btn.style.color = '#fde68a';}
  if(doTranscribe && FLOW_SAMPLES.length){
    setVoiceDot('live', 'Finalizing crisp transcript...');
    await sendFlowChunk(true);
  }
  FLOW_SAMPLES = [];
}
function toggleWisprFlow(){
  if(FLOW_ACTIVE) stopWisprFlow(true);
  else startWisprFlow();
}
// Wispr-Flow Push-to-Talk hotkey: hold Option+Space (Alt+Space) to speak, release to transcribe!
let PTT_HELD = false;
window.addEventListener('keydown', e => {
  if(e.altKey && e.code === 'Space' && !e.repeat && !PTT_HELD){
    e.preventDefault();
    PTT_HELD = true;
    startWisprFlow();
  }
});
window.addEventListener('keyup', e => {
  if(PTT_HELD && (e.code === 'Space' || e.key === 'Alt')){
    e.preventDefault();
    PTT_HELD = false;
    stopWisprFlow(true);
  }
});
function toggleLiveDictation(){
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if(!SR){showToast('Browser dictation unavailable — click ✦ Live Flow (Parakeet MLX / Whisper)!', 'info'); return;}
  const btn = document.getElementById('liveDictBtn');
  if(SPEECH_LIVE && SPEECH_REC){
    SPEECH_LIVE = false; try{SPEECH_REC.stop();}catch(_){}
    if(btn) btn.textContent = '🎙 Browser';
    setVoiceDot('', 'Browser dictation stopped');
    return;
  }
  SPEECH_REC = new SR();
  SPEECH_REC.continuous = true; SPEECH_REC.interimResults = true; SPEECH_REC.lang = 'en-US';
  const ta = document.getElementById('prompt');
  let finalBuf = ta.value ? ta.value + ' ' : '';
  SPEECH_REC.onstart = () => {SPEECH_LIVE = true; if(btn) btn.textContent = '■ Stop'; setVoiceDot('live', 'Browser live dictation active...');};
  SPEECH_REC.onresult = (ev) => {
    let interim = '';
    for(let i = ev.resultIndex; i < ev.results.length; i++){
      const tr = ev.results[i][0].transcript;
      if(ev.results[i].isFinal){
        finalBuf += tr + ' ';
        if(document.getElementById('handsFreeChk')?.checked && finalBuf.trim().length > 2){
          ta.value = finalBuf.trim(); finalBuf = '';
          SPEECH_LIVE = false; try{SPEECH_REC.stop();}catch(_){}
          if(btn) btn.textContent = '🎙 Browser';
          sendChat(); return;
        }
      } else interim += tr;
    }
    ta.value = (finalBuf + interim).trim();
    setVoiceDot('live', interim ? `Hearing: "${interim.slice(0,68)}"` : 'Listening live...');
  };
  SPEECH_REC.onerror = (e) => {SPEECH_LIVE=false; if(btn) btn.textContent='🎙 Browser'; setVoiceDot('', 'Browser STT: '+e.error+' (use ✦ Live Flow!)');};
  SPEECH_REC.onend = () => {SPEECH_LIVE=false; if(btn) btn.textContent='🎙 Browser'; setVoiceDot('', 'Ready');};
  SPEECH_REC.start();
}
function stopSpeaking(){
  if(ACTIVE_TTS_AUDIO){try{ACTIVE_TTS_AUDIO.pause(); ACTIVE_TTS_AUDIO=null;}catch(_){}}
  if(window.speechSynthesis){try{window.speechSynthesis.cancel();}catch(_){}}
  setVoiceDot('', 'Audio muted');
}
async function speakText(rawText){
  const txt = String(rawText || '').trim();
  if(!txt) return;
  stopSpeaking();
  const ttsEng = document.getElementById('vTtsEng')?.value || 'auto';
  if(ttsEng === 'browser' && window.speechSynthesis){
    const u = new SpeechSynthesisUtterance(txt.replace(/[`*_#]/g,' ').slice(0,1200));
    u.onstart = () => setVoiceDot('speak', 'Speaking via Browser TTS...');
    u.onend = () => setVoiceDot('', 'Ready');
    window.speechSynthesis.speak(u);
    return;
  }
  setVoiceDot('speak', 'Synthesizing voice...');
  try{
    const r = await fetch('/api/voice/speak', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({text:txt})});
    const d = await r.json();
    if(d.ok && d.audio_url){
      ACTIVE_TTS_AUDIO = new Audio(d.audio_url);
      ACTIVE_TTS_AUDIO.onended = () => setVoiceDot('', `Spoke via ${d.engine} (${d.latency_ms||0}ms)`);
      ACTIVE_TTS_AUDIO.play().catch(()=>{});
      setVoiceDot('speak', `Speaking (${d.engine} · ${d.voice||''})...`);
    } else if(window.speechSynthesis){
      const u = new SpeechSynthesisUtterance(txt.replace(/[`*_#]/g,' ').slice(0,1200));
      window.speechSynthesis.speak(u);
      setVoiceDot('speak', 'Speaking via Browser fallback...');
    } else {
      showToast(d.error || 'TTS failed', 'err');
      setVoiceDot('', 'TTS unavailable');
    }
  }catch(e){setVoiceDot('', 'TTS error: '+e.message);}
}
async function saveProviderKey(){
  const provider=document.getElementById('keyProv').value, key=document.getElementById('keyVal').value.trim(); if(!key) return;
  const r = await fetch('/api/credentials', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({provider, key})});
  const d = await r.json(); document.getElementById('keyVal').value='';
  document.getElementById('keyMsg').textContent = d.ok ? `Saved ${provider} key securely (0600)` : (d.error||'Failed'); loadConnectors();
}
async function saveCapsUI(){
  const max_usd=parseFloat(document.getElementById('capUsd').value||'1.0'), max_budget=document.getElementById('capTime').value.trim()||'1h';
  await fetch('/api/remote/limits', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({max_usd, max_budget})});
  document.getElementById('keyMsg').textContent = `Saved safety caps: $${max_usd.toFixed(2)} / ${max_budget}`;
}
async function connectModalUI(){
  const url=document.getElementById('modalUrl').value.trim(), modality=document.getElementById('modalMod').value; if(!url) return;
  const r = await fetch('/api/select_model', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({provider:'modal', url, model:'remote-'+modality, modality})});
  const d = await r.json(); if(d.ok && modality==='llm'){STATE.model=d.model; STATE.api_base=d.api_base; updateModelPill();}
  loadRemotePresets(); showToast(d.ok ? `Connected ${modality} -> ${url}` : (d.error||'Failed'), d.ok?'ok':'err');
}
async function stopAllPodsUI(){const r=await fetch('/api/remote/down',{method:'POST',headers:apiHeaders()}); const d=await r.json(); showToast('Stopped pods: '+(d.stopped||[]).length, 'ok'); loadConnectors();}
async function addMcpConnector(){
  const name=document.getElementById('mcpName').value.trim(), raw=document.getElementById('mcpCmd').value.trim(); if(!name||!raw) return;
  const parts=raw.split(/\s+/);
  await fetch('/api/mcp',{method:'POST',headers:apiHeaders({'Content-Type':'application/json'}),body:JSON.stringify({name,command:parts[0],args:parts.slice(1)})});
  document.getElementById('mcpName').value=''; document.getElementById('mcpCmd').value=''; loadConnectors();
}
async function addMcpPreset(name, cmd){await fetch('/api/mcp',{method:'POST',headers:apiHeaders({'Content-Type':'application/json'}),body:JSON.stringify({name,command:cmd,args:[]})}); loadConnectors();}
async function removeMcp(name){await fetch('/api/mcp',{method:'POST',headers:apiHeaders({'Content-Type':'application/json'}),body:JSON.stringify({remove:name})}); loadConnectors();}
async function saveSysInstructions(){await fetch('/api/instructions',{method:'POST',headers:apiHeaders({'Content-Type':'application/json'}),body:JSON.stringify({text:document.getElementById('sysInstr').value})});}
async function importSkillUI(){
  const name=document.getElementById('skName').value.trim(), content=document.getElementById('skBody').value.trim(); if(!name||!content) return;
  const r=await fetch('/api/skills/import',{method:'POST',headers:apiHeaders({'Content-Type':'application/json'}),body:JSON.stringify({name,content})});
  const d=await r.json(); if(d.ok){document.getElementById('skName').value=''; document.getElementById('skBody').value=''; loadHarness(); showToast('Skill saved','ok');} else showToast(d.error||'Import failed','err');
}
async function loadHarness(){
  const [mem, sk, cps, fb, ins] = await Promise.all([
    fetch('/api/memory',{headers:apiHeaders()}).then(r=>r.json()), fetch('/api/skills',{headers:apiHeaders()}).then(r=>r.json()),
    fetch('/api/checkpoints',{headers:apiHeaders()}).then(r=>r.json()), fetch('/api/fallbacks',{headers:apiHeaders()}).then(r=>r.json()),
    fetch('/api/instructions',{headers:apiHeaders()}).then(r=>r.json()),
  ]);
  document.getElementById('sysInstr').value = ins.text || '';
  document.getElementById('memList').textContent = (mem.project||mem.user||mem.global||'No saved memory yet.').slice(-900);
  document.getElementById('skillList').innerHTML = (sk.skills||[]).map(s=>`<div style="margin:3px 0"><b>${esc(s.name)}</b> — ${esc(s.description)}</div>`).join('');
  document.getElementById('cpList').innerHTML = (cps.checkpoints||[]).slice(0,8).map(c=>`<div class="file-row"><span>${esc(c.path)}</span><button class="pill" onclick="undoCheckpoint('${esc(c.id)}')">Undo</button></div>`).join('') || 'No checkpoints yet.';
  document.getElementById('fbList').innerHTML = (fb.chain||[]).map((f,i)=>`<div>${i+1}. <code>${esc(f.spec)}</code></div>`).join('') || 'None configured.';
}
async function saveMemoryFact(){const fact=document.getElementById('memFact').value.trim(), scope=document.getElementById('memScope').value; if(!fact) return; await fetch('/api/memory',{method:'POST',headers:apiHeaders({'Content-Type':'application/json'}),body:JSON.stringify({fact,scope})}); document.getElementById('memFact').value=''; loadHarness();}
async function undoCheckpoint(id=''){const r=await fetch('/api/undo',{method:'POST',headers:apiHeaders({'Content-Type':'application/json'}),body:JSON.stringify({id:id||null})}); const d=await r.json(); showToast(d.ok?('Reverted: '+d.action):(d.error||'Undo failed'), d.ok?'ok':'err'); loadHarness(); loadFiles();}
async function addFallback(){const spec=document.getElementById('fbSpec').value.trim(); if(!spec) return; await fetch('/api/fallbacks',{method:'POST',headers:apiHeaders({'Content-Type':'application/json'}),body:JSON.stringify({spec})}); document.getElementById('fbSpec').value=''; loadHarness();}

let bgRunPollTimer = null;
let CURRENT_PAUSED = false;
async function loadSessions(){
  const r = await fetch('/api/sessions', {headers: apiHeaders()}); const d = await r.json();
  document.getElementById('sessionList').innerHTML = (d.sessions||[]).slice(0,20).map(s=>{
    const dot = s.run_status==='running' ? `<span class="sess-dot run" title="${esc(s.run_stage||'Working in background')}"></span>`
      : (s.run_status==='paused' ? `<span class="sess-dot pause" title="Paused"></span>` : '');
    const subTag = s.run_status==='running' ? ` <span style="font:600 9.5px var(--mono);color:#7dd3fc">LIVE</span>`
      : (s.run_status==='paused' ? ` <span style="font:600 9.5px var(--mono);color:#fde047">PAUSED</span>` : '');
    return `<div class="sess-item ${s.id===STATE.session_id?'active':''}" onclick="resumeSession('${esc(s.id)}')">`+
      `${dot}<span class="s-title">${esc(s.title||'Untitled')}${subTag}</span><button onclick="event.stopPropagation();deleteSession('${esc(s.id)}')">✕</button></div>`;
  }).join('') || '<div style="padding:4px 10px;font-size:11.5px;color:var(--dim)">No previous sessions</div>';
}
async function controlSession(sid, action){
  const targetSid = sid || STATE.session_id;
  if(!targetSid) return;
  await fetch('/api/session/control', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({session_id:targetSid, action})});
  if(action==='pause'){CURRENT_PAUSED=true; showToast('Thread paused — click Continue to resume', 'info');}
  else if(action==='resume'){CURRENT_PAUSED=false; showToast('Thread resumed', 'ok');}
  else if(action==='stop'){CURRENT_PAUSED=false; showToast('Stopped agent thread', 'info');}
  const pb = document.getElementById('pauseBtn');
  if(pb) pb.textContent = CURRENT_PAUSED ? '▶ Continue' : '⏸ Pause';
  loadSessions();
  if(targetSid === STATE.session_id && !currentAbort) pollActiveBackgroundRun(targetSid);
}
function togglePauseChat(){
  controlSession(STATE.session_id, CURRENT_PAUSED ? 'resume' : 'pause');
}
function renderBgRunBanner(sid, lr){
  const box = document.getElementById('messages'); if(!box) return;
  let el = document.getElementById('liveRunBanner');
  if(!lr){
    if(el) el.remove();
    return;
  }
  if(!el){el = document.createElement('div'); el.id='liveRunBanner'; box.appendChild(el);}
  const isP = lr.status === 'paused';
  el.className = 'bg-run-banner' + (isP ? ' paused' : '');
  const tokTxt = lr.tokens ? ` · ${lr.tokens} tok` : '';
  const detTxt = lr.detail ? `<div style="font:400 11.5px var(--mono);color:var(--dim);margin-top:3px;max-width:540px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(lr.detail)}</div>` : '';
  el.innerHTML = `<div style="min-width:0"><div style="display:flex;align-items:center;gap:8px;font:600 12.5px var(--font);color:#f8fafc"><span class="sess-dot ${isP?'pause':'run'}"></span><span>${isP?'⏸ Thread Paused':'⚡ Working in background'}: ${esc(lr.stage||'Thinking')} · ${Number(lr.elapsed_s||0).toFixed(1)}s${tokTxt}</span></div>${detTxt}</div>`+
    `<div class="cmc-btns">`+
    `<button onclick="controlSession('${esc(sid)}','${isP?'resume':'pause'}')">${isP?'▶ Continue':'⏸ Pause'}</button>`+
    `<button style="border-color:rgba(248,113,113,0.4);color:#fca5a5" onclick="controlSession('${esc(sid)}','stop')">■ Stop</button>`+
    `</div>`;
  box.scrollTop = box.scrollHeight;
}
function stopBgRunPoll(){if(bgRunPollTimer){clearInterval(bgRunPollTimer); bgRunPollTimer=null;}}
async function pollActiveBackgroundRun(sid){
  stopBgRunPoll();
  if(!sid) return;
  const check = async () => {
    if(STATE.session_id !== sid || currentAbort){stopBgRunPoll(); return;}
    try{
      const r = await fetch(`/api/sessions/${encodeURIComponent(sid)}`, {headers:apiHeaders()});
      const d = await r.json();
      if(d.live_run){
        renderBgRunBanner(sid, d.live_run);
        loadSessions();
      } else {
        stopBgRunPoll();
        renderBgRunBanner(sid, null);
        // Reload session messages now that the background agent finished!
        STATE.history=(d.messages||[]).map(m=>({role:m.role,content:m.content}));
        const box=document.getElementById('messages'); box.innerHTML='';
        for(const m of (d.messages||[])){
          if(m.role==='user') appendUserMsg(m.content||'', []);
          else{const el=document.createElement('div'); el.className='msg assistant'; el.innerHTML=`<div class="bubble"><div class="msg-asst-hdr"><span class="brand-heart" style="width:17px;height:17px;border-radius:5px"><svg width="10" height="10" viewBox="0 0 24 24" fill="none"><path d="M5 4v16M5 12l9-8M9.5 12L19 20" stroke="#fff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></svg></span><span>LocalKoder</span></div><div class="md">${renderMarkdown(m.content||'')}</div></div>`; box.appendChild(el);}
        }
        box.scrollTop=box.scrollHeight; loadSessions(); loadMediaGallery();
      }
    }catch(_){}
  };
  await check();
  bgRunPollTimer = setInterval(check, 1500);
}
function detachForegroundStream(){
  if(currentAbort){
    const ctrl = currentAbort;
    currentAbort = null;
    try{ ctrl.abort(); }catch(_){}
  }
  CURRENT_PAUSED = false;
  const sb = document.getElementById('sendBtn'); if(sb) sb.style.display='inline-flex';
  const pb = document.getElementById('pauseBtn'); if(pb) pb.style.display='none';
  const stb = document.getElementById('stopBtn'); if(stb) stb.style.display='none';
}
async function newSession(){
  detachForegroundStream();
  stopBgRunPoll();
  const r = await fetch('/api/sessions', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({model:STATE.model, mode:STATE.mode})});
  const d = await r.json(); STATE.session_id = d.id || ''; STATE.history = [];
  document.getElementById('messages').innerHTML = '';
  closeDrawer();
  setHomeMode(true);
  setPipelineStage('llm', 'reset');
  loadSessions();
}
async function resumeSession(sid){
  detachForegroundStream();
  stopBgRunPoll();
  const r = await fetch(`/api/sessions/${encodeURIComponent(sid)}`, {headers:apiHeaders()}); const d = await r.json(); if(!d.meta) return;
  STATE.session_id=sid; STATE.history=(d.messages||[]).map(m=>({role:m.role,content:m.content}));
  const box=document.getElementById('messages'); box.innerHTML='';
  const msgs = d.messages || [];
  if(msgs.length > 0 || d.live_run){
    setHomeMode(false);
  } else if(activePanel !== 'preview'){
    setHomeMode(true);
  }
  for(const m of msgs){
    if(m.role==='user') appendUserMsg(m.content||'', []);
    else{const el=document.createElement('div'); el.className='msg assistant'; el.innerHTML=`<div class="bubble"><div class="msg-asst-hdr"><span class="brand-heart" style="width:17px;height:17px;border-radius:5px"><svg width="10" height="10" viewBox="0 0 24 24" fill="none"><path d="M5 4v16M5 12l9-8M9.5 12L19 20" stroke="#fff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></svg></span><span>LocalKoder</span></div><div class="md">${renderMarkdown(m.content||'')}</div></div>`; box.appendChild(el);}
  }
  box.scrollTop=box.scrollHeight; loadSessions();
  if(d.live_run && !currentAbort){
    renderBgRunBanner(sid, d.live_run);
    pollActiveBackgroundRun(sid);
  }
}
async function deleteSession(sid){await fetch(`/api/sessions/${encodeURIComponent(sid)}`,{method:'DELETE',headers:apiHeaders()}); if(STATE.session_id===sid){STATE.session_id=''; STATE.history=[];} loadSessions();}
async function loadMediaModelOptions(){
  try{
    const kind = document.getElementById('mKind')?.value || 'image';
    const r = await fetch(`/api/media/models?kind=${encodeURIComponent(kind)}`, {headers:apiHeaders()});
    const d = await r.json();
    const sel = document.getElementById('mModel');
    if(sel && d.options){
      sel.innerHTML = d.options.map(o=>{
        const eta = o.eta_measured ? `~${o.eta_s}s measured` : `~${o.eta_s}s est`;
        const pk = o.peak_gb > 0 ? ` · ${o.peak_gb}G GPU` : ' · 0 Mac RAM';
        return `<option value="${esc(o.id)}">${esc(o.label)} (${eta}${pk})</option>`;
      }).join('');
    }
    const pol = document.getElementById('mPolicySel');
    if(pol && d.policy && d.policy.policy) pol.value = d.policy.policy;
    const mo = document.getElementById('mediaOrchSel');
    if(mo && d.policy && d.policy.policy) mo.value = d.policy.policy;
    const pm = (d.policy && d.policy.models) || {};
    const pi = document.getElementById('pipeImgSel'); if(pi && pm.image) pi.value = pm.image;
    const pv = document.getElementById('pipeVidSel'); if(pv && (pm.video_i2v || pm.video)) pv.value = pm.video_i2v || pm.video;
    const pa = document.getElementById('pipeAudSel'); if(pa && pm.music) pa.value = pm.music;
    updateCtrlSummary();
    const rs = document.getElementById('mRouterSel');
    if(rs && d.policy && d.policy.router) rs.value = d.policy.router;
    const ru = document.getElementById('mRouterUrl');
    if(ru && d.policy && d.policy.router_url !== undefined) ru.value = d.policy.router_url || '';
  }catch(_){}
}
async function syncMediaPolicy(val){
  const pol = document.getElementById('mPolicySel'); if(pol) pol.value = val;
  await saveMediaPolicyUI();
}
async function saveMediaPolicyUI(){
  const policy = document.getElementById('mPolicySel')?.value || document.getElementById('mediaOrchSel')?.value || 'ask';
  const router = document.getElementById('mRouterSel')?.value || 'none';
  const router_url = (document.getElementById('mRouterUrl')?.value || '').trim();
  const mo = document.getElementById('mediaOrchSel'); if(mo) mo.value = policy;
  const r = await fetch('/api/media/policy', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({policy, router, router_url})});
  const d = await r.json();
  if(d.ok) showToast(`Saved orchestration: ${policy}${router!=='none'?' · router '+router:''}`, 'ok');
}
async function sendMediaChoice(id, modelId, cancel=false){
  const remEl = document.getElementById('mcrem_'+id), swEl = document.getElementById('mcsw_'+id);
  const remember = !!(remEl && remEl.checked), safe_swap = swEl ? !!swEl.checked : true;
  const body = cancel ? {id, decision:'deny'} : {id, decision:'pick', model:modelId, remember, safe_swap};
  await fetch('/api/approve', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify(body)});
  const card = document.getElementById('mchoice_'+id);
  if(card) card.innerHTML = cancel
    ? `<span style="color:var(--dim);font-size:12px">Media generation cancelled.</span>`
    : `<span style="color:#7dd3fc;font:600 12px var(--mono)">✓ Selected ${esc(modelId)}${safe_swap && modelId!=='remote'?' · Safe GPU Swap ON':''}${remember?' · Saved default':''}</span>`;
}
async function sendApproval(id, decision){await fetch('/api/approve',{method:'POST',headers:apiHeaders({'Content-Type':'application/json'}),body:JSON.stringify({id,decision})}); const el=document.getElementById('appr_'+id); if(el) el.innerHTML=`<span style="color:var(--dim)">Decision: <b>${esc(decision)}</b></span>`;}
async function loadMediaGallery(){
  const r = await fetch('/api/files', {headers:apiHeaders()}); const d = await r.json();
  const media = (d.files||[]).filter(f=>!f.is_dir && /\.(png|jpe?g|webp|mp4|mov|webm|wav|mp3|ogg)$/i.test(f.path));
  document.getElementById('mediaGallery').innerHTML = media.slice(0,24).map(f=>{
    const isImg=/\.(png|jpe?g|webp)$/i.test(f.path);
    return `<div class="file-row"><span onclick="previewWorkspaceArtifact('${esc(f.path)}')">${esc(f.path)} (${f.size_kb}K)</span>`+(isImg?`<button class="pill" onclick="document.getElementById('mKind').value='edit_image';document.getElementById('mSrcRow').style.display='block';document.getElementById('mSrc').value='${esc(f.path)}'">Edit</button>`:'')+`</div>`;
  }).join('') || '<div style="font-size:12px;color:var(--dim)">No generated media files yet.</div>';
}

async function init(){
  const r = await fetch('/api/state', {headers:apiHeaders()}); const d = await r.json();
  STATE.model=d.model||''; STATE.api_base=d.api_base||''; STATE.cwd=d.cwd||'';
  STATE.perm_mode=d.perm_mode||'auto'; STATE.sandbox=d.sandbox||'workspace'; STATE.session_id=d.session_id||'';
  document.getElementById('permSel').value=STATE.perm_mode; document.getElementById('sbSel').value=STATE.sandbox; document.getElementById('cwdLabel').textContent=STATE.cwd;
  if(STATE.session_id) resumeSession(STATE.session_id);
  document.getElementById('olmStatus').textContent = d.engines.openlocal_media
    ? '● Local openlocal-media ready + Remote GPU overflow available'
    : '○ Local media engine not installed — switch target to Remote GPU (Modal $30/mo Free / RunPod)';
  updateModelPill(); renderInspirations(); loadSessions(); refreshMonitor(); loadRemotePresets(); loadMediaModelOptions(); loadVoiceConfigUI(); updateCtrlSummary();
  setTimeout(()=>{prewarmModelsCache();}, 120);
  if(new URLSearchParams(location.search).get('preview')==='1'){loadPreviewUrl('/preview/index.html', 'Live Preview');}
  setInterval(()=>{refreshMonitor(); loadSessions();}, 2500);
}
function updateModelPill(){
  const btn=document.getElementById('modelBtn'), lbl=document.getElementById('modelLabel'), ub=document.getElementById('unloadBtn');
  btn.className='model-pill '+(STATE.api_base?'ok':'none');
  const short=(STATE.model||'').split('/').pop().replace(/-GGUF(?=:|$)/i,'');
  lbl.textContent = STATE.api_base ? (short||STATE.model) : 'Select Model';
  if(ub) ub.style.display = STATE.api_base ? 'inline-flex' : 'none';
  const pl = document.getElementById('psLlmLbl');
  if(pl) pl.textContent = STATE.api_base ? ((short||STATE.model).slice(0,18)) : 'Select LLM';
  renderInspirations();
}
const HW_HIST = [];
let LAST_HW_WIRED = null;
function renderHwSparkline(budgetGb){
  const polyG = document.getElementById('hwSparkGpu'), areaG = document.getElementById('hwSparkArea'), polyS = document.getElementById('hwSparkSwap');
  if(!polyG || HW_HIST.length < 2) return;
  const maxY = Math.max(budgetGb || 18, ...HW_HIST.map(x=>x.w), ...HW_HIST.map(x=>x.s), 4);
  const W = 180, H = 28;
  const ptsG = HW_HIST.map((x,i)=>{
    const px = (i / Math.max(1, HW_HIST.length - 1)) * W;
    const py = H - Math.min(1, x.w / maxY) * (H - 3) - 1;
    return `${px.toFixed(1)},${py.toFixed(1)}`;
  });
  const ptsS = HW_HIST.map((x,i)=>{
    const px = (i / Math.max(1, HW_HIST.length - 1)) * W;
    const py = H - Math.min(1, x.s / maxY) * (H - 3) - 1;
    return `${px.toFixed(1)},${py.toFixed(1)}`;
  });
  polyG.setAttribute('points', ptsG.join(' '));
  polyS.setAttribute('points', ptsS.join(' '));
  if(areaG) areaG.setAttribute('d', `M0,${H} L${ptsG.join(' L')} L${W},${H} Z`);
}
async function refreshMonitor(){
  try{
    const r=await fetch('/api/monitor',{headers:apiHeaders()}); const s=await r.json(); const hw=s.hardware, m=s.memory;
    const pct=Math.min(100, Math.round((m.wired_gib/Math.max(1,hw.gpu_budget_gb))*100));
    document.getElementById('hwChip').textContent=hw.chip;
    document.getElementById('hwBw').textContent=Math.round(hw.bandwidth_gbps)+' GB/s';
    document.getElementById('hwFill').style.width=pct+'%';
    let deltaHtml = '';
    if(LAST_HW_WIRED !== null){
      const d = m.wired_gib - LAST_HW_WIRED;
      if(Math.abs(d) >= 0.4) deltaHtml = `<span class="hw-delta ${d<0?'drop':'rise'}">${d<0?'↓':'↑'}${Math.abs(d).toFixed(1)}G</span>`;
    }
    LAST_HW_WIRED = m.wired_gib;
    HW_HIST.push({w:m.wired_gib, s:m.swap_gib});
    if(HW_HIST.length > 36) HW_HIST.shift();
    renderHwSparkline(hw.gpu_budget_gb);
    document.getElementById('hwWired').innerHTML=`GPU ${m.wired_gib.toFixed(1)}/${hw.gpu_budget_gb}G${deltaHtml}`;
    const sw=document.getElementById('hwSwap'); sw.textContent=`swap ${m.swap_gib.toFixed(1)}G`;
    sw.style.color = m.swap_gib>=2 ? 'var(--red)' : (m.swap_gib>=1 ? 'var(--yellow)' : 'var(--green)');
    // Also update any live modal swap bar & split pipeline GPU indicator!
    const pg = document.getElementById('psGpuMini');
    if(pg) pg.textContent = `GPU ${m.wired_gib.toFixed(1)}/${hw.gpu_budget_gb}G`;
    const mg = document.getElementById('lpGpuBar'), mgt = document.getElementById('lpGpuTxt');
    if(mg && mgt){
      mg.style.width = pct + '%';
      mgt.textContent = `GPU ${m.wired_gib.toFixed(1)}/${hw.gpu_budget_gb}G · swap ${m.swap_gib.toFixed(1)}G`;
    }
  }catch(_){}
}

async function handleFiles(fileList){
  for(const f of Array.from(fileList||[])){
    const reader=new FileReader();
    const b64=await new Promise((res,rej)=>{reader.onload=()=>res(reader.result.split(',')[1]);reader.onerror=rej;reader.readAsDataURL(f);});
    const resp=await fetch('/api/upload',{method:'POST',headers:apiHeaders({'Content-Type':'application/json'}),body:JSON.stringify({name:f.name,mime:f.type||'',data_b64:b64})});
    const item=await resp.json(); if(item.ok){STATE.attachments.push(item); renderAttachments();} else showToast('Upload failed: '+(item.error||'unknown'),'err');
  }
  document.getElementById('fileIn').value='';
}
function renderAttachments(){
  document.getElementById('attachBar').innerHTML = STATE.attachments.map((a,i)=>{
    const thumb = a.kind==='image' ? `<img src="${a.data_url}"/>` : '';
    const extra = a.kind==='video' ? ` (${(a.keyframes||[]).length}f)` : (a.transcript ? ' (STT)' : '');
    return `<span class="achip">${thumb}<span>${esc(a.name)}${extra}</span><button onclick="STATE.attachments.splice(${i},1);renderAttachments()">×</button></span>`;
  }).join('');
}
async function toggleMic(){
  const btn=document.getElementById('micBtn');
  if(mediaRecorder && mediaRecorder.state==='recording'){mediaRecorder.stop(); btn.classList.remove('rec'); return;}
  try{
    const stream=await navigator.mediaDevices.getUserMedia({audio:true});
    audioChunks=[]; mediaRecorder=new MediaRecorder(stream);
    mediaRecorder.ondataavailable=e=>audioChunks.push(e.data);
    mediaRecorder.onstop=async()=>{stream.getTracks().forEach(t=>t.stop()); const blob=new Blob(audioChunks,{type:'audio/webm'}); await handleFiles([new File([blob],`voice_${Date.now()}.webm`,{type:'audio/webm'})]);};
    mediaRecorder.start(); btn.classList.add('rec');
  }catch(e){showToast('Mic unavailable: '+e.message,'err');}
}
const dz=document.getElementById('dropZone');
dz.addEventListener('dragover', e=>{e.preventDefault(); dz.classList.add('drag-over');});
dz.addEventListener('dragleave', ()=>dz.classList.remove('drag-over'));
dz.addEventListener('drop', e=>{e.preventDefault(); dz.classList.remove('drag-over'); handleFiles(e.dataTransfer.files);});
window.addEventListener('paste', e=>{const fs=Array.from(e.clipboardData?.items||[]).filter(i=>i.kind==='file').map(i=>i.getAsFile()).filter(Boolean); if(fs.length) handleFiles(fs);});
window.addEventListener('keydown', e=>{if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==='k'){e.preventDefault();openModelModal();} if(e.key==='Escape'){closeLightbox(); closeModelModal();}});
function onKey(e){if(e.key==='Enter' && !e.shiftKey){e.preventDefault();sendChat();}}

function appendUserMsg(text, atts){
  hideHero();
  const el=document.createElement('div'); el.className='msg user'; let mediaHtml='';
  if(atts.length){
    mediaHtml='<div class="media-strip">'+atts.map(a=>{
      if(a.kind==='image') return `<img src="${a.data_url}" onclick="window.open(this.src)" title="${esc(a.name)}"/>`;
      if(a.kind==='video'){const kfs=(a.keyframes||[]).map(k=>`<img src="${k.data_url}"/>`).join(''); return `<div><video src="${a.file_url}" controls></video><div class="kf-strip">${kfs}</div></div>`;}
      if(a.kind==='audio') return `<audio src="${a.file_url}" controls></audio>`;
      return '';
    }).join('')+'</div>';
  }
  el.innerHTML=`<div class="bubble">${mediaHtml}<div>${esc(text).replace(/\n/g,'<br>')}</div></div>`;
  const box=document.getElementById('messages'); box.appendChild(el); box.scrollTop=box.scrollHeight;
}
function formatDiffHtml(diff){
  return esc(diff).split('\n').map(l=>{
    if(l.startsWith('+')&&!l.startsWith('+++')) return `<span class="d-add">${l}</span>`;
    if(l.startsWith('-')&&!l.startsWith('---')) return `<span class="d-del">${l}</span>`;
    if(l.startsWith('@@')) return `<span class="d-hdr">${l}</span>`;
    return l;
  }).join('\n');
}

function renderGpuSwapCard(ev){
  const ph = ev.phase || 'evict_llm';
  const order = ['evict_llm','gpu_drop','generating','reload_llm','done'];
  const idx = order.indexOf(ph);
  const stCls = i => (ph==='done' || i < idx) ? 'done' : (i === idx ? 'active' : '');
  const gBefore = Number(ev.gpu_before_gb || 0), gNow = Number(ev.gpu_now_gb || 0), gCap = Number(ev.gpu_budget_gb || 17.8);
  const gPct = Math.min(100, Math.round((gNow / Math.max(1, gCap)) * 100));
  const delta = gBefore > 0 ? (gNow - gBefore) : 0;
  const deltaBadge = Math.abs(delta) >= 0.3 ? `<span class="hw-delta ${delta<0?'drop':'rise'}">${delta<0?'↓':'↑'}${Math.abs(delta).toFixed(1)}G</span>` : '';
  const elS = Number(ev.elapsed_s || 0), etaS = Number(ev.eta_s || 95);
  const remS = Math.max(0, Math.round(etaS - elS));
  const progPct = ph==='done' ? 100 : (ph==='generating' ? Math.max(5, Math.min(96, Math.round((elS / Math.max(5, etaS)) * 100))) : (ph==='reload_llm' ? 92 : 12));
  let mediaHtml = '';
  if(ev.artifact){
    const metaStr = [ev.to_model, ev.actual_s ? `${ev.actual_s}s` : '', ev.peak_gb ? `Peak ${ev.peak_gb}G` : '', ev.wiped_gb ? `Wiped ${ev.wiped_gb}G` : ''].filter(Boolean).join(' · ');
    mediaHtml = `<div class="chat-media-grid">${renderInlineArtifactCard(ev.artifact, metaStr)}</div>`;
  } else if(ph !== 'done' && ph !== 'error'){
    const msg = ph==='evict_llm' ? `Evicting ${ev.from_model||'local LLM'} to free Metal GPU RAM...`
      : (ph==='gpu_drop' ? `GPU memory dropped to ${gNow.toFixed(1)}G — launching ${ev.to_model||''}...`
      : (ph==='reload_llm' ? `Generation done — reloading ${ev.from_model||'LLM'} back onto GPU...`
      : `Generating ${ev.kind||'media'} with ${ev.to_model||''} · ${Math.round(elS)}s / ~${etaS}s (ETA ~${remS}s)`));
    mediaHtml = `<div class="gen-canvas-shimmer"><div style="font:600 13px var(--font);color:#e2e8f0">✦ ${esc(msg)}</div><div style="font:500 11px var(--mono);color:#7dd3fc">${esc(ev.prompt||'').slice(0,84)}</div></div>`;
  }
  const titleBadge = ph==='done' ? `<span class="badge green">✓ Complete</span>` : (ph==='error' ? `<span class="badge red">Error</span>` : `<span class="badge cyan">Live GPU Swap</span>`);
  const planLine = ev.swap_plan && ev.swap_plan.summary ? `<div style="font:500 11px var(--mono);color:#94a3b8;margin-top:2px">${esc(ev.swap_plan.summary)}</div>` : '';
  return `<div class="swap-hdr"><b>⚡ ${esc(ev.to_model||'Media Engine')}</b>${titleBadge}</div>${planLine}`+
    `<div class="swap-steps">`+
    `<div class="swap-step ${stCls(0)}">1. Evict LLM<span>${esc((ev.from_model||'None').split('/').pop().slice(0,16))}</span></div>`+
    `<div class="swap-step ${stCls(1)}">2. GPU Drop<span>${gBefore?gBefore.toFixed(1)+'→':''}${gNow.toFixed(1)}G</span></div>`+
    `<div class="swap-step ${stCls(2)}">3. Generate<span>${ph==='generating'?Math.round(elS)+'s / ~'+etaS+'s':(ev.actual_s?ev.actual_s+'s':'~'+etaS+'s')}</span></div>`+
    `<div class="swap-step ${stCls(3)}">4. Wipe &amp; Reload<span>${ev.wiped_gb?'-'+ev.wiped_gb+'G cache':'Auto'}</span></div>`+
    `</div>`+
    `<div class="prog-track"><div class="prog-fill" style="width:${progPct}%"></div></div>`+
    `<div class="swap-gpu-row"><span>GPU ${gNow.toFixed(1)}/${gCap}G ${deltaBadge}</span><div class="swap-gpu-bar"><div class="swap-gpu-fill" style="width:${gPct}%"></div></div><span>swap ${Number(ev.swap_gb||0).toFixed(1)}G</span></div>`+
    mediaHtml;
}

async function sendChat(){
  const ta=document.getElementById('prompt'), text=ta.value.trim();
  if(!text && !STATE.attachments.length) return;
  if(!STATE.api_base){openModelModal(); return;}
  stopBgRunPoll();
  CURRENT_PAUSED = false;
  const atts=STATE.attachments.slice(); STATE.attachments=[]; renderAttachments(); ta.value='';
  appendUserMsg(text||'(attached media)', atts);
  const msgEl=document.createElement('div'); msgEl.className='msg assistant';
  msgEl.innerHTML=`<div class="bubble"><div class="msg-asst-hdr"><span class="brand-heart" style="width:17px;height:17px;border-radius:5px"><svg width="10" height="10" viewBox="0 0 24 24" fill="none"><path d="M5 4v16M5 12l9-8M9.5 12L19 20" stroke="#fff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></svg></span><span>LocalKoder</span></div><details class="think" style="display:none"><summary>Thought process</summary><div class="think-body"></div></details><div class="tools-box"></div><div class="lk-activity"><div class="lk-act-row"><span class="lk-orb"></span><span class="lk-shimmer">Prefilling prompt</span><span class="lk-dots"><i></i><i></i><i></i></span></div><div class="lk-act-sub">Reading prompt &amp; workspace context...</div></div><div class="md content-body"></div></div><div class="msg-meta"></div>`;
  const box=document.getElementById('messages'); box.appendChild(msgEl); box.scrollTop=box.scrollHeight;
  const thinkEl=msgEl.querySelector('.think'), thinkSum=thinkEl.querySelector('summary'), thinkBody=msgEl.querySelector('.think-body');
  const toolsBox=msgEl.querySelector('.tools-box'), contentBody=msgEl.querySelector('.content-body'), metaEl=msgEl.querySelector('.msg-meta');
  const actBox=msgEl.querySelector('.lk-activity'), shimmerLbl=msgEl.querySelector('.lk-shimmer'), actSub=msgEl.querySelector('.lk-act-sub');
  const turnT0 = performance.now();
  let accText='', accThink='', liveStage='Prefilling prompt', liveToks=0, firstTokT=0, thinkToks=0, thinkT0=0, userToggledThink=false, lastSubUpd=0;
  thinkEl.addEventListener('toggle', ()=>{ if(accThink) userToggledThink = true; });
  const renderAct = () => {
    if(!shimmerLbl || !actBox) return;
    const sec = ((performance.now()-turnT0)/1000).toFixed(1);
    const tps = (liveToks > 2 && firstTokT) ? ` · ${(liveToks / Math.max(0.2, (performance.now()-firstTokT)/1000)).toFixed(1)} tok/s` : '';
    const tokS = liveToks > 0 ? ` · ${liveToks} tok` : '';
    shimmerLbl.textContent = CURRENT_PAUSED ? `⏸ Paused (${sec}s)` : `${liveStage} · ${sec}s${tokS}${tps}`;
    if(accThink && thinkSum && !accText){
      const tSec = ((performance.now()-(thinkT0||turnT0))/1000).toFixed(1);
      thinkSum.textContent = `Thought process · ${tSec}s · ${thinkToks} tok${tps}`;
    }
  };
  const thinkTimer = setInterval(renderAct, 150);
  document.getElementById('sendBtn').style.display='none';
  const pb = document.getElementById('pauseBtn'); if(pb){pb.style.display='inline-flex'; pb.textContent='⏸ Pause';}
  document.getElementById('stopBtn').style.display='inline-block';
  const thisSid = STATE.session_id;
  const myAbort = new AbortController();
  currentAbort = myAbort;
  try{
    const resp=await fetch('/api/chat',{method:'POST',signal:myAbort.signal,headers:apiHeaders({'Content-Type':'application/json'}),body:JSON.stringify({message:text,attachments:atts,history:STATE.history,mode:STATE.mode,perm_mode:STATE.perm_mode,sandbox:STATE.sandbox,session_id:STATE.session_id})});
    const reader=resp.body.getReader(), dec=new TextDecoder(); let buf='';
    while(true){
      if(currentAbort !== myAbort) break;
      const {value, done}=await reader.read(); if(done || currentAbort !== myAbort) break;
      buf+=dec.decode(value,{stream:true}); const parts=buf.split('\n\n'); buf=parts.pop()||'';
      for(const part of parts){
        if(currentAbort !== myAbort) break;
        const line=part.split('\n').find(l=>l.startsWith('data:')); if(!line) continue;
        const ev=JSON.parse(line.slice(5).trim());
        if(ev.type==='session_started' && ev.session_id){
          STATE.session_id = ev.session_id;
          loadSessions();
        }
        else if(ev.type==='stage'){
          if(actBox) actBox.style.display='flex';
          setPipelineStage('llm', 'active');
          if(ev.stage==='prefill'){liveStage='Prefilling prompt'; if(actSub) actSub.textContent='Loading prompt & tool context onto GPU...';}
          else if(ev.stage==='tool_draft'){
            const kb = (Number(ev.bytes||0)/1024).toFixed(1);
            liveStage = `Drafting ${ev.name||'tool'} (${kb} KB)`;
            if(actSub) actSub.textContent = `Streaming structured arguments for ${ev.name||'tool'}...`;
          }
          renderAct();
        }
        else if(ev.type==='thinking'){
          if(!firstTokT) firstTokT = performance.now();
          if(!thinkT0) thinkT0 = performance.now();
          liveToks += 1; thinkToks += 1; liveStage = 'Reasoning';
          if(actBox) actBox.style.display='flex';
          thinkEl.style.display='block';
          if(!userToggledThink && !thinkEl.open) thinkEl.open = true;
          const nearBottom = (thinkBody.scrollHeight - thinkBody.scrollTop - thinkBody.clientHeight) < 36;
          accThink+=ev.delta; thinkBody.textContent=accThink;
          if(nearBottom) thinkBody.scrollTop = thinkBody.scrollHeight;
          const nowMs = performance.now();
          if(actSub && (nowMs - lastSubUpd >= 750 || thinkToks <= 4)){
            lastSubUpd = nowMs;
            const sents = accThink.replace(/[`*_#]/g,'').split(/(?:\n+|(?<=[.!?])\s+)/).map(s=>s.trim()).filter(s=>s.length>12);
            const curSent = sents.length ? sents[sents.length-1] : accThink.trim();
            actSub.textContent = curSent.length > 104 ? curSent.slice(0, 103) + '…' : curSent;
          }
        }
        else if(ev.type==='token'){
          if(!firstTokT) firstTokT = performance.now();
          if(!accText && accThink){
            const tSec = ((performance.now()-(thinkT0||turnT0))/1000).toFixed(1);
            if(thinkSum) thinkSum.textContent = `Thought for ${tSec}s (${thinkToks} tok)`;
            if(!userToggledThink) thinkEl.open = false;
          }
          liveToks += 1; liveStage = 'Streaming reply';
          if(actBox) actBox.style.display='none';
          accText+=ev.delta; contentBody.innerHTML=renderMarkdown(accText);
        }
        else if(ev.type==='media_model_choice'){
          liveStage = 'Waiting for your model choice';
          if(actSub) actSub.textContent = 'Select a model card above to start generation...';
          const taskLbl = String(ev.task || ev.kind || 'image').replace('video_i2v','Image → Video').replace('video_t2v','Text → Video');
          const d=document.createElement('div'); d.className='mchoice-card'; d.id='mchoice_'+ev.id;
          const opts = (ev.options||[]).map(o=>{
            const etaHum = o.eta_human || (`${o.eta_s||95}s`);
            const etaTag = o.eta_measured ? `~${etaHum} measured (n=${o.eta_samples||1})` : `~${etaHum} est`;
            const swExtra = (o.swap_total_human && o.target==='local' && o.swap_total_s > o.eta_s + 2) ? ` · swap total ~${o.swap_total_human}` : '';
            const qTag = o.quant ? `<span class="m-chip">${esc(o.quant)}</span>` : '';
            const pkTxt = o.peak_gb > 0 ? `${o.peak_gb}G GPU` : '0 Mac RAM';
            const recTag = o.recommended ? `<span class="badge yellow">★ Best</span>` : '';
            const pressTag = (o.pressure_factor && o.pressure_factor > 1.05) ? ` · ⚠ ${esc(o.pressure_note||'')}` : '';
            const dis = (!o.available && o.target==='remote') ? ' <span class="badge dim">Setup in Remote</span>' : '';
            return `<button class="mchoice-opt ${o.recommended?'rec':''}" onclick="sendMediaChoice('${esc(ev.id)}','${esc(o.id)}',false)">`+
              `<b><span>${esc(o.label)}</span>${qTag}${recTag}</b>`+
              `<span class="mc-eta">${etaTag}${swExtra} · ${pkTxt}${pressTag}</span>`+
              `<small>${esc(o.notes||'')}${dis}</small></button>`;
          }).join('');
          const memBar = ev.gpu_now_gb !== undefined ? `<span class="badge dim">GPU ${Number(ev.gpu_now_gb).toFixed(1)}/${ev.gpu_budget_gb||17.8}G · swap ${Number(ev.swap_gb||0).toFixed(1)}G</span>` : '';
          d.innerHTML = `<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap"><b style="color:#fde68a;font-size:13px">✦ Choose ${esc(taskLbl.toUpperCase())} Model (On-Device ETA &amp; Quant)</b>${memBar}</div>`+
            `<div style="font-size:11.5px;color:var(--dim)">Prompt: "${esc((ev.prompt||'').slice(0,110))}"</div>`+
            `<div class="mchoice-grid">${opts}</div>`+
            `<div class="mchoice-foot"><div style="display:flex;gap:14px;flex-wrap:wrap">`+
            `<label><input type="checkbox" id="mcsw_${esc(ev.id)}" ${ev.default_safe_swap!==false?'checked':''}/> Safe GPU Swap (evict LLM → generate → auto-reload)</label>`+
            `<label><input type="checkbox" id="mcrem_${esc(ev.id)}"/> Save as default for <b>${esc(taskLbl)}</b></label>`+
            `</div><button class="act-btn danger" onclick="sendMediaChoice('${esc(ev.id)}','',true)">Cancel</button></div>`;
          toolsBox.appendChild(d);
        }else if(ev.type==='gpu_swap'){
          liveStage = ev.phase==='done' ? 'Finishing reply' : `GPU Swap: ${ev.to_model||ev.phase}`;
          if(actSub) actSub.textContent = ev.phase==='generating' ? `Generating ${ev.kind||'media'} (${Math.round(ev.elapsed_s||0)}s / ~${ev.eta_s||95}s)...` : (ev.swap_plan && ev.swap_plan.summary ? ev.swap_plan.summary : `Phase: ${ev.phase}`);
          const pKey = ev.kind==='video' ? 'vid' : ((ev.kind==='music'||ev.kind==='sfx') ? 'aud' : 'img');
          if(ev.phase==='done') setPipelineStage(pKey, 'done');
          else if(ev.phase==='reload_llm'){setPipelineStage(pKey, 'done'); setPipelineStage('llm', 'active');}
          else setPipelineStage(pKey, 'active');
          const pg = document.getElementById('psGpuMini');
          if(pg && ev.gpu_now_gb !== undefined) pg.textContent = `GPU ${Number(ev.gpu_now_gb).toFixed(1)}/${ev.gpu_budget_gb||17.8}G`;
          let sc = document.getElementById('swap_'+ev.id);
          if(!sc){sc = document.createElement('div'); sc.className='swap-card'; sc.id='swap_'+ev.id; toolsBox.appendChild(sc);}
          sc.innerHTML = renderGpuSwapCard(ev);
          refreshMonitor();
          if(ev.phase==='done' && ev.artifact){loadMediaGallery(); loadFiles();}
        }else if(ev.type==='approval_request'){
          liveStage = `Awaiting approval (${ev.name})`;
          if(actSub) actSub.textContent = 'Click Approve or Deny above to continue...';
          const d=document.createElement('div'); d.className='card'; d.id='appr_'+ev.id; d.style.margin='6px 0';
          d.innerHTML=`<div style="color:var(--gold);font-weight:700">Approval needed: ${esc(ev.name)} (${esc(ev.sandbox||'workspace')})</div><pre style="font-size:11.5px;white-space:pre-wrap;color:var(--text-2)">${esc(JSON.stringify(ev.args,null,2).slice(0,300))}</pre><div style="display:flex;gap:6px"><button class="btn primary" onclick="sendApproval('${esc(ev.id)}','approve')">Approve</button><button class="btn" onclick="sendApproval('${esc(ev.id)}','always')">Always ${esc(ev.name)}</button><button class="btn danger" onclick="sendApproval('${esc(ev.id)}','deny')">Deny</button></div>`;
          toolsBox.appendChild(d);
        }else if(ev.type==='tool_call'){
          const etaHint = ev.eta_human ? ` (~${ev.eta_human}${ev.eta_source==='measured'?' measured':' est'})` : '';
          liveStage = `Running ${ev.name}${etaHint}`;
          if(actBox) actBox.style.display='flex';
          if(actSub) actSub.textContent = `${ev.name}(${JSON.stringify(ev.args||{}).slice(0,76)})`;
          const d=document.createElement('details'); d.className='tool'; d.id='tc_'+ev.id;
          d.innerHTML=`<summary><span class="t-badge run">RUN</span> <b>${esc(ev.name)}</b> <span style="color:var(--cyan);font:500 11px var(--mono)">${esc(etaHint)}</span> <span style="color:var(--dim)">${esc(JSON.stringify(ev.args).slice(0,72))}</span></summary><div class="diff-box">Running...</div>`;
          toolsBox.appendChild(d);
        }else if(ev.type==='tool_result'){
          const d=document.getElementById('tc_'+ev.id);
          const durStr = ev.duration_s !== undefined ? ` · ${Number(ev.duration_s) < 10 ? Number(ev.duration_s).toFixed(1)+'s' : Math.round(Number(ev.duration_s))+'s'}` : '';
          if(d){const b=d.querySelector('.t-badge'); b.className='t-badge '+(ev.ok?'ok':'err'); b.textContent=(ev.ok?'OK':'ERR')+durStr; d.querySelector('.diff-box').innerHTML=ev.diff?formatDiffHtml(ev.diff):esc(ev.output||ev.error||'');}
          if(ev.checkpoint_id && d){
            const ft = document.createElement('div'); ft.className='t-card-foot';
            const b1 = document.createElement('button'); b1.textContent='↻ Restore'; b1.onclick=()=>undoCheckpoint(ev.checkpoint_id);
            const b2 = document.createElement('button'); b2.textContent='</> View code'; b2.onclick=()=>{openPanel('preview','Live Preview'); setRightPaneMode('code');};
            const b3 = document.createElement('button'); b3.textContent='↗ Preview'; b3.onclick=()=>loadPreviewUrl(CURRENT_PREVIEW_URL||'/preview/index.html');
            ft.appendChild(b1); ft.appendChild(b2); ft.appendChild(b3);
            d.appendChild(ft);
          }
          if(ev.artifact && !ev.rendered_in_swap){
            const wrap = document.createElement('div'); wrap.className='chat-media-grid';
            wrap.innerHTML = renderInlineArtifactCard(ev.artifact);
            toolsBox.appendChild(wrap);
            loadMediaGallery(); loadFiles();
          }
        }else if(ev.type==='preview_update' && ev.url){
          loadPreviewUrl(ev.url, ev.kind==='wordpress' ? 'Live WordPress Playground' : (`Live Preview · ${ev.reason||ev.url}`));
          refreshPreviewServerStatus();
        }else if(ev.type==='blender_live'){
          openPanel('preview', 'Live 3D & Blender Studio');
          setRightPaneMode('studio3d');
          applyBlenderLiveFrame(ev);
        }else if(ev.type==='mcp_app' && ev.server && ev.uri){
          if(ev.server === 'blender') openDockedMcpApp(ev.server, ev.uri, 'Blender Live Viewport', ev.structuredContent);
          else openMcpAppModal(ev.server, ev.uri, ev.tool || ev.server, ev.structuredContent);
        }else if(ev.type==='error'){if(actBox) actBox.remove(); contentBody.innerHTML=`<span style="color:var(--red)">Error: ${esc(ev.error)}</span>`;}
        else if(ev.type==='done'){
          if(actBox) actBox.remove();
          setPipelineStage('llm', 'done');
          if(ev.session_id) STATE.session_id=ev.session_id;
          if(ev.stats) metaEl.textContent=`${ev.model} · ${ev.stats.tps} tok/s · TTFT ${ev.stats.ttft_ms}ms · ${ev.stats.tokens} tok`;
          if(accText){
            const spBtn = document.createElement('button');
            spBtn.className = 'speak-mini';
            spBtn.textContent = '🔊 Speak';
            const capturedTxt = accText;
            spBtn.onclick = () => speakText(capturedTxt);
            metaEl.appendChild(spBtn);
            if(document.getElementById('autoSpeakChk')?.checked){speakText(capturedTxt);}
            STATE.history.push({role:'user',content:text||'[media]'}); STATE.history.push({role:'assistant',content:accText}); STATE.history=STATE.history.slice(-20);
          }
          loadSessions();
        }
        box.scrollTop=box.scrollHeight;
      }
    }
  }catch(e){if(actBox) actBox.remove(); if(e.name!=='AbortError') contentBody.innerHTML=`<span style="color:var(--red)">${esc(e.message)}</span>`;}
  finally{
    clearInterval(thinkTimer);
    if(actBox && actBox.isConnected) actBox.remove();
    if(currentAbort === myAbort){
      CURRENT_PAUSED = false;
      document.getElementById('sendBtn').style.display='inline-flex';
      const pb2 = document.getElementById('pauseBtn'); if(pb2) pb2.style.display='none';
      document.getElementById('stopBtn').style.display='none';
      currentAbort=null;
    }
    loadSessions();
  }
}
async function abortChat(){
  if(STATE.session_id){
    await controlSession(STATE.session_id, 'stop');
  } else {
    await fetch('/api/abort',{method:'POST',headers:apiHeaders()}).catch(()=>{});
  }
  detachForegroundStream();
}
async function loadFiles(){const r=await fetch('/api/files',{headers:apiHeaders()}); const d=await r.json(); document.getElementById('fileList').innerHTML=(d.files||[]).map(f=>`<div class="file-row" onclick="previewWorkspaceArtifact('${esc(f.path)}')"><span>${esc(f.path)}</span><span style="color:var(--dim);font:11px var(--mono)">${f.size_kb}K</span></div>`).join('')||'<div style="color:var(--dim);font-size:12px">Workspace empty</div>';}

async function triggerMediaGen(){
  const kind=document.getElementById('mKind').value, target=document.getElementById('mTarget').value;
  const model=document.getElementById('mModel')?.value || '';
  const prompt=document.getElementById('mPrompt').value.trim(), out=document.getElementById('mOut').value.trim(), src=(document.getElementById('mSrc')||{}).value||'';
  if(!prompt) return;
  const box=document.getElementById('mJobOut'); box.textContent=`Running ${kind} generation (${model||target})...`;
  const r=await fetch('/api/media/make',{method:'POST',headers:apiHeaders({'Content-Type':'application/json'}),body:JSON.stringify({kind,target:model==='remote'?'remote':target,model:model==='remote'?'':model,prompt,filename:out||null,source_image:src.trim()||null})});
  const d=await r.json(); box.textContent=JSON.stringify(d,null,2);
  if(d.artifact){loadMediaGallery(); previewWorkspaceArtifact(d.artifact);}
  if(d.job_id){
    const poll=setInterval(async()=>{const sr=await fetch(`/api/media/status?job_id=${encodeURIComponent(d.job_id)}`,{headers:apiHeaders()}); const st=await sr.json(); box.textContent=`Job ${d.job_id}: ${st.status} (${Math.round(st.elapsed_s||0)}s)`; refreshMonitor(); if(st.status==='done'||st.status==='failed'){clearInterval(poll); loadMediaGallery(); loadFiles(); if(st.artifact) previewWorkspaceArtifact(st.artifact);}}, 2000);
  }
}

let modalPollTimer = null;
function renderActiveHeroBar(){
  const bar = document.getElementById('modalActiveBar'), t = document.getElementById('mabTitle'), s = document.getElementById('mabSub'), btns = document.getElementById('mabBtns');
  if(!bar) return;
  const live = (STATE.entries||[]).filter(e=>e.tab==='Local' && e.loaded);
  if(STATE.api_base && STATE.model){
    bar.classList.remove('idle');
    const portM = (STATE.api_base||'').match(/:(\d+)/);
    const isLocal = /127\.0\.0\.1|localhost/.test(STATE.api_base||'');
    t.textContent = `● LOADED: ${STATE.model}`;
    s.textContent = isLocal ? `Live on GPU · localhost:${portM?portM[1]:'8089'} · Switching local models auto-evicts GPU first` : `Connected remote/cloud endpoint · ${STATE.api_base}`;
    btns.innerHTML = isLocal ? `<button class="act-btn danger" onclick="unloadLocalModel()">Unload GPU</button>` : '';
  } else if(live.length){
    bar.classList.remove('idle');
    t.textContent = `● Live local server detected: ${live[0].label}`;
    s.textContent = `Running on :${live[0].port||''} — click Switch below to connect or Unload to free GPU RAM`;
    btns.innerHTML = `<button class="act-btn load" onclick='selectModel(${esc(JSON.stringify(live[0]))})'>Connect</button><button class="act-btn danger" onclick="unloadLocalModel()">Unload</button>`;
  } else {
    bar.classList.add('idle');
    const dlCnt = (STATE.entries||[]).filter(e=>e.downloaded).length;
    t.textContent = 'No model currently loaded on GPU';
    s.textContent = dlCnt ? `${dlCnt} model quant(s) already downloaded on disk — instant switch in ~3s (0 download)` : 'Search HuggingFace or pick a verified model below to download & run';
    btns.innerHTML = '';
  }
}
function renderModalSkeleton(label='Loading models & scoring GPU fit...', rows=6){
  const widths = [[48, 74], [38, 66], [56, 78], [44, 62], [52, 70], [42, 68]];
  let html = `<div class="m-loading-bar"><span class="lk-spin"></span><span>${esc(label)}</span></div>`;
  for(let i=0;i<rows;i++){
    const [w1, w2] = widths[i % widths.length];
    html += `<div class="m-skel"><div class="m-skel-left"><span class="m-skel-dot"></span><div class="m-skel-lines"><div class="m-skel-bar" style="width:${w1}%"></div><div class="m-skel-bar sub" style="width:${w2}%"></div></div></div><div class="m-skel-acts"><div class="m-skel-pill"></div><div class="m-skel-pill" style="width:74px"></div></div></div>`;
  }
  return html;
}
function setModalRefreshBusy(busy, label='Refresh'){
  const btn = document.getElementById('modalRefreshBtn');
  const lbl = document.getElementById('modalRefreshLbl');
  if(btn){
    btn.classList.toggle('spinning', !!busy);
    btn.disabled = !!busy;
  }
  if(lbl) lbl.textContent = busy ? 'Loading…' : label;
}
function applyModelsPayload(mr, medr){
  if(mr && Array.isArray(mr.entries)) STATE.entries = mr.entries;
  if(medr && Array.isArray(medr.rows)) STATE.mediaFit = medr.rows;
  STATE.modelsLoaded = true;
  if(mr && mr.hw){
    STATE.hwMeta = `${mr.hw.chip} · ${mr.hw.gpu_budget_gb}G safe GPU · ${mr.live_count||0} loaded · ${mr.downloaded_count||0} on disk`;
    const metaEl = document.getElementById('modalHwMeta');
    if(metaEl) metaEl.textContent = STATE.hwMeta;
  }
  const liveCnt = STATE.entries.filter(e=>e.tab==='Local' && e.loaded).length;
  const dlCnt = STATE.entries.filter(e=>e.tab==='Downloaded').length;
  const cMine = document.getElementById('cnt-mine'), cDl = document.getElementById('cnt-dl');
  if(cMine) cMine.textContent = String(liveCnt + dlCnt);
  if(cDl) cDl.textContent = String(liveCnt + dlCnt);
  renderActiveHeroBar();
}
async function fetchModelsData(force=false){
  if(STATE._modelsPromise && !force) return STATE._modelsPromise;
  setModalRefreshBusy(true);
  const p = Promise.all([
    fetch('/api/models', {headers:apiHeaders()}).then(r=>r.json()),
    STATE.mediaFit.length && !force
      ? Promise.resolve({rows: STATE.mediaFit})
      : fetch('/api/compat?use_case=media', {headers:apiHeaders()}).then(r=>r.json()),
  ]).then(([mr, medr])=>{
    applyModelsPayload(mr, medr);
    return mr;
  }).catch(err=>{
    if(!STATE.modelsLoaded){
      const list = document.getElementById('modalList');
      if(list) list.innerHTML = `<div class="launch-prog-card"><b style="color:var(--red)">Could not load models</b><div style="font-size:12px;color:var(--dim)">${esc(err?.message||'Connection error')}</div><button class="btn" onclick="refreshModelModalNow()">↻ Retry</button></div>`;
    }
    return null;
  }).finally(()=>{
    if(STATE._modelsPromise === p) STATE._modelsPromise = null;
    setModalRefreshBusy(false);
  });
  STATE._modelsPromise = p;
  return p;
}
function prewarmModelsCache(){
  if(STATE.modelsLoaded || STATE._modelsPromise) return;
  fetchModelsData(false).catch(()=>{});
}
async function refreshModelModalNow(){
  if(!STATE.modelsLoaded){
    document.getElementById('modalList').innerHTML = renderModalSkeleton('Refreshing live GPU servers & local cache...', 6);
  }
  await fetchModelsData(true);
  if(document.getElementById('modalBg')?.classList.contains('open') && !STATE._inSubView){
    if(STATE.modalTab === 'trending') loadTrendingModal();
    else renderModalList();
  }
}
async function openModelModal(initialTab='all'){
  STATE._inSubView = false;
  const bg = document.getElementById('modalBg');
  bg.classList.add('open');
  const tabBtn = document.querySelector(`#modalTabs button[data-tab="${initialTab}"]`) || document.querySelector('#modalTabs button');
  STATE.modalTab = initialTab;
  document.querySelectorAll('#modalTabs button').forEach(b=>b.classList.toggle('active', b === tabBtn));
  document.getElementById('hfSortSel').style.display = initialTab==='trending' ? 'inline-block' : 'none';
  setTimeout(()=>document.getElementById('modalSearch')?.focus(), 40);

  if(STATE.modelsLoaded && STATE.entries.length){
    if(STATE.hwMeta) document.getElementById('modalHwMeta').textContent = STATE.hwMeta;
    renderActiveHeroBar();
    if(initialTab === 'trending') loadTrendingModal();
    else renderModalList();
    // Stale-while-revalidate quietly in background without wiping list
    fetchModelsData(true).then(()=>{
      if(bg.classList.contains('open') && !STATE._inSubView && STATE.modalTab !== 'trending'){
        renderModalList();
      }
    });
    return;
  }

  document.getElementById('modalList').innerHTML = renderModalSkeleton('Scanning live GPU servers, local cache & benchmark rankings...', 6);
  await fetchModelsData(false);
  if(bg.classList.contains('open') && !STATE._inSubView){
    if(STATE.modalTab === 'trending') loadTrendingModal();
    else renderModalList();
  }
}
function closeModelModal(){
  STATE._inSubView = false;
  if(modalPollTimer){clearInterval(modalPollTimer); modalPollTimer=null;}
  document.getElementById('modalBg').classList.remove('open');
}
function setModalTab(t, btn){
  STATE._inSubView = false;
  STATE.modalTab=t;
  document.querySelectorAll('#modalTabs button').forEach(b=>b.classList.remove('active'));
  if(btn) btn.classList.add('active');
  document.getElementById('hfSortSel').style.display = t==='trending' ? 'inline-block' : 'none';
  if(t==='trending') loadTrendingModal();
  else renderModalList();
}
async function loadTrendingModal(){
  STATE._inSubView = false;
  const sort = document.getElementById('hfSortSel').value || 'trending';
  const list = document.getElementById('modalList');
  list.innerHTML = renderModalSkeleton(`Loading live HuggingFace GGUF scorecard (sorted by ${sort})...`, 6);
  try{
    const r = await fetch(`/api/trending?sort=${encodeURIComponent(sort)}&type=llm`, {headers:apiHeaders()});
    const d = await r.json();
    STATE.trendingResults = (d.results||[]).filter(x=>x.repo_id);
    if(STATE.modalTab === 'trending' && !STATE._inSubView) renderModalList();
  }catch(err){
    list.innerHTML = `<div class="launch-prog-card"><b style="color:var(--red)">HuggingFace Trending unavailable</b><div style="font-size:12px;color:var(--dim)">${esc(err?.message||'Offline or rate-limited')}</div><button class="btn" onclick="loadTrendingModal()">↻ Retry</button></div>`;
  }
}
function fmtNum(n){n=Number(n||0); return n>=1000000?(n/1e6).toFixed(1)+'M':(n>=1000?(n/1e3).toFixed(1)+'K':String(n));}
function isCurrentActive(e){
  if(!STATE.api_base || !e) return false;
  if(e.api_base && e.api_base.replace(/\/$/,'')===STATE.api_base.replace(/\/$/,'')) return true;
  return false;
}
function renderModelCard(e){
  const active = isCurrentActive(e);
  const loaded = !!e.loaded;
  const disk = !loaded && !!e.downloaded;
  const isRemote = e.tab==='Remote GPU' || e.tab==='Cloud API';
  const cls = 'm-item' + (loaded ? ' is-loaded' : (disk ? ' is-disk' : ''));
  const dotCls = loaded ? 'loaded' : (disk ? 'disk' : (isRemote ? 'cloud' : ''));
  const name = e.label || e.model || e.id;
  const chips = [];
  if(e.quant && e.quant!=='HF GGUF') chips.push(`<span class="m-chip">${esc(e.quant)}</span>`);
  if(e.size_str && e.size_str!=='—' && e.size_str!=='cloud') chips.push(`<span class="m-chip">${esc(e.size_str)}</span>`);
  if(e.has_vision) chips.push(`<span class="m-chip vision">Vision</span>`);
  if(e.tps_str && !e.tps_str.startsWith(':') && e.tps_str!=='live') chips.push(`<span class="m-chip">${esc(e.tps_str)}</span>`);
  const repo = e.repo_id || '';
  const payload = esc(JSON.stringify(e));
  let primaryBtn = '';
  let rowClick = '';
  if(active){
    primaryBtn = `<span class="badge green">● ACTIVE</span><button class="act-btn danger" onclick="event.stopPropagation();unloadLocalModel()">Unload</button>`;
    rowClick = `closeModelModal()`;
  } else if(loaded && e.api_base){
    primaryBtn = `<span class="badge green">${esc(e.badge||'● LOADED')}</span><button class="act-btn load" onclick="event.stopPropagation();selectModel(${payload})">Switch</button>`;
    rowClick = `selectModel(${payload})`;
  } else if(e.tab==='Downloaded' && repo){
    primaryBtn = `<span class="badge ${esc(e.badge_style||'cyan')}">${esc(e.badge||'✓ ON DISK')}</span><button class="act-btn gold" onclick="event.stopPropagation();launchLocalNow('${esc(repo)}','${esc(e.quant||'')}','${esc(e.verdict||'ok')}',${Number(e.size_gb||0)},true)">⚡ Load</button><button class="act-btn" onclick="event.stopPropagation();inspectQuants('${esc(repo)}')">Quants</button>`;
    rowClick = `launchLocalNow('${esc(repo)}','${esc(e.quant||'')}','${esc(e.verdict||'ok')}',${Number(e.size_gb||0)},true)`;
  } else if(e.tab==='Remote GPU'){
    const isMod = e.provider==='modal';
    primaryBtn = `<span class="badge ${esc(e.badge_style||'cyan')}">${esc(e.badge||'')}</span><button class="act-btn ${isMod?'modal-btn':'load'}" onclick="event.stopPropagation();selectModel(${payload})">Deploy</button>`;
    rowClick = `selectModel(${payload})`;
  } else if(e.tab==='Cloud API'){
    primaryBtn = `<span class="badge ${esc(e.badge_style||'dim')}">${esc(e.badge||'')}</span><button class="act-btn" onclick="event.stopPropagation();selectModel(${payload})">Connect</button>`;
    rowClick = `selectModel(${payload})`;
  } else if(repo){
    primaryBtn = `<span class="badge ${esc(e.badge_style||'dim')}">${esc(e.badge||'')}</span><button class="act-btn" onclick="event.stopPropagation();inspectQuants('${esc(repo)}')">Quants →</button>`;
    rowClick = `inspectQuants('${esc(repo)}')`;
  } else {
    primaryBtn = `<span class="badge ${esc(e.badge_style||'dim')}">${esc(e.badge||'')}</span>`;
    rowClick = `selectModel(${payload})`;
  }
  const sub = e.short_note || e.meta || '';
  return `<div class="${cls}" onclick="${rowClick}">`+
    `<div class="m-left"><span class="m-status-dot ${dotCls}"></span><div class="m-body">`+
    `<div class="m-id">${esc(name)}<div class="m-chips">${chips.join('')}</div></div>`+
    `<div class="m-meta">${esc(sub)}</div></div></div>`+
    `<div class="m-actions">${primaryBtn}</div></div>`;
}
function renderModalList(){
  STATE._inSubView = false;
  const q=document.getElementById('modalSearch').value.trim().toLowerCase(), list=document.getElementById('modalList');
  if(STATE.modalTab==='trending'){
    const dlSet = new Set((STATE.entries||[]).filter(e=>e.downloaded && e.repo_id).map(e=>e.repo_id.toLowerCase()));
    const rows = STATE.trendingResults.filter(x=>!q || x.repo_id.toLowerCase().includes(q));
    list.innerHTML = rows.map((x, idx)=>{
      const isDl = dlSet.has(x.repo_id.toLowerCase());
      return `<div class="m-item ${isDl?'is-disk':''}" onclick="inspectQuants('${esc(x.repo_id)}')">`+
        `<div class="m-left"><span class="m-status-dot ${isDl?'disk':''}"></span><div class="m-body">`+
        `<div class="m-id"><span class="m-chip">#${idx+1}</span> ${esc(x.repo_id)}${isDl?' <span class="badge cyan">✓ ON DISK</span>':''}</div>`+
        `<div class="m-meta">${x.is_moe?'MoE · ':''}${x.total_params_b?x.total_params_b+'B · ':''}Click to inspect quants &amp; score fit for your GPU</div></div></div>`+
        `<div class="m-actions"><span class="badge cyan">↓ ${fmtNum(x.downloads)}</span><span class="badge yellow">★ ${fmtNum(x.likes)}</span><button class="act-btn">Quants →</button></div></div>`;
    }).join('') || '<div style="color:var(--dim);padding:16px">No trending matches. Press Enter or click Search HF.</div>';
    return;
  }
  if(STATE.modalTab==='media'){
    list.innerHTML = STATE.mediaFit.filter(r=>!q || (r.alias+r.modality+r.notes).toLowerCase().includes(q)).map(r=>{
      const bc=r.verdict==='ok'?'green':(r.verdict==='warn'?'yellow':'red');
      return `<div class="m-item" onclick="openPanel('remote','Remote GPUs · No GPU Needed');closeModelModal()"><div class="m-left"><span class="m-status-dot cloud"></span><div class="m-body"><div class="m-id"><span class="m-chip">${esc(r.modality.toUpperCase())}</span> ${esc(r.alias)} <span class="m-chip">${esc(r.quant)}</span> <span class="m-chip">${r.size_gb}G</span></div><div class="m-meta">${esc(r.cloud_hint||r.runtime)} · ${esc(r.notes)}</div></div></div><div class="m-actions"><span class="badge ${bc}">${esc(r.fit_label)}</span></div></div>`;
    }).join('');
    return;
  }
  const matchQ = e => !q || (e.id+' '+(e.label||'')+' '+(e.repo_id||'')+' '+(e.quant||'')+' '+(e.meta||'')).toLowerCase().includes(q);
  if(STATE.modalTab==='downloaded'){
    const live = STATE.entries.filter(e=>e.tab==='Local' && e.loaded && matchQ(e));
    const disk = STATE.entries.filter(e=>e.tab==='Downloaded' && matchQ(e));
    let html = '';
    if(live.length) html += `<div class="m-sec"><span>Loaded in GPU Memory (${live.length})</span><span>Instant Chat</span></div>` + live.map(renderModelCard).join('');
    if(disk.length) html += `<div class="m-sec"><span>Downloaded on Disk (${disk.length})</span><span>0 Download · Auto-Evicts Old GPU Model</span></div>` + disk.map(renderModelCard).join('');
    list.innerHTML = html || '<div style="color:var(--dim);padding:18px;text-align:center">No downloaded GGUF models found in your local cache yet. Switch to <b>HF Trending</b> or search above to download one!</div>';
    return;
  }
  if(STATE.modalTab==='all'){
    const hf = STATE.hfResults.filter(matchQ);
    const live = STATE.entries.filter(e=>e.tab==='Local' && e.loaded && matchQ(e));
    const disk = STATE.entries.filter(e=>e.tab==='Downloaded' && matchQ(e));
    const pre = STATE.entries.filter(e=>e.tab==='Pre-Tested' && matchQ(e));
    let html = '';
    if(hf.length) html += `<div class="m-sec"><span>HuggingFace Search Results (${hf.length})</span><span>Click to score quants</span></div>` + hf.slice(0,15).map(renderModelCard).join('');
    if(live.length) html += `<div class="m-sec"><span>● Loaded in GPU Memory (${live.length})</span><span>Ready Now</span></div>` + live.map(renderModelCard).join('');
    if(disk.length) html += `<div class="m-sec"><span>✓ Downloaded on Disk (${disk.length})</span><span>Instant Load · Zero Download</span></div>` + disk.map(renderModelCard).join('');
    if(pre.length) html += `<div class="m-sec"><span>Verified Models Ranked for Your GPU (${pre.length})</span><span>4D Fit Score</span></div>` + pre.slice(0,32).map(renderModelCard).join('');
    list.innerHTML = html || '<div style="color:var(--dim);padding:16px">No matches — press <b>Enter</b> or click <b>Search HF</b> to search any HuggingFace repo or URL!</div>';
    return;
  }
  const pool=[...STATE.hfResults, ...STATE.entries];
  const filtered=pool.filter(e=>{
    if(STATE.modalTab==='gemma' && !(e.id.toLowerCase().includes('gemma')||(e.use_cases||[]).includes('gemma'))) return false;
    if(STATE.modalTab==='remote' && e.tab!=='Remote GPU') return false;
    if(STATE.modalTab==='cloud' && e.tab!=='Cloud API') return false;
    return matchQ(e);
  });
  list.innerHTML = filtered.slice(0,40).map(renderModelCard).join('') || '<div style="color:var(--dim);padding:16px">No matches — press <b>Enter</b> or click <b>Search HF</b>!</div>';
}
async function searchHFModal(){
  const q=document.getElementById('modalSearch').value.trim(); if(!q) return;
  const list=document.getElementById('modalList');
  const sbtn=document.getElementById('hfSearchBtn');
  STATE._inSubView = false;
  if(sbtn){sbtn.disabled=true; sbtn.innerHTML='<span class="lk-spin" style="width:12px;height:12px;border-width:2px;margin-right:6px;vertical-align:-2px;border-top-color:#090b10;border-color:rgba(9,11,16,0.22)"></span>Searching…';}
  list.innerHTML = renderModalSkeleton(`Searching HuggingFace GGUFs for "${q}"...`, 5);
  try{
    const r=await fetch(`/api/search?q=${encodeURIComponent(q)}&type=llm`,{headers:apiHeaders()});
    const d=await r.json();
    const dlSet = new Set((STATE.entries||[]).filter(e=>e.downloaded && e.repo_id).map(e=>e.repo_id.toLowerCase()));
    STATE.hfResults=(d.results||[]).filter(x=>x.repo_id).map(x=>({
      tab:'HuggingFace', provider:'huggingface', model:x.repo_id, repo_id:x.repo_id, label:x.repo_id,
      downloaded: dlSet.has(x.repo_id.toLowerCase()), loaded: false,
      id:`hf/${x.repo_id}`, badge:`↓${fmtNum(x.downloads)} ★${fmtNum(x.likes)}`, badge_style:'cyan',
      short_note:`Click to score every quant for your GPU / Modal / RunPod`
    }));
    STATE.modalTab='all';
    document.querySelectorAll('#modalTabs button').forEach(b=>b.classList.toggle('active', b.dataset.tab==='all'));
    document.getElementById('hfSortSel').style.display='none';
    renderModalList();
  }catch(err){
    list.innerHTML = `<div class="launch-prog-card"><b style="color:var(--red)">Search failed</b><div style="font-size:12px;color:var(--dim)">${esc(err?.message||'Network error')}</div><button class="btn" onclick="renderModalList()">← Back</button></div>`;
  }finally{
    if(sbtn){sbtn.disabled=false; sbtn.textContent='Search HF';}
  }
}
async function inspectQuants(repo){
  STATE._inSubView = true;
  const list=document.getElementById('modalList');
  list.innerHTML = renderModalSkeleton(`Scoring GGUF quants & checking local disk cache for ${repo}...`, 5);
  try{
    const r=await fetch(`/api/quants?repo=${encodeURIComponent(repo)}`,{headers:apiHeaders()});
    const s=await r.json(); const rows=s.rows||[];
    if(s.error){list.innerHTML=`<div class="card"><b style="color:var(--red)">Could not load ${esc(repo)}</b><div style="font-size:12px;color:var(--dim)">${esc(s.error)}</div><button class="btn" onclick="renderModalList()">← Back</button></div>`; return;}
    const visTag = s.mmproj_gb ? `<span class="m-chip vision">Vision +${s.mmproj_gb}G mmproj</span>` : '';
    let html=`<div style="display:flex;justify-content:space-between;align-items:center;gap:10px;padding:4px 2px 10px;border-bottom:1px solid var(--border);margin-bottom:6px"><div><b style="font-size:14px;color:#fff">${esc(repo)}</b><div style="display:flex;gap:6px;margin-top:4px;align-items:center"><span class="m-chip">${esc(s.chip||'GPU')} · ${s.budget_gb}G safe</span>${visTag}<span class="m-chip">${rows.length} quants</span></div></div><button class="act-btn" onclick="renderModalList()">← Back</button></div>`;
    html += rows.map(q=>{
      const bc=q.verdict==='ok'?'green':(q.verdict==='mmap'?'cyan':(q.verdict==='warn'?'yellow':'red'));
      const rec=s.recommended && s.recommended.quant===q.quant ? `<span class="badge yellow">★ BEST</span>` : '';
      const stBadge = q.loaded ? `<span class="badge green">● LOADED :${q.live_port||''}</span>` : (q.downloaded ? `<span class="badge cyan">✓ ON DISK</span>` : `<span class="m-chip">↓ Download</span>`);
      const localBtnLabel = q.loaded ? 'Switch' : (q.downloaded ? '⚡ Load' : 'Download & Load');
      const localBtnCls = q.downloaded ? 'gold' : 'load';
      const itemCls = 'm-item' + (q.loaded ? ' is-loaded' : (q.downloaded ? ' is-disk' : ''));
      const dotCls = q.loaded ? 'loaded' : (q.downloaded ? 'disk' : '');
      return `<div class="${itemCls}" style="cursor:default"><div class="m-left"><span class="m-status-dot ${dotCls}"></span><div class="m-body">`+
        `<div class="m-id">${esc(q.quant)} ${stBadge} ${rec}</div>`+
        `<div class="m-chips"><span class="m-chip">${q.size_gb}G</span><span class="m-chip">Peak ${q.peak_gb}G</span><span class="m-chip">${q.verdict==='over'?'Cloud':'~'+q.est_tps+' t/s'}</span><span class="m-chip">4D ${q.score_4d}/100</span></div>`+
        `<div class="m-meta">${esc(q.cloud_hint||'Fits locally — auto-evicts previous GPU model')}</div></div></div>`+
        `<div class="m-actions"><span class="badge ${bc}">${esc(q.fit_label)}</span>`+
        `<button class="act-btn ${localBtnCls}" onclick="launchLocalNow('${esc(repo)}','${esc(q.quant)}','${esc(q.verdict)}',${Number(q.total_gb||q.size_gb||0)},${q.downloaded?'true':'false'})">${localBtnLabel}</button>`+
        `<button class="act-btn modal-btn" onclick="selectModel({provider:'modal',model:'${esc(repo)}',quant:'${esc(q.quant)}'})">Modal</button>`+
        `<button class="act-btn" onclick="selectModel({provider:'runpod',model:'${esc(repo)}',quant:'${esc(q.quant)}'})">RunPod</button></div></div>`;
    }).join('');
    list.innerHTML=html;
  }catch(err){
    list.innerHTML=`<div class="launch-prog-card"><b style="color:var(--red)">Could not score quants</b><div style="font-size:12px;color:var(--dim)">${esc(err?.message||'Error')}</div><button class="btn" onclick="renderModalList()">← Back</button></div>`;
  }
}
async function selectModel(entry){
  STATE._inSubView = true;
  const list = document.getElementById('modalList');
  if(entry.provider==='modal' || entry.provider==='runpod'){
    list.innerHTML = `<div class="launch-prog-card"><b>Deploying ${esc(entry.model)} (${esc(entry.quant||'default')}) on ${esc(entry.provider.toUpperCase())}...</b><div class="prog-track"><div class="prog-fill indet"></div></div><div style="font-size:12px;color:var(--dim)">Serverless / remote GPU spin-up in progress...</div></div>`;
  }
  const r=await fetch('/api/select_model',{method:'POST',headers:apiHeaders({'Content-Type':'application/json'}),body:JSON.stringify(entry)});
  const d=await r.json();
  if(d.ok && d.api_base){
    STATE.model=d.model; STATE.api_base=d.api_base; updateModelPill(); closeModelModal();
    showToast(`✓ Connected to ${d.model}`, 'ok');
    return;
  }
  if(d.launch_cmd){
    list.innerHTML=
      `<div class="launch-prog-card"><b>Launch ${esc(entry.model)} (${esc(entry.quant||'')}) Locally</b><pre style="white-space:pre-wrap;font:11.5px var(--mono);color:#7dd3fc;margin:0;background:#070a10;padding:10px;border-radius:8px;border:1px solid var(--border)">${esc(d.launch_cmd)}</pre>`+
      `<div style="font-size:12px;color:var(--dim)">${(d.notes||[]).map(n=>'• '+esc(n)).join('<br>')}</div><div style="display:flex;gap:8px">`+
      (d.can_launch_local ? `<button class="btn gold" onclick="launchLocalNow('${esc(entry.model)}','${esc(entry.quant||'')}','${esc(entry.verdict||'ok')}',0,false)">⚡ Launch Local Now (Auto-Evict GPU)</button>` : '')+
      `<button class="btn" onclick="navigator.clipboard.writeText('${esc(d.launch_cmd)}');showToast('Copied launch command','ok')">Copy</button><button class="btn" onclick="renderModalList()">← Back</button></div></div>`;
    return;
  }
  const preview = d.code_preview || d.deploy_cmd || d.note || d.error || JSON.stringify(d, null, 2);
  list.innerHTML = `<div class="launch-prog-card"><b style="color:${d.ok?'var(--green)':'var(--gold)'}">${esc(entry.provider||'Model')} · ${esc(d.error || d.deploy_cmd || 'Ready')}</b><pre style="white-space:pre-wrap;max-height:320px;overflow:auto;font:11.5px var(--mono);color:#cbd5e1;margin:0;background:#070a10;padding:10px;border-radius:8px;border:1px solid var(--border)">${esc(preview)}</pre><div style="display:flex;gap:8px"><button class="btn" onclick="navigator.clipboard.writeText(${esc(JSON.stringify(d.deploy_cmd||preview))});showToast('Copied to clipboard','ok')">Copy</button><button class="btn" onclick="renderModalList()">← Back</button></div></div>`;
}
async function launchLocalNow(model, quant, verdict, expectedGb=0, alreadyOnDisk=false){
  STATE._inSubView = true;
  if(modalPollTimer){clearInterval(modalPollTimer); modalPollTimer=null;}
  const list = document.getElementById('modalList');
  const tStart = Date.now();
  let prevB = 0, prevT = Date.now(), sawDl = false;
  list.innerHTML = `<div class="swap-card">`+
    `<div class="swap-hdr"><b>⚡ Switching GPU to ${esc(model.split('/').pop())} (${esc(quant||'auto')})</b><span class="badge ${alreadyOnDisk?'cyan':'yellow'}">${alreadyOnDisk?'✓ ON DISK · FAST LOAD':'↓ HF DOWNLOAD'}</span></div>`+
    `<div class="swap-steps"><div class="swap-step active" id="ms1">1. Evict Old<span>Free GPU</span></div><div class="swap-step" id="ms2">2. GPU Drop<span>Reclaim RAM</span></div><div class="swap-step" id="ms3">3. ${alreadyOnDisk?'Load Disk':'Download'}<span>${esc(quant||'GGUF')}</span></div><div class="swap-step" id="ms4">4. Ready<span>Metal GPU</span></div></div>`+
    `<div class="prog-track"><div class="prog-fill indet" id="lpFill"></div></div>`+
    `<div id="lpText" style="font:500 12px var(--mono);color:#7dd3fc">Evicting previous GPU model &amp; starting llama-server...</div>`+
    `<div class="swap-gpu-row"><span id="lpGpuTxt">Probing live GPU...</span><div class="swap-gpu-bar"><div class="swap-gpu-fill" id="lpGpuBar" style="width:20%"></div></div></div></div>`;

  modalPollTimer = setInterval(async ()=>{
    try{
      refreshMonitor();
      const pr = await fetch(`/api/download_progress?repo=${encodeURIComponent(model)}`, {headers:apiHeaders()});
      const pd = await pr.json();
      const elS = Math.max(1, Math.round((Date.now() - tStart) / 1000));
      const fill = document.getElementById('lpFill'), txt = document.getElementById('lpText');
      if(!fill || !txt) return;
      const setSt = (i, cls) => { const el=document.getElementById('ms'+i); if(el) el.className='swap-step '+cls; };
      if(elS >= 1){ setSt(1,'done'); setSt(2, elS>=2?'done':'active'); setSt(3,'active'); }
      if(pd.bytes > 0){
        sawDl = true;
        const dt = Math.max(0.2, (Date.now() - prevT) / 1000);
        const mbps = prevB > 0 && pd.bytes >= prevB ? ((pd.bytes - prevB) / (1024*1024)) / dt : 0;
        prevB = pd.bytes; prevT = Date.now();
        const spd = mbps >= 0.2 ? ` · ${mbps.toFixed(1)} MB/s` : '';
        if(expectedGb > 0.1){
          const pct = Math.max(1, Math.min(99, Math.round((pd.gb / expectedGb) * 100)));
          fill.classList.remove('indet'); fill.style.width = pct + '%';
          txt.textContent = `Downloading ${quant}: ${pd.gb.toFixed(2)} / ${expectedGb.toFixed(2)} GB (${pct}%)${spd} · ${elS}s`;
        } else {
          txt.textContent = `Downloading ${quant}: ${pd.gb.toFixed(2)} GB${spd} · ${elS}s`;
        }
      } else {
        fill.classList.add('indet');
        txt.textContent = sawDl ? `Download complete — loading Metal/GPU layers (${elS}s)...` : (alreadyOnDisk ? `Evicted old model — loading ${quant} from disk onto GPU (${elS}s)...` : `Preparing download / loading onto GPU (${elS}s)...`);
      }
    }catch(_){}
  }, 800);

  try{
    const r=await fetch('/api/select_model',{method:'POST',headers:apiHeaders({'Content-Type':'application/json'}),body:JSON.stringify({provider:'local',model,quant,verdict,launch_now:true})});
    const d=await r.json();
    clearInterval(modalPollTimer); modalPollTimer=null;
    if(d.ok && d.api_base){
      STATE.model=d.model; STATE.api_base=d.api_base; updateModelPill(); refreshMonitor(); closeModelModal();
      showToast(`✓ Loaded ${d.model} on GPU`, 'ok');
    } else {
      list.innerHTML = `<div class="launch-prog-card"><b style="color:var(--red)">Launch failed</b><div style="font:12px var(--mono);color:#fecaca">${esc(d.error||'Could not start llama-server')}</div><button class="btn" onclick="renderModalList()">← Back</button></div>`;
    }
  }catch(err){
    clearInterval(modalPollTimer); modalPollTimer=null;
    list.innerHTML = `<div class="launch-prog-card"><b style="color:var(--red)">Launch error</b><div style="font:12px var(--mono);color:#fecaca">${esc(err.message)}</div><button class="btn" onclick="renderModalList()">← Back</button></div>`;
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// Wave 1.5: AnvilTerm-Inspired Floating Voice Pill + Live Streaming Transcript
// ═══════════════════════════════════════════════════════════════════════════
const LKV_LABELS = {
  'mlx:parakeet-v3': 'Local · Parakeet',
  'mlx:parakeet-v2': 'Local · Parakeet v2',
  'mlx:mlx-whisper-turbo': 'Local · MLX Whisper',
  'whisper_local': 'Local · Whisper',
  'gemini': 'Cloud · Gemini',
  'groq': 'Cloud · Groq',
  'openai': 'Cloud · OpenAI',
  'mistral_voxtral': 'Cloud · Mistral',
  'browser': 'Browser · Live',
};
let LKV_ACTIVE = false, LKV_STOPPING = false, LKV_START_T = 0, LKV_RAF = 0;
let LKV_STREAM = null, LKV_CTX = null, LKV_ANALYSER = null, LKV_FREQ = null, LKV_PROC = null;
let LKV_SAMPLES = [], LKV_SR = 48000, LKV_PREFIX = '', LKV_HAD_SPEECH = false, LKV_MAX_DB = -96;
let LKV_REC = null, LKV_SHOWN_FINAL = '', LKV_INTERIM = '', LKV_FINAL = '', LKV_PARTIAL_TIMER = null, LKV_BUSY = false;
let LKV_AVAIL = ['mlx:parakeet-v3', 'browser'];
let LKV_BARS = new Float32Array(48);
let LKV_USAGE = {total_usd: 0, cloud_seconds: 0, local_seconds: 0};

function getAnvilVoiceEngine(){
  return localStorage.getItem('lk-voice-engine') || document.getElementById('voiceBarEng')?.value || 'mlx:parakeet-v3';
}
function setAnvilVoiceEngine(eng){
  localStorage.setItem('lk-voice-engine', eng);
  const sel = document.getElementById('voiceBarEng');
  if(sel && [...sel.options].some(o => o.value === eng)) sel.value = eng;
  refreshAnvilVoiceChip();
}
function refreshAnvilVoiceChip(){
  const eng = getAnvilVoiceEngine();
  const chip = document.getElementById('lkVoiceChip');
  const lbl = document.getElementById('lkVoiceChipLbl');
  const costEl = document.getElementById('lkVoiceCost');
  const isCloud = ['gemini','groq','openai','mistral_voxtral'].includes(eng);
  if(lbl) lbl.textContent = LKV_LABELS[eng] || eng;
  if(chip){
    chip.classList.toggle('cloud', isCloud);
    chip.classList.toggle('live', eng === 'browser');
  }
  if(costEl){
    if(isCloud){
      const tot = Number(LKV_USAGE.total_usd || 0);
      costEl.textContent = tot > 0 ? `$${tot.toFixed(4)} this month` : '$0.0000 this month';
    } else {
      costEl.textContent = '$0.00 local';
    }
  }
}
async function refreshAnvilVoiceCapabilities(){
  try{
    const r = await fetch('/api/voice/config', {headers:apiHeaders()});
    const d = await r.json();
    if(d.usage) LKV_USAGE = d.usage;
    const avail = [];
    if(d.local?.mlx_audio_ready) avail.push('mlx:parakeet-v3');
    if(d.local?.whisper_cli && (d.local?.whisper_models||[]).length) avail.push('whisper_local');
    if(d.cloud_keys?.gemini) avail.push('gemini');
    if(d.cloud_keys?.groq) avail.push('groq');
    if(d.cloud_keys?.openai) avail.push('openai');
    if(d.cloud_keys?.mistral) avail.push('mistral_voxtral');
    if('SpeechRecognition' in window || 'webkitSpeechRecognition' in window) avail.push('browser');
    LKV_AVAIL = avail.length ? avail : ['browser'];
    if(!localStorage.getItem('lk-voice-engine') && LKV_AVAIL.length){
      setAnvilVoiceEngine(LKV_AVAIL[0]);
    } else {
      refreshAnvilVoiceChip();
    }
  }catch(_){refreshAnvilVoiceChip();}
}
async function cycleAnvilVoiceEngine(){
  await refreshAnvilVoiceCapabilities();
  const cur = getAnvilVoiceEngine();
  const idx = LKV_AVAIL.indexOf(cur);
  const nxt = LKV_AVAIL[(idx + 1) % LKV_AVAIL.length] || 'browser';
  setAnvilVoiceEngine(nxt);
  showToast(`Voice engine -> ${LKV_LABELS[nxt] || nxt}`, 'info');
}
function sizeAnvilWaveCanvas(){
  const cv = document.getElementById('lkVoiceWave');
  if(!cv) return;
  const dpr = window.devicePixelRatio || 1;
  const rect = cv.getBoundingClientRect();
  cv.width = Math.max(120, Math.round((rect.width || 220) * dpr));
  cv.height = Math.round(40 * dpr);
}
function lkVoiceShow(finalText, interimText){
  const ov = document.getElementById('lkVoiceOverlay'), tr = document.getElementById('lkVoiceTranscript');
  if(!ov || !tr) return;
  const fin = String(finalText || ''), intr = String(interimText || '');
  if(!fin && !intr) return;
  let finHtml;
  if(fin.startsWith(LKV_SHOWN_FINAL) && LKV_SHOWN_FINAL){
    finHtml = esc(LKV_SHOWN_FINAL) + (fin.length > LKV_SHOWN_FINAL.length ? `<span class="vt-word">${esc(fin.slice(LKV_SHOWN_FINAL.length))}</span>` : '');
  } else {
    finHtml = `<span class="vt-word">${esc(fin)}</span>`;
  }
  LKV_SHOWN_FINAL = fin;
  tr.innerHTML = `<span class="vt-final">${finHtml}</span>${intr ? `<span class="vt-interim">${esc(intr)}</span>` : ''}<span class="vt-caret"></span>`;
  ov.classList.add('has-text');
  tr.scrollTop = tr.scrollHeight;
  const ta = document.getElementById('prompt');
  if(ta){
    const combined = (fin + intr).trim();
    if(combined) ta.value = (LKV_PREFIX ? LKV_PREFIX + ' ' : '') + combined;
  }
}
function lkVoiceStatus(msg){
  const ov = document.getElementById('lkVoiceOverlay'), tr = document.getElementById('lkVoiceTranscript');
  if(!ov || !tr) return;
  LKV_SHOWN_FINAL = '';
  tr.innerHTML = `<span class="vt-interim">${esc(msg)}</span><span class="vt-caret"></span>`;
  ov.classList.add('has-text');
}
function drawAnvilWave(){
  if(!LKV_ACTIVE) return;
  const cv = document.getElementById('lkVoiceWave'), ov = document.getElementById('lkVoiceOverlay');
  if(!cv || !ov) return;
  const ctx = cv.getContext('2d');
  const w = cv.width, h = cv.height, dpr = window.devicePixelRatio || 1;
  ctx.clearRect(0, 0, w, h);
  const bars = LKV_BARS.length, gap = 3 * dpr;
  const barW = Math.max(2 * dpr, (w - (bars - 1) * gap) / bars);
  const t = performance.now() / 1000;
  let level = 0;
  if(LKV_ANALYSER && LKV_FREQ) LKV_ANALYSER.getByteFrequencyData(LKV_FREQ);
  for(let i = 0; i < bars; i++){
    const k = Math.abs(i - (bars - 1) / 2) / ((bars - 1) / 2);
    const idx = Math.floor(Math.pow(k, 1.4) * (LKV_FREQ ? LKV_FREQ.length * 0.55 : 0));
    const raw = LKV_FREQ ? LKV_FREQ[idx] / 255 : 0;
    const target = Math.max(raw * (1 - k * 0.35), 0.06 + 0.04 * Math.sin(t * 2.4 + i * 0.45));
    LKV_BARS[i] += (target - LKV_BARS[i]) * (target > LKV_BARS[i] ? 0.55 : 0.18);
    level += raw;
  }
  level = Math.min(1, (level / bars) * 2.2);
  ov.style.setProperty('--lvl', level.toFixed(3));
  const grad = ctx.createLinearGradient(0, 0, w, 0);
  grad.addColorStop(0, 'rgba(45,212,191,0.55)');
  grad.addColorStop(0.5, 'rgba(94,234,212,1)');
  grad.addColorStop(0.78, 'rgba(167,139,250,0.95)');
  grad.addColorStop(1, 'rgba(167,139,250,0.5)');
  ctx.fillStyle = grad;
  const cy = h / 2;
  for(let i = 0; i < bars; i++){
    const bh = Math.max(3 * dpr, LKV_BARS[i] * h * 0.92);
    const x = i * (barW + gap);
    ctx.beginPath();
    if(ctx.roundRect) ctx.roundRect(x, cy - bh / 2, barW, bh, barW / 2);
    else ctx.rect(x, cy - bh / 2, barW, bh);
    ctx.fill();
  }
  const el = (Date.now() - LKV_START_T) / 1000;
  const tm = document.getElementById('lkVoiceTimer');
  if(tm) tm.textContent = `${Math.floor(el / 60)}:${Math.floor(el % 60).toString().padStart(2, '0')}`;
  LKV_RAF = requestAnimationFrame(drawAnvilWave);
}
async function sendAnvilVoiceChunk(isFinal){
  const eng = getAnvilVoiceEngine();
  if(eng === 'browser' || !LKV_SAMPLES.length) return '';
  if(LKV_BUSY && !isFinal) return '';
  LKV_BUSY = true;
  const wavB64 = encodeWav16k(LKV_SAMPLES, LKV_SR);
  if(!wavB64){LKV_BUSY = false; return '';}
  try{
    const r = await fetch('/api/voice/transcribe', {
      method:'POST',
      headers:apiHeaders({'Content-Type':'application/json'}),
      body:JSON.stringify({data_b64:wavB64, ext:'wav', engine:eng}),
    });
    const d = await r.json();
    if(d.usage){LKV_USAGE = d.usage; refreshAnvilVoiceChip();}
    if(d.ok && d.text){
      lkVoiceShow(d.text, '');
      return d.text;
    } else if(d.silent && isFinal){
      showToast(d.error || 'Mic recorded silence — click orb to pick MacBook Microphone', 'err');
    } else if(!d.ok && isFinal && !LKV_FINAL && !LKV_INTERIM){
      showToast(d.error || 'Transcription error', 'err');
    }
  }catch(e){
    if(isFinal) showToast('Voice error: ' + e.message, 'err');
  }finally{LKV_BUSY = false;}
  return '';
}
async function startAnvilVoice(){
  if(LKV_ACTIVE || LKV_STOPPING) return;
  await refreshAnvilVoiceCapabilities();
  const ov = document.getElementById('lkVoiceOverlay'), btn = document.getElementById('talkBtn');
  if(!ov) return;
  try{
    const audioConstraint = SELECTED_MIC_ID
      ? {deviceId:{ideal:SELECTED_MIC_ID}, echoCancellation:true, noiseSuppression:true, autoGainControl:true}
      : {echoCancellation:true, noiseSuppression:true, autoGainControl:true};
    LKV_STREAM = await navigator.mediaDevices.getUserMedia({audio: audioConstraint});
  }catch(e){
    showToast('Microphone unavailable: ' + e.message, 'err');
    return;
  }
  LKV_ACTIVE = true;
  LKV_START_T = Date.now();
  LKV_SAMPLES = []; LKV_HAD_SPEECH = false; LKV_MAX_DB = -96;
  LKV_SHOWN_FINAL = ''; LKV_FINAL = ''; LKV_INTERIM = '';
  LKV_PREFIX = (document.getElementById('prompt')?.value || '').trim();
  LKV_BARS.fill(0);
  ov.classList.add('active');
  ov.classList.remove('busy', 'has-text');
  if(btn) btn.classList.add('active');
  refreshAnvilVoiceChip();
  sizeAnvilWaveCanvas();

  const AC = window.AudioContext || window.webkitAudioContext;
  LKV_CTX = new AC();
  if(LKV_CTX.state === 'suspended') await LKV_CTX.resume();
  LKV_SR = LKV_CTX.sampleRate || 48000;
  const src = LKV_CTX.createMediaStreamSource(LKV_STREAM);
  LKV_ANALYSER = LKV_CTX.createAnalyser();
  LKV_ANALYSER.fftSize = 128;
  LKV_FREQ = new Uint8Array(LKV_ANALYSER.frequencyBinCount);
  LKV_PROC = LKV_CTX.createScriptProcessor(4096, 1, 1);
  LKV_PROC.onaudioprocess = (ev) => {
    if(!LKV_ACTIVE) return;
    const ch = ev.inputBuffer.getChannelData(0);
    LKV_SAMPLES.push(new Float32Array(ch));
    let pk = 0; for(let i=0;i<ch.length;i+=8){const a=Math.abs(ch[i]); if(a>pk) pk=a;}
    const db = pk > 1e-6 ? 20*Math.log10(pk) : -96;
    if(db > LKV_MAX_DB) LKV_MAX_DB = db;
    if(db > -42) LKV_HAD_SPEECH = true;
  };
  src.connect(LKV_ANALYSER);
  LKV_ANALYSER.connect(LKV_PROC);
  LKV_PROC.connect(LKV_CTX.destination);
  drawAnvilWave();

  // Instant floating word-by-word captions via browser SpeechRecognition while talking
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if(SR){
    try{
      LKV_REC = new SR();
      LKV_REC.continuous = true; LKV_REC.interimResults = true; LKV_REC.lang = 'en-US';
      LKV_REC.onresult = (ev) => {
        let intr = '';
        for(let i = ev.resultIndex; i < ev.results.length; i++){
          const tr = ev.results[i][0].transcript;
          if(ev.results[i].isFinal) LKV_FINAL += tr + ' ';
          else intr += tr;
        }
        LKV_INTERIM = intr;
        lkVoiceShow(LKV_FINAL.trim(), intr ? (LKV_FINAL ? ' ' + intr : intr) : '');
      };
      LKV_REC.onend = () => { if(LKV_ACTIVE && LKV_REC){ try{LKV_REC.start();}catch(_){} } };
      LKV_REC.onerror = () => {};
      LKV_REC.start();
    }catch(_){LKV_REC = null;}
  }

  // Parallel local Parakeet MLX rolling preview every 1.6s when Parakeet/Whisper is active
  LKV_PARTIAL_TIMER = setInterval(() => {
    const eng = getAnvilVoiceEngine();
    if(LKV_ACTIVE && LKV_HAD_SPEECH && LKV_SAMPLES.length >= 4 && eng.startsWith('mlx:')){
      sendAnvilVoiceChunk(false);
    }
  }, 1600);
}
async function stopAnvilVoice(doTranscribe=true){
  if(!LKV_ACTIVE || LKV_STOPPING) return;
  LKV_STOPPING = true;
  LKV_ACTIVE = false;
  if(LKV_RAF){cancelAnimationFrame(LKV_RAF); LKV_RAF = 0;}
  if(LKV_PARTIAL_TIMER){clearInterval(LKV_PARTIAL_TIMER); LKV_PARTIAL_TIMER = null;}
  if(LKV_REC){try{LKV_REC.onend = null; LKV_REC.stop();}catch(_){} LKV_REC = null;}
  try{if(LKV_PROC) LKV_PROC.disconnect();}catch(_){}
  try{if(LKV_ANALYSER) LKV_ANALYSER.disconnect();}catch(_){}
  try{if(LKV_STREAM) LKV_STREAM.getTracks().forEach(t => t.stop());}catch(_){}
  try{if(LKV_CTX) await LKV_CTX.close();}catch(_){}
  LKV_PROC = null; LKV_ANALYSER = null; LKV_STREAM = null; LKV_CTX = null;

  const ov = document.getElementById('lkVoiceOverlay'), btn = document.getElementById('talkBtn');
  if(btn) btn.classList.remove('active');
  const eng = getAnvilVoiceEngine();
  let finalTxt = (LKV_FINAL + ' ' + LKV_INTERIM).trim();
  if(doTranscribe && eng !== 'browser' && LKV_SAMPLES.length){
    if(ov) ov.classList.add('busy');
    lkVoiceStatus(`Finalizing with ${LKV_LABELS[eng] || eng}...`);
    const hiAcc = await sendAnvilVoiceChunk(true);
    if(hiAcc) finalTxt = hiAcc;
  }
  LKV_SAMPLES = [];
  if(ov){ov.classList.remove('busy', 'active', 'has-text'); ov.style.setProperty('--lvl', '0');}
  const ta = document.getElementById('prompt');
  if(ta && finalTxt){
    ta.value = (LKV_PREFIX ? LKV_PREFIX + ' ' : '') + finalTxt;
    ta.focus();
    if(document.getElementById('handsFreeChk')?.checked && ta.value.trim()) sendChat();
  }
  LKV_STOPPING = false;
}
function toggleAnvilVoice(){
  if(LKV_ACTIVE) stopAnvilVoice(true);
  else startAnvilVoice();
}
// Override Option+Space hotkey to launch the AnvilTerm-style floating voice pill!
window.addEventListener('keydown', e => {
  if(e.altKey && e.code === 'Space' && !e.repeat){
    e.preventDefault(); e.stopImmediatePropagation();
    toggleAnvilVoice();
  }
}, true);

// ═══════════════════════════════════════════════════════════════════════════
// Wave 1.5: Lovable-Style Compute Onboarding, Benchmark & BYOC Cloud Deploy
// ═══════════════════════════════════════════════════════════════════════════
let CMP_DATA = null, CMP_TARGET = 'local';

function openComputeModal(){
  const m = document.getElementById('computeModal');
  if(!m) return;
  m.classList.add('open');
  const mx = document.getElementById('cmpMatrix');
  if(mx && !CMP_DATA){
    mx.innerHTML = Array.from({length:4}, ()=>`<div class="cmp-skel"><div class="m-skel-bar" style="width:55%"></div><div class="m-skel-bar sub" style="width:82%"></div><div class="m-skel-bar sub" style="width:65%"></div></div>`).join('');
  }
  runComputeBenchmarkUI();
}
function closeComputeModal(){
  document.getElementById('computeModal')?.classList.remove('open');
}
async function refreshComputePill(){
  try{
    const r = await fetch('/api/compute/profile', {headers:apiHeaders()});
    const d = await r.json();
    const pill = document.getElementById('computePill'), lbl = document.getElementById('computePillLbl');
    if(!pill || !lbl) return;
    const t = d.profile?.target || 'local';
    const ram = Math.round(d.hardware?.total_ram_gb || 0);
    const map = {
      local: `Local · ${ram ? ram + ' GB' : 'Mac'}`,
      hybrid: `Hybrid · ${(d.profile?.cloud_provider||'Modal').toUpperCase()}`,
      modal: 'Modal · Serverless',
      runpod: 'RunPod · GPU Pod',
    };
    lbl.textContent = map[t] || 'Local Mac';
    pill.classList.toggle('cloud', t !== 'local');
  }catch(_){}
}
async function runComputeBenchmarkUI(){
  const btn = document.getElementById('cmpBenchBtn');
  if(btn) btn.textContent = '⏳ Benchmarking...';
  try{
    const r = await fetch('/api/compute/benchmark', {headers:apiHeaders()});
    const d = await r.json();
    CMP_DATA = d;
    const ban = document.getElementById('cmpBanner');
    const vt = document.getElementById('cmpVerdictTitle'), vs = document.getElementById('cmpVerdictSub'), vb = document.getElementById('cmpVerdictBadge');
    if(vt) vt.textContent = d.headline || 'Benchmark complete';
    if(vs) vs.textContent = d.subline || '';
    if(ban) ban.classList.toggle('warn', d.verdict === 'cloud_recommended');
    if(vb){
      vb.className = 'badge ' + (d.verdict === 'cloud_recommended' ? 'yellow' : 'green');
      vb.textContent = d.verdict === 'cloud_recommended' ? '☁ Cloud Recommended' : `✓ Local Ready (${d.elapsed_ms||0}ms)`;
    }
    const hdr = document.getElementById('cmpHdrSub');
    if(hdr && d.hardware){
      hdr.textContent = `${d.hardware.chip} · ${d.hardware.total_ram_gb} GB RAM · ${d.hardware.gpu_budget_gb} GB GPU Budget · ${d.disk_free_gb} GB Disk Free`;
    }
    const mx = document.getElementById('cmpMatrix');
    if(mx && Array.isArray(d.modalities)){
      const stLabel = {runnable:'✓ Local Ready', safe_swap:'⚡ Safe GPU Swap', cloud_needed:'☁ Offload Cloud'};
      mx.innerHTML = d.modalities.map(m => `
        <div class="cmp-mod" title="${esc(m.reason||'')}">
          <b>${esc(m.label)}</b>
          <div class="cm-m">${esc(m.model)}</div>
          <span class="cm-st ${esc(m.status)}">${stLabel[m.status]||esc(m.status)}</span>
          <div class="cm-m">Local: ${esc(m.eta_local)}</div>
          <div class="cm-m" style="color:#7dd3fc">Cloud: ${esc(m.eta_cloud)}</div>
        </div>
      `).join('');
    }
    const curTarget = d.profile?.target === 'hybrid' ? (d.profile?.cloud_provider || 'modal') : (d.profile?.target || d.recommended_target || 'local');
    pickComputeTarget(curTarget);
    if(d.profile?.all_in_one_url && document.getElementById('cmpConnectUrl')){
      document.getElementById('cmpConnectUrl').value = d.profile.all_in_one_url;
    }
  }catch(e){
    showToast('Benchmark failed: ' + e.message, 'err');
  }finally{
    if(btn) btn.textContent = '⚡ Re-Run Benchmark';
  }
}
function pickComputeTarget(t){
  CMP_TARGET = t || 'local';
  document.querySelectorAll('#computeModal .cmp-card').forEach(c => c.classList.toggle('selected', c.dataset.target === CMP_TARGET));
  const loc = document.getElementById('cmpLocalConfirm'), cld = document.getElementById('cmpCloudFlow');
  if(loc) loc.style.display = (CMP_TARGET === 'local') ? 'flex' : 'none';
  if(cld) cld.style.display = (CMP_TARGET === 'local') ? 'none' : 'flex';
  if(CMP_TARGET === 'local') return;

  const titles = {modal:'2. Bring Your Own Modal Token', runpod:'2. Bring Your Own RunPod API Key'};
  const placeholders = {
    modal: 'Paste token_id:token_secret (from modal.com/settings) or click Verify if CLI logged in',
    runpod: 'Paste RunPod API key (rpa_...)',
  };
  document.getElementById('cmpByocTitle').textContent = titles[CMP_TARGET] || '2. Credentials';
  document.getElementById('cmpCredInput').placeholder = placeholders[CMP_TARGET] || 'Paste API key...';
  const plBtn = document.getElementById('cmpPartnerLinkBtn');
  if(plBtn){
    const links = CMP_DATA?.partner_links || {};
    plBtn.href = links[CMP_TARGET] || (CMP_TARGET === 'runpod' ? 'https://www.runpod.io/console/signup' : 'https://modal.com/signup');
    plBtn.textContent = CMP_TARGET === 'runpod' ? '↗ Get RunPod API Key' : '↗ Get $30/mo Free Modal Credits';
  }
  const hasCred = !!(CMP_DATA?.credentials && CMP_DATA.credentials[CMP_TARGET]);
  const cb = document.getElementById('cmpCredBadge');
  if(cb){
    cb.className = 'badge ' + (hasCred ? 'green' : 'dim');
    cb.textContent = hasCred ? '✓ Saved (0600) — click Verify to test live' : 'Not saved yet · chmod 0600';
  }
  document.getElementById('cmpCredMsg').textContent = '';
}
async function activateLocalComputeUI(){
  await fetch('/api/compute/profile', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({target:'local', onboarding_done:true})});
  refreshComputePill();
  closeComputeModal();
  showToast('✓ Using This Mac locally ($0.00 · Safe GPU Swap enabled)', 'ok');
}
async function verifyComputeCredUI(){
  const btn = document.getElementById('cmpVerifyBtn'), msg = document.getElementById('cmpCredMsg'), cb = document.getElementById('cmpCredBadge');
  const secret = document.getElementById('cmpCredInput')?.value.trim() || '';
  if(btn) btn.textContent = 'Verifying...';
  try{
    const r = await fetch('/api/compute/credentials/verify', {
      method:'POST',
      headers:apiHeaders({'Content-Type':'application/json'}),
      body:JSON.stringify({provider:CMP_TARGET, secret}),
    });
    const d = await r.json();
    if(d.ok){
      document.getElementById('cmpCredInput').value = '';
      if(CMP_DATA?.credentials) CMP_DATA.credentials[CMP_TARGET] = true;
      if(cb){cb.className='badge green'; cb.textContent = d.verified ? '✓ Verified Live (0600)' : '✓ Saved (0600)';}
      if(msg){msg.style.color='#6ee7b7'; msg.textContent = d.message || 'Verified!';}
      showToast(d.message || 'Credentials verified', 'ok');
    } else {
      if(cb){cb.className='badge red'; cb.textContent='Verification failed';}
      if(msg){msg.style.color='#fca5a5'; msg.textContent = d.error || 'Failed to verify credentials';}
    }
  }catch(e){
    if(msg){msg.style.color='#fca5a5'; msg.textContent = 'Error: ' + e.message;}
  }finally{
    if(btn) btn.textContent = 'Verify & Save (0600)';
  }
}
async function deployComputeStackUI(dryRun){
  const out = document.getElementById('cmpDeployOut'), btn = document.getElementById('cmpDeployBtn');
  const mode = document.getElementById('cmpDeployMode')?.value || 'all';
  const budget = document.getElementById('cmpBudgetSel')?.value || '1h';
  const max_usd = parseFloat(document.getElementById('cmpUsdSel')?.value || '1.0');
  if(out){out.style.display='block'; out.textContent = `${dryRun?'Building plan':'Deploying'} ${CMP_TARGET.toUpperCase()} (${mode})...`;}
  if(!dryRun && btn) btn.textContent = '⏳ Deploying...';
  try{
    const r = await fetch('/api/compute/deploy', {
      method:'POST',
      headers:apiHeaders({'Content-Type':'application/json'}),
      body:JSON.stringify({provider:CMP_TARGET, mode, budget, max_usd, dry_run:!!dryRun}),
    });
    const d = await r.json();
    if(out) out.textContent = d.note || d.deploy_cmd || d.error || JSON.stringify(d, null, 2);
    if(d.ok && !dryRun){
      refreshComputePill();
      showToast(`✓ ${CMP_TARGET.toUpperCase()} stack deployed!`, 'ok');
    }
  }catch(e){
    if(out) out.textContent = 'Deploy error: ' + e.message;
  }finally{
    if(!dryRun && btn) btn.textContent = '🚀 1-Click Deploy Stack';
  }
}
async function connectComputeUrlUI(){
  const url = document.getElementById('cmpConnectUrl')?.value.trim() || '';
  const mode = document.getElementById('cmpDeployMode')?.value || 'all';
  if(!url){showToast('Paste your live https://... tunnel URL first', 'err'); return;}
  try{
    const r = await fetch('/api/compute/connect', {
      method:'POST',
      headers:apiHeaders({'Content-Type':'application/json'}),
      body:JSON.stringify({url, provider:CMP_TARGET, mode}),
    });
    const d = await r.json();
    if(d.ok){
      if(d.api_base){STATE.api_base = d.api_base; STATE.model = d.model || STATE.model; updateModelPill();}
      refreshComputePill();
      showToast(d.message || 'Connected remote compute!', 'ok');
      closeComputeModal();
    } else {
      showToast(d.error || 'Connection failed', 'err');
    }
  }catch(e){showToast('Connect error: ' + e.message, 'err');}
}

// ═══════════════════════════════════════════════════════════════════════════
// Secure Home Cloud Host (`lk serve`) & Client Connect (`lk connect`) Modal
// ═══════════════════════════════════════════════════════════════════════════
function switchRemoteHostTab(tab){
  const isHost = tab !== 'client';
  const ph = document.getElementById('rmPaneHost'), pc = document.getElementById('rmPaneClient');
  const th = document.getElementById('rmTabHost'), tc = document.getElementById('rmTabClient');
  if(ph) ph.style.display = isHost ? 'flex' : 'none';
  if(pc) pc.style.display = isHost ? 'none' : 'flex';
  if(th) th.className = isHost ? 'btn primary' : 'btn';
  if(tc) tc.className = isHost ? 'btn' : 'btn primary';
}
function openTunnelModal(tab){
  document.getElementById('tunnelModal')?.classList.add('open');
  if(tab) switchRemoteHostTab(tab);
  refreshTunnelStatus(false);
}
function closeTunnelModal(){
  document.getElementById('tunnelModal')?.classList.remove('open');
}
function renderRemoteHostState(payload){
  const host = payload?.host || payload || {};
  const client = payload?.client || {};
  const box = document.getElementById('tunnelStatusBox'), err = document.getElementById('tunnelErrBox');
  const stopB = document.getElementById('tunnelStopBtn'), startB = document.getElementById('tunnelStartBtn');
  const pill = document.getElementById('phonePill');
  const scopeSel = document.getElementById('rmHostScopeSel');
  if(scopeSel && host.scope) scopeSel.value = host.scope;
  if(pill){
    const isLive = !!host.running || !!client.connected;
    pill.classList.toggle('live', isLive);
    pill.textContent = host.running ? '🟢 Host Live' : (client.connected ? '🖥 Home Linked' : '🌐 Remote');
  }
  if(host.running && (host.public_url || host.paired_url)){
    if(box) box.style.display = 'flex';
    if(err) err.style.display = 'none';
    if(stopB) stopB.style.display = 'inline-block';
    if(startB) startB.textContent = 'Restart Host';
    const sb = document.getElementById('rmScopeBadge');
    if(sb) sb.textContent = host.scope === 'managed' ? 'MANAGED SANDBOX' : 'COMPUTE-ONLY (403 FILES)';
    const lb = document.getElementById('tunnelLiveLbl');
    if(lb) lb.textContent = `✓ Live via ${host.provider || 'tunnel'} · Key ${host.key_fingerprint || ''}`;
    const cc = document.getElementById('rmConnectCmdOut'); if(cc) cc.value = host.connect_cmd || '';
    const ob = document.getElementById('rmOpenAiBaseOut'); if(ob) ob.value = host.openai_base || '';
    const ak = document.getElementById('rmApiKeyOut'); if(ak) ak.value = host.api_key || '';
    const qrWrap = document.getElementById('rmPhoneQrWrap');
    if(qrWrap){
      const showQr = host.scope === 'managed' && !!host.paired_url;
      qrWrap.style.display = showQr ? 'flex' : 'none';
      if(showQr){
        const qr = document.getElementById('tunnelQrBox'); if(qr) qr.innerHTML = host.qr_svg || '';
        const uo = document.getElementById('tunnelUrlOut'); if(uo) uo.value = host.paired_url || '';
      }
    }
  } else {
    if(box) box.style.display = 'none';
    if(stopB) stopB.style.display = 'none';
    if(startB) startB.textContent = '⚡ Start Secure Host';
  }
  const ban = document.getElementById('rmClientConnectedBanner');
  const dbtn = document.getElementById('rmClientDisconnectBtn');
  const uin = document.getElementById('rmClientUrlIn');
  if(client && client.connected && client.url){
    if(ban){
      ban.style.display = 'block';
      ban.textContent = `● Connected to ${client.chip || 'Home Server'} (${client.model || 'LLM'}) · ${client.url} · mode: ${client.mode || 'compute'}`;
    }
    if(dbtn) dbtn.style.display = 'inline-block';
    if(uin && !uin.value) uin.value = client.url;
  } else {
    if(ban) ban.style.display = 'none';
    if(dbtn) dbtn.style.display = 'none';
  }
}
function renderTunnelState(d){ renderRemoteHostState({host: d}); }
async function refreshTunnelStatus(silent){
  try{
    const r = await fetch('/api/remote_host/status', {headers:apiHeaders()});
    const d = await r.json();
    renderRemoteHostState(d);
  }catch(_){}
}
async function startTunnelUI(){
  const prov = document.getElementById('tunnelProvSel')?.value || 'cloudflare';
  const scope = document.getElementById('rmHostScopeSel')?.value || 'compute';
  const btn = document.getElementById('tunnelStartBtn'), err = document.getElementById('tunnelErrBox');
  if(btn) btn.textContent = '⏳ Starting...';
  if(err) err.style.display = 'none';
  try{
    const r = await fetch('/api/remote_host/start', {
      method:'POST',
      headers:apiHeaders({'Content-Type':'application/json'}),
      body:JSON.stringify({provider:prov, scope}),
    });
    const d = await r.json();
    if(d.ok){
      if(d.session_token) TOKEN = d.session_token;
      await refreshTunnelStatus(false);
      showToast(`✓ Secure Host live (${scope.toUpperCase()} · ${d.provider})`, 'ok');
    } else {
      if(err){err.style.display='block'; err.textContent = d.error || 'Could not start secure host';}
      if(btn) btn.textContent = '⚡ Start Secure Host';
    }
  }catch(e){
    if(err){err.style.display='block'; err.textContent = e.message;}
    if(btn) btn.textContent = '⚡ Start Secure Host';
  }
}
async function stopTunnelUI(){
  await fetch('/api/remote_host/stop', {method:'POST', headers:apiHeaders()});
  await refreshTunnelStatus(false);
  showToast('Remote host stopped', 'info');
}
async function rotateHostKeyUI(){
  try{
    const r = await fetch('/api/remote_host/rotate', {method:'POST', headers:apiHeaders()});
    const d = await r.json();
    if(d.ok){
      if(d.key) TOKEN = d.key;
      await refreshTunnelStatus(false);
      showToast('✓ Old API keys revoked — new 256-bit key minted!', 'ok');
    }
  }catch(e){showToast('Rotate error: ' + e.message, 'err');}
}
async function connectRemoteHostUI(){
  const url = document.getElementById('rmClientUrlIn')?.value.trim() || '';
  const api_key = document.getElementById('rmClientKeyIn')?.value.trim() || '';
  const managed = !!document.getElementById('rmClientManagedChk')?.checked;
  const msg = document.getElementById('rmClientMsg'), btn = document.getElementById('rmClientConnectBtn');
  if(!url || !api_key){if(msg){msg.style.color='#fca5a5'; msg.textContent='Enter both Home Server URL and API key (lk_sk_...).';} return;}
  if(btn) btn.textContent = '⏳ Connecting...';
  try{
    const r = await fetch('/api/remote_host/connect', {
      method:'POST',
      headers:apiHeaders({'Content-Type':'application/json'}),
      body:JSON.stringify({url, api_key, managed}),
    });
    const d = await r.json();
    if(d.ok){
      document.getElementById('rmClientKeyIn').value = '';
      STATE.api_base = d.api_base || STATE.api_base;
      STATE.model = d.model || STATE.model;
      updateModelPill();
      await refreshTunnelStatus(false);
      if(msg){msg.style.color='#6ee7b7'; msg.textContent = '✓ ' + (d.message || 'Connected!');}
      showToast(d.message || 'Connected to Home Mac!', 'ok');
    } else {
      if(msg){msg.style.color='#fca5a5'; msg.textContent = d.error || 'Connection failed';}
    }
  }catch(e){
    if(msg){msg.style.color='#fca5a5'; msg.textContent = 'Error: ' + e.message;}
  }finally{
    if(btn) btn.textContent = '⚡ Connect to Home Mac';
  }
}
async function disconnectRemoteHostUI(){
  await fetch('/api/remote_host/disconnect', {method:'POST', headers:apiHeaders()});
  await refreshTunnelStatus(false);
  showToast('Disconnected from Home Server', 'info');
}
function copyFieldText(id, toastMsg){
  const v = document.getElementById(id)?.value || '';
  if(!v) return;
  navigator.clipboard.writeText(v).then(() => showToast(toastMsg || 'Copied!', 'ok'));
}
function copyTunnelUrl(){ copyFieldText('tunnelUrlOut', 'Paired phone link copied!'); }

// ═══════════════════════════════════════════════════════════════════════════
// Wave 2: Codex-App-Style Plugins, 1-Tap Connectors, Cross-Agent Skills & MCP Apps
// ═══════════════════════════════════════════════════════════════════════════
let PLG_STORE = null, MCP_APP_SERVER = '', MCP_APP_URI = '';

function openPluginsStore(tab='connectors'){
  document.getElementById('pluginsModal')?.classList.add('open');
  const btn = document.querySelector(`#plgTabs .plg-tab[data-ptab="${tab}"]`);
  setPluginsTab(tab, btn);
}
function closePluginsStore(){
  document.getElementById('pluginsModal')?.classList.remove('open');
}
function setPluginsTab(tab, btn){
  document.querySelectorAll('#plgTabs .plg-tab').forEach(b => b.classList.toggle('active', b === btn));
  ['connectors','mcps','skills','import','export','studio'].forEach(k => {
    const el = document.getElementById('plg-pane-' + k);
    if(el) el.style.display = (k === tab ? 'block' : 'none');
  });
  if(tab === 'connectors' || tab === 'mcps') loadMcpStoreUI();
  if(tab === 'skills') loadCrossAgentSkills();
  if(tab === 'import') loadHostAgentPlugins();
  if(tab === 'export') loadExportTargetsUI();
  if(tab === 'studio') loadStudioProUI();
}
async function loadMcpStoreUI(){
  const grid = document.getElementById('connectorsGrid');
  if(grid && !PLG_STORE){
    grid.innerHTML = Array.from({length:6}, ()=>`<div class="plg-skel"><div class="m-skel-bar" style="width:58%"></div><div class="m-skel-bar sub" style="width:90%"></div><div class="m-skel-bar sub" style="width:70%"></div><div class="m-skel-pill" style="width:110px;margin-top:4px"></div></div>`).join('');
  }
  try{
    const r = await fetch('/api/mcp/store', {headers:apiHeaders()});
    PLG_STORE = await r.json();
    const dl = PLG_STORE.dynamic_loading || {};
    const b = document.getElementById('dynSavedBadge');
    if(b) b.textContent = `Dynamic Lazy MCP · ${dl.total_cached_tools||0} tools indexed · ~${dl.prompt_tokens_saved_est||0} tok saved · ${dl.live_subprocesses||0} live`;
    renderConnectorsGrid();
    renderDynamicMcpsList();
  }catch(e){showToast('Failed to load MCP store: ' + e.message, 'err');}
}
function renderConnectorsGrid(){
  const grid = document.getElementById('connectorsGrid');
  if(!grid || !PLG_STORE) return;
  const q = (document.getElementById('connSearch')?.value || '').trim().toLowerCase();
  const rows = (PLG_STORE.curated || []).filter(c => !q || `${c.name} ${c.category} ${c.description} ${c.id}`.toLowerCase().includes(q));
  grid.innerHTML = rows.map(c => {
    const appUri = (c.mcp_apps && c.mcp_apps[0] && c.mcp_apps[0].uri) || (c.id === 'localkoder-models' ? 'ui://localkoder/model-studio.html' : (c.id === 'openlocalvideos' ? 'ui://openlocalvideos/studio.html' : ''));
    const statusPill = c.installed
      ? `<span class="badge green">${c.enabled ? '✓ Connected' : 'Paused'}${c.tool_count ? ' · ' + c.tool_count + ' tools' : ''}</span>`
      : `<span class="badge dim">${esc(c.badge || c.category)}</span>`;
    const keyInput = c.needs_key && !c.key_saved
      ? `<input id="ckey-${esc(c.id)}" type="password" placeholder="Paste ${esc(c.key_slot)} key (saved 0600)..." style="background:#0b0d14;color:#f8fafc;border:1px solid var(--border);border-radius:7px;padding:5px 8px;font:11.5px var(--mono)" />`
      : '';
    return `<div class="plg-card ${c.installed && c.enabled ? 'on' : ''}">
      <div class="plg-row"><span class="plg-name">${esc(c.name)}</span>${statusPill}</div>
      <div class="plg-desc">${esc(c.description)}</div>
      ${keyInput}
      <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:2px">
        ${c.installed
          ? `<button class="btn" onclick="probeDynamicMcpUI(${esc(JSON.stringify(c.id))})">⚡ Discover Tools</button>
             <button class="btn" onclick="toggleDynamicMcpUI(${esc(JSON.stringify(c.id))},${!c.enabled})">${c.enabled ? 'Pause' : 'Enable'}</button>
             ${c.mcp_app && appUri ? `<button class="btn primary" onclick="openMcpAppModal(${esc(JSON.stringify(c.id))},${esc(JSON.stringify(appUri))},${esc(JSON.stringify(c.name))})">Open App</button>` : ''}`
          : `<button class="btn primary" onclick="installConnectorUI(${esc(JSON.stringify(c.id))})">+ 1-Tap Install</button>`}
      </div>
    </div>`;
  }).join('');
}
async function installConnectorUI(id){
  const secret = document.getElementById('ckey-' + id)?.value.trim() || '';
  showToast(`Installing ${id}...`, 'info');
  const r = await fetch('/api/mcp/connector', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({id, secret, probe: id === 'localkoder-models' || id === 'openlocalvideos' || id === 'blender'})});
  const d = await r.json();
  if(d.ok){showToast(`✓ Installed ${id} (lazy-loaded)`, 'ok'); loadMcpStoreUI();}
  else showToast(d.error || 'Install failed', 'err');
}
function toggleCustomMcpFields(){
  const tr = document.getElementById('dynMcpTr')?.value || 'stdio';
  const cmd = document.getElementById('dynMcpCmd');
  if(cmd) cmd.placeholder = tr === 'http' ? 'https://mcp.example.com/mcp (Streamable HTTP)' : 'npx -y @modelcontextprotocol/server-...';
}
async function addCustomDynamicMcpUI(){
  const name = document.getElementById('dynMcpName')?.value.trim() || '';
  const tr = document.getElementById('dynMcpTr')?.value || 'stdio';
  const raw = document.getElementById('dynMcpCmd')?.value.trim() || '';
  const token = document.getElementById('dynMcpTok')?.value.trim() || '';
  if(!name || !raw){showToast('Enter server name and command or URL', 'err'); return;}
  const payload = tr === 'http' ? {name, transport:'http', url:raw, token} : (() => { const pts = raw.split(/\s+/); return {name, transport:'stdio', command:pts[0], args:pts.slice(1)}; })();
  const r = await fetch('/api/mcp/custom', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify(payload)});
  const d = await r.json();
  if(d.ok){
    document.getElementById('dynMcpName').value=''; document.getElementById('dynMcpCmd').value=''; document.getElementById('dynMcpTok').value='';
    showToast(`✓ Added ${d.id} — probing tools...`, 'ok');
    await probeDynamicMcpUI(d.id);
  } else showToast(d.error || 'Failed', 'err');
}
function renderDynamicMcpsList(){
  const box = document.getElementById('dynamicMcpsList');
  if(!box || !PLG_STORE) return;
  const rows = PLG_STORE.servers || [];
  if(!rows.length){box.innerHTML = '<div style="font-size:12px;color:var(--dim)">No MCP servers configured yet. Install any connector in 1 tap from the first tab!</div>'; return;}
  box.innerHTML = rows.map(s => `
    <div class="plg-card ${s.enabled ? 'on' : ''}">
      <div class="plg-row">
        <div style="min-width:0"><b class="plg-name">${esc(s.id)}</b> <span class="badge dim">${esc(s.transport)}</span> <span class="badge ${s.live?'green':'cyan'}">${s.live?'● Live':'Lazy (0 RAM)'}</span></div>
        <div style="display:flex;gap:6px;flex-wrap:wrap">
          ${(s.mcp_apps||[]).map(a => `<button class="btn primary" onclick="openMcpAppModal(${esc(JSON.stringify(s.id))},${esc(JSON.stringify(a.uri))},${esc(JSON.stringify(a.name||s.id))})">App: ${esc(a.name||'UI')}</button>`).join('')}
          <button class="btn" onclick="probeDynamicMcpUI(${esc(JSON.stringify(s.id))})">Probe (${s.tool_count} tools)</button>
          <button class="btn" onclick="toggleDynamicMcpUI(${esc(JSON.stringify(s.id))},${!s.enabled})">${s.enabled?'Pause':'Enable'}</button>
          <button class="btn danger" onclick="removeDynamicMcpUI(${esc(JSON.stringify(s.id))})">Remove</button>
        </div>
      </div>
      <div style="font:11px var(--mono);color:var(--dim);overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(s.url || [s.command, ...(s.args||[])].join(' '))}</div>
    </div>
  `).join('');
}
async function probeDynamicMcpUI(id){
  showToast(`Lazy-probing ${id}...`, 'info');
  const r = await fetch('/api/mcp/probe', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({server:id})});
  const d = await r.json();
  if(d.ok){showToast(`✓ ${id}: ${d.tool_count} tools, ${d.mcp_app_count} MCP App(s)`, 'ok'); loadMcpStoreUI();}
  else showToast(`${id}: ${d.error || 'probe failed'}`, 'err');
}
async function toggleDynamicMcpUI(id, enabled){
  await fetch('/api/mcp/toggle', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({id, enabled})});
  loadMcpStoreUI();
}
async function removeDynamicMcpUI(id){
  await fetch('/api/mcp/toggle', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({id, remove:true})});
  loadMcpStoreUI();
}
async function loadCrossAgentSkills(){
  const q = document.getElementById('skSearch')?.value.trim() || '';
  const src = document.getElementById('skSourceSel')?.value || '';
  const list = document.getElementById('crossSkillsList');
  if(!list) return;
  try{
    const r = await fetch(`/api/skills/discover?q=${encodeURIComponent(q)}&source=${encodeURIComponent(src)}`, {headers:apiHeaders()});
    const d = await r.json();
    const bd = document.getElementById('skCountBadge');
    if(bd) bd.textContent = `${d.total || 0} skills found across ${Object.keys(d.sources||{}).length} agent sources`;
    const rows = d.skills || [];
    if(!rows.length){list.innerHTML = '<div style="font-size:12px;color:var(--dim)">No matching skills found.</div>'; return;}
    list.innerHTML = rows.slice(0, 60).map(s => {
      const cls = s.source.includes('Codex') ? 'codex' : (s.source.includes('Claude') ? 'claude' : (s.source.includes('Antigravity') ? 'agy' : ''));
      return `<div class="plg-card ${s.imported ? 'on' : ''}">
        <div class="plg-row"><span class="plg-name">${esc(s.name)}</span><span class="plg-src-pill ${cls}">${esc(s.source)}</span></div>
        <div class="plg-desc">${esc(s.description || 'Agent skill playbook')}</div>
        <div style="display:flex;gap:6px;margin-top:2px">
          ${s.imported
            ? '<span class="badge green">✓ In LocalKoder</span>'
            : `<button class="btn primary" onclick="importDiscoveredSkillUI(${esc(JSON.stringify(s.dir))},'global')">+ Import Skill</button>`}
          <button class="btn" onclick="importDiscoveredSkillUI(${esc(JSON.stringify(s.dir))},'workspace')">Add to Workspace</button>
        </div>
      </div>`;
    }).join('');
  }catch(e){list.innerHTML = `<div style="color:var(--red)">${esc(e.message)}</div>`;}
}
async function importDiscoveredSkillUI(path, scope){
  const r = await fetch('/api/skills/import_discovered', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({path, scope})});
  const d = await r.json();
  if(d.ok){showToast(`✓ Imported skill "${d.slug}" (${scope})`, 'ok'); loadCrossAgentSkills();}
  else showToast(d.error || 'Import failed', 'err');
}
async function loadHostAgentPlugins(){
  const grid = document.getElementById('hostPluginsGrid');
  if(!grid) return;
  try{
    const r = await fetch('/api/plugins/discover', {headers:apiHeaders()});
    const d = await r.json();
    const rows = d.plugins || [];
    if(!rows.length){grid.innerHTML = '<div style="font-size:12px;color:var(--dim)">No external agent plugins discovered yet. Paste any GitHub plugin URL above!</div>'; return;}
    grid.innerHTML = rows.map(p => {
      const cls = p.source.includes('Codex') ? 'codex' : (p.source.includes('Claude') ? 'claude' : 'agy');
      return `<div class="plg-card">
        <div class="plg-row"><span class="plg-name">${esc(p.name)}</span><span class="plg-src-pill ${cls}">${esc(p.source)}</span></div>
        <div class="plg-desc">${esc(p.description)}</div>
        <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">
          <span class="badge dim">${p.skill_count} skills${p.has_mcp ? ' · MCP' : ''}${p.has_mcp_app ? ' · MCP App' : ''}</span>
          <div class="spacer"></div>
          <button class="btn primary" onclick="importUniversalPluginUI(${esc(JSON.stringify(p.path))})">+ Import Into LocalKoder</button>
        </div>
      </div>`;
    }).join('');
  }catch(e){grid.innerHTML = `<div style="color:var(--red)">${esc(e.message)}</div>`;}
}
async function importUniversalPluginUI(explicitSrc){
  const src = explicitSrc || document.getElementById('plugImportSrc')?.value.trim() || '';
  const msg = document.getElementById('plugImportMsg');
  if(!src){showToast('Paste a GitHub repo URL or folder path', 'err'); return;}
  if(msg) msg.textContent = 'Importing universal plugin...';
  const r = await fetch('/api/plugins/import', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({source:src})});
  const d = await r.json();
  if(d.ok){
    if(msg){msg.style.color='#6ee7b7'; msg.textContent = d.note || 'Imported!';}
    showToast(d.note || 'Plugin imported!', 'ok');
    loadMcpStoreUI();
  } else {
    if(msg){msg.style.color='#fca5a5'; msg.textContent = d.error || 'Import failed';}
    showToast(d.error || 'Import failed', 'err');
  }
}
async function loadExportTargetsUI(){
  const grid = document.getElementById('exportAgentsGrid');
  if(!grid) return;
  const r = await fetch('/api/plugins', {headers:apiHeaders()});
  const d = await r.json();
  const tgts = d.targets || {};
  grid.innerHTML = Object.entries(tgts).map(([k, info]) => `
    <div class="plg-card ${info.installed ? 'on' : ''}">
      <div class="plg-row"><span class="plg-name">${esc(info.label)}</span><span class="badge ${info.installed?'green':'dim'}">${info.installed ? '✓ Installed' : 'Not Installed'}</span></div>
      <div style="font:11px var(--mono);color:var(--dim);overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(info.path)}</div>
      <div style="display:flex;justify-content:flex-end"><button class="btn ${info.installed?'':'primary'}" onclick="exportToAgentsUI(${esc(JSON.stringify(k))})">${info.installed ? 'Update' : 'Install'}</button></div>
    </div>
  `).join('');
}
async function exportToAgentsUI(target){
  showToast(`Installing Universal Plugin into ${target}...`, 'info');
  const r = await fetch('/api/plugins/install', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({target})});
  const d = await r.json();
  if(d.ok){showToast(`✓ Installed into ${(d.installed||[]).length} agent target(s)!`, 'ok'); loadExportTargetsUI();}
  else showToast(d.error || 'Install failed', 'err');
}

// ─── Sandboxed SEP-1865 MCP App Host (`ui://...` iframe + JSON-RPC bridge) ───
async function openMcpAppModal(serverId, uri, title, initialPayload){
  MCP_APP_SERVER = serverId;
  MCP_APP_URI = uri;
  document.getElementById('mcpAppTitle').textContent = title || serverId;
  document.getElementById('mcpAppMeta').textContent = `${serverId} · ${uri} · SEP-1865 Sandboxed`;
  document.getElementById('mcpAppModal')?.classList.add('open');
  const frame = document.getElementById('mcpAppFrame');
  if(!frame) return;
  frame.srcdoc = '<!doctype html><html><body style="background:#0b0d14;color:#94a3b8;font:13px system-ui;padding:24px">Loading MCP App...</body></html>';
  try{
    // Auto-install built-in localkoder-models connector if user clicks Open Model Studio App directly
    if(serverId === 'localkoder-models'){
      await fetch('/api/mcp/connector', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({id:'localkoder-models'})});
    }
    const r = await fetch('/api/mcp/resource', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({server:serverId, uri})});
    const d = await r.json();
    if(d.ok && d.text){
      frame.srcdoc = d.text;
      if(initialPayload){
        frame.onload = () => {
          try{ frame.contentWindow.postMessage({jsonrpc:'2.0', method:'ui/notifications/tool-result', params:{structuredContent:initialPayload}}, '*'); }catch(_){}
        };
      }
    } else {
      frame.srcdoc = `<!doctype html><html><body style="background:#0b0d14;color:#fca5a5;font:13px monospace;padding:24px">Could not load MCP App: ${esc(d.error||'unknown error')}</body></html>`;
    }
  }catch(e){
    frame.srcdoc = `<!doctype html><html><body style="background:#0b0d14;color:#fca5a5;font:13px monospace;padding:24px">Error: ${esc(e.message)}</body></html>`;
  }
}
function closeMcpAppModal(){
  document.getElementById('mcpAppModal')?.classList.remove('open');
  const f = document.getElementById('mcpAppFrame'); if(f) f.srcdoc = '';
}
window.addEventListener('message', async (ev) => {
  const modalFrame = document.getElementById('mcpAppFrame');
  const dockedFrame = document.getElementById('dockedMcpAppFrame');
  let targetFrame = null, serverId = '';
  if(modalFrame && ev.source === modalFrame.contentWindow){ targetFrame = modalFrame; serverId = MCP_APP_SERVER; }
  else if(dockedFrame && ev.source === dockedFrame.contentWindow){ targetFrame = dockedFrame; serverId = DOCKED_APP_SERVER; }
  if(!targetFrame) return;
  const msg = ev.data;
  if(!msg || msg.jsonrpc !== '2.0' || !msg.method) return;
  const reply = (result, error) => {
    if(msg.id === undefined) return;
    try{ targetFrame.contentWindow.postMessage(error ? {jsonrpc:'2.0', id:msg.id, error:{code:-32000, message:String(error)}} : {jsonrpc:'2.0', id:msg.id, result}, '*'); }catch(_){}
  };
  if(msg.method === 'ui/initialize'){
    reply({protocolVersion:'2026-01-26', hostInfo:{name:'LocalKoder', version:'1.5.0'}, hostCapabilities:{serverTools:true}, hostContext:{theme:'dark', displayMode: targetFrame===dockedFrame ? 'inline' : 'fullscreen'}});
    return;
  }
  if(msg.method === 'ui/request-display-mode'){
    reply({mode: (msg.params && msg.params.mode) || 'inline'});
    return;
  }
  if(msg.method === 'ui/update-model-context'){
    reply({ok:true});
    return;
  }
  if(msg.method === 'tools/call'){
    const p = msg.params || {};
    try{
      const r = await fetch('/api/mcp/call', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({server:serverId, tool:p.name, arguments:p.arguments||{}})});
      const d = await r.json();
      if(d.raw) reply(d.raw);
      else if(d.ok) reply({content:[{type:'text', text:d.output||''}], structuredContent:d.structuredContent});
      else reply(null, d.error || 'Tool call failed');
    }catch(e){reply(null, e.message);}
  }
});

// Wave 3 Studio Pro & AST System Map JS (0 idle CPU/RAM)
let LAST_DIR_PID = '';
async function loadSystemMapUI(){
  const body = document.getElementById('sysmapBody');
  const sum = document.getElementById('sysmapSummary');
  if(!body) return;
  try{
    const r = await fetch('/api/sysmap', {headers:apiHeaders()});
    const d = await r.json();
    const nodes = d.nodes || [], edges = d.edges || [];
    if(sum) sum.textContent = `${nodes.length} modules · ${edges.length} edges · ${d.elapsed_ms || 0}ms`;
    const byLayer = {};
    nodes.forEach(n => { const ly = n.layer || 'other'; (byLayer[ly] = byLayer[ly] || []).push(n); });
    const layersHtml = Object.keys(byLayer).sort().map(ly => {
      const items = byLayer[ly].slice(0, 18).map(n =>
        `<div class="sysmap-node" onclick="setRightPaneMode('code');loadCodeViewFiles('${esc(n.id)}')">
          <b title="${esc(n.id)}">${esc(n.label || n.id)}</b>
          <span>${n.loc || 0} LOC · in:${n.in_degree || 0} out:${n.out_degree || 0}</span>
        </div>`
      ).join('');
      return `<div class="sysmap-layer"><div class="sysmap-layer-hdr"><span>${esc(ly)}</span><span>${byLayer[ly].length}</span></div>${items}</div>`;
    }).join('');
    const hs = (d.hotspots || []).slice(0, 5).map(h => `${h.id} (${h.loc} LOC)`).join(' · ');
    body.innerHTML = (hs ? `<div style="font:500 11px var(--mono);color:#99f6e4">Hotspots: ${esc(hs)}</div>` : '') +
      `<div class="sysmap-layers">${layersHtml || '<div style="color:var(--dim)">No source modules detected yet.</div>'}</div>`;
  }catch(e){ body.innerHTML = `<div style="color:#fca5a5">${esc(e.message)}</div>`; }
}
async function loadStudioProUI(){
  try{
    const r = await fetch('/api/rag/status', {headers:apiHeaders()});
    const d = await r.json();
    const b = document.getElementById('ragStatBadge');
    if(b) b.textContent = `${d.total_files || 0} files · ${d.total_chunks || 0} chunks`;
  }catch(_){}
  loadSwarmsUI();
  loadEgressUI();
}
async function runRagIndexUI(){
  const out = document.getElementById('ragOut');
  if(out) out.textContent = 'Indexing workspace into local SQLite FTS5 + vector DB...';
  try{
    const r = await fetch('/api/rag/index', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({force:false})});
    const d = await r.json();
    if(out) out.textContent = JSON.stringify(d, null, 2);
    loadStudioProUI();
  }catch(e){ if(out) out.textContent = e.message; }
}
async function runRagQueryUI(){
  const q = (document.getElementById('ragQueryIn')?.value || '').trim();
  const out = document.getElementById('ragOut');
  if(!q || !out) return;
  out.textContent = 'Searching hybrid BM25 + vector index...';
  try{
    const r = await fetch('/api/rag/query', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({query:q, top_k:6})});
    const d = await r.json();
    const hits = (d.hits || []).map(h => `[${h.score}] ${h.citation}\n  ${(h.snippet||'').slice(0,160)}`).join('\n\n');
    out.textContent = hits || 'No matching chunks found. Try clicking Index first.';
  }catch(e){ out.textContent = e.message; }
}
async function loadSwarmsUI(){
  const out = document.getElementById('swarmOut');
  try{
    const r = await fetch('/api/swarm/list', {headers:apiHeaders()});
    const d = await r.json();
    const list = d.swarms || [];
    const b = document.getElementById('swarmStatBadge');
    if(b) b.textContent = `${list.length} active`;
    if(out && list.length){
      out.textContent = list.slice(0, 4).map(s => `${s.id} [${s.flight_mode ? 'Flight Mode' : 'Multi-Vendor'}] · ${(s.workers||[]).length} worktrees · ${s.base_branch}`).join('\n');
    }
  }catch(_){}
}
async function createSwarmUI(){
  const goal = (document.getElementById('swarmGoalIn')?.value || '').trim();
  const out = document.getElementById('swarmOut');
  if(!goal || !out) return;
  out.textContent = 'Creating isolated git worktree swarm...';
  try{
    const r = await fetch('/api/swarm/create', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({tasks:[{id:'core',title:`${goal} (core)`,prompt:goal},{id:'tests',title:`${goal} (tests)`,prompt:`Add tests for ${goal}`,depends_on:['core']}], flight_mode:true})});
    const d = await r.json();
    out.textContent = JSON.stringify(d, null, 2);
    loadSwarmsUI();
  }catch(e){ out.textContent = e.message; }
}
async function planDirectorUI(){
  const topic = (document.getElementById('dirTopicIn')?.value || '').trim();
  const out = document.getElementById('dirOut');
  if(!topic || !out) return;
  out.textContent = 'Running 5-role Film Crew storyboard planner...';
  try{
    const r = await fetch('/api/director/plan', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({logline:topic, shot_count:5, bpm:112})});
    const d = await r.json();
    const p = d.project || d;
    LAST_DIR_PID = p.id || '';
    const ab = document.getElementById('dirApproveBtn');
    if(ab && LAST_DIR_PID) ab.style.display = 'inline-flex';
    out.textContent = `Plan ${LAST_DIR_PID} (${p.checkpoint || 'ready'} · ${p.total_dur_s || 0}s @ ${p.bpm || 112} BPM)\n` +
      (p.shots || []).map(s => `#${s.index} ${s.start_s}s (+${s.dur_s}s) · ${s.title} — ${s.camera}`).join('\n');
  }catch(e){ out.textContent = e.message; }
}
async function approveDirectorUI(){
  if(!LAST_DIR_PID) return;
  const out = document.getElementById('dirOut');
  try{
    const r = await fetch('/api/director/approve', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({id:LAST_DIR_PID})});
    const d = await r.json();
    if(out) out.textContent = `Approved! Exported editable .orb timeline:\n${d.orb_path || JSON.stringify(d)}`;
  }catch(e){ if(out) out.textContent = e.message; }
}
async function loadEgressUI(){
  try{
    const r = await fetch('/api/egress', {headers:apiHeaders()});
    const d = await r.json();
    const chk = document.getElementById('egressAirgapChk');
    if(chk) chk.checked = !!d.air_gapped_offline;
    const b = document.getElementById('egressBadge');
    if(b) b.textContent = d.air_gapped_offline ? 'AIR-GAPPED' : 'Zero-Trust Policy';
    const out = document.getElementById('egressOut');
    if(out) out.textContent = JSON.stringify(d, null, 2);
  }catch(_){}
}
async function toggleAirgapUI(checked){
  try{
    await fetch('/api/egress', {method:'POST', headers:apiHeaders({'Content-Type':'application/json'}), body:JSON.stringify({air_gapped_offline:!!checked})});
    loadEgressUI();
  }catch(_){}
}

init();
refreshComputePill();
refreshTunnelStatus(true);
refreshAnvilVoiceCapabilities();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# SSE Streaming OpenAI-Compatible Client + Agentic Loop
# ---------------------------------------------------------------------------

def _stream_openai_completion(
    api_base: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    abort_evt: threading.Event,
    emit,
    pause_evt: threading.Event | None = None,
) -> tuple[str, str, list[dict[str, Any]], dict[str, Any]]:
    """Stream one chat/completions turn via stdlib urllib, emitting SSE stage/thinking/tool-draft/token chunks."""
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "temperature": 0.4,
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"

    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        f"{api_base.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
    )
    t0 = time.perf_counter()
    first_t: float | None = None
    content_acc: list[str] = []
    think_acc: list[str] = []
    tc_map: dict[int, dict[str, Any]] = {}
    token_chunks = 0
    last_tc_emit = 0.0

    emit({"type": "stage", "stage": "prefill"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            while pause_evt is not None and not pause_evt.is_set() and not abort_evt.is_set():
                time.sleep(0.15)
            if abort_evt.is_set():
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except Exception:
                continue
            choices = ev.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            rc = delta.get("reasoning_content") or delta.get("reasoning")
            if rc:
                if first_t is None:
                    first_t = time.perf_counter()
                think_acc.append(rc)
                token_chunks += 1
                emit({"type": "thinking", "delta": rc})
            ct = delta.get("content")
            if ct:
                if first_t is None:
                    first_t = time.perf_counter()
                content_acc.append(ct)
                token_chunks += 1
                emit({"type": "token", "delta": ct})
            for tc in (delta.get("tool_calls") or []):
                idx = int(tc.get("index") or 0)
                cur = tc_map.setdefault(idx, {"id": tc.get("id") or f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    cur["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    cur["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    cur["function"]["arguments"] += fn["arguments"]
                    token_chunks += 1
                now_t = time.perf_counter()
                if now_t - last_tc_emit >= 0.18:
                    last_tc_emit = now_t
                    emit({"type": "stage", "stage": "tool_draft", "name": cur["function"]["name"], "bytes": len(cur["function"]["arguments"])})

    t1 = time.perf_counter()
    ttft_ms = round(((first_t or t1) - t0) * 1000.0, 0)
    gen_s = max(0.05, t1 - (first_t or t0))
    stats = {"tokens": token_chunks, "ttft_ms": int(ttft_ms), "tps": round(token_chunks / gen_s, 1)}
    tool_calls = [tc_map[k] for k in sorted(tc_map.keys()) if tc_map[k]["function"]["name"]]
    return "".join(content_acc), "".join(think_acc), tool_calls, stats


# ---------------------------------------------------------------------------
# Web Server Factory & Launcher (`lc web`)
# ---------------------------------------------------------------------------

class _PayloadTooLarge(Exception):
    """Raised when an HTTP request body exceeds MAX_JSON_BODY_BYTES."""


class WebChatState:
    def __init__(
        self,
        cwd: Path,
        api_base: str = "",
        model: str = "",
        api_key: str = "",
        token: str = "",
        perm_mode: str = "auto",
        sandbox: str = "workspace",
        session_id: str = "",
        sessions_dir: Path | None = None,
        server_mode: str = "studio",
        remote_scope: str = "",
        rpm_limit: int = 60,
        allow_media: bool = True,
        allow_voice: bool = True,
        token_expires_at: float = 0.0,
        audit_file: Path | None = None,
    ) -> None:
        self.cwd = cwd.resolve()
        self.api_base = api_base.rstrip("/") if api_base else ""
        self.model = model
        self.api_key = api_key
        self.token = token
        self.token_expires_at = float(token_expires_at or 0.0)
        self.server_mode = (server_mode or "studio").lower()  # studio | compute | managed
        self.remote_scope = (remote_scope or ("compute" if self.server_mode == "compute" else "managed")).lower()
        self.allow_media = bool(allow_media)
        self.allow_voice = bool(allow_voice)
        self.perm_mode = perm_mode
        self.sandbox = sandbox
        self.session_id = session_id
        self.sessions = SessionStore(sessions_dir)
        self.memory = MemoryStore(self.cwd)
        self.skills = SkillCatalog(self.cwd)
        self.checkpoints = CheckpointManager(self.cwd)
        self.fallbacks = FallbackStore()
        self.cron = CronStore()
        self.always_approved: set[str] = set()
        self.pending_approvals: dict[str, tuple[threading.Event, dict[str, str]]] = {}
        self.active_runs: dict[str, dict[str, Any]] = {}
        self.abort_evt = threading.Event()
        self.upload_dir = Path(tempfile.mkdtemp(prefix="lc_web_uploads_"))
        self.tts_dir = Path(tempfile.mkdtemp(prefix="lc_web_tts_"))
        self.preview_mgr = PreviewServerManager(self.cwd)
        self.tunnel_mgr = TunnelManager()
        self.security_guard = ServerSecurityGuard(rpm_limit=rpm_limit, audit_file=audit_file)
        self.port: int = 0


def make_web_server(
    cwd: Path | None = None,
    host: str = "127.0.0.1",
    port: int | None = None,
    api_base: str = "",
    model: str = "",
    api_key: str = "",
    perm_mode: str = "auto",
    sandbox: str = "workspace",
    resume_session: str = "",
    sessions_dir: Path | None = None,
    tunnel: str = "",
    server_mode: str = "studio",
    token_override: str = "",
    token_expires_at: float = 0.0,
    rpm_limit: int = 60,
    allow_media: bool = True,
    allow_voice: bool = True,
    audit_file: Path | None = None,
) -> tuple[ThreadingHTTPServer, WebChatState, str]:
    """Create the zero-dependency LocalCoder WebChat + hardened OpenAI /v1 Gateway server."""
    work_dir = (cwd or Path.cwd()).resolve()
    if not api_base:
        live = discover_live_local_models(timeout=0.5)
        if live:
            api_base = live[0]["api_base"]
            model = model or live[0]["model"]
        else:
            st = get_active_llm()
            # Only restore saved stack.json if that local server is actually reachable right now
            if st and st.get("url"):
                st_url = str(st["url"])
                is_local = "127.0.0.1" in st_url or "localhost" in st_url
                if not is_local:
                    api_base = st_url
                    model = model or st.get("model", "")
                    if not api_key and st.get("backend") == "lk_server":
                        _hk = get_credential("lk_server")
                        if isinstance(_hk, str) and _hk:
                            api_key = _hk

    mode_norm = (server_mode or "studio").lower()
    if token_override:
        token = token_override
    elif mode_norm in ("compute", "managed"):
        token = get_or_create_server_key(scope=mode_norm)["key"]
    elif host not in ("127.0.0.1", "localhost") or bool(tunnel):
        token = secrets.token_urlsafe(18)
    else:
        token = ""
    state = WebChatState(
        cwd=work_dir,
        api_base=api_base,
        model=model,
        api_key=api_key,
        token=token,
        perm_mode=perm_mode,
        sandbox="offline" if (mode_norm == "managed" and sandbox == "workspace") else sandbox,
        session_id=resume_session,
        sessions_dir=sessions_dir,
        server_mode=mode_norm,
        remote_scope="compute" if mode_norm == "compute" else "managed",
        rpm_limit=rpm_limit,
        allow_media=allow_media,
        allow_voice=allow_voice,
        token_expires_at=token_expires_at,
        audit_file=audit_file,
    )
    preferred_ports = (8789, 8787, 8788, 8791, 8792, 8793, 8794, 8795, 8796, 8797, 8798, 8799)
    if port is None:
        chosen_port = pick_free_port(preferred=preferred_ports)
    elif int(port) == 0:
        chosen_port = 0
    else:
        req_port = int(port)
        chosen_port = pick_free_port(preferred=(req_port,) + preferred_ports)
    state.port = chosen_port

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return  # keep terminal clean

        def _client_ip(self) -> str:
            peer = self.client_address[0] if self.client_address else "unknown"
            return ServerSecurityGuard.extract_client_ip(self.headers, peer)

        def _is_tunneled_or_remote(self) -> bool:
            peer = self.client_address[0] if self.client_address else ""
            if peer not in ("127.0.0.1", "::1", "localhost"):
                return True
            if self.headers.get("CF-Connecting-IP") or self.headers.get("X-Forwarded-For"):
                return True
            return False

        def _is_compute_restricted(self) -> bool:
            if state.server_mode == "compute":
                return True
            if state.server_mode == "studio" and state.remote_scope == "compute" and self._is_tunneled_or_remote():
                return True
            return False

        def _cookie_token(self) -> str:
            raw_ck = self.headers.get("Cookie") or ""
            for part in raw_ck.split(";"):
                if "=" in part:
                    k, v = part.strip().split("=", 1)
                    if k.strip() == "lk_session":
                        return v.strip()
            return ""

        def _bearer_token(self) -> str:
            auth = (self.headers.get("Authorization") or "").strip()
            if auth.lower().startswith("bearer "):
                return auth[7:].strip()
            return ""

        def _check_auth(self, parsed: urllib.parse.ParseResult) -> bool:
            if not state.token:
                return True
            # Local desktop/browser loopback on `studio` mode when tunnel started via GUI stays authenticated via token/cookie
            if state.token_expires_at > 0 and time.time() > state.token_expires_at:
                return False
            btok = self._bearer_token()
            htok = self.headers.get("X-LocalCoder-Token") or ""
            ctok = self._cookie_token()
            if (
                (btok and secrets.compare_digest(btok, state.token))
                or (htok and secrets.compare_digest(htok, state.token))
                or (ctok and secrets.compare_digest(ctok, state.token))
            ):
                return True
            # Query `?token=` is ONLY allowed for browser Phone/Studio pairing — NEVER for compute-only API hosts!
            if not self._is_compute_restricted():
                qtok = (urllib.parse.parse_qs(parsed.query).get("token") or [""])[0]
                if qtok and secrets.compare_digest(qtok, state.token):
                    return True
            return False

        def _enforce_guard(self, method: str, parsed: urllib.parse.ParseResult) -> tuple[bool, str, float]:
            """Enforce IP lockout, RPM cap, Bearer/token auth, compute-mode route allowlist & audit logging."""
            t0 = time.perf_counter()
            ip = self._client_ip()
            path = parsed.path
            enforce_limits = bool(state.token) or state.server_mode in ("compute", "managed") or self._is_tunneled_or_remote()
            if enforce_limits:
                allowed, retry_s, reason = state.security_guard.check_ip_allowed(ip)
                if not allowed:
                    state.security_guard.log_audit(
                        ip=ip, key_fp="locked", scope=state.server_mode,
                        method=method, path=path, status=429,
                        latency_ms=(time.perf_counter() - t0) * 1000.0, note=reason,
                    )
                    self._send_json({"error": reason, "retry_after_s": retry_s}, 429, extra_headers={"Retry-After": str(retry_s)})
                    return False, ip, t0

            if not self._check_auth(parsed):
                locked = state.security_guard.record_auth_failure(ip) if enforce_limits else False
                state.security_guard.log_audit(
                    ip=ip, key_fp="invalid", scope=state.server_mode,
                    method=method, path=path, status=401,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    note="ip_locked" if locked else "bad_auth",
                )
                self._send_json({"error": "Unauthorized — provide Authorization: Bearer <lk_sk_...>"}, 401)
                return False, ip, t0

            if enforce_limits:
                state.security_guard.record_auth_success(ip)

            if self._is_compute_restricted():
                allowed_paths = COMPUTE_ONLY_GET_PATHS if method in ("GET", "HEAD") else COMPUTE_ONLY_POST_PATHS
                if path not in allowed_paths:
                    state.security_guard.log_audit(
                        ip=ip, key_fp=key_fingerprint(state.token), scope="compute",
                        method=method, path=path, status=403,
                        latency_ms=(time.perf_counter() - t0) * 1000.0, note="blocked_by_compute_mode",
                    )
                    self._send_json({"error": "Forbidden — compute-only host disables file, shell, and UI routes"}, 403)
                    return False, ip, t0

            return True, ip, t0

        def _send_security_headers(self, *, is_api: bool = True) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            if is_api:
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Cache-Control", "no-store")

        def _send_json(self, obj: Any, status: int = 200, *, extra_headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self._send_security_headers(is_api=True)
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0:
                return {}
            if n > MAX_JSON_BODY_BYTES:
                raise _PayloadTooLarge(f"Request body exceeds {MAX_JSON_BODY_BYTES // (1024 * 1024)} MiB limit")
            return json.loads(self.rfile.read(n).decode("utf-8", errors="replace"))

        def do_HEAD(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            ok_g, _ip, _t0 = self._enforce_guard("HEAD", parsed)
            if not ok_g:
                return
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path == "/api/file":
                rel = (qs.get("path") or [""])[0]
                try:
                    p = _resolve_workspace_file(state.cwd, rel)
                    self.send_response(200 if p else 404)
                    self.end_headers()
                except Exception:
                    self.send_response(403)
                    self.end_headers()
                return
            self.send_response(404)
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            ok_g, req_ip, req_t0 = self._enforce_guard("GET", parsed)
            if not ok_g:
                return
            qs = urllib.parse.parse_qs(parsed.query)
            path = parsed.path

            if path == "/health":
                self._send_json({"ok": True, "mode": state.server_mode})
                return

            if path == "/v1/server/status":
                hw = get_hardware_profile()
                mem = get_live_memory()
                st_payload = {
                    "ok": True,
                    "mode": "compute" if self._is_compute_restricted() else state.server_mode,
                    "chip": hw.get("chip", "Local Host"),
                    "total_ram_gb": hw.get("total_ram_gb", 0),
                    "gpu_budget_gb": hw.get("gpu_budget_gb", 0),
                    "wired_gb": round(float(mem.get("wired_gib") or 0.0), 2),
                    "active_model": state.model or "",
                    "llm_ready": bool(state.api_base),
                    "media_ready": bool(state.allow_media and shutil.which("openlocal-media")),
                    "voice_ready": bool(state.allow_voice),
                    "managed_enabled": bool(not self._is_compute_restricted() and state.server_mode == "managed"),
                }
                if state.token:
                    state.security_guard.log_audit(
                        ip=req_ip, key_fp=key_fingerprint(state.token), scope=st_payload["mode"],
                        method="GET", path=path, status=200,
                        latency_ms=(time.perf_counter() - req_t0) * 1000.0,
                    )
                self._send_json(st_payload)
                return

            if path == "/favicon.ico":
                svg_ico = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#ff6b57"/><stop offset="1" stop-color="#2dd4bf"/></linearGradient></defs><rect width="32" height="32" rx="8" fill="url(#g)"/><path d="M10 7v18M10 16l10-9M15 16l9 9" fill="none" stroke="#fff" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/></svg>'
                self.send_response(200)
                self.send_header("Content-Type", "image/svg+xml")
                self.send_header("Content-Length", str(len(svg_ico)))
                self.end_headers()
                self.wfile.write(svg_ico)
                return

            if path == "/" or path == "/index.html":
                raw = WEBCHAT_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                if state.token:
                    qtok = (qs.get("token") or [""])[0]
                    if secrets.compare_digest(qtok, state.token):
                        self.send_header("Set-Cookie", f"lk_session={state.token}; Path=/; HttpOnly; SameSite=Lax")
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/state":
                self._send_json({
                    "model": state.model,
                    "api_base": state.api_base,
                    "cwd": str(state.cwd),
                    "perm_mode": state.perm_mode,
                    "sandbox": state.sandbox,
                    "session_id": state.session_id,
                    "hardware": get_hardware_profile(),
                    "stack": load_stack(),
                    "engines": {
                        "openlocal_media": bool(shutil.which("openlocal-media")),
                        "ffmpeg": bool(shutil.which("ffmpeg")),
                        "whisper_cli": bool(shutil.which("whisper-cli")),
                        "llama_server": bool(shutil.which("llama-server")),
                        "seatbelt": bool(sys.platform == "darwin" and shutil.which("sandbox-exec")),
                    },
                })
                return

            # OpenAI-compatible GET /v1/models endpoint
            if path in ("/v1/models", "/models"):
                now = int(time.time())
                models_out = []
                if state.model:
                    models_out.append({"id": state.model, "object": "model", "created": now, "owned_by": "localkoder"})
                if not self._is_compute_restricted():
                    models_out.append({"id": "localkoder-agent", "object": "model", "created": now, "owned_by": "localkoder"})
                if not models_out:
                    models_out.append({"id": "local", "object": "model", "created": now, "owned_by": "localkoder"})
                self._send_json({"object": "list", "data": models_out})
                return

            # Persistent resumable sessions GET (annotated with live background run status!)
            if path == "/api/sessions":
                sess_rows = state.sessions.list_sessions()
                for s in sess_rows:
                    run = state.active_runs.get(str(s.get("id") or ""))
                    if run:
                        s["run_status"] = run.get("status", "running")
                        s["run_stage"] = run.get("stage", "Working...")
                    else:
                        s["run_status"] = "idle"
                        s["run_stage"] = ""
                self._send_json({"sessions": sess_rows})
                return
            if path == "/api/memory":
                self._send_json(state.memory.read_all())
                return
            if path == "/api/skills":
                self._send_json({"skills": state.skills.list_skills()})
                return
            if path == "/api/checkpoints":
                self._send_json({"checkpoints": state.checkpoints.list_checkpoints()})
                return
            if path == "/api/remote/presets":
                llm_presets = [
                    {"modality": "llm", "alias": "medgemma-2-26b-q8", "name": "MedGemma 2 26B (Q8)", "repo_id": "unsloth/medgemma-2-26B-A4B-it-GGUF", "quant": "UD-Q8_K_XL", "min_vram_gb": 28, "recommended_provider": "modal"},
                    {"modality": "llm", "alias": "qwen4-35b-q3", "name": "Qwen4 35B-A3B (Q3)", "repo_id": "unsloth/Qwen4-35B-A3B-GGUF", "quant": "UD-Q3_K_XL", "min_vram_gb": 24, "recommended_provider": "modal"},
                    {"modality": "llm", "alias": "qwen4-35b-q5", "name": "Qwen4 35B-A3B (Q5)", "repo_id": "unsloth/Qwen4-35B-A3B-GGUF", "quant": "UD-Q5_K_M", "min_vram_gb": 44, "recommended_provider": "runpod"},
                    {"modality": "llm", "alias": "gemma-4-31b-q4", "name": "Gemma 4 31B Dense", "repo_id": "unsloth/gemma-4-31B-it-GGUF", "quant": "UD-Q4_K_XL", "min_vram_gb": 24, "recommended_provider": "modal"},
                    {"modality": "llm", "alias": "mistral-small-4-q2", "name": "Mistral Small 4 119B MoE", "repo_id": "unsloth/Mistral-Small-4-119B-2603-GGUF", "quant": "UD-Q2_K_XL", "min_vram_gb": 44, "recommended_provider": "runpod"},
                    {"modality": "llm", "alias": "qwen4-122b-q4", "name": "Qwen4 122B-A10B MoE", "repo_id": "unsloth/Qwen4-122B-A10B-GGUF", "quant": "UD-Q4_K_XL", "min_vram_gb": 72, "recommended_provider": "runpod"},
                ]
                self._send_json({
                    "presets": list_remote_media_presets("all") + llm_presets,
                    "limits": get_spending_limits(),
                    "stack": load_stack(),
                })
                return
            if path == "/api/sample_lab_image":
                try:
                    from PIL import Image, ImageDraw
                    img = Image.new("RGB", (760, 520), (248, 250, 252))
                    dr = ImageDraw.Draw(img)
                    dr.rectangle([0, 0, 760, 66], fill=(15, 23, 42))
                    dr.text((24, 18), "SYNTHETIC LAB REPORT (RESEARCH DEMO - NO PHI)", fill=(248, 250, 252))
                    dr.text((24, 42), "Patient: Demo Subject #042  |  Age: 64  |  Sex: Male  |  Panel: BMP + CBC", fill=(148, 163, 184))
                    rows_lab = [
                        ("TEST", "RESULT", "REF RANGE", "FLAG"),
                        ("Glucose (Fasting)", "146 mg/dL", "70 - 99", "HIGH"),
                        ("BUN", "26 mg/dL", "7 - 20", "HIGH"),
                        ("Serum Creatinine", "1.65 mg/dL", "0.70 - 1.30", "HIGH"),
                        ("Sodium (Na+)", "138 mmol/L", "136 - 145", "NORMAL"),
                        ("Potassium (K+)", "5.3 mmol/L", "3.5 - 5.1", "HIGH"),
                        ("Hemoglobin", "11.8 g/dL", "13.5 - 17.5", "LOW"),
                        ("WBC", "11.9 K/uL", "4.5 - 11.0", "HIGH"),
                        ("Platelets", "242 K/uL", "150 - 400", "NORMAL"),
                    ]
                    y = 92
                    for i, (t, val, ref, flg) in enumerate(rows_lab):
                        bg = (226, 232, 240) if i == 0 else ((254, 242, 242) if flg in ("HIGH", "LOW") else (255, 255, 255))
                        dr.rectangle([20, y, 740, y + 38], fill=bg, outline=(203, 213, 225))
                        fc = (185, 28, 28) if flg in ("HIGH", "LOW") else (15, 23, 42)
                        dr.text((34, y + 12), t, fill=(15, 23, 42))
                        dr.text((280, y + 12), val, fill=fc)
                        dr.text((450, y + 12), ref, fill=(71, 85, 105))
                        dr.text((640, y + 12), flg, fill=fc)
                        y += 42
                    buf = io.BytesIO()
                    img.save(buf, format="PNG")
                    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                    self._send_json({"ok": True, "kind": "image", "name": "synthetic_lab_panel.png", "mime": "image/png", "data_url": f"data:image/png;base64,{b64}"})
                except Exception as e:
                    self._send_json({"ok": False, "error": str(e)}, 500)
                return
            if path == "/api/fallbacks":
                self._send_json({"chain": state.fallbacks.load()})
                return
            if path == "/api/cron":
                self._send_json({"paused": state.cron.is_paused(), "jobs": state.cron.list_jobs()})
                return
            if path == "/api/connectors":
                self._send_json(get_remote_status())
                return
            if path == "/api/mcp":
                mcp_path = Path.home() / ".localkoder" / "mcp.json"
                if not mcp_path.is_file():
                    mcp_path = Path.home() / ".localcoder" / "mcp.json"
                data = json.loads(mcp_path.read_text(encoding="utf-8")) if mcp_path.is_file() else {}
                self._send_json({"servers": data.get("servers") or data.get("mcpServers") or {}})
                return
            if path == "/api/mcp/store":
                self._send_json(get_dynamic_mcp_registry().get_store_snapshot())
                return
            if path == "/api/skills/discover":
                q = (qs.get("q") or [""])[0]
                src = (qs.get("source") or [""])[0]
                self._send_json(discover_cross_agent_skills(state.cwd, query=q, source_filter=src))
                return
            if path == "/api/plugins/discover":
                self._send_json(discover_host_agent_plugins())
                return
            if path == "/api/3d/status":
                self._send_json(detect_3d_capabilities(state.cwd))
                return
            if path == "/api/realtime/status":
                self._send_json(get_realtime_status(local_port=state.port))
                return

            if path == "/api/rag/status":
                self._send_json(get_rag_status(state.cwd))
                return
            if path == "/api/sysmap":
                self._send_json(build_system_map(state.cwd))
                return
            if path == "/api/swarm/list":
                self._send_json(list_swarms(state.cwd))
                return
            if path == "/api/director/list":
                self._send_json(list_director_projects())
                return
            if path == "/api/egress":
                self._send_json(get_egress_policy())
                return
            if path == "/api/lessons":
                self._send_json(lesson_pearl_action("list", cwd=state.cwd))
                return
            if path == "/api/self_improve":
                self._send_json(self_improve_status())
                return
            if path == "/api/cast":
                self._send_json(manage_cast_library("list"))
                return
            if path == "/api/instructions":
                ip = Path.home() / ".localkoder" / "SYSTEM.md"
                self._send_json({"text": ip.read_text(encoding="utf-8", errors="replace") if ip.is_file() else ""})
                return
            if path.startswith("/api/sessions/"):
                sid = path.split("/api/sessions/", 1)[1]
                loaded = state.sessions.load(sid)
                if loaded is None:
                    self._send_json({"error": "Session not found"}, 404)
                else:
                    run = state.active_runs.get(sid)
                    if run:
                        loaded["live_run"] = {
                            "status": run.get("status", "running"),
                            "stage": run.get("stage", "Thinking"),
                            "detail": run.get("detail", ""),
                            "elapsed_s": round(max(0.0, time.time() - float(run.get("started_at") or time.time())), 1),
                            "tokens": int(run.get("tokens") or 0),
                            "model": run.get("model") or state.model,
                        }
                    else:
                        loaded["live_run"] = None
                    self._send_json(loaded)
                return

            if path == "/api/monitor":
                self._send_json(collect_live_snapshot())
                return

            if path == "/api/models":
                entries = list_picker_entries(include_live=True)
                hw = get_hardware_profile()
                self._send_json({
                    "entries": entries,
                    "active_model": state.model,
                    "active_api_base": state.api_base,
                    "live_count": sum(1 for e in entries if e.get("tab") == "Local" and e.get("loaded")),
                    "downloaded_count": sum(1 for e in entries if e.get("tab") == "Downloaded"),
                    "hw": {"chip": hw.get("chip", ""), "gpu_budget_gb": hw.get("gpu_budget_gb", 0)},
                })
                return

            if path == "/api/download_progress":
                repo = (qs.get("repo") or [""])[0]
                b = probe_active_download_bytes(repo)
                self._send_json({"bytes": b, "gb": round(b / (1024**3), 2)})
                return

            if path == "/api/search":
                q = (qs.get("q") or [""])[0]
                mtype = (qs.get("type") or ["llm"])[0]
                sort = (qs.get("sort") or ["downloads"])[0]
                res = search_hf_gguf(q, limit=15, sort=sort) if mtype == "llm" else search_hf_models(q, modality=mtype, limit=15)
                self._send_json({"results": res})
                return

            if path == "/api/trending":
                sort = (qs.get("sort") or ["trending"])[0]
                mtype = (qs.get("type") or ["llm"])[0]
                self._send_json({"results": fetch_hf_trending_models(sort=sort, modality=mtype, limit=20)})
                return

            if path == "/api/quants":
                repo = (qs.get("repo") or [""])[0]
                self._send_json(survey_hf_quants(repo))
                return

            if path == "/api/best":
                q = (qs.get("q") or [""])[0]
                self._send_json(find_best_online_quants(q, top_repos=3))
                return

            if path == "/api/compat":
                uc = (qs.get("use_case") or ["all"])[0]
                if uc in ("image", "voice", "audio", "video", "media"):
                    self._send_json(get_media_compatibility(modality=uc))
                else:
                    self._send_json(get_compatibility_leaderboard(use_case=uc))
                return

            if path == "/api/files":
                files = []
                for p in sorted(state.cwd.rglob("*")):
                    if any(part.startswith(".git") or part in ("node_modules", "__pycache__", ".venv") for part in p.parts):
                        continue
                    rel = str(p.relative_to(state.cwd))
                    files.append({"path": rel, "is_dir": p.is_dir(), "size_kb": round((p.stat().st_size if p.is_file() else 0) / 1024.0, 1)})
                    if len(files) >= 120:
                        break
                self._send_json({"files": files})
                return

            if path == "/preview/_lk/pro.css":
                raw_css = PRO_DESIGN_CSS.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/css; charset=utf-8")
                self.send_header("Content-Length", str(len(raw_css)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw_css)
                return

            if path == "/preview/_lk/glb4d.js":
                raw_js = GLB_4D_VIEWER_JS.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Content-Length", str(len(raw_js)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw_js)
                return

            if path.startswith("/wp-content/themes/"):
                # Allow local WordPress FSE theme previews to resolve JS-constructed `/wp-content/themes/<slug>/...` assets cleanly.
                wp_parts = urllib.parse.unquote(path[len("/wp-content/themes/"):]).lstrip("/").split("/", 1)
                sub_rel = wp_parts[1] if len(wp_parts) == 2 else ""
                try:
                    cand = _resolve_workspace_file(state.cwd, f"wp-theme/{sub_rel}") or _resolve_workspace_file(state.cwd, sub_rel)
                    if cand and cand.is_file():
                        serve_file_with_range(self, cand, want_download=False, no_cache=True)
                        return
                except Exception:
                    pass
                self._send_json({"error": "Theme asset not found"}, 404)
                return

            if path == "/preview" or path.startswith("/preview/"):
                rel_p = urllib.parse.unquote(path[len("/preview"):]).lstrip("/")
                try:
                    p = (state.cwd / rel_p).resolve() if rel_p else state.cwd.resolve()
                    if p != state.cwd.resolve() and state.cwd.resolve() not in p.parents:
                        raise PermissionError("Path outside workspace")
                    if p.is_dir():
                        cand_idx = p / "index.html"
                        if cand_idx.is_file():
                            p = cand_idx
                        else:
                            html_files = sorted(f.name for f in p.iterdir() if f.is_file() and f.suffix.lower() in (".html", ".htm"))
                            if html_files:
                                p = p / html_files[0]
                    if not p.is_file():
                        self._send_json({"error": f"Preview file not found: {rel_p or 'index.html'}"}, 404)
                        return
                    serve_file_with_range(self, p, want_download=False, no_cache=True)
                except Exception as e:
                    self._send_json({"error": str(e)}, 403)
                return

            if path == "/api/file":
                rel = (qs.get("path") or [""])[0]
                want_dl = (qs.get("download") or [""])[0] in ("1", "true", "yes")
                want_preview = (qs.get("preview") or [""])[0] in ("1", "true", "yes")
                try:
                    p = _resolve_workspace_file(state.cwd, rel)
                    if not p or not p.is_file():
                        if want_preview:
                            safe_rel = rel.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                            msg_html = (
                                '<!doctype html><html><head><meta charset="utf-8"><style>'
                                'body{margin:0;height:100vh;display:grid;place-items:center;background:#0b0d14;color:#94a3b8;'
                                'font:13px/1.5 -apple-system,system-ui,sans-serif;text-align:center;padding:20px;box-sizing:border-box}'
                                '.box{border:1px solid rgba(255,255,255,0.08);background:#131722;border-radius:12px;padding:18px 22px;max-width:420px}'
                                'b{color:#e2e8f0;display:block;margin-bottom:4px}code{color:#7dd3fc;font-size:11.5px}'
                                '</style></head><body><div class="box"><b>Preview file not found</b>'
                                f'<div><code>{safe_rel}</code> was moved or does not exist in this workspace.</div></div></body></html>'
                            ).encode("utf-8")
                            self.send_response(404)
                            self.send_header("Content-Type", "text/html; charset=utf-8")
                            self.send_header("Content-Length", str(len(msg_html)))
                            self.send_header("Cache-Control", "no-store")
                            self.end_headers()
                            self.wfile.write(msg_html)
                            return
                        self._send_json({"error": "File not found"}, 404)
                        return
                    if want_preview and not want_dl and p.suffix.lower() in (".html", ".htm"):
                        rendered = _render_preview_html_bytes(state.cwd, p, p.read_bytes())
                        self.send_response(200)
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.send_header("Content-Length", str(len(rendered)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(rendered)
                        return
                    serve_file_with_range(self, p, want_download=want_dl, no_cache=True)
                except Exception as e:
                    self._send_json({"error": str(e)}, 403)
                return

            if path == "/api/tts_file":
                fname = os.path.basename((qs.get("name") or [""])[0])
                p = (state.tts_dir / fname).resolve()
                if state.tts_dir.resolve() not in p.parents or not p.is_file():
                    self._send_json({"error": "Not found"}, 404)
                    return
                serve_file_with_range(self, p, want_download=False, no_cache=True)
                return

            if path == "/api/preview/server":
                self._send_json(state.preview_mgr.status())
                return

            if path == "/api/voice/config":
                self._send_json(get_voice_capabilities())
                return

            if path == "/api/voice/mlx/status":
                self._send_json({"status": get_mlx_stt_manager().health(), "presets": list(MLX_STT_PRESETS.values())})
                return

            if path == "/api/compute/benchmark":
                self._send_json(run_local_compute_benchmark())
                return

            if path == "/api/compute/profile":
                self._send_json({"ok": True, "profile": get_compute_profile(), "remote_status": get_remote_status(), "hardware": get_hardware_profile()})
                return

            if path == "/api/tunnel/status":
                self._send_json(state.tunnel_mgr.status(state.token))
                return

            if path == "/api/remote_host/status":
                key_rec = get_or_create_server_key(scope=state.remote_scope or "compute")
                t_st = state.tunnel_mgr.status(state.token or key_rec["key"])
                pub_url = str(t_st.get("public_url") or "")
                lan_ip = detect_lan_ip()
                lan_url = f"http://{lan_ip}:{state.port}" if state.port else ""
                connect_url = pub_url or lan_url
                active_key = state.token if (t_st.get("running") and state.token) else key_rec["key"]
                connected = get_connected_remote_host()
                self._send_json({
                    "ok": True,
                    "host": {
                        "running": bool(t_st.get("running")),
                        "provider": t_st.get("provider", ""),
                        "public_url": pub_url,
                        "paired_url": t_st.get("paired_url", ""),
                        "qr_svg": t_st.get("qr_svg", ""),
                        "lan_url": lan_url,
                        "scope": state.remote_scope or "compute",
                        "api_key": active_key,
                        "key_fingerprint": key_fingerprint(active_key),
                        "connect_cmd": f"lk connect {connect_url} --key {active_key}" if connect_url else "",
                        "openai_base": f"{connect_url}/v1" if connect_url else "",
                        "audit_recent": len(read_audit_logs(limit=50)),
                    },
                    "client": connected,
                })
                return

            if path == "/api/cloud/models":
                self._send_json({"models": list_custom_cloud_models()})
                return

            if path == "/api/plugins":
                self._send_json(get_plugins_status())
                return

            if path == "/api/wordpress/status":
                self._send_json(get_wp_status())
                return

            if path == "/api/media/models":
                kind = (qs.get("kind") or ["image"])[0]
                task_q = (qs.get("task") or [""])[0]
                self._send_json({
                    "kind": kind,
                    "options": _get_media_options(kind, task=task_q, llm_model=state.model),
                    "policy": get_media_policy(),
                })
                return

            if path == "/api/timings":
                self._send_json(get_device_timing_profile())
                return

            if path == "/api/upload_file":
                fname = os.path.basename((qs.get("name") or [""])[0])
                p = (state.upload_dir / fname).resolve()
                if state.upload_dir.resolve() not in p.parents or not p.is_file():
                    self._send_json({"error": "Not found"}, 404)
                    return
                data = p.read_bytes()
                ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/api/media/status":
                jid = (qs.get("job_id") or [""])[0]
                st = _check_openlocal_media_status(jid)
                if st.get("status") == "done" and isinstance(st.get("result"), dict):
                    res_d = st["result"]
                    for grp in ("images", "videos", "music", "sfx"):
                        for it in res_d.get(grp) or []:
                            if isinstance(it, dict) and it.get("ok"):
                                if it.get("model") and it.get("seconds"):
                                    _record_media_eta(str(it["model"]), float(it["seconds"]))
                                out_f = str(it.get("output") or "")
                                if out_f and Path(out_f).is_file():
                                    try:
                                        st["artifact"] = str(Path(out_f).resolve().relative_to(state.cwd.resolve()))
                                    except Exception:
                                        st["artifact"] = out_f
                self._send_json(st)
                return

            self._send_json({"error": "Not found"}, 404)

        def do_DELETE(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            ok_g, _ip, _t0 = self._enforce_guard("DELETE", parsed)
            if not ok_g:
                return
            if parsed.path.startswith("/api/sessions/"):
                sid = parsed.path.split("/api/sessions/", 1)[1]
                self._send_json({"ok": state.sessions.delete(sid)})
                return
            self._send_json({"error": "Not found"}, 404)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            if path == "/api/focus" and self.client_address[0] in ("127.0.0.1", "::1"):
                cb = getattr(state, "_focus_cb", None)
                if callable(cb):
                    threading.Thread(target=cb, name="lk-focus", daemon=True).start()
                self._send_json({"ok": True, "focused": bool(callable(cb)), "pid": os.getpid()})
                return
            ok_g, req_ip, req_t0 = self._enforce_guard("POST", parsed)
            if not ok_g:
                return
            path = parsed.path

            if path == "/api/abort":
                state.abort_evt.set()
                for run in list(state.active_runs.values()):
                    run["abort_evt"].set()
                    run["pause_evt"].set()
                for evt, box in list(state.pending_approvals.values()):
                    box["decision"] = "deny"
                    evt.set()
                self._send_json({"ok": True})
                return

            try:
                body = self._read_json()
            except _PayloadTooLarge as e:
                state.security_guard.log_audit(
                    ip=req_ip, key_fp=key_fingerprint(state.token), scope=state.server_mode,
                    method="POST", path=path, status=413,
                    latency_ms=(time.perf_counter() - req_t0) * 1000.0, note="payload_too_large",
                )
                self._send_json({"error": str(e)}, 413)
                return
            except Exception:
                self._send_json({"error": "Invalid JSON body"}, 400)
                return

            if path == "/api/session/control":
                csid = str(body.get("session_id") or state.session_id or "")
                act = str(body.get("action") or "").lower()
                run = state.active_runs.get(csid)
                if not run:
                    self._send_json({"ok": False, "error": "No active run for session"})
                    return
                if act == "pause":
                    run["pause_evt"].clear()
                    run["status"] = "paused"
                elif act == "resume":
                    run["pause_evt"].set()
                    run["status"] = "running"
                elif act == "stop":
                    run["abort_evt"].set()
                    run["pause_evt"].set()
                    run["status"] = "stopping"
                    for evt, box in list(state.pending_approvals.values()):
                        box["decision"] = "deny"
                        evt.set()
                self._send_json({"ok": True, "session_id": csid, "status": run["status"]})
                return

            if path == "/api/sessions":
                meta = state.sessions.create(
                    title=str(body.get("title") or "New Chat"),
                    model=str(body.get("model") or state.model),
                    mode=str(body.get("mode") or "coding"),
                    cwd=str(state.cwd),
                )
                state.session_id = meta["id"]
                self._send_json(meta)
                return

            if path == "/api/memory":
                self._send_json(state.memory.save_fact(str(body.get("fact") or ""), scope=str(body.get("scope") or "project"), category=str(body.get("category") or "general")))
                return

            if path == "/api/undo":
                self._send_json(state.checkpoints.revert(body.get("id")))
                return

            if path == "/api/credentials":
                prov = str(body.get("provider") or "").lower().strip()
                key = str(body.get("key") or "").strip()
                if not prov or not key:
                    self._send_json({"ok": False, "error": "Provide provider and key"}, 400)
                    return
                save_credential(prov, key)
                self._send_json({"ok": True, "provider": prov})
                return

            if path == "/api/remote/down":
                self._send_json({"ok": True, "stopped": stop_all_remote()})
                return

            if path == "/api/mcp":
                mcp_path = Path.home() / ".localkoder" / "mcp.json"
                mcp_path.parent.mkdir(parents=True, exist_ok=True)
                data = json.loads(mcp_path.read_text(encoding="utf-8")) if mcp_path.is_file() else {"servers": {}}
                srvs = data.setdefault("servers", {})
                if body.get("remove"):
                    srvs.pop(str(body["remove"]), None)
                elif body.get("name") and body.get("command"):
                    srvs[str(body["name"])] = {"command": str(body["command"]), "args": list(body.get("args") or [])}
                mcp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
                self._send_json({"ok": True, "servers": srvs})
                return

            if path == "/api/instructions":
                ip = Path.home() / ".localkoder" / "SYSTEM.md"
                ip.parent.mkdir(parents=True, exist_ok=True)
                ip.write_text(str(body.get("text") or ""), encoding="utf-8")
                self._send_json({"ok": True})
                return

            if path == "/api/skills/import":
                sname = re.sub(r"[^A-Za-z0-9_-]", "-", str(body.get("name") or "").strip()).strip("-")
                content = str(body.get("content") or "").strip()
                if not sname or not content:
                    self._send_json({"ok": False, "error": "Provide skill name and markdown content or https:// URL"}, 400)
                    return
                if content.startswith("https://"):
                    try:
                        req_sk = urllib.request.Request(content, headers={"User-Agent": "localkoder/0.5"})
                        with urllib.request.urlopen(req_sk, timeout=8) as sr:
                            content = sr.read().decode("utf-8", errors="replace")
                    except Exception as e:
                        self._send_json({"ok": False, "error": f"Failed to fetch skill URL: {e}"}, 400)
                        return
                if not content.startswith("---"):
                    content = f"---\nname: {sname}\ndescription: Custom imported skill\n---\n\n{content}\n"
                dest = Path.home() / ".localkoder" / "skills" / sname / "SKILL.md"
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")
                self._send_json({"ok": True, "name": sname, "path": str(dest)})
                return

            if path == "/api/fallbacks":
                if body.get("clear"):
                    state.fallbacks.clear()
                    self._send_json({"ok": True, "chain": []})
                else:
                    self._send_json({"ok": True, "chain": state.fallbacks.add(str(body.get("spec") or ""))})
                return

            if path == "/api/model/stop":
                res = stop_local_model_servers()
                state.api_base = ""
                state.model = ""
                self._send_json(res)
                return

            if path == "/api/remote/limits":
                u = body.get("max_usd")
                b = body.get("max_budget")
                self._send_json({"ok": True, "limits": save_spending_limits(max_usd=float(u) if u is not None else None, max_budget=str(b) if b else None)})
                return

            if path == "/api/remote/launch":
                mod = str(body.get("modality") or "image").lower()
                preset = str(body.get("preset") or "")
                prov = str(body.get("provider") or "modal").lower()
                budget = str(body.get("budget") or get_spending_limits()["max_budget"])
                max_usd = float(body.get("max_usd") or get_spending_limits()["max_usd"])
                dry = bool(body.get("dry_run", False))
                if mod == "llm":
                    llm_map = {
                        "medgemma-2-26b-q8": ("unsloth/medgemma-2-26B-A4B-it-GGUF", "UD-Q8_K_XL", 28),
                        "qwen4-35b-q3": ("unsloth/Qwen4-35B-A3B-GGUF", "UD-Q3_K_XL", 24),
                        "qwen4-35b-q5": ("unsloth/Qwen4-35B-A3B-GGUF", "UD-Q5_K_M", 44),
                        "gemma-4-31b-q4": ("unsloth/gemma-4-31B-it-GGUF", "UD-Q4_K_XL", 24),
                        "mistral-small-4-q2": ("unsloth/Mistral-Small-4-119B-2603-GGUF", "UD-Q2_K_XL", 44),
                        "qwen4-122b-q4": ("unsloth/Qwen4-122B-A10B-GGUF", "UD-Q4_K_XL", 72),
                    }
                    repo, quant, vram = llm_map.get(preset, (preset or "unsloth/Qwen4-35B-A3B-GGUF", "UD-Q4_K_XL", 24))
                    if prov == "runpod":
                        r = runpod_launch(repo, quant=quant, budget=budget, max_usd=max_usd, min_vram_gb=vram, dry_run=dry)
                    else:
                        r = modal_deploy_llm(repo, quant=quant, min_vram_gb=vram, dry_run=dry)
                    if r.get("ok") and r.get("api_base") and not dry:
                        state.api_base = r["api_base"].rstrip("/")
                        state.model = r.get("model") or repo
                    self._send_json(r)
                    return
                if prov == "runpod":
                    r = runpod_launch_media(preset, modality=mod, budget=budget, max_usd=max_usd, dry_run=dry)
                else:
                    r = modal_deploy_media(preset, modality=mod, dry_run=dry)
                self._send_json(r)
                return

            if path in ("/api/file/reveal", "/api/file/open"):
                raw_p = str(body.get("path") or "").strip()
                try:
                    p = _resolve_workspace_file(state.cwd, raw_p)
                    if not p or not p.exists():
                        self._send_json({"ok": False, "error": f"File not found: {raw_p}"}, 404)
                        return
                    if sys.platform == "darwin":
                        cmd = ["open", "-R", str(p)] if path.endswith("/reveal") else ["open", str(p)]
                    elif sys.platform == "win32":
                        cmd = ["explorer", f"/select,{p}"] if path.endswith("/reveal") else ["cmd", "/c", "start", "", str(p)]
                    else:
                        cmd = ["xdg-open", str(p.parent if path.endswith("/reveal") else p)]
                    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    self._send_json({"ok": True, "name": p.name, "path": str(p)})
                except Exception as e:
                    self._send_json({"ok": False, "error": str(e)}, 403)
                return

            if path == "/api/media/policy":
                pol = save_media_policy(
                    policy=body.get("policy"),
                    safe_swap=body.get("safe_swap"),
                    models=body.get("models") if isinstance(body.get("models"), dict) else None,
                    router=body.get("router"),
                    router_url=body.get("router_url"),
                )
                self._send_json({"ok": True, "policy": pol})
                return

            if path == "/api/preview/server":
                act = str(body.get("action") or "status").lower()
                if act == "start_wp":
                    res = state.preview_mgr.start_wordpress(
                        theme_dir=str(body.get("theme_dir") or "wp-theme"),
                        theme_slug=str(body.get("theme_slug") or "lk-custom"),
                        port=int(body["port"]) if body.get("port") else None,
                    )
                    self._send_json(res)
                    return
                if act == "start_dev":
                    res = state.preview_mgr.start_dev_server(
                        command=str(body.get("command") or ""),
                        port=int(body.get("port") or 3000),
                    )
                    self._send_json(res)
                    return
                if act == "stop":
                    self._send_json(state.preview_mgr.stop())
                    return
                self._send_json(state.preview_mgr.status())
                return

            if path == "/api/voice/config":
                cfg = save_voice_config(
                    stt_engine=body.get("stt_engine"),
                    stt_model=body.get("stt_model"),
                    stt_url=body.get("stt_url"),
                    tts_engine=body.get("tts_engine"),
                    tts_voice=body.get("tts_voice"),
                    tts_model=body.get("tts_model"),
                    tts_url=body.get("tts_url"),
                    language=body.get("language"),
                    auto_speak=body.get("auto_speak"),
                    hands_free=body.get("hands_free"),
                )
                self._send_json({"ok": True, "config": cfg})
                return

            if path == "/api/voice/mlx/control":
                act = str(body.get("action") or "status").lower()
                mgr = get_mlx_stt_manager()
                if act == "start":
                    preset = str(body.get("preset") or "parakeet-v3")
                    self._send_json(mgr.start(preset, wait_s=float(body.get("wait_s") or 1.5)))
                    return
                if act == "stop":
                    self._send_json(mgr.stop())
                    return
                self._send_json(mgr.health())
                return

            if path == "/api/compute/profile":
                prof = save_compute_profile(
                    target=body.get("target"),
                    cloud_provider=body.get("cloud_provider"),
                    onboarding_done=body.get("onboarding_done"),
                    all_in_one_url=body.get("all_in_one_url"),
                )
                self._send_json({"ok": True, "profile": prof})
                return

            if path == "/api/compute/credentials/verify":
                prov = str(body.get("provider") or "").strip().lower()
                sec = str(body.get("secret") or body.get("key") or "").strip()
                res = save_and_verify_provider_credentials(prov, sec)
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/compute/deploy":
                res = deploy_all_in_one_stack(
                    provider=str(body.get("provider") or "modal"),
                    mode=str(body.get("mode") or "all"),
                    llm_repo=str(body.get("llm_repo") or "unsloth/Qwen4-35B-A3B-GGUF"),
                    llm_quant=str(body.get("llm_quant") or "UD-Q2_K_XL"),
                    budget=str(body.get("budget") or get_spending_limits()["max_budget"]),
                    max_usd=float(body.get("max_usd") or get_spending_limits()["max_usd"]),
                    dry_run=bool(body.get("dry_run", False)),
                )
                self._send_json(res)
                return

            if path == "/api/compute/connect":
                res = connect_all_in_one_url(
                    str(body.get("url") or ""),
                    provider=str(body.get("provider") or "modal"),
                    model=str(body.get("model") or "qwen4-35b-a3b"),
                    mode=str(body.get("mode") or "all"),
                )
                if res.get("ok") and res.get("api_base"):
                    state.api_base = str(res["api_base"]).rstrip("/")
                    state.model = str(res.get("model") or state.model or "qwen4-35b-a3b")
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/tunnel/start":
                new_tok = state.token or secrets.token_urlsafe(18)
                prov = str(body.get("provider") or "auto")
                res = state.tunnel_mgr.start(state.port, token=new_tok, provider=prov)
                if res.get("ok"):
                    state.token = new_tok
                    res["session_token"] = new_tok
                raw = json.dumps(res).encode("utf-8")
                self.send_response(200 if res.get("ok") else 400)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                if res.get("ok"):
                    self.send_header("Set-Cookie", f"lk_session={state.token}; Path=/; HttpOnly; SameSite=Lax")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/tunnel/stop":
                self._send_json(state.tunnel_mgr.stop())
                return

            if path == "/api/remote_host/start":
                scope = str(body.get("scope") or "compute").lower()
                if scope not in ("compute", "managed"):
                    scope = "compute"
                if scope == "managed":
                    ok_ws, err_ws = is_safe_managed_workspace(state.cwd)
                    if not ok_ws:
                        self._send_json({"ok": False, "error": err_ws}, 400)
                        return
                key_rec = get_or_create_server_key(scope=scope)
                prov = str(body.get("provider") or "cloudflare")
                res = state.tunnel_mgr.start(state.port, token=key_rec["key"], provider=prov)
                if res.get("ok"):
                    state.token = key_rec["key"]
                    state.remote_scope = scope
                    res["session_token"] = key_rec["key"]
                    res["api_key"] = key_rec["key"]
                    res["scope"] = scope
                    pub_u = str(res.get("public_url") or "")
                    res["connect_cmd"] = f"lk connect {pub_u} --key {key_rec['key']}" if pub_u else ""
                    res["openai_base"] = f"{pub_u}/v1" if pub_u else ""
                raw = json.dumps(res).encode("utf-8")
                self.send_response(200 if res.get("ok") else 400)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self._send_security_headers(is_api=True)
                if res.get("ok"):
                    self.send_header("Set-Cookie", f"lk_session={state.token}; Path=/; HttpOnly; SameSite=Lax")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/remote_host/stop":
                res = state.tunnel_mgr.stop()
                state.remote_scope = "compute"
                self._send_json(res)
                return

            if path == "/api/remote_host/rotate":
                rev = revoke_server_keys()
                state.token = rev["key"]
                raw = json.dumps(rev).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self._send_security_headers(is_api=True)
                self.send_header("Set-Cookie", f"lk_session={state.token}; Path=/; HttpOnly; SameSite=Lax")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/remote_host/connect":
                url_in = str(body.get("url") or "").strip()
                key_in = str(body.get("api_key") or body.get("key") or "").strip()
                managed_in = bool(body.get("managed", False))
                cf_id = str(body.get("cf_id") or "").strip()
                cf_sec = str(body.get("cf_secret") or "").strip()
                res = connect_remote_host(url_in, key_in, managed=managed_in, cf_id=cf_id, cf_secret=cf_sec)
                if res.get("ok"):
                    state.api_base = str(res["api_base"]).rstrip("/")
                    state.model = str(res["model"])
                    state.api_key = key_in
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/remote_host/disconnect":
                res = disconnect_remote_host()
                if state.api_base and not ("127.0.0.1" in state.api_base or "localhost" in state.api_base):
                    state.api_base = ""
                    state.model = ""
                    state.api_key = ""
                self._send_json(res)
                return

            if path == "/api/voice/transcribe":
                b64 = str(body.get("data_b64") or "").strip()
                if not b64:
                    self._send_json({"ok": False, "error": "Missing audio data_b64"}, 400)
                    return
                ext = "." + re.sub(r"[^a-z0-9]", "", str(body.get("ext") or "webm").lower())
                ap = state.upload_dir / f"voice_in_{uuid.uuid4().hex[:8]}{ext}"
                try:
                    ap.write_bytes(base64.b64decode(b64))
                    res = transcribe_audio(
                        ap,
                        engine=str(body.get("engine") or ""),
                        language=str(body.get("language") or ""),
                        model=str(body.get("model") or ""),
                    )
                    self._send_json(res)
                except Exception as e:
                    self._send_json({"ok": False, "error": str(e)}, 400)
                return

            if path == "/api/voice/speak":
                txt = str(body.get("text") or "").strip()
                if not txt:
                    self._send_json({"ok": False, "error": "Missing text"}, 400)
                    return
                res = synthesize_speech(
                    txt,
                    state.tts_dir,
                    engine=str(body.get("engine") or ""),
                    voice=str(body.get("voice") or ""),
                    model=str(body.get("model") or ""),
                )
                if res.get("ok") and res.get("filename"):
                    res["audio_url"] = f"/api/tts_file?name={urllib.parse.quote(res['filename'])}" + (f"&token={state.token}" if state.token else "")
                self._send_json(res)
                return

            if path == "/api/cloud/models":
                if body.get("delete_id"):
                    self._send_json(delete_custom_cloud_model(str(body["delete_id"])))
                    return
                res = save_custom_cloud_model(
                    name=str(body.get("name") or ""),
                    provider=str(body.get("provider") or "custom"),
                    model=str(body.get("model") or ""),
                    api_base=str(body.get("api_base") or ""),
                    modality=str(body.get("modality") or "llm"),
                    api_key=str(body.get("api_key") or ""),
                )
                self._send_json(res)
                return

            if path == "/api/plugins/install":
                tgt = str(body.get("target") or "all")
                self._send_json(install_plugin_target(tgt))
                return

            if path == "/api/plugins/import":
                res = import_universal_plugin(str(body.get("source") or ""))
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/skills/import_discovered":
                res = import_discovered_skill(
                    str(body.get("path") or ""),
                    scope=str(body.get("scope") or "global"),
                    cwd=state.cwd,
                )
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/mcp/connector":
                cid = str(body.get("id") or "").strip()
                sec = str(body.get("secret") or "").strip()
                res = install_curated_connector(cid, secret_value=sec)
                if res.get("ok") and body.get("probe"):
                    res["probe"] = get_dynamic_mcp_registry().probe_server(cid, timeout_s=12.0)
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/mcp/custom":
                res = upsert_custom_mcp_server(
                    name=str(body.get("name") or ""),
                    transport=str(body.get("transport") or "stdio"),
                    command=str(body.get("command") or ""),
                    args=list(body.get("args") or []) if isinstance(body.get("args"), list) else shlex.split(str(body.get("args") or "")),
                    url=str(body.get("url") or ""),
                    auth_token=str(body.get("token") or ""),
                )
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/mcp/toggle":
                res = toggle_or_remove_mcp_server(
                    str(body.get("id") or ""),
                    enabled=body.get("enabled") if "enabled" in body else None,
                    remove=bool(body.get("remove")),
                )
                self._send_json(res)
                return

            if path == "/api/3d/blender/launch":
                self._send_json(launch_blender_app())
                return

            if path == "/api/3d/blender/capture":
                res = capture_blender_live_state(
                    max_size=int(body.get("max_size") or 1100),
                    include_scene=bool(body.get("include_scene", True)),
                    fast=bool(body.get("fast", False)),
                )
                self._send_json(res, 200 if res.get("ok") else 503)
                return

            if path == "/api/3d/blender/control":
                res = control_blender_viewport(
                    action=str(body.get("action") or "orbit"),
                    yaw_deg=float(body.get("yaw_deg") or 0.0),
                    pitch_deg=float(body.get("pitch_deg") or 0.0),
                    zoom_factor=float(body.get("zoom_factor") or 1.0),
                    pan_x=float(body.get("pan_x") or 0.0),
                    pan_y=float(body.get("pan_y") or 0.0),
                    shading=str(body.get("shading") or ""),
                    target_name=str(body.get("target_name") or ""),
                    max_size=int(body.get("max_size") or 1100),
                    fast=bool(body.get("fast", False)),
                )
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/3d/blender/pick":
                res = pick_blender_object(
                    seq=int(body.get("seq") or 0),
                    x=float(body.get("x") or 0.5),
                    y=float(body.get("y") or 0.5),
                )
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/3d/blender/import":
                res = import_glb_into_blender(
                    state.cwd,
                    str(body.get("path") or ""),
                    clear_default_cube=bool(body.get("clear_default_cube", False)),
                )
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/3d/blender/export":
                res = export_blender_glb(
                    state.cwd,
                    str(body.get("out_path") or "media/models/blender_scene.glb"),
                )
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/3d/image_to_3d":
                res = run_image_to_3d(
                    state.cwd,
                    str(body.get("image_path") or ""),
                    backend=str(body.get("backend") or "auto"),
                    model=str(body.get("model") or "triposg"),
                    max_cost=float(body.get("max_cost") or 0.5),
                    import_to_blender=bool(body.get("import_to_blender", True)),
                    dry_run=bool(body.get("dry_run", False)),
                )
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/realtime/turn":
                res = run_realtime_voice_turn(
                    audio_pcm16_b64=str(body.get("audio_pcm16_b64") or ""),
                    sample_rate=int(body.get("sample_rate") or 16000),
                    text=str(body.get("text") or ""),
                    system_instruction=str(body.get("system_instruction") or ""),
                    business_context=str(body.get("business_context") or ""),
                    history=body.get("history") if isinstance(body.get("history"), list) else None,
                    tools=body.get("tools") if isinstance(body.get("tools"), list) else None,
                    provider=str(body.get("provider") or "auto"),
                    model=str(body.get("model") or state.model or ""),
                    api_base=str(body.get("api_base") or state.api_base or ""),
                    voice=str(body.get("voice") or "kokoro"),
                    lang=str(body.get("lang") or "auto"),
                    cwd=state.cwd,
                    use_rag=bool(body.get("use_rag", False)),
                    want_audio=bool(body.get("want_audio", True)),
                )
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/realtime/sms":
                res = run_realtime_sms(
                    action=str(body.get("action") or "reply"),
                    system_instruction=str(body.get("system_instruction") or ""),
                    business_context=str(body.get("business_context") or ""),
                    sender_address=str(body.get("sender_address") or ""),
                    incoming_body=str(body.get("incoming_body") or ""),
                    recent_history=body.get("recent_history") if isinstance(body.get("recent_history"), list) else None,
                    transcript_lines=body.get("transcript_lines") if isinstance(body.get("transcript_lines"), list) else None,
                    provider=str(body.get("provider") or "auto"),
                    model=str(body.get("model") or state.model or ""),
                    api_base=str(body.get("api_base") or state.api_base or ""),
                    cwd=state.cwd,
                    use_rag=bool(body.get("use_rag", False)),
                )
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/rag/index":
                res = index_workspace_rag(state.cwd, force=bool(body.get("force", False)))
                self._send_json(res)
                return

            if path == "/api/rag/query":
                res = query_workspace_rag(
                    state.cwd,
                    str(body.get("query") or ""),
                    top_k=int(body.get("top_k") or 8),
                )
                self._send_json(res)
                return

            if path == "/api/swarm/create":
                raw_tasks = body.get("tasks") or []
                tasks_list = [{"id": f"worker-{i+1}", "title": str(t), "prompt": str(t)} if isinstance(t, str) else t for i, t in enumerate(raw_tasks)]
                res = create_worktree_swarm(
                    state.cwd,
                    tasks_list,
                    flight_mode=bool(body.get("flight_mode", True)),
                    dry_run=bool(body.get("dry_run", False)),
                )
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/swarm/merge":
                res = check_and_merge_swarm(
                    str(body.get("swarm_id") or body.get("id") or ""),
                    apply_merge=bool(body.get("apply_merge", False)),
                    test_cmd=str(body.get("test_cmd") or ""),
                )
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/swarm/cleanup":
                res = cleanup_swarm(
                    str(body.get("swarm_id") or body.get("id") or ""),
                    delete_branches=bool(body.get("delete_branches", False)),
                )
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/director/plan":
                res = create_storyboard_plan(
                    str(body.get("logline") or body.get("topic") or "LocalKoder Film"),
                    shot_count=int(body.get("shot_count") or 5),
                    bpm=float(body.get("bpm") or 112.0),
                    style=str(body.get("style") or "Cinematic deep-sea neon noir, crisp 35mm anamorphic lens, rich rim light"),
                )
                self._send_json(res)
                return

            if path == "/api/director/approve":
                res = approve_storyboard_and_export_orb(
                    str(body.get("id") or ""),
                    state.cwd,
                )
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/egress":
                res = save_egress_policy(body if isinstance(body, dict) else {})
                self._send_json(res)
                return

            if path == "/api/lessons":
                res = lesson_pearl_action(
                    str(body.get("action") or "list"),
                    title=str(body.get("title") or ""),
                    step=str(body.get("step") or ""),
                    kind=str(body.get("kind") or "remember"),
                    summary=str(body.get("summary") or ""),
                    cwd=state.cwd,
                )
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/self_improve":
                if "codebase_locked" in body:
                    res = set_codebase_lock(bool(body.get("codebase_locked")))
                else:
                    res = run_self_improve_diagnose(state.cwd, test_cmd=str(body.get("test_cmd") or ""))
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/cast":
                res = manage_cast_library(
                    str(body.get("action") or "upsert"),
                    name=str(body.get("name") or ""),
                    kind=str(body.get("kind") or "character"),
                    style_prompt=str(body.get("style_prompt") or ""),
                    reference_images=body.get("reference_images") if isinstance(body.get("reference_images"), list) else None,
                    lora_path=str(body.get("lora_path") or ""),
                    seed=int(body.get("seed") or 42),
                    consent_confirmed=bool(body.get("consent_confirmed", False)),
                )
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/upscale":
                res = upscale_media_file(
                    state.cwd,
                    str(body.get("input_path") or ""),
                    scale=int(body.get("scale") or 2),
                    out_path=str(body.get("out_path") or ""),
                )
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/mcp/probe":
                sid_m = str(body.get("server") or body.get("id") or "").strip()
                res = get_dynamic_mcp_registry().probe_server(sid_m, timeout_s=15.0)
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/mcp/call":
                sid_m = str(body.get("server") or "").strip()
                t_name = str(body.get("tool") or "").strip()
                t_args = body.get("arguments") if isinstance(body.get("arguments"), dict) else {}
                res = get_dynamic_mcp_registry().call_tool(sid_m, t_name, t_args)
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/mcp/resource":
                sid_m = str(body.get("server") or "").strip()
                uri = str(body.get("uri") or "").strip()
                res = get_dynamic_mcp_registry().read_resource(sid_m, uri)
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if path == "/api/workspace/select":
                raw_dir = str(body.get("path") or "").strip()
                if not raw_dir:
                    self._send_json({"ok": False, "error": "Missing workspace path"}, 400)
                    return
                new_cwd = Path(raw_dir).expanduser().resolve()
                if not new_cwd.exists():
                    try:
                        new_cwd.mkdir(parents=True, exist_ok=True)
                    except OSError as e:
                        self._send_json({"ok": False, "error": str(e)}, 400)
                        return
                if not new_cwd.is_dir():
                    self._send_json({"ok": False, "error": f"Not a directory: {new_cwd}"}, 400)
                    return
                state.cwd = new_cwd
                if getattr(state, "snapshots", None) is not None:
                    state.snapshots.cwd = new_cwd
                if getattr(state, "preview_mgr", None) is not None:
                    state.preview_mgr.cwd = new_cwd
                self._send_json({"ok": True, "cwd": str(new_cwd)})
                return

            if path == "/api/wordpress/connect":
                res = wp_connect(
                    site_url=str(body.get("site_url") or ""),
                    username=str(body.get("username") or ""),
                    app_password=str(body.get("app_password") or ""),
                    verify=bool(body.get("verify", True)),
                )
                self._send_json(res)
                return

            if path == "/api/approve":
                aid = str(body.get("id") or "")
                dec = str(body.get("decision") or "deny").lower()
                pair = state.pending_approvals.get(aid)
                if pair:
                    evt, box = pair
                    box["decision"] = dec
                    if body.get("model") is not None:
                        box["model"] = str(body.get("model") or "")
                    if body.get("remember") is not None:
                        box["remember"] = "1" if body.get("remember") else ""
                    if body.get("safe_swap") is not None:
                        box["safe_swap"] = "1" if body.get("safe_swap") else "0"
                    evt.set()
                    self._send_json({"ok": True})
                else:
                    self._send_json({"ok": False, "error": "No pending approval"}, 404)
                return

            # OpenAI-compatible POST /v1/chat/completions & POST /v1/completions gateway
            if path in ("/v1/chat/completions", "/v1/completions"):
                if not state.api_base:
                    self._send_json({"error": {"message": "No upstream model connected in LocalKoder. Select a model in WebChat or pass -m/--api.", "type": "invalid_request_error"}}, 503)
                    return
                is_legacy = path == "/v1/completions"
                req_model = str(body.get("model") or state.model or "local")
                want_stream = bool(body.get("stream", False))
                if is_legacy:
                    pr = body.get("prompt") or ""
                    if isinstance(pr, list):
                        pr = "\n".join(str(x) for x in pr)
                    chat_msgs = [{"role": "user", "content": str(pr)}]
                else:
                    chat_msgs = list(body.get("messages") or [])

                # Agentic gateway mode (`model: "localkoder-agent"`) runs real sandboxed tools — BLOCKED in compute-only mode!
                if req_model == "localkoder-agent" and not is_legacy:
                    if self._is_compute_restricted():
                        state.security_guard.log_audit(
                            ip=req_ip, key_fp=key_fingerprint(state.token), scope="compute",
                            method="POST", path=path, status=403,
                            latency_ms=(time.perf_counter() - req_t0) * 1000.0, note="managed_agent_blocked_compute_mode",
                        )
                        self._send_json({"error": {"message": "Managed agent execution (`localkoder-agent`) is disabled in compute-only mode.", "type": "permission_error"}}, 403)
                        return
                    full_msgs = [{"role": "system", "content": MODE_SYSTEM_PROMPTS["coding"]}] + chat_msgs
                    final_txt = ""
                    last_stats: dict[str, Any] = {}
                    for _t in range(8):
                        txt, _thk, tcalls, last_stats = _stream_openai_completion(
                            state.api_base, state.api_key, state.model or "local", full_msgs, AGENT_TOOLS_SCHEMA, threading.Event(), lambda _e: None
                        )
                        final_txt = txt
                        if not tcalls:
                            break
                        full_msgs.append({"role": "assistant", "content": txt or "", "tool_calls": tcalls})
                        for tc in tcalls:
                            fn = tc["function"]["name"]
                            try:
                                fa = json.loads(tc["function"]["arguments"] or "{}")
                            except Exception:
                                fa = {}
                            tr = _execute_web_tool(state.cwd, fn, fa, sandbox=state.sandbox)
                            full_msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": tr.get("output") or tr.get("error") or "done"})
                    cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                    if want_stream:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.end_headers()
                        chunk = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": req_model, "choices": [{"index": 0, "delta": {"role": "assistant", "content": final_txt}, "finish_reason": "stop"}]}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                        return
                    self._send_json({
                        "id": cid, "object": "chat.completion", "created": int(time.time()), "model": req_model,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": final_txt}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 0, "completion_tokens": last_stats.get("tokens", 0), "total_tokens": last_stats.get("tokens", 0)},
                    })
                    return

                # Standard OpenAI proxy to active upstream backend (Local / Modal / RunPod / Cloud)
                up_body = dict(body)
                up_body["model"] = state.model if req_model in ("", "local", "default") else req_model
                if is_legacy:
                    up_body = {
                        "model": state.model or req_model,
                        "messages": chat_msgs,
                        "max_tokens": int(body.get("max_tokens") or 512),
                        "temperature": float(body.get("temperature", 0.4)),
                        "stream": False,
                    }
                hdrs = {"Content-Type": "application/json"}
                if state.api_key:
                    hdrs["Authorization"] = f"Bearer {state.api_key}"
                up_req = urllib.request.Request(
                    f"{state.api_base.rstrip('/')}/chat/completions",
                    data=json.dumps(up_body).encode("utf-8"),
                    headers=hdrs,
                )
                if state.token:
                    state.security_guard.log_audit(
                        ip=req_ip, key_fp=key_fingerprint(state.token), scope="compute" if self._is_compute_restricted() else state.server_mode,
                        method="POST", path=path, status=200,
                        latency_ms=(time.perf_counter() - req_t0) * 1000.0, note=f"model={up_body.get('model','')[:40]}",
                    )
                try:
                    with state.security_guard.gpu_sem:
                        with urllib.request.urlopen(up_req, timeout=180) as ur:
                            if want_stream and not is_legacy:
                                self.send_response(200)
                                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                                self._send_security_headers(is_api=True)
                                self.end_headers()
                                for line in ur:
                                    self.wfile.write(line)
                                    self.wfile.flush()
                                return
                            raw_resp = json.loads(ur.read().decode("utf-8", errors="replace"))
                            if is_legacy:
                                txt = (((raw_resp.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
                                self._send_json({
                                    "id": f"cmpl-{uuid.uuid4().hex[:12]}",
                                    "object": "text_completion",
                                    "created": int(time.time()),
                                    "model": up_body["model"],
                                    "choices": [{"text": txt, "index": 0, "finish_reason": "stop"}],
                                    "usage": raw_resp.get("usage") or {},
                                })
                                return
                            self._send_json(raw_resp)
                except Exception as e:
                    err_msg = "Upstream inference server unreachable" if self._is_compute_restricted() else str(e)
                    self._send_json({"error": {"message": err_msg, "type": "upstream_error"}}, 502)
                return

            # Remote Media Gateway (Safe GPU Swap inside an isolated disposable temp dir on Home Host)
            if path == "/v1/media/generate":
                if not state.allow_media:
                    self._send_json({"ok": False, "error": "Media generation disabled on this host"}, 403)
                    return
                mod_norm = str(body.get("modality") or "image").lower()
                prompt = str(body.get("prompt") or "").strip()[:1200]
                if not prompt:
                    self._send_json({"ok": False, "error": "Missing prompt"}, 400)
                    return
                t_m0 = time.perf_counter()
                with state.security_guard.gpu_sem:
                    if mod_norm in ("audio", "voice", "tts"):
                        out_dir = Path(tempfile.mkdtemp(prefix="lk_srv_tts_"))
                        try:
                            res_tts = synthesize_speech(prompt, out_dir, voice=str(body.get("voice") or "af_heart"))
                            if not res_tts.get("ok") or not res_tts.get("path"):
                                self._send_json({"ok": False, "error": res_tts.get("error") or "Voice synthesis failed"}, 500)
                                return
                            ap = Path(res_tts["path"])
                            raw_b = ap.read_bytes()
                            ext = ap.suffix or ".wav"
                            mime = "audio/mpeg" if ext == ".mp3" else "audio/wav"
                            self._send_json({
                                "ok": True, "mime": mime, "ext": ext,
                                "model": res_tts.get("model") or "kokoro-82m",
                                "elapsed_s": round(time.perf_counter() - t_m0, 2),
                                "b64": base64.b64encode(raw_b).decode("ascii"),
                            })
                        finally:
                            shutil.rmtree(out_dir, ignore_errors=True)
                        return
                    if not shutil.which("openlocal-media"):
                        self._send_json({"ok": False, "error": "openlocal-media not installed on Home Host"}, 503)
                        return
                    tmp_ws = Path(tempfile.mkdtemp(prefix="lk_srv_media_"))
                    try:
                        arr_k = "videos" if mod_norm == "video" else "images"
                        ext = ".mp4" if mod_norm == "video" else ".png"
                        item: dict[str, Any] = {"prompt": prompt, "out": f"out{ext}"}
                        if body.get("init_image_b64") and mod_norm == "video":
                            init_p = tmp_ws / "init.png"
                            init_p.write_bytes(base64.b64decode(str(body["init_image_b64"])))
                            item["image"] = str(init_p)
                        mr = _run_openlocal_media(tmp_ws, {arr_k: [item]})
                        out_f = tmp_ws / f"out{ext}"
                        if not out_f.is_file():
                            cands = [p for p in tmp_ws.rglob("*") if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".mp4", ".wav", ".mp3")]
                            out_f = cands[0] if cands else out_f
                        if not out_f.is_file():
                            self._send_json({"ok": False, "error": mr.get("error") or "Media generation produced no file"}, 500)
                            return
                        raw_b = out_f.read_bytes()
                        mime = "video/mp4" if out_f.suffix.lower() == ".mp4" else "image/png"
                        self._send_json({
                            "ok": True, "mime": mime, "ext": out_f.suffix.lower(),
                            "model": str(mr.get("model") or mod_norm),
                            "elapsed_s": round(time.perf_counter() - t_m0, 2),
                            "b64": base64.b64encode(raw_b).decode("ascii"),
                        })
                    finally:
                        shutil.rmtree(tmp_ws, ignore_errors=True)
                return

            if path == "/v1/audio/speech":
                if not state.allow_voice:
                    self._send_json({"error": "Voice synthesis disabled on this host"}, 403)
                    return
                txt = str(body.get("input") or body.get("text") or "").strip()[:2000]
                if not txt:
                    self._send_json({"error": "Missing input text"}, 400)
                    return
                out_dir = Path(tempfile.mkdtemp(prefix="lk_srv_speech_"))
                try:
                    res_s = synthesize_speech(txt, out_dir, voice=str(body.get("voice") or "af_heart"))
                    if not res_s.get("ok") or not res_s.get("path"):
                        self._send_json({"error": res_s.get("error") or "TTS failed"}, 500)
                        return
                    ap = Path(res_s["path"])
                    raw_b = ap.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/mpeg" if ap.suffix == ".mp3" else "audio/wav")
                    self.send_header("Content-Length", str(len(raw_b)))
                    self._send_security_headers(is_api=True)
                    self.end_headers()
                    self.wfile.write(raw_b)
                finally:
                    shutil.rmtree(out_dir, ignore_errors=True)
                return

            if path == "/v1/audio/transcriptions":
                if not state.allow_voice:
                    self._send_json({"error": "Voice transcription disabled on this host"}, 403)
                    return
                b64 = str(body.get("data_b64") or "").strip()
                if not b64:
                    self._send_json({"error": "Missing data_b64 audio payload"}, 400)
                    return
                ext = "." + re.sub(r"[^a-z0-9]", "", str(body.get("ext") or "wav").lower())
                out_dir = Path(tempfile.mkdtemp(prefix="lk_srv_stt_"))
                try:
                    ap = out_dir / f"in{ext}"
                    ap.write_bytes(base64.b64decode(b64))
                    res_t = transcribe_audio(ap, language=str(body.get("language") or ""))
                    self._send_json({"text": res_t.get("text") or "", "ok": bool(res_t.get("ok")), "engine": res_t.get("engine") or ""})
                finally:
                    shutil.rmtree(out_dir, ignore_errors=True)
                return

            if path == "/api/upload":
                name = os.path.basename(str(body.get("name") or "file"))
                mime = str(body.get("mime") or mimetypes.guess_type(name)[0] or "application/octet-stream")
                raw = base64.b64decode(body.get("data_b64") or "")
                low = name.lower()
                if mime.startswith("image/") or low.endswith((".png", ".jpg", ".jpeg", ".webp", ".tiff", ".tif", ".bmp")):
                    info = _optimize_image_to_data_url(raw, filename=name)
                    info["ok"] = True
                    self._send_json(info)
                    return
                safe_name = f"{int(time.time()*1000)}_{re.sub(r'[^A-Za-z0-9._-]', '_', name)}"
                dest = state.upload_dir / safe_name
                dest.write_bytes(raw)
                tok_q = f"&token={urllib.parse.quote(state.token)}" if state.token else ""
                file_url = f"/api/upload_file?name={urllib.parse.quote(safe_name)}{tok_q}"
                if mime.startswith("video/") or low.endswith((".mp4", ".mov", ".webm", ".mkv")):
                    kfs = _extract_video_keyframes(dest, max_frames=5)
                    self._send_json({"ok": True, "kind": "video", "name": name, "mime": mime, "file_url": file_url, "keyframes": kfs})
                    return
                if mime.startswith("audio/") or low.endswith((".wav", ".mp3", ".m4a", ".ogg", ".webm")):
                    fmt = Path(name).suffix.lstrip(".").lower() or "wav"
                    transcript = _transcribe_audio_fallback(dest)
                    self._send_json({
                        "ok": True,
                        "kind": "audio",
                        "name": name,
                        "mime": mime,
                        "format": fmt,
                        "file_url": file_url,
                        "data_b64": base64.b64encode(raw).decode("ascii"),
                        "transcript": transcript,
                    })
                    return
                self._send_json({"ok": False, "error": f"Unsupported file type: {mime}"})
                return

            if path == "/api/media/make":
                kind = str(body.get("kind") or "image").lower()
                target = str(body.get("target") or "auto").lower()
                prompt = str(body.get("prompt") or "").strip()
                fname = str(body.get("filename") or "").strip()
                mod_norm = "audio" if kind in ("voice", "music", "sfx", "audio") else ("image" if kind in ("image", "edit_image") else "video")
                stack = load_stack()
                has_remote = bool(isinstance(stack.get(mod_norm), dict) and stack[mod_norm].get("url"))
                has_local = bool(shutil.which("openlocal-media"))
                use_remote = (target == "remote") or (target == "auto" and (not has_local or has_remote))
                if use_remote and (has_remote or target == "remote"):
                    src_p = _safe_workspace_path(state.cwd, str(body.get("source_image"))) if body.get("source_image") else None
                    self._send_json(remote_generate_media(mod_norm, prompt, state.cwd, out_rel=fname, init_image_path=src_p))
                    return
                if kind == "edit_image":
                    src = body.get("source_image") or ""
                    res = _execute_web_tool(state.cwd, "edit_image", {"source_image": src, "instruction": prompt, "out": fname})
                    self._send_json(res)
                    return
                key_map = {"image": "images", "sfx": "sfx", "music": "music", "voice": "sfx", "video": "videos"}
                arr_k = key_map.get(kind, "images")
                item: dict[str, Any] = {"prompt": prompt}
                chosen_model = str(body.get("model") or "").strip()
                if chosen_model and chosen_model != "remote":
                    item["model"] = chosen_model
                if fname:
                    item["out"] = fname
                src_i = str(body.get("source_image") or "").strip()
                if src_i and kind == "video":
                    sp = Path(src_i).resolve() if os.path.isabs(src_i) else _safe_workspace_path(state.cwd, src_i)
                    if sp.is_file():
                        item["image"] = str(sp)
                self._send_json(_run_openlocal_media(state.cwd, {arr_k: [item]}))
                return

            if path == "/api/select_model":
                prov = str(body.get("provider") or "local").lower()
                mod = str(body.get("model") or "")
                quant = str(body.get("quant") or "")
                api_b = body.get("api_base")
                if api_b:
                    state.api_base = str(api_b).rstrip("/")
                    state.model = mod
                    k = get_credential(prov)
                    state.api_key = k if isinstance(k, str) else ""
                    self._send_json({"ok": True, "model": state.model, "api_base": state.api_base})
                    return
                if prov in ("openrouter", "openai", "anthropic", "gemini", "mistral", "groq", "deepseek", "xai", "fireworks", "together", "ollama", "lmstudio"):
                    sp = parse_model_spec(f"{prov}/{mod}")
                    state.api_base = (sp.api_base or "").rstrip("/")
                    state.model = sp.model
                    k = get_credential(prov)
                    state.api_key = k if isinstance(k, str) else ""
                    self._send_json({"ok": True, "model": state.model, "api_base": state.api_base})
                    return
                if prov == "runpod":
                    r = runpod_launch(mod, quant=quant or "UD-Q5_K_M")
                    if r.get("ok"):
                        state.api_base = r["api_base"].rstrip("/")
                        state.model = r["model"]
                    self._send_json(r)
                    return
                if prov == "modal":
                    if body.get("url"):
                        r = modal_connect(body["url"], model=mod, modality=str(body.get("modality") or "llm"))
                    else:
                        r = modal_deploy_llm(mod, quant=quant or "UD-Q4_K_XL", dry_run=bool(body.get("dry_run")))
                    if r.get("ok") and r.get("api_base") and r.get("modality", "llm") == "llm":
                        state.api_base = r["api_base"].rstrip("/")
                        state.model = r.get("model") or mod
                    self._send_json(r)
                    return
                # Local HF repo: auto-evict previous local model to free GPU VRAM BEFORE booting the new model!
                _, _, is_moe = parse_params_from_repo(mod)
                verdict = str(body.get("verdict") or "ok")
                if body.get("launch_now") and "qwen4-35b" in mod.lower() and (Path.home() / "x" / "qwen4" / "run_safe.sh").is_file():
                    evicted = None
                    if not body.get("keep_existing"):
                        t_ev0 = time.perf_counter()
                        evicted = evict_local_models(wait=True)
                        if evicted and (evicted.get("pids") or evicted.get("ollama_unloaded")):
                            record_timing("evict", "local_llm", time.perf_counter() - t_ev0)
                    gq = _launch_guarded_qwen4(quant or "UD-Q2_K_XL")
                    if gq.get("ok"):
                        state.api_base = gq["api_base"]
                        state.model = gq["model"]
                        gq["evicted"] = evicted
                    self._send_json(gq)
                    return
                if body.get("launch_now") and shutil.which("llama-server"):
                    evicted = None
                    if not body.get("keep_existing"):
                        t_ev0 = time.perf_counter()
                        evicted = evict_local_models(wait=True)
                        if evicted and (evicted.get("stopped_llama_pids") or evicted.get("stopped_ollama_models")):
                            record_timing("evict", "local_llm", time.perf_counter() - t_ev0)
                    opt = build_optimal_launch_cmd(mod, quant=quant, ctx=32768, is_moe=is_moe, verdict=verdict)
                    log_dir = Path.home() / ".localcoder" / "logs"
                    log_dir.mkdir(parents=True, exist_ok=True)
                    lp = opt["port"]
                    log_path = log_dir / f"lk_server_{lp}.log"
                    log_f = open(log_path, "wb")
                    t_ld0 = time.perf_counter()
                    proc = subprocess.Popen(shlex.split(opt["cmd"]), stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
                    for _ in range(900):
                        if proc.poll() is not None:
                            log_f.close()
                            self._send_json({"ok": False, "error": f"llama-server exited early (code {proc.returncode}). Log: {log_path}", "evicted": evicted})
                            return
                        try:
                            with urllib.request.urlopen(f"http://127.0.0.1:{lp}/health", timeout=1) as hr:
                                if hr.status == 200:
                                    log_f.close()
                                    load_s = round(time.perf_counter() - t_ld0, 2)
                                    mem_ld = get_live_memory()
                                    state.api_base = f"http://127.0.0.1:{lp}/v1"
                                    state.model = f"{mod}:{quant}" if quant else mod
                                    record_timing(
                                        "load_llm",
                                        normalize_model_key(mod, quant),
                                        load_s,
                                        gpu_gb=float(mem_ld.get("wired_gib") or 0.0),
                                        quant=quant,
                                    )
                                    self._send_json({"ok": True, "model": state.model, "api_base": state.api_base, "evicted": evicted, "load_s": load_s})
                                    return
                        except Exception:
                            pass
                        time.sleep(1)
                    log_f.close()
                    self._send_json({"ok": False, "error": f"Timed out waiting for llama-server on :{lp}. Log: {log_path}", "evicted": evicted})
                    return
                opt = build_optimal_launch_cmd(mod, quant=quant, ctx=32768, is_moe=is_moe, verdict=verdict)
                self._send_json({
                    "ok": False,
                    "launch_cmd": opt["cmd"],
                    "port": opt["port"],
                    "notes": opt["notes"],
                    "can_launch_local": bool(shutil.which("llama-server")),
                })
                return

            if path == "/api/chat":
                if not state.api_base:
                    self._send_json({"error": "No model connected"}, 400)
                    return
                state.abort_evt.clear()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                mode = str(body.get("mode") or "coding")
                perm_mode = str(body.get("perm_mode") or state.perm_mode or "auto").lower()
                sandbox_mode = str(body.get("sandbox") or state.sandbox or "workspace").lower()
                sid = str(body.get("session_id") or state.session_id or "")
                if not sid:
                    sid = state.sessions.create(title=(str(body.get("message") or "Chat")[:56]), model=state.model, mode=mode, cwd=str(state.cwd))["id"]
                    state.session_id = sid

                run_abort = threading.Event()
                run_pause = threading.Event()
                run_pause.set()
                run_rec: dict[str, Any] = {
                    "status": "running",
                    "stage": "Prefilling prompt",
                    "detail": "",
                    "started_at": time.time(),
                    "tokens": 0,
                    "model": state.model,
                    "abort_evt": run_abort,
                    "pause_evt": run_pause,
                    "client_alive": True,
                }
                state.active_runs[sid] = run_rec

                def emit(ev: dict[str, Any]) -> None:
                    et = ev.get("type")
                    if et == "stage":
                        if ev.get("stage") == "prefill":
                            run_rec["stage"] = "Prefilling prompt"
                        elif ev.get("stage") == "tool_draft":
                            run_rec["stage"] = f"Drafting {ev.get('name') or 'tool'}"
                            run_rec["detail"] = f"{round(float(ev.get('bytes') or 0)/1024, 1)} KB streamed"
                    elif et == "thinking":
                        run_rec["stage"] = "Reasoning"
                        run_rec["tokens"] = int(run_rec["tokens"]) + 1
                        prev_d = (run_rec.get("detail") or "") + str(ev.get("delta") or "")
                        run_rec["detail"] = re.sub(r"[`*_#\s]+", " ", prev_d).strip()[-90:]
                    elif et == "token":
                        run_rec["stage"] = "Streaming reply"
                        run_rec["tokens"] = int(run_rec["tokens"]) + 1
                    elif et == "gpu_swap":
                        run_rec["stage"] = f"GPU Swap ({ev.get('to_model') or ev.get('phase')})"
                        run_rec["detail"] = f"Phase: {ev.get('phase')} · {round(float(ev.get('elapsed_s') or 0))}s / ~{ev.get('eta_s') or 95}s"
                    elif et == "tool_call":
                        run_rec["stage"] = f"Running {ev.get('name')}"
                        run_rec["detail"] = json.dumps(ev.get("args") or {})[:80]

                    if not run_rec["client_alive"]:
                        return
                    if (run_abort.is_set() or state.abort_evt.is_set()) and et not in ("done", "error"):
                        return
                    try:
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        # Keep agent running cleanly in background if user switched sessions/tabs!
                        run_rec["client_alive"] = False

                emit({"type": "session_started", "session_id": sid})
                raw_user_text = str(body.get("message") or "").strip()
                atts = body.get("attachments") or []
                # Tier-1 Reflex (<50ms, 0 LLM tokens) for instant deterministic ops (GPU status, evict, RAG index, AST map)
                if raw_user_text and not atts:
                    _t0_ref = time.time()
                    _reflex = try_tier1_reflex(raw_user_text, state.cwd)
                    if _reflex is not None:
                        _ref_ms = float(_reflex.get("elapsed_ms") or round((time.time() - _t0_ref) * 1000, 1))
                        _ref_txt = str(_reflex.get("text") or json.dumps(_reflex.get("data") or _reflex, indent=2))
                        state.sessions.append_event(sid, {"type": "message", "role": "user", "content": raw_user_text})
                        emit({"type": "token", "delta": _ref_txt})
                        state.sessions.append_event(sid, {"type": "message", "role": "assistant", "content": _ref_txt, "stats": {"reflex": True, "ttft_ms": _ref_ms, "tokens": 0}})
                        run_rec["status"] = "done"
                        state.active_runs.pop(sid, None)
                        emit({"type": "done", "stats": {"reflex": True, "reflex_intent": _reflex.get("name"), "ttft_ms": _ref_ms, "tokens": 0, "tps": 0}})
                        return
                sys_prompt = MODE_SYSTEM_PROMPTS.get(mode, MODE_SYSTEM_PROMPTS["coding"])
                # Inject optional user custom system instructions (~/.localkoder/SYSTEM.md)
                _sys_custom = Path.home() / ".localkoder" / "SYSTEM.md"
                if _sys_custom.is_file():
                    _ct = _sys_custom.read_text(encoding="utf-8", errors="replace").strip()
                    if _ct:
                        sys_prompt += f"\n\n## Custom User Instructions\n{_ct[:2000]}"
                # Inject bounded Hermes-style memory + 0-token skill index (names & 1-line descriptions only)
                mem_blk = state.memory.build_prompt_block()
                if mem_blk:
                    sys_prompt += f"\n\n## Persistent Memory\n{mem_blk}"
                sk_list = state.skills.list_skills()
                if sk_list and mode != "chat":
                    sk_idx = "\n".join(f"- {s['name']}: {s['description']}" for s in sk_list[:12])
                    sys_prompt += f"\n\n## Available On-Demand Skills (call load_skill(name) when relevant)\n{sk_idx}"
                mcp_idx = get_dynamic_mcp_registry().prompt_index_line()
                if mcp_idx and mode != "chat":
                    sys_prompt += f"\n\n## Dynamic MCP Connectors\n{mcp_idx}"
                # Dynamic Intent Playbook Router: keep human prompts 100% plain English while
                # automatically activating the exact engineering contract for NEW websites or WordPress!
                if mode == "coding" and raw_user_text:
                    if re.search(r"\b(wordpress|wp[\s_-]?theme|gutenberg|fse)\b", raw_user_text, re.IGNORECASE) and not (state.cwd / "wp-theme" / "style.css").is_file():
                        _sk = state.skills.load_skill("wordpress-playground")
                        if _sk.get("ok") and _sk.get("content"):
                            sys_prompt += f"\n\n## Active Playbook (Auto-Loaded for WordPress)\n{_sk['content']}"
                    elif re.search(r"\b(website|landing\s*page|web\s*app|homepage|portfolio|storefront|aquarium|restaurant|cafe|saas|showcase|site)\b", raw_user_text, re.IGNORECASE) and not (state.cwd / "index.html").is_file():
                        _sk = state.skills.load_skill("lovable-web-builder")
                        if _sk.get("ok") and _sk.get("content"):
                            sys_prompt += f"\n\n## Active Playbook (Auto-Loaded for Multi-Modal Website)\n{_sk['content']}"
                msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
                for h in (body.get("history") or [])[-16:]:
                    if isinstance(h, dict) and h.get("role") in ("user", "assistant"):
                        msgs.append({"role": h["role"], "content": h.get("content", "")})

                user_text, _at_files = expand_at_file_mentions(state.cwd, raw_user_text)
                state.sessions.append_event(sid, {"type": "message", "role": "user", "content": raw_user_text or "[media attachment]"})
                if atts:
                    parts: list[dict[str, Any]] = []
                    extra_notes: list[str] = []
                    for a in atts:
                        k = a.get("kind")
                        if k == "image" and a.get("data_url"):
                            parts.append({"type": "image_url", "image_url": {"url": a["data_url"]}})
                            extra_notes.append(f"[Attached image: {a.get('name')}]")
                        elif k == "video":
                            kfs = a.get("keyframes") or []
                            for kf in kfs:
                                parts.append({"type": "image_url", "image_url": {"url": kf["data_url"]}})
                            extra_notes.append(f"[Attached video '{a.get('name')}' — {len(kfs)} keyframes extracted in chronological order]")
                        elif k == "audio":
                            if a.get("data_b64"):
                                parts.append({"type": "input_audio", "input_audio": {"data": a["data_b64"], "format": a.get("format", "wav")}})
                            if a.get("transcript"):
                                extra_notes.append(f"[Audio transcript of '{a.get('name')}']: {a['transcript']}")
                            else:
                                extra_notes.append(f"[Attached audio: {a.get('name')}]")
                    full_txt = "\n".join(extra_notes + ([user_text] if user_text else ["Analyze the attached media carefully."]))
                    parts.insert(0, {"type": "text", "text": full_txt})
                    msgs.append({"role": "user", "content": parts})
                else:
                    msgs.append({"role": "user", "content": user_text})

                tools = _select_tools_for_turn(mode, raw_user_text, body.get("history") or [])
                last_stats: dict[str, Any] = {}
                final_assistant_txt = ""
                run_artifacts: list[str] = []
                try:
                    for _turn in range(20):
                        while not run_pause.is_set() and not run_abort.is_set() and not state.abort_evt.is_set():
                            time.sleep(0.15)
                        if run_abort.is_set() or state.abort_evt.is_set():
                            break
                        send_msgs = _compact_turn_messages(msgs)
                        try:
                            txt, _thk, tcalls, last_stats = _stream_openai_completion(
                                state.api_base, state.api_key, state.model, send_msgs, tools, run_abort, emit, pause_evt=run_pause
                            )
                        except Exception as primary_err:
                            # Automatic Hermes-style Fallback Chain on primary failure!
                            recovered = False
                            for fb in state.fallbacks.load():
                                fb_base = fb.get("api_base")
                                if not fb_base:
                                    continue
                                fb_key = get_credential(fb.get("provider", ""))
                                emit({"type": "thinking", "delta": f"\n[Fallback] Primary error ({primary_err}); switching to {fb['spec']}...\n"})
                                try:
                                    txt, _thk, tcalls, last_stats = _stream_openai_completion(
                                        fb_base, fb_key if isinstance(fb_key, str) else "", fb["model"], send_msgs, tools, run_abort, emit, pause_evt=run_pause
                                    )
                                    recovered = True
                                    break
                                except Exception:
                                    continue
                            if not recovered:
                                raise primary_err
                        if last_stats.get("tokens"):
                            mem_st = get_live_memory()
                            record_timing(
                                "llm_turn",
                                normalize_model_key(state.model),
                                max(0.05, float(last_stats.get("ttft_ms") or 100) / 1000.0),
                                gpu_gb=float(mem_st.get("wired_gib") or 0.0),
                                tokens=int(last_stats.get("tokens") or 0),
                                tps=float(last_stats.get("tps") or 0.0),
                            )
                        if txt:
                            final_assistant_txt += txt
                        if not tcalls:
                            break
                        msgs.append({"role": "assistant", "content": txt or "", "tool_calls": tcalls})
                        for tc in tcalls:
                            while not run_pause.is_set() and not run_abort.is_set() and not state.abort_evt.is_set():
                                time.sleep(0.15)
                            if run_abort.is_set() or state.abort_evt.is_set():
                                break
                            fname = tc["function"]["name"]
                            try:
                                fargs = json.loads(tc["function"]["arguments"] or "{}")
                            except Exception:
                                fargs = {}
                            # Permission / YOLO gate (Ask -> every write/bash/media; Auto -> bash only; YOLO -> auto all)
                            needs_approval = False
                            if perm_mode == "ask" and fname not in ("list_files", "read_file", "clinical_score_calc", "generate_media") and fname not in state.always_approved:
                                needs_approval = True
                            elif perm_mode == "auto" and fname == "bash" and fname not in state.always_approved:
                                needs_approval = True
                            if needs_approval:
                                aid = f"ap_{uuid.uuid4().hex[:8]}"
                                evt = threading.Event()
                                dbox: dict[str, str] = {"decision": "deny"}
                                state.pending_approvals[aid] = (evt, dbox)
                                emit({"type": "approval_request", "id": aid, "name": fname, "args": fargs, "sandbox": sandbox_mode})
                                evt.wait(timeout=300)
                                state.pending_approvals.pop(aid, None)
                                dec = dbox.get("decision", "deny")
                                if dec == "always":
                                    state.always_approved.add(fname)
                                elif dec != "approve":
                                    emit({"type": "tool_call", "id": tc["id"], "name": fname, "args": fargs})
                                    emit({"type": "tool_result", "id": tc["id"], "ok": False, "error": "Denied by user"})
                                    msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": "User denied tool execution."})
                                    continue
                            # Interactive Media Model Chooser + Live Safe GPU Swap + Wait-Until-Generated Pipeline!
                            if fname == "generate_media":
                                raw_items = fargs.get("items") if isinstance(fargs.get("items"), list) and fargs.get("items") else None
                                style_prefix = str(fargs.get("style_prefix") or "").strip()
                                batch_items: list[dict[str, Any]] = []
                                if raw_items:
                                    for bi in raw_items:
                                        if isinstance(bi, dict) and bi.get("prompt"):
                                            pr_b = str(bi["prompt"]).strip()
                                            if style_prefix and style_prefix.lower() not in pr_b.lower():
                                                pr_b = f"{style_prefix}. {pr_b}"
                                            batch_items.append({
                                                "kind": str(bi.get("kind") or fargs.get("kind") or "image").lower(),
                                                "prompt": pr_b,
                                                "filename": bi.get("filename") or bi.get("out") or "",
                                                "model": str(bi.get("model") or fargs.get("model") or "").strip(),
                                                "source_image": str(bi.get("source_image") or bi.get("image") or bi.get("init_image") or "").strip(),
                                                "extend_from": str(bi.get("extend_from") or "").strip(),
                                                "seconds": bi.get("seconds") or fargs.get("seconds"),
                                            })
                                else:
                                    pr_s = str(fargs.get("prompt") or "").strip()
                                    if style_prefix and style_prefix.lower() not in pr_s.lower():
                                        pr_s = f"{style_prefix}. {pr_s}"
                                    batch_items.append({
                                        "kind": str(fargs.get("kind") or "image").lower(),
                                        "prompt": pr_s,
                                        "filename": fargs.get("filename") or "",
                                        "model": str(fargs.get("model") or "").strip(),
                                        "source_image": str(fargs.get("source_image") or fargs.get("image") or fargs.get("init_image") or "").strip(),
                                        "extend_from": str(fargs.get("extend_from") or "").strip(),
                                        "seconds": fargs.get("seconds"),
                                    })

                                primary_kind = batch_items[0]["kind"] if batch_items else "image"
                                primary_prompt = batch_items[0]["prompt"] if batch_items else ""
                                # Auto-bind most recent image when user says "make it move" / "animate it" (or attached an image!)
                                if primary_kind == "video" and batch_items and not batch_items[0].get("source_image") and not batch_items[0].get("extend_from"):
                                    # 1. Uploaded image in this turn
                                    for _a in atts:
                                        if isinstance(_a, dict) and _a.get("kind") == "image" and _a.get("file_url") and "name=" in str(_a["file_url"]):
                                            _up = (state.upload_dir / os.path.basename(urllib.parse.unquote(str(_a["file_url"]).split("name=", 1)[1]))).resolve()
                                            if _up.is_file():
                                                batch_items[0]["source_image"] = str(_up)
                                                break
                                    # 2. Latest generated/referenced image in chat history when user says "make it move" / "animate it"
                                    if not batch_items[0].get("source_image") and re.search(
                                        r"\b(make\s+it\s+move|animate\s+(?:it|this|that|the\s+image|the\s+photo|the\s+picture)|bring\s+it\s+to\s+life|turn\s+(?:it|this|that)\s+into\s+(?:a\s+)?video|i2v|image[\s-]to[\s-]video)\b",
                                        raw_user_text,
                                        re.IGNORECASE,
                                    ):
                                        _img_re = re.compile(r"(?:/[A-Za-z0-9._\-/]+|\bmedia/[A-Za-z0-9._\-/]+|\b[A-Za-z0-9._\-]+/[A-Za-z0-9._\-/]+)\.(?:png|jpe?g|webp)\b", re.IGNORECASE)
                                        for _h in reversed(body.get("history") or []):
                                            _hc = str(_h.get("content") or "") if isinstance(_h, dict) else ""
                                            for _cand in reversed(_img_re.findall(_hc)):
                                                try:
                                                    _cp = Path(_cand).resolve() if os.path.isabs(_cand) else _safe_workspace_path(state.cwd, _cand)
                                                    if _cp.is_file():
                                                        batch_items[0]["source_image"] = str(_cp)
                                                        break
                                                except Exception:
                                                    pass
                                            if batch_items[0].get("source_image"):
                                                break
                                primary_task = (
                                    "video_i2v" if (primary_kind == "video" and batch_items[0].get("source_image"))
                                    else ("video_t2v" if primary_kind == "video" else primary_kind)
                                )
                                clip_secs = int(batch_items[0].get("seconds") or 3)
                                pol = get_media_policy()
                                hw_now = get_hardware_profile()
                                mem_now = get_live_memory()
                                budget_gb = float(hw_now.get("gpu_budget_gb") or 17.8)
                                wired_before = float(mem_now.get("wired_gib") or 0.0)
                                swap_before = float(mem_now.get("swap_gib") or 0.0)
                                is_local_llm = bool(state.api_base and ("127.0.0.1" in state.api_base or "localhost" in state.api_base))
                                safe_swap = bool(pol.get("safe_swap", True)) and is_local_llm
                                opts = _get_media_options(
                                    primary_kind,
                                    task=primary_task,
                                    count=len(batch_items),
                                    llm_model=state.model,
                                    safe_swap=safe_swap,
                                    seconds_clip=clip_secs,
                                )

                                chosen_model = batch_items[0].get("model") or ""
                                policy_mode = "yolo" if perm_mode == "yolo" else pol.get("policy", "ask")
                                route_info: dict[str, Any] = {}

                                if not chosen_model:
                                    if policy_mode == "ask":
                                        aid = f"mc_{uuid.uuid4().hex[:8]}"
                                        evt = threading.Event()
                                        dbox = {"decision": "deny", "model": "", "remember": "", "safe_swap": "1" if safe_swap else "0"}
                                        state.pending_approvals[aid] = (evt, dbox)
                                        emit({
                                            "type": "media_model_choice",
                                            "id": aid,
                                            "kind": primary_kind,
                                            "task": primary_task,
                                            "prompt": f"Batch ({len(batch_items)} items): {primary_prompt}" if len(batch_items) > 1 else primary_prompt,
                                            "options": opts,
                                            "gpu_now_gb": wired_before,
                                            "gpu_budget_gb": budget_gb,
                                            "swap_gb": swap_before,
                                            "default_safe_swap": safe_swap,
                                        })
                                        evt.wait(timeout=300)
                                        state.pending_approvals.pop(aid, None)
                                        if dbox.get("decision") != "pick" or not dbox.get("model"):
                                            emit({"type": "tool_call", "id": tc["id"], "name": fname, "args": fargs})
                                            emit({"type": "tool_result", "id": tc["id"], "ok": False, "error": "Media generation cancelled by user"})
                                            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": "User cancelled media generation."})
                                            continue
                                        chosen_model = dbox["model"]
                                        safe_swap = (dbox.get("safe_swap", "1") != "0") and is_local_llm
                                        if dbox.get("remember"):
                                            new_pol = "remote_first" if chosen_model == "remote" else "yolo"
                                            save_media_policy(
                                                policy=new_pol,
                                                safe_swap=safe_swap,
                                                models={primary_task: chosen_model, primary_kind: chosen_model} if chosen_model != "remote" else None,
                                            )
                                    elif policy_mode == "remote_first":
                                        chosen_model = "remote"
                                    elif policy_mode in ("auto_smart", "yolo"):
                                        route_info = route_media_decision(
                                            primary_prompt,
                                            primary_task,
                                            opts,
                                            gpu_now_gb=wired_before,
                                            gpu_budget_gb=budget_gb,
                                            swap_gb=swap_before,
                                        )
                                        chosen_model = route_info.get("model") or (pol.get("models") or {}).get(primary_task) or opts[0]["id"]
                                    else:
                                        chosen_model = (pol.get("models") or {}).get(primary_task) or (pol.get("models") or {}).get(primary_kind) or opts[0]["id"]

                                opt_meta = next((o for o in opts if o["id"] == chosen_model), opts[0] if opts else {"label": chosen_model, "eta_s": 95})
                                chosen_label = opt_meta.get("label") or chosen_model
                                swap_plan = estimate_swap_plan(
                                    llm_model=state.model,
                                    media_model=chosen_model,
                                    media_task=primary_task,
                                    count=len(batch_items),
                                    seconds_clip=clip_secs,
                                    safe_swap=(safe_swap and chosen_model != "remote"),
                                    is_remote=(chosen_model == "remote"),
                                )
                                eta_s = max(1, int(round(swap_plan["generate_s"])))
                                swap_id = tc["id"]
                                emit({
                                    "type": "tool_call", "id": tc["id"], "name": fname,
                                    "args": {
                                        **fargs,
                                        "model": chosen_model,
                                        **({"source_image": batch_items[0]["source_image"], "mode": "I2VA"} if batch_items and batch_items[0].get("source_image") else {}),
                                        **({"routed_by": route_info.get("engine")} if route_info.get("engine") else {}),
                                    },
                                    "eta_s": swap_plan["total_s"], "eta_human": swap_plan["total_human"], "eta_source": swap_plan["generate_source"],
                                })

                                # Path A: Delegate to Remote GPU (zero local Mac RAM, keeps local LLM hot!)
                                if chosen_model == "remote":
                                    emit({
                                        "type": "gpu_swap", "id": swap_id, "phase": "generating",
                                        "from_model": "Kept Hot", "to_model": chosen_label, "kind": primary_kind,
                                        "prompt": primary_prompt, "elapsed_s": 0, "eta_s": eta_s, "swap_plan": swap_plan,
                                        "gpu_before_gb": wired_before, "gpu_now_gb": wired_before,
                                        "gpu_budget_gb": budget_gb, "swap_gb": swap_before,
                                    })
                                    t_rem0 = time.time()
                                    mod_n = "audio" if primary_kind in ("music", "sfx", "voice") else primary_kind
                                    src_r = str(batch_items[0].get("source_image") or "").strip()
                                    init_p = None
                                    if src_r:
                                        try:
                                            cand_r = Path(src_r).resolve() if os.path.isabs(src_r) else _safe_workspace_path(state.cwd, src_r)
                                            if cand_r.is_file():
                                                init_p = cand_r
                                        except Exception:
                                            init_p = None
                                    r_rem = remote_generate_media(mod_n, primary_prompt, state.cwd, out_rel=str(batch_items[0].get("filename") or ""), init_image_path=init_p)
                                    el_rem = round(time.time() - t_rem0, 1)
                                    if r_rem.get("ok"):
                                        rem_k = "remote-video" if "video" in primary_task else ("remote-audio" if primary_task in ("music", "sfx") else "remote-image")
                                        record_timing("media", f"{rem_k}:{primary_task}", el_rem)
                                        record_timing("tool", "generate_media", el_rem, ok=True)
                                    art = r_rem.get("artifact")
                                    if art:
                                        run_artifacts.append(str(art))
                                    emit({
                                        "type": "gpu_swap", "id": swap_id, "phase": "done" if r_rem.get("ok") else "error",
                                        "from_model": "Kept Hot", "to_model": chosen_label, "kind": primary_kind,
                                        "prompt": primary_prompt, "elapsed_s": el_rem, "actual_s": el_rem, "eta_s": eta_s, "swap_plan": swap_plan,
                                        "gpu_before_gb": wired_before, "gpu_now_gb": wired_before,
                                        "gpu_budget_gb": budget_gb, "swap_gb": swap_before, "artifact": art,
                                    })
                                    out_msg = (
                                        f"Generated via Remote GPU ({chosen_label}) in {el_rem}s: {art}. Rendered inline in chat."
                                        if r_rem.get("ok") else f"Remote GPU media failed: {r_rem.get('error')}"
                                    )
                                    emit({"type": "tool_result", "id": tc["id"], "ok": bool(r_rem.get("ok")), "output": out_msg, "error": r_rem.get("error", ""), "artifact": art, "rendered_in_swap": bool(art), "duration_s": el_rem})
                                    msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": out_msg})
                                    continue

                                # Path B: Local Apple Silicon Safe GPU Swap (Evict LLM -> GPU Drop -> Single-Swap Batch Gen -> Wipe -> Reload LLM!)
                                t_swap_all0 = time.perf_counter()
                                saved_srv = capture_local_server_cmd() if safe_swap else None
                                evicted_llm = False
                                if saved_srv:
                                    emit({
                                        "type": "gpu_swap", "id": swap_id, "phase": "evict_llm",
                                        "from_model": state.model, "to_model": chosen_label, "kind": primary_kind,
                                        "prompt": primary_prompt, "elapsed_s": 0, "eta_s": eta_s, "swap_plan": swap_plan,
                                        "gpu_before_gb": wired_before, "gpu_now_gb": wired_before,
                                        "gpu_budget_gb": budget_gb, "swap_gb": swap_before,
                                    })
                                    t_ev0 = time.perf_counter()
                                    evict_local_models(wait=True, timeout_s=5.0)
                                    record_timing("evict", "local_llm", time.perf_counter() - t_ev0)
                                    evicted_llm = True
                                    m_drop = get_live_memory()
                                    emit({
                                        "type": "gpu_swap", "id": swap_id, "phase": "gpu_drop",
                                        "from_model": state.model, "to_model": chosen_label, "kind": primary_kind,
                                        "prompt": primary_prompt, "elapsed_s": round(time.perf_counter() - t_ev0, 1), "eta_s": eta_s, "swap_plan": swap_plan,
                                        "gpu_before_gb": wired_before, "gpu_now_gb": float(m_drop.get("wired_gib") or 0.0),
                                        "gpu_budget_gb": budget_gb, "swap_gb": float(m_drop.get("swap_gib") or 0.0),
                                    })

                                # Build single-swap batch spec for openlocal-media (supports I2VA via `image`, chained hero-image->video in ONE batch, & `extend_from`!)
                                key_map = {"image": "images", "sfx": "sfx", "music": "music", "video": "videos"}
                                spec_batch: dict[str, list[dict[str, Any]]] = {}
                                planned_img_outs: set[str] = set()
                                for bi in batch_items:
                                    if bi["kind"] == "image" and bi.get("filename"):
                                        try:
                                            planned_img_outs.add(str(_safe_workspace_path(state.cwd, str(bi["filename"]))))
                                        except Exception:
                                            pass
                                for bi in batch_items:
                                    ak = key_map.get(bi["kind"], "images")
                                    row_b: dict[str, Any] = {"prompt": bi["prompt"]}
                                    bm = bi.get("model") or (chosen_model if bi["kind"] == primary_kind else (pol.get("models") or {}).get(bi["kind"], ""))
                                    if bm and bm != "remote":
                                        row_b["model"] = bm
                                    out_fn = bi.get("filename") or bi.get("out") or bi.get("output") or bi.get("path")
                                    if out_fn:
                                        row_b["out"] = out_fn
                                    if bi.get("source_image"):
                                        try:
                                            sp = Path(bi["source_image"]).resolve() if os.path.isabs(bi["source_image"]) else _safe_workspace_path(state.cwd, bi["source_image"])
                                            if sp.is_file() or str(sp) in planned_img_outs:
                                                row_b["image"] = str(sp)
                                        except Exception:
                                            pass
                                    if bi.get("extend_from"):
                                        try:
                                            ep = Path(bi["extend_from"]).resolve() if os.path.isabs(bi["extend_from"]) else _safe_workspace_path(state.cwd, bi["extend_from"])
                                            if ep.is_file():
                                                row_b["extend_from"] = str(ep)
                                        except Exception:
                                            pass
                                    if bi.get("seconds"):
                                        _k = bi.get("kind", "video")
                                        _s_max = 22 if _k == "music" else (4 if _k == "sfx" else 8)
                                        _s_min = 1 if _k == "sfx" else 2
                                        row_b["seconds"] = max(_s_min, min(_s_max, int(bi["seconds"])))
                                    spec_batch.setdefault(ak, []).append(row_b)

                                t_gen0 = time.time()
                                job_res = _run_openlocal_media(state.cwd, spec_batch)
                                jid = str(job_res.get("job_id") or "")
                                artifacts: list[str] = []
                                actual_s = 0.0
                                peak_gb = 0.0
                                wiped_gb = 0.0
                                gen_err = str(job_res.get("error") or "")

                                if jid and not gen_err:
                                    while not run_abort.is_set() and not state.abort_evt.is_set() and (time.time() - t_gen0) < 900:
                                        el_g = round(time.time() - t_gen0, 1)
                                        st_j = _check_openlocal_media_status(jid)
                                        m_cur = get_live_memory()
                                        emit({
                                            "type": "gpu_swap", "id": swap_id, "phase": "generating",
                                            "from_model": state.model, "to_model": chosen_label, "kind": primary_kind,
                                            "prompt": primary_prompt, "elapsed_s": el_g, "eta_s": eta_s, "swap_plan": swap_plan,
                                            "gpu_before_gb": wired_before, "gpu_now_gb": float(m_cur.get("wired_gib") or 0.0),
                                            "gpu_budget_gb": budget_gb, "swap_gb": float(m_cur.get("swap_gib") or 0.0),
                                        })
                                        jst = str(st_j.get("status") or "").lower()
                                        if jst in ("done", "failed", "error"):
                                            res_obj = st_j.get("result") if isinstance(st_j.get("result"), dict) else {}
                                            actual_s = round(float(st_j.get("elapsed_s") or el_g), 1)
                                            wiped_gb = round(float(res_obj.get("total_wiped_gb") or 0.0), 1)
                                            for grp in ("images", "videos", "music", "sfx"):
                                                for it in res_obj.get(grp) or []:
                                                    if isinstance(it, dict):
                                                        if it.get("peak_wired_gb"):
                                                            peak_gb = max(peak_gb, float(it["peak_wired_gb"]))
                                                        if it.get("ok") and it.get("output"):
                                                            if it.get("model") and it.get("seconds"):
                                                                _is_i2v = str(it.get("mode") or "").upper().startswith("I2V") or bool(it.get("image")) or primary_task == "video_i2v"
                                                                it_task = "video_i2v" if (grp == "videos" and _is_i2v) else ("video_t2v" if grp == "videos" else ("image" if grp == "images" else grp))
                                                                _record_media_eta(str(it["model"]), float(it["seconds"]), task=it_task, peak_gb=float(it.get("peak_wired_gb") or 0.0))
                                                            op = Path(str(it["output"])).resolve()
                                                            if op.is_file():
                                                                if op.suffix.lower() == ".wav":
                                                                    _ensure_browser_safe_wav(op)
                                                                try:
                                                                    artifacts.append(str(op.relative_to(state.cwd.resolve())))
                                                                except Exception:
                                                                    artifacts.append(str(op))
                                                        elif it.get("error"):
                                                            gen_err = str(it["error"])
                                            if jst != "done" and not gen_err:
                                                gen_err = str(st_j.get("error") or f"Job {jid} failed")
                                            break
                                        time.sleep(1.2)
                                elif not gen_err:
                                    gen_err = "openlocal-media did not return a job_id"

                                first_art = artifacts[0] if artifacts else None

                                # Stage 3: Reload previously evicted local LLM cleanly (while IMMEDIATELY showing finished image!)
                                reload_s = 0.0
                                if evicted_llm and saved_srv:
                                    saved_cmd, saved_port = saved_srv
                                    m_pre = get_live_memory()
                                    emit({
                                        "type": "gpu_swap", "id": swap_id, "phase": "reload_llm",
                                        "from_model": state.model, "to_model": chosen_label, "kind": primary_kind,
                                        "prompt": primary_prompt, "elapsed_s": actual_s, "actual_s": actual_s, "eta_s": eta_s, "swap_plan": swap_plan,
                                        "gpu_before_gb": wired_before, "gpu_now_gb": float(m_pre.get("wired_gib") or 0.0),
                                        "gpu_budget_gb": budget_gb, "swap_gb": float(m_pre.get("swap_gib") or 0.0),
                                        "artifact": first_art, "peak_gb": peak_gb, "wiped_gb": wiped_gb,
                                    })
                                    try:
                                        if saved_port == 8897 and (Path.home() / "x" / "qwen4" / "run_safe.sh").is_file():
                                            mq = re.search(r"/(UD-[A-Za-z0-9_]+)/", saved_cmd)
                                            gq = _launch_guarded_qwen4(mq.group(1) if mq else "UD-Q2_K_XL")
                                            if gq.get("ok"):
                                                reload_s = float(gq.get("load_s") or 0.0)
                                        else:
                                            log_dir = Path.home() / ".localcoder" / "logs"
                                            log_dir.mkdir(parents=True, exist_ok=True)
                                            rf = open(log_dir / f"lk_server_{saved_port}.log", "wb")
                                            t_rl0 = time.perf_counter()
                                            subprocess.Popen(shlex.split(saved_cmd), stdout=rf, stderr=subprocess.STDOUT, start_new_session=True)
                                            for _ in range(90):
                                                if run_abort.is_set() or state.abort_evt.is_set():
                                                    break
                                                try:
                                                    with urllib.request.urlopen(f"http://127.0.0.1:{saved_port}/health", timeout=0.8) as hr:
                                                        if hr.status == 200:
                                                            reload_s = round(time.perf_counter() - t_rl0, 2)
                                                            m_rl = get_live_memory()
                                                            record_timing("load_llm", normalize_model_key(state.model), reload_s, gpu_gb=float(m_rl.get("wired_gib") or 0.0))
                                                            break
                                                except Exception:
                                                    pass
                                                time.sleep(0.5)
                                    except Exception:
                                        pass

                                m_end = get_live_memory()
                                ok_gen = bool(artifacts) and not gen_err
                                total_swap_s = round(time.perf_counter() - t_swap_all0, 1)
                                record_timing("tool", "generate_media", total_swap_s, gpu_gb=peak_gb, ok=ok_gen)
                                emit({
                                    "type": "gpu_swap", "id": swap_id, "phase": "done" if ok_gen else "error",
                                    "from_model": state.model, "to_model": chosen_label, "kind": primary_kind,
                                    "prompt": primary_prompt, "elapsed_s": actual_s, "actual_s": actual_s, "eta_s": eta_s, "swap_plan": swap_plan,
                                    "gpu_before_gb": wired_before, "gpu_now_gb": float(m_end.get("wired_gib") or 0.0),
                                    "gpu_budget_gb": budget_gb, "swap_gb": float(m_end.get("swap_gib") or 0.0),
                                    "artifact": first_art, "peak_gb": peak_gb, "wiped_gb": wiped_gb, "reload_s": reload_s,
                                })
                                # Render any additional batch artifacts inline cleanly
                                for a_p in artifacts:
                                    if a_p not in run_artifacts:
                                        run_artifacts.append(str(a_p))
                                for extra_art in artifacts[1:]:
                                    emit({"type": "tool_result", "id": tc["id"], "ok": True, "output": f"Generated {extra_art}", "artifact": extra_art})

                                out_summary = (
                                    f"Generated {len(artifacts)} asset(s) using {chosen_label} in {actual_s}s (peak GPU {peak_gb:.1f}G, wiped {wiped_gb:.1f}G cache): {', '.join(artifacts)}. "
                                    "All media is already rendered inline in chat with click-to-zoom & Save/Finder buttons — reply concisely in 1-2 sentences."
                                    if ok_gen else f"Media generation error: {gen_err}"
                                )
                                emit({"type": "tool_result", "id": tc["id"], "ok": ok_gen, "output": out_summary, "error": gen_err, "artifact": first_art, "rendered_in_swap": bool(first_art), "duration_s": total_swap_s})
                                if ok_gen:
                                    if state.preview_mgr.is_running():
                                        emit({"type": "preview_update", "url": state.preview_mgr.url, "kind": state.preview_mgr.kind, "reason": "media_ready"})
                                    elif (state.cwd / "index.html").is_file():
                                        emit({"type": "preview_update", "url": "/preview/index.html", "kind": "static", "reason": "media_ready"})
                                msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": out_summary})
                                continue

                            if fname == "start_preview_server":
                                emit({"type": "tool_call", "id": tc["id"], "name": fname, "args": fargs})
                                t_ps0 = time.perf_counter()
                                pk = str(fargs.get("kind") or "wordpress").lower()
                                if pk == "wordpress":
                                    ps_res = state.preview_mgr.start_wordpress(
                                        theme_dir=str(fargs.get("theme_dir") or "wp-theme"),
                                        theme_slug=str(fargs.get("theme_slug") or "lk-custom"),
                                        port=int(fargs["port"]) if fargs.get("port") else None,
                                    )
                                elif pk == "dev":
                                    ps_res = state.preview_mgr.start_dev_server(
                                        command=str(fargs.get("command") or ""),
                                        port=int(fargs.get("port") or 3000),
                                    )
                                else:
                                    ps_res = state.preview_mgr.stop()
                                ps_dur = round(time.perf_counter() - t_ps0, 2)
                                out_ps = ps_res.get("note") or json.dumps(ps_res)
                                emit({"type": "tool_result", "id": tc["id"], "ok": bool(ps_res.get("ok")), "output": out_ps, "error": ps_res.get("error", ""), "duration_s": ps_dur})
                                if ps_res.get("ok") and ps_res.get("url"):
                                    emit({"type": "preview_update", "url": ps_res["url"], "kind": pk, "reason": "server_started"})
                                msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": out_ps if ps_res.get("ok") else str(ps_res.get("error") or "failed")})
                                continue

                            t_est = estimate_eta("tool", fname)
                            emit({
                                "type": "tool_call", "id": tc["id"], "name": fname, "args": fargs,
                                "eta_s": t_est["eta_s"], "eta_human": t_est["eta_human"], "eta_source": t_est["source"],
                            })
                            t_tool0 = time.perf_counter()
                            res = _execute_web_tool(
                                state.cwd, fname, fargs,
                                sandbox=sandbox_mode,
                                checkpoints=state.checkpoints,
                                memory=state.memory,
                                skills=state.skills,
                                api_base=state.api_base,
                                api_key=state.api_key,
                                active_model=state.model,
                            )
                            tool_dur_s = round(time.perf_counter() - t_tool0, 2)
                            record_timing("tool", fname, tool_dur_s, ok=bool(res.get("ok")))
                            if res.get("artifact") and str(res["artifact"]) not in run_artifacts:
                                run_artifacts.append(str(res["artifact"]))
                            emit({
                                "type": "tool_result",
                                "id": tc["id"],
                                "ok": bool(res.get("ok")),
                                "output": res.get("output", ""),
                                "error": res.get("error", ""),
                                "diff": res.get("diff", ""),
                                "checkpoint_id": res.get("checkpoint_id", ""),
                                "artifact": res.get("artifact"),
                                "duration_s": tool_dur_s,
                            })
                            if res.get("ok") and isinstance(res.get("blender_live"), dict):
                                emit({"type": "blender_live", **res["blender_live"]})
                            if res.get("ok") and isinstance(res.get("mcp_app"), dict):
                                emit({"type": "mcp_app", **res["mcp_app"]})
                            # Auto-refresh split Live Preview pane whenever website/app/WordPress files or live WP tools finish!
                            if res.get("ok") and res.get("preview_url"):
                                emit({"type": "preview_update", "url": str(res["preview_url"]), "kind": "wordpress", "reason": fname})
                            elif res.get("ok") and fname in ("write_file", "edit_file"):
                                _wp = str(fargs.get("path") or "").lstrip("./")
                                if _wp.lower().endswith((".html", ".htm", ".css", ".js", ".jsx", ".tsx", ".php", ".json", ".svg")):
                                    if state.preview_mgr.is_running():
                                        emit({"type": "preview_update", "url": state.preview_mgr.url, "kind": state.preview_mgr.kind, "reason": _wp})
                                    elif _wp.lower().endswith((".html", ".htm")):
                                        emit({"type": "preview_update", "url": f"/preview/{urllib.parse.quote(_wp)}", "kind": "static", "reason": _wp})
                                    elif (state.cwd / "index.html").is_file():
                                        emit({"type": "preview_update", "url": "/preview/index.html", "kind": "static", "reason": _wp})
                            msgs.append({
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "content": res.get("output") or res.get("error") or "done",
                            })
                    missing_arts = [a for a in run_artifacts if a not in final_assistant_txt]
                    if missing_arts:
                        art_block = "\n".join(f"- `{a}`" for a in missing_arts)
                        final_assistant_txt = (final_assistant_txt.rstrip() + "\n\nGenerated files:\n" + art_block).strip()
                    if final_assistant_txt:
                        state.sessions.append_event(sid, {"type": "message", "role": "assistant", "content": final_assistant_txt, "model": state.model})
                    emit({"type": "done", "model": state.model, "session_id": sid, "stats": last_stats})
                except (BrokenPipeError, ConnectionResetError, OSError):
                    run_rec["client_alive"] = False
                except Exception as e:
                    emit({"type": "error", "error": str(e)})
                    emit({"type": "done", "model": state.model, "session_id": sid, "stats": last_stats})
                finally:
                    if state.active_runs.get(sid) is run_rec:
                        state.active_runs.pop(sid, None)
                return

            self._send_json({"error": "Not found"}, 404)

    try:
        srv = ThreadingHTTPServer((host, chosen_port), Handler)
    except OSError:
        # Race-safe dynamic fallback if port was grabbed between probe and bind
        srv = ThreadingHTTPServer((host, 0), Handler)
    actual_port = int(srv.server_address[1])
    state.port = actual_port
    url_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    url = f"http://{url_host}:{actual_port}/" + (f"?token={token}" if token else "")
    return srv, state, url


def _write_runtime_state(port: int, url: str, cwd: Path, mode: str = "web") -> Path:
    rt = Path.home() / ".localkoder" / "runtime.json"
    try:
        rt.parent.mkdir(parents=True, exist_ok=True)
        rt.write_text(json.dumps({
            "pid": os.getpid(),
            "port": int(port),
            "url": url.split("?", 1)[0],
            "cwd": str(cwd),
            "mode": mode,
            "started_at": time.time(),
        }, indent=2), encoding="utf-8")
    except Exception:
        pass
    return rt


def _clear_runtime_state() -> None:
    rt = Path.home() / ".localkoder" / "runtime.json"
    try:
        if rt.is_file():
            d = json.loads(rt.read_text(encoding="utf-8"))
            if int(d.get("pid") or 0) == os.getpid():
                rt.unlink(missing_ok=True)
    except Exception:
        pass


def _open_chromeless_app(url: str) -> None:
    """Open URL in a low-RAM chromeless app window (Chrome/Brave/Edge --app) or fallback default browser."""
    for app_bin in (
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    ):
        if os.path.isfile(app_bin):
            subprocess.Popen([app_bin, f"--app={url}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            return
    webbrowser.open(url)


def run_web_ui(
    cwd: Path | None = None,
    host: str = "127.0.0.1",
    port: int | None = None,
    api_base: str = "",
    model: str = "",
    api_key: str = "",
    open_browser: bool = True,
    app_mode: bool = False,
    perm_mode: str = "auto",
    sandbox: str = "workspace",
    resume_session: str = "",
    cleanup_on_exit: bool = True,
    tunnel: str = "",
) -> None:
    from rich.console import Console

    con = Console()
    srv, state, url = make_web_server(
        cwd=cwd,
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
    _write_runtime_state(state.port, url, state.cwd, mode="app" if app_mode else "web")
    v1_url = url.split("?", 1)[0].rstrip("/") + "/v1"
    con.print(f"\n  [bold cyan]◆ LK · LocalKoder WebChat + OpenAI Gateway[/] [dim](~42 MB RAM · Seatbelt sandbox:{sandbox} · perms:{perm_mode})[/]")
    con.print(f"  [green]WebChat:[/] [bold white]{url}[/]")
    con.print(f"  [cyan]OpenAI /v1:[/] [white]{v1_url}[/]  [dim](models: {state.model or 'active'}, localkoder-agent)[/]")
    con.print(f"  [dim]Workspace:[/] {state.cwd}  ·  [dim]Sessions:[/] ~/.localcoder/web_sessions")
    if tunnel:
        con.print(f"  [yellow]Starting secure remote tunnel ({tunnel})...[/]")
        tres = state.tunnel_mgr.start(state.port, token=state.token, provider=tunnel)
        if tres.get("ok") and tres.get("paired_url"):
            con.print(f"  [bold green]📱 Phone / Remote Tunnel ({tres.get('provider')}):[/] [bold white]{tres['paired_url']}[/]")
            con.print("  [dim]Scan with your phone camera to vibe-code your Mac securely (token-authenticated):[/]")
            try:
                con.print(qr_to_terminal(tres["paired_url"]))
            except Exception:
                pass
        else:
            con.print(f"  [red]Tunnel failed:[/] {tres.get('error') or 'unknown error'}")
    exit_hint = "Press Ctrl+C to stop server & unload all local models." if cleanup_on_exit else "Press Ctrl+C to stop server (--keep-models active)."
    con.print(f"  [dim]{exit_hint}[/]\n")
    if open_browser:
        if app_mode:
            _open_chromeless_app(url)
        else:
            webbrowser.open(url)

    prev_sigterm = None
    if threading.current_thread() is threading.main_thread():
        def _on_term(_signum, _frame):
            raise KeyboardInterrupt
        try:
            prev_sigterm = signal.signal(signal.SIGTERM, _on_term)
        except Exception:
            prev_sigterm = None

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if prev_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except BaseException:
                pass
        for _stop_fn in (
            _clear_runtime_state,
            state.tunnel_mgr.stop,
            get_dynamic_mcp_registry().stop_all,
            state.preview_mgr.stop,
            get_mlx_stt_manager().stop,
            srv.server_close,
        ):
            try:
                _stop_fn()
            except BaseException:
                pass
        if cleanup_on_exit:
            try:
                ev = evict_local_models(wait=True, timeout_s=4.0)
                con.print(f"\n  [cyan]◆ LK Web stopped[/] · [dim]{ev.get('message') or 'All local models unloaded.'}[/]")
            except BaseException:
                con.print("\n  [cyan]◆ LK Web stopped[/]")
        else:
            con.print("\n  [dim]WebChat stopped (models kept loaded).[/]")


def run_headless_server(
    *,
    cwd: Path | None = None,
    mode: str = "compute",
    lan: bool = False,
    tunnel: str = "cloudflare",
    public_url: str = "",
    port: int | None = None,
    api_base: str = "",
    model: str = "",
    api_key: str = "",
    rotate_key: bool = False,
    ttl_s: int = 0,
    rpm_limit: int = 60,
    allow_media: bool = True,
    allow_voice: bool = True,
    sandbox: str = "offline",
    cleanup_on_exit: bool = True,
) -> None:
    """Start the hardened zero-bloat LocalKoder Home GPU Server (`lk serve`)."""
    from rich.console import Console
    from rich.panel import Panel

    con = Console()
    mode_norm = "managed" if str(mode).lower() == "managed" else "compute"
    work_dir = (cwd or Path.cwd()).resolve()
    if mode_norm == "managed":
        ok_ws, err_ws = is_safe_managed_workspace(work_dir)
        if not ok_ws:
            con.print(f"  [bold red]✕ Security Guard:[/] {err_ws}")
            return

    key_rec = get_or_create_server_key(rotate=rotate_key, scope=mode_norm, ttl_s=ttl_s)
    bind_host = "0.0.0.0" if lan else "127.0.0.1"
    srv, state, _local_url = make_web_server(
        cwd=work_dir,
        host=bind_host,
        port=port,
        api_base=api_base,
        model=model,
        api_key=api_key,
        perm_mode="ask" if mode_norm == "managed" else "auto",
        sandbox=sandbox if mode_norm == "managed" else "offline",
        server_mode=mode_norm,
        token_override=key_rec["key"],
        token_expires_at=float(key_rec.get("expires_at") or 0.0),
        rpm_limit=rpm_limit,
        allow_media=allow_media,
        allow_voice=allow_voice,
    )

    hw = get_hardware_profile()
    endpoint_url = public_url.rstrip("/") if public_url else ""
    tunnel_provider = ""
    if not endpoint_url and tunnel and tunnel.lower() not in ("none", "off", "false"):
        con.print(f"  [yellow]Starting secure HTTPS tunnel ({tunnel})...[/]")
        tres = state.tunnel_mgr.start(state.port, token=key_rec["key"], provider=tunnel)
        if tres.get("ok") and tres.get("public_url"):
            endpoint_url = str(tres["public_url"]).rstrip("/")
            tunnel_provider = str(tres.get("provider") or tunnel)
        else:
            con.print(f"  [yellow]⚠ Tunnel unavailable ({tres.get('error') or 'not installed'}) — falling back to local/LAN URL.[/]")

    if not endpoint_url:
        host_disp = detect_lan_ip() if lan else "127.0.0.1"
        endpoint_url = f"http://{host_disp}:{state.port}"

    sec_badge = (
        "🔒 COMPUTE-ONLY (zero file, shell, or UI access — 403 enforced)"
        if mode_norm == "compute"
        else f"🛡 MANAGED SANDBOX ({work_dir.name} · Seatbelt sandbox:{state.sandbox})"
    )
    key_val = key_rec["key"]
    connect_flag = " --managed" if mode_norm == "managed" else ""
    lines = [
        f"[bold cyan]Host GPU:[/]       {hw.get('chip', 'Local')} ({hw.get('total_ram_gb', 0)} GB · {hw.get('gpu_budget_gb', 0)} GB safe GPU)",
        f"[bold cyan]Active LLM:[/]     {state.model or 'auto-detect (start llama-server or run lk run qwen4 --serve)'}",
        f"[bold cyan]Security:[/]       [bold green]{sec_badge}[/]",
        f"[bold cyan]Transport:[/]      {tunnel_provider or ('LAN 0.0.0.0' if lan else 'Localhost')}  ·  RPM cap: {rpm_limit}/min  ·  Lockout: 5 fails / 15m",
        f"[bold cyan]Audit Log:[/]      ~/.localcoder/server_audit.jsonl (chmod 0600)",
        "",
        f"[bold white]On your Windows PC / thin laptop (1 command):[/]",
        f"  [bold green]lk connect {endpoint_url} --key {key_val}{connect_flag}[/]",
        "",
        f"[bold white]Or in Cursor / OpenCode / Cline / Codex / Python:[/]",
        f"  [cyan]OPENAI_BASE_URL={endpoint_url}/v1[/]",
        f"  [cyan]OPENAI_API_KEY={key_val}[/]",
    ]
    con.print(Panel("\n".join(lines), title="◆ LocalKoder Home Server (`lk serve`)", border_style="cyan", padding=(1, 2)))
    if mode_norm == "managed" and tunnel_provider:
        paired = f"{endpoint_url}/?token={key_val}"
        con.print(f"  [bold green]📱 Phone Web Studio:[/] [white]{paired}[/]")
        try:
            con.print(qr_to_terminal(paired))
        except Exception:
            pass
    con.print("  [dim]Press Ctrl+C to stop server, close tunnel & revoke ephemeral session.[/]\n")

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for _stop_fn in (state.tunnel_mgr.stop, srv.server_close):
            try:
                _stop_fn()
            except BaseException:
                pass
        if cleanup_on_exit:
            try:
                ev = evict_local_models(wait=True, timeout_s=4.0)
                con.print(f"\n  [cyan]◆ LK Server stopped[/] · [dim]{ev.get('message') or 'Models unloaded.'}[/]")
            except BaseException:
                con.print("\n  [cyan]◆ LK Server stopped[/]")
        else:
            con.print("\n  [cyan]◆ LK Server stopped (models kept loaded).[/]")
