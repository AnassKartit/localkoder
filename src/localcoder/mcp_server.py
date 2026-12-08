"""LocalKoder GPU-Safe Multimodal Orchestrator MCP Server (`lk mcp`).

Zero-dependency stdio JSON-RPC 2.0 MCP server compatible with:
  - Google Antigravity (`agy` / Antigravity Desktop plugins)
  - Claude Code (`claude mcp add` / `.claude-plugin`)
  - OpenAI Codex CLI (`~/.codex/config.toml`)
  - Cursor / OpenCode / any MCP host

Exposes GPU-budget-aware local + remote LLM/image/video/audio orchestration,
on-device execution timing & ETA calibration, Safe GPU Swap (evict -> generate
-> wipe -> reload), and pluggable System-One decision routers (built-in 0 MB
heuristic, Laya-MLX ~0.4G, or Kev `/v1/systemone`).
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from localcoder.engine.catalog import (
    discover_downloaded_ggufs,
    discover_live_local_models,
    parse_params_from_repo,
    pick_best_quant,
    search_hf_gguf,
    survey_hf_quants,
)
from localcoder.engine.compute import (
    deploy_all_in_one_stack,
    run_local_compute_benchmark,
)
from localcoder.engine.hardware import (
    build_optimal_launch_cmd,
    capture_local_server_cmd,
    evict_local_models,
    get_hardware_profile,
    get_live_memory,
)
from localcoder.engine.director import (
    approve_storyboard_and_export_orb,
    create_storyboard_plan,
    list_director_projects,
)
from localcoder.engine.egress import get_egress_policy, save_egress_policy
from localcoder.engine.plugins import discover_cross_agent_skills
from localcoder.engine.rag import get_rag_status, index_workspace_rag, query_workspace_rag
from localcoder.engine.studio3d import (
    capture_blender_live_state,
    detect_3d_capabilities,
    import_glb_into_blender,
    run_image_to_3d,
)
from localcoder.engine.swarm import check_and_merge_swarm, cleanup_swarm, create_worktree_swarm, list_swarms
from localcoder.engine.sysmap import build_system_map
from localcoder.engine.remote_gpu import (
    get_media_policy,
    get_remote_status,
    remote_generate_media,
    route_media_decision,
    save_media_policy,
)
from localcoder.engine.timings import (
    estimate_swap_plan,
    get_device_timing_profile,
    normalize_model_key,
    record_timing,
)
from localcoder.engine.voice import (
    get_voice_capabilities,
    synthesize_speech,
    transcribe_audio,
)
from localcoder.engine.wordpress import (
    get_wp_status,
    wp_connect,
    wp_site_info,
    wp_update_site,
    wp_upload_media,
    wp_upsert_page,
)
from localcoder.web_ui import (
    _check_openlocal_media_status,
    _get_media_options,
    _record_media_eta,
    _run_openlocal_media,
    _safe_workspace_path,
)

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "localmediagen-orchestrator", "version": "1.5.0"}

STUDIO_URI = "ui://localkoder/model-studio.html"
GPU_CARD_URI = "ui://localkoder/gpu-card.html"
MCP_APP_MIME = "text/html;profile=mcp-app"

MCP_RESOURCES: list[dict[str, Any]] = [
    {
        "uri": STUDIO_URI,
        "name": "LocalKoder Model & GPU Swap Studio",
        "description": "Interactive panel to inspect live Mac/CUDA GPU wired RAM, search HuggingFace GGUFs, download, load, evict, and swap local AI models or benchmark cloud overflow.",
        "mimeType": MCP_APP_MIME,
    },
    {
        "uri": GPU_CARD_URI,
        "name": "LocalKoder Live GPU & Model Card",
        "description": "Compact inline chat card displaying active local LLM, live GPU wired GB gauge, swap pressure, and OpenAI /v1 endpoint.",
        "mimeType": MCP_APP_MIME,
    },
]


def _read_mcp_app_html(filename: str) -> str:
    """Locate bundled plugin/ui/<filename> across PyInstaller .app bundles, installed wheels, checkouts, and host plugins."""
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "localcoder" / "plugin" / "ui" / filename)
        candidates.append(Path(meipass) / "plugin" / "ui" / filename)
    candidates.extend([
        Path(__file__).resolve().parent / "plugin" / "ui" / filename,      # installed wheel: site-packages/localcoder/plugin/ui
        Path(__file__).resolve().parents[2] / "plugin" / "ui" / filename,  # editable repo checkout: <repo>/plugin/ui
        Path.home() / ".gemini" / "config" / "plugins" / "localmediagen-orchestrator" / "ui" / filename,
        Path.home() / ".codex" / "plugins" / "cache" / "personal-plugins" / "localkoder" / "1.5.0" / "ui" / filename,
    ])
    for p in candidates:
        if p.is_file():
            return p.read_text(encoding="utf-8", errors="replace")
    return f"<!doctype html><html><body style='background:#0b0d14;color:#f8fafc;font-family:system-ui;padding:16px'>LocalKoder MCP App UI missing ({filename})</body></html>"


MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "lk_open_model_studio",
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
        "description": "Open the interactive LocalKoder Model & GPU Swap Studio MCP App panel to browse downloaded local LLMs, search HuggingFace GGUFs, download, load/swap/evict models, and run 5-modality hardware benchmarks.",
        "inputSchema": {"type": "object", "properties": {}},
        "_meta": {
            "ui": {"resourceUri": STUDIO_URI},
            "com.google.antigravity/ui": {
                "entrypoints": [
                    {"type": "global", "title": "LocalKoder Model Studio"},
                    {"type": "aux_pane", "title": "LocalKoder Model Studio"},
                ]
            },
        },
    },
    {
        "name": "lk_models_list",
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
        "description": "List all downloaded local GGUF models on disk, currently loaded live local OpenAI /v1 LLM servers (llama-server / Ollama / LM Studio), live GPU wired RAM, and connected remote GPU endpoints.",
        "inputSchema": {"type": "object", "properties": {}},
        "_meta": {"ui": {"visibility": ["app", "model"]}},
    },
    {
        "name": "lk_models_search",
        "annotations": {"readOnlyHint": True, "openWorldHint": True},
        "description": "Search HuggingFace GGUF models (e.g. qwen4, gemma-4, deepseek, llama-3.3) with downloads, likes, and recommended quant scored for this machine's safe GPU budget.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query (e.g. 'qwen4', 'gemma-4', 'coding')"},
                "limit": {"type": "integer", "description": "Max results (default 10)"},
                "sort": {"type": "string", "enum": ["downloads", "likes", "trending"], "description": "Sort order"},
            },
            "required": ["query"],
        },
        "_meta": {"ui": {"visibility": ["app", "model"]}},
    },
    {
        "name": "lk_models_download",
        "description": "Safely download a HuggingFace GGUF model quant onto this machine after checking the >= 10 GB disk safety floor. Picks the best GPU-fitting quant automatically if quant is omitted.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_id": {"type": "string", "description": "HuggingFace GGUF repo ID (e.g. unsloth/Qwen4-35B-A3B-GGUF)"},
                "quant": {"type": "string", "description": "Optional quant name (e.g. UD-Q2_K_XL, UD-Q4_K_XL). Auto-picked for this GPU if omitted."},
            },
            "required": ["repo_id"],
        },
        "_meta": {"ui": {"visibility": ["app", "model"]}},
    },
    {
        "name": "lk_models_run",
        "description": "Safely load or swap a local AI LLM on this machine: automatically evicts any previous local LLM, waits for wired GPU RAM to drop, starts llama-server with optimal flags, and returns the live OpenAI-compatible /v1 endpoint.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string", "description": "HuggingFace GGUF repo ID or local .gguf file path"},
                "quant": {"type": "string", "description": "Optional quant name (e.g. UD-Q2_K_XL, Q4_K_M)"},
                "ctx": {"type": "integer", "description": "Context window tokens (default 32768)"},
                "keep_existing": {"type": "boolean", "description": "Set true only if you have enough GPU RAM to keep prior LLM loaded (default false)"},
            },
            "required": ["model"],
        },
        "_meta": {"ui": {"resourceUri": GPU_CARD_URI, "visibility": ["app", "model"]}},
    },
    {
        "name": "lk_compute_benchmark",
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
        "description": "Run a fast 5-modality hardware benchmark (Code LLM, AI Art, Hero Video, Music/SFX, Voice) to determine whether models run locally ($0) or should overflow to Modal ($30/mo free credits) / RunPod.",
        "inputSchema": {"type": "object", "properties": {}},
        "_meta": {"ui": {"resourceUri": GPU_CARD_URI, "visibility": ["app", "model"]}},
    },
    {
        "name": "lk_remote_deploy",
        "description": "Generate or deploy an All-in-One Cloud GPU stack (Modal Serverless with $30/mo free starter credits or RunPod pod with hard time & $ caps) when local RAM/VRAM is too tight.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "provider": {"type": "string", "enum": ["modal", "runpod"]},
                "mode": {"type": "string", "enum": ["all", "hybrid"], "description": "all = LLM + Media on cloud; hybrid = Media overflow only"},
                "budget": {"type": "string", "description": "Time cap (e.g. 30m, 1h, 2h)"},
                "max_usd": {"type": "number", "description": "Hard dollar cap (default 1.0)"},
                "dry_run": {"type": "boolean", "description": "Preview deployment plan without launching (default true)"},
            },
            "required": ["provider"],
        },
    },
    {
        "name": "lk_skills_discover",
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
        "description": "Search and list installed Agent Skills (SKILL.md) across Antigravity, Codex App/CLI, Claude Code/Desktop, Cursor, and LocalKoder on this machine.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Optional search filter"},
                "source": {"type": "string", "description": "Optional source filter (Antigravity, Codex, Claude, Cursor, LocalKoder)"},
            },
        },
    },
    {
        "name": "lk_gpu_status",
        "description": "Inspect live Apple Silicon / GPU wired RAM, safe GPU budget, swap pressure, currently loaded local LLMs, downloaded GGUF models on disk, active media orchestration policy, and calibrated on-device execution timings.",
        "inputSchema": {"type": "object", "properties": {}},
        "_meta": {"ui": {"resourceUri": GPU_CARD_URI, "visibility": ["app", "model"]}},
    },
    {
        "name": "lk_3d_status",
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
        "description": "Detect live Blender 5.x MCP connection (:9876), local Apple Silicon/CUDA Image-to-3D fit (TripoSR Safe Swap), installed 3D runtimes, and Modal/RunPod/HF Space remote 3D readiness.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cwd": {"type": "string", "description": "Optional workspace directory to list .glb models & images."},
            },
        },
    },
    {
        "name": "lk_image_to_3d",
        "description": "Convert a workspace image into a .glb 3D mesh using automatic Local MPS vs Modal / RunPod / HF Space detection, with optional live import straight into Blender 5.x.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cwd": {"type": "string"},
                "image_path": {"type": "string", "description": "Relative image path (e.g. media/jellyfish.png)"},
                "backend": {"type": "string", "enum": ["auto", "local", "modal", "runpod", "space"]},
                "model": {"type": "string", "enum": ["triposg", "triposr", "trellis2", "hunyuan21"]},
                "max_cost": {"type": "number", "description": "Hard spend cap in USD for paid Modal/RunPod backends (default 0.5)."},
                "import_to_blender": {"type": "boolean", "description": "Automatically import resulting .glb into live Blender."},
                "dry_run": {"type": "boolean"},
            },
            "required": ["image_path"],
        },
    },
    {
        "name": "lk_rag_index",
        "description": "Incrementally index workspace code (Python AST functions/classes), Markdown, PDF, DOCX, and PPTX into LocalKoder's zero-Postgres SQLite FTS5 + vector hybrid RAG index.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cwd": {"type": "string"},
                "force": {"type": "boolean"},
            },
        },
    },
    {
        "name": "lk_rag_query",
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
        "description": "Search workspace files using adaptive Hybrid BM25 (SQLite FTS5) + Vector cosine retrieval, returning grounded file:line/page citations and a live retrieval trace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cwd": {"type": "string"},
                "query": {"type": "string"},
                "top_k": {"type": "integer"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "lk_system_map",
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
        "description": "Generate an interactive layered module dependency graph (nodes, import edges, architectural layers, and hotspots) from real Python/JS/TS/HTML/PHP imports.",
        "inputSchema": {
            "type": "object",
            "properties": {"cwd": {"type": "string"}},
        },
    },
    {
        "name": "lk_swarm_create",
        "description": "Launch a parallel git-worktree coding swarm (isolated branch per task, Flight Mode offline local LLM or multi-vendor Claude/Codex/Gemini/OpenCode).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cwd": {"type": "string"},
                "tasks": {"type": "array", "items": {"type": "object"}},
                "flight_mode": {"type": "boolean"},
                "backend": {"type": "string"},
                "dry_run": {"type": "boolean"},
            },
            "required": ["tasks"],
        },
    },
    {
        "name": "lk_swarm_merge",
        "description": "Run dependency-ordered dry-run conflict detection (git merge-tree) and optional test-gated merge on a parallel git-worktree coding swarm.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "swarm_id": {"type": "string"},
                "apply_merge": {"type": "boolean"},
                "test_cmd": {"type": "string"},
            },
            "required": ["swarm_id"],
        },
    },
    {
        "name": "lk_swarm_cleanup",
        "description": "Remove git worktrees from a completed coding swarm cleanly.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "swarm_id": {"type": "string"},
                "delete_branches": {"type": "boolean"},
            },
            "required": ["swarm_id"],
        },
    },
    {
        "name": "lk_director_storyboard",
        "description": "Create a Film Crew 5-role beat-synced storyboard plan (Screenwriter, Casting, Cinematographer, Storyboard, Editor) with human approval checkpoint before GPU video rendering.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "logline": {"type": "string"},
                "style": {"type": "string"},
                "shot_count": {"type": "integer"},
                "bpm": {"type": "number"},
                "aspect": {"type": "string"},
            },
            "required": ["logline"],
        },
    },
    {
        "name": "lk_director_approve",
        "description": "Approve a Film Crew storyboard checkpoint and export an editable beat-synced .orb timeline.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "cwd": {"type": "string"},
            },
            "required": ["project_id"],
        },
    },
    {
        "name": "lk_egress_policy",
        "description": "Inspect or update LocalKoder's zero-trust outbound egress & approval policy (~/.localkoder/egress.json, including air-gapped offline mode).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "air_gapped_offline": {"type": "boolean"},
                "allowed_outbound_domains": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
    {
        "name": "lk_lesson_pearl",
        "description": "Record and distill user-curated Lesson Pearls (begin / step / end / list) into persistent MEMORY.md rules (Remember / Avoid) across sessions.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "begin", "step", "end"]},
                "title": {"type": "string"},
                "step": {"type": "string"},
                "kind": {"type": "string", "enum": ["remember", "avoid", "action", "thumbs_up", "thumbs_down"]},
                "summary": {"type": "string"},
                "cwd": {"type": "string"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "lk_self_improve_diagnose",
        "description": "Run read-only self-improvement test diagnostics (pytest/unittest) honoring the Codebase Lock and queueing reviewable PendingFixes without auto-mutating main.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cwd": {"type": "string"},
                "test_cmd": {"type": "string"},
                "codebase_locked": {"type": "boolean"},
            },
        },
    },
    {
        "name": "lk_cast_library",
        "description": "Manage consistent Cast Library entries (characters, environments, props, reference photos, seeds, .safetensors LoRA paths & Apple Silicon / Modal / RunPod LoRA train recipes).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "upsert", "delete"]},
                "name": {"type": "string"},
                "kind": {"type": "string", "enum": ["character", "environment", "prop"]},
                "style_prompt": {"type": "string"},
                "reference_images": {"type": "array", "items": {"type": "string"}},
                "lora_path": {"type": "string"},
                "seed": {"type": "integer"},
                "consent_confirmed": {"type": "boolean"},
            },
        },
    },
    {
        "name": "lk_upscale_media",
        "description": "Upscale workspace images or video clips locally (2x or 4x) using Real-ESRGAN NCNN when available or crisp Lanczos+unsharp ffmpeg 4K pipeline.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {"type": "string"},
                "scale": {"type": "integer", "enum": [2, 4], "default": 2},
                "out_path": {"type": "string"},
                "cwd": {"type": "string"},
            },
            "required": ["input_path"],
        },
    },
    {
        "name": "lk_check_fit",
        "description": "List available local & remote models for a media task (image, video_i2v, video_t2v, music, sfx) with quant, peak GPU GB, and calibrated on-device ETAs (including Safe GPU Swap overhead) — OR inspect GGUF quants for a HuggingFace LLM repo.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "enum": ["image", "edit_image", "video_i2v", "video_t2v", "video", "music", "sfx"],
                    "description": "Media task to evaluate.",
                },
                "count": {"type": "integer", "description": "Number of assets in a single-swap batch (default 1)."},
                "seconds": {"type": "integer", "description": "Clip length in seconds for video tasks (2-8, default 3)."},
                "llm_repo": {"type": "string", "description": "Optional HuggingFace GGUF repo ID to score quants for this GPU."},
            },
        },
    },
    {
        "name": "lk_estimate_eta",
        "description": "Compute exact per-phase on-device ETA breakdown (evict_s + generate_s + reload_s = total_s) calibrated for this machine's GPU bandwidth, quant, live swap pressure, and prior measured runs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "media_model": {"type": "string", "description": "e.g. klein-4b, klein-9b, ltx-2.5-22b, acestep-1.5-turbo, sa3-sm-sfx, remote"},
                "task": {"type": "string", "description": "image, video_i2v, video_t2v, music, or sfx"},
                "count": {"type": "integer", "description": "Number of items in batch (default 1)"},
                "seconds": {"type": "integer", "description": "Video duration in seconds (default 3)"},
                "safe_swap": {"type": "boolean", "description": "Whether to include local LLM eviction + reload overhead (default true)"},
                "llm_model": {"type": "string", "description": "Currently loaded local LLM model name (optional)"},
            },
            "required": ["media_model", "task"],
        },
    },
    {
        "name": "lk_route_decision",
        "description": "Pick the optimal model & compute target (local Safe GPU Swap vs Remote GPU) for a prompt using either the built-in 0-MB GPU/quant router or an optional System-One decision model (Laya-MLX ~0.4G or Kev /v1/systemone).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "task": {"type": "string", "enum": ["image", "edit_image", "video_i2v", "video_t2v", "music", "sfx"]},
            },
            "required": ["prompt", "task"],
        },
    },
    {
        "name": "lk_set_media_defaults",
        "description": "Configure per-task default models (e.g. image=klein-4b, video_i2v=ltx-2.5-22b), orchestration policy (ask, yolo, auto_smart, local_swap, remote_first), safe_swap, and optional Laya-MLX / Kev System-One router URL.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "policy": {"type": "string", "enum": ["ask", "yolo", "auto_smart", "local_swap", "remote_first"]},
                "safe_swap": {"type": "boolean"},
                "models": {
                    "type": "object",
                    "description": "Map of task -> model id, e.g. {\"image\": \"klein-4b\", \"video_i2v\": \"ltx-2.5-22b\", \"music\": \"acestep-1.5-turbo\"}",
                },
                "router": {"type": "string", "enum": ["none", "laya_mlx", "kev"]},
                "router_url": {"type": "string", "description": "Local HTTP endpoint for Laya-MLX or Kev server"},
            },
        },
    },
    {
        "name": "lk_evict_gpu",
        "description": "Safely evict running local LLM servers (llama-server / Ollama) to free Apple Silicon Metal GPU RAM before running a heavy media model, recording measured eviction time.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "lk_generate_media",
        "description": "GPU-Safe Media Orchestrator: generate images (FLUX.2 Klein 4B/9B), real AI videos & Image-to-Video (LTX-2.5 22B I2VA via source_image), video extend, music (ACE-Step), or SFX — single item OR cohesive multi-asset batch (items + style_prefix) in ONE Safe GPU Swap (evict local LLM -> generate -> wipe cache -> auto-reload LLM), or auto-delegate to Remote GPU when RAM/swap is tight.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cwd": {"type": "string", "description": "Workspace directory where media/ outputs will be written (defaults to current directory)."},
                "kind": {"type": "string", "enum": ["image", "video", "music", "sfx"]},
                "prompt": {"type": "string"},
                "source_image": {"type": "string", "description": "For Image-to-Video (kind='video'): path to image to animate with LTX-2.5 I2VA."},
                "extend_from": {"type": "string", "description": "For Video Extend (kind='video'): path to clip to extend."},
                "seconds": {"type": "integer", "description": "Video duration in seconds (2-8, default 3)."},
                "model": {"type": "string", "description": "Optional explicit model override (klein-4b, klein-9b, ltx-2.5-22b, acestep-1.5-turbo, sa3-sm-sfx, remote)."},
                "filename": {"type": "string", "description": "Optional relative output path like media/aquarium_hero.png"},
                "style_prefix": {"type": "string", "description": "Shared visual/audio style bible prepended to all batch items."},
                "safe_swap": {"type": "boolean", "description": "Evict local LLM during generation and auto-reload afterward (default true)."},
                "items": {
                    "type": "array",
                    "description": "Multi-asset single-swap batch (can chain generated hero image into a video item via source_image in ONE GPU swap!).",
                    "items": {
                        "type": "object",
                        "properties": {
                            "kind": {"type": "string", "enum": ["image", "video", "music", "sfx"]},
                            "prompt": {"type": "string"},
                            "source_image": {"type": "string"},
                            "extend_from": {"type": "string"},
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
    {
        "name": "lk_wp_connect",
        "description": "Connect LocalKoder WordPress MCP to ANY real WordPress site (production, staging, LocalWP, Docker, or local Playground) using a WordPress Application Password (saved chmod 0600).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "site_url": {"type": "string", "description": "e.g. https://mysite.com or http://127.0.0.1:9400"},
                "username": {"type": "string"},
                "app_password": {"type": "string"},
                "verify": {"type": "boolean"},
            },
            "required": ["site_url", "username", "app_password"],
        },
    },
    {
        "name": "lk_wp_site_info",
        "description": "Inspect the connected live WordPress site: title, tagline, active theme, pages, posts, and media library.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "lk_wp_upload_media",
        "description": "Upload a local AI-generated image (FLUX.2), video (LTX-2.5 I2VA), or audio file straight into the connected WordPress Media Library and return its attachment ID & live URL.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Local file path to upload"},
                "alt_text": {"type": "string"},
                "title": {"type": "string"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "lk_wp_upsert_page",
        "description": "Create or update a live WordPress Gutenberg block page or post and optionally set it as the site's Home page.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "content": {"type": "string"},
                "slug": {"type": "string"},
                "page_id": {"type": "integer"},
                "status": {"type": "string", "enum": ["publish", "draft"]},
                "post_type": {"type": "string", "enum": ["pages", "posts"]},
                "set_front_page": {"type": "boolean"},
            },
            "required": ["title", "content"],
        },
    },
    {
        "name": "lk_wp_update_site",
        "description": "Customize the live WordPress site title, tagline, front page ID, or Global Styles custom CSS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "description": {"type": "string"},
                "front_page_id": {"type": "integer"},
                "custom_css": {"type": "string"},
            },
        },
    },
    {
        "name": "lk_voice_transcribe",
        "description": "Transcribe an audio file using local Apple Silicon Metal Whisper (whisper-cli, 100% offline) or configured cloud STT (Mistral Voxtral / Groq / OpenAI).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "engine": {"type": "string"},
                "language": {"type": "string"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "lk_voice_speak",
        "description": "Synthesize natural speech audio via offline macOS Neural TTS (0 VRAM), ElevenLabs, OpenAI TTS, or custom Kokoro/Voxtral endpoint.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "out_dir": {"type": "string"},
                "engine": {"type": "string"},
                "voice": {"type": "string"},
            },
            "required": ["text"],
        },
    },
]


def execute_mcp_tool(name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute one LocalKoder orchestrator MCP tool and return a structured dict."""
    a = args if isinstance(args, dict) else {}

    if name == "lk_open_model_studio":
        hw = get_hardware_profile()
        mem = get_live_memory()
        return {
            "ok": True,
            "studio_uri": STUDIO_URI,
            "hardware": hw,
            "memory": mem,
            "live_models": discover_live_local_models(timeout=0.5),
            "downloaded_count": len(discover_downloaded_ggufs()),
            "note": "LocalKoder Model & GPU Studio ready.",
        }

    if name == "lk_models_list":
        hw = get_hardware_profile()
        mem = get_live_memory()
        return {
            "ok": True,
            "hardware": hw,
            "memory": mem,
            "live_models": discover_live_local_models(timeout=0.5),
            "downloaded_ggufs": discover_downloaded_ggufs(),
            "remote_status": get_remote_status(),
        }

    if name == "lk_models_search":
        q = str(a.get("query") or "qwen4").strip()
        lim = max(1, min(25, int(a.get("limit") or 10)))
        sort = str(a.get("sort") or "downloads")
        rows = search_hf_gguf(q, limit=lim, sort=sort)
        hw = get_hardware_profile()
        return {"ok": True, "query": q, "gpu_budget_gb": hw.get("gpu_budget_gb"), "results": rows}

    if name == "lk_models_download":
        repo_id = str(a.get("repo_id") or "").strip()
        if not repo_id:
            return {"ok": False, "error": "Provide repo_id (e.g. unsloth/Qwen4-35B-A3B-GGUF)"}
        mem = get_live_memory()
        disk_free = float(mem.get("disk_free_gib") or 0.0)
        if disk_free < 10.0:
            return {"ok": False, "error": f"Disk free ({disk_free:.1f} GiB) is below 10 GB safety floor."}
        req_q = str(a.get("quant") or "").strip()
        sv = survey_hf_quants(repo_id)
        rows = sv.get("rows") or []
        chosen = None
        if req_q:
            chosen = next((r for r in rows if req_q.lower() in str(r.get("quant") or "").lower()), None)
        if chosen is None and rows:
            chosen = pick_best_quant(rows)
        if not chosen:
            return {"ok": False, "error": f"No fitting GGUF quant found in {repo_id}", "survey": sv}
        fname = str(chosen.get("filename") or "")
        qname = str(chosen.get("quant") or req_q)
        size_gb = float(chosen.get("size_gb") or 0.0)
        if size_gb > 0 and (disk_free - size_gb) < 10.0:
            return {"ok": False, "error": f"Downloading {qname} ({size_gb:.1f} GB) would drop disk free below 10 GB floor ({disk_free:.1f} GiB free)."}
        try:
            from huggingface_hub import hf_hub_download
            local_p = hf_hub_download(repo_id=repo_id, filename=fname)
            return {"ok": True, "repo_id": repo_id, "quant": qname, "filename": fname, "size_gb": size_gb, "path": str(local_p)}
        except ImportError:
            hf_cli = shutil.which("hf") or shutil.which("huggingface-cli")
            if not hf_cli:
                return {"ok": False, "error": f"Install huggingface_hub or run `lk run {repo_id}:{qname}` to download {fname} ({size_gb:.1f} GB)."}
            cmd = [hf_cli, "download", repo_id, fname]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
            if p.returncode != 0:
                return {"ok": False, "error": (p.stderr or p.stdout or "hf download failed")[-300:]}
            return {"ok": True, "repo_id": repo_id, "quant": qname, "filename": fname, "size_gb": size_gb, "path": (p.stdout or "").strip().splitlines()[-1] if p.stdout else ""}
        except Exception as e:
            return {"ok": False, "error": f"Download failed: {e}"}

    if name == "lk_models_run":
        mod = str(a.get("model") or "").strip()
        quant = str(a.get("quant") or "").strip()
        ctx = int(a.get("ctx") or 32768)
        keep = bool(a.get("keep_existing", False))
        if not mod:
            return {"ok": False, "error": "Provide model (HF repo ID or local .gguf path)."}
        if not shutil.which("llama-server"):
            return {"ok": False, "error": "llama-server not found in PATH. Install llama.cpp (brew install llama.cpp)."}
        evicted = None
        if not keep:
            t_ev0 = time.perf_counter()
            evicted = evict_local_models(wait=True)
            if evicted and (evicted.get("stopped_llama_pids") or evicted.get("stopped_ollama_models")):
                record_timing("evict", "local_llm", time.perf_counter() - t_ev0)
        # Prefer guarded Qwen 4 script if present on this Mac
        if "qwen4-35b" in mod.lower() and (Path.home() / "x" / "qwen4" / "run_safe.sh").is_file():
            env = {**os.environ, "Q": quant or "UD-Q2_K_XL", "NCMOE": "6", "MMPROJ": "1"}
            p = subprocess.run([str(Path.home() / "x" / "qwen4" / "run_safe.sh"), "start"], env=env, capture_output=True, text=True, timeout=180)
            mem_after = get_live_memory()
            if p.returncode == 0:
                return {
                    "ok": True,
                    "model": f"qwen4-35b-a3b:{quant or 'UD-Q2_K_XL'}",
                    "api_base": "http://127.0.0.1:8897/v1",
                    "hardware": get_hardware_profile(),
                    "memory": mem_after,
                    "evicted": evicted,
                }
            return {"ok": False, "error": (p.stderr or p.stdout or "run_safe.sh failed")[-320:], "evicted": evicted}
        _, _, is_moe = parse_params_from_repo(mod)
        opt = build_optimal_launch_cmd(mod, quant=quant, ctx=ctx, is_moe=is_moe)
        lp = int(opt["port"])
        log_dir = Path.home() / ".localcoder" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"lk_server_{lp}.log"
        log_f = open(log_path, "wb")
        t_ld0 = time.perf_counter()
        proc = subprocess.Popen(shlex.split(opt["cmd"]), stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(300):
            if proc.poll() is not None:
                log_f.close()
                return {"ok": False, "error": f"llama-server exited early (code {proc.returncode}). Log: {log_path}", "evicted": evicted}
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{lp}/health", timeout=1) as hr:
                    if hr.status == 200:
                        log_f.close()
                        load_s = round(time.perf_counter() - t_ld0, 2)
                        mem_ld = get_live_memory()
                        record_timing("load_llm", normalize_model_key(mod, quant), load_s, gpu_gb=float(mem_ld.get("wired_gib") or 0.0), quant=quant)
                        return {
                            "ok": True,
                            "model": f"{mod}:{quant}" if quant else mod,
                            "api_base": f"http://127.0.0.1:{lp}/v1",
                            "load_s": load_s,
                            "hardware": get_hardware_profile(),
                            "memory": mem_ld,
                            "evicted": evicted,
                        }
            except Exception:
                pass
            time.sleep(1)
        log_f.close()
        return {"ok": False, "error": f"Timed out waiting for llama-server on :{lp}. Log: {log_path}", "evicted": evicted}

    if name == "lk_compute_benchmark":
        return run_local_compute_benchmark()

    if name == "lk_remote_deploy":
        return deploy_all_in_one_stack(
            provider=str(a.get("provider") or "modal"),
            mode=str(a.get("mode") or "all"),
            budget=str(a.get("budget") or "1h"),
            max_usd=float(a.get("max_usd") or 1.0),
            dry_run=bool(a.get("dry_run", True)),
        )

    if name == "lk_skills_discover":
        return discover_cross_agent_skills(query=str(a.get("query") or ""), source_filter=str(a.get("source") or ""))

    if name == "lk_3d_status":
        wdir = Path(str(a.get("cwd") or os.getcwd())).expanduser()
        return detect_3d_capabilities(wdir)

    if name == "lk_image_to_3d":
        wdir = Path(str(a.get("cwd") or os.getcwd())).expanduser()
        return run_image_to_3d(
            wdir,
            str(a.get("image_path") or ""),
            backend=str(a.get("backend") or "auto"),
            model=str(a.get("model") or "triposg"),
            max_cost=float(a.get("max_cost") or 0.5),
            import_to_blender=bool(a.get("import_to_blender", True)),
            dry_run=bool(a.get("dry_run", False)),
        )

    if name == "lk_rag_index":
        wdir = Path(str(a.get("cwd") or os.getcwd())).expanduser()
        return index_workspace_rag(wdir, force=bool(a.get("force", False)))

    if name == "lk_rag_query":
        wdir = Path(str(a.get("cwd") or os.getcwd())).expanduser()
        return query_workspace_rag(wdir, str(a.get("query") or ""), top_k=int(a.get("top_k") or 8))

    if name == "lk_system_map":
        wdir = Path(str(a.get("cwd") or os.getcwd())).expanduser()
        return build_system_map(wdir)

    if name == "lk_swarm_create":
        wdir = Path(str(a.get("cwd") or os.getcwd())).expanduser()
        return create_worktree_swarm(
            wdir,
            list(a.get("tasks") or []),
            flight_mode=bool(a.get("flight_mode", True)),
            backend=str(a.get("backend") or "local_lk"),
            dry_run=bool(a.get("dry_run", False)),
        )

    if name == "lk_swarm_merge":
        return check_and_merge_swarm(
            str(a.get("swarm_id") or ""),
            apply_merge=bool(a.get("apply_merge", False)),
            test_cmd=str(a.get("test_cmd") or ""),
        )

    if name == "lk_swarm_cleanup":
        return cleanup_swarm(str(a.get("swarm_id") or ""), delete_branches=bool(a.get("delete_branches", False)))

    if name == "lk_director_storyboard":
        return create_storyboard_plan(
            str(a.get("logline") or ""),
            style=str(a.get("style") or "Cinematic deep-sea neon noir, 35mm anamorphic"),
            shot_count=int(a.get("shot_count") or 5),
            bpm=float(a.get("bpm") or 112.0),
            aspect=str(a.get("aspect") or "16:9"),
        )

    if name == "lk_director_approve":
        wdir = Path(str(a.get("cwd") or os.getcwd())).expanduser()
        return approve_storyboard_and_export_orb(str(a.get("project_id") or ""), wdir)

    if name == "lk_egress_policy":
        if any(k in a for k in ("air_gapped_offline", "allowed_outbound_domains", "require_approval_for")):
            return {"ok": True, "policy": save_egress_policy(a)}
        return {"ok": True, "policy": get_egress_policy()}

    if name == "lk_lesson_pearl":
        from localcoder.engine.studio_extras import lesson_pearl_action
        wdir = Path(str(a.get("cwd") or os.getcwd())).expanduser() if a.get("cwd") else Path(os.getcwd())
        return lesson_pearl_action(
            str(a.get("action") or "list"),
            title=str(a.get("title") or ""),
            step=str(a.get("step") or ""),
            kind=str(a.get("kind") or "remember"),
            summary=str(a.get("summary") or ""),
            cwd=wdir,
        )

    if name == "lk_self_improve_diagnose":
        from localcoder.engine.studio_extras import run_self_improve_diagnose, set_codebase_lock
        if "codebase_locked" in a and a["codebase_locked"] is not None:
            set_codebase_lock(bool(a["codebase_locked"]))
        wdir = Path(str(a.get("cwd") or os.getcwd())).expanduser()
        return run_self_improve_diagnose(wdir, test_cmd=str(a.get("test_cmd") or ""))

    if name == "lk_cast_library":
        from localcoder.engine.studio_extras import manage_cast_library
        return manage_cast_library(
            str(a.get("action") or "list"),
            name=str(a.get("name") or ""),
            kind=str(a.get("kind") or "character"),
            style_prompt=str(a.get("style_prompt") or ""),
            reference_images=a.get("reference_images") if isinstance(a.get("reference_images"), list) else None,
            lora_path=str(a.get("lora_path") or ""),
            seed=int(a.get("seed") or 42),
            consent_confirmed=bool(a.get("consent_confirmed", False)),
        )

    if name == "lk_upscale_media":
        from localcoder.engine.studio_extras import upscale_media_file
        wdir = Path(str(a.get("cwd") or os.getcwd())).expanduser()
        return upscale_media_file(
            wdir,
            str(a.get("input_path") or ""),
            scale=int(a.get("scale") or 2),
            out_path=str(a.get("out_path") or ""),
        )

    if name == "lk_gpu_status":
        hw = get_hardware_profile()
        mem = get_live_memory()
        live_llms = discover_live_local_models()
        on_disk = discover_downloaded_ggufs()
        ram_gb = hw.get("total_ram_gb") or hw.get("ram_gb", 0)
        gpu_budget = float(hw.get("gpu_budget_gb") or 17.8)
        wired_gib = round(float(mem.get("wired_gib") or 0.0), 2)
        swap_gib = round(float(mem.get("swap_gib") or 0.0), 2)
        disk_free_gib = round(float(mem.get("disk_free_gib") or 0.0), 1)
        live_mem = {
            "wired_gib": wired_gib,
            "swap_gib": swap_gib,
            "free_gpu_budget_gib": round(max(0.0, gpu_budget - wired_gib), 2),
            "pressure": mem.get("pressure", "normal"),
            "disk_free_gib": disk_free_gib,
        }
        return {
            "ok": True,
            "hardware": {
                "chip": hw.get("chip", ""),
                "ram_gb": ram_gb,
                "total_ram_gb": ram_gb,
                "gpu_budget_gb": hw.get("gpu_budget_gb", 0),
                "bandwidth_gbps": hw.get("bandwidth_gbps", 0),
            },
            "live_memory": live_mem,
            "memory": live_mem,
            "loaded_local_llms": live_llms,
            "live_models": live_llms,
            "downloaded_ggufs_count": len(on_disk),
            "downloaded_ggufs": on_disk[:12],
            "openlocal_media_installed": bool(shutil.which("openlocal-media")),
            "media_policy": get_media_policy(),
            "remote_status": get_remote_status(),
            "device_timings": get_device_timing_profile(),
        }

    if name == "lk_check_fit":
        if a.get("llm_repo"):
            return {"ok": True, "llm_quants": survey_hf_quants(str(a["llm_repo"]))}
        task = str(a.get("task") or "image").lower()
        count = max(1, int(a.get("count") or 1))
        secs = max(2, min(8, int(a.get("seconds") or 3)))
        live = discover_live_local_models()
        active_llm = str(live[0].get("model") or "local-llm") if live else ""
        opts = _get_media_options(task, task=task, count=count, llm_model=active_llm, safe_swap=bool(live), seconds_clip=secs)
        return {
            "ok": True,
            "task": task,
            "count": count,
            "active_local_llm": active_llm or None,
            "policy": get_media_policy(),
            "options": opts,
        }

    if name == "lk_estimate_eta":
        m_id = str(a.get("media_model") or "klein-4b")
        task = str(a.get("task") or "image")
        count = max(1, int(a.get("count") or 1))
        secs = max(2, min(8, int(a.get("seconds") or 3)))
        safe_swap = bool(a.get("safe_swap", True))
        llm_m = str(a.get("llm_model") or "")
        if not llm_m:
            live = discover_live_local_models()
            llm_m = str(live[0].get("model") or "local-llm") if live else ""
        plan = estimate_swap_plan(
            llm_model=llm_m or "local-llm",
            media_model=m_id,
            media_task=task,
            count=count,
            seconds_clip=secs,
            safe_swap=(safe_swap and bool(llm_m) and m_id != "remote"),
            is_remote=(m_id == "remote"),
        )
        return {"ok": True, "media_model": m_id, "task": task, "swap_plan": plan}

    if name == "lk_route_decision":
        prompt = str(a.get("prompt") or "")
        task = str(a.get("task") or "image").lower()
        hw = get_hardware_profile()
        mem = get_live_memory()
        opts = _get_media_options(task, task=task)
        decision = route_media_decision(
            prompt,
            task,
            opts,
            gpu_now_gb=float(mem.get("wired_gib") or 0.0),
            gpu_budget_gb=float(hw.get("gpu_budget_gb") or 17.8),
            swap_gb=float(mem.get("swap_gib") or 0.0),
        )
        return {"ok": True, "task": task, "decision": decision, "options": opts}

    if name == "lk_set_media_defaults":
        pol = save_media_policy(
            policy=a.get("policy"),
            safe_swap=a.get("safe_swap"),
            models=a.get("models") if isinstance(a.get("models"), dict) else None,
            router=a.get("router"),
            router_url=a.get("router_url"),
        )
        return {"ok": True, "policy": pol}

    if name == "lk_evict_gpu":
        t0 = time.perf_counter()
        ev = evict_local_models(wait=True, timeout_s=6.0)
        el = round(time.perf_counter() - t0, 2)
        if ev.get("stopped_llama_pids") or ev.get("stopped_ollama_models"):
            record_timing("evict", "local_llm", el)
        mem = get_live_memory()
        return {
            "ok": True,
            "evicted": ev,
            "evict_s": el,
            "wired_gib_after": round(float(mem.get("wired_gib") or 0.0), 2),
            "swap_gib_after": round(float(mem.get("swap_gib") or 0.0), 2),
        }

    if name == "lk_generate_media":
        cwd = Path(str(a.get("cwd") or os.getcwd())).resolve()
        cwd.mkdir(parents=True, exist_ok=True)
        raw_items = a.get("items") if isinstance(a.get("items"), list) and a.get("items") else None
        style_prefix = str(a.get("style_prefix") or "").strip()
        batch_items: list[dict[str, Any]] = []
        if raw_items:
            for bi in raw_items:
                if isinstance(bi, dict) and bi.get("prompt"):
                    pr = str(bi["prompt"]).strip()
                    if style_prefix and style_prefix.lower() not in pr.lower():
                        pr = f"{style_prefix}. {pr}"
                    batch_items.append({
                        "kind": str(bi.get("kind") or a.get("kind") or "image").lower(),
                        "prompt": pr,
                        "filename": bi.get("filename") or bi.get("out") or "",
                        "model": str(bi.get("model") or a.get("model") or "").strip(),
                        "source_image": str(bi.get("source_image") or bi.get("image") or "").strip(),
                        "extend_from": str(bi.get("extend_from") or "").strip(),
                        "seconds": bi.get("seconds") or a.get("seconds"),
                    })
        else:
            pr = str(a.get("prompt") or "").strip()
            if not pr:
                return {"ok": False, "error": "Provide prompt or items[]"}
            if style_prefix and style_prefix.lower() not in pr.lower():
                pr = f"{style_prefix}. {pr}"
            batch_items.append({
                "kind": str(a.get("kind") or "image").lower(),
                "prompt": pr,
                "filename": a.get("filename") or "",
                "model": str(a.get("model") or "").strip(),
                "source_image": str(a.get("source_image") or a.get("image") or "").strip(),
                "extend_from": str(a.get("extend_from") or "").strip(),
                "seconds": a.get("seconds"),
            })

        primary_kind = batch_items[0]["kind"]
        primary_task = (
            "video_i2v" if (primary_kind == "video" and batch_items[0].get("source_image"))
            else ("video_t2v" if primary_kind == "video" else primary_kind)
        )
        hw = get_hardware_profile()
        mem = get_live_memory()
        opts = _get_media_options(primary_kind, task=primary_task, count=len(batch_items))
        chosen_model = batch_items[0].get("model") or ""
        route_info: dict[str, Any] = {}
        if not chosen_model:
            route_info = route_media_decision(
                batch_items[0]["prompt"],
                primary_task,
                opts,
                gpu_now_gb=float(mem.get("wired_gib") or 0.0),
                gpu_budget_gb=float(hw.get("gpu_budget_gb") or 17.8),
                swap_gb=float(mem.get("swap_gib") or 0.0),
            )
            chosen_model = route_info.get("model") or "klein-4b"

        if chosen_model == "remote":
            t0 = time.perf_counter()
            mod_n = "audio" if primary_kind in ("music", "sfx", "voice") else primary_kind
            init_p = None
            src_r = str(batch_items[0].get("source_image") or "").strip()
            if src_r:
                cand = Path(src_r).resolve() if os.path.isabs(src_r) else _safe_workspace_path(cwd, src_r)
                if cand.is_file():
                    init_p = cand
            res_r = remote_generate_media(mod_n, batch_items[0]["prompt"], cwd, out_rel=str(batch_items[0].get("filename") or ""), init_image_path=init_p)
            el = round(time.perf_counter() - t0, 1)
            if res_r.get("ok"):
                rem_k = "remote-video" if "video" in primary_task else ("remote-audio" if primary_task in ("music", "sfx") else "remote-image")
                record_timing("media", f"{rem_k}:{primary_task}", el)
            return {**res_r, "routed_by": route_info, "elapsed_s": el}

        # Safe GPU Swap: capture running local LLM -> evict -> run batch -> auto-reload!
        safe_swap = bool(a.get("safe_swap", get_media_policy().get("safe_swap", True)))
        saved_srv = capture_local_server_cmd() if safe_swap else None
        evict_s = 0.0
        if saved_srv:
            t_ev0 = time.perf_counter()
            evict_local_models(wait=True, timeout_s=5.0)
            evict_s = round(time.perf_counter() - t_ev0, 2)
            record_timing("evict", "local_llm", evict_s)

        key_map = {"image": "images", "sfx": "sfx", "music": "music", "video": "videos"}
        spec_batch: dict[str, list[dict[str, Any]]] = {}
        planned_img_outs: set[str] = set()
        for bi in batch_items:
            if bi["kind"] == "image" and bi.get("filename"):
                try:
                    planned_img_outs.add(str(_safe_workspace_path(cwd, str(bi["filename"]))))
                except Exception:
                    pass
        for bi in batch_items:
            ak = key_map.get(bi["kind"], "images")
            row_b: dict[str, Any] = {"prompt": bi["prompt"]}
            bm = bi.get("model") or (chosen_model if bi["kind"] == primary_kind else "")
            if bm and bm != "remote":
                row_b["model"] = bm
            if bi.get("filename"):
                row_b["out"] = bi["filename"]
            if bi.get("source_image"):
                sp = Path(bi["source_image"]).resolve() if os.path.isabs(bi["source_image"]) else _safe_workspace_path(cwd, bi["source_image"])
                if sp.is_file() or str(sp) in planned_img_outs:
                    row_b["image"] = str(sp)
            if bi.get("extend_from"):
                ep = Path(bi["extend_from"]).resolve() if os.path.isabs(bi["extend_from"]) else _safe_workspace_path(cwd, bi["extend_from"])
                if ep.is_file():
                    row_b["extend_from"] = str(ep)
            if bi.get("seconds"):
                row_b["seconds"] = max(2, min(8, int(bi["seconds"])))
            spec_batch.setdefault(ak, []).append(row_b)

        t_gen0 = time.time()
        job_res = _run_openlocal_media(cwd, spec_batch)
        jid = str(job_res.get("job_id") or "")
        artifacts: list[str] = []
        peak_gb = 0.0
        wiped_gb = 0.0
        gen_err = str(job_res.get("error") or "")
        actual_s = 0.0

        if jid and not gen_err:
            while (time.time() - t_gen0) < 900:
                st = _check_openlocal_media_status(jid)
                jst = str(st.get("status") or "").lower()
                if jst in ("done", "failed", "error"):
                    res_obj = st.get("result") if isinstance(st.get("result"), dict) else {}
                    actual_s = round(float(st.get("elapsed_s") or (time.time() - t_gen0)), 1)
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
                                    artifacts.append(str(Path(str(it["output"])).resolve()))
                                elif it.get("error"):
                                    gen_err = str(it["error"])
                    if jst != "done" and not gen_err:
                        gen_err = str(st.get("error") or f"Job {jid} failed")
                    break
                time.sleep(1.5)

        reload_s = 0.0
        if saved_srv:
            saved_cmd, saved_port = saved_srv
            try:
                log_dir = Path.home() / ".localcoder" / "logs"
                log_dir.mkdir(parents=True, exist_ok=True)
                rf = open(log_dir / f"lk_server_{saved_port}.log", "wb")
                t_rl0 = time.perf_counter()
                subprocess.Popen(shlex.split(saved_cmd), stdout=rf, stderr=subprocess.STDOUT, start_new_session=True)
                for _ in range(90):
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{saved_port}/health", timeout=0.8) as hr:
                            if hr.status == 200:
                                reload_s = round(time.perf_counter() - t_rl0, 2)
                                record_timing("load_llm", normalize_model_key("reloaded-llm"), reload_s)
                                break
                    except Exception:
                        pass
                    time.sleep(0.5)
            except Exception:
                pass

        return {
            "ok": bool(artifacts) and not gen_err,
            "artifacts": artifacts,
            "model": chosen_model,
            "task": primary_task,
            "routed_by": route_info,
            "timings": {
                "evict_s": evict_s,
                "generate_s": actual_s,
                "reload_s": reload_s,
                "peak_wired_gb": peak_gb,
                "wiped_cache_gb": wiped_gb,
            },
            "error": gen_err or None,
        }

    if name == "lk_wp_connect":
        return wp_connect(
            site_url=str(a.get("site_url") or ""),
            username=str(a.get("username") or ""),
            app_password=str(a.get("app_password") or ""),
            verify=bool(a.get("verify", True)),
        )

    if name == "lk_wp_site_info":
        return wp_site_info()

    if name == "lk_wp_upload_media":
        fp = Path(str(a.get("path") or "")).expanduser().resolve()
        return wp_upload_media(fp, alt_text=str(a.get("alt_text") or ""), title=str(a.get("title") or ""))

    if name == "lk_wp_upsert_page":
        return wp_upsert_page(
            title=str(a.get("title") or "Untitled"),
            content=str(a.get("content") or ""),
            slug=str(a.get("slug") or ""),
            page_id=int(a["page_id"]) if a.get("page_id") else None,
            status=str(a.get("status") or "publish"),
            post_type=str(a.get("post_type") or "pages"),
            set_front_page=bool(a.get("set_front_page", False)),
        )

    if name == "lk_wp_update_site":
        return wp_update_site(
            title=a.get("title"),
            description=a.get("description"),
            front_page_id=int(a["front_page_id"]) if a.get("front_page_id") else None,
            custom_css=a.get("custom_css"),
        )

    if name == "lk_voice_transcribe":
        fp = Path(str(a.get("path") or "")).expanduser().resolve()
        return transcribe_audio(fp, engine=str(a.get("engine") or ""), language=str(a.get("language") or ""))

    if name == "lk_voice_speak":
        od = Path(str(a.get("out_dir") or os.getcwd())).expanduser().resolve()
        return synthesize_speech(str(a.get("text") or ""), od, engine=str(a.get("engine") or ""), voice=str(a.get("voice") or ""))

    return {"ok": False, "error": f"Unknown MCP tool: {name}"}


MCP_TOOLSETS: dict[str, set[str]] = {
    "models": {"lk_open_model_studio", "lk_models_list", "lk_models_search", "lk_models_download", "lk_models_run", "lk_gpu_status", "lk_evict_gpu", "lk_compute_benchmark", "lk_remote_deploy"},
    "media": {"lk_gpu_status", "lk_check_fit", "lk_estimate_eta", "lk_route_decision", "lk_evict_gpu", "lk_generate_media", "lk_voice_transcribe", "lk_voice_speak", "lk_director_storyboard", "lk_director_approve", "lk_cast_library", "lk_upscale_media"},
    "3d": {"lk_3d_status", "lk_image_to_3d", "lk_gpu_status", "lk_evict_gpu"},
    "wordpress": {"lk_wp_connect", "lk_wp_site_info", "lk_wp_upload_media", "lk_wp_upsert_page", "lk_wp_update_site", "lk_generate_media"},
    "rag": {"lk_rag_index", "lk_rag_query", "lk_system_map", "lk_skills_discover", "lk_lesson_pearl"},
    "swarm": {"lk_swarm_create", "lk_swarm_merge", "lk_swarm_cleanup", "lk_system_map", "lk_egress_policy", "lk_self_improve_diagnose"},
    "director": {"lk_director_storyboard", "lk_director_approve", "lk_cast_library", "lk_upscale_media", "lk_generate_media", "lk_voice_speak", "lk_gpu_status"},
}


def get_filtered_tools(toolset: str = "all") -> list[dict[str, Any]]:
    ts = (toolset or "all").strip().lower()
    if ts == "all" or ts not in MCP_TOOLSETS:
        return MCP_TOOLS
    allow = MCP_TOOLSETS[ts]
    return [t for t in MCP_TOOLS if t.get("name") in allow]


def handle_jsonrpc_message(msg: dict[str, Any], *, toolset: str = "all") -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request and return the response dict (or None for notifications)."""
    method = str(msg.get("method") or "")
    mid = msg.get("id")
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": mid, "result": {}}
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"listChanged": False},
                    "extensions": {
                        "io.modelcontextprotocol/ui": {"mimeTypes": [MCP_APP_MIME]},
                    },
                },
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"tools": get_filtered_tools(toolset)}}
    if method == "resources/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"resources": MCP_RESOURCES}}
    if method == "resources/read":
        uri = str(params.get("uri") or "")
        if uri == STUDIO_URI:
            html = _read_mcp_app_html("model_studio.html")
            return {"jsonrpc": "2.0", "id": mid, "result": {"contents": [{"uri": uri, "mimeType": MCP_APP_MIME, "text": html}]}}
        if uri == GPU_CARD_URI:
            html = _read_mcp_app_html("gpu_card.html")
            return {"jsonrpc": "2.0", "id": mid, "result": {"contents": [{"uri": uri, "mimeType": MCP_APP_MIME, "text": html}]}}
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": f"Unknown resource URI: {uri}"}}
    if method == "tools/call":
        tname = str(params.get("name") or "")
        targs = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        try:
            res = execute_mcp_tool(tname, targs)
            return {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res, indent=2)}],
                    "structuredContent": res,
                    "isError": not bool(res.get("ok", True)),
                },
            }
        except Exception as e:
            return {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"ok": False, "error": str(e)})}],
                    "isError": True,
                },
            }
    if mid is None:
        return None
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def _read_stdio_message(stdin_buf) -> tuple[dict[str, Any] | None, bool]:
    """Read either newline-delimited JSON or Content-Length framed JSON-RPC from stdin."""
    while True:
        line = stdin_buf.readline()
        if not line:
            return None, False
        s = line.decode("utf-8", errors="replace").strip()
        if not s:
            continue
        if s.lower().startswith("content-length:"):
            length = int(s.split(":", 1)[1].strip())
            while True:
                hdr = stdin_buf.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stdin_buf.read(length)
            return json.loads(body.decode("utf-8", errors="replace")), True
        return json.loads(s), False


def _write_stdio_message(stdout_buf, payload: dict[str, Any], framed: bool) -> None:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if framed:
        header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
        stdout_buf.write(header + raw)
    else:
        stdout_buf.write(raw + b"\n")
    stdout_buf.flush()


def run_mcp_stdio(toolset: str | None = None) -> int:
    """Run the LocalKoder MCP server over stdin/stdout until EOF."""
    ts = toolset or os.environ.get("LOCALKODER_MCP_TOOLSET") or "all"
    stdin_buf = sys.stdin.buffer
    stdout_buf = sys.stdout.buffer
    while True:
        try:
            msg, framed = _read_stdio_message(stdin_buf)
        except Exception:
            break
        if msg is None:
            break
        resp = handle_jsonrpc_message(msg, toolset=ts)
        if resp is not None:
            try:
                _write_stdio_message(stdout_buf, resp, framed=framed)
            except (BrokenPipeError, OSError):
                break
    return 0


def run_mcp_http(host: str = "127.0.0.1", port: int = 8788, toolset: str = "all") -> int:
    """Loopback Streamable HTTP MCP server (`lk mcp serve --http --port 8788 --toolset all`)."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    ts = toolset or os.environ.get("LOCALKODER_MCP_TOOLSET") or "all"

    class _MCPHTTPHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n > 0 else b"{}"
            try:
                msg = json.loads(raw.decode("utf-8", errors="replace"))
            except Exception as e:
                body = json.dumps({"jsonrpc": "2.0", "error": {"code": -32700, "message": str(e)}}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            resp = handle_jsonrpc_message(msg, toolset=ts)
            body = json.dumps(resp if resp is not None else {"ok": True}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            info = {"ok": True, "server": SERVER_INFO, "toolset": ts, "tool_count": len(get_filtered_tools(ts)), "endpoint": f"http://{host}:{port}/mcp"}
            body = json.dumps(info).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer((host, int(port)), _MCPHTTPHandler)
    print(f"LocalKoder Streamable HTTP MCP listening on http://{host}:{port}/mcp (toolset={ts}, {len(get_filtered_tools(ts))} tools)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


def run_mcp_doctor() -> dict[str, Any]:
    """Self-test stdio JSON-RPC handshake, inspect all 6 host agent configs, Blender :9876, and egress policy."""
    from localcoder.engine.preview import get_plugins_status

    init_r = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    tools_r = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    res_r = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 3, "method": "resources/list", "params": {}})
    plugs = get_plugins_status()
    d3 = detect_3d_capabilities()
    return {
        "ok": bool(init_r and tools_r and res_r),
        "server": SERVER_INFO,
        "tools_count": len(((tools_r or {}).get("result") or {}).get("tools") or []),
        "mcp_apps_count": len(((res_r or {}).get("result") or {}).get("resources") or []),
        "toolsets": {k: len(v) for k, v in MCP_TOOLSETS.items()},
        "host_agents": plugs.get("targets") or {},
        "blender_live": d3.get("blender"),
        "egress": get_egress_policy(),
    }


if __name__ == "__main__":
    raise SystemExit(run_mcp_stdio())
