<div align="center">

<img src="assets/localkoder-logo.svg" width="68" height="68" alt="LocalKoder" />

# LocalKoder (`lk`)

**Lightweight (`39.5 MB` RSS, `0.0%` idle CPU) local coding harness, Safe GPU Swap orchestrator, and locked-down home GPU gateway (`lk serve` / `lk connect`).**

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![macOS App](https://img.shields.io/badge/macOS%20App-Download%20.dmg-10b981.svg)](https://github.com/AnassKartit/localkoder/releases/latest)
[![Server RSS](https://img.shields.io/badge/Server%20RSS-39.5%20MB%20%C2%B7%200%25%20CPU-38bdf8.svg)](#benchmarks-24-gb-macbook-pro-m4-pro)

<br />

<img src="assets/demo.gif" width="820" alt="LocalKoder live demo on a stock 24 GB MacBook Pro M4 Pro: Qwen4-35B-A3B, FLUX.2, LTX-2.5 I2VA, Safe GPU Swap, and 4D WebGL2" />

*Recorded live on a stock 24 GB MacBook Pro M4 Pro (0 cloud APIs, 0 Metal panics) · [Download full 1080p demo MP4](https://github.com/AnassKartit/localkoder/releases/download/v1.0.0/LocalKoder-v1.0.0-demo-1080p.mp4)*

</div>

---

## Why I Built This

Running frontier local models on a stock **24 GB Apple Silicon Mac** (`iogpu.wired_limit_mb=0`, ~17.8 GB safe Metal working set) kept hitting three practical walls:

1. **Prompt bloat on local 32K contexts:** Several popular CLI harnesses inject 16K–26K system/tool tokens on Turn 1, causing 3–5 minute prefill stalls or timeouts on `llama-server`. LocalKoder keeps Turn-1 overhead at **1,225 tokens** (`15.6s` prefill on `Qwen4-35B-A3B`) and prunes tool schemas dynamically per turn.
2. **Metal OOMs / crashes when switching LLM ↔ diffusion models:** Loading FLUX.2 or LTX-2.5 alongside a 35B MoE LLM on 24 GB unified memory causes heavy swap or kernel panics. LocalKoder probes live wired RAM/swap and executes a **4-stage Safe GPU Swap** (`evict LLM → run media batch → clear temp cache → reload LLM`).
3. **Using an idle Home Mac from another laptop safely:** Instead of exposing a full shell or Web UI over a tunnel, `lk serve` defaults to a **Compute-Only** gateway (`HTTP 403` on all file, shell, UI, and agent routes) behind scoped 256-bit Bearer keys (`lk_sk_...`), per-IP brute-force lockout, and a `0600` audit log.

---

## Quick Start

### Install from Source / GitHub
```bash
pip install "git+https://github.com/AnassKartit/localkoder.git"

# Terminal TUI (auto-detects running llama-server / Ollama)
lk

# Pure-stdlib Web Studio + OpenAI /v1 gateway (~39.5 MB settled RSS)
lk web

# Native macOS desktop window (~55 MB RSS via pywebview, optional)
pip install "localkoder[desktop] @ git+https://github.com/AnassKartit/localkoder.git"
lk app
```

*(Standalone signed macOS Apple Silicon `.dmg` is attached under [GitHub Releases](https://github.com/AnassKartit/localkoder/releases), or build locally with `python scripts/build_desktop_dmg.py`.)*

---

## Home GPU Server & Client (`lk serve` ↔ `lk connect`)

Use a Home MacBook Pro or Linux GPU box to power a Windows laptop, thin MacBook Air, or any OpenAI-compatible client (Cursor, OpenCode, Cline, Codex) while keeping source files, git, and terminal execution **local on the client PC**:

```text
Home Mac (24 GB GPU)                           Windows / Thin Laptop (0 MB GPU needed)
┌──────────────────────────────────┐           ┌──────────────────────────────────────┐
│ lk run qwen4 --serve             │◄──HTTPS───│ lk connect https://... --key lk_sk_..│
│ (or `lk serve --lan` /           │  Bearer   │                                      │
│  `--public-url https://gpu...`)  │  lk_sk_   │ `lk`, `lk web`, or `lk app`          │
│                                  │           │ (files, git & shell stay LOCAL)      │
│ Compute-Only default:            │           └──────────────────────────────────────┘
│ • /v1/chat/completions           │
│ • /v1/models & /v1/server/status │
│ • /v1/media/generate (Safe Swap) │
│ • All file/shell/UI routes -> 403│
└──────────────────────────────────┘
```

```bash
# 1. On Home Mac: boot Qwen4 + start Compute-Only server (zero file/shell access)
lk run qwen4 --serve
# Or headless against an already-running local model (supports Cloudflare Tunnel, --lan, or --public-url for Pangolin/Headscale/frp):
lk serve --lan
lk serve revoke      # immediately invalidate all issued keys
lk serve logs        # inspect chmod 0600 audit log

# 2. On Windows / Linux / thin laptop: pair once, then use `lk` or `lk web` normally
lk connect https://<host> --key lk_sk_...
lk connect status
lk connect off
```

Optional opt-in managed sandbox mode (`lk serve --managed --workspace ./sandbox --sandbox offline`) refuses broad paths (`~`, `/`, `/etc`) and runs commands inside an offline macOS Seatbelt sandbox (`(deny network*)` + read-denies on `.ssh`, `.aws`, `.gnupg`, `.kube`, Keychains, browser profiles, and credentials). See [SECURITY.md](SECURITY.md).

---

## Benchmarks (24 GB MacBook Pro M4 Pro)

Measured live on a stock **24 GB Apple MacBook Pro M4 Pro** (`macOS 26.5`, stock `iogpu.wired_limit_mb=0`, **0 kernel panics across 30+ runs**) against the exact same local `llama-server` (`Qwen4-35B-A3B UD-Q2_K_XL`, ~37.9 tok/s).

- Full tables & methodology: [benchmarks/RESULTS.md](benchmarks/RESULTS.md)
- Interactive chart view: [benchmarks/index.html](benchmarks/index.html)
- Raw dataset: [benchmarks/macbook_m4_pro_24gb.json](benchmarks/macbook_m4_pro_24gb.json)
- 60-second local footprint reproduction: `python3 benchmarks/reproduce_footprint_bench.py`
- Offline Jupyter evaluation notebook (zero tunnels): [notebooks/localkoder_offline_eval.ipynb](notebooks/localkoder_offline_eval.ipynb)

### Live 5-Harness Coding, Safe Swap & Footprint Summary

| Harness | Settled Idle RSS | Idle CPU | 32K `TTLCache` Coding (Same `llama-server`) | Turn-1 Prompt / Prefill | Native Safe GPU Swap (LLM ↔ FLUX.2) |
| :--- | ---: | ---: | :--- | :--- | :---: |
| **LocalKoder v1.0** *(Full Web + MCP server)* | **39.5 MB** | **0.00%** | PASS · `111.1s` | **1,225 tok · 15.6s** | **3/3 PASS** (`65.4s` swap, `0` panics) |
| **Pi-Rust 0.1.23** *(Minimal Rust CLI)* | **29.2 MB** | **0.00%** | **PASS · `70.7s`** | 2,583 tok · 23.7s | 0/3 (not built-in) |
| **Pi 0.75.5** *(Node)* | 275.1 MB | 0.00% | PASS · `89.6s` | 1,697 tok · 24.5s | 0/3 (not built-in) |
| **Qwen Code 0.29.7** *(Node)* | 321.8 MB | 0.65% | PASS · `391.4s` | 16,871 tok · 206.0s | 0/3 (not built-in) |
| **OpenCode 2.0.32** | 216.8 MB | 0.38% | TIMEOUT · `480s` | 26,600 tok · ~305s | 0/3 (not built-in) |

*Honest tradeoff:* Minimal single-purpose CLIs (`Pi-Rust`, `Pi`) finish pure single-task 32K coding faster than LocalKoder (`70.7s` / `89.6s` vs `111.1s`) — all three took 3 turns, and the model generated more tokens under LocalKoder's prompt (`1,950` vs `1,173` / `1,497` tokens, at `21.2` vs `26.3` tok/s). LocalKoder optimizes for minimal Turn-1 context overhead (`1,225` vs `16.8K–21.6K` tok), low server footprint (`39.5 MB` vs `150–811 MB` across Claude Code / OpenCode / Codex / Qwen Code / Copilot CLI), and safe unified-memory orchestration.

![LocalKoder vs Pi, Pi-Rust, Qwen Code & OpenCode Benchmark Scorecard](assets/benchmarks/harness_multimodal_scorecard.png)

![Qwen4-35B-A3B Quantization & Runtime Showdown on 24 GB M4 Pro](assets/benchmarks/qwen4_quant_scorecard.png)

---

## Core Architecture & Optional Modules

Built on pure Python stdlib HTTP/SQLite (`0` Docker, `0` Postgres, `0` Redis, `0` Electron):

- **Hardware & Quant Fit Engine** (`engine/hardware.py`, `engine/catalog.py`): Probes Apple Metal / NVIDIA CUDA memory budget, bandwidth, and live wired/swap pressure (`19.2 ms` cold, `0.002 ms` cached) and ranks Hugging Face GGUF quantizations with 4D fit scores.
- **Safe GPU Swap Orchestrator** (`engine/timings.py`, `web_ui.py`): Coordinates local LLMs with `openlocal-media` (`FLUX.2`, `LTX-2.5 I2VA`, `Stable Audio 3`, `Kokoro-82M`) in a single cohesive GPU swap (`1.6s` unload `18.0 → 4.62 GiB` → generate → auto-wipe cache → `11.8s` reload).
- **Local Workspace Indexing & Isolation** (`engine/rag.py`, `engine/sysmap.py`, `engine/swarm.py`): SQLite FTS5 + 128-dim hybrid RAG (`350.6 ms` index / `9.5 ms` query on 64 Python modules), Python AST dependency graph (`293.2 ms`), and isolated `git worktree` parallel task branches with `git merge-tree` dry-run conflict checks.
- **MCP Server & Toolset Profiles** (`mcp_server.py`): Stdio and loopback Streamable HTTP server with 7 focused `--toolset` slices (`models`, `media`, `3d`, `wordpress`, `rag`, `swarm`, `director`) and 2 sandboxed SEP-1865 MCP Apps. `lk plugin install all` auto-wires MCP into Antigravity, Codex, Claude Desktop, Cursor, and OpenCode plus installs 4 skills into Claude Code CLI (add Claude Code CLI MCP via `claude mcp add localmediagen -- lk mcp serve`, then verify with `lk mcp doctor`).
- **Optional Creative & Cloud Bridges**: Direct loopback TCP (`:9876`) bridge to Blender 5.x + Image-to-3D (`engine/studio3d.py`), local WordPress WASM Playground + WP REST (`engine/wordpress.py`), local realtime voice (`engine/realtime_voice.py`), and optional BYOC overflow to Modal Serverless or RunPod pods with hard time/dollar caps (`engine/remote_gpu.py`).

---

## Known Limitations

- **Primary test hardware:** Extensively benchmarked on Apple Silicon (`24 GB M4 Pro`, `macOS 26.5`). Linux/Windows work via `llama-server` / Ollama and `lk connect`, but kernel Seatbelt sandboxing (`sandbox-exec`) is macOS-specific.
- **Single-task latency vs minimal Rust CLIs:** As shown in the benchmark table above, minimal CLIs like `Pi-Rust` complete simple single-file edits faster in wall-clock time.
- **Local media dependencies:** Local image/video generation requires external runtimes (`openlocal-media` / MLX / `sd.cpp`) and model weights; without them, LocalKoder works as a pure coding/RAG/MCP harness or routes media to a remote host / Modal / RunPod.
- **Platform coverage (`v1.0.0`):** Expect occasional rough edges outside the tested macOS + `llama-server` happy path; bug reports and PRs are welcome.

---

## Security & Privacy

Zero telemetry. All credentials (`~/.localcoder/keys.json`, `~/.localcoder/server_key.json`) and audit logs (`~/.localcoder/server_audit.jsonl`) are stored strictly outside workspaces with `chmod 0600`. See [SECURITY.md](SECURITY.md) for the full threat model and sandbox rules.

## License

Apache-2.0 — see [LICENSE](LICENSE).
