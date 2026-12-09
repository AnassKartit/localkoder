# LocalKoder v1.0 — Live MacBook Pro M4 Pro (24 GB) Benchmarks

**Summary:** Empirical benchmarks comparing LocalKoder v1.0 against 7 other coding harnesses (`Pi-Rust`, `Pi`, `Claude Code`, `OpenCode`, `Codex CLI`, `Qwen Code`, `GitHub Copilot CLI`) on a stock 24 GB Apple Silicon Mac — measuring settled RSS/CPU footprint, 16K/32K local coding prefill & wall-clock speed, native Safe GPU Swap (`LLM ↔ FLUX.2`), local realtime voice, and workspace indexing.

**Test Hardware:** Apple MacBook Pro M4 Pro · **24 GiB Unified Memory** (`273 GB/s`, 10P+4E) · **macOS 26.5** · Stock `iogpu.wired_limit_mb=0` (`17.8 GB` default Apple Metal working-set cap) · **$0 Cloud** · **0 kernel panics across 30+ runs**.

- **Public Interactive Showcase (GitHub Pages ready):** [benchmarks/index.html](index.html)
- **Raw Machine-Readable JSON Dataset:** [benchmarks/macbook_m4_pro_24gb.json](macbook_m4_pro_24gb.json)
- **Live 8-Harness Reproduction Script:** [benchmarks/reproduce_footprint_bench.py](reproduce_footprint_bench.py)

---

## 1. Live 8-Harness Footprint & Capability Matrix

![GitHub Ecosystem Proof — First GPU-Aware Native Multi-Modality Coding Harness](../assets/benchmarks/github_ecosystem_proof.png)

### Live 8-Harness Memory, CPU & Startup Footprint (`reproduce_footprint_bench.py`)

Measured live on this MacBook Pro M4 Pro (`6.0s` PTY idle settle, 6 RSS/CPU samples, median of 3 cold `--version` runs via `/usr/bin/time -l`):

| Harness | Cold CLI Boot | Idle RAM (Settled RSS) | Idle CPU | Native GPU Probe | Native Safe GPU Swap | Native Multi-Modal Gen |
|---|---:|---:|---:|:---:|:---:|:---:|
| **`LocalKoder v1.0`** *(Full Web + MCP + Studio Server)* | 48.8 ms (`25.1 MB`) | **39.5 MB** *(3.8–20.5× lighter)* | **0.00%** | **Yes** (`19.2ms` cold / `0.002ms` warm) | **Yes** (`1.6s` ↓ / `11.8s` ↑) | **Yes (6 modalities)** |
| **`Pi-Rust 0.1.23`** *(Minimal Rust CLI)* | **7.9 ms** (`8.8 MB`) | **29.2 MB** | **0.00%** | No | No | No |
| **`Claude Code 2.1.339`** | 13.7 ms (`23.2 MB`) | 150.8 MB (`3.8×`) | 0.03% | No | No | No |
| **`OpenCode 2.0.32`** | 47.8 ms (`93.5 MB`) | 216.8 MB (`5.5×`) | 0.38% | No | No | No |
| **`OpenAI Codex CLI 0.173.0`** | 35.6 ms (`20.0 MB`) | 229.5 MB (`5.8×`) | **0.00%** | No | No | No |
| **`Pi 0.75.5`** *(Node / TypeScript)* | 332.3 ms (`159.1 MB`) | 275.1 MB (`7.0×`) | **0.00%** | No | No | No |
| **`Qwen Code 0.29.7`** *(Node)* | 36.1 ms (`49.5 MB`) | 321.8 MB (`8.1×`) | 0.65% | No | No | No |
| **`GitHub Copilot CLI 1.0.105`** | 48.5 ms (`48.0 MB`) | 811.3 MB (`20.5×`) | 78.48% | No | No | No |

---

## 2. Live 5-Harness MacBook Scorecard (Zero Missing 32K Runs)

![LocalKoder vs Pi, Pi-Rust, Qwen Code & OpenCode Benchmark Scorecard](../assets/benchmarks/harness_multimodal_scorecard.png)

### Live Native GPU-Awareness & Safe Multi-Modal Switching Proof (Same Prompt, Native Tools Only)

All 5 local coding harnesses were given the identical 3-part task on this 24 GB MacBook at `CTX=32768`: *(1) probe exact Metal safe GPU budget (`17.8 GB`) & live wired/swap, (2) rank `#1` Qwen4 quant (`UD-Q2_K_XL`), and (3) safely evict Qwen4, generate a real local FLUX.2 AI PNG (`media/hero.png`), auto-wipe temp cache, reload Qwen4, and build `index.html`.*

- **`LocalKoder v1.0`: `3 / 3 PASS`** (`65.4s` Safe GPU Swap: `1.6s` unload `18.0 → 4.62 GiB` wired → `49.8s` FLUX.2 Klein 4B `768×512` `346 KB` PNG @ `8.1 GB` peak wired → `4.3 GB` auto-wiped → `11.8s` Qwen4 reload → `52.2s` HTML; **0 panics**).
- **`Pi 0.75.5`, `Pi-Rust 0.1.23`, `Qwen Code 0.29.7`, `OpenCode 2.0.32`: `0 / 3 FAIL`** (no native GPU probe, no quant fit ranker, no native Safe GPU Swap; `0` real PNGs produced).

![Unedited 768x512 FLUX.2 Klein 4B PNG generated live via LocalKoder Safe GPU Swap](../assets/benchmarks/live_swap_proof_hero.png)

### Live Local Realtime Voice & Studio Pro Micro-Benchmarks
- **Local Realtime Voice (live `Qwen4-35B-A3B` + local 24 kHz PCM TTS, `$0.00/min`):** `2.13s` LLM + `3.46s` TTS = **`5.58s`** total (`305,664` bytes / `6.37s` speech), **`5.41s`** live `book_table` tool call, **`3.19s`** local SMS reply (`$0.00`).
- **Workspace Indexing on `localkoder` (64 Python modules, 0 cloud):** Hybrid SQLite FTS5 RAG index **`350.6 ms`** / grounded query **`9.5 ms`** (`5` citations), AST System Map **`293.2 ms`** (`64` nodes, `135` edges), Dynamic Tool Pruning **`34.9 ms`** (`30 → 6` tools, **`~3,542` prompt tok/turn saved**).

---

## 3. Qwen4-35B-A3B Quantization & Runtime Showdown (24 GB Mac)

![Qwen4-35B-A3B Quantization & Runtime Showdown on 24 GB M4 Pro](../assets/benchmarks/qwen4_quant_scorecard.png)

---

## 4. Reproduce on Your Own Machine

```bash
git clone https://github.com/AnassKartit/localkoder.git
cd localkoder
pip install -e .
python3 benchmarks/reproduce_footprint_bench.py
```
