---
name: localkoder-models
description: Search, benchmark, download, load, evict, and GPU-safely swap local AI LLMs (Qwen 4, Gemma 4, DeepSeek, Llama) and overflow to Modal/RunPod from Antigravity Desktop, Claude Desktop, Codex App, or Cursor via LocalKoder MCP & MCP App Studio.
---

# LocalKoder Local AI Model & GPU Orchestration

Use the `localmediagen` MCP server (`lk mcp serve`) whenever the user wants to manage, search, download, load, evict, or swap local AI models on this Mac/PC or overflow heavy models to Modal Serverless ($30/mo free credits) / RunPod.

## Core Tools
1. **Interactive Studio Panel (MCP App):** Call `lk_open_model_studio()` in Antigravity Desktop or any SEP-1865 MCP App host to open the live Model & GPU Swap Studio UI.
2. **Inspect GPU & Loaded Models:** Call `lk_gpu_status()` or `lk_models_list()` first to check live Metal wired GB, GPU budget, disk headroom, and already-loaded `/v1` models.
3. **Search & Score Models:** Call `lk_models_search(query="qwen4")` to search HuggingFace GGUFs scored for this machine's exact GPU budget.
4. **Download Safely:** Call `lk_models_download(repo_id=..., quant=...)` (enforces >= 10 GB disk safety floor).
5. **Safe Load / Swap LLM:** Call `lk_models_run(model=..., quant=...)` — automatically evicts any previous local LLM, waits for wired GPU memory to drop, boots `llama-server`, and returns the live OpenAI-compatible `http://127.0.0.1:<port>/v1` URL.
6. **Evict GPU RAM:** Call `lk_evict_gpu()` whenever freeing unified memory for heavy media, games, or renders.
7. **Benchmark & Cloud Overflow:** Call `lk_compute_benchmark()` to verify whether all 5 modalities fit locally, and `lk_remote_deploy(provider="modal"|"runpod", dry_run=true)` if the user's laptop cannot fit the target model locally.
