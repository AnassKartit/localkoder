"""OpenCode-style `provider/model[:quant]` catalog, pre-tested verified models, and live HuggingFace GGUF 4D engine.

Supports:
  - Uniform OpenCode-style addressing:
      local/qwen4-35b-a3b
      local/unsloth/Qwen4-35B-A3B-GGUF:UD-Q2_K_XL
      ollama/qwen3:32b
      modal/unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL
      runpod/unsloth/Qwen4-35B-A3B-GGUF:UD-Q5_K_M
      modal/qwen4-35b-a3b
      openrouter/anthropic/claude-sonnet-4
      openai/gpt-5
      anthropic/claude-sonnet-4
      gemini/gemini-2.5-pro
  - Pre-tested verified models with active/total params, use-case tags, and 4D hardware scoring (Fit/Speed/Quality/Context)
  - Live probing of running local OpenAI-compatible servers (llama.cpp, oMLX, Ollama, LM Studio)
  - Live HuggingFace GGUF repo search + multi-shard quant aggregation + MTP drafter filtering + 4D scoring
  - Optional cached models.dev registry (24h TTL, graceful offline fallback) & optional llmfit CLI interop
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from localcoder.engine.hardware import evaluate_quant_fit, get_hardware_profile

CACHE_DIR = Path.home() / ".localcoder" / "cache"
MODELS_DEV_CACHE = CACHE_DIR / "models_dev.json"
MODELS_DEV_URL = "https://models.dev/api.json"

LOCAL_SCAN_PORTS = (
    (8897, "llama.cpp"),
    (8110, "llama.cpp"),
    (8089, "llama.cpp"),
    (8190, "llama.cpp"),
    (8191, "llama.cpp"),
    (8181, "oMLX"),
    (11434, "ollama"),
    (1234, "lmstudio"),
)

# Session memory of recently searched HF repos so inline autocomplete immediately knows them
_RECENT_HF_REPOS: list[dict[str, Any]] = []

# Pre-tested, benchmark-verified models spanning 8GB Macs up to RunPod 80GB GPUs
PRETESTED_MODELS: list[dict[str, Any]] = [
    {
        "provider": "local",
        "repo_id": "unsloth/Qwen4-35B-A3B-GGUF",
        "model": "unsloth/Qwen4-35B-A3B-GGUF",
        "alias": "qwen4-35b-a3b",
        "recommended_quant": "UD-Q2_K_XL",
        "size_gb": 14.6,
        "disk_gb": 25.8,
        "mmproj_gb": 0.0,
        "total_params_b": 35.0,
        "active_params_b": 3.0,
        "is_moe": True,
        "ctx": 32768,
        "base_quality": 95,
        "use_cases": ["coding", "reasoning", "vision", "moe", "fast"],
        "verified": True,
        "tag": "★ #1 Benchmark Winner · 14.6G active (--fit mmap) · 37.9 tok/s · 4/4 PASS · 85.3/100 eval · 0 panics",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/gemma-4-26B-A4B-it-qat-GGUF",
        "model": "unsloth/gemma-4-26B-A4B-it-qat-GGUF",
        "alias": "gemma-4-26b-a4b",
        "recommended_quant": "UD-Q4_K_XL",
        "size_gb": 13.3,
        "mmproj_gb": 1.11,
        "total_params_b": 25.2,
        "active_params_b": 3.8,
        "is_moe": True,
        "ctx": 32768,
        "base_quality": 86,
        "use_cases": ["coding", "vision", "reasoning", "moe", "fast", "gemma"],
        "verified": True,
        "tag": "Gemma 4 26B-A4B Official QAT 4-bit · 100% RAM · 256K ctx · MMLU-Pro 82.6%",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/medgemma-2-26B-A4B-it-GGUF",
        "model": "unsloth/medgemma-2-26B-A4B-it-GGUF",
        "alias": "medgemma-2-26b-a4b",
        "recommended_quant": "UD-Q4_K_XL",
        "size_gb": 15.8,
        "mmproj_gb": 1.11,
        "total_params_b": 26.0,
        "active_params_b": 4.0,
        "is_moe": True,
        "ctx": 32768,
        "base_quality": 90,
        "use_cases": ["medical", "vision", "reasoning", "moe", "gemma"],
        "verified": True,
        "tag": "MedGemma 2 26B MoE Q4_K_XL · radiology/derm/scanner + audio + FHIR tools (research)",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/medgemma-2-E4B-it-GGUF",
        "model": "unsloth/medgemma-2-E4B-it-GGUF",
        "alias": "medgemma-2-e4b",
        "recommended_quant": "UD-Q8_K_XL",
        "size_gb": 8.1,
        "mmproj_gb": 0.6,
        "total_params_b": 4.5,
        "active_params_b": 4.5,
        "is_moe": False,
        "ctx": 32768,
        "base_quality": 80,
        "use_cases": ["medical", "vision", "fast", "gemma"],
        "verified": True,
        "tag": "MedGemma 2 E4B Q8_K_XL · offline edge medical scanner + audio + tools (fits 16GB)",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/gemma-4-12B-it-qat-GGUF",
        "model": "unsloth/gemma-4-12B-it-qat-GGUF",
        "alias": "gemma-4-12b",
        "recommended_quant": "UD-Q4_K_XL",
        "size_gb": 6.3,
        "mmproj_gb": 0.16,
        "total_params_b": 12.0,
        "active_params_b": 12.0,
        "is_moe": False,
        "ctx": 32768,
        "base_quality": 81,
        "use_cases": ["coding", "vision", "fast", "gemma"],
        "verified": True,
        "tag": "Gemma 4 12B Official QAT 4-bit · Text+Image+Native Audio · leaves ~16GB RAM free",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/gemma-4-31B-it-GGUF",
        "model": "unsloth/gemma-4-31B-it-GGUF",
        "alias": "gemma-4-31b",
        "recommended_quant": "UD-Q3_K_XL",
        "size_gb": 15.2,
        "mmproj_gb": 0.7,
        "total_params_b": 31.0,
        "active_params_b": 31.0,
        "is_moe": False,
        "ctx": 32768,
        "base_quality": 87,
        "use_cases": ["coding", "reasoning", "vision", "gemma"],
        "verified": True,
        "tag": "Gemma 4 31B Dense · flagship multimodal reasoning · 24GB Mac / Modal Q5",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/gemma-4-E2B-it-GGUF",
        "model": "unsloth/gemma-4-E2B-it-GGUF",
        "alias": "gemma-4-e2b",
        "recommended_quant": "Q8_0",
        "size_gb": 2.9,
        "mmproj_gb": 0.4,
        "total_params_b": 2.5,
        "active_params_b": 2.5,
        "is_moe": False,
        "ctx": 32768,
        "base_quality": 66,
        "use_cases": ["fast", "vision", "gemma"],
        "verified": True,
        "tag": "Gemma 4 E2B · tiny text + vision + native audio · runs on any 8GB Mac",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/gemma-3-12b-it-GGUF",
        "model": "unsloth/gemma-3-12b-it-GGUF",
        "alias": "gemma-3-12b",
        "recommended_quant": "Q4_K_M",
        "size_gb": 7.3,
        "mmproj_gb": 0.8,
        "total_params_b": 12.0,
        "active_params_b": 12.0,
        "is_moe": False,
        "ctx": 32768,
        "base_quality": 74,
        "use_cases": ["vision", "gemma"],
        "verified": True,
        "tag": "Gemma 3 12B · proven multimodal vision · fits 16GB Mac",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/gemma-3-4b-it-GGUF",
        "model": "unsloth/gemma-3-4b-it-GGUF",
        "alias": "gemma-3-4b",
        "recommended_quant": "Q8_0",
        "size_gb": 4.1,
        "mmproj_gb": 0.8,
        "total_params_b": 4.0,
        "active_params_b": 4.0,
        "is_moe": False,
        "ctx": 32768,
        "base_quality": 65,
        "use_cases": ["fast", "vision", "gemma"],
        "verified": True,
        "tag": "Gemma 3 4B · compact multimodal vision · fits 8GB Mac",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/GLM-4.7-Flash-GGUF",
        "model": "unsloth/GLM-4.7-Flash-GGUF",
        "alias": "glm-4.7-flash",
        "recommended_quant": "UD-Q4_K_XL",
        "size_gb": 16.3,
        "mmproj_gb": 0.0,
        "total_params_b": 30.0,
        "active_params_b": 3.0,
        "is_moe": True,
        "ctx": 32768,
        "base_quality": 85,
        "use_cases": ["coding", "fast", "moe"],
        "verified": True,
        "tag": "GLM-4.7-Flash 30B/3B MoE · Q4_K_XL (or IQ4_XS 15.2G pure RAM) · SWE-Bench ~59%",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/GLM-4.6V-Flash-GGUF",
        "model": "unsloth/GLM-4.6V-Flash-GGUF",
        "alias": "glm-4.6v-flash",
        "recommended_quant": "Q8_0",
        "size_gb": 9.3,
        "mmproj_gb": 1.66,
        "total_params_b": 9.0,
        "active_params_b": 9.0,
        "is_moe": False,
        "ctx": 32768,
        "base_quality": 78,
        "use_cases": ["vision", "fast"],
        "verified": True,
        "tag": "GLM-4.6V-Flash 9B VLM · Q8_0 (or UD-Q4_K_XL 5.8G) · sharp OCR/GUI vision",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF",
        "model": "unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF",
        "alias": "deepseek-r1-8b",
        "recommended_quant": "UD-Q8_K_XL",
        "size_gb": 10.1,
        "mmproj_gb": 0.0,
        "total_params_b": 8.0,
        "active_params_b": 8.0,
        "is_moe": False,
        "ctx": 32768,
        "base_quality": 77,
        "use_cases": ["reasoning", "fast", "coding"],
        "verified": True,
        "tag": "DeepSeek-R1-0528-Qwen3-8B · Q8_K_XL (or Q4_K_M 4.7G) · fast local reasoning",
    },
    {
        "provider": "local",
        "repo_id": "mlx-community/Kimi-VL-A3B-Thinking-4bit",
        "model": "mlx-community/Kimi-VL-A3B-Thinking-4bit",
        "alias": "kimi-vl-a3b",
        "recommended_quant": "MLX-4bit",
        "size_gb": 9.8,
        "mmproj_gb": 0.0,
        "total_params_b": 16.0,
        "active_params_b": 3.0,
        "is_moe": True,
        "ctx": 32768,
        "base_quality": 77,
        "use_cases": ["vision", "reasoning", "moe", "fast"],
        "verified": True,
        "tag": "Kimi-VL-A3B-Thinking 16B/3B MoE VLM · MLX 4-bit (9.8G)",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/Qwen3.8-27B-GGUF",
        "model": "unsloth/Qwen3.8-27B-GGUF",
        "alias": "qwen3.8-27b",
        "recommended_quant": "UD-Q3_K_XL",
        "size_gb": 13.4,
        "mmproj_gb": 0.7,
        "total_params_b": 27.0,
        "active_params_b": 27.0,
        "is_moe": False,
        "ctx": 16384,
        "base_quality": 82,
        "use_cases": ["coding", "vision", "reasoning"],
        "verified": True,
        "tag": "Dense 27B · strong vision + coding",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF",
        "model": "unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF",
        "alias": "devstral-small-2-24b",
        "recommended_quant": "UD-Q4_K_XL",
        "size_gb": 13.5,
        "mmproj_gb": 0.82,
        "total_params_b": 24.0,
        "active_params_b": 24.0,
        "is_moe": False,
        "ctx": 32768,
        "base_quality": 86,
        "use_cases": ["coding", "vision", "mistral"],
        "verified": True,
        "tag": "Devstral Small 2 24B · SWE-Bench ~68% agentic coder + vision · 256K · fits 24GB",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/Ministral-3-14B-Reasoning-2512-GGUF",
        "model": "unsloth/Ministral-3-14B-Reasoning-2512-GGUF",
        "alias": "ministral-3-14b-reasoning",
        "recommended_quant": "UD-Q4_K_XL",
        "size_gb": 7.8,
        "mmproj_gb": 0.82,
        "total_params_b": 14.0,
        "active_params_b": 14.0,
        "is_moe": False,
        "ctx": 32768,
        "base_quality": 80,
        "use_cases": ["reasoning", "coding", "vision", "fast", "mistral"],
        "verified": True,
        "tag": "Ministral 3 14B Reasoning · 256K vision + coding + CoT · Q8_0 (13.4G) also fits 24GB",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/Ministral-3-14B-Instruct-2512-GGUF",
        "model": "unsloth/Ministral-3-14B-Instruct-2512-GGUF",
        "alias": "ministral-3-14b",
        "recommended_quant": "UD-Q4_K_XL",
        "size_gb": 7.8,
        "mmproj_gb": 0.82,
        "total_params_b": 14.0,
        "active_params_b": 14.0,
        "is_moe": False,
        "ctx": 32768,
        "base_quality": 78,
        "use_cases": ["coding", "vision", "fast", "mistral"],
        "verified": True,
        "tag": "Ministral 3 14B Instruct · 256K vision + multilingual + fast coding · fits 16GB/24GB",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/Ministral-3-8B-Instruct-2512-GGUF",
        "model": "unsloth/Ministral-3-8B-Instruct-2512-GGUF",
        "alias": "ministral-3-8b",
        "recommended_quant": "UD-Q4_K_XL",
        "size_gb": 4.9,
        "mmproj_gb": 0.80,
        "total_params_b": 8.0,
        "active_params_b": 8.0,
        "is_moe": False,
        "ctx": 32768,
        "base_quality": 73,
        "use_cases": ["fast", "vision", "coding", "mistral"],
        "verified": True,
        "tag": "Ministral 3 8B Instruct · ultra-fast 256K vision + chat · fits 8GB/16GB Mac",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/Magistral-Small-2509-GGUF",
        "model": "unsloth/Magistral-Small-2509-GGUF",
        "alias": "magistral-small-2509",
        "recommended_quant": "UD-Q4_K_XL",
        "size_gb": 13.5,
        "mmproj_gb": 0.82,
        "total_params_b": 24.0,
        "active_params_b": 24.0,
        "is_moe": False,
        "ctx": 32768,
        "base_quality": 82,
        "use_cases": ["reasoning", "coding", "vision", "mistral"],
        "verified": True,
        "tag": "Magistral Small 24B · Mistral CoT reasoning + vision · fits 24GB Mac",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF",
        "model": "unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF",
        "alias": "mistral-small-3.2-24b",
        "recommended_quant": "UD-Q4_K_XL",
        "size_gb": 13.6,
        "mmproj_gb": 0.82,
        "total_params_b": 24.0,
        "active_params_b": 24.0,
        "is_moe": False,
        "ctx": 32768,
        "base_quality": 81,
        "use_cases": ["coding", "vision", "mistral"],
        "verified": True,
        "tag": "Mistral Small 3.2 24B · tool calling + vision + general coding · fits 24GB Mac",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/gpt-oss-20b-GGUF",
        "model": "unsloth/gpt-oss-20b-GGUF",
        "alias": "gpt-oss-20b",
        "recommended_quant": "MXFP4",
        "size_gb": 12.8,
        "mmproj_gb": 0.0,
        "total_params_b": 20.0,
        "active_params_b": 3.6,
        "is_moe": True,
        "ctx": 32768,
        "base_quality": 79,
        "use_cases": ["coding", "reasoning", "moe", "fast"],
        "verified": True,
        "tag": "MoE 20B/3.6B · OpenAI open-weights · fits 24GB",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/Qwen2.5-Coder-14B-Instruct-GGUF",
        "model": "unsloth/Qwen2.5-Coder-14B-Instruct-GGUF",
        "alias": "qwen2.5-coder-14b",
        "recommended_quant": "Q4_K_M",
        "size_gb": 9.0,
        "mmproj_gb": 0.0,
        "total_params_b": 14.0,
        "active_params_b": 14.0,
        "is_moe": False,
        "ctx": 32768,
        "base_quality": 76,
        "use_cases": ["coding"],
        "verified": True,
        "tag": "Dense 14B · reliable code editing · fits 16GB Mac",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/DeepSeek-R1-Distill-Qwen-14B-GGUF",
        "model": "unsloth/DeepSeek-R1-Distill-Qwen-14B-GGUF",
        "alias": "deepseek-r1-14b",
        "recommended_quant": "Q4_K_M",
        "size_gb": 9.0,
        "mmproj_gb": 0.0,
        "total_params_b": 14.0,
        "active_params_b": 14.0,
        "is_moe": False,
        "ctx": 32768,
        "base_quality": 75,
        "use_cases": ["reasoning", "coding"],
        "verified": True,
        "tag": "Dense 14B · chain-of-thought reasoning · fits 16GB",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/Qwen3.5-9B-GGUF",
        "model": "unsloth/Qwen3.5-9B-GGUF",
        "alias": "qwen3.5-9b",
        "recommended_quant": "UD-Q4_K_XL",
        "size_gb": 6.1,
        "mmproj_gb": 0.5,
        "total_params_b": 9.0,
        "active_params_b": 9.0,
        "is_moe": False,
        "ctx": 32768,
        "base_quality": 73,
        "use_cases": ["coding", "vision", "fast"],
        "verified": True,
        "tag": "Dense 9B · sweet spot for 16GB Macs · vision",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/Qwen2.5-Coder-7B-Instruct-GGUF",
        "model": "unsloth/Qwen2.5-Coder-7B-Instruct-GGUF",
        "alias": "qwen2.5-coder-7b",
        "recommended_quant": "Q6_K",
        "size_gb": 6.3,
        "mmproj_gb": 0.0,
        "total_params_b": 7.0,
        "active_params_b": 7.0,
        "is_moe": False,
        "ctx": 32768,
        "base_quality": 72,
        "use_cases": ["coding", "fast"],
        "verified": True,
        "tag": "Dense 7B Q6_K · fast & crisp · fits 8GB/16GB",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/gemma-4-E4B-it-GGUF",
        "model": "unsloth/gemma-4-E4B-it-GGUF",
        "alias": "gemma-4-e4b",
        "recommended_quant": "Q4_K_M",
        "size_gb": 4.9,
        "mmproj_gb": 0.4,
        "total_params_b": 4.5,
        "active_params_b": 4.5,
        "is_moe": False,
        "ctx": 16384,
        "base_quality": 64,
        "use_cases": ["fast", "vision", "gemma"],
        "verified": True,
        "tag": "Gemma 4 E4B · text + vision + native audio · fits 8GB/16GB Mac",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/Qwen3.5-4B-GGUF",
        "model": "unsloth/Qwen3.5-4B-GGUF",
        "alias": "qwen3.5-4b",
        "recommended_quant": "Q4_K_M",
        "size_gb": 2.8,
        "mmproj_gb": 0.0,
        "total_params_b": 4.0,
        "active_params_b": 4.0,
        "is_moe": False,
        "ctx": 32768,
        "base_quality": 62,
        "use_cases": ["fast", "coding"],
        "verified": True,
        "tag": "Tiny 4B · blazing tool-calling · fits any laptop",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/Qwen3-Coder-Next-GGUF",
        "model": "unsloth/Qwen3-Coder-Next-GGUF",
        "alias": "qwen3-coder-next",
        "recommended_quant": "UD-IQ3_XXS",
        "size_gb": 38.0,
        "mmproj_gb": 0.0,
        "total_params_b": 80.0,
        "active_params_b": 3.0,
        "is_moe": True,
        "ctx": 65536,
        "base_quality": 92,
        "use_cases": ["coding", "moe"],
        "verified": True,
        "tag": "MoE 80B/3B · SWE-Bench 70.6% · 48GB Mac / RunPod L40S",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/Mistral-Small-4-119B-2603-GGUF",
        "model": "unsloth/Mistral-Small-4-119B-2603-GGUF",
        "alias": "mistral-small-4-119b",
        "recommended_quant": "UD-Q2_K_XL",
        "size_gb": 37.4,
        "mmproj_gb": 0.80,
        "total_params_b": 119.0,
        "active_params_b": 6.0,
        "is_moe": True,
        "ctx": 65536,
        "base_quality": 93,
        "use_cases": ["coding", "reasoning", "vision", "moe", "mistral"],
        "verified": True,
        "tag": "Mistral Small 4 119B MoE · unified reasoning+coding+vision · 48GB Mac / RunPod L40S",
    },
    {
        "provider": "local",
        "repo_id": "unsloth/Qwen4-122B-A10B-GGUF",
        "model": "unsloth/Qwen4-122B-A10B-GGUF",
        "alias": "qwen4-122b-a10b",
        "recommended_quant": "UD-Q4_K_XL",
        "size_gb": 68.0,
        "mmproj_gb": 0.0,
        "total_params_b": 122.0,
        "active_params_b": 10.0,
        "is_moe": True,
        "ctx": 65536,
        "base_quality": 96,
        "use_cases": ["coding", "reasoning", "moe"],
        "verified": True,
        "tag": "MoE 122B/10B · flagship · RunPod A100/H100 80GB",
    },
]

# Backwards-compatible alias
CURATED_LOCAL_REPOS = PRETESTED_MODELS

PROVIDER_LIST = [
    ("local", "Local llama.cpp / MLX / GGUF on this machine"),
    ("ollama", "Local Ollama server (127.0.0.1:11434)"),
    ("lmstudio", "Local LM Studio server (127.0.0.1:1234)"),
    ("huggingface", "Online HuggingFace GGUF repo search & quant fit"),
    ("modal", "Modal Serverless ($30/mo free credits · zero idle)"),
    ("runpod", "RunPod On-Demand GPU (auto-reaper budget cap)"),
    ("modal", "Modal Serverless per-second GPU endpoint"),
    ("openrouter", "OpenRouter Cloud API (Claude / Gemini / GPT / Qwen)"),
    ("openai", "OpenAI Cloud API"),
    ("anthropic", "Anthropic Claude Cloud API"),
    ("gemini", "Google Gemini Cloud API"),
]

CLOUD_PROVIDER_DEFAULTS = {
    "openrouter": {
        "api_base": "https://openrouter.ai/api/v1",
        "env_key": "OPENROUTER_API_KEY",
        "models": [
            ("anthropic/claude-sonnet-4", 200000, "Claude Sonnet 4 via OpenRouter", ["coding", "reasoning"]),
            ("google/gemini-2.5-pro", 1000000, "Gemini 2.5 Pro via OpenRouter", ["coding", "reasoning", "vision"]),
            ("openai/gpt-5", 400000, "GPT-5 via OpenRouter", ["coding", "reasoning"]),
            ("qwen/qwen3-coder", 262144, "Qwen3 Coder via OpenRouter", ["coding", "fast"]),
        ],
    },
    "openai": {
        "api_base": "https://api.openai.com/v1",
        "env_key": "OPENAI_API_KEY",
        "models": [
            ("gpt-5", 400000, "OpenAI GPT-5", ["coding", "reasoning"]),
            ("gpt-4.1", 1000000, "OpenAI GPT-4.1", ["coding"]),
            ("o4-mini", 200000, "OpenAI o4-mini", ["reasoning", "fast"]),
        ],
    },
    "anthropic": {
        "api_base": "https://api.anthropic.com/v1",
        "env_key": "ANTHROPIC_API_KEY",
        "models": [
            ("claude-sonnet-4-20250514", 200000, "Anthropic Claude Sonnet 4", ["coding", "reasoning"]),
            ("claude-opus-4-20250514", 200000, "Anthropic Claude Opus 4", ["coding", "reasoning"]),
        ],
    },
    "gemini": {
        "api_base": "https://generativelanguage.googleapis.com/v1beta/openai",
        "env_key": "GEMINI_API_KEY",
        "models": [
            ("gemini-2.5-pro", 1000000, "Google Gemini 2.5 Pro", ["coding", "reasoning", "vision"]),
            ("gemini-2.5-flash", 1000000, "Google Gemini 2.5 Flash", ["fast", "vision"]),
        ],
    },
    "mistral": {
        "api_base": "https://api.mistral.ai/v1",
        "env_key": "MISTRAL_API_KEY",
        "models": [
            ("devstral-medium-latest", 256000, "Mistral Devstral Medium (SWE coding)", ["coding", "mistral"]),
            ("mistral-large-latest", 128000, "Mistral Large Flagship", ["coding", "reasoning", "mistral"]),
            ("codestral-latest", 256000, "Mistral Codestral Fast Coding", ["coding", "fast", "mistral"]),
        ],
    },
    "groq": {
        "api_base": "https://api.groq.com/openai/v1",
        "env_key": "GROQ_API_KEY",
        "models": [
            ("llama-3.3-70b-versatile", 128000, "Groq Llama 3.3 70B (~300 tok/s)", ["coding", "fast"]),
            ("qwen/qwen3-32b", 128000, "Groq Qwen3 32B Ultra-Fast", ["coding", "reasoning", "fast"]),
        ],
    },
    "deepseek": {
        "api_base": "https://api.deepseek.com/v1",
        "env_key": "DEEPSEEK_API_KEY",
        "models": [
            ("deepseek-chat", 128000, "DeepSeek V3 Chat & Code", ["coding", "fast"]),
            ("deepseek-reasoner", 128000, "DeepSeek R1 Reasoner", ["coding", "reasoning"]),
        ],
    },
    "xai": {
        "api_base": "https://api.x.ai/v1",
        "env_key": "XAI_API_KEY",
        "models": [
            ("grok-3", 131072, "xAI Grok 3", ["coding", "reasoning"]),
            ("grok-3-mini", 131072, "xAI Grok 3 Mini Fast", ["fast", "reasoning"]),
        ],
    },
    "fireworks": {
        "api_base": "https://api.fireworks.ai/inference/v1",
        "env_key": "FIREWORKS_API_KEY",
        "models": [
            ("accounts/fireworks/models/deepseek-v3", 128000, "Fireworks DeepSeek V3", ["coding", "fast"]),
        ],
    },
    "together": {
        "api_base": "https://api.together.xyz/v1",
        "env_key": "TOGETHER_API_KEY",
        "models": [
            ("Qwen/Qwen2.5-Coder-32B-Instruct", 128000, "Together Qwen Coder 32B", ["coding"]),
        ],
    },
}

QUANT_QUALITY = {
    "F16": 100, "BF16": 100,
    "Q8_0": 95, "Q8_K_XL": 95, "UD-Q8_K_XL": 96,
    "Q6_K": 90, "Q6_K_XL": 91, "UD-Q6_K_XL": 92,
    "Q5_K_M": 85, "Q5_K_XL": 86, "UD-Q5_K_XL": 87, "Q5_K_S": 83,
    "Q4_K_XL": 80, "UD-Q4_K_XL": 82, "Q4_K_M": 78, "Q4_K_S": 76, "Q4_0": 74, "Q4_1": 74,
    "IQ4_NL": 73, "IQ4_XS": 72, "UD-IQ4_XS": 74, "MXFP4": 74,
    "Q3_K_XL": 65, "UD-Q3_K_XL": 68, "Q3_K_M": 63, "Q3_K_L": 62, "Q3_K_S": 60,
    "IQ3_M": 58, "IQ3_S": 57, "IQ3_XS": 56, "IQ3_XXS": 55, "UD-IQ3_XXS": 61,
    "Q2_K_XL": 48, "UD-Q2_K_XL": 54, "Q2_K_L": 43, "Q2_K": 40, "Q2_K_S": 38,
    "IQ2_M": 35, "IQ2_XS": 30, "UD-IQ2_XXS": 34, "IQ2_S": 28, "IQ2_XXS": 25,
    "IQ1_M": 15, "IQ1_S": 10, "Q1_0": 5,
}

QUALITY_LABELS = [
    (90, 100, "excellent", "green"),
    (75, 89, "great", "green"),
    (60, 74, "good", "yellow"),
    (45, 59, "fair", "yellow"),
    (20, 44, "low", "red"),
    (0, 19, "tiny", "red"),
]

_QUANT_RE = re.compile(
    r"(UD-)?(BF16|F16|MXFP4|IQ\d+_[A-Z0-9]+|Q\d+_[A-Z0-9_]+?)(?=(?:-\d{5}-of-\d{5})?\.gguf$)",
    re.IGNORECASE,
)


@dataclass
class ModelSpec:
    provider: str  # local | ollama | runpod | modal | openrouter | openai | anthropic | gemini | huggingface
    model: str
    quant: str | None = None
    api_base: str | None = None
    ctx: int = 32768

    @property
    def display_id(self) -> str:
        q = f":{self.quant}" if self.quant else ""
        return f"{self.provider}/{self.model}{q}"


KNOWN_PROVIDERS = {
    "local", "ollama", "runpod", "modal", "huggingface", "hf",
    "openrouter", "openai", "anthropic", "gemini", "llamacpp", "omlx", "lmstudio",
}


def parse_params_from_repo(repo_id: str) -> tuple[float | None, float | None, bool]:
    """Infer (total_params_b, active_params_b, is_moe) from HuggingFace repo name."""
    s = repo_id or ""
    m_tot = re.search(r"(?:^|[-_/])(\d+(?:\.\d+)?)b(?:[-_/.]|$)", s, re.IGNORECASE)
    m_act = re.search(r"(?:^|[-_/])a(\d+(?:\.\d+)?)b(?:[-_/.]|$)", s, re.IGNORECASE)
    total_b = float(m_tot.group(1)) if m_tot else None
    active_b = float(m_act.group(1)) if m_act else None
    is_moe = bool(active_b is not None or re.search(r"(?:^|[-_/])moe(?:[-_/.]|$)", s, re.IGNORECASE))
    # Also check pre-tested catalog override
    for pm in PRETESTED_MODELS:
        if pm["repo_id"].lower() == s.lower():
            return pm.get("total_params_b", total_b), pm.get("active_params_b", active_b), bool(pm.get("is_moe", is_moe))
    return total_b, active_b, is_moe


def parse_model_spec(raw: str, default_provider: str = "local") -> ModelSpec:
    """Parse OpenCode-style `provider/model[:quant]` strings cleanly."""
    s = (raw or "").strip()
    if not s:
        return ModelSpec(provider=default_provider, model="qwen4-35b-a3b")

    provider = default_provider
    rest = s
    if "/" in s:
        head, tail = s.split("/", 1)
        if head.lower() in KNOWN_PROVIDERS:
            provider = "huggingface" if head.lower() == "hf" else head.lower()
            rest = tail
        elif provider == "local" and ":" in s and not s.startswith("http"):
            rest = s

    quant = None
    if ":" in rest and provider in ("local", "runpod", "modal", "huggingface"):
        m_part, q_part = rest.rsplit(":", 1)
        if m_part and q_part:
            rest, quant = m_part, q_part

    api_base = None
    if provider in CLOUD_PROVIDER_DEFAULTS:
        api_base = CLOUD_PROVIDER_DEFAULTS[provider]["api_base"]
    elif provider == "ollama":
        api_base = "http://127.0.0.1:11434/v1"
    elif provider == "lmstudio":
        api_base = "http://127.0.0.1:1234/v1"

    return ModelSpec(provider=provider, model=rest, quant=quant, api_base=api_base)


# Measured Apple Silicon 24 GB M4 Pro benchmark calibration (30+ runs, 0 panics, stock Metal wired limits)
BENCHMARK_VERIFIED_QUANTS: dict[tuple[str, str], dict[str, Any]] = {
    ("unsloth/qwen4-35b-a3b-gguf", "UD-Q2_K_XL"): {
        "active_gb": 14.59,
        "mmproj_metal_gb": 0.0,  # --no-mmproj-offload keeps 858MB vision projector in pageable CPU RAM
        "tps_at_273gbps": 37.9,
        "quality": 95,
        "benchmark_rank": 1,
        "badge": "★ BENCHMARK #1",
        "badge_style": "green",
        "note": "★ #1 Benchmark Winner (24 GB M4 Pro): 14.6G active (--fit mmap) · 37.9 tok/s · 4/4 PASS · 85.3/100 eval · 0 panics",
    },
    ("unsloth/qwen4-35b-a3b-gguf", "UD-IQ3_XXS"): {
        "active_gb": 15.57,
        "mmproj_metal_gb": 0.0,
        "tps_at_273gbps": 27.8,
        "quality": 91,
        "benchmark_rank": 2,
        "badge": "✓ BENCHMARK 4/4",
        "badge_style": "cyan",
        "note": "Verified 24 GB (4/4 PASS): 15.6G active (--fit mmap) · 27.8 tok/s · 0 panics",
    },
    ("unsloth/qwen4-35b-a3b-gguf", "UD-Q3_K_XL"): {
        "active_gb": 17.57,
        "mmproj_metal_gb": 0.0,
        "tps_at_273gbps": 22.8,
        "quality": 82,
        "benchmark_rank": 3,
        "badge": "◐ TIGHT (3/4)",
        "badge_style": "yellow",
        "note": "Tight on 24 GB (17.6G active · 22.8 tok/s · 3/4 eval); comfortable on 32 GB+ or Modal/RunPod",
    },
}


def get_benchmark_override(repo_id: str, quant: str, *, total_ram_gb: float = 24.0, bw_gbps: float = 273.0) -> dict[str, Any] | None:
    """Return measured active-RAM / speed / quality benchmark override for verified MoE quants."""
    key = (str(repo_id or "").strip().lower(), str(quant or "").strip().upper())
    bm = BENCHMARK_VERIFIED_QUANTS.get(key)
    if not bm:
        return None
    # On 48GB+ machines higher quants fit completely without mmap, so keep #1 rank boost scoped to <=36GB unified RAM
    rank = int(bm["benchmark_rank"]) if total_ram_gb <= 36.0 else 99
    scaled_tps = round(max(8.0, min(95.0, float(bm["tps_at_273gbps"]) * (float(bw_gbps or 273.0) / 273.0))), 1)
    return {
        **bm,
        "benchmark_rank": rank,
        "est_tps": scaled_tps,
    }


def get_quant_quality(quant_name: str) -> int:
    if not quant_name:
        return 50
    q = quant_name.upper()
    if q in QUANT_QUALITY:
        return QUANT_QUALITY[q]
    stripped = q[3:] if q.startswith("UD-") else q
    if stripped in QUANT_QUALITY:
        return min(100, QUANT_QUALITY[stripped] + (3 if q.startswith("UD-") else 0))
    m = re.match(r"^(?:UD-)?(I?Q)(\d+)", q)
    if m:
        bits = int(m.group(2))
        return min(98, max(5, bits * 11))
    return 50


def get_quality_label(score: int) -> tuple[str, str]:
    for lo, hi, lbl, col in QUALITY_LABELS:
        if lo <= score <= hi:
            return lbl, col
    return "unknown", "dim"


def discover_live_local_models(timeout: float = 0.6) -> list[dict[str, Any]]:
    """Probe common local inference ports quickly (<1s total)."""
    found: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for port, engine in LOCAL_SCAN_PORTS:
        base = f"http://127.0.0.1:{port}"
        try:
            with urllib.request.urlopen(f"{base}/v1/models", timeout=timeout) as r:
                data = json.loads(r.read().decode("utf-8", errors="replace"))
        except Exception:
            continue
        n_ctx = 0
        for ep in (f"{base}/props", f"{base}/slots"):
            try:
                with urllib.request.urlopen(ep, timeout=timeout) as r:
                    pd = json.loads(r.read().decode("utf-8", errors="replace"))
                if isinstance(pd, dict):
                    n_ctx = int((pd.get("default_generation_settings") or {}).get("n_ctx") or pd.get("n_ctx") or 0)
                elif isinstance(pd, list) and pd and isinstance(pd[0], dict):
                    n_ctx = int(pd[0].get("n_ctx") or 0)
                if n_ctx > 0:
                    break
            except Exception:
                pass
        for item in (data.get("data") or []):
            mid = item.get("id") if isinstance(item, dict) else None
            if not mid or (port, mid) in seen:
                continue
            seen.add((port, mid))
            found.append({
                "provider": "ollama" if engine == "ollama" else ("lmstudio" if engine == "lmstudio" else "local"),
                "engine": engine,
                "model": mid,
                "display": f"{'ollama' if engine == 'ollama' else ('lmstudio' if engine == 'lmstudio' else 'local')}/{mid}",
                "api_base": f"{base}/v1",
                "port": port,
                "ctx": n_ctx or 16384,
                "live": True,
                "verdict": "live",
                "note": f"LIVE on :{port} ({engine}, {(n_ctx or 16384)//1024}K ctx)",
            })
    return found


def fetch_hf_trending_models(
    sort: str = "trending",
    modality: str = "llm",
    limit: int = 18,
    timeout: float = 8.0,
) -> list[dict[str, Any]]:
    """Fetch live HuggingFace Trending / Most Liked / Most Downloaded models with scorecard stats."""
    mod = (modality or "llm").lower().strip()
    sort_map = {"trending": "trendingScore", "likes": "likes", "downloads": "downloads", "recent": "lastModified"}
    hf_sort = sort_map.get((sort or "trending").lower(), "trendingScore")
    filt_map = {"llm": "gguf", "image": "text-to-image", "video": "text-to-video", "voice": "text-to-speech", "audio": "text-to-speech"}
    filt = filt_map.get(mod, "gguf")
    url = f"https://huggingface.co/api/models?filter={urllib.parse.quote(filt)}&sort={hf_sort}&direction=-1&limit={int(limit)}"
    req = urllib.request.Request(url, headers={"User-Agent": "localkoder/0.5"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            items = json.loads(r.read().decode("utf-8", errors="replace"))
    except Exception as e:
        return [{"error": str(e)}]

    out: list[dict[str, Any]] = []
    for it in items if isinstance(items, list) else []:
        rid = it.get("id") or it.get("modelId")
        if not rid:
            continue
        tot_b, act_b, is_moe = parse_params_from_repo(rid)
        out.append({
            "repo_id": rid,
            "modality": mod,
            "downloads": int(it.get("downloads") or 0),
            "likes": int(it.get("likes") or 0),
            "trending_score": round(float(it.get("trendingScore") or 0.0), 1),
            "tags": list(it.get("tags") or [])[:6],
            "total_params_b": tot_b,
            "active_params_b": act_b,
            "is_moe": is_moe,
        })
    return out


def search_hf_gguf(query: str, limit: int = 12, timeout: float = 6.0, sort: str = "downloads") -> list[dict[str, Any]]:
    """Search HuggingFace Hub for GGUF repos (supports pasted HF URLs, exact org/repo, and trending/likes/downloads sort)."""
    q_raw = (query or "").strip()
    if not q_raw:
        return fetch_hf_trending_models(sort=sort, modality="llm", limit=limit, timeout=timeout)
    m_url = re.match(r"^https?://huggingface\.co/([^/\s]+/[^/\s?#]+)", q_raw)
    if m_url:
        q_raw = m_url.group(1)
    sort_map = {"trending": "trendingScore", "likes": "likes", "downloads": "downloads"}
    hf_sort = sort_map.get((sort or "downloads").lower(), "downloads")
    q = urllib.parse.quote(q_raw)
    url = f"https://huggingface.co/api/models?search={q}&filter=gguf&sort={hf_sort}&direction=-1&limit={limit}"
    req = urllib.request.Request(url, headers={"User-Agent": "localkoder/0.5"})
    items: list[dict[str, Any]] = []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            items = json.loads(r.read().decode("utf-8", errors="replace"))
    except Exception as e:
        if "/" not in q_raw:
            return [{"error": str(e)}]

    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    # Direct exact org/repo lookup so pasted repos like AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF always appear #1!
    if "/" in q_raw and " " not in q_raw:
        try:
            dreq = urllib.request.Request(f"https://huggingface.co/api/models/{q_raw}", headers={"User-Agent": "localkoder/0.5"})
            with urllib.request.urlopen(dreq, timeout=timeout) as dr:
                it = json.loads(dr.read().decode("utf-8", errors="replace"))
                rid = it.get("id") or q_raw
                tot_b, act_b, is_moe = parse_params_from_repo(rid)
                out.append({
                    "repo_id": rid,
                    "downloads": int(it.get("downloads") or 0),
                    "likes": int(it.get("likes") or 0),
                    "trending_score": round(float(it.get("trendingScore") or 0.0), 1),
                    "tags": list(it.get("tags") or [])[:6],
                    "total_params_b": tot_b,
                    "active_params_b": act_b,
                    "is_moe": is_moe,
                })
                seen_ids.add(rid.lower())
        except Exception:
            pass

    for it in items if isinstance(items, list) else []:
        rid = it.get("id") or it.get("modelId")
        if not rid or rid.lower() in seen_ids:
            continue
        seen_ids.add(rid.lower())
        tot_b, act_b, is_moe = parse_params_from_repo(rid)
        out.append({
            "repo_id": rid,
            "downloads": int(it.get("downloads") or 0),
            "likes": int(it.get("likes") or 0),
            "trending_score": round(float(it.get("trendingScore") or 0.0), 1),
            "tags": list(it.get("tags") or [])[:6],
            "total_params_b": tot_b,
            "active_params_b": act_b,
            "is_moe": is_moe,
        })
    # Remember top results for instant inline autocomplete in /quants & /model
    if out:
        seen = {r["repo_id"] for r in _RECENT_HF_REPOS}
        for r in out[:12]:
            if r["repo_id"] not in seen:
                _RECENT_HF_REPOS.insert(0, r)
                seen.add(r["repo_id"])
        del _RECENT_HF_REPOS[40:]
    return out


def get_recent_hf_repos() -> list[dict[str, Any]]:
    return list(_RECENT_HF_REPOS)


def _extract_quant_name(filename: str) -> str:
    base = filename.split("/")[-1]
    m = _QUANT_RE.search(base)
    if m:
        return ((m.group(1) or "") + m.group(2)).upper()
    if "/" in filename:
        folder = filename.split("/")[0].upper()
        if any(folder.startswith(p) for p in ("UD-", "Q", "IQ", "BF16", "F16", "MXFP4")):
            return folder
    return base.replace(".gguf", "")[-16:]


def discover_downloaded_ggufs() -> list[dict[str, Any]]:
    """Scan local HuggingFace / llama.cpp / LM Studio caches (<5ms) to report which GGUFs are truly downloaded on disk."""
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    repo_mmproj: dict[str, float] = {}

    # 1. HuggingFace Hub cache (~/.cache/huggingface/hub/models--org--repo/snapshots/<rev>/*.gguf)
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    if hf_hub.is_dir():
        try:
            for mdir in hf_hub.iterdir():
                if not mdir.is_dir() or not mdir.name.startswith("models--"):
                    continue
                slug = mdir.name[len("models--"):]
                parts = slug.split("--", 1)
                if len(parts) != 2:
                    continue
                repo_id = f"{parts[0]}/{parts[1]}"
                snaps = mdir / "snapshots"
                if not snaps.is_dir():
                    continue
                # Pick newest snapshot containing .gguf files
                snap_dirs = sorted(
                    (s for s in snaps.iterdir() if s.is_dir()),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                seen_files: set[str] = set()
                for sdir in snap_dirs:
                    for fp in sdir.rglob("*.gguf"):
                        if fp.name in seen_files:
                            continue
                        try:
                            st = fp.stat()
                        except OSError:
                            continue
                        if st.st_size < 1_000_000:
                            continue
                        seen_files.add(fp.name)
                        low = fp.name.lower()
                        sz_gb = st.st_size / (1024**3)
                        if "mmproj" in low:
                            repo_mmproj[repo_id.lower()] = max(repo_mmproj.get(repo_id.lower(), 0.0), round(sz_gb, 2))
                            continue
                        if any(tok in low for tok in ("-mtp", "mtp-", "draft", "lora", "-patch-")):
                            continue
                        qname = _extract_quant_name(fp.name)
                        key = (repo_id, qname)
                        cur = grouped.setdefault(key, {
                            "repo_id": repo_id,
                            "quant": qname,
                            "size_gb": 0.0,
                            "files": [],
                            "path": str(fp),
                            "mtime": st.st_mtime,
                            "source": "hf-cache",
                        })
                        cur["size_gb"] += sz_gb
                        cur["files"].append(fp.name)
                        cur["mtime"] = max(cur["mtime"], st.st_mtime)
        except Exception:
            pass

    # 2. llama.cpp native cache (~/Library/Caches/llama.cpp, ~/.cache/llama.cpp)
    for cdir in (Path.home() / "Library" / "Caches" / "llama.cpp", Path.home() / ".cache" / "llama.cpp"):
        if not cdir.is_dir():
            continue
        try:
            for fp in cdir.iterdir():
                if not fp.is_file() or not fp.name.lower().endswith(".gguf"):
                    continue
                low = fp.name.lower()
                if "mmproj" in low or any(tok in low for tok in ("-mtp", "draft", "lora")):
                    continue
                try:
                    st = fp.stat()
                except OSError:
                    continue
                if st.st_size < 1_000_000:
                    continue
                # llama.cpp names files like `org_repo_filename.gguf`
                parts = fp.name.split("_", 2)
                repo_id = f"{parts[0]}/{parts[1]}" if len(parts) >= 3 else fp.stem
                qname = _extract_quant_name(fp.name)
                key = (repo_id, qname)
                if key in grouped:
                    continue
                grouped[key] = {
                    "repo_id": repo_id,
                    "quant": qname,
                    "size_gb": st.st_size / (1024**3),
                    "files": [fp.name],
                    "path": str(fp),
                    "mtime": st.st_mtime,
                    "source": "llama-cache",
                }
        except Exception:
            pass

    # 3. Local dedicated Qwen4 / custom GGUF directories (e.g. ~/x/qwen4/UD-*/*.gguf)
    extra_dirs: list[Path] = [Path.home() / "x" / "qwen4"]
    env_dirs = os.environ.get("LOCALCODER_MODEL_DIRS", "")
    if env_dirs:
        extra_dirs.extend(Path(p).expanduser() for p in env_dirs.split(os.pathsep) if p.strip())
    for bdir in extra_dirs:
        if not bdir.is_dir():
            continue
        try:
            # Check mmproj in root of bdir
            for mf in bdir.glob("*mmproj*.gguf"):
                try:
                    msz = round(mf.stat().st_size / (1024**3), 2)
                    if msz >= 0.1:
                        repo_mmproj["unsloth/qwen4-35b-a3b-gguf"] = max(repo_mmproj.get("unsloth/qwen4-35b-a3b-gguf", 0.0), msz)
                except OSError:
                    pass
            for fp in bdir.glob("*/*.gguf"):
                low = fp.name.lower()
                if "mmproj" in low or any(tok in low for tok in ("-mtp", "mtp-", "draft", "lora")):
                    continue
                try:
                    st = fp.stat()
                except OSError:
                    continue
                if st.st_size < 1_000_000:
                    continue
                repo_id = "unsloth/Qwen4-35B-A3B-GGUF" if "qwen4-35b-a3b" in low else f"local/{fp.parent.name}"
                qname = _extract_quant_name(fp.name)
                key = (repo_id, qname)
                cur = grouped.setdefault(key, {
                    "repo_id": repo_id,
                    "quant": qname,
                    "size_gb": 0.0,
                    "files": [],
                    "path": str(fp),
                    "mtime": st.st_mtime,
                    "source": "local-dir",
                })
                if fp.name not in cur["files"]:
                    cur["size_gb"] += st.st_size / (1024**3)
                    cur["files"].append(fp.name)
                    cur["mtime"] = max(cur["mtime"], st.st_mtime)
        except Exception:
            pass

    out: list[dict[str, Any]] = []
    for (_, _), item in grouped.items():
        mm_gb = repo_mmproj.get(item["repo_id"].lower(), 0.0)
        item["size_gb"] = round(item["size_gb"], 2)
        item["mmproj_gb"] = mm_gb
        item["total_gb"] = round(item["size_gb"] + mm_gb, 2)
        item["has_vision"] = mm_gb > 0
        out.append(item)
    out.sort(key=lambda x: x["mtime"], reverse=True)
    return out


def _model_matches_live(repo_id: str, quant: str, live_models: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Check whether (repo_id, quant) matches one of the currently live loaded local servers."""
    r_slug = repo_id.split("/")[-1].lower().replace("-gguf", "")
    q_low = (quant or "").lower()
    for lv in live_models:
        lm = str(lv.get("model") or "").lower()
        if not r_slug or r_slug not in lm:
            continue
        if not q_low or q_low in lm or ":" not in lm:
            return lv
    return None


def survey_hf_quants(repo_id: str, ctx: int = 32768, budget_gb: float | None = None, timeout: float = 8.0) -> dict[str, Any]:
    """Fetch every GGUF quant in a HuggingFace repo (aggregating multi-shard files, excluding MTP drafts) + 4D score."""
    url = f"https://huggingface.co/api/models/{urllib.parse.quote(repo_id, safe='/')}/tree/main?recursive=true"
    req = urllib.request.Request(url, headers={"User-Agent": "localcoder/0.5"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            entries = json.loads(r.read().decode("utf-8", errors="replace"))
    except Exception as e:
        return {"repo_id": repo_id, "error": str(e), "rows": []}

    mmproj_files: list[dict[str, Any]] = []
    draft_files: list[dict[str, Any]] = []
    grouped: dict[str, dict[str, Any]] = {}
    total_b, active_b, is_moe = parse_params_from_repo(repo_id)
    for ent in entries if isinstance(entries, list) else []:
        if ent.get("type") != "file":
            continue
        p = str(ent.get("path") or "")
        plow = p.lower()
        if not plow.endswith(".gguf"):
            continue
        sz_bytes = int(ent.get("size") or (ent.get("lfs") or {}).get("size") or 0)
        sz_gb = sz_bytes / (1024**3)
        if "mmproj" in plow:
            mmproj_files.append({"filename": p, "size_gb": round(sz_gb, 2)})
            continue
        if plow.startswith("mtp/") or "/mtp-" in plow or plow.startswith("mtp-") or "-mtp" in plow or "draft" in plow or "lora" in plow or "-patch-" in plow:
            draft_files.append({"filename": p, "size_gb": round(sz_gb, 2)})
            continue
        qname = _extract_quant_name(p)
        g = grouped.setdefault(qname, {"quant": qname, "files": [], "size_gb": 0.0})
        g["files"].append(p)
        g["size_gb"] += sz_gb

    mmproj_gb = min((m["size_gb"] for m in mmproj_files), default=0.0)
    hw = get_hardware_profile()
    cap = float(budget_gb) if budget_gb is not None else float(hw["gpu_budget_gb"])
    dl_local = discover_downloaded_ggufs()
    dl_quants = {d["quant"].upper() for d in dl_local if d["repo_id"].lower() == repo_id.lower()}
    live_local = discover_live_local_models(timeout=0.35)

    rows: list[dict[str, Any]] = []
    ram_gb = float(hw.get("total_ram_gb") or 24.0)
    bw_gbps = float(hw.get("bandwidth_gbps") or 273.0)
    for qname, info in grouped.items():
        info["files"].sort()
        bm = get_benchmark_override(repo_id, qname, total_ram_gb=ram_gb, bw_gbps=bw_gbps)
        qscore = int(bm["quality"]) if bm else get_quant_quality(qname)
        eff_size_gb = float(bm["active_gb"]) if bm else float(info["size_gb"])
        eff_mmproj_gb = float(bm["mmproj_metal_gb"]) if bm else float(mmproj_gb)
        fit = evaluate_quant_fit(
            eff_size_gb,
            mmproj_gb=eff_mmproj_gb,
            ctx=ctx,
            budget_gb=cap,
            is_moe=is_moe,
            quality_score=qscore,
            total_params_b=total_b,
            active_params_b=active_b,
        )
        if bm and bm["benchmark_rank"] == 1 and ram_gb >= 20.0:
            fit["est_tps"] = bm["est_tps"]
            fit["verdict"] = "ok"
            fit["fit_label"] = "BENCHMARK #1"
            fit["scores"]["composite"] = max(int(fit["scores"]["composite"]), 95)
            fit["cloud_hint"] = bm["note"]
        elif bm and bm["benchmark_rank"] == 2 and ram_gb >= 20.0:
            fit["est_tps"] = bm["est_tps"]
            fit["verdict"] = "ok"
            fit["fit_label"] = "VERIFIED 4/4"
            fit["scores"]["composite"] = max(int(fit["scores"]["composite"]), 90)
            fit["cloud_hint"] = bm["note"]
        elif bm:
            fit["est_tps"] = bm["est_tps"]
            fit["cloud_hint"] = bm["note"]
        qlabel, qcolor = get_quality_label(qscore)
        is_dl = qname.upper() in dl_quants
        live_hit = _model_matches_live(repo_id, qname, live_local)
        rows.append({
            "quant": qname,
            "files": info["files"],
            "primary_file": info["files"][0],
            "shards": len(info["files"]),
            "size_gb": round(info["size_gb"], 2),
            "active_gb": round(eff_size_gb, 2),
            "total_gb": fit["total_gb"],
            "peak_gb": fit["peak_gb"],
            "pct": fit["pct"],
            "verdict": fit["verdict"],
            "fit_label": fit["fit_label"],
            "est_tps": fit["est_tps"],
            "scores": fit["scores"],
            "score_4d": fit["scores"]["composite"],
            "best_target": fit["best_target"],
            "cloud_hint": fit["cloud_hint"],
            "quality": qscore,
            "quality_label": qlabel,
            "quality_color": qcolor,
            "benchmark_rank": bm["benchmark_rank"] if bm else 99,
            "downloaded": is_dl or bool(live_hit),
            "loaded": bool(live_hit),
            "live_port": live_hit["port"] if live_hit else None,
        })
    rows.sort(key=lambda r: (r.get("benchmark_rank", 99), r["size_gb"], -r["quality"]))
    best = pick_best_quant(rows)
    return {
        "repo_id": repo_id,
        "budget_gb": round(cap, 1),
        "chip": hw["chip"],
        "bandwidth_gbps": hw.get("bandwidth_gbps", 150.0),
        "is_moe": is_moe,
        "total_params_b": total_b,
        "active_params_b": active_b,
        "mmproj_gb": mmproj_gb,
        "mmproj_files": mmproj_files,
        "draft_files": draft_files,
        "rows": rows,
        "recommended": best,
    }


def pick_best_quant(rows: list[dict[str, Any]], min_quant: str | None = None) -> dict[str, Any] | None:
    """Pick highest-quality/4D-score quant with verdict == 'ok' (then 'warn', then 'mmap').

    When `min_quant` is set (e.g. 'Q4_K_M'), restricts candidates to quants with quality >= get_quant_quality(min_quant)
    (falling back to the full list only if no fitting quant meets `min_quant`).
    """
    pool = rows
    if min_quant:
        floor_q = get_quant_quality(min_quant)
        hi = [r for r in rows if r.get("quality", 0) >= floor_q]
        if any(r.get("verdict") in ("ok", "warn", "mmap") for r in hi):
            pool = hi
    for v in ("ok", "warn", "mmap"):
        cand = [r for r in pool if r.get("verdict") == v]
        if cand:
            return max(cand, key=lambda r: (100 - int(r.get("benchmark_rank", 99)), r.get("score_4d", 0), r.get("quality", 0), -r.get("size_gb", 0)))
    return None


# Friendly one-shot aliases for `lk run <alias>` (defaulting to Q4_K_M / UD-Q4_K_XL+ wherever possible on 24GB!)
RUN_MODEL_ALIASES: dict[str, tuple[str, str]] = {
    "gemma4-26b": ("unsloth/gemma-4-26B-A4B-it-qat-GGUF", "UD-Q4_K_XL"),
    "gemma-4-26b": ("unsloth/gemma-4-26B-A4B-it-qat-GGUF", "UD-Q4_K_XL"),
    "gemma-4-26b-a4b": ("unsloth/gemma-4-26B-A4B-it-qat-GGUF", "UD-Q4_K_XL"),
    "gemma4-12b": ("unsloth/gemma-4-12B-it-qat-GGUF", "UD-Q4_K_XL"),
    "gemma-4-12b": ("unsloth/gemma-4-12B-it-qat-GGUF", "UD-Q4_K_XL"),
    "gemma4-e4b": ("unsloth/gemma-4-E4B-it-GGUF", "Q4_K_M"),
    "gemma-4-e4b": ("unsloth/gemma-4-E4B-it-GGUF", "Q4_K_M"),
    "gemma4-e2b": ("unsloth/gemma-4-E2B-it-GGUF", "Q8_0"),
    "gemma-4-e2b": ("unsloth/gemma-4-E2B-it-GGUF", "Q8_0"),
    "gemma4-31b": ("unsloth/gemma-4-31B-it-GGUF", "UD-Q3_K_XL"),
    "gemma3-12b": ("unsloth/gemma-3-12b-it-GGUF", "Q4_K_M"),
    "gemma3-4b": ("unsloth/gemma-3-4b-it-GGUF", "Q8_0"),
    "medgemma2-26b": ("unsloth/medgemma-2-26B-A4B-it-GGUF", "UD-Q4_K_XL"),
    "medgemma-2-26b": ("unsloth/medgemma-2-26B-A4B-it-GGUF", "UD-Q4_K_XL"),
    "medgemma-2-26b-a4b": ("unsloth/medgemma-2-26B-A4B-it-GGUF", "UD-Q4_K_XL"),
    "medgemma2-e4b": ("unsloth/medgemma-2-E4B-it-GGUF", "UD-Q8_K_XL"),
    "medgemma-2-e4b": ("unsloth/medgemma-2-E4B-it-GGUF", "UD-Q8_K_XL"),
    "glm4.7": ("unsloth/GLM-4.7-Flash-GGUF", "UD-Q4_K_XL"),
    "glm-4.7": ("unsloth/GLM-4.7-Flash-GGUF", "UD-Q4_K_XL"),
    "glm-4.7-flash": ("unsloth/GLM-4.7-Flash-GGUF", "UD-Q4_K_XL"),
    "glm4.7-flash": ("unsloth/GLM-4.7-Flash-GGUF", "UD-Q4_K_XL"),
    "glm4.6v": ("unsloth/GLM-4.6V-Flash-GGUF", "Q8_0"),
    "glm-4.6v-flash": ("unsloth/GLM-4.6V-Flash-GGUF", "Q8_0"),
    "deepseek-r1": ("unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF", "UD-Q8_K_XL"),
    "deepseek-r1-8b": ("unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF", "UD-Q8_K_XL"),
    "deepseek-r1-14b": ("unsloth/DeepSeek-R1-Distill-Qwen-14B-GGUF", "Q4_K_M"),
    "qwen4": ("unsloth/Qwen4-35B-A3B-GGUF", "UD-Q2_K_XL"),
    "qwen4-35b": ("unsloth/Qwen4-35B-A3B-GGUF", "UD-Q2_K_XL"),
    "qwen4-35b-a3b": ("unsloth/Qwen4-35B-A3B-GGUF", "UD-Q2_K_XL"),
    "qwen3.5-9b": ("unsloth/Qwen3.5-9B-GGUF", "UD-Q4_K_XL"),
    "qwen3.5-4b": ("unsloth/Qwen3.5-4B-GGUF", "Q4_K_M"),
    "qwen2.5-coder-14b": ("unsloth/Qwen2.5-Coder-14B-Instruct-GGUF", "Q4_K_M"),
    "qwen2.5-coder-7b": ("unsloth/Qwen2.5-Coder-7B-Instruct-GGUF", "Q6_K"),
    "gpt-oss-20b": ("unsloth/gpt-oss-20b-GGUF", "MXFP4"),
    "kimi-vl": ("mlx-community/Kimi-VL-A3B-Thinking-4bit", "MLX-4bit"),
    "kimi-vl-a3b": ("mlx-community/Kimi-VL-A3B-Thinking-4bit", "MLX-4bit"),
    "devstral": ("unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF", "UD-Q4_K_XL"),
    "devstral-24b": ("unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF", "UD-Q4_K_XL"),
    "devstral-small-2": ("unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF", "UD-Q4_K_XL"),
    "devstral-small-2-24b": ("unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF", "UD-Q4_K_XL"),
    "ministral": ("unsloth/Ministral-3-14B-Instruct-2512-GGUF", "UD-Q4_K_XL"),
    "ministral-14b": ("unsloth/Ministral-3-14B-Instruct-2512-GGUF", "UD-Q4_K_XL"),
    "ministral-3-14b": ("unsloth/Ministral-3-14B-Instruct-2512-GGUF", "UD-Q4_K_XL"),
    "ministral-14b-reasoning": ("unsloth/Ministral-3-14B-Reasoning-2512-GGUF", "UD-Q4_K_XL"),
    "ministral-3-14b-reasoning": ("unsloth/Ministral-3-14B-Reasoning-2512-GGUF", "UD-Q4_K_XL"),
    "ministral-8b": ("unsloth/Ministral-3-8B-Instruct-2512-GGUF", "UD-Q4_K_XL"),
    "ministral-3-8b": ("unsloth/Ministral-3-8B-Instruct-2512-GGUF", "UD-Q4_K_XL"),
    "magistral": ("unsloth/Magistral-Small-2509-GGUF", "UD-Q4_K_XL"),
    "magistral-small": ("unsloth/Magistral-Small-2509-GGUF", "UD-Q4_K_XL"),
    "magistral-small-2509": ("unsloth/Magistral-Small-2509-GGUF", "UD-Q4_K_XL"),
    "mistral-small": ("unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF", "UD-Q4_K_XL"),
    "mistral-small-3.2": ("unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF", "UD-Q4_K_XL"),
    "mistral-small-3.2-24b": ("unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF", "UD-Q4_K_XL"),
    "mistral-small-4": ("unsloth/Mistral-Small-4-119B-2603-GGUF", "UD-Q2_K_XL"),
    "mistral-small-4-119b": ("unsloth/Mistral-Small-4-119B-2603-GGUF", "UD-Q2_K_XL"),
}


def resolve_run_target(
    raw: str,
    *,
    quant_override: str | None = None,
    min_quant: str | None = "Q4_K_M",
    ctx: int = 32768,
    budget_gb: float | None = None,
    allow_network: bool = True,
) -> dict[str, Any]:
    """Resolve an alias (`gemma4-26b`, `glm4.7`, `medgemma2-26b`) or HF `repo[:quant]` into a ready-to-launch local plan."""
    s = (raw or "").strip()
    if not s:
        return {"ok": False, "error": "Specify a model alias or HuggingFace repo (e.g. `lk run gemma4-26b` or `lk run glm4.7`)."}

    explicit_quant = quant_override
    repo_part = s
    if ":" in s and not s.startswith("http"):
        repo_part, q_part = s.rsplit(":", 1)
        if not explicit_quant:
            explicit_quant = q_part

    key = repo_part.lower().strip()
    if key.startswith("local/"):
        key = key[6:]
        repo_part = repo_part[6:]

    default_q = ""
    if key in RUN_MODEL_ALIASES:
        repo_id, default_q = RUN_MODEL_ALIASES[key]
    elif "/" in repo_part:
        repo_id = repo_part
    else:
        # Fuzzy match against PRETESTED_MODELS
        pm = next((m for m in PRETESTED_MODELS if key in m["alias"].lower() or key in m["repo_id"].lower()), None)
        if not pm:
            return {
                "ok": False,
                "error": f"Unknown alias '{raw}'. Try `lk run --list` or pass a full HuggingFace repo like `unsloth/GLM-4.7-Flash-GGUF:Q4_K_M`.",
            }
        repo_id = pm["repo_id"]
        default_q = pm["recommended_quant"]

    is_mlx = repo_id.lower().startswith("mlx-community/") or (explicit_quant or default_q).upper().startswith("MLX")
    _, _, is_moe = parse_params_from_repo(repo_id)
    chosen_q = explicit_quant or default_q
    verdict = "ok"
    fit_row: dict[str, Any] | None = None

    # Survey live HF quants when GGUF + network allowed so we pick a real Q4+ quant & exact fit verdict!
    if not is_mlx and allow_network:
        surv = survey_hf_quants(repo_id, ctx=ctx, budget_gb=budget_gb)
        rows = surv.get("rows") or []
        if rows:
            if explicit_quant:
                fit_row = next((r for r in rows if r["quant"].upper() == explicit_quant.upper()), None)
            if not fit_row and not explicit_quant:
                # Prefer default_q if it exists and fits; otherwise pick best Q4_K_M+ quant!
                if default_q:
                    cand = next((r for r in rows if r["quant"].upper() == default_q.upper()), None)
                    if cand and cand.get("verdict") in ("ok", "warn", "mmap"):
                        fit_row = cand
                if not fit_row:
                    fit_row = pick_best_quant(rows, min_quant=min_quant)
            if fit_row:
                chosen_q = fit_row["quant"]
                verdict = fit_row["verdict"]
                is_moe = bool(surv.get("is_moe", is_moe))

    # Fallback verdict from PRETESTED_MODELS when offline
    if fit_row is None:
        pm = next((m for m in PRETESTED_MODELS if m["repo_id"].lower() == repo_id.lower()), None)
        if pm:
            is_moe = bool(pm.get("is_moe", is_moe))
            ev = evaluate_quant_fit(pm["size_gb"], mmproj_gb=pm.get("mmproj_gb", 0.0), ctx=ctx, budget_gb=budget_gb, is_moe=is_moe)
            verdict = ev["verdict"]
            fit_row = ev

    from localcoder.engine.hardware import build_optimal_launch_cmd, pick_free_port

    if is_mlx:
        port = pick_free_port()
        cmd = f"mlx_lm.server --model {repo_id} --port {port}"
        notes = [f"--port {port} (auto-verified free port)", "Native Apple Silicon MLX runtime"]
        runtime = "mlx"
    else:
        opt = build_optimal_launch_cmd(repo_id, quant=chosen_q, ctx=ctx, is_moe=is_moe, verdict=verdict)
        cmd = opt["cmd"]
        port = opt["port"]
        notes = opt["notes"]
        runtime = "llamacpp"

    return {
        "ok": True,
        "repo_id": repo_id,
        "quant": chosen_q,
        "runtime": runtime,
        "is_moe": is_moe,
        "verdict": verdict,
        "fit": fit_row or {},
        "port": port,
        "cmd": cmd,
        "notes": notes,
        "api_base": f"http://127.0.0.1:{port}/v1",
    }


def get_compatibility_leaderboard(
    use_case: str = "all",
    budget_gb: float | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """llmfit-style 4D compatibility leaderboard across all pre-tested verified models for this machine."""
    hw = get_hardware_profile()
    cap = float(budget_gb) if budget_gb is not None else float(hw["gpu_budget_gb"])
    want_uc = (use_case or "all").strip().lower()
    rows: list[dict[str, Any]] = []
    ram_gb = float(hw.get("total_ram_gb") or 24.0)
    bw_gbps = float(hw.get("bandwidth_gbps") or 273.0)
    for pm in PRETESTED_MODELS:
        ucs = [u.lower() for u in pm.get("use_cases", [])]
        if want_uc != "all" and want_uc not in ucs:
            continue
        bm = get_benchmark_override(pm["repo_id"], pm["recommended_quant"], total_ram_gb=ram_gb, bw_gbps=bw_gbps)
        if bm:
            eff_quality = int(bm["quality"])
        else:
            q_mult = get_quant_quality(pm["recommended_quant"]) / 100.0
            eff_quality = int(round(pm.get("base_quality", 75) * (0.55 + 0.45 * q_mult)))
        fit = evaluate_quant_fit(
            float(bm["active_gb"]) if bm else pm["size_gb"],
            mmproj_gb=float(bm["mmproj_metal_gb"]) if bm else pm.get("mmproj_gb", 0.0),
            ctx=pm["ctx"],
            budget_gb=cap,
            is_moe=bool(pm.get("is_moe")),
            quality_score=eff_quality,
            total_params_b=pm.get("total_params_b"),
            active_params_b=pm.get("active_params_b"),
        )
        if bm and bm["benchmark_rank"] == 1 and ram_gb >= 20.0:
            fit["est_tps"] = bm["est_tps"]
            fit["verdict"] = "ok"
            fit["fit_label"] = "BENCHMARK #1"
            fit["scores"]["composite"] = max(int(fit["scores"]["composite"]), 96)
        rows.append({
            "alias": pm["alias"],
            "repo_id": pm["repo_id"],
            "quant": pm["recommended_quant"],
            "size_gb": float(bm["active_gb"]) if bm else pm["size_gb"],
            "peak_gb": fit["peak_gb"],
            "pct": fit["pct"],
            "ctx": pm["ctx"],
            "is_moe": bool(pm.get("is_moe")),
            "params": (
                f"{int(pm['total_params_b'])}B/{int(pm['active_params_b'])}B"
                if pm.get("is_moe") and pm.get("active_params_b")
                else f"{pm.get('total_params_b', '?'):g}B"
            ),
            "use_cases": ucs,
            "verdict": fit["verdict"],
            "fit_label": fit["fit_label"],
            "est_tps": fit["est_tps"],
            "scores": fit["scores"],
            "score_4d": fit["scores"]["composite"],
            "best_target": fit["best_target"],
            "cloud_hint": bm["note"] if bm else fit["cloud_hint"],
            "benchmark_rank": bm["benchmark_rank"] if bm else 99,
            "tag": bm["note"] if bm else pm["tag"],
        })
    # Local runnable models first (benchmark winners & highest 4D composite score desc), then cloud-overflow models
    rows.sort(key=lambda r: (0 if r["verdict"] != "over" else 1, r.get("benchmark_rank", 99) if r["verdict"] != "over" else 99, -r["score_4d"], -r["est_tps"]))
    return {
        "hardware": hw,
        "budget_gb": round(cap, 1),
        "use_case": want_uc,
        "rows": rows[:limit],
    }


# Pre-tested verified non-LLM modality models (Image, Voice/Audio, Video) scored for Mac Metal vs Cloud GPUs
PRETESTED_MEDIA_MODELS: list[dict[str, Any]] = [
    # Image generation & editing
    {"modality": "image", "alias": "flux2-klein-4b", "repo_id": "black-forest-labs/FLUX.2-klein-4B", "quant": "Q8_0 / sd.cpp", "size_gb": 4.8, "runtime": "sd.cpp / MLX", "quality": 84, "notes": "Fast photorealistic image gen · ~8-12s on M4 Pro"},
    {"modality": "image", "alias": "z-image-turbo", "repo_id": "Tongyi-MAI/Z-Image-Turbo", "quant": "Q4_K_M / sd.cpp", "size_gb": 4.2, "runtime": "sd.cpp / MLX", "quality": 82, "notes": "Ultra-fast 4-8 step text-to-image · fits 8GB/16GB"},
    {"modality": "image", "alias": "flux1-dev-gguf", "repo_id": "city96/FLUX.1-dev-gguf", "quant": "Q4_K_S", "size_gb": 7.4, "runtime": "sd.cpp", "quality": 88, "notes": "High-detail artistic images · clean fit on 16GB/24GB"},
    {"modality": "image", "alias": "qwen-image-edit", "repo_id": "Qwen/Qwen-Image-Edit", "quant": "Q4_K_M", "size_gb": 12.6, "runtime": "sd.cpp / MLX", "quality": 86, "notes": "Instruction-based image editing · fits 24GB Mac"},
    {"modality": "image", "alias": "minimax-h3-image", "repo_id": "unsloth/MiniMax-H3-Image-GGUF", "quant": "Q4_K_S", "size_gb": 11.5, "runtime": "sd.cpp", "quality": 90, "notes": "Nov 2026 MiniMax-H3 Image · fits 24GB Mac cleanly"},
    {"modality": "image", "alias": "flux1-dev-bf16", "repo_id": "black-forest-labs/FLUX.1-dev", "quant": "BF16", "size_gb": 24.0, "runtime": "Modal / RunPod", "quality": 96, "notes": "Full precision — offload to Modal L40S or RunPod"},
    # Voice (TTS / STT) & Audio/Music
    {"modality": "voice", "alias": "kokoro-82m", "repo_id": "hexgrad/Kokoro-82M", "quant": "FP16 / ONNX", "size_gb": 0.4, "runtime": "MLX / ONNX", "quality": 85, "notes": "Blazing real-time TTS (EN/FR/JP/ZH) · runs on any Mac"},
    {"modality": "voice", "alias": "whisper-v3-turbo", "repo_id": "ggerganov/whisper.cpp", "quant": "Q5_0", "size_gb": 0.9, "runtime": "whisper.cpp", "quality": 92, "notes": "Multilingual STT (EN/FR/AR) · near-instant on Metal"},
    {"modality": "voice", "alias": "voxtral-mini-4b-realtime", "repo_id": "mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit", "quant": "MLX 4-bit", "size_gb": 2.9, "runtime": "MLX Audio", "quality": 91, "notes": "Mistral 2026 streaming real-time multilingual STT · fits any 8GB/16GB Mac"},
    {"modality": "voice", "alias": "voxtral-mini-4b-arabic", "repo_id": "mistralai/Voxtral-Mini-4B-Realtime-Arabic", "quant": "BF16 / MLX", "size_gb": 4.0, "runtime": "MLX / MPS", "quality": 92, "notes": "Mistral Oct 2026 real-time Arabic streaming STT · fits 16GB/24GB Mac"},
    {"modality": "voice", "alias": "voxtral-4b-tts", "repo_id": "mlx-community/Voxtral-4B-TTS-2603-mlx-4bit", "quant": "MLX 4-bit", "size_gb": 2.3, "runtime": "MLX Audio", "quality": 90, "notes": "Mistral 2026 expressive local TTS · fits any 8GB/16GB Mac"},
    {"modality": "voice", "alias": "qwen3-tts-1.7b", "repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "quant": "MLX 4-bit", "size_gb": 1.8, "runtime": "MLX Audio", "quality": 88, "notes": "Voice cloning + expressive multilingual TTS"},
    {"modality": "voice", "alias": "chatterbox-tts", "repo_id": "ResembleAI/chatterbox", "quant": "MLX FP16", "size_gb": 2.6, "runtime": "MLX Audio", "quality": 89, "notes": "Emotion-controlled voice synthesis · fits any 16GB Mac"},
    {"modality": "voice", "alias": "stable-audio-small", "repo_id": "stabilityai/stable-audio-open-small", "quant": "FP16", "size_gb": 2.4, "runtime": "PyTorch MPS", "quality": 80, "notes": "Fast local SFX & 11-30s music loops"},
    {"modality": "voice", "alias": "ace-step-1.5", "repo_id": "ACE-Step/ACE-Step-v1-3.5B", "quant": "MLX 4-bit", "size_gb": 6.8, "runtime": "MLX / MPS", "quality": 88, "notes": "Full local soundtrack & vocal music generation"},
    # Video generation
    {"modality": "video", "alias": "wan2.2-ti2v-5b", "repo_id": "Wan-AI/Wan2.2-TI2V-5B", "quant": "GGUF Q4_K_M", "size_gb": 6.4, "runtime": "sd.cpp / MLX", "quality": 80, "notes": "720p text/image-to-video · comfortable on 16GB/24GB Mac"},
    {"modality": "video", "alias": "minimax-h3-video", "repo_id": "unsloth/MiniMax-H3-GGUF", "quant": "Pruned GGUF", "size_gb": 8.2, "runtime": "sd.cpp", "quality": 89, "notes": "Nov 2026 MiniMax-H3 Video (6.7-9.6G pruned) · fits 24GB Mac"},
    {"modality": "video", "alias": "ltx-2-distilled", "repo_id": "Lightricks/LTX-2", "quant": "MLX 8-bit SSD", "size_gb": 11.5, "runtime": "MLX + SSD stream", "quality": 87, "notes": "Audio+video generation on 24GB Mac (auto_wipe cache)"},
    {"modality": "video", "alias": "ltx-2.3-22b-fp8", "repo_id": "Lightricks/LTX-2.3", "quant": "FP8", "size_gb": 24.5, "runtime": "Modal / RunPod", "quality": 94, "notes": "Studio 22B audio-video — offload to Modal/RunPod"},
    {"modality": "video", "alias": "wan2.2-14b-i2v", "repo_id": "Wan-AI/Wan2.2-I2V-A14B", "quant": "Q8_0", "size_gb": 31.0, "runtime": "RunPod L40S / Modal", "quality": 96, "notes": "Cinematic 14B video — offload to RunPod 48GB or Modal"},
]


def get_media_compatibility(
    modality: str = "media",
    budget_gb: float | None = None,
) -> dict[str, Any]:
    """Score pre-tested Image, Voice/Audio, and Video models against your real Mac/GPU budget."""
    hw = get_hardware_profile()
    cap = float(budget_gb) if budget_gb is not None else float(hw["gpu_budget_gb"])
    want = (modality or "media").strip().lower()
    if want == "audio":
        want = "voice"
    rows: list[dict[str, Any]] = []
    for m in PRETESTED_MEDIA_MODELS:
        if want not in ("media", "all") and m["modality"] != want:
            continue
        fit = evaluate_quant_fit(
            m["size_gb"],
            ctx=4096,
            budget_gb=cap,
            is_moe=False,
            quality_score=m["quality"],
        )
        rows.append({
            "modality": m["modality"],
            "alias": m["alias"],
            "repo_id": m["repo_id"],
            "quant": m["quant"],
            "size_gb": m["size_gb"],
            "peak_gb": fit["peak_gb"],
            "pct": fit["pct"],
            "runtime": m["runtime"],
            "quality": m["quality"],
            "verdict": fit["verdict"],
            "fit_label": fit["fit_label"],
            "best_target": fit["best_target"],
            "cloud_hint": fit["cloud_hint"],
            "notes": m["notes"],
        })
    rows.sort(key=lambda r: (r["modality"], 0 if r["verdict"] != "over" else 1, -r["quality"]))
    return {"hardware": hw, "budget_gb": round(cap, 1), "modality": want, "rows": rows}


def search_hf_models(query: str, modality: str = "llm", limit: int = 12, timeout: float = 6.0) -> list[dict[str, Any]]:
    """Search HuggingFace Hub online across LLM (GGUF), Image, Voice/Audio, or Video models."""
    mod = (modality or "llm").strip().lower()
    if mod == "llm":
        return search_hf_gguf(query, limit=limit, timeout=timeout)
    q_clean = (query or "").strip()
    q_low = q_clean.lower()
    if mod == "image":
        ptag = "image-to-image" if "edit" in q_low else "text-to-image"
    elif mod in ("voice", "audio"):
        if any(k in q_low for k in ("whisper", "stt", "transcrib", "asr")):
            ptag = "automatic-speech-recognition"
        elif any(k in q_low for k in ("music", "sfx", "audio", "ace")):
            ptag = "text-to-audio"
        else:
            ptag = "text-to-speech"
    elif mod == "video":
        ptag = "image-to-video" if "i2v" in q_low else "text-to-video"
    else:
        return search_hf_gguf(query, limit=limit, timeout=timeout)

    params = urllib.parse.urlencode({
        "search": q_clean,
        "pipeline_tag": ptag,
        "sort": "downloads",
        "direction": "-1",
        "limit": str(limit),
    })
    url = f"https://huggingface.co/api/models?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "localcoder/0.5"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            items = json.loads(r.read().decode("utf-8", errors="replace"))
    except Exception as e:
        return [{"error": str(e)}]

    out: list[dict[str, Any]] = []
    for it in items if isinstance(items, list) else []:
        rid = it.get("id") or it.get("modelId")
        if not rid:
            continue
        out.append({
            "repo_id": rid,
            "modality": mod,
            "pipeline_tag": ptag,
            "downloads": int(it.get("downloads") or 0),
            "likes": int(it.get("likes") or 0),
            "tags": list(it.get("tags") or [])[:6],
        })
    return out


def find_best_online_quants(
    query: str,
    top_repos: int = 3,
    ctx: int = 32768,
    budget_gb: float | None = None,
) -> dict[str, Any]:
    """Search HuggingFace GGUFs online for `query`, survey top repos, and find the best local + cloud quant match."""
    hw = get_hardware_profile()
    cap = float(budget_gb) if budget_gb is not None else float(hw["gpu_budget_gb"])
    repos = search_hf_gguf(query, limit=max(top_repos * 2, 6))
    if not repos:
        return {"query": query, "error": f"No HuggingFace GGUF repos found for '{query}'.", "matches": []}
    if "error" in repos[0]:
        return {"query": query, "error": repos[0]["error"], "matches": []}

    matches: list[dict[str, Any]] = []
    for repo in repos[:top_repos]:
        rid = repo["repo_id"]
        surv = survey_hf_quants(rid, ctx=ctx, budget_gb=cap)
        rows = surv.get("rows") or []
        if not rows:
            continue
        rec = surv.get("recommended")
        modal_cands = [r for r in rows if r["size_gb"] <= 44.0]
        runpod_cands = [r for r in rows if r["size_gb"] <= 44.0] or [r for r in rows if r["size_gb"] <= 76.0]
        best_modal = max(modal_cands, key=lambda r: r["quality"]) if modal_cands else None
        best_runpod = max(runpod_cands, key=lambda r: r["quality"]) if runpod_cands else None
        matches.append({
            "repo_id": rid,
            "downloads": repo["downloads"],
            "is_moe": surv.get("is_moe", False),
            "local_best": rec,
            "modal_best": best_modal,
            "runpod_best": best_runpod,
            "quant_count": len(rows),
        })
    return {
        "query": query,
        "hardware": hw,
        "budget_gb": round(cap, 1),
        "matches": matches,
    }


def probe_llmfit_if_installed(timeout: float = 3.0) -> dict[str, Any]:
    """Optional interop: detect if external `llmfit` CLI is installed and query its version."""
    exe = shutil.which("llmfit")
    if not exe:
        return {"installed": False}
    try:
        out = subprocess.check_output([exe, "--version"], text=True, timeout=timeout, stderr=subprocess.STDOUT).strip()
        return {"installed": True, "path": exe, "version": out}
    except Exception as e:
        return {"installed": True, "path": exe, "error": str(e)}


def fetch_llmfit_recommendations(
    use_case: str = "all",
    limit: int = 12,
    ctx: int = 32768,
    budget_gb: float | None = None,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Optional `llmfit --json recommend` bridge clamped to our real Mac Metal safe budget (never overselling 24G)."""
    exe = shutil.which("llmfit")
    if not exe:
        return {"ok": False, "error": "llmfit CLI not installed (optional — built-in 4D engine works without it).", "rows": []}
    hw = get_hardware_profile()
    cap = float(budget_gb) if budget_gb is not None else float(hw["gpu_budget_gb"])
    cmd = [exe, "--json", "--memory", f"{cap:.1f}G", "--max-context", str(ctx), "recommend", "--limit", str(limit)]
    if use_case and use_case.lower() in ("coding", "reasoning", "general", "chat", "multimodal"):
        cmd.extend(["--use-case", use_case.lower()])
    try:
        raw = subprocess.check_output(cmd, text=True, timeout=timeout, stderr=subprocess.DEVNULL)
        data = json.loads(raw)
    except Exception as e:
        return {"ok": False, "error": str(e), "rows": []}
    rows = []
    for m in (data.get("models") or []):
        rows.append({
            "name": m.get("name", ""),
            "params": m.get("parameter_count") or f"{m.get('params_b', '?')}B",
            "quant": m.get("best_quant") or "Q4_K_M",
            "disk_gb": round(float(m.get("disk_size_gb") or 0), 1),
            "req_gb": round(float(m.get("memory_required_gb") or 0), 1),
            "est_tps": round(float(m.get("estimated_tps") or 0), 1),
            "fit_label": str(m.get("fit_label") or m.get("fit_level") or ""),
            "category": str(m.get("category") or ""),
            "is_moe": bool(m.get("is_moe")),
        })
    return {"ok": True, "budget_gb": round(cap, 1), "ctx": ctx, "chip": hw["chip"], "rows": rows}


def fetch_models_dev_catalog(max_age_s: int = 86400, allow_network: bool = False) -> dict[str, Any]:
    """Read cached OpenCode-compatible models.dev provider catalog (optional refresh)."""
    if MODELS_DEV_CACHE.is_file():
        age = time.time() - MODELS_DEV_CACHE.stat().st_mtime
        if age < max_age_s or not allow_network:
            try:
                return json.loads(MODELS_DEV_CACHE.read_text(encoding="utf-8"))
            except Exception:
                pass
    if not allow_network:
        return {}
    try:
        req = urllib.request.Request(MODELS_DEV_URL, headers={"User-Agent": "localcoder/0.5"})
        with urllib.request.urlopen(req, timeout=4.0) as r:
            data = json.loads(r.read().decode("utf-8", errors="replace"))
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        MODELS_DEV_CACHE.write_text(json.dumps(data), encoding="utf-8")
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _pretty_model_label(alias: str, repo_id: str) -> str:
    """Turn a raw alias/repo into a crisp OpenCode-style human model title."""
    pretty_map = {
        "qwen4-35b-a3b": "Qwen4 35B-A3B MoE",
        "gemma-4-26b-a4b": "Gemma 4 26B-A4B QAT",
        "medgemma-2-26b-a4b": "MedGemma 2 26B MoE",
        "medgemma-2-e4b": "MedGemma 2 E4B",
        "gemma-4-12b": "Gemma 4 12B QAT",
        "gemma-4-31b": "Gemma 4 31B Dense",
        "gemma-4-e4b": "Gemma 4 E4B",
        "gemma-4-e2b": "Gemma 4 E2B",
        "gemma-3-12b": "Gemma 3 12B",
        "gemma-3-4b": "Gemma 3 4B",
        "glm-4.7-flash": "GLM-4.7-Flash MoE",
        "glm-4.6v-flash": "GLM-4.6V-Flash 9B",
        "deepseek-r1-8b": "DeepSeek-R1 Qwen3-8B",
        "deepseek-r1-14b": "DeepSeek-R1 14B",
        "kimi-vl-a3b": "Kimi-VL A3B Thinking",
        "gpt-oss-20b": "GPT-OSS 20B MoE",
        "qwen3.8-27b": "Qwen3.8 27B Vision",
        "qwen3.5-9b": "Qwen3.5 9B Vision",
        "qwen3.5-4b": "Qwen3.5 4B Fast",
        "qwen2.5-coder-14b": "Qwen2.5 Coder 14B",
        "qwen2.5-coder-7b": "Qwen2.5 Coder 7B",
        "qwen3-coder-next": "Qwen3 Coder Next 80B",
        "qwen4-122b-a10b": "Qwen4 122B-A10B MoE",
        "devstral-small-2-24b": "Devstral Small 2 24B",
        "ministral-3-14b-reasoning": "Ministral 3 14B Reason",
        "ministral-3-14b": "Ministral 3 14B",
        "ministral-3-8b": "Ministral 3 8B",
        "magistral-small-2509": "Magistral Small 24B",
        "mistral-small-3.2-24b": "Mistral Small 3.2 24B",
        "mistral-small-4-119b": "Mistral Small 4 119B",
    }
    if alias in pretty_map:
        return pretty_map[alias]
    base = (repo_id or alias).split("/")[-1]
    base = re.sub(r"-GGUF$", "", base, flags=re.IGNORECASE)
    return base.replace("-", " ")[:28]


def list_picker_entries(include_live: bool = True, budget_gb: float | None = None) -> list[dict[str, Any]]:
    """Build unified picker entries across Live Loaded GPU, Downloaded On-Disk Cache, Pre-Tested 4D Fit, Remote GPU, and Cloud APIs."""
    entries: list[dict[str, Any]] = []
    live_models = discover_live_local_models() if include_live else []
    downloaded_ggufs = discover_downloaded_ggufs()
    dl_by_repo: dict[str, list[dict[str, Any]]] = {}
    for dg in downloaded_ggufs:
        dl_by_repo.setdefault(dg["repo_id"].lower(), []).append(dg)

    # 1. LIVE ON GPU RIGHT NOW (instant chat — zero load!)
    for lv in live_models:
        raw_m = str(lv["model"] or "")
        q_part = raw_m.split(":", 1)[1] if ":" in raw_m else ""
        base_m = raw_m.split(":", 1)[0]
        pretty = _pretty_model_label("", base_m)
        dl_hits = dl_by_repo.get(base_m.lower(), [])
        sz_hit = next((d["total_gb"] for d in dl_hits if not q_part or d["quant"].lower() == q_part.lower()), 0.0)
        has_vis = any(d.get("has_vision") for d in dl_hits)
        entries.append({
            "tab": "Local",
            "status": "loaded",
            "loaded": True,
            "downloaded": True,
            "has_vision": has_vis,
            "port": lv["port"],
            "provider": lv["provider"],
            "model": lv["model"],
            "label": pretty,
            "repo_id": base_m if "/" in base_m else "",
            "quant": q_part or f":{lv['port']}",
            "size_str": f"{sz_hit:.1f}G" if sz_hit > 0 else f"{lv['ctx']//1024}K",
            "tps_str": f":{lv['port']}",
            "id": lv["display"],
            "api_base": lv["api_base"],
            "ctx": lv["ctx"],
            "use_cases": ["coding", "fast"] + (["vision"] if has_vis else []) + (["medical", "gemma"] if "medgemma" in base_m.lower() else (["gemma"] if "gemma" in base_m.lower() else [])) + (["mistral"] if any(k in base_m.lower() for k in ("mistral", "devstral", "ministral", "magistral")) else []),
            "verified": True,
            "score_4d": 99,
            "est_tps": 0.0,
            "action_kind": "live_switch",
            "badge": f"● LOADED :{lv['port']}",
            "badge_style": "green",
            "short_note": f"{lv['engine']} live on :{lv['port']}" + (" · Vision" if has_vis else ""),
            "meta": lv["note"],
        })

    # 2. DOWNLOADED ON DISK (already cached locally — 1-click instant load, zero download!)
    hw = get_hardware_profile()
    cap = float(budget_gb) if budget_gb is not None else float(hw["gpu_budget_gb"])
    ram_gb = float(hw.get("total_ram_gb") or 24.0)
    bw_gbps = float(hw.get("bandwidth_gbps") or 273.0)
    dl_entries: list[dict[str, Any]] = []
    for dg in downloaded_ggufs:
        if _model_matches_live(dg["repo_id"], dg["quant"], live_models):
            continue
        tot_b, act_b, is_moe = parse_params_from_repo(dg["repo_id"])
        bm = get_benchmark_override(dg["repo_id"], dg["quant"], total_ram_gb=ram_gb, bw_gbps=bw_gbps)
        eff_size = float(bm["active_gb"]) if bm else float(dg["size_gb"])
        eff_mm = float(bm["mmproj_metal_gb"]) if bm else float(dg["mmproj_gb"])
        fit = evaluate_quant_fit(
            eff_size,
            mmproj_gb=eff_mm,
            ctx=32768,
            budget_gb=cap,
            is_moe=is_moe,
            quality_score=int(bm["quality"]) if bm else get_quant_quality(dg["quant"]),
            total_params_b=tot_b,
            active_params_b=act_b,
        )
        if bm and bm["benchmark_rank"] == 1 and ram_gb >= 20.0:
            fit["est_tps"] = bm["est_tps"]
            fit["verdict"] = "ok"
            fit["scores"]["composite"] = max(int(fit["scores"]["composite"]), 96)
        elif bm and bm["benchmark_rank"] == 2 and ram_gb >= 20.0:
            fit["est_tps"] = bm["est_tps"]
            fit["verdict"] = "ok"
            fit["scores"]["composite"] = max(int(fit["scores"]["composite"]), 90)
        elif bm:
            fit["est_tps"] = bm["est_tps"]
        rlow = dg["repo_id"].lower()
        ucs = ["coding"] + (["vision"] if dg["has_vision"] else [])
        if "medgemma" in rlow:
            ucs.extend(["medical", "gemma"])
        elif "gemma" in rlow:
            ucs.append("gemma")
        if any(k in rlow for k in ("mistral", "devstral", "ministral", "magistral")):
            ucs.append("mistral")
        size_lbl = f"{bm['active_gb']:.1f}G active" if bm else f"{dg['total_gb']:.1f}G"
        dl_entries.append({
            "tab": "Downloaded",
            "status": "downloaded",
            "loaded": False,
            "downloaded": True,
            "has_vision": dg["has_vision"],
            "provider": "local",
            "model": dg["repo_id"],
            "label": _pretty_model_label("", dg["repo_id"]),
            "repo_id": dg["repo_id"],
            "quant": dg["quant"],
            "verdict": fit["verdict"],
            "size_gb": eff_size,
            "size_str": size_lbl,
            "tps_str": f"~{fit['est_tps']:.0f} t/s" if fit["verdict"] != "over" else "tight",
            "id": f"local/{dg['repo_id']}:{dg['quant']}",
            "api_base": None,
            "ctx": 32768,
            "use_cases": ucs,
            "verified": True,
            "score_4d": fit["scores"]["composite"],
            "est_tps": fit["est_tps"],
            "benchmark_rank": bm["benchmark_rank"] if bm else 99,
            "action_kind": "instant_load",
            "badge": bm["badge"] if bm else "✓ ON DISK",
            "badge_style": bm["badge_style"] if bm else "cyan",
            "short_note": bm["note"] if bm else (f"Cached locally ({dg['total_gb']:.1f}G)" + (" · Vision" if dg["has_vision"] else "")),
            "meta": bm["note"] if bm else f"{dg['repo_id']}:{dg['quant']} · Downloaded on disk ({dg['total_gb']:.1f}G) — click to load on GPU",
        })
    dl_entries.sort(key=lambda e: (e.get("benchmark_rank", 99), 0 if e.get("verdict") != "over" else 1, -int(e.get("score_4d", 0)), -float(e.get("est_tps", 0))))
    entries.extend(dl_entries)

    # 3. Pre-tested verified models scored with 4D engine (Fit / Speed tok-s / Quality / Context)
    compat = get_compatibility_leaderboard(use_case="all", budget_gb=budget_gb, limit=50)
    for row in compat["rows"]:
        v = row["verdict"]
        dl_hits = dl_by_repo.get(row["repo_id"].lower(), [])
        dl_qs = [d["quant"] for d in dl_hits]
        live_hit = _model_matches_live(row["repo_id"], "", live_models)
        is_dl = bool(dl_hits) or bool(live_hit)
        bstyle = "green" if v == "ok" else ("cyan" if v == "mmap" else ("yellow" if v == "warn" else "red"))
        if live_hit:
            badge = f"● LOADED :{live_hit['port']}"
            bstyle = "green"
        elif is_dl:
            badge = f"✓ ON DISK · Fit {row['score_4d']}"
            bstyle = "cyan"
        elif v == "ok":
            badge = f"● Fit {row['score_4d']}"
        elif v == "warn":
            badge = f"◐ Fit {row['score_4d']}"
        elif v == "mmap":
            badge = f"◈ MMAP {row['score_4d']}"
        else:
            badge = f"↗ {row['best_target'].title()}"
        tps_s = f"~{row['est_tps']:.0f} t/s" if v != "over" else row["best_target"]
        caps = " · ".join(u.title() for u in row["use_cases"][:2])
        entries.append({
            "tab": "Pre-Tested",
            "status": "loaded" if live_hit else ("downloaded" if is_dl else "remote"),
            "loaded": bool(live_hit),
            "downloaded": is_dl,
            "downloaded_quants": dl_qs,
            "provider": "local" if v != "over" else row["best_target"],
            "model": row["repo_id"],
            "label": _pretty_model_label(row["alias"], row["repo_id"]),
            "repo_id": row["repo_id"],
            "quant": row["quant"],
            "verdict": v,
            "size_gb": row["size_gb"],
            "size_str": f"{row['size_gb']:.1f}G",
            "tps_str": tps_s,
            "id": f"{'local' if v != 'over' else row['best_target']}/{row['repo_id']}:{row['quant']}",
            "api_base": live_hit["api_base"] if live_hit else None,
            "ctx": row["ctx"],
            "use_cases": row["use_cases"],
            "verified": True,
            "score_4d": row["score_4d"],
            "est_tps": row["est_tps"],
            "action_kind": "quant_drilldown",
            "badge": badge,
            "badge_style": bstyle,
            "short_note": f"{row['params']} · {caps}" + (f" · cached: {', '.join(dl_qs[:2])}" if dl_qs else ""),
            "meta": row["tag"],
        })

    # Recently searched HuggingFace repos (if any)
    for r in _RECENT_HF_REPOS[:8]:
        entries.append({
            "tab": "HuggingFace",
            "status": "downloaded" if r["repo_id"].lower() in dl_by_repo else "remote",
            "loaded": bool(_model_matches_live(r["repo_id"], "", live_models)),
            "downloaded": r["repo_id"].lower() in dl_by_repo,
            "provider": "huggingface",
            "model": r["repo_id"],
            "label": _pretty_model_label("", r["repo_id"]),
            "repo_id": r["repo_id"],
            "quant": "HF GGUF",
            "size_str": "—",
            "tps_str": f"{r['downloads']//1000}K dl" if r["downloads"] >= 1000 else f"{r['downloads']} dl",
            "id": f"hf/{r['repo_id']}",
            "api_base": None,
            "ctx": 32768,
            "use_cases": ["moe"] if r.get("is_moe") else [],
            "verified": False,
            "score_4d": 0,
            "est_tps": 0.0,
            "action_kind": "quant_drilldown",
            "badge": "◆ HF",
            "badge_style": "cyan",
            "short_note": f"*{r['likes']} · pick quant",
            "meta": f"{r['repo_id']} · {r['downloads']:,} downloads · Enter to score quants",
        })

    # Remote GPU instant presets (Modal Serverless $30/mo free credits, RunPod On-Demand Auto-Reaper)
    remote_presets = [
        ("Remote GPU", "modal", "Modal · MedGemma 2 26B", "unsloth/medgemma-2-26B-A4B-it-GGUF", "UD-Q8_K_XL", "25.7G", "L40S 48G", 32768, ["medical", "vision", "gemma"], "↗ Modal", "cyan", "$30/mo free · 8-bit", "Serverless Modal L40S · near-lossless MedGemma 2 26B (zero idle cost)"),
        ("Remote GPU", "modal", "Modal · Qwen4 35B-A3B", "unsloth/Qwen4-35B-A3B-GGUF", "UD-Q4_K_XL", "22.4G", "L40S 48G", 32768, ["coding", "reasoning", "moe"], "↗ Modal", "cyan", "$30/mo free · per-sec", "Serverless Modal L40S · auto-scales to zero (0 idle cost)"),
        ("Remote GPU", "runpod", "RunPod · Qwen4 35B-A3B", "unsloth/Qwen4-35B-A3B-GGUF", "UD-Q5_K_M", "39.5G", "L40S 48G", 65536, ["coding", "reasoning", "moe"], "↗ RunPod", "magenta", "48GB · 64K ctx", "RunPod L40S/A40 · auto-reaper budget cap"),
        ("Remote GPU", "runpod", "RunPod · Qwen3 Coder 80B", "unsloth/Qwen3-Coder-Next-GGUF", "UD-IQ3_XXS", "38.0G", "L40S 48G", 65536, ["coding", "moe"], "↗ RunPod", "magenta", "80B/3B MoE", "SWE-Bench 70.6% · RunPod auto-reaper"),
        ("Remote GPU", "runpod", "RunPod · Mistral Small 4", "unsloth/Mistral-Small-4-119B-2603-GGUF", "UD-Q2_K_XL", "37.4G", "L40S 48G", 65536, ["coding", "reasoning", "vision", "moe", "mistral"], "↗ RunPod", "magenta", "119B/6B MoE", "Unified Mistral Small 4 119B · RunPod L40S 48GB"),
        ("Remote GPU", "runpod", "RunPod · Qwen4 122B", "unsloth/Qwen4-122B-A10B-GGUF", "UD-Q4_K_XL", "68.0G", "A100 80G", 65536, ["coding", "reasoning", "moe"], "↗ RunPod", "magenta", "122B/10B MoE", "RunPod A100/H100 80GB · auto-reaper"),
    ]
    for tab, prov, lbl, mod, q, sz_s, tps_s, ctx, ucs, badge, bstyle, snote, meta in remote_presets:
        qid = f":{q}" if q else ""
        entries.append({
            "tab": tab,
            "provider": prov,
            "model": mod,
            "label": lbl,
            "repo_id": mod if "/" in mod else "",
            "quant": q,
            "size_str": sz_s,
            "tps_str": tps_s,
            "id": f"{prov}/{mod}{qid}",
            "api_base": None,
            "ctx": ctx,
            "use_cases": ucs,
            "verified": True,
            "score_4d": 88,
            "est_tps": 60.0,
            "action_kind": "remote_preset",
            "badge": badge,
            "badge_style": bstyle,
            "short_note": snote,
            "meta": meta,
        })

    # User-added custom cloud models (any OpenAI-compatible LLM / Voice / Media endpoint)
    try:
        from localcoder.engine.remote_gpu import get_credential as _get_cred, list_custom_cloud_models as _list_custom
    except Exception:
        _get_cred = lambda _p: None  # noqa: E731
        _list_custom = lambda: []  # noqa: E731

    for cm in _list_custom():
        if cm.get("modality", "llm") != "llm":
            continue
        has_k = bool(_get_cred(str(cm.get("cred_slot") or cm.get("provider") or "")))
        entries.append({
            "tab": "Cloud API",
            "provider": cm.get("cred_slot") or cm.get("provider") or "custom",
            "model": cm["model"],
            "label": cm.get("name") or cm["model"],
            "repo_id": "",
            "quant": "Custom",
            "size_str": "cloud",
            "tps_str": "API",
            "id": cm["id"],
            "api_base": cm["api_base"],
            "ctx": 128000,
            "use_cases": ["coding", "custom"],
            "verified": True,
            "score_4d": 96,
            "est_tps": 90.0,
            "action_kind": "cloud_api",
            "badge": "★ CUSTOM" if has_k else "○ CUSTOM",
            "badge_style": "green" if has_k else "cyan",
            "short_note": cm["api_base"][:34],
            "meta": f"{cm['provider']}/{cm['model']} · {cm['api_base']}",
        })

    # Cloud API providers (OpenCode-style provider/model)
    for prov, info in CLOUD_PROVIDER_DEFAULTS.items():
        has_key = bool(os.environ.get(info["env_key"]) or _get_cred(prov))
        for mid, ctx, desc, ucs in info["models"]:
            short_lbl = mid.split("/")[-1].replace("-20250514", "").replace("-", " ").title()
            entries.append({
                "tab": "Cloud API",
                "provider": prov,
                "model": mid,
                "label": f"{prov.title()} · {short_lbl}"[:28],
                "repo_id": "",
                "quant": f"{ctx//1000}K",
                "size_str": "cloud",
                "tps_str": "API",
                "id": f"{prov}/{mid}",
                "api_base": info["api_base"],
                "ctx": ctx,
                "use_cases": ucs,
                "verified": True,
                "score_4d": 95,
                "est_tps": 90.0,
                "action_kind": "cloud_api",
                "badge": "● KEY" if has_key else "○ KEY",
                "badge_style": "green" if has_key else "dim",
                "short_note": desc[:30],
                "meta": f"{prov}/{mid} · {ctx//1000}K ctx · {desc}",
            })
    return entries
