#!/usr/bin/env python3
"""Generate ultra-clean, high-readability Google DeepMind-style editorial benchmark scorecards (2x Retina PNG)
and the public global shareable benchmark dashboard (benchmarks/index.html).

Design rules:
  - 1080px logical canvas (2160px @ 2x) with large 18-20px tabular numbers so every chart is crisp on X/mobile.
  - Strict 1-value-per-cell discipline (no text walls or multi-line prose inside cells).
  - Signature soft-blue winner column matching the Gemini 2.5 Pro editorial style.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "assets" / "benchmarks"
BENCH_DIR = ROOT / "benchmarks"

COMMON_CSS = """
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    background: #ffffff;
    color: #1f2328;
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "SF Pro Display", "Helvetica Neue", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
  }
  .canvas {
    width: 1080px;
    margin: 0 auto;
    padding: 44px 48px 38px;
    background: #ffffff;
  }
  .doc-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    margin-bottom: 28px;
    gap: 16px;
  }
  .doc-eyebrow {
    font-size: 12.5px;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #1a73e8;
    margin-bottom: 6px;
  }
  .doc-title {
    font-size: 28px;
    font-weight: 600;
    letter-spacing: -0.028em;
    color: #111827;
    line-height: 1.16;
  }
  .hw-pill {
    flex-shrink: 0;
    font-size: 12.5px;
    font-weight: 500;
    color: #3c4043;
    background: #f8f9fa;
    border: 1px solid #dadce0;
    border-radius: 999px;
    padding: 7px 14px;
    white-space: nowrap;
  }
  .hw-pill strong { color: #111827; font-weight: 600; }

  table.dm {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    table-layout: fixed;
  }
  table.dm col.c-bench { width: 25.5%; }
  table.dm col.c-sub   { width: 11.5%; }
  table.dm col.c-hero  { width: 14.6%; }
  table.dm col.c-comp  { width: 12.1%; }

  table.dm thead th {
    vertical-align: top;
    text-align: left;
    padding: 18px 14px 16px;
    border-bottom: 1px solid #dadce0;
    font-weight: 500;
    color: #202124;
  }
  table.dm thead th.th-bench {
    padding-left: 0;
    vertical-align: bottom;
    font-size: 13px;
    font-weight: 500;
    color: #5f6368;
  }
  table.dm thead th.th-sub { vertical-align: bottom; }

  .col-name {
    font-size: 16.5px;
    font-weight: 600;
    color: #181a1f;
    line-height: 1.24;
    letter-spacing: -0.015em;
  }
  .col-meta {
    margin-top: 4px;
    font-size: 12px;
    font-weight: 400;
    color: #6b7280;
    line-height: 1.25;
  }

  /* Signature soft-blue winner column */
  table.dm thead th.hero {
    background: #edf4ff;
    border-top: 1.5px solid #a8c7fa;
    border-left: 1.5px solid #a8c7fa;
    border-right: 1.5px solid #a8c7fa;
    border-top-left-radius: 14px;
    border-top-right-radius: 14px;
    border-bottom: 1px solid #d2e3fc;
  }
  table.dm thead th.hero .col-name { color: #0b3c8a; }
  table.dm tbody td.hero {
    background: #edf4ff;
    border-left: 1.5px solid #a8c7fa;
    border-right: 1.5px solid #a8c7fa;
  }
  table.dm tbody tr.last-row td.hero {
    border-bottom: 1.5px solid #a8c7fa;
    border-bottom-left-radius: 14px;
    border-bottom-right-radius: 14px;
  }

  table.dm tbody td {
    padding: 16px 14px;
    vertical-align: middle;
    color: #1f2328;
    border-bottom: 1px solid #e8eaed;
  }
  table.dm tbody tr.sub-row td {
    padding-top: 12px;
    padding-bottom: 12px;
    border-bottom: 1px solid #f1f3f4;
  }
  table.dm tbody tr.sub-row td.hero { border-bottom: 1px solid #dce8fc; }
  table.dm tbody tr.group-end td { border-bottom: 1px solid #dfe3e8; }
  table.dm tbody tr.group-end td.hero { border-bottom: 1px solid #cde0fc; }
  table.dm tbody tr.last-row td { border-bottom: 1px solid #dadce0; }
  table.dm tbody tr.last-row td.hero { border-bottom: 1.5px solid #a8c7fa; }

  td.td-bench {
    padding-left: 0 !important;
    padding-right: 10px !important;
    vertical-align: middle !important;
  }
  .b-cat {
    font-size: 12px;
    font-weight: 500;
    color: #6b7280;
    margin-bottom: 3px;
    line-height: 1.2;
  }
  .b-name {
    font-size: 16.5px;
    font-weight: 500;
    color: #111827;
    line-height: 1.24;
    letter-spacing: -0.01em;
  }

  td.td-sub {
    text-align: right;
    padding-right: 16px !important;
    padding-left: 4px !important;
    font-size: 12.5px;
    color: #6b7280;
    line-height: 1.25;
  }

  .v {
    font-size: 18.5px;
    font-weight: 400;
    color: #202124;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.015em;
    white-space: nowrap;
  }
  .v.win { font-weight: 700; color: #0f172a; }
  .v.ok  { font-weight: 700; color: #0b3c8a; }
  .v.bad { font-size: 15px; font-weight: 500; color: #b3261e; }
  .v.dim { font-size: 14px; font-weight: 400; color: #9aa0a6; }
  .v.dash { font-size: 18px; color: #d1d5db; }

  .sub-v {
    margin-top: 3px;
    font-size: 12px;
    color: #5f6368;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }

  .foot {
    margin-top: 20px;
    padding-top: 14px;
    border-top: 1px solid #e8eaed;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12px;
    color: #6b7280;
  }
  .foot strong { color: #374151; font-weight: 600; }
"""


HARNESS_HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>LocalKoder v1.0 — MacBook Pro M4 Pro 24 GB Benchmark</title>
<style>{COMMON_CSS}</style>
</head>
<body>
<div class="canvas" id="card">
  <div class="doc-head">
    <div>
      <div class="doc-eyebrow">Empirical Benchmark · Single 24 GB Laptop · $0 Cloud</div>
      <div class="doc-title">Local AI Harnesses on MacBook Pro M4 Pro</div>
    </div>
    <div class="hw-pill"><strong>24 GB M4 Pro</strong> · Qwen4-35B-A3B · 0 panics</div>
  </div>

  <table class="dm">
    <colgroup>
      <col class="c-bench" />
      <col class="c-sub" />
      <col class="c-hero" />
      <col class="c-comp" />
      <col class="c-comp" />
      <col class="c-comp" />
      <col class="c-comp" />
    </colgroup>
    <thead>
      <tr>
        <th class="th-bench">Benchmark</th>
        <th class="th-sub"></th>
        <th class="hero">
          <div class="col-name">LocalKoder</div>
          <div class="col-meta">v1.0 · Python</div>
        </th>
        <th>
          <div class="col-name">Pi</div>
          <div class="col-meta">0.75.5 · Node</div>
        </th>
        <th>
          <div class="col-name">Pi-Rust</div>
          <div class="col-meta">0.1.23 · Rust</div>
        </th>
        <th>
          <div class="col-name">Qwen Code</div>
          <div class="col-meta">0.29.7 · Node</div>
        </th>
        <th>
          <div class="col-name">OpenCode</div>
          <div class="col-meta">2.0.32</div>
        </th>
      </tr>
    </thead>
    <tbody>
      <!-- 1. Footprint -->
      <tr class="sub-row">
        <td class="td-bench" rowspan="2">
          <div class="b-cat">System footprint</div>
          <div class="b-name">Idle RAM &amp; CPU</div>
        </td>
        <td class="td-sub">Idle RAM</td>
        <td class="hero"><div class="v win">39.5 MB</div></td>
        <td><div class="v">275 MB</div></td>
        <td><div class="v win">29.2 MB</div></td>
        <td><div class="v">322 MB</div></td>
        <td><div class="v">217 MB</div></td>
      </tr>
      <tr class="group-end">
        <td class="td-sub">Idle CPU</td>
        <td class="hero"><div class="v win">0.0%</div></td>
        <td><div class="v win">0.0%</div></td>
        <td><div class="v win">0.0%</div></td>
        <td><div class="v">0.65%</div></td>
        <td><div class="v">0.38%</div></td>
      </tr>

      <!-- 2. Native GPU Awareness & Swap -->
      <tr class="group-end">
        <td class="td-bench">
          <div class="b-cat">Hardware &amp; VRAM safety</div>
          <div class="b-name">Native GPU Probe + Swap</div>
        </td>
        <td class="td-sub">3-part test</td>
        <td class="hero">
          <div class="v win">3 / 3</div>
          <div class="sub-v">65.4s swap</div>
        </td>
        <td><div class="v dim">no GPU</div></td>
        <td><div class="v dim">no GPU</div></td>
        <td><div class="v dim">no GPU</div></td>
        <td><div class="v dim">no GPU</div></td>
      </tr>

      <!-- 3. Context Bloat -->
      <tr class="sub-row">
        <td class="td-bench" rowspan="2">
          <div class="b-cat">Context efficiency</div>
          <div class="b-name">Turn-1 Prompt</div>
        </td>
        <td class="td-sub">16K tokens</td>
        <td class="hero"><div class="v win">1,365</div></td>
        <td><div class="v">1,586</div></td>
        <td><div class="v">2,472</div></td>
        <td><div class="v bad">16.8K</div></td>
        <td><div class="v bad">21.6K</div></td>
      </tr>
      <tr class="group-end">
        <td class="td-sub">32K prefill</td>
        <td class="hero"><div class="v win">15.6s</div></td>
        <td><div class="v">24.5s</div></td>
        <td><div class="v">23.7s</div></td>
        <td><div class="v bad">206s</div></td>
        <td><div class="v bad">~305s</div></td>
      </tr>

      <!-- 4. Coding -->
      <tr class="sub-row">
        <td class="td-bench" rowspan="2">
          <div class="b-cat">Agentic coding</div>
          <div class="b-name">TTLCache + Pytest</div>
        </td>
        <td class="td-sub">16K ctx</td>
        <td class="hero"><div class="v win">78.8s</div></td>
        <td><div class="v win">62.0s</div></td>
        <td><div class="v">215s</div></td>
        <td><div class="v bad">HTTP 400</div></td>
        <td><div class="v bad">HTTP 400</div></td>
      </tr>
      <tr class="group-end">
        <td class="td-sub">32K ctx</td>
        <td class="hero"><div class="v">111s</div></td>
        <td><div class="v">89.6s</div></td>
        <td><div class="v win">70.7s</div></td>
        <td><div class="v">391s</div></td>
        <td><div class="v bad">timeout</div></td>
      </tr>

      <!-- 5. 5-Modality Switching -->
      <tr class="group-end">
        <td class="td-bench">
          <div class="b-cat">Multi-modal GPU switching</div>
          <div class="b-name">5-Modality Game Studio</div>
        </td>
        <td class="td-sub">5 modalities</td>
        <td class="hero">
          <div class="v win">5 / 5</div>
          <div class="sub-v">93.8G wiped</div>
        </td>
        <td><div class="v dim">0 / 5</div></td>
        <td><div class="v dim">0 / 5</div></td>
        <td><div class="v dim">0 / 5</div></td>
        <td><div class="v dim">0 / 5</div></td>
      </tr>

      <!-- 6. 3D Blender -->
      <tr class="group-end">
        <td class="td-bench">
          <div class="b-cat">3D tool orchestration</div>
          <div class="b-name">Live Blender 5.3 MCP</div>
        </td>
        <td class="td-sub">16K ctx</td>
        <td class="hero">
          <div class="v win">PASS</div>
          <div class="sub-v">238s</div>
        </td>
        <td><div class="v bad">timeout</div></td>
        <td><div class="v dim">no MCP</div></td>
        <td><div class="v bad">ctx fail</div></td>
        <td><div class="v bad">HTTP 400</div></td>
      </tr>

      <!-- 7. Realtime Voice -->
      <tr class="group-end">
        <td class="td-bench">
          <div class="b-cat">Local telephony &amp; voice</div>
          <div class="b-name">Realtime Voice ($0/min)</div>
        </td>
        <td class="td-sub">LLM / PCM</td>
        <td class="hero">
          <div class="v win">2.1s</div>
          <div class="sub-v">24 kHz PCM</div>
        </td>
        <td><div class="v dim">no voice</div></td>
        <td><div class="v dim">no voice</div></td>
        <td><div class="v dim">no voice</div></td>
        <td><div class="v dim">no voice</div></td>
      </tr>

      <!-- 8. Studio Pro -->
      <tr class="last-row">
        <td class="td-bench">
          <div class="b-cat">Local intelligence &amp; RAG</div>
          <div class="b-name">Eval &amp; FTS5 RAG Query</div>
        </td>
        <td class="td-sub">Eval / RAG</td>
        <td class="hero">
          <div class="v win">85.3 · 9.5ms</div>
        </td>
        <td><div class="v dash">—</div></td>
        <td><div class="v dash">—</div></td>
        <td><div class="v dash">—</div></td>
        <td><div class="v dash">—</div></td>
      </tr>
    </tbody>
  </table>

  <div class="foot">
    <span><strong>MacBook Pro M4 Pro 24 GB</strong> · macOS 26.5 · stock Metal cap (17.8 GB) · Raw JSON: <code>benchmarks/macbook_m4_pro_24gb.json</code></span>
    <span>github.com/AnassKartit/localkoder</span>
  </div>
</div>
</body>
</html>
"""


ECOSYSTEM_HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Ecosystem Comparison — GPU-Aware Multi-Modal Coding Harness</title>
<style>{COMMON_CSS}
  table.dm col.c-bench {{ width: 28.0%; }}
  table.dm col.c-hero  {{ width: 15.0%; }}
  table.dm col.c-comp  {{ width: 11.4%; }}
  .v {{ font-size: 17.5px; }}
  .col-name {{ font-size: 15.5px; }}
</style>
</head>
<body>
<div class="canvas" id="card">
  <div class="doc-head">
    <div>
      <div class="doc-eyebrow">GitHub Open-Source Ecosystem · 2026</div>
      <div class="doc-title">GPU-Aware Multi-Modal Coding Harness Comparison</div>
    </div>
    <div class="hw-pill"><strong>8 CLIs Benchmarked Live</strong> · M4 Pro 24 GB</div>
  </div>

  <table class="dm">
    <colgroup>
      <col class="c-bench" />
      <col class="c-hero" />
      <col class="c-comp" />
      <col class="c-comp" />
      <col class="c-comp" />
      <col class="c-comp" />
      <col class="c-comp" />
    </colgroup>
    <thead>
      <tr>
        <th class="th-bench">Native Capability</th>
        <th class="hero">
          <div class="col-name">LocalKoder</div>
          <div class="col-meta">v1.0 · OSS</div>
        </th>
        <th>
          <div class="col-name">OpenCode</div>
          <div class="col-meta">2.0.32</div>
        </th>
        <th>
          <div class="col-name">Qwen Code</div>
          <div class="col-meta">0.29.7</div>
        </th>
        <th>
          <div class="col-name">Pi / Rust</div>
          <div class="col-meta">0.75 / 0.1</div>
        </th>
        <th>
          <div class="col-name">Aider /<br/>Goose</div>
          <div class="col-meta">Local CLI</div>
        </th>
        <th>
          <div class="col-name">Claude /<br/>Codex</div>
          <div class="col-meta">Frontier</div>
        </th>
      </tr>
    </thead>
    <tbody>
      <tr class="group-end">
        <td class="td-bench">
          <div class="b-cat">Live MacBook measurement</div>
          <div class="b-name">Idle RAM Footprint</div>
        </td>
        <td class="hero"><div class="v win">39.5 MB</div></td>
        <td><div class="v">217 MB</div></td>
        <td><div class="v">322 MB</div></td>
        <td><div class="v">29–275 MB</div></td>
        <td><div class="v dim">external</div></td>
        <td><div class="v">151–230 MB</div></td>
      </tr>
      <tr class="group-end">
        <td class="td-bench">
          <div class="b-cat">Hardware introspection</div>
          <div class="b-name">Metal / CUDA GPU Probe</div>
        </td>
        <td class="hero"><div class="v ok">✓ 19ms</div></td>
        <td><div class="v dim">no</div></td>
        <td><div class="v dim">no</div></td>
        <td><div class="v dim">no</div></td>
        <td><div class="v dim">no</div></td>
        <td><div class="v dim">no</div></td>
      </tr>
      <tr class="group-end">
        <td class="td-bench">
          <div class="b-cat">Quant intelligence</div>
          <div class="b-name">4D Local Quant Ranker</div>
        </td>
        <td class="hero"><div class="v ok">✓ 16ms</div></td>
        <td><div class="v dim">no</div></td>
        <td><div class="v dim">no</div></td>
        <td><div class="v dim">no</div></td>
        <td><div class="v dim">no</div></td>
        <td><div class="v dim">no</div></td>
      </tr>
      <tr class="group-end">
        <td class="td-bench">
          <div class="b-cat">Anti-panic orchestration</div>
          <div class="b-name">Built-In Safe GPU Swap</div>
        </td>
        <td class="hero"><div class="v ok">✓ 1.6s ↓</div></td>
        <td><div class="v dim">no</div></td>
        <td><div class="v dim">no</div></td>
        <td><div class="v dim">plugin*</div></td>
        <td><div class="v dim">no</div></td>
        <td><div class="v dim">no</div></td>
      </tr>
      <tr class="group-end">
        <td class="td-bench">
          <div class="b-cat">Local generative media</div>
          <div class="b-name">Image · Video · Audio</div>
        </td>
        <td class="hero"><div class="v ok">✓ 5 / 5</div></td>
        <td><div class="v dim">code only</div></td>
        <td><div class="v dim">code only</div></td>
        <td><div class="v dim">code only</div></td>
        <td><div class="v dim">code only</div></td>
        <td><div class="v dim">code only</div></td>
      </tr>
      <tr class="group-end">
        <td class="td-bench">
          <div class="b-cat">Spatial authoring</div>
          <div class="b-name">Live 3D Blender Bridge</div>
        </td>
        <td class="hero"><div class="v ok">✓ Native</div></td>
        <td><div class="v dim">MCP fail</div></td>
        <td><div class="v dim">MCP only</div></td>
        <td><div class="v dim">ext. only</div></td>
        <td><div class="v dim">no</div></td>
        <td><div class="v dim">MCP only</div></td>
      </tr>
      <tr class="group-end">
        <td class="td-bench">
          <div class="b-cat">Conversational telephony</div>
          <div class="b-name">Local Realtime Voice ($0)</div>
        </td>
        <td class="hero"><div class="v ok">✓ 2.1s</div></td>
        <td><div class="v dim">no</div></td>
        <td><div class="v dim">no</div></td>
        <td><div class="v dim">no</div></td>
        <td><div class="v dim">STT only</div></td>
        <td><div class="v dim">STT only</div></td>
      </tr>
      <tr class="last-row">
        <td class="td-bench">
          <div class="b-cat">Total native score</div>
          <div class="b-name">GPU-Aware Readiness</div>
        </td>
        <td class="hero"><div class="v win">8 / 8</div></td>
        <td><div class="v dim">0 / 8</div></td>
        <td><div class="v dim">0 / 8</div></td>
        <td><div class="v dim">1 / 8</div></td>
        <td><div class="v dim">0 / 8</div></td>
        <td><div class="v dim">0 / 8</div></td>
      </tr>
    </tbody>
  </table>

  <div class="foot">
    <span>*External CUDA plugin <code>vhotseat</code> adds VRAM swap to Pi separately (no Apple Silicon Metal guard). Also tested: Copilot CLI (811 MB).</span>
    <span>github.com/AnassKartit/localkoder</span>
  </div>
</div>
</body>
</html>
"""


QUANT_HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Qwen4-35B-A3B Quantization Showdown on 24 GB M4 Pro</title>
<style>{COMMON_CSS}
  table.dm col.c-bench {{ width: 22.5%; }}
  table.dm col.c-sub   {{ width: 9.0%; }}
  table.dm col.c-hero  {{ width: 15.5%; }}
  table.dm col.c-comp  {{ width: 13.25%; }}
  .col-name {{ white-space: nowrap; }}
</style>
</head>
<body>
<div class="canvas" id="card">
  <div class="doc-head">
    <div>
      <div class="doc-eyebrow">24 GB Apple Silicon · Metal Cap 17.8 GB</div>
      <div class="doc-title">Qwen4-35B-A3B: Why UD-Q2_K_XL Wins #1</div>
    </div>
    <div class="hw-pill"><strong>M4 Pro 24 GB</strong> · 273 GB/s · Stock Cap</div>
  </div>

  <table class="dm">
    <colgroup>
      <col class="c-bench" />
      <col class="c-sub" />
      <col class="c-hero" />
      <col class="c-comp" />
      <col class="c-comp" />
      <col class="c-comp" />
      <col class="c-comp" />
    </colgroup>
    <thead>
      <tr>
        <th class="th-bench">Metric</th>
        <th class="th-sub"></th>
        <th class="hero">
          <div class="col-name">UD-Q2_K_XL</div>
          <div class="col-meta">llama.cpp · #1</div>
        </th>
        <th>
          <div class="col-name">UD-IQ3_XXS</div>
          <div class="col-meta">llama.cpp · #2</div>
        </th>
        <th>
          <div class="col-name">UD-Q3_K_XL</div>
          <div class="col-meta">llama.cpp · #3</div>
        </th>
        <th>
          <div class="col-name">oMLX 0.8.5</div>
          <div class="col-meta">oQ3e-MTP</div>
        </th>
        <th>
          <div class="col-name">Ollama</div>
          <div class="col-meta">0.40.16</div>
        </th>
      </tr>
    </thead>
    <tbody>
      <tr class="sub-row">
        <td class="td-bench" rowspan="2">
          <div class="b-cat">Memory footprint</div>
          <div class="b-name">Weights &amp; Swap Δ</div>
        </td>
        <td class="td-sub">Active</td>
        <td class="hero"><div class="v win">14.6 GiB</div></td>
        <td><div class="v">15.6 GiB</div></td>
        <td><div class="v">17.6 GiB</div></td>
        <td><div class="v">17.7 GB</div></td>
        <td><div class="v bad">36 GB</div></td>
      </tr>
      <tr class="group-end">
        <td class="td-sub">Swap Δ</td>
        <td class="hero"><div class="v win">+0.49 GiB</div></td>
        <td><div class="v">+1.62 GiB</div></td>
        <td><div class="v">+2.01 GiB</div></td>
        <td><div class="v bad">+6.02 GiB</div></td>
        <td><div class="v dash">—</div></td>
      </tr>

      <tr class="sub-row">
        <td class="td-bench" rowspan="3">
          <div class="b-cat">Throughput (tok/s)</div>
          <div class="b-name">Decode &amp; Prefill</div>
        </td>
        <td class="td-sub">Peak</td>
        <td class="hero"><div class="v win">37.9 t/s</div></td>
        <td><div class="v">27.8 t/s</div></td>
        <td><div class="v">22.8 t/s</div></td>
        <td><div class="v bad">HTTP 507</div></td>
        <td><div class="v bad">HTTP 500</div></td>
      </tr>
      <tr class="sub-row">
        <td class="td-sub">Coding</td>
        <td class="hero"><div class="v win">31.0 t/s</div></td>
        <td><div class="v">18.7 t/s</div></td>
        <td><div class="v">13.0 t/s</div></td>
        <td><div class="v bad">OOM kill</div></td>
        <td><div class="v bad">fail</div></td>
      </tr>
      <tr class="group-end">
        <td class="td-sub">Prefill</td>
        <td class="hero"><div class="v win">87–113 t/s</div></td>
        <td><div class="v">44–88 t/s</div></td>
        <td><div class="v">25–39 t/s</div></td>
        <td><div class="v dash">—</div></td>
        <td><div class="v dash">—</div></td>
      </tr>

      <tr class="group-end">
        <td class="td-bench">
          <div class="b-cat">4-task showdown</div>
          <div class="b-name">SVG · 3D · Py · TF</div>
        </td>
        <td class="td-sub">Pass rate</td>
        <td class="hero"><div class="v win">4 / 4</div></td>
        <td><div class="v win">4 / 4</div></td>
        <td><div class="v">3 / 4*</div></td>
        <td><div class="v bad">0 / 4</div></td>
        <td><div class="v bad">0 / 4</div></td>
      </tr>

      <tr class="group-end">
        <td class="td-bench">
          <div class="b-cat">Multimodal vision</div>
          <div class="b-name">Vision GPU Overhead</div>
        </td>
        <td class="td-sub">mmproj</td>
        <td class="hero"><div class="v win">0.0 GiB</div></td>
        <td><div class="v win">0.0 GiB</div></td>
        <td><div class="v win">0.0 GiB</div></td>
        <td><div class="v">0.83 GiB</div></td>
        <td><div class="v dash">—</div></td>
      </tr>

      <tr class="last-row">
        <td class="td-bench">
          <div class="b-cat">24 GB Mac recommendation</div>
          <div class="b-name">LocalKoder Rank</div>
        </td>
        <td class="td-sub">Default</td>
        <td class="hero"><div class="v ok">★ #1 Best</div></td>
        <td><div class="v">#2 (3-bit)</div></td>
        <td><div class="v dim">32 GB+</div></td>
        <td><div class="v dim">32 GB+</div></td>
        <td><div class="v dim">unsupported</div></td>
      </tr>
    </tbody>
  </table>

  <div class="foot">
    <span>*Q3_K_XL hits the 17.8 GB Metal ceiling (2.4× slower decode, 4.1× more swap). Zero kernel panics across 30+ runs.</span>
    <span>github.com/AnassKartit/localkoder</span>
  </div>
</div>
</body>
</html>
"""


def render_png(html_path: Path, png_path: Path) -> None:
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    tmp_full = png_path.with_suffix(".raw.png")
    subprocess.run(
        [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--force-device-scale-factor=2",
            "--window-size=1080,1900",
            "--hide-scrollbars",
            f"--screenshot={tmp_full}",
            f"file://{html_path}",
        ],
        check=True,
        capture_output=True,
    )
    from PIL import Image, ImageChops

    im = Image.open(tmp_full).convert("RGB")
    bg = Image.new("RGB", im.size, (255, 255, 255))
    diff = ImageChops.difference(im, bg)
    bbox = diff.getbbox()
    if bbox:
        bottom = min(im.height, bbox[3] + 76)
        im = im.crop((0, 0, im.width, bottom))
    im.save(png_path, optimize=True)
    tmp_full.unlink(missing_ok=True)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        (OUT_DIR / "harness_multimodal_scorecard.html", OUT_DIR / "harness_multimodal_scorecard.png", HARNESS_HTML),
        (OUT_DIR / "github_ecosystem_proof.html", OUT_DIR / "github_ecosystem_proof.png", ECOSYSTEM_HTML),
        (OUT_DIR / "qwen4_quant_scorecard.html", OUT_DIR / "qwen4_quant_scorecard.png", QUANT_HTML),
    ]
    for html_p, png_p, content in specs:
        html_p.write_text(content, encoding="utf-8")
        render_png(html_p, png_p)
        print(f"Rendered: {png_p} ({png_p.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
