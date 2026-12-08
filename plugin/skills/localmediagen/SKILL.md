---
name: localmediagen
description: >-
  GPU-safe local + remote AI image, Image-to-Video (LTX-2.5 I2VA), music, and
  SFX orchestration with Safe GPU Swap (evict -> single-swap batch -> wipe ->
  reload), on-device hardware/quant ETA calibration, per-task model defaults,
  and optional Laya-MLX / Kev System-One routing. Works in Antigravity, Claude
  Code, Codex CLI, OpenCode, and Cursor via the `lk mcp serve` server.
---

# LocalMediaGen Orchestrator Skill

Use this skill whenever the user wants to generate images, animate images into
videos ("make it move" / Image-to-Video), create audio/music/SFX, or build a
rich visual page/game **100% offline on local Apple Silicon** (or with automatic
Remote GPU overflow when VRAM/swap is tight).

## 1. Preflight & Onboarding (Per-Task Defaults + Calibrated ETAs)

1. Call `lk_gpu_status` to inspect:
   - Live `wired_gib`, `gpu_budget_gb`, and `swap_gib`
   - Currently loaded local LLMs (`loaded_local_llms`)
   - Saved `media_policy` (`ask`, `yolo`, `auto_smart`, `local_swap`, `remote_first`) and `models`
   - Calibrated on-device timings (`device_timings`)
2. If `media_policy.policy == "ask"` (first run / onboarding), call `lk_check_fit(task=...)` and present the user a concise choice showing **quant + peak GPU + calibrated ETA on this machine**, for example:
   - **Image**: `FLUX.2 Klein 4B (Q4 · 13.9G · ~1m 35s)` vs `FLUX.2 Klein 9B (Q4 · 15.8G · ~2m 55s)` vs `Remote GPU (0 Mac RAM · ~12s)`
   - **Image-to-Video (`video_i2v`)**: `LTX-2.5 22B Distilled (Q4 · 16.2G · ~2m 20s)` vs `Remote Wan 2.2 / LTX-2.3 (~35s)`
   - **Music / SFX**: `ACE-Step 1.5 Turbo (~38s)` / `SA3 Small SFX (~16s)`
   Offer to save their choices + switch to `yolo` (auto-run without nagging) or `auto_smart` via `lk_set_media_defaults`.

## 2. Optimal Multi-Asset Strategy (Viral Offline Demo Pattern)

Never swap the GPU N times for N assets! Always run the **3-Phase Placeholder-First Single-Swap Pipeline**:

1. **Phase 1 — Build while LLM is hot (0 GPU swaps)**:
   - Write `index.html`, CSS, JS, or game code referencing deterministic paths:
     - `media/hero.png` (poster / fallback image)
     - `media/hero.mp4` (`<video autoplay loop muted playsinline poster="media/hero.png">`)
     - `media/card_1.png`, `media/card_2.png`
     - `media/ambient.wav` (`<audio>` toggle)
2. **Phase 2 — ONE Single-Swap Chained Batch (`lk_generate_media`)**:
   - Pass a shared `style_prefix` (style bible locking lighting, lens, palette) AND an `items` array containing ALL images, audio, and the chained I2V video!
   - `openlocal-media` runs `images → sfx → music → videos` sequentially inside **ONE GPU swap**, so a `video` item can directly set `source_image: "media/hero.png"` to animate the hero image generated seconds earlier in the SAME batch!
   ```json
   {
     "style_prefix": "Ultra-realistic deep-ocean public aquarium photography, bioluminescent cyan caustics, crystal-clear glass refraction, Kodak Vision3 500T color grade",
     "items": [
       {"kind": "image", "filename": "media/aquarium_hero.png", "prompt": "Wide panoramic coral reef tank with iridescent mandarin fish and school of neon tetras"},
       {"kind": "image", "filename": "media/jellyfish_card.png", "prompt": "Glowing translucent moon jellyfish drifting in cobalt blue water"},
       {"kind": "music", "filename": "media/ocean_ambient.wav", "prompt": "Calm underwater ethereal ambient synth pad with gentle bubble textures, 90 BPM"},
       {"kind": "video", "filename": "media/aquarium_hero.mp4", "source_image": "media/aquarium_hero.png", "seconds": 3, "prompt": "Slow cinematic camera glide as colorful reef fish swim gracefully through shimmering underwater light rays"}
     ]
   }
   ```
3. **Phase 3 — Auto-Wipe & Auto-Reload**:
   - `lk_generate_media` automatically evicts the local LLM, runs the entire batch, auto-wipes multi-GB HuggingFace diffusion caches, reloads the local LLM, and records measured timings into `~/.localcoder/device_timings.json` so every future ETA gets sharper!

## 3. Optional System-One Decision Router (Laya-MLX vs Kev)

- **Default (`router: "none"`)**: Built-in 0-MB RAM GPU/quant/swap heuristic (`<0.1 ms`).
- **Laya-MLX (`router: "laya_mlx"`, ~322M–421M encoder)**: ~0.4 GB RAM, ~15–40 ms single forward pass — ideal always-on router on 24 GB Apple Silicon alongside a 27B LLM!
- **Kev (`router: "kev"`, `/v1/systemone`, 0.8B / 4B)**: Use **Kev 0.8B** (~0.6 GB) on 24 GB Macs, or **Kev 4B** (~2.8 GB) on 32 GB+ Macs / pre-LLM routing.
- Configure anytime with `lk_set_media_defaults(policy="auto_smart", router="laya_mlx", router_url="http://127.0.0.1:8090")`.
