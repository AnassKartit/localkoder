---
name: lovable-web-builder
description: >-
  Build professional Lovable-grade multi-file websites, SaaS landing pages, and
  full-stack local apps with placeholder-first architecture, ONE single-swap
  local AI media batch (FLUX.2 images + LTX-2.5 I2VA looping hero video +
  ACE-Step audio), and live /preview/ auto-refresh with HTTP Range streaming.
---

# Lovable-Grade Offline Website & Full-Stack App Skill

1. **Placeholder-First Build (LLM Hot, 0 GPU Swaps)**:
   - Write clean multi-file `index.html`, `styles.css`, and `app.js` (or full-stack
     app files) referencing deterministic relative media paths:
     `media/hero.png`, `media/hero.mp4`, `media/card_1.png`, `media/ambient.wav`.
   - Always embed looping hero video with a poster fallback:
     `<video autoplay loop muted playsinline poster="media/hero.png"><source src="media/hero.mp4" type="video/mp4"></video>`.
   - `lk web` serves `/preview/index.html` with full HTTP `206 Partial Content`
     Range streaming and auto-refreshes the split preview pane (with Desktop /
     Tablet / Mobile viewport toggles) after every file write!
2. **ONE Single-Swap Cohesive Media Batch**:
   - Issue a single `lk_generate_media` / `generate_media` call with a unified
     `style_prefix` and `items[]` batch, chaining the hero image via
     `source_image: "media/hero.png"` into `media/hero.mp4` (`LTX-2.5 I2VA`).
   - All assets finish in one GPU swap and the live preview updates automatically.
3. **Full-Stack Dev Server Preview**:
   - For Node/Vite/Next.js/FastAPI apps, boot the dev server via
     `start_preview_server(kind="dev", command=..., port=...)` so the running
     full-stack app appears live right beside the chat.
