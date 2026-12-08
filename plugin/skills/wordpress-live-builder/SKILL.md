---
name: wordpress-live-builder
description: >-
  Connect to ANY live WordPress site (real hosting, staging, LocalWP, Docker,
  or local Playground) via WordPress REST/MCP tools, upload locally generated
  AI images/videos (FLUX.2 / LTX-2.5 I2VA) into the Media Library, build real
  Gutenberg block pages, and customize styles live.
---

# Live WordPress AI Builder Skill (REST + MCP)

Use this skill whenever the user wants to build, redesign, or customize a
**real WordPress website** with live media uploads, Gutenberg pages, and CSS
customization from Antigravity, Claude Desktop, Claude Code, Codex, or `lk web`.

## Workflow

1. **Connect or Inspect WordPress**:
   - Call `lk_wp_site_info` (or `wp_site_info` inside `lk web`) to inspect the
     connected WordPress site's active theme, existing pages, posts, and media.
   - If no site is connected yet, ask the user for their WordPress URL,
     username, and **Application Password** (WordPress Admin → Users → Profile
     → Application Passwords) and call `lk_wp_connect`, OR boot an optional
     zero-MySQL local WordPress preview in `lk web` (`start_preview_server(kind="wordpress")`).
2. **Generate All Visuals & Looping Hero Video in ONE GPU Swap**:
   - Call `lk_generate_media` (or `generate_media`) ONCE with a shared
     `style_prefix` and an `items[]` batch generating the hero PNG, exhibit/card
     images, ambient audio, and chaining `source_image` into an `LTX-2.5 I2VA`
     looping hero `.mp4`.
3. **Upload Local AI Media to WordPress Media Library**:
   - Call `lk_wp_upload_media(path=..., alt_text=..., title=...)` for each
     generated asset to receive live WordPress attachment IDs and `source_url`s.
4. **Build & Publish Live Gutenberg Block Pages**:
   - Call `lk_wp_upsert_page(title=..., slug="home", set_front_page=true, content=...)`
     using real Gutenberg block comments (`<!-- wp:cover -->`,
     `<!-- wp:video -->`, `<!-- wp:columns -->`, `<!-- wp:buttons -->`)
     referencing the live WordPress media URLs returned in step 3.
5. **Customize Site Branding & Global CSS Live**:
   - Call `lk_wp_update_site(title=..., description=..., custom_css=...)` to
     update the site title, tagline, and dark/custom CSS immediately.
   - Inside `lk web`, the split Live Preview pane auto-refreshes after every
     live WordPress write so the user sees the real site update side-by-side!
