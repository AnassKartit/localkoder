"""Live WordPress REST & MCP Agent Engine for LocalKoder.

Connects LocalKoder (and external MCP hosts: Antigravity, Claude Desktop/CLI,
Codex App/CLI) directly to ANY real WordPress site — production, staging,
LocalWP, Docker, or local WordPress Playground — using standard WordPress
Application Passwords (`chmod 0600` in `~/.localcoder/wordpress.json`).

Enables live agentic website building & customization:
  - Inspect site info, active theme, pages, posts, templates, and media
  - Upload local AI-generated images (FLUX.2), looping videos (LTX-2.5 I2VA),
    and audio (ACE-Step) straight into the WordPress Media Library
  - Create & update live Gutenberg block pages/posts and set the Home page
  - Customize Site Title, Tagline, and Global Styles / Custom CSS live
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

WP_CONFIG_PATH = Path.home() / ".localcoder" / "wordpress.json"


def _read_wp_cfg() -> dict[str, Any]:
    if not WP_CONFIG_PATH.is_file():
        return {}
    try:
        d = json.loads(WP_CONFIG_PATH.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _write_wp_cfg(data: dict[str, Any]) -> None:
    WP_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    WP_CONFIG_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(WP_CONFIG_PATH, 0o600)
    except Exception:
        pass


def get_wp_status() -> dict[str, Any]:
    """Return current WordPress connection metadata (never exposes app_password)."""
    cfg = _read_wp_cfg()
    url = str(cfg.get("site_url") or os.environ.get("WP_SITE_URL") or "").strip().rstrip("/")
    user = str(cfg.get("username") or os.environ.get("WP_USERNAME") or "").strip()
    has_pw = bool(cfg.get("app_password") or os.environ.get("WP_APP_PASSWORD"))
    return {
        "configured": bool(url and user and has_pw),
        "site_url": url,
        "username": user,
        "has_password": has_pw,
    }


def _wp_auth_headers(extra: dict[str, str] | None = None) -> tuple[str, dict[str, str]]:
    cfg = _read_wp_cfg()
    url = str(cfg.get("site_url") or os.environ.get("WP_SITE_URL") or "").strip().rstrip("/")
    user = str(cfg.get("username") or os.environ.get("WP_USERNAME") or "").strip()
    pw = str(cfg.get("app_password") or os.environ.get("WP_APP_PASSWORD") or "").strip()
    if not url:
        raise ValueError("WordPress site not connected. Call wp_connect(site_url, username, app_password) or configure WordPress in Keys & MCP.")
    hdrs: dict[str, str] = {"User-Agent": "LocalKoder-WP-MCP/0.5", "Accept": "application/json"}
    if user and pw:
        tok = base64.b64encode(f"{user}:{pw}".encode("utf-8")).decode("ascii")
        hdrs["Authorization"] = f"Basic {tok}"
    if extra:
        hdrs.update(extra)
    return url, hdrs


def _wp_request(
    endpoint: str,
    *,
    method: str = "GET",
    json_body: dict[str, Any] | None = None,
    raw_body: bytes | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    base_url, hdrs = _wp_auth_headers(extra_headers)
    ep = endpoint if endpoint.startswith("/") else "/" + endpoint
    full_url = f"{base_url}{ep}"
    data = raw_body
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(full_url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw) if raw.strip() else {}
            return {"ok": True, "status": resp.status, "data": parsed}
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:400]
        return {"ok": False, "status": e.code, "error": f"WordPress HTTP {e.code}: {err_body}"}
    except Exception as e:
        return {"ok": False, "error": f"WordPress request failed ({full_url}): {e}"}


def wp_connect(site_url: str, username: str, app_password: str, *, verify: bool = True) -> dict[str, Any]:
    """Connect and persist a live WordPress site (real site or local Playground/LocalWP) with chmod 0600."""
    clean_url = str(site_url or "").strip().rstrip("/")
    if not clean_url:
        return {"ok": False, "error": "Provide site_url (e.g. https://mysite.com or http://127.0.0.1:9400)."}
    if not re.match(r"^https?://", clean_url, re.IGNORECASE):
        clean_url = "https://" + clean_url
    clean_user = str(username or "").strip()
    clean_pw = str(app_password or "").strip()
    _write_wp_cfg({"site_url": clean_url, "username": clean_user, "app_password": clean_pw})
    if not verify:
        return {"ok": True, "site_url": clean_url, "username": clean_user, "verified": False}
    probe = _wp_request("/wp-json/wp/v2/users/me")
    if probe.get("ok"):
        me = probe.get("data") if isinstance(probe.get("data"), dict) else {}
        return {
            "ok": True,
            "verified": True,
            "site_url": clean_url,
            "username": me.get("name") or clean_user,
            "user_id": me.get("id"),
            "note": f"Connected to live WordPress at {clean_url} as {me.get('name') or clean_user}.",
        }
    # Fallback probe on /wp-json/ (some local setups allow public discovery before auth)
    root_probe = _wp_request("/wp-json/")
    if root_probe.get("ok"):
        rd = root_probe.get("data") if isinstance(root_probe.get("data"), dict) else {}
        return {
            "ok": True,
            "verified": False,
            "site_url": clean_url,
            "site_name": rd.get("name", ""),
            "warning": f"WordPress REST API reached ({rd.get('name', clean_url)}), but auth check returned: {probe.get('error')}",
        }
    return {"ok": False, "site_url": clean_url, "error": probe.get("error") or root_probe.get("error")}


def wp_site_info() -> dict[str, Any]:
    """Inspect connected WordPress site title, tagline, active theme, pages, posts, and media."""
    st = get_wp_status()
    if not st["site_url"]:
        return {"ok": False, "error": "WordPress not connected. Call wp_connect() or connect in Keys & MCP."}
    root = _wp_request("/wp-json/")
    pages = _wp_request("/wp-json/wp/v2/pages?per_page=20")
    posts = _wp_request("/wp-json/wp/v2/posts?per_page=10")
    themes = _wp_request("/wp-json/wp/v2/themes?status=active")
    media = _wp_request("/wp-json/wp/v2/media?per_page=10")
    rd = root.get("data") if isinstance(root.get("data"), dict) else {}
    active_theme = ""
    if themes.get("ok") and isinstance(themes.get("data"), list) and themes["data"]:
        t0 = themes["data"][0]
        active_theme = str((t0.get("name") or {}).get("rendered") or t0.get("stylesheet") or "")
    return {
        "ok": bool(root.get("ok") or pages.get("ok")),
        "site_url": st["site_url"],
        "name": rd.get("name", ""),
        "description": rd.get("description", ""),
        "active_theme": active_theme,
        "pages": [
            {"id": p.get("id"), "slug": p.get("slug"), "title": (p.get("title") or {}).get("rendered", ""), "status": p.get("status"), "link": p.get("link")}
            for p in (pages.get("data") if isinstance(pages.get("data"), list) else [])
        ],
        "posts": [
            {"id": p.get("id"), "slug": p.get("slug"), "title": (p.get("title") or {}).get("rendered", ""), "status": p.get("status"), "link": p.get("link")}
            for p in (posts.get("data") if isinstance(posts.get("data"), list) else [])
        ],
        "media": [
            {"id": m.get("id"), "title": (m.get("title") or {}).get("rendered", ""), "mime_type": m.get("mime_type"), "source_url": m.get("source_url")}
            for m in (media.get("data") if isinstance(media.get("data"), list) else [])
        ],
        "error": None if (root.get("ok") or pages.get("ok")) else (root.get("error") or pages.get("error")),
    }


def wp_list_content(post_type: str = "pages", limit: int = 20) -> dict[str, Any]:
    """List pages, posts, templates, or media from the live WordPress site."""
    pt = post_type.lower().strip()
    if pt not in ("pages", "posts", "media", "templates", "blocks"):
        pt = "pages"
    res = _wp_request(f"/wp-json/wp/v2/{pt}?per_page={max(1, min(50, int(limit)))}")
    if not res.get("ok"):
        return res
    rows = res.get("data") if isinstance(res.get("data"), list) else []
    out = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        title = r.get("title")
        t_str = title.get("rendered", "") if isinstance(title, dict) else str(title or "")
        out.append({
            "id": r.get("id"),
            "slug": r.get("slug", ""),
            "title": t_str,
            "status": r.get("status", ""),
            "link": r.get("link") or r.get("source_url") or "",
        })
    return {"ok": True, "post_type": pt, "items": out}


def wp_upload_media(file_path: Path, *, alt_text: str = "", title: str = "") -> dict[str, Any]:
    """Upload a local AI-generated image/video/audio file directly to WordPress Media Library."""
    if not file_path.is_file():
        return {"ok": False, "error": f"File not found: {file_path}"}
    ctype = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    if file_path.suffix.lower() == ".mp4":
        ctype = "video/mp4"
    elif file_path.suffix.lower() == ".webp":
        ctype = "image/webp"
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", file_path.name)
    res = _wp_request(
        "/wp-json/wp/v2/media",
        method="POST",
        raw_body=file_path.read_bytes(),
        extra_headers={
            "Content-Type": ctype,
            "Content-Disposition": f'attachment; filename="{safe_name}"',
        },
        timeout=90,
    )
    if not res.get("ok"):
        return res
    d = res.get("data") if isinstance(res.get("data"), dict) else {}
    mid = d.get("id")
    if mid and (alt_text or title):
        meta_upd: dict[str, Any] = {}
        if alt_text:
            meta_upd["alt_text"] = alt_text
        if title:
            meta_upd["title"] = title
        _wp_request(f"/wp-json/wp/v2/media/{mid}", method="POST", json_body=meta_upd)
    return {
        "ok": True,
        "id": mid,
        "source_url": d.get("source_url", ""),
        "mime_type": d.get("mime_type", ctype),
        "filename": safe_name,
        "link": d.get("link", ""),
    }


def wp_upsert_page(
    *,
    title: str,
    content: str,
    slug: str = "",
    page_id: int | None = None,
    status: str = "publish",
    post_type: str = "pages",
    set_front_page: bool = False,
) -> dict[str, Any]:
    """Create or update a live WordPress Gutenberg block page or post and optionally set as Home Page."""
    pt = "posts" if str(post_type).lower().strip() in ("post", "posts") else "pages"
    payload: dict[str, Any] = {
        "title": str(title or "").strip(),
        "content": str(content or ""),
        "status": str(status or "publish"),
    }
    if slug:
        payload["slug"] = re.sub(r"[^a-z0-9-]", "-", slug.lower()).strip("-")

    # If updating by slug when page_id is omitted, look up existing page first
    target_id = page_id
    if not target_id and payload.get("slug"):
        ex = _wp_request(f"/wp-json/wp/v2/{pt}?slug={urllib.parse.quote(payload['slug'])}&status=any")
        if ex.get("ok") and isinstance(ex.get("data"), list) and ex["data"]:
            target_id = ex["data"][0].get("id")

    ep = f"/wp-json/wp/v2/{pt}/{target_id}" if target_id else f"/wp-json/wp/v2/{pt}"
    res = _wp_request(ep, method="POST", json_body=payload)
    if not res.get("ok"):
        return res
    d = res.get("data") if isinstance(res.get("data"), dict) else {}
    pid = d.get("id")
    front_set = False
    if set_front_page and pt == "pages" and pid:
        sr = _wp_request("/wp-json/wp/v2/settings", method="POST", json_body={"show_on_front": "page", "page_on_front": int(pid)})
        front_set = bool(sr.get("ok"))
    return {
        "ok": True,
        "id": pid,
        "slug": d.get("slug", ""),
        "link": d.get("link", ""),
        "status": d.get("status", status),
        "updated_existing": bool(target_id),
        "set_as_front_page": front_set,
    }


def wp_update_site(
    *,
    title: str | None = None,
    description: str | None = None,
    front_page_id: int | None = None,
    custom_css: str | None = None,
) -> dict[str, Any]:
    """Customize live WordPress Site Title, Tagline, Static Front Page, and Global Styles CSS."""
    results: dict[str, Any] = {"ok": True}
    settings_body: dict[str, Any] = {}
    if title is not None:
        settings_body["title"] = str(title)
    if description is not None:
        settings_body["description"] = str(description)
    if front_page_id is not None:
        settings_body["show_on_front"] = "page"
        settings_body["page_on_front"] = int(front_page_id)
    if settings_body:
        r_set = _wp_request("/wp-json/wp/v2/settings", method="POST", json_body=settings_body)
        results["settings"] = r_set
        if not r_set.get("ok"):
            results["ok"] = False
            results["error"] = r_set.get("error")

    if custom_css is not None:
        # Discover active theme's global styles ID and patch styles.css cleanly
        th = _wp_request("/wp-json/wp/v2/themes?status=active")
        gs_id = None
        if th.get("ok") and isinstance(th.get("data"), list) and th["data"]:
            links = th["data"][0].get("_links") or {}
            gs_links = links.get("wp:user-global-styles") or []
            if gs_links and isinstance(gs_links[0], dict):
                href = str(gs_links[0].get("href") or "")
                m = re.search(r"/global-styles/(\d+)", href)
                if m:
                    gs_id = m.group(1)
        if gs_id:
            r_css = _wp_request(
                f"/wp-json/wp/v2/global-styles/{gs_id}",
                method="POST",
                json_body={"styles": {"css": str(custom_css)}},
            )
            results["global_styles"] = r_css
            if not r_css.get("ok"):
                results["ok"] = False
                results["error"] = r_css.get("error")
        else:
            results["global_styles_note"] = "Active theme did not expose wp:user-global-styles; apply CSS via theme style.css or customizer."
    return results
