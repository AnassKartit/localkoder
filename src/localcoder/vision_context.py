"""Multi-monitor, HiDPI/Retina, and Pixel-Budget Vision Context Engine for LocalCoder.

Solves 3 real-world problems for local 16K-context VLMs & computer-use agents on macOS:
1. Multi-monitor + multi-resolution awareness (Retina 2x + external 4K/ultrawide/1080p,
   different DPI scales and negative/offset monitor origins).
2. Patch-aligned pixel-budget compression (e.g. 2880x1800 Retina ~6,600 vision tokens ->
   768x476 q=72 JPEG ~460 vision tokens, 14x smaller, preserving exact click coordinate scaling!).
3. Sliding-window vision pruning (keeps ONLY the latest 1 image in messages[] so 20-turn
   browser/desktop loops never overflow a 16K local context).
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class MonitorInfo:
    index: int
    name: str
    pixel_w: int
    pixel_h: int
    logical_w: int
    logical_h: int
    scale: float
    origin_x: int = 0
    origin_y: int = 0
    is_main: bool = False


def detect_monitors() -> list[MonitorInfo]:
    """Detect all connected monitors, native/logical resolutions, DPI scales, and exact global origins on macOS."""
    monitors: list[MonitorInfo] = []
    # Fast path 1: macOS built-in JXA AppKit.NSScreen (exact origin_x/y, logical size, backingScaleFactor, 0 deps!)
    try:
        jxa = (
            "ObjC.import('AppKit'); "
            "var main = $.NSScreen.mainScreen; "
            "var arr = $.NSScreen.screens; var out = []; "
            "for (var i = 0; i < arr.count; i++) { "
            "  var s = arr.objectAtIndex(i); var f = s.frame; "
            "  var sc = s.backingScaleFactor; "
            "  var nm = ObjC.unwrap(s.localizedName) || ('Display ' + (i+1)); "
            "  out.push({index:i, name:nm, origin_x:Math.round(f.origin.x), origin_y:Math.round(f.origin.y), "
            "    logical_w:Math.round(f.size.width), logical_h:Math.round(f.size.height), "
            "    pixel_w:Math.round(f.size.width*sc), pixel_h:Math.round(f.size.height*sc), "
            "    scale:Math.round(sc*100)/100, is_main:(f.origin.x===0 && f.origin.y===0)}); "
            "} JSON.stringify(out);"
        )
        out = subprocess.check_output(
            ["osascript", "-l", "JavaScript", "-e", jxa],
            text=True,
            timeout=4,
            stderr=subprocess.DEVNULL,
        ).strip()
        parsed = json.loads(out)
        if isinstance(parsed, list) and parsed:
            return [MonitorInfo(**m) for m in parsed]
    except Exception:
        pass

    # Fast path 2: Built-in macOS system_profiler SPDisplaysDataType -json (zero dependencies)
    try:
        out = subprocess.check_output(
            ["system_profiler", "SPDisplaysDataType", "-json"],
            text=True,
            timeout=4,
            stderr=subprocess.DEVNULL,
        )
        data = json.loads(out)
        idx = 0
        for gpu in data.get("SPDisplaysDataType") or []:
            for disp in gpu.get("spdisplays_ndrvs") or []:
                name = str(disp.get("_name") or f"Display {idx + 1}")
                px_str = str(disp.get("_spdisplays_pixels") or disp.get("_spdisplays_resolution") or "")
                lg_str = str(disp.get("_spdisplays_resolution") or px_str)
                pm = re.findall(r"(\d+)\s*x\s*(\d+)", px_str)
                lm = re.findall(r"(\d+)\s*x\s*(\d+)", lg_str)
                pw, ph = (int(pm[0][0]), int(pm[0][1])) if pm else (1920, 1080)
                lw, lh = (int(lm[0][0]), int(lm[0][1])) if lm else (pw, ph)
                scale = round(pw / max(1, lw), 2)
                is_main = str(disp.get("spdisplays_main") or "").lower() in ("spdisplays_yes", "yes", "true")
                monitors.append(
                    MonitorInfo(
                        index=idx,
                        name=name,
                        pixel_w=pw,
                        pixel_h=ph,
                        logical_w=lw,
                        logical_h=lh,
                        scale=scale,
                        is_main=is_main or (idx == 0),
                    )
                )
                idx += 1
    except Exception:
        pass
    return monitors


def image_dimensions(path: str | Path) -> tuple[int, int]:
    """Read pixel (width, height) in 0.05ms using stdlib PNG/JPEG header parsing, falling back to sips/PIL."""
    import struct

    p = Path(path)
    try:
        with p.open("rb") as f:
            head = f.read(32)
            # PNG signature + IHDR chunk
            if len(head) >= 24 and head[:8] == b"\x89PNG\r\n\x1a\n":
                w, h = struct.unpack(">II", head[16:24])
                if w > 0 and h > 0:
                    return w, h
            # JPEG SOF marker scan
            if len(head) >= 2 and head[:2] == b"\xff\xd8":
                f.seek(2)
                while True:
                    marker_hdr = f.read(2)
                    if len(marker_hdr) < 2 or marker_hdr[0] != 0xFF:
                        break
                    marker = marker_hdr[1]
                    while marker == 0xFF:
                        b = f.read(1)
                        if not b:
                            break
                        marker = b[0]
                    if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                        seg = f.read(7)
                        if len(seg) == 7:
                            h, w = struct.unpack(">HH", seg[3:7])
                            if w > 0 and h > 0:
                                return w, h
                        break
                    ln_b = f.read(2)
                    if len(ln_b) < 2:
                        break
                    seg_len = struct.unpack(">H", ln_b)[0]
                    if seg_len < 2:
                        break
                    f.seek(seg_len - 2, 1)
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["/usr/bin/sips", "-g", "pixelWidth", "-g", "pixelHeight", str(p)],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        )
        mw = re.search(r"pixelWidth:\s*(\d+)", out)
        mh = re.search(r"pixelHeight:\s*(\d+)", out)
        if mw and mh:
            return int(mw.group(1)), int(mh.group(2))
    except Exception:
        pass
    try:
        from PIL import Image  # type: ignore

        with Image.open(str(p)) as im:
            return im.size
    except Exception:
        return (0, 0)


def estimate_vision_tokens(w: int, h: int, patch_stride: int = 28) -> int:
    """Estimate Qwen4/Qwen-VL merged-patch vision token count for an image of size w x h."""
    if w <= 0 or h <= 0:
        return 0
    return max(1, ((w + patch_stride - 1) // patch_stride) * ((h + patch_stride - 1) // patch_stride))


def compress_screenshot_for_context(
    image_path: str | Path,
    max_side: int = 768,
    quality: int = 72,
    patch_align: int = 28,
    monitor: MonitorInfo | None = None,
    logical_viewport: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Compress a screenshot to a patch-aligned JPEG for local 16K VLMs while preserving exact coordinate mapping.

    Keeps the original lossless PNG untouched on disk; writes a compact JPEG in a temp cache
    and returns exact click-mapping ratios (`model_to_orig_x/y`, `model_to_logical_x/y`, origin offset).
    """
    src = Path(image_path)
    if not src.is_file():
        return {"ok": False, "error": f"Image not found: {src}"}

    orig_w, orig_h = image_dimensions(src)
    if orig_w <= 0 or orig_h <= 0:
        return {"ok": False, "error": f"Could not read dimensions of {src}"}

    # Aspect-ratio-preserving scale down (never upscale), snapped to ViT patch_align (28px for Qwen4-VL)
    long_edge = max(orig_w, orig_h)
    # Give ultrawide / tall mobile screenshots slightly smarter budget without blowing up tokens
    aspect = long_edge / max(1, min(orig_w, orig_h))
    eff_max = min(1008, int(max_side * 1.25)) if aspect >= 2.1 else max_side

    ratio = min(1.0, eff_max / float(long_edge))
    raw_w = max(patch_align, int(round(orig_w * ratio)))
    raw_h = max(patch_align, int(round(orig_h * ratio)))
    tgt_w = max(patch_align, (raw_w // patch_align) * patch_align)
    tgt_h = max(patch_align, (raw_h // patch_align) * patch_align)

    cache_dir = Path(tempfile.gettempdir()) / "localcoder_vision_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_jpg = cache_dir / f"{src.stem}_{tgt_w}x{tgt_h}_q{quality}.jpg"

    compressed_ok = False
    try:
        subprocess.run(
            [
                "sips", "-s", "format", "jpeg",
                "-s", "formatOptions", str(quality),
                "-z", str(tgt_h), str(tgt_w),
                str(src), "--out", str(out_jpg),
            ],
            check=True,
            capture_output=True,
            timeout=6,
        )
        compressed_ok = out_jpg.is_file() and out_jpg.stat().st_size > 0
    except Exception:
        try:
            from PIL import Image  # type: ignore

            with Image.open(src) as im:
                im.convert("RGB").resize((tgt_w, tgt_h), Image.Resampling.LANCZOS).save(
                    out_jpg, format="JPEG", quality=quality, optimize=True
                )
            compressed_ok = out_jpg.is_file()
        except Exception as e:
            return {"ok": False, "error": f"Compression failed: {e}"}

    if not compressed_ok:
        return {"ok": False, "error": "Output JPEG not created"}

    orig_tokens = estimate_vision_tokens(orig_w, orig_h, patch_align)
    new_tokens = estimate_vision_tokens(tgt_w, tgt_h, patch_align)
    orig_kb = round(src.stat().st_size / 1024.0, 1)
    new_kb = round(out_jpg.stat().st_size / 1024.0, 1)

    # Logical coordinate scaling (handles Retina 2x, external 1x/1.5x, and browser CSS viewports!)
    if logical_viewport and logical_viewport[0] > 0 and logical_viewport[1] > 0:
        log_w, log_h = logical_viewport
        ox, oy = 0, 0
    elif monitor is not None:
        log_w, log_h = monitor.logical_w, monitor.logical_h
        ox, oy = monitor.origin_x, monitor.origin_y
    else:
        log_w, log_h = orig_w, orig_h
        ox, oy = 0, 0

    return {
        "ok": True,
        "original_path": str(src),
        "compressed_path": str(out_jpg),
        "orig_size": [orig_w, orig_h],
        "model_size": [tgt_w, tgt_h],
        "orig_kb": orig_kb,
        "compressed_kb": new_kb,
        "orig_vision_tokens": orig_tokens,
        "model_vision_tokens": new_tokens,
        "token_savings_x": round(orig_tokens / max(1, new_tokens), 1),
        "coord_map": {
            "model_to_orig_x": round(orig_w / tgt_w, 4),
            "model_to_orig_y": round(orig_h / tgt_h, 4),
            "model_to_logical_x": round(log_w / tgt_w, 4),
            "model_to_logical_y": round(log_h / tgt_h, 4),
            "origin_x": ox,
            "origin_y": oy,
        },
        "monitor": asdict(monitor) if monitor else None,
    }


def map_model_point_to_screen(mx: float, my: float, meta: dict[str, Any]) -> tuple[int, int]:
    """Convert a click coordinate (mx, my) from the compressed model image back to exact global logical screen coords."""
    cm = meta.get("coord_map") or {}
    sx = float(cm.get("model_to_logical_x", 1.0))
    sy = float(cm.get("model_to_logical_y", 1.0))
    ox = float(cm.get("origin_x", 0.0))
    oy = float(cm.get("origin_y", 0.0))
    return (int(round(ox + mx * sx)), int(round(oy + my * sy)))


def to_data_url(image_path: str | Path) -> str:
    """Encode a compressed JPEG as an OpenAI-compatible data URL for VLM calls."""
    raw = Path(image_path).read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def ensure_qwen4_vision_loaded(api_base: str) -> tuple[bool, str]:
    """Check if local llama-server supports vision; if not, transparently reload with MMPROJ=1 (--no-mmproj-offload = 0 GiB extra GPU wired RAM!)."""
    import urllib.request

    root = api_base.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    try:
        with urllib.request.urlopen(f"{root}/props", timeout=3) as r:
            props = json.loads(r.read().decode("utf-8", errors="replace"))
        if (props.get("modalities") or {}).get("vision"):
            return True, "vision already active"
    except Exception:
        pass

    q4_dir = Path(os.environ.get("LOCALKODER_QWEN4_DIR") or (Path.home() / ".localkoder" / "qwen4")).expanduser()
    if not (q4_dir / "run_safe.sh").is_file() and (Path.home() / "x" / "qwen4" / "run_safe.sh").is_file():
        q4_dir = Path.home() / "x" / "qwen4"
    run_safe = q4_dir / "run_safe.sh"
    mmproj = q4_dir / "mmproj-F16.gguf"
    if "127.0.0.1:8897" in root and run_safe.is_file() and mmproj.is_file():
        env = {
            **os.environ,
            "Q": os.environ.get("QWEN4_QUANT", "UD-Q2_K_XL"),
            "FIT": "1",
            "FIT_TARGET": "1024",
            "SWAP_ADD_GIB": "10.0",
            "MMPROJ": "1",
            "EXTRA": "--alias qwen4-35b-a3b",
        }
        p = subprocess.run([str(run_safe), "start"], env=env, capture_output=True, text=True, timeout=90)
        if p.returncode == 0:
            return True, "dynamically loaded mmproj-F16.gguf (--no-mmproj-offload, 0 GiB extra GPU wired)"
        return False, f"reload failed: {(p.stdout + p.stderr)[-200:]}"
    return False, "vision projector not configured for this endpoint"


def attach_prompt_images_if_any(prompt_text: str, api_base: str) -> tuple[str | list[dict[str, Any]], list[dict[str, Any]]]:
    """If user prompt references local screenshot/image files, dynamically enable vision & attach 768px compressed JPEG(s)."""
    matches = re.findall(r"(/(?:[^\s'\"`]+)\.(?:png|jpe?g|webp))", prompt_text or "", flags=re.I)
    valid = [p for p in dict.fromkeys(matches) if Path(p).is_file()]
    if not valid:
        return prompt_text, []
    # Only auto-attach if user intent suggests viewing/implementing/inspecting the image (not merely saving a screenshot to that path!)
    low = (prompt_text or "").lower()
    save_only = all(f"to {p.lower()}" in low or f"path='{p.lower()}" in low or f'path="{p.lower()}' in low for p in valid)
    if save_only:
        return prompt_text, []
    ok, _msg = ensure_qwen4_vision_loaded(api_base)
    if not ok:
        return prompt_text, []
    mons = detect_monitors()
    main_mon = next((m for m in mons if m.is_main), mons[0] if mons else None)
    parts: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    metas: list[dict[str, Any]] = []
    for img_p in valid[:2]:
        meta = compress_screenshot_for_context(img_p, max_side=768, quality=72, monitor=main_mon)
        if meta.get("ok"):
            parts.append({"type": "image_url", "image_url": {"url": to_data_url(meta["compressed_path"])}})
            metas.append(meta)
    return (parts if metas else prompt_text), metas


def prune_old_vision_messages(messages: list[dict[str, Any]], keep_latest: int = 1) -> int:
    """Sliding-window vision pruner: keeps ONLY the latest `keep_latest` image blocks in messages[].

    Older image_url blocks are replaced with compact text stubs so multi-turn 16K VLM loops
    never accumulate thousands of stale vision tokens. Returns number of pruned images.
    """
    img_positions: list[tuple[int, int]] = []
    for mi, msg in enumerate(messages or []):
        content = msg.get("content")
        if isinstance(content, list):
            for ci, part in enumerate(content):
                if isinstance(part, dict) and part.get("type") == "image_url":
                    img_positions.append((mi, ci))
    if len(img_positions) <= keep_latest:
        return 0
    to_prune = img_positions[:-keep_latest] if keep_latest > 0 else img_positions
    pruned = 0
    for mi, ci in to_prune:
        messages[mi]["content"][ci] = {
            "type": "text",
            "text": "[Earlier screenshot pruned from vision context to preserve 16K local budget]",
        }
        pruned += 1
    return pruned
