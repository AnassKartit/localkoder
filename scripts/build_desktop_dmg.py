#!/usr/bin/env python3
"""Build LocalKoder.app (PyInstaller + native macOS pywebview WKWebView) and LocalKoder-<version>-arm64.dmg.

Produces ONE lightweight standalone macOS desktop bundle (~35-65 MB compressed DMG, ~55 MB idle RAM —
vs 350-500 MB Electron!) that works BOTH as:
  1. Double-clickable friendly Desktop App (LocalKoder.app -> native window + folder picker + menu bar)
  2. Full CLI (`lk` / `localkoder` installed in 1 click via Tools -> Install 'lk' CLI Command in PATH)

Usage:
  .venv-desktop/bin/python scripts/build_desktop_dmg.py
"""
from __future__ import annotations

import math
import os
import platform
import plistlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSION = "0.6.0"
APP_NAME = "LocalKoder"
BUNDLE_ID = "dev.localkoder.app"
BUILD_DIR = ROOT / "build" / "desktop"
DIST_DIR = ROOT / "dist"


def generate_app_icon(out_icns: Path) -> Path:
    """Render a crisp macOS squircle LocalKoder app icon (1024x1024 -> multi-res .icns via iconutil)."""
    from PIL import Image, ImageDraw, ImageFilter

    size = 1024
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))

    # 1. Rounded macOS squircle mask (Apple HIG ~100px padding, radius ~210px)
    pad = 84
    rad = 212
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle([pad, pad, size - pad, size - pad], radius=rad, fill=255)

    # 2. Deep obsidian-to-indigo glass gradient background with subtle cyan-emerald ambient glow
    bg = Image.new("RGBA", (size, size), (6, 9, 17, 255))
    px = bg.load()
    for y in range(pad, size - pad):
        ny = (y - pad) / (size - 2 * pad)
        for x in range(pad, size - pad):
            nx = (x - pad) / (size - 2 * pad)
            # Base obsidian -> deep ocean slate
            r = int(8 + 14 * nx + 10 * ny)
            g = int(14 + 26 * (1 - ny) + 18 * nx)
            b = int(28 + 42 * (1 - ny) + 32 * nx)
            # Subtle glowing teal/cyan aurora top-left and emerald bottom-right
            d1 = math.hypot(nx - 0.25, ny - 0.22)
            glow1 = max(0.0, 1.0 - d1 * 1.45) ** 2
            d2 = math.hypot(nx - 0.78, ny - 0.78)
            glow2 = max(0.0, 1.0 - d2 * 1.5) ** 2
            r = min(255, int(r + 20 * glow1 + 12 * glow2))
            g = min(255, int(g + 150 * glow1 + 135 * glow2))
            b = min(255, int(b + 210 * glow1 + 110 * glow2))
            px[x, y] = (r, g, b, 255)

    img.paste(bg, (0, 0), mask)

    # 3. Subtle crisp inner glass rim highlight
    rim = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(rim).rounded_rectangle(
        [pad + 3, pad + 3, size - pad - 3, size - pad - 3],
        radius=rad - 3,
        outline=(125, 211, 252, 90),
        width=6,
    )
    img = Image.alpha_composite(img, rim)

    # 4. Crisp geometric glowing "K" emblem (matches LocalKoder's iconic brand mark)
    glow_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow_layer)
    # Left vertical bar
    bar = [(316, 264), (424, 264), (424, 760), (316, 760)]
    # Upper diagonal arm
    arm_up = [(424, 512), (620, 264), (748, 264), (534, 526)]
    # Lower diagonal arm
    arm_dn = [(460, 488), (546, 488), (754, 760), (622, 760)]
    for poly in (bar, arm_up, arm_dn):
        gd.polygon(poly, fill=(56, 189, 248, 170))
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=28))
    img = Image.alpha_composite(img, glow_layer)

    fg = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fg)
    fd.polygon(bar, fill=(248, 250, 252, 255))
    fd.polygon(arm_up, fill=(125, 211, 252, 255))
    fd.polygon(arm_dn, fill=(52, 211, 153, 255))
    # Small diamond accent dot (LK spark)
    cx, cy, dr = 696, 512, 34
    fd.polygon([(cx, cy - dr), (cx + dr, cy), (cx, cy + dr), (cx - dr, cy)], fill=(251, 191, 36, 255))
    img = Image.alpha_composite(img, fg)

    out_icns.parent.mkdir(parents=True, exist_ok=True)
    png_preview = out_icns.with_suffix(".png")
    img.save(png_preview)

    with tempfile.TemporaryDirectory(prefix="lk-iconset-") as td:
        iconset = Path(td) / "LocalKoder.iconset"
        iconset.mkdir()
        for px_sz in (16, 32, 128, 256, 512):
            img.resize((px_sz, px_sz), Image.Resampling.LANCZOS).save(iconset / f"icon_{px_sz}x{px_sz}.png")
            img.resize((px_sz * 2, px_sz * 2), Image.Resampling.LANCZOS).save(iconset / f"icon_{px_sz}x{px_sz}@2x.png")
        subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(out_icns)], check=True)
    print(f"Generated icon: {out_icns} ({out_icns.stat().st_size // 1024} KB)")
    return out_icns


def build_app(icns_path: Path) -> Path:
    """Build standalone LocalKoder.app via PyInstaller (onedir macOS .app bundle)."""
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    DIST_DIR.mkdir(parents=True, exist_ok=True)

    entry = BUILD_DIR / "launcher.py"
    entry.write_text(
        "from localcoder.desktop_app import app_main\n"
        "if __name__ == '__main__':\n"
        "    app_main()\n",
        encoding="utf-8",
    )

    app_out = DIST_DIR / f"{APP_NAME}.app"
    if app_out.exists():
        shutil.rmtree(app_out)
    dir_out = DIST_DIR / APP_NAME
    if dir_out.exists():
        shutil.rmtree(dir_out)

    sep = ":"  # POSIX PyInstaller --add-data separator
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--name", APP_NAME,
        "--osx-bundle-identifier", BUNDLE_ID,
        "--icon", str(icns_path),
        "--distpath", str(DIST_DIR),
        "--workpath", str(BUILD_DIR / "work"),
        "--specpath", str(BUILD_DIR),
        "--paths", str(ROOT / "src"),
        "--add-data", f"{ROOT / 'plugin'}{sep}localcoder/plugin",
        "--add-data", f"{ROOT / 'src' / 'localcoder' / 'templates'}{sep}localcoder/templates",
        "--hidden-import", "localcoder.cli",
        "--hidden-import", "localcoder.web_ui",
        "--hidden-import", "localcoder.mcp_server",
        "--hidden-import", "localcoder.desktop_app",
        "--hidden-import", "localcoder.engine.realtime_voice",
        "--hidden-import", "localcoder.engine.rag",
        "--hidden-import", "localcoder.engine.swarm",
        "--hidden-import", "localcoder.engine.sysmap",
        "--hidden-import", "localcoder.engine.director",
        "--hidden-import", "localcoder.engine.egress",
        "--hidden-import", "localcoder.engine.studio_extras",
        "--hidden-import", "localcoder.engine.studio3d",
        "--hidden-import", "localcoder.engine.wordpress",
        "--hidden-import", "localcoder.engine.plugins",
        "--hidden-import", "localcoder.engine.preview",
        "--hidden-import", "localcoder.engine.voice",
        "--hidden-import", "webview.platforms.cocoa",
        "--collect-submodules", "localcoder",
        "--collect-data", "webview",
        str(entry),
    ]
    print("Running PyInstaller...")
    subprocess.run(cmd, check=True, cwd=str(ROOT))

    # Patch Info.plist for crisp Retina rendering, mic permission, local network, and version metadata
    plist_path = app_out / "Contents" / "Info.plist"
    with open(plist_path, "rb") as f:
        pl = plistlib.load(f)
    pl.update({
        "CFBundleDisplayName": APP_NAME,
        "CFBundleShortVersionString": VERSION,
        "CFBundleVersion": VERSION,
        "LSMinimumSystemVersion": "13.0",
        "LSMultipleInstancesProhibited": True,
        "NSHighResolutionCapable": True,
        "NSMicrophoneUsageDescription": "LocalKoder uses your microphone for offline voice coding and local realtime voice agents.",
        "NSLocalNetworkUsageDescription": "LocalKoder connects to local AI model servers, Blender MCP, and WordPress Playground on localhost.",
        "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},
    })
    with open(plist_path, "wb") as f:
        plistlib.dump(pl, f)

    # Ad-hoc sign (or Developer ID if LK_CODESIGN_ID env var is provided) so Apple Silicon runs cleanly
    sign_id = os.environ.get("LK_CODESIGN_ID", "-")
    subprocess.run(["codesign", "--force", "--deep", "--sign", sign_id, str(app_out)], check=True)
    # Remove PyInstaller's redundant non-.app folder if created
    if dir_out.exists() and dir_out != app_out:
        shutil.rmtree(dir_out)
    print(f"Built signed bundle: {app_out}")
    return app_out


def build_dmg(app_path: Path) -> Path:
    """Create a clean drag-to-Applications compressed UDZO .dmg installer."""
    arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else platform.machine().lower()
    dmg_path = DIST_DIR / f"{APP_NAME}-{VERSION}-{arch}.dmg"
    if dmg_path.exists():
        dmg_path.unlink()

    with tempfile.TemporaryDirectory(prefix="lk-dmg-stage-") as td:
        stage = Path(td)
        shutil.copytree(app_path, stage / app_path.name, symlinks=True)
        os.symlink("/Applications", stage / "Applications")
        subprocess.run([
            "hdiutil", "create",
            "-volname", f"{APP_NAME} {VERSION}",
            "-srcfolder", str(stage),
            "-ov",
            "-format", "UDZO",
            "-imagekey", "zlib-level=9",
            str(dmg_path),
        ], check=True)
    mb = dmg_path.stat().st_size / (1024 * 1024)
    print(f"Created DMG: {dmg_path} ({mb:.1f} MB)")
    return dmg_path


def main() -> int:
    icns = generate_app_icon(BUILD_DIR / "LocalKoder.icns")
    app = build_app(icns)
    dmg = build_dmg(app)
    print(f"\nDONE!\n  App: {app}\n  DMG: {dmg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
