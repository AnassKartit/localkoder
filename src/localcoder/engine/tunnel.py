"""Secure Remote Tunnel & QR Pairing Engine (`lk web --tunnel`) for LocalKoder.

Exposes LocalKoder safely to your phone or any browser over HTTPS via:
  - Cloudflare Quick Tunnel (`cloudflared tunnel --url http://127.0.0.1:<port>`) — zero account needed
  - Tailscale Funnel (`tailscale funnel --bg <port>`) — uses your existing Tailnet HTTPS domain

Security:
  - Always enforces a cryptographically random 192-bit pairing token (`?token=...`).
  - Browser sets an HttpOnly SameSite=Lax session cookie on first visit so assets/SSE/preview work seamlessly.
  - Cleanly terminates tunnel subprocesses on stop / Ctrl+C.

Includes a zero-dependency ISO/IEC 18004 QR Code generator (Byte mode, ECC-L, Versions 1-10)
rendering crisp inline SVG (Web UI) and compact Unicode half-block QR (Terminal).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Minimal Pure-Python ISO/IEC 18004 QR Encoder (Byte Mode, ECC Level L, V1-V10)
# ---------------------------------------------------------------------------

# Version -> (total_codewords, ec_codewords_per_block, blocks_g1, data_cw_g1, blocks_g2, data_cw_g2, alignment_centers)
_QR_VER_L: dict[int, tuple[int, int, int, int, int, int, tuple[int, ...]]] = {
    1:  (26,  7,  1, 19, 0, 0, ()),
    2:  (44,  10, 1, 34, 0, 0, (6, 18)),
    3:  (70,  15, 1, 55, 0, 0, (6, 22)),
    4:  (100, 20, 1, 80, 0, 0, (6, 26)),
    5:  (134, 26, 1, 108, 0, 0, (6, 30)),
    6:  (172, 18, 2, 68, 0, 0, (6, 34)),
    7:  (196, 20, 2, 78, 0, 0, (6, 22, 38)),
    8:  (242, 24, 2, 97, 0, 0, (6, 24, 42)),
    9:  (292, 30, 2, 116, 0, 0, (6, 26, 46)),
    10: (346, 18, 2, 68, 2, 69, (6, 28, 50)),
}

# Precompute GF(256) log/exp tables with primitive polynomial 0x11D
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]


def _gf_mul(a: int, b: int) -> int:
    return 0 if (a == 0 or b == 0) else _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_gen_poly(deg: int) -> list[int]:
    poly = [1]
    for i in range(deg):
        nxt = [0] * (len(poly) + 1)
        root = _GF_EXP[i]
        for j, c in enumerate(poly):
            nxt[j] ^= c
            nxt[j + 1] ^= _gf_mul(c, root)
        poly = nxt
    return poly


def _rs_remainder(data: list[int], ec_len: int) -> list[int]:
    gen = _rs_gen_poly(ec_len)
    rem = list(data) + [0] * ec_len
    for i in range(len(data)):
        coef = rem[i]
        if coef != 0:
            for j in range(1, len(gen)):
                rem[i + j] ^= _gf_mul(gen[j], coef)
    return rem[len(data):]


def _qr_bch_format(data5: int) -> int:
    v = data5 << 10
    for i in range(4, -1, -1):
        if v & (1 << (i + 10)):
            v ^= 0x537 << i
    return ((data5 << 10) | v) ^ 0x5412


def _qr_bch_version(ver: int) -> int:
    v = ver << 12
    for i in range(5, -1, -1):
        if v & (1 << (i + 12)):
            v ^= 0x1F25 << i
    return (ver << 12) | v


def qr_matrix(text: str) -> list[list[bool]]:
    """Build an ISO/IEC 18004 QR boolean matrix (True = dark module) for `text` (ECC-L, Byte mode)."""
    payload = text.encode("utf-8")
    n_bytes = len(payload)
    ver = 0
    for v, (_, _, b1, d1, b2, d2, _) in _QR_VER_L.items():
        cap = b1 * d1 + b2 * d2
        # Mode (4) + len (8 for v<=9, 16 for v>=10) + 8*n_bytes <= 8*cap
        hdr_bits = 12 if v <= 9 else 20
        if hdr_bits + 8 * n_bytes <= 8 * cap:
            ver = v
            break
    if ver == 0:
        raise ValueError(f"QR payload too long ({n_bytes} bytes > 271)")

    _, ec_len, b1, d1, b2, d2, align = _QR_VER_L[ver]
    total_data_cw = b1 * d1 + b2 * d2

    # 1. Bit stream: Byte mode (0100) + length + payload + terminator + pad bytes
    bits: list[int] = []
    def _push(val: int, width: int) -> None:
        for s in range(width - 1, -1, -1):
            bits.append((val >> s) & 1)

    _push(0b0100, 4)
    _push(n_bytes, 8 if ver <= 9 else 16)
    for b in payload:
        _push(b, 8)
    rem_bits = total_data_cw * 8 - len(bits)
    _push(0, min(4, rem_bits))
    if len(bits) % 8:
        _push(0, 8 - (len(bits) % 8))
    data_cw = [0] * (len(bits) // 8)
    for idx in range(len(data_cw)):
        byte = 0
        for j in range(8):
            byte = (byte << 1) | bits[idx * 8 + j]
        data_cw[idx] = byte
    pad_seq = (0xEC, 0x11)
    pi = 0
    while len(data_cw) < total_data_cw:
        data_cw.append(pad_seq[pi & 1])
        pi += 1

    # 2. Split into blocks + Reed-Solomon ECC + interleave
    blocks: list[list[int]] = []
    ec_blocks: list[list[int]] = []
    pos = 0
    for count, size in ((b1, d1), (b2, d2)):
        for _ in range(count):
            blk = data_cw[pos:pos + size]
            pos += size
            blocks.append(blk)
            ec_blocks.append(_rs_remainder(blk, ec_len))

    final_cw: list[int] = []
    max_d = max(len(b) for b in blocks)
    for i in range(max_d):
        for blk in blocks:
            if i < len(blk):
                final_cw.append(blk[i])
    for i in range(ec_len):
        for eblk in ec_blocks:
            final_cw.append(eblk[i])

    # 3. Matrix function patterns
    size = 17 + 4 * ver
    grid: list[list[bool]] = [[False] * size for _ in range(size)]
    reserved: list[list[bool]] = [[False] * size for _ in range(size)]

    def _set(r: int, c: int, val: bool) -> None:
        if 0 <= r < size and 0 <= c < size:
            grid[r][c] = val
            reserved[r][c] = True

    # Finder patterns + 1px white separators
    for fr, fc in ((0, 0), (0, size - 7), (size - 7, 0)):
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = fr + dr, fc + dc
                if 0 <= r < size and 0 <= c < size:
                    in_outer = 0 <= dr <= 6 and 0 <= dc <= 6
                    dark = in_outer and (
                        dr in (0, 6) or dc in (0, 6) or (2 <= dr <= 4 and 2 <= dc <= 4)
                    )
                    _set(r, c, dark)

    # Alignment patterns
    for ar in align:
        for ac in align:
            if reserved[ar][ac]:
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    dark = max(abs(dr), abs(dc)) != 1
                    _set(ar + dr, ac + dc, dark)

    # Timing patterns
    for i in range(8, size - 8):
        if not reserved[6][i]:
            _set(6, i, (i & 1) == 0)
        if not reserved[i][6]:
            _set(i, 6, (i & 1) == 0)

    # Dark module + reserve format info areas
    _set(size - 8, 8, True)
    for i in range(9):
        if i != 6:
            reserved[8][i] = True
            reserved[i][8] = True
    for i in range(8):
        reserved[8][size - 1 - i] = True
        reserved[size - 1 - i][8] = True

    # Version info (ver >= 7)
    if ver >= 7:
        vbits = _qr_bch_version(ver)
        for i in range(18):
            bit = bool((vbits >> i) & 1)
            r, c = i // 3, size - 11 + (i % 3)
            _set(r, c, bit)
            _set(c, r, bit)

    # 4. Place data bits in upward/downward 2-column zigzag
    all_bits: list[bool] = []
    for cw in final_cw:
        for s in range(7, -1, -1):
            all_bits.append(bool((cw >> s) & 1))
    bi = 0
    col = size - 1
    up = True
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if up else range(size)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if not reserved[r][c]:
                    grid[r][c] = all_bits[bi] if bi < len(all_bits) else False
                    bi += 1
        col -= 2
        up = not up

    # 5. Apply Mask 0 ((r + c) % 2 == 0) & write format info (ECC L = 01, Mask 0 = 000 -> 0b01000)
    mask_id = 0
    for r in range(size):
        for c in range(size):
            if not reserved[r][c] and ((r + c) % 2 == 0):
                grid[r][c] = not grid[r][c]

    fmt = _qr_bch_format((0b01 << 3) | mask_id)
    # ISO/IEC 18004 Figure 25: MSB (bit 14) -> LSB (bit 0)
    # Copy 1 around top-left finder: (8,0)..(8,5),(8,7),(8,8),(7,8),(5,8)..(0,8)
    tl_coords = [
        (8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
        (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8),
    ]
    # Copy 2 split: bit 14..8 up column 8 from bottom-left; bit 7..0 across row 8 on top-right
    split_coords = (
        [(size - 1 - i, 8) for i in range(7)]
        + [(8, size - 8 + i) for i in range(8)]
    )
    for i in range(15):
        bit = bool((fmt >> (14 - i)) & 1)
        r1, c1 = tl_coords[i]
        r2, c2 = split_coords[i]
        grid[r1][c1] = bit
        grid[r2][c2] = bit
    return grid


def qr_to_svg(text: str, *, scale: int = 5, border: int = 3) -> str:
    """Render crisp zero-dependency inline SVG QR code."""
    mat = qr_matrix(text)
    n = len(mat)
    dim = (n + 2 * border) * scale
    paths: list[str] = []
    for r, row in enumerate(mat):
        for c, val in enumerate(row):
            if val:
                x = (c + border) * scale
                y = (r + border) * scale
                paths.append(f"M{x},{y}h{scale}v{scale}h-{scale}z")
    d_attr = "".join(paths)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {dim} {dim}" width="{dim}" height="{dim}" '
        f'shape-rendering="crispEdges" style="border-radius:12px;background:#ffffff;display:block">'
        f'<rect width="100%" height="100%" fill="#ffffff"/>'
        f'<path d="{d_attr}" fill="#090d16"/>'
        f"</svg>"
    )


def qr_to_terminal(text: str, *, border: int = 2) -> str:
    """Render compact Unicode half-block QR code for terminal output."""
    mat = qr_matrix(text)
    n = len(mat)
    padded: list[list[bool]] = (
        [[False] * (n + 2 * border) for _ in range(border)]
        + [[False] * border + row + [False] * border for row in mat]
        + [[False] * (n + 2 * border) for _ in range(border)]
    )
    lines: list[str] = []
    for r in range(0, len(padded), 2):
        top = padded[r]
        bot = padded[r + 1] if (r + 1) < len(padded) else [False] * len(top)
        row_s = []
        for t, b in zip(top, bot):
            # Inverted for dark terminals: white quiet-zone = light block, dark module = space
            if not t and not b:
                row_s.append("█")
            elif not t and b:
                row_s.append("▀")
            elif t and not b:
                row_s.append("▄")
            else:
                row_s.append(" ")
        lines.append("  " + "".join(row_s))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tunnel Manager (`cloudflared` quick tunnel + `tailscale` funnel)
# ---------------------------------------------------------------------------

def _find_bin(name: str, extra: tuple[str, ...] = ()) -> str:
    found = shutil.which(name)
    if found:
        return found
    for p in extra:
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return ""


class TunnelManager:
    """Manages an HTTPS remote tunnel pointing to local LocalKoder WebChat port."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self.provider: str = ""
        self.public_url: str = ""
        self.paired_url: str = ""
        self.port: int = 0
        self.started_at: float = 0.0
        self.last_error: str = ""
        self._reader_thread: threading.Thread | None = None

    def available_providers(self) -> dict[str, bool]:
        return {
            "cloudflare": bool(_find_bin("cloudflared", ("/opt/homebrew/bin/cloudflared", "/usr/local/bin/cloudflared"))),
            "tailscale": bool(_find_bin("tailscale", ("/usr/local/bin/tailscale", "/Applications/Tailscale.app/Contents/MacOS/Tailscale"))),
        }

    def is_running(self) -> bool:
        if self.provider == "tailscale" and self.public_url:
            return True
        return bool(self._proc is not None and self._proc.poll() is None and self.public_url)

    def status(self, token: str = "") -> dict[str, Any]:
        avail = self.available_providers()
        running = self.is_running()
        paired = ""
        qr_svg = ""
        if running and self.public_url:
            paired = f"{self.public_url.rstrip('/')}/?token={token}" if token else self.public_url
            try:
                qr_svg = qr_to_svg(paired, scale=4, border=3)
            except Exception:
                qr_svg = ""
        return {
            "ok": True,
            "running": running,
            "provider": self.provider if running else "",
            "public_url": self.public_url if running else "",
            "paired_url": paired,
            "qr_svg": qr_svg,
            "port": self.port,
            "started_at": self.started_at if running else 0.0,
            "available": avail,
            "error": self.last_error,
        }

    def stop(self) -> dict[str, Any]:
        with self._lock:
            prov = self.provider
            proc = self._proc
            port = self.port
            self._proc = None
            self.provider = ""
            self.public_url = ""
            self.paired_url = ""
            self.started_at = 0.0
            self.last_error = ""
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if prov == "tailscale" and port:
            ts = _find_bin("tailscale", ("/usr/local/bin/tailscale",))
            if ts:
                try:
                    subprocess.run([ts, "funnel", f"--https={port}", "off"], capture_output=True, timeout=6)
                except Exception:
                    pass
        return {"ok": True, "running": False}

    def start(self, port: int, *, token: str, provider: str = "auto", timeout_s: float = 18.0) -> dict[str, Any]:
        """Launch a Cloudflare Quick Tunnel or Tailscale Funnel and wait for its HTTPS URL."""
        self.stop()
        prov = (provider or "auto").lower().strip()
        cf_bin = _find_bin("cloudflared", ("/opt/homebrew/bin/cloudflared", "/usr/local/bin/cloudflared"))
        ts_bin = _find_bin("tailscale", ("/usr/local/bin/tailscale", "/Applications/Tailscale.app/Contents/MacOS/Tailscale"))

        if prov == "auto":
            prov = "cloudflare" if cf_bin else ("tailscale" if ts_bin else "cloudflare")

        if prov == "cloudflare":
            if not cf_bin:
                self.last_error = "cloudflared is not installed. Run: brew install cloudflared"
                return {"ok": False, "error": self.last_error, "available": self.available_providers()}
            try:
                proc = subprocess.Popen(
                    [cf_bin, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{int(port)}"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    start_new_session=True,
                )
            except Exception as e:
                self.last_error = f"Failed to start cloudflared: {e}"
                return {"ok": False, "error": self.last_error}

            url_holder: dict[str, str] = {"url": "", "err": ""}
            evt = threading.Event()

            def _drain() -> None:
                assert proc.stdout is not None
                for line in proc.stdout:
                    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
                    if m and not url_holder["url"]:
                        url_holder["url"] = m.group(0)
                        evt.set()
                    elif "ERR" in line and not url_holder["url"]:
                        url_holder["err"] = line.strip()[-200:]
                if not url_holder["url"]:
                    evt.set()

            t = threading.Thread(target=_drain, daemon=True)
            t.start()
            evt.wait(timeout=timeout_s)

            if not url_holder["url"]:
                try:
                    proc.terminate()
                except Exception:
                    pass
                self.last_error = url_holder["err"] or "Timed out waiting for Cloudflare Quick Tunnel URL (check internet connection)."
                return {"ok": False, "error": self.last_error}

            with self._lock:
                self._proc = proc
                self._reader_thread = t
                self.provider = "cloudflare"
                self.public_url = url_holder["url"]
                self.paired_url = f"{self.public_url}/?token={token}" if token else self.public_url
                self.port = int(port)
                self.started_at = time.time()
                self.last_error = ""
            return self.status(token)

        if prov == "tailscale":
            if not ts_bin:
                self.last_error = "tailscale CLI is not installed."
                return {"ok": False, "error": self.last_error, "available": self.available_providers()}
            # Discover tailnet DNS name and expose on HTTPS port 8443/10000 or matching port
            try:
                st = subprocess.run([ts_bin, "status", "--json"], capture_output=True, text=True, timeout=6)
                import json as _json
                dns = ((_json.loads(st.stdout or "{}").get("Self") or {}).get("DNSName") or "").rstrip(".")
                if not dns:
                    self.last_error = "Tailscale is not logged in or MagicDNS is disabled."
                    return {"ok": False, "error": self.last_error}
                # Use dedicated HTTPS port 8443 so we never collide with ABox on :443/:3000
                ts_https_port = 8443
                p = subprocess.run(
                    [ts_bin, "funnel", "--bg", f"--https={ts_https_port}", f"http://127.0.0.1:{int(port)}"],
                    capture_output=True, text=True, timeout=12,
                )
                if p.returncode != 0:
                    self.last_error = (p.stderr or p.stdout or "tailscale funnel failed").strip()[:260]
                    return {"ok": False, "error": self.last_error}
                pub = f"https://{dns}:{ts_https_port}"
                with self._lock:
                    self._proc = None
                    self.provider = "tailscale"
                    self.public_url = pub
                    self.paired_url = f"{pub}/?token={token}" if token else pub
                    self.port = ts_https_port
                    self.started_at = time.time()
                    self.last_error = ""
                return self.status(token)
            except Exception as e:
                self.last_error = f"Tailscale Funnel failed: {e}"
                return {"ok": False, "error": self.last_error}

        return {"ok": False, "error": f"Unknown tunnel provider: {provider}"}
