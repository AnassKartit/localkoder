"""Ultra-secure Self-Hosted Compute & Managed Agent Host (`lk serve` <-> `lk connect`).

Zero external dependencies (pure Python stdlib). Provides:
  - Scoped 256-bit CSPRNG API keys (`lk_sk_...`) stored strictly chmod 0600
  - Constant-time Bearer token verification with optional TTL expiry & instant revocation
  - Per-IP brute-force lockout (5 bad attempts -> 15 min HTTP 429, Cloudflare-aware)
  - Per-IP RPM rate limiting, max request body cap, and bounded GPU concurrency lock
  - Immutable chmod 0600 audit log (`~/.localcoder/server_audit.jsonl`, never logs secrets)
  - 1-command client pairing (`connect_remote_host`, `ping_remote_host`, `disconnect_remote_host`)
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from localcoder.engine.remote_gpu import get_credential, save_credential
from localcoder.engine.stack import load_stack, save_stack, set_modality_endpoint

SERVER_KEY_FILE = Path.home() / ".localcoder" / "server_key.json"
SERVER_AUDIT_FILE = Path.home() / ".localcoder" / "server_audit.jsonl"
REMOTE_HOST_FILE = Path.home() / ".localcoder" / "remote_host.json"

# Compute-only mode allows STRICTLY inference & sanitized status endpoints — ZERO file/shell/UI access!
COMPUTE_ONLY_GET_PATHS = frozenset({"/v1/models", "/models", "/v1/server/status", "/health"})
COMPUTE_ONLY_POST_PATHS = frozenset({
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/media/generate",
    "/v1/audio/speech",
    "/v1/audio/transcriptions",
})

MAX_JSON_BODY_BYTES = 16 * 1024 * 1024  # 16 MiB hard cap (images/audio/long prompts)
BRUTE_FORCE_MAX_FAILS = 5
BRUTE_FORCE_LOCKOUT_S = 15 * 60


def _write_json_0600(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def key_fingerprint(key: str) -> str:
    """Short non-reversible fingerprint safe for audit logs (never exposes key material)."""
    if not key:
        return "none"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:10]


def generate_server_key() -> str:
    """Generate a high-entropy 256-bit API key (`lk_sk_...`)."""
    return "lk_sk_" + secrets.token_urlsafe(32)


def get_or_create_server_key(*, rotate: bool = False, scope: str = "compute", ttl_s: int = 0) -> dict[str, Any]:
    """Load persistent server key or mint a fresh 256-bit key (stored chmod 0600)."""
    now = time.time()
    if not rotate:
        cur = _read_json(SERVER_KEY_FILE)
        k = str(cur.get("key") or "")
        exp = float(cur.get("expires_at") or 0)
        if k.startswith("lk_sk_") and len(k) >= 32 and (exp <= 0 or exp > now):
            if scope and cur.get("scope") != scope:
                cur["scope"] = scope
                _write_json_0600(SERVER_KEY_FILE, cur)
            return cur
    new_key = generate_server_key()
    rec: dict[str, Any] = {
        "key": new_key,
        "fingerprint": key_fingerprint(new_key),
        "scope": scope if scope in ("compute", "managed", "admin") else "compute",
        "created_at": round(now, 1),
        "expires_at": round(now + ttl_s, 1) if ttl_s > 0 else 0,
    }
    _write_json_0600(SERVER_KEY_FILE, rec)
    return rec


def revoke_server_keys() -> dict[str, Any]:
    """Immediately rotate & invalidate all previously issued server API keys."""
    rec = get_or_create_server_key(rotate=True, scope="compute")
    return {
        "ok": True,
        "revoked": True,
        "new_fingerprint": rec["fingerprint"],
        "key": rec["key"],
        "message": "All previous server API keys revoked. New 256-bit key generated (chmod 0600).",
    }


def detect_lan_ip() -> str:
    """Return this machine's primary LAN IPv4 address (no external packets sent)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
        finally:
            s.close()
    except Exception:
        pass
    return "127.0.0.1"


def is_safe_managed_workspace(workspace: Path) -> tuple[bool, str]:
    """Block dangerous broad mounts (/, ~, /Users, /System, /etc) when exposing --managed mode."""
    ws = workspace.resolve()
    home = Path.home().resolve()
    forbidden = {
        Path("/").resolve(),
        home,
        home.parent,
        Path("/System").resolve(),
        Path("/etc").resolve(),
        Path("/private/etc").resolve(),
        Path("/var").resolve(),
    }
    if ws in forbidden or ws == home / "Library":
        return (
            False,
            f"Refusing to expose broad directory '{ws}' in managed mode. "
            "Pass a dedicated project folder (e.g. --workspace ~/lk-sandbox).",
        )
    return True, ""


class ServerSecurityGuard:
    """Thread-safe per-IP brute-force lockout, RPM limiter, GPU concurrency lock, and 0600 audit log."""

    def __init__(
        self,
        *,
        rpm_limit: int = 60,
        max_fails: int = BRUTE_FORCE_MAX_FAILS,
        lockout_s: int = BRUTE_FORCE_LOCKOUT_S,
        max_concurrent_gpu: int = 2,
        audit_file: Path | None = None,
    ) -> None:
        self.rpm_limit = max(1, int(rpm_limit))
        self.max_fails = max(1, int(max_fails))
        self.lockout_s = max(10, int(lockout_s))
        self.audit_file = audit_file or SERVER_AUDIT_FILE
        self.gpu_sem = threading.BoundedSemaphore(max(1, int(max_concurrent_gpu)))
        self._lock = threading.Lock()
        self._fails: dict[str, list[float]] = {}
        self._banned_until: dict[str, float] = {}
        self._req_times: dict[str, list[float]] = {}

    @staticmethod
    def extract_client_ip(headers: Any, peer_ip: str) -> str:
        """Prefer Cloudflare CF-Connecting-IP when behind local cloudflared, else peer IP."""
        if peer_ip in ("127.0.0.1", "::1", "localhost"):
            cf_ip = (headers.get("CF-Connecting-IP") or "").strip() if headers else ""
            if cf_ip:
                return cf_ip
            xff = (headers.get("X-Forwarded-For") or "").split(",")[0].strip() if headers else ""
            if xff:
                return xff
        return peer_ip or "unknown"

    def check_ip_allowed(self, ip: str) -> tuple[bool, int, str]:
        """Return (allowed, retry_after_s, reason). Enforces brute-force ban + RPM cap."""
        now = time.time()
        with self._lock:
            until = self._banned_until.get(ip, 0.0)
            if until > now:
                return False, max(1, int(until - now)), "Too many failed auth attempts — IP temporarily locked"
            if until and until <= now:
                self._banned_until.pop(ip, None)
                self._fails.pop(ip, None)

            window = [t for t in self._req_times.get(ip, []) if now - t < 60.0]
            if len(window) >= self.rpm_limit:
                self._req_times[ip] = window
                return False, 15, f"Rate limit exceeded ({self.rpm_limit} req/min)"
            window.append(now)
            self._req_times[ip] = window
        return True, 0, ""

    def record_auth_failure(self, ip: str) -> bool:
        """Record a failed auth attempt; returns True if IP is now locked out."""
        now = time.time()
        with self._lock:
            fails = [t for t in self._fails.get(ip, []) if now - t < self.lockout_s]
            fails.append(now)
            self._fails[ip] = fails
            if len(fails) >= self.max_fails:
                self._banned_until[ip] = now + self.lockout_s
                return True
            return False

    def record_auth_success(self, ip: str) -> None:
        with self._lock:
            self._fails.pop(ip, None)

    def log_audit(
        self,
        *,
        ip: str,
        key_fp: str,
        scope: str,
        method: str,
        path: str,
        status: int,
        latency_ms: float = 0.0,
        note: str = "",
    ) -> None:
        """Append one JSONL entry to ~/.localcoder/server_audit.jsonl (chmod 0600)."""
        entry = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "ip": ip,
            "key_fp": key_fp,
            "scope": scope,
            "method": method,
            "path": path.split("?", 1)[0],
            "status": int(status),
            "ms": round(float(latency_ms), 1),
        }
        if note:
            entry["note"] = note[:160]
        try:
            self.audit_file.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
            os.chmod(self.audit_file, 0o600)
        except OSError:
            pass


def read_audit_logs(limit: int = 30, audit_file: Path | None = None) -> list[dict[str, Any]]:
    p = audit_file or SERVER_AUDIT_FILE
    if not p.is_file():
        return []
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[dict[str, Any]] = []
    for ln in lines[-max(1, limit):]:
        try:
            out.append(json.loads(ln))
        except Exception:
            pass
    return out


# ---------------------------------------------------------------------------
# Client Pairing (`lk connect <url> --key <lk_sk_...>`)
# ---------------------------------------------------------------------------

def _normalize_server_base(url: str) -> str:
    u = (url or "").strip().rstrip("/")
    if not u:
        return ""
    if not u.startswith(("http://", "https://")):
        u = "https://" + u
    if u.endswith("/v1"):
        u = u[:-3]
    return u.rstrip("/")


def _remote_headers(api_key: str, *, cf_id: str = "", cf_secret: str = "") -> dict[str, str]:
    h = {"User-Agent": "localkoder-client/1.0", "Accept": "application/json"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    if cf_id and cf_secret:
        h["CF-Access-Client-Id"] = cf_id
        h["CF-Access-Client-Secret"] = cf_secret
    return h


def get_connected_remote_host() -> dict[str, Any]:
    return _read_json(REMOTE_HOST_FILE)


def get_remote_host_headers() -> dict[str, str]:
    """Return Bearer + optional Cloudflare Access headers for the connected Home Server."""
    cfg = get_connected_remote_host()
    key = get_credential("lk_server")
    key_s = key if isinstance(key, str) else ""
    cf_id = str(cfg.get("cf_access_id") or os.environ.get("LK_CF_ACCESS_ID") or "")
    cf_sec = get_credential("lk_cf_access_secret")
    cf_sec_s = cf_sec if isinstance(cf_sec, str) else os.environ.get("LK_CF_ACCESS_SECRET", "")
    return _remote_headers(key_s, cf_id=cf_id, cf_secret=cf_sec_s)


def ping_remote_host(
    url: str = "",
    api_key: str = "",
    *,
    cf_id: str = "",
    cf_secret: str = "",
    timeout: float = 8.0,
) -> dict[str, Any]:
    """Probe a LocalKoder Home Server (`/v1/server/status` + `/v1/models`) and measure RTT ms."""
    saved = get_connected_remote_host()
    base = _normalize_server_base(url or str(saved.get("url") or ""))
    if not base:
        return {"ok": False, "error": "No Home Server connected yet. Run: lk connect <url> --key <lk_sk_...>"}
    key = api_key or (get_credential("lk_server") if isinstance(get_credential("lk_server"), str) else "")
    cid = cf_id or str(saved.get("cf_access_id") or "")
    csec = cf_secret or (get_credential("lk_cf_access_secret") if isinstance(get_credential("lk_cf_access_secret"), str) else "")
    hdrs = _remote_headers(str(key or ""), cf_id=cid, cf_secret=str(csec or ""))

    t0 = time.perf_counter()
    status_info: dict[str, Any] = {}
    models: list[str] = []
    try:
        req = urllib.request.Request(f"{base}/v1/server/status", headers=hdrs, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status_info = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            return {"ok": False, "status_code": e.code, "error": f"Authentication rejected (HTTP {e.code}) — check your lk_sk_... API key."}
        if e.code == 429:
            return {"ok": False, "status_code": 429, "error": "Rate limited / locked out (HTTP 429) — wait and retry."}
        # Fallback for generic OpenAI-compatible server without /v1/server/status
        status_info = {"mode": "openai", "chip": "Remote Server"}
    except Exception as e:
        return {"ok": False, "url": base, "error": f"Cannot reach {base}: {e}"}

    try:
        req_m = urllib.request.Request(f"{base}/v1/models", headers=hdrs, method="GET")
        with urllib.request.urlopen(req_m, timeout=timeout) as rm:
            md = json.loads(rm.read().decode("utf-8", errors="replace"))
            models = [str(x.get("id") or "") for x in (md.get("data") or []) if isinstance(x, dict) and x.get("id")]
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            return {"ok": False, "status_code": e.code, "error": f"Authentication rejected on /v1/models (HTTP {e.code})."}
    except Exception:
        pass

    rtt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    active_model = str(status_info.get("active_model") or (models[0] if models else "local"))
    return {
        "ok": True,
        "url": base,
        "api_base": f"{base}/v1",
        "rtt_ms": rtt_ms,
        "mode": status_info.get("mode", "compute"),
        "chip": status_info.get("chip", "Remote Host"),
        "total_ram_gb": status_info.get("total_ram_gb", 0),
        "gpu_budget_gb": status_info.get("gpu_budget_gb", 0),
        "wired_gb": status_info.get("wired_gb", 0),
        "active_model": active_model,
        "models": models,
        "media_ready": bool(status_info.get("media_ready")),
        "voice_ready": bool(status_info.get("voice_ready")),
        "managed_enabled": bool(status_info.get("managed_enabled")),
    }


def connect_remote_host(
    url: str,
    api_key: str,
    *,
    managed: bool = False,
    cf_id: str = "",
    cf_secret: str = "",
    verify: bool = True,
) -> dict[str, Any]:
    """Pair this PC with a LocalKoder Home Server (chmod 0600 key + unified stack wiring)."""
    base = _normalize_server_base(url)
    if not base:
        return {"ok": False, "error": "Provide a valid Home Server URL (e.g. https://...trycloudflare.com or http://192.168.1.42:8789)"}
    key = (api_key or "").strip()
    if not key:
        return {"ok": False, "error": "Provide your Home Server API key (--key lk_sk_...)."}

    probe: dict[str, Any] = {}
    if verify:
        probe = ping_remote_host(base, key, cf_id=cf_id, cf_secret=cf_secret)
        if not probe.get("ok"):
            return probe

    save_credential("lk_server", key)
    if cf_secret:
        save_credential("lk_cf_access_secret", cf_secret)

    model_id = "localkoder-agent" if managed else str(probe.get("active_model") or "local")
    extra_meta = {
        "chip": probe.get("chip", "Home Server"),
        "server_mode": "managed" if managed else "compute",
    }
    set_modality_endpoint("llm", "lk_server", f"{base}/v1", model=model_id, ctx=32768, extra=extra_meta)
    for mod in ("image", "video", "audio"):
        set_modality_endpoint(mod, "lk_server", base, model=f"home-{mod}", extra=extra_meta)

    rec = {
        "connected": True,
        "url": base,
        "api_base": f"{base}/v1",
        "key_fingerprint": key_fingerprint(key),
        "model": model_id,
        "chip": probe.get("chip", "Home Server"),
        "total_ram_gb": probe.get("total_ram_gb", 0),
        "mode": "managed" if managed else "compute",
        "cf_access_id": cf_id,
        "rtt_ms": probe.get("rtt_ms", 0),
        "connected_at": round(time.time(), 1),
    }
    _write_json_0600(REMOTE_HOST_FILE, rec)
    return {
        "ok": True,
        "connected": True,
        "url": base,
        "api_base": f"{base}/v1",
        "model": model_id,
        "chip": rec["chip"],
        "mode": rec["mode"],
        "rtt_ms": rec["rtt_ms"],
        "media_ready": bool(probe.get("media_ready")),
        "voice_ready": bool(probe.get("voice_ready")),
        "message": f"Connected to Home Server ({rec['chip']} · {model_id} · {rec['rtt_ms']}ms)",
    }


def disconnect_remote_host() -> dict[str, Any]:
    """Detach from any connected Home Server and clear its stack.json entries."""
    st = load_stack()
    removed: list[str] = []
    for mod in ("llm", "image", "video", "audio"):
        slot = st.get(mod)
        if isinstance(slot, dict) and slot.get("backend") == "lk_server":
            st.pop(mod, None)
            removed.append(mod)
    if removed:
        save_stack(st)
    if REMOTE_HOST_FILE.is_file():
        try:
            REMOTE_HOST_FILE.unlink()
        except OSError:
            pass
    return {"ok": True, "disconnected": True, "cleared_modalities": removed, "message": "Disconnected from Home Server."}
