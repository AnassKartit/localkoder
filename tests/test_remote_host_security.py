"""Security & live roundtrip tests for `lk serve` <-> `lk connect` (Self-Hosted Home GPU & Managed Agent)."""
from __future__ import annotations

import http.client
import json
import os
import stat
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

import localcoder.engine.remote_gpu as rg
import localcoder.engine.remote_host as rh
import localcoder.engine.stack as st_mod
from localcoder.engine.remote_host import (
    connect_remote_host,
    disconnect_remote_host,
    generate_server_key,
    is_safe_managed_workspace,
    ping_remote_host,
    read_audit_logs,
)
from localcoder.web_ui import WEBCHAT_HTML, _build_seatbelt_profile, make_web_server


class _MockUpstreamLLM(BaseHTTPRequestHandler):
    def log_message(self, *args):
        return

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
        resp = {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model", "qwen4-35b-a3b"),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "Hello from Home MacBook Pro M4 Pro!"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        }
        raw = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class RemoteHostSecurityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_p = Path(self.tmp.name)
        self.audit_path = self.tmp_p / "server_audit.jsonl"
        self.key = generate_server_key()

        # Start mock local llama-server upstream
        self.up_srv = HTTPServer(("127.0.0.1", 0), _MockUpstreamLLM)
        self.up_port = self.up_srv.server_address[1]
        self.up_th = threading.Thread(target=self.up_srv.serve_forever, daemon=True)
        self.up_th.start()

        # Start hardened LocalKoder Home Server in default `compute` mode
        self.srv, self.state, _ = make_web_server(
            cwd=self.tmp_p / "ws",
            host="127.0.0.1",
            port=0,
            api_base=f"http://127.0.0.1:{self.up_port}/v1",
            model="qwen4-35b-a3b",
            server_mode="compute",
            token_override=self.key,
            rpm_limit=120,
            audit_file=self.audit_path,
            sessions_dir=self.tmp_p / "sessions",
        )
        self.port = self.srv.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.th = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.th.start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.up_srv.shutdown()
        self.up_srv.server_close()
        self.tmp.cleanup()

    def _req(self, method: str, path: str, body: dict | None = None, headers: dict[str, str] | None = None):
        hdrs = dict(headers or {})
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(f"{self.base}{path}", data=data, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=6) as r:
                return r.status, dict(r.headers.items()), json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = {"raw": raw}
            return e.code, dict(e.headers.items()), parsed

    def test_compute_mode_allows_bearer_inference_and_blocks_files_shell_ui_and_managed_agent(self) -> None:
        bearer = {"Authorization": f"Bearer {self.key}", "CF-Connecting-IP": "198.51.100.10"}

        # 1. Valid Bearer auth succeeds on /v1/server/status & leaks ZERO paths/secrets
        code, hdrs, st = self._req("GET", "/v1/server/status", headers=bearer)
        self.assertEqual(code, 200)
        self.assertTrue(st["ok"])
        self.assertEqual(st["mode"], "compute")
        self.assertEqual(st["active_model"], "qwen4-35b-a3b")
        self.assertFalse(st["managed_enabled"])
        self.assertNotIn(str(self.tmp_p), json.dumps(st))
        self.assertNotIn(self.key, json.dumps(st))
        self.assertEqual(hdrs.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(hdrs.get("X-Frame-Options"), "DENY")
        self.assertEqual(hdrs.get("Cache-Control"), "no-store")

        # 2. Valid Bearer auth succeeds on /v1/models (and hides localkoder-agent in compute mode!)
        code, _, mods = self._req("GET", "/v1/models", headers=bearer)
        self.assertEqual(code, 200)
        mod_ids = [m["id"] for m in mods["data"]]
        self.assertIn("qwen4-35b-a3b", mod_ids)
        self.assertNotIn("localkoder-agent", mod_ids)

        # 3. Valid Bearer auth succeeds on /v1/chat/completions
        code, _, chat = self._req(
            "POST",
            "/v1/chat/completions",
            body={"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi"}]},
            headers=bearer,
        )
        self.assertEqual(code, 200)
        self.assertIn("Home MacBook Pro M4 Pro", chat["choices"][0]["message"]["content"])

        # 4. Query-string `?token=` is REJECTED in compute mode (Bearer header required!)
        code, _, _ = self._req("GET", f"/v1/models?token={self.key}", headers={"CF-Connecting-IP": "198.51.100.11"})
        self.assertEqual(code, 401)

        # 5. Compute-mode strict 403 isolation blocks UI, file reads, state, credentials & managed agent!
        for method, path, body in (
            ("GET", "/", None),
            ("GET", "/api/state", None),
            ("GET", "/api/file?path=secret.txt", None),
            ("POST", "/api/credentials", {"provider": "openai", "key": "x"}),
            ("POST", "/api/chat", {"message": "run bash"}),
            ("POST", "/v1/chat/completions", {"model": "localkoder-agent", "messages": [{"role": "user", "content": "ls"}]}),
        ):
            c_blk, _, _ = self._req(method, path, body=body, headers=bearer)
            self.assertEqual(c_blk, 403, f"Expected 403 for {method} {path}, got {c_blk}")

    def test_brute_force_ip_lockout_and_audit_log_0600(self) -> None:
        attacker_hdr = {"Authorization": "Bearer lk_sk_wrong_key", "CF-Connecting-IP": "203.0.113.77"}
        for _ in range(5):
            c, _, _ = self._req("GET", "/v1/models", headers=attacker_hdr)
            self.assertEqual(c, 401)

        # 6th attempt from attacker IP is locked out (HTTP 429) EVEN WITH THE VALID KEY!
        c_lock, hdrs_lock, _ = self._req(
            "GET",
            "/v1/models",
            headers={"Authorization": f"Bearer {self.key}", "CF-Connecting-IP": "203.0.113.77"},
        )
        self.assertEqual(c_lock, 429)
        self.assertIn("Retry-After", hdrs_lock)

        # Legitimate client on a different IP is unaffected!
        c_ok, _, _ = self._req(
            "GET",
            "/v1/models",
            headers={"Authorization": f"Bearer {self.key}", "CF-Connecting-IP": "198.51.100.55"},
        )
        self.assertEqual(c_ok, 200)

        # Audit log is strictly chmod 0600 and NEVER contains raw API key
        self.assertTrue(self.audit_path.is_file())
        self.assertEqual(stat.S_IMODE(os.stat(self.audit_path).st_mode), 0o600)
        raw_log = self.audit_path.read_text(encoding="utf-8")
        self.assertNotIn(self.key, raw_log)
        entries = read_audit_logs(limit=20, audit_file=self.audit_path)
        self.assertTrue(any(e["status"] == 429 and e["ip"] == "203.0.113.77" for e in entries))

    def test_payload_size_limit_returns_413_and_expired_key_returns_401(self) -> None:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.putrequest("POST", "/v1/chat/completions")
        conn.putheader("Authorization", f"Bearer {self.key}")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(20 * 1024 * 1024))  # > 16 MiB cap
        conn.endheaders()
        resp = conn.getresponse()
        self.assertEqual(resp.status, 413)
        conn.close()

        # Expired token is rejected immediately
        self.state.token_expires_at = time.time() - 10.0
        c_exp, _, _ = self._req(
            "GET",
            "/v1/models",
            headers={"Authorization": f"Bearer {self.key}", "CF-Connecting-IP": "198.51.100.88"},
        )
        self.assertEqual(c_exp, 401)

    def test_lk_connect_client_pairing_ping_and_disconnect_roundtrip(self) -> None:
        with patch.object(rg, "KEYS_FILE", self.tmp_p / "keys.json"), \
             patch.object(rh, "REMOTE_HOST_FILE", self.tmp_p / "remote_host.json"), \
             patch.object(st_mod, "LOCALCODER_STACK", self.tmp_p / "stack.json"), \
             patch.object(st_mod, "LOCALFIT_STACK", self.tmp_p / "lf_stack.json"):
            res = connect_remote_host(self.base, self.key)
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["model"], "qwen4-35b-a3b")
            self.assertEqual(res["mode"], "compute")
            self.assertEqual(stat.S_IMODE(os.stat(self.tmp_p / "keys.json").st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(os.stat(self.tmp_p / "remote_host.json").st_mode), 0o600)

            ping = ping_remote_host()
            self.assertTrue(ping["ok"], ping)
            self.assertEqual(ping["active_model"], "qwen4-35b-a3b")

            disc = disconnect_remote_host()
            self.assertTrue(disc["ok"])
            self.assertEqual(set(disc["cleared_modalities"]), {"llm", "image", "video", "audio"})

    def test_hardened_seatbelt_profile_and_managed_workspace_guard_and_gui_markers(self) -> None:
        # Refuses ~ and /
        ok_home, _ = is_safe_managed_workspace(Path.home())
        ok_root, _ = is_safe_managed_workspace(Path("/"))
        ok_box, _ = is_safe_managed_workspace(self.tmp_p / "sandbox")
        self.assertFalse(ok_home)
        self.assertFalse(ok_root)
        self.assertTrue(ok_box)

        prof = _build_seatbelt_profile(self.tmp_p / "sandbox", offline=True, strict_home=True)
        for sensitive in (
            ".ssh", ".aws", ".gnupg", ".kube", "Library/Keychains",
            "Google/Chrome", "server_key.json", "server_audit.jsonl",
            "Desktop", "Documents", "Downloads", "(deny network*)",
        ):
            self.assertIn(sensitive, prof, f"Seatbelt profile missing protection for {sensitive}")

        # Codex-style Host & Connect GUI markers present in Web Studio
        for marker in (
            'id="rmTabHost"',
            'id="rmTabClient"',
            'id="rmHostScopeSel"',
            'id="rmConnectCmdOut"',
            'id="rmClientUrlIn"',
            'id="rmClientKeyIn"',
            "connectRemoteHostUI()",
            "rotateHostKeyUI()",
        ):
            self.assertIn(marker, WEBCHAT_HTML, f"Missing Remote Host GUI marker: {marker}")


if __name__ == "__main__":
    unittest.main()
