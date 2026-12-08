"""Wave 1.5 tests: AnvilTerm voice pill + ledger, Self-Hosted Compute benchmark & BYOC, and Secure --tunnel + QR."""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from localcoder.engine.compute import (
    deploy_all_in_one_stack,
    get_compute_profile,
    run_local_compute_benchmark,
)
from localcoder.engine.tunnel import TunnelManager, qr_matrix, qr_to_svg, qr_to_terminal
from localcoder.engine.voice import get_voice_capabilities, get_voice_usage
from localcoder.web_ui import WEBCHAT_HTML, make_web_server


class Wave15UnitTests(unittest.TestCase):
    def test_qr_encoder_short_and_long(self) -> None:
        short_url = "https://bright-ocean.trycloudflare.com/?token=abc123XYZ"
        long_url = "https://long-subdomain-localkoder-demo.trycloudflare.com/?token=" + "A" * 64
        for u in (short_url, long_url):
            mat = qr_matrix(u)
            self.assertEqual(len(mat), len(mat[0]))
            self.assertGreaterEqual(len(mat), 21)
            svg = qr_to_svg(u)
            self.assertIn("<svg", svg)
            self.assertIn("<path", svg)
            term = qr_to_terminal(u)
            self.assertGreaterEqual(len(term.splitlines()), 10)

    def test_local_compute_benchmark_and_partner_links(self) -> None:
        rep = run_local_compute_benchmark()
        self.assertTrue(rep["ok"])
        self.assertIn(rep["verdict"], ("local_full", "local_safe_swap", "cloud_recommended"))
        self.assertEqual(len(rep["modalities"]), 6)
        ids = [m["id"] for m in rep["modalities"]]
        self.assertEqual(ids, ["llm", "image", "video", "audio", "voice", "mesh3d"])
        self.assertIn("hardware", rep)
        self.assertIn("credentials", rep)
        self.assertIn("modal", rep["partner_links"])
        self.assertIn("runpod", rep["partner_links"])

        # Public offline evaluation notebook exists and is valid nbformat 4 (zero tunnels)
        eval_nb = Path(__file__).resolve().parent.parent / "notebooks" / "localkoder_offline_eval.ipynb"
        if eval_nb.is_file():
            parsed = json.loads(eval_nb.read_text(encoding="utf-8"))
            self.assertEqual(parsed["nbformat"], 4)
            self.assertGreaterEqual(len(parsed["cells"]), 6)

    def test_deploy_all_in_one_dry_run(self) -> None:
        for prov in ("modal", "runpod"):
            res = deploy_all_in_one_stack(provider=prov, mode="all", budget="1h", max_usd=1.0, dry_run=True)
            self.assertTrue(res["ok"], f"{prov} dry_run failed: {res}")
            self.assertIn("guard", res)

    def test_voice_capabilities_include_usage_and_kokoro(self) -> None:
        caps = get_voice_capabilities()
        self.assertIn("usage", caps)
        self.assertIn("total_usd", caps["usage"])
        self.assertIn("kokoro_ready", caps["local"])
        self.assertIn("gemini", caps["cloud_keys"])
        u = get_voice_usage()
        self.assertIn("month", u)

    def test_webchat_html_contains_wave15_ui(self) -> None:
        for marker in (
            'id="lkVoiceOverlay"',
            'id="lkVoiceWave"',
            'id="lkVoiceTranscript"',
            'id="lkVoiceChip"',
            'id="computeModal"',
            'id="computePill"',
            'id="tunnelModal"',
            'id="phonePill"',
            "toggleAnvilVoice()",
            "openComputeModal()",
            "openTunnelModal()",
        ):
            self.assertIn(marker, WEBCHAT_HTML, f"Missing Wave 1.5 marker: {marker}")


class Wave15ServerIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.srv, self.state, self.url = make_web_server(
            cwd=Path(self.tmp.name),
            host="127.0.0.1",
            port=0,
            tunnel="auto",  # forces pairing token auth!
            sessions_dir=Path(self.tmp.name) / "sessions",
        )
        self.port = self.srv.server_address[1]
        self.state.port = self.port
        self.base = f"http://127.0.0.1:{self.port}"
        self.th = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.th.start()

    def tearDown(self) -> None:
        self.state.tunnel_mgr.stop()
        self.srv.shutdown()
        self.srv.server_close()
        self.tmp.cleanup()

    def test_tunnel_token_auth_and_httponly_cookie_flow(self) -> None:
        self.assertTrue(len(self.state.token) >= 16)
        # 1. Unauthenticated request MUST fail with 401
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(f"{self.base}/api/compute/benchmark", timeout=5)
        self.assertEqual(ctx.exception.code, 401)

        # 2. Visiting /?token=... sets HttpOnly SameSite=Lax cookie
        with urllib.request.urlopen(f"{self.base}/?token={self.state.token}", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            set_cookie = resp.headers.get("Set-Cookie") or ""
            self.assertIn(f"lk_session={self.state.token}", set_cookie)
            self.assertIn("HttpOnly", set_cookie)
            self.assertIn("SameSite=Lax", set_cookie)

        # 3. Subsequent API call authenticated purely by Cookie succeeds!
        cookie_hdr = {"Cookie": f"lk_session={self.state.token}"}
        req = urllib.request.Request(f"{self.base}/api/compute/benchmark", headers=cookie_hdr)
        with urllib.request.urlopen(req, timeout=8) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(data["ok"])
            self.assertEqual(len(data["modalities"]), 6)

        # 4. Compute profile endpoint
        req_pr = urllib.request.Request(f"{self.base}/api/compute/profile", headers=cookie_hdr)
        with urllib.request.urlopen(req_pr, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            pr = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(pr["ok"])
            self.assertIn("profile", pr)

        # 5. Tunnel status endpoint
        req_ts = urllib.request.Request(f"{self.base}/api/tunnel/status", headers=cookie_hdr)
        with urllib.request.urlopen(req_ts, timeout=5) as resp:
            st = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(st["ok"])
            self.assertFalse(st["running"])
            self.assertIn("cloudflare", st["available"])


if __name__ == "__main__":
    unittest.main()
