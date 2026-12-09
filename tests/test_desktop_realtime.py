"""Tests for Dynamic Free-Port Binding, Native Desktop App helpers, and Dual Realtime Voice/SMS Engine."""
from __future__ import annotations

import base64
import json
import socket
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

from localcoder.desktop_app import _should_run_cli_mode, install_cli_command, resolve_desktop_workspace
from localcoder.engine.hardware import is_port_in_use, pick_free_port
from localcoder.engine.realtime_voice import get_realtime_status, rank_realtime_models, run_realtime_sms, run_realtime_voice_turn
from localcoder.web_ui import make_web_server


class DynamicPortAndDesktopTests(unittest.TestCase):
    def test_pick_free_port_skips_actively_occupied_port(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker:
            blocker.bind(("127.0.0.1", 0))
            blocker.listen(1)
            busy_port = int(blocker.getsockname()[1])
            self.assertTrue(is_port_in_use(busy_port))
            chosen = pick_free_port(preferred=(busy_port, busy_port + 1, busy_port + 2))
            self.assertNotEqual(chosen, busy_port)
            self.assertGreater(chosen, 0)

    def test_make_web_server_dynamically_falls_back_when_requested_port_is_busy(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker:
            blocker.bind(("127.0.0.1", 0))
            blocker.listen(1)
            busy_port = int(blocker.getsockname()[1])
            with tempfile.TemporaryDirectory() as td:
                srv, state, url = make_web_server(
                    cwd=Path(td),
                    host="127.0.0.1",
                    port=busy_port,
                    sessions_dir=Path(td) / "sessions",
                )
                try:
                    self.assertNotEqual(state.port, busy_port)
                    self.assertEqual(state.port, int(srv.server_address[1]))
                    self.assertIn(f":{state.port}/", url)
                finally:
                    srv.server_close()

    def test_desktop_cli_mode_detection_and_cli_install(self) -> None:
        self.assertFalse(_should_run_cli_mode(["/Applications/LocalKoder.app/Contents/MacOS/LocalKoder"]))
        self.assertFalse(_should_run_cli_mode(["/Applications/LocalKoder.app/Contents/MacOS/LocalKoder", "-psn_0_12345"]))
        self.assertFalse(_should_run_cli_mode(["LocalKoder", "app"]))
        self.assertTrue(_should_run_cli_mode(["LocalKoder", "mcp", "doctor"]))
        self.assertTrue(_should_run_cli_mode(["/usr/local/bin/lk"]))

        with tempfile.TemporaryDirectory() as td:
            res = install_cli_command(target_dir=Path(td))
            self.assertTrue(res["ok"], res)
            self.assertTrue((Path(td) / "lk").is_file())
            self.assertTrue((Path(td) / "localkoder").is_file())

        with tempfile.TemporaryDirectory() as td:
            ws = resolve_desktop_workspace(Path(td) / "demo_proj")
            self.assertTrue(ws.is_dir())

        # Verify every runtime import used by launch_desktop_app resolves cleanly
        from localcoder.engine.hardware import evict_local_models
        from localcoder.engine.plugins import get_dynamic_mcp_registry
        from localcoder.engine.preview import install_plugin_target
        from localcoder.engine.voice import get_mlx_stt_manager
        from localcoder.web_ui import WEBCHAT_HTML, _clear_runtime_state, _write_runtime_state, make_web_server
        self.assertTrue(callable(evict_local_models))
        self.assertTrue(callable(get_dynamic_mcp_registry))
        self.assertTrue(callable(install_plugin_target))
        self.assertTrue(callable(get_mlx_stt_manager))
        self.assertTrue(callable(_write_runtime_state))
        self.assertTrue(callable(_clear_runtime_state))
        self.assertTrue(callable(make_web_server))
        self.assertIn('rel="icon"', WEBCHAT_HTML)
        self.assertIn("#0ea5e9", WEBCHAT_HTML)

    def test_qwen4_ud_q2_k_xl_is_ranked_number_one_matching_24gb_benchmark(self) -> None:
        from unittest.mock import patch
        import localcoder.engine.catalog as cat_mod
        from localcoder.engine.catalog import get_compatibility_leaderboard, list_picker_entries, pick_best_quant

        fake_m4 = {
            "chip": "Apple M4 Pro",
            "total_ram_gb": 24.0,
            "gpu_budget_gb": 17.8,
            "gpu_kind": "metal",
            "bandwidth_gbps": 273.0,
        }
        with patch.object(cat_mod, "get_hardware_profile", return_value=fake_m4), \
             patch("localcoder.engine.hardware.get_hardware_profile", return_value=fake_m4), \
             patch("localcoder.engine.realtime_voice.get_hardware_profile", return_value=fake_m4):
            lb = get_compatibility_leaderboard(use_case="all", budget_gb=17.8, limit=10)
            top = lb["rows"][0]
            self.assertEqual(top["repo_id"], "unsloth/Qwen4-35B-A3B-GGUF")
            self.assertEqual(top["quant"], "UD-Q2_K_XL")
            self.assertEqual(top["verdict"], "ok")
            self.assertGreaterEqual(top["score_4d"], 95)

            ranked_rt = rank_realtime_models()
            self.assertIn("Qwen4-35B-A3B", ranked_rt[0]["label"])

            # pick_best_quant must choose benchmark winner UD-Q2_K_XL over tighter UD-Q3_K_XL
            sample_rows = [
                {"quant": "UD-Q2_K_XL", "verdict": "ok", "score_4d": 95, "quality": 95, "size_gb": 25.8, "benchmark_rank": 1},
                {"quant": "UD-IQ3_XXS", "verdict": "ok", "score_4d": 90, "quality": 91, "size_gb": 26.8, "benchmark_rank": 2},
                {"quant": "UD-Q3_K_XL", "verdict": "mmap", "score_4d": 80, "quality": 82, "size_gb": 28.8, "benchmark_rank": 3},
            ]
            self.assertEqual(pick_best_quant(sample_rows)["quant"], "UD-Q2_K_XL")

            entries = list_picker_entries(include_live=False, budget_gb=17.8)
            pre = [e for e in entries if e.get("tab") == "Pre-Tested"]
            self.assertEqual(pre[0]["repo_id"], "unsloth/Qwen4-35B-A3B-GGUF")
            self.assertEqual(pre[0]["quant"], "UD-Q2_K_XL")


class DualRealtimeVoiceAndWebEndpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.srv, self.state, _ = make_web_server(
            cwd=Path(self.tmp.name),
            host="127.0.0.1",
            port=0,
            sessions_dir=Path(self.tmp.name) / "sessions",
        )
        self.base = f"http://127.0.0.1:{self.state.port}"
        self.th = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.th.start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.tmp.cleanup()

    def test_realtime_status_and_workspace_switch_endpoints(self) -> None:
        ranked = rank_realtime_models()
        self.assertGreaterEqual(len(ranked), 3)
        self.assertIn("Qwen4", ranked[0]["label"] + "".join(r["label"] for r in ranked))

        with urllib.request.urlopen(f"{self.base}/api/realtime/status", timeout=5) as r:
            d = json.loads(r.read().decode("utf-8"))
            self.assertTrue(d["ok"])
            self.assertIn("local", d["modes"])
            self.assertIn("gemini_live", d["modes"])
            self.assertIn(f":{self.state.port}/api/realtime/turn", d["phoneagent_endpoints"]["voice_turn"])

        new_dir = Path(self.tmp.name) / "switched_ws"
        req = urllib.request.Request(
            f"{self.base}/api/workspace/select",
            data=json.dumps({"path": str(new_dir)}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            d = json.loads(r.read().decode("utf-8"))
            self.assertTrue(d["ok"])
            self.assertEqual(Path(d["cwd"]).resolve(), new_dir.resolve())
            self.assertEqual(self.state.cwd.resolve(), new_dir.resolve())

    def test_realtime_voice_turn_and_sms_with_mock_local_llm(self) -> None:
        fake_llm = {
            "model": "unsloth/Qwen4-35B-A3B-GGUF",
            "choices": [{
                "message": {
                    "content": "<think>short check</think>Hello! Your table for two is confirmed for 7 PM.",
                    "tool_calls": [{
                        "id": "tc_1",
                        "function": {"name": "create_order", "arguments": '{"party_size": 2}'},
                    }],
                }
            }],
        }
        with patch("localcoder.engine.realtime_voice._resolve_local_llm", return_value=("http://127.0.0.1:8089/v1", "unsloth/Qwen4-35B-A3B-GGUF")), \
             patch("localcoder.engine.realtime_voice._call_openai_chat", return_value=fake_llm), \
             patch("localcoder.engine.realtime_voice.synth_pcm24k_local", return_value=(b"\x01\x02" * 480, "kokoro-82m")):
            turn = run_realtime_voice_turn(text="Book a table for two at 7 PM", provider="local")
            self.assertTrue(turn["ok"])
            self.assertEqual(turn["provider"], "local_realtime")
            self.assertEqual(turn["cost_usd"], 0.0)
            self.assertNotIn("<think>", turn["output_transcript"])
            self.assertEqual(len(turn["tool_calls"]), 1)
            self.assertEqual(turn["tool_calls"][0]["name"], "create_order")
            self.assertGreater(len(base64.b64decode(turn["audio_pcm24k_b64"])), 0)

            sms = run_realtime_sms(incoming_body="Are you open tonight?", provider="local")
            self.assertTrue(sms["ok"])
            self.assertEqual(sms["cost_usd"], 0.0)
            self.assertIn("confirmed", sms["reply"])

    def test_modal_prewarm_skeleton_and_fast_hw_cache(self):
        import time
        from localcoder.web_ui import WEBCHAT_HTML
        from localcoder.engine.hardware import get_hardware_profile

        # UI ships instant pre-warm, shimmer skeletons, refresh button spinner, and stable min-height
        for marker in (
            "prewarmModelsCache",
            "renderModalSkeleton",
            "modalRefreshBtn",
            "min-height:440px",
            "lkShimmer",
            "cmp-skel",
            "plg-skel",
        ):
            self.assertIn(marker, WEBCHAT_HTML)

        # Warm get_hardware_profile() cache completes in <2ms for repeated modal scoring calls
        get_hardware_profile(force_refresh=True)
        t0 = time.perf_counter()
        for _ in range(50):
            hw = get_hardware_profile()
            self.assertIn("gpu_budget_gb", hw)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 50.0, f"Expected cached hardware profile loop <50ms, got {elapsed_ms:.1f}ms")

    def test_desktop_singleton_lock_and_focus_endpoint(self):
        from localcoder.desktop_app import (
            acquire_desktop_singleton_lock,
            focus_existing_desktop_instance,
            release_desktop_singleton_lock,
        )
        from localcoder.web_ui import make_web_server

        with tempfile.TemporaryDirectory() as td:
            lock_file = Path(td) / "desktop.lock"
            fh1 = acquire_desktop_singleton_lock(lock_file)
            self.assertIsNotNone(fh1)
            # Second acquisition while first is held must be blocked
            fh2 = acquire_desktop_singleton_lock(lock_file)
            self.assertIsNone(fh2)

            # Focus endpoint on loopback brings existing instance forward
            srv, state, _url = make_web_server(cwd=Path(td), port=0)
            focused_ev = threading.Event()
            state._focus_cb = focused_ev.set  # type: ignore[attr-defined]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                rt = Path(td) / "runtime.json"
                rt.write_text(json.dumps({"pid": 0, "port": srv.server_address[1], "mode": "desktop"}))
                ok = focus_existing_desktop_instance(runtime_file=rt, lock_path=Path(td) / "none.lock")
                self.assertTrue(ok)
                self.assertTrue(focused_ev.wait(timeout=2.0))
            finally:
                srv.shutdown()
                srv.server_close()

            # Once released, a new instance can acquire the lock cleanly
            release_desktop_singleton_lock(fh1)
            fh3 = acquire_desktop_singleton_lock(lock_file)
            self.assertIsNotNone(fh3)
            release_desktop_singleton_lock(fh3)


if __name__ == "__main__":
    unittest.main()
