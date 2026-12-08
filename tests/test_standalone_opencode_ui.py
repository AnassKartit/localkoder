"""Tests for standalone LocalCoder v0.5 engine (hardware, catalog, remote GPUs, stack, OpenCode UI)."""
from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path
from unittest.mock import patch

from rich.console import Console

from localcoder.engine.catalog import (
    get_quant_quality,
    list_picker_entries,
    parse_model_spec,
    pick_best_quant,
)
from localcoder.engine.hardware import evaluate_quant_fit, get_hardware_profile, max_safe_model_gb
from localcoder.engine.remote_gpu import (
    get_credential,
    modal_connect,
    modal_deploy_llm,
    parse_budget_seconds,
    runpod_launch,
    save_credential,
)
from localcoder.engine.stack import get_active_llm, load_stack, set_modality_endpoint
from localcoder.opencode_ui import (
    fuzzy_filter_entries,
    render_opencode_header,
    render_quant_survey,
    render_stack_and_remote_status,
)


def test_hardware_and_fit_scoring():
    hw = get_hardware_profile()
    assert hw["total_ram_gb"] > 0
    assert hw["gpu_budget_gb"] > 0
    assert max_safe_model_gb(17.8) > 10.0

    ok_fit = evaluate_quant_fit(12.0, ctx=16384, budget_gb=17.8)
    assert ok_fit["verdict"] == "ok"

    over_fit = evaluate_quant_fit(24.0, ctx=32768, budget_gb=17.8, total_ram_gb=24.0)
    assert over_fit["verdict"] == "over"
    assert "Modal" in over_fit["cloud_hint"]

    moe_mmap = evaluate_quant_fit(25.8, ctx=32768, budget_gb=17.8, is_moe=True, total_ram_gb=24.0)
    assert moe_mmap["verdict"] == "mmap"
    assert "--load-mode mmap" in moe_mmap["cloud_hint"]


def test_survey_filters_mtp_drafter_heads_and_detects_moe_mmap():
    import io
    import json
    from localcoder.engine import catalog

    fake_tree = [
        {"type": "file", "path": "MTP/mtp-Qwen4-35B-A3B-Q6_K.gguf", "size": int(1.68 * (1024**3))},
        {"type": "file", "path": "mmproj-F16.gguf", "size": int(0.84 * (1024**3))},
        {"type": "file", "path": "UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf", "size": int(15.0 * (1024**3))},
        {"type": "file", "path": "UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf", "size": int(10.8 * (1024**3))},
        {"type": "file", "path": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "size": int(23.0 * (1024**3))},
        {"type": "file", "path": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "size": int(10.8 * (1024**3))},
    ]

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    fake_hw = {"chip": "Apple M4 Pro", "total_ram_gb": 24.0, "gpu_budget_gb": 17.8}
    with patch("urllib.request.urlopen", return_value=_FakeResp(json.dumps(fake_tree).encode())):
        with patch.object(catalog, "get_hardware_profile", return_value=fake_hw):
            with patch("localcoder.engine.hardware.get_hardware_profile", return_value=fake_hw):
                res = catalog.survey_hf_quants("unsloth/Qwen4-35B-A3B-GGUF", ctx=32768, budget_gb=17.8)
    assert res["is_moe"] is True
    assert len(res["draft_files"]) == 1
    assert all("mtp" not in r["quant"].lower() for r in res["rows"])
    assert res["recommended"] is not None
    assert res["recommended"]["quant"] == "UD-Q2_K_XL"
    assert res["recommended"]["verdict"] in ("ok", "mmap")


def test_opencode_provider_model_parsing():
    s1 = parse_model_spec("openrouter/anthropic/claude-sonnet-4")
    assert s1.provider == "openrouter"
    assert s1.model == "anthropic/claude-sonnet-4"
    assert "openrouter.ai" in (s1.api_base or "")

    s2 = parse_model_spec("modal/unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL")
    assert s2.provider == "modal"
    assert s2.model == "unsloth/Qwen4-35B-A3B-GGUF"
    assert s2.quant == "UD-Q4_K_XL"

    s3 = parse_model_spec("runpod/unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K_XL")
    assert s3.provider == "runpod" and s3.quant == "UD-Q6_K_XL"

    s4 = parse_model_spec("ollama/qwen3:32b")
    assert s4.provider == "ollama" and s4.model == "qwen3:32b" and "11434" in (s4.api_base or "")

    assert get_quant_quality("UD-Q4_K_XL") > get_quant_quality("UD-Q2_K_XL")
    best = pick_best_quant([
        {"quant": "UD-Q2_K_XL", "size_gb": 14.8, "quality": 54, "verdict": "ok"},
        {"quant": "UD-Q4_K_XL", "size_gb": 22.0, "quality": 82, "verdict": "over"},
    ])
    assert best and best["quant"] == "UD-Q2_K_XL"


def test_remote_gpu_dry_runs_and_0600_credentials_and_stack():
    assert parse_budget_seconds("30m") == 1800
    assert parse_budget_seconds("2h") == 7200

    with tempfile.TemporaryDirectory() as tmp:
        with patch.dict(os.environ, {"HOME": tmp}, clear=False):
            import localcoder.engine.remote_gpu as rg
            import localcoder.engine.stack as st

            rg.KEYS_FILE = Path(tmp) / ".localcoder/keys.json"
            rg.ACTIVE_REMOTE_FILE = Path(tmp) / ".localcoder/active_remote.json"
            st.LOCALCODER_STACK = Path(tmp) / ".localcoder/stack.json"
            st.LOCALFIT_STACK = Path(tmp) / ".localfit/stack.json"

            p = save_credential("runpod", "rp_test_dummy_key")
            assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
            assert get_credential("runpod") == "rp_test_dummy_key"

            rp = runpod_launch("unsloth/Qwen4-35B-A3B-GGUF", quant="UD-Q4_K_XL", budget="1h", dry_run=True)
            assert rp["ok"] and rp["dry_run"] and rp["max_runtime_s"] == 3600
            assert "podTerminate" in rp["startup_cmd"]  # hard self-terminating reaper!

            md = modal_deploy_llm("unsloth/Qwen4-35B-A3B-GGUF", quant="UD-Q4_K_XL", dry_run=True)
            assert md["ok"] and md["dry_run"] and md["provider"] == "modal"

            mc = modal_connect("https://example.modal.run", model="ltx-2.5-22b", modality="video")
            assert mc["ok"]
            set_modality_endpoint("llm", "local", "http://127.0.0.1:8897/v1", model="qwen4-35b-a3b", ctx=32768)
            loaded = load_stack()
            assert loaded["video"]["backend"] == "modal"
            assert get_active_llm()["model"] == "qwen4-35b-a3b"


def test_opencode_ui_fuzzy_filter_and_renderers():
    entries = list_picker_entries(include_live=False, budget_gb=17.8)
    assert len(entries) >= 10
    m_only = fuzzy_filter_entries(entries, query="modal qwen4", tab="Remote GPU")
    assert len(m_only) >= 1 and all(e["provider"] == "modal" for e in m_only)

    con = Console(record=True, width=100)
    render_opencode_header(con, model_id="local/qwen4-35b-a3b", api_base="http://127.0.0.1:8897/v1", ctx_tokens=32768)
    render_quant_survey(con, {
        "repo_id": "unsloth/Qwen4-35B-A3B-GGUF",
        "budget_gb": 17.8,
        "mmproj_gb": 0.0,
        "recommended": {"quant": "UD-Q2_K_XL"},
        "rows": [{
            "quant": "UD-Q2_K_XL", "shards": 2, "size_gb": 14.8, "peak_gb": 17.5, "pct": 98,
            "quality": 54, "quality_label": "fair", "quality_color": "yellow",
            "verdict": "warn", "cloud_hint": "",
        }],
    })
    render_stack_and_remote_status(con)
    out = con.export_text()
    assert ("LocalKoder" in out or "localcoder" in out) and "UD-Q2_K_XL" in out and "Unified Stack" in out


def test_4d_llmfit_scoring_bandwidth_moe_and_compat_leaderboard():
    from localcoder.engine.catalog import get_compatibility_leaderboard, parse_params_from_repo
    from localcoder.engine.hardware import estimate_tok_s, lookup_memory_bandwidth_gbps
    from localcoder.opencode_ui import render_compat_table

    assert lookup_memory_bandwidth_gbps(chip="Apple M4 Pro") == 273.0
    assert lookup_memory_bandwidth_gbps(gpu_name="NVIDIA RTX 4090", gpu_kind="cuda") == 1008.0

    # Sparse MoE (3B active / 35B total) decodes dramatically faster than dense 35B of equal weight size
    moe_tps = estimate_tok_s(25.8, bandwidth_gbps=273.0, gpu_kind="metal", verdict="mmap", is_moe=True, total_params_b=35.0, active_params_b=3.0)
    dense_tps = estimate_tok_s(25.8, bandwidth_gbps=273.0, gpu_kind="metal", verdict="ok", is_moe=False, total_params_b=35.0, active_params_b=35.0)
    assert moe_tps > dense_tps * 3.0 and moe_tps >= 30.0

    tot, act, is_moe = parse_params_from_repo("unsloth/Qwen4-35B-A3B-GGUF")
    assert (tot, act, is_moe) == (35.0, 3.0, True)

    compat = get_compatibility_leaderboard(use_case="coding", budget_gb=17.8)
    assert len(compat["rows"]) >= 5
    assert all("coding" in r["use_cases"] for r in compat["rows"])
    assert all(0 <= r["score_4d"] <= 100 for r in compat["rows"])

    con = Console(record=True, width=120)
    render_compat_table(con, compat)
    txt = con.export_text()
    assert "4D Compatibility Matrix" in txt and "qwen4-35b-a3b" in txt


def test_inline_provider_dropdown_autocomplete_and_filters():
    from localcoder.opencode_ui import build_inline_completions

    cmds = {"/model": "Switch model", "/compat": "4D fit", "/quants": "Quant fit", "/remote": "Remote GPU"}
    entries = list_picker_entries(include_live=False, budget_gb=17.8)

    # Provider filter pill & inline shorthand (`@runpod`, `modal/qwen4`)
    rp_only = fuzzy_filter_entries(entries, query="@runpod qwen4")
    assert rp_only and all(e["provider"] == "runpod" for e in rp_only)
    md_only = fuzzy_filter_entries(entries, query="modal/qwen4")
    assert md_only and all(e["provider"] == "modal" for e in md_only)
    vis_only = fuzzy_filter_entries(entries, use_case="vision")
    assert vis_only and all("vision" in e.get("use_cases", []) for e in vis_only)

    # `/model ` shows provider dropdown prefixes + models
    c_prov = build_inline_completions("/model ", cmds, entries=entries)
    labels = [x[0] for x in c_prov]
    assert "modal/" in labels and "runpod/" in labels and "huggingface/" in labels

    # `/model modal/` narrows dropdown strictly to Modal entries
    c_md = build_inline_completions("/model modal/", cmds, entries=entries)
    assert len(c_md) >= 2 and all(x[0].startswith("modal/") for x in c_md)

    # `/quants qwen4` autocompletes pre-tested HuggingFace repo ids
    c_q = build_inline_completions("/quants qwen4", cmds, entries=entries)
    assert any("unsloth/Qwen4-35B-A3B-GGUF" == x[0] for x in c_q)

    # `/remote ` & `/remote modal ` autocomplete subcommands & repos+quants
    c_rem = build_inline_completions("/remote ", cmds, entries=entries)
    assert any(x[0] == "modal" for x in c_rem) and any(x[0] == "runpod" for x in c_rem)
    c_rem_m = build_inline_completions("/remote modal qwen4", cmds, entries=entries)
    assert any("unsloth/Qwen4-35B-A3B-GGUF:" in x[0] for x in c_rem_m)

    # `/compat ` autocompletes use-case tags
    c_cmp = build_inline_completions("/compat ", cmds, entries=entries)
    assert any(x[0] == "coding" for x in c_cmp) and any(x[0] == "moe" for x in c_cmp)


def test_live_monitor_optimal_flags_and_isolated_moe_dense_calibration():
    import localcoder.engine.hardware as hw_mod
    from localcoder.engine.hardware import build_optimal_launch_cmd, get_calibration_factor, record_measured_speed
    from localcoder.engine.monitor import collect_live_snapshot, render_monitor_view

    # Optimal launch flags include P-core thread count, quantized KV, cache-reuse, and MoE mmap
    opt = build_optimal_launch_cmd(
        "unsloth/Qwen4-35B-A3B-GGUF",
        quant="UD-Q2_K_XL",
        ctx=32768,
        is_moe=True,
        verdict="mmap",
    )
    assert "-fa on" in opt["cmd"]
    assert "-ctk q4_0 -ctv q4_0" in opt["cmd"]
    assert "--cache-reuse 256" in opt["cmd"]
    assert "--fit on --load-mode mmap" in opt["cmd"]
    assert f"-t {opt['perf_cores']}" in opt["cmd"]

    # Calibration buckets stay strictly isolated (MoE calibration must NEVER corrupt Dense factor!)
    with tempfile.TemporaryDirectory() as tmp:
        orig_cal = hw_mod.CALIBRATION_FILE
        try:
            hw_mod.CALIBRATION_FILE = Path(tmp) / "calibration.json"
            record_measured_speed("qwen4-35b-a3b", measured_tps=52.0, theoretical_tps=40.0, is_moe=True, ttft_ms=120.0)
            assert get_calibration_factor(is_moe=True) == 1.3
            assert get_calibration_factor(is_moe=False) == 1.0  # untouched!
        finally:
            hw_mod.CALIBRATION_FILE = orig_cal

    snap = collect_live_snapshot()
    assert snap["hardware"]["bandwidth_gbps"] > 0
    assert snap["memory"]["pressure"] in ("normal", "warn", "critical")
    con = Console(record=True, width=110)
    con.print(render_monitor_view(snap))
    txt = con.export_text()
    assert "LocalKoder Live GPU" in txt and "Efficiency Advisor" in txt


def test_busy_port_skip_and_all_modality_media_compat():
    import socket
    from localcoder.engine.catalog import get_media_compatibility
    from localcoder.engine.hardware import pick_free_port
    from localcoder.opencode_ui import render_media_compat_table

    # Bind a localhost socket and prove pick_free_port skips the busy port automatically
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker:
        blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        busy_port = blocker.getsockname()[1]
        picked = pick_free_port(preferred=(busy_port, busy_port + 1))
        assert picked != busy_port

    # All-modality (image + voice + video) hardware fit scoring
    for mod in ("image", "voice", "video", "media"):
        res = get_media_compatibility(modality=mod, budget_gb=17.8)
        assert len(res["rows"]) >= 3
    full = get_media_compatibility(modality="media", budget_gb=17.8)
    con = Console(record=True, width=120)
    render_media_compat_table(con, full)
    out = con.export_text()
    assert "IMAGE" in out and "VOICE" in out and "VIDEO" in out


def test_lc_web_multimodal_gemma_studio_and_security():
    import base64
    import json
    import shutil
    import threading
    import urllib.error
    import urllib.request
    from localcoder.web_ui import _execute_web_tool, make_web_server

    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        srv, st, url = make_web_server(cwd=ws, host="127.0.0.1", port=None, api_base="", model="")
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = url.rstrip("/")
            # 1. HTML WebChat UI loads cleanly with zero external CDN deps
            html = urllib.request.urlopen(f"{base}/", timeout=5).read().decode("utf-8")
            assert "LocalKoder" in html and "MedGemma 2" in html and "OpenLocalVideos" in html

            # 2. Full Google Gemma & MedGemma 2 catalog exposed via API
            gemma = json.loads(urllib.request.urlopen(f"{base}/api/compat?use_case=gemma", timeout=5).read())
            aliases = {r["alias"] for r in gemma["rows"]}
            assert {"gemma-4-26b-a4b", "gemma-4-12b", "gemma-4-e4b", "gemma-4-e2b", "medgemma-2-26b-a4b", "medgemma-2-e4b"}.issubset(aliases)

            # 3. Real PNG scanner / medical image upload
            import io as _io
            from PIL import Image as _PILImage

            _buf = _io.BytesIO()
            _PILImage.new("RGB", (64, 64), (30, 120, 220)).save(_buf, format="PNG")
            png_bytes = _buf.getvalue()
            req = urllib.request.Request(
                f"{base}/api/upload",
                data=json.dumps({"name": "chest_scanner.png", "mime": "image/png", "data_b64": base64.b64encode(png_bytes).decode()}).encode(),
                headers={"Content-Type": "application/json"},
            )
            up = json.loads(urllib.request.urlopen(req, timeout=5).read())
            assert up["ok"] and up["kind"] == "image" and up["width"] == 64 and up["data_url"].startswith("data:image/")

            # 4. Audio upload returns playable URL + base64
            req_a = urllib.request.Request(
                f"{base}/api/upload",
                data=json.dumps({"name": "note.wav", "mime": "audio/wav", "data_b64": base64.b64encode(b"RIFF\x24\x00\x00\x00WAVE").decode()}).encode(),
                headers={"Content-Type": "application/json"},
            )
            upa = json.loads(urllib.request.urlopen(req_a, timeout=5).read())
            assert upa["ok"] and upa["kind"] == "audio" and upa["file_url"].startswith("/api/upload_file")

            # 5. Agent tools: write_file HTML artifact + edit_file diff + clinical calculator + ffmpeg image_to_video + video upload keyframes
            wres = _execute_web_tool(ws, "write_file", {"path": "demo.html", "content": "<h1>Hello</h1>"})
            assert wres["ok"] and wres["artifact"] == "demo.html"
            eres = _execute_web_tool(ws, "edit_file", {"path": "demo.html", "old_text": "Hello", "new_text": "Gemma 4"})
            assert eres["ok"] and "+<h1>Gemma 4</h1>" in eres["diff"]
            cres = _execute_web_tool(ws, "clinical_score_calc", {"calculator": "egfr", "creatinine_mg_dl": 1.0, "age": 45, "sex": "male"})
            assert cres["ok"] and "CKD-EPI" in cres["output"] and "not for clinical diagnosis" in cres["output"]

            if shutil.which("ffmpeg"):
                (ws / "frame.png").write_bytes(png_bytes)
                fres = _execute_web_tool(ws, "media_edit_ffmpeg", {"action": "image_to_video", "inputs": ["frame.png"], "out": "media/clip.mp4", "duration_s": 1})
                assert fres["ok"] and fres["artifact"] == "media/clip.mp4" and (ws / "media/clip.mp4").is_file()
                mp4_bytes = (ws / "media/clip.mp4").read_bytes()
                req_v = urllib.request.Request(
                    f"{base}/api/upload",
                    data=json.dumps({"name": "clip.mp4", "mime": "video/mp4", "data_b64": base64.b64encode(mp4_bytes).decode()}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                upv = json.loads(urllib.request.urlopen(req_v, timeout=10).read())
                assert upv["ok"] and upv["kind"] == "video" and len(upv["keyframes"]) >= 1

            # 6. Directory traversal strictly blocked (403)
            blocked = False
            try:
                urllib.request.urlopen(f"{base}/api/file?path=../../etc/passwd", timeout=5)
            except urllib.error.HTTPError as he:
                blocked = he.code == 403
            assert blocked
        finally:
            srv.shutdown()
            srv.server_close()


def test_seatbelt_sandbox_persistent_sessions_and_openai_v1_gateway():
    import json
    import sys
    import threading
    import urllib.request
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from localcoder.web_ui import _run_shell_command, make_web_server

    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp) / "ws"
        ws.mkdir()
        outside = Path.home() / ".localkoder_seatbelt_blocked_test"
        outside.unlink(missing_ok=True)

        # 1. Shell sandbox: allows write inside workspace, scrubs secret env vars, blocks write to $HOME outside workspace on macOS Seatbelt
        with patch.dict(os.environ, {"RUNPOD_API_KEY": "rp_super_secret_should_not_leak"}, clear=False):
            r_in = _run_shell_command(ws, "echo hi > ok.txt && echo KEY=$RUNPOD_API_KEY", sandbox="workspace")
            assert r_in["ok"] and (ws / "ok.txt").is_file()
            assert "rp_super_secret" not in r_in["output"]
            if sys.platform == "darwin":
                try:
                    r_out = _run_shell_command(ws, f"echo hack > '{outside}'", sandbox="workspace")
                    assert not r_out["ok"] and not outside.exists()
                finally:
                    outside.unlink(missing_ok=True)

        # 2. Tiny mock upstream OpenAI server to test /v1/models, /v1/chat/completions, /v1/completions
        class MockUpstream(BaseHTTPRequestHandler):
            def log_message(self, *a):
                return
            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n))
                resp = json.dumps({
                    "id": "mock-1", "object": "chat.completion", "model": body.get("model", "m"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong-from-upstream"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        up_srv = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream)
        up_port = up_srv.server_address[1]
        threading.Thread(target=up_srv.serve_forever, daemon=True).start()

        sess_dir = Path(tmp) / "sessions"
        srv, st, url = make_web_server(
            cwd=ws, host="127.0.0.1", port=None,
            api_base=f"http://127.0.0.1:{up_port}/v1", model="medgemma-2-26b",
            perm_mode="yolo", sandbox="workspace", sessions_dir=sess_dir,
        )
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            base = url.rstrip("/")
            # OpenAI /v1/models
            mods = json.loads(urllib.request.urlopen(f"{base}/v1/models", timeout=5).read())
            mids = {m["id"] for m in mods["data"]}
            assert "medgemma-2-26b" in mids and "localkoder-agent" in mids

            # OpenAI /v1/chat/completions
            rc = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({"model": "medgemma-2-26b", "messages": [{"role": "user", "content": "ping"}]}).encode(),
                headers={"Content-Type": "application/json"},
            )
            chat_out = json.loads(urllib.request.urlopen(rc, timeout=5).read())
            assert chat_out["choices"][0]["message"]["content"] == "pong-from-upstream"

            # OpenAI legacy /v1/completions
            rl = urllib.request.Request(
                f"{base}/v1/completions",
                data=json.dumps({"model": "medgemma-2-26b", "prompt": "Say pong"}).encode(),
                headers={"Content-Type": "application/json"},
            )
            cmpl_out = json.loads(urllib.request.urlopen(rl, timeout=5).read())
            assert cmpl_out["object"] == "text_completion" and cmpl_out["choices"][0]["text"] == "pong-from-upstream"

            # Persistent resumable sessions CRUD
            rs = urllib.request.Request(
                f"{base}/api/sessions",
                data=json.dumps({"title": "MedGemma Session"}).encode(),
                headers={"Content-Type": "application/json"},
            )
            created = json.loads(urllib.request.urlopen(rs, timeout=5).read())
            sid = created["id"]
            st.sessions.append_event(sid, {"type": "message", "role": "user", "content": "check xray"})
            listed = json.loads(urllib.request.urlopen(f"{base}/api/sessions", timeout=5).read())
            assert any(s["id"] == sid and s["messages"] == 1 for s in listed["sessions"])
            loaded = json.loads(urllib.request.urlopen(f"{base}/api/sessions/{sid}", timeout=5).read())
            assert loaded["messages"][0]["content"] == "check xray"
        finally:
            srv.shutdown()
            srv.server_close()
            up_srv.shutdown()
            up_srv.server_close()


def test_lk_run_one_shot_q4_aliases_and_dec2026_models():
    from localcoder.engine.catalog import get_media_compatibility, resolve_run_target

    # Offline alias resolution (Q4_K_M / UD-Q4_K_XL+ defaults for Gemma 4 QAT, MedGemma 2, GLM-4.7, DeepSeek-R1, Kimi-VL)
    p1 = resolve_run_target("gemma4-26b", allow_network=False)
    assert p1["ok"] and p1["repo_id"] == "unsloth/gemma-4-26B-A4B-it-qat-GGUF" and p1["quant"] == "UD-Q4_K_XL"
    assert "-fa on" in p1["cmd"] and "-ctk" in p1["cmd"]

    p2 = resolve_run_target("gemma4-12b", allow_network=False)
    assert p2["ok"] and p2["repo_id"] == "unsloth/gemma-4-12B-it-qat-GGUF" and p2["quant"] == "UD-Q4_K_XL"

    p3 = resolve_run_target("medgemma2-26b", allow_network=False)
    assert p3["ok"] and p3["repo_id"] == "unsloth/medgemma-2-26B-A4B-it-GGUF" and p3["quant"] == "UD-Q4_K_XL"

    p4 = resolve_run_target("glm4.7", allow_network=False)
    assert p4["ok"] and p4["repo_id"] == "unsloth/GLM-4.7-Flash-GGUF" and p4["quant"] == "UD-Q4_K_XL"

    p5 = resolve_run_target("kimi-vl", allow_network=False)
    assert p5["ok"] and p5["runtime"] == "mlx" and "mlx_lm.server" in p5["cmd"]

    # MiniMax-H3 video & image in media compatibility table
    med = get_media_compatibility(modality="media", budget_gb=17.8)
    m_aliases = {r["alias"] for r in med["rows"]}
    assert "minimax-h3-video" in m_aliases and "minimax-h3-image" in m_aliases
    assert {"voxtral-mini-4b-realtime", "voxtral-mini-4b-arabic", "voxtral-4b-tts"}.issubset(m_aliases)

    # Mistral coding / reasoning / general aliases + compatibility leaderboard
    from localcoder.engine.catalog import get_compatibility_leaderboard, list_picker_entries
    from localcoder.opencode_ui import fuzzy_filter_entries

    pm_dev = resolve_run_target("devstral", allow_network=False)
    assert pm_dev["ok"] and pm_dev["repo_id"] == "unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF" and pm_dev["quant"] == "UD-Q4_K_XL"
    pm_min = resolve_run_target("ministral-14b-reasoning", allow_network=False)
    assert pm_min["ok"] and pm_min["repo_id"] == "unsloth/Ministral-3-14B-Reasoning-2512-GGUF" and pm_min["quant"] == "UD-Q4_K_XL"
    pm_mag = resolve_run_target("magistral", allow_network=False)
    assert pm_mag["ok"] and pm_mag["repo_id"] == "unsloth/Magistral-Small-2509-GGUF"
    pm_ms4 = resolve_run_target("mistral-small-4", allow_network=False)
    assert pm_ms4["ok"] and pm_ms4["repo_id"] == "unsloth/Mistral-Small-4-119B-2603-GGUF"

    m_compat = get_compatibility_leaderboard(use_case="mistral", budget_gb=17.8)
    m_set = {r["alias"] for r in m_compat["rows"]}
    assert {"devstral-small-2-24b", "ministral-3-14b-reasoning", "ministral-3-14b", "ministral-3-8b", "magistral-small-2509", "mistral-small-3.2-24b", "mistral-small-4-119b"}.issubset(m_set)
    picker = list_picker_entries(include_live=False, budget_gb=17.8)
    assert any(e["repo_id"] == "unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF" for e in fuzzy_filter_entries(picker, query="devstral"))


def test_hermes_opencode_hybrid_memory_checkpoints_cron_skills_at_file_and_web_onboarding():
    import json
    import threading
    import urllib.request
    from localcoder.engine.harness import (
        CheckpointManager,
        CronStore,
        FallbackStore,
        MemoryStore,
        SkillCatalog,
        expand_at_file_mentions,
    )
    from localcoder.opencode_ui import build_inline_completions
    from localcoder.web_ui import _execute_web_tool, make_web_server

    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp) / "proj"
        ws.mkdir()
        fake_home = Path(tmp) / "home"
        fake_home.mkdir()

        # 1. Persistent multi-layer memory
        ms = MemoryStore(cwd=ws, home_dir=fake_home / ".localkoder")
        ms.save_fact("Always use Tailwind dark theme", scope="project", category="ui")
        ms.save_fact("Prefers M4 Pro 24GB safe Metal defaults", scope="user", category="hw")
        assert len(ms.search("Tailwind")) == 1
        assert "Tailwind" in ms.build_prompt_block()

        # 2. Checkpoints & 1-click undo/revert
        cp = CheckpointManager(ws)
        f1 = ws / "app.py"
        f1.write_text("x = 1\n", encoding="utf-8")
        res_edit = _execute_web_tool(ws, "edit_file", {"path": "app.py", "old_text": "x = 1", "new_text": "x = 2"}, checkpoints=cp)
        assert res_edit["ok"] and res_edit["checkpoint_id"] and f1.read_text() == "x = 2\n"
        rev = cp.revert(res_edit["checkpoint_id"])
        assert rev["ok"] and f1.read_text() == "x = 1\n"

        # 3. Fallback chain & Cron store + emergency pause/resume
        fb = FallbackStore(fake_home / ".localkoder" / "fallbacks.json")
        fb.add("openrouter/anthropic/claude-sonnet-4")
        assert len(fb.load()) == 1
        cs = CronStore(fake_home / ".localkoder" / "cron.json", fake_home / ".localkoder" / "PAUSED")
        job = cs.add("0 9 * * *", "summarize git status", cwd=str(ws))
        assert len(cs.list_jobs()) == 1
        cs.pause()
        assert cs.is_paused()
        cs.resume()
        assert not cs.is_paused()
        assert cs.remove(job["id"])

        # 4. Built-in progressive skills + `@file` autocomplete & expansion
        sc = SkillCatalog(cwd=ws, home_dir=fake_home / ".localkoder")
        names = {s["name"] for s in sc.list_skills()}
        assert {"gemma4-local", "medgemma2-clinical", "openlocal-media-studio", "web-artifact-builder"}.issubset(names)
        assert sc.load_skill("medgemma2-clinical")["ok"]

        at_comps = build_inline_completions("review @ap", {"/model": ""}, cwd=str(ws))
        assert any(c[0] == "@app.py" for c in at_comps)
        expanded, attached = expand_at_file_mentions(ws, "please inspect @app.py")
        assert attached == ["app.py"] and "x = 1" in expanded

        # 5. Web UI onboarding APIs (connectors, skills, memory, checkpoints)
        srv, st, url = make_web_server(cwd=ws, host="127.0.0.1", port=None, api_base="", model="", sessions_dir=fake_home / "sess")
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            base = url.rstrip("/")
            html = urllib.request.urlopen(f"{base}/", timeout=5).read().decode("utf-8")
            assert "LocalKoder" in html and "Keys &amp; MCP" in html and 'data-mode="plan"' in html
            assert "OpenCode" not in html
            conns = json.loads(urllib.request.urlopen(f"{base}/api/connectors", timeout=5).read())
            assert "credentials" in conns
            # Verify GET /api/mcp & GET /api/instructions do NOT throw NameError!
            mcp_get = json.loads(urllib.request.urlopen(f"{base}/api/mcp", timeout=5).read())
            assert "servers" in mcp_get
            ins_get = json.loads(urllib.request.urlopen(f"{base}/api/instructions", timeout=5).read())
            assert "text" in ins_get
            sk_api = json.loads(urllib.request.urlopen(f"{base}/api/skills", timeout=5).read())
            assert len(sk_api["skills"]) >= 4
        finally:
            srv.shutdown()
            srv.server_close()


def test_remote_media_money_cap_and_textual_tui():
    import asyncio
    import base64
    import json
    import tempfile
    import threading
    import urllib.request
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from pathlib import Path
    from localcoder.engine.remote_gpu import (
        compute_remote_guard,
        modal_deploy_media,
        remote_generate_media,
        runpod_launch_media,
    )
    from localcoder.lk_tui import LKApp, StudioModal
    from localcoder.web_ui import make_web_server

    # 1. Dollar spending cap strictly overrides long time limit!
    g = compute_remote_guard(budget="2h", max_usd=0.50, price_hr=0.79)
    assert g["capped_by"] == "money"
    assert g["effective_s"] < 7200
    assert g["est_max_cost_usd"] <= 0.51

    # 2. Remote GPU Image, Video & Voice dry-run generators (Modal / RunPod)
    m_img = modal_deploy_media("flux2-klein-4b", modality="image", dry_run=True)
    assert m_img["ok"] and Path(m_img["app_path"]).is_file()
    rp_vid = runpod_launch_media("ltx-2.3-22b", modality="video", budget="2h", max_usd=0.50, dry_run=True)
    assert rp_vid["ok"] and rp_vid["guard"]["capped_by"] == "money"
    md_tts = modal_deploy_media("qwen3-tts", modality="audio", dry_run=True)
    assert md_tts["ok"] and Path(md_tts["app_path"]).is_file() and "modal.App" in md_tts["code_preview"]

    # 3. End-to-end remote_generate_media call against a mock remote worker
    tiny_png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aN9UAAAAASUVORK5CYII="
    )

    class _MockWorker(BaseHTTPRequestHandler):
        def log_message(self, *a):
            return

        def do_POST(self):
            raw = json.dumps({"ok": True, "mime": "image/png", "ext": ".png", "b64": base64.b64encode(tiny_png).decode()}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    wsrv = HTTPServer(("127.0.0.1", 0), _MockWorker)
    wport = wsrv.server_address[1]
    threading.Thread(target=wsrv.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp) / "ws"
        ws.mkdir()
        try:
            res = remote_generate_media("image", "neon studio", ws, endpoint_override=f"http://127.0.0.1:{wport}")
            assert res["ok"] and (ws / res["artifact"]).is_file()
        finally:
            wsrv.shutdown()
            wsrv.server_close()

        # 4. Web Studio new endpoints: presets, sample_lab_image, remote launch dry-run
        srv, _st, url = make_web_server(cwd=ws, host="127.0.0.1", port=None, api_base="", model="", sessions_dir=Path(tmp) / "s")
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            base = url.rstrip("/")
            pr = json.loads(urllib.request.urlopen(f"{base}/api/remote/presets", timeout=5).read())
            assert len(pr["presets"]) >= 15
            lab = json.loads(urllib.request.urlopen(f"{base}/api/sample_lab_image", timeout=5).read())
            assert lab["ok"] and lab["data_url"].startswith("data:image/png;base64,")
            req_l = urllib.request.Request(
                f"{base}/api/remote/launch",
                data=json.dumps({"modality": "video", "preset": "wan2.2-ti2v-5b", "provider": "modal", "dry_run": True}).encode(),
                headers={"Content-Type": "application/json"},
            )
            lres = json.loads(urllib.request.urlopen(req_l, timeout=5).read())
            assert lres["ok"] and "modal.App" in lres["code_preview"]
        finally:
            srv.shutdown()
            srv.server_close()

        # 5. Real Textual 8 Headless Pilot test for LKApp (fixed-bottom input + Ctrl+P Studio + /plan + submit!)
        from unittest.mock import patch

        async def _pilot_check():
            with patch("localcoder.lk_tui.discover_live_local_models", return_value=[]):
                app = LKApp(cwd=ws, api_base="", model="")
                async with app.run_test(size=(120, 34)) as pilot:
                    await pilot.pause()
                    # Verify fixed-bottom input, lower-left tips, lower-right model name
                    assert app.query_one("#chat-input") is not None
                    assert app.query_one("#tips-left") is not None
                    assert app.query_one("#model-right") is not None
                    # Type slash command /plan -> switches mode cleanly without crash
                    await pilot.press("/", "p", "l", "a", "n", "enter")
                    await pilot.pause()
                    assert app.agent_mode == "plan"
                    # Type "hi" with no model connected -> opens StudioModal cleanly
                    await pilot.press("h", "i", "enter")
                    await pilot.pause()
                    assert isinstance(app.screen, StudioModal)
                    await pilot.press("escape")
                    await pilot.pause()
                    # Verify Ctrl+P also opens StudioModal
                    await pilot.press("ctrl+p")
                    await pilot.pause()
                    assert isinstance(app.screen, StudioModal)
                    await pilot.press("escape")
                    await pilot.pause()

        asyncio.run(_pilot_check())


def test_lk_tui_thinking_layout_paste_and_instant_ctrl_c_abort():
    import asyncio
    import http.server
    import json
    import socketserver
    import threading
    import time
    from unittest.mock import patch
    from PIL import Image
    from textual import events
    from localcoder.lk_tui import LKApp, _parse_pasted_file_paths

    received_payloads: list[dict] = []

    class _MockSSE(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            received_payloads.append(body)
            last_msg = body["messages"][-1]["content"]
            if isinstance(last_msg, str) and "slow" in last_msg:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunk = {"choices": [{"delta": {"reasoning_content": "Thinking deeply..."}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
                time.sleep(20)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'reasoning_content': 'Checking image...'}}]})}\n\n".encode())
            self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': 'Image looks clear.'}}]})}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    srv = _ThreadedServer(("127.0.0.1", 0), _MockSSE)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    try:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            img_p = td_p / "xray scan.png"
            Image.new("RGB", (256, 192), (30, 110, 210)).save(img_p)
            code_p = td_p / "sample.py"
            code_p.write_text("x = 42\n", encoding="utf-8")

            # Path parsing (escaped spaces, file://, quotes, normal prose rejected)
            assert _parse_pasted_file_paths(str(img_p).replace(" ", "\\ ")) == [img_p.resolve()]
            assert _parse_pasted_file_paths(f"'{img_p}' '{code_p}'") == [img_p.resolve(), code_p.resolve()]
            assert _parse_pasted_file_paths("just normal text") == []

            async def _run():
                app = LKApp(
                    cwd=td_p,
                    api_base=f"http://127.0.0.1:{port}/v1",
                    model="unsloth/medgemma-2-E4B-it-GGUF:UD-IQ2_M",
                )
                async with app.run_test(size=(110, 26)) as pilot:
                    await pilot.pause()
                    # Clean model label in lower-right without truncated quant
                    assert "medgemma-2-E4B-it:UD-IQ2_M" in str(app.query_one("#model-right").content)

                    # 2-line agy-style thinking: thought snippet strictly on its own 1-line row BELOW #status-line
                    app.generating = True
                    app._turn_t0 = time.time() - 2.0
                    app._turn_stage = "Thinking"
                    app._turn_tokens = 20
                    app._turn_think_tail = "Reviewing radiology findings carefully"
                    app._tick_status_line()
                    await pilot.pause()
                    sl = app.query_one("#status-line")
                    tl = app.query_one("#thought-line")
                    bb = app.query_one("#bottom-bar")
                    assert sl.region.height == 1 and tl.region.height == 1
                    assert tl.region.y == sl.region.y + 1
                    assert "Reviewing radiology" not in str(sl.content)
                    assert "Reviewing radiology" in str(tl.content)
                    assert bb.region.y == 25 and bb.region.height == 1
                    app.generating = False
                    app._tick_status_line()
                    await pilot.pause()

                    # Ctrl+V image clipboard + Cmd+V Finder bare filename + multi-line paste + Backspace pop
                    with patch("localcoder.lk_tui._read_system_clipboard", return_value={"kind": "image", "path": str(img_p), "width": 256, "height": 192}):
                        await pilot.press("ctrl+v")
                        await pilot.pause()
                    inp = app.query_one("#chat-input")
                    with patch("localcoder.lk_tui._peek_macos_clipboard_files", return_value=[code_p.resolve()]):
                        inp.post_message(events.Paste("sample.py"))
                        await pilot.pause()
                    inp.post_message(events.Paste("a\nb\nc"))
                    await pilot.pause()
                    assert len(app.pending_attachments) == 3 and inp.value == ""
                    await pilot.press("backspace")
                    await pilot.pause()
                    assert len(app.pending_attachments) == 2

                    # Submit -> sends real multimodal OpenAI image_url + file content
                    inp.post_message(events.Paste("Check scan"))
                    await pilot.pause()
                    assert inp.value == "Check scan"
                    await pilot.press("enter")
                    for _ in range(40):
                        await pilot.pause(0.05)
                        if not app.generating and received_payloads:
                            break
                    uc = received_payloads[0]["messages"][-1]["content"]
                    assert isinstance(uc, list)
                    assert any(p.get("type") == "image_url" and p["image_url"]["url"].startswith("data:image/png;base64,") for p in uc)
                    assert any("x = 42" in p.get("text", "") for p in uc if p.get("type") == "text")

                    # Ctrl+C once with typed text/attachments clears input without quitting!
                    inp.value = "draft prompt to clear"
                    app.add_attachment({"kind": "text", "name": "tmp.txt", "text": "a\nb", "lines": 2})
                    await pilot.press("ctrl+c")
                    await pilot.pause()
                    assert app.is_running and inp.value == "" and not app.pending_attachments
                    assert "Cleared input" in str(app.query_one("#status-line").content)

                    # Ctrl+C once on empty input arms quit without exiting immediately
                    app._last_ctrl_c = 0.0
                    await pilot.press("ctrl+c")
                    await pilot.pause()
                    assert app.is_running and "Ctrl+C again to quit" in str(app.query_one("#status-line").content)

                    # 1st Ctrl+C aborts 20s hanging SSE stream in <1.5s; 2nd Ctrl+C quits immediately
                    app._last_ctrl_c = 0.0
                    inp.value = "slow hang"
                    await pilot.press("enter")
                    await pilot.pause(0.2)
                    assert app.generating is True
                    t0 = time.time()
                    await pilot.press("ctrl+c")
                    for _ in range(40):
                        await pilot.pause(0.05)
                        if not app.generating:
                            break
                    assert not app.generating and (time.time() - t0) < 1.5
                    await pilot.press("ctrl+c")
                    await pilot.pause(0.1)
                    assert app.return_value == {"action": "quit"} and not app.is_running

            asyncio.run(_run())
    finally:
        srv.server_close()


def test_gpu_auto_evict_and_live_download_progress_tracker():
    import os
    import signal
    import subprocess
    import sys
    from unittest.mock import patch
    from localcoder.engine.hardware import evict_local_models, probe_active_download_bytes

    # 1. Verify evict_local_models actually terminates a dummy process & waits until it exits (never touching real servers!)
    dummy = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        with (
            patch("localcoder.engine.hardware._find_local_server_pids", return_value=[(dummy.pid, "llama-server")]),
            patch("localcoder.engine.hardware._unload_ollama_gpu_models", return_value=["qwen3:8b"]),
        ):
            res = evict_local_models(wait=True, timeout_s=4.0)
        dummy.wait(timeout=2)
        assert res["ok"] is True
        assert "llama-server" in res["stopped"]
        assert res["ollama_unloaded"] == ["qwen3:8b"]
        assert "Evicted" in res["message"]
        # Confirm process is genuinely gone before next model allocates GPU VRAM
        gone = False
        try:
            os.kill(dummy.pid, 0)
        except ProcessLookupError:
            gone = True
        assert gone
    finally:
        if dummy.poll() is None:
            dummy.kill()

    # 2. Verify live HF .downloadInProgress byte tracker works cleanly
    with tempfile.TemporaryDirectory() as td:
        fake_home = Path(td)
        blobs = fake_home / ".cache" / "huggingface" / "hub" / "models--unsloth--Demo-27B-GGUF" / "blobs"
        blobs.mkdir(parents=True)
        part = blobs / "abc123.downloadInProgress"
        part.write_bytes(b"0" * 65536)
        with patch.object(Path, "home", return_value=fake_home):
            got = probe_active_download_bytes("unsloth/Demo-27B-GGUF")
        assert got == 65536

    # 3. Verify run_lk_app auto-cleans all local models on quit, but keeps model alive during /web handoff!
    from localcoder.lk_tui import LKApp, run_lk_app

    evict_calls: list[bool] = []
    with (
        patch.object(LKApp, "run", return_value={"action": "quit"}),
        patch("localcoder.lk_tui.evict_local_models", side_effect=lambda **kw: (evict_calls.append(True), {"ok": True, "message": "Evicted all"})[1]),
        patch("localcoder.lk_tui.get_remote_status", return_value={}),
    ):
        run_lk_app(cleanup_on_exit=True)
    assert len(evict_calls) == 1

    with (
        patch.object(LKApp, "run", return_value={"action": "web", "api_base": "http://127.0.0.1:8089/v1"}),
        patch("localcoder.lk_tui.evict_local_models", side_effect=lambda **kw: (evict_calls.append(True), {"ok": True, "message": "Evicted all"})[1]),
    ):
        run_lk_app(cleanup_on_exit=True)
    assert len(evict_calls) == 1  # untouched during TUI -> Web handoff!

    # 4. Verify Modal Serverless LLM generator produces valid Modal 1.x Python code + right GPU tier
    from localcoder.engine.remote_gpu import modal_deploy_llm

    m_llm = modal_deploy_llm("unsloth/Qwen4-35B-A3B-GGUF", quant="UD-Q4_K_XL", min_vram_gb=36, dry_run=True)
    assert m_llm["ok"] and m_llm["gpu"] == "L40S"
    assert Path(m_llm["app_path"]).is_file()
    assert "@modal.web_server(port=8000" in m_llm["code_preview"]
    assert "modal.Volume.from_name" in m_llm["code_preview"]
    assert "modal run " in m_llm["run_cmd"] and "modal deploy " in m_llm["deploy_cmd"]
    compile(m_llm["code_preview"], m_llm["app_path"], "exec")  # valid Python syntax!

    # 5. Verify LaunchProgressModal -> StudioModal -> LKApp dismisses cleanly with ZERO Textual ScreenError!
    import asyncio
    import http.server
    import threading
    from localcoder.lk_tui import LaunchProgressModal

    class _HealthOK(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            return

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')

    hsrv = http.server.HTTPServer(("127.0.0.1", 0), _HealthOK)
    hport = hsrv.server_address[1]
    threading.Thread(target=hsrv.serve_forever, daemon=True).start()
    try:
        async def _check_launch_dismiss():
            with (
                patch("localcoder.lk_tui.discover_live_local_models", return_value=[]),
                patch("localcoder.lk_tui.evict_local_models", return_value={"ok": True, "message": "GPU clear"}),
                patch("localcoder.lk_tui.set_modality_endpoint"),
            ):
                app = LKApp(api_base="", model="")
                async with app.run_test(size=(100, 26)) as pilot:
                    await pilot.pause()
                    got: list[dict] = []

                    def _cb(res):
                        if res:
                            got.append(res)

                    modal_ref = LaunchProgressModal(
                        "unsloth/Qwen3.8-27B-GGUF",
                        "UD-IQ3_XXS",
                        f"{sys.executable} -c 'import time; time.sleep(5)'",
                        hport,
                        auto_evict=True,
                    )
                    app.push_screen(modal_ref, callback=_cb)
                    try:
                        for _ in range(40):
                            await pilot.pause(0.05)
                            if got:
                                break
                        assert got and got[0]["api_base"] == f"http://127.0.0.1:{hport}/v1"
                    finally:
                        if modal_ref._proc and modal_ref._proc.poll() is None:
                            modal_ref._proc.terminate()

        asyncio.run(_check_launch_dismiss())
    finally:
        hsrv.shutdown()
        hsrv.server_close()


def test_on_device_timings_eta_router_session_controls_i2v_autobind_and_mcp():
    import http.server
    import json
    import threading
    import urllib.request
    from unittest.mock import patch

    import localcoder.engine.remote_gpu as rg
    import localcoder.engine.timings as tm
    from localcoder.mcp_server import handle_jsonrpc_message
    from localcoder.web_ui import AGENT_TOOLS_SCHEMA, make_web_server

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        ws = tmp_p / "ws"
        ws.mkdir()
        (ws / "media").mkdir()
        fish_img = ws / "media" / "tropical_fish.png"
        fish_img.write_bytes(b"\x89PNG\r\n\x1a\nfake")

        # 1. On-device timing profiler & quant/swap-pressure ETA
        with (
            patch.object(tm, "TIMINGS_PATH", tmp_p / "device_timings.json"),
            patch.object(tm, "LEGACY_MEDIA_ETA_PATH", tmp_p / "legacy.json"),
            patch.object(tm, "get_live_memory", return_value={"wired_gib": 3.0, "swap_gib": 0.0}),
        ):
            prior_i2v = tm.estimate_eta("media", "ltx-2.5-22b", task="video_i2v", gpu_used_gb=3.0, gpu_budget_gb=17.8, swap_gb=0.0)
            assert prior_i2v["source"] == "estimated" and prior_i2v["eta_s"] > 60
            tm.record_timing("evict", "local_llm", 1.3)
            tm.record_timing("load_llm", "qwen3.8-27b:ud-iq3_xxs", 5.5, gpu_gb=11.2, quant="UD-IQ3_XXS")
            tm.record_timing("media", "klein-4b:image", 94.5, gpu_gb=13.9)
            tm.record_timing("media", "ltx-2.5-22b:video_i2v", 132.0, gpu_gb=16.2)

            meas_img = tm.estimate_eta("media", "klein-4b", task="image", gpu_used_gb=2.5, gpu_budget_gb=17.8, swap_gb=0.0)
            assert meas_img["source"] == "measured" and meas_img["samples"] == 1 and abs(meas_img["eta_s"] - 94.5) < 1.0
            assert "m" in meas_img["eta_human"]

            # Swap pressure increases predicted ETA!
            pressured = tm.estimate_eta("media", "klein-4b", task="image", gpu_used_gb=2.5, gpu_budget_gb=17.8, swap_gb=3.0)
            assert pressured["pressure_factor"] > 1.2 and pressured["eta_s"] > meas_img["eta_s"]

            plan = tm.estimate_swap_plan("qwen3.8-27b:ud-iq3_xxs", "ltx-2.5-22b", "video_i2v", safe_swap=True)
            assert plan["evict_s"] == 1.3 and plan["reload_s"] == 5.5
            assert plan["total_s"] == round(plan["evict_s"] + plan["generate_s"] + plan["reload_s"], 1)
            assert "Evict" in plan["summary"] and "Reload" in plan["summary"]

        # 2. Pluggable System-One Routers: Kev (/v1/systemone) & Laya-MLX (/decide) + built-in 0-MB heuristic
        class _MockRouter(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                _ = self.rfile.read(length)
                if self.path.endswith("/systemone"):
                    out = {"answers": {"model_choice": "klein-9b"}}
                else:
                    out = {"choice": "klein-4b"}
                raw = json.dumps(out).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        rsrv = http.server.HTTPServer(("127.0.0.1", 0), _MockRouter)
        rport = rsrv.server_address[1]
        threading.Thread(target=rsrv.serve_forever, daemon=True).start()
        try:
            with patch.object(rg, "LIMITS_FILE", tmp_p / "limits.json"):
                opts = [
                    {"id": "klein-4b", "peak_gb": 13.9, "eta_s": 95, "available": True},
                    {"id": "klein-9b", "peak_gb": 15.8, "eta_s": 175, "available": True},
                ]
                rg.save_media_policy(policy="auto_smart", router="kev", router_url=f"http://127.0.0.1:{rport}")
                d_kev = rg.route_media_decision("poster with crisp text", "image", opts, gpu_now_gb=3.0, gpu_budget_gb=17.8, swap_gb=0.0)
                assert d_kev["model"] == "klein-9b" and d_kev["engine"] == "kev"

                rg.save_media_policy(policy="auto_smart", router="laya_mlx", router_url=f"http://127.0.0.1:{rport}")
                d_laya = rg.route_media_decision("quick fish sketch", "image", opts, gpu_now_gb=3.0, gpu_budget_gb=17.8, swap_gb=0.0)
                assert d_laya["model"] == "klein-4b" and d_laya["engine"] == "laya_mlx"
        finally:
            rsrv.shutdown()
            rsrv.server_close()

        # 3. Verify generate_media schema has I2V fields (`source_image`, `extend_from`, `seconds`, `items`, `style_prefix`)
        gm = next(t for t in AGENT_TOOLS_SCHEMA if t["function"]["name"] == "generate_media")
        props = gm["function"]["parameters"]["properties"]
        assert {"source_image", "extend_from", "seconds", "items", "style_prefix"}.issubset(props.keys())

        # 4. Web API: /api/timings, /api/media/models (video_i2v), /api/media/policy (yolo+router), /api/session/control, and "make it move" auto-bind!
        captured_specs: list[dict] = []

        class _MockLLM(http.server.BaseHTTPRequestHandler):
            turn = 0

            def log_message(self, *a):
                return

            def do_POST(self):
                _ = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                type(self).turn += 1
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if type(self).turn == 1:
                    # Simulate LLM forgetting `source_image` when user says "make it move"!
                    ev = {
                        "choices": [{
                            "delta": {
                                "tool_calls": [{
                                    "index": 0,
                                    "id": "call_i2v_1",
                                    "function": {
                                        "name": "generate_media",
                                        "arguments": json.dumps({"kind": "video", "prompt": "colorful tropical fish swimming gracefully"}),
                                    },
                                }]
                            }
                        }]
                    }
                    self.wfile.write(f"data: {json.dumps(ev)}\n\ndata: [DONE]\n\n".encode())
                else:
                    ev = {"choices": [{"delta": {"content": "Animated your fish into media/fish_anim.mp4!"}}]}
                    self.wfile.write(f"data: {json.dumps(ev)}\n\ndata: [DONE]\n\n".encode())

        lsrv = http.server.HTTPServer(("127.0.0.1", 0), _MockLLM)
        lport = lsrv.server_address[1]
        threading.Thread(target=lsrv.serve_forever, daemon=True).start()

        out_mp4 = ws / "media" / "fish_anim.mp4"
        out_mp4.write_bytes(b"ftypmp42fake")

        def _fake_run_olm(_cwd, spec):
            captured_specs.append(spec)
            return {"ok": True, "job_id": "job_i2v_test"}

        def _fake_status_olm(_jid):
            return {
                "status": "done",
                "elapsed_s": 120.0,
                "result": {
                    "total_wiped_gb": 12.1,
                    "videos": [{"ok": True, "output": str(out_mp4), "model": "ltx-2.5-22b", "mode": "I2VA", "seconds": 120.0, "peak_wired_gb": 16.1}],
                },
            }

        with (
            patch.object(rg, "LIMITS_FILE", tmp_p / "limits_web.json"),
            patch.object(tm, "TIMINGS_PATH", tmp_p / "timings_web.json"),
            patch("localcoder.web_ui._run_openlocal_media", side_effect=_fake_run_olm),
            patch("localcoder.web_ui._check_openlocal_media_status", side_effect=_fake_status_olm),
            patch("localcoder.web_ui.capture_local_server_cmd", return_value=None),
        ):
            srv, st, url = make_web_server(
                cwd=ws, host="127.0.0.1", port=None, api_base=f"http://127.0.0.1:{lport}/v1", model="mock-llm", sessions_dir=tmp_p / "sess"
            )
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                base = url.rstrip("/")
                # /api/timings & /api/media/models
                tprof = json.loads(urllib.request.urlopen(f"{base}/api/timings", timeout=5).read())
                assert "device" in tprof and "timings" in tprof
                mmods = json.loads(urllib.request.urlopen(f"{base}/api/media/models?kind=video&task=video_i2v", timeout=5).read())
                assert mmods["options"] and mmods["options"][0]["quant"] and mmods["options"][0]["eta_human"]

                # Save YOLO policy
                req_pol = urllib.request.Request(
                    f"{base}/api/media/policy",
                    data=json.dumps({"policy": "yolo", "models": {"video_i2v": "ltx-2.5-22b"}}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                pol_res = json.loads(urllib.request.urlopen(req_pol, timeout=5).read())
                assert pol_res["ok"] and pol_res["policy"]["policy"] == "yolo"

                # Session control API on an active background run record
                sid = st.sessions.create(title="BG Test")["id"]
                ab, pa = threading.Event(), threading.Event()
                pa.set()
                st.active_runs[sid] = {"status": "running", "stage": "Reasoning", "detail": "testing", "started_at": 1.0, "tokens": 12, "model": "mock-llm", "abort_evt": ab, "pause_evt": pa, "client_alive": False}
                s_list = json.loads(urllib.request.urlopen(f"{base}/api/sessions", timeout=5).read())
                assert any(x["id"] == sid and x["run_status"] == "running" for x in s_list["sessions"])
                for act, exp_st in (("pause", "paused"), ("resume", "running"), ("stop", "stopping")):
                    rc = urllib.request.Request(
                        f"{base}/api/session/control",
                        data=json.dumps({"session_id": sid, "action": act}).encode(),
                        headers={"Content-Type": "application/json"},
                    )
                    cres = json.loads(urllib.request.urlopen(rc, timeout=5).read())
                    assert cres["ok"] and cres["status"] == exp_st
                assert ab.is_set()
                st.active_runs.pop(sid, None)

                # Send "make it move" with tropical_fish.png in history -> must auto-inject `image` for LTX-2.5 I2VA!
                chat_req = urllib.request.Request(
                    f"{base}/api/chat",
                    data=json.dumps({
                        "message": "make it move",
                        "perm_mode": "yolo",
                        "history": [{"role": "assistant", "content": f"Generated fish at `{fish_img}`"}],
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                )
                sse_body = urllib.request.urlopen(chat_req, timeout=10).read().decode("utf-8")
                assert "fish_anim.mp4" in sse_body
                assert captured_specs and "videos" in captured_specs[0]
                assert captured_specs[0]["videos"][0].get("image") == str(fish_img.resolve())
            finally:
                srv.shutdown()
                srv.server_close()
                lsrv.shutdown()
                lsrv.server_close()

        # 5. MCP Server JSON-RPC 2.0 protocol (`lk mcp serve`)
        r_init = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert r_init and r_init["result"]["serverInfo"]["name"] == "localmediagen-orchestrator"
        r_list = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        tnames = {t["name"] for t in r_list["result"]["tools"]}
        assert {"lk_gpu_status", "lk_check_fit", "lk_estimate_eta", "lk_route_decision", "lk_set_media_defaults", "lk_evict_gpu", "lk_generate_media"}.issubset(tnames)
        r_fit = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "lk_check_fit", "arguments": {"task": "video_i2v"}}})
        fit_data = json.loads(r_fit["result"]["content"][0]["text"])
        assert fit_data["ok"] and fit_data["options"] and fit_data["options"][0]["eta_human"]
        r_eta = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "lk_estimate_eta", "arguments": {"media_model": "klein-4b", "task": "image"}}})
        eta_data = json.loads(r_eta["result"]["content"][0]["text"])
        assert eta_data["ok"] and eta_data["swap_plan"]["total_human"]


def test_lovable_preview_range_live_wordpress_mcp_voice_cloud_and_plugins():
    import base64
    import http.server
    import json
    import shutil
    import threading
    import urllib.request
    from unittest.mock import patch

    import localcoder.engine.remote_gpu as rg
    import localcoder.engine.voice as vc
    import localcoder.engine.wordpress as wp
    from localcoder.engine.preview import get_plugins_status, install_plugin_target
    from localcoder.mcp_server import handle_jsonrpc_message
    from localcoder.web_ui import make_web_server

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        ws = tmp_p / "ws"
        (ws / "media").mkdir(parents=True)
        (ws / "index.html").write_text("<!doctype html><h1>Aquarium Live</h1><video src='media/hero.mp4'></video>", encoding="utf-8")
        (ws / "media" / "hero.mp4").write_bytes(b"0123456789ABCDEF")

        # 1. Mock Live WordPress REST API server
        wp_state: dict = {"pages": [], "media": [], "settings": {"title": "Old"}, "css": ""}

        class _MockWP(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                return

            def _send(self, obj, code=200):
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/wp-json/":
                    self._send({"name": wp_state["settings"]["title"], "description": "Marine Sanctuary"})
                elif self.path.startswith("/wp-json/wp/v2/users/me"):
                    self._send({"id": 1, "name": "admin"})
                elif self.path.startswith("/wp-json/wp/v2/pages"):
                    self._send(wp_state["pages"])
                elif self.path.startswith("/wp-json/wp/v2/posts"):
                    self._send([])
                elif self.path.startswith("/wp-json/wp/v2/media"):
                    self._send(wp_state["media"])
                elif self.path.startswith("/wp-json/wp/v2/themes"):
                    self._send([{"stylesheet": "aqualuxe", "name": {"rendered": "AquaLuxe"}, "_links": {"wp:user-global-styles": [{"href": "http://127.0.0.1/wp-json/wp/v2/global-styles/99"}]}}])
                else:
                    self._send({}, 404)

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.path == "/wp-json/wp/v2/media":
                    rec = {"id": 42, "source_url": f"http://127.0.0.1:{wp_port}/wp-content/uploads/hero.mp4", "mime_type": "video/mp4", "link": f"http://127.0.0.1:{wp_port}/?attachment_id=42"}
                    wp_state["media"].append(rec)
                    self._send(rec, 201)
                elif self.path.startswith("/wp-json/wp/v2/media/"):
                    self._send({"id": 42})
                elif self.path.startswith("/wp-json/wp/v2/pages"):
                    body = json.loads(raw.decode())
                    rec = {"id": 10, "slug": body.get("slug") or "home", "title": {"rendered": body.get("title", "")}, "status": "publish", "link": f"http://127.0.0.1:{wp_port}/home/"}
                    wp_state["pages"].append(rec)
                    self._send(rec, 201)
                elif self.path == "/wp-json/wp/v2/settings":
                    body = json.loads(raw.decode())
                    wp_state["settings"].update(body)
                    self._send(wp_state["settings"])
                elif self.path == "/wp-json/wp/v2/global-styles/99":
                    body = json.loads(raw.decode())
                    wp_state["css"] = (body.get("styles") or {}).get("css", "")
                    self._send({"id": 99})
                else:
                    self._send({}, 404)

        wpsrv = http.server.HTTPServer(("127.0.0.1", 0), _MockWP)
        wp_port = wpsrv.server_address[1]
        threading.Thread(target=wpsrv.serve_forever, daemon=True).start()

        with (
            patch.object(wp, "WP_CONFIG_PATH", tmp_p / "wordpress.json"),
            patch.object(rg, "KEYS_FILE", tmp_p / "keys.json"),
            patch.object(rg, "CUSTOM_CLOUD_MODELS_FILE", tmp_p / "custom_models.json"),
            patch.object(vc, "VOICE_CONFIG_PATH", tmp_p / "voice_config.json"),
        ):
            srv, st, url = make_web_server(cwd=ws, host="127.0.0.1", port=None, sessions_dir=tmp_p / "sess")
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                base = url.rstrip("/")

                # A. Real /preview/ static HTML + HTTP 206 Partial Content Range streaming for video!
                html_prev = urllib.request.urlopen(f"{base}/preview/", timeout=5).read().decode("utf-8")
                assert "Aquarium Live" in html_prev
                req_rng = urllib.request.Request(f"{base}/preview/media/hero.mp4", headers={"Range": "bytes=4-9"})
                with urllib.request.urlopen(req_rng, timeout=5) as rr:
                    assert rr.status == 206
                    assert rr.headers.get("Accept-Ranges") == "bytes"
                    assert rr.headers.get("Content-Range") == "bytes 4-9/16"
                    assert rr.read() == b"456789"

                # B. Live WordPress REST + MCP tools
                c_res = wp.wp_connect(f"http://127.0.0.1:{wp_port}", "admin", "secret-app-pw")
                assert c_res["ok"] and c_res["verified"]
                info = wp.wp_site_info()
                assert info["ok"] and info["active_theme"] == "AquaLuxe"
                up = wp.wp_upload_media(ws / "media" / "hero.mp4", alt_text="Aquarium video")
                assert up["ok"] and up["id"] == 42 and "hero.mp4" in up["source_url"]
                pg = wp.wp_upsert_page(title="Home", slug="home", content=f"<!-- wp:video --><video src='{up['source_url']}'></video><!-- /wp:video -->", set_front_page=True)
                assert pg["ok"] and pg["set_as_front_page"] and wp_state["settings"]["page_on_front"] == 10
                upd = wp.wp_update_site(title="AquaLuxe Live", custom_css="body{background:#020617}")
                assert upd["ok"] and wp_state["settings"]["title"] == "AquaLuxe Live" and "#020617" in wp_state["css"]

                # C. Custom Cloud Model CRUD appears in /api/models Cloud API tab
                req_cm = urllib.request.Request(
                    f"{base}/api/cloud/models",
                    data=json.dumps({"name": "My Mistral Cloud", "provider": "mistral", "model": "devstral-medium-latest", "api_base": "https://api.mistral.ai/v1", "modality": "llm"}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                cm_res = json.loads(urllib.request.urlopen(req_cm, timeout=5).read())
                assert cm_res["ok"]
                models_d = json.loads(urllib.request.urlopen(f"{base}/api/models", timeout=5).read())
                assert any(e["model"] == "devstral-medium-latest" and e["tab"] == "Cloud API" for e in models_d["entries"])

                # D. Voice config + Offline macOS TTS & Metal Whisper STT roundtrip (if available on Mac)
                vcap = json.loads(urllib.request.urlopen(f"{base}/api/voice/config", timeout=5).read())
                assert "local" in vcap and "config" in vcap
                if shutil.which("say"):
                    req_sp = urllib.request.Request(
                        f"{base}/api/voice/speak",
                        data=json.dumps({"text": "Aquarium online.", "engine": "macos_say"}).encode(),
                        headers={"Content-Type": "application/json"},
                    )
                    sp_res = json.loads(urllib.request.urlopen(req_sp, timeout=15).read())
                    assert sp_res["ok"] and sp_res["audio_url"]
                    aud_bytes = urllib.request.urlopen(f"{base}{sp_res['audio_url']}", timeout=5).read()
                    assert len(aud_bytes) > 100
                    if vcap["local"]["offline_stt_ready"]:
                        req_tr = urllib.request.Request(
                            f"{base}/api/voice/transcribe",
                            data=json.dumps({"data_b64": base64.b64encode(aud_bytes).decode(), "ext": "wav", "engine": "whisper_local"}).encode(),
                            headers={"Content-Type": "application/json"},
                        )
                        tr_res = json.loads(urllib.request.urlopen(req_tr, timeout=20).read())
                        assert tr_res["ok"] and "aquarium" in tr_res["text"].lower()

                # E. Universal Plugin Installer across Antigravity, Claude Desktop, Claude CLI & Codex (in isolated tmp home!)
                fake_home = tmp_p / "fake_home"
                fake_home.mkdir()
                inst = install_plugin_target("all", home_dir=fake_home)
                assert inst["ok"] and len(inst["installed"]) >= 6
                pst = get_plugins_status(home_dir=fake_home)
                assert all(v["installed"] for v in pst["targets"].values())
                cd_json = json.loads((fake_home / "Library/Application Support/Claude/claude_desktop_config.json").read_text())
                assert cd_json["mcpServers"]["localmediagen"]["args"] == ["mcp", "serve"]
                assert "[mcp_servers.localmediagen]" in (fake_home / ".codex/config.toml").read_text()

                # F. MCP server exposes all 14 tools (GPU media + live WordPress + Voice)
                r_list = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 9, "method": "tools/list", "params": {}})
                tnames = {t["name"] for t in r_list["result"]["tools"]}
                assert {"lk_wp_connect", "lk_wp_site_info", "lk_wp_upload_media", "lk_wp_upsert_page", "lk_wp_update_site", "lk_voice_transcribe", "lk_voice_speak"}.issubset(tnames)

                # G. Wispr-Flow silence diagnostics, auto-gain normalization & MLX Parakeet/Whisper/Voxtral presets
                import struct as _struct, wave as _wave
                sil_wav = tmp_p / "silent.wav"
                with _wave.open(str(sil_wav), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(16000)
                    wf.writeframes(b"\x00\x00" * 16000)
                s_chk = vc.analyze_and_normalize_wav(sil_wav)
                assert s_chk["silent"] is True and s_chk["peak_db"] <= -56.0
                r_sil = vc.transcribe_audio(sil_wav, engine="whisper_local")
                assert r_sil.get("silent") is True and not r_sil.get("ok")

                quiet_wav = tmp_p / "quiet.wav"
                with _wave.open(str(quiet_wav), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(16000)
                    wf.writeframes(_struct.pack("<800h", *[1200 if i % 2 == 0 else -1200 for i in range(800)]))
                q_chk = vc.analyze_and_normalize_wav(quiet_wav)
                assert q_chk["silent"] is False
                # Auto-gain should have boosted peak well above initial ~-28 dB!
                q_after = vc.analyze_and_normalize_wav(quiet_wav)
                assert q_after["peak_db"] > -8.0

                mlx_st = json.loads(urllib.request.urlopen(f"{base}/api/voice/mlx/status", timeout=5).read())
                p_ids = {p["id"] for p in mlx_st["presets"]}
                assert {"parakeet-v3", "parakeet-v2", "mlx-whisper-turbo", "qwen3-asr", "voxtral-realtime"}.issubset(p_ids)

                # H. Offline Pro Design System (/preview/_lk/pro.css) & Multi-Model Pipeline UI hooks
                pro_resp = urllib.request.urlopen(f"{base}/preview/_lk/pro.css", timeout=5)
                assert pro_resp.status == 200 and "text/css" in pro_resp.headers.get("Content-Type", "")
                pro_css = pro_resp.read().decode("utf-8")
                assert "--bg:" in pro_css and ".lk-hero" in pro_css and ".lk-bento" in pro_css
                home_html = urllib.request.urlopen(f"{base}/", timeout=5).read().decode("utf-8")
                assert "Idea to app in seconds." in home_html
                assert 'id="pipelineRibbon"' in home_html and 'id="pipeImgSel"' in home_html and 'id="pipeVidSel"' in home_html
            finally:
                srv.shutdown()
                srv.server_close()
                wpsrv.shutdown()
                wpsrv.server_close()


