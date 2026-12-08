"""Unit & integration tests for LocalKoder Wave 3 (Hybrid RAG, Git-Worktree Swarms, System Map, Film Crew Director, Egress Guard & Tier-1 Reflex, MCP Doctor & Toolsets)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from localcoder.engine.director import approve_storyboard_and_export_orb, create_storyboard_plan
from localcoder.engine.egress import check_egress_allowed, get_egress_policy, try_tier1_reflex
from localcoder.engine.rag import get_rag_status, index_workspace_rag, query_workspace_rag
from localcoder.engine.swarm import check_and_merge_swarm, cleanup_swarm, create_worktree_swarm
from localcoder.engine.sysmap import build_system_map
from localcoder.mcp_server import execute_mcp_tool, get_filtered_tools, handle_jsonrpc_message, run_mcp_doctor


class Wave3StudioTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "engine").mkdir()
        (self.root / "engine" / "ocean.py").write_text(
            "def render_jellyfish_bioluminescence(intensity: float) -> float:\n"
            "    '''Compute pulsing cyan/magenta reef shader glow.'''\n"
            "    return intensity * 1.42\n",
            encoding="utf-8",
        )
        (self.root / "app.py").write_text(
            "from engine.ocean import render_jellyfish_bioluminescence\n"
            "def main():\n"
            "    print(render_jellyfish_bioluminescence(2.5))\n",
            encoding="utf-8",
        )
        (self.root / "README.md").write_text(
            "# Abyssal Aquarium\n\n## Bioluminescent Reef\nOur 4D Blender jellyfish pulses smoothly at 60 FPS.\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_hybrid_sqlite_fts5_rag_index_and_grounded_query(self) -> None:
        idx = index_workspace_rag(self.root)
        self.assertTrue(idx["ok"])
        self.assertEqual(idx["total_files"], 3)
        self.assertGreaterEqual(idx["total_chunks"], 3)

        st = get_rag_status(self.root)
        self.assertTrue(st["indexed"])
        self.assertEqual(st["total_files"], 3)

        q_code = query_workspace_rag(self.root, "render_jellyfish_bioluminescence")
        self.assertTrue(q_code["ok"])
        self.assertEqual(q_code["mode"], "identifier_bm25_weighted")
        self.assertTrue(any("engine/ocean.py" in h["path"] for h in q_code["hits"]))
        self.assertIn("def render_jellyfish_bioluminescence", q_code["hits"][0]["citation"])

        q_prose = query_workspace_rag(self.root, "4D Blender jellyfish pulses smoothly")
        self.assertTrue(q_prose["ok"])
        self.assertTrue(any(h["path"] == "README.md" for h in q_prose["hits"]))

    def test_system_map_ast_dependency_graph(self) -> None:
        sm = build_system_map(self.root)
        self.assertTrue(sm["ok"])
        self.assertEqual(sm["node_count"], 2)
        self.assertTrue(any(e["source"] == "app.py" and e["target"] == "engine/ocean.py" for e in sm["edges"]))

    def test_git_worktree_swarm_create_check_merge_cleanup(self) -> None:
        subprocess.run(["git", "init", "-b", "main"], cwd=str(self.root), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@localkoder.dev"], cwd=str(self.root), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "LocalKoder Test"], cwd=str(self.root), check=True, capture_output=True)
        subprocess.run(["git", "add", "."], cwd=str(self.root), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(self.root), check=True, capture_output=True)

        sw = create_worktree_swarm(
            self.root,
            [
                {"id": "ui", "title": "Add CSS", "prompt": "Add theme css"},
                {"id": "api", "title": "Add API", "prompt": "Add endpoint", "depends_on": ["ui"]},
            ],
            flight_mode=True,
        )
        self.assertTrue(sw["ok"], sw)
        sid = sw["swarm"]["id"]
        # Simulate parallel edits in both isolated worktrees
        w0 = Path(sw["swarm"]["workers"][0]["worktree"])
        w1 = Path(sw["swarm"]["workers"][1]["worktree"])
        (w0 / "style.css").write_text("body{color:#fff}\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=str(w0), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "add style"], cwd=str(w0), check=True, capture_output=True)
        (w1 / "api.py").write_text("OK = True\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=str(w1), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "add api"], cwd=str(w1), check=True, capture_output=True)

        mres = check_and_merge_swarm(sid, apply_merge=True)
        self.assertTrue(mres["ok"], mres)
        self.assertEqual(mres["order"], ["ui", "api"])
        self.assertFalse(mres["has_conflict"])
        self.assertTrue((self.root / "style.css").is_file())
        self.assertTrue((self.root / "api.py").is_file())

        cl = cleanup_swarm(sid, delete_branches=True)
        self.assertTrue(cl["ok"])

    def test_director_storyboard_checkpoint_and_orb_export(self) -> None:
        pl = create_storyboard_plan("A glowing bioluminescent jellyfish dives through neon coral", shot_count=4, bpm=120.0)
        self.assertTrue(pl["ok"])
        pid = pl["project"]["id"]
        self.assertEqual(pl["project"]["checkpoint"], "awaiting_storyboard_approval")
        self.assertEqual(len(pl["project"]["shots"]), 4)

        ap = approve_storyboard_and_export_orb(pid, self.root)
        self.assertTrue(ap["ok"])
        self.assertEqual(ap["project"]["checkpoint"], "approved_for_render")
        self.assertTrue((self.root / ap["orb_path"]).is_file())

    def test_egress_guard_reflex_and_mcp_doctor_toolsets(self) -> None:
        pol = get_egress_policy()
        self.assertIn("social_post", pol["require_approval_for"])
        self.assertFalse(check_egress_allowed(action="social_post")["allowed"])
        self.assertTrue(check_egress_allowed(domain="huggingface.co")["allowed"])

        rx = try_tier1_reflex("system map", self.root)
        self.assertIsNotNone(rx)
        self.assertEqual(rx["tier"], 1)

        self.assertLessEqual(len(get_filtered_tools("rag")), 6)
        self.assertLessEqual(len(get_filtered_tools("swarm")), 6)
        tl = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 9, "method": "tools/list"}, toolset="3d")
        self.assertEqual(len(tl["result"]["tools"]), 4)

        doc = run_mcp_doctor()
        self.assertTrue(doc["ok"])
        self.assertGreaterEqual(doc["tools_count"], 28)

        rag_mcp = execute_mcp_tool("lk_rag_query", {"cwd": str(self.root), "query": "jellyfish"})
        self.assertTrue(rag_mcp["ok"])


class Wave3WebIntegrationTests(unittest.TestCase):
    def test_web_js_syntax_and_dynamic_tool_pruning(self) -> None:
        import re
        from localcoder.web_ui import AGENT_TOOLS_SCHEMA, WEBCHAT_HTML, _select_tools_for_turn

        scripts = re.findall(r"<script>(.*?)</script>", WEBCHAT_HTML, re.S)
        self.assertTrue(scripts)
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
            tf.write(scripts[-1])
            js_path = Path(tf.name)
        try:
            r = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, msg=r.stderr)
        finally:
            js_path.unlink(missing_ok=True)

        all_n = len(AGENT_TOOLS_SCHEMA)
        t_simple = _select_tools_for_turn("coding", "Fix CSS padding in index.html")
        t_blender = _select_tools_for_turn("coding", "Animate Blender 4D jellyfish and export GLB to WordPress wp-theme")
        self.assertEqual(len(t_simple), 6)
        self.assertLess(len(t_blender), all_n - 8)
        b_names = {t["function"]["name"] for t in t_blender}
        self.assertTrue({"blender_run_code", "blender_export_glb", "write_file", "start_preview_server"}.issubset(b_names))

        t_instinct = _select_tools_for_turn("coding", "Hello! What can you do?")
        self.assertIsNone(t_instinct)

    def test_wave35_lesson_pearls_self_improve_cast_and_upscale(self) -> None:
        from localcoder.engine.studio_extras import (
            lesson_pearl_action,
            manage_cast_library,
            run_self_improve_diagnose,
            set_codebase_lock,
        )
        from localcoder.mcp_server import MCP_TOOLS

        self.assertGreaterEqual(len(MCP_TOOLS), 37)
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            # 1. Lesson Pearls -> MEMORY.md distillation
            r_b = lesson_pearl_action("begin", title="4D Blender Export", cwd=ws)
            self.assertTrue(r_b["ok"])
            lesson_pearl_action("step", step="Export GLB with animations enabled", kind="remember", cwd=ws)
            lesson_pearl_action("step", step="Never call read_factory_settings", kind="avoid", cwd=ws)
            r_e = lesson_pearl_action("end", cwd=ws)
            self.assertTrue(r_e["ok"])
            self.assertIn("Export GLB", (ws / "MEMORY.md").read_text(encoding="utf-8"))

            # 2. Self-Improvement Engine with Codebase Lock
            set_codebase_lock(True)
            r_si = run_self_improve_diagnose(ws, test_cmd="python3 -c \"print('ok')\"")
            self.assertTrue(r_si["ok"])
            self.assertTrue(r_si["report"]["passed"])
            self.assertTrue(r_si["report"]["codebase_locked"])

            # 3. Cast Library upsert + delete
            r_c = manage_cast_library("upsert", name="Abyssal Jellyfish Hero", kind="character", style_prompt="Bioluminescent cyan neon bell", seed=77, consent_confirmed=True)
            self.assertTrue(r_c["ok"])
            self.assertEqual(r_c["member"]["seed"], 77)
            manage_cast_library("delete", name="Abyssal Jellyfish Hero")

    def test_wave3_web_rest_endpoints_and_tier1_reflex(self) -> None:
        import json
        import threading
        import urllib.request
        from localcoder.web_ui import make_web_server

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "app.py").write_text("import utils\ndef greet():\n    return 'hello jellyfish'\n", encoding="utf-8")
            (ws / "utils.py").write_text("def helper():\n    return 42\n", encoding="utf-8")
            srv, state, _url = make_web_server(
                api_base="http://127.0.0.1:1/v1",
                api_key="",
                model="test-model",
                cwd=ws,
                port=0,
            )
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{port}"
            hdrs = {"X-LocalCoder-Token": state.token, "Content-Type": "application/json"}
            try:
                # 1. AST System Map
                with urllib.request.urlopen(urllib.request.Request(f"{base}/api/sysmap", headers=hdrs)) as resp:
                    sm = json.loads(resp.read())
                self.assertTrue(sm["ok"])
                self.assertEqual(sm["node_count"], 2)
                self.assertEqual(sm["edge_count"], 1)

                # 2. Hybrid RAG Index + Query
                req_idx = urllib.request.Request(f"{base}/api/rag/index", data=b"{}", headers=hdrs, method="POST")
                with urllib.request.urlopen(req_idx) as resp:
                    idx = json.loads(resp.read())
                self.assertGreaterEqual(idx["total_files"], 2)

                req_q = urllib.request.Request(f"{base}/api/rag/query", data=json.dumps({"query": "greet jellyfish"}).encode(), headers=hdrs, method="POST")
                with urllib.request.urlopen(req_q) as resp:
                    qr = json.loads(resp.read())
                self.assertTrue(qr["hits"])
                self.assertIn("app.py", qr["hits"][0]["citation"])

                # 3. Film Crew Director Plan + Approve -> .orb
                req_dp = urllib.request.Request(f"{base}/api/director/plan", data=json.dumps({"logline": "Deep-sea launch"}).encode(), headers=hdrs, method="POST")
                with urllib.request.urlopen(req_dp) as resp:
                    dp = json.loads(resp.read())
                self.assertTrue(dp["ok"])
                pid = dp["project"]["id"]
                req_da = urllib.request.Request(f"{base}/api/director/approve", data=json.dumps({"id": pid}).encode(), headers=hdrs, method="POST")
                with urllib.request.urlopen(req_da) as resp:
                    da = json.loads(resp.read())
                self.assertTrue(da["ok"])
                self.assertTrue((ws / da["orb_path"]).is_file())

                # 4. Tier-1 Reflex (<50ms, 0 LLM calls even with dead API port :1!)
                req_ref = urllib.request.Request(
                    f"{base}/api/chat",
                    data=json.dumps({"message": "system map", "mode": "coding"}).encode(),
                    headers=hdrs,
                    method="POST",
                )
                with urllib.request.urlopen(req_ref) as resp:
                    sse = resp.read().decode("utf-8")
                self.assertIn('"reflex": true', sse)
                self.assertIn("Reflex (0 LLM calls)", sse)
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
