"""Wave 2 tests: Universal Multi-Agent Plugins, 1-Tap Connectors, Dynamic Lazy MCP,
SEP-1865 MCP Apps (Model Studio + GPU Card), Local LLM MCP Tools, and Cross-Agent Skill Discovery.
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from localcoder.engine.plugins import (
    CURATED_CONNECTORS,
    DynamicMCPRegistry,
    discover_cross_agent_skills,
    discover_host_agent_plugins,
    import_discovered_skill,
    import_universal_plugin,
)
from localcoder.engine.preview import get_plugins_status, install_plugin_target
from localcoder.mcp_server import (
    GPU_CARD_URI,
    MCP_APP_MIME,
    STUDIO_URI,
    handle_jsonrpc_message,
)
from localcoder.web_ui import WEBCHAT_HTML, make_web_server


class Wave2MCPServerAndAppTests(unittest.TestCase):
    def test_mcp_server_exposes_llm_lifecycle_tools_and_sep1865_apps(self) -> None:
        init = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertIsNotNone(init)
        caps = init["result"]["capabilities"]
        self.assertIn("resources", caps)
        self.assertIn("extensions", caps)

        tl = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        names = {t["name"] for t in tl["result"]["tools"]}
        for required in (
            "lk_open_model_studio",
            "lk_models_list",
            "lk_models_search",
            "lk_models_download",
            "lk_models_run",
            "lk_evict_gpu",
            "lk_compute_benchmark",
            "lk_remote_deploy",
            "lk_skills_discover",
            "lk_gpu_status",
            "lk_generate_media",
        ):
            self.assertIn(required, names, f"Missing MCP tool: {required}")

        rl = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 3, "method": "resources/list", "params": {}})
        uris = {r["uri"]: r["mimeType"] for r in rl["result"]["resources"]}
        self.assertEqual(uris.get(STUDIO_URI), MCP_APP_MIME)
        self.assertEqual(uris.get(GPU_CARD_URI), MCP_APP_MIME)

        rr = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 4, "method": "resources/read", "params": {"uri": STUDIO_URI}})
        html = rr["result"]["contents"][0]["text"]
        self.assertIn("LocalKoder Model", html)
        self.assertIn("ui/initialize", html)

        ml = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "lk_models_list", "arguments": {}}})
        self.assertFalse(ml["result"]["isError"])
        self.assertIn("structuredContent", ml["result"])
        self.assertIn("hardware", ml["result"]["structuredContent"])

    def test_universal_plugin_install_all_six_agent_targets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_home = Path(td)
            res = install_plugin_target("all", home_dir=fake_home)
            self.assertTrue(res["ok"], res)
            st = get_plugins_status(home_dir=fake_home)
            for target_key in ("antigravity", "codex", "claude_desktop", "claude_cli", "cursor", "opencode"):
                self.assertTrue(st["targets"][target_key]["installed"], f"{target_key} not installed: {st}")
            # Verify Codex App universal manifest + MCP App UIs were installed
            self.assertTrue((fake_home / ".codex" / "plugins" / "cache" / "personal-plugins" / "localkoder" / "1.5.0" / ".codex-plugin" / "plugin.json").is_file())
            self.assertTrue((fake_home / ".gemini" / "config" / "plugins" / "localmediagen-orchestrator" / "ui" / "model_studio.html").is_file())

    def test_cross_agent_skills_discovery_and_import(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_home = Path(td)
            # Plant synthetic skills in Antigravity, Codex, and Claude locations
            for rel, name, desc in (
                (".gemini/skills/agy-demo", "agy-demo", "Antigravity demo skill"),
                (".codex/skills/codex-demo", "codex-demo", "Codex workflow skill"),
                (".claude/skills/claude-demo", "claude-demo", "Claude code skill"),
            ):
                d = fake_home / rel
                d.mkdir(parents=True, exist_ok=True)
                (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {desc}\n---\n# Body\n", encoding="utf-8")

            disc = discover_cross_agent_skills(cwd=fake_home, home_dir=fake_home)
            self.assertTrue(disc["ok"])
            slugs = {s["slug"]: s["source"] for s in disc["skills"]}
            self.assertEqual(slugs.get("agy-demo"), "Antigravity")
            self.assertEqual(slugs.get("codex-demo"), "Codex")
            self.assertEqual(slugs.get("claude-demo"), "Claude")

            # Filter by source & query
            only_codex = discover_cross_agent_skills(cwd=fake_home, query="workflow", source_filter="Codex", home_dir=fake_home)
            self.assertEqual([s["slug"] for s in only_codex["skills"]], ["codex-demo"])

            # Import into LocalKoder skills
            imp = import_discovered_skill(str(fake_home / ".codex" / "skills" / "codex-demo"), scope="global", home_dir=fake_home)
            self.assertTrue(imp["ok"])
            self.assertTrue((fake_home / ".localkoder" / "skills" / "codex-demo" / "SKILL.md").is_file())

    def test_universal_plugin_discovery_and_import_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_home = Path(td)
            # Install our own universal plugin into fake_home, then discover & import it
            install_plugin_target("all", home_dir=fake_home)
            found = discover_host_agent_plugins(home_dir=fake_home)
            self.assertTrue(found["ok"])
            self.assertGreaterEqual(found["count"], 2)
            p_path = found["plugins"][0]["path"]
            imp = import_universal_plugin(p_path, home_dir=fake_home)
            self.assertTrue(imp["ok"])
            self.assertGreaterEqual(len(imp["imported_skills"]), 1)

    def test_curated_connectors_and_web_ui_markers(self) -> None:
        self.assertGreaterEqual(len(CURATED_CONNECTORS), 12)
        for marker in (
            'id="pluginsModal"',
            'id="mcpAppModal"',
            'id="mcpAppFrame"',
            'id="connectorsGrid"',
            'id="crossSkillsList"',
            'id="exportAgentsGrid"',
            "openPluginsStore(",
            "openMcpAppModal(",
        ):
            self.assertIn(marker, WEBCHAT_HTML, f"Missing Wave 2 UI marker: {marker}")


class Wave2ServerIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.srv, self.state, _ = make_web_server(
            cwd=Path(self.tmp.name),
            host="127.0.0.1",
            port=0,
            sessions_dir=Path(self.tmp.name) / "sessions",
        )
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self.th = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.th.start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.tmp.cleanup()

    def test_store_skills_and_plugins_api_endpoints(self) -> None:
        with urllib.request.urlopen(f"{self.base}/api/mcp/store", timeout=5) as r:
            d = json.loads(r.read().decode("utf-8"))
            self.assertTrue(d["ok"])
            self.assertGreaterEqual(len(d["curated"]), 12)

        with urllib.request.urlopen(f"{self.base}/api/skills/discover", timeout=5) as r:
            d = json.loads(r.read().decode("utf-8"))
            self.assertTrue(d["ok"])
            self.assertIn("skills", d)

        with urllib.request.urlopen(f"{self.base}/api/plugins/discover", timeout=5) as r:
            d = json.loads(r.read().decode("utf-8"))
            self.assertTrue(d["ok"])
            self.assertIn("plugins", d)

    def test_yaml_block_scalar_skill_frontmatter_and_gpu_status_keys(self) -> None:
        from localcoder.engine.plugins import _parse_skill_frontmatter
        from localcoder.mcp_server import execute_mcp_tool

        folded = """---
name: adk-sample
description: >
  MUST READ before writing ADK code.
  Handles multiline folded YAML descriptions cleanly.
---
# Body
"""
        name, desc = _parse_skill_frontmatter(folded, "fallback")
        self.assertEqual(name, "adk-sample")
        self.assertIn("MUST READ before writing ADK code.", desc)
        self.assertIn("multiline folded YAML", desc)
        self.assertNotEqual(desc.strip(), ">")

        gpu = execute_mcp_tool("lk_gpu_status", {})
        self.assertTrue(gpu["ok"])
        self.assertGreater(float(gpu["hardware"]["total_ram_gb"]), 0.0)
        self.assertIn("memory", gpu)
        self.assertIn("disk_free_gib", gpu["memory"])
        self.assertIn("pressure", gpu["memory"])
        self.assertIn("live_models", gpu)

    def test_workspace_file_suffix_fallback_and_preview_html_404(self) -> None:
        wp_tpl = Path(self.tmp.name) / "wp-theme" / "templates" / "front-page.html"
        wp_tpl.parent.mkdir(parents=True, exist_ok=True)
        wp_tpl.write_text(
            '<!-- wp:html --><img src="/wp-content/themes/abyssal-blue/assets/hero.png"><h1>Abyssal</h1><!-- /wp:html -->',
            encoding="utf-8",
        )
        # Suffix fallback resolves templates/front-page.html -> wp-theme/templates/front-page.html
        with urllib.request.urlopen(f"{self.base}/api/file?path=templates/front-page.html&preview=1", timeout=5) as r:
            self.assertEqual(r.status, 200)
            body = r.read().decode("utf-8")
            self.assertIn("/preview/wp-theme/assets/hero.png", body)
            self.assertNotIn("<!-- wp:html -->", body)
            self.assertIn('<base href="/preview/wp-theme/templates/">', body)

        # HEAD returns 200 for resolved file and 404 for truly missing file
        req_ok = urllib.request.Request(f"{self.base}/api/file?path=templates/front-page.html", method="HEAD")
        with urllib.request.urlopen(req_ok, timeout=5) as r:
            self.assertEqual(r.status, 200)

        # Missing file with preview=1 returns clean dark HTML (never raw JSON Pretty-print)
        req_miss = urllib.request.Request(f"{self.base}/api/file?path=missing/nope.html&preview=1")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req_miss, timeout=5)
        self.assertEqual(ctx.exception.code, 404)
        self.assertIn("text/html", ctx.exception.headers.get("Content-Type", ""))
        self.assertIn("Preview file not found", ctx.exception.read().decode("utf-8"))

    def test_studio3d_capabilities_i23d_dry_run_and_api(self) -> None:
        from localcoder.engine.studio3d import build_remote_i23d_recipe, run_image_to_3d
        from localcoder.mcp_server import execute_mcp_tool

        # Create a test image in workspace
        img = Path(self.tmp.name) / "media" / "jellyfish.png"
        img.parent.mkdir(parents=True, exist_ok=True)
        img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 3000)

        with urllib.request.urlopen(f"{self.base}/api/3d/status", timeout=5) as r:
            d = json.loads(r.read().decode("utf-8"))
            self.assertTrue(d["ok"])
            self.assertIn("blender", d)
            self.assertIn("local_3d", d)
            prov_ids = {p["id"] for p in d["providers"]}
            self.assertTrue({"local", "modal", "runpod", "space"}.issubset(prov_ids))
            self.assertEqual(len(d["workspace_images"]), 1)

        # Dry-run Image-to-3D across Modal, RunPod, Space
        for prov, mod in [("modal", "trellis2"), ("runpod", "hunyuan21"), ("space", "triposr")]:
            res = run_image_to_3d(Path(self.tmp.name), "media/jellyfish.png", backend=prov, model=mod, max_cost=1.5, dry_run=True)
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["backend"], prov)
            self.assertIn("recipe", res)
        self.assertIn("script", build_remote_i23d_recipe("modal", "trellis2"))
        self.assertIn("deploy_cmd", build_remote_i23d_recipe("runpod", "hunyuan21"))

        # MCP server tool lk_3d_status
        st_mcp = execute_mcp_tool("lk_3d_status", {"cwd": self.tmp.name})
        self.assertTrue(st_mcp["ok"])
        self.assertIn("providers", st_mcp)


if __name__ == "__main__":
    unittest.main()
