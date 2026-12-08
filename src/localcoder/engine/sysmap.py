"""LocalKoder Interactive Codebase System Map Engine (Fast AST & Import Graph).

Scans Python (`ast`), JS/TS/ESM (`import`/`require`), HTML (`<script src>` / `<link href>`),
and PHP (`require`/`include`) to build a real module dependency graph in <100ms with zero
external dependencies — ready to render as an interactive layered architecture map in the Web UI.
"""

from __future__ import annotations

import ast
import os
import re
import time
from pathlib import Path
from typing import Any

SKIP_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache",
    ".pytest_cache", "dist", "build", ".lk-worktrees", "sheets", "unmasked",
}
SCAN_EXTS = {".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".html", ".htm", ".css", ".php"}


def _layer_for_path(rel: str) -> str:
    low = rel.lower()
    parts = Path(low).parts
    if "tests" in parts or Path(low).name.startswith("test_"):
        return "tests"
    if "plugin" in parts or "skills" in parts:
        return "plugins"
    if "engine" in parts or "core" in parts or "backend" in parts or "api" in parts:
        return "engine"
    if low.endswith((".html", ".htm", ".css", ".jsx", ".tsx")) or "wp-theme" in parts or "templates" in parts:
        return "ui"
    if "cli" in low or "server" in low or "web_ui" in low:
        return "app"
    return "module"


def _extract_imports(fp: Path, rel: str, text: str) -> tuple[list[str], int]:
    ext = fp.suffix.lower()
    imports: list[str] = []
    symbols = 0
    if ext == ".py":
        try:
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        imports.append(a.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.append(node.module)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    symbols += 1
        except SyntaxError:
            pass
    elif ext in (".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx"):
        for m in re.finditer(r'''(?:import\s+[\s\S]*?from\s+|require\(\s*)["']([^"']+)["']''', text):
            imports.append(m.group(1))
        symbols = len(re.findall(r"\b(?:function|class|const\s+\w+\s*=\s*(?:async\s*)?\()", text))
    elif ext in (".html", ".htm"):
        for m in re.finditer(r'''(?:src|href|data-glb)\s*=\s*["']([^"']+)["']''', text, flags=re.IGNORECASE):
            val = m.group(1).strip()
            if val and not val.startswith(("http://", "https://", "#", "mailto:", "data:")):
                imports.append(val)
    elif ext == ".php":
        for m in re.finditer(r'''(?:require|include)(?:_once)?\s*\(?['"]([^'"]+)['"]''', text):
            imports.append(m.group(1))
        symbols = len(re.findall(r"\bfunction\s+\w+", text))
    return imports, symbols


def build_system_map(cwd: Path, *, max_files: int = 240) -> dict[str, Any]:
    """Build layered module nodes, real import edges, and hotspots for the workspace."""
    t0 = time.perf_counter()
    root = cwd.resolve()
    files: list[Path] = []
    for cur, dirs, fnames in os.walk(root):
        cp = Path(cur)
        depth = len(cp.relative_to(root).parts)
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".orb-build-") and depth < 5]
        for fn in sorted(fnames):
            fp = cp / fn
            if fp.suffix.lower() in SCAN_EXTS:
                files.append(fp)
                if len(files) >= max_files:
                    break
        if len(files) >= max_files:
            break

    rel_map: dict[str, Path] = {fp.relative_to(root).as_posix(): fp for fp in files}
    # Lookup helpers for Python dotted modules & relative file suffixes
    py_mod_to_rel: dict[str, str] = {}
    stem_to_rels: dict[str, list[str]] = {}
    for rel in rel_map:
        p = Path(rel)
        stem_to_rels.setdefault(p.name, []).append(rel)
        if p.suffix == ".py":
            parts = list(p.with_suffix("").parts)
            if parts and parts[0] == "src":
                parts = parts[1:]
            if parts and parts[-1] == "__init__":
                parts = parts[:-1]
            if parts:
                py_mod_to_rel[".".join(parts)] = rel

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, str]] = []
    edge_seen: set[tuple[str, str]] = set()
    in_deg: dict[str, int] = {rel: 0 for rel in rel_map}
    out_deg: dict[str, int] = {rel: 0 for rel in rel_map}

    for rel, fp in rel_map.items():
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        loc = text.count("\n") + 1
        raw_imports, symbols = _extract_imports(fp, rel, text)
        for imp in raw_imports:
            target = ""
            if imp in py_mod_to_rel:
                target = py_mod_to_rel[imp]
            elif imp.lstrip("/") in rel_map:
                target = imp.lstrip("/")
            else:
                # Relative path check
                cand = (Path(rel).parent / imp).as_posix()
                cand_norm = os.path.normpath(cand)
                for suffix in ("", ".js", ".ts", ".tsx", ".py", ".css", ".html"):
                    if (cand_norm + suffix) in rel_map:
                        target = cand_norm + suffix
                        break
                if not target:
                    base = Path(imp).name
                    hits = stem_to_rels.get(base) or []
                    if len(hits) == 1:
                        target = hits[0]
            if target and target != rel and (rel, target) not in edge_seen:
                edge_seen.add((rel, target))
                edges.append({"source": rel, "target": target})
                out_deg[rel] = out_deg.get(rel, 0) + 1
                in_deg[target] = in_deg.get(target, 0) + 1

        nodes.append({
            "id": rel,
            "label": Path(rel).name,
            "layer": _layer_for_path(rel),
            "loc": loc,
            "symbols": symbols,
            "ext": fp.suffix.lower().lstrip("."),
        })

    for n in nodes:
        n["in_degree"] = in_deg.get(n["id"], 0)
        n["out_degree"] = out_deg.get(n["id"], 0)

    layers: dict[str, int] = {}
    for n in nodes:
        layers[n["layer"]] = layers.get(n["layer"], 0) + 1
    hotspots = sorted(nodes, key=lambda n: -(n["in_degree"] + n["out_degree"] + n["loc"] / 400.0))[:8]

    return {
        "ok": True,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "layers": layers,
        "hotspots": [{"id": h["id"], "layer": h["layer"], "loc": h["loc"], "in": h["in_degree"], "out": h["out_degree"]} for h in hotspots],
        "nodes": nodes,
        "edges": edges,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
