"""Persistent Hot Apple Silicon MLX STT Worker for Wispr-Flow-style low-latency dictation.

Runs under any Python interpreter with `mlx_audio` installed (e.g. `.venv-omlx`),
keeping Parakeet TDT 0.6B v2/v3 (~0.7G RAM, ~60-150ms!), MLX Whisper Large-v3-Turbo,
Qwen3-ASR 0.6B, or Voxtral Mini 4B Realtime hot on a localhost HTTP port with zero
`webrtcvad` dependency.

Endpoints:
  GET  /health      -> {"ok": true, "ready": bool, "model": ..., "status": ...}
  POST /transcribe  -> {"wav_path": "..."} -> {"ok": true, "text": "...", "latency_ms": ...}
  POST /unload      -> unloads model & exits cleanly
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any


def _extract_text(res: Any) -> str:
    if res is None:
        return ""
    if isinstance(res, str):
        return res.strip()
    if hasattr(res, "text"):
        return str(getattr(res, "text") or "").strip()
    if isinstance(res, dict):
        return str(res.get("text") or "").strip()
    if isinstance(res, (list, tuple)):
        return " ".join(_extract_text(x) for x in res if x).strip()
    return str(res).strip()


def run_worker(model_id: str, port: int, host: str = "127.0.0.1") -> int:
    state: dict[str, Any] = {
        "model_id": model_id,
        "ready": False,
        "status": "loading",
        "error": "",
        "load_s": 0.0,
        "model": None,
        "lock": threading.Lock(),
    }

    def _loader() -> None:
        t0 = time.perf_counter()
        try:
            import mlx.core as mx
            from mlx_audio.stt import load as stt_load

            state["status"] = f"downloading/loading {model_id}"
            mod = stt_load(model_id)
            state["model"] = mod
            state["load_s"] = round(time.perf_counter() - t0, 2)
            state["ready"] = True
            state["status"] = "ready"
            mx.clear_cache()
        except Exception as e:
            state["error"] = str(e)
            state["status"] = "error"

    threading.Thread(target=_loader, daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            return

        def _send(self, obj: dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send({
                    "ok": not bool(state["error"]),
                    "ready": bool(state["ready"]),
                    "status": state["status"],
                    "model": state["model_id"],
                    "load_s": state["load_s"],
                    "error": state["error"],
                })
                return
            self._send({"ok": False, "error": "Not found"}, 404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = {}
            if length > 0:
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8", errors="replace"))
                except Exception:
                    body = {}

            if self.path == "/unload":
                state["model"] = None
                state["ready"] = False
                gc.collect()
                self._send({"ok": True})
                threading.Thread(target=lambda: (time.sleep(0.1), os._exit(0)), daemon=True).start()
                return

            if self.path == "/transcribe":
                if state["error"]:
                    self._send({"ok": False, "error": state["error"]}, 500)
                    return
                if not state["ready"] or state["model"] is None:
                    self._send({"ok": False, "loading": True, "error": f"Model still loading ({state['status']})..."}, 503)
                    return
                wav_path = str(body.get("wav_path") or "").strip()
                lang = str(body.get("language") or "").strip()
                if not wav_path or not Path(wav_path).is_file():
                    self._send({"ok": False, "error": f"Audio file missing: {wav_path}"}, 400)
                    return
                t0 = time.perf_counter()
                with state["lock"]:
                    try:
                        import mlx.core as mx

                        mod = state["model"]
                        sig = inspect.signature(mod.generate)
                        kw: dict[str, Any] = {}
                        if "verbose" in sig.parameters:
                            kw["verbose"] = False
                        if lang and lang != "auto" and "language" in sig.parameters:
                            kw["language"] = lang[:2]
                        out = mod.generate(wav_path, **kw)
                        txt = _extract_text(out)
                        mx.clear_cache()
                        self._send({
                            "ok": True,
                            "text": txt,
                            "model": state["model_id"],
                            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        })
                    except Exception as e:
                        self._send({"ok": False, "error": str(e)}, 500)
                return

            self._send({"ok": False, "error": "Not found"}, 404)

    srv = HTTPServer((host, int(port)), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ns = ap.parse_args()
    raise SystemExit(run_worker(ns.model, ns.port, ns.host))
