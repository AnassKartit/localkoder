"""Local + Cloud Voice Engine (Speech-to-Text & Text-to-Speech) for LocalKoder.

Zero-VRAM instant offline defaults on macOS Apple Silicon:
  - STT: local `whisper-cli` (whisper.cpp Metal, auto-discovering ggml-*.bin models)
         + Web Speech API in browser + Cloud (OpenAI / Groq Whisper / Mistral Voxtral / Deepgram / Custom)
  - TTS: macOS native `say` (0 MB VRAM, instant offline, multilingual)
         + ElevenLabs Cloud + OpenAI TTS (`gpt-4o-mini-tts`) + Local/Remote Kokoro / Voxtral-4B-TTS / Custom OpenAI-compatible `/v1/audio/speech`.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Any

from localcoder.engine.hardware import pick_free_port
from localcoder.engine.remote_gpu import get_credential

VOICE_CONFIG_PATH = Path.home() / ".localcoder" / "voice_config.json"
VOICE_USAGE_PATH = Path.home() / ".localcoder" / "voice_usage.json"

# Approximate cloud STT USD cost per audio minute (local engines = $0.00)
_STT_USD_PER_MIN: dict[str, float] = {
    "gemini": 0.0005,
    "groq": 0.00067,
    "openai": 0.0030,
    "mistral_voxtral": 0.0010,
}


def get_voice_usage() -> dict[str, Any]:
    """Return month-to-date voice transcription spend (USD) and seconds."""
    ym = time.strftime("%Y-%m")
    try:
        if VOICE_USAGE_PATH.is_file():
            d = json.loads(VOICE_USAGE_PATH.read_text(encoding="utf-8"))
            if isinstance(d, dict) and d.get("month") == ym:
                return {
                    "month": ym,
                    "total_usd": round(float(d.get("total_usd") or 0.0), 6),
                    "cloud_seconds": round(float(d.get("cloud_seconds") or 0.0), 1),
                    "local_seconds": round(float(d.get("local_seconds") or 0.0), 1),
                    "calls": int(d.get("calls") or 0),
                }
    except Exception:
        pass
    return {"month": ym, "total_usd": 0.0, "cloud_seconds": 0.0, "local_seconds": 0.0, "calls": 0}


def _record_voice_usage(engine: str, duration_s: float) -> dict[str, Any]:
    """Persist month-to-date voice spend safely (chmod 0600)."""
    u = get_voice_usage()
    dur = max(0.5, float(duration_s or 1.0))
    rate = _STT_USD_PER_MIN.get(engine, 0.0)
    if rate > 0:
        u["cloud_seconds"] = round(u["cloud_seconds"] + dur, 1)
        u["total_usd"] = round(u["total_usd"] + (dur / 60.0) * rate, 6)
    else:
        u["local_seconds"] = round(u["local_seconds"] + dur, 1)
    u["calls"] = int(u["calls"]) + 1
    try:
        VOICE_USAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
        VOICE_USAGE_PATH.write_text(json.dumps(u, indent=2), encoding="utf-8")
        try:
            os.chmod(VOICE_USAGE_PATH, 0o600)
        except OSError:
            pass
    except Exception:
        pass
    return u


def _wav_duration_seconds(wav_path: Path) -> float:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            fr = wf.getframerate() or 16000
            return max(0.5, wf.getnframes() / float(fr))
    except Exception:
        return 3.0

MLX_STT_PRESETS: dict[str, dict[str, Any]] = {
    "parakeet-v3": {
        "id": "parakeet-v3",
        "label": "NVIDIA Parakeet TDT 0.6B v3 (MLX · 25 langs)",
        "repo_id": "mlx-community/parakeet-tdt-0.6b-v3",
        "ram_gb": 0.7,
        "latency_ms": 90,
        "notes": "Wispr-Flow speed (~90ms) · 25 languages · crisp punctuation",
    },
    "parakeet-v2": {
        "id": "parakeet-v2",
        "label": "NVIDIA Parakeet TDT 0.6B v2 (MLX · Best English)",
        "repo_id": "mlx-community/parakeet-tdt-0.6b-v2",
        "ram_gb": 0.7,
        "latency_ms": 75,
        "notes": "#1 English ASR leaderboard · ~75ms on M4 Pro · punctuation + caps",
    },
    "mlx-whisper-turbo": {
        "id": "mlx-whisper-turbo",
        "label": "MLX Whisper Large-v3-Turbo (99 langs)",
        "repo_id": "mlx-community/whisper-large-v3-turbo",
        "ram_gb": 1.6,
        "latency_ms": 240,
        "notes": "99 languages including Arabic/French/English on Apple Silicon MLX",
    },
    "qwen3-asr": {
        "id": "qwen3-asr",
        "label": "Qwen3-ASR 0.6B 8-bit (MLX · Multilingual)",
        "repo_id": "mlx-community/Qwen3-ASR-0.6B-8bit",
        "ram_gb": 0.7,
        "latency_ms": 140,
        "notes": "Compact 0.6B multilingual MLX speech model",
    },
    "voxtral-realtime": {
        "id": "voxtral-realtime",
        "label": "Mistral Voxtral Mini 4B Realtime 4-bit (MLX)",
        "repo_id": "mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit",
        "ram_gb": 2.5,
        "latency_ms": 220,
        "notes": "Mistral streaming ASR · strong EN/FR/AR/ES accuracy",
    },
}


def discover_mlx_audio_python() -> str:
    """Locate a Python interpreter that has `mlx_audio` installed (zero manual setup)."""
    candidates: list[Path] = []
    cli_bin = shutil.which("mlx_audio.stt.generate")
    if cli_bin:
        candidates.append(Path(cli_bin).resolve().parent / "python")
    candidates.extend([
        Path(sys.executable),
        Path.home() / "x" / "qwen4" / ".venv-omlx" / "bin" / "python",
        Path.home() / ".localcoder" / "venv-mlx-audio" / "bin" / "python",
        Path.home() / ".localcoder-v05" / "venv" / "bin" / "python",
    ])
    seen: set[str] = set()
    for cand in candidates:
        sc = str(cand)
        if sc in seen or not cand.is_file():
            continue
        seen.add(sc)
        try:
            r = subprocess.run([sc, "-c", "import mlx_audio.stt"], capture_output=True, timeout=4)
            if r.returncode == 0:
                return sc
        except Exception:
            pass
    return ""


class MLXSTTManager:
    """Manages one persistent hot Apple Silicon MLX STT worker (Parakeet / Whisper / Voxtral)."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen[bytes] | None = None
        self.port: int = 0
        self.preset: str = ""
        self.repo_id: str = ""
        self.log_path: str = ""

    def is_running(self) -> bool:
        return bool(self._proc is not None and self._proc.poll() is None and self.port > 0)

    def health(self) -> dict[str, Any]:
        if not self.is_running():
            return {"ok": True, "running": False, "ready": False, "preset": "", "model": ""}
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1.2) as r:
                d = json.loads(r.read().decode("utf-8", errors="replace"))
                d["running"] = True
                d["preset"] = self.preset
                d["port"] = self.port
                return d
        except Exception as e:
            return {"ok": False, "running": True, "ready": False, "preset": self.preset, "model": self.repo_id, "error": str(e)}

    def stop(self) -> dict[str, Any]:
        if self.is_running():
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{self.port}/unload", data=b"{}", method="POST")
                urllib.request.urlopen(req, timeout=1.0).read()
            except Exception:
                pass
            if self._proc and self._proc.poll() is None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=2)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
        self._proc = None
        self.port = 0
        self.preset = ""
        self.repo_id = ""
        return {"ok": True, "running": False}

    def start(self, preset_or_repo: str = "parakeet-v3", *, wait_s: float = 0.0) -> dict[str, Any]:
        py = discover_mlx_audio_python()
        if not py:
            return {
                "ok": False,
                "error": "mlx-audio not found in Python environments. Install with: uv pip install mlx-audio",
            }
        meta = MLX_STT_PRESETS.get(preset_or_repo)
        repo_id = meta["repo_id"] if meta else preset_or_repo
        preset_key = meta["id"] if meta else "custom"
        if self.is_running() and self.repo_id == repo_id:
            return self.health()
        self.stop()
        worker_py = Path(__file__).resolve().parent / "mlx_stt_worker.py"
        port = pick_free_port(8765)
        log_dir = Path.home() / ".localcoder" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_p = log_dir / f"mlx_stt_{port}.log"
        lf = open(log_p, "wb")
        self._proc = subprocess.Popen(
            [py, str(worker_py), "--model", repo_id, "--port", str(port)],
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.port = port
        self.preset = preset_key
        self.repo_id = repo_id
        self.log_path = str(log_p)

        deadline = time.time() + max(0.5, float(wait_s))
        while time.time() < deadline:
            h = self.health()
            if h.get("ready") or h.get("error"):
                return h
            time.sleep(0.35)
        h = self.health()
        h["log_path"] = str(log_p)
        return h

    def transcribe(self, wav_path: Path, *, language: str = "", preset_or_repo: str = "parakeet-v3") -> dict[str, Any]:
        meta = MLX_STT_PRESETS.get(preset_or_repo)
        want_repo = meta["repo_id"] if meta else preset_or_repo
        if not self.is_running() or (want_repo and self.repo_id != want_repo):
            st = self.start(preset_or_repo, wait_s=25.0)
            if not st.get("ok"):
                return st
            if not st.get("ready"):
                return {"ok": False, "loading": True, "error": f"Downloading/loading {want_repo} ({st.get('status')}) — try speaking again in a few seconds!"}
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{self.port}/transcribe",
                data=json.dumps({"wav_path": str(wav_path.resolve()), "language": language}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as r:
                d = json.loads(r.read().decode("utf-8", errors="replace"))
                d["engine"] = f"mlx:{self.preset}"
                return d
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace")
            try:
                return json.loads(raw)
            except Exception:
                return {"ok": False, "error": f"MLX STT HTTP {e.code}: {raw[:220]}"}
        except Exception as e:
            return {"ok": False, "error": f"MLX STT request failed: {e}"}


_GLOBAL_MLX_STT = MLXSTTManager()


def get_mlx_stt_manager() -> MLXSTTManager:
    return _GLOBAL_MLX_STT


def analyze_and_normalize_wav(wav_path: Path) -> dict[str, Any]:
    """Measure peak & RMS dB of a 16-bit PCM WAV in <2ms; auto-gain quiet speech; detect silent mics!"""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            nframes = wf.getnframes()
            if sw != 2 or nframes == 0:
                return {"ok": True, "peak_db": -20.0, "rms_db": -30.0, "duration_s": 0.0, "silent": nframes == 0}
            raw = wf.readframes(nframes)
        samples = struct.unpack(f"<{len(raw)//2}h", raw)
        peak = max((abs(x) for x in samples), default=0)
        mean_sq = sum(x * x for x in samples) / max(1, len(samples))
        rms = math.sqrt(mean_sq)
        peak_db = round(20.0 * math.log10(peak / 32768.0), 1) if peak > 0 else -96.0
        rms_db = round(20.0 * math.log10(rms / 32768.0), 1) if rms > 0 else -96.0
        dur_s = round(nframes / float(max(1, sr)), 2)
        if peak_db <= -56.0:
            return {"ok": True, "peak_db": peak_db, "rms_db": rms_db, "duration_s": dur_s, "silent": True}
        # Auto-boost quiet microphone recordings cleanly up to -3 dB peak so Whisper/Parakeet hears every syllable!
        if peak_db < -14.0 and peak > 0:
            gain = min(14.0, (0.72 * 32767.0) / float(peak))
            boosted = [max(-32767, min(32767, int(round(x * gain)))) for x in samples]
            with wave.open(str(wav_path), "wb") as wo:
                wo.setnchannels(nch)
                wo.setsampwidth(2)
                wo.setframerate(sr)
                wo.writeframes(struct.pack(f"<{len(boosted)}h", *boosted))
        return {"ok": True, "peak_db": peak_db, "rms_db": rms_db, "duration_s": dur_s, "silent": False}
    except Exception:
        return {"ok": True, "peak_db": -20.0, "rms_db": -30.0, "duration_s": 0.0, "silent": False}

WHISPER_MODEL_SEARCH_DIRS = [
    Path.home() / ".cache" / "hyperframes" / "whisper" / "models",
    Path.home() / ".cache" / "whisper",
    Path.home() / ".localcoder" / "whisper",
    Path("/opt/homebrew/share/whisper-cpp"),
    Path("/usr/local/share/whisper-cpp"),
]

# Default ElevenLabs voice IDs (Rachel / Adam / Bella)
ELEVENLABS_VOICES: dict[str, str] = {
    "rachel": "21m00Tcm4TlvDq8ikWAM",
    "adam": "pNInz6obpgDQGcFmaJgB",
    "bella": "EXAVITQu4vr4xnSDxMaL",
    "antoni": "ErXwobaYiN019PkySvjV",
    "josh": "TxGEqnHWrfWFTfGW9XjX",
}

OPENAI_TTS_VOICES = ["alloy", "ash", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer"]


def get_voice_config() -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "stt_engine": "auto",       # auto | browser | whisper_local | openai | groq | mistral_voxtral | custom
        "stt_model": "",
        "stt_url": "",
        "tts_engine": "auto",       # auto | macos_say | browser | elevenlabs | openai | custom
        "tts_voice": "Samantha",
        "tts_model": "",
        "tts_url": "",
        "language": "en",
        "auto_speak": False,
        "hands_free": False,
    }
    if VOICE_CONFIG_PATH.is_file():
        try:
            raw = json.loads(VOICE_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                defaults.update({k: v for k, v in raw.items() if k in defaults})
        except Exception:
            pass
    return defaults


def save_voice_config(**kwargs: Any) -> dict[str, Any]:
    cur = get_voice_config()
    for k, v in kwargs.items():
        if k in cur and v is not None:
            cur[k] = v
    try:
        VOICE_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        VOICE_CONFIG_PATH.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
    except Exception:
        pass
    return cur


def discover_local_whisper_models() -> list[dict[str, Any]]:
    """Find downloaded ggml-*.bin Whisper models on disk (ordered small -> tiny -> base -> medium -> large)."""
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for d in WHISPER_MODEL_SEARCH_DIRS:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.bin")):
            rp = str(p.resolve())
            if rp in seen:
                continue
            seen.add(rp)
            sz_mb = round(p.stat().st_size / (1024 * 1024), 1)
            found.append({"name": p.stem, "path": rp, "size_mb": sz_mb})

    def _rank(item: dict[str, Any]) -> tuple[int, float]:
        n = item["name"].lower()
        if "small" in n:
            return (0, item["size_mb"])
        if "base" in n:
            return (1, item["size_mb"])
        if "tiny" in n:
            return (2, item["size_mb"])
        if "medium" in n:
            return (3, item["size_mb"])
        return (4, item["size_mb"])

    found.sort(key=_rank)
    return found


def list_macos_voices() -> list[dict[str, str]]:
    """Return curated macOS `say` voices available on this Mac."""
    if not shutil.which("say"):
        return []
    preferred = ["Samantha", "Daniel", "Karen", "Moira", "Nora", "Amelie", "Majed", "Eddy (English (US))", "Flo (English (US))", "Reed (English (US))"]
    try:
        out = subprocess.check_output(["say", "-v", "?"], text=True, timeout=4, stderr=subprocess.DEVNULL)
        avail: dict[str, str] = {}
        for line in out.splitlines():
            m = re.match(r"^(.+?)\s+([a-z]{2}_[A-Z]{2})\s+#", line)
            if m:
                avail[m.group(1).strip()] = m.group(2).strip()
        rows: list[dict[str, str]] = []
        for pv in preferred:
            if pv in avail:
                rows.append({"name": pv, "locale": avail[pv]})
        if not rows:
            for k, loc in list(avail.items())[:12]:
                rows.append({"name": k, "locale": loc})
        return rows
    except Exception:
        return [{"name": "Samantha", "locale": "en_US"}]


def get_voice_capabilities() -> dict[str, Any]:
    """Probe local & cloud STT/TTS capabilities on this machine."""
    whisper_bin = shutil.which("whisper-cli") or shutil.which("whisper-cpp") or shutil.which("whisper") or ""
    whisper_models = discover_local_whisper_models()
    has_say = bool(shutil.which("say"))
    has_ffmpeg = bool(shutil.which("ffmpeg"))
    mlx_py = discover_mlx_audio_python()
    mlx_health = _GLOBAL_MLX_STT.health()
    creds = {
        prov: bool(get_credential(prov))
        for prov in ("openai", "elevenlabs", "groq", "mistral", "deepgram", "gemini")
    }
    return {
        "config": get_voice_config(),
        "local": {
            "whisper_cli": bool(whisper_bin),
            "whisper_bin": whisper_bin,
            "whisper_models": whisper_models,
            "mlx_audio_ready": bool(mlx_py),
            "mlx_audio_python": mlx_py,
            "mlx_stt_status": mlx_health,
            "mlx_stt_presets": list(MLX_STT_PRESETS.values()),
            "macos_say": has_say,
            "kokoro_ready": _kokoro_available(),
            "macos_voices": list_macos_voices() if has_say else [],
            "ffmpeg": has_ffmpeg,
            "offline_stt_ready": bool((whisper_bin and whisper_models) or mlx_py),
            "offline_tts_ready": bool(_kokoro_available() or has_say),
        },
        "cloud_keys": creds,
        "usage": get_voice_usage(),
        "openai_voices": OPENAI_TTS_VOICES,
        "elevenlabs_voices": list(ELEVENLABS_VOICES.keys()),
    }


def _clean_speech_text(text: str, max_chars: int = 1600) -> str:
    """Strip markdown, code blocks, and file paths so spoken replies sound crisp and natural."""
    s = re.sub(r"```[\s\S]*?```", " (code block omitted). ", str(text or ""))
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"[*_#>~|]+", " ", s)
    s = re.sub(r"https?://\S+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > max_chars:
        s = s[:max_chars].rsplit(" ", 1)[0] + "."
    return s


def _multipart_upload(
    url: str,
    headers: dict[str, str],
    fields: dict[str, str],
    file_field: str,
    file_path: Path,
    mime: str = "audio/wav",
    timeout: int = 45,
) -> dict[str, Any]:
    """Minimal stdlib multipart/form-data POST for Whisper/Voxtral transcription APIs."""
    boundary = f"----LKBoundary{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for k, v in fields.items():
        if not v:
            continue
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    file_bytes = file_path.read_bytes()
    chunks.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field}\"; filename=\"{file_path.name}\"\r\n"
        f"Content-Type: {mime}\r\n\r\n".encode("utf-8")
    )
    chunks.append(file_bytes)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(chunks)
    req_hdrs = dict(headers)
    req_hdrs["Content-Type"] = f"multipart/form-data; boundary={boundary}"
    req = urllib.request.Request(url, data=body, headers=req_hdrs, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            return json.loads(raw)
        except Exception:
            return {"text": raw.strip()}


def transcribe_audio(
    audio_path: Path,
    *,
    engine: str = "",
    language: str = "",
    model: str = "",
    custom_url: str = "",
) -> dict[str, Any]:
    """Transcribe an audio file using Local `whisper-cli` (Apple Silicon Metal) or Cloud STT."""
    t0 = time.perf_counter()
    if not audio_path.is_file():
        return {"ok": False, "error": f"Audio file not found: {audio_path}"}

    cfg = get_voice_config()
    eff_eng = (engine or cfg.get("stt_engine") or "auto").lower().strip()
    eff_lang = (language or cfg.get("language") or "").strip()
    eff_model = (model or cfg.get("stt_model") or "").strip()
    eff_url = (custom_url or cfg.get("stt_url") or "").strip()

    whisper_bin = shutil.which("whisper-cli") or shutil.which("whisper-cpp") or ""
    local_models = discover_local_whisper_models()
    mlx_py = discover_mlx_audio_python()

    # Prepare normalized 16 kHz mono PCM WAV and detect silent/muted microphone immediately!
    wav_tmp: Path | None = None
    ready_wav = audio_path
    is_pcm16_wav = False
    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as _wf:
                if _wf.getsampwidth() == 2 and _wf.getframerate() == 16000 and _wf.getnchannels() == 1:
                    is_pcm16_wav = True
        except Exception:
            is_pcm16_wav = False

    if not is_pcm16_wav and shutil.which("ffmpeg"):
        fd, wav_name = tempfile.mkstemp(prefix="lk_stt_", suffix=".wav")
        os.close(fd)
        wav_tmp = Path(wav_name)
        conv = subprocess.run(
            ["ffmpeg", "-y", "-i", str(audio_path), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_tmp)],
            capture_output=True,
            text=True,
            timeout=25,
        )
        if conv.returncode == 0 and wav_tmp.is_file() and wav_tmp.stat().st_size > 44:
            ready_wav = wav_tmp
            is_pcm16_wav = True

    sig_info = analyze_and_normalize_wav(ready_wav) if is_pcm16_wav else {"silent": False, "peak_db": -20.0}
    if sig_info.get("silent"):
        if wav_tmp and wav_tmp.exists():
            wav_tmp.unlink(missing_ok=True)
        return {
            "ok": False,
            "silent": True,
            "peak_db": sig_info.get("peak_db", -96.0),
            "error": f"Microphone recorded silence ({sig_info.get('peak_db', -96.0)} dB). Switch your Microphone in the Mic dropdown (macOS often defaults to a silent virtual mic like BlackHole/iPhone)!",
        }

    if eff_eng == "auto":
        if _GLOBAL_MLX_STT.is_running():
            eff_eng = f"mlx:{_GLOBAL_MLX_STT.preset or 'parakeet-v3'}"
        elif whisper_bin and local_models:
            eff_eng = "whisper_local"
        elif mlx_py:
            eff_eng = "mlx:parakeet-v3"
        elif get_credential("groq"):
            eff_eng = "groq"
        elif get_credential("openai"):
            eff_eng = "openai"
        elif get_credential("mistral"):
            eff_eng = "mistral_voxtral"
        elif get_credential("gemini") or os.environ.get("GEMINI_API_KEY"):
            eff_eng = "gemini"
        elif eff_url:
            eff_eng = "custom"
        else:
            if wav_tmp and wav_tmp.exists():
                wav_tmp.unlink(missing_ok=True)
            return {"ok": False, "error": "No local MLX/whisper-cli model or cloud STT key found. Use Browser Speech or add Gemini/Groq/OpenAI/Mistral key."}

    audio_dur_s = _wav_duration_seconds(ready_wav) if is_pcm16_wav else 3.0

    try:
        # 0. Apple Silicon Hot MLX STT (Parakeet TDT 0.6B v2/v3, MLX Whisper Turbo, Qwen3-ASR, Voxtral Realtime)
        if eff_eng.startswith("mlx:") or eff_eng in MLX_STT_PRESETS or eff_eng in ("parakeet", "mlx_parakeet", "mlx_whisper"):
            preset_k = (
                eff_eng.split(":", 1)[1] if eff_eng.startswith("mlx:")
                else ("parakeet-v3" if eff_eng in ("parakeet", "mlx_parakeet") else ("mlx-whisper-turbo" if eff_eng == "mlx_whisper" else eff_eng))
            )
            res_mlx = _GLOBAL_MLX_STT.transcribe(ready_wav, language=eff_lang, preset_or_repo=preset_k)
            res_mlx["peak_db"] = sig_info.get("peak_db")
            if res_mlx.get("ok"):
                res_mlx["usage"] = _record_voice_usage(f"mlx:{preset_k}", audio_dur_s)
            return res_mlx

        # 1. Local Apple Silicon `whisper-cli` (100% offline, Metal accelerated)
        if eff_eng == "whisper_local":
            if not whisper_bin:
                return {"ok": False, "error": "whisper-cli not installed. Install with: brew install whisper-cpp"}
            if not local_models:
                return {"ok": False, "error": "No ggml-*.bin whisper model found in ~/.cache/whisper or ~/.cache/hyperframes/whisper/models"}
            m_path = next((m["path"] for m in local_models if eff_model and eff_model.lower() in m["name"].lower()), local_models[0]["path"])
            cmd = [whisper_bin, "-m", m_path, "-f", str(ready_wav), "-nt", "-np"]
            if eff_lang and eff_lang != "auto" and ".en" not in Path(m_path).name:
                cmd += ["-l", eff_lang[:2]]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            txt = " ".join(l.strip() for l in (proc.stdout or "").splitlines() if l.strip() and not l.strip().startswith("[BLANK_AUDIO]")).strip()
            el_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if proc.returncode != 0 and not txt:
                return {"ok": False, "error": (proc.stderr or f"whisper-cli failed ({proc.returncode})")[-300:], "engine": "whisper_local"}
            return {
                "ok": True,
                "text": txt,
                "engine": "whisper_local",
                "model": Path(m_path).stem,
                "peak_db": sig_info.get("peak_db"),
                "latency_ms": el_ms,
                "usage": _record_voice_usage("whisper_local", audio_dur_s),
            }

        # 1b. Cloud Google Gemini Audio STT (gemini-2.5-flash inline audio, zero extra deps)
        if eff_eng == "gemini":
            gkey = get_credential("gemini") or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
            if not isinstance(gkey, str) or not gkey.strip():
                return {"ok": False, "error": "No Gemini API key saved in Keys & MCP vault."}
            gmod = eff_model or "gemini-2.5-flash"
            up_file = ready_wav if is_pcm16_wav else audio_path
            mime = "audio/wav" if up_file.suffix.lower() == ".wav" else ("audio/webm" if up_file.suffix.lower() == ".webm" else "audio/mpeg")
            lang_hint = f" Language hint: {eff_lang}." if eff_lang and eff_lang != "auto" else ""
            payload = {
                "contents": [{
                    "parts": [
                        {"text": f"Transcribe this spoken audio accurately with proper punctuation and capitalization. Output ONLY the raw spoken transcript text and nothing else.{lang_hint}"},
                        {"inline_data": {"mime_type": mime, "data": base64.b64encode(up_file.read_bytes()).decode("ascii")}},
                    ]
                }],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 1024},
            }
            req = urllib.request.Request(
                f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(gmod)}:generateContent",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "x-goog-api-key": gkey.strip()},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=45) as resp:
                    gd = json.loads(resp.read().decode("utf-8", errors="replace"))
                cands = gd.get("candidates") or []
                parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
                txt = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict)).strip()
                return {
                    "ok": True,
                    "text": txt,
                    "engine": "gemini",
                    "model": gmod,
                    "peak_db": sig_info.get("peak_db"),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "usage": _record_voice_usage("gemini", audio_dur_s),
                }
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", errors="replace")[:260]
                return {"ok": False, "error": f"gemini STT HTTP {e.code}: {detail}"}
            except Exception as e:
                return {"ok": False, "error": f"gemini STT failed: {e}"}

        # 2. Cloud / Local OpenAI-compatible STT (OpenAI, Groq Whisper, Mistral Voxtral, or custom local Voxtral server)
        endpoint_map = {
            "openai": ("https://api.openai.com/v1/audio/transcriptions", "openai", eff_model or "gpt-4o-mini-transcribe"),
            "groq": ("https://api.groq.com/openai/v1/audio/transcriptions", "groq", eff_model or "whisper-large-v3-turbo"),
            "mistral_voxtral": ("https://api.mistral.ai/v1/audio/transcriptions", "mistral", eff_model or "voxtral-mini-latest"),
            "custom": (eff_url or "http://127.0.0.1:8000/v1/audio/transcriptions", "", eff_model or "voxtral-mini-4b-realtime"),
        }
        if eff_eng in endpoint_map:
            url, cred_name, mod_name = endpoint_map[eff_eng]
            hdrs: dict[str, str] = {}
            if cred_name:
                key = get_credential(cred_name)
                if not isinstance(key, str) or not key.strip():
                    return {"ok": False, "error": f"No {cred_name} API key saved in Keys & MCP vault."}
                hdrs["Authorization"] = f"Bearer {key.strip()}"
            try:
                fields = {"model": mod_name}
                if eff_lang and eff_lang != "auto":
                    fields["language"] = eff_lang[:2]
                up_file = ready_wav if is_pcm16_wav else audio_path
                mime = "audio/wav" if up_file.suffix.lower() == ".wav" else ("audio/webm" if up_file.suffix.lower() == ".webm" else "audio/mpeg")
                res = _multipart_upload(url, hdrs, fields, "file", up_file, mime=mime)
                txt = str(res.get("text") or "").strip()
                return {
                    "ok": True,
                    "text": txt,
                    "engine": eff_eng,
                    "model": mod_name,
                    "peak_db": sig_info.get("peak_db"),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "usage": _record_voice_usage(eff_eng, audio_dur_s),
                }
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", errors="replace")[:260]
                return {"ok": False, "error": f"{eff_eng} STT HTTP {e.code}: {detail}"}
            except Exception as e:
                return {"ok": False, "error": f"{eff_eng} STT failed: {e}"}

        return {"ok": False, "error": f"Unsupported STT engine: {eff_eng}"}
    finally:
        if wav_tmp and wav_tmp.exists():
            try:
                wav_tmp.unlink()
            except Exception:
                pass


_KOKORO_INSTANCE: Any = None


def _discover_kokoro_assets() -> tuple[Path, Path] | None:
    """Locate local Kokoro-82M v1.0 ONNX model + voices bundle (0 GPU VRAM, studio-grade natural human speech)."""
    home = Path.home()
    candidates = [
        (home / ".localcoder" / "models" / "kokoro" / "kokoro-v1.0.onnx", home / ".localcoder" / "models" / "kokoro" / "voices-v1.0.bin"),
        (home / ".localkoder" / "models" / "kokoro" / "kokoro-v1.0.onnx", home / ".localkoder" / "models" / "kokoro" / "voices-v1.0.bin"),
        (home / ".cache" / "hyperframes" / "tts" / "models" / "kokoro-v1.0.onnx", home / ".cache" / "hyperframes" / "tts" / "voices" / "voices-v1.0.bin"),
    ]
    for mp, vp in candidates:
        if mp.is_file() and vp.is_file():
            return mp, vp
    return None


def _kokoro_available() -> bool:
    if _discover_kokoro_assets() is None:
        return False
    try:
        import kokoro_onnx  # noqa: F401
        import soundfile  # noqa: F401
        return True
    except Exception:
        return False


def synthesize_speech(
    text: str,
    out_dir: Path,
    *,
    engine: str = "",
    voice: str = "",
    model: str = "",
    custom_url: str = "",
) -> dict[str, Any]:
    """Synthesize natural spoken audio via local Kokoro-82M ONNX (0 VRAM), macOS `say`, ElevenLabs, OpenAI TTS, or Custom endpoint."""
    global _KOKORO_INSTANCE
    t0 = time.perf_counter()
    clean = _clean_speech_text(text)
    if not clean:
        return {"ok": False, "error": "Nothing speakable in text"}

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = get_voice_config()
    eff_eng = (engine or cfg.get("tts_engine") or "auto").lower().strip()
    eff_voice = (voice or cfg.get("tts_voice") or "af_heart").strip()
    eff_model = (model or cfg.get("tts_model") or "").strip()
    eff_url = (custom_url or cfg.get("tts_url") or "").strip()

    if eff_eng == "auto":
        if _kokoro_available():
            eff_eng = "kokoro"
        elif shutil.which("say"):
            eff_eng = "macos_say"
        elif get_credential("elevenlabs"):
            eff_eng = "elevenlabs"
        elif get_credential("openai"):
            eff_eng = "openai"
        elif eff_url:
            eff_eng = "custom"
        else:
            return {"ok": False, "error": "No TTS engine available. Use Browser TTS or add OpenAI/ElevenLabs key."}

    # 0. Natural 100% Local Neural Voice — Kokoro-82M ONNX (0 Metal GPU VRAM, Apache 2.0, ~1-2s on Apple Silicon!)
    if eff_eng == "kokoro":
        assets = _discover_kokoro_assets()
        if assets is not None:
            try:
                import soundfile as sf  # type: ignore
                from kokoro_onnx import Kokoro  # type: ignore

                if _KOKORO_INSTANCE is None:
                    _KOKORO_INSTANCE = Kokoro(str(assets[0]), str(assets[1]))
                avail_voices = set(_KOKORO_INSTANCE.get_voices())
                v_use = eff_voice if eff_voice in avail_voices else ("af_heart" if "af_heart" in avail_voices else next(iter(avail_voices)))
                samples, sr = _KOKORO_INSTANCE.create(clean, voice=v_use, speed=0.96, lang="en-us")
                uid = uuid.uuid4().hex[:8]
                raw_wav = out_dir / f"lk_kokoro_{uid}_raw.wav"
                wav_p = out_dir / f"lk_kokoro_{uid}.wav"
                sf.write(str(raw_wav), samples, sr, subtype="PCM_16")
                final_p = raw_wav
                if shutil.which("ffmpeg"):
                    c = subprocess.run(
                        ["ffmpeg", "-y", "-v", "error", "-i", str(raw_wav), "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", str(wav_p)],
                        capture_output=True, text=True, timeout=20,
                    )
                    if c.returncode == 0 and wav_p.is_file():
                        raw_wav.unlink(missing_ok=True)
                        final_p = wav_p
                return {
                    "ok": True,
                    "path": str(final_p),
                    "filename": final_p.name,
                    "mime": "audio/wav",
                    "engine": "kokoro-82m",
                    "voice": v_use,
                    "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                }
            except Exception:
                # Fall back cleanly to macOS say if Kokoro fails
                if shutil.which("say"):
                    eff_eng = "macos_say"
                else:
                    raise

    # 1. Instant 0-VRAM Offline macOS `say` fallback
    if eff_eng == "macos_say":
        if not shutil.which("say"):
            return {"ok": False, "error": "macOS `say` command not available on this OS."}
        uid = uuid.uuid4().hex[:8]
        aiff_p = out_dir / f"lk_tts_{uid}.aiff"
        wav_p = out_dir / f"lk_tts_{uid}.wav"
        try:
            cmd = ["say"]
            if eff_voice:
                cmd += ["-v", eff_voice]
            cmd += ["-o", str(aiff_p), clean]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if p.returncode != 0 or not aiff_p.is_file():
                # Retry without explicit voice name if user switched from OpenAI/ElevenLabs voice name
                p = subprocess.run(["say", "-o", str(aiff_p), clean], capture_output=True, text=True, timeout=30)
            if p.returncode != 0 or not aiff_p.is_file():
                return {"ok": False, "error": (p.stderr or "macOS say failed")[:240]}
            final_p = aiff_p
            mime = "audio/aiff"
            if shutil.which("ffmpeg"):
                c = subprocess.run(
                    ["ffmpeg", "-y", "-i", str(aiff_p), "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", str(wav_p)],
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                if c.returncode == 0 and wav_p.is_file():
                    aiff_p.unlink(missing_ok=True)
                    final_p = wav_p
                    mime = "audio/wav"
            return {
                "ok": True,
                "path": str(final_p),
                "filename": final_p.name,
                "mime": mime,
                "engine": "macos_say",
                "voice": eff_voice or "default",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
        except Exception as e:
            return {"ok": False, "error": f"macOS TTS failed: {e}"}

    # 2. ElevenLabs Cloud TTS (`eleven_flash_v2_5` / `eleven_multilingual_v2`)
    if eff_eng == "elevenlabs":
        key = get_credential("elevenlabs")
        if not isinstance(key, str) or not key.strip():
            return {"ok": False, "error": "No ElevenLabs API key saved in Keys & MCP vault."}
        vid = ELEVENLABS_VOICES.get(eff_voice.lower(), eff_voice if len(eff_voice) >= 16 else ELEVENLABS_VOICES["rachel"])
        el_mod = eff_model or "eleven_flash_v2_5"
        mp3_p = out_dir / f"lk_tts_{uuid.uuid4().hex[:8]}.mp3"
        try:
            req = urllib.request.Request(
                f"https://api.elevenlabs.io/v1/text-to-speech/{vid}",
                data=json.dumps({"text": clean, "model_id": el_mod}).encode("utf-8"),
                headers={"xi-api-key": key.strip(), "Content-Type": "application/json", "Accept": "audio/mpeg"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                mp3_p.write_bytes(resp.read())
            return {
                "ok": True,
                "path": str(mp3_p),
                "filename": mp3_p.name,
                "mime": "audio/mpeg",
                "engine": "elevenlabs",
                "voice": eff_voice,
                "model": el_mod,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
        except urllib.error.HTTPError as e:
            return {"ok": False, "error": f"ElevenLabs HTTP {e.code}: {e.read().decode('utf-8', errors='replace')[:220]}"}
        except Exception as e:
            return {"ok": False, "error": f"ElevenLabs TTS failed: {e}"}

    # 3. OpenAI TTS (`gpt-4o-mini-tts` / `tts-1`) OR Custom OpenAI-compatible TTS (Kokoro / Voxtral-4B-TTS / Modal)
    if eff_eng in ("openai", "custom"):
        url = "https://api.openai.com/v1/audio/speech" if eff_eng == "openai" else (eff_url or "http://127.0.0.1:8880/v1/audio/speech")
        hdrs = {"Content-Type": "application/json"}
        if eff_eng == "openai":
            key = get_credential("openai")
            if not isinstance(key, str) or not key.strip():
                return {"ok": False, "error": "No OpenAI API key saved in Keys & MCP vault."}
            hdrs["Authorization"] = f"Bearer {key.strip()}"
        oai_v = eff_voice.lower() if eff_voice.lower() in OPENAI_TTS_VOICES else ("alloy" if eff_eng == "openai" else (eff_voice or "af_heart"))
        oai_m = eff_model or ("gpt-4o-mini-tts" if eff_eng == "openai" else "kokoro")
        mp3_p = out_dir / f"lk_tts_{uuid.uuid4().hex[:8]}.mp3"
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps({"model": oai_m, "voice": oai_v, "input": clean, "response_format": "mp3"}).encode("utf-8"),
                headers=hdrs,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                mp3_p.write_bytes(resp.read())
            return {
                "ok": True,
                "path": str(mp3_p),
                "filename": mp3_p.name,
                "mime": "audio/mpeg",
                "engine": eff_eng,
                "voice": oai_v,
                "model": oai_m,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
        except urllib.error.HTTPError as e:
            return {"ok": False, "error": f"{eff_eng} TTS HTTP {e.code}: {e.read().decode('utf-8', errors='replace')[:220]}"}
        except Exception as e:
            return {"ok": False, "error": f"{eff_eng} TTS failed: {e}"}

    return {"ok": False, "error": f"Unsupported TTS engine: {eff_eng}"}
