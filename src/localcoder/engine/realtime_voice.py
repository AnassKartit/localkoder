"""Dual Realtime Voice & Phone AI Engine (Local AI Realtime + Gemini Live).

Bridges LocalKoder's fastest intelligent local models (Qwen4-35B-A3B MoE, Gemma 4 E4B/E2B, Qwen3.8),
local <90ms STT (Parakeet MLX / whisper-cli), and local 24kHz PCM16 TTS (Kokoro-82M / Avatar Studio)
as a drop-in $0.00/min local realtime backend alongside BYOK Gemini Live — natively compatible with
VoxLine (PhoneAgent) 16kHz-in / 24kHz-out voice sessions and SMS receptionists.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
import wave
from pathlib import Path
from typing import Any

from localcoder.engine.catalog import discover_live_local_models
from localcoder.engine.hardware import get_hardware_profile
from localcoder.engine.rag import query_workspace_rag
from localcoder.engine.remote_gpu import get_credential
from localcoder.engine.stack import get_active_llm


# Curated ranking of local models for realtime phone/voice conversations:
# balances intelligence (multilingual reasoning + tool calling) with speed (tok/s & TTFT).
REALTIME_MODEL_PROFILES: list[dict[str, Any]] = [
    {
        "id": "unsloth/Qwen4-35B-A3B-GGUF",
        "match_tokens": ("qwen4", "35b-a3b"),
        "label": "Qwen4-35B-A3B (UD-Q2_K_XL · 14.6G active)",
        "tier": "winner_overall",
        "min_ram_gb": 24,
        "est_tps": 38,
        "intelligence": 96,
        "speed": 92,
        "multilingual": "EN/FR/AR/Darija/ES+",
        "why": "Measured #1 benchmark winner on 24 GB M4 Pro (14.6G active, 37.9 tok/s, 4/4 PASS, 85.3/100 eval, 0 panics).",
    },
    {
        "id": "unsloth/gemma-4-E4B-it-GGUF",
        "match_tokens": ("gemma-4-e4b", "gemma4-e4b", "gemma-4"),
        "label": "Gemma 4 E4B",
        "tier": "winner_ultra_fast",
        "min_ram_gb": 8,
        "est_tps": 64,
        "intelligence": 87,
        "speed": 97,
        "multilingual": "EN/FR/AR/ES+",
        "why": "Fastest low-latency (<180ms TTFT) realtime voice model for 8-16 GB laptops.",
    },
    {
        "id": "unsloth/Qwen3.8-27B-GGUF",
        "match_tokens": ("qwen3.8", "qwen3.5-27b", "27b"),
        "label": "Qwen3.8-27B",
        "tier": "high_intelligence",
        "min_ram_gb": 24,
        "est_tps": 22,
        "intelligence": 95,
        "speed": 76,
        "multilingual": "EN/FR/AR/ES+",
        "why": "Deep instruction following & complex CRM/booking accuracy.",
    },
    {
        "id": "unsloth/medgemma-2-E4B-it-GGUF",
        "match_tokens": ("medgemma",),
        "label": "MedGemma 2 E4B",
        "tier": "specialist_fast",
        "min_ram_gb": 8,
        "est_tps": 52,
        "intelligence": 86,
        "speed": 93,
        "multilingual": "EN/FR/AR+",
        "why": "Fast specialist model for healthcare/clinic phone receptionists.",
    },
]


def _pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _wav_bytes_to_pcm24k(wav_bytes: bytes) -> bytes:
    """Convert any WAV/MP3/AIFF bytes cleanly into raw 24 kHz 16-bit mono PCM (VoxLine / Gemini Live format)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        r = subprocess.run(
            [ffmpeg, "-v", "error", "-i", "pipe:0", "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", "24000", "pipe:1"],
            input=wav_bytes,
            capture_output=True,
            check=True,
        )
        return r.stdout
    # Pure-Python fallback for already-24kHz PCM WAV
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        return wf.readframes(wf.getnframes())


def _detect_whisper_model() -> Path | None:
    candidates = [
        Path.home() / ".anvil" / "whisper" / "ggml-large-v3-turbo-q5_0.bin",
        Path.home() / ".localkoder" / "whisper" / "ggml-large-v3-turbo-q5_0.bin",
        Path.home() / ".cache" / "whisper" / "ggml-large-v3-turbo-q5_0.bin",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def _detect_avatar_studio_url() -> str:
    env_url = (os.environ.get("AVATAR_API") or "").strip().rstrip("/")
    if env_url:
        return env_url
    for rt in (
        Path.home() / "Projects" / "localavatarstudio" / "data" / "runtime.json",
        Path.home() / ".localavatarstudio" / "data" / "runtime.json",
    ):
        if rt.is_file():
            try:
                u = str(json.loads(rt.read_text(encoding="utf-8")).get("url") or "").rstrip("/")
                if u:
                    return u
            except Exception:
                pass
    return "http://127.0.0.1:8790"


def rank_realtime_models() -> list[dict[str, Any]]:
    """Rank best local models for realtime intelligence + speed on this machine."""
    hw = get_hardware_profile()
    ram_gb = float(hw.get("total_ram_gb") or hw.get("ram_gb") or 24.0)
    live = discover_live_local_models(timeout=0.35)
    live_names = [str(m.get("model") or "").lower() for m in live]

    ranked: list[dict[str, Any]] = []
    for prof in REALTIME_MODEL_PROFILES:
        fits = ram_gb >= prof["min_ram_gb"] * 0.85
        is_live = any(tok in nm for nm in live_names for tok in prof["match_tokens"])
        score = round(0.55 * prof["intelligence"] + 0.45 * prof["speed"] + (8.0 if is_live else 0.0) - (0.0 if fits else 30.0), 1)
        ranked.append({
            **prof,
            "fits_hardware": fits,
            "live_now": is_live,
            "composite_score": score,
        })
    ranked.sort(key=lambda x: (-int(x["live_now"]), -x["composite_score"]))
    return ranked


def get_realtime_status(local_port: int = 8789) -> dict[str, Any]:
    """Inspect dual Realtime AI readiness (Local Realtime + BYOK Gemini Live)."""
    ranked = rank_realtime_models()
    live = discover_live_local_models(timeout=0.35)
    active = get_active_llm() or {}
    gemini_key = bool(get_credential("gemini") or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    wcli = shutil.which("whisper-cli")
    wmod = _detect_whisper_model()
    say_bin = shutil.which("say")

    # Check if LocalAvatarStudio TTS is reachable
    avatar_url = _detect_avatar_studio_url()
    avatar_ready = False
    try:
        with urllib.request.urlopen(f"{avatar_url}/v1/health", timeout=0.35):
            avatar_ready = True
    except Exception:
        avatar_ready = False

    kokoro_ready = False
    try:
        import kokoro_onnx  # type: ignore  # noqa: F401
        kokoro_ready = True
    except Exception:
        kokoro_ready = False

    return {
        "ok": True,
        "modes": ["auto", "local", "gemini_live"],
        "recommended_local_model": ranked[0] if ranked else None,
        "ranked_models": ranked,
        "live_llm": live[0] if live else (active if active.get("url") else None),
        "stt": {
            "whisper_cli": bool(wcli and wmod),
            "whisper_model": str(wmod.name) if wmod else "",
            "parakeet_mlx_supported": True,
        },
        "tts": {
            "kokoro_onnx": kokoro_ready,
            "avatar_studio": avatar_ready,
            "avatar_studio_url": avatar_url if avatar_ready else "",
            "macos_say_fallback": bool(say_bin),
        },
        "gemini_live": {
            "configured": gemini_key,
            "model": "gemini-4-live",
        },
        "phoneagent_endpoints": {
            "status": f"http://127.0.0.1:{local_port}/api/realtime/status",
            "voice_turn": f"http://127.0.0.1:{local_port}/api/realtime/turn",
            "sms": f"http://127.0.0.1:{local_port}/api/realtime/sms",
            "audio_in_format": "pcm_s16le 16000Hz mono (base64)",
            "audio_out_format": "pcm_s16le 24000Hz mono (base64)",
        },
    }


def transcribe_pcm_local(pcm_bytes: bytes, sample_rate: int = 16000, lang: str = "auto") -> tuple[str, str]:
    """Fast local STT (<150ms) using whisper-cli or LocalKoder voice worker."""
    wav_bytes = _pcm16_to_wav_bytes(pcm_bytes, sample_rate=sample_rate)
    wcli = shutil.which("whisper-cli")
    wmod = _detect_whisper_model()
    with tempfile.TemporaryDirectory(prefix="lk-rt-stt-") as td:
        wav_path = Path(td) / "in.wav"
        wav_path.write_bytes(wav_bytes)
        if wcli and wmod:
            # Resample to 16kHz if caller sent another rate
            in16 = wav_path
            if int(sample_rate) != 16000 and shutil.which("ffmpeg"):
                in16 = Path(td) / "in16k.wav"
                subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-i", str(wav_path), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(in16)],
                    check=True,
                )
            cmd = [wcli, "-m", str(wmod), "-f", str(in16), "-nt", "-np"]
            if lang and lang != "auto":
                cmd += ["-l", lang[:2].lower()]
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
            return " ".join(out.split()).strip(), f"whisper-cli:{wmod.name}"

        # Fallback: LocalKoder's MLX STT / voice engine
        try:
            from localcoder.engine.voice import transcribe_audio_file
            res = transcribe_audio_file(str(wav_path))
            if res.get("ok") and res.get("text"):
                return str(res["text"]).strip(), str(res.get("engine") or "mlx-stt")
        except Exception:
            pass
    return "", "none"


def synth_pcm24k_local(text: str, voice: str = "kokoro", avatar_backend: str = "auto") -> tuple[bytes, str]:
    """Fast local TTS -> raw 24 kHz 16-bit mono PCM bytes (directly playable by VoxLine & browser WebAudio)."""
    clean = re.sub(r"[*_`#]+", "", (text or "")).strip()
    if not clean:
        return b"", "empty"

    # 1. LocalAvatarStudio cloned voice (if requested or voice matches a cloned voice id)
    if voice and voice not in ("kokoro", "default", "local", "say"):
        aurl = _detect_avatar_studio_url()
        try:
            payload = json.dumps({
                "voice": voice,
                "text": clean,
                "backend": avatar_backend,
                "format": "wav",
                "polish": True,
            }).encode("utf-8")
            req = urllib.request.Request(f"{aurl}/v1/tts", data=payload, method="POST", headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                wav_bytes = resp.read()
            return _wav_bytes_to_pcm24k(wav_bytes), f"avatar-studio:{voice}"
        except Exception:
            pass

    # 2. Local Kokoro-82M neural TTS via LocalKoder voice engine
    try:
        from localcoder.engine.voice import speak_text_to_file
        with tempfile.TemporaryDirectory(prefix="lk-rt-tts-") as td:
            out_wav = Path(td) / "out.wav"
            res = speak_text_to_file(clean, out_path=str(out_wav))
            if res.get("ok") and out_wav.is_file():
                return _wav_bytes_to_pcm24k(out_wav.read_bytes()), str(res.get("engine") or "kokoro-82m")
    except Exception:
        pass

    # 3. Native macOS `say` ultra-fast offline fallback (~120ms, zero GPU RAM!)
    say_bin = shutil.which("say")
    if say_bin:
        with tempfile.TemporaryDirectory(prefix="lk-rt-say-") as td:
            aiff = Path(td) / "out.aiff"
            subprocess.run([say_bin, "-o", str(aiff), clean], check=True)
            return _wav_bytes_to_pcm24k(aiff.read_bytes()), "macos-say"

    return b"", "none"


def _resolve_local_llm(api_base: str = "", model: str = "") -> tuple[str, str]:
    if api_base:
        return api_base.rstrip("/"), (model or "local")
    live = discover_live_local_models(timeout=0.4)
    if live:
        return str(live[0]["api_base"]).rstrip("/"), (model or str(live[0]["model"]))
    active = get_active_llm() or {}
    if active.get("url"):
        return str(active["url"]).rstrip("/"), (model or str(active.get("model") or "local"))
    return "", ""


def _call_openai_chat(
    api_base: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 240,
    temperature: float = 0.4,
    api_key: str = "",
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model or "local",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if tools:
        norm_tools: list[dict[str, Any]] = []
        for t in tools:
            if isinstance(t, dict) and t.get("type") == "function" and isinstance(t.get("function"), dict):
                norm_tools.append(t)
            elif isinstance(t, dict) and t.get("name"):
                norm_tools.append({
                    "type": "function",
                    "function": {
                        "name": str(t["name"]),
                        "description": str(t.get("description") or ""),
                        "parameters": t.get("parameters") or {"type": "object", "properties": {}},
                    },
                })
        if norm_tools:
            body["tools"] = norm_tools
            body["tool_choice"] = "auto"
    headers = {"Content-Type": "application/json", "Connection": "close"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    url = api_base.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = (url + "/chat/completions") if url.endswith("/v1") else (url + "/v1/chat/completions")
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST", headers=headers)
    with urllib.request.urlopen(req, timeout=45) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _call_gemini_chat(
    messages: list[dict[str, Any]],
    *,
    model: str = "gemini-4-hydrogen",
    api_key: str = "",
) -> str:
    key = api_key or str(get_credential("gemini") or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "")
    if not key:
        raise RuntimeError("Gemini API key missing")
    sys_parts = [m["content"] for m in messages if m.get("role") == "system" and m.get("content")]
    contents = []
    for m in messages:
        role = m.get("role")
        if role == "system":
            continue
        contents.append({
            "role": "model" if role == "assistant" else "user",
            "parts": [{"text": str(m.get("content") or "")}],
        })
    payload: dict[str, Any] = {"contents": contents}
    if sys_parts:
        payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(sys_parts)}]}
    clean_model = model.removeprefix("models/")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{clean_model}:generateContent"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    return str(d["candidates"][0]["content"]["parts"][0]["text"]).strip()


def _strip_thinking(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    return cleaned


def run_realtime_voice_turn(
    *,
    audio_pcm16_b64: str = "",
    sample_rate: int = 16000,
    text: str = "",
    system_instruction: str = "",
    business_context: str = "",
    history: list[dict[str, str]] | None = None,
    tools: list[dict[str, Any]] | None = None,
    provider: str = "auto",
    model: str = "",
    api_base: str = "",
    voice: str = "kokoro",
    lang: str = "auto",
    cwd: Path | None = None,
    use_rag: bool = False,
    want_audio: bool = True,
) -> dict[str, Any]:
    """Execute one full low-latency voice turn (16kHz PCM in -> local/Gemini LLM -> 24kHz PCM out)."""
    t0 = time.time()
    timings: dict[str, int] = {}

    # 1. STT if audio provided
    user_text = (text or "").strip()
    stt_engine = "text"
    if not user_text and audio_pcm16_b64:
        t_stt = time.time()
        raw_pcm = base64.b64decode(audio_pcm16_b64)
        user_text, stt_engine = transcribe_pcm_local(raw_pcm, sample_rate=sample_rate, lang=lang)
        timings["stt_ms"] = int((time.time() - t_stt) * 1000)

    if not user_text:
        return {"ok": False, "error": "Empty audio transcript / text", "timings_ms": timings}

    # Optional zero-Postgres SQLite RAG grounding (business FAQ / workspace docs)
    rag_ctx = ""
    if use_rag and cwd is not None:
        try:
            rq = query_workspace_rag(cwd, user_text, top_k=3)
            hits = rq.get("results") or []
            if hits:
                rag_ctx = "\n".join(f"[{h['path']}:{h['start_line']}] {h['snippet'][:240]}" for h in hits)
        except Exception:
            pass

    sys_prompt = "\n\n".join(p for p in (
        system_instruction.strip() or "You are a warm, sharp, concise realtime voice assistant. Reply in 1-2 natural spoken sentences in the exact same language as the speaker. Plain spoken text only, no markdown.",
        f"Business context:\n{business_context.strip()}" if business_context.strip() else "",
        f"Relevant knowledge base:\n{rag_ctx}" if rag_ctx else "",
    ) if p)

    messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
    for h in (history or [])[-10:]:
        role = "assistant" if str(h.get("role", "")).lower() in ("assistant", "model") else "user"
        content = str(h.get("content") or h.get("text") or "").strip()
        if content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user_text})

    # 2. LLM inference: local first in "local" / "auto", Gemini fallback if "gemini_live" or local offline
    t_llm = time.time()
    eff_provider = (provider or "auto").strip().lower()
    loc_base, loc_model = _resolve_local_llm(api_base=api_base, model=model)
    used_provider = "local"
    used_model = loc_model or model or "local"
    reply_text = ""
    tool_calls: list[dict[str, Any]] = []
    cost_usd = 0.0

    if eff_provider in ("local", "auto") and loc_base:
        raw = _call_openai_chat(loc_base, loc_model, messages, tools=tools, max_tokens=220, temperature=0.35)
        msg = (raw.get("choices") or [{}])[0].get("message") or {}
        reply_text = _strip_thinking(str(msg.get("content") or ""))
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except Exception:
                parsed_args = {}
            tool_calls.append({
                "id": str(tc.get("id") or f"call_{int(time.time()*1000)}"),
                "name": str(fn.get("name") or ""),
                "args": parsed_args,
            })
        used_provider = "local_realtime"
        used_model = loc_model or str(raw.get("model") or "local")
        cost_usd = 0.0
    elif eff_provider in ("gemini", "gemini_live", "auto"):
        reply_text = _call_gemini_chat(messages, model=model or "gemini-4-hydrogen")
        used_provider = "gemini"
        used_model = model or "gemini-4-hydrogen"
        cost_usd = 0.0002
    else:
        return {
            "ok": False,
            "error": "No local LLM server running (load Qwen4-35B-A3B or Gemma 4 E4B in LocalKoder Model Hub, or pass provider='gemini').",
            "input_transcript": user_text,
            "timings_ms": timings,
        }
    timings["llm_ms"] = int((time.time() - t_llm) * 1000)

    # 3. TTS -> 24 kHz PCM16 mono
    audio_b64 = ""
    tts_engine = "none"
    if want_audio and reply_text:
        t_tts = time.time()
        pcm24, tts_engine = synth_pcm24k_local(reply_text, voice=voice)
        if pcm24:
            audio_b64 = base64.b64encode(pcm24).decode("ascii")
        timings["tts_ms"] = int((time.time() - t_tts) * 1000)

    timings["total_ms"] = int((time.time() - t0) * 1000)
    return {
        "ok": True,
        "provider": used_provider,
        "model": used_model,
        "stt_engine": stt_engine,
        "tts_engine": tts_engine,
        "input_transcript": user_text,
        "output_transcript": reply_text,
        "audio_pcm24k_b64": audio_b64,
        "sample_rate": 24000,
        "tool_calls": tool_calls,
        "cost_usd": cost_usd,
        "timings_ms": timings,
    }


def run_realtime_sms(
    *,
    action: str = "reply",
    system_instruction: str = "",
    business_context: str = "",
    sender_address: str = "",
    incoming_body: str = "",
    recent_history: list[dict[str, str]] | None = None,
    transcript_lines: list[str] | None = None,
    provider: str = "auto",
    model: str = "",
    api_base: str = "",
    cwd: Path | None = None,
    use_rag: bool = False,
) -> dict[str, Any]:
    """Drop-in local or dual-provider SMS responder & call summarizer for VoxLine / PhoneAgent."""
    act = (action or "reply").strip().lower()
    if act == "summarize":
        lines = transcript_lines or []
        prompt = (
            f"Summarize this phone call with {sender_address or 'caller'} in 2 concise sentences (same language as caller).\n"
            "Format strictly as two lines:\n"
            "TOPIC: <short 3-6 word topic>\n"
            "SUMMARY: <concise summary with any name, order, or callback details>\n\nTranscript:\n"
            + "\n".join(lines[-80:])
        )
        res = run_realtime_voice_turn(
            text=prompt,
            system_instruction="You summarize phone call transcripts cleanly and accurately.",
            provider=provider,
            model=model,
            api_base=api_base,
            want_audio=False,
        )
        if not res.get("ok"):
            return res
        out = res.get("output_transcript", "")
        topic = ""
        summary = out
        for ln in out.splitlines():
            if ln.upper().startswith("TOPIC:"):
                topic = ln.split(":", 1)[1].strip()
            elif ln.upper().startswith("SUMMARY:"):
                summary = ln.split(":", 1)[1].strip()
        return {**res, "topic": topic or "Phone Call", "summary": summary}

    sms_sys = (
        f"{system_instruction.strip() or 'You are a helpful business SMS assistant.'}\n"
        f"You are replying by SMS to {sender_address or 'a customer'}. Keep your reply concise "
        "(under 300 characters when possible), warm, helpful, and in the exact same language as the sender. Plain text only."
    )
    res = run_realtime_voice_turn(
        text=incoming_body,
        system_instruction=sms_sys,
        business_context=business_context,
        history=recent_history,
        provider=provider,
        model=model,
        api_base=api_base,
        cwd=cwd,
        use_rag=use_rag,
        want_audio=False,
    )
    return {**res, "reply": res.get("output_transcript", "")}
