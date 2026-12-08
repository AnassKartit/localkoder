"""Standalone Remote GPU Engine for LK (LocalKoder): Modal (serverless · $30/mo free credits) and RunPod (auto-reaper pods).

Runs LLMs AND Multimodal Media (Image, Video, Voice/TTS/STT, Music) remotely when your laptop
doesn't have enough GPU/RAM. Works 100% independently, while transparently reusing existing
credentials in ~/.localcoder/keys.json, ~/.modal.toml, or environment variables.
All credential files are strictly chmod 0o600 and API keys are never logged.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

from localcoder.engine.stack import load_stack, set_modality_endpoint

KEYS_FILE = Path.home() / ".localcoder" / "keys.json"
ACTIVE_REMOTE_FILE = Path.home() / ".localcoder" / "active_remote.json"
LIMITS_FILE = Path.home() / ".localcoder" / "limits.json"
CUSTOM_CLOUD_MODELS_FILE = Path.home() / ".localcoder" / "custom_models.json"
RUNPOD_GRAPHQL = "https://api.runpod.io/graphql"


def list_custom_cloud_models() -> list[dict[str, Any]]:
    """Return user-added cloud/custom models across LLM, Voice/TTS, STT, Image, and Video."""
    raw = _read_json(CUSTOM_CLOUD_MODELS_FILE)
    items = raw.get("models") if isinstance(raw.get("models"), list) else []
    return [m for m in items if isinstance(m, dict) and m.get("id") and m.get("model")]


def save_custom_cloud_model(
    *,
    name: str = "",
    provider: str = "custom",
    model: str,
    api_base: str,
    modality: str = "llm",
    api_key: str = "",
) -> dict[str, Any]:
    """Save ANY cloud/custom OpenAI-compatible or voice/media model (API keys saved 0600 in KEYS_FILE)."""
    mod = str(modality or "llm").lower().strip()
    if mod not in ("llm", "tts", "stt", "image", "video"):
        mod = "llm"
    prov = re.sub(r"[^a-z0-9_-]", "", str(provider or "custom").lower().strip()) or "custom"
    mid = str(model or "").strip()
    base = str(api_base or "").strip().rstrip("/")
    if not mid or not base:
        return {"ok": False, "error": "Provide both model ID and API base URL."}
    eid = f"{prov}:{mod}:{mid}"
    cred_slot = prov if prov not in ("custom",) else f"custom_{re.sub(r'[^a-z0-9]+', '_', base.lower())[:28]}"
    if api_key and api_key.strip():
        save_credential(cred_slot, api_key.strip())
    items = [m for m in list_custom_cloud_models() if m.get("id") != eid]
    rec = {
        "id": eid,
        "name": (name or f"{prov.title()} · {mid}").strip()[:48],
        "provider": prov,
        "cred_slot": cred_slot,
        "model": mid,
        "api_base": base,
        "modality": mod,
        "has_key": bool(get_credential(cred_slot)),
        "updated_at": round(time.time(), 1),
    }
    items.insert(0, rec)
    _write_json_0600(CUSTOM_CLOUD_MODELS_FILE, {"models": items})
    return {"ok": True, "entry": rec, "models": items}


def delete_custom_cloud_model(entry_id: str) -> dict[str, Any]:
    items = [m for m in list_custom_cloud_models() if m.get("id") != entry_id]
    _write_json_0600(CUSTOM_CLOUD_MODELS_FILE, {"models": items})
    return {"ok": True, "models": items}


def get_spending_limits() -> dict[str, Any]:
    """Return user's default remote GPU safety caps (money limit USD + time limit)."""
    d = _read_json(LIMITS_FILE)
    return {
        "max_usd": float(d.get("max_usd") or 1.0),
        "max_budget": str(d.get("max_budget") or "1h"),
    }


def save_spending_limits(max_usd: float | None = None, max_budget: str | None = None) -> dict[str, Any]:
    """Persist remote GPU spending cap ($) and time cap safely (chmod 0600)."""
    cur = get_spending_limits()
    if max_usd is not None:
        cur["max_usd"] = round(max(0.10, min(500.0, float(max_usd))), 2)
    if max_budget is not None and str(max_budget).strip():
        cur["max_budget"] = str(max_budget).strip()
    _write_json_0600(LIMITS_FILE, cur)
    return cur


def get_media_policy() -> dict[str, Any]:
    """Read saved media routing policy, per-task default models, & optional System-One router from ~/.localcoder/limits.json."""
    raw = _read_json(LIMITS_FILE)
    pol = str(raw.get("media_policy") or "ask").lower()
    if pol not in ("ask", "yolo", "auto_smart", "remote_first", "local_swap"):
        pol = "ask"
    models = raw.get("media_models") if isinstance(raw.get("media_models"), dict) else {}
    safe_swap = bool(raw.get("media_safe_swap", True))
    router = str(raw.get("media_router") or "none").lower()
    if router not in ("none", "laya_mlx", "kev"):
        router = "none"
    router_url = str(raw.get("media_router_url") or "").strip()
    vid_def = str(models.get("video") or "ltx-2.5-22b")
    return {
        "policy": pol,
        "safe_swap": safe_swap,
        "router": router,
        "router_url": router_url,
        "models": {
            "image": str(models.get("image") or "klein-4b"),
            "video": vid_def,
            "video_i2v": str(models.get("video_i2v") or vid_def),
            "video_t2v": str(models.get("video_t2v") or vid_def),
            "music": str(models.get("music") or "sa3-sm-music"),
            "sfx": str(models.get("sfx") or "sa3-sm-sfx"),
        },
    }


def save_media_policy(
    *,
    policy: str | None = None,
    safe_swap: bool | None = None,
    models: dict[str, str] | None = None,
    router: str | None = None,
    router_url: str | None = None,
) -> dict[str, Any]:
    """Persist user's media delegation, per-task defaults, & System-One router cleanly to ~/.localcoder/limits.json."""
    raw = _read_json(LIMITS_FILE)
    cur = get_media_policy()
    if policy is not None and policy.lower() in ("ask", "yolo", "auto_smart", "remote_first", "local_swap"):
        cur["policy"] = policy.lower()
    if safe_swap is not None:
        cur["safe_swap"] = bool(safe_swap)
    if router is not None and router.lower() in ("none", "laya_mlx", "kev"):
        cur["router"] = router.lower()
    if router_url is not None:
        cur["router_url"] = str(router_url).strip()
    if isinstance(models, dict):
        for k, v in models.items():
            if k in ("image", "video", "video_i2v", "video_t2v", "music", "sfx") and str(v).strip():
                cur["models"][k] = str(v).strip()
    raw["media_policy"] = cur["policy"]
    raw["media_safe_swap"] = cur["safe_swap"]
    raw["media_router"] = cur["router"]
    raw["media_router_url"] = cur["router_url"]
    raw["media_models"] = cur["models"]
    _write_json_0600(LIMITS_FILE, raw)
    return cur


def route_media_decision(
    prompt: str,
    task: str,
    options: list[dict[str, Any]],
    *,
    gpu_now_gb: float = 0.0,
    gpu_budget_gb: float = 17.8,
    swap_gb: float = 0.0,
) -> dict[str, Any]:
    """Choose the best model/target via optional System-One router (Laya-MLX or Kev /v1/systemone) or 0-MB GPU heuristic."""
    pol = get_media_policy()
    choices = [str(o.get("id") or "") for o in options if o.get("id") and o.get("available", True)]
    if not choices:
        choices = [str(o.get("id") or "") for o in options if o.get("id")]
    default_id = (pol.get("models") or {}).get(task) or (pol.get("models") or {}).get(task.split("_")[0]) or (choices[0] if choices else "klein-4b")

    router = pol.get("router", "none")
    router_url = pol.get("router_url", "")

    # Optional live System-One Decision Model call (Kev POST /v1/systemone or Laya-MLX POST /decide)
    if router in ("kev", "laya_mlx") and router_url and len(choices) >= 2:
        t0 = time.perf_counter()
        state_desc = (
            f"Task={task}; Prompt={prompt[:240]}; "
            f"GPU_wired={gpu_now_gb:.1f}GB/{gpu_budget_gb:.1f}GB; Swap={swap_gb:.1f}GB; "
            f"Options=" + ", ".join(
                f"{o['id']}(eta={o.get('eta_human') or o.get('eta_s')}s,peak={o.get('peak_gb')}G,avail={o.get('available')})"
                for o in options
            )
        )
        try:
            endpoint = router_url.rstrip("/")
            if router == "kev":
                if not endpoint.endswith("/systemone"):
                    endpoint += "/v1/systemone"
                payload = {
                    "state": state_desc,
                    "questions": [{
                        "id": "model_choice",
                        "question": "Pick the best model ID balancing speed, quality, and GPU memory safety.",
                        "type": "choice",
                        "choices": choices,
                    }],
                }
            else:
                if not endpoint.endswith("/decide") and not endpoint.endswith("/classify"):
                    endpoint += "/decide"
                payload = {
                    "state": state_desc,
                    "question": "Pick the best model ID balancing speed, quality, and GPU memory safety.",
                    "choices": choices,
                }
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=2.5) as resp:
                rd = json.loads(resp.read().decode("utf-8", errors="replace"))
            picked = ""
            if isinstance(rd, dict):
                ans = rd.get("answers") or rd.get("results") or rd
                if isinstance(ans, dict):
                    picked = str(ans.get("model_choice") or ans.get("choice") or ans.get("answer") or "")
                elif isinstance(ans, list) and ans and isinstance(ans[0], dict):
                    picked = str(ans[0].get("answer") or ans[0].get("choice") or "")
            if picked in choices:
                return {
                    "model": picked,
                    "engine": router,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "reason": f"{router} decision model selected {picked}",
                }
        except Exception:
            pass

    # Built-in Zero-RAM GPU/Quant/Prompt Heuristic Router (0 MB VRAM, <0.1 ms)
    rem_opt = next((o for o in options if o.get("id") == "remote" and o.get("available")), None)
    loc_opt = next((o for o in options if o.get("id") == default_id), options[0] if options else {"id": default_id, "peak_gb": 10.0})
    free_gpu = max(0.0, gpu_budget_gb - gpu_now_gb)
    p_low = (prompt or "").lower()

    if pol["policy"] == "remote_first" and rem_opt:
        return {"model": "remote", "engine": "policy_remote_first", "latency_ms": 0.1, "reason": "Remote-first policy"}
    if rem_opt and (swap_gb >= 1.8 or (float(loc_opt.get("peak_gb") or 0) > gpu_budget_gb)):
        return {"model": "remote", "engine": "gpu_guard_heuristic", "latency_ms": 0.1, "reason": f"GPU/swap guard (swap {swap_gb:.1f}G, free {free_gpu:.1f}G) -> remote overflow"}
    # For image tasks in auto_smart mode, pick klein-9b only when user asks for typography/high detail AND GPU has clean headroom
    if task in ("image", "edit_image") and pol["policy"] == "auto_smart":
        wants_hq = any(w in p_low for w in ("typography", "poster text", "ultra detail", "4k", "klein 9b", "klein-9b", "high detail"))
        k9 = next((o for o in options if o.get("id") == "klein-9b" and o.get("available")), None)
        if wants_hq and k9 and swap_gb < 1.0 and gpu_budget_gb >= 16.5:
            return {"model": "klein-9b", "engine": "heuristic_quality", "latency_ms": 0.1, "reason": "High-detail/typography prompt with clean GPU -> klein-9b"}
    return {"model": default_id, "engine": "default_policy", "latency_ms": 0.1, "reason": f"Per-task default for {task}"}


def compute_remote_guard(
    budget: str | int | float = "1h",
    max_usd: float | None = None,
    price_hr: float = 0.0,
) -> dict[str, Any]:
    """Combine time cap and dollar spending cap into a single hard auto-kill deadline (seconds)."""
    time_s = parse_budget_seconds(budget)
    eff_s = time_s
    capped_by = "time"
    cap_usd = float(max_usd) if max_usd is not None and float(max_usd) > 0 else None
    est_rate = float(price_hr) if price_hr and price_hr > 0 else 0.0
    if cap_usd is not None and est_rate > 0:
        money_s = max(300, int((cap_usd / est_rate) * 3600))
        if money_s < eff_s:
            eff_s = money_s
            capped_by = "money"
    est_max_cost = round((eff_s / 3600.0) * est_rate, 3) if est_rate > 0 else 0.0
    mins = max(1, int(round(eff_s / 60.0)))
    if est_rate > 0:
        summary = f"Hard auto-kill in {mins}m · est max ${est_max_cost:.2f} (capped by {capped_by})"
    else:
        summary = f"Hard auto-kill in {mins}m · money cap ${cap_usd:.2f}" if cap_usd else f"Hard auto-kill in {mins}m"
    return {
        "time_cap_s": time_s,
        "max_usd": cap_usd,
        "price_hr": est_rate,
        "effective_s": eff_s,
        "effective_min": mins,
        "est_max_cost_usd": est_max_cost,
        "capped_by": capped_by,
        "summary": summary,
    }


def _read_json(p: Path) -> dict[str, Any]:
    if not p.is_file():
        return {}
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _write_json_0600(p: Path, data: dict[str, Any]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(p)


def parse_budget_seconds(budget: str | int | float = "1h") -> int:
    """Parse duration strings like '30m', '1h', '2.5h', '90m', or raw seconds."""
    if isinstance(budget, (int, float)):
        return max(300, int(budget))
    s = (budget or "1h").strip().lower()
    m = re.match(r"^([\d.]+)\s*([smh]?)$", s)
    if not m:
        return 3600
    val = float(m.group(1))
    unit = m.group(2) or "h"
    mult = {"s": 1, "m": 60, "h": 3600}[unit]
    return max(300, min(8 * 3600, int(val * mult)))


def save_credential(provider: str, value: str | dict[str, str]) -> Path:
    """Save a provider API key/token in ~/.localcoder/keys.json with strict 0o600 permissions."""
    keys = _read_json(KEYS_FILE)
    keys[provider.lower()] = value
    _write_json_0600(KEYS_FILE, keys)
    return KEYS_FILE


def get_credential(provider: str) -> Any:
    """Resolve provider key from env -> ~/.localcoder/keys.json -> ~/.localfit/ -> ~/.modal.toml."""
    p = provider.lower()
    env_map = {
        "runpod": "RUNPOD_API_KEY",
        "modal": "MODAL_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "mistral": "MISTRAL_API_KEY",
        "groq": "GROQ_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
        "xai": "XAI_API_KEY",
        "fireworks": "FIREWORKS_API_KEY",
        "together": "TOGETHER_API_KEY",
        "elevenlabs": "ELEVENLABS_API_KEY",
        "deepgram": "DEEPGRAM_API_KEY",
        "fal": "FAL_KEY",
        "hf": "HF_TOKEN",
    }
    if p in env_map and os.environ.get(env_map[p]):
        return os.environ[env_map[p]]

    lc_keys = _read_json(KEYS_FILE)
    if lc_keys.get(p):
        return lc_keys[p]

    # Reuse existing localfit credentials transparently if present
    lf_dir = Path.home() / ".localfit"
    if p == "runpod":
        for cand in (lf_dir / "runpod_key", lf_dir / "config.json"):
            if cand.is_file():
                txt = cand.read_text(encoding="utf-8", errors="replace").strip()
                if cand.suffix == ".json":
                    try:
                        v = json.loads(txt).get("runpod_api_key")
                        if v:
                            return v
                    except Exception:
                        pass
                elif txt:
                    return txt
    elif p == "modal":
        for cand in (lf_dir / "modal_key", Path.home() / ".modal.toml"):
            if cand.is_file() and cand.name == "modal_key":
                txt = cand.read_text(encoding="utf-8", errors="replace").strip()
                if txt:
                    return txt
    return None


# ── RunPod Cloud GPU (with hard auto-reaper deadline!) ──

def _runpod_gql(query: str, api_key: str, variables: dict[str, Any] | None = None, timeout: float = 15.0) -> dict[str, Any]:
    body = json.dumps({"query": query, "variables": variables or {}}).encode("utf-8")
    req = urllib.request.Request(
        f"{RUNPOD_GRAPHQL}?api_key={api_key}",
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "localkoder/0.5"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", errors="replace"))


def runpod_fetch_gpus(api_key: str | None = None) -> list[dict[str, Any]]:
    """Fetch live RunPod GPU types, VRAM, and community/secure $/hr prices."""
    key = api_key or get_credential("runpod")
    if not key:
        return []
    q = """
    query {
      gpuTypes {
        id displayName memoryInGb communityPrice securePrice
        lowestPrice(input: {gpuCount: 1}) { uninterruptablePrice minimumBidPrice }
      }
    }
    """
    try:
        resp = _runpod_gql(q, key)
        gpus = []
        for g in (resp.get("data") or {}).get("gpuTypes") or []:
            vram = int(g.get("memoryInGb") or 0)
            price = float(g.get("communityPrice") or g.get("securePrice") or 0.0)
            if vram >= 16 and price > 0:
                gpus.append({
                    "id": g["id"],
                    "name": g.get("displayName") or g["id"],
                    "vram_gb": vram,
                    "price_hr": round(price, 3),
                })
        gpus.sort(key=lambda x: (x["price_hr"], -x["vram_gb"]))
        return gpus
    except Exception:
        return []


def runpod_list_pods(api_key: str | None = None) -> list[dict[str, Any]]:
    key = api_key or get_credential("runpod")
    if not key:
        return []
    q = """
    query {
      myself {
        pods { id name desiredStatus costPerHr runtime { uptimeInSeconds } machine { gpuDisplayName } }
      }
    }
    """
    try:
        resp = _runpod_gql(q, key)
        return ((resp.get("data") or {}).get("myself") or {}).get("pods") or []
    except Exception:
        return []


def runpod_stop_pod(pod_id: str, api_key: str | None = None) -> dict[str, Any]:
    """Terminate a RunPod pod cleanly so billing stops immediately."""
    key = api_key or get_credential("runpod")
    if not key:
        return {"ok": False, "error": "RUNPOD_API_KEY not configured"}
    q = 'mutation($id: String!) { podTerminate(input: { podId: $id }) }'
    try:
        _runpod_gql(q, key, {"id": pod_id})
        st = _read_json(ACTIVE_REMOTE_FILE)
        pods = [p for p in (st.get("runpod_pods") or []) if p.get("pod_id") != pod_id]
        st["runpod_pods"] = pods
        _write_json_0600(ACTIVE_REMOTE_FILE, st)
        return {"ok": True, "pod_id": pod_id, "status": "terminated"}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def runpod_launch(
    repo_id: str,
    quant: str = "UD-Q4_K_XL",
    ctx: int = 32768,
    budget: str = "1h",
    max_usd: float | None = None,
    gpu_id: str | None = None,
    min_vram_gb: int = 24,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Boot a guarded llama-server pod on RunPod with BOTH time-bound and dollar-spending auto-reaper limits."""
    key = get_credential("runpod")
    if not key and not dry_run:
        return {
            "ok": False,
            "error": "RunPod API key missing. Set RUNPOD_API_KEY or run `lk remote login runpod <key>`.",
        }
    chosen_gpu = gpu_id or "NVIDIA RTX A5000"
    price_hr = 0.28 if min_vram_gb <= 24 else 0.79
    if not gpu_id and key:
        gpus = [g for g in runpod_fetch_gpus(key) if g["vram_gb"] >= min_vram_gb]
        if gpus:
            chosen_gpu = gpus[0]["id"]
            price_hr = gpus[0]["price_hr"]
    eff_max_usd = max_usd if max_usd is not None else get_spending_limits()["max_usd"]
    guard = compute_remote_guard(budget=budget, max_usd=eff_max_usd, price_hr=price_hr)
    max_s = guard["effective_s"]

    alias = repo_id.split("/")[-1].replace("-GGUF", "").lower()
    # Self-terminating watchdog inside the pod guarantees zero runaway billing even if laptop sleeps!
    startup_cmd = (
        f"bash -lc '(sleep {max_s} && curl -s -X POST "
        f"\"https://api.runpod.io/graphql?api_key=$RUNPOD_API_KEY\" "
        f"-H \"Content-Type: application/json\" "
        f"-d \"{{\\\"query\\\":\\\"mutation{{podTerminate(input:{{podId:\\\\\\\"$RUNPOD_POD_ID\\\\\\\"}})}}\\\"}}\") & "
        f"llama-server -hf {repo_id}:{quant} --host 0.0.0.0 --port 8000 -ngl 99 -c {ctx} -fa on --jinja --alias {alias}'"
    )
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "provider": "runpod",
            "gpu_id": chosen_gpu,
            "est_price_hr": price_hr,
            "max_runtime_s": max_s,
            "max_usd": eff_max_usd,
            "guard": guard,
            "alias": alias,
            "startup_cmd": startup_cmd,
        }

    q = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) { id desiredStatus imageName machine { gpuDisplayName } }
    }
    """
    variables = {
        "input": {
            "cloudType": "COMMUNITY",
            "gpuCount": 1,
            "volumeInGb": 40,
            "containerDiskInGb": 40,
            "gpuTypeId": chosen_gpu,
            "name": f"lk-{alias[:18]}",
            "imageName": "ghcr.io/ggml-org/llama.cpp:server-cuda",
            "ports": "8000/http",
            "dockerArgs": startup_cmd,
            "env": [
                {"key": "RUNPOD_API_KEY", "value": key},
                {"key": "LOCALCODER_DEADLINE_TS", "value": str(int(time.time()) + max_s)},
            ],
        }
    }
    try:
        resp = _runpod_gql(q, key, variables)
        pod = (resp.get("data") or {}).get("podFindAndDeployOnDemand")
        if not pod or not pod.get("id"):
            return {"ok": False, "error": f"RunPod deploy failed: {resp.get('errors') or resp}"}
        pod_id = pod["id"]
        api_base = f"https://{pod_id}-8000.proxy.runpod.net/v1"
        st = _read_json(ACTIVE_REMOTE_FILE)
        pods = list(st.get("runpod_pods") or [])
        pods.append({
            "pod_id": pod_id,
            "api_base": api_base,
            "model": alias,
            "gpu": chosen_gpu,
            "price_hr": price_hr,
            "started_at": time.time(),
            "deadline_at": time.time() + max_s,
        })
        st["runpod_pods"] = pods
        _write_json_0600(ACTIVE_REMOTE_FILE, st)
        set_modality_endpoint("llm", "runpod", api_base, model=alias, ctx=ctx, extra={"pod_id": pod_id, "deadline_at": time.time() + max_s})
        return {
            "ok": True,
            "provider": "runpod",
            "pod_id": pod_id,
            "api_base": api_base,
            "model": alias,
            "gpu": chosen_gpu,
            "price_hr": price_hr,
            "deadline_s": max_s,
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


# ── Modal Serverless GPU ($30/mo free credits · per-second billing, zero idle cost) ──

def modal_connect(endpoint_url: str, model: str = "qwen4-35b-a3b", ctx: int = 32768, modality: str = "llm") -> dict[str, Any]:
    """Connect LK directly to a Modal, RunPod, or custom OpenAI-compatible or media endpoint and save to stack.json."""
    url = endpoint_url.rstrip("/")
    mod = (modality or "llm").lower()
    if mod == "voice":
        mod = "audio"
    if mod == "llm" and not url.endswith("/v1"):
        url += "/v1"
    entry = set_modality_endpoint(mod, "modal" if "modal.run" in url else ("runpod" if "runpod.net" in url else "remote"), url, model=model, ctx=ctx)
    return {"ok": True, "provider": entry["backend"], "modality": mod, "api_base": url, "model": model, "entry": entry}


def _pick_modal_gpu(min_vram_gb: int = 24) -> tuple[str, float]:
    """Pick the cheapest Modal serverless GPU that comfortably fits the requested VRAM (returns (gpu_spec, est_usd_hr))."""
    if min_vram_gb <= 14:
        return "T4", 0.59
    if min_vram_gb <= 22:
        return "L4", 0.80
    if min_vram_gb <= 44:
        return "L40S", 1.95
    if min_vram_gb <= 76:
        return "A100-80GB", 2.50
    return "H100", 3.95


def build_modal_llm_app_code(
    repo_id: str,
    quant: str = "UD-Q4_K_XL",
    *,
    ctx: int = 32768,
    min_vram_gb: int = 24,
    gpu: str = "",
    scaledown_window: int = 180,
) -> str:
    """Generate a Modal 1.x serverless OpenAI-compatible llama-server app with persistent HF Volume & scale-to-zero."""
    chosen_gpu = gpu or _pick_modal_gpu(min_vram_gb)[0]
    slug = re.sub(r"[^a-z0-9-]+", "-", repo_id.split("/")[-1].lower()).strip("-")[:36] or "llm"
    hf_spec = f"{repo_id}:{quant}" if quant else repo_id
    return f'''"""◆ LK · LocalKoder Serverless Modal GPU LLM Worker — {hf_spec} ({chosen_gpu})
Deploy (persistent zero-idle URL):  modal deploy {f"lk_modal_llm_{slug}.py"}
Ephemeral dev serve:                modal serve {f"lk_modal_llm_{slug}.py"}
One-shot test prompt:               modal run {f"lk_modal_llm_{slug}.py"} --prompt "Hello!"
"""
import subprocess
import modal

APP_NAME = "lk-llm-{slug}"
HF_SPEC = {hf_spec!r}
CTX = {int(ctx)}
GPU = {chosen_gpu!r}

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name("lk-hf-cache", create_if_missing=True)

image = (
    modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:server-cuda", add_python="3.12")
    .env({{"HF_HOME": "/root/.cache/huggingface", "HF_HUB_ENABLE_HF_TRANSFER": "1"}})
)


@app.function(
    image=image,
    gpu=GPU,
    volumes={{"/root/.cache/huggingface": hf_cache}},
    scaledown_window={int(scaledown_window)},
    timeout=1800,
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=8000, startup_timeout=600)
def serve():
    cmd = [
        "llama-server",
        "-hf", HF_SPEC,
        "--host", "0.0.0.0",
        "--port", "8000",
        "-ngl", "99",
        "-c", str(CTX),
        "-fa", "on",
        "--jinja",
    ]
    subprocess.Popen(cmd)


@app.local_entrypoint()
def main(prompt: str = "Say hello and confirm your model name in one sentence."):
    import json, urllib.request

    url = serve.get_web_url()
    print(f"LK Modal LLM endpoint: {{url}}/v1")
    req = urllib.request.Request(
        f"{{url}}/v1/chat/completions",
        data=json.dumps({{
            "model": HF_SPEC,
            "messages": [{{"role": "user", "content": prompt}}],
            "max_tokens": 256,
        }}).encode("utf-8"),
        headers={{"Content-Type": "application/json"}},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read().decode("utf-8"))
    print(data["choices"][0]["message"]["content"])
'''


def modal_deploy_llm(
    repo_id: str,
    quant: str = "UD-Q4_K_XL",
    *,
    ctx: int = 32768,
    min_vram_gb: int = 24,
    gpu: str = "",
    scaledown_window: int = 180,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Generate & deploy a serverless zero-idle-cost Modal GPU OpenAI `/v1` LLM server via `modal deploy`."""
    chosen_gpu, est_hr = (gpu, 1.95) if gpu else _pick_modal_gpu(min_vram_gb)
    code = build_modal_llm_app_code(
        repo_id,
        quant=quant,
        ctx=ctx,
        min_vram_gb=min_vram_gb,
        gpu=chosen_gpu,
        scaledown_window=scaledown_window,
    )
    out_dir = Path.home() / ".localkoder" / "remote_templates"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9-]+", "-", repo_id.split("/")[-1].lower()).strip("-")[:36] or "llm"
    app_path = out_dir / f"lk_modal_llm_{slug}.py"
    app_path.write_text(code, encoding="utf-8")

    modal_bin = shutil.which("modal")
    deploy_cmd = f"modal deploy {app_path}"
    serve_cmd = f"modal serve {app_path}"
    run_cmd = f"modal run {app_path}"
    model_label = f"{repo_id}:{quant}" if quant else repo_id

    if dry_run or not modal_bin:
        return {
            "ok": True if dry_run else False,
            "dry_run": dry_run,
            "provider": "modal",
            "modality": "llm",
            "model": model_label,
            "gpu": chosen_gpu,
            "est_price_hr": est_hr,
            "scaledown_window_s": scaledown_window,
            "app_path": str(app_path),
            "code_preview": code,
            "deploy_cmd": deploy_cmd,
            "serve_cmd": serve_cmd,
            "run_cmd": run_cmd,
            "has_modal_cli": bool(modal_bin),
            "error": None if dry_run else f"Modal CLI not found (`pip install modal && modal token new`). Script saved at {app_path}",
        }

    try:
        p = subprocess.run([modal_bin, "deploy", str(app_path)], capture_output=True, text=True, timeout=240)
    except Exception as e:
        return {"ok": False, "provider": "modal", "app_path": str(app_path), "code_preview": code, "deploy_cmd": deploy_cmd, "error": str(e)}

    combined = (p.stdout or "") + "\n" + (p.stderr or "")
    m = re.search(r"https://[a-zA-Z0-9._-]+\.modal\.run", combined)
    if p.returncode != 0 or not m:
        return {
            "ok": False,
            "provider": "modal",
            "gpu": chosen_gpu,
            "app_path": str(app_path),
            "code_preview": code,
            "deploy_cmd": deploy_cmd,
            "serve_cmd": serve_cmd,
            "run_cmd": run_cmd,
            "error": combined.strip()[-400:] or "modal deploy failed (run `modal token new` if not authenticated)",
        }

    base_url = m.group(0).rstrip("/")
    api_base = base_url + "/v1"
    entry = set_modality_endpoint("llm", "modal", api_base, model=model_label, ctx=ctx)
    return {
        "ok": True,
        "provider": "modal",
        "modality": "llm",
        "model": model_label,
        "gpu": chosen_gpu,
        "est_price_hr": est_hr,
        "endpoint": base_url,
        "api_base": api_base,
        "app_path": str(app_path),
        "deploy_cmd": deploy_cmd,
        "serve_cmd": serve_cmd,
        "run_cmd": run_cmd,
        "entry": entry,
    }


# ── Remote GPU Multimodal Media Engine (Image / Video / Voice / Music) ──
# Lets users without a strong local GPU run flagship Image, Video, TTS/Voice, and Music models
# on Modal Serverless ($30/mo free credits · zero idle cost) or RunPod On-Demand (auto-reaper caps).

REMOTE_MEDIA_PRESETS: dict[str, dict[str, Any]] = {
    # Image generation & editing
    "flux2-klein-4b": {
        "modality": "image",
        "name": "FLUX.2-Klein 4B",
        "repo_id": "black-forest-labs/FLUX.2-klein-4B",
        "min_vram_gb": 12,
        "recommended_provider": "modal",
        "modal_gpu": "L4",
        "notes": "Fast photorealistic image gen · Modal L4 ($30/mo free credits) or RunPod",
    },
    "z-image-turbo": {
        "modality": "image",
        "name": "Z-Image-Turbo",
        "repo_id": "Tongyi-MAI/Z-Image-Turbo",
        "min_vram_gb": 12,
        "recommended_provider": "modal",
        "modal_gpu": "T4",
        "notes": "Ultra-fast 4-8 step text-to-image · runs on Modal T4 (scale-to-zero)",
    },
    "flux1-dev": {
        "modality": "image",
        "name": "FLUX.1-dev BF16",
        "repo_id": "black-forest-labs/FLUX.1-dev",
        "min_vram_gb": 24,
        "recommended_provider": "runpod",
        "modal_gpu": "L40S",
        "notes": "Full precision artistic & photoreal images · RunPod 24G+ or Modal L40S",
    },
    "minimax-h3-image": {
        "modality": "image",
        "name": "MiniMax-H3 Image",
        "repo_id": "unsloth/MiniMax-H3-Image-GGUF",
        "min_vram_gb": 16,
        "recommended_provider": "modal",
        "modal_gpu": "L4",
        "notes": "MiniMax-H3 high-detail image model · Modal L4 or RunPod 24GB",
    },
    "qwen-image-edit": {
        "modality": "image",
        "name": "Qwen-Image-Edit",
        "repo_id": "Qwen/Qwen-Image-Edit",
        "min_vram_gb": 16,
        "recommended_provider": "modal",
        "modal_gpu": "L4",
        "notes": "Instruction-based image editing · Modal L4 / RunPod",
    },
    # Video generation
    "wan2.2-ti2v-5b": {
        "modality": "video",
        "name": "Wan 2.2 TI2V 5B",
        "repo_id": "Wan-AI/Wan2.2-TI2V-5B",
        "min_vram_gb": 16,
        "recommended_provider": "modal",
        "modal_gpu": "L4",
        "notes": "720p text/image-to-video · Modal L4 or RunPod",
    },
    "minimax-h3-video": {
        "modality": "video",
        "name": "MiniMax-H3 Video",
        "repo_id": "unsloth/MiniMax-H3-GGUF",
        "min_vram_gb": 16,
        "recommended_provider": "modal",
        "modal_gpu": "L4",
        "notes": "Pruned MiniMax-H3 video generator · Modal L4 or RunPod",
    },
    "ltx-2-distilled": {
        "modality": "video",
        "name": "LTX-2 Audio+Video",
        "repo_id": "Lightricks/LTX-2",
        "min_vram_gb": 24,
        "recommended_provider": "modal",
        "modal_gpu": "A10G",
        "notes": "Synchronized audio+video generation · Modal A10G or RunPod",
    },
    "ltx-2.3-22b": {
        "modality": "video",
        "name": "LTX-2.3 22B Studio",
        "repo_id": "Lightricks/LTX-2.3",
        "min_vram_gb": 40,
        "recommended_provider": "runpod",
        "modal_gpu": "A100",
        "notes": "Studio 22B cinema audio-video · RunPod L40S/A100 or Modal A100",
    },
    "wan2.2-14b-i2v": {
        "modality": "video",
        "name": "Wan 2.2 14B Cinema",
        "repo_id": "Wan-AI/Wan2.2-I2V-A14B",
        "min_vram_gb": 40,
        "recommended_provider": "runpod",
        "modal_gpu": "A100",
        "notes": "14B cinematic video generation · RunPod L40S 48GB or Modal A100",
    },
    # Voice (TTS / Clone / STT) & Music
    "kokoro-82m": {
        "modality": "audio",
        "name": "Kokoro 82M TTS",
        "repo_id": "hexgrad/Kokoro-82M",
        "min_vram_gb": 4,
        "recommended_provider": "modal",
        "modal_gpu": "T4",
        "notes": "Instant studio TTS (EN/FR/JP/ZH) · Modal T4 (scale-to-zero)",
    },
    "qwen3-tts": {
        "modality": "audio",
        "name": "Qwen3-TTS 1.7B Voice Clone",
        "repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "min_vram_gb": 8,
        "recommended_provider": "modal",
        "modal_gpu": "T4",
        "notes": "Multilingual expressive TTS + voice cloning · Modal T4 / RunPod",
    },
    "chatterbox-tts": {
        "modality": "audio",
        "name": "Chatterbox Expressive Voice",
        "repo_id": "ResembleAI/chatterbox",
        "min_vram_gb": 8,
        "recommended_provider": "modal",
        "modal_gpu": "T4",
        "notes": "Emotion-controlled voice synthesis · Modal T4 / RunPod",
    },
    "whisper-v3-turbo": {
        "modality": "audio",
        "name": "Whisper v3 Turbo STT",
        "repo_id": "openai/whisper-large-v3-turbo",
        "min_vram_gb": 6,
        "recommended_provider": "modal",
        "modal_gpu": "T4",
        "notes": "Fast multilingual speech-to-text (EN/FR/AR) · Modal T4 / RunPod",
    },
    "ace-step-music": {
        "modality": "audio",
        "name": "ACE-Step 3.5B Music",
        "repo_id": "ACE-Step/ACE-Step-v1-3.5B",
        "min_vram_gb": 12,
        "recommended_provider": "modal",
        "modal_gpu": "L4",
        "notes": "Full local/remote soundtrack & vocal songs · Modal L4 / RunPod",
    },
}


def list_remote_media_presets(modality: str = "all") -> list[dict[str, Any]]:
    want = (modality or "all").lower().strip()
    if want == "voice":
        want = "audio"
    out = []
    for alias, cfg in REMOTE_MEDIA_PRESETS.items():
        if want not in ("all", "media") and cfg["modality"] != want:
            continue
        out.append({"alias": alias, **cfg})
    return out


def resolve_remote_media_preset(model_or_alias: str, modality: str = "image") -> dict[str, Any]:
    key = (model_or_alias or "").strip().lower()
    if key in REMOTE_MEDIA_PRESETS:
        return {"alias": key, **REMOTE_MEDIA_PRESETS[key]}
    for alias, cfg in REMOTE_MEDIA_PRESETS.items():
        if key and (key in alias or key in cfg["repo_id"].lower() or key in cfg["name"].lower()):
            return {"alias": alias, **cfg}
    mod = "audio" if (modality or "").lower() in ("voice", "audio", "music", "sfx") else (modality or "image").lower()
    if "/" in (model_or_alias or ""):
        return {
            "alias": model_or_alias.split("/")[-1].lower()[:24],
            "modality": mod,
            "name": model_or_alias.split("/")[-1],
            "repo_id": model_or_alias,
            "min_vram_gb": 24 if mod == "video" else (16 if mod == "image" else 8),
            "recommended_provider": "modal",
            "modal_gpu": "L4" if mod != "audio" else "T4",
            "notes": f"Custom HuggingFace {mod} model",
        }
    defaults = {"image": "flux2-klein-4b", "video": "wan2.2-ti2v-5b", "audio": "kokoro-82m"}
    dk = defaults.get(mod, "flux2-klein-4b")
    return {"alias": dk, **REMOTE_MEDIA_PRESETS[dk]}


def _build_remote_media_worker_py(preset: dict[str, Any]) -> str:
    """Self-contained FastAPI remote worker implementing LK's /health + /v1/media/generate contract."""
    mod = preset["modality"]
    repo = preset["repo_id"]
    alias = preset["alias"]
    return f'''"""LK Remote Media Worker — {preset["name"]} ({mod})"""
import base64, io, os, time, tempfile
from fastapi import FastAPI
from pydantic import BaseModel
import torch

app = FastAPI(title="LK Remote Media Worker — {alias}")
MODEL_ID = os.environ.get("LK_MEDIA_MODEL", "{repo}")
MODALITY = "{mod}"
_PIPE = None

def _get_pipe():
    global _PIPE
    if _PIPE is not None:
        return _PIPE
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    if MODALITY == "image":
        from diffusers import AutoPipelineForText2Image
        _PIPE = AutoPipelineForText2Image.from_pretrained(MODEL_ID, torch_dtype=dtype)
        _PIPE.enable_model_cpu_offload()
    elif MODALITY == "video":
        from diffusers import DiffusionPipeline
        _PIPE = DiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=dtype)
        _PIPE.enable_model_cpu_offload()
    else:
        from transformers import pipeline as hf_pipe
        task = "automatic-speech-recognition" if "whisper" in MODEL_ID.lower() else "text-to-audio"
        _PIPE = hf_pipe(task, model=MODEL_ID, device=0 if torch.cuda.is_available() else -1)
    return _PIPE

class GenReq(BaseModel):
    prompt: str = ""
    modality: str = MODALITY
    width: int = 1024
    height: int = 1024
    steps: int = 8
    duration_s: float = 5.0
    voice: str = "af_heart"
    init_image_b64: str = ""

@app.get("/health")
def health():
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {{"ok": True, "modality": MODALITY, "model": MODEL_ID, "alias": "{alias}", "gpu": gpu}}

@app.post("/v1/media/generate")
def generate(req: GenReq):
    t0 = time.time()
    pipe = _get_pipe()
    if MODALITY == "image":
        img = pipe(prompt=req.prompt, width=req.width, height=req.height, num_inference_steps=req.steps).images[0]
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return {{"ok": True, "mime": "image/png", "ext": ".png", "model": MODEL_ID, "elapsed_s": round(time.time() - t0, 2), "b64": base64.b64encode(buf.getvalue()).decode()}}
    if MODALITY == "video":
        from diffusers.utils import export_to_video
        frames = pipe(prompt=req.prompt, num_frames=max(16, int(req.duration_s * 16)), num_inference_steps=max(12, req.steps)).frames[0]
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
            export_to_video(frames, tf.name, fps=16)
            raw = open(tf.name, "rb").read()
        return {{"ok": True, "mime": "video/mp4", "ext": ".mp4", "model": MODEL_ID, "elapsed_s": round(time.time() - t0, 2), "b64": base64.b64encode(raw).decode()}}
    # Voice / Audio / Music
    import scipy.io.wavfile as wavfile, numpy as np
    out = pipe(req.prompt)
    audio = out["audio"] if isinstance(out, dict) else out
    sr = int(out.get("sampling_rate", 24000)) if isinstance(out, dict) else 24000
    arr = np.asarray(audio, dtype=np.float32).squeeze()
    pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    wavfile.write(buf, sr, pcm)
    return {{"ok": True, "mime": "audio/wav", "ext": ".wav", "model": MODEL_ID, "elapsed_s": round(time.time() - t0, 2), "b64": base64.b64encode(buf.getvalue()).decode()}}
'''


def build_modal_media_app_code(preset: dict[str, Any]) -> str:
    """Generate a ready-to-deploy Modal Serverless GPU app (zero idle billing) for Image, Video, or Voice."""
    mod = preset["modality"]
    repo = preset["repo_id"]
    alias = re.sub(r"[^a-z0-9-]+", "-", preset["alias"]).strip("-")
    gpu = preset.get("modal_gpu", "L4")
    worker_py = _build_remote_media_worker_py(preset).replace('"""', "'''")
    pip_pkgs = (
        '"fastapi", "uvicorn", "torch", "diffusers", "transformers", "accelerate", "safetensors", "pillow", "imageio[ffmpeg]", "scipy", "sentencepiece"'
        if mod in ("image", "video")
        else '"fastapi", "uvicorn", "torch", "transformers", "accelerate", "scipy", "soundfile", "numpy"'
    )
    return f'''"""Deploy with: modal deploy lk_modal_{alias}.py
Then connect in LK: lk remote modal <printed-url> --modality {mod} --model {alias}
"""
import modal

app = modal.App("lk-media-{alias}")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install({pip_pkgs})
)

@app.function(gpu="{gpu}", image=image, scaledown_window=60, timeout=600)
@modal.asgi_app()
def lk_worker():
    import os
    os.environ["LK_MEDIA_MODEL"] = "{repo}"
    ns = {{}}
    exec({worker_py!r}, ns)
    return ns["app"]
'''


def runpod_launch_media(
    model_or_alias: str,
    modality: str = "image",
    budget: str = "1h",
    max_usd: float | None = None,
    gpu_id: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Boot an auto-reaper RunPod GPU pod serving Image, Video, or Voice/Music with time + money spending limits."""
    preset = resolve_remote_media_preset(model_or_alias, modality=modality)
    key = get_credential("runpod")
    chosen_gpu = gpu_id or ("NVIDIA L40S" if preset["min_vram_gb"] >= 32 else "NVIDIA RTX A5000")
    price_hr = 0.79 if preset["min_vram_gb"] >= 32 else 0.28
    if not gpu_id and key:
        gpus = [g for g in runpod_fetch_gpus(key) if g["vram_gb"] >= int(preset["min_vram_gb"])]
        if gpus:
            chosen_gpu = gpus[0]["id"]
            price_hr = gpus[0]["price_hr"]
    eff_max_usd = max_usd if max_usd is not None else get_spending_limits()["max_usd"]
    guard = compute_remote_guard(budget=budget, max_usd=eff_max_usd, price_hr=price_hr)
    max_s = guard["effective_s"]

    worker_b64 = base64.b64encode(_build_remote_media_worker_py(preset).encode("utf-8")).decode("ascii")
    deps = (
        "fastapi uvicorn diffusers transformers accelerate safetensors pillow imageio[ffmpeg] scipy sentencepiece"
        if preset["modality"] in ("image", "video")
        else "fastapi uvicorn transformers accelerate scipy soundfile numpy"
    )
    startup_cmd = (
        f"bash -lc '(sleep {max_s} && curl -s -X POST "
        f"\"https://api.runpod.io/graphql?api_key=$RUNPOD_API_KEY\" "
        f"-H \"Content-Type: application/json\" "
        f"-d \"{{\\\"query\\\":\\\"mutation{{podTerminate(input:{{podId:\\\\\\\"$RUNPOD_POD_ID\\\\\\\"}})}}\\\"}}\") & "
        f"pip install -q {deps} && "
        f"echo {worker_b64} | base64 -d > /tmp/lk_worker.py && "
        f"uvicorn lk_worker:app --app-dir /tmp --host 0.0.0.0 --port 8000'"
    )
    if dry_run or not key:
        return {
            "ok": True if dry_run else False,
            "dry_run": dry_run,
            "provider": "runpod",
            "modality": preset["modality"],
            "preset": preset,
            "gpu_id": chosen_gpu,
            "est_price_hr": price_hr,
            "max_runtime_s": max_s,
            "max_usd": eff_max_usd,
            "guard": guard,
            "startup_cmd": startup_cmd,
            "error": None if dry_run else "RunPod API key missing. Paste RUNPOD_API_KEY in Keys/MCP or run `lk remote login runpod <key>`.",
        }

    q = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) { id desiredStatus imageName machine { gpuDisplayName } }
    }
    """
    variables = {
        "input": {
            "cloudType": "COMMUNITY",
            "gpuCount": 1,
            "volumeInGb": 50,
            "containerDiskInGb": 40,
            "gpuTypeId": chosen_gpu,
            "name": f"lk-{preset['modality']}-{preset['alias'][:14]}",
            "imageName": "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
            "ports": "8000/http",
            "dockerArgs": startup_cmd,
            "env": [
                {"key": "RUNPOD_API_KEY", "value": key},
                {"key": "LK_MEDIA_MODEL", "value": preset["repo_id"]},
                {"key": "LOCALCODER_DEADLINE_TS", "value": str(int(time.time()) + max_s)},
            ],
        }
    }
    try:
        resp = _runpod_gql(q, key, variables)
        pod = (resp.get("data") or {}).get("podFindAndDeployOnDemand")
        if not pod or not pod.get("id"):
            return {"ok": False, "error": f"RunPod deploy failed: {resp.get('errors') or resp}"}
        pod_id = pod["id"]
        endpoint = f"https://{pod_id}-8000.proxy.runpod.net"
        st = _read_json(ACTIVE_REMOTE_FILE)
        pods = list(st.get("runpod_pods") or [])
        pods.append({
            "pod_id": pod_id,
            "modality": preset["modality"],
            "api_base": endpoint,
            "model": preset["alias"],
            "gpu": chosen_gpu,
            "price_hr": price_hr,
            "started_at": time.time(),
            "deadline_at": time.time() + max_s,
        })
        st["runpod_pods"] = pods
        _write_json_0600(ACTIVE_REMOTE_FILE, st)
        set_modality_endpoint(preset["modality"], "runpod", endpoint, model=preset["alias"], extra={"pod_id": pod_id, "deadline_at": time.time() + max_s})
        return {
            "ok": True,
            "provider": "runpod",
            "modality": preset["modality"],
            "pod_id": pod_id,
            "endpoint": endpoint,
            "model": preset["alias"],
            "gpu": chosen_gpu,
            "price_hr": price_hr,
            "deadline_s": max_s,
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


def modal_deploy_media(
    model_or_alias: str,
    modality: str = "image",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Generate (and optionally deploy via `modal deploy`) a serverless zero-idle-cost Modal GPU worker for Image, Video, or Voice."""
    preset = resolve_remote_media_preset(model_or_alias, modality=modality)
    code = build_modal_media_app_code(preset)
    out_dir = Path.home() / ".localkoder" / "remote_templates"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9-]+", "-", preset["alias"]).strip("-")
    app_path = out_dir / f"lk_modal_{slug}.py"
    app_path.write_text(code, encoding="utf-8")

    modal_bin = shutil.which("modal")
    if dry_run or not modal_bin:
        return {
            "ok": True if dry_run else False,
            "dry_run": dry_run,
            "provider": "modal",
            "modality": preset["modality"],
            "preset": preset,
            "app_path": str(app_path),
            "code_preview": code,
            "deploy_cmd": f"modal deploy {app_path}",
            "has_modal_cli": bool(modal_bin),
            "error": None if dry_run else f"Modal CLI not found (`pip install modal && modal token new`). Generated ready-to-deploy script at {app_path}!",
        }

    p = subprocess.run([modal_bin, "deploy", str(app_path)], capture_output=True, text=True, timeout=180)
    combined = (p.stdout or "") + "\n" + (p.stderr or "")
    m = re.search(r"https://[a-zA-Z0-9._-]+\.modal\.run", combined)
    if p.returncode != 0 or not m:
        return {"ok": False, "app_path": str(app_path), "code_preview": code, "error": combined.strip()[-400:] or "modal deploy failed"}
    url = m.group(0).rstrip("/")
    entry = set_modality_endpoint(preset["modality"], "modal", url, model=preset["alias"])
    return {
        "ok": True,
        "provider": "modal",
        "modality": preset["modality"],
        "endpoint": url,
        "app_path": str(app_path),
        "entry": entry,
    }


def remote_generate_media(
    modality: str,
    prompt: str,
    cwd: Path,
    *,
    out_rel: str = "",
    endpoint_override: str = "",
    init_image_path: Path | None = None,
    width: int = 1024,
    height: int = 1024,
    duration_s: float = 5.0,
    voice: str = "af_heart",
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Call a connected Remote GPU media worker (Modal / RunPod / OpenAI-compatible) and save the artifact locally."""
    mod_norm = "audio" if (modality or "").lower() in ("voice", "tts", "audio", "music", "sfx") else (modality or "image").lower()
    stack = load_stack()
    slot = stack.get(mod_norm) if isinstance(stack.get(mod_norm), dict) else {}
    endpoint = (endpoint_override or slot.get("url") or "").rstrip("/")
    provider = slot.get("backend") or "remote"
    model = slot.get("model") or mod_norm

    if not endpoint:
        return {
            "ok": False,
            "needs_remote_setup": True,
            "modality": mod_norm,
            "error": (
                f"No remote {mod_norm} GPU endpoint connected yet. "
                f"Launch one with `lk remote {mod_norm} <preset> --provider modal|runpod` or click 'Deploy Remote GPU' in the Studio drawer."
            ),
        }

    payload: dict[str, Any] = {
        "prompt": prompt,
        "modality": mod_norm,
        "width": width,
        "height": height,
        "duration_s": duration_s,
        "voice": voice,
    }
    if init_image_path and init_image_path.is_file():
        payload["init_image_b64"] = base64.b64encode(init_image_path.read_bytes()).decode("ascii")

    target_url = endpoint if endpoint.endswith("/generate") or endpoint.endswith("/generations") or endpoint.endswith("/speech") else f"{endpoint}/v1/media/generate"
    headers = {"Content-Type": "application/json", "User-Agent": "localkoder/0.6"}
    if provider == "lk_server":
        from localcoder.engine.remote_host import get_remote_host_headers
        headers.update(get_remote_host_headers())
    req = urllib.request.Request(target_url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            raw = resp.read()
    except Exception as e:
        return {"ok": False, "provider": provider, "endpoint": target_url, "error": f"Remote {provider} GPU call failed: {e}"}

    ext_map = {"image": ".png", "video": ".mp4", "audio": ".wav"}
    ext = ext_map.get(mod_norm, ".bin")
    media_bytes = raw
    meta: dict[str, Any] = {"provider": provider, "endpoint": endpoint, "model": model, "modality": mod_norm}

    if "application/json" in ctype or raw[:1] == b"{":
        try:
            data = json.loads(raw.decode("utf-8", errors="replace"))
        except Exception as e:
            return {"ok": False, "error": f"Invalid JSON from remote worker: {e}"}
        if data.get("error"):
            return {"ok": False, "error": str(data["error"])}
        b64_val = data.get("b64") or (data.get("data")[0].get("b64_json") if isinstance(data.get("data"), list) and data["data"] else "")
        if not b64_val:
            return {"ok": False, "error": "Remote worker returned JSON without media payload (b64 / b64_json)"}
        media_bytes = base64.b64decode(b64_val)
        if data.get("ext"):
            ext = str(data["ext"])
        elif "jpeg" in str(data.get("mime", "")):
            ext = ".jpg"
        elif "mp3" in str(data.get("mime", "")):
            ext = ".mp3"
        meta["elapsed_s"] = data.get("elapsed_s")
        meta["model"] = data.get("model") or model
    elif "image/jpeg" in ctype:
        ext = ".jpg"
    elif "video/mp4" in ctype:
        ext = ".mp4"
    elif "audio/mpeg" in ctype:
        ext = ".mp3"

    rel = out_rel.strip() if out_rel else f"media/remote_{mod_norm}_{int(time.time())}{ext}"
    out_path = (cwd / rel).resolve()
    if cwd.resolve() not in out_path.parents and out_path != cwd.resolve():
        return {"ok": False, "error": "Output path must stay inside workspace"}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(media_bytes)
    return {
        "ok": True,
        "artifact": str(out_path.relative_to(cwd.resolve())),
        "bytes": len(media_bytes),
        **meta,
    }


def get_remote_status() -> dict[str, Any]:
    """Summarize configured remote providers, active RunPod pods, and connected modality endpoints."""
    st = _read_json(ACTIVE_REMOTE_FILE)
    stack = load_stack()
    return {
        "credentials": {
            "runpod": bool(get_credential("runpod")),
            "modal": bool(get_credential("modal")),
            "openrouter": bool(get_credential("openrouter")),
            "openai": bool(get_credential("openai")),
            "anthropic": bool(get_credential("anthropic")),
            "gemini": bool(get_credential("gemini")),
            "mistral": bool(get_credential("mistral")),
            "groq": bool(get_credential("groq")),
            "deepseek": bool(get_credential("deepseek")),
            "xai": bool(get_credential("xai")),
            "elevenlabs": bool(get_credential("elevenlabs")),
            "deepgram": bool(get_credential("deepgram")),
            "fireworks": bool(get_credential("fireworks")),
            "together": bool(get_credential("together")),
        },
        "custom_models": list_custom_cloud_models(),
        "active_runpod_pods": st.get("runpod_pods") or [],
        "limits": get_spending_limits(),
        "stack": {k: stack.get(k) for k in ("llm", "image", "video", "audio") if stack.get(k)},
        "media_presets": list_remote_media_presets("all"),
    }


def stop_all_remote() -> list[dict[str, Any]]:
    """Terminate all active LK RunPod pods cleanly."""
    st = _read_json(ACTIVE_REMOTE_FILE)
    results = []
    for pod in list(st.get("runpod_pods") or []):
        pid = pod.get("pod_id")
        if pid:
            results.append(runpod_stop_pod(pid))
    return results
