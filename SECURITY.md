# Security Policy

## Local-First & Zero-Telemetry Architecture

LocalKoder (`lk`) is designed from the ground up to run **100% locally with zero telemetry**:

- **No phone-home analytics**: LocalKoder never collects usage telemetry, prompts, file contents, or hardware fingerprints.
- **Zero-Trust Outbound Egress (`~/.localkoder/egress.json`)**: Stored with `chmod 0600`. Supports an **Air-Gapped Offline Mode** (`air_gapped_offline: true`) that blocks all outbound external domains and enforces explicit human approval gates before sensitive actions (`social_post`, `voice_clone`, `paid_cloud_gpu`, `git_push`).
- **Strict Secret Storage (`chmod 0600`)**: Optional API credentials (Hugging Face, Modal, RunPod, WordPress App Passwords, and `lk serve` 256-bit `lk_sk_...` keys) are stored strictly outside the repository under `~/.localcoder/` (`0600`), never echoed in logs, prompts, or tool results.
- **Ultra-Secure Home Server & Client (`lk serve` ↔ `lk connect`)**:
  - **Zero-File-Access Default (`--mode compute`)**: Exposes *only* `/v1/models`, `/v1/chat/completions`, sanitized `/v1/server/status`, and opt-in `/v1/media/generate` + `/v1/audio/*`. All file, shell, UI, and `localkoder-agent` routes return `403 Forbidden`.
  - **Header-Only Scoped 256-bit Keys**: Verified in constant time via `Authorization: Bearer` (never `?token=` in compute URLs), with optional `--ttl` expiry and instant `lk serve revoke`.
  - **Anti-Abuse & Audit**: Per-IP brute-force lockout (`5` bad attempts → `15m` HTTP `429`, Cloudflare `CF-Connecting-IP` aware), per-IP RPM cap, `16 MiB` request body cap, GPU concurrency semaphore, strict security headers, and `chmod 0600` JSONL audit log (`~/.localcoder/server_audit.jsonl`).
- **Process & Workspace Isolation**:
  - Shell commands run inside hardened macOS Seatbelt workspace sandboxing denying writes outside the workspace and denying reads on `~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.kube`, `~/Library/Keychains`, browser profiles, `~/.localcoder/keys.json`, `~/.localcoder/server_key.json`, and `~/.modal.toml` (plus `~/Desktop`, `~/Documents`, `~/Downloads` and `(deny network*)` in offline/managed mode).
  - Explicit `--managed` remote servers refuse broad directories (`~`, `/`, `/etc`) and default to `sandbox:offline` to block prompt-injection exfiltration.
  - Remote mobile tunnels (`lk web --tunnel`) enforce cryptographic pairing tokens + `HttpOnly`, `SameSite=Lax` session cookies.
  - Self-improvement diagnostics honor a persistent **Codebase Lock** (`codebase_locked: true` by default) and never auto-mutate `main`.
  - Git-Worktree Coding Swarms isolate parallel workers in separate branches with dry-run `git merge-tree` conflict checks before any merge.
  - SEP-1865 MCP Apps execute inside sandboxed iframes (`sandbox="allow-scripts"`) bridged via strict JSON-RPC 2.0 `postMessage`.

## Reporting a Vulnerability

If you discover a security vulnerability, please do **not** open a public issue with exploit details. Instead, report it privately via GitHub Security Advisories on the repository so we can verify and patch it promptly.
