# Subscription-Based Claude Code CLI Backend (`CLAUDE_BACKEND=cli`)

This guide documents how to run personal, local QMARS / EDM-ARS research workflows against exact Claude 5.5 models (`claude-sonnet-5-5` and `claude-haiku-5-5`) through Anthropic's official non-interactive **Claude Code CLI** (`claude -p`) using your personal Claude subscription, while preserving the paid Anthropic Messages API (`CLAUDE_BACKEND=api`) and the DeepSeek API (`deepseek-flash`) completely unchanged.

---

## 1. Compliance Scope & Safeguard Principles

This backend is designed **exclusively for personal, locally executed research workflows** under Anthropic's official policies ([Legal and compliance](https://code.claude.com/docs/en/legal-and-compliance), [Run Claude Code programmatically](https://code.claude.com/docs/en/headless), and [Use the Claude Agent SDK with your Claude plan](https://support.claude.com/en/articles/15036540-use-the-claude-agent-sdk-with-your-claude-plan)):

- Executes only the **official, unmodified `claude` binary** via `subprocess.Popen(..., shell=False)` and `asyncio.create_subprocess_exec(...)`.
- Uses Anthropic's official browser-based OAuth login (`claude auth login`) and checks login state solely through `claude auth status`.
- **Never** reads, extracts, copies, stores, logs, or forwards OAuth tokens, keychain items, or API keys.
- **Never** accesses undocumented endpoints, imitates Claude Code HTTP traffic, runs an API proxy, exposes a shared service, or rotates accounts.
- **Never** falls back automatically to the paid Anthropic API (`CLAUDE_ALLOW_PAID_FALLBACK=false` is strictly enforced; attempting to set `CLAUDE_ALLOW_PAID_FALLBACK=true` raises `ClaudePolicyError`).

---

## 2. Installing & Authenticating the Official Claude Code CLI

### Step 1: Install Claude Code (`v2.1.284+` required for Sonnet/Haiku 5.5)

Install the official native binary on macOS/Linux:

```bash
curl -fsSL https://claude.ai/install.sh | bash
```

Ensure `~/.local/bin` is on your `PATH` (or set `CLAUDE_CLI_PATH` to the installed binary path) and check the version:

```bash
claude --version
# Expected: 2.1.284 or newer (e.g. 2.1.351 (Claude Code))
```

### Step 2: Sign in with your Claude subscription

Authenticate through Anthropic's official subscription OAuth flow (do **not** pass `--console`, which signs in to Anthropic Console for paid API billing):

```bash
claude auth login
```

Verify subscription status:

```bash
claude auth status
```

Expected JSON fields:

```json
{
  "loggedIn": true,
  "authMethod": "claude.ai",
  "apiProvider": "firstParty",
  "subscriptionType": "max"
}
```

### Step 3: Verify paid Extra Usage is disabled (recommended billing safeguard)

Before running automated workflows, open **<https://claude.ai/settings/usage>** and confirm that **Extra Usage** (pay-as-you-go overage billing beyond your included subscription window) is turned **OFF** unless you explicitly intend to authorize overage charges.

### Step 4: Run the preflight check & optional live smoke test

Verify CLI installation and subscription authentication without sending any model prompt:

```bash
.venv/bin/python scripts/claude_cli_smoke_test.py --preflight-only
```

Once preflight succeeds and you have confirmed Extra Usage is disabled, you can optionally run the 2-call live smoke test (`claude-sonnet-5-5` and `claude-haiku-5-5` only; does **not** launch the research pipeline):

```bash
.venv/bin/python scripts/claude_cli_smoke_test.py --confirm-extra-usage-disabled
```

---

## 3. Switching Between `cli` (Subscription) and `api` (Paid API) Backends

You can switch Claude backends via environment variables (or `.env`) or YAML configuration without changing any research pipeline code. The DeepSeek implementation (`deepseek-flash`) is unaffected in both modes.

### Option A: Environment variables / `.env`

```bash
# Use your Claude subscription via `claude -p` (default concurrency=1, no paid fallback)
export CLAUDE_BACKEND=cli
export CLAUDE_CLI_MAX_CONCURRENCY=1
export CLAUDE_CLI_TIMEOUT=300
export CLAUDE_CLI_MAX_RETRIES=2
export CLAUDE_CLI_CACHE_ENABLED=false
export CLAUDE_ALLOW_PAID_FALLBACK=false

# Switch back to the paid Anthropic Messages API
export CLAUDE_BACKEND=api
export ANTHROPIC_API_KEY="sk-ant-..."
```

> **Automatic Child-Environment Sanitization:** You do **not** need to delete `ANTHROPIC_API_KEY` from your `.env` file when switching `CLAUDE_BACKEND=cli`. `src/claude_cli_backend.py` automatically strips `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_BASE_URL`, `ANTHROPIC_PROFILE`, `CLAUDE_CODE_USE_BEDROCK`, `CLAUDE_CODE_USE_VERTEX`, `CLAUDE_CODE_USE_FOUNDRY`, `CLAUDE_CODE_OAUTH_TOKEN`, `CLAUDE_CODE_SIMPLE`, and `ANTHROPIC_*_MODEL` overrides from every child `claude` subprocess environment without modifying your global `os.environ` or `.env`. If `~/.claude/settings.json` still injects an `apiKeyHelper` or API key, `claude auth status` detects it and aborts safely with `ClaudeConflictingCredentialsError`.

### Option B: YAML profile selection

- **Hybrid DeepSeek Flash + Subscription Claude Haiku/Sonnet 5.5:**
  ```bash
  CLAUDE_BACKEND=cli python -m qmars run \
    --work-dir output/my_study \
    --profile runs/v8_qmars_deepseek_haiku.yaml
  ```
- **All-Claude Subscription Sonnet 5.5 + Haiku 5.5 (`$0.00` API spend):**
  ```bash
  python -m qmars run \
    --work-dir output/my_study \
    --profile runs/v11_qmars_claude_cli_sonnet_haiku.yaml
  ```
- **Paid Anthropic Messages API Profile:**
  ```bash
  CLAUDE_BACKEND=api python -m qmars run \
    --work-dir output/my_study \
    --profile runs/v10_qmars_sonnet_haiku.yaml
  ```

### Option C: Direct Python API (`call_claude` / `call_claude_async`)

```python
from src.claude_cli_backend import call_claude, call_claude_async, call_claude_detailed

# Synchronous text generation (uses CLAUDE_BACKEND from env/config)
summary = call_claude(
    prompt="Analyze the following research abstract.",
    model="claude-sonnet-5-5",
    system_prompt="You are a quantitative methodology reviewer.",
    effort="low",
)

keywords = call_claude(
    prompt="Extract the keywords.",
    model="claude-haiku-5-5",
)

# Detailed call with token counts, actual_model, request_id, and billing metadata
detailed = call_claude_detailed(
    prompt="Summarize key identification assumptions.",
    model="claude-sonnet-5-5",
)
print(detailed.text)
print(detailed.metadata.to_dict())
```

---

## 4. Monitoring Subscription Usage & Reproducibility Logs

### Monitoring your Claude subscription quota

1. **Web dashboard:** Visit **<https://claude.ai/settings/usage>** to view current 5-hour session window utilization, weekly model caps, reset timestamps, and Extra Usage toggle status.
2. **Interactive CLI:** Run `claude` in a terminal and execute `/usage` or `/status` to inspect your active login, subscription tier, and remaining session window.
3. **Quota exhaustion behavior:** If a workflow hits your 5-hour or weekly subscription cap, `ClaudeCLIBackend` raises `ClaudeSubscriptionQuotaError` immediately with **zero retries** and **zero paid fallback**. Completed stage artifacts and `checkpoint.json` / `ClaudeWorkflowCheckpoint` files remain intact so you can resume (`--resume`) after the quota window resets.

### Distinguishing estimated token costs from verified billing

Claude Code's `--output-format json` reports a client-side `total_cost_usd` estimate alongside token counts (`usage` and `modelUsage`). Under a Claude subscription, **this number is NOT money charged to your account**.

Accordingly, all project ledgers explicitly separate actual billed spend from API-equivalent estimates:

- `claude_cli_metadata.jsonl` (and `ClaudeCallMetadata`):
  - `billing_mode`: `"subscription_included"` (for `cli`) vs. `"paid_api"` (for `api`)
  - `billed_cost_usd`: `0.0` on `CLAUDE_BACKEND=cli`
  - `estimated_api_equivalent_cost_usd`: list-price API equivalent computed from measured tokens
  - `cli_reported_cost_estimate_usd`: raw client-side estimate reported by Claude Code
  - Full reproducibility fields: `timestamp`, `backend`, `requested_model`, `actual_model`, `claude_code_version`, `request_id`, `duration_sec`, `input_tokens`, `output_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens`, `cache_status`, `retry_count`, `success`, and `error_category` (never logging prompts or credentials).
- `token_usage.jsonl` & `run_cost.json` (`src/cost.py`):
  - `cost_usd`: `0.0` for subscription CLI calls (preventing false paid-budget aborts in `RunGuard` and `Phase2BudgetTracker`).
  - `subscription_cli_calls` & `estimated_api_equivalent_cost_usd`: aggregated separately for cost-equivalence reporting.

---

## 5. Behavioral Differences & Known Limitations (`cli` vs. `api`)

1. **No statistical output equivalence guarantee:** `claude -p` executes through the Claude Code harness rather than raw Messages API HTTP calls. Even with `--system-prompt`, `--tools ""`, `--disallowedTools "mcp__*"`, `--strict-mcp-config`, `--disable-slash-commands`, `--no-session-persistence`, `--setting-sources user`, and an isolated temporary working directory, outputs should **not** be assumed statistically identical in distribution to direct Messages API calls.
2. **Why `--bare` is intentionally omitted:** Official Claude Code documentation specifies that `--bare` disables OAuth and keychain reads and requires `ANTHROPIC_API_KEY` or `apiKeyHelper`. Isolation is achieved instead via an empty temporary working directory plus `--tools ""`, `--disallowedTools "mcp__*"`, `--strict-mcp-config`, `--disable-slash-commands`, `--no-session-persistence`, and `--setting-sources user`.
3. **Unsupported sampling & token-cap parameters:**
   - `claude -p` does not expose CLI flags for `temperature`, `top_p`, `top_k`, `seed`, `stop_sequences`, or `max_tokens` (note that Claude 5.5 models also reject `temperature` on the Messages API in favor of `--effort`).
   - Direct calls to `call_claude(...)` passing `temperature`, `top_p`, `top_k`, `seed`, `stop_sequences`, or `max_tokens` raise `UnsupportedClaudeParameterError` by default (`unsupported_param_policy="error"`). Legacy pipeline stage adapters that carry fixed stage budget structs run with `unsupported_param_policy="warn"` and record `ignored_parameters` explicitly in `ClaudeCallMetadata`.
4. **Text-only stdin when tools are disabled (no binary image/PDF blocks):**
   - With `--tools ""` enforced for deterministic text generation, `claude -p` accepts UTF-8 text via `stdin` (up to Claude Code's **10 MiB** piped-stdin limit) and cannot ingest base64 `image` or native `application/pdf` content blocks.
   - Passing `image_paths` or binary `pdf_path` (`text_mode=False`) raises `UnsupportedClaudeParameterError`. Use `--text-mode` (`v7_falsifier_check.py --text-mode` or `v7.pdf_falsifier_repair.native_pdf: false`, as configured in `runs/v11_qmars_claude_cli_sonnet_haiku.yaml`) plus QMARS V11's deterministic PyMuPDF figure geometry gate (`audit_pdf_visual_geometry`), or switch explicitly to `CLAUDE_BACKEND=api` for multimodal vision/native-PDF calls.
5. **Conservative process concurrency:** Each CLI request spawns a standalone `claude` process; keep `CLAUDE_CLI_MAX_CONCURRENCY=1` (or `2` at most) to respect personal subscription rate windows and local memory.
