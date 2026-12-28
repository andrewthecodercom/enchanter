# Enchanter

A focused AI agent harness. Single Rust binary, any OpenAI-compatible provider, zero runtime dependencies.

Reads your SOUL, loads your memory, finds your skills, talks to your model. Nothing more.

**[Full documentation →](https://andrewthecoder.com/projects/enchanter)** · **[Changelog](CHANGELOG.md)** · **Latest release: [v0.9.4](https://github.com/andrewthecodercom/enchanter/releases/tag/v0.9.4)**

## Setup

First run takes care of itself. Just launch it:

```bash
enchanter
```

It creates `~/.enchanter/` with everything you need:

- `SOUL.md` — your agent's personality
- `config.yaml` — model, provider, API key
- `memories/` — persistent memory files
- `knowledge/` — structured key-value facts (kstore.json)
- `skills/` — drop in SKILL.md files
- `sessions/` — conversation history (JSONL)

Then configure a provider in `config.yaml`. A few examples:

```yaml
# Ollama (local, no API key needed)
model:
  default: qwen3
  base_url: http://localhost:11434/v1/chat/completions

# OpenAI
model:
  default: gpt-4.1-mini
  api_key: sk-...

# OpenRouter
model:
  default: anthropic/claude-sonnet-4
  base_url: https://openrouter.ai/api/v1/chat/completions
  api_key: sk-or-...
```

You can also use environment variables instead of the config file:

```bash
export ENCHANTER_MODEL=gpt-4.1-mini
export ENCHANTER_API_KEY=sk-...
export ENCHANTER_BASE_URL=https://api.openai.com/v1/chat/completions
```

Or point the whole data directory elsewhere:

```bash
export ENCHANTER_HOME=/path/to/your/config
```

### Named providers

Define multiple providers in `config.yaml` and switch between them mid-session:

```yaml
providers:
  ollama:
    model: qwen3
    base_url: http://localhost:11434/v1/chat/completions
  openrouter:
    model: anthropic/claude-sonnet-4
    base_url: https://openrouter.ai/api/v1/chat/completions
    api_key: sk-or-...
```

Then in the REPL:

```
/model ollama       # Switches model, base_url, and api_key
/model openrouter   # Full provider switch
/model gpt-4.1      # Bare model ID keeps current provider
```

## Install

From source (Linux/macOS):

```bash
git clone https://github.com/andrewthecodercom/enchanter.git
cd enchanter
make install
```

This builds a release binary and installs it to `~/.local/bin/enchanter`.

From source (Windows):

```bash
git clone https://github.com/andrewthecodercom/enchanter.git
cd enchanter
cargo build --release
```

The binary will be at `target\release\enchanter.exe`. Copy it anywhere on your `PATH`.

### Prebuilt binaries

Drop-in binaries for Linux (x86_64, arm64), macOS (x86_64, arm64), and Windows
(x86_64, arm64) are attached to every [GitHub Release](https://github.com/andrewthecodercom/enchanter/releases).
Download the one for your platform, put it on your `PATH`, and run:

```bash
enchanter
```

> **Note:** the arm64 (Apple Silicon / Windows ARM / Linux ARM64) binaries
> are experimental. They are cross-compiled in CI and smoke-tested only on
> x86_64. If you hit a problem on Apple Silicon or ARM, please open an issue.

## Running

```bash
# Interactive session
enchanter

# Launch the web UI (browser opens automatically)
enchanter serve

# Ask one question and exit
enchanter -p "Explain Rust ownership in one paragraph"

# Use a different model for this session
enchanter -m qwen3

# Override the system prompt
enchanter -s "You are a pirate. Always respond in pirate speech."

# Disable streaming (wait for the full reply)
enchanter --no-stream -p "Summarize this"

# Disable all tools (built-in + MCP)
enchanter --no-tools -p "What is 2+2?"

# Record a session to a JSONL file (see Recording and replay below)
enchanter --record session.jsonl -p "Explain Rust ownership"
```

### Inside the REPL

| Command            | What it does                                       |
|--------------------|-----------------------------------------------------|
| `/help`            | Show available commands                             |
| `/clear`           | Reset conversation history                           |
| `/ctx`             | Show context token usage and budget                   |
| `/soul`            | Show SOUL.md content                                |
| `/memory`          | Show loaded memory                                   |
| `/skills`          | List discovered skills                               |
| `/tools`           | List all available tools                             |
| `/model <name>`    | Switch model or named provider                       |
| `/retry`           | Re-send the last user message                         |
| `/undo`            | Remove last exchange from history                     |
| `/config`           | Show resolved configuration (includes context usage)  |
| `/cost`            | Show estimated token cost for the session             |
| `/sessions`        | List session history                                  |
| `/exit`, `/quit`, `/bye` | Quit (also Ctrl+D for clean exit)             |

To inspect the system prompt or its per-layer token budget, use the CLI:
`enchanter prompt` and `enchanter prompt --budget`.

## Prompt inspection

Enchanter builds the system prompt in layers (SOUL → CONTEXT → SKILLS → INSTRUCTIONS → KNOWLEDGE → VOLATILE → SESSION). You can inspect exactly what the model receives:

```bash
# Show the full assembled system prompt
enchanter prompt

# Show a token/character budget breakdown per layer
enchanter prompt --budget
```

The budget view shows approximate token counts per layer (using a chars÷4 heuristic), visual bar charts, and threshold warnings when a layer exceeds ~4,000 estimated tokens.

## Recording and replay

`--record <file>` writes a JSONL audit recording. In one-shot `-p` mode it
records a versioned event stream with sequence numbers and timestamps:
config snapshot, prompt-layer hashes, and user/assistant messages.

```bash
# Record a one-shot session
enchanter --record session.jsonl -p "Explain Rust ownership"

# Inspect a recording
enchanter replay session.jsonl
```

`enchanter replay` is a viewer: it prints the recorded events and does not
re-execute the model or tools.

Redaction is best-effort (common key/token formats); API keys and auth tokens
should not be assumed to be reliably removed. Full interactive-session
recording and deterministic replay are not yet implemented.

## Platform support

| Platform | REPL & inline | Daemon mode |
|----------|:---:|:---:|
| Linux    | ✅ | ✅ |
| macOS    | ✅ | ✅ |
| Windows  | ✅ | ❌ |

Daemon mode requires Unix domain sockets, which aren't available on Windows. On Windows, Enchanter always runs in inline mode — no `--no-daemon` flag or `daemon` subcommand is needed or available.

## Daemon mode

> **Unix only** — daemon mode requires Unix domain sockets and is available on Linux and macOS. On Windows, Enchanter always runs in inline mode.

Enchanter can run as a background daemon that keeps MCP servers warm. This
eliminates the 3–15 second cold start on every invocation (most of which is
spawning MCP server processes).

```bash
# Start the daemon
enchanter daemon start

# Check status
enchanter daemon status

# Stop
enchanter daemon stop
```

The daemon listens on `~/.enchanter/sock` and writes its PID to
`~/.enchanter/daemon.pid`. It auto-shuts down after 10 minutes of inactivity
(configurable with `--idle-timeout`).

**Auto-start and routing:** daemon mode is used for one-shot `-p` prompts.
When you run `enchanter -p "question"` and the daemon isn't running, Enchanter
starts it automatically, waits for it to become ready, then sends the request
through it. Bare `enchanter` (interactive REPL), `--resume`, and `--record`
sessions always run inline even if a daemon is running. Use `--no-daemon` to
skip the daemon entirely:

```bash
enchanter --no-daemon -p "quick question"
```

**Fallback and errors:** if connecting or sending the request fails before the
request is written, Enchanter falls back to inline mode. Once the request has
been sent, errors (including provider errors) exit non-zero instead of
re-running the prompt through the daemon or inline. One Chat turn runs at a
time; concurrent Chat requests receive a busy error while Ping/Status remain
responsive. Daemon connections have read/write timeouts so a stalled client or
server fails instead of hanging the CLI.

The daemon streams responses as JSONL events over the Unix socket, so content
and tool events arrive as they happen. SIGHUP performs a graceful
restart/shutdown (cleanup + exit 0); start the daemon again to pick up changed
config. The daemon keeps one reusable agent session: each stateless `-p`
request resets the prompt window, while the session JSONL accumulates those
requests and may receive an exit summary on shutdown when `summarize_on_exit`
is enabled.

## Web UI

Enchanter ships an optional browser interface served by the same binary. No
separate app or deployment — just run:

```bash
enchanter serve
```

It binds `127.0.0.1` on port `3005` by default and opens your browser.
Features include streaming chat (SSE), a live tool-call panel, session
resume, model switching, and token/context usage display.

```bash
# Custom port / host / no browser
enchanter serve --port 8080 --host 127.0.0.1 --no-browser
```

On a shared machine, require a bearer token on every `/api/*` route:

```bash
enchanter serve --token "$(openssl rand -hex 32)"
# or in config.yaml:
# web:
#   auth_token: "…"
```

The web UI also renders Approve/Reject cards when
`security.require_tool_approval` is enabled (see below).

## Info subcommands

```bash
enchanter soul          # Show current SOUL.md
enchanter memory        # Show loaded memory
enchanter skills        # List discovered skills
enchanter config        # Show resolved configuration
enchanter prompt        # Show assembled system prompt
enchanter prompt --budget  # Show token/character budget per layer
enchanter sessions      # List session history
enchanter sessions <id> # Show a specific session
enchanter replay <file.jsonl>  # Inspect a recorded session
enchanter daemon status # Show daemon status (model, MCP, uptime)
enchanter init          # Scaffold .enchanter/ overlay in current directory
```

### Session summaries

When you exit the REPL with `/exit`, `/quit`, `/bye`, or Ctrl+D, Enchanter generates a concise summary of your session and saves it to memory. Your next session automatically loads this context, so you can pick up where you left off.

- Summaries are skipped for single-shot mode (`-p` flag)
- Skipped if the session was too short (no real exchange)
- Timeout of 10 seconds; falls back to a simple message count on failure
- Disable with `summarize_on_exit: false` in the `agent` section of config.yaml

> **Ctrl+C is a force-quit.** It bypasses the exit hook, so no session summary is saved. Use `/exit`, `/quit`, `/bye`, or Ctrl+D for a clean exit.

### Session history

Every conversation is appended to `~/.enchanter/sessions/` as a JSONL file.
Each session gets a unique ID, and messages (user, assistant, tool calls, tool
results) are recorded turn-by-turn. A torn final line from a crash (including
one cut mid-multibyte UTF-8 sequence) is ignored on load and repaired on
resume; undo/retry also truncate the persisted session file. Interrupted
tool-call batches are repaired on resume with synthetic interrupted-tool
results, duplicate tool results are dropped, and orphan tool results become
non-tool history notes.

List recent sessions:

```bash
enchanter sessions
```

View a specific session:

```bash
enchanter sessions <id>
```

Inside the REPL, use `/sessions` to list session history. Sessions can be
resumed with `--resume <id>` in the CLI or from the web UI. Session IDs are
validated to prevent path traversal.

## Knowledge store

Unlike memory (free-form narrative text), the knowledge store captures discrete, typed facts that persist across sessions. Keys use dot-namespaced identifiers (e.g., `project.rust_version`, `user.email`) and values are short strings. Categories group related facts for search.

Each entry tracks its source:

- **observed** — detected from tool output, filesystem, or runtime
- **told** — explicitly stated by the user
- **inferred** — concluded by the agent from context

The agent proactively stores facts it discovers during conversation using the `knowledge` tool. When it learns a version number, a project path, a user preference, or a bug workaround, it stores it so it never has to ask again. The INSTRUCTIONS prompt layer directs this behavior; no separate classifier is needed.

Five categories are supported:

- **environment** — runtime and system facts
- **project** — project-specific details
- **preference** — user preferences and style
- **decision** — architectural or design decisions
- **fact** — general facts that don't fit other categories

The store lives at `~/.enchanter/knowledge/kstore.json` and is human-readable, git-friendly, and portable. It writes to disk on every store/forget operation.

### Project-level knowledge

When you run enchanter inside a project with a trusted `.enchanter/` directory, project-level knowledge is merged on top of the global store for that session. Project entries override global entries with the same key without modifying the global `kstore.json`; saving preserves any global entry hidden by an overlay override. Forgetting an overlay-backed key removes only the session override (restoring the global entry if one was shadowed); forgetting it again deletes the global entry. Global saves merge concurrent changes under an advisory lock. See [Project overlays and trust](#project-overlays-and-trust) for enabling trusted overlays.

Place a `kstore.json` in your project's `.enchanter/knowledge/` directory:

```
my-project/
  .enchanter/
    knowledge/
      kstore.json      # project-specific facts
```

This lets you store project-specific facts (framework version, project paths, team conventions) alongside global facts, with project values taking precedence. Running `enchanter init` in a project directory creates the `knowledge/` directory automatically.

## How it works

The system prompt is built in layers:

1. **SOUL** — your persona from SOUL.md, stable across turns
2. **CONTEXT** — environment info (model, user, cwd, host, platform)
3. **SKILLS** — discovered SKILL.md files index
4. **INSTRUCTIONS** — tool usage guidance, canonical tool descriptions, and knowledge capture directives
5. **KNOWLEDGE** — structured key-value facts from the knowledge store
6. **VOLATILE** — memory entries, user profile
7. **SESSION** — timestamp

Each layer can be inspected with `enchanter prompt --budget`.

Memory uses the same `§`-delimited format as Hermes Agent. Skills use the
same SKILL.md format (agentskills.io). If you're coming from Hermes, just
copy or symlink your data — the structure matches.

Sessions are saved as JSONL files in `~/.enchanter/sessions/`. Each
conversation turn is appended as records; a crash can leave a partial final
line.

## MCP servers

Enchanter supports two MCP transport types:

- **stdio** — local processes spawned by Enchanter
- **HTTP** — remote servers reached via POST requests

Configure them in `~/.enchanter/config.yaml`:

```yaml
mcp:
  servers:
    filesystem:                                   # stdio transport
      command: npx
      args: ["-y", "@modelcontextprotocol/server-filesystem", "/home/user"]
    fetch:                                        # stdio transport
      command: uvx
      args: ["mcp-server-fetch"]
    my-remote:                                    # http transport
      url: https://mcp.example.com/api
      headers:
        Authorization: "Bearer ${MY_TOKEN}"
```

Stdio servers are auto-restarted on crash (up to 3 attempts). HTTP servers
use the Streamable HTTP transport — they handle both direct JSON responses
and SSE-streamed responses, with `Mcp-Session-Id` tracking.

### Project overlays and trust

A project's `.enchanter/` directory is untrusted input. Its config, SOUL.md,
memories, knowledge, and skills are only loaded when its canonical path is
explicitly listed in global `security.trusted_overlay_paths`:

```yaml
# ~/.enchanter/config.yaml
security:
  trusted_overlay_paths:
    # Canonical path to this project's .enchanter directory
    - /home/andrew/Projects/my-project/.enchanter
  trusted_mcp_servers:
    - my-project-server   # allow THIS project-defined server to start
  trusted_providers:
    - my-project-provider # allow THIS project-defined provider to be used
```

Untrusted overlays are skipped with a loud warning. When an overlay is trusted,
its `config.yaml` can still only add MCP servers/providers named in
`trusted_mcp_servers` / `trusted_providers`. Trust lists can only be set in
global config — project overlays cannot extend them. Overlay providers must
declare an explicit `base_url` and never inherit global API keys, headers, or
`${VAR}` expansion; overlay MCP env/header values are not `${VAR}`-expanded.

Overlay content is symlink-safe and size-capped: `.enchanter` directories and
content files that are symlinks or exceed 1 MiB are skipped, and malformed
overlay config/knowledge files produce warnings rather than aborting startup.

## Security sandbox

On Linux, Enchanter confines `exec_command` (shell execution) using Landlock,
a kernel-level LSM that restricts file access to an allowlist. The sandboxed
shell can read/write within `allowed_paths` plus scratch dirs (`/tmp`,
`/var/tmp`) and curated device files (`/dev/null`, `/dev/urandom`, etc.), and
read/execute system directories (`/usr`, `/bin`, `/lib`, etc.); `/proc` is not
readable. Write access to system dirs is denied.

Enforcement is tiered by the kernel's Landlock ABI: V1+ gives filesystem
confinement, V4+ denies TCP bind/connect, V6+ denies abstract Unix-socket
connects and signals outside the sandbox, and V9+ denies connecting to
pathname Unix-domain sockets. Kernels without Landlock (or non-Linux systems)
fail closed for `exec_command` unless `security.allow_unsandboxed_exec` is set
to `true`. The child environment is an allowlist (`PATH`, `HOME`, locale/
terminal basics) plus any exact names in `security.sandbox_passthrough_env`;
secret environment variables are not inherited. `exec_command` output is
bounded, and timed-out commands have their whole process group killed. See
[docs/security.md](docs/security.md).

Configure it in `config.yaml`:

```yaml
security:
  # Directories the agent may read/write. Defaults to the current working
  # directory (not all of $HOME).
  allowed_paths:
    - ~/Projects/my-project
    - /tmp
  # On Linux, exec_command runs under Landlock by default. If the kernel
  # can't enforce the sandbox, exec_command refuses to run. Set this true as
  # an escape hatch (use with care).
  allow_unsandboxed_exec: false
  # Extra env vars allowed through the sandbox allowlist (exact names).
  sandbox_passthrough_env: []
```

On **macOS and Windows**, there is no Landlock support. If
`allow_unsandboxed_exec` is `false` (the default), `exec_command` will refuse
to run. Set it to `true` to allow unsandboxed shell execution — understand
that this means the LLM can run any command your user can.

File tools (`read_file`, `write_file`, `edit_file`, `search_files`,
`list_directory`) always check `allowed_paths` regardless of platform, reject
symlink escapes and `..` traversal, and never access Enchanter's private data
directory (`~/.enchanter` / `ENCHANTER_HOME`: config, API keys, sessions,
memories, knowledge, logs). If you explicitly add a parent of that directory to
`allowed_paths`, the sandboxed shell can still read it — prefer project-scoped
allowed paths.

For a full threat model — what Landlock covers, what it does not, and the
prompt-injection picture — see [docs/security.md](docs/security.md).

### Tool approval mode

Want a human in the loop for every dangerous action?

```yaml
security:
  require_tool_approval: true
```

With this set, `exec_command`, `write_file`, `edit_file`, `memory`,
`knowledge`, and every MCP tool pause and ask before running. Read-only
tools (`read_file`, `search_files`, `list_directory`) run freely. The REPL
prompts `y/N`; the web UI shows Approve/Reject cards. Decisions are
correlated with the specific pending request by `approval_id`; calls are
rejected (fail-closed) if no approval channel is connected (for example,
daemon-driven sessions).

### Web UI auth

`enchanter serve` binds `127.0.0.1` by default. Binding a non-loopback host
requires a non-empty token (the server refuses to start otherwise). To require
a bearer token:

```bash
enchanter serve --token "$(openssl rand -hex 32)"
# or in config.yaml:
# web:
#   auth_token: "…"
```

When set, every `/api/*` route needs `Authorization: Bearer <token>`. The
streaming chat/retry/resume endpoints also accept `?token=` as a fallback for
clients that cannot set headers (be aware the token then appears in request
URLs/logs). The frontend stores the token in `localStorage` (use the 🔑 button
to set it).

The web server also validates `Host`, `Origin`, and `Sec-Fetch-Site` headers
on every request to protect against DNS rebinding and cross-site requests.
State-changing requests (`POST`/`PUT`/`PATCH`/`DELETE`) additionally require a
same-origin `Origin`, `Sec-Fetch-Site: same-origin|none`, or a JSON
`Content-Type` (which forces a CORS preflight cross-origin). The UI's Stop
button calls `/api/stop`; stop is reported as not cancellable while a
non-abortable operation such as resume is in progress.

## Agent configuration

The `agent` section of `config.yaml` controls the agent loop and conversation
behavior:

```yaml
agent:
  max_turns: 150           # Max agent loop turns (0 = unlimited, default: 150)
  summarize_on_exit: true  # Generate session summary on clean exit (default: true)
  memory:
    max_entries: 50         # Target max memory entries kept after summarization (default: 50)
    summarize_threshold: 40 # Summarize once count exceeds max(max_entries, this) (default: 40)
  context:                            # Rolling conversation context (long sessions)
    max_tokens: 96000      # Compact older turns when estimated tokens exceed this
    keep_last_turns: 20    # Always keep this many recent messages verbatim
  retry:                              # API retry/backoff (transient failures only)
    max_attempts: 3        # Total attempts incl. initial (default: 3)
    base_delay_ms: 500     # First delay; doubles per retry (default: 500)
    max_delay_ms: 8000     # Cap on the delay (default: 8000)
```

`max_turns` sets a hard limit on how many agent loop iterations (model calls)
can occur in a single chat loop (each REPL turn starts a fresh loop; daemon
requests are also individual chat loops). When the limit is approached, a
soft-limit nudge reminds the agent to wrap up. Set to `0` for unlimited.
Default is 150.

Memory entries are never dropped silently. At startup and on agent turns,
once the entry count exceeds `max(max_entries, summarize_threshold)`, the
oldest overflow is summarized via the model and trimmed toward `max_entries`;
oversized entries are chunked and summarized instead of bypassing the cap, and
the summary is bounded (keeping the most recent text). Both `SUMMARY.md` and
`MEMORY.md` are persisted transactionally with rollback on failure, and the
system prompt is refreshed when memory changes. An empty summarizer response
leaves memory unchanged. `memory remove`/`replace` reject empty search strings.
Prompt injection of memory and knowledge is bounded: the summary, USER/MEMORY
entry sections, and knowledge block each have character caps. Project overlay
memory/knowledge edits are session-only and do not modify the overlay files.

The `context` block controls rolling compaction for long sessions. When the
estimated token count exceeds `max_tokens` (estimated at chars÷4), older
turns are summarized into a single compact message. The most recent
`keep_last_turns` messages are always preserved verbatim. Both fields default
to 96,000 tokens and 20 messages, so compaction is active by default; set
`max_tokens: 0` to disable it, or override either value in config.

The status bar shows real-time context usage in the form
`Context: 28k/128k (22%) │ model │ session` — the percentage and estimated
token count relative to the model's context window. Use `/ctx` to see the same
information in the chat. Models with known context sizes show the budget;
unknown models show only the estimated count.

## Provider compatibility

Enchanter sends tools (function calling) using the OpenAI `tools` format.
Most OpenAI-compatible providers support this, but not all.

### Tool calling support

| Provider | Tools work? | Notes |
|----------|:-----------:|-------|
| OpenAI | ✅ | Full support on all current models |
| OpenRouter | ✅ | Passes tools through to the underlying model — support depends on the model |
| Ollama | ✅ | Support depends on the model (e.g., qwen3, llama3.3, mistral work) |
| Groq | ✅ | Support depends on the model |
| DeepSeek | ✅ | Full support |
| Mistral | ✅ | Full support |
| LM Studio | ✅ | Proxy for local models; support depends on the model |
| **Perplexity** | ❌ | No tool calling support on any model or endpoint |

### No-tool mode

If your provider doesn't support tools, Enchanter still works — it just can't
use built-in tools or MCP servers. You have two options:

1. **Disable tools entirely** — useful for pure Q&A or search-augmented models:
   ```bash
   enchanter --no-tools -p "What causes tides?"
   ```
2. **Use a different provider** — switch to one that supports tools when you need
   file access, shell execution, or MCP integrations.

### Perplexity specifics

Perplexity has two endpoints, neither of which supports OpenAI-style tool calling:

- **`/chat/completions`** — their Sonar/search endpoint. Returns web-grounded
  answers with citations. Rejects the `tools` parameter with
  *"Tool calling is not supported for this model"*.
- **`/v1/agent`** — a different API format that is **not** OpenAI-compatible.
  It expects a different request schema and rejects standard OpenAI tool
  definitions.

Perplexity works fine for web-augmented Q&A with `--no-tools`. For agent-style
workflows with tools, use a different provider.

## License

MIT, see [LICENSE](LICENSE).

## Contributing

PRs welcome. Please open an issue first for major changes.
