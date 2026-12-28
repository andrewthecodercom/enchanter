# Changelog

All notable changes to enchanter are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.9.4] - 2026-12-28

Integrity, concurrency, and runtime hardening from the remaining v0.9.2
review findings (Wave 4b).

### Fixed
- **Transactional memory:** `MemoryStore::manage` stages summary/entry changes
  and persists `SUMMARY.md` then `MEMORY.md` under a lock with best-effort
  rollback on failure; add/remove/replace also restore in-memory state on save
  failure.
- **Bounded memory and knowledge prompts:** summaries are tail-truncated to
  16k chars; USER/MEMORY prompt sections are capped at 8k chars each and the
  knowledge prompt block at 16k chars (CLI/REPL display remains full).
- **Oversized entries:** summary input is split into char/newline-safe chunks
  and summarized chunk-by-chunk instead of bypassing the cap; any empty chunk
  summary aborts before mutation.
- **UTF-8-safe sessions:** session load, repair, truncation, and listing split
  raw bytes so a crash cutting a multibyte UTF-8 sequence in the final line is
  ignored on load and truncated on resume; corrupt middle lines still error
  with line-number-only messages.
- **Tool-call repair:** emits one tool result per call in call order, drops
  duplicate results, and converts orphan tool results into non-tool history
  notes; undo/retry reload live history from persisted entries and clear the
  tool cache, removing synthetic compaction divergence.
- **Knowledge overlay semantics:** forgetting an overlay-backed key removes
  only the session override and restores a shadowed global entry; overlay-only
  keys disappear from the session view; global deletion requires forgetting
  the global entry.
- **Cross-process stores:** `kstore.save()` merges global changes/deletions
  against a load snapshot under an advisory lock; memory and knowledge writes
  use owner-only locked files.
- **Overlay reads:** overlay config/SOUL/knowledge/memory/skills reads use
  `openat(O_NOFOLLOW)` + `fstat` + bounded read on the same descriptor to close
  check-to-read races; oversized/non-regular/invalid-UTF-8 files are skipped.
- **Web resume lifecycle:** resume marks status busy, syncs memory/kstore/model
  back to shared state, clears busy on failure, and `/api/stop` reports
  non-cancellable operations instead of falsely claiming stop.
- **Web CSRF/UI:** state-changing requests require a same-origin Origin,
  `Sec-Fetch-Site: same-origin|none`, or JSON content type; the UI gains a Stop
  button, disables stale approval cards at turn end, and removes rejected retry
  rows.
- **MCP stdio hardening:** 4 MiB response-line cap, 10 MiB tool-result text
  cap, Unix process-group termination, and failed reconnect attempts count
  toward the restart budget.
- **Daemon lifecycle:** cleanup runs only after connection drain/MCP shutdown/
  summary/save and `stop` waits for the daemon process to exit; the spawn-lock
  FD is marked close-on-exec before children start; PID verification no longer
  accepts a bare `comm` substring; model switch precedes prompt rebuild; the
  provider-queried context size is restored; `Usage` is emitted before `Done`
  and failed turns emit neither.
- **REPL/CLI:** turns recover the same session and keep running after timeout,
  spawn failure, or join error (and CLI records `SessionEnd`); percentage
  displays guard zero/overflow; session listings print full IDs; `memory`
  prints full loaded memory; invalid `sessions <id>` exits non-zero.
- **API edges:** usage objects with zero/missing prompt+completion fall back to
  estimates even if total is set; obsolete RFC 850/asctime `Retry-After` dates
  are parsed.

### Changed
- Updated README, `docs/security.md`, and recorder/config comments to match
  shipped defaults (compaction enabled by default, per-loop `max_turns`,
  sandbox scratch/device exceptions, web CSRF requirements, daemon session
  reuse, and recording scope).

## [0.9.3] - 2026-12-27

Hotfix release from the v0.9.2 follow-up code review.

### Fixed
- **Landlock capability detection:** probe filesystem, network, scope, and
  ResolveUnix features independently instead of inferring from one ABI number,
  fixing `exec_command` failures on Landlock ABI V3/V5 kernels.
- **Live prompt refresh:** memory/knowledge tool writes now refresh the system
  prompt immediately, even when memory summarization is not triggered.
- **Web stop/error recovery:** `/api/stop`, turn errors, and spawn failures
  resume the same session from disk instead of silently replacing it with a
  fresh session.
- **Daemon completion:** `chat_via_daemon` requires an explicit `Event::Done`;
  premature EOF exits non-zero instead of returning partial output as success.
- **Model switching:** `/model <bare-name>` preserves the current provider's
  base URL, API key, headers, and context window.
- **Exec output drains:** bounded drain joins after process-group kill prevent
  hangs when escaped descendants (e.g. `setsid`) keep pipes open.
- **Secret redaction:** JSON-quoted keys/values and Basic/Digest authorization
  headers are now redacted in recordings/activity logs.
- **Credential guards:** wizard interactive and `config --set` flows clear old
  API keys and credential headers on endpoint changes; URL userinfo/credential
  query parameters count as credentials for plaintext HTTP refusal.
- **Bounded bodies:** API error bodies, non-streaming responses, `/models`
  responses, and SSE line buffers are size-capped; zero context sizes are
  ignored.
- **Home scaffold:** partial `~/.enchanter` directories are repaired with
  missing SOUL/config/subdirs and tightened permissions without overwriting
  existing files; wizard-seeded memory files and `daemon.pid` are owner-only.

## [0.9.2] - 2026-12-27

Security hardening, web lifecycle fixes, and memory data-loss fixes from the
2026-12-27 code review.

### Added
- `security.trusted_overlay_paths` gates project overlay content and config by
  canonical `.enchanter` path (global config only); untrusted overlays are
  skipped with a warning.
- `security.trusted_providers` gates project-overlay providers (global config
  only); trusted overlay providers must declare an explicit `base_url`.
- Web Host/Origin/`Sec-Fetch-Site` validation on all routes; non-loopback
  binds now refuse to start without a non-empty web auth token.
- Web status payloads include a `busy` field; approval responses are validated
  against the currently pending `approval_id`.
- Web SSE streams report broadcast lag as an error event instead of silently
  dropping events.

### Changed
- Landlock sandbox enforcement is tiered by kernel ABI: V1+ filesystem
  confinement, V4+ denies TCP bind/connect, V6+ scopes abstract Unix sockets
  and signals, V9+ denies pathname Unix-domain socket connects.
- Sandbox and stdio MCP environments are cleared and rebuilt from a safe
  allowlist plus configured passthrough/config env; `/proc` is no longer
  readable inside the sandbox.
- `exec_command` captures bounded output per stream and kills its Unix
  process group on timeout and after shell exit so background descendants do
  not survive.
- Unix file tools use component-wise `openat(O_NOFOLLOW)` relative to the
  allowed root for reads/writes/edits/search reads to close the validation-to-
  open race; `list_directory` remains path-based metadata listing.
- Removed `.vscode/` settings.
- Default `security.allowed_paths` is now the current working directory rather
  than all of `$HOME`; file tools always deny access to `~/.enchanter` /
  `ENCHANTER_HOME`.
- Project overlay content requires explicit path trust, rejects symlinked
  overlay directories/files, caps overlay files at 1 MiB, and treats malformed
  overlay config/knowledge errors as warnings instead of fatal startup errors.
- Overlay providers never inherit global API keys/headers or expand `${VAR}`;
  overlay MCP env/header values are never `${VAR}`-expanded and overlay MCP
  servers are skipped unless trusted by name and path.
- Credential-bearing providers/MCP HTTP clients disable redirects and refuse
  credentials over plaintext non-loopback HTTP; default-model plain HTTP
  credentials are stripped.
- Unix permissions tightened: `~/.enchanter` dirs use 0700 and state/config/
  session/recording/log/memory/kstore files use 0600.
- Web session lifecycle uses one atomic `SessionState`; `/api/stop` keeps the
  server busy until cleanup, failed rebuilds recover, and memory/kstore/model
  snapshots stay synchronized across turns, stops, and resumes.
- Daemon connections are handled as independent tasks with request-read and
  event-write timeouts; Ping/Status stay responsive during a turn, and Chat
  turns stream events in real time instead of buffering to completion.
- Daemon/CLI requests now have client-side timeouts; `-p` is the only mode
  routed through the daemon (REPL/`--resume`/`--record` run inline), daemon
  errors exit non-zero, and prompts are never re-run inline after a request was
  sent. Daemon system overrides are preserved when switching models.
- Daemon lifecycle hardened: advisory spawn lock, stale-socket/PID cleanup
  ownership, PID written after bind, verified PID fallback before SIGTERM, and
  foreground intent passed via hidden argv flag instead of post-fork env
  mutation. SIGHUP is documented/implemented as graceful restart/shutdown.
- SSE streaming parses raw bytes line-by-line (UTF-8 safe across chunk
  boundaries), supports `data:` with/without space, reports provider error
  frames/malformed JSON, rejects incomplete streams or tool calls, honors
  `Retry-After` delta-seconds and HTTP-date (300s hard cap and fail instead of
  early retry), and enforces a 120s streaming response-header timeout.
- Token accounting treats empty/zero usage as absent and estimates usage for
  both streaming and non-streaming; context lookup handles provider-prefixed
  model IDs and no longer saturates at 255%.
- Session IDs are validated against path traversal; torn final JSONL lines
  are ignored on load and repaired on resume; undo/retry persist truncation;
  interrupted tool-call batches are repaired on resume.
- Synthetic harness messages (soft-limit nudges/compaction summaries) are
  skipped by undo/retry/compaction boundaries; `clear()` resets tool cache and
  token usage and preserves named session prefixes; model switches clear stale
  provider-queried context windows; summary/compaction prompts retain the most
  recent turns when truncating.
- Memory and knowledge stores write atomically (same-dir temp + fsync +
  rename, 0600) to avoid truncated files on crash.
- CI macOS build/test and release jobs pinned to the Intel `macos-15-intel`
  runner to avoid arm64 runner queue cancellations.
- MCP HTTP requests/notifications and body/SSE reads are timeout- and
  size-capped; stdio request/response cycles are serialized; invalid or
  duplicate server/tool names are rejected or skipped with warnings.
- Memory management also runs for the web agent and on agent turns, and the
  system prompt is refreshed when managed memory changes (including the
  persisted initial prompt).
- Removed the no-op `--record-redact` flag and misleading replay execution
  flags (`--swap-model`, `--exact`, `--tools`); replay is now explicitly
  viewer-only and CLI Serve help reflects token/Host/Origin requirements.
- Web server formats IPv6 literal host URLs/binds correctly and compares
  auth tokens in constant time.
- Memory summarization preserves entries on empty summarizer responses, keeps
  oversized entries unsummarized, and never silently drops entries below the
  summarization threshold; memory remove/replace reject empty inputs and work
  on project-overlay entries.
- Web UI preserves error/usage status on stream end, restores rejected
  prompts, removes undone rows, locks UI during resume, and escapes quotes.

### Fixed
- Web session resume no longer returns 409 when idle; approval cards no longer
  report success for failed requests.
- `write_file`/`edit_file` reject symlink-parent and dangling-symlink escapes;
  `search_files` validates `file_glob` and skips symlinks outside allowed paths.
- `config --edit` clears an existing API key when the base URL changes and the
  user leaves the key blank, preventing a stored key from being sent to a new
  endpoint.
- Activity-log tool arguments/results/errors are redacted; secret redaction
  also covers opaque `Authorization: Bearer` tokens and is UTF-8 boundary safe.
- Project overlay discovery no longer treats the global `~/.enchanter` as an
  overlay; saving after an overlay override preserves the shadowed global
  knowledge entry.
- Final assistant responses are persisted to both the session JSONL and live
  history.
- Tool approvals correlate decisions by a unique `approval_id`; stale or
  mismatched responses are ignored.
- Web UI approval false-success and error/usage status clearing fixed.
- REPL streaming timeout now aborts and awaits the turn instead of leaving it
  running; spawn/join errors return cleanly without panicking; session-ID
  truncation is UTF-8 safe.
- README/CHANGELOG claims for replay, daemon streaming, REPL commands, and
  sandbox capabilities corrected to match the implementation.

## [0.8.0] - 2026-09-14

Web UI, setup wizard, token usage tracking, cross-platform prebuilt
binaries, and the security hardening pass.

### Added
- **Web UI** — `enchanter serve` starts a local web interface (default `http://127.0.0.1:3005`) with streaming responses, tool-call visibility in a side panel, model switching, session resume/rename, and token/context display. Replaces the ratatui TUI.
- **First-run setup wizard** — `enchanter` offers an interactive setup when no model/key is configured (provider presets, masked API key entry, guided config). `enchanter config --edit` and `enchanter config --set key=value` for non-interactive editing.
- **Token usage tracking** — provider-reported usage captured per turn and modeled session-total; shown in the REPL status bar, `/ctx`, `/cost`, and the web UI. Falls back to character-based estimation when providers omit usage.
- **Model info** — provider `/models` endpoints are queried best-effort for context-window sizes (falling back to the built-in table); the `context_window` config field overrides both.
- **Session titles** — sessions get auto-derived titles (first user message); rename via web UI or API.
- **Prebuilt binaries** — GitHub Actions release workflow builds native binaries for Linux, macOS, and Windows on x86_64 and arm64, attached to the release.
- **Tool side panel** — web UI shows tool calls (arguments + results) in a left-hand panel instead of inline with the conversation.
- **Tool approval mode** — `security.require_tool_approval: true` asks the user before running dangerous tools (`exec_command`, `write_file`, `edit_file`, `memory`, `knowledge`, and all MCP tools). REPL prompts y/N; web UI renders Approve/Reject cards. Read-only tools are exempt. Fail-closed: no approval channel, timeout, or rejection denies the call.
- **Optional web UI token auth** — `enchanter serve --token <TOKEN>` (or `web.auth_token` in config) requires `Authorization: Bearer` on all `/api/*` routes. SSE endpoints also accept `?token=`. Loopback-only default unchanged when no token is set.
- **API retry/backoff** — transient failures (429, 5xx, connect/read timeouts) retry with exponential backoff plus jitter, honoring numeric `Retry-After` values (capped by `max_delay_ms`). Configurable via `agent.retry` (`max_attempts`, `base_delay_ms`, `max_delay_ms`). 4xx client errors are never retried.
- **`docs/security.md`** — full threat-model page: Landlock scope and limits, non-Linux fallback semantics, approval mode, web auth, secrets handling, prompt-injection hardening, timeouts, token estimation.

### Changed
- Switched default web port to 3005 (`enchanter serve --port` to override).
- REPL status bar hardened to avoid fighting terminal input echo (scrolls as a regular line).
- `exec_command` timeout is now a named constant (30s) and kills the child process on timeout. Process-group cleanup for background children is still pending.
- `security.require_tool_approval` field added (default `false` — no behavior change).

### Security
- Human-in-the-loop gate for dangerous tools (opt-in).
- Optional shared-secret auth for the web UI (loopback default unchanged).

### Removed
- TUI mode (`--tui`, ratatui/crossterm) — superseded by the web UI.

## [0.9.1] - 2026-08-21

First public release since v0.4.3. Rolls up all work that had accumulated in
`[Unreleased]` (the in-tree version sat at 0.5.0 but was never released) plus
a round of critical-bug fixes and cleanup.

### Added
- Session resume: `--resume <id>` reloads prior conversation history and continues where you left off
- Tool result cache: avoids redundant read-only tool executions within a session
- Custom provider headers: pass arbitrary HTTP headers to LLM API providers
- TUI mode re-introduced with `--tui` CLI flag (multi-pane layout, streaming, thinking indicator, Ctrl+HJKL/Ctrl+Arrows pane navigation)
- `config_version` schema field with version checking in config loading
- Daemon: SIGHUP triggers a graceful restart (stops accepting, cleans up, exits with code 0) so `daemon start` after a signal picks up new config
- Test suite expanded to 177 tests (focus navigation, chat scroll, list tests)

### Changed
- Migrated from unmaintained `serde_yml` crate to `serde_yaml` 0.9
- Removed the prompt diff feature (`PromptLayers::diff`, `PromptDiffResult`, `LayerChange`, `format_diff`, the `similar` crate dependency, and the `prompt --diff` / `/prompt diff` surfaces). Budget inspection via `prompt --budget` / `/prompt budget` is unchanged. May be re-added later if the feature earns its keep.
- Flattened single-file module folders: `src/{config,soul,memory,skills,api,cli,tools,mcp,kstore}/mod.rs` → `src/<name>.rs`

### Fixed
- **Security:** `write_file` and `search_files` rejected `..` path components and patterns containing `/`, `\`, or `..` (directory traversal)
- **Daemon:** one-shot `-p` calls are now stateless per request — no conversation history or tool-cache bleed between calls (matches inline `-p` behavior)
- **Daemon:** system prompt and model config no longer leak across sessions; `-s/--system` override now applied in daemon mode
- **Daemon:** SIGHUP handled explicitly (previously a raw `SIG_IGN`)
- **Session resume:** consecutive tool calls are grouped into a single assistant message so resumed history matches the API's expected shape
- `exec_command` now enforces a real timeout instead of blocking indefinitely
- UTF-8 panics on truncated multi-byte output in `exec_command` resolved
- TUI: chat pane auto-scroll, scroll direction, and clamping fixes
- TUI: defer quit while streaming to preserve session save path
- TUI: session names displayed correctly
- MCP tool name prefix: colons replaced with double underscores to avoid parsing issues
- Status bar prints inline above prompt instead of using absolute cursor positioning

### Removed
- `similar` crate dependency (was only used by the removed prompt diff feature)
- Sandbox integration tests (covered by the path-traversal unit tests)

---

## [0.4.3] - 2026-06-10

### Added
- crossterm-based REPL with pinned bottom status bar and stuck-query detection
- Persistent activity log for hang diagnosis
- Real-time context token tracking displayed in status bar
- Provider compatibility documentation with tool calling support table

### Fixed
- Shifted characters (e.g. `!@#$`) accepted correctly in REPL input

---

## [0.4.2] - 2026-06-09

### Added
- Structured knowledge store (kstore): persistent key-value facts with auto-capture via prompt instructions
- Project-level knowledge overlay (kstore Phase 3)
- Unlimited agent turns when `max_turns` is set to 0

### Fixed
- `base_url` documentation corrected: it is the full chat completions endpoint URL
- Multi-byte UTF-8 truncation panic resolved (`floor_char_boundary`)
- Timeouts added to LLM API client to prevent hanging connections
- Suppressed `dead_code` warning on `Source::as_str`

---

## [0.4.1] - 2026-06-04

### Added
- `enchanter init` subcommand: scaffolds a project `.enchanter/` overlay directory
- Project overlay wired into startup (global config is truth, project is additive)
- Landlock filesystem sandbox (Linux only) — restricts file access to declared paths
- Context compaction to manage conversation length
- LLM schema validation on response

### Changed
- Deduplicated agent loop: extracted `EventSink`, collapsed two identical loops

### Fixed
- Code review fixes applied across the codebase
- Removed stale `enchanter` directory from repo root

---

## [0.3.0] - 2026-05-27

### Added
- Optional TUI mode with multi-pane layout (chat, tools, memory, plan panes)
- TUI memory management and pane highlighting
- TUI keybindings polish, auto-scroll, and streaming improvements
- Session summary displayed on exit

### Fixed
- Daemon mode: proper double-fork daemonization and responsive signal handling
- Daemon now correctly runs in background (not attached to terminal)

### Changed
- Technical polish pass and code audit

---

## [0.2.0] - 2026-05-26

### Added
- Session recording and replay (`enchanter rec` / `enchanter replay`)
- Prompt diff and budget inspection (`enchanter insp`)
- Cross-platform support: daemon mode gated behind `cfg(unix)` for macOS compatibility
- Software Requirements Specification published for community review

---

## [0.1.0] - 2026-05-25

### Added
- **Core REPL**: interactive line-oriented REPL with streaming responses
- **REPL commands**: `/model`, `/retry`, `/undo`, `/tools`, `/bye`, `/quit`
- **Tool system**: 7 built-in tools (shell exec, file read/write/edit, search, memory store/retrieve, memory list)
- **MCP client**: Model Context Protocol support with stdio transport, server discovery, tool dispatch, and lifecycle management
- **MCP HTTP transport**: remote MCP server support
- **MCP server auto-restart**: crashed MCP servers are automatically restarted
- **Named providers**: `/model` command to switch between configured LLM providers mid-session
- **Memory management**: conversation memory with cap + summarization
- **Session persistence**: Phase 1 of daemon mode (save/load session state)
- **Daemon mode**: background process with warm MCP servers
- **Session summary**: displayed on REPL exit
- **Soft turn limit**: nudges model to wrap up before hard cutoff
- **Configurable turn limit**: default changed to 60
- **Attribution comments**: comprehensive credits for borrowed patterns
- **Software Requirements Specification** document for community review

### Fixed
- Streaming SSE `[DONE]` handling and tool call accumulation
- MCP client robustness hardened
- `floor_char_boundary` panic on string slicing

---

## [0.0.1] - 2026-05-23 (Initial release)

### Added
- Initial project structure: Cargo workspace, README, MIT License
- Basic CLI skeleton with OpenAI-compatible streaming chat
- Social preview image

---

[Unreleased]: https://github.com/andrewthecodercom/enchanter/compare/v0.9.3...HEAD
[0.9.3]: https://github.com/andrewthecodercom/enchanter/compare/v0.9.2...v0.9.3
[0.9.2]: https://github.com/andrewthecodercom/enchanter/compare/v0.9.1...v0.9.2
[0.8.0]: https://github.com/andrewthecodercom/enchanter/compare/v0.9.1...v0.8.0
[0.9.1]: https://github.com/andrewthecodercom/enchanter/compare/v0.4.3...v0.9.1
[0.4.3]: https://github.com/andrewthecodercom/enchanter/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/andrewthecodercom/enchanter/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/andrewthecodercom/enchanter/compare/v0.3.0...v0.4.1
[0.3.0]: https://github.com/andrewthecodercom/enchanter/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/andrewthecodercom/enchanter/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/andrewthecodercom/enchanter/compare/v0.0.1...v0.1.0
[0.0.1]: https://github.com/andrewthecodercom/enchanter/releases/tag/v0.0.1
