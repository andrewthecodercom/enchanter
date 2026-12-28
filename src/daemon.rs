//! Enchanter daemon — background process that keeps MCP servers warm and
//! accepts requests over a Unix socket.
//!
//! Architecture:
//! ```text
//! ┌─────────────┐       Unix socket        ┌─────────────────┐
//! │  enchanter   │◄────────────────────────►│  enchanterd      │
//! │  (thin CLI)  │   ~/.enchanter/sock      │  (daemon)       │
//! └─────────────┘                           │                 │
//!                                            │  - config       │
//!                                            │  - soul         │
//!                                            │  - memory       │
//!                                            │  - skills       │
//!                                            │  - MCP conns    │
//!                                            │  - system prompt│
//!                                            └─────────────────┘
//! ```
//!
//! The CLI connects, sends a `Request`, and receives a stream of `Event`s
//! as JSONL lines over the socket. This avoids the 3-15 second MCP cold
//! start on every invocation.

use anyhow::{Context, Result};
use colored::Colorize;
use serde_json::Value;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::net::UnixListener;
use tokio::sync::Mutex as AsyncMutex;
use tokio::task::JoinSet;

use crate::agent::{AgentSession, SessionOptions};
use crate::api::Message;
use crate::home;
use crate::prompt;
use crate::protocol::{Event, Request};

/// Default idle timeout in minutes before the daemon shuts down.
const DEFAULT_IDLE_TIMEOUT_MINS: u64 = 10;

/// How often to check the idle timer (seconds).
const IDLE_CHECK_INTERVAL_SECS: u64 = 30;

/// Maximum time to wait for a client to send its request line.
const REQUEST_READ_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum time to spend writing a single event back to a client. A stalled
/// reader must not wedge the daemon or block other connections.
const EVENT_WRITE_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum time to wait for in-flight connections to return the agent during
/// shutdown before aborting them.
const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(10);

/// Client-side timeout for liveness probes (Ping).
const IS_RUNNING_TIMEOUT: Duration = Duration::from_secs(2);

/// Client-side timeout for short management requests (Status/Shutdown).
const SEND_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

/// Client-side timeout for connecting/writing a chat request.
const CHAT_IO_TIMEOUT: Duration = Duration::from_secs(10);

/// Client-side timeout for receiving the next event of a chat turn.
const CHAT_EVENT_TIMEOUT: Duration = Duration::from_secs(300);

/// Maximum time to wait for the spawned grandchild to report its PID.
const PID_REPORT_TIMEOUT_MS: i32 = 10_000;

/// How long to wait for a daemon process to disappear after signaling it.
const STOP_WAIT_TIMEOUT: Duration = Duration::from_secs(2);

// ── Socket paths ──────────────────────────────────────────────

/// Path to the Unix domain socket.
pub fn socket_path() -> PathBuf {
    home::enchanter_home().join("sock")
}

/// Path to the PID file.
pub fn pid_path() -> PathBuf {
    home::enchanter_home().join("daemon.pid")
}

/// Path to the advisory lock file serializing daemon spawns.
fn lock_path() -> PathBuf {
    home::enchanter_home().join("daemon.lock")
}

/// Restrict the daemon socket to owner read/write (0600).
///
/// The daemon carries the user's API key and filesystem access, so any other
/// local user must not be able to connect and send Chat/Shutdown requests.
/// A freshly bound socket inherits the process umask, which is often
/// group- or world-accessible; this forces the restrictive mode.
fn restrict_socket_perms(sock_path: &std::path::Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(sock_path, std::fs::Permissions::from_mode(0o600))
            .with_context(|| format!("setting socket permissions {}", sock_path.display()))?;
    }
    #[cfg(not(unix))]
    let _ = sock_path;
    Ok(())
}

/// Returns true if the PID file contents refer to `pid`.
fn pid_file_owned(contents: &str, pid: u32) -> bool {
    contents.trim().parse::<u32>().ok() == Some(pid)
}

/// Remove the daemon's socket/PID files only when the PID file still belongs
/// to `own_pid`. This prevents an old daemon shutting down from deleting the
/// files of a newer daemon that has taken over.
fn cleanup_owned_files(sock: &Path, pid_file: &Path, own_pid: u32) {
    let owned = std::fs::read_to_string(pid_file)
        .ok()
        .is_some_and(|contents| pid_file_owned(&contents, own_pid));
    if owned {
        let _ = std::fs::remove_file(sock);
        let _ = std::fs::remove_file(pid_file);
    }
}

/// RAII cleanup guard for the daemon's socket/PID files.
struct CleanupGuard {
    sock: PathBuf,
    pid_file: PathBuf,
    pid: u32,
    active: bool,
}

impl CleanupGuard {
    fn new(sock: PathBuf, pid_file: PathBuf) -> Self {
        Self {
            sock,
            pid_file,
            pid: std::process::id(),
            active: true,
        }
    }

    fn cleanup(&mut self) {
        if self.active {
            cleanup_owned_files(&self.sock, &self.pid_file, self.pid);
            self.active = false;
        }
    }
}

impl Drop for CleanupGuard {
    fn drop(&mut self) {
        self.cleanup();
    }
}

/// Error returned by daemon chat operations.
///
/// `sent` is true once the chat request has been fully written to the daemon
/// socket: at that point the daemon may already be executing it, so the caller
/// must never re-run the prompt inline.
#[derive(Debug)]
pub struct DaemonChatError {
    pub sent: bool,
    pub error: anyhow::Error,
}

impl std::fmt::Display for DaemonChatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.error)
    }
}

impl std::error::Error for DaemonChatError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.error.as_ref())
    }
}

fn chat_error(sent: bool, error: anyhow::Error) -> anyhow::Error {
    anyhow::Error::new(DaemonChatError { sent, error })
}

/// Classify an error returned by [`chat_via_daemon`].
///
/// Returns true when the request was fully written to the daemon (so it may
/// have executed); unknown errors default to true so a caller never re-runs a
/// prompt that might have already been handled.
pub fn chat_request_was_sent(err: &anyhow::Error) -> bool {
    err.downcast_ref::<DaemonChatError>()
        .map(|e| e.sent)
        .unwrap_or(true)
}

// ── Daemon server ──────────────────────────────────────────────

/// Running daemon state shared across connections.
struct DaemonState {
    started_at: Instant,
    idle_timeout: Duration,
    model: String,
    mcp_servers: Vec<String>,
}

/// Start the daemon: initialize agent, listen on Unix socket.
pub async fn run_daemon(idle_timeout_mins: Option<u64>) -> Result<()> {
    let sock_path = socket_path();
    let pid_file = pid_path();

    // Clean up stale socket
    if sock_path.exists() {
        // Try to connect — if it works, another daemon is running
        let probe = tokio::time::timeout(
            Duration::from_secs(2),
            tokio::net::UnixStream::connect(&sock_path),
        )
        .await;
        if let Ok(Ok(stream)) = probe {
            drop(stream);
            anyhow::bail!(
                "Daemon is already running (socket {} is active)",
                sock_path.display()
            );
        }
        // Stale socket — remove it
        std::fs::remove_file(&sock_path)
            .with_context(|| format!("removing stale socket {}", sock_path.display()))?;
    }

    // Initialize agent session
    eprintln!("Loading config, soul, memory, knowledge, skills...");
    let overlay = std::env::current_dir()
        .ok()
        .as_ref()
        .and_then(|cwd| crate::overlay::discover_overlay(cwd))
        .map(|path| crate::overlay::analyze_overlay(&path));
    let config = crate::overlay::load_config(overlay.as_ref()).context("loading config")?;
    let soul = crate::overlay::load_soul(overlay.as_ref(), &config).context("loading soul")?;
    let memory =
        crate::overlay::load_memories(overlay.as_ref(), &config).context("loading memory")?;
    let kstore = crate::overlay::load_knowledge(overlay.as_ref(), &config)
        .context("loading knowledge store")?;
    let skills =
        crate::overlay::discover_skills(overlay.as_ref(), &config).context("discovering skills")?;

    let resolved = config.resolve_default();
    let mut agent = AgentSession::new(
        config,
        soul,
        memory,
        kstore,
        skills,
        resolved,
        SessionOptions::default(), // streaming + tools enabled, no system override
    )?;

    // Best-effort: query the provider for real context window sizes.
    agent.refresh_api_context_size().await;

    // Cap + summarize memory if needed, refreshing the system prompt before
    // it is persisted to the session file.
    if let Err(e) = agent.manage_memory().await {
        eprintln!("Warning: memory management: {}", e);
    }

    agent.session.append(&agent.messages[0])?;

    eprintln!("Starting MCP servers...");
    agent.start_mcp().await;

    let model = agent.resolved.model.clone();
    let mcp_servers: Vec<String> = agent
        .mcp
        .server_names()
        .into_iter()
        .map(String::from)
        .collect();

    // Set up signal handlers for graceful shutdown.
    // In daemon mode we use tokio's async signal handling rather than the ctrlc crate,
    // because (a) we need SIGTERM in addition to SIGINT, (b) async signal handling
    // properly wakes up the tokio select! loop, and (c) daemon processes detach
    // from the terminal but still want an explicit restart/shutdown signal.
    //
    // We use a `Notify` to wake up the main accept loop immediately when a signal
    // arrives, rather than waiting for the idle-check timeout.
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_notify = Arc::new(tokio::sync::Notify::new());

    // SIGINT (Ctrl-C) — graceful shutdown
    let shutdown_int = shutdown.clone();
    let notify_int = shutdown_notify.clone();
    let _int_handle = tokio::spawn(async move {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt()) {
            Ok(mut sig) => {
                sig.recv().await;
                eprintln!("\nReceived SIGINT, shutting down...");
                shutdown_int.store(true, Ordering::SeqCst);
                notify_int.notify_one();
            }
            Err(e) => {
                eprintln!("Warning: could not install SIGINT handler: {}", e);
            }
        }
    });

    // SIGTERM — standard daemon shutdown (kill, systemctl stop, etc.)
    let shutdown_term = shutdown.clone();
    let notify_term = shutdown_notify.clone();
    let _term_handle = tokio::spawn(async move {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
                eprintln!("\nReceived SIGTERM, shutting down...");
                shutdown_term.store(true, Ordering::SeqCst);
                notify_term.notify_one();
            }
            Err(e) => {
                eprintln!("Warning: could not install SIGTERM handler: {}", e);
            }
        }
    });

    // SIGHUP — graceful restart/shutdown. The daemon exits cleanly (0) and a
    // supervisor (or the next CLI invocation) starts a fresh process that
    // reloads config/soul/memory/skills. This is not a live hot reload.
    let shutdown_hup = shutdown.clone();
    let shutdown_notify_hup = shutdown_notify.clone();
    let _hup_handle = tokio::spawn(async move {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup()) {
            Ok(mut sig) => loop {
                sig.recv().await;
                eprintln!("\nReceived SIGHUP, shutting down for restart...");
                shutdown_hup.store(true, Ordering::SeqCst);
                shutdown_notify_hup.notify_one();
            },
            Err(e) => {
                eprintln!("Warning: could not install SIGHUP handler: {}", e);
            }
        }
    });

    // Listen on Unix socket
    let listener = UnixListener::bind(&sock_path)
        .with_context(|| format!("binding socket {}", sock_path.display()))?;
    // Restrict the socket to its owner. The daemon carries the user's API key
    // and filesystem access, so any other local user must not be able to
    // connect (send Chat/Shutdown requests) — the socket inherits the
    // process umask by default, which is often 0o002 (group-writable).
    if let Err(e) = restrict_socket_perms(&sock_path) {
        let _ = std::fs::remove_file(&sock_path);
        return Err(e);
    }

    // Write PID file only after the listener is bound and locked down; the
    // cleanup guard covers any later error paths.
    let pid = std::process::id();
    if let Err(e) = home::write_private_file(&pid_file, pid.to_string().as_bytes()) {
        let _ = std::fs::remove_file(&sock_path);
        return Err(anyhow::Error::new(e))
            .with_context(|| format!("writing PID file {}", pid_file.display()));
    }
    let mut cleanup_guard = CleanupGuard::new(sock_path.clone(), pid_file.clone());

    let idle_timeout =
        Duration::from_secs(idle_timeout_mins.unwrap_or(DEFAULT_IDLE_TIMEOUT_MINS) * 60);
    let state = Arc::new(DaemonState {
        started_at: Instant::now(),
        idle_timeout,
        model,
        mcp_servers,
    });

    eprintln!("Daemon ready on {}", sock_path.display());
    eprintln!("  Model: {}", state.model);
    eprintln!("  MCP servers: {:?}", state.mcp_servers);

    // The single AgentSession lives in a slot so the accept loop owns it and
    // connection tasks borrow it per turn. A None slot means a turn is in
    // flight.
    let agent_slot: Arc<AsyncMutex<Option<AgentSession>>> = Arc::new(AsyncMutex::new(Some(agent)));

    // Main accept loop
    let mut last_activity = Instant::now();
    let mut tasks: JoinSet<()> = JoinSet::new();

    loop {
        // Reap finished connection tasks and count their activity.
        while let Some(res) = tasks.try_join_next() {
            if let Err(e) = res {
                eprintln!("Warning: connection task failed: {}", e);
            }
            last_activity = Instant::now();
        }

        // Check shutdown signal (SIGINT/SIGTERM/SIGHUP/Socket Shutdown)
        if shutdown.load(Ordering::SeqCst) {
            break;
        }

        // Check idle timeout (not while a connection is active)
        if tasks.is_empty() && last_activity.elapsed() > state.idle_timeout {
            eprintln!(
                "Idle timeout reached ({} min), shutting down.",
                state.idle_timeout.as_secs() / 60
            );
            break;
        }

        // Accept with timeout so we can check shutdown/idle periodically.
        // The shutdown_notify branch wakes us up immediately on signal receipt.
        tokio::select! {
            result = listener.accept() => {
                match result {
                    Ok((stream, _addr)) => {
                        last_activity = Instant::now();
                        let slot = agent_slot.clone();
                        let conn_state = state.clone();
                        let conn_shutdown = shutdown.clone();
                        let conn_notify = shutdown_notify.clone();
                        tasks.spawn(async move {
                            handle_connection(
                                stream,
                                slot,
                                conn_state,
                                conn_shutdown,
                                conn_notify,
                            )
                            .await;
                        });
                    }
                    Err(e) => {
                        eprintln!("Error accepting connection: {}", e);
                    }
                }
            }
            _ = tokio::time::sleep(Duration::from_secs(IDLE_CHECK_INTERVAL_SECS)) => {
                // Just loop around and check shutdown/idle
            }
            _ = shutdown_notify.notified() => {
                // Signal received — loop will check shutdown flag and break
            }
        }
    }

    // Graceful shutdown: stop accepting connections, drain in-flight
    // connections (bounded), and only then remove our socket/PID files. The
    // cleanup guard still covers early errors; deferring the explicit cleanup
    // until after shutdown work means a restart cannot see a missing socket
    // while the old process still holds the spawn lock.
    eprintln!("Shutting down daemon...");
    drop(listener);

    let drain = async {
        while let Some(res) = tasks.join_next().await {
            if let Err(e) = res {
                eprintln!("Warning: connection task failed: {}", e);
            }
        }
    };
    if tokio::time::timeout(SHUTDOWN_DRAIN_TIMEOUT, drain)
        .await
        .is_err()
    {
        eprintln!("Warning: aborting in-flight connections during shutdown");
        tasks.abort_all();
        while tasks.join_next().await.is_some() {}
    }

    let agent = agent_slot.lock().await.take();
    if let Some(mut agent) = agent {
        agent.shutdown_mcp().await;
        // Generate exit summary
        if agent.config.summarize_on_exit() && crate::summary::should_summarize(&agent.messages) {
            eprintln!("  Generating session summary...");
            match tokio::time::timeout(
                Duration::from_secs(10),
                crate::summary::generate_session_summary(&agent.client, &agent.messages),
            )
            .await
            {
                Ok(Ok(summary_text)) if !summary_text.is_empty() => {
                    if let Err(e) = agent
                        .memory
                        .add_memory(format!("session_summary\n{}", summary_text))
                    {
                        eprintln!("Warning: Failed to save summary: {}", e);
                    }
                }
                _ => {
                    let fallback = crate::summary::fallback_summary(&agent.messages);
                    let _ = agent
                        .memory
                        .add_memory(format!("session_summary\n{}", fallback));
                }
            }
        }

        // Save knowledge store on exit
        if let Err(e) = agent.kstore.save() {
            eprintln!("Warning: Failed to save knowledge store: {}", e);
        }
    } else {
        eprintln!("Warning: agent session unavailable during shutdown; skipping cleanup");
    }

    // Remove socket/PID files last, immediately before returning, so callers
    // waiting for the daemon to stop do not race the still-held spawn lock.
    cleanup_guard.cleanup();

    Ok(())
}

/// Write a single event as a JSONL line with a per-event timeout.
async fn write_event<W: AsyncWrite + Unpin>(writer: &mut W, event: &Event) -> std::io::Result<()> {
    let jsonl = event
        .to_jsonl()
        .map_err(|e| std::io::Error::other(e.to_string()))?;
    let line = format!("{}\n", jsonl);
    match tokio::time::timeout(EVENT_WRITE_TIMEOUT, writer.write_all(line.as_bytes())).await {
        Ok(Ok(())) => Ok(()),
        Ok(Err(e)) => Err(e),
        Err(_) => Err(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            "timed out writing event to client",
        )),
    }
}

/// Restore per-request overrides on the agent after a daemon chat turn.
fn restore_agent_overrides(
    agent: &mut AgentSession,
    prev_system_override: &Option<String>,
    prev_no_stream: bool,
    prev_no_tools: bool,
    prev_model: Option<&str>,
    prev_api_context_size: Option<u64>,
) {
    agent.system_override = prev_system_override.clone();
    agent.no_stream = prev_no_stream;
    agent.no_tools = prev_no_tools;
    if let Some(prev_model) = prev_model {
        let _ = agent.switch_model(prev_model);
    }
    agent.set_api_context_size(prev_api_context_size);
}

/// Build the token-usage event for a completed daemon chat turn.
fn usage_event_for(agent: &AgentSession) -> Event {
    let est = agent.estimated_context_tokens();
    let budget = agent.context_budget();
    match agent.last_usage() {
        Some(u) => Event::Usage {
            prompt_tokens: u.prompt_tokens,
            completion_tokens: u.completion_tokens,
            total_tokens: u.total_tokens,
            estimated_context_tokens: est,
            model: agent.resolved.model.clone(),
            context_budget: budget,
        },
        None => Event::Usage {
            prompt_tokens: est,
            completion_tokens: 0,
            total_tokens: 0,
            estimated_context_tokens: est,
            model: agent.resolved.model.clone(),
            context_budget: budget,
        },
    }
}

/// Terminal events for a successful daemon chat turn, ordered so clients see
/// the Usage event before the stream-terminating Done event.
fn completion_events(usage: Event) -> [Event; 2] {
    [usage, Event::Done]
}

/// Handle a single client connection.
async fn handle_connection(
    stream: tokio::net::UnixStream,
    agent_slot: Arc<AsyncMutex<Option<AgentSession>>>,
    state: Arc<DaemonState>,
    shutdown: Arc<AtomicBool>,
    shutdown_notify: Arc<tokio::sync::Notify>,
) {
    let (reader, mut writer) = stream.into_split();
    let mut reader = BufReader::new(reader);
    let mut line = String::new();

    // Read one request line (bounded so a silent client can't hold a task
    // forever).
    line.clear();
    match tokio::time::timeout(REQUEST_READ_TIMEOUT, reader.read_line(&mut line)).await {
        Ok(Ok(0)) => return, // EOF
        Ok(Ok(_)) => {}
        Ok(Err(e)) => {
            eprintln!("Error reading from client: {}", e);
            return;
        }
        Err(_) => {
            eprintln!("Timed out reading request from client");
            return;
        }
    }

    let request = match Request::from_jsonl(line.trim()) {
        Ok(req) => req,
        Err(e) => {
            let err_event = Event::Error {
                message: format!("Invalid request: {}", e),
            };
            let _ = write_event(&mut writer, &err_event).await;
            return;
        }
    };

    match request {
        Request::Chat {
            prompt,
            model,
            system,
            no_stream,
            no_tools,
            cwd,
        } => {
            // Take the agent for this turn. If it is already taken another
            // Chat turn is in flight; reject immediately.
            let taken = { agent_slot.lock().await.take() };
            let Some(mut agent) = taken else {
                let _ = write_event(
                    &mut writer,
                    &Event::Error {
                        message: "daemon is busy (turn in progress)".to_string(),
                    },
                )
                .await;
                return;
            };

            // Adopt the client's working directory for this request. The
            // daemon outlives the client that spawned it, so its process CWD
            // is wherever it happened to be started — without this, relative
            // paths in tool calls resolve against the wrong directory (and
            // fail the allowed-paths check when that directory is gone or
            // outside the sandbox). Only one Chat turn runs at a time, so a
            // process-wide chdir per request is safe.
            if let Some(ref dir) = cwd
                && let Err(e) = std::env::set_current_dir(dir)
            {
                let message = format!("Failed to change working directory to '{}': {}", dir, e);
                *agent_slot.lock().await = Some(agent);
                let _ = write_event(&mut writer, &Event::Error { message }).await;
                return;
            }

            // Capture overrides before any request-specific mutation so every
            // error path can restore the agent.
            let prev_system_override = agent.system_override.clone();
            let prev_no_stream = agent.no_stream;
            let prev_no_tools = agent.no_tools;
            let prev_api_context_size = agent.api_context_size();

            // Switch model first so the rebuilt system prompt reflects the
            // request's model in its Context Model line. Save the previous
            // model for restoration after the turn.
            let prev_model = if let Some(new_model) = model {
                let prev = agent.resolved.model.clone();
                if let Err(e) = agent.switch_model(&new_model) {
                    restore_agent_overrides(
                        &mut agent,
                        &prev_system_override,
                        prev_no_stream,
                        prev_no_tools,
                        None,
                        prev_api_context_size,
                    );
                    *agent_slot.lock().await = Some(agent);
                    let _ = write_event(
                        &mut writer,
                        &Event::Error {
                            message: format!("Failed to switch model: {}", e),
                        },
                    )
                    .await;
                    return;
                }
                Some(prev)
            } else {
                None
            };

            // For stateless per-request behavior (matching inline -p mode),
            // we reset the agent's messages to just the system prompt for each
            // request. This ensures no history bleed between independent -p
            // calls. Build the system prompt fresh for this request after the
            // model switch (unless the caller supplied an explicit `-s`).
            let system_prompt = if let Some(sys_prompt) = system {
                sys_prompt
            } else {
                prompt::build_system_prompt_with_model(
                    &agent.soul,
                    &agent.memory,
                    &agent.kstore,
                    &agent.skills,
                    &agent.config,
                    &agent.resolved.model,
                )
            };

            // Reset messages to just the system prompt for stateless operation
            agent.messages = vec![Message::system(&system_prompt)];
            agent.tool_cache.invalidate();

            // Pin the request's system prompt for this turn so tool-triggered
            // prompt refreshes do not overwrite it; restored after the turn.
            agent.system_override = Some(system_prompt);

            // Apply overrides
            agent.no_stream = no_stream;
            agent.no_tools = no_tools;

            // Spawn the turn and stream events to the client as they arrive.
            // On spawn failure the agent is handed back so it is never lost.
            let (handle, mut rx) = match agent.chat_events_spawned_recover(&prompt) {
                Ok(pair) => pair,
                Err(failure) => {
                    let (mut returned, e) = *failure;
                    restore_agent_overrides(
                        &mut returned,
                        &prev_system_override,
                        prev_no_stream,
                        prev_no_tools,
                        prev_model.as_deref(),
                        prev_api_context_size,
                    );
                    *agent_slot.lock().await = Some(returned);
                    let _ = write_event(
                        &mut writer,
                        &Event::Error {
                            message: format!("Chat error: {}", e),
                        },
                    )
                    .await;
                    return;
                }
            };

            let mut client_connected = true;
            let mut saw_error = false;
            while let Some(event) = rx.recv().await {
                // Suppress Done while forwarding: it is re-emitted after the
                // Usage event once the turn returns. Error is tracked so a
                // failed turn is not followed by Usage/Done.
                match &event {
                    Event::Done => continue,
                    Event::Error { .. } => saw_error = true,
                    _ => {}
                }
                // Keep draining the event channel even after a client
                // disconnects so the agent task can finish and return the
                // session.
                if client_connected && write_event(&mut writer, &event).await.is_err() {
                    client_connected = false;
                }
            }

            match handle.await {
                Ok(Ok(mut returned)) => {
                    // Report this turn's token usage before Done, then restore
                    // the agent's pre-request state. On a failed turn the
                    // forwarded Error is terminal; do not emit Usage/Done.
                    if client_connected && !saw_error {
                        let usage_event = usage_event_for(&returned);
                        for event in completion_events(usage_event) {
                            let _ = write_event(&mut writer, &event).await;
                        }
                    }
                    restore_agent_overrides(
                        &mut returned,
                        &prev_system_override,
                        prev_no_stream,
                        prev_no_tools,
                        prev_model.as_deref(),
                        prev_api_context_size,
                    );
                    *agent_slot.lock().await = Some(returned);
                }
                Ok(Err(e)) => {
                    // The spawned task normally returns Ok(agent); an inner
                    // error means the agent was lost. Report it and leave the
                    // slot empty (busy) rather than silently succeeding.
                    eprintln!("Daemon chat task failed: {}", e);
                    if client_connected {
                        let _ = write_event(
                            &mut writer,
                            &Event::Error {
                                message: format!("Chat task error: {}", e),
                            },
                        )
                        .await;
                    }
                }
                Err(join_err) => {
                    eprintln!("Daemon chat task join error: {}", join_err);
                    if client_connected {
                        let _ = write_event(
                            &mut writer,
                            &Event::Error {
                                message: "Chat task failed".to_string(),
                            },
                        )
                        .await;
                    }
                }
            }
        }
        Request::Ping => {
            // Respond immediately without touching the agent lock so a busy
            // turn cannot make liveness probes hang.
            let _ = write_event(&mut writer, &Event::Pong).await;
        }
        Request::Status => {
            // Respond from cached daemon info without touching the agent lock.
            let event = Event::StatusInfo {
                model: state.model.clone(),
                mcp_servers: state.mcp_servers.clone(),
                uptime_secs: state.started_at.elapsed().as_secs(),
            };
            let _ = write_event(&mut writer, &event).await;
        }
        Request::Shutdown => {
            let _ = write_event(&mut writer, &Event::Done).await;
            // Set the shutdown flag and notify the main loop so it exits cleanly
            // (runs cleanup, MCP shutdown, session summary, etc.)
            eprintln!("Shutdown requested via socket.");
            shutdown.store(true, Ordering::SeqCst);
            shutdown_notify.notify_one();
        }
    }
}

// ── Client functions ────────────────────────────────────────────

/// Try to connect to a running daemon. Returns the UnixStream if successful.
pub async fn connect() -> Result<tokio::net::UnixStream> {
    let sock_path = socket_path();
    tokio::net::UnixStream::connect(&sock_path)
        .await
        .with_context(|| format!("connecting to daemon socket {}", sock_path.display()))
}

/// Send a request to the daemon and collect all response events.
pub async fn send_request(request: &Request) -> Result<Vec<Event>> {
    tokio::time::timeout(SEND_REQUEST_TIMEOUT, send_request_inner(request))
        .await
        .map_err(|_| {
            anyhow::anyhow!(
                "timed out talking to daemon after {}s",
                SEND_REQUEST_TIMEOUT.as_secs()
            )
        })?
}

async fn send_request_inner(request: &Request) -> Result<Vec<Event>> {
    let mut stream = connect().await?;
    let jsonl = request.to_jsonl()?;
    stream
        .write_all(format!("{}\n", jsonl).as_bytes())
        .await
        .context("sending request to daemon")?;
    stream
        .shutdown()
        .await
        .context("shutting down write side of daemon connection")?;

    let mut events = Vec::new();
    let reader = BufReader::new(stream);
    let mut lines = reader.lines();
    while let Some(line) = lines
        .next_line()
        .await
        .context("reading response from daemon")?
    {
        let line = line.trim().to_string();
        if line.is_empty() {
            continue;
        }
        match Event::from_jsonl(&line) {
            Ok(event) => events.push(event),
            Err(e) => {
                eprintln!(
                    "Warning: failed to parse event from daemon: {} (line: {})",
                    e, line
                );
            }
        }
    }
    Ok(events)
}

/// Check if the daemon is running by trying to ping it.
///
/// The whole probe (connect, write, shutdown, read one line) is bounded by
/// [`IS_RUNNING_TIMEOUT`] so a stale/hung socket cannot hang CLI startup or
/// `wait_for_socket` past its deadline.
pub async fn is_running() -> bool {
    tokio::time::timeout(IS_RUNNING_TIMEOUT, is_running_inner())
        .await
        .unwrap_or(false)
}

async fn is_running_inner() -> bool {
    let Ok(mut stream) = connect().await else {
        return false;
    };
    let ping = Request::Ping;
    let Ok(jsonl) = ping.to_jsonl() else {
        return false;
    };
    if stream
        .write_all(format!("{}\n", jsonl).as_bytes())
        .await
        .is_err()
        || stream.shutdown().await.is_err()
    {
        return false;
    }
    let reader = BufReader::new(stream);
    let mut lines = reader.lines();
    if let Ok(Some(line)) = lines.next_line().await
        && let Ok(Event::Pong) = Event::from_jsonl(line.trim())
    {
        return true;
    }
    false
}

/// Read the 4-byte big-endian PID from `read_fd`, waiting at most
/// `timeout_ms` milliseconds for data to become available.
#[cfg(unix)]
fn read_pid_with_timeout(read_fd: std::os::fd::RawFd, timeout_ms: i32) -> Option<u32> {
    let mut pfd = libc::pollfd {
        fd: read_fd,
        events: libc::POLLIN,
        revents: 0,
    };
    let mut waited = 0;
    loop {
        let rc = unsafe { libc::poll(&mut pfd, 1, 100) };
        if rc < 0 {
            if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return None;
        }
        if rc > 0 {
            break;
        }
        waited += 100;
        if waited >= timeout_ms {
            return None;
        }
    }
    let mut buf = [0u8; 4];
    let mut got = 0;
    while got < 4 {
        let n = unsafe {
            libc::read(
                read_fd,
                buf[got..].as_mut_ptr() as *mut libc::c_void,
                4 - got,
            )
        };
        if n <= 0 {
            if n < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return None;
        }
        got += n as usize;
    }
    Some(u32::from_be_bytes(buf))
}

/// Acquire the advisory spawn lock (`~/.enchanter/daemon.lock`) without
/// blocking. The returned FD has FD_CLOEXEC cleared so the daemon grandchild
/// inherits it across execv; the daemon then marks it close-on-exec (via
/// [`mark_lock_fd_cloexec`]) so its own children do not inherit the lock.
#[cfg(unix)]
fn acquire_daemon_lock() -> Result<std::os::fd::OwnedFd> {
    use std::os::fd::{AsRawFd, OwnedFd};
    use std::os::unix::fs::OpenOptionsExt;

    let path = lock_path();
    let file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .mode(0o600)
        .open(&path)
        .with_context(|| format!("opening daemon lock file {}", path.display()))?;
    let fd: OwnedFd = file.into();
    let rc = unsafe { libc::flock(fd.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::EWOULDBLOCK) {
            anyhow::bail!(
                "Daemon is already running (lock {} is held)",
                path.display()
            );
        }
        return Err(anyhow::Error::new(err))
            .with_context(|| format!("locking daemon lock file {}", path.display()));
    }
    let flags = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GETFD) };
    if flags < 0 {
        let err = std::io::Error::last_os_error();
        return Err(anyhow::Error::new(err))
            .with_context(|| format!("reading FD flags for {}", path.display()));
    }
    if unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_SETFD, flags & !libc::FD_CLOEXEC) } < 0 {
        let err = std::io::Error::last_os_error();
        return Err(anyhow::Error::new(err))
            .with_context(|| format!("clearing FD_CLOEXEC for {}", path.display()));
    }
    Ok(fd)
}

/// Mark the inherited daemon spawn-lock FD close-on-exec so MCP servers and
/// exec'd tool children do not inherit the lock. The daemon must keep the FD
/// open for its own lifetime (the lock is released only on process exit), so
/// this only sets FD_CLOEXEC and never closes the descriptor. Invalid negative
/// descriptors and fcntl errors are ignored.
pub fn mark_lock_fd_cloexec(fd: Option<i32>) {
    let Some(fd) = fd.filter(|fd| *fd >= 0) else {
        return;
    };
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
    if flags < 0 {
        return;
    }
    let _ = unsafe { libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) };
}

/// Start the daemon as a background process. Returns the daemon PID.
///
/// Uses the classic Unix double-fork pattern to properly detach from the
/// terminal: fork → setsid → fork → exec. This ensures the daemon:
/// - Is not a process group leader (can't reacquire a controlling terminal)
/// - Is in its own session (immune to SIGHUP from terminal exit)
/// - Has no controlling terminal
///
/// Concurrent starts are serialized with an advisory lock file held by the
/// spawned daemon for its lifetime.
pub fn spawn_daemon(idle_timeout_mins: Option<u64>) -> Result<u32> {
    let exe = std::env::current_exe().context("finding current executable")?;

    // Serialize spawns; also refuse if a daemon already holds the lock.
    let lock_fd = acquire_daemon_lock()?;
    let lock_fd_num = {
        use std::os::fd::AsRawFd;
        lock_fd.as_raw_fd()
    };

    // Check for a live daemon before touching any existing socket/PID files.
    // Only stale files (connect fails) are removed.
    let sock = socket_path();
    let pid_file = pid_path();
    if sock.exists() {
        match std::os::unix::net::UnixStream::connect(&sock) {
            Ok(stream) => {
                drop(stream);
                anyhow::bail!(
                    "Daemon is already running (socket {} is active)",
                    sock.display()
                );
            }
            Err(_) => {
                // Stale socket — clean it (and its PID file) up.
                let _ = std::fs::remove_file(&sock);
                if pid_file.exists() {
                    let _ = std::fs::remove_file(&pid_file);
                }
            }
        }
    } else if pid_file.exists() {
        // No socket and we hold the spawn lock: the PID file is stale.
        let _ = std::fs::remove_file(&pid_file);
    }

    // ── Prepare everything BEFORE forking (async-signal-safe constraints) ──

    // Build the argument list ahead of time. Foreground intent is passed via
    // argv (not a mutated environment variable after fork, which is unsafe in
    // a multi-threaded process).
    let mut args: Vec<String> = Vec::new();
    if let Some(mins) = idle_timeout_mins {
        args.push(format!("--idle-timeout={}", mins));
    }
    args.push(format!("--daemon-lock-fd={}", lock_fd_num));
    args.push("--daemon-foreground".to_string());
    args.push("daemon".to_string());
    args.push("start".to_string());

    // Convert to C strings before forking (allocation is not async-signal-safe)
    let exe_cstr = std::ffi::CString::new(exe.to_string_lossy().into_owned())
        .context("converting exe path to C string")?;
    let mut c_args: Vec<std::ffi::CString> = vec![exe_cstr.clone()];
    for arg in &args {
        c_args.push(
            std::ffi::CString::new(arg.as_str()).context("converting daemon arg to C string")?,
        );
    }
    let mut argv: Vec<*const libc::c_char> = c_args.iter().map(|s| s.as_ptr()).collect();
    argv.push(std::ptr::null());

    // Create a pipe so the grandchild can report its PID back to us
    let mut pipe_fds: [std::os::fd::RawFd; 2] = [0, 0];
    unsafe {
        if libc::pipe(pipe_fds.as_mut_ptr()) != 0 {
            let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            return Err(anyhow::anyhow!(
                "failed to create pipe for daemon PID: errno {}",
                errno
            ));
        }
    }
    let (read_fd, write_fd) = (pipe_fds[0], pipe_fds[1]);

    // ── First fork ──
    let first_pid = unsafe { libc::fork() };
    if first_pid < 0 {
        unsafe {
            libc::close(read_fd);
            libc::close(write_fd);
        }
        return Err(anyhow::anyhow!("first fork failed"));
    }

    if first_pid > 0 {
        // ── Original caller (parent) ──
        // Close our copy of the lock FD; the grandchild inherits the lock.
        drop(lock_fd);

        // Wait for the grandchild's PID via pipe (bounded), then return.
        unsafe {
            libc::close(write_fd);
        }

        let daemon_pid = read_pid_with_timeout(read_fd, PID_REPORT_TIMEOUT_MS);
        unsafe {
            libc::close(read_fd);
        }

        let result = if let Some(daemon_pid) = daemon_pid {
            // Reap the intermediate child (first fork child)
            unsafe {
                libc::waitpid(first_pid, std::ptr::null_mut(), 0);
            }
            Ok(daemon_pid)
        } else {
            unsafe {
                libc::waitpid(first_pid, std::ptr::null_mut(), 0);
            }
            Err(anyhow::anyhow!(
                "daemon failed to start: grandchild did not report PID"
            ))
        };
        return result;
    }

    // ── Intermediate child (first fork) ──
    // Close the read end — we don't need it.
    unsafe {
        libc::close(read_fd);
    }

    // Start a new session to detach from the controlling terminal.
    unsafe {
        if libc::setsid() < 0 {
            libc::_exit(1);
        }
    }

    // ── Second fork ──
    let second_pid = unsafe { libc::fork() };
    if second_pid < 0 {
        unsafe {
            libc::_exit(2);
        }
    }

    if second_pid > 0 {
        // Intermediate child: exit immediately. The grandchild is now orphaned
        // (adopted by init/systemd) and fully detached from any terminal.
        unsafe {
            libc::_exit(0);
        }
    }

    // ── Grandchild (actual daemon process) ──
    // Redirect stdin/stdout/stderr to /dev/null
    unsafe {
        let devnull = libc::open(c"/dev/null".as_ptr(), libc::O_RDWR);
        if devnull >= 0 {
            libc::dup2(devnull, 0); // stdin
            libc::dup2(devnull, 1); // stdout
            libc::dup2(devnull, 2); // stderr
            libc::close(devnull);
        }
        // Reset umask so the daemon can create files with any permissions
        libc::umask(0o022);
    }

    // Write our PID to the pipe so the original caller can read it
    let my_pid = unsafe { libc::getpid() };
    let pid_bytes = (my_pid as u32).to_be_bytes();
    unsafe {
        libc::write(write_fd, pid_bytes.as_ptr() as *const libc::c_void, 4);
        libc::close(write_fd);
    }

    // `lock_fd` is intentionally kept open across execv (FD_CLOEXEC cleared)
    // so the daemon process inherits and holds the spawn lock for its
    // lifetime. Its FD number is passed via --daemon-lock-fd so the daemon can
    // mark it close-on-exec before spawning any children.
    let _lock_fd = lock_fd;

    // Exec the enchanter binary as the daemon
    unsafe {
        libc::execv(exe_cstr.as_ptr(), argv.as_ptr());
        // If execv returns, it failed — no way to report error, just exit
        libc::_exit(3);
    }
}

/// Wait for the daemon socket to become available.
pub async fn wait_for_socket(timeout_secs: u64) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    loop {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let remaining = deadline.saturating_duration_since(now);
        let probe = async {
            if socket_path().exists() {
                // Give it a moment to start listening
                tokio::time::sleep(Duration::from_millis(100)).await;
                is_running().await
            } else {
                false
            }
        };
        if matches!(tokio::time::timeout(remaining, probe).await, Ok(true)) {
            return Ok(());
        }
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let sleep_for = Duration::from_millis(200).min(deadline.saturating_duration_since(now));
        tokio::time::sleep(sleep_for).await;
    }
    anyhow::bail!("Timed out waiting for daemon to start ({}s)", timeout_secs)
}

/// Returns true if `pid` is a live process.
#[cfg(unix)]
fn process_alive(pid: u32) -> bool {
    let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
    if rc == 0 {
        return true;
    }
    std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
}

/// Parse `/proc/<pid>/cmdline` NUL-separated bytes into arguments.
#[cfg(target_os = "linux")]
fn proc_cmdline_args(cmdline: &[u8]) -> Vec<String> {
    cmdline
        .split(|b| *b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| String::from_utf8_lossy(s).into_owned())
        .collect()
}

/// True when argv contains both the `daemon` and `start` subcommand tokens.
#[cfg(target_os = "linux")]
fn cmdline_has_daemon_start(args: &[String]) -> bool {
    args.iter().any(|a| a == "daemon") && args.iter().any(|a| a == "start")
}

/// True when a process name/executable looks like an enchanter binary.
#[cfg(target_os = "linux")]
fn name_looks_like_enchanter(name: &str) -> bool {
    name.to_ascii_lowercase().contains("enchanter")
}

/// Verify that `pid` belongs to an enchanter daemon before signaling it.
///
/// On Linux we require either a canonical `/proc/<pid>/exe` equal to this
/// executable, or a command line containing both `daemon` and `start` plus an
/// enchanter-looking process name/executable. A `/proc/<pid>/comm` substring
/// match alone is never sufficient (it would accept an unrelated process or
/// enchanter REPL). Other Unix platforms cannot verify ownership without extra
/// tooling, so we refuse to guess.
#[cfg(unix)]
fn pid_belongs_to_enchanter(pid: u32) -> bool {
    #[cfg(target_os = "linux")]
    {
        let proc_exe = std::fs::read_link(format!("/proc/{}/exe", pid))
            .ok()
            .and_then(|p| p.canonicalize().ok());
        if let Ok(current) = std::env::current_exe().and_then(|p| p.canonicalize())
            && proc_exe.as_ref() == Some(&current)
        {
            return true;
        }

        let args = std::fs::read(format!("/proc/{}/cmdline", pid))
            .map(|bytes| proc_cmdline_args(&bytes))
            .unwrap_or_default();
        if !cmdline_has_daemon_start(&args) {
            return false;
        }

        let comm_looks = std::fs::read_to_string(format!("/proc/{}/comm", pid))
            .ok()
            .is_some_and(|c| name_looks_like_enchanter(c.trim()));
        let exe_looks = proc_exe
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .is_some_and(name_looks_like_enchanter);
        let argv0_looks = args
            .first()
            .and_then(|a| Path::new(a).file_name())
            .and_then(|n| n.to_str())
            .is_some_and(name_looks_like_enchanter);
        comm_looks || exe_looks || argv0_looks
    }
    #[cfg(not(target_os = "linux"))]
    {
        // No portable libc-only way to verify process identity here; refuse
        // to signal rather than risk killing an unrelated process.
        let _ = pid;
        false
    }
}

/// Remove stale socket/PID files after the verified daemon process has died.
#[cfg(unix)]
fn remove_stale_daemon_files(sock: &Path, pid_file: &Path, pid: u32) {
    if let Ok(contents) = std::fs::read_to_string(pid_file)
        && pid_file_owned(&contents, pid)
    {
        let _ = std::fs::remove_file(sock);
        let _ = std::fs::remove_file(pid_file);
        return;
    }
    if !pid_file.exists() {
        // The verified process is gone and no PID file remains; any leftover
        // socket cannot belong to a live daemon.
        let _ = std::fs::remove_file(sock);
    }
}

/// Check whether the daemon has fully stopped within `timeout`: its socket is
/// gone AND (when the captured daemon PID is known) the process is no longer
/// alive, or otherwise the PID file is gone. Waiting for the process to exit
/// (not just file cleanup) prevents an immediate restart from racing the old
/// daemon's still-held spawn lock.
async fn wait_for_daemon_stopped(
    sock: &Path,
    pid_file: &Path,
    pid: Option<u32>,
    timeout: Duration,
) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        let socket_gone = !sock.exists();
        let pid_gone = match pid {
            Some(pid) => !process_alive(pid),
            None => !pid_file.exists(),
        };
        if socket_gone && pid_gone {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// Stop the daemon by sending a Shutdown request, falling back to a verified
/// SIGTERM of the PID in the PID file.
pub async fn stop_daemon() -> Result<()> {
    let sock = socket_path();
    let pid_file = pid_path();
    match send_request(&Request::Shutdown).await {
        Ok(_) => {
            // Capture the PID before waiting: the daemon removes the PID file
            // during final cleanup.
            let pid = std::fs::read_to_string(&pid_file)
                .ok()
                .and_then(|contents| contents.trim().parse::<u32>().ok());
            if wait_for_daemon_stopped(&sock, &pid_file, pid, STOP_WAIT_TIMEOUT).await {
                Ok(())
            } else {
                anyhow::bail!(
                    "Daemon acknowledged shutdown but did not stop within {}s (socket {} still present or process still running)",
                    STOP_WAIT_TIMEOUT.as_secs(),
                    sock.display()
                )
            }
        }
        Err(e) => {
            if !pid_file.exists() {
                anyhow::bail!(
                    "Could not stop daemon ({}); no PID file at {}",
                    e,
                    pid_file.display()
                );
            }
            let pid_str = std::fs::read_to_string(&pid_file)
                .with_context(|| format!("reading PID file {}", pid_file.display()))?;
            let pid: u32 = pid_str
                .trim()
                .parse()
                .with_context(|| format!("invalid PID in {}", pid_file.display()))?;
            if pid <= 1 || pid == std::process::id() {
                anyhow::bail!("Refusing to signal unsafe PID {}", pid);
            }
            if !pid_belongs_to_enchanter(pid) {
                anyhow::bail!(
                    "Refusing to signal PID {}: cannot verify it is an enchanter daemon process",
                    pid
                );
            }
            let rc = unsafe { libc::kill(pid as libc::pid_t, libc::SIGTERM) };
            if rc != 0 {
                let err = std::io::Error::last_os_error();
                anyhow::bail!("Failed to signal daemon PID {}: {}", pid, err);
            }
            let deadline = Instant::now() + STOP_WAIT_TIMEOUT;
            loop {
                if !process_alive(pid) {
                    remove_stale_daemon_files(&sock, &pid_file, pid);
                    return Ok(());
                }
                if Instant::now() >= deadline {
                    anyhow::bail!("Daemon (PID {}) did not exit after SIGTERM", pid);
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
    }
}

/// Print daemon status information.
pub async fn print_status() -> Result<()> {
    match send_request(&Request::Status).await {
        Ok(events) => {
            for event in events {
                match event {
                    Event::StatusInfo {
                        model,
                        mcp_servers,
                        uptime_secs,
                    } => {
                        println!("{}", "═══ DAEMON STATUS ═══".bright_cyan());
                        println!("  Model:       {}", model.bright_white());
                        println!("  MCP servers: {}", mcp_servers.join(", ").bright_white());
                        let mins = uptime_secs / 60;
                        let secs = uptime_secs % 60;
                        println!("  Uptime:      {}m {}s", mins, secs);
                        println!("  PID file:    {}", pid_path().display());
                        println!("  Socket:      {}", socket_path().display());
                    }
                    Event::Error { message } => {
                        eprintln!("{} {}", "Error:".red(), message);
                    }
                    _ => {}
                }
            }
            Ok(())
        }
        Err(e) => {
            println!("{}", "Daemon is not running.".dimmed());
            if socket_path().exists() {
                println!("  (stale socket found: {})", socket_path().display());
            }
            Err(e)
        }
    }
}

/// Run a chat request through the daemon, printing events to stdout.
/// Returns the final text response if available.
///
/// Errors are wrapped in [`DaemonChatError`] so callers can tell whether the
/// request was fully written before the failure (see
/// [`chat_request_was_sent`]). An `Event::Error` from the daemon is returned as
/// an error rather than being reported as success.
pub async fn chat_via_daemon(
    prompt: &str,
    model: Option<String>,
    system: Option<String>,
    no_stream: bool,
    no_tools: bool,
) -> Result<Option<String>> {
    let request = Request::Chat {
        prompt: prompt.to_string(),
        model,
        system,
        no_stream,
        no_tools,
        // Send our working directory so the daemon resolves relative tool
        // paths against the caller's directory, not its own spawn-time CWD.
        cwd: std::env::current_dir()
            .ok()
            .map(|p| p.to_string_lossy().into_owned()),
    };

    let jsonl = request
        .to_jsonl()
        .context("serializing chat request")
        .map_err(|e| chat_error(false, e))?;

    let mut stream = match tokio::time::timeout(CHAT_IO_TIMEOUT, connect()).await {
        Ok(Ok(stream)) => stream,
        Ok(Err(e)) => return Err(chat_error(false, e)),
        Err(_) => {
            return Err(chat_error(
                false,
                anyhow::anyhow!(
                    "timed out connecting to daemon after {}s",
                    CHAT_IO_TIMEOUT.as_secs()
                ),
            ));
        }
    };

    let write_result = tokio::time::timeout(CHAT_IO_TIMEOUT, async {
        stream
            .write_all(format!("{}\n", jsonl).as_bytes())
            .await
            .context("sending chat request to daemon")?;
        stream
            .shutdown()
            .await
            .context("shutting down write side of daemon connection")?;
        Ok::<(), anyhow::Error>(())
    })
    .await;
    match write_result {
        Ok(Ok(())) => {}
        Ok(Err(e)) => return Err(chat_error(false, e)),
        Err(_) => {
            return Err(chat_error(
                false,
                anyhow::anyhow!(
                    "timed out sending chat request to daemon after {}s",
                    CHAT_IO_TIMEOUT.as_secs()
                ),
            ));
        }
    }

    // From here on the request was fully written; any failure may have
    // happened after the daemon started executing the prompt.
    let mut full_response = String::new();
    let mut saw_done = false;
    let reader = BufReader::new(stream);
    let mut lines = reader.lines();

    loop {
        let next_line = match tokio::time::timeout(CHAT_EVENT_TIMEOUT, lines.next_line()).await {
            Ok(Ok(line)) => line,
            Ok(Err(e)) => {
                return Err(chat_error(
                    true,
                    anyhow::Error::new(e).context("reading response from daemon"),
                ));
            }
            Err(_) => {
                return Err(chat_error(
                    true,
                    anyhow::anyhow!(
                        "timed out waiting for daemon response after {}s",
                        CHAT_EVENT_TIMEOUT.as_secs()
                    ),
                ));
            }
        };
        let Some(line) = next_line else {
            break;
        };
        let line = line.trim().to_string();
        if line.is_empty() {
            continue;
        }
        match Event::from_jsonl(&line) {
            Ok(event) => match event {
                Event::Content { text } => {
                    print!("{}", text);
                    std::io::stdout().flush().ok();
                    full_response.push_str(&text);
                }
                Event::ToolCall {
                    name, arguments, ..
                } => {
                    let display_args: Value =
                        serde_json::from_str(&arguments).unwrap_or(Value::Null);
                    let short_args: String =
                        display_args.to_string().chars().take(80).collect();
                    println!(
                        "\n  {} {}({})",
                        "⚙".dimmed(),
                        name.bright_white(),
                        short_args.dimmed()
                    );
                }
                Event::ToolResult { content, .. }
                    // Optionally show tool output (truncated)
                    if !content.is_empty() =>
                {
                    let preview: String =
                        content.lines().take(3).collect::<Vec<_>>().join("\n");
                    let truncated = if content.lines().count() > 3 {
                        format!(
                            "{}\n  {}({} more lines)",
                            preview.dimmed(),
                            "↳".dimmed(),
                            content.lines().count() - 3
                        )
                    } else {
                        preview
                    };
                    println!("  {}", truncated);
                }
                Event::Compacted {
                    removed_messages,
                    budget_tokens,
                } => {
                    eprintln!(
                        "\n  {} Compacted {} earlier message(s) to stay within the context budget (~{} tokens).",
                        "⟡".dimmed(),
                        removed_messages,
                        budget_tokens
                    );
                }
                Event::Usage {
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    estimated_context_tokens: est,
                    model,
                    context_budget: budget,
                } => {
                    let budget = budget.or_else(|| crate::status_bar::model_context_size(&model));
                    let used = if total_tokens > 0 {
                        prompt_tokens + completion_tokens
                    } else {
                        est
                    };
                    let used_str = if total_tokens > 0 {
                        crate::status_bar::fmt_tokens(used)
                    } else {
                        format!("~{}", crate::status_bar::fmt_tokens(used))
                    };
                    let line = match budget {
                        Some(b) => format!(
                            "── tokens: {} / {} ({}%) ──",
                            used_str,
                            crate::status_bar::fmt_tokens(b),
                            ((used as f64 / b as f64) * 100.0).round() as u64
                        ),
                        None => format!(
                            "── tokens: {} (budget unknown for {}) ──",
                            used_str, model
                        ),
                    };
                    eprintln!("{}", line);
                }
                Event::Done => {
                    saw_done = true;
                    if !full_response.is_empty() {
                        println!(); // Trailing newline after content
                    }
                }
                Event::Error { message } => {
                    return Err(chat_error(true, anyhow::anyhow!("{}", message)));
                }
                _ => {}
            },
            Err(e) => {
                eprintln!("Warning: failed to parse event: {} (line: {})", e, line);
            }
        }
    }

    ensure_daemon_done(saw_done)?;

    if full_response.is_empty() {
        Ok(None)
    } else {
        Ok(Some(full_response))
    }
}

/// Ensure the daemon stream ended with an explicit `Event::Done`. A premature
/// EOF (daemon crash/restart) must fail rather than return partial output as
/// success. The error is marked as sent: the daemon may already have executed
/// the prompt.
fn ensure_daemon_done(saw_done: bool) -> Result<()> {
    if saw_done {
        Ok(())
    } else {
        Err(chat_error(
            true,
            anyhow::anyhow!("daemon closed connection before completion"),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn socket_path_is_under_home() {
        let path = socket_path();
        assert!(path.to_string_lossy().ends_with("sock"));
        assert!(path.to_string_lossy().contains(".enchanter"));
    }

    #[test]
    fn pid_path_is_under_home() {
        let path = pid_path();
        assert!(path.to_string_lossy().ends_with("daemon.pid"));
        assert!(path.to_string_lossy().contains(".enchanter"));
    }

    #[cfg(unix)]
    #[test]
    fn restrict_socket_perms_sets_0600() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("test.sock");
        std::fs::write(&sock, b"").unwrap();
        // Start permissive, then restrict.
        std::fs::set_permissions(&sock, std::fs::Permissions::from_mode(0o666)).unwrap();
        restrict_socket_perms(&sock).unwrap();
        let mode = std::fs::metadata(&sock).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600, "socket must be owner read/write only");
    }

    #[test]
    fn chat_error_classification_tracks_sent_flag() {
        let before = chat_error(false, anyhow::anyhow!("connect refused"));
        assert!(!chat_request_was_sent(&before));
        assert!(before.to_string().contains("connect refused"));
        let wrapped = before.downcast_ref::<DaemonChatError>().unwrap();
        assert!(!wrapped.sent);
        assert_eq!(wrapped.error.to_string(), "connect refused");

        let after = chat_error(true, anyhow::anyhow!("daemon error"));
        assert!(chat_request_was_sent(&after));

        // Unknown error shapes default to "sent" so callers never re-run.
        let plain = anyhow::anyhow!("something else");
        assert!(chat_request_was_sent(&plain));
    }

    #[test]
    fn pid_file_owned_matches_only_exact_pid() {
        assert!(pid_file_owned("1234\n", 1234));
        assert!(pid_file_owned(" 1234 ", 1234));
        assert!(!pid_file_owned("1234", 1235));
        assert!(!pid_file_owned("not-a-pid", 0));
        assert!(!pid_file_owned("", 0));
    }

    #[test]
    fn cleanup_owned_files_only_removes_when_pid_matches() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("sock");
        let pid_file = dir.path().join("daemon.pid");

        // Owned by a different PID: leave both files untouched.
        std::fs::write(&sock, b"").unwrap();
        std::fs::write(&pid_file, "424242").unwrap();
        cleanup_owned_files(&sock, &pid_file, 999999);
        assert!(sock.exists());
        assert!(pid_file.exists());

        // Owned by this PID: remove both files.
        cleanup_owned_files(&sock, &pid_file, 424242);
        assert!(!sock.exists());
        assert!(!pid_file.exists());

        // Missing PID file: do not remove the socket.
        std::fs::write(&sock, b"").unwrap();
        cleanup_owned_files(&sock, &pid_file, 424242);
        assert!(sock.exists());
    }

    #[test]
    fn ensure_daemon_done_requires_done_event() {
        assert!(ensure_daemon_done(true).is_ok());
        let err = ensure_daemon_done(false).unwrap_err();
        assert!(err.to_string().contains("before completion"));
        assert!(chat_request_was_sent(&err));
    }

    #[test]
    fn completion_events_orders_usage_before_done() {
        let usage = Event::Usage {
            prompt_tokens: 1,
            completion_tokens: 2,
            total_tokens: 3,
            estimated_context_tokens: 4,
            model: "test-model".to_string(),
            context_budget: Some(1000),
        };
        let events = completion_events(usage);
        assert!(matches!(events[0], Event::Usage { .. }));
        assert!(matches!(events[1], Event::Done));
    }

    #[cfg(unix)]
    #[test]
    fn mark_lock_fd_cloexec_sets_flag_without_closing_fd() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lock");
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        use std::os::fd::AsRawFd;
        let fd = file.as_raw_fd();
        // std::fs may open with O_CLOEXEC already; clear it to model the
        // inherited lock FD (which spawn_daemon deliberately leaves without
        // FD_CLOEXEC across execv).
        assert!(unsafe { libc::fcntl(fd, libc::F_SETFD, 0) } >= 0);
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
        assert!(flags >= 0);
        assert_eq!(flags & libc::FD_CLOEXEC, 0);

        mark_lock_fd_cloexec(Some(fd));
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
        assert!(flags >= 0);
        assert_ne!(flags & libc::FD_CLOEXEC, 0);
        // FD must still be valid/open (the lock stays held for daemon life).
        assert!(unsafe { libc::fcntl(fd, libc::F_GETFD) } >= 0);

        // Invalid descriptors are ignored without panicking.
        mark_lock_fd_cloexec(None);
        mark_lock_fd_cloexec(Some(-1));
        drop(file);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cmdline_and_name_helpers() {
        let args = proc_cmdline_args(b"enchanter\0--daemon-foreground\0daemon\0start\0");
        assert_eq!(
            args,
            vec![
                "enchanter".to_string(),
                "--daemon-foreground".to_string(),
                "daemon".to_string(),
                "start".to_string()
            ]
        );
        assert!(cmdline_has_daemon_start(&args));
        assert!(!cmdline_has_daemon_start(&[
            "enchanter".to_string(),
            "daemon".to_string()
        ]));
        assert!(!cmdline_has_daemon_start(&[
            "enchanter".to_string(),
            "start".to_string()
        ]));
        assert!(name_looks_like_enchanter("enchanter"));
        assert!(name_looks_like_enchanter("enchanterd"));
        assert!(!name_looks_like_enchanter("bash"));
    }

    #[tokio::test]
    async fn wait_for_daemon_stopped_checks_socket_and_pid() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("sock");
        let pid_file = dir.path().join("daemon.pid");
        std::fs::write(&pid_file, std::process::id().to_string()).unwrap();
        std::fs::write(&sock, b"").unwrap();
        assert!(
            !wait_for_daemon_stopped(
                &sock,
                &pid_file,
                Some(std::process::id()),
                Duration::from_millis(50)
            )
            .await
        );

        // Socket gone but our own live PID file remains: still not stopped.
        let _ = std::fs::remove_file(&sock);
        assert!(
            !wait_for_daemon_stopped(
                &sock,
                &pid_file,
                Some(std::process::id()),
                Duration::from_millis(50)
            )
            .await
        );

        // Even after the PID file is removed, a known live PID keeps the wait
        // active until the process actually exits.
        let _ = std::fs::remove_file(&pid_file);
        assert!(
            !wait_for_daemon_stopped(
                &sock,
                &pid_file,
                Some(std::process::id()),
                Duration::from_millis(50)
            )
            .await
        );
        // With no known PID, cleanup of the PID file completes the condition.
        assert!(wait_for_daemon_stopped(&sock, &pid_file, None, Duration::from_millis(50)).await);
    }

    #[cfg(unix)]
    #[test]
    fn read_pid_with_timeout_reads_be_pid() {
        let mut fds = [0 as libc::c_int; 2];
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        let (r, w) = (fds[0], fds[1]);
        let bytes = 0x0102_0304u32.to_be_bytes();
        assert_eq!(
            unsafe { libc::write(w, bytes.as_ptr() as *const libc::c_void, 4) },
            4
        );
        assert_eq!(read_pid_with_timeout(r, 1000), Some(0x0102_0304));
        unsafe {
            libc::close(r);
            libc::close(w);
        }

        // With no data and a short timeout, returns None instead of blocking.
        let mut fds2 = [0 as libc::c_int; 2];
        assert_eq!(unsafe { libc::pipe(fds2.as_mut_ptr()) }, 0);
        assert_eq!(read_pid_with_timeout(fds2[0], 150), None);
        unsafe {
            libc::close(fds2[0]);
            libc::close(fds2[1]);
        }
    }
}
