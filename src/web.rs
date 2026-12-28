//! Web chat UI — a local HTTP+SSE front end for one in-process AgentSession.
//!
//! `enchanter serve` hosts a single self-contained HTML page (no asset
//! pipeline, vanilla JS) backed by the same agent events the daemon and REPL
//! use (crate::protocol::Event), streamed to the browser as SSE.
//!
//! The web UI's shape (one page, status bar, streaming chat, collapsible tool
//! calls, model/session switchers) is informed by the web views in Claude Code
//! (claude-code web UI) and OpenCode (`opencode` TUI + web views); the
//! server-side design mirrors the REPL: one `Option<AgentSession>` guarded by a
//! mutex, taken for the duration of a turn and restored when it completes.
//!
//! Security: binds 127.0.0.1 by default and has no authentication. It is a
//! local development interface — do not expose the port publicly. When a
//! shared-secret token is configured (CLI `--token` or config `web.auth_token`),
//! all /api/* routes require `Authorization: Bearer <token>`. When no token is
//! configured (the default) behavior is unchanged.

use std::convert::Infallible;
use std::sync::Arc;

use anyhow::Result;
use colored::Colorize;
use futures_util::Stream;
use futures_util::StreamExt;
use serde_json::{Value, json};
use tokio::sync::{Mutex, broadcast, mpsc, oneshot};
use tokio_stream::wrappers::BroadcastStream;
use tokio_stream::wrappers::errors::BroadcastStreamRecvError;

use axum::Json;
use axum::Router;
use axum::extract::{Path, Query, Request, State};
use axum::http::{HeaderMap, Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};

use crate::agent::{AgentSession, SessionOptions};
use crate::api::TokenUsage;
use crate::config::{Config, ResolvedModel};
use crate::kstore::KnowledgeStore;
use crate::memory::MemoryStore;
use crate::protocol::{ApprovalDecision, Event};
use crate::session::{Session, SessionEntry};
use crate::skills::SkillsIndex;
use crate::soul::Soul;

/// Shared server state. The agent is `Option` so a turn can be taken out of
/// the mutex, run to completion, and be restored — the REPL's pattern. All
/// turn-lifecycle fields live in one `SessionState` guarded by one mutex, so
/// busy/agent/abort/approval transitions are atomic. Read-only endpoints fall
/// back to the cached snapshot so the UI's status poll never blocks.
struct WebState {
    config: Config,
    soul: Soul,
    memory: Mutex<MemoryStore>,
    kstore: Mutex<KnowledgeStore>,
    skills: SkillsIndex,
    resolved: Mutex<ResolvedModel>,
    session: Mutex<SessionState>,
    /// Last computed status snapshot, for endpoints that can't take the lock
    /// while a turn is streaming.
    snapshot: Mutex<Value>,
    /// Cached skills + MCP summaries, for /api/resources when the agent lock
    /// is held by a streaming turn.
    resources: Mutex<Value>,
    /// Optional shared secret for /api/* routes (`Authorization: Bearer`).
    /// Immutable after construction; None/Some("") = auth disabled.
    auth_token: Option<String>,
    /// Host passed to `enchanter serve --host` (used by Host/Origin checks).
    bind_host: String,
}

/// Turn lifecycle for the single in-process session.
struct SessionState {
    agent: Option<AgentSession>,
    busy: bool,
    abort: Option<oneshot::Sender<()>>,
    /// Tool-approval channel for the in-flight turn, if any. `Some` while a
    /// turn is running with `security.require_tool_approval` enabled; the
    /// agent task holds the receiving end and POST /api/tool/approve sends
    /// decisions here. The agent correlates each decision by `approval_id`,
    /// ignoring stale or duplicate replies.
    approval_tx: Option<mpsc::UnboundedSender<ApprovalDecision>>,
    /// `approval_id` of the tool approval currently awaited, if any.
    pending_approval: Option<String>,
}

impl SessionState {
    fn idle_agent_mut(&mut self) -> Result<&mut AgentSession, WebError> {
        if self.busy {
            return Err(WebError::new(
                StatusCode::CONFLICT,
                "a conversation is already in flight",
            ));
        }
        self.agent.as_mut().ok_or_else(|| {
            WebError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "agent unavailable — retry or restart the server",
            )
        })
    }
}

#[derive(serde::Deserialize)]
struct ChatReq {
    prompt: String,
}

/// Query-param fallback for the chat SSE endpoints. `EventSource` cannot set
/// the Authorization header, so the token is accepted via `?token=…` for
/// /api/chat and its retry/resume siblings. Tradeoff: the token appears in
/// request URLs (and thus server logs) — acceptable for localhost tooling.
#[derive(serde::Deserialize)]
struct TokenQuery {
    token: Option<String>,
}

#[derive(serde::Deserialize)]
struct ModelReq {
    name: String,
}

#[derive(serde::Deserialize)]
struct ResumeReq {
    session_id: String,
}

#[derive(serde::Deserialize)]
struct TitleReq {
    title: String,
}

#[derive(serde::Deserialize)]
struct ToolApproveReq {
    approval_id: String,
    approve: bool,
}

/// HTTP error that renders as a JSON `{ "error": ... }` response.
struct WebError {
    status: StatusCode,
    message: String,
}

impl WebError {
    fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }
}

impl From<anyhow::Error> for WebError {
    fn from(e: anyhow::Error) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
    }
}

impl IntoResponse for WebError {
    fn into_response(self) -> Response {
        (self.status, Json(json!({ "error": self.message }))).into_response()
    }
}

// ── Serve ─────────────────────────────────────────────────────

/// Format `host:port` for URLs and socket addresses, bracketing bare IPv6
/// literals (e.g. `::1` -> `[::1]:3005`); already-bracketed hosts pass through.
fn format_host_port(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{}]:{}", host, port)
    } else {
        format!("{}:{}", host, port)
    }
}

/// Compare two strings in constant time with respect to their contents.
/// A length mismatch returns false immediately.
fn constant_time_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    a.iter()
        .zip(b.iter())
        .fold(0u8, |acc, (x, y)| acc | (x ^ y))
        == 0
}

/// Run the web server until the process exits (or the listener fails).
#[expect(clippy::too_many_arguments)]
#[cfg_attr(not(unix), allow(unused_variables))]
pub async fn serve(
    agent: AgentSession,
    config: Config,
    soul: Soul,
    memory: MemoryStore,
    kstore: KnowledgeStore,
    skills: SkillsIndex,
    resolved: ResolvedModel,
    host: String,
    port: u16,
    no_browser: bool,
    auth_token: Option<String>,
) -> Result<()> {
    let model = agent.resolved.model.clone();
    let provider = short_provider(&agent.resolved.base_url);
    let tool_count = agent.info().tool_count;

    println!();
    println!(
        "{} Enchanter web UI v{}",
        "⟡".bright_magenta().bold(),
        env!("CARGO_PKG_VERSION")
    );
    let display_addr = format_host_port(&host, port);
    println!(
        "  {} http://{}  {}",
        "URL:".dimmed(),
        display_addr,
        "(Ctrl+C to stop)".dimmed()
    );
    println!(
        "  {} model={} | provider={} | tools={}",
        "↳".dimmed(),
        model.bright_white(),
        provider,
        tool_count
    );
    let auth_enabled = auth_token
        .as_ref()
        .map(|t| !t.trim().is_empty())
        .unwrap_or(false);
    let bind_norm = host
        .trim()
        .trim_matches(|c| c == '[' || c == ']')
        .to_ascii_lowercase();
    let bind_is_loopback = matches!(bind_norm.as_str(), "localhost" | "127.0.0.1" | "::1");
    if !bind_is_loopback && !auth_enabled {
        anyhow::bail!(
            "Refusing to bind non-loopback host '{}' without a web auth token. Pass --token or configure web.auth_token.",
            host
        );
    }
    if auth_enabled {
        println!(
            "  {} {}",
            "Auth:".dimmed(),
            "enabled (Authorization: Bearer <token>)".green()
        );
    } else {
        println!(
            "{} No authentication — local development only. Do not expose publicly.",
            "Warning:".yellow()
        );
    }
    println!();

    #[cfg(unix)]
    if !no_browser {
        let url = format!("http://{}/", format_host_port(&host, port));
        if std::env::consts::OS == "macos" {
            let _ = std::process::Command::new("open").arg(&url).spawn();
        } else if std::env::var("DISPLAY")
            .map(|d| !d.is_empty())
            .unwrap_or(false)
        {
            let _ = std::process::Command::new("xdg-open").arg(&url).spawn();
        }
    }

    let skills_json: Vec<Value> = skills
        .skills
        .iter()
        .map(|s| {
            json!({
                "name": s.name,
                "category": s.category,
                "description": s.description,
            })
        })
        .collect();

    let state = Arc::new(WebState {
        config,
        soul,
        memory: Mutex::new(memory),
        kstore: Mutex::new(kstore),
        skills,
        resolved: Mutex::new(resolved),
        session: Mutex::new(SessionState {
            agent: Some(agent),
            busy: false,
            abort: None,
            approval_tx: None,
            pending_approval: None,
        }),
        snapshot: Mutex::new(Value::Null),
        resources: Mutex::new(json!({ "skills": skills_json, "mcp": [] })),
        auth_token,
        bind_host: host.clone(),
    });

    let app = router(state);
    let addr = format_host_port(&host, port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    eprintln!("{} Serving on http://{}", "✓".green(), addr);
    axum::serve(listener, app).await?;
    Ok(())
}

/// Extract just the hostname from a Host header value or authority string
/// (strips port and IPv6 brackets, lowercases).
fn host_only(raw_authority: &str) -> Option<String> {
    let raw = raw_authority.trim();
    if raw.is_empty() {
        return None;
    }
    let host = if let Some(rest) = raw.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        raw.split(':').next().unwrap_or("")
    };
    let host = host.trim().to_ascii_lowercase();
    if host.is_empty() { None } else { Some(host) }
}

/// Extract the lowercased `host[:port]` authority from an Origin header
/// (`scheme://authority[/...]`). Returns None for "null" or malformed origins.
fn origin_authority(origin: &str) -> Option<String> {
    let (_, rest) = origin.split_once("://")?;
    let authority = rest.split('/').next().unwrap_or("");
    let authority = authority
        .rsplit_once('@')
        .map(|(_, a)| a)
        .unwrap_or(authority);
    let authority = authority.trim().to_ascii_lowercase();
    if authority.is_empty() {
        None
    } else {
        Some(authority)
    }
}

fn host_is_allowed(state: &WebState, host_name: &str) -> bool {
    if matches!(host_name, "localhost" | "127.0.0.1" | "::1") {
        return true;
    }
    let bind = state
        .bind_host
        .trim()
        .trim_matches(|c| c == '[' || c == ']')
        .to_ascii_lowercase();
    if matches!(bind.as_str(), "0.0.0.0" | "::" | "") {
        // Wildcard bind is only allowed with auth enabled (checked at startup);
        // allow LAN hostnames/IPs when a token is required on every /api/* call.
        return auth_enabled(state);
    }
    host_name == bind
}

/// Middleware: reject missing/foreign Host headers, cross-site requests
/// (Sec-Fetch-Site), and cross-origin requests whose Origin authority differs
/// from the Host header. Protects against DNS rebinding and CSRF.
///
/// State-changing methods (POST/PUT/PATCH/DELETE) must additionally carry a
/// same-origin signal: a valid Origin matching Host, `Sec-Fetch-Site:
/// same-origin|none`, or an `application/json` Content-Type (cross-origin
/// JSON triggers a CORS preflight, so browsers cannot send it without the
/// server's consent). Requests with none of these are rejected.
async fn host_origin_guard(
    State(state): State<Arc<WebState>>,
    request: Request,
    next: Next,
) -> Response {
    let method = request.method().clone();
    let headers = request.headers();
    let Some(host_header) = headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(|v| v.trim().to_ascii_lowercase())
        .filter(|v| !v.is_empty())
    else {
        return WebError::new(StatusCode::BAD_REQUEST, "missing Host header").into_response();
    };
    let Some(host_name) = host_only(&host_header) else {
        return WebError::new(StatusCode::BAD_REQUEST, "invalid Host header").into_response();
    };
    if !host_is_allowed(&state, &host_name) {
        return WebError::new(StatusCode::FORBIDDEN, "host not allowed").into_response();
    }
    let mut same_origin_signal = false;
    if let Some(site) = headers.get("sec-fetch-site").and_then(|v| v.to_str().ok()) {
        let site = site.trim().to_ascii_lowercase();
        if site != "same-origin" && site != "none" {
            return WebError::new(StatusCode::FORBIDDEN, "cross-site request denied")
                .into_response();
        }
        same_origin_signal = true;
    }
    if let Some(origin) = headers.get("origin").and_then(|v| v.to_str().ok()) {
        let Some(origin_auth) = origin_authority(origin) else {
            return WebError::new(StatusCode::FORBIDDEN, "origin not allowed").into_response();
        };
        if origin_auth != host_header {
            return WebError::new(StatusCode::FORBIDDEN, "origin not allowed").into_response();
        }
        same_origin_signal = true;
    }
    let content_type_is_json = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|v| {
            v.trim()
                .to_ascii_lowercase()
                .starts_with("application/json")
        })
        .unwrap_or(false);
    let is_state_changing = matches!(
        method,
        Method::POST | Method::PUT | Method::PATCH | Method::DELETE
    );
    if is_state_changing && !same_origin_signal && !content_type_is_json {
        return WebError::new(StatusCode::FORBIDDEN, "cross-site request denied").into_response();
    }
    next.run(request).await
}

fn router(state: Arc<WebState>) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/api/status", get(api_status))
        .route("/api/sessions", get(api_sessions))
        .route("/api/sessions/{id}", get(api_history))
        .route("/api/resources", get(api_resources))
        .route("/api/session/title", post(api_session_title))
        .route("/api/chat", post(api_chat))
        .route("/api/chat/retry", post(api_chat_retry))
        .route("/api/chat/resume", post(api_chat_resume))
        .route("/api/models", get(api_models))
        .route("/api/model", post(api_model))
        .route("/api/undo", post(api_undo))
        .route("/api/clear", post(api_clear))
        .route("/api/stop", post(api_stop))
        .route("/api/tool/approve", post(api_tool_approve))
        .with_state(state.clone())
        .layer(axum::middleware::from_fn_with_state(
            state,
            host_origin_guard,
        ))
}

fn short_provider(base_url: &str) -> String {
    base_url
        .trim_end_matches('/')
        .replace("https://api.openai.com/v1", "openai")
        .replace("http://localhost:11434/v1", "ollama")
        .replace("http://127.0.0.1:11434/v1", "ollama")
        .replace("https://openrouter.ai/api/v1", "openrouter")
        .replace("https://api.groq.com/openai/v1", "groq")
}

// ── Token auth ────────────────────────────────────────────────

/// Whether token auth is enabled for this server.
fn auth_enabled(state: &WebState) -> bool {
    state
        .auth_token
        .as_ref()
        .map(|t| !t.trim().is_empty())
        .unwrap_or(false)
}

/// Check the Authorization header against the configured shared secret.
/// No-op when auth is disabled. Returns a 401 WebError when enabled and the
/// header is missing or != "Bearer <token>".
fn check_auth(state: &WebState, headers: &HeaderMap) -> Result<(), WebError> {
    if !auth_enabled(state) {
        return Ok(());
    }
    let expected = state.auth_token.as_deref().unwrap_or("");
    match bearer_token(headers) {
        Some(token) if constant_time_eq(token, expected) => Ok(()),
        _ => Err(WebError::new(StatusCode::UNAUTHORIZED, "unauthorized")),
    }
}

/// Auth check for the streaming chat endpoints: accepts the Authorization
/// header OR (when no header is present) the `?token=` query param, which
/// exists for clients that cannot set headers (EventSource).
fn check_stream_auth(
    state: &WebState,
    headers: &HeaderMap,
    query_token: Option<&str>,
) -> Result<(), WebError> {
    if !auth_enabled(state) {
        return Ok(());
    }
    let expected = state.auth_token.as_deref().unwrap_or("");
    let header_token = bearer_token(headers);
    let candidate = header_token.or(query_token);
    match candidate {
        Some(token) if constant_time_eq(token, expected) => Ok(()),
        _ => Err(WebError::new(StatusCode::UNAUTHORIZED, "unauthorized")),
    }
}

/// Extract the Bearer token from the Authorization header, if present.
fn bearer_token(headers: &HeaderMap) -> Option<&str> {
    headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
}

// ── Pages & status ────────────────────────────────────────────

async fn index() -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
        include_str!("web/index.html"),
    )
}

async fn api_status(
    State(state): State<Arc<WebState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, WebError> {
    check_auth(&state, &headers)?;
    let fresh: Option<Value> = match state.session.try_lock() {
        Ok(sess) if !sess.busy => sess.agent.as_ref().map(status_json),
        _ => None,
    };
    if let Some(v) = fresh {
        *state.snapshot.lock().await = v.clone();
        return Ok(Json(v));
    }
    // Lock held by a streaming turn — return the last snapshot, or an idle
    // status object if nothing has been recorded yet (never raw null).
    let saved = state.snapshot.lock().await.clone();
    if !saved.is_null() {
        return Ok(Json(saved));
    }
    Ok(Json(snapshot_or_idle(&state).await))
}

/// Store a status snapshot computed from `agent`, with the given busy flag.
async fn set_snapshot_for(state: &WebState, agent: &AgentSession, busy: bool) {
    let mut v = status_json(agent);
    if let Some(o) = v.as_object_mut() {
        o.insert("busy".into(), json!(busy));
    }
    *state.snapshot.lock().await = v;
}

/// Minimal status object synthesized when no snapshot has been recorded yet.
fn synthesized_status(state: &WebState, resolved: &ResolvedModel, busy: bool) -> Value {
    json!({
        "model": resolved.model,
        "base_url": resolved.base_url,
        "api_key_set": resolved.api_key.is_some(),
        "session_id": null,
        "session_title": null,
        "estimated_context_tokens": 0,
        "context_budget": null,
        "token_usage": { "prompt": 0, "completion": 0, "total": 0 },
        "tool_count": 0,
        "mcp_tool_count": 0,
        "skill_count": state.skills.skills.len(),
        "max_turns": state.config.max_turns(),
        "soft_limit": state.config.soft_limit(),
        "busy": busy,
    })
}

async fn snapshot_or_idle(state: &WebState) -> Value {
    let saved = state.snapshot.lock().await.clone();
    if !saved.is_null() {
        return saved;
    }
    // Nothing has run yet and the agent is in transition.
    let resolved = state.resolved.lock().await.clone();
    synthesized_status(state, &resolved, true)
}

/// Patch the cached status snapshot's busy flag, synthesizing a minimal
/// snapshot from the resolved model if none exists yet (e.g. resume before
/// any turn has run).
async fn set_snapshot_busy(state: &WebState, busy: bool) {
    let mut snap = state.snapshot.lock().await;
    if let Some(o) = snap.as_object_mut() {
        o.insert("busy".into(), json!(busy));
        return;
    }
    let resolved = state.resolved.lock().await.clone();
    *snap = synthesized_status(state, &resolved, busy);
}

#[expect(clippy::too_many_arguments)]
fn status_value(
    model: &str,
    base_url: &str,
    api_key_set: bool,
    session_id: &str,
    session_title: Option<&str>,
    estimated_context_tokens: u64,
    context_budget: Option<u64>,
    usage: TokenUsage,
    tool_count: usize,
    mcp_tool_count: usize,
    skill_count: usize,
    max_turns: Option<u32>,
    soft_limit: Option<u32>,
) -> Value {
    json!({
        "model": model,
        "base_url": base_url,
        "api_key_set": api_key_set,
        "session_id": session_id,
        "session_title": session_title,
        "estimated_context_tokens": estimated_context_tokens,
        "context_budget": context_budget,
        "token_usage": {
            "prompt": usage.prompt_tokens,
            "completion": usage.completion_tokens,
            "total": usage.total_tokens,
        },
        "tool_count": tool_count,
        "mcp_tool_count": mcp_tool_count,
        "skill_count": skill_count,
        "max_turns": max_turns,
        "soft_limit": soft_limit,
        "busy": false,
    })
}

fn status_json(agent: &AgentSession) -> Value {
    let info = agent.info();
    status_value(
        &info.model,
        &info.base_url,
        info.api_key_set,
        &info.session_id,
        info.session_title.as_deref(),
        agent.estimated_context_tokens(),
        agent.context_budget(),
        agent.token_usage(),
        info.tool_count,
        info.mcp_tool_count,
        info.skill_count,
        info.max_turns,
        info.soft_limit,
    )
}

// ── Session endpoints ─────────────────────────────────────────

async fn api_sessions(
    State(state): State<Arc<WebState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, WebError> {
    check_auth(&state, &headers)?;
    let sessions = Session::list_all().map_err(WebError::from)?;
    let list: Vec<Value> = sessions
        .iter()
        .map(|s| {
            json!({
                "id": s.id,
                "started_at": s.started_at,
                "model": s.model,
                "title": s.title,
                "message_count": s.message_count,
                "file_size": s.file_size,
            })
        })
        .collect();
    Ok(Json(json!({ "sessions": list })))
}

async fn api_history(
    State(state): State<Arc<WebState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<Value>, WebError> {
    check_auth(&state, &headers)?;
    let entries = Session::load(&id).map_err(|_| {
        WebError::new(
            StatusCode::NOT_FOUND,
            format!("session '{}' not found or unreadable", id),
        )
    })?;
    Ok(Json(json!({
        "id": id,
        "messages": history_from_entries(&entries),
    })))
}

async fn api_resources(
    State(state): State<Arc<WebState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, WebError> {
    check_auth(&state, &headers)?;
    let skills_json: Vec<Value> = state
        .skills
        .skills
        .iter()
        .map(|s| {
            json!({
                "name": s.name,
                "category": s.category,
                "description": s.description,
            })
        })
        .collect();

    let built: Option<Value> = match state.session.try_lock() {
        Ok(sess) if !sess.busy => sess.agent.as_ref().map(|agent| {
            let mcp_json: Vec<Value> = agent
                .mcp
                .summaries()
                .into_iter()
                .map(|s| {
                    json!({
                        "name": s.name,
                        "transport": s.transport,
                        "tools": s.tools.iter().map(|t| {
                            json!({
                                "name": t.name,
                                "description": t.description,
                            })
                        }).collect::<Vec<_>>(),
                    })
                })
                .collect();
            json!({ "skills": skills_json, "mcp": mcp_json })
        }),
        // Lock held by a streaming turn — return the cached snapshot.
        _ => None,
    };
    let mcp = match built {
        Some(v) => {
            *state.resources.lock().await = v.clone();
            v
        }
        None => state.resources.lock().await.clone(),
    };
    Ok(Json(mcp))
}

async fn api_session_title(
    State(state): State<Arc<WebState>>,
    headers: HeaderMap,
    Json(req): Json<TitleReq>,
) -> Result<Json<Value>, WebError> {
    check_auth(&state, &headers)?;
    let status = {
        let mut sess = state.session.lock().await;
        let agent = sess.idle_agent_mut()?;
        agent
            .session
            .set_title(&req.title)
            .map_err(WebError::from)?;
        status_json(agent)
    };
    *state.snapshot.lock().await = status.clone();
    Ok(Json(json!({ "ok": true, "status": status })))
}

async fn api_chat_resume(
    State(state): State<Arc<WebState>>,
    headers: HeaderMap,
    Query(query): Query<TokenQuery>,
    Json(req): Json<ResumeReq>,
) -> Result<Json<Value>, WebError> {
    check_stream_auth(&state, &headers, query.token.as_deref())?;
    {
        let mut sess = state.session.lock().await;
        if sess.busy {
            return Err(WebError::new(
                StatusCode::CONFLICT,
                "a conversation is already in flight",
            ));
        }
        sess.busy = true;
    }
    // Reflect the in-progress resume in the cached status snapshot so
    // /api/status reports busy:true while the session is loaded (resume is
    // not cancellable — it has no abort sender).
    set_snapshot_busy(&state, true).await;
    let memory = state.memory.lock().await.clone();
    let kstore = state.kstore.lock().await.clone();
    let resolved = state.resolved.lock().await.clone();
    let mut agent = match AgentSession::resume(
        state.config.clone(),
        state.soul.clone(),
        memory,
        kstore,
        state.skills.clone(),
        resolved,
        SessionOptions {
            no_stream: false,
            no_tools: false,
            system_override: None,
            session_name: None,
        },
        &req.session_id,
    ) {
        Ok(agent) => agent,
        Err(_) => {
            state.session.lock().await.busy = false;
            set_snapshot_busy(&state, false).await;
            return Err(WebError::new(
                StatusCode::NOT_FOUND,
                format!("session '{}' not found or unreadable", req.session_id),
            ));
        }
    };
    if let Err(e) = agent.manage_memory().await {
        eprintln!("web: memory management: {}", e);
    }
    agent.start_mcp().await;
    let history = history_from_messages(&agent.messages);
    let status = status_json(&agent);
    // Sync the shared stores from the resumed agent (which may have changed
    // them during memory management/startup) before releasing busy.
    *state.memory.lock().await = agent.memory.clone();
    *state.kstore.lock().await = agent.kstore.clone();
    *state.resolved.lock().await = agent.resolved.clone();
    {
        let mut sess = state.session.lock().await;
        sess.agent = Some(agent);
        sess.busy = false;
        sess.abort = None;
        sess.approval_tx = None;
        sess.pending_approval = None;
    }
    *state.snapshot.lock().await = status.clone();
    Ok(Json(
        json!({ "ok": true, "status": status, "history": history }),
    ))
}

fn history_from_entries(entries: &[SessionEntry]) -> Vec<Value> {
    entries
        .iter()
        .filter_map(|e| match e {
            SessionEntry::User { content } => Some(json!({ "role": "user", "content": content })),
            SessionEntry::Assistant { content } if !content.is_empty() => {
                Some(json!({ "role": "assistant", "content": content }))
            }
            _ => None,
        })
        .collect()
}

fn history_from_messages(messages: &[crate::api::Message]) -> Vec<Value> {
    messages
        .iter()
        .filter_map(|m| match m.role.as_str() {
            "user" => {
                Some(json!({ "role": "user", "content": m.content.clone().unwrap_or_default() }))
            }
            "assistant" => m
                .content
                .clone()
                .filter(|c| !c.is_empty())
                .map(|c| json!({ "role": "assistant", "content": c })),
            _ => None,
        })
        .collect()
}

// ── Model & session controls ──────────────────────────────────

async fn api_models(
    State(state): State<Arc<WebState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, WebError> {
    check_auth(&state, &headers)?;
    let from_agent = match state.session.try_lock() {
        Ok(sess) if !sess.busy => sess.agent.as_ref().map(|a| a.resolved.model.clone()),
        _ => None,
    };
    let current = match from_agent {
        Some(m) => m,
        None => {
            let from_snapshot = state
                .snapshot
                .lock()
                .await
                .get("model")
                .and_then(|m| m.as_str())
                .map(String::from);
            match from_snapshot {
                Some(m) => m,
                None => state.resolved.lock().await.model.clone(),
            }
        }
    };
    let mut provider_names: Vec<&String> = state.config.providers.keys().collect();
    provider_names.sort();
    let providers: Vec<Value> = provider_names
        .into_iter()
        .filter_map(|name| {
            state
                .config
                .resolve_provider(name)
                .map(|r| json!({ "name": name, "model": r.model }))
        })
        .collect();
    Ok(Json(json!({ "providers": providers, "current": current })))
}

async fn api_model(
    State(state): State<Arc<WebState>>,
    headers: HeaderMap,
    Json(req): Json<ModelReq>,
) -> Result<Json<Value>, WebError> {
    check_auth(&state, &headers)?;
    let (label, resolved, status) = {
        let mut sess = state.session.lock().await;
        let agent = sess.idle_agent_mut()?;
        let label = agent.switch_model(&req.name).map_err(WebError::from)?;
        let resolved = agent.resolved.clone();
        let status = status_json(agent);
        (label, resolved, status)
    };
    *state.resolved.lock().await = resolved;
    *state.snapshot.lock().await = status.clone();
    Ok(Json(
        json!({ "ok": true, "label": label, "status": status }),
    ))
}

async fn api_undo(
    State(state): State<Arc<WebState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, WebError> {
    check_auth(&state, &headers)?;
    let (undone, status) = {
        let mut sess = state.session.lock().await;
        let agent = sess.idle_agent_mut()?;
        let undone = agent.undo().map_err(WebError::from)?;
        let status = status_json(agent);
        (undone, status)
    };
    *state.snapshot.lock().await = status;
    Ok(Json(json!({ "ok": true, "undone": undone })))
}

async fn api_clear(
    State(state): State<Arc<WebState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, WebError> {
    check_auth(&state, &headers)?;
    let status = {
        let mut sess = state.session.lock().await;
        let agent = sess.idle_agent_mut()?;
        agent.clear().map_err(WebError::from)?;
        status_json(agent)
    };
    *state.snapshot.lock().await = status.clone();
    Ok(Json(json!({ "ok": true, "status": status })))
}

async fn api_stop(
    State(state): State<Arc<WebState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, WebError> {
    check_auth(&state, &headers)?;
    let mut sess = state.session.lock().await;
    if !sess.busy {
        return Ok(Json(json!({
            "ok": true,
            "stopped": false,
            "message": "no conversation in flight"
        })));
    }
    let Some(tx) = sess.abort.take() else {
        // Resume (and other non-cancellable operations) set busy without an
        // abort sender; do not claim the turn was stopped.
        return Ok(Json(json!({
            "ok": true,
            "stopped": false,
            "message": "operation in progress (not cancellable)"
        })));
    };
    let _ = tx.send(());
    Ok(Json(json!({ "ok": true, "stopped": true })))
}

/// Accept an approval decision for the pending dangerous tool call.
async fn api_tool_approve(
    State(state): State<Arc<WebState>>,
    headers: HeaderMap,
    Json(req): Json<ToolApproveReq>,
) -> Result<Json<Value>, WebError> {
    check_auth(&state, &headers)?;
    let approval_id = req.approval_id;
    let approve = req.approve;
    if approval_id.trim().is_empty() {
        return Err(WebError::new(
            StatusCode::BAD_REQUEST,
            "approval_id is required",
        ));
    }
    let mut sess = state.session.lock().await;
    if !sess.busy {
        return Err(WebError::new(StatusCode::CONFLICT, "no turn in flight"));
    }
    if sess.pending_approval.as_deref() != Some(approval_id.as_str()) {
        return Err(WebError::new(
            StatusCode::CONFLICT,
            "no matching tool approval is pending",
        ));
    }
    let Some(tx) = sess.approval_tx.clone() else {
        return Err(WebError::new(
            StatusCode::CONFLICT,
            "no matching tool approval is pending",
        ));
    };
    match tx.send(ApprovalDecision {
        approval_id: approval_id.clone(),
        approve,
    }) {
        Ok(()) => {
            sess.pending_approval = None;
            Ok(Json(json!({
                "ok": true,
                "approved": approve,
                "approval_id": approval_id
            })))
        }
        Err(_) => {
            sess.pending_approval = None;
            Err(WebError::new(
                StatusCode::CONFLICT,
                "approval channel closed",
            ))
        }
    }
}

// ── Chat / SSE ────────────────────────────────────────────────

/// All chat streaming is fetch-based (POST + ReadableStream reader), so the
/// Authorization header works for /api/chat, /api/chat/retry and
/// /api/chat/resume. The `?token=` query param is accepted as a fallback in
/// case a client (e.g. a future EventSource consumer) cannot set headers;
/// tradeoff: the token leaks into request logs — acceptable for localhost
/// tooling.
async fn api_chat(
    State(state): State<Arc<WebState>>,
    headers: HeaderMap,
    Query(query): Query<TokenQuery>,
    Json(req): Json<ChatReq>,
) -> Result<Sse<impl Stream<Item = Result<SseEvent, Infallible>>>, WebError> {
    check_stream_auth(&state, &headers, query.token.as_deref())?;
    let rx = spawn_turn(state, Some(req.prompt)).await?;
    Ok(Sse::new(sse_stream(rx)).keep_alive(KeepAlive::default()))
}

async fn api_chat_retry(
    State(state): State<Arc<WebState>>,
    headers: HeaderMap,
    Query(query): Query<TokenQuery>,
) -> Result<Sse<impl Stream<Item = Result<SseEvent, Infallible>>>, WebError> {
    check_stream_auth(&state, &headers, query.token.as_deref())?;
    let rx = spawn_turn(state, None).await?;
    Ok(Sse::new(sse_stream(rx)).keep_alive(KeepAlive::default()))
}

/// Serialize a protocol event as the payload of an SSE `data:` frame.
fn sse_data(ev: &Event) -> serde_json::Result<String> {
    serde_json::to_string(ev)
}

fn sse_stream(rx: broadcast::Receiver<Event>) -> impl Stream<Item = Result<SseEvent, Infallible>> {
    BroadcastStream::new(rx).map(|item| {
        let ev = match item {
            Ok(ev) => ev,
            Err(BroadcastStreamRecvError::Lagged(n)) => Event::Error {
                message: format!("stream lagged; {n} events dropped — reload the session"),
            },
        };
        Ok::<_, Infallible>(SseEvent::default().data(sse_data(&ev).unwrap_or_default()))
    })
}

/// Patch the snapshot's busy flag to false, or synthesize an idle status
/// object when no snapshot exists yet.
async fn set_snapshot_idle(state: &WebState, status: Option<Value>) {
    if let Some(s) = status {
        *state.snapshot.lock().await = s;
        return;
    }
    let mut snap = state.snapshot.lock().await;
    if let Some(o) = snap.as_object_mut() {
        o.insert("busy".into(), json!(false));
    } else {
        let resolved = state.resolved.lock().await.clone();
        *snap = synthesized_status(state, &resolved, false);
    }
}

/// Take the agent out of shared state, run one turn, and stream its events.
/// The agent is owned by the background task for the whole turn (one
/// conversation at a time, like the REPL); the session is restored when the
/// turn finishes. If the turn is aborted or errors, the same session is
/// resumed from disk so conversation context is preserved.
async fn spawn_turn(
    state: Arc<WebState>,
    prompt: Option<String>,
) -> Result<broadcast::Receiver<Event>, WebError> {
    let (tx, bcast_rx) = broadcast::channel(512);
    let (abort_tx, abort_rx) = oneshot::channel();

    // Atomically claim busy and take the agent.
    let taken = {
        let mut sess = state.session.lock().await;
        if sess.busy {
            return Err(WebError::new(
                StatusCode::CONFLICT,
                "a conversation is already in flight",
            ));
        }
        sess.busy = true;
        sess.abort = Some(abort_tx);
        sess.approval_tx = None;
        sess.pending_approval = None;
        sess.agent.take()
    };
    let agent = match taken {
        Some(agent) => agent,
        None => match build_agent(&state).await {
            Ok(agent) => agent,
            Err(e) => {
                let mut sess = state.session.lock().await;
                sess.busy = false;
                sess.abort = None;
                return Err(WebError::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    e.to_string(),
                ));
            }
        },
    };
    // Capture the session ID before the agent moves into the spawned task so
    // an aborted/failed turn can resume the same session from disk instead of
    // starting a fresh one.
    let session_id = agent.session.id().to_string();
    set_snapshot_for(&state, &agent, true).await;

    let state2 = state.clone();
    tokio::spawn(async move {
        let mut agent = agent;

        // Give every fresh session a meaningful title from its first message.
        if let Some(prompt) = &prompt
            && agent.session.title().is_none()
            && let Err(e) = agent
                .session
                .set_title(&crate::session::derive_title(prompt))
        {
            eprintln!("{} web: failed to set session title: {}", "⚠".yellow(), e);
        }

        // When tool approval is required, create a per-turn channel and hand
        // the sender to the approval endpoint; the receiver goes into the
        // agent task. Otherwise the turn runs with no approval channel.
        let handle_and_rx = if agent.config.security.require_tool_approval {
            let (approval_tx, approval_rx) =
                tokio::sync::mpsc::unbounded_channel::<ApprovalDecision>();
            {
                let mut sess = state2.session.lock().await;
                sess.approval_tx = Some(approval_tx.clone());
            }
            match &prompt {
                Some(prompt) => agent.chat_events_spawned_with_approval(
                    prompt,
                    Some(approval_tx),
                    Some(approval_rx),
                ),
                None => {
                    agent.retry_events_spawned_with_approval(Some(approval_tx), Some(approval_rx))
                }
            }
        } else {
            match &prompt {
                Some(prompt) => agent.chat_events_spawned(prompt),
                None => agent.retry_events_spawned(),
            }
        };
        let (handle, mut rx) = match handle_and_rx {
            Ok(pair) => pair,
            Err(e) => {
                eprintln!("{} web: failed to start turn: {}", "✗".red(), e);
                let replacement = rebuild_agent_after_interruption(&state2, &session_id).await;
                if let Some(agent) = &replacement {
                    *state2.memory.lock().await = agent.memory.clone();
                    *state2.kstore.lock().await = agent.kstore.clone();
                    *state2.resolved.lock().await = agent.resolved.clone();
                }
                let status = replacement.as_ref().map(status_json);
                {
                    let mut sess = state2.session.lock().await;
                    sess.agent = replacement;
                    sess.busy = false;
                    sess.abort = None;
                    sess.approval_tx = None;
                    sess.pending_approval = None;
                }
                set_snapshot_idle(&state2, status).await;
                let _ = tx.send(Event::Error {
                    message: e.to_string(),
                });
                return;
            }
        };

        let mut abort = Some(abort_rx);
        let mut stopped = false;
        loop {
            tokio::select! {
                ev = rx.recv() => match ev {
                    Some(ev) => {
                        match &ev {
                            Event::ToolApprovalRequired { approval_id, .. } => {
                                let mut sess = state2.session.lock().await;
                                sess.pending_approval = Some(approval_id.clone());
                            }
                            Event::ToolResult { .. } | Event::Done | Event::Error { .. } => {
                                let mut sess = state2.session.lock().await;
                                sess.pending_approval = None;
                            }
                            _ => {}
                        }
                        // Ignore send errors: no SSE receiver means the client
                        // disconnected, but the turn still completes and the
                        // session is restored.
                        let _ = tx.send(ev);
                    }
                    None => break,
                },
                _ = async {
                    match abort.as_mut() {
                        Some(r) => r.await,
                        None => {
                            let _: () = std::future::pending().await;
                            Ok(())
                        }
                    }
                }, if abort.is_some() => {
                    stopped = true;
                    break;
                }
            }
        }

        let outcome = if stopped {
            handle.abort();
            let _ = handle.await;
            eprintln!("{} web: turn stopped via /api/stop", "⟡".dimmed());
            rebuild_agent_after_interruption(&state2, &session_id).await
        } else {
            match handle.await {
                Ok(Ok(agent)) => Some(agent),
                Ok(Err(e)) => {
                    eprintln!("{} web agent error: {}", "✗".red(), e);
                    rebuild_agent_after_interruption(&state2, &session_id).await
                }
                Err(e) => {
                    eprintln!("{} web task join error: {}", "✗".red(), e);
                    rebuild_agent_after_interruption(&state2, &session_id).await
                }
            }
        };

        let status = match &outcome {
            Some(agent) => {
                *state2.memory.lock().await = agent.memory.clone();
                *state2.kstore.lock().await = agent.kstore.clone();
                *state2.resolved.lock().await = agent.resolved.clone();
                Some(status_json(agent))
            }
            None => None,
        };
        {
            let mut sess = state2.session.lock().await;
            sess.agent = outcome;
            sess.busy = false;
            sess.abort = None;
            sess.approval_tx = None;
            sess.pending_approval = None;
        }
        set_snapshot_idle(&state2, status).await;
    });

    Ok(bcast_rx)
}

/// Reload the memory and knowledge stores from disk (including any project
/// overlay) so a rebuilt agent sees out-of-band edits.
async fn refresh_stores_from_disk(state: &WebState) {
    let overlay = std::env::current_dir()
        .ok()
        .as_ref()
        .and_then(|cwd| crate::overlay::discover_overlay(cwd))
        .map(|p| crate::overlay::analyze_overlay(&p));
    match crate::overlay::load_memories(overlay.as_ref(), &state.config) {
        Ok(m) => *state.memory.lock().await = m,
        Err(e) => eprintln!("web: failed to reload memory: {}", e),
    }
    match crate::overlay::load_knowledge(overlay.as_ref(), &state.config) {
        Ok(k) => *state.kstore.lock().await = k,
        Err(e) => eprintln!("web: failed to reload knowledge store: {}", e),
    }
}

/// Rebuild the agent for an interrupted turn, resuming the same session from
/// disk so conversation context and session ID survive a stop or error.
/// Refreshes the shared stores from disk first (in case the interrupted turn
/// or out-of-band edits changed them), and falls back to a fresh session only
/// if resume fails.
async fn rebuild_agent_after_interruption(
    state: &WebState,
    session_id: &str,
) -> Option<AgentSession> {
    refresh_stores_from_disk(state).await;
    match resume_agent_by_id(state, session_id).await {
        Ok(agent) => Some(agent),
        Err(e) => {
            eprintln!(
                "web: failed to resume session '{}': {}; starting a fresh session",
                session_id, e
            );
            build_agent(state).await.ok()
        }
    }
}

/// Resume an existing session by ID using the shared config/stores, starting
/// MCP servers and running memory management (mirroring `build_agent`).
async fn resume_agent_by_id(state: &WebState, session_id: &str) -> Result<AgentSession> {
    let memory = state.memory.lock().await.clone();
    let kstore = state.kstore.lock().await.clone();
    let resolved = state.resolved.lock().await.clone();
    let mut agent = AgentSession::resume(
        state.config.clone(),
        state.soul.clone(),
        memory,
        kstore,
        state.skills.clone(),
        resolved,
        SessionOptions {
            no_stream: false,
            no_tools: false,
            system_override: None,
            session_name: None,
        },
        session_id,
    )?;
    if let Err(e) = agent.manage_memory().await {
        eprintln!("web: memory management: {}", e);
    }
    agent.start_mcp().await;
    Ok(agent)
}

/// Rebuild a fresh session from the shared stores (fallback when resuming an
/// interrupted session fails, and initial agent construction).
async fn build_agent(state: &WebState) -> Result<AgentSession> {
    let memory = state.memory.lock().await.clone();
    let kstore = state.kstore.lock().await.clone();
    let resolved = state.resolved.lock().await.clone();
    let mut agent = AgentSession::new(
        state.config.clone(),
        state.soul.clone(),
        memory,
        kstore,
        state.skills.clone(),
        resolved,
        SessionOptions {
            no_stream: false,
            no_tools: false,
            system_override: None,
            session_name: None,
        },
    )?;
    if let Err(e) = agent.manage_memory().await {
        eprintln!("web: memory management: {}", e);
    }
    agent.session.append(&agent.messages[0])?;
    agent.start_mcp().await;
    Ok(agent)
}

// ── Tests ─────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::Event;

    fn sample_resolved() -> ResolvedModel {
        ResolvedModel {
            model: "test-model".into(),
            base_url: "http://localhost:11434/v1/chat/completions".into(),
            api_key: None,
            extra_headers: vec![],
            context_window: Some(16_000),
        }
    }

    fn test_state() -> WebState {
        WebState {
            config: Config::default(),
            soul: Soul {
                content: "test".into(),
                source: std::path::PathBuf::from("test"),
            },
            memory: Mutex::new(MemoryStore::default()),
            kstore: Mutex::new(KnowledgeStore::default()),
            skills: SkillsIndex::default(),
            resolved: Mutex::new(sample_resolved()),
            session: Mutex::new(SessionState {
                agent: None,
                busy: false,
                abort: None,
                approval_tx: None,
                pending_approval: None,
            }),
            snapshot: Mutex::new(Value::Null),
            resources: Mutex::new(json!({ "skills": [], "mcp": [] })),
            auth_token: None,
            bind_host: "127.0.0.1".into(),
        }
    }

    #[test]
    fn format_host_port_brackets_ipv6_literals() {
        assert_eq!(format_host_port("::1", 3005), "[::1]:3005");
        assert_eq!(format_host_port("[::1]", 3005), "[::1]:3005");
        assert_eq!(format_host_port("127.0.0.1", 3005), "127.0.0.1:3005");
        assert_eq!(format_host_port("localhost", 3005), "localhost:3005");
    }

    #[test]
    fn constant_time_eq_matches_and_rejects() {
        assert!(constant_time_eq("secret", "secret"));
        assert!(constant_time_eq("", ""));
        assert!(!constant_time_eq("secret", "secreT"));
        assert!(!constant_time_eq("secret", "secre"));
        assert!(!constant_time_eq("secret", "secrett"));
        assert!(!constant_time_eq("", "x"));
    }

    #[test]
    fn status_json_shape() {
        let v = status_value(
            "test-model",
            "http://localhost",
            true,
            "sess-1",
            Some("test title"),
            1234,
            Some(16_000),
            TokenUsage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
            },
            8,
            2,
            3,
            Some(150),
            Some(10),
        );
        assert_eq!(v["model"], "test-model");
        assert_eq!(v["base_url"], "http://localhost");
        assert_eq!(v["api_key_set"], true);
        assert_eq!(v["session_id"], "sess-1");
        assert_eq!(v["session_title"], "test title");
        assert_eq!(v["estimated_context_tokens"], 1234);
        assert_eq!(v["context_budget"], 16_000);
        assert_eq!(v["token_usage"]["prompt"], 10);
        assert_eq!(v["token_usage"]["completion"], 5);
        assert_eq!(v["token_usage"]["total"], 15);
        assert_eq!(v["tool_count"], 8);
        assert_eq!(v["mcp_tool_count"], 2);
        assert_eq!(v["skill_count"], 3);
        assert_eq!(v["max_turns"], 150);
        assert_eq!(v["soft_limit"], 10);
        assert_eq!(v["busy"], false);
        // Optional budget serializes as JSON null.
        assert_eq!(
            status_value(
                "m",
                "",
                false,
                "s",
                None,
                0,
                None,
                TokenUsage::default(),
                0,
                0,
                0,
                None,
                None
            )["context_budget"],
            Value::Null
        );
        // Optional session_title serializes as JSON null, not omitted.
        assert_eq!(
            status_value(
                "m",
                "",
                false,
                "s",
                None,
                0,
                None,
                TokenUsage::default(),
                0,
                0,
                0,
                None,
                None
            )["session_title"],
            Value::Null
        );
    }

    #[test]
    fn sse_data_frame() {
        let ev = Event::Content {
            text: "hello".into(),
        };
        let frame = format!("data: {}\n\n", sse_data(&ev).unwrap());
        assert!(frame.starts_with("data: "));
        assert!(frame.ends_with("\n\n"));
        let parsed: Event =
            serde_json::from_str(frame.trim_start_matches("data: ").trim_end()).unwrap();
        match parsed {
            Event::Content { text } => assert_eq!(text, "hello"),
            _ => panic!("expected Content event"),
        }
    }

    #[test]
    fn history_parse() {
        let entries = vec![
            SessionEntry::System {
                content: "sys".into(),
            },
            SessionEntry::User {
                content: "hello".into(),
            },
            SessionEntry::Assistant {
                content: "hi".into(),
            },
            SessionEntry::ToolCall {
                id: "c1".into(),
                name: "exec_command".into(),
                arguments: "{}".into(),
            },
            SessionEntry::ToolResult {
                id: "c1".into(),
                content: "ok".into(),
            },
        ];
        let msgs = history_from_entries(&entries);
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0]["role"], "user");
        assert_eq!(msgs[0]["content"], "hello");
        assert_eq!(msgs[1]["role"], "assistant");
        assert_eq!(msgs[1]["content"], "hi");
    }

    #[test]
    fn status_budget_null_when_unknown() {
        let v = status_value(
            "m",
            "",
            false,
            "s",
            None,
            0,
            None,
            TokenUsage::default(),
            0,
            0,
            0,
            None,
            None,
        );
        assert_eq!(v["context_budget"], Value::Null);
        assert_eq!(v["max_turns"], Value::Null);
        assert_eq!(v["soft_limit"], Value::Null);
    }

    #[tokio::test]
    async fn router_serves_index_and_models() {
        use tower::ServiceExt;

        let app = router(Arc::new(test_state()));
        let resp = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .uri("/")
                    .header("Host", "localhost")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let html = String::from_utf8_lossy(&body);
        assert!(html.contains("Enchanter"));
        assert!(html.contains("/api/chat"));

        let resp = app
            .oneshot(
                axum::http::Request::builder()
                    .uri("/api/models")
                    .header("Host", "localhost")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn api_status_requires_token_when_configured() {
        use tower::ServiceExt;

        let mut state = test_state();
        state.auth_token = Some("secret".into());
        let app = router(Arc::new(state));

        // No Authorization header -> 401.
        let resp = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .uri("/api/status")
                    .header("Host", "localhost")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        // Rejection renders as the standard JSON error shape.
        assert_eq!(
            String::from_utf8_lossy(&body),
            "{\"error\":\"unauthorized\"}"
        );

        // Wrong token -> 401.
        let resp = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .uri("/api/status")
                    .header("Host", "localhost")
                    .header("Authorization", "Bearer wrong")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // Correct Bearer token -> 200.
        let resp = app
            .oneshot(
                axum::http::Request::builder()
                    .uri("/api/status")
                    .header("Host", "localhost")
                    .header("Authorization", "Bearer secret")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn api_status_open_when_no_token_configured() {
        use tower::ServiceExt;

        let app = router(Arc::new(test_state()));
        let resp = app
            .oneshot(
                axum::http::Request::builder()
                    .uri("/api/status")
                    .header("Host", "localhost")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn index_page_requires_no_auth() {
        use tower::ServiceExt;

        let mut state = test_state();
        state.auth_token = Some("secret".into());
        let app = router(Arc::new(state));
        let resp = app
            .oneshot(
                axum::http::Request::builder()
                    .uri("/")
                    .header("Host", "localhost")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn router_rejects_missing_host_header() {
        use tower::ServiceExt;
        let app = router(Arc::new(test_state()));
        let resp = app
            .oneshot(
                axum::http::Request::builder()
                    .uri("/api/status")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn router_rejects_foreign_host() {
        use tower::ServiceExt;
        let app = router(Arc::new(test_state()));
        let resp = app
            .oneshot(
                axum::http::Request::builder()
                    .uri("/api/status")
                    .header("Host", "evil.example:3005")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn router_rejects_cross_site_and_foreign_origin() {
        use tower::ServiceExt;
        let app = router(Arc::new(test_state()));

        let resp = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri("/api/clear")
                    .header("Host", "localhost")
                    .header("Sec-Fetch-Site", "cross-site")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        let resp = app
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri("/api/clear")
                    .header("Host", "127.0.0.1:3005")
                    .header("Origin", "http://evil.example")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn router_allows_same_origin_request() {
        use tower::ServiceExt;
        let app = router(Arc::new(test_state()));
        let resp = app
            .oneshot(
                axum::http::Request::builder()
                    .uri("/api/status")
                    .header("Host", "127.0.0.1:3005")
                    .header("Origin", "http://127.0.0.1:3005")
                    .header("Sec-Fetch-Site", "same-origin")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    fn approve_request(approval_id: &str, approve: bool) -> axum::http::Request<axum::body::Body> {
        axum::http::Request::builder()
            .method("POST")
            .uri("/api/tool/approve")
            .header("Host", "localhost")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(format!(
                r#"{{"approval_id":"{}","approve":{}}}"#,
                approval_id, approve
            )))
            .unwrap()
    }

    #[tokio::test]
    async fn tool_approve_validates_and_delivers_decision() {
        use tower::ServiceExt;

        let state = test_state();
        let (tx, mut rx) = mpsc::unbounded_channel::<ApprovalDecision>();
        {
            let mut sess = state.session.try_lock().unwrap();
            sess.busy = true;
            sess.approval_tx = Some(tx);
            sess.pending_approval = Some("appr-1".into());
        }
        let state = Arc::new(state);
        let app = router(state.clone());

        // Wrong id -> 409.
        let resp = app
            .clone()
            .oneshot(approve_request("wrong", true))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::CONFLICT);

        // Correct id -> 200 and decision delivered.
        let resp = app
            .clone()
            .oneshot(approve_request("appr-1", true))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let decision = rx.recv().await.unwrap();
        assert_eq!(
            decision,
            ApprovalDecision {
                approval_id: "appr-1".into(),
                approve: true,
            }
        );

        // Second call -> 409 (pending cleared).
        let resp = app.oneshot(approve_request("appr-1", true)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn stop_signals_abort_and_keeps_busy() {
        use tower::ServiceExt;

        let state = test_state();
        let (abort_tx, abort_rx) = oneshot::channel::<()>();
        {
            let mut sess = state.session.try_lock().unwrap();
            sess.busy = true;
            sess.abort = Some(abort_tx);
        }
        let state = Arc::new(state);
        let app = router(state.clone());

        let resp = app
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri("/api/stop")
                    .header("Host", "localhost")
                    .header("Origin", "http://localhost")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["ok"], true);
        assert_eq!(v["stopped"], true);
        abort_rx.await.unwrap();
        // Busy stays true until the turn task finishes unwinding.
        let sess = state.session.lock().await;
        assert!(sess.busy);
    }

    #[tokio::test]
    async fn stop_without_abort_reports_not_cancellable() {
        use tower::ServiceExt;

        let state = test_state();
        {
            let mut sess = state.session.try_lock().unwrap();
            sess.busy = true;
            sess.abort = None;
        }
        let state = Arc::new(state);
        let app = router(state.clone());

        let resp = app
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri("/api/stop")
                    .header("Host", "localhost")
                    .header("Content-Type", "application/json")
                    .body(axum::body::Body::from("{}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["ok"], true);
        assert_eq!(v["stopped"], false);
        assert_eq!(v["message"], "operation in progress (not cancellable)");
        assert!(state.session.lock().await.busy);
    }

    #[tokio::test]
    async fn csrf_requires_origin_or_json_for_state_changing_requests() {
        use tower::ServiceExt;
        let app = router(Arc::new(test_state()));

        // POST with matching Host but no Origin / Sec-Fetch-Site / JSON
        // content-type is rejected as cross-site.
        let resp = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri("/api/stop")
                    .header("Host", "localhost")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"], "cross-site request denied");

        // Valid Origin matching Host is accepted.
        let resp = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri("/api/stop")
                    .header("Host", "localhost")
                    .header("Origin", "http://localhost")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // Sec-Fetch-Site: same-origin is accepted.
        let resp = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri("/api/stop")
                    .header("Host", "localhost")
                    .header("Sec-Fetch-Site", "same-origin")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // JSON content-type is accepted (cross-origin JSON requires preflight).
        let resp = app
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri("/api/stop")
                    .header("Host", "localhost")
                    .header("Content-Type", "application/json")
                    .body(axum::body::Body::from("{}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn snapshot_busy_flag_tracks_resume_state() {
        let state = test_state();
        // Null snapshot -> synthesized with the busy flag and resolved model.
        set_snapshot_busy(&state, true).await;
        let snap = state.snapshot.lock().await.clone();
        assert_eq!(snap["busy"], true);
        assert_eq!(snap["model"], "test-model");

        // Existing snapshot is patched in place, preserving other fields.
        *state.snapshot.lock().await = json!({
            "model": "m",
            "session_id": "s1",
            "busy": true
        });
        set_snapshot_busy(&state, false).await;
        let snap = state.snapshot.lock().await.clone();
        assert_eq!(snap["busy"], false);
        assert_eq!(snap["session_id"], "s1");
        assert_eq!(snap["model"], "m");
    }

    #[tokio::test]
    async fn resume_failure_clears_busy_and_restores_idle_snapshot() {
        use tower::ServiceExt;

        let state = Arc::new(test_state());
        let app = router(state.clone());
        let resp = app
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri("/api/chat/resume")
                    .header("Host", "localhost")
                    .header("Content-Type", "application/json")
                    .body(axum::body::Body::from(
                        r#"{"session_id":"nonexistent-wave4b-session"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        assert!(!state.session.lock().await.busy);
        let snap = state.snapshot.lock().await.clone();
        assert_eq!(snap["busy"], false);
    }

    #[tokio::test]
    async fn status_returns_busy_idle_object_when_snapshot_null() {
        use tower::ServiceExt;

        let state = test_state();
        state.session.try_lock().unwrap().busy = true;
        let app = router(Arc::new(state));

        let resp = app
            .oneshot(
                axum::http::Request::builder()
                    .uri("/api/status")
                    .header("Host", "localhost")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["busy"], true);
        assert_eq!(v["model"], "test-model");
        assert!(!v.is_null());
    }
}
