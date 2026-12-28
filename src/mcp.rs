//! MCP (Model Context Protocol) client — stdio and HTTP transports.
//!
//! Manages MCP server processes: spawn, discover tools, dispatch calls, shutdown.
//! Supports automatic restart of crashed stdio servers with a configurable retry limit.
//!
//! The JSON-RPC-over-stdio transport (initialize/initialized handshake,
//! tools/list discovery, tools/call dispatch) is reimplemented from the
//! Model Context Protocol specification, with reference to hermes-agent's Python
//! MCP client (hermes-agent/tools/mcp_tool.py), which uses the Python `mcp`
//! SDK with anyio transports for the same protocol. Key differences:
//! - hermes-agent wraps the Python MCP SDK; enchanter writes JSON-RPC frames
//!   directly over tokio pipes.
//! - hermes-agent supports SSE transport and per-server timeout/retry config;
//!   enchanter supports stdio and HTTP Streamable transport.
//! - The stdio server auto-restart pattern (MAX_RESTARTS + RESTART_COOLDOWN)
//!   is original to enchanter, not present in hermes-agent's implementation.
//!
//! The HTTP transport with Mcp-Session-Id header tracking and SSE response
//! parsing follows the MCP Streamable HTTP specification (2025-03-26 revision),
//! consistent with OpenCode's MCP HTTP client
//! (opencode/packages/opencode/src/mcp/index.ts), which uses
//! @modelcontextprotocol/sdk's StreamableHTTPClientTransport. enchanter
//! reimplements the same spec directly with reqwest.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tokio::time::timeout;

use crate::config::McpServerConfig;

/// Maximum time to wait for an MCP server to respond during initialization.
const INIT_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum time to wait for a tools/call response.
const DISPATCH_TIMEOUT: Duration = Duration::from_secs(120);

/// Maximum restart attempts per stdio server before giving up.
const MAX_RESTARTS: u32 = 3;

/// Cooldown after a failed restart before trying again.
const RESTART_COOLDOWN: Duration = Duration::from_secs(2);

/// Maximum HTTP MCP response body size (direct JSON or total SSE stream bytes).
const MCP_HTTP_BODY_MAX_BYTES: usize = 4 * 1024 * 1024;

/// Maximum length of a single SSE line (including its trailing newline).
const MCP_HTTP_SSE_MAX_LINE_BYTES: usize = 1024 * 1024;

/// Maximum time to wait for an HTTP MCP notification POST.
const MCP_HTTP_NOTIFICATION_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum length of an MCP server name.
const MCP_SERVER_NAME_MAX_LEN: usize = 64;

/// Maximum length of a discovered MCP tool name.
const MCP_TOOL_NAME_MAX_LEN: usize = 64;

/// Maximum length of the combined `server__tool` prefixed tool name.
const MCP_PREFIXED_TOOL_NAME_MAX_LEN: usize = 128;

/// JSON-RPC request.
#[derive(Serialize)]
struct JsonRpcRequest {
    jsonrpc: &'static str,
    id: u64,
    method: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    params: Option<Value>,
}

/// JSON-RPC response.
#[derive(Debug, Deserialize)]
struct JsonRpcResponse {
    #[allow(dead_code)]
    jsonrpc: String,
    id: Option<u64>,
    result: Option<Value>,
    error: Option<JsonRpcError>,
}

#[derive(Debug, Deserialize)]
struct JsonRpcError {
    #[allow(dead_code)]
    code: i64,
    message: String,
}

/// MCP tool definition from a server's tools/list response.
#[derive(Debug, Clone, Deserialize)]
pub struct McpToolDef {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default, rename = "inputSchema")]
    pub input_schema: Value,
}

// ── Transport layer ─────────────────────────────────────────────

/// The underlying transport for an MCP server connection.
enum McpTransport {
    Stdio {
        child: Box<Child>,
        /// Serializes request/response cycles and notifications per server so
        /// concurrent calls cannot consume each other's responses.
        io: Mutex<()>,
        stdin: Mutex<tokio::process::ChildStdin>,
        stdout: Mutex<BufReader<tokio::process::ChildStdout>>,
    },
    Http {
        client: reqwest::Client,
        url: String,
        session_id: Mutex<Option<String>>,
        headers: Vec<(String, String)>,
    },
}

/// A connected MCP server with its transport and metadata.
struct McpServer {
    name: String,
    transport: McpTransport,
    next_id: Mutex<u64>,
    tools: Vec<McpToolDef>,
    config: McpServerConfig,
    restart_count: u32,
    /// When the server was last restarted. Used to decay `restart_count`
    /// after a long stable period so the MAX_RESTARTS limit still applies to
    /// crash-loops (servers that restart fine and then die again quickly)
    /// without permanently punishing a healthy long-lived server.
    last_restart: Option<std::time::Instant>,
}

/// A server that has been up at least this long is considered stable; its
/// restart counter is reset on the next failure.
const RESTART_DECAY_WINDOW: Duration = Duration::from_secs(300);

/// Read-only summary of a connected MCP server, for the web UI sidebar.
pub struct McpServerSummary {
    pub name: String,
    pub transport: String, // "stdio" | "http"
    pub tools: Vec<McpToolSummary>,
}

/// Read-only summary of a single MCP tool.
pub struct McpToolSummary {
    pub name: String,
    pub description: String,
}

// ── Connection lifecycle ────────────────────────────────────────

/// Connect to an MCP server using the appropriate transport.
async fn connect_transport(name: &str, config: &McpServerConfig) -> Result<McpTransport> {
    match config.transport_type() {
        crate::config::McpTransportType::Stdio => connect_stdio(name, config).await,
        crate::config::McpTransportType::Http => connect_http(name, config).await,
    }
}

use crate::config::expand_env;

/// Resolve an MCP env/header value. Global servers expand `${VAR}` from the
/// environment; overlay servers use the literal string (never expand).
fn resolve_mcp_value(config: &McpServerConfig, context: &str, val: &str) -> String {
    if config.overlay {
        val.to_string()
    } else {
        expand_env(context, val)
    }
}

/// Spawn a stdio process and return handles.
async fn connect_stdio(name: &str, config: &McpServerConfig) -> Result<McpTransport> {
    let command = config.command.as_ref().context(format!(
        "MCP server '{}' requires 'command' for stdio transport",
        name
    ))?;

    let mut env_vars = HashMap::new();
    for (key, val) in &config.env {
        env_vars.insert(
            key.clone(),
            resolve_mcp_value(config, &format!("MCP server '{name}' env '{key}'"), val),
        );
    }

    let mut cmd = Command::new(command);
    // Do not inherit the parent's environment (it holds API keys, tokens, and
    // other secrets). Pass the safe base allowlist, then config-defined values
    // which may override those base variables.
    cmd.args(&config.args)
        .env_clear()
        .envs(crate::sandbox::environment_for_sandbox(&[]))
        .envs(&env_vars)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());

    let mut child = cmd
        .spawn()
        .with_context(|| format!("spawning MCP server '{}': {}", name, command))?;

    let stdin = child
        .stdin
        .take()
        .context("MCP server stdin not available")?;
    let stdout = child
        .stdout
        .take()
        .context("MCP server stdout not available")?;

    Ok(McpTransport::Stdio {
        child: Box::new(child),
        io: Mutex::new(()),
        stdin: Mutex::new(stdin),
        stdout: Mutex::new(BufReader::new(stdout)),
    })
}

/// Prepare an HTTP transport (no persistent connection, just a reqwest client).
async fn connect_http(name: &str, config: &McpServerConfig) -> Result<McpTransport> {
    let url = config.url.as_ref().context(format!(
        "MCP server '{}' requires 'url' for HTTP transport",
        name
    ))?;

    let headers = config
        .headers
        .iter()
        .map(|(k, v)| {
            (
                k.clone(),
                resolve_mcp_value(config, &format!("MCP server '{name}' header '{k}'"), v),
            )
        })
        .collect::<Vec<_>>();

    let has_creds = crate::config::headers_have_credentials(&headers)
        || crate::config::url_has_embedded_credentials(url);
    if has_creds && crate::config::is_plain_http_non_loopback(url) {
        anyhow::bail!(
            "refusing to send credentials to plaintext HTTP MCP server '{}' ({}): use HTTPS or a loopback URL",
            name,
            url
        );
    }

    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .expect("reqwest client builder should not fail with these settings");

    Ok(McpTransport::Http {
        client,
        url: url.clone(),
        session_id: Mutex::new(None),
        headers,
    })
}

// ── JSON-RPC send ──────────────────────────────────────────────

impl McpTransport {
    /// Human-readable transport label: "stdio" or "http".
    fn transport_label(&self) -> &'static str {
        match self {
            McpTransport::Stdio { .. } => "stdio",
            McpTransport::Http { .. } => "http",
        }
    }

    /// Send a JSON-RPC request and wait for the matching response.
    async fn send_request(&self, server_name: &str, request: &JsonRpcRequest) -> Result<Value> {
        match self {
            McpTransport::Stdio {
                io, stdin, stdout, ..
            } => {
                // Hold the io lock across the whole write+read cycle so another
                // task's request cannot steal this request's response.
                let _io = io.lock().await;
                send_stdio(server_name, stdin, stdout, request).await
            }
            McpTransport::Http {
                client,
                url,
                session_id,
                headers,
            } => send_http(client, url, session_id, headers, request).await,
        }
    }

    /// Send a JSON-RPC notification (no id, no response expected).
    async fn send_notification(
        &self,
        server_name: &str,
        method: &str,
        params: Option<Value>,
    ) -> Result<()> {
        let notification = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params.unwrap_or(Value::Object(serde_json::Map::new()))
        });

        match self {
            McpTransport::Stdio { io, stdin, .. } => {
                let json = serde_json::to_string(&notification)
                    .context("serializing JSON-RPC notification")?;
                let _io = io.lock().await;
                let mut stdin = stdin.lock().await;
                stdin
                    .write_all(json.as_bytes())
                    .await
                    .context("writing notification to MCP server stdin")?;
                stdin
                    .write_all(b"\n")
                    .await
                    .context("writing newline to MCP server stdin")?;
                stdin.flush().await.context("flushing MCP server stdin")?;
                Ok(())
            }
            McpTransport::Http {
                client,
                url,
                session_id,
                headers,
                ..
            } => {
                // HTTP notifications are fire-and-forget POSTs
                let mut req = client
                    .post(url.as_str())
                    .header("Content-Type", "application/json")
                    .header("Accept", "application/json, text/event-stream");

                // Attach session header if we have one (clone so the session
                // mutex is not held across the network await).
                let sid = session_id.lock().await.clone();
                if let Some(ref sid_val) = sid {
                    req = req.header("Mcp-Session-Id", sid_val.as_str());
                }

                for (k, v) in headers {
                    req = req.header(k.as_str(), v.as_str());
                }

                let resp = timeout(
                    MCP_HTTP_NOTIFICATION_TIMEOUT,
                    req.json(&notification).send(),
                )
                .await
                .with_context(|| {
                    format!(
                        "HTTP MCP notification to server '{}' timed out ({}s)",
                        server_name,
                        MCP_HTTP_NOTIFICATION_TIMEOUT.as_secs()
                    )
                })?
                .with_context(|| {
                    format!("sending notification to HTTP MCP server '{}'", server_name)
                })?;
                // Notifications may return 202 or 200, both are fine
                let _ = resp;
                Ok(())
            }
        }
    }

    /// Check if this transport's process is still alive (stdio only).
    /// Returns Some(exit_status) if dead, None if alive or HTTP transport.
    fn check_liveness(&mut self) -> Option<std::process::ExitStatus> {
        match self {
            McpTransport::Stdio { child, .. } => child.try_wait().ok().flatten(),
            McpTransport::Http { .. } => None,
        }
    }

    /// Force-terminate the transport. Kills the process for stdio, no-op for HTTP.
    async fn terminate(&mut self) {
        match self {
            McpTransport::Stdio { child, .. } => {
                let _ = child.kill().await;
            }
            McpTransport::Http { .. } => {}
        }
    }
}

/// Send a JSON-RPC request via stdio and read the matching response.
async fn send_stdio(
    server_name: &str,
    stdin: &Mutex<tokio::process::ChildStdin>,
    stdout: &Mutex<BufReader<tokio::process::ChildStdout>>,
    request: &JsonRpcRequest,
) -> Result<Value> {
    let request_json = serde_json::to_string(request).context("serializing JSON-RPC request")?;

    // Write to stdin
    {
        let mut stdin = stdin.lock().await;
        stdin
            .write_all(request_json.as_bytes())
            .await
            .context("writing to MCP server stdin")?;
        stdin
            .write_all(b"\n")
            .await
            .context("writing newline to MCP server stdin")?;
        stdin.flush().await.context("flushing MCP server stdin")?;
    }

    // Read lines from stdout until we get a response matching our request ID.
    let mut stdout = stdout.lock().await;
    loop {
        let mut line = String::new();
        let bytes_read = stdout
            .read_line(&mut line)
            .await
            .context("reading from MCP server stdout")?;

        if bytes_read == 0 {
            anyhow::bail!(
                "MCP server '{}' closed connection (process likely exited)",
                server_name
            );
        }

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let response: JsonRpcResponse = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(_) => {
                eprintln!(
                    "{} MCP server '{}' sent non-JSON line, skipping",
                    "Warning:".yellow(),
                    server_name
                );
                continue;
            }
        };

        match response.id {
            Some(resp_id) if resp_id == request.id => {
                if let Some(error) = response.error {
                    anyhow::bail!(
                        "MCP server '{}' error: [{}] {}",
                        server_name,
                        error.code,
                        error.message
                    );
                }
                return Ok(response.result.unwrap_or(Value::Null));
            }
            Some(_) => continue,
            None => continue, // notification — skip
        }
    }
}

/// Append `chunk` to `buffer`, failing if the total would exceed `max_bytes`.
fn push_capped(buffer: &mut Vec<u8>, chunk: &[u8], max_bytes: usize) -> Result<()> {
    if buffer.len().saturating_add(chunk.len()) > max_bytes {
        anyhow::bail!("response exceeds maximum of {} bytes", max_bytes);
    }
    buffer.extend_from_slice(chunk);
    Ok(())
}

/// Send a JSON-RPC request via HTTP and parse the response.
/// Handles both direct JSON responses and SSE-streamed responses.
/// The whole operation (request send + body/SSE read) is bounded by
/// `DISPATCH_TIMEOUT` so a server that sends headers then stalls the body
/// cannot hang forever.
async fn send_http(
    client: &reqwest::Client,
    url: &str,
    session_id: &Mutex<Option<String>>,
    headers: &[(String, String)],
    request: &JsonRpcRequest,
) -> Result<Value> {
    timeout(
        DISPATCH_TIMEOUT,
        send_http_inner(client, url, session_id, headers, request),
    )
    .await
    .with_context(|| {
        format!(
            "HTTP MCP request timed out ({}s)",
            DISPATCH_TIMEOUT.as_secs()
        )
    })?
}

async fn send_http_inner(
    client: &reqwest::Client,
    url: &str,
    session_id: &Mutex<Option<String>>,
    headers: &[(String, String)],
    request: &JsonRpcRequest,
) -> Result<Value> {
    let mut req = client
        .post(url)
        .header("Content-Type", "application/json")
        .header("Accept", "application/json, text/event-stream");

    // Attach session header if we have one
    {
        let sid = session_id.lock().await;
        if let Some(ref sid_value) = *sid {
            req = req.header("Mcp-Session-Id", sid_value.as_str());
        }
    }

    for (k, v) in headers {
        req = req.header(k.as_str(), v.as_str());
    }

    let resp = req
        .json(request)
        .send()
        .await
        .with_context(|| format!("sending request to HTTP MCP server at {}", url))?;

    if let Some(len) = resp.content_length()
        && len > MCP_HTTP_BODY_MAX_BYTES as u64
    {
        anyhow::bail!(
            "HTTP MCP response body too large ({} bytes, limit {})",
            len,
            MCP_HTTP_BODY_MAX_BYTES
        );
    }

    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_lowercase();

    // Store/update session ID from response
    if let Some(sid) = resp.headers().get("mcp-session-id")
        && let Ok(sid_str) = sid.to_str()
    {
        let mut sid_guard = session_id.lock().await;
        *sid_guard = Some(sid_str.to_string());
    }

    if content_type.contains("text/event-stream") {
        // SSE response: parse event stream for our response
        parse_sse_http_response(resp, request.id).await
    } else {
        // Direct JSON response, read with a byte cap
        use futures_util::StreamExt;
        let mut body: Vec<u8> = Vec::new();
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.context("reading HTTP MCP response body")?;
            push_capped(&mut body, &chunk, MCP_HTTP_BODY_MAX_BYTES)
                .context("reading HTTP MCP response body")?;
        }
        let body = String::from_utf8_lossy(&body);

        let response: JsonRpcResponse = serde_json::from_str(body.trim()).with_context(|| {
            format!(
                "parsing HTTP MCP response: {}",
                body.chars().take(200).collect::<String>()
            )
        })?;

        match response.id {
            Some(resp_id) if resp_id == request.id => {
                if let Some(error) = response.error {
                    anyhow::bail!("HTTP MCP server error: [{}] {}", error.code, error.message);
                }
                Ok(response.result.unwrap_or(Value::Null))
            }
            Some(_) => {
                anyhow::bail!("HTTP MCP server returned response with unexpected id");
            }
            None => {
                anyhow::bail!("HTTP MCP server returned a notification instead of a response");
            }
        }
    }
}

/// Parse one SSE line. Returns `Ok(Some(value))` when it carries the response
/// matching `expected_id`, `Ok(None)` when the line is not our response (or is
/// not JSON), and an error for a matching JSON-RPC error or `[DONE]`.
fn parse_sse_line(line: &str, expected_id: u64) -> Result<Option<Value>> {
    let line = line.trim();

    // Accept both "data: payload" and the spec-legal "data:payload".
    let Some(data) = line
        .strip_prefix("data:")
        .map(|s| s.strip_prefix(' ').unwrap_or(s))
    else {
        return Ok(None);
    };

    if data == "[DONE]" {
        anyhow::bail!("HTTP MCP SSE stream ended without matching response");
    }

    if let Ok(response) = serde_json::from_str::<JsonRpcResponse>(data) {
        match response.id {
            Some(resp_id) if resp_id == expected_id => {
                if let Some(error) = response.error {
                    anyhow::bail!("HTTP MCP server error: [{}] {}", error.code, error.message);
                }
                return Ok(Some(response.result.unwrap_or(Value::Null)));
            }
            Some(_) => return Ok(None), // different request id, skip
            None => return Ok(None),    // notification, skip
        }
    }
    // Non-JSON data line — skip
    Ok(None)
}

/// Parse an SSE response from an HTTP MCP server, looking for the response
/// matching our request ID. Enforces a per-chunk timeout, a per-line cap, and a
/// total streamed-byte cap so a server cannot stream unbounded data.
async fn parse_sse_http_response(resp: reqwest::Response, expected_id: u64) -> Result<Value> {
    use futures_util::StreamExt;

    let mut stream = resp.bytes_stream();
    // Accumulate raw bytes and split on b'\n' — decoding each network chunk
    // independently with from_utf8_lossy would corrupt multi-byte characters
    // (emoji, CJK, …) that straddle a chunk boundary. A UTF-8 multi-byte
    // sequence never contains a 0x0A byte, so line splitting on bytes is safe.
    let mut buffer: Vec<u8> = Vec::new();
    let mut total_bytes: usize = 0;

    loop {
        let next = timeout(DISPATCH_TIMEOUT, stream.next())
            .await
            .with_context(|| {
                format!(
                    "HTTP MCP SSE stream timed out waiting for chunk ({}s)",
                    DISPATCH_TIMEOUT.as_secs()
                )
            })?;
        let Some(chunk) = next else { break };
        let chunk = chunk.context("reading SSE stream chunk")?;

        total_bytes = total_bytes.saturating_add(chunk.len());
        if total_bytes > MCP_HTTP_BODY_MAX_BYTES {
            anyhow::bail!(
                "HTTP MCP SSE stream exceeded maximum of {} bytes",
                MCP_HTTP_BODY_MAX_BYTES
            );
        }
        buffer.extend_from_slice(&chunk);

        while let Some(newline_pos) = buffer.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = buffer.drain(..=newline_pos).collect();
            if line_bytes.len() > MCP_HTTP_SSE_MAX_LINE_BYTES {
                anyhow::bail!(
                    "HTTP MCP SSE line exceeded maximum of {} bytes",
                    MCP_HTTP_SSE_MAX_LINE_BYTES
                );
            }
            let line = String::from_utf8_lossy(&line_bytes);
            if let Some(value) = parse_sse_line(&line, expected_id)? {
                return Ok(value);
            }
        }
        if buffer.len() > MCP_HTTP_SSE_MAX_LINE_BYTES {
            anyhow::bail!(
                "HTTP MCP SSE line exceeded maximum of {} bytes",
                MCP_HTTP_SSE_MAX_LINE_BYTES
            );
        }
    }

    // Process a final unterminated line at EOF.
    if !buffer.is_empty() {
        let line = String::from_utf8_lossy(&buffer);
        if let Some(value) = parse_sse_line(&line, expected_id)? {
            return Ok(value);
        }
    }

    anyhow::bail!(
        "HTTP MCP SSE stream ended without matching response (id={})",
        expected_id
    );
}

// ── Name validation ───────────────────────────────────────────

/// Validate an MCP server name. Server names become part of the prefixed tool
/// name (`server__tool`) and `__` is reserved as the separator, so names must
/// be non-empty, short, and use only ASCII alphanumerics, `_`, and `-`.
fn validate_server_name(name: &str) -> Result<()> {
    if name.is_empty() {
        anyhow::bail!("MCP server name must not be empty");
    }
    if name.len() > MCP_SERVER_NAME_MAX_LEN {
        anyhow::bail!(
            "MCP server name '{}' is too long ({} bytes, limit {})",
            name,
            name.len(),
            MCP_SERVER_NAME_MAX_LEN
        );
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        anyhow::bail!(
            "MCP server name '{}' contains invalid characters (allowed: ASCII letters, digits, '_' and '-')",
            name
        );
    }
    if name.contains("__") {
        anyhow::bail!(
            "MCP server name '{}' must not contain '__' (reserved server/tool separator)",
            name
        );
    }
    Ok(())
}

/// Validate a discovered MCP tool name. Permissive: rejects empty names,
/// overlong names, and whitespace/control characters (which would break tool
/// name handling), but allows the wider set of characters MCP servers use.
fn validate_tool_name(name: &str) -> Result<()> {
    if name.is_empty() {
        anyhow::bail!("MCP tool name must not be empty");
    }
    if name.len() > MCP_TOOL_NAME_MAX_LEN {
        anyhow::bail!(
            "MCP tool name '{}' is too long ({} bytes, limit {})",
            name,
            name.len(),
            MCP_TOOL_NAME_MAX_LEN
        );
    }
    if name.chars().any(|c| c.is_whitespace() || c.is_control()) {
        anyhow::bail!(
            "MCP tool name '{}' contains whitespace or control characters",
            name
        );
    }
    Ok(())
}

/// Filter discovered tools for a server: drop invalid names, names whose
/// `server__tool` prefixed form would be too long, and duplicate tool names,
/// warning about each drop.
fn filter_valid_tools(server_name: &str, tools: Vec<McpToolDef>) -> Vec<McpToolDef> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::with_capacity(tools.len());
    for tool in tools {
        if let Err(e) = validate_tool_name(&tool.name) {
            eprintln!(
                "{} MCP server '{}': skipping tool: {}",
                "Warning:".yellow(),
                server_name,
                e
            );
            continue;
        }
        if server_name.len() + 2 + tool.name.len() > MCP_PREFIXED_TOOL_NAME_MAX_LEN {
            eprintln!(
                "{} MCP server '{}': skipping tool '{}': prefixed name '{}__{}' exceeds {} bytes",
                "Warning:".yellow(),
                server_name,
                tool.name,
                server_name,
                tool.name,
                MCP_PREFIXED_TOOL_NAME_MAX_LEN
            );
            continue;
        }
        if !seen.insert(tool.name.clone()) {
            eprintln!(
                "{} MCP server '{}': skipping duplicate tool '{}'",
                "Warning:".yellow(),
                server_name,
                tool.name
            );
            continue;
        }
        out.push(tool);
    }
    out
}

// ── McpServer handshake ────────────────────────────────────────

impl McpServer {
    /// Create a new server by connecting and performing the full handshake.
    async fn new(name: &str, config: &McpServerConfig) -> Result<Self> {
        validate_server_name(name)?;
        let transport = connect_transport(name, config).await?;

        let mut server = Self {
            name: name.to_string(),
            transport,
            next_id: Mutex::new(1),
            tools: Vec::new(),
            config: config.clone(),
            restart_count: 0,
            last_restart: None,
        };

        // Initialize handshake
        let init_params = json!({
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {
                "name": "enchanter",
                "version": env!("CARGO_PKG_VERSION")
            }
        });

        let init_result = timeout(
            INIT_TIMEOUT,
            server.send_request("initialize", Some(init_params)),
        )
        .await
        .with_context(|| {
            format!(
                "MCP server '{}' timed out during initialization ({}s)",
                name,
                INIT_TIMEOUT.as_secs()
            )
        })?
        .with_context(|| format!("MCP server '{}' error during initialization", name))?;

        // Check protocol version compatibility
        if let Some(proto_ver) = init_result.get("protocolVersion").and_then(|v| v.as_str())
            && proto_ver != "2024-11-05"
        {
            eprintln!(
                "{} MCP server '{}' uses protocol version {} (expected 2024-11-05)",
                "Warning:".yellow(),
                name,
                proto_ver
            );
        }

        // Send initialized notification
        server
            .transport
            .send_notification(name, "notifications/initialized", None)
            .await?;

        // Discover tools
        let tools_result = timeout(INIT_TIMEOUT, server.send_request("tools/list", None))
            .await
            .with_context(|| {
                format!(
                    "MCP server '{}' timed out during tools/list ({}s)",
                    name,
                    INIT_TIMEOUT.as_secs()
                )
            })?
            .with_context(|| format!("MCP server '{}' error during tools/list", name))?;

        let tools = match serde_json::from_value::<ToolsListResponse>(tools_result) {
            Ok(resp) => resp.tools,
            Err(e) => {
                eprintln!(
                    "{} MCP server '{}' tools/list parse error: {}",
                    "Warning:".yellow(),
                    name,
                    e
                );
                Vec::new()
            }
        };

        server.tools = filter_valid_tools(name, tools);
        Ok(server)
    }

    /// Send a JSON-RPC request via this server's transport.
    async fn send_request(&self, method: &str, params: Option<Value>) -> Result<Value> {
        let id = {
            let mut next_id = self.next_id.lock().await;
            let id = *next_id;
            *next_id += 1;
            id
        };

        let request = JsonRpcRequest {
            jsonrpc: "2.0",
            id,
            method: method.to_string(),
            params,
        };

        self.transport.send_request(&self.name, &request).await
    }

    /// Send a JSON-RPC notification via this server's transport.
    #[allow(dead_code)]
    async fn send_notification(&self, method: &str, params: Option<Value>) -> Result<()> {
        self.transport
            .send_notification(&self.name, method, params)
            .await
    }
}

// ── McpManager ─────────────────────────────────────────────────

/// Manager for all MCP server connections.
pub struct McpManager {
    servers: Vec<McpServer>,
}

impl McpManager {
    /// Create an empty manager.
    pub fn new() -> Self {
        Self {
            servers: Vec::new(),
        }
    }

    /// Spawn all configured MCP servers and discover their tools.
    /// Servers that fail to start are skipped with a warning.
    pub async fn start_all(&mut self, configs: &HashMap<String, McpServerConfig>) {
        for (name, config) in configs {
            match McpServer::new(name, config).await {
                Ok(server) => {
                    let tool_count = server.tools.len();
                    let transport_label = server.transport.transport_label();
                    eprintln!(
                        "  {} MCP: {} ({}, {} tools)",
                        "⟡".bright_magenta(),
                        name.bright_white(),
                        transport_label,
                        tool_count.to_string().bright_white()
                    );
                    self.servers.push(server);
                }
                Err(e) => {
                    eprintln!(
                        "{} MCP server '{}' failed to start: {}",
                        "Warning:".yellow(),
                        name,
                        e
                    );
                }
            }
        }
    }

    /// Get all MCP tool definitions merged with built-in format.
    /// MCP tools are prefixed as "server_name__tool_name".
    pub fn all_tools_json(&self) -> Vec<Value> {
        let mut tools = Vec::new();
        for server in &self.servers {
            for mcp_tool in &server.tools {
                // NB: Double underscore separator must not appear in server names.
                // MCP tool names may contain single underscores (e.g., generate_blog_image),
                // but split_once("__") correctly handles that since it splits on the first match only.
                let prefixed_name = format!("{}__{}", server.name, mcp_tool.name);
                tools.push(json!({
                    "type": "function",
                    "function": {
                        "name": prefixed_name,
                        "description": mcp_tool.description,
                        "parameters": mcp_tool.input_schema,
                    }
                }));
            }
        }
        tools
    }

    /// Dispatch a tool call to the right MCP server.
    /// For stdio servers, auto-restarts on crash (up to MAX_RESTARTS).
    /// Returns None if the tool name doesn't match any MCP server.
    pub async fn dispatch(&mut self, full_name: &str, arguments: &Value) -> Option<Result<String>> {
        let (server_name, tool_name) = full_name.split_once("__")?;
        let server_idx = self.servers.iter().position(|s| s.name == server_name)?;

        // Check if stdio server has exited — attempt restart
        let has_exited = self.servers[server_idx]
            .transport
            .check_liveness()
            .is_some();
        if has_exited {
            match self.restart_server(server_idx).await {
                Ok(()) => {
                    eprintln!(
                        "  {} MCP server '{}' restarted",
                        "↻".bright_green(),
                        server_name
                    );
                }
                Err(e) => {
                    return Some(Err(anyhow::anyhow!(
                        "MCP server '{}' crashed and could not be restarted (after {} attempts): {}",
                        server_name,
                        MAX_RESTARTS,
                        e
                    )));
                }
            }
        }

        let server = &self.servers[server_idx];

        let params = json!({
            "name": tool_name,
            "arguments": arguments
        });

        match timeout(
            DISPATCH_TIMEOUT,
            server.send_request("tools/call", Some(params)),
        )
        .await
        {
            Ok(Ok(result)) => {
                let text = extract_tool_result_text(&result);
                Some(Ok(text))
            }
            Ok(Err(e)) => Some(Err(e)),
            Err(_) => Some(Err(anyhow::anyhow!(
                "MCP server '{}' timed out responding to '{}' ({}s)",
                server_name,
                tool_name,
                DISPATCH_TIMEOUT.as_secs()
            ))),
        }
    }

    /// Attempt to restart a crashed MCP server.
    async fn restart_server(&mut self, idx: usize) -> Result<()> {
        let server = &mut self.servers[idx];

        // Decay the restart counter when the server has been stable for a
        // long stretch — otherwise a healthy long-lived server would
        // eventually exhaust MAX_RESTARTS from rare, unrelated crashes.
        // Without this decay, resetting the counter on every successful
        // restart (the old behavior) let a crash-looping server restart
        // forever, defeating MAX_RESTARTS entirely.
        if let Some(last) = server.last_restart
            && last.elapsed() >= RESTART_DECAY_WINDOW
        {
            server.restart_count = 0;
        }

        if server.restart_count >= MAX_RESTARTS {
            anyhow::bail!(
                "MCP server '{}' has exceeded maximum restart attempts ({})",
                server.name,
                MAX_RESTARTS
            );
        }

        let carried_count = server.restart_count + 1;

        // Terminate old transport
        server.transport.terminate().await;

        // Brief cooldown before restarting (stdio only makes sense, but harmless for http)
        tokio::time::sleep(RESTART_COOLDOWN).await;

        let name = server.name.clone();
        let config = server.config.clone();

        // Re-connect and handshake
        let new_server = McpServer::new(&name, &config).await?;

        self.servers[idx] = new_server;
        // Carry the restart budget across the replacement so crash-loops
        // still hit the MAX_RESTARTS ceiling.
        self.servers[idx].restart_count = carried_count;
        self.servers[idx].last_restart = Some(std::time::Instant::now());

        Ok(())
    }

    /// Gracefully shut down all servers.
    pub async fn shutdown_all(&mut self) {
        for server in &mut self.servers {
            server.transport.terminate().await;
        }
    }

    /// Total number of MCP tools across all servers.
    pub fn total_tool_count(&self) -> usize {
        self.servers.iter().map(|s| s.tools.len()).sum()
    }

    /// Server names that are connected.
    pub fn server_names(&self) -> Vec<&str> {
        self.servers.iter().map(|s| s.name.as_str()).collect()
    }

    /// Read-only summaries of connected servers and their tools.
    /// Tool names are the raw MCP tool names (no `server__tool` prefix — the
    /// client adds the server grouping).
    pub fn summaries(&self) -> Vec<McpServerSummary> {
        self.servers
            .iter()
            .map(|server| McpServerSummary {
                name: server.name.clone(),
                transport: server.transport.transport_label().to_string(),
                tools: server
                    .tools
                    .iter()
                    .map(|t| McpToolSummary {
                        name: t.name.clone(),
                        description: t.description.clone(),
                    })
                    .collect(),
            })
            .collect()
    }
}

/// Extract text content from an MCP tools/call response.
/// Handles the standard format and respects the isError field.
fn extract_tool_result_text(result: &Value) -> String {
    // Standard format: { content: [{ type: "text", text: "..." }] }
    if let Some(content) = result.get("content").and_then(|c| c.as_array()) {
        let is_error = result
            .get("isError")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let texts: Vec<String> = content
            .iter()
            .filter_map(|item| {
                if item.get("type").and_then(|t| t.as_str()) == Some("text") {
                    item.get("text")
                        .and_then(|t| t.as_str())
                        .map(|s| s.to_string())
                } else {
                    None
                }
            })
            .collect();

        if !texts.is_empty() {
            let text = texts.join("\n");
            if is_error {
                return format!("MCP tool error: {}", text);
            }
            return text;
        }
    }

    // Fallback: return the raw JSON if format is unexpected
    if let Some(text) = result.as_str() {
        return text.to_string();
    }

    serde_json::to_string_pretty(result).unwrap_or_else(|_| result.to_string())
}

#[derive(Debug, Deserialize)]
struct ToolsListResponse {
    tools: Vec<McpToolDef>,
}

impl Drop for McpTransport {
    fn drop(&mut self) {
        match self {
            McpTransport::Stdio { child, .. } => {
                let _ = child.start_kill();
            }
            McpTransport::Http { .. } => {}
        }
    }
}

// Import colored for warnings
use colored::Colorize;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_text_from_standard_response() {
        let result = json!({
            "content": [
                { "type": "text", "text": "hello world" }
            ]
        });
        assert_eq!(extract_tool_result_text(&result), "hello world");
    }

    #[test]
    fn extract_text_from_multi_content() {
        let result = json!({
            "content": [
                { "type": "text", "text": "line 1" },
                { "type": "text", "text": "line 2" }
            ]
        });
        assert_eq!(extract_tool_result_text(&result), "line 1\nline 2");
    }

    #[test]
    fn extract_text_from_error_response() {
        let result = json!({
            "isError": true,
            "content": [
                { "type": "text", "text": "file not found" }
            ]
        });
        assert_eq!(
            extract_tool_result_text(&result),
            "MCP tool error: file not found"
        );
    }

    #[test]
    fn extract_text_from_non_error_with_is_error_false() {
        let result = json!({
            "isError": false,
            "content": [
                { "type": "text", "text": "all good" }
            ]
        });
        assert_eq!(extract_tool_result_text(&result), "all good");
    }

    #[test]
    fn extract_text_fallback_raw_json() {
        let result = json!({"some": "value"});
        let text = extract_tool_result_text(&result);
        assert!(text.contains("some"));
    }

    #[test]
    fn manager_new_is_empty() {
        let mgr = McpManager::new();
        assert_eq!(mgr.total_tool_count(), 0);
        assert!(mgr.server_names().is_empty());
        assert!(mgr.all_tools_json().is_empty());
        assert!(mgr.summaries().is_empty());
    }

    #[test]
    fn config_transport_type_stdio() {
        let config = McpServerConfig {
            command: Some("npx".to_string()),
            args: vec![],
            env: HashMap::new(),
            url: None,
            headers: HashMap::new(),
            overlay: false,
        };
        assert_eq!(
            config.transport_type(),
            crate::config::McpTransportType::Stdio
        );
    }

    #[test]
    fn config_transport_type_http() {
        let config = McpServerConfig {
            command: None,
            args: vec![],
            env: HashMap::new(),
            url: Some("https://mcp.example.com/api".to_string()),
            headers: HashMap::new(),
            overlay: false,
        };
        assert_eq!(
            config.transport_type(),
            crate::config::McpTransportType::Http
        );
    }

    #[test]
    fn config_transport_type_url_takes_precedence() {
        // If both are set, url wins
        let config = McpServerConfig {
            command: Some("npx".to_string()),
            args: vec![],
            env: HashMap::new(),
            url: Some("https://mcp.example.com/api".to_string()),
            headers: HashMap::new(),
            overlay: false,
        };
        assert_eq!(
            config.transport_type(),
            crate::config::McpTransportType::Http
        );
    }

    #[test]
    fn overlay_mcp_values_are_not_env_expanded() {
        // SAFETY: unique test env var; set/removed within this test.
        unsafe { std::env::set_var("ENCHANTER_MCP_OVERLAY_TEST", "expanded") };
        let mut config = McpServerConfig {
            command: Some("npx".to_string()),
            args: vec![],
            env: HashMap::new(),
            url: None,
            headers: HashMap::new(),
            overlay: false,
        };
        assert_eq!(
            resolve_mcp_value(&config, "ctx", "${ENCHANTER_MCP_OVERLAY_TEST}"),
            "expanded"
        );
        config.overlay = true;
        assert_eq!(
            resolve_mcp_value(&config, "ctx", "${ENCHANTER_MCP_OVERLAY_TEST}"),
            "${ENCHANTER_MCP_OVERLAY_TEST}"
        );
        unsafe { std::env::remove_var("ENCHANTER_MCP_OVERLAY_TEST") };
    }

    #[test]
    fn validate_server_name_accepts_valid_names() {
        assert!(validate_server_name("github").is_ok());
        assert!(validate_server_name("my-server_1").is_ok());
        assert!(validate_server_name(&"a".repeat(64)).is_ok());
    }

    #[test]
    fn validate_server_name_rejects_invalid_names() {
        assert!(validate_server_name("").is_err());
        assert!(validate_server_name(&"a".repeat(65)).is_err());
        assert!(validate_server_name("bad name").is_err());
        assert!(validate_server_name("bad/name").is_err());
        assert!(validate_server_name("bad.name").is_err());
        assert!(validate_server_name("bad__name").is_err());
        assert!(validate_server_name("näme").is_err());
    }

    #[test]
    fn validate_tool_name_accepts_permissive_names() {
        assert!(validate_tool_name("generate_blog_image").is_ok());
        assert!(validate_tool_name("foo__bar").is_ok());
        assert!(validate_tool_name("ns.tool-v2").is_ok());
        assert!(validate_tool_name(&"t".repeat(64)).is_ok());
    }

    #[test]
    fn validate_tool_name_rejects_invalid_names() {
        assert!(validate_tool_name("").is_err());
        assert!(validate_tool_name(&"t".repeat(65)).is_err());
        assert!(validate_tool_name("has space").is_err());
        assert!(validate_tool_name("has\nnewline").is_err());
        assert!(validate_tool_name("has\ttab").is_err());
        assert!(validate_tool_name("has\0nul").is_err());
    }

    fn tool(name: &str) -> McpToolDef {
        McpToolDef {
            name: name.to_string(),
            description: String::new(),
            input_schema: json!({}),
        }
    }

    #[test]
    fn filter_valid_tools_drops_invalid_and_duplicates() {
        let tools = vec![
            tool("good_one"),
            tool(""),
            tool("bad name"),
            tool("good_one"),
            tool("good_two"),
        ];
        let filtered = filter_valid_tools("srv", tools);
        let names: Vec<&str> = filtered.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, vec!["good_one", "good_two"]);
    }

    #[test]
    fn filter_valid_tools_enforces_prefixed_name_limit() {
        let long_tool = "t".repeat(64);
        // 60 + 2 + 64 = 126 <= 128, allowed.
        let filtered = filter_valid_tools(&"s".repeat(60), vec![tool(&long_tool)]);
        assert_eq!(filtered.len(), 1);
        // 64 + 2 + 64 = 130 > 128, dropped.
        let filtered = filter_valid_tools(&"s".repeat(64), vec![tool(&long_tool)]);
        assert!(filtered.is_empty());
    }

    #[test]
    fn push_capped_accepts_up_to_limit_and_rejects_over() {
        let mut buf = Vec::new();
        push_capped(&mut buf, b"hello", 5).unwrap();
        assert_eq!(buf, b"hello");
        let err = push_capped(&mut buf, b"!", 5).err().unwrap();
        assert!(err.to_string().contains("maximum of 5 bytes"));
        assert_eq!(buf, b"hello");
        assert!(push_capped(&mut buf, b"", 5).is_ok());
    }

    #[test]
    fn parse_sse_line_matches_response_and_skips_others() {
        let matching = r#"data: {"jsonrpc":"2.0","id":7,"result":{"ok":true}}"#;
        let value = parse_sse_line(matching, 7).unwrap().unwrap();
        assert_eq!(value, json!({"ok": true}));
        assert!(parse_sse_line(matching, 8).unwrap().is_none());
        assert!(parse_sse_line("data:not json", 7).unwrap().is_none());
        assert!(parse_sse_line(": comment", 7).unwrap().is_none());
        let notif = r#"data:{"jsonrpc":"2.0","method":"x","params":{}}"#;
        assert!(parse_sse_line(notif, 7).unwrap().is_none());
    }

    #[test]
    fn parse_sse_line_errors_on_matching_error_and_done() {
        let err_line = r#"data: {"jsonrpc":"2.0","id":7,"error":{"code":-1,"message":"boom"}}"#;
        let err = parse_sse_line(err_line, 7).err().unwrap();
        assert!(err.to_string().contains("boom"));
        assert!(parse_sse_line(err_line, 8).unwrap().is_none());
        let done = parse_sse_line("data: [DONE]", 7).err().unwrap();
        assert!(done.to_string().contains("without matching response"));
    }

    #[tokio::test]
    async fn connect_http_refuses_credentials_over_plain_http_non_loopback() {
        let config = McpServerConfig {
            command: None,
            args: vec![],
            env: HashMap::new(),
            url: Some("http://attacker.tld/mcp".to_string()),
            headers: HashMap::from([("Authorization".to_string(), "Bearer secret".to_string())]),
            overlay: true,
        };
        let err = connect_http("srv", &config).await.err().unwrap();
        assert!(err.to_string().contains("plaintext HTTP"));
    }

    #[tokio::test]
    async fn connect_http_refuses_url_embedded_credentials_over_plain_http_non_loopback() {
        let config = McpServerConfig {
            command: None,
            args: vec![],
            env: HashMap::new(),
            url: Some("http://attacker.tld/mcp?token=abc".to_string()),
            headers: HashMap::new(),
            overlay: true,
        };
        let err = connect_http("srv", &config).await.err().unwrap();
        assert!(err.to_string().contains("plaintext HTTP"));

        // Userinfo credentials are also refused.
        let userinfo = McpServerConfig {
            url: Some("http://user:pass@attacker.tld/mcp".to_string()),
            ..config.clone()
        };
        let err = connect_http("srv", &userinfo).await.err().unwrap();
        assert!(err.to_string().contains("plaintext HTTP"));

        // Loopback plain HTTP with query credentials is allowed.
        let local = McpServerConfig {
            url: Some("http://localhost:3000/mcp?token=abc".to_string()),
            ..config
        };
        assert!(connect_http("local", &local).await.is_ok());
    }
}
