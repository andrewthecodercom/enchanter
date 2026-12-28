//! OpenAI-compatible chat completions client.
//!
//! The streaming SSE parser (data: prefix, [DONE] sentinel, delta accumulation)
//! follows the OpenAI Chat Completions streaming protocol as implemented in
//! OpenCode's provider layer (opencode/packages/opencode/src/provider/provider.ts)
//! which wraps SSE responses with timeout handling. enchanter reimplements the
//! same protocol directly in Rust using reqwest + futures_util::StreamExt.
//!
//! The tool_calls streaming accumulation pattern (index-keyed ToolCallAccum
//! map that merges delta objects into complete tool call structs) mirrors the
//! approach used by OpenCode's SDK integration and hermes-agent's streaming
//! response handler (hermes-agent/run_agent.py _process_streaming_response).
//!
//! The Message/ToolCall/ChatResult type structure follows the OpenAI API shape
//! but was also informed by hermes-agent's message dict convention
//! (hermes-agent/run_agent.py message assembly).

use anyhow::{Context, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::time::Duration;

use crate::config::RetryConfig;

// ── Message model ──────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".into(),
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    #[allow(dead_code)]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".into(),
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn assistant_with_tools(tool_calls: Vec<ToolCall>, content: Option<String>) -> Self {
        Self {
            role: "assistant".into(),
            content,
            tool_calls: Some(tool_calls),
            tool_call_id: None,
        }
    }

    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: "tool".into(),
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
        }
    }

    /// Whether this assistant message contains tool calls.
    #[allow(dead_code)]
    pub fn has_tool_calls(&self) -> bool {
        self.tool_calls.as_ref().is_some_and(|tc| !tc.is_empty())
    }
}

// ── Tool call types ─────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

/// Accumulator for streaming tool call deltas.
#[derive(Debug, Default)]
struct ToolCallAccum {
    id: String,
    call_type: String,
    name: String,
    arguments: String,
}

// ── Result type for chat calls ──────────────────────────────────

/// Token usage as reported by the provider. Some providers omit this,
/// especially on streaming responses; callers should fall back to estimates.
#[derive(Debug, Clone, Copy, Default)]
pub struct TokenUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
}

#[derive(Debug)]
pub struct ChatResult {
    pub content: Option<String>,
    pub tool_calls: Option<Vec<ToolCall>>,
    pub usage: Option<TokenUsage>,
}

impl ChatResult {
    pub fn has_tool_calls(&self) -> bool {
        self.tool_calls.as_ref().is_some_and(|tc| !tc.is_empty())
    }
}

// ── API request/response types ──────────────────────────────────

#[derive(Debug, Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [Message],
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a Value>,
}

#[derive(Debug, Deserialize)]
struct ChatResponse {
    choices: Vec<Choice>,
    usage: Option<RawUsage>,
}

#[derive(Debug, Deserialize)]
struct Choice {
    message: ResponseMessage,
}

#[derive(Debug, Deserialize)]
struct ResponseMessage {
    content: Option<String>,
    tool_calls: Option<Vec<ToolCall>>,
}

/// Wire format for the `usage` object; all fields optional since some
/// providers return partial or missing counts.
#[derive(Debug, Deserialize)]
pub struct RawUsage {
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    total_tokens: Option<u64>,
}

impl RawUsage {
    /// Convert the wire usage object into a `TokenUsage`. A usage object with
    /// zero/missing prompt and completion counts (including an all-zero
    /// `"usage": {}` or one that only reports `total_tokens`) is treated as
    /// absent (`None`) so callers fall back to estimates instead of
    /// displaying 0 tokens / 0%. When prompt/completion are present, the total
    /// is kept coherent as `max(reported total, prompt + completion)`.
    fn to_usage(&self) -> Option<TokenUsage> {
        let p = self.prompt_tokens.unwrap_or(0);
        let c = self.completion_tokens.unwrap_or(0);
        if p == 0 && c == 0 {
            return None;
        }
        let total = self.total_tokens.unwrap_or(0).max(p + c);
        Some(TokenUsage {
            prompt_tokens: p,
            completion_tokens: c,
            total_tokens: total,
        })
    }
}

#[derive(Debug, Deserialize)]
struct StreamDelta {
    #[serde(default)]
    choices: Vec<StreamChoice>,
    usage: Option<RawUsage>,
}

#[derive(Debug, Deserialize)]
struct StreamChoice {
    #[serde(default)]
    delta: DeltaContent,
    finish_reason: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct DeltaContent {
    content: Option<String>,
    tool_calls: Option<Vec<DeltaToolCall>>,
}

#[derive(Debug, Deserialize)]
struct DeltaToolCall {
    index: Option<u64>,
    id: Option<String>,
    #[serde(rename = "type")]
    call_type: Option<String>,
    function: Option<DeltaToolCallFunction>,
}

#[derive(Debug, Deserialize)]
struct DeltaToolCallFunction {
    name: Option<String>,
    arguments: Option<String>,
}

// ── Retry/backoff ──────────────────────────────────────────────

/// Which HTTP statuses are worth retrying. 429 (rate limited) and every 5xx
/// are transient server-side conditions; other 4xx client errors (400, 401,
/// 403, 404, 422, …) are not.
fn is_retryable_status(status: u16) -> bool {
    status == 429 || (500..600).contains(&status)
}

/// Whether an error from `client.send()` warrants a retry: network-level
/// failures (connect/read timeouts, failed request dispatch). Non-transient
/// errors (auth, TLS, DNS) return immediately.
fn is_retryable_error(err: &reqwest::Error) -> bool {
    err.is_timeout() || err.is_connect() || err.is_request()
}

/// xorshift64* PRNG for backoff jitter — avoids pulling in a rand dependency
/// just for ±20% noise. Seeded once per thread from the system clock.
fn jitter_rand() -> f64 {
    use std::cell::Cell;
    use std::time::{SystemTime, UNIX_EPOCH};

    thread_local! {
        static STATE: Cell<u64> = const { Cell::new(0) };
    }
    STATE.with(|s| {
        let mut x = s.get();
        if x == 0 {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0) as u64;
            x = nanos | 1;
        }
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s.set(x);
        ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / ((1u64 << 53) as f64)
    })
}

/// Hard cap on a server-provided `Retry-After` wait. If the server asks for a
/// longer delay we return an error instead of retrying earlier than requested.
const MAX_RETRY_AFTER_MS: u64 = 300_000;

/// Maximum time to wait for response headers after sending a streaming request.
const STREAM_RESPONSE_HEADER_TIMEOUT: Duration = Duration::from_secs(120);

/// Maximum time to wait between streamed chunks before treating the stream
/// as stalled.
const STREAM_CHUNK_TIMEOUT: Duration = Duration::from_secs(120);

/// Maximum size of a single SSE line (an unterminated line buffered across
/// chunks). Prevents a malicious/broken server from growing the buffer without
/// bound.
const MAX_SSE_LINE_BYTES: usize = 1024 * 1024;

/// Maximum size of a non-streaming JSON response body.
const MAX_NON_STREAM_RESPONSE_BYTES: usize = 16 * 1024 * 1024;

/// Maximum size of an error response body included in an error message.
const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

/// Maximum time to wait for an error response body after a non-success status.
const ERROR_BODY_TIMEOUT: Duration = Duration::from_secs(30);

/// Backoff delay (including ±20% jitter) for a retry attempt.
///
/// Exponential: `base_delay_ms * 2^attempt`, capped at `max_delay_ms`.
/// Returns a duration within `[expected * 0.8, expected * 1.2]` of the
/// un-jittered delay.
fn compute_backoff_delay(attempt: u32, base_delay_ms: u64, max_delay_ms: u64) -> Duration {
    let base_ms = base_delay_ms
        .saturating_mul(2u64.saturating_pow(attempt))
        .min(max_delay_ms);
    let scaled = base_ms as f64 * (0.8 + 0.4 * jitter_rand());
    Duration::from_millis(scaled.round() as u64)
}

/// Compute the delay before the next retry. A server-provided `Retry-After`
/// delay is honoured exactly (never shortened to `max_delay_ms`, never
/// jittered earlier); if it exceeds `MAX_RETRY_AFTER_MS` we refuse to retry.
/// Without `Retry-After`, exponential backoff with jitter applies.
fn compute_retry_delay(
    attempt: u32,
    base_delay_ms: u64,
    max_delay_ms: u64,
    retry_after: Option<Duration>,
) -> Result<Duration> {
    match retry_after {
        Some(delay) => {
            let ms = u64::try_from(delay.as_millis()).unwrap_or(u64::MAX);
            if ms > MAX_RETRY_AFTER_MS {
                anyhow::bail!(
                    "server requested Retry-After of {}s, exceeding maximum wait of {}s",
                    delay.as_secs(),
                    MAX_RETRY_AFTER_MS / 1000
                );
            }
            Ok(delay)
        }
        None => Ok(compute_backoff_delay(attempt, base_delay_ms, max_delay_ms)),
    }
}

/// Parse a `Retry-After` header value: either delta-seconds or an HTTP-date
/// (IMF-fixdate / RFC 2822, plus the obsolete RFC 850 and asctime formats).
/// All dates are treated as UTC. Returns the wait duration relative to `now`;
/// a date in the past yields zero.
fn parse_retry_after(value: &str, now: chrono::DateTime<chrono::Utc>) -> Option<Duration> {
    let value = value.trim();
    if value.is_empty() {
        return None;
    }
    if let Ok(secs) = value.parse::<u64>() {
        return Some(Duration::from_secs(secs));
    }
    // RFC 850 dates carry a trailing " GMT" that the chrono format omits.
    let value_no_gmt = value
        .strip_suffix(" GMT")
        .or_else(|| value.strip_suffix(" gmt"))
        .unwrap_or(value);
    let target = chrono::DateTime::parse_from_rfc2822(value)
        .map(|dt| dt.with_timezone(&chrono::Utc))
        .or_else(|_| {
            chrono::NaiveDateTime::parse_from_str(value, "%a, %d %b %Y %H:%M:%S")
                .map(|ndt| ndt.and_utc())
        })
        // Obsolete RFC 850: "Sunday, 06-Nov-94 08:49:37 GMT".
        .or_else(|_| {
            chrono::NaiveDateTime::parse_from_str(value_no_gmt, "%A, %d-%b-%y %H:%M:%S")
                .map(|ndt| ndt.and_utc())
        })
        // Obsolete asctime: "Sun Nov  6 08:49:37 1994".
        .or_else(|_| {
            chrono::NaiveDateTime::parse_from_str(value, "%a %b %e %H:%M:%S %Y")
                .map(|ndt| ndt.and_utc())
        })
        .ok()?;
    let delta = target.signed_duration_since(now);
    Some(delta.to_std().unwrap_or(Duration::ZERO))
}

/// Read the `Retry-After` header from a response, if present, as a delay
/// relative to now.
fn retry_after_delay(response: &reqwest::Response) -> Option<Duration> {
    let raw = response
        .headers()
        .get(reqwest::header::RETRY_AFTER)?
        .to_str()
        .ok()?;
    parse_retry_after(raw, chrono::Utc::now())
}

/// Pause for the computed backoff (the delay already includes jitter).
async fn sleep_backoff(delay: Duration) {
    tokio::time::sleep(delay).await;
}

// ── Bounded body reads ─────────────────────────────────────────

/// Error marker used internally when a response body exceeds its byte cap.
/// Carries the bytes read up to the cap so error-response formatting can show
/// a truncated body instead of discarding it.
#[derive(Debug)]
struct BodyTooLarge {
    limit: usize,
    partial: Vec<u8>,
}

impl std::fmt::Display for BodyTooLarge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "response body exceeded maximum size of {} bytes",
            self.limit
        )
    }
}

impl std::error::Error for BodyTooLarge {}

/// Append `chunk` to `body` up to `max_bytes`. Returns true when the chunk
/// would exceed the cap; in that case only the prefix that fits is appended.
fn append_chunk_capped(body: &mut Vec<u8>, chunk: &[u8], max_bytes: usize) -> bool {
    if body.len().saturating_add(chunk.len()) > max_bytes {
        let remaining = max_bytes.saturating_sub(body.len());
        body.extend_from_slice(&chunk[..remaining]);
        true
    } else {
        body.extend_from_slice(chunk);
        false
    }
}

/// Read a response body incrementally, erroring if it exceeds `max_bytes`.
pub(crate) async fn read_body_capped(
    response: reqwest::Response,
    max_bytes: usize,
) -> Result<Vec<u8>> {
    use futures_util::StreamExt;
    let mut stream = response.bytes_stream();
    let mut body: Vec<u8> = Vec::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.context("reading response body")?;
        if append_chunk_capped(&mut body, &chunk, max_bytes) {
            return Err(anyhow::Error::new(BodyTooLarge {
                limit: max_bytes,
                partial: body,
            }));
        }
    }
    Ok(body)
}

/// Read an error response body with a short timeout and size cap, returning a
/// lossy string. Over-cap bodies are truncated with a marker rather than
/// failing, so the caller still sees the provider's error message.
async fn read_error_body(response: reqwest::Response) -> String {
    match tokio::time::timeout(
        ERROR_BODY_TIMEOUT,
        read_body_capped(response, MAX_ERROR_BODY_BYTES),
    )
    .await
    {
        Ok(Ok(bytes)) => String::from_utf8_lossy(&bytes).into_owned(),
        Ok(Err(e)) => {
            if let Some(over) = e.downcast_ref::<BodyTooLarge>() {
                let mut text = String::from_utf8_lossy(&over.partial).into_owned();
                text.push_str("… [truncated]");
                text
            } else {
                format!("(failed to read error body: {e})")
            }
        }
        Err(_) => "(timed out reading error body)".to_string(),
    }
}

// ── SSE stream parsing / accumulation ──────────────────────────

const MAX_SSE_ERROR_PREVIEW_CHARS: usize = 200;

/// Truncate a string to a short single-line preview for error messages.
fn truncated_preview(s: &str) -> String {
    let mut out: String = s.chars().take(MAX_SSE_ERROR_PREVIEW_CHARS).collect();
    if s.chars().count() > MAX_SSE_ERROR_PREVIEW_CHARS {
        out.push('…');
    }
    out
}

/// Extract a human-readable message from an `error` field value.
/// Handles `"error": "msg"` and `"error": {"message": "msg"}` (falling back
/// to the serialized value for other shapes). Null means no error.
fn provider_error_message(value: &Value) -> Option<String> {
    match value {
        Value::Null => None,
        Value::String(s) => Some(s.clone()),
        Value::Object(map) => Some(
            map.get("message")
                .and_then(|m| m.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| value.to_string()),
        ),
        other => Some(other.to_string()),
    }
}

fn extract_error_from_value(value: &Value) -> Option<String> {
    let err = value.get("error")?;
    provider_error_message(err)
}

/// Drain all complete (`\n`-terminated) lines from a raw byte buffer,
/// decoding each line only once its bytes are complete. This keeps
/// multi-byte UTF-8 characters split across network chunks intact.
fn drain_complete_lines(buffer: &mut Vec<u8>) -> Vec<String> {
    let mut lines = Vec::new();
    while let Some(pos) = buffer.iter().position(|&b| b == b'\n') {
        let mut line_bytes: Vec<u8> = buffer.drain(..=pos).collect();
        line_bytes.pop(); // drop the trailing '\n'
        lines.push(String::from_utf8_lossy(&line_bytes).into_owned());
    }
    lines
}

/// Resolve the accumulation key for a streamed tool call delta. Uses the
/// explicit `index` when present, otherwise falls back to the matching id's
/// existing position, a new position for a new id, or the current (last)
/// call position for anonymous continuation fragments.
fn resolve_tool_call_index(
    accum: &std::collections::BTreeMap<u64, ToolCallAccum>,
    delta: &DeltaToolCall,
) -> u64 {
    if let Some(idx) = delta.index {
        return idx;
    }
    if let Some(id) = &delta.id
        && !id.is_empty()
    {
        if let Some((&idx, _)) = accum.iter().find(|(_, a)| &a.id == id) {
            return idx;
        }
        return accum.keys().next_back().map(|k| k + 1).unwrap_or(0);
    }
    accum.keys().next_back().copied().unwrap_or(0)
}

/// Accumulated state of one streaming response.
#[derive(Debug, Default)]
struct StreamAccumulator {
    content: String,
    tool_calls: std::collections::BTreeMap<u64, ToolCallAccum>,
    usage: Option<TokenUsage>,
    finish_reason: Option<String>,
    done: bool,
    event_name: Option<String>,
}

const SUCCESS_FINISH_REASONS: &[&str] = &["stop", "tool_calls", "function_call"];

impl StreamAccumulator {
    /// Process one complete SSE line (without trailing newline).
    ///
    /// Each `data:` line is processed independently (no multi-line data
    /// accumulation); the providers/models targeted here emit single-line JSON
    /// payloads. Line endings are trimmed, so `\r\n` works.
    fn process_line<F>(&mut self, line: &str, on_token: &mut F) -> Result<()>
    where
        F: FnMut(&str),
    {
        let line = line.trim();
        if line.is_empty() {
            self.event_name = None;
            return Ok(());
        }
        // SSE comment line.
        if line.starts_with(':') {
            return Ok(());
        }
        if let Some(rest) = line.strip_prefix("event:") {
            let name = rest.strip_prefix(' ').unwrap_or(rest).trim();
            self.event_name = Some(name.to_string());
            return Ok(());
        }
        let Some(rest) = line.strip_prefix("data:") else {
            // Other SSE fields (id:, retry:) are ignored.
            return Ok(());
        };
        // SSE allows either "data: {...}" or "data:{...}".
        let data = rest.strip_prefix(' ').unwrap_or(rest);
        let event_name = self.event_name.take();
        self.process_data(data, event_name, on_token)
    }

    fn process_data<F>(
        &mut self,
        data: &str,
        event_name: Option<String>,
        on_token: &mut F,
    ) -> Result<()>
    where
        F: FnMut(&str),
    {
        let trimmed = data.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        if event_name.as_deref() == Some("error") {
            let message = serde_json::from_str::<Value>(trimmed)
                .ok()
                .and_then(|v| extract_error_from_value(&v).or_else(|| provider_error_message(&v)))
                .unwrap_or_else(|| truncated_preview(trimmed));
            anyhow::bail!("API stream error: {}", message);
        }
        if trimmed == "[DONE]" {
            self.done = true;
            return Ok(());
        }
        let value: Value = serde_json::from_str(trimmed).map_err(|e| {
            anyhow::anyhow!(
                "invalid JSON in stream data: {} (data: {:?})",
                e,
                truncated_preview(trimmed)
            )
        })?;
        if let Some(message) = extract_error_from_value(&value) {
            anyhow::bail!("API stream error: {}", message);
        }
        let delta: StreamDelta = serde_json::from_value(value).map_err(|e| {
            anyhow::anyhow!(
                "unexpected stream payload: {} (data: {:?})",
                e,
                truncated_preview(trimmed)
            )
        })?;
        if let Some(u) = &delta.usage
            && let Some(usage) = u.to_usage()
        {
            self.usage = Some(usage);
        }
        // Only the first choice is relevant; accumulating deltas from
        // multiple choices would mix independent completions.
        let Some(choice) = delta.choices.first() else {
            return Ok(());
        };

        if let Some(content) = &choice.delta.content
            && !content.is_empty()
        {
            self.content.push_str(content);
            on_token(content);
        }

        if let Some(tc_deltas) = &choice.delta.tool_calls {
            for tc_delta in tc_deltas {
                let idx = resolve_tool_call_index(&self.tool_calls, tc_delta);
                let entry = self.tool_calls.entry(idx).or_default();

                if let Some(id) = &tc_delta.id
                    && !id.is_empty()
                {
                    entry.id = id.clone();
                }
                if let Some(ct) = &tc_delta.call_type
                    && !ct.is_empty()
                {
                    entry.call_type = ct.clone();
                }
                if let Some(func) = &tc_delta.function {
                    if let Some(name) = &func.name {
                        if entry.name.is_empty() {
                            entry.name = name.clone();
                        } else if !name.is_empty() && entry.name != *name {
                            // Continuation fragment; skip identical repeats.
                            entry.name.push_str(name);
                        }
                    }
                    if let Some(args) = &func.arguments {
                        entry.arguments.push_str(args);
                    }
                }
            }
        }

        if let Some(fr) = &choice.finish_reason
            && !fr.is_empty()
            && fr != "null"
        {
            self.finish_reason = Some(fr.clone());
            match fr.as_str() {
                "length" => {
                    anyhow::bail!("stream truncated: finish_reason=length (max tokens reached)")
                }
                "content_filter" => {
                    anyhow::bail!(
                        "stream blocked by provider content filter (finish_reason=content_filter)"
                    )
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Whether the stream reached a normal completion: either the `[DONE]`
    /// sentinel or a successful finish_reason.
    fn finish_ok(&self) -> bool {
        self.done
            || self
                .finish_reason
                .as_deref()
                .is_some_and(|r| SUCCESS_FINISH_REASONS.contains(&r))
    }
}

/// Reconstruct and validate tool calls from accumulated deltas.
fn rebuild_tool_calls(
    accum: std::collections::BTreeMap<u64, ToolCallAccum>,
) -> Result<Option<Vec<ToolCall>>> {
    if accum.is_empty() {
        return Ok(None);
    }
    let mut calls = Vec::with_capacity(accum.len());
    for (idx, mut a) in accum {
        if a.id.trim().is_empty() {
            anyhow::bail!("stream produced tool call at index {idx} without an id");
        }
        if a.name.trim().is_empty() {
            anyhow::bail!("stream produced tool call {} without a function name", a.id);
        }
        if a.arguments.trim().is_empty() {
            a.arguments = "{}".to_string();
        } else if let Err(e) = serde_json::from_str::<Value>(&a.arguments) {
            anyhow::bail!(
                "incomplete/invalid tool call arguments for {}: {}",
                a.name,
                e
            );
        }
        let call_type = if a.call_type.trim().is_empty() {
            "function".to_string()
        } else {
            a.call_type
        };
        calls.push(ToolCall {
            id: a.id,
            call_type,
            function: ToolCallFunction {
                name: a.name,
                arguments: a.arguments,
            },
        });
    }
    Ok(Some(calls))
}

/// Estimate a completion's token count from its text and tool call payloads.
fn estimate_completion_tokens(content: &str, tool_calls: Option<&[ToolCall]>) -> u64 {
    let mut chars = content.len() as u64;
    if let Some(calls) = tool_calls {
        for tc in calls {
            chars += tc.function.name.len() as u64;
            chars += tc.function.arguments.len() as u64;
        }
    }
    chars.div_ceil(4)
}

/// Estimate token usage when the provider omitted it (or returned zeros).
fn estimate_usage(
    messages: &[Message],
    content: &str,
    tool_calls: Option<&[ToolCall]>,
) -> Option<TokenUsage> {
    let prompt = crate::agent::estimate_messages_tokens(messages);
    let completion = estimate_completion_tokens(content, tool_calls);
    if prompt == 0 && completion == 0 {
        None
    } else {
        Some(TokenUsage {
            prompt_tokens: prompt,
            completion_tokens: completion,
            total_tokens: prompt + completion,
        })
    }
}

pub struct LlmClient {
    client: Client,
    base_url: String,
    api_key: Option<String>,
    model: String,
    extra_headers: Vec<(String, String)>,
}

impl LlmClient {
    #[expect(dead_code)]
    pub fn new(base_url: &str, api_key: Option<&str>, model: &str) -> Self {
        Self::with_headers(base_url, api_key, model, Vec::new())
    }

    pub fn with_headers(
        base_url: &str,
        api_key: Option<&str>,
        model: &str,
        extra_headers: Vec<(String, String)>,
    ) -> Self {
        let client = Client::builder()
            .connect_timeout(std::time::Duration::from_secs(15))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("reqwest client builder should not fail with these settings");
        Self {
            client,
            base_url: base_url.to_string(),
            api_key: api_key.map(|s| s.to_string()),
            model: model.to_string(),
            extra_headers,
        }
    }

    fn apply_auth(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        let mut req = match &self.api_key {
            Some(key) => req.header("Authorization", format!("Bearer {}", key)),
            None => req,
        };
        // Apply extra headers (prompt caching, provider-specific features).
        for (k, v) in &self.extra_headers {
            req = req.header(k.as_str(), v.as_str());
        }
        req
    }

    /// Streaming chat with tool support. Content tokens are emitted via the
    /// provided callback instead of printing directly — this allows both the
    /// CLI (print to stdout) and the daemon (send over socket) to consume
    /// streaming output.
    ///
    /// The SSE stream parsing (data: prefix, [DONE] sentinel, line buffering)
    /// follows the OpenAI streaming protocol as implemented in OpenCode's
    /// provider layer (opencode/packages/opencode/src/provider/).
    pub async fn chat_stream_with<F>(
        &self,
        messages: &[Message],
        tools: Option<&Value>,
        retry: &RetryConfig,
        mut on_token: F,
    ) -> Result<ChatResult>
    where
        F: FnMut(&str),
    {
        let url = self.base_url.clone();

        let request = ChatRequest {
            model: &self.model,
            messages,
            stream: true,
            temperature: None,
            tools,
        };

        // Rebuild the RequestBuilder per attempt — it isn't Clone.
        let build_request = || {
            self.client
                .post(&url)
                .header("Content-Type", "application/json")
                .json(&request)
        };

        // Retry loop around the request phase only. Once we have a successful
        // response the stream is consumed below without retries.
        let attempts = retry.max_attempts.max(1);
        let mut last_error: Option<anyhow::Error> = None;
        let response = 'retry: {
            for attempt in 0..attempts {
                // Bound the wait for response headers per attempt so a server
                // that accepts the connection but never responds cannot hang
                // the request forever.
                let send_result = tokio::time::timeout(
                    STREAM_RESPONSE_HEADER_TIMEOUT,
                    self.apply_auth(build_request()).send(),
                )
                .await;
                let response = match send_result {
                    Ok(Ok(resp)) => resp,
                    Ok(Err(e)) => {
                        let retryable = is_retryable_error(&e);
                        let err = anyhow::Error::new(e).context(format!("connecting to {}", url));
                        if !retryable || attempt + 1 >= attempts {
                            return Err(err);
                        }
                        last_error = Some(err);
                        sleep_backoff(compute_backoff_delay(
                            attempt,
                            retry.base_delay_ms,
                            retry.max_delay_ms,
                        ))
                        .await;
                        continue;
                    }
                    Err(_) => {
                        let err = anyhow::anyhow!(
                            "timed out waiting for response headers from {} after {}s",
                            url,
                            STREAM_RESPONSE_HEADER_TIMEOUT.as_secs()
                        );
                        if attempt + 1 >= attempts {
                            return Err(err);
                        }
                        last_error = Some(err);
                        sleep_backoff(compute_backoff_delay(
                            attempt,
                            retry.base_delay_ms,
                            retry.max_delay_ms,
                        ))
                        .await;
                        continue;
                    }
                };

                if !response.status().is_success() {
                    let status = response.status();
                    let retry_after = retry_after_delay(&response);
                    let body = read_error_body(response).await;
                    let err = anyhow::anyhow!("API error {}: {}", status, body);
                    if !is_retryable_status(status.as_u16()) || attempt + 1 >= attempts {
                        return Err(err);
                    }
                    let delay = match compute_retry_delay(
                        attempt,
                        retry.base_delay_ms,
                        retry.max_delay_ms,
                        retry_after,
                    ) {
                        Ok(delay) => delay,
                        Err(e) => return Err(err.context(e.to_string())),
                    };
                    last_error = Some(err);
                    sleep_backoff(delay).await;
                    continue;
                }

                break 'retry response;
            }
            return Err(last_error.unwrap_or_else(|| anyhow::anyhow!("API request failed")));
        };

        let mut acc = StreamAccumulator::default();
        let mut stream = response.bytes_stream();
        use futures_util::StreamExt;

        // Raw byte buffer: lines are decoded only once complete so multi-byte
        // UTF-8 characters split across network chunks are not corrupted.
        let mut buffer: Vec<u8> = Vec::new();

        'stream: loop {
            let chunk_opt = match tokio::time::timeout(STREAM_CHUNK_TIMEOUT, stream.next()).await {
                Ok(opt) => opt,
                Err(_) => {
                    // Timeout — log it before bailing so the user can see where the hang was.
                    crate::activity_log::log(crate::activity_log::ActivityEvent::StreamTimeout {
                        model: self.model.clone(),
                        elapsed_secs: STREAM_CHUNK_TIMEOUT.as_secs(),
                    });
                    anyhow::bail!(
                        "stream timed out — no data received for {}s",
                        STREAM_CHUNK_TIMEOUT.as_secs()
                    );
                }
            };

            let chunk = match chunk_opt {
                Some(c) => c.context("reading stream chunk")?,
                None => break, // EOF
            };
            buffer.extend_from_slice(&chunk);

            for line in drain_complete_lines(&mut buffer) {
                acc.process_line(&line, &mut on_token)?;
                if acc.done {
                    break 'stream;
                }
            }
            if buffer.len() > MAX_SSE_LINE_BYTES {
                anyhow::bail!(
                    "SSE line exceeded maximum length of {} bytes",
                    MAX_SSE_LINE_BYTES
                );
            }
        }

        // Process a final unterminated line at EOF, if any.
        if !acc.done && !buffer.is_empty() {
            let line = String::from_utf8_lossy(&buffer);
            acc.process_line(&line, &mut on_token)?;
        }

        if !acc.finish_ok() {
            anyhow::bail!("stream ended unexpectedly before completion");
        }

        let tool_calls = rebuild_tool_calls(std::mem::take(&mut acc.tool_calls))?;
        let content = if acc.content.is_empty() {
            None
        } else {
            Some(acc.content)
        };

        // If the provider didn't report usable usage (missing or all zeros),
        // estimate it: prompt side from the request messages, completion side
        // from what we actually received. Marked as an estimate by callers.
        let usage = acc.usage.or_else(|| {
            estimate_usage(
                messages,
                content.as_deref().unwrap_or(""),
                tool_calls.as_deref(),
            )
        });

        Ok(ChatResult {
            content,
            tool_calls,
            usage,
        })
    }

    /// Convenience wrapper: streaming chat that prints tokens to stdout.
    pub async fn chat_stream(
        &self,
        messages: &[Message],
        tools: Option<&Value>,
        retry: &RetryConfig,
    ) -> Result<ChatResult> {
        use std::io::Write;
        let result = self
            .chat_stream_with(messages, tools, retry, |token| {
                print!("{}", token);
                std::io::stdout().flush().ok();
            })
            .await?;
        if result.content.is_some() {
            println!();
        }
        Ok(result)
    }

    /// Non-streaming chat.
    pub async fn chat(
        &self,
        messages: &[Message],
        tools: Option<&Value>,
        retry: &RetryConfig,
    ) -> Result<ChatResult> {
        let url = self.base_url.clone();

        let request = ChatRequest {
            model: &self.model,
            messages,
            stream: false,
            temperature: None,
            tools,
        };

        // Non-streaming requests get a 5-minute total timeout as a safety net.
        const NON_STREAM_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);

        // Rebuild the RequestBuilder per attempt — it isn't Clone.
        let build_request = || {
            self.client
                .post(&url)
                .timeout(NON_STREAM_TIMEOUT)
                .header("Content-Type", "application/json")
                .json(&request)
        };

        // Retry loop around the request phase only (send + status check + error
        // mapping). 429/5xx and network errors back off and retry; 4xx client
        // errors and parse failures return immediately.
        let attempts = retry.max_attempts.max(1);
        let mut last_error: Option<anyhow::Error> = None;
        let response = 'retry: {
            for attempt in 0..attempts {
                let response = match self.apply_auth(build_request()).send().await {
                    Ok(resp) => resp,
                    Err(e) => {
                        let retryable = is_retryable_error(&e);
                        let err = anyhow::Error::new(e).context(format!("connecting to {}", url));
                        if !retryable || attempt + 1 >= attempts {
                            return Err(err);
                        }
                        last_error = Some(err);
                        sleep_backoff(compute_backoff_delay(
                            attempt,
                            retry.base_delay_ms,
                            retry.max_delay_ms,
                        ))
                        .await;
                        continue;
                    }
                };

                if !response.status().is_success() {
                    let status = response.status();
                    let retry_after = retry_after_delay(&response);
                    let body = read_error_body(response).await;
                    let err = anyhow::anyhow!("API error {}: {}", status, body);
                    if !is_retryable_status(status.as_u16()) || attempt + 1 >= attempts {
                        return Err(err);
                    }
                    let delay = match compute_retry_delay(
                        attempt,
                        retry.base_delay_ms,
                        retry.max_delay_ms,
                        retry_after,
                    ) {
                        Ok(delay) => delay,
                        Err(e) => return Err(err.context(e.to_string())),
                    };
                    last_error = Some(err);
                    sleep_backoff(delay).await;
                    continue;
                }

                break 'retry response;
            }
            return Err(last_error.unwrap_or_else(|| anyhow::anyhow!("API request failed")));
        };

        let body = read_body_capped(response, MAX_NON_STREAM_RESPONSE_BYTES)
            .await
            .context("reading API response")?;
        let chat_response: ChatResponse =
            serde_json::from_slice(&body).context("parsing API response")?;

        let choice = chat_response.choices.first();
        let content = choice.and_then(|c| c.message.content.clone());
        let tool_calls = choice.and_then(|c| c.message.tool_calls.clone());
        let usage = chat_response
            .usage
            .as_ref()
            .and_then(RawUsage::to_usage)
            .or_else(|| {
                estimate_usage(
                    messages,
                    content.as_deref().unwrap_or(""),
                    tool_calls.as_deref(),
                )
            });

        Ok(ChatResult {
            content,
            tool_calls,
            usage,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn message_construction() {
        let sys = Message::system("you are helpful");
        assert_eq!(sys.role, "system");
        assert_eq!(sys.content.as_deref(), Some("you are helpful"));

        let usr = Message::user("hello");
        assert_eq!(usr.role, "user");
        assert_eq!(usr.content.as_deref(), Some("hello"));

        let ast = Message::assistant("hi there");
        assert_eq!(ast.role, "assistant");
        assert_eq!(ast.content.as_deref(), Some("hi there"));
    }

    #[test]
    fn tool_result_message() {
        let msg = Message::tool_result("call_123", "file contents here");
        assert_eq!(msg.role, "tool");
        assert_eq!(msg.tool_call_id.as_deref(), Some("call_123"));
        assert_eq!(msg.content.as_deref(), Some("file contents here"));
    }

    #[test]
    fn assistant_with_tools_message() {
        let tc = ToolCall {
            id: "call_abc".into(),
            call_type: "function".into(),
            function: ToolCallFunction {
                name: "read_file".into(),
                arguments: r#"{"path":"/tmp/test"}"#.into(),
            },
        };
        let msg = Message::assistant_with_tools(vec![tc.clone()], None);
        assert_eq!(msg.role, "assistant");
        assert!(msg.has_tool_calls());
        assert!(msg.content.is_none());

        let calls = msg.tool_calls.unwrap();
        assert_eq!(calls[0].id, "call_abc");
        assert_eq!(calls[0].function.name, "read_file");
    }

    #[test]
    fn message_serialization_roundtrip() {
        let msg = Message::tool_result("call_1", "result text");
        let json = serde_json::to_string(&msg).unwrap();
        let parsed: Message = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.role, "tool");
        assert_eq!(parsed.tool_call_id.as_deref(), Some("call_1"));
    }

    #[test]
    fn usage_parsing_variants() {
        // Full usage object
        let u: RawUsage = serde_json::from_str(
            r#"{"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}"#,
        )
        .unwrap();
        let t = u.to_usage().unwrap();
        assert_eq!(
            (t.prompt_tokens, t.completion_tokens, t.total_tokens),
            (10, 5, 15)
        );

        // Missing total -> derived from prompt + completion
        let u: RawUsage =
            serde_json::from_str(r#"{"prompt_tokens": 7, "completion_tokens": 3}"#).unwrap();
        let t = u.to_usage().unwrap();
        assert_eq!(t.total_tokens, 10);

        // Reported total smaller than prompt+completion is kept coherent.
        let u: RawUsage = serde_json::from_str(
            r#"{"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 0}"#,
        )
        .unwrap();
        let t = u.to_usage().unwrap();
        assert_eq!(t.total_tokens, 15);

        // Empty / all-zero usage object -> None (callers fall back to estimate)
        let u: RawUsage = serde_json::from_str("{}").unwrap();
        assert!(u.to_usage().is_none());
        let u: RawUsage = serde_json::from_str(
            r#"{"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}"#,
        )
        .unwrap();
        assert!(u.to_usage().is_none());

        // Zero/missing prompt+completion -> None even when total is reported,
        // so callers estimate instead of showing 0 tokens / 0%.
        let u: RawUsage = serde_json::from_str(
            r#"{"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 42}"#,
        )
        .unwrap();
        assert!(u.to_usage().is_none());
        let u: RawUsage = serde_json::from_str(r#"{"total_tokens": 42}"#).unwrap();
        assert!(u.to_usage().is_none());

        // Reported total larger than prompt+completion is preserved.
        let u: RawUsage = serde_json::from_str(
            r#"{"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 20}"#,
        )
        .unwrap();
        let t = u.to_usage().unwrap();
        assert_eq!(t.total_tokens, 20);

        // ChatResponse without usage field -> None
        let resp: ChatResponse =
            serde_json::from_str(r#"{"choices": [{"message": {"content": "hi"}}]}"#).unwrap();
        assert!(resp.usage.is_none());
    }

    #[test]
    fn estimate_usage_falls_back_when_usage_missing() {
        let msgs = vec![Message::user("hello world")];
        let usage = estimate_usage(&msgs, "some reply text", None).unwrap();
        assert!(usage.prompt_tokens > 0);
        assert!(usage.completion_tokens > 0);
        assert_eq!(
            usage.total_tokens,
            usage.prompt_tokens + usage.completion_tokens
        );

        let calls = vec![ToolCall {
            id: "call_1".into(),
            call_type: "function".into(),
            function: ToolCallFunction {
                name: "read_file".into(),
                arguments: r#"{"path":"/tmp/x"}"#.into(),
            },
        }];
        let with_tools = estimate_usage(&msgs, "", Some(&calls)).unwrap();
        assert!(with_tools.completion_tokens > 0);
    }

    /// Assert a backoff delay is within [expected_ms * 0.8, expected_ms * 1.2]
    /// — the jitter bounds for a ±20% swing around the un-jittered delay.
    fn assert_delay_within(delay: Duration, expected_ms: u64) {
        let actual_ms = delay.as_millis() as u64;
        let lo = (expected_ms as f64 * 0.8) as u64;
        let hi = (expected_ms as f64 * 1.2) as u64;
        assert!(
            (lo..=hi).contains(&actual_ms),
            "delay {actual_ms}ms outside [{lo}, {hi}]ms for expected {expected_ms}ms"
        );
    }

    #[test]
    fn backoff_exponential_growth() {
        // Base 500ms doubles per attempt, capped at 8000ms.
        assert_delay_within(compute_backoff_delay(0, 500, 8000), 500);
        assert_delay_within(compute_backoff_delay(1, 500, 8000), 1000);
        assert_delay_within(compute_backoff_delay(2, 500, 8000), 2000);
        assert_delay_within(compute_backoff_delay(3, 500, 8000), 4000);
    }

    #[test]
    fn backoff_caps_at_max_delay() {
        // 500 * 2^5 = 16000ms → capped at max_delay_ms = 8000ms.
        assert_delay_within(compute_backoff_delay(5, 500, 8000), 8000);
        assert_delay_within(compute_backoff_delay(10, 500, 8000), 8000);
    }

    #[test]
    fn retry_after_override_honours_server_delay() {
        let d = compute_retry_delay(0, 500, 8000, Some(Duration::from_secs(3))).unwrap();
        assert_eq!(d, Duration::from_secs(3));
        // Not capped at max_delay_ms: 50s is still honoured (no early retry).
        let d = compute_retry_delay(4, 500, 8000, Some(Duration::from_secs(50))).unwrap();
        assert_eq!(d, Duration::from_secs(50));
        // Beyond the hard cap we refuse to retry rather than sleeping shorter.
        let err = compute_retry_delay(0, 500, 8000, Some(Duration::from_secs(301))).unwrap_err();
        assert!(err.to_string().contains("Retry-After"));
        // Without Retry-After, exponential backoff applies as usual.
        assert_delay_within(compute_retry_delay(0, 1000, 8000, None).unwrap(), 1000);
    }

    #[test]
    fn parse_retry_after_seconds_and_http_date() {
        let now = chrono::DateTime::parse_from_rfc3339("2015-10-21T07:27:00Z")
            .unwrap()
            .with_timezone(&chrono::Utc);
        assert_eq!(parse_retry_after("5", now), Some(Duration::from_secs(5)));
        assert_eq!(
            parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT", now),
            Some(Duration::from_secs(60))
        );
        // A date in the past means retry immediately.
        assert_eq!(
            parse_retry_after("Wed, 21 Oct 2015 07:25:00 GMT", now),
            Some(Duration::ZERO)
        );
        assert_eq!(parse_retry_after("", now), None);
        assert_eq!(parse_retry_after("not-a-date", now), None);
    }

    #[test]
    fn parse_retry_after_obsolete_http_dates() {
        let now = chrono::DateTime::parse_from_rfc3339("1994-11-06T08:48:37Z")
            .unwrap()
            .with_timezone(&chrono::Utc);
        // RFC 850 (obsolete two-digit year + GMT suffix).
        assert_eq!(
            parse_retry_after("Sunday, 06-Nov-94 08:49:37 GMT", now),
            Some(Duration::from_secs(60))
        );
        // asctime (obsolete, space-padded day, no zone).
        assert_eq!(
            parse_retry_after("Sun Nov  6 08:49:37 1994", now),
            Some(Duration::from_secs(60))
        );
        // asctime with a double-digit day.
        let now2 = chrono::DateTime::parse_from_rfc3339("1994-11-16T08:49:00Z")
            .unwrap()
            .with_timezone(&chrono::Utc);
        assert_eq!(
            parse_retry_after("Wed Nov 16 08:49:37 1994", now2),
            Some(Duration::from_secs(37))
        );
        // Obsolete date in the past -> immediate retry.
        assert_eq!(
            parse_retry_after("Sunday, 06-Nov-94 08:49:37 GMT", now2),
            Some(Duration::ZERO)
        );
    }

    #[test]
    fn backoff_jitter_bounds() {
        // Jitter must keep every sample within ±20% of the expected delay.
        for _ in 0..1000 {
            assert_delay_within(compute_backoff_delay(0, 1000, 8000), 1000);
            assert_delay_within(compute_backoff_delay(2, 500, 8000), 2000);
        }
    }

    #[test]
    fn retryable_status_classification() {
        // Retryable: 429 and all 5xx.
        assert!(is_retryable_status(429));
        for code in [500, 502, 503, 504, 529] {
            assert!(is_retryable_status(code), "{code} should be retryable");
        }
        // Not retryable: 2xx/3xx (never an error path) and 4xx client errors.
        for code in [200, 204, 301, 400, 401, 403, 404, 422] {
            assert!(!is_retryable_status(code), "{code} should not be retryable");
        }
    }

    // ── SSE parser tests ──

    #[test]
    fn drain_lines_preserves_split_utf8() {
        let text = "data: {\"choices\":[{\"delta\":{\"content\":\"héllo\"}}]}\n";
        let bytes = text.as_bytes();
        // Split in the middle of the two-byte 'é' sequence.
        let split = text.find('é').unwrap() + 1;
        let mut buffer: Vec<u8> = bytes[..split].to_vec();
        assert!(drain_complete_lines(&mut buffer).is_empty());
        buffer.extend_from_slice(&bytes[split..]);
        let lines = drain_complete_lines(&mut buffer);
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("héllo"));
        assert!(buffer.is_empty());
    }

    #[test]
    fn sse_data_prefix_with_or_without_space() {
        let mut acc = StreamAccumulator::default();
        let mut tokens = Vec::new();
        let mut cb = |t: &str| tokens.push(t.to_string());
        acc.process_line(r#"data: {"choices":[{"delta":{"content":"hi"}}]}"#, &mut cb)
            .unwrap();
        acc.process_line(r#"data:{"choices":[{"delta":{"content":"!"}}]}"#, &mut cb)
            .unwrap();
        assert_eq!(acc.content, "hi!");
        assert_eq!(tokens, vec!["hi", "!"]);
    }

    #[test]
    fn sse_only_first_choice_processed() {
        let mut acc = StreamAccumulator::default();
        let mut cb = |_t: &str| {};
        acc.process_line(
            r#"data: {"choices":[{"delta":{"content":"first"}},{"delta":{"content":"second"}}]}"#,
            &mut cb,
        )
        .unwrap();
        assert_eq!(acc.content, "first");
    }

    #[test]
    fn sse_error_object_is_reported() {
        let mut acc = StreamAccumulator::default();
        let mut cb = |_t: &str| {};
        let err = acc
            .process_line(r#"data: {"error":{"message":"rate limited"}}"#, &mut cb)
            .unwrap_err();
        assert!(err.to_string().contains("rate limited"));
        let err = acc
            .process_line(r#"data: {"error":"bad request"}"#, &mut cb)
            .unwrap_err();
        assert!(err.to_string().contains("bad request"));
    }

    #[test]
    fn sse_error_event_is_reported() {
        let mut acc = StreamAccumulator::default();
        let mut cb = |_t: &str| {};
        acc.process_line("event: error", &mut cb).unwrap();
        let err = acc
            .process_line(r#"data: {"message":"upstream failed"}"#, &mut cb)
            .unwrap_err();
        assert!(err.to_string().contains("upstream failed"));
    }

    #[test]
    fn sse_invalid_json_returns_error_with_preview() {
        let mut acc = StreamAccumulator::default();
        let mut cb = |_t: &str| {};
        let err = acc.process_line("data: {not json", &mut cb).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("invalid JSON"));
        assert!(msg.contains("{not json"));
    }

    #[test]
    fn sse_finish_reason_errors_and_completion() {
        let mut acc = StreamAccumulator::default();
        let mut cb = |_t: &str| {};
        // Clean EOF without DONE or finish_reason is incomplete.
        assert!(!acc.finish_ok());
        acc.process_line(
            r#"data: {"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
            &mut cb,
        )
        .unwrap();
        assert!(acc.finish_ok());

        let mut acc = StreamAccumulator::default();
        let err = acc
            .process_line(
                r#"data: {"choices":[{"delta":{},"finish_reason":"length"}]}"#,
                &mut cb,
            )
            .unwrap_err();
        assert!(err.to_string().contains("truncated"));

        let mut acc = StreamAccumulator::default();
        let err = acc
            .process_line(
                r#"data: {"choices":[{"delta":{},"finish_reason":"content_filter"}]}"#,
                &mut cb,
            )
            .unwrap_err();
        assert!(err.to_string().contains("content filter"));

        let mut acc = StreamAccumulator::default();
        acc.process_line("data: [DONE]", &mut cb).unwrap();
        assert!(acc.done);
        assert!(acc.finish_ok());
    }

    #[test]
    fn sse_tool_call_accumulation_and_validation() {
        let mut acc = StreamAccumulator::default();
        let mut cb = |_t: &str| {};
        // No index on any delta: id establishes call 0, then continuations
        // attach to the same call rather than spawning new ones.
        acc.process_line(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"id":"call_1","type":"function","function":{"name":"read_","arguments":"{\"pa"}}]}}]}"#,
            &mut cb,
        )
        .unwrap();
        acc.process_line(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"file","arguments":"th\":\"/tmp\"}"}}]}}]}"#,
            &mut cb,
        )
        .unwrap();
        // Identical repeated name must not be duplicated.
        acc.process_line(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"read_file"}}]}}]}"#,
            &mut cb,
        )
        .unwrap();
        let calls = rebuild_tool_calls(std::mem::take(&mut acc.tool_calls))
            .unwrap()
            .unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_1");
        assert_eq!(calls[0].function.name, "read_file");
        assert_eq!(calls[0].function.arguments, r#"{"path":"/tmp"}"#);
    }

    #[test]
    fn sse_tool_call_empty_args_defaults_to_object() {
        let mut acc = StreamAccumulator::default();
        let mut cb = |_t: &str| {};
        acc.process_line(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_2","function":{"name":"ping","arguments":""}}]}}]}"#,
            &mut cb,
        )
        .unwrap();
        let calls = rebuild_tool_calls(std::mem::take(&mut acc.tool_calls))
            .unwrap()
            .unwrap();
        assert_eq!(calls[0].function.arguments, "{}");
    }

    #[test]
    fn sse_tool_call_invalid_args_rejected() {
        let mut acc = StreamAccumulator::default();
        let mut cb = |_t: &str| {};
        acc.process_line(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_3","function":{"name":"x","arguments":"{\"a\":"}}]}}]}"#,
            &mut cb,
        )
        .unwrap();
        let err = rebuild_tool_calls(std::mem::take(&mut acc.tool_calls)).unwrap_err();
        assert!(
            err.to_string()
                .contains("incomplete/invalid tool call arguments")
        );
    }

    #[test]
    fn sse_tool_call_missing_id_or_name_rejected() {
        let mut accum = std::collections::BTreeMap::new();
        accum.insert(
            0,
            ToolCallAccum {
                name: "x".into(),
                arguments: "{}".into(),
                ..Default::default()
            },
        );
        assert!(rebuild_tool_calls(accum).is_err());

        let mut accum = std::collections::BTreeMap::new();
        accum.insert(
            0,
            ToolCallAccum {
                id: "call_4".into(),
                arguments: "{}".into(),
                ..Default::default()
            },
        );
        assert!(rebuild_tool_calls(accum).is_err());
    }

    #[test]
    fn append_chunk_capped_enforces_limit() {
        let mut body = Vec::new();
        assert!(!append_chunk_capped(&mut body, b"hello", 10));
        assert_eq!(body, b"hello");

        // Fits exactly at the cap.
        assert!(!append_chunk_capped(&mut body, b"world", 10));
        assert_eq!(body, b"helloworld");

        // Over the cap: appends only the fitting prefix and signals truncation.
        assert!(append_chunk_capped(&mut body, b"!", 10));
        assert_eq!(body, b"helloworld");

        let mut body = Vec::new();
        assert!(append_chunk_capped(&mut body, b"abcdef", 4));
        assert_eq!(body, b"abcd");

        let mut body = vec![b'x'; 3];
        assert!(append_chunk_capped(&mut body, b"yz", 4));
        assert_eq!(body, b"xxxy");
    }
}
