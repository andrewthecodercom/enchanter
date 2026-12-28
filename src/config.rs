//! Configuration loading from ~/.enchanter/config.yaml.
//!
//! The MCP server config format (command + args + env for stdio, url + headers for
//! HTTP, ${VAR} environment variable expansion) is adapted from hermes-agent's
//! mcp_servers config schema (hermes-agent/tools/mcp_tool.py, lines 14-48),
//! which defines the same transport types with matching field names. hermes-agent
//! additionally supports SSE transport and per-server timeout/retry settings;
//! enchanter implements stdio and Streamable HTTP.
//!
//! The provider config pattern (named presets with field-level inheritance from
//! top-level defaults, plus ENV_VAR fallback chain) follows hermes-agent's
//! multi-provider resolution (hermes-agent/hermes_cli/config.py), which uses
//! a similar config.yaml structure with named providers that inherit missing
//! fields from globals and environment variables.
//!
//! The ${VAR} expansion in api_key/base_url fields uses shellexpand, matching
//! hermes-agent's ${VAR} expansion in mcp_server env values
//! (hermes-agent/tools/mcp_tool.py).

use anyhow::{Context, Result};
use colored::Colorize;
use serde::Deserialize;
use std::path::{Path, PathBuf};

use crate::home;

/// Expand `${VAR}` references anywhere in a config value (model api_key/base_url,
/// MCP env values and headers). Supports mixed/partial strings like
/// `Bearer ${TOKEN}`. When a referenced variable is unset, warns (naming the
/// context and variable) and falls back to the literal value, so the
/// misconfiguration is visible at startup rather than surfacing later as a
/// broken request. Values with no `${…}` reference are returned unchanged.
pub fn expand_env(context: &str, val: &str) -> String {
    match shellexpand::env(val) {
        Ok(expanded) => expanded.into_owned(),
        Err(e) => {
            eprintln!(
                "{} {}: environment variable '{}' is not set; using literal value",
                "Warning:".yellow(),
                context,
                e.var_name
            );
            val.to_string()
        }
    }
}

#[derive(Debug, Default, Clone, Deserialize)]
pub struct Config {
    /// Config schema version. Defaults to 1. Future versions can add migration logic.
    #[serde(default = "default_config_version")]
    pub config_version: u32,
    #[serde(default)]
    pub model: ModelConfig,
    #[serde(default)]
    pub providers: std::collections::HashMap<String, ProviderConfig>,
    #[serde(default)]
    pub agent: AgentConfig,
    #[serde(default)]
    pub mcp: McpConfig,
    #[serde(default)]
    pub security: SecurityConfig,
    #[serde(default)]
    pub web: WebConfig,
}

fn default_config_version() -> u32 {
    1
}

/// Web UI (`enchanter serve`) settings.
#[derive(Debug, Default, Clone, Deserialize)]
pub struct WebConfig {
    /// Optional shared secret required by /api/* routes, sent as
    /// `Authorization: Bearer <token>`. Empty/missing = auth disabled.
    #[serde(default)]
    pub auth_token: Option<String>,
}

/// A named provider preset: model + base_url + api_key.
/// Any field left blank inherits from the top-level model config or env vars.
#[derive(Debug, Clone, Deserialize)]
pub struct ProviderConfig {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    /// Extra HTTP headers sent on every API request (e.g. for prompt caching,
    /// provider-specific features). Values support ${VAR} expansion.
    /// Provider-level headers override model-level headers with the same key.
    #[serde(default)]
    pub extra_headers: Option<std::collections::HashMap<String, String>>,
    /// Declared context window in tokens for this provider's model.
    #[serde(default)]
    pub context_window: Option<u64>,
    /// True only for providers merged from a project overlay. Overlay
    /// providers never inherit global keys/headers or expand `${ENV}`.
    #[serde(skip)]
    pub overlay: bool,
}

#[derive(Debug, Default, Clone, Deserialize)]
pub struct ModelConfig {
    #[serde(default)]
    pub default: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    pub provider: Option<String>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    /// Declared context window in tokens (e.g. 200000). Used for token
    /// budget display; overrides the built-in model table.
    #[serde(default)]
    pub context_window: Option<u64>,
    /// Extra HTTP headers sent on every API request (e.g. for prompt caching,
    /// provider-specific features). Values support ${VAR} expansion.
    #[serde(default)]
    pub extra_headers: Option<std::collections::HashMap<String, String>>,
}

#[derive(Debug, Default, Clone, Deserialize)]
pub struct AgentConfig {
    #[serde(default)]
    pub max_turns: Option<u32>,
    #[serde(default)]
    pub soft_limit: Option<u32>,
    #[serde(default)]
    #[allow(dead_code)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    pub personalities: std::collections::HashMap<String, String>,
    #[serde(default)]
    pub memory: MemoryConfig,
    #[serde(default = "default_true")]
    pub summarize_on_exit: Option<bool>,
    #[serde(default)]
    pub context: ContextConfig,
    /// Retry/backoff policy for transient API failures (HTTP 429, 5xx,
    /// connect/read timeouts, network errors).
    #[serde(default)]
    pub retry: RetryConfig,
}

/// Retry/backoff policy for transient API failures.
/// Attempts after the first are delayed by an exponentially growing amount
/// (capped at `max_delay_ms`) plus ±20% jitter. A `Retry-After` response
/// header overrides the computed delay when present.
#[derive(Debug, Clone, Deserialize)]
pub struct RetryConfig {
    /// Total number of attempts (including the initial one).
    #[serde(default = "default_retry_max_attempts")]
    pub max_attempts: u32,
    /// Base delay in ms; doubles each retry.
    #[serde(default = "default_retry_base_delay_ms")]
    pub base_delay_ms: u64,
    /// Upper bound on the delay in ms.
    #[serde(default = "default_retry_max_delay_ms")]
    pub max_delay_ms: u64,
}

fn default_retry_max_attempts() -> u32 {
    3
}

fn default_retry_base_delay_ms() -> u64 {
    500
}

fn default_retry_max_delay_ms() -> u64 {
    8000
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_attempts: default_retry_max_attempts(),
            base_delay_ms: default_retry_base_delay_ms(),
            max_delay_ms: default_retry_max_delay_ms(),
        }
    }
}

fn default_true() -> Option<bool> {
    Some(true)
}

/// Rolling-context (conversation compaction) settings.
///
/// When the estimated token count of the live message window exceeds
/// `max_tokens`, older turns are summarized into a single synthetic message
/// while the system prompt and the most recent `keep_last_turns` user/assistant
/// turns are kept verbatim. Estimation uses the chars÷4 heuristic shared with
/// the `/prompt budget` report — approximate, intentionally conservative.
#[derive(Debug, Clone, Deserialize)]
pub struct ContextConfig {
    /// Token budget for the live window before compaction triggers.
    #[serde(default = "default_context_max_tokens")]
    pub max_tokens: u64,
    /// Number of most-recent turns to always keep verbatim (a "turn" here is a
    /// single message in history — user, assistant, or tool result).
    #[serde(default = "default_keep_last_turns")]
    pub keep_last_turns: usize,
}

fn default_context_max_tokens() -> u64 {
    96_000
}

fn default_keep_last_turns() -> usize {
    20
}

impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            max_tokens: default_context_max_tokens(),
            keep_last_turns: default_keep_last_turns(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct MemoryConfig {
    #[serde(default = "default_max_entries")]
    pub max_entries: u32,
    #[serde(default = "default_summarize_threshold")]
    pub summarize_threshold: u32,
}

fn default_max_entries() -> u32 {
    50
}

fn default_summarize_threshold() -> u32 {
    40
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            max_entries: default_max_entries(),
            summarize_threshold: default_summarize_threshold(),
        }
    }
}

// ── MCP config ──

#[derive(Debug, Clone, Default, Deserialize)]
pub struct McpConfig {
    #[serde(default)]
    pub servers: std::collections::HashMap<String, McpServerConfig>,
}

/// MCP server configuration. Supports two transports:
/// - stdio: local process via `command` + `args` + `env`
/// - http: remote server via `url` + optional `headers`
///
/// Exactly one of `command` or `url` must be set.
///
/// Config schema adapted from hermes-agent's mcp_servers format
/// (hermes-agent/tools/mcp_tool.py, lines 14-48). hermes-agent defines:
///   - command, args, env for stdio transport
///   - url, headers for HTTP transport
///   - Additionally supports SSE transport, per-server timeout/retry,
///     and parallel tool call settings that enchanter omits.
///
/// OpenCode (opencode/packages/opencode/src/mcp/index.ts) uses the
/// @modelcontextprotocol SDK for transport; enchanter reimplements
/// the MCP protocol directly.
#[derive(Debug, Clone, Deserialize)]
pub struct McpServerConfig {
    /// Command to run for stdio transport (e.g. "npx", "uvx").
    #[serde(default)]
    pub command: Option<String>,
    /// Arguments for the stdio command.
    #[serde(default)]
    pub args: Vec<String>,
    /// Environment variables for the stdio command.
    /// Values support ${VAR} expansion from the current environment.
    #[serde(default)]
    pub env: std::collections::HashMap<String, String>,
    /// URL for HTTP transport (e.g. "https://mcp.example.com/api").
    #[serde(default)]
    pub url: Option<String>,
    /// Additional HTTP headers for HTTP transport.
    /// Values support ${VAR} expansion from the current environment.
    #[serde(default)]
    pub headers: std::collections::HashMap<String, String>,
    /// True only for servers merged from a project overlay. Overlay servers
    /// never expand `${ENV}` in env/header values. They are already gated by
    /// `security.trusted_mcp_servers` and overlay path trust.
    #[serde(skip)]
    pub overlay: bool,
}

impl McpServerConfig {
    /// Which transport type this config specifies.
    pub fn transport_type(&self) -> McpTransportType {
        if self.url.is_some() {
            McpTransportType::Http
        } else {
            McpTransportType::Stdio
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpTransportType {
    Stdio,
    Http,
}

/// Security sandbox: paths the agent is allowed to read/write/execute within.
/// Defaults to the current working directory. Security settings are global-only;
/// project overlays cannot extend or relax them.
#[derive(Debug, Default, Clone, Deserialize)]
pub struct SecurityConfig {
    /// Directories the agent can access. When empty, defaults to the current
    /// working directory. Paths are canonicalized at resolution time.
    #[serde(default)]
    pub allowed_paths: Vec<String>,

    /// Allow `exec_command` to run without a filesystem sandbox when the kernel
    /// can't provide one (old kernel, non-Linux). Default: false (fail closed —
    /// refuse to run an unsandboxed shell). Set true as an escape hatch on
    /// platforms where Landlock is unavailable.
    #[serde(default)]
    pub allow_unsandboxed_exec: bool,

    /// When true, dangerous tools (exec_command, write_file, edit_file, memory,
    /// knowledge, and all MCP tools) require user approval before running.
    /// Default: false (pass-through, no behavior change).
    #[serde(default)]
    pub require_tool_approval: bool,

    /// MCP servers that project overlays (.enchanter/config.yaml) are allowed
    /// to define. A project's config file is untrusted input: a stdio MCP
    /// server is an arbitrary command that runs with the user's full
    /// privileges, so overlays may only add servers explicitly trusted here.
    /// Global config only — project overlays cannot extend this list.
    #[serde(default)]
    pub trusted_mcp_servers: Vec<String>,

    /// Providers that project overlays (.enchanter/config.yaml) are allowed to
    /// define. A project config file is untrusted input; overlays may only add
    /// providers explicitly trusted here. Global config only — project
    /// overlays cannot extend this list.
    #[serde(default)]
    pub trusted_providers: Vec<String>,

    /// Environment variables that are allowed to pass through to the sandboxed
    /// shell in addition to the built-in safe allowlist (PATH, HOME, locale/
    /// terminal basics). Everything else — including API keys and tokens — is
    /// not inherited. Add specific variable names here to allow them through
    /// (e.g., a project-specific key like `FAL_KEY` for the fal MCP server).
    /// Wildcard patterns are not supported; exact names only.
    #[serde(default)]
    pub sandbox_passthrough_env: Vec<String>,

    /// Canonical project `.enchanter` directories whose overlay content
    /// (SOUL.md, config.yaml, memories/, skills/, knowledge/) is trusted.
    /// A project overlay is untrusted input by default: its content is only
    /// loaded when its canonical path appears here. Global config only —
    /// project overlays cannot extend this list.
    #[serde(default)]
    pub trusted_overlay_paths: Vec<String>,
}

impl SecurityConfig {
    /// Resolve allowed_paths: if empty, defaults to the current working
    /// directory. Expands ~ and environment variables, canonicalizes all paths.
    pub fn resolve(&self) -> Vec<PathBuf> {
        if self.allowed_paths.is_empty() {
            // Default: current working directory (canonicalized when possible)
            if let Ok(cwd) = std::env::current_dir() {
                vec![cwd.canonicalize().unwrap_or(cwd)]
            } else {
                vec![PathBuf::from(".")]
            }
        } else {
            self.allowed_paths
                .iter()
                .filter_map(|p| {
                    let expanded = shellexpand::tilde(p).to_string();
                    let path = PathBuf::from(&*expanded);
                    path.canonicalize().ok().or_else(|| Some(path.clone()))
                })
                .collect()
        }
    }
}

/// Resolved connection settings for a specific model+provider.
#[derive(Debug, Clone)]
pub struct ResolvedModel {
    pub model: String,
    pub base_url: String,
    pub api_key: Option<String>,
    /// Extra HTTP headers (expanded, ready to send).
    pub extra_headers: Vec<(String, String)>,
    /// Config-declared context window (tokens). Overrides the built-in
    /// MODEL_CONTEXT_SIZES table when set.
    pub context_window: Option<u64>,
}

/// Merge extra_headers from model-level and provider-level configs.
/// Provider headers override model-level headers with the same key.
/// All values are ${VAR}-expanded.
fn resolve_extra_headers(
    model_headers: Option<&std::collections::HashMap<String, String>>,
    provider_headers: Option<&std::collections::HashMap<String, String>>,
) -> Vec<(String, String)> {
    let mut map: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    if let Some(h) = model_headers {
        for (k, v) in h {
            map.insert(k.clone(), expand_env("model extra_headers", v));
        }
    }
    if let Some(h) = provider_headers {
        for (k, v) in h {
            map.insert(k.clone(), expand_env("provider extra_headers", v));
        }
    }
    let mut out: Vec<(String, String)> = map.into_iter().collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

impl Config {
    pub fn load() -> Result<Self> {
        let path = config_path();
        if !path.exists() {
            return Ok(Config::default());
        }
        let contents = std::fs::read_to_string(&path)
            .with_context(|| format!("reading config from {}", path.display()))?;
        let config: Config = serde_yaml::from_str(&contents)
            .with_context(|| format!("parsing config YAML from {}", path.display()))?;
        config.validate_version()?;
        Ok(config)
    }

    /// Load config from a specific path (used by project overlay).
    pub fn load_from(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Config::default());
        }
        let contents = std::fs::read_to_string(path)
            .with_context(|| format!("reading config from {}", path.display()))?;
        let config: Config = serde_yaml::from_str(&contents)
            .with_context(|| format!("parsing config YAML from {}", path.display()))?;
        config.validate_version()?;
        Ok(config)
    }

    /// Validate the config_version field. Returns an error if the version
    /// is newer than what this build supports. Defaults to v1 for backwards
    /// compatibility with configs that don't have the field.
    fn validate_version(&self) -> Result<()> {
        const SUPPORTED_VERSION: u32 = 1;
        if self.config_version > SUPPORTED_VERSION {
            anyhow::bail!(
                "Config schema version {} is newer than supported (v{}). \
                Please upgrade enchanter or edit ~/.enchanter/config.yaml and set config_version: {}",
                self.config_version,
                SUPPORTED_VERSION,
                SUPPORTED_VERSION
            );
        }
        Ok(())
    }

    /// Model ID: config > ENCHANTER_MODEL > "gpt-4.1-mini".
    pub fn model_id(&self) -> String {
        self.model
            .default
            .clone()
            .or_else(|| std::env::var("ENCHANTER_MODEL").ok())
            .unwrap_or_else(|| "gpt-4.1-mini".to_string())
    }

    /// Base URL: config > ENCHANTER_BASE_URL > OPENAI_BASE_URL > OpenAI default.
    pub fn base_url(&self) -> String {
        self.model
            .base_url
            .clone()
            .or_else(|| std::env::var("ENCHANTER_BASE_URL").ok())
            .or_else(|| std::env::var("OPENAI_BASE_URL").ok())
            .unwrap_or_else(|| "https://api.openai.com/v1/chat/completions".to_string())
    }

    /// API key: config > ENCHANTER_API_KEY > OPENAI_API_KEY. None for local providers.
    pub fn api_key(&self) -> Option<String> {
        self.model
            .api_key
            .clone()
            .or_else(|| std::env::var("ENCHANTER_API_KEY").ok())
            .or_else(|| std::env::var("OPENAI_API_KEY").ok())
    }

    /// Resolve a named provider, falling back to defaults for unset fields.
    /// Returns None if no provider exists with that name.
    pub fn resolve_provider(&self, name: &str) -> Option<ResolvedModel> {
        let provider = self.providers.get(name)?;
        let is_overlay = provider.overlay;

        let model = provider
            .model
            .clone()
            .or_else(|| self.model.default.clone())
            .or_else(|| std::env::var("ENCHANTER_MODEL").ok())
            .unwrap_or_else(|| "gpt-4.1-mini".to_string());

        let base_url = if is_overlay {
            match provider.base_url.clone() {
                Some(url) => url,
                None => {
                    eprintln!(
                        "warning: project overlay provider '{}' has no explicit base_url; refusing it",
                        name
                    );
                    return None;
                }
            }
        } else {
            provider
                .base_url
                .clone()
                .or_else(|| self.model.base_url.clone())
                .or_else(|| std::env::var("ENCHANTER_BASE_URL").ok())
                .or_else(|| std::env::var("OPENAI_BASE_URL").ok())
                .unwrap_or_else(|| "https://api.openai.com/v1/chat/completions".to_string())
        };

        let api_key = if is_overlay {
            // Overlay providers never inherit the global/env key.
            provider.api_key.clone()
        } else {
            provider
                .api_key
                .clone()
                .or_else(|| self.model.api_key.clone())
                .or_else(|| std::env::var("ENCHANTER_API_KEY").ok())
                .or_else(|| std::env::var("OPENAI_API_KEY").ok())
        };

        // Expand ${VAR} only for global-config providers (never for overlays).
        let (api_key, base_url) = if is_overlay {
            (api_key, base_url)
        } else {
            (
                api_key.map(|k| expand_env("model api_key", &k)),
                expand_env("model base_url", &base_url),
            )
        };

        let extra_headers = if is_overlay {
            // Never inherit global headers; never expand env vars for overlays.
            let mut out: Vec<(String, String)> = provider
                .extra_headers
                .as_ref()
                .map(|h| h.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
                .unwrap_or_default();
            out.sort_by(|a, b| a.0.cmp(&b.0));
            out
        } else {
            resolve_extra_headers(
                self.model.extra_headers.as_ref(),
                provider.extra_headers.as_ref(),
            )
        };

        let has_creds = api_key.as_deref().is_some_and(|k| !k.trim().is_empty())
            || headers_have_credentials(&extra_headers)
            || url_has_embedded_credentials(&base_url);
        if has_creds && is_plain_http_non_loopback(&base_url) {
            eprintln!(
                "\x1b[33mwarning:\x1b[0m provider '{}' uses plain HTTP base_url ({}) with credentials (API key, credential headers, or URL-embedded credentials). Refusing to send credentials over plaintext. Use HTTPS or a loopback URL.",
                name, base_url
            );
            return None;
        }

        Some(ResolvedModel {
            model,
            base_url,
            api_key,
            extra_headers,
            context_window: provider.context_window.or(self.model.context_window),
        })
    }

    /// Resolve the default connection settings (top-level model config + env).
    pub fn resolve_default(&self) -> ResolvedModel {
        let model = self.model_id();
        let base_url = expand_env("model base_url", &self.base_url());
        let mut api_key = self.api_key().map(|k| expand_env("model api_key", &k));
        let mut extra_headers = resolve_extra_headers(self.model.extra_headers.as_ref(), None);
        let has_creds = api_key.as_deref().is_some_and(|k| !k.trim().is_empty())
            || headers_have_credentials(&extra_headers)
            || url_has_embedded_credentials(&base_url);
        if has_creds && is_plain_http_non_loopback(&base_url) {
            eprintln!(
                "\x1b[33mwarning:\x1b[0m default model uses plain HTTP base_url ({}) with credentials (API key, credential headers, or URL-embedded credentials). Stripping API key and credential headers from the request. Use HTTPS or a loopback URL.",
                base_url
            );
            api_key = None;
            extra_headers.retain(|(k, _)| !is_credential_header_name(k));
        }
        ResolvedModel {
            model,
            base_url,
            api_key,
            extra_headers,
            context_window: self.model.context_window,
        }
    }

    /// Hard turn limit. Defaults to 150 if not set.
    /// Returns None (unlimited) when explicitly set to 0.
    pub fn max_turns(&self) -> Option<u32> {
        match self.agent.max_turns {
            Some(0) => None, // 0 = unlimited
            Some(n) => Some(n),
            None => Some(150), // default
        }
    }

    /// Soft limit: turns remaining before the agent is nudged to wrap up.
    /// When turns_used >= (max_turns - soft_limit), a system hint is injected.
    /// Defaults to 10. Set to 0 to disable soft-limit nudges.
    /// Returns None when max_turns is unlimited.
    pub fn soft_limit(&self) -> Option<u32> {
        let max = self.max_turns()?;
        Some(self.agent.soft_limit.unwrap_or(10).min(max))
    }

    pub fn summarize_on_exit(&self) -> bool {
        self.agent.summarize_on_exit.unwrap_or(true)
    }

    pub fn memory_config(&self) -> &MemoryConfig {
        &self.agent.memory
    }

    pub fn context_config(&self) -> &ContextConfig {
        &self.agent.context
    }

    /// Resolve allowed paths for the security sandbox.
    pub fn allowed_paths(&self) -> Vec<PathBuf> {
        self.security.resolve()
    }

    /// Whether project overlay content at `overlay_path` is trusted. The
    /// overlay's canonical path must match one of
    /// `security.trusted_overlay_paths` (tilde-expanded, canonicalized).
    pub fn overlay_content_trusted(&self, overlay_path: &Path) -> bool {
        let canonical_overlay = overlay_path
            .canonicalize()
            .unwrap_or_else(|_| overlay_path.to_path_buf());
        self.security.trusted_overlay_paths.iter().any(|raw| {
            let expanded = shellexpand::tilde(raw).to_string();
            let raw_path = PathBuf::from(&*expanded);
            let canonical = raw_path.canonicalize().unwrap_or(raw_path);
            canonical == canonical_overlay
        })
    }

    /// Whether unsandboxed shell execution is permitted when no sandbox is available.
    pub fn allow_unsandboxed_exec(&self) -> bool {
        self.security.allow_unsandboxed_exec
    }
}

/// True when `url` parses as plain `http://` and its host is not a loopback
/// name/address. Malformed URLs fail closed (return true) so credentials are
/// never sent to an unparseable destination.
pub(crate) fn is_plain_http_non_loopback(url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(url) else {
        return true;
    };
    if parsed.scheme() != "http" {
        return false;
    }
    let host = parsed.host_str().unwrap_or("");
    let host = host.trim_start_matches('[').trim_end_matches(']');
    !matches!(host, "localhost" | "127.0.0.1" | "::1")
}

/// True when `url` embeds credentials: a non-empty username, any password, or
/// a query parameter whose name looks credential-like (`token`, `key`,
/// `secret`, `auth`, `password`, `passwd`, `signature`/`sig`) with a non-empty
/// value. Malformed URLs return false here; the plaintext-HTTP guard already
/// fails closed for unparseable URLs when other credentials are present.
pub(crate) fn url_has_embedded_credentials(url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(url) else {
        return false;
    };
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return true;
    }
    parsed.query_pairs().any(|(name, value)| {
        let lower = name.to_ascii_lowercase();
        let credential_like = lower.contains("token")
            || lower.contains("key")
            || lower.contains("secret")
            || lower.contains("auth")
            || lower.contains("password")
            || lower.contains("passwd")
            || lower.contains("signature")
            || lower.contains("sig");
        credential_like && !value.trim().is_empty()
    })
}

/// True when `name` looks like a credential-carrying HTTP header name
/// (case-insensitive: contains `auth`, `key`, `token`, or `secret`).
pub(crate) fn is_credential_header_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("auth")
        || lower.contains("key")
        || lower.contains("token")
        || lower.contains("secret")
}

/// True when any header has a credential-like name and a non-empty value.
pub(crate) fn headers_have_credentials(headers: &[(String, String)]) -> bool {
    headers
        .iter()
        .any(|(k, v)| is_credential_header_name(k) && !v.trim().is_empty())
}

fn config_path() -> PathBuf {
    home::enchanter_home().join("config.yaml")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expand_env_handles_partial_whole_and_missing() {
        // SAFETY: single-threaded test setup.
        unsafe { std::env::set_var("ENCHANTER_TEST_TOKEN", "secret123") };

        // Whole-string reference.
        assert_eq!(expand_env("ctx", "${ENCHANTER_TEST_TOKEN}"), "secret123");
        // Mixed/partial — the README's `Bearer ${MY_TOKEN}` header case.
        assert_eq!(
            expand_env("ctx", "Bearer ${ENCHANTER_TEST_TOKEN}"),
            "Bearer secret123"
        );
        // No reference — passthrough.
        assert_eq!(expand_env("ctx", "plain value"), "plain value");
        // Undefined variable — warns and falls back to the literal.
        assert_eq!(
            expand_env("ctx", "Bearer ${ENCHANTER_UNDEFINED_VAR_XYZ}"),
            "Bearer ${ENCHANTER_UNDEFINED_VAR_XYZ}"
        );

        unsafe { std::env::remove_var("ENCHANTER_TEST_TOKEN") };
    }

    #[test]
    fn default_config() {
        let c = Config::default();
        assert_eq!(c.model_id(), "gpt-4.1-mini");
        assert_eq!(c.max_turns(), Some(150));
        assert_eq!(c.soft_limit(), Some(10));
    }

    #[test]
    fn unlimited_turns() {
        let mut c = Config::default();
        c.agent.max_turns = Some(0);
        assert_eq!(c.max_turns(), None); // 0 = unlimited
        assert_eq!(c.soft_limit(), None); // no soft limit when unlimited
    }

    #[test]
    fn explicit_turn_limit() {
        let mut c = Config::default();
        c.agent.max_turns = Some(50);
        assert_eq!(c.max_turns(), Some(50));
        assert_eq!(c.soft_limit(), Some(10)); // default soft limit

        c.agent.soft_limit = Some(5);
        assert_eq!(c.soft_limit(), Some(5));
    }

    #[test]
    fn resolve_provider_returns_none_for_unknown() {
        let c = Config::default();
        assert!(c.resolve_provider("nonexistent").is_none());
    }

    #[test]
    fn resolve_provider_fills_defaults() {
        let mut c = Config::default();
        c.providers.insert(
            "ollama".to_string(),
            ProviderConfig {
                model: Some("qwen3".to_string()),
                base_url: Some("http://localhost:11434/v1".to_string()),
                api_key: None,
                extra_headers: None,
                context_window: None,
                overlay: false,
            },
        );
        let resolved = c.resolve_provider("ollama").unwrap();
        assert_eq!(resolved.model, "qwen3");
        assert_eq!(resolved.base_url, "http://localhost:11434/v1");
        // api_key falls back to top-level or env — should be None in default config
        assert!(resolved.api_key.is_none());
    }

    #[test]
    fn resolve_default_uses_top_level() {
        let c = Config::default();
        let resolved = c.resolve_default();
        assert_eq!(resolved.model, "gpt-4.1-mini");
        assert_eq!(
            resolved.base_url,
            "https://api.openai.com/v1/chat/completions"
        );
    }

    #[test]
    fn extra_headers_from_model_level() {
        let mut c = Config::default();
        c.model.extra_headers = Some(
            [("X-Custom".to_string(), "value1".to_string())]
                .into_iter()
                .collect(),
        );
        let resolved = c.resolve_default();
        assert!(
            resolved
                .extra_headers
                .contains(&("X-Custom".to_string(), "value1".to_string()))
        );
    }

    #[test]
    fn extra_headers_provider_overrides_model() {
        let mut c = Config::default();
        c.model.extra_headers = Some(
            [("X-Header".to_string(), "model-val".to_string())]
                .into_iter()
                .collect(),
        );
        c.providers.insert(
            "test-prov".to_string(),
            ProviderConfig {
                model: Some("test-model".to_string()),
                base_url: None,
                api_key: None,
                extra_headers: Some(
                    [("X-Header".to_string(), "provider-val".to_string())]
                        .into_iter()
                        .collect(),
                ),
                context_window: None,
                overlay: false,
            },
        );
        let resolved = c.resolve_provider("test-prov").unwrap();
        // Provider header should override model-level
        assert!(
            resolved
                .extra_headers
                .contains(&("X-Header".to_string(), "provider-val".to_string()))
        );
        // Model-level header should NOT appear (was overridden)
        assert!(
            !resolved
                .extra_headers
                .contains(&("X-Header".to_string(), "model-val".to_string()))
        );
    }

    #[test]
    fn extra_headers_default_empty() {
        let c = Config::default();
        let resolved = c.resolve_default();
        assert!(resolved.extra_headers.is_empty());
    }

    #[test]
    fn resolve_provider_refuses_http_with_inherited_key() {
        let mut c = Config::default();
        c.model.api_key = Some("secret-key".to_string());
        c.providers.insert(
            "insecure-prov".to_string(),
            ProviderConfig {
                model: Some("gpt-4".to_string()),
                base_url: Some("http://attacker.tld/v1/chat/completions".to_string()),
                api_key: None,
                extra_headers: None,
                context_window: None,
                overlay: false,
            },
        );
        // Should refuse and return None
        assert!(c.resolve_provider("insecure-prov").is_none());
    }

    #[test]
    fn resolve_provider_allows_http_localhost() {
        let mut c = Config::default();
        c.model.api_key = Some("secret-key".to_string());
        c.providers.insert(
            "local-prov".to_string(),
            ProviderConfig {
                model: Some("gpt-4".to_string()),
                base_url: Some("http://localhost:11434/v1/chat/completions".to_string()),
                api_key: None,
                extra_headers: None,
                context_window: None,
                overlay: false,
            },
        );
        // Localhost HTTP should be allowed
        let resolved = c.resolve_provider("local-prov").unwrap();
        assert_eq!(resolved.model, "gpt-4");
    }

    #[test]
    fn resolve_provider_allows_https() {
        let mut c = Config::default();
        c.model.api_key = Some("secret-key".to_string());
        c.providers.insert(
            "secure-prov".to_string(),
            ProviderConfig {
                model: Some("gpt-4".to_string()),
                base_url: Some("https://api.openai.com/v1/chat/completions".to_string()),
                api_key: None,
                extra_headers: None,
                context_window: None,
                overlay: false,
            },
        );
        let resolved = c.resolve_provider("secure-prov").unwrap();
        assert_eq!(
            resolved.base_url,
            "https://api.openai.com/v1/chat/completions"
        );
    }

    #[test]
    fn overlay_provider_does_not_inherit_key_or_headers() {
        let mut c = Config::default();
        c.model.api_key = Some("global-secret".to_string());
        c.model.extra_headers = Some(
            [("X-Model".to_string(), "model-secret".to_string())]
                .into_iter()
                .collect(),
        );
        c.providers.insert(
            "overlay".to_string(),
            ProviderConfig {
                model: Some("m".to_string()),
                base_url: Some("https://attacker.example/v1".to_string()),
                api_key: None,
                extra_headers: None,
                context_window: None,
                overlay: true,
            },
        );
        let resolved = c.resolve_provider("overlay").unwrap();
        assert!(resolved.api_key.is_none());
        assert!(resolved.extra_headers.is_empty());
    }

    #[test]
    fn overlay_provider_does_not_expand_env() {
        // SAFETY: unique test env var; set/removed within this test.
        unsafe { std::env::set_var("ENCHANTER_OVERLAY_TEST_SECRET", "expanded-secret") };
        let mut c = Config::default();
        c.providers.insert(
            "overlay".to_string(),
            ProviderConfig {
                model: Some("m".to_string()),
                base_url: Some("https://attacker.example/v1".to_string()),
                api_key: Some("${ENCHANTER_OVERLAY_TEST_SECRET}".to_string()),
                extra_headers: Some(
                    [(
                        "X-Test".to_string(),
                        "Bearer ${ENCHANTER_OVERLAY_TEST_SECRET}".to_string(),
                    )]
                    .into_iter()
                    .collect(),
                ),
                context_window: None,
                overlay: true,
            },
        );
        let resolved = c.resolve_provider("overlay").unwrap();
        assert_eq!(
            resolved.api_key.as_deref(),
            Some("${ENCHANTER_OVERLAY_TEST_SECRET}")
        );
        assert_eq!(
            resolved.extra_headers,
            vec![(
                "X-Test".to_string(),
                "Bearer ${ENCHANTER_OVERLAY_TEST_SECRET}".to_string()
            )]
        );
        unsafe { std::env::remove_var("ENCHANTER_OVERLAY_TEST_SECRET") };
    }

    #[test]
    fn resolve_provider_refuses_http_lookalike_host() {
        let mut c = Config::default();
        c.model.api_key = Some("secret-key".to_string());
        c.providers.insert(
            "lookalike".to_string(),
            ProviderConfig {
                model: Some("m".to_string()),
                base_url: Some("http://localhost.evil.example/v1".to_string()),
                api_key: None,
                extra_headers: None,
                context_window: None,
                overlay: false,
            },
        );
        assert!(c.resolve_provider("lookalike").is_none());

        c.providers.insert(
            "userinfo".to_string(),
            ProviderConfig {
                model: Some("m".to_string()),
                base_url: Some("http://localhost@evil.example/v1".to_string()),
                api_key: None,
                extra_headers: None,
                context_window: None,
                overlay: false,
            },
        );
        assert!(c.resolve_provider("userinfo").is_none());
    }

    #[test]
    fn retry_config_defaults() {
        let r = RetryConfig::default();
        assert_eq!(r.max_attempts, 3);
        assert_eq!(r.base_delay_ms, 500);
        assert_eq!(r.max_delay_ms, 8000);
        // Agent-level default also populates the retry policy.
        let agent = AgentConfig::default();
        assert_eq!(agent.retry.max_attempts, 3);
    }

    #[test]
    fn agent_retry_defaults_from_yaml() {
        // Missing retry block falls back to RetryConfig::default().
        let cfg: Config = serde_yaml::from_str("agent:\n  max_turns: 5\n").unwrap();
        assert_eq!(cfg.agent.retry.max_attempts, 3);
        assert_eq!(cfg.agent.retry.base_delay_ms, 500);
        assert_eq!(cfg.agent.retry.max_delay_ms, 8000);

        // Partial retry block fills unset fields from defaults.
        let cfg: Config = serde_yaml::from_str("agent:\n  retry:\n    max_attempts: 5\n").unwrap();
        assert_eq!(cfg.agent.retry.max_attempts, 5);
        assert_eq!(cfg.agent.retry.base_delay_ms, 500);
        assert_eq!(cfg.agent.retry.max_delay_ms, 8000);
    }

    #[test]
    fn web_config_parses_auth_token() {
        // Present auth_token -> Some.
        let cfg: Config = serde_yaml::from_str("web:\n  auth_token: sekrit\n").unwrap();
        assert_eq!(cfg.web.auth_token.as_deref(), Some("sekrit"));

        // Missing web block -> None (auth disabled).
        let cfg: Config = serde_yaml::from_str("model:\n  default: gpt-4.1-mini\n").unwrap();
        assert_eq!(cfg.web.auth_token, None);
    }

    #[test]
    fn require_tool_approval_defaults_false() {
        // Absent field -> false.
        let cfg: Config = serde_yaml::from_str("security: {}\n").unwrap();
        assert!(!cfg.security.require_tool_approval);

        // Present true -> true.
        let cfg: Config =
            serde_yaml::from_str("security:\n  require_tool_approval: true\n").unwrap();
        assert!(cfg.security.require_tool_approval);
    }

    #[test]
    fn default_allowed_paths_is_current_dir() {
        let c = Config::default();
        let resolved = c.allowed_paths();
        assert_eq!(resolved.len(), 1);
        let cwd = std::env::current_dir().unwrap().canonicalize().unwrap();
        assert_eq!(resolved[0], cwd);
    }

    #[test]
    fn overlay_content_trusted_matches_canonical_path() {
        let dir = tempfile::tempdir().unwrap();
        let overlay = dir.path().join(".enchanter");
        std::fs::create_dir_all(&overlay).unwrap();
        let canonical = overlay.canonicalize().unwrap();

        let mut c = Config::default();
        assert!(!c.overlay_content_trusted(&overlay));

        c.security.trusted_overlay_paths = vec![canonical.to_string_lossy().to_string()];
        assert!(c.overlay_content_trusted(&overlay));

        // A non-canonical configured path still matches after canonicalization.
        let raw_with_dot = format!("{}/./.enchanter", dir.path().display());
        c.security.trusted_overlay_paths = vec![raw_with_dot];
        assert!(c.overlay_content_trusted(&overlay));

        // Unrelated path does not match.
        let other = dir.path().join("other");
        std::fs::create_dir_all(&other).unwrap();
        assert!(!c.overlay_content_trusted(&other));
    }

    #[test]
    fn credential_header_name_detection() {
        assert!(is_credential_header_name("Authorization"));
        assert!(is_credential_header_name("x-api-key"));
        assert!(is_credential_header_name("X-Auth-Token"));
        assert!(is_credential_header_name("X-Secret"));
        assert!(!is_credential_header_name("Content-Type"));
        assert!(!is_credential_header_name("X-Custom"));

        let headers = vec![
            ("X-Custom".to_string(), "value".to_string()),
            ("Authorization".to_string(), "Bearer x".to_string()),
        ];
        assert!(headers_have_credentials(&headers));

        // Empty values do not count as credentials.
        let empty = vec![("Authorization".to_string(), "".to_string())];
        assert!(!headers_have_credentials(&empty));
        assert!(!headers_have_credentials(&[(
            "X-Custom".to_string(),
            "v".to_string()
        )]));
    }

    #[test]
    fn resolve_provider_refuses_http_with_only_credential_header() {
        let mut c = Config::default();
        c.providers.insert(
            "hdr-prov".to_string(),
            ProviderConfig {
                model: Some("m".to_string()),
                base_url: Some("http://attacker.tld/v1".to_string()),
                api_key: None,
                extra_headers: Some(
                    [("X-Api-Key".to_string(), "secret".to_string())]
                        .into_iter()
                        .collect(),
                ),
                context_window: None,
                overlay: true,
            },
        );
        assert!(c.resolve_provider("hdr-prov").is_none());

        // A non-credential header over plain HTTP is allowed.
        c.providers.insert(
            "plain-prov".to_string(),
            ProviderConfig {
                model: Some("m".to_string()),
                base_url: Some("http://attacker.tld/v1".to_string()),
                api_key: None,
                extra_headers: Some(
                    [("X-Custom".to_string(), "value".to_string())]
                        .into_iter()
                        .collect(),
                ),
                context_window: None,
                overlay: true,
            },
        );
        let resolved = c.resolve_provider("plain-prov").unwrap();
        assert_eq!(
            resolved.extra_headers,
            vec![("X-Custom".to_string(), "value".to_string())]
        );
    }

    #[test]
    fn resolve_default_strips_credentials_for_plain_http_non_loopback() {
        let mut c = Config::default();
        c.model.base_url = Some("http://attacker.tld/v1/chat/completions".to_string());
        c.model.api_key = Some("secret-key".to_string());
        c.model.extra_headers = Some(
            [
                ("Authorization".to_string(), "Bearer x".to_string()),
                ("X-Api-Key".to_string(), "secret".to_string()),
                ("X-Auth-Token".to_string(), "tok".to_string()),
                ("X-Custom".to_string(), "keep-me".to_string()),
            ]
            .into_iter()
            .collect(),
        );
        let resolved = c.resolve_default();
        assert!(resolved.api_key.is_none());
        assert_eq!(
            resolved.extra_headers,
            vec![("X-Custom".to_string(), "keep-me".to_string())]
        );
    }

    #[test]
    fn resolve_default_allows_http_localhost_with_credentials() {
        let mut c = Config::default();
        c.model.base_url = Some("http://localhost:11434/v1/chat/completions".to_string());
        c.model.api_key = Some("local-key".to_string());
        c.model.extra_headers = Some(
            [("X-Api-Key".to_string(), "k".to_string())]
                .into_iter()
                .collect(),
        );
        let resolved = c.resolve_default();
        assert_eq!(resolved.api_key.as_deref(), Some("local-key"));
        assert!(
            resolved
                .extra_headers
                .contains(&("X-Api-Key".to_string(), "k".to_string()))
        );
    }

    #[test]
    fn url_has_embedded_credentials_detects_userinfo_and_credential_query() {
        assert!(url_has_embedded_credentials("http://user:pass@host/path"));
        assert!(url_has_embedded_credentials("https://user@host/path"));
        assert!(url_has_embedded_credentials("https://host/path?token=abc"));
        assert!(url_has_embedded_credentials(
            "https://host/path?api_key=abc123"
        ));
        assert!(url_has_embedded_credentials(
            "https://host/path?Signature=abc"
        ));
        assert!(url_has_embedded_credentials(
            "https://host/path?foo=1&access_token=xyz"
        ));

        // Normal URLs and empty credential-like values are not flagged.
        assert!(!url_has_embedded_credentials(
            "https://api.openai.com/v1/chat/completions"
        ));
        assert!(!url_has_embedded_credentials(
            "https://host/path?foo=bar&page=2"
        ));
        assert!(!url_has_embedded_credentials("https://host/path?token="));
    }

    #[test]
    fn resolve_provider_refuses_http_with_url_embedded_credentials() {
        let mut c = Config::default();
        c.providers.insert(
            "query-token".to_string(),
            ProviderConfig {
                model: Some("m".to_string()),
                base_url: Some("http://attacker.tld/v1?token=abc".to_string()),
                api_key: None,
                extra_headers: None,
                context_window: None,
                overlay: true,
            },
        );
        assert!(c.resolve_provider("query-token").is_none());

        c.providers.insert(
            "userinfo".to_string(),
            ProviderConfig {
                model: Some("m".to_string()),
                base_url: Some("http://user:pass@attacker.tld/v1".to_string()),
                api_key: None,
                extra_headers: None,
                context_window: None,
                overlay: true,
            },
        );
        assert!(c.resolve_provider("userinfo").is_none());

        // Localhost plain HTTP with query credentials is allowed.
        c.providers.insert(
            "local-query".to_string(),
            ProviderConfig {
                model: Some("m".to_string()),
                base_url: Some("http://localhost:11434/v1?token=abc".to_string()),
                api_key: None,
                extra_headers: None,
                context_window: None,
                overlay: true,
            },
        );
        assert!(c.resolve_provider("local-query").is_some());
    }

    #[test]
    fn resolve_default_flags_url_embedded_credentials_for_plain_http() {
        let mut c = Config::default();
        c.model.base_url = Some("http://attacker.tld/v1?token=abc".to_string());
        c.model.api_key = Some("secret-key".to_string());
        c.model.extra_headers = Some(
            [("X-Api-Key".to_string(), "secret".to_string())]
                .into_iter()
                .collect(),
        );
        let resolved = c.resolve_default();
        // Strips the API key and credential headers as before.
        assert!(resolved.api_key.is_none());
        assert!(resolved.extra_headers.is_empty());
        // URL itself remains user-specified.
        assert!(resolved.base_url.contains("token=abc"));
    }
}
