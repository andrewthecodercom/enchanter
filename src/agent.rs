//! Agent session — extracted conversation state and logic.
//!
//! Separates the core agent loop from CLI display concerns so it can be
//! used by both the REPL and the daemon (Phase 2).

use anyhow::Result;
use colored::Colorize;
use serde_json::Value;
use std::path::PathBuf;
use tokio::sync::mpsc;

use crate::activity_log::{self, ActivityEvent, ApiCallGuard, ToolCallGuard};
use crate::api::{LlmClient, Message, TokenUsage};
use crate::config::{Config, ResolvedModel, SecurityConfig};
use crate::kstore::KnowledgeStore;
use crate::mcp::McpManager;
use crate::memory::MemoryStore;
use crate::prompt;
use crate::protocol::{ApprovalDecision, Event};
use crate::session::Session;
use crate::skills::SkillsIndex;
use crate::soul::Soul;
use crate::tools;

/// Tools whose results are safe to cache within a session — they are
/// read-only and their output doesn't change unless the underlying state
/// changes (which a mutating tool call would do, invalidating the cache).
const CACHEABLE_TOOLS: &[&str] = &["read_file", "list_directory", "search_files"];

/// Tools that mutate persistent state and are never safe to run without human
/// approval when `security.require_tool_approval` is true.
const APPROVAL_TOOLS: &[&str] = &[
    "exec_command",
    "write_file",
    "edit_file",
    "memory",
    "knowledge",
];

/// The full built-in tool set (approval-required + read-only).
const BUILTIN_TOOLS: &[&str] = &[
    "exec_command",
    "read_file",
    "write_file",
    "edit_file",
    "search_files",
    "list_directory",
    "memory",
    "knowledge",
];

/// Built-in tools that are read-only and never require approval.
const READONLY_TOOLS: &[&str] = &["read_file", "search_files", "list_directory"];

/// Whether a tool mutates state that is embedded in the system prompt
/// (memory or knowledge store), requiring a prompt refresh after dispatch.
fn tool_mutates_prompt(name: &str) -> bool {
    matches!(name, "memory" | "knowledge")
}

/// Prefix of the synthetic user message injected near the turn limit.
const SOFT_LIMIT_NUDGE_PREFIX: &str = "[System] You have ";
/// Prefix of the synthetic user message standing in for compacted history.
const COMPACTION_SUMMARY_PREFIX: &str =
    "[Summary of earlier conversation, condensed to save context]";

/// Whether `msg` is a synthetic user message injected by the harness (a
/// soft-limit nudge or a compaction summary) rather than typed by the user.
fn is_synthetic_user(msg: &Message) -> bool {
    if msg.role != "user" {
        return false;
    }
    msg.content.as_deref().is_some_and(|content| {
        content.starts_with(SOFT_LIMIT_NUDGE_PREFIX)
            || content.starts_with(COMPACTION_SUMMARY_PREFIX)
    })
}

/// Whether `msg` is a real user message (not harness-injected).
fn is_real_user(msg: &Message) -> bool {
    msg.role == "user" && !is_synthetic_user(msg)
}

/// Index of the most recent real user message, skipping synthetic nudges and
/// compaction summaries.
fn last_real_user_index(messages: &[Message]) -> Option<usize> {
    messages.iter().rposition(is_real_user)
}

/// Recover the name prefix from a generated `{name}_{uuid}` session ID, if any.
fn session_name_from_id(id: &str) -> Option<String> {
    let (prefix, suffix) = id.rsplit_once('_')?;
    if prefix.is_empty() || uuid::Uuid::parse_str(suffix).is_err() {
        return None;
    }
    Some(prefix.to_string())
}

/// Decide whether a tool call must be paused for human approval.
///
/// Only consulted when the flag is on: one of the mutating built-ins, an MCP
/// tool (uses the `__` server separator), or any tool not in the built-in set
/// at all. Read-only built-ins never require approval.
fn is_approval_required(flag: bool, name: &str) -> bool {
    if !flag {
        return false;
    }
    if READONLY_TOOLS.contains(&name) {
        return false;
    }
    APPROVAL_TOOLS.contains(&name) || name.contains("__") || !BUILTIN_TOOLS.contains(&name)
}

/// Cache for read-only tool results within a single agent session.
///
/// When the model calls `read_file("src/main.rs")` twice, the second call
/// returns the cached result instead of re-reading the file and re-inject
/// the full content as a new tool result message. This cuts token waste
/// from duplicate tool calls.
///
/// The cache is invalidated on any mutating tool call (write_file, edit_file,
/// exec_command) because those could change the underlying filesystem state
/// that the cached reads depend on.
#[derive(Debug, Clone, Default)]
pub struct ToolResultCache {
    entries: std::collections::HashMap<(String, String), String>,
}

impl ToolResultCache {
    fn cache_key(tool_name: &str, args: &serde_json::Value) -> (String, String) {
        (
            tool_name.to_string(),
            serde_json::to_string(args).unwrap_or_default(),
        )
    }

    /// Look up a cached result. Returns None if not cached.
    pub fn get(&self, tool_name: &str, args: &serde_json::Value) -> Option<&str> {
        if !CACHEABLE_TOOLS.contains(&tool_name) {
            return None;
        }
        let key = Self::cache_key(tool_name, args);
        self.entries.get(&key).map(|s| s.as_str())
    }

    /// Store a result in the cache (no-op for non-cacheable tools).
    pub fn insert(&mut self, tool_name: &str, args: &serde_json::Value, result: &str) {
        if !CACHEABLE_TOOLS.contains(&tool_name) {
            return;
        }
        let key = Self::cache_key(tool_name, args);
        self.entries.insert(key, result.to_string());
    }

    /// Invalidate the entire cache. Called after any mutating tool (write_file,
    /// edit_file, exec_command) because those could change filesystem state.
    pub fn invalidate(&mut self) {
        self.entries.clear();
    }
}

/// Running agent session — holds all state for one conversation.
pub struct AgentSession {
    pub config: Config,
    pub soul: Soul,
    pub memory: MemoryStore,
    pub kstore: KnowledgeStore,
    pub skills: SkillsIndex,
    pub mcp: McpManager,
    pub messages: Vec<Message>,
    pub resolved: ResolvedModel,
    pub client: LlmClient,
    pub session: Session,
    pub no_stream: bool,
    pub no_tools: bool,
    pub system_override: Option<String>,
    /// Cache for read-only tool results within the current session.
    /// Keyed by (tool_name, serialized_args). Prevents re-reading the same
    /// file or re-listing the same directory multiple times, cutting token
    /// waste from duplicate tool calls.
    pub tool_cache: ToolResultCache,
    /// Cumulative token usage reported by the provider across this session's
    /// API calls (estimated when the provider omits usage data).
    pub token_usage: TokenUsage,
    /// Usage from the most recent API call, if the provider reported it.
    /// prompt + completion approximates the current context window size.
    last_usage: Option<TokenUsage>,
    /// Context window size reported by the provider's /models endpoint,
    /// if queried successfully. Layered under config-declared context_window.
    api_context_size: Option<u64>,
    /// Session name prefix requested at construction, reused by `clear()` so a
    /// named session keeps its prefix after resetting.
    session_name: Option<String>,
    /// Tool-approval channel, set per-invocation by
    /// `chat_events_spawned_with_approval` (not part of SessionOptions).
    /// `approval_tx` keeps the sender alive so the agent's receiver doesn't
    /// see a closed channel while the UI holds the other end.
    pub approval_tx: Option<mpsc::UnboundedSender<ApprovalDecision>>,
    /// Receives the user's approve/reject decision for dangerous tool calls.
    pub approval_rx: Option<mpsc::UnboundedReceiver<ApprovalDecision>>,
}

/// Runtime options for an agent session, separate from the loaded core state.
#[derive(Debug, Default)]
pub struct SessionOptions {
    pub no_stream: bool,
    pub no_tools: bool,
    pub system_override: Option<String>,
    /// Optional session name prefix (e.g. "enchanter_tui") for named sessions.
    pub session_name: Option<String>,
}

/// Result of a single chat turn.
#[derive(Debug)]
#[allow(dead_code)]
pub struct ChatResult {
    pub response: Option<String>,
    pub tool_calls: usize,
}

/// Result of successfully spawning a streaming agent turn: the join handle
/// (which yields the agent back) and the event receiver.
pub type SpawnedTurn = (
    tokio::task::JoinHandle<Result<AgentSession>>,
    mpsc::UnboundedReceiver<Event>,
);

/// Failure to spawn a streaming turn, boxing the agent returned to the caller.
pub type SpawnTurnFailure = Box<(AgentSession, anyhow::Error)>;

/// Info about the session, for display and status reporting.
#[allow(dead_code)]
pub struct SessionInfo {
    pub model: String,
    pub base_url: String,
    pub api_key_set: bool,
    pub max_turns: Option<u32>,
    pub soft_limit: Option<u32>,
    pub tool_count: usize,
    pub mcp_tool_count: usize,
    pub mcp_servers: Vec<String>,
    pub skill_count: usize,
    pub session_id: String,
    pub session_title: Option<String>,
}

impl AgentSession {
    /// Create a new agent session from config, loading all state.
    pub fn new(
        config: Config,
        soul: Soul,
        memory: MemoryStore,
        kstore: KnowledgeStore,
        skills: SkillsIndex,
        resolved: ResolvedModel,
        options: SessionOptions,
    ) -> Result<Self> {
        let SessionOptions {
            no_stream,
            no_tools,
            system_override,
            session_name,
        } = options;
        let client = LlmClient::with_headers(
            &resolved.base_url,
            resolved.api_key.as_deref(),
            &resolved.model,
            resolved.extra_headers.clone(),
        );
        let mcp = McpManager::new();
        if !no_tools && !config.mcp.servers.is_empty() {
            // MCP startup is async, handled by `start_mcp()` later.
        }
        let session = match &session_name {
            Some(name) => Session::new_named(&resolved.model, name)?,
            None => Session::new(&resolved.model)?,
        };

        let system_prompt = match &system_override {
            Some(s) => s.clone(),
            None => prompt::build_system_prompt_with_model(
                &soul,
                &memory,
                &kstore,
                &skills,
                &config,
                &resolved.model,
            ),
        };
        let messages = vec![Message::system(&system_prompt)];

        // TODO: session.append for initial system message — handled by caller for now

        Ok(Self {
            config,
            soul,
            memory,
            kstore,
            skills,
            mcp,
            messages,
            resolved,
            client,
            session,
            no_stream,
            no_tools,
            system_override,
            tool_cache: ToolResultCache::default(),
            token_usage: TokenUsage::default(),
            last_usage: None,
            api_context_size: None,
            session_name,
            approval_tx: None,
            approval_rx: None,
        })
    }

    /// Resume a previous session by ID. Loads the conversation history from
    /// the session JSONL file, rebuilds the system prompt from the current
    /// config/soul/memory/knowledge/skills, and continues from where the
    /// old session left off.
    ///
    /// The old session's JSONL file is reopened in append mode, so new
    /// messages are appended to the same file. This means the full
    /// conversation (old + new) is preserved on disk for later replay.
    #[expect(clippy::too_many_arguments)]
    pub fn resume(
        config: Config,
        soul: Soul,
        memory: MemoryStore,
        kstore: KnowledgeStore,
        skills: SkillsIndex,
        resolved: ResolvedModel,
        options: SessionOptions,
        session_id: &str,
    ) -> Result<Self> {
        let SessionOptions {
            no_stream,
            no_tools,
            system_override,
            session_name,
        } = options;
        let session_name = session_name.or_else(|| session_name_from_id(session_id));
        let client = LlmClient::with_headers(
            &resolved.base_url,
            resolved.api_key.as_deref(),
            &resolved.model,
            resolved.extra_headers.clone(),
        );
        let mcp = McpManager::new();

        // Reopen the existing session file for appending, and load all
        // previous entries.
        let (session, entries) = Session::resume(session_id)?;

        // Build a fresh system prompt from the current config. This ensures
        // any config/soul/memory changes since the original session are
        // reflected. The old system prompt (if any) from the JSONL is
        // replaced by this fresh one.
        let system_prompt = match &system_override {
            Some(s) => s.clone(),
            None => prompt::build_system_prompt_with_model(
                &soul,
                &memory,
                &kstore,
                &skills,
                &config,
                &resolved.model,
            ),
        };

        // Convert old session entries to messages, then replace the system
        // prompt (first message) with the freshly built one. If the old
        // session had no system message, prepend one.
        let mut messages = Session::entries_to_messages(&entries);
        if messages.is_empty() {
            messages.push(Message::system(&system_prompt));
        } else if messages[0].role == "system" {
            messages[0] = Message::system(&system_prompt);
        } else {
            messages.insert(0, Message::system(&system_prompt));
        }

        Ok(Self {
            config,
            soul,
            memory,
            kstore,
            skills,
            mcp,
            messages,
            resolved,
            client,
            session,
            no_stream,
            no_tools,
            system_override,
            tool_cache: ToolResultCache::default(),
            token_usage: TokenUsage::default(),
            last_usage: None,
            api_context_size: None,
            session_name,
            approval_tx: None,
            approval_rx: None,
        })
    }

    /// Start MCP servers (async — must be called from a tokio runtime).
    pub async fn start_mcp(&mut self) {
        if !self.no_tools && !self.config.mcp.servers.is_empty() {
            self.mcp.start_all(&self.config.mcp.servers).await;
        }
    }

    /// Shut down MCP servers.
    pub async fn shutdown_mcp(&mut self) {
        self.mcp.shutdown_all().await;
    }

    /// Build the combined tools payload (built-in + MCP).
    pub fn tools_payload(&self) -> Option<Value> {
        if self.no_tools {
            return None;
        }
        let mut all_tools = tools::tools_json();
        all_tools.extend(self.mcp.all_tools_json());
        Some(Value::Array(all_tools))
    }

    /// Get session info for display.
    pub fn info(&self) -> SessionInfo {
        let tools_payload = self.tools_payload();
        let tool_count = tools_payload
            .as_ref()
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        SessionInfo {
            model: self.resolved.model.clone(),
            base_url: self.resolved.base_url.clone(),
            api_key_set: self.resolved.api_key.is_some(),
            max_turns: self.config.max_turns(),
            soft_limit: self.config.soft_limit(),
            tool_count,
            mcp_tool_count: self.mcp.total_tool_count(),
            mcp_servers: self
                .mcp
                .server_names()
                .into_iter()
                .map(String::from)
                .collect(),
            skill_count: self.skills.skills.len(),
            session_id: self.session.id().to_string(),
            session_title: self.session.title().map(String::from),
        }
    }

    /// Estimate the total token footprint of the current message window.
    /// Includes the system prompt and all conversation history.
    pub fn estimated_context_tokens(&self) -> u64 {
        estimate_messages_tokens(&self.messages)
    }

    /// Cumulative token usage as reported by the provider across this
    /// session's API calls (estimated when providers omit usage data).
    pub fn token_usage(&self) -> TokenUsage {
        self.token_usage
    }

    /// Usage from the most recent API call. prompt + completion approximates
    /// the current context window size (provider-reported, more accurate than
    /// estimated_context_tokens).
    pub fn last_usage(&self) -> Option<TokenUsage> {
        self.last_usage
    }

    /// Context window size reported by the provider's /models endpoint, if any.
    /// Exposed so callers (daemon model override) can preserve it across a
    /// temporary model switch.
    pub(crate) fn api_context_size(&self) -> Option<u64> {
        self.api_context_size
    }

    /// Restore/set the provider-queried context window size.
    pub(crate) fn set_api_context_size(&mut self, value: Option<u64>) {
        self.api_context_size = value;
    }

    /// Query the provider's /models endpoint for this model's context window.
    /// Best-effort: on failure the built-in table remains the fallback.
    pub async fn refresh_api_context_size(&mut self) {
        let info = crate::model_info::fetch_model_context_info(
            &self.resolved.base_url,
            self.resolved.api_key.as_deref(),
        )
        .await;
        if let Some(info) = info.get(&self.resolved.model) {
            self.set_api_context_size(info.context_size);
        }
    }

    /// Effective context budget for the current model:
    /// config-declared context_window > provider-reported > built-in table.
    pub fn context_budget(&self) -> Option<u64> {
        self.budget_with_source().map(|(b, _)| b)
    }

    /// Effective budget plus where the number came from.
    pub fn budget_with_source(&self) -> Option<(u64, crate::model_info::ContextSource)> {
        if let Some(cw) = self.resolved.context_window {
            return Some((cw, crate::model_info::ContextSource::Config));
        }
        if let Some(api) = self.api_context_size() {
            return Some((api, crate::model_info::ContextSource::ApiQuery));
        }
        crate::status_bar::model_context_size(&self.resolved.model)
            .map(|b| (b, crate::model_info::ContextSource::BuiltinTable))
    }

    /// Run one agent loop: call model, handle tool_calls, repeat until done or max_turns.
    /// Returns the final text response and the number of tool calls made.
    pub async fn chat(&mut self, user_prompt: &str) -> Result<ChatResult> {
        let user_msg = Message::user(user_prompt);
        self.session.append(&user_msg)?;
        self.messages.push(user_msg);

        let result = self.run_agent_loop().await?;
        Ok(result)
    }

    /// Run one agent loop, emitting events through a channel.
    /// Returns the final ChatResult and the receiving end of the event channel.
    /// The caller should read events from the receiver and handle them (print,
    /// send over socket, etc.). Event::Done signals the end.
    /// Start a chat and immediately return the event receiver, spawning the
    /// agent loop on a background task so events stream in real time.
    /// Returns the JoinHandle (which yields the AgentSession back when done)
    /// and the event receiver.
    pub fn chat_events_spawned(self, user_prompt: &str) -> Result<SpawnedTurn> {
        self.chat_events_spawned_with_approval(user_prompt, None, None)
    }

    /// Like [`Self::chat_events_spawned`], but returns the [`AgentSession`] back
    /// in the error when the turn cannot be spawned (for example, if appending
    /// the user message to the session file fails). Callers that keep a
    /// long-lived agent (the daemon) use this so a spawn failure never loses
    /// the session.
    #[cfg_attr(not(unix), allow(dead_code))]
    pub fn chat_events_spawned_recover(
        self,
        user_prompt: &str,
    ) -> std::result::Result<SpawnedTurn, SpawnTurnFailure> {
        self.spawn_turn_events(Some(user_prompt), None, None)
    }

    /// Like [`Self::chat_events_spawned`], but wires up a tool-approval channel
    /// so dangerous tool calls pause and ask the caller (REPL/web UI) before
    /// executing when `security.require_tool_approval` is true. `approval_tx`
    /// and `approval_rx` are the two ends of the same unbounded channel; the
    /// receiver is consumed by the agent loop, the sender stays with the UI.
    pub fn chat_events_spawned_with_approval(
        self,
        user_prompt: &str,
        approval_tx: Option<mpsc::UnboundedSender<ApprovalDecision>>,
        approval_rx: Option<mpsc::UnboundedReceiver<ApprovalDecision>>,
    ) -> Result<SpawnedTurn> {
        self.chat_events_spawned_with_approval_recover(user_prompt, approval_tx, approval_rx)
            .map_err(|failure| failure.1)
    }

    /// Like [`Self::chat_events_spawned_with_approval`], but returns the
    /// [`AgentSession`] back in the error when the turn cannot be spawned, so
    /// long-lived callers (REPL) do not lose the agent on spawn failure.
    #[allow(dead_code)]
    pub fn chat_events_spawned_with_approval_recover(
        self,
        user_prompt: &str,
        approval_tx: Option<mpsc::UnboundedSender<ApprovalDecision>>,
        approval_rx: Option<mpsc::UnboundedReceiver<ApprovalDecision>>,
    ) -> std::result::Result<SpawnedTurn, SpawnTurnFailure> {
        self.spawn_turn_events(Some(user_prompt), approval_tx, approval_rx)
    }

    /// Start a retry and immediately return the event receiver, spawning the
    /// agent loop on a background task.
    pub fn retry_events_spawned(self) -> Result<SpawnedTurn> {
        self.retry_events_spawned_with_approval(None, None)
    }

    /// Like [`Self::retry_events_spawned`], but with a tool-approval channel
    /// wired up (see [`Self::chat_events_spawned_with_approval`]).
    pub fn retry_events_spawned_with_approval(
        self,
        approval_tx: Option<mpsc::UnboundedSender<ApprovalDecision>>,
        approval_rx: Option<mpsc::UnboundedReceiver<ApprovalDecision>>,
    ) -> Result<SpawnedTurn> {
        self.retry_events_spawned_with_approval_recover(approval_tx, approval_rx)
            .map_err(|failure| failure.1)
    }

    /// Like [`Self::retry_events_spawned_with_approval`], but returns the
    /// [`AgentSession`] back in the error when the turn cannot be spawned.
    #[allow(dead_code)]
    pub fn retry_events_spawned_with_approval_recover(
        self,
        approval_tx: Option<mpsc::UnboundedSender<ApprovalDecision>>,
        approval_rx: Option<mpsc::UnboundedReceiver<ApprovalDecision>>,
    ) -> std::result::Result<SpawnedTurn, SpawnTurnFailure> {
        self.spawn_turn_events(None, approval_tx, approval_rx)
    }

    /// Shared implementation for spawned chat/retry turns. On failure before
    /// the task is spawned, the agent is returned to the caller.
    fn spawn_turn_events(
        mut self,
        user_prompt: Option<&str>,
        approval_tx: Option<mpsc::UnboundedSender<ApprovalDecision>>,
        approval_rx: Option<mpsc::UnboundedReceiver<ApprovalDecision>>,
    ) -> std::result::Result<SpawnedTurn, SpawnTurnFailure> {
        self.approval_tx = approval_tx;
        self.approval_rx = approval_rx;
        if let Some(user_prompt) = user_prompt {
            let user_msg = Message::user(user_prompt);
            if let Err(e) = self.session.append(&user_msg) {
                return Err(Box::new((self, e)));
            }
            self.messages.push(user_msg);
        } else if let Err(e) = self.truncate_for_retry() {
            return Err(Box::new((self, e)));
        }
        let (tx, rx) = mpsc::unbounded_channel();
        let handle = tokio::spawn(async move {
            if let Err(e) = self.run_agent_loop_events(&tx).await {
                let _ = tx.send(Event::Error {
                    message: e.to_string(),
                });
            }
            Ok(self)
        });
        Ok((handle, rx))
    }

    /// Retry the last message, emitting events through a channel.
    #[allow(dead_code)]
    pub async fn retry_events(&mut self) -> Result<(ChatResult, mpsc::UnboundedReceiver<Event>)> {
        self.truncate_for_retry()?;
        let (tx, rx) = mpsc::unbounded_channel();
        let result = self.run_agent_loop_events(&tx).await?;
        Ok((result, rx))
    }

    /// Continue from existing messages (e.g., /retry).
    #[expect(dead_code)]
    pub async fn retry(&mut self) -> Result<ChatResult> {
        // Remove everything after last real user message, then re-run
        self.truncate_for_retry()?;
        self.run_agent_loop().await
    }

    /// Rebuild the live message window from the session file on disk, keeping a
    /// freshly built system prompt at index 0 and clearing the read-only tool
    /// cache. Used after undo/retry so ephemeral state (compaction summaries,
    /// nudges) never diverges from persisted history.
    fn reload_history_from_session(&mut self) -> Result<()> {
        let entries = self.session.load_current_entries()?;
        let mut messages = Session::entries_to_messages(&entries);
        let system_prompt = match &self.system_override {
            Some(s) => s.clone(),
            None => prompt::build_system_prompt_with_model(
                &self.soul,
                &self.memory,
                &self.kstore,
                &self.skills,
                &self.config,
                &self.resolved.model,
            ),
        };
        if messages.is_empty() {
            messages.push(Message::system(&system_prompt));
        } else if messages[0].role == "system" {
            messages[0] = Message::system(&system_prompt);
        } else {
            messages.insert(0, Message::system(&system_prompt));
        }
        self.messages = messages;
        self.tool_cache = ToolResultCache::default();
        Ok(())
    }

    /// Drop everything after the last real user message (skipping synthetic
    /// nudges/summaries) from both the live window and the session file.
    fn truncate_for_retry(&mut self) -> Result<bool> {
        let Some(idx) = last_real_user_index(&self.messages) else {
            self.session.truncate_from_last_user(false)?;
            self.reload_history_from_session()?;
            return Ok(false);
        };
        if idx + 1 < self.messages.len() {
            self.messages.truncate(idx + 1);
        }
        self.session.truncate_from_last_user(false)?;
        self.reload_history_from_session()?;
        Ok(true)
    }

    /// Undo the last exchange (remove everything after and including last real
    /// user message) from both the live window and the session file.
    pub fn undo(&mut self) -> Result<bool> {
        let Some(idx) = last_real_user_index(&self.messages) else {
            return Ok(false);
        };
        self.session.truncate_from_last_user(true)?;
        self.messages.truncate(idx);
        self.reload_history_from_session()?;
        Ok(true)
    }

    /// Clear conversation and start a new session.
    pub fn clear(&mut self) -> Result<()> {
        let fresh_prompt = match &self.system_override {
            Some(s) => s.clone(),
            None => prompt::build_system_prompt_with_model(
                &self.soul,
                &self.memory,
                &self.kstore,
                &self.skills,
                &self.config,
                &self.resolved.model,
            ),
        };
        let system_msg = Message::system(&fresh_prompt);
        let mut new_session = match &self.session_name {
            Some(name) => Session::new_named(&self.resolved.model, name)?,
            None => Session::new(&self.resolved.model)?,
        };
        new_session.append(&system_msg)?;
        self.messages = vec![system_msg];
        self.session = new_session;
        self.tool_cache = ToolResultCache::default();
        self.token_usage = TokenUsage::default();
        self.last_usage = None;
        Ok(())
    }

    /// Rebuild the system prompt from the current soul, memory, knowledge,
    /// skills, and config unless an explicit `system_override` was supplied.
    /// Only updates `messages[0]` when it is a system message.
    pub fn refresh_system_prompt(&mut self) {
        if self.system_override.is_some() {
            return;
        }
        if self.messages.first().map(|m| m.role.as_str()) != Some("system") {
            return;
        }
        let fresh = prompt::build_system_prompt_with_model(
            &self.soul,
            &self.memory,
            &self.kstore,
            &self.skills,
            &self.config,
            &self.resolved.model,
        );
        self.messages[0].content = Some(fresh);
    }

    /// Cap and summarize memory entries if the configured threshold is
    /// exceeded, then refresh the system prompt when memory changed.
    pub async fn manage_memory(&mut self) -> Result<()> {
        let mem_config = self.config.memory_config().clone();
        let before_len = self.memory.memory_entries.len();
        let before_summary = self.memory.summary.clone();
        self.memory.manage(&self.client, &mem_config).await?;
        if self.memory.memory_entries.len() != before_len || self.memory.summary != before_summary {
            self.refresh_system_prompt();
        }
        Ok(())
    }

    /// Switch model/provider. Returns a description of the new model.
    pub fn switch_model(&mut self, name: &str) -> Result<String> {
        let new_resolved = if self.config.providers.contains_key(name) {
            self.config.resolve_provider(name).unwrap_or_else(|| {
                let default = self.config.resolve_default();
                ResolvedModel {
                    model: name.to_string(),
                    base_url: default.base_url,
                    api_key: default.api_key,
                    extra_headers: default.extra_headers,
                    context_window: default.context_window,
                }
            })
        } else {
            // Bare model name: keep the current provider's connection
            // settings (base_url, api_key, headers, context window) and only
            // swap the model.
            ResolvedModel {
                model: name.to_string(),
                ..self.resolved.clone()
            }
        };

        let provider_label = if self.config.providers.contains_key(name) {
            format!("{} (provider: {})", new_resolved.model, name)
        } else {
            new_resolved.model.clone()
        };

        self.client = LlmClient::with_headers(
            &new_resolved.base_url,
            new_resolved.api_key.as_deref(),
            &new_resolved.model,
            new_resolved.extra_headers.clone(),
        );
        self.resolved = new_resolved;
        // Provider-queried context size belongs to the previous model.
        self.set_api_context_size(None);

        // Refresh system prompt to update the Model: line
        if self.system_override.is_none() {
            let refreshed = prompt::build_system_prompt_with_model(
                &self.soul,
                &self.memory,
                &self.kstore,
                &self.skills,
                &self.config,
                &self.resolved.model,
            );
            if let Some(sys_msg) = self.messages.first_mut() {
                sys_msg.content = Some(refreshed);
            }
        }

        Ok(provider_label)
    }

    /// Run one agent loop, returning the result directly (no events).
    async fn run_agent_loop(&mut self) -> Result<ChatResult> {
        self.run_loop(EventSink::Silent).await
    }

    /// Run one agent loop, emitting events through a channel.
    async fn run_agent_loop_events(
        &mut self,
        tx: &mpsc::UnboundedSender<Event>,
    ) -> Result<ChatResult> {
        self.run_loop(EventSink::Channel(tx.clone())).await
    }

    /// Compact the live message window if its estimated token count exceeds the
    /// configured budget. Keeps the system prompt and the most recent turns
    /// verbatim, replacing the older span with a single synthetic summary
    /// message. The full conversation is still preserved on disk (session JSONL)
    /// — this only trims what is re-sent to the model each turn.
    ///
    /// On summarizer failure the window is left untouched (never drops history
    /// uncondensed), so a flaky summary call degrades to a longer prompt rather
    /// than lost context.
    async fn compact_if_needed(&mut self, sink: &EventSink) {
        let cfg = self.config.context_config();
        let max_tokens = cfg.max_tokens;
        let keep_last = cfg.keep_last_turns;

        // max_tokens == 0 disables compaction entirely.
        if max_tokens == 0 || estimate_messages_tokens(&self.messages) <= max_tokens {
            return;
        }

        let Some(split) = compaction_split(&self.messages, keep_last) else {
            return;
        };

        // Clone the span to summarize so we don't hold a borrow across the await.
        let head: Vec<Message> = self.messages[1..split].to_vec();
        let summary = match crate::summary::summarize_for_compaction(&self.client, &head).await {
            Ok(s) if !s.trim().is_empty() => s,
            _ => return,
        };

        let removed = split - 1;
        self.messages = apply_compaction(&self.messages, split, &summary);

        // Surface it the same way streaming output is surfaced: as an event for
        // channel consumers (daemon), and as a direct stderr notice for the
        // REPL/inline path, which prints rather than consuming events.
        activity_log::log(activity_log::ActivityEvent::Compacted {
            removed_messages: removed,
            budget_tokens: max_tokens,
        });
        match sink {
            EventSink::Channel(_) => sink.send(Event::Compacted {
                removed_messages: removed,
                budget_tokens: max_tokens,
            }),
            EventSink::Silent => {
                let note = format!(
                    "Compacted {} earlier message(s) into a summary to stay within the context budget (~{} tokens).",
                    removed, max_tokens
                );
                eprintln!("{} {}", "⟡".dimmed(), note.dimmed());
            }
        }
    }

    /// Core agent loop: call model, handle tool_calls, with soft-limit nudging
    /// and a hard turn limit as a safety net (or unlimited when max_turns is None).
    async fn run_loop(&mut self, sink: EventSink) -> Result<ChatResult> {
        if let Err(e) = self.manage_memory().await {
            eprintln!("Warning: memory management: {}", e);
        }
        let max_turns = self.config.max_turns();
        let soft_limit = self.config.soft_limit();
        let tools_payload = self.tools_payload();
        let mut total_tool_calls = 0;
        let mut soft_limit_triggered = false;
        let tool_count = tools_payload
            .as_ref()
            .and_then(|v| v.as_array())
            .map(|a| a.len());

        // Safety cap to prevent runaway loops from bugs (e.g., tool calling itself forever).
        // Only enforced when max_turns is unlimited.
        const SAFETY_CAP: u32 = 5000;

        let effective_limit = max_turns.unwrap_or(SAFETY_CAP);
        let mut turn: u32 = 0;
        let _loop_start = std::time::Instant::now();

        loop {
            let turn_start = std::time::Instant::now();
            activity_log::log(ActivityEvent::TurnStart { turn, max_turns });

            if let Some(limit) = max_turns {
                let turns_remaining = limit.saturating_sub(turn);

                // Roll up older turns into a summary if the live window is over budget.
                self.compact_if_needed(&sink).await;

                if !soft_limit_triggered
                    && soft_limit.unwrap_or(0) > 0
                    && turns_remaining <= soft_limit.unwrap_or(0)
                {
                    soft_limit_triggered = true;
                    let nudge = format!(
                        "{}{} turns remaining before the hard limit. Wrap up now: produce a final text response without any tool calls.",
                        SOFT_LIMIT_NUDGE_PREFIX, turns_remaining,
                    );
                    self.messages.push(Message::user(&nudge));
                }
            } else {
                // Unlimited: still compact if needed, but no soft-limit nudging.
                self.compact_if_needed(&sink).await;
            }

            // Log API call *before* we make it — if we hang here, the log will show it.
            let api_guard = ApiCallGuard::new(
                self.resolved.model.clone(),
                self.messages.len(),
                tool_count,
                !self.no_stream,
            );

            let result = if self.no_stream {
                self.client
                    .chat(
                        &self.messages,
                        tools_payload.as_ref(),
                        &self.config.agent.retry,
                    )
                    .await
            } else {
                match &sink {
                    EventSink::Channel(tx) => {
                        self.client
                            .chat_stream_with(
                                &self.messages,
                                tools_payload.as_ref(),
                                &self.config.agent.retry,
                                |token| {
                                    let _ = tx.send(Event::Content {
                                        text: token.to_string(),
                                    });
                                },
                            )
                            .await
                    }
                    EventSink::Silent => {
                        self.client
                            .chat_stream(
                                &self.messages,
                                tools_payload.as_ref(),
                                &self.config.agent.retry,
                            )
                            .await
                    }
                }
            };

            match result {
                Ok(ref cr) => {
                    api_guard.end(cr.has_tool_calls(), cr.content.as_deref().map(|s| s.len()));
                }
                Err(e) => {
                    api_guard.fail(e.to_string());
                    return Err(e);
                }
            };
            let result = result.unwrap();

            if let Some(u) = result.usage {
                self.last_usage = Some(u);
                self.token_usage.prompt_tokens += u.prompt_tokens;
                self.token_usage.completion_tokens += u.completion_tokens;
                self.token_usage.total_tokens += u.total_tokens;
            }

            if result.has_tool_calls() {
                let tool_calls = result.tool_calls.unwrap();

                // Emit content that came alongside tool calls. In streaming
                // mode the tokens were already delivered through the
                // streaming callback (which sends its own Event::Content per
                // token) — re-sending the accumulated text here would print
                // it a second time. Only the non-streaming path, which never
                // invokes the callback, needs this explicit emit.
                if self.no_stream
                    && let Some(ref content) = result.content
                    && !content.is_empty()
                {
                    sink.send(Event::Content {
                        text: content.clone(),
                    });
                }

                for tc in &tool_calls {
                    sink.send(Event::ToolCall {
                        id: tc.id.clone(),
                        name: tc.function.name.clone(),
                        arguments: tc.function.arguments.clone(),
                    });
                }

                let assistant_msg =
                    Message::assistant_with_tools(tool_calls.clone(), result.content);
                self.session.append(&assistant_msg)?;
                self.messages.push(assistant_msg);

                for tc in &tool_calls {
                    let tc_args: Value =
                        serde_json::from_str(&tc.function.arguments).unwrap_or(Value::Null);
                    let tool_name = &tc.function.name;

                    // Tool approval: when security.require_tool_approval is
                    // on, pause before executing dangerous tool calls (and
                    // before serving them from the cache — the user wants to
                    // know what the agent is doing). Rejected calls never
                    // touch the cache or the activity-log guard.
                    if is_approval_required(self.config.security.require_tool_approval, tool_name) {
                        let approval_id = uuid::Uuid::new_v4().to_string();
                        sink.send(Event::ToolApprovalRequired {
                            id: tc.id.clone(),
                            approval_id: approval_id.clone(),
                            name: tool_name.clone(),
                            arguments: tc.function.arguments.clone(),
                        });
                        let output = match &mut self.approval_rx {
                            Some(rx) => match wait_for_approval(
                                rx,
                                &approval_id,
                                std::time::Duration::from_secs(300),
                            )
                            .await
                            {
                                Ok(true) => {
                                    // Approved — fall through to normal dispatch below.
                                    None
                                }
                                Ok(false) => {
                                    Some("Error: tool call rejected by user".to_string())
                                }
                                Err(msg) => Some(msg),
                            },
                            None => Some(
                                "Error: tool call requires approval but no approval channel is connected"
                                    .to_string(),
                            ),
                        };
                        if let Some(rejected) = output {
                            sink.send(Event::ToolResult {
                                id: tc.id.clone(),
                                content: rejected.clone(),
                            });
                            let tool_msg = Message::tool_result(&tc.id, rejected);
                            self.session.append(&tool_msg)?;
                            self.messages.push(tool_msg);
                            total_tool_calls += 1;
                            continue;
                        }
                    }

                    // Check the read-only tool cache first. If this exact
                    // tool+args was already called in this session, return
                    // the cached result instead of re-executing and
                    // re-injecting the full output.
                    let output = if let Some(cached) = self.tool_cache.get(tool_name, &tc_args) {
                        cached.to_string()
                    } else {
                        // Log tool call *before* dispatch — if it hangs, the log shows exactly which one.
                        let tool_guard =
                            ToolCallGuard::new(tool_name.clone(), &tc.function.arguments, turn);
                        let output = dispatch_tool(
                            tool_name,
                            &tc_args,
                            &mut self.memory,
                            &mut self.kstore,
                            &mut self.mcp,
                            &self.config.allowed_paths(),
                            self.config.allow_unsandboxed_exec(),
                            &self.config.security,
                        )
                        .await;
                        tool_guard.end(&output, None);

                        // Cache read-only results; invalidate on mutating tools.
                        if CACHEABLE_TOOLS.contains(&tool_name.as_str()) {
                            self.tool_cache.insert(tool_name, &tc_args, &output);
                        } else {
                            self.tool_cache.invalidate();
                        }
                        output
                    };
                    sink.send(Event::ToolResult {
                        id: tc.id.clone(),
                        content: output.clone(),
                    });
                    let tool_msg = Message::tool_result(&tc.id, output);
                    self.session.append(&tool_msg)?;
                    self.messages.push(tool_msg);
                    total_tool_calls += 1;

                    // Memory/knowledge writes can change the system prompt
                    // even when `manage_memory` did not modify the store
                    // (under-threshold writes), so refresh messages[0] for
                    // subsequent API calls in this turn and future turns.
                    if tool_mutates_prompt(tool_name) {
                        self.refresh_system_prompt();
                    }
                }
            } else {
                let content = result.content;
                // Non-streaming mode: send the full content at once
                if self.no_stream
                    && let Some(ref text) = content
                {
                    sink.send(Event::Content { text: text.clone() });
                }
                if let Some(ref text) = content {
                    record_final_assistant(&mut self.messages, &mut self.session, Some(text))?;
                }

                activity_log::log(ActivityEvent::TurnEnd {
                    turn,
                    tool_calls: total_tool_calls,
                    duration_ms: turn_start.elapsed().as_millis() as u64,
                });

                sink.send(Event::Done);
                return Ok(ChatResult {
                    response: content,
                    tool_calls: total_tool_calls,
                });
            }

            activity_log::log(ActivityEvent::TurnEnd {
                turn,
                tool_calls: total_tool_calls,
                duration_ms: turn_start.elapsed().as_millis() as u64,
            });

            turn += 1;
            if turn >= effective_limit {
                break;
            }
        }

        let limit_display = match max_turns {
            Some(n) => format!("{}", n),
            None => "unlimited (safety cap)".to_string(),
        };
        activity_log::log(ActivityEvent::MaxTurnsReached {
            turn,
            limit: limit_display.clone(),
        });
        sink.send(Event::Error {
            message: format!("Max agent turns reached ({}).", limit_display),
        });
        anyhow::bail!(
            "Max agent turns reached ({}). The agent exceeded its turn limit without producing a final response.",
            limit_display
        );
    }
}

/// Event sink for the agent loop — either sends events through a channel or drops them.
enum EventSink {
    Channel(mpsc::UnboundedSender<Event>),
    Silent,
}

impl EventSink {
    fn send(&self, event: Event) {
        match self {
            EventSink::Channel(tx) => {
                let _ = tx.send(event);
            }
            EventSink::Silent => {}
        }
    }
}

/// Wait for the user's decision for `approval_id`, ignoring decisions for any
/// other approval request (stale or duplicate replies).
async fn wait_for_approval(
    rx: &mut mpsc::UnboundedReceiver<ApprovalDecision>,
    approval_id: &str,
    timeout: std::time::Duration,
) -> Result<bool, String> {
    let deadline = std::time::Instant::now() + timeout;
    loop {
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() {
            return Err("Error: tool call timed out waiting for approval".to_string());
        }
        match tokio::time::timeout(remaining, rx.recv()).await {
            Ok(Some(decision)) if decision.approval_id == approval_id => {
                return Ok(decision.approve);
            }
            Ok(Some(_)) => continue,
            Ok(None) => return Err("Error: tool call rejected by user".to_string()),
            Err(_) => {
                return Err("Error: tool call timed out waiting for approval".to_string());
            }
        }
    }
}

/// Dispatch a tool call — built-in tools first, then MCP.
#[allow(clippy::too_many_arguments)]
async fn dispatch_tool(
    name: &str,
    args: &Value,
    memory: &mut MemoryStore,
    kstore: &mut KnowledgeStore,
    mcp: &mut McpManager,
    allowed_paths: &[PathBuf],
    allow_unsandboxed_exec: bool,
    security: &SecurityConfig,
) -> String {
    let built_in_names = [
        "exec_command",
        "read_file",
        "write_file",
        "edit_file",
        "search_files",
        "list_directory",
        "memory",
        "knowledge",
    ];
    if built_in_names.contains(&name) {
        tools::dispatch(
            name,
            args,
            memory,
            kstore,
            allowed_paths,
            allow_unsandboxed_exec,
            security,
        )
        .await
    } else if name.contains("__") {
        match mcp.dispatch(name, args).await {
            Some(Ok(result)) => result,
            Some(Err(e)) => format!("MCP error: {}", e),
            None => format!("Unknown tool: {}", name),
        }
    } else {
        format!("Unknown tool: {}", name)
    }
}

/// Persist a final assistant text response and add it to the live message
/// history. Both the session JSONL and `messages` must agree so the next model
/// call sees the answer.
fn record_final_assistant(
    messages: &mut Vec<Message>,
    session: &mut Session,
    content: Option<&str>,
) -> Result<()> {
    if let Some(text) = content {
        let assistant_msg = Message::assistant(text);
        session.append(&assistant_msg)?;
        messages.push(assistant_msg);
    }
    Ok(())
}

// ── Rolling-context compaction helpers (pure, unit-tested) ──────────

/// Estimate the token footprint of a single message: content plus any tool-call
/// names and arguments. Uses the shared chars÷4 heuristic.
fn estimate_message_tokens(msg: &Message) -> u64 {
    use crate::prompt::inspect::estimate_tokens;
    let mut total = msg.content.as_deref().map(estimate_tokens).unwrap_or(0);
    if let Some(tool_calls) = &msg.tool_calls {
        for tc in tool_calls {
            total += estimate_tokens(&tc.function.name);
            total += estimate_tokens(&tc.function.arguments);
        }
    }
    total
}

/// Estimate the total token footprint of a message window.
pub fn estimate_messages_tokens(messages: &[Message]) -> u64 {
    messages.iter().map(estimate_message_tokens).sum()
}

/// Decide where to split history for compaction. Returns the index at which the
/// kept (verbatim) tail begins: messages `[1..split]` are summarized and
/// `[split..]` are kept, with `messages[0]` (the system prompt) always retained.
///
/// The split is chosen at a clean turn boundary — the first `user` message at or
/// after `len - keep_last_turns` — so a kept `tool` result is never separated
/// from the assistant tool-call message it answers (which OpenAI-compatible APIs
/// reject). Returns `None` when there is nothing safe to compact (too short, or
/// no clean boundary leaves at least one message to summarize).
fn compaction_split(messages: &[Message], keep_last_turns: usize) -> Option<usize> {
    let n = messages.len();
    // Need at least system + 2 messages to have anything worth compacting.
    if n < 3 {
        return None;
    }
    let naive = n.saturating_sub(keep_last_turns).max(1);
    // keep_last_turns = 0 leaves no verbatim tail; preserve no-compaction.
    if naive >= n {
        return None;
    }
    // Prefer the first clean real-user boundary at or after `naive`.
    if let Some(split) = (naive..n)
        .find(|&i| is_real_user(&messages[i]))
        // Need at least one non-system message before the split to summarize.
        .filter(|&i| i >= 2)
    {
        return Some(split);
    }
    // The tail may be entirely assistant/tool messages after the last user
    // turn (e.g. a long tool loop). Fall back to the latest real-user boundary
    // before `naive` rather than giving up on compaction.
    (2..naive).rev().find(|&i| is_real_user(&messages[i]))
}

/// Build the compacted message window: system prompt, a synthetic summary
/// message standing in for `[1..split]`, then the kept tail `[split..]`.
fn apply_compaction(messages: &[Message], split: usize, summary: &str) -> Vec<Message> {
    let mut out = Vec::with_capacity(messages.len() - split + 2);
    out.push(messages[0].clone());
    out.push(Message::user(format!(
        "{}\n{}",
        COMPACTION_SUMMARY_PREFIX, summary
    )));
    out.extend_from_slice(&messages[split..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{ToolCall, ToolCallFunction};
    use crate::session::SessionEntry;

    fn tool_call(id: &str) -> ToolCall {
        ToolCall {
            id: id.to_string(),
            call_type: "function".to_string(),
            function: ToolCallFunction {
                name: "exec_command".to_string(),
                arguments: "{\"command\":\"ls\"}".to_string(),
            },
        }
    }

    fn test_agent(session: Session, session_name: Option<String>) -> AgentSession {
        let resolved = ResolvedModel {
            model: "test-model".into(),
            base_url: "http://127.0.0.1:9/v1/chat/completions".into(),
            api_key: None,
            extra_headers: vec![],
            context_window: None,
        };
        let client = LlmClient::with_headers(
            &resolved.base_url,
            resolved.api_key.as_deref(),
            &resolved.model,
            resolved.extra_headers.clone(),
        );
        AgentSession {
            config: Config::default(),
            soul: Soul {
                content: "test soul".into(),
                source: PathBuf::from("test"),
            },
            memory: MemoryStore::default(),
            kstore: KnowledgeStore::default(),
            skills: SkillsIndex::default(),
            mcp: McpManager::new(),
            messages: vec![Message::system("SYSTEM")],
            resolved,
            client,
            session,
            no_stream: true,
            no_tools: true,
            system_override: Some("SYSTEM".into()),
            tool_cache: ToolResultCache::default(),
            token_usage: TokenUsage::default(),
            last_usage: None,
            api_context_size: None,
            session_name,
            approval_tx: None,
            approval_rx: None,
        }
    }

    /// system + two tool-using turns + a final plain turn (11 messages).
    fn sample_history() -> Vec<Message> {
        vec![
            Message::system("SYSTEM"),                                 // 0
            Message::user("q1"),                                       // 1
            Message::assistant_with_tools(vec![tool_call("a")], None), // 2
            Message::tool_result("a", "result a"),                     // 3
            Message::assistant("answer1"),                             // 4
            Message::user("q2"),                                       // 5
            Message::assistant_with_tools(vec![tool_call("b")], None), // 6
            Message::tool_result("b", "result b"),                     // 7
            Message::assistant("answer2"),                             // 8
            Message::user("q3"),                                       // 9
            Message::assistant("answer3"),                             // 10
        ]
    }

    #[test]
    fn estimate_tokens_sums_content_and_tool_calls() {
        let msgs = vec![
            Message::user("hello world"), // 11 chars → 3 tokens
            Message::assistant_with_tools(vec![tool_call("a")], None),
        ];
        // Non-zero and equals the sum of the parts.
        let total = estimate_messages_tokens(&msgs);
        assert_eq!(
            total,
            estimate_message_tokens(&msgs[0]) + estimate_message_tokens(&msgs[1])
        );
        assert!(estimate_message_tokens(&msgs[1]) > 0); // tool name+args counted
    }

    #[test]
    fn split_picks_clean_user_boundary() {
        let h = sample_history();
        // keep_last_turns=3 → naive=8 (assistant answer2); next user is index 9.
        let split = compaction_split(&h, 3).unwrap();
        assert_eq!(split, 9);
        assert_eq!(h[split].role, "user");
    }

    #[test]
    fn split_never_orphans_a_tool_result() {
        let h = sample_history();
        // keep_last_turns=4 → naive=7 (a tool result). Must skip forward to the
        // user boundary at 9, never leaving a tool message at the tail head.
        let split = compaction_split(&h, 4).unwrap();
        assert_eq!(h[split].role, "user");
        assert_ne!(h[split].role, "tool");
    }

    #[test]
    fn split_returns_none_when_nothing_to_compact() {
        let h = sample_history();
        // Keeping more than the whole history → no compaction.
        assert!(compaction_split(&h, 100).is_none());
        // keep_last_turns=0 → naive past the end → no boundary.
        assert!(compaction_split(&h, 0).is_none());
        // Too short to bother.
        assert!(compaction_split(&[Message::system("s"), Message::user("u")], 1).is_none());
    }

    #[test]
    fn apply_compaction_preserves_system_and_tail() {
        let h = sample_history();
        let split = compaction_split(&h, 3).unwrap();
        let out = apply_compaction(&h, split, "SUMMARY TEXT");

        // system, summary, then the kept tail (q3, answer3).
        assert_eq!(out.len(), 2 + (h.len() - split));
        assert_eq!(out[0].role, "system");
        assert_eq!(out[0].content.as_deref(), Some("SYSTEM"));
        assert!(out[1].content.as_deref().unwrap().contains("SUMMARY TEXT"));
        // Tail starts at a clean user boundary — no orphaned tool result.
        assert_eq!(out[2].role, "user");
        assert_eq!(out[2].content.as_deref(), Some("q3"));
        assert_eq!(out.last().unwrap().content.as_deref(), Some("answer3"));
    }

    #[test]
    fn tool_cache_stores_read_only_results() {
        let mut cache = ToolResultCache::default();
        let args = serde_json::json!({"path": "/tmp/test.txt"});
        cache.insert("read_file", &args, "file contents here");
        assert_eq!(cache.get("read_file", &args), Some("file contents here"));
    }

    #[test]
    fn tool_cache_returns_none_for_miss() {
        let cache = ToolResultCache::default();
        let args = serde_json::json!({"path": "/tmp/other.txt"});
        assert!(cache.get("read_file", &args).is_none());
    }

    #[test]
    fn tool_cache_ignores_mutating_tools() {
        let mut cache = ToolResultCache::default();
        let args = serde_json::json!({"path": "/tmp/test.txt", "content": "new"});
        cache.insert("write_file", &args, "ok");
        // write_file is not cacheable — should return None
        assert!(cache.get("write_file", &args).is_none());
    }

    #[test]
    fn tool_cache_invalidates_on_mutating_tool() {
        let mut cache = ToolResultCache::default();
        let read_args = serde_json::json!({"path": "/tmp/test.txt"});
        cache.insert("read_file", &read_args, "contents");
        assert!(cache.get("read_file", &read_args).is_some());

        // After a mutating tool call, the cache should be cleared
        cache.invalidate();
        assert!(cache.get("read_file", &read_args).is_none());
    }

    #[test]
    fn tool_cache_keys_on_different_args() {
        let mut cache = ToolResultCache::default();
        let args1 = serde_json::json!({"path": "/tmp/a.txt"});
        let args2 = serde_json::json!({"path": "/tmp/b.txt"});
        cache.insert("read_file", &args1, "content A");
        assert_eq!(cache.get("read_file", &args1), Some("content A"));
        assert!(cache.get("read_file", &args2).is_none());
    }

    #[test]
    fn approval_required_mutating_builtins_when_flag_on() {
        for name in [
            "exec_command",
            "write_file",
            "edit_file",
            "memory",
            "knowledge",
        ] {
            assert!(
                is_approval_required(true, name),
                "{} should require approval",
                name
            );
        }
    }

    #[test]
    fn approval_required_mcp_and_unknown_tools_when_flag_on() {
        // MCP tools use the `__` server/tool separator.
        assert!(is_approval_required(true, "github__create_issue"));
        assert!(is_approval_required(true, "images__generate"));
        // Unknown tools (not in the built-in set at all) also require approval.
        assert!(is_approval_required(true, "mystery_tool"));
        assert!(is_approval_required(true, "some_other_thing"));
    }

    #[test]
    fn approval_not_required_for_readonly_tools_when_flag_on() {
        for name in ["read_file", "search_files", "list_directory"] {
            assert!(
                !is_approval_required(true, name),
                "{} must never require approval",
                name
            );
        }
    }

    #[test]
    fn approval_never_required_when_flag_off() {
        for name in [
            "exec_command",
            "write_file",
            "edit_file",
            "memory",
            "knowledge",
            "read_file",
            "search_files",
            "list_directory",
            "github__create_issue",
            "mystery_tool",
        ] {
            assert!(
                !is_approval_required(false, name),
                "{} must pass through when the flag is off",
                name
            );
        }
    }

    #[test]
    fn final_assistant_response_is_recorded_and_pushed_to_history() {
        let dir = tempfile::tempdir().unwrap();
        let mut session =
            crate::session::Session::new_in_dir("test-model", dir.path(), None).unwrap();
        let mut messages = vec![Message::system("SYSTEM"), Message::user("question")];

        record_final_assistant(&mut messages, &mut session, Some("final answer")).unwrap();

        assert_eq!(messages.len(), 3);
        let last = messages.last().unwrap();
        assert_eq!(last.role, "assistant");
        assert_eq!(last.content.as_deref(), Some("final answer"));

        let entries = crate::session::Session::load_from_dir(session.id(), dir.path()).unwrap();
        assert!(
            entries.iter().any(|e| matches!(
                e,
                crate::session::SessionEntry::Assistant { content } if content == "final answer"
            )),
            "final assistant response must also be persisted to the session file"
        );

        // None content must not fabricate an empty assistant message.
        let before = messages.len();
        record_final_assistant(&mut messages, &mut session, None).unwrap();
        assert_eq!(messages.len(), before);
    }

    #[tokio::test]
    async fn wait_for_approval_ignores_stale_decision_ids() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        tx.send(ApprovalDecision {
            approval_id: "old".into(),
            approve: true,
        })
        .unwrap();
        tx.send(ApprovalDecision {
            approval_id: "current".into(),
            approve: false,
        })
        .unwrap();
        let got = wait_for_approval(&mut rx, "current", std::time::Duration::from_secs(1))
            .await
            .unwrap();
        assert!(!got);
    }

    #[tokio::test]
    async fn wait_for_approval_times_out_without_matching_id() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        tx.send(ApprovalDecision {
            approval_id: "old".into(),
            approve: true,
        })
        .unwrap();
        let _keep_tx = tx;
        let err = wait_for_approval(&mut rx, "current", std::time::Duration::from_millis(20))
            .await
            .unwrap_err();
        assert!(err.contains("timed out"), "got: {}", err);
    }

    #[tokio::test]
    async fn wait_for_approval_closed_channel_rejects() {
        let (tx, mut rx) = mpsc::unbounded_channel::<ApprovalDecision>();
        drop(tx);
        let err = wait_for_approval(&mut rx, "id", std::time::Duration::from_secs(1))
            .await
            .unwrap_err();
        assert!(err.contains("rejected"), "got: {}", err);
    }

    #[test]
    fn synthetic_user_messages_are_skipped_for_last_real_user() {
        let summary = format!("{}\nold summary", COMPACTION_SUMMARY_PREFIX);
        let nudge = format!("{}1 turns remaining...", SOFT_LIMIT_NUDGE_PREFIX);
        let messages = vec![
            Message::system("SYSTEM"),
            Message::user("q1"),
            Message::assistant("a1"),
            Message::user(summary),
            Message::assistant("after summary"),
            Message::user("q2"),
            Message::assistant("a2"),
            Message::user(nudge),
        ];
        assert!(is_synthetic_user(&messages[3]));
        assert!(is_synthetic_user(&messages[7]));
        assert!(is_real_user(&messages[1]));
        assert!(is_real_user(&messages[5]));
        assert!(!is_synthetic_user(&messages[2]));
        assert_eq!(last_real_user_index(&messages), Some(5));
        assert_eq!(last_real_user_index(&messages[..4]), Some(1));
        assert_eq!(last_real_user_index(&messages[..2]), Some(1));
        assert_eq!(last_real_user_index(&messages[..1]), None);
    }

    #[test]
    fn undo_truncates_messages_and_persists_session() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = crate::session::Session::new_in_dir("m", dir.path(), None).unwrap();
        session.append(&Message::user("q1")).unwrap();
        session.append(&Message::assistant("a1")).unwrap();
        session.append(&Message::user("q2")).unwrap();
        session.append(&Message::assistant("a2")).unwrap();
        let id = session.id().to_string();
        let mut agent = test_agent(session, None);
        agent.messages = vec![
            Message::system("SYSTEM"),
            Message::user("q1"),
            Message::assistant("a1"),
            Message::user("q2"),
            Message::assistant("a2"),
        ];
        let args = serde_json::json!({"path": "/tmp/test.txt"});
        agent.tool_cache.insert("read_file", &args, "cached");

        assert!(agent.undo().unwrap());
        assert_eq!(agent.messages.len(), 3);
        assert_eq!(agent.messages[2].content.as_deref(), Some("a1"));
        assert!(agent.tool_cache.get("read_file", &args).is_none());
        let entries = crate::session::Session::load_from_dir(&id, dir.path()).unwrap();
        assert_eq!(entries.len(), 3); // meta + q1 + a1
        assert!(
            !entries
                .iter()
                .any(|e| matches!(e, SessionEntry::User { content } if content == "q2"))
        );

        assert!(agent.undo().unwrap());
        assert_eq!(agent.messages.len(), 1);
        let entries = crate::session::Session::load_from_dir(&id, dir.path()).unwrap();
        assert_eq!(entries.len(), 1); // meta only

        assert!(!agent.undo().unwrap());
        assert_eq!(agent.messages.len(), 1);
    }

    #[test]
    fn retry_truncates_after_last_real_user_and_persists() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = crate::session::Session::new_in_dir("m", dir.path(), None).unwrap();
        session.append(&Message::user("q1")).unwrap();
        session.append(&Message::assistant("a1")).unwrap();
        session.append(&Message::user("q2")).unwrap();
        session.append(&Message::assistant("a2")).unwrap();
        let id = session.id().to_string();
        let mut agent = test_agent(session, None);
        agent.messages = vec![
            Message::system("SYSTEM"),
            Message::user("q1"),
            Message::assistant("a1"),
            Message::user(format!("{}\nold summary", COMPACTION_SUMMARY_PREFIX)),
            Message::assistant("a1.5"),
            Message::user("q2"),
            Message::assistant("a2"),
            Message::user(format!("{}1 turns remaining...", SOFT_LIMIT_NUDGE_PREFIX)),
        ];

        assert!(agent.truncate_for_retry().unwrap());
        // Reloaded from persisted history: kept through q2; a2, the synthetic
        // compaction summary (never persisted), and the synthetic nudge are gone.
        assert_eq!(agent.messages.len(), 4);
        assert_eq!(agent.messages[0].role, "system");
        assert_eq!(agent.messages[3].content.as_deref(), Some("q2"));
        assert!(!agent.messages.iter().any(|m| {
            m.content
                .as_deref()
                .is_some_and(|c| c.starts_with(COMPACTION_SUMMARY_PREFIX))
        }));

        let entries = crate::session::Session::load_from_dir(&id, dir.path()).unwrap();
        assert_eq!(entries.len(), 4); // meta + q1 + a1 + q2
        assert!(matches!(entries.last(), Some(SessionEntry::User { content }) if content == "q2"));
        assert!(
            !entries
                .iter()
                .any(|e| matches!(e, SessionEntry::Assistant { content } if content == "a2"))
        );
    }

    #[test]
    fn split_falls_back_to_latest_real_user_before_naive_for_tool_only_tail() {
        let h = vec![
            Message::system("SYSTEM"),                                 // 0
            Message::user("q1"),                                       // 1
            Message::assistant_with_tools(vec![tool_call("a")], None), // 2
            Message::tool_result("a", "result a"),                     // 3
            Message::assistant("answer1"),                             // 4
            Message::user("q2"),                                       // 5
            Message::assistant_with_tools(vec![tool_call("b")], None), // 6
            Message::tool_result("b", "result b"),                     // 7
            Message::assistant("answer2"),                             // 8
            Message::assistant("tail 1"),                              // 9
            Message::assistant("tail 2"),                              // 10
        ];
        // keep_last_turns=3 -> naive=8; no real user at/after 8, so fall back
        // to the latest real user before naive (q2 at index 5).
        let split = compaction_split(&h, 3).unwrap();
        assert_eq!(split, 5);
        assert_eq!(h[split].role, "user");
        assert_eq!(h[split].content.as_deref(), Some("q2"));
    }

    #[test]
    fn split_skips_synthetic_user_boundaries() {
        let h = vec![
            Message::system("SYSTEM"),
            Message::user("q1"),
            Message::assistant("a1"),
            Message::user("q2"),
            Message::assistant("a2"),
            Message::user(format!("{}\nold summary", COMPACTION_SUMMARY_PREFIX)),
            Message::assistant("tail 1"),
            Message::assistant("tail 2"),
        ];
        // naive = 8 - 2 = 6; forward finds no real user, fallback skips the
        // synthetic summary at 5 and picks q2 at 3.
        let split = compaction_split(&h, 2).unwrap();
        assert_eq!(split, 3);
        assert_eq!(h[split].content.as_deref(), Some("q2"));
    }

    #[test]
    fn clear_resets_state_and_preserves_session_name_prefix() {
        let dir = tempfile::tempdir().unwrap();
        let session = crate::session::Session::new_in_dir("m", dir.path(), None).unwrap();
        let mut agent = test_agent(session, Some("cleartest".to_string()));
        agent.messages = vec![
            Message::system("SYSTEM"),
            Message::user("q1"),
            Message::assistant("a1"),
        ];
        let args = serde_json::json!({"path": "/tmp/test.txt"});
        agent.tool_cache.insert("read_file", &args, "cached");
        agent.token_usage = TokenUsage {
            prompt_tokens: 10,
            completion_tokens: 5,
            total_tokens: 15,
        };
        agent.last_usage = Some(TokenUsage {
            prompt_tokens: 10,
            completion_tokens: 5,
            total_tokens: 15,
        });

        agent.clear().unwrap();
        assert_eq!(agent.messages.len(), 1);
        assert_eq!(agent.messages[0].role, "system");
        assert_eq!(agent.messages[0].content.as_deref(), Some("SYSTEM"));
        assert!(agent.tool_cache.get("read_file", &args).is_none());
        assert_eq!(agent.token_usage.total_tokens, 0);
        assert!(agent.last_usage.is_none());
        assert!(
            agent.session.id().starts_with("cleartest_"),
            "id={}",
            agent.session.id()
        );
        let path = agent.session.path().clone();
        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(raw.contains("SYSTEM"));
        // Clean up the session file created in the default sessions directory.
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn switch_model_clears_cached_api_context_size() {
        let dir = tempfile::tempdir().unwrap();
        let session = crate::session::Session::new_in_dir("m", dir.path(), None).unwrap();
        let mut agent = test_agent(session, None);
        agent.api_context_size = Some(128_000);

        agent.switch_model("new-model").unwrap();
        assert!(agent.api_context_size.is_none());
        assert_eq!(agent.resolved.model, "new-model");
    }

    #[test]
    fn switch_model_bare_name_preserves_current_provider() {
        let dir = tempfile::tempdir().unwrap();
        let session = crate::session::Session::new_in_dir("m", dir.path(), None).unwrap();
        let mut agent = test_agent(session, None);
        agent.resolved.base_url = "http://127.0.0.1:11434/v1/chat/completions".into();
        agent.resolved.api_key = Some("local-key".into());
        agent.resolved.extra_headers = vec![("X-Custom".into(), "value".into())];
        agent.resolved.context_window = Some(32_000);

        agent.switch_model("bare-model").unwrap();
        assert_eq!(agent.resolved.model, "bare-model");
        assert_eq!(
            agent.resolved.base_url,
            "http://127.0.0.1:11434/v1/chat/completions"
        );
        assert_eq!(agent.resolved.api_key.as_deref(), Some("local-key"));
        assert_eq!(
            agent.resolved.extra_headers,
            vec![("X-Custom".to_string(), "value".to_string())]
        );
        assert_eq!(agent.resolved.context_window, Some(32_000));
    }

    #[test]
    fn tool_mutates_prompt_only_for_memory_and_knowledge() {
        assert!(tool_mutates_prompt("memory"));
        assert!(tool_mutates_prompt("knowledge"));
        assert!(!tool_mutates_prompt("read_file"));
        assert!(!tool_mutates_prompt("write_file"));
        assert!(!tool_mutates_prompt("exec_command"));
    }

    #[test]
    fn session_name_from_id_recovers_named_prefix() {
        let id = format!("enchanter_tui_{}", uuid::Uuid::new_v4());
        assert_eq!(session_name_from_id(&id).as_deref(), Some("enchanter_tui"));
        let bare = uuid::Uuid::new_v4().to_string();
        assert_eq!(session_name_from_id(&bare), None);
    }

    #[test]
    fn refresh_system_prompt_updates_prompt_with_new_memory() {
        let dir = tempfile::tempdir().unwrap();
        let session = crate::session::Session::new_in_dir("m", dir.path(), None).unwrap();
        let mut agent = test_agent(session, None);
        agent.system_override = None;
        agent.memory.memory_entries.push("remember the milk".into());

        agent.refresh_system_prompt();

        let prompt = agent.messages[0].content.as_deref().unwrap();
        assert_ne!(prompt, "SYSTEM");
        assert!(prompt.contains("remember the milk"), "prompt={prompt}");
    }

    #[test]
    fn refresh_system_prompt_respects_system_override() {
        let dir = tempfile::tempdir().unwrap();
        let session = crate::session::Session::new_in_dir("m", dir.path(), None).unwrap();
        let mut agent = test_agent(session, None);
        assert_eq!(agent.system_override.as_deref(), Some("SYSTEM"));
        agent.memory.memory_entries.push("remember the milk".into());

        agent.refresh_system_prompt();

        assert_eq!(agent.messages[0].content.as_deref(), Some("SYSTEM"));
    }

    #[test]
    fn nudge_and_compaction_summary_prefixes_are_recognized() {
        let nudge = format!(
            "{}{} turns remaining before the hard limit.",
            SOFT_LIMIT_NUDGE_PREFIX, 3
        );
        assert!(is_synthetic_user(&Message::user(&nudge)));
        let summary = format!("{}\nsummary", COMPACTION_SUMMARY_PREFIX);
        assert!(is_synthetic_user(&Message::user(&summary)));
        assert!(is_synthetic_user(&Message::user(format!(
            "{}\nthis is a real-looking summary",
            "[Summary of earlier conversation, condensed to save context]"
        ))));
    }

    #[test]
    fn api_context_size_accessors_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let session = crate::session::Session::new_in_dir("m", dir.path(), None).unwrap();
        let mut agent = test_agent(session, None);
        assert_eq!(agent.api_context_size(), None);
        agent.set_api_context_size(Some(64_000));
        assert_eq!(agent.api_context_size(), Some(64_000));
        agent.set_api_context_size(None);
        assert_eq!(agent.api_context_size(), None);
    }

    #[test]
    fn undo_and_retry_after_compaction_match_persisted_history() {
        let dir = tempfile::tempdir().unwrap();
        let persisted = [
            Message::user("q1"),
            Message::assistant("a1"),
            Message::user("q2"),
            Message::assistant("a2"),
            Message::user("q3"),
            Message::assistant("a3"),
        ];
        let full = {
            let mut msgs = vec![Message::system("SYSTEM")];
            msgs.extend(persisted.iter().cloned());
            msgs
        };
        let split = compaction_split(&full, 2).unwrap();
        assert_eq!(full[split].content.as_deref(), Some("q3"));
        let compacted = apply_compaction(&full, split, "SUMMARY");

        let to_values = |msgs: &[Message]| -> Vec<serde_json::Value> {
            msgs.iter()
                .map(|m| serde_json::to_value(m).unwrap())
                .collect()
        };

        // Undo after compaction: the summary and q3/a3 are gone, and the live
        // window matches the persisted session exactly.
        let mut session = crate::session::Session::new_in_dir("m", dir.path(), None).unwrap();
        for msg in &persisted {
            session.append(msg).unwrap();
        }
        let id = session.id().to_string();
        let mut agent = test_agent(session, None);
        agent.messages = compacted.clone();

        assert!(agent.undo().unwrap());
        let entries = crate::session::Session::load_from_dir(&id, dir.path()).unwrap();
        let expected = crate::session::Session::entries_to_messages(&entries);
        assert_eq!(agent.messages[0].role, "system");
        assert_eq!(agent.messages[0].content.as_deref(), Some("SYSTEM"));
        assert_eq!(to_values(&agent.messages[1..]), to_values(&expected));
        assert_eq!(
            agent.messages.last().unwrap().content.as_deref(),
            Some("a2")
        );
        assert!(!agent.messages.iter().any(|m| {
            m.content
                .as_deref()
                .is_some_and(|c| c.starts_with(COMPACTION_SUMMARY_PREFIX))
        }));

        // Retry after compaction: keeps the last real user (q3), drops a3, and
        // matches persisted history (without the synthetic summary).
        let mut session2 = crate::session::Session::new_in_dir("m", dir.path(), None).unwrap();
        for msg in &persisted {
            session2.append(msg).unwrap();
        }
        let id2 = session2.id().to_string();
        let mut agent2 = test_agent(session2, None);
        agent2.messages = compacted;

        assert!(agent2.truncate_for_retry().unwrap());
        let entries2 = crate::session::Session::load_from_dir(&id2, dir.path()).unwrap();
        let expected2 = crate::session::Session::entries_to_messages(&entries2);
        assert_eq!(agent2.messages[0].role, "system");
        assert_eq!(to_values(&agent2.messages[1..]), to_values(&expected2));
        assert_eq!(
            agent2.messages.last().unwrap().content.as_deref(),
            Some("q3")
        );
        assert!(!agent2.messages.iter().any(|m| {
            m.content
                .as_deref()
                .is_some_and(|c| c.starts_with(COMPACTION_SUMMARY_PREFIX))
        }));
    }

    #[test]
    fn retry_with_approval_recover_returns_agent_on_spawn_failure() {
        let dir = tempfile::tempdir().unwrap();
        let session = crate::session::Session::new_in_dir("m", dir.path(), None).unwrap();
        let id = session.id().to_string();
        let path = session.path().clone();
        let mut agent = test_agent(session, None);
        agent.messages = vec![Message::system("SYSTEM"), Message::user("q1")];
        std::fs::remove_file(&path).unwrap();

        let (tx, rx) = mpsc::unbounded_channel();
        let failure = match agent.retry_events_spawned_with_approval_recover(Some(tx), Some(rx)) {
            Ok(_) => panic!("expected spawn failure after session file removal"),
            Err(failure) => failure,
        };
        let (returned, err) = *failure;
        assert_eq!(returned.session.id(), id);
        assert!(
            err.to_string().contains("reading session file"),
            "err={}",
            err
        );
    }
}
