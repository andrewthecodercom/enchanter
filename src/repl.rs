//! Line-oriented REPL — simple stdin/stdout, no alternate screen buffer.
//!
//! Prints output line-by-line, reads input via stdin. No raw mode, no
//! alternate screen, no crossterm event polling. Streaming events from
//! the agent are printed as they arrive.
//!
//! A status bar line is printed above each prompt using reverse-video
//! styling. It shows context token usage, model, and session ID.

use std::io::{self, Write};

use anyhow::{Context, Result};
use tokio::sync::mpsc::UnboundedReceiver;

use crate::agent::{AgentSession, SessionOptions};
use crate::config::{Config, ResolvedModel};
use crate::kstore::KnowledgeStore;
use crate::memory::MemoryStore;
use crate::protocol::{ApprovalDecision, Event};
use crate::skills::SkillsIndex;
use crate::soul::Soul;
use crate::status_bar;

/// Per-event wait timeout for streaming replies.
const STREAM_EVENT_TIMEOUT_SECS: u64 = 300;

/// Action from parsing user input.
enum Action {
    Send(String),
    Retry,
    Quit,
}

/// Input for a spawned agent turn.
enum TurnInput<'a> {
    Send(&'a str),
    Retry,
}

/// Result of draining streaming events from an agent turn.
#[derive(Debug, PartialEq, Eq)]
enum StreamOutcome {
    Done,
    Closed,
    AgentError(String),
    Timeout,
}

/// Return the first 8 characters of a session ID (UTF-8 safe).
pub(crate) fn short_session_id(id: &str) -> String {
    id.chars().take(8).collect()
}

/// Percentage of a context budget used, guarded against a zero budget and
/// computed as u64 (matching status_bar::render_bar so overflow is reported
/// rather than saturating).
fn context_percentage(tokens: u64, budget: u64) -> u64 {
    if budget == 0 {
        0
    } else {
        ((tokens as f64 / budget as f64) * 100.0).round() as u64
    }
}

/// Snapshot of the agent's construction inputs used to reopen the same session
/// from disk after a background turn is aborted or fails.
struct RecoveryContext {
    session_id: String,
    config: Config,
    soul: Soul,
    memory: MemoryStore,
    kstore: KnowledgeStore,
    skills: SkillsIndex,
    resolved: ResolvedModel,
    options: SessionOptions,
}

impl RecoveryContext {
    fn capture(agent: &AgentSession) -> Self {
        Self {
            session_id: agent.session.id().to_string(),
            config: agent.config.clone(),
            soul: agent.soul.clone(),
            memory: agent.memory.clone(),
            kstore: agent.kstore.clone(),
            skills: agent.skills.clone(),
            resolved: agent.resolved.clone(),
            options: SessionOptions {
                no_stream: agent.no_stream,
                no_tools: agent.no_tools,
                system_override: agent.system_override.clone(),
                session_name: None,
            },
        }
    }

    async fn resume(self) -> Result<AgentSession> {
        let mut agent = AgentSession::resume(
            self.config,
            self.soul,
            self.memory,
            self.kstore,
            self.skills,
            self.resolved,
            self.options,
            &self.session_id,
        )
        .with_context(|| format!("resuming session '{}'", self.session_id))?;
        if let Err(e) = agent.manage_memory().await {
            eprintln!("memory management: {}", e);
        }
        agent.start_mcp().await;
        Ok(agent)
    }
}

/// Run the interactive REPL. Returns the agent session so the caller can
/// do exit summaries, MCP shutdown, etc.
pub async fn run_repl(agent: AgentSession) -> Result<AgentSession> {
    let info = agent.info();
    let short_url = info
        .base_url
        .trim_end_matches('/')
        .replace("https://api.openai.com/v1", "openai")
        .replace("http://localhost:11434/v1", "ollama")
        .replace("http://127.0.0.1:11434/v1", "ollama")
        .replace("https://openrouter.ai/api/v1", "openrouter")
        .replace("https://api.groq.com/openai/v1", "groq");

    let session_id = info.session_id.clone();

    println!();
    println!(
        "⟡ Enchanter v{}  session={}",
        env!("CARGO_PKG_VERSION"),
        short_session_id(&session_id)
    );
    println!(
        "  model={} | provider={} | tools={} | /help for commands",
        info.model, short_url, info.tool_count
    );
    println!();

    // Agent is stored in Option — None while a spawned task has it
    let mut agent: Option<AgentSession> = Some(agent);

    loop {
        // Print status bar line above the prompt
        let Some(current) = agent.as_ref() else {
            return Err(anyhow::anyhow!("internal error: agent session unavailable"));
        };
        draw_status_bar(current);

        // Print prompt
        print!("⟩ ");
        io::stdout().flush()?;

        // Read input
        let mut input = String::new();
        if io::stdin().read_line(&mut input).unwrap_or(0) == 0 {
            // EOF (Ctrl+D)
            println!();
            break;
        }
        let input = input.trim();

        if input.is_empty() {
            // Empty line — loop will redraw bar above next prompt
            continue;
        }

        // Parse slash commands (only ones that don't need ownership)
        let action = if input.starts_with('/') {
            match input {
                "/exit" | "/quit" | "/bye" => Action::Quit,
                "/retry" => Action::Retry,
                _ => {
                    // Slash commands that operate on &mut AgentSession
                    let Some(a) = agent.as_mut() else {
                        return Err(anyhow::anyhow!("internal error: agent session unavailable"));
                    };
                    handle_slash_command(input, a);
                    continue;
                }
            }
        } else {
            Action::Send(input.to_string())
        };

        match action {
            Action::Quit => {
                break;
            }
            Action::Retry => {
                let (returned, error) = execute_turn(agent.take(), TurnInput::Retry).await?;
                agent = Some(returned);
                if let Some(error) = error {
                    eprintln!("✗ {}", error);
                }
            }
            Action::Send(msg) => {
                let taken = agent.take();
                let (returned, error) = execute_turn(taken, TurnInput::Send(&msg)).await?;
                agent = Some(returned);
                if let Some(error) = error {
                    eprintln!("✗ {}", error);
                }
            }
        }
    }

    // Recover agent from Option
    let agent =
        agent.ok_or_else(|| anyhow::anyhow!("agent was not recovered from spawned task"))?;
    Ok(agent)
}

/// Run one spawned turn to completion and recover the agent.
///
/// Returns `(agent, error)` so a spawn failure, timeout, or task failure still
/// hands an agent back to the REPL (reopened from disk when the live agent was
/// lost) and lets the caller print the error and keep going. Only an
/// unrecoverable resume failure returns `Err`.
async fn execute_turn(
    agent: Option<AgentSession>,
    input: TurnInput<'_>,
) -> Result<(AgentSession, Option<String>)> {
    let Some(agent_session) = agent else {
        return Err(anyhow::anyhow!("agent session unavailable"));
    };
    let recovery = RecoveryContext::capture(&agent_session);
    let (approval_tx, approval_rx) = tokio::sync::mpsc::unbounded_channel::<ApprovalDecision>();
    let spawned = match input {
        TurnInput::Send(msg) => agent_session.chat_events_spawned_with_approval_recover(
            msg,
            Some(approval_tx.clone()),
            Some(approval_rx),
        ),
        TurnInput::Retry => agent_session.retry_events_spawned_with_approval_recover(
            Some(approval_tx.clone()),
            Some(approval_rx),
        ),
    };
    let (handle, mut rx) = match spawned {
        Ok(pair) => pair,
        Err(failure) => {
            let (returned, e) = *failure;
            return Ok((returned, Some(format!("failed to start agent turn: {}", e))));
        }
    };

    let outcome = stream_events(&mut rx, approval_tx).await;
    match outcome {
        StreamOutcome::Timeout => {
            // Stop the background turn and wait for it to finish before
            // reopening the session from disk so the REPL keeps its context.
            handle.abort();
            let _ = handle.await;
            let recovered = recovery.resume().await?;
            return Ok((
                recovered,
                Some(format!(
                    "agent response timed out after {}s",
                    STREAM_EVENT_TIMEOUT_SECS
                )),
            ));
        }
        StreamOutcome::AgentError(message) => {
            eprintln!("✗ {}", message);
        }
        StreamOutcome::Done | StreamOutcome::Closed => {}
    }

    match handle.await {
        Ok(Ok(returned)) => Ok((returned, None)),
        Ok(Err(e)) => {
            let message = format!("agent error: {}", e);
            match recovery.resume().await {
                Ok(returned) => Ok((returned, Some(message))),
                Err(recovery_err) => Err(anyhow::anyhow!(
                    "{}; failed to recover session: {}",
                    message,
                    recovery_err
                )),
            }
        }
        Err(e) => {
            let message = format!("agent task join error: {}", e);
            match recovery.resume().await {
                Ok(returned) => Ok((returned, Some(message))),
                Err(recovery_err) => Err(anyhow::anyhow!(
                    "{}; failed to recover session: {}",
                    message,
                    recovery_err
                )),
            }
        }
    }
}

/// Print the status bar line above the prompt.
fn draw_status_bar(agent: &AgentSession) {
    let tokens = agent.estimated_context_tokens();
    let model = &agent.resolved.model;
    let budget = agent.context_budget();
    let session_id = agent.session.id().to_string();
    status_bar::print_bar(model, tokens, budget, &session_id);
}

/// Drain and print streaming events from the agent.
///
/// `approval_tx` is the tool-approval channel the agent waits on; it is passed
/// through so `Event::ToolApprovalRequired` can prompt the user right here.
/// When approval is disabled the agent never emits those events and the
/// channel just goes unused.
async fn stream_events(
    rx: &mut UnboundedReceiver<Event>,
    approval_tx: tokio::sync::mpsc::UnboundedSender<ApprovalDecision>,
) -> StreamOutcome {
    loop {
        match tokio::time::timeout(
            std::time::Duration::from_secs(STREAM_EVENT_TIMEOUT_SECS),
            rx.recv(),
        )
        .await
        {
            Ok(Some(event)) => match event {
                Event::Content { text } => {
                    print!("{}", text);
                    io::stdout().flush().ok();
                }
                Event::ToolCall {
                    name,
                    id: _,
                    arguments: _,
                } => {
                    println!();
                    println!("  ⟩ {}", name);
                }
                Event::ToolApprovalRequired {
                    approval_id,
                    name,
                    arguments,
                    ..
                } => {
                    prompt_approval(approval_tx.clone(), &approval_id, &name, &arguments).await;
                }
                Event::ToolResult { id: _, content } => {
                    for line in content.lines().take(5) {
                        println!("│ {}", line);
                    }
                    let total_lines = content.lines().count();
                    if total_lines > 5 {
                        println!("│ ... ({} more lines)", total_lines - 5);
                    }
                }
                Event::Compacted {
                    removed_messages,
                    budget_tokens,
                } => {
                    println!(
                        "── compacted {} messages (~{} tokens) ──",
                        removed_messages, budget_tokens
                    );
                }
                Event::Done => {
                    println!();
                    println!();
                    return StreamOutcome::Done;
                }
                Event::Error { message } => {
                    println!();
                    return StreamOutcome::AgentError(message);
                }
                _ => {}
            },
            Ok(None) => {
                // Channel closed
                println!();
                return StreamOutcome::Closed;
            }
            Err(_) => {
                // No event within the timeout: the caller aborts the task.
                println!();
                return StreamOutcome::Timeout;
            }
        }
    }
}

/// Ask the user to approve a dangerous tool call, then send the decision back
/// on `approval_tx`. Prints the tool name and its (pretty-printed, truncated)
/// arguments, then loops until the user answers `y`/`Y` (approve) or anything
/// else (reject). If the channel is gone the decision defaults to reject.
async fn prompt_approval(
    approval_tx: tokio::sync::mpsc::UnboundedSender<ApprovalDecision>,
    approval_id: &str,
    name: &str,
    arguments: &str,
) {
    println!();
    println!("── approval required ──");
    println!("  tool: {}", name);
    let args_str = match serde_json::from_str::<serde_json::Value>(arguments) {
        Ok(v) => serde_json::to_string_pretty(&v).unwrap_or_else(|_| arguments.to_string()),
        Err(_) => arguments.to_string(),
    };
    let mut shown = args_str;
    if shown.chars().count() > 500 {
        shown = shown.chars().take(500).collect();
        shown.push_str(" …(truncated)");
    }
    println!("  {}", shown);
    loop {
        print!("  Approve? [y/N] ");
        io::stdout().flush().ok();
        let mut line = String::new();
        if io::stdin().read_line(&mut line).unwrap_or(0) == 0 {
            // EOF — reject so the agent doesn't hang forever.
            let _ = approval_tx.send(ApprovalDecision {
                approval_id: approval_id.to_string(),
                approve: false,
            });
            return;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.eq_ignore_ascii_case("y") || trimmed.eq_ignore_ascii_case("yes") {
            let _ = approval_tx.send(ApprovalDecision {
                approval_id: approval_id.to_string(),
                approve: true,
            });
            return;
        }
        println!("  Rejected.");
        let _ = approval_tx.send(ApprovalDecision {
            approval_id: approval_id.to_string(),
            approve: false,
        });
        return;
    }
}

// ── Slash commands ──

fn handle_slash_command(cmd: &str, agent: &mut AgentSession) {
    match cmd {
        "/help" => {
            println!("── commands ──");
            println!("  /help        Show this help");
            println!("  /exit        Quit enchanter");
            println!("  /clear       Clear conversation");
            println!("  /model NAME  Switch provider/model");
            println!("  /retry       Retry last exchange");
            println!("  /undo        Undo last exchange");
            println!("  /ctx         Show context token usage");
            println!("  /cost        Show total tokens and estimated cost");
            println!("  /config      Show current config");
            println!("  /memory      Show memory");
            println!("  /soul        Show soul file");
            println!("  /skills      Show skills");
            println!("  /tools       Show available tools");
            println!("  /sessions    List sessions");
            println!("  /log         Show recent activity");
            println!();
            println!("  Tip: use --resume <session_id> at startup to continue a previous session");
        }
        "/clear" => {
            if let Err(e) = agent.clear() {
                eprintln!("✗ {}", e);
            } else {
                println!("── conversation cleared ──");
            }
        }
        "/config" => {
            let info = agent.info();
            let tokens = agent.estimated_context_tokens();
            println!("  model:    {}", info.model);
            println!("  base_url: {}", info.base_url);
            println!(
                "  api_key:  {}",
                if info.api_key_set { "set" } else { "none" }
            );
            println!(
                "  max:      {} (soft: {})",
                info.max_turns
                    .map_or("unlimited".to_string(), |n| n.to_string()),
                info.soft_limit.map_or("n/a".to_string(), |n| n.to_string())
            );
            let budget = agent.context_budget();
            if let Some(b) = budget {
                let pct = context_percentage(tokens, b);
                println!(
                    "  context:  ~{} / {} ({}%)",
                    status_bar::fmt_tokens(tokens),
                    status_bar::fmt_tokens(b),
                    pct
                );
            } else {
                println!("  context:  ~{} tokens", status_bar::fmt_tokens(tokens));
            }
        }
        "/memory" => {
            print!("{}", agent.memory.format_for_display());
        }
        "/soul" => {
            println!("{}", agent.soul.content);
        }
        "/skills" => {
            println!("{}", agent.skills.format_index_for_prompt());
        }
        "/tools" => {
            let tools = agent.tools_payload();
            let count = tools
                .as_ref()
                .and_then(|v| v.as_array())
                .map(|a| a.len())
                .unwrap_or(0);
            println!("── {} tools ──", count);
            if let Some(arr) = tools.as_ref().and_then(|v| v.as_array()) {
                for t in arr.iter().take(30) {
                    let name = t
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|n| n.as_str())
                        .unwrap_or("?");
                    println!("  {}", name);
                }
                if arr.len() > 30 {
                    println!("  ... ({} more)", arr.len() - 30);
                }
            }
        }
        "/ctx" | "/context" => {
            let tokens = agent.estimated_context_tokens();
            let budget = agent.context_budget();
            if let Some(b) = budget {
                let pct = context_percentage(tokens, b);
                println!(
                    "── context: ~{} / {} tokens ({}%) ──",
                    status_bar::fmt_tokens(tokens),
                    status_bar::fmt_tokens(b),
                    pct
                );
            } else {
                println!(
                    "── context: ~{} tokens (budget unknown for {}) ──",
                    status_bar::fmt_tokens(tokens),
                    agent.resolved.model
                );
            }
            match agent.budget_with_source() {
                Some((_, crate::model_info::ContextSource::Config)) => {
                    println!("── budget source: config.yaml (context_window) ──");
                }
                Some((_, crate::model_info::ContextSource::ApiQuery)) => {
                    println!("── budget source: provider /models query ──");
                }
                Some((_, crate::model_info::ContextSource::BuiltinTable)) => {
                    println!("── budget source: built-in table (may be stale) ──");
                }
                None => {}
            }
            let u = agent.token_usage();
            if u.total_tokens > 0 {
                println!(
                    "── session: {} in / {} out / {} total (provider-reported) ──",
                    status_bar::fmt_tokens(u.prompt_tokens),
                    status_bar::fmt_tokens(u.completion_tokens),
                    status_bar::fmt_tokens(u.total_tokens)
                );
            }
        }
        "/undo" => match agent.undo() {
            Ok(true) => println!("── undid last exchange ──"),
            Ok(false) => eprintln!("✗ nothing to undo"),
            Err(e) => eprintln!("✗ {}", e),
        },
        "/cost" => {
            let model = &agent.resolved.model;
            let u = agent.token_usage();
            println!("── session cost ──");
            println!(
                "  tokens:  {} in / {} out / {} total",
                status_bar::fmt_tokens(u.prompt_tokens),
                status_bar::fmt_tokens(u.completion_tokens),
                status_bar::fmt_tokens(u.total_tokens)
            );
            match status_bar::estimate_cost(model, u.prompt_tokens, u.completion_tokens) {
                Some(cost) => {
                    println!("  model:   {}", model);
                    println!("  cost:    ${:.6} (estimated)", cost);
                }
                None => {
                    println!("  model:   {}", model);
                    println!("  cost:    unknown (no price data for this model)");
                }
            }
        }
        "/log" => {
            let log_path = crate::home::enchanter_home().join("logs/activity.jsonl");
            if !log_path.exists() {
                println!("no activity log at {}", log_path.display());
            } else {
                match std::fs::read_to_string(&log_path) {
                    Ok(contents) => {
                        let lines: Vec<&str> = contents.lines().rev().take(15).collect();
                        let reversed: Vec<&str> = lines.into_iter().rev().collect();
                        println!("── recent activity ──");
                        for line in &reversed {
                            if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                                let ts = v.get("ts").and_then(|t| t.as_str()).unwrap_or("?");
                                let evt = v.get("type").and_then(|t| t.as_str()).unwrap_or("?");
                                println!("  {} {}", ts, evt);
                            }
                        }
                    }
                    Err(e) => eprintln!("✗ cannot read log: {}", e),
                }
            }
        }
        "/sessions" => match crate::session::Session::list_all() {
            Ok(sessions) => {
                if sessions.is_empty() {
                    println!("no sessions found");
                } else {
                    println!("── sessions ──");
                    for s in &sessions {
                        println!("  {}  {} msgs", s.id, s.message_count);
                    }
                }
            }
            Err(e) => eprintln!("✗ {}", e),
        },
        _ => {
            if let Some(new_name) = cmd.strip_prefix("/model ") {
                let new_name = new_name.trim();
                if new_name.is_empty() {
                    println!("usage: /model <name>");
                } else {
                    match agent.switch_model(new_name) {
                        Ok(label) => println!("✓ switched to {}", label),
                        Err(e) => eprintln!("✗ {}", e),
                    }
                }
            } else {
                eprintln!("✗ unknown command: {}", cmd);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_session_id_truncates_to_eight_chars() {
        assert_eq!(short_session_id("abcdefghijkl"), "abcdefgh");
        assert_eq!(short_session_id("abc"), "abc");
        assert_eq!(short_session_id(""), "");
    }

    #[test]
    fn short_session_id_is_utf8_safe() {
        // 9 multibyte characters: byte slicing would panic or split chars.
        let id = "ééééééééé";
        let short = short_session_id(id);
        assert_eq!(short.chars().count(), 8);
        assert_eq!(short, "éééééééé");
        assert!(id.starts_with(&short));
    }

    #[test]
    fn context_percentage_guards_zero_budget_and_uses_u64() {
        assert_eq!(context_percentage(0, 0), 0);
        assert_eq!(context_percentage(100, 0), 0);
        assert_eq!(context_percentage(50, 200), 25);
        assert_eq!(context_percentage(2_560_000, 1_000_000), 256);
    }
}
