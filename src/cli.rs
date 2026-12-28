//! CLI definition and REPL loop.
//!
//! The REPL interaction pattern (persistent loop with slash commands) borrows from
//! hermes-agent's conversation_loop (hermes-agent/agent/conversation_loop.py) and
//! Claude Code's REPL UX (claude-code/src/main.tsx). Slash commands /clear, /help,
//! /model, /retry, /undo follow the convention established by hermes-agent
//! (hermes-agent/cli.py slash command handling).
//!
//! Session summarization on exit (calling the LLM with a truncated conversation,
//! timeout with fallback) is adapted from hermes-agent's background_review
//! pattern (hermes-agent/agent/background_review.py).
//!
//! The /model provider-switching pattern (named provider presets with
//! inheritance from defaults) is informed by hermes-agent's config.yaml
//! provider resolution (hermes-agent/hermes_cli/config.py).
//!
//! Daemon mode support: enchanter can connect to a background daemon process
//! that keeps MCP servers warm, avoiding cold-start latency. The daemon
//! listens on a Unix socket and the CLI relays requests to it.

#[cfg(unix)]
use anyhow::Context;
use anyhow::Result;
use clap::{Parser, Subcommand};
use colored::Colorize;

use crate::activity_log::{self, ActivityEvent};
use crate::agent::{AgentSession, SessionInfo, SessionOptions};
use crate::config::{Config, ResolvedModel};
use crate::recorder::Recorder;
use crate::session::Session;
use crate::summary;

/// Format bytes in human-readable form.
fn format_bytes(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{}B", bytes)
    } else if bytes < 1024 * 1024 {
        format!("{}KB", bytes / 1024)
    } else {
        format!("{}MB", bytes / (1024 * 1024))
    }
}

#[derive(Parser, Debug)]
#[command(name = "enchanter", version, about = "A focused AI agent harness")]
pub struct Args {
    #[arg(short, long)]
    pub model: Option<String>,

    #[arg(short, long)]
    pub system: Option<String>,

    #[arg(short, long)]
    pub prompt: Option<String>,

    #[arg(long)]
    pub no_stream: bool,

    #[arg(long)]
    pub no_tools: bool,

    /// Resume a previous session by ID. Loads the conversation history from
    /// the session JSONL file and continues from where it left off.
    /// Use /sessions to list available session IDs.
    #[arg(long)]
    pub resume: Option<String>,

    /// Run inline without connecting to the daemon (bypass daemon auto-start).
    #[cfg(unix)]
    #[arg(long)]
    pub no_daemon: bool,

    /// Idle timeout in minutes for the daemon (default: 10).
    #[cfg(unix)]
    #[arg(long)]
    pub idle_timeout: Option<u64>,

    /// Record the full session to a JSONL file (REQ-REC-001).
    #[arg(long)]
    pub record: Option<String>,

    /// Internal: run the daemon in the foreground (passed to the spawned
    /// daemon child via argv so we never mutate the environment after fork).
    #[cfg_attr(not(unix), allow(dead_code))]
    #[arg(long, hide = true)]
    pub daemon_foreground: bool,

    /// Internal: inherited daemon spawn-lock FD passed by the spawning CLI so
    /// the daemon can mark it close-on-exec before starting child processes.
    #[cfg_attr(not(unix), allow(dead_code))]
    #[arg(long, hide = true)]
    pub daemon_lock_fd: Option<i32>,

    #[command(subcommand)]
    pub command: Option<Commands>,
}

/// Decide whether the CLI should route the invocation through the daemon.
///
/// Only one-shot `-p` prompts use the daemon. Bare `enchanter` (REPL) and
/// `--resume`/`--record` sessions must run inline even if a daemon is up.
#[cfg(unix)]
fn should_try_daemon(args: &Args) -> bool {
    args.prompt.is_some()
        && args.resume.is_none()
        && args.record.is_none()
        && !args.no_daemon
        && !args.no_stream
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Initialize a project overlay (.enchanter/) in the current directory
    Init,
    Soul,
    Memory,
    Skills,
    /// Show resolved configuration, or edit/set it
    Config {
        /// Open the interactive editor (prefilled with current values)
        #[arg(short, long)]
        edit: bool,
        /// Set a config value: KEY=VALUE. Supports model, base_url, api_key,
        /// and dotted providers.<name>.<field>. Repeatable. Empty VALUE removes.
        #[arg(long = "set", value_name = "KEY=VALUE", action = clap::ArgAction::Append)]
        set: Vec<String>,
    },
    /// Show or budget the assembled system prompt
    Prompt {
        /// Show a token/character budget breakdown of the system prompt
        #[arg(long)]
        budget: bool,
    },
    /// Replay a recorded session from a JSONL file (viewer only)
    Replay {
        /// Path to the JSONL recording file
        file: String,
    },
    /// List or show session history
    Sessions {
        /// Show a specific session by ID
        id: Option<String>,
    },
    /// Start the web chat UI (HTTP + SSE). Supports optional bearer-token auth
    /// (non-loopback binds require a token); validates Host/Origin headers;
    /// streaming endpoints also accept `?token=` for clients that cannot set
    /// headers.
    Serve {
        /// Port to bind
        #[arg(long, default_value_t = 3005)]
        port: u16,
        /// Address to bind. Defaults to loopback; non-loopback hosts require
        /// --token (or web.auth_token).
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Optional shared secret required by the web UI (Authorization: Bearer;
        /// streaming endpoints also accept `?token=`). Required for non-loopback
        /// binds. Default: disabled (loopback only).
        #[arg(long, default_value = "")]
        token: String,
        /// Do not attempt to open a browser
        #[arg(long)]
        no_browser: bool,
    },
    /// Daemon management: start, stop, or check status.
    #[cfg(unix)]
    Daemon {
        #[command(subcommand)]
        action: DaemonAction,
    },
}

#[derive(Subcommand, Debug)]
#[cfg(unix)]
pub enum DaemonAction {
    /// Start the daemon in the background.
    Start,
    /// Stop the running daemon.
    Stop,
    /// Show daemon status (model, MCP servers, uptime).
    Status,
}

pub async fn run(args: Args) -> Result<()> {
    let fresh = crate::home::init_home()?;

    // First-run / not-configured setup wizard — interactive REPL/bare runs
    // only. When a subcommand or -p prompt is given, skip entirely so
    // non-interactive usage never blocks (or prompts) on piped stdin.
    let interactive_run = args.command.is_none() && args.prompt.is_none();
    if interactive_run {
        if fresh {
            if !crate::wizard::run_wizard()? {
                // User aborted the wizard: still show where the files live.
                print_init_guidance();
            } else {
                crate::wizard::print_guidance(true);
            }
        } else {
            let config = crate::overlay::load_config(None)?;
            if !crate::wizard::is_configured(&config) && crate::wizard::stdin_is_tty() {
                print!(
                    "{} No model configured. Run setup wizard? [Y/n] ",
                    "Note:".yellow()
                );
                use std::io::Write;
                let _ = std::io::stdout().flush();
                let mut line = String::new();
                let _ = std::io::stdin().read_line(&mut line);
                let answer = line.trim().to_string();
                if answer.is_empty() || matches!(answer.as_str(), "y" | "Y" | "yes" | "YES") {
                    crate::wizard::run_config_edit()?;
                } else {
                    println!(
                        "  {} Use `enchanter config --edit` to configure.",
                        "↳".dimmed()
                    );
                }
            }
        }
    } else if fresh {
        // Non-interactive first run (subcommand or -p): the scaffold was
        // created, but the wizard can't run — point at the files.
        print_init_guidance();
    }

    // Handle daemon management commands first (Unix only)
    #[cfg(unix)]
    if let Some(Commands::Daemon { action }) = &args.command {
        return handle_daemon_command(action, &args).await;
    }

    // Discover project overlay (.enchanter/ in CWD or parents)
    let overlay = std::env::current_dir()
        .ok()
        .as_ref()
        .and_then(|cwd| crate::overlay::discover_overlay(cwd))
        .map(|path| crate::overlay::analyze_overlay(&path));

    let config = crate::overlay::load_config(overlay.as_ref())?;
    let soul = crate::overlay::load_soul(overlay.as_ref(), &config)?;
    let memory = crate::overlay::load_memories(overlay.as_ref(), &config)?;
    let kstore = crate::overlay::load_knowledge(overlay.as_ref(), &config)?;
    let skills = crate::overlay::discover_skills(overlay.as_ref(), &config)?;

    if let Some(cmd) = &args.command {
        return handle_command(cmd, &config, &soul, &memory, &kstore, &skills).await;
    }

    // Try daemon mode first for one-shot prompts only — Unix only.
    #[cfg(unix)]
    if should_try_daemon(&args) {
        let ready = if crate::daemon::is_running().await {
            true
        } else {
            // Single prompt mode: try auto-starting daemon
            eprintln!("{} Daemon not running, starting it...", "⟡".dimmed());
            let idle = args.idle_timeout;
            let spawned = tokio::task::spawn_blocking(move || crate::daemon::spawn_daemon(idle))
                .await
                .context("waiting for daemon spawn task")
                .and_then(|res| res);
            match spawned {
                Ok(pid) => {
                    eprintln!("{} Daemon started (PID {})", "✓".green(), pid);
                    match crate::daemon::wait_for_socket(60).await {
                        Ok(()) => true,
                        Err(e) => {
                            eprintln!(
                                "{} Daemon did not become ready ({}), falling back to inline mode",
                                "Warning:".yellow(),
                                e
                            );
                            false
                        }
                    }
                }
                Err(e) => {
                    eprintln!(
                        "{} Could not start daemon ({}), falling back to inline mode",
                        "Warning:".yellow(),
                        e
                    );
                    false
                }
            }
        };

        if ready {
            let result = crate::daemon::chat_via_daemon(
                args.prompt.as_deref().unwrap_or(""),
                args.model.clone(),
                args.system.clone(),
                args.no_stream,
                args.no_tools,
            )
            .await;

            match result {
                Ok(Some(text)) => {
                    if args.no_stream {
                        println!("{}", text);
                    }
                    return Ok(());
                }
                Ok(None) => return Ok(()),
                Err(e) => {
                    if crate::daemon::chat_request_was_sent(&e) {
                        // The request reached the daemon and may have executed:
                        // never re-run the prompt inline. Exit non-zero instead.
                        return Err(e);
                    }
                    eprintln!("{} Daemon connection failed: {}", "Warning:".yellow(), e);
                    eprintln!("{} Falling back to inline mode...", "  ↳".dimmed());
                }
            }
        }
    }

    // Inline mode (current behavior)
    // Overlay already discovered above — just reload with overlay
    let config = crate::overlay::load_config(overlay.as_ref())?;
    let soul = crate::overlay::load_soul(overlay.as_ref(), &config)?;
    let memory = crate::overlay::load_memories(overlay.as_ref(), &config)?;
    let kstore = crate::overlay::load_knowledge(overlay.as_ref(), &config)?;
    let skills = crate::overlay::discover_skills(overlay.as_ref(), &config)?;

    // Resolve initial model: -m flag > config
    let resolved = if let Some(model_flag) = &args.model {
        config.resolve_provider(model_flag).unwrap_or_else(|| {
            let default = config.resolve_default();
            ResolvedModel {
                model: model_flag.clone(),
                base_url: default.base_url,
                api_key: default.api_key,
                extra_headers: default.extra_headers,
                context_window: default.context_window,
            }
        })
    } else {
        config.resolve_default()
    };

    // Create agent session — either fresh or resumed from a previous session
    let mut agent = if let Some(ref session_id) = args.resume {
        AgentSession::resume(
            config,
            soul,
            memory,
            kstore,
            skills,
            resolved,
            SessionOptions {
                no_stream: args.no_stream,
                no_tools: args.no_tools,
                system_override: args.system.clone(),
                session_name: None,
            },
            session_id,
        )?
    } else {
        AgentSession::new(
            config,
            soul,
            memory,
            kstore,
            skills,
            resolved,
            SessionOptions {
                no_stream: args.no_stream,
                no_tools: args.no_tools,
                system_override: args.system.clone(),
                session_name: None,
            },
        )?
    };

    // Best-effort: query the provider for real context window sizes.
    agent.refresh_api_context_size().await;

    // Cap + summarize memory if needed, refreshing the system prompt before
    // the initial prompt is persisted for new sessions.
    if let Err(e) = agent.manage_memory().await {
        eprintln!("{} memory management: {}", "Warning:".yellow(), e);
    }

    // For new sessions, append the system prompt to the JSONL. For resumed
    // sessions, the old entries are already on disk — don't re-append the
    // system prompt (it would duplicate).
    if args.resume.is_none() {
        agent.session.append(&agent.messages[0])?;
    }

    // Log session start
    activity_log::log(ActivityEvent::SessionStart {
        session_id: agent.session.id().to_string(),
        model: agent.resolved.model.clone(),
    });
    let session_start = std::time::Instant::now();

    // Install Ctrl+C handler so session-end gets logged even on interrupt.
    // Without this, a SIGINT during streaming kills the process with no cleanup,
    // and the activity log won't show where the hang was.
    #[cfg(unix)]
    {
        let sid = agent.session.id().to_string();
        let start = session_start;
        ctrlc::set_handler(move || {
            activity_log::log(ActivityEvent::SessionEnd {
                session_id: sid.clone(),
                total_turns: 0,
                total_tool_calls: 0,
                duration_secs: start.elapsed().as_secs(),
            });
            // Activity log flushes on every write, so the event is durable.
            // Exit without running destructors (faster, avoids blocking).
            std::process::exit(130); // 128 + SIGINT(2)
        })?;
    }

    // Start MCP servers
    agent.start_mcp().await;

    // Initialize recording if --record flag is set (REQ-REC-001)
    let mut recorder = if let Some(record_path) = &args.record {
        let rec = Recorder::new(std::path::Path::new(record_path))?;
        Some(rec)
    } else {
        None
    };

    // Record config snapshot at start (REQ-REC-003)
    if let Some(ref mut rec) = recorder {
        let info = agent.info();
        let provider_names = info.mcp_servers;
        rec.record_config_snapshot(
            &info.model,
            &info.base_url,
            info.api_key_set,
            &provider_names,
        )?;
        // Record prompt layer hashes
        let layers = crate::prompt::build_prompt_layers(
            &agent.soul,
            &agent.memory,
            &agent.kstore,
            &agent.skills,
            &agent.config,
            &agent.resolved.model,
        );
        for layer in &layers.layers {
            use std::hash::Hasher;
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            std::hash::Hash::hash(&layer.content, &mut hasher);
            let hash = format!("{:016x}", hasher.finish());
            rec.record_prompt_hash(&layer.name, &hash)?;
        }
    }

    if let Some(user_prompt) = &args.prompt {
        // Record user message
        if let Some(ref mut rec) = recorder {
            rec.record_user_message(user_prompt)?;
        }
        let result = agent.chat(user_prompt).await;
        // Record assistant response
        if let (Some(rec), Ok(cr)) = (&mut recorder, &result)
            && let Some(ref text) = cr.response
        {
            rec.record_assistant_response(text)?;
        }
        if args.no_stream
            && let Ok(cr) = &result
            && let Some(ref text) = cr.response
        {
            println!("{}", text);
        }
        // One-shot token report to stderr so piped stdout stays clean.
        let budget = agent.context_budget();
        let used = agent
            .last_usage()
            .map(|u| u.prompt_tokens + u.completion_tokens);
        let used_value = used.unwrap_or_else(|| agent.estimated_context_tokens());
        let used_str = match used {
            Some(n) => crate::status_bar::fmt_tokens(n).to_string(),
            None => format!("~{}", crate::status_bar::fmt_tokens(used_value)),
        };
        let line = match budget {
            Some(b) => format!(
                "── tokens: {} / {} ({}%) ──",
                used_str,
                crate::status_bar::fmt_tokens(b),
                if b == 0 {
                    0
                } else {
                    ((used_value as f64 / b as f64) * 100.0).round() as u64
                }
            ),
            None => format!(
                "── tokens: {} (budget unknown for {}) ──",
                used_str, agent.resolved.model
            ),
        };
        eprintln!("{}", line);
        agent.shutdown_mcp().await;
        activity_log::log(ActivityEvent::SessionEnd {
            session_id: agent.session.id().to_string(),
            total_turns: 0,
            total_tool_calls: 0,
            duration_secs: session_start.elapsed().as_secs(),
        });
        return result.map(|_| ());
    }

    let repl_session_id = agent.session.id().to_string();
    let mut agent = match crate::repl::run_repl(agent).await {
        Ok(agent) => agent,
        Err(e) => {
            // The REPL failed unrecoverably (e.g. session recovery failed).
            // Still record SessionEnd so the activity log is not left open.
            activity_log::log(ActivityEvent::SessionEnd {
                session_id: repl_session_id,
                total_turns: 0,
                total_tool_calls: 0,
                duration_secs: session_start.elapsed().as_secs(),
            });
            return Err(e);
        }
    };
    agent.shutdown_mcp().await;

    // Exit summary
    if agent.config.summarize_on_exit() && summary::should_summarize(&agent.messages) {
        eprintln!("{}", "  Generating session summary...".dimmed());
        match tokio::time::timeout(
            std::time::Duration::from_secs(10),
            summary::generate_session_summary(&agent.client, &agent.messages),
        )
        .await
        {
            Ok(Ok(summary_text)) if !summary_text.is_empty() => {
                // Record session summary
                if let Some(ref mut rec) = recorder {
                    let _ = rec.record_session_summary(&summary_text);
                }
                if let Err(e) = agent
                    .memory
                    .add_memory(format!("session_summary\n{}", summary_text))
                {
                    eprintln!(
                        "{} Failed to save session summary: {}",
                        "Warning:".yellow(),
                        e
                    );
                } else {
                    eprintln!("{}", "  Session summary saved to memory.".dimmed());
                }
            }
            Ok(Ok(_)) => {}
            Ok(Err(e)) => {
                let fallback = summary::fallback_summary(&agent.messages);
                if let Err(e2) = agent
                    .memory
                    .add_memory(format!("session_summary\n{}", fallback))
                {
                    eprintln!(
                        "{} Failed to save session summary: {}",
                        "Warning:".yellow(),
                        e2
                    );
                } else {
                    eprintln!(
                        "{} Session saved (fallback: {})",
                        "  ↳".dimmed(),
                        fallback.dimmed()
                    );
                }
                eprintln!("{} Summary generation failed: {}", "Warning:".yellow(), e);
            }
            Err(_) => {
                let fallback = summary::fallback_summary(&agent.messages);
                if let Err(e) = agent
                    .memory
                    .add_memory(format!("session_summary\n{}", fallback))
                {
                    eprintln!(
                        "{} Failed to save session summary: {}",
                        "Warning:".yellow(),
                        e
                    );
                } else {
                    eprintln!(
                        "{} Session saved (fallback: {})",
                        "  ↳".dimmed(),
                        fallback.dimmed()
                    );
                }
                eprintln!("{}", "  Summary timed out, using fallback.".dimmed());
            }
        }
    }

    // Memory is auto-saved on every mutation (add_memory/remove/replace all persist immediately),
    // so no explicit save is needed here. But knowledge store needs to be saved.
    if let Err(e) = agent.kstore.save() {
        eprintln!(
            "{} Failed to save knowledge store: {}",
            "Warning:".yellow(),
            e
        );
    }

    // Log session end
    activity_log::log(ActivityEvent::SessionEnd {
        session_id: agent.session.id().to_string(),
        total_turns: 0, // turns tracked per-turn in activity log
        total_tool_calls: 0,
        duration_secs: session_start.elapsed().as_secs(),
    });

    Ok(())
}

/// Handle daemon management commands (Unix only).
#[cfg(unix)]
async fn handle_daemon_command(action: &DaemonAction, args: &Args) -> Result<()> {
    match action {
        DaemonAction::Start => {
            // If we're the spawned daemon child, run in foreground (block until done).
            if args.daemon_foreground {
                // Mark the inherited spawn-lock FD close-on-exec before any
                // child processes (MCP/exec) can inherit it.
                crate::daemon::mark_lock_fd_cloexec(args.daemon_lock_fd);
                crate::daemon::run_daemon(args.idle_timeout).await?;
                return Ok(());
            }

            // Check if already running
            if crate::daemon::is_running().await {
                anyhow::bail!("Daemon is already running.");
            }

            // Otherwise, spawn a background daemon and wait for it to become ready.
            eprintln!("{} Starting daemon...", "⟡".bright_cyan());
            let idle = args.idle_timeout;
            let pid = tokio::task::spawn_blocking(move || crate::daemon::spawn_daemon(idle))
                .await
                .context("waiting for daemon spawn task")??;
            eprintln!("{} Daemon started (PID {})", "✓".green(), pid);

            // Wait for the daemon to become ready
            eprintln!("{} Waiting for daemon to become ready...", "  ↳".dimmed());
            match crate::daemon::wait_for_socket(30).await {
                Ok(()) => {
                    eprintln!(
                        "{} Daemon is ready on {}",
                        "✓".green(),
                        crate::daemon::socket_path().display()
                    );
                    Ok(())
                }
                Err(e) => {
                    eprintln!("{} Daemon did not become ready: {}", "Error:".red(), e);
                    Err(e)
                }
            }
        }
        DaemonAction::Stop => {
            eprintln!("{} Stopping daemon...", "⟡".bright_cyan());
            match crate::daemon::stop_daemon().await {
                Ok(()) => {
                    eprintln!("{} Daemon stopped.", "✓".green());
                    Ok(())
                }
                Err(e) => {
                    // Do not remove active socket/PID files here; stop_daemon only
                    // cleans up files after verifying the process is gone.
                    eprintln!("{} Could not stop daemon: {}", "Error:".red(), e);
                    Err(e)
                }
            }
        }
        DaemonAction::Status => {
            // Don't treat status failure as an error — just show info
            let _ = crate::daemon::print_status().await;
            Ok(())
        }
    }
}

async fn handle_command(
    cmd: &Commands,
    config: &Config,
    soul: &crate::soul::Soul,
    memory: &crate::memory::MemoryStore,
    kstore: &crate::kstore::KnowledgeStore,
    skills: &crate::skills::SkillsIndex,
) -> Result<()> {
    match cmd {
        Commands::Serve {
            port,
            host,
            token,
            no_browser,
        } => {
            // Resolve initial model: config default (no -m flag in serve).
            let resolved = config.resolve_default();

            // Optional web UI auth token: non-empty CLI flag wins over config.
            let auth_token = if token.trim().is_empty() {
                config.web.auth_token.clone()
            } else {
                Some(token.clone())
            };

            let mut agent = AgentSession::new(
                config.clone(),
                soul.clone(),
                memory.clone(),
                kstore.clone(),
                skills.clone(),
                resolved.clone(),
                SessionOptions {
                    no_stream: false,
                    no_tools: false,
                    system_override: None,
                    session_name: None,
                },
            )?;

            // Best-effort: query the provider for real context window sizes.
            agent.refresh_api_context_size().await;
            // Cap + summarize memory before persisting the initial prompt so
            // the session file captures the refreshed system prompt.
            if let Err(e) = agent.manage_memory().await {
                eprintln!("{} memory management: {}", "Warning:".yellow(), e);
            }
            // For new sessions, append the system prompt to the JSONL.
            agent.session.append(&agent.messages[0])?;
            // Start MCP servers (mirrors the REPL path).
            agent.start_mcp().await;

            // Snapshot post-management stores/model so the web state matches
            // the agent it is hosting.
            let web_memory = agent.memory.clone();
            let web_kstore = agent.kstore.clone();
            let web_resolved = agent.resolved.clone();

            crate::web::serve(
                agent,
                config.clone(),
                soul.clone(),
                web_memory,
                web_kstore,
                skills.clone(),
                web_resolved,
                host.clone(),
                *port,
                *no_browser,
                auth_token,
            )
            .await?;
        }
        Commands::Init => {
            let cwd = std::env::current_dir()?;
            match crate::overlay::init_project_overlay(&cwd) {
                Ok(path) => {
                    println!(
                        "{} Created project overlay at {}",
                        "✓".green(),
                        path.display()
                    );
                }
                Err(e) => {
                    // Check if it's the "already exists" case
                    let msg = e.to_string();
                    if msg.contains("already exists") {
                        println!("{} {}", "✗".red(), msg);
                    } else {
                        return Err(e);
                    }
                }
            }
        }
        Commands::Soul => {
            println!("{}", "═══ SOUL.MD ═══".bright_cyan());
            println!("{}", soul.content);
            println!("{}", format!("Source: {}", soul.source.display()).dimmed());
        }
        Commands::Memory => {
            println!("{}", "═══ MEMORY ═══".bright_cyan());
            let formatted = memory.format_for_display();
            if formatted.is_empty() {
                println!("(empty)");
            } else {
                println!("{}", formatted);
            }
        }
        Commands::Skills => {
            println!("{}", "═══ SKILLS ═══".bright_cyan());
            if skills.skills.is_empty() {
                println!("(none found)");
            } else {
                for skill in &skills.skills {
                    let cat = skill
                        .category
                        .as_deref()
                        .map(|c| format!("[{}] ", c))
                        .unwrap_or_default();
                    println!(
                        "  {}{}{}",
                        cat.bright_green(),
                        skill.name.bold(),
                        if skill.description.is_empty() {
                            String::new()
                        } else {
                            format!(" — {}", skill.description)
                        }
                        .dimmed()
                    );
                }
            }
        }
        Commands::Config { edit, set } => {
            if !set.is_empty() {
                // Non-interactive: parse KEY=VALUE pairs and apply them.
                let mut pairs: Vec<(String, String)> = Vec::new();
                for item in set {
                    match item.split_once('=') {
                        Some((k, v)) => pairs.push((k.trim().to_string(), v.to_string())),
                        None => {
                            anyhow::bail!(
                                "Invalid --set '{}' (expected KEY=VALUE, e.g. model=gpt-4.1-mini)",
                                item
                            );
                        }
                    }
                }
                crate::wizard::apply_config_sets(&pairs)?;
                return Ok(());
            }
            if *edit {
                crate::wizard::run_config_edit()?;
                return Ok(());
            }
            println!("{}", "═══ CONFIG ═══".bright_cyan());
            println!("  Model:      {}", config.model_id());
            println!("  Base URL:   {}", config.base_url());
            let turns_display = match config.max_turns() {
                Some(n) => n.to_string(),
                None => "unlimited".to_string(),
            };
            let soft_display = match config.soft_limit() {
                Some(n) => n.to_string(),
                None => "n/a".to_string(),
            };
            println!(
                "  Max turns:  {} (soft limit: {})",
                turns_display, soft_display
            );
            println!(
                "  API key:    {}",
                if config.api_key().is_some() {
                    "configured ✓".green()
                } else {
                    "not set (not needed for local providers)".dimmed()
                }
            );
            if !config.providers.is_empty() {
                println!("  Providers:");
                let mut providers: Vec<_> = config.providers.keys().collect();
                providers.sort();
                for name in providers {
                    if let Some(p) = config.providers.get(name) {
                        let model = p.model.as_deref().unwrap_or("(default)");
                        let base = p.base_url.as_deref().unwrap_or("(default)");
                        let key_status = if p.api_key.is_some() { "✓" } else { "—" };
                        println!(
                            "    {} → {} | {} | key: {}",
                            name.bright_green(),
                            model,
                            base,
                            key_status
                        );
                    }
                }
            }
            println!(
                "\n  {} Edit interactively: `enchanter config --edit` | set non-interactively: `enchanter config --set model=... --set api_key=...`",
                "↳".dimmed()
            );
        }
        Commands::Prompt { budget } => {
            let layers = crate::prompt::build_prompt_layers(
                soul,
                memory,
                kstore,
                skills,
                config,
                &config.model_id(),
            );
            if *budget {
                let report = layers.budget();
                println!("{}", report.render(4000));
            } else {
                // Default: show the assembled system prompt (existing behavior)
                let system_prompt = layers.assemble();
                println!("{}", "═══ SYSTEM PROMPT ═══".bright_cyan());
                println!("{}", system_prompt);
            }
        }
        Commands::Replay { file } => {
            let path = std::path::PathBuf::from(file);
            crate::replay::replay_session(&path)?;
        }
        Commands::Sessions { id } => match id {
            Some(session_id) => match Session::load(session_id) {
                Ok(entries) => {
                    let messages = Session::entries_to_messages(&entries);
                    if messages.is_empty() {
                        println!("{} Session {} is empty.", "Note:".dimmed(), session_id);
                    } else {
                        println!(
                            "{} Session {} ({} messages)",
                            "═══ SESSION ═══".bright_cyan(),
                            session_id,
                            messages.len()
                        );
                        for msg in &messages {
                            match msg.role.as_str() {
                                "system" => continue,
                                "user" => println!(
                                    "{} {}",
                                    "⟩".bright_blue(),
                                    msg.content.as_deref().unwrap_or("")
                                ),
                                "assistant" => {
                                    if let Some(content) = &msg.content {
                                        println!(
                                            "{} {}",
                                            "⟨".bright_green(),
                                            content.chars().take(200).collect::<String>()
                                        );
                                    } else if msg.tool_calls.is_some() {
                                        println!("{} [used tools]", "⟨".dimmed());
                                    }
                                }
                                "tool" => continue,
                                _ => continue,
                            }
                        }
                    }
                }
                Err(e) => {
                    return Err(anyhow::anyhow!("session '{}' not found: {}", session_id, e));
                }
            },
            None => {
                let sessions = Session::list_all()?;
                if sessions.is_empty() {
                    println!("No sessions found.");
                } else {
                    println!("{}", "═══ SESSIONS ═══".bright_cyan());
                    for s in &sessions {
                        println!(
                            "  {}  {} msgs, {}",
                            s.id.bright_white(),
                            format!("{}", s.message_count).bright_blue(),
                            format_bytes(s.file_size).dimmed()
                        );
                    }
                }
            }
        },
        #[cfg(unix)]
        Commands::Daemon { .. } => {
            // Handled in run() before this
            unreachable!()
        }
    }
    Ok(())
}

#[allow(dead_code)]
fn print_banner(info: &SessionInfo) {
    let name = "Enchanter";

    let mcp_display = if info.mcp_tool_count > 0 {
        format!(" ({} MCP)", info.mcp_tool_count)
    } else {
        String::new()
    };

    let short_session_id = crate::repl::short_session_id(&info.session_id);
    println!(
        "\n  {} {}  session={}",
        "⟡".bright_magenta(),
        name.bright_cyan().bold(),
        short_session_id.dimmed()
    );
    let short_url = info
        .base_url
        .trim_end_matches('/')
        .replace("https://api.openai.com/v1", "openai")
        .replace("http://localhost:11434/v1", "ollama")
        .replace("http://127.0.0.1:11434/v1", "ollama")
        .replace("https://openrouter.ai/api/v1", "openrouter")
        .replace("https://api.groq.com/openai/v1", "groq");
    println!(
        "  {} model={} | provider={} | tools={}{} | skills={} | /help for commands\n",
        "  ↳".dimmed(),
        info.model.bright_white(),
        short_url.bright_white(),
        info.tool_count.to_string().bright_white(),
        mcp_display.dimmed(),
        info.skill_count.to_string().bright_white()
    );
}

#[allow(dead_code)]
fn print_tools(mcp: &crate::mcp::McpManager) {
    println!("{}", "═══ TOOLS ═══".bright_cyan());

    println!("{}", "── BUILT-IN ──".bright_blue());
    for tool in crate::tools::tool_definitions() {
        println!(
            "  {}{}",
            tool.name.bright_white(),
            if tool.description.is_empty() {
                String::new()
            } else {
                format!(" — {}", tool.description.lines().next().unwrap_or(""))
            }
            .dimmed()
        );
    }

    let servers = mcp.server_names();
    if !servers.is_empty() {
        println!("{}", "── MCP ──".bright_blue());
        for server_name in servers {
            println!("  [{}]", server_name.bright_green());
            let mcp_tools = mcp.all_tools_json();
            for tool in &mcp_tools {
                if let Some(name) = tool
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
                    && name.starts_with(&format!("{}:", server_name))
                {
                    let short_name = &name[server_name.len() + 1..];
                    let desc = tool
                        .get("function")
                        .and_then(|f| f.get("description"))
                        .and_then(|d| d.as_str())
                        .map(|d| format!(" — {}", d.lines().next().unwrap_or("")))
                        .unwrap_or_default();
                    println!("    {}{}", short_name.bright_white(), desc.dimmed());
                }
            }
        }
    }

    let total = crate::tools::tool_definitions().len() + mcp.total_tool_count();
    println!("\n  {} total tools", total);
}

#[allow(dead_code)]
fn print_help(config: &Config) {
    let commands = vec![
        ("/help", "Show this help"),
        ("/clear", "Clear conversation history"),
        ("/soul", "Show current SOUL.md content"),
        ("/memory", "Show loaded memory"),
        ("/skills", "List discovered skills"),
        ("/tools", "List all available tools (built-in + MCP)"),
        (
            "/model <name>",
            "Switch model or provider (see config.yaml providers)",
        ),
        ("/retry", "Re-send the last user message"),
        ("/undo", "Remove last exchange from history"),
        ("/sessions", "List session history"),
        ("/config", "Show resolved configuration"),
        ("/prompt", "Show assembled system prompt"),
        (
            "/prompt budget",
            "Show token/character budget per prompt layer",
        ),
        ("/exit, /quit, /bye", "Exit the REPL"),
    ];

    println!("{}", "═══ COMMANDS ═══".bright_cyan());
    for (cmd, desc) in commands {
        println!("  {:<12} {}", cmd.bright_green(), desc.dimmed());
    }

    if !config.providers.is_empty() {
        println!("\n  {}Providers in config:", "↳".dimmed());
        let mut providers: Vec<_> = config.providers.keys().collect();
        providers.sort();
        for name in providers {
            if let Some(p) = config.providers.get(name) {
                let model = p.model.as_deref().unwrap_or("(default)");
                println!("    {} → {}", name.bright_green(), model);
            }
        }
    }
}

fn print_init_guidance() {
    let home = crate::home::enchanter_home();
    println!(
        "\n  {} Initialized {}\n",
        "⟡".bright_magenta(),
        home.display().to_string().bright_white()
    );
    println!("  Created:");
    println!(
        "    {}/SOUL.md       — edit to set your agent's persona",
        home.display()
    );
    println!(
        "    {}/config.yaml   — set model, base_url, api_key, MCP servers",
        home.display()
    );
    println!(
        "    {}/memories/     — MEMORY.md & USER.md go here",
        home.display()
    );
    // Brief explanation of what these files are and the next step, so a user
    // who aborted the wizard (or ran non-interactively) still knows the layout.
    println!(
        "  {} SOUL.md defines who the agent is (loaded into every session); config.yaml has\n    provider/model/API key plus MCP servers; memories/ accumulates notes about you.\n    Next step: run `enchanter config --edit` to choose a provider and API key.",
        "↳".dimmed()
    );
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn base_args() -> Args {
        Args {
            model: None,
            system: None,
            prompt: None,
            no_stream: false,
            no_tools: false,
            resume: None,
            no_daemon: false,
            idle_timeout: None,
            record: None,
            daemon_foreground: false,
            daemon_lock_fd: None,
            command: None,
        }
    }

    #[test]
    fn daemon_spawn_args_parse_hidden_lock_fd() {
        let args = Args::try_parse_from([
            "enchanter",
            "--idle-timeout=5",
            "--daemon-lock-fd=7",
            "--daemon-foreground",
            "daemon",
            "start",
        ])
        .unwrap();
        assert_eq!(args.idle_timeout, Some(5));
        assert_eq!(args.daemon_lock_fd, Some(7));
        assert!(args.daemon_foreground);
        assert!(matches!(
            args.command,
            Some(Commands::Daemon {
                action: DaemonAction::Start
            })
        ));
    }

    #[test]
    fn daemon_routing_only_for_oneshot_prompts() {
        let args = base_args();
        assert!(!should_try_daemon(&args), "bare REPL must run inline");

        let mut args_one = base_args();
        args_one.prompt = Some("hello".into());
        assert!(should_try_daemon(&args_one));

        let mut args_resume = base_args();
        args_resume.prompt = Some("hello".into());
        args_resume.resume = Some("sess".into());
        assert!(!should_try_daemon(&args_resume));

        let mut args_record = base_args();
        args_record.prompt = Some("hello".into());
        args_record.record = Some("out.jsonl".into());
        assert!(!should_try_daemon(&args_record));

        let mut args_no_daemon = base_args();
        args_no_daemon.prompt = Some("hello".into());
        args_no_daemon.no_daemon = true;
        assert!(!should_try_daemon(&args_no_daemon));

        let mut args_no_stream = base_args();
        args_no_stream.prompt = Some("hello".into());
        args_no_stream.no_stream = true;
        assert!(!should_try_daemon(&args_no_stream));
    }
}
