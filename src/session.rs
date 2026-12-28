//! Session persistence — JSONL conversation logging for replay, recovery, and daemon mode.
//!
//! Sessions are stored as JSONL files in ~/.enchanter/sessions/<id>.jsonl.
//! Each line is a self-contained message object, making the format crash-safe
//! (partial writes don't corrupt the rest of the file).
//!
//! The JSONL append-only format was chosen over alternatives (JSON array, SQLite,
//! protobuf) for three reasons:
//! - Crash-safe: appending a line is atomic on most filesystems; a crash at worst
//!   loses the last line, not the whole file.
//! - Human-readable: you can inspect and grep session files directly.
//! - Stream-friendly: the daemon can tail a session file in real time.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;

use crate::api::Message;

/// Unique session identifier.
pub type SessionId = String;

/// A single recorded event in a session.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum SessionEntry {
    /// System prompt message (recorded for replay fidelity).
    #[serde(rename = "system")]
    System { content: String },
    /// User message.
    #[serde(rename = "user")]
    User { content: String },
    /// Assistant text response.
    #[serde(rename = "assistant")]
    Assistant { content: String },
    /// Assistant tool call request.
    #[serde(rename = "tool_call")]
    ToolCall {
        id: String,
        name: String,
        arguments: String,
    },
    /// Tool call result.
    #[serde(rename = "tool_result")]
    ToolResult { id: String, content: String },
    /// Metadata about the session (model, timestamp).
    #[serde(rename = "meta")]
    Meta { model: String, started_at: String },
    /// Session display title (persisted). The latest Title entry wins.
    #[serde(rename = "title")]
    Title { title: String },
}

/// Summary of a session file for listing.
#[derive(Debug)]
pub struct SessionMeta {
    pub id: SessionId,
    pub started_at: Option<String>,
    #[allow(dead_code)]
    pub model: Option<String>,
    pub title: Option<String>,
    pub message_count: usize,
    pub file_size: u64,
}

/// Active session handle. Wraps the JSONL file for appending.
pub struct Session {
    id: SessionId,
    file: File,
    path: PathBuf,
    message_count: usize,
    title: Option<String>,
}

fn sessions_dir() -> PathBuf {
    crate::home::enchanter_home().join("sessions")
}

/// Reject session IDs that could escape the sessions directory or are not a
/// simple filename component.
fn validate_session_id(id: &str) -> Result<()> {
    if id.is_empty()
        || id.len() > 128
        || id.contains("..")
        || !id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        anyhow::bail!("invalid session id");
    }
    Ok(())
}

/// Sanitize a session name prefix so the generated session ID is always a safe
/// filename component within the 128-character limit.
fn sanitize_session_prefix(name: &str) -> String {
    let sanitized: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    // The generated ID is `{prefix}_{uuid}`; reserve room for `_` + 36-char UUID.
    const MAX_PREFIX: usize = 128 - 1 - 36;
    sanitized.chars().take(MAX_PREFIX).collect()
}

/// Split raw session file bytes into physical lines, preserving each line's
/// byte offset, 1-based physical line number, and whether it ended with `\n`.
/// Working on bytes (rather than `&str`) keeps a crash that cuts a multibyte
/// UTF-8 sequence in the final partial line from rejecting the whole file.
fn split_raw_lines(content: &[u8]) -> Vec<(usize, usize, &[u8], bool)> {
    let mut lines = Vec::new();
    let mut start = 0usize;
    let mut line_no = 1usize;
    for (idx, &byte) in content.iter().enumerate() {
        if byte == b'\n' {
            lines.push((line_no, start, &content[start..idx], true));
            start = idx + 1;
            line_no += 1;
        }
    }
    if start < content.len() {
        lines.push((line_no, start, &content[start..], false));
    }
    lines
}

/// Parse one raw session line into an entry, returning `None` for blank lines
/// or lines that are not valid UTF-8 / valid JSON.
fn parse_entry_bytes(bytes: &[u8]) -> Option<SessionEntry> {
    let trimmed = bytes.trim_ascii();
    if trimmed.is_empty() {
        return None;
    }
    let line = std::str::from_utf8(trimmed).ok()?;
    serde_json::from_str::<SessionEntry>(line).ok()
}

/// Parse JSONL session entries. A malformed *final* non-empty line (including
/// one that ends mid-multibyte UTF-8 sequence) is treated as a torn write and
/// ignored; any earlier malformed line is an error. Error messages include only
/// the line number (never raw line contents) so conversation data isn't leaked
/// through error text.
fn parse_entries(content: &[u8], path: &std::path::Path) -> Result<Vec<SessionEntry>> {
    let chunks = split_raw_lines(content);
    let last_nonempty = chunks
        .iter()
        .rposition(|(_, _, bytes, _)| !bytes.trim_ascii().is_empty());
    let mut entries = Vec::with_capacity(chunks.len().saturating_sub(last_nonempty.unwrap_or(0)));
    for (pos, (line_no, _, bytes, _)) in chunks.iter().enumerate() {
        if bytes.trim_ascii().is_empty() {
            continue;
        }
        match parse_entry_bytes(bytes) {
            Some(entry) => entries.push(entry),
            // Tolerate a torn/partial final line (crash mid-append). Ignore it.
            None if Some(pos) == last_nonempty => break,
            None => {
                return Err(anyhow::anyhow!(
                    "corrupt session entry at line {} in {}",
                    line_no,
                    path.display()
                ));
            }
        }
    }
    Ok(entries)
}

/// Write `content` to `path` with a same-directory temp file + rename so a
/// crash mid-write cannot truncate the existing file. On Unix the temp file is
/// created 0600 and the target is tightened to 0600 after the rename.
#[cfg(unix)]
fn atomic_write_private(path: &std::path::Path, content: &[u8]) -> Result<()> {
    use std::os::unix::fs::OpenOptionsExt;
    use std::sync::atomic::{AtomicU64, Ordering};
    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("session");
    let tmp_path = dir.join(format!(
        ".tmp.{}.{}.{}",
        std::process::id(),
        TMP_COUNTER.fetch_add(1, Ordering::Relaxed),
        file_name
    ));

    let write_result = (|| -> std::io::Result<()> {
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&tmp_path)?;
        file.write_all(content)?;
        file.flush()?;
        file.sync_data()?;
        drop(file);
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if let Err(e) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(e).with_context(|| format!("writing session file {}", path.display()));
    }
    crate::home::set_private_file_perms(path);
    Ok(())
}

#[cfg(not(unix))]
fn atomic_write_private(path: &std::path::Path, content: &[u8]) -> Result<()> {
    std::fs::write(path, content)
        .with_context(|| format!("writing session file {}", path.display()))
}

impl Session {
    /// Start a new session in the default sessions directory.
    pub fn new(model: &str) -> Result<Self> {
        Self::new_in_dir(model, &sessions_dir(), None)
    }

    /// Start a new session with a custom ID prefix (e.g. "enchanter_tui").
    pub fn new_named(model: &str, name: &str) -> Result<Self> {
        Self::new_in_dir(model, &sessions_dir(), Some(name))
    }

    /// Reopen an existing session by ID for continued appending.
    /// Loads all existing entries and re-opens the file in append mode.
    /// Returns the loaded entries and the reopened session handle.
    pub fn resume(id: &str) -> Result<(Self, Vec<SessionEntry>)> {
        Self::resume_from_dir(id, &sessions_dir())
    }

    /// Reopen a session from a specific directory by ID.
    pub fn resume_from_dir(id: &str, dir: &std::path::Path) -> Result<(Self, Vec<SessionEntry>)> {
        validate_session_id(id)?;
        let path = dir.join(format!("{}.jsonl", id));
        if !path.exists() {
            anyhow::bail!("session '{}' not found at {}", id, path.display());
        }
        let entries = Self::load_from_dir(id, dir)?;

        // Repair any torn trailing line (and ensure a trailing newline) before
        // opening in append mode so new entries never concatenate onto a
        // partial line.
        Self::repair_file_for_append(&path)?;

        // Re-open the file in append mode for continued logging.
        let file = OpenOptions::new()
            .append(true)
            .open(&path)
            .with_context(|| format!("reopening session file {}", path.display()))?;
        // Sessions contain conversation content — keep them owner-only.
        crate::home::set_private_file_perms(&path);

        // Count existing message entries (excluding meta and title) for
        // accurate message_count.
        let msg_count = entries
            .iter()
            .filter(|e| !matches!(e, SessionEntry::Meta { .. } | SessionEntry::Title { .. }))
            .count();

        // Title: the last Title entry wins, else derive from the first User entry.
        let title = entries
            .iter()
            .rev()
            .find_map(|e| match e {
                SessionEntry::Title { title } => Some(title.clone()),
                _ => None,
            })
            .or_else(|| {
                entries.iter().find_map(|e| match e {
                    SessionEntry::User { content } => Some(derive_title(content)),
                    _ => None,
                })
            });

        let session = Self {
            id: id.to_string(),
            file,
            path,
            message_count: msg_count,
            title,
        };

        Ok((session, entries))
    }

    /// Truncate a torn final line and ensure the file ends with a newline before
    /// reopening for append. Corrupt earlier lines are rejected with a
    /// line-number-only error.
    fn repair_file_for_append(path: &std::path::Path) -> Result<()> {
        use std::io::{Seek, SeekFrom};

        let content = std::fs::read(path)
            .with_context(|| format!("reading session file {}", path.display()))?;
        if content.is_empty() {
            return Ok(());
        }

        let chunks = split_raw_lines(&content);
        // Only the final non-empty line may be torn.
        let last_nonempty = chunks
            .iter()
            .rposition(|(_, _, bytes, _)| !bytes.trim_ascii().is_empty());
        let mut truncate_to: Option<usize> = None;
        let mut append_newline = false;

        if let Some(last_idx) = last_nonempty {
            for (line_no, _, bytes, _) in chunks.iter().take(last_idx) {
                if bytes.trim_ascii().is_empty() {
                    continue;
                }
                if parse_entry_bytes(bytes).is_none() {
                    anyhow::bail!(
                        "corrupt session entry at line {} in {}",
                        line_no,
                        path.display()
                    );
                }
            }
            let (_, start, bytes, terminated) = chunks[last_idx];
            if parse_entry_bytes(bytes).is_some() {
                // Complete line, but may be missing its terminating newline.
                if !terminated {
                    append_newline = true;
                }
            } else {
                // Torn/partial final line (including a cut multibyte UTF-8
                // sequence): cut it off.
                truncate_to = Some(start);
            }
        } else if !content.ends_with(b"\n") {
            // Whitespace-only content without a trailing newline.
            append_newline = true;
        }

        if truncate_to.is_none() && !append_newline {
            return Ok(());
        }

        let mut file = OpenOptions::new()
            .write(true)
            .open(path)
            .with_context(|| format!("repairing session file {}", path.display()))?;
        if let Some(len) = truncate_to {
            file.set_len(len as u64)
                .with_context(|| format!("truncating session file {}", path.display()))?;
            file.sync_data()
                .with_context(|| format!("syncing session file {}", path.display()))?;
        }
        if append_newline {
            file.seek(SeekFrom::End(0))
                .with_context(|| format!("rewriting session file {}", path.display()))?;
            file.write_all(b"\n")
                .with_context(|| format!("writing session file {}", path.display()))?;
            file.flush()
                .with_context(|| format!("flushing session file {}", path.display()))?;
            file.sync_data()
                .with_context(|| format!("syncing session file {}", path.display()))?;
        }
        drop(file);
        crate::home::set_private_file_perms(path);
        Ok(())
    }

    /// Start a new session, creating the JSONL file in the given directory.
    /// If `name` is provided, the session ID is `{name}_{uuid}`; otherwise it's a bare UUID.
    pub fn new_in_dir(model: &str, dir: &std::path::Path, name: Option<&str>) -> Result<Self> {
        crate::home::ensure_private_dir(dir).context("creating sessions directory")?;

        let id = match name {
            Some(n) => {
                let prefix = sanitize_session_prefix(n);
                let id = format!("{}_{}", prefix, uuid::Uuid::new_v4());
                validate_session_id(&id)?;
                id
            }
            None => uuid::Uuid::new_v4().to_string(),
        };
        let path = dir.join(format!("{}.jsonl", id));
        #[cfg(unix)]
        let file = {
            use std::os::unix::fs::OpenOptionsExt;
            OpenOptions::new()
                .create(true)
                .append(true)
                .mode(0o600)
                .open(&path)
                .with_context(|| format!("creating session file {}", path.display()))?
        };
        #[cfg(not(unix))]
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .with_context(|| format!("creating session file {}", path.display()))?;
        // mode() only applies at creation — tighten a pre-existing file too.
        crate::home::set_private_file_perms(&path);

        let mut session = Self {
            id,
            file,
            path,
            message_count: 0,
            title: None,
        };

        // Write meta entry as the first line
        let meta = SessionEntry::Meta {
            model: model.to_string(),
            started_at: chrono::Local::now().to_rfc3339(),
        };
        session.append_entry(&meta)?;

        Ok(session)
    }

    /// Get the session ID.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Get the session file path.
    #[allow(dead_code)]
    pub fn path(&self) -> &PathBuf {
        &self.path
    }

    /// Number of messages recorded in this session (excluding meta and title).
    #[allow(dead_code)]
    pub fn message_count(&self) -> usize {
        self.message_count
    }

    /// Current display title, if any.
    pub fn title(&self) -> Option<&str> {
        self.title.as_deref()
    }

    /// Persist a new display title by appending a Title entry.
    pub fn set_title(&mut self, title: &str) -> Result<()> {
        self.append_entry(&SessionEntry::Title {
            title: title.to_string(),
        })?;
        self.title = Some(title.to_string());
        Ok(())
    }

    /// Append a single session entry. Low-level write.
    /// Only real message entries (not Meta/Title bookkeeping) count toward
    /// message_count, keeping the live count consistent with resume/list.
    fn append_entry(&mut self, entry: &SessionEntry) -> Result<()> {
        let mut line = serde_json::to_string(entry).context("serializing session entry")?;
        line.push('\n');
        self.file
            .write_all(line.as_bytes())
            .with_context(|| format!("writing to session file {}", self.path.display()))?;
        self.file
            .flush()
            .with_context(|| format!("flushing session file {}", self.path.display()))?;
        if !matches!(
            entry,
            SessionEntry::Meta { .. } | SessionEntry::Title { .. }
        ) {
            self.message_count += 1;
        }
        Ok(())
    }

    /// Record a message from the conversation.
    pub fn append(&mut self, message: &Message) -> Result<()> {
        let entries = message_to_entries(message);
        for entry in entries {
            self.append_entry(&entry)?;
        }
        Ok(())
    }

    /// Record multiple messages at once.
    #[allow(dead_code)]
    pub fn append_many(&mut self, messages: &[Message]) -> Result<()> {
        for msg in messages {
            self.append(msg)?;
        }
        Ok(())
    }

    /// Truncate persisted history at the last user entry. `include_last_user =
    /// true` removes that user entry too (undo); `false` keeps it (retry).
    /// Meta/Title entries are preserved from anywhere in the file so metadata
    /// and the latest title survive. The file is rewritten atomically and
    /// reopened for append; `message_count` and title are updated.
    pub fn truncate_from_last_user(&mut self, include_last_user: bool) -> Result<bool> {
        let content = std::fs::read(&self.path)
            .with_context(|| format!("reading session file {}", self.path.display()))?;
        let entries = parse_entries(&content, &self.path)?;
        let Some(last_user_idx) = entries
            .iter()
            .rposition(|e| matches!(e, SessionEntry::User { .. }))
        else {
            return Ok(false);
        };
        let cut = if include_last_user {
            last_user_idx
        } else {
            last_user_idx + 1
        };
        let kept: Vec<SessionEntry> = entries
            .into_iter()
            .enumerate()
            .filter_map(|(i, entry)| {
                if i < cut
                    || matches!(
                        entry,
                        SessionEntry::Meta { .. } | SessionEntry::Title { .. }
                    )
                {
                    Some(entry)
                } else {
                    None
                }
            })
            .collect();

        let mut out = String::new();
        for entry in &kept {
            let line = serde_json::to_string(entry).context("serializing session entry")?;
            out.push_str(&line);
            out.push('\n');
        }

        atomic_write_private(&self.path, out.as_bytes())?;

        // Reopen the replaced file in append mode; the old handle refers to the
        // unlinked inode from before the rename.
        let file = OpenOptions::new()
            .append(true)
            .open(&self.path)
            .with_context(|| format!("reopening session file {}", self.path.display()))?;
        crate::home::set_private_file_perms(&self.path);

        self.file = file;
        self.message_count = kept
            .iter()
            .filter(|e| !matches!(e, SessionEntry::Meta { .. } | SessionEntry::Title { .. }))
            .count();
        self.title = kept
            .iter()
            .rev()
            .find_map(|e| match e {
                SessionEntry::Title { title } => Some(title.clone()),
                _ => None,
            })
            .or_else(|| {
                kept.iter().find_map(|e| match e {
                    SessionEntry::User { content } => Some(derive_title(content)),
                    _ => None,
                })
            });
        Ok(true)
    }

    /// Load a session from the default sessions directory by ID.
    pub fn load(id: &str) -> Result<Vec<SessionEntry>> {
        Self::load_from_dir(id, &sessions_dir())
    }

    /// Load a session from a specific directory by ID.
    pub fn load_from_dir(id: &str, dir: &std::path::Path) -> Result<Vec<SessionEntry>> {
        validate_session_id(id)?;
        let path = dir.join(format!("{}.jsonl", id));
        let content = std::fs::read(&path)
            .with_context(|| format!("reading session file {}", path.display()))?;
        parse_entries(&content, &path)
    }

    /// Load the entries currently stored for this session handle from disk.
    pub fn load_current_entries(&self) -> Result<Vec<SessionEntry>> {
        let dir = self
            .path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        Self::load_from_dir(&self.id, dir)
    }

    /// Convert recorded entries back into conversation messages for replay.
    pub fn entries_to_messages(entries: &[SessionEntry]) -> Vec<Message> {
        let mut messages = Vec::new();
        let mut i = 0;

        while i < entries.len() {
            match &entries[i] {
                SessionEntry::System { content } => {
                    messages.push(Message::system(content.clone()));
                    i += 1;
                }
                SessionEntry::User { content } => {
                    messages.push(Message::user(content.clone()));
                    i += 1;
                }
                SessionEntry::Assistant { content } => {
                    messages.push(Message::assistant(content.clone()));
                    i += 1;
                }
                SessionEntry::ToolCall { .. } => {
                    // Group consecutive ToolCall entries (and possibly following Assistant content)
                    let mut tool_calls = Vec::new();
                    let mut assistant_content = None;

                    // Collect all consecutive ToolCall entries
                    while i < entries.len() {
                        match &entries[i] {
                            SessionEntry::ToolCall {
                                id,
                                name,
                                arguments,
                            } => {
                                let tc = crate::api::ToolCall {
                                    id: id.clone(),
                                    call_type: "function".to_string(),
                                    function: crate::api::ToolCallFunction {
                                        name: name.clone(),
                                        arguments: arguments.clone(),
                                    },
                                };
                                tool_calls.push(tc);
                                i += 1;
                            }
                            SessionEntry::Assistant { content } => {
                                // If there's an Assistant entry right after the tool calls,
                                // include it as the content for this assistant message
                                assistant_content = Some(content.clone());
                                i += 1;
                                break; // Stop collecting tool calls after seeing Assistant content
                            }
                            _ => {
                                // Stop at any other entry type
                                break;
                            }
                        }
                    }

                    // Create the assistant message with all collected tool calls
                    if let Some(content) = assistant_content {
                        messages.push(Message::assistant_with_tools(tool_calls, Some(content)));
                    } else {
                        messages.push(Message::assistant_with_tools(tool_calls, None));
                    }
                }
                SessionEntry::ToolResult { id, content } => {
                    messages.push(Message::tool_result(id.clone(), content.clone()));
                    i += 1;
                }
                SessionEntry::Meta { .. } => {
                    // Skip meta entries
                    i += 1;
                }
                SessionEntry::Title { .. } => {
                    // Skip title entries (display metadata, not conversation)
                    i += 1;
                }
            }
        }

        Self::repair_tool_call_results(messages)
    }

    /// Ensure every assistant message with `tool_calls` is immediately followed
    /// by exactly one `tool` message per tool call id, in tool_call order.
    /// Missing results from an interrupted turn/crash get a synthetic
    /// "Error: tool call interrupted" result so resumed histories stay valid
    /// for OpenAI-compatible APIs. The first matching result is preserved;
    /// duplicate results for a call id are ignored. Orphan results (ids not in
    /// the preceding assistant `tool_calls`) are converted into non-tool user
    /// history notes placed after the block instead of leaving invalid `tool`
    /// role entries.
    fn repair_tool_call_results(messages: Vec<Message>) -> Vec<Message> {
        let mut out = Vec::with_capacity(messages.len());
        let mut orphan_note_ids: Vec<String> = Vec::new();
        let mut i = 0;
        while i < messages.len() {
            if messages[i].role == "tool" {
                let id = tool_result_id(&messages[i]).to_string();
                if !orphan_note_ids.contains(&id) {
                    orphan_note_ids.push(id);
                    out.push(orphan_tool_result_note(&messages[i]));
                }
                i += 1;
                continue;
            }
            let msg = &messages[i];
            out.push(msg.clone());
            i += 1;
            let tool_calls = match (&msg.role[..], &msg.tool_calls) {
                ("assistant", Some(tcs)) if !tcs.is_empty() => tcs,
                _ => continue,
            };

            // Collect any immediately following tool results (even for other
            // ids, e.g. a partially completed batch).
            let mut existing: Vec<Message> = Vec::new();
            while i < messages.len() && messages[i].role == "tool" {
                existing.push(messages[i].clone());
                i += 1;
            }

            let mut used = vec![false; existing.len()];
            for tc in tool_calls {
                let found = existing.iter().enumerate().position(|(j, m)| {
                    !used[j] && m.tool_call_id.as_deref() == Some(tc.id.as_str())
                });
                if let Some(j) = found {
                    used[j] = true;
                    out.push(existing[j].clone());
                } else {
                    out.push(Message::tool_result(
                        tc.id.clone(),
                        "Error: tool call interrupted",
                    ));
                }
            }
            // Handle remaining results: duplicates for calls already satisfied
            // are dropped; ids not in this block become non-tool history notes
            // after the block so the history stays API-valid.
            let call_ids: Vec<&str> = tool_calls.iter().map(|tc| tc.id.as_str()).collect();
            let mut block_orphans: Vec<String> = Vec::new();
            for (j, m) in existing.into_iter().enumerate() {
                if used[j] {
                    continue;
                }
                let id = tool_result_id(&m);
                if call_ids.contains(&id) {
                    // Duplicate result for a call that already has one: ignore.
                    continue;
                }
                if block_orphans.iter().any(|seen| seen == id)
                    || orphan_note_ids.iter().any(|seen| seen == id)
                {
                    // Duplicate orphan result: ignore.
                    continue;
                }
                block_orphans.push(id.to_string());
                orphan_note_ids.push(id.to_string());
                out.push(orphan_tool_result_note(&m));
            }
        }
        out
    }

    /// List all sessions in the default sessions directory.
    pub fn list_all() -> Result<Vec<SessionMeta>> {
        Self::list_all_in_dir(&sessions_dir())
    }

    /// List all sessions in a specific directory, sorted by most recent first.
    pub fn list_all_in_dir(dir: &std::path::Path) -> Result<Vec<SessionMeta>> {
        if !dir.exists() {
            return Ok(Vec::new());
        }

        let mut sessions = Vec::new();
        for entry in fs::read_dir(dir)
            .with_context(|| format!("reading sessions directory {}", dir.display()))?
        {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
                continue;
            }

            let id = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();

            let metadata = match entry.metadata() {
                Ok(m) => m,
                Err(_) => continue,
            };
            let file_size = metadata.len();

            let content = match std::fs::read(&path) {
                Ok(c) => c,
                Err(_) => continue,
            };

            let mut started_at = None;
            let mut model = None;
            let mut message_count = 0;
            let mut persisted_title = None;
            let mut first_user = None;

            for (_, _, bytes, _) in split_raw_lines(&content) {
                let line = bytes.trim_ascii();
                if line.is_empty() {
                    continue;
                }
                let Ok(line) = std::str::from_utf8(line) else {
                    continue;
                };
                if let Ok(entry) = serde_json::from_str::<SessionEntry>(line) {
                    if !matches!(
                        &entry,
                        SessionEntry::Meta { .. } | SessionEntry::Title { .. }
                    ) {
                        message_count += 1;
                    }
                    match entry {
                        SessionEntry::Meta {
                            started_at: sa,
                            model: m,
                        } => {
                            started_at = Some(sa);
                            model = Some(m);
                        }
                        SessionEntry::Title { title } => {
                            persisted_title = Some(title);
                        }
                        SessionEntry::User { content } if first_user.is_none() => {
                            first_user = Some(content);
                        }
                        _ => {}
                    }
                }
            }

            sessions.push(SessionMeta {
                id,
                started_at,
                model,
                title: persisted_title.or_else(|| first_user.map(|s| derive_title(&s))),
                message_count,
                file_size,
            });
        }

        sessions.sort_by(|a, b| b.started_at.cmp(&a.started_at));
        Ok(sessions)
    }
}

/// Stable id used when rewriting a tool result as a history note.
fn tool_result_id(message: &Message) -> &str {
    message.tool_call_id.as_deref().unwrap_or("unknown")
}

/// Convert an orphan tool result (whose id is not in the preceding assistant
/// `tool_calls`) into a non-tool user history note.
fn orphan_tool_result_note(message: &Message) -> Message {
    let id = tool_result_id(message);
    let content = message.content.as_deref().unwrap_or_default();
    Message::user(format!("[orphan tool result {}]: {}", id, content))
}

/// Truncate a prompt into a short session title.
pub(crate) fn derive_title(prompt: &str) -> String {
    let collapsed = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim();
    if trimmed.chars().count() > 60 {
        let mut truncated: String = trimmed.chars().take(60).collect();
        truncated.push('…');
        truncated
    } else {
        trimmed.to_string()
    }
}

/// Convert a Message into one or more SessionEntry values.
fn message_to_entries(message: &Message) -> Vec<SessionEntry> {
    match message.role.as_str() {
        "system" => vec![SessionEntry::System {
            content: message.content.clone().unwrap_or_default(),
        }],
        "user" => vec![SessionEntry::User {
            content: message.content.clone().unwrap_or_default(),
        }],
        "assistant" => {
            let mut entries = Vec::new();

            // If the message has tool calls, record those
            if let Some(tool_calls) = &message.tool_calls {
                for tc in tool_calls {
                    entries.push(SessionEntry::ToolCall {
                        id: tc.id.clone(),
                        name: tc.function.name.clone(),
                        arguments: tc.function.arguments.clone(),
                    });
                }
            }

            // If there's also text content, record it
            if let Some(content) = &message.content
                && !content.is_empty()
            {
                entries.push(SessionEntry::Assistant {
                    content: content.clone(),
                });
            }

            // Edge case: assistant message with no tool calls and no content
            if entries.is_empty() {
                entries.push(SessionEntry::Assistant {
                    content: String::new(),
                });
            }

            entries
        }
        "tool" => vec![SessionEntry::ToolResult {
            id: message.tool_call_id.clone().unwrap_or_default(),
            content: message.content.clone().unwrap_or_default(),
        }],
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn setup_test_sessions_dir() -> (TempDir, PathBuf) {
        let dir = TempDir::new().unwrap();
        let sessions_dir = dir.path().join("sessions");
        (dir, sessions_dir)
    }

    #[test]
    fn session_records_messages() {
        let (_dir, sdir) = setup_test_sessions_dir();
        let mut session = Session::new_in_dir("test-model", &sdir, None).unwrap();

        let system = Message::system("You are helpful.");
        let user = Message::user("hello");
        let assistant = Message::assistant("hi there");

        session.append(&system).unwrap();
        session.append(&user).unwrap();
        session.append(&assistant).unwrap();

        assert!(session.message_count() >= 3); // meta excluded; system + user + assistant
    }

    #[test]
    fn session_roundtrip() {
        let (_dir, sdir) = setup_test_sessions_dir();
        let mut session = Session::new_in_dir("test-model-rt", &sdir, None).unwrap();

        let system = Message::system("You are a test.");
        let user = Message::user("what is 2+2?");
        let assistant = Message::assistant("4");

        session.append(&system).unwrap();
        session.append(&user).unwrap();
        session.append(&assistant).unwrap();

        let entries = Session::load_from_dir(session.id(), &sdir).unwrap();
        let messages = Session::entries_to_messages(&entries);
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0].role, "system");
        assert_eq!(messages[1].role, "user");
        assert_eq!(messages[1].content.as_deref(), Some("what is 2+2?"));
        assert_eq!(messages[2].role, "assistant");
    }

    #[test]
    fn session_records_tool_calls() {
        let (_dir, sdir) = setup_test_sessions_dir();
        let mut session = Session::new_in_dir("test-model-tc", &sdir, None).unwrap();

        let system = Message::system("You are helpful.");
        let user = Message::user("list files");
        let tc = crate::api::ToolCall {
            id: "call_tc_1".to_string(),
            call_type: "function".to_string(),
            function: crate::api::ToolCallFunction {
                name: "list_directory".to_string(),
                arguments: r#"{"path": "."}"#.to_string(),
            },
        };
        let assistant_with_tools = Message::assistant_with_tools(vec![tc], None);
        let tool_result = Message::tool_result("call_tc_1", "3 entries");

        session.append(&system).unwrap();
        session.append(&user).unwrap();
        session.append(&assistant_with_tools).unwrap();
        session.append(&tool_result).unwrap();

        let entries = Session::load_from_dir(session.id(), &sdir).unwrap();
        let tool_call_entry = entries
            .iter()
            .find(|e| matches!(e, SessionEntry::ToolCall { name, .. } if name == "list_directory"));
        assert!(tool_call_entry.is_some());

        let tool_result_entry = entries
            .iter()
            .find(|e| matches!(e, SessionEntry::ToolResult { id, .. } if id == "call_tc_1"));
        assert!(tool_result_entry.is_some());
    }

    #[test]
    fn list_sessions_finds_created_session() {
        let (_dir, sdir) = setup_test_sessions_dir();
        let mut session = Session::new_in_dir("test-model-list", &sdir, None).unwrap();
        let user = Message::user("hello");
        session.append(&user).unwrap();

        let sessions = Session::list_all_in_dir(&sdir).unwrap();
        assert!(!sessions.is_empty());

        let found = sessions.iter().find(|s| s.id == session.id());
        assert!(found.is_some());
        assert_eq!(found.unwrap().model.as_deref(), Some("test-model-list"));
    }

    #[test]
    fn resume_reopens_session_and_preserves_entries() {
        let (_dir, sdir) = setup_test_sessions_dir();
        let mut session = Session::new_in_dir("test-model-resume", &sdir, None).unwrap();

        // Write some messages
        session.append(&Message::system("system prompt")).unwrap();
        session.append(&Message::user("hello")).unwrap();
        session.append(&Message::assistant("hi there")).unwrap();
        let original_id = session.id().to_string();
        drop(session);

        // Resume: should reopen the same file and load all entries
        let (mut resumed, entries) = Session::resume_from_dir(&original_id, &sdir).unwrap();

        // Should have the same ID
        assert_eq!(resumed.id(), original_id);

        // Should have loaded all entries (meta + system + user + assistant = 4)
        assert_eq!(entries.len(), 4);

        // Converting entries to messages should give us 3 (excluding meta)
        let messages = Session::entries_to_messages(&entries);
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0].role, "system");
        assert_eq!(messages[1].role, "user");
        assert_eq!(messages[2].role, "assistant");

        // Should be able to append new messages to the resumed session
        resumed.append(&Message::user("continued")).unwrap();

        // Verify the new message was appended
        let reloaded = Session::load_from_dir(&original_id, &sdir).unwrap();
        assert_eq!(reloaded.len(), 5); // 4 original + 1 new
    }

    #[test]
    fn resume_fails_for_nonexistent_session() {
        let result = Session::resume_from_dir("does-not-exist", std::path::Path::new("/tmp"));
        assert!(result.is_err());
    }

    #[test]
    fn derive_title_behavior() {
        assert_eq!(derive_title("  hello    world  "), "hello world");
        assert_eq!(derive_title(""), "");
        let long = "x".repeat(100);
        let t = derive_title(&long);
        assert_eq!(t.chars().count(), 61); // 60 + ellipsis
        assert!(t.ends_with('…'));
        assert_eq!(derive_title(&"y".repeat(40)), "y".repeat(40));
    }

    #[test]
    fn set_title_roundtrip_via_resume_and_list() {
        let (_dir, sdir) = setup_test_sessions_dir();
        let mut session = Session::new_in_dir("test-model-title", &sdir, None).unwrap();
        session
            .append(&Message::user(
                "first message that derives a fallback title",
            ))
            .unwrap();
        session.append(&Message::assistant("ok")).unwrap();
        let id = session.id().to_string();

        // No persisted title yet → derived from first user message.
        assert_eq!(session.title(), None);
        let (resumed, _) = Session::resume_from_dir(&id, &sdir).unwrap();
        assert_eq!(
            resumed.title(),
            Some("first message that derives a fallback title")
        );

        // Persist an explicit title; resume again → the persisted one wins.
        session.set_title("my custom title").unwrap();
        assert_eq!(session.title(), Some("my custom title"));
        let (resumed2, _) = Session::resume_from_dir(&id, &sdir).unwrap();
        assert_eq!(resumed2.title(), Some("my custom title"));

        // The latest Title entry wins.
        session.set_title("updated title").unwrap();
        let (resumed3, _) = Session::resume_from_dir(&id, &sdir).unwrap();
        assert_eq!(resumed3.title(), Some("updated title"));

        // list_all_in_dir reflects the persisted title and message count
        // excludes Meta/Title entries.
        let list = Session::list_all_in_dir(&sdir).unwrap();
        let found = list.iter().find(|s| s.id == id).unwrap();
        assert_eq!(found.title.as_deref(), Some("updated title"));
        // meta + 2 user/assistant + 2 title entries → message_count = 2
        assert_eq!(found.message_count, 2);
    }

    #[cfg(unix)]
    #[test]
    fn session_files_and_dir_are_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let (_dir, sdir) = setup_test_sessions_dir();
        let session = Session::new_in_dir("test-model-perms", &sdir, None).unwrap();
        let dir_mode = std::fs::metadata(&sdir).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700, "sessions directory should be private");
        let file_mode = std::fs::metadata(session.path())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(file_mode, 0o600, "session file should be owner-only");
    }

    #[test]
    fn validate_session_id_rejects_path_traversal_and_invalid_ids() {
        let dir = TempDir::new().unwrap();
        let sdir = dir.path().join("sessions");
        std::fs::create_dir_all(&sdir).unwrap();
        let outside = dir.path().join("outside.jsonl");
        std::fs::write(
            &outside,
            "{\"type\":\"meta\",\"model\":\"m\",\"started_at\":\"t\"}\n\
             {\"type\":\"user\",\"content\":\"outside secret\"}\n",
        )
        .unwrap();

        let long = "a".repeat(129);
        let bad_ids: Vec<&str> = vec![
            "",
            "..",
            ".",
            "../outside",
            "..\\outside",
            "a/b",
            "a\\b",
            "foo.bar",
            "abc\0def",
            long.as_str(),
        ];
        for bad in bad_ids {
            let err = Session::load_from_dir(bad, &sdir).unwrap_err();
            assert!(
                err.to_string().contains("invalid session id"),
                "load id={:?} err={}",
                bad,
                err
            );
            let err = Session::resume_from_dir(bad, &sdir)
                .err()
                .expect("invalid session id must fail");
            assert!(
                err.to_string().contains("invalid session id"),
                "resume id={:?} err={}",
                bad,
                err
            );
        }
        // The file outside the sessions directory was never touched.
        assert!(
            std::fs::read_to_string(&outside)
                .unwrap()
                .contains("outside secret")
        );

        // Named prefixes are sanitized into a valid ID.
        let named = Session::new_in_dir("m", &sdir, Some("../evil name")).unwrap();
        assert!(
            named
                .id()
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
            "id={}",
            named.id()
        );
        assert!(Session::load_from_dir(named.id(), &sdir).is_ok());
    }

    #[test]
    fn load_ignores_torn_final_line() {
        use std::io::Write;
        let (_dir, sdir) = setup_test_sessions_dir();
        let mut session = Session::new_in_dir("m", &sdir, None).unwrap();
        session.append(&Message::user("hello")).unwrap();
        session.append(&Message::assistant("hi")).unwrap();
        let id = session.id().to_string();
        let path = session.path().clone();
        drop(session);

        // Simulate a crash mid-append (partial JSON, no trailing newline).
        {
            let mut f = OpenOptions::new().append(true).open(&path).unwrap();
            f.write_all(br#"{"type":"user","content":"tor"#).unwrap();
        }

        let entries = Session::load_from_dir(&id, &sdir).unwrap();
        assert_eq!(entries.len(), 3); // meta + user + assistant
        let messages = Session::entries_to_messages(&entries);
        assert_eq!(messages.len(), 2);
        assert!(!messages.iter().any(|m| m.content.as_deref() == Some("tor")));
    }

    #[test]
    fn load_errors_on_corrupt_middle_line_without_leaking_content() {
        let (_dir, sdir) = setup_test_sessions_dir();
        std::fs::create_dir_all(&sdir).unwrap();
        let path = sdir.join("corrupt.jsonl");
        let content = concat!(
            "{\"type\":\"meta\",\"model\":\"m\",\"started_at\":\"t\"}\n",
            "{\"type\":\"user\",\"content\":\"SUPER_SECRET_LEAK\" broken\n",
            "{\"type\":\"assistant\",\"content\":\"ok\"}\n",
        );
        std::fs::write(&path, content).unwrap();

        let err = Session::load_from_dir("corrupt", &sdir).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("line 2"), "err: {}", msg);
        assert!(!msg.contains("SUPER_SECRET_LEAK"), "leaked: {}", msg);
    }

    #[test]
    fn resume_repairs_torn_final_line_and_appends_cleanly() {
        use std::io::Write;
        let (_dir, sdir) = setup_test_sessions_dir();
        let mut session = Session::new_in_dir("m", &sdir, None).unwrap();
        session.append(&Message::user("hello")).unwrap();
        let id = session.id().to_string();
        let path = session.path().clone();
        drop(session);

        {
            let mut f = OpenOptions::new().append(true).open(&path).unwrap();
            f.write_all(br#"{"type":"assistant","content":"partial"#)
                .unwrap();
        }

        let (mut resumed, entries) = Session::resume_from_dir(&id, &sdir).unwrap();
        assert_eq!(entries.len(), 2);
        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(!raw.contains("partial"));
        assert!(raw.ends_with('\n'));

        resumed.append(&Message::assistant("done")).unwrap();
        let reloaded = Session::load_from_dir(&id, &sdir).unwrap();
        assert_eq!(reloaded.len(), 3);
        assert!(
            matches!(reloaded.last(), Some(SessionEntry::Assistant { content }) if content == "done")
        );
        assert!(reloaded.iter().all(|e| serde_json::to_string(e).is_ok()));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
    }

    #[test]
    fn resume_adds_missing_trailing_newline() {
        let (_dir, sdir) = setup_test_sessions_dir();
        std::fs::create_dir_all(&sdir).unwrap();
        let path = sdir.join("nonewline.jsonl");
        let content = "{\"type\":\"meta\",\"model\":\"m\",\"started_at\":\"t\"}\n\
                       {\"type\":\"user\",\"content\":\"hello\"}";
        std::fs::write(&path, content).unwrap();

        let (mut resumed, entries) = Session::resume_from_dir("nonewline", &sdir).unwrap();
        assert_eq!(entries.len(), 2);
        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(raw.ends_with('\n'));
        assert_eq!(raw.matches("hello").count(), 1);

        resumed.append(&Message::assistant("ok")).unwrap();
        let reloaded = Session::load_from_dir("nonewline", &sdir).unwrap();
        assert_eq!(reloaded.len(), 3);
    }

    #[test]
    fn truncate_from_last_user_retry_keeps_last_user() {
        let (_dir, sdir) = setup_test_sessions_dir();
        let mut session = Session::new_in_dir("m", &sdir, None).unwrap();
        session.append(&Message::user("u1")).unwrap();
        session.append(&Message::assistant("a1")).unwrap();
        session.append(&Message::user("u2")).unwrap();
        session.append(&Message::assistant("a2")).unwrap();
        session.set_title("keep me").unwrap();
        let id = session.id().to_string();
        let path = session.path().clone();

        assert!(session.truncate_from_last_user(false).unwrap());
        let entries = Session::load_from_dir(&id, &sdir).unwrap();
        // meta + u1 + a1 + u2 + title (a2 removed, title preserved)
        assert_eq!(entries.len(), 5);
        assert!(
            matches!(entries.last(), Some(SessionEntry::Title { title }) if title == "keep me")
        );
        assert_eq!(session.message_count(), 3);
        assert_eq!(session.title(), Some("keep me"));
        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(raw.ends_with('\n'));

        // The reopened append handle writes valid lines after the rewrite.
        session.append(&Message::assistant("a2-retry")).unwrap();
        let entries = Session::load_from_dir(&id, &sdir).unwrap();
        assert_eq!(entries.len(), 6);
        assert!(
            matches!(entries.last(), Some(SessionEntry::Assistant { content }) if content == "a2-retry")
        );
    }

    #[test]
    fn truncate_from_last_user_undo_removes_last_user() {
        let (_dir, sdir) = setup_test_sessions_dir();
        let mut session = Session::new_in_dir("m", &sdir, None).unwrap();
        session.append(&Message::user("u1")).unwrap();
        session.append(&Message::assistant("a1")).unwrap();
        session.append(&Message::user("u2")).unwrap();
        session.append(&Message::assistant("a2")).unwrap();
        session.set_title("t").unwrap();
        let id = session.id().to_string();

        assert!(session.truncate_from_last_user(true).unwrap());
        let entries = Session::load_from_dir(&id, &sdir).unwrap();
        // meta + u1 + a1 + title
        assert_eq!(entries.len(), 4);
        assert!(matches!(entries.last(), Some(SessionEntry::Title { title }) if title == "t"));
        assert_eq!(session.message_count(), 2);
        assert_eq!(session.title(), Some("t"));

        // No user entries left after a second undo removes u1? Meta/title only.
        assert!(session.truncate_from_last_user(true).unwrap());
        let entries = Session::load_from_dir(&id, &sdir).unwrap();
        // meta + title only (last user was u1 at index 1; cut removes u1/a1)
        assert_eq!(entries.len(), 2);
        assert_eq!(session.message_count(), 0);

        // With no user entries at all, truncation is a no-op.
        let mut empty = Session::new_in_dir("m", &sdir, None).unwrap();
        assert!(!empty.truncate_from_last_user(true).unwrap());
        assert!(!empty.truncate_from_last_user(false).unwrap());
    }

    #[test]
    fn entries_to_messages_repairs_interrupted_tool_calls() {
        let entries = vec![
            SessionEntry::User {
                content: "go".into(),
            },
            SessionEntry::ToolCall {
                id: "a".into(),
                name: "read_file".into(),
                arguments: "{}".into(),
            },
            SessionEntry::ToolCall {
                id: "b".into(),
                name: "list_directory".into(),
                arguments: "{}".into(),
            },
            SessionEntry::ToolResult {
                id: "a".into(),
                content: "ok a".into(),
            },
            SessionEntry::User {
                content: "next".into(),
            },
        ];
        let messages = Session::entries_to_messages(&entries);
        assert_eq!(messages.len(), 5);
        assert_eq!(messages[0].role, "user");
        assert_eq!(messages[1].role, "assistant");
        assert_eq!(messages[1].tool_calls.as_ref().unwrap().len(), 2);
        assert_eq!(messages[2].role, "tool");
        assert_eq!(messages[2].tool_call_id.as_deref(), Some("a"));
        assert_eq!(messages[2].content.as_deref(), Some("ok a"));
        assert_eq!(messages[3].role, "tool");
        assert_eq!(messages[3].tool_call_id.as_deref(), Some("b"));
        assert_eq!(
            messages[3].content.as_deref(),
            Some("Error: tool call interrupted")
        );
        assert_eq!(messages[4].role, "user");
        assert_eq!(messages[4].content.as_deref(), Some("next"));
    }

    #[test]
    fn entries_to_messages_does_not_duplicate_existing_tool_results() {
        let entries = vec![
            SessionEntry::ToolCall {
                id: "a".into(),
                name: "read_file".into(),
                arguments: "{}".into(),
            },
            SessionEntry::ToolCall {
                id: "b".into(),
                name: "read_file".into(),
                arguments: "{}".into(),
            },
            SessionEntry::ToolResult {
                id: "a".into(),
                content: "result a".into(),
            },
            SessionEntry::ToolResult {
                id: "b".into(),
                content: "result b".into(),
            },
            SessionEntry::Assistant {
                content: "done".into(),
            },
        ];
        let messages = Session::entries_to_messages(&entries);
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[0].role, "assistant");
        assert_eq!(messages[1].tool_call_id.as_deref(), Some("a"));
        assert_eq!(messages[1].content.as_deref(), Some("result a"));
        assert_eq!(messages[2].tool_call_id.as_deref(), Some("b"));
        assert_eq!(messages[2].content.as_deref(), Some("result b"));
        assert_eq!(messages[3].role, "assistant");
        assert_eq!(messages[3].content.as_deref(), Some("done"));
        assert!(
            !messages
                .iter()
                .any(|m| m.content.as_deref() == Some("Error: tool call interrupted"))
        );
    }

    #[test]
    fn load_and_resume_ignore_torn_multibyte_final_line() {
        use std::io::Write;
        let (_dir, sdir) = setup_test_sessions_dir();
        let mut session = Session::new_in_dir("m", &sdir, None).unwrap();
        session.append(&Message::user("hello")).unwrap();
        let id = session.id().to_string();
        let path = session.path().clone();
        drop(session);

        // Simulate a crash mid-append that cuts the multibyte UTF-8 sequence
        // for "é" (0xC3 0xA9) after its first byte, leaving invalid UTF-8.
        {
            let mut f = OpenOptions::new().append(true).open(&path).unwrap();
            f.write_all(b"{\"type\":\"assistant\",\"content\":\"caf\xc3")
                .unwrap();
        }
        assert!(std::str::from_utf8(&std::fs::read(&path).unwrap()).is_err());

        // Load tolerates the torn final line despite the invalid UTF-8.
        let entries = Session::load_from_dir(&id, &sdir).unwrap();
        assert_eq!(entries.len(), 2); // meta + user
        let messages = Session::entries_to_messages(&entries);
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].content.as_deref(), Some("hello"));

        // Resume truncates the torn bytes and appends cleanly.
        let (mut resumed, entries) = Session::resume_from_dir(&id, &sdir).unwrap();
        assert_eq!(entries.len(), 2);
        let raw = std::fs::read(&path).unwrap();
        assert!(
            std::str::from_utf8(&raw).is_ok(),
            "repaired file must be valid UTF-8"
        );
        assert!(raw.ends_with(b"\n"));
        assert!(!raw.windows(3).any(|w| w == &b"caf"[..]));

        resumed.append(&Message::assistant("café 你好")).unwrap();
        let reloaded = Session::load_from_dir(&id, &sdir).unwrap();
        assert_eq!(reloaded.len(), 3);
        assert!(
            matches!(reloaded.last(), Some(SessionEntry::Assistant { content }) if content == "café 你好")
        );
    }

    #[test]
    fn load_errors_on_invalid_utf8_middle_line_with_line_number_only() {
        let (_dir, sdir) = setup_test_sessions_dir();
        std::fs::create_dir_all(&sdir).unwrap();
        let path = sdir.join("badutf8.jsonl");
        let mut content = Vec::new();
        content.extend_from_slice(b"{\"type\":\"meta\",\"model\":\"m\",\"started_at\":\"t\"}\n");
        content.extend_from_slice(b"{\"type\":\"user\",\"content\":\"SECRET");
        content.push(0xff);
        content.extend_from_slice(b"\"}\n");
        content.extend_from_slice(b"{\"type\":\"assistant\",\"content\":\"ok\"}\n");
        std::fs::write(&path, content).unwrap();

        let err = Session::load_from_dir("badutf8", &sdir).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("line 2"), "err: {}", msg);
        assert!(!msg.contains("SECRET"), "leaked: {}", msg);
    }

    #[test]
    fn entries_to_messages_handles_duplicate_and_orphan_tool_results() {
        let entries = vec![
            SessionEntry::ToolCall {
                id: "a".into(),
                name: "read_file".into(),
                arguments: "{}".into(),
            },
            SessionEntry::ToolCall {
                id: "b".into(),
                name: "list_directory".into(),
                arguments: "{}".into(),
            },
            SessionEntry::ToolResult {
                id: "b".into(),
                content: "result b".into(),
            },
            SessionEntry::ToolResult {
                id: "a".into(),
                content: "result a".into(),
            },
            SessionEntry::ToolResult {
                id: "b".into(),
                content: "duplicate b".into(),
            },
            SessionEntry::ToolResult {
                id: "orphan".into(),
                content: "stray".into(),
            },
            SessionEntry::Assistant {
                content: "done".into(),
            },
        ];
        let messages = Session::entries_to_messages(&entries);
        assert_eq!(messages.len(), 5);
        assert_eq!(messages[0].role, "assistant");
        // Results are emitted in tool_call order: a then b.
        assert_eq!(messages[1].role, "tool");
        assert_eq!(messages[1].tool_call_id.as_deref(), Some("a"));
        assert_eq!(messages[1].content.as_deref(), Some("result a"));
        assert_eq!(messages[2].role, "tool");
        assert_eq!(messages[2].tool_call_id.as_deref(), Some("b"));
        assert_eq!(messages[2].content.as_deref(), Some("result b"));
        // Duplicate result for b is dropped; orphan becomes a user note after
        // the tool block (never an invalid standalone `tool` role entry).
        assert_eq!(messages[3].role, "user");
        assert_eq!(
            messages[3].content.as_deref(),
            Some("[orphan tool result orphan]: stray")
        );
        assert_eq!(messages[4].role, "assistant");
        assert_eq!(messages[4].content.as_deref(), Some("done"));
        assert!(
            !messages
                .iter()
                .any(|m| m.content.as_deref() == Some("duplicate b"))
        );
        assert_eq!(
            messages
                .iter()
                .filter(|m| m.role == "tool" && m.tool_call_id.as_deref() == Some("b"))
                .count(),
            1
        );
    }

    #[test]
    fn entries_to_messages_converts_top_level_orphan_tool_result() {
        let entries = vec![
            SessionEntry::User {
                content: "hi".into(),
            },
            SessionEntry::ToolResult {
                id: "loose".into(),
                content: "stray".into(),
            },
        ];
        let messages = Session::entries_to_messages(&entries);
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, "user");
        assert_eq!(messages[1].role, "user");
        assert_eq!(
            messages[1].content.as_deref(),
            Some("[orphan tool result loose]: stray")
        );
        assert!(messages.iter().all(|m| m.role != "tool"));
    }
}
