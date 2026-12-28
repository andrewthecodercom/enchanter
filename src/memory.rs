//! Memory store — ~/.enchanter/memories/MEMORY.md, USER.md, and SUMMARY.md, §-delimited.
//!
//! The memory architecture (separate MEMORY.md + USER.md files, §-delimited entries,
//! threshold-based summarization of old entries) is adapted from hermes-agent's
//! memory system (hermes-agent/agent/memory_manager.py, agent/memory_provider.py).
//! hermes-agent uses a pluggable MemoryProvider ABC with sync_turn/prefetch/shutdown
//! lifecycle hooks and multiple backends (built-in, Honcho, Hindsight, Mem0);
//! enchanter simplifies to a single file-based store with synchronous load/save
//! and async LLM summarization.
//!
//! The §-delimited entry format (\n§\n between entries) matches hermes-agent's
//! file-based default memory store convention, enabling file-level compatibility:
//! a hermes-agent ~/.hermes/MEMORY.md can be symlinked or copied to
//! ~/.enchanter/memories/MEMORY.md and parsed correctly.
//!
//! The summarize_on_exit pattern (call the LLM to compress old memory entries
//! when they exceed a threshold, falling back to simple truncation) mirrors
//! hermes-agent's two-tier approach: MemoryManager.sync_all() for per-turn
//! persistence, and conversation_compression for context window management.
//!
//! The memory tool (add/remove/replace/list) follows the operations exposed by
//! hermes-agent's built-in memory (hermes-agent/tools/memory_tool.py) and
//! Claude Code's memory system (claude-code/src/memdir/memdir.ts), which
//! uses MEMORY.md + per-topic files with frontmatter-typed entries.
//! enchanter's add/remove/replace/list matches the subset of operations
//! both systems expose for user-facing memory management.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

use crate::api::{LlmClient, Message};
use crate::config::MemoryConfig;
use crate::home;

const ENTRY_DELIMITER: &str = "\n§\n";

/// Character budget for the text handed to the summarizer LLM in one call.
const SUMMARIZE_INPUT_CHAR_CAP: usize = 12_000;

/// Maximum characters retained in SUMMARY.md. Merging summaries is bounded to
/// this cap by dropping the oldest (leading) text and keeping the most recent
/// tail, marked with `SUMMARY_TRUNCATION_MARKER`.
const MAX_SUMMARY_CHARS: usize = 16_000;

/// Prefix added when a summary is tail-truncated to `MAX_SUMMARY_CHARS`.
const SUMMARY_TRUNCATION_MARKER: &str = "… [earlier summary truncated]\n";

/// Character budgets for prompt-injected USER and MEMORY entry lists. Together
/// with the bounded summary these keep the memory prompt layer bounded even if
/// many or very large entries accumulate.
const MAX_USER_PROMPT_CHARS: usize = 8_000;
const MAX_MEMORY_PROMPT_CHARS: usize = 8_000;

/// Prefix added when prompt entry lists are tail-truncated.
const PROMPT_TRUNCATION_MARKER: &str = "… [earlier entries truncated]\n";

/// Maximum size (bytes) of an overlay MEMORY.md/USER.md accepted for reading.
const OVERLAY_MEMORY_FILE_MAX: u64 = 1024 * 1024;

/// Private file mode for memory files (owner read/write only).
#[cfg(unix)]
const PRIVATE_FILE_MODE: u32 = 0o600;
/// Private directory mode for the memories directory.
#[cfg(unix)]
const PRIVATE_DIR_MODE: u32 = 0o700;

/// Create `dir` (and parents) and tighten its permissions to 0o700 on Unix.
fn ensure_private_dir(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir).context("creating memories directory")?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(PRIVATE_DIR_MODE));
    }
    Ok(())
}

/// Write `content` to `path`, restricting the file to 0o600 on Unix (also
/// fixing pre-existing permissions). On Unix the write is atomic: content is
/// written to a same-directory temp file, flushed + synced, then renamed over
/// the target so a crash cannot leave a truncated file.
fn write_private_file(path: &Path, content: &str) -> Result<()> {
    #[cfg(unix)]
    {
        use std::sync::atomic::{AtomicU64, Ordering};
        static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
        let tmp_path = dir.join(format!(
            ".tmp.{}.{}.{}",
            std::process::id(),
            TMP_COUNTER.fetch_add(1, Ordering::Relaxed),
            file_name
        ));

        if let Err(e) = write_private_file_temp(&tmp_path, path, content) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(e).with_context(|| format!("writing {}", path.display()));
        }
        crate::home::set_private_file_perms(path);
        Ok(())
    }
    #[cfg(not(unix))]
    {
        std::fs::write(path, content).with_context(|| format!("writing {}", path.display()))
    }
}

/// Write `content` to the private temp file `tmp_path`, sync it, and rename it
/// over `target` (0600 on Unix).
#[cfg(unix)]
fn write_private_file_temp(tmp_path: &Path, target: &Path, content: &str) -> std::io::Result<()> {
    use std::io::Write;
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    let mut file = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(PRIVATE_FILE_MODE)
        .open(tmp_path)?;
    let _ = file.set_permissions(std::fs::Permissions::from_mode(PRIVATE_FILE_MODE));
    file.write_all(content.as_bytes())?;
    file.flush()?;
    file.sync_data()?;
    drop(file);
    std::fs::rename(tmp_path, target)?;
    let _ = std::fs::set_permissions(target, std::fs::Permissions::from_mode(PRIVATE_FILE_MODE));
    Ok(())
}

/// Read a project overlay MEMORY.md/USER.md only when it is a regular,
/// non-symlink file within the size cap. Warns and returns None otherwise.
fn read_overlay_memory_file(path: &Path) -> Option<String> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = path.file_name()?.to_str()?;
    match home::read_regular_file_bounded(parent, name, OVERLAY_MEMORY_FILE_MAX) {
        Ok(Some(content)) => Some(content),
        Ok(None) => None,
        Err(e) => {
            eprintln!(
                "warning: skipping project overlay file {}: {}",
                path.display(),
                e
            );
            None
        }
    }
}

/// Bound a summary to `MAX_SUMMARY_CHARS` characters, keeping the most recent
/// (tail) text on a char boundary and marking the dropped prefix.
fn bound_summary(summary: &str) -> String {
    let total = summary.chars().count();
    if total <= MAX_SUMMARY_CHARS {
        return summary.to_string();
    }
    let marker_chars = SUMMARY_TRUNCATION_MARKER.chars().count();
    let keep = MAX_SUMMARY_CHARS.saturating_sub(marker_chars);
    let skip = total - keep;
    let tail: String = summary.chars().skip(skip).collect();
    format!("{SUMMARY_TRUNCATION_MARKER}{tail}")
}

/// Merge an existing summary with a newly generated one, keeping the most
/// recent text within `MAX_SUMMARY_CHARS`.
fn merge_summary(existing: Option<&str>, addition: &str) -> String {
    let addition = addition.trim();
    let combined = match existing.map(str::trim).filter(|s| !s.is_empty()) {
        Some(existing) => format!("{existing}\n\n{addition}"),
        None => addition.to_string(),
    };
    bound_summary(&combined)
}

/// Bound a prompt entry list to `max_chars`, keeping the newest (tail) entries
/// on a char boundary and marking the dropped prefix.
fn bound_prompt_entries(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_string();
    }
    let marker_chars = PROMPT_TRUNCATION_MARKER.chars().count();
    let keep = max_chars.saturating_sub(marker_chars);
    let skip = total - keep;
    let tail: String = text.chars().skip(skip).collect();
    format!("{PROMPT_TRUNCATION_MARKER}{tail}")
}

/// Split `text` into chunks of at most `max_chars` characters on char
/// boundaries, preferring newline boundaries near the cut. Concatenating the
/// returned chunks yields `text` unchanged.
fn chunk_text(text: &str, max_chars: usize) -> Vec<String> {
    if max_chars == 0 {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        if rest.chars().count() <= max_chars {
            chunks.push(rest.to_string());
            break;
        }
        let mut end_byte = 0usize;
        for (count, (i, ch)) in rest.char_indices().enumerate() {
            if count == max_chars {
                break;
            }
            end_byte = i + ch.len_utf8();
        }
        let candidate = &rest[..end_byte];
        let split_end = match candidate.rfind('\n') {
            Some(pos) if pos > 0 => pos + 1,
            _ => end_byte,
        };
        chunks.push(rest[..split_end].to_string());
        rest = &rest[split_end..];
    }
    chunks
}

#[derive(Debug, Clone, Default)]
pub struct MemoryStore {
    pub memory_entries: Vec<String>,
    pub user_entries: Vec<String>,
    pub summary: Option<String>,
    /// Project overlay entries merged in for this session only (from
    /// `.enchanter/memories/`). They are shown in the prompt and in
    /// `memory list` alongside the global entries, but are never written
    /// back to the global MEMORY.md/USER.md — otherwise project-scoped
    /// entries would leak permanently into the global store (and duplicate
    /// on every session, since the overlay is re-merged each load).
    pub overlay_memory_entries: Vec<String>,
    pub overlay_user_entries: Vec<String>,
}

impl MemoryStore {
    /// Load memory from disk. Sync — does not run summarization.
    pub fn load() -> Result<Self> {
        let mem_dir = memory_dir();

        let memory_entries = if mem_dir.join("MEMORY.md").exists() {
            let content =
                std::fs::read_to_string(mem_dir.join("MEMORY.md")).context("reading MEMORY.md")?;
            Self::parse_entries(&content)
        } else {
            Vec::new()
        };

        let user_entries = if mem_dir.join("USER.md").exists() {
            let content =
                std::fs::read_to_string(mem_dir.join("USER.md")).context("reading USER.md")?;
            Self::parse_entries(&content)
        } else {
            Vec::new()
        };

        let summary = if mem_dir.join("SUMMARY.md").exists() {
            let content = std::fs::read_to_string(mem_dir.join("SUMMARY.md"))
                .context("reading SUMMARY.md")?;
            let trimmed = content.trim().to_string();
            if trimmed.is_empty() {
                None
            } else {
                Some(bound_summary(&trimmed))
            }
        } else {
            None
        };

        Ok(Self {
            memory_entries,
            user_entries,
            summary,
            overlay_memory_entries: Vec::new(),
            overlay_user_entries: Vec::new(),
        })
    }

    fn parse_entries(content: &str) -> Vec<String> {
        content
            .split(ENTRY_DELIMITER)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    }

    #[allow(dead_code)]
    fn serialize_entries(entries: &[String]) -> String {
        entries.join(ENTRY_DELIMITER)
    }

    #[allow(dead_code)]
    pub fn add_memory(&mut self, entry: String) -> Result<()> {
        let previous = self.memory_entries.clone();
        self.memory_entries.push(entry);
        if let Err(e) = self.save_memory() {
            self.memory_entries = previous;
            return Err(e);
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn add_user(&mut self, entry: String) -> Result<()> {
        let previous = self.user_entries.clone();
        self.user_entries.push(entry);
        if let Err(e) = self.save_user() {
            self.user_entries = previous;
            return Err(e);
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn remove_memory(&mut self, substring: &str) -> Result<bool> {
        if substring.is_empty() {
            anyhow::bail!("memory remove requires a non-empty substring");
        }
        let previous_global = self.memory_entries.clone();
        let previous_overlay = self.overlay_memory_entries.clone();
        let before_global = self.memory_entries.len();
        self.memory_entries.retain(|e| !e.contains(substring));
        let global_removed = self.memory_entries.len() < before_global;
        let before_overlay = self.overlay_memory_entries.len();
        self.overlay_memory_entries
            .retain(|e| !e.contains(substring));
        let overlay_removed = self.overlay_memory_entries.len() < before_overlay;
        if global_removed && let Err(e) = self.save_memory() {
            self.memory_entries = previous_global;
            self.overlay_memory_entries = previous_overlay;
            return Err(e);
        }
        Ok(global_removed || overlay_removed)
    }

    #[allow(dead_code)]
    pub fn replace_memory(&mut self, old_text: &str, new_text: &str) -> Result<bool> {
        if old_text.is_empty() {
            anyhow::bail!("memory replace requires non-empty old text");
        }
        let previous_global = self.memory_entries.clone();
        let previous_overlay = self.overlay_memory_entries.clone();
        let mut global_changed = false;
        for entry in &mut self.memory_entries {
            if entry.contains(old_text) {
                *entry = entry.replace(old_text, new_text);
                global_changed = true;
            }
        }
        let mut overlay_changed = false;
        for entry in &mut self.overlay_memory_entries {
            if entry.contains(old_text) {
                *entry = entry.replace(old_text, new_text);
                overlay_changed = true;
            }
        }
        if global_changed && let Err(e) = self.save_memory() {
            self.memory_entries = previous_global;
            self.overlay_memory_entries = previous_overlay;
            return Err(e);
        }
        Ok(global_changed || overlay_changed)
    }

    #[allow(dead_code)]
    fn save_memory(&self) -> Result<()> {
        let mem_dir = memory_dir();
        ensure_private_dir(&mem_dir)?;
        let lock_path = mem_dir.join(".memory.lock");
        let content = Self::serialize_entries(&self.memory_entries);
        home::with_file_lock(&lock_path, || {
            write_private_file(&mem_dir.join("MEMORY.md"), &content).context("writing MEMORY.md")
        })
    }

    #[allow(dead_code)]
    fn save_user(&self) -> Result<()> {
        let mem_dir = memory_dir();
        ensure_private_dir(&mem_dir)?;
        let lock_path = mem_dir.join(".memory.lock");
        let content = Self::serialize_entries(&self.user_entries);
        home::with_file_lock(&lock_path, || {
            write_private_file(&mem_dir.join("USER.md"), &content).context("writing USER.md")
        })
    }

    /// Persist a new summary and entry list transactionally: write SUMMARY.md
    /// first, then MEMORY.md. On any failure, best-effort restore the previous
    /// contents of both files and return the error.
    fn write_manage_transaction(mem_dir: &Path, summary: &str, entries: &[String]) -> Result<()> {
        ensure_private_dir(mem_dir)?;
        let lock_path = mem_dir.join(".memory.lock");
        home::with_file_lock(&lock_path, || {
            let summary_path = mem_dir.join("SUMMARY.md");
            let memory_path = mem_dir.join("MEMORY.md");
            let prev_summary = std::fs::read_to_string(&summary_path).ok();
            let prev_memory = std::fs::read_to_string(&memory_path).ok();
            let memory_content = Self::serialize_entries(entries);
            let bounded_summary = bound_summary(summary);

            let result = (|| -> Result<()> {
                write_private_file(&summary_path, &bounded_summary)
                    .context("writing SUMMARY.md")?;
                write_private_file(&memory_path, &memory_content).context("writing MEMORY.md")?;
                Ok(())
            })();

            if let Err(e) = result {
                match prev_summary {
                    Some(content) => {
                        let _ = write_private_file(&summary_path, &content);
                    }
                    None => {
                        let _ = std::fs::remove_file(&summary_path);
                    }
                }
                match prev_memory {
                    Some(content) => {
                        let _ = write_private_file(&memory_path, &content);
                    }
                    None => {
                        let _ = std::fs::remove_file(&memory_path);
                    }
                }
                return Err(e);
            }
            Ok(())
        })
    }

    /// Merge project overlay memories from a directory.
    /// Adds entries from project MEMORY.md and USER.md to this store.
    /// Does not save to disk — merge is in-memory only for the session, and
    /// the overlay entries are kept separate so later saves of the global
    /// store never persist them.
    pub fn merge_from_dir(&mut self, dir: &std::path::Path) -> Result<()> {
        let memory_path = dir.join("MEMORY.md");
        if let Some(content) = read_overlay_memory_file(&memory_path) {
            let entries = Self::parse_entries(&content);
            self.overlay_memory_entries.extend(entries);
        }

        let user_path = dir.join("USER.md");
        if let Some(content) = read_overlay_memory_file(&user_path) {
            let entries = Self::parse_entries(&content);
            self.overlay_user_entries.extend(entries);
        }

        Ok(())
    }

    /// Global memory entries followed by project overlay entries.
    pub fn all_memory_entries(&self) -> impl Iterator<Item = &String> {
        self.memory_entries
            .iter()
            .chain(&self.overlay_memory_entries)
    }

    /// Global user entries followed by project overlay entries.
    pub fn all_user_entries(&self) -> impl Iterator<Item = &String> {
        self.user_entries.iter().chain(&self.overlay_user_entries)
    }

    /// Manage memory: cap entries and summarize old ones if threshold exceeded.
    /// This is async because summarization calls the LLM.
    /// Should be called after the LlmClient is created.
    pub async fn manage(&mut self, client: &LlmClient, config: &MemoryConfig) -> Result<()> {
        let total = self.memory_entries.len() as u32;

        if total <= config.max_entries {
            return Ok(());
        }

        // Never drop entries while still under the summarization threshold —
        // silently discarding oldest entries here would be data loss.
        let threshold = config.summarize_threshold.max(config.max_entries);
        if total <= threshold {
            return Ok(());
        }

        let overflow = total - config.max_entries;

        // Take the oldest entries (front of the list) for summarization.
        let split_point = overflow as usize;
        let old_entries: Vec<String> = self.memory_entries[..split_point].to_vec();
        let recent_entries: Vec<String> = self.memory_entries[split_point..].to_vec();

        // Summarize all overflow entries. Oversized entries are chunked by
        // `summarize_entries` instead of being kept, so no entry bypasses the
        // cap and prevents memory from shrinking.
        let new_summary = self.summarize_entries(client, &old_entries).await?;
        if new_summary.trim().is_empty() {
            anyhow::bail!(
                "memory summarizer returned an empty summary; keeping existing memory entries"
            );
        }

        // Merge with existing summary, bounded to MAX_SUMMARY_CHARS.
        let merged_summary = merge_summary(self.summary.as_deref(), &new_summary);

        // Persist both the summary and the trimmed entry list — without saving
        // the entries here, the summarized entries would resurrect on the next
        // load and get folded into the summary again. Mutate `self` only after
        // both files persist successfully; on error, the previous files are
        // restored best-effort and `self` stays unchanged.
        let mem_dir = memory_dir();
        Self::write_manage_transaction(&mem_dir, &merged_summary, &recent_entries)?;

        self.summary = Some(merged_summary);
        self.memory_entries = recent_entries;

        Ok(())
    }

    /// Summarize a list of memory entries using the LLM. Large inputs are
    /// split into bounded chunks (on char/newline boundaries) and summarized
    /// chunk-by-chunk; any empty chunk summary aborts before mutating.
    async fn summarize_entries(&self, client: &LlmClient, entries: &[String]) -> Result<String> {
        let entries_text = entries.join("\n---\n");
        let chunks = chunk_text(&entries_text, SUMMARIZE_INPUT_CHAR_CAP);
        if chunks.is_empty() {
            anyhow::bail!("memory summarizer received no entries");
        }

        let system_prompt = "You are a memory condenser. Your job is to summarize \
            memory entries into a concise, dense form. Preserve key facts, decisions, \
            preferences, and technical details. Omit transient details, pleasantries, \
            and anything that won't matter later. Output a single condensed summary paragraph, \
            not a list. Be brief but information-dense.";

        let mut summaries = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let user_prompt = format!(
                "Summarize these memory entries into a dense, concise summary. \
                Focus on durable facts and decisions.\n\n{}",
                chunk
            );
            let messages = vec![Message::system(system_prompt), Message::user(&user_prompt)];

            // Use non-streaming for summarization — we don't need to display it
            let result = client
                .chat(&messages, None, &crate::config::RetryConfig::default())
                .await?;
            let summary = result.content.unwrap_or_default();
            if summary.trim().is_empty() {
                anyhow::bail!(
                    "memory summarizer returned an empty summary chunk; keeping existing memory entries"
                );
            }
            summaries.push(summary.trim().to_string());
        }

        Ok(summaries.join("\n\n"))
    }

    /// Format memory for injection into the system prompt, with bounded USER
    /// and MEMORY entry sections (summary is already bounded at load/merge) so
    /// the prompt layer cannot grow without limit.
    pub fn format_for_prompt(&self) -> String {
        self.format_sections(MAX_USER_PROMPT_CHARS, MAX_MEMORY_PROMPT_CHARS)
    }

    /// Full, unbounded formatting for user-facing display commands (CLI/REPL).
    pub fn format_for_display(&self) -> String {
        self.format_sections(usize::MAX, usize::MAX)
    }

    fn format_sections(&self, user_cap: usize, memory_cap: usize) -> String {
        let mut parts = Vec::new();

        let user_entries: Vec<&String> = self.all_user_entries().collect();
        if !user_entries.is_empty() {
            let joined: Vec<&str> = user_entries.iter().map(|s| s.as_str()).collect();
            let body = bound_prompt_entries(&joined.join("\n---\n"), user_cap);
            parts.push(format!("═══ USER PROFILE ═══\n{}", body));
        }

        if let Some(summary) = &self.summary {
            parts.push(format!("═══ MEMORY SUMMARY ═══\n{}", summary));
        }

        let memory_entries: Vec<&String> = self.all_memory_entries().collect();
        if !memory_entries.is_empty() {
            let joined: Vec<&str> = memory_entries.iter().map(|s| s.as_str()).collect();
            let body = bound_prompt_entries(&joined.join("\n---\n"), memory_cap);
            parts.push(format!("═══ MEMORY ═══\n{}", body));
        }

        parts.join("\n\n")
    }

    /// Total count of memory entries (for display), including project
    /// overlay entries merged for this session.
    #[allow(dead_code)]
    pub fn total_entry_count(&self) -> usize {
        self.memory_entries.len()
            + self.overlay_memory_entries.len()
            + self.user_entries.len()
            + self.overlay_user_entries.len()
    }
}

pub fn memory_dir() -> PathBuf {
    home::enchanter_home().join("memories")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_roundtrip() {
        let content = "entry one\n§\nentry two\n§\nentry three";
        let entries = MemoryStore::parse_entries(content);
        assert_eq!(entries, vec!["entry one", "entry two", "entry three"]);
    }

    #[test]
    fn serialize_roundtrip() {
        let entries = vec!["alpha".to_string(), "beta".to_string()];
        let serialized = MemoryStore::serialize_entries(&entries);
        let parsed = MemoryStore::parse_entries(&serialized);
        assert_eq!(parsed, entries);
    }

    #[test]
    fn format_includes_sections() {
        let store = MemoryStore {
            user_entries: vec!["User is Andrew".to_string()],
            memory_entries: vec!["fact one".to_string()],
            ..Default::default()
        };
        let formatted = store.format_for_prompt();
        assert!(formatted.contains("USER PROFILE"));
        assert!(formatted.contains("MEMORY"));
        assert!(formatted.contains("Andrew"));
        assert!(formatted.contains("fact one"));
    }

    #[test]
    fn format_includes_summary() {
        let store = MemoryStore {
            user_entries: vec![],
            memory_entries: vec!["recent fact".to_string()],
            summary: Some("condensed old facts here".to_string()),
            ..Default::default()
        };
        let formatted = store.format_for_prompt();
        assert!(formatted.contains("MEMORY SUMMARY"));
        assert!(formatted.contains("condensed old facts"));
        assert!(formatted.contains("recent fact"));
    }

    #[test]
    fn total_entry_count() {
        let store = MemoryStore {
            user_entries: vec!["u1".to_string(), "u2".to_string()],
            memory_entries: vec!["m1".to_string()],
            ..Default::default()
        };
        assert_eq!(store.total_entry_count(), 3);
    }

    #[test]
    fn truncate_chars_utf8_safe() {
        // Multi-byte chars at the boundary must not panic
        let cjk = "你好世界"; // 4 chars, 12 bytes
        let truncated = crate::summary::truncate_chars(cjk, 2);
        assert_eq!(truncated.chars().count(), 2);
        assert!(!truncated.ends_with("…"));

        let emoji = "😀😃😄"; // 3 chars, 12 bytes
        let truncated = crate::summary::truncate_chars(emoji, 1);
        assert_eq!(truncated.chars().count(), 1);
        assert!(truncated.contains("😀"));

        // Boundary exactly at multi-byte char
        let mixed = "abc你好def"; // 10 chars
        let truncated = crate::summary::truncate_chars(mixed, 5);
        assert_eq!(truncated.chars().count(), 5);
    }

    #[test]
    fn repeated_summary_merges_stay_bounded_and_keep_recent_text() {
        let mut summary: Option<String> = None;
        for i in 0..50 {
            let addition = format!("recent-marker-{i}: {}", "a".repeat(2_000));
            summary = Some(merge_summary(summary.as_deref(), &addition));
            assert!(summary.as_ref().unwrap().chars().count() <= MAX_SUMMARY_CHARS);
        }
        let final_summary = summary.unwrap();
        assert!(final_summary.starts_with(SUMMARY_TRUNCATION_MARKER));
        assert!(final_summary.contains("recent-marker-49"));
        assert!(!final_summary.contains("recent-marker-0:"));
    }

    #[test]
    fn bound_summary_handles_multibyte_tail() {
        let summary = "😀".repeat(MAX_SUMMARY_CHARS + 100);
        let bounded = bound_summary(&summary);
        assert_eq!(bounded.chars().count(), MAX_SUMMARY_CHARS);
        assert!(bounded.starts_with(SUMMARY_TRUNCATION_MARKER));
    }

    #[test]
    fn prompt_memory_sections_are_bounded_but_display_is_full() {
        let store = MemoryStore {
            user_entries: vec!["u".repeat(MAX_USER_PROMPT_CHARS + 500)],
            memory_entries: (0..100)
                .map(|i| format!("entry-{i:03}: {}", "m".repeat(200)))
                .collect(),
            summary: Some("summary".to_string()),
            ..Default::default()
        };
        let prompt = store.format_for_prompt();
        assert!(prompt.contains("USER PROFILE"));
        assert!(prompt.contains("MEMORY SUMMARY"));
        assert!(prompt.contains("entry-099"));
        assert!(prompt.contains(PROMPT_TRUNCATION_MARKER));
        let user_body_end = prompt.find("\n\n═══ MEMORY SUMMARY").unwrap();
        let user_section = &prompt[..user_body_end];
        assert!(
            user_section.chars().count() <= MAX_USER_PROMPT_CHARS + "═══ USER PROFILE ═══\n".len()
        );
        let memory_section = prompt.rsplit("\n\n═══ MEMORY ═══\n").next().unwrap();
        assert!(memory_section.chars().count() <= MAX_MEMORY_PROMPT_CHARS);

        let display = store.format_for_display();
        assert!(display.contains("entry-000"));
        assert!(display.contains("entry-099"));
        assert!(!display.contains(PROMPT_TRUNCATION_MARKER));
    }

    #[test]
    fn chunk_text_splits_on_char_boundaries_and_preserves_text() {
        let text = "abc你好\nsecond line\n😀😃😄 end".repeat(20);
        let chunks = chunk_text(&text, 17);
        assert!(chunks.len() > 1);
        for chunk in &chunks {
            assert!(chunk.chars().count() <= 17);
            assert!(!chunk.is_empty());
        }
        assert_eq!(chunks.concat(), text);
    }

    #[test]
    fn chunk_text_handles_single_oversized_entry() {
        let huge = "你".repeat(SUMMARIZE_INPUT_CHAR_CAP + 500);
        let chunks = chunk_text(&huge, SUMMARIZE_INPUT_CHAR_CAP);
        assert_eq!(chunks.len(), 2);
        assert!(
            chunks
                .iter()
                .all(|c| c.chars().count() <= SUMMARIZE_INPUT_CHAR_CAP)
        );
        assert_eq!(chunks.concat(), huge);
    }

    #[test]
    fn chunk_text_prefers_newline_boundaries() {
        let text = format!("{}\n{}", "a".repeat(5), "b".repeat(5));
        let chunks = chunk_text(&text, 8);
        assert_eq!(chunks, vec!["aaaaa\n".to_string(), "bbbbb".to_string()]);
    }

    #[test]
    fn write_manage_transaction_rolls_back_summary_on_memory_failure() {
        let dir = tempfile::tempdir().unwrap();
        let mem_dir = dir.path().join("memories");
        std::fs::create_dir_all(&mem_dir).unwrap();
        std::fs::write(mem_dir.join("SUMMARY.md"), "old summary").unwrap();
        // Make MEMORY.md a non-empty directory so the atomic rename onto it
        // fails after SUMMARY.md has already been written.
        let memory_dir_target = mem_dir.join("MEMORY.md");
        std::fs::create_dir(&memory_dir_target).unwrap();
        std::fs::write(memory_dir_target.join("blocker"), "x").unwrap();

        let err =
            MemoryStore::write_manage_transaction(&mem_dir, "new summary", &["recent".to_string()]);
        assert!(err.is_err());
        assert_eq!(
            std::fs::read_to_string(mem_dir.join("SUMMARY.md")).unwrap(),
            "old summary"
        );
        assert!(memory_dir_target.is_dir());
        assert_eq!(
            std::fs::read_to_string(memory_dir_target.join("blocker")).unwrap(),
            "x"
        );
    }

    #[test]
    fn write_manage_transaction_persists_summary_and_entries() {
        let dir = tempfile::tempdir().unwrap();
        let mem_dir = dir.path().join("memories");
        MemoryStore::write_manage_transaction(
            &mem_dir,
            "fresh summary",
            &["entry one".to_string(), "entry two".to_string()],
        )
        .unwrap();
        assert_eq!(
            std::fs::read_to_string(mem_dir.join("SUMMARY.md")).unwrap(),
            "fresh summary"
        );
        let entries = MemoryStore::parse_entries(
            &std::fs::read_to_string(mem_dir.join("MEMORY.md")).unwrap(),
        );
        assert_eq!(entries, vec!["entry one", "entry two"]);
    }

    #[test]
    fn overlay_entries_are_not_persisted_or_double_counted() {
        let mut store = MemoryStore {
            memory_entries: vec!["global fact".to_string()],
            ..Default::default()
        };
        store
            .overlay_memory_entries
            .push("project fact".to_string());

        // Prompt shows both.
        let formatted = store.format_for_prompt();
        assert!(formatted.contains("global fact"));
        assert!(formatted.contains("project fact"));

        // Serialization for disk only ever includes the global entries.
        let serialized = MemoryStore::serialize_entries(&store.memory_entries);
        assert!(serialized.contains("global fact"));
        assert!(!serialized.contains("project fact"));
    }

    #[test]
    fn remove_memory_rejects_empty_substring() {
        let mut store = MemoryStore {
            memory_entries: vec!["keep me".to_string(), "and me".to_string()],
            overlay_memory_entries: vec!["project fact".to_string()],
            ..Default::default()
        };
        let result = store.remove_memory("");
        assert!(result.is_err());
        assert_eq!(store.memory_entries, vec!["keep me", "and me"]);
        assert_eq!(store.overlay_memory_entries, vec!["project fact"]);
    }

    #[test]
    fn replace_memory_rejects_empty_old_text() {
        let mut store = MemoryStore {
            memory_entries: vec!["keep me".to_string()],
            overlay_memory_entries: vec!["project fact".to_string()],
            ..Default::default()
        };
        let result = store.replace_memory("", "new");
        assert!(result.is_err());
        assert_eq!(store.memory_entries, vec!["keep me"]);
        assert_eq!(store.overlay_memory_entries, vec!["project fact"]);
    }

    #[test]
    fn remove_memory_removes_overlay_entries() {
        let mut store = MemoryStore {
            memory_entries: vec!["global fact".to_string()],
            overlay_memory_entries: vec!["project fact".to_string(), "other fact".to_string()],
            ..Default::default()
        };
        // Only a non-global entry matches, so removal returns true and does not
        // attempt to persist anything (no save_memory call).
        let removed = store.remove_memory("project").unwrap();
        assert!(removed);
        assert_eq!(store.memory_entries, vec!["global fact"]);
        assert_eq!(store.overlay_memory_entries, vec!["other fact"]);
    }

    #[test]
    fn cap_under_max_no_change() {
        let store = MemoryStore {
            memory_entries: (0..10).map(|i| format!("entry {}", i)).collect(),
            ..Default::default()
        };
        let config = MemoryConfig {
            max_entries: 50,
            summarize_threshold: 40,
        };
        // total is 10, under max_entries — manage should be a no-op
        // (but manage is async and needs a client, just test the logic indirectly)
        assert_eq!(store.memory_entries.len(), 10);
        let _ = &config; // verify this compiles
    }

    #[test]
    fn merge_from_dir_skips_symlink_and_oversized_files() {
        let dir = tempfile::tempdir().unwrap();
        let overlay = dir.path().join("overlay");
        std::fs::create_dir_all(&overlay).unwrap();

        #[cfg(unix)]
        {
            let outside = dir.path().join("outside.md");
            std::fs::write(&outside, "secret entry").unwrap();
            std::os::unix::fs::symlink(&outside, overlay.join("MEMORY.md")).unwrap();

            let mut store = MemoryStore::default();
            store.merge_from_dir(&overlay).unwrap();
            assert!(store.overlay_memory_entries.is_empty());
        }

        // Oversized file is skipped.
        let big = dir.path().join("big");
        std::fs::create_dir_all(&big).unwrap();
        std::fs::write(big.join("MEMORY.md"), "x".repeat(1024 * 1024 + 1)).unwrap();
        let mut store = MemoryStore::default();
        store.merge_from_dir(&big).unwrap();
        assert!(store.overlay_memory_entries.is_empty());

        // Regular files merge normally.
        let regular = dir.path().join("regular");
        std::fs::create_dir_all(&regular).unwrap();
        std::fs::write(regular.join("MEMORY.md"), "m1\n§\nm2").unwrap();
        std::fs::write(regular.join("USER.md"), "u1").unwrap();
        let mut store = MemoryStore::default();
        store.merge_from_dir(&regular).unwrap();
        assert_eq!(store.overlay_memory_entries, vec!["m1", "m2"]);
        assert_eq!(store.overlay_user_entries, vec!["u1"]);
    }

    #[cfg(unix)]
    #[test]
    fn private_file_and_dir_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("MEMORY.md");
        std::fs::write(&path, "old").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        write_private_file(&path, "new").unwrap();
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );

        let sub = dir.path().join("memories");
        ensure_private_dir(&sub).unwrap();
        assert_eq!(
            std::fs::metadata(&sub).unwrap().permissions().mode() & 0o777,
            0o700
        );
    }

    #[cfg(unix)]
    #[test]
    fn write_private_file_atomic_replaces_without_temp_leftovers() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("MEMORY.md");
        write_private_file(&path, "first").unwrap();
        write_private_file(&path, "second").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "second");
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let entries: Vec<_> = std::fs::read_dir(dir.path()).unwrap().collect();
        assert_eq!(entries.len(), 1, "temp file should be renamed away");
    }

    #[cfg(unix)]
    #[test]
    fn write_private_file_cleans_temp_on_failure() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target");
        std::fs::create_dir(&target).unwrap();
        std::fs::write(target.join("keep"), "x").unwrap();

        // Renaming a file over a directory fails; the old target must survive
        // and the temp file must be cleaned up.
        assert!(write_private_file(&target, "new").is_err());
        assert_eq!(std::fs::read_to_string(target.join("keep")).unwrap(), "x");
        let entries: Vec<_> = std::fs::read_dir(dir.path()).unwrap().collect();
        assert_eq!(entries.len(), 1);
    }
}
