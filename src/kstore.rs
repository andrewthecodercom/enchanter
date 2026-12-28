//! Knowledge store — structured key-value facts that persist across sessions.
//!
//! Unlike the memory system (flat narrative text entries), the knowledge store
//! captures discrete, typed facts that the agent learns or is told. Keys are
//! dot-namespaced identifiers (e.g., `project.rust_version`, `user.email`).
//! Values are short strings. Categories group related facts for search.
//!
//! The store is persisted as a single JSON file at
//! `~/.enchanter/knowledge/kstore.json`, making it human-readable,
//! git-friendly, and portable. On load, entries are indexed in a HashMap for
//! O(1) key lookup. On save, the full store is serialized.
//!
//! Design principle: prefer explicit capture (`knowledge store(key, value)`)
//! over inference. The agent should ask once, store the answer, and never ask
//! again. This reduces LLM call count and token waste on repeated questions.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

use crate::home;

/// Maximum size (bytes) of an overlay kstore.json accepted for reading.
const OVERLAY_KSTORE_FILE_MAX: u64 = 1024 * 1024;

/// Character budget for the knowledge block injected into the system prompt.
const MAX_KNOWLEDGE_PROMPT_CHARS: usize = 16_000;

/// Suffix added when the knowledge prompt block is truncated.
const KNOWLEDGE_TRUNCATION_MARKER: &str = "\n… [knowledge truncated]";

/// Private file mode for kstore.json (owner read/write only).
#[cfg(unix)]
const PRIVATE_FILE_MODE: u32 = 0o600;
/// Private directory mode for the knowledge directory.
#[cfg(unix)]
const PRIVATE_DIR_MODE: u32 = 0o700;

/// Create `dir` (and parents) and tighten its permissions to 0o700 on Unix.
fn ensure_private_dir(dir: &std::path::Path) -> Result<()> {
    std::fs::create_dir_all(dir).context("creating knowledge directory")?;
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
fn write_private_file(path: &std::path::Path, content: &str) -> Result<()> {
    #[cfg(unix)]
    {
        use std::sync::atomic::{AtomicU64, Ordering};
        static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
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
fn write_private_file_temp(
    tmp_path: &std::path::Path,
    target: &std::path::Path,
    content: &str,
) -> std::io::Result<()> {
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

// ── Data model ──

/// Source of a knowledge entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[derive(Default)]
pub enum Source {
    /// Directly observed from tool output, filesystem, or runtime.
    Observed,
    /// Explicitly told by the user.
    #[default]
    Told,
    /// Inferred by the agent from context.
    Inferred,
}

impl Source {
    #[allow(dead_code)]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Observed => "observed",
            Self::Told => "told",
            Self::Inferred => "inferred",
        }
    }
}

impl std::str::FromStr for Source {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "observed" => Ok(Self::Observed),
            "told" => Ok(Self::Told),
            "inferred" => Ok(Self::Inferred),
            other => Err(format!(
                "unknown source '{}'. Use: observed, told, inferred",
                other
            )),
        }
    }
}

/// Category of knowledge for grouping and search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Category {
    Environment,
    Project,
    Preference,
    Decision,
    Fact,
}

impl Category {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Environment => "environment",
            Self::Project => "project",
            Self::Preference => "preference",
            Self::Decision => "decision",
            Self::Fact => "fact",
        }
    }
}

impl std::str::FromStr for Category {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "environment" => Ok(Self::Environment),
            "project" => Ok(Self::Project),
            "preference" => Ok(Self::Preference),
            "decision" => Ok(Self::Decision),
            "fact" => Ok(Self::Fact),
            other => Err(format!(
                "unknown category '{}'. Use: environment, project, preference, decision, fact",
                other
            )),
        }
    }
}

/// A single knowledge entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnowledgeEntry {
    pub key: String,
    pub value: String,
    pub category: Category,
    #[serde(default)]
    pub source: Source,
    #[serde(default = "default_confidence")]
    pub confidence: f32,
    #[serde(default)]
    pub created_at: String,
    #[serde(default)]
    pub updated_at: String,
}

fn default_confidence() -> f32 {
    1.0
}

/// The knowledge store: in-memory HashMap backed by a JSON file.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct KnowledgeStore {
    pub entries: HashMap<String, KnowledgeEntry>,
    /// Keys that came from a project overlay (`merge_from_dir`). They are
    /// visible for the session but excluded from `save()`, so project-scoped
    /// facts never leak permanently into the global kstore.json. Storing a
    /// fact explicitly (via `store()`) promotes its key to global.
    #[serde(skip)]
    overlay_keys: std::collections::HashSet<String>,
    /// Original global entries shadowed by an overlay override, preserved so
    /// `save()` never drops global data when a project key overrides it.
    #[serde(skip)]
    shadowed_globals: HashMap<String, KnowledgeEntry>,
    /// Snapshot of the global (non-overlay) entries as last loaded/saved,
    /// used by `save()` to merge this store's changes with concurrent writers.
    #[serde(skip)]
    base_entries: HashMap<String, KnowledgeEntry>,
}

impl KnowledgeStore {
    /// Load the knowledge store from disk. Returns empty store if file doesn't exist.
    pub fn load() -> Result<Self> {
        Self::load_from_path(&kstore_path())
    }

    fn load_from_path(path: &std::path::Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let content =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let mut store: KnowledgeStore = serde_json::from_str(&content)
            .with_context(|| format!("parsing {}", path.display()))?;
        // Snapshot the global entries loaded from disk before any overlay merge
        // (merge_from_dir is called after load) for merge-on-save.
        store.base_entries = store.entries.clone();
        Ok(store)
    }

    /// Save the knowledge store to disk. Overlay-only entries (merged from a
    /// project's kstore.json this session) are excluded — the global file must
    /// not accumulate project-scoped facts.
    ///
    /// Save is merge-on-save under an advisory lock: changes to global keys are
    /// merged against `base_entries` into the latest on-disk store, so two
    /// stores loaded from the same file can each store different keys without
    /// clobbering one another.
    pub fn save(&mut self) -> Result<()> {
        let dir = knowledge_dir();
        self.save_in(&dir)
    }

    fn save_in(&mut self, dir: &std::path::Path) -> Result<()> {
        ensure_private_dir(dir)?;
        let path = dir.join("kstore.json");
        let lock_path = dir.join("kstore.lock");
        home::with_file_lock(&lock_path, || {
            let mut disk = match std::fs::read_to_string(&path) {
                Ok(content) => match serde_json::from_str::<KnowledgeStore>(&content) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!(
                            "warning: existing knowledge store {} is corrupt ({}); overwriting with in-memory entries",
                            path.display(),
                            e
                        );
                        KnowledgeStore {
                            entries: self.entries_for_save(),
                            ..Default::default()
                        }
                    }
                },
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => KnowledgeStore::default(),
                Err(e) => {
                    return Err(anyhow::anyhow!("reading {}: {}", path.display(), e));
                }
            };

            // Apply our changes to non-overlay keys relative to the snapshot.
            for (key, entry) in &self.entries {
                if self.overlay_keys.contains(key) {
                    continue;
                }
                let changed = self.base_entries.get(key) != Some(entry);
                if changed {
                    disk.entries.insert(key.clone(), entry.clone());
                }
            }
            // Apply our deletions of global keys relative to the snapshot,
            // skipping keys currently hidden by an overlay override so a
            // concurrent global value is preserved.
            for key in self.base_entries.keys() {
                if self.overlay_keys.contains(key) {
                    continue;
                }
                if !self.entries.contains_key(key) {
                    disk.entries.remove(key);
                }
            }

            let persistable = KnowledgeStore {
                entries: disk.entries.clone(),
                ..Default::default()
            };
            let content = serde_json::to_string_pretty(&persistable)
                .context("serializing knowledge store")?;
            write_private_file(&path, &content)?;

            // Rebuild in-memory state from the merged global entries plus the
            // overlay entries we still hold.
            let merged_globals = disk.entries.clone();
            self.shadowed_globals.clear();
            let mut entries = merged_globals.clone();
            for key in &self.overlay_keys {
                let Some(overlay_entry) = self.entries.get(key).cloned() else {
                    continue;
                };
                if let Some(global) = merged_globals.get(key) {
                    self.shadowed_globals.insert(key.clone(), global.clone());
                }
                entries.insert(key.clone(), overlay_entry);
            }
            self.base_entries = merged_globals;
            self.entries = entries;
            Ok(())
        })
    }

    /// Entries that belong in the global kstore.json: current non-overlay
    /// entries plus the original global entries shadowed by overlay overrides.
    fn entries_for_save(&self) -> HashMap<String, KnowledgeEntry> {
        let mut out: HashMap<String, KnowledgeEntry> = self
            .entries
            .iter()
            .filter(|(k, _)| !self.overlay_keys.contains(*k))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        for (k, v) in &self.shadowed_globals {
            if self.overlay_keys.contains(k) {
                out.insert(k.clone(), v.clone());
            }
        }
        out
    }

    /// Store a fact. Creates or updates. An explicitly stored fact is always
    /// global — if the key came from a project overlay it is promoted.
    pub fn store(&mut self, key: &str, value: &str, category: Category, source: Source) {
        let now = chrono::Utc::now().to_rfc3339();
        let existing = self.entries.get(key).map(|e| e.created_at.clone());
        let entry = KnowledgeEntry {
            key: key.to_string(),
            value: value.to_string(),
            category,
            source,
            confidence: 1.0,
            created_at: existing.unwrap_or_else(|| now.clone()),
            updated_at: now,
        };
        self.overlay_keys.remove(key);
        self.shadowed_globals.remove(key);
        self.entries.insert(key.to_string(), entry);
    }

    /// Get a fact by exact key.
    pub fn get(&self, key: &str) -> Option<&KnowledgeEntry> {
        self.entries.get(key)
    }

    /// Remove a fact by key. Returns true if it existed.
    ///
    /// For a key currently overridden by a project overlay, forgetting removes
    /// only the overlay override: a shadowed global entry is restored (and
    /// remains visible), while an overlay-only entry is removed from the
    /// session view. For a global key, the entry is removed from the store.
    pub fn forget(&mut self, key: &str) -> bool {
        if self.overlay_keys.remove(key) {
            if let Some(original) = self.shadowed_globals.remove(key) {
                self.entries.insert(key.to_string(), original);
            } else {
                self.entries.remove(key);
            }
            return true;
        }
        self.shadowed_globals.remove(key);
        self.entries.remove(key).is_some()
    }

    /// Search for entries whose keys start with the given prefix.
    pub fn search(&self, prefix: &str) -> Vec<&KnowledgeEntry> {
        let mut results: Vec<&KnowledgeEntry> = self
            .entries
            .iter()
            .filter(|(k, _)| k.starts_with(prefix))
            .map(|(_, v)| v)
            .collect();
        results.sort_by(|a, b| a.key.cmp(&b.key));
        results
    }

    /// List all entries, grouped by category.
    pub fn list_by_category(&self) -> Vec<(String, Vec<&KnowledgeEntry>)> {
        let mut groups: HashMap<String, Vec<&KnowledgeEntry>> = HashMap::new();
        for entry in self.entries.values() {
            groups
                .entry(entry.category.as_str().to_string())
                .or_default()
                .push(entry);
        }
        let mut result: Vec<(String, Vec<&KnowledgeEntry>)> = groups
            .into_iter()
            .map(|(cat, mut entries)| {
                entries.sort_by(|a, b| a.key.cmp(&b.key));
                (cat, entries)
            })
            .collect();
        result.sort_by(|(a, _), (b, _)| a.cmp(b));
        result
    }

    /// Format the knowledge store for injection into the system prompt.
    /// Compact format to minimize token usage.
    pub fn format_for_prompt(&self) -> String {
        if self.entries.is_empty() {
            return String::new();
        }

        let groups = self.list_by_category();
        let mut lines = Vec::new();

        for (category, entries) in &groups {
            lines.push(format!("[{}]", category));
            for entry in entries {
                lines.push(format!("  {}: {}", entry.key, entry.value));
            }
        }

        bound_knowledge_prompt(&lines.join("\n"))
    }

    /// Merge entries from a project-level kstore overlay.
    /// Project entries override global entries with the same key.
    /// Returns the number of entries overridden.
    pub fn merge_from_dir(&mut self, dir: &std::path::Path) -> Result<usize> {
        let path = dir.join("kstore.json");
        let content =
            match home::read_regular_file_bounded(dir, "kstore.json", OVERLAY_KSTORE_FILE_MAX) {
                Ok(Some(c)) => c,
                Ok(None) => return Ok(0),
                Err(e) => {
                    eprintln!(
                        "warning: skipping project overlay file {}: {}",
                        path.display(),
                        e
                    );
                    return Ok(0);
                }
            };
        let project_store: KnowledgeStore = match serde_json::from_str(&content) {
            Ok(s) => s,
            Err(e) => {
                eprintln!(
                    "warning: skipping project overlay file {}: {}",
                    path.display(),
                    e
                );
                return Ok(0);
            }
        };

        let overridden = project_store
            .entries
            .keys()
            .filter(|k| self.entries.contains_key(*k))
            .count();

        for (k, v) in project_store.entries {
            if !self.overlay_keys.contains(&k)
                && let Some(existing) = self.entries.get(&k).cloned()
            {
                self.shadowed_globals.insert(k.clone(), existing);
            }
            // Track overlay provenance so save() keeps these out of the
            // global kstore.json.
            self.overlay_keys.insert(k.clone());
            self.entries.insert(k, v);
        }

        Ok(overridden)
    }
}

/// Bound the knowledge prompt block to `MAX_KNOWLEDGE_PROMPT_CHARS`, keeping
/// the leading entries on a char boundary and appending a truncation marker.
fn bound_knowledge_prompt(text: &str) -> String {
    let total = text.chars().count();
    if total <= MAX_KNOWLEDGE_PROMPT_CHARS {
        return text.to_string();
    }
    let marker_chars = KNOWLEDGE_TRUNCATION_MARKER.chars().count();
    let keep = MAX_KNOWLEDGE_PROMPT_CHARS.saturating_sub(marker_chars);
    let head: String = text.chars().take(keep).collect();
    format!("{head}{KNOWLEDGE_TRUNCATION_MARKER}")
}

fn knowledge_dir() -> PathBuf {
    home::enchanter_home().join("knowledge")
}

fn kstore_path() -> PathBuf {
    knowledge_dir().join("kstore.json")
}

// ── Tests ──

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn store_and_get() {
        let mut store = KnowledgeStore::default();
        store.store(
            "project.rust_version",
            "1.85",
            Category::Environment,
            Source::Observed,
        );
        let entry = store.get("project.rust_version").unwrap();
        assert_eq!(entry.value, "1.85");
        assert_eq!(entry.category, Category::Environment);
        assert_eq!(entry.source, Source::Observed);
    }

    #[test]
    fn store_updates_existing() {
        let mut store = KnowledgeStore::default();
        store.store("user.name", "Andrew", Category::Fact, Source::Told);
        assert_eq!(store.get("user.name").unwrap().value, "Andrew");

        store.store("user.name", "Andrew S Erwin", Category::Fact, Source::Told);
        assert_eq!(store.get("user.name").unwrap().value, "Andrew S Erwin");
        // created_at should be preserved
        assert!(!store.get("user.name").unwrap().created_at.is_empty());
    }

    #[test]
    fn forget_removes_entry() {
        let mut store = KnowledgeStore::default();
        store.store("test.key", "value", Category::Fact, Source::Observed);
        assert!(store.forget("test.key"));
        assert!(store.get("test.key").is_none());
        assert!(!store.forget("test.key")); // already removed
    }

    #[test]
    fn search_by_prefix() {
        let mut store = KnowledgeStore::default();
        store.store(
            "project.rust_version",
            "1.85",
            Category::Environment,
            Source::Observed,
        );
        store.store(
            "project.name",
            "enchanter",
            Category::Project,
            Source::Observed,
        );
        store.store("user.name", "Andrew", Category::Fact, Source::Told);

        let results = store.search("project.");
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].key, "project.name");
        assert_eq!(results[1].key, "project.rust_version");
    }

    #[test]
    fn list_by_category() {
        let mut store = KnowledgeStore::default();
        store.store(
            "project.rust_version",
            "1.85",
            Category::Environment,
            Source::Observed,
        );
        store.store(
            "project.name",
            "enchanter",
            Category::Project,
            Source::Observed,
        );
        store.store(
            "user.style",
            "minimal comments",
            Category::Preference,
            Source::Told,
        );

        let groups = store.list_by_category();
        assert_eq!(groups.len(), 3); // environment, preference, project
    }

    #[test]
    fn format_for_prompt_compact() {
        let mut store = KnowledgeStore::default();
        store.store(
            "project.rust_version",
            "1.85",
            Category::Environment,
            Source::Observed,
        );
        store.store(
            "user.style",
            "minimal comments",
            Category::Preference,
            Source::Told,
        );

        let formatted = store.format_for_prompt();
        assert!(formatted.contains("[environment]"));
        assert!(formatted.contains("project.rust_version: 1.85"));
        assert!(formatted.contains("[preference]"));
        assert!(formatted.contains("user.style: minimal comments"));
    }

    #[test]
    fn format_for_prompt_is_bounded_for_huge_stores() {
        let mut store = KnowledgeStore::default();
        for i in 0..200 {
            store.store(
                &format!("huge.key{i:04}"),
                &"v".repeat(200),
                Category::Fact,
                Source::Told,
            );
        }
        let formatted = store.format_for_prompt();
        assert_eq!(formatted.chars().count(), MAX_KNOWLEDGE_PROMPT_CHARS);
        assert!(formatted.ends_with(KNOWLEDGE_TRUNCATION_MARKER));
    }

    #[test]
    fn format_empty_store() {
        let store = KnowledgeStore::default();
        assert!(store.format_for_prompt().is_empty());
    }

    #[test]
    fn category_parse() {
        use std::str::FromStr;
        assert_eq!(
            Category::from_str("environment").unwrap(),
            Category::Environment
        );
        assert_eq!(Category::from_str("PROJECT").unwrap(), Category::Project);
        assert_eq!(
            Category::from_str("Preference").unwrap(),
            Category::Preference
        );
        assert!(Category::from_str("unknown").is_err());
    }

    #[test]
    fn source_parse_and_str() {
        use std::str::FromStr;
        assert_eq!(Source::from_str("observed").unwrap(), Source::Observed);
        assert_eq!(Source::from_str("TOLD").unwrap(), Source::Told);
        assert_eq!(Source::from_str("Inferred").unwrap(), Source::Inferred);
        assert!(Source::from_str("guessed").is_err());

        assert_eq!(Source::Observed.as_str(), "observed");
        assert_eq!(Source::Told.as_str(), "told");
        assert_eq!(Source::Inferred.as_str(), "inferred");
    }

    #[test]
    fn merge_from_dir() {
        let mut global = KnowledgeStore::default();
        global.store(
            "project.rust_version",
            "1.85",
            Category::Environment,
            Source::Observed,
        );
        global.store("user.name", "Andrew", Category::Fact, Source::Told);

        let dir = tempfile::tempdir().unwrap();
        let mut project = KnowledgeStore::default();
        project.store(
            "project.rust_version",
            "1.86",
            Category::Environment,
            Source::Observed,
        );
        project.store("project.custom", "value", Category::Project, Source::Told);
        let json = serde_json::to_string_pretty(&project).unwrap();
        std::fs::write(dir.path().join("kstore.json"), json).unwrap();

        let overridden = global.merge_from_dir(dir.path()).unwrap();
        assert_eq!(overridden, 1); // project.rust_version was overridden
        assert_eq!(global.get("project.rust_version").unwrap().value, "1.86");
        assert_eq!(global.get("user.name").unwrap().value, "Andrew");
        assert_eq!(global.entries.len(), 3);
    }

    #[test]
    fn overlay_override_preserves_global_on_save() {
        let mut global = KnowledgeStore::default();
        global.store(
            "environment.rust_version",
            "1.84",
            Category::Environment,
            Source::Told,
        );
        global.store(
            "environment.os",
            "linux",
            Category::Environment,
            Source::Told,
        );

        let dir = tempfile::tempdir().unwrap();
        let mut project = KnowledgeStore::default();
        project.store(
            "environment.rust_version",
            "project-1.86",
            Category::Environment,
            Source::Told,
        );
        project.store(
            "project.only",
            "overlay-only",
            Category::Project,
            Source::Told,
        );
        let json = serde_json::to_string_pretty(&project).unwrap();
        std::fs::write(dir.path().join("kstore.json"), json).unwrap();

        global.merge_from_dir(dir.path()).unwrap();
        assert_eq!(
            global.get("environment.rust_version").unwrap().value,
            "project-1.86"
        );

        let saved = global.entries_for_save();
        assert_eq!(saved["environment.rust_version"].value, "1.84");
        assert_eq!(saved["environment.os"].value, "linux");
        assert!(!saved.contains_key("project.only"));
    }

    #[test]
    fn store_promotes_overlay_override_to_global() {
        let mut global = KnowledgeStore::default();
        global.store(
            "environment.rust_version",
            "1.84",
            Category::Environment,
            Source::Told,
        );

        let dir = tempfile::tempdir().unwrap();
        let mut project = KnowledgeStore::default();
        project.store(
            "environment.rust_version",
            "project-1.86",
            Category::Environment,
            Source::Told,
        );
        let json = serde_json::to_string_pretty(&project).unwrap();
        std::fs::write(dir.path().join("kstore.json"), json).unwrap();

        global.merge_from_dir(dir.path()).unwrap();
        global.store(
            "environment.rust_version",
            "1.87",
            Category::Environment,
            Source::Told,
        );
        assert_eq!(
            global.entries_for_save()["environment.rust_version"].value,
            "1.87"
        );
        assert_eq!(
            global.get("environment.rust_version").unwrap().value,
            "1.87"
        );
    }

    #[test]
    fn forget_overlay_restores_shadowed_global() {
        let mut global = KnowledgeStore::default();
        global.store(
            "environment.rust_version",
            "1.84",
            Category::Environment,
            Source::Told,
        );

        let dir = tempfile::tempdir().unwrap();
        let mut project = KnowledgeStore::default();
        project.store(
            "environment.rust_version",
            "project-1.86",
            Category::Environment,
            Source::Told,
        );
        let json = serde_json::to_string_pretty(&project).unwrap();
        std::fs::write(dir.path().join("kstore.json"), json).unwrap();

        global.merge_from_dir(dir.path()).unwrap();
        assert_eq!(
            global.get("environment.rust_version").unwrap().value,
            "project-1.86"
        );
        // Forgetting an overlay override preserves and restores the global.
        assert!(global.forget("environment.rust_version"));
        assert_eq!(
            global.get("environment.rust_version").unwrap().value,
            "1.84"
        );
        assert_eq!(
            global.entries_for_save()["environment.rust_version"].value,
            "1.84"
        );
    }

    #[test]
    fn forget_overlay_only_removes_overlay_entry() {
        let mut global = KnowledgeStore::default();
        global.store("user.name", "Andrew", Category::Fact, Source::Told);

        let dir = tempfile::tempdir().unwrap();
        let mut project = KnowledgeStore::default();
        project.store(
            "project.only",
            "overlay-only",
            Category::Project,
            Source::Told,
        );
        let json = serde_json::to_string_pretty(&project).unwrap();
        std::fs::write(dir.path().join("kstore.json"), json).unwrap();

        global.merge_from_dir(dir.path()).unwrap();
        assert!(global.get("project.only").is_some());
        assert!(global.forget("project.only"));
        assert!(global.get("project.only").is_none());
        assert!(!global.forget("project.only"));
        assert_eq!(global.get("user.name").unwrap().value, "Andrew");
    }

    #[test]
    fn forget_global_after_overlay_removed() {
        let mut global = KnowledgeStore::default();
        global.store(
            "environment.rust_version",
            "1.84",
            Category::Environment,
            Source::Told,
        );

        let dir = tempfile::tempdir().unwrap();
        let mut project = KnowledgeStore::default();
        project.store(
            "environment.rust_version",
            "project-1.86",
            Category::Environment,
            Source::Told,
        );
        let json = serde_json::to_string_pretty(&project).unwrap();
        std::fs::write(dir.path().join("kstore.json"), json).unwrap();

        global.merge_from_dir(dir.path()).unwrap();
        // First forget drops the overlay override and restores the global.
        assert!(global.forget("environment.rust_version"));
        assert_eq!(
            global.get("environment.rust_version").unwrap().value,
            "1.84"
        );
        // Second forget now deletes the global itself.
        assert!(global.forget("environment.rust_version"));
        assert!(global.get("environment.rust_version").is_none());
        assert!(
            !global
                .entries_for_save()
                .contains_key("environment.rust_version")
        );
    }

    #[test]
    fn save_merges_concurrent_stores_loaded_from_same_file() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("kstore.json"), r#"{"entries":{}}"#).unwrap();
        let path = dir.path().join("kstore.json");

        let mut a = KnowledgeStore::load_from_path(&path).unwrap();
        let mut b = KnowledgeStore::load_from_path(&path).unwrap();
        a.store("key.a", "from-a", Category::Fact, Source::Told);
        b.store("key.b", "from-b", Category::Fact, Source::Told);

        a.save_in(dir.path()).unwrap();
        b.save_in(dir.path()).unwrap();

        let final_store = KnowledgeStore::load_from_path(&path).unwrap();
        assert_eq!(final_store.get("key.a").unwrap().value, "from-a");
        assert_eq!(final_store.get("key.b").unwrap().value, "from-b");
    }

    #[test]
    fn save_merges_concurrent_updates_and_deletions() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("kstore.json");
        std::fs::write(&path, r#"{"entries":{}}"#).unwrap();

        let mut seed = KnowledgeStore::load_from_path(&path).unwrap();
        seed.store("key.remove", "old", Category::Fact, Source::Told);
        seed.store("key.keep", "v1", Category::Fact, Source::Told);
        seed.save_in(dir.path()).unwrap();

        let mut remover = KnowledgeStore::load_from_path(&path).unwrap();
        let mut adder = KnowledgeStore::load_from_path(&path).unwrap();
        assert!(remover.forget("key.remove"));
        adder.store("key.added", "new", Category::Fact, Source::Told);

        remover.save_in(dir.path()).unwrap();
        adder.save_in(dir.path()).unwrap();

        let final_store = KnowledgeStore::load_from_path(&path).unwrap();
        assert!(final_store.get("key.remove").is_none());
        assert_eq!(final_store.get("key.keep").unwrap().value, "v1");
        assert_eq!(final_store.get("key.added").unwrap().value, "new");
    }

    #[test]
    fn save_skips_overlay_keys_and_preserves_shadowed_global() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("kstore.json");
        std::fs::write(&path, r#"{"entries":{}}"#).unwrap();

        let mut seed = KnowledgeStore::load_from_path(&path).unwrap();
        seed.store(
            "environment.rust_version",
            "1.84",
            Category::Environment,
            Source::Told,
        );
        seed.store(
            "environment.os",
            "linux",
            Category::Environment,
            Source::Told,
        );
        seed.save_in(dir.path()).unwrap();

        let mut store = KnowledgeStore::load_from_path(&path).unwrap();
        let overlay_dir = dir.path().join("overlay");
        std::fs::create_dir_all(&overlay_dir).unwrap();
        let mut project = KnowledgeStore::default();
        project.store(
            "environment.rust_version",
            "project-1.86",
            Category::Environment,
            Source::Told,
        );
        project.store("project.only", "overlay", Category::Project, Source::Told);
        std::fs::write(
            overlay_dir.join("kstore.json"),
            serde_json::to_string_pretty(&project).unwrap(),
        )
        .unwrap();
        store.merge_from_dir(&overlay_dir).unwrap();
        store.store("user.name", "Andrew", Category::Fact, Source::Told);
        store.save_in(dir.path()).unwrap();

        let final_store = KnowledgeStore::load_from_path(&path).unwrap();
        assert_eq!(
            final_store.get("environment.rust_version").unwrap().value,
            "1.84"
        );
        assert_eq!(final_store.get("environment.os").unwrap().value, "linux");
        assert_eq!(final_store.get("user.name").unwrap().value, "Andrew");
        assert!(final_store.get("project.only").is_none());
    }

    #[test]
    fn merge_from_dir_skips_symlink_oversized_and_malformed() {
        let dir = tempfile::tempdir().unwrap();

        // Symlinked kstore.json is skipped.
        #[cfg(unix)]
        {
            let real = dir.path().join("real.json");
            let mut project = KnowledgeStore::default();
            project.store("k", "v", Category::Fact, Source::Told);
            std::fs::write(&real, serde_json::to_string(&project).unwrap()).unwrap();
            let overlay = dir.path().join("symlink-overlay");
            std::fs::create_dir_all(&overlay).unwrap();
            std::os::unix::fs::symlink(&real, overlay.join("kstore.json")).unwrap();

            let mut global = KnowledgeStore::default();
            assert_eq!(global.merge_from_dir(&overlay).unwrap(), 0);
            assert!(global.get("k").is_none());
        }

        // Oversized kstore.json is skipped.
        let big = dir.path().join("big");
        std::fs::create_dir_all(&big).unwrap();
        std::fs::write(
            big.join("kstore.json"),
            "x".repeat((1024 * 1024 + 1) as usize),
        )
        .unwrap();
        let mut global = KnowledgeStore::default();
        assert_eq!(global.merge_from_dir(&big).unwrap(), 0);

        // Malformed JSON is skipped (no error).
        let bad = dir.path().join("bad");
        std::fs::create_dir_all(&bad).unwrap();
        std::fs::write(bad.join("kstore.json"), "{ not json").unwrap();
        assert_eq!(global.merge_from_dir(&bad).unwrap(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn private_file_and_dir_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("kstore.json");
        std::fs::write(&path, "old").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        write_private_file(&path, "new").unwrap();
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );

        let sub = dir.path().join("knowledge");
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
        let path = dir.path().join("kstore.json");
        write_private_file(&path, r#"{"entries":{}}"#).unwrap();
        write_private_file(&path, r#"{"entries":{"k":{}}}"#).unwrap();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            r#"{"entries":{"k":{}}}"#
        );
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

        assert!(write_private_file(&target, "new").is_err());
        assert_eq!(std::fs::read_to_string(target.join("keep")).unwrap(), "x");
        let entries: Vec<_> = std::fs::read_dir(dir.path()).unwrap().collect();
        assert_eq!(entries.len(), 1);
    }
}
