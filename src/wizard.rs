//! First-run setup wizard and `enchanter config` editing.
//!
//! The guided first-run setup (interactive provider/model/API-key prompts with
//! masked input and a confirmation summary) follows the pattern of hermes-agent's
//! setup-hermes.sh bootstrap, which walks a new user through provider selection
//! instead of dropping them into a bare config file
//! (hermes-agent/setup-hermes.sh). Config files are kept minimal and
//! uncommented per project convention; the scaffold default is just
//! `config_version` + the model default, and everything else is added through
//! the wizard, `--set`, or hand-editing.
//!
//! Masked API-key entry uses rpassword (the library Claude Code's credential
//! storage uses for terminal secrets, claude-code/src/credentials/). Atomic
//! config writes (write to `.tmp` then rename) avoid a truncated config.yaml if
//! the process dies mid-write; on Unix, config files always get mode 0600 so
//! stored secrets (API keys, auth tokens, MCP headers) aren't world-readable.

use anyhow::{Context, Result, bail};
use colored::Colorize;

use crate::config::Config;
use crate::home;

/// A built-in provider preset offered in the setup wizard.
pub struct ProviderPreset {
    pub id: &'static str,
    pub label: &'static str,
    pub default_model: &'static str,
    pub base_url: &'static str,
    pub key_required: bool,
    pub key_hint: &'static str,
}

/// Provider presets offered by the wizard:
/// - openai: the default; key required.
/// - openrouter: multi-provider gateway; key required.
/// - groq: fast hosted models; key required.
/// - local: Ollama-compatible local endpoint; no key.
/// - other: any OpenAI-compatible provider; key optional.
pub fn presets() -> Vec<ProviderPreset> {
    vec![
        ProviderPreset {
            id: "openai",
            label: "OpenAI",
            default_model: "gpt-4.1-mini",
            base_url: "https://api.openai.com/v1/chat/completions",
            key_required: true,
            key_hint: "an OpenAI API key (https://platform.openai.com/api-keys)",
        },
        ProviderPreset {
            id: "openrouter",
            label: "OpenRouter",
            default_model: "deepseek/deepseek-v4-flash-0731",
            base_url: "https://openrouter.ai/api/v1/chat/completions",
            key_required: true,
            key_hint: "an OpenRouter API key (https://openrouter.ai/keys)",
        },
        ProviderPreset {
            id: "groq",
            label: "Groq",
            default_model: "llama-3.3-70b-versatile",
            base_url: "https://api.groq.com/openai/v1/chat/completions",
            key_required: true,
            key_hint: "a Groq API key (https://console.groq.com/keys)",
        },
        ProviderPreset {
            id: "local",
            label: "Local (Ollama)",
            default_model: "llama3",
            base_url: "http://localhost:11434/v1/chat/completions",
            key_required: false,
            key_hint: "no key needed for Ollama (leave blank)",
        },
        ProviderPreset {
            id: "other",
            label: "Other (OpenAI-compatible)",
            default_model: "gpt-4.1-mini",
            base_url: "https://api.example.com/v1/chat/completions",
            key_required: false,
            key_hint: "the provider's API key (optional)",
        },
    ]
}

/// Whether the config has a usable default connection: a model is set AND
/// either an API key resolves (config/env) or the base URL points at a local
/// endpoint (which needs no key).
pub fn is_configured(cfg: &Config) -> bool {
    if cfg.model.default.is_none() {
        return false;
    }
    if cfg.api_key().is_some() {
        return true;
    }
    let base = cfg.base_url();
    base.starts_with("http://localhost") || base.starts_with("http://127.0.0.1")
}

/// True when stdin is an interactive terminal (not a pipe).
pub fn stdin_is_tty() -> bool {
    use std::io::IsTerminal;
    std::io::stdin().is_terminal()
}

fn config_path() -> std::path::PathBuf {
    home::enchanter_home().join("config.yaml")
}

fn mem_dir() -> std::path::PathBuf {
    home::enchanter_home().join("memories")
}

fn flush_stdout() {
    use std::io::Write;
    let _ = std::io::stdout().flush();
}

fn as_mapping_mut(value: &mut serde_yaml::Value) -> &mut serde_yaml::Mapping {
    if !value.is_mapping() {
        *value = serde_yaml::Value::Mapping(serde_yaml::Mapping::new());
    }
    value.as_mapping_mut().expect("mapping guaranteed")
}

/// Whether a blank API-key input must clear an existing stored key: only when
/// the endpoint changed, so an old key is never sent to a new base URL.
fn should_clear_existing_key(
    api_key_provided: bool,
    previous_base: Option<&str>,
    new_base: &str,
) -> bool {
    if api_key_provided {
        return false;
    }
    match previous_base {
        Some(prev) => prev != new_base,
        // No stored endpoint to compare against: changing to an explicit URL
        // is a new destination, so don't reuse the old key.
        None => true,
    }
}

#[cfg(unix)]
fn set_owner_only(path: &std::path::Path) {
    use std::os::unix::fs::PermissionsExt;
    if let Ok(meta) = std::fs::metadata(path) {
        let mut perms = meta.permissions();
        perms.set_mode(0o600);
        let _ = std::fs::set_permissions(path, perms);
    }
}

/// Write a YAML `Value` as a config file. Atomic: writes to `config.yaml.tmp`
/// then renames. On Unix the temp file is always created owner-only (0600)
/// before writing, because configs can hold secrets beyond `api_key`
/// (`web.auth_token`, MCP/HTTP headers, provider keys, ...).
pub fn write_config_value(value: &serde_yaml::Value, path: &std::path::Path) -> Result<()> {
    let yaml = serde_yaml::to_string(value)?;
    let tmp = path.with_extension("yaml.tmp");
    #[cfg(unix)]
    {
        // Create the temp file owner-only *before* writing any secret, so it
        // is never briefly world-readable (default umask creates 0644).
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)
            .with_context(|| format!("writing {}", tmp.display()))?;
        f.write_all(yaml.as_bytes())
            .with_context(|| format!("writing {}", tmp.display()))?;
        // mode() only applies at creation — fix up a pre-existing tmp file.
        set_owner_only(&tmp);
    }
    #[cfg(not(unix))]
    {
        std::fs::write(&tmp, &yaml).with_context(|| format!("writing {}", tmp.display()))?;
    }
    std::fs::rename(&tmp, path)
        .with_context(|| format!("renaming {} to {}", tmp.display(), path.display()))?;
    Ok(())
}

fn read_config_value(path: &std::path::Path) -> serde_yaml::Value {
    if path.exists() {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_yaml::from_str::<serde_yaml::Value>(&s).ok())
            .unwrap_or_else(|| serde_yaml::Value::Mapping(serde_yaml::Mapping::new()))
    } else {
        serde_yaml::Value::Mapping(serde_yaml::Mapping::new())
    }
}

/// Seed MEMORY.md / USER.md with friendly starter content when absent.
/// Existing files are never touched.
pub fn seed_memory_files() -> Result<()> {
    seed_memory_files_at(&mem_dir())
}

fn seed_memory_files_at(mem_dir: &std::path::Path) -> Result<()> {
    home::ensure_private_dir(mem_dir).context("creating memories directory")?;
    let memory_content = "# Notes\n\nEntries here (\u{00a7}-delimited) are loaded into the prompt automatically.\nThey accumulate as you work; old entries get summarized automatically.\n";
    let user_content = "# About you\n\nNotes about the user are loaded into the prompt automatically.\nAdd preferences, background, and context you want your agent to remember.\n";
    for (name, content) in [("MEMORY.md", memory_content), ("USER.md", user_content)] {
        let path = mem_dir.join(name);
        if !path.exists() {
            home::write_private_file(&path, content.as_bytes())
                .with_context(|| format!("writing {}", path.display()))?;
        }
    }
    Ok(())
}

// ── interactive flows ──

/// Read a line from stdin (trimmed). Empty on EOF/error so a broken pipe
/// during guidance doesn't cascade.
fn read_line() -> String {
    let mut line = String::new();
    match std::io::stdin().read_line(&mut line) {
        Ok(_) => line.trim().to_string(),
        Err(_) => String::new(),
    }
}

/// Prompt for a masked API key via rpassword. Falls back to plain stdin reading
/// when terminal echo control is unavailable (rare).
fn prompt_masked(prompt: &str) -> Result<String> {
    match rpassword::prompt_password(prompt) {
        Ok(v) => Ok(v.trim().to_string()),
        Err(_) => {
            eprint!("{}", prompt);
            Ok(read_line())
        }
    }
}

/// Interactive provider/model/key flow shared by the first-run wizard and
/// `enchanter config --edit`. `existing` prefills found values; `seed_files`
/// is true only on first run. Returns Ok(true) when the config was written.
fn run_flow(existing: Option<&Config>, seed_files: bool, title: &str) -> Result<bool> {
    if !stdin_is_tty() {
        println!(
            "{} No interactive terminal detected — use `enchanter config --set model=... --set api_key=...` instead.",
            "Note:".yellow()
        );
        return Ok(false);
    }

    println!(
        "\n  {} {}",
        "⟡".bright_magenta(),
        title.bright_white().bold()
    );
    println!(
        "  {} Enchanter needs a model and an API endpoint to talk to an LLM.",
        "↳".dimmed()
    );
    println!(
        "  {} Choose a provider below, or pick Local to use Ollama. The result is saved to {}.",
        "↳".dimmed(),
        config_path().display().to_string().dimmed()
    );

    let preset_list = presets();
    println!("\n  Providers:");
    for (i, p) in preset_list.iter().enumerate() {
        let key_req = if p.key_required {
            "key required"
        } else {
            "no key needed"
        };
        println!(
            "    {} {:<10} {} {} ({})",
            format!("[{}]", i + 1).bright_green(),
            p.label,
            p.default_model.dimmed(),
            p.base_url.dimmed(),
            key_req.dimmed()
        );
    }

    let prefill_model = existing.map(Config::model_id);
    let prefill_base = existing.map(Config::base_url);

    let choice = loop {
        print!("  Select provider [1-{}] (default 1): ", preset_list.len());
        flush_stdout();
        let line = read_line();
        if line.is_empty() {
            break 1usize;
        }
        if let Ok(n) = line.parse::<usize>()
            && (1..=preset_list.len()).contains(&n)
        {
            break n;
        }
        println!(
            "  {} Please enter a number 1-{}.",
            "✗".red(),
            preset_list.len()
        );
    };
    let preset = &preset_list[choice - 1];

    println!(
        "\n  {} {}\n",
        "→".bright_cyan(),
        preset.label.bright_green()
    );

    let default_model = prefill_model.unwrap_or_else(|| preset.default_model.to_string());
    print!("  Model (default {}): ", default_model.bold());
    flush_stdout();
    let model = {
        let line = read_line();
        if line.is_empty() { default_model } else { line }
    };

    let default_base = prefill_base.unwrap_or_else(|| preset.base_url.to_string());
    print!("  Base URL (default {}): ", default_base.dimmed());
    flush_stdout();
    let base_url = {
        let line = read_line();
        if line.is_empty() { default_base } else { line }
    };

    println!(
        "\n  {} {}",
        "API key:".bright_green(),
        preset.key_hint.dimmed()
    );
    let api_key = {
        let opt = prompt_masked("  API key (blank to skip): ")?;
        if opt.is_empty() && preset.key_required {
            let retry = prompt_masked(&format!(
                "  A key is usually required for {}. Enter one (or blank to skip): ",
                preset.id
            ))?;
            if retry.is_empty() { None } else { Some(retry) }
        } else if opt.is_empty() {
            None
        } else {
            Some(opt)
        }
    };

    println!("\n  Summary:");
    println!("    Model:    {}", model.bold());
    println!("    Base URL: {}", base_url.dimmed());
    println!(
        "    API key:  {}",
        if api_key.is_some() {
            "set ✓".green()
        } else {
            "not set (not needed for local providers)".dimmed()
        }
    );
    print!("  Save this configuration? [Y/n] ");
    flush_stdout();
    let confirm = read_line();
    if !confirm.is_empty()
        && !confirm.eq_ignore_ascii_case("y")
        && !confirm.eq_ignore_ascii_case("yes")
    {
        println!("  {} Configuration not saved.", "✗".red());
        return Ok(false);
    }

    // Preserve unrelated top-level keys (agent/mcp/security/providers) verbatim.
    let path = config_path();
    let mut root = read_config_value(&path);
    // Capture the previously effective endpoint *before* mutating the model
    // map so a blank API key on an endpoint change cannot carry an old key
    // over. Prefer the loaded config's effective URL (which resolves an
    // implicit default base_url), falling back to the raw stored value.
    let previous_base = existing.map(Config::base_url).or_else(|| {
        root.get("model")
            .and_then(|m| m.get("base_url"))
            .and_then(|v| v.as_str())
            .map(str::to_string)
    });
    let mut clear_existing_credentials = false;
    let model_map = as_mapping_mut(&mut root)
        .entry(serde_yaml::Value::from("model"))
        .or_insert_with(|| serde_yaml::Value::Mapping(serde_yaml::Mapping::new()));
    if let serde_yaml::Value::Mapping(m) = model_map {
        m.insert(
            serde_yaml::Value::from("default"),
            serde_yaml::Value::from(model.clone()),
        );
        m.insert(
            serde_yaml::Value::from("base_url"),
            serde_yaml::Value::from(base_url.clone()),
        );
        match &api_key {
            Some(key) => {
                m.insert(
                    serde_yaml::Value::from("api_key"),
                    serde_yaml::Value::from(key.clone()),
                );
            }
            None => {
                // "Blank to skip" normally leaves the existing key untouched
                // when editing an existing config (`enchanter config --edit`).
                // But if the base URL changed, keeping the old key (or
                // credential headers) would send it to a different (possibly
                // attacker-chosen) endpoint — clear them instead so the user
                // must re-enter a key for the new host.
                if should_clear_existing_key(false, previous_base.as_deref(), &base_url) {
                    clear_existing_credentials = true;
                }
            }
        }
    }
    let cleared_existing_credentials = if clear_existing_credentials {
        clear_stored_credentials_at(&mut root, &["model"])
    } else {
        false
    };

    write_config_value(&root, &path)?;

    if seed_files {
        seed_memory_files()?;
    }

    println!(
        "  {} Saved {}",
        "✓".green(),
        path.display().to_string().bright_white()
    );
    if cleared_existing_credentials {
        println!(
            "  {} Base URL changed — the previously stored API key and credential headers were removed so they are not sent to the new endpoint. Set a new key with `enchanter config --edit` or `--set api_key=...`.",
            "Note:".yellow()
        );
    }
    Ok(true)
}

/// First-run interactive setup wizard. Seeds memory files and prints full
/// guidance. Non-interactive stdin returns Ok(false) without writing.
pub fn run_wizard() -> Result<bool> {
    run_flow(None, true, "Setup wizard")
}

/// Interactive edit of an existing config — `enchanter config --edit`.
/// Same flow, prefilled with resolved values; never seeds memory files.
pub fn run_config_edit() -> Result<bool> {
    let config = Config::load()?;
    run_flow(Some(&config), false, "Edit config")
}

// ── non-interactive sets ──

/// Assign a possibly-dotted key (`model`, `base_url`, `api_key`, or
/// `providers.<name>.<field>`) on the root config mapping. A None value
/// removes the key.
fn split_dotted_assign(
    root: &mut serde_yaml::Value,
    key: &str,
    mut value: Option<serde_yaml::Value>,
) -> Result<()> {
    let parts: Vec<&str> = match key {
        "model" => vec!["model", "default"],
        "base_url" => vec!["model", "base_url"],
        "api_key" => vec!["model", "api_key"],
        _ => {
            let p: Vec<&str> = key.split('.').collect();
            if p.len() < 2 || p[0] != "providers" {
                bail!(
                    "Unknown config key '{}' (expected model, base_url, api_key, or providers.<name>.<field>)",
                    key
                );
            }
            p
        }
    };

    let mut node = root;
    for (i, part) in parts.iter().enumerate() {
        if i == parts.len() - 1 {
            // Consume `value` only on the final component.
            let map = as_mapping_mut(node);
            if let Some(v) = value.take() {
                map.insert(serde_yaml::Value::from(part.to_string()), v);
            } else {
                map.remove(serde_yaml::Value::from(part.to_string()));
            }
        } else {
            let map = as_mapping_mut(node);
            node = map
                .entry(serde_yaml::Value::from(part.to_string()))
                .or_insert_with(|| serde_yaml::Value::Mapping(serde_yaml::Mapping::new()));
        }
    }
    Ok(())
}

/// Raw `base_url` string under a YAML section path, used as a fallback when
/// the file does not parse cleanly into a `Config`.
fn raw_section_base_url(root: &serde_yaml::Value, section: &[&str]) -> Option<String> {
    let mut node = root;
    for part in section {
        node = node.get(*part)?;
    }
    node.get("base_url")
        .and_then(|v| v.as_str())
        .map(str::to_string)
}

/// Effective base URL a named provider resolves to from an existing config,
/// mirroring `Config::resolve_provider`'s inheritance chain.
fn provider_effective_base_url(cfg: &Config, name: &str) -> Option<String> {
    let provider = cfg.providers.get(name)?;
    Some(
        provider
            .base_url
            .clone()
            .or_else(|| cfg.model.base_url.clone())
            .or_else(|| std::env::var("ENCHANTER_BASE_URL").ok())
            .or_else(|| std::env::var("OPENAI_BASE_URL").ok())
            .unwrap_or_else(|| "https://api.openai.com/v1/chat/completions".to_string()),
    )
}

/// Remove a stored `api_key` (when non-empty) and any credential-bearing
/// `extra_headers` entries from the YAML mapping at `section`, removing the
/// `extra_headers` key itself when no headers remain. Returns true if anything
/// was removed.
fn clear_stored_credentials_at(root: &mut serde_yaml::Value, section: &[&str]) -> bool {
    let mut node = &mut *root;
    for part in section {
        let Some(map) = node.as_mapping_mut() else {
            return false;
        };
        let Some(child) = map.get_mut(*part) else {
            return false;
        };
        node = child;
    }
    let Some(map) = node.as_mapping_mut() else {
        return false;
    };

    let mut cleared = false;
    if let Some(serde_yaml::Value::String(key)) = map.remove("api_key")
        && !key.trim().is_empty()
    {
        cleared = true;
    }

    let mut remove_headers = false;
    if let Some(serde_yaml::Value::Mapping(headers)) = map.get_mut("extra_headers") {
        let credential_keys: Vec<serde_yaml::Value> = headers
            .keys()
            .filter(|k| {
                k.as_str()
                    .is_some_and(crate::config::is_credential_header_name)
            })
            .cloned()
            .collect();
        for key in credential_keys {
            if headers.remove(key).is_some() {
                cleared = true;
            }
        }
        remove_headers = headers.is_empty();
    }
    if remove_headers {
        map.remove("extra_headers");
    }
    cleared
}

/// Apply `--set KEY=VALUE` pairs to config.yaml and rewrite it. Supported keys:
/// `model`, `base_url`, `api_key` (under the top-level `model:` section), and
/// dotted `providers.<name>.<field>` for named providers. All other top-level
/// keys are preserved verbatim. Empty values remove the key.
pub fn apply_config_sets(pairs: &[(String, String)]) -> Result<()> {
    write_config_sets(&config_path(), pairs)?;

    let cfg = Config::load()?;
    println!(
        "  {} Updated {}",
        "✓".green(),
        config_path().display().to_string().bright_white()
    );
    println!("  Model:      {}", cfg.model_id());
    println!("  Base URL:   {}", cfg.base_url());
    println!(
        "  API key:    {}",
        if cfg.api_key().is_some() {
            "configured ✓".green()
        } else {
            "not set (not needed for local providers)".dimmed()
        }
    );
    Ok(())
}

fn write_config_sets(path: &std::path::Path, pairs: &[(String, String)]) -> Result<()> {
    let mut root = if path.exists() {
        let contents =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        serde_yaml::from_str::<serde_yaml::Value>(&contents)
            .with_context(|| format!("parsing config YAML from {}", path.display()))?
    } else {
        serde_yaml::Value::Mapping(serde_yaml::Mapping::new())
    };

    // Snapshot old effective endpoints before mutating so a base_url change
    // without a replacement key cannot leave the old credentials aimed at a
    // different host.
    let existing_cfg: Option<Config> = serde_yaml::from_value(root.clone()).ok();
    let old_model_base = existing_cfg
        .as_ref()
        .map(Config::base_url)
        .or_else(|| raw_section_base_url(&root, &["model"]));

    let mut touched_provider_names: Vec<String> = pairs
        .iter()
        .filter_map(|(k, _)| {
            let parts: Vec<&str> = k.split('.').collect();
            if parts.len() == 3 && parts[0] == "providers" && parts[2] == "base_url" {
                Some(parts[1].to_string())
            } else {
                None
            }
        })
        .collect();
    touched_provider_names.sort();
    touched_provider_names.dedup();
    let old_provider_bases: Vec<(String, Option<String>)> = touched_provider_names
        .iter()
        .map(|name| {
            let old = existing_cfg
                .as_ref()
                .and_then(|cfg| provider_effective_base_url(cfg, name))
                .or_else(|| raw_section_base_url(&root, &["providers", name.as_str()]));
            (name.clone(), old)
        })
        .collect();

    {
        let root_map = as_mapping_mut(&mut root);
        // Only materialize sections that this batch of keys actually touches,
        // so a providers-only --set doesn't leave an empty `model: {}`.
        if pairs
            .iter()
            .any(|(k, _)| matches!(k.as_str(), "model" | "base_url" | "api_key"))
        {
            root_map
                .entry(serde_yaml::Value::from("model"))
                .or_insert_with(|| serde_yaml::Value::Mapping(serde_yaml::Mapping::new()));
        }
        if pairs.iter().any(|(k, _)| k.starts_with("providers.")) {
            root_map
                .entry(serde_yaml::Value::from("providers"))
                .or_insert_with(|| serde_yaml::Value::Mapping(serde_yaml::Mapping::new()));
        }
    }

    for (key, value) in pairs {
        let target = if value.is_empty() {
            None
        } else {
            // Flat model fields are always strings. Dotted provider fields let
            // numbers/bools through (e.g. context_window) but keep everything
            // else — including ${VAR} references in api_key — as plain text.
            let parsed = serde_yaml::from_str::<serde_yaml::Value>(value);
            let v = match parsed {
                Ok(serde_yaml::Value::Bool(b))
                    if !matches!(key.as_str(), "model" | "base_url" | "api_key") =>
                {
                    serde_yaml::Value::Bool(b)
                }
                Ok(serde_yaml::Value::Number(n))
                    if !matches!(key.as_str(), "model" | "base_url" | "api_key") =>
                {
                    serde_yaml::Value::Number(n)
                }
                _ => serde_yaml::Value::from(value.as_str()),
            };
            Some(v)
        };
        split_dotted_assign(&mut root, key, target)?;
    }

    // Endpoint-change credential guard for `--set base_url=...` (and
    // `providers.<name>.base_url=...`): if the effective endpoint changed and
    // the batch does not provide a replacement key, drop the old stored key
    // and credential headers so they are not sent to the new host.
    let new_cfg: Option<Config> = serde_yaml::from_value(root.clone()).ok();

    if pairs.iter().any(|(k, _)| k == "base_url")
        && !pairs.iter().any(|(k, v)| k == "api_key" && !v.is_empty())
    {
        let new_base = new_cfg
            .as_ref()
            .map(Config::base_url)
            .or_else(|| raw_section_base_url(&root, &["model"]));
        let endpoint_changed = match new_base.as_deref() {
            Some(new) => should_clear_existing_key(false, old_model_base.as_deref(), new),
            // Unknown new endpoint: fail closed.
            None => true,
        };
        if endpoint_changed {
            clear_stored_credentials_at(&mut root, &["model"]);
        }
    }

    for (name, old_base) in &old_provider_bases {
        let replacement_key = pairs.iter().any(|(k, v)| {
            let parts: Vec<&str> = k.split('.').collect();
            parts.len() == 3
                && parts[0] == "providers"
                && parts[1] == name.as_str()
                && parts[2] == "api_key"
                && !v.is_empty()
        });
        if replacement_key {
            continue;
        }
        let section = ["providers", name.as_str()];
        let new_base = new_cfg
            .as_ref()
            .and_then(|cfg| provider_effective_base_url(cfg, name))
            .or_else(|| raw_section_base_url(&root, &section));
        let endpoint_changed = match new_base.as_deref() {
            Some(new) => should_clear_existing_key(false, old_base.as_deref(), new),
            None => true,
        };
        if endpoint_changed {
            clear_stored_credentials_at(&mut root, &section);
        }
    }

    write_config_value(&root, path)
}

// ── guidance ──

/// Print setup guidance explaining what was created and the next steps.
/// `fresh` is true for first-run.
pub fn print_guidance(fresh: bool) {
    let home_loc = home::enchanter_home();
    if fresh {
        println!(
            "\n  {} Setup complete. Configuration saved to {}\n",
            "✓".green(),
            home_loc.display().to_string().bright_white()
        );
    }
    println!("  {} What was created:", "⟡".bright_magenta());
    println!(
        "    {}/SOUL.md       — your agent's persona & standing instructions. Edit it to shape how the agent behaves; it is loaded into every session's system prompt.",
        home_loc.display()
    );
    println!(
        "    {}/config.yaml   — model, base_url, api_key, named providers, MCP servers. The wizard wrote the minimum; everything else has sensible defaults.",
        home_loc.display()
    );
    println!(
        "    {}/memories/     — MEMORY.md (notes) & USER.md (about you). Entries load into the prompt and old ones summarize automatically.",
        home_loc.display()
    );
    println!("  {} What you can do next:", "↳".dimmed());
    println!(
        "    - Add named providers with: enchanter config --edit   (switch with /model <name> in the REPL)"
    );
    println!(
        "    - Add MCP servers to {}/config.yaml (see README for the schema)",
        home_loc.display()
    );
    println!("    - Review resolved settings any time with: enchanter config");
    println!("    - Check token budget with: enchanter prompt --budget");
    println!("\n  Sample first commands:");
    println!("    enchanter                    # start the interactive REPL");
    println!("    enchanter -p 'hello'         # one-shot prompt, no REPL");
    println!();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_are_sane() {
        let ps = presets();
        assert_eq!(ps.len(), 5);
        for p in &ps {
            assert!(!p.id.is_empty());
            assert!(!p.base_url.is_empty());
        }
        assert!(!presets().iter().any(|p| p.id == "local" && p.key_required));
        assert!(presets().iter().any(|p| p.id == "openai" && p.key_required));
        assert!(
            presets()
                .iter()
                .any(|p| p.id == "openrouter" && p.key_required)
        );
    }

    #[test]
    fn is_configured_behavior() {
        let cfg = Config::default();
        assert!(!is_configured(&cfg));

        let mut cfg = Config::default();
        cfg.model.default = Some("gpt-4.1-mini".to_string());
        assert!(!is_configured(&cfg)); // model set, no key, remote URL → not configured

        cfg.model.base_url = Some("http://localhost:11434/v1/chat/completions".to_string());
        assert!(is_configured(&cfg)); // localhost needs no key

        cfg.model.base_url = Some("https://api.openai.com/v1/chat/completions".to_string());
        assert!(!is_configured(&cfg));

        cfg.model.api_key = Some("sk-test".to_string());
        assert!(is_configured(&cfg));
    }

    #[test]
    fn write_minimal_yaml_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");

        let mut model = serde_yaml::Mapping::new();
        model.insert(
            serde_yaml::Value::from("default"),
            serde_yaml::Value::from("gpt-4.1-mini"),
        );
        model.insert(
            serde_yaml::Value::from("base_url"),
            serde_yaml::Value::from("https://api.openai.com/v1/chat/completions"),
        );
        model.insert(
            serde_yaml::Value::from("api_key"),
            serde_yaml::Value::from("sk-test"),
        );
        let mut root = serde_yaml::Mapping::new();
        root.insert(
            serde_yaml::Value::from("config_version"),
            serde_yaml::Value::from(1u64),
        );
        root.insert(
            serde_yaml::Value::from("model"),
            serde_yaml::Value::Mapping(model),
        );

        write_config_value(&serde_yaml::Value::Mapping(root), &path).unwrap();

        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(!raw.contains("null"));
        assert!(raw.contains("config_version: 1"));

        let cfg: Config = serde_yaml::from_str(&raw).unwrap();
        assert_eq!(cfg.config_version, 1);
        assert_eq!(cfg.model.default.as_deref(), Some("gpt-4.1-mini"));
        assert_eq!(
            cfg.model.base_url.as_deref(),
            Some("https://api.openai.com/v1/chat/completions")
        );
        assert_eq!(cfg.model.api_key.as_deref(), Some("sk-test"));
    }

    #[test]
    fn apply_config_sets_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        std::fs::write(
            &path,
            "config_version: 1\nmodel:\n  default: old-model\nagent:\n  max_turns: 5\n",
        )
        .unwrap();

        write_config_sets(
            &path,
            &[
                ("model".to_string(), "new-model".to_string()),
                ("api_key".to_string(), "sk-new".to_string()),
            ],
        )
        .unwrap();

        let cfg: Config = serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(cfg.model.default.as_deref(), Some("new-model"));
        assert_eq!(cfg.model.api_key.as_deref(), Some("sk-new"));
        assert_eq!(cfg.agent.max_turns, Some(5)); // unrelated section preserved

        // Dotted providers.<name>.<field> creates the providers map.
        write_config_sets(
            &path,
            &[(
                "providers.groq.model".to_string(),
                "llama-3.3-70b-versatile".to_string(),
            )],
        )
        .unwrap();
        let cfg: Config = serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(
            cfg.providers
                .get("groq")
                .and_then(|p| p.model.clone())
                .as_deref(),
            Some("llama-3.3-70b-versatile")
        );

        // Empty value removes the api_key.
        write_config_sets(&path, &[("api_key".to_string(), String::new())]).unwrap();
        let cfg: Config = serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(cfg.model.api_key.as_deref(), None);
        assert_eq!(cfg.model.default.as_deref(), Some("new-model"));
    }

    #[test]
    fn should_clear_existing_key_behavior() {
        // A newly provided key is never "cleared".
        assert!(!should_clear_existing_key(
            true,
            Some("https://old.example/v1"),
            "https://new.example/v1"
        ));
        // Blank key with unchanged endpoint preserves the stored key.
        assert!(!should_clear_existing_key(
            false,
            Some("https://api.openai.com/v1/chat/completions"),
            "https://api.openai.com/v1/chat/completions"
        ));
        // Blank key with a changed endpoint clears the old key.
        assert!(should_clear_existing_key(
            false,
            Some("https://old.example/v1"),
            "https://new.example/v1"
        ));
        // Blank key with no previously stored endpoint also clears.
        assert!(should_clear_existing_key(
            false,
            None,
            "https://new.example/v1"
        ));
    }

    #[test]
    fn should_clear_existing_key_default_url_case() {
        let mut cfg = Config::default();
        cfg.model.api_key = Some("sk-old".to_string());
        // An existing key with an implicit default base URL stays when the
        // prefilled default URL is unchanged.
        let previous = cfg.base_url();
        assert!(!should_clear_existing_key(
            false,
            Some(previous.as_str()),
            "https://api.openai.com/v1/chat/completions"
        ));
        // Pointing at a different endpoint still clears.
        assert!(should_clear_existing_key(
            false,
            Some(previous.as_str()),
            "https://attacker.example/v1/chat/completions"
        ));
    }

    #[test]
    fn write_config_sets_clears_credentials_on_base_url_change() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        std::fs::write(
            &path,
            "config_version: 1\nmodel:\n  default: old-model\n  base_url: https://old.example/v1\n  api_key: sk-old\n  extra_headers:\n    Authorization: Bearer old\n    X-Api-Key: old-key\n    X-Custom: keep-me\n",
        )
        .unwrap();

        write_config_sets(
            &path,
            &[("base_url".to_string(), "https://new.example/v1".to_string())],
        )
        .unwrap();

        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(!raw.contains("sk-old"), "old key survived: {raw}");
        assert!(!raw.contains("Bearer old"), "auth header survived: {raw}");
        let cfg: Config = serde_yaml::from_str(&raw).unwrap();
        assert_eq!(
            cfg.model.base_url.as_deref(),
            Some("https://new.example/v1")
        );
        assert_eq!(cfg.model.api_key, None);
        assert_eq!(cfg.model.default.as_deref(), Some("old-model"));
        let headers = cfg.model.extra_headers.expect("non-credential header kept");
        assert_eq!(headers.len(), 1);
        assert_eq!(headers.get("X-Custom").map(String::as_str), Some("keep-me"));
    }

    #[test]
    fn write_config_sets_clears_only_credential_headers_key_when_empty() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        std::fs::write(
            &path,
            "config_version: 1\nmodel:\n  default: old-model\n  base_url: https://old.example/v1\n  api_key: sk-old\n  extra_headers:\n    Authorization: Bearer old\n",
        )
        .unwrap();

        write_config_sets(
            &path,
            &[("base_url".to_string(), "https://new.example/v1".to_string())],
        )
        .unwrap();

        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(
            !raw.contains("extra_headers"),
            "empty extra_headers kept: {raw}"
        );
    }

    #[test]
    fn write_config_sets_keeps_new_key_on_base_url_change() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        std::fs::write(
            &path,
            "config_version: 1\nmodel:\n  default: old-model\n  base_url: https://old.example/v1\n  api_key: sk-old\n  extra_headers:\n    Authorization: Bearer old\n",
        )
        .unwrap();

        write_config_sets(
            &path,
            &[
                ("base_url".to_string(), "https://new.example/v1".to_string()),
                ("api_key".to_string(), "sk-new".to_string()),
            ],
        )
        .unwrap();

        let cfg: Config = serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(cfg.model.api_key.as_deref(), Some("sk-new"));
        assert!(
            cfg.model
                .extra_headers
                .as_ref()
                .is_some_and(|h| h.contains_key("Authorization"))
        );
    }

    #[test]
    fn write_config_sets_clears_provider_credentials_on_base_url_change() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        std::fs::write(
            &path,
            "config_version: 1\nproviders:\n  foo:\n    model: m\n    base_url: https://old.example/v1\n    api_key: sk-prov\n    extra_headers:\n      X-Api-Key: prov-key\n      X-Custom: keep-me\n",
        )
        .unwrap();

        write_config_sets(
            &path,
            &[(
                "providers.foo.base_url".to_string(),
                "https://new.example/v1".to_string(),
            )],
        )
        .unwrap();

        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(!raw.contains("sk-prov"), "provider key survived: {raw}");
        assert!(
            !raw.contains("prov-key"),
            "provider auth header survived: {raw}"
        );
        let cfg: Config = serde_yaml::from_str(&raw).unwrap();
        let foo = cfg.providers.get("foo").unwrap();
        assert_eq!(foo.base_url.as_deref(), Some("https://new.example/v1"));
        assert_eq!(foo.api_key, None);
        let headers = foo
            .extra_headers
            .as_ref()
            .expect("non-credential header kept");
        assert_eq!(headers.len(), 1);
        assert_eq!(headers.get("X-Custom").map(String::as_str), Some("keep-me"));
    }

    #[test]
    fn write_config_sets_preserves_key_for_unchanged_implicit_default_url() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        std::fs::write(
            &path,
            "config_version: 1\nmodel:\n  default: old-model\n  api_key: sk-old\n",
        )
        .unwrap();

        write_config_sets(
            &path,
            &[(
                "base_url".to_string(),
                "https://api.openai.com/v1/chat/completions".to_string(),
            )],
        )
        .unwrap();

        let cfg: Config = serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(cfg.model.api_key.as_deref(), Some("sk-old"));

        // A genuinely different endpoint still clears the key.
        write_config_sets(
            &path,
            &[("base_url".to_string(), "https://new.example/v1".to_string())],
        )
        .unwrap();
        let cfg: Config = serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(cfg.model.api_key, None);
    }

    #[cfg(unix)]
    #[test]
    fn write_config_value_is_owner_only_without_api_key() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        // Config with a non-api_key secret (web.auth_token) and no api_key.
        let root: serde_yaml::Value =
            serde_yaml::from_str("config_version: 1\nweb:\n  auth_token: secret-token\n").unwrap();
        write_config_value(&root, &path).unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "config files must always be owner-only");
    }

    #[test]
    fn seed_memory_files() {
        let dir = tempfile::tempdir().unwrap();
        seed_memory_files_at(dir.path()).unwrap();
        assert!(dir.path().join("MEMORY.md").exists());
        assert!(dir.path().join("USER.md").exists());

        // Existing files are left untouched.
        std::fs::write(dir.path().join("MEMORY.md"), "keep me").unwrap();
        seed_memory_files_at(dir.path()).unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.path().join("MEMORY.md")).unwrap(),
            "keep me"
        );
    }

    #[cfg(unix)]
    #[test]
    fn seed_memory_files_are_private() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let mem = dir.path().join("memories");
        seed_memory_files_at(&mem).unwrap();
        let mode = |p: &std::path::Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&mem), 0o700);
        assert_eq!(mode(&mem.join("MEMORY.md")), 0o600);
        assert_eq!(mode(&mem.join("USER.md")), 0o600);
    }
}
