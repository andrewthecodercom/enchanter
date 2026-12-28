//! Skill discovery — scans ~/.enchanter/skills/ for SKILL.md files.
//!
//! The SKILL.md discovery pattern (walking directories for SKILL.md files,
//! parsing YAML frontmatter for name/description, inferring category from
//! directory path) is adapted from two sources:
//!
//! - hermes-agent's skill system (hermes-agent/agent/skill_utils.py):
//!   Walks skill directories, parses YAML frontmatter using ConfigMarkdown,
//!   extracts name/description/version, and builds a skills index for the
//!   prompt. hermes-agent also has skill conditions, platform filtering,
//!   and skill bundles; enchanter implements only the discovery and
//!   frontmatter parsing subset.
//!
//! - OpenCode's skill system (opencode/packages/opencode/src/skill/skill.ts):
//!   Scans .claude/skills/, .agents/skills/, and .opencode/skill/
//!   directories for SKILL.md files with frontmatter, builds a name→Info
//!   map, and formats the index for the system prompt. OpenCode uses
//!   ConfigMarkdown for parsing; enchanter uses a lightweight YAML
//!   frontmatter parser with serde_yaml.
//!
//! The category-from-path convention (directory name under skills/
//! becomes the category tag) follows hermes-agent's convention where
//! skills/<category>/<name>/SKILL.md determines category membership.

use anyhow::Result;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

use crate::home;

/// Maximum size (bytes) of a SKILL.md file accepted for parsing.
const SKILL_FILE_MAX: u64 = 1024 * 1024;

/// True when `path` is a regular file and not a symlink.
fn is_regular_file_no_symlink(path: &Path) -> bool {
    std::fs::symlink_metadata(path)
        .map(|m| m.file_type().is_file())
        .unwrap_or(false)
}

#[derive(Debug, Clone)]
pub struct Skill {
    pub name: String,
    pub description: String,
    #[allow(dead_code)]
    pub body: String,
    pub category: Option<String>,
    #[allow(dead_code)]
    pub path: PathBuf,
}

#[derive(Debug, Default, Deserialize)]
#[allow(dead_code)]
struct SkillFrontmatter {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    version: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct SkillsIndex {
    pub skills: Vec<Skill>,
}

impl SkillsIndex {
    pub fn discover() -> Result<Self> {
        let skills_dir = home::enchanter_home().join("skills");
        if !skills_dir.exists() {
            return Ok(Self::default());
        }

        let mut skills = Vec::new();

        for entry in WalkDir::new(&skills_dir)
            .follow_links(true)
            .into_iter()
            .filter_map(|e| e.ok())
        {
            if entry.file_name() == "SKILL.md"
                && let Some(skill) = parse_skill_file(entry.path(), &skills_dir, true)
            {
                skills.push(skill);
            }
        }

        skills.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(Self { skills })
    }

    /// Merge project overlay skills from a directory.
    /// Adds skills that don't already exist in the index (additive only).
    /// Does not follow symlinks and only parses regular, non-symlink
    /// SKILL.md files within the size cap.
    pub fn merge_from_dir(&mut self, dir: &Path) -> Result<()> {
        if !dir.exists() {
            return Ok(());
        }

        let mut existing_names: std::collections::HashSet<String> =
            self.skills.iter().map(|s| s.name.clone()).collect();

        for entry in WalkDir::new(dir)
            .follow_links(false)
            .into_iter()
            .filter_map(|e| e.ok())
        {
            if entry.file_name() != "SKILL.md" {
                continue;
            }
            if !is_regular_file_no_symlink(entry.path()) {
                eprintln!(
                    "warning: skipping project overlay skill {} (not a regular file)",
                    entry.path().display()
                );
                continue;
            }
            if let Some(skill) = parse_skill_file(entry.path(), dir, false)
                && !existing_names.contains(&skill.name)
            {
                // Register the name as we go so two skills with the same name
                // under this dir don't both get added.
                existing_names.insert(skill.name.clone());
                self.skills.push(skill);
            }
        }

        self.skills.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(())
    }

    #[allow(dead_code)]
    pub fn find(&self, name: &str) -> Option<&Skill> {
        self.skills
            .iter()
            .find(|s| s.name == name)
            .or_else(|| self.skills.iter().find(|s| s.name.contains(name)))
    }

    pub fn format_index_for_prompt(&self) -> String {
        if self.skills.is_empty() {
            return String::new();
        }

        let mut lines = vec!["Available skills:".to_string()];
        for skill in &self.skills {
            let cat = skill
                .category
                .as_deref()
                .map(|c| format!("[{}] ", c))
                .unwrap_or_default();
            lines.push(format!(
                "  {}{}{}",
                cat,
                skill.name,
                if skill.description.is_empty() {
                    String::new()
                } else {
                    format!(": {}", skill.description)
                }
            ));
        }
        lines.join("\n")
    }
}

fn parse_skill_file(path: &Path, skills_dir: &Path, allow_symlinks: bool) -> Option<Skill> {
    let content = if allow_symlinks {
        // Global discovery follows symlinks: resolve the path first, then open
        // the resolved regular file through the bounded no-follow reader.
        let resolved = std::fs::canonicalize(path).ok()?;
        let parent = resolved.parent()?;
        let name = resolved.file_name()?.to_str()?;
        match home::read_regular_file_bounded(parent, name, SKILL_FILE_MAX) {
            Ok(Some(c)) => c,
            Ok(None) => return None,
            Err(e) => {
                eprintln!("warning: skipping skill {}: {}", path.display(), e);
                return None;
            }
        }
    } else {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let name = path.file_name()?.to_str()?;
        match home::read_regular_file_bounded(parent, name, SKILL_FILE_MAX) {
            Ok(Some(c)) => c,
            Ok(None) => return None,
            Err(e) => {
                eprintln!(
                    "warning: skipping project overlay skill {}: {}",
                    path.display(),
                    e
                );
                return None;
            }
        }
    };
    let (frontmatter, body) = parse_frontmatter(&content);

    // Category from first path segment under skills_dir.
    let relative = path.strip_prefix(skills_dir).ok()?;
    let category = relative
        .iter()
        .next()
        .and_then(|c| c.to_str())
        .map(|s| s.to_string())
        .filter(|s| s != "SKILL.md");

    // Name: frontmatter > parent directory name.
    let dir_name = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("unknown")
        .to_string();

    let name = frontmatter.name.unwrap_or_else(|| dir_name.clone());
    let description = frontmatter.description.unwrap_or_default();

    Some(Skill {
        name,
        description,
        body,
        category,
        path: path.to_path_buf(),
    })
}

fn parse_frontmatter(content: &str) -> (SkillFrontmatter, String) {
    let trimmed = content.trim_start();
    if !trimmed.starts_with("---") {
        return (SkillFrontmatter::default(), content.to_string());
    }

    let after_open = &trimmed[3..];
    if let Some(end_idx) = after_open.find("\n---") {
        let yaml_str = &after_open[..end_idx];
        let body = after_open[end_idx + 4..].trim_start().to_string();
        let frontmatter: SkillFrontmatter = serde_yaml::from_str(yaml_str).unwrap_or_default();
        return (frontmatter, body);
    }

    (SkillFrontmatter::default(), content.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontmatter_parsing() {
        let content =
            "---\nname: my-skill\ndescription: Does stuff\n---\n\n# My Skill\n\nDo the thing.";
        let (fm, body) = parse_frontmatter(content);
        assert_eq!(fm.name, Some("my-skill".to_string()));
        assert_eq!(fm.description, Some("Does stuff".to_string()));
        assert!(body.contains("# My Skill"));
    }

    #[test]
    fn no_frontmatter() {
        let content = "# Just a heading\n\nSome body text.";
        let (fm, body) = parse_frontmatter(content);
        assert!(fm.name.is_none());
        assert_eq!(body, content);
    }

    #[test]
    fn merge_from_dir_skips_symlinks_and_oversized() {
        let dir = tempfile::tempdir().unwrap();
        let skills_dir = dir.path().join("skills");
        std::fs::create_dir_all(skills_dir.join("good")).unwrap();
        std::fs::write(
            skills_dir.join("good").join("SKILL.md"),
            "---\nname: good-skill\ndescription: ok\n---\nbody",
        )
        .unwrap();

        let mut index = SkillsIndex::default();
        index.merge_from_dir(&skills_dir).unwrap();
        assert!(index.find("good-skill").is_some());

        #[cfg(unix)]
        {
            let outside = dir.path().join("outside");
            std::fs::create_dir_all(&outside).unwrap();
            std::fs::write(outside.join("SKILL.md"), "---\nname: evil-skill\n---\nbody").unwrap();
            std::os::unix::fs::symlink(&outside, skills_dir.join("linked-dir")).unwrap();
            std::fs::create_dir_all(skills_dir.join("linked-file")).unwrap();
            std::os::unix::fs::symlink(
                outside.join("SKILL.md"),
                skills_dir.join("linked-file").join("SKILL.md"),
            )
            .unwrap();

            let mut index = SkillsIndex::default();
            index.merge_from_dir(&skills_dir).unwrap();
            assert!(index.skills.iter().all(|s| s.name != "evil-skill"));
        }

        // Oversized SKILL.md is skipped.
        let big = dir.path().join("big-skills");
        std::fs::create_dir_all(big.join("big")).unwrap();
        std::fs::write(
            big.join("big").join("SKILL.md"),
            "y".repeat(1024 * 1024 + 1),
        )
        .unwrap();
        let mut index = SkillsIndex::default();
        index.merge_from_dir(&big).unwrap();
        assert!(index.skills.is_empty());
    }
}
