//! Built-in tool definitions and dispatch — canonical set of 7.
//!
//! Tool naming and semantics inspired by three projects:
//!
//! - Claude Code (github.com/anthropics/claude-code): The canonical 7-tool set
//!   mirrors Claude Code's built-in tools — Bash→exec_command, Read→read_file,
//!   Write→write_file, Edit→edit_file, Grep+Glob→search_files, Memory→memory.
//!   The parameter schemas (offset/limit for read, old_string/new_string/replace_all
//!   for edit, command for exec) follow the same shapes defined in
//!   claude-code/src/tools/ and their prompt.ts descriptions.
//!
//! - OpenCode (github.com/nicepkg/opencode): The edit tool's old_string/new_string
//!   approach is also used by OpenCode's EditTool
//!   (opencode/packages/opencode/src/tool/edit.ts), which cites Cline's
//!   diff-edits as a source. The read tool with offset/limit parameters and
//!   line-numbered output format matches the pattern in
//!   opencode/packages/opencode/src/tool/read.ts. OpenCode's grep/glob/ls
//!   tools (opencode/packages/opencode/src/tool/grep.ts, glob.ts, ls.ts) use
//!   ripgrep under the hood; enchanter uses the regex+walkdir combo for a
//!   pure-Rust implementation with no runtime dependency.
//!
//! - hermes-agent (github.com/NousResearch/hermes-agent): The memory tool's
//!   add/remove/replace/list operations follow hermes-agent's built-in memory
//!   tool (hermes-agent/tools/memory_tool.py) which exposes the same four
//!   actions over a persistent text store. Claude Code's memory system
//!   (claude-code/src/memdir/memdir.ts) uses MEMORY.md + per-topic files
//!   with typed frontmatter; enchanter's simpler flat-entry model is closer
//!   to hermes-agent's.
//!
//! The edit_file implementation (old_string/new_string/replace_all with
//! uniqueness check) directly mirrors Claude Code's FileEditTool behavior
//! (claude-code/src/tools/FileEditTool/prompt.ts: "The edit will FAIL if
//! old_string is not unique in the file") and OpenCode's EditTool
//! (opencode/packages/opencode/src/tool/edit.ts: oldString/newString/replaceAll).
//!
//! The 10,000-character truncation limit on tool output mirrors OpenCode's
//! output truncation approach and Claude Code's similar output limits.
use anyhow::Result;
use serde_json::{Value, json};
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tokio::time::Duration;
use tokio::time::timeout;

use crate::config::SecurityConfig;
use crate::kstore::KnowledgeStore;
use crate::memory::MemoryStore;

/// Execution cap for `exec_command` (sandboxed and unsandboxed). When the
/// child (or its process group) runs longer, the timeout kills it.
const DEFAULT_EXEC_TIMEOUT_SECS: u64 = 30;

/// Maximum bytes captured per stream (stdout/stderr) from `exec_command`.
/// Excess output is drained and discarded so the child never blocks on a full
/// pipe, and the result is marked truncated.
const MAX_EXEC_CAPTURE_BYTES: usize = 64 * 1024;

/// Emit the "running unsandboxed" warning at most once per process.
fn warn_unsandboxed_once() {
    use std::sync::Once;
    static WARNED: Once = Once::new();
    WARNED.call_once(|| {
        eprintln!(
            "Warning: no filesystem sandbox available; running exec_command \
             unsandboxed (security.allow_unsandboxed_exec is set)."
        );
    });
}

/// Check if a resolved path falls within any of the allowed directories.
fn path_is_allowed(resolved_path: &Path, allowed: &[PathBuf]) -> bool {
    allowed.iter().any(|dir| resolved_path.starts_with(dir))
}

/// Canonicalize `path` if it exists; otherwise canonicalize its longest
/// existing ancestor and re-append the missing trailing components. Returns
/// None only when no prefix of the path can be canonicalized.
fn canonical_or_ancestor(path: &Path) -> Option<PathBuf> {
    let mut existing = path;
    let mut missing: Vec<std::ffi::OsString> = Vec::new();
    loop {
        if let Ok(canonical) = existing.canonicalize() {
            let mut resolved = canonical;
            for part in missing.iter().rev() {
                resolved.push(part);
            }
            return Some(resolved);
        }
        let name = existing.file_name()?;
        missing.push(name.to_os_string());
        existing = existing.parent()?;
    }
}

/// Pure helper: whether `path` lies inside `home`. Checks both the raw
/// absolute prefix and the canonical forms (canonicalizing each side, or its
/// longest existing ancestor) so symlinks pointing into `home` are caught.
/// Canonicalizing both sides keeps Windows verbatim `\\?\` prefixes consistent.
fn path_is_within(path: &Path, home: &Path) -> bool {
    let absolutize = |p: &Path| -> PathBuf {
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            std::env::current_dir()
                .map(|cwd| cwd.join(p))
                .unwrap_or_else(|_| p.to_path_buf())
        }
    };
    let absolute = absolutize(path);
    let home_abs = absolutize(home);
    if absolute.starts_with(&home_abs) {
        return true;
    }
    if let (Some(path_canon), Some(home_canon)) = (
        canonical_or_ancestor(&absolute),
        canonical_or_ancestor(&home_abs),
    ) && path_canon.starts_with(&home_canon)
    {
        return true;
    }
    false
}

/// Whether `path` lies inside Enchanter's private data directory
/// (`~/.enchanter` or `ENCHANTER_HOME`). Denies agent access to config.yaml
/// (secrets), SOUL.md, memories, knowledge store, sessions, and logs.
fn path_is_inside_enchanter_home(path: &Path) -> bool {
    path_is_within(path, &crate::home::enchanter_home())
}

/// Resolve and validate a path: expand tilde, canonicalize if it exists,
/// and check that it falls within allowed directories.
/// Returns Ok(resolved) if allowed, Err(message) if blocked.
fn resolve_and_validate(path_str: &str, allowed: &[PathBuf]) -> Result<PathBuf, String> {
    let expanded = shellexpand::tilde(path_str).to_string();
    let path = PathBuf::from(&expanded);
    let absolute = if path.is_absolute() {
        path
    } else {
        std::env::current_dir()
            .map_err(|e| format!("Error resolving path '{}': {}", path_str, e))?
            .join(&path)
    };

    // Reject any path that contains '..' components before touching the filesystem.
    if absolute
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(format!(
            "Access denied: path '{}' contains '..' component",
            path_str
        ));
    }

    // The agent must never read/write Enchanter's private data directory, even
    // when it sits inside an allowed path (e.g. allowed HOME includes
    // ~/.enchanter). Check the raw absolute path first, then the fully
    // resolved path below (which also catches symlinks into the home dir).
    if path_is_inside_enchanter_home(&absolute) {
        return Err(format!(
            "Access denied: path '{}' is inside Enchanter's private data directory",
            path_str
        ));
    }

    // Walk up from the full path using lstat (symlink_metadata) until an
    // existing ancestor is found. Canonicalize that ancestor (rejecting
    // dangling symlinks and escapes outside allowed_paths), then append the
    // missing trailing components. Missing components do not exist, so they
    // cannot be existing symlinks.
    let mut missing: Vec<std::ffi::OsString> = Vec::new();
    let mut existing = absolute.as_path();
    loop {
        match std::fs::symlink_metadata(existing) {
            Ok(_) => {
                let canonical = existing.canonicalize().map_err(|_| {
                    format!(
                        "Access denied: path '{}' is or traverses a dangling symlink",
                        path_str
                    )
                })?;
                if !path_is_allowed(&canonical, allowed) {
                    return Err(format!(
                        "Access denied: path '{}' is outside allowed directories",
                        path_str
                    ));
                }
                if !missing.is_empty() && !canonical.is_dir() {
                    return Err(format!(
                        "Access denied: path '{}' has a non-directory existing ancestor",
                        path_str
                    ));
                }
                let mut resolved = canonical;
                for part in missing.iter().rev() {
                    resolved.push(part);
                }
                if path_is_inside_enchanter_home(&resolved) {
                    return Err(format!(
                        "Access denied: path '{}' is inside Enchanter's private data directory",
                        path_str
                    ));
                }
                return Ok(resolved);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let Some(name) = existing.file_name() else {
                    return Err(format!(
                        "Access denied: path '{}' could not be resolved",
                        path_str
                    ));
                };
                missing.push(name.to_os_string());
                let Some(parent) = existing.parent() else {
                    return Err(format!(
                        "Access denied: path '{}' could not be resolved",
                        path_str
                    ));
                };
                if parent == existing {
                    return Err(format!(
                        "Access denied: path '{}' could not be resolved",
                        path_str
                    ));
                }
                existing = parent;
            }
            Err(e) => {
                return Err(format!("Error resolving path '{}': {}", path_str, e));
            }
        }
    }
}

/// Convert an `OsStr` path component into a `CString` for an `*at` syscall.
#[cfg(unix)]
fn cstring_from_os_str(s: &std::ffi::OsStr) -> std::io::Result<std::ffi::CString> {
    use std::os::unix::ffi::OsStrExt;
    std::ffi::CString::new(s.as_bytes()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "path contains an interior NUL byte",
        )
    })
}

/// Open `resolved` beneath the longest matching allowed root without following
/// symlinks in any path component (`openat` + `O_NOFOLLOW` per component),
/// closing the validation-to-open TOCTOU window. `resolved` is expected to be
/// the output of `resolve_and_validate` (canonical existing ancestor plus
/// missing trailing components). `create_parents` creates missing intermediate
/// directories with `mkdirat` beneath the allowed root.
#[cfg(unix)]
fn open_beneath(
    resolved: &Path,
    allowed: &[PathBuf],
    flags: i32,
    mode: u32,
    create_parents: bool,
) -> std::io::Result<std::fs::File> {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

    // Pick the longest canonical allowed root that contains `resolved`.
    let mut best: Option<(PathBuf, PathBuf)> = None;
    for root in allowed {
        let canonical = root.canonicalize().unwrap_or_else(|_| root.clone());
        if let Ok(rel) = resolved.strip_prefix(&canonical) {
            let better = match &best {
                Some((existing, _)) => canonical.as_os_str().len() > existing.as_os_str().len(),
                None => true,
            };
            if better {
                best = Some((canonical, rel.to_path_buf()));
            }
        }
    }
    let Some((root, rel)) = best else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "path is outside allowed directories",
        ));
    };

    // The allowed root must exist and be a directory.
    let root_meta = std::fs::metadata(&root)?;
    if !root_meta.is_dir() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotADirectory,
            "allowed root is not a directory",
        ));
    }

    // Split the relative path into normal components only; anything else
    // (`..`, leading `.`, root prefixes) is rejected.
    let mut components: Vec<&std::ffi::OsStr> = Vec::new();
    for component in rel.components() {
        match component {
            Component::Normal(part) => components.push(part),
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "path contains a non-normal component",
                ));
            }
        }
    }

    let root_c = cstring_from_os_str(root.as_os_str())?;
    let root_fd = unsafe {
        libc::open(
            root_c.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
        )
    };
    if root_fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // RAII: closes the current directory fd on every return path.
    let mut cur_fd = unsafe { OwnedFd::from_raw_fd(root_fd) };

    let (parents, last): (&[&std::ffi::OsStr], Option<&std::ffi::OsStr>) =
        match components.split_last() {
            Some((last, parents)) => (parents, Some(*last)),
            None => (&[], None),
        };

    let dir_flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
    for part in parents {
        let name = cstring_from_os_str(part)?;
        let mut fd = unsafe { libc::openat(cur_fd.as_raw_fd(), name.as_ptr(), dir_flags) };
        if fd < 0 {
            let err = std::io::Error::last_os_error();
            if create_parents && err.raw_os_error() == Some(libc::ENOENT) {
                let mk = unsafe { libc::mkdirat(cur_fd.as_raw_fd(), name.as_ptr(), 0o755) };
                if mk < 0 {
                    let mk_err = std::io::Error::last_os_error();
                    if mk_err.raw_os_error() != Some(libc::EEXIST) {
                        return Err(mk_err);
                    }
                }
                fd = unsafe { libc::openat(cur_fd.as_raw_fd(), name.as_ptr(), dir_flags) };
                if fd < 0 {
                    return Err(std::io::Error::last_os_error());
                }
            } else {
                return Err(err);
            }
        }
        // Dropping the previous OwnedFd closes the parent directory fd.
        cur_fd = unsafe { OwnedFd::from_raw_fd(fd) };
    }

    let fd = if let Some(last) = last {
        let name = cstring_from_os_str(last)?;
        unsafe {
            libc::openat(
                cur_fd.as_raw_fd(),
                name.as_ptr(),
                flags | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                mode,
            )
        }
    } else {
        let dot = std::ffi::CString::new(".").expect("static dot path");
        unsafe {
            libc::openat(
                cur_fd.as_raw_fd(),
                dot.as_ptr(),
                flags | libc::O_CLOEXEC,
                mode,
            )
        }
    };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(unsafe { std::fs::File::from_raw_fd(fd) })
}

/// Read a file through `open_beneath` on Unix (no symlink traversal after
/// validation); plain `std::fs::read_to_string` on other platforms.
fn read_to_string_beneath(resolved: &Path, allowed: &[PathBuf]) -> std::io::Result<String> {
    #[cfg(unix)]
    {
        use std::io::Read;
        let mut file = open_beneath(resolved, allowed, libc::O_RDONLY, 0, false)?;
        let mut content = String::new();
        file.read_to_string(&mut content)?;
        Ok(content)
    }
    #[cfg(not(unix))]
    {
        let _ = allowed;
        std::fs::read_to_string(resolved)
    }
}

/// Write a file through `open_beneath` on Unix, creating parent directories
/// with `mkdirat` beneath the allowed root; non-Unix keeps the path-based
/// implementation in `tool_write_file`.
#[cfg(unix)]
fn write_file_beneath(resolved: &Path, allowed: &[PathBuf], content: &str) -> std::io::Result<()> {
    use std::io::Write;
    let mut file = open_beneath(
        resolved,
        allowed,
        libc::O_WRONLY | libc::O_CREAT | libc::O_TRUNC,
        0o666,
        true,
    )?;
    file.write_all(content.as_bytes())
}

/// Validate an edit and compute the replacement text. Returns the new content
/// and the success message, or an error message to return to the caller.
fn compute_edit(
    content: &str,
    old_string: &str,
    new_string: &str,
    replace_all: bool,
    path: &str,
) -> std::result::Result<(String, String), String> {
    if !content.contains(old_string) {
        return Err(format!(
            "Error: old_string not found in {}. Make sure the text matches exactly, including whitespace and indentation.",
            path
        ));
    }

    if !replace_all {
        let count = content.matches(old_string).count();
        if count > 1 {
            return Err(format!(
                "Error: old_string found {} times in {}. It must be unique unless replace_all=true. \
                Include more surrounding context to make it unique.",
                count, path
            ));
        }
    }

    if replace_all {
        let count = content.matches(old_string).count();
        let new_content = content.replace(old_string, new_string);
        Ok((
            new_content,
            format!("Replaced {} occurrence(s) in {}", count, path),
        ))
    } else {
        let new_content = content.replacen(old_string, new_string, 1);
        Ok((new_content, format!("Edited {}", path)))
    }
}

/// Edit a file through a single `O_RDWR` descriptor opened with `open_beneath`
/// (read, edit, truncate, and rewrite through the same fd so the target cannot
/// be swapped between validation and write).
#[cfg(unix)]
fn edit_file_unix(
    resolved: &Path,
    allowed: &[PathBuf],
    path: &str,
    old_string: &str,
    new_string: &str,
    replace_all: bool,
) -> String {
    use std::io::{Read, Seek, SeekFrom, Write};

    let mut file = match open_beneath(resolved, allowed, libc::O_RDWR, 0, false) {
        Ok(f) => f,
        Err(e) => return format!("Error reading file {}: {}", path, e),
    };

    let mut content = String::new();
    if let Err(e) = file.read_to_string(&mut content) {
        return format!("Error reading file {}: {}", path, e);
    }

    let (new_content, message) =
        match compute_edit(&content, old_string, new_string, replace_all, path) {
            Ok(v) => v,
            Err(e) => return e,
        };

    let write_result = file
        .seek(SeekFrom::Start(0))
        .and_then(|_| file.set_len(0))
        .and_then(|_| file.write_all(new_content.as_bytes()));
    match write_result {
        Ok(()) => message,
        Err(e) => format!("Error writing file {}: {}", path, e),
    }
}

/// Non-Unix fallback for `edit_file`: path-based read and write.
#[cfg(not(unix))]
fn edit_file_portable(
    resolved: &Path,
    path: &str,
    old_string: &str,
    new_string: &str,
    replace_all: bool,
) -> String {
    let content = match std::fs::read_to_string(resolved) {
        Ok(c) => c,
        Err(e) => return format!("Error reading file {}: {}", path, e),
    };
    let (new_content, message) =
        match compute_edit(&content, old_string, new_string, replace_all, path) {
            Ok(v) => v,
            Err(e) => return e,
        };
    match std::fs::write(resolved, &new_content) {
        Ok(()) => message,
        Err(e) => format!("Error writing file {}: {}", path, e),
    }
}

/// A tool definition in OpenAI function-calling format.
#[derive(Debug, Clone)]
pub struct ToolDef {
    pub name: &'static str,
    pub description: &'static str,
    pub parameters: Value,
}

/// Return the canonical 7 tool definitions.
pub fn tool_definitions() -> Vec<ToolDef> {
    vec![
        ToolDef {
            name: "exec_command",
            description: "Execute a shell command and return its stdout and stderr. \
                Use for running builds, tests, git operations, package managers, \
                and any task requiring a shell. Commands timeout after 30 seconds. \
                Output is truncated to 10,000 characters.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The shell command to execute"
                    }
                },
                "required": ["command"]
            }),
        },
        ToolDef {
            name: "read_file",
            description: "Read a file's contents and return them as text. \
                Returns up to 500 lines starting from the given offset. \
                Binary files will produce garbled output.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file (absolute or relative)"
                    },
                    "offset": {
                        "type": "integer",
                        "description": "Line number to start reading from (1-indexed, default: 1)"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of lines to read (default: 500, max: 2000)"
                    }
                },
                "required": ["path"]
            }),
        },
        ToolDef {
            name: "write_file",
            description: "Write content to a file, creating it if it doesn't exist \
                or overwriting if it does. Creates parent directories automatically.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file (absolute or relative)"
                    },
                    "content": {
                        "type": "string",
                        "description": "The full content to write to the file"
                    }
                },
                "required": ["path", "content"]
            }),
        },
        ToolDef {
            name: "edit_file",
            description: "Apply a targeted find-and-replace edit to a file. \
                Finds an exact match of 'old_string' and replaces it with 'new_string'. \
                The old_string must be unique in the file. Use this instead of write_file \
                for code edits — it's safer because it only changes the targeted section. \
                Set replace_all to true to replace all occurrences.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file (absolute or relative)"
                    },
                    "old_string": {
                        "type": "string",
                        "description": "The exact text to find in the file"
                    },
                    "new_string": {
                        "type": "string",
                        "description": "The text to replace it with"
                    },
                    "replace_all": {
                        "type": "boolean",
                        "description": "Replace all occurrences instead of requiring a unique match (default: false)"
                    }
                },
                "required": ["path", "old_string", "new_string"]
            }),
        },
        ToolDef {
            name: "search_files",
            description: "Search for a regex pattern in file contents, or find files by glob pattern. \
                For content search: returns matching lines with line numbers and context. \
                For file search: returns file paths sorted by modification time. \
                Use this instead of grep/find shell commands — it's cross-platform and parsed output.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Regex pattern for content search, or glob pattern (e.g. '*.py') for file search"
                    },
                    "path": {
                        "type": "string",
                        "description": "Directory or file to search in (default: current directory)"
                    },
                    "target": {
                        "type": "string",
                        "enum": ["content", "files"],
                        "description": "'content' searches inside files, 'files' finds files by name pattern (default: 'content')"
                    },
                    "file_glob": {
                        "type": "string",
                        "description": "Filter files by pattern when searching content (e.g. '*.rs')"
                    },
                    "context": {
                        "type": "integer",
                        "description": "Lines of context before/after each match (content search only, default: 2)"
                    }
                },
                "required": ["pattern"]
            }),
        },
        ToolDef {
            name: "list_directory",
            description: "List entries in a directory. Returns file names, types \
                (file/dir/symlink), and sizes. Sorted alphabetically.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the directory (defaults to current working directory)"
                    }
                },
                "required": []
            }),
        },
        ToolDef {
            name: "memory",
            description: "Read and modify persistent memory that survives across sessions. \
                Use 'add' to save a new fact, 'remove' to delete one by substring, \
                'replace' to update an existing entry, or 'list' to see all entries. \
                Save durable facts: user preferences, project conventions, environment details, \
                lessons learned. Do not save temporary state or task progress.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["add", "remove", "replace", "list"],
                        "description": "The memory operation to perform"
                    },
                    "content": {
                        "type": "string",
                        "description": "For 'add': the entry to save. For 'remove': substring to match. For 'replace': old text to find."
                    },
                    "new_content": {
                        "type": "string",
                        "description": "For 'replace': the replacement text"
                    }
                },
                "required": ["action"]
            }),
        },
        ToolDef {
            name: "knowledge",
            description: "Read and modify a structured knowledge store that persists across sessions. \
                Unlike memory (narrative text), knowledge stores discrete key-value facts \
                that can be looked up without re-asking the LLM. \
                Use 'get' to look up a fact by key, 'store' to save a fact, \
                'search' to find entries by key prefix, 'list' to see all entries, \
                or 'forget' to remove a stale entry. \
                Keys use dot-namespace (e.g., project.rust_version, user.email). \
                Categories: environment, project, preference, decision, fact. \
                Source: told (user stated), observed (detected from output), inferred (concluded from context). \
                Proactively store facts you discover — project paths, version numbers, user preferences, \
                design decisions, bug workarounds — so you never have to re-ask.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["get", "store", "search", "list", "forget"],
                        "description": "The knowledge operation to perform"
                    },
                    "key": {
                        "type": "string",
                        "description": "Key for the fact (dot-namespaced, e.g., project.rust_version). Required for get, store, and forget."
                    },
                    "value": {
                        "type": "string",
                        "description": "Value for the fact. Required for store."
                    },
                    "category": {
                        "type": "string",
                        "description": "Category for the fact: environment, project, preference, decision, or fact. Defaults to fact."
                    },
                    "source": {
                        "type": "string",
                        "description": "How this fact was learned: 'told' (user stated it), 'observed' (detected from tool output or environment), or 'inferred' (concluded from context). Defaults to 'told'."
                    },
                    "query": {
                        "type": "string",
                        "description": "Key prefix to search for. Required for search."
                    }
                },
                "required": ["action"]
            }),
        },
    ]
}

/// Convert tool definitions to the OpenAI tools JSON format for the API request.
pub fn tools_json() -> Vec<Value> {
    tool_definitions()
        .into_iter()
        .map(|t| {
            json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                }
            })
        })
        .collect()
}

/// Dispatch a built-in tool call by name. Returns the result as a string.
/// The memory tool requires a mutable reference to the MemoryStore.
/// The knowledge tool requires a mutable reference to the KnowledgeStore.
///
/// The dispatch pattern (match on tool name string → route to handler function)
/// follows the pattern used by all three reference projects:
/// - Claude Code: claude-code/src/tools/ — each tool is a separate module with
///   a Tool.define() call that registers name, schema, and handler.
/// - OpenCode: opencode/packages/opencode/src/tool/registry.ts — tool registry
///   maps tool names to handler functions.
/// - hermes-agent: hermes-agent/tools/registry.py — tool dispatch routes by
///   name to registered tool functions.
///
/// enchanter simplifies this to a single dispatch() match statement since
/// all built-in tools are local functions rather than dynamically registered.
pub async fn dispatch(
    name: &str,
    args: &Value,
    memory: &mut MemoryStore,
    kstore: &mut KnowledgeStore,
    allowed_paths: &[PathBuf],
    allow_unsandboxed_exec: bool,
    security: &SecurityConfig,
) -> String {
    match name {
        "exec_command" => {
            tool_exec_command(args, allowed_paths, allow_unsandboxed_exec, security).await
        }
        "read_file" => tool_read_file(args, allowed_paths),
        "write_file" => tool_write_file(args, allowed_paths),
        "edit_file" => tool_edit_file(args, allowed_paths),
        "search_files" => tool_search_files(args, allowed_paths),
        "list_directory" => tool_list_directory(args, allowed_paths),
        "memory" => tool_memory(args, memory),
        "knowledge" => tool_knowledge(args, kstore),
        _ => format!("Unknown tool: {}", name),
    }
}

/// Structured result of running a child command with a timeout and bounded
/// output capture.
struct ExecOutput {
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    success: bool,
    exit_code: Option<i32>,
    timed_out: bool,
    truncated: bool,
}

/// Kill an entire Unix process group (negative pid). Errors (e.g. ESRCH when
/// the group is already gone) are ignored.
#[cfg(unix)]
fn kill_process_group(pid: Option<u32>) {
    if let Some(pid) = pid {
        // SAFETY: kill(2) is safe to call with any pid; failure is ignored.
        unsafe {
            libc::kill(-(pid as i32), libc::SIGKILL);
        }
    }
}

/// Terminate a child (and, on Unix, its whole process group) and reap it.
async fn terminate_child(child: &mut tokio::process::Child, pid: Option<u32>) {
    #[cfg(unix)]
    kill_process_group(pid);
    #[cfg(not(unix))]
    let _ = pid;
    // Belt and braces: make sure the direct child is gone even if it left its
    // process group (or on non-Unix where only the child itself can be killed).
    let _ = child.start_kill();
    let _ = child.wait().await;
}

/// How long to wait for the stdout/stderr reader tasks to reach EOF after the
/// child (and its process group) is gone. An escaped descendant such as a
/// `setsid` process can keep the pipe write ends open indefinitely, so the
/// wait is bounded and whatever was captured is preserved.
const DRAIN_JOIN_TIMEOUT: Duration = Duration::from_secs(2);

/// Shared per-stream capture state filled by a reader task.
#[derive(Default)]
struct DrainCapture {
    bytes: Vec<u8>,
    truncated: bool,
}

type SharedCapture = std::sync::Arc<std::sync::Mutex<DrainCapture>>;

/// Read a stream to EOF, capturing at most `MAX_EXEC_CAPTURE_BYTES` bytes into
/// `capture` as they arrive (so a later abort/cancel still keeps them). Bytes
/// beyond the cap are drained and discarded; `truncated` is set when anything
/// was dropped.
async fn drain_bounded<R: tokio::io::AsyncRead + Unpin>(mut reader: R, capture: SharedCapture) {
    let mut buf = [0u8; 8192];
    loop {
        match reader.read(&mut buf).await {
            Ok(0) => break,
            Ok(n) => {
                let mut state = capture.lock().unwrap_or_else(|e| e.into_inner());
                let remaining = MAX_EXEC_CAPTURE_BYTES.saturating_sub(state.bytes.len());
                let take = remaining.min(n);
                if take > 0 {
                    state.bytes.extend_from_slice(&buf[..take]);
                }
                if take < n {
                    state.truncated = true;
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
}

/// Wait at most `DRAIN_JOIN_TIMEOUT` for a reader task to finish; on timeout
/// abort it and keep the bytes captured so far, marking the stream truncated.
async fn finish_drain(
    mut task: tokio::task::JoinHandle<()>,
    capture: &SharedCapture,
) -> (Vec<u8>, bool) {
    let joined = timeout(DRAIN_JOIN_TIMEOUT, &mut task).await.is_ok();
    if !joined {
        task.abort();
        let _ = task.await;
    }
    let mut state = capture.lock().unwrap_or_else(|e| e.into_inner());
    let truncated = state.truncated || !joined;
    (std::mem::take(&mut state.bytes), truncated)
}

/// Spawn `cmd` in its own Unix process group with piped, bounded stdout/stderr
/// and a hard timeout. On timeout (and on normal completion on Unix) the whole
/// process group is killed so background descendants cannot linger or hold
/// the pipes open; the readers are then drained to EOF.
async fn run_command_with_timeout(
    mut cmd: tokio::process::Command,
    dur: Duration,
) -> Result<ExecOutput, String> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    cmd.process_group(0);

    let mut child = cmd.spawn().map_err(|e| e.to_string())?;
    // Capture the pid before waiting: the pid doubles as the process group id
    // on Unix, and Child::id() is cleared once the child is polled to
    // completion.
    let child_pid = child.id();
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "stdout pipe not available".to_string())?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| "stderr pipe not available".to_string())?;

    let stdout_capture: SharedCapture =
        std::sync::Arc::new(std::sync::Mutex::new(DrainCapture::default()));
    let stderr_capture: SharedCapture =
        std::sync::Arc::new(std::sync::Mutex::new(DrainCapture::default()));
    let stdout_task = tokio::spawn(drain_bounded(stdout, stdout_capture.clone()));
    let stderr_task = tokio::spawn(drain_bounded(stderr, stderr_capture.clone()));

    let mut timed_out = false;
    let status = match timeout(dur, child.wait()).await {
        Ok(Ok(status)) => Some(status),
        Ok(Err(e)) => {
            terminate_child(&mut child, child_pid).await;
            let _ = finish_drain(stdout_task, &stdout_capture).await;
            let _ = finish_drain(stderr_task, &stderr_capture).await;
            return Err(e.to_string());
        }
        Err(_) => {
            timed_out = true;
            terminate_child(&mut child, child_pid).await;
            None
        }
    };

    // Normal completion on Unix: the shell exited, but background descendants
    // may still hold the stdout/stderr pipe write ends open. Kill the group so
    // the readers reach EOF and no orphans survive the command.
    #[cfg(unix)]
    {
        if !timed_out {
            kill_process_group(child_pid);
        }
    }

    let (stdout, stdout_trunc) = finish_drain(stdout_task, &stdout_capture).await;
    let (stderr, stderr_trunc) = finish_drain(stderr_task, &stderr_capture).await;

    let (success, exit_code) = match status {
        Some(status) => (status.success(), status.code()),
        None => (false, None),
    };

    Ok(ExecOutput {
        stdout,
        stderr,
        success,
        exit_code,
        timed_out,
        truncated: stdout_trunc || stderr_trunc,
    })
}

async fn tool_exec_command(
    args: &Value,
    allowed_paths: &[PathBuf],
    allow_unsandboxed: bool,
    security: &SecurityConfig,
) -> String {
    let command = match args.get("command").and_then(|v| v.as_str()) {
        Some(c) => c,
        None => return "Error: missing required parameter 'command'".to_string(),
    };

    // Never run commands with CWD inside Enchanter's private data directory.
    let cwd = std::env::current_dir().unwrap_or_default();
    if path_is_inside_enchanter_home(&cwd) {
        return format!(
            "Error: working directory '{}' is inside Enchanter's private data directory",
            cwd.display()
        );
    }

    // Verify CWD is within allowed paths (the sandbox also denies access to it,
    // but this gives a clearer error than a cryptic shell failure).
    if !path_is_allowed(&cwd, allowed_paths) {
        return format!(
            "Error: working directory '{}' is outside allowed directories",
            cwd.display()
        );
    }

    let output = if crate::sandbox::is_supported() {
        // Re-exec ourselves as the sandbox helper, which applies Landlock and
        // then execs the shell. The shell is confined to `allowed_paths`. Even
        // the helper's own environment is scrubbed: only the safe allowlist
        // plus configured passthrough vars, then the helper's own control vars.
        let exe = match std::env::current_exe() {
            Ok(p) => p,
            Err(e) => return format!("Error: cannot locate enchanter binary for sandbox: {}", e),
        };

        let mut cmd = Command::new(exe);
        cmd.arg(crate::sandbox::SANDBOX_ARG)
            .arg(command)
            .env_clear()
            .envs(crate::sandbox::environment_for_sandbox(
                &security.sandbox_passthrough_env,
            ))
            .env(
                crate::sandbox::SANDBOX_PATHS_ENV,
                crate::sandbox::encode_paths(allowed_paths),
            )
            .env(
                crate::sandbox::SANDBOX_PASSTHROUGH_ENV,
                security.sandbox_passthrough_env.join(","),
            )
            .current_dir(&cwd);

        run_command_with_timeout(cmd, Duration::from_secs(DEFAULT_EXEC_TIMEOUT_SECS)).await
    } else if allow_unsandboxed {
        warn_unsandboxed_once();

        let mut cmd = Command::new("sh");
        cmd.arg("-c")
            .arg(command)
            .env_clear()
            .envs(crate::sandbox::environment_for_sandbox(
                &security.sandbox_passthrough_env,
            ))
            .current_dir(&cwd);

        run_command_with_timeout(cmd, Duration::from_secs(DEFAULT_EXEC_TIMEOUT_SECS)).await
    } else {
        return "Error: no filesystem sandbox available on this system (Landlock \
            unsupported), refusing to run an unsandboxed shell. Set \
            'security.allow_unsandboxed_exec: true' in config.yaml to override."
            .to_string();
    };

    let out = match output {
        Ok(out) => out,
        Err(e) => return format!("Error executing command: {}", e),
    };

    if out.timed_out {
        return format!(
            "Error: command execution timed out after {} seconds",
            DEFAULT_EXEC_TIMEOUT_SECS
        );
    }

    let mut result = String::new();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);

    if !stdout.is_empty() {
        result.push_str(&stdout);
    }
    if !stderr.is_empty() {
        if !result.is_empty() {
            result.push('\n');
        }
        result.push_str("[stderr]\n");
        result.push_str(&stderr);
    }

    if !out.success {
        result.push_str(&format!("\n[exit code: {}]", out.exit_code.unwrap_or(-1)));
    }

    if out.truncated {
        result.push_str("\n... [output capture truncated]");
    }

    // Truncate to ~10,000 bytes, respecting char boundaries
    if result.len() > 10_000 {
        let trunc_at = result.floor_char_boundary(10_000);
        result.truncate(trunc_at);
        result.push_str("\n... [truncated]");
    }

    result
}

fn tool_read_file(args: &Value, allowed_paths: &[PathBuf]) -> String {
    let path = match args.get("path").and_then(|v| v.as_str()) {
        Some(p) => p,
        None => return "Error: missing required parameter 'path'".to_string(),
    };

    let resolved = match resolve_and_validate(path, allowed_paths) {
        Ok(p) => p,
        Err(e) => return e,
    };

    let offset = args.get("offset").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
    let limit = args
        .get("limit")
        .and_then(|v| v.as_u64())
        .unwrap_or(500)
        .min(2000) as usize;

    let content = match read_to_string_beneath(&resolved, allowed_paths) {
        Ok(c) => c,
        Err(e) => return format!("Error reading file {}: {}", path, e),
    };

    let lines: Vec<&str> = content.lines().collect();
    let total_lines = lines.len();

    let start = offset.saturating_sub(1);
    if start >= lines.len() {
        return format!(
            "File has {} lines, offset {} is past the end",
            total_lines, offset
        );
    }

    let end = (start + limit).min(lines.len());
    let selected = &lines[start..end];

    let mut result = String::new();
    for (i, line) in selected.iter().enumerate() {
        result.push_str(&format!("{:>5}|{}\n", start + i + 1, line));
    }

    result.push_str(&format!(
        "\nLines {}-{} of {} total",
        start + 1,
        end,
        total_lines
    ));

    // Truncate if needed (floor_char_boundary avoids splitting a multi-byte UTF-8 char)
    if result.len() > 10_000 {
        result.truncate(result.floor_char_boundary(10_000));
        result.push_str("\n... [truncated]");
    }

    result
}

fn tool_write_file(args: &Value, allowed_paths: &[PathBuf]) -> String {
    let path = match args.get("path").and_then(|v| v.as_str()) {
        Some(p) => p,
        None => return "Error: missing required parameter 'path'".to_string(),
    };
    let content = match args.get("content").and_then(|v| v.as_str()) {
        Some(c) => c,
        None => return "Error: missing required parameter 'content'".to_string(),
    };

    let resolved = match resolve_and_validate(path, allowed_paths) {
        Ok(p) => p,
        Err(e) => return e,
    };

    // On Unix, open through open_beneath: component-wise openat with
    // O_NOFOLLOW closes the TOCTOU window and mkdirat creates missing parent
    // directories beneath the allowed root. Non-Unix keeps the path-based
    // create_dir_all + write.
    #[cfg(unix)]
    let write_result = write_file_beneath(&resolved, allowed_paths, content);
    #[cfg(not(unix))]
    let write_result = {
        if let Some(parent) = resolved.parent()
            && !parent.as_os_str().is_empty()
            && let Err(e) = std::fs::create_dir_all(parent)
        {
            return format!("Error creating directory {}: {}", parent.display(), e);
        }
        std::fs::write(&resolved, content)
    };

    match write_result {
        Ok(()) => format!("Wrote {}", path),
        Err(e) => format!("Error writing file {}: {}", path, e),
    }
}

fn tool_edit_file(args: &Value, allowed_paths: &[PathBuf]) -> String {
    let path = match args.get("path").and_then(|v| v.as_str()) {
        Some(p) => p,
        None => return "Error: missing required parameter 'path'".to_string(),
    };
    let old_string = match args.get("old_string").and_then(|v| v.as_str()) {
        Some(s) => s,
        None => return "Error: missing required parameter 'old_string'".to_string(),
    };
    let new_string = match args.get("new_string").and_then(|v| v.as_str()) {
        Some(s) => s,
        None => return "Error: missing required parameter 'new_string'".to_string(),
    };
    let replace_all = args
        .get("replace_all")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let resolved = match resolve_and_validate(path, allowed_paths) {
        Ok(p) => p,
        Err(e) => return e,
    };

    #[cfg(unix)]
    {
        edit_file_unix(
            &resolved,
            allowed_paths,
            path,
            old_string,
            new_string,
            replace_all,
        )
    }
    #[cfg(not(unix))]
    {
        edit_file_portable(&resolved, path, old_string, new_string, replace_all)
    }
}

fn glob_pattern_is_safe(pattern: &str) -> bool {
    !pattern.contains('/') && !pattern.contains('\\') && !pattern.contains("..")
}

fn tool_search_files(args: &Value, allowed_paths: &[PathBuf]) -> String {
    let pattern = match args.get("pattern").and_then(|v| v.as_str()) {
        Some(p) => p,
        None => return "Error: missing required parameter 'pattern'".to_string(),
    };

    // Reject patterns that contain path separators or '..' to prevent directory traversal
    if !glob_pattern_is_safe(pattern) {
        return "Error: pattern must not contain '/', '\\\\', or '..'".to_string();
    }

    let search_path = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
    let target = args
        .get("target")
        .and_then(|v| v.as_str())
        .unwrap_or("content");
    let file_glob = args.get("file_glob").and_then(|v| v.as_str());
    if let Some(glob) = file_glob
        && !glob_pattern_is_safe(glob)
    {
        return "Error: file_glob must not contain '/', '\\\\', or '..'".to_string();
    }
    let context_lines = args.get("context").and_then(|v| v.as_u64()).unwrap_or(2) as usize;

    let resolved = match resolve_and_validate(search_path, allowed_paths) {
        Ok(p) => p,
        Err(e) => return e,
    };

    if target == "files" {
        // File name search using glob pattern
        let walk_result = walk_files(&resolved.to_string_lossy(), pattern, allowed_paths);
        match walk_result {
            Ok(files) => {
                if files.is_empty() {
                    format!("No files matching '{}' in {}", pattern, search_path)
                } else {
                    let mut result = String::new();
                    for f in &files {
                        result.push_str(f);
                        result.push('\n');
                    }
                    result.push_str(&format!("\n{} files found", files.len()));
                    result
                }
            }
            Err(e) => format!("Error searching files: {}", e),
        }
    } else {
        // Content search using regex
        let regex = match regex::Regex::new(pattern) {
            Ok(r) => r,
            Err(e) => return format!("Error: invalid regex pattern '{}': {}", pattern, e),
        };

        let files = match walk_files(
            &resolved.to_string_lossy(),
            file_glob.unwrap_or("*"),
            allowed_paths,
        ) {
            Ok(f) => f,
            Err(e) => return format!("Error walking directory: {}", e),
        };

        let mut results = Vec::new();
        let mut total_matches = 0;
        let max_results = 50;

        for file_path in &files {
            if total_matches >= max_results {
                break;
            }

            // Re-open each match through open_beneath on Unix (walk_files
            // already revalidated it, but the open itself must not follow
            // symlinks that appeared in between).
            if let Ok(content) = read_to_string_beneath(Path::new(file_path), allowed_paths) {
                let lines: Vec<&str> = content.lines().collect();

                for (line_num, line) in lines.iter().enumerate() {
                    if total_matches >= max_results {
                        break;
                    }

                    if regex.is_match(line) {
                        total_matches += 1;
                        let start = line_num.saturating_sub(context_lines);
                        let end = (line_num + context_lines + 1).min(lines.len());

                        results.push(format!("\n{}:{}", file_path, line_num + 1));

                        for (i, ctx_line) in lines[start..end].iter().enumerate() {
                            let actual_line = start + i + 1;
                            let prefix = if actual_line == line_num + 1 {
                                ">"
                            } else {
                                " "
                            };
                            results.push(format!("{}{:>5}|{}", prefix, actual_line, ctx_line));
                        }
                    }
                }
            }
        }

        if results.is_empty() {
            format!("No matches for '{}' in {}", pattern, search_path)
        } else {
            let mut result = results.join("\n");
            if total_matches >= max_results {
                result.push_str(&format!(
                    "\n\n... showing first {} of total matches",
                    max_results
                ));
            } else {
                result.push_str(&format!("\n\n{} matches", total_matches));
            }

            // Truncate if needed
            if result.len() > 10_000 {
                let trunc_at = result.floor_char_boundary(10_000);
                result.truncate(trunc_at);
                result.push_str("\n... [truncated]");
            }

            result
        }
    }
}

/// Format a directory path for use in a glob pattern. On Windows, strip the
/// verbatim `\\?\` prefix that `canonicalize()` produces and normalize
/// separators to `/` so the `glob` crate matches the directory correctly.
fn glob_dir_string(dir: &str) -> String {
    #[cfg(windows)]
    {
        let stripped = dir.strip_prefix(r"\\?\").unwrap_or(dir);
        stripped.replace('\\', "/")
    }
    #[cfg(not(windows))]
    {
        dir.to_string()
    }
}

/// Walk directory for files matching a glob pattern, sorted by modification time.
fn walk_files(dir: &str, pattern: &str, allowed_paths: &[PathBuf]) -> Result<Vec<String>, String> {
    let escaped_dir = glob::Pattern::escape(&glob_dir_string(dir));
    let glob = match glob::glob(&format!("{}/{}", escaped_dir, pattern)) {
        Ok(g) => g,
        Err(e) => return Err(format!("Invalid glob pattern '{}': {}", pattern, e)),
    };

    let mut files: Vec<(String, std::time::SystemTime)> = Vec::new();

    for entry in glob {
        match entry {
            Ok(path) => {
                // Glob can match in-tree symlinks; re-validate every match so
                // callers can only read files inside allowed_paths.
                let path_str = path.to_string_lossy();
                let Ok(resolved) = resolve_and_validate(path_str.as_ref(), allowed_paths) else {
                    continue;
                };
                if resolved.is_file() {
                    let mtime = resolved.metadata().ok().and_then(|m| m.modified().ok());
                    let mtime = mtime.unwrap_or(std::time::SystemTime::UNIX_EPOCH);
                    files.push((resolved.to_string_lossy().to_string(), mtime));
                }
            }
            Err(e) => {
                // Skip entries with errors
                let _ = e;
            }
        }
    }

    // Sort by modification time, newest first
    files.sort_by_key(|b| std::cmp::Reverse(b.1));

    Ok(files.into_iter().map(|(p, _)| p).collect())
}

fn tool_list_directory(args: &Value, allowed_paths: &[PathBuf]) -> String {
    let path = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");

    let resolved = match resolve_and_validate(path, allowed_paths) {
        Ok(p) => p,
        Err(e) => return e,
    };

    // list_directory remains path-based: it only lists names/metadata and
    // never opens or reads file contents, and resolve_and_validate has already
    // confined `resolved` to allowed paths.
    let entries = match std::fs::read_dir(&resolved) {
        Ok(entries) => entries,
        Err(e) => return format!("Error listing directory {}: {}", path, e),
    };

    let mut items: Vec<(String, String, u64)> = Vec::new();

    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let metadata = entry.metadata().ok();
        let kind = metadata
            .as_ref()
            .map(|m| {
                if m.is_dir() {
                    "dir"
                } else if m.is_symlink() {
                    "link"
                } else {
                    "file"
                }
            })
            .unwrap_or("?");
        let size = metadata.map(|m| m.len()).unwrap_or(0);
        items.push((name, kind.to_string(), size));
    }

    items.sort_by(|a, b| a.0.cmp(&b.0));

    let mut result = String::new();
    for (name, kind, size) in &items {
        result.push_str(&format!("{:<6} {:>8}  {}\n", kind, size, name));
    }
    result.push_str(&format!("\n{} entries", items.len()));

    result
}

fn tool_memory(args: &Value, memory: &mut MemoryStore) -> String {
    let action = match args.get("action").and_then(|v| v.as_str()) {
        Some(a) => a,
        None => return "Error: missing required parameter 'action'".to_string(),
    };

    match action {
        "add" => {
            let content = match args.get("content").and_then(|v| v.as_str()) {
                Some(c) => c,
                None => return "Error: 'add' requires 'content' parameter".to_string(),
            };
            match memory.add_memory(content.to_string()) {
                Ok(()) => "Memory entry saved.".to_string(),
                Err(e) => format!("Error saving memory: {}", e),
            }
        }
        "remove" => {
            let substring = match args.get("content").and_then(|v| v.as_str()) {
                Some(s) => s,
                None => {
                    return "Error: 'remove' requires 'content' parameter (substring to match)"
                        .to_string();
                }
            };
            if substring.is_empty() {
                return "Error: 'remove' requires a non-empty substring".to_string();
            }
            match memory.remove_memory(substring) {
                Ok(true) => "Memory entry removed.".to_string(),
                Ok(false) => "No matching memory entry found.".to_string(),
                Err(e) => format!("Error removing memory: {}", e),
            }
        }
        "replace" => {
            let old_text = match args.get("content").and_then(|v| v.as_str()) {
                Some(s) => s,
                None => {
                    return "Error: 'replace' requires 'content' parameter (old text to find)"
                        .to_string();
                }
            };
            if old_text.is_empty() {
                return "Error: 'replace' requires non-empty content (old text)".to_string();
            }
            let new_text = match args.get("new_content").and_then(|v| v.as_str()) {
                Some(s) => s,
                None => return "Error: 'replace' requires 'new_content' parameter".to_string(),
            };
            match memory.replace_memory(old_text, new_text) {
                Ok(true) => "Memory entry updated.".to_string(),
                Ok(false) => "No matching memory entry found.".to_string(),
                Err(e) => format!("Error updating memory: {}", e),
            }
        }
        "list" => {
            let mut result = String::new();
            let user_entries: Vec<&String> = memory.all_user_entries().collect();
            let memory_entries: Vec<&String> = memory.all_memory_entries().collect();
            if user_entries.is_empty() && memory_entries.is_empty() {
                return "(no memory entries)".to_string();
            }
            if !user_entries.is_empty() {
                result.push_str("── USER ──\n");
                for entry in &user_entries {
                    result.push_str(&format!("  {}\n", entry));
                }
            }
            if !memory_entries.is_empty() {
                result.push_str("── NOTES ──\n");
                for (i, entry) in memory_entries.iter().enumerate() {
                    result.push_str(&format!("  [{}] {}\n", i + 1, entry));
                }
            }
            result
        }
        _ => format!(
            "Unknown memory action: '{}'. Use add, remove, replace, or list.",
            action
        ),
    }
}

fn tool_knowledge(args: &Value, kstore: &mut KnowledgeStore) -> String {
    use crate::kstore::Category;
    use std::str::FromStr;

    let action = match args.get("action").and_then(|v| v.as_str()) {
        Some(a) => a,
        None => return "Error: missing required parameter 'action'".to_string(),
    };

    match action {
        "get" => {
            let key = match args.get("key").and_then(|v| v.as_str()) {
                Some(k) => k,
                None => return "Error: 'get' requires 'key' parameter".to_string(),
            };
            match kstore.get(key) {
                Some(entry) => format!(
                    "{} = {} (category: {}, source: {}, updated: {})",
                    entry.key,
                    entry.value,
                    entry.category.as_str(),
                    match entry.source {
                        crate::kstore::Source::Observed => "observed",
                        crate::kstore::Source::Told => "told",
                        crate::kstore::Source::Inferred => "inferred",
                    },
                    entry.updated_at
                ),
                None => format!("No entry found for key '{}'.", key),
            }
        }
        "store" => {
            let key = match args.get("key").and_then(|v| v.as_str()) {
                Some(k) => k,
                None => return "Error: 'store' requires 'key' parameter".to_string(),
            };
            let value = match args.get("value").and_then(|v| v.as_str()) {
                Some(v) => v,
                None => return "Error: 'store' requires 'value' parameter".to_string(),
            };
            let category_str = args
                .get("category")
                .and_then(|v| v.as_str())
                .unwrap_or("fact");
            let category = match Category::from_str(category_str) {
                Ok(c) => c,
                Err(e) => return format!("Error: {}", e),
            };
            let source_str = args
                .get("source")
                .and_then(|v| v.as_str())
                .unwrap_or("told");
            let source = match crate::kstore::Source::from_str(source_str) {
                Ok(s) => s,
                Err(e) => return format!("Error: {}", e),
            };
            kstore.store(key, value, category, source);
            match kstore.save() {
                Ok(()) => format!("Stored: {} = {}", key, value),
                Err(e) => format!("Stored in memory but failed to persist: {}", e),
            }
        }
        "search" => {
            let query = match args.get("query").and_then(|v| v.as_str()) {
                Some(q) => q,
                None => return "Error: 'search' requires 'query' parameter".to_string(),
            };
            let results = kstore.search(query);
            if results.is_empty() {
                format!("No entries found matching prefix '{}'.", query)
            } else {
                let mut out = format!("Found {} entries:\n", results.len());
                for entry in &results {
                    out.push_str(&format!("  {} = {}\n", entry.key, entry.value));
                }
                out
            }
        }
        "list" => {
            if kstore.entries.is_empty() {
                return "(no knowledge entries)".to_string();
            }
            let groups = kstore.list_by_category();
            let mut out = String::new();
            for (category, entries) in &groups {
                out.push_str(&format!("[{}]\n", category));
                for entry in entries {
                    out.push_str(&format!("  {} = {}\n", entry.key, entry.value));
                }
            }
            out
        }
        "forget" => {
            let key = match args.get("key").and_then(|v| v.as_str()) {
                Some(k) => k,
                None => return "Error: 'forget' requires 'key' parameter".to_string(),
            };
            if kstore.forget(key) {
                match kstore.save() {
                    Ok(()) => format!("Forgot: {}", key),
                    Err(e) => format!("Removed from memory but failed to persist: {}", e),
                }
            } else {
                format!("No entry found for key '{}'.", key)
            }
        }
        _ => format!(
            "Unknown knowledge action: '{}'. Use get, store, search, list, or forget.",
            action
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SecurityConfig;
    use serde_json::json;

    /// Broad allow-list for tests: permits any path so file/exec tools run.
    fn allowed() -> Vec<PathBuf> {
        // Allow the whole filesystem in unit tests. On Unix, `/` is a prefix
        // of every path. On Windows, canonical temp paths can carry a `\\?\`
        // verbatim prefix and live on another drive, so a bare drive-root prefix
        // is not reliable — use the empty-root Path that `starts_with` treats
        // as matching everything (see path_is_allowed).
        #[cfg(unix)]
        {
            vec![PathBuf::from("/")]
        }
        #[cfg(windows)]
        {
            vec![PathBuf::from("")]
        }
    }

    fn test_security() -> SecurityConfig {
        SecurityConfig::default()
    }

    #[test]
    fn exec_timeout_constant_is_30_secs() {
        assert_eq!(DEFAULT_EXEC_TIMEOUT_SECS, 30);
        // Sanity: the constant is the one wired into the timeout() calls.
        assert_eq!(
            Duration::from_secs(DEFAULT_EXEC_TIMEOUT_SECS),
            Duration::from_secs(30)
        );
    }

    #[test]
    fn tool_definitions_count() {
        assert_eq!(tool_definitions().len(), 8);
    }

    #[test]
    fn tools_json_format() {
        let tools = tools_json();
        assert_eq!(tools.len(), 8);
        for tool in &tools {
            assert_eq!(tool["type"], "function");
            assert!(tool["function"]["name"].is_string());
            assert!(tool["function"]["parameters"]["type"] == "object");
        }
    }

    #[tokio::test]
    async fn dispatch_unknown_tool() {
        let mut mem = MemoryStore::default();
        let result = dispatch(
            "nonexistent",
            &json!({}),
            &mut mem,
            &mut KnowledgeStore::default(),
            &allowed(),
            true,
            &test_security(),
        )
        .await;
        assert!(result.contains("Unknown tool"));
    }

    #[tokio::test]
    async fn dispatch_missing_required_param() {
        let mut mem = MemoryStore::default();
        let result = dispatch(
            "exec_command",
            &json!({}),
            &mut mem,
            &mut KnowledgeStore::default(),
            &allowed(),
            true,
            &test_security(),
        )
        .await;
        assert!(result.contains("missing required"));
    }

    #[tokio::test]
    async fn write_and_read_file() {
        let mut mem = MemoryStore::default();
        let tmp = std::env::temp_dir().join("enchanter_test_write_read.txt");
        let path = tmp.to_string_lossy().to_string();

        let write_result = dispatch(
            "write_file",
            &json!({"path": path, "content": "hello world"}),
            &mut mem,
            &mut KnowledgeStore::default(),
            &allowed(),
            true,
            &test_security(),
        )
        .await;
        assert!(write_result.contains("Wrote"));

        let read_result = dispatch(
            "read_file",
            &json!({"path": path}),
            &mut mem,
            &mut KnowledgeStore::default(),
            &allowed(),
            true,
            &test_security(),
        )
        .await;
        assert!(read_result.contains("hello world"));

        let _ = std::fs::remove_file(&tmp);
    }

    #[tokio::test]
    async fn list_directory_works() {
        let mut mem = MemoryStore::default();
        let tmp = std::env::temp_dir().to_string_lossy().to_string();
        let result = dispatch(
            "list_directory",
            &json!({"path": tmp}),
            &mut mem,
            &mut KnowledgeStore::default(),
            &allowed(),
            true,
            &test_security(),
        )
        .await;
        assert!(!result.contains("Error"));
    }

    // exec_command's happy path re-execs the real enchanter binary as the
    // sandbox helper (see sandbox.rs), which a libtest binary can't stand in
    // for. End-to-end sandbox behavior (allow inside $HOME, deny outside) is
    // covered by tests/sandbox.rs against the compiled binary.

    #[tokio::test]
    async fn edit_file_basic() {
        let mut mem = MemoryStore::default();
        let tmp = std::env::temp_dir().join("enchanter_test_edit.txt");
        let path = tmp.to_string_lossy().to_string();

        // Write initial content
        let _ = dispatch(
            "write_file",
            &json!({"path": &path, "content": "fn main() {\n    println!(\"hello\");\n}\n"}),
            &mut mem,
            &mut KnowledgeStore::default(),
            &allowed(),
            true,
            &test_security(),
        )
        .await;

        // Edit it
        let edit_result = dispatch(
            "edit_file",
            &json!({
                "path": &path,
                "old_string": "println!(\"hello\")",
                "new_string": "println!(\"world\")"
            }),
            &mut mem,
            &mut KnowledgeStore::default(),
            &allowed(),
            true,
            &test_security(),
        )
        .await;
        assert!(edit_result.contains("Edited"));

        // Verify
        let read_result = dispatch(
            "read_file",
            &json!({"path": &path}),
            &mut mem,
            &mut KnowledgeStore::default(),
            &allowed(),
            true,
            &test_security(),
        )
        .await;
        assert!(read_result.contains("world"));
        assert!(!read_result.contains("hello"));

        let _ = std::fs::remove_file(&tmp);
    }

    #[tokio::test]
    async fn edit_file_requires_unique_match() {
        let mut mem = MemoryStore::default();
        let tmp = std::env::temp_dir().join("enchanter_test_edit_multi.txt");
        let path = tmp.to_string_lossy().to_string();

        // Write content with duplicates
        let _ = dispatch(
            "write_file",
            &json!({"path": &path, "content": "foo\nbar\nfoo\n"}),
            &mut mem,
            &mut KnowledgeStore::default(),
            &allowed(),
            true,
            &test_security(),
        )
        .await;

        let edit_result = dispatch(
            "edit_file",
            &json!({
                "path": &path,
                "old_string": "foo",
                "new_string": "baz"
            }),
            &mut mem,
            &mut KnowledgeStore::default(),
            &allowed(),
            true,
            &test_security(),
        )
        .await;
        assert!(edit_result.contains("2 times") || edit_result.contains("unique"));

        let _ = std::fs::remove_file(&tmp);
    }

    #[tokio::test]
    async fn edit_file_replace_all() {
        let mut mem = MemoryStore::default();
        let tmp = std::env::temp_dir().join("enchanter_test_edit_all.txt");
        let path = tmp.to_string_lossy().to_string();

        let _ = dispatch(
            "write_file",
            &json!({"path": &path, "content": "foo\nbar\nfoo\n"}),
            &mut mem,
            &mut KnowledgeStore::default(),
            &allowed(),
            true,
            &test_security(),
        )
        .await;

        let edit_result = dispatch(
            "edit_file",
            &json!({
                "path": &path,
                "old_string": "foo",
                "new_string": "baz",
                "replace_all": true
            }),
            &mut mem,
            &mut KnowledgeStore::default(),
            &allowed(),
            true,
            &test_security(),
        )
        .await;
        assert!(edit_result.contains("2 occurrence"));

        let _ = std::fs::remove_file(&tmp);
    }

    #[tokio::test]
    async fn search_files_by_name() {
        let mut mem = MemoryStore::default();
        let result = dispatch(
            "search_files",
            &json!({
                "pattern": "*.toml",
                "path": ".",
                "target": "files"
            }),
            &mut mem,
            &mut KnowledgeStore::default(),
            &allowed(),
            true,
            &test_security(),
        )
        .await;
        assert!(result.contains("Cargo.toml"));
    }

    #[tokio::test]
    async fn memory_add_and_list() {
        let mut mem = MemoryStore::default();
        let add_result = dispatch(
            "memory",
            &json!({
                "action": "add",
                "content": "project uses rust 1.85"
            }),
            &mut mem,
            &mut KnowledgeStore::default(),
            &allowed(),
            true,
            &test_security(),
        )
        .await;
        assert!(add_result.contains("saved"));

        let list_result = dispatch(
            "memory",
            &json!({"action": "list"}),
            &mut mem,
            &mut KnowledgeStore::default(),
            &allowed(),
            true,
            &test_security(),
        )
        .await;
        assert!(list_result.contains("rust 1.85"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn write_file_rejects_symlink_parent_escape() {
        use std::os::unix::fs::symlink;

        let mut mem = MemoryStore::default();
        let tmp = tempfile::tempdir().unwrap();
        let allowed_dir = tmp.path().join("allowed");
        let outside_dir = tmp.path().join("outside");
        std::fs::create_dir_all(&allowed_dir).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();
        symlink(&outside_dir, allowed_dir.join("link")).unwrap();

        let allowed_paths = vec![allowed_dir.canonicalize().unwrap()];
        let target = allowed_dir.join("link").join("newdir").join("evil.txt");
        let result = dispatch(
            "write_file",
            &json!({
                "path": target.to_string_lossy().to_string(),
                "content": "escaped"
            }),
            &mut mem,
            &mut KnowledgeStore::default(),
            &allowed_paths,
            true,
            &test_security(),
        )
        .await;

        assert!(result.contains("Access denied"), "got: {}", result);
        assert!(
            !outside_dir.join("newdir").exists(),
            "write_file must not create directories through an escaping symlink"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn write_file_rejects_dangling_symlink_escape() {
        use std::os::unix::fs::symlink;

        let mut mem = MemoryStore::default();
        let tmp = tempfile::tempdir().unwrap();
        let allowed_dir = tmp.path().join("allowed");
        let outside_dir = tmp.path().join("outside");
        std::fs::create_dir_all(&allowed_dir).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();
        symlink(outside_dir.join("evil.txt"), allowed_dir.join("dangling")).unwrap();

        let allowed_paths = vec![allowed_dir.canonicalize().unwrap()];
        let target = allowed_dir.join("dangling");
        let result = dispatch(
            "write_file",
            &json!({
                "path": target.to_string_lossy().to_string(),
                "content": "escaped"
            }),
            &mut mem,
            &mut KnowledgeStore::default(),
            &allowed_paths,
            true,
            &test_security(),
        )
        .await;

        assert!(result.contains("Access denied"), "got: {}", result);
        assert!(
            !outside_dir.join("evil.txt").exists(),
            "write_file must not follow a dangling symlink outside allowed paths"
        );
    }

    #[tokio::test]
    async fn write_file_allows_nested_new_path_inside_allowed() {
        let mut mem = MemoryStore::default();
        let tmp = tempfile::tempdir().unwrap();
        let allowed_dir = tmp.path().join("allowed");
        std::fs::create_dir_all(&allowed_dir).unwrap();
        let allowed_paths = vec![allowed_dir.canonicalize().unwrap()];
        let target = allowed_dir.join("nested").join("deep").join("ok.txt");

        let result = dispatch(
            "write_file",
            &json!({
                "path": target.to_string_lossy().to_string(),
                "content": "inside"
            }),
            &mut mem,
            &mut KnowledgeStore::default(),
            &allowed_paths,
            true,
            &test_security(),
        )
        .await;

        assert!(result.contains("Wrote"), "got: {}", result);
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "inside");
    }

    #[tokio::test]
    async fn search_files_rejects_file_glob_traversal() {
        let mut mem = MemoryStore::default();
        let tmp = tempfile::tempdir().unwrap();
        let allowed_dir = tmp.path().join("allowed");
        let outside_dir = tmp.path().join("outside");
        std::fs::create_dir_all(&allowed_dir).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();
        std::fs::write(outside_dir.join("secret.txt"), "TOPSECRET_FILE_GLOB").unwrap();
        std::fs::write(allowed_dir.join("visible.txt"), "benign").unwrap();

        let allowed_paths = vec![allowed_dir.canonicalize().unwrap()];
        let result = dispatch(
            "search_files",
            &json!({
                "pattern": "TOPSECRET_FILE_GLOB",
                "path": allowed_dir.to_string_lossy().to_string(),
                "target": "content",
                "file_glob": "../outside/*.txt"
            }),
            &mut mem,
            &mut KnowledgeStore::default(),
            &allowed_paths,
            true,
            &test_security(),
        )
        .await;

        assert!(
            result.contains("file_glob must not contain"),
            "got: {}",
            result
        );
        assert!(!result.contains("TOPSECRET_FILE_GLOB"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn search_files_skips_symlink_outside_allowed() {
        use std::os::unix::fs::symlink;

        let mut mem = MemoryStore::default();
        let tmp = tempfile::tempdir().unwrap();
        let allowed_dir = tmp.path().join("allowed");
        let outside_dir = tmp.path().join("outside");
        std::fs::create_dir_all(&allowed_dir).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();
        std::fs::write(outside_dir.join("secret.txt"), "TOPSECRET_SYMLINK").unwrap();
        std::fs::write(allowed_dir.join("visible.txt"), "VISIBLE_TEXT").unwrap();
        symlink(outside_dir.join("secret.txt"), allowed_dir.join("link.txt")).unwrap();

        let allowed_paths = vec![allowed_dir.canonicalize().unwrap()];
        let result = dispatch(
            "search_files",
            &json!({
                "pattern": "VISIBLE_TEXT|TOPSECRET_SYMLINK",
                "path": allowed_dir.to_string_lossy().to_string(),
                "target": "content"
            }),
            &mut mem,
            &mut KnowledgeStore::default(),
            &allowed_paths,
            true,
            &test_security(),
        )
        .await;

        assert!(result.contains("VISIBLE_TEXT"), "got: {}", result);
        assert!(
            !result.contains("TOPSECRET_SYMLINK"),
            "search_files must not read through symlinks outside allowed paths; got: {}",
            result
        );
    }

    #[test]
    fn path_is_within_checks_prefix_and_traversal() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("enchanter");
        std::fs::create_dir_all(home.join("memories")).unwrap();
        let home = home.canonicalize().unwrap();

        assert!(path_is_within(&home.join("config.yaml"), &home));
        assert!(path_is_within(&home.join("memories").join("new.md"), &home));
        assert!(path_is_within(&home, &home));
        // Similar prefix but a sibling directory must not match.
        assert!(!path_is_within(&tmp.path().join("enchanter2"), &home));
        assert!(!path_is_within(tmp.path(), &home));
    }

    #[cfg(unix)]
    #[test]
    fn path_is_within_catches_symlinks_into_home() {
        use std::os::unix::fs::symlink;

        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("enchanter");
        let outside = tmp.path().join("outside");
        std::fs::create_dir_all(home.join("memories")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        let home = home.canonicalize().unwrap();

        // A symlink outside the home pointing at a home subdir is denied.
        let into_home = outside.join("alias");
        symlink(home.join("memories"), &into_home).unwrap();
        assert!(path_is_within(&into_home.join("secret.md"), &home));

        // Symlinks inside the home remain denied by the raw prefix check.
        let escape = home.join("escape");
        symlink(&outside, &escape).unwrap();
        assert!(path_is_within(&escape.join("notes.txt"), &home));
    }

    #[tokio::test]
    async fn tools_reject_paths_inside_enchanter_home() {
        let mut mem = MemoryStore::default();
        let home = crate::home::enchanter_home();
        let target = home.join("config.yaml");

        let result = dispatch(
            "read_file",
            &json!({"path": target.to_string_lossy().to_string()}),
            &mut mem,
            &mut KnowledgeStore::default(),
            &allowed(),
            true,
            &test_security(),
        )
        .await;
        assert!(
            result.contains("inside Enchanter's private data directory"),
            "got: {}",
            result
        );

        let result = dispatch(
            "write_file",
            &json!({
                "path": home.join("newdir").join("x.txt").to_string_lossy().to_string(),
                "content": "nope"
            }),
            &mut mem,
            &mut KnowledgeStore::default(),
            &allowed(),
            true,
            &test_security(),
        )
        .await;
        assert!(
            result.contains("inside Enchanter's private data directory"),
            "got: {}",
            result
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_command_with_timeout_reports_timeout() {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg("sleep 5");
        let started = std::time::Instant::now();
        let out = run_command_with_timeout(cmd, Duration::from_millis(100))
            .await
            .expect("command should run");
        assert!(out.timed_out);
        assert!(started.elapsed() < Duration::from_secs(4));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_command_with_timeout_caps_large_output() {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg("head -c 300000 /dev/zero | tr '\\0' x");
        let out = run_command_with_timeout(cmd, Duration::from_secs(10))
            .await
            .expect("command should run");
        assert!(!out.timed_out);
        assert!(out.truncated);
        assert_eq!(out.stdout.len(), MAX_EXEC_CAPTURE_BYTES);
        assert!(out.success);
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn run_command_with_timeout_does_not_hang_on_escaped_pipe_holder() {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg("setsid sleep 5 & echo done");
        let started = std::time::Instant::now();
        let out = run_command_with_timeout(cmd, Duration::from_secs(2))
            .await
            .expect("command should run");
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "command hung for {:?}",
            started.elapsed()
        );
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("done"),
            "stdout={:?}",
            String::from_utf8_lossy(&out.stdout)
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_command_with_timeout_kills_background_descendants() {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg("sleep 30 & echo $!");
        let out = run_command_with_timeout(cmd, Duration::from_secs(5))
            .await
            .expect("command should run");
        assert!(!out.timed_out);
        let pid: i32 = String::from_utf8_lossy(&out.stdout)
            .trim()
            .parse()
            .expect("background pid");
        assert!(pid > 0);

        // The process group is killed once the shell exits; poll briefly in
        // case the orphan takes a moment to be reaped.
        let mut gone = false;
        for _ in 0..100 {
            if unsafe { libc::kill(pid, 0) } != 0 {
                gone = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(gone, "background descendant {} survived the command", pid);
    }

    #[cfg(unix)]
    #[test]
    fn open_beneath_reads_writes_and_rejects_symlinks() {
        use std::io::{Read, Seek, SeekFrom, Write};
        use std::os::unix::fs::symlink;

        let tmp = tempfile::tempdir().unwrap();
        let allowed_dir = tmp.path().join("allowed");
        let outside_dir = tmp.path().join("outside");
        std::fs::create_dir_all(&allowed_dir).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();
        std::fs::write(outside_dir.join("secret.txt"), "SECRET").unwrap();
        let allowed_root = allowed_dir.canonicalize().unwrap();
        let allowed_paths = vec![allowed_root.clone()];

        // Create nested parents and write through open_beneath.
        let target = allowed_root.join("nested").join("dir").join("file.txt");
        {
            let mut f = open_beneath(
                &target,
                &allowed_paths,
                libc::O_WRONLY | libc::O_CREAT | libc::O_TRUNC,
                0o666,
                true,
            )
            .unwrap();
            f.write_all(b"hello").unwrap();
        }

        // Read through open_beneath.
        {
            let mut f = open_beneath(&target, &allowed_paths, libc::O_RDONLY, 0, false).unwrap();
            let mut s = String::new();
            f.read_to_string(&mut s).unwrap();
            assert_eq!(s, "hello");
        }

        // Read-modify-write through one O_RDWR descriptor (edit_file path).
        {
            let mut f = open_beneath(&target, &allowed_paths, libc::O_RDWR, 0, false).unwrap();
            let mut s = String::new();
            f.read_to_string(&mut s).unwrap();
            let next = s.replace("hello", "edited");
            f.seek(SeekFrom::Start(0)).unwrap();
            f.set_len(0).unwrap();
            f.write_all(next.as_bytes()).unwrap();
        }
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "edited");

        // A symlinked intermediate directory is refused.
        symlink(&outside_dir, allowed_root.join("link")).unwrap();
        let via_link = allowed_root.join("link").join("secret.txt");
        assert!(open_beneath(&via_link, &allowed_paths, libc::O_RDONLY, 0, false).is_err());

        // A symlinked final file is refused.
        symlink(
            outside_dir.join("secret.txt"),
            allowed_root.join("file_link.txt"),
        )
        .unwrap();
        let file_link = allowed_root.join("file_link.txt");
        assert!(open_beneath(&file_link, &allowed_paths, libc::O_RDONLY, 0, false).is_err());

        // A path outside every allowed root is refused.
        let outside = outside_dir.canonicalize().unwrap().join("secret.txt");
        assert!(open_beneath(&outside, &allowed_paths, libc::O_RDONLY, 0, false).is_err());
    }
}
