//! Filesystem sandbox for shell command execution.
//!
//! `exec_command` runs an arbitrary string through `sh -c`, which cannot be
//! confined from within Rust — the shell can `cd` anywhere, use absolute paths,
//! or pipe to other programs. The only robust boundary is the OS. On Linux we
//! use Landlock (a kernel LSM, unprivileged, inherited by children) to confine
//! the spawned shell to `allowed_paths` for read/write while still permitting
//! read+execute on the system directories needed to run programs.
//!
//! Enforcement is tiered by the kernel's Landlock ABI so older kernels still
//! get the strongest confinement they support:
//! - V1+: filesystem access control (the baseline).
//! - V4+: TCP `bind`/`connect` are handled and never granted (no `NetPort`
//!   rules), so the sandboxed process cannot open TCP connections or listen.
//! - V6+: scopes are applied, denying connections to abstract Unix-domain
//!   sockets created outside the sandbox and signals sent outside the domain.
//! - V9+: `ResolveUnix` is handled and never granted, so connecting to any
//!   pathname Unix-domain socket (D-Bus session bus, systemd user manager,
//!   docker.sock, ssh-agent, enchanter's daemon socket, ...) is denied.
//!
//! Older kernels enforce the rights available at their ABI; the unresolved
//! layers (e.g. pathname Unix sockets before V9) are not denied on those
//! kernels.
//!
//! ## How it's applied
//!
//! Landlock restrictions are irrevocable and apply to the calling thread and
//! its descendants. Applying them in a post-`fork` `pre_exec` hook of our
//! multithreaded (tokio) process is unsafe (allocator-after-fork). Instead we
//! re-exec ourselves: the parent spawns `enchanter __sandboxed-exec <command>`
//! with the allowed paths passed via an environment variable. `main` intercepts
//! that argument *before* starting the async runtime, so the helper applies
//! Landlock on a single-threaded main thread and then `exec`s `sh -c <command>`.
//! The shell inherits the restrictions and the parent's piped stdio.

use std::path::PathBuf;

/// Hidden subcommand used for the re-exec sandbox helper.
pub const SANDBOX_ARG: &str = "__sandboxed-exec";

/// Environment variable carrying the newline-separated allowed paths to the
/// sandbox helper child.
pub const SANDBOX_PATHS_ENV: &str = "ENCHANTER_SANDBOX_PATHS";

/// Comma-separated environment variable names that are allowed to pass through
/// the sandbox. Names are exact (no wildcards).
pub const SANDBOX_PASSTHROUGH_ENV: &str = "ENCHANTER_SANDBOX_PASSTHROUGH";

/// Environment variables that are always safe to pass into a sandboxed shell
/// or stdio MCP server: paths, locale/terminal basics, and Windows system
/// variables needed to spawn processes. Exact names only.
pub const SAFE_ENV_VARS: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TERM",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
    "TMPDIR",
    "TEMP",
    "TMP",
    "COLORTERM",
    "NO_COLOR",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "USERPROFILE",
];

/// Build the environment passed to a confined child process: an allowlist of
/// present safe variables (`SAFE_ENV_VARS`) followed by present variables
/// named exactly in `passthrough`. Secrets (API keys, tokens, ...) are never
/// inherited unless explicitly named in `passthrough`. Exact names only, never
/// wildcards.
pub fn environment_for_sandbox(passthrough: &[String]) -> Vec<(String, String)> {
    let mut seen = std::collections::HashSet::new();
    let mut vars = Vec::new();
    for name in SAFE_ENV_VARS {
        if seen.insert(*name)
            && let Ok(value) = std::env::var(name)
        {
            vars.push(((*name).to_string(), value));
        }
    }
    for name in passthrough {
        if seen.insert(name.as_str())
            && let Ok(value) = std::env::var(name)
        {
            vars.push((name.clone(), value));
        }
    }
    vars
}

/// Encode allowed paths for transport to the helper child via env var.
pub fn encode_paths(paths: &[PathBuf]) -> String {
    paths
        .iter()
        .map(|p| p.to_string_lossy().to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(unix)]
fn decode_paths(raw: &str) -> Vec<PathBuf> {
    raw.lines()
        .filter(|l| !l.is_empty())
        .map(PathBuf::from)
        .collect()
}

/// Entry point for the re-exec helper child (`enchanter __sandboxed-exec <cmd>`).
///
/// Reads the command from argv and allowed paths from the environment, applies
/// the filesystem sandbox to this (single-threaded) process, then replaces the
/// process image with `sh -c <command>`. Returns only on failure.
#[cfg(unix)]
pub fn run_sandboxed_child() -> anyhow::Result<()> {
    use std::os::unix::process::CommandExt;
    use std::process::Command;

    let command = std::env::args()
        .nth(2)
        .ok_or_else(|| anyhow::anyhow!("{}: missing command argument", SANDBOX_ARG))?;
    let paths = std::env::var(SANDBOX_PATHS_ENV)
        .map(|raw| decode_paths(&raw))
        .unwrap_or_default();

    // Build an allowlisted environment for the shell: safe base variables plus
    // any exact names listed in ENCHANTER_SANDBOX_PASSTHROUGH. Nothing else
    // (including secrets and the internal ENCHANTER_SANDBOX_* helper vars) is
    // inherited by the shell.
    let passthrough: Vec<String> = std::env::var(SANDBOX_PASSTHROUGH_ENV)
        .map(|s| {
            s.split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect()
        })
        .unwrap_or_default();

    let env_vars: Vec<(String, String)> = environment_for_sandbox(&passthrough)
        .into_iter()
        .filter(|(key, _)| !key.starts_with("ENCHANTER_SANDBOX_"))
        .collect();

    apply(&paths)?;

    // exec replaces this process; it only returns if the exec itself failed.
    let err = Command::new("sh")
        .arg("-c")
        .arg(&command)
        .env_clear()
        .envs(env_vars)
        .exec();
    Err(anyhow::Error::new(err).context("failed to exec sandboxed shell"))
}

#[cfg(not(unix))]
pub fn run_sandboxed_child() -> anyhow::Result<()> {
    anyhow::bail!("sandboxed exec is not supported on this platform")
}

// ── Linux: Landlock implementation ──

#[cfg(target_os = "linux")]
mod imp {
    use super::PathBuf;
    use landlock::{
        ABI, Access, AccessFs, AccessNet, BitFlags, CompatLevel, Compatible, PathBeneath, PathFd,
        Ruleset, RulesetAttr, RulesetCreatedAttr, RulesetStatus, Scope,
    };
    use std::path::Path;

    /// System directories the sandboxed shell may read and execute from (so it
    /// can run programs and load shared libraries) but never write to.
    /// `/proc` is deliberately absent: it exposes process environments,
    /// command lines, and other host details outside the sandbox's path model.
    const SYSTEM_RX: &[&str] = &[
        "/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/etc", "/opt", "/sys",
        "/run",
    ];

    /// Scratch directories the shell may read and write in addition to
    /// `allowed_paths`.
    const SCRATCH_RW: &[&str] = &["/tmp", "/var/tmp"];

    /// Device files the shell may read and write (curated; never all of /dev).
    const DEV_RW: &[&str] = &[
        "/dev/null",
        "/dev/zero",
        "/dev/full",
        "/dev/random",
        "/dev/urandom",
        "/dev/tty",
        "/dev/ptmx",
        "/dev/pts",
    ];

    /// Probe whether the running kernel supports `abi` under a hard
    /// requirement (the Landlock ruleset creation fails if any requested
    /// filesystem right is unsupported).
    fn probe_abi(abi: ABI) -> bool {
        Ruleset::default()
            .set_compatibility(CompatLevel::HardRequirement)
            .handle_access(AccessFs::from_all(abi))
            .and_then(|r| r.create())
            .is_ok()
    }

    /// Detect the highest Landlock ABI the running kernel supports, or
    /// `ABI::Unsupported` when Landlock is unavailable.
    fn current_abi() -> ABI {
        for abi in [
            ABI::V9,
            ABI::V8,
            ABI::V7,
            ABI::V6,
            ABI::V5,
            ABI::V4,
            ABI::V3,
            ABI::V2,
            ABI::V1,
        ] {
            if probe_abi(abi) {
                return abi;
            }
        }
        ABI::Unsupported
    }

    /// Whether the running kernel can enforce the sandbox (any Landlock ABI
    /// V1+). Kernels without Landlock fail closed (the parent refuses to run
    /// unsandboxed).
    pub fn is_supported() -> bool {
        current_abi() != ABI::Unsupported
    }

    /// Apply Landlock confinement to the current thread/process. Read+write is
    /// granted under each path in `allowed_paths` (and scratch dirs);
    /// read+execute under system directories. The enforced feature set is
    /// tiered by the detected ABI:
    /// - V1+: filesystem access control.
    /// - V4+: TCP bind/connect are handled and never granted (no `NetPort`
    ///   rules), so all TCP networking is denied.
    /// - V6+: scopes deny abstract Unix-socket connects and signaling outside
    ///   the sandbox domain.
    /// - V9+: `ResolveUnix` is handled but never granted, so every pathname
    ///   Unix-domain socket connect is denied.
    ///
    /// Everything else handled at the detected ABI is denied.
    pub fn apply(allowed_paths: &[PathBuf]) -> anyhow::Result<()> {
        let abi = current_abi();
        if abi == ABI::Unsupported {
            anyhow::bail!("Landlock is not supported by the running kernel");
        }
        let access_all = AccessFs::from_all(abi);
        let access_rx = AccessFs::from_read(abi);
        // Handle ResolveUnix in the ruleset but do NOT grant it in any path
        // rule: Landlock denies a handled access that no rule allows, so every
        // pathname Unix-domain socket connect is denied (D-Bus session/systemd
        // user manager, docker.sock, ssh-agent, the enchanter daemon socket,
        // and sockets under allowed_paths/scratch dirs). On kernels without
        // V9 this right does not exist and is simply not handled.
        let access_rw = access_all & !BitFlags::<AccessFs>::from(AccessFs::ResolveUnix);
        // File-appropriate rights for device entries: no directory-only rights
        // (Make*/Remove*/Refer), and never ResolveUnix.
        let access_file =
            AccessFs::from_file(abi) & !BitFlags::<AccessFs>::from(AccessFs::ResolveUnix);

        let mut ruleset = Ruleset::default()
            .set_compatibility(CompatLevel::HardRequirement)
            .handle_access(access_all)?;
        if abi >= ABI::V4 {
            // Handle TCP bind/connect without adding any NetPort rule, which
            // denies all TCP networking in the sandbox.
            ruleset = ruleset.handle_access(AccessNet::from_all(abi))?;
        }
        if abi >= ABI::V6 {
            // Scope abstract Unix sockets and signals to the sandbox domain.
            ruleset = ruleset.scope(Scope::from_all(abi))?;
        }
        let mut ruleset = ruleset.create()?;

        // Read+execute on system directories.
        for dir in SYSTEM_RX {
            if Path::new(dir).exists() {
                ruleset = ruleset.add_rule(PathBeneath::new(PathFd::new(dir)?, access_rx))?;
            }
        }

        // Read+write on the configured allowed paths plus scratch dirs.
        for path in allowed_paths
            .iter()
            .map(|p| p.to_path_buf())
            .chain(SCRATCH_RW.iter().map(PathBuf::from))
        {
            if path.exists() {
                ruleset = ruleset.add_rule(PathBeneath::new(PathFd::new(&path)?, access_rw))?;
            }
        }

        // Read+write on curated device files.
        for dev in DEV_RW {
            if Path::new(dev).exists() {
                ruleset = ruleset.add_rule(PathBeneath::new(PathFd::new(dev)?, access_file))?;
            }
        }

        let status = ruleset.restrict_self()?;
        if status.ruleset != RulesetStatus::FullyEnforced {
            anyhow::bail!("Landlock ruleset was not fully enforced by the kernel");
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
pub use imp::{apply, is_supported};

// ── Non-Linux stub ──

#[cfg(not(target_os = "linux"))]
pub fn is_supported() -> bool {
    false
}

#[cfg(not(target_os = "linux"))]
#[allow(dead_code)]
pub fn apply(_allowed_paths: &[PathBuf]) -> anyhow::Result<()> {
    anyhow::bail!("filesystem sandbox is only available on Linux (Landlock)")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn environment_for_sandbox_allowlists_and_passthrough() {
        let secret_name = "ENCHANTER_TEST_SUBAGENT_SECRET_TOKEN";
        let custom_name = "ENCHANTER_TEST_SUBAGENT_CUSTOM_VAR";
        let passthrough_name = "ENCHANTER_TEST_SUBAGENT_PASSTHROUGH_VAR";
        // SAFETY: These uniquely named variables are only touched by this test
        // and are removed before it returns.
        unsafe {
            std::env::set_var(secret_name, "top-secret");
            std::env::set_var(custom_name, "custom");
            std::env::set_var(passthrough_name, "passed");
        }

        // Without passthrough, no non-allowlisted variable (secret or not)
        // is included.
        let without = environment_for_sandbox(&[]);
        assert!(!without.iter().any(|(k, _)| k == secret_name));
        assert!(!without.iter().any(|(k, _)| k == custom_name));
        assert!(!without.iter().any(|(k, _)| k == passthrough_name));
        assert!(
            without
                .iter()
                .all(|(k, _)| SAFE_ENV_VARS.contains(&k.as_str()))
        );

        // Exact-name passthrough includes the named variable (even if it looks
        // like a secret) and deduplicates repeated names.
        let passthrough = vec![
            passthrough_name.to_string(),
            secret_name.to_string(),
            passthrough_name.to_string(),
        ];
        let with = environment_for_sandbox(&passthrough);
        assert!(
            with.iter()
                .any(|(k, v)| k == secret_name && v == "top-secret")
        );
        assert!(
            with.iter()
                .any(|(k, v)| k == passthrough_name && v == "passed")
        );
        assert!(!with.iter().any(|(k, _)| k == custom_name));
        let unique: HashSet<&str> = with.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(unique.len(), with.len());
        assert_eq!(
            with.iter().filter(|(k, _)| k == passthrough_name).count(),
            1
        );

        // SAFETY: Same uniquely named variables as above.
        unsafe {
            std::env::remove_var(secret_name);
            std::env::remove_var(custom_name);
            std::env::remove_var(passthrough_name);
        }
    }
}
