//! Home directory resolution and first-run auto-init.
//!
//! The home-directory override pattern (ENV_HOME env var with fallback to
//! ~/.app) is adapted from hermes-agent's get_hermes_home()
//! (hermes-agent/hermes_constants.py).
//!
//! The scaffold-on-first-run pattern (auto-creating dirs + seed files when
//! ~/.enchanter doesn't exist) mirrors hermes-agent's bootstrap: when
//! ~/.hermes is absent, hermes seeding creates config.yaml, memory files,
//! and skill directories. See hermes-agent/setup-hermes.sh and
//! hermes-agent/hermes_constants.py for the directory layout that informed
//! our HOME_SUBDIRS and SCAFFOLD_FILES.

use std::path::{Path, PathBuf};

const HOME_SUBDIRS: &[&str] = &["memories", "knowledge", "skills", "logs"];

const SCAFFOLD_FILES: &[(&str, &str)] = &[
    ("SOUL.md", include_str!("scaffold/SOUL.md")),
    ("config.yaml", include_str!("scaffold/config.yaml")),
];

/// Resolve `~/.enchanter` or `ENCHANTER_HOME` override.
// Pattern adapted from hermes-agent's get_hermes_home()
// (hermes-agent/hermes_constants.py:43): env var override → fallback to
// ~/APP_DIR. hermes-agent also has profile-aware path resolution and
// context-var overrides; enchanter simplifies to env var + home dir.
pub fn enchanter_home() -> PathBuf {
    std::env::var("ENCHANTER_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            dirs::home_dir()
                .expect("cannot find home directory")
                .join(".enchanter")
        })
}

/// Create a directory tree with owner-only permissions on Unix (0700).
/// `chmod` is best-effort: if permissions cannot be tightened (e.g. the
/// directory already exists and is owned elsewhere), the directory is still
/// considered ready.
#[cfg(unix)]
pub fn ensure_private_dir(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::create_dir_all(path)?;
    if let Ok(meta) = std::fs::metadata(path) {
        let mut perms = meta.permissions();
        perms.set_mode(0o700);
        let _ = std::fs::set_permissions(path, perms);
    }
    Ok(())
}

/// Non-Unix equivalent: no portable owner-only mode, just create the tree.
#[cfg(not(unix))]
pub fn ensure_private_dir(path: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(path)
}

/// Best-effort tighten a file to owner-only (0600) on Unix. No-op elsewhere.
/// Useful after opening a file that may already have existed (mode bits only
/// apply at creation time).
pub fn set_private_file_perms(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = std::fs::metadata(path) {
            let mut perms = meta.permissions();
            perms.set_mode(0o600);
            let _ = std::fs::set_permissions(path, perms);
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

/// Write a file with owner-only permissions on Unix (0600), creating or
/// truncating it. Existing files are tightened to 0600 best-effort. Used for
/// scaffold files that can contain private data (SOUL.md, config.yaml).
#[cfg(unix)]
pub fn write_private_file(path: &Path, content: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)?;
    file.write_all(content)?;
    // mode() only applies at creation — fix up a pre-existing file.
    set_private_file_perms(path);
    Ok(())
}

#[cfg(not(unix))]
pub fn write_private_file(path: &Path, content: &[u8]) -> std::io::Result<()> {
    std::fs::write(path, content)
}

/// Create the home directory scaffold on first run. Returns true if the home
/// directory did not exist initially (preserving wizard first-run semantics).
/// Always repairs a partial home: tightens the home and subdirectories to
/// owner-only permissions and creates any missing scaffold files without
/// overwriting existing SOUL.md/config.yaml.
// Pattern adapted from hermes-agent's bootstrap: setup-hermes.sh creates
// ~/.hermes/ with config.yaml, memory dirs, and skill dirs on first run.
// The seed-file approach (SOUL.md, config.yaml) mirrors hermes-agent's
// default SOUL.md seeding (hermes-agent/RELEASE_v0.3.0.md: "Seed a default
// global SOUL.md").
pub fn init_home() -> anyhow::Result<bool> {
    init_home_at(&enchanter_home())
}

fn init_home_at(home: &Path) -> anyhow::Result<bool> {
    let existed = home.exists();

    ensure_private_dir(home)?;

    for subdir in HOME_SUBDIRS {
        ensure_private_dir(&home.join(subdir))?;
    }

    for (path, content) in SCAFFOLD_FILES {
        let file_path = home.join(path);
        if !file_path.exists() {
            write_private_file(&file_path, content.as_bytes())?;
        }
    }

    Ok(!existed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_home_at_scaffolds_and_repairs_partial_home() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("enchanter-home");

        // Fresh home: creates scaffold and reports fresh.
        assert!(init_home_at(&home).unwrap());
        assert!(home.join("SOUL.md").exists());
        assert!(home.join("config.yaml").exists());
        for subdir in HOME_SUBDIRS {
            assert!(home.join(subdir).is_dir(), "missing subdir {subdir}");
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode(&home), 0o700);
            for subdir in HOME_SUBDIRS {
                assert_eq!(mode(&home.join(subdir)), 0o700);
            }
            assert_eq!(mode(&home.join("SOUL.md")), 0o600);
            assert_eq!(mode(&home.join("config.yaml")), 0o600);
        }

        // Simulate a partial home with a customized config and missing files,
        // plus overly permissive directory modes that should be tightened.
        write_private_file(&home.join("config.yaml"), b"custom: true\n").unwrap();
        std::fs::remove_file(home.join("SOUL.md")).unwrap();
        std::fs::remove_dir_all(home.join("memories")).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&home, std::fs::Permissions::from_mode(0o755)).unwrap();
        }

        // Existing home: not fresh, but repairs missing scaffold and perms.
        assert!(!init_home_at(&home).unwrap());
        assert_eq!(
            std::fs::read_to_string(home.join("config.yaml")).unwrap(),
            "custom: true\n"
        );
        assert!(home.join("SOUL.md").exists());
        assert!(home.join("memories").is_dir());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode(&home), 0o700);
            assert_eq!(mode(&home.join("memories")), 0o700);
            assert_eq!(mode(&home.join("SOUL.md")), 0o600);
        }
    }

    #[test]
    fn write_private_file_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("private.txt");
        write_private_file(&path, b"secret").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "secret");

        // Overwriting an existing file still tightens permissions.
        ensure_private_dir(dir.path()).unwrap();
        write_private_file(&path, b"updated").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "updated");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
            let dir_mode = std::fs::metadata(dir.path()).unwrap().permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700);
        }
    }
}
