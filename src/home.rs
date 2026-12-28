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

/// Run `f` while holding an exclusive advisory lock on `path`.
///
/// On Unix the lock file is created (or opened) owner-only (0600) and locked
/// with `flock(LOCK_EX)`; the lock is released when the file closes. On
/// non-Unix platforms this simply runs `f`.
pub fn with_file_lock<T>(path: &Path, f: impl FnOnce() -> anyhow::Result<T>) -> anyhow::Result<T> {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path)
            .map_err(|e| anyhow::anyhow!("opening lock file {}: {}", path.display(), e))?;
        if !file
            .metadata()
            .map(|m| m.file_type().is_file())
            .unwrap_or(false)
        {
            anyhow::bail!("lock path {} is not a regular file", path.display());
        }
        let _ = file.set_permissions(std::fs::Permissions::from_mode(0o600));
        let fd = file.as_raw_fd();
        // SAFETY: `fd` is a valid open file descriptor owned by `file`.
        let rc = unsafe { libc::flock(fd, libc::LOCK_EX) };
        if rc != 0 {
            return Err(anyhow::anyhow!(
                "locking {}: {}",
                path.display(),
                std::io::Error::last_os_error()
            ));
        }
        // The lock is held until `file` drops at the end of this scope.
        let result = f();
        // Drop the file (and release the lock) before returning.
        drop(file);
        result
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        f()
    }
}

/// Read a regular, non-symlink file `dir/name` bounded to `max_bytes`.
///
/// Returns `Ok(None)` when the file (or directory) does not exist. On Unix the
/// directory is opened with `O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC`, the file with
/// `openat(... O_RDONLY|O_NOFOLLOW|O_CLOEXEC)`, then `fstat` verifies it is a
/// regular file within the size cap before reading from the same descriptor —
/// closing the check-to-read TOCTOU window. Symlinks, non-regular files,
/// oversized files, and invalid UTF-8 return `Err`.
pub fn read_regular_file_bounded(
    dir: &Path,
    name: &str,
    max_bytes: u64,
) -> anyhow::Result<Option<String>> {
    if name.is_empty() || name == "." || name == ".." || name.contains('/') || name.contains('\0') {
        anyhow::bail!("invalid file name '{}'", name);
    }
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::fs::File;
        use std::io::Read;
        use std::os::fd::FromRawFd;
        use std::os::unix::ffi::OsStrExt;

        let dir_c = CString::new(dir.as_os_str().as_bytes())
            .map_err(|_| anyhow::anyhow!("invalid directory path {}", dir.display()))?;
        let name_c = CString::new(name).map_err(|_| anyhow::anyhow!("invalid file name"))?;

        // SAFETY: `dir_c` is a valid NUL-terminated path string.
        let dir_fd = unsafe {
            libc::open(
                dir_c.as_ptr(),
                libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if dir_fd < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ENOENT) {
                return Ok(None);
            }
            return Err(anyhow::anyhow!(
                "opening directory {}: {}",
                dir.display(),
                err
            ));
        }
        // SAFETY: `dir_fd` is a freshly opened valid descriptor; wrap it so it
        // is closed on every return path.
        let dir_file = unsafe { File::from_raw_fd(dir_fd) };
        use std::os::fd::AsRawFd;
        let dir_raw = dir_file.as_raw_fd();

        // SAFETY: `dir_raw` is a valid directory fd and `name_c` a valid
        // single-component relative path.
        let fd = unsafe {
            libc::openat(
                dir_raw,
                name_c.as_ptr(),
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0,
            )
        };
        if fd < 0 {
            let err = std::io::Error::last_os_error();
            let raw = err.raw_os_error();
            if raw == Some(libc::ENOENT) {
                return Ok(None);
            }
            if raw == Some(libc::ELOOP) {
                anyhow::bail!(
                    "{} is a symlink (symlinks are not allowed)",
                    dir.join(name).display()
                );
            }
            return Err(anyhow::anyhow!(
                "opening {}: {}",
                dir.join(name).display(),
                err
            ));
        }
        // SAFETY: `fd` is a freshly opened valid descriptor; wrap it so it is
        // closed on every return path.
        let file = unsafe { File::from_raw_fd(fd) };

        // SAFETY: `stat` is zero-initialized and `fd` is valid.
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::fstat(file.as_raw_fd(), &mut st) };
        if rc != 0 {
            return Err(anyhow::anyhow!(
                "fstat {}: {}",
                dir.join(name).display(),
                std::io::Error::last_os_error()
            ));
        }
        if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
            anyhow::bail!("{} is not a regular file", dir.join(name).display());
        }
        if st.st_size < 0 || (st.st_size as u64) > max_bytes {
            anyhow::bail!(
                "{} is {} bytes, exceeding the {} byte limit",
                dir.join(name).display(),
                st.st_size,
                max_bytes
            );
        }

        // Read from the same descriptor, still bounded by `max_bytes + 1` so a
        // file that grows after fstat is rejected rather than over-read.
        let mut buf = Vec::new();
        file.take(max_bytes.saturating_add(1))
            .read_to_end(&mut buf)
            .map_err(|e| anyhow::anyhow!("reading {}: {}", dir.join(name).display(), e))?;
        if buf.len() as u64 > max_bytes {
            anyhow::bail!(
                "{} exceeds the {} byte limit",
                dir.join(name).display(),
                max_bytes
            );
        }
        let content = String::from_utf8(buf).map_err(|e| {
            anyhow::anyhow!("{} is not valid UTF-8: {}", dir.join(name).display(), e)
        })?;
        Ok(Some(content))
    }
    #[cfg(not(unix))]
    {
        let path = dir.join(name);
        let meta = match std::fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(anyhow::anyhow!(
                    "reading metadata for {}: {}",
                    path.display(),
                    e
                ));
            }
        };
        if !meta.file_type().is_file() {
            anyhow::bail!("{} is not a regular file", path.display());
        }
        if meta.len() > max_bytes {
            anyhow::bail!(
                "{} is {} bytes, exceeding the {} byte limit",
                path.display(),
                meta.len(),
                max_bytes
            );
        }
        let content = std::fs::read_to_string(&path)
            .map_err(|e| anyhow::anyhow!("reading {}: {}", path.display(), e))?;
        if content.len() as u64 > max_bytes {
            anyhow::bail!("{} exceeds the {} byte limit", path.display(), max_bytes);
        }
        Ok(Some(content))
    }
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
    fn with_file_lock_runs_closure_and_creates_private_lock_file() {
        let dir = tempfile::tempdir().unwrap();
        let lock = dir.path().join("test.lock");
        let value = with_file_lock(&lock, || Ok(42)).unwrap();
        assert_eq!(value, 42);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert!(lock.exists());
            let mode = std::fs::metadata(&lock).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        #[cfg(not(unix))]
        {
            // Non-Unix fallback is a no-op lock wrapper; it does not create a
            // lock file.
            let _ = &lock;
        }

        let err: anyhow::Result<()> = with_file_lock(&lock, || anyhow::bail!("boom"));
        assert!(err.is_err());
    }

    #[test]
    fn read_regular_file_bounded_reads_and_rejects_bad_inputs() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("ok.md"), "hello").unwrap();
        assert_eq!(
            read_regular_file_bounded(dir.path(), "ok.md", 64).unwrap(),
            Some("hello".to_string())
        );
        assert_eq!(
            read_regular_file_bounded(dir.path(), "missing.md", 64).unwrap(),
            None
        );
        assert!(read_regular_file_bounded(dir.path(), "ok.md", 4).is_err());

        std::fs::write(dir.path().join("bad-utf8"), [0xffu8, 0xfe]).unwrap();
        assert!(read_regular_file_bounded(dir.path(), "bad-utf8", 64).is_err());

        std::fs::create_dir(dir.path().join("subdir")).unwrap();
        assert!(read_regular_file_bounded(dir.path(), "subdir", 64).is_err());

        #[cfg(unix)]
        {
            let outside = dir.path().join("outside.md");
            std::fs::write(&outside, "secret").unwrap();
            std::os::unix::fs::symlink(&outside, dir.path().join("link.md")).unwrap();
            assert!(read_regular_file_bounded(dir.path(), "link.md", 64).is_err());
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
