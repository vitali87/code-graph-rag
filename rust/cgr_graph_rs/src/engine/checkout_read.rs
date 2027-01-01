//! Unified TOCTOU-safe read-only access to checkout files (issue #4297).
//!
//! Every read of a checkout's file obeys one rule:
//! 1. Open first, then decide from the open descriptor (`fstat` / handle metadata),
//!    never from the path again.
//! 2. Refuse a symlink in any path component below `root`:
//!    - On Linux, try `openat2` with `RESOLVE_BENEATH` (and `RESOLVE_NO_SYMLINKS`
//!      when `allow_in_root_symlinks` is false).
//!    - Elsewhere on Unix (and on fallback from `openat2`), step component-by-component
//!      from the root's descriptor using `O_NOFOLLOW`; when `allow_in_root_symlinks`
//!      is true, an in-checkout link is expanded via `readlinkat` and re-walked strictly
//!      beneath the root descriptor.
//! 3. On Windows, open the handle and compare its final path
//!    (`GetFinalPathNameByHandleW`) with the root handle's final path.

use std::fs::File;
use std::io::{self, Read};
use std::path::{Component, Path};

/// Why a confined checkout read refused or failed.
#[derive(Debug)]
pub(crate) enum CheckoutReadError {
    NotFound,
    Rejected,
    TooLarge,
    Io(#[allow(dead_code)] io::Error),
}

/// Open a regular file confined beneath `root`.
pub(crate) fn open_checkout_file(
    root: &Path,
    path: &Path,
    allow_in_root_symlinks: bool,
) -> Result<File, CheckoutReadError> {
    open_platform(root, path, allow_in_root_symlinks)
}

/// Read up to `limit` bytes from a regular file confined beneath `root`.
pub(crate) fn read_checkout_bytes(
    root: &Path,
    path: &Path,
    allow_in_root_symlinks: bool,
    limit: usize,
) -> Result<Vec<u8>, CheckoutReadError> {
    let file = open_checkout_file(root, path, allow_in_root_symlinks)?;
    let mut out = Vec::new();
    file.take(limit as u64)
        .read_to_end(&mut out)
        .map_err(CheckoutReadError::Io)?;
    Ok(out)
}

/// Read up to `limit` bytes from a confined checkout file, returning `None` on
/// any rejection or I/O error.
pub(crate) fn read_checkout_head(
    root: &Path,
    path: &Path,
    allow_in_root_symlinks: bool,
    limit: usize,
) -> Option<Vec<u8>> {
    read_checkout_bytes(root, path, allow_in_root_symlinks, limit).ok()
}

/// Read a confined checkout file enforcing an exact maximum byte size via both
/// the open descriptor's metadata and the read count.
pub(crate) fn read_checkout_bounded(
    root: &Path,
    path: &Path,
    allow_in_root_symlinks: bool,
    max_bytes: u64,
) -> Result<Vec<u8>, CheckoutReadError> {
    let file = open_checkout_file(root, path, allow_in_root_symlinks)?;
    let meta = file.metadata().map_err(CheckoutReadError::Io)?;
    if !meta.file_type().is_file() {
        return Err(CheckoutReadError::Rejected);
    }
    if meta.len() > max_bytes {
        return Err(CheckoutReadError::TooLarge);
    }
    let mut out = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut out)
        .map_err(CheckoutReadError::Io)?;
    if out.len() as u64 > max_bytes {
        return Err(CheckoutReadError::TooLarge);
    }
    Ok(out)
}

/// Strip an aliased ancestor prefix of `path` that canonicalizes to
/// `real_root` (e.g. macOS `/var` -> `/private/var` or Windows 8.3 short
/// paths), scanning shallowest-to-deepest so components below `root` are
/// returned verbatim and never canonicalized beforehand.
fn match_root_alias_parts(path: &Path, real_root: &Path) -> Option<Vec<std::ffi::OsString>> {
    let mut prefix = std::path::PathBuf::new();
    let mut iter = path.components();
    while let Some(component) = iter.next() {
        prefix.push(component.as_os_str());
        if let Ok(resolved) = std::fs::canonicalize(&prefix) {
            let matches = {
                #[cfg(windows)]
                {
                    resolved
                        .to_string_lossy()
                        .eq_ignore_ascii_case(&real_root.to_string_lossy())
                }
                #[cfg(not(windows))]
                {
                    resolved == real_root
                }
            };
            if matches {
                let mut rest = Vec::new();
                for tail in iter {
                    match tail {
                        Component::CurDir => {}
                        Component::ParentDir => rest.push(std::ffi::OsString::from("..")),
                        Component::Normal(part) => rest.push(part.to_os_string()),
                        Component::RootDir | Component::Prefix(_) => return None,
                    }
                }
                return Some(rest);
            }
        }
    }
    None
}

/// Relative components of `path` beneath `root`, without resolving any links
/// below `root`.
fn relative_parts(root: &Path, real_root: &Path, path: &Path) -> Option<Vec<std::ffi::OsString>> {
    let to_parts = |p: &Path| -> Option<Vec<std::ffi::OsString>> {
        let mut parts = Vec::new();
        for component in p.components() {
            match component {
                Component::CurDir => {}
                Component::ParentDir => parts.push(std::ffi::OsString::from("..")),
                Component::Normal(part) => parts.push(part.to_os_string()),
                Component::RootDir | Component::Prefix(_) => return None,
            }
        }
        Some(parts)
    };

    if !path.is_absolute() {
        let parts = to_parts(path)?;
        if !root.is_absolute() {
            if let Some(root_parts) = to_parts(root) {
                if !root_parts.is_empty() && parts.len() >= root_parts.len() {
                    let prefix_matches = parts.iter().zip(root_parts.iter()).all(|(a, b)| {
                        #[cfg(windows)]
                        {
                            a.to_string_lossy()
                                .eq_ignore_ascii_case(&b.to_string_lossy())
                        }
                        #[cfg(not(windows))]
                        {
                            a == b
                        }
                    });
                    if prefix_matches {
                        return Some(parts[root_parts.len()..].to_vec());
                    }
                }
            }
        }
        return Some(parts);
    }

    if let Ok(stripped) = path.strip_prefix(root) {
        return to_parts(stripped);
    }
    if let Ok(stripped) = path.strip_prefix(real_root) {
        return to_parts(stripped);
    }
    if let Ok(abs_root) = std::path::absolute(root) {
        if let Ok(stripped) = path.strip_prefix(&abs_root) {
            return to_parts(stripped);
        }
    }
    match_root_alias_parts(path, real_root)
}

#[cfg(unix)]
fn open_platform(
    root: &Path,
    path: &Path,
    allow_in_root_symlinks: bool,
) -> Result<File, CheckoutReadError> {
    use std::collections::VecDeque;
    use std::ffi::{CString, OsStr, OsString};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::{FromRawFd, RawFd};

    const MAX_SYMLINK_HOPS: usize = 40;

    struct OwnedFd(RawFd);
    impl Drop for OwnedFd {
        fn drop(&mut self) {
            if self.0 >= 0 {
                unsafe {
                    libc::close(self.0);
                }
            }
        }
    }

    fn map_errno(err: i32) -> CheckoutReadError {
        if err == libc::ENOENT || err == libc::ENOTDIR {
            CheckoutReadError::NotFound
        } else if err == libc::ELOOP || err == libc::EXDEV || err == libc::EISDIR {
            CheckoutReadError::Rejected
        } else {
            CheckoutReadError::Io(io::Error::from_raw_os_error(err))
        }
    }

    fn to_cstring(s: &OsStr) -> Result<CString, CheckoutReadError> {
        CString::new(s.as_bytes()).map_err(|_| CheckoutReadError::Rejected)
    }

    fn validate_regular(file: File) -> Result<File, CheckoutReadError> {
        let meta = file.metadata().map_err(CheckoutReadError::Io)?;
        if !meta.file_type().is_file() {
            return Err(CheckoutReadError::Rejected);
        }
        Ok(file)
    }

    fn readlink_at(dir_fd: RawFd, name: &CString) -> Result<OsString, i32> {
        let mut size = 256usize;
        loop {
            let mut buf = vec![0u8; size];
            let n = unsafe {
                libc::readlinkat(
                    dir_fd,
                    name.as_ptr(),
                    buf.as_mut_ptr().cast::<libc::c_char>(),
                    buf.len(),
                )
            };
            if n < 0 {
                return Err(io::Error::last_os_error()
                    .raw_os_error()
                    .unwrap_or(libc::EINVAL));
            }
            let n = n as usize;
            if n < buf.len() {
                buf.truncate(n);
                return Ok(OsStr::from_bytes(&buf).to_os_string());
            }
            size = size.saturating_mul(2);
            if size > 65_536 {
                return Err(libc::ENAMETOOLONG);
            }
        }
    }

    #[cfg(target_os = "linux")]
    fn try_openat2(
        root_fd: RawFd,
        rel_parts: &[OsString],
        allow_in_root_symlinks: bool,
    ) -> Option<Result<File, CheckoutReadError>> {
        use std::sync::atomic::{AtomicU8, Ordering};

        // 0 = unknown, 1 = supported, 2 = unavailable.
        static SUPPORTED: AtomicU8 = AtomicU8::new(0);
        if SUPPORTED.load(Ordering::Relaxed) == 2 {
            return None;
        }
        if rel_parts.is_empty() {
            return Some(Err(CheckoutReadError::Rejected));
        }

        #[repr(C)]
        struct OpenHow {
            flags: u64,
            mode: u64,
            resolve: u64,
        }
        const RESOLVE_NO_SYMLINKS: u64 = 0x04;
        const RESOLVE_BENEATH: u64 = 0x08;

        let mut joined = Vec::new();
        for (idx, part) in rel_parts.iter().enumerate() {
            if idx > 0 {
                joined.push(b'/');
            }
            joined.extend_from_slice(part.as_bytes());
        }
        let Ok(c_rel) = CString::new(joined) else {
            return Some(Err(CheckoutReadError::Rejected));
        };
        let mut resolve = RESOLVE_BENEATH;
        if !allow_in_root_symlinks {
            resolve |= RESOLVE_NO_SYMLINKS;
        }
        let how = OpenHow {
            flags: (libc::O_RDONLY | libc::O_NONBLOCK | libc::O_CLOEXEC) as u64,
            mode: 0,
            resolve,
        };
        let fd = unsafe {
            libc::syscall(
                libc::SYS_openat2,
                root_fd,
                c_rel.as_ptr(),
                &how as *const OpenHow,
                std::mem::size_of::<OpenHow>(),
            )
        };
        if fd >= 0 {
            SUPPORTED.store(1, Ordering::Relaxed);
            let file = unsafe { File::from_raw_fd(fd as RawFd) };
            return Some(validate_regular(file));
        }
        let err = io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EIO);
        if err == libc::ENOSYS || err == libc::EPERM || err == libc::EINVAL {
            SUPPORTED.store(2, Ordering::Relaxed);
            return None;
        }
        SUPPORTED.store(1, Ordering::Relaxed);
        if err == libc::EAGAIN || (err == libc::EXDEV && allow_in_root_symlinks) {
            // EAGAIN: a rename anywhere on the system while the kernel resolved a ".." of an
            // in-checkout link. EXDEV: RESOLVE_BENEATH refuses an absolute link, also one that
            // stays inside. The confined O_NOFOLLOW stepper decides both safely.
            return None;
        }
        Some(Err(map_errno(err)))
    }

    let real_root = std::fs::canonicalize(root).map_err(|err| {
        if err.kind() == io::ErrorKind::NotFound {
            CheckoutReadError::NotFound
        } else {
            CheckoutReadError::Io(err)
        }
    })?;
    let abs_root = std::path::absolute(root).ok();
    let rel_parts = relative_parts(root, &real_root, path).ok_or(CheckoutReadError::Rejected)?;
    if rel_parts.is_empty() {
        return Err(CheckoutReadError::Rejected);
    }

    let c_root = to_cstring(real_root.as_os_str())?;
    let root_fd = unsafe {
        libc::open(
            c_root.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
        )
    };
    if root_fd < 0 {
        let err = io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EIO);
        return Err(map_errno(err));
    }

    let mut dir_fds: Vec<OwnedFd> = vec![OwnedFd(root_fd)];

    #[cfg(target_os = "linux")]
    if let Some(outcome) = try_openat2(dir_fds[0].0, &rel_parts, allow_in_root_symlinks) {
        return outcome;
    }

    let mut pending: VecDeque<OsString> = rel_parts.into_iter().collect();
    let mut hops = 0usize;

    let expand_target = |target: &OsStr| -> Result<(bool, Vec<OsString>), CheckoutReadError> {
        let bytes = target.as_bytes();
        if bytes.contains(&0) {
            return Err(CheckoutReadError::Rejected);
        }
        let target_path = Path::new(target);
        if !target_path.is_absolute() {
            let mut out = Vec::new();
            for component in target_path.components() {
                match component {
                    Component::CurDir => {}
                    Component::ParentDir => out.push(OsString::from("..")),
                    Component::Normal(p) => out.push(p.to_os_string()),
                    Component::RootDir | Component::Prefix(_) => {
                        return Err(CheckoutReadError::Rejected);
                    }
                }
            }
            return Ok((false, out));
        }
        if let Ok(stripped) = target_path
            .strip_prefix(&real_root)
            .or_else(|_| target_path.strip_prefix(root))
            .or_else(|_| {
                abs_root
                    .as_deref()
                    .ok_or(())
                    .and_then(|abs| target_path.strip_prefix(abs).map_err(|_| ()))
            })
        {
            let mut out = Vec::new();
            for component in stripped.components() {
                match component {
                    Component::CurDir => {}
                    Component::ParentDir => out.push(OsString::from("..")),
                    Component::Normal(p) => out.push(p.to_os_string()),
                    Component::RootDir | Component::Prefix(_) => {
                        return Err(CheckoutReadError::Rejected);
                    }
                }
            }
            return Ok((true, out));
        }
        let out =
            match_root_alias_parts(target_path, &real_root).ok_or(CheckoutReadError::Rejected)?;
        Ok((true, out))
    };

    let is_symlink_errno = |err: i32| -> bool {
        #[cfg(any(
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "netbsd",
            target_os = "openbsd"
        ))]
        if err == libc::EMLINK {
            return true;
        }
        err == libc::ELOOP
    };

    while let Some(comp) = pending.pop_front() {
        if comp.is_empty() || comp == "." {
            continue;
        }
        if comp == ".." {
            if dir_fds.len() == 1 {
                return Err(CheckoutReadError::Rejected);
            }
            dir_fds.pop();
            continue;
        }
        while pending
            .front()
            .is_some_and(|next| next.is_empty() || next == ".")
        {
            pending.pop_front();
        }
        let is_last = pending.is_empty();
        let cur_fd = dir_fds.last().expect("root fd stays open").0;
        let c_comp = to_cstring(&comp)?;

        if !is_last {
            let child = unsafe {
                libc::openat(
                    cur_fd,
                    c_comp.as_ptr(),
                    libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                )
            };
            if child >= 0 {
                dir_fds.push(OwnedFd(child));
                continue;
            }
            let err = io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EIO);
            if !is_symlink_errno(err) && err != libc::ENOTDIR {
                return Err(map_errno(err));
            }
            let target = match readlink_at(cur_fd, &c_comp) {
                Ok(target) => target,
                Err(_) => return Err(map_errno(err)),
            };
            if !allow_in_root_symlinks {
                return Err(CheckoutReadError::Rejected);
            }
            hops += 1;
            if hops > MAX_SYMLINK_HOPS {
                return Err(CheckoutReadError::Rejected);
            }
            let (reset, extra) = expand_target(&target)?;
            if reset {
                dir_fds.truncate(1);
            }
            for part in extra.into_iter().rev() {
                pending.push_front(part);
            }
            continue;
        }

        let leaf = unsafe {
            libc::openat(
                cur_fd,
                c_comp.as_ptr(),
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
            )
        };
        if leaf >= 0 {
            let file = unsafe { File::from_raw_fd(leaf) };
            return validate_regular(file);
        }
        let err = io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EIO);
        if !is_symlink_errno(err) {
            return Err(map_errno(err));
        }
        if !allow_in_root_symlinks {
            return Err(CheckoutReadError::Rejected);
        }
        hops += 1;
        if hops > MAX_SYMLINK_HOPS {
            return Err(CheckoutReadError::Rejected);
        }
        let target = readlink_at(cur_fd, &c_comp).map_err(map_errno)?;
        let (reset, extra) = expand_target(&target)?;
        if reset {
            dir_fds.truncate(1);
        }
        for part in extra.into_iter().rev() {
            pending.push_front(part);
        }
    }

    Err(CheckoutReadError::Rejected)
}

#[cfg(windows)]
fn open_platform(
    root: &Path,
    path: &Path,
    allow_in_root_symlinks: bool,
) -> Result<File, CheckoutReadError> {
    use std::fs::OpenOptions;
    use std::os::windows::ffi::OsStringExt;
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        GetFileType, GetFinalPathNameByHandleW, FILE_ATTRIBUTE_DIRECTORY,
        FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT,
        FILE_NAME_NORMALIZED, FILE_TYPE_DISK,
    };

    fn final_path(file: &File) -> io::Result<String> {
        let handle = file.as_raw_handle();
        let mut size = 260u32;
        loop {
            let mut buf = vec![0u16; size as usize];
            let written = unsafe {
                GetFinalPathNameByHandleW(handle, buf.as_mut_ptr(), size, FILE_NAME_NORMALIZED)
            };
            if written == 0 {
                return Err(io::Error::last_os_error());
            }
            if written < size {
                buf.truncate(written as usize);
                return Ok(std::ffi::OsString::from_wide(&buf)
                    .to_string_lossy()
                    .into_owned());
            }
            size = written + 1;
        }
    }

    fn normalize_lex(parts: Vec<std::ffi::OsString>) -> Option<Vec<std::ffi::OsString>> {
        let mut stack = Vec::new();
        for part in parts {
            if part.is_empty() || part == "." {
                continue;
            }
            if part == ".." {
                stack.pop()?;
                continue;
            }
            stack.push(part);
        }
        (!stack.is_empty()).then_some(stack)
    }

    let real_root = std::fs::canonicalize(root).map_err(|err| {
        if err.kind() == io::ErrorKind::NotFound {
            CheckoutReadError::NotFound
        } else {
            CheckoutReadError::Io(err)
        }
    })?;
    let rel_parts = relative_parts(root, &real_root, path).ok_or(CheckoutReadError::Rejected)?;
    let stack = normalize_lex(rel_parts).ok_or(CheckoutReadError::Rejected)?;

    let root_file = OpenOptions::new()
        .access_mode(0)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(&real_root)
        .map_err(|err| {
            if err.kind() == io::ErrorKind::NotFound {
                CheckoutReadError::NotFound
            } else {
                CheckoutReadError::Io(err)
            }
        })?;
    let root_final = final_path(&root_file).map_err(CheckoutReadError::Io)?;

    let mut target = std::path::PathBuf::from(&real_root);
    for part in &stack {
        target.push(part);
    }

    let mut options = OpenOptions::new();
    options.read(true);
    if !allow_in_root_symlinks {
        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let file = options.open(&target).map_err(|err| {
        if err.kind() == io::ErrorKind::NotFound {
            CheckoutReadError::NotFound
        } else {
            CheckoutReadError::Io(err)
        }
    })?;

    if unsafe { GetFileType(file.as_raw_handle()) } != FILE_TYPE_DISK {
        return Err(CheckoutReadError::Rejected);
    }
    let meta = file.metadata().map_err(CheckoutReadError::Io)?;
    let attrs = meta.file_attributes();
    if !allow_in_root_symlinks && (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
        return Err(CheckoutReadError::Rejected);
    }
    if (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0 || !meta.file_type().is_file() {
        return Err(CheckoutReadError::Rejected);
    }

    let file_final = final_path(&file).map_err(CheckoutReadError::Io)?;
    let root_trimmed = root_final.trim_end_matches('\\');
    let file_trimmed = file_final.trim_end_matches('\\');
    let root_cf = root_trimmed.to_ascii_lowercase();
    let file_cf = file_trimmed.to_ascii_lowercase();
    let prefix = format!("{root_cf}\\");
    if !file_cf.starts_with(&prefix) {
        return Err(CheckoutReadError::Rejected);
    }
    if !allow_in_root_symlinks {
        let mut expected = std::path::PathBuf::from(root_trimmed);
        for part in &stack {
            expected.push(part);
        }
        if file_cf
            != expected
                .to_string_lossy()
                .trim_end_matches('\\')
                .to_ascii_lowercase()
        {
            return Err(CheckoutReadError::Rejected);
        }
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let stamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "cgr-checkout-read-{label}-{}-{stamp}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[cfg(unix)]
    #[test]
    fn refuses_outside_symlink_and_parent_symlink_and_keeps_in_checkout_link() {
        use std::os::unix::fs::symlink;

        let tmp = TempDir::new("unix");
        let root = tmp.0.join("repo");
        let outside = tmp.0.join("outside.txt");
        let outside_dir = tmp.0.join("outside_dir");
        fs::create_dir_all(root.join("sub")).unwrap();
        fs::create_dir_all(&outside_dir).unwrap();
        fs::write(&outside, b"secret").unwrap();
        fs::write(outside_dir.join("leak.txt"), b"leak").unwrap();
        fs::write(root.join("sub/real.ts"), b"export const x = 1;").unwrap();

        // Direct regular file works under both policies.
        assert_eq!(
            read_checkout_bytes(&root, &root.join("sub/real.ts"), false, usize::MAX).unwrap(),
            b"export const x = 1;"
        );

        // Leaf symlink to outside is refused even when in-checkout links are allowed.
        let escape_leaf = root.join("escape.ts");
        symlink(&outside, &escape_leaf).unwrap();
        assert!(matches!(
            read_checkout_bytes(&root, &escape_leaf, false, usize::MAX),
            Err(CheckoutReadError::Rejected)
        ));
        assert!(matches!(
            read_checkout_bytes(&root, &escape_leaf, true, usize::MAX),
            Err(CheckoutReadError::Rejected)
        ));

        // Parent directory symlink to outside is refused under both policies.
        let escape_dir = root.join("linked_out");
        symlink(&outside_dir, &escape_dir).unwrap();
        assert!(matches!(
            read_checkout_bytes(&root, &escape_dir.join("leak.txt"), false, usize::MAX),
            Err(CheckoutReadError::Rejected)
        ));
        assert!(matches!(
            read_checkout_bytes(&root, &escape_dir.join("leak.txt"), true, usize::MAX),
            Err(CheckoutReadError::Rejected)
        ));

        // Relative and absolute in-checkout symlinks are refused when disallowed and
        // followed safely when allowed.
        let rel_inside = root.join("rel_inside.ts");
        symlink(Path::new("sub/real.ts"), &rel_inside).unwrap();
        assert!(matches!(
            read_checkout_bytes(&root, &rel_inside, false, usize::MAX),
            Err(CheckoutReadError::Rejected)
        ));
        assert_eq!(
            read_checkout_bytes(&root, &rel_inside, true, usize::MAX).unwrap(),
            b"export const x = 1;"
        );

        let abs_inside = root.join("abs_inside.ts");
        symlink(
            fs::canonicalize(root.join("sub/real.ts")).unwrap(),
            &abs_inside,
        )
        .unwrap();
        assert!(matches!(
            read_checkout_bytes(&root, &abs_inside, false, usize::MAX),
            Err(CheckoutReadError::Rejected)
        ));
        assert_eq!(
            read_checkout_bytes(&root, &abs_inside, true, usize::MAX).unwrap(),
            b"export const x = 1;"
        );
    }

    #[cfg(unix)]
    #[test]
    fn per_reader_swap_between_check_and_open_never_follows_outside_link() {
        use std::os::unix::fs::symlink;

        use crate::engine::go::facts::Groups;
        use crate::engine::ignore::{load_ignore_patterns, IgnoreRules};
        use crate::engine::js_ts::resolve::files::Files;
        use crate::engine::js_ts::{Claim, WalkRules};
        use crate::engine::Engine;
        use crate::trees::tests::rules;

        let tmp = TempDir::new("per-reader-swap");
        let root = tmp.0.join("repo");
        let outside = tmp.0.join("outside_secret");
        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(&outside).unwrap();

        let outside_ts = outside.join("secret.ts");
        fs::write(
            &outside_ts,
            b"export function leakedSecret() { return 42; }\n",
        )
        .unwrap();
        let outside_cfg = outside.join("secret.json");
        fs::write(
            &outside_cfg,
            b"{\"compilerOptions\":{\"paths\":{\"@leak/*\":[\"*\"]}}}\n",
        )
        .unwrap();
        let outside_ignore = outside.join("secret.ignore");
        fs::write(&outside_ignore, b"leaked_pattern/\n").unwrap();
        let outside_go = outside.join("secret.go");
        fs::write(&outside_go, b"package secret\nfunc LeakedGo() {}\n").unwrap();

        // 1. JS/TS preview reader (#3992): walk admits `src/app.ts`, then it is swapped
        //    for an outside symlink before `js_ts_read` opens it.
        let app_ts = root.join("src/app.ts");
        fs::write(&app_ts, b"export function safeFn() { return 1; }\n").unwrap();
        let kept_ts = root.join("src/kept.ts");
        fs::write(&kept_ts, b"export function keptFn() { return 2; }\n").unwrap();
        let in_root_link = root.join("src/alias.ts");
        symlink(Path::new("kept.ts"), &in_root_link).unwrap();

        // Swap the admitted regular file for an outside symlink before Rust opens it.
        fs::remove_file(&app_ts).unwrap();
        symlink(&outside_ts, &app_ts).unwrap();

        let engine = Engine::new(1).unwrap();
        let trees = rules();
        let walk_rules = WalkRules {
            trees: &trees,
            interface: None,
            groups: Default::default(),
        };
        let claims = [
            Claim {
                path: "src/app.ts".to_owned(),
                language: "typescript".to_owned(),
                module_qn: "proj.src.app".to_owned(),
            },
            Claim {
                path: "src/alias.ts".to_owned(),
                language: "typescript".to_owned(),
                module_qn: "proj.src.alias".to_owned(),
            },
        ];
        let read = engine.js_ts_read(&root, &claims, &walk_rules);
        assert!(read[0].is_none(), "swapped outside symlink must be refused");
        assert!(
            read[1].is_some(),
            "in-checkout symlink admitted by walk must remain readable"
        );

        // 2. JS/TS resolver `Files`: `is_file_inside` passes, then swap for outside link.
        let tsconfig = root.join("tsconfig.json");
        fs::write(&tsconfig, b"{\"compilerOptions\":{}}\n").unwrap();
        let files = Files::new(&root);
        assert!(files.is_file_inside(&tsconfig));
        fs::remove_file(&tsconfig).unwrap();
        symlink(&outside_cfg, &tsconfig).unwrap();
        assert!(files.read_text(&tsconfig).is_none());
        assert!(files.read_bytes(&tsconfig).is_none());

        // 3. Ignore reader (`ignore/files.rs`): `.cgrignore` swapped for outside symlink.
        let cgrignore = root.join(".cgrignore");
        symlink(&outside_ignore, &cgrignore).unwrap();
        let ignored = load_ignore_patterns(&root);
        assert!(!ignored.exclude.contains("leaked_pattern/"));

        // 4. Go reader (`Engine::go_read`) & file_plan md5: swap `.go` after check.
        let main_go = root.join("src/main.go");
        fs::write(&main_go, b"package main\nfunc SafeGo() {}\n").unwrap();
        fs::remove_file(&main_go).unwrap();
        symlink(&outside_go, &main_go).unwrap();
        let go_read = engine.go_read(
            &root,
            &["src/main.go".to_owned()],
            None,
            None,
            Groups::default(),
        );
        assert!(go_read.covers(&root, None, None, Groups::default()));
        // `md5_file_in_root` refuses the swapped outside link.
        assert!(crate::engine::md5_file_in_root(&root, &main_go, true).is_none());

        // `file_plan` on a clean root with no links works normally.
        let _ = engine
            .file_plan(
                root.as_os_str(),
                &IgnoreRules::new(Vec::<&str>::new(), Vec::<&str>::new()),
            )
            .unwrap();
    }

    #[test]
    fn relative_checkout_root_accepts_root_prefixed_and_bare_paths() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let rel_root = PathBuf::from("target").join(format!(
            "cgr-checkout-read-rel-{}-{stamp}",
            std::process::id()
        ));
        fs::create_dir_all(&rel_root).unwrap();
        let _guard = TempDir(rel_root.clone());

        let nested_name = rel_root.clone();
        fs::create_dir_all(rel_root.join("sub")).unwrap();
        fs::create_dir_all(rel_root.join(&nested_name)).unwrap();
        fs::write(rel_root.join("a.py"), b"top-level").unwrap();
        fs::write(rel_root.join("sub/b.py"), b"sub-file").unwrap();
        fs::write(rel_root.join(&nested_name).join("a.py"), b"nested-trap").unwrap();

        // Root-prefixed path must read `<rel_root>/a.py`, NOT `<rel_root>/<rel_root>/a.py`.
        assert_eq!(
            read_checkout_bytes(&rel_root, &rel_root.join("a.py"), false, usize::MAX).unwrap(),
            b"top-level"
        );
        // Leading `./` spelling on root still strips the root prefix.
        let dotted_root = Path::new(".").join(&rel_root);
        assert_eq!(
            read_checkout_bytes(&dotted_root, &rel_root.join("a.py"), false, usize::MAX).unwrap(),
            b"top-level"
        );
        // Bare checkout key stays root-relative.
        assert_eq!(
            read_checkout_bytes(&rel_root, Path::new("sub/b.py"), false, usize::MAX).unwrap(),
            b"sub-file"
        );
        // A nested file under a same-named subdir is still reachable when root-prefixed.
        assert_eq!(
            read_checkout_bytes(
                &rel_root,
                &rel_root.join(&nested_name).join("a.py"),
                false,
                usize::MAX
            )
            .unwrap(),
            b"nested-trap"
        );
        // Traversal out of a relative root is still rejected.
        assert!(matches!(
            read_checkout_bytes(&rel_root, &rel_root.join("../outside.py"), true, usize::MAX),
            Err(CheckoutReadError::Rejected)
        ));
    }

    #[cfg(unix)]
    #[test]
    fn aliased_parent_root_reads_regular_file_and_still_refuses_in_root_symlinks() {
        use std::os::unix::fs::symlink;

        let tmp = TempDir::new("parent-alias");
        let real_parent = tmp.0.join("real_parent");
        let repo = real_parent.join("repo");
        let pkg = repo.join("packages/ui");
        fs::create_dir_all(&pkg).unwrap();
        fs::write(pkg.join("package.json"), b"{\"name\":\"@demo/ui\"}").unwrap();

        let alias_parent = tmp.0.join("alias_parent");
        symlink(&real_parent, &alias_parent).unwrap();

        let resolved_root = fs::canonicalize(&repo).unwrap();
        let aliased_manifest = alias_parent.join("repo/packages/ui/package.json");
        assert_eq!(
            read_checkout_bytes(&resolved_root, &aliased_manifest, false, usize::MAX).unwrap(),
            b"{\"name\":\"@demo/ui\"}"
        );

        // An in-root symlink reached through the aliased parent is still refused when disallowed.
        let in_root_link = repo.join("packages/link.json");
        symlink(Path::new("ui/package.json"), &in_root_link).unwrap();
        let aliased_link = alias_parent.join("repo/packages/link.json");
        assert!(matches!(
            read_checkout_bytes(&resolved_root, &aliased_link, false, usize::MAX),
            Err(CheckoutReadError::Rejected)
        ));
        assert_eq!(
            read_checkout_bytes(&resolved_root, &aliased_link, true, usize::MAX).unwrap(),
            b"{\"name\":\"@demo/ui\"}"
        );
    }
}
