//! Inspects runtime files: stray DLLs, SHA-256, and reported version resources.
//! Reads file contents and metadata without loading the runtime.

use std::io::Read;
use std::path::{Path, PathBuf};

use l2d_core::L2dError;
use sha2::{Digest, Sha256};

use super::{ManifestFile, RuntimeManifest};

/// DLLs in `dir` that the manifest does not name, sorted. Other files and folders do not
/// matter: nothing loads them.
pub(super) fn stray_dlls(manifest: &RuntimeManifest, dir: &Path) -> Result<Vec<PathBuf>, L2dError> {
    let failed = |error: std::io::Error| L2dError::Runtime {
        detail: format!("listing the runtime directory {}: {error}", dir.display()),
    };
    let mut stray = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(failed)? {
        let path = entry.map_err(failed)?.path();
        let is_dll = path
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("dll"));
        let named = path.file_name().is_some_and(|name| {
            manifest
                .files
                .iter()
                .any(|file| name.eq_ignore_ascii_case(&file.name))
        });
        if is_dll && !named {
            stray.push(path);
        }
    }
    stray.sort();
    Ok(stray)
}

/// Lower-case hexadecimal SHA-256 of a file, read in pieces of 1 MiB.
pub fn sha256_of(path: &Path) -> Result<String, L2dError> {
    let failed = |error: std::io::Error| L2dError::Runtime {
        detail: format!("reading {}: {error}", path.display()),
    };
    let mut file = std::fs::File::open(path).map_err(failed)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = file.read(&mut buffer).map_err(failed)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

/// For a file that is not the release's: the version it reports against the one expected,
/// which is what tells a file of another release from a damaged one.
pub(super) fn version_note(path: &Path, expected: &ManifestFile) -> String {
    match file_version(path) {
        Some(found) if found != expected.version => format!(
            " (it reports file version {found}, the release has {}: a file of another \
             release)",
            expected.version
        ),
        Some(found) => format!(" (it reports file version {found}, as the release does)"),
        None => String::new(),
    }
}

/// The file version in the version resource of a DLL or program, as `a.b.c` (or `a.b.c.d`
/// when the fourth part is not zero). The file is read as data; it is not loaded and none
/// of its code runs. None when it has no such resource.
#[cfg(windows)]
pub fn file_version(path: &Path) -> Option<String> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_VER_GET_NEUTRAL, GetFileVersionInfoExW, GetFileVersionInfoSizeExW, VS_FIXEDFILEINFO,
        VerQueryValueW,
    };

    let name: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    // The file's own resource is asked for (`FILE_VER_GET_NEUTRAL`), not that of a
    // language file beside it.
    let mut handle = 0u32;
    // SAFETY: `name` is a NUL-terminated UTF-16 path and `handle` a valid output.
    let size =
        unsafe { GetFileVersionInfoSizeExW(FILE_VER_GET_NEUTRAL, name.as_ptr(), &mut handle) };
    if size == 0 {
        return None;
    }
    let mut block = vec![0u8; size as usize];
    // SAFETY: `block` is at least `size` bytes long.
    let read = unsafe {
        GetFileVersionInfoExW(
            FILE_VER_GET_NEUTRAL,
            name.as_ptr(),
            0,
            size,
            block.as_mut_ptr().cast(),
        )
    };
    if read == 0 {
        return None;
    }
    let root: [u16; 2] = [u16::from(b'\\'), 0];
    let mut info: *mut core::ffi::c_void = std::ptr::null_mut();
    let mut length = 0u32;
    // SAFETY: `block` holds the version information read above, `root` is NUL-terminated,
    // and the two outputs are valid for the call.
    let found =
        unsafe { VerQueryValueW(block.as_ptr().cast(), root.as_ptr(), &mut info, &mut length) };
    if found == 0 || info.is_null() || (length as usize) < size_of::<VS_FIXEDFILEINFO>() {
        return None;
    }
    // SAFETY: the call returned a pointer into `block`, which is alive, to at least
    // `length` bytes, enough for one such structure; the read does not rely on alignment.
    let fixed = unsafe { info.cast::<VS_FIXEDFILEINFO>().read_unaligned() };
    // The fixed part of a version resource starts with this signature; anything else is
    // not one.
    if fixed.dwSignature != 0xFEEF_04BD {
        return None;
    }
    let parts = [
        fixed.dwFileVersionMS >> 16,
        fixed.dwFileVersionMS & 0xffff,
        fixed.dwFileVersionLS >> 16,
        fixed.dwFileVersionLS & 0xffff,
    ];
    Some(if parts[3] == 0 {
        format!("{}.{}.{}", parts[0], parts[1], parts[2])
    } else {
        format!("{}.{}.{}.{}", parts[0], parts[1], parts[2], parts[3])
    })
}

/// File versions are a Windows resource; elsewhere none is read.
#[cfg(not(windows))]
pub fn file_version(_path: &Path) -> Option<String> {
    None
}
