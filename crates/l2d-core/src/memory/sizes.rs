//! Sizes: memory figures as messages state them, rows and bytes per row estimated from
//! a sample, the free physical memory of the host, and a memory size as the analyst
//! types it.

use crate::error::L2dError;

// Named by intra-doc links only.
#[cfg(doc)]
use super::budget::MemoryBudget;

/// `bytes` in the largest binary unit that keeps it at or above one, with one decimal.
pub(super) fn human(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["KiB", "MiB", "GiB", "TiB"];
    if bytes < 1024 {
        return format!("{bytes} B");
    }
    let mut value = bytes as f64 / 1024.0;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    format!("{value:.1} {}", UNITS[unit])
}

/// `bytes` for a message that must state the figure: readable and exact.
pub fn exact(bytes: u64) -> String {
    format!("{} ({bytes} bytes)", human(bytes))
}

/// What a sample of the first rows says about a source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowEstimate {
    /// The estimated number of rows in the whole source.
    pub total_rows: u64,
    /// The estimated memory one row takes while the operation processes it.
    pub bytes_per_row: u64,
}

/// Estimates rows and bytes per row of a source of `source_bytes` bytes from a sample:
/// the first `sample_rows` rows, which take `sample_bytes` bytes in the source.
///
/// `expansion` is declared by the operation: how many bytes of memory it needs per byte
/// of source while it processes a batch (parsing: [`crate::input::PARSE_EXPANSION`]).
/// Both figures are rounded up.
pub fn estimate_rows(
    source_bytes: u64,
    sample_bytes: u64,
    sample_rows: u64,
    expansion: f64,
) -> RowEstimate {
    if sample_rows == 0 {
        return RowEstimate {
            total_rows: 0,
            bytes_per_row: 0,
        };
    }
    let source_bytes_per_row = sample_bytes.div_ceil(sample_rows).max(1);
    let total_rows = if sample_bytes >= source_bytes {
        sample_rows
    } else {
        source_bytes.div_ceil(source_bytes_per_row).max(sample_rows)
    };
    RowEstimate {
        total_rows,
        bytes_per_row: (source_bytes_per_row as f64 * expansion).ceil() as u64,
    }
}

/// The physical memory the operating system reports as available, in bytes.
#[cfg(windows)]
pub fn free_physical_memory() -> Result<u64, L2dError> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

    let mut status = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        dwMemoryLoad: 0,
        ullTotalPhys: 0,
        ullAvailPhys: 0,
        ullTotalPageFile: 0,
        ullAvailPageFile: 0,
        ullTotalVirtual: 0,
        ullAvailVirtual: 0,
        ullAvailExtendedVirtual: 0,
    };
    // SAFETY: `status` is a valid, writable MEMORYSTATUSEX whose `dwLength` is set to
    // its size, as GlobalMemoryStatusEx requires; the call writes nothing else.
    let succeeded = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
    if succeeded {
        Ok(status.ullAvailPhys)
    } else {
        Err(L2dError::Runtime {
            detail: format!(
                "reading the free physical memory failed: {}",
                std::io::Error::last_os_error()
            ),
        })
    }
}

/// The physical memory the operating system reports as available, in bytes
/// (`MemAvailable` of `/proc/meminfo`).
#[cfg(target_os = "linux")]
pub fn free_physical_memory() -> Result<u64, L2dError> {
    let failed = |what: String| L2dError::Runtime {
        detail: format!("reading the free physical memory failed: {what}"),
    };
    let meminfo =
        std::fs::read_to_string("/proc/meminfo").map_err(|error| failed(error.to_string()))?;
    meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))
        .and_then(|rest| rest.trim().strip_suffix("kB"))
        .and_then(|kib| kib.trim().parse::<u64>().ok())
        .and_then(|kib| kib.checked_mul(1024))
        .ok_or_else(|| failed("/proc/meminfo has no MemAvailable line in kB".into()))
}

/// Not available on this operating system: the caller must supply a memory reading
/// ([`MemoryBudget::observe_with`]).
#[cfg(not(any(windows, target_os = "linux")))]
pub fn free_physical_memory() -> Result<u64, L2dError> {
    Err(L2dError::Runtime {
        detail: "reading the free physical memory is not supported on this operating system".into(),
    })
}

/// Reads a memory size as the analyst types it: a whole number of bytes above zero,
/// optionally followed by `B`, `K`/`KB`/`KiB`, `M`/`MB`/`MiB`, `G`/`GB`/`GiB` or
/// `T`/`TB`/`TiB` in any case. All units are multiples of 1,024, as memory is counted.
pub fn parse_memory_size(text: &str) -> Result<u64, L2dError> {
    let trimmed = text.trim();
    let digits_end = trimmed
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(trimmed.len());
    let (digits, suffix) = trimmed.split_at(digits_end);
    let unit: Option<u64> = match suffix.trim_start().to_ascii_lowercase().as_str() {
        "" | "b" => Some(1),
        "k" | "kb" | "kib" => Some(1 << 10),
        "m" | "mb" | "mib" => Some(1 << 20),
        "g" | "gb" | "gib" => Some(1 << 30),
        "t" | "tb" | "tib" => Some(1 << 40),
        _ => None,
    };
    digits
        .parse::<u64>()
        .ok()
        .zip(unit)
        .and_then(|(count, unit)| count.checked_mul(unit))
        .filter(|bytes| *bytes > 0)
        .ok_or_else(|| L2dError::InvalidInput {
            detail: format!(
                "'{trimmed}' is not a memory size: expected a whole number of bytes above \
                 zero, optionally followed by KB, MB, GB or TB (multiples of 1,024), for \
                 example 512MB or 2GB"
            ),
        })
}
