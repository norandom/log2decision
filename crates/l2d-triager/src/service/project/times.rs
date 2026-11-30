//! Times: civil days, ISO 8601 text, and the timestamp of an occurrence from its text
//! or a field value.

use super::{TIME_INVALID, TIME_MISSING, TimeFormat};
use crate::flow::query::field::parse_iso;

// --- Times ------------------------------------------------------------------------------

fn days_to_civil(days: i64) -> (i64, i64, i64) {
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Seconds since 1970 as ISO 8601 in UTC.
pub(crate) fn iso(seconds: i64) -> String {
    let days = seconds.div_euclid(86_400);
    let within = seconds.rem_euclid(86_400);
    let (year, month, day) = days_to_civil(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        within / 3_600,
        within % 3_600 / 60,
        within % 60
    )
}

/// A timestamp of a request (ISO 8601 with a zone), in whole seconds.
pub(crate) fn parse_instant(text: &str) -> Option<i64> {
    parse_iso(text).map(|seconds| seconds.floor() as i64)
}

fn read_time(token: &str, format: TimeFormat) -> Option<i64> {
    match format {
        TimeFormat::Iso8601 => parse_iso(token).map(|seconds| seconds.floor() as i64),
        TimeFormat::Date => {
            let bytes = token.as_bytes();
            if bytes.len() != 10 {
                return None;
            }
            let mut composed = [0u8; 20];
            composed[..10].copy_from_slice(bytes);
            composed[10..].copy_from_slice(b"T00:00:00Z");
            parse_iso(std::str::from_utf8(&composed).ok()?).map(|seconds| seconds as i64)
        }
    }
}

/// Whether `text` begins like a date: four digits and a '-'.
fn looks_dated(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.len() >= 5 && bytes[..4].iter().all(u8::is_ascii_digit) && bytes[4] == b'-'
}

/// The leading timestamp of a record: its first token, or its first two when a date
/// and a time are written apart, optionally in brackets. Missing when the record does
/// not begin like a date, invalid when it does and does not read.
pub(crate) fn leading_time(text: &str, format: TimeFormat) -> i64 {
    let text = text.strip_prefix('[').unwrap_or(text);
    if !looks_dated(text) {
        return TIME_MISSING;
    }
    let stop = |from: usize| {
        text[from..]
            .find([' ', '\t', ']'])
            .map_or(text.len(), |at| from + at)
    };
    let first = stop(0);
    if let Some(time) = read_time(&text[..first], format) {
        return time;
    }
    if text.as_bytes().get(first) == Some(&b' ') {
        let second = stop(first + 1);
        if let Some(time) = read_time(&text[..second], format) {
            return time;
        }
    }
    TIME_INVALID
}

pub(super) fn value_time(value: Option<&str>, format: TimeFormat) -> i64 {
    match value {
        None => TIME_MISSING,
        Some(value) => read_time(value, format).unwrap_or(TIME_INVALID),
    }
}
