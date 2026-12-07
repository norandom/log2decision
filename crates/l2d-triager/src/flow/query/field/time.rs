//! Time values: the `earliest`/`latest` time modifiers, as seconds since the epoch.

use crate::field_text::{digits, epoch, parse_iso, parse_number};

/// An absolute `earliest`/`latest` value: epoch seconds, Splunk's
/// `%m/%d/%Y:%H:%M:%S` (read as UTC) or ISO 8601.
pub(in crate::flow::query) fn parse_time_modifier(text: &str) -> Result<f64, String> {
    if text.starts_with(['-', '+']) || text.contains('@') || text.eq_ignore_ascii_case("now") {
        return Err(format!(
            "Relative time {text:?} is not supported: a saved view must replay identically. \
             Give an absolute time as epoch seconds, %m/%d/%Y:%H:%M:%S (UTC) or ISO 8601."
        ));
    }
    if let Some(n) = parse_number(text) {
        return Ok(n);
    }
    let splunk = || {
        let (month, rest) = digits(text, 2)?;
        let (day, rest) = digits(rest.strip_prefix('/')?, 2)?;
        let (year, rest) = digits(rest.strip_prefix('/')?, 4)?;
        let (hour, rest) = digits(rest.strip_prefix(':')?, 2)?;
        let (minute, rest) = digits(rest.strip_prefix(':')?, 2)?;
        let (second, rest) = digits(rest.strip_prefix(':')?, 2)?;
        rest.is_empty()
            .then(|| epoch([year, month, day, hour, minute, second]))
            .flatten()
    };
    splunk().or_else(|| parse_iso(text)).ok_or_else(|| {
        format!(
            "Cannot read time {text:?}. Use epoch seconds, %m/%d/%Y:%H:%M:%S (UTC) or ISO 8601."
        )
    })
}
