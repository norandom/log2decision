//! Field values read from the text of a record: automatic `key=value` extraction,
//! numbers and ISO 8601 timestamps as epoch seconds. The workbench's search language
//! (`flow`) and the service's projections (`service::project`) read fields alike.

/// Splunk-style automatic extraction (`KV_MODE = auto`): the first `key=value`
/// in `_raw` whose key is not part of a longer key. A value is a quoted string
/// or runs to whitespace, `,`, `;`, `&` or `"`.
pub(crate) fn kv_value<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    if key.is_empty() {
        return None;
    }
    let key_char = |c: char| c.is_alphanumeric() || matches!(c, '_' | '.' | '-');
    let mut from = 0;
    while let Some(found) = text[from..].find(key) {
        let start = from + found;
        let end = start + key.len();
        from = start + text[start..].chars().next().map_or(1, char::len_utf8);
        if text[..start].chars().next_back().is_some_and(key_char) {
            continue;
        }
        let Some(rest) = text[end..].strip_prefix('=') else {
            continue;
        };
        let value = match rest.strip_prefix('"') {
            Some(quoted) => quoted.find('"').map(|i| &quoted[..i]),
            None => {
                let stop = rest
                    .find(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '&' | '"'))
                    .unwrap_or(rest.len());
                Some(&rest[..stop])
            }
        };
        if let Some(value) = value.filter(|v| !v.is_empty()) {
            return Some(value);
        }
    }
    None
}

pub(crate) fn parse_number(text: &str) -> Option<f64> {
    let text = text.trim();
    let first = text.chars().next()?;
    if !(first.is_ascii_digit() || matches!(first, '-' | '+' | '.')) {
        return None;
    }
    text.parse::<f64>().ok().filter(|n| n.is_finite())
}

fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

pub(crate) fn epoch(parts: [i64; 6]) -> Option<f64> {
    let [year, month, day, hour, minute, second] = parts;
    let days_in_month = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 => 29,
        2 => 28,
        _ => return None,
    };
    if !(1..=days_in_month).contains(&day) || hour > 23 || minute > 59 || second > 60 {
        return None;
    }
    Some((days_from_civil(year, month, day) * 86_400 + hour * 3600 + minute * 60 + second) as f64)
}

pub(crate) fn digits(text: &str, len: usize) -> Option<(i64, &str)> {
    let head = text.get(..len)?;
    if !head.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((head.parse().ok()?, &text[len..]))
}

/// `YYYY-MM-DDTHH:MM[:SS[.fff]]` followed by `Z` or `±HH:MM`, as epoch seconds.
pub(crate) fn parse_iso(text: &str) -> Option<f64> {
    let (year, rest) = digits(text, 4)?;
    let (month, rest) = digits(rest.strip_prefix('-')?, 2)?;
    let (day, rest) = digits(rest.strip_prefix('-')?, 2)?;
    let rest = rest.strip_prefix(['T', ' '])?;
    let (hour, rest) = digits(rest, 2)?;
    let (minute, mut rest) = digits(rest.strip_prefix(':')?, 2)?;
    let mut second = 0;
    let mut fraction = 0.0;
    if let Some(after) = rest.strip_prefix(':') {
        let (s, after) = digits(after, 2)?;
        second = s;
        rest = after;
        if let Some(after) = rest.strip_prefix('.') {
            let len = after.bytes().take_while(u8::is_ascii_digit).count();
            if len == 0 {
                return None;
            }
            fraction = format!("0.{}", &after[..len]).parse().ok()?;
            rest = &after[len..];
        }
    }
    let offset = if rest == "Z" {
        0
    } else {
        let sign = match rest.as_bytes().first()? {
            b'+' => 1,
            b'-' => -1,
            _ => return None,
        };
        let (h, after) = digits(&rest[1..], 2)?;
        let (m, after) = digits(after.strip_prefix(':')?, 2)?;
        if !after.is_empty() || h > 23 || m > 59 {
            return None;
        }
        sign * (h * 3600 + m * 60)
    };
    Some(epoch([year, month, day, hour, minute, second])? - offset as f64 + fraction)
}
