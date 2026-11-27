//! Reading a membership file the host registered: its hash, and its
//! lines one by one.

use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use l2d_core::L2dError;
use sha2::{Digest, Sha256};

use super::super::membership::{ABSTAINED, State};
use super::super::wire;
use super::MAX_MEMBERSHIP_LINE;

/// What reading a registered membership holds: the buffer it is read through, a line
/// and the hash of the file.
pub(super) const MEMBERSHIP_READ_BYTES: u64 = 64 * 1024 + 1024;

/// Why the membership file registered as `name` could not be read. A client sees
/// the name it gave, never where the host keeps the file: the path is the host's.
fn membership_unread(name: &str, doing: &str, error: &std::io::Error) -> L2dError {
    L2dError::Refused {
        reason: format!(
            "{doing} the file the host registered as the membership `{name}` failed ({:?}); \
             nothing was committed",
            error.kind()
        ),
    }
}

/// The SHA-256 and the length of the file at `path`, registered as `name`.
pub(super) fn hash_membership(path: &Path, name: &str) -> Result<(String, u64), L2dError> {
    let mut file = File::open(path).map_err(|error| membership_unread(name, "opening", &error))?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0u8; 64 * 1024];
    let mut bytes = 0u64;
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| membership_unread(name, "reading", &error))?;
        if read == 0 {
            return Ok((format!("{:x}", hash.finalize()), bytes));
        }
        bytes += read as u64;
        hash.update(&buffer[..read]);
    }
}

/// Reads the membership file at `path` line by line and gives `each` the line number,
/// the position its record handle names and the code of its state. Returns the
/// SHA-256 and the length of what was read. The caller holds
/// [`MEMBERSHIP_READ_BYTES`].
///
/// The file is JSON lines: a line is one object `{"id": ..., "state": ...}` with the
/// record handle as the records view returns it and one of `in`, `out` and `abstain`,
/// and nothing else, at most [`MAX_MEMBERSHIP_LINE`] bytes. A record the file does not
/// name was not assessed. The tab-separated form of task 1.3 is refused like any line
/// that is no such object.
pub(super) fn read_membership(
    path: &Path,
    name: &str,
    each: &mut dyn FnMut(u64, u64, u8) -> Result<(), L2dError>,
) -> Result<(String, u64), L2dError> {
    let file = File::open(path).map_err(|error| membership_unread(name, "opening", &error))?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut hash = Sha256::new();
    let mut bytes = 0u64;
    let mut line: Vec<u8> = Vec::with_capacity(MAX_MEMBERSHIP_LINE + 2);
    let mut number = 0u64;
    loop {
        line.clear();
        let read = (&mut reader)
            .take(MAX_MEMBERSHIP_LINE as u64 + 1)
            .read_until(b'\n', &mut line)
            .map_err(|error| membership_unread(name, "reading", &error))?;
        if read == 0 {
            return Ok((format!("{:x}", hash.finalize()), bytes));
        }
        number += 1;
        bytes += read as u64;
        hash.update(&line);
        let refused = |what: &str| L2dError::Refused {
            reason: format!(
                "line {number} of the membership `{name}` {what}; a membership file is JSON \
                 lines, one object {{\"id\": a record handle (`r-` and 16 hexadecimal \
                 digits), \"state\": \"in\", \"out\" or \"abstain\"}} per line (the \
                 tab-separated form is not read). Nothing was committed"
            ),
        };
        let Some(text) = line.strip_suffix(b"\n").or_else(|| {
            // The last line may end without a line feed; any other is too long.
            (line.len() <= MAX_MEMBERSHIP_LINE).then_some(&line[..])
        }) else {
            return Err(refused(&format!(
                "is longer than {MAX_MEMBERSHIP_LINE} bytes"
            )));
        };
        let text = text.strip_suffix(b"\r").unwrap_or(text);
        let (position, code) =
            membership_line(text).ok_or_else(|| refused("is no membership line"))?;
        each(number, position, code)?;
    }
}

/// One line of a membership file as it is read: both fields are borrowed from the
/// line, so parsing it allocates nothing, and a field that needs an escape is refused.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct MembershipLine<'a> {
    id: &'a str,
    state: &'a str,
}

/// The position and the code of one line of a membership file; `None` when the line
/// is no such object.
pub(super) fn membership_line(text: &[u8]) -> Option<(u64, u8)> {
    // A struct also reads from a list of its fields: only an object is a line.
    if text.trim_ascii_start().first() != Some(&b'{') {
        return None;
    }
    let line: MembershipLine<'_> = serde_json::from_slice(text).ok()?;
    let code = match line.state {
        "in" => State::In as u8,
        "out" => State::Out as u8,
        "abstain" => ABSTAINED,
        _ => return None,
    };
    Some((wire::record_position(line.id)?, code))
}
