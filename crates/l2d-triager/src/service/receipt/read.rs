//! Reading a receipt a line at a time: its lines, the counts of its preamble, and the
//! recipe a replay runs.

use std::fs::File;
use std::io::{BufRead, BufReader, Read};

use l2d_core::L2dError;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::super::HostConfig;
use super::super::wire::Fault;
use super::{
    FORMAT_VERSION, MAX_HEADER_BYTES, MAX_PREAMBLE_BYTES, PREFIX, damaged, io, receipt_path,
    unknown_receipt,
};

/// The recipe of a receipt: a reader at its first tool call, and how many there are.
/// The preamble is read (at most [`MAX_PREAMBLE_BYTES`]), the header passed over a
/// buffer at a time; a receipt whose recipe is not replayable has no calls and is
/// refused.
pub(crate) fn recipe_of(
    config: &HostConfig,
    receipt: &str,
) -> Result<(BufReader<File>, usize), Fault> {
    let path = receipt_path(config, receipt)?;
    let open = || match File::open(&path) {
        Ok(file) => Ok(file),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Err(unknown_receipt(receipt)),
        Err(error) => Err(Fault::from(io("opening", &error))),
    };
    // Nothing of a receipt is run before every byte of it is checked against its
    // handle: one pass that hashes each line, two line buffers of at most a header.
    {
        let mut reader = BufReader::with_capacity(8 * 1024, open()?);
        let mut hash = Sha256::new();
        let (mut line, mut pending) = (Vec::new(), Vec::new());
        let mut any = false;
        while read_line(&mut reader, &mut line, MAX_HEADER_BYTES, &mut [])? {
            if any {
                hash.update(&pending);
                hash.update(b"\n");
            }
            std::mem::swap(&mut line, &mut pending);
            any = true;
        }
        let trailer: Value = serde_json::from_slice(&pending)
            .map_err(|_| damaged("the trailer is no JSON object"))?;
        let expected = format!("{PREFIX}{}", &format!("{:x}", hash.finalize())[..32]);
        if !any || trailer["end"]["receipt"] != json!(expected) || expected != receipt {
            return Err(damaged("its digests are not those of its content").into());
        }
    }
    let mut reader = BufReader::with_capacity(8 * 1024, open()?);
    let mut line = Vec::with_capacity(MAX_PREAMBLE_BYTES + 2);
    if !read_line(&mut reader, &mut line, MAX_PREAMBLE_BYTES, &mut [])? {
        return Err(damaged("it is empty").into());
    }
    let preamble: Value =
        serde_json::from_slice(&line).map_err(|_| damaged("the preamble is no JSON object"))?;
    if preamble["triager_receipt"] != json!(FORMAT_VERSION) {
        return Err(Fault::refused(
            "this is no triager receipt of a version this server reads",
        ));
    }
    let header_bytes = number(&preamble, "header_bytes", MAX_HEADER_BYTES as u64)?;
    let steps = number(&preamble, "recipe_steps", 64)? as usize;
    // The header, passed over without being kept.
    let skipped = std::io::copy(
        &mut reader.by_ref().take(header_bytes + 1),
        &mut std::io::sink(),
    )
    .map_err(|error| io("reading", &error))?;
    if skipped != header_bytes + 1 {
        return Err(damaged("it ends within its header").into());
    }
    if steps == 0 {
        return Err(Fault::refused(format!(
            "the receipt `{receipt}` has no replayable recipe; its header states why"
        )));
    }
    Ok((reader, steps))
}

/// A row line as a receipt writes it; every string is borrowed from the line.
type RowLine<'a> = (
    &'a str,
    &'a str,
    u64,
    &'a str,
    &'a str,
    Option<(u32, u32, u32, u8)>,
);

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Row<'a> {
    #[serde(borrow)]
    pub(super) r: RowLine<'a>,
}

/// Reads one line of at most `most` bytes into `line`, its line end taken off, and
/// feeds it with its line end to `hashes`. `false` at the end of the file.
pub(super) fn read_line(
    reader: &mut BufReader<File>,
    line: &mut Vec<u8>,
    most: usize,
    hashes: &mut [&mut Sha256],
) -> Result<bool, L2dError> {
    line.clear();
    let read = reader
        .by_ref()
        .take(most as u64 + 1)
        .read_until(b'\n', line)
        .map_err(|error| io("reading", &error))?;
    if read == 0 {
        return Ok(false);
    }
    if line.pop() != Some(b'\n') {
        return Err(damaged(
            "a line is longer than its section allows or the receipt ends early",
        ));
    }
    for hash in hashes {
        hash.update(&line[..]);
        hash.update(b"\n");
    }
    Ok(true)
}

pub(super) fn number(value: &Value, field: &str, most: u64) -> Result<u64, L2dError> {
    value
        .get(field)
        .and_then(Value::as_u64)
        .filter(|number| *number <= most)
        .ok_or_else(|| damaged(&format!("the preamble's `{field}` is missing or too large")))
}
