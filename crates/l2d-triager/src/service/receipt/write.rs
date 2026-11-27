//! Writing a receipt: the hashed writer, atomic publication, row lines, the judgments
//! of an issued-batch set and which originals are retained.

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use l2d_core::L2dError;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::super::allocate::{self, Slot};
use super::super::membership::{State, code_in};
use super::super::state::{Judged, Producer, Run, Set};
use super::{EXTENSION, IO_BYTES, MAX_ROW_BYTES, MAX_SETS, io};

/// A writer that hashes what it writes for the receipt's handle and its content.
pub(super) struct Hashed<W: Write> {
    pub(super) out: W,
    pub(super) receipt: Sha256,
    pub(super) bytes: u64,
}

impl<W: Write> Hashed<W> {
    pub(super) fn line(&mut self, line: &[u8], also: &mut [&mut Sha256]) -> Result<(), L2dError> {
        let write = |out: &mut W| -> std::io::Result<()> {
            out.write_all(line)?;
            out.write_all(b"\n")
        };
        write(&mut self.out).map_err(|error| io("writing", &error))?;
        self.receipt.update(line);
        self.receipt.update(b"\n");
        for hash in also {
            hash.update(line);
            hash.update(b"\n");
        }
        self.bytes += line.len() as u64 + 1;
        Ok(())
    }
}

/// A staging file in the receipt directory, removed unless it was published.
struct Staged(PathBuf);

impl Drop for Staged {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

static STAGED: AtomicU64 = AtomicU64::new(0);

/// Writes a receipt with `write` into a staging file of `root` and publishes it
/// under the name the returned handle gives: atomically, never over another file. A
/// receipt of the same handle that exists is the same receipt and is left as it is.
/// Returns the handle and whether the file was published by this call.
pub(crate) fn publish(
    root: &Path,
    write: &mut dyn FnMut(&mut BufWriter<File>) -> Result<String, L2dError>,
) -> Result<(String, bool), L2dError> {
    fs::create_dir_all(root).map_err(|error| io("preparing the directory of", &error))?;
    let staged = Staged(root.join(format!(
        ".saving-{}-{}.tmp",
        std::process::id(),
        STAGED.fetch_add(1, Ordering::Relaxed)
    )));
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&staged.0)
        .map_err(|error| io("staging", &error))?;
    let mut out = BufWriter::with_capacity(IO_BYTES as usize, file);
    let receipt = write(&mut out)?;
    out.flush().map_err(|error| io("writing", &error))?;
    out.get_ref()
        .sync_all()
        .map_err(|error| io("syncing", &error))?;
    drop(out);
    let path = root.join(format!("{receipt}.{EXTENSION}"));
    let published = match fs::hard_link(&staged.0, &path) {
        Ok(()) => true,
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => false,
        Err(error) => return Err(io("publishing", &error)),
    };
    drop(staged);
    Ok((receipt, published))
}

/// Hex of `bytes` into `out` without an allocation.
pub(super) fn hex_into<'a>(bytes: &[u8], out: &'a mut [u8]) -> &'a str {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for (at, byte) in bytes.iter().enumerate() {
        out[2 * at] = HEX[usize::from(byte >> 4)];
        out[2 * at + 1] = HEX[usize::from(byte & 0x0f)];
    }
    std::str::from_utf8(&out[..2 * bytes.len()]).expect("ASCII")
}

/// Writes the row line of one retained original into `line`, without an allocation
/// beyond what `line` holds: at most [`MAX_ROW_BYTES`].
pub(super) fn row_line(
    line: &mut Vec<u8>,
    position: u64,
    native: &[u8; 32],
    occurrences: u64,
    codes: &[u8],
    values: &[u32],
    slot: Option<(usize, &Slot)>,
) -> Result<(), L2dError> {
    line.clear();
    let mut id = [0u8; 18];
    let mut native_text = [0u8; 64];
    let mut codes_text = [0u8; MAX_SETS];
    for (at, code) in codes.iter().enumerate() {
        codes_text[at] = b'0' + code;
    }
    let mut values_text = [0u8; MAX_SETS * 8];
    for (at, bits) in values.iter().enumerate() {
        hex_into(&bits.to_be_bytes(), &mut values_text[at * 8..at * 8 + 8]);
    }
    let failed = |error: std::io::Error| io("writing", &error);
    write!(
        line,
        "{{\"r\":[\"{}\",\"{}\",{},\"{}\",\"{}\",",
        allocate::record_id_into(position, &mut id),
        hex_into(native, &mut native_text),
        occurrences,
        std::str::from_utf8(&codes_text[..codes.len()]).expect("ASCII"),
        std::str::from_utf8(&values_text[..values.len() * 8]).expect("ASCII"),
    )
    .map_err(failed)?;
    match slot {
        Some((index, slot)) => write!(
            line,
            "[{},{},{},{}]]}}",
            index,
            slot.pool,
            slot.rank,
            u8::from(slot.outside_candidate)
        ),
        None => write!(line, "null]}}"),
    }
    .map_err(failed)?;
    if line.len() > MAX_ROW_BYTES {
        return Err(L2dError::Runtime {
            detail: "a row of a receipt is longer than a row line".into(),
        });
    }
    Ok(())
}

/// Where the judgments of an issued-batch set come from when it is saved: its live run,
/// or the judgments a receipt retained when it was reopened.
pub(super) enum JudgedSource<'a> {
    Live {
        run: &'a Arc<Run>,
        upto: usize,
        batches: usize,
    },
    Kept(&'a Arc<Judged>),
}

impl JudgedSource<'_> {
    pub(super) fn of(set: &Set) -> Option<JudgedSource<'_>> {
        match &set.producer {
            Producer::Issued {
                run, upto, batches, ..
            } => Some(JudgedSource::Live {
                run,
                upto: *upto,
                batches: *batches,
            }),
            Producer::Retained {
                judged: Some(judged),
                ..
            } => Some(JudgedSource::Kept(judged)),
            _ => None,
        }
    }

    /// The run as the receipt states it: name, caller-reported model and prompt
    /// revision, the batches covered with their revisions and input digests.
    pub(super) fn run_block(&self) -> Value {
        match self {
            JudgedSource::Kept(judged) => judged.run.clone(),
            JudgedSource::Live { run, upto, batches } => {
                let state = run.state();
                json!({
                    "run": run.handle,
                    "name": run.name,
                    "model": state.model.as_ref().map(|(model, _)| model.clone()),
                    "prompt_revision": state.model.as_ref().map(|(_, prompt)| prompt.clone()),
                    "model_identity": "caller-reported",
                    "excerpts": run.excerpts,
                    "submissions": upto,
                    "batches": state.batches.iter().take(*batches).map(|batch| json!({
                        "batch": batch.handle,
                        "revision": batch.revision,
                        "input_sha256": batch.input_sha256,
                        "records": batch.positions.len(),
                    })).collect::<Vec<_>>(),
                })
            }
        }
    }

    /// What the set says of the record `position`, as JSON text; `None` for a record
    /// the run did not issue.
    pub(super) fn detail(&self, position: u64, value: f32) -> Option<String> {
        match self {
            JudgedSource::Kept(judged) => judged.detail(position).map(str::to_string),
            JudgedSource::Live { run, upto, batches } => {
                let issued = {
                    let state = run.state();
                    state
                        .batches
                        .iter()
                        .take(*batches)
                        .any(|batch| batch.positions.binary_search(&position).is_ok())
                };
                issued.then(|| {
                    super::recommend::issued_detail(run, (*upto, *batches), position, value)
                        .to_string()
                })
            }
        }
    }
}

/// Whether row `at` of the current blocks is retained, by the saved set: a member of
/// a candidate view, or for a final work set an original its allocation was eligible
/// for or slotted.
pub(super) fn retained_at(set: &Set, operand_codes: &[&[u8]], saved: &[u8], at: usize) -> bool {
    match &set.allocation {
        None => code_in(saved, at) == State::In as u8,
        Some(allocation) => {
            if code_in(saved, at) == State::In as u8 {
                return true;
            }
            let state = |index: usize| State::of(code_in(operand_codes[index], at));
            allocation.expr.eval(&state) == State::In
                || allocation
                    .pools
                    .iter()
                    .any(|pool| pool.from.eval(&state) == State::In)
        }
    }
}
