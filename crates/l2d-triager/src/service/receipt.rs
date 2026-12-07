//! Saved receipts (`triager_save`, and `triager_open` with `receipt`; requirements
//! 3.3, 4.1, 4.2 and 6.3).
//!
//! A receipt retains a candidate view or a final work set so that a second client, in
//! another server process, reopens it without the source: the source identity, the
//! saved set and every set it was made from (their producers, revisions, counts and
//! coverage), and for each retained original its record handle, native identity,
//! occurrences, its state in every one of those sets, the values a set keeps beside
//! a state (scores, Venn routes) and its slot in the work set. A candidate retains
//! the members of the view; a final work set every original eligible for its
//! allocation. A receipt holds no source text and no host path (except, under the
//! private-local profile, the path of a source opened by its path), and states what it
//! contains. Reopening reads the receipt only: no archive is inflated, nothing is
//! scored, encoded or issued, and the reopened sets can be composed, allocated,
//! inspected and saved again.
//!
//! # Format
//!
//! JSON lines, in this order: a preamble (`triager_receipt`, the counts of what
//! follows and the bytes of the header), the header, the recipe (the tool calls that
//! make the saved set again from the source, as `l2d mcp --requests` takes them), the
//! entry names of the retained originals, one line per retained original by record ID
//! ascending, and a trailer with the digests. The receipt's handle is the SHA-256 of
//! every byte before the trailer; `content_sha256` leaves out the preamble and the
//! lineage, so a replay of the recipe on the same input has the content of the receipt
//! it replays.
//!
//! # Atomic publication
//!
//! A receipt is written to a staging file in the receipt directory, synced, and
//! published by a hard link to its final name, which never replaces an existing file:
//! the name is the content's digest, so a receipt that exists is the same receipt. A
//! failure or a crash before the link leaves no receipt under the name; a staging
//! file left by a crash is never read.
//!
//! # Memory
//!
//! Saving holds a block of every retained set, the header, the buffer the file is
//! written through and a bit per archive entry. Reopening holds the header and its
//! parse, the buffer the file is read through, the relation (as an opened source's)
//! and the tables of every set, in memory when the budget admits them and in the work
//! directory otherwise.

use std::path::PathBuf;

use l2d_core::L2dError;

use super::HostConfig;
use super::wire::Fault;

// The children keep their paths `super::<module>::...` of the service's modules:
// these imports make them resolve through this module.
use super::recommend;

mod job;
mod read;
mod reader;
mod reopen;
mod reopen_feed;
mod reopen_header;
mod reopen_rows;
mod reopen_sets;
mod reopened;
mod retains;
mod save;
mod save_blocks;
mod save_publish;
mod write;

use job::Job;
use read::{Row, number, read_line};
use reader::{ReceiptReader, Section};
use reopen::Described;
use reopen_feed::RowFeed;
use reopen_header::{ReceiptHead, ReopenHeader};
use reopen_rows::RetainedRows;
use reopened::{ReopenedInputs, ReopenedSet, rebuild_allocation};
use retains::{describe_set, recipe};
use save_blocks::{JudgedSet, SaveBlocks, SaveCounts};
use write::{Hashed, JudgedSource, retained_at, row_line};

pub(crate) use read::recipe_of;
pub(crate) use reopen::{ReopenTask, reopen};
pub(crate) use retains::lineage;
pub(crate) use save::{SaveTask, save};
pub(crate) use write::publish;

/// The format a receipt states of itself, and its version.
pub(crate) const FORMAT: &str = "triager-receipt";
pub(crate) const FORMAT_VERSION: u64 = 1;
/// The most sets one receipt retains: the saved set and what it was made from.
pub(crate) const MAX_SETS: usize = 16;
/// The most originals one receipt retains.
pub(crate) const MAX_ORIGINALS: u64 = 1_000_000;
/// The most bytes of the header line, of the preamble, of an entry line and of a row
/// line, their line ends not counted.
pub(crate) const MAX_HEADER_BYTES: usize = 128 * 1024;
const MAX_PREAMBLE_BYTES: usize = 1024;
const MAX_ENTRY_LINE_BYTES: usize = 2048;
const MAX_ROW_BYTES: usize = 512;
/// The most judged records a receipt retains of one issued-batch set (the most a run
/// issues: 64 batches of 100), and the most bytes of one judged line.
pub(crate) const MAX_JUDGED: u64 = 64 * 100;
const MAX_JUDGED_LINE_BYTES: usize = 8 * 1024;
/// A recipe step is a request line `l2d mcp --requests` takes.
const MAX_STEP_BYTES: usize = super::wire::MAX_REQUEST_BYTES;
/// The most recipe bytes a reopen result lists; a longer recipe is replayed with
/// `l2d mcp --replay`.
const RECIPE_SHOWN_BYTES: usize = 8 * 1024;
/// The buffer a receipt is written and read through.
const IO_BYTES: u64 = 64 * 1024;
/// What a parsed JSON value takes at most for each byte of its text.
const PARSE_FACTOR: u64 = 16;
/// The prefix of a receipt handle and the extension of its file.
const PREFIX: &str = "rcpt-";
const EXTENSION: &str = "receipt";

/// What a receipt contains and what it leaves out, as it states of itself.
const CONTAINS: [&str; 10] = [
    "model judgments of issued batches: outcome, reason, caller-reported model and prompt \
     revision, batch revisions and input digests, the submissions covered",
    "record handles and their first locators",
    "native identities (SHA-256 of the source path and the text, as the policy keys them)",
    "archive entry names of the retained originals",
    "occurrence counts",
    "membership states of the saved set and every set it was made from",
    "values kept beside a state: scores, Venn route codes, distances",
    "allocation slots, pool counts and deferral counts",
    "producer, expression and budget descriptions, revisions and counts",
    "the recipe of tool calls that makes the saved set again",
];
const EXCLUDES: [&str; 4] = [
    "source text and excerpts",
    "host paths (except the path of a source opened by path under private-local)",
    "the prompt text of model judgments (its caller-reported revision is kept)",
    "timings and other cost figures",
];

/// Whether `text` is a receipt handle: the prefix and 32 lower-case hex digits.
pub(crate) fn is_receipt(text: &str) -> bool {
    text.strip_prefix(PREFIX).is_some_and(|digits| {
        digits.len() == 32
            && digits
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    })
}

/// The file of the receipt `receipt` in the receipt directory of `config`.
pub(crate) fn receipt_path(config: &HostConfig, receipt: &str) -> Result<PathBuf, Fault> {
    let root = config.receipts.as_ref().ok_or_else(|| {
        Fault::new(
            "receipts_not_configured",
            "the host configured no receipt directory; receipts are neither saved nor reopened",
        )
    })?;
    if !is_receipt(receipt) {
        return Err(Fault::invalid(
            "a receipt handle is `rcpt-` and 32 lower-case hexadecimal digits, as \
             `triager_save` returned it",
        ));
    }
    Ok(root.join(format!("{receipt}.{EXTENSION}")))
}

/// The refusal for a receipt the directory does not hold.
fn unknown_receipt(receipt: &str) -> Fault {
    Fault::new(
        "unknown_receipt",
        format!("the receipt directory holds no receipt `{receipt}`"),
    )
}

fn damaged(what: &str) -> L2dError {
    L2dError::Refused {
        reason: format!("the receipt is damaged: {what}; nothing was reopened"),
    }
}

fn io(doing: &str, error: &std::io::Error) -> L2dError {
    // A message never names where the host keeps its receipts.
    L2dError::Runtime {
        detail: format!("{doing} a receipt failed ({:?})", error.kind()),
    }
}

#[cfg(test)]
mod tests;
