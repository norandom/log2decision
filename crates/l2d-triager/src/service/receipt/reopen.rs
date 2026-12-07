//! Reopening a receipt: the head ([`super::ReopenHeader`]), the rows
//! ([`super::RetainedRows`]) and the sets they retained, read in that order through
//! one [`super::ReceiptReader`].

use std::path::PathBuf;

use super::super::membership::States;
use super::super::ops::{Done, Worker};
use super::super::state::{Judged, Origin, SetKind};
use super::super::tables::Scores;
use super::super::wire::Fault;
use super::{Job, ReceiptHead, ReceiptReader, ReopenHeader};

// --- Reopening -------------------------------------------------------------------------

pub(crate) struct ReopenTask {
    pub receipt: String,
    pub path: PathBuf,
}

/// One set as the header describes it, with what reopening makes of it. Its producer
/// stays in the header until the set is made, when it names the sets of the session.
pub(super) struct Described {
    pub(super) handle: String,
    pub(super) kind: SetKind,
    pub(super) origin: Origin,
    pub(super) parent: Option<usize>,
    pub(super) inputs: Vec<usize>,
    pub(super) values: Option<usize>,
    pub(super) states: Option<States>,
    pub(super) scores: Option<Scores>,
    pub(super) code_block: Vec<u8>,
    pub(super) value_block: Vec<u8>,
    /// For an issued-batch set: its run block and its judged records.
    pub(super) judged: Option<Judged>,
}

/// Reopens the receipt of `task` as a retained snapshot with every set it retained.
pub(crate) fn reopen(worker: &mut Worker<'_>, task: &ReopenTask) -> Result<Done, Fault> {
    let mut job = Job::start(worker, task);
    let mut reader = ReceiptReader::open(&mut job)?;
    let ReceiptHead {
        header,
        sets,
        reports,
    } = ReopenHeader::read(&mut job, &mut reader)?;
    let rows = header.read_rows(&mut job, reader, sets, reports)?;
    rows.into_sets(&mut job, &header)
}
