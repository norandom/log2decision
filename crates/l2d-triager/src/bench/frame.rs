//! What a pane shows: the state of its call, pages of record rows, regions, fields,
//! histograms and reductions, and the frame of one view.

use super::start::Kind;
use super::values::Values;

/// What a pane shows before, while and after its call.
#[derive(Debug, Clone)]
pub(super) enum Load<T> {
    Idle,
    /// Cancelled by the analyst: drawn as such, and loaded again like `Idle`.
    Cancelled,
    Loading,
    Ready(T),
    Unavailable(String),
}

impl<T> Load<T> {
    pub(super) fn ready(&self) -> Option<&T> {
        match self {
            Self::Ready(value) => Some(value),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct Row {
    pub(super) id: String,
    pub(super) locator: String,
    pub(super) occurrences: u64,
    /// The record's state in every named set: `+` in, `-` out, `?` not evaluated.
    pub(super) states: Vec<char>,
    /// The pool and slot of a member of a final work set.
    pub(super) allocation: Option<String>,
}

#[derive(Debug, Clone)]
pub(super) struct Page {
    pub(super) rows: Vec<Row>,
    /// The page's index and the cursors that fetch each page so far.
    pub(super) index: usize,
    pub(super) cursors: Vec<Option<String>>,
    pub(super) next: Option<String>,
    pub(super) total: (u64, u64),
}

#[derive(Debug, Clone)]
pub(super) struct RegionRow {
    /// The state of each named set, by index: "in", "out" or "not_evaluated".
    pub(super) states: Vec<(usize, String)>,
    pub(super) originals: u64,
    pub(super) occurrences: u64,
}

#[derive(Debug, Clone)]
pub(super) struct FieldRow {
    pub(super) name: String,
    pub(super) distinct: u64,
    pub(super) exact: bool,
    pub(super) with_value: (u64, u64),
    pub(super) missing: (u64, u64),
}

#[derive(Debug, Clone)]
pub(super) struct Bucket {
    pub(super) start: String,
    pub(super) start_seconds: i64,
    pub(super) originals: u64,
    pub(super) occurrences: u64,
}

#[derive(Debug, Clone)]
pub(super) struct Histogram {
    pub(super) bucket_seconds: i64,
    pub(super) buckets: Vec<Bucket>,
    pub(super) with_time: (u64, u64),
    pub(super) missing: (u64, u64),
    pub(super) invalid: (u64, u64),
    pub(super) timezone: String,
}

/// The reduction a child view states of itself: in and parent in both units.
#[derive(Debug, Clone, Copy)]
pub(super) struct Reduction {
    pub(super) originals: (u64, u64),
    pub(super) occurrences: (u64, u64),
    pub(super) unknown: u64,
}

pub(super) struct Frame {
    pub(super) handle: String,
    pub(super) kind: Kind,
    pub(super) title: String,
    pub(super) parent: Option<usize>,
    pub(super) members: Option<(u64, u64)>,
    pub(super) reduction: Option<Reduction>,
    /// Matching occurrences of a field or time view, apart from its originals.
    pub(super) matching: Option<u64>,
    pub(super) page: Load<Page>,
    pub(super) selected: usize,
    pub(super) regions: Load<(Vec<RegionRow>, Vec<RegionRow>)>,
    pub(super) fields: Load<Vec<FieldRow>>,
    pub(super) histogram: Load<Histogram>,
    /// A values page that ended after the analyst moved on: at most one a view, replaced
    /// by the next, and moved into the menu when Enter on its field shows it.
    pub(super) values: Option<Values>,
    pub(super) draft: String,
    pub(super) syntax: usize,
}

impl Frame {
    pub(super) fn new(handle: String, title: String, parent: Option<usize>) -> Self {
        Self {
            kind: Kind::of(&handle).unwrap_or(Kind::View),
            handle,
            title,
            parent,
            members: None,
            reduction: None,
            matching: None,
            page: Load::Idle,
            selected: 0,
            regions: Load::Idle,
            fields: Load::Idle,
            histogram: Load::Idle,
            values: None,
            draft: String::new(),
            syntax: 0,
        }
    }
}
