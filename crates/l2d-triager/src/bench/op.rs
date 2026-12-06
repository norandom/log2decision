//! The calls the workbench makes and the one pending, the modes, focus and dividers of
//! its panes, its trace, and the work counters it reads.

use std::io::{self, Write};
use std::time::Instant;

use serde_json::{Value, json};

use super::draw;
use super::frame::Load;

/// The syntaxes of a search: the filter producer's.
pub(super) const SYNTAXES: [&str; 3] = ["glob", "literal", "regex"];

#[derive(Debug, Clone)]
pub(super) enum Op {
    Overview {
        frame: usize,
    },
    Records {
        frame: usize,
        index: usize,
        cursor: Option<String>,
        select_last: bool,
    },
    Regions {
        frame: usize,
    },
    Fields {
        frame: usize,
    },
    Histogram {
        frame: usize,
    },
    Values {
        frame: usize,
        field: String,
    },
    Evidence {
        frame: usize,
        record: String,
        excerpt: bool,
    },
    Select {
        from: usize,
        title: String,
        syntax: &'static str,
        query: String,
    },
    Child {
        from: usize,
        title: String,
        tool: &'static str,
        args: Value,
        key: &'static str,
    },
    Save {
        frame: usize,
    },
}

impl Op {
    /// What the status line names while the op runs.
    pub(super) fn label(&self) -> String {
        match self {
            Op::Overview { .. } => "work counters".into(),
            Op::Records { .. } => "records page".into(),
            Op::Regions { .. } => "regions".into(),
            Op::Fields { .. } => "fields".into(),
            Op::Histogram { .. } => "histogram".into(),
            Op::Values { field, .. } => format!("values of {}", draw::safe(field)),
            Op::Evidence { excerpt: true, .. } => "excerpt (a read of the source)".into(),
            Op::Evidence { .. } => "evidence".into(),
            Op::Select { query, .. } => format!("search {}", draw::excerpt(query, 40)),
            Op::Child { title, .. } => draw::excerpt(title, 48),
            Op::Save { .. } => "saving a receipt".into(),
        }
    }
}

pub(super) struct Pending {
    pub(super) op: Op,
    pub(super) job: String,
    pub(super) started: Instant,
    pub(super) cancel: bool,
}

#[derive(Debug, Clone)]
pub(super) enum Action {
    Op(Op),
    Go(usize),
}

#[derive(Debug, Clone)]
pub(super) struct Item {
    pub(super) label: String,
    pub(super) action: Action,
}

pub(super) enum Mode {
    Browse,
    Search,
    Menu {
        title: String,
        items: Vec<Item>,
        selected: usize,
    },
    Evidence {
        record: String,
        data: Load<Value>,
        excerpt: Load<Value>,
        scroll: u16,
    },
    Allocate(String),
    Help(u16),
}

impl Mode {
    /// Whether the mode is an input the analyst types into: a search or a budget.
    pub(super) fn is_input(&self) -> bool {
        matches!(self, Self::Search | Self::Allocate(_))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Focus {
    Results,
    Regions,
    Fields,
}

#[derive(Clone, Copy)]
pub(super) enum Divider {
    Fields,
    Search,
}

/// JSON lines of what the workbench did and how long it took.
pub(super) struct Trace {
    pub(super) out: io::BufWriter<std::fs::File>,
    pub(super) started: Instant,
}

impl Trace {
    pub(super) fn event(&mut self, mut event: Value) -> io::Result<()> {
        event["t_ms"] = json!(self.started.elapsed().as_secs_f64() * 1e3);
        writeln!(self.out, "{event}")?;
        self.out.flush()
    }
}

/// The work counters the service reports in an overview.
pub(super) const WORK: [&str; 6] = [
    "archive_scans",
    "bytes_unpacked",
    "rows_scored",
    "rows_encoded",
    "genai_rows_submitted",
    "evidence_bytes_disclosed",
];
