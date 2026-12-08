//! Immutable analyst views over a bounded, retained evidence projection.

mod allocate;
mod open;
pub(crate) mod query;
mod view;

// Declared after `open`: rustdoc lists the blocks of `impl Workflow` in declaration
// order, and the methods of `navigate` came after those of `open` when they were one.
mod navigate;

use l2d_core::MemoryBudget;
use l2d_core::selections::{SearchQuery, compile};
use serde::{Deserialize, Serialize};

use allocate::{HashWriter, allocate, dataset_bytes, score_order};
use view::{LocationScope, Membership, summarize};

pub use view::View;

const MAX_VIEWS: usize = 128;
const MAX_HISTORY_BYTES: u64 = 64 * 1024 * 1024;
/// Version 2 (triager task 3.2): audit pools order by the policy's 64-bit audit key.
/// Version 1 used a 32-bit key over "seed/id" and is refused by name.
const RECEIPT_VERSION: u32 = 2;

#[derive(Clone, Debug, Serialize)]
pub struct Dataset {
    pub title: String,
    pub source_revision: String,
    pub provenance: String,
    pub occurrences_known: bool,
    pub c_producer: CProducer,
    pub records: Vec<Record>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Record {
    pub id: String,
    pub text: String,
    pub score: f64,
    pub recommendation: Recommendation,
    pub reason: String,
    pub occurrences: Vec<Occurrence>,
}

/// One group of equivalent locations. A multiplicity never expands into raw rows.
#[derive(Clone, Debug, Serialize)]
pub struct Occurrence {
    pub host: Option<String>,
    pub time: Option<String>,
    pub count: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Recommendation {
    In,
    Out,
    Unknown,
}

/// Selects the retained evidence projection used for C during replay.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CProducer {
    Fixture,
    Unavailable,
    PolicyInvestigateOrReview,
}

impl Recommendation {
    pub fn label(self) -> &'static str {
        match self {
            Self::In => "recommended",
            Self::Out => "passed",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchKind {
    Literal,
    Glob,
    Regex,
    Spl,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Search {
    pub kind: SearchKind,
    pub query: String,
}

impl Search {
    fn matcher(&self, budget: &MemoryBudget) -> Result<SearchMatcher, String> {
        let query = match self.kind {
            SearchKind::Literal => SearchQuery::literal(&self.query),
            SearchKind::Glob => SearchQuery::glob(&self.query),
            SearchKind::Regex => SearchQuery::regex(&self.query),
            SearchKind::Spl => {
                return query::Query::parse(&self.query, budget).map(SearchMatcher::Spl);
            }
        };
        compile(&query, budget)
            .map(SearchMatcher::Text)
            .map_err(|error| error.to_string())
    }
}

enum SearchMatcher {
    Text(regex::Regex),
    Spl(query::Query),
}

impl SearchMatcher {
    fn uses_occurrence(&self) -> bool {
        matches!(self, Self::Spl(query) if query.uses_occurrence())
    }

    fn is_predicate(&self) -> bool {
        match self {
            Self::Text(_) => true,
            Self::Spl(query) => query.is_predicate(),
        }
    }

    /// Members that pass, in pipeline order. Occurrence stages clear the
    /// scoped groups they reject in `scope`.
    fn select(
        &self,
        records: &[Record],
        members: Vec<Member>,
        scope: Option<query::Occurrences<'_>>,
        beside: u64,
        budget: &MemoryBudget,
    ) -> Result<Vec<Member>, String> {
        match self {
            // The caller's scratch covers the input copy and the filtered result.
            Self::Text(regex) => Ok(members
                .into_iter()
                .filter(|m| regex.is_match(&records[m.record].text))
                .collect()),
            Self::Spl(query) => query.select(records, members, scope, beside, budget),
        }
    }

    fn reserved_bytes(&self) -> u64 {
        match self {
            Self::Text(_) => l2d_core::marks::REGEX_HELD_BYTES,
            Self::Spl(query) => query.reserved_bytes(),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Region {
    AOnly,
    Both,
    BOnly,
    Neither,
    Recommended,
    Pass,
    Unknown,
}

impl Region {
    pub const ALL: [Self; 7] = [
        Self::AOnly,
        Self::Both,
        Self::BOnly,
        Self::Neither,
        Self::Recommended,
        Self::Pass,
        Self::Unknown,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::AOnly => "A without B",
            Self::Both => "A and B",
            Self::BOnly => "B without A",
            Self::Neither => "Neither A nor B",
            Self::Recommended => "C recommended",
            Self::Pass => "C passed",
            Self::Unknown => "C unknown",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pool {
    General,
    Unfamiliar,
    Audit,
}

impl Pool {
    pub fn label(self) -> &'static str {
        match self {
            Self::General => "general",
            Self::Unfamiliar => "unfamiliar",
            Self::Audit => "audit",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Budget {
    pub general: usize,
    pub unfamiliar: usize,
    pub audit: usize,
    pub seed: u64,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            general: 2,
            unfamiliar: 1,
            audit: 1,
            seed: 5,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Step {
    Region(Region),
    Host(Option<String>),
    Hour(Option<String>),
    Search(Search),
    Allocate(Budget),
}

impl Step {
    fn title(&self) -> String {
        match self {
            Self::Region(region) => region.label().into(),
            Self::Host(host) => format!("Host · {}", host.as_deref().unwrap_or("missing")),
            Self::Hour(hour) => format!("Hour · {}", hour.as_deref().unwrap_or("missing")),
            Self::Search(search) => format!("{:?} · {}", search.kind, search.query),
            Self::Allocate(_) => "Analyst work set".into(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Counts {
    pub originals: usize,
    pub occurrences: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReceiptCounts {
    pub originals: usize,
    pub occurrences: Option<u64>,
}

impl Counts {
    pub fn for_receipt(self, occurrences_known: bool) -> ReceiptCounts {
        ReceiptCounts {
            originals: self.originals,
            occurrences: occurrences_known.then_some(self.occurrences),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Member {
    pub record: usize,
    pub occurrences: u64,
    pub allocation: Option<Pool>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Branch {
    pub parent: usize,
    pub step: Step,
}

/// Event text stays local. Both evidence and ordered output are verified during replay.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Receipt {
    pub version: u32,
    pub dataset_sha256: String,
    pub c_producer: CProducer,
    pub top_k: usize,
    pub filter: Search,
    pub branches: Vec<Branch>,
    pub active: usize,
    pub counts: ReceiptCounts,
    pub allocated: bool,
    pub result_sha256: String,
}

pub struct Workflow {
    data: Dataset,
    dataset_sha256: String,
    top_k: usize,
    filter: Search,
    membership: Vec<Membership>,
    /// Stable bit positions for occurrence groups; the last offset is the group count.
    group_offsets: Vec<usize>,
    views: Vec<View>,
    active: usize,
    history_bytes: u64,
    memory: MemoryBudget,
}

#[cfg(test)]
mod tests;
