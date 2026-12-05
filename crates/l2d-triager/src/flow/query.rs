//! A Splunk SPL subset over retained originals. A query is a `search`
//! expression followed by `|` stages that filter (`search`, `where`, `regex`),
//! extract (`rex`, `fields`) or order and truncate (`sort`, `head`, `tail`,
//! `dedup`). Commands that turn events into tables (`stats`, `eval`, `table`,
//! `timechart`, ...) do not apply to a view of originals and are refused.
//!
//! Rows are originals. Fields `host` and `_time` belong to occurrences: a
//! filter that reads them keeps only the matching occurrences of each original,
//! and ordering commands refuse them. The query is compiled once per drill and
//! every allocation made while it runs is checked against the memory budget.
mod args;
mod compile;
mod eval;
pub(crate) mod field;
mod pipeline;
mod search;

use std::{borrow::Cow, cmp::Ordering, net::IpAddr};

use l2d_core::{
    MemoryBudget,
    marks::REGEX_HELD_BYTES,
    selections::{SearchQuery, compile},
};
use regex::Regex;

use super::Member;
use field::{FieldRef, Fields, Row, Value};

use args::{Arg, args, boolean, count, options, row_field, stages};

const MAX_BYTES: usize = 8192;
const MAX_STAGES: usize = 32;
const MAX_REGEXES: usize = 16;
const DEFAULT_COUNT: usize = 10;
const DEFAULT_SORT_LIMIT: usize = 10_000;
// Tokens, expression trees, wildcard pieces and option text of one query.
const PARSER_BYTES: u64 = 256 * 1024;
const SUPPORTED: &str = "search, where, regex, rex, head, tail, sort, dedup and fields";

pub(super) struct Query {
    stages: Vec<Stage>,
    slots: usize,
    uses_occurrence: bool,
    predicate: bool,
    reserved_bytes: u64,
}

/// Where occurrence-level stages read and clear the scoped groups of each
/// original: bit `offsets[record] + i` stands for `records[record].occurrences[i]`.
pub(super) struct Occurrences<'m> {
    pub mask: &'m mut [u64],
    pub offsets: &'m [usize],
}

impl Occurrences<'_> {
    fn bits(&self, record: usize) -> std::ops::Range<usize> {
        self.offsets[record]..self.offsets[record + 1]
    }
    fn get(&self, bit: usize) -> bool {
        self.mask[bit / 64] & (1 << (bit % 64)) != 0
    }
    fn clear(&mut self, bit: usize) {
        self.mask[bit / 64] &= !(1 << (bit % 64));
    }
    fn drop_record(&mut self, record: usize) {
        for bit in self.bits(record) {
            self.clear(bit);
        }
    }
}

fn drop_rows(scope: &mut Option<Occurrences<'_>>, dropped: &[(usize, Member)]) {
    if let Some(scope) = scope {
        for (_, m) in dropped {
            scope.drop_record(m.record);
        }
    }
}

enum Filter {
    Search(search::Expr),
    Where(eval::Node),
    Regex {
        field: FieldRef,
        regex: Regex,
        negate: bool,
    },
}

impl Filter {
    fn keep(&self, row: &Row<'_, '_>) -> bool {
        match self {
            Self::Search(expr) => expr.matches(row),
            Self::Where(node) => matches!(node.eval(row), Value::Bool(true)),
            Self::Regex {
                field,
                regex,
                negate,
            } => {
                let value = field.get(row);
                let matched = value.as_text().is_some_and(|t| regex.is_match(&t));
                matched != *negate
            }
        }
    }

    fn uses_occurrence(&self) -> bool {
        match self {
            Self::Search(expr) => expr.uses_occurrence(),
            Self::Where(node) => node.uses_occurrence(),
            Self::Regex { field, .. } => field.occurrence(),
        }
    }

    /// Transient bytes while one row is tested. A search or regex owns at most
    /// a formatted number and a `punct` value at a time.
    fn scratch(&self, text_bytes: u64) -> u64 {
        match self {
            Self::Where(node) => node.scratch(text_bytes),
            _ => 2 * (eval::NUMBER_TEXT + field::PUNCT_BYTES) + 256,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum SortMode {
    Auto,
    Str,
    Num,
    Ip,
}

struct SortKey {
    field: FieldRef,
    mode: SortMode,
    descending: bool,
}

enum Ordered<'v> {
    Num(f64),
    Text(Cow<'v, str>),
    Ip(u8, u128),
}

impl SortKey {
    fn key<'v>(&self, value: &'v Value<'_>) -> Option<Ordered<'v>> {
        match self.mode {
            SortMode::Num => value.number().map(Ordered::Num),
            SortMode::Str => value.as_text().map(Ordered::Text),
            SortMode::Ip => value
                .as_text()?
                .trim()
                .parse::<IpAddr>()
                .ok()
                .map(|ip| match ip {
                    IpAddr::V4(v4) => Ordered::Ip(4, u128::from(u32::from(v4))),
                    IpAddr::V6(v6) => Ordered::Ip(6, u128::from(v6)),
                }),
            // Like Splunk's auto mode: numbers, then IP addresses, then text.
            SortMode::Auto => value.number().map(Ordered::Num).or_else(|| {
                let text = value.as_text()?;
                match text.trim().parse::<IpAddr>() {
                    Ok(IpAddr::V4(v4)) => Some(Ordered::Ip(4, u128::from(u32::from(v4)))),
                    Ok(IpAddr::V6(v6)) => Some(Ordered::Ip(6, u128::from(v6))),
                    Err(_) => Some(Ordered::Text(text)),
                }
            }),
        }
    }

    /// Missing values sort last in either direction; ties keep input order.
    fn compare(&self, a: &Value<'_>, b: &Value<'_>) -> Ordering {
        let order = match (self.key(a), self.key(b)) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Greater,
            (Some(_), None) => return Ordering::Less,
            (Some(x), Some(y)) => match (x, y) {
                (Ordered::Num(x), Ordered::Num(y)) => x.total_cmp(&y),
                (Ordered::Num(_), _) => Ordering::Less,
                (_, Ordered::Num(_)) => Ordering::Greater,
                (Ordered::Ip(f, x), Ordered::Ip(g, y)) => (f, x).cmp(&(g, y)),
                (Ordered::Ip(..), _) => Ordering::Less,
                (_, Ordered::Ip(..)) => Ordering::Greater,
                (Ordered::Text(x), Ordered::Text(y)) => x.as_bytes().cmp(y.as_bytes()),
            },
        };
        if self.descending {
            order.reverse()
        } else {
            order
        }
    }
}

struct Sort {
    keys: Vec<SortKey>,
    /// Zero keeps every row.
    limit: usize,
}

struct Dedup {
    count: usize,
    fields: Vec<FieldRef>,
    keepempty: bool,
    consecutive: bool,
    sortby: Option<Sort>,
}

struct Rex {
    field: FieldRef,
    regex: Regex,
    slots: Vec<(usize, usize)>,
}

enum Head {
    Count(usize),
    While {
        node: eval::Node,
        keeplast: bool,
        null: bool,
    },
}

enum Stage {
    Filter(Filter),
    Rex(Rex),
    Head(Head),
    Tail(usize),
    Sort(Sort),
    Dedup(Dedup),
}

/// Compile-time state shared by the stage parsers.
struct Compiler<'b> {
    budget: &'b MemoryBudget,
    fields: Fields,
    reserved_bytes: u64,
    regexes: usize,
}

impl Compiler<'_> {
    fn regex(&mut self, pattern: &str) -> Result<Regex, String> {
        self.regexes += 1;
        if self.regexes > MAX_REGEXES {
            return Err(format!(
                "A query is limited to {MAX_REGEXES} regular expressions."
            ));
        }
        self.reserved_bytes += REGEX_HELD_BYTES;
        self.budget
            .require_whole(self.reserved_bytes, "compiling search regular expressions")
            .map_err(|e| e.to_string())?;
        let query = SearchQuery::Regex {
            pattern: pattern.to_owned(),
            insensitive: false,
        };
        compile(&query, self.budget).map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests;
