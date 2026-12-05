//! Field values for the SPL subset: built-in fields of a retained original and
//! its scoped occurrence, Splunk-style automatic `key=value` extraction from
//! `_raw`, `rex` captures, Splunk's breaker classes and wildcard matching.
use std::{borrow::Cow, cmp::Ordering, collections::HashMap};

use crate::flow::{Occurrence, Record};

mod text;
mod time;

pub(crate) use text::kv_value;
pub(super) use text::{
    PUNCT_BYTES, Piece, glob_full, like, literal_text, punct, term_in, wildcard,
};
pub(crate) use time::parse_iso;
pub(super) use time::parse_time_modifier;

/// One original as a pipeline stage sees it. `group` is set when a stage
/// evaluates a single scoped occurrence (fields `host` and `_time`).
pub(super) struct Row<'s, 'a> {
    pub record: &'a Record,
    pub group: Option<&'a Occurrence>,
    pub slots: &'s [Option<&'a str>],
}

/// A value during evaluation. `Field` is text read from an event, which SPL
/// treats as a number wherever it parses as one. `Str` is a quoted literal or
/// a computed string and is never converted implicitly.
#[derive(Clone, Debug)]
pub(super) enum Value<'a> {
    Null,
    Bool(bool),
    Num(f64),
    Str(Cow<'a, str>),
    Field(Cow<'a, str>),
}

impl<'a> Value<'a> {
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    pub fn number(&self) -> Option<f64> {
        match self {
            Self::Num(n) => Some(*n),
            Self::Field(s) => parse_number(s),
            _ => None,
        }
    }

    pub fn as_text(&self) -> Option<Cow<'_, str>> {
        match self {
            Self::Str(s) | Self::Field(s) => Some(Cow::Borrowed(s.as_ref())),
            Self::Num(n) => Some(Cow::Owned(format_number(*n))),
            Self::Bool(b) => Some(Cow::Borrowed(if *b { "true" } else { "false" })),
            Self::Null => None,
        }
    }

    pub fn into_text(self) -> Option<Cow<'a, str>> {
        match self {
            Self::Str(s) | Self::Field(s) => Some(s),
            Self::Num(n) => Some(Cow::Owned(format_number(n))),
            Self::Bool(b) => Some(Cow::Borrowed(if b { "true" } else { "false" })),
            Self::Null => None,
        }
    }
}

pub(crate) fn parse_number(text: &str) -> Option<f64> {
    let text = text.trim();
    let first = text.chars().next()?;
    if !(first.is_ascii_digit() || matches!(first, '-' | '+' | '.')) {
        return None;
    }
    text.parse::<f64>().ok().filter(|n| n.is_finite())
}

pub(super) fn format_number(n: f64) -> String {
    if n == 0.0 { "0".into() } else { n.to_string() }
}

/// A field reference resolved when the query is compiled.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum FieldRef {
    Raw,
    Id,
    Host,
    Time,
    Score,
    C,
    Reason,
    Punct,
    Linecount,
    /// A `rex` capture (newest slot first) and, unless hidden by `fields`,
    /// the automatic `key=value` extraction from `_raw`.
    Extracted {
        name: Box<str>,
        slots: Vec<usize>,
        kv: bool,
    },
    /// Removed by `fields`; always null.
    Removed,
}

pub(super) const BUILT_IN: [&str; 9] = [
    "_raw",
    "id",
    "host",
    "_time",
    "score",
    "c",
    "reason",
    "punct",
    "linecount",
];

impl FieldRef {
    fn built_in(name: &str) -> Option<Self> {
        Some(match name {
            "_raw" => Self::Raw,
            "id" => Self::Id,
            "host" => Self::Host,
            "_time" => Self::Time,
            "score" => Self::Score,
            "c" => Self::C,
            "reason" => Self::Reason,
            "punct" => Self::Punct,
            "linecount" => Self::Linecount,
            _ => return None,
        })
    }

    /// Fields that differ between occurrences of one original.
    pub fn occurrence(&self) -> bool {
        matches!(self, Self::Host | Self::Time)
    }

    /// Fields whose text can be borrowed from the event (sources for `rex`).
    pub fn borrowable(&self) -> bool {
        matches!(
            self,
            Self::Raw | Self::Id | Self::C | Self::Reason | Self::Extracted { .. }
        )
    }

    pub fn get<'a>(&self, row: &Row<'_, 'a>) -> Value<'a> {
        let record = row.record;
        match self {
            Self::Score => Value::Num(record.score),
            Self::Time => row
                .group
                .and_then(|g| g.time.as_deref())
                .and_then(parse_iso)
                .map_or(Value::Null, Value::Num),
            Self::Punct => Value::Field(Cow::Owned(punct(&record.text))),
            Self::Linecount => Value::Num((record.text.matches('\n').count() + 1) as f64),
            Self::Removed => Value::Null,
            _ => self
                .text(row)
                .map_or(Value::Null, |s| Value::Field(Cow::Borrowed(s))),
        }
    }

    pub fn text<'a>(&self, row: &Row<'_, 'a>) -> Option<&'a str> {
        let record = row.record;
        match self {
            Self::Raw => Some(&record.text),
            Self::Id => Some(&record.id),
            Self::Reason => Some(&record.reason),
            Self::C => Some(record.recommendation.label()),
            Self::Host => row.group.and_then(|g| g.host.as_deref()),
            Self::Extracted { name, slots, kv } => slots
                .iter()
                .find_map(|&slot| row.slots[slot])
                .or_else(|| kv.then(|| kv_value(&record.text, name)).flatten()),
            _ => None,
        }
    }
}

/// Which fields later stages see. `fields` and `rex` change it while the
/// pipeline is compiled, so evaluation never consults stage history.
#[derive(Default)]
pub(super) struct Fields {
    slots: usize,
    extracted: HashMap<String, (Vec<usize>, bool)>,
    removed: Vec<Vec<Piece>>,
    keep: Vec<Vec<Vec<Piece>>>,
}

impl Fields {
    pub fn slots(&self) -> usize {
        self.slots
    }

    fn visible(&self, name: &str) -> bool {
        !self.removed.iter().any(|p| glob_full(p, name, false))
            && (matches!(name, "_raw" | "_time")
                || self
                    .keep
                    .iter()
                    .all(|list| list.iter().any(|p| glob_full(p, name, false))))
    }

    pub fn resolve(&self, name: &str) -> FieldRef {
        if let Some((slots, kv)) = self.extracted.get(name) {
            return FieldRef::Extracted {
                name: name.into(),
                // Newest capture wins.
                slots: slots.iter().rev().copied().collect(),
                kv: *kv,
            };
        }
        if !self.visible(name) {
            return FieldRef::Removed;
        }
        FieldRef::built_in(name).unwrap_or_else(|| FieldRef::Extracted {
            name: name.into(),
            slots: Vec::new(),
            kv: true,
        })
    }

    pub fn define(&mut self, name: &str) -> Result<usize, String> {
        if BUILT_IN.contains(&name) {
            return Err(format!("rex cannot replace the built-in field {name}."));
        }
        let slot = self.slots;
        self.slots += 1;
        let visible = self.visible(name);
        self.extracted
            .entry(name.to_owned())
            .or_insert_with(|| (Vec::new(), visible))
            .0
            .push(slot);
        Ok(slot)
    }

    pub fn remove(&mut self, patterns: Vec<Vec<Piece>>) {
        self.extracted
            .retain(|name, _| !patterns.iter().any(|p| glob_full(p, name, false)));
        self.removed.extend(patterns);
    }

    pub fn keep(&mut self, patterns: Vec<Vec<Piece>>) {
        self.extracted
            .retain(|name, _| patterns.iter().any(|p| glob_full(p, name, false)));
        self.keep.push(patterns);
    }
}

/// Numeric when both sides are numbers, otherwise byte order of the text.
pub(super) fn compare_values(a: &Value<'_>, b: &Value<'_>) -> Option<Ordering> {
    if a.is_null() || b.is_null() {
        return None;
    }
    if let (Value::Bool(x), Value::Bool(y)) = (a, b) {
        return Some(x.cmp(y));
    }
    if let (Some(x), Some(y)) = (a.number(), b.number()) {
        return x.partial_cmp(&y);
    }
    Some(a.as_text()?.as_ref().cmp(b.as_text()?.as_ref()))
}
