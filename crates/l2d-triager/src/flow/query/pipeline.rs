//! A compiled query: parsing it within the memory budget, what it uses and reserves,
//! and selecting the members of a view through its stages.

use std::{borrow::Cow, cmp::Ordering, collections::HashMap, mem::size_of};

use l2d_core::MemoryBudget;

use super::super::{Member, Record};
use super::field::{Fields, Row, Value};
use super::{
    Compiler, Filter, Head, MAX_BYTES, Occurrences, PARSER_BYTES, Query, SUPPORTED, Sort, Stage,
    drop_rows, stages,
};
use super::{eval, field};

impl Query {
    pub(in crate::flow) fn parse(source: &str, budget: &MemoryBudget) -> Result<Self, String> {
        if source.len() > MAX_BYTES {
            return Err(format!("A query is limited to {MAX_BYTES} bytes."));
        }
        budget
            .require_whole(PARSER_BYTES, "parsing search")
            .map_err(|e| e.to_string())?;
        let texts = stages(source)?;
        let mut compiler = Compiler {
            budget,
            fields: Fields::default(),
            reserved_bytes: PARSER_BYTES,
            regexes: 0,
        };
        let mut stages = Vec::with_capacity(texts.len());
        for (index, text) in texts.iter().enumerate() {
            let text = text.trim();
            let (command, rest) = match text.split_once(char::is_whitespace) {
                Some((c, r)) => (c, r),
                None => (text, ""),
            };
            let lower = command.to_ascii_lowercase();
            if index == 0 {
                if text.is_empty() && texts.len() > 1 {
                    return Err(
                        "A query starts with search terms. A leading | starts a generating command, which is not supported."
                            .into(),
                    );
                }
                let expression = if lower == "search" { rest } else { text };
                stages.push(compiler.search(expression)?);
                continue;
            }
            if text.is_empty() {
                return Err("Empty pipeline stage between | characters.".into());
            }
            let stage = match lower.as_str() {
                "search" => compiler.search(rest)?,
                "where" => {
                    let node = eval::parse(rest, &mut compiler)?;
                    Stage::Filter(Filter::Where(node))
                }
                "regex" => compiler.regex_stage(rest)?,
                "rex" => compiler.rex(rest)?,
                "head" => compiler.head(rest)?,
                "tail" => compiler.tail(rest)?,
                "sort" => Stage::Sort(compiler.sort(rest)?),
                "dedup" => compiler.dedup(rest)?,
                "fields" => {
                    compiler.fields_stage(rest)?;
                    continue;
                }
                "stats" | "eval" | "table" | "timechart" | "chart" | "top" | "rare"
                | "eventstats" | "streamstats" | "transaction" | "rename" | "lookup" | "join"
                | "append" | "bin" | "bucket" | "spath" | "makemv" | "mvexpand" | "convert"
                | "fillnull" | "addinfo" | "outputlookup" | "inputlookup" | "tstats" => {
                    return Err(format!(
                        "{lower} builds tables or new fields, which a view of originals cannot hold. Supported commands: {SUPPORTED}."
                    ));
                }
                _ => {
                    return Err(format!(
                        "Unknown command {command:?}. Supported commands: {SUPPORTED}."
                    ));
                }
            };
            stages.push(stage);
        }
        let uses_occurrence = stages
            .iter()
            .any(|s| matches!(s, Stage::Filter(f) if f.uses_occurrence()));
        let predicate = stages
            .iter()
            .all(|s| matches!(s, Stage::Filter(_) | Stage::Rex(_)));
        Ok(Self {
            stages,
            slots: compiler.fields.slots(),
            uses_occurrence,
            predicate,
            reserved_bytes: compiler.reserved_bytes,
        })
    }

    /// Whether a stage reads `host` or `_time`, so the query narrows occurrences.
    pub(in crate::flow) fn uses_occurrence(&self) -> bool {
        self.uses_occurrence
    }

    /// Whether the query only selects originals, without ordering or truncating.
    pub(in crate::flow) fn is_predicate(&self) -> bool {
        self.predicate
    }

    pub(in crate::flow) fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }

    /// Transient memory of one run over `rows` originals whose text fields
    /// (`_raw`, `id`, `reason`) are at most `text_bytes`. It covers the working
    /// rows, the dropped-row list, capture slots, the result vector, the largest
    /// sort or dedup, and the largest per-row evaluation. Saturates.
    pub(super) fn run_bytes(&self, rows: u64, text_bytes: u64) -> u64 {
        let value = size_of::<Value<'_>>() as u64;
        let row = size_of::<(usize, Member)>() as u64;
        // An owned key: a formatted number or a punct value.
        let owned = eval::NUMBER_TEXT.max(field::PUNCT_BYTES);
        let base =
            2 * row + size_of::<Member>() as u64 + (self.slots * size_of::<Option<&str>>()) as u64;
        // Keys with their owned text, an index order, merge-sort scratch and
        // a reordered copy of the rows.
        let sort = |keys: usize| keys as u64 * (value + owned) + 16 + row;
        let mut extra = 0;
        let mut scratch = 0;
        for stage in &self.stages {
            let stage_extra = match stage {
                Stage::Sort(s) => sort(s.keys.len()),
                Stage::Dedup(dedup) => {
                    // Key vector and owned text, and a hash slot during a resize.
                    let keys = dedup.fields.len() as u64 * (value + owned) + 128;
                    keys.max(dedup.sortby.as_ref().map_or(0, |s| sort(s.keys.len())))
                }
                Stage::Filter(filter) => {
                    scratch = scratch.max(filter.scratch(text_bytes));
                    0
                }
                Stage::Head(Head::While { node, .. }) => {
                    scratch = scratch.max(node.scratch(text_bytes));
                    0
                }
                _ => 0,
            };
            extra = extra.max(stage_extra);
        }
        rows.saturating_mul(base + extra)
            .saturating_add(scratch)
            .saturating_add(64 * 1024)
    }

    /// Run the pipeline over `members` in their current order. Occurrence
    /// filters clear the bits of non-matching groups. Dropped rows have all
    /// their bits cleared. `beside` is what the caller has live at the same
    /// time beyond held memory (its scratch, the compiled query, a mask and
    /// the `members` vector); the run is admitted together with it.
    pub(in crate::flow) fn select<'a>(
        &'a self,
        records: &'a [Record],
        members: Vec<Member>,
        mut scope: Option<Occurrences<'_>>,
        beside: u64,
        budget: &MemoryBudget,
    ) -> Result<Vec<Member>, String> {
        if self.uses_occurrence && scope.is_none() {
            return Err(
                "This search reads host or _time, which needs occurrence locations.".into(),
            );
        }
        let text_bytes = members
            .iter()
            .map(|m| {
                let r = &records[m.record];
                let host = r
                    .occurrences
                    .iter()
                    .filter_map(|g| g.host.as_deref())
                    .map(str::len)
                    .max()
                    .unwrap_or(0);
                r.text.len().max(r.id.len()).max(r.reason.len()).max(host)
            })
            .max()
            .unwrap_or(0) as u64;
        budget
            .require_whole(
                beside.saturating_add(self.run_bytes(members.len() as u64, text_bytes)),
                "running the search pipeline",
            )
            .map_err(|e| e.to_string())?;
        let width = self.slots;
        let mut slots: Vec<Option<&'a str>> = vec![None; members.len() * width];
        let mut rows: Vec<(usize, Member)> = members.into_iter().enumerate().collect();
        for stage in &self.stages {
            match stage {
                Stage::Filter(filter) if filter.uses_occurrence() => {
                    let scope = scope.as_mut().expect("checked above");
                    rows.retain(|&(id, m)| {
                        let record = &records[m.record];
                        let mut any = false;
                        for (bit, group) in scope.bits(m.record).zip(&record.occurrences) {
                            if !scope.get(bit) {
                                continue;
                            }
                            let row = Row {
                                record,
                                group: Some(group),
                                slots: &slots[id * width..(id + 1) * width],
                            };
                            if filter.keep(&row) {
                                any = true;
                            } else {
                                scope.clear(bit);
                            }
                        }
                        any
                    });
                }
                Stage::Filter(filter) => {
                    let mut dropped = Vec::new();
                    rows.retain(|&(id, m)| {
                        let row = Row {
                            record: &records[m.record],
                            group: None,
                            slots: &slots[id * width..(id + 1) * width],
                        };
                        let keep = filter.keep(&row);
                        if !keep && scope.is_some() {
                            dropped.push((id, m));
                        }
                        keep
                    });
                    drop_rows(&mut scope, &dropped);
                }
                Stage::Rex(rex) => {
                    let mut locations = rex.regex.capture_locations();
                    for &(id, m) in &rows {
                        let record = &records[m.record];
                        let base = id * width;
                        let source = rex.field.text(&Row {
                            record,
                            group: None,
                            slots: &slots[base..base + width],
                        });
                        let Some(text) = source else { continue };
                        if rex.regex.captures_read(&mut locations, text).is_none() {
                            continue;
                        }
                        for &(group, slot) in &rex.slots {
                            if let Some((start, end)) = locations.get(group) {
                                slots[base + slot] = Some(&text[start..end]);
                            }
                        }
                    }
                }
                Stage::Head(head) => {
                    let keep = match head {
                        Head::Count(n) => (*n).min(rows.len()),
                        Head::While {
                            node,
                            keeplast,
                            null,
                        } => rows
                            .iter()
                            .position(|&(id, m)| {
                                let row = Row {
                                    record: &records[m.record],
                                    group: None,
                                    slots: &slots[id * width..(id + 1) * width],
                                };
                                match node.eval(&row) {
                                    Value::Bool(b) => !b,
                                    Value::Null => !null,
                                    _ => true,
                                }
                            })
                            .map_or(rows.len(), |i| if *keeplast { i + 1 } else { i }),
                    };
                    drop_rows(&mut scope, &rows[keep..]);
                    rows.truncate(keep);
                }
                Stage::Tail(n) => {
                    let skip = rows.len().saturating_sub(*n);
                    drop_rows(&mut scope, &rows[..skip]);
                    rows.drain(..skip);
                    rows.reverse();
                }
                Stage::Sort(sort) => {
                    sort_rows(sort, &mut rows, records, &slots, width, &mut scope);
                }
                Stage::Dedup(dedup) => {
                    let mut seen: HashMap<Vec<Cow<'a, str>>, usize> = HashMap::new();
                    let mut previous: Option<Vec<Cow<'a, str>>> = None;
                    let mut run = 0;
                    let mut dropped = Vec::new();
                    rows.retain(|&(id, m)| {
                        let row = Row {
                            record: &records[m.record],
                            group: None,
                            slots: &slots[id * width..(id + 1) * width],
                        };
                        let key: Option<Vec<Cow<'a, str>>> = dedup
                            .fields
                            .iter()
                            .map(|f| f.get(&row).into_text())
                            .collect();
                        let keep = match key {
                            None => dedup.keepempty,
                            Some(key) if dedup.consecutive => {
                                if previous.as_ref() == Some(&key) {
                                    run += 1;
                                } else {
                                    run = 1;
                                    previous = Some(key);
                                }
                                run <= dedup.count
                            }
                            Some(key) => {
                                let seen = seen.entry(key).or_insert(0);
                                *seen += 1;
                                *seen <= dedup.count
                            }
                        };
                        if !keep {
                            dropped.push((id, m));
                        }
                        keep
                    });
                    drop(seen);
                    drop_rows(&mut scope, &dropped);
                    if let Some(sort) = &dedup.sortby {
                        sort_rows(sort, &mut rows, records, &slots, width, &mut scope);
                    }
                }
            }
        }
        Ok(rows.into_iter().map(|(_, m)| m).collect())
    }
}

fn sort_rows<'a>(
    sort: &Sort,
    rows: &mut Vec<(usize, Member)>,
    records: &'a [Record],
    slots: &[Option<&'a str>],
    width: usize,
    scope: &mut Option<Occurrences<'_>>,
) {
    let fields = sort.keys.len();
    let mut keys: Vec<Value<'a>> = Vec::with_capacity(rows.len() * fields);
    for &(id, m) in rows.iter() {
        let row = Row {
            record: &records[m.record],
            group: None,
            slots: &slots[id * width..(id + 1) * width],
        };
        keys.extend(sort.keys.iter().map(|k| k.field.get(&row)));
    }
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by(|&a, &b| {
        sort.keys
            .iter()
            .enumerate()
            .map(|(k, key)| key.compare(&keys[a * fields + k], &keys[b * fields + k]))
            .find(|o| o.is_ne())
            .unwrap_or(Ordering::Equal)
    });
    drop(keys);
    let mut sorted: Vec<(usize, Member)> = order.iter().map(|&i| rows[i]).collect();
    let keep = if sort.limit == 0 {
        sorted.len()
    } else {
        sort.limit.min(sorted.len())
    };
    drop_rows(scope, &sorted[keep..]);
    sorted.truncate(keep);
    *rows = sorted;
}
