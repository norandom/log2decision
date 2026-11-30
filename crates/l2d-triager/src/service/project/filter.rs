//! Occurrence filters: the clauses of the drills that made a view, the filter of a
//! population and its tests against one projection, and the latest projection that
//! covers a request.

use std::sync::Arc;

use serde_json::{Value, json};

use super::super::ops::registry;
use super::super::state::{Population, Producer, Shared, Snapshot};
use super::super::wire::{self, Fault};
use super::{
    FieldSpec, MAX_MAX_VALUES, Occurrence, Projection, SOURCE_FIELD, Spec, TimeSpec, VALUE_MISSING,
    iso,
};

// --- Occurrence filters ----------------------------------------------------------------

/// One drill of a field or time view: what its occurrences must be.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Clause {
    /// A declared field with this value, or with none.
    Field {
        field: FieldSpec,
        value: Option<String>,
    },
    /// Read from this archive entry.
    Source { value: String },
    /// A valid timestamp in `[start, end)`, in seconds since 1970 UTC.
    Time {
        time: TimeSpec,
        start: i64,
        end: i64,
    },
    /// No valid timestamp: missing or unreadable.
    NoTime { time: TimeSpec },
}

impl Clause {
    pub fn describe(&self) -> Value {
        match self {
            Clause::Field { field, value } => match value {
                Some(value) => json!({"kind": "field", "field": field.name, "value": value,
                                      "definition": field.describe()}),
                None => json!({"kind": "field", "field": field.name, "missing": true,
                               "definition": field.describe()}),
            },
            Clause::Source { value } => {
                json!({"kind": "field", "field": SOURCE_FIELD, "value": value})
            }
            Clause::Time { time, start, end } => json!({
                "kind": "time", "start": iso(*start), "end": iso(*end),
                "definition": time.describe()}),
            Clause::NoTime { time } => {
                json!({"kind": "time", "no_time": true, "definition": time.describe()})
            }
        }
    }

    fn held_bytes(&self) -> u64 {
        16 * self.describe().to_string().len() as u64
    }

    /// What a projection must declare to evaluate it.
    fn needs(&self) -> Spec {
        let (fields, time) = match self {
            Clause::Field { field, .. } => (vec![field.clone()], None),
            Clause::Source { .. } => (Vec::new(), None),
            Clause::Time { time, .. } | Clause::NoTime { time } => (Vec::new(), Some(time.clone())),
        };
        Spec {
            fields,
            time,
            max_values: 1,
        }
    }
}

/// The occurrences a population counts: all of its members', or, for a field or time
/// view, those that pass every clause of the drills that made it.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Filter {
    pub clauses: Vec<Clause>,
}

impl Filter {
    /// The filter of a population.
    pub fn of(population: &Population) -> Filter {
        match population.as_set().map(|set| &set.producer) {
            Some(Producer::Occurrence { filter, .. }) => (**filter).clone(),
            _ => Filter::default(),
        }
    }

    pub fn describe(&self) -> Value {
        Value::Array(self.clauses.iter().map(Clause::describe).collect())
    }

    pub fn held_bytes(&self) -> u64 {
        self.clauses.iter().map(Clause::held_bytes).sum::<u64>()
            + (self.clauses.capacity() * std::mem::size_of::<Clause>()) as u64
    }

    /// What a projection must declare to evaluate the filter.
    pub fn needs(&self) -> Spec {
        let mut needs = Spec {
            fields: Vec::new(),
            time: None,
            max_values: 1,
        };
        for clause in &self.clauses {
            let one = clause.needs();
            for field in one.fields {
                if !needs.fields.contains(&field) {
                    needs.fields.push(field);
                }
            }
            if one.time.is_some() {
                needs.time = one.time;
            }
        }
        needs
    }
}

pub(super) enum Test {
    Value { field: usize, id: u32 },
    Entry(u32),
    Never,
    Time { start: i64, end: i64 },
    NoTime,
}

/// A filter resolved against one projection.
pub(crate) struct Resolved {
    pub(super) tests: Vec<Test>,
}

impl Resolved {
    pub fn passes(&self, occurrence: &Occurrence) -> bool {
        self.tests.iter().all(|test| match test {
            Test::Value { field, id } => occurrence.ids[*field] == *id,
            Test::Entry(entry) => occurrence.entry() == *entry,
            Test::Never => false,
            Test::Time { start, end } => {
                occurrence.has_time() && occurrence.time >= *start && occurrence.time < *end
            }
            Test::NoTime => !occurrence.has_time(),
        })
    }
}

/// The refusal of a value a field did not retain: it may lie among the values beyond
/// the limit, which are counted but not told apart.
fn not_retained(field: &str, value: &str, max_values: u64) -> Fault {
    Fault::new(
        "value_not_retained",
        format!(
            "the field `{field}` retained its first {max_values} values in read order and \
             counted the rest as `overflow`; `{}` is not among the retained ones, so which \
             occurrences hold it is not known. Re-scan with a larger `max_values` (at most \
             {MAX_MAX_VALUES}) to retain it",
            wire::display(value, 128).0
        ),
    )
}

/// `filter` as tests over the records of `projection`, which declares all it needs.
pub(crate) fn resolve(filter: &Filter, projection: &Projection) -> Result<Resolved, Fault> {
    let mut tests = Vec::with_capacity(filter.clauses.len());
    for clause in &filter.clauses {
        tests.push(match clause {
            Clause::Field { field, value } => {
                let index = projection
                    .spec
                    .fields
                    .iter()
                    .position(|known| known == field)
                    .ok_or_else(|| {
                        Fault::runtime("a field view names a field its projection does not declare")
                    })?;
                match value {
                    None => Test::Value {
                        field: index,
                        id: VALUE_MISSING,
                    },
                    Some(value) => match projection.dictionaries[index].find(value) {
                        Some(id) => Test::Value { field: index, id },
                        None if projection.dictionaries[index].overflowed => {
                            return Err(not_retained(
                                &field.name,
                                value,
                                projection.spec.max_values,
                            ));
                        }
                        None => Test::Never,
                    },
                }
            }
            Clause::Source { value } => (0..projection.entries() as u32)
                .find(|entry| projection.entry_path(*entry) == value)
                .map_or(Test::Never, Test::Entry),
            Clause::Time { time, start, end } => {
                if projection.spec.time.as_ref() != Some(time) {
                    return Err(Fault::runtime(
                        "a time view names a timestamp its projection does not declare",
                    ));
                }
                Test::Time {
                    start: *start,
                    end: *end,
                }
            }
            Clause::NoTime { time } => {
                if projection.spec.time.as_ref() != Some(time) {
                    return Err(Fault::runtime(
                        "a time view names a timestamp its projection does not declare",
                    ));
                }
                Test::NoTime
            }
        });
    }
    Ok(Resolved { tests })
}

/// The latest projection of `snapshot`, if it declares all `needs`.
pub(crate) fn covering(
    shared: &Shared,
    snapshot: &Snapshot,
    needs: &Spec,
) -> Option<Arc<Projection>> {
    registry(shared)
        .latest_projection(&snapshot.handle)
        .filter(|projection| projection.spec.covers(needs))
}
