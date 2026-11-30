//! Extracting what an occurrence carries: the task, the interner of a field's values,
//! the expressions over entry paths, and what a build holds beside its dictionaries.

use std::collections::HashMap;
use std::sync::Arc;

use l2d_core::marks::{REGEX_DFA_SIZE_LIMIT, REGEX_HELD_BYTES, REGEX_SIZE_LIMIT};
use l2d_core::{ArchivePosition, L2dError};
use regex::{Regex, RegexBuilder};

use super::super::ops::{OpenTask, SCAN_FIXED_BYTES};
use super::super::state::Snapshot;
use super::super::wire::{self, Fault};
use super::{
    BUILD_FIXED_BYTES, Dictionary, FieldFrom, MAX_FIELDS, MAX_VALUE_BYTES, Occurrence,
    SPOOL_BUFFER_BYTES, Spec, TIME_MISSING, TimeFormat, TimeFrom, TimeSpec, VALUE_INVALID,
    VALUE_MISSING, VALUE_OVERFLOW, dictionary_bytes, leading_time, value_time,
};
use crate::flow::query::field::kv_value;

// --- Building a projection --------------------------------------------------------------

/// Where a projection's snapshot comes from: an open in the same job, or a snapshot
/// that is open already (an explicit re-scan).
pub(crate) enum ProjectSource {
    Open(OpenTask),
    Snapshot(Arc<Snapshot>),
}

pub(crate) struct ProjectTask {
    pub source: ProjectSource,
    pub spec: Spec,
}

/// Interns the values of one field during a build.
pub(super) struct Interner {
    map: HashMap<Box<str>, u32>,
    order: Vec<Box<str>>,
    most: usize,
    overflowed: bool,
}

impl Interner {
    pub(super) fn new(most: u64) -> Self {
        Self {
            map: HashMap::with_capacity(most as usize),
            order: Vec::new(),
            most: most as usize,
            overflowed: false,
        }
    }

    pub(super) fn id(&mut self, value: Option<&str>) -> u32 {
        let Some(value) = value else {
            return VALUE_MISSING;
        };
        if value.len() > MAX_VALUE_BYTES {
            return VALUE_INVALID;
        }
        if let Some(id) = self.map.get(value) {
            return *id;
        }
        if self.map.len() == self.most {
            self.overflowed = true;
            return VALUE_OVERFLOW;
        }
        let id = self.map.len() as u32;
        self.map.insert(Box::from(value), id);
        id
    }

    /// The values by ID; the map is let go as they are taken out of it.
    pub(super) fn finish(mut self) -> Dictionary {
        let mut values: Vec<Option<Box<str>>> = Vec::new();
        values.resize_with(self.map.len(), || None);
        for (value, id) in self.map.drain() {
            values[id as usize] = Some(value);
        }
        drop(self.map);
        self.order = values.into_iter().flatten().collect();
        let numeric = self
            .order
            .iter()
            .map(|value| crate::flow::query::field::parse_number(value).is_some())
            .collect();
        Dictionary {
            values: self.order,
            numeric,
            overflowed: self.overflowed,
        }
    }
}

fn compile(capture: &str) -> Result<Regex, Fault> {
    RegexBuilder::new(capture)
        .size_limit(REGEX_SIZE_LIMIT)
        .dfa_size_limit(REGEX_DFA_SIZE_LIMIT)
        .build()
        .map_err(|error| {
            Fault::invalid(format!(
                "the capture `{}` cannot be used: {}",
                wire::display(capture, 120).0,
                wire::display(&error.to_string(), 300).0
            ))
        })
}

fn captured<'t>(regex: &Regex, text: &'t str) -> Option<&'t str> {
    let found = regex.captures(text)?;
    found
        .get(1)
        .or_else(|| found.get(0))
        .map(|part| part.as_str())
}

pub(super) fn io_failed(
    doing: &str,
    path: &std::path::Path,
    error: &dyn std::fmt::Display,
) -> L2dError {
    L2dError::Runtime {
        detail: format!("{doing} {} failed: {error}", path.display()),
    }
}

/// What an extraction is, once its expressions are compiled.
pub(super) struct Extractor<'s> {
    spec: &'s Spec,
    fields: Vec<(Option<Regex>, Interner)>,
    time: Option<(TimeFormat, Option<Regex>)>,
    /// The entry whose entry-derived values are below, and those values.
    entry: Option<u32>,
    entry_ids: [u32; MAX_FIELDS],
    entry_time: i64,
}

impl<'s> Extractor<'s> {
    pub(super) fn new(spec: &'s Spec) -> Result<Self, Fault> {
        let mut fields = Vec::with_capacity(spec.fields.len());
        for field in &spec.fields {
            let regex = match &field.from {
                FieldFrom::Kv => None,
                FieldFrom::Entry { capture } => Some(compile(capture)?),
            };
            fields.push((regex, Interner::new(spec.max_values)));
        }
        let time = match &spec.time {
            None => None,
            Some(TimeSpec {
                from: TimeFrom::Entry { capture },
                format,
            }) => Some((*format, Some(compile(capture)?))),
            Some(TimeSpec { format, .. }) => Some((*format, None)),
        };
        Ok(Self {
            spec,
            fields,
            time,
            entry: None,
            entry_ids: [VALUE_MISSING; MAX_FIELDS],
            entry_time: TIME_MISSING,
        })
    }

    pub(super) fn occurrence(
        &mut self,
        row: u64,
        position: u64,
        text: &str,
        path: &dyn Fn(u32) -> String,
    ) -> Occurrence {
        let entry = ArchivePosition::unpack(position).entry;
        if self.entry != Some(entry) {
            // Entry-derived values are found once an entry.
            let path = path(entry);
            for (at, (regex, interner)) in self.fields.iter_mut().enumerate() {
                if let Some(regex) = regex {
                    self.entry_ids[at] = interner.id(captured(regex, &path));
                }
            }
            if let Some((format, Some(regex))) = &self.time {
                self.entry_time = value_time(captured(regex, &path), *format);
            }
            self.entry = Some(entry);
        }
        let mut ids = [VALUE_MISSING; MAX_FIELDS];
        for (at, ((regex, interner), field)) in
            self.fields.iter_mut().zip(&self.spec.fields).enumerate()
        {
            ids[at] = match regex {
                Some(_) => self.entry_ids[at],
                None => interner.id(kv_value(text, &field.name)),
            };
        }
        let time = match (&self.spec.time, &self.time) {
            (None, _) | (_, None) => TIME_MISSING,
            (Some(spec), Some((format, _))) => match &spec.from {
                TimeFrom::Text => leading_time(text, *format),
                TimeFrom::Kv { key } => value_time(kv_value(text, key), *format),
                TimeFrom::Entry { .. } => self.entry_time,
            },
        };
        Occurrence {
            row,
            position,
            time,
            ids,
        }
    }

    pub(super) fn finish(self) -> Vec<Dictionary> {
        self.fields
            .into_iter()
            .map(|(_, interner)| interner.finish())
            .collect()
    }
}

/// What reading the source for a projection holds beside the dictionaries.
pub(crate) fn build_fixed_bytes(spec: &Spec) -> u64 {
    SCAN_FIXED_BYTES
        + spec.captures() as u64 * REGEX_HELD_BYTES
        + SPOOL_BUFFER_BYTES
        + BUILD_FIXED_BYTES
}

/// What the dictionaries of a build may take.
pub(crate) fn dictionaries_bytes(spec: &Spec) -> u64 {
    spec.fields.len() as u64 * dictionary_bytes(spec.max_values)
}
