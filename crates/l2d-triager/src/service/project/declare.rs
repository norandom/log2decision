//! What a projection declares: where a field's value and the timestamp come from, and
//! the declaration of fields, timestamp and retained values.

use serde_json::{Value, json};

// --- Declarations ----------------------------------------------------------------------

/// Where a field's value comes from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum FieldFrom {
    /// Automatic `key=value` extraction from the record's text, the key being the name.
    Kv,
    /// The first capture group (or the whole match) of a regular expression over the
    /// entry path.
    Entry { capture: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FieldSpec {
    pub name: String,
    pub from: FieldFrom,
}

impl FieldSpec {
    pub fn describe(&self) -> Value {
        match &self.from {
            FieldFrom::Kv => json!({"name": self.name, "from": "kv"}),
            FieldFrom::Entry { capture } => {
                json!({"name": self.name, "from": "entry", "capture": capture})
            }
        }
    }

    /// Whether its value is the same for every occurrence of an original.
    pub fn per_original(&self) -> bool {
        matches!(self.from, FieldFrom::Kv)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TimeFrom {
    /// The record's leading timestamp.
    Text,
    Kv {
        key: String,
    },
    Entry {
        capture: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TimeFormat {
    /// ISO 8601 with `Z` or an offset, as the terminal's `_time`.
    Iso8601,
    /// `YYYY-MM-DD`, read as 00:00 UTC.
    Date,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TimeSpec {
    pub from: TimeFrom,
    pub format: TimeFormat,
}

impl TimeSpec {
    pub fn describe(&self) -> Value {
        let format = match self.format {
            TimeFormat::Iso8601 => "iso8601",
            TimeFormat::Date => "date",
        };
        let mut described = match &self.from {
            TimeFrom::Text => json!({"from": "text"}),
            TimeFrom::Kv { key } => json!({"from": "kv", "key": key}),
            TimeFrom::Entry { capture } => json!({"from": "entry", "capture": capture}),
        };
        described["format"] = json!(format);
        described["timezone"] = json!("UTC");
        described["field"] = json!("_time");
        described
    }
}

/// What a projection declares: fields in the order of their names, the timestamp and
/// the values a field retains.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Spec {
    pub fields: Vec<FieldSpec>,
    pub time: Option<TimeSpec>,
    pub max_values: u64,
}
