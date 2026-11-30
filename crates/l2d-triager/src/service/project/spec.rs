//! Reading a declaration: its names and captures checked, its fields in the order of
//! their names, a re-scan's declaration merged with the latest one, and what the
//! dictionaries of a field may take.

use serde_json::{Value, json};

use super::super::wire::{self, Fault};
use super::{
    DEFAULT_MAX_VALUES, EXTRACTOR_REVISION, FieldFrom, FieldSpec, MAX_CAPTURE_BYTES, MAX_CAPTURES,
    MAX_FIELDS, MAX_MAX_VALUES, MAX_VALUE_BYTES, RECORD_FIXED_BYTES, SOURCE_FIELD, Spec,
    TimeFormat, TimeFrom, TimeSpec,
};

fn usable_name(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-'))
}

fn only(
    object: &serde_json::Map<String, Value>,
    known: &[&str],
    within: &str,
) -> Result<(), Fault> {
    match object.keys().find(|key| !known.contains(&key.as_str())) {
        None => Ok(()),
        Some(key) => Err(Fault::invalid(format!(
            "`{within}.{}` is no argument here; the arguments are {}",
            wire::clip(key, 64).0,
            known.join(", ")
        ))),
    }
}

fn capture_of(object: &serde_json::Map<String, Value>, within: &str) -> Result<String, Fault> {
    match object.get("capture").and_then(Value::as_str) {
        Some(capture) if !capture.is_empty() && capture.len() <= MAX_CAPTURE_BYTES => {
            Ok(capture.to_string())
        }
        _ => Err(Fault::invalid(format!(
            "`{within}.capture` is a regular expression over the entry path of 1 to \
             {MAX_CAPTURE_BYTES} bytes; its first group, or the whole match, is the value"
        ))),
    }
}

impl Spec {
    /// The declarations of a request: `{"fields": [...], "time": {...}, "max_values": N}`.
    /// Regular expressions are compiled at the start of the job, where the budget is.
    pub fn parse(value: &Value) -> Result<Self, Fault> {
        let object = value.as_object().ok_or_else(|| {
            Fault::invalid("`projections` is an object with `fields`, `time` and `max_values`")
        })?;
        only(object, &["fields", "time", "max_values"], "projections")?;
        let mut fields = Vec::new();
        if let Some(listed) = object.get("fields") {
            let listed = listed
                .as_array()
                .filter(|listed| listed.len() <= MAX_FIELDS)
                .ok_or_else(|| {
                    Fault::invalid(format!(
                        "`projections.fields` is a list of at most {MAX_FIELDS} fields"
                    ))
                })?;
            for field in listed {
                let field = field.as_object().ok_or_else(|| {
                    Fault::invalid(
                        "a field of `projections.fields` is an object with `name` and `from`",
                    )
                })?;
                only(field, &["name", "from", "capture"], "projections.fields[]")?;
                let name = field
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|name| usable_name(name))
                    .ok_or_else(|| {
                        Fault::invalid("a field name is 1 to 64 letters, digits, '_', '.' or '-'")
                    })?;
                if [SOURCE_FIELD, "_time", "_raw", "id"].contains(&name) {
                    return Err(Fault::invalid(format!(
                        "`{name}` is a built-in field and is not declared: `source` is the \
                         entry of every occurrence, and the timestamp is declared as `time`"
                    )));
                }
                let from = match field.get("from").and_then(Value::as_str) {
                    Some("kv") if !field.contains_key("capture") => FieldFrom::Kv,
                    Some("entry") => FieldFrom::Entry {
                        capture: capture_of(field, "projections.fields[]")?,
                    },
                    _ => {
                        return Err(Fault::invalid(
                            "a field's `from` is `kv` (the record's `key=value`, keyed by the \
                             name) or `entry` (with `capture`, over the entry path)",
                        ));
                    }
                };
                if fields.iter().any(|known: &FieldSpec| known.name == name) {
                    return Err(Fault::invalid(format!(
                        "the field `{name}` is declared twice"
                    )));
                }
                fields.push(FieldSpec {
                    name: name.to_string(),
                    from,
                });
            }
        }
        let time = match object.get("time") {
            None => None,
            Some(time) => {
                let time = time
                    .as_object()
                    .ok_or_else(|| Fault::invalid("`projections.time` is an object with `from`"))?;
                only(
                    time,
                    &["from", "key", "capture", "format", "timezone"],
                    "projections.time",
                )?;
                let from = match time.get("from").and_then(Value::as_str) {
                    Some("text") if !time.contains_key("key") && !time.contains_key("capture") => {
                        TimeFrom::Text
                    }
                    Some("kv") if !time.contains_key("capture") => TimeFrom::Kv {
                        key: time
                            .get("key")
                            .and_then(Value::as_str)
                            .filter(|key| usable_name(key))
                            .ok_or_else(|| {
                                Fault::invalid(
                                    "`projections.time.key` is the key of a `key=value` field",
                                )
                            })?
                            .to_string(),
                    },
                    Some("entry") if !time.contains_key("key") => TimeFrom::Entry {
                        capture: capture_of(time, "projections.time")?,
                    },
                    _ => {
                        return Err(Fault::invalid(
                            "`projections.time.from` is `text` (the leading timestamp), `kv` \
                             (with `key`) or `entry` (with `capture`)",
                        ));
                    }
                };
                let format = match time.get("format").and_then(Value::as_str) {
                    None | Some("iso8601") => TimeFormat::Iso8601,
                    Some("date") => TimeFormat::Date,
                    Some(_) => {
                        return Err(Fault::invalid(
                            "`projections.time.format` is `iso8601` (with `Z` or an offset) or \
                             `date` (`YYYY-MM-DD`, read as 00:00 UTC)",
                        ));
                    }
                };
                match time.get("timezone") {
                    None => {}
                    Some(zone) if zone == "UTC" => {}
                    Some(_) => {
                        return Err(Fault::invalid(
                            "`projections.time.timezone` is `UTC`: timestamps are read with \
                             their own zone and bucketed in UTC",
                        ));
                    }
                }
                Some(TimeSpec { from, format })
            }
        };
        let max_values = match object.get("max_values") {
            None => DEFAULT_MAX_VALUES,
            Some(limit) => limit
                .as_u64()
                .filter(|limit| (1..=MAX_MAX_VALUES).contains(limit))
                .ok_or_else(|| {
                    Fault::invalid(format!(
                        "`projections.max_values` is a whole number from 1 to {MAX_MAX_VALUES}"
                    ))
                })?,
        };
        if fields.is_empty() && time.is_none() {
            return Err(Fault::invalid(
                "`projections` declares at least one field or the timestamp",
            ));
        }
        let spec = Self::ordered(fields, time, max_values);
        spec.check()?;
        Ok(spec)
    }

    fn ordered(mut fields: Vec<FieldSpec>, time: Option<TimeSpec>, max_values: u64) -> Self {
        fields.sort_by(|a, b| a.name.cmp(&b.name));
        Self {
            fields,
            time,
            max_values,
        }
    }

    pub(super) fn captures(&self) -> usize {
        self.fields
            .iter()
            .filter(|field| matches!(field.from, FieldFrom::Entry { .. }))
            .count()
            + usize::from(matches!(
                self.time,
                Some(TimeSpec {
                    from: TimeFrom::Entry { .. },
                    ..
                })
            ))
    }

    fn check(&self) -> Result<(), Fault> {
        if self.fields.len() > MAX_FIELDS {
            return Err(Fault::invalid(format!(
                "a projection declares at most {MAX_FIELDS} fields, those of the snapshot's \
                 projection included; this one would declare {}",
                self.fields.len()
            )));
        }
        if self.captures() > MAX_CAPTURES {
            return Err(Fault::invalid(format!(
                "a projection declares at most {MAX_CAPTURES} expressions over entry paths, \
                 those of the snapshot's projection included; this one would declare {}",
                self.captures()
            )));
        }
        Ok(())
    }

    /// This request with every declaration of `current` kept: the projection of a
    /// re-scan declares all the snapshot's latest one did. A name declared otherwise is
    /// refused with both declarations.
    pub fn merged(&self, current: Option<&Spec>) -> Result<Self, Fault> {
        let Some(current) = current else {
            return Ok(self.clone());
        };
        let mut fields = current.fields.clone();
        for field in &self.fields {
            match fields.iter().find(|known| known.name == field.name) {
                Some(known) if known == field => {}
                Some(known) => {
                    return Err(Fault::new(
                        "field_defined",
                        format!(
                            "the snapshot's projection declares `{}` as {}; this request \
                             declares it as {}. A projection keeps every declaration of the one \
                             before it: give the field another name",
                            field.name,
                            known.describe(),
                            field.describe()
                        ),
                    ));
                }
                None => fields.push(field.clone()),
            }
        }
        let time = match (&current.time, &self.time) {
            (Some(known), Some(asked)) if known != asked => {
                return Err(Fault::new(
                    "time_defined",
                    format!(
                        "the snapshot's projection declares the timestamp as {}; this request \
                         declares {}. A snapshot has one timestamp declaration",
                        known.describe(),
                        asked.describe()
                    ),
                ));
            }
            (Some(known), _) => Some(known.clone()),
            (None, asked) => asked.clone(),
        };
        let merged = Self::ordered(fields, time, current.max_values.max(self.max_values));
        merged.check()?;
        Ok(merged)
    }

    /// The declarations as results state them and as the handle binds them.
    pub fn describe(&self) -> Value {
        json!({
            "fields": self.fields.iter().map(FieldSpec::describe).collect::<Vec<_>>(),
            "time": self.time.as_ref().map(TimeSpec::describe),
            "max_values": self.max_values,
            "built_in": [SOURCE_FIELD],
            "extractor": EXTRACTOR_REVISION,
        })
    }

    /// The bytes of one record of a table with these fields.
    pub fn width(&self) -> usize {
        RECORD_FIXED_BYTES + 4 * self.fields.len()
    }

    pub fn field(&self, name: &str) -> Option<usize> {
        self.fields.iter().position(|field| field.name == name)
    }

    /// Whether this declares all `other` declares.
    pub fn covers(&self, other: &Spec) -> bool {
        other.fields.iter().all(|field| self.fields.contains(field))
            && (other.time.is_none() || other.time == self.time)
    }

    pub(super) fn held_bytes(&self) -> u64 {
        16 * self.describe().to_string().len() as u64
    }
}

/// What a field's values may take in memory while a projection is built: the map that
/// interns them, sized for `max_values` before the read, the values themselves at their
/// longest, the two lists they are put in order through (16 bytes a value each) and
/// whether each reads as a number.
pub(crate) fn dictionary_bytes(max_values: u64) -> u64 {
    // The map's table: a power of two of buckets of 24 bytes and a control byte, at
    // least 8/7 of the entries it holds, and its group of control bytes.
    let buckets = (max_values.max(4) * 8 / 7 + 1).next_power_of_two();
    buckets * 25 + 64 + max_values * (MAX_VALUE_BYTES as u64 + 2 * 16 + 1)
}
