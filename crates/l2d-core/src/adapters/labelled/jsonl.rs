//! Reading labelled JSONL: the validation pass over JSON lines, the lines of one batch
//! it accepted, and Polars parsing them.

use serde_json::Value;

use crate::error::L2dError;
use crate::input::{Accepted, Dedup, Source, batch_end, batch_step, parse_json_lines, row_digest};
use crate::memory::Batcher;
use crate::types::Label;

use super::{LabelledAdapter, UNKNOWN_LABEL_VALUE, non_empty, parse_label, push_parsed};

impl LabelledAdapter {
    pub(super) fn read_jsonl(
        &self,
        source: Source,
        dedup: &mut Dedup,
        batcher: &mut Batcher<'_>,
    ) -> Result<Source, L2dError> {
        let keys: Vec<&str> = [
            Some(&self.text_column),
            self.label_column.as_ref(),
            self.group_column.as_ref(),
        ]
        .into_iter()
        .flatten()
        .map(String::as_str)
        .collect();
        let mut process = |dedup: &mut Dedup, batch: JsonBatch| self.push_json(dedup, batch, &keys);

        let mut lines = source.lines(batcher.record_limit());
        let mut batch = JsonBatch::default();
        let mut line = Vec::new();
        let mut position = 0u64;
        let mut objects = 0u64;
        let mut text_seen = false;
        let mut label_seen = false;
        let mut group_seen = false;

        while let Some(source_bytes) = lines.next_line(&mut line)? {
            position += 1;
            // The validation pass of one line; `Err` is the reason it cannot be read.
            let judged = (|| -> Result<(u64, Label), String> {
                if line.iter().all(u8::is_ascii_whitespace) {
                    return Err("empty line".to_string());
                }
                let (object, repeated) = match serde_json::from_slice::<JsonLine>(&line) {
                    Ok(JsonLine::Object { fields, repeated }) => (fields, repeated),
                    Ok(JsonLine::Other) => return Err("line is not a JSON object".into()),
                    Err(error) => return Err(format!("line is not valid JSON: {error}")),
                };
                objects += 1;

                let text = object.get(&self.text_column);
                let label = self.label_column.as_ref().and_then(|key| object.get(key));
                let group = self.group_column.as_ref().and_then(|key| object.get(key));
                text_seen |= text.is_some();
                label_seen |= label.is_some();
                group_seen |= group.is_some();

                // JSON readers differ on which of two values of one key they keep, so a
                // record that repeats a configured key is not guessed at.
                let configured = [
                    Some(&self.text_column),
                    self.label_column.as_ref(),
                    self.group_column.as_ref(),
                ];
                if let Some(key) = repeated.iter().find(|key| configured.contains(&Some(*key))) {
                    return Err(format!("key '{key}' occurs more than once"));
                }

                let text = match text {
                    Some(Value::String(text)) if !text.is_empty() => text,
                    Some(Value::String(_)) => return Err("empty text".into()),
                    Some(_) => return Err("text is not a string".into()),
                    None => return Err("text column is absent".into()),
                };
                let label = match label {
                    None | Some(Value::Null) => Label::Unknown,
                    Some(Value::String(raw)) => parse_label(raw).ok_or(UNKNOWN_LABEL_VALUE)?,
                    Some(_) => return Err("label is not a string".into()),
                };
                let group = match group {
                    None | Some(Value::Null) => None,
                    Some(Value::String(raw)) => non_empty(raw),
                    Some(_) => return Err("group is not a string".into()),
                };
                Ok((row_digest(text, label, group), label))
            })();
            match judged {
                Ok((digest, label)) => {
                    let start = batch.raw.len();
                    batch.raw.extend_from_slice(&line);
                    batch.candidates.push(Candidate {
                        position,
                        digest,
                        label,
                        start,
                        end: batch.raw.len(),
                    });
                }
                Err(reason) => dedup.skip(position, reason),
            }
            batch_step(batcher, source_bytes, dedup, &mut batch, &mut process)?;
        }
        batch_end(batcher, dedup, batch, &mut process)?;

        // Known only at the end of the source: a configured column no record carries.
        if objects > 0 {
            let configured = [
                (Some(&self.text_column), text_seen, "text"),
                (self.label_column.as_ref(), label_seen, "label"),
                (self.group_column.as_ref(), group_seen, "group"),
            ];
            for (name, seen, role) in configured {
                if let (Some(name), false) = (name, seen) {
                    return Err(L2dError::InvalidInput {
                        detail: format!(
                            "{role} column '{name}' is not in any of the {objects} JSONL records"
                        ),
                    });
                }
            }
        }
        Ok(lines.into_source())
    }

    /// Has Polars parse the accepted lines of one batch and pushes them into the
    /// deduplication.
    fn push_json(
        &self,
        dedup: &mut Dedup,
        mut batch: JsonBatch,
        keys: &[&str],
    ) -> Result<(), L2dError> {
        if batch.candidates.is_empty() {
            return Ok(());
        }
        let mut accepted = batch.accepted();
        let parsed = match parse_json_lines(accepted.raw(), keys) {
            Ok(parsed) => parsed,
            Err(_) => {
                // Polars refuses a line that is valid JSON for the validation pass, for
                // example an integer beyond 64 bits under a key that is not even read.
                // Such a line is a record that cannot be read: it is skipped and reported,
                // and the other lines are parsed again without it.
                batch.candidates.retain(|candidate| {
                    let mut alone = batch.raw[candidate.start..candidate.end].to_vec();
                    alone.push(b'\n');
                    match parse_json_lines(&alone, keys) {
                        Ok(_) => true,
                        Err(error) => {
                            let reason = match error {
                                L2dError::Runtime { detail } => detail,
                                other => other.to_string(),
                            };
                            dedup.skip(
                                candidate.position,
                                format!("line cannot be read by Polars: {reason}"),
                            );
                            false
                        }
                    }
                });
                if batch.candidates.is_empty() {
                    return Ok(());
                }
                accepted = batch.accepted();
                parse_json_lines(accepted.raw(), keys)?
            }
        };
        push_parsed(
            dedup,
            accepted,
            &parsed,
            &Some(self.text_column.clone()),
            &self.label_column,
            &self.group_column,
        )
    }
}

/// A JSON line the validation pass accepted: where it is in [`JsonBatch::raw`], and
/// what the validation pass read in it.
struct Candidate {
    position: u64,
    digest: u64,
    label: Label,
    start: usize,
    end: usize,
}

/// The JSON lines of one batch that the validation pass accepted.
#[derive(Default)]
struct JsonBatch {
    /// The accepted lines one after the other, without terminators.
    raw: Vec<u8>,
    candidates: Vec<Candidate>,
}

impl JsonBatch {
    /// The candidates as the batch for Polars to parse.
    fn accepted(&self) -> Accepted {
        let mut accepted = Accepted::new();
        for candidate in &self.candidates {
            accepted.record(candidate.position, candidate.digest, candidate.label);
            accepted.push_raw(&self.raw[candidate.start..candidate.end]);
            accepted.push_raw(b"\n");
        }
        accepted
    }
}

/// One JSON line as the validation pass reads it.
enum JsonLine {
    /// An object: its keys with the last value of each, and the keys that occur more
    /// than once.
    Object {
        fields: serde_json::Map<String, Value>,
        repeated: Vec<String>,
    },
    /// Any other JSON value.
    Other,
}

impl<'de> serde::Deserialize<'de> for JsonLine {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct LineVisitor;

        impl<'de> serde::de::Visitor<'de> for LineVisitor {
            type Value = JsonLine;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a JSON value")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<JsonLine, A::Error> {
                let mut fields = serde_json::Map::new();
                let mut repeated = Vec::new();
                while let Some(key) = map.next_key::<String>()? {
                    let value: Value = map.next_value()?;
                    if fields.insert(key.clone(), value).is_some() {
                        repeated.push(key);
                    }
                }
                Ok(JsonLine::Object { fields, repeated })
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<JsonLine, A::Error> {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(JsonLine::Other)
            }

            fn visit_bool<E>(self, _: bool) -> Result<JsonLine, E> {
                Ok(JsonLine::Other)
            }

            fn visit_i64<E>(self, _: i64) -> Result<JsonLine, E> {
                Ok(JsonLine::Other)
            }

            fn visit_u64<E>(self, _: u64) -> Result<JsonLine, E> {
                Ok(JsonLine::Other)
            }

            fn visit_f64<E>(self, _: f64) -> Result<JsonLine, E> {
                Ok(JsonLine::Other)
            }

            fn visit_str<E>(self, _: &str) -> Result<JsonLine, E> {
                Ok(JsonLine::Other)
            }

            fn visit_unit<E>(self) -> Result<JsonLine, E> {
                Ok(JsonLine::Other)
            }
        }

        deserializer.deserialize_any(LineVisitor)
    }
}
