//! The arguments of a call, read strictly, and the canonical digest of a request.

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use super::state::MAX_KEY_BYTES;
use super::wire;
use super::wire::{Fault, VERSION};

/// The arguments of a call: a JSON object that carries `v`.
pub(super) struct Args<'a> {
    pub(super) fields: &'a Map<String, Value>,
    /// How the object is named in messages: empty for the arguments themselves.
    within: &'static str,
}

impl<'a> Args<'a> {
    pub(super) fn new(args: &'a Value) -> Result<Self, Fault> {
        let fields = args
            .as_object()
            .ok_or_else(|| Fault::invalid("the arguments of a tool call are a JSON object"))?;
        match fields.get("v") {
            None => Err(Fault::invalid(
                "every request carries the version of the interface as `v`; this server \
                 speaks `\"v\": 1`",
            )),
            Some(version) if version.as_u64() == Some(VERSION) => Ok(Self { fields, within: "" }),
            Some(version) => Err(Fault::new(
                "unsupported_version",
                format!(
                    "this server speaks version 1 of the interface, and the request carries \
                     `v`: {}",
                    wire::clip(&version.to_string(), 40).0
                ),
            )),
        }
    }

    pub(super) fn of(value: &'a Value, within: &'static str) -> Result<Self, Fault> {
        value
            .as_object()
            .map(|fields| Self { fields, within })
            .ok_or_else(|| Fault::invalid(format!("`{within}` is a JSON object")))
    }

    fn name(&self, field: &str) -> String {
        if self.within.is_empty() {
            format!("`{field}`")
        } else {
            format!("`{}.{field}`", self.within)
        }
    }

    pub(super) fn has(&self, field: &str) -> bool {
        self.fields.contains_key(field)
    }

    pub(super) fn get(&self, field: &str) -> Option<&'a Value> {
        self.fields.get(field)
    }

    pub(super) fn required(&self, field: &str) -> Result<&'a Value, Fault> {
        self.get(field)
            .ok_or_else(|| Fault::invalid(format!("{} is required", self.name(field))))
    }

    pub(super) fn text(&self, field: &str) -> Result<Option<&'a str>, Fault> {
        match self.get(field) {
            None => Ok(None),
            Some(Value::String(text)) => Ok(Some(text)),
            Some(_) => Err(Fault::invalid(format!("{} is a string", self.name(field)))),
        }
    }

    /// A required whole number from `least` to `most`.
    pub(super) fn whole(&self, field: &str, least: u64, most: u64) -> Result<u64, Fault> {
        self.required(field)?
            .as_u64()
            .filter(|number| (least..=most).contains(number))
            .ok_or_else(|| {
                Fault::invalid(if most == u64::MAX {
                    format!("{} is a whole number of at least {least}", self.name(field))
                } else {
                    format!(
                        "{} is a whole number from {least} to {most}",
                        self.name(field)
                    )
                })
            })
    }

    pub(super) fn required_text(&self, field: &str) -> Result<&'a str, Fault> {
        self.text(field)?
            .ok_or_else(|| Fault::invalid(format!("{} is required", self.name(field))))
    }

    /// Refuses an argument the tool does not take: nothing is ignored silently.
    pub(super) fn only(&self, known: &[&str]) -> Result<(), Fault> {
        match self
            .fields
            .keys()
            .find(|field| !known.contains(&field.as_str()))
        {
            None => Ok(()),
            Some(field) => Err(Fault::invalid(format!(
                "{} is no argument here; the arguments are {}",
                self.name(wire::clip(field, 64).0),
                known.join(", ")
            ))),
        }
    }

    /// The idempotency key of a job-starting call with the digest of its payload.
    pub(super) fn key(&self, tool: &str) -> Result<Option<(String, String)>, Fault> {
        let Some(key) = self.text("idempotency_key")? else {
            return Ok(None);
        };
        if key.is_empty() || key.len() > MAX_KEY_BYTES {
            return Err(Fault::invalid(format!(
                "`idempotency_key` is 1 to {MAX_KEY_BYTES} bytes"
            )));
        }
        let mut hash = Sha256::new();
        hash.update(tool.as_bytes());
        hash.update([0]);
        canonical_fields(&mut hash, self.fields, Some("idempotency_key"));
        Ok(Some((key.to_string(), format!("{:x}", hash.finalize()))))
    }
}

/// Feeds the fields of an object to `hash` by name, `skip` left out.
pub(super) fn canonical_fields(hash: &mut Sha256, fields: &Map<String, Value>, skip: Option<&str>) {
    let mut names: Vec<&String> = fields
        .keys()
        .filter(|name| Some(name.as_str()) != skip)
        .collect();
    names.sort_unstable();
    hash.update(b"{");
    hash.update((names.len() as u64).to_le_bytes());
    for name in names {
        hash.update((name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        canonical(hash, &fields[name]);
    }
}

/// Feeds `value` to `hash` in a form that does not depend on the order of the fields
/// of an object.
fn canonical(hash: &mut Sha256, value: &Value) {
    match value {
        Value::Object(fields) => canonical_fields(hash, fields, None),
        Value::Array(items) => {
            hash.update(b"[");
            hash.update((items.len() as u64).to_le_bytes());
            for item in items {
                canonical(hash, item);
            }
        }
        scalar => {
            let text = scalar.to_string();
            hash.update(b"s");
            hash.update((text.len() as u64).to_le_bytes());
            hash.update(text.as_bytes());
        }
    }
}
