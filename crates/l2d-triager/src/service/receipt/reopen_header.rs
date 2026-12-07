//! Reopening, up to the rows: the preamble, the header and the sets it lists, the recipe
//! and the entry names. `impl ReopenHeader` continues in `reopen_rows.rs` with the rows.

use std::path::PathBuf;

use l2d_core::L2dError;
use l2d_core::zip_input::EntryReport;
use serde_json::{Value, json};

use super::super::allocate;
use super::super::state::{Judged, Origin, SetKind};
use super::super::wire::{self, Fault};
use super::super::{DisclosureProfile, HostConfig};
use super::{
    Described, FORMAT, FORMAT_VERSION, Job, MAX_ENTRY_LINE_BYTES, MAX_HEADER_BYTES, MAX_JUDGED,
    MAX_JUDGED_LINE_BYTES, MAX_ORIGINALS, MAX_PREAMBLE_BYTES, MAX_SETS, MAX_STEP_BYTES,
    PARSE_FACTOR, RECIPE_SHOWN_BYTES, ReceiptReader, ReopenTask, Section, damaged, number,
};

/// The source a reopened receipt reads its excerpts from.
pub(super) struct AttachedSource {
    pub(super) path: PathBuf,
    /// Whether the host declares it a public fixture.
    public: bool,
    /// How the receipt names it, for results and refusals: `ref NAME` or `path`.
    pub(super) named: String,
}

/// The source `source` (the receipt's header block) names, when this host registers
/// it now: the registered source of the same `ref`, or, under private-local, the
/// retained path of a source opened by path when it is still below an allowed
/// directory. Whether it is the same archive is checked by the read itself.
fn attach_source(config: &HostConfig, source: &Value) -> Option<AttachedSource> {
    if let Some(name) = source["ref"].as_str() {
        let registered = config.sources.iter().find(|known| known.name == name)?;
        return Some(AttachedSource {
            path: registered.path.clone(),
            public: registered.public_fixture,
            named: format!("ref {name}"),
        });
    }
    let path = source["path"].as_str()?;
    if config.profile != DisclosureProfile::PrivateLocal || path == "<not retained>" {
        return None;
    }
    let resolved = std::fs::canonicalize(path).ok()?;
    let allowed = config
        .allowed_roots
        .iter()
        .any(|root| std::fs::canonicalize(root).is_ok_and(|root| resolved.starts_with(root)));
    (allowed && resolved.is_file()).then(|| AttachedSource {
        path: resolved,
        public: false,
        named: "path".into(),
    })
}

/// What the head of a receipt says, as reopening read and checked it: the counts of
/// its preamble, its header, and what was made of them. The phases after it only read
/// it.
pub(super) struct ReopenHeader {
    /// The retained originals: the rows that follow the judgments.
    pub(super) rows: u64,
    /// The sets the receipt retains, the saved one among them.
    pub(super) set_count: usize,
    /// How many of them keep values beside their states.
    pub(super) valued: usize,
    /// The slots of the saved work set; none for a candidate.
    pub(super) slot_count: usize,
    /// The judged records of every issued-batch set.
    pub(super) judged_total: u64,
    /// The bytes of their details.
    pub(super) judged_bytes: u64,
    /// The header line, parsed: the source, the snapshot, every set and the recipe as
    /// the save described them. Its `sets` are [`ReopenHeader::listed`]. Private and
    /// read-only through [`ReopenHeader::json`], so the sets stay as they were checked.
    json: Value,
    /// Whether the receipt retains a public fixture.
    pub(super) public: bool,
    /// The source the receipt names, when this host registers it now.
    pub(super) attached: Option<AttachedSource>,
    /// Where the saved set is among the sets.
    pub(super) saved_at: usize,
    /// The recipe's tool calls when they take at most [`RECIPE_SHOWN_BYTES`]; none
    /// otherwise.
    pub(super) recipe_shown: Vec<Value>,
    /// What the entry names take of the budget.
    pub(super) entry_share: u64,
}

/// The head of a receipt as [`ReopenHeader::read`] gives it: the header stays to the
/// end of the reopen, the sets and the entries move on to the rows.
pub(super) struct ReceiptHead {
    /// What the head says.
    pub(super) header: ReopenHeader,
    /// The sets the header lists, each after what it was made from.
    pub(super) sets: Vec<Described>,
    /// The entries of the retained originals, by entry index.
    pub(super) reports: Vec<EntryReport>,
}

impl ReopenHeader {
    /// Reads the head of the receipt `reader` is at: the preamble, the header, the
    /// recipe and the entry names.
    pub(super) fn read(
        job: &mut Job<'_, '_, ReopenTask>,
        reader: &mut ReceiptReader,
    ) -> Result<ReceiptHead, Fault> {
        let config = job.config();
        let project = &config.project;
        let Some(line) = reader.read(Section::Head, MAX_PREAMBLE_BYTES)? else {
            return Err(damaged("it is empty").into());
        };
        let preamble: Value =
            serde_json::from_slice(line).map_err(|_| damaged("the preamble is no JSON object"))?;
        if preamble["triager_receipt"] != json!(FORMAT_VERSION) {
            return Err(Fault::refused(
                "this is no triager receipt of a version this server reads",
            ));
        }
        let header_bytes = number(&preamble, "header_bytes", MAX_HEADER_BYTES as u64)? as usize;
        let steps = number(&preamble, "recipe_steps", 64)? as usize;
        let entries = number(&preamble, "entries", u64::from(u32::MAX))?;
        let entry_slots = number(&preamble, "entry_slots", u64::from(u32::MAX) + 1)?;
        let rows = number(&preamble, "rows", MAX_ORIGINALS)?;
        let set_count = number(&preamble, "sets", MAX_SETS as u64)? as usize;
        let valued = number(&preamble, "valued", MAX_SETS as u64)? as usize;
        let slot_count = number(&preamble, "slots", allocate::MAX_SLOTS)? as usize;
        let judged_total = number(&preamble, "judged", MAX_JUDGED * MAX_SETS as u64)?;
        let judged_bytes = number(
            &preamble,
            "judged_bytes",
            judged_total * MAX_JUDGED_LINE_BYTES as u64,
        )?;
        if entries > entry_slots || set_count == 0 {
            return Err(damaged("the preamble's counts do not agree").into());
        }
        // The header and its parse, the copy its content digest is taken from, and the
        // parse of the recipe a result lists.
        let header_share = (header_bytes as u64 + 2) * (PARSE_FACTOR + 2)
            + RECIPE_SHOWN_BYTES as u64 * PARSE_FACTOR;
        reader.admit(
            job.worker.budget,
            header_share,
            "reading the header of a receipt and its parse,",
        )?;
        let header = reader.read_header(header_bytes)?;
        if header["format"] != FORMAT || header["format_version"] != json!(FORMAT_VERSION) {
            return Err(Fault::refused(
                "the receipt states another format than this server reads",
            ));
        }
        if header["project_sha256"] != json!(l2d_core::input::content_sha256(project.as_bytes())) {
            return Err(Fault::new(
                "wrong_project",
                "the receipt was saved by another project; a receipt reopens in its own project",
            ));
        }
        let public = header["disclosure"]["source_class"] == "public_fixture";
        // The source block is read here and takes what is attached when the snapshot is
        // made: a source that is no object (nor missing) is refused before any row.
        if !matches!(header["source"], Value::Object(_) | Value::Null) {
            return Err(damaged("the header's source is no JSON object").into());
        }
        // The source the receipt names, when this host registers it now (task 3.2): an
        // excerpt reads it again, and that read compares the archive's SHA-256 with the
        // receipt's before it uses a byte. A public receipt takes only a source the host
        // declares public too; the receipt's class decides what may be shown.
        let attached =
            attach_source(config, &header["source"]).filter(|source| !public || source.public);
        if config.profile == DisclosureProfile::PublicDevelopment && !public {
            return Err(Fault::new(
                "disclosure_refused",
                "the host runs the public-development profile, and the receipt retains a private \
                 source; it is not reopened",
            ));
        }
        let listed = header["sets"]
            .as_array()
            .filter(|sets| sets.len() == set_count)
            .ok_or_else(|| damaged("the header lists another number of sets than the preamble"))?;
        let sets = describe_sets(listed, &header["issued"])?;
        let saved_at = sets
            .iter()
            .position(|set| header["saved"]["handle"] == json!(set.handle));
        let described_values = sets.iter().filter(|set| set.values.is_some()).count();
        let Some(saved_at) = saved_at.filter(|_| described_values == valued) else {
            return Err(damaged("the header and the preamble disagree on the sets").into());
        };
        let saved_kind = sets[saved_at].kind;
        if (saved_kind == SetKind::Final) != (header["kind"] == "final")
            || (saved_kind == SetKind::Final) != header["allocation"].is_object()
        {
            return Err(damaged("the saved kind and the allocation disagree").into());
        }
        let recipe_shown = read_recipe(reader, steps)?;
        // The entry names: what the locators of the retained originals name.
        let entry_share = entry_slots * std::mem::size_of::<EntryReport>() as u64
            + entries * (wire::MAX_PATH_BYTES as u64 + 64);
        reader.admit(
            job.worker.budget,
            entry_share,
            "keeping the entry names a receipt retained,",
        )?;
        let reports = read_entries(reader, entries, entry_slots)?;
        let head = Self {
            rows,
            set_count,
            valued,
            slot_count,
            judged_total,
            judged_bytes,
            json: header,
            public,
            attached,
            saved_at,
            recipe_shown,
            entry_share,
        };
        Ok(ReceiptHead {
            header: head,
            sets,
            reports,
        })
    }

    /// The header line, parsed: the source, the snapshot, every set and the recipe as
    /// the save described them.
    pub(super) fn json(&self) -> &Value {
        &self.json
    }

    /// The sets the header lists, as many as [`ReopenHeader::set_count`], in the order
    /// of the sets reopening makes of them.
    pub(super) fn listed(&self) -> &[Value] {
        self.json["sets"]
            .as_array()
            .expect("the header lists its sets: checked when it was read")
    }
}

/// Whether `handle` is one the service gives a set or snapshot whose handles start
/// with `prefix`: the prefix, '-' and 32 lower-case hex digits.
pub(super) fn is_handle(prefix: &str, handle: &str) -> bool {
    handle
        .strip_prefix(prefix)
        .and_then(|rest| rest.strip_prefix('-'))
        .is_some_and(|digits| {
            digits.len() == 32
                && digits
                    .bytes()
                    .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
        })
}

/// The sets `listed` describes, each after what it was made from, with the run blocks
/// `issued` gives the issued-batch ones; their records follow the entry names.
fn describe_sets(listed: &[Value], issued: &Value) -> Result<Vec<Described>, L2dError> {
    let mut sets: Vec<Described> = Vec::with_capacity(listed.len());
    let mut next_value = 0;
    for listed_set in listed {
        let handle = listed_set["handle"]
            .as_str()
            .ok_or_else(|| damaged("a set has no handle"))?
            .to_string();
        let kind = listed_set["kind"]
            .as_str()
            .and_then(SetKind::parse)
            .ok_or_else(|| damaged("a set has no kind"))?;
        // A save names every set by a handle of its kind, never by a word of a request,
        // and the handle it is reopened under, of the same kind, takes no more bytes.
        if !is_handle(kind.prefix(), &handle) {
            return Err(damaged("a set's handle is not one of its kind"));
        }
        let origin = Origin::parse(&listed_set["origin"])
            .ok_or_else(|| damaged("a set names a producer this server does not know"))?;
        let find = |known: &str| sets.iter().position(|set| set.handle == known);
        let parent = match &listed_set["parent"] {
            Value::Null => None,
            Value::String(parent) => Some(
                find(parent).ok_or_else(|| damaged("a set's parent is not listed before it"))?,
            ),
            _ => return Err(damaged("a set's parent is no handle")),
        };
        let inputs = listed_set["inputs"]
            .as_array()
            .ok_or_else(|| damaged("a set lists no inputs"))?
            .iter()
            .map(|input| input.as_str().and_then(find))
            .collect::<Option<Vec<usize>>>()
            .ok_or_else(|| damaged("a set's input is not listed before it"))?;
        let values = (listed_set["values"] == true).then(|| {
            next_value += 1;
            next_value - 1
        });
        sets.push(Described {
            handle,
            kind,
            origin,
            parent,
            inputs,
            values,
            states: None,
            scores: None,
            code_block: Vec::new(),
            value_block: Vec::new(),
            judged: None,
        });
    }
    for block in issued.as_array().into_iter().flatten() {
        let at = block["set"]
            .as_u64()
            .map(|at| at as usize)
            .filter(|at| *at < sets.len() && sets[*at].origin == Origin::Issued)
            .ok_or_else(|| damaged("judgments name no issued-batch set"))?;
        if sets[at].judged.is_some() {
            return Err(damaged("an issued-batch set has two run blocks"));
        }
        sets[at].judged = Some(Judged {
            run: block.clone(),
            records: Vec::new(),
        });
    }
    Ok(sets)
}

/// The `steps` lines of the recipe, hashed, and listed when they take at most
/// [`RECIPE_SHOWN_BYTES`].
fn read_recipe(reader: &mut ReceiptReader, steps: usize) -> Result<Vec<Value>, L2dError> {
    let mut recipe_shown: Vec<Value> = Vec::new();
    let mut recipe_bytes = 0usize;
    let mut step_line: Vec<u8> = Vec::with_capacity(MAX_STEP_BYTES + 2);
    for _ in 0..steps {
        if !reader.read_into(Section::Body, &mut step_line, MAX_STEP_BYTES)? {
            return Err(damaged("it ends within its recipe"));
        }
        recipe_bytes += step_line.len();
        if recipe_bytes <= RECIPE_SHOWN_BYTES {
            recipe_shown.push(
                serde_json::from_slice(&step_line)
                    .map_err(|_| damaged("a recipe step is no JSON"))?,
            );
        }
    }
    drop(step_line);
    if recipe_bytes > RECIPE_SHOWN_BYTES {
        recipe_shown.clear();
    }
    Ok(recipe_shown)
}

/// The `entries` entry names, in order, at their indexes below `entry_slots`.
fn read_entries(
    reader: &mut ReceiptReader,
    entries: u64,
    entry_slots: u64,
) -> Result<Vec<EntryReport>, L2dError> {
    let mut reports: Vec<EntryReport> = Vec::with_capacity(entry_slots as usize);
    for _ in 0..entries {
        let Some(line) = reader.read(Section::Body, MAX_ENTRY_LINE_BYTES)? else {
            return Err(damaged("it ends within its entry names"));
        };
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct EntryLine {
            entry: (u64, String),
        }
        let EntryLine {
            entry: (index, name),
        } = serde_json::from_slice(line).map_err(|_| damaged("an entry line is malformed"))?;
        if index < reports.len() as u64 || index >= entry_slots {
            return Err(damaged("the entry names are not in order"));
        }
        while (reports.len() as u64) < index {
            reports.push(EntryReport {
                path: String::new(),
                records: 0,
                skipped: None,
            });
        }
        reports.push(EntryReport {
            path: name,
            records: 0,
            skipped: None,
        });
    }
    Ok(reports)
}
