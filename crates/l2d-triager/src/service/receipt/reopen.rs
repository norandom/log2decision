//! Reopening a receipt: the preamble, the header and the sets it lists, the recipe and
//! the entry names.

use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;
use std::time::Instant;

use l2d_core::zip_input::EntryReport;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::super::DisclosureProfile;
use super::super::allocate;
use super::super::membership::States;
use super::super::ops::{Done, Worker};
use super::super::state::{Judged, Origin, SetKind};
use super::super::tables::Scores;
use super::super::wire::{self, Fault};
use super::{
    FORMAT, FORMAT_VERSION, IO_BYTES, MAX_ENTRY_LINE_BYTES, MAX_HEADER_BYTES, MAX_JUDGED,
    MAX_JUDGED_LINE_BYTES, MAX_ORIGINALS, MAX_PREAMBLE_BYTES, MAX_SETS, MAX_STEP_BYTES,
    PARSE_FACTOR, RECIPE_SHOWN_BYTES, damaged, io, number, read_line, reopen_rows, unknown_receipt,
};

// --- Reopening -------------------------------------------------------------------------

pub(crate) struct ReopenTask {
    pub receipt: String,
    pub path: PathBuf,
}

/// One set as the header describes it, with what reopening makes of it.
pub(super) struct Described {
    pub(super) handle: String,
    pub(super) kind: SetKind,
    pub(super) described: Value,
    pub(super) origin: Origin,
    pub(super) parent: Option<usize>,
    pub(super) inputs: Vec<usize>,
    pub(super) values: Option<usize>,
    pub(super) states: Option<States>,
    pub(super) scores: Option<Scores>,
    pub(super) code_block: Vec<u8>,
    pub(super) value_block: Vec<u8>,
    /// For an issued-batch set: its run block and its judged records.
    pub(super) judged: Option<Judged>,
}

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
fn attach_source(config: &super::HostConfig, source: &Value) -> Option<AttachedSource> {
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

/// Reopens the receipt of `task` as a retained snapshot with every set it retained.
pub(crate) fn reopen(worker: &mut Worker<'_>, task: &ReopenTask) -> Result<Done, Fault> {
    let started = Instant::now();
    let shared = worker.shared;
    let config = &shared.config;
    let project = &config.project;
    let file = match File::open(&task.path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(unknown_receipt(&task.receipt));
        }
        Err(error) => return Err(io("opening", &error).into()),
    };
    worker.budget.hold(worker.base);
    let reading = IO_BYTES + MAX_PREAMBLE_BYTES as u64 + 2 * MAX_STEP_BYTES as u64;
    worker
        .budget
        .require_whole(reading, "reading a receipt: its buffer and a line,")?;
    let mut held = worker.base.saturating_add(reading);
    worker.budget.hold(held);
    let mut reader = BufReader::with_capacity(IO_BYTES as usize, file);
    let mut receipt_hash = Sha256::new();
    let mut content = Sha256::new();
    let rows_hash = Sha256::new();
    let mut line: Vec<u8> = Vec::with_capacity(MAX_PREAMBLE_BYTES + 2);
    if !read_line(
        &mut reader,
        &mut line,
        MAX_PREAMBLE_BYTES,
        &mut [&mut receipt_hash],
    )? {
        return Err(damaged("it is empty").into());
    }
    let preamble: Value =
        serde_json::from_slice(&line).map_err(|_| damaged("the preamble is no JSON object"))?;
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
    let header_share =
        (header_bytes as u64 + 2) * (PARSE_FACTOR + 2) + RECIPE_SHOWN_BYTES as u64 * PARSE_FACTOR;
    worker.budget.require_whole(
        header_share,
        "reading the header of a receipt and its parse,",
    )?;
    held = held.saturating_add(header_share);
    worker.budget.hold(held);
    let mut text: Vec<u8> = Vec::with_capacity(header_bytes + 2);
    if !read_line(
        &mut reader,
        &mut text,
        header_bytes,
        &mut [&mut receipt_hash],
    )? || text.len() != header_bytes
    {
        return Err(damaged("the header is not as long as the preamble says").into());
    }
    let mut header: Value =
        serde_json::from_slice(&text).map_err(|_| damaged("the header is no JSON object"))?;
    drop(text);
    {
        // The content without the lineage, taken out and put back: no copy is made.
        let lineage = header["lineage"].take();
        content.update(header.to_string().as_bytes());
        content.update(b"\n");
        header["lineage"] = lineage;
    }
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
    // The sets, each after what it was made from.
    let mut sets: Vec<Described> = Vec::with_capacity(set_count);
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
        let origin = Origin::parse(&listed_set["origin"])
            .ok_or_else(|| damaged("a set names a producer this server does not know"))?;
        let find = |known: &str| sets.iter().position(|set| set.handle == known);
        let parent = match &listed_set["parent"] {
            Value::Null => None,
            Value::String(parent) => Some(
                find(parent).ok_or_else(|| damaged("a set's parent is not listed before it"))?,
            ),
            _ => return Err(damaged("a set's parent is no handle").into()),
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
            described: listed_set["producer"].clone(),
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
    // The run blocks of the issued-batch sets; their records follow the entry names.
    for block in header["issued"].as_array().into_iter().flatten() {
        let at = block["set"]
            .as_u64()
            .map(|at| at as usize)
            .filter(|at| *at < sets.len() && sets[*at].origin == Origin::Issued)
            .ok_or_else(|| damaged("judgments name no issued-batch set"))?;
        if sets[at].judged.is_some() {
            return Err(damaged("an issued-batch set has two run blocks").into());
        }
        sets[at].judged = Some(Judged {
            run: block.clone(),
            records: Vec::new(),
        });
    }
    let saved_at = sets
        .iter()
        .position(|set| header["saved"]["handle"] == json!(set.handle));
    let Some(saved_at) = saved_at.filter(|_| next_value == valued) else {
        return Err(damaged("the header and the preamble disagree on the sets").into());
    };
    let saved_kind = sets[saved_at].kind;
    if (saved_kind == SetKind::Final) != (header["kind"] == "final")
        || (saved_kind == SetKind::Final) != header["allocation"].is_object()
    {
        return Err(damaged("the saved kind and the allocation disagree").into());
    }

    // The recipe: hashed, and listed when it is short.
    let mut recipe_shown: Vec<Value> = Vec::new();
    let mut recipe_bytes = 0usize;
    let mut step_line: Vec<u8> = Vec::with_capacity(MAX_STEP_BYTES + 2);
    for _ in 0..steps {
        if !read_line(
            &mut reader,
            &mut step_line,
            MAX_STEP_BYTES,
            &mut [&mut receipt_hash, &mut content],
        )? {
            return Err(damaged("it ends within its recipe").into());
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

    // The entry names: what the locators of the retained originals name.
    let entry_share = entry_slots * std::mem::size_of::<EntryReport>() as u64
        + entries * (wire::MAX_PATH_BYTES as u64 + 64);
    worker
        .budget
        .require_whole(entry_share, "keeping the entry names a receipt retained,")?;
    held = held.saturating_add(entry_share);
    worker.budget.hold(held);
    let mut reports: Vec<EntryReport> = Vec::with_capacity(entry_slots as usize);
    for _ in 0..entries {
        if !read_line(
            &mut reader,
            &mut line,
            MAX_ENTRY_LINE_BYTES,
            &mut [&mut receipt_hash, &mut content],
        )? {
            return Err(damaged("it ends within its entry names").into());
        }
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct EntryLine {
            entry: (u64, String),
        }
        let EntryLine {
            entry: (index, name),
        } = serde_json::from_slice(&line).map_err(|_| damaged("an entry line is malformed"))?;
        if index < reports.len() as u64 || index >= entry_slots {
            return Err(damaged("the entry names are not in order").into());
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

    reopen_rows(
        worker,
        task,
        started,
        shared,
        config,
        project,
        held,
        reader,
        receipt_hash,
        content,
        rows_hash,
        line,
        rows,
        set_count,
        valued,
        slot_count,
        judged_total,
        judged_bytes,
        &header,
        public,
        attached,
        listed,
        sets,
        saved_at,
        recipe_shown,
        entry_share,
        reports,
    )
}
