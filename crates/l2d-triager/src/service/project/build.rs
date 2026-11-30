//! Building a projection: one admitted pass over the source, the table sorted and
//! digested, and the job that runs it.

use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::sync::Arc;
use std::time::Instant;

use l2d_core::L2dError;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::super::ops::{
    ARTIFACT_FIXED_BYTES, Commit, Cost, Done, Worker, registry, scan_with, tables_on_disk,
};
use super::super::state::{Population, Snapshot, source_not_retained};
use super::super::tables::{SetDir, Table, require_disk};
use super::super::wire::{self, Fault, VERSION};
use super::{
    Dictionary, Extractor, MAX_RECORD_BYTES, ProjectSource, ProjectTask, Projection, READER_BYTES,
    READER_RECORDS, SPOOL_BUFFER_BYTES, Spec, build_fixed_bytes, dictionaries_bytes, io_failed,
};
use crate::extsort::{sort_file, sort_memory};

/// Builds the projection `spec` of `snapshot`, which the operation holds `beside` the
/// service's base for; `Ok(None)` when it was built before (`known`).
fn build(
    worker: &mut Worker<'_>,
    snapshot: &Arc<Snapshot>,
    requested: &Spec,
    beside: u64,
) -> Result<(Arc<Projection>, bool), Fault> {
    let started = Instant::now();
    source_not_retained(snapshot, "an occurrence projection")?;
    let current = registry(worker.shared).latest_projection(&snapshot.handle);
    let spec = requested.merged(current.as_ref().map(|projection| &projection.spec))?;
    let handle = wire::handle(
        "proj",
        &worker.shared.config.project,
        &[&snapshot.handle, &spec.describe().to_string()],
    );
    if let Some(known) = registry(worker.shared).projection(&handle) {
        return Ok((known, false));
    }
    let base = worker.base.saturating_add(beside);
    let width = spec.width();
    let records = snapshot.scope.occurrences();
    let table_bytes = records.saturating_mul(width as u64);
    let dictionaries = dictionaries_bytes(&spec);
    let fixed = build_fixed_bytes(&spec);
    worker.budget.hold(base);
    worker.budget.require_whole(
        dictionaries.saturating_add(fixed),
        "projecting occurrences: the values of every declared field at the retained limit, \
         the expressions over entry paths and the read of the source,",
    )?;
    let held = base.saturating_add(dictionaries).saturating_add(fixed);
    worker.budget.hold(held);
    // The spool, its runs and the ordered table: at most three times the table.
    let config = &worker.shared.config;
    std::fs::create_dir_all(&config.work_root)
        .map_err(|error| io_failed("creating", &config.work_root, &error))?;
    require_disk(
        &config.work_root,
        table_bytes.saturating_mul(3),
        config.free_disk_bytes,
        "projecting occurrences: the spool, its runs and the ordered table",
    )?;
    let dir = SetDir::create(worker.fresh_dir("projection"))?;
    let spool_path = dir.path().join("spool.bin");
    let table_name = "occurrences.bin";
    let table_path = dir.path().join(table_name);
    // Removed when the build ends, however it ends; the table is adopted below.
    let _spool = Removed(spool_path.clone());
    // The ordered table too, until a table adopts it.
    let mut unadopted = Removed(table_path.clone());
    let mut extractor = Extractor::new(&spec)?;
    let mut writer = File::create(&spool_path)
        .map(|file| BufWriter::with_capacity(SPOOL_BUFFER_BYTES as usize, file))
        .map_err(|error| io_failed("creating", &spool_path, &error))?;
    let mut written = 0u64;
    let mut record = [0u8; MAX_RECORD_BYTES];
    let fields = spec.fields.len();
    let summary = &snapshot.summary;
    let path = |entry: u32| -> String {
        summary
            .entries
            .get(entry as usize)
            .map_or_else(String::new, |report| report.path.clone())
    };
    let scope = &snapshot.scope;
    let mut observe = |position: u64, text: &str| -> Result<(), L2dError> {
        let row = scope.row_of_text(text)?.ok_or_else(|| L2dError::Refused {
            reason: "an occurrence of the source names no original of the snapshot; the source \
                     no longer reads as the snapshot bound it, open it again"
                .into(),
        })?;
        let occurrence = extractor.occurrence(row, position, text, &path);
        occurrence.encode(fields, &mut record);
        writer
            .write_all(&record[..width])
            .map_err(|error| io_failed("writing", &spool_path, &error))?;
        written += 1;
        Ok(())
    };
    let scanned = scan_with(
        worker,
        snapshot,
        held,
        &mut |_| Ok(true),
        Some(&mut observe),
    )?
    .ok_or_else(|| Fault::runtime("the read for a projection ended early"))?;
    writer
        .into_inner()
        .map_err(|error| io_failed("writing", &spool_path, &error.into_error()))?;
    if written != records {
        return Err(Fault::refused(format!(
            "the read for a projection gave {written} occurrences and the snapshot holds \
             {records}; the source no longer reads as the snapshot bound it, open it again"
        )));
    }
    let dictionaries = extractor.finish();
    let dictionary_held: u64 = dictionaries.iter().map(Dictionary::held_bytes).sum();
    // The read is over: the dictionaries are what stays of it.
    let held = base.saturating_add(dictionary_held);
    worker.budget.hold(held);
    worker.check_cancel()?;
    let sort = sort_memory(records, width, worker.budget.left_bytes());
    worker
        .budget
        .require_whole(sort, "putting the occurrences of a projection in order")?;
    worker.budget.hold(held.saturating_add(sort));
    let sorted = sort_file(&spool_path, &table_path, dir.path(), width, records, sort)?;
    worker.budget.hold(held);
    worker.check_cancel()?;
    // The table goes where the tables of sets go.
    let on_disk = tables_on_disk(worker, table_bytes);
    let (table, revision) = if on_disk {
        let table = Table::adopt(&dir, table_name, table_bytes)?;
        // The table removes its file from here on.
        unadopted.0 = std::path::PathBuf::new();
        let revision = digest_table(&table, width, records, worker, held)?;
        (table, revision)
    } else {
        worker.budget.hold(held.saturating_add(table_bytes));
        let mut bytes = vec![0u8; table_bytes as usize];
        File::open(&table_path)
            .and_then(|mut file| file.read_exact(&mut bytes))
            .map_err(|error| io_failed("reading", &table_path, &error))?;
        let _ = std::fs::remove_file(&table_path);
        let table = Table::from_bytes(bytes);
        let revision = digest_table(&table, width, records, worker, held + table_bytes)?;
        (table, revision)
    };
    let table_held = table.held_bytes();
    let held = held.saturating_add(table_held);
    worker.budget.hold(held);
    let mut projection = Projection {
        handle,
        snapshot: snapshot.clone(),
        spec,
        revision,
        dictionaries,
        table,
        records,
        width,
        result: String::new(),
        held: 0,
    };
    // What the snapshot's occurrences hold, as the fields and histogram views count
    // them: one more pass over the table, within what a view takes.
    let fields_summary = super::facets::summary_for(
        worker,
        &projection,
        &Population::All(snapshot.clone()),
        held,
    )?;
    let time_summary = super::facets::time_for(
        worker,
        &projection,
        &Population::All(snapshot.clone()),
        held,
    )?;
    let mut cost = Cost::new(started);
    cost.scanned(&scanned);
    cost.set("candidates", records)
        .set("output", records)
        .set("tables_on_disk", on_disk)
        .set("index_rows_read", records)
        .set("sort_runs", sorted.runs)
        .set("disk_bytes", projection.table.disk_bytes())
        .set(
            "disk_peak_bytes",
            table_bytes
                .saturating_mul(2)
                .saturating_add(sorted.run_bytes),
        );
    let mut result = projection.describe();
    result["v"] = json!(VERSION);
    result["status"] = json!("ready");
    result["snapshot"] = json!(snapshot.handle);
    result["distinct_originals"] = json!(snapshot.scope.originals());
    result["fields"] = fields_summary;
    result["time"] = time_summary;
    result["previous"] = json!(current.as_ref().map(|projection| projection.handle.clone()));
    result["cost"] = cost.finish(worker);
    let mut result = wire::with_response_bytes(result);
    super::ops::require_fit(&result)?;
    result.shrink_to_fit();
    projection.result = result;
    projection.held = dictionary_held
        .saturating_add(table_held)
        .saturating_add(2 * projection.result.capacity() as u64)
        .saturating_add(projection.spec.held_bytes())
        .saturating_add(projection.handle.capacity() as u64 + projection.revision.capacity() as u64)
        .saturating_add(ARTIFACT_FIXED_BYTES);
    worker.budget.hold(base.saturating_add(projection.held));
    Ok((Arc::new(projection), true))
}

/// A digest of the records of `table`, read in blocks.
fn digest_table(
    table: &Table,
    width: usize,
    records: u64,
    worker: &mut Worker<'_>,
    held: u64,
) -> Result<String, Fault> {
    worker
        .budget
        .require_whole(READER_BYTES, "reading the table of a projection in blocks")?;
    worker.budget.hold(held.saturating_add(READER_BYTES));
    let mut hash = Sha256::new();
    let mut buffer = vec![0u8; READER_RECORDS * width];
    let mut at = 0u64;
    while at < records {
        let now = (records - at).min(READER_RECORDS as u64) as usize;
        table.read(at * width as u64, &mut buffer[..now * width])?;
        hash.update(&buffer[..now * width]);
        at += now as u64;
    }
    drop(buffer);
    worker.budget.hold(held);
    Ok(format!("{:x}", hash.finalize())[..32].to_string())
}

/// A removed file when the operation that made it ends, however it ends.
struct Removed(std::path::PathBuf);

impl Drop for Removed {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Opens a source and projects it in the same job, or projects an open snapshot again.
pub(crate) fn run(worker: &mut Worker<'_>, task: &ProjectTask) -> Result<Done, Fault> {
    match &task.source {
        ProjectSource::Snapshot(snapshot) => {
            let (projection, made) = build(worker, snapshot, &task.spec, 0)?;
            Ok(Done {
                result: projection.result.clone(),
                commit: made.then(|| Commit::Projection {
                    snapshot: None,
                    projection: projection.clone(),
                }),
            })
        }
        ProjectSource::Open(open) => {
            let opened = super::ops::open(worker, open)?;
            let (snapshot, new) = match opened.commit {
                Some(Commit::Snapshot(snapshot)) => (snapshot, true),
                _ => {
                    let result: Value = serde_json::from_str(&opened.result)
                        .map_err(|_| Fault::runtime("an open's result does not read"))?;
                    let handle = result["snapshot"].as_str().unwrap_or_default();
                    let known = registry(worker.shared).snapshot(handle).ok_or_else(|| {
                        Fault::runtime("the snapshot of an open is not registered")
                    })?;
                    (known, false)
                }
            };
            let beside = if new { snapshot.held } else { 0 };
            let (projection, made) = build(worker, &snapshot, &task.spec, beside)?;
            let mut result: Value = serde_json::from_str(&snapshot.result)
                .map_err(|_| Fault::runtime("an open's result does not read"))?;
            let projected: Value = serde_json::from_str(&projection.result)
                .map_err(|_| Fault::runtime("a projection's result does not read"))?;
            // The open's result as it was, and what the projection is and cost: its
            // fields and times are read with `triager_inspect`.
            let mut compact = projection.describe();
            compact["cost"] = projected["cost"].clone();
            result["projection"] = compact;
            let mut result = wire::with_response_bytes(result);
            super::ops::require_fit(&result)?;
            result.shrink_to_fit();
            worker
                .budget
                .hold(worker.base.saturating_add(beside).saturating_add(if made {
                    projection.held
                } else {
                    0
                }));
            // A new snapshot has no projection before this one: a projection is bound to
            // its snapshot's handle, so `made` holds for it.
            let commit = (new || made).then(|| Commit::Projection {
                snapshot: new.then_some(snapshot),
                projection: projection.clone(),
            });
            Ok(Done { result, commit })
        }
    }
}
