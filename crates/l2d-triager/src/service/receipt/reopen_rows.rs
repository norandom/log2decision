//! Reopening, after the entry names: the judgments, the tables of every set, the rows
//! and the trailer.

use std::fs::File;
use std::io::BufReader;
use std::sync::atomic::Ordering;
use std::time::Instant;

use l2d_core::zip_input::EntryReport;
use l2d_core::{L2dError, MarkedInput, MarkedSource};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::super::HostConfig;
use super::super::allocate::Slot;
use super::super::membership::{State, States, put_code};
use super::super::ops::{self, Done, Worker};
use super::super::state::Shared;
use super::super::tables::{BLOCK_ROWS, Scores};
use super::super::wire::{self, Fault};
use super::{
    AttachedSource, Described, MAX_JUDGED_LINE_BYTES, MAX_PREAMBLE_BYTES, MAX_ROW_BYTES,
    PARSE_FACTOR, PREFIX, ReopenTask, Row, damaged, read_line, reopen_sets,
};
use crate::scope::{NativeId, RetainedPush, Scope, ScopeSettings, SourceKind};

/// The second part of `reopen`: the judgments, the tables and rows, and the trailer.
#[allow(clippy::too_many_arguments)]
pub(super) fn reopen_rows(
    worker: &mut Worker<'_>,
    task: &ReopenTask,
    started: Instant,
    shared: &Shared,
    config: &HostConfig,
    project: &str,
    mut held: u64,
    mut reader: BufReader<File>,
    mut receipt_hash: Sha256,
    mut content: Sha256,
    mut rows_hash: Sha256,
    mut line: Vec<u8>,
    rows: u64,
    set_count: usize,
    valued: usize,
    slot_count: usize,
    judged_total: u64,
    judged_bytes: u64,
    header: &Value,
    public: bool,
    attached: Option<AttachedSource>,
    listed: &[Value],
    mut sets: Vec<Described>,
    saved_at: usize,
    recipe_shown: Vec<Value>,
    entry_share: u64,
    reports: Vec<EntryReport>,
) -> Result<Done, Fault> {
    // The judgments of the issued-batch sets: what every judged record's explanation
    // says, kept as text by record ID, asked for before it is read. A line is parsed
    // into a value of at most sixteen times its bytes on its way.
    let judged_share = judged_bytes
        + judged_total * std::mem::size_of::<(u64, Box<str>)>() as u64
        + if judged_total > 0 {
            (PARSE_FACTOR + 2) * MAX_JUDGED_LINE_BYTES as u64
        } else {
            0
        };
    worker.budget.require_whole(
        judged_share,
        "keeping the model judgments a receipt retained,",
    )?;
    held = held.saturating_add(judged_share);
    worker.budget.hold(held);
    let counted: u64 = sets
        .iter()
        .filter_map(|set| set.judged.as_ref())
        .map(|judged| judged.run["judged_records"].as_u64().unwrap_or(u64::MAX))
        .fold(0u64, u64::saturating_add);
    if counted != judged_total {
        return Err(damaged("the run blocks count other judgments than the preamble").into());
    }
    for set in &mut sets {
        if let Some(judged) = &mut set.judged {
            let count = judged.run["judged_records"].as_u64().unwrap_or(0);
            judged.records.reserve_exact(count as usize);
        }
    }
    let mut judged_line: Vec<u8> = Vec::new();
    let mut read_bytes = 0u64;
    for _ in 0..judged_total {
        if !read_line(
            &mut reader,
            &mut judged_line,
            MAX_JUDGED_LINE_BYTES,
            &mut [&mut receipt_hash, &mut content],
        )? {
            return Err(damaged("it ends within its judgments").into());
        }
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct JudgedLine {
            judged: (usize, String, Value),
        }
        let JudgedLine {
            judged: (at, id, detail),
        } = serde_json::from_slice(&judged_line)
            .map_err(|_| damaged("a judgment line is malformed"))?;
        let position =
            wire::record_position(&id).ok_or_else(|| damaged("a judgment has no record handle"))?;
        let detail = detail.to_string().into_boxed_str();
        read_bytes += detail.len() as u64;
        let records = &mut sets
            .get_mut(at)
            .and_then(|set| set.judged.as_mut())
            .ok_or_else(|| damaged("a judgment names no issued-batch set"))?
            .records;
        if records.last().is_some_and(|(last, _)| *last >= position)
            || records.len() == records.capacity()
            || read_bytes > judged_bytes
        {
            return Err(damaged("the judgments are not in order or not as counted").into());
        }
        records.push((position, detail));
    }
    drop(judged_line);

    // The tables of every set, in memory when the budget admits them all.
    let in_memory =
        set_count as u64 * States::bytes_for(rows) + valued as u64 * Scores::bytes_for(rows);
    let blocks = set_count as u64 * States::BLOCK_BYTES as u64
        + valued as u64 * Scores::BLOCK_BYTES as u64
        + MAX_ROW_BYTES as u64 * 2
        + (slot_count * std::mem::size_of::<(usize, Slot)>()) as u64;
    worker.budget.require_whole(
        blocks,
        "reopening a receipt: a block of every retained set and the slots of its work set,",
    )?;
    held = held.saturating_add(blocks);
    worker.budget.hold(held);
    let on_disk = ops::tables_on_disk(worker, in_memory);
    if !on_disk {
        held = held.saturating_add(in_memory);
        worker.budget.hold(held);
    }
    for set in &mut sets {
        let (states, scores) = if on_disk {
            let dir = ops::set_dir(
                worker,
                States::bytes_for(rows)
                    + if set.values.is_some() {
                        Scores::bytes_for(rows)
                    } else {
                        0
                    },
                "placing the tables of a reopened set on disk",
            )?;
            (
                States::on_disk(&dir, rows)?,
                match set.values {
                    Some(_) => Some(Scores::on_disk(&dir, rows)?),
                    None => None,
                },
            )
        } else {
            (
                States::in_memory(rows, State::Out),
                set.values.map(|_| Scores::in_memory(rows)),
            )
        };
        set.states = Some(states);
        set.scores = scores;
        set.code_block = vec![0u8; States::BLOCK_BYTES];
        if set.values.is_some() {
            set.value_block = vec![0u8; Scores::BLOCK_BYTES];
        }
    }
    let mut slots: Vec<(usize, Slot)> = Vec::with_capacity(slot_count);

    // The rows: the relation and the tables, one block at a time.
    let settings = ScopeSettings {
        index: config.index,
        free_disk_bytes: config.free_disk_bytes,
        ..ScopeSettings::new(worker.fresh_dir("snapshot"))
    };
    let entry_patterns: Vec<String> = header["source"]["entries"]
        .as_array()
        .map(|entries| {
            entries
                .iter()
                .filter_map(|entry| entry.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let content_sha256 = header["source"]["content_sha256"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    let source = MarkedSource::Input(MarkedInput {
        path: format!("receipt:{}", task.receipt),
        content_sha256: content_sha256.clone(),
        archive_entries: Some(entry_patterns.clone()),
        interpretation: None,
    });
    let complete = header["snapshot"]["completeness"]["complete"] == true;
    let cancel = worker.cancel;
    let mut total_occurrences = 0u64;
    let mut read_rows = 0u64;
    let mut row_line: Vec<u8> = Vec::with_capacity(MAX_ROW_BYTES + 2);
    let base_for_scope = held;
    worker.budget.hold(base_for_scope);
    let scope = {
        let sets = &mut sets;
        let slots = &mut slots;
        let reader = &mut reader;
        let receipt_hash = &mut receipt_hash;
        let content = &mut content;
        let rows_hash = &mut rows_hash;
        let mut feed = |push: RetainedPush<'_>| -> Result<(), L2dError> {
            let flush =
                |sets: &mut Vec<Described>, first: u64, in_block: usize| -> Result<(), L2dError> {
                    for set in sets.iter_mut() {
                        set.states.as_mut().expect("made above").write_block(
                            first,
                            &set.code_block,
                            in_block,
                        )?;
                        if let Some(scores) = &mut set.scores {
                            scores.write_block(first, &set.value_block, in_block)?;
                        }
                    }
                    Ok(())
                };
            let mut first = 0u64;
            for row in 0..rows {
                if row % BLOCK_ROWS == 0 && cancel.load(Ordering::Relaxed) {
                    return Err(super::wire::cancelled());
                }
                if !read_line(
                    reader,
                    &mut row_line,
                    MAX_ROW_BYTES,
                    &mut [&mut *receipt_hash, &mut *content, &mut *rows_hash],
                )? {
                    return Err(damaged("it ends within its rows"));
                }
                let Row {
                    r: (id, native, occurrences, codes, values, slot),
                } = serde_json::from_slice(&row_line).map_err(|_| damaged("a row is malformed"))?;
                let position = wire::record_position(id)
                    .ok_or_else(|| damaged("a row has no record handle"))?;
                let native = NativeId::from_hex(native)
                    .ok_or_else(|| damaged("a row has no native identity"))?;
                let occurrences = u32::try_from(occurrences)
                    .ok()
                    .filter(|count| *count > 0 && *count < u32::MAX)
                    .ok_or_else(|| damaged("a row has no usable occurrence count"))?;
                if codes.len() != sets.len() || values.len() != 8 * valued {
                    return Err(damaged(
                        "a row has another number of states or values than sets",
                    ));
                }
                push(position, &native.0, occurrences)?;
                total_occurrences += u64::from(occurrences);
                let at = (row % BLOCK_ROWS) as usize;
                if at == 0 && row > 0 {
                    flush(sets, first, BLOCK_ROWS as usize)?;
                    first = row;
                }
                for (set, code) in sets.iter_mut().zip(codes.bytes()) {
                    let code = code
                        .checked_sub(b'0')
                        .filter(|code| *code <= 3)
                        .ok_or_else(|| damaged("a state code is not 0 to 3"))?;
                    put_code(&mut set.code_block, at, code);
                    if let Some(index) = set.values {
                        let hex = &values[8 * index..8 * index + 8];
                        let bits = u32::from_str_radix(hex, 16)
                            .map_err(|_| damaged("a value is not 8 hex digits"))?;
                        set.value_block[at * 4..at * 4 + 4].copy_from_slice(&bits.to_le_bytes());
                    }
                }
                if let Some((index, pool, rank, outside)) = slot {
                    if slots.len() >= slot_count || outside > 1 {
                        return Err(damaged("a row holds a slot beyond the work set"));
                    }
                    slots.push((
                        index as usize,
                        Slot {
                            row,
                            pool,
                            rank,
                            outside_candidate: outside == 1,
                        },
                    ));
                }
                read_rows += 1;
            }
            if rows > 0 {
                flush(sets, first, (rows - first) as usize)?;
            }
            Ok(())
        };
        Scope::from_retained(
            SourceKind::Archive,
            source,
            complete,
            &settings,
            worker.budget,
            &mut feed,
        )?
    };
    drop(row_line);
    // The relation is the snapshot's to hold from here on.
    held = held.saturating_add(scope.held_bytes());
    worker.budget.hold(held);
    // The trailer: every digest must be the one recomputed.
    let receipt_digest = format!("{:x}", receipt_hash.finalize());
    if !read_line(&mut reader, &mut line, MAX_PREAMBLE_BYTES, &mut [])? {
        return Err(damaged("it has no trailer").into());
    }
    let trailer: Value =
        serde_json::from_slice(&line).map_err(|_| damaged("the trailer is no JSON object"))?;
    let rows_sha256 = format!("{:x}", rows_hash.finalize());
    let content_sha256_of = format!("{:x}", content.finalize());
    let expected = format!("{PREFIX}{}", &receipt_digest[..32]);
    if trailer["end"]["rows"] != json!(read_rows)
        || trailer["end"]["rows_sha256"] != json!(rows_sha256)
        || trailer["end"]["content_sha256"] != json!(content_sha256_of)
        || trailer["end"]["receipt"] != json!(expected)
        || expected != task.receipt
    {
        return Err(damaged("its digests are not those of its content").into());
    }
    if read_line(&mut reader, &mut line, 1, &mut [])? || !line.is_empty() {
        return Err(damaged("it goes on after its trailer").into());
    }
    drop(reader);
    if scope.occurrences() != total_occurrences || scope.originals() != rows {
        return Err(damaged("the retained relation does not add up").into());
    }

    reopen_sets(
        worker,
        task,
        started,
        shared,
        project,
        rows,
        set_count,
        slot_count,
        header,
        public,
        attached,
        listed,
        sets,
        saved_at,
        recipe_shown,
        entry_share,
        reports,
        on_disk,
        slots,
        entry_patterns,
        content_sha256,
        complete,
        total_occurrences,
        scope,
        content_sha256_of,
    )
}
