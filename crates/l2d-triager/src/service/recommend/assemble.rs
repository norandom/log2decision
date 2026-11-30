//! Making a batch: the share it holds and the complete result of the records whose
//! excerpts the allowance covers and that fit the response limit.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::super::membership::States;
use super::super::ops::SCAN_FIXED_BYTES;
use super::super::wire::{self, MAX_EXCERPT_BYTES, PAYLOAD_TRANSPORT_BYTES};

/// What making a batch of at most `limit` records holds: a block of the scope's
/// states, per record its position, its excerpt as it was read and as the result
/// carries it, the result and its serialized forms, and for a batch with excerpts the
/// read of the source.
pub(super) fn making_share(limit: usize, excerpts: bool) -> u64 {
    States::BLOCK_BYTES as u64
        + limit as u64 * (16 + 2 * (MAX_EXCERPT_BYTES as u64 + 96))
        + 6 * PAYLOAD_TRANSPORT_BYTES as u64
        + if excerpts { SCAN_FIXED_BYTES } else { 0 }
}

/// A batch as it will be issued: the records that fit, and the complete result.
pub(super) struct Assembled {
    pub(super) positions: Vec<u64>,
    /// The row of the last record issued.
    pub(super) last_row: u64,
    pub(super) input_sha256: String,
    /// The excerpt bytes the result shows.
    pub(super) disclosed: u64,
    pub(super) result: String,
}

/// Builds the complete result of a batch: the first of the `wanted` records (their
/// positions and rows, with `texts` their excerpts) whose excerpts the `allowance`
/// covers and with which the result, every field of it included, fits the response
/// limit. `frame` holds the fields that do not depend on the records, `cost` and
/// `disclosure` among them. `None` when not even the first record fits.
pub(super) fn assemble(
    mut frame: Value,
    wanted: &[(u64, u64)],
    texts: &[Option<(String, bool)>],
    allowance: Option<u64>,
    issued_before: u64,
    members: u64,
) -> Option<Assembled> {
    let left = allowance.unwrap_or(u64::MAX);
    let mut records = Vec::with_capacity(wanted.len());
    let mut sizes = Vec::with_capacity(wanted.len());
    let (mut disclosed, mut by_allowance, mut by_bytes) = (0u64, false, false);
    // Records are taken while they can fit beside the fields known so far, so that
    // no result far beyond the limit is ever built; the loop below settles the rest.
    let mut used = wire::transport_bytes(&frame.to_string());
    for (at, (position, _)) in wanted.iter().enumerate() {
        let mut record = json!({"id": wire::record_id(*position)});
        let mut bytes = 0u64;
        if let Some((text, cut)) = texts.get(at).and_then(Option::as_ref) {
            bytes = text.len() as u64;
            if disclosed + bytes > left {
                by_allowance = true;
                break;
            }
            record["excerpt"] = json!(text);
            if *cut {
                record["excerpt_clipped"] = json!(true);
            }
        }
        let written = record.to_string();
        let transport = 2 * (written.len() + 1) + wire::escape_bytes(&written);
        if used + transport > PAYLOAD_TRANSPORT_BYTES {
            by_bytes = true;
            break;
        }
        used += transport;
        disclosed += bytes;
        sizes.push(bytes);
        records.push(record);
    }
    let taken = records.len();
    frame["records"] = Value::Array(records);
    let mut count = taken;
    // Records are dropped from the end until the result that states them fits.
    loop {
        if count == 0 {
            return None;
        }
        let mut hash = Sha256::new();
        let mut clipped = false;
        for (at, (position, _)) in wanted[..count].iter().enumerate() {
            hash.update(position.to_le_bytes());
            if let Some((text, cut)) = texts.get(at).and_then(Option::as_ref) {
                hash.update((text.len() as u64).to_le_bytes());
                hash.update(text.as_bytes());
                clipped |= *cut;
            }
        }
        let input_sha256 = format!("{:x}", hash.finalize());
        let disclosed: u64 = sizes[..count].iter().sum();
        let run_total = issued_before + count as u64;
        frame["input_sha256"] = json!(input_sha256);
        frame["issued"] = json!({
            "this_batch": count,
            "run_total": run_total,
            "scope_members": members,
            "not_issued": members.saturating_sub(run_total),
            "batch_index": frame["batch_index"].clone(),
        });
        frame["clipping"] = json!({
            "clipped": clipped || by_bytes || by_allowance,
            "rows_by_bytes": by_bytes,
            "rows_by_allowance": by_allowance,
            "fields": if clipped { json!(["records.excerpt"]) } else { json!([]) },
        });
        frame["disclosure"]["excerpt_bytes"] = json!(disclosed);
        if let Some(left) = allowance {
            frame["disclosure"]["remaining_evidence_bytes"] = json!(left - disclosed);
        }
        frame["cost"]["genai_rows_issued"] = json!(count);
        frame["cost"]["output"] = json!(count);
        let result = wire::settle_response_bytes(&mut frame, &|written| written);
        if wire::transport_bytes(&result) <= PAYLOAD_TRANSPORT_BYTES {
            return Some(Assembled {
                positions: wanted[..count]
                    .iter()
                    .map(|(position, _)| *position)
                    .collect(),
                last_row: wanted[count - 1].1,
                input_sha256,
                disclosed,
                result,
            });
        }
        drop(result);
        by_bytes = true;
        count -= 1;
        if let Some(records) = frame["records"].as_array_mut() {
            records.truncate(count);
        }
    }
}
