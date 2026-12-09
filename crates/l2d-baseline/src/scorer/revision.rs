//! The revision of a model ("Revision" in the module documentation): hashed piece by
//! piece over the settings, the weights and the bias; and the weights as pieces of
//! `weights.bin`, written, or read straight into their final form and handed to the
//! hash as they pass.

use std::fs;
use std::io::{Read, Write};
use std::path::Path;

use l2d_core::L2dError;
use sha2::{Digest, Sha256};

use crate::hashing::RoutingMode;
use crate::markscore::MarkSetOrigin;
use crate::redact::RedactionRules;

use super::directory::{io_failure, not_a_scorer};
use super::{BaselineSettings, WEIGHTS_FILE, rules_revision_bytes};

/// Characters of the revision that are kept.
const REVISION_CHARS: usize = 40;
/// First bytes of the hashed content; changes when the hashed layout changes.
const REVISION_DOMAIN: &[u8] = b"l2d-baseline-scorer/1\n";

/// First bytes of the part of the revision that a scorer with rules or marks adds.
pub(super) const REVISION_RULES_DOMAIN: &[u8] = b"l2d-baseline-rules/1\n";

/// Computes the revision of a model piece by piece, so that the weights never have to
/// exist a second time as bytes: see "Revision" in the module documentation.
pub(super) struct RevisionHasher(Sha256);

impl RevisionHasher {
    /// Starts with everything that comes before the weights.
    pub(super) fn new(settings: &BaselineSettings, dimension: u64) -> Self {
        let mut hash = Sha256::new();
        hash.update(REVISION_DOMAIN);
        hash.update(settings.buckets.to_le_bytes());
        hash.update([settings.ngram_max, routing_code(settings.routing)]);
        hash.update(settings.l2.to_bits().to_le_bytes());
        hash.update(settings.max_iter.to_le_bytes());
        hash.update(settings.tolerance.to_bits().to_le_bytes());
        hash.update(dimension.to_le_bytes());
        Self(hash)
    }

    /// The next bytes of the weights, as they are in `weights.bin`.
    fn weight_bytes(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }

    /// Ends with the bias, and the rules and marks of a scorer that has them
    /// ([`rules_revision_bytes`]), and returns the revision.
    pub(super) fn finish(mut self, bias: f64, rules: Option<&[u8]>) -> String {
        self.0.update(bias.to_bits().to_le_bytes());
        if let Some(rules) = rules {
            self.0.update(rules);
        }
        let mut revision: String = self
            .0
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        revision.truncate(REVISION_CHARS);
        revision
    }
}

/// How many weights are turned into bytes, or read, at a time: 64 KiB.
const WEIGHTS_AT_A_TIME: usize = 8 * 1024;

/// Hands the bytes of `weights` (little-endian doubles, as in `weights.bin`) to `take`
/// in pieces of at most [`WEIGHTS_AT_A_TIME`] weights.
fn weight_pieces<E>(
    weights: &[f64],
    mut take: impl FnMut(&[u8]) -> Result<(), E>,
) -> Result<(), E> {
    let mut piece = [0_u8; WEIGHTS_AT_A_TIME * 8];
    for weights in weights.chunks(WEIGHTS_AT_A_TIME) {
        for (bytes, weight) in piece.as_chunks_mut::<8>().0.iter_mut().zip(weights) {
            *bytes = weight.to_bits().to_le_bytes();
        }
        take(&piece[..weights.len() * 8])?;
    }
    Ok(())
}

/// The revision of a model.
pub(super) fn revision_of(
    settings: &BaselineSettings,
    weights: &[f64],
    bias: f64,
    rules: &RedactionRules,
    origin: Option<&MarkSetOrigin>,
) -> String {
    let mut hash = RevisionHasher::new(settings, weights.len() as u64);
    let _ = weight_pieces(weights, |bytes| {
        hash.weight_bytes(bytes);
        Ok::<(), std::convert::Infallible>(())
    });
    hash.finish(bias, rules_revision_bytes(rules, origin).as_deref())
}

fn routing_code(routing: RoutingMode) -> u8 {
    match routing {
        RoutingMode::Keep => 0,
        RoutingMode::Strip => 1,
        RoutingMode::Isolate => 2,
    }
}

/// Writes `weights.bin`: the weights piece by piece, never as a second copy in memory.
pub(super) fn write_weights(path: &Path, weights: &[f64]) -> Result<(), L2dError> {
    let failed = |error: std::io::Error| io_failure("writing", path, &error);
    let mut file = fs::File::create(path).map_err(failed)?;
    weight_pieces(weights, |bytes| file.write_all(bytes)).map_err(failed)?;
    file.sync_all().map_err(failed)
}

/// Reads `weights.bin` of `dimension` weights straight into their final form, in
/// pieces of [`WEIGHTS_AT_A_TIME`] weights that are also handed to `hash`. A file of
/// another length is refused.
pub(super) fn read_weights(
    dir: &Path,
    dimension: usize,
    hash: &mut RevisionHasher,
) -> Result<Vec<f64>, L2dError> {
    let path = dir.join(WEIGHTS_FILE);
    let mut file = fs::File::open(&path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            L2dError::Missing {
                item: format!("baseline scorer file {WEIGHTS_FILE}"),
                expected_at: path.clone(),
            }
        } else {
            io_failure("reading", &path, &error)
        }
    })?;
    let wrong_length = || {
        not_a_scorer(
            dir,
            format!(
                "{WEIGHTS_FILE} does not hold exactly the {} bytes of dimension {dimension}",
                dimension * 8
            ),
        )
    };
    let failed = |error: std::io::Error| match error.kind() {
        std::io::ErrorKind::UnexpectedEof => wrong_length(),
        _ => io_failure("reading", &path, &error),
    };
    let mut weights = Vec::with_capacity(dimension);
    let mut piece = [0_u8; WEIGHTS_AT_A_TIME * 8];
    while weights.len() < dimension {
        let bytes = &mut piece[..(dimension - weights.len()).min(WEIGHTS_AT_A_TIME) * 8];
        file.read_exact(bytes).map_err(failed)?;
        hash.weight_bytes(bytes);
        weights.extend(
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|bits| f64::from_bits(u64::from_le_bytes(*bits))),
        );
    }
    match file.read(&mut piece[..1]) {
        Ok(0) => Ok(weights),
        Ok(_) => Err(wrong_length()),
        Err(error) => Err(io_failure("reading", &path, &error)),
    }
}
