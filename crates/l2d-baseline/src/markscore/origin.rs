//! The mark sets a score was fitted from, as they were then (`MarkSetOrigin`): each
//! mark set with the bytes of its file and its SHA-256, and what the fit took of the
//! logs.

use l2d_core::marks::MarkSet;

use crate::redact::marks_bytes;

use super::{MarkFitCounts, OtherClass};

/// The mark sets a score was fitted from, as they were then, and what the fit took of
/// the logs. Saved with the score as copies of the mark-set files; their SHA-256 are
/// part of the score's revision.
#[derive(Debug, Clone)]
pub struct MarkSetOrigin {
    marks: MarkSet,
    marks_file: Vec<u8>,
    marks_sha256: String,
    other: Option<(MarkSet, Vec<u8>, String)>,
    counts: MarkFitCounts,
}

impl PartialEq for MarkSetOrigin {
    fn eq(&self, other: &Self) -> bool {
        // These immutable, validated JSON copies cover every mark-set field and are
        // already retained for the scorer's revision. Comparing them never reads disk.
        self.marks_file == other.marks_file
            && self.marks_sha256 == other.marks_sha256
            && self.other.as_ref().map(|(_, bytes, hash)| (bytes, hash))
                == other.other.as_ref().map(|(_, bytes, hash)| (bytes, hash))
            && self.counts == other.counts
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    l2d_core::input::content_sha256(bytes)
}

impl MarkSetOrigin {
    /// The origin of a score: the mark set and the bytes of its file, the mark set of the
    /// other label with its bytes when there was one, and the counts.
    pub(crate) fn new(
        marks: MarkSet,
        marks_file: Vec<u8>,
        other: Option<(MarkSet, Vec<u8>)>,
        counts: MarkFitCounts,
    ) -> Self {
        let marks_sha256 = sha256_hex(&marks_file);
        let other = other.map(|(set, bytes)| {
            let sha256 = sha256_hex(&bytes);
            (set, bytes, sha256)
        });
        Self {
            marks,
            marks_file,
            marks_sha256,
            other,
            counts,
        }
    }

    /// The mark set, with its de-selections and rules.
    pub fn marks(&self) -> &MarkSet {
        &self.marks
    }

    /// The mark set's file as it is kept with the score.
    pub fn marks_file(&self) -> &[u8] {
        &self.marks_file
    }

    /// SHA-256 of [`MarkSetOrigin::marks_file`].
    pub fn marks_sha256(&self) -> &str {
        &self.marks_sha256
    }

    /// The mark set of the other label; `None` when the score was fitted against the
    /// unmarked logs.
    pub fn other(&self) -> Option<&MarkSet> {
        self.other.as_ref().map(|(set, _, _)| set)
    }

    pub fn other_file(&self) -> Option<&[u8]> {
        self.other.as_ref().map(|(_, bytes, _)| bytes.as_slice())
    }

    pub fn other_sha256(&self) -> Option<&str> {
        self.other.as_ref().map(|(_, _, sha256)| sha256.as_str())
    }

    /// What the score was fitted against.
    pub fn other_class(&self) -> OtherClass {
        match self.other() {
            None => OtherClass::Unmarked,
            Some(other) => OtherClass::MarkSet {
                name: other.name().to_string(),
            },
        }
    }

    pub fn counts(&self) -> &MarkFitCounts {
        &self.counts
    }

    /// What the origin takes in memory: the mark sets twice (as parsed and as bytes).
    pub fn held_bytes(&self) -> u64 {
        let set = |set: &MarkSet, bytes: &[u8]| 2 * bytes.len() as u64 + marks_bytes(set);
        set(&self.marks, &self.marks_file)
            + self
                .other
                .as_ref()
                .map_or(0, |(other, bytes, _)| set(other, bytes))
    }
}
