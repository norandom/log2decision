//! How texts are grouped: the tokens of a text, the discovery masks and the outcome
//! signature taken from them, character trigrams, the similarity of two token lists,
//! and the support counts of the distinct texts and reviews of a group.

use crate::L2dError;
use crate::selections::ReviewState;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

use super::{DiscoveryMasks, PatternCounts, PatternEngine, checked, fail};

// Every punctuation and whitespace character is a token, preserving byte-level
// distinctions. Alphanumeric runs form words; no Unicode/case normalization.
pub(super) fn tokens(text: &str) -> Vec<String> {
    let mut result = Vec::new();
    let mut word = String::new();
    for c in text.chars() {
        if c.is_alphanumeric() {
            word.push(c);
        } else {
            if !word.is_empty() {
                result.push(std::mem::take(&mut word));
            }
            result.push(c.to_string());
        }
    }
    if !word.is_empty() {
        result.push(word);
    }
    result
}
pub(super) fn masked(text: &str, masks: &DiscoveryMasks) -> Vec<String> {
    let mut t = tokens(text);
    for i in 2..t.len() {
        if t[i - 1] == "="
            && masks.keys.contains(&t[i - 2])
            && t[i].chars().all(char::is_alphanumeric)
        {
            t[i] = "<*>".into();
        }
    }
    t
}
pub(super) fn protected(text: &str) -> Vec<String> {
    let t = tokens(text);
    let mut result = Vec::new();
    for (i, token) in t.iter().enumerate() {
        let lower = token.to_lowercase();
        if [
            "not",
            "no",
            "never",
            "without",
            "failed",
            "failure",
            "succeeded",
            "success",
            "error",
            "denied",
            "permitted",
            "accepted",
            "rejected",
            "revoked",
            "true",
            "false",
        ]
        .contains(&lower.as_str())
            || (i >= 2
                && t[i - 1] == "="
                && ["status", "code", "rc", "result", "outcome"].contains(&t[i - 2].as_str()))
        {
            result.push(token.clone());
        }
    }
    result
}
/// Exact Unicode character trigrams shared by lexical discovery and exploration.
pub fn character_trigrams(text: &str) -> BTreeSet<[char; 3]> {
    let chars: Vec<_> = text.chars().collect();
    chars.windows(3).map(|w| [w[0], w[1], w[2]]).collect()
}
pub(super) fn similarity(engine: PatternEngine, a: &[String], b: &[String]) -> u16 {
    match engine {
        PatternEngine::DrainStyle => {
            // Fixed-depth route: token count then first token. Candidate leaves are capped
            // by max_patterns; no corpus-sized pair matrix or eviction.
            if a.len() != b.len() || a.first() != b.first() {
                return 0;
            }
            // Whitespace/punctuation must match; only word tokens may generalize.
            if a.iter().zip(b).any(|(x, y)| {
                x != y
                    && ((x != "<*>" && !x.chars().all(char::is_alphanumeric))
                        || (y != "<*>" && !y.chars().all(char::is_alphanumeric)))
            }) {
                return 0;
            }
            let pairs: Vec<_> = a
                .iter()
                .zip(b)
                .filter(|(x, _)| !x.chars().all(char::is_whitespace))
                .collect();
            if pairs.is_empty() {
                return if a == b { 1000 } else { 0 };
            }
            (pairs
                .iter()
                .filter(|(x, y)| x == y || x.as_str() == "<*>" || y.as_str() == "<*>")
                .count()
                * 1000
                / pairs.len()) as u16
        }
        PatternEngine::CharacterTrigram => {
            let aa = a.concat();
            let bb = b.concat();
            if aa == bb {
                return 1000;
            }
            let aa = character_trigrams(&aa);
            let bb = character_trigrams(&bb);
            let union = aa.union(&bb).count();
            (aa.intersection(&bb).count() * 1000)
                .checked_div(union)
                .unwrap_or(0) as u16
        }
    }
}
#[derive(Default)]
pub(super) struct Support {
    pub(super) seen: BTreeMap<[u8; 32], (Option<usize>, u8)>,
}
impl Support {
    pub(super) fn add(
        &mut self,
        text: &str,
        group: Option<usize>,
        review: Option<ReviewState>,
        counts: &mut PatternCounts,
        occ: u64,
    ) -> Result<(), L2dError> {
        counts.members = checked(counts.members, 1)?;
        counts.occurrences = checked(counts.occurrences, occ)?;
        let key: [u8; 32] = Sha256::digest(text.as_bytes()).into();
        let bit = match review {
            None => 0,
            Some(ReviewState::Good) => 1,
            Some(ReviewState::Bad) => 2,
            Some(ReviewState::Unresolved) => 4,
            Some(ReviewState::Conflict) => 8,
        };
        let old = self.seen.get(&key).copied();
        if old.is_some_and(|(g, _)| g != group) {
            return Err(fail("identical text assigned to different patterns"));
        }
        if old.is_none() {
            counts.distinct_texts += 1;
        }
        let previous = old.map_or(0, |(_, bits)| bits);
        let bits = previous | bit;
        if previous & 11 == 0 && bits & 11 != 0 {
            counts.reviewed_texts += 1;
        }
        if previous & 1 == 0 && bits & 1 != 0 {
            counts.reviewed_good_texts += 1;
        }
        if previous & 2 == 0 && bits & 2 != 0 {
            counts.reviewed_bad_texts += 1;
        }
        if previous & 4 == 0 && bits & 4 != 0 {
            counts.unresolved_texts += 1;
        }
        let conflict = |v: u8| v & 8 != 0 || v & 3 == 3;
        if !conflict(previous) && conflict(bits) {
            counts.conflicting_texts += 1;
        }
        self.seen.insert(key, (group, bits));
        Ok(())
    }
}
