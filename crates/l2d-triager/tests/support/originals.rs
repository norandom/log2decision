//! The independent oracle: the distinct originals of an archive's lines, their record
//! IDs, and the top `k` of them by score.

use super::*;

#[derive(Debug, Clone, PartialEq)]
pub struct Orig {
    pub position: u64,
    pub entry: String,
    pub line: u64,
    pub text: String,
    pub occurrences: u64,
}

impl Orig {
    pub fn id(&self) -> String {
        record_id(self.position)
    }
}

pub fn record_id(position: u64) -> String {
    format!("r-{position:016x}")
}

/// One line of a registered membership file: a JSON object with the record handle
/// and its state, and a line feed.
pub fn membership_line(id: &str, state: &str) -> String {
    format!("{}\n", json!({"id": id, "state": state}))
}

/// The distinct originals of the entries whose name ends in one of `suffixes`, by
/// first position, computed without any code of the product beyond the packing of a
/// position.
pub fn oracle(entries: &[(String, Vec<String>)], suffix: &str) -> Vec<Orig> {
    let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
    let mut originals: Vec<Orig> = Vec::new();
    for (index, (name, lines)) in entries.iter().enumerate() {
        if !name.ends_with(suffix) {
            continue;
        }
        for (line, text) in lines.iter().enumerate() {
            match seen.get(text.as_str()) {
                Some(&at) => originals[at].occurrences += 1,
                None => {
                    seen.insert(text, originals.len());
                    originals.push(Orig {
                        position: ArchivePosition {
                            entry: index as u32,
                            line: line as u64 + 1,
                        }
                        .pack(),
                        entry: name.clone(),
                        line: line as u64 + 1,
                        text: text.clone(),
                        occurrences: 1,
                    });
                }
            }
        }
    }
    originals.sort_by_key(|original| original.position);
    originals
}

/// The top `k` of `among` by score, the lower record ID first among equal scores.
pub fn top_k(among: &[Orig], k: usize) -> Vec<Orig> {
    let mut ranked: Vec<&Orig> = among.iter().collect();
    ranked.sort_by(|a, b| {
        score_of(&b.text)
            .total_cmp(&score_of(&a.text))
            .then(a.position.cmp(&b.position))
    });
    let mut top: Vec<Orig> = ranked.into_iter().take(k).cloned().collect();
    top.sort_by_key(|original| original.position);
    top
}

pub fn occurrences(originals: &[Orig]) -> u64 {
    originals.iter().map(|original| original.occurrences).sum()
}

pub fn ids(originals: &[Orig]) -> Vec<String> {
    originals.iter().map(Orig::id).collect()
}
