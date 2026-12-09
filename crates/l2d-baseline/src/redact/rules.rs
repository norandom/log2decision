//! The confirmed redaction rules (`RedactionRules`): checked, compiled and applied in
//! their order, saved with a mark set, hashed for the revision of a scorer, and applied
//! to a text before it is hashed (`CharHasher::row_redacted`).

use std::borrow::Cow;
use std::path::PathBuf;

use l2d_core::marks::{
    MarkSet, REGEX_DFA_SIZE_LIMIT, REGEX_HELD_BYTES, REGEX_SIZE_LIMIT, check_redactions,
};
use l2d_core::memory::exact;
use l2d_core::{L2dError, MemoryBudget, ProjectPaths, RedactionKind, RedactionRule};
use regex::{NoExpand, Regex, RegexBuilder};
use sha2::{Digest, Sha256};

use crate::hashing::{CharHasher, SparseRow};

use super::candidates::is_token_byte;
use super::{DEFAULT_PLACEHOLDER, ROUTING_PATTERN, RedactionProposal};

// --- Rules ------------------------------------------------------------------------------

/// A rule ready to apply.
#[derive(Debug, Clone)]
enum Compiled {
    Literal,
    Pattern(Box<Regex>),
}

/// Ordered redaction rules, ready to apply (module documentation, "Rules").
#[derive(Debug, Clone)]
pub struct RedactionRules {
    rules: Vec<RedactionRule>,
    compiled: Vec<Compiled>,
}

/// What a rule is counted as in the memory budget.
fn rule_bytes(rule: &RedactionRule) -> u64 {
    let own = (size_of::<RedactionRule>() + rule.fragment.len() + rule.placeholder.len()) as u64;
    match rule.kind {
        RedactionKind::Literal => own,
        RedactionKind::Pattern => own + REGEX_HELD_BYTES,
    }
}

/// Rules are equal when they are the same rules in the same order; the compiled form
/// follows from them.
impl PartialEq for RedactionRules {
    fn eq(&self, other: &Self) -> bool {
        self.rules == other.rules
    }
}

fn compile(pattern: &str) -> Result<Regex, regex::Error> {
    RegexBuilder::new(pattern)
        .size_limit(REGEX_SIZE_LIMIT)
        .dfa_size_limit(REGEX_DFA_SIZE_LIMIT)
        .build()
}

impl RedactionRules {
    /// No rules: every text stays as it is.
    pub fn none() -> Self {
        Self {
            rules: Vec::new(),
            compiled: Vec::new(),
        }
    }

    /// The rules `rules`, in their order (confirmed, edited or added by the analyst,
    /// requirement 16.5).
    ///
    /// - [`L2dError::InvalidInput`]: more than `MAX_REDACTIONS` rules, an empty or too
    ///   long fragment, a too long placeholder, or a pattern that does not compile
    ///   within the size limits; the rule is named by its number.
    /// - [`L2dError::Refused`]: what the rules take ([`RedactionRules::held_bytes`])
    ///   does not fit what `budget` leaves; checked before a pattern is compiled.
    ///
    /// The budget is asked, not changed: the rules are held by whoever keeps them, and
    /// that owner counts [`RedactionRules::held_bytes`] in the budget for as long as it
    /// keeps them (a fit from a mark set holds them for the fit; a scorer counts them in
    /// its own [`held_bytes`](crate::BaselineScorer::held_bytes)).
    pub fn new(rules: Vec<RedactionRule>, budget: &MemoryBudget) -> Result<Self, L2dError> {
        check_redactions(&rules)?;
        let held: u64 = rules.iter().map(rule_bytes).sum();
        if held > budget.left_bytes() {
            return Err(L2dError::Refused {
                reason: format!(
                    "the {} redaction rules take {} ({} for each pattern), but the memory \
                     limit of {} leaves {} beside what is held; nothing was compiled",
                    rules.len(),
                    exact(held),
                    exact(REGEX_HELD_BYTES),
                    exact(budget.limit_bytes()),
                    exact(budget.left_bytes())
                ),
            });
        }
        Self::loaded(rules)
    }

    /// The rules of a saved scorer, compiled without asking a budget: the load counts
    /// them beforehand (`BaselineScorer::load_bytes`, which counts every pattern as
    /// `REGEX_HELD_BYTES`). Errors as [`RedactionRules::new`] for their shape.
    pub(crate) fn loaded(rules: Vec<RedactionRule>) -> Result<Self, L2dError> {
        check_redactions(&rules)?;
        let compiled = rules
            .iter()
            .enumerate()
            .map(|(index, rule)| match rule.kind {
                RedactionKind::Literal => Ok(Compiled::Literal),
                RedactionKind::Pattern => compile(&rule.fragment)
                    .map(|regex| Compiled::Pattern(Box::new(regex)))
                    .map_err(|error| L2dError::InvalidInput {
                        detail: format!(
                            "redaction rule {} is a pattern that cannot be used: {error}",
                            index + 1
                        ),
                    }),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { rules, compiled })
    }

    /// The proposals the analyst confirmed, as literal rules with
    /// [`DEFAULT_PLACEHOLDER`]: the longest fragment first, then by bytes, each once.
    /// Errors as [`RedactionRules::new`].
    pub fn confirmed<'p>(
        proposals: impl IntoIterator<Item = &'p RedactionProposal>,
        budget: &MemoryBudget,
    ) -> Result<Self, L2dError> {
        let mut fragments: Vec<&str> = proposals
            .into_iter()
            .map(|proposal| proposal.fragment.as_str())
            .collect();
        fragments.sort_by(|a, b| b.len().cmp(&a.len()).then(a.cmp(b)));
        fragments.dedup();
        Self::new(
            fragments
                .into_iter()
                .map(|fragment| RedactionRule {
                    kind: RedactionKind::Literal,
                    fragment: fragment.to_string(),
                    placeholder: DEFAULT_PLACEHOLDER.to_string(),
                })
                .collect(),
            budget,
        )
    }

    /// The rule of the routing option `strip` of requirement 2.6: [`ROUTING_PATTERN`]
    /// replaced by nothing. With it, the plain feature rule gives the rows of
    /// [`RoutingMode::Strip`](crate::RoutingMode::Strip).
    pub fn routing_rule() -> RedactionRule {
        RedactionRule {
            kind: RedactionKind::Pattern,
            fragment: ROUTING_PATTERN.to_string(),
            placeholder: String::new(),
        }
    }

    /// The rules of [`RedactionRules::routing_rule`] alone. It holds one compiled
    /// pattern ([`RedactionRules::held_bytes`]), checked against `budget` before it is
    /// compiled, as [`RedactionRules::new`] checks.
    pub fn routing(budget: &MemoryBudget) -> Result<Self, L2dError> {
        Self::new(vec![Self::routing_rule()], budget)
    }

    /// The rules kept with the mark set `marks`. Errors as [`RedactionRules::new`].
    pub fn of_mark_set(marks: &MarkSet, budget: &MemoryBudget) -> Result<Self, L2dError> {
        Self::new(marks.redactions().to_vec(), budget)
    }

    /// Keeps these rules with `marks` and saves it ([`MarkSet::save`]), so that they
    /// are part of the mark set from now on. On an error `marks` keeps the rules it had.
    pub fn save_with(
        &self,
        marks: &mut MarkSet,
        paths: &ProjectPaths,
        budget: &MemoryBudget,
    ) -> Result<PathBuf, L2dError> {
        let before = marks.redactions().to_vec();
        marks.set_redactions(self.rules.clone())?;
        let saved = marks.save(paths, budget);
        if saved.is_err() {
            marks.set_redactions(before)?;
        }
        saved
    }

    /// The rules, in order.
    pub fn rules(&self) -> &[RedactionRule] {
        &self.rules
    }

    /// Whether there are no rules.
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// The most bytes a text of `bytes` bytes can have after the rules, rule by rule: a
    /// literal rule whose placeholder is longer than its fragment replaces at most
    /// `bytes / fragment` occurrences; a pattern rule with a placeholder may match the
    /// empty text at every position, so it adds at most `(bytes + 1) x placeholder`; a
    /// rule whose placeholder is not longer than what it replaces adds nothing. Equal to
    /// `bytes` for no rules and for the rules of confirmed proposals (one-byte
    /// placeholders). Saturates.
    pub fn redacted_bound(&self, bytes: u64) -> u64 {
        self.rules.iter().fold(bytes, |bytes, rule| {
            let placeholder = rule.placeholder.len() as u64;
            match rule.kind {
                RedactionKind::Literal => {
                    let fragment = rule.fragment.len() as u64;
                    if placeholder <= fragment {
                        bytes
                    } else {
                        bytes.saturating_add(
                            (bytes / fragment).saturating_mul(placeholder - fragment),
                        )
                    }
                }
                RedactionKind::Pattern if placeholder == 0 => bytes,
                RedactionKind::Pattern => {
                    bytes.saturating_add(bytes.saturating_add(1).saturating_mul(placeholder))
                }
            }
        })
    }

    /// What the rules are counted as in the memory budget: their text, and
    /// `REGEX_HELD_BYTES` for every compiled pattern.
    pub fn held_bytes(&self) -> u64 {
        self.rules.iter().map(rule_bytes).sum()
    }

    /// `text` after every rule in order; borrowed when no rule changed it.
    pub fn apply<'t>(&self, text: &'t str) -> Cow<'t, str> {
        let mut current = Cow::Borrowed(text);
        for (rule, compiled) in self.rules.iter().zip(&self.compiled) {
            let replaced = match compiled {
                Compiled::Literal => replace_literal(&current, &rule.fragment, &rule.placeholder),
                Compiled::Pattern(regex) => {
                    match regex.replace_all(&current, NoExpand(&rule.placeholder)) {
                        Cow::Borrowed(_) => None,
                        Cow::Owned(replaced) => Some(replaced),
                    }
                }
            };
            if let Some(replaced) = replaced {
                current = Cow::Owned(replaced);
            }
        }
        current
    }

    /// The SHA-256, in lower-case hexadecimal, of the rules: a tag, the number of
    /// rules, and for each its kind (0 literal, 1 pattern), its fragment and its
    /// placeholder, each with its length (32-bit little-endian). Equal for equal rules
    /// in equal order, different when any of them differs.
    pub fn content_sha256(&self) -> String {
        let mut hash = Sha256::new();
        hash.update(b"l2d-redaction-rules\0");
        hash.update((self.rules.len() as u32).to_le_bytes());
        for rule in &self.rules {
            hash.update([match rule.kind {
                RedactionKind::Literal => 0u8,
                RedactionKind::Pattern => 1u8,
            }]);
            for part in [&rule.fragment, &rule.placeholder] {
                hash.update((part.len() as u32).to_le_bytes());
                hash.update(part.as_bytes());
            }
        }
        format!("{:x}", hash.finalize())
    }
}

/// `text` with every occurrence of `fragment` that does not continue a token replaced
/// by `placeholder`; `None` when there is none.
fn replace_literal(text: &str, fragment: &str, placeholder: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let wanted = fragment.as_bytes();
    let (Some(&first), Some(&last)) = (wanted.first(), wanted.last()) else {
        return None;
    };
    let (open_start, open_end) = (is_token_byte(first), is_token_byte(last));
    let mut out: Option<String> = None;
    let mut copied = 0;
    let mut from = 0;
    while let Some(found) = text[from..].find(fragment) {
        let at = from + found;
        let end = at + wanted.len();
        let starts = !open_start || at == 0 || !is_token_byte(bytes[at - 1]);
        let ends = !open_end || end == bytes.len() || !is_token_byte(bytes[end]);
        if starts && ends {
            let replaced = out.get_or_insert_with(|| String::with_capacity(text.len()));
            replaced.push_str(&text[copied..at]);
            replaced.push_str(placeholder);
            copied = end;
            from = end;
        } else {
            from = at + text[at..].chars().next().map_or(1, char::len_utf8);
        }
    }
    out.map(|mut replaced| {
        replaced.push_str(&text[copied..]);
        replaced
    })
}

impl CharHasher {
    /// The feature row of `text` after `rules` (requirement 16.7): the rules apply to
    /// the whole text first, then the routing mode splits what they left, as
    /// [`CharHasher::row`] does. The same call at fitting and at scoring gives the same
    /// row for the same text.
    pub fn row_redacted(&self, text: &str, rules: &RedactionRules) -> SparseRow {
        self.row(&rules.apply(text))
    }
}
