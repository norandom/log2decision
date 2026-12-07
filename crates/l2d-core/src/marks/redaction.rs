//! Redaction rules: how a rule finds what it replaces, the rule itself, and the check
//! of their shape before a mark set keeps them.

use serde::{Deserialize, Serialize};

use crate::error::L2dError;

use super::{MAX_PATTERN_BYTES, MAX_PLACEHOLDER_BYTES, MAX_REDACTIONS};

/// How a redaction rule finds what it replaces (task 1.22).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RedactionKind {
    /// The fragment as text, where it does not continue a token on either side
    /// (`l2d_baseline::redact` states the rule).
    Literal,
    /// The fragment is a regular expression (the syntax of the `regex` crate).
    Pattern,
}

/// One confirmed, edited or added redaction (requirement 16.5): what is replaced, and
/// by what. The rules of a mark set are kept in order; `l2d_baseline::redact` applies
/// them and states what they do. This crate keeps them with the mark set and checks
/// only their shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedactionRule {
    pub kind: RedactionKind,
    /// The text or the pattern: 1 to [`MAX_PATTERN_BYTES`] bytes.
    pub fragment: String,
    /// What replaces it: at most [`MAX_PLACEHOLDER_BYTES`] bytes (empty deletes it).
    pub placeholder: String,
}

/// Checks the shape of redaction rules: at most [`MAX_REDACTIONS`], each with a
/// fragment of 1 to [`MAX_PATTERN_BYTES`] bytes and a placeholder of at most
/// [`MAX_PLACEHOLDER_BYTES`]. Whether a pattern compiles is checked where the rules are
/// applied (`l2d_baseline::redact`). [`L2dError::InvalidInput`] naming the first rule
/// that does not fit.
pub fn check_redactions(rules: &[RedactionRule]) -> Result<(), L2dError> {
    if rules.len() > MAX_REDACTIONS {
        return Err(L2dError::InvalidInput {
            detail: format!(
                "{} redaction rules were given; a mark set keeps at most {MAX_REDACTIONS}",
                rules.len()
            ),
        });
    }
    for (index, rule) in rules.iter().enumerate() {
        let number = index + 1;
        if rule.fragment.is_empty() || rule.fragment.len() > MAX_PATTERN_BYTES {
            return Err(L2dError::InvalidInput {
                detail: format!(
                    "redaction rule {number} has a fragment of {} bytes; it must have 1 to \
                     {MAX_PATTERN_BYTES}",
                    rule.fragment.len()
                ),
            });
        }
        if rule.placeholder.len() > MAX_PLACEHOLDER_BYTES {
            return Err(L2dError::InvalidInput {
                detail: format!(
                    "redaction rule {number} has a placeholder of {} bytes; it may have at \
                     most {MAX_PLACEHOLDER_BYTES}",
                    rule.placeholder.len()
                ),
            });
        }
    }
    Ok(())
}
