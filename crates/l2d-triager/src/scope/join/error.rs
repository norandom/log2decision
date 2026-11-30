//! Why keys were not joined to a scope: the error of a join, its message, and its
//! conversions from and to `L2dError`.

use std::fmt;

use l2d_core::L2dError;

use super::super::OriginalId;

/// Why keys were not joined to a scope.
#[derive(Debug)]
pub enum JoinError {
    /// The artifact was made on another kind of source than the scope is over.
    SourceKind {
        artifact: &'static str,
        scope: &'static str,
    },
    /// The artifact was made on other bytes of the source, or other logs of the store.
    SourceChanged {
        artifact_sha256: String,
        scope_sha256: String,
    },
    /// The artifact was made with another archive entry filter.
    Filters {
        artifact: Vec<String>,
        scope: Vec<String>,
    },
    /// The artifact was made under another reader interpretation.
    Interpretation { detail: String },
    /// The artifact names another source location or store.
    Path { artifact: String, scope: String },
    /// The policy report derived its IDs from another path than the scope was opened
    /// at.
    PolicyPath { report: String, scope: String },
    /// The artifact does not record what its keys were made on.
    Unverified { detail: String },
    /// The producer of the artifact does not accept this kind of scope.
    UnsupportedProducer { detail: String },
    /// The key is of a kind this scope's source does not have.
    KeyKind { key: String, scope: &'static str },
    /// The key names no original of the scope.
    Unknown { key: String },
    /// A second key names an original that an earlier key named.
    Ambiguous { key: String, original: OriginalId },
    /// A record of the artifact contradicts the artifact itself.
    Drift { detail: String },
    /// Memory, disk or the callback failed.
    Failed(L2dError),
}

impl fmt::Display for JoinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            JoinError::SourceKind { artifact, scope } => write!(
                f,
                "the keys were made on a {artifact} and the scope is over a {scope}; nothing \
                 was joined"
            ),
            JoinError::SourceChanged {
                artifact_sha256,
                scope_sha256,
            } => write!(
                f,
                "the keys were made on content with the SHA-256 {artifact_sha256} and the scope \
                 holds {scope_sha256}: the source changed; make the artifact again on this \
                 revision or open the scope on the original one"
            ),
            JoinError::Filters { artifact, scope } => write!(
                f,
                "the keys were made with the entry patterns {artifact:?} and the scope was \
                 opened with {scope:?}; nothing was joined"
            ),
            JoinError::Interpretation { detail } => write!(
                f,
                "the keys were made under another reading of the source ({detail}); open the \
                 scope with the original options or make the artifact again"
            ),
            JoinError::Path { artifact, scope } => write!(
                f,
                "the keys were made on {artifact} and the scope is over {scope}: equal content \
                 at another location is another source; nothing was joined"
            ),
            JoinError::PolicyPath { report, scope } => write!(
                f,
                "the policy report derived its IDs from the source path {report} and the scope \
                 was opened at {scope}; this needs a new producer receipt or a replay with the \
                 original path"
            ),
            JoinError::Unverified { detail } => {
                write!(
                    f,
                    "the keys cannot be verified: {detail}; nothing was joined"
                )
            }
            JoinError::UnsupportedProducer { detail } => f.write_str(detail),
            JoinError::KeyKind { key, scope } => write!(
                f,
                "the key {key} is of a kind a scope over a {scope} does not have; nothing \
                 more was joined"
            ),
            JoinError::Unknown { key } => write!(
                f,
                "the key {key} names no original of the scope; nothing more was joined"
            ),
            JoinError::Ambiguous { key, original } => write!(
                f,
                "the key {key} names the original {}, which an earlier key named; nothing \
                 more was joined",
                original.0
            ),
            JoinError::Drift { detail } => f.write_str(detail),
            JoinError::Failed(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for JoinError {}

impl From<L2dError> for JoinError {
    fn from(error: L2dError) -> Self {
        JoinError::Failed(error)
    }
}

/// An incompatible mapping is a refusal: nothing was joined, and the message says why.
impl From<JoinError> for L2dError {
    fn from(error: JoinError) -> Self {
        match error {
            JoinError::Failed(error) => error,
            other => L2dError::Refused {
                reason: other.to_string(),
            },
        }
    }
}
