//! Why a store operation did not happen (`StoreError`), with the texts of its messages,
//! and what it is as an error of `l2d-core`.

use std::path::PathBuf;

use l2d_core::{EncoderIdentity, L2dError};

use crate::{MAX_NAME_BYTES, SCHEMA_VERSION};

/// Why a store operation did not happen.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum StoreError {
    /// The vectors given are from another encoder than the store's (requirement 5.6).
    #[error(
        "the store holds vectors of the encoder {}, but the vectors given are from the \
         encoder {}; vectors of different encoder identities are never stored together or \
         compared",
        describe(.store),
        describe(.given)
    )]
    IdentityMismatch {
        store: EncoderIdentity,
        given: EncoderIdentity,
    },
    /// The vectors given were made under another release of the AMD runtime than the
    /// store's, or one of the two has no release (task 2.7). `store_format` is the
    /// format of the store's file: a store of format 1 was written before releases were
    /// recorded, and the message says so.
    #[error("{}", release_mismatch(.store, .given, *.store_format))]
    ReleaseMismatch {
        store: Option<String>,
        given: Option<String>,
        store_format: u32,
    },
    /// There is no store of that name.
    #[error("missing store {name}: expected at {}", .expected_at.display())]
    Missing { name: String, expected_at: PathBuf },
    /// A store, or some other file, of that name is there already.
    #[error(
        "the store {name} cannot be created: {} exists already and was left unchanged",
        .at.display()
    )]
    Exists { name: String, at: PathBuf },
    /// The name cannot be a store name.
    #[error(
        "a store name must be 1 to {MAX_NAME_BYTES} letters, digits, '.', '_' or '-' and \
         must not start with a dot; '{name}' is not"
    )]
    InvalidName { name: String },
    /// The encoder identity cannot be one.
    #[error("unusable encoder identity: {detail}")]
    InvalidIdentity { detail: String },
    /// The frame is not a store rows frame, or one of its rows cannot be stored.
    #[error("not store rows: {detail}")]
    InvalidRows { detail: String },
    /// The search cannot be one: an empty phrase, a query vector of another length.
    #[error("not a search: {detail}")]
    InvalidQuery { detail: String },
    /// The memory budget does not allow the operation, or could not be observed.
    #[error("{0}")]
    Memory(L2dError),
    /// The database or the file system failed; the underlying message is included.
    #[error("the store failed: {detail}")]
    Failed { detail: String },
}

pub(super) fn describe(identity: &EncoderIdentity) -> String {
    format!(
        "'{}' (revision {}, dimension {})",
        identity.name, identity.revision, identity.dimension
    )
}

pub(super) fn describe_release(release: &Option<String>) -> String {
    match release {
        Some(release) => format!("the AMD runtime release {release}"),
        None => "no recorded AMD runtime release".to_string(),
    }
}

/// The message of [`StoreError::ReleaseMismatch`].
fn release_mismatch(store: &Option<String>, given: &Option<String>, store_format: u32) -> String {
    const WAY_OUT: &str = "the AMD runtime compiles the model per release and the vectors \
                           differ between releases, so vectors of different releases are never \
                           stored together or compared; encode the logs again under one \
                           release, into a new store";
    match (store, given) {
        (None, Some(given)) if store_format < SCHEMA_VERSION => format!(
            "the store is of format {store_format}, written before the AMD runtime release of \
             a store's vectors was recorded, so nothing says under which release, if any, its \
             vectors were made; the vectors given were made under the AMD runtime release \
             {given}; {WAY_OUT}"
        ),
        _ => format!(
            "the store holds vectors made under {}, but the vectors given were made under {}; \
             {WAY_OUT}",
            describe_release(store),
            describe_release(given)
        ),
    }
}

impl From<StoreError> for L2dError {
    fn from(error: StoreError) -> Self {
        match error {
            StoreError::Missing { name, expected_at } => L2dError::Missing {
                item: format!("store {name}"),
                expected_at,
            },
            StoreError::IdentityMismatch { .. }
            | StoreError::ReleaseMismatch { .. }
            | StoreError::Exists { .. } => L2dError::Refused {
                reason: error.to_string(),
            },
            StoreError::InvalidName { .. }
            | StoreError::InvalidIdentity { .. }
            | StoreError::InvalidQuery { .. } => L2dError::InvalidInput {
                detail: error.to_string(),
            },
            StoreError::Memory(inner) => inner,
            StoreError::InvalidRows { .. } | StoreError::Failed { .. } => L2dError::Runtime {
                detail: error.to_string(),
            },
        }
    }
}
