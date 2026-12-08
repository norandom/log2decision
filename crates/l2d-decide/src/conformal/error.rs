//! Why a calibration or a calibrated decision was not made (`CalibrationError`), with
//! the texts of its messages, and what each case is as an error of `l2d-core`.

use l2d_core::L2dError;

/// Why a calibration or a calibrated decision was not made.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum CalibrationError {
    /// Requirement 11.5. `good` and `bad` are the lengths of the shortest list of each
    /// label that the calibration uses (the pooled list, or a group's).
    #[error(
        "the calibration logs are too few for this error rate: the shortest lists hold \
         {good} good and {bad} bad calibration logs, which support error rates from \
         {smallest_supported} on"
    )]
    TooFewLogs {
        good: u64,
        bad: u64,
        smallest_supported: f32,
    },
    /// Requirement 11.1: the calibration logs are an input the scorer was fitted on.
    #[error(
        "the calibration logs are an input the scorer was fitted on (content SHA-256 \
         {content_sha256}); calibration needs logs the scorer has not seen"
    )]
    SameInputAsFitting { content_sha256: String },
    /// Requirement 11.1: the scorer does not name the inputs it was fitted on.
    #[error(
        "the scorer does not say which inputs it was fitted on, so it cannot be shown \
         that the calibration logs are not among them"
    )]
    UnknownFittingInputs,
    /// Requirement 11.1: the calibration logs come without the summary of their input.
    #[error(
        "the calibration logs come without the summary of the input they were read from, \
         so it cannot be shown that the scorer was not fitted on them"
    )]
    UnknownCalibrationInputs,
    /// The error rate is not a number above 0 and below 1.
    #[error("the error rate must be above 0 and below 1; got {error_rate}")]
    InvalidErrorRate { error_rate: f32 },
    /// The ratio to decide on is not a number in `0.0..=1.0`.
    #[error("a ratio lies between 0 and 1; got {ratio}")]
    InvalidRatio { ratio: f32 },
    /// The calibration points are not a calibration points frame.
    #[error("not a calibration points frame: {detail}")]
    InvalidPoints { detail: String },
    /// The settings cannot be used.
    #[error("unusable calibration settings: {detail}")]
    InvalidSettings { detail: String },
    /// The calibration was made for another scorer than the one whose ratios it is
    /// asked to judge.
    #[error(
        "the calibration was made for the {calibrated_kind} scorer of revision \
         {calibrated_revision}, not for the {kind} scorer of revision {revision}"
    )]
    OtherScorer {
        calibrated_kind: &'static str,
        calibrated_revision: String,
        kind: &'static str,
        revision: String,
    },
    /// The memory limit does not leave room for the calibration (requirement 12.5).
    #[error("{0}")]
    Memory(L2dError),
    /// The scorer failed on the calibration logs.
    #[error("{0}")]
    Scorer(L2dError),
    /// Polars failed, or the lists built from the points do not have the shape of a
    /// calibration.
    #[error("the conformal calibration failed: {detail}")]
    Internal { detail: String },
}

impl From<CalibrationError> for L2dError {
    fn from(error: CalibrationError) -> Self {
        match error {
            CalibrationError::Memory(inner) | CalibrationError::Scorer(inner) => inner,
            CalibrationError::TooFewLogs { .. }
            | CalibrationError::SameInputAsFitting { .. }
            | CalibrationError::UnknownFittingInputs
            | CalibrationError::UnknownCalibrationInputs
            | CalibrationError::OtherScorer { .. } => L2dError::Refused {
                reason: error.to_string(),
            },
            CalibrationError::InvalidErrorRate { .. }
            | CalibrationError::InvalidRatio { .. }
            | CalibrationError::InvalidPoints { .. }
            | CalibrationError::InvalidSettings { .. } => L2dError::InvalidInput {
                detail: error.to_string(),
            },
            CalibrationError::Internal { .. } => L2dError::Runtime {
                detail: error.to_string(),
            },
        }
    }
}
