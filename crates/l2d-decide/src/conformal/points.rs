//! The calibration points frame: its columns, the row view of a point, its schema, the
//! frame of given points, the points of a scores frame and its logs (without the
//! abstentions), and the check of a frame's columns and nulls before a fit.

use l2d_baseline::scorer::{SCORES_ABSTAINED, SCORES_RATIO};
use l2d_core::polars::prelude::{Column, DataFrame, DataType, Field, PolarsError, Schema};
use l2d_core::{L2dError, Label, LogsFrame};

use super::{CalibrationError, internal};

// Named by intra-doc links only.
#[cfg(doc)]
use super::ConformalCalibrator;

/// Column of the calibration points frame: the scorer's ratio, Float32, never null.
pub const POINTS_RATIO: &str = "ratio";
/// Column of the calibration points frame: `good`, `bad` or `unknown`, never null.
pub const POINTS_LABEL: &str = "label";
/// Column of the calibration points frame: the group key, String, null without one.
pub const POINTS_GROUP: &str = "group";

/// One calibration log: the row view of the calibration points frame.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationPoint {
    /// The scorer's ratio for the log, `0.0..=1.0`.
    pub ratio: f32,
    pub label: Label,
    pub group: Option<String>,
}

/// The column names and types of the calibration points frame (design, "Data frames").
pub fn points_schema() -> Schema {
    Schema::from_iter([
        Field::new(POINTS_RATIO.into(), DataType::Float32),
        Field::new(POINTS_LABEL.into(), DataType::String),
        Field::new(POINTS_GROUP.into(), DataType::String),
    ])
}

/// The calibration points frame of `points`, in their order.
pub fn points_frame(points: &[CalibrationPoint]) -> Result<DataFrame, L2dError> {
    let ratios: Vec<f32> = points.iter().map(|point| point.ratio).collect();
    let labels: Vec<&str> = points.iter().map(|point| point.label.as_str()).collect();
    let groups: Vec<Option<&str>> = points.iter().map(|point| point.group.as_deref()).collect();
    DataFrame::new(vec![
        Column::new(POINTS_RATIO.into(), ratios),
        Column::new(POINTS_LABEL.into(), labels),
        Column::new(POINTS_GROUP.into(), groups),
    ])
    .map_err(|error| L2dError::Runtime {
        detail: format!("building the calibration points frame failed: {error}"),
    })
}

/// The calibration points frame ([`points_schema`]) of `logs` and the scores frame a
/// scorer gave for them, row for row: the ratio from `scores`, label and group from
/// `logs`, in the order of the logs.
///
/// A log the scorer abstained on has no ratio and is not a calibration log: its row is
/// left out. The flag `abstained` decides, whatever the ratio column holds on that row.
/// Rows labelled `unknown` stay; [`ConformalCalibrator::fit_with`] ignores them.
///
/// A scores frame with another number of rows than `logs` is
/// [`CalibrationError::InvalidPoints`].
pub fn calibration_points(
    scores: &DataFrame,
    logs: &LogsFrame,
) -> Result<DataFrame, CalibrationError> {
    if scores.height() != logs.len() {
        return Err(CalibrationError::InvalidPoints {
            detail: format!(
                "the scores frame has {} rows for {} logs",
                scores.height(),
                logs.len()
            ),
        });
    }
    let polars = |error: PolarsError| internal("building the calibration points", error);
    let column = |frame: &DataFrame, from: &str, to: &str| {
        frame
            .column(from)
            .map(|column| column.clone().with_name(to.into()))
            .map_err(polars)
    };
    let points = DataFrame::new(vec![
        column(scores, SCORES_RATIO, POINTS_RATIO)?,
        column(logs.frame(), LogsFrame::LABEL, POINTS_LABEL)?,
        column(logs.frame(), LogsFrame::GROUP, POINTS_GROUP)?,
    ])
    .map_err(polars)?;
    let abstained = scores
        .column(SCORES_ABSTAINED)
        .and_then(Column::bool)
        .map_err(polars)?;
    if abstained.any() {
        points.filter(&!abstained).map_err(polars)
    } else {
        Ok(points)
    }
}

/// Checks that `points` has the columns of [`points_schema`] and nulls only in `group`.
pub(super) fn check_points(points: &DataFrame) -> Result<(), CalibrationError> {
    let expected = points_schema();
    let found = points.schema();
    if **found != expected {
        let describe = |schema: &Schema| {
            schema
                .iter()
                .map(|(name, dtype)| format!("{name} {dtype}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        return Err(CalibrationError::InvalidPoints {
            detail: format!(
                "expected the columns [{}], found [{}]",
                describe(&expected),
                describe(found)
            ),
        });
    }
    for name in [POINTS_RATIO, POINTS_LABEL] {
        let nulls = points
            .column(name)
            .map_err(|error| internal("reading the calibration points", error))?
            .null_count();
        if nulls > 0 {
            return Err(CalibrationError::InvalidPoints {
                detail: format!("column '{name}' holds {nulls} null values"),
            });
        }
    }
    Ok(())
}
