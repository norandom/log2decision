//! The deterministic test scorer: a pure score with many ties, a delay, and a model
//! that panics.

use super::*;

/// The score the test scorer gives a text: a pure function with many ties.
pub fn score_of(text: &str) -> f32 {
    (text.bytes().map(u32::from).sum::<u32>() % 97) as f32 / 97.0
}

pub struct SumScorer {
    delay: Duration,
    /// Panics on its first batch: a job that ends abnormally.
    broken: bool,
}

impl FrozenScorer for SumScorer {
    fn identity(&self) -> ScorerIdentity {
        ScorerIdentity {
            kind: "test".into(),
            name: "sum".into(),
            revision: "rev-1".into(),
        }
    }

    fn held_bytes(&self) -> u64 {
        1024
    }

    fn scoring_bytes(&self, _longest_text_bytes: u64) -> u64 {
        0
    }

    fn score(&self, logs: &LogsFrame, out: &mut Vec<f32>) -> Result<(), L2dError> {
        assert!(
            !self.broken,
            "the scorer `boom` breaks down while it scores"
        );
        std::thread::sleep(self.delay);
        let texts = logs
            .frame()
            .column(LogsFrame::TEXT)
            .and_then(Column::str)
            .map_err(|error| L2dError::Runtime {
                detail: error.to_string(),
            })?;
        out.extend(texts.into_no_null_iter().map(score_of));
        Ok(())
    }
}

/// Knows the model `sum`, and `boom`, which panics while it scores; every batch
/// scored takes `delay`.
pub struct TestScorers {
    pub delay: Duration,
}

impl ScorerSource for TestScorers {
    fn load(
        &self,
        model: &str,
        budget: &mut MemoryBudget,
    ) -> Result<Box<dyn FrozenScorer>, L2dError> {
        if model != "sum" && model != "boom" {
            return Err(L2dError::Missing {
                item: format!("scorer '{model}'"),
                expected_at: PathBuf::from("models/baselines"),
            });
        }
        budget.require_whole(1024, "loading the test scorer")?;
        Ok(Box::new(SumScorer {
            delay: self.delay,
            broken: model == "boom",
        }))
    }
}
