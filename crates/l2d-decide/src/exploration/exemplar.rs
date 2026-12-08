//! The direct-exemplar engine: the encoding routes (`ExplorationEncoder`, for the
//! encoder's hierarchical session and for `CharacterTrigram`), the representations they
//! give and the distance between two (cosine or trigram Jaccard), and `DirectExemplar`,
//! which measures texts against one exemplar; with the test of the cosine distance.

use l2d_core::L2dError;
use std::collections::BTreeSet;

use super::refused;

/// Cosine distance rejects unsupported vectors instead of assigning proximity.
pub fn cosine_distance(a: &[f32], b: &[f32]) -> Result<f64, L2dError> {
    if a.is_empty() || a.len() != b.len() || a.iter().chain(b).any(|v| !v.is_finite()) {
        return Err(refused("invalid vector dimension or non-finite component"));
    }
    let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let (an, bn) = (norm(a), norm(b));
    if an == 0. || bn == 0. {
        return Err(refused("zero vector is unsupported"));
    }
    Ok((1.
        - a.iter()
            .zip(b)
            .map(|(x, y)| f64::from(*x) / an * (f64::from(*y) / bn))
            .sum::<f64>())
    .clamp(0., 2.))
}

/// A named encoding route. `None` is an unsupported original, never a partial vector.
pub trait ExplorationEncoder {
    fn profile(&self) -> &str;
    fn encode(&mut self, text: &str) -> Result<Option<Representation>, L2dError>;
    fn method(&self) -> &str {
        "direct-exemplar-cosine"
    }
    fn unsupported_reason(&self) -> &str;
    fn scratch_bytes(&self) -> u64;
    /// Hardware telemetry is available only on the actual encoder route.
    fn encoding_run(&self) -> Option<l2d_core::RunRecord> {
        None
    }
}
pub enum Representation {
    Vector(Vec<f32>),
    Trigrams {
        text: String,
        grams: BTreeSet<[char; 3]>,
    },
}
fn distance(a: &Representation, b: &Representation) -> Result<f64, L2dError> {
    match (a, b) {
        (Representation::Vector(a), Representation::Vector(b)) => cosine_distance(a, b),
        (
            Representation::Trigrams { text: at, grams: a },
            Representation::Trigrams { text: bt, grams: b },
        ) => {
            if at == bt {
                return Ok(0.);
            }
            let union = a.union(b).count();
            Ok(if union == 0 {
                1.
            } else {
                1. - a.intersection(b).count() as f64 / union as f64
            })
        }
        _ => Err(refused("incompatible vector and lexical representations")),
    }
}

/// The shared direct-exemplar engine. Callers reserve encoder scratch and at least
/// 256 bytes per original UTF-8 byte for the two live representations before use.
/// Unsupported originals remain unsupported; this never selects another provider.
pub(crate) struct DirectExemplar(Representation);
/// Successful encoding can still return unusable data. Only this inner outcome
/// is unsupported; the outer Result exclusively propagates encoder/runtime errors.
pub(crate) enum DirectResult<T> {
    Supported(T),
    Unsupported(String),
}
impl DirectExemplar {
    pub(crate) fn new(
        text: &str,
        encoder: &mut dyn ExplorationEncoder,
    ) -> Result<DirectResult<Self>, L2dError> {
        let Some(value) = encoder.encode(text)? else {
            return Ok(DirectResult::Unsupported(
                encoder.unsupported_reason().into(),
            ));
        };
        Ok(match distance(&value, &value) {
            Ok(_) => DirectResult::Supported(Self(value)),
            Err(error) => DirectResult::Unsupported(error.to_string()),
        })
    }
    pub(crate) fn distance(
        &self,
        text: &str,
        encoder: &mut dyn ExplorationEncoder,
    ) -> Result<DirectResult<f64>, L2dError> {
        let Some(value) = encoder.encode(text)? else {
            return Ok(DirectResult::Unsupported(
                encoder.unsupported_reason().into(),
            ));
        };
        Ok(match distance(&self.0, &value) {
            Ok(distance) => DirectResult::Supported(distance),
            Err(error) => DirectResult::Unsupported(error.to_string()),
        })
    }
}
impl ExplorationEncoder for l2d_encoder::hierarchy::HierarchicalSession {
    fn encoding_run(&self) -> Option<l2d_core::RunRecord> {
        Some(self.observed_run())
    }
    fn profile(&self) -> &str {
        l2d_encoder::hierarchy::PROFILE
    }
    fn encode(&mut self, text: &str) -> Result<Option<Representation>, L2dError> {
        Ok(self.encode(text)?.map(Representation::Vector))
    }
    fn unsupported_reason(&self) -> &str {
        "empty original or original exceeds pinned 1024 UTF-8 byte profile; no truncation performed"
    }
    fn scratch_bytes(&self) -> u64 {
        32 * 1024 * 1024
    }
}

/// Existing exact character-trigram/Jaccard arithmetic, on original text without masks.
pub struct CharacterTrigram;
impl ExplorationEncoder for CharacterTrigram {
    fn profile(&self) -> &str {
        "character-trigram-jaccard-original-unicode-v1"
    }
    fn method(&self) -> &str {
        "direct-exemplar-character-trigram-jaccard"
    }
    fn scratch_bytes(&self) -> u64 {
        65536
    }
    fn unsupported_reason(&self) -> &str {
        "empty original text"
    }
    fn encode(&mut self, text: &str) -> Result<Option<Representation>, L2dError> {
        if text.is_empty() {
            return Ok(None);
        }
        Ok(Some(Representation::Trigrams {
            text: text.into(),
            grams: l2d_core::patterns::character_trigrams(text),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn direct_cosine_uses_direction_and_refuses_invalid_vectors() {
        assert_eq!(cosine_distance(&[2., 0.], &[8., 0.]).unwrap(), 0.);
        assert_eq!(cosine_distance(&[2., 0.], &[0., 8.]).unwrap(), 1.);
        assert_eq!(cosine_distance(&[2., 0.], &[-8., 0.]).unwrap(), 2.);
        for bad in [
            vec![],
            vec![0., 0.],
            vec![f32::NAN, 1.],
            vec![f32::INFINITY, 1.],
            vec![1.],
        ] {
            assert!(cosine_distance(&[2., 0.], &bad).is_err());
        }
    }
}
