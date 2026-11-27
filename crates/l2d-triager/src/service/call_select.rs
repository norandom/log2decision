//! The request of `triager_select`: a score, a filter, a membership or a pattern.

use l2d_core::selections::SearchQuery;
use serde_json::Value;

use super::ops::{Rule, SelectProducer, SelectTask};
use super::refine::RefineTask;
use super::state::Task;
use super::wire::Fault;
use super::{Args, Service};
use super::{state, wire};

impl Service {
    pub(super) fn parse_select(
        &self,
        args: &Args<'_>,
    ) -> Result<(Task, Option<(String, String)>), Fault> {
        args.only(&["v", "scope", "producer", "idempotency_key"])?;
        let producer = Args::of(args.required("producer")?, "producer")?;
        let kind = producer.required_text("kind")?;
        if let Some(version) = producer.get("version")
            && version.as_u64() != Some(1)
        {
            return Err(Fault::invalid(
                "`producer.version` is 1, the only version of the producers",
            ));
        }
        let parsed = match kind {
            "score" => {
                producer.only(&["kind", "version", "model", "top_k", "threshold", "ties"])?;
                let model = producer.required_text("model")?;
                if model.is_empty() || model.len() > 128 {
                    return Err(Fault::invalid("`producer.model` is 1 to 128 bytes"));
                }
                let ties = producer.text("ties")?;
                if ties.is_some_and(|ties| ties != "record_id_ascending") {
                    return Err(Fault::invalid(
                        "`producer.ties` is `record_id_ascending`, the one stable tie rule",
                    ));
                }
                let rule = match (producer.get("top_k"), producer.get("threshold")) {
                    (Some(top_k), None) => {
                        let k = top_k.as_u64().filter(|k| *k > 0).ok_or_else(|| {
                            Fault::invalid("`producer.top_k` is a whole number above 0")
                        })?;
                        if ties.is_none() {
                            return Err(Fault::invalid(
                                "a `top_k` needs its tie rule: give `producer.ties` as \
                                 `record_id_ascending`",
                            ));
                        }
                        Rule::TopK(k)
                    }
                    (None, Some(threshold)) => Rule::Threshold(
                        threshold
                            .as_f64()
                            .filter(|threshold| threshold.is_finite())
                            .ok_or_else(|| {
                                Fault::invalid("`producer.threshold` is a finite number")
                            })?,
                    ),
                    _ => {
                        return Err(Fault::invalid(
                            "a score producer takes either `top_k` (with `ties`) or \
                             `threshold`",
                        ));
                    }
                };
                SelectProducer::Score {
                    model: model.to_string(),
                    rule,
                }
            }
            "filter" => {
                let syntax = producer.required_text("syntax")?;
                if syntax == "pattern" {
                    let task = self.parse_pattern(args, &producer)?;
                    return Ok((Task::Refine(task), args.key("triager_select")?));
                }
                producer.only(&["kind", "version", "syntax", "query", "case_insensitive"])?;
                let text = producer.required_text("query")?.to_string();
                // The length the existing search takes; the pattern itself is compiled
                // at the start of the job, where the budget is, before the source is
                // read.
                if text.is_empty() || text.len() > l2d_core::marks::MAX_PATTERN_BYTES {
                    return Err(Fault::invalid(format!(
                        "`producer.query` is 1 to {} bytes",
                        l2d_core::marks::MAX_PATTERN_BYTES
                    )));
                }
                let insensitive = match producer.get("case_insensitive") {
                    None => false,
                    Some(Value::Bool(insensitive)) => *insensitive,
                    Some(_) => {
                        return Err(Fault::invalid(
                            "`producer.case_insensitive` is true or false",
                        ));
                    }
                };
                let (syntax, query) = match syntax {
                    "literal" => ("literal", SearchQuery::Literal { text, insensitive }),
                    "glob" => (
                        "glob",
                        SearchQuery::Glob {
                            pattern: text,
                            insensitive,
                        },
                    ),
                    "regex" => (
                        "regex",
                        SearchQuery::Regex {
                            pattern: text,
                            insensitive,
                        },
                    ),
                    _ => {
                        return Err(Fault::invalid(
                            "`producer.syntax` is `literal`, `glob` or `regex`",
                        ));
                    }
                };
                SelectProducer::Filter { syntax, query }
            }
            "membership" => {
                producer.only(&["kind", "version", "ref"])?;
                let name = producer.required_text("ref")?;
                let found = self
                    .shared
                    .config
                    .memberships
                    .iter()
                    .find(|known| known.name == name)
                    .ok_or_else(|| {
                        Fault::new(
                            "unknown_membership",
                            format!(
                                "the host registered no membership `{}`",
                                wire::clip(name, 64).0
                            ),
                        )
                    })?;
                SelectProducer::Membership {
                    name: found.name.clone(),
                    path: found.path.clone(),
                }
            }
            "recommend" => {
                let task = self.parse_recommend(args, &producer)?;
                return Ok((Task::Recommend(task), args.key("triager_select")?));
            }
            _ => {
                return Err(Fault::invalid(
                    "`producer.kind` is `score`, `filter`, `membership` or `recommend`",
                ));
            }
        };
        let scope = self
            .registry()
            .require_population(args.required_text("scope")?)?;
        state::source_not_retained(
            scope.snapshot(),
            "a selection by a score, a filter or a membership file",
        )?;
        Ok((
            Task::Select(SelectTask {
                scope,
                producer: parsed,
            }),
            args.key("triager_select")?,
        ))
    }

    /// A filter with the syntax `pattern`: the members of one pattern of a refinement.
    fn parse_pattern(&self, args: &Args<'_>, producer: &Args<'_>) -> Result<RefineTask, Fault> {
        producer.only(&["kind", "version", "syntax", "refinement", "pattern"])?;
        let registry = self.registry();
        let refinement = registry.require_refinement(producer.required_text("refinement")?)?;
        let scope = registry.require_population(args.required_text("scope")?)?;
        if scope.snapshot().handle != refinement.set.snapshot.handle {
            return Err(Fault::new(
                "mixed_snapshots",
                "`producer.refinement` groups a selection of another snapshot than `scope`",
            ));
        }
        Ok(RefineTask::Select {
            scope,
            refinement,
            pattern: producer.whole("pattern", 0, u64::MAX)?,
        })
    }
}
