//! The producer `recommend` of `triager_select`: a saved Venn policy report or the
//! judgments a model client submits for issued batches.

use serde_json::Value;
use sha2::{Digest, Sha256};

use super::recommend::{RecommendTask, Submitted, VennMembership};
use super::state::Registry;
use super::wire::Fault;
use super::wire::{DEFAULT_ROWS, MAX_ROWS};
use super::{Args, Service, canonical_fields};
use super::{recommend, state, wire};

impl Service {
    pub(super) fn parse_recommend(
        &self,
        args: &Args<'_>,
        producer: &Args<'_>,
    ) -> Result<RecommendTask, Fault> {
        let scope = args.required_text("scope")?;
        if let Ok(population) = self.registry().require_population(scope) {
            state::source_not_retained(population.snapshot(), "a recommendation")?;
        }
        match producer.required_text("method")? {
            "venn" => {
                producer.only(&["kind", "version", "method", "policy", "membership"])?;
                let name = producer.required_text("policy")?;
                let found = self
                    .shared
                    .config
                    .policies
                    .iter()
                    .find(|known| known.name == name)
                    .ok_or_else(|| {
                        Fault::new(
                            "unknown_policy",
                            format!(
                                "the host registered no policy report `{}`",
                                wire::clip(name, 64).0
                            ),
                        )
                    })?;
                let membership = match producer.required_text("membership")? {
                    "investigate_or_review" => VennMembership::InvestigateOrReview,
                    "investigate" => VennMembership::Investigate,
                    _ => {
                        return Err(Fault::invalid(
                            "`producer.membership` is `investigate_or_review` or `investigate`",
                        ));
                    }
                };
                Ok(RecommendTask::Venn {
                    scope: self.registry().require_population(scope)?,
                    name: found.name.clone(),
                    path: found.path.clone(),
                    membership,
                })
            }
            "issued_batch" => self.parse_issued(scope, producer),
            "local_model" => Err(Fault::unsupported(
                "the method `local_model` runs a generative model on the analysis host, and \
                 this build has no on-host generative provider; a local client takes \
                 `issued_batch` batches instead, and `venn` reads a saved policy report",
            )),
            _ => Err(Fault::invalid(
                "`producer.method` is `venn` or `issued_batch`",
            )),
        }
    }

    /// The three actions of the issued-batch protocol; `scope` is the candidate
    /// scope of the run.
    fn parse_issued(&self, scope: &str, producer: &Args<'_>) -> Result<RecommendTask, Fault> {
        let candidate = |registry: &Registry| {
            registry
                .require_set(scope)
                .map_err(|fault| match fault.code {
                    "wrong_handle_kind" => Fault::invalid(
                        "an issued-batch run takes a bounded candidate scope: `scope` is a \
                     selection or a view, not a whole snapshot",
                    ),
                    _ => fault,
                })
        };
        let run_name = |producer: &Args<'_>| -> Result<String, Fault> {
            let name = producer.text("run")?.unwrap_or("default");
            let usable = (1..=64).contains(&name.len())
                && name
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'));
            if !usable {
                return Err(Fault::invalid(
                    "`producer.run` is 1 to 64 letters, digits, '.', '_' or '-'",
                ));
            }
            Ok(name.to_string())
        };
        let project = &self.shared.config.project;
        match producer.required_text("action")? {
            "issue" => {
                producer.only(&[
                    "kind",
                    "version",
                    "method",
                    "action",
                    "run",
                    "limit",
                    "projection",
                ])?;
                let limit = match producer.get("limit") {
                    None => DEFAULT_ROWS,
                    Some(_) => producer.whole("limit", 1, MAX_ROWS as u64)? as usize,
                };
                let excerpts = match producer.get("projection") {
                    None => false,
                    Some(projection) => {
                        let fields: Option<Vec<&str>> = projection
                            .as_array()
                            .filter(|fields| (1..=2).contains(&fields.len()))
                            .and_then(|fields| fields.iter().map(Value::as_str).collect());
                        match fields.as_deref() {
                            Some(["id"]) => false,
                            Some(["excerpt"] | ["id", "excerpt"] | ["excerpt", "id"]) => true,
                            _ => {
                                return Err(Fault::invalid(
                                    "`producer.projection` is a list of `id` and `excerpt`",
                                ));
                            }
                        }
                    }
                };
                Ok(RecommendTask::Issue {
                    scope: candidate(&self.registry())?,
                    name: run_name(producer)?,
                    limit,
                    excerpts,
                })
            }
            "submit" => {
                producer.only(&[
                    "kind",
                    "version",
                    "method",
                    "action",
                    "batch",
                    "expected_revision",
                    "model",
                    "prompt_revision",
                    "items",
                ])?;
                let batch = producer.required_text("batch")?;
                let run = self.registry().run(batch).filter(|run| run.handle != batch);
                let run = run.ok_or_else(|| {
                    Fault::new(
                        "unknown_handle",
                        format!(
                            "`{}` names no issued batch of this project and server",
                            wire::clip(batch, 80).0
                        ),
                    )
                })?;
                if run.scope.handle != scope {
                    return Err(Fault::new(
                        "run_mismatch",
                        "the batch was issued for another scope than `scope`; a submission \
                         fills coverage only in the scope its batch was issued for",
                    ));
                }
                let bounded = |field: &str, most: usize| -> Result<String, Fault> {
                    let text = producer.required_text(field)?;
                    if text.is_empty() || text.len() > most {
                        return Err(Fault::invalid(format!(
                            "`producer.{field}` is 1 to {most} bytes"
                        )));
                    }
                    Ok(text.to_string())
                };
                let items = producer
                    .required("items")?
                    .as_array()
                    .filter(|items| (1..=MAX_ROWS).contains(&items.len()))
                    .ok_or_else(|| {
                        Fault::invalid(format!(
                            "`producer.items` is a list of 1 to {MAX_ROWS} judgments"
                        ))
                    })?;
                let mut judgments = Vec::with_capacity(items.len());
                for item in items {
                    let item = Args::of(item, "producer.items[]")?;
                    item.only(&["id", "outcome", "reason"])?;
                    let position =
                        wire::record_position(item.required_text("id")?).ok_or_else(|| {
                            Fault::invalid(
                                "an `id` in `producer.items` is a record handle as the batch \
                                 issued it",
                            )
                        })?;
                    let outcome = item.required_text("outcome")?;
                    let code = state::OUTCOMES
                        .iter()
                        .find(|(name, _)| *name == outcome)
                        .map(|(_, code)| *code)
                        .ok_or_else(|| {
                            Fault::invalid(
                                "an `outcome` in `producer.items` is `recommend`, `pass` or \
                                 `abstain`",
                            )
                        })?;
                    let reason = item.text("reason")?.unwrap_or_default();
                    if reason.len() > recommend::MAX_REASON_BYTES {
                        return Err(Fault::invalid(format!(
                            "a `reason` in `producer.items` is at most {} bytes",
                            recommend::MAX_REASON_BYTES
                        )));
                    }
                    judgments.push(state::Judgment {
                        position,
                        code,
                        reason: reason.to_string(),
                    });
                }
                judgments.sort_by_key(|judgment| judgment.position);
                if let Some(twice) = judgments
                    .windows(2)
                    .find(|pair| pair[0].position == pair[1].position)
                {
                    return Err(Fault::new(
                        "duplicate_item",
                        format!(
                            "`{}` is judged twice in one submission; nothing of it was taken",
                            wire::record_id(twice[0].position)
                        ),
                    ));
                }
                let mut hash = Sha256::new();
                canonical_fields(&mut hash, producer.fields, None);
                Ok(RecommendTask::Submit {
                    run,
                    submitted: Submitted {
                        batch: batch.to_string(),
                        expected_revision: producer.whole("expected_revision", 1, u64::MAX)?,
                        model: bounded("model", recommend::MAX_MODEL_BYTES)?,
                        prompt_revision: bounded("prompt_revision", recommend::MAX_PROMPT_BYTES)?,
                        judgments,
                        digest: format!("{:x}", hash.finalize()),
                    },
                })
            }
            "collect" => {
                producer.only(&[
                    "kind",
                    "version",
                    "method",
                    "action",
                    "run",
                    "membership",
                    "submissions_ref",
                ])?;
                if producer
                    .text("membership")?
                    .is_some_and(|membership| membership != "recommend")
                {
                    return Err(Fault::invalid(
                        "`producer.membership` is `recommend`: recommend is in and pass is out",
                    ));
                }
                let name = run_name(producer)?;
                let registry = self.registry();
                let scope = candidate(&registry)?;
                let handle = wire::handle("run", project, &[&scope.handle, &name]);
                let run = registry.run(&handle).ok_or_else(|| {
                    Fault::new(
                        "unknown_run",
                        format!("the scope has no run `{name}`; issue a batch for it first"),
                    )
                })?;
                Ok(RecommendTask::Collect {
                    run,
                    submissions_ref: producer.text("submissions_ref")?.map(str::to_string),
                })
            }
            _ => Err(Fault::invalid(
                "`producer.action` is `issue`, `submit` or `collect`",
            )),
        }
    }
}
