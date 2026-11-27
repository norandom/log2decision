//! The request of `triager_refine`, with its drill-down into a field or a time bucket.

use serde_json::{Value, json};

use super::refine::RefineTask;
use super::state::Task;
use super::wire::Fault;
use super::wire::{DEFAULT_ROWS, MAX_ROWS};
use super::{Args, Service};
use super::{facets, project, refine, state, wire};

impl Service {
    pub(super) fn parse_refine(
        &self,
        args: &Args<'_>,
    ) -> Result<(Task, Option<(String, String)>), Fault> {
        args.only(&["v", "set", "refinement", "action", "idempotency_key"])?;
        let action = Args::of(args.required("action")?, "action")?;
        let kind = action.required_text("kind")?;
        if kind == "region" {
            return Err(Fault::unsupported(
                "the refine action `region` is not served by this revision: a region is \
                 composed with `triager_compose`; the actions are `patterns`, `list`, `split`, \
                 `merge`, `preview`, `neighbours`, `field` and `time`",
            ));
        }
        let key = args.key("triager_refine")?;
        if kind == "field" || kind == "time" {
            return Ok((
                Task::Drill(Box::new(self.parse_drill(args, &action, kind)?)),
                key,
            ));
        }
        if kind == "patterns" {
            action.only(&["kind"])?;
            if args.has("refinement") {
                return Err(Fault::invalid(
                    "`patterns` lists the patterns of a selection: give `set`, not `refinement`",
                ));
            }
            let set = self.registry().require_set(args.required_text("set")?)?;
            state::source_not_retained(&set.snapshot, "a pattern catalogue")?;
            return Ok((Task::Refine(RefineTask::Patterns { set }), key));
        }
        if args.has("set") {
            return Err(Fault::invalid(
                "this action works on a refinement revision: give `refinement`, the handle \
                 `patterns` returned, not `set`",
            ));
        }
        let registry = self.registry();
        let refinement = registry.require_refinement(args.required_text("refinement")?)?;
        let regex = |required: bool| -> Result<Option<String>, Fault> {
            let regex = match (action.text("regex")?, required) {
                (None, false) => return Ok(None),
                (None, true) => action.required_text("regex")?,
                (Some(regex), _) => regex,
            };
            if regex.is_empty() || regex.len() > l2d_core::marks::MAX_PATTERN_BYTES {
                return Err(Fault::invalid(format!(
                    "`action.regex` is 1 to {} bytes",
                    l2d_core::marks::MAX_PATTERN_BYTES
                )));
            }
            Ok(Some(regex.to_string()))
        };
        let task = match kind {
            "list" => {
                action.only(&["kind", "after", "limit", "projection"])?;
                let templates = match action.get("projection") {
                    None => false,
                    Some(projection) if *projection == json!(["template"]) => true,
                    Some(_) => {
                        return Err(Fault::invalid("`action.projection` is `[\"template\"]`"));
                    }
                };
                RefineTask::List {
                    refinement,
                    page: refine::Page {
                        after: match action.get("after") {
                            None => None,
                            Some(_) => Some(action.whole("after", 0, u64::MAX)?),
                        },
                        limit: match action.get("limit") {
                            None => DEFAULT_ROWS,
                            Some(_) => action.whole("limit", 1, MAX_ROWS as u64)? as usize,
                        },
                        templates,
                    },
                }
            }
            "split" => {
                action.only(&["kind", "pattern", "regex"])?;
                RefineTask::Split {
                    refinement,
                    pattern: action.whole("pattern", 0, u64::MAX)?,
                    regex: regex(true)?.unwrap_or_default(),
                }
            }
            "merge" => {
                action.only(&["kind", "patterns"])?;
                let patterns: Option<Vec<usize>> = action
                    .required("patterns")?
                    .as_array()
                    .filter(|patterns| (2..=256).contains(&patterns.len()))
                    .and_then(|patterns| {
                        patterns
                            .iter()
                            .map(|pattern| pattern.as_u64().map(|pattern| pattern as usize))
                            .collect()
                    });
                RefineTask::Merge {
                    refinement,
                    patterns: patterns.ok_or_else(|| {
                        Fault::invalid("`action.patterns` is a list of 2 to 256 pattern numbers")
                    })?,
                }
            }
            "preview" => {
                action.only(&["kind", "pattern", "regex"])?;
                RefineTask::Preview {
                    refinement,
                    pattern: action.whole("pattern", 0, u64::MAX)?,
                    regex: regex(false)?,
                }
            }
            "neighbours" => {
                action.only(&[
                    "kind", "exemplar", "method", "within", "top_k", "radius", "target",
                ])?;
                let exemplar = wire::record_position(action.required_text("exemplar")?)
                    .ok_or_else(|| {
                        Fault::invalid("`action.exemplar` is a record handle of a member")
                    })?;
                let method = match action.required_text("method")? {
                    "character_trigram" => refine::Method::CharacterTrigram,
                    "vector" if self.shared.config.encoder.is_some() => refine::Method::Vector,
                    "vector" => {
                        return Err(Fault::unsupported(
                            "the neighbour method `vector` needs an encoder profile, and the \
                             host configured none; use `character_trigram`",
                        ));
                    }
                    _ => {
                        return Err(Fault::invalid(
                            "`action.method` is `character_trigram` or `vector`",
                        ));
                    }
                };
                let within = match action.text("within")?.unwrap_or("all") {
                    "pattern" => refine::Within::Pattern,
                    "other_patterns" => refine::Within::OtherPatterns,
                    "all" => refine::Within::All,
                    _ => {
                        return Err(Fault::invalid(
                            "`action.within` is `pattern`, `other_patterns` or `all`",
                        ));
                    }
                };
                let radius = action
                    .required("radius")?
                    .as_f64()
                    .filter(|radius| (0.0..=2.0).contains(radius))
                    .ok_or_else(|| Fault::invalid("`action.radius` is a number from 0 to 2"))?;
                let target = match action.text("target")? {
                    None => None,
                    Some(_) if within == refine::Within::Pattern => {
                        return Err(Fault::invalid(
                            "a search within the exemplar's pattern has no wider `target`; \
                             use `within` `other_patterns` or `all` with it",
                        ));
                    }
                    Some(target) => {
                        let target = registry.require_refinement(target)?;
                        if target.set.snapshot.handle != refinement.set.snapshot.handle {
                            return Err(Fault::new(
                                "mixed_snapshots",
                                "`action.target` groups a selection of another snapshot",
                            ));
                        }
                        Some(target)
                    }
                };
                RefineTask::Neighbours {
                    refinement,
                    exemplar,
                    method,
                    within,
                    top_k: action.whole("top_k", 1, refine::MAX_NEIGHBOURS)?,
                    radius,
                    target,
                }
            }
            _ => {
                return Err(Fault::invalid(
                    "`action.kind` is `patterns`, `list`, `split`, `merge`, `preview` or \
                     `neighbours`",
                ));
            }
        };
        Ok((Task::Refine(task), key))
    }

    /// The refusal of a drill, or a view, that needs what no projection of the snapshot
    /// declares: what it would take, with the request that `triager_inspect` states.
    fn projection_missing(population: &state::Population, what: &str) -> Fault {
        let snapshot = population.snapshot();
        let completeness = snapshot.scope.completeness();
        let selected = snapshot.scope.selected_bytes().unwrap_or_default();
        Fault::new(
            "projection_missing",
            format!(
                "{what} is not declared by an occurrence projection of `{}`: projecting it takes \
                 one admitted read of the source as a job ({} records, {} bytes unpacked, {} \
                 occurrences); `triager_inspect` with view `fields` or `histogram` states the \
                 missing coverage, the estimate and the `triager_open` request that runs it. \
                 Nothing was scheduled",
                snapshot.handle,
                completeness.records_scanned,
                selected.unpacked,
                snapshot.scope.occurrences()
            ),
        )
    }

    /// `triager_refine` with `field` or `time`: a child view of the members of `set` (a
    /// snapshot, selection or view) with an occurrence that has the value or falls in
    /// the bucket.
    fn parse_drill(
        &self,
        args: &Args<'_>,
        action: &Args<'_>,
        kind: &str,
    ) -> Result<facets::DrillTask, Fault> {
        if args.has("refinement") {
            return Err(Fault::invalid(
                "a field or time drill works on a snapshot, a selection or a view: give `set`, \
                 not `refinement`",
            ));
        }
        let population = self
            .registry()
            .require_population(args.required_text("set")?)?;
        let snapshot = population.snapshot().clone();
        state::source_not_retained(&snapshot, "a field or time drill")?;
        let latest = self.registry().latest_projection(&snapshot.handle);
        let clause = if kind == "field" {
            action.only(&["kind", "field", "value", "missing"])?;
            let name = action.required_text("field")?;
            let missing = match action.get("missing") {
                None | Some(Value::Bool(false)) => false,
                Some(Value::Bool(true)) => true,
                Some(_) => return Err(Fault::invalid("`action.missing` is true or false")),
            };
            let value = action.text("value")?;
            if missing == value.is_some() {
                return Err(Fault::invalid(
                    "a field drill takes either `value` (a value the fields view listed) or \
                     `missing: true`",
                ));
            }
            if value.is_some_and(|value| value.len() > project::MAX_VALUE_BYTES * 4) {
                return Err(Fault::invalid("`action.value` is at most 1,024 bytes"));
            }
            // A declared field keeps values of at most 256 bytes and counts a longer one
            // as invalid, never as a value: a drill into one is refused by name rather
            // than answered with an empty view. An entry path (`source`) may be longer.
            if name != project::SOURCE_FIELD
                && value.is_some_and(|value| value.len() > project::MAX_VALUE_BYTES)
            {
                return Err(Fault::new(
                    "value_too_long",
                    format!(
                        "a projected field keeps values of at most {} bytes and counts a longer \
                         one as `invalid`, so no occurrence holds this value of {} bytes; the \
                         fields view states the invalid occurrences",
                        project::MAX_VALUE_BYTES,
                        value.map_or(0, str::len)
                    ),
                ));
            }
            if name == project::SOURCE_FIELD {
                let Some(value) = value else {
                    return Err(Fault::invalid(
                        "every occurrence has a `source`: drill into one with `value`",
                    ));
                };
                if latest.is_none() {
                    return Err(Self::projection_missing(&population, "the field `source`"));
                }
                project::Clause::Source {
                    value: value.to_string(),
                }
            } else {
                let field = latest
                    .as_ref()
                    .and_then(|projection| {
                        projection
                            .spec
                            .field(name)
                            .map(|at| projection.spec.fields[at].clone())
                    })
                    .ok_or_else(|| {
                        Self::projection_missing(
                            &population,
                            &format!("the field `{}`", wire::clip(name, 64).0),
                        )
                    })?;
                project::Clause::Field {
                    field,
                    value: value.map(str::to_string),
                }
            }
        } else {
            action.only(&["kind", "start", "end", "no_time"])?;
            let time = latest
                .as_ref()
                .and_then(|projection| projection.spec.time.clone())
                .ok_or_else(|| Self::projection_missing(&population, "a timestamp"))?;
            match action.get("no_time") {
                Some(Value::Bool(true)) => {
                    if action.has("start") || action.has("end") {
                        return Err(Fault::invalid(
                            "a time drill takes either `start` and `end` or `no_time: true`",
                        ));
                    }
                    project::Clause::NoTime { time }
                }
                None | Some(Value::Bool(false)) => {
                    let instant = |field: &str| -> Result<i64, Fault> {
                        project::parse_instant(action.required_text(field)?).ok_or_else(|| {
                            Fault::invalid(format!(
                                "`action.{field}` is an ISO 8601 time with `Z` or an offset, \
                                 such as a bucket's `start` in the histogram"
                            ))
                        })
                    };
                    let (start, end) = (instant("start")?, instant("end")?);
                    if start >= end {
                        return Err(Fault::invalid("`action.start` is before `action.end`"));
                    }
                    project::Clause::Time { time, start, end }
                }
                Some(_) => return Err(Fault::invalid("`action.no_time` is true or false")),
            }
        };
        let mut needs = project::Filter::of(&population).needs();
        let one = project::Filter {
            clauses: vec![clause.clone()],
        }
        .needs();
        needs.fields.extend(one.fields);
        needs.time = needs.time.or(one.time);
        let projection = project::covering(&self.shared, &snapshot, &needs)
            .ok_or_else(|| Self::projection_missing(&population, "what this view filters on"))?;
        Ok(facets::DrillTask {
            population,
            projection,
            clause,
        })
    }
}
