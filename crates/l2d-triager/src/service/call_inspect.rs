//! The request of `triager_inspect`: counts, regions, pages, evidence, field values and
//! histograms.

use serde_json::json;

use super::inspect::{
    EVIDENCE_DEFAULT, EVIDENCE_FIELDS, EvidenceTask, FINAL_FIELDS, RECORD_FIELDS,
};
use super::state::Task;
use super::wire::{DEFAULT_ROWS, MAX_ROWS, transport_bytes};
use super::wire::{Fault, MAX_REGION_SETS, MAX_SETS};
use super::{Args, Reply, Service};
use super::{facets, inspect, project, state, wire};

impl Service {
    /// The projection of a request: a list of distinct fields of `known`, returned
    /// in the order of `known`; `default` when the request names none.
    fn projection(
        args: &Args<'_>,
        known: &'static [&'static str],
        default: &'static [&'static str],
    ) -> Result<Vec<&'static str>, Fault> {
        let Some(projection) = args.get("projection") else {
            return Ok(default.to_vec());
        };
        let refused = || {
            Fault::invalid(format!(
                "`projection` is a list of distinct fields of this view: {}",
                known.join(", ")
            ))
        };
        let asked = projection
            .as_array()
            .filter(|list| !list.is_empty() && list.len() <= known.len())
            .ok_or_else(refused)?;
        let mut fields = Vec::with_capacity(asked.len());
        for field in asked {
            let field = field
                .as_str()
                .and_then(|field| known.iter().find(|known| **known == field))
                .ok_or_else(refused)?;
            if fields.contains(field) {
                return Err(refused());
            }
            fields.push(*field);
        }
        fields.sort_by_key(|field| known.iter().position(|known| known == field));
        Ok(fields)
    }

    pub(super) fn inspect(&self, args: &Args<'_>) -> Result<Reply, Fault> {
        let view = args.required_text("view")?;
        if view == "lineage" {
            return Err(Fault::unsupported(
                "the view `lineage` is not served by this revision (a receipt states its lineage \
                 when it is reopened); the views are `overview`, `regions`, `records`, \
                 `evidence`, `fields` and `histogram`",
            ));
        }
        let population = self
            .registry()
            .require_population(args.required_text("handle")?)?;
        let snapshot = population.snapshot().handle.clone();
        match view {
            "fields" | "histogram" => self.facets(args, view, population),
            "overview" => {
                args.only(&["v", "handle", "view"])?;
                inspect::overview(&self.shared, &population).map(Reply::ok)
            }
            "regions" => {
                args.only(&["v", "handle", "view", "sets"])?;
                let sets = self.named_sets(args, &snapshot, MAX_REGION_SETS)?;
                inspect::regions(&population, &sets).map(Reply::ok)
            }
            "records" => {
                args.only(&[
                    "v",
                    "handle",
                    "view",
                    "sets",
                    "projection",
                    "limit",
                    "cursor",
                    "sort",
                ])?;
                let allocation = population.as_set().and_then(|set| set.allocation.clone());
                // A final work set is paged in the order of its slots unless the
                // request asks for record IDs.
                let by_allocation = match args.get("sort") {
                    None => allocation.is_some(),
                    Some(sort) if *sort == json!(["record_id_ascending"]) => false,
                    Some(sort) if *sort == json!(["allocation"]) && allocation.is_some() => true,
                    Some(sort) => {
                        return Err(Fault::unsupported(format!(
                            "the order {} is not served by this revision; records are paged \
                             by `[\"record_id_ascending\"]`, and the members of a final work \
                             set also by `[\"allocation\"]`",
                            wire::clip(&sort.to_string(), 120).0
                        )));
                    }
                };
                let limit = match args.get("limit") {
                    None => DEFAULT_ROWS,
                    Some(limit) => limit
                        .as_u64()
                        .filter(|limit| (1..=MAX_ROWS as u64).contains(limit))
                        .ok_or_else(|| {
                            Fault::invalid(format!(
                                "`limit` is a whole number from 1 to {MAX_ROWS}"
                            ))
                        })? as usize,
                };
                let sets = self.named_sets(args, &snapshot, MAX_SETS)?;
                let projection = match &allocation {
                    Some(_) => Self::projection(args, &FINAL_FIELDS, &FINAL_FIELDS)?,
                    None => Self::projection(args, &RECORD_FIELDS, &RECORD_FIELDS)?,
                };
                let request = inspect::RecordsRequest {
                    population: &population,
                    sets: &sets,
                    projection,
                    limit,
                    cursor: args.text("cursor")?,
                };
                match allocation {
                    Some(allocation) if by_allocation => {
                        inspect::final_records(&self.shared, &request, &allocation).map(Reply::ok)
                    }
                    _ => inspect::records(&self.shared, &request).map(Reply::ok),
                }
            }
            "evidence" => {
                args.only(&[
                    "v",
                    "handle",
                    "view",
                    "sets",
                    "projection",
                    "record",
                    "idempotency_key",
                ])?;
                let row = inspect::find_record(&population, args.required_text("record")?)?;
                // Every occurrence of the original, when the snapshot is projected: the
                // drill-back from a field or time view to the original in the wider scope.
                let filter = project::Filter::of(&population);
                let occurrences =
                    project::covering(&self.shared, population.snapshot(), &filter.needs())
                        .map(|projection| (projection, filter));
                let task = EvidenceTask {
                    sets: self.named_sets(args, &snapshot, MAX_SETS)?,
                    projection: Self::projection(args, &EVIDENCE_FIELDS, &EVIDENCE_DEFAULT)?,
                    population,
                    row,
                    occurrences,
                };
                let key = args.key("triager_inspect")?;
                // What the service keeps of the record, built now: the whole answer
                // when no excerpt is asked for, and otherwise the proof, before the
                // source is read, that the answer will fit with an excerpt in it.
                let retained = inspect::evidence(&self.shared, &task, None)?;
                if !task.wants_excerpt() {
                    if key.is_some() {
                        return Err(Fault::invalid(
                            "`idempotency_key` is taken by calls that start a job; evidence \
                             without `excerpt` in its projection starts none",
                        ));
                    }
                    return Ok(Reply::ok(retained));
                }
                state::excerpt_source(task.population.snapshot())?;
                if transport_bytes(&retained) + inspect::EXCERPT_TRANSPORT_BYTES
                    > wire::PAYLOAD_TRANSPORT_BYTES
                {
                    return Err(Fault::invalid(
                        "the evidence of this record with these `sets` leaves no room for an \
                         excerpt within the response limit; name fewer sets or project fewer \
                         fields. The source was not read",
                    ));
                }
                drop(retained);
                // The excerpt is read from the source: a job like every read of a
                // source, refused before it is queued when it may not be shown. A
                // replay of a completed request returns its result and discloses
                // nothing new.
                let shared = self.shared.clone();
                let snapshot = task.population.snapshot().clone();
                self.start_job_when("triager_inspect", Task::Evidence(task), key, || {
                    inspect::excerpt_limit(&shared, &snapshot).map(|_| ())
                })
            }
            _ => Err(Fault::invalid(
                "`view` is `overview`, `regions`, `records`, `evidence`, `fields` or `histogram`",
            )),
        }
    }

    /// The views `fields` and `histogram`: a job that reads the snapshot's occurrence
    /// projection, or, when no projection declares what the view needs, what is
    /// missing with the scan that would provide it.
    fn facets(
        &self,
        args: &Args<'_>,
        view: &str,
        population: state::Population,
    ) -> Result<Reply, Fault> {
        let snapshot = population.snapshot().clone();
        state::source_not_retained(&snapshot, "a field or time view")?;
        let page_limit = match args.get("limit") {
            None => DEFAULT_ROWS,
            Some(_) => args.whole("limit", 1, MAX_ROWS as u64)? as usize,
        };
        let cursor = args.text("cursor")?.map(str::to_string);
        let mut needs = project::Filter::of(&population).needs();
        let latest = self.registry().latest_projection(&snapshot.handle);
        let kind = if view == "fields" {
            args.only(&[
                "v",
                "handle",
                "view",
                "field",
                "limit",
                "cursor",
                "idempotency_key",
            ])?;
            match args.text("field")? {
                None => {
                    if args.has("limit") || cursor.is_some() {
                        return Err(Fault::invalid(
                            "`limit` and `cursor` page the values of one `field`",
                        ));
                    }
                    if latest.is_none() {
                        return project::missing(&self.shared, &population, view, &needs)
                            .map(Reply::ok);
                    }
                    facets::FacetKind::Summary
                }
                Some(name) if name == project::SOURCE_FIELD => {
                    if latest.is_none() {
                        return project::missing(&self.shared, &population, view, &needs)
                            .map(Reply::ok);
                    }
                    facets::FacetKind::Values {
                        field: facets::Named::Source,
                        limit: page_limit,
                        cursor,
                    }
                }
                Some(name) => {
                    let declared = latest.as_ref().and_then(|projection| {
                        projection
                            .spec
                            .field(name)
                            .map(|at| (at, projection.spec.fields[at].clone()))
                    });
                    let Some((at, field)) = declared else {
                        // What the estimate asks for: the field by its `key=value`.
                        let usable = !name.is_empty()
                            && name.len() <= 64
                            && name.bytes().all(|byte| {
                                byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-')
                            });
                        if !usable {
                            return Err(Fault::invalid(
                                "`field` is a field name: 1 to 64 letters, digits, '_', '.' or '-'",
                            ));
                        }
                        needs.fields.push(project::FieldSpec {
                            name: name.to_string(),
                            from: project::FieldFrom::Kv,
                        });
                        return project::missing(&self.shared, &population, view, &needs)
                            .map(Reply::ok);
                    };
                    needs.fields.push(field);
                    facets::FacetKind::Values {
                        field: facets::Named::Field(at),
                        limit: page_limit,
                        cursor,
                    }
                }
            }
        } else {
            args.only(&[
                "v",
                "handle",
                "view",
                "bucket_seconds",
                "limit",
                "cursor",
                "idempotency_key",
            ])?;
            let bucket_seconds = match args.get("bucket_seconds") {
                None => None,
                Some(width) => Some(
                    width
                        .as_i64()
                        .filter(|width| facets::BUCKET_WIDTHS.contains(width))
                        .ok_or_else(|| {
                            Fault::invalid(format!(
                                "`bucket_seconds` is one of {:?}",
                                facets::BUCKET_WIDTHS
                            ))
                        })?,
                ),
            };
            // No projection, or one that declares no timestamp: what is missing, with
            // the scan that would provide it (the leading timestamp of each record, as
            // the estimate asks for it). `time_unavailable` is for a declared timestamp
            // that no counted occurrence has a valid value of.
            let declared = latest
                .as_ref()
                .and_then(|projection| projection.spec.time.clone());
            if declared.is_none() {
                needs.time = Some(project::TimeSpec {
                    from: project::TimeFrom::Text,
                    format: project::TimeFormat::Iso8601,
                });
                return project::missing(&self.shared, &population, view, &needs).map(Reply::ok);
            }
            facets::FacetKind::Histogram {
                bucket_seconds,
                limit: page_limit,
                cursor,
            }
        };
        let Some(projection) = project::covering(&self.shared, &snapshot, &needs) else {
            return project::missing(&self.shared, &population, view, &needs).map(Reply::ok);
        };
        let task = facets::FacetTask {
            population,
            projection,
            kind,
        };
        self.start_job(
            "triager_inspect",
            Task::Facets(Box::new(task)),
            args.key("triager_inspect")?,
        )
    }
}
