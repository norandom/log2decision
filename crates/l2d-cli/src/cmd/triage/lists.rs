//! Write ranked triage lists and their
//! summaries as JSON or text.

use super::{Columns, DEFAULT_TEXT_LIMIT, Head, JsonOut, Map, TriageList, TriageResult, Write, io};

const LISTS: [(TriageList, &str); 3] = [
    (TriageList::Review, "review"),
    (TriageList::ScoredDown, "scored_down"),
    (TriageList::Abstained, "abstained"),
];

pub(super) fn json(
    out: impl Write,
    head: &Head<'_>,
    result: &TriageResult,
    columns: &Columns<'_>,
) -> io::Result<()> {
    let mut json = JsonOut::begin(out)?;
    json.field("command", "triage")?;
    json.field("primary", result.primary().as_str())?;
    json.field("scorers", std::slice::from_ref(&head.scorer))?;
    json.field("review_budget", &head.review_budget)?;
    json.field("calibration", &head.calibration)?;
    json.field("counts", &head.counts)?;
    json.field("evidence_columns", &head.evidence_columns)?;
    json.field("input", &head.input)?;
    let mut omitted = Map::new();
    for (list, key) in LISTS {
        let rows = result.rows(list);
        json.begin_list(key)?;
        for row in rows.iter().take(head.limit.min(rows.len() as u64) as usize) {
            json.element(&columns.row(*row))?;
        }
        json.end_list()?;
        omitted.insert(
            key.to_string(),
            (rows.len() as u64).saturating_sub(head.limit).into(),
        );
    }
    json.field("rows_omitted", &omitted)?;
    json.field("memory", &head.memory)?;
    json.end()
}

/// The heading of a list: how many logs, in what order, and how many are shown.
fn heading(
    out: &mut impl Write,
    name: &str,
    logs: usize,
    order: &str,
    limit: u64,
) -> io::Result<()> {
    let shown = if logs as u64 > limit {
        format!("; the first {limit} shown")
    } else {
        String::new()
    };
    writeln!(out)?;
    writeln!(out, "{name} ({logs} logs, {order}{shown})")
}

pub(super) fn text(
    mut out: impl Write,
    head: &Head<'_>,
    result: &TriageResult,
    columns: &Columns<'_>,
) -> io::Result<()> {
    let counts = &head.counts;
    let scorer = &head.scorer.scorer;
    writeln!(
        out,
        "triage of {} logs by the {} scorer {} (revision {})",
        counts.logs, scorer.kind, scorer.name, scorer.revision
    )?;
    match &head.calibration {
        None => writeln!(
            out,
            "calibration: none (every log with a ratio is ranked; no label sets)"
        )?,
        Some(calibration) => {
            writeln!(
                out,
                "calibration: {} (revision {}), error rate {}",
                calibration.name, calibration.revision, calibration.error_rate
            )?;
            writeln!(out, "  {}", calibration.note)?;
            let sets = &calibration.sets;
            writeln!(
                out,
                "  label sets: {} good, {} bad, {} both, {} neither",
                sets.good, sets.bad, sets.both, sets.neither
            )?;
            let lists = &calibration.lists;
            writeln!(
                out,
                "  judged on a group's own list / on the pooled list: good {} / {}, bad {} / {}",
                lists.good.group, lists.good.pooled, lists.bad.group, lists.bad.pooled
            )?;
        }
    }
    match head.review_budget {
        Some(budget) => writeln!(out, "review budget: {budget} logs")?,
        None => writeln!(out, "review budget: none")?,
    }
    writeln!(
        out,
        "counts: {} for review, {} scored down ({} by calibration, {} by the budget only), {} \
         abstained ({} the scorer abstained on, {} uncertain, {} unlike the calibration logs)",
        counts.review,
        counts.scored_down,
        counts.scored_down_by_calibration,
        counts.scored_down_by_budget,
        counts.abstained,
        counts.scorer_abstained,
        counts.uncertain,
        counts.unlike_calibration
    )?;
    if counts.no_features > 0 {
        writeln!(
            out,
            "logs with no features: {} (they share one constant ratio and carry no evidence)",
            counts.no_features
        )?;
    }
    head.input.write_text(&mut out, DEFAULT_TEXT_LIMIT)?;
    head.memory.write_text(&mut out)?;

    const COLUMNS: &str = "     rank   ratio  set      p(good)  p(bad)  lists good/bad";
    for (list, _) in LISTS {
        let rows = result.rows(list);
        let (name, order, why) = match list {
            TriageList::Review => ("review", "highest ratio first", None),
            TriageList::ScoredDown => (
                "scored down",
                "by the budget in rank order, then by calibration, highest ratio first",
                Some("scored down"),
            ),
            TriageList::Abstained => ("abstained", "in input order", Some("reason")),
        };
        heading(&mut out, name, rows.len(), order, head.limit)?;
        if rows.is_empty() {
            continue;
        }
        match why {
            Some(why) => writeln!(out, "{COLUMNS}  {why:<27}  text")?,
            None => writeln!(out, "{COLUMNS}  text")?,
        }
        for row in rows.iter().take(head.limit.min(rows.len() as u64) as usize) {
            let row = columns.row(*row);
            let why = match list {
                TriageList::Review => None,
                TriageList::ScoredDown => Some(match row.scored_down_by {
                    Some("calibration") => "by calibration",
                    Some("budget_only") => "budget only",
                    _ => "-",
                }),
                TriageList::Abstained => Some(match row.abstain_reason {
                    Some("scorer_abstained") => "the scorer abstained",
                    Some("uncertain") => "uncertain",
                    Some("unlike_calibration") => "unlike the calibration logs",
                    _ => "-",
                }),
            };
            row.write_text(&mut out, why)?;
        }
        if rows.len() as u64 > head.limit {
            writeln!(
                out,
                "  ... {} more (`--limit` sets how many are shown)",
                rows.len() as u64 - head.limit
            )?;
        }
    }
    out.flush()
}
