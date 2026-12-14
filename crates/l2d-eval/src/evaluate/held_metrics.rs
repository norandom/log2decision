//! Ranking and review-budget figures for a held-out side.
//! The summary pools rows by label and endpoint.

use crate::metrics::{average_precision, budget_shares, roc_auc, share_sum};
use std::collections::{BTreeMap, BTreeSet};

/// Counts and ranking figures of a set of logs.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Block {
    pub logs: u64,
    pub good: u64,
    pub bad: u64,
    /// `None` unless the set holds both labels.
    pub roc_auc: Option<f64>,
    /// `None` unless the set holds both labels.
    pub average_precision: Option<f64>,
}

/// The logs of the group keys that hold a single label.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SingleLabel {
    pub groups: u64,
    pub logs: u64,
    pub good: u64,
    pub bad: u64,
}

/// What lies within one review budget of a held-out side, ranked by ratio as a whole.
#[derive(Debug, Clone, PartialEq)]
pub struct BudgetFigures {
    /// `share` (a share of the held-out logs) or `bad_count` (as many logs as the side
    /// holds bad logs, the budget of the science gate's records).
    pub name: String,
    /// The budget in logs.
    pub budget: u64,
    /// The share of the bad logs within the budget.
    pub recall: Option<f64>,
    /// The share of the bad logs of the endpoints with both labels within the budget.
    pub cross_endpoint_recall: Option<f64>,
    /// The share of the logs of single-label groups within the budget.
    pub single_label_share: Option<f64>,
    pub single_label_bad_share: Option<f64>,
    pub single_label_good_share: Option<f64>,
}

/// The figures of one held-out side under one scorer.
#[derive(Debug, Clone, PartialEq)]
pub struct HeldMetrics {
    /// All held-out logs.
    pub overall: Block,
    /// The held-out logs of the group keys that hold both labels, pooled.
    pub cross_endpoint: Block,
    /// Each of those group keys on its own.
    pub per_endpoint: BTreeMap<String, Block>,
    pub single_label: SingleLabel,
    /// The budgets `share` and `bad_count`, in this order.
    pub budgets: Vec<BudgetFigures>,
}

pub(super) fn block(bad: &[bool], ratios: &[f32], rows: &[usize]) -> Block {
    let chosen_bad: Vec<bool> = rows.iter().map(|&row| bad[row]).collect();
    let chosen_ratios: Vec<f32> = rows.iter().map(|&row| ratios[row]).collect();
    let bad_count = chosen_bad.iter().filter(|bad| **bad).count() as u64;
    let logs = rows.len() as u64;
    let both = bad_count > 0 && bad_count < logs;
    Block {
        logs,
        good: logs - bad_count,
        bad: bad_count,
        roc_auc: roc_auc(&chosen_ratios, &chosen_bad),
        average_precision: both
            .then(|| average_precision(&chosen_ratios, &chosen_bad))
            .flatten(),
    }
}

/// The figures of a held-out side: `groups`, `bad` and `ratios` give the group key, the
/// label and the ratio of each of its logs.
///
/// - `overall`: all logs.
/// - `cross_endpoint`: the logs whose group key is in `mixed` (the group keys that hold
///   both labels in the whole dataset), pooled; `per_endpoint`: each of them alone.
/// - `single_label`: the other logs, counted; their place in the ranking is in
///   `budgets`.
/// - `budgets`: the whole side ranked by ratio. `share`: `budget_share` of its logs,
///   rounded down. `bad_count`: as many logs as it holds bad logs. A tie at the budget
///   is shared ([`crate::metrics::budget_shares`]).
///
/// This is the only place the labels of a held-out side are read for a ranking figure.
pub fn summarize<S: AsRef<str>>(
    groups: &[S],
    bad: &[bool],
    ratios: &[f32],
    mixed: &BTreeSet<String>,
    budget_share: f64,
) -> HeldMetrics {
    assert!(
        groups.len() == bad.len() && bad.len() == ratios.len(),
        "a group key, a label and a ratio for every log"
    );
    let all: Vec<usize> = (0..groups.len()).collect();
    let in_mixed: Vec<bool> = groups
        .iter()
        .map(|group| mixed.contains(group.as_ref()))
        .collect();
    let cross: Vec<usize> = all.iter().copied().filter(|&row| in_mixed[row]).collect();
    let mut by_endpoint: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for &row in &cross {
        by_endpoint
            .entry(groups[row].as_ref())
            .or_default()
            .push(row);
    }
    let single_groups: BTreeSet<&str> = all
        .iter()
        .filter(|&&row| !in_mixed[row])
        .map(|&row| groups[row].as_ref())
        .collect();
    let single_logs = (all.len() - cross.len()) as u64;
    let single_bad = all
        .iter()
        .filter(|&&row| !in_mixed[row] && bad[row])
        .count() as u64;

    let bad_count = bad.iter().filter(|bad| **bad).count() as u64;
    let share_budget = (budget_share * groups.len() as f64 + 1e-9).floor() as u64;
    let budgets = [("share", share_budget), ("bad_count", bad_count)]
        .into_iter()
        .map(|(name, budget)| {
            let shares = budget_shares(ratios, budget);
            let of = |chosen: &dyn Fn(usize) -> bool| {
                let count = all.iter().filter(|&&row| chosen(row)).count();
                (count > 0)
                    .then(|| share_sum(&shares, all.iter().map(|&row| chosen(row))) / count as f64)
            };
            BudgetFigures {
                name: name.to_string(),
                budget,
                recall: of(&|row| bad[row]),
                cross_endpoint_recall: of(&|row| bad[row] && in_mixed[row]),
                single_label_share: of(&|row| !in_mixed[row]),
                single_label_bad_share: of(&|row| !in_mixed[row] && bad[row]),
                single_label_good_share: of(&|row| !in_mixed[row] && !bad[row]),
            }
        })
        .collect();

    HeldMetrics {
        overall: block(bad, ratios, &all),
        cross_endpoint: block(bad, ratios, &cross),
        per_endpoint: by_endpoint
            .into_iter()
            .map(|(group, rows)| (group.to_string(), block(bad, ratios, &rows)))
            .collect(),
        single_label: SingleLabel {
            groups: single_groups.len() as u64,
            logs: single_logs,
            good: single_logs - single_bad,
            bad: single_bad,
        },
        budgets,
    }
}
