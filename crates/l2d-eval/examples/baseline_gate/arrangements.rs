//! Predeclared fold arrangements and routing modes for the CSIC gate.
//! The science-gate arrangement is checked against its recorded membership.

use l2d_baseline::{BaselineSettings, RoutingMode};
use l2d_core::L2dError;
use l2d_eval::evaluate::{Arrangement, DEFAULT_SMALL_ENDPOINT, EvalLogs, EvalSettings};
use l2d_eval::split::{Folds, units};
use serde_json::{Value, json};

// ---------------------------------------------------------------------------------------
// What is fixed before anything is fitted
// ---------------------------------------------------------------------------------------

/// The two CSIC endpoints with the same 13-parameter form (review of task 2.1).
const TWINS: [&str; 2] = [
    "/tienda1/miembros/editar.jsp",
    "/tienda1/publico/registro.jsp",
];

/// `held_out_paths_sha256` and `held_out_logs` of the science gate's run records
/// `cv5-f0-baseline.json` to `cv5-f4-baseline.json` (task 2.1,
/// `D:\BuildArtifacts\log2decision\science-2.1\runs\`), fold 0 to 4.
const SCIENCE_GATE_FOLDS: [(&str, usize); 5] = [
    (
        "3765ae6e21386bdb7cc0194d133bc5029668d7538fc3d7184d51d6032e706556",
        5371,
    ),
    (
        "2257591e06ed4f4bf4f0623876c4627cea61d6a6836f16f995c5e3f9aa2971e8",
        5271,
    ),
    (
        "0ed75e763ed959f8e4dcb59a0c5e1085ae06cfc6f12827503cf400d76ab3781b",
        5264,
    ),
    (
        "3b59128dc5a4776abd6acceec9de33563b9ac93c53b436cc61c827e3e5772d58",
        4925,
    ),
    (
        "4f33cee1376155e651435390c8ad0ba616b5ba5ccabdc453a09cbfcf6d309853",
        4777,
    ),
];

const FOLDS: usize = 5;

pub(super) fn arrangements(data: &EvalLogs) -> Result<(Vec<Arrangement>, Value), L2dError> {
    let mixed = data.mixed_groups();
    let counts = data.group_counts();
    for twin in TWINS {
        if !mixed.contains(twin) {
            return Err(L2dError::InvalidInput {
                detail: format!("the dataset has no path '{twin}' with both labels"),
            });
        }
    }
    let twins = vec![
        TWINS
            .iter()
            .map(|twin| twin.to_string())
            .collect::<Vec<_>>(),
    ];
    let free = units(data.groups(), &[])?;
    let tied = units(data.groups(), &twins)?;
    let large: Vec<String> = mixed
        .iter()
        .filter(|group| {
            let (good, bad) = counts[*group];
            good >= DEFAULT_SMALL_ENDPOINT && bad >= DEFAULT_SMALL_ENDPOINT
        })
        .cloned()
        .collect();
    let small: Vec<Value> = mixed
        .iter()
        .filter(|group| !large.contains(group))
        .map(|group| json!({ "path": group, "good": counts[group].0, "bad": counts[group].1 }))
        .collect();

    let science = Folds::dealt(&free, FOLDS, &mixed)?;
    let science_check: Vec<Value> = SCIENCE_GATE_FOLDS
        .iter()
        .enumerate()
        .map(|(fold, (sha256, logs))| {
            let held = science
                .mask(fold, data.groups())
                .iter()
                .filter(|held| **held)
                .count();
            json!({
                "fold": fold,
                "science_gate_held_out_paths_sha256": sha256,
                "held_out_paths_sha256": science.membership_sha256(fold),
                "science_gate_held_out_logs": logs,
                "held_out_logs": held,
                "identical": science.membership_sha256(fold) == *sha256 && held == *logs,
            })
        })
        .collect();
    let identical = science_check
        .iter()
        .all(|fold| fold["identical"] == json!(true));

    let found = vec![
        Arrangement {
            name: "a-grouped-5".into(),
            rule: "The task's own: five folds by URL path of nearly equal numbers of logs. The \
                   paths are taken from the largest to the smallest (ties in byte order) and \
                   each goes to the fold with the fewest logs so far (the rule of scikit-learn's \
                   GroupKFold). No label is read."
                .into(),
            folds: Folds::balanced(&free, FOLDS)?,
            together: Vec::new(),
        },
        Arrangement {
            name: "b-science-gate-5".into(),
            rule: "The folds of the science gate (task 2.1, cv5_fold_of_group): the paths that \
                   hold both labels are dealt in turn from the largest to the smallest, so each \
                   fold holds one large endpoint; the single-label paths are dealt in turn in \
                   byte order."
                .into(),
            folds: science,
            together: Vec::new(),
        },
        Arrangement {
            name: "c-twins-together-5".into(),
            rule: "The rule of b-science-gate-5 with registro.jsp and editar.jsp, which share \
                   one 13-parameter form, as one unit: they are held out together in one fold, \
                   and stay together in the inner folds of the other folds."
                .into(),
            folds: Folds::dealt(&tied, FOLDS, &mixed)?,
            together: twins,
        },
        Arrangement {
            name: "d-leave-one-endpoint-out".into(),
            rule: format!(
                "Each path with at least {DEFAULT_SMALL_ENDPOINT} good and {DEFAULT_SMALL_ENDPOINT} \
                 bad logs is held out alone, in byte order of the paths; every other path, the \
                 single-label ones included, is fitted. A twin is held out while the other is \
                 fitted."
            ),
            folds: Folds::leave_one_out(&free, &large)?,
            together: Vec::new(),
        },
    ];
    let notes = json!({
        "twin_endpoints": TWINS,
        "science_gate_folds": {
            "arrangement": "b-science-gate-5",
            "identical_to_the_run_records": identical,
            "folds": science_check,
        },
        "leave_one_endpoint_out": {
            "threshold_logs_per_label": DEFAULT_SMALL_ENDPOINT,
            "held_out_in_turn": large,
            "too_small": small,
        },
        "isolate": "evaluated at the default penalty only: no choice of the penalty, no \
                    sensitivity table, no calibration",
    });
    Ok((found, notes))
}

pub(super) fn modes() -> Vec<EvalSettings> {
    vec![
        EvalSettings::new(RoutingMode::Strip),
        EvalSettings::new(RoutingMode::Keep),
        EvalSettings {
            penalties: vec![BaselineSettings::default().l2],
            inner_folds: 0,
            ..EvalSettings::new(RoutingMode::Isolate)
        },
    ]
}
