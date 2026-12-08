//! The calibration saved by task 1.13 loads with its revision and decides as recorded,
//! saves to the same bytes, and the same points fit to the same revision, files and
//! decisions; with the comparisons only these tests use.

use super::*;

/// `calibration.json` of the fixture as the present build writes it: the same bytes,
/// with the tool version of the present build where the fixture names its own.
fn expected_manifest(saved: &Path) -> Vec<u8> {
    let text = read_text(&saved.join(MANIFEST_FILE));
    let manifest: serde_json::Value = serde_json::from_str(&text).expect("the manifest is JSON");
    let written_by = manifest["tool_version"]
        .as_str()
        .expect("the manifest names a tool version");
    let named = format!("\"tool_version\": \"{written_by}\"");
    assert_eq!(
        text.matches(&named).count(),
        1,
        "the manifest names its tool version once"
    );
    text.replace(
        &named,
        &format!("\"tool_version\": \"{}\"", env!("CARGO_PKG_VERSION")),
    )
    .into_bytes()
}

/// Checks that `dir` holds the files of the fixture's saved calibration.
fn assert_same_files(dir: &Path, saved: &Path) {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names, [MANIFEST_FILE, SCORES_FILE]);
    assert_eq!(dir.file_name(), saved.file_name(), "the directory name");
    assert!(
        read(&dir.join(SCORES_FILE)) == read(&saved.join(SCORES_FILE)),
        "{SCORES_FILE} differs from the one task 1.13 wrote"
    );
    assert_eq!(
        String::from_utf8(read(&dir.join(MANIFEST_FILE))).unwrap(),
        String::from_utf8(expected_manifest(saved)).unwrap(),
        "{MANIFEST_FILE} differs from the one task 1.13 wrote"
    );
}

/// Asks `calibrator` for every line of the committed `decisions.tsv` and compares.
fn assert_decides_as_recorded(calibrator: &ConformalCalibrator) {
    let table = read_text(&fixture_dir().join(DECISIONS_FILE));
    let mut rates: Vec<f32> = Vec::new();
    let (mut decided, mut refused, mut pooled, mut own, mut mixed) = (0, 0, 0, 0, 0);
    let mut sets = std::collections::BTreeSet::new();
    let mut refusals = std::collections::BTreeSet::new();
    let mut differing = Vec::new();
    for (number, line) in table.lines().enumerate() {
        let fields: Vec<&str> = line.split('\t').collect();
        let found = match fields.as_slice() {
            ["smallest", _] => format!("smallest\t{}", bits(calibrator.smallest_supported())),
            ["rates", listed] => {
                rates = listed.split(',').map(from_bits).collect();
                rates_line(&rates)
            }
            ["d", ratio, group, _, _, rest] => {
                decided += 1;
                let parts: Vec<&str> = rest.split(" | ").collect();
                match (parts[0] == "pooled", parts[1] == "pooled") {
                    (true, true) => pooled += 1,
                    (false, false) => own += 1,
                    _ => mixed += 1,
                }
                sets.extend(parts[2].split(',').map(str::to_owned));
                decision_line(calibrator, from_bits(ratio), group_of(group), &rates)
            }
            ["r", ratio, group, rate, outcome] => {
                refused += 1;
                refusals.insert(outcome.split([' ', '{']).next().unwrap().to_owned());
                refusal_line(
                    calibrator,
                    from_bits(ratio),
                    group_of(group),
                    from_bits(rate),
                )
            }
            _ => panic!("line {} of {DECISIONS_FILE} is not understood", number + 1),
        };
        if found != line {
            differing.push(format!(
                "line {}:\n  task 1.13: {line}\n  now:       {found}",
                number + 1
            ));
        }
    }
    assert!(
        differing.is_empty(),
        "{} of {} lines differ from what task 1.13 decided; the first:\n{}",
        differing.len(),
        table.lines().count(),
        differing[..differing.len().min(5)].join("\n")
    );

    // The table is worth comparing with: it is not empty and exercises every case.
    assert_eq!(rates.len(), 6);
    assert!(decided >= 200 && refused >= 30, "{decided} and {refused}");
    assert!(pooled > 0 && own > 0 && mixed > 0, "{pooled} {own} {mixed}");
    let all: Vec<String> = [
        LabelSet::Bad,
        LabelSet::Both,
        LabelSet::Good,
        LabelSet::Neither,
    ]
    .iter()
    .map(|set| set.as_str().to_owned())
    .collect();
    assert_eq!(sets.into_iter().collect::<Vec<_>>(), all);
    assert_eq!(
        refusals.into_iter().collect::<Vec<_>>(),
        ["InvalidErrorRate", "InvalidRatio", "TooFewLogs"]
    );
}

#[test]
fn the_calibration_saved_by_task_1_13_loads_with_its_revision_and_decides_the_same() {
    let revision = fixture_revision();
    assert_eq!(revision.len(), 40);
    let saved = saved_dir_in(&fixture_dir(), &revision);
    let loaded = ConformalCalibrator::load(&saved).expect("the saved calibration loads");
    assert_eq!(loaded.revision(), revision);
    assert_eq!(loaded.scorer_kind(), ScorerKind::Baseline);
    assert_eq!(loaded.scorer_revision(), SCORER_REVISION);
    assert_eq!(loaded.settings().min_per_group, MIN_PER_GROUP);
    assert_eq!(loaded.strata().len(), 6);
    assert_decides_as_recorded(&loaded);
}

#[test]
fn saving_the_loaded_calibration_again_writes_the_same_bytes() {
    let revision = fixture_revision();
    let saved = saved_dir_in(&fixture_dir(), &revision);
    let loaded = ConformalCalibrator::load(&saved).expect("the saved calibration loads");
    let scratch = Scratch::new("save-again");
    let dir = loaded.save(&scratch.paths(), NAME).expect("it saves");
    assert!(dir.starts_with(std::env::temp_dir()));
    assert_same_files(&dir, &saved);
}

#[test]
fn fitting_the_same_points_gives_the_same_revision_files_and_decisions() {
    let revision = fixture_revision();
    let saved = saved_dir_in(&fixture_dir(), &revision);
    let loaded = ConformalCalibrator::load(&saved).expect("the saved calibration loads");

    let mut points = points();
    let forwards = fit(&points);
    points.reverse();
    let backwards = fit(&points);
    for (order, fitted) in [("forwards", forwards), ("backwards", backwards)] {
        assert_eq!(fitted.revision(), revision, "{order}");
        assert_eq!(fitted, loaded, "{order}");
        assert_eq!(fitted.strata(), loaded.strata(), "{order}");
        assert_eq!(
            fitted.smallest_supported().to_bits(),
            loaded.smallest_supported().to_bits()
        );
        assert_decides_as_recorded(&fitted);
        let scratch = Scratch::new(order);
        let dir = fitted.save(&scratch.paths(), NAME).expect("it saves");
        assert_same_files(&dir, &saved);
    }
}
