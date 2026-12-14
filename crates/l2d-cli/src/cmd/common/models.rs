//! Resolve saved model names, load the
//! models and report scorer settings.

use super::{
    BaselineScorer, ConformalCalibrator, L2dError, MAX_NAME_BYTES, MemoryBudget, Path, PathBuf,
    ProjectPaths, SHORT_REVISION_LEN, Serialize, SettingsReport, invalid, is_revision_of,
};

/// Checks a model name the analyst typed for `option`: 1 to 64 letters, digits, `.`,
/// `_` or `-`, not starting with a dot. That is the rule of the scorer and of the
/// calibration; it is checked here so that a wrong name fails before anything is read.
pub fn check_name(option: &str, name: &str) -> Result<(), L2dError> {
    let usable = !name.is_empty()
        && name.len() <= MAX_NAME_BYTES
        && !name.starts_with('.')
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'));
    if usable {
        return Ok(());
    }
    Err(invalid(format!(
        "`{option}`: a name is 1 to {MAX_NAME_BYTES} letters, digits, '.', '_' or '-' and \
         does not start with a dot"
    )))
}

/// The option value that is required for this command.
pub fn required<'a>(
    option: &str,
    value: &'a Option<String>,
    what: &str,
) -> Result<&'a str, L2dError> {
    value
        .as_deref()
        .ok_or_else(|| invalid(format!("`{option}` is required: {what}")))
}

/// Finds the directory of a saved model below `parent` (requirement 10.3: nowhere
/// else). `given` is the directory name `<name>-<rev12>`, or the name alone when one
/// revision is saved under it. Nothing there is [`L2dError::Missing`] with the expected
/// place; several revisions under one name are an analyst error that lists them.
pub fn find_model(
    parent: &Path,
    option: &str,
    item: &str,
    given: &str,
) -> Result<PathBuf, L2dError> {
    check_name(option, given)?;
    let exact = parent.join(given);
    if exact.is_dir() {
        return Ok(exact);
    }
    let mut found: Vec<String> = std::fs::read_dir(parent)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.path().is_dir())
        .filter_map(|entry| entry.file_name().into_string().ok())
        .filter(|directory| is_revision_of(directory, given))
        .collect();
    found.sort();
    match found.len() {
        0 => Err(L2dError::Missing {
            item: format!("{item} '{given}'"),
            expected_at: parent.join(format!("{given}-<revision>")),
        }),
        1 => Ok(parent.join(&found[0])),
        count => Err(invalid(format!(
            "{count} {item}s are saved under the name '{given}': {}; give `{option}` the \
             directory name of one of them",
            found.join(", ")
        ))),
    }
}

/// The name a model directory `<name>-<rev12>` was saved under.
pub fn model_name(directory: &Path) -> String {
    let full = directory
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    match full.len().checked_sub(SHORT_REVISION_LEN + 1) {
        Some(end) if full.is_char_boundary(end) && is_revision_of(&full, &full[..end]) => {
            full[..end].to_string()
        }
        _ => full,
    }
}

/// Loads a baseline scorer from below the model directory and holds what it keeps in
/// `budget` on top of what is held already (requirement 12.9). The budget is asked for
/// the memory of the load first.
pub fn load_scorer(
    paths: &ProjectPaths,
    directory: &Path,
    budget: &mut MemoryBudget,
) -> Result<BaselineScorer, L2dError> {
    budget.require_whole(
        BaselineScorer::load_bytes(directory),
        "loading the baseline scorer",
    )?;
    let scorer = BaselineScorer::load_under(paths, directory)?;
    budget.hold(budget.held_bytes().saturating_add(scorer.held_bytes()));
    Ok(scorer)
}

/// Loads a calibration from below the model directory after asking `budget` for the
/// memory of the load: four times the size of its lists and eight times that of its
/// description (task 1.10 measured 16 to 33 bytes per value of 8 bytes). What the
/// calibration keeps is not held here: triage holds it while it runs, and the command
/// after that.
pub fn load_calibration(
    paths: &ProjectPaths,
    directory: &Path,
    budget: &MemoryBudget,
) -> Result<ConformalCalibrator, L2dError> {
    let size = |file: &str| std::fs::metadata(directory.join(file)).map_or(0, |found| found.len());
    budget.require_whole(
        size(l2d_decide::conformal::SCORES_FILE)
            .saturating_mul(4)
            .saturating_add(size(l2d_decide::conformal::MANIFEST_FILE).saturating_mul(8)),
        "loading the calibration",
    )?;
    ConformalCalibrator::load_under(paths, directory)
}

/// What a command reports about the baseline scorer it used: the `scorer` object of the
/// JSON output.
#[derive(Debug, Clone, Serialize)]
pub struct ScorerReport {
    pub kind: &'static str,
    pub name: String,
    pub revision: String,
    pub directory: String,
    pub settings: SettingsReport,
    /// How many fitted texts the scorer keeps a hash of; `null` for a scorer saved
    /// without them (before task 1.11).
    pub fitted_text_hashes: Option<u64>,
    /// Whether those hashes cover every input the scorer was fitted on; `false` after
    /// hashes were added to a scorer saved without them; `null` without hashes.
    pub fitted_text_hashes_complete: Option<bool>,
}
impl ScorerReport {
    pub fn of(scorer: &BaselineScorer, directory: &Path) -> Self {
        let settings = scorer.settings();
        Self {
            kind: scorer.scorer_kind(),
            name: model_name(directory),
            revision: scorer.revision().to_string(),
            directory: directory.to_string_lossy().into_owned(),
            settings: SettingsReport {
                buckets: settings.buckets,
                ngram_max: settings.ngram_max,
                routing: match settings.routing {
                    l2d_baseline::RoutingMode::Keep => "keep",
                    l2d_baseline::RoutingMode::Strip => "strip",
                    l2d_baseline::RoutingMode::Isolate => "isolate",
                },
                l2: settings.l2,
                max_iter: settings.max_iter,
                tolerance: settings.tolerance,
            },
            fitted_text_hashes: scorer.fitted_text_hashes(),
            fitted_text_hashes_complete: scorer.fitted_text_hashes_complete(),
        }
    }
}
