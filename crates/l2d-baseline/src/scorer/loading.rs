//! Loading a saved scorer: `load` with its checks of `baseline.json`, of the revision
//! computed from the files and of the directory name, `load_under`, and the readers
//! that verify the rules and the mark sets of format 3 and the hash file of the fitted
//! texts.

use std::fs;
use std::path::Path;

use l2d_core::input::content_sha256;
use l2d_core::marks::MarkSet;
use l2d_core::types::short_revision;
use l2d_core::{L2dError, ProjectPaths, RedactionKind};

use crate::logreg::LogReg;
use crate::markscore::MarkSetOrigin;
use crate::redact::RedactionRules;

use super::directory::{
    FORMAT, FORMAT_WITH_RULES, FORMAT_WITHOUT_TEXT_HASHES, FittedTextsFile, OtherFile,
    not_a_scorer, read_scorer_file, routing_from_name, termination_from_name,
};
use super::provenance::FittedTexts;
use super::revision::{RevisionHasher, read_weights};
use super::{
    BaselineFitReport, BaselineScorer, BaselineSettings, FITTED_TEXTS_FILE, MANIFEST_FILE,
    MARK_SET_FILE, Manifest, OTHER_MARK_SET_FILE, SCORER_KIND, TEXT_HASH_NAME, WEIGHTS_FILE,
    rules_revision_bytes,
};

impl BaselineScorer {
    /// Loads a scorer directory after checking that `dir` lies below the project's
    /// model directory; anything else is [`L2dError::Refused`]. See
    /// [`BaselineScorer::load`].
    pub fn load_under(paths: &ProjectPaths, dir: &Path) -> Result<Self, L2dError> {
        if !paths.is_under_models(dir) {
            return Err(L2dError::Refused {
                reason: format!(
                    "baseline scorers are read only from below the model directory {}, not \
                     from {}",
                    paths.models_dir().display(),
                    dir.display()
                ),
            });
        }
        Self::load(dir)
    }

    /// Loads a saved scorer. The loaded scorer gives bit-equal ratios.
    ///
    /// A directory or file that is not there is [`L2dError::Missing`], naming the item
    /// and where it was expected. Content that does not verify is [`L2dError::Refused`]:
    /// a revision that differs from the one computed from the files, a directory name
    /// that does not end in the first twelve characters of the revision, a weights file
    /// of the wrong length, or an unreadable `baseline.json`.
    pub fn load(dir: &Path) -> Result<Self, L2dError> {
        if !dir.is_dir() {
            return Err(L2dError::Missing {
                item: "baseline scorer".into(),
                expected_at: dir.to_path_buf(),
            });
        }
        let manifest = read_scorer_file(dir, MANIFEST_FILE)?;
        let manifest: Manifest = serde_json::from_slice(&manifest).map_err(|error| {
            not_a_scorer(dir, format!("{MANIFEST_FILE} is not readable: {error}"))
        })?;
        let known_format = manifest.format == FORMAT
            || manifest.format == FORMAT_WITHOUT_TEXT_HASHES
            || manifest.format == FORMAT_WITH_RULES;
        if !known_format || manifest.kind != SCORER_KIND {
            return Err(not_a_scorer(
                dir,
                format!(
                    "{MANIFEST_FILE} has format {} and kind '{}', expected format \
                     {FORMAT_WITHOUT_TEXT_HASHES}, {FORMAT} or {FORMAT_WITH_RULES} and kind \
                     '{SCORER_KIND}'",
                    manifest.format, manifest.kind
                ),
            ));
        }
        let has_rules = manifest.redactions.is_some() || manifest.mark_set.is_some();
        if (manifest.format == FORMAT_WITH_RULES) != has_rules
            || (manifest.mark_set.is_some() && manifest.redactions.is_none())
        {
            return Err(not_a_scorer(
                dir,
                format!(
                    "{MANIFEST_FILE} has format {} but {} the entries redactions and \
                     mark_set; only format {FORMAT_WITH_RULES} has them, and with mark_set it \
                     has redactions",
                    manifest.format,
                    if has_rules { "has" } else { "lacks" }
                ),
            ));
        }
        if manifest.format == FORMAT_WITHOUT_TEXT_HASHES && manifest.fitted_texts.is_some() {
            return Err(not_a_scorer(
                dir,
                format!(
                    "{MANIFEST_FILE} has format {FORMAT_WITHOUT_TEXT_HASHES}, which has no \
                     entry fitted_texts, and yet has one"
                ),
            ));
        }

        let unreadable =
            |what: &str| not_a_scorer(dir, format!("{MANIFEST_FILE} has no usable {what}"));
        let settings = BaselineSettings {
            buckets: manifest.settings.buckets,
            ngram_max: manifest.settings.ngram_max,
            routing: routing_from_name(&manifest.settings.routing)
                .ok_or_else(|| unreadable("routing mode"))?,
            l2: manifest.settings.l2.get().ok_or_else(|| unreadable("l2"))?,
            max_iter: manifest.settings.max_iter,
            tolerance: manifest
                .settings
                .tolerance
                .get()
                .ok_or_else(|| unreadable("tolerance"))?,
        };
        let hasher = settings
            .hasher()
            .map_err(|detail| not_a_scorer(dir, detail))?;
        let bias = manifest
            .model
            .bias
            .get()
            .ok_or_else(|| unreadable("bias"))?;
        let report = BaselineFitReport {
            termination: termination_from_name(&manifest.fit.termination)
                .ok_or_else(|| unreadable("termination"))?,
            iterations: manifest.fit.iterations,
            objective: manifest
                .fit
                .objective
                .get()
                .ok_or_else(|| unreadable("objective"))?,
            gradient_norm: manifest
                .fit
                .gradient_norm
                .get()
                .ok_or_else(|| unreadable("gradient norm"))?,
            rows: manifest.fit.rows,
            good: manifest.fit.good,
            bad: manifest.fit.bad,
            unknown_ignored: manifest.fit.unknown_ignored,
            no_feature_rows: manifest.fit.no_feature_rows,
            stored_entries: manifest.fit.stored_entries,
            estimated_bytes: manifest.fit.estimated_bytes,
        };

        // The length is checked before the file is read, so a wrong file is never loaded.
        let weights_path = dir.join(WEIGHTS_FILE);
        let expected_bytes = u64::from(hasher.dimension()) * 8;
        match fs::metadata(&weights_path) {
            Ok(found) if found.len() == expected_bytes => {}
            Ok(found) => {
                return Err(not_a_scorer(
                    dir,
                    format!(
                        "{WEIGHTS_FILE} has {} bytes, but dimension {} needs {expected_bytes}",
                        found.len(),
                        hasher.dimension()
                    ),
                ));
            }
            Err(_) => {}
        }
        if manifest.model.dimension != u64::from(hasher.dimension()) {
            return Err(not_a_scorer(
                dir,
                format!(
                    "{MANIFEST_FILE} states dimension {}, but the settings give dimension {}",
                    manifest.model.dimension,
                    hasher.dimension()
                ),
            ));
        }
        // The weights are read once, straight into their final form, and hashed as
        // they pass: the load never holds them twice (module documentation, "Memory").
        let mut hash = RevisionHasher::new(&settings, u64::from(hasher.dimension()));
        let weights = read_weights(dir, hasher.dimension() as usize, &mut hash)?;
        let (rules, origin) = read_rules_and_marks(dir, &manifest)?;
        let revision = hash.finish(
            bias,
            rules_revision_bytes(&rules, origin.as_ref()).as_deref(),
        );
        if revision != manifest.revision {
            return Err(L2dError::Refused {
                reason: format!(
                    "the baseline scorer in {} does not match its revision: {MANIFEST_FILE} \
                     states {}, the files give {revision}",
                    dir.display(),
                    manifest.revision
                ),
            });
        }
        let short = short_revision(&revision);
        let named = dir
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.ends_with(&format!("-{short}")));
        if !named {
            return Err(L2dError::Refused {
                reason: format!(
                    "the baseline scorer in {} has revision {revision}, but the directory \
                     name does not end in -{short}",
                    dir.display()
                ),
            });
        }

        let model = LogReg::from_parts(weights, bias).map_err(|error| not_a_scorer(dir, error))?;
        let fitted_texts = manifest
            .fitted_texts
            .as_ref()
            .map(|stated| read_fitted_texts(dir, stated))
            .transpose()?;
        Ok(Self {
            settings,
            hasher,
            model,
            revision,
            report,
            fitting_inputs: manifest.fitting_inputs,
            fitted_texts,
            rules,
            origin: origin.map(Box::new),
        })
    }
}

/// Reads and verifies what a scorer of format 3 keeps beside its model: the redaction
/// rules of `baseline.json` (their stated digest and count of patterns), and the copies
/// of the mark sets (their stated SHA-256, their names and labels, and that the mark
/// set carries the same rules). Nothing for a scorer of format 1 or 2.
fn read_rules_and_marks(
    dir: &Path,
    manifest: &Manifest,
) -> Result<(RedactionRules, Option<MarkSetOrigin>), L2dError> {
    let Some(stated) = &manifest.redactions else {
        return Ok((RedactionRules::none(), None));
    };
    let unusable = |entry: &str, why: String| {
        not_a_scorer(
            dir,
            format!("the entry {entry} of {MANIFEST_FILE} is not usable: {why}"),
        )
    };
    let rules = RedactionRules::loaded(stated.rules.clone())
        .map_err(|error| unusable("redactions", error.to_string()))?;
    if rules.content_sha256() != stated.sha256 {
        return Err(unusable(
            "redactions",
            "its rules do not have the SHA-256 it states".into(),
        ));
    }
    let patterns = stated
        .rules
        .iter()
        .filter(|rule| rule.kind == RedactionKind::Pattern)
        .count() as u64;
    if patterns != stated.pattern_rules {
        return Err(unusable(
            "redactions",
            format!(
                "it states {} pattern rules but holds {patterns}",
                stated.pattern_rules
            ),
        ));
    }
    let Some(marks) = &manifest.mark_set else {
        return Ok((rules, None));
    };
    // The names are compared, never used: only the files of this directory are opened.
    let copy = |file: &str, expected: &str, name: &str, sha256: &str| {
        if file != expected {
            return Err(unusable(
                "mark_set",
                format!("it names a file other than {expected}"),
            ));
        }
        let bytes = read_scorer_file(dir, expected)?;
        if !content_sha256(&bytes).eq_ignore_ascii_case(sha256) {
            return Err(unusable(
                "mark_set",
                format!("{expected} does not have the SHA-256 it states"),
            ));
        }
        let set = MarkSet::from_file_bytes(&bytes, &dir.join(expected), name)?;
        Ok((set, bytes))
    };
    let (set, set_bytes) = copy(&marks.file, MARK_SET_FILE, &marks.name, &marks.sha256)?;
    if set.label() != marks.label {
        return Err(unusable(
            "mark_set",
            "its label is not that of the mark set".into(),
        ));
    }
    if set.redactions() != rules.rules() {
        return Err(unusable(
            "mark_set",
            "the mark set does not carry the rules of the entry redactions".into(),
        ));
    }
    let other = match &marks.other {
        OtherFile::Unmarked => None,
        OtherFile::MarkSet { name, file, sha256 } => {
            Some(copy(file, OTHER_MARK_SET_FILE, name, sha256)?)
        }
    };
    let origin = MarkSetOrigin::new(set, set_bytes, other, marks.counts);
    Ok((rules, Some(origin)))
}

/// Reads and verifies the hash file `baseline.json` describes under `fitted_texts`.
fn read_fitted_texts(dir: &Path, stated: &FittedTextsFile) -> Result<FittedTexts, L2dError> {
    let unusable = |why: String| {
        not_a_scorer(
            dir,
            format!("the entry fitted_texts of {MANIFEST_FILE} is not usable: {why}"),
        )
    };
    // The name is compared, never used: only the one file of this directory is opened.
    if stated.file != FITTED_TEXTS_FILE {
        return Err(unusable(format!(
            "it names a file other than {FITTED_TEXTS_FILE}"
        )));
    }
    if stated.hash != TEXT_HASH_NAME {
        return Err(unusable(format!(
            "it states the hash rule '{}', expected '{TEXT_HASH_NAME}'",
            stated.hash
        )));
    }
    let bytes = read_scorer_file(dir, FITTED_TEXTS_FILE)?;
    let found_sha256 = content_sha256(&bytes);
    let texts = FittedTexts::from_file_bytes(bytes, stated.complete)
        .map_err(|why| unusable(format!("{FITTED_TEXTS_FILE} does not verify: {why}")))?;
    if texts.len() != stated.count {
        return Err(unusable(format!(
            "it states {} fitted texts, but {FITTED_TEXTS_FILE} holds {}",
            stated.count,
            texts.len()
        )));
    }
    if !found_sha256.eq_ignore_ascii_case(&stated.sha256) {
        return Err(unusable(format!(
            "{FITTED_TEXTS_FILE} does not have the SHA-256 it states"
        )));
    }
    Ok(texts)
}
