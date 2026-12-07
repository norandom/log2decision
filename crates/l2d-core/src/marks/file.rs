//! The mark set's file: its bytes, saving it whole or not at all, loading it within the
//! budget, the names of the saved mark sets, and comparing two mark sets.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use crate::error::L2dError;
use crate::mark_ids::WORK_BYTES as ID_WORK_BYTES;
use crate::memory::MemoryBudget;
use crate::paths::ProjectPaths;

use super::read::{check_file, parse_file, read_file};
use super::{
    FORMAT, FORMAT_REVIEWED_SELECTION, FORMAT_WITH_REDACTIONS, FileIn, FileOut, KIND, LOAD_FACTOR,
    MARKED_ID_BYTES, MarkQuery, MarkSet, SAVE_BUFFER_BYTES, SAVE_WRITE_BYTES, SAVES, check_name,
    io_failure, not_a_mark_set,
};

impl MarkSet {
    /// The mark set as its file holds it.
    fn file_out(&self) -> FileOut<'_> {
        FileOut {
            format: if matches!(self.query, MarkQuery::ReviewedSelection { .. }) {
                FORMAT_REVIEWED_SELECTION
            } else if self.redactions.is_empty() {
                FORMAT
            } else {
                FORMAT_WITH_REDACTIONS
            },
            kind: KIND,
            name: &self.name,
            label: self.label,
            query: &self.query,
            source: &self.source,
            count: self.count(),
            positions: &self.positions,
            deselected: &self.deselected,
            ids: &self.ids,
            deselected_ids: &self.deselected_ids,
            redactions: &self.redactions,
        }
    }

    /// The bytes [`MarkSet::save`] writes for this mark set: equal mark sets give equal
    /// bytes. A score fitted from the mark set keeps them as its copy of the mark set
    /// (task 1.23). They take about the size of the file in memory.
    pub fn to_file_bytes(&self) -> Result<Vec<u8>, L2dError> {
        serde_json::to_vec_pretty(&self.file_out()).map_err(|error| L2dError::Runtime {
            detail: format!("describing the mark set `{}` failed: {error}", self.name),
        })
    }

    /// The mark set `name` from the bytes of its file, checked as [`MarkSet::load`]
    /// checks a file; `path` names where the bytes came from in a refusal. The caller
    /// counts the memory ([`LOAD_FACTOR`] times the bytes).
    pub fn from_file_bytes(bytes: &[u8], path: &Path, name: &str) -> Result<Self, L2dError> {
        parse_file(bytes, path, name)
    }

    /// Saves the mark set as `<project>/marks/<name>.json` and returns the path.
    ///
    /// The file is whole or absent. When a file of that name holds the same marks
    /// (name, label, query, source and the marked positions or ids), it is replaced,
    /// with the de-selections and redaction rules of this one; when it holds anything
    /// else, the save is
    /// [`L2dError::Refused`] and the file is left as it is.
    ///
    /// Memory: the file is written as a stream through a buffer of
    /// [`SAVE_BUFFER_BYTES`]; the comparison read of a file of the same name is counted
    /// as [`MarkSet::load`] counts it ([`LOAD_FACTOR`] times its size). Either is
    /// refused with the figures when it does not fit what `budget` leaves, and nothing
    /// is written then.
    pub fn save(&self, paths: &ProjectPaths, budget: &MemoryBudget) -> Result<PathBuf, L2dError> {
        self.write_marks(paths, budget, false)
    }

    /// Publish a fresh query. Existing identical bytes can be reused. Analyst
    /// decisions can only be replaced through an explicit refinement operation.
    pub fn save_initial(
        &self,
        paths: &ProjectPaths,
        budget: &MemoryBudget,
    ) -> Result<PathBuf, L2dError> {
        self.write_marks(paths, budget, true)
    }

    fn write_marks(
        &self,
        paths: &ProjectPaths,
        budget: &MemoryBudget,
        initial: bool,
    ) -> Result<PathBuf, L2dError> {
        check_name(&self.name)?;
        let dir = paths.marks_dir();
        let path = paths.mark_set_path(&self.name);
        let operation = format!("saving the mark set `{}`", self.name);
        if let Ok(metadata) = fs::metadata(&path) {
            if metadata.len() < (64 * 1024 / MARKED_ID_BYTES) * 67 {
                budget.require_whole(metadata.len().saturating_mul(LOAD_FACTOR), &operation)?;
            }
            let existing = Self::load(paths, &self.name, budget)?;
            let same = existing.same_marks(self)?;
            if initial && same {
                if existing.same_refinements(self)? {
                    return Ok(path);
                }
                return Err(L2dError::Refused {
                    reason: format!(
                        "the named mark set {} has saved refinements; use it as saved or choose a new name",
                        self.name
                    ),
                });
            }
            if !same {
                return Err(L2dError::Refused {
                    reason: format!(
                        "{} holds another mark set called `{}` (another query, label, source \
                         or other marks); it was left unchanged; choose another name",
                        path.display(),
                        self.name
                    ),
                });
            }
        }
        budget.require_whole(SAVE_BUFFER_BYTES, &operation)?;
        fs::create_dir_all(&dir).map_err(|error| io_failure("creating", &dir, &error))?;
        let temporary = dir.join(format!(
            ".{}.json.saving-{}-{}",
            self.name,
            std::process::id(),
            SAVES.fetch_add(1, Ordering::Relaxed)
        ));
        let write = || -> Result<(), L2dError> {
            let file = fs::File::create(&temporary)
                .map_err(|error| io_failure("creating", &temporary, &error))?;
            let mut out = io::BufWriter::with_capacity(SAVE_WRITE_BYTES, file);
            serde_json::to_writer_pretty(&mut out, &self.file_out()).map_err(|error| {
                L2dError::Runtime {
                    detail: format!(
                        "writing the mark set `{}` to {} failed: {error}",
                        self.name,
                        temporary.display()
                    ),
                }
            })?;
            out.into_inner()
                .map_err(|error| io_failure("writing", &temporary, error.error()))?
                .sync_all()
                .map_err(|error| io_failure("writing", &temporary, &error))
        };
        let written = write().and_then(|()| {
            if initial {
                fs::hard_link(&temporary, &path)
                    .map_err(|error| io_failure("publishing initial marks", &path, &error))?;
                fs::remove_file(&temporary)
                    .map_err(|error| io_failure("removing temporary marks", &temporary, &error))
            } else {
                fs::rename(&temporary, &path)
                    .map_err(|error| io_failure("completing", &path, &error))
            }
        });
        if written.is_err() {
            // Best effort: the failure itself is what the caller has to see.
            let _ = fs::remove_file(&temporary);
        }
        written.map(|()| path)
    }

    /// Loads the mark set `name` from `<project>/marks/<name>.json`.
    ///
    /// Small files are counted at [`LOAD_FACTOR`] times their size plus spill workspace.
    /// Larger files stream canonical, unescaped hexadecimal IDs into bounded sorted
    /// runs, while non-ID metadata is bounded before deserialization. Noncanonical
    /// escaped ID spellings in this streaming path are cleanly refused; this loader
    /// guarantees the format written by [`MarkSet::save`]. A name that cannot be a
    /// mark set's is [`L2dError::InvalidInput`], a file that is not there
    /// [`L2dError::Missing`], and a file that is not a mark set this tool wrote (not
    /// readable, another format or kind, another name, a label other than bad or good,
    /// positions or ids out of order or of the other kind of source, a count that is not
    /// theirs, de-selections that are not marked) [`L2dError::Refused`].
    pub fn load(paths: &ProjectPaths, name: &str, budget: &MemoryBudget) -> Result<Self, L2dError> {
        check_name(name)?;
        let path = paths.mark_set_path(name);
        let metadata = match fs::metadata(&path) {
            Ok(metadata) if metadata.is_file() => metadata,
            _ => {
                return Err(L2dError::Missing {
                    item: format!("mark set `{name}`"),
                    expected_at: path,
                });
            }
        };
        // Below this size neither ID array can reach the deserializer's run size.
        // Otherwise include both external-sort workspaces even on the whole-file path.
        let extra = if metadata.len() >= (64 * 1024 / MARKED_ID_BYTES) * 67 {
            2 * ID_WORK_BYTES
        } else {
            0
        };
        let whole = metadata
            .len()
            .saturating_mul(LOAD_FACTOR)
            .saturating_add(extra);
        if extra == 0 {
            budget.require_whole(whole, &format!("loading the mark set `{name}`"))?;
        }
        if whole <= budget.left_bytes() {
            budget.require_whole(whole, &format!("loading the mark set `{name}`"))?;
            let set = read_file(&path, name)?;
            if set.ids.spilled() || set.deselected_ids.spilled() {
                budget.note_spill();
            }
            return Ok(set);
        }
        let fixed = 2 * (ID_WORK_BYTES + 64 * 1024) + 2 * 8192;
        budget.require_whole(fixed, &format!("streaming the mark set `{name}`"))?;
        let allowance = budget.left_bytes().saturating_sub(fixed) / LOAD_FACTOR;
        budget.require_whole(fixed + allowance * LOAD_FACTOR, "bounded mark-set metadata")?;
        let file = fs::File::open(&path).map_err(|e| io_failure("reading", &path, &e))?;
        let reader =
            io::BufReader::with_capacity(8192, crate::mark_ids::JsonReader::new(file, allowance));
        let file: FileIn = serde_json::from_reader(reader).map_err(|e| {
            not_a_mark_set(
                &path,
                format!("it is not readable within the memory limit: {e}"),
            )
        })?;
        let set = check_file(file, &path, name)?;
        if set.ids.spilled() || set.deselected_ids.spilled() {
            budget.note_spill();
        }
        Ok(set)
    }

    /// The names of the mark sets saved in the project, sorted; none when there is no
    /// `marks/` directory. Files that cannot be a mark set by their name are left out.
    pub fn list(paths: &ProjectPaths) -> Result<Vec<String>, L2dError> {
        let dir = paths.marks_dir();
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(io_failure("reading", &dir, &error)),
        };
        let mut names = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|error| io_failure("reading", &dir, &error))?;
            let file_name = entry.file_name();
            let Some(name) = file_name
                .to_str()
                .and_then(|file_name| file_name.strip_suffix(".json"))
            else {
                continue;
            };
            if check_name(name).is_ok() && entry.path().is_file() {
                names.push(name.to_string());
            }
        }
        names.sort();
        Ok(names)
    }

    /// Whether `other` holds the same marks: everything but the de-selections and the
    /// redaction rules.
    fn same_marks(&self, other: &Self) -> Result<bool, L2dError> {
        Ok(self.name == other.name
            && self.label == other.label
            && self.query == other.query
            && self.source == other.source
            && self.positions == other.positions
            && self.ids.equals(&other.ids)?)
    }

    /// Full equality with disk errors propagated, including de-selections and rules.
    pub fn try_eq(&self, other: &Self) -> Result<bool, L2dError> {
        Ok(self.same_marks(other)? && self.same_refinements(other)?)
    }
    fn same_refinements(&self, other: &Self) -> Result<bool, L2dError> {
        Ok(self.deselected == other.deselected
            && self.deselected_ids.equals(&other.deselected_ids)?
            && self.redactions == other.redactions)
    }
}
