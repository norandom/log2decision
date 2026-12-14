//! Select an input adapter and read the
//! logs with the requested settings.

use super::{
    Args, BatchPlan, Component, Csic2010Adapter, DEFAULT_MAX_RECORD_BYTES, InputAdapter,
    InputSummary, L2dError, LabelledAdapter, LabelledFormat, LinesAdapter, LogsFrame,
    MAX_ENTRIES_AT_ONCE, MAX_RECORD_BYTES, MemoryBudget, Path, PathBuf, ProjectPaths, ValueEnum,
    ZipInputSettings, invalid, refused,
};

/// How an input file is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum AdapterChoice {
    /// By the file extension: .csv, .jsonl or .ndjson as labelled data, anything else
    /// as one log per line
    Auto,
    /// One log per line, unlabelled
    Lines,
    /// Comma-separated values with a header row
    Csv,
    /// One JSON object per line
    Jsonl,
    /// The HTTP CSIC 2010 dataset (data/csic-2010/csic_database.csv unless --input)
    Csic2010,
    /// A zip archive of text logs, one log per line in every entry; read by `ingest`,
    /// `mark` and `baseline score`
    Zip,
}

/// The options that name an input; on every command that reads one.
#[derive(Debug, Clone, Args)]
pub struct InputArgs {
    /// The file to read: a path, or a path below the project's data directory
    #[arg(long, value_name = "PATH")]
    pub input: Option<PathBuf>,

    /// How the file is read
    #[arg(long, value_enum, value_name = "ADAPTER", default_value_t = AdapterChoice::Auto)]
    pub adapter: AdapterChoice,

    /// csv, jsonl: the column or key with the log text [default: text]
    #[arg(long, value_name = "NAME")]
    pub text_column: Option<String>,

    /// csv, jsonl: the column or key with the label good or bad [default: label]
    #[arg(long, value_name = "NAME", conflicts_with = "no_labels")]
    pub label_column: Option<String>,

    /// csv, jsonl: the data has no label column; every log is read as unlabelled
    #[arg(long)]
    pub no_labels: bool,

    /// csv, jsonl: the column or key with the group key [default: no groups]
    #[arg(long, value_name = "NAME")]
    pub group_column: Option<String>,
}

/// The options that say how a zip archive is read; on the commands that read one.
#[derive(Debug, Clone, Default, Args)]
pub struct ArchiveArgs {
    /// zip: read only the entries whose path matches this pattern; may be given
    /// several times. `*` and `?` also match `/`, so `*.log` selects the logs of every
    /// directory [default: every entry]
    #[arg(long = "entry", value_name = "PATTERN")]
    pub entries: Vec<String>,

    /// zip: skip records longer than this, in bytes or as 64KB, 1MB (multiples of
    /// 1,024) [default: 64KB, at most 1MB]
    #[arg(long, value_name = "SIZE", value_parser = record_bytes)]
    pub max_record_bytes: Option<u64>,

    /// zip: how many entries are read at the same time, 1 to 8; each takes about 19 MiB
    /// of the memory limit (with the default maximum record length), and a number that
    /// does not fit is refused. The results do not depend on it [default: `ingest` 2
    /// when their readers take at most an eighth of what the memory limit leaves,
    /// otherwise 1; `baseline score` 1, as more were measured no faster for it]
    #[arg(long, value_name = "N", value_parser = entries_at_once)]
    pub entries_at_once: Option<usize>,
}

/// How many entries a command reads at once when the analyst gives no number (task
/// 1.19, measured on the AIT archive under 512 MB).
#[derive(Debug, Clone, Copy)]
pub enum AtOnceDefault {
    /// The reader's own default: two entries when their readers fit an eighth of what
    /// the memory limit leaves, otherwise one. `ingest`: reading is most of its time,
    /// and two entries at once were faster.
    WhenTheyFit,
    /// One entry at a time. `baseline score`: scoring on the calling thread takes most
    /// of its time, and more entries at once were not faster but held more memory.
    One,
}

/// Reads the value of `--entries-at-once`.
fn entries_at_once(text: &str) -> Result<usize, String> {
    match text.parse::<usize>() {
        Ok(count) if (1..=MAX_ENTRIES_AT_ONCE).contains(&count) => Ok(count),
        _ => Err(format!(
            "the entries read at once are a whole number from 1 to {MAX_ENTRIES_AT_ONCE}"
        )),
    }
}

/// Reads the value of `--max-record-bytes`.
pub(in crate::cmd) fn record_bytes(text: &str) -> Result<u64, String> {
    let bytes = l2d_core::memory::parse_memory_size(text).map_err(|error| match error {
        L2dError::InvalidInput { detail } => detail,
        other => other.to_string(),
    })?;
    if bytes == 0 || bytes > MAX_RECORD_BYTES {
        return Err(format!(
            "the maximum record length is 1 to {MAX_RECORD_BYTES} bytes (1MB)"
        ));
    }
    Ok(bytes)
}

impl ArchiveArgs {
    /// How the archive is read; `at_once` says how many entries are read at once when
    /// `--entries-at-once` is not given.
    pub fn settings(&self, at_once: AtOnceDefault) -> ZipInputSettings {
        ZipInputSettings {
            entries: self.entries.clone(),
            max_record_bytes: self.max_record_bytes.unwrap_or(DEFAULT_MAX_RECORD_BYTES),
            entries_at_once: self.entries_at_once.or(match at_once {
                AtOnceDefault::WhenTheyFit => None,
                AtOnceDefault::One => Some(1),
            }),
        }
    }

    /// The analyst error of an option for archives on an input that is not read as
    /// one. `further` are the command's own options for archives and whether each was
    /// given.
    pub fn refuse_for_other_input(&self, further: &[(&str, bool)]) -> Result<(), L2dError> {
        let own = [
            ("--entry", !self.entries.is_empty()),
            ("--max-record-bytes", self.max_record_bytes.is_some()),
            ("--entries-at-once", self.entries_at_once.is_some()),
        ];
        match own.iter().chain(further).find(|(_, given)| *given) {
            None => Ok(()),
            Some((option, _)) => Err(invalid(format!(
                "`{option}` applies to zip archives; this input is not read as one (a file \
                 named .zip is, and any file with `--adapter zip`)"
            ))),
        }
    }
}

/// An input as it was read.
pub struct Input {
    pub logs: LogsFrame,
    pub summary: InputSummary,
    pub plan: BatchPlan,
    /// The adapter that read it: `lines`, `csv`, `jsonl` or `csic2010`.
    pub adapter: &'static str,
}

/// Where an input is: the path as given when something is there, otherwise the same
/// path below the project's data directory (requirement 10.4). What is at neither is
/// missing, named with the place it was expected at (requirement 10.5).
///
/// A directory is not an input and not a missing one: it is an analyst error that says
/// so (the `csic2010` adapter alone takes a directory, the one that holds its file).
fn locate_input(paths: &ProjectPaths, given: &Path) -> Result<PathBuf, L2dError> {
    let not_a_file = |path: &Path| {
        invalid(format!(
            "`--input` {} is a directory; give the file to read",
            path.display()
        ))
    };
    if given.is_dir() {
        return Err(not_a_file(given));
    }
    if given.exists() {
        return Ok(given.to_path_buf());
    }
    let below_data = given.is_relative()
        && given
            .components()
            .all(|component| matches!(component, Component::Normal(_) | Component::CurDir));
    if !below_data {
        return Err(L2dError::Missing {
            item: format!("input {}", given.display()),
            expected_at: given.to_path_buf(),
        });
    }
    let in_data = paths.data_dir().join(given);
    if in_data.is_dir() {
        return Err(not_a_file(&in_data));
    }
    if in_data.exists() {
        return Ok(in_data);
    }
    Err(L2dError::Missing {
        item: format!(
            "input {} (not at that path from the current directory either)",
            given.display()
        ),
        expected_at: in_data,
    })
}

fn input_required() -> L2dError {
    invalid("`--input` is required: the file to read")
}

/// The adapter that reads the input: the one the analyst chose, or the one the file
/// extension says (.zip in any case: a zip archive). Options that apply to the csv and
/// jsonl adapters alone are an analyst error with any other adapter.
fn chosen_adapter(args: &InputArgs) -> Result<AdapterChoice, L2dError> {
    let by_extension = |path: &Path| match LabelledFormat::from_path(path) {
        Ok(LabelledFormat::Csv) => AdapterChoice::Csv,
        Ok(LabelledFormat::Jsonl) => AdapterChoice::Jsonl,
        Err(_) => {
            let zip = path
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("zip"));
            if zip {
                AdapterChoice::Zip
            } else {
                AdapterChoice::Lines
            }
        }
    };
    let adapter = match (args.adapter, &args.input) {
        (AdapterChoice::Auto, Some(path)) => by_extension(path),
        (AdapterChoice::Auto, None) => return Err(input_required()),
        (chosen, _) => chosen,
    };
    let labelled = matches!(adapter, AdapterChoice::Csv | AdapterChoice::Jsonl);
    if !labelled {
        let name = match adapter {
            AdapterChoice::Lines => "lines",
            AdapterChoice::Zip => "zip",
            _ => "csic2010",
        };
        for (option, given) in [
            ("--text-column", args.text_column.is_some()),
            ("--label-column", args.label_column.is_some()),
            ("--no-labels", args.no_labels),
            ("--group-column", args.group_column.is_some()),
        ] {
            if given {
                return Err(invalid(format!(
                    "`{option}` applies to the csv and jsonl adapters; this input is read by \
                     the {name} adapter"
                )));
            }
        }
    }
    Ok(adapter)
}

/// Where the zip archive is that the options name; `None` when they name another kind
/// of input (requirement 13.1). An archive is read with `ZipInput`, in batches that are
/// not kept, so it does not come through [`read_input`].
pub fn archive_input(paths: &ProjectPaths, args: &InputArgs) -> Result<Option<PathBuf>, L2dError> {
    if chosen_adapter(args)? != AdapterChoice::Zip {
        return Ok(None);
    }
    match &args.input {
        Some(path) => locate_input(paths, path).map(Some),
        None => Err(input_required()),
    }
}

/// Reads the input the options name, in batches within `budget`.
pub fn read_input(
    paths: &ProjectPaths,
    args: &InputArgs,
    budget: &mut MemoryBudget,
) -> Result<Input, L2dError> {
    let adapter = chosen_adapter(args)?;
    let located = |given: &Option<PathBuf>| match given {
        Some(path) => locate_input(paths, path),
        None => Err(input_required()),
    };
    let (name, (logs, summary, plan)) = match adapter {
        // The other commands need all logs at once; an archive is read in batches that
        // are not kept. `l2d ingest` and `l2d baseline score` read one that way.
        AdapterChoice::Zip => {
            return Err(refused(
                "this command does not read zip archives yet; `l2d ingest` reads one and \
                 reports its entries and records, and `l2d baseline score` scores one into \
                 result parts",
            ));
        }
        AdapterChoice::Csic2010 => {
            let path = match &args.input {
                Some(path) if path.exists() => Csic2010Adapter::locate(paths, Some(path))?,
                Some(path) => locate_input(paths, path)?,
                None => Csic2010Adapter::locate(paths, None)?,
            };
            ("csic2010", Csic2010Adapter::new().read_with(&path, budget)?)
        }
        AdapterChoice::Lines => (
            "lines",
            LinesAdapter.read_with(&located(&args.input)?, budget)?,
        ),
        AdapterChoice::Csv | AdapterChoice::Jsonl | AdapterChoice::Auto => {
            let (name, format) = if adapter == AdapterChoice::Jsonl {
                ("jsonl", LabelledFormat::Jsonl)
            } else {
                ("csv", LabelledFormat::Csv)
            };
            let mut reader = LabelledAdapter::new(format);
            if let Some(column) = &args.text_column {
                reader.text_column = column.clone();
            }
            if let Some(column) = &args.label_column {
                reader.label_column = Some(column.clone());
            }
            if args.no_labels {
                reader.label_column = None;
            }
            reader.group_column = args.group_column.clone();
            (name, reader.read_with(&located(&args.input)?, budget)?)
        }
    };
    Ok(Input {
        logs,
        summary,
        plan,
        adapter: name,
    })
}
