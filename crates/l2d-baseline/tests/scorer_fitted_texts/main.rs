//! The hashes of the texts a baseline scorer was fitted on (task 1.11, requirement 11.1):
//! computed by the fit, saved in `fitted-texts.bin`, verified on load, merged on a save
//! of the same model, and counted in the memory a fit asks for.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use l2d_baseline::scorer::{
    FITTED_TEXTS_FILE, MANIFEST_FILE, TEXT_HASH_BYTES, TEXT_HASH_NAME, WEIGHTS_FILE, text_hash,
};
use l2d_baseline::{BaselineScorer, BaselineSettings};
use l2d_core::input::content_sha256;
use l2d_core::{
    InputAdapter, InputSummary, L2dError, Label, LabelledAdapter, LabelledFormat, LogRecord,
    LogsFrame, MemoryBudget, MemorySettings, ProjectPaths,
};

// The helpers stay here; `make_earlier_form`, which only the tests on the earlier form
// name, goes with them.
mod earlier_form;
mod hashes;

const GIB: u64 = 1024 * 1024 * 1024;

fn fixture() -> &'static (LogsFrame, InputSummary) {
    static FIXTURE: OnceLock<(LogsFrame, InputSummary)> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("tests")
            .join("fixtures")
            .join("mini-labelled.csv");
        LabelledAdapter::new(LabelledFormat::Csv)
            .with_group_column("group")
            .read(&path)
            .expect("the fixture is readable")
    })
}

fn budget() -> MemoryBudget {
    MemoryBudget::observe_with(&MemorySettings::default(), || Ok(8 * GIB)).unwrap()
}

fn small() -> BaselineSettings {
    BaselineSettings {
        buckets: 1_024,
        ..BaselineSettings::default()
    }
}

fn fitted() -> &'static BaselineScorer {
    static FITTED: OnceLock<BaselineScorer> = OnceLock::new();
    FITTED.get_or_init(|| {
        let (logs, summary) = fixture();
        BaselineScorer::fit_with(logs, std::slice::from_ref(summary), &small(), &budget())
            .expect("the fixture fits")
    })
}

struct Scratch {
    root: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let root = std::env::temp_dir().join(format!(
            "l2d-baseline-texts-{}-{}-{name}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        Self { root }
    }

    fn paths(&self) -> ProjectPaths {
        ProjectPaths::new(&self.root)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn files_of(dir: &Path) -> Vec<String> {
    let mut files: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    files.sort();
    files
}

fn refusal(error: L2dError) -> String {
    match error {
        L2dError::Refused { reason } => reason,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// The hash the documentation states: the first 16 bytes of the SHA-256 of the text.
fn documented_hash(text: &str) -> [u8; 16] {
    let hex = content_sha256(text.as_bytes());
    let mut hash = [0_u8; 16];
    for (index, byte) in hash.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[index * 2..index * 2 + 2], 16).unwrap();
    }
    hash
}
