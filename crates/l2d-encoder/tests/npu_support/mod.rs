//! Shared by the hardware tests of task 2.12 (`npu_rows/`, `npu_throughput/`,
//! `npu_quality.rs`): the preconditions of a run on the NPU, the opening of a session on
//! the Vitis AI provider with its cache and placement report, the trained models and the
//! CSIC texts, and process measurements.
//!
//! Like the gate of task 2.2 these tests are asked for explicitly, so they fail when they
//! cannot prove what they are for (no runtime directory, no NPU, a Python interpreter on
//! `PATH`, no trained model) and skip only with `L2D_GATE_ALLOW_SKIP=1`.
//!
//! Where things are (environment variables, all read here):
//! - `L2D_RUNTIME_DIR`: the runtime files (default `runtime/ryzenai/` of the workspace);
//! - `L2D_NPU_WORK_DIR`: everything these tests write (provider caches, edited models,
//!   the scratch project, vectors); default: `l2d-npu-work` in the temporary directory;
//! - `L2D_SCIENCE_DIR`: the directory with the published model of task 2.1
//!   (`split17-f0-s0-strip-bce-norm-unit.{int8.onnx,f32.onnx,table.bin}`, `record.json`);
//! - `L2D_SCIENCE_RUNS`: the directory with the fold runs of task 2.1 (`npu_quality.rs`);
//! - `L2D_CSIC_CSV`: `csic_database.csv` (default `data/csic-2010/` of the workspace).
#![allow(dead_code)]

pub mod quality;
pub mod resources;

use std::path::{Path, PathBuf};
use std::time::Instant;

use l2d_core::{Csic2010Adapter, L2dError, Label, ProjectPaths};
use l2d_encoder::{
    CheckDepth, EncoderArch, EncoderPackage, InputMode, NpuStatus, PackageParts, RuntimeFiles,
};
use ort::environment::Environment;
use ort::ep::{ArbitrarilyConfigurableExecutionProvider, Vitis};
use ort::session::Session;

pub const ALLOW_SKIP_VARIABLE: &str = "L2D_GATE_ALLOW_SKIP";
pub use l2d_encoder::session::REPORT_FILE;
use l2d_encoder::session::REPORT_VARIABLE;

mod height_encoder;
mod rig;

// Each test binary uses a different subset of the hardware support.
#[allow(unused_imports)]
pub use height_encoder::{HeightEncoder, Stages};
#[allow(unused_imports)]
pub use rig::Opened;
pub use rig::{Model, Open, Rig};
/// The published model of task 2.1 (fitted without the three endpoints of the 1.7 split).
pub const PUBLISHED_STEM: &str = "split17-f0-s0-strip-bce-norm-unit";

pub fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

pub fn skip_allowed() -> bool {
    std::env::var_os(ALLOW_SKIP_VARIABLE).is_some_and(|value| value != "0" && !value.is_empty())
}

/// The test cannot run on this host: a failure, unless a skip was asked for.
pub fn skip(tag: &str, reason: &str) {
    assert!(
        skip_allowed(),
        "the hardware test could not run: {reason} (set {ALLOW_SKIP_VARIABLE}=1 to skip instead \
         of failing)"
    );
    println!("{tag}: SKIPPED ({ALLOW_SKIP_VARIABLE} is set): {reason}");
}

/// A path in the plain drive form the provider was proven with (no `\\?\` prefix).
pub fn plain(path: &Path) -> PathBuf {
    let resolved = path
        .canonicalize()
        .unwrap_or_else(|error| panic!("resolving {}: {error}", path.display()));
    PathBuf::from(
        resolved
            .to_string_lossy()
            .trim_start_matches(r"\\?\")
            .to_string(),
    )
}

fn pythons_on_path() -> Vec<PathBuf> {
    let mut real = Vec::new();
    let Some(path) = std::env::var_os("PATH") else {
        return real;
    };
    for dir in std::env::split_paths(&path) {
        for name in ["python.exe", "python3.exe", "py.exe", "pythonw.exe"] {
            let candidate = dir.join(name);
            // A zero-length entry is an app execution alias, not an interpreter.
            if std::fs::symlink_metadata(&candidate).is_ok_and(|meta| meta.len() > 0) {
                real.push(candidate);
            }
        }
    }
    real
}

/// Node counts of the provider's placement report: since task 2.6 the reader of the
/// library (`l2d_encoder::session`), which the session itself decides by.
pub use l2d_encoder::PlacementReport as Placement;

pub fn placement_from_report(report: &str) -> Result<Placement, String> {
    Placement::parse(report)
}

/// The directory an environment variable names, or a failure (a skip on request).
pub fn directory_from(tag: &str, variable: &str, what: &str) -> Option<PathBuf> {
    match std::env::var_os(variable).filter(|value| !value.is_empty()) {
        Some(dir) if Path::new(&dir).is_dir() => Some(PathBuf::from(dir)),
        Some(dir) => {
            skip(
                tag,
                &format!("{variable} names {dir:?}, which is not a directory ({what})"),
            );
            None
        }
        None => {
            skip(tag, &format!("{variable} is not set ({what})"));
            None
        }
    }
}

pub fn read(path: &Path) -> Vec<u8> {
    resources::file(path);
    std::fs::read(path).unwrap_or_else(|error| panic!("reading {}: {error}", path.display()))
}

/// The published model of task 2.1 packaged into a scratch project below the work
/// directory, as `EncoderPackage` (payload mode: the model was fitted on the payload).
pub fn published_package(rig: &Rig, science_dir: &Path) -> EncoderPackage {
    published_package_in(&ProjectPaths::new(rig.dir("project")), science_dir)
}

/// The published model of task 2.1 as a package of the project `paths`.
pub fn published_package_in(paths: &ProjectPaths, science_dir: &Path) -> EncoderPackage {
    let file = |suffix: &str| read(&science_dir.join(format!("{PUBLISHED_STEM}{suffix}")));
    let model = file(".int8.onnx");
    let float = file(".f32.onnx");
    let table = file(".table.bin");
    let record = read(&science_dir.join("record.json"));
    let written = EncoderPackage::write(
        paths,
        &PackageParts {
            name: "csic-science-2.1",
            arch: EncoderArch::V1,
            input_mode: InputMode::Payload,
            model_int8: &model,
            table: &table,
            training_record: &record,
            model_f32: Some(&float),
        },
    )
    .unwrap_or_else(|error| panic!("packaging the published model: {error}"));
    let dir = written.package.dir().to_path_buf();
    EncoderPackage::open(paths, &dir).unwrap_or_else(|error| panic!("{error}"))
}

/// What a hardware test of `EncoderSession` (task 2.6) needs before it opens a session:
/// the preconditions of [`Rig::prepare`] without loading the runtime (the session loads
/// it itself), and a scratch project below the work directory, whose `runtime/cache/`
/// takes the provider's cache. `None` when the test was skipped on request.
pub fn session_project(tag: &'static str) -> Option<ProjectPaths> {
    let runtime_dir = ProjectPaths::new(workspace_root())
        .runtime_files_dir(l2d_core::paths::runtime_dir_from_environment().as_deref());
    if let Err(error @ L2dError::Missing { .. }) =
        RuntimeFiles::check(&runtime_dir, CheckDepth::Fast)
    {
        skip(tag, &error.to_string());
        return None;
    }
    let npu = NpuStatus::query().unwrap_or_else(|error| panic!("{error}"));
    if !npu.is_present() {
        for line in npu.log_lines() {
            println!("{tag}: {line}");
        }
        skip(tag, "no AMD NPU device on this host");
        return None;
    }
    let pythons = pythons_on_path();
    assert!(
        pythons.is_empty() || skip_allowed(),
        "PATH has a Python interpreter, so this run does not show that none is needed: \
         {pythons:?}"
    );
    let work_dir = std::env::var_os("L2D_NPU_WORK_DIR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("l2d-npu-work"));
    let project = work_dir.join("session-project");
    std::fs::create_dir_all(&project)
        .unwrap_or_else(|error| panic!("creating {}: {error}", project.display()));
    println!(
        "{tag}: runtime files {}; scratch project {}; {} build",
        runtime_dir.display(),
        project.display(),
        if cfg!(debug_assertions) {
            "DEBUG (timings mean nothing)"
        } else {
            "release"
        }
    );
    Some(ProjectPaths::new(plain(&project)))
}

/// One distinct CSIC text with its label and its group (the URL path).
pub struct CsicLog {
    pub text: String,
    pub bad: bool,
    pub group: String,
}

/// CSIC's distinct texts in order of first occurrence.
pub fn csic_logs() -> Vec<CsicLog> {
    let supplied = std::env::var_os("L2D_CSIC_CSV").map(PathBuf::from);
    let path = Csic2010Adapter::locate(&ProjectPaths::new(workspace_root()), supplied.as_deref())
        .unwrap_or_else(|error| panic!("{error} (set L2D_CSIC_CSV to csic_database.csv)"));
    let logs = resources::csic(&path);
    resources::copied_logs(&logs);
    logs.records()
        .map(|record| CsicLog {
            bad: match record.label {
                Label::Bad => true,
                Label::Good => false,
                Label::Unknown => panic!("a CSIC record without a label"),
            },
            group: record.group.expect("CSIC records carry their URL path"),
            text: record.text,
        })
        .collect()
}

pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (norm(a) * norm(b))
}

/// Squared L2 distance.
pub fn distance2(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
        .sum()
}

/// The value at the quantile `q` (0 to 1) of sorted values.
pub fn quantile(sorted: &[f64], q: f64) -> f64 {
    assert!(!sorted.is_empty());
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

/// CPU seconds (kernel and user) this process has used so far.
pub fn process_cpu_seconds() -> f64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let zero = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: four valid out-pointers and the pseudo-handle of this process.
    let ok = unsafe {
        GetProcessTimes(
            GetCurrentProcess(),
            &mut created,
            &mut exited,
            &mut kernel,
            &mut user,
        )
    };
    assert_ne!(ok, 0, "GetProcessTimes failed");
    let ticks = |time: FILETIME| {
        (u64::from(time.dwHighDateTime) << 32 | u64::from(time.dwLowDateTime)) as f64
    };
    (ticks(kernel) + ticks(user)) / 1e7
}

/// (working set now, peak working set, private commit now), in bytes.
pub fn process_memory() -> (u64, u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: a zeroed counters structure of the size passed, and this process's handle.
    let counters = unsafe {
        let mut counters: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        let size = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        counters.cb = size;
        assert_ne!(
            K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size),
            0,
            "GetProcessMemoryInfo failed"
        );
        counters
    };
    (
        counters.WorkingSetSize as u64,
        counters.PeakWorkingSetSize as u64,
        counters.PagefileUsage as u64,
    )
}

pub fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}
