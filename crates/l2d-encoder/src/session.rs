//! `EncoderSession`: log texts become vectors on the NPU (task 2.6; requirements 1.5,
//! 4.1, 4.3, 4.4, 4.6, 4.7).
//!
//! # NPU only
//!
//! The encoder runs on the NPU or not at all (owner, 2026-11-13). There is no CPU
//! provider run in this crate, no fallback and no flag that allows one. Opening fails
//! with a typed error that carries the reason ([`EncoderError`]) when
//!
//! - the runtime files are missing or are not the built release's
//!   ([`RuntimeFiles::check`], before anything is loaded);
//! - the host has no AMD NPU device, which is also what a missing driver looks like
//!   ([`NpuStatus::query`]);
//! - the package's model cannot be rewritten into the layout the NPU computes right
//!   ([`provider_model`]);
//! - the provider does not open the model, its placement report does not show that the
//!   model runs on the NPU ([`PlacementReport::npu_only`]), or the session's first run
//!   was not executed by the provider ([`ExecutedNodes::npu_only`]).
//!
//! The last two checks are what requirement 4.4 rests on. The provider option
//! `error_on_failure` does not make a session NPU only: when the provider's compiler
//! fails, the session opens all the same and runs every node on the CPU (task 2.12). So
//! the report the provider writes is read, and the session is refused unless the only
//! nodes on the CPU are the `QuantizeLinear` that reads the model input and the
//! `DequantizeLinear` that produces the model output.
//!
//! The report alone is not enough either. It is written when the provider compiles; a
//! start from the cache finds the report of that earlier compilation and the provider
//! does not write it again. With a `context.json` in the cache folder that the provider
//! could not read, it opened a session without an error that ran the model on the CPU,
//! seven times slower and with other vectors, beside a report that said 33 of 35 nodes
//! on the NPU (found in task 2.6). So every open also runs the model once, on an image
//! without a text, with ONNX Runtime's profiling on, and reads from the profile which
//! provider executed each node. Profiling ends with that run. Accepted are the
//! provider's own nodes of the parts it compiled (`vitis_ai_ep_<n>`, at least one) and
//! the quantize nodes at the two ends, through the provider or one each on ONNX
//! Runtime's CPU provider; every other node is refused.
//!
//! The session is also created with ONNX Runtime's `session.disable_cpu_ep_fallback=1`.
//! With AMD Ryzen AI 1.9.0 on the reference host the session on the NPU opens with it,
//! and the session of the unreadable `context.json` is then refused by ONNX Runtime
//! itself when it is created; the report and the profile are checked all the same.
//!
//! A model output that is all zeros or not finite for a text is an error of the run
//! ([`EncoderError::Failed`]), not a vector.
//!
//! # What runs
//!
//! The package's 8-bit model, verified again when it is read, rewritten in memory by
//! [`onnx_edit::with_rows_as_height`] so that the texts are the rows of one image
//! `[1, channels, 64, input_bytes]`, and handed to the provider from memory. In the
//! package's own layout (a batch along the first dimension) the NPU computes only the
//! first text of a batch right (task 2.12); in the image layout every row is
//! bit-identical to the text encoded alone, which is requirement 4.6 with tolerance
//! zero. The package is not changed and neither is its revision: the rows per image are
//! the session's choice. One session, [`ROWS_PER_IMAGE`] rows, float input.
//!
//! The provider's compiled model is cached below the project's `runtime/cache/` in a
//! folder named by [`encode::provider_cache_key`]: the revision, the runtime release,
//! the rewritten model bytes and the provider options. The provider looks at nothing but
//! that name, so everything that changes what it compiles is in it.
//!
//! # Memory
//!
//! A session holds fixed buffers, whatever the number and the length of the texts
//! ([`ImageEncoder::held_bytes`]; for architecture v1 at 64 rows 4,409,856 bytes): the
//! image (4,194,304 bytes), the byte table twice (65,536 bytes each: the codec's and a
//! copy in channel order), the bytes of one image's texts (16,384), a length and the
//! flags per row (512 and 2,048), the model's output (32,768) and one image's vectors
//! (32,768). What the runtime and the provider hold on top is theirs and is not
//! derived here: it is measured as the process figure in `tests/npu_session/throughput.rs`.
//! [`EncoderSession::encode`] returns vectors the caller owns (512 bytes of values per
//! text for dimension 128); [`EncoderSession::encode_into`] appends them to one buffer.

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use l2d_core::L2dError;

use crate::npu::{ComputeAccelerator, NpuMatch, NpuStatus};
use crate::runtime::RuntimeFiles;

mod device_session;
mod image_encoding;
mod placement;
mod provider_input;
mod run_record;
mod runtime_load;

pub use device_session::EncoderSession;
pub use image_encoding::{EncodeStats, Encoded, ImageModel};
pub use placement::{
    COMPILED_PART_PREFIX, CPU_PROVIDER, ExecutedNodes, PlacementReport, ReportNode, VITIS_PROVIDER,
};
pub use provider_input::{ProviderModel, provider_model};
pub use run_record::SessionInfo;

pub(crate) use runtime_load::{plain, runtime};

// Named by intra-doc links only.
#[cfg(doc)]
use crate::{encode, onnx_edit};

use crate::encode::RowImage;

/// The rows of the image a session runs: 64 texts per run (task 2.12).
pub const ROWS_PER_IMAGE: u32 = 64;

/// The environment variable that makes the provider write its placement report, and the
/// file name it is set to. The report lands in the model's cache folder.
pub const REPORT_VARIABLE: &str = "XLNX_ONNX_EP_REPORT_FILE";
pub const REPORT_FILE: &str = "vitisai_ep_report.json";

/// The provider options a session sets besides the place of the cache, each with its
/// value. They are part of the cache key. `enable_cache_file_io_in_mem` = 0 keeps the
/// compiled model on disk, so that a later start does not compile.
pub const PROVIDER_OPTIONS: &[(&str, &str)] = &[("enable_cache_file_io_in_mem", "0")];

/// Why a session could not be opened or a run failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncoderError {
    /// A runtime file or the runtime directory is not there.
    RuntimeMissing { file: String, expected_at: PathBuf },
    /// The runtime directory holds something else than the built release's files.
    RuntimeRefused { reason: String },
    /// The NPU cannot be used: no device (or no driver), the provider did not open the
    /// model, or the model would not run on the NPU. Nothing is encoded.
    NpuUnavailable { reason: String },
    /// The package's model cannot be made into what the NPU is fed.
    ModelRefused { reason: String },
    /// The runtime failed.
    Failed { detail: String },
}

impl std::fmt::Display for EncoderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EncoderError::RuntimeMissing { file, expected_at } => write!(
                f,
                "the encoder cannot run: missing {file}: expected at {}",
                expected_at.display()
            ),
            EncoderError::RuntimeRefused { reason } => {
                write!(f, "the encoder cannot run: the runtime files: {reason}")
            }
            EncoderError::NpuUnavailable { reason } => write!(
                f,
                "the NPU cannot be used, nothing was encoded (the encoder runs on the NPU \
                 only): {reason}"
            ),
            EncoderError::ModelRefused { reason } => {
                write!(f, "the encoder cannot run: its model: {reason}")
            }
            EncoderError::Failed { detail } => write!(f, "the encoder failed: {detail}"),
        }
    }
}

impl std::error::Error for EncoderError {}

impl From<EncoderError> for L2dError {
    fn from(error: EncoderError) -> Self {
        match error {
            EncoderError::RuntimeMissing { file, expected_at } => L2dError::Missing {
                item: file,
                expected_at,
            },
            EncoderError::Failed { .. } => L2dError::Runtime {
                detail: error.to_string(),
            },
            refused => L2dError::Refused {
                reason: refused.to_string(),
            },
        }
    }
}

fn failed(what: &str, error: impl std::fmt::Display) -> EncoderError {
    EncoderError::Failed {
        detail: format!("{what}: {error}"),
    }
}

/// Texts in, unit vectors out, around an [`ImageModel`]: the texts are written into the
/// one image buffer, [`RowImage::rows`] at a time, the model runs once per image, and
/// each row of its output becomes the vector of the row's text.
pub struct ImageEncoder<M> {
    model: M,
    image: RowImage,
    dimension: usize,
    /// The model's output of one image, `dimension * rows`.
    output: Box<[f32]>,
    /// The vectors of one image, `rows * dimension`.
    vectors: Box<[f32]>,
    stats: EncodeStats,
}

/// What must hold before the runtime is loaded: the runtime files passed their check
/// and the host has the NPU. The device is looked for only when the files are right.
fn preconditions(
    files: Result<RuntimeFiles, L2dError>,
    npu: impl FnOnce() -> Result<NpuStatus, L2dError>,
) -> Result<(RuntimeFiles, ComputeAccelerator, NpuMatch), EncoderError> {
    let files = files.map_err(|error| match error {
        L2dError::Missing { item, expected_at } => EncoderError::RuntimeMissing {
            file: item,
            expected_at,
        },
        L2dError::Refused { reason } => EncoderError::RuntimeRefused { reason },
        other => failed("checking the runtime files", other),
    })?;
    match npu().map_err(|error| failed("looking for the NPU", error))? {
        NpuStatus::Present { taken, matched, .. } => Ok((files, taken, matched)),
        absent @ NpuStatus::Absent { .. } => Err(EncoderError::NpuUnavailable {
            reason: absent.log_lines().join("; "),
        }),
    }
}

/// `time` as `YYYY-MM-DDTHH:MM:SSZ` (UTC, proleptic Gregorian calendar).
pub(crate) fn utc_timestamp(time: SystemTime) -> String {
    let seconds = time
        .duration_since(UNIX_EPOCH)
        .map(|since| since.as_secs())
        .unwrap_or(0);
    let (days, rest) = (seconds / 86_400, seconds % 86_400);
    // Days since 1970-01-01 to a civil date (Howard Hinnant's `civil_from_days`).
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let day_of_era = z.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
    let month = if shifted_month < 10 {
        shifted_month + 3
    } else {
        shifted_month - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rest / 3_600,
        rest % 3_600 / 60,
        rest % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files() -> RuntimeFiles {
        RuntimeFiles {
            dir: PathBuf::from("runtime/ryzenai"),
            release: "1.9.0".into(),
            onnxruntime: "1.30.0".into(),
            library: "onnxruntime.dll".into(),
            source: "nuget".into(),
            record: crate::runtime::RecordState::Provisioning,
            refresh: crate::runtime::RecordRefresh::NotNeeded,
            hashed: Vec::new(),
        }
    }

    fn device(instance_id: &str) -> ComputeAccelerator {
        ComputeAccelerator {
            instance_id: instance_id.into(),
            description: "NPU Compute Accelerator Device".into(),
            driver_version: "32.0.203.329".into(),
        }
    }

    #[test]
    fn the_runtime_files_come_first_and_the_device_is_not_asked_without_them() {
        let asked = std::cell::Cell::new(false);
        let npu = || {
            asked.set(true);
            Ok(NpuStatus::from_devices(Vec::new()))
        };
        let error = preconditions(
            Err(L2dError::Missing {
                item: "runtime file dyn_dispatch_core.dll".into(),
                expected_at: PathBuf::from("r/dyn_dispatch_core.dll"),
            }),
            npu,
        )
        .unwrap_err();
        assert_eq!(
            error,
            EncoderError::RuntimeMissing {
                file: "runtime file dyn_dispatch_core.dll".into(),
                expected_at: PathBuf::from("r/dyn_dispatch_core.dll"),
            }
        );
        assert!(!asked.get(), "the device query ran without runtime files");

        let error = preconditions(
            Err(L2dError::Refused {
                reason: "onnxruntime.dll has 5 bytes".into(),
            }),
            || panic!("the device query ran"),
        )
        .unwrap_err();
        assert!(
            matches!(&error, EncoderError::RuntimeRefused { reason } if reason.contains("5 bytes"))
        );
    }

    #[test]
    fn a_host_without_the_npu_is_refused_with_the_reason() {
        // No device of the class at all: no NPU, or no driver.
        let error =
            preconditions(Ok(files()), || Ok(NpuStatus::from_devices(Vec::new()))).unwrap_err();
        let EncoderError::NpuUnavailable { reason } = &error else {
            panic!("{error:?}");
        };
        assert!(reason.contains("driver is not installed"), "{reason}");
        let shown = error.to_string();
        assert!(
            shown.contains("NPU only") && shown.contains("nothing was encoded"),
            "{shown}"
        );
        assert!(matches!(L2dError::from(error), L2dError::Refused { .. }));

        // A device of the class that is not AMD's.
        let other = device(r"PCI\VEN_8086&DEV_7D1D&SUBSYS_00000000&REV_04\3&11583659&0&58");
        let error =
            preconditions(Ok(files()), || Ok(NpuStatus::from_devices(vec![other]))).unwrap_err();
        assert!(
            matches!(&error, EncoderError::NpuUnavailable { reason } if reason.contains("AMD")),
            "{error:?}"
        );

        // The device query itself failed.
        let error = preconditions(Ok(files()), || {
            Err(L2dError::Runtime {
                detail: "CM_Get_Device_ID_List failed".into(),
            })
        })
        .unwrap_err();
        assert!(matches!(error, EncoderError::Failed { .. }));

        // The NPU is there: its device and how it was matched are handed on.
        let amd = device(r"PCI\VEN_1022&DEV_17F0&SUBSYS_17F01022&REV_11\4&2F53B1E2&0&0138");
        let (_, taken, matched) = preconditions(Ok(files()), || {
            Ok(NpuStatus::from_devices(vec![amd.clone()]))
        })
        .unwrap();
        assert_eq!((taken, matched), (amd, NpuMatch::KnownDevice));
    }

    #[test]
    fn a_time_is_written_as_a_utc_timestamp() {
        let at = |seconds: u64| utc_timestamp(UNIX_EPOCH + std::time::Duration::from_secs(seconds));
        assert_eq!(at(0), "1970-01-01T00:00:00Z");
        assert_eq!(at(951_782_399), "2000-02-28T23:59:59Z");
        assert_eq!(at(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(at(1_794_564_671), "2026-11-13T10:11:11Z");
        assert_eq!(at(4_107_542_399), "2100-02-28T23:59:59Z");
        assert_eq!(at(4_107_542_400), "2100-03-01T00:00:00Z");
    }

    #[test]
    fn every_error_keeps_its_kind_in_the_tool_wide_envelope() {
        let missing = EncoderError::RuntimeMissing {
            file: "runtime directory".into(),
            expected_at: PathBuf::from("x"),
        };
        assert_eq!(
            L2dError::from(missing).exit_code(),
            l2d_core::error::EXIT_MISSING
        );
        for refused in [
            EncoderError::RuntimeRefused { reason: "r".into() },
            EncoderError::NpuUnavailable { reason: "r".into() },
            EncoderError::ModelRefused { reason: "r".into() },
        ] {
            assert_eq!(
                L2dError::from(refused).exit_code(),
                l2d_core::error::EXIT_REFUSED
            );
        }
        let failure = EncoderError::Failed { detail: "d".into() };
        assert_eq!(
            L2dError::from(failure).exit_code(),
            l2d_core::error::EXIT_RUNTIME
        );
    }
}
