//! Opens the encoder session on the NPU and checks its execution.
//! Holds device admission until after the native encoder has been dropped.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime};

use l2d_core::{Device, ProjectPaths, RunRecord};
use ort::ep::{ArbitrarilyConfigurableExecutionProvider, Vitis};
use ort::session::Session;
use ort::value::TensorRef;

use crate::codec::TextInput;
use crate::encode::RowImage;
use crate::npu::NpuStatus;
use crate::package::EncoderPackage;
use crate::runtime::{CheckDepth, RuntimeFiles};

use super::{
    EncodeStats, Encoded, EncoderError, ExecutedNodes, ImageEncoder, ImageModel, PROVIDER_OPTIONS,
    PlacementReport, REPORT_FILE, SessionInfo, failed, plain, preconditions, provider_model,
    runtime, utc_timestamp,
};

// Named by intra-doc links only.
#[cfg(doc)]
use super::REPORT_VARIABLE;

// ---------------------------------------------------------------------------------------
// The session on the NPU
// ---------------------------------------------------------------------------------------

/// The model on the Vitis AI provider.
struct NpuModel {
    session: Session,
    input: String,
}

impl ImageModel for NpuModel {
    fn run(&mut self, image: &RowImage, output: &mut [f32]) -> Result<(), EncoderError> {
        // The image is lent to the runtime for the run, not copied (task 2.12).
        let tensor = TensorRef::from_array_view((image.dims(), image.values()))
            .map_err(|error| failed("handing the image to the runtime", error))?;
        let outputs = self
            .session
            .run(ort::inputs![self.input.as_str() => tensor])
            .map_err(|error| failed("the run on the NPU", error))?;
        let (_, values) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|error| failed("reading the model's output", error))?;
        if values.len() != output.len() {
            return Err(failed(
                "reading the model's output",
                format!("{} values, expected {}", values.len(), output.len()),
            ));
        }
        output.copy_from_slice(values);
        Ok(())
    }
}

/// An encoder open on the NPU (see the module documentation).
pub struct EncoderSession {
    encoder: ImageEncoder<NpuModel>,
    info: SessionInfo,
    opened: Instant,
    // Last field: release admission only after the native encoder has been dropped.
    _admission: l2d_core::resource::ResourceGuard,
}

impl std::fmt::Debug for EncoderSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EncoderSession")
            .field("info", &self.info)
            .field("stats", self.encoder.stats())
            .finish_non_exhaustive()
    }
}

impl EncoderSession {
    /// Opens `pkg` on the NPU with the runtime files of the project: the directory the
    /// environment variable `L2D_RUNTIME_DIR` names, or `runtime/ryzenai/`. A command
    /// with a directory option of its own calls [`EncoderSession::open_at`].
    pub fn open(pkg: &EncoderPackage, paths: &ProjectPaths) -> Result<Self, EncoderError> {
        let runtime_dir =
            paths.runtime_files_dir(l2d_core::paths::runtime_dir_from_environment().as_deref());
        Self::open_at(pkg, paths, &runtime_dir)
    }

    /// Opens `pkg` on the NPU with the runtime files in `runtime_dir`. In this order:
    /// the runtime files are checked (nothing is loaded before that: a missing DLL would
    /// end the process without an error), the NPU device is looked for, the model is
    /// read and rewritten, the runtime is loaded, the session is created on the Vitis AI
    /// provider with its cache below `runtime/cache/` of the project, and the placement
    /// report is read. Each step that fails is an error with the reason; a session is
    /// returned only when the model runs on the NPU.
    ///
    /// One process loads one runtime: a second directory in the same process is an
    /// error. The first open sets the environment variable [`REPORT_VARIABLE`] for the
    /// process.
    pub fn open_at(
        pkg: &EncoderPackage,
        paths: &ProjectPaths,
        runtime_dir: &Path,
    ) -> Result<Self, EncoderError> {
        let admission = l2d_core::resource::ResourceGuard::npu(
            "encoder session",
            l2d_core::resource::busy_choice(),
        )
        .map_err(|error| EncoderError::NpuUnavailable {
            reason: error.to_string(),
        })?;
        let opened = Instant::now();
        let started_utc = utc_timestamp(SystemTime::now());
        let (files, npu, npu_match) = preconditions(
            RuntimeFiles::check(runtime_dir, CheckDepth::Fast),
            NpuStatus::query,
        )?;
        let model = provider_model(pkg, &files.release)?;

        let dll = plain(&files.onnxruntime_dll())?;
        let cache_dir = paths.runtime_cache_dir();
        std::fs::create_dir_all(&cache_dir)
            .map_err(|error| failed(&format!("creating {}", cache_dir.display()), error))?;
        let cache_dir = plain(&cache_dir)?;
        let cache_folder = cache_dir.join(&model.cache_key);
        let report_path = cache_folder.join(REPORT_FILE);
        let written = |path: &Path| {
            std::fs::metadata(path)
                .and_then(|meta| meta.modified())
                .ok()
        };
        let report_before = written(&report_path);

        let (environment, load_seconds) = runtime(&dll)?;
        let creating = Instant::now();
        let unavailable =
            |what: &str, error: &dyn std::fmt::Display| EncoderError::NpuUnavailable {
                reason: format!("{what}: {error}"),
            };
        let mut provider = Vitis::default()
            .with_cache_dir(cache_dir.display())
            .with_cache_key(&model.cache_key);
        for (name, value) in PROVIDER_OPTIONS {
            provider = provider.with_arbitrary_config(*name, *value);
        }
        // The first run of the session is profiled by ONNX Runtime (see below). The
        // runtime writes the profile to a file of this name plus a time stamp, beside
        // the cache folders; it is removed again, also when no session comes of it.
        static OPENS: AtomicU64 = AtomicU64::new(0);
        let profile_name = format!(
            "{}-first-run-{}-{}",
            model.cache_key,
            std::process::id(),
            OPENS.fetch_add(1, Ordering::Relaxed)
        );
        let profile_files = format!("{profile_name}_");
        let remove_profiles = || {
            for entry in std::fs::read_dir(&cache_dir)
                .into_iter()
                .flatten()
                .flatten()
            {
                if entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(&profile_files)
                {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        };
        let create = || {
            Session::builder(&environment)
                .map_err(|error| failed("creating the session builder", error))?
                .with_profiling(cache_dir.join(&profile_name))
                .map_err(|error| failed("enabling the profile of the first run", error))?
                // `session.disable_cpu_ep_fallback=1`: ONNX Runtime itself refuses to
                // create a session in which a node is left to its CPU provider.
                .with_disable_cpu_fallback()
                .map_err(|error| failed("disabling ONNX Runtime's CPU fallback", error))?
                .with_execution_providers([provider.build().error_on_failure()])
                .map_err(|error| {
                    unavailable("the Vitis AI provider could not be registered", &error)
                })?
                .commit_from_memory(&model.bytes)
                .map_err(|error| EncoderError::NpuUnavailable {
                    reason: format!(
                        "the Vitis AI provider did not open the model: {error} (its cache \
                         folder is {}; if that folder exists, it may be damaged: remove it so \
                         that the provider compiles the model again)",
                        cache_folder.display()
                    ),
                })
        };
        let session = create().inspect_err(|_| remove_profiles())?;
        let session_seconds = creating.elapsed().as_secs_f64();
        let report_after = written(&report_path);

        let mut encoder = ImageEncoder::new(
            pkg.codec().clone(),
            usize::from(pkg.arch().dimension),
            model.rows as usize,
            NpuModel {
                session,
                input: model.input.clone(),
            },
        );
        // Two pieces of evidence that the model runs on the NPU, and both must hold.
        //
        // The provider's report is the plan of a compilation: of this open when the
        // provider compiled now, of an earlier one when the compiled model came from the
        // cache (the provider does not write it again). So what this session does is
        // also asked of ONNX Runtime itself: one run of an image without a text is
        // profiled, the profile says which provider executed each node, and then
        // profiling is over for the life of the session. The profile is taken and its
        // file removed before anything is decided, so that no refusal leaves it behind.
        let probed = encoder.probe();
        let profile_path = encoder
            .model
            .session
            .end_profiling()
            .map_err(|error| failed("ending the profile of the first run", error))
            .inspect_err(|_| remove_profiles())?;
        let profile = std::fs::read_to_string(&profile_path);
        remove_profiles();

        let report = std::fs::read_to_string(&report_path).map_err(|error| {
            EncoderError::NpuUnavailable {
                reason: format!(
                    "the provider left no placement report at {} ({error}), so it is not known \
                     whether the model runs on the NPU; remove the folder {} so that the \
                     provider compiles the model again",
                    report_path.display(),
                    cache_folder.display()
                ),
            }
        })?;
        let placement = PlacementReport::parse(&report)
            .map_err(|error| failed(&format!("reading {}", report_path.display()), error))?;
        placement
            .npu_only(model.nodes, &model.input, &model.output)
            .map_err(|reason| EncoderError::NpuUnavailable {
                reason: format!(
                    "{reason} (placement report {}, encoder {})",
                    report_path.display(),
                    pkg.identity()
                ),
            })?;

        let not_on_the_npu = |reason: String| EncoderError::NpuUnavailable {
            reason: format!(
                "{reason}; the model of {} does not run on the NPU with the provider's cache \
                 folder {}: remove the folder so that the provider compiles the model again",
                pkg.identity(),
                cache_folder.display()
            ),
        };
        probed.map_err(|error| not_on_the_npu(format!("the first run failed ({error})")))?;
        let profile = profile
            .map_err(|error| failed(&format!("reading the profile {profile_path}"), error))?;
        let executed = ExecutedNodes::parse(&profile)
            .map_err(|error| failed(&format!("reading the profile {profile_path}"), error))?;
        executed.npu_only().map_err(not_on_the_npu)?;
        let info = SessionInfo {
            identity: pkg.identity().clone(),
            input_mode: pkg.input_mode(),
            rows: model.rows,
            runtime_release: files.release,
            onnxruntime: files.onnxruntime,
            runtime_source: files.source,
            runtime_dir: files.dir,
            driver_version: (npu.driver_version != crate::npu::UNKNOWN)
                .then(|| npu.driver_version.clone()),
            npu,
            npu_match,
            placement,
            executed,
            cache_key: model.cache_key,
            cache_folder,
            compiled: report_after.is_some() && report_after != report_before,
            open_seconds: opened.elapsed().as_secs_f64(),
            load_seconds,
            session_seconds,
            started_utc,
            held_bytes: encoder.held_bytes(),
        };
        Ok(Self {
            encoder,
            info,
            opened,
            _admission: admission,
        })
    }

    /// Where the encoder runs: the NPU. A session that would run elsewhere is not opened.
    pub fn device(&self) -> Device {
        Device::Npu
    }

    /// The encoder, the runtime, the device and the placement of this session.
    pub fn info(&self) -> &SessionInfo {
        &self.info
    }

    /// Texts, images and seconds so far.
    pub fn stats(&self) -> &EncodeStats {
        self.encoder.stats()
    }

    /// One entry per text, in the order of the texts: the L2-normalized vector of the
    /// identity's dimension, and the text's flags. A text gets the same vector whatever
    /// its place among `texts` and whatever the other texts are (requirement 4.6).
    /// Callers pass distinct texts; the session does not deduplicate.
    pub fn encode(&mut self, texts: &[&str]) -> Result<Vec<Encoded>, EncoderError> {
        self.encoder.encode(texts)
    }

    /// As [`EncoderSession::encode`], with the vectors appended to one buffer
    /// (`dimension` values per text) and the flags to another, so that a caller that
    /// encodes many texts makes no allocation per text.
    pub fn encode_into(
        &mut self,
        texts: &[&str],
        vectors: &mut Vec<f32>,
        flags: &mut Vec<TextInput>,
    ) -> Result<(), EncoderError> {
        self.encoder.encode_into(texts, vectors, flags)
    }

    /// Ends the session and gives its run record ([`SessionInfo::run_record`]); the
    /// duration is the time since `open` was called.
    pub fn finish(self) -> RunRecord {
        let duration_ms = u64::try_from(self.opened.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.info.run_record(self.encoder.stats(), duration_ms)
    }
}
