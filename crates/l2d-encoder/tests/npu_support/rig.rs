//! Runtime setup and provider options for hardware tests.
//! Owns the rig and its methods for opening compiled models.

use super::*;

/// How a session is opened.
#[derive(Debug, Clone, Default)]
pub struct Open<'a> {
    /// The name of the model's folder in the provider cache.
    pub cache_key: &'a str,
    /// Remove the cache folder first, so that the provider compiles.
    pub fresh: bool,
    pub intra_threads: Option<usize>,
    /// Further provider options, by the provider's own names.
    pub provider: &'a [(&'a str, &'a str)],
    /// Keep the compiled model in memory only (`enable_cache_file_io_in_mem` = 1).
    pub cache_in_memory: bool,
    /// Another cache directory than the rig's.
    pub cache_dir: Option<&'a Path>,
}

pub enum Model<'a> {
    File(&'a Path),
    Bytes(&'a [u8]),
}

pub struct Opened {
    pub session: Session,
    /// Seconds from the call to a session that can run.
    pub seconds: f64,
    pub cache_folder: PathBuf,
    /// Whether the provider wrote its report during this open: it compiled.
    pub compiled: bool,
    /// The placement of the compilation that filled the cache folder.
    pub placement: Option<Placement>,
}

/// Everything a hardware test needs before it opens a model.
pub struct Rig {
    pub tag: &'static str,
    pub environment: &'static Environment,
    pub release: String,
    pub runtime_dir: PathBuf,
    pub work_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub driver: String,
    /// Seconds the load of the runtime library took.
    pub load_seconds: f64,
}

impl Rig {
    /// Checks the preconditions and loads ONNX Runtime from the runtime directory.
    /// `None` when the test was skipped on request.
    pub fn prepare(tag: &'static str) -> Option<Self> {
        let runtime_dir = ProjectPaths::new(workspace_root())
            .runtime_files_dir(l2d_core::paths::runtime_dir_from_environment().as_deref());
        // The file check comes before anything is loaded (2.3): a missing DLL would end
        // the process without an error.
        let files = match RuntimeFiles::check(&runtime_dir, CheckDepth::Fast) {
            Ok(files) => files,
            Err(error @ L2dError::Missing { .. }) => {
                skip(tag, &error.to_string());
                return None;
            }
            Err(error) => panic!("the runtime file check failed: {error}"),
        };
        let dll = plain(&files.onnxruntime_dll());
        let npu = NpuStatus::query().unwrap_or_else(|error| panic!("{error}"));
        if !matches!(npu, NpuStatus::Present { .. }) {
            for line in npu.log_lines() {
                println!("{tag}: {line}");
            }
            skip(tag, "no AMD NPU device on this host");
            return None;
        }
        let driver = npu.driver_version().unwrap_or("unknown").to_string();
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
        let cache_dir = work_dir.join("cache");
        std::fs::create_dir_all(&cache_dir)
            .unwrap_or_else(|error| panic!("creating {}: {error}", cache_dir.display()));
        let work_dir = plain(&work_dir);
        let cache_dir = plain(&cache_dir);
        // SAFETY: set before the runtime is loaded and before this test starts a thread;
        // each hardware test binary runs its tests one at a time (`--test-threads=1`),
        // and nothing else in these binaries touches the environment concurrently.
        unsafe { std::env::set_var(REPORT_VARIABLE, REPORT_FILE) };

        let started = Instant::now();
        // The runtime is loaded once per process; the tests of a binary share it.
        static ENVIRONMENT: std::sync::OnceLock<Environment> = std::sync::OnceLock::new();
        let environment = ENVIRONMENT.get_or_init(|| {
            ort::init_from(&dll)
                .unwrap_or_else(|error| panic!("loading {} failed: {error}", dll.display()))
                .with_name("l2d-task-2.12")
                .build()
                .unwrap_or_else(|error| panic!("creating the runtime environment failed: {error}"))
        });
        let load_seconds = started.elapsed().as_secs_f64();
        println!(
            "{tag}: AMD Ryzen AI {} (ONNX Runtime {}, source `{}`) from {}; NPU driver {driver}; \
             work directory {}; {} build",
            files.release,
            files.onnxruntime,
            files.source,
            files.dir.display(),
            work_dir.display(),
            if cfg!(debug_assertions) {
                "DEBUG (timings mean nothing)"
            } else {
                "release"
            }
        );
        Some(Self {
            tag,
            environment,
            release: files.release.clone(),
            runtime_dir: dll.parent().unwrap().to_path_buf(),
            work_dir,
            cache_dir,
            driver,
            load_seconds,
        })
    }

    /// Opens a model on the Vitis AI provider (`error_on_failure`). An error is returned,
    /// not raised, so that a trial of an option can report it.
    pub fn open(&self, model: Model<'_>, how: &Open<'_>) -> Result<Opened, String> {
        let cache_dir = how.cache_dir.unwrap_or(&self.cache_dir);
        let cache_folder = cache_dir.join(how.cache_key);
        if how.fresh && cache_folder.is_dir() {
            std::fs::remove_dir_all(&cache_folder)
                .map_err(|error| format!("removing {}: {error}", cache_folder.display()))?;
        }
        let report_path = cache_folder.join(REPORT_FILE);
        let written = |path: &Path| {
            std::fs::metadata(path)
                .and_then(|meta| meta.modified())
                .ok()
        };
        let report_before = written(&report_path);

        let started = Instant::now();
        let mut provider = Vitis::default()
            .with_cache_dir(cache_dir.display())
            .with_cache_key(how.cache_key)
            .with_cache_in_memory(how.cache_in_memory);
        for (name, value) in how.provider {
            provider = provider.with_arbitrary_config(*name, *value);
        }
        let mut builder = Session::builder(self.environment)
            .map_err(|error| format!("creating the session builder: {error}"))?;
        if let Some(threads) = how.intra_threads {
            builder = builder
                .with_intra_threads(threads)
                .map_err(|error| format!("setting the intra-op threads: {error}"))?;
        }
        let mut builder = builder
            .with_execution_providers([provider.build().error_on_failure()])
            .map_err(|error| format!("registering the Vitis AI provider: {error}"))?;
        let session = match model {
            Model::File(path) => builder.commit_from_file(path),
            Model::Bytes(bytes) => builder.commit_from_memory(bytes),
        }
        .map_err(|error| format!("opening the model on the Vitis AI provider: {error}"))?;
        let seconds = started.elapsed().as_secs_f64();

        let report_after = written(&report_path);
        let placement = std::fs::read_to_string(&report_path)
            .ok()
            .map(|report| placement_from_report(&report))
            .transpose()
            .map_err(|error| format!("{}: {error}", report_path.display()))?;
        Ok(Opened {
            session,
            seconds,
            cache_folder,
            compiled: report_after.is_some() && report_after != report_before,
            placement,
        })
    }

    /// A directory below the work directory, created.
    pub fn dir(&self, name: &str) -> PathBuf {
        let dir = self.work_dir.join(name);
        std::fs::create_dir_all(&dir)
            .unwrap_or_else(|error| panic!("creating {}: {error}", dir.display()));
        dir
    }

    /// Writes an edited model into the work directory and returns its path.
    pub fn model_file(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.dir("models").join(name);
        std::fs::write(&path, bytes)
            .unwrap_or_else(|error| panic!("writing {}: {error}", path.display()));
        path
    }
}
