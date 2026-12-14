//! Resolves provider paths and loads one ONNX Runtime per process.
//! The shared environment records the library from which it was loaded.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

use ort::environment::Environment;

use super::{EncoderError, REPORT_FILE, REPORT_VARIABLE, failed};

/// A path in the plain drive form the provider was proven with (no `\\?\` prefix).
pub(crate) fn plain(path: &Path) -> Result<PathBuf, EncoderError> {
    let resolved = path
        .canonicalize()
        .map_err(|error| failed(&format!("resolving {}", path.display()), error))?;
    Ok(PathBuf::from(
        resolved
            .to_string_lossy()
            .trim_start_matches(r"\\?\")
            .to_string(),
    ))
}

/// The runtime this process loaded, and from which library.
static RUNTIME: Mutex<Option<(PathBuf, Environment)>> = Mutex::new(None);

/// Loads ONNX Runtime from `dll`, once per process, and returns its environment with
/// the seconds the load took now.
pub(crate) fn runtime(dll: &Path) -> Result<(Environment, f64), EncoderError> {
    let mut loaded = RUNTIME.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((from, environment)) = &*loaded {
        return if from == dll {
            Ok((environment.clone(), 0.0))
        } else {
            Err(EncoderError::Failed {
                detail: format!(
                    "this process loaded the runtime from {} already and cannot load another \
                     from {}",
                    from.display(),
                    dll.display()
                ),
            })
        };
    }
    let started = Instant::now();
    if std::env::var_os(REPORT_VARIABLE).is_none_or(|value| value != REPORT_FILE) {
        // SAFETY: the variable must be set before the provider compiles a model. The
        // provider runs on Windows only, where changing the environment is safe in a
        // process with several threads (the system call is synchronized and nothing
        // holds a pointer into the environment block); on other systems no session gets
        // this far, because no NPU device is found.
        unsafe { std::env::set_var(REPORT_VARIABLE, REPORT_FILE) };
    }
    let environment = ort::init_from(dll)
        .map_err(|error| failed(&format!("loading {}", dll.display()), error))?
        .with_name("l2d")
        .build()
        .map_err(|error| failed("creating the runtime environment", error))?;
    *loaded = Some((dll.to_path_buf(), environment.clone()));
    Ok((environment, started.elapsed().as_secs_f64()))
}
