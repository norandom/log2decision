//! Checks package paths and reads the files they identify.
//! Checks that the byte table and model interface fit the encoder architecture.

use std::fs;
use std::path::Path;

use l2d_core::{L2dError, ProjectPaths};

use crate::codec::ByteTable;
use crate::onnx::ModelInterface;

use super::{EncoderArch, MODEL_INT8_FILE, TABLE_FILE, io_failure};

/// Requirement 10.3 for a package directory, as far as the path and the links on it
/// tell: `dir` must be a directory directly below `models/encoders/` of the project,
/// written without a `..` step, and neither it nor `models/` nor `models/encoders/` may
/// be a link (a symbolic link or a junction). Nothing has to exist.
pub(super) fn require_location(paths: &ProjectPaths, dir: &Path) -> Result<(), L2dError> {
    let encoders = paths.encoders_dir();
    let outside = |why: String| L2dError::Refused {
        reason: format!(
            "encoder packages are read and written only directly below the project's model \
             directory, in {}; {} is not accepted: {why}",
            encoders.display(),
            dir.display()
        ),
    };
    if !paths.is_under_models(dir) || dir.parent() != Some(encoders.as_path()) {
        return Err(outside(
            "it is not a directory directly below that one, or its path holds a `..` step".into(),
        ));
    }
    for place in [paths.models_dir(), encoders.clone(), dir.to_path_buf()] {
        if fs::symlink_metadata(&place).is_ok_and(|found| found.file_type().is_symlink()) {
            return Err(outside(format!(
                "{} is a link, and a package is not reached through a link",
                place.display()
            )));
        }
    }
    Ok(())
}

/// The rest of requirement 10.3 for a directory that exists: resolved by the file
/// system, it is still that directory below the project's `models/encoders/`.
pub(super) fn require_resolved(paths: &ProjectPaths, dir: &Path) -> Result<(), L2dError> {
    let encoders = paths.encoders_dir();
    let resolve =
        |path: &Path| fs::canonicalize(path).map_err(|error| io_failure("resolving", path, &error));
    let (real, real_encoders) = (resolve(dir)?, resolve(&encoders)?);
    let same_place = real.parent() == Some(real_encoders.as_path());
    if let (true, Some(on_disk), Some(asked)) = (same_place, real.file_name(), dir.file_name())
        && on_disk != asked
        && on_disk
            .to_string_lossy()
            .eq_ignore_ascii_case(&asked.to_string_lossy())
    {
        // A file system that does not tell upper case from lower case: the directory
        // that answers to this name is another encoder's.
        return Err(L2dError::Refused {
            reason: format!(
                "{} is the directory `{}` on this file system, which does not tell upper \
                 case from lower case in names: it belongs to the encoder of that spelling. \
                 Open it under its own name, or give the new encoder a name that differs by \
                 more than the case of its letters",
                dir.display(),
                on_disk.to_string_lossy()
            ),
        });
    }
    if !same_place || real.file_name() != dir.file_name() {
        return Err(L2dError::Refused {
            reason: format!(
                "encoder packages are read and written only directly below the project's model \
                 directory, in {}; {} is not accepted: it resolves to {}, through a link or \
                 under another spelling",
                encoders.display(),
                dir.display(),
                real.display()
            ),
        });
    }
    Ok(())
}

/// The size of a file of a package; a file that is not there is [`L2dError::Missing`].
pub(super) fn file_metadata(dir: &Path, file: &str) -> Result<fs::Metadata, L2dError> {
    let path = dir.join(file);
    fs::symlink_metadata(&path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            L2dError::Missing {
                item: format!("{file} of the encoder package"),
                expected_at: path.clone(),
            }
        } else {
            io_failure("reading", &path, &error)
        }
    })
}

pub(super) fn read_file(dir: &Path, file: &str) -> Result<Vec<u8>, L2dError> {
    let path = dir.join(file);
    fs::read(&path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            L2dError::Missing {
                item: format!("{file} of the encoder package"),
                expected_at: path.clone(),
            }
        } else {
            io_failure("reading", &path, &error)
        }
    })
}

/// The byte table of a package, with the file named in a refusal.
pub(super) fn table_of(bytes: &[u8], arch: &EncoderArch) -> Result<ByteTable, L2dError> {
    ByteTable::from_le_bytes(bytes, &arch.input).map_err(|error| match error {
        L2dError::Refused { reason } => L2dError::Refused {
            reason: format!("{TABLE_FILE}: {reason}"),
        },
        other => other,
    })
}

/// The interface of the 8-bit model, which must fit the architecture.
pub(super) fn interface_of(bytes: &[u8], arch: &EncoderArch) -> Result<ModelInterface, String> {
    let model = ModelInterface::read(bytes).map_err(|reason| {
        format!("{MODEL_INT8_FILE} is not usable as an 8-bit encoder model: {reason}")
    })?;
    match arch.misfit(&model) {
        Some(misfit) => Err(format!(
            "{MODEL_INT8_FILE} does not fit the architecture: {misfit}"
        )),
        None => Ok(model),
    }
}
