//! Identity and artifact checks for the pinned hierarchical encoder.
//! Verifies the package's five files against their expected sizes and hashes.

use std::{fs, path::Path};

use l2d_core::{L2dError, MemoryBudget};
use sha2::{Digest, Sha256};

use super::fail;

pub const PROFILE: &str = "entropy-2.17-f0-s0-mask-dcc6e831-d5006041-ryzenai1.9.0-driver32.0.20102.4480-original-utf8-no-cut-1024-cosine-v1";
pub(super) const FILES: [(&str, u64, &str); 5] = [
    (
        "byte.int8.onnx",
        337586,
        "dcc6e831721e1234596b539e3ad6f9f4adad3a897e19f3999899a1ce624c1760",
    ),
    (
        "line.int8.onnx",
        679792,
        "d5006041c482017c17c66fe6aee63f658047764642fac7a4e9338d2266f552e1",
    ),
    (
        "table.bin",
        65536,
        "0a850663e7020bff6da5a295ca303e7cc052e909b031ef47f47cfd364e94879e",
    ),
    (
        "exp-table.f64",
        4096,
        "2ba97d3aa87534936650a57c27688efd2f38762d8e3d1b5f1c68d6071a8f041c",
    ),
    (
        "layout.json",
        502,
        "0db323de50bda05e6ee7feb07be2425d371d414ae9ec736d34488a3e62c034a1",
    ),
];
pub fn identity() -> l2d_core::EncoderIdentity {
    let mut hash = Sha256::new();
    hash.update(b"l2d-pinned-hierarchical-original-v1\0");
    hash.update(PROFILE);
    for (name, length, digest) in FILES {
        hash.update(name);
        hash.update(length.to_le_bytes());
        hash.update(digest);
    }
    l2d_core::EncoderIdentity {
        name: "f0-s0-mask".into(),
        revision: format!("{:x}", hash.finalize()),
        dimension: 128,
    }
}

/// Exact artifacts from the accepted gate, checked before any runtime is loaded.
pub fn verify_profile(directory: &Path, budget: &MemoryBudget) -> Result<(), L2dError> {
    budget.require_whole(4 * 1024 * 1024, "verify pinned hierarchical package")?;
    for (name, length, hash) in FILES {
        let path = directory.join(name);
        let metadata = fs::metadata(&path).map_err(|error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                L2dError::Missing {
                    item: format!("pinned encoder artifact {name}"),
                    expected_at: path.clone(),
                }
            } else {
                fail(format!("{}: {error}", path.display()))
            }
        })?;
        if metadata.len() != length {
            return Err(fail(format!(
                "incompatible {name}: expected {length} bytes for {PROFILE}"
            )));
        }
        let bytes = fs::read(&path).map_err(fail)?;
        let actual = format!("{:x}", Sha256::digest(bytes));
        if actual != hash {
            return Err(fail(format!(
                "incompatible {name}: expected SHA256 {hash}, actual {actual}"
            )));
        }
    }
    Ok(())
}
