//! What the service tests share: an archive written into a temporary directory, an
//! independent oracle over its lines, a deterministic scorer, and a host around the
//! service under test.
#![allow(
    dead_code,
    reason = "each test binary includes this module and uses only part of it"
)]

pub mod moves;

mod fixture;
mod host;
mod originals;
mod scorer;

#[allow(unused_imports, reason = "not every test binary uses every re-export")]
pub use fixture::{auth_entries, write_archive};
#[allow(unused_imports, reason = "not every test binary uses every re-export")]
pub use host::{Host, HostOptions, budget, config, start};
#[allow(unused_imports, reason = "not every test binary uses every re-export")]
pub use originals::{Orig, ids, membership_line, occurrences, oracle, record_id, top_k};
#[allow(unused_imports, reason = "not every test binary uses every re-export")]
pub use scorer::{SumScorer, TestScorers, score_of};

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use l2d_core::polars::prelude::Column;
use l2d_core::resource::BusyChoice;
use l2d_core::{ArchivePosition, L2dError, LogsFrame, MemoryBudget, MemorySettings};
use l2d_triager::scope::IndexPlacement;
use l2d_triager::service::{
    DisclosureProfile, Encoders, FrozenScorer, HostConfig, MembershipRef, PolicyRef, Reply,
    ScorerIdentity, ScorerSource, Service, SourceRef, TablePlacement,
};
use serde_json::{Value, json};

pub const MIB: u64 = 1024 * 1024;
pub const GIB: u64 = 1024 * MIB;
pub const BASELINE: u64 = l2d_core::memory::PROCESS_BASELINE_BYTES;

pub fn count(value: &Value, unit: &str, field: &str) -> u64 {
    value[unit][field]
        .as_u64()
        .unwrap_or_else(|| panic!("{unit}.{field} of {value}"))
}
