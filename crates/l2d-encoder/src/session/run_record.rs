//! Captures the opened encoder session's configuration and placement.
//! Combines that information with encoding statistics to produce a run record.

use std::path::PathBuf;

use l2d_core::{Device, EncoderIdentity, RunKind, RunRecord};

use crate::codec::InputMode;
use crate::npu::{ComputeAccelerator, NpuMatch};

use super::{EncodeStats, ExecutedNodes, PlacementReport};

// Named by intra-doc links only.
#[cfg(doc)]
use super::ImageEncoder;
#[cfg(doc)]
use crate::runtime::CheckDepth;

/// What a session is: the encoder, the runtime, the device, the placement and how it
/// was opened. The run record is made from this and the [`EncodeStats`].
#[derive(Debug, Clone, PartialEq)]
pub struct SessionInfo {
    pub identity: EncoderIdentity,
    pub input_mode: InputMode,
    /// Texts per image.
    pub rows: u32,
    /// The AMD Ryzen AI release of the runtime files, its ONNX Runtime version, and the
    /// source whose manifest the directory matched (`wheel` or `nuget`). The source is
    /// what the directory's record says: the session checks the files at
    /// [`CheckDepth::Fast`].
    pub runtime_release: String,
    pub onnxruntime: String,
    pub runtime_source: String,
    pub runtime_dir: PathBuf,
    /// The device taken as the NPU and how it was matched.
    pub npu: ComputeAccelerator,
    pub npu_match: NpuMatch,
    /// The driver version of that device, when it could be read.
    pub driver_version: Option<String>,
    pub placement: PlacementReport,
    /// Which provider executed the nodes of the session's first run, by ONNX Runtime's
    /// profile of it.
    pub executed: ExecutedNodes,
    /// The provider's cache folder of the compiled model and its name.
    pub cache_key: String,
    pub cache_folder: PathBuf,
    /// Whether the provider compiled the model during this open (it wrote its report).
    pub compiled: bool,
    /// Seconds from the call of `open` to a session that can encode, and of those the
    /// load of the runtime library (zero when this process had loaded it) and the
    /// creation of the session on the provider.
    pub open_seconds: f64,
    pub load_seconds: f64,
    pub session_seconds: f64,
    /// When `open` was called, `YYYY-MM-DDTHH:MM:SSZ`.
    pub started_utc: String,
    /// The bytes the session's own buffers hold ([`ImageEncoder::held_bytes`]).
    pub held_bytes: u64,
}

impl SessionInfo {
    /// The run record of an encoding run (requirement 4.3): the encoder identity, the
    /// device (always the NPU) and how it was matched, the driver version, the runtime
    /// release and its source, the logs per second end to end and the placement node
    /// counts. `inputs` is empty: the caller knows the sources and adds them.
    ///
    /// The fields the record's shape has no place for are in `settings`: `npu` (the
    /// device and `matched_by`), `runtime` (`release`, `onnxruntime`, `source`),
    /// `session` (rows, cache key, whether the provider compiled, the open times, the
    /// buffers' bytes), `placement` (all nodes and the operators on the CPU) and
    /// `encoding` (texts, images and where the seconds went).
    pub fn run_record(&self, stats: &EncodeStats, duration_ms: u64) -> RunRecord {
        RunRecord {
            kind: RunKind::Encode,
            started_utc: self.started_utc.clone(),
            duration_ms,
            inputs: Vec::new(),
            settings: serde_json::json!({
                "input_mode": self.input_mode.as_str(),
                "npu": {
                    "instance_id": self.npu.instance_id,
                    "description": self.npu.description,
                    "matched_by": match self.npu_match {
                        NpuMatch::KnownDevice => "known_device_id",
                        NpuMatch::AmdVendorOnly => "amd_vendor_only",
                    },
                },
                "runtime": {
                    "release": self.runtime_release,
                    "onnxruntime": self.onnxruntime,
                    "source": self.runtime_source,
                },
                "session": {
                    "rows_per_image": self.rows,
                    "cache_key": self.cache_key,
                    "compiled_now": self.compiled,
                    "open_seconds": self.open_seconds,
                    "runtime_load_seconds": self.load_seconds,
                    "session_seconds": self.session_seconds,
                    "held_bytes": self.held_bytes,
                },
                "placement": {
                    "all_nodes": self.placement.all_nodes,
                    "cpu_operators": self.placement.cpu_operators(),
                    "first_run_nodes_on_provider": self.executed.on_provider,
                    "first_run_nodes_elsewhere": self
                        .executed
                        .elsewhere
                        .iter()
                        .map(|(operator, provider)| format!("{operator} ({provider})"))
                        .collect::<Vec<_>>(),
                },
                "encoding": {
                    "texts": stats.texts,
                    "images": stats.images,
                    "seconds": stats.seconds,
                    "write_seconds": stats.write_seconds,
                    "run_seconds": stats.run_seconds,
                    "read_seconds": stats.read_seconds,
                },
            }),
            seed: None,
            encoder: Some(self.identity.clone()),
            device: Some(Device::Npu),
            driver_version: self.driver_version.clone(),
            logs_per_second: stats.logs_per_second(),
            placement: Some(self.placement.placement()),
        }
    }
}
