//! The guard of an admitted operation: entering the host and NPU gates, tracking phases
//! with their memory usage, and the final resource record it writes when it ends.

use std::fs::{self, File};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::L2dError;
use crate::memory::{MemoryUsage, free_physical_memory};

use super::{
    BusyChoice, Observation, ResourceGuard, ResourceReport, acquire, failed, observe, root,
};

impl ResourceGuard {
    /// Gate plus final accounting. The final record is written even when an operation
    /// returns an error; it describes resources, not a successful result. The caller
    /// calls `finish` before reporting success so a failed record write is returned.
    pub fn tracked(
        operation: &str,
        choice: BusyChoice,
        usage: MemoryUsage,
    ) -> Result<Self, L2dError> {
        Self::enter(operation, choice)?.with_accounting(operation, usage)
    }

    /// Account a phase of this admitted operation, retaining its actual wait and
    /// initial holder observations. The returned guard shares ownership of the gates;
    /// it does not perform a new admission or describe the caller as its own blocker.
    pub fn track(&self, operation: &str, usage: MemoryUsage) -> Result<Self, L2dError> {
        Self {
            _host: self._host.clone(),
            _npu: self._npu.clone(),
            observation: self.observation.clone(),
            waited: self.waited,
            _thread: std::marker::PhantomData,
            record: None,
        }
        .with_accounting(operation, usage)
    }

    fn with_accounting(mut self, operation: &str, usage: MemoryUsage) -> Result<Self, L2dError> {
        if operation.is_empty() || operation.len() > 512 {
            return Err(failed("name the operation", "expected 1 to 512 bytes"));
        }
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let directory = std::env::temp_dir().join("log2decision-resource-records");
        fs::create_dir_all(&directory)
            .map_err(|e| failed("create the resource record directory", e))?;
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| failed("timestamp the resource record", e))?
            .as_nanos();
        let path = directory.join(format!(
            "{}-{stamp}-{}.json",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        self.record = Some((operation.into(), usage, path));
        Ok(self)
    }

    pub fn record_path(&self) -> Option<&Path> {
        self.record.as_ref().map(|(_, _, path)| path.as_path())
    }

    fn write_record(&self) -> Result<(), L2dError> {
        let Some((operation, usage, path)) = &self.record else {
            return Ok(());
        };
        let report = ResourceReport {
            operation: operation.clone(),
            process_id: std::process::id(),
            gate_held: true,
            observation: self.observation.clone(),
            waited_for_host: self.waited,
            memory: usage.report(),
            ended_while_panicking: std::thread::panicking(),
        };
        let file = File::create(path).map_err(|e| failed("create the final resource record", e))?;
        serde_json::to_writer_pretty(file, &report)
            .map_err(|e| failed("write the final resource record", e))
    }

    pub fn finish(mut self) -> Result<(), L2dError> {
        self.write_record()?;
        self.record = None;
        Ok(())
    }
    pub fn enter(operation: &str, choice: BusyChoice) -> Result<Self, L2dError> {
        Self::at(&root(), operation, choice, false)
    }

    pub fn npu(operation: &str, choice: BusyChoice) -> Result<Self, L2dError> {
        Self::at(&root(), operation, choice, true)
    }

    /// A separate namespace for isolated process tests; production always uses `enter`
    /// or `npu`, whose namespace does not depend on the selected project or worktree.
    #[doc(hidden)]
    pub fn at(
        directory: &Path,
        operation: &str,
        choice: BusyChoice,
        npu: bool,
    ) -> Result<Self, L2dError> {
        if operation.is_empty() || operation.len() > 512 {
            return Err(failed("name the operation", "expected 1 to 512 bytes"));
        }
        fs::create_dir_all(directory).map_err(|e| failed("create the lock directory", e))?;
        let directory =
            fs::canonicalize(directory).map_err(|e| failed("resolve the lock directory", e))?;
        let host_path = directory.join("host.lock");
        let npu_path = directory.join("npu.lock");
        let mut waited = false;
        let observation = Observation {
            free_memory_bytes: free_physical_memory()?,
            host_holder: observe(&host_path, &mut waited)?,
            npu_holder: observe(&npu_path, &mut waited)?,
            external_npu_utilization: "unknown".into(),
        };
        let host = acquire(&host_path, operation, choice, &mut waited)?;
        let npu = if npu {
            Some(acquire(&npu_path, operation, choice, &mut waited)?)
        } else {
            None
        };
        Ok(Self {
            _host: host,
            _npu: npu,
            observation,
            waited,
            _thread: std::marker::PhantomData,
            record: None,
        })
    }
}

impl Drop for ResourceGuard {
    fn drop(&mut self) {
        if let Err(error) = self.write_record() {
            eprintln!("{error}");
        }
    }
}
