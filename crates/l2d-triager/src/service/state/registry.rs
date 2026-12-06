//! The registry of committed snapshots, sets, projections, refinements and runs.

use std::collections::HashMap;
use std::sync::Arc;

use super::super::wire::Fault;
use super::{Population, Refinement, Run, Set, Snapshot};

#[derive(Default)]
pub(crate) struct Registry {
    snapshots: HashMap<String, Arc<Snapshot>>,
    sets: HashMap<String, Arc<Set>>,
    refinements: HashMap<String, Arc<Refinement>>,
    /// Runs by their own handle and by the handle of every batch they issued.
    runs: HashMap<String, Arc<Run>>,
    /// Occurrence projections in the order they were committed.
    projections: Vec<Arc<crate::service::project::Projection>>,
}

impl Registry {
    pub fn projection(&self, handle: &str) -> Option<Arc<crate::service::project::Projection>> {
        self.projections
            .iter()
            .find(|projection| projection.handle == handle)
            .cloned()
    }

    /// The projection of `snapshot` committed last; it declares all the earlier ones
    /// did.
    pub fn latest_projection(
        &self,
        snapshot: &str,
    ) -> Option<Arc<crate::service::project::Projection>> {
        self.projections
            .iter()
            .rev()
            .find(|projection| projection.snapshot.handle == snapshot)
            .cloned()
    }

    pub fn insert_projection(&mut self, projection: Arc<crate::service::project::Projection>) {
        self.projections.push(projection);
    }

    /// Every committed occurrence projection, superseded ones included.
    pub fn projections(&self) -> impl Iterator<Item = &Arc<crate::service::project::Projection>> {
        self.projections.iter()
    }

    pub fn refinement(&self, handle: &str) -> Option<Arc<Refinement>> {
        self.refinements.get(handle).cloned()
    }

    /// Every committed refinement, in no stated order.
    pub fn refinements(&self) -> impl Iterator<Item = &Arc<Refinement>> {
        self.refinements.values()
    }

    pub fn insert_refinement(&mut self, refinement: Arc<Refinement>) {
        self.refinements
            .insert(refinement.handle.clone(), refinement);
    }

    pub fn run(&self, handle: &str) -> Option<Arc<Run>> {
        self.runs.get(handle).cloned()
    }

    /// Registers `run` under `handle`: its own, or that of a batch it issued.
    pub fn insert_run(&mut self, handle: String, run: Arc<Run>) {
        self.runs.insert(handle, run);
    }

    /// The refinement `handle` names.
    pub fn require_refinement(&self, handle: &str) -> Result<Arc<Refinement>, Fault> {
        self.refinement(handle).ok_or_else(|| {
            Fault::new(
                "unknown_handle",
                format!(
                    "`{}` names no refinement of this project and server; refinements are \
                     issued by `triager_refine`",
                    crate::service::wire::clip(handle, 80).0
                ),
            )
        })
    }

    pub fn snapshot(&self, handle: &str) -> Option<Arc<Snapshot>> {
        self.snapshots.get(handle).cloned()
    }

    pub fn set(&self, handle: &str) -> Option<Arc<Set>> {
        self.sets.get(handle).cloned()
    }

    pub fn insert_snapshot(&mut self, snapshot: Arc<Snapshot>) {
        self.snapshots.insert(snapshot.handle.clone(), snapshot);
    }

    pub fn insert_set(&mut self, set: Arc<Set>) {
        self.sets.insert(set.handle.clone(), set);
    }

    /// Every committed selection and view, in no stated order.
    pub fn sets(&self) -> impl Iterator<Item = &Arc<Set>> {
        self.sets.values()
    }

    /// Lets every artifact go: sets first, since they keep their snapshot.
    pub fn clear(&mut self) {
        self.runs.clear();
        self.refinements.clear();
        self.sets.clear();
        self.projections.clear();
        self.snapshots.clear();
    }

    fn unknown(handle: &str) -> Fault {
        Fault::new(
            "unknown_handle",
            format!(
                "`{}` names nothing of this project and server; handles are issued by \
                 `triager_open`, `triager_select` and `triager_compose`",
                crate::service::wire::clip(handle, 80).0
            ),
        )
    }

    /// The snapshot `handle` names. A handle of another kind is told apart from one
    /// that names nothing.
    pub fn require_snapshot(&self, handle: &str) -> Result<Arc<Snapshot>, Fault> {
        if let Some(snapshot) = self.snapshot(handle) {
            return Ok(snapshot);
        }
        match self.set(handle) {
            Some(set) => Err(Fault::new(
                "wrong_handle_kind",
                format!(
                    "`{handle}` is a {} and a snapshot is expected here",
                    set.kind.name()
                ),
            )),
            None => Err(Self::unknown(handle)),
        }
    }

    /// The selection or view `handle` names.
    pub fn require_set(&self, handle: &str) -> Result<Arc<Set>, Fault> {
        if let Some(set) = self.set(handle) {
            return Ok(set);
        }
        match self.snapshot(handle) {
            Some(_) => Err(Fault::new(
                "wrong_handle_kind",
                format!("`{handle}` is a snapshot and a selection or view is expected here"),
            )),
            None => Err(Self::unknown(handle)),
        }
    }

    /// The snapshot, selection or view `handle` names, as a population.
    pub fn require_population(&self, handle: &str) -> Result<Population, Fault> {
        if let Some(snapshot) = self.snapshot(handle) {
            return Ok(Population::All(snapshot));
        }
        self.set(handle)
            .map(Population::Of)
            .ok_or_else(|| Self::unknown(handle))
    }
}
