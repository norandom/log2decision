//! Moving through a workflow: searching a view's members, going to a view and back,
//! drilling into a child view, and the receipt that replays the branches when the
//! workflow is reopened.

use std::collections::BTreeMap;
use std::mem::size_of;
use std::sync::Arc;

use super::query;
use super::{
    Branch, Counts, Dataset, LocationScope, MAX_HISTORY_BYTES, MAX_VIEWS, Member, Pool,
    RECEIPT_VERSION, Receipt, SearchMatcher, Step, View, Workflow, allocate, summarize,
};
use l2d_core::{MemoryBudget, MemorySettings};
use sha2::{Digest, Sha256};

impl Workflow {
    fn search_members(
        &self,
        parent: &View,
        matcher: &SearchMatcher,
        scope: &mut LocationScope,
        scratch: u64,
    ) -> Result<(Vec<Member>, u64), String> {
        let work_bytes = scratch + matcher.reserved_bytes();
        // The copy of the parent's members handed to the pipeline.
        let copy_bytes = (parent.members.len() * size_of::<Member>()) as u64;
        if !matcher.uses_occurrence() {
            self.memory
                .require_whole(work_bytes, "searching triager originals")
                .map_err(|e| e.to_string())?;
            let members = matcher.select(
                &self.data.records,
                parent.members.clone(),
                None,
                work_bytes + copy_bytes,
                &self.memory,
            )?;
            return Ok((members, 0));
        }
        if !self.data.occurrences_known {
            return Err(
                "Host and _time searches require occurrence locations, which this source does not retain."
                    .into(),
            );
        }
        let words = self.group_offsets.last().copied().unwrap_or(0).div_ceil(64);
        let mask_bytes = (words * size_of::<u64>()) as u64 + 64;
        self.memory
            .require_whole(
                work_bytes + mask_bytes,
                "projecting matching occurrence groups",
            )
            .map_err(|e| e.to_string())?;
        let mut mask = vec![0_u64; words];
        for m in &parent.members {
            let row = &self.data.records[m.record];
            let offset = self.group_offsets[m.record];
            for (index, _) in parent.scope.locations(row, offset) {
                let bit = offset + index;
                mask[bit / 64] |= 1_u64 << (bit % 64);
            }
        }
        let selected = matcher.select(
            &self.data.records,
            parent.members.clone(),
            Some(query::Occurrences {
                mask: &mut mask,
                offsets: &self.group_offsets,
            }),
            work_bytes + mask_bytes + copy_bytes,
            &self.memory,
        )?;
        let members = selected
            .into_iter()
            .map(|m| {
                let offset = self.group_offsets[m.record];
                let occurrences = self.data.records[m.record]
                    .occurrences
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| {
                        let bit = offset + index;
                        mask[bit / 64] & (1_u64 << (bit % 64)) != 0
                    })
                    .map(|(_, group)| group.count)
                    .sum();
                Member { occurrences, ..m }
            })
            .collect();
        scope.groups = Some(Arc::new(mask));
        // Descendants share the Arc. Only the creating view adds this allocation to history.
        Ok((members, mask_bytes))
    }

    pub fn goto(&mut self, id: usize) -> Result<(), String> {
        if id >= self.views.len() {
            return Err("unknown view handle".into());
        }
        self.active = id;
        Ok(())
    }

    pub fn back(&mut self) -> bool {
        if let Some(parent) = self.view().parent {
            self.active = parent;
            true
        } else {
            false
        }
    }

    pub fn drill(&mut self, step: Step) -> Result<usize, String> {
        let parent = self.view();
        if parent.is_final() {
            return Err(
                "This work set is allocated. Go back to its candidate to refine or allocate again."
                    .into(),
            );
        }
        if let Some(existing) = self
            .views
            .iter()
            .find(|v| v.parent == Some(parent.id) && v.step.as_ref() == Some(&step))
        {
            self.active = existing.id;
            return Ok(self.active);
        }
        if self.views.len() >= MAX_VIEWS {
            return Err("native session reached its 128-view limit".into());
        }
        // Compile before cloning the parent predicates or allocating branch scratch.
        let compiled = match &step {
            Step::Search(search) => Some(search.matcher(&self.memory)?),
            _ => None,
        };
        // The new view can never have more rows or facet keys than its navigation parent.
        let text_bytes = match &step {
            Step::Search(search) => search.query.len() as u64,
            _ => 0,
        };
        let scratch = 8192 + parent.bytes() * 6 + text_bytes * 24;
        let matcher_bytes = compiled.as_ref().map_or(0, SearchMatcher::reserved_bytes);
        self.memory
            .require_whole(scratch + matcher_bytes, "preparing triager branch")
            .map_err(|e| e.to_string())?;
        let mut scope = parent.scope.clone();
        match &step {
            Step::Host(value) if parent.hosts.contains_key(value) => {
                scope.host = Some(value.clone())
            }
            Step::Hour(value) if parent.hours.contains_key(value) => {
                scope.hour = Some(value.clone())
            }
            Step::Host(_) | Step::Hour(_) => {
                return Err("occurrence facet is unavailable in this view".into());
            }
            _ => (),
        }
        let mut projection_bytes = 0;
        let members = match &step {
            Step::Allocate(budget) => allocate(&self.data, parent, budget)?,
            Step::Search(_) => {
                let matcher = compiled
                    .as_ref()
                    .expect("search compiled before branch allocation");
                let (members, bytes) = self.search_members(parent, matcher, &mut scope, scratch)?;
                projection_bytes = bytes;
                members
            }
            Step::Region(region) => parent
                .members
                .iter()
                .copied()
                .filter(|m| self.membership[m.record].regions().contains(region))
                .map(|m| Member {
                    allocation: None,
                    ..m
                })
                .collect(),
            Step::Host(_) | Step::Hour(_) => parent
                .members
                .iter()
                .filter_map(|m| {
                    let occurrences = scope
                        .locations(&self.data.records[m.record], self.group_offsets[m.record])
                        .map(|(_, g)| g.count)
                        .sum();
                    (occurrences > 0).then_some(Member {
                        record: m.record,
                        occurrences,
                        allocation: None,
                    })
                })
                .collect(),
        };
        drop(compiled);
        let mut view = View {
            id: self.views.len(),
            parent: Some(parent.id),
            title: step.title(),
            step: Some(step),
            counts: Counts::default(),
            members,
            scope,
            regions: BTreeMap::new(),
            hosts: BTreeMap::new(),
            hours: BTreeMap::new(),
        };
        summarize(&self.data, &self.membership, &self.group_offsets, &mut view);
        let bytes = view.bytes() + projection_bytes;
        if self.history_bytes + bytes > MAX_HISTORY_BYTES {
            return Err("native session reached its view history byte limit".into());
        }
        self.memory
            .require_whole(bytes, "retaining a triager branch")
            .map_err(|e| e.to_string())?;
        self.history_bytes += bytes;
        self.memory.hold(self.memory.held_bytes() + bytes);
        self.active = view.id;
        self.views.push(view);
        Ok(self.active)
    }

    fn result_sha256(&self) -> String {
        let view = self.view();
        let mut hash = Sha256::new();
        for member in &view.members {
            let record = &self.data.records[member.record];
            hash.update((record.id.len() as u64).to_le_bytes());
            hash.update(record.id.as_bytes());
            hash.update([match member.allocation {
                None => 0,
                Some(Pool::General) => 1,
                Some(Pool::Unfamiliar) => 2,
                Some(Pool::Audit) => 3,
            }]);
            hash.update(member.occurrences.to_le_bytes());
            // The dataset pin fixes occurrence group order and content. Hashing group
            // positions distinguishes two host/time projections with the same count.
            for (index, _) in view
                .scope
                .locations(record, self.group_offsets[member.record])
            {
                hash.update((index as u64).to_le_bytes());
            }
            hash.update(u64::MAX.to_le_bytes());
        }
        format!("{:x}", hash.finalize())
    }

    pub fn receipt(&self) -> Receipt {
        Receipt {
            version: RECEIPT_VERSION,
            dataset_sha256: self.dataset_sha256.clone(),
            c_producer: self.data.c_producer,
            top_k: self.top_k,
            filter: self.filter.clone(),
            branches: self
                .views
                .iter()
                .skip(1)
                .map(|view| Branch {
                    parent: view.parent.expect("child view"),
                    step: view.step.clone().expect("child step"),
                })
                .collect(),
            active: self.active,
            counts: self.view().counts.for_receipt(self.data.occurrences_known),
            allocated: self.view().is_final(),
            result_sha256: self.result_sha256(),
        }
    }

    pub fn reopen(data: Dataset, receipt: &Receipt) -> Result<Self, String> {
        let memory =
            MemoryBudget::observe(&MemorySettings::default()).map_err(|e| e.to_string())?;
        Self::reopen_with_budget(data, receipt, memory)
    }

    pub fn reopen_with_budget(
        data: Dataset,
        receipt: &Receipt,
        memory: MemoryBudget,
    ) -> Result<Self, String> {
        if receipt.version == 1 {
            return Err(
                "this native receipt is version 1, whose audit pool used a 32-bit key \
                        that the service never used; open the source again and save a new \
                        receipt"
                    .into(),
            );
        }
        if receipt.version != RECEIPT_VERSION {
            return Err("unsupported native receipt version".into());
        }
        if receipt.branches.len() >= MAX_VIEWS {
            return Err("receipt exceeds view limit".into());
        }
        if receipt.c_producer != data.c_producer {
            return Err("receipt requires a different C producer projection".into());
        }
        let mut workflow = Self::with_budget(data, receipt.top_k, receipt.filter.clone(), memory)?;
        if receipt.dataset_sha256 != workflow.dataset_sha256 {
            return Err(
                "receipt refers to a different retained dataset or evidence projection".into(),
            );
        }
        for (i, branch) in receipt.branches.iter().enumerate() {
            workflow.goto(branch.parent)?;
            if workflow.drill(branch.step.clone())? != i + 1 {
                return Err("duplicate branch in saved receipt".into());
            }
        }
        workflow.goto(receipt.active)?;
        if workflow
            .view()
            .counts
            .for_receipt(workflow.data.occurrences_known)
            != receipt.counts
            || workflow.view().is_final() != receipt.allocated
            || workflow.result_sha256() != receipt.result_sha256
        {
            return Err(
                "receipt replay differs in membership, occurrence scope, order or allocation"
                    .into(),
            );
        }
        Ok(workflow)
    }
}
