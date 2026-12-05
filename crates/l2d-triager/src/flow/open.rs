//! Opening a workflow over a dataset within a memory budget, and what an open workflow
//! states: its dataset, views, membership and locations.

use std::collections::{BTreeMap, HashSet};
use std::mem::size_of;

use super::{
    CProducer, Counts, Dataset, HashWriter, LocationScope, MAX_HISTORY_BYTES, Member, Membership,
    Occurrence, Recommendation, Search, View, Workflow, dataset_bytes, score_order, summarize,
};
use l2d_core::{MemoryBudget, MemorySettings};
use sha2::{Digest, Sha256};

impl Workflow {
    pub fn new(data: Dataset, top_k: usize, filter: Search) -> Result<Self, String> {
        let memory =
            MemoryBudget::observe(&MemorySettings::default()).map_err(|e| e.to_string())?;
        Self::with_budget(data, top_k, filter, memory)
    }

    pub fn with_budget(
        data: Dataset,
        top_k: usize,
        filter: Search,
        mut memory: MemoryBudget,
    ) -> Result<Self, String> {
        let held = dataset_bytes(&data) + filter.query.capacity() as u64 + 4096;
        memory
            .require_whole(held, "retaining native triager evidence")
            .map_err(|e| e.to_string())?;
        memory.hold(memory.held_bytes() + held);
        // Allow indexing, ID validation, two facet maps and their construction scratch.
        let mut scratch = 8192 + data.records.len() as u64 * 192 + data.title.capacity() as u64;
        for record in &data.records {
            for group in &record.occurrences {
                scratch += 1024 + group.host.as_ref().map_or(0, String::len) as u64 * 3;
            }
        }
        let matcher = filter.matcher(&memory)?;
        if matcher.uses_occurrence() {
            return Err("Set B selects whole originals. Apply a host or _time query inside a view to narrow its occurrences.".into());
        }
        if !matcher.is_predicate() {
            return Err(
                "Set B is a membership filter. Apply sort, head, tail or dedup inside a view."
                    .into(),
            );
        }
        memory
            .require_whole(
                scratch + matcher.reserved_bytes(),
                "preparing retained triager views",
            )
            .map_err(|e| e.to_string())?;
        let mut ids = HashSet::with_capacity(data.records.len());
        let mut membership = Vec::with_capacity(data.records.len());
        let mut members = Vec::with_capacity(data.records.len());
        let mut group_count = 0;
        let mut group_offsets = Vec::with_capacity(data.records.len() + 1);
        let mut total_occurrences = 0u64;
        for (index, record) in data.records.iter().enumerate() {
            if record.id.is_empty() || !ids.insert(&record.id) || !record.score.is_finite() {
                return Err("retained records need distinct nonempty IDs and finite scores".into());
            }
            if data.occurrences_known == record.occurrences.is_empty() {
                return Err(
                    "record locations disagree with snapshot occurrence availability".into(),
                );
            }
            if data.c_producer == CProducer::Unavailable
                && record.recommendation != Recommendation::Unknown
            {
                return Err("C membership requires retained producer evidence".into());
            }
            let count = record.occurrences.iter().try_fold(0u64, |sum, group| {
                if group.count == 0 {
                    return Err("occurrence groups need a positive count");
                }
                sum.checked_add(group.count)
                    .ok_or("occurrence total overflows")
            })?;
            total_occurrences = total_occurrences
                .checked_add(count)
                .ok_or("snapshot occurrence total overflows")?;
            group_offsets.push(group_count);
            group_count += record.occurrences.len();
            members.push(Member {
                record: index,
                occurrences: count,
                allocation: None,
            });
            membership.push(Membership {
                scored: false,
                matched: false,
                recommendation: record.recommendation,
            });
        }
        group_offsets.push(group_count);
        drop(ids);
        // Live beside the pipeline: the indexing scratch, the compiled query and
        // the copy of the members handed to it.
        let beside =
            scratch + matcher.reserved_bytes() + (members.len() * size_of::<Member>()) as u64;
        for m in matcher.select(&data.records, members.clone(), None, beside, &memory)? {
            membership[m.record].matched = true;
        }
        drop(matcher);
        let mut ranking: Vec<_> = (0..data.records.len()).collect();
        ranking.sort_unstable_by(|&a, &b| score_order(&data.records[a], &data.records[b]));
        for index in ranking.into_iter().take(top_k) {
            membership[index].scored = true;
        }
        members.sort_unstable_by(|a, b| data.records[a.record].id.cmp(&data.records[b.record].id));
        let mut hash = HashWriter(Sha256::new());
        serde_json::to_writer(&mut hash, &data).map_err(|e| e.to_string())?;
        let mut root = View {
            id: 0,
            parent: None,
            step: None,
            title: data.title.clone(),
            counts: Counts::default(),
            members,
            scope: LocationScope::default(),
            regions: BTreeMap::new(),
            hosts: BTreeMap::new(),
            hours: BTreeMap::new(),
        };
        summarize(&data, &membership, &group_offsets, &mut root);
        let history_bytes = root.bytes();
        if history_bytes > MAX_HISTORY_BYTES {
            return Err("root projection exceeds the native view history byte limit".into());
        }
        let root_bytes = history_bytes
            + (membership.capacity() * size_of::<Membership>()) as u64
            + (group_offsets.capacity() * size_of::<usize>()) as u64;
        memory
            .require_whole(root_bytes, "retaining the root view")
            .map_err(|e| e.to_string())?;
        memory.hold(memory.held_bytes() + root_bytes);
        Ok(Self {
            data,
            dataset_sha256: format!("{:x}", hash.0.finalize()),
            top_k,
            filter,
            membership,
            group_offsets,
            views: vec![root],
            active: 0,
            history_bytes,
            memory,
        })
    }

    pub fn dataset(&self) -> &Dataset {
        &self.data
    }
    pub fn memory(&self) -> &MemoryBudget {
        &self.memory
    }
    pub fn view(&self) -> &View {
        &self.views[self.active]
    }
    pub fn views(&self) -> &[View] {
        &self.views
    }
    pub fn top_k(&self) -> usize {
        self.top_k
    }
    pub fn root_search(&self) -> &Search {
        &self.filter
    }
    pub fn membership(&self, record_index: usize) -> (bool, bool, Recommendation) {
        let m = self.membership[record_index];
        (m.scored, m.matched, m.recommendation)
    }

    pub fn locations(&self, record_index: usize) -> impl Iterator<Item = &Occurrence> {
        let view = self.view();
        view.members
            .iter()
            .find(|m| m.record == record_index)
            .into_iter()
            .flat_map(move |member| {
                view.scope.locations(
                    &self.data.records[member.record],
                    self.group_offsets[member.record],
                )
            })
            .map(|(_, group)| group)
    }
}
