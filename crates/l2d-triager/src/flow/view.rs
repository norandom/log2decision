//! Views of the workflow: the location scope of an occurrence search, what a view holds
//! and takes in memory, the membership of a record, and the facets summarized over a
//! view's members.

use std::collections::BTreeMap;
use std::mem::size_of;
use std::sync::Arc;

use super::{Counts, Dataset, Member, Occurrence, Recommendation, Record, Region, Step};

/// Facet drills keep their host/hour predicates. A search combining original
/// and location fields retains one bit per source group, shared by later drills.
#[derive(Clone, Debug, Default)]
pub(super) struct LocationScope {
    pub(super) host: Option<Option<String>>,
    pub(super) hour: Option<Option<String>>,
    pub(super) groups: Option<Arc<Vec<u64>>>,
}

fn hour_prefix(time: Option<&str>) -> Option<&str> {
    let time = time?;
    if !time.ends_with('Z') {
        return None;
    }
    let prefix = time.get(..13)?;
    (prefix.as_bytes().get(10) == Some(&b'T')).then_some(prefix)
}

impl LocationScope {
    pub(super) fn locations<'a>(
        &'a self,
        record: &'a Record,
        offset: usize,
    ) -> impl Iterator<Item = (usize, &'a Occurrence)> {
        record
            .occurrences
            .iter()
            .enumerate()
            .filter(move |(index, group)| {
                let bit = offset + index;
                self.groups
                    .as_ref()
                    .is_none_or(|bits| bits[bit / 64] & (1_u64 << (bit % 64)) != 0)
                    && self.contains(group)
            })
    }

    fn contains(&self, location: &Occurrence) -> bool {
        if let Some(host) = &self.host
            && *host != location.host
        {
            return false;
        }
        if let Some(hour) = &self.hour {
            return hour.as_deref().and_then(|value| value.get(..13))
                == hour_prefix(location.time.as_deref());
        }
        true
    }
}

#[derive(Debug)]
pub struct View {
    pub id: usize,
    pub parent: Option<usize>,
    pub step: Option<Step>,
    pub title: String,
    pub counts: Counts,
    pub members: Vec<Member>,
    pub regions: BTreeMap<Region, Counts>,
    pub hosts: BTreeMap<Option<String>, Counts>,
    pub hours: BTreeMap<Option<String>, Counts>,
    pub(super) scope: LocationScope,
}

impl View {
    pub fn is_final(&self) -> bool {
        matches!(self.step, Some(Step::Allocate(_)))
    }

    pub(super) fn bytes(&self) -> u64 {
        let keys = self
            .hosts
            .keys()
            .chain(self.hours.keys())
            .map(|key| 192 + key.as_ref().map_or(0, String::capacity) as u64)
            .sum::<u64>();
        let scope_bytes = [&self.scope.host, &self.scope.hour]
            .into_iter()
            .filter_map(|value| value.as_ref()?.as_ref())
            .map(String::capacity)
            .sum::<usize>();
        let step_bytes = match &self.step {
            Some(Step::Search(search)) => search.query.capacity(),
            Some(Step::Host(Some(value)) | Step::Hour(Some(value))) => value.capacity(),
            _ => 0,
        };
        2048 + keys
            + (self.title.capacity() + scope_bytes + step_bytes) as u64
            + (self.members.capacity() * size_of::<Member>()) as u64
    }
}

#[derive(Clone, Copy)]
pub(super) struct Membership {
    pub(super) scored: bool,
    pub(super) matched: bool,
    pub(super) recommendation: Recommendation,
}

impl Membership {
    pub(super) fn regions(self) -> [Region; 2] {
        let overlap = match (self.scored, self.matched) {
            (true, false) => Region::AOnly,
            (true, true) => Region::Both,
            (false, true) => Region::BOnly,
            (false, false) => Region::Neither,
        };
        let recommended = match self.recommendation {
            Recommendation::In => Region::Recommended,
            Recommendation::Out => Region::Pass,
            Recommendation::Unknown => Region::Unknown,
        };
        [overlap, recommended]
    }
}

type Facets = BTreeMap<Option<String>, (usize, Counts)>;

fn tally(facets: &mut Facets, key: Option<String>, original: usize, count: u64) {
    // Occurrences for an original are contiguous. Credit the original once per bucket.
    let (last, counts) = facets.entry(key).or_insert((usize::MAX, Counts::default()));
    if *last != original {
        counts.originals += 1;
        *last = original;
    }
    counts.occurrences += count;
}

pub(super) fn summarize(
    data: &Dataset,
    membership: &[Membership],
    group_offsets: &[usize],
    view: &mut View,
) {
    let mut hosts = Facets::new();
    let mut hours = Facets::new();
    view.regions = Region::ALL
        .into_iter()
        .map(|region| (region, Counts::default()))
        .collect();
    for member in &view.members {
        view.counts.originals += 1;
        view.counts.occurrences += member.occurrences;
        for region in membership[member.record].regions() {
            let counts = view
                .regions
                .get_mut(&region)
                .expect("all regions initialized");
            counts.originals += 1;
            counts.occurrences += member.occurrences;
        }
        for (_, group) in view
            .scope
            .locations(&data.records[member.record], group_offsets[member.record])
        {
            tally(&mut hosts, group.host.clone(), member.record, group.count);
            let hour = hour_prefix(group.time.as_deref()).map(|prefix| format!("{prefix}:00Z"));
            tally(&mut hours, hour, member.record, group.count);
        }
    }
    view.hosts = hosts
        .into_iter()
        .map(|(key, (_, counts))| (key, counts))
        .collect();
    view.hours = hours
        .into_iter()
        .map(|(key, (_, counts))| (key, counts))
        .collect();
}
