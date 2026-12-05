//! Requirement 2.4: the patterns of a selection are the project's catalogue and its
//! refinement, and split, merge and preview bind them to immutable sets.

use super::*;

/// Requirement 2.4: the patterns of a selection are the project's catalogue of its
/// members; a split and a merge are new revisions with their parent, and the earlier
/// revision reads as before; a pattern is a selection with exact membership, its
/// exceptions out and everything else not evaluated; a preview counts without
/// changing anything.
#[test]
fn patterns_split_merge_and_preview_bind_the_projects_refinement_to_immutable_sets() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let host = Host::new(&entries, HostOptions::default());
    let archive = host.dir.path().join("private.zip");
    let snapshot = host.open("private")["snapshot"]
        .as_str()
        .unwrap()
        .to_string();
    let b = host.select_filter(&snapshot, "glob", "*login*");
    let b_set = b["set"].as_str().unwrap();
    let b_members = count(&b, "counts", "in");
    let expected: Vec<&Orig> = universe
        .iter()
        .filter(|original| original.text.contains("login"))
        .collect();
    assert_eq!(b_members, expected.len() as u64);

    let native_dir = host.dir.path().join("native");
    let native = native_refinement(&archive, SearchQuery::glob("*login*"), &native_dir);
    assert_eq!(native.rows.len() as u64, b_members);
    assert!(native.groups.len() >= 2, "{}", native.groups.len());

    let before = host.activity(&snapshot);
    let p = refine(&host, ("set", b_set), json!({"kind": "patterns"}));
    let p_handle = p["refinement"].as_str().unwrap().to_string();
    assert_eq!(p["revision"], native.revision.as_str(), "{p}");
    assert_eq!(p["groups"], native.groups.len() as u64);
    assert_eq!(p["set"], b_set);
    assert_eq!(p["parent"], Value::Null);
    assert_eq!(p["members"]["distinct_originals"], b_members);
    assert_eq!(p["cost"]["archive_scans"], 2, "{p}");
    let after = host.activity(&snapshot);
    assert_eq!(
        after["archive_scans"].as_u64().unwrap(),
        before["archive_scans"].as_u64().unwrap() + 2
    );
    // Asked again, the refinement is the same and nothing is read.
    let again = refine(&host, ("set", b_set), json!({"kind": "patterns"}));
    assert_eq!(again, p);
    assert_eq!(
        host.activity(&snapshot)["archive_scans"],
        after["archive_scans"]
    );

    // Every pattern, page by page, with the project's counts; without a projection
    // no text of the source is shown.
    let listed = all_patterns(&host, &p_handle, 3);
    assert_eq!(listed.len(), native.groups.len());
    let mut grouped = 0;
    for (row, group) in listed.iter().zip(&native.groups) {
        assert_eq!(row["pattern"], group.id as u64);
        assert_eq!(row["members"], group.counts.members);
        assert_eq!(row["occurrences"], group.counts.occurrences);
        assert_eq!(row["distinct_texts"], group.counts.distinct_texts);
        assert!(row.get("template").is_none(), "{row}");
        grouped += group.counts.members;
    }
    assert_eq!(
        grouped + p["ungrouped"]["members"].as_u64().unwrap(),
        b_members
    );
    let templates = refine(
        &host,
        ("refinement", &p_handle),
        json!({"kind": "list", "limit": 2, "projection": ["template"]}),
    );
    assert_eq!(
        templates["patterns"][0]["template"],
        native.groups[0].template.as_str()
    );

    // A pattern as a selection: exact members in, the other members of B out, and
    // every original outside B not evaluated.
    for group in &native.groups {
        let set = pattern_set(&host, &snapshot, &p_handle, group.id as u64);
        let handle = set["set"].as_str().unwrap();
        assert_eq!(record_ids(&host, handle), members_of(&native, group.id));
        assert_eq!(count(&set, "counts", "in"), group.counts.members);
        assert_eq!(
            count(&set, "counts", "out"),
            b_members - group.counts.members
        );
        assert_eq!(
            count(&set, "counts", "unknown"),
            universe.len() as u64 - b_members
        );
        assert_eq!(set["cost"]["archive_scans"], 0, "{set}");
        assert_eq!(
            set["producer"]["refinement_revision"],
            native.revision.as_str()
        );
    }

    // Split the largest pattern, as the project's refinement splits it.
    let largest = native
        .groups
        .iter()
        .max_by_key(|group| (group.counts.members, std::cmp::Reverse(group.id)))
        .unwrap();
    let regex = "user=u0";
    let native_split = native.split(largest.id, regex, &budget()).unwrap();
    let split = refine(
        &host,
        ("refinement", &p_handle),
        json!({"kind": "split", "pattern": largest.id, "regex": regex}),
    );
    let split_handle = split["refinement"].as_str().unwrap().to_string();
    assert_ne!(split_handle, p_handle);
    assert_eq!(split["parent"], p_handle.as_str());
    assert_eq!(split["revision"], native_split.revision.as_str());
    assert_eq!(split["groups"], native_split.groups.len() as u64);
    let made = split["changed"]["new_pattern"].as_u64().unwrap();
    let kept = members_of(&native_split, largest.id);
    let off = members_of(&native_split, made as usize);
    assert!(!kept.is_empty() && !off.is_empty());
    assert_eq!(split["changed"]["kept"]["members"], kept.len() as u64);
    assert_eq!(split["changed"]["split_off"]["members"], off.len() as u64);
    assert_eq!(
        split["changed"]["before"]["members"],
        (kept.len() + off.len()) as u64
    );
    let off_set = pattern_set(&host, &snapshot, &split_handle, made);
    assert_eq!(record_ids(&host, off_set["set"].as_str().unwrap()), off);
    // The parent revision is unchanged: the same groups, and the same members under
    // the handle its pattern had before the split.
    assert_eq!(all_patterns(&host, &p_handle, 100), listed);
    let unsplit = pattern_set(&host, &snapshot, &p_handle, largest.id as u64);
    assert_eq!(
        record_ids(&host, unsplit["set"].as_str().unwrap()),
        members_of(&native, largest.id)
    );
    // The same split again is the same revision.
    let same = refine(
        &host,
        ("refinement", &p_handle),
        json!({"kind": "split", "pattern": largest.id, "regex": regex}),
    );
    assert_eq!(same["refinement"], split_handle.as_str());

    // Merging the two halves again gives the members of the pattern before.
    let native_merged = native_split
        .merge(&[largest.id, made as usize], &budget())
        .unwrap();
    let merged = refine(
        &host,
        ("refinement", &split_handle),
        json!({"kind": "merge", "patterns": [largest.id, made]}),
    );
    assert_eq!(merged["revision"], native_merged.revision.as_str());
    assert_eq!(merged["parent"], split_handle.as_str());
    assert_eq!(
        merged["changed"]["merged"]["members"],
        largest.counts.members
    );
    let merged_set = pattern_set(
        &host,
        &snapshot,
        merged["refinement"].as_str().unwrap(),
        largest.id as u64,
    );
    assert_eq!(
        record_ids(&host, merged_set["set"].as_str().unwrap()),
        members_of(&native, largest.id)
    );

    // A preview of a given regex counts what the project's preview lists.
    let native_preview = native
        .preview_query(largest.id, "attempt=[0-3]", &budget())
        .unwrap();
    let preview = refine(
        &host,
        ("refinement", &p_handle),
        json!({"kind": "preview", "pattern": largest.id, "regex": "attempt=[0-3]"}),
    );
    let shown = &preview["preview"];
    for (field, members) in [
        ("member_matches", &native_preview.member_matches),
        ("member_misses", &native_preview.member_misses),
        ("background_matches", &native_preview.background_matches),
        ("background_misses", &native_preview.background_misses),
    ] {
        assert_eq!(shown[field]["count"], members.len() as u64, "{field}");
        let first: Vec<String> = positions(members).into_iter().take(10).collect();
        assert_eq!(shown[field]["first"], json!(first), "{field}");
    }
    assert_eq!(shown["regex_proposed"], false);
    assert!(
        preview.get("refinement").is_none(),
        "a preview makes nothing"
    );
    // Without a regex the project's proposed query is previewed, or refused as the
    // project refuses it.
    for group in &native.groups {
        let action = json!({"kind": "preview", "pattern": group.id});
        match native.proposed_regex(group.id, &budget()) {
            Ok(proposed) => {
                let preview = refine(&host, ("refinement", &p_handle), action);
                assert_eq!(preview["preview"]["regex"], proposed.as_str());
                assert_eq!(preview["preview"]["regex_proposed"], true);
                assert_eq!(
                    preview["preview"]["member_misses"]["count"], 0,
                    "a proposed query matches every member: {preview}"
                );
            }
            Err(_) => {
                let (code, message) = host.err(
                    "triager_refine",
                    json!({"v": 1, "refinement": p_handle, "action": action}),
                );
                assert_eq!(code, "refused", "{message}");
            }
        }
    }

    // What is not a filter over a whole snapshot has no catalogue, and says why.
    let a = host.select_top(&snapshot, 10);
    let (code, message) = host.err(
        "triager_refine",
        json!({"v": 1, "set": a["set"], "action": {"kind": "patterns"}}),
    );
    assert_eq!(code, "refused");
    assert!(message.contains("another producer"), "{message}");
    let inside = host.select_filter(a["set"].as_str().unwrap(), "glob", "*login*");
    let (code, message) = host.err(
        "triager_refine",
        json!({"v": 1, "set": inside["set"], "action": {"kind": "patterns"}}),
    );
    assert_eq!(code, "refused");
    assert!(message.contains("inside another set"), "{message}");
    let (code, _) = host.err(
        "triager_select",
        json!({"v": 1, "scope": snapshot, "producer": {
            "kind": "filter", "syntax": "pattern", "refinement": p_handle, "pattern": 9_999}}),
    );
    assert_eq!(code, "unknown_pattern");
    // A region is composed, and a field or time drill (task 3.1) works on a set, not a
    // refinement.
    for (action, expected) in [
        ("region", "unsupported_operation"),
        ("field", "invalid_arguments"),
        ("time", "invalid_arguments"),
    ] {
        let (code, message) = host.err(
            "triager_refine",
            json!({"v": 1, "refinement": p_handle, "action": {"kind": action}}),
        );
        assert_eq!(code, expected, "{message}");
    }
    // A pattern inside a view: outside the view nothing is evaluated.
    let in_view = pattern_set(
        &host,
        a["set"].as_str().unwrap(),
        &p_handle,
        largest.id as u64,
    );
    assert_eq!(count(&in_view, "counts", "parent"), 10);
    let top: BTreeSet<String> = record_ids(&host, a["set"].as_str().unwrap())
        .into_iter()
        .collect();
    let both: Vec<String> = members_of(&native, largest.id)
        .into_iter()
        .filter(|id| top.contains(id))
        .collect();
    assert_eq!(record_ids(&host, in_view["set"].as_str().unwrap()), both);
}
