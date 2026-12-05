//! Requirements 2.4 and 6.2: the neighbours of an exemplar are the project's retrieval
//! within a view and in an explicit wider scope, with a deterministic encoder for the
//! vector route.

use super::*;

/// A deterministic encoder for the vector route: eight counts of byte classes.
struct ByteClasses;

impl ExplorationEncoder for ByteClasses {
    fn profile(&self) -> &str {
        "test-byte-classes-v1"
    }

    fn encode(&mut self, text: &str) -> Result<Option<Representation>, L2dError> {
        // A text that names the page 7 has no representation.
        if text.is_empty() || text.contains("/page/7 ") {
            return Ok(None);
        }
        let mut vector = vec![1.0f32; 8];
        for byte in text.bytes() {
            vector[(byte % 8) as usize] += 1.0;
        }
        Ok(Some(Representation::Vector(vector)))
    }

    fn unsupported_reason(&self) -> &str {
        "the test encoder does not represent this text"
    }

    fn scratch_bytes(&self) -> u64 {
        4096
    }
}

struct TestEncoders;

impl EncoderSource for TestEncoders {
    fn session_bytes(&self) -> u64 {
        64 * 1024
    }

    fn profile(&self) -> &str {
        "test-byte-classes-v1"
    }

    fn open(&self, budget: &mut MemoryBudget) -> Result<Box<dyn ExplorationEncoder>, L2dError> {
        budget.require_whole(self.session_bytes(), "the test encoder")?;
        Ok(Box::new(ByteClasses))
    }
}

/// Requirements 2.4 and 6.2: the neighbours of an exemplar are the project's direct
/// exemplar retrieval, within the refinement or with an explicit wider target, and
/// become a selection: neighbours in, the other members that were considered out,
/// members the encoder cannot represent and everything outside not evaluated.
#[test]
fn neighbours_are_the_projects_retrieval_within_a_view_and_in_an_explicit_wider_scope() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let options = HostOptions {
        encoder: Some(Encoders(Arc::new(TestEncoders))),
        ..HostOptions::default()
    };
    let host = Host::new(&entries, options);
    let archive = host.dir.path().join("private.zip");
    let snapshot = host.open("private")["snapshot"]
        .as_str()
        .unwrap()
        .to_string();
    let b = host.select_filter(&snapshot, "literal", "login failed user=u00");
    let wide = host.select_filter(&snapshot, "regex", "user=|/page/");
    let p = refine(
        &host,
        ("set", b["set"].as_str().unwrap()),
        json!({"kind": "patterns"}),
    );
    let pw = refine(
        &host,
        ("set", wide["set"].as_str().unwrap()),
        json!({"kind": "patterns"}),
    );
    let (p, pw) = (
        p["refinement"].as_str().unwrap().to_string(),
        pw["refinement"].as_str().unwrap().to_string(),
    );
    let seed = native_refinement(
        &archive,
        SearchQuery::literal("login failed user=u00"),
        &host.dir.path().join("native-seed"),
    );
    let target = native_refinement(
        &archive,
        SearchQuery::regex("user=|/page/"),
        &host.dir.path().join("native-wide"),
    );
    let exemplar = positions(std::slice::from_ref(&seed.rows[3].member)).remove(0);
    let b_members = count(&b, "counts", "in");

    let check = |method: &str,
                 within: &str,
                 with_target: bool,
                 encoder: &mut dyn ExplorationEncoder,
                 radius: f64| {
        let settings = ExploreSettings {
            exemplar_row: 3,
            scope: match within {
                "pattern" => exploration::Scope::WithinPattern,
                "other_patterns" => exploration::Scope::AcrossPatterns,
                _ => exploration::Scope::AllPatterns,
            },
            top_k: 12,
            radius,
            expected_profile: None,
        };
        let report = exploration::explore(
            &seed,
            with_target.then_some(&target),
            &settings,
            encoder,
            &mut budget(),
        )
        .unwrap();
        let mut action = json!({"kind": "neighbours", "exemplar": exemplar, "method": method,
                                "within": within, "top_k": 12, "radius": radius});
        if with_target {
            action["target"] = json!(pw);
        }
        let found = refine(&host, ("refinement", &p), action.clone());
        let handle = found["set"].as_str().unwrap().to_string();
        let mut expected: BTreeMap<String, f64> = report
            .neighbours
            .iter()
            .map(|neighbour| {
                (
                    positions(std::slice::from_ref(&neighbour.row.member)).remove(0),
                    neighbour.distance.unwrap(),
                )
            })
            .collect();
        assert_eq!(expected.len(), report.neighbours.len());
        assert!(
            !expected.is_empty(),
            "{method} {within}: no neighbour to compare"
        );
        expected.insert(exemplar.clone(), 0.0);
        assert_eq!(
            record_ids(&host, &handle),
            expected.keys().cloned().collect::<Vec<_>>(),
            "{method} {within} target {with_target}"
        );
        let considered: BTreeSet<&Member> = seed
            .rows
            .iter()
            .chain(with_target.then_some(&target.rows).into_iter().flatten())
            .map(|row| &row.member)
            .collect();
        let unsupported = report.unsupported.len() as u64;
        assert_eq!(count(&found, "counts", "in"), expected.len() as u64);
        assert_eq!(
            count(&found, "counts", "out"),
            considered.len() as u64 - expected.len() as u64 - unsupported
        );
        assert_eq!(
            count(&found, "counts", "unknown"),
            universe.len() as u64 - considered.len() as u64 + unsupported
        );
        assert_eq!(found["neighbours"]["eligible"], report.eligible);
        assert_eq!(found["neighbours"]["not_represented"], unsupported);
        assert_eq!(found["producer"]["profile"], report.profile.as_str());
        assert_eq!(found["cost"]["archive_scans"], 0);
        // The distance of a neighbour is its evidence.
        let (id, distance) = expected.iter().find(|(id, _)| **id != exemplar).unwrap();
        let evidence = host.ok(
            "triager_inspect",
            json!({"v": 1, "handle": handle, "view": "evidence", "record": id}),
        );
        let shown = evidence["explanation"][0]["distance"].as_f64().unwrap();
        assert!(
            (shown - distance).abs() < 1e-6,
            "{shown} against {distance}"
        );
        // The same search again is the same selection.
        let again = refine(&host, ("refinement", &p), action);
        assert_eq!(again["set"], handle.as_str());
        (found, report)
    };

    let (lexical, _) = check(
        "character_trigram",
        "all",
        false,
        &mut CharacterTrigram,
        0.6,
    );
    assert_eq!(lexical["cost"]["rows_encoded"], 0);
    assert_eq!(
        count(&lexical, "counts", "unknown"),
        universe.len() as u64 - b_members
    );
    check(
        "character_trigram",
        "pattern",
        false,
        &mut CharacterTrigram,
        0.6,
    );
    // Back to the wider scope, named explicitly: neighbours outside the seed search.
    let (wider, report) = check("character_trigram", "all", true, &mut CharacterTrigram, 0.6);
    assert!(
        report
            .neighbours
            .iter()
            .any(|neighbour| neighbour.outside_saved_search),
        "the wider search found nothing outside the seed"
    );
    assert_ne!(wider["set"], lexical["set"]);
    assert_eq!(wider["producer"]["target"], pw.as_str());

    // The vector route: every eligible member is encoded once, and a member without
    // a representation is reported as not covered, not as out.
    let rows_before = host.activity(&snapshot)["rows_encoded"].as_u64().unwrap();
    let (vector, report) = check("vector", "all", true, &mut ByteClasses, 0.05);
    assert!(!report.unsupported.is_empty(), "no member without a vector");
    assert_eq!(vector["cost"]["rows_encoded"], report.eligible + 1);
    assert_eq!(
        host.activity(&snapshot)["rows_encoded"].as_u64().unwrap(),
        rows_before + report.eligible + 1
    );
    let unsupported = positions(std::slice::from_ref(
        &report.unsupported[0].member.row.member,
    ))
    .remove(0);
    let evidence = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": snapshot, "view": "evidence", "record": unsupported,
               "sets": {"n": vector["set"]}}),
    );
    assert_eq!(evidence["membership"]["n"]["state"], "not_evaluated");
    assert_eq!(evidence["explanation"][0]["reason"], "not_represented");

    // A record that is no member of the refined selection is no exemplar.
    let outsider = universe
        .iter()
        .find(|original| !original.text.contains("login failed"))
        .unwrap();
    let (code, _) = host.err(
        "triager_refine",
        json!({"v": 1, "refinement": p, "action": {
            "kind": "neighbours", "exemplar": outsider.id(), "method": "character_trigram",
            "top_k": 3, "radius": 0.5}}),
    );
    assert_eq!(code, "record_not_in_scope");
    // Without an encoder the vector route is refused by name, before any work.
    let plain = Host::new(&entries, HostOptions::default());
    let snapshot = plain.open("private")["snapshot"]
        .as_str()
        .unwrap()
        .to_string();
    let b = plain.select_filter(&snapshot, "literal", "login failed");
    let p = refine(
        &plain,
        ("set", b["set"].as_str().unwrap()),
        json!({"kind": "patterns"}),
    );
    let (code, message) = plain.err(
        "triager_refine",
        json!({"v": 1, "refinement": p["refinement"], "action": {
            "kind": "neighbours", "exemplar": exemplar, "method": "vector",
            "top_k": 3, "radius": 0.5}}),
    );
    assert_eq!(code, "unsupported_operation", "{message}");
}
