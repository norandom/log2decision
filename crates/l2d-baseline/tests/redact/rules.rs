//! Section Rules, with its banner and its helpers `literal` and `rules`: confirmed
//! rules replace their fragments by the placeholder, are saved with the mark set and
//! hashed down to their order, apply the same at fitting and at scoring and change the
//! features as stated; the routing option gives the same features as its rule.

use super::*;

// ---------------------------------------------------------------------------------------
// Rules
// ---------------------------------------------------------------------------------------

fn literal(fragment: &str) -> RedactionRule {
    RedactionRule {
        kind: RedactionKind::Literal,
        fragment: fragment.into(),
        placeholder: DEFAULT_PLACEHOLDER.into(),
    }
}

fn rules(list: Vec<RedactionRule>) -> RedactionRules {
    RedactionRules::new(list, &budget()).unwrap()
}

#[test]
fn confirmed_rules_replace_their_fragments_by_the_placeholder() {
    let (set, logs, summary, mut budget) = mark_fixture(SQL_INJECTION);
    let proposals = propose_file(
        &set,
        &logs,
        &summary,
        &mut budget,
        &RedactionSettings::default(),
    );
    // The analyst confirms the host and one endpoint path (16.5).
    let confirmed = RedactionRules::confirmed(
        [proposals.get(HOST).unwrap(), proposals.get(ANADIR).unwrap()],
        &budget,
    )
    .unwrap();
    // Longer fragments first, so a fragment inside another is replaced after it.
    assert_eq!(confirmed.rules(), [literal(ANADIR), literal(HOST)]);
    let p = DEFAULT_PLACEHOLDER;
    assert_eq!(
        confirmed.apply("GET http://localhost:8080/tienda1/publico/anadir.jsp?id=7&x=y"),
        format!("GET http://{p}{p}?id=7&x=y")
    );
    // A text without the fragments is handed back as it is.
    let untouched = "GET http://other.example/tienda1/publico/anadir.jspx?id=7";
    assert!(matches!(
        confirmed.apply(untouched),
        std::borrow::Cow::Borrowed(_)
    ));

    // A literal is replaced only where it does not continue a token on either side.
    let tienda = rules(vec![literal("tienda1")]);
    assert_eq!(
        tienda.apply("/tienda1/a /tienda10/b xtienda1 tienda1.jsp tienda1"),
        format!("/{p}/a /tienda10/b xtienda1 tienda1.jsp {p}")
    );
    // An edited rule as a pattern, and one added by the analyst with its own
    // placeholder; an empty placeholder deletes.
    let edited = rules(vec![
        RedactionRule {
            kind: RedactionKind::Pattern,
            fragment: r"/tienda1/[a-z]+/[a-z]+\.jsp".into(),
            placeholder: "<path>".into(),
        },
        RedactionRule {
            kind: RedactionKind::Literal,
            fragment: "http://".into(),
            placeholder: String::new(),
        },
    ]);
    assert_eq!(
        edited.apply("GET http://localhost:8080/tienda1/publico/buscar.jsp?q=$1"),
        "GET localhost:8080<path>?q=$1"
    );
    // Rules apply in their order: the second sees what the first left.
    let ordered = rules(vec![literal(HOST), literal("localhost")]);
    assert_eq!(
        ordered.apply("localhost:8080 localhost"),
        format!("{p} {p}")
    );
    // A pattern that does not compile, an empty fragment or too many rules: refused as
    // the analyst's input.
    for bad in [
        vec![RedactionRule {
            kind: RedactionKind::Pattern,
            fragment: "(".into(),
            placeholder: String::new(),
        }],
        vec![literal("")],
        vec![literal("x"); l2d_core::marks::MAX_REDACTIONS + 1],
    ] {
        let error = RedactionRules::new(bad, &budget).unwrap_err();
        assert!(matches!(error, L2dError::InvalidInput { .. }), "{error:?}");
    }
}

#[test]
fn rules_are_saved_with_the_mark_set_and_loaded_back() {
    let scratch = Scratch::new("saved");
    let paths = scratch.project();
    let (mut set, _, _, budget) = mark_fixture(SQL_INJECTION);
    // Without rules the file is the format of task 1.21.
    let file = set.save(&paths, &budget).unwrap();
    let plain: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    assert_eq!(plain["format"], 1);
    assert!(plain.get("redactions").is_none());

    let confirmed = rules(vec![
        literal(ANADIR),
        literal(HOST),
        RedactionRule {
            kind: RedactionKind::Pattern,
            fragment: r"pagina=\d+".into(),
            placeholder: "pagina=N".into(),
        },
    ]);
    confirmed.save_with(&mut set, &paths, &budget).unwrap();
    let saved: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    assert_eq!(saved["format"], 2);
    assert_eq!(saved["redactions"].as_array().unwrap().len(), 3);
    assert_eq!(saved["redactions"][0]["kind"], "literal");
    assert_eq!(saved["redactions"][0]["fragment"], ANADIR);
    assert_eq!(saved["redactions"][2]["kind"], "pattern");

    let loaded = MarkSet::load(&paths, "attacks", &budget).unwrap();
    assert!(loaded.try_eq(&set).unwrap());
    let again = RedactionRules::of_mark_set(&loaded, &budget).unwrap();
    assert_eq!(again.rules(), confirmed.rules());
    assert_eq!(again.content_sha256(), confirmed.content_sha256());

    // Other rules for the same marks replace them; the marks stay.
    let fewer = rules(vec![literal(HOST)]);
    fewer.save_with(&mut set, &paths, &budget).unwrap();
    let loaded = MarkSet::load(&paths, "attacks", &budget).unwrap();
    assert_eq!(loaded.redactions(), fewer.rules());
    assert_eq!(loaded.positions(), set.positions());

    // A file that says format 2 without rules, or format 1 with rules, is refused.
    let text = std::fs::read_to_string(&file).unwrap();
    std::fs::write(&file, text.replacen("\"format\": 2", "\"format\": 1", 1)).unwrap();
    let error = MarkSet::load(&paths, "attacks", &budget).unwrap_err();
    assert!(matches!(error, L2dError::Refused { .. }), "{error:?}");
}

#[test]
fn the_rules_hash_names_their_kind_fragment_placeholder_and_order() {
    let a = rules(vec![literal(ANADIR), literal(HOST)]);
    assert_eq!(a.content_sha256().len(), 64);
    assert_eq!(
        a.content_sha256(),
        rules(vec![literal(ANADIR), literal(HOST)]).content_sha256()
    );
    let mut differ = vec![
        rules(vec![literal(HOST), literal(ANADIR)]).content_sha256(),
        rules(vec![literal(ANADIR)]).content_sha256(),
        RedactionRules::none().content_sha256(),
        rules(vec![
            literal(ANADIR),
            RedactionRule {
                placeholder: "x".into(),
                ..literal(HOST)
            },
        ])
        .content_sha256(),
        rules(vec![
            literal(ANADIR),
            RedactionRule {
                kind: RedactionKind::Pattern,
                ..literal(HOST)
            },
        ])
        .content_sha256(),
    ];
    differ.push(a.content_sha256());
    let count = differ.len();
    differ.sort();
    differ.dedup();
    assert_eq!(differ.len(), count);
}

#[test]
fn rules_apply_the_same_at_fitting_and_at_scoring() {
    let scratch = Scratch::new("fit-score");
    let paths = scratch.project();
    let (mut set, logs, summary, mut budget) = mark_fixture(SQL_INJECTION);
    let proposals = propose_file(
        &set,
        &logs,
        &summary,
        &mut budget,
        &RedactionSettings::default(),
    );
    // Every proposal confirmed: what a fit sees.
    let at_fit = RedactionRules::confirmed(proposals.proposals.iter(), &budget).unwrap();
    assert!(at_fit.rules().len() >= 3);
    at_fit.save_with(&mut set, &paths, &budget).unwrap();
    // What scoring sees: the rules as saved with the mark set.
    let at_score =
        RedactionRules::of_mark_set(&MarkSet::load(&paths, "attacks", &budget).unwrap(), &budget)
            .unwrap();
    assert_eq!(at_score.content_sha256(), at_fit.content_sha256());

    let settings = BaselineSettings {
        buckets: 4096,
        ..BaselineSettings::default()
    };
    let hasher = CharHasher::new(settings.hashing()).unwrap();
    // Fitted with the rules (task 1.23): the frame keeps the texts as read, and every
    // text is redacted before it is hashed.
    let scorer = BaselineScorer::fit_redacted_with(
        &logs,
        std::slice::from_ref(&summary),
        &settings,
        &at_fit,
        &budget,
    )
    .unwrap();
    assert_eq!(scorer.rules(), &at_score);
    let scores = scorer.score(&logs).unwrap();
    let fitted_ratios = scores.column("ratio").unwrap().f32().unwrap();
    let mut changed = 0;
    for (record, fitted) in logs.records().zip(fitted_ratios.into_no_null_iter()) {
        let text = &record.text;
        let scored = at_score.apply(text);
        assert_eq!(
            hasher.row_redacted(text, &at_score),
            hasher.row_redacted(text, &at_fit)
        );
        assert_eq!(hasher.row_redacted(text, &at_score), hasher.row(&scored));
        // The scorer applies its rules first: the text as read and its redacted form
        // score alike, and as the scores frame does.
        assert_eq!(scorer.ratio(text).to_bits(), fitted.to_bits());
        assert_eq!(scorer.ratio(&scored).to_bits(), fitted.to_bits());
        // The fit took the labelled logs, by their texts as read.
        if record.label != Label::Unknown {
            assert_eq!(scorer.was_fitted_on_text(text), Some(true));
        }
        if scored != *text {
            changed += 1;
        }
    }
    // Every fixture log names the host, so every one was redacted.
    assert_eq!(changed, logs.len());
}

#[test]
fn confirmed_rules_change_the_features_as_stated() {
    let hasher = CharHasher::default();
    let confirmed = rules(vec![
        literal("/tienda1/publico/anadir.jsp"),
        literal("/tienda1/publico/buscar.jsp"),
        literal(HOST),
    ]);
    let anadir = "GET http://localhost:8080/tienda1/publico/anadir.jsp?id=1+UNION+SELECT+1";
    let buscar = "GET http://localhost:8080/tienda1/publico/buscar.jsp?id=1+UNION+SELECT+1";
    // Unredacted, the endpoint tells the two apart; redacted, the features are the
    // same: what is left is the method, the placeholders and the payload.
    assert_ne!(hasher.row(anadir), hasher.row(buscar));
    assert_eq!(
        hasher.row_redacted(anadir, &confirmed),
        hasher.row_redacted(buscar, &confirmed)
    );
    let p = DEFAULT_PLACEHOLDER;
    let stated = format!("GET http://{p}{p}?id=1+UNION+SELECT+1");
    assert_eq!(hasher.row_redacted(anadir, &confirmed), hasher.row(&stated));
    assert_ne!(hasher.row_redacted(anadir, &confirmed), hasher.row(anadir));
    // No rules: the plain row.
    assert_eq!(
        hasher.row_redacted(anadir, &RedactionRules::none()),
        hasher.row(anadir)
    );
}

#[test]
fn the_routing_option_gives_the_same_features_as_its_rule() {
    let routing = RedactionRules::routing(&budget()).unwrap();
    assert_eq!(routing.rules().len(), 1);
    assert_eq!(routing.rules()[0].kind, RedactionKind::Pattern);
    assert_eq!(routing.rules()[0].placeholder, "");
    let mut samples = texts(&read_fixture().0);
    samples.extend(
        [
            "",
            "?",
            "\n",
            "GET",
            "GET http://localhost:8080/a.jsp",
            "GET http://localhost:8080/a.jsp?",
            "?x=1",
            "POST http://localhost:8080/a.jsp\nid=1&b=2",
            "POST http://localhost:8080/a.jsp\nid=1?b=2\nc",
            "GET /ñandú?q=ü",
            "GET /a?b\n?c",
        ]
        .map(String::from),
    );
    for buckets in [64, 65_536] {
        for ngram_max in [1, 3, 5] {
            let keep = CharHasher::new(HashingSettings {
                buckets,
                ngram_max,
                routing: RoutingMode::Keep,
            })
            .unwrap();
            let strip = CharHasher::new(HashingSettings {
                buckets,
                ngram_max,
                routing: RoutingMode::Strip,
            })
            .unwrap();
            for text in &samples {
                assert_eq!(
                    keep.row_redacted(text, &routing),
                    strip.row(text),
                    "{text:?} at {buckets} buckets, n-grams to {ngram_max}"
                );
            }
        }
    }
}
