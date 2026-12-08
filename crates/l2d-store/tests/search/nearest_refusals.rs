//! What nearest refuses (section Nearest, whose banner is in `nearest`): a vector of
//! another encoder identity, naming both (5.6), and a query that cannot be one.

use super::*;

/// Requirement 5.6: a vector of another encoder identity is not compared with the
/// store's vectors, and both identities are named.
#[test]
fn nearest_refuses_a_vector_of_another_identity_naming_both() {
    let scratch = Scratch::new("identity");
    let store = store_of(&scratch, &synthetic_logs(10), FILE);
    let query = unit_vector("q");
    let others = [
        EncoderIdentity {
            revision: OTHER_REVISION.to_string(),
            ..identity()
        },
        EncoderIdentity {
            name: "other".to_string(),
            ..identity()
        },
        EncoderIdentity {
            dimension: 4,
            ..identity()
        },
    ];
    for given in others {
        let length = usize::from(given.dimension);
        let error = store
            .nearest(
                &query[..length],
                VectorOrigin::without_release(&given),
                3,
                &Filter::default(),
            )
            .expect_err("another identity");
        assert_eq!(
            error,
            StoreError::IdentityMismatch {
                store: identity(),
                given: given.clone()
            }
        );
        let message = error.to_string();
        for part in [
            REVISION,
            given.revision.as_str(),
            "bytecnn",
            given.name.as_str(),
            &format!("dimension {}", given.dimension),
            "dimension 8",
        ] {
            assert!(message.contains(part), "{message} lacks {part}");
        }
        assert!(matches!(L2dError::from(error), L2dError::Refused { .. }));
    }
}

/// Queries that cannot be ones are named; nothing to find is an empty result.
#[test]
fn nearest_names_a_query_that_cannot_be_one() {
    let scratch = Scratch::new("invalid");
    let store = store_of(&scratch, &synthetic_logs(10), FILE);
    let query = unit_vector("q");

    let detail = invalid_query(
        store
            .nearest(
                &query[..7],
                VectorOrigin::without_release(&identity()),
                3,
                &Filter::default(),
            )
            .unwrap_err(),
    );
    assert!(detail.contains('7') && detail.contains('8'), "{detail}");
    let mut spoiled = [query.clone(), query.clone()].concat();
    spoiled[11] = f32::NAN;
    let detail = invalid_query(
        store
            .nearest(
                &spoiled,
                VectorOrigin::without_release(&identity()),
                3,
                &Filter::default(),
            )
            .unwrap_err(),
    );
    assert!(
        detail.contains("query 2") && detail.contains("value 4"),
        "{detail}"
    );
    let detail = invalid_query(
        store
            .nearest(
                &query,
                VectorOrigin::without_release(&identity()),
                3,
                &contains(&[""]),
            )
            .unwrap_err(),
    );
    assert!(detail.contains("empty"), "{detail}");
    assert!(matches!(
        L2dError::from(StoreError::InvalidQuery { detail }),
        L2dError::InvalidInput { .. }
    ));

    for (queries, k) in [(&query[..], 0usize), (&[][..], 3)] {
        let found = store
            .nearest(
                queries,
                VectorOrigin::without_release(&identity()),
                k,
                &Filter::default(),
            )
            .unwrap();
        assert_eq!(found.hits.height(), 0);
        assert_eq!(**found.hits.schema(), hits_schema());
    }
    let nothing = store
        .nearest(
            &query,
            VectorOrigin::without_release(&identity()),
            3,
            &contains(&["no log holds this"]),
        )
        .unwrap();
    assert_eq!((nothing.hits.height(), nothing.candidates), (0, 0));

    let empty = Store::create(
        &scratch.paths(),
        "empty",
        VectorOrigin::without_release(&identity()),
    )
    .unwrap();
    let found = empty
        .nearest(
            &query,
            VectorOrigin::without_release(&identity()),
            3,
            &Filter::default(),
        )
        .unwrap();
    assert_eq!((found.hits.height(), found.candidates), (0, 0));
    assert_eq!(
        empty.text_search(&Filter::default(), 5).unwrap().height(),
        0
    );
    assert_eq!(
        empty
            .vectors(
                VectorOrigin::without_release(&identity()),
                &Filter::default()
            )
            .unwrap()
            .height(),
        0
    );
}
