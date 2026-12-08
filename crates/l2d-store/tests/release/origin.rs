//! The origin of vectors is always stated (remediation of 2026-11-14): an origin
//! without a release says so in so many words, and stored vectors are handed out only
//! for a stated origin.

use super::*;

// ---------------------------------------------------------------------------------------
// Remediation of 2026-11-14: the origin is always stated, three flags per log, a fill
// is one transaction
// ---------------------------------------------------------------------------------------

#[test]
fn an_origin_without_a_release_is_said_in_so_many_words() {
    let id = identity();
    let origin = VectorOrigin::without_release(&id);
    assert_eq!(origin.identity, &id);
    assert_eq!(origin.runtime_release, None);
    assert_eq!(
        VectorOrigin::made_under(&id, RELEASE).runtime_release,
        Some(RELEASE)
    );
}

#[test]
fn stored_vectors_are_handed_out_only_for_a_stated_origin() {
    let scratch = Scratch::new("export");
    let id = identity();
    let mut store = Store::create(&scratch.paths(), "s", released(&id, RELEASE)).unwrap();
    store.add(&rows(0, 5), released(&id, RELEASE)).unwrap();

    let frame = store
        .vectors(released(&id, RELEASE), &Filter::default())
        .unwrap();
    assert_eq!(frame.height(), 5);

    // Whoever compares outside the store says what it compares with, and is refused as
    // a search by vector is.
    let error = store
        .vectors(released(&id, OTHER_RELEASE), &Filter::default())
        .expect_err("to be compared with vectors of another release");
    assert_eq!(
        mismatch(error),
        (Some(RELEASE.to_string()), Some(OTHER_RELEASE.to_string()))
    );
    let error = store
        .vectors(VectorOrigin::without_release(&id), &Filter::default())
        .expect_err("to be compared with vectors of no known release");
    assert_eq!(mismatch(error), (Some(RELEASE.to_string()), None));
    let other = EncoderIdentity {
        dimension: DIM + 1,
        ..identity()
    };
    let error = store
        .vectors(released(&other, RELEASE), &Filter::default())
        .expect_err("to be compared with vectors of another encoder");
    assert!(
        matches!(error, StoreError::IdentityMismatch { .. }),
        "{error}"
    );
}
