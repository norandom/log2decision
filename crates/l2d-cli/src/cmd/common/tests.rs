//! Check memory shares, model
//! names and error rates.

use super::*;

const GIB: u64 = 1024 * 1024 * 1024;

#[test]
fn a_reserve_that_leaves_no_more_than_the_tool_needs_is_rejected() {
    // The default quarter of 8 GiB leaves 6 GiB.
    assert!(check_reserve(8 * GIB, 2 * GIB, 0.25, false).is_ok());
    // One byte above what the tool needs is enough; exactly that is not.
    let free = 4 * GIB;
    assert!(check_reserve(free, free - PROCESS_BASELINE_BYTES - 1, 0.99, true).is_ok());
    let error = check_reserve(free, free - PROCESS_BASELINE_BYTES, 0.99, true).unwrap_err();
    match &error {
        L2dError::InvalidInput { detail } => {
            assert!(detail.contains("--reserve-share"), "{detail}");
            assert!(detail.contains("leaves 32.0 MiB"), "{detail}");
        }
        other => panic!("{other:?}"),
    }
    // With the default share it is the host that is short, not the option.
    let error = check_reserve(40 << 20, 10 << 20, 0.25, false).unwrap_err();
    assert!(matches!(error, L2dError::Refused { .. }), "{error:?}");
}

#[test]
fn shares_that_add_up_to_more_than_one_are_rejected_with_the_reason() {
    for (limit, reserve) in [
        (0.5, 0.25),
        (0.75, 0.25),
        (0.5, 0.5),
        (0.9, 0.1),
        (0.001, 0.999),
    ] {
        assert!(check_shares(limit, reserve).is_ok(), "{limit} + {reserve}");
    }
    for (limit, reserve) in [(0.9, 0.9), (0.8, 0.25), (0.5, 0.6), (0.76, 0.25)] {
        let error = check_shares(limit, reserve).unwrap_err();
        assert_eq!(error.exit_code(), 2, "{limit} + {reserve}");
        let text = error.to_string();
        assert!(text.contains("--memory-share") && text.contains("--reserve-share"));
        assert!(
            text.contains("more than 1") && text.contains("before"),
            "{text}"
        );
    }
    let text = check_shares(0.8, 0.6).unwrap_err().to_string();
    assert!(text.contains("`--reserve-share` of at most 0.2"), "{text}");
    assert!(text.contains("`--memory-share` of at most 0.4"), "{text}");
}

#[test]
fn one_typed_share_lowers_the_default_of_the_other_to_what_is_left_of_one() {
    let context = |limit: Option<f32>, reserve: Option<f32>, bytes: Option<u64>| Context {
        json: false,
        project: PathBuf::from("."),
        memory: MemorySettings {
            memory_limit_bytes: bytes,
            max_batch_rows: None,
            free_share: limit.unwrap_or(0.5),
            reserve_share: reserve.unwrap_or(0.25),
        },
        memory_share_given: limit.is_some(),
        reserve_share_given: reserve.is_some(),
    };
    let shares = |limit, reserve, bytes| context(limit, reserve, bytes).shares();
    let plain = |limit, reserve| Shares {
        limit,
        reserve,
        limit_adjusted: false,
        reserve_adjusted: false,
    };
    assert_eq!(shares(None, None, None).unwrap(), plain(0.5, 0.25));
    assert_eq!(shares(Some(0.75), None, None).unwrap(), plain(0.75, 0.25));
    assert_eq!(shares(Some(0.5), Some(0.5), None).unwrap(), plain(0.5, 0.5));
    assert_eq!(
        shares(Some(0.8), None, None).unwrap(),
        Shares {
            reserve: 0.2,
            reserve_adjusted: true,
            ..plain(0.8, 0.25)
        }
    );
    assert_eq!(
        shares(None, Some(0.6), None).unwrap(),
        Shares {
            limit: 0.4,
            limit_adjusted: true,
            ..plain(0.5, 0.6)
        }
    );
    // Never nothing, whatever is typed.
    assert!(shares(None, Some(0.999_999_9), None).unwrap().limit > 0.0);
    // Both typed: an error. A limit in bytes: no share to adjust.
    assert_eq!(
        shares(Some(0.8), Some(0.6), None).unwrap_err().exit_code(),
        2
    );
    assert_eq!(
        shares(None, Some(0.9), Some(1 << 30)).unwrap(),
        plain(0.5, 0.9)
    );
}

#[test]
fn a_model_directory_gives_back_its_name() {
    assert_eq!(
        model_name(Path::new("models/baselines/base-0123456789ab")),
        "base"
    );
    assert_eq!(model_name(Path::new("a-b.c_d-0123456789AB")), "a-b.c_d");
    assert_eq!(model_name(Path::new("short")), "short");
    assert_eq!(
        model_name(Path::new("base-0123456789xy")),
        "base-0123456789xy"
    );
    assert!(is_revision_of("base-0123456789ab", "base"));
    assert!(!is_revision_of("base-two-0123456789ab", "base"));
    assert!(!is_revision_of("base-0123456789a", "base"));
}

#[test]
fn names_that_could_leave_the_model_directory_are_not_names() {
    for name in ["a", "A-b_c.1", &"x".repeat(64)] {
        assert!(check_name("--name", name).is_ok(), "{name}");
    }
    for name in [
        "",
        ".a",
        "a/b",
        "a\\b",
        "..",
        "a b",
        "C:x",
        &"x".repeat(65),
        "\u{e9}",
    ] {
        let error = check_name("--name", name).unwrap_err();
        assert!(error.to_string().contains("--name"), "{error}");
    }
}

#[test]
fn an_error_rate_lies_strictly_between_zero_and_one() {
    assert_eq!(error_rate("0.05"), Ok(0.05));
    for text in ["0", "1", "-0.1", "1.5", "NaN", "inf", "five", ""] {
        assert!(error_rate(text).is_err(), "{text}");
    }
}
