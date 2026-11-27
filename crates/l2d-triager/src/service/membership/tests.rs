use super::*;

const ALL: [State; 3] = [State::Out, State::In, State::Unknown];

#[test]
fn states_keep_two_bits_a_row_in_memory_and_on_disk() {
    let root = tempfile::tempdir().unwrap();
    let dir = SetDir::create(root.path().join("set-1")).unwrap();
    let rows = BLOCK_ROWS + 11;
    let mut on_disk = States::on_disk(&dir, rows).unwrap();
    // A file starts with every row out; the first block is written as unknown.
    on_disk
        .write_block(0, &[0b1010_1010; States::BLOCK_BYTES], BLOCK_ROWS as usize)
        .unwrap();
    on_disk
        .write_block(BLOCK_ROWS, &[0b1010_1010; 3], 11)
        .unwrap();
    for mut states in [States::in_memory(rows, State::Unknown), on_disk] {
        assert_eq!(states.rows(), rows);
        assert!((0..11).all(|row| states.get(row).unwrap() == State::Unknown));
        states.set(0, State::In as u8).unwrap();
        states.set(5, State::Out as u8).unwrap();
        states.set(rows - 1, State::In as u8).unwrap();
        states.set(rows - 1, ABSTAINED).unwrap();
        assert_eq!(states.get(0).unwrap(), State::In);
        assert_eq!(states.get(5).unwrap(), State::Out);
        assert_eq!(states.code(rows - 1).unwrap(), ABSTAINED);
        assert_eq!(states.get(rows - 1).unwrap(), State::Unknown);
        assert!(states.get(rows + 5).is_err());
        let mut block = [0u8; States::BLOCK_BYTES];
        assert_eq!(
            states.read_block(0, &mut block).unwrap(),
            BLOCK_ROWS as usize
        );
        assert_eq!(code_in(&block, 0), 1);
        assert_eq!(code_in(&block, 5), 0);
        assert_eq!(code_in(&block, 6), 2);
        assert_eq!(states.read_block(BLOCK_ROWS, &mut block).unwrap(), 11);
        assert_eq!(code_in(&block, 10), ABSTAINED);
        put_code(&mut block, 9, 1);
        states.write_block(BLOCK_ROWS, &block, 11).unwrap();
        assert_eq!(states.get(BLOCK_ROWS + 9).unwrap(), State::In);
        let bytes = States::bytes_for(rows);
        assert_eq!(states.held_bytes() + states.disk_bytes(), bytes);
        assert_eq!(states.is_on_disk(), states.held_bytes() == 0);
    }
    assert_eq!(States::in_memory(0, State::Out).held_bytes(), 1);
}

#[test]
fn the_operators_are_three_valued() {
    use State::{In, Out, Unknown};
    // Union is in when either is in; intersection is out when either is out.
    assert_eq!(In.or(Unknown), In);
    assert_eq!(Out.or(Unknown), Unknown);
    assert_eq!(Out.and(Unknown), Out);
    assert_eq!(In.and(Unknown), Unknown);
    for a in ALL {
        for b in ALL {
            assert_eq!(a.or(b), b.or(a));
            assert_eq!(a.and(b), b.and(a));
            // De Morgan holds with unknowns preserved.
            assert_eq!(a.or(b).not(), a.not().and(b.not()));
        }
        assert_eq!(a.not().not(), a);
    }
    // `in - not_evaluated` stays unknown; `out - anything` is out.
    let names = ["a", "b"];
    let difference = Expr::parse(&json!({"difference": ["a", "b"]}), &names).unwrap();
    let of = |a: State, b: State| difference.eval(&|index| [a, b][index]);
    assert_eq!(of(In, Unknown), Unknown);
    assert_eq!(of(In, Out), In);
    assert_eq!(of(In, In), Out);
    assert_eq!(of(Out, Unknown), Out);
    assert_eq!(of(Unknown, In), Out);
    assert_eq!(of(Unknown, Out), Unknown);
    // The complement keeps what was not evaluated apart from what is out.
    let complement = Expr::parse(&json!({"complement": [{"union": ["a", "b"]}]}), &names).unwrap();
    let none = |a: State, b: State| complement.eval(&|index| [a, b][index]);
    assert_eq!(none(Out, Out), In);
    assert_eq!(none(In, Unknown), Out);
    assert_eq!(none(Out, Unknown), Unknown);
}

#[test]
fn expressions_are_read_strictly_and_described_canonically() {
    let names = ["a", "b", "c"];
    let expr = Expr::parse(
        &json!({"intersection": [{"difference": ["a", "b"]}, {"union": ["b", "c", "a"]}]}),
        &names,
    )
    .unwrap();
    assert_eq!(
        expr.describe(&|index| json!(format!("set-{index}"))),
        json!({"intersection": [{"difference": ["set-0", "set-1"]},
                                {"union": ["set-1", "set-2", "set-0"]}]})
    );
    for (bad, needle) in [
        (json!("d"), "`d`"),
        (json!({"union": ["a"]}), "two or more"),
        (json!({"difference": ["a", "b", "c"]}), "exactly two"),
        (json!({"xor": ["a", "b"]}), "xor"),
        (json!({"complement": ["a", "b"]}), "exactly one"),
        (
            json!({"union": ["a", "b"], "difference": ["a", "b"]}),
            "set name",
        ),
        (json!(["a"]), "set name"),
        (json!({"union": "a"}), "list"),
    ] {
        let fault = Expr::parse(&bad, &names).unwrap_err();
        assert_eq!(fault.code, "invalid_arguments");
        assert!(fault.message.contains(needle), "{bad}: {}", fault.message);
    }
    let mut deep = json!("a");
    for _ in 0..10 {
        deep = json!({"union": [deep, "b"]});
    }
    assert!(Expr::parse(&deep, &names).is_err());
    for bad in [
        json!({"state": {"set": "a"}}),
        json!({"state": {"set": "a", "is": "unknown"}}),
        json!({"state": {"set": "z", "is": "in"}}),
        json!({"state": {"set": "a", "is": "in", "or": 1}}),
        json!({"state": ["a", "in"]}),
    ] {
        assert_eq!(
            Expr::parse(&bad, &names).unwrap_err().code,
            "invalid_arguments",
            "{bad}"
        );
    }
}

/// The `state` selector reads the persisted state: it is known for every original,
/// so it selects what a producer did not evaluate (abstentions included) and never
/// leaves an unknown of its own.
#[test]
fn the_state_selector_tests_the_persisted_state() {
    use State::{In, Out, Unknown};
    let names = ["d", "c"];
    let unfamiliar = Expr::parse(
        &json!({"intersection": ["d", {"state": {"set": "c", "is": "not_evaluated"}}]}),
        &names,
    )
    .unwrap();
    let of = |d: State, c: State| unfamiliar.eval(&|index| [d, c][index]);
    assert_eq!(of(In, Unknown), In);
    assert_eq!(of(In, In), Out);
    assert_eq!(of(In, Out), Out);
    assert_eq!(of(Out, Unknown), Out);
    assert_eq!(of(Unknown, Unknown), Unknown);
    for is in ["in", "out", "not_evaluated"] {
        let selector = Expr::parse(&json!({"state": {"set": "c", "is": is}}), &names).unwrap();
        let picked: Vec<State> = ALL
            .iter()
            .filter(|state| selector.eval(&|_| **state) == In)
            .copied()
            .collect();
        assert_eq!(picked.len(), 1, "{is}");
        assert_eq!(picked[0].name(), is);
        assert!(
            ALL.iter()
                .all(|state| selector.eval(&|_| *state) != Unknown)
        );
    }
    assert_eq!(
        unfamiliar.describe(&|index| json!(["set-d", "set-c"][index])),
        json!({"intersection": ["set-d", {"state": {"set": "set-c", "is": "not_evaluated"}}]})
    );
}

#[test]
fn a_tally_reconciles_to_its_parent() {
    let mut tally = Tally::default();
    tally.add(State::In, 3);
    tally.add(State::In, 1);
    tally.add(State::Out, 5);
    tally.add(State::Unknown, 2);
    assert_eq!(tally.parent(), (4, 11));
    assert_eq!(
        tally.counts(),
        json!({"unit": "distinct_originals", "parent": 4, "in": 2, "out": 1,
               "unknown": 1, "retained_share": 0.5})
    );
    assert_eq!(tally.occurrence_counts()["in"], 4);
    tally.add_code(ABSTAINED, 7);
    assert_eq!(tally.of(State::Unknown), (2, 9));
    assert_eq!(tally.abstained, (1, 7));
    assert_eq!(Tally::default().counts()["retained_share"], Value::Null);
}
