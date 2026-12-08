//! The text index (section Text search, whose banner is in `text`): it is given short
//! pieces of the phrases, and ignoring case means the same with and without it, which
//! never narrows what ignoring case accepts.

use super::*;

/// The text index is given short pieces of the phrases: the first, the last and the
/// middle characters of a phrase, at most four pieces in one search, every phrase its
/// first piece before any its second; a phrase without a piece is scanned.
#[test]
fn the_text_index_is_given_short_pieces_of_the_phrases() {
    let scratch = Scratch::new("pieces");
    let store = store_of(&scratch, &plain(&["GET /a?x=1"]), FILE);
    let pieces = |filter: &Filter| {
        let explained = store.explain(filter).unwrap();
        assert_eq!(explained.text_index, !explained.index_pieces.is_empty());
        (explained.index_pieces, explained.scanned_phrases)
    };
    let none: [&str; 0] = [];
    assert_eq!(pieces(&contains(&["ab"])), (vec![], vec!["ab".to_string()]));
    assert_eq!(pieces(&contains(&["abc"])).0, ["abc"]);
    assert_eq!(pieces(&contains(&["abcd"])).0, ["abcd"]);
    assert_eq!(pieces(&contains(&["abcde"])).0, ["abcd", "bcde"]);
    assert_eq!(
        pieces(&contains(&["0123456789abcdefghij"])).0,
        ["0123", "ghij", "89ab"]
    );
    // Several phrases: first pieces first, four in all.
    assert_eq!(
        pieces(&contains(&["0123456789", "abcdefghij", "xy", "KLMNOPQRST"])),
        (
            vec![
                "0123".to_string(),
                "abcd".to_string(),
                "KLMN".to_string(),
                "6789".to_string()
            ],
            vec!["xy".to_string()]
        )
    );
    assert_eq!(
        pieces(&contains(&["aaaa1", "bbbb2", "cccc3", "dddd4", "eeee5"])),
        (
            vec![
                "aaaa".to_string(),
                "bbbb".to_string(),
                "cccc".to_string(),
                "dddd".to_string()
            ],
            vec!["eeee5".to_string()]
        )
    );
    // The exact text gives pieces as well, after the phrases.
    let filter = Filter {
        equals: Some("GET /a?x=1".to_string()),
        ..contains(&["x=1"])
    };
    assert_eq!(pieces(&filter).0, ["x=1", "GET ", "?x=1", " /a?"]);
    // Ignoring case, a piece is taken only from characters the index folds as the
    // comparison does (characters without case, basic Latin, Greek and Cyrillic);`n    // case-exactly from any.
    let cherokee = "\u{13A0}\u{13A1}\u{13A2}\u{13A3}\u{13A4}";
    assert_eq!(
        pieces(&contains(&[cherokee])),
        (vec![], vec![cherokee.to_string()])
    );
    let mixed = format!("{cherokee}path=x{cherokee}");
    assert_eq!(pieces(&contains(&[&mixed])).0, ["path", "th=x", "ath="]);
    let exact = Filter {
        case_exact: true,
        ..contains(&[cherokee])
    };
    assert_eq!(
        pieces(&exact).0,
        [
            "\u{13A0}\u{13A1}\u{13A2}\u{13A3}",
            "\u{13A1}\u{13A2}\u{13A3}\u{13A4}"
        ]
    );
    assert_eq!(pieces(&contains(&["äöüß"])).0, ["äöüß"]);
    // No piece is given twice, within a phrase or across phrases, whatever its case:
    // the phrase offers its next piece.
    assert_eq!(pieces(&contains(&["abcabcabc"])).0, ["abca", "cabc"]);
    assert_eq!(pieces(&contains(&["aaaaaaaaaaaaaaaa"])).0, ["aaaa"]);
    assert_eq!(
        pieces(&contains(&["abcaX", "abcaY"])),
        (
            vec!["abca".to_string(), "bcaY".to_string(), "bcaX".to_string()],
            vec![]
        )
    );
    assert_eq!(
        pieces(&contains(&["ABCD", "abcd"])),
        (vec!["ABCD".to_string()], vec![])
    );
    assert_eq!(
        pieces(&contains(&[
            "aaaa1", "aaaa2", "aaaa3", "aaaa4", "aaaa5", "aaaa6"
        ]))
        .0,
        ["aaaa", "aaa2", "aaa3", "aaa4"]
    );
    assert_eq!(pieces(&Filter::default()).0, none);
}

/// The lower-case form of the definition of "ignoring case", written out again here:
/// the Unicode lower-case mapping when it is one character, else the character.
fn lower(character: char) -> char {
    let mut mapped = character.to_lowercase();
    match (mapped.next(), mapped.next()) {
        (Some(one), None) => one,
        _ => character,
    }
}

fn lowered(text: &str) -> String {
    text.chars().map(lower).collect()
}

/// "Ignoring case" is one definition, whether the text index narrowed the logs (a
/// phrase of three or more characters) or every log was read (a shorter phrase): the
/// cases in which the index's own folding differs from it, in both directions.
#[test]
fn ignoring_case_means_the_same_with_and_without_the_text_index() {
    let scratch = Scratch::new("folding");
    let stored = [
        "σσσ sigma",
        "σσς final sigma",
        "ΣΣΣ capital sigma",
        "\u{13A0}\u{13A0}\u{13A0} cherokee capital",
        "\u{AB70}\u{AB70}\u{AB70} cherokee small",
        "İİİ dotted capital i",
        "i\u{307}i\u{307}i\u{307} i with a dot above",
        "iii plain i",
        "III plain capital i",
        "ßßß sharp s",
        "ẞẞẞ capital sharp s",
        "SSSSSS double s",
        "ſſſ long s",
        "sss s",
        "\u{212A}\u{212A}\u{212A} kelvin",
        "kkk k",
        "KKK capital k",
        "\u{212B}\u{212B}\u{212B} angstrom",
        "ååå a with ring",
        "ÅÅÅ capital a with ring",
        "ǅǅǅ dz titlecase",
        "ǆǆǆ dz small",
        "ǄǄǄ dz capital",
        "\u{10400}\u{10400}\u{10400} deseret capital",
        "\u{10428}\u{10428}\u{10428} deseret small",
        "ÄÄÄ a umlaut capital",
        "äää a umlaut",
        "x\u{FFFE}y end",
        "x\u{FFFF}y end",
        "x\u{FFFD}y end",
        "ééé e acute",
        "e\u{301}e\u{301}e\u{301} e with a combining acute",
        "ЖЖЖ cyrillic",
        "жжж cyrillic small",
    ];
    let logs = plain(&stored);
    let store = store_of(&scratch, &logs, FILE);

    // Every run of one to four characters of every stored text, as it is and with
    // each character in upper case where that is one character.
    let mut phrases: Vec<String> = Vec::new();
    for text in stored {
        let characters: Vec<char> = text.chars().collect();
        for length in 1..=4 {
            for window in characters.windows(length) {
                let phrase: String = window.iter().collect();
                let upper: String = window
                    .iter()
                    .map(|character| {
                        let mut mapped = character.to_uppercase();
                        match (mapped.next(), mapped.next()) {
                            (Some(one), None) => one,
                            _ => *character,
                        }
                    })
                    .collect();
                phrases.push(upper);
                phrases.push(phrase);
            }
        }
    }
    phrases.sort();
    phrases.dedup();
    assert!(phrases.len() > 400);
    let mut through_index = 0;
    for phrase in &phrases {
        let wanted = lowered(phrase);
        let expected = scan(&logs, |text| lowered(text).contains(&wanted));
        assert_eq!(
            found(&store, &contains(&[phrase])),
            expected,
            "phrase {phrase:?}"
        );
        through_index += usize::from(store.explain(&contains(&[phrase])).unwrap().text_index);
        // Case-exactly the index may be given any characters.
        let exact = Filter {
            case_exact: true,
            ..contains(&[phrase])
        };
        assert_eq!(
            found(&store, &exact),
            scan(&logs, |text| text.contains(phrase.as_str())),
            "phrase {phrase:?}, case-exact"
        );
    }
    assert!(
        through_index > 100,
        "{through_index} phrases used the index"
    );

    // The cases by name.
    let one = |phrase: &str| found(&store, &contains(&[phrase]));
    // The index folds final sigma to sigma; the definition does not.
    assert_eq!(one("σσς"), ["σσς final sigma"]);
    assert_eq!(one("σσσ"), ["σσσ sigma", "ΣΣΣ capital sigma"]);
    assert_eq!(
        one("σσ"),
        ["σσσ sigma", "σσς final sigma", "ΣΣΣ capital sigma"]
    );
    // The index does not know the Cherokee case pairs; the definition does, at every
    // length of the phrase.
    let cherokee = [
        "\u{13A0}\u{13A0}\u{13A0} cherokee capital",
        "\u{AB70}\u{AB70}\u{AB70} cherokee small",
    ];
    assert_eq!(one("\u{13A0}\u{13A0}"), cherokee);
    assert_eq!(one("\u{13A0}\u{13A0}\u{13A0}"), cherokee);
    assert_eq!(one("\u{AB70}\u{AB70}\u{AB70} "), cherokee);
    // The dotted capital i stays itself.
    assert_eq!(one("İİ"), ["İİİ dotted capital i"]);
    assert_eq!(one("İİİ"), ["İİİ dotted capital i"]);
    assert_eq!(
        one("i\u{307}i"),
        ["i\u{307}i\u{307}i\u{307} i with a dot above"]
    );
    assert_eq!(one("III"), ["iii plain i", "III plain capital i"]);
    // No expansion.
    assert_eq!(one("ßßß"), ["ßßß sharp s", "ẞẞẞ capital sharp s"]);
    assert_eq!(one("SSS"), ["SSSSSS double s", "sss s"]);
    assert_eq!(one("ſſſ"), ["ſſſ long s"]);
    assert_eq!(
        one("KKK"),
        ["\u{212A}\u{212A}\u{212A} kelvin", "kkk k", "KKK capital k"]
    );
    assert_eq!(
        one("ååå"),
        [
            "\u{212B}\u{212B}\u{212B} angstrom",
            "ååå a with ring",
            "ÅÅÅ capital a with ring"
        ]
    );
    assert_eq!(
        one("ǆǆǆ"),
        ["ǅǅǅ dz titlecase", "ǆǆǆ dz small", "ǄǄǄ dz capital"]
    );
    assert_eq!(
        one("\u{10428}\u{10428}\u{10428}"),
        [
            "\u{10400}\u{10400}\u{10400} deseret capital",
            "\u{10428}\u{10428}\u{10428} deseret small"
        ]
    );
    // The index maps U+FFFE and U+FFFF to U+FFFD; the definition keeps them apart.
    assert_eq!(one("x\u{FFFE}y"), ["x\u{FFFE}y end"]);
    assert_eq!(one("x\u{FFFF}y e"), ["x\u{FFFF}y end"]);
    assert_eq!(one("X\u{FFFD}Y"), ["x\u{FFFD}y end"]);
    // No normalisation.
    assert_eq!(one("ééé"), ["ééé e acute"]);
    assert_eq!(l2d_store::fold("ÄbΣİ\u{212A}"), "äbσİk");
}

/// Wherever the text index is given a piece of a phrase that ignores case, it leaves
/// every log that the definition accepts: checked for every character of Unicode that
/// has a case partner. For each such character a log of four of it is stored, and it
/// is searched for by four of each character with the same lower-case form.
#[test]
fn the_text_index_never_narrows_what_ignoring_case_accepts() {
    use std::collections::BTreeMap;
    // The characters by their lower-case form, where two or more share one.
    let mut classes: BTreeMap<char, Vec<char>> = BTreeMap::new();
    for character in (0..=0x10FFFFu32).filter_map(char::from_u32) {
        if character != '\0' {
            classes.entry(lower(character)).or_default().push(character);
        }
    }
    classes.retain(|_, members| members.len() > 1);
    assert!(classes.len() > 1_300, "{} case classes", classes.len());
    let members: Vec<char> = classes.values().flatten().copied().collect();
    let texts: Vec<String> = members
        .iter()
        .map(|character| character.to_string().repeat(4))
        .collect();
    let scratch = Scratch::new("case-classes");
    let logs = plain(&texts.iter().map(String::as_str).collect::<Vec<_>>());
    let store = store_of(&scratch, &logs, FILE);
    assert_eq!(store.len().unwrap(), members.len() as u64);

    let mut through_index = 0usize;
    let mut scanned = 0usize;
    let mut misses = Vec::new();
    for class in classes.values() {
        let expected: Vec<String> = class
            .iter()
            .map(|character| character.to_string().repeat(4))
            .collect();
        for character in class {
            let phrase = character.to_string().repeat(4);
            let filter = contains(&[&phrase]);
            let explained = store.explain(&filter).unwrap();
            // The rule that decides whether the index gets a piece.
            assert_eq!(
                explained.text_index,
                l2d_store::index_folds_alike(*character),
                "U+{:04X}",
                u32::from(*character)
            );
            if !explained.text_index {
                // Without a piece the index has no say; every 50th is searched all
                // the same.
                scanned += 1;
                if !scanned.is_multiple_of(50) {
                    continue;
                }
            } else {
                through_index += 1;
            }
            let mut got = found(&store, &filter);
            got.sort();
            let mut wanted = expected.clone();
            wanted.sort();
            if got != wanted {
                misses.push(format!(
                    "U+{:04X} finds {} of the {} logs of its class",
                    u32::from(*character),
                    got.len(),
                    wanted.len()
                ));
            }
        }
    }
    println!(
        "{} case classes, {} characters: {through_index} searched through the index, \
         {scanned} by a scan",
        classes.len(),
        members.len()
    );
    assert!(misses.is_empty(), "{misses:#?}");
    assert!(through_index > 300 && scanned > 1_000);
}
