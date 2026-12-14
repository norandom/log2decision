//! Routing and payload features in Keep, Strip and Isolate modes.
//! These tests pin indices and show which bytes contribute to each mode.

use super::*;

#[test]
fn pinned_rows_of_the_routing_modes() {
    // Routing `a`, payload `b`; the `?` belongs to neither.
    assert_row(&hasher(RoutingMode::Strip).row("a?b"), &[61_861], &[1.0]);
    let value = 1.0 / 2f64.sqrt();
    assert_row(
        &hasher(RoutingMode::Isolate).row("a?b"),
        &[61_861, 65_536 + 60_556],
        &[value, value],
    );
    // The same byte on both sides stays two features.
    assert_row(
        &hasher(RoutingMode::Isolate).row("a\na"),
        &[60_556, 65_536 + 60_556],
        &[value, value],
    );
    // Keep hashes the delimiter and the n-grams across it too.
    let keep = hasher(RoutingMode::Keep).row("a?b");
    assert_eq!(keep.len(), 6);
    assert!(keep.indices().contains(&60_556) && keep.indices().contains(&61_861));
}

#[test]
fn strip_hashes_the_payload_only() {
    let keep = hasher(RoutingMode::Keep);
    let strip = hasher(RoutingMode::Strip);
    for text in [GET_TEXT, POST_TEXT] {
        let split = split_routing(text);
        assert!(!split.routing.is_empty() && !split.payload.is_empty());
        let row = strip.row(text);
        assert!(!row.is_empty());
        // Exactly the row of the payload on its own ...
        assert_eq!(row, keep.row(split.payload));
        // ... whatever the routing part is.
        for delimiter in ['?', '\n'] {
            for routing in ["", "DELETE /other/path.jsp", "PUT http://example.org/zzz"] {
                let other = format!("{routing}{delimiter}{}", split.payload);
                assert_eq!(strip.row(&other), row, "{routing:?}");
            }
        }
        assert_ne!(row, keep.row(text));
    }
}

#[test]
fn a_text_without_delimiter_is_routing_only() {
    let strip = hasher(RoutingMode::Strip);
    let isolate = hasher(RoutingMode::Isolate);
    for text in [NO_PAYLOAD_TEXT, FIXTURE_POST_TEXT, "plain log line"] {
        assert!(strip.row(text).is_empty(), "{text}");
        let row = isolate.row(text);
        assert!(!row.is_empty());
        assert!(row.indices().iter().all(|index| *index >= 65_536));
        // The routing half is the plain row moved up by the bucket count.
        let plain = hasher(RoutingMode::Keep).row(text);
        let moved: Vec<u32> = plain.indices().iter().map(|index| index + 65_536).collect();
        assert_eq!(row.indices(), moved);
        assert_eq!(bits(&row), bits(&plain));
    }
}

#[test]
fn isolate_keeps_routing_and_payload_in_disjoint_index_ranges() {
    let keep = hasher(RoutingMode::Keep);
    let strip = hasher(RoutingMode::Strip);
    let isolate = hasher(RoutingMode::Isolate);
    assert_eq!(isolate.dimension(), 131_072);
    assert_eq!(isolate.routing_offset(), Some(65_536));
    assert_eq!(strip.routing_offset(), None);

    for text in [GET_TEXT, POST_TEXT] {
        let split = split_routing(text);
        let row = isolate.row(text);
        let payload: Vec<(u32, f64)> = row.iter().filter(|(index, _)| *index < 65_536).collect();
        let routing: Vec<(u32, f64)> = row.iter().filter(|(index, _)| *index >= 65_536).collect();
        assert!(!payload.is_empty() && !routing.is_empty());

        // Payload half: the indices of the stripped row.
        let stripped = strip.row(text);
        let payload_indices: Vec<u32> = payload.iter().map(|(index, _)| *index).collect();
        assert_eq!(payload_indices, stripped.indices());
        // Routing half: the indices of the routing part's own row, moved up.
        let alone = keep.row(split.routing);
        let routing_indices: Vec<u32> = routing.iter().map(|(index, _)| *index - 65_536).collect();
        assert_eq!(routing_indices, alone.indices());

        // Zeroing the routing half and renormalizing gives the stripped row.
        let norm = payload
            .iter()
            .map(|(_, value)| value * value)
            .sum::<f64>()
            .sqrt();
        for ((_, value), expected) in payload.iter().zip(stripped.values()) {
            assert!((value / norm - expected).abs() < 1e-12);
        }

        // Another endpoint changes the routing half only.
        let moved = isolate.row(&format!("PUT http://example.org/zzz?{}", split.payload));
        let moved_payload: Vec<u32> = moved
            .indices()
            .iter()
            .copied()
            .filter(|index| *index < 65_536)
            .collect();
        assert_eq!(moved_payload, payload_indices);
    }
}

#[test]
fn keep_hashes_the_whole_text() {
    let keep = hasher(RoutingMode::Keep);
    for text in [GET_TEXT, POST_TEXT] {
        let (indices, _) = reference(text, HashingSettings::default());
        assert_eq!(keep.row(text).indices(), indices);
        // The method unigram `G` (8070) or `P` contributes, unlike with strip.
        assert!(keep.row(text).len() > hasher(RoutingMode::Strip).row(text).len());
    }
}
