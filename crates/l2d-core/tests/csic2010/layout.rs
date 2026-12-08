//! What the rows of the excerpt become: text, label and group key, a group key isolated
//! from host, query, body and protocol version, and a text split into routing and
//! payload.

use super::*;

// --- Excerpt: text, label and group key per row ------------------------------------------

#[test]
fn excerpt_rows_become_text_label_and_group_key() {
    let (records, summary, counts) = read_counted("excerpt", &excerpt());

    let expected: Vec<(String, Label, &str, u64, u32)> = vec![
        (
            "GET http://localhost:8080/tienda1/index.jsp".into(),
            Label::Good,
            "/tienda1/index.jsp",
            1,
            2,
        ),
        (
            "GET http://localhost:8080/tienda1/publico/anadir.jsp?id=3&nombre=Vino+Rioja&precio=100&cantidad=55&B1=A%F1adir+al+carrito".into(),
            Label::Good,
            "/tienda1/publico/anadir.jsp",
            2,
            1,
        ),
        (
            "POST http://localhost:8080/tienda1/publico/anadir.jsp\nid=3&nombre=Vino+Rioja&precio=100&cantidad=55&B1=A%F1adir+al+carrito".into(),
            Label::Good,
            "/tienda1/publico/anadir.jsp",
            3,
            1,
        ),
        (
            format!("POST http://localhost:8080/tienda1/publico/anadir.jsp\n{SQL_BODY}"),
            Label::Bad,
            "/tienda1/publico/anadir.jsp",
            4,
            1,
        ),
        (
            r#"GET http://localhost:8080/tienda1/publico/pagar.jsp?modo=insertar&precio=183','0','0');waitfor delay "0:0:15";--&B1=Pasar+por+caja"#.into(),
            Label::Bad,
            "/tienda1/publico/pagar.jsp",
            5,
            1,
        ),
        (
            "PUT http://localhost:8080/tienda1/publico/entrar.jsp.BAK\nmodo=entrar&login=bob".into(),
            Label::Bad,
            "/tienda1/publico/entrar.jsp.BAK",
            7,
            1,
        ),
        (
            "GET http://localhost:8080/tienda1/publico/anadir.jsp?id=2&nombre=%3CSCRIPT%3Ealert%28%22Paros%22%29%3B%3C%2FSCRIPT%3E&precio=85".into(),
            Label::Bad,
            "/tienda1/publico/anadir.jsp",
            10,
            1,
        ),
    ];
    assert_eq!(records.len(), expected.len());
    for (record, (text, label, group, position, occurrences)) in records.iter().zip(&expected) {
        assert_eq!(&record.text, text);
        assert_eq!(record.label, *label, "label of {text:?}");
        assert_eq!(record.group.as_deref(), Some(*group), "group of {text:?}");
        assert_eq!(record.first_position, *position, "position of {text:?}");
        assert_eq!(record.occurrences, *occurrences, "occurrences of {text:?}");
    }

    assert_eq!(summary.records, 10);
    assert_eq!(summary.distinct_texts, 7);
    assert_eq!(summary.label_conflicts, 0);
    assert_eq!(counts, Csic2010Counts { good: 4, bad: 4 });
    assert_postconditions(&records, &summary);

    let skipped: Vec<u64> = summary.skipped.iter().map(|s| s.position).collect();
    assert_eq!(skipped, vec![8, 9]);
    assert!(
        summary.skipped[0].reason.contains("disagree"),
        "{}",
        summary.skipped[0].reason
    );
    assert!(
        summary.skipped[1].reason.contains("fields"),
        "{}",
        summary.skipped[1].reason
    );
}

#[test]
fn group_key_is_isolated_from_host_query_body_and_protocol_version() {
    let (records, _, _) = read_counted("isolation", &excerpt());

    for record in &records {
        let group = record.group.as_deref().expect("every record has a group");
        assert!(!group.contains("localhost"), "{group}");
        assert!(!group.contains("://"), "{group}");
        assert!(!group.contains('?'), "{group}");
        assert!(!group.contains('='), "{group}");
        assert!(!group.contains('\n'), "{group}");
        assert!(!group.contains("HTTP/"), "{group}");
        assert!(!group.contains(' '), "{group}");
        assert!(group.starts_with('/'), "the key is the path alone: {group}");
        assert!(!record.text.contains("HTTP/1.1"), "{}", record.text);
        assert_eq!(group, group_key(&record.text));
    }

    // One endpoint, different payloads, labels and methods: same key. The dataset
    // repeats a payload as a GET query and as a POST body; both copies share the group.
    let anadir: Vec<&LogRecord> = records
        .iter()
        .filter(|r| r.group.as_deref() == Some("/tienda1/publico/anadir.jsp"))
        .collect();
    assert_eq!(anadir.len(), 4);
    let positions: Vec<u64> = anadir.iter().map(|r| r.first_position).collect();
    assert_eq!(positions, [2, 3, 4, 10]);
    assert!(anadir.iter().any(|r| r.text.starts_with("GET ")));
    assert!(anadir.iter().any(|r| r.text.starts_with("POST ")));
    assert!(anadir.iter().any(|r| r.label == Label::Good));
    assert!(anadir.iter().any(|r| r.label == Label::Bad));

    let keys: HashSet<&str> = records.iter().filter_map(|r| r.group.as_deref()).collect();
    assert!(!keys.iter().any(|key| key.starts_with("POST")));
    assert_eq!(keys.len(), 4);
}

// --- Routing is separable from payload ----------------------------------------------------

#[test]
fn text_splits_into_routing_and_payload() {
    let split = split_routing("GET http://localhost:8080/tienda1/index.jsp");
    assert_eq!(split.routing, "GET http://localhost:8080/tienda1/index.jsp");
    assert_eq!(split.payload, "");

    let split = split_routing("GET http://localhost:8080/t/a.jsp?id=3&x=a?b");
    assert_eq!(split.routing, "GET http://localhost:8080/t/a.jsp");
    assert_eq!(split.payload, "id=3&x=a?b");

    let split = split_routing("POST http://localhost:8080/t/a.jsp\nid=3&q=what?\nline two");
    assert_eq!(split.routing, "POST http://localhost:8080/t/a.jsp");
    assert_eq!(split.payload, "id=3&q=what?\nline two");

    let split = split_routing("POST http://localhost:8080/t/a.jsp?m=1\nid=3");
    assert_eq!(split.routing, "POST http://localhost:8080/t/a.jsp");
    assert_eq!(split.payload, "m=1\nid=3");
}

#[test]
fn excerpt_payload_never_carries_the_endpoint_and_routing_never_the_payload() {
    let (records, _, _) = read_counted("split", &excerpt());

    for record in &records {
        let split = split_routing(&record.text);
        assert!(record.text.starts_with(split.routing));
        assert!(record.text.ends_with(split.payload));
        assert!(!split.routing.contains('?'));
        assert!(!split.routing.contains('\n'));
        assert!(!split.payload.contains("tienda1"), "{}", split.payload);
        assert_eq!(
            group_key(split.routing),
            record.group.clone().unwrap(),
            "the routing part alone determines the group key"
        );
    }

    let attack = records.iter().find(|r| r.first_position == 4).unwrap();
    assert_eq!(split_routing(&attack.text).payload, SQL_BODY);
}

#[test]
fn group_key_drops_scheme_host_query_and_body() {
    assert_eq!(
        group_key("GET http://localhost:8080/tienda1/publico/anadir.jsp?id=2&nombre=x"),
        "/tienda1/publico/anadir.jsp"
    );
    assert_eq!(group_key("POST https://shop.example/a/b\nx=1"), "/a/b");
    assert_eq!(
        group_key("GET /already/a/path?x=http://evil/"),
        "/already/a/path"
    );
    assert_eq!(group_key("GET http://localhost:8080"), "/");
    assert_eq!(group_key("GET http://localhost:8080?x=/a/b"), "/");
    // The method is not part of the key, and paths are not case-folded.
    assert_eq!(
        group_key("PUT http://localhost:8080/Tienda1/A.JSP"),
        group_key("GET http://localhost:8080/Tienda1/A.JSP?x=1")
    );
    assert_eq!(
        group_key("GET http://localhost:8080/Tienda1/A.JSP"),
        "/Tienda1/A.JSP"
    );
    assert_ne!(
        group_key("GET http://localhost:8080/tienda1/a.jsp"),
        group_key("GET http://localhost:8080/Tienda1/A.JSP")
    );
}
