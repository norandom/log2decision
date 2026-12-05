use super::super::Record;
use super::*;
use crate::flow::{Occurrence, Recommendation};
use l2d_core::MemorySettings;

fn budget() -> MemoryBudget {
    MemoryBudget::observe_with(&MemorySettings::default(), || Ok(4_u64 << 30)).unwrap()
}

fn record(id: &str, text: &str, score: f64) -> Record {
    Record {
        id: id.into(),
        text: text.into(),
        score,
        recommendation: Recommendation::In,
        reason: "policy".into(),
        occurrences: vec![],
    }
}

fn members(records: &[Record]) -> Vec<Member> {
    (0..records.len())
        .map(|record| Member {
            record,
            occurrences: 1,
            allocation: None,
        })
        .collect()
}

/// IDs selected by `query`, in pipeline order.
fn run(query: &str, records: &[Record]) -> Vec<String> {
    let budget = budget();
    let query = Query::parse(query, &budget).unwrap_or_else(|e| panic!("{query}: {e}"));
    query
        .select(records, members(records), None, 0, &budget)
        .unwrap()
        .into_iter()
        .map(|m| records[m.record].id.clone())
        .collect()
}

fn hits(query: &str, text: &str) -> bool {
    !run(query, &[record("R1", text, 0.75)]).is_empty()
}

#[test]
fn bare_terms_follow_splunk_segmentation() {
    for (query, text, expected) in [
        ("fail", "login failed for guest", false),
        ("fail*", "login failed for guest", true),
        ("*ail", "mail queue", true),
        ("error", "error_code=7", true),
        ("user", "username=bob", false),
        ("0.0.1", "from 10.0.0.1 port 22", true),
        ("10.0.0.1", "src=10.0.0.1,dst=x", true),
        ("10.0.0", "src=10.0.0.1", true),
        ("/admin", "GET x/admin/login", true),
        ("LOGIN", "Login denied", true),
        (r#""locked out""#, "account LOCKED OUT now", true),
        (r#""lock""#, "account locked", false),
        ("*", "", true),
        ("a*z", "a.b-z", true),
        ("a*z", "a b z", false),
        (r"literal\*", "a literal* b", true),
        (r"literal\*", "a literally", false),
        ("?", "what? now", true),
    ] {
        assert_eq!(hits(query, text), expected, "{query} in {text:?}");
    }
}

#[test]
fn term_and_case_directives_narrow_matching() {
    assert!(hits("TERM(10.0.0.1)", "from 10.0.0.1 port"));
    assert!(!hits("TERM(10.0.0.1)", "src=10.0.0.1 port"));
    assert!(!hits("TERM(10.0.0)", "from 10.0.0.1 port"));
    assert!(hits("CASE(Error)", "Error: disk"));
    assert!(!hits("CASE(Error)", "error: disk"));
    assert!(hits(r#"CASE("Disk Full")"#, "warn Disk Full"));
}

#[test]
fn boolean_precedence_and_pipe_searches_filter_the_previous_results() {
    let q = r#"search alpha OR bravo charlie | search NOT "locked out""#;
    for (text, expected) in [
        ("alpha", false),
        ("bravo", false),
        ("alpha CHARLIE", true),
        ("bravo charlie", true),
        ("alpha charlie LOCKED OUT", false),
    ] {
        assert_eq!(hits(q, text), expected, "{text}");
    }
    let q = r#"alpha OR (bravo AND charlie) | search "a|b" OR id=R1"#;
    assert!(hits(q, "alpha"));
    assert!(!hits(q, "bravo"));
    assert!(hits("zero | search alpha OR bravo", "zero bravo"));
    assert!(!hits("zero | search alpha OR bravo", "bravo"));
    assert!(hits("alpha ```ignored | stats``` bravo", "alpha bravo"));
    assert!(hits(r"a\|b", "x a|b y"));
}

#[test]
fn fields_use_built_ins_then_automatic_key_value_extraction() {
    let text = r#"login user=bob status=200 msg="disk full" path=/a/b,next=1"#;
    for (query, expected) in [
        ("user=bob", true),
        ("user=BOB", true),
        ("user=b*", true),
        ("USER=bob", false),
        ("status>=200 status<300", true),
        ("status=200.0", true),
        ("status>3", true),
        (r#"msg="disk full""#, true),
        ("path=/a/b", true),
        ("next=1", true),
        ("missing=x", false),
        ("missing!=x", false),
        ("NOT missing=x", true),
        ("missing=*", false),
        ("user=*", true),
        ("user!=alice", true),
        (r#"user IN (alice, "bob")"#, true),
        ("user IN (al*, carol)", false),
        ("id=r1 score>=0.75 c=RECOMMENDED reason=pol*", true),
        ("score>0.75", false),
        (r#"_raw="login*full*""#, true),
        ("linecount=1", true),
        (r#"punct="_*=*""#, true),
    ] {
        assert_eq!(hits(query, text), expected, "{query}");
    }
}

#[test]
fn where_evaluates_spl_expressions_with_case_sensitive_strings() {
    let text = "src=10.1.2.3 user=Bob status=404 bytes=1500";
    for (query, expected) in [
        ("* | where status>=400 AND status<500", true),
        (r#"* | where user="Bob""#, true),
        (r#"* | where user="bob""#, false),
        ("* | where user=Bob", false),
        (r#"* | where lower(user)="bob" AND len(user)==3"#, true),
        (r#"* | where like(user, "B%") AND user LIKE "_ob""#, true),
        (r#"* | where match(_raw, "status=4\d\d")"#, true),
        (r#"* | where cidrmatch("10.0.0.0/8", src)"#, true),
        (r#"* | where cidrmatch("192.168.0.0/16", src)"#, false),
        (r#"* | where searchmatch("user=bob status=404")"#, true),
        (
            r#"* | where tonumber("0x1F", 16) = 31 AND bytes/1000 = 1.5"#,
            true,
        ),
        (r#"* | where if(score>0.5, "hi", "lo") == "hi""#, true),
        (
            r#"* | where case(status=200, "ok", status=404, "missing") = "missing""#,
            true,
        ),
        (
            "* | where isnull(nothing) AND isnotnull(user) AND isnum(status)",
            true,
        ),
        (r#"* | where coalesce(nothing, user) . "!" = "Bob!""#, true),
        (
            r#"* | where substr(user, 2) = "ob" AND substr(user, -2, 1) = "o""#,
            true,
        ),
        (
            r#"* | where replace(user, "(B)ob", "\1ill") = "Bill""#,
            true,
        ),
        (
            "* | where round(score * 10) = 8 AND abs(-2) = 2 AND max(1, status) = 404",
            true,
        ),
        ("* | where nothing > 1 OR NOT nothing = 1", false),
        ("* | where status != 404 XOR bytes = 1500", true),
        (
            r#"* | where typeof(status) = "Number" AND typeof(user) = "String""#,
            true,
        ),
        (
            r#"* | where trim("  x ") = "x" AND in(status, 200, 404)"#,
            true,
        ),
    ] {
        assert_eq!(hits(query, text), expected, "{query}");
    }
}

#[test]
fn regex_rex_and_fields_shape_later_stages() {
    let text = "GET /login?user=bob from 10.0.0.5 agent=Mozilla";
    for (query, expected) in [
        (r#"* | regex _raw="user=\w+""#, true),
        (r#"* | regex "USER=""#, false),
        (r#"* | regex agent!="curl""#, true),
        (r#"* | rex "from (?<ip>[\d.]+)" | search ip=10.0.0.5"#, true),
        (
            r#"* | rex "from (?<ip>[\d.]+)" | where cidrmatch("10.0.0.0/24", ip)"#,
            true,
        ),
        (
            r#"* | rex field=agent "(?<browser>Moz\w+)" | search browser=mozilla"#,
            true,
        ),
        (r#"* | rex "(?<agent>curl)" | search agent=Mozilla"#, true),
        (r#"* | rex "(?<agent>GET)" | search agent=GET"#, true),
        ("* | fields - agent | search agent=*", false),
        ("* | fields id | search agent=*", false),
        ("* | fields id | search _raw=*login*", true),
        ("* | fields - user* | search user=bob", false),
        (
            r#"* | fields - ip | rex "from (?<ip>[\d.]+)" | search ip=10.0.0.5"#,
            true,
        ),
    ] {
        assert_eq!(hits(query, text), expected, "{query}");
    }
}

fn table() -> Vec<Record> {
    [
        ("A", "user=carol n=10 level=warn", 0.2),
        ("B", "user=alice n=9 level=error", 0.9),
        ("C", "user=bob n=100 level=warn", 0.5),
        ("D", "user=alice n=2", 0.7),
        ("E", "anonymous n=x", 0.9),
    ]
    .into_iter()
    .map(|(id, text, score)| record(id, text, score))
    .collect()
}

mod ordering;

mod bounds;
