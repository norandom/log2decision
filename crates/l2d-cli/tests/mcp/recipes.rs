//! Check agreement between CLI recipes
//! and MCP disclosure operations.

use super::*;

#[test]
fn the_cli_recipe_and_the_disclosure_profile_use_the_same_operations() {
    let scratch = fitted("recipe");
    let archive = scratch.archive("logs.zip", &web_entries());
    let recipe = [
        json!({"tool": "triager_open", "bind": {"S": "snapshot"},
               "args": {"v": 1, "source": {"ref": "logs", "entries": ["*.log"]}}}),
        json!({"tool": "triager_select", "bind": {"A": "set"},
               "args": {"v": 1, "scope": "$S", "producer": {
                   "kind": "score", "model": "web", "top_k": 25, "ties": "record_id_ascending"}}}),
        json!({"tool": "triager_select", "bind": {"B": "set"},
               "args": {"v": 1, "scope": "$S", "producer": {
                   "kind": "filter", "syntax": "glob", "query": "*login*"}}}),
        json!({"tool": "triager_compose", "bind": {"D": "view"},
               "args": {"v": 1, "mode": "view", "snapshot": "$S",
                        "sets": {"a": "$A", "b": "$B"}, "expr": {"difference": ["a", "b"]}}}),
        json!({"tool": "triager_inspect",
               "args": {"v": 1, "handle": "$D", "view": "records", "limit": 5,
                        "sets": {"a": "$A", "b": "$B"}}}),
    ];
    let text: String = recipe.iter().map(|line| format!("{line}\n")).collect();
    std::fs::write(scratch.path("recipe.jsonl"), text).unwrap();
    let source = format!("logs={archive}");
    let output = scratch.run(&[
        "--memory-limit",
        "512MB",
        "mcp",
        "--source",
        &source,
        "--requests",
        &scratch.arg("recipe.jsonl"),
    ]);
    let diagnostics = support::diagnostics(&output);
    assert_eq!(output.status.code(), Some(0), "{diagnostics}");
    assert_eq!(diagnostics, "");
    let lines: Vec<Value> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(lines.len(), 5);

    // The MCP server gives the same handles, revisions, counts and rows.
    let mut client = Client::spawn(
        &scratch,
        &["--memory-limit", "512MB"],
        &["--source", &source],
    );
    let opened = client.ok(
        "triager_open",
        json!({"v": 1, "source": {"ref": "logs", "entries": ["*.log"]}}),
    );
    assert_eq!(opened["snapshot"], lines[0]["result"]["snapshot"]);
    let snapshot = opened["snapshot"].clone();
    let a = client.ok(
        "triager_select",
        recipe[1]["args"].clone().tap_scope(&snapshot),
    );
    let b = client.ok(
        "triager_select",
        recipe[2]["args"].clone().tap_scope(&snapshot),
    );
    for (mine, theirs) in [(&a, &lines[1]["result"]), (&b, &lines[2]["result"])] {
        for field in ["set", "revision", "counts", "occurrence_counts", "producer"] {
            assert_eq!(mine[field], theirs[field], "{field}");
        }
    }
    let view = client.ok(
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": snapshot,
               "sets": {"a": a["set"], "b": b["set"]}, "expr": {"difference": ["a", "b"]}}),
    );
    assert_eq!(view["view"], lines[3]["result"]["view"]);
    let page = client.ok(
        "triager_inspect",
        json!({"v": 1, "handle": view["view"], "view": "records", "limit": 5,
               "sets": {"a": a["set"], "b": b["set"]}}),
    );
    assert_eq!(page, lines[4]["result"]);
    // No argument widens what the host configured.
    let (refused, is_error) = client.tool(
        "triager_open",
        json!({"v": 1, "source": {"ref": "logs"}, "profile": "public_development"}),
    );
    assert!(is_error);
    assert_eq!(refused["error"]["code"], "invalid_arguments");
    client.close();

    // Under the public-development profile only the declared public fixture opens.
    let fixture = format!("fixture={archive}");
    let mut hosted = Client::spawn(
        &scratch,
        &["--memory-limit", "512MB"],
        &[
            "--disclosure",
            "public-development",
            "--source",
            &source,
            "--public-fixture",
            &fixture,
        ],
    );
    let (refused, is_error) =
        hosted.tool("triager_open", json!({"v": 1, "source": {"ref": "logs"}}));
    assert!(is_error);
    assert_eq!(refused["error"]["code"], "disclosure_refused");
    let opened = hosted.ok(
        "triager_open",
        json!({"v": 1, "source": {"ref": "fixture"}}),
    );
    assert_eq!(opened["disclosure"]["profile"], "public_development");
    assert_eq!(opened["disclosure"]["source_class"], "public_fixture");
    hosted.close();
}

trait TapScope {
    fn tap_scope(self, snapshot: &Value) -> Value;
}

impl TapScope for Value {
    /// The arguments of a recipe line with the alias of the snapshot replaced.
    fn tap_scope(mut self, snapshot: &Value) -> Value {
        self["scope"] = snapshot.clone();
        self
    }
}
