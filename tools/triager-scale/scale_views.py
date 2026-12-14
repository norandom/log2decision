"""Measure warm views, refusals and source excerpts."""

import json
import statistics

if __package__:
    from .scale_server import Failed, WORK_COUNTERS, check
else:
    from scale_server import Failed, WORK_COUNTERS, check


def warm(server, handles, oracle):
    """Repeated drilling on prepared sets: timed, and no work counter moves."""
    snapshot = handles["snapshot"]
    before = server.overview(snapshot)
    sets = {name: handles[name] for name in "abc"}
    start = len(server.calls)
    for round_ in range(12):
        server.ok("triager_inspect", {"v": 1, "handle": snapshot, "view": "regions",
                                      "sets": sets}, "regions")
        for name in ("d", "e", "m", "b", "c", "g"):
            first = server.ok("triager_inspect", {
                "v": 1, "handle": handles[name], "view": "records", "limit": 25,
                "sets": sets}, "first page")
            cursor = first["page"]["next_cursor"]
            if cursor:
                server.ok("triager_inspect", {
                    "v": 1, "handle": handles[name], "view": "records", "limit": 25,
                    "sets": sets, "cursor": cursor}, "next page")
        server.ok("triager_compose", {
            "v": 1, "mode": "view", "snapshot": snapshot,
            "sets": {"a": handles["a"], "b": handles["b"]},
            "expr": {"difference": ["a", "b"]}}, "compose again")
        for record in oracle["evidence"]:
            evidence = server.ok("triager_inspect", {
                "v": 1, "handle": handles["d"], "view": "evidence", "record": record["id"],
                "sets": sets}, "evidence")
            explained = {item["set"]: item for item in evidence["explanation"]}
            check(evidence["record"]["occurrences"], record["occurrences"], "occurrences")
            check({name: evidence["membership"][name]["state"] for name in "abc"},
                  record["membership"], "membership of a record")
            check((explained["a"]["rank"], explained["a"]["ranked_among"]),
                  (record["rank"], record["ranked_among"]), "rank of a record")
            check(evidence["cost"]["index_rows_read"],
                  oracle["counts"]["distinct_originals"] + 1,
                  "a rank reads the score of every original")
            if abs(explained["a"]["score"] - record["score"]) > 1e-6 * abs(record["score"]):
                raise Failed(f"score of {record['id']}")
    calls = server.calls[start:]
    after = server.overview(snapshot)
    check({key: after["activity"][key] for key in WORK_COUNTERS},
          {key: before["activity"][key] for key in WORK_COUNTERS},
          "warm drilling leaves the work counters unchanged")
    check(after["activity"]["scorer_loads"], before["activity"]["scorer_loads"],
          "warm drilling loads no scorer")

    def spread(label=None):
        times = sorted(call["ms"] for call in calls if label is None or call["label"] == label)
        if not times:
            return None
        return {"n": len(times), "p50_ms": round(statistics.median(times), 3),
                "p95_ms": round(times[min(len(times) - 1, int(0.95 * len(times)))], 3),
                "max_ms": times[-1]}

    return {
        "interactions": len(calls),
        "all": spread(),
        "by_kind": {label: spread(label) for label in (
            "regions", "first page", "next page", "compose again", "evidence")},
        "bytes_returned": after["session"]["bytes_returned"] - before["session"]["bytes_returned"],
        "calls_counted_by_server": after["session"]["calls"] - before["session"]["calls"],
        "work_counters_before": {key: before["activity"][key] for key in WORK_COUNTERS},
        "work_counters_after": {key: after["activity"][key] for key in WORK_COUNTERS},
    }


def refusals(server, handles):
    """The optional operations this revision refuses, each with its code."""
    snapshot, d = handles["snapshot"], handles["d"]
    # Saving, reopening, allocating and the `state` selector are served since task 2.2.
    asked = [
        ("triager_refine", {"v": 1, "set": handles["b"], "action": {"kind": "field"}}),
        ("triager_select", {"v": 1, "scope": snapshot, "producer": {
            "kind": "recommend", "method": "local_model"}}),
        ("triager_refine", {"v": 1, "set": handles["b"], "action": {"kind": "time"}}),
        ("triager_inspect", {"v": 1, "handle": d, "view": "histogram"}),
        ("triager_inspect", {"v": 1, "handle": d, "view": "fields"}),
        ("triager_inspect", {"v": 1, "handle": d, "view": "lineage"}),
        ("triager_inspect", {"v": 1, "handle": d, "view": "records",
                             "sort": ["score_desc", "record_id_ascending"]}),
    ]
    before = server.overview(snapshot)
    found = []
    for tool, arguments in asked:
        payload, error, _ = server.tool(tool, arguments, "refused")
        check(error, True, f"{tool} is refused")
        found.append({"tool": tool, "asked": json.dumps(arguments)[:120],
                      "code": payload["error"]["code"],
                      "message": payload["error"]["message"][:160]})
    after = server.overview(snapshot)
    check(after["session"]["unsupported_refusals"] - before["session"]["unsupported_refusals"],
          len(asked), "refusals counted by the server")
    check(after["activity"]["archive_scans"], before["activity"]["archive_scans"],
          "a refusal reads nothing")
    return found


def excerpts(server, handles, oracle):
    """What an excerpt costs: one read of the source up to the record."""
    found = []
    for record in (oracle["evidence"][0], oracle["evidence"][-1]):
        retained = server.ok("triager_inspect", {
            "v": 1, "handle": handles["d"], "view": "evidence", "record": record["id"]},
            "evidence")
        evidence = server.ok("triager_inspect", {
            "v": 1, "handle": handles["d"], "view": "evidence", "record": record["id"],
            "projection": ["id", "excerpt"]}, "excerpt")
        found.append({"record": record["id"], "estimate": retained["excerpt_estimate"],
                      "cost": evidence["cost"], "bytes": evidence["excerpt"]["bytes"],
                      "ms_to_result": server.last["ms_to_result"]})
    return found
