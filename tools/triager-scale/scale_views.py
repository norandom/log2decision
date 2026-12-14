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


def projection_estimates(server, handles):
    """The core fixture has no projections. Inspecting it offers an explicit rescan."""
    snapshot = handles["snapshot"]
    before = server.overview(snapshot)
    results = {}
    for view, options in (("histogram", {}), ("fields", {"field": "host"})):
        result = server.ok("triager_inspect", {"v": 1, "handle": handles["d"], "view": view, **options})
        check(result["status"], "projection_missing", f"{view} on an unprojected set")
        check(result["estimate"]["archive_scans"], 1, f"{view} estimates one scan")
        for counter in ("archive_scans", "index_rows_read", "rows_scored"):
            check(result["cost"][counter], 0, f"{view} estimate cost: {counter}")
        check(result["rescan"]["tool"], "triager_open", f"{view} rescan tool")
        rescan = result["rescan"]["args"]
        check(rescan["snapshot"], snapshot, f"{view} rescan snapshot")
        declarations = rescan["projections"]
        if view == "fields":
            check(declarations.get("fields"), [{"name": "host", "from": "kv"}], "host field rescan")
        else:
            check(declarations.get("time"), {"from": "text", "format": "iso8601", "timezone": "UTC"},
                  "leading timestamp rescan")
        results[view] = result
    after = server.overview(snapshot)
    check(after["activity"], before["activity"], "projection estimates start no jobs and do no work")
    check(after["session"]["unsupported_refusals"], before["session"]["unsupported_refusals"],
          "projection estimates are served")
    return results


def refusals(server, handles):
    """Distinguish unsupported operations from drills that need a projection."""
    snapshot, d = handles["snapshot"], handles["d"]
    unsupported = [
        ("triager_select", {"v": 1, "scope": snapshot, "producer": {
            "kind": "recommend", "method": "local_model"}}),
        ("triager_inspect", {"v": 1, "handle": d, "view": "lineage"}),
        ("triager_inspect", {"v": 1, "handle": d, "view": "records",
                             "sort": ["score_desc", "record_id_ascending"]}),
    ]
    asked = [(tool, arguments, "unsupported_operation") for tool, arguments in unsupported]
    for action in ({"kind": "field", "field": "host", "missing": True},
                   {"kind": "time", "no_time": True}):
        asked.append(("triager_refine", {"v": 1, "set": handles["b"], "action": action},
                      "projection_missing"))
    before = server.overview(snapshot)
    found = []
    for tool, arguments, code in asked:
        payload, error, _ = server.tool(tool, arguments, "refused")
        check(error, True, f"{tool} is refused")
        check(payload["error"]["code"], code, f"{tool} refusal code")
        found.append({"tool": tool, "asked": json.dumps(arguments)[:120], "code": code,
                      "message": payload["error"]["message"][:160]})
    after = server.overview(snapshot)
    check(after["session"]["unsupported_refusals"] - before["session"]["unsupported_refusals"],
          len(unsupported), "unsupported operations counted by the server")
    check(after["activity"], before["activity"], "refusals start no jobs and do no work")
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
