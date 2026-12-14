"""Exercise selection, region and paging operations against the oracle."""

import hashlib

if __package__:
    from .scale_server import Failed, check
else:
    from scale_server import Failed, check


def tally_of(result):
    return {"counts": {key: result["counts"][key] for key in ("parent", "in", "out", "unknown")},
            "occurrence_counts": {key: result["occurrence_counts"][key]
                                  for key in ("parent", "in", "out", "unknown")},
            "revision": result["revision"]}


def expected_tally(oracle, name):
    found = oracle["sets"][name]
    return {key: found[key] for key in ("counts", "occurrence_counts", "revision")}


def page_through(server, handle, limit, most=None, sets=None, label="page"):
    """The record IDs of `handle` in page order, as a digest with its ends."""
    digest = hashlib.sha256()
    ids, cursor, listed, pages = [], None, 0, 0
    first_cursor = None
    while most is None or listed < most:
        arguments = {"v": 1, "handle": handle, "view": "records", "limit": limit,
                     "projection": ["id", "occurrences", "membership"], "sets": sets or {}}
        if cursor:
            arguments["cursor"] = cursor
        page = server.ok("triager_inspect", arguments, label)
        check(page["cost"]["archive_scans"], 0, "a page reads no source")
        check(page["cost"]["rows_scored"], 0, "a page scores nothing")
        rows = page["rows"]
        if most is not None:
            rows = rows[: most - listed]
        for row in rows:
            digest.update(row["id"].encode() + b"\n")
            ids.append(row["id"])
        listed += len(rows)
        pages += 1
        cursor = page["page"]["next_cursor"]
        first_cursor = first_cursor or cursor
        if not cursor:
            break
    return {"listed": listed, "sha256": digest.hexdigest(), "first": ids[:3],
            "last": ids[-3:], "pages": pages, "first_cursor": first_cursor,
            "total": page["page"]["total"]["distinct_originals"]}


def reduce(server, fixture, oracle, costs):
    """Open, select and compose; every result is compared with the oracle."""
    counts = oracle["counts"]
    opened = server.ok("triager_open", {"v": 1, "source": {
        "ref": "fixture", "entries": oracle["source"]["entries"],
        "max_record_bytes": oracle["source"]["max_record_bytes"]}}, "open")
    costs["open"] = opened["cost"]
    snapshot = opened["snapshot"]
    check(opened["source"]["content_sha256"], oracle["source"]["sha256"], "archive hash")
    check(opened["counts"], {"distinct_originals": counts["distinct_originals"],
                             "occurrences": counts["accepted_occurrences"]}, "snapshot counts")
    completeness = opened["completeness"]
    check({key: completeness[key] for key in (
        "records_scanned", "skipped_records", "entries_read", "entries_unsupported",
        "entries_excluded", "complete")},
        {"records_scanned": counts["records"], "skipped_records": counts["skipped_records"],
         "entries_read": counts["entries_read"],
         "entries_unsupported": counts["entries_unsupported"],
         "entries_excluded": counts["entries_excluded"], "complete": False}, "completeness")
    check(opened["cost"]["bytes_unpacked"], counts["bytes_unpacked_selected"], "bytes unpacked")
    handles = {"snapshot": snapshot}

    def select(name, scope, producer):
        result = server.ok("triager_select", {"v": 1, "scope": handles[scope],
                                              "producer": producer}, f"select {name}")
        check(tally_of(result), expected_tally(oracle, name), f"set {name}")
        check(result["outside_scope"]["distinct_originals"],
              oracle["sets"][name]["outside_scope"][0], f"outside the scope of {name}")
        handles[name] = result["set"]
        costs[f"select {name}"] = result["cost"]
        return result

    def compose(name, scope, sets, expr):
        result = server.ok("triager_compose", {
            "v": 1, "mode": "view", "snapshot": snapshot, "scope": handles[scope],
            "sets": {key: handles[value] for key, value in sets.items()}, "expr": expr},
            f"compose {name}")
        check(tally_of(result), expected_tally(oracle, name), f"view {name}")
        check(result["cost"]["archive_scans"], 0, f"composing {name} reads no source")
        handles[name] = result["view"]
        costs[f"compose {name}"] = result["cost"]
        return result

    rules = oracle["score_rules"]
    model = fixture["model"]
    a = select("a", "snapshot", {"kind": "score", "model": model, "top_k": rules["top_k"],
                                 "ties": "record_id_ascending"})
    # A read that is refused with the tables in memory is made again onto disk; the
    # cost then counts both reads, in every counter.
    reads = 2 if a["cost"]["read_again_for_disk"] else 1
    check(a["cost"]["archive_scans"], reads, "A reads the source once, or again onto disk")
    if not rules["scored"] <= a["cost"]["rows_scored"] <= reads * rules["scored"]:
        raise Failed(f"rows scored for A: {a['cost']['rows_scored']} in {reads} reads")
    scored_by_server = server.overview(snapshot)["activity"]["rows_scored"]
    check(a["cost"]["rows_scored"], scored_by_server, "the cost of A and the server's counter")
    for name in ("b", "b_regex", "b_literal"):
        b = select(name, "snapshot", {"kind": "filter", **oracle["filters"][name]})
        check(b["cost"]["archive_scans"], 2 if b["cost"]["read_again_for_disk"] else 1,
              f"{name} reads the source once, or again onto disk")
        check(b["cost"]["rows_scored"], 0, f"{name} scores nothing")
    c = select("c", "snapshot", {"kind": "membership", "ref": "fixture-c"})
    check(c["cost"]["archive_scans"], 0, "C reads no source")
    check(c["cost"]["membership_bytes_read"], 2 * c["producer"]["bytes"],
          "C reads its file to bind it and again for its lines")
    abstained = oracle["sets"]["c"]["abstained"]
    unknown = oracle["sets"]["c"]["counts"]["unknown"]
    check(c["coverage"]["reasons"], [
        {"reason": "abstained", "distinct_originals": abstained[0], "occurrences": abstained[1]},
        {"reason": "outside_producer_coverage", "distinct_originals": unknown - abstained[0],
         "occurrences": oracle["sets"]["c"]["occurrence_counts"]["unknown"] - abstained[1]}],
        "why C is not evaluated")
    compose("d", "snapshot", {"a": "a", "b": "b"}, {"difference": ["a", "b"]})
    compose("e", "d", {"d": "d", "c": "c"}, {"intersection": ["d", "c"]})
    compose("m", "snapshot", {"a": "a", "b": "b", "c": "c"},
            {"difference": [{"union": ["a", "b"]}, "c"]})
    # Prepared results are reused: another rule of the scorer, the scorer within B,
    # the membership within B. None reads the source or scores a row.
    before = server.overview(snapshot)["activity"]
    for name, scope, producer in (
        ("a_threshold", "snapshot", {"kind": "score", "model": model,
                                     "threshold": rules["threshold"]}),
        ("a_in_b", "b", {"kind": "score", "model": model, "top_k": rules["top_k_within_b"],
                         "ties": "record_id_ascending"}),
        ("c_in_b", "b", {"kind": "membership", "ref": "fixture-c"}),
    ):
        derived = select(name, scope, producer)
        check([derived["cost"][key] for key in ("archive_scans", "rows_scored", "bytes_unpacked")],
              [0, 0, 0], f"{name} is derived from a prepared set")
        check(derived["cost"]["reused"]["set"], handles["c" if name == "c_in_b" else "a"],
              f"what {name} reuses")
        if name == "c_in_b":
            check(derived["cost"]["membership_bytes_read"], derived["producer"]["bytes"],
                  "a derived membership still reads its file once to bind it")
            check(sorted(derived["coverage"]), ["evaluated", "not_evaluated", "reasons", "unit"],
                  "the coverage of a derived membership")
    compose("g", "snapshot", {"t": "a_threshold", "r": "b_regex"}, {"intersection": ["t", "r"]})
    after = server.overview(snapshot)["activity"]
    check({key: after[key] for key in ("archive_scans", "bytes_unpacked", "rows_scored")},
          {key: before[key] for key in ("archive_scans", "bytes_unpacked", "rows_scored")},
          "reuse leaves the work counters unchanged")
    return handles


def regions(server, handles, oracle):
    def as_table(result, names):
        table = {}
        for region in result["regions"] + result["unknown_regions"]:
            key = "/".join(region["membership"][name] for name in names)
            if region["distinct_originals"] or region in result["regions"]:
                table[key] = [region["distinct_originals"], region["occurrences"]]
        return table

    whole = server.ok("triager_inspect", {
        "v": 1, "handle": handles["snapshot"], "view": "regions",
        "sets": {name: handles[name] for name in "abc"}}, "regions")
    expected = dict(oracle["regions"]["snapshot_abc"])
    for a in ("in", "out"):
        for b in ("in", "out"):
            for c in ("in", "out"):
                expected.setdefault(f"{a}/{b}/{c}", [0, 0])
    check(as_table(whole, "abc"), expected, "the regions of A, B and C")
    check(len(whole["regions"]), 8, "eight known regions")
    within = server.ok("triager_inspect", {
        "v": 1, "handle": handles["d"], "view": "regions", "sets": {"c": handles["c"]}},
        "regions")
    expected = dict(oracle["regions"]["d_c"])
    for c in ("in", "out"):
        expected.setdefault(c, [0, 0])
    check(as_table(within, "c"), expected, "the regions of C within D")
    unknown = sum(cell[0] for key, cell in oracle["regions"]["snapshot_abc"].items()
                  if "not_evaluated" in key)
    check(whole["unknown"]["distinct_originals"], unknown, "unknown combinations")
    return {"known": len(whole["regions"]), "unknown_regions": len(whole["unknown_regions"]),
            "unknown_originals": unknown}


def paging(server, handles, oracle, page_sizes):
    """Every member of the reductions in order, at several page sizes."""
    report = {}
    membership = {name: handles[name] for name in "abc"}
    for name in ("a", "d", "e", "m", "a_in_b", "g", "c"):
        expected = oracle["ordered"][name]
        for limit in page_sizes:
            if expected["members"] / limit > 4000:
                continue
            found = page_through(server, handles[name], limit, sets=membership,
                                 label=f"page {limit}")
            check({key: found[key] for key in ("listed", "sha256", "first", "last")},
                  {"listed": expected["members"], "sha256": expected["sha256"],
                   "first": expected["first"], "last": expected["last"]},
                  f"the ordered members of {name} at {limit} rows a page")
            check(found["total"], expected["members"], f"total of {name}")
            report[f"{name}@{limit}"] = {"members": found["listed"], "pages": found["pages"]}
    for name, key in (("b", "b_first"), ("snapshot", "snapshot_first")):
        expected = oracle["ordered"][key] if name == "b" else oracle[key]
        found = page_through(server, handles[name], 100, most=expected["listed"],
                             label="page 100")
        check((found["listed"], found["sha256"]), (expected["listed"], expected["sha256"]),
              f"the first members of {name}")
        report[f"{name}@100 first"] = {"members": found["listed"], "pages": found["pages"]}
        # Back: the cursor of an earlier page gives that page again.
        again = server.ok("triager_inspect", {
            "v": 1, "handle": handles[name], "view": "records", "limit": 100,
            "projection": ["id", "occurrences", "membership"], "sets": {},
            "cursor": found["first_cursor"]}, "page back")
        check(len(again["rows"]), 100, f"going back in {name}")
    return report
