"""Measure and verify drills over the AIT archive."""

import statistics
import sys
import time
from run import check


REFERENCE = {
    "records_scanned": 30_916_764,
    "entries_read": 11_870,
    "skipped_records": 357_123,
    "occurrences": 30_559_641,
    "distinct_originals": 8_276_854,
}
WORK_COUNTERS = ("archive_scans", "bytes_unpacked", "rows_scored", "scorer_loads",
                 "membership_reads", "rows_encoded", "genai_rows_issued",
                 "genai_rows_submitted")
# A literal of members of D (the SSH moduli lines), from a bounded look at the earlier
# D's texts; the first candidate whose members include one of D's and that has
# patterns and neighbours is X. The DNS tunnel queries of D ("3x6-.") are 268,026
# distinct originals, beyond the bound of 100,000 a bounded C takes. A moduli line is up
# to about 2 KiB (an 8192-bit modulus in hex): the catalogue takes texts of 4 KiB.
X_CANDIDATES = [" 2 6 100 "]
# The separately admitted limit of the C producer: its catalogue reads the archive with
# deduplication in memory, 666 to 672 MiB on this archive (refused under 512 MB).
C_LIMIT = "1536MB"


def budget():
    return {"total": 24, "duplicate_rule": "first_pool_wins", "shortfall": "leave_unfilled",
            "pools": [
                {"name": "general", "limit": 18, "from": {"intersection": ["d", "c"]},
                 "order": ["score_desc", "record_id_ascending"]},
                {"name": "unfamiliar", "limit": 4,
                 "from": {"intersection": ["d", {"state": {"set": "c", "is": "not_evaluated"}}]},
                 "order": ["record_id_ascending"]},
                {"name": "audit", "limit": 2, "from": {"difference": ["d", "c"]},
                 "order": ["seeded_hash", "record_id_ascending"], "seed": 5}]}


def counts(result):
    return {"counts": result.get("counts"), "occurrence_counts": result.get("occurrence_counts")}


def timed(server, steps, name, tool, arguments):
    started = time.perf_counter()
    result = server.ok(tool, arguments, name)
    steps.append({"step": name, "seconds": round(time.perf_counter() - started, 3),
                  "cost": result.get("cost"), **counts(result)})
    print(f"{name}: {steps[-1]['seconds']} s", file=sys.stderr, flush=True)
    return result


def pages(server, handle, sets, limit, most=None):
    rows, cursor, calls = [], None, 0
    while True:
        arguments = {"v": 1, "handle": handle, "view": "records", "limit": limit, "sets": sets}
        if cursor:
            arguments["cursor"] = cursor
        page = server.ok("triager_inspect", arguments, "page")
        calls += 1
        rows.extend(page["rows"])
        cursor = page["page"]["next_cursor"]
        if not cursor or (most and len(rows) >= most):
            return rows, calls


def percentiles(values):
    ordered = sorted(values)
    at = lambda share: ordered[min(len(ordered) - 1, int(round(share * (len(ordered) - 1))))]
    return {"n": len(ordered), "p50_ms": round(statistics.median(ordered), 3),
            "p95_ms": round(at(0.95), 3), "max_ms": round(ordered[-1], 3)}


def drill(server, label, d, sets, c_handle, snapshot):
    """Thirty and more warm interactions on prepared or reopened sets: the overlap,
    pages forward and back, one record's evidence, the siblings and the overview."""
    first_page, drill_down = [], []
    index_rows = 0
    opening = server.overview(snapshot)
    before, session_before = opening["activity"], opening["session"]

    def call(tool, arguments, into):
        nonlocal index_rows
        result = server.ok(tool, arguments)
        into.append(server.last["ms_to_result"])
        index_rows += (result.get("cost") or {}).get("index_rows_read") or 0
        return result

    for round_ in range(8):
        call("triager_inspect", {"v": 1, "handle": d, "view": "regions", "sets": sets},
             drill_down)
        page = call("triager_inspect", {"v": 1, "handle": d, "view": "records", "limit": 25,
                                        "sets": sets}, first_page)
        cursor = page["page"]["next_cursor"]
        if cursor:
            call("triager_inspect", {"v": 1, "handle": d, "view": "records", "limit": 25,
                                     "sets": sets, "cursor": cursor}, drill_down)
            # Back: the first page again, by starting over.
            again = call("triager_inspect", {"v": 1, "handle": d, "view": "records",
                                             "limit": 25, "sets": sets}, first_page)
            check(again["rows"], page["rows"], f"{label}: the first page again")
        record = page["rows"][round_ % max(1, len(page["rows"]))]["id"]
        call("triager_inspect", {"v": 1, "handle": d, "view": "evidence", "record": record,
                                 "sets": sets}, drill_down)
        for is_ in ("c", {"state": {"set": "c", "is": "not_evaluated"}}):
            call("triager_compose", {"v": 1, "mode": "view", "snapshot": snapshot,
                                     "scope": d, "sets": {"d": d, "c": c_handle},
                                     "expr": {"intersection": ["d", is_]}}, drill_down)
    closing = server.overview(snapshot)
    after, session_after = closing["activity"], closing["session"]
    return {
        "interactions": len(first_page) + len(drill_down),
        "index_rows_read": index_rows,
        "bytes_returned": session_after["bytes_returned"] - session_before["bytes_returned"],
        "calls": session_after["calls"] - session_before["calls"],
        "first_page": percentiles(first_page),
        "drill_down": percentiles(drill_down),
        "work_counters_before": {key: before[key] for key in WORK_COUNTERS},
        "work_counters_after": {key: after[key] for key in WORK_COUNTERS},
        "unchanged": all(before[key] == after[key] for key in WORK_COUNTERS),
    }


def attempt(server, steps, name, tool, arguments):
    """A call that may be refused: its result or its refusal, recorded."""
    started = time.perf_counter()
    payload, error, _ = server.tool(tool, arguments, name)
    while not error and payload.get("status") == "running":
        time.sleep(0.2)
        status, error, _ = server.tool("triager_job", {
            "v": 1, "job": payload["job"], "action": "status"}, "poll")
        if status["status"] == "completed":
            payload = status["result"]
        elif status["status"] not in ("running", "waiting", "cancel_requested"):
            error, payload = True, status
    record = {"step": name, "seconds": round(time.perf_counter() - started, 3)}
    record.update({"refused": payload} if error else
                  {"cost": payload.get("cost"), **counts(payload)})
    steps.append(record)
    print(f"{name}: {record['seconds']} s{' refused' if error else ''}",
          file=sys.stderr, flush=True)
    return None if error else payload
