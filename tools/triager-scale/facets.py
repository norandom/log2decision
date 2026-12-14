"""The field, time and re-scan legs of the triager scale gate (task 3.1) through MCP.

A leg starts `l2d mcp` on the 1.3 fixture, opens it with occurrence projections of five
`key=value` fields, and then:

- warm facet/time: at least 30 interactions over the committed projection - the fields
  of the snapshot, pages of values (a high-cardinality field among them), the histogram
  (`time_unavailable` on this fixture, whose records carry no timestamp: its time bins
  are its entries, served as the labelled alternative), drills into an entry, a user
  below it and a host, the fields and histogram of the drilled views, a page of records
  and the evidence of a repeated original with every occurrence. Each is checked against
  the oracle (`oracle.py facets`), and the server's work counters must not move;
- explicit re-scan: a field the projection does not declare returns its missing
  coverage and the scan it takes, nothing runs until the named request is called, the
  re-scan is one admitted read and its values reconcile with the oracle; the same
  archive opened with another reader setting is another snapshot, which no projection
  supplies.

    python facets.py leg streamed --l2d L2D --project P --fixture F --oracle O/facets.json \
        --time-fixture T --time-oracle O/time.json --out O

Round 2 of the review adds the timestamped fixture (`generate.py --timestamps`), opened
twice: with its records' leading timestamp (histogram at the automatic width and by day,
a bucket drill, its hourly histogram and users, a user drill below it, a drill into the
records without a time) and with its entries' days as the time of every occurrence
(a repeated original falls on several days). Fresh drills and replays of views that
exist are timed apart. On the 1.3 fixture the declared timestamp is missing everywhere:
its histogram is `time_unavailable` with the entries as the labelled alternative.

With `--one-server` (task 3.4) the three projected snapshots of the two servers share
one server: the fields snapshot, the timestamped one and its entries' days. Their
occurrence tables take most of the memory, so the explicit re-scan is short of it and
completes only once the committed tables were moved to disk; the leg fails unless the
re-scan states such a move. The warm legs run over all three snapshots before the
re-scan and again after it, over the moved tables, with the same checks and unchanged
work counters.

    python facets.py leg streamed --one-server ... (the same arguments)

Standard library only; `run.py` gives the client, the legs' settings and the hashes.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from run import LEGS, WORK_COUNTERS, Failed, Server, check, harness_hashes, sha256_of

from facets_views import (
    DAY, DAYS, FIELDS, PROJECTIONS, STAMPED, buckets_of, counters, facets_hashes,
    field_of, pair, rescan, rows_of, warm,
)


def percentiles(values):
    values = sorted(values)
    if not values:
        return None
    rank = lambda share: values[min(len(values) - 1, max(0, round(share * len(values)) - 1))]
    return {"n": len(values), "p50_ms": statistics.median(values), "p95_ms": rank(0.95),
            "max_ms": values[-1]}


def leg(args):
    oracle = json.loads(args.oracle.read_text())
    time_oracle = json.loads(args.time_oracle.read_text())
    global_args, mcp_args = LEGS[args.name]
    kind = "facets-one" if args.one_server else "facets"
    out = args.out / f"{kind}-{args.name}-{args.run}"
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    harness = facets_hashes()
    report = {"leg": args.name, "run": args.run, "global": global_args, "mcp": mcp_args,
              "l2d": str(args.l2d), "l2d_sha256": sha256_of(args.l2d),
              "fixture_sha256": sha256_of(args.fixture / "fixture.zip"),
              "time_fixture_sha256": sha256_of(args.time_fixture / "fixture.zip"),
              "time_oracle_sha256": sha256_of(args.time_oracle),
              "harness_sha256": harness, "oracle_sha256": sha256_of(args.oracle),
              "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "passed": False}
    timings = {}
    servers = []

    def start(name, sources):
        server = Server(args.l2d, args.project, global_args, [
            *sources, "--work-dir", str(work / name), "--inline-wait-ms", "200", *mcp_args],
            out / f"server-{name}-stderr.txt")
        servers.append((name, server))
        return server

    source = {"ref": "fixture", "entries": ["*.log"],
              "max_record_bytes": oracle["source"]["max_record_bytes"]}
    if args.one_server:
        return one_server(args, report, timings, servers, start, source, oracle, time_oracle,
                          out, work, harness)
    try:
        # Server 1: the 1.3 fixture, its fields, the declared timestamp it does not have,
        # and the explicit re-scan.
        server = start("fields", ["--source", f"fixture={args.fixture / 'fixture.zip'}"])
        started = time.perf_counter()
        opened = server.ok("triager_open", {"v": 1, "source": source,
                                            "projections": PROJECTIONS}, "open projected")
        report["open_seconds"] = round(time.perf_counter() - started, 2)
        check(opened["counts"]["occurrences"], oracle["counts"]["occurrences"], "occurrences")
        check(opened["counts"]["distinct_originals"], oracle["counts"]["distinct_originals"],
              "originals")
        check(opened["projection"]["occurrences"], oracle["counts"]["occurrences"],
              "projected occurrences")
        report["open_cost"] = opened["cost"]
        report["projection"] = opened["projection"]
        snapshot = opened["snapshot"]
        report["warm"] = warm(server, snapshot, oracle, timings, None, None, time_oracle)
        report["rescan"] = rescan(server, snapshot, oracle, args.fixture, timings)
        final = server.overview(snapshot)
        report["activity"] = final["activity"]
        report["session"] = final["session"]
        # Server 2: the timestamped fixture, twice: its records' leading time, and its
        # entries' days (another entry pattern for the same entries, so another snapshot).
        server = start("time", ["--source", f"stamped={args.time_fixture / 'fixture.zip'}"])
        started = time.perf_counter()
        stamped = server.ok("triager_open", {"v": 1, "source": {**source, "ref": "stamped"},
                                             "projections": STAMPED}, "open stamped")
        report["stamped_open_seconds"] = round(time.perf_counter() - started, 2)
        check(stamped["counts"]["occurrences"], time_oracle["counts"]["occurrences"],
              "stamped occurrences")
        check(stamped["projection"]["occurrences"], time_oracle["counts"]["occurrences"],
              "stamped projected occurrences")
        report["stamped_open_cost"] = stamped["cost"]
        report["stamped_projection"] = stamped["projection"]
        started = time.perf_counter()
        days = server.ok("triager_open", {"v": 1, "source": {**source, "ref": "stamped",
                                                             "entries": ["logs/*.log"]},
                                          "projections": DAYS}, "open days")
        report["days_open_seconds"] = round(time.perf_counter() - started, 2)
        if days["snapshot"] == stamped["snapshot"]:
            raise Failed("the day snapshot is the stamped snapshot")
        report["days_projection"] = days["projection"]
        report["warm_time"] = warm(server, None, oracle, timings, stamped["snapshot"],
                                   days["snapshot"], time_oracle)
        final = server.overview(stamped["snapshot"])
        report["time_activity"] = final["activity"]
        report["time_session"] = final["session"]
        report["passed"] = True
    except Failed as failure:
        report["failure"] = str(failure)
    finally:
        finish(report, timings, servers, out, work, harness)
    return 0 if report["passed"] else 1


def placement(server, opened):
    """Where a projection's occurrence table is, as its result stated it."""
    return {"projection": opened["projection"], "on_disk": opened["table"]["on_disk"],
            "bytes": opened["table"]["bytes"]}


def one_server(args, report, timings, servers, start, source, oracle, time_oracle, out, work,
               harness):
    """Task 3.4: the three projected snapshots of the 3.1 legs in one server, the warm
    legs over all three, the explicit re-scan of the first, which needs the committed
    tables in memory moved to disk, and the warm legs again over the moved tables."""
    report["one_server"] = True
    try:
        server = start("one", ["--source", f"fixture={args.fixture / 'fixture.zip'}",
                               "--source", f"stamped={args.time_fixture / 'fixture.zip'}"])
        started = time.perf_counter()
        opened = server.ok("triager_open", {"v": 1, "source": source,
                                            "projections": PROJECTIONS}, "open projected")
        report["open_seconds"] = round(time.perf_counter() - started, 2)
        check(opened["counts"]["occurrences"], oracle["counts"]["occurrences"], "occurrences")
        check(opened["projection"]["occurrences"], oracle["counts"]["occurrences"],
              "projected occurrences")
        report["open_cost"] = opened["cost"]
        report["projection"] = opened["projection"]
        snapshot = opened["snapshot"]
        stamped = server.ok("triager_open", {"v": 1, "source": {**source, "ref": "stamped"},
                                             "projections": STAMPED}, "open stamped")
        check(stamped["projection"]["occurrences"], time_oracle["counts"]["occurrences"],
              "stamped projected occurrences")
        report["stamped_projection"] = stamped["projection"]
        days = server.ok("triager_open", {"v": 1, "source": {**source, "ref": "stamped",
                                                             "entries": ["logs/*.log"]},
                                          "projections": DAYS}, "open days")
        report["days_projection"] = days["projection"]
        handles = [snapshot, stamped["snapshot"], days["snapshot"]]
        if len(set(handles)) != 3:
            raise Failed(f"three opens gave the snapshots {handles}")
        report["warm_before"] = warm(server, snapshot, oracle, timings, stamped["snapshot"],
                                     days["snapshot"], time_oracle)
        before = server.overview(snapshot)["activity"]
        report["activity_before_rescan"] = before
        report["rescan"] = rescan(server, snapshot, oracle, args.fixture, timings)
        moved = report["rescan"]["cost"].get("moved_to_disk")
        report["moved_to_disk"] = moved
        after = server.overview(snapshot)["activity"]
        report["activity_after_rescan"] = after
        if not moved or moved["tables"] < 1:
            raise Failed("the re-scan completed without moving a committed table: the leg "
                         "does not exercise task 3.4")
        check(after["tables_moved_to_disk"] - before["tables_moved_to_disk"], moved["tables"],
              "tables moved, by the server's counter")
        # Every read of the moved tables gives what it gave before, with no source read,
        # scoring or model call (warm() checks the counters).
        moved_timings = {}
        report["warm_after"] = warm(server, snapshot, oracle, moved_timings, stamped["snapshot"],
                                    days["snapshot"], time_oracle)
        # Timed apart: every view of this round exists, and the tables are on disk.
        report["timings_after_move"] = {kind: percentiles(values)
                                        for kind, values in moved_timings.items()}
        report["overviews"] = {handle: server.overview(handle).get("tables")
                               for handle in handles}
        final = server.overview(snapshot)
        report["activity"] = final["activity"]
        report["session"] = final["session"]
        report["passed"] = True
    except Failed as failure:
        report["failure"] = str(failure)
    finally:
        finish(report, timings, servers, out, work, harness)
    return 0 if report["passed"] else 1


def finish(report, timings, servers, out, work, harness):
    """Closes the servers and writes the report."""
    report["timings"] = {kind: percentiles(values) for kind, values in timings.items()}
    report["timings"]["all_warm"] = percentiles(
        [value for kind, values in timings.items() for value in values])
    report["warm_interactions"] = sum(len(values) for values in timings.values())
    report["servers"] = {}
    for name, server in servers:
        entry = {"calls": len(server.calls),
                 "line_bytes_returned": sum(call["line_bytes"] for call in server.calls),
                 "call_log": [{key: call.get(key) for key in ("label", "ms", "ms_to_result",
                                                              "line_bytes")}
                              for call in server.calls]}
        try:
            entry["peak_working_set_bytes"] = server.close()
        except Exception as error:  # noqa: BLE001 - the report says how the server ended
            entry["server_end"] = str(error)
        directory = work / name
        entry["work_dir_left"] = (sorted(path.name for path in directory.iterdir())
                                  if directory.exists() else [])
        report["servers"][name] = entry
    report["server_peak_working_set_bytes"] = max(
        (entry.get("peak_working_set_bytes") or 0 for entry in report["servers"].values()),
        default=None)
    report["ended"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    report["harness_unchanged"] = facets_hashes() == harness
    if not report["harness_unchanged"]:
        report["passed"] = False
        report["failure"] = "the harness was edited while the leg ran"
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({key: report.get(key) for key in (
        "leg", "run", "passed", "failure", "open_seconds", "warm_interactions",
        "server_peak_working_set_bytes")}))
    print(json.dumps(report["timings"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("leg")
    run.add_argument("name", choices=["streamed", "spill", "tight"])
    run.add_argument("--l2d", required=True, type=Path)
    run.add_argument("--project", required=True, type=Path)
    run.add_argument("--fixture", required=True, type=Path)
    run.add_argument("--oracle", required=True, type=Path)
    run.add_argument("--time-fixture", required=True, type=Path,
                     help="the fixture of generate.py --timestamps")
    run.add_argument("--time-oracle", required=True, type=Path,
                     help="what oracle.py time computed of it")
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--run", default="1")
    run.add_argument("--one-server", action="store_true",
                     help="task 3.4: the three projected snapshots and the re-scan in one server")
    args = parser.parse_args()
    return leg(args)


if __name__ == "__main__":
    raise SystemExit(main())
