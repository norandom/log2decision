"""Run the legs of the triager scale gate through MCP stdio and check them.

Triager task 1.3. A leg starts `l2d mcp` as a child process, reduces the fixture
archive to A, B and the stand-in for C, composes and pages the reductions, and
compares every count, membership digest, region and ordered record ID with the
oracle (`oracle.py`). It records what each job cost as the service states it, the
time of every call as this client saw it, the bytes it was returned and the peak
working set of the server.

Triager task 2.2 adds two parts to every leg: the allocation of the oracle's budget over
D and C (the slots of the final set in order with their pool, the counts of every pool
and the deferrals in originals and occurrences), then the save of D (with C) and of
the final set F as receipts and a second server that reopens both from the receipts
alone, pages the same slots, allocates the same work set again from the reopened D
and C, and reads no source, scores nothing and reads no membership file.

    python run.py native   --l2d L2D --project P --fixture F --out O
    python run.py leg NAME --l2d L2D --project P --fixture F --oracle O/oracle.json --out O

`native` fits the baseline scorer and runs the existing commands the legs are compared
with (`l2d baseline score`, `l2d discover search`). The legs are:

    streamed  the reference limit of 512 MB, tables where the budget admits them
    spill     256 MB, relation, membership and scores on disk, deduplication forced
              to disk, another batch size
    tight     192 MB, placement left to the budget

Standard library only. Windows gives the peak working set; elsewhere it is omitted.
"""

import argparse
import ctypes
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

if __package__:
    from .scale_server import (
        Failed, HARNESS, LEGS, Server, WORK_COUNTERS, check, harness_hashes, peak_working_set,
        sha256_of,
    )
    from .scale_reduce import expected_tally, page_through, paging, reduce, regions, tally_of
    from .scale_views import excerpts, projection_estimates, refusals, warm
    from .scale_allocation import (
        ALLOCATION_FIELDS, POOL_FIELDS, allocate, check_allocation, reopen, slots_of,
        unchanged,
    )
else:
    from scale_server import (
        Failed, HARNESS, LEGS, Server, WORK_COUNTERS, check, harness_hashes, peak_working_set,
        sha256_of,
    )
    from scale_reduce import expected_tally, page_through, paging, reduce, regions, tally_of
    from scale_views import excerpts, projection_estimates, refusals, warm
    from scale_allocation import (
        ALLOCATION_FIELDS, POOL_FIELDS, allocate, check_allocation, reopen, slots_of,
        unchanged,
    )


def leg(args):
    fixture = {"model": args.model}
    oracle = json.loads(args.oracle.read_text())
    global_args, mcp_args = LEGS[args.name]
    if None in global_args:
        if not args.limit:
            raise SystemExit(f"the leg `{args.name}` takes its memory limit with --limit")
        global_args = [args.limit if item is None else item for item in global_args]
    out = args.out / f"leg-{args.name}-{args.run}"
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    # What ran: the binary and every file of this harness, hashed before the server
    # starts and again when the leg ends. A harness edited meanwhile shows.
    harness = harness_hashes()
    report = {"leg": args.name, "run": args.run, "global": global_args, "mcp": mcp_args,
              "l2d": str(args.l2d), "l2d_sha256": sha256_of(args.l2d),
              "harness_sha256": harness, "oracle_sha256": sha256_of(args.oracle),
              "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "passed": False}
    receipts = out / "receipts"
    server = Server(args.l2d, args.project, global_args, [
        "--source", f"fixture={args.fixture / 'fixture.zip'}",
        "--membership", f"fixture-c={args.fixture / 'membership-c.jsonl'}",
        "--work-dir", str(work), "--receipts", str(receipts),
        "--inline-wait-ms", "200", *mcp_args],
        out / "server-stderr.txt")
    costs = {}
    started = time.perf_counter()
    try:
        handles = reduce(server, fixture, oracle, costs)
        report["cold_seconds"] = round(time.perf_counter() - started, 2)
        report["regions"] = regions(server, handles, oracle)
        report["paging"] = paging(server, handles, oracle, args.page_sizes)
        report["warm"] = warm(server, handles, oracle)
        report["projection_estimates"] = projection_estimates(server, handles)
        report["refused"] = refusals(server, handles)
        report["excerpts"] = excerpts(server, handles, oracle)
        report["allocate"] = allocate(server, handles, oracle, costs)
        final = server.overview(handles["snapshot"])
        report["activity"] = final["activity"]
        report["session"] = final["session"]
        report["tables"] = {name: server.overview(handles[name])["tables"]
                            for name in ("a", "b", "c", "d")}
        report["passed"] = True
    except Failed as failure:
        report["failure"] = str(failure)
    finally:
        report["costs"] = costs
        report["cold_ms"] = {call["label"]: call.get("ms_to_result", call["ms"])
                             for call in server.calls
                             if call["label"].startswith(("open", "select", "compose "))}
        report["calls"] = len(server.calls)
        report["line_bytes_returned"] = sum(call["line_bytes"] for call in server.calls)
        try:
            report["server_peak_working_set_bytes"] = server.close()
        except Exception as error:  # noqa: BLE001 - the report says how the server ended
            report["server_end"] = str(error)
        report["work_dir_left"] = sorted(path.name for path in work.iterdir()) if work.exists() else []
        if report["passed"]:
            # The save and reopen leg: another server, the receipts alone.
            report["reopen"] = reopen(args, global_args, mcp_args, out, oracle,
                                      report["allocate"]["saved"], receipts)
            report["receipt_files"] = {path.name: sha256_of(path)
                                       for path in sorted(receipts.glob("*.receipt"))}
            if not report["reopen"]["passed"]:
                report["passed"] = False
                report["failure"] = report["reopen"].get("failure") or report["reopen"].get(
                    "server_end")
        report["ended"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        report["harness_unchanged"] = harness_hashes() == harness
        if not report["harness_unchanged"]:
            report["passed"] = False
            report["failure"] = "the harness was edited while the leg ran"
        (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    summary = {key: report.get(key) for key in (
        "leg", "run", "passed", "failure", "cold_seconds", "server_peak_working_set_bytes")}
    print(json.dumps(summary))
    return 0 if report["passed"] else 1


def timed(command, out_path, stdout_path=None):
    started = time.perf_counter()
    stdout = open(stdout_path, "wb") if stdout_path else subprocess.DEVNULL
    with open(out_path, "wb") as stderr:
        process = subprocess.Popen(command, stdout=stdout, stderr=stderr)
        code = process.wait()
        peak = peak_working_set(process)
    if stdout_path:
        stdout.close()
    return {"command": " ".join(map(str, command[1:])), "exit_code": code,
            "seconds": round(time.perf_counter() - started, 2), "peak_working_set_bytes": peak}


def native(args):
    """The existing command paths on the same archive, entry filter and limits."""
    out = args.out / f"native-{args.run}"
    out.mkdir(parents=True, exist_ok=True)
    l2d = [str(args.l2d), "--project", str(args.project), "--memory-limit", "512MB"]
    archive = str(args.fixture / "fixture.zip")
    common = ["--input", archive, "--entry", "*.log", "--max-record-bytes", "4096"]
    report = {"l2d": str(args.l2d), "run": args.run}
    if not (args.project / "models").exists() or args.fit:
        report["fit"] = timed([*l2d, "baseline", "fit", "--input",
                               str(args.fixture / "labelled.csv"), "--name", args.model],
                              out / "fit-stderr.txt")
    report["score"] = timed([*l2d, "--json", "baseline", "score", *common, "--baseline",
                             args.model, "--limit", "5", "--work-dir", str(out / "scored")],
                            out / "score-stderr.txt", out / "score.json")
    # The existing search keeps at most `--max-members` members (10,000 by default);
    # the glob selects far more of the fixture.
    report["search"] = timed([*l2d, "--json", "discover", "search", *common, "--glob",
                              "*login*", "--max-members", "1000000",
                              "--out", str(out / "selected")],
                             out / "search-stderr.txt", out / "search.json")
    # At 512 MB the existing search refuses the fixture (its catalogue of the selected
    # texts is held whole); with a limit that admits it, it gives the comparison.
    roomy = [str(args.l2d), "--project", str(args.project), "--memory-limit", "1GB"]
    report["search_1gb"] = timed([*roomy, "--json", "discover", "search", *common, "--glob",
                                  "*login*", "--max-members", "1000000",
                                  "--out", str(out / "selected-1gb")],
                                 out / "search-1gb-stderr.txt", out / "search-1gb.json")
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report))
    return 0 if report["score"]["exit_code"] == 0 else 1


def probe(args):
    """Whether the selection of A completes under `--limit`, and where its tables
    went: for finding a limit at which the budget places them on disk."""
    oracle = json.loads(args.oracle.read_text())
    out = args.out / f"probe-{args.limit}"
    out.mkdir(parents=True, exist_ok=True)
    server = Server(args.l2d, args.project, ["--memory-limit", args.limit], [
        "--source", f"fixture={args.fixture / 'fixture.zip'}",
        "--work-dir", str(out / "work"), "--inline-wait-ms", "200"],
        out / "server-stderr.txt")
    found = {"limit": args.limit, "completed": False}
    started = time.perf_counter()
    try:
        opened = server.ok("triager_open", {"v": 1, "source": {
            "ref": "fixture", "entries": oracle["source"]["entries"],
            "max_record_bytes": oracle["source"]["max_record_bytes"]}}, "open")
        found["index_on_disk"] = opened["cost"]["index_on_disk"]
        selected = server.ok("triager_select", {"v": 1, "scope": opened["snapshot"], "producer": {
            "kind": "score", "model": args.model, "top_k": oracle["score_rules"]["top_k"],
            "ties": "record_id_ascending"}}, "select a")
        found.update(completed=True, revision_matches=(
            selected["revision"] == oracle["sets"]["a"]["revision"]),
            **{key: selected["cost"][key] for key in (
                "tables_on_disk", "read_again_for_disk", "archive_scans", "dedup_on_disk")})
    except Failed as failure:
        found["refused"] = str(failure)[:400]
    found["seconds"] = round(time.perf_counter() - started, 1)
    try:
        server.close()
    except Exception as error:  # noqa: BLE001 - the probe says how the server ended
        found["server_end"] = str(error)
    (out / "probe.json").write_text(json.dumps(found, indent=1) + "\n")
    print(json.dumps(found))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("native", "leg", "probe"):
        command = commands.add_parser(name)
        if name == "probe":
            command.add_argument("--oracle", required=True, type=Path)
            command.add_argument("--limit", required=True)
        elif name == "leg":
            command.add_argument("name", choices=LEGS)
            command.add_argument("--limit", help="the memory limit of the leg `admission`")
            command.add_argument("--oracle", required=True, type=Path)
            command.add_argument("--page-sizes", type=int, nargs="+", default=[100, 25, 7])
        else:
            command.add_argument("--fit", action="store_true")
        command.add_argument("--l2d", required=True, type=Path)
        command.add_argument("--project", required=True, type=Path)
        command.add_argument("--fixture", required=True, type=Path)
        command.add_argument("--out", required=True, type=Path)
        command.add_argument("--model", default="fixture")
        command.add_argument("--run", default="1")
    args = parser.parse_args()
    return {"leg": leg, "native": native, "probe": probe}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
