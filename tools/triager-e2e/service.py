"""Drive the workbench over the triager service in a PTY, locally or over SSH (task 3.2).

The same recipe runs twice: as an MCP recipe (`l2d mcp --requests`), which reduces,
allocates and saves a receipt, and in the terminal (`l2d tui --requests`), where the
keyboard reduces, inspects, resizes, cancels, allocates and saves. The ordered work-set
IDs of both receipts, and of the MCP receipt reopened in the terminal, must be equal
(requirement 5.4). Work counters read on screen before and after resizing must not
change (requirement 6.3). The caller's terminal modes are checked after every session,
on both ends of an SSH connection (requirement 5.3).

Local:   python service.py --binary l2d.exe --project DIR --fixture DIR --evidence DIR
SSH:     python service.py --ssh-config FILE --ssh-host triager-ssh --remote-binary
         /target/release/l2d --remote-project /data/project --remote-fixture
         /data/fixtures/NAME --remote-dir /data/runs --evidence DIR

The fixture directory holds `fixture.zip` and `membership-c.jsonl` (tools/triager-scale/
generate.py); the project holds a fitted baseline scorer named by --model.
"""

import argparse
import json
import os
import queue
from pathlib import Path, PurePosixPath
import re
import shlex
import statistics
import subprocess
import tempfile
import time
import uuid

import run as pty

from service_mcp import (
    BUDGET, ServiceTarget, allocate_call, mcp_leg, open_call, recipe, sets_calls,
)
from service_tui import (
    WORK, busy, drain, header, press_until, reopen_leg, reopened, sgr, slow, tui_leg,
    wait_for, work,
)


def percentile(values, share):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(share * (len(ordered) - 1))))]


def summarize(trace_text):
    events = [json.loads(line) for line in trace_text.splitlines() if line.strip()]
    layout = [e["layout_us"] for e in events if e["event"] == "frame" and e.get("layout_us") is not None]
    draw = [e["draw_us"] for e in events if e["event"] == "frame"]
    calls = {}
    for e in events:
        if e["event"] == "call" and e["tool"] != "triager_job":
            key = f"{e['tool']} {e['view'] or ''}".strip()
            calls.setdefault(key, []).append(e["ms"])
    # Operations from their call to their result, jobs included, by kind.
    fixed = {"work counters", "records page", "regions", "fields", "histogram", "evidence",
             "excerpt (a read of the source)", "saving a receipt"}
    ops, service, stored = {}, {}, {}
    for e in events:
        if e["event"] == "op" and e["outcome"] == "ready":
            label = e["op"]
            key = label if label in fixed else (
                "search" if label.startswith("search") else
                "values" if label.startswith("values of") else
                "allocate" if label.startswith("Analyst work set") else "drill (child view)")
            ops.setdefault(key, []).append(e["ms"])
            # The service's own time of the work, where its result states one. A result
            # the service returns from store keeps the cost of its first computation:
            # a stated time above what the client saw (whole milliseconds) was not spent
            # by this call, so it is counted as stored, not as service time.
            if e.get("service_ms") is not None:
                if e["service_ms"] <= e["ms"] + 1:
                    service.setdefault(key, []).append(e["service_ms"])
                else:
                    stored[key] = stored.get(key, 0) + 1
    # Calls between the first pane resize and the work counters read after it.
    keys = [i for i, e in enumerate(events) if e["event"] == "key"]
    first = next((i for i in keys if events[i]["code"] == "Char(']')"), None)
    after = next((i for i in keys if first is not None and i > first and events[i]["code"] == "Char('w')"), None)
    between = [] if first is None or after is None else [
        e for e in events[first:after] if e["event"] == "call"]
    sizes = [(e["width"], e["height"], e["sidebar"], e["search_rows"]) for e in events if e["event"] == "frame"]
    return {
        "frames": len(draw),
        "layout_us": {"solved": len(layout), "p50": percentile(layout, 0.5), "p95": percentile(layout, 0.95),
                      "max": max(layout) if layout else None},
        "draw_us": {"p50": percentile(draw, 0.5), "p95": percentile(draw, 0.95), "max": max(draw) if draw else None},
        "calls_ms": {key: {"n": len(v), "p50": percentile(v, 0.5), "p95": percentile(v, 0.95),
                           "max": max(v)} for key, v in sorted(calls.items())},
        "ops_ms": {key: {"n": len(v), "p50": percentile(v, 0.5), "p95": percentile(v, 0.95),
                         "max": max(v)} for key, v in sorted(ops.items())},
        "service_ms": {key: {"n": len(v), "p50": percentile(v, 0.5), "p95": percentile(v, 0.95),
                             "max": max(v)} for key, v in sorted(service.items())},
        "returned_from_store": stored,
        "calls_during_resize": len(between),
        "resizes": sum(1 for e in events if e["event"] == "resize"),
        "pane_sizes_seen": sorted(set(sizes)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--ssh-host")
    parser.add_argument("--ssh-config", type=Path)
    parser.add_argument("--remote-binary", type=PurePosixPath)
    parser.add_argument("--remote-project", type=PurePosixPath)
    parser.add_argument("--remote-fixture", type=PurePosixPath)
    parser.add_argument("--remote-dir", type=PurePosixPath)
    parser.add_argument("--model", default="fixture")
    parser.add_argument("--top-k", type=int, default=2000)
    parser.add_argument("--timestamps", action="store_true", help="the fixture's lines start with a timestamp")
    parser.add_argument("--cancel", action="store_true", help="cancel a search job (needs a fixture large "
                                                                  "enough for a scan to outlast a key press)")
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    args.evidence.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=args.evidence, prefix="service-pty-"))
    if args.ssh_host:
        remote = args.remote_dir / f"service-pty-{uuid.uuid4().hex}"
        target = ServiceTarget(args.remote_binary, remote, args.remote_project, args.remote_fixture,
                               args.ssh_host, args.ssh_config)
        subprocess.run(target.ssh(["sh", "-c", 'test -x "$1" && mkdir -m 700 "$2"', "setup",
                                   str(args.remote_binary), str(remote)]), check=True, timeout=30)
        print(f"Remote run at {args.ssh_host}:{remote}", flush=True)
    else:
        target = ServiceTarget(args.binary.resolve(strict=True), run, args.project.resolve(),
                               args.fixture.resolve())
    started = time.monotonic()
    mcp = mcp_leg(target, args.model, args.top_k, args.timestamps)
    mcp.update(model=args.model, top_k=args.top_k, timestamps=args.timestamps)
    print(f"MCP recipe: D {mcp['d_counts']['in']:,} originals, final {len(mcp['ordered'])} slots, "
          f"receipt {mcp['receipt']} in {mcp['elapsed_s']:.1f} s", flush=True)
    checks, trace = tui_leg(target, mcp, run, cancel=args.cancel)
    print(f"Terminal: receipt {checks['tui_receipt']}", flush=True)
    tui_final, _ = reopened(target, checks["tui_receipt"])
    mcp_final, _ = reopened(target, mcp["receipt"])
    ids = lambda summary: [row["id"] for row in summary["page"]["rows"]]
    assert ids(tui_final) == mcp["ordered"], (ids(tui_final), mcp["ordered"])
    assert ids(mcp_final) == mcp["ordered"], (ids(mcp_final), mcp["ordered"])
    assert tui_final["view"]["kind"] == "final" and mcp_final["view"]["kind"] == "final"
    reopen, trace2 = reopen_leg(target, mcp, run)
    assert reopen["work_at_reopen"]["archive_scans"] == 0, reopen
    assert reopen["work_at_reopen"]["rows_scored"] == 0, reopen
    assert reopen["work_after_excerpt"]["archive_scans"] == 1, reopen
    traces = {"session": summarize(target.read("trace-1.jsonl")),
              "reopened": summarize(target.read("trace-2.jsonl"))}
    for name in ["trace-1.jsonl", "trace-2.jsonl", "mcp.jsonl", "tui.jsonl"]:
        (run / name).write_text(target.read(name), encoding="utf-8")
    assert traces["session"]["calls_during_resize"] == 0, traces["session"]
    summary = {"ssh_host": args.ssh_host, "remote_run": str(target.directory) if args.ssh_host else None,
               "elapsed_s": time.monotonic() - started, "mcp": mcp, "checks": checks,
               "ordered_ids_equal": {"terminal_receipt": True, "mcp_receipt_in_terminal": True},
               "reopen": reopen, "traces": traces}
    (run / "result.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Passed the service PTY walkthrough. Evidence at {run}")


if __name__ == "__main__":
    main()
