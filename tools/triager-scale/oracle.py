"""Compute the expected results of the triager scale gate without the product.

Reads the fixture archive with Python's `zipfile`, splits and judges its lines as
`.kiro/specs/triager/performance.md` and the archive reader's documentation state
them, deduplicates the texts, and derives every count the scale run compares:
accepted and skipped records, distinct originals, the membership of the filter sets,
the membership file that stands in for C with its unknown states, the eight regions
of A, B and C with the unknown combinations, the reductions D = A - B, E = D and C
within D and "what C missed", their ordered record IDs, and the digest (`revision`)
the service states for each membership. Triager task 2.2 adds the final allocation of
one budget (`BUDGET`) over the candidate D ∩ C: the record IDs of its slots in order
with their pool, and the counts of every pool and of the deferrals in originals and
occurrences.

A is a score rule. The scores are not recomputed here: they are read from the parts
the existing command `l2d baseline score` wrote (`--scores`), and the top-k rule with
its tie rule, the threshold rule, the ranks and everything composed from A are
computed here from those scores. Without `--scores` everything that needs A is left
out.

    uv run --no-project --with-requirements requirements.txt python oracle.py \\
        --zip fixture.zip --membership membership-c.jsonl --scores scored --out oracle.json

`polars` is used for one thing: reading the Parquet parts of `--scores`.

This file imports nothing of `generate.py` and nothing of the product.
"""

import argparse
import array
import bisect
import calendar
import fnmatch
import hashlib
import json
import math
import re
import struct
import sys
import time
import zipfile
from pathlib import Path

if __package__:
    from .oracle_sets import (
        ABSTAINED, ALLOCATION_SEED, BUDGET, IN, LINE_BITS, LITERAL, MASK, OUT, REGEX, UNKNOWN,
        allocation, as_f32, audit_key, both, either, negate, ordered, read_archive,
        read_membership, read_scores, record_id, regions, row_of, selection, state, tally,
        view,
    )
    from .oracle_facets import (
        FIELDS, MAX_VALUES, MAX_VALUE_BYTES, NUMBER, PAGE, RESCAN_FIELD, facets_main, pair,
        read_occurrences, tokens,
    )
    from .oracle_buckets import (
        DATED, ENTRY_DAY, STAMP, TIME_INVALID, TIME_MISSING, WIDTHS, auto_width, histogram,
        iso, leading_time,
    )
else:
    from oracle_sets import (
        ABSTAINED, ALLOCATION_SEED, BUDGET, IN, LINE_BITS, LITERAL, MASK, OUT, REGEX, UNKNOWN,
        allocation, as_f32, audit_key, both, either, negate, ordered, read_archive,
        read_membership, read_scores, record_id, regions, row_of, selection, state, tally,
        view,
    )
    from oracle_facets import (
        FIELDS, MAX_VALUES, MAX_VALUE_BYTES, NUMBER, PAGE, RESCAN_FIELD, facets_main, pair,
        read_occurrences, tokens,
    )
    from oracle_buckets import (
        DATED, ENTRY_DAY, STAMP, TIME_INVALID, TIME_MISSING, WIDTHS, auto_width, histogram,
        iso, leading_time,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--membership", required=True, type=Path)
    parser.add_argument("--entry", action="append", default=None)
    parser.add_argument("--max-record-bytes", type=int, default=4096)
    parser.add_argument("--scores", type=Path, help="work directory of `l2d baseline score`")
    parser.add_argument("--top-k", type=int, default=5000)
    parser.add_argument("--threshold-rank", type=int, default=20000)
    parser.add_argument("--top-k-within-b", type=int, default=500)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    patterns = args.entry or ["*.log"]
    started = time.monotonic()

    first, count, flags, report = read_archive(args.zip, patterns, args.max_record_bytes)
    if any(first[at] >= first[at + 1] for at in range(len(first) - 1)):
        raise SystemExit("the first positions are not in order of first occurrence")
    size = len(first)
    occurrences_total = sum(count)
    sets = {
        "b": bytearray(flag & 1 for flag in flags),
        "b_regex": bytearray(flag >> 1 & 1 for flag in flags),
        "b_literal": bytearray(flag >> 2 & 1 for flag in flags),
        "c": read_membership(args.membership, first),
    }
    parents = {name: None for name in sets}
    oracle = {
        "source": {"zip": args.zip.name, "entries": patterns,
                   "max_record_bytes": args.max_record_bytes,
                   "sha256": hashlib.file_digest(args.zip.open("rb"), "sha256").hexdigest()},
        "counts": report,
        "occurrences": occurrences_total,
        "filters": {"b": {"syntax": "glob", "query": "*login*"},
                    "b_regex": {"syntax": "regex", "query": REGEX},
                    "b_literal": {"syntax": "literal", "query": LITERAL}},
        "snapshot_first": {"listed": min(size, 2500),
                           "sha256": hashlib.sha256("".join(
                               record_id(first[row]) + "\n" for row in range(min(size, 2500))
                           ).encode()).hexdigest()},
    }
    # C within B: what the same membership gives inside a population.
    sets["c_in_b"] = selection(sets["c"], sets["b"])
    parents["c_in_b"] = sets["b"]

    if args.scores:
        scores = read_scores(args.scores, first)
        finite = [row for row in range(size) if math.isfinite(scores[row])]
        ranked = sorted(finite, key=lambda row: (-scores[row], first[row]))
        rank = {row: place + 1 for place, row in enumerate(ranked[: 4 * args.threshold_rank])}
        base = bytearray(OUT if math.isfinite(scores[row]) else UNKNOWN for row in range(size))
        top = bytearray(base)
        for row in ranked[: args.top_k]:
            top[row] = IN
        threshold = scores[ranked[min(args.threshold_rank, len(ranked)) - 1]]
        above = bytearray(base)
        for row in ranked:
            if scores[row] < threshold:
                break
            above[row] = IN
        sets["a"], parents["a"] = top, None
        sets["a_threshold"], parents["a_threshold"] = above, None
        # The top-k of the same scorer among the members of B.
        within = [row for row in ranked if sets["b"][row] == IN]
        a_in_b = bytearray(
            (OUT if math.isfinite(scores[row]) else UNKNOWN) if sets["b"][row] == IN else UNKNOWN
            for row in range(size)
        )
        for row in within[: args.top_k_within_b]:
            a_in_b[row] = IN
        sets["a_in_b"], parents["a_in_b"] = a_in_b, sets["b"]
        # The reductions.
        a, b, c = sets["a"], sets["b"], sets["c"]
        sets["d"] = view(bytearray(both(x, negate(y)) for x, y in zip(a, b)), None)
        parents["d"] = None
        sets["e"] = view(
            bytearray(both(state(x), state(y)) for x, y in zip(sets["d"], c)), sets["d"]
        )
        parents["e"] = sets["d"]
        sets["m"] = view(
            bytearray(both(either(x, y), negate(state(z))) for x, y, z in zip(a, b, c)), None
        )
        parents["m"] = None
        sets["g"] = view(
            bytearray(both(x, y) for x, y in zip(sets["a_threshold"], sets["b_regex"])), None
        )
        parents["g"] = None
        oracle["score_rules"] = {
            "top_k": args.top_k, "threshold": threshold, "threshold_rank": args.threshold_rank,
            "top_k_within_b": args.top_k_within_b, "scored": len(finite),
            "distinct_scores": len({scores[row] for row in finite}),
        }
        oracle["regions"] = {
            "snapshot_abc": regions(["a", "b", "c"], sets, None, count),
            "d_c": regions(["c"], sets, sets["d"], count),
        }
        members = [row for row in range(size) if sets["d"][row] == IN]
        picks = sorted({members[0], members[len(members) // 2], members[-1]})
        oracle["evidence"] = [
            {"id": record_id(first[row]), "occurrences": count[row], "score": scores[row],
             "rank": rank[row], "ranked_among": len(finite),
             "membership": {name: ("out", "in", "not_evaluated")[state(sets[name][row])]
                            for name in ("a", "b", "c")}}
            for row in picks
        ]
        oracle["ordered"] = {name: ordered(sets[name], first)
                             for name in ("a", "d", "e", "m", "a_in_b", "g")}
        # The allocation of one budget over D and C: the final set, ordered by slot.
        oracle["allocation"], sets["f"] = allocation(sets, scores, first, count)
        parents["f"] = None
    oracle.setdefault("ordered", {})["b_first"] = ordered(sets["b"], first, 2500)
    oracle["ordered"]["c"] = ordered(sets["c"], first)
    oracle["sets"] = {
        name: tally(codes, parents[name], first, count) for name, codes in sets.items()
    }
    oracle["oracle_seconds"] = round(time.monotonic() - started, 1)
    args.out.write_text(json.dumps(oracle, indent=1) + "\n")
    summary = {name: found["counts"] for name, found in oracle["sets"].items()}
    print(json.dumps({"counts": {key: report[key] for key in (
        "records", "accepted_occurrences", "skipped_records", "distinct_originals",
        "entries_read", "entries_excluded", "entries_unsupported")}, "sets": summary}))
    return 0


def time_main(argv) -> int:
    parser = argparse.ArgumentParser(prog="oracle.py time")
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--entry", action="append", default=None)
    parser.add_argument("--max-record-bytes", type=int, default=4096)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    patterns = args.entry or ["*.log"]
    started = time.monotonic()
    times = array.array("q")
    first, count, occ_original, occ_entry, names, ids, values_of, report = read_occurrences(
        args.zip, patterns, args.max_record_bytes, times)
    size = len(first)
    total = len(occ_original)
    user_text = {code: value for value, code in ids["user"].items()}
    every = range(size)

    def classes(selected):
        figures = {"with_time": [0, 0], "missing_time": [0, 0], "invalid_time": [0, 0]}
        for o in selected:
            when = times[o]
            name = ("missing_time" if when == TIME_MISSING
                    else "invalid_time" if when == TIME_INVALID else "with_time")
            figures[name][0] += 1
            figures[name][1] += count[o]
        return {name: pair(*value) for name, value in figures.items()}

    valid = [times[o] for o in every if times[o] > TIME_INVALID]
    width = auto_width(min(valid), max(valid))
    del valid
    out = {"source": {"zip": args.zip.name, "entries": patterns,
                      "max_record_bytes": args.max_record_bytes},
           "counts": {**report, "occurrences": total},
           "text": {"auto": histogram(times, count, every, width),
                    "day": histogram(times, count, every, 86_400), **classes(every)}}
    # The bucket drill: the bucket of the automatic width with the most occurrences, the
    # earliest of them; then the most frequent user in it, and the records without time.
    buckets = out["text"]["auto"]["buckets"]
    chosen = max(range(len(buckets)), key=lambda at: (buckets[at]["occurrences"], -at))
    start = calendar.timegm(time.strptime(buckets[chosen]["start"], "%Y-%m-%dT%H:%M:%SZ"))
    end = start + width
    inside = [o for o in every if start <= times[o] < end]
    per_user = {}
    for o in inside:
        code = values_of["user"][o]
        if code >= 0:
            originals, occurrences = per_user.get(code, (0, 0))
            per_user[code] = (originals + 1, occurrences + count[o])
    ranked = sorted(per_user.items(), key=lambda item: (-item[1][1], user_text[item[0]]))
    top_code = ranked[0][0]
    nested = [o for o in inside if values_of["user"][o] == top_code]
    untimed = [o for o in every if times[o] <= TIME_INVALID]
    inside_occurrences = sum(count[o] for o in inside)
    out["drill_bucket"] = {
        "start": iso(start), "end": iso(end), "counts_in": len(inside),
        "occurrence_counts_in": inside_occurrences,
        "matching_in": inside_occurrences, "matching_parent": total,
        "hourly": histogram(times, count, inside, 3_600)["buckets"],
        "user_page": [{"value": user_text[code], **pair(*figures)}
                      for code, figures in ranked[:PAGE]],
    }
    out["drill_bucket_user"] = {"user": user_text[top_code], "counts_in": len(nested),
                                "counts_parent": len(inside),
                                "matching_in": sum(count[o] for o in nested),
                                "matching_parent": inside_occurrences}
    out["drill_no_time"] = {"counts_in": len(untimed),
                            "matching_in": sum(count[o] for o in untimed)}
    # The entries' days: a time of every occurrence, so a repeated original falls on
    # several days. Every dated entry is one day, so a day's figures are its entry's.
    day_of = {}
    for entry, name in names.items():
        found = ENTRY_DAY.search(name)
        day_of[entry] = (calendar.timegm((*(int(part) for part in found.groups()), 0, 0, 0))
                         if found else TIME_MISSING)
    per_entry = {entry: [0, 0] for entry in names}
    last = array.array("h", [-1]) * size
    days_seen = array.array("B", [0]) * size
    for at in range(total):
        o, entry = occ_original[at], occ_entry[at]
        figures = per_entry[entry]
        figures[1] += 1
        if last[o] != entry:
            last[o] = entry
            figures[0] += 1
            if day_of[entry] != TIME_MISSING and days_seen[o] < 255:
                days_seen[o] += 1
    dated = sorted(entry for entry in names if day_of[entry] != TIME_MISSING)
    low, high = day_of[dated[0]], day_of[dated[-1]]
    days = {"bucket_seconds": 86_400,
            "range": {"start": iso(low), "end": iso(high + 86_400)},
            "buckets": []}
    for day in range(low, high + 86_400, 86_400):
        entry = next((e for e in dated if day_of[e] == day), None)
        figures = per_entry[entry] if entry is not None else [0, 0]
        days["buckets"].append({"start": iso(day), **pair(*figures)})
    late = [entry for entry in names if day_of[entry] == TIME_MISSING]
    days["missing_time"] = pair(sum(per_entry[e][0] for e in late),
                                sum(per_entry[e][1] for e in late))
    # Entries are read in order and each dated one is its own day, so an original read
    # from two dated entries is on two days.
    days["originals_on_several_days"] = sum(1 for o in every if days_seen[o] >= 2)
    # What a day histogram counts beyond the originals with a day: one more for every
    # further day an original is read on.
    days["extra_day_counts"] = sum(days_seen[o] - 1 for o in every if days_seen[o] >= 2)
    out["entry_days"] = days
    # The day drill: the busiest day, its occurrences and their distinct originals.
    rows = days["buckets"]
    busiest = max(range(len(rows)), key=lambda at: (rows[at]["occurrences"], -at))
    entry = next(e for e in dated if iso(day_of[e]) == rows[busiest]["start"])
    members = {occ_original[at] for at in range(total) if occ_entry[at] == entry}
    out["drill_day"] = {"start": rows[busiest]["start"],
                        "end": iso(day_of[entry] + 86_400),
                        "counts_in": len(members), "matching_in": rows[busiest]["occurrences"],
                        "occurrence_counts_in": sum(count[o] for o in members)}
    out["oracle_seconds"] = round(time.monotonic() - started, 1)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"counts": out["counts"], "auto_width": width,
                      "text_classes": {key: out["text"][key] for key in
                                       ("with_time", "missing_time", "invalid_time")},
                      "drill_bucket": out["drill_bucket"]["counts_in"],
                      "several_days": days["originals_on_several_days"],
                      "seconds": out["oracle_seconds"]}))
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "facets":
        sys.exit(facets_main(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "time":
        sys.exit(time_main(sys.argv[2:]))
    sys.exit(main())
