"""Compute field distributions and drill counts from archive occurrences."""

import argparse
import array
import fnmatch
import hashlib
import json
import re
import time
import zipfile
from pathlib import Path

if __package__:
    from .oracle_sets import LINE_BITS, record_id
    from .oracle_buckets import leading_time
else:
    from oracle_sets import LINE_BITS, record_id
    from oracle_buckets import leading_time


# --- Triager task 3.1: field, time and record views -------------------------------------
#
# `python oracle.py facets --zip fixture.zip --out facets.json` reads every accepted
# occurrence (not only the first of each text), attributes it to its original by text,
# and computes what the fields, histogram and drill views of the service state: for
# every projected field the occurrences and distinct originals with a value, missing
# and beyond the retained limit (the first `MAX_VALUES` values in read order), the
# first page of values, the occurrences by archive entry (the no-time alternative: the
# fixture's records carry no timestamp), the drills the scale leg makes and the
# occurrences of one repeated original. A field's value is the `key=value` token of the
# record split at spaces, which is what Splunk's automatic extraction gives on the
# fixture's records; nothing of the product is imported.

FIELDS = ("event", "host", "src", "svc", "user")
RESCAN_FIELD = "status"
MAX_VALUES = 10_000
MAX_VALUE_BYTES = 256
PAGE = 25
NUMBER = re.compile(r"^[+-]?(\d+\.?\d*([eE][+-]?\d+)?|\.\d+([eE][+-]?\d+)?)$")


def tokens(text: str) -> dict:
    found = {}
    for part in text.split(" "):
        key, sep, value = part.partition("=")
        if sep and value and key not in found:
            found[key] = value
    return found


def read_occurrences(path: Path, patterns, max_record_bytes: int, times=None):
    """Every accepted occurrence: the original it repeats (by first position order) and
    its entry, with the values of every field per original, interned per field in read
    order up to `MAX_VALUES` (`-1` missing, `-2` beyond the limit, `-3` too long)."""
    index = {}
    first = array.array("Q")
    count = array.array("L")
    occ_original = array.array("L")
    occ_entry = array.array("H")
    names = {}
    fields = (*FIELDS, RESCAN_FIELD)
    ids = {field: {} for field in fields}
    values_of = {field: array.array("l") for field in fields}
    report = {"records": 0, "accepted_occurrences": 0}
    with zipfile.ZipFile(path) as archive:
        for entry, info in enumerate(archive.infolist()):
            name = info.filename
            if info.is_dir() or not any(fnmatch.fnmatchcase(name, p) for p in patterns):
                continue
            with archive.open(info) as member:
                head = member.read(8192)
            text_head = b"\0" not in head
            if text_head:
                try:
                    head.decode("utf-8")
                except UnicodeDecodeError as error:
                    text_head = error.start >= len(head) - 3 and len(head) == 8192
            if not text_head:
                continue
            names[entry] = name
            with archive.open(info) as member:
                for number, raw in enumerate(member, start=1):
                    report["records"] += 1
                    line = raw[:-1] if raw.endswith(b"\n") else raw
                    if line.endswith(b"\r"):
                        line = line[:-1]
                    if not line or len(line) > max_record_bytes:
                        continue
                    try:
                        text = line.decode("utf-8")
                    except UnicodeDecodeError:
                        continue
                    report["accepted_occurrences"] += 1
                    digest = hashlib.blake2b(line, digest_size=16).digest()
                    at = index.get(digest)
                    if at is None:
                        at = len(first)
                        index[digest] = at
                        first.append(entry << LINE_BITS | number)
                        count.append(0)
                        found = tokens(text)
                        for field in fields:
                            value = found.get(field)
                            if value is None:
                                code = -1
                            elif len(value.encode()) > MAX_VALUE_BYTES:
                                code = -3
                            elif value in ids[field]:
                                code = ids[field][value]
                            elif len(ids[field]) < MAX_VALUES:
                                code = ids[field][value] = len(ids[field])
                            else:
                                code = -2
                            values_of[field].append(code)
                        if times is not None:
                            times.append(leading_time(text))
                    count[at] += 1
                    occ_original.append(at)
                    occ_entry.append(entry)
    del index
    report["distinct_originals"] = len(first)
    return first, count, occ_original, occ_entry, names, ids, values_of, report


def pair(originals, occurrences):
    return {"distinct_originals": originals, "occurrences": occurrences}


def facets_main(argv) -> int:
    parser = argparse.ArgumentParser(prog="oracle.py facets")
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--entry", action="append", default=None)
    parser.add_argument("--max-record-bytes", type=int, default=4096)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    patterns = args.entry or ["*.log"]
    started = time.monotonic()
    first, count, occ_original, occ_entry, names, ids, values_of, report = read_occurrences(
        args.zip, patterns, args.max_record_bytes)
    size = len(first)
    total = len(occ_original)
    value_text = {field: {code: value for value, code in ids[field].items()} for field in ids}

    def summary(field, members=None):
        """The fields-view figures of `field` over the originals `members` (all)."""
        codes = values_of[field]
        with_value = missing = invalid = overflow = number = string = (0, 0)
        seen = set()

        def add(sum_, original):
            return sum_[0] + 1, sum_[1] + count[original]

        for original in range(size) if members is None else members:
            code = codes[original]
            if code == -1:
                missing = add(missing, original)
            elif code == -3:
                invalid = add(invalid, original)
            else:
                with_value = add(with_value, original)
                if code == -2:
                    overflow = add(overflow, original)
                else:
                    seen.add(code)
                    if NUMBER.match(value_text[field][code].strip()):
                        number = add(number, original)
                    else:
                        string = add(string, original)
        return {"with_value": pair(*with_value), "missing": pair(*missing),
                "invalid": pair(*invalid), "overflow": pair(*overflow),
                "types": {"number": pair(*number), "string": pair(*string)},
                "distinct_values": len(seen), "exact": overflow[1] == 0}

    def first_page(field, members=None, occurrences_of=None):
        """The first page of values: most occurrences first, then value ascending. A
        text-derived value is the same for every occurrence of an original, so an
        original counts once with all its counted occurrences."""
        codes = values_of[field]
        per = {}
        for original in range(size) if members is None else members:
            code = codes[original]
            if code < 0:
                continue
            counted = count[original] if occurrences_of is None else occurrences_of[original]
            originals, occurrences = per.get(code, (0, 0))
            per[code] = (originals + 1, occurrences + counted)
        ranked = sorted(per.items(), key=lambda item: (-item[1][1], value_text[field][item[0]]))
        return {"values_total": len(per),
                "rows": [{"value": value_text[field][code], **pair(*figures)}
                         for code, figures in ranked[:PAGE]]}

    # The snapshot: every field, the first pages and the entries.
    out = {
        "source": {"zip": args.zip.name, "entries": patterns,
                   "max_record_bytes": args.max_record_bytes},
        "counts": {**report, "occurrences": total},
        "fields": {field: summary(field) for field in FIELDS},
        "pages": {field: first_page(field) for field in FIELDS},
    }
    entries_seen = {}
    last_entry = array.array("h", [-1]) * size
    for at, original in enumerate(occ_original):
        entry = occ_entry[at]
        figures = entries_seen.setdefault(entry, [0, 0])
        figures[1] += 1
        if last_entry[original] != entry:
            last_entry[original] = entry
            figures[0] += 1
    out["entries"] = [{"entry": names[entry], "entry_index": entry, **pair(*entries_seen[entry])}
                      for entry in sorted(entries_seen)]
    out["source_field"] = {"distinct_values": len(entries_seen)}

    # Drill 1: the occurrences of one entry, the time bin of the fixture.
    day = next(entry for entry, name in names.items() if name == "logs/day-03.log")
    in_day = array.array("L", [0]) * size
    for at, original in enumerate(occ_original):
        if occ_entry[at] == day:
            in_day[original] += 1
    members = [original for original in range(size) if in_day[original]]
    out["drill_day"] = {
        "entry": "logs/day-03.log",
        "counts_in": len(members),
        "occurrence_counts_in": sum(count[original] for original in members),
        "matching_in": sum(in_day[original] for original in members),
        "matching_parent": total,
        "user_page": first_page("user", members, in_day),
        "user_summary_counted": pair(len(members), sum(in_day[o] for o in members)),
    }
    # Drill 2, below it: the most frequent user of the day.
    top_user = out["drill_day"]["user_page"]["rows"][0]["value"]
    code = ids["user"][top_user]
    nested = [original for original in members if values_of["user"][original] == code]
    out["drill_day_user"] = {
        "user": top_user,
        "counts_in": len(nested),
        "counts_parent": len(members),
        "matching_in": sum(in_day[original] for original in nested),
        "matching_parent": out["drill_day"]["matching_in"],
    }
    # Drill 3: a host of the snapshot.
    host = ids["host"]["h042"]
    hosted = [original for original in range(size) if values_of["host"][original] == host]
    out["drill_host"] = {"host": "h042", "counts_in": len(hosted),
                         "matching_in": sum(count[original] for original in hosted)}
    # The evidence of one repeated original of the day: every occurrence by position.
    repeated = next(original for original in members if count[original] >= 3
                    and in_day[original] < count[original])
    positions = []
    for at, original in enumerate(occ_original):
        if original == repeated:
            positions.append(occ_entry[at])
    out["evidence"] = {"id": record_id(first[repeated]), "total": count[repeated],
                       "in_view": in_day[repeated],
                       "entries": [names[entry] for entry in positions]}
    # The re-scan: the field the first projection does not declare.
    out["rescan"] = {"field": RESCAN_FIELD, "summary": summary(RESCAN_FIELD),
                     "page": first_page(RESCAN_FIELD)}
    out["oracle_seconds"] = round(time.monotonic() - started, 1)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"counts": out["counts"], "drill_day": {
        key: out["drill_day"][key] for key in ("counts_in", "matching_in")},
        "seconds": out["oracle_seconds"]}))
    return 0
