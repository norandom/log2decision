"""Read record timestamps and count occurrences in histogram buckets."""

import calendar
import re
import time


# --- Triager task 3.1, round 2: the timestamped fixture (`generate.py --timestamps`) ---
#
# `python oracle.py time --zip fixture.zip --out time.json` computes the histogram of
# the records' leading timestamps and of the entries' days, the drills of the scale leg
# and their counts in both units, from the archive alone. A record's timestamp is the
# leading `YYYY-MM-DDTHH:MM:SSZ` token; one that begins like a date and is not that is
# invalid (the generator writes `YYYY-MM-DD HH:MM:SS` without a zone), any other record
# has none. An entry's day is the `YYYY-MM-DD` of its name; `logs/late.log` has none.

TIME_MISSING = -(1 << 62)
TIME_INVALID = TIME_MISSING + 1
WIDTHS = (1, 60, 300, 900, 3_600, 21_600, 86_400, 604_800, 2_592_000, 31_536_000)
STAMP = re.compile(r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})Z(?: |$)")
DATED = re.compile(r"\d{4}-")
ENTRY_DAY = re.compile(r"(\d{4})-(\d{2})-(\d{2})\.log$")


def leading_time(text: str) -> int:
    if not DATED.match(text):
        return TIME_MISSING
    found = STAMP.match(text)
    if not found:
        return TIME_INVALID
    return calendar.timegm(tuple(int(part) for part in found.groups()))


def iso(seconds: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(seconds))


def histogram(times, count, selected, width):
    """Buckets of `width` over the originals `selected`: a timestamp read from the text
    is the same for every occurrence of an original, so an original falls in one bucket
    with all its occurrences."""
    valid = [o for o in selected if times[o] > TIME_INVALID]
    low = min(times[o] for o in valid)
    high = max(times[o] for o in valid)
    first = low // width * width
    buckets = high // width - low // width + 1
    originals = [0] * buckets
    occurrences = [0] * buckets
    for o in valid:
        at = (times[o] - first) // width
        originals[at] += 1
        occurrences[at] += count[o]
    return {"bucket_seconds": width,
            "range": {"start": iso(first), "end": iso(first + buckets * width)},
            "observed": {"earliest": iso(low), "latest": iso(high)},
            "buckets": [{"start": iso(first + at * width), "distinct_originals": originals[at],
                         "occurrences": occurrences[at]} for at in range(buckets)]}


def auto_width(low, high):
    return next(width for width in WIDTHS if high // width - low // width + 1 <= 100)
