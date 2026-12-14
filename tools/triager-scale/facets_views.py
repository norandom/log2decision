"""Check warm field and time views and projection rescans."""

import time
from pathlib import Path
from run import WORK_COUNTERS, Failed, check, harness_hashes, sha256_of


FIELDS = ("event", "host", "src", "svc", "user")
# The 1.3 fixture: five fields and the leading timestamp, which its records do not have.
PROJECTIONS = {"fields": [{"name": name, "from": "kv"} for name in FIELDS],
               "time": {"from": "text"}}
# The timestamped fixture: its leading timestamps, and, as another snapshot of it, the
# days its entries are named by.
STAMPED = {"fields": [{"name": "user", "from": "kv"}], "time": {"from": "text"}}
DAYS = {"time": {"from": "entry", "capture": r"(\d{4}-\d{2}-\d{2})\.log$", "format": "date"}}
DAY = "logs/day-03.log"


def facets_hashes() -> dict:
    here = Path(__file__).resolve().parent
    hashes = harness_hashes()
    for name in ("facets.py", "facets_views.py"):
        hashes[name] = sha256_of(here / name)
    return hashes


def pair(value):
    return {"distinct_originals": value["distinct_originals"], "occurrences": value["occurrences"]}


def field_of(summary, name):
    for field in summary["fields"]:
        if field["field"] == name:
            return field
    raise Failed(f"no field {name} in the fields view")


def rows_of(page):
    return [{"value": row["value"], **pair(row)} for row in page["field"]["values"]]


def counters(server, snapshot):
    activity = server.overview(snapshot)["activity"]
    return {name: activity[name] for name in WORK_COUNTERS}


def buckets_of(time):
    return [{"start": row["start"], **pair(row)} for row in time["buckets"]]


def warm(server, snapshot, oracle, timings, stamped, days, time_oracle):
    """The warm facet/time leg: at least 30 interactions over three snapshots, all
    checked. `snapshot` is the 1.3 fixture (a declared timestamp missing everywhere),
    `stamped` the timestamped fixture with the records' leading time and `days` the
    same archive with the entries' days as the time of every occurrence."""
    phase = {"round": 0}

    def timed(kind, name, arguments, label):
        payload = server.ok(name, arguments, label)
        timings.setdefault(kind, []).append(server.last["ms_to_result"])
        return payload

    def inspect(handle, view, label, **extra):
        return timed("view", "triager_inspect",
                     {"v": 1, "handle": handle, "view": view, **extra}, label)

    def drill(handle, action, label):
        # The first round makes every view; later rounds name views that exist.
        kind = "drill_fresh" if phase["round"] == 0 else "drill_replay"
        return timed(kind, "triager_refine", {"v": 1, "set": handle, "action": action}, label)

    def time_leg():
        """The histogram, bucket, nested field and no-time drills of the timestamped
        fixture, and the entries' days."""
        text = time_oracle["text"]
        auto = inspect(stamped, "histogram", "time histogram")
        check(auto["status"], "ready", "time histogram status")
        time = auto["time"]
        check(time["bucket_seconds"], text["auto"]["bucket_seconds"], "automatic width")
        check(time["range"], text["auto"]["range"], "range")
        check(time["observed"], text["auto"]["observed"], "observed")
        check(buckets_of(time), text["auto"]["buckets"], "buckets")
        for part in ("with_time", "missing_time", "invalid_time"):
            check(pair(time[part]), text[part], part)
        daily = inspect(stamped, "histogram", "time histogram day", bucket_seconds=86_400)
        check(buckets_of(daily["time"]), text["day"]["buckets"], "day buckets")
        expected = time_oracle["drill_bucket"]
        bucket = drill(stamped, {"kind": "time", "start": expected["start"],
                                 "end": expected["end"]}, "drill bucket")
        check(bucket["counts"]["in"], expected["counts_in"], "bucket in")
        check(bucket["occurrence_counts"]["in"], expected["occurrence_counts_in"],
              "bucket occurrences")
        check(bucket["matching_occurrences"]["in"], expected["matching_in"], "bucket matching")
        check(bucket["matching_occurrences"]["parent"], expected["matching_parent"],
              "bucket parent")
        hourly = inspect(bucket["view"], "histogram", "bucket hourly", bucket_seconds=3_600)
        check(buckets_of(hourly["time"]), expected["hourly"], "hourly buckets of the bucket")
        users = inspect(bucket["view"], "fields", "bucket values user", field="user")
        check(rows_of(users), expected["user_page"], "user page of the bucket")
        expected = time_oracle["drill_bucket_user"]
        nested = drill(bucket["view"], {"kind": "field", "field": "user",
                                        "value": expected["user"]}, "drill bucket user")
        check(nested["counts"]["in"], expected["counts_in"], "bucket user in")
        check(nested["counts"]["parent"], expected["counts_parent"], "bucket user parent")
        check(nested["matching_occurrences"]["in"], expected["matching_in"], "bucket user matching")
        check(nested["matching_occurrences"]["parent"], expected["matching_parent"],
              "bucket user matching parent")
        untimed = drill(stamped, {"kind": "time", "no_time": True}, "drill no time")
        check(untimed["counts"]["in"], time_oracle["drill_no_time"]["counts_in"], "no time in")
        check(untimed["matching_occurrences"]["in"], time_oracle["drill_no_time"]["matching_in"],
              "no time matching")
        # The entries' days: a repeated original falls on several days.
        expected = time_oracle["entry_days"]
        entry_days = inspect(days, "histogram", "days histogram", bucket_seconds=86_400)
        check(entry_days["time"]["range"], expected["range"], "days range")
        check(buckets_of(entry_days["time"]), expected["buckets"], "days buckets")
        check(pair(entry_days["time"]["missing_time"]), expected["missing_time"], "days missing")
        spread = sum(row["distinct_originals"] for row in entry_days["time"]["buckets"])
        if spread - entry_days["time"]["with_time"]["distinct_originals"] != expected[
                "extra_day_counts"]:
            # The originals read on several days are counted once a day.
            raise Failed(f"day buckets count {spread} originals and "
                         f"{entry_days['time']['with_time']['distinct_originals']} have a day; "
                         f"{expected['extra_day_counts']} more days are expected")
        expected = time_oracle["drill_day"]
        day = drill(days, {"kind": "time", "start": expected["start"], "end": expected["end"]},
                    "drill entry day")
        check(day["counts"]["in"], expected["counts_in"], "entry day in")
        check(day["matching_occurrences"]["in"], expected["matching_in"], "entry day matching")
        check(day["occurrence_counts"]["in"], expected["occurrence_counts_in"],
              "entry day occurrences")
        return bucket["view"]

    before = counters(server, snapshot or stamped)
    checked = []
    bucket_view = None
    for round_ in range(3):
        phase["round"] = round_
        if stamped is not None:
            bucket_view = time_leg()
        if snapshot is None:
            checked.append(round_)
            continue
        summary = inspect(snapshot, "fields", "fields")
        check(pair(summary["population"]["counted"]),
              {"distinct_originals": oracle["counts"]["distinct_originals"],
               "occurrences": oracle["counts"]["occurrences"]}, "fields counted")
        for name in FIELDS:
            field, expected = field_of(summary, name), oracle["fields"][name]
            for part in ("with_value", "missing", "invalid", "overflow"):
                check(pair(field[part]), expected[part], f"{name} {part}")
            check(pair(field["types"]["number"]), expected["types"]["number"], f"{name} numbers")
            check(field["distinct_values"]["count"], expected["distinct_values"], f"{name} distinct")
            check(field["distinct_values"]["exact"], expected["exact"], f"{name} exact")
        check(field_of(summary, "source")["distinct_values"]["count"],
              oracle["source_field"]["distinct_values"], "source distinct")
        for name in ("user", "host", "src"):
            page = inspect(snapshot, "fields", f"values {name}", field=name)
            check(rows_of(page), oracle["pages"][name]["rows"], f"{name} page")
            check(page["page"]["values_total"], oracle["pages"][name]["values_total"],
                  f"{name} values")
        # A second page through the cursor.
        first = inspect(snapshot, "fields", "values user p1", field="user", limit=10)
        second = inspect(snapshot, "fields", "values user p2", field="user", limit=10,
                         cursor=first["page"]["next_cursor"])
        check(rows_of(first) + rows_of(second), oracle["pages"]["user"]["rows"][:20],
              "user pages")
        histogram = inspect(snapshot, "histogram", "histogram", limit=100)
        check(histogram["status"], "time_unavailable", "histogram status")
        # The declared timestamp is missing on every occurrence of the 1.3 fixture.
        check(histogram["time"]["declared"]["from"], "text", "declared timestamp")
        check(pair(histogram["time"]["missing_time"]),
              {"distinct_originals": oracle["counts"]["distinct_originals"],
               "occurrences": oracle["counts"]["occurrences"]}, "missing everywhere")
        check([{"entry": row["entry"], "entry_index": row["entry_index"], **pair(row)}
               for row in histogram["alternative"]["rows"]], oracle["entries"],
              "entries alternative")
        # The time bin of the fixture: one entry.
        day = drill(snapshot, {"kind": "field", "field": "source", "value": DAY}, "drill day")
        expected = oracle["drill_day"]
        check(day["counts"]["in"], expected["counts_in"], "day in")
        check(day["occurrence_counts"]["in"], expected["occurrence_counts_in"], "day occurrences")
        check(day["matching_occurrences"]["in"], expected["matching_in"], "day matching")
        check(day["matching_occurrences"]["parent"], expected["matching_parent"], "day parent")
        users = inspect(day["view"], "fields", "day values user", field="user")
        check(rows_of(users), expected["user_page"]["rows"], "day user page")
        check(pair(users["population"]["counted"]), expected["user_summary_counted"], "day counted")
        day_histogram = inspect(day["view"], "histogram", "day histogram")
        check([row["entry"] for row in day_histogram["alternative"]["rows"]], [DAY],
              "day alternative")
        nested = drill(day["view"], {"kind": "field", "field": "user",
                                     "value": oracle["drill_day_user"]["user"]}, "drill user")
        expected = oracle["drill_day_user"]
        check(nested["counts"]["in"], expected["counts_in"], "nested in")
        check(nested["counts"]["parent"], expected["counts_parent"], "nested parent")
        check(nested["matching_occurrences"]["in"], expected["matching_in"], "nested matching")
        check(nested["matching_occurrences"]["parent"], expected["matching_parent"],
              "nested matching parent")
        host = drill(snapshot, {"kind": "field", "field": "host", "value": "h042"}, "drill host")
        check(host["counts"]["in"], oracle["drill_host"]["counts_in"], "host in")
        check(host["matching_occurrences"]["in"], oracle["drill_host"]["matching_in"],
              "host matching")
        records = inspect(day["view"], "records", "day records", limit=25)
        check(len(records["rows"]), 25, "a page of the day")
        evidence = inspect(day["view"], "evidence", "evidence", record=oracle["evidence"]["id"])
        listed = evidence["record"]["occurrence_list"]
        check(listed["total"], oracle["evidence"]["total"], "occurrences of the original")
        check(listed["in_view"], oracle["evidence"]["in_view"], "occurrences in the day")
        check([row["entry"] for row in listed["rows"]],
              oracle["evidence"]["entries"][:len(listed["rows"])], "occurrence entries")
        checked.append(round_)
    after = counters(server, snapshot or stamped)
    check(after, before, "work counters over the warm leg")
    if snapshot is None:
        return {"rounds": len(checked), "counters": after, "bucket": bucket_view}
    return {"rounds": len(checked), "counters": after,
            "views": day["view"], "nested": nested["view"]}


def rescan(server, snapshot, oracle, fixture, timings):
    """The explicit re-scan leg."""
    before = counters(server, snapshot)
    wanted = server.ok("triager_inspect", {"v": 1, "handle": snapshot, "view": "fields",
                                           "field": "status"}, "missing status")
    check(wanted["status"], "projection_missing", "status of a field not projected")
    check(wanted["missing"]["fields"], ["status"], "missing fields")
    check(wanted["missing"]["coverage"]["not_projected"], oracle["counts"]["occurrences"],
          "missing coverage")
    estimate = wanted["estimate"]
    check(estimate["records_to_scan"], oracle["counts"]["records"], "records to scan")
    check(estimate["occurrences_to_project"], oracle["counts"]["occurrences"], "occurrences")
    check(estimate["rows_scored"], 0, "no scoring")
    check(counters(server, snapshot), before, "asking scheduled nothing")
    started = time.perf_counter()
    rescanned = server.ok("triager_open", wanted["rescan"]["args"], "rescan")
    seconds = round(time.perf_counter() - started, 2)
    check(rescanned["cost"]["archive_scans"], 1, "one read")
    check(rescanned["cost"]["rows_scored"], 0, "no scoring in the re-scan")
    after = counters(server, snapshot)
    # A re-scan that ran again after committed tables were moved to disk for it (task
    # 3.4) states what its refused attempt counted; the server counts that too.
    refused = (rescanned["cost"].get("moved_to_disk") or {}).get("refused_attempt", {})
    # A read refused before it ends is at most the one read the re-scan is.
    if refused.get("archive_scans", 0) > 1:
        raise Failed(f"the refused attempt of the re-scan counted {refused}")
    check(after["archive_scans"], before["archive_scans"] + 1 + refused.get("archive_scans", 0),
          "the re-scan is one scan, beside a refused attempt")
    check(after["rows_scored"], before["rows_scored"], "nothing scored in the re-scan")
    status = server.ok("triager_inspect", {"v": 1, "handle": snapshot, "view": "fields",
                                           "field": "status"}, "values status")
    check(rows_of(status), oracle["rescan"]["page"]["rows"], "status values")
    check(pair(status["field"]["missing"]), oracle["rescan"]["summary"]["missing"],
          "status missing")
    again = server.ok("triager_open", wanted["rescan"]["args"], "rescan again")
    check(again["projection"], rescanned["projection"], "the same projection")
    check(counters(server, snapshot), after, "the same request scans nothing")
    # The declarations of the first projection are kept.
    users = server.ok("triager_inspect", {"v": 1, "handle": snapshot, "view": "fields",
                                          "field": "user"}, "values user after")
    check(rows_of(users), oracle["pages"]["user"]["rows"], "user page after the re-scan")
    # Another reader setting is another snapshot, which no projection supplies.
    other = server.ok("triager_open", {"v": 1, "source": {
        "ref": "fixture", "entries": ["*.log"], "max_record_bytes": 4000}}, "open other")
    if other["snapshot"] == snapshot:
        raise Failed("another reader setting gave the same snapshot")
    missing = server.ok("triager_inspect", {"v": 1, "handle": other["snapshot"],
                                            "view": "fields"}, "other fields")
    check(missing["status"], "projection_missing", "another snapshot has no projection")
    return {"seconds": seconds, "cost": rescanned["cost"], "projection": rescanned["projection"],
            "previous": rescanned["previous"], "estimate": estimate,
            "other_snapshot": other["snapshot"], "counters": counters(server, snapshot)}
