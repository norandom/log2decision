"""Drive the terminal workbench and reopen saved selections."""

import json
import queue
import re
import time

from service_mcp import BUDGET, open_call, recipe, sets_calls


def header(counts):
    return f"{counts['in']:,}/{counts['parent']:,} originals"


WORK = re.compile(r"work: scans ([\d,]+) · unpacked ([\d,]+) · scored ([\d,]+) · encoded ([\d,]+) · "
                  r"genai ([\d,]+) · excerpt bytes ([\d,]+)")


def drain(app, seconds):
    """Feeds what the terminal writes for `seconds` into the screen."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            chunk = app.pending.get(timeout=0.05)
        except queue.Empty:
            continue
        if chunk is None:
            return
        app.stream.feed(chunk)


def work(app):
    # A notice (such as a saved receipt) takes the status line; Esc in browse mode
    # would go back, so the counters are asked for and the screen is read after the
    # overview has been drawn.
    app.child.write("w")
    drain(app, 1.0 if not app.remote else 2.0)
    app.until(lambda screen: WORK.search(" ".join(screen.split())) is not None)
    match = WORK.search(" ".join(app.text().split()))
    names = ["archive_scans", "bytes_unpacked", "rows_scored", "rows_encoded", "genai_rows_submitted",
             "evidence_bytes_disclosed"]
    return {name: int(value.replace(",", "")) for name, value in zip(names, match.groups())}


def wait_for(app, text, seconds):
    """Waits up to `seconds` for `text`: for the steps whose cost grows with the
    archive (the recipe before the first view, an excerpt, a receipt)."""
    words = " ".join(text.split())
    deadline = time.monotonic() + seconds
    while words not in " ".join(app.text().split()):
        if time.monotonic() > deadline:
            raise AssertionError(f"Terminal did not show {text!r}:\n{app.text()}")
        try:
            chunk = app.pending.get(timeout=0.2)
        except queue.Empty:
            continue
        if chunk is None:
            raise AssertionError(f"The terminal ended before {text!r}:\n{app.text()}")
        app.stream.feed(chunk)


def busy(app):
    """Whether the status line shows a call or job still under way."""
    status = " ".join(app.text().splitlines()[-2:])
    return "Running " in status or "Working…" in status


def slow(app, keys, text, seconds=600, absent=None):
    """Presses `keys` and waits until `text` is on screen, `absent` is not (so a view
    really changed, not merely was drawn before the key took effect), and no call or
    job is under way."""
    words = " ".join(text.split())
    gone = " ".join(absent.split()) if absent else None
    app.child.write(keys)
    deadline = time.monotonic() + seconds
    while True:
        shown = " ".join(app.text().split())
        if words in shown and (gone is None or gone not in shown) and not busy(app):
            return
        if time.monotonic() > deadline:
            raise AssertionError(f"Terminal did not show {text!r} without {absent!r}:\n{app.text()}")
        try:
            chunk = app.pending.get(timeout=0.2)
        except queue.Empty:
            continue
        if chunk is None:
            raise AssertionError(f"The terminal ended before {text!r}:\n{app.text()}")
        app.stream.feed(chunk)


def press_until(app, key, text, most=8):
    """Presses `key` until `text` is on screen: PgDn moves 10 rows, and a page is
    fetched when the selection is already on the last row of the page."""
    words = " ".join(text.split())
    for _ in range(most):
        app.child.write(key)
        deadline = time.monotonic() + 0.8
        while time.monotonic() < deadline:
            try:
                chunk = app.pending.get(timeout=0.1)
            except Exception:
                chunk = ""
            if chunk is None:
                break
            if chunk:
                app.stream.feed(chunk)
            if words in " ".join(app.text().split()):
                return
    app.expect(text)


def sgr(button, column, row, release=False):
    return f"\x1b[<{button};{column + 1};{row + 1}{'m' if release else 'M'}"


def tui_leg(target, mcp, evidence, *, cancel):
    tui_recipe = target.write("tui.jsonl", recipe([open_call(mcp["timestamps"]),
                                                   *sets_calls(mcp["model"], mcp["top_k"])]))
    trace = target.path("trace-1.jsonl")
    checks = {}
    with target.tui(*target.l2d("tui", "--requests", str(tui_recipe), "--trace", str(trace),
                                *target.host_args())) as app:
        wait_for(app, "Regions of a b c", 3600)
        wait_for(app, "Results 1–", 600)
        slow(app, "1", header(mcp["d_counts"]), 600)
        app.expect("> a in · b out")
        (evidence / "tui-d.txt").write_text(app.text(), encoding="utf-8")
        before = work(app)
        # Resize both panes with the keyboard, shrink to 80×24 and widen again.
        for key in "]]][++-":
            app.child.write(key)
            time.sleep(0.15)
        app.resize(24, 80)
        app.expect("Results")
        app.expect(header(mcp["d_counts"]))
        (evidence / "tui-80x24.txt").write_text(app.text(), encoding="utf-8")
        checks["fits_80x24"] = all(len(line.rstrip()) <= 80 for line in app.text().splitlines())
        app.resize(36, 120)
        app.expect("Results")
        # Optional pointer drag of the fields pane's edge (38 columns after ]]][).
        time.sleep(0.3)
        body_row = 1 + 4 + 4 + 3
        app.child.write(sgr(0, 37, body_row) + sgr(32, 49, body_row) + sgr(0, 49, body_row, release=True))
        time.sleep(0.5)
        after = work(app)
        checks["work_unchanged_by_resize"] = before == after
        assert before == after, (before, after)
        checks["work_before_resize"] = before
        # The sibling C in inside D, its evidence and the excerpt read from the source.
        slow(app, "i", header(mcp["dc_counts"]), absent=header(mcp["d_counts"]))
        app.drive("\r", "Why it is here")
        slow(app, "x", "Excerpt (", 600)
        (evidence / "tui-evidence.txt").write_text(app.text(), encoding="utf-8")
        app.child.write("\x1b")
        time.sleep(0.2)
        slow(app, "b", header(mcp["d_counts"]), absent=header(mcp["dc_counts"]))
        # Warm drill-down: siblings of D and back, and paging, at least 30 interactions
        # over committed views (performance.md, "Warm analyst drill-down").
        warm = 0
        warm_start = work(app)
        checks["work_after_excerpt"] = warm_start
        for _ in range(5):
            slow(app, "i", header(mcp["dc_counts"]), absent=header(mcp["d_counts"]))
            slow(app, "b", header(mcp["d_counts"]), absent="> c in")
            slow(app, "u", "> c not evaluated", absent=header(mcp["d_counts"]))
            slow(app, "b", header(mcp["d_counts"]), absent="> c not evaluated")
            warm += 4
        total = mcp["d_counts"]["in"]
        pages = min(12, max(0, (total - 1) // 25))
        for page in range(1, pages + 1):
            press_until(app, "\x1b[6~", f"Results {page * 25 + 1:,}–")
            warm += 1
        for page in range(pages - 1, -1, -1):
            press_until(app, "\x1b[5~", f"Results {page * 25 + 1:,}–")
            warm += 1
        # A retained field value and a time bin, drilled and backed out of, inside the
        # same zero-work check (performance.md, "Warm analyst drill-down").
        app.child.write("\t\t")
        time.sleep(0.2)
        app.child.write("\x1b[B\x1b[B")
        slow(app, "\r", "values by occurrences", 120)
        slow(app, "\r", "> host = ", 600, absent=header(mcp["d_counts"]))
        (evidence / "tui-field.txt").write_text(app.text(), encoding="utf-8")
        slow(app, "b", header(mcp["d_counts"]), 120, absent="> host = ")
        app.child.write("\t")
        time.sleep(0.2)
        if mcp["timestamps"]:
            slow(app, "t", "Time buckets of", 120)
            slow(app, "\r", "> time 20", 600, absent=header(mcp["d_counts"]))
            (evidence / "tui-time.txt").write_text(app.text(), encoding="utf-8")
            slow(app, "b", header(mcp["d_counts"]), 120, absent="> time 20")
            warm += 1
        warm += 1
        checks["warm_interactions"] = warm
        after_warm = work(app)
        # Field values shown count as disclosed evidence (task 3.1); that is no archive,
        # scoring or model work, so it is recorded apart.
        work_keys = ["archive_scans", "bytes_unpacked", "rows_scored", "rows_encoded",
                     "genai_rows_submitted"]
        unchanged = all(after_warm[key] == warm_start[key] for key in work_keys)
        checks["work_unchanged_by_warm_drill"] = unchanged
        checks["evidence_bytes_disclosed_by_warm_drill"] = (
            after_warm["evidence_bytes_disclosed"] - warm_start["evidence_bytes_disclosed"])
        assert unchanged, (warm_start, after_warm)
        excerpt_scans = warm_start["archive_scans"] - after["archive_scans"]
        checks["excerpt_archive_scans"] = excerpt_scans
        assert excerpt_scans == 1, (after, warm_start)
        # Cancel a search while its job runs: nothing is committed, D stays.
        if cancel:
            app.child.write("/")
            app.child.write("*no such text in the fixture*")
            # The search runs as a job: wait for it to show as running, not to end.
            app.child.write("\r")
            wait_for(app, "Running search", 120)
            slow(app, "\x1b", "Cancelled search", 300)
            app.expect(header(mcp["d_counts"]))
            checks["cancelled_search"] = True
        # Allocate once with the MCP recipe's budget, then save.
        app.drive("f", "Allocate final work set")
        app.child.write("\x7f" * 10)
        app.child.write(" ".join(str(n) for n in BUDGET))
        slow(app, "\r", "Analyst work set", 600)
        app.expect("general #1")
        (evidence / "tui-final.txt").write_text(app.text(), encoding="utf-8")
        slow(app, "s", "Saved receipt", 600)
        found = re.search(r"Saved receipt (rcpt-[0-9a-f]+)", " ".join(app.text().split()))
        assert found, app.text()
        checks["tui_receipt"] = found.group(1)
        app.quit()
    checks["restored"] = True
    return checks, trace


def reopened(target, receipt):
    out, elapsed = target.run(*target.l2d("--json", "tui", "--receipt", receipt, *target.host_args()))
    summary = json.loads(out)
    return summary, elapsed


def reopen_leg(target, mcp, evidence):
    trace = target.path("trace-2.jsonl")
    with target.tui(*target.l2d("tui", "--receipt", mcp["receipt"], "--trace", str(trace),
                                *target.host_args())) as app:
        app.expect(f"Receipt {mcp['receipt']}"[:28])
        app.expect("general #1")
        start = work(app)
        app.drive("\r", "Why it is here")
        slow(app, "x", "Excerpt (", 600)
        app.child.write("\x1b")
        time.sleep(0.2)
        end = work(app)
        (evidence / "tui-reopened.txt").write_text(app.text(), encoding="utf-8")
        # Counts after filtering the reopened hunt: its retained originals are D's, so
        # a in · b out keeps all of them and c in inside it is MCP's D ∩ C.
        d_in, dc_in = mcp["d_counts"]["in"], mcp["dc_counts"]["in"]
        app.drive("b", "Regions of a b c")
        slow(app, "1", f"{d_in:,}/{d_in:,} originals", 120)
        slow(app, "i", f"{dc_in:,}/{d_in:,} originals", 120, absent=f"{d_in:,}/{d_in:,} originals")
        filtered = work(app)
        app.quit()
    return {"work_at_reopen": start, "work_after_excerpt": end, "work_after_filtering": filtered}, trace
