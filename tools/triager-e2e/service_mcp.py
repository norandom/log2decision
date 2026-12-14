"""Drive the triager service over MCP on the local or SSH target."""

import json
from pathlib import Path
import shlex
import subprocess
import time
import run as pty


class ServiceTarget(pty.Target):
    """A local or SSH host with the binary, a project, a fixture and a run directory."""

    def __init__(self, binary, directory, project, fixture, ssh_host=None, ssh_config=None):
        super().__init__(binary, directory, ssh_host)
        self.project = project
        self.fixture = fixture
        self.ssh_config = ssh_config
        self.processes = 0

    def ssh(self, argv, *, pty=False):
        transport = ["-tt"] if pty else ["-T"]
        config = ["-F", str(self.ssh_config)] if self.ssh_config else []
        return ["ssh", *config, *transport, "-e", "none", "-o", "BatchMode=yes",
                "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10",
                "--", self.ssh_host, shlex.join(argv)]

    def path(self, *parts):
        return self.directory.joinpath(*parts)

    def write(self, name, text):
        path = self.path(name)
        if self.ssh_host is None:
            Path(path).write_text(text, encoding="utf-8", newline="\n")
        else:
            subprocess.run(self.ssh(["sh", "-c", 'cat > "$1"', "write", str(path)]),
                           input=text.encode("utf-8"), check=True, timeout=60)
        return path

    def read(self, name):
        return self.read_receipt(name).decode("utf-8")

    def host_args(self):
        self.processes += 1
        return ["--source", f"fixture={self.fixture / 'fixture.zip'}",
                "--membership", f"fixture-c={self.fixture / 'membership-c.jsonl'}",
                "--receipts", str(self.path("receipts")),
                "--work-dir", str(self.path(f"work-{self.processes}"))]

    def l2d(self, *args, memory="512MB"):
        return ["--project", str(self.project), "--memory-limit", memory, *args]

    def run(self, *args, timeout=3600):
        argv = self.command(*args)
        if self.ssh_host is not None:
            argv = [a for a in argv]
        started = time.monotonic()
        result = subprocess.run(argv, capture_output=True, timeout=timeout)
        elapsed = time.monotonic() - started
        if result.returncode != 0:
            raise AssertionError(f"{args[:6]} failed ({result.returncode}): "
                                 f"{result.stderr.decode('utf-8', 'replace')[-2000:]}")
        return result.stdout.decode("utf-8"), elapsed

    def tui(self, *args):
        argv = self.command(*args, pty=True)
        return pty.Workbench(argv, remote=self.ssh_host is not None)


def open_call(timestamps):
    projections = {"fields": [{"name": "host", "from": "kv"}, {"name": "user", "from": "kv"},
                              {"name": "event", "from": "kv"}]}
    if timestamps:
        projections["time"] = {"from": "text"}
    return {"tool": "triager_open", "args": {"v": 1, "source": {"ref": "fixture", "entries": ["*.log"]},
                                             "projections": projections},
            "bind": {"S": "snapshot"}}


def sets_calls(model, top_k):
    return [
        {"tool": "triager_select", "args": {"v": 1, "scope": "$S", "producer": {
            "kind": "score", "model": model, "top_k": top_k, "ties": "record_id_ascending"}},
         "bind": {"A": "set"}},
        {"tool": "triager_select", "args": {"v": 1, "scope": "$S", "producer": {
            "kind": "filter", "syntax": "glob", "query": "*login*"}}, "bind": {"B": "set"}},
        {"tool": "triager_select", "args": {"v": 1, "scope": "$S", "producer": {
            "kind": "membership", "ref": "fixture-c"}}, "bind": {"C": "set"}},
    ]


BUDGET = (18, 4, 2, 5)


def allocate_call():
    general, unfamiliar, audit, seed = BUDGET
    return {"tool": "triager_compose", "args": {
        "v": 1, "mode": "allocate", "snapshot": "$S", "sets": {"d": "$D", "c": "$C"},
        "expr": {"intersection": ["d", "c"]},
        "budget": {"total": general + unfamiliar + audit, "duplicate_rule": "first_pool_wins",
                   "shortfall": "leave_unfilled", "pools": [
                       {"name": "general", "limit": general, "from": {"intersection": ["d", "c"]},
                        "order": ["score_desc", "record_id_ascending"]},
                       {"name": "unfamiliar", "limit": unfamiliar, "from": {"intersection": [
                           "d", {"state": {"set": "c", "is": "not_evaluated"}}]},
                        "order": ["record_id_ascending"]},
                       {"name": "audit", "limit": audit, "from": {"difference": ["d", "c"]},
                        "order": ["seeded_hash", "record_id_ascending"], "seed": seed}]}},
        "bind": {"F": "set"}}


def recipe(lines):
    return "".join(json.dumps(line, separators=(",", ":")) + "\n" for line in lines)


def mcp_leg(target, model, top_k, timestamps):
    calls = [open_call(timestamps), *sets_calls(model, top_k),
             {"tool": "triager_compose", "args": {"v": 1, "mode": "view", "snapshot": "$S",
              "sets": {"a": "$A", "b": "$B"}, "expr": {"intersection": [
                  {"state": {"set": "a", "is": "in"}}, {"state": {"set": "b", "is": "out"}}]}},
              "bind": {"D": "view"}},
             {"tool": "triager_compose", "args": {"v": 1, "mode": "view", "snapshot": "$S", "scope": "$D",
              "sets": {"c": "$C"}, "expr": {"state": {"set": "c", "is": "in"}}}, "bind": {"DC": "view"}},
             allocate_call(),
             {"tool": "triager_inspect", "args": {"v": 1, "handle": "$F", "view": "records", "limit": 100,
              "projection": ["id", "allocation"]}},
             {"tool": "triager_save", "args": {"v": 1, "handle": "$F",
              "sets": {"a": "$A", "b": "$B", "c": "$C"}}, "bind": {"H": "receipt"}}]
    path = target.write("mcp.jsonl", recipe(calls))
    out, elapsed = target.run(*target.l2d("mcp", *target.host_args(), "--requests", str(path)))
    results = [json.loads(line) for line in out.splitlines() if line.strip()]
    by_tool = [(r["tool"], r["result"]) for r in results]
    compose = [r for tool, r in by_tool if tool == "triager_compose"]
    d, dc, f = compose[0], compose[1], compose[2]
    records = [r for tool, r in by_tool if tool == "triager_inspect"][-1]
    save = [r for tool, r in by_tool if tool == "triager_save"][-1]
    return {"elapsed_s": elapsed, "d": d["view"], "d_counts": d["counts"], "d_occurrences": d["occurrence_counts"],
            "dc_counts": dc["counts"], "final": f["set"], "ordered": [row["id"] for row in records["rows"]],
            "pools": [row["allocation"]["pool"] for row in records["rows"]], "receipt": save["receipt"],
            "snapshot_cost": results[0]["result"]["cost"]}
