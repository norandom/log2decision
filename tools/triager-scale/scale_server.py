"""Launch the MCP server and record calls, checks and harness hashes."""

import ctypes
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path


LEGS = {
    "streamed": (["--memory-limit", "512MB"], []),
    "spill": (["--memory-limit", "256MB", "--batch-rows", "8192"],
              ["--tables-on-disk", "--dedup-set-texts", "200000"]),
    "tight": (["--memory-limit", "192MB", "--batch-rows", "16384"], []),
    # The limit is given with `--limit`: one at which the budget, not an option, puts
    # the tables of a selection on disk (found with the `probe` command).
    "admission": (["--memory-limit", None], []),
}
RUN_SOURCES = ("run.py", "scale_server.py", "scale_reduce.py", "scale_views.py", "scale_allocation.py")
HARNESS = ("generate.py", "oracle.py", "oracle_sets.py", "oracle_facets.py", "oracle_buckets.py",
           *RUN_SOURCES, "summarize.py", "requirements.txt")


def sha256_of(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def harness_hashes() -> dict:
    """The SHA-256 of every file of this harness, as it is on disk now."""
    here = Path(__file__).resolve().parent
    return {name: sha256_of(here / name) for name in HARNESS}
WORK_COUNTERS = ("archive_scans", "bytes_unpacked", "rows_scored", "rows_encoded",
                 "genai_rows_submitted", "membership_reads")


def peak_working_set(process) -> int | None:
    """The peak working set of a child process; it may have ended already."""
    if os.name != "nt":
        return None

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    psapi = ctypes.WinDLL("psapi")
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    if not psapi.GetProcessMemoryInfo(int(process._handle), ctypes.byref(counters), counters.cb):
        return None
    return counters.PeakWorkingSetSize


class Failed(Exception):
    pass


def check(found, expected, what):
    if found != expected:
        raise Failed(f"{what}: {json.dumps(found)[:300]} and {json.dumps(expected)[:300]} expected")


class Server:
    """An MCP client over the standard streams of a running `l2d mcp`."""

    def __init__(self, l2d, project, global_args, mcp_args, stderr_path):
        self.stderr = open(stderr_path, "wb")
        self.process = subprocess.Popen(
            [str(l2d), "--project", str(project), *global_args, "mcp", *mcp_args],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr)
        self.next = 0
        self.calls = []
        initialized = self.request("initialize", {
            "protocolVersion": "2025-11-25", "capabilities": {},
            "clientInfo": {"name": "triager-scale", "version": "1"}})
        check(initialized["result"]["protocolVersion"], "2025-11-25", "protocol version")
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def send(self, message):
        self.process.stdin.write(json.dumps(message).encode() + b"\n")
        self.process.stdin.flush()

    def request(self, method, params):
        self.next += 1
        self.send({"jsonrpc": "2.0", "id": self.next, "method": method, "params": params})
        line = self.process.stdout.readline()
        if not line:
            raise Failed(f"the server ended during {method}")
        self.last_bytes = len(line)
        reply = json.loads(line)
        check(reply.get("id"), self.next, "reply id")
        return reply

    def tool(self, name, arguments, label=None):
        """One tool call: its payload, whether it is an error, and its record."""
        started = time.perf_counter()
        reply = self.request("tools/call", {"name": name, "arguments": arguments})
        elapsed = (time.perf_counter() - started) * 1000
        result = reply["result"]
        payload = result["structuredContent"]
        record = {"tool": name, "label": label or arguments.get("view") or name,
                  "ms": round(elapsed, 3), "line_bytes": self.last_bytes,
                  "error": bool(result.get("isError"))}
        self.calls.append(record)
        return payload, bool(result.get("isError")), record

    def ok(self, name, arguments, label=None):
        """A call that must succeed; a job that outlives the inline wait is polled,
        and the time of the call is the time until its result."""
        started = time.perf_counter()
        payload, error, record = self.tool(name, arguments, label)
        if error:
            raise Failed(f"{name} {json.dumps(arguments)[:200]}: {json.dumps(payload)[:400]}")
        while payload.get("status") == "running":
            time.sleep(0.05)
            status, error, _ = self.tool(
                "triager_job", {"v": 1, "job": payload["job"], "action": "status"}, "poll")
            if error or status["status"] in ("failed", "cancelled", "interrupted"):
                raise Failed(f"{name}: {json.dumps(status)[:400]}")
            if status["status"] == "completed":
                payload = status["result"]
        record["ms_to_result"] = round((time.perf_counter() - started) * 1000, 3)
        self.last = record
        return payload

    def overview(self, handle):
        return self.ok("triager_inspect", {"v": 1, "handle": handle, "view": "overview"},
                       "overview")

    def close(self):
        peak = peak_working_set(self.process)
        self.process.stdin.close()
        code = self.process.wait(timeout=120)
        self.stderr.close()
        if code != 0:
            raise Failed(f"the server ended with code {code}")
        return peak
