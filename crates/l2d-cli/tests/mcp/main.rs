//! Triager task 1.2: `l2d mcp` driven as the built binary by a real MCP stdio client,
//! and compared with the existing command paths (`baseline score`, `discover search`)
//! on the same archive: resource figures, native memberships and results.

#[path = "../support/mod.rs"]
mod support;

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Output, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use l2d_core::selections::{Member, SelectionSet};
use l2d_core::{ArchivePosition, MemoryBudget, MemorySettings, ZipInputSettings};
use l2d_triager::scope::{NativeKey, Scope, ScopeSettings, ScoreManifest};
use serde_json::{Value, json};

mod drilldown;
mod recipes;
mod reduction;

const GIB: u64 = 1024 * 1024 * 1024;
const MAX_RESULT_BYTES: usize = 32 * 1024;

/// A temporary directory with a project that holds the fitted scorer `web`.
struct Scratch {
    root: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let root = std::env::temp_dir().join(format!(
            "l2d-cli-mcp-{}-{}-{name}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("project")).unwrap();
        let scratch = Self { root };
        let mut labelled = String::from("text,label\n");
        for index in 0..40 {
            labelled.push_str(&format!("GET /page/{index} 200,good\n"));
            labelled.push_str(&format!("GET /page/{index}?id=1%27%20OR%201=1-- 500,bad\n"));
        }
        std::fs::write(scratch.path("labelled.csv"), labelled).unwrap();
        scratch
    }

    fn path(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }

    fn arg(&self, name: &str) -> String {
        self.path(name).to_string_lossy().into_owned()
    }

    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_l2d"));
        command.arg("--project").arg(self.root.join("project"));
        command
    }

    fn run(&self, args: &[&str]) -> Output {
        self.command()
            .args(args)
            .output()
            .expect("the l2d binary runs")
    }

    /// Runs a command that must succeed with `--json` and returns its document.
    fn json(&self, args: &[&str]) -> Value {
        let mut all = vec!["--json"];
        all.extend_from_slice(args);
        let output = self.run(&all);
        let diagnostics = support::diagnostics(&output);
        assert_eq!(output.status.code(), Some(0), "{diagnostics}");
        assert_eq!(diagnostics, "");
        serde_json::from_slice(&output.stdout).unwrap()
    }

    /// Writes an archive with the entries `(name, lines)`.
    fn archive(&self, name: &str, entries: &[(String, Vec<String>)]) -> String {
        let path = self.path(name);
        let mut writer = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
        for (entry, lines) in entries {
            writer
                .start_file(entry.as_str(), zip::write::SimpleFileOptions::default())
                .unwrap();
            for line in lines {
                writer.write_all(line.as_bytes()).unwrap();
                writer.write_all(b"\n").unwrap();
            }
        }
        writer.finish().unwrap();
        path.to_string_lossy().into_owned()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn fitted(name: &str) -> Scratch {
    let scratch = Scratch::new(name);
    let labelled = scratch.arg("labelled.csv");
    let output = scratch.run(&["baseline", "fit", "--input", &labelled, "--name", "web"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        support::diagnostics(&output)
    );
    scratch
}

/// An MCP client over the standard streams of a running `l2d mcp`.
struct Client {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    next: u64,
    stderr: PathBuf,
}

impl Client {
    fn spawn(scratch: &Scratch, global: &[&str], args: &[&str]) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let stderr = scratch.path(&format!(
            "mcp-stderr-{}.txt",
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut child = scratch
            .command()
            .args(global)
            .arg("mcp")
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(std::fs::File::create(&stderr).unwrap())
            .spawn()
            .expect("the l2d binary runs");
        let stdin = child.stdin.take();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        let mut client = Self {
            child,
            stdin,
            stdout,
            next: 0,
            stderr,
        };
        let initialized = client.request(
            "initialize",
            json!({"protocolVersion": "2025-11-25", "capabilities": {},
                   "clientInfo": {"name": "l2d-cli tests", "version": "0"}}),
        );
        assert_eq!(initialized["result"]["protocolVersion"], "2025-11-25");
        assert_eq!(
            initialized["result"]["capabilities"]["tools"]["listChanged"],
            false
        );
        client.send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
        client
    }

    fn send(&mut self, message: &Value) {
        let stdin = self.stdin.as_mut().unwrap();
        writeln!(stdin, "{message}").unwrap();
        stdin.flush().unwrap();
    }

    /// Sends a request and reads its reply: one line of JSON-RPC with the same ID.
    fn request(&mut self, method: &str, params: Value) -> Value {
        self.next += 1;
        let id = self.next;
        self.send(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}));
        let mut line = String::new();
        let read = self.stdout.read_line(&mut line).unwrap();
        assert!(
            read > 0,
            "the server closed its output: {}",
            self.diagnostics()
        );
        let reply: Value = serde_json::from_str(&line)
            .unwrap_or_else(|error| panic!("standard output holds {line:?}: {error}"));
        assert_eq!(reply["jsonrpc"], "2.0", "{reply}");
        assert_eq!(reply["id"], id, "{reply}");
        reply
    }

    /// Calls a tool and returns its structured result and whether it is an error.
    fn tool(&mut self, tool: &str, arguments: Value) -> (Value, bool) {
        let reply = self.request("tools/call", json!({"name": tool, "arguments": arguments}));
        assert!(reply.get("error").is_none(), "{reply}");
        let result = &reply["result"];
        let bytes = serde_json::to_string(result).unwrap().len();
        assert!(
            bytes <= MAX_RESULT_BYTES,
            "{tool}: a result of {bytes} bytes"
        );
        let structured = result["structuredContent"].clone();
        let text: Value =
            serde_json::from_str(result["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(text, structured);
        assert_eq!(structured["v"], 1, "{structured}");
        (structured, result["isError"] == true)
    }

    /// Calls a tool that must succeed; a job that is still running is waited for.
    fn ok(&mut self, tool: &str, arguments: Value) -> Value {
        let (value, is_error) = self.tool(tool, arguments.clone());
        assert!(!is_error, "{tool} {arguments}: {value}");
        if value["status"] == "running" {
            let job = value["job"].as_str().unwrap().to_string();
            let ended = self.wait(&job);
            assert_eq!(ended["status"], "completed", "{ended}");
            return ended["result"].clone();
        }
        value
    }

    fn job(&mut self, job: &str, action: &str) -> Value {
        let (value, is_error) =
            self.tool("triager_job", json!({"v": 1, "job": job, "action": action}));
        assert!(!is_error, "{value}");
        value
    }

    fn wait(&mut self, job: &str) -> Value {
        let started = Instant::now();
        loop {
            let status = self.job(job, "status");
            let state = status["status"].as_str().unwrap().to_string();
            if !matches!(state.as_str(), "waiting" | "running" | "cancel_requested") {
                return status;
            }
            assert!(started.elapsed() < Duration::from_secs(300), "{status}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Every record of `handle`, page by page.
    fn records(&mut self, handle: &str, sets: Value) -> Vec<Value> {
        let mut rows = Vec::new();
        let mut cursor: Option<String> = None;
        loop {
            let mut args = json!({"v": 1, "handle": handle, "view": "records", "sets": sets});
            if let Some(cursor) = &cursor {
                args["cursor"] = json!(cursor);
            }
            let page = self.ok("triager_inspect", args);
            rows.extend(page["rows"].as_array().unwrap().iter().cloned());
            match page["page"]["next_cursor"].as_str() {
                Some(next) => cursor = Some(next.to_string()),
                None => return rows,
            }
        }
    }

    fn activity(&mut self, snapshot: &str) -> Value {
        self.ok(
            "triager_inspect",
            json!({"v": 1, "handle": snapshot, "view": "overview"}),
        )["activity"]
            .clone()
    }

    fn diagnostics(&self) -> String {
        std::fs::read_to_string(&self.stderr).unwrap_or_default()
    }

    /// Closes the server's input; it must end with exit code 0, nothing more on
    /// standard output and no diagnostics beside waits for the host.
    fn close(mut self) {
        drop(self.stdin.take());
        let mut rest = String::new();
        std::io::Read::read_to_string(&mut self.stdout, &mut rest).unwrap();
        assert_eq!(rest, "", "output after the last reply");
        let status = self.child.wait().unwrap();
        let diagnostics: String = self
            .diagnostics()
            .lines()
            .filter(|line| !line.starts_with("waiting: "))
            .collect();
        assert_eq!(status.code(), Some(0), "{diagnostics}");
        assert_eq!(diagnostics, "");
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn web_entries() -> Vec<(String, Vec<String>)> {
    let mut access = Vec::new();
    for index in 0..120 {
        access.push(format!("GET /page/{} 200", index % 45));
        if index % 6 == 0 {
            access.push(format!("GET /page/{}?id=1%27%20OR%201=1-- 500", index % 20));
        }
        if index % 8 == 0 {
            access.push(format!("POST /login?user=u{} 302", index % 12));
        }
    }
    let mut auth = Vec::new();
    for index in 0..90 {
        auth.push(format!("login ok user=u{}", index % 12));
        if index % 5 == 0 {
            auth.push(format!(
                "GET /login?next=/page/{}%27%20OR%201=1-- 500",
                index % 9
            ));
        }
        if index % 9 == 0 {
            // Also in the first entry: its first position stays there.
            auth.push(format!("GET /page/{} 200", index % 45));
        }
    }
    vec![
        ("logs/access.log".into(), access),
        ("logs/auth.log".into(), auth),
        ("notes/readme.txt".into(), vec!["login notes".into()]),
    ]
}

fn record_id(position: u64) -> String {
    format!("r-{position:016x}")
}

fn ids(rows: &[Value]) -> Vec<String> {
    rows.iter()
        .map(|row| row["id"].as_str().unwrap().to_string())
        .collect()
}
