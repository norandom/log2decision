//! Triager task 2.2 through the built binary (requirements 3.3, 4.1 and 6.3): a
//! candidate saved by one `l2d mcp` process is reopened by another process with its
//! own work directory, drilled into both C branches, allocated once and saved; a
//! third process reopens the final work set. The same calls run as a recipe file
//! (`--requests`) save the same receipt byte for byte, and `--replay` runs a
//! receipt's recipe to the same content with that receipt as its parent.

#[path = "../support/mod.rs"]
mod support;

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

mod exchange;

struct Scratch {
    root: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let root = std::env::temp_dir().join(format!(
            "l2d-cli-receipts-{}-{}-{name}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("project")).unwrap();
        let mut labelled = String::from("text,label\n");
        for index in 0..40 {
            labelled.push_str(&format!("GET /page/{index} 200,good\n"));
            labelled.push_str(&format!("GET /page/{index}?id=1%27%20OR%201=1-- 500,bad\n"));
        }
        std::fs::write(root.join("labelled.csv"), labelled).unwrap();
        let scratch = Self { root };
        let output = scratch
            .command()
            .args([
                "baseline",
                "fit",
                "--input",
                &scratch.arg("labelled.csv"),
                "--name",
                "web",
            ])
            .output()
            .unwrap();
        assert_eq!(
            output.status.code(),
            Some(0),
            "{}",
            support::diagnostics(&output)
        );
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

    fn receipts(&self) -> PathBuf {
        self.root.join("project").join("receipts")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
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
    fn spawn(scratch: &Scratch, args: &[&str]) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let stderr = scratch.path(&format!(
            "mcp-stderr-{}.txt",
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut child = scratch
            .command()
            .args(["--memory-limit", "512MB", "mcp"])
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(std::fs::File::create(&stderr).unwrap())
            .spawn()
            .unwrap();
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
                   "clientInfo": {"name": "receipt tests", "version": "0"}}),
        );
        assert_eq!(initialized["result"]["protocolVersion"], "2025-11-25");
        client
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        self.next += 1;
        let id = self.next;
        let stdin = self.stdin.as_mut().unwrap();
        writeln!(
            stdin,
            "{}",
            json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})
        )
        .unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        let read = self.stdout.read_line(&mut line).unwrap();
        assert!(
            read > 0,
            "the server closed its output: {}",
            std::fs::read_to_string(&self.stderr).unwrap_or_default()
        );
        let reply: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(reply["id"], id, "{reply}");
        reply
    }

    fn tool(&mut self, tool: &str, arguments: Value) -> (Value, bool) {
        let reply = self.request("tools/call", json!({"name": tool, "arguments": arguments}));
        let result = &reply["result"];
        (
            result["structuredContent"].clone(),
            result["isError"] == true,
        )
    }

    fn ok(&mut self, tool: &str, arguments: Value) -> Value {
        let (value, is_error) = self.tool(tool, arguments.clone());
        assert!(!is_error, "{tool} {arguments}: {value}");
        if value["status"] == "running" {
            let job = value["job"].as_str().unwrap().to_string();
            let started = Instant::now();
            loop {
                let (status, _) = self.tool(
                    "triager_job",
                    json!({"v": 1, "job": job, "action": "status"}),
                );
                match status["status"].as_str().unwrap() {
                    "waiting" | "running" | "cancel_requested" => {}
                    "completed" => return status["result"].clone(),
                    _ => panic!("{status}"),
                }
                assert!(started.elapsed() < Duration::from_secs(300));
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        value
    }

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

    fn close(mut self) {
        drop(self.stdin.take());
        let status = self.child.wait().unwrap();
        let diagnostics: String = std::fs::read_to_string(&self.stderr)
            .unwrap_or_default()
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
