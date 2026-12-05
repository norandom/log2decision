//! The host around the service under test: its options, the service over a temporary
//! directory, its memory budget and its configuration.

use super::*;

#[derive(Clone)]
pub struct HostOptions {
    pub usable: u64,
    pub batch_rows: Option<u64>,
    pub dedup_set_texts: Option<u64>,
    pub index: IndexPlacement,
    /// Where selections and views keep their membership and scores.
    pub tables: TablePlacement,
    /// Membership files the host registers: a name and the lines of the file.
    pub memberships: Vec<(String, String)>,
    pub profile: DisclosureProfile,
    pub inline_wait: Option<Duration>,
    pub busy: BusyChoice,
    pub delay: Duration,
    pub evidence_allowance_bytes: u64,
    /// Policy reports the host registers: `NAME` is read from `policy-NAME.json` in
    /// the host's directory, which a test writes before it selects from it.
    pub policies: Vec<String>,
    /// The encoder of the neighbour method `vector`.
    pub encoder: Option<Encoders>,
    /// The limits of a pattern catalogue.
    pub patterns: l2d_triager::service::PatternLimits,
}

impl Default for HostOptions {
    fn default() -> Self {
        Self {
            usable: 256 * MIB,
            batch_rows: None,
            dedup_set_texts: None,
            index: IndexPlacement::MemoryWhenAdmitted,
            tables: TablePlacement::MemoryWhenAdmitted,
            memberships: Vec::new(),
            profile: DisclosureProfile::PrivateLocal,
            inline_wait: None,
            busy: BusyChoice::Wait,
            delay: Duration::ZERO,
            evidence_allowance_bytes: 64 * 1024,
            policies: Vec::new(),
            encoder: None,
            patterns: Default::default(),
        }
    }
}

/// A service over a temporary directory with the archive `private.zip` registered as
/// `private` and `public.zip` as the public fixture `public-fixture`.
pub struct Host {
    pub dir: tempfile::TempDir,
    pub service: Service,
}

impl Host {
    pub fn new(entries: &[(String, Vec<String>)], options: HostOptions) -> Self {
        let dir = tempfile::tempdir().unwrap();
        write_archive(&dir.path().join("private.zip"), entries);
        write_archive(&dir.path().join("public.zip"), entries);
        std::fs::create_dir_all(dir.path().join("allowed")).unwrap();
        write_archive(&dir.path().join("allowed").join("mine.zip"), entries);
        let service = start(dir.path(), "project-one", &options).unwrap();
        Self { dir, service }
    }

    pub fn work(&self) -> PathBuf {
        self.dir.path().join("work")
    }

    pub fn reply(&self, tool: &str, args: Value) -> Reply {
        let reply = self.service.call(tool, &args);
        assert!(
            l2d_triager::service::transport_bytes(&reply.json)
                <= l2d_triager::service::MAX_RESULT_BYTES,
            "{tool}: a result of {} bytes",
            reply.json.len()
        );
        reply
    }

    /// Calls a tool that must succeed; a job that is still running is waited for.
    pub fn ok(&self, tool: &str, args: Value) -> Value {
        let reply = self.reply(tool, args.clone());
        let value: Value = serde_json::from_str(&reply.json).unwrap();
        assert!(!reply.is_error, "{tool} {args}: {value}");
        assert_eq!(value["v"], 1, "{value}");
        if value["status"] == "running" {
            return self.wait(value["job"].as_str().unwrap());
        }
        value
    }

    /// Calls a tool that must fail, and returns the code and the message.
    pub fn err(&self, tool: &str, args: Value) -> (String, String) {
        let reply = self.reply(tool, args.clone());
        let value: Value = serde_json::from_str(&reply.json).unwrap();
        assert!(reply.is_error, "{tool} {args} was accepted: {value}");
        assert_eq!(value["status"], "error", "{value}");
        (
            value["error"]["code"].as_str().unwrap().to_string(),
            value["error"]["message"].as_str().unwrap().to_string(),
        )
    }

    pub fn job(&self, job: &str, action: &str) -> Value {
        let reply = self.reply("triager_job", json!({"v": 1, "job": job, "action": action}));
        let value: Value = serde_json::from_str(&reply.json).unwrap();
        assert!(!reply.is_error, "{value}");
        value
    }

    /// Polls a job until it has ended and returns its committed result.
    pub fn wait(&self, job: &str) -> Value {
        let status = self.wait_status(job);
        assert_eq!(status["status"], "completed", "{status}");
        status["result"].clone()
    }

    pub fn wait_status(&self, job: &str) -> Value {
        let started = Instant::now();
        loop {
            let status = self.job(job, "status");
            let state = status["status"].as_str().unwrap().to_string();
            if !matches!(state.as_str(), "waiting" | "running" | "cancel_requested") {
                return status;
            }
            assert!(started.elapsed() < Duration::from_secs(120), "{status}");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    pub fn open(&self, reference: &str) -> Value {
        self.ok(
            "triager_open",
            json!({"v": 1, "source": {"ref": reference, "entries": ["*.log"]}}),
        )
    }

    pub fn select_top(&self, scope: &str, k: u64) -> Value {
        self.ok(
            "triager_select",
            json!({"v": 1, "scope": scope, "producer": {
                "kind": "score", "model": "sum", "top_k": k, "ties": "record_id_ascending"}}),
        )
    }

    pub fn select_filter(&self, scope: &str, syntax: &str, query: &str) -> Value {
        self.ok(
            "triager_select",
            json!({"v": 1, "scope": scope, "producer": {
                "kind": "filter", "syntax": syntax, "query": query}}),
        )
    }

    /// Every record of `handle`, read page by page with `limit` rows asked for.
    pub fn all_records(&self, handle: &str, sets: Value, limit: u64) -> Vec<Value> {
        let mut rows = Vec::new();
        let mut cursor: Option<String> = None;
        loop {
            let mut args =
                json!({"v": 1, "handle": handle, "view": "records", "limit": limit, "sets": sets});
            if let Some(cursor) = &cursor {
                args["cursor"] = json!(cursor);
            }
            let page = self.ok("triager_inspect", args);
            let returned = page["rows"].as_array().unwrap();
            assert!(returned.len() as u64 <= limit, "{page}");
            assert_eq!(page["page"]["returned"], returned.len() as u64);
            rows.extend(returned.iter().cloned());
            match page["page"]["next_cursor"].as_str() {
                Some(next) => cursor = Some(next.to_string()),
                None => return rows,
            }
        }
    }

    pub fn activity(&self, snapshot: &str) -> Value {
        self.ok(
            "triager_inspect",
            json!({"v": 1, "handle": snapshot, "view": "overview"}),
        )["activity"]
            .clone()
    }
}

pub fn budget(options: &HostOptions) -> MemoryBudget {
    let settings = MemorySettings {
        memory_limit_bytes: Some(BASELINE + options.usable),
        max_batch_rows: options.batch_rows,
        ..MemorySettings::default()
    };
    MemoryBudget::observe_with(&settings, || Ok(64 * GIB)).unwrap()
}

pub fn config(dir: &Path, project: &str, options: &HostOptions) -> HostConfig {
    let memberships = options
        .memberships
        .iter()
        .map(|(name, lines)| {
            let path = dir.join(format!("membership-{name}.jsonl"));
            std::fs::write(&path, lines).unwrap();
            MembershipRef {
                name: name.clone(),
                path,
            }
        })
        .collect();
    HostConfig {
        project: project.into(),
        work_root: dir.join("work"),
        sources: vec![
            SourceRef {
                name: "private".into(),
                path: dir.join("private.zip"),
                public_fixture: false,
            },
            SourceRef {
                name: "public-fixture".into(),
                path: dir.join("public.zip"),
                public_fixture: true,
            },
        ],
        allowed_roots: vec![dir.join("allowed")],
        profile: options.profile,
        evidence_allowance_bytes: options.evidence_allowance_bytes,
        inline_wait: options.inline_wait,
        busy: options.busy,
        dedup_set_texts: options.dedup_set_texts,
        index: options.index,
        tables: options.tables,
        memberships,
        free_disk_bytes: None,
        policies: options
            .policies
            .iter()
            .map(|name| PolicyRef {
                name: name.clone(),
                path: dir.join(format!("policy-{name}.json")),
            })
            .collect(),
        encoder: options.encoder.clone(),
        patterns: options.patterns,
        receipts: Some(dir.join("receipts")),
    }
}

pub fn start(dir: &Path, project: &str, options: &HostOptions) -> Result<Service, L2dError> {
    Service::start(
        config(dir, project, options),
        budget(options),
        Box::new(TestScorers {
            delay: options.delay,
        }),
    )
}
