//! A second process: a direct store fill in another process records the host admission
//! it waited for, and a writer in another process that adds logs between the two
//! content-hash reads of a marking makes the marking refused.

use super::*;

#[test]
fn a_direct_store_fill_records_the_admission_it_waited_for() {
    use l2d_core::resource::{BusyChoice, ResourceGuard};
    use std::time::{Duration, Instant};
    let scratch = Scratch::new("direct-fill-accounting");
    let temporary = scratch.root.join("temporary");
    std::fs::create_dir_all(&temporary).unwrap();
    let holder = ResourceGuard::enter("direct store fill holder", BusyChoice::Wait).unwrap();
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "direct_fill_accounting_child", "--nocapture"])
        .env("L2D_DIRECT_FILL_ACCOUNTING", &scratch.root)
        .env("TEMP", &temporary)
        .env("TMP", &temporary)
        .env("TMPDIR", &temporary)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let started = Instant::now();
    while !scratch.root.join("ready").exists() {
        assert!(started.elapsed() < Duration::from_secs(10));
        assert!(child.try_wait().unwrap().is_none());
        std::thread::sleep(Duration::from_millis(10));
    }
    std::thread::sleep(Duration::from_millis(200));
    assert!(child.try_wait().unwrap().is_none());
    drop(holder);
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn an_actual_second_process_writer_between_hash_reads_is_refused() {
    struct BetweenHashes<'a> {
        store: &'a Store,
        root: &'a Path,
        hashes: std::cell::Cell<usize>,
    }
    impl MarkStore for BetweenHashes<'_> {
        fn store_name(&self) -> &str {
            self.store.store_name()
        }
        fn content_sha256(&self, budget: &mut MemoryBudget) -> Result<String, L2dError> {
            let hash = self.store.content_sha256(budget)?;
            let calls = self.hashes.get();
            self.hashes.set(calls + 1);
            if calls == 0 {
                let output = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "concurrent_mark_writer_child", "--nocapture"])
                    .env("L2D_MARK_WRITER_PROJECT", self.root)
                    .output()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "{}\n{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            Ok(hash)
        }
        fn phrase_ids(
            &self,
            phrase: &str,
            id_bytes: u64,
            budget: &mut MemoryBudget,
            each: &mut dyn FnMut(&str),
        ) -> Result<(), L2dError> {
            self.store.phrase_ids(phrase, id_bytes, budget, each)
        }
        fn text_batches(
            &self,
            beside: u64,
            per_row: u64,
            budget: &mut MemoryBudget,
            each: &mut dyn FnMut(&DataFrame) -> Result<u64, L2dError>,
        ) -> Result<(), L2dError> {
            self.store.text_batches(beside, per_row, budget, each)
        }
    }
    let scratch = Scratch::new("actual-concurrent-writer");
    let (logs, _) = fixture();
    let store = store_named(&scratch, "s", &logs);
    let before = store.content_sha256(&mut budget()).unwrap();
    let wrapped = BetweenHashes {
        store: &store,
        root: &scratch.root,
        hashes: std::cell::Cell::new(0),
    };
    let error = MarkSet::mark_store(
        "concurrent",
        Label::Bad,
        MarkQuery::Phrase {
            phrase: "UNION SELECT".into(),
        },
        &wrapped,
        &mut budget(),
    )
    .unwrap_err();
    assert_eq!(wrapped.hashes.get(), 2);
    let after = store.content_sha256(&mut budget()).unwrap();
    assert_ne!(before, after, "the other process really committed new logs");
    assert!(
        error
            .to_string()
            .contains("changed while `concurrent` was marked"),
        "{error}"
    );
    assert!(error.to_string().contains(&before));
    assert!(error.to_string().contains(&after));
    assert!(!scratch.paths().mark_set_path("concurrent").exists());
}
