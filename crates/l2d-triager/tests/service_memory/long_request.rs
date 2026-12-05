//! A request line beyond the request limit is answered without being held.

use super::*;

/// Yields one line of `length` bytes and then `tail`, without holding either.
struct LongLine {
    left: usize,
    tail: Vec<u8>,
    at: usize,
}

impl Read for LongLine {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if self.left > 0 {
            let take = self.left.min(out.len());
            out[..take].fill(b'x');
            self.left -= take;
            return Ok(take);
        }
        let take = (self.tail.len() - self.at).min(out.len());
        out[..take].copy_from_slice(&self.tail[self.at..self.at + take]);
        self.at += take;
        Ok(take)
    }
}

#[test]
fn a_request_beyond_the_limit_is_answered_without_being_held() {
    let _one = ONE_AT_A_TIME.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let entries = support::auth_entries();
    write_archive(&dir.path().join("private.zip"), &entries);
    write_archive(&dir.path().join("public.zip"), &entries);
    let service = start(dir.path(), "memory", &HostOptions::default()).unwrap();
    let opened: Value = serde_json::from_str(
        &service
            .call(
                "triager_open",
                &json!({"v": 1, "source": {"ref": "private"}}),
            )
            .json,
    )
    .unwrap();
    let largest_page = json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
        "name": "triager_inspect",
        "arguments": {"v": 1, "handle": opened["snapshot"], "view": "records", "limit": 100}}});
    let input = LongLine {
        left: 64 * MIB as usize,
        tail: format!("\n{largest_page}\n").into_bytes(),
        at: 0,
    };
    let mut output = Vec::with_capacity(256 * 1024);
    let before = CURRENT.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    mcp::serve(&service, input, &mut output).unwrap();
    let growth = PEAK.load(Ordering::Relaxed).saturating_sub(before) as u64;
    eprintln!(
        "a request line of 64 MiB and the largest page: the heap grew by {:.2} MiB of the {:.2} MiB kept for the adapter",
        growth as f64 / MIB as f64,
        ADAPTER_FIXED_BYTES as f64 / MIB as f64
    );
    assert!(
        growth <= ADAPTER_FIXED_BYTES,
        "the adapter grew the heap by {growth} bytes and {ADAPTER_FIXED_BYTES} are kept for it"
    );
    let replies: Vec<Value> = String::from_utf8(output)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(replies.len(), 2);
    assert_eq!(replies[0]["error"]["code"], -32600);
    assert!(
        replies[0]["error"]["message"]
            .as_str()
            .unwrap()
            .contains(&MAX_REQUEST_BYTES.to_string())
    );
    assert!(
        !replies[1]["result"]["structuredContent"]["rows"]
            .as_array()
            .unwrap()
            .is_empty()
    );
}
