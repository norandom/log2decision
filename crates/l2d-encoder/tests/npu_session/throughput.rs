//! On-request end-to-end CSIC throughput.
//! Reports process measurements for the encoder session.

use super::*;

#[test]
#[ignore = "hardware measurement: needs the AMD runtime files, the NPU and the trained model; run on request"]
fn throughput_from_text_to_vector_on_csic() {
    let _resources = npu_support::resources::Measurement::start("EncoderSession throughput", true)
        .with_process_memory(npu_support::process_memory);
    let Some(paths) = session_project(TAG) else {
        return;
    };
    let Some(package) = published(&paths) else {
        return;
    };
    let texts: Vec<String> = csic_logs().into_iter().map(|log| log.text).collect();
    npu_support::resources::reserve(
        8 * 1024 * 1024
            + texts.len() as u64 * (12 * u64::from(package.identity().dimension) * 4 + 256),
        "session buffers, vector copies and text references",
    );
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let logs = refs.len();
    let dimension = usize::from(package.identity().dimension);
    println!(
        "{TAG}: {logs} distinct CSIC texts ({} bytes)",
        texts.iter().map(String::len).sum::<usize>()
    );
    let memory = |what: &str| {
        let (working, peak, commit) = process_memory();
        println!(
            "{TAG}: process memory {what}: working set {:.1} MiB, peak {:.1} MiB, private commit \
             {:.1} MiB",
            mib(working),
            mib(peak),
            mib(commit)
        );
        (working, commit)
    };
    let (working_before, commit_before) = memory("before the session is opened");
    let mut session = open(&package, &paths);
    let (working_open, commit_open) = memory("with the session open");
    println!(
        "{TAG}: opening the session added {:.1} MiB working set and {:.1} MiB private commit; \
         the session's own buffers are {} bytes ({:.1} MiB) of that",
        mib(working_open.saturating_sub(working_before)),
        mib(commit_open.saturating_sub(commit_before)),
        session.info().held_bytes,
        mib(session.info().held_bytes)
    );

    // One pass that is not timed, then five that are, into buffers that are reused.
    let mut vectors: Vec<f32> = Vec::with_capacity(logs * dimension);
    let mut flags: Vec<TextInput> = Vec::with_capacity(logs);
    session
        .encode_into(&refs, &mut vectors, &mut flags)
        .unwrap_or_else(|error| panic!("{error}"));
    let sum = checksum(&vectors);
    let first = bits(&vectors);
    let truncated = flags.iter().filter(|input| input.truncated).count();
    let longer = flags
        .iter()
        .filter(|input| input.text_longer_than_input)
        .count();
    let empty = flags.iter().filter(|input| input.empty).count();
    println!(
        "{TAG}: flags over the {logs} texts ({} mode): truncated {truncated}, whole text longer \
         than the input {longer}, empty input {empty}",
        package.input_mode().as_str()
    );
    println!(
        "{TAG}: checksum of the vectors {sum:.4} (task 2.12, same texts and model, row writer \
         of that task: {PUBLISHED_CHECKSUM})"
    );
    assert_eq!(
        format!("{sum:.4}"),
        PUBLISHED_CHECKSUM,
        "the session's vectors are not those task 2.12 measured for the published model"
    );

    let mut rates = Vec::new();
    let before = *session.stats();
    let cpu_before = process_cpu_seconds();
    for _ in 0..5 {
        vectors.clear();
        flags.clear();
        let started = Instant::now();
        session
            .encode_into(&refs, &mut vectors, &mut flags)
            .unwrap();
        rates.push(logs as f64 / started.elapsed().as_secs_f64());
        assert!(bits(&vectors) == first, "a pass gave other vectors");
    }
    let cpu = process_cpu_seconds() - cpu_before;
    let after = *session.stats();
    rates.sort_by(f64::total_cmp);
    let timed = (after.texts - before.texts) as f64;
    let per_log = |seconds: f64| seconds * 1e6 / timed;
    let (write, run, read) = (
        after.write_seconds - before.write_seconds,
        after.run_seconds - before.run_seconds,
        after.read_seconds - before.read_seconds,
    );
    let inside = after.seconds - before.seconds;
    println!(
        "{TAG}: encode_into, 5 passes over {logs} texts: median {:.0} logs/s (range {:.0} to \
         {:.0}); by the session's own clock {:.0} logs/s",
        rates[2],
        rates[0],
        rates[4],
        timed / inside
    );
    println!(
        "{TAG}: per log: {:.1} us in all; writing the image {:.2} us ({:.1} %), the run {:.2} us \
         ({:.1} %), reading and normalising {:.2} us ({:.1} %), handing the vectors over {:.2} \
         us; process CPU {:.1} s per million logs",
        per_log(inside),
        per_log(write),
        100.0 * write / inside,
        per_log(run),
        100.0 * run / inside,
        per_log(read),
        100.0 * read / inside,
        per_log(inside - write - run - read),
        cpu * 1e6 / timed
    );
    assert!(
        rates[0] >= 1_000.0,
        "requirement 4.2: at least 1,000 logs per second, measured {:.0}",
        rates[0]
    );

    // Sustained: four passes in one call, 102,432 texts.
    let four: Vec<&str> = refs.iter().cycle().take(4 * logs).copied().collect();
    let mut long_vectors: Vec<f32> = Vec::with_capacity(4 * logs * dimension);
    flags.clear();
    let started = Instant::now();
    session
        .encode_into(&four, &mut long_vectors, &mut flags)
        .unwrap();
    println!(
        "{TAG}: sustained over {} texts in one call: {:.0} logs/s",
        four.len(),
        four.len() as f64 / started.elapsed().as_secs_f64()
    );
    drop(long_vectors);

    // The interface that returns one entry per text (a vector allocated per text).
    let started = Instant::now();
    let encoded = session.encode(&refs).unwrap();
    println!(
        "{TAG}: encode (one `Encoded` per text): {:.0} logs/s",
        logs as f64 / started.elapsed().as_secs_f64()
    );
    assert!(
        encoded
            .iter()
            .zip(vectors.chunks_exact(dimension))
            .all(|(entry, vector)| bits(&entry.vector) == bits(vector)),
        "encode and encode_into give other vectors"
    );
    drop(encoded);

    let (working_end, commit_end) = memory("after encoding");
    println!(
        "{TAG}: encoding added {:.1} MiB working set and {:.1} MiB private commit over the open \
         session (the caller's vectors of one pass are {:.1} MiB of it)",
        mib(working_end.saturating_sub(working_open)),
        mib(commit_end.saturating_sub(commit_open)),
        mib((logs * dimension * 4) as u64)
    );
    let record = session.finish();
    println!(
        "{TAG}: run record: {:.0} logs/s over {} texts in {} images; placement {:?}; driver {:?}",
        record.logs_per_second.unwrap_or(0.0),
        record.settings["encoding"]["texts"],
        record.settings["encoding"]["images"],
        record.placement,
        record.driver_version
    );
}
