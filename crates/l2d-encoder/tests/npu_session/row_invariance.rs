//! NPU encoding of the same text at different rows and among other texts.
//! Compares the published model vectors across batches.

use super::*;

#[test]
#[ignore = "hardware test: needs the AMD runtime files, the NPU and the trained model; run on request"]
fn a_text_gets_the_same_vector_whatever_its_row_and_its_neighbours() {
    let Some(paths) = session_project(TAG) else {
        return;
    };
    let Some(package) = published(&paths) else {
        return;
    };
    assert_eq!(package.input_mode(), InputMode::Payload);
    let codec = package.codec().clone();
    let texts: Vec<String> = csic_logs()
        .into_iter()
        .filter(|log| !codec.describe(&log.text).empty)
        .map(|log| log.text)
        .collect();
    let probes: Vec<&str> = (0..677)
        .map(|i| texts[(i * (texts.len() / 677) + 5) % texts.len()].as_str())
        .collect();
    let distinct: std::collections::HashSet<&str> = probes.iter().copied().collect();
    assert_eq!(
        distinct.len(),
        probes.len(),
        "the probes are distinct texts"
    );
    let mut session = open(&package, &paths);
    assert_eq!(
        (
            session.info().placement.npu_nodes,
            session.info().placement.cpu_nodes
        ),
        (33, 2)
    );
    let dimension = usize::from(package.identity().dimension);
    let mut flags = Vec::new();

    // The reference: 677 texts in one call, ten full images and one of 37 rows.
    let mut reference = Vec::new();
    session
        .encode_into(&probes, &mut reference, &mut flags)
        .unwrap_or_else(|error| panic!("{error}"));
    let of = |index: usize| bits(&reference[index * dimension..(index + 1) * dimension]);
    let different: std::collections::HashSet<Vec<u32>> = (0..probes.len()).map(of).collect();
    println!(
        "{TAG}: {} probes gave {} different vectors",
        probes.len(),
        different.len()
    );
    assert!(
        different.len() > probes.len() / 2,
        "the probes must tell rows apart: only {} different vectors",
        different.len()
    );

    // 1. The same texts in another order: every text in another row, among other texts,
    //    and the image that is not full holds other texts.
    let mut wrong = 0usize;
    for shift in [1usize, 13, 64, 331] {
        let rotated: Vec<&str> = (0..probes.len())
            .map(|i| probes[(i + shift) % probes.len()])
            .collect();
        let mut vectors = Vec::new();
        session
            .encode_into(&rotated, &mut vectors, &mut flags)
            .unwrap();
        for i in 0..probes.len() {
            let from = (i + shift) % probes.len();
            wrong += usize::from(bits(&vectors[i * dimension..(i + 1) * dimension]) != of(from));
        }
    }
    println!(
        "{TAG}: 4 other orders of the 677 texts: {wrong} of {} vectors differ from the reference",
        4 * probes.len()
    );
    assert_eq!(
        wrong, 0,
        "a vector depends on the row or on the other texts"
    );

    // 2. Each of 128 texts alone: an image of one text and 63 empty rows.
    let mut alone_wrong = 0usize;
    for index in (0..probes.len()).step_by(probes.len() / 128).take(128) {
        let encoded = session.encode(&[probes[index]]).unwrap();
        alone_wrong += usize::from(bits(&encoded[0].vector) != of(index));
    }
    println!("{TAG}: 128 texts alone: {alone_wrong} differ from the reference");
    assert_eq!(
        alone_wrong, 0,
        "a text alone has another vector than among others"
    );

    // 3. One text in every row of a full image, and images of every size from 1 to 64
    //    filled with the same text.
    let probe = probes[200];
    let expected = of(200);
    let mut row_wrong = 0usize;
    for row in 0..64 {
        let mut image: Vec<&str> = probes[300..363].to_vec();
        image.insert(row, probe);
        let encoded = session.encode(&image).unwrap();
        row_wrong += usize::from(bits(&encoded[row].vector) != expected);
    }
    for size in 1..=64 {
        let encoded = session.encode(&vec![probe; size]).unwrap();
        row_wrong += encoded
            .iter()
            .filter(|entry| bits(&entry.vector) != expected)
            .count();
    }
    println!(
        "{TAG}: one text in each of 64 rows and in images of 1 to 64 identical rows: \
         {row_wrong} vectors differ"
    );
    assert_eq!(row_wrong, 0);

    // 4. A long image after a short one and back: rows that held a text are empty again.
    let empty_before = bits(&session.encode(&[""]).unwrap()[0].vector);
    session.encode(&probes[..64]).unwrap();
    let after = session.encode(&["", probes[7]]).unwrap();
    assert_eq!(bits(&after[0].vector), empty_before);
    assert_eq!(bits(&after[1].vector), of(7));
    println!(
        "{TAG}: requirement 4.6 holds with tolerance zero over {} encoded texts",
        session.stats().texts
    );
}
