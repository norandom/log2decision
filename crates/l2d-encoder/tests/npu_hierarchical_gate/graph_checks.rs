//! The tests section begins with graph execution and row correctness.
//! Both tests need the NPU and the hierarchical fixture.

use super::*;

// ---------------------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------------------

/// Both graphs compile for the NPU and run there: the provider's report and the profile
/// of a first run, as the session of task 2.6 demands them. A fresh compilation.
#[test]
#[ignore = "needs the NPU and the fixture of task 2.16; run on request"]
fn both_graphs_compile_and_run_on_the_npu() {
    let Some(fixture) = fixture() else { return };
    let hierarchy = Hierarchy::open(&fixture, true);
    for (name, graph) in [("byte", &hierarchy.byte), ("line", &hierarchy.line)] {
        assert!(
            graph.compiled,
            "the {name} graph was not compiled in this open"
        );
        println!(
            "{TAG}: {name} graph on the NPU: {} of {} nodes, {} at the ends on the CPU; compiled \
             and ready in {:.2} s; first run through the provider {:?}",
            graph.placement.npu_nodes,
            graph.placement.all_nodes,
            graph.placement.cpu_nodes,
            graph.seconds,
            graph.executed.on_provider
        );
    }
}

/// Requirement 4.6 for the layout: a text's vector does not depend on its row in either
/// image nor on the other texts. Tolerance zero.
#[test]
#[ignore = "needs the NPU and the fixture of task 2.16; run on request"]
fn every_row_is_right_in_both_graphs() {
    let Some(fixture) = fixture() else { return };
    let mut hierarchy = Hierarchy::open(&fixture, false);
    let dimension = fixture.layout.dimension;
    let count = 4 * fixture.layout.patch_rows + 7;
    let step = fixture.layout.csic_texts / count;
    let chosen: Vec<Vec<u8>> = (0..count)
        .map(|i| fixture.texts[i * step].clone())
        .collect();
    let mut seconds = Seconds::default();

    let (mut together, mut patches) = (Vec::new(), Vec::new());
    hierarchy.encode(&refs(&chosen), &mut together, &mut patches, &mut seconds);

    // Other orders: every text sits in another row of both images, beside other texts.
    let mut differing = 0usize;
    let mut compared = 0usize;
    for (name, order) in [
        ("reversed", (0..count).rev().collect::<Vec<_>>()),
        (
            "rotated by 5",
            (0..count).map(|i| (i + 5) % count).collect(),
        ),
        (
            "rotated by 37",
            (0..count).map(|i| (i + 37) % count).collect(),
        ),
        (
            "strided by 3",
            (0..count).map(|i| (i * 3) % count).collect(),
        ),
    ] {
        let texts: Vec<&[u8]> = order.iter().map(|&i| chosen[i].as_slice()).collect();
        let (mut vectors, mut counts) = (Vec::new(), Vec::new());
        hierarchy.encode(&texts, &mut vectors, &mut counts, &mut seconds);
        let mut here = 0;
        for (at, &i) in order.iter().enumerate() {
            compared += 1;
            if vectors[at * dimension..(at + 1) * dimension]
                != together[i * dimension..(i + 1) * dimension]
                || counts[at] != patches[i]
            {
                here += 1;
            }
        }
        println!(
            "{TAG}: order `{name}`: {here} of {count} texts with another vector or patch count"
        );
        differing += here;
    }
    // Alone: a text in an image that holds nothing else.
    let mut alone_differing = 0;
    for i in (0..count).step_by(4) {
        let (mut vector, mut counts) = (Vec::new(), Vec::new());
        hierarchy.encode(
            &[chosen[i].as_slice()],
            &mut vector,
            &mut counts,
            &mut seconds,
        );
        compared += 1;
        if vector[..] != together[i * dimension..(i + 1) * dimension] || counts[0] != patches[i] {
            alone_differing += 1;
        }
    }
    println!(
        "{TAG}: alone: {alone_differing} of {} texts with another vector than among {count}",
        count.div_ceil(4)
    );
    // The same text in every row of both images.
    let same: Vec<&[u8]> = vec![chosen[3].as_slice(); fixture.layout.patch_rows];
    let (mut vectors, mut counts) = (Vec::new(), Vec::new());
    hierarchy.encode(&same, &mut vectors, &mut counts, &mut seconds);
    let rows_differing = vectors
        .chunks_exact(dimension)
        .filter(|vector| *vector != &together[3 * dimension..4 * dimension])
        .count();
    println!(
        "{TAG}: one text in each of the {} rows: {rows_differing} rows with another vector",
        fixture.layout.patch_rows
    );
    println!(
        "{TAG}: RESULT rows: {} of {compared} comparisons differ (tolerance zero bits)",
        differing + alone_differing + rows_differing
    );
    assert_eq!(differing + alone_differing + rows_differing, 0);
}
