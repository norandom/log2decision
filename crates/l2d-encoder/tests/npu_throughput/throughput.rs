//! On-request throughput across row counts and provider settings.
//! Uses the published model and CSIC texts.

use super::*;

#[test]
#[ignore = "hardware measurement: needs the AMD runtime files, the NPU and the trained model; run on request"]
fn throughput_from_text_to_vector() {
    let _resources = npu_support::resources::Measurement::start("raw NPU throughput", true)
        .with_process_memory(npu_support::process_memory);
    let Some(fixture) = fixture() else { return };
    npu_support::resources::reserve(
        4 * 256 * 64 * 256 * 4
            + fixture.texts.len() as u64 * (8 * fixture.interface.output.shape[1] as u64 * 4 + 128)
            + passes() as u64 * 4096,
        "throughput images, parallel sessions, output copies and timings",
    );
    let texts: Vec<&str> = fixture.texts.iter().map(String::as_str).collect();
    let logs = texts.len();
    println!(
        "{TAG}: {} timed passes over {logs} texts per setting; columns: setting | logs/s \
         median | range | ns per log in the stages | share codec / hand / run / read (%) | \
         process CPU s per million logs | placement | ready (s) | working set / peak / \
         commit (MiB) | checksum",
        passes()
    );
    let width = fixture.interface.output.shape[1] as usize;

    // --- The rows per image: float input, a tensor that borrows the buffer per run. ---
    let mut reference: Option<Vec<f32>> = None;
    for rows in [1usize, 8, 16, 32, 48, 64, 96, 128, 256] {
        let name = format!("rows {rows}, float input");
        if !selected(&name) {
            continue;
        }
        let key = format!("throughput-h{rows}");
        let mut encoder = HeightEncoder::open(
            &fixture.rig,
            &fixture.model,
            &fixture.codec,
            rows,
            &Open {
                cache_key: &key,
                fresh: true,
                ..Open::default()
            },
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut vectors: Vec<f32> = Vec::with_capacity(logs * width);
        let placement = placement_text(&encoder.placement);
        let ready = encoder.ready_seconds;
        let measured = timed(&name, ready, placement, logs, |stages| {
            vectors.clear();
            encoder.encode(&texts, &mut vectors, stages);
            checksum(&vectors)
        });
        report(&measured, logs);
        // Every setting must give the same vectors, bit for bit.
        match &reference {
            None => reference = Some(vectors.clone()),
            Some(first) => assert!(
                first == &vectors,
                "{name}: other vectors than the first setting"
            ),
        }
    }

    // --- The quantized input fed directly; then the quantized output read directly. ---
    for both in [false, true] {
        let name = if both {
            format!("rows {ROWS}, uint8 input and output")
        } else {
            format!("rows {ROWS}, uint8 input")
        };
        if !selected(&name) {
            continue;
        }
        let image_model = onnx_edit::with_rows_as_height(&fixture.model, ROWS as u32).unwrap();
        let edited = onnx_edit::with_quantized_ends(
            &image_model,
            QuantizedEnds {
                input: true,
                output: both,
            },
        )
        .unwrap();
        let key = format!("throughput-h{ROWS}-u8{}", if both { "-both" } else { "" });
        let opened = fixture
            .rig
            .open(
                Model::Bytes(&edited),
                &Open {
                    cache_key: &key,
                    fresh: true,
                    ..Open::default()
                },
            )
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let placement = placement_text(&opened.placement);
        let ready = opened.seconds;
        let mut session = opened.session;
        let (input_q, output_q) = (
            &fixture.interface.input_quantization,
            &fixture.interface.output_quantization,
        );
        let mut image =
            ImageInput::quantized(&fixture.codec, input_q.scale, input_q.zero_point as u8);
        let mut values = vec![image.zero(); image.image_values(ROWS)];
        let arch = fixture.codec.arch();
        let dims = vec![
            1,
            i64::from(arch.channels),
            ROWS as i64,
            i64::from(arch.input_bytes),
        ];
        let mut floats = vec![0f32; ROWS * width];
        let mut vectors: Vec<f32> = Vec::with_capacity(logs * width);
        let mut written = 0usize;
        let measured = timed(&name, ready, placement, logs, |stages| {
            vectors.clear();
            for chunk in texts.chunks(ROWS) {
                let started = Instant::now();
                for (row, text) in chunk.iter().enumerate() {
                    image.write(&fixture.codec, text, ROWS, row, &mut values);
                }
                for row in chunk.len()..written {
                    image.clear_row(ROWS, row, &mut values);
                }
                written = chunk.len();
                let filled = Instant::now();
                let tensor = TensorRef::from_array_view((dims.clone(), &values[..])).unwrap();
                let handed = Instant::now();
                let outputs = session
                    .run(ort::inputs![input_q.tensor.as_str() => tensor])
                    .unwrap();
                let ran = Instant::now();
                let at = vectors.len();
                vectors.resize(at + chunk.len() * width, 0.0);
                if both {
                    let (_, bytes) = outputs[0].try_extract_tensor::<u8>().unwrap();
                    for (value, byte) in floats.iter_mut().zip(bytes) {
                        *value = dequantize_uint8(*byte, output_q.scale, output_q.zero_point as u8);
                    }
                    read_rows(&floats, ROWS, chunk.len(), &mut vectors[at..]);
                } else {
                    let (_, out) = outputs[0].try_extract_tensor::<f32>().unwrap();
                    read_rows(out, ROWS, chunk.len(), &mut vectors[at..]);
                }
                let read = Instant::now();
                stages.codec += (filled - started).as_secs_f64();
                stages.hand += (handed - filled).as_secs_f64();
                stages.run += (ran - handed).as_secs_f64();
                stages.read += (read - ran).as_secs_f64();
            }
            checksum(&vectors)
        });
        report(&measured, logs);
        if let Some(first) = &reference {
            let equal = first == &vectors;
            println!("{TAG}: {name}: vectors bit-identical to the float-input path: {equal}");
            if !equal {
                let differing = first.iter().zip(&vectors).filter(|(a, b)| a != b).count();
                println!(
                    "{TAG}: {name}: {differing} of {} values differ",
                    first.len()
                );
            }
        }
    }

    // --- Input and output bound once (IO binding). ---
    let name = format!("rows {ROWS}, float input, bound once");
    if selected(&name) {
        let image_model = onnx_edit::with_rows_as_height(&fixture.model, ROWS as u32).unwrap();
        let key = format!("throughput-h{ROWS}");
        let opened = fixture
            .rig
            .open(
                Model::Bytes(&image_model),
                &Open {
                    cache_key: &key,
                    ..Open::default()
                },
            )
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let placement = placement_text(&opened.placement);
        let ready = opened.seconds;
        let mut session = opened.session;
        let arch = fixture.codec.arch();
        let shape = [
            1usize,
            arch.channels as usize,
            ROWS,
            arch.input_bytes as usize,
        ];
        let attempt = (|| -> Result<Measured, ort::Error> {
            let allocator = Allocator::default();
            let mut input = Tensor::<f32>::new(&allocator, shape)?;
            let output = Tensor::<f32>::new(&allocator, [1usize, width, ROWS, 1])?;
            let mut binding = session.create_binding()?;
            binding.bind_output(fixture.interface.output.name.as_str(), output)?;
            let mut image = ImageInput::float(&fixture.codec);
            let mut vectors: Vec<f32> = Vec::with_capacity(logs * width);
            let mut written = 0usize;
            let measured = timed(&name, ready, placement.clone(), logs, |stages| {
                vectors.clear();
                for chunk in texts.chunks(ROWS) {
                    let started = Instant::now();
                    {
                        let (_, values) = input.extract_tensor_mut();
                        for (row, text) in chunk.iter().enumerate() {
                            image.write(&fixture.codec, text, ROWS, row, values);
                        }
                        for row in chunk.len()..written {
                            image.clear_row(ROWS, row, values);
                        }
                        written = chunk.len();
                    }
                    let filled = Instant::now();
                    binding
                        .bind_input(fixture.interface.input.name.as_str(), &input)
                        .unwrap();
                    let handed = Instant::now();
                    let outputs = session.run_binding(&binding).unwrap();
                    let ran = Instant::now();
                    let (_, out) = outputs[0].try_extract_tensor::<f32>().unwrap();
                    let at = vectors.len();
                    vectors.resize(at + chunk.len() * width, 0.0);
                    read_rows(out, ROWS, chunk.len(), &mut vectors[at..]);
                    let read = Instant::now();
                    stages.codec += (filled - started).as_secs_f64();
                    stages.hand += (handed - filled).as_secs_f64();
                    stages.run += (ran - handed).as_secs_f64();
                    stages.read += (read - ran).as_secs_f64();
                }
                checksum(&vectors)
            });
            if let Some(first) = &reference {
                println!(
                    "{TAG}: {name}: vectors bit-identical to the tensor-per-run path: {}",
                    first == &vectors
                );
            }
            Ok(measured)
        })();
        match attempt {
            Ok(measured) => report(&measured, logs),
            Err(error) => println!("{TAG}: {name}: not available: {error}"),
        }
    }

    // --- Intra-op threads of the session. ---
    for threads in [1usize, 4] {
        let name = format!("rows {ROWS}, float input, {threads} intra-op thread(s)");
        if !selected(&name) {
            continue;
        }
        let key = format!("throughput-h{ROWS}");
        let mut encoder = HeightEncoder::open(
            &fixture.rig,
            &fixture.model,
            &fixture.codec,
            ROWS,
            &Open {
                cache_key: &key,
                intra_threads: Some(threads),
                ..Open::default()
            },
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut vectors: Vec<f32> = Vec::with_capacity(logs * width);
        let placement = placement_text(&encoder.placement);
        let ready = encoder.ready_seconds;
        let measured = timed(&name, ready, placement, logs, |stages| {
            vectors.clear();
            encoder.encode(&texts, &mut vectors, stages);
            checksum(&vectors)
        });
        report(&measured, logs);
    }

    let _repeated_image_name = repeated_image(&fixture, &texts, logs);

    // --- Several sessions on the NPU at once, each on its own thread. ---
    for sessions in [2usize, 3, 4] {
        let name = format!("rows {ROWS}, float input, {sessions} sessions on {sessions} threads");
        if !selected(&name) {
            continue;
        }
        let key = format!("throughput-h{ROWS}");
        let started = Instant::now();
        let mut encoders: Vec<HeightEncoder> = (0..sessions)
            .map(|_| {
                HeightEncoder::open(
                    &fixture.rig,
                    &fixture.model,
                    &fixture.codec,
                    ROWS,
                    &Open {
                        cache_key: &key,
                        ..Open::default()
                    },
                )
                .unwrap_or_else(|error| panic!("{name}: {error}"))
            })
            .collect();
        let ready = started.elapsed().as_secs_f64();
        let placement = placement_text(&encoders[0].placement);
        // Whole images per session, so that the vectors are those of one session.
        let share = logs.div_ceil(sessions).div_ceil(ROWS) * ROWS;
        let measured = timed(&name, ready, placement, logs, |stages| {
            let parts: Vec<(Vec<f32>, Stages)> = std::thread::scope(|scope| {
                let workers: Vec<_> = encoders
                    .iter_mut()
                    .zip(texts.chunks(share))
                    .map(|(encoder, part)| {
                        scope.spawn(move || {
                            let mut vectors = Vec::with_capacity(part.len() * encoder.width);
                            let mut stages = Stages::default();
                            encoder.encode(part, &mut vectors, &mut stages);
                            (vectors, stages)
                        })
                    })
                    .collect();
                workers
                    .into_iter()
                    .map(|worker| worker.join().unwrap())
                    .collect()
            });
            let mut all = Vec::with_capacity(logs * width);
            for (vectors, part) in parts {
                all.extend_from_slice(&vectors);
                stages.codec += part.codec;
                stages.hand += part.hand;
                stages.run += part.run;
                stages.read += part.read;
            }
            if let Some(first) = &reference {
                assert!(first == &all, "{name}: other vectors than one session");
            }
            checksum(&all)
        });
        report(&measured, logs);
    }

    // --- Sustained: the texts four times over, in one run, at the rows of the gate. ---
    let name = format!(
        "rows {ROWS}, float input, sustained over {} texts",
        4 * logs
    );
    if selected(&name) {
        let key = format!("throughput-h{ROWS}");
        let mut encoder = HeightEncoder::open(
            &fixture.rig,
            &fixture.model,
            &fixture.codec,
            ROWS,
            &Open {
                cache_key: &key,
                ..Open::default()
            },
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        let repeated: Vec<&str> = texts.iter().cycle().take(4 * logs).copied().collect();
        let mut vectors: Vec<f32> = Vec::with_capacity(repeated.len() * width);
        let placement = placement_text(&encoder.placement);
        let ready = encoder.ready_seconds;
        let measured = timed(&name, ready, placement, repeated.len(), |stages| {
            vectors.clear();
            encoder.encode(&repeated, &mut vectors, stages);
            checksum(&vectors)
        });
        report(&measured, repeated.len());
        let mut slowest = measured.rates.clone();
        slowest.sort_by(f64::total_cmp);
        assert!(
            cfg!(debug_assertions) || slowest[0] >= 1_000.0,
            "requirement 4.2 asks for at least 1,000 logs per second sustained; the slowest \
             run gave {:.0}",
            slowest[0]
        );
    }
}
