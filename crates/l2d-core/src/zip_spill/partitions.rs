//! The partitions checked and deduplicated: between batches, whether the distinct keys
//! of every partition still fit the room; after the read, every partition reduced to
//! the first record of each key with its count over the archive.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Write};

use crate::error::L2dError;

use super::{
    Partition, RECORD_HEADER, Spill, distinct_keys, failed, keys_fitting, partition_refused,
    record_header,
};

impl Spill {
    /// Checks between batches that every partition's distinct keys can still fit
    /// `room`, the memory the set of one partition may take (module documentation):
    /// a partition whose upper bound is above what `room` holds is counted again when
    /// its rows have at least doubled since its last count.
    ///
    /// [`L2dError::Refused`] when a partition holds more distinct keys than `room`
    /// holds: it could not be deduplicated after the read, so the read stops here. The
    /// message states the memory needed and available. The count's set takes at most
    /// `room`, which is free between batches.
    pub(crate) fn check_partitions(&mut self, room: u64) -> Result<(), L2dError> {
        let most = keys_fitting(room);
        let buffer = self.buffer;
        let Some(partitions) = &mut self.partitions else {
            return Ok(());
        };
        for (index, partition) in partitions.iter_mut().enumerate() {
            let bound =
                partition.counted_distinct + (partition.records - partition.counted_records);
            if bound <= most || partition.records < 2 * partition.counted_records {
                continue;
            }
            let Some(writer) = &mut partition.writer else {
                continue;
            };
            writer
                .flush()
                .map_err(|error| failed("writing", &partition.path, &error))?;
            match distinct_keys(&partition.path, partition.records, most, buffer)? {
                Some(distinct) => {
                    partition.counted_records = partition.records;
                    partition.counted_distinct = distinct;
                }
                None => return Err(partition_refused(index, most, partition.records, room)),
            }
        }
        Ok(())
    }

    /// Deduplicates every partition (module documentation): `distinct-NN.bin` takes
    /// the place of `partition-NN.bin`.
    ///
    /// `room` is the memory the set of one partition may take. [`L2dError::Refused`]
    /// when a partition's distinct keys do not fit it (the room can have shrunk since
    /// the partition was last counted, and its rows since then were not counted); the
    /// message states the memory needed and available.
    pub(crate) fn deduplicate(&mut self, room: u64) -> Result<(), L2dError> {
        let Some(mut partitions) = self.partitions.take() else {
            return Ok(());
        };
        let result = self.deduplicate_partitions(&mut partitions, room);
        self.partitions = Some(partitions);
        result
    }

    fn deduplicate_partitions(
        &mut self,
        partitions: &mut [Partition],
        room: u64,
    ) -> Result<(), L2dError> {
        let buffer = self.buffer;
        for (index, partition) in partitions.iter_mut().enumerate() {
            let Some(mut writer) = partition.writer.take() else {
                continue;
            };
            let path = partition.path.clone();
            writer
                .flush()
                .map_err(|error| failed("writing", &path, &error))?;
            drop(writer);

            // The set holds at most what the room holds: it is made for that many keys
            // (or for the rows, when they are fewer) and never grows.
            let most = keys_fitting(room);
            let refused = || partition_refused(index, most, partition.records, room);
            let mut totals: HashMap<[u8; 16], u32> = HashMap::new();
            totals
                .try_reserve(partition.records.min(most) as usize)
                .map_err(|_| refused())?;

            // First pass: the occurrences of every key.
            let read_failed = |error: std::io::Error| failed("reading", &path, &error);
            let open = || File::open(&path).map(|file| BufReader::with_capacity(buffer, file));
            let mut reader = open().map_err(read_failed)?;
            let mut header = [0u8; RECORD_HEADER];
            for _ in 0..partition.records {
                reader.read_exact(&mut header).map_err(read_failed)?;
                let (key, _, occurrences, length) = record_header(&header);
                reader
                    .seek_relative(i64::from(length))
                    .map_err(read_failed)?;
                if let Some(total) = totals.get_mut(&key) {
                    *total = total.saturating_add(occurrences);
                } else if totals.len() as u64 == most {
                    return Err(refused());
                } else {
                    totals.insert(key, occurrences);
                }
            }
            drop(reader);

            // Second pass: the first record of every key, with its count.
            let distinct_path = self.dir.join(format!("distinct-{index:02}.bin"));
            let mut out = self.new_file(&distinct_path)?;
            let write_failed = |error: std::io::Error| failed("writing", &distinct_path, &error);
            let mut reader = open().map_err(read_failed)?;
            let mut text = Vec::new();
            for _ in 0..partition.records {
                reader.read_exact(&mut header).map_err(read_failed)?;
                let (key, position, _, length) = record_header(&header);
                match totals.remove(&key) {
                    None => reader
                        .seek_relative(i64::from(length))
                        .map_err(read_failed)?,
                    Some(total) => {
                        text.resize(length as usize, 0);
                        reader.read_exact(&mut text).map_err(read_failed)?;
                        out.write_all(&position.to_le_bytes())
                            .and_then(|()| out.write_all(&total.to_le_bytes()))
                            .and_then(|()| out.write_all(&length.to_le_bytes()))
                            .and_then(|()| out.write_all(&text))
                            .map_err(write_failed)?;
                        self.report.spilled_distinct += 1;
                    }
                }
            }
            out.flush().map_err(write_failed)?;
            drop(reader);
            partition.path = distinct_path;
            // The partition is no longer needed; a failure to remove it now is left
            // to the removal at the end.
            let _ = std::fs::remove_file(&path);
        }
        Ok(())
    }
}
