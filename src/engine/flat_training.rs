//! Trusted offline entry point for training against an immutable native slot cut.
use super::{Engine, Principal};
use crate::{
    Error, Result,
    checkpoint::{
        BuildPageBudget, TrainingReservation,
        flat_training::FlatCutInput,
        scaled_flat::{PostingPages, ScaledPostings},
    },
    model::{IndexId, MAX_BATCH_BYTES, Snapshot},
};
use s3v_format::{
    checkpoint::{encode_packed_record_frame, packed_page_prefix, packed_record_frame_bytes},
    layout::MAX_SCALED_FLAT_DIMENSION,
};
use s3v_index::{FlatCentroids, FlatSample, FlatTrainingOptions, FlatTrainingPlan, TrainingPass};
use serde::Serialize;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
pub struct FlatCutTrainingOptions {
    pub trainer: FlatTrainingOptions,
    pub max_input_objects: usize,
    pub max_input_bytes: u64,
    pub timeout: Duration,
}

impl Default for FlatCutTrainingOptions {
    fn default() -> Self {
        Self {
            trainer: FlatTrainingOptions {
                target_posting_bytes: MAX_BATCH_BYTES,
                samples_per_centroid: 32,
                max_distance_coordinates: 100_000_000_000,
                seed: 2026,
            },
            max_input_objects: 4096,
            max_input_bytes: 3 * 1024 * 1024 * 1024,
            timeout: Duration::from_secs(270),
        }
    }
}

impl FlatCutTrainingOptions {
    pub(super) fn validate(self) -> Result<()> {
        self.trainer.validate()?;
        if self.timeout.is_zero()
            || self.timeout > Duration::from_secs(270)
            || self.max_input_objects == 0
            || self.max_input_bytes == 0
        {
            return Err(Error::Invalid("invalid sealed-cut training limits".into()));
        }
        Ok(())
    }
}

#[derive(Debug, Serialize)]
pub struct FlatTrainingReport {
    pub index: IndexId,
    pub schema: crate::model::IndexSchema,
    pub cut: s3v_proto::SlotCutIdentity,
    pub cursor: u64,
    pub plan: FlatTrainingPlan,
    pub input_objects: usize,
    pub input_bytes: u64,
    pub validation_bytes: usize,
    pub elapsed_ms: u64,
    pub training_ms: u64,
    pub assignment_ms: u64,
    pub assigned_rows: usize,
    pub assignment_loss: f64,
    pub training_passes: [TrainingPass; 3],
    pub centers: Vec<Vec<f64>>,
    pub postings: Vec<FlatPosting>,
}

#[derive(Debug, Default, Serialize)]
pub struct FlatPosting {
    pub rows: usize,
    pub pages: usize,
    pub encoded_bytes: u64,
    pub largest_page_bytes: usize,
    #[serde(skip)]
    pub(crate) current_page_bytes: usize,
}

impl Engine {
    /// Train and assign on one authenticated cut without publishing a route.
    /// Intended for offline qualification through the trusted Engine boundary.
    pub async fn train_flat_centroids(
        &self,
        principal: &Principal,
        id: &IndexId,
        options: FlatCutTrainingOptions,
    ) -> Result<FlatTrainingReport> {
        principal.authorize(id)?;
        options.validate()?;
        if !self.metadata.supports_lifecycle() {
            return Err(Error::Invalid(
                "flat training requires lifecycle metadata".into(),
            ));
        }
        let _background = self
            .background
            .try_acquire()
            .map_err(|_| Error::Capacity("background operations".into()))?;
        let _operation = self.admit()?;
        let deadline = Instant::now() + options.timeout;
        tokio::time::timeout(
            options.timeout,
            self.with_snapshot(id, |snapshot| {
                self.train_snapshot(id, snapshot, options, deadline, None)
            }),
        )
        .await
        .map_err(|_| Error::Capacity("flat centroid training deadline".into()))??
        .map(|(report, _)| report)
        .ok_or_else(|| Error::Corrupt("offline training did not return a report".into()))
    }

    pub(super) async fn train_serving_flat_cut(
        &self,
        id: &IndexId,
        snapshot: Snapshot,
        options: FlatCutTrainingOptions,
    ) -> Result<Option<ScaledPostings>> {
        if snapshot.schema.dimension > MAX_SCALED_FLAT_DIMENSION
            || snapshot.cursor < s3v_index::MIN_RECORDS as u64
        {
            return Ok(None);
        }
        let trained = self
            .train_snapshot(
                id,
                snapshot,
                options,
                Instant::now() + options.timeout,
                Some(self.page_budget.clone()),
            )
            .await?;
        Ok(trained.map(|(report, pages)| {
            pages
                .expect("serving training builds posting pages")
                .finish(report.centers, options.trainer)
        }))
    }

    async fn train_snapshot(
        &self,
        id: &IndexId,
        snapshot: Snapshot,
        options: FlatCutTrainingOptions,
        deadline: Instant,
        build_pages: Option<BuildPageBudget>,
    ) -> Result<Option<(FlatTrainingReport, Option<PostingPages>)>> {
        let started = Instant::now();
        let cut = snapshot
            .slot_cut
            .clone()
            .ok_or_else(|| Error::Invalid("flat training requires a native sealed cut".into()))?;
        let schema = snapshot.schema.clone();
        let cursor = snapshot.cursor;
        let input = FlatCutInput::open(
            self.blobs.as_ref(),
            id,
            snapshot,
            &self.decoded_wal_batch_budget,
            options.max_input_objects,
            options.max_input_bytes,
        )
        .await?;
        let words = usize::try_from(cursor.div_ceil(64))
            .ok()
            .and_then(|words| {
                words
                    .checked_mul(size_of::<u64>())
                    .map(|bytes| (words, bytes))
            })
            .ok_or_else(|| Error::Capacity("flat centroid sequence validation".into()))?;
        let (words, validation_bytes) = words;
        let reservation = self
            .centroid_training_budget
            .try_reserve(validation_bytes)?;
        let mut sequences = Vec::new();
        sequences
            .try_reserve_exact(words)
            .map_err(|_| Error::Capacity("flat centroid sequence validation".into()))?;
        sequences.resize(words, 0);
        let population = input
            .fold(
                &self.background_cpu,
                deadline,
                Population {
                    sequences,
                    rows: 0,
                    bytes: 0,
                    _reservation: reservation,
                },
                |state, record, live| {
                    let sequence = record
                        .sequence
                        .checked_sub(1)
                        .ok_or_else(|| Error::Corrupt("zero flat training sequence".into()))?;
                    let word = state
                        .sequences
                        .get_mut((sequence / 64) as usize)
                        .ok_or_else(|| {
                            Error::Corrupt("flat training sequence exceeds cut".into())
                        })?;
                    let bit = 1 << (sequence % 64);
                    if *word & bit != 0 {
                        return Err(Error::Corrupt("duplicate flat training sequence".into()));
                    }
                    *word |= bit;
                    if live {
                        state.rows += 1;
                        state.bytes += packed_record_frame_bytes(record)? as u64;
                    }
                    Ok(())
                },
            )
            .await?;
        let (rows, encoded_bytes) = (population.rows, population.bytes);
        drop(population);
        if build_pages.is_some() && rows < s3v_index::MIN_RECORDS {
            return Ok(None);
        }
        let plan = FlatTrainingPlan::new(rows, schema.dimension, encoded_bytes, options.trainer)?;
        let reservation = self
            .centroid_training_budget
            .try_reserve(plan.working_bytes())?;
        let sample = FlatSample::new(plan)?;
        let sample_state = Sampling {
            sample,
            scanned: 0,
            next: 0,
            next_ordinal: plan.sample_ordinal(0),
            _reservation: reservation,
        };
        let sample_state = input
            .fold(
                &self.background_cpu,
                deadline,
                sample_state,
                move |state, record, live| {
                    if !live {
                        return Ok(());
                    }
                    if state.next_ordinal == Some(state.scanned) {
                        state.sample.push(&record.document.vector)?;
                        state.next += 1;
                        state.next_ordinal = plan.sample_ordinal(state.next);
                    }
                    state.scanned += 1;
                    Ok(())
                },
            )
            .await?;
        if sample_state.scanned != rows {
            return Err(Error::Corrupt(
                "flat training sample scan coverage changed".into(),
            ));
        }
        let permit = self
            .background_cpu
            .clone()
            .try_acquire_owned()
            .map_err(|_| Error::Capacity("CPU operations".into()))?;
        let build_schema = schema.clone();
        let training_started = Instant::now();
        let (centroids, reservation) = tokio::task::spawn_blocking(move || {
            let _cpu = permit;
            let Sampling {
                sample,
                _reservation: reservation,
                ..
            } = sample_state;
            let trained = sample.train(&build_schema, deadline)?;
            Ok::<_, Error>((trained, reservation))
        })
        .await
        .map_err(|_| Error::Dependency("flat centroid training worker failed".into()))??;
        let training_ms = training_started.elapsed().as_millis() as u64;
        let assignment_started = Instant::now();
        let prefix_bytes = packed_page_prefix(id, &schema, cursor)?;
        let prefix = prefix_bytes.len();
        let assigned = Assignment {
            centroids,
            postings: (0..plan.clusters())
                .map(|_| FlatPosting::default())
                .collect(),
            pages: build_pages
                .map(|budget| PostingPages::new(plan.clusters(), prefix_bytes, budget)),
            scratch: vec![0.0; schema.dimension],
            rows: 0,
            bytes: 0,
            loss: 0.0,
            _reservation: reservation,
        };
        let assigned = input
            .fold(
                &self.background_cpu,
                deadline,
                assigned,
                move |state, record, live| {
                    if !live {
                        return Ok(());
                    }
                    let (cluster, loss) = state
                        .centroids
                        .assign(&record.document.vector, &mut state.scratch)?;
                    let bytes = if let Some(pages) = &mut state.pages {
                        let frame = encode_packed_record_frame(record)?;
                        state.postings[cluster].append(prefix, frame.len())?;
                        pages.append(cluster, &frame, record)?;
                        frame.len()
                    } else {
                        let bytes = packed_record_frame_bytes(record)?;
                        state.postings[cluster].append(prefix, bytes)?;
                        bytes
                    };
                    state.rows += 1;
                    state.bytes += bytes as u64;
                    state.loss += loss;
                    Ok(())
                },
            )
            .await?;
        if assigned.rows != rows || assigned.bytes != encoded_bytes {
            return Err(Error::Corrupt(
                "flat centroid assignment did not cover the sampled cut".into(),
            ));
        }
        let (centers, training_passes) = assigned.centroids.into_parts();
        Ok(Some((
            FlatTrainingReport {
                index: id.clone(),
                schema,
                cut,
                cursor,
                plan,
                input_objects: input.objects,
                input_bytes: input.bytes,
                validation_bytes,
                elapsed_ms: started.elapsed().as_millis() as u64,
                training_ms,
                assignment_ms: assignment_started.elapsed().as_millis() as u64,
                assigned_rows: rows,
                assignment_loss: assigned.loss,
                training_passes,
                centers,
                postings: assigned.postings,
            },
            assigned.pages,
        )))
    }
}

struct Population {
    sequences: Vec<u64>,
    rows: usize,
    bytes: u64,
    _reservation: TrainingReservation,
}

struct Sampling {
    sample: FlatSample,
    scanned: usize,
    next: usize,
    next_ordinal: Option<usize>,
    _reservation: TrainingReservation,
}

struct Assignment {
    centroids: FlatCentroids,
    postings: Vec<FlatPosting>,
    pages: Option<PostingPages>,
    scratch: Vec<f64>,
    rows: usize,
    bytes: u64,
    loss: f64,
    _reservation: TrainingReservation,
}

impl FlatPosting {
    fn append(&mut self, prefix: usize, framed: usize) -> Result<()> {
        if prefix + framed > MAX_BATCH_BYTES {
            return Err(Error::Capacity(
                "flat centroid record exceeds packed posting page".into(),
            ));
        }
        if self.pages == 0 || self.current_page_bytes + framed > MAX_BATCH_BYTES {
            self.pages += 1;
            self.current_page_bytes = prefix;
            self.encoded_bytes += prefix as u64;
        }
        self.rows += 1;
        self.current_page_bytes += framed;
        self.encoded_bytes += framed as u64;
        self.largest_page_bytes = self.largest_page_bytes.max(self.current_page_bytes);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Document, FORMAT_VERSION, IndexSchema, Metric, VersionedDocument};
    use s3v_format::checkpoint::encode_packed_pages;
    use std::collections::BTreeMap;

    #[test]
    fn flat_posting_split_matches_codec_for_duplicate_vectors() {
        let id = IndexId {
            tenant: "synthetic".into(),
            index: "flat".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 768,
            metric: Metric::Euclidean,
        };
        let records: Vec<_> = (1..=700)
            .map(|sequence| VersionedDocument {
                sequence,
                document: Document {
                    key: format!("key-{sequence:04}"),
                    vector: vec![1.0; schema.dimension],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            })
            .collect();
        let prefix = packed_page_prefix(&id, &schema, 700).unwrap().len();
        let mut posting = FlatPosting::default();
        for record in &records {
            posting
                .append(prefix, packed_record_frame_bytes(record).unwrap())
                .unwrap();
        }
        let pages = encode_packed_pages(&id, &schema, 700, &records).unwrap();
        assert!(pages.len() > 1);
        assert_eq!(posting.rows, records.len());
        assert_eq!(posting.pages, pages.len());
        assert_eq!(
            posting.encoded_bytes,
            pages
                .iter()
                .map(|(bytes, _)| bytes.len() as u64)
                .sum::<u64>()
        );
        assert_eq!(
            posting.largest_page_bytes,
            pages.iter().map(|(bytes, _)| bytes.len()).max().unwrap()
        );
    }
}
