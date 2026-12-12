//! In-memory centroid ranking and candidate evaluation over one snapshot.

use super::{SearchHit, score_records};
use s3v_index::{Centroids, coordinates};
use s3v_proto::{IndexSchema, VersionedDocument};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy)]
pub struct CentroidQuery<'a> {
    pub vector: &'a [f32],
    pub top_k: usize,
    pub probes: usize,
    pub filter: Option<&'a s3v_filter::Filter>,
}

/// Evaluate ranked non-empty centroid probes against the selected WAL overlay.
/// Construction, caching, checkpoint selection and all object I/O stay with the
/// caller. Filtering is retained for other query paths; this legacy in-memory
/// evaluation deliberately preserves its existing unfiltered exact rescoring.
pub fn search_centroids(
    centroids: &Centroids,
    schema: &IndexSchema,
    base: &BTreeMap<String, VersionedDocument>,
    overlay: BTreeMap<String, VersionedDocument>,
    changed: &BTreeSet<&str>,
    query: CentroidQuery<'_>,
) -> super::Result<(Vec<SearchHit>, BTreeMap<String, VersionedDocument>)> {
    let CentroidQuery {
        vector,
        top_k,
        probes,
        ..
    } = query;
    let vector_coordinates = coordinates(schema.metric, vector);
    let ranked = centroids.rank(&vector_coordinates);
    let mut candidates = Vec::new();
    let mut nonempty = 0;
    for (i, _) in ranked {
        let before = candidates.len();
        candidates.extend(
            centroids.keys()[i]
                .iter()
                .filter(|key| !changed.contains(key.as_str()))
                .map(|key| (key, &base[key])),
        );
        nonempty += usize::from(candidates.len() != before);
        if nonempty >= probes && candidates.len() + overlay.len() >= top_k {
            break;
        }
    }
    let hits = score_records(
        schema,
        candidates.into_iter().chain(&overlay),
        vector,
        top_k,
        None,
    )?;
    let records = hits
        .iter()
        .map(|hit| {
            let record = overlay.get(&hit.key).unwrap_or_else(|| &base[&hit.key]);
            (hit.key.clone(), record.clone())
        })
        .collect();
    Ok((hits, records))
}

#[cfg(test)]
mod tests {
    use super::*;
    use s3v_index::MAX_CLUSTERS;
    use s3v_proto::Document;

    #[test]
    fn all_probes_match_exact_cosine_with_deleted_and_replaced_keys() {
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: s3v_proto::Metric::Cosine,
        };
        let make_record = |key: String, vector: Vec<f32>, sequence| {
            (
                key.clone(),
                VersionedDocument {
                    sequence,
                    document: Document {
                        key,
                        vector,
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
            )
        };
        let base: BTreeMap<String, VersionedDocument> = (0..1024)
            .map(|i| make_record(format!("key{i:04}"), vec![1., i as f32], i + 1))
            .collect();
        let index = Centroids::build(&schema, &base).unwrap();
        let overlay = BTreeMap::from([make_record("key0500".into(), vec![1., 0.], 1026)]);
        let mut expected = base.clone();
        expected.remove("key0000");
        expected.extend(overlay.clone());
        let (hits, records) = search_centroids(
            &index,
            &schema,
            &base,
            overlay,
            &BTreeSet::from(["key0000", "key0500"]),
            CentroidQuery {
                filter: None,
                vector: &[1., 0.],
                top_k: 10,
                probes: MAX_CLUSTERS,
            },
        )
        .unwrap();
        let exact = crate::exact_search(&schema, &expected, &[1., 0.], 10, None).unwrap();
        assert_eq!(hits, exact);
        assert_eq!(records["key0500"].sequence, 1026);
        assert!(!records.contains_key("key0000"));
    }
}
