//! Bounded loader for pre-packaged real Cohere Wikipedia demo datasets.
use crate::{
    Error, Result,
    model::{Document, Metric},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader},
    path::Path,
};

const MAX_DEMO_DOCS: usize = 100_000;
const MAX_DEMO_QUERIES: usize = 1_024;
const MAX_DEMO_LIVE_INSERTS: usize = 1_024;
const MAX_DEMO_JSON_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DemoManifest {
    pub format_version: u32,
    pub name: String,
    pub dataset: String,
    pub config: String,
    pub dimension: usize,
    pub metric: Metric,
    pub doc_count: usize,
    pub query_count: usize,
    pub live_insert_count: usize,
    pub categories: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DemoQuerySpec {
    pub id: String,
    pub title: String,
    pub text_query: String,
    pub category: String,
    pub vector: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DemoLiveInsert {
    pub key: String,
    pub title: String,
    pub url: String,
    pub wiki_id: String,
    pub category: String,
    pub word_count: u64,
    pub text: String,
    pub text_query: String,
    pub vector: Vec<f32>,
}

impl DemoLiveInsert {
    pub fn to_document(&self) -> Document {
        Document {
            key: self.key.clone(),
            vector: self.vector.clone(),
            metadata: article_metadata(
                &self.title,
                &self.url,
                &self.wiki_id,
                &self.category,
                self.word_count,
            ),
            text: Some(self.text.clone()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DemoDataset {
    pub manifest: DemoManifest,
    pub documents: Vec<Document>,
    pub queries: Vec<DemoQuerySpec>,
    pub live_inserts: Vec<DemoLiveInsert>,
}

#[derive(Deserialize)]
struct RawDocLine {
    key: String,
    title: String,
    url: String,
    wiki_id: String,
    category: String,
    word_count: u64,
    text: String,
}

pub(crate) fn article_metadata(
    title: &str,
    url: &str,
    wiki_id: &str,
    category: &str,
    word_count: u64,
) -> BTreeMap<String, Value> {
    BTreeMap::from([
        ("title".into(), json!(title)),
        ("url".into(), json!(url)),
        ("wiki_id".into(), json!(wiki_id)),
        ("category".into(), json!(category)),
        ("word_count".into(), json!(word_count)),
        ("source".into(), json!("cohere-wikipedia")),
    ])
}

fn validate_vector(vector: &[f32], dimension: usize, metric: Metric, label: &str) -> Result<()> {
    if vector.len() != dimension {
        return Err(Error::Invalid(format!(
            "{label} vector dimension {} != manifest dimension {dimension}",
            vector.len()
        )));
    }
    let mut norm_sq = 0.0_f64;
    for &value in vector {
        if !value.is_finite() {
            return Err(Error::Invalid(format!(
                "{label} vector contains non-finite value"
            )));
        }
        let d = f64::from(value);
        norm_sq += d * d;
    }
    if metric == Metric::Cosine && (!norm_sq.is_finite() || norm_sq <= 0.0) {
        return Err(Error::Invalid(format!(
            "{label} cosine vector must have positive finite norm"
        )));
    }
    Ok(())
}

fn read_bounded_bytes(path: &Path, limit: u64, label: &str) -> Result<Vec<u8>> {
    let meta = fs::metadata(path)
        .map_err(|e| Error::Invalid(format!("missing {label} ({}): {e}", path.display())))?;
    if meta.len() > limit {
        return Err(Error::Capacity(format!("{label} exceeds byte limit")));
    }
    fs::read(path).map_err(|e| Error::Invalid(format!("failed reading {label}: {e}")))
}

impl DemoDataset {
    pub fn load(dir: &Path) -> Result<Self> {
        let manifest_bytes = read_bounded_bytes(
            &dir.join("manifest.json"),
            MAX_DEMO_JSON_BYTES,
            "manifest.json",
        )?;
        let manifest: DemoManifest = serde_json::from_slice(&manifest_bytes)?;
        if manifest.format_version != 1 {
            return Err(Error::Invalid(format!(
                "unsupported demo dataset format_version {}",
                manifest.format_version
            )));
        }
        if !(1..=s3v_format::MAX_DIMENSION).contains(&manifest.dimension) {
            return Err(Error::Invalid(format!(
                "demo dataset dimension {} out of range",
                manifest.dimension
            )));
        }
        if manifest.doc_count > MAX_DEMO_DOCS
            || manifest.query_count > MAX_DEMO_QUERIES
            || manifest.live_insert_count > MAX_DEMO_LIVE_INSERTS
        {
            return Err(Error::Capacity("demo dataset exceeds bounds".into()));
        }

        let expected_vector_bytes = manifest
            .doc_count
            .checked_mul(manifest.dimension)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| Error::Invalid("demo vector byte count overflow".into()))?;
        let raw_vectors = read_bounded_bytes(
            &dir.join("vectors.f32"),
            expected_vector_bytes as u64,
            "vectors.f32",
        )?;
        if raw_vectors.len() != expected_vector_bytes {
            return Err(Error::Invalid(format!(
                "vectors.f32 byte length {} != expected {expected_vector_bytes}",
                raw_vectors.len()
            )));
        }

        let docs_file = fs::File::open(dir.join("docs.jsonl"))
            .map_err(|e| Error::Invalid(format!("failed opening docs.jsonl: {e}")))?;
        let reader = BufReader::new(docs_file);
        let mut documents = Vec::with_capacity(manifest.doc_count);
        let stride = manifest.dimension * size_of::<f32>();
        for (idx, line) in reader.lines().enumerate() {
            let line =
                line.map_err(|e| Error::Invalid(format!("failed reading docs.jsonl: {e}")))?;
            if line.trim().is_empty() {
                return Err(Error::Invalid(
                    "docs.jsonl must not contain empty lines".into(),
                ));
            }
            if idx >= manifest.doc_count {
                return Err(Error::Invalid(
                    "docs.jsonl contains more records than manifest doc_count".into(),
                ));
            }
            let parsed: RawDocLine = serde_json::from_str(&line)?;
            let slice = &raw_vectors[idx * stride..(idx + 1) * stride];
            let mut vector = Vec::with_capacity(manifest.dimension);
            for chunk in slice.chunks_exact(size_of::<f32>()) {
                let bytes: [u8; 4] = chunk.try_into().expect("4-byte float chunk");
                vector.push(f32::from_le_bytes(bytes));
            }
            validate_vector(&vector, manifest.dimension, manifest.metric, &parsed.key)?;
            documents.push(Document {
                key: parsed.key,
                vector,
                metadata: article_metadata(
                    &parsed.title,
                    &parsed.url,
                    &parsed.wiki_id,
                    &parsed.category,
                    parsed.word_count,
                ),
                text: Some(parsed.text),
            });
        }
        if documents.len() != manifest.doc_count {
            return Err(Error::Invalid(format!(
                "docs.jsonl count {} != manifest doc_count {}",
                documents.len(),
                manifest.doc_count
            )));
        }

        let queries_bytes = read_bounded_bytes(
            &dir.join("queries.json"),
            MAX_DEMO_JSON_BYTES,
            "queries.json",
        )?;
        let queries: Vec<DemoQuerySpec> = serde_json::from_slice(&queries_bytes)?;
        if queries.len() != manifest.query_count {
            return Err(Error::Invalid(format!(
                "queries.json count {} != manifest query_count {}",
                queries.len(),
                manifest.query_count
            )));
        }
        for query in &queries {
            validate_vector(
                &query.vector,
                manifest.dimension,
                manifest.metric,
                &query.id,
            )?;
        }

        let live_bytes = read_bounded_bytes(
            &dir.join("live_inserts.json"),
            MAX_DEMO_JSON_BYTES,
            "live_inserts.json",
        )?;
        let live_inserts: Vec<DemoLiveInsert> = serde_json::from_slice(&live_bytes)?;
        if live_inserts.len() != manifest.live_insert_count {
            return Err(Error::Invalid(format!(
                "live_inserts.json count {} != manifest live_insert_count {}",
                live_inserts.len(),
                manifest.live_insert_count
            )));
        }
        for insert in &live_inserts {
            validate_vector(
                &insert.vector,
                manifest.dimension,
                manifest.metric,
                &insert.key,
            )?;
        }

        Ok(Self {
            manifest,
            documents,
            queries,
            live_inserts,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_sample_bundle(dir: &Path, dim: usize, doc_count: usize) {
        let manifest = DemoManifest {
            format_version: 1,
            name: "cohere-wiki-test".into(),
            dataset: "CohereLabs/wikipedia-2023-11-embed-multilingual-v3".into(),
            config: "simple".into(),
            dimension: dim,
            metric: Metric::Cosine,
            doc_count,
            query_count: 1,
            live_insert_count: 1,
            categories: vec!["science".into()],
        };
        fs::write(
            dir.join("manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();

        let mut vec_bytes = Vec::new();
        let mut docs_lines = String::new();
        for i in 0..doc_count {
            for d in 0..dim {
                let v = if d == i % dim { 1.0_f32 } else { 0.1_f32 };
                vec_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let line = json!({
                "key": format!("wiki-{i:05}"),
                "title": format!("Title {i}"),
                "url": format!("https://simple.wikipedia.org/wiki/Title_{i}"),
                "wiki_id": format!("{i}"),
                "category": "science",
                "word_count": 42,
                "text": format!("Body text for article {i}"),
            });
            docs_lines.push_str(&line.to_string());
            docs_lines.push('\n');
        }
        fs::write(dir.join("vectors.f32"), &vec_bytes).unwrap();
        fs::write(dir.join("docs.jsonl"), docs_lines).unwrap();
        fs::write(
            dir.join("queries.json"),
            serde_json::to_vec(&vec![DemoQuerySpec {
                id: "q-00".into(),
                title: "Query 0".into(),
                text_query: "article science".into(),
                category: "science".into(),
                vector: vec![1.0; dim],
            }])
            .unwrap(),
        )
        .unwrap();
        fs::write(
            dir.join("live_inserts.json"),
            serde_json::to_vec(&vec![DemoLiveInsert {
                key: "live-00".into(),
                title: "Live Article".into(),
                url: "https://simple.wikipedia.org/wiki/Live_Article".into(),
                wiki_id: "999".into(),
                category: "science".into(),
                word_count: 12,
                text: "Live inserted article content".into(),
                text_query: "live inserted".into(),
                vector: vec![0.5; dim],
            }])
            .unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn loads_valid_bundle_and_builds_live_document() {
        let dir = tempfile::tempdir().unwrap();
        write_sample_bundle(dir.path(), 4, 2);
        let dataset = DemoDataset::load(dir.path()).unwrap();
        assert_eq!(dataset.manifest.doc_count, 2);
        assert_eq!(dataset.documents.len(), 2);
        assert_eq!(
            dataset.documents[0].metadata.get("source"),
            Some(&json!("cohere-wikipedia"))
        );
        assert_eq!(dataset.queries.len(), 1);
        let live_doc = dataset.live_inserts[0].to_document();
        assert_eq!(live_doc.key, "live-00");
        assert_eq!(
            live_doc.metadata.get("source"),
            Some(&json!("cohere-wikipedia"))
        );
        assert_eq!(
            live_doc.text.as_deref(),
            Some("Live inserted article content")
        );
    }

    #[test]
    fn rejects_invalid_version_truncation_count_nan_and_dimension_mismatch() {
        // Wrong format_version.
        let dir = tempfile::tempdir().unwrap();
        write_sample_bundle(dir.path(), 4, 2);
        let mut manifest: DemoManifest =
            serde_json::from_slice(&fs::read(dir.path().join("manifest.json")).unwrap()).unwrap();
        manifest.format_version = 2;
        fs::write(
            dir.path().join("manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            DemoDataset::load(dir.path()),
            Err(Error::Invalid(_))
        ));

        // Truncated vectors.f32.
        let dir = tempfile::tempdir().unwrap();
        write_sample_bundle(dir.path(), 4, 2);
        let mut raw = fs::read(dir.path().join("vectors.f32")).unwrap();
        raw.pop();
        fs::write(dir.path().join("vectors.f32"), raw).unwrap();
        assert!(matches!(
            DemoDataset::load(dir.path()),
            Err(Error::Invalid(_))
        ));

        // docs.jsonl count mismatch.
        let dir = tempfile::tempdir().unwrap();
        write_sample_bundle(dir.path(), 4, 2);
        let docs = fs::read_to_string(dir.path().join("docs.jsonl")).unwrap();
        let first_line = docs.lines().next().unwrap().to_owned() + "\n";
        fs::write(dir.path().join("docs.jsonl"), first_line).unwrap();
        assert!(matches!(
            DemoDataset::load(dir.path()),
            Err(Error::Invalid(_))
        ));

        // NaN vector.
        let dir = tempfile::tempdir().unwrap();
        write_sample_bundle(dir.path(), 4, 1);
        let mut bad_vec = vec![1.0_f32; 4];
        bad_vec[2] = f32::NAN;
        let bytes: Vec<u8> = bad_vec.into_iter().flat_map(f32::to_le_bytes).collect();
        fs::write(dir.path().join("vectors.f32"), bytes).unwrap();
        assert!(matches!(
            DemoDataset::load(dir.path()),
            Err(Error::Invalid(_))
        ));

        // Query dimension mismatch.
        let dir = tempfile::tempdir().unwrap();
        write_sample_bundle(dir.path(), 4, 1);
        fs::write(
            dir.path().join("queries.json"),
            serde_json::to_vec(&vec![DemoQuerySpec {
                id: "q-00".into(),
                title: "Bad".into(),
                text_query: "bad".into(),
                category: "science".into(),
                vector: vec![1.0; 3],
            }])
            .unwrap(),
        )
        .unwrap();
        assert!(matches!(
            DemoDataset::load(dir.path()),
            Err(Error::Invalid(_))
        ));
    }
}
