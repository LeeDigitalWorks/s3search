//! Deterministic synthetic lexical terms for real Tantivy capacity fixtures.
use s3search::{
    Error, Result,
    model::{Document, IndexSchema, Metric, VersionedDocument},
};
use std::collections::BTreeMap;
pub(crate) const PROFILE: &str = "short-token-affine-v1";
pub(crate) const DOCUMENTS: usize = 252;
const TEXT_BYTES: usize = 64 * 1024;
/// All source tokens are8 lowercase alphanumeric bytes (<default40-byte length
/// filter), separated by spaces. The odd32-bit affine permutation is bijective:
/// selected global token ordinals never duplicate an original unique term.
fn unique_token(ordinal: u32) -> String {
    let mut number = ordinal.wrapping_mul(0x9e3779b1).wrapping_add(0x85ebca6b);
    let mut output = *b"u0000000";
    for place in (1..8).rev() {
        let digit = (number % 36) as u8;
        output[place] = if digit < 10 {
            b'0' + digit
        } else {
            b'a' + digit - 10
        };
        number /= 36;
    }
    String::from_utf8(output.to_vec()).expect("fixed ASCII synthetic token")
}
pub(crate) struct Corpus {
    pub(crate) documents: Vec<Document>,
    pub(crate) unique_terms: u64,
    pub(crate) total_terms: u64,
}
impl Corpus {
    pub(crate) fn records(&self) -> BTreeMap<String, VersionedDocument> {
        self.documents
            .iter()
            .cloned()
            .enumerate()
            .map(|(n, document)| {
                (
                    document.key.clone(),
                    VersionedDocument {
                        sequence: n as u64 + 1,
                        document,
                    },
                )
            })
            .collect()
    }
}
pub(crate) fn schema() -> IndexSchema {
    IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    }
}
/// Unique fraction is exact by global ordinal modulo256; repeat00 fills other
/// positions as real searchable text. No archive bytes are synthesized/padded.
pub(crate) fn corpus(unique_per_256: u16) -> Result<Corpus> {
    if unique_per_256 > 256 {
        return Err(Error::Invalid("lexical corpus unique fraction".into()));
    }
    let mut total = 0u32;
    let mut unique = 0u64;
    let mut documents = Vec::with_capacity(DOCUMENTS);
    for n in 0..DOCUMENTS {
        let mut text = format!("needle doc{n:03} ");
        while text.len() + 9 <= TEXT_BYTES {
            if total % 256 < u32::from(unique_per_256) {
                text.push_str(&unique_token(total));
                unique += 1;
            } else {
                text.push_str("repeat00");
            }
            text.push(' ');
            total = total
                .checked_add(1)
                .expect("bounded252-document token count");
        }
        text.extend(std::iter::repeat_n(' ', TEXT_BYTES - text.len()));
        documents.push(Document {
            key: format!("document{n:03}"),
            vector: vec![1., 2.],
            metadata: BTreeMap::new(),
            text: Some(text),
        });
    }
    Ok(Corpus {
        documents,
        unique_terms: unique,
        total_terms: u64::from(total),
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn token_golden_and_intrinsic_short_term_contract() {
        assert_eq!(PROFILE, "short-token-affine-v1");
        assert_eq!(unique_token(0), "u115p7cb");
        let sample = (0..4096)
            .map(unique_token)
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(sample.len(), 4096);
        assert!(sample.iter().all(|s| {
            s.len() == 8
                && s.bytes()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        }));
    }
    #[test]
    fn real_source_documents_are_exactly_bounded_and_versioned() {
        let actual = corpus(64).unwrap();
        assert_eq!(actual.documents.len(), 252);
        assert!(
            actual
                .documents
                .iter()
                .all(|d| d.text.as_ref().unwrap().len() == 65536)
        );
        assert!(actual.unique_terms > 0 && actual.unique_terms < actual.total_terms);
        let records = actual.records();
        assert_eq!(records.len(), DOCUMENTS);
        assert_eq!(records["document000"].sequence, 1);
        assert_eq!(records["document251"].sequence, 252);
        assert_eq!(schema().dimension, 2);
        assert!(
            matches!(corpus(257),Err(Error::Invalid(reason))if reason=="lexical corpus unique fraction")
        );
    }
}
