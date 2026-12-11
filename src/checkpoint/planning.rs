//! Pure immutable checkpoint planning and canonical JSON page encoding.
use super::*;

/// An immutable encoded child. Plaintext is explicit and never formatted via Debug.
enum CheckpointPayload<'a> {
    Owned(Bytes),
    Borrowed(&'a [u8]),
}
pub struct CheckpointChild<'a> {
    key: String,
    plaintext: CheckpointPayload<'a>,
}
impl CheckpointChild<'_> {
    pub fn key(&self) -> &str {
        &self.key
    }
    pub fn plaintext(&self) -> &[u8] {
        match &self.plaintext {
            CheckpointPayload::Owned(bytes) => bytes,
            CheckpointPayload::Borrowed(bytes) => bytes,
        }
    }
    pub(super) fn upload_bytes(&self) -> Bytes {
        match &self.plaintext {
            CheckpointPayload::Owned(bytes) => bytes.clone(),
            CheckpointPayload::Borrowed(bytes) => Bytes::copy_from_slice(bytes),
        }
    }
}
struct PlannedFile {
    name: String,
    bytes: u64,
    sha256: String,
    chunks: std::ops::Range<usize>,
}
/// Pure encoded checkpoint input. It is neither a durable selection nor a transfer
/// grant. Retain these exact bytes for native retry; native Tantivy regeneration
/// from logical records is not an identity contract.
pub struct CheckpointPlan<'a> {
    pub(super) id: IndexId,
    schema: IndexSchema,
    pub(super) indexed_through: u64,
    pub(super) prefix: String,
    pub(super) record_page_ranges: Vec<RecordPageRange>,
    files: Vec<PlannedFile>,
    pub(super) children: Vec<CheckpointChild<'a>>,
    plaintext_bytes: u64,
}
impl<'a> CheckpointPlan<'a> {
    pub fn children(&self) -> &[CheckpointChild<'a>] {
        &self.children
    }
    /// Child plaintext only: <=16MiB canonical pages +32MiB native files.
    /// The native bytes are borrowed, canonical encoded pages owned. Original
    /// corpus/archive ownership, allocation overhead and manifest bytes separate.
    pub fn plaintext_bytes(&self) -> u64 {
        self.plaintext_bytes
    }
    /// Compose only from the selected exact physical references in plan order.
    /// No provider I/O. Arbitrary caller references remain untrusted input.
    pub fn manifest(&self, references: &[ObjectRef]) -> Result<CheckpointChild<'static>> {
        self.manifest_with_ranges(references, false, None, None)
    }

    pub(super) fn manifest_with_ranges(
        &self,
        references: &[ObjectRef],
        indexed: bool,
        centroids: Option<Vec<centroid_blocks::Cluster>>,
        page_watermarks: Option<Vec<u64>>,
    ) -> Result<CheckpointChild<'static>> {
        if references.len() != self.children.len() {
            return Err(Error::Invalid("checkpoint reference count".into()));
        }
        let canonical_pages = page_watermarks.as_ref().map_or(0, Vec::len);
        for (child, reference) in self.children.iter().zip(references).skip(canonical_pages) {
            checked_reference(reference, &child.key)?;
        }
        let mut checkpoint = Checkpoint {
            format_version: if page_watermarks.is_some() {
                REUSABLE_MANIFEST_VERSION
            } else if centroids.is_some() {
                centroid_blocks::MANIFEST_VERSION
            } else if indexed {
                INDEXED_MANIFEST_VERSION
            } else {
                FORMAT_VERSION
            },
            index: self.id.clone(),
            schema: self.schema.clone(),
            indexed_through: self.indexed_through,
            records_pages: references[..self.record_page_ranges.len()].to_vec(),
            record_page_ranges: indexed.then(|| self.record_page_ranges.clone()),
            centroids,
            scaled_flat: None,
            hierarchical_ivf: None,
            delta_segments: None,
            l0_centers_cache: None,
            page_watermarks,
            lexical_pack: None,
            record_directory: None,
            centroid_directory: None,
            lexical_packs: None,
            text_files: self
                .files
                .iter()
                .map(|file| FileRef {
                    name: file.name.clone(),
                    bytes: file.bytes,
                    sha256: file.sha256.clone(),
                    chunks: references[file.chunks.clone()].to_vec(),
                })
                .collect(),
        };
        validate_checkpoint(
            &checkpoint,
            &self.id,
            &self.schema,
            self.indexed_through,
            &self.prefix,
        )?;
        let payload = encode_manifest_within_limit(&mut checkpoint)?;
        Ok(CheckpointChild {
            key: format!("{}/manifest", self.prefix),
            plaintext: CheckpointPayload::Owned(Bytes::from(payload)),
        })
    }
}
/// Complete validation/encoding before provider mutation; caller pins a stable
/// canonical checkpoint prefix. Existing save_checkpoint still chooses a fresh UUID.
pub fn plan_checkpoint<'a>(
    id: &IndexId,
    schema: &IndexSchema,
    indexed_through: u64,
    records: &BTreeMap<String, VersionedDocument>,
    archive: &'a TextArchive,
    prefix: &str,
) -> Result<CheckpointPlan<'a>> {
    plan_checkpoint_with_boundaries(id, schema, indexed_through, records, archive, prefix, &[])
}

pub(super) fn plan_checkpoint_with_boundaries<'a>(
    id: &IndexId,
    schema: &IndexSchema,
    indexed_through: u64,
    records: &BTreeMap<String, VersionedDocument>,
    archive: &'a TextArchive,
    prefix: &str,
    boundaries: &[RecordPageRange],
) -> Result<CheckpointPlan<'a>> {
    query::validate_id(id)?;
    query::validate_schema(schema)?;
    validate_archive(archive)?;
    s3v_format::layout::validate_checkpoint_prefix(id, prefix)
        .map_err(|_| Error::Invalid("checkpoint prefix".into()))?;
    let pages = encode_pages(id, schema, indexed_through, records, boundaries)?;
    let mut record_page_ranges = Vec::with_capacity(pages.len());
    let mut children = Vec::with_capacity(pages.len() + MAX_TEXT_CHUNKS);
    let mut plaintext_bytes = 0u64;
    for (page, (plaintext, range)) in pages.into_iter().enumerate() {
        record_page_ranges.push(range);
        plaintext_bytes += plaintext.len() as u64;
        children.push(CheckpointChild {
            key: format!("{prefix}/records/{page}"),
            plaintext: CheckpointPayload::Owned(plaintext),
        });
    }
    let mut files = Vec::with_capacity(archive.files.len());
    for (file_number, file) in archive.files.iter().enumerate() {
        let start = children.len();
        // Borrow native bytes immutably: no additional 32MiB archive copy.
        // The provider adapter copies at most one 1MiB chunk for its owned future.
        plaintext_bytes += file.bytes.len() as u64;
        for (chunk, payload) in file.bytes.chunks(MAX_BATCH_BYTES).enumerate() {
            children.push(CheckpointChild {
                key: format!("{prefix}/text/{file_number}/{chunk}"),
                plaintext: CheckpointPayload::Borrowed(payload),
            });
        }
        files.push(PlannedFile {
            name: file.name.clone(),
            bytes: file.bytes.len() as u64,
            sha256: checksum(&file.bytes),
            chunks: start..children.len(),
        });
    }
    Ok(CheckpointPlan {
        id: id.clone(),
        schema: schema.clone(),
        indexed_through,
        prefix: prefix.into(),
        record_page_ranges,
        files,
        children,
        plaintext_bytes,
    })
}

pub(super) fn new_prefix(id: &IndexId) -> String {
    format!(
        "v1/tenants/{}/indexes/{}/checkpoints/{}",
        id.tenant,
        id.index,
        uuid::Uuid::new_v4()
    )
}

fn validate_archive(archive: &TextArchive) -> Result<()> {
    if archive.format_version != FORMAT_VERSION {
        return Err(Error::Invalid("unsupported text archive version".into()));
    }
    if archive.files.len() > MAX_ARCHIVE_FILES {
        return Err(Error::Capacity("text archive file count".into()));
    }
    let mut names = BTreeSet::new();
    let mut bytes = 0usize;
    let mut chunks = 0usize;
    for file in &archive.files {
        if !valid_filename(&file.name) || !names.insert(&file.name) {
            return Err(Error::Invalid(
                "invalid or duplicate text archive filename".into(),
            ));
        }
        bytes = bytes
            .checked_add(file.bytes.len())
            .ok_or_else(|| Error::Capacity("text archive byte overflow".into()))?;
        chunks = chunks
            .checked_add(file.bytes.len().div_ceil(MAX_BATCH_BYTES))
            .ok_or_else(|| Error::Capacity("text archive chunk overflow".into()))?;
        if bytes > MAX_ARCHIVE_BYTES || chunks > MAX_TEXT_CHUNKS {
            return Err(Error::Capacity("text archive bytes/chunks".into()));
        }
    }
    Ok(())
}

pub(super) fn encode_pages(
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    records: &BTreeMap<String, VersionedDocument>,
    boundaries: &[RecordPageRange],
) -> Result<Vec<(Bytes, RecordPageRange)>> {
    s3v_format::checkpoint::encode_canonical_pages(id, schema, cursor, records, boundaries)
        .map_err(Error::from)
}
