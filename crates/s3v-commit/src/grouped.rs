use crate::{CommitError, Result};
use s3v_proto::{CommitToken, IndexId, WalBatch};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

const PAIRED_PREFIX: &str = "g1_";

pub(crate) fn canonical_http_id(id: &str) -> bool {
    Uuid::parse_str(id).is_ok_and(|uuid| uuid.hyphenated().to_string() == id)
}

/// Encode the ordered HTTP request IDs and mutation counts in one native ID.
pub fn encode_queued_group_id<'a>(
    members: impl IntoIterator<Item = (&'a str, usize)>,
) -> Result<String> {
    s3v_format::queued_group::encode(members)
        .ok_or_else(|| CommitError::Invalid("invalid queued group members".into()))
}

fn members(group_id: &str) -> Option<Vec<(String, usize)>> {
    if !group_id.starts_with(PAIRED_PREFIX) {
        return s3v_format::queued_group::decode(group_id);
    }
    let members = {
        let parts = group_id
            .strip_prefix(PAIRED_PREFIX)?
            .split('_')
            .collect::<Vec<_>>();
        let [first, first_count, second, second_count] = parts.as_slice() else {
            return None;
        };
        vec![
            (first.to_string(), first_count.parse().ok()?),
            (second.to_string(), second_count.parse().ok()?),
        ]
    };
    for (index, (id, count)) in members.iter().enumerate() {
        if *count == 0
            || !canonical_http_id(id)
            || members[..index].iter().any(|(prior, _)| prior == id)
        {
            return None;
        }
    }
    Some(members)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MemberLocator {
    pub format: u32,
    pub index: IndexId,
    pub request_id: String,
    pub batch_digest: String,
    pub group_id: String,
    pub group_digest: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_offset: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mutation_count: Option<u64>,
}

impl MemberLocator {
    pub(crate) fn validate(&self, id: &IndexId, request_id: &str) -> Result<()> {
        let valid_identity = self.index == *id
            && self.request_id == request_id
            && s3v_format::layout::valid_sha256(&self.batch_digest)
            && s3v_format::layout::valid_sha256(&self.group_digest);
        let valid_format = match self.format {
            1 => {
                self.first_offset.is_none()
                    && self.mutation_count.is_none()
                    && members(&self.group_id).is_some_and(|members| {
                        members.iter().any(|(member, _)| member == request_id)
                    })
            }
            2 => {
                canonical_http_id(&self.request_id)
                    && s3v_format::queued_group::is_manifest_group_id(&self.group_id)
                    && self.first_offset.is_some()
                    && self.mutation_count.is_some_and(|count| count > 0)
            }
            _ => false,
        };
        if !valid_identity || !valid_format {
            return Err(CommitError::Corrupt("group member locator identity".into()));
        }
        Ok(())
    }

    pub(crate) fn token(&self, group: &CommitToken) -> Result<CommitToken> {
        let invalid = || CommitError::Corrupt("group member sequence range".into());
        if self.format == 2 {
            if !s3v_format::queued_group::is_manifest_group_id(&self.group_id) {
                return Err(invalid());
            }
            let offset = self.first_offset.ok_or_else(invalid)?;
            let count = self.mutation_count.filter(|&c| c > 0).ok_or_else(invalid)?;
            let first = group
                .first_sequence
                .checked_add(offset)
                .ok_or_else(invalid)?;
            let last = first.checked_add(count - 1).ok_or_else(invalid)?;
            if last > group.last_sequence {
                return Err(invalid());
            }
            return Ok(CommitToken {
                first_sequence: first,
                last_sequence: last,
            });
        }
        if self.format != 1 {
            return Err(invalid());
        }
        let mut offset = 0;
        let mut range = None;
        for (member, count) in members(&self.group_id).ok_or_else(invalid)? {
            let count = u64::try_from(count).map_err(|_| invalid())?;
            let first = group
                .first_sequence
                .checked_add(offset)
                .ok_or_else(invalid)?;
            offset = offset.checked_add(count).ok_or_else(invalid)?;
            if member == self.request_id {
                range = Some(CommitToken {
                    first_sequence: first,
                    last_sequence: group
                        .first_sequence
                        .checked_add(offset - 1)
                        .ok_or_else(invalid)?,
                });
            }
        }
        if group.first_sequence.checked_add(offset - 1) != Some(group.last_sequence) {
            return Err(invalid());
        }
        range.ok_or_else(invalid)
    }
}

fn build_member_locators<'a>(
    batch: &WalBatch,
    digest: &str,
    format: u32,
    entries: impl IntoIterator<Item = (&'a str, usize)>,
) -> Result<Vec<MemberLocator>> {
    let invalid = || CommitError::Invalid("group mutation counts differ from WAL batch".into());
    let mut offset = 0usize;
    let mut locators = Vec::new();
    for (request_id, count) in entries {
        if count == 0 {
            return Err(invalid());
        }
        let end = offset.checked_add(count).ok_or_else(invalid)?;
        let mutations = batch.mutations.get(offset..end).ok_or_else(invalid)?;
        let member = WalBatch {
            format_version: batch.format_version,
            index: batch.index.clone(),
            schema_version: batch.schema_version,
            request_id: request_id.to_owned(),
            mutations: mutations.to_vec(),
        };
        let batch_digest =
            s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&member)?));
        let (first_offset, mutation_count) = if format == 2 {
            (
                Some(u64::try_from(offset).map_err(|_| invalid())?),
                Some(u64::try_from(count).map_err(|_| invalid())?),
            )
        } else {
            (None, None)
        };
        locators.push(MemberLocator {
            format,
            index: batch.index.clone(),
            request_id: request_id.to_owned(),
            batch_digest,
            group_id: batch.request_id.clone(),
            group_digest: digest.into(),
            first_offset,
            mutation_count,
        });
        offset = end;
    }
    if offset != batch.mutations.len() {
        return Err(invalid());
    }
    Ok(locators)
}

pub(crate) fn prepare_members(batch: &WalBatch, digest: &str) -> Result<Vec<MemberLocator>> {
    let Some(members) = members(&batch.request_id) else {
        return Ok(Vec::new());
    };
    build_member_locators(
        batch,
        digest,
        1,
        members.iter().map(|(id, count)| (id.as_str(), *count)),
    )
}

pub(crate) fn prepare_manifest_members(
    batch: &WalBatch,
    digest: &str,
    members: &[(&str, usize)],
) -> Result<Vec<MemberLocator>> {
    if !s3v_format::queued_group::is_manifest_group_id(&batch.request_id)
        || members.is_empty()
        || members.len() > s3v_format::queued_group::MAX_MANIFEST_MEMBERS
    {
        return Err(CommitError::Invalid(
            "invalid manifest-backed queued group request".into(),
        ));
    }
    let mut seen = std::collections::BTreeSet::new();
    for &(request_id, count) in members {
        if count == 0 || !canonical_http_id(request_id) || !seen.insert(request_id) {
            return Err(CommitError::Invalid("invalid queued group members".into()));
        }
    }
    build_member_locators(batch, digest, 2, members.iter().copied())
}

#[cfg(test)]
mod tests {
    use super::*;
    use s3v_proto::{Document, Mutation};

    fn test_index() -> IndexId {
        IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        }
    }

    #[test]
    fn manifest_group_prepares_validates_and_resolves_all_32_member_tokens() {
        let id = test_index();
        let group_id = s3v_format::queued_group::encode_manifest_group_id(Uuid::from_u128(999));
        assert_eq!(group_id.len(), 39);
        let member_ids: Vec<String> = (1..=32).map(|n| Uuid::from_u128(n).to_string()).collect();
        let mut mutations = Vec::new();
        let mut counts = Vec::new();
        for (idx, member_id) in member_ids.iter().enumerate() {
            let count = (idx % 3) + 1;
            counts.push((member_id.as_str(), count));
            for j in 0..count {
                mutations.push(Mutation::Upsert {
                    document: Document {
                        key: format!("k-{idx}-{j}"),
                        vector: vec![idx as f32, j as f32],
                        metadata: Default::default(),
                        text: None,
                    },
                });
            }
        }
        let batch = WalBatch {
            format_version: 1,
            index: id.clone(),
            schema_version: 1,
            request_id: group_id.clone(),
            mutations,
        };
        let digest =
            s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
        let locators = prepare_manifest_members(&batch, &digest, &counts).unwrap();
        assert_eq!(locators.len(), 32);

        let total = batch.mutations.len() as u64;
        let group_token = CommitToken {
            first_sequence: 101,
            last_sequence: 100 + total,
        };
        let mut expected_seq = 101_u64;
        for (locator, &(_, count)) in locators.iter().zip(counts.iter()) {
            assert_eq!(locator.format, 2);
            locator.validate(&id, &locator.request_id).unwrap();
            let resolved = locator.token(&group_token).unwrap();
            assert_eq!(
                resolved,
                CommitToken {
                    first_sequence: expected_seq,
                    last_sequence: expected_seq + count as u64 - 1,
                }
            );
            expected_seq += count as u64;
        }
        assert_eq!(expected_seq, 101 + total);

        // Bounds check: a locator exceeding the group's last_sequence fails closed.
        let mut bad = locators[0].clone();
        bad.mutation_count = Some(total + 1);
        assert!(bad.token(&group_token).is_err());

        // Format-1 locator JSON backward compatibility (no first_offset/mutation_count fields).
        let legacy_json = serde_json::json!({
            "format": 1,
            "index": id,
            "request_id": member_ids[0],
            "batch_digest": "a".repeat(64),
            "group_id": encode_queued_group_id([(member_ids[0].as_str(), 1), (member_ids[1].as_str(), 1)]).unwrap(),
            "group_digest": "b".repeat(64),
        });
        let legacy: MemberLocator = serde_json::from_value(legacy_json).unwrap();
        assert_eq!(legacy.first_offset, None);
        assert_eq!(legacy.mutation_count, None);
        legacy.validate(&id, &member_ids[0]).unwrap();
    }
}
