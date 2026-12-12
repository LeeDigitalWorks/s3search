//! Physical request identities for FIFO group publication.
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use uuid::Uuid;

pub const DEFAULT_MEMBERS: usize = 4;
pub const MAX_MEMBERS: usize = 8;
pub const MANIFEST_GROUP_PREFIX: &str = "g4_";
pub const MAX_MANIFEST_MEMBERS: usize = 256;
const MEMBER_BYTES: usize = 18;
// Even the smallest wide ID is 129 bytes, outside the old resource ID domain.
const WIDE_PREFIX: &str = "g3_queue_";

/// Fixed-width (39-byte) manifest-backed group identifier for 9..=256 members.
pub fn encode_manifest_group_id(uuid: Uuid) -> String {
    format!("{MANIFEST_GROUP_PREFIX}{}", uuid.hyphenated())
}

/// Returns true only for `"g4_<canonical-lowercase-hyphenated-uuid>"`.
pub fn is_manifest_group_id(value: &str) -> bool {
    let Some(raw) = value.strip_prefix(MANIFEST_GROUP_PREFIX) else {
        return false;
    };
    Uuid::parse_str(raw).is_ok_and(|uuid| uuid.hyphenated().to_string() == raw)
}

pub fn encode<'a>(members: impl IntoIterator<Item = (&'a str, usize)>) -> Option<String> {
    let mut ids = Vec::new();
    let mut bytes = Vec::new();
    for (id, count) in members {
        let uuid = Uuid::parse_str(id).ok()?;
        let count = u16::try_from(count).ok()?;
        if ids.len() == MAX_MEMBERS
            || ids.contains(&uuid)
            || uuid.hyphenated().to_string() != id
            || count == 0
        {
            return None;
        }
        ids.push(uuid);
        bytes.extend_from_slice(uuid.as_bytes());
        bytes.extend_from_slice(&count.to_be_bytes());
    }
    if ids.len() < 2 {
        return None;
    }
    let prefix = if ids.len() <= DEFAULT_MEMBERS {
        "g2_"
    } else {
        WIDE_PREFIX
    };
    Some(format!("{prefix}{}", URL_SAFE_NO_PAD.encode(bytes)))
}

pub fn decode(value: &str) -> Option<Vec<(String, usize)>> {
    let (payload, allowed) = if let Some(payload) = value.strip_prefix(WIDE_PREFIX) {
        (payload, DEFAULT_MEMBERS + 1..=MAX_MEMBERS)
    } else {
        (value.strip_prefix("g2_")?, 2..=DEFAULT_MEMBERS)
    };
    // Each 18-byte member occupies exactly 24 unpadded Base64 characters.
    if !payload.len().is_multiple_of(24) || !allowed.contains(&(payload.len() / 24)) {
        return None;
    }
    let bytes = URL_SAFE_NO_PAD.decode(payload).ok()?;
    let mut result = Vec::new();
    for chunk in bytes.chunks_exact(MEMBER_BYTES) {
        let id = Uuid::from_slice(&chunk[..16]).ok()?.to_string();
        let count = usize::from(u16::from_be_bytes([chunk[16], chunk[17]]));
        if count == 0 || result.iter().any(|(prior, _)| prior == &id) {
            return None;
        }
        result.push((id, count));
    }
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_writes_and_wide_groups_have_disjoint_id_domains() {
        let ids: Vec<_> = (1..=9).map(|n| Uuid::from_u128(n).to_string()).collect();
        for n in 2..=8 {
            let group = encode(ids[..n].iter().map(|id| (id.as_str(), 2))).unwrap();
            assert_eq!(crate::layout::validate_resource_id(&group).is_ok(), n <= 4);
            crate::layout::validate_write_id(&group).unwrap();
            assert_eq!(decode(&group).unwrap().len(), n);
        }
        assert!(encode(ids.iter().map(|id| (id.as_str(), 1))).is_none());
        assert!(encode([(ids[0].as_str(), 2); 5]).is_none());
        let invalid = format!("{WIDE_PREFIX}{}", "A".repeat(8 * 24));
        assert!(crate::layout::validate_write_id(&invalid).is_err());
        assert!(crate::layout::validate_write_id(&"x".repeat(129)).is_err());
    }

    #[test]
    fn manifest_group_ids_have_fixed_39_byte_uuid_format() {
        let id = Uuid::from_u128(0x0123_4567_89ab_cdef_0123_4567_89ab_cdef);
        let group = encode_manifest_group_id(id);
        assert_eq!(group.len(), 39);
        assert!(group.starts_with(MANIFEST_GROUP_PREFIX));
        assert!(is_manifest_group_id(&group));
        assert!(decode(&group).is_none());
        crate::layout::validate_write_id(&group).unwrap();

        assert!(!is_manifest_group_id("g4_"));
        assert!(!is_manifest_group_id("g4_not-a-uuid"));
        assert!(!is_manifest_group_id(&group.to_ascii_uppercase()));
        assert!(!is_manifest_group_id(&format!(
            "{MANIFEST_GROUP_PREFIX}{}",
            id.simple()
        )));
        assert!(crate::layout::validate_write_id("g4_not-a-uuid").is_err());
    }
}
