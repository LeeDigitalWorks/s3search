use lru::LruCache;
use std::path::PathBuf;
use tempfile::TempPath;

pub(super) type DigestKey = [u8; 32];

pub(super) const MAX_DISK_METADATA_GHOST_BYTES: usize = 16 * 1024 * 1024;
pub(super) const GHOST_SLOT_METADATA_BYTES: usize =
    std::mem::size_of::<DigestKey>() + std::mem::size_of::<u64>() + 32;
const RESIDENT_SLOT_METADATA_BYTES: usize = std::mem::size_of::<DigestKey>()
    + std::mem::size_of::<Resident>()
    + std::mem::size_of::<DigestKey>()
    + std::mem::size_of::<u64>()
    + 48;

pub(super) fn parse_digest_hex(raw: &str) -> Option<DigestKey> {
    if raw.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (idx, chunk) in raw.as_bytes().chunks_exact(2).enumerate() {
        let hi = hex_nibble(chunk[0])?;
        let lo = hex_nibble(chunk[1])?;
        out[idx] = (hi << 4) | lo;
    }
    Some(out)
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    }
}

pub(super) fn format_digest_hex(bytes: &DigestKey) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub(super) enum CachedFile {
    Ephemeral(TempPath),
    Persistent(PathBuf),
}

impl CachedFile {
    pub(super) fn to_path_buf(&self) -> PathBuf {
        match self {
            Self::Ephemeral(path) => path.to_path_buf(),
            Self::Persistent(path) => path.clone(),
        }
    }

    pub(super) fn estimated_heap_bytes(&self) -> usize {
        match self {
            Self::Ephemeral(path) => path.as_os_str().len(),
            Self::Persistent(path) => path.capacity(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ManifestQueue {
    S3Small,
    S3Main,
}

impl ManifestQueue {
    pub(super) fn code(self) -> &'static str {
        match self {
            Self::S3Small => "S",
            Self::S3Main => "M",
        }
    }

    pub(super) fn parse(raw: &str) -> Option<Self> {
        match raw {
            // Legacy "L" entries from older LRU manifests restore into S3-FIFO's small queue.
            "L" | "S" => Some(Self::S3Small),
            "M" => Some(Self::S3Main),
            _ => None,
        }
    }
}

pub(super) struct ManifestEntry {
    pub(super) queue: ManifestQueue,
    pub(super) hits: u8,
    pub(super) digest: DigestKey,
    pub(super) charge: u64,
    pub(super) generation: u64,
    pub(super) stored_bytes: Option<u64>,
    pub(super) header_sha256: Option<[u8; 32]>,
}

pub(super) struct Resident {
    pub(super) file: CachedFile,
    pub(super) stored_bytes: Option<u64>,
    pub(super) header_sha256: Option<[u8; 32]>,
    pub(super) digest_verified: bool,
    pub(super) charge: u64,
    pub(super) generation: u64,
    hits: u8,
}

impl Resident {
    pub(super) fn new(
        file: CachedFile,
        stored_bytes: u64,
        header_sha256: Option<[u8; 32]>,
        charge: u64,
        generation: u64,
    ) -> Self {
        Self {
            file,
            stored_bytes: Some(stored_bytes),
            header_sha256,
            digest_verified: true,
            charge,
            generation,
            hits: 0,
        }
    }
}

pub(super) struct Entries(Box<S3Fifo>);

impl Entries {
    pub(super) fn new(capacity: u64) -> Self {
        Self(Box::new(S3Fifo::new(capacity)))
    }

    pub(super) fn len(&self) -> usize {
        self.0.small.len() + self.0.main.len()
    }

    pub(super) fn ghost_len(&self) -> usize {
        self.0.ghost.len()
    }

    pub(super) fn estimated_metadata_bytes(&self) -> usize {
        let resident_bytes = self
            .len()
            .saturating_mul(RESIDENT_SLOT_METADATA_BYTES)
            .saturating_add(self.0.resident_path_bytes);
        let ghost_bytes = self.0.ghost.len().saturating_mul(GHOST_SLOT_METADATA_BYTES);
        resident_bytes.saturating_add(ghost_bytes)
    }

    #[cfg(test)]
    pub(super) fn clear(&mut self) {
        self.0.clear();
    }

    #[cfg(test)]
    pub(super) fn brute_force_estimated_metadata_bytes(&self) -> usize {
        let resident_bytes: usize = self
            .0
            .small
            .iter()
            .chain(self.0.main.iter())
            .map(|(_, resident)| {
                RESIDENT_SLOT_METADATA_BYTES.saturating_add(resident.file.estimated_heap_bytes())
            })
            .sum();
        let ghost_bytes = self.0.ghost.len().saturating_mul(GHOST_SLOT_METADATA_BYTES);
        resident_bytes.saturating_add(ghost_bytes)
    }

    #[cfg(test)]
    pub(super) fn assert_metadata_accounting_parity(&self) {
        assert_eq!(
            self.estimated_metadata_bytes(),
            self.brute_force_estimated_metadata_bytes(),
            "incremental metadata bytes drifted from brute-force walk"
        );
    }

    #[cfg(test)]
    pub(super) fn set_max_ghost_metadata_bytes(&mut self, limit: usize) {
        self.0.set_max_ghost_metadata_bytes(limit);
    }

    pub(super) fn peek(&self, digest: &DigestKey) -> Option<&Resident> {
        self.0
            .small
            .peek(digest)
            .or_else(|| self.0.main.peek(digest))
    }

    pub(super) fn peek_mut(&mut self, digest: &DigestKey) -> Option<&mut Resident> {
        self.0
            .small
            .peek_mut(digest)
            .or_else(|| self.0.main.peek_mut(digest))
    }

    pub(super) fn get(&mut self, digest: &DigestKey) -> Option<&Resident> {
        self.0.get(digest)
    }

    pub(super) fn remove(&mut self, digest: &DigestKey) -> Option<Resident> {
        self.0.remove(digest)
    }

    pub(super) fn insert(&mut self, digest: DigestKey, resident: Resident) -> ManifestQueue {
        self.0.insert(digest, resident)
    }

    pub(super) fn evict(&mut self) -> Option<(DigestKey, Resident)> {
        self.0.evict()
    }

    pub(super) fn snapshot_manifest(&self) -> Vec<ManifestEntry> {
        self.0
            .main
            .iter()
            .rev()
            .map(|(&digest, resident)| ManifestEntry {
                queue: ManifestQueue::S3Main,
                hits: resident.hits,
                digest,
                charge: resident.charge,
                generation: resident.generation,
                stored_bytes: resident.stored_bytes,
                header_sha256: resident.header_sha256,
            })
            .chain(
                self.0
                    .small
                    .iter()
                    .rev()
                    .map(|(&digest, resident)| ManifestEntry {
                        queue: ManifestQueue::S3Small,
                        hits: resident.hits,
                        digest,
                        charge: resident.charge,
                        generation: resident.generation,
                        stored_bytes: resident.stored_bytes,
                        header_sha256: resident.header_sha256,
                    }),
            )
            .collect()
    }

    pub(super) fn restore_manifest(
        &mut self,
        entry: ManifestEntry,
        file: CachedFile,
        digest_verified: bool,
    ) {
        let resident = Resident {
            file,
            stored_bytes: entry.stored_bytes,
            header_sha256: None,
            digest_verified,
            charge: entry.charge,
            generation: entry.generation,
            hits: entry.hits.min(3),
        };
        self.0.restore(entry.queue, entry.digest, resident);
    }
}

// LruCache provides keyed access and constant-time FIFO operations.
// peek_mut records hits without altering the order of either queue.
pub(super) struct S3Fifo {
    small: LruCache<DigestKey, Resident>,
    main: LruCache<DigestKey, Resident>,
    ghost: LruCache<DigestKey, u64>,
    small_bytes: u64,
    main_bytes: u64,
    ghost_bytes: u64,
    resident_path_bytes: usize,
    small_target: u64,
    main_target: u64,
    max_ghost_metadata_bytes: usize,
}

impl S3Fifo {
    pub(super) fn new(capacity: u64) -> Self {
        let small_target = capacity / 10;
        Self {
            small: LruCache::unbounded(),
            main: LruCache::unbounded(),
            ghost: LruCache::unbounded(),
            small_bytes: 0,
            main_bytes: 0,
            ghost_bytes: 0,
            resident_path_bytes: 0,
            small_target,
            main_target: capacity - small_target,
            max_ghost_metadata_bytes: MAX_DISK_METADATA_GHOST_BYTES,
        }
    }

    fn get(&mut self, digest: &DigestKey) -> Option<&Resident> {
        let resident = self
            .small
            .peek_mut(digest)
            .or_else(|| self.main.peek_mut(digest))?;
        resident.hits = (resident.hits + 1).min(3);
        Some(resident)
    }

    fn remove(&mut self, digest: &DigestKey) -> Option<Resident> {
        if let Some(resident) = self.small.pop(digest) {
            self.small_bytes -= resident.charge;
            self.resident_path_bytes -= resident.file.estimated_heap_bytes();
            return Some(resident);
        }
        let resident = self.main.pop(digest)?;
        self.main_bytes -= resident.charge;
        self.resident_path_bytes -= resident.file.estimated_heap_bytes();
        Some(resident)
    }

    fn insert(&mut self, digest: DigestKey, resident: Resident) -> ManifestQueue {
        let _ = self.remove(&digest);
        if let Some(previous_charge) = self.ghost.pop(&digest) {
            self.ghost_bytes -= previous_charge;
            self.push_main(digest, resident);
            ManifestQueue::S3Main
        } else {
            self.push_small(digest, resident);
            ManifestQueue::S3Small
        }
    }

    fn restore(&mut self, queue: ManifestQueue, digest: DigestKey, resident: Resident) {
        let _ = self.remove(&digest);
        match queue {
            ManifestQueue::S3Main => self.push_main(digest, resident),
            ManifestQueue::S3Small => self.push_small(digest, resident),
        }
    }

    fn push_small(&mut self, digest: DigestKey, resident: Resident) {
        self.small_bytes += resident.charge;
        self.resident_path_bytes += resident.file.estimated_heap_bytes();
        if let Some(replaced) = self.small.put(digest, resident) {
            self.small_bytes -= replaced.charge;
            self.resident_path_bytes -= replaced.file.estimated_heap_bytes();
        }
    }

    fn pop_small_lru(&mut self) -> Option<(DigestKey, Resident)> {
        let (digest, resident) = self.small.pop_lru()?;
        self.small_bytes -= resident.charge;
        self.resident_path_bytes -= resident.file.estimated_heap_bytes();
        Some((digest, resident))
    }

    fn push_main(&mut self, digest: DigestKey, resident: Resident) {
        self.main_bytes += resident.charge;
        self.resident_path_bytes += resident.file.estimated_heap_bytes();
        if let Some(replaced) = self.main.put(digest, resident) {
            self.main_bytes -= replaced.charge;
            self.resident_path_bytes -= replaced.file.estimated_heap_bytes();
        }
    }

    #[cfg(test)]
    fn clear(&mut self) {
        self.small.clear();
        self.main.clear();
        self.ghost.clear();
        self.small_bytes = 0;
        self.main_bytes = 0;
        self.ghost_bytes = 0;
        self.resident_path_bytes = 0;
    }

    pub(super) fn remember(&mut self, digest: DigestKey, charge: u64) {
        if let Some(prev) = self.ghost.pop(&digest) {
            self.ghost_bytes -= prev;
        }
        // Trim first so even capacities near u64::MAX cannot overflow.
        if charge > self.main_target || self.max_ghost_metadata_bytes < GHOST_SLOT_METADATA_BYTES {
            self.ghost.clear();
            self.ghost_bytes = 0;
            return;
        }
        while self.ghost_bytes > self.main_target - charge {
            let (_, oldest_charge) = self.ghost.pop_lru().expect("tracked ghost charge");
            self.ghost_bytes -= oldest_charge;
        }
        while self
            .ghost
            .len()
            .saturating_add(1)
            .saturating_mul(GHOST_SLOT_METADATA_BYTES)
            > self.max_ghost_metadata_bytes
        {
            let Some((_, oldest_charge)) = self.ghost.pop_lru() else {
                break;
            };
            self.ghost_bytes -= oldest_charge;
        }
        self.ghost.put(digest, charge);
        self.ghost_bytes += charge;
    }

    fn evict(&mut self) -> Option<(DigestKey, Resident)> {
        if self.small_bytes >= self.small_target || self.main.is_empty() {
            while let Some((digest, mut resident)) = self.pop_small_lru() {
                if resident.hits < 2 {
                    self.remember(digest, resident.charge);
                    return Some((digest, resident));
                }
                resident.hits = 0;
                self.push_main(digest, resident);
                if self.main_bytes > self.main_target {
                    break;
                }
            }
        }
        while let Some((digest, mut resident)) = self.main.pop_lru() {
            if resident.hits == 0 {
                self.main_bytes -= resident.charge;
                self.resident_path_bytes -= resident.file.estimated_heap_bytes();
                return Some((digest, resident));
            }
            resident.hits -= 1;
            self.main.put(digest, resident);
        }
        None
    }

    #[cfg(test)]
    pub(super) fn set_max_ghost_metadata_bytes(&mut self, limit: usize) {
        self.max_ghost_metadata_bytes = limit;
        while self.ghost.len().saturating_mul(GHOST_SLOT_METADATA_BYTES) > limit {
            let Some((_, oldest_charge)) = self.ghost.pop_lru() else {
                break;
            };
            self.ghost_bytes -= oldest_charge;
        }
    }

    #[cfg(test)]
    pub(super) fn main_target(&self) -> u64 {
        self.main_target
    }

    #[cfg(test)]
    pub(super) fn ghost_bytes(&self) -> u64 {
        self.ghost_bytes
    }

    #[cfg(test)]
    pub(super) fn ghost_len(&self) -> usize {
        self.ghost.len()
    }

    #[cfg(test)]
    pub(super) fn ghost_charge(&self, digest: &DigestKey) -> Option<u64> {
        self.ghost.peek(digest).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ghost_remember_duplicate_digest_keeps_tracked_bytes_consistent() {
        let mut fifo = S3Fifo::new(10 * 4096);
        let digest = [0xaa; 32];
        fifo.remember(digest, 4096);
        assert_eq!(fifo.ghost_bytes, 4096);
        assert_eq!(fifo.ghost.len(), 1);

        // Re-remembering an existing ghost digest must replace its tracked charge
        // without double-counting `ghost_bytes`.
        fifo.remember(digest, 8192);
        assert_eq!(fifo.ghost_bytes, 8192);
        assert_eq!(fifo.ghost.len(), 1);
    }

    #[test]
    fn incremental_metadata_bytes_matches_brute_force_across_lifecycle() {
        let dir = tempfile::tempdir().unwrap();
        let mut entries = Entries::new(4 * 4096);
        entries.assert_metadata_accounting_parity();

        let d1 = [0x11; 32];
        let d2 = [0x22; 32];
        let d3 = [0x33; 32];
        let d4 = [0x44; 32];

        // Inserts into small queue (mixed ephemeral/persistent path sizes).
        entries.insert(
            d1,
            Resident::new(
                CachedFile::Persistent(dir.path().join("entry-one-longer-name.blob")),
                4096,
                None,
                4096,
                1,
            ),
        );
        entries.assert_metadata_accounting_parity();

        let tmp = tempfile::NamedTempFile::new_in(dir.path()).unwrap();
        entries.insert(
            d2,
            Resident::new(
                CachedFile::Ephemeral(tmp.into_temp_path()),
                2048,
                None,
                4096,
                2,
            ),
        );
        entries.assert_metadata_accounting_parity();

        // Replace existing digest in small queue.
        entries.insert(
            d1,
            Resident::new(
                CachedFile::Persistent(dir.path().join("entry-one-v2.blob")),
                4096,
                None,
                4096,
                3,
            ),
        );
        entries.assert_metadata_accounting_parity();

        // Promote d1 via hits so evict moves d1 to main and evicts d2 to ghost.
        assert!(entries.get(&d1).is_some());
        assert!(entries.get(&d1).is_some());
        let evicted = entries.evict().unwrap();
        assert_eq!(evicted.0, d2);
        entries.assert_metadata_accounting_parity();

        // Re-insert d2 via ghost hit -> main queue, and replace d1 across/within main.
        assert_eq!(
            entries.insert(
                d2,
                Resident::new(
                    CachedFile::Persistent(dir.path().join("entry-two-promoted.blob")),
                    4096,
                    None,
                    4096,
                    4,
                ),
            ),
            ManifestQueue::S3Main
        );
        entries.assert_metadata_accounting_parity();

        entries.insert(
            d3,
            Resident::new(
                CachedFile::Persistent(dir.path().join("entry-three.blob")),
                4096,
                None,
                4096,
                5,
            ),
        );
        entries.assert_metadata_accounting_parity();

        // Restore manifest entry replacing d2 and adding d4.
        entries.restore_manifest(
            ManifestEntry {
                queue: ManifestQueue::S3Main,
                hits: 1,
                digest: d2,
                charge: 4096,
                generation: 6,
                stored_bytes: Some(4096),
                header_sha256: None,
            },
            CachedFile::Persistent(dir.path().join("entry-two-restored.blob")),
            false,
        );
        entries.assert_metadata_accounting_parity();

        entries.restore_manifest(
            ManifestEntry {
                queue: ManifestQueue::S3Small,
                hits: 0,
                digest: d4,
                charge: 4096,
                generation: 7,
                stored_bytes: Some(4096),
                header_sha256: None,
            },
            CachedFile::Persistent(dir.path().join("entry-four.blob")),
            false,
        );
        entries.assert_metadata_accounting_parity();

        // Evict main entry with hits > 0 (re-enqueue) and hits == 0 (evict).
        assert!(entries.evict().is_some());
        entries.assert_metadata_accounting_parity();
        assert!(entries.evict().is_some());
        entries.assert_metadata_accounting_parity();

        // Remove and clear.
        let _ = entries.remove(&d1);
        entries.assert_metadata_accounting_parity();
        let _ = entries.remove(&d2);
        entries.assert_metadata_accounting_parity();

        entries.clear();
        assert_eq!(entries.estimated_metadata_bytes(), 0);
        entries.assert_metadata_accounting_parity();
    }
}
