use lru::LruCache;
use std::path::PathBuf;
use tempfile::TempPath;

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
    pub(super) digest: String,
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

    pub(super) fn peek(&self, digest: &str) -> Option<&Resident> {
        self.0
            .small
            .peek(digest)
            .or_else(|| self.0.main.peek(digest))
    }

    pub(super) fn peek_mut(&mut self, digest: &str) -> Option<&mut Resident> {
        self.0
            .small
            .peek_mut(digest)
            .or_else(|| self.0.main.peek_mut(digest))
    }

    pub(super) fn get(&mut self, digest: &str) -> Option<&Resident> {
        self.0.get(digest)
    }

    pub(super) fn remove(&mut self, digest: &str) -> Option<Resident> {
        self.0.remove(digest)
    }

    pub(super) fn insert(&mut self, digest: String, resident: Resident) -> ManifestQueue {
        self.0.insert(digest, resident)
    }

    pub(super) fn evict(&mut self) -> Option<(String, Resident)> {
        self.0.evict()
    }

    pub(super) fn snapshot_manifest(&self) -> Vec<ManifestEntry> {
        self.0
            .main
            .iter()
            .rev()
            .map(|(digest, resident)| ManifestEntry {
                queue: ManifestQueue::S3Main,
                hits: resident.hits,
                digest: digest.clone(),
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
                    .map(|(digest, resident)| ManifestEntry {
                        queue: ManifestQueue::S3Small,
                        hits: resident.hits,
                        digest: digest.clone(),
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
        match entry.queue {
            ManifestQueue::S3Main => self.0.push_main(entry.digest, resident),
            ManifestQueue::S3Small => {
                self.0.small_bytes += resident.charge;
                self.0.small.put(entry.digest, resident);
            }
        }
    }
}

// LruCache provides keyed access and constant-time FIFO operations.
// peek_mut records hits without altering the order of either queue.
pub(super) struct S3Fifo {
    small: LruCache<String, Resident>,
    main: LruCache<String, Resident>,
    ghost: LruCache<String, u64>,
    small_bytes: u64,
    main_bytes: u64,
    ghost_bytes: u64,
    small_target: u64,
    main_target: u64,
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
            small_target,
            main_target: capacity - small_target,
        }
    }

    fn get(&mut self, digest: &str) -> Option<&Resident> {
        let resident = self
            .small
            .peek_mut(digest)
            .or_else(|| self.main.peek_mut(digest))?;
        resident.hits = (resident.hits + 1).min(3);
        Some(resident)
    }

    fn remove(&mut self, digest: &str) -> Option<Resident> {
        if let Some(resident) = self.small.pop(digest) {
            self.small_bytes -= resident.charge;
            return Some(resident);
        }
        let resident = self.main.pop(digest)?;
        self.main_bytes -= resident.charge;
        Some(resident)
    }

    fn insert(&mut self, digest: String, resident: Resident) -> ManifestQueue {
        if let Some(previous_charge) = self.ghost.pop(&digest) {
            self.ghost_bytes -= previous_charge;
            self.push_main(digest, resident);
            ManifestQueue::S3Main
        } else {
            self.small_bytes += resident.charge;
            self.small.put(digest, resident);
            ManifestQueue::S3Small
        }
    }

    fn push_main(&mut self, digest: String, resident: Resident) {
        self.main_bytes += resident.charge;
        self.main.put(digest, resident);
    }

    pub(super) fn remember(&mut self, digest: String, charge: u64) {
        if let Some(prev) = self.ghost.pop(&digest) {
            self.ghost_bytes -= prev;
        }
        // Trim first so even capacities near u64::MAX cannot overflow.
        if charge > self.main_target {
            self.ghost.clear();
            self.ghost_bytes = 0;
            return;
        }
        while self.ghost_bytes > self.main_target - charge {
            let (_, oldest_charge) = self.ghost.pop_lru().expect("tracked ghost charge");
            self.ghost_bytes -= oldest_charge;
        }
        self.ghost.put(digest, charge);
        self.ghost_bytes += charge;
    }

    fn evict(&mut self) -> Option<(String, Resident)> {
        if self.small_bytes >= self.small_target || self.main.is_empty() {
            while let Some((digest, mut resident)) = self.small.pop_lru() {
                self.small_bytes -= resident.charge;
                if resident.hits < 2 {
                    self.remember(digest.clone(), resident.charge);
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
                return Some((digest, resident));
            }
            resident.hits -= 1;
            self.main.put(digest, resident);
        }
        None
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
    pub(super) fn ghost_charge(&self, digest: &str) -> Option<u64> {
        self.ghost.peek(digest).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ghost_remember_duplicate_digest_keeps_tracked_bytes_consistent() {
        let mut fifo = S3Fifo::new(10 * 4096);
        fifo.remember("a".repeat(64), 4096);
        assert_eq!(fifo.ghost_bytes, 4096);
        assert_eq!(fifo.ghost.len(), 1);

        // Re-remembering an existing ghost digest must replace its tracked charge
        // without double-counting `ghost_bytes`.
        fifo.remember("a".repeat(64), 8192);
        assert_eq!(fifo.ghost_bytes, 8192);
        assert_eq!(fifo.ghost.len(), 1);
    }
}
