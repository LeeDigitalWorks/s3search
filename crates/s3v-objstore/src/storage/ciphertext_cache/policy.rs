use super::CheckpointDiskCachePolicy;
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
    Lru,
    S3Small,
    S3Main,
}

impl ManifestQueue {
    pub(super) fn code(self) -> &'static str {
        match self {
            Self::Lru => "L",
            Self::S3Small => "S",
            Self::S3Main => "M",
        }
    }

    pub(super) fn parse(raw: &str) -> Option<Self> {
        match raw {
            "L" => Some(Self::Lru),
            "S" => Some(Self::S3Small),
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
}

pub(super) struct Resident {
    pub(super) file: CachedFile,
    pub(super) charge: u64,
    pub(super) generation: u64,
    hits: u8,
}

impl Resident {
    pub(super) fn new(file: CachedFile, charge: u64, generation: u64) -> Self {
        Self {
            file,
            charge,
            generation,
            hits: 0,
        }
    }
}

pub(super) enum Entries {
    Lru(LruCache<String, Resident>),
    S3Fifo(Box<S3Fifo>),
}

impl Entries {
    pub(super) fn new(policy: CheckpointDiskCachePolicy, capacity: u64) -> Self {
        match policy {
            CheckpointDiskCachePolicy::Lru => Self::Lru(LruCache::unbounded()),
            CheckpointDiskCachePolicy::S3Fifo => Self::S3Fifo(Box::new(S3Fifo::new(capacity))),
        }
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::Lru(entries) => entries.len(),
            Self::S3Fifo(entries) => entries.small.len() + entries.main.len(),
        }
    }

    pub(super) fn peek(&self, digest: &str) -> Option<&Resident> {
        match self {
            Self::Lru(entries) => entries.peek(digest),
            Self::S3Fifo(entries) => entries
                .small
                .peek(digest)
                .or_else(|| entries.main.peek(digest)),
        }
    }

    pub(super) fn get(&mut self, digest: &str) -> Option<&Resident> {
        match self {
            Self::Lru(entries) => entries.get(digest),
            Self::S3Fifo(entries) => entries.get(digest),
        }
    }

    pub(super) fn remove(&mut self, digest: &str) -> Option<Resident> {
        match self {
            Self::Lru(entries) => entries.pop(digest),
            Self::S3Fifo(entries) => entries.remove(digest),
        }
    }

    pub(super) fn insert(&mut self, digest: String, resident: Resident) -> ManifestQueue {
        match self {
            Self::Lru(entries) => {
                entries.put(digest, resident);
                ManifestQueue::Lru
            }
            Self::S3Fifo(entries) => entries.insert(digest, resident),
        }
    }

    pub(super) fn evict(&mut self) -> Option<(String, Resident)> {
        match self {
            Self::Lru(entries) => entries.pop_lru(),
            Self::S3Fifo(entries) => entries.evict(),
        }
    }

    pub(super) fn snapshot_manifest(&self) -> Vec<ManifestEntry> {
        match self {
            Self::Lru(entries) => entries
                .iter()
                .rev()
                .map(|(digest, resident)| ManifestEntry {
                    queue: ManifestQueue::Lru,
                    hits: resident.hits,
                    digest: digest.clone(),
                    charge: resident.charge,
                    generation: resident.generation,
                })
                .collect(),
            Self::S3Fifo(entries) => entries
                .main
                .iter()
                .rev()
                .map(|(digest, resident)| ManifestEntry {
                    queue: ManifestQueue::S3Main,
                    hits: resident.hits,
                    digest: digest.clone(),
                    charge: resident.charge,
                    generation: resident.generation,
                })
                .chain(
                    entries
                        .small
                        .iter()
                        .rev()
                        .map(|(digest, resident)| ManifestEntry {
                            queue: ManifestQueue::S3Small,
                            hits: resident.hits,
                            digest: digest.clone(),
                            charge: resident.charge,
                            generation: resident.generation,
                        }),
                )
                .collect(),
        }
    }

    pub(super) fn restore_manifest(&mut self, entry: ManifestEntry, file: CachedFile) {
        let resident = Resident {
            file,
            charge: entry.charge,
            generation: entry.generation,
            hits: entry.hits.min(3),
        };
        match self {
            Self::Lru(entries) => {
                entries.put(entry.digest, resident);
            }
            Self::S3Fifo(entries) => match entry.queue {
                ManifestQueue::S3Main => entries.push_main(entry.digest, resident),
                ManifestQueue::Lru | ManifestQueue::S3Small => {
                    entries.small_bytes += resident.charge;
                    entries.small.put(entry.digest, resident);
                }
            },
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
    fn new(capacity: u64) -> Self {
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

    fn remember(&mut self, digest: String, charge: u64) {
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
}
