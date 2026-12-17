use std::sync::Arc;

#[cfg(any(target_os = "linux", test))]
const MAX_PROC_OR_CGROUP_READ_BYTES: u64 = 65_536;

#[cfg(any(target_os = "linux", test))]
const MAX_PROC_MOUNTINFO_READ_BYTES: u64 = 512 * 1024;

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const CGROUP_V1_UNLIMITED_THRESHOLD: u64 = 1_u64 << 60;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcessMemorySample {
    pub rss_bytes: u64,
    pub rss_anon_bytes: u64,
    pub rss_file_bytes: u64,
    pub cgroup_current_bytes: u64,
    pub cgroup_current_known: bool,
    pub cgroup_limit_bytes: u64,
    pub cgroup_anon_bytes: u64,
    pub cgroup_anon_known: bool,
    pub cgroup_active_anon_bytes: u64,
    pub cgroup_active_anon_known: bool,
    pub cgroup_file_bytes: u64,
    pub cgroup_inactive_file_bytes: u64,
    pub cgroup_file_dirty_bytes: u64,
    pub cgroup_file_writeback_bytes: u64,
    pub cgroup_workingset_refault_file: u64,
    pub cgroup_slab_reclaimable_bytes: u64,
    pub cgroup_slab_unreclaimable_bytes: u64,
}

impl ProcessMemorySample {
    /// Returns RSS bytes not accounted for by `pool_charged_bytes`, clamped to zero.
    pub fn unaccounted_rss_bytes(self, pool_charged_bytes: u64) -> u64 {
        self.rss_bytes.saturating_sub(pool_charged_bytes)
    }

    /// Returns remaining cgroup memory headroom in bytes, or zero when unlimited, over limit,
    /// or current usage is unknown.
    pub fn cgroup_headroom_bytes(self) -> u64 {
        if self.cgroup_limit_bytes > 0 && self.cgroup_current_known {
            self.cgroup_limit_bytes
                .saturating_sub(self.cgroup_current_bytes)
        } else {
            0
        }
    }

    /// Returns excess cgroup `active_anon` over accounted `anon` bytes (clamped to zero)
    /// when both operands were parsed cleanly, indicating deferred-split THP memory bloat.
    pub fn cgroup_anon_deferred_thp_gap_bytes(self) -> u64 {
        if self.cgroup_anon_known && self.cgroup_active_anon_known {
            self.cgroup_active_anon_bytes
                .saturating_sub(self.cgroup_anon_bytes)
        } else {
            0
        }
    }
}

pub type ProcessMemorySampler = Arc<dyn Fn() -> ProcessMemorySample + Send + Sync>;

/// Parses `VmRSS`, `RssAnon`, and `RssFile` from `/proc/self/status` in bytes.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(super) fn parse_proc_status(text: &str) -> (u64, u64, u64) {
    let mut rss = 0_u64;
    let mut anon = 0_u64;
    let mut file = 0_u64;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            rss = parse_proc_kb(rest);
        } else if let Some(rest) = line.strip_prefix("RssAnon:") {
            anon = parse_proc_kb(rest);
        } else if let Some(rest) = line.strip_prefix("RssFile:") {
            file = parse_proc_kb(rest);
        }
    }
    (rss, anon, file)
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_proc_kb(rest: &str) -> u64 {
    let mut tokens = rest.split_whitespace();
    let Some(value_str) = tokens.next() else {
        return 0;
    };
    let Ok(value) = value_str.parse::<u64>() else {
        return 0;
    };
    match (tokens.next(), tokens.next()) {
        (Some("kB" | "KB") | None, None) => value.saturating_mul(1024),
        (Some("B"), None) => value,
        _ => 0,
    }
}

/// Parses cgroup `memory.max` or v1 `memory.limit_in_bytes`, mapping `"max"` and huge sentinels to 0.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(super) fn parse_cgroup_memory_max(text: &str) -> u64 {
    let trimmed = text.trim();
    if trimmed == "max" {
        return 0;
    }
    match trimmed.parse::<u64>() {
        Ok(limit) if limit >= CGROUP_V1_UNLIMITED_THRESHOLD => 0,
        Ok(limit) => limit,
        Err(_) => 0,
    }
}

/// Parses cgroup `memory.current` or v1 `memory.usage_in_bytes`, returning `None` on malformed input.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(super) fn parse_cgroup_memory_current(text: &str) -> Option<u64> {
    text.trim().parse::<u64>().ok()
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct CgroupMemoryStatDetails {
    pub anon: u64,
    pub anon_known: bool,
    pub active_anon: u64,
    pub active_anon_known: bool,
    pub file: u64,
    pub inactive_file: u64,
    pub file_dirty: u64,
    pub file_writeback: u64,
    pub workingset_refault_file: u64,
    pub slab_reclaimable: u64,
    pub slab_unreclaimable: u64,
}

/// Parses detailed counters from cgroup v2 `memory.stat` (with v1 `rss`/`cache` fallback).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(super) fn parse_cgroup_memory_stat_detailed(text: &str) -> CgroupMemoryStatDetails {
    let mut anon = None;
    let mut active_anon = None;
    let mut file = None;
    let mut inactive_file = 0_u64;
    let mut file_dirty = 0_u64;
    let mut file_writeback = 0_u64;
    let mut workingset_refault_file = 0_u64;
    let mut slab_reclaimable = 0_u64;
    let mut slab_unreclaimable = 0_u64;
    let mut v1_rss = None;
    let mut v1_cache = None;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let (Some(key), Some(val_str), None) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        let Ok(val) = val_str.parse::<u64>() else {
            continue;
        };
        match key {
            "anon" => anon = Some(val),
            "active_anon" => active_anon = Some(val),
            "file" => file = Some(val),
            "inactive_file" => inactive_file = val,
            "file_dirty" => file_dirty = val,
            "file_writeback" => file_writeback = val,
            "workingset_refault_file" => workingset_refault_file = val,
            "slab_reclaimable" => slab_reclaimable = val,
            "slab_unreclaimable" => slab_unreclaimable = val,
            "rss" => v1_rss = Some(val),
            "cache" => v1_cache = Some(val),
            _ => {}
        }
    }
    let resolved_anon = anon.or(v1_rss);
    CgroupMemoryStatDetails {
        anon: resolved_anon.unwrap_or(0),
        anon_known: resolved_anon.is_some(),
        active_anon: active_anon.unwrap_or(0),
        active_anon_known: active_anon.is_some(),
        file: file.or(v1_cache).unwrap_or(0),
        inactive_file,
        file_dirty,
        file_writeback,
        workingset_refault_file,
        slab_reclaimable,
        slab_unreclaimable,
    }
}

/// Parses `(anon, file, inactive_file)` from cgroup v2 `memory.stat` (with v1 `rss`/`cache` fallback).
#[cfg(test)]
pub(super) fn parse_cgroup_memory_stat(text: &str) -> (u64, u64, u64) {
    let details = parse_cgroup_memory_stat_detailed(text);
    (details.anon, details.file, details.inactive_file)
}

#[cfg(any(target_os = "linux", test))]
fn read_bounded_utf8_with_limit(path: &std::path::Path, max_bytes: u64) -> Option<String> {
    use std::io::Read;

    let file = std::fs::File::open(path).ok()?;
    let mut text = String::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_string(&mut text)
        .ok()?;
    if text.len() as u64 > max_bytes {
        // Fail closed rather than parsing a silently truncated proc/cgroup line.
        return None;
    }
    Some(text)
}

#[cfg(any(target_os = "linux", test))]
fn read_bounded_utf8(path: &std::path::Path) -> Option<String> {
    read_bounded_utf8_with_limit(path, MAX_PROC_OR_CGROUP_READ_BYTES)
}

#[cfg(any(target_os = "linux", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CgroupRelPath<'a> {
    Root,
    Nested(&'a std::path::Path),
}

/// Validates a `/proc/self/cgroup` or `mountinfo` root path relative to its
/// cgroup hierarchy root, rejecting traversal (`..`, `.`), empty segments, NUL
/// bytes, and non-rooted paths while preserving significant whitespace.
#[cfg(any(target_os = "linux", test))]
fn parse_cgroup_rel_path(raw: &str) -> Option<CgroupRelPath<'_>> {
    if raw == "/" {
        return Some(CgroupRelPath::Root);
    }
    if raw.contains('\0') {
        return None;
    }
    let rest = raw.strip_prefix('/')?;
    if rest.is_empty() {
        return None;
    }
    for segment in rest.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return None;
        }
    }
    Some(CgroupRelPath::Nested(std::path::Path::new(rest)))
}

#[cfg(any(target_os = "linux", test))]
fn path_exists_via_metadata(path: &std::path::Path) -> std::io::Result<bool> {
    match std::fs::metadata(path) {
        Ok(_) => Ok(true),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err),
    }
}

#[cfg(any(target_os = "linux", test))]
fn unescape_mountinfo_field(raw: &str) -> std::borrow::Cow<'_, str> {
    if !raw.contains('\\') {
        return std::borrow::Cow::Borrowed(raw);
    }
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 3 < bytes.len() {
            match &bytes[i + 1..i + 4] {
                b"040" => {
                    out.push(b' ');
                    i += 4;
                    continue;
                }
                b"011" => {
                    out.push(b'\t');
                    i += 4;
                    continue;
                }
                b"012" => {
                    out.push(b'\n');
                    i += 4;
                    continue;
                }
                b"134" => {
                    out.push(b'\\');
                    i += 4;
                    continue;
                }
                _ => {}
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    std::borrow::Cow::Owned(String::from_utf8(out).unwrap_or_else(|_| raw.to_owned()))
}

#[cfg(any(target_os = "linux", test))]
struct CgroupMountSpec<'a> {
    base_root: &'a std::path::Path,
    canonical_mount_point: &'a str,
    probe_files: &'a [&'a str],
}

#[cfg(any(target_os = "linux", test))]
struct MountInfoEntry {
    mount_id: u64,
    parent_id: u64,
    mount_root: String,
    mount_point: String,
    fs_type: String,
    super_opts: String,
}

#[cfg(any(target_os = "linux", test))]
fn parse_mountinfo_entries(proc_mountinfo: &str) -> Option<Vec<MountInfoEntry>> {
    let mut entries = Vec::new();
    let mut seen_ids = std::collections::HashSet::new();
    for line in proc_mountinfo.split_terminator('\n') {
        if line.is_empty() {
            continue;
        }
        let (pre, post) = line.split_once(" - ")?;
        let mut pre_fields = pre.split(' ').filter(|field| !field.is_empty());
        let (
            Some(raw_mount_id),
            Some(raw_parent_id),
            Some(raw_maj_min),
            Some(raw_mount_root),
            Some(raw_mount_point),
            Some(_mount_options),
        ) = (
            pre_fields.next(),
            pre_fields.next(),
            pre_fields.next(),
            pre_fields.next(),
            pre_fields.next(),
            pre_fields.next(),
        )
        else {
            return None;
        };
        let mount_id = raw_mount_id.parse::<u64>().ok()?;
        let parent_id = raw_parent_id.parse::<u64>().ok()?;
        let (raw_major, raw_minor) = raw_maj_min.split_once(':')?;
        raw_major.parse::<u32>().ok()?;
        raw_minor.parse::<u32>().ok()?;
        if !seen_ids.insert(mount_id) {
            return None;
        }

        let mut post_fields = post.split(' ').filter(|field| !field.is_empty());
        let (Some(fs_type), Some(_mount_source), Some(super_opts), None) = (
            post_fields.next(),
            post_fields.next(),
            post_fields.next(),
            post_fields.next(),
        ) else {
            return None;
        };
        entries.push(MountInfoEntry {
            mount_id,
            parent_id,
            mount_root: unescape_mountinfo_field(raw_mount_root).into_owned(),
            mount_point: unescape_mountinfo_field(raw_mount_point).into_owned(),
            fs_type: fs_type.to_owned(),
            super_opts: super_opts.to_owned(),
        });
    }
    Some(entries)
}

#[cfg(any(target_os = "linux", test))]
fn effective_cgroup_mount_base<'a>(
    entries: &[MountInfoEntry],
    spec: &'a CgroupMountSpec<'_>,
) -> &'a std::path::Path {
    if entries
        .iter()
        .any(|entry| std::path::Path::new(&entry.mount_point) == spec.base_root)
    {
        spec.base_root
    } else {
        std::path::Path::new(spec.canonical_mount_point)
    }
}

#[cfg(any(target_os = "linux", test))]
fn selected_ancestor_ids(
    entries: &[MountInfoEntry],
    selected_idx: usize,
) -> Option<std::collections::HashSet<u64>> {
    let selected = entries.get(selected_idx)?;
    let by_id: std::collections::HashMap<u64, &MountInfoEntry> = entries
        .iter()
        .map(|entry| (entry.mount_id, entry))
        .collect();

    let mut ancestors = std::collections::HashSet::with_capacity(entries.len().min(16));
    ancestors.insert(selected.mount_id);
    let mut cur = selected;

    for _ in 0..entries.len() {
        if cur.parent_id == cur.mount_id {
            if cur.mount_point == "/" {
                break;
            }
            return None;
        }
        let Some(&parent_entry) = by_id.get(&cur.parent_id) else {
            // Bounded synthetic test fixtures may omit ancestor root mounts above the cgroup root.
            break;
        };
        if !std::path::Path::new(&cur.mount_point)
            .starts_with(std::path::Path::new(&parent_entry.mount_point))
        {
            return None;
        }
        if !ancestors.insert(parent_entry.mount_id) {
            return None;
        }
        cur = parent_entry;
    }

    Some(ancestors)
}

#[cfg(any(target_os = "linux", test))]
fn has_obscuring_cgroup_mount(
    entries: &[MountInfoEntry],
    selected_idx: usize,
    effective_mount_base: &std::path::Path,
    target_mount_path: &std::path::Path,
    probe_files: &[&str],
) -> bool {
    let Some(ancestor_ids) = selected_ancestor_ids(entries, selected_idx) else {
        return true;
    };
    let by_id: std::collections::HashMap<u64, &MountInfoEntry> = entries
        .iter()
        .map(|entry| (entry.mount_id, entry))
        .collect();

    // Reject any off-chain mount stacked atop any selected ancestor (or atop
    // `selected` itself) at the same pathname, regardless of record ordering.
    for entry in entries {
        if !ancestor_ids.contains(&entry.mount_id)
            && let Some(parent_entry) = by_id.get(&entry.parent_id)
            && ancestor_ids.contains(&parent_entry.mount_id)
            && entry.mount_point == parent_entry.mount_point
        {
            return true;
        }
    }

    // Also reject any strict ancestor mount above `effective_mount_base` appearing
    // after `selected_idx` or whose last matching record is outside `ancestor_ids`.
    for (idx, entry) in entries.iter().enumerate() {
        let mp = std::path::Path::new(&entry.mount_point);
        if mp != effective_mount_base && effective_mount_base.starts_with(mp) {
            if idx > selected_idx {
                return true;
            }
            let Some((top_idx, top_entry)) = entries
                .iter()
                .enumerate()
                .rfind(|(_, candidate)| std::path::Path::new(&candidate.mount_point) == mp)
            else {
                return true;
            };
            if top_idx > selected_idx || !ancestor_ids.contains(&top_entry.mount_id) {
                return true;
            }
        }
    }

    entries.iter().any(|entry| {
        let mp = std::path::Path::new(&entry.mount_point);
        let covers_dir_or_ancestor = mp != effective_mount_base
            && mp.starts_with(effective_mount_base)
            && target_mount_path.starts_with(mp);
        let covers_metric_file = probe_files
            .iter()
            .chain(std::iter::once(&"memory.stat"))
            .any(|file| mp == target_mount_path.join(file));
        covers_dir_or_ancestor || covers_metric_file
    })
}

#[cfg(any(target_os = "linux", test))]
fn effective_cgroup_rel_path<'a>(
    proc_rel: CgroupRelPath<'a>,
    mount_root: CgroupRelPath<'_>,
) -> Option<CgroupRelPath<'a>> {
    match (mount_root, proc_rel) {
        (CgroupRelPath::Root, _) => Some(proc_rel),
        (CgroupRelPath::Nested(_), CgroupRelPath::Root) => None,
        (CgroupRelPath::Nested(mount_path), CgroupRelPath::Nested(proc_path)) => {
            let remainder = proc_path.strip_prefix(mount_path).ok()?;
            if remainder.as_os_str().is_empty() {
                Some(CgroupRelPath::Root)
            } else {
                Some(CgroupRelPath::Nested(remainder))
            }
        }
    }
}

#[cfg(any(target_os = "linux", test))]
fn resolve_cgroup_dir_with<F, M, P>(
    spec: &CgroupMountSpec<'_>,
    proc_cgroup: Option<&str>,
    proc_mountinfo: Option<&str>,
    matches_entry: F,
    matches_mount_fs: M,
    path_exists: P,
) -> Option<std::path::PathBuf>
where
    F: Fn(&str, &str) -> bool,
    M: Fn(&str, &str) -> bool,
    P: Fn(&std::path::Path) -> std::io::Result<bool>,
{
    // Without readable `/proc/self/cgroup` and `/proc/self/mountinfo`, process
    // membership and mount root cannot be established; fail closed rather than
    // attributing parent or host root cgroup values.
    let cgroup_text = proc_cgroup?;
    let mountinfo_text = proc_mountinfo?;

    let entries = parse_mountinfo_entries(mountinfo_text)?;
    let effective_mount_base = effective_cgroup_mount_base(&entries, spec);
    let (selected_idx, topmost_base_mount) = entries
        .iter()
        .enumerate()
        .rfind(|(_, entry)| std::path::Path::new(&entry.mount_point) == effective_mount_base)?;
    if !matches_mount_fs(&topmost_base_mount.fs_type, &topmost_base_mount.super_opts) {
        return None;
    }
    let mount_root = parse_cgroup_rel_path(&topmost_base_mount.mount_root)?;

    let has_probe_files = |dir: &std::path::Path| -> bool {
        spec.probe_files
            .iter()
            .any(|file| matches!(path_exists(&dir.join(file)), Ok(true)))
    };

    for line in cgroup_text.split_terminator('\n') {
        let mut parts = line.splitn(3, ':');
        let (Some(id), Some(controllers), Some(raw_rel)) =
            (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        if !matches_entry(id.trim(), controllers.trim()) {
            continue;
        }
        let proc_rel = parse_cgroup_rel_path(raw_rel)?;
        let effective_rel = effective_cgroup_rel_path(proc_rel, mount_root)?;
        let target_mount_path = match effective_rel {
            CgroupRelPath::Root => effective_mount_base.to_path_buf(),
            CgroupRelPath::Nested(rel) => effective_mount_base.join(rel),
        };
        if has_obscuring_cgroup_mount(
            &entries,
            selected_idx,
            effective_mount_base,
            &target_mount_path,
            spec.probe_files,
        ) {
            return None;
        }
        return match effective_rel {
            CgroupRelPath::Root => {
                has_probe_files(spec.base_root).then(|| spec.base_root.to_path_buf())
            }
            CgroupRelPath::Nested(rel) => {
                let candidate = spec.base_root.join(rel);
                match path_exists(&candidate) {
                    Ok(true) => has_probe_files(&candidate).then_some(candidate),
                    Ok(false) | Err(_) => None,
                }
            }
        };
    }
    None
}

#[cfg(any(target_os = "linux", test))]
fn resolve_cgroup_dir<F, M>(
    spec: &CgroupMountSpec<'_>,
    proc_cgroup: Option<&str>,
    proc_mountinfo: Option<&str>,
    matches_entry: F,
    matches_mount_fs: M,
) -> Option<std::path::PathBuf>
where
    F: Fn(&str, &str) -> bool,
    M: Fn(&str, &str) -> bool,
{
    resolve_cgroup_dir_with(
        spec,
        proc_cgroup,
        proc_mountinfo,
        matches_entry,
        matches_mount_fs,
        path_exists_via_metadata,
    )
}

#[cfg(any(target_os = "linux", test))]
fn resolve_cgroup_v2_dir(
    cgroup_root: &std::path::Path,
    proc_cgroup: Option<&str>,
    proc_mountinfo: Option<&str>,
) -> Option<std::path::PathBuf> {
    let spec = CgroupMountSpec {
        base_root: cgroup_root,
        canonical_mount_point: "/sys/fs/cgroup",
        probe_files: &["memory.current", "memory.max"],
    };
    resolve_cgroup_dir(
        &spec,
        proc_cgroup,
        proc_mountinfo,
        |id, controllers| id == "0" && controllers.is_empty(),
        |fs_type, _super_opts| fs_type == "cgroup2",
    )
}

#[cfg(any(target_os = "linux", test))]
fn resolve_cgroup_v1_memory_dir(
    cgroup_root: &std::path::Path,
    proc_cgroup: Option<&str>,
    proc_mountinfo: Option<&str>,
) -> Option<std::path::PathBuf> {
    let v1_root = cgroup_root.join("memory");
    let spec = CgroupMountSpec {
        base_root: &v1_root,
        canonical_mount_point: "/sys/fs/cgroup/memory",
        probe_files: &["memory.usage_in_bytes", "memory.limit_in_bytes"],
    };
    resolve_cgroup_dir(
        &spec,
        proc_cgroup,
        proc_mountinfo,
        |id, controllers| id != "0" && controllers.split(',').any(|c| c == "memory"),
        |fs_type, super_opts| {
            fs_type == "cgroup" && super_opts.split(',').any(|opt| opt == "memory")
        },
    )
}

#[cfg(any(target_os = "linux", test))]
fn read_cgroup_metrics(
    dir: &std::path::Path,
    current_file: &str,
    limit_file: &str,
) -> (u64, bool, u64, CgroupMemoryStatDetails) {
    let parsed_current = read_bounded_utf8(&dir.join(current_file))
        .and_then(|text| parse_cgroup_memory_current(&text));
    let (cgroup_current_bytes, cgroup_current_known) = match parsed_current {
        Some(current) => (current, true),
        None => (0, false),
    };
    let cgroup_limit_bytes = read_bounded_utf8(&dir.join(limit_file))
        .map(|text| parse_cgroup_memory_max(&text))
        .unwrap_or(0);
    let stat_details = read_bounded_utf8(&dir.join("memory.stat"))
        .map(|text| parse_cgroup_memory_stat_detailed(&text))
        .unwrap_or_default();
    (
        cgroup_current_bytes,
        cgroup_current_known,
        cgroup_limit_bytes,
        stat_details,
    )
}

#[cfg(any(target_os = "linux", test))]
pub(super) fn sample_os_process_memory_from(
    proc_root: &std::path::Path,
    cgroup_root: &std::path::Path,
) -> Option<ProcessMemorySample> {
    let status_text = read_bounded_utf8(&proc_root.join("self/status"));
    let has_status = status_text.is_some();
    let (rss_bytes, rss_anon_bytes, rss_file_bytes) = status_text
        .map(|text| parse_proc_status(&text))
        .unwrap_or((0, 0, 0));

    let proc_cgroup = read_bounded_utf8(&proc_root.join("self/cgroup"));
    let proc_mountinfo = read_bounded_utf8_with_limit(
        &proc_root.join("self/mountinfo"),
        MAX_PROC_MOUNTINFO_READ_BYTES,
    );
    let v2_dir = resolve_cgroup_v2_dir(
        cgroup_root,
        proc_cgroup.as_deref(),
        proc_mountinfo.as_deref(),
    );
    let v1_dir = if v2_dir.is_none() {
        resolve_cgroup_v1_memory_dir(
            cgroup_root,
            proc_cgroup.as_deref(),
            proc_mountinfo.as_deref(),
        )
    } else {
        None
    };

    let cgroup_metrics = if let Some(dir) = v2_dir.as_deref() {
        Some(read_cgroup_metrics(dir, "memory.current", "memory.max"))
    } else {
        v1_dir
            .as_deref()
            .map(|dir| read_cgroup_metrics(dir, "memory.usage_in_bytes", "memory.limit_in_bytes"))
    };

    if !has_status && cgroup_metrics.is_none() {
        return None;
    }

    let (cgroup_current_bytes, cgroup_current_known, cgroup_limit_bytes, stat_details) =
        cgroup_metrics.unwrap_or((0, false, 0, CgroupMemoryStatDetails::default()));

    Some(ProcessMemorySample {
        rss_bytes,
        rss_anon_bytes,
        rss_file_bytes,
        cgroup_current_bytes,
        cgroup_current_known,
        cgroup_limit_bytes,
        cgroup_anon_bytes: stat_details.anon,
        cgroup_anon_known: stat_details.anon_known,
        cgroup_active_anon_bytes: stat_details.active_anon,
        cgroup_active_anon_known: stat_details.active_anon_known,
        cgroup_file_bytes: stat_details.file,
        cgroup_inactive_file_bytes: stat_details.inactive_file,
        cgroup_file_dirty_bytes: stat_details.file_dirty,
        cgroup_file_writeback_bytes: stat_details.file_writeback,
        cgroup_workingset_refault_file: stat_details.workingset_refault_file,
        cgroup_slab_reclaimable_bytes: stat_details.slab_reclaimable,
        cgroup_slab_unreclaimable_bytes: stat_details.slab_unreclaimable,
    })
}

#[cfg(target_os = "linux")]
pub fn sample_os_process_memory() -> ProcessMemorySample {
    sample_os_process_memory_from(
        std::path::Path::new("/proc"),
        std::path::Path::new("/sys/fs/cgroup"),
    )
    .unwrap_or_default()
}

#[cfg(not(target_os = "linux"))]
pub fn sample_os_process_memory() -> ProcessMemorySample {
    ProcessMemorySample::default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_realistic_proc_status_and_cgroup_v2_files() {
        let proc_status = "\
Name:\ts3search-api
Umask:\t0022
State:\tS (sleeping)
VmPeak:\t 4194304 kB
VmSize:\t 2097152 kB
VmRSS:\t 1048576 kB
RssAnon:\t  786432 kB
RssFile:\t  262144 kB
RssShmem:\t       0 kB
Threads:\t16
";
        let (rss, anon, file) = parse_proc_status(proc_status);
        assert_eq!(rss, 1048576 * 1024);
        assert_eq!(anon, 786432 * 1024);
        assert_eq!(file, 262144 * 1024);

        let current = parse_cgroup_memory_current("2147483648\n").unwrap();
        let limit = parse_cgroup_memory_max("4294967296\n");
        let stat = "\
anon 1610612736
active_anon 1744830464
file 536870912
kernel 1048576
inactive_file 268435456
active_file 268435456
file_dirty 12582912
file_writeback 4194304
workingset_refault_file 91
slab_reclaimable 33554432
slab_unreclaimable 2097152
";
        let (cg_anon, cg_file, cg_inactive_file) = parse_cgroup_memory_stat(stat);
        let detailed = parse_cgroup_memory_stat_detailed(stat);
        assert_eq!(current, 2_147_483_648);
        assert_eq!(limit, 4_294_967_296);
        assert_eq!(cg_anon, 1_610_612_736);
        assert_eq!(detailed.active_anon, 1_744_830_464);
        assert_eq!(cg_file, 536_870_912);
        assert_eq!(cg_inactive_file, 268_435_456);
        assert_eq!(detailed.file_dirty, 12_582_912);
        assert_eq!(detailed.file_writeback, 4_194_304);
        assert_eq!(detailed.workingset_refault_file, 91);
        assert_eq!(detailed.slab_reclaimable, 33_554_432);
        assert_eq!(detailed.slab_unreclaimable, 2_097_152);

        let sample = ProcessMemorySample {
            rss_bytes: rss,
            rss_anon_bytes: anon,
            rss_file_bytes: file,
            cgroup_current_bytes: current,
            cgroup_current_known: true,
            cgroup_limit_bytes: limit,
            cgroup_anon_bytes: cg_anon,
            cgroup_anon_known: detailed.anon_known,
            cgroup_active_anon_bytes: detailed.active_anon,
            cgroup_active_anon_known: detailed.active_anon_known,
            cgroup_file_bytes: cg_file,
            cgroup_inactive_file_bytes: cg_inactive_file,
            cgroup_file_dirty_bytes: detailed.file_dirty,
            cgroup_file_writeback_bytes: detailed.file_writeback,
            cgroup_workingset_refault_file: detailed.workingset_refault_file,
            cgroup_slab_reclaimable_bytes: detailed.slab_reclaimable,
            cgroup_slab_unreclaimable_bytes: detailed.slab_unreclaimable,
        };
        assert_eq!(sample.cgroup_headroom_bytes(), 2_147_483_648);
        assert_eq!(sample.unaccounted_rss_bytes(500_000_000), rss - 500_000_000);
        assert_eq!(sample.cgroup_anon_deferred_thp_gap_bytes(), 134_217_728);
    }

    #[test]
    fn normalizes_unlimited_cgroup_v2_max_and_v1_sentinel() {
        assert_eq!(parse_cgroup_memory_max("max\n"), 0);
        assert_eq!(parse_cgroup_memory_max("max"), 0);
        // Common Linux cgroup v1 unlimited sentinel (PAGE_ALIGN(LONG_MAX)).
        assert_eq!(parse_cgroup_memory_max("9223372036854771712\n"), 0);
        assert_eq!(parse_cgroup_memory_max(&format!("{}\n", 1_u64 << 60)), 0);
        assert_eq!(
            parse_cgroup_memory_max(&format!("{}\n", (1_u64 << 60) - 1)),
            (1_u64 << 60) - 1
        );

        let v1_stat = "\
cache 409600
rss 819200
inactive_file 102400
";
        assert_eq!(
            parse_cgroup_memory_stat(v1_stat),
            (819_200, 409_600, 102_400)
        );
    }

    #[test]
    fn missing_empty_malformed_and_overflowing_fields_fail_safely_to_zero() {
        assert_eq!(parse_proc_status(""), (0, 0, 0));
        assert_eq!(
            parse_proc_status(
                "VmRSS: not_a_number kB\nRssAnon: -12 kB\nRssFile: 18446744073709551616 kB\n"
            ),
            (0, 0, 0)
        );
        // kB multiplication overflow saturates to u64::MAX without panicking.
        assert_eq!(
            parse_proc_status("VmRSS: 18446744073709551615 kB\n"),
            (u64::MAX, 0, 0)
        );
        assert_eq!(parse_proc_status("VmRSS: 123 MiB\n"), (0, 0, 0));

        assert_eq!(parse_cgroup_memory_current(""), None);
        assert_eq!(parse_cgroup_memory_current("abc\n"), None);
        assert_eq!(parse_cgroup_memory_current("-1\n"), None);
        assert_eq!(
            parse_cgroup_memory_current("99999999999999999999999999\n"),
            None
        );
        assert_eq!(parse_cgroup_memory_current("0\n"), Some(0));

        assert_eq!(parse_cgroup_memory_max(""), 0);
        assert_eq!(parse_cgroup_memory_max("unlimited\n"), 0);
        assert_eq!(parse_cgroup_memory_max("-1\n"), 0);
        assert_eq!(parse_cgroup_memory_max("99999999999999999999999999\n"), 0);

        assert_eq!(parse_cgroup_memory_stat(""), (0, 0, 0));
        assert_eq!(
            parse_cgroup_memory_stat(
                "anon nope\nfile 123 extra\ninactive_file 99999999999999999999999999\n"
            ),
            (0, 0, 0)
        );
    }

    #[test]
    fn over_limit_unlimited_and_unknown_current_headroom_clamp_to_zero() {
        let over_limit = ProcessMemorySample {
            rss_bytes: 1_000,
            cgroup_current_bytes: 5_000,
            cgroup_current_known: true,
            cgroup_limit_bytes: 4_000,
            ..Default::default()
        };
        assert_eq!(over_limit.cgroup_headroom_bytes(), 0);
        assert_eq!(over_limit.unaccounted_rss_bytes(1_500), 0);

        let unlimited = ProcessMemorySample {
            cgroup_current_bytes: 5_000,
            cgroup_current_known: true,
            cgroup_limit_bytes: 0,
            ..Default::default()
        };
        assert_eq!(unlimited.cgroup_headroom_bytes(), 0);

        let unknown_current = ProcessMemorySample {
            cgroup_current_bytes: 0,
            cgroup_current_known: false,
            cgroup_limit_bytes: 4_000,
            ..Default::default()
        };
        assert_eq!(unknown_current.cgroup_headroom_bytes(), 0);
    }

    fn write_test_file(path: &std::path::Path, contents: &str) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, contents).unwrap();
    }

    fn cgroup_v2_mountinfo(mount_root: &str) -> String {
        format!(
            "29 22 0:26 {mount_root} /sys/fs/cgroup rw,nosuid,nodev,noexec,relatime shared:7 - cgroup2 cgroup2 rw\n"
        )
    }

    fn cgroup_v1_memory_mountinfo(mount_root: &str) -> String {
        format!(
            "31 24 0:27 {mount_root} /sys/fs/cgroup/memory rw,nosuid,nodev,noexec,relatime shared:14 - cgroup cgroup rw,memory\n"
        )
    }

    #[test]
    fn nested_host_cgroup_v2_wins_over_populated_root() {
        let dir = tempfile::tempdir().unwrap();
        let proc_root = dir.path().join("proc");
        let cgroup_root = dir.path().join("sys/fs/cgroup");

        write_test_file(
            &proc_root.join("self/status"),
            "VmRSS:\t 2048 kB\nRssAnon:\t 1536 kB\nRssFile:\t 512 kB\n",
        );
        write_test_file(&proc_root.join("self/cgroup"), "0::/kubepods/pod1\n");
        write_test_file(&proc_root.join("self/mountinfo"), &cgroup_v2_mountinfo("/"));

        // Root cgroup files also exist with larger host-wide numbers.
        write_test_file(&cgroup_root.join("memory.current"), "9000000000\n");
        write_test_file(&cgroup_root.join("memory.max"), "16000000000\n");
        write_test_file(
            &cgroup_root.join("memory.stat"),
            "anon 8000000000\nfile 1000000000\ninactive_file 500000000\n",
        );

        // Process's own nested cgroup must win over root.
        let nested = cgroup_root.join("kubepods/pod1");
        write_test_file(&nested.join("memory.current"), "1000000000\n");
        write_test_file(&nested.join("memory.max"), "4294967296\n");
        write_test_file(
            &nested.join("memory.stat"),
            "anon 700000000\nfile 300000000\ninactive_file 100000000\n",
        );

        let sample = sample_os_process_memory_from(&proc_root, &cgroup_root).unwrap();
        assert_eq!(sample.rss_bytes, 2048 * 1024);
        assert_eq!(sample.rss_anon_bytes, 1536 * 1024);
        assert_eq!(sample.rss_file_bytes, 512 * 1024);
        assert!(sample.cgroup_current_known);
        assert_eq!(sample.cgroup_current_bytes, 1_000_000_000);
        assert_eq!(sample.cgroup_limit_bytes, 4_294_967_296);
        assert_eq!(sample.cgroup_anon_bytes, 700_000_000);
        assert_eq!(sample.cgroup_file_bytes, 300_000_000);
        assert_eq!(sample.cgroup_inactive_file_bytes, 100_000_000);
        assert_eq!(sample.cgroup_headroom_bytes(), 3_294_967_296);
    }

    #[test]
    fn namespaced_container_cgroup_v2_falls_back_to_root() {
        for (proc_cgroup_line, mount_root) in
            [("0::/kubepods/pod1\n", "/kubepods/pod1"), ("0::/\n", "/")]
        {
            let dir = tempfile::tempdir().unwrap();
            let proc_root = dir.path().join("proc");
            let cgroup_root = dir.path().join("sys/fs/cgroup");

            write_test_file(&proc_root.join("self/cgroup"), proc_cgroup_line);
            write_test_file(
                &proc_root.join("self/mountinfo"),
                &cgroup_v2_mountinfo(mount_root),
            );
            write_test_file(&cgroup_root.join("memory.current"), "512000000\n");
            write_test_file(&cgroup_root.join("memory.max"), "2147483648\n");
            write_test_file(
                &cgroup_root.join("memory.stat"),
                "anon 400000000\nfile 112000000\ninactive_file 32000000\n",
            );

            let sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
                .expect("direct root fallback should produce sample");
            assert!(sample.cgroup_current_known);
            assert_eq!(sample.cgroup_current_bytes, 512_000_000);
            assert_eq!(sample.cgroup_limit_bytes, 2_147_483_648);
            assert_eq!(sample.cgroup_anon_bytes, 400_000_000);
            assert_eq!(sample.cgroup_file_bytes, 112_000_000);
            assert_eq!(sample.cgroup_inactive_file_bytes, 32_000_000);
            assert_eq!(sample.cgroup_headroom_bytes(), 1_635_483_648);
        }
    }

    #[test]
    fn nested_cgroup_v1_resolves_memory_controller_path() {
        for proc_cgroup_content in [
            "4:memory:/kubepods/burstable\n1:name=systemd:/init.scope\n",
            "4:cpu,memory:/kubepods/burstable\n",
        ] {
            let dir = tempfile::tempdir().unwrap();
            let proc_root = dir.path().join("proc");
            let cgroup_root = dir.path().join("sys/fs/cgroup");

            write_test_file(&proc_root.join("self/cgroup"), proc_cgroup_content);
            write_test_file(
                &proc_root.join("self/mountinfo"),
                &cgroup_v1_memory_mountinfo("/"),
            );
            // Populate root v1 memory dir as well to verify nested wins.
            let v1_root = cgroup_root.join("memory");
            write_test_file(&v1_root.join("memory.usage_in_bytes"), "9999999999\n");
            write_test_file(&v1_root.join("memory.limit_in_bytes"), "19999999999\n");

            let v1_nested = v1_root.join("kubepods/burstable");
            write_test_file(&v1_nested.join("memory.usage_in_bytes"), "1073741824\n");
            write_test_file(&v1_nested.join("memory.limit_in_bytes"), "4294967296\n");
            write_test_file(
                &v1_nested.join("memory.stat"),
                "rss 800000000\ncache 273741824\ninactive_file 64000000\n",
            );

            let sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
                .expect("nested cgroup v1 should resolve");
            assert!(sample.cgroup_current_known);
            assert_eq!(sample.cgroup_current_bytes, 1_073_741_824);
            assert_eq!(sample.cgroup_limit_bytes, 4_294_967_296);
            assert_eq!(sample.cgroup_anon_bytes, 800_000_000);
            assert_eq!(sample.cgroup_file_bytes, 273_741_824);
            assert_eq!(sample.cgroup_inactive_file_bytes, 64_000_000);
            assert_eq!(sample.cgroup_headroom_bytes(), 3_221_225_472);
        }
    }

    #[test]
    fn missing_or_malformed_cgroup_current_reports_unknown_and_zero_headroom() {
        let four_gib = 4_u64 * 1024 * 1024 * 1024;
        for current_contents in [None, Some(""), Some("not_a_number\n"), Some("-42\n")] {
            let dir = tempfile::tempdir().unwrap();
            let proc_root = dir.path().join("proc");
            let cgroup_root = dir.path().join("sys/fs/cgroup");

            write_test_file(&proc_root.join("self/cgroup"), "0::/kubepods/pod1\n");
            write_test_file(&proc_root.join("self/mountinfo"), &cgroup_v2_mountinfo("/"));
            let nested = cgroup_root.join("kubepods/pod1");
            write_test_file(&nested.join("memory.max"), &format!("{four_gib}\n"));
            if let Some(contents) = current_contents {
                write_test_file(&nested.join("memory.current"), contents);
            }

            let sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
                .expect("limit-only cgroup v2 dir should still be sampled");
            assert!(!sample.cgroup_current_known);
            assert_eq!(sample.cgroup_current_bytes, 0);
            assert_eq!(sample.cgroup_limit_bytes, four_gib);
            assert_eq!(sample.cgroup_headroom_bytes(), 0);
        }
    }

    #[test]
    fn path_traversal_and_non_relative_cgroup_paths_are_rejected() {
        for bad_cgroup in [
            "0::/../../etc\n",
            "0::../../etc\n",
            "0:://etc\n",
            "0::kubepods/pod1\n",
            "0::/kubepods/../etc\n",
            "0::/./kubepods\n",
            "4:memory:/../../etc\n",
        ] {
            let dir = tempfile::tempdir().unwrap();
            let proc_root = dir.path().join("proc");
            let cgroup_root = dir.path().join("sys/fs/cgroup");

            // Create decoy files outside cgroup_root and in cgroup_root itself.
            write_test_file(&dir.path().join("etc/memory.current"), "123456\n");
            write_test_file(&dir.path().join("etc/memory.max"), "654321\n");
            write_test_file(&dir.path().join("etc/memory.usage_in_bytes"), "123456\n");
            write_test_file(&dir.path().join("etc/memory.limit_in_bytes"), "654321\n");
            write_test_file(&cgroup_root.join("memory.current"), "999999\n");
            write_test_file(&cgroup_root.join("memory.max"), "9999999\n");
            write_test_file(
                &cgroup_root.join("memory/memory.usage_in_bytes"),
                "999999\n",
            );
            write_test_file(
                &cgroup_root.join("memory/memory.limit_in_bytes"),
                "9999999\n",
            );

            write_test_file(&proc_root.join("self/cgroup"), bad_cgroup);
            write_test_file(
                &proc_root.join("self/mountinfo"),
                &format!(
                    "{}{}",
                    cgroup_v2_mountinfo("/"),
                    cgroup_v1_memory_mountinfo("/")
                ),
            );

            let sample = sample_os_process_memory_from(&proc_root, &cgroup_root);
            assert!(
                sample.is_none(),
                "expected rejected cgroup path `{}` to yield None, got {:?}",
                bad_cgroup.trim(),
                sample
            );
        }
    }

    #[test]
    fn missing_or_unreadable_proc_cgroup_does_not_attribute_root_cgroup() {
        let dir = tempfile::tempdir().unwrap();
        let proc_root = dir.path().join("proc");
        let cgroup_root = dir.path().join("sys/fs/cgroup");

        // Populate both cgroup v2 root and cgroup v1 memory root.
        write_test_file(&cgroup_root.join("memory.current"), "9000000000\n");
        write_test_file(&cgroup_root.join("memory.max"), "16000000000\n");
        write_test_file(
            &cgroup_root.join("memory/memory.usage_in_bytes"),
            "9000000000\n",
        );
        write_test_file(
            &cgroup_root.join("memory/memory.limit_in_bytes"),
            "16000000000\n",
        );

        // Omitted `proc_root/self/cgroup` and omitted `self/status` yields None.
        assert_eq!(
            sample_os_process_memory_from(&proc_root, &cgroup_root),
            None
        );
        let v2_mountinfo = cgroup_v2_mountinfo("/");
        let v1_mountinfo = cgroup_v1_memory_mountinfo("/");
        assert_eq!(resolve_cgroup_v2_dir(&cgroup_root, None, None), None);
        assert_eq!(
            resolve_cgroup_v2_dir(&cgroup_root, None, Some(&v2_mountinfo)),
            None
        );
        assert_eq!(resolve_cgroup_v1_memory_dir(&cgroup_root, None, None), None);
        assert_eq!(
            resolve_cgroup_v1_memory_dir(&cgroup_root, None, Some(&v1_mountinfo)),
            None
        );

        // With `proc_root/self/status` and `self/mountinfo` present but `self/cgroup` omitted,
        // RSS is sampled while cgroup fields stay unknown/zero instead of reading root cgroup values.
        write_test_file(
            &proc_root.join("self/status"),
            "VmRSS:\t 2048 kB\nRssAnon:\t 1536 kB\nRssFile:\t 512 kB\n",
        );
        write_test_file(
            &proc_root.join("self/mountinfo"),
            &format!("{v2_mountinfo}{v1_mountinfo}"),
        );
        let sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
            .expect("proc status should produce sample without cgroup metrics");
        assert_eq!(sample.rss_bytes, 2048 * 1024);
        assert!(!sample.cgroup_current_known);
        assert_eq!(sample.cgroup_current_bytes, 0);
        assert_eq!(sample.cgroup_limit_bytes, 0);
        assert_eq!(sample.cgroup_anon_bytes, 0);
        assert_eq!(sample.cgroup_file_bytes, 0);
        assert_eq!(sample.cgroup_inactive_file_bytes, 0);
        assert_eq!(sample.cgroup_headroom_bytes(), 0);
    }

    #[test]
    fn resolve_cgroup_dir_fails_closed_on_non_not_found_errors_without_root_fallback() {
        let base_root = std::path::Path::new("/sys/fs/cgroup");
        let candidate = base_root.join("kubepods/pod1");
        let spec = CgroupMountSpec {
            base_root,
            canonical_mount_point: "/sys/fs/cgroup",
            probe_files: &["memory.current", "memory.max"],
        };
        let root_mountinfo = cgroup_v2_mountinfo("/");
        let matches_v2_entry = |id: &str, controllers: &str| id == "0" && controllers.is_empty();
        let matches_v2_fs = |fs_type: &str, _super_opts: &str| fs_type == "cgroup2";

        for err_kind in [
            std::io::ErrorKind::PermissionDenied,
            std::io::ErrorKind::Other,
        ] {
            let resolved = resolve_cgroup_dir_with(
                &spec,
                Some("0::/kubepods/pod1\n"),
                Some(&root_mountinfo),
                matches_v2_entry,
                matches_v2_fs,
                |path| {
                    if path == candidate {
                        Err(std::io::Error::new(err_kind, "injected error"))
                    } else if path.parent() == Some(base_root) {
                        Ok(true)
                    } else {
                        Ok(false)
                    }
                },
            );
            assert_eq!(
                resolved, None,
                "expected {err_kind:?} on candidate to fail closed without base_root fallback"
            );
        }

        // Reachable candidate without probe files (e.g. probe PermissionDenied or empty dir)
        // must also fail closed rather than falling back to populated `base_root`.
        let reachable_no_probes = resolve_cgroup_dir_with(
            &spec,
            Some("0::/kubepods/pod1\n"),
            Some(&root_mountinfo),
            matches_v2_entry,
            matches_v2_fs,
            |path| {
                if path == candidate {
                    Ok(true)
                } else if path.parent() == Some(&candidate) {
                    Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "probe unreadable",
                    ))
                } else if path.parent() == Some(base_root) {
                    Ok(true)
                } else {
                    Ok(false)
                }
            },
        );
        assert_eq!(reachable_no_probes, None);

        // `ErrorKind::NotFound` (`Ok(false)`) on `candidate` when `mount_root == "/"` must also
        // fail closed rather than blindly falling back to `base_root`.
        let not_found_with_root_mount = resolve_cgroup_dir_with(
            &spec,
            Some("0::/kubepods/pod1\n"),
            Some(&root_mountinfo),
            matches_v2_entry,
            matches_v2_fs,
            |path| {
                if path == candidate {
                    Ok(false)
                } else if path.parent() == Some(base_root) {
                    Ok(true)
                } else {
                    Ok(false)
                }
            },
        );
        assert_eq!(not_found_with_root_mount, None);

        // Partial mount (`mount_root == "/kubepods"`) with missing leaf `pod1` must fail closed
        // instead of falling back to parent `base_root`.
        let partial_mountinfo = cgroup_v2_mountinfo("/kubepods");
        let missing_partial_leaf = resolve_cgroup_dir_with(
            &spec,
            Some("0::/kubepods/pod1\n"),
            Some(&partial_mountinfo),
            matches_v2_entry,
            matches_v2_fs,
            |path| {
                if path == base_root.join("pod1") {
                    Ok(false)
                } else if path.parent() == Some(base_root) {
                    Ok(true)
                } else {
                    Ok(false)
                }
            },
        );
        assert_eq!(missing_partial_leaf, None);

        // Exact mount (`mount_root == "/kubepods/pod1"`) matches `base_root` itself.
        let exact_mountinfo = cgroup_v2_mountinfo("/kubepods/pod1");
        let exact_mount_resolved = resolve_cgroup_dir_with(
            &spec,
            Some("0::/kubepods/pod1\n"),
            Some(&exact_mountinfo),
            matches_v2_entry,
            matches_v2_fs,
            |path| Ok(path.parent() == Some(base_root)),
        );
        assert_eq!(exact_mount_resolved, Some(base_root.to_path_buf()));
    }

    #[test]
    fn partially_mounted_cgroup_v2_resolves_leaf_over_populated_parent_mount_root() {
        let dir = tempfile::tempdir().unwrap();
        let proc_root = dir.path().join("proc");
        let cgroup_root = dir.path().join("sys/fs/cgroup");

        write_test_file(
            &proc_root.join("self/status"),
            "VmRSS:\t 2048 kB\nRssAnon:\t 1536 kB\nRssFile:\t 512 kB\n",
        );
        write_test_file(
            &proc_root.join("self/cgroup"),
            "0::/kubepods/pod1/container1\n",
        );
        write_test_file(
            &proc_root.join("self/mountinfo"),
            &cgroup_v2_mountinfo("/kubepods/pod1"),
        );

        // `<cgroup_root>` holds the parent pod cgroup `/kubepods/pod1` with larger pod numbers.
        write_test_file(&cgroup_root.join("memory.current"), "9000000000\n");
        write_test_file(&cgroup_root.join("memory.max"), "16000000000\n");
        write_test_file(
            &cgroup_root.join("memory.stat"),
            "anon 8000000000\nfile 1000000000\ninactive_file 500000000\n",
        );

        // `<cgroup_root>/container1` is the process's actual leaf cgroup.
        let leaf = cgroup_root.join("container1");
        write_test_file(&leaf.join("memory.current"), "512000000\n");
        write_test_file(&leaf.join("memory.max"), "2147483648\n");
        write_test_file(
            &leaf.join("memory.stat"),
            "anon 400000000\nfile 112000000\ninactive_file 32000000\n",
        );

        let sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
            .expect("partially mounted leaf cgroup should resolve");
        assert_eq!(sample.rss_bytes, 2048 * 1024);
        assert!(sample.cgroup_current_known);
        assert_eq!(sample.cgroup_current_bytes, 512_000_000);
        assert_eq!(sample.cgroup_limit_bytes, 2_147_483_648);
        assert_eq!(sample.cgroup_anon_bytes, 400_000_000);
        assert_eq!(sample.cgroup_file_bytes, 112_000_000);
        assert_eq!(sample.cgroup_inactive_file_bytes, 32_000_000);
        assert_eq!(sample.cgroup_headroom_bytes(), 1_635_483_648);
    }

    #[test]
    fn partially_mounted_cgroup_v2_missing_leaf_or_mountinfo_fails_closed() {
        // Case 1: `mount_root = /kubepods/pod1`, `cgroup = 0::/kubepods/pod1/container1`,
        // `<cgroup_root>/container1` is missing while `<cgroup_root>` has pod metrics.
        {
            let dir = tempfile::tempdir().unwrap();
            let proc_root = dir.path().join("proc");
            let cgroup_root = dir.path().join("sys/fs/cgroup");

            write_test_file(
                &proc_root.join("self/status"),
                "VmRSS:\t 2048 kB\nRssAnon:\t 1536 kB\nRssFile:\t 512 kB\n",
            );
            write_test_file(
                &proc_root.join("self/cgroup"),
                "0::/kubepods/pod1/container1\n",
            );
            write_test_file(
                &proc_root.join("self/mountinfo"),
                &cgroup_v2_mountinfo("/kubepods/pod1"),
            );

            write_test_file(&cgroup_root.join("memory.current"), "9000000000\n");
            write_test_file(&cgroup_root.join("memory.max"), "16000000000\n");

            let sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
                .expect("proc status should still yield RSS sample");
            assert_eq!(sample.rss_bytes, 2048 * 1024);
            assert!(!sample.cgroup_current_known);
            assert_eq!(sample.cgroup_current_bytes, 0);
            assert_eq!(sample.cgroup_limit_bytes, 0);
            assert_eq!(sample.cgroup_headroom_bytes(), 0);
        }

        // Case 2: missing `self/mountinfo` on nested `/proc/self/cgroup` fails closed
        // without blind `base_root` fallback.
        {
            let dir = tempfile::tempdir().unwrap();
            let proc_root = dir.path().join("proc");
            let cgroup_root = dir.path().join("sys/fs/cgroup");

            write_test_file(
                &proc_root.join("self/status"),
                "VmRSS:\t 2048 kB\nRssAnon:\t 1536 kB\nRssFile:\t 512 kB\n",
            );
            write_test_file(
                &proc_root.join("self/cgroup"),
                "0::/kubepods/pod1/container1\n",
            );
            write_test_file(&cgroup_root.join("memory.current"), "9000000000\n");
            write_test_file(&cgroup_root.join("memory.max"), "16000000000\n");

            let sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
                .expect("proc status should still yield RSS sample");
            assert!(!sample.cgroup_current_known);
            assert_eq!(sample.cgroup_current_bytes, 0);
            assert_eq!(sample.cgroup_limit_bytes, 0);
            assert_eq!(sample.cgroup_headroom_bytes(), 0);
        }

        // Case 3: component-boundary prefix mismatch (`/kubepods/pod1` vs `/kubepods/pod10/container1`)
        // fails closed without reading `<cgroup_root>` or `<cgroup_root>/container1`.
        {
            let dir = tempfile::tempdir().unwrap();
            let proc_root = dir.path().join("proc");
            let cgroup_root = dir.path().join("sys/fs/cgroup");

            write_test_file(
                &proc_root.join("self/status"),
                "VmRSS:\t 2048 kB\nRssAnon:\t 1536 kB\nRssFile:\t 512 kB\n",
            );
            write_test_file(
                &proc_root.join("self/cgroup"),
                "0::/kubepods/pod10/container1\n",
            );
            write_test_file(
                &proc_root.join("self/mountinfo"),
                &cgroup_v2_mountinfo("/kubepods/pod1"),
            );
            write_test_file(&cgroup_root.join("memory.current"), "9000000000\n");
            write_test_file(&cgroup_root.join("memory.max"), "16000000000\n");
            write_test_file(
                &cgroup_root.join("container1/memory.current"),
                "512000000\n",
            );
            write_test_file(&cgroup_root.join("container1/memory.max"), "2147483648\n");

            let sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
                .expect("proc status should still yield RSS sample");
            assert!(!sample.cgroup_current_known);
            assert_eq!(sample.cgroup_current_bytes, 0);
            assert_eq!(sample.cgroup_limit_bytes, 0);
            assert_eq!(sample.cgroup_headroom_bytes(), 0);
        }
    }

    #[test]
    fn mountinfo_unescapes_octal_paths_and_rejects_malformed_mount_root() {
        let dir = tempfile::tempdir().unwrap();
        let proc_root = dir.path().join("proc");
        let cgroup_root = dir.path().join("sys/fs/cgroup");

        write_test_file(
            &proc_root.join("self/cgroup"),
            "0::/kubepods/my pod\\leaf/container1\n",
        );
        // Custom cgroup_root mount point with octal-escaped space and backslash in mount_root.
        let mountinfo = format!(
            "29 22 0:26 /kubepods/my\\040pod\\134leaf {} rw - cgroup2 cgroup2 rw\n",
            cgroup_root.display()
        );
        write_test_file(&proc_root.join("self/mountinfo"), &mountinfo);
        write_test_file(
            &cgroup_root.join("container1/memory.current"),
            "256000000\n",
        );
        write_test_file(&cgroup_root.join("container1/memory.max"), "1073741824\n");

        let sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
            .expect("octal-escaped mount_root matching cgroup_root should resolve");
        assert!(sample.cgroup_current_known);
        assert_eq!(sample.cgroup_current_bytes, 256_000_000);
        assert_eq!(sample.cgroup_limit_bytes, 1_073_741_824);

        // Malformed `mount_root` values must be rejected.
        for bad_mount_root in ["/../etc", "relative/path", "/./kubepods", "/kubepods/../x"] {
            assert_eq!(
                resolve_cgroup_v2_dir(
                    &cgroup_root,
                    Some("0::/kubepods/pod1\n"),
                    Some(&cgroup_v2_mountinfo(bad_mount_root)),
                ),
                None,
                "expected malformed mount_root `{bad_mount_root}` to fail closed"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn inaccessible_nested_cgroup_dir_and_unreadable_proc_cgroup_fail_closed() {
        use std::os::unix::fs::PermissionsExt;

        struct RestorePerms<'a>(&'a std::path::Path, u32);
        impl Drop for RestorePerms<'_> {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(self.0, std::fs::Permissions::from_mode(self.1));
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let proc_root = dir.path().join("proc");
        let cgroup_root = dir.path().join("sys/fs/cgroup");

        write_test_file(&proc_root.join("self/cgroup"), "0::/kubepods/pod1\n");
        write_test_file(&proc_root.join("self/mountinfo"), &cgroup_v2_mountinfo("/"));
        write_test_file(&cgroup_root.join("memory.current"), "9000000000\n");
        write_test_file(&cgroup_root.join("memory.max"), "16000000000\n");

        let kubepods = cgroup_root.join("kubepods");
        let nested = kubepods.join("pod1");
        write_test_file(&nested.join("memory.current"), "1000000000\n");
        write_test_file(&nested.join("memory.max"), "4294967296\n");

        // Case 1: unreadable `proc_root/self/cgroup` must not attribute root cgroup values.
        let proc_cgroup_path = proc_root.join("self/cgroup");
        std::fs::set_permissions(&proc_cgroup_path, std::fs::Permissions::from_mode(0o000))
            .unwrap();
        let proc_guard = RestorePerms(&proc_cgroup_path, 0o644);
        if std::fs::File::open(&proc_cgroup_path).is_err() {
            assert_eq!(
                sample_os_process_memory_from(&proc_root, &cgroup_root),
                None
            );
        }
        drop(proc_guard);

        // Case 2: `kubepods` chmod 0o000 yields PermissionDenied on `nested`; must not fall
        // back to populated root cgroup.
        std::fs::set_permissions(&kubepods, std::fs::Permissions::from_mode(0o000)).unwrap();
        let dir_guard = RestorePerms(&kubepods, 0o755);
        if matches!(
            std::fs::metadata(&nested),
            Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied
        ) {
            assert_eq!(
                sample_os_process_memory_from(&proc_root, &cgroup_root),
                None
            );
        }
        drop(dir_guard);

        // Case 3: `nested` is reachable, `memory.current` is unreadable (0o000), and
        // `memory.max` is readable -> uses `nested` with unknown current / 0 headroom
        // instead of falling back to populated root cgroup.
        let nested_current = nested.join("memory.current");
        std::fs::set_permissions(&nested_current, std::fs::Permissions::from_mode(0o000)).unwrap();
        let _file_guard = RestorePerms(&nested_current, 0o644);
        if std::fs::File::open(&nested_current).is_err() {
            let sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
                .expect("reachable nested cgroup with readable memory.max should sample");
            assert!(!sample.cgroup_current_known);
            assert_eq!(sample.cgroup_current_bytes, 0);
            assert_eq!(sample.cgroup_limit_bytes, 4_294_967_296);
            assert_eq!(sample.cgroup_headroom_bytes(), 0);
        }
    }

    #[test]
    fn oversized_mountinfo_fails_closed_instead_of_truncating() {
        let dir = tempfile::tempdir().unwrap();
        let proc_root = dir.path().join("proc");
        let cgroup_root = dir.path().join("sys/fs/cgroup");
        std::fs::create_dir_all(proc_root.join("self")).unwrap();
        let nested = cgroup_root.join("kubepods/pod1");
        std::fs::create_dir_all(&nested).unwrap();

        std::fs::write(proc_root.join("self/status"), "VmRSS:\t   1024 kB\n").unwrap();
        std::fs::write(proc_root.join("self/cgroup"), "0::/kubepods/pod1\n").unwrap();
        std::fs::write(nested.join("memory.current"), "100\n").unwrap();
        std::fs::write(nested.join("memory.max"), "200\n").unwrap();

        let matching = "30 1 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n";
        let line = "20 1 0:20 / /tmp rw - tmpfs tmpfs rw\n";
        let repeats = (MAX_PROC_MOUNTINFO_READ_BYTES as usize / line.len()) + 8;
        let mut oversized = String::with_capacity(matching.len() + repeats * line.len());
        // Put the matching cgroup2 record BEFORE the overflow padding so a buggy
        // truncating reader would parse it and succeed, proving fail-closed behavior.
        oversized.push_str(matching);
        for _ in 0..repeats {
            oversized.push_str(line);
        }
        std::fs::write(proc_root.join("self/mountinfo"), &oversized).unwrap();

        let sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
            .expect("status remains readable");
        assert_eq!(sample.rss_bytes, 1024 * 1024);
        assert!(!sample.cgroup_current_known);
        assert_eq!(sample.cgroup_current_bytes, 0);
        assert_eq!(sample.cgroup_limit_bytes, 0);
        assert_eq!(sample.cgroup_headroom_bytes(), 0);
    }

    #[test]
    fn cgroup_rel_path_preserves_whitespace_components_and_does_not_trim() {
        // Case 1: whitespace-only child name (`0::/kubepods/pod1/ ` with `mount_root = /kubepods/pod1`)
        // with populated parent `/kubepods/pod1` decoys.
        {
            let dir = tempfile::tempdir().unwrap();
            let proc_root = dir.path().join("proc");
            let cgroup_root = dir.path().join("sys/fs/cgroup");

            write_test_file(
                &proc_root.join("self/status"),
                "VmRSS:\t 2048 kB\nRssAnon:\t 1536 kB\nRssFile:\t 512 kB\n",
            );
            write_test_file(&proc_root.join("self/cgroup"), "0::/kubepods/pod1/ \n");
            write_test_file(
                &proc_root.join("self/mountinfo"),
                &cgroup_v2_mountinfo("/kubepods/pod1"),
            );

            // Parent `/kubepods/pod1` decoys must never be attributed when child `" "` is missing.
            write_test_file(&cgroup_root.join("memory.current"), "9000000000\n");
            write_test_file(&cgroup_root.join("memory.max"), "16000000000\n");

            assert_eq!(
                resolve_cgroup_v2_dir(
                    &cgroup_root,
                    Some("0::/kubepods/pod1/ \n"),
                    Some(&cgroup_v2_mountinfo("/kubepods/pod1")),
                ),
                None
            );
            let missing_sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
                .expect("proc status should still yield RSS sample");
            assert_eq!(missing_sample.rss_bytes, 2048 * 1024);
            assert!(!missing_sample.cgroup_current_known);
            assert_eq!(missing_sample.cgroup_current_bytes, 0);
            assert_eq!(missing_sample.cgroup_limit_bytes, 0);
            assert_eq!(missing_sample.cgroup_headroom_bytes(), 0);

            // When `<cgroup_root>/ ` exists with distinct metrics, resolve and read the child.
            let ws_child = cgroup_root.join(" ");
            write_test_file(&ws_child.join("memory.current"), "256000000\n");
            write_test_file(&ws_child.join("memory.max"), "1073741824\n");

            assert_eq!(
                resolve_cgroup_v2_dir(
                    &cgroup_root,
                    Some("0::/kubepods/pod1/ \n"),
                    Some(&cgroup_v2_mountinfo("/kubepods/pod1")),
                ),
                Some(ws_child)
            );
            let present_sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
                .expect("existing whitespace-only child cgroup should resolve");
            assert!(present_sample.cgroup_current_known);
            assert_eq!(present_sample.cgroup_current_bytes, 256_000_000);
            assert_eq!(present_sample.cgroup_limit_bytes, 1_073_741_824);
            assert_eq!(present_sample.cgroup_headroom_bytes(), 817_741_824);
        }

        // Case 2: trailing whitespace (`0::/kubepods/pod1/child `) is preserved and never
        // trimmed into `child`.
        {
            let dir = tempfile::tempdir().unwrap();
            let proc_root = dir.path().join("proc");
            let cgroup_root = dir.path().join("sys/fs/cgroup");

            write_test_file(
                &proc_root.join("self/status"),
                "VmRSS:\t 2048 kB\nRssAnon:\t 1536 kB\nRssFile:\t 512 kB\n",
            );
            write_test_file(&proc_root.join("self/cgroup"), "0::/kubepods/pod1/child \n");
            write_test_file(
                &proc_root.join("self/mountinfo"),
                &cgroup_v2_mountinfo("/kubepods/pod1"),
            );

            // Populate `child` decoy and parent decoy.
            write_test_file(&cgroup_root.join("memory.current"), "9000000000\n");
            write_test_file(&cgroup_root.join("memory.max"), "16000000000\n");
            write_test_file(&cgroup_root.join("child/memory.current"), "800000000\n");
            write_test_file(&cgroup_root.join("child/memory.max"), "2000000000\n");

            assert_eq!(
                resolve_cgroup_v2_dir(
                    &cgroup_root,
                    Some("0::/kubepods/pod1/child \n"),
                    Some(&cgroup_v2_mountinfo("/kubepods/pod1")),
                ),
                None
            );
            let missing_sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
                .expect("proc status should still yield RSS sample");
            assert!(!missing_sample.cgroup_current_known);
            assert_eq!(missing_sample.cgroup_current_bytes, 0);
            assert_eq!(missing_sample.cgroup_limit_bytes, 0);
            assert_eq!(missing_sample.cgroup_headroom_bytes(), 0);

            // When `<cgroup_root>/child ` exists, resolve it instead of `child`.
            let trailing_ws_child = cgroup_root.join("child ");
            write_test_file(&trailing_ws_child.join("memory.current"), "128000000\n");
            write_test_file(&trailing_ws_child.join("memory.max"), "536870912\n");

            assert_eq!(
                resolve_cgroup_v2_dir(
                    &cgroup_root,
                    Some("0::/kubepods/pod1/child \n"),
                    Some(&cgroup_v2_mountinfo("/kubepods/pod1")),
                ),
                Some(trailing_ws_child)
            );
            let present_sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
                .expect("existing trailing-whitespace child cgroup should resolve");
            assert!(present_sample.cgroup_current_known);
            assert_eq!(present_sample.cgroup_current_bytes, 128_000_000);
            assert_eq!(present_sample.cgroup_limit_bytes, 536_870_912);
            assert_eq!(present_sample.cgroup_headroom_bytes(), 408_870_912);
        }
    }

    #[test]
    fn interior_dot_components_in_cgroup_or_mount_root_fail_closed() {
        for (proc_cgroup, mount_root) in [
            ("0::/kubepods/./pod1\n", "/"),
            ("0::/kubepods/pod1\n", "/kubepods/./pod1"),
            ("0::/kubepods/./pod1\n", "/kubepods/./pod1"),
            ("0::/kubepods/pod1/.\n", "/"),
            ("0::/kubepods/pod1/\n", "/"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let proc_root = dir.path().join("proc");
            let cgroup_root = dir.path().join("sys/fs/cgroup");

            write_test_file(
                &proc_root.join("self/status"),
                "VmRSS:\t 2048 kB\nRssAnon:\t 1536 kB\nRssFile:\t 512 kB\n",
            );
            write_test_file(&proc_root.join("self/cgroup"), proc_cgroup);
            write_test_file(
                &proc_root.join("self/mountinfo"),
                &cgroup_v2_mountinfo(mount_root),
            );

            // Populate host/parent/resolved decoy files that Path normalization would hit.
            for decoy in [
                cgroup_root.clone(),
                cgroup_root.join("kubepods"),
                cgroup_root.join("kubepods/pod1"),
                cgroup_root.join("pod1"),
            ] {
                write_test_file(&decoy.join("memory.current"), "9000000000\n");
                write_test_file(&decoy.join("memory.max"), "16000000000\n");
            }

            assert_eq!(
                resolve_cgroup_v2_dir(
                    &cgroup_root,
                    Some(proc_cgroup),
                    Some(&cgroup_v2_mountinfo(mount_root)),
                ),
                None,
                "expected interior/trailing dot or slash ({proc_cgroup:?}, {mount_root:?}) to be rejected"
            );
            let sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
                .expect("proc status should still yield RSS sample");
            assert_eq!(sample.rss_bytes, 2048 * 1024);
            assert!(!sample.cgroup_current_known);
            assert_eq!(sample.cgroup_current_bytes, 0);
            assert_eq!(sample.cgroup_limit_bytes, 0);
            assert_eq!(sample.cgroup_headroom_bytes(), 0);
        }
    }

    #[test]
    fn mountinfo_preserves_unicode_whitespace_in_mount_root() {
        // Case 1: mount root ending in U+00A0 with membership lacking U+00A0 must not
        // strip U+00A0 and falsely match root decoy metrics.
        {
            let dir = tempfile::tempdir().unwrap();
            let proc_root = dir.path().join("proc");
            let cgroup_root = dir.path().join("sys/fs/cgroup");

            write_test_file(
                &proc_root.join("self/status"),
                "VmRSS:\t 2048 kB\nRssAnon:\t 1536 kB\nRssFile:\t 512 kB\n",
            );
            write_test_file(&proc_root.join("self/cgroup"), "0::/pod\n");
            write_test_file(
                &proc_root.join("self/mountinfo"),
                &cgroup_v2_mountinfo("/pod\u{00a0}"),
            );
            write_test_file(&cgroup_root.join("memory.current"), "9000000000\n");
            write_test_file(&cgroup_root.join("memory.max"), "16000000000\n");

            let sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
                .expect("proc status should still yield RSS sample");
            assert_eq!(sample.rss_bytes, 2048 * 1024);
            assert!(!sample.cgroup_current_known);
            assert_eq!(sample.cgroup_current_bytes, 0);
            assert_eq!(sample.cgroup_limit_bytes, 0);
            assert_eq!(sample.cgroup_headroom_bytes(), 0);
        }

        // Case 2: matching mount root and membership containing U+00A0 resolves cleanly.
        {
            let dir = tempfile::tempdir().unwrap();
            let proc_root = dir.path().join("proc");
            let cgroup_root = dir.path().join("sys/fs/cgroup");

            write_test_file(
                &proc_root.join("self/status"),
                "VmRSS:\t 2048 kB\nRssAnon:\t 1536 kB\nRssFile:\t 512 kB\n",
            );
            write_test_file(&proc_root.join("self/cgroup"), "0::/pod\u{00a0}\n");
            write_test_file(
                &proc_root.join("self/mountinfo"),
                &cgroup_v2_mountinfo("/pod\u{00a0}"),
            );
            write_test_file(&cgroup_root.join("memory.current"), "5242880\n");
            write_test_file(&cgroup_root.join("memory.max"), "10485760\n");

            let sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
                .expect("matching U+00A0 mount root and membership should sample");
            assert!(sample.cgroup_current_known);
            assert_eq!(sample.cgroup_current_bytes, 5_242_880);
            assert_eq!(sample.cgroup_limit_bytes, 10_485_760);
            assert_eq!(sample.cgroup_headroom_bytes(), 5_242_880);
        }
    }

    #[test]
    fn cgroup_rel_path_preserves_trailing_carriage_return() {
        // Case 1: missing `child\r` with populated `child` decoy must fail closed.
        {
            let dir = tempfile::tempdir().unwrap();
            let proc_root = dir.path().join("proc");
            let cgroup_root = dir.path().join("sys/fs/cgroup");

            write_test_file(
                &proc_root.join("self/status"),
                "VmRSS:\t 2048 kB\nRssAnon:\t 1536 kB\nRssFile:\t 512 kB\n",
            );
            write_test_file(
                &proc_root.join("self/cgroup"),
                "0::/kubepods/pod1/child\r\n",
            );
            write_test_file(
                &proc_root.join("self/mountinfo"),
                &cgroup_v2_mountinfo("/kubepods/pod1"),
            );
            write_test_file(&cgroup_root.join("child/memory.current"), "9000000000\n");
            write_test_file(&cgroup_root.join("child/memory.max"), "16000000000\n");

            assert_eq!(
                resolve_cgroup_v2_dir(
                    &cgroup_root,
                    Some("0::/kubepods/pod1/child\r\n"),
                    Some(&cgroup_v2_mountinfo("/kubepods/pod1")),
                ),
                None
            );
            let sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
                .expect("proc status should still yield RSS sample");
            assert!(!sample.cgroup_current_known);
            assert_eq!(sample.cgroup_current_bytes, 0);
            assert_eq!(sample.cgroup_limit_bytes, 0);
            assert_eq!(sample.cgroup_headroom_bytes(), 0);
        }

        // Case 2: existing `child\r` resolves directly rather than `child` decoy.
        {
            let dir = tempfile::tempdir().unwrap();
            let proc_root = dir.path().join("proc");
            let cgroup_root = dir.path().join("sys/fs/cgroup");

            write_test_file(
                &proc_root.join("self/status"),
                "VmRSS:\t 2048 kB\nRssAnon:\t 1536 kB\nRssFile:\t 512 kB\n",
            );
            write_test_file(
                &proc_root.join("self/cgroup"),
                "0::/kubepods/pod1/child\r\n",
            );
            write_test_file(
                &proc_root.join("self/mountinfo"),
                &cgroup_v2_mountinfo("/kubepods/pod1"),
            );
            write_test_file(&cgroup_root.join("child/memory.current"), "9000000000\n");
            write_test_file(&cgroup_root.join("child/memory.max"), "16000000000\n");
            let cr_child = cgroup_root.join("child\r");
            write_test_file(&cr_child.join("memory.current"), "3145728\n");
            write_test_file(&cr_child.join("memory.max"), "8388608\n");

            assert_eq!(
                resolve_cgroup_v2_dir(
                    &cgroup_root,
                    Some("0::/kubepods/pod1/child\r\n"),
                    Some(&cgroup_v2_mountinfo("/kubepods/pod1")),
                ),
                Some(cr_child)
            );
            let sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
                .expect("matching trailing CR cgroup should sample");
            assert!(sample.cgroup_current_known);
            assert_eq!(sample.cgroup_current_bytes, 3_145_728);
            assert_eq!(sample.cgroup_limit_bytes, 8_388_608);
            assert_eq!(sample.cgroup_headroom_bytes(), 5_242_880);
        }
    }

    #[test]
    fn nested_and_overmounted_cgroup_paths_in_mountinfo_fail_closed() {
        // Case 1: Codex v2 nested mount fixture covering `/sys/fs/cgroup/child`.
        {
            let dir = tempfile::tempdir().unwrap();
            let proc_root = dir.path().join("proc");
            let cgroup_root = dir.path().join("sys/fs/cgroup");

            write_test_file(
                &proc_root.join("self/status"),
                "VmRSS:\t 2048 kB\nRssAnon:\t 1536 kB\nRssFile:\t 512 kB\n",
            );
            write_test_file(&proc_root.join("self/cgroup"), "0::/pod/child\n");
            let mountinfo = concat!(
                "29 22 0:26 /pod /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
                "30 29 0:26 /other /sys/fs/cgroup/child rw - cgroup2 cgroup2 rw\n",
            );
            write_test_file(&proc_root.join("self/mountinfo"), mountinfo);
            write_test_file(&cgroup_root.join("child/memory.current"), "9000000000\n");
            write_test_file(&cgroup_root.join("child/memory.max"), "16000000000\n");

            assert_eq!(
                resolve_cgroup_v2_dir(&cgroup_root, Some("0::/pod/child\n"), Some(mountinfo)),
                None
            );
            let sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
                .expect("proc status should still yield RSS sample");
            assert_eq!(sample.rss_bytes, 2048 * 1024);
            assert!(!sample.cgroup_current_known);
            assert_eq!(sample.cgroup_current_bytes, 0);
            assert_eq!(sample.cgroup_limit_bytes, 0);
            assert_eq!(sample.cgroup_headroom_bytes(), 0);
        }

        // Case 2: Intermediate ancestor nested mount covering `/sys/fs/cgroup/pod/sub`.
        {
            let dir = tempfile::tempdir().unwrap();
            let proc_root = dir.path().join("proc");
            let cgroup_root = dir.path().join("sys/fs/cgroup");

            write_test_file(
                &proc_root.join("self/status"),
                "VmRSS:\t 2048 kB\nRssAnon:\t 1536 kB\nRssFile:\t 512 kB\n",
            );
            write_test_file(&proc_root.join("self/cgroup"), "0::/pod/sub/child\n");
            let mountinfo = concat!(
                "29 22 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
                "30 29 0:26 /other /sys/fs/cgroup/pod/sub rw - cgroup2 cgroup2 rw\n",
            );
            write_test_file(&proc_root.join("self/mountinfo"), mountinfo);
            write_test_file(
                &cgroup_root.join("pod/sub/child/memory.current"),
                "9000000000\n",
            );
            write_test_file(
                &cgroup_root.join("pod/sub/child/memory.max"),
                "16000000000\n",
            );

            assert_eq!(
                resolve_cgroup_v2_dir(&cgroup_root, Some("0::/pod/sub/child\n"), Some(mountinfo)),
                None
            );
            let sample = sample_os_process_memory_from(&proc_root, &cgroup_root).unwrap();
            assert!(!sample.cgroup_current_known);
            assert_eq!(sample.cgroup_limit_bytes, 0);
            assert_eq!(sample.cgroup_headroom_bytes(), 0);
        }

        // Case 3a: Topmost `tmpfs` over-mount atop `/sys/fs/cgroup`.
        {
            let dir = tempfile::tempdir().unwrap();
            let proc_root = dir.path().join("proc");
            let cgroup_root = dir.path().join("sys/fs/cgroup");

            write_test_file(&proc_root.join("self/status"), "VmRSS:\t 2048 kB\n");
            write_test_file(&proc_root.join("self/cgroup"), "0::/pod/child\n");
            let mountinfo = concat!(
                "29 22 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
                "30 29 0:99 / /sys/fs/cgroup rw - tmpfs tmpfs rw\n",
            );
            write_test_file(&proc_root.join("self/mountinfo"), mountinfo);
            write_test_file(&cgroup_root.join("pod/child/memory.current"), "1000\n");
            write_test_file(&cgroup_root.join("pod/child/memory.max"), "4000\n");

            assert_eq!(
                resolve_cgroup_v2_dir(&cgroup_root, Some("0::/pod/child\n"), Some(mountinfo)),
                None
            );
            let sample = sample_os_process_memory_from(&proc_root, &cgroup_root).unwrap();
            assert!(!sample.cgroup_current_known);
            assert_eq!(sample.cgroup_headroom_bytes(), 0);
        }

        // Case 3b: Bind-mounted decoy file covering `memory.current`.
        {
            let dir = tempfile::tempdir().unwrap();
            let proc_root = dir.path().join("proc");
            let cgroup_root = dir.path().join("sys/fs/cgroup");

            write_test_file(&proc_root.join("self/status"), "VmRSS:\t 2048 kB\n");
            write_test_file(&proc_root.join("self/cgroup"), "0::/pod/child\n");
            let mountinfo = concat!(
                "29 22 0:26 /pod /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
                "30 29 0:26 /other/memory.current /sys/fs/cgroup/child/memory.current rw - cgroup2 cgroup2 rw\n",
            );
            write_test_file(&proc_root.join("self/mountinfo"), mountinfo);
            write_test_file(&cgroup_root.join("child/memory.current"), "1000\n");
            write_test_file(&cgroup_root.join("child/memory.max"), "4000\n");

            assert_eq!(
                resolve_cgroup_v2_dir(&cgroup_root, Some("0::/pod/child\n"), Some(mountinfo)),
                None
            );
            let sample = sample_os_process_memory_from(&proc_root, &cgroup_root).unwrap();
            assert!(!sample.cgroup_current_known);
            assert_eq!(sample.cgroup_headroom_bytes(), 0);
        }

        // Case 4: Cgroup v1 nested memory mount covering `/sys/fs/cgroup/memory/child`.
        {
            let dir = tempfile::tempdir().unwrap();
            let proc_root = dir.path().join("proc");
            let cgroup_root = dir.path().join("sys/fs/cgroup");

            write_test_file(&proc_root.join("self/status"), "VmRSS:\t 2048 kB\n");
            write_test_file(&proc_root.join("self/cgroup"), "5:memory:/pod/child\n");
            let mountinfo = concat!(
                "31 24 0:27 /pod /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n",
                "32 31 0:27 /other /sys/fs/cgroup/memory/child rw - cgroup cgroup rw,memory\n",
            );
            write_test_file(&proc_root.join("self/mountinfo"), mountinfo);
            write_test_file(
                &cgroup_root.join("memory/child/memory.usage_in_bytes"),
                "9000000000\n",
            );
            write_test_file(
                &cgroup_root.join("memory/child/memory.limit_in_bytes"),
                "16000000000\n",
            );

            assert_eq!(
                resolve_cgroup_v1_memory_dir(
                    &cgroup_root,
                    Some("5:memory:/pod/child\n"),
                    Some(mountinfo),
                ),
                None
            );
            let sample = sample_os_process_memory_from(&proc_root, &cgroup_root).unwrap();
            assert!(!sample.cgroup_current_known);
            assert_eq!(sample.cgroup_limit_bytes, 0);
            assert_eq!(sample.cgroup_headroom_bytes(), 0);
        }
        // Case 5: Over-mounted ancestor `/sys/fs/cgroup` hiding v1 `/sys/fs/cgroup/memory`
        // fails closed, while ordinary v1 `tmpfs` parent layout succeeds.
        {
            let dir = tempfile::tempdir().unwrap();
            let proc_root = dir.path().join("proc");
            let cgroup_root = dir.path().join("sys/fs/cgroup");

            write_test_file(
                &proc_root.join("self/status"),
                "VmRSS:\t 2048 kB\nRssAnon:\t 1536 kB\nRssFile:\t 512 kB\n",
            );
            write_test_file(&proc_root.join("self/cgroup"), "5:memory:/pod/child\n");
            write_test_file(
                &cgroup_root.join("memory/child/memory.usage_in_bytes"),
                "4194304\n",
            );
            write_test_file(
                &cgroup_root.join("memory/child/memory.limit_in_bytes"),
                "8388608\n",
            );

            // Positive control: ordinary v1 `tmpfs` parent at `/sys/fs/cgroup` (mount 24)
            // hosting the `memory` controller mount at `/sys/fs/cgroup/memory` (mount 31, parent 24).
            let ordinary_v1 = concat!(
                "24 22 0:25 / /sys/fs/cgroup rw - tmpfs tmpfs rw\n",
                "31 24 0:27 /pod /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n",
            );
            write_test_file(&proc_root.join("self/mountinfo"), ordinary_v1);
            assert_eq!(
                resolve_cgroup_v1_memory_dir(
                    &cgroup_root,
                    Some("5:memory:/pod/child\n"),
                    Some(ordinary_v1),
                ),
                Some(cgroup_root.join("memory/child"))
            );
            let ok_sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
                .expect("ordinary v1 tmpfs parent layout should resolve");
            assert!(ok_sample.cgroup_current_known);
            assert_eq!(ok_sample.cgroup_current_bytes, 4_194_304);
            assert_eq!(ok_sample.cgroup_limit_bytes, 8_388_608);
            assert_eq!(ok_sample.cgroup_headroom_bytes(), 4_194_304);

            // Hostile over-mounted ancestor: mount 40 covers `/sys/fs/cgroup`, hiding mount 31.
            let overmounted_ancestor = concat!(
                "24 22 0:25 / /sys/fs/cgroup rw - tmpfs tmpfs rw\n",
                "31 24 0:27 /pod /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n",
                "40 24 0:99 / /sys/fs/cgroup rw - tmpfs tmpfs rw\n",
            );
            write_test_file(&proc_root.join("self/mountinfo"), overmounted_ancestor);
            assert_eq!(
                resolve_cgroup_v1_memory_dir(
                    &cgroup_root,
                    Some("5:memory:/pod/child\n"),
                    Some(overmounted_ancestor),
                ),
                None
            );
            let blocked_sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
                .expect("proc status remains readable");
            assert!(!blocked_sample.cgroup_current_known);
            assert_eq!(blocked_sample.cgroup_current_bytes, 0);
            assert_eq!(blocked_sample.cgroup_limit_bytes, 0);
            assert_eq!(blocked_sample.cgroup_headroom_bytes(), 0);
            // Reordered hostile over-mounted ancestor: mount 40 listed before 24 still stacks atop 24.
            let reordered_overmounted_ancestor = concat!(
                "40 24 0:99 / /sys/fs/cgroup rw - tmpfs tmpfs rw\n",
                "24 22 0:25 / /sys/fs/cgroup rw - tmpfs tmpfs rw\n",
                "31 24 0:27 /pod /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n",
            );
            write_test_file(
                &proc_root.join("self/mountinfo"),
                reordered_overmounted_ancestor,
            );
            assert_eq!(
                resolve_cgroup_v1_memory_dir(
                    &cgroup_root,
                    Some("5:memory:/pod/child\n"),
                    Some(reordered_overmounted_ancestor),
                ),
                None
            );
            let reordered_blocked = sample_os_process_memory_from(&proc_root, &cgroup_root)
                .expect("proc status remains readable");
            assert!(!reordered_blocked.cgroup_current_known);
            assert_eq!(reordered_blocked.cgroup_current_bytes, 0);
            assert_eq!(reordered_blocked.cgroup_limit_bytes, 0);
            assert_eq!(reordered_blocked.cgroup_headroom_bytes(), 0);
        }
    }

    #[test]
    fn mountinfo_rejects_invalid_ancestry_chains_incomplete_fields_and_reordered_overmounts() {
        let dir = tempfile::tempdir().unwrap();
        let proc_root = dir.path().join("proc");
        let cgroup_root = dir.path().join("sys/fs/cgroup");

        write_test_file(&proc_root.join("self/status"), "VmRSS:\t 2048 kB\n");
        write_test_file(&proc_root.join("self/cgroup"), "0::/pod/child\n");
        write_test_file(&cgroup_root.join("pod/child/memory.current"), "4194304\n");
        write_test_file(&cgroup_root.join("pod/child/memory.max"), "8388608\n");

        // Genuine self-parent `/` root terminates cleanly and resolves v2 cgroup.
        let valid_root_self_parent = concat!(
            "1 1 8:1 / / rw,relatime - ext4 /dev/sda1 rw\n",
            "29 1 0:26 / /sys/fs/cgroup rw,nosuid - cgroup2 cgroup2 rw\n",
        );
        write_test_file(&proc_root.join("self/mountinfo"), valid_root_self_parent);
        let ok_sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
            .expect("self-parent root '/' should resolve");
        assert!(ok_sample.cgroup_current_known);
        assert_eq!(ok_sample.cgroup_headroom_bytes(), 4_194_304);

        // R9-L1 + R9-L2 + R9-L3 negative cases: all must fail closed.
        let invalid_cases = [
            // R9-L1: non-root self-parent cycle
            "29 29 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
            // R9-L1: reversed intermediate ancestry (`/sys/fs` parent of `/sys` parent of `/sys/fs/cgroup`)
            concat!(
                "20 19 0:20 / /sys/fs rw - tmpfs tmpfs rw\n",
                "21 20 0:21 / /sys rw - sysfs sysfs rw\n",
                "29 21 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
            ),
            // R9-L2 / R10-L1: missing 6th pre-separator field (`mount_options`) with all post fields present
            "29 22 0:26 / /sys/fs/cgroup - cgroup2 cgroup2 rw\n",
            // R9-L2: missing 6th pre-separator field (`mount_options`) and 3rd post field
            "29 22 0:26 / /sys/fs/cgroup - cgroup2 cgroup2\n",
            // R9-L2: missing 3rd post-separator field (`super_opts`)
            "29 22 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup2\n",
            // R9-L2: unexpected 4th post-separator field
            "29 22 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw extra\n",
            // R9-L2: malformed major:minor device pairs
            "29 22 abc:1 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
            "29 22 0 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
            "29 22 0:1:2 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
            // R9-L2: duplicate mount_id
            concat!(
                "29 22 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
                "29 1 0:20 / /tmp rw - tmpfs tmpfs rw\n",
            ),
            // R9-L3: reordered `tmpfs` stacked atop `cgroup2` at `/sys/fs/cgroup`
            concat!(
                "30 29 0:99 / /sys/fs/cgroup rw - tmpfs tmpfs rw\n",
                "29 22 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
            ),
        ];

        for bad_mountinfo in invalid_cases {
            write_test_file(&proc_root.join("self/mountinfo"), bad_mountinfo);
            assert_eq!(
                resolve_cgroup_v2_dir(&cgroup_root, Some("0::/pod/child\n"), Some(bad_mountinfo)),
                None,
                "expected invalid/obscured mountinfo to fail closed:\n{bad_mountinfo}"
            );
            let sample = sample_os_process_memory_from(&proc_root, &cgroup_root)
                .expect("proc status remains readable");
            assert!(!sample.cgroup_current_known);
            assert_eq!(sample.cgroup_current_bytes, 0);
            assert_eq!(sample.cgroup_limit_bytes, 0);
            assert_eq!(sample.cgroup_headroom_bytes(), 0);
        }
    }

    #[test]
    fn live_sample_os_process_memory_does_not_panic_on_host() {
        let sample = sample_os_process_memory();
        let _ = sample.cgroup_headroom_bytes();
        let _ = sample.unaccounted_rss_bytes(0);
    }
}
