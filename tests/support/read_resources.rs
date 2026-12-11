#![cfg(target_os = "linux")]
#![allow(dead_code)] // Reusable support is attached only to selected profile harnesses.

use serde_json::{Value, json};
use std::{
    ffi::OsString,
    fs, io,
    os::unix::ffi::{OsStrExt, OsStringExt},
    path::{Path, PathBuf},
};

/// One coherent-enough set of process counters for a serial profiling boundary.
/// CPU includes every process thread; it is not attributable to an individual request.
#[derive(Clone, Copy, Debug)]
pub struct ProcessResources {
    pub monotonic_ns: u64,
    pub cpu_ns: u64,
    pub rss_bytes: u64,
    pub hwm_bytes: u64,
    pub cgroup: CgroupResources,
}

impl ProcessResources {
    /// Sample process clocks and memory. Process-data failures remain hard errors;
    /// unsupported or missing cgroup-v2 data is represented by `None` fields.
    pub fn sample() -> Result<Self, io::Error> {
        let monotonic_ns = clock_ns(libc::CLOCK_MONOTONIC)?;
        let cpu_ns = clock_ns(libc::CLOCK_PROCESS_CPUTIME_ID)?;
        let status = fs::read_to_string("/proc/self/status")?;
        let rss_bytes = status_bytes(&status, "VmRSS:")?;
        let hwm_bytes = status_bytes(&status, "VmHWM:")?;
        Ok(Self {
            monotonic_ns,
            cpu_ns,
            rss_bytes,
            hwm_bytes,
            cgroup: CgroupResources::sample(),
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CgroupStatus {
    Available,
    Partial,
    Unavailable,
}

impl CgroupStatus {
    fn as_str(self) -> &'static str {
        match self {
            Self::Available => "available",
            Self::Partial => "partial",
            Self::Unavailable => "unavailable",
        }
    }
}

/// The local cgroup-v2 bandwidth constraint. `quota_us: None` means literal
/// `max` (unlimited); an absent `CpuMax` means that cpu.max was unavailable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CpuMax {
    pub quota_us: Option<u64>,
    pub period_us: u64,
}

/// Cumulative cgroup counters and hierarchical memory observations. `None` never
/// means zero; it means that the file/value was unavailable or unsupported.
#[derive(Clone, Copy, Debug)]
pub struct CgroupResources {
    pub status: CgroupStatus,
    pub cpu_usage_ns: Option<u64>,
    pub cpu_max: Option<CpuMax>,
    pub cpu_nr_periods: Option<u64>,
    pub cpu_throttled_events: Option<u64>,
    pub cpu_throttled_ns: Option<u64>,
    pub memory_current_bytes: Option<u64>,
    pub memory_peak_bytes: Option<u64>,
}

impl Default for CgroupResources {
    fn default() -> Self {
        Self {
            status: CgroupStatus::Unavailable,
            cpu_usage_ns: None,
            cpu_max: None,
            cpu_nr_periods: None,
            cpu_throttled_events: None,
            cpu_throttled_ns: None,
            memory_current_bytes: None,
            memory_peak_bytes: None,
        }
    }
}

impl CgroupResources {
    fn sample() -> Self {
        let mut sampled = Self::default();
        let Some(directory) = cgroup2_directory() else {
            return sampled;
        };

        let stat = fs::read_to_string(directory.join("cpu.stat"))
            .map(|contents| parse_cpu_stat(&contents))
            .unwrap_or_default();
        sampled.cpu_usage_ns = stat.usage_ns;
        sampled.cpu_nr_periods = stat.nr_periods;
        sampled.cpu_throttled_events = stat.nr_throttled;
        sampled.cpu_throttled_ns = stat.throttled_ns;
        sampled.cpu_max = read_cpu_max(&directory.join("cpu.max"));
        sampled.memory_current_bytes = read_integer(&directory.join("memory.current"));
        sampled.memory_peak_bytes = read_integer(&directory.join("memory.peak"));

        const FIELD_COUNT: usize = 7;
        let available = [
            sampled.cpu_usage_ns.is_some(),
            sampled.cpu_max.is_some(),
            sampled.cpu_nr_periods.is_some(),
            sampled.cpu_throttled_events.is_some(),
            sampled.cpu_throttled_ns.is_some(),
            sampled.memory_current_bytes.is_some(),
            sampled.memory_peak_bytes.is_some(),
        ]
        .into_iter()
        .filter(|available| *available)
        .count();
        sampled.status = match available {
            0 => CgroupStatus::Unavailable,
            FIELD_COUNT => CgroupStatus::Available,
            _ => CgroupStatus::Partial,
        };
        sampled
    }
}

/// A pair of serial samples. The harness can embed `render()` under its cold,
/// warm, or busy label without adding request/object names to this support module.
#[derive(Clone, Copy, Debug)]
pub struct ResourceWindow {
    pub start: ProcessResources,
    pub end: ProcessResources,
}

impl ResourceWindow {
    pub fn new(start: ProcessResources, end: ProcessResources) -> Self {
        Self { start, end }
    }

    pub fn render(&self) -> Value {
        let start = &self.start;
        let end = &self.end;
        json!({
            "scope": {
                "monotonic_ns": "CLOCK_MONOTONIC boundary timestamps and elapsed window time",
                "process_cpu_ns": "CLOCK_PROCESS_CPUTIME_ID for the whole process and all threads, including concurrent Tokio runtime work",
                "process_rss_bytes": "current VmRSS for the whole process, including shared runtime state",
                "process_hwm_bytes": "VmHWM process-lifetime resident high-water mark; sampling never resets it",
                "cgroup": "cgroup-v2 counters include this cgroup, descendants, and concurrent workloads, not just this window's requests",
                "cpu_max": "quota_us per period_us is the local bandwidth cap; null quota_us inside a non-null cpu_max means unlimited. nr_periods/nr_throttled/throttled_ns deltas are cumulative quota-enforcement observations and may be caused by any cgroup member",
                "cgroup_memory": "memory.current is hierarchical current usage; memory.peak is the kernel-retained hierarchical peak. Sampling reads but never resets shared cgroup state",
                "request_allocation": "not derivable in a mixed Tokio process: allocator retention, runtime activity, shared caches, and concurrent requests are included"
            },
            "process": {
                "monotonic_ns": counters(Some(start.monotonic_ns), Some(end.monotonic_ns)),
                "cpu_ns": counters(Some(start.cpu_ns), Some(end.cpu_ns)),
                "rss_bytes": points(Some(start.rss_bytes), Some(end.rss_bytes)),
                "hwm_bytes": points(Some(start.hwm_bytes), Some(end.hwm_bytes))
            },
            "cgroup_v2": {
                "status": {
                    "start": start.cgroup.status.as_str(),
                    "end": end.cgroup.status.as_str()
                },
                "cpu_usage_ns": counters(start.cgroup.cpu_usage_ns, end.cgroup.cpu_usage_ns),
                "cpu_max": {
                    "start": render_cpu_max(start.cgroup.cpu_max),
                    "end": render_cpu_max(end.cgroup.cpu_max)
                },
                "nr_periods": counters(start.cgroup.cpu_nr_periods, end.cgroup.cpu_nr_periods),
                "nr_throttled": counters(start.cgroup.cpu_throttled_events, end.cgroup.cpu_throttled_events),
                "throttled_ns": counters(start.cgroup.cpu_throttled_ns, end.cgroup.cpu_throttled_ns),
                "memory_current_bytes": points(start.cgroup.memory_current_bytes, end.cgroup.memory_current_bytes),
                "memory_peak_bytes": points(start.cgroup.memory_peak_bytes, end.cgroup.memory_peak_bytes)
            }
        })
    }
}

fn counters(start: Option<u64>, end: Option<u64>) -> Value {
    let delta = start
        .zip(end)
        .and_then(|(start, end)| end.checked_sub(start));
    json!({"start": start, "end": end, "delta": delta})
}

fn points(start: Option<u64>, end: Option<u64>) -> Value {
    json!({"start": start, "end": end})
}

fn render_cpu_max(value: Option<CpuMax>) -> Value {
    match value {
        Some(value) => json!({
            "quota_us": value.quota_us,
            "period_us": value.period_us,
            "unlimited": value.quota_us.is_none()
        }),
        None => Value::Null,
    }
}

fn clock_ns(id: libc::clockid_t) -> io::Result<u64> {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `time` is a valid writable timespec and remains alive for the call.
    if unsafe { libc::clock_gettime(id, &mut time) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let seconds =
        u64::try_from(time.tv_sec).map_err(|_| invalid_process_data("negative clock seconds"))?;
    let nanos = u64::try_from(time.tv_nsec)
        .ok()
        .filter(|nanos| *nanos < 1_000_000_000)
        .ok_or_else(|| invalid_process_data("invalid clock nanoseconds"))?;
    seconds
        .checked_mul(1_000_000_000)
        .and_then(|seconds| seconds.checked_add(nanos))
        .ok_or_else(|| invalid_process_data("clock nanoseconds overflow"))
}

fn status_bytes(status: &str, field: &str) -> io::Result<u64> {
    let Some(line) = status.lines().find_map(|line| line.strip_prefix(field)) else {
        return Err(invalid_process_data("missing process memory field"));
    };
    let mut parts = line.split_whitespace();
    let value = parts
        .next()
        .and_then(|value| value.parse::<u64>().ok())
        .ok_or_else(|| invalid_process_data("invalid process memory value"))?;
    let multiplier = match parts.next() {
        Some("B") => 1,
        Some("kB") => 1024,
        Some("MB") => 1024 * 1024,
        Some("GB") => 1024 * 1024 * 1024,
        _ => return Err(invalid_process_data("unsupported process memory unit")),
    };
    if parts.next().is_some() {
        return Err(invalid_process_data("malformed process memory field"));
    }
    value
        .checked_mul(multiplier)
        .ok_or_else(|| invalid_process_data("process memory bytes overflow"))
}

fn invalid_process_data(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[derive(Default)]
struct CpuStat {
    usage_ns: Option<u64>,
    nr_periods: Option<u64>,
    nr_throttled: Option<u64>,
    throttled_ns: Option<u64>,
}

fn parse_cpu_stat(contents: &str) -> CpuStat {
    let mut stat = CpuStat::default();
    for line in contents.lines() {
        let mut parts = line.split_whitespace();
        let (Some(key), Some(raw), None) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        let value = raw.parse::<u64>().ok();
        match key {
            "usage_usec" => {
                stat.usage_ns = value.and_then(|value| value.checked_mul(1_000));
            }
            "nr_periods" => stat.nr_periods = value,
            "nr_throttled" => stat.nr_throttled = value,
            "throttled_usec" => {
                stat.throttled_ns = value.and_then(|value| value.checked_mul(1_000));
            }
            _ => {}
        }
    }
    stat
}

fn read_cpu_max(path: &Path) -> Option<CpuMax> {
    let contents = fs::read_to_string(path).ok()?;
    let mut parts = contents.split_whitespace();
    let quota = parts.next()?;
    let period = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let period_us = period.parse::<u64>().ok().filter(|value| *value != 0)?;
    let quota_us = if quota == "max" {
        None
    } else {
        Some(quota.parse::<u64>().ok().filter(|value| *value != 0)?)
    };
    Some(CpuMax {
        quota_us,
        period_us,
    })
}

fn read_integer(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// Locate only the process's own cgroup. No parent/default cgroup fallback exists.
fn cgroup2_directory() -> Option<PathBuf> {
    let membership = fs::read_to_string("/proc/self/cgroup").ok()?;
    let path = unified_membership(&membership)?;
    let mountinfo = fs::read_to_string("/proc/self/mountinfo").ok()?;
    map_cgroup2_mount(&mountinfo, &path)
}

fn unified_membership(contents: &str) -> Option<PathBuf> {
    let mut membership = None;
    for line in contents.lines() {
        let mut fields = line.splitn(3, ':');
        let (Some(id), Some(controllers), Some(path)) =
            (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        if id != "0" || !controllers.is_empty() {
            continue;
        }
        if membership.is_some() {
            return None;
        }
        let path = decode_path(path)?;
        if !valid_absolute_path(&path) {
            return None;
        }
        membership = Some(path);
    }
    membership
}

/// Apply `member = mount_root + relative_path` in the current mount and cgroup
/// namespaces. The most specific matching root wins; ambiguous mappings do not.
fn map_cgroup2_mount(mountinfo: &str, member: &Path) -> Option<PathBuf> {
    let mut selected: Option<(usize, PathBuf)> = None;
    for line in mountinfo.lines() {
        let mut fields = line.split_whitespace();
        let separator = fields.position(|field| field == "-")?;
        if separator < 6 || line.split_whitespace().nth(separator + 1)? != "cgroup2" {
            continue;
        }
        let mut fields = line.split_whitespace();
        let root = decode_path(fields.nth(3)?)?;
        let mountpoint = decode_path(fields.next()?)?;
        if !valid_absolute_path(&root) || !valid_absolute_path(&mountpoint) {
            return None;
        }
        let Ok(relative) = member.strip_prefix(&root) else {
            continue;
        };
        let location = mountpoint.join(relative);
        let depth = root.components().count();
        match &selected {
            Some((selected_depth, selected_location)) if depth == *selected_depth => {
                if selected_location != &location {
                    return None;
                }
            }
            Some((selected_depth, _)) if depth < *selected_depth => {}
            _ => selected = Some((depth, location)),
        }
    }
    selected.map(|(_, location)| location)
}

/// procfs escapes whitespace and backslashes as exactly three octal digits.
/// Reject unknown escapes, NUL, dot components, and parent traversal.
fn decode_path(raw: &str) -> Option<PathBuf> {
    let raw = raw.as_bytes();
    let mut decoded = Vec::with_capacity(raw.len());
    let mut index = 0;
    while index < raw.len() {
        if raw[index] != b'\\' {
            decoded.push(raw[index]);
            index += 1;
            continue;
        }
        if index + 3 >= raw.len() {
            return None;
        }
        let first = raw[index + 1];
        let second = raw[index + 2];
        let third = raw[index + 3];
        if !(b'0'..=b'3').contains(&first)
            || !(b'0'..=b'7').contains(&second)
            || !(b'0'..=b'7').contains(&third)
        {
            return None;
        }
        let byte = (first - b'0') * 64 + (second - b'0') * 8 + third - b'0';
        if byte == 0 {
            return None;
        }
        decoded.push(byte);
        index += 4;
    }
    Some(PathBuf::from(OsString::from_vec(decoded)))
}

fn valid_absolute_path(path: &Path) -> bool {
    let bytes = path.as_os_str().as_bytes();
    if bytes.first() != Some(&b'/') || bytes.contains(&0) {
        return false;
    }
    bytes == b"/"
        || bytes[1..]
            .split(|byte| *byte == b'/')
            .all(|component| !component.is_empty() && component != b"." && component != b"..")
}
