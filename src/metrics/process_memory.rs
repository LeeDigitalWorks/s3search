use std::sync::Arc;

#[cfg(target_os = "linux")]
const MAX_PROC_OR_CGROUP_READ_BYTES: u64 = 65_536;
#[cfg(target_os = "linux")]
const PROC_STATUS_PATH: &str = "/proc/self/status";
#[cfg(target_os = "linux")]
const PROC_CGROUP_PATH: &str = "/proc/self/cgroup";
#[cfg(target_os = "linux")]
const CGROUP_V2_ROOT: &str = "/sys/fs/cgroup";
#[cfg(target_os = "linux")]
const CGROUP_V1_MEMORY_ROOT: &str = "/sys/fs/cgroup/memory";

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const CGROUP_V1_UNLIMITED_THRESHOLD: u64 = 1_u64 << 60;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcessMemorySample {
    pub rss_bytes: u64,
    pub rss_anon_bytes: u64,
    pub rss_file_bytes: u64,
    pub cgroup_current_bytes: u64,
    pub cgroup_limit_bytes: u64,
    pub cgroup_anon_bytes: u64,
    pub cgroup_file_bytes: u64,
    pub cgroup_inactive_file_bytes: u64,
}

impl ProcessMemorySample {
    /// Returns RSS bytes not accounted for by `pool_charged_bytes`, clamped to zero.
    pub fn unaccounted_rss_bytes(self, pool_charged_bytes: u64) -> u64 {
        self.rss_bytes.saturating_sub(pool_charged_bytes)
    }

    /// Returns remaining cgroup memory headroom in bytes, or zero when unlimited or over limit.
    pub fn cgroup_headroom_bytes(self) -> u64 {
        if self.cgroup_limit_bytes > 0 {
            self.cgroup_limit_bytes
                .saturating_sub(self.cgroup_current_bytes)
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

/// Parses cgroup `memory.current` or v1 `memory.usage_in_bytes`, returning 0 on malformed input.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(super) fn parse_cgroup_memory_current(text: &str) -> u64 {
    text.trim().parse::<u64>().unwrap_or(0)
}

/// Parses `(anon, file, inactive_file)` from cgroup v2 `memory.stat` (with v1 `rss`/`cache` fallback).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(super) fn parse_cgroup_memory_stat(text: &str) -> (u64, u64, u64) {
    let mut anon = None;
    let mut file = None;
    let mut inactive_file = 0_u64;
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
            "file" => file = Some(val),
            "inactive_file" => inactive_file = val,
            "rss" => v1_rss = Some(val),
            "cache" => v1_cache = Some(val),
            _ => {}
        }
    }
    (
        anon.or(v1_rss).unwrap_or(0),
        file.or(v1_cache).unwrap_or(0),
        inactive_file,
    )
}

#[cfg(target_os = "linux")]
fn read_bounded_utf8(path: &std::path::Path) -> Option<String> {
    use std::io::Read;

    let file = std::fs::File::open(path).ok()?;
    let mut text = String::new();
    file.take(MAX_PROC_OR_CGROUP_READ_BYTES)
        .read_to_string(&mut text)
        .ok()?;
    Some(text)
}

#[cfg(target_os = "linux")]
fn cgroup_v2_dir() -> Option<std::path::PathBuf> {
    let direct = std::path::Path::new(CGROUP_V2_ROOT);
    if direct.join("memory.current").exists() {
        return Some(direct.to_path_buf());
    }
    let proc_cgroup = read_bounded_utf8(std::path::Path::new(PROC_CGROUP_PATH))?;
    for line in proc_cgroup.lines() {
        let Some(rel) = line.strip_prefix("0::") else {
            continue;
        };
        let trimmed = rel.trim().trim_start_matches('/');
        if trimmed.is_empty() {
            continue;
        }
        let path = std::path::Path::new(trimmed);
        if path
            .components()
            .any(|component| !matches!(component, std::path::Component::Normal(_)))
        {
            continue;
        }
        let candidate = direct.join(path);
        if candidate.join("memory.current").exists() {
            return Some(candidate);
        }
    }
    None
}

#[cfg(target_os = "linux")]
pub fn sample_os_process_memory() -> ProcessMemorySample {
    let (rss_bytes, rss_anon_bytes, rss_file_bytes) =
        read_bounded_utf8(std::path::Path::new(PROC_STATUS_PATH))
            .map(|text| parse_proc_status(&text))
            .unwrap_or((0, 0, 0));

    let (
        cgroup_current_bytes,
        cgroup_limit_bytes,
        cgroup_anon_bytes,
        cgroup_file_bytes,
        cgroup_inactive_file_bytes,
    ) = if let Some(v2_dir) = cgroup_v2_dir() {
        let current = read_bounded_utf8(&v2_dir.join("memory.current"))
            .map(|text| parse_cgroup_memory_current(&text))
            .unwrap_or(0);
        let limit = read_bounded_utf8(&v2_dir.join("memory.max"))
            .map(|text| parse_cgroup_memory_max(&text))
            .unwrap_or(0);
        let (anon, file, inactive_file) = read_bounded_utf8(&v2_dir.join("memory.stat"))
            .map(|text| parse_cgroup_memory_stat(&text))
            .unwrap_or((0, 0, 0));
        (current, limit, anon, file, inactive_file)
    } else {
        let v1_dir = std::path::Path::new(CGROUP_V1_MEMORY_ROOT);
        let current = read_bounded_utf8(&v1_dir.join("memory.usage_in_bytes"))
            .map(|text| parse_cgroup_memory_current(&text))
            .unwrap_or(0);
        let limit = read_bounded_utf8(&v1_dir.join("memory.limit_in_bytes"))
            .map(|text| parse_cgroup_memory_max(&text))
            .unwrap_or(0);
        let (anon, file, inactive_file) = read_bounded_utf8(&v1_dir.join("memory.stat"))
            .map(|text| parse_cgroup_memory_stat(&text))
            .unwrap_or((0, 0, 0));
        (current, limit, anon, file, inactive_file)
    };

    ProcessMemorySample {
        rss_bytes,
        rss_anon_bytes,
        rss_file_bytes,
        cgroup_current_bytes,
        cgroup_limit_bytes,
        cgroup_anon_bytes,
        cgroup_file_bytes,
        cgroup_inactive_file_bytes,
    }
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

        let current = parse_cgroup_memory_current("2147483648\n");
        let limit = parse_cgroup_memory_max("4294967296\n");
        let stat = "\
anon 1610612736
file 536870912
kernel 1048576
inactive_file 268435456
active_file 268435456
";
        let (cg_anon, cg_file, cg_inactive_file) = parse_cgroup_memory_stat(stat);
        assert_eq!(current, 2_147_483_648);
        assert_eq!(limit, 4_294_967_296);
        assert_eq!(cg_anon, 1_610_612_736);
        assert_eq!(cg_file, 536_870_912);
        assert_eq!(cg_inactive_file, 268_435_456);

        let sample = ProcessMemorySample {
            rss_bytes: rss,
            rss_anon_bytes: anon,
            rss_file_bytes: file,
            cgroup_current_bytes: current,
            cgroup_limit_bytes: limit,
            cgroup_anon_bytes: cg_anon,
            cgroup_file_bytes: cg_file,
            cgroup_inactive_file_bytes: cg_inactive_file,
        };
        assert_eq!(sample.cgroup_headroom_bytes(), 2_147_483_648);
        assert_eq!(sample.unaccounted_rss_bytes(500_000_000), rss - 500_000_000);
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

        assert_eq!(parse_cgroup_memory_current(""), 0);
        assert_eq!(parse_cgroup_memory_current("abc\n"), 0);
        assert_eq!(parse_cgroup_memory_current("-1\n"), 0);
        assert_eq!(
            parse_cgroup_memory_current("99999999999999999999999999\n"),
            0
        );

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
    fn over_limit_and_unlimited_headroom_and_unaccounted_rss_clamp_to_zero() {
        let over_limit = ProcessMemorySample {
            rss_bytes: 1_000,
            cgroup_current_bytes: 5_000,
            cgroup_limit_bytes: 4_000,
            ..Default::default()
        };
        assert_eq!(over_limit.cgroup_headroom_bytes(), 0);
        assert_eq!(over_limit.unaccounted_rss_bytes(1_500), 0);

        let unlimited = ProcessMemorySample {
            cgroup_current_bytes: 5_000,
            cgroup_limit_bytes: 0,
            ..Default::default()
        };
        assert_eq!(unlimited.cgroup_headroom_bytes(), 0);
    }

    #[test]
    fn live_sample_os_process_memory_does_not_panic_on_host() {
        let sample = sample_os_process_memory();
        let _ = sample.cgroup_headroom_bytes();
        let _ = sample.unaccounted_rss_bytes(0);
    }
}
