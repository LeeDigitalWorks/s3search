use std::sync::Arc;

#[cfg(any(target_os = "linux", test))]
const MAX_PROC_OR_CGROUP_READ_BYTES: u64 = 65_536;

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
    pub cgroup_file_bytes: u64,
    pub cgroup_inactive_file_bytes: u64,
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

#[cfg(any(target_os = "linux", test))]
fn read_bounded_utf8(path: &std::path::Path) -> Option<String> {
    use std::io::Read;

    let file = std::fs::File::open(path).ok()?;
    let mut text = String::new();
    file.take(MAX_PROC_OR_CGROUP_READ_BYTES)
        .read_to_string(&mut text)
        .ok()?;
    Some(text)
}

#[cfg(any(target_os = "linux", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CgroupRelPath<'a> {
    Root,
    Nested(&'a std::path::Path),
}

/// Validates a `/proc/self/cgroup` path relative to its cgroup hierarchy root,
/// rejecting traversal (`..`, `.`) and non-rooted or malformed paths.
#[cfg(any(target_os = "linux", test))]
fn parse_cgroup_rel_path(raw: &str) -> Option<CgroupRelPath<'_>> {
    let trimmed = raw.trim();
    if trimmed == "/" {
        return Some(CgroupRelPath::Root);
    }
    if trimmed.contains('\0') {
        return None;
    }
    let without_leading = trimmed.strip_prefix('/')?;
    if without_leading.is_empty() {
        return None;
    }
    let path = std::path::Path::new(without_leading);
    let mut has_component = false;
    for component in path.components() {
        match component {
            std::path::Component::Normal(_) => has_component = true,
            _ => return None,
        }
    }
    has_component.then_some(CgroupRelPath::Nested(path))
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
fn resolve_cgroup_dir_with<F, P>(
    base_root: &std::path::Path,
    proc_cgroup: Option<&str>,
    probe_files: &[&str],
    matches_entry: F,
    path_exists: P,
) -> Option<std::path::PathBuf>
where
    F: Fn(&str, &str) -> bool,
    P: Fn(&std::path::Path) -> std::io::Result<bool>,
{
    // Without a readable `/proc/self/cgroup`, process membership cannot be established;
    // fail closed rather than attributing root cgroup values.
    let text = proc_cgroup?;

    let has_probe_files = |dir: &std::path::Path| -> bool {
        probe_files
            .iter()
            .any(|file| matches!(path_exists(&dir.join(file)), Ok(true)))
    };

    for line in text.lines() {
        let mut parts = line.splitn(3, ':');
        let (Some(id), Some(controllers), Some(raw_rel)) =
            (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        if !matches_entry(id.trim(), controllers.trim()) {
            continue;
        }
        return match parse_cgroup_rel_path(raw_rel) {
            None => None,
            Some(CgroupRelPath::Root) => {
                has_probe_files(base_root).then(|| base_root.to_path_buf())
            }
            Some(CgroupRelPath::Nested(rel)) => {
                let candidate = base_root.join(rel);
                match path_exists(&candidate) {
                    Ok(true) => has_probe_files(&candidate).then_some(candidate),
                    Ok(false) => {
                        // Mount-namespaced container where `<base_root><rel>` is absent
                        // (`ErrorKind::NotFound`) and the container's cgroup is mounted
                        // directly at `<base_root>`.
                        has_probe_files(base_root).then(|| base_root.to_path_buf())
                    }
                    Err(_) => {
                        // PermissionDenied / I/O error probing `candidate`: fail closed and
                        // never fall back to ancestor `base_root`.
                        None
                    }
                }
            }
        };
    }
    None
}

#[cfg(any(target_os = "linux", test))]
fn resolve_cgroup_dir<F>(
    base_root: &std::path::Path,
    proc_cgroup: Option<&str>,
    probe_files: &[&str],
    matches_entry: F,
) -> Option<std::path::PathBuf>
where
    F: Fn(&str, &str) -> bool,
{
    resolve_cgroup_dir_with(
        base_root,
        proc_cgroup,
        probe_files,
        matches_entry,
        path_exists_via_metadata,
    )
}

#[cfg(any(target_os = "linux", test))]
fn resolve_cgroup_v2_dir(
    cgroup_root: &std::path::Path,
    proc_cgroup: Option<&str>,
) -> Option<std::path::PathBuf> {
    resolve_cgroup_dir(
        cgroup_root,
        proc_cgroup,
        &["memory.current", "memory.max"],
        |id, controllers| id == "0" && controllers.is_empty(),
    )
}

#[cfg(any(target_os = "linux", test))]
fn resolve_cgroup_v1_memory_dir(
    cgroup_root: &std::path::Path,
    proc_cgroup: Option<&str>,
) -> Option<std::path::PathBuf> {
    let v1_root = cgroup_root.join("memory");
    resolve_cgroup_dir(
        &v1_root,
        proc_cgroup,
        &["memory.usage_in_bytes", "memory.limit_in_bytes"],
        |id, controllers| id != "0" && controllers.split(',').any(|c| c == "memory"),
    )
}

#[cfg(any(target_os = "linux", test))]
fn read_cgroup_metrics(
    dir: &std::path::Path,
    current_file: &str,
    limit_file: &str,
) -> (u64, bool, u64, u64, u64, u64) {
    let parsed_current = read_bounded_utf8(&dir.join(current_file))
        .and_then(|text| parse_cgroup_memory_current(&text));
    let (cgroup_current_bytes, cgroup_current_known) = match parsed_current {
        Some(current) => (current, true),
        None => (0, false),
    };
    let cgroup_limit_bytes = read_bounded_utf8(&dir.join(limit_file))
        .map(|text| parse_cgroup_memory_max(&text))
        .unwrap_or(0);
    let (cgroup_anon_bytes, cgroup_file_bytes, cgroup_inactive_file_bytes) =
        read_bounded_utf8(&dir.join("memory.stat"))
            .map(|text| parse_cgroup_memory_stat(&text))
            .unwrap_or((0, 0, 0));
    (
        cgroup_current_bytes,
        cgroup_current_known,
        cgroup_limit_bytes,
        cgroup_anon_bytes,
        cgroup_file_bytes,
        cgroup_inactive_file_bytes,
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
    let v2_dir = resolve_cgroup_v2_dir(cgroup_root, proc_cgroup.as_deref());
    let v1_dir = if v2_dir.is_none() {
        resolve_cgroup_v1_memory_dir(cgroup_root, proc_cgroup.as_deref())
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

    let (
        cgroup_current_bytes,
        cgroup_current_known,
        cgroup_limit_bytes,
        cgroup_anon_bytes,
        cgroup_file_bytes,
        cgroup_inactive_file_bytes,
    ) = cgroup_metrics.unwrap_or((0, false, 0, 0, 0, 0));

    Some(ProcessMemorySample {
        rss_bytes,
        rss_anon_bytes,
        rss_file_bytes,
        cgroup_current_bytes,
        cgroup_current_known,
        cgroup_limit_bytes,
        cgroup_anon_bytes,
        cgroup_file_bytes,
        cgroup_inactive_file_bytes,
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
            cgroup_current_known: true,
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
        for proc_cgroup_line in ["0::/kubepods/pod1\n", "0::/\n"] {
            let dir = tempfile::tempdir().unwrap();
            let proc_root = dir.path().join("proc");
            let cgroup_root = dir.path().join("sys/fs/cgroup");

            write_test_file(&proc_root.join("self/cgroup"), proc_cgroup_line);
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
        assert_eq!(resolve_cgroup_v2_dir(&cgroup_root, None), None);
        assert_eq!(resolve_cgroup_v1_memory_dir(&cgroup_root, None), None);

        // With `proc_root/self/status` present but `self/cgroup` omitted, RSS is sampled
        // while cgroup fields stay unknown/zero instead of reading root cgroup values.
        write_test_file(
            &proc_root.join("self/status"),
            "VmRSS:\t 2048 kB\nRssAnon:\t 1536 kB\nRssFile:\t 512 kB\n",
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

        for err_kind in [
            std::io::ErrorKind::PermissionDenied,
            std::io::ErrorKind::Other,
        ] {
            let resolved = resolve_cgroup_dir_with(
                base_root,
                Some("0::/kubepods/pod1\n"),
                &["memory.current", "memory.max"],
                |id, controllers| id == "0" && controllers.is_empty(),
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
            base_root,
            Some("0::/kubepods/pod1\n"),
            &["memory.current", "memory.max"],
            |id, controllers| id == "0" && controllers.is_empty(),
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

        // Only `ErrorKind::NotFound` on `candidate` allows mount-namespaced fallback to `base_root`.
        let not_found_fallback = resolve_cgroup_dir_with(
            base_root,
            Some("0::/kubepods/pod1\n"),
            &["memory.current", "memory.max"],
            |id, controllers| id == "0" && controllers.is_empty(),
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
        assert_eq!(not_found_fallback, Some(base_root.to_path_buf()));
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
    fn live_sample_os_process_memory_does_not_panic_on_host() {
        let sample = sample_os_process_memory();
        let _ = sample.cgroup_headroom_bytes();
        let _ = sample.unaccounted_rss_bytes(0);
    }
}
