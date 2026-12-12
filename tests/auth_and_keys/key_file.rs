use s3search::{Error, key_config::KeyProfile};
use std::{
    fs,
    os::unix::fs::{PermissionsExt, symlink},
};

#[test]
fn key_file_requires_private_regular_descriptor_and_bounded_bytes() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("keys.json");
    let limit = s3search::config::MAX_PRIVATE_PROFILE_BYTES;
    for (name, mode, size, allowed) in [
        ("private_empty", 0o600, 0, true),
        ("private_at_limit", 0o600, limit, true),
        ("private_over_limit", 0o600, limit + 1, false),
        ("world_readable", 0o644, 3, false),
        ("group_readable", 0o640, 3, false),
        ("owner_executable", 0o700, 3, false),
    ] {
        fs::write(&path, vec![b'x'; size]).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(mode)).unwrap();
        match KeyProfile::read_file(&path) {
            Ok(bytes) => {
                assert!(allowed, "{name}: unexpectedly accepted");
                assert_eq!(bytes.len(), size, "{name}: size");
            }
            Err(Error::Invalid(message)) => {
                assert!(!allowed, "{name}: unexpectedly rejected");
                assert!(
                    !message.contains(&path.to_string_lossy().to_string()),
                    "{name}: path disclosure"
                );
            }
            Err(error) => panic!("{name}: unexpected category {error}"),
        }
    }
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    let link = directory.path().join("link");
    symlink(&path, &link).unwrap();
    for (name, input) in [
        ("symlink", link),
        ("directory", directory.path().to_path_buf()),
        ("missing", directory.path().join("missing")),
    ] {
        assert!(
            matches!(KeyProfile::read_file(&input), Err(Error::Invalid(_))),
            "{name}: must reject"
        );
    }
}
