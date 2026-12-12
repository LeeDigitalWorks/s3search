use s3search::{
    Error,
    history::{
        HistoryClass, HistoryUsage, MAIN_HISTORY_BYTES, PRIVILEGED_HISTORY_BYTES, growth_bytes,
    },
};
#[test]
fn history_boundaries_replay_growth_and_reserved_maintenance() {
    let mut u = HistoryUsage::default();
    u.reserve(HistoryClass::Main, MAIN_HISTORY_BYTES).unwrap();
    let before = u.clone();
    assert!(matches!(
        u.reserve(HistoryClass::Main, 1),
        Err(Error::QuotaExceeded("retained metadata bytes"))
    ));
    assert_eq!(u, before);
    u.reserve(HistoryClass::Privileged, PRIVILEGED_HISTORY_BYTES)
        .unwrap();
    let full = u.clone();
    assert!(matches!(
        u.reserve(HistoryClass::Privileged, 1),
        Err(Error::QuotaExceeded(_))
    ));
    assert_eq!(u, full);
    u.reserve(HistoryClass::Main, 0).unwrap();
    for (name, old, value, expected) in [
        ("new", None, b"abc".as_slice(), 6),
        (
            "exact replay",
            Some(b"abc".as_slice()),
            b"abc".as_slice(),
            0,
        ),
        ("growth", Some(b"a".as_slice()), b"abc".as_slice(), 2),
        (
            "shrink retains charge",
            Some(b"abc".as_slice()),
            b"a".as_slice(),
            0,
        ),
    ] {
        assert_eq!(
            growth_bytes(b"key", old, value).unwrap(),
            expected,
            "{name}"
        );
    }
}
