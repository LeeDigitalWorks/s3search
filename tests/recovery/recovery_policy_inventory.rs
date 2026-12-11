use s3search::{
    Error, policy::memory::MemoryPolicy, recovery::policy_inventory::RecoveryPolicyInventory,
};
#[tokio::test]
async fn complete_empty_policy_inventory_is_distinct_from_invalid_input() {
    let policy = MemoryPolicy::new();
    let empty = policy.inventory_policy("synthetic").await.unwrap();
    assert!(empty.policy_sha256.is_none());
    // SHA256 of literal canonical JSON [], independent of production helpers.
    let empty_hash = "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945";
    for (name, value) in [
        ("policy_audit", &empty.audit_sha256),
        ("tier_audit", &empty.tier_audit_sha256),
        ("tier_inventory", &empty.tier_inventory_sha256),
        ("policy_receipts", &empty.policy_receipts_sha256),
        ("tier_receipts", &empty.tier_receipts_sha256),
    ] {
        assert_eq!(value, empty_hash, "{name}");
    }
    for (name, tenant) in [
        ("empty", String::new()),
        ("whitespace", "bad tenant".into()),
        ("oversize", "a".repeat(129)),
    ] {
        assert!(
            matches!(
                policy.inventory_policy(&tenant).await,
                Err(Error::Invalid(_))
            ),
            "{name}"
        );
        assert_eq!(
            policy.inventory_policy("synthetic").await.unwrap(),
            empty,
            "{name} changes no authority"
        );
    }
}
