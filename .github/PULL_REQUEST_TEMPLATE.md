## Summary

Describe the change, motivation, and relevant context.

Fixes #

## Type of Change

- [ ] Bug fix
- [ ] New feature
- [ ] Performance / storage format change
- [ ] Documentation / tooling / CI

## Checklist

- [ ] **DCO Sign-off:** All commits are signed off (`git commit -s`) under the Developer Certificate of Origin.
- [ ] **Safe Rust:** `#![forbid(unsafe_code)]` remains intact across all `crates/s3v-*` libraries.
- [ ] **Tests & Checks:** Ran `cargo fmt --all -- --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`, and `cargo test --locked --workspace` locally (or documented any environment-specific skips).
- [ ] **Docs & Compatibility:** Updated `docs/` and verified [`COMPATIBILITY.md`](COMPATIBILITY.md) impact if flags, APIs, config, or persisted formats changed.
- [ ] **Security:** Confirmed no secrets, credentials, or internal environment details are included, and conditional-CAS / AAD / key-isolation invariants are preserved.
