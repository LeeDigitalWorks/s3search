# Security Policy

## Reporting a Vulnerability

Report security issues privately rather than opening a public issue:

- Contact: Report privately via **GitHub Security Advisories** ("Report a vulnerability" in the repository's **Security** tab), or contact the repository maintainers directly via a private channel listed in the repository settings.
- Include: affected component, reproduction steps, impact assessment, and any suggested patch.

We aim to acknowledge reports within 2 business days and coordinate a fix before public disclosure.

## Supported Versions

Security fixes target the `1.0.x` release line and active `main` development branch.

## Security Boundaries

- **Safe Rust in core libraries:** All `9` libraries under [`crates/`](crates/) enforce `#![forbid(unsafe_code)]`.
- **Encryption at rest:** Per-tenant AES-256-GCM envelopes ([`src/crypto.rs`](src/crypto.rs)) with HKDF keys and scoped AAD, plus optional AWS KMS key wrapping (`--features kms`, [`src/kms.rs`](src/kms.rs)).
- **Request authentication:** Constant-time SigV4 (`s3search-api`) and Bearer token (`s3search-native-api`) verification.
- **Conditional write requirement:** Storage backends must enforce `If-None-Match: *` (`PutMode::Create`). Unconditional stores are rejected at startup.
