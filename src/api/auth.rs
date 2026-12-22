//! Bounded local-service SigV4 authentication, independent of AWS IAM.
use crate::{model::IndexId, query};
use hmac::{Hmac, KeyInit, Mac};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque},
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};
use time::{Date, Month, Time};
use zeroize::Zeroizing;

pub const MAX_AUTH_CONFIG_BYTES: usize = crate::config::MAX_PRIVATE_PROFILE_BYTES;
pub const MAX_HEADERS: usize = 64;
pub const MAX_HEADER_BYTES: usize = 16 * 1024;
pub const MAX_BODY_BYTES: usize = 1024 * 1024;
pub const MAX_CLOCK_SKEW_SECONDS: u64 = 300;
pub const MAX_BEARER_NAMESPACE_PREFIXES: usize = 32;
pub const MAX_BEARER_NAMESPACES: usize = 64;
pub const MAX_BEARER_PREFIX_BYTES: usize = 64;
const MAX_DERIVED_KEYS: usize = 256;
type HmacSha256 = Hmac<Sha256>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum AuthError {
    #[error("invalid local authentication configuration")]
    InvalidConfiguration,
    #[error("malformed authentication request")]
    Malformed,
    #[error("authentication failed")]
    Unauthenticated,
    #[error("unsupported authentication flow")]
    Unsupported,
    #[error("authentication timestamp outside allowed window")]
    Expired,
    #[error("authentication input exceeds limit")]
    TooLarge,
}

// Secrets deliberately have no Debug or Serialize implementation.
pub struct LocalCredential {
    pub access_key: String,
    pub secret_key: String,
    pub tenant: String,
}
// Temporary STS-style credential requiring a matching signed x-amz-security-token header.
pub struct SessionCredential {
    pub access_key: String,
    pub secret_key: String,
    pub session_token: String,
    pub tenant: String,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BearerAction {
    #[serde(rename = "namespace:list")]
    NamespaceList,
    #[serde(rename = "namespace:read")]
    NamespaceRead,
    #[serde(rename = "namespace:create")]
    NamespaceCreate,
    #[serde(rename = "namespace:delete")]
    NamespaceDelete,
    #[serde(rename = "query")]
    Query,
    #[serde(rename = "fetch")]
    Fetch,
    #[serde(rename = "upsert")]
    Upsert,
    #[serde(rename = "delete")]
    Delete,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BearerRole {
    Read,
    Write,
    #[default]
    Admin,
}

impl BearerRole {
    pub const fn actions(self) -> &'static [BearerAction] {
        use BearerAction as A;
        match self {
            Self::Read => &[A::NamespaceList, A::NamespaceRead, A::Query, A::Fetch],
            Self::Write => &[
                A::NamespaceList,
                A::NamespaceRead,
                A::Query,
                A::Fetch,
                A::Upsert,
                A::Delete,
            ],
            Self::Admin => &[
                A::NamespaceList,
                A::NamespaceRead,
                A::NamespaceCreate,
                A::NamespaceDelete,
                A::Query,
                A::Fetch,
                A::Upsert,
                A::Delete,
            ],
        }
    }

    pub fn permits_action(self, action: BearerAction) -> bool {
        self.actions().contains(&action)
    }

    pub fn permits(self, required: Self) -> bool {
        match self {
            Self::Admin => true,
            Self::Write => matches!(required, Self::Read | Self::Write),
            Self::Read => matches!(required, Self::Read),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BearerScope {
    pub role: BearerRole,
    pub actions: Option<BTreeSet<BearerAction>>,
    pub namespaces: Vec<String>,
    pub namespace_prefixes: Vec<String>,
}

impl BearerScope {
    pub fn allows_action(&self, required: BearerAction) -> bool {
        match &self.actions {
            Some(allowed) => allowed.contains(&required),
            None => self.role.permits_action(required),
        }
    }

    pub fn allows_role(&self, required: BearerRole) -> bool {
        required
            .actions()
            .iter()
            .all(|action| self.allows_action(*action))
    }

    pub fn is_namespace_restricted(&self) -> bool {
        !self.namespaces.is_empty() || !self.namespace_prefixes.is_empty()
    }

    pub fn allows_namespace(&self, namespace: &str) -> bool {
        !self.is_namespace_restricted()
            || self.namespaces.iter().any(|allowed| allowed == namespace)
            || self
                .namespace_prefixes
                .iter()
                .any(|prefix| namespace.starts_with(prefix))
    }

    pub fn can_match_prefix(&self, requested: &str) -> bool {
        !self.is_namespace_restricted()
            || self.namespaces.iter().any(|ns| ns.starts_with(requested))
            || self
                .namespace_prefixes
                .iter()
                .any(|prefix| requested.starts_with(prefix) || prefix.starts_with(requested))
    }

    pub fn bucket_scope_filter(&self) -> crate::catalog::BucketScopeFilter<'_> {
        crate::catalog::BucketScopeFilter {
            exact: &self.namespaces,
            prefixes: &self.namespace_prefixes,
        }
    }

    pub fn resolve_list_prefix(
        &self,
        requested: Option<&str>,
    ) -> Result<Option<String>, AuthError> {
        if !self.is_namespace_restricted() {
            return Ok(requested.map(str::to_owned));
        }
        match requested {
            Some(prefix) if self.can_match_prefix(prefix) => Ok(Some(prefix.to_owned())),
            None if self.namespaces.is_empty() && self.namespace_prefixes.len() == 1 => {
                Ok(Some(self.namespace_prefixes[0].clone()))
            }
            _ => Err(AuthError::Unauthenticated),
        }
    }
}

// Optional bearer token credential scoped to the Native HTTP API only.
pub struct BearerCredential {
    pub id: String,
    pub token: String,
    pub secret_sha256_hex: Option<String>,
    pub tenant: String,
    pub role: BearerRole,
    pub actions: Option<Vec<BearerAction>>,
    pub namespaces: Vec<String>,
    pub namespace_prefixes: Vec<String>,
    pub expires_at_ms: Option<u64>,
}

impl BearerCredential {
    pub fn new(id: String, token: String, tenant: String) -> Self {
        Self {
            id,
            token,
            secret_sha256_hex: None,
            tenant,
            role: BearerRole::Admin,
            actions: None,
            namespaces: Vec::new(),
            namespace_prefixes: Vec::new(),
            expires_at_ms: None,
        }
    }

    pub fn from_secret_sha256(id: String, secret_sha256_hex: String, tenant: String) -> Self {
        Self {
            id,
            token: String::new(),
            secret_sha256_hex: Some(secret_sha256_hex),
            tenant,
            role: BearerRole::Admin,
            actions: None,
            namespaces: Vec::new(),
            namespace_prefixes: Vec::new(),
            expires_at_ms: None,
        }
    }
}
// The private wire field owns decoded secret bytes even if a later field fails.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireCredential {
    access_key: String,
    #[serde(deserialize_with = "deserialize_secret")]
    secret_key: Zeroizing<String>,
    #[serde(default, deserialize_with = "deserialize_optional_secret")]
    session_token: Option<Zeroizing<String>>,
    tenant: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireBearerCredential {
    id: String,
    #[serde(default, deserialize_with = "deserialize_optional_secret")]
    token: Option<Zeroizing<String>>,
    #[serde(default)]
    secret_sha256_hex: Option<String>,
    tenant: String,
    #[serde(default)]
    role: BearerRole,
    #[serde(default)]
    actions: Option<Vec<BearerAction>>,
    #[serde(default)]
    namespaces: Vec<String>,
    #[serde(default)]
    namespace_prefixes: Vec<String>,
    #[serde(default)]
    expires_at_ms: Option<u64>,
}

impl WireBearerCredential {
    fn into_binding(self) -> Result<BearerBinding, AuthError> {
        BearerBinding::from_parts(
            self.id,
            self.token,
            self.secret_sha256_hex,
            self.tenant,
            self.role,
            self.actions,
            self.namespaces,
            self.namespace_prefixes,
            self.expires_at_ms,
        )
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BearerCredentialsFile {
    format_version: u32,
    credentials: Vec<WireBearerCredential>,
}
fn deserialize_secret<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Zeroizing<String>, D::Error> {
    String::deserialize(deserializer).map(Zeroizing::new)
}
fn deserialize_optional_secret<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Zeroizing<String>>, D::Error> {
    Option::<String>::deserialize(deserializer).map(|token| token.map(Zeroizing::new))
}
impl<'de> Deserialize<'de> for LocalCredential {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut wire = WireCredential::deserialize(deserializer)?;
        if wire.session_token.is_some() {
            return Err(serde::de::Error::custom(
                "session_token requires SessionCredential or JSON roster",
            ));
        }
        Ok(Self {
            access_key: wire.access_key,
            secret_key: std::mem::take(&mut *wire.secret_key),
            tenant: wire.tenant,
        })
    }
}
pub struct CredentialBinding {
    access_key: String,
    secret_key: Zeroizing<String>,
    session_token: Option<Zeroizing<String>>,
    tenant: String,
}
// Deliberately has no Debug or Serialize implementation.
enum BearerSecret {
    Plaintext(Zeroizing<String>),
    SecretSha256([u8; 32]),
}

impl BearerSecret {
    fn field_bytes(&self) -> usize {
        match self {
            Self::Plaintext(token) => token.len(),
            Self::SecretSha256(_) => 32,
        }
    }
}

struct BearerBinding {
    id: String,
    secret: BearerSecret,
    tenant: String,
    role: BearerRole,
    actions: Option<Vec<BearerAction>>,
    namespaces: Vec<String>,
    namespace_prefixes: Vec<String>,
    expires_at_ms: Option<u64>,
}
impl BearerBinding {
    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        id: String,
        token: Option<Zeroizing<String>>,
        secret_sha256_hex: Option<String>,
        tenant: String,
        role: BearerRole,
        actions: Option<Vec<BearerAction>>,
        namespaces: Vec<String>,
        namespace_prefixes: Vec<String>,
        expires_at_ms: Option<u64>,
    ) -> Result<Self, AuthError> {
        let secret = match (token, secret_sha256_hex) {
            (Some(token), None) => BearerSecret::Plaintext(token),
            (None, Some(hex)) => {
                let digest = decode_lower_hex_32(&hex).ok_or(AuthError::InvalidConfiguration)?;
                BearerSecret::SecretSha256(digest)
            }
            (Some(_), Some(_)) | (None, None) => return Err(AuthError::InvalidConfiguration),
        };
        Ok(Self {
            id,
            secret,
            tenant,
            role,
            actions,
            namespaces,
            namespace_prefixes,
            expires_at_ms,
        })
    }

    fn validate(&self) -> Result<(), AuthError> {
        if query::validate_request_id(&self.id).is_err()
            || query::validate_id(&IndexId {
                tenant: self.tenant.clone(),
                index: "auth".into(),
            })
            .is_err()
            || self.namespaces.len() > MAX_BEARER_NAMESPACES
            || self.namespace_prefixes.len() > MAX_BEARER_NAMESPACE_PREFIXES
        {
            return Err(AuthError::InvalidConfiguration);
        }
        match &self.secret {
            BearerSecret::Plaintext(token) => {
                if !(16..=512).contains(&token.len())
                    || !token.bytes().all(|b| (33..=126).contains(&b))
                    || split_structured_bearer(token).map(|(id, _)| id) != Some(self.id.as_str())
                {
                    return Err(AuthError::InvalidConfiguration);
                }
            }
            BearerSecret::SecretSha256(_) => {}
        }
        if let Some(actions) = &self.actions {
            if actions.is_empty() {
                return Err(AuthError::InvalidConfiguration);
            }
            let mut seen_actions = BTreeSet::new();
            for action in actions {
                if !self.role.permits_action(*action) || !seen_actions.insert(*action) {
                    return Err(AuthError::InvalidConfiguration);
                }
            }
        }
        let mut seen_namespaces = BTreeSet::new();
        for ns in &self.namespaces {
            if crate::catalog::validate_bucket_name(ns).is_err()
                || !seen_namespaces.insert(ns.as_str())
            {
                return Err(AuthError::InvalidConfiguration);
            }
        }
        let mut seen_prefixes = BTreeSet::new();
        for prefix in &self.namespace_prefixes {
            if prefix.is_empty()
                || prefix.len() > MAX_BEARER_PREFIX_BYTES
                || !prefix
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                || !seen_prefixes.insert(prefix.as_str())
            {
                return Err(AuthError::InvalidConfiguration);
            }
        }
        Ok(())
    }

    fn field_bytes(&self) -> usize {
        self.id.len()
            + self.tenant.len()
            + self.secret.field_bytes()
            + self.actions.as_ref().map_or(0, |a| a.len() * 16)
            + self.namespaces.iter().map(String::len).sum::<usize>()
            + self
                .namespace_prefixes
                .iter()
                .map(String::len)
                .sum::<usize>()
    }

    fn to_scope(&self) -> BearerScope {
        BearerScope {
            role: self.role,
            actions: self
                .actions
                .as_ref()
                .map(|actions| actions.iter().copied().collect()),
            namespaces: self.namespaces.clone(),
            namespace_prefixes: self.namespace_prefixes.clone(),
        }
    }
}
fn split_structured_bearer(token: &str) -> Option<(&str, &str)> {
    let rest = token
        .strip_prefix("s3s_live_")
        .or_else(|| token.strip_prefix("s3s_test_"))?;
    let (id, secret) = rest.split_once('_')?;
    if id.is_empty() || secret.is_empty() {
        return None;
    }
    Some((id, secret))
}
fn split_structured_bearer_last(token: &str) -> Option<(&str, &str)> {
    let rest = token
        .strip_prefix("s3s_live_")
        .or_else(|| token.strip_prefix("s3s_test_"))?;
    let (id, secret) = rest.rsplit_once('_')?;
    if id.is_empty() || secret.is_empty() {
        return None;
    }
    Some((id, secret))
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CredentialsFile {
    format_version: u32,
    credentials: Vec<WireCredential>,
    #[serde(default)]
    bearer_credentials: Vec<WireBearerCredential>,
}
struct BearerRoster {
    by_id: HashMap<String, Arc<BearerBinding>>,
    tenants: BTreeSet<String>,
}
pub struct Authenticated {
    pub tenant: String,
    pub access_key: String,
    pub scope: Option<BearerScope>,
}
pub struct SignedRequest<'a> {
    pub method: &'a str,
    /// Exact HTTP origin-form request target, not a decoded or rewritten URI.
    pub target: &'a str,
    pub headers: &'a [(String, String)],
    pub body: &'a [u8],
}
struct CredentialRoster {
    credentials: BTreeMap<String, Arc<CredentialBinding>>,
    tenants: BTreeSet<String>,
}
type DerivedKeyId = (String, [u8; 32], String, String, String);

#[derive(Default)]
struct DerivedKeyCache {
    keys: HashMap<DerivedKeyId, Zeroizing<[u8; 32]>>,
    order: VecDeque<DerivedKeyId>,
}

impl DerivedKeyCache {
    fn get(&self, id: &DerivedKeyId) -> Option<Zeroizing<[u8; 32]>> {
        self.keys.get(id).cloned()
    }

    fn insert(&mut self, id: DerivedKeyId, signing_key: Zeroizing<[u8; 32]>) {
        if self.keys.contains_key(&id) {
            return;
        }
        while self.keys.len() >= MAX_DERIVED_KEYS {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            self.keys.remove(&oldest);
        }
        self.order.push_back(id.clone());
        self.keys.insert(id, signing_key);
    }

    fn clear(&mut self) {
        self.keys.clear();
        self.order.clear();
    }
}

pub struct SigV4Verifier {
    region: String,
    roster: Arc<std::sync::RwLock<Arc<CredentialRoster>>>,
    bearer_roster: Arc<std::sync::RwLock<Arc<BearerRoster>>>,
    derived_keys: Arc<Mutex<DerivedKeyCache>>,
}
impl SigV4Verifier {
    pub fn from_json(region: String, bytes: &[u8]) -> Result<Self, AuthError> {
        let mut verifier = Self::for_directory(region)?;
        let (credentials, bearer_credentials) = Self::parse_json_credentials(bytes)?;
        let roster = Self::build_roster(credentials)?;
        verifier.roster = Arc::new(std::sync::RwLock::new(Arc::new(roster)));
        if !bearer_credentials.is_empty() {
            let bearer_roster = Self::build_bearer_roster(bearer_credentials)?;
            verifier.bearer_roster = Arc::new(std::sync::RwLock::new(Arc::new(bearer_roster)));
        }
        Ok(verifier)
    }
    pub fn new(region: String, credentials: Vec<LocalCredential>) -> Result<Self, AuthError> {
        Self::new_with_sessions(region, credentials, Vec::new())
    }
    pub fn new_with_sessions(
        region: String,
        credentials: Vec<LocalCredential>,
        sessions: Vec<SessionCredential>,
    ) -> Result<Self, AuthError> {
        let mut verifier = Self::for_directory(region)?;
        let roster = Self::build_roster(Self::retain_credentials(credentials, sessions))?;
        verifier.roster = Arc::new(std::sync::RwLock::new(Arc::new(roster)));
        Ok(verifier)
    }
    pub fn with_bearer_credentials(
        self,
        credentials: Vec<BearerCredential>,
    ) -> Result<Self, AuthError> {
        let bindings = Self::retain_bearer_credentials(credentials)?;
        if bindings.is_empty() {
            return Err(AuthError::InvalidConfiguration);
        }
        let bearer_roster = Arc::new(Self::build_bearer_roster(bindings)?);
        *self.bearer_roster.write().expect("sigv4 bearer lock") = bearer_roster;
        Ok(self)
    }
    pub fn with_bearer_credentials_from_json(self, bytes: &[u8]) -> Result<Self, AuthError> {
        self.reload_bearer_credentials_from_json(bytes)?;
        Ok(self)
    }
    pub fn reload_bearer_credentials_from_json(&self, bytes: &[u8]) -> Result<(), AuthError> {
        let bindings = Self::parse_bearer_json(bytes)?;
        let bearer_roster = Arc::new(Self::build_bearer_roster(bindings)?);
        *self.bearer_roster.write().expect("sigv4 bearer lock") = bearer_roster;
        Ok(())
    }
    fn swap_sigv4_roster(&self, roster: CredentialRoster) {
        *self.roster.write().expect("sigv4 verifier lock") = Arc::new(roster);
        self.derived_keys
            .lock()
            .expect("sigv4 derived key lock")
            .clear();
    }
    /// Returns tenant identifiers present only in the SigV4 roster.
    pub fn sigv4_tenants(&self) -> BTreeSet<String> {
        self.roster
            .read()
            .expect("sigv4 verifier lock")
            .tenants
            .clone()
    }
    /// Returns tenant identifiers present only in the bearer roster.
    pub fn bearer_tenants(&self) -> BTreeSet<String> {
        self.bearer_roster
            .read()
            .expect("sigv4 bearer lock")
            .tenants
            .clone()
    }
    /// Parses tenant names from a credentials JSON document without swapping rosters.
    pub fn parse_json_tenants(
        bytes: &[u8],
        sigv4_only: bool,
    ) -> Result<BTreeSet<String>, AuthError> {
        let (credentials, bearer_credentials) = Self::parse_json_credentials(bytes)?;
        if sigv4_only && !bearer_credentials.is_empty() {
            return Err(AuthError::InvalidConfiguration);
        }
        let roster = Self::build_roster(credentials)?;
        let mut tenants = roster.tenants;
        if !sigv4_only {
            let bearer_roster = Self::build_bearer_roster(bearer_credentials)?;
            tenants.extend(bearer_roster.tenants);
        }
        Ok(tenants)
    }
    /// Parses tenant names from a bearer-tokens JSON document without swapping rosters.
    pub fn parse_bearer_json_tenants(bytes: &[u8]) -> Result<BTreeSet<String>, AuthError> {
        let bindings = Self::parse_bearer_json(bytes)?;
        let bearer_roster = Self::build_bearer_roster(bindings)?;
        Ok(bearer_roster.tenants)
    }
    /// Returns the union of tenant identifiers present in the SigV4 and bearer rosters.
    pub fn tenants(&self) -> BTreeSet<String> {
        let mut tenants = self
            .roster
            .read()
            .expect("sigv4 verifier lock")
            .tenants
            .clone();
        let bearer = self.bearer_roster.read().expect("sigv4 bearer lock");
        tenants.extend(bearer.tenants.iter().cloned());
        tenants
    }
    /// Atomically replace the verified credential roster without interrupting
    /// in-flight request verification. Rejects invalid inputs before swapping.
    pub fn reload_credentials(&self, credentials: Vec<LocalCredential>) -> Result<(), AuthError> {
        let roster = Self::build_roster(Self::retain_credentials(credentials, Vec::new()))?;
        self.swap_sigv4_roster(roster);
        Ok(())
    }
    /// Atomically replace only the verified SigV4 roster from JSON bytes, leaving
    /// any externally owned bearer roster untouched and rejecting inline
    /// `bearer_credentials`.
    pub fn reload_sigv4_only_from_json(&self, bytes: &[u8]) -> Result<(), AuthError> {
        let (credentials, bearer_credentials) = Self::parse_json_credentials(bytes)?;
        if !bearer_credentials.is_empty() {
            return Err(AuthError::InvalidConfiguration);
        }
        let roster = Self::build_roster(credentials)?;
        self.swap_sigv4_roster(roster);
        Ok(())
    }
    /// Atomically replace the verified credential roster from JSON bytes.
    pub fn reload_from_json(&self, bytes: &[u8]) -> Result<(), AuthError> {
        let (credentials, bearer_credentials) = Self::parse_json_credentials(bytes)?;
        let roster = Self::build_roster(credentials)?;
        let bearer_roster = Arc::new(Self::build_bearer_roster(bearer_credentials)?);
        self.swap_sigv4_roster(roster);
        *self.bearer_roster.write().expect("sigv4 bearer lock") = bearer_roster;
        Ok(())
    }
    fn parse_json_credentials(
        bytes: &[u8],
    ) -> Result<(Vec<CredentialBinding>, Vec<BearerBinding>), AuthError> {
        if bytes.len() > MAX_AUTH_CONFIG_BYTES {
            return Err(AuthError::TooLarge);
        }
        let file: CredentialsFile =
            serde_json::from_slice(bytes).map_err(|_| AuthError::InvalidConfiguration)?;
        if file.format_version != 1 {
            return Err(AuthError::InvalidConfiguration);
        }
        let sigv4 = file
            .credentials
            .into_iter()
            .map(|wire| CredentialBinding {
                access_key: wire.access_key,
                secret_key: wire.secret_key,
                session_token: wire.session_token,
                tenant: wire.tenant,
            })
            .collect();
        let bearer = file
            .bearer_credentials
            .into_iter()
            .map(WireBearerCredential::into_binding)
            .collect::<Result<Vec<_>, _>>()?;
        Ok((sigv4, bearer))
    }
    fn parse_bearer_json(bytes: &[u8]) -> Result<Vec<BearerBinding>, AuthError> {
        if bytes.len() > MAX_AUTH_CONFIG_BYTES {
            return Err(AuthError::TooLarge);
        }
        let first_non_ws = bytes
            .iter()
            .copied()
            .find(|b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r'));
        let credentials = match first_non_ws {
            Some(b'{') => {
                let file: BearerCredentialsFile =
                    serde_json::from_slice(bytes).map_err(|_| AuthError::InvalidConfiguration)?;
                if file.format_version != 1 {
                    return Err(AuthError::InvalidConfiguration);
                }
                file.credentials
            }
            Some(b'[') => serde_json::from_slice::<Vec<WireBearerCredential>>(bytes)
                .map_err(|_| AuthError::InvalidConfiguration)?,
            _ => return Err(AuthError::InvalidConfiguration),
        };
        credentials
            .into_iter()
            .map(WireBearerCredential::into_binding)
            .collect()
    }
    fn retain_bearer_credentials(
        credentials: Vec<BearerCredential>,
    ) -> Result<Vec<BearerBinding>, AuthError> {
        let mut bindings = Vec::with_capacity(credentials.len());
        for credential in credentials {
            // Move plaintext secret into zeroizing storage before any validation exit.
            let token = Zeroizing::new(credential.token);
            let token = (!token.is_empty()).then_some(token);
            bindings.push(BearerBinding::from_parts(
                credential.id,
                token,
                credential.secret_sha256_hex,
                credential.tenant,
                credential.role,
                credential.actions,
                credential.namespaces,
                credential.namespace_prefixes,
                credential.expires_at_ms,
            )?);
        }
        Ok(bindings)
    }
    fn build_bearer_roster(credentials: Vec<BearerBinding>) -> Result<BearerRoster, AuthError> {
        let mut ids = BTreeSet::new();
        let mut by_id = HashMap::new();
        let mut tenants = BTreeSet::new();
        let mut remaining_bytes = MAX_AUTH_CONFIG_BYTES;
        for credential in credentials {
            remaining_bytes = remaining_bytes
                .checked_sub(credential.field_bytes())
                .ok_or(AuthError::TooLarge)?;
            credential.validate()?;
            if !ids.insert(credential.id.clone()) {
                return Err(AuthError::InvalidConfiguration);
            }
            tenants.insert(credential.tenant.clone());
            let entry = Arc::new(credential);
            by_id.insert(entry.id.clone(), entry);
        }
        Ok(BearerRoster { by_id, tenants })
    }
    fn retain_credentials(
        credentials: Vec<LocalCredential>,
        sessions: Vec<SessionCredential>,
    ) -> Vec<CredentialBinding> {
        // Move every input secret into zeroizing storage before any validation exit.
        credentials
            .into_iter()
            .map(|credential| CredentialBinding {
                access_key: credential.access_key,
                secret_key: Zeroizing::new(credential.secret_key),
                session_token: None,
                tenant: credential.tenant,
            })
            .chain(sessions.into_iter().map(|session| CredentialBinding {
                access_key: session.access_key,
                secret_key: Zeroizing::new(session.secret_key),
                session_token: Some(Zeroizing::new(session.session_token)),
                tenant: session.tenant,
            }))
            .collect()
    }
    fn build_roster(credentials: Vec<CredentialBinding>) -> Result<CredentialRoster, AuthError> {
        if credentials.is_empty() {
            return Err(AuthError::InvalidConfiguration);
        }
        let mut mapped = BTreeMap::new();
        // The programmatic constructor can bypass the serialized file-size check.
        let mut remaining_bytes = MAX_AUTH_CONFIG_BYTES;
        for credential in credentials {
            remaining_bytes = remaining_bytes
                .checked_sub(credential.field_bytes())
                .ok_or(AuthError::TooLarge)?;
            credential.validate()?;
            if mapped.contains_key(&credential.access_key) {
                return Err(AuthError::InvalidConfiguration);
            }
            mapped.insert(credential.access_key.clone(), Arc::new(credential));
        }
        let tenants = mapped.values().map(|c| c.tenant.clone()).collect();
        Ok(CredentialRoster {
            credentials: mapped,
            tenants,
        })
    }

    /// Signature verifier for an injected directory. It has no local credential fallback.
    pub fn for_directory(region: String) -> Result<Self, AuthError> {
        if region.is_empty()
            || region.len() > 64
            || !region
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        {
            return Err(AuthError::InvalidConfiguration);
        }
        Ok(Self {
            region,
            roster: Arc::new(std::sync::RwLock::new(Arc::new(CredentialRoster {
                tenants: BTreeSet::new(),
                credentials: BTreeMap::new(),
            }))),
            bearer_roster: Arc::new(std::sync::RwLock::new(Arc::new(BearerRoster {
                by_id: HashMap::new(),
                tenants: BTreeSet::new(),
            }))),
            derived_keys: Arc::new(Mutex::default()),
        })
    }
    /// Credential identities for bounded policy refresh; contains no secret material.
    pub fn identities(&self) -> Vec<(String, String)> {
        let roster = self.roster.read().expect("sigv4 verifier lock").clone();
        roster
            .credentials
            .values()
            .map(|c| (c.tenant.clone(), c.access_key.clone()))
            .collect()
    }
    pub fn bearer_identities(&self) -> Vec<(String, String)> {
        let roster = self
            .bearer_roster
            .read()
            .expect("sigv4 bearer lock")
            .clone();
        roster
            .by_id
            .values()
            .map(|c| (c.tenant.clone(), c.id.clone()))
            .collect()
    }
    pub fn verify_native_bearer(
        &self,
        headers: &[(String, String)],
    ) -> Result<Authenticated, AuthError> {
        self.verify_native_bearer_at(headers, current_unix_seconds()?)
    }
    pub fn verify_native_bearer_at(
        &self,
        headers: &[(String, String)],
        now_unix_seconds: i64,
    ) -> Result<Authenticated, AuthError> {
        if headers.len() > MAX_HEADERS {
            return Err(AuthError::TooLarge);
        }
        let authorization = Zeroizing::new(
            validate_and_extract_authorization(headers)?.ok_or(AuthError::Unauthenticated)?,
        );
        if authorization.len() < 7 || !authorization[..7].eq_ignore_ascii_case("bearer ") {
            return Err(AuthError::Unauthenticated);
        }
        self.verify_bearer_token(&authorization[7..], now_unix_seconds)
    }
    pub fn verify_native_bearer_headers(
        &self,
        headers: &axum::http::HeaderMap,
    ) -> Result<Authenticated, AuthError> {
        self.verify_native_bearer_headers_at(headers, current_unix_seconds()?)
    }
    pub fn verify_native_bearer_headers_at(
        &self,
        headers: &axum::http::HeaderMap,
        now_unix_seconds: i64,
    ) -> Result<Authenticated, AuthError> {
        self.verify_native_bearer_headers_with_extra_host_at(headers, None, now_unix_seconds)
    }
    pub(in crate::api) fn verify_native_bearer_headers_with_extra_host_at(
        &self,
        headers: &axum::http::HeaderMap,
        extra_host: Option<&str>,
        now_unix_seconds: i64,
    ) -> Result<Authenticated, AuthError> {
        let raw_auth = validate_and_extract_authorization_header_map(headers, extra_host)?
            .ok_or(AuthError::Unauthenticated)?;
        let mut parts = raw_auth.split_ascii_whitespace();
        let scheme = parts.next().ok_or(AuthError::Unauthenticated)?;
        let presented = parts.next().ok_or(AuthError::Unauthenticated)?;
        if !scheme.eq_ignore_ascii_case("bearer") || parts.next().is_some() {
            return Err(AuthError::Unauthenticated);
        }
        self.verify_bearer_token(presented, now_unix_seconds)
    }
    fn verify_bearer_token(
        &self,
        presented: &str,
        now_unix_seconds: i64,
    ) -> Result<Authenticated, AuthError> {
        if !(16..=512).contains(&presented.len())
            || !presented.bytes().all(|b| (33..=126).contains(&b))
        {
            return Err(AuthError::Unauthenticated);
        }
        let roster = self
            .bearer_roster
            .read()
            .expect("sigv4 bearer lock")
            .clone();
        if roster.by_id.is_empty() {
            return Err(AuthError::Unauthenticated);
        }
        let (key_id, secret) =
            split_structured_bearer(presented).ok_or(AuthError::Unauthenticated)?;
        let (candidate, secret) = match roster.by_id.get(key_id) {
            Some(entry) => (entry, secret),
            None => {
                // Control-plane minted keys use `k_<12hex>` IDs containing one `_`
                // paired with an underscore-free secret (`s3s_live_k_<12hex>_<secret>`).
                let (alt_id, alt_secret) =
                    split_structured_bearer_last(presented).ok_or(AuthError::Unauthenticated)?;
                let entry = roster.by_id.get(alt_id).ok_or(AuthError::Unauthenticated)?;
                (entry, alt_secret)
            }
        };
        let verified = match &candidate.secret {
            BearerSecret::Plaintext(expected) => {
                constant_time_eq(expected.as_bytes(), presented.as_bytes())
            }
            BearerSecret::SecretSha256(expected_digest) => {
                let actual_digest = Sha256::digest(secret.as_bytes());
                constant_time_eq(expected_digest, actual_digest.as_slice())
            }
        };
        if !verified {
            return Err(AuthError::Unauthenticated);
        }
        let entry = candidate;
        if let Some(expires_at_ms) = entry.expires_at_ms {
            let now_ms = u64::try_from(now_unix_seconds)
                .ok()
                .and_then(|secs| secs.checked_mul(1000))
                .ok_or(AuthError::Expired)?;
            if now_ms >= expires_at_ms {
                return Err(AuthError::Expired);
            }
        }
        Ok(Authenticated {
            tenant: entry.tenant.clone(),
            access_key: entry.id.clone(),
            scope: Some(entry.to_scope()),
        })
    }
    pub fn verify(
        &self,
        request: SignedRequest<'_>,
        now_unix_seconds: i64,
    ) -> Result<Authenticated, AuthError> {
        let input = self.prepare(request, now_unix_seconds)?;
        let roster = self.roster.read().expect("sigv4 verifier lock").clone();
        self.authenticate(
            &input,
            roster.credentials.get(&input.access_key).map(Arc::as_ref),
        )
    }

    pub fn verify_native(
        &self,
        request: SignedRequest<'_>,
        now_unix_seconds: i64,
    ) -> Result<Authenticated, AuthError> {
        let input = self.prepare_native(request, now_unix_seconds)?;
        let roster = self.roster.read().expect("sigv4 verifier lock").clone();
        self.authenticate(
            &input,
            roster.credentials.get(&input.access_key).map(Arc::as_ref),
        )
    }

    pub(crate) fn prepare(
        &self,
        request: SignedRequest<'_>,
        now_unix_seconds: i64,
    ) -> Result<SigningInput, AuthError> {
        let max_body_bytes = if request.method == "POST" && request.target == "/PutVectors" {
            super::MAX_PUT_VECTORS_BODY_BYTES
        } else {
            MAX_BODY_BYTES
        };
        let max_target_bytes = if request.target.starts_with("/tags/") {
            2048
        } else {
            128
        };
        if request.body.len() > max_body_bytes
            || request.headers.len() > MAX_HEADERS
            || request.target.len() > max_target_bytes
        {
            return Err(AuthError::TooLarge);
        }
        let (canonical_uri, canonical_query) = if request.target.starts_with("/tags/") {
            parse_tags_canonical_target(request.method, request.target, request.body)?
        } else {
            // All RPC-style S3Vectors operations use fixed alphabetic POST paths and
            // JSON bodies. Reject aliases rather than normalize across routing rules.
            if request.method != "POST"
                || !request.target.starts_with('/')
                || request.target.len() < 2
                || !request.target[1..].bytes().all(|b| b.is_ascii_alphabetic())
            {
                return Err(AuthError::Unsupported);
            }
            (request.target.to_owned(), String::new())
        };
        self.finish_prepare(
            request,
            canonical_uri,
            canonical_query,
            false,
            false,
            now_unix_seconds,
        )
    }

    pub(crate) fn prepare_native(
        &self,
        request: SignedRequest<'_>,
        now_unix_seconds: i64,
    ) -> Result<SigningInput, AuthError> {
        if request.headers.len() > MAX_HEADERS || request.target.len() > 2048 {
            return Err(AuthError::TooLarge);
        }
        let raw_path = request
            .target
            .split_once('?')
            .map_or(request.target, |(path, _)| path);
        let max_body_bytes =
            if request.method == "POST" && is_native_documents_upsert_path(raw_path) {
                super::MAX_PUT_VECTORS_BODY_BYTES
            } else {
                MAX_BODY_BYTES
            };
        if request.body.len() > max_body_bytes {
            return Err(AuthError::TooLarge);
        }
        let (canonical_uri, canonical_query) =
            parse_native_canonical_target(request.method, request.target)?;
        self.finish_prepare(
            request,
            canonical_uri,
            canonical_query,
            true,
            true,
            now_unix_seconds,
        )
    }

    fn finish_prepare(
        &self,
        request: SignedRequest<'_>,
        canonical_uri: String,
        canonical_query: String,
        allow_s3search_service: bool,
        sign_idempotency_key: bool,
        now_unix_seconds: i64,
    ) -> Result<SigningInput, AuthError> {
        let headers = canonical_headers(request.headers)?;
        if headers.contains_key("x-amz-region-set") || headers.contains_key("transfer-encoding") {
            return Err(AuthError::Unsupported);
        }
        let authorization = headers
            .get("authorization")
            .ok_or(AuthError::Unauthenticated)?;
        let fields = parse_authorization(authorization)?;
        let parts: Vec<_> = fields.credential.split('/').collect();
        let valid_service = parts.get(3).is_some_and(|service| {
            *service == "s3vectors" || (allow_s3search_service && *service == "s3search")
        });
        if parts.len() != 5
            || parts[1].len() != 8
            || parts[2] != self.region
            || !valid_service
            || parts[4] != "aws4_request"
        {
            return Err(AuthError::Unauthenticated);
        }
        let date = headers.get("x-amz-date").ok_or(AuthError::Malformed)?;
        let timestamp = parse_date(date)?;
        if &date[..8] != parts[1] {
            return Err(AuthError::Unauthenticated);
        }
        if timestamp.abs_diff(now_unix_seconds) > MAX_CLOCK_SKEW_SECONDS {
            return Err(AuthError::Expired);
        }
        let signed: Vec<_> = fields.signed_headers.split(';').collect();
        if signed.is_empty()
            || signed.len() > MAX_HEADERS
            || signed.windows(2).any(|p| p[0] >= p[1])
            || !signed.contains(&"host")
            || !signed.contains(&"x-amz-date")
        {
            return Err(AuthError::Malformed);
        }
        for name in &signed {
            if !header_name(name)
                || name.bytes().any(|b| b.is_ascii_uppercase())
                || *name == "authorization"
                || !headers.contains_key(*name)
            {
                return Err(AuthError::Malformed);
            }
        }
        if headers.contains_key("x-amz-security-token") && !signed.contains(&"x-amz-security-token")
        {
            return Err(AuthError::Unsupported);
        }
        for name in headers.keys() {
            if (name.starts_with("x-amz-")
                || name.starts_with("x-s3search-")
                || name == "content-type"
                || (sign_idempotency_key && name == "idempotency-key"))
                && !signed.contains(&name.as_str())
            {
                return Err(AuthError::Malformed);
            }
        }
        let host = headers.get("host").ok_or(AuthError::Malformed)?;
        if host.is_empty()
            || !host
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b".:-[]".contains(&b))
        {
            return Err(AuthError::Malformed);
        }
        let payload_hash = s3v_format::encode_hex_lower(&Sha256::digest(request.body));
        if let Some(declared) = headers.get("x-amz-content-sha256") {
            if declared == "UNSIGNED-PAYLOAD" || declared.starts_with("STREAMING-") {
                return Err(AuthError::Unsupported);
            }
            if declared != &payload_hash {
                return Err(AuthError::Unauthenticated);
            }
        }
        let mut canonical = format!("{}\n{canonical_uri}\n{canonical_query}\n", request.method);
        for name in &signed {
            canonical.push_str(name);
            canonical.push(':');
            canonical.push_str(&headers[*name]);
            canonical.push('\n');
        }
        canonical.push('\n');
        canonical.push_str(fields.signed_headers);
        canonical.push('\n');
        canonical.push_str(&payload_hash);
        let scope = parts[1..].join("/");
        let to_sign = format!(
            "AWS4-HMAC-SHA256\n{date}\n{scope}\n{}",
            s3v_format::encode_hex_lower(&Sha256::digest(canonical.as_bytes()))
        );
        query::validate_request_id(parts[0]).map_err(|_| AuthError::Malformed)?;
        Ok(SigningInput {
            access_key: parts[0].to_owned(),
            day: parts[1].to_owned(),
            service: parts[3].to_owned(),
            to_sign,
            signature: decode_signature(fields.signature)?,
            session_token: headers
                .get("x-amz-security-token")
                .cloned()
                .map(Zeroizing::new),
        })
    }

    pub(crate) fn authenticate(
        &self,
        input: &SigningInput,
        credential: Option<&CredentialBinding>,
    ) -> Result<Authenticated, AuthError> {
        let credential = credential.filter(|binding| binding.access_key == input.access_key);
        const DUMMY_UNKNOWN_SECRET: &str = "synthetic-unknown-key-padding";
        let (key_id, secret_for_derive): (DerivedKeyId, &str) = match credential {
            Some(binding) => {
                let secret_hash: [u8; 32] = Sha256::digest(binding.secret_key.as_bytes()).into();
                (
                    (
                        binding.access_key.clone(),
                        secret_hash,
                        input.day.clone(),
                        self.region.clone(),
                        input.service.clone(),
                    ),
                    binding.secret_key.as_str(),
                )
            }
            // Unknown keys use a cached dummy signing key per (day, region, service)
            // so repeated probes match known-key cache-hit cost.
            None => {
                let dummy_hash: [u8; 32] = Sha256::digest(DUMMY_UNKNOWN_SECRET.as_bytes()).into();
                (
                    (
                        String::new(),
                        dummy_hash,
                        input.day.clone(),
                        self.region.clone(),
                        input.service.clone(),
                    ),
                    DUMMY_UNKNOWN_SECRET,
                )
            }
        };
        let cached = self
            .derived_keys
            .lock()
            .expect("sigv4 derived key lock")
            .get(&key_id);
        let signing_key = if let Some(cached) = cached {
            cached
        } else {
            let derived =
                derive_signing_key(secret_for_derive, &input.day, &self.region, &input.service);
            self.derived_keys
                .lock()
                .expect("sigv4 derived key lock")
                .insert(key_id, derived.clone());
            derived
        };
        let mut mac =
            HmacSha256::new_from_slice(signing_key.as_ref()).expect("HMAC accepts any key length");
        mac.update(input.to_sign.as_bytes());
        mac.verify_slice(&input.signature)
            .map_err(|_| AuthError::Unauthenticated)?;
        let credential = credential.ok_or(AuthError::Unauthenticated)?;
        match (&credential.session_token, &input.session_token) {
            (None, None) => {}
            (None, Some(_)) => return Err(AuthError::Unsupported),
            (Some(_), None) => return Err(AuthError::Unauthenticated),
            (Some(expected), Some(actual)) => {
                if !constant_time_eq(expected.as_bytes(), actual.as_bytes()) {
                    return Err(AuthError::Unauthenticated);
                }
            }
        }
        Ok(Authenticated {
            tenant: credential.tenant.clone(),
            access_key: credential.access_key.clone(),
            scope: None,
        })
    }
}
pub(crate) struct SigningInput {
    pub(crate) access_key: String,
    day: String,
    service: String,
    to_sign: String,
    signature: [u8; 32],
    session_token: Option<Zeroizing<String>>,
}

impl TryFrom<LocalCredential> for CredentialBinding {
    type Error = AuthError;
    fn try_from(credential: LocalCredential) -> Result<Self, AuthError> {
        let value = Self {
            access_key: credential.access_key,
            secret_key: Zeroizing::new(credential.secret_key),
            session_token: None,
            tenant: credential.tenant,
        };
        value.validate()?;
        Ok(value)
    }
}
impl TryFrom<SessionCredential> for CredentialBinding {
    type Error = AuthError;
    fn try_from(credential: SessionCredential) -> Result<Self, AuthError> {
        let value = Self {
            access_key: credential.access_key,
            secret_key: Zeroizing::new(credential.secret_key),
            session_token: Some(Zeroizing::new(credential.session_token)),
            tenant: credential.tenant,
        };
        value.validate()?;
        Ok(value)
    }
}
impl CredentialBinding {
    pub(super) fn from_secret(
        access_key: String,
        tenant: String,
        secret_key: Zeroizing<String>,
    ) -> Result<Self, AuthError> {
        let binding = Self {
            access_key,
            tenant,
            secret_key,
            session_token: None,
        };
        binding.validate()?;
        Ok(binding)
    }

    fn validate(&self) -> Result<(), AuthError> {
        if query::validate_request_id(&self.access_key).is_err()
            || query::validate_id(&IndexId {
                tenant: self.tenant.clone(),
                index: "auth".into(),
            })
            .is_err()
            || !(16..=128).contains(&self.secret_key.len())
            || !self.secret_key.bytes().all(|b| (33..=126).contains(&b))
            || self.session_token.as_ref().is_some_and(|token| {
                token.is_empty()
                    || token.len() > 4096
                    || !token.bytes().all(|b| (32..=126).contains(&b))
            })
        {
            return Err(AuthError::InvalidConfiguration);
        }
        Ok(())
    }
    pub(super) fn field_bytes(&self) -> usize {
        self.tenant.len()
            + self.access_key.len()
            + self.secret_key.len()
            + self.session_token.as_ref().map_or(0, |t| t.len())
    }

    /// Cryptographic fingerprint over key, tenant, secret, and optional session token
    /// so rotations evict cached directory bindings.
    pub fn credential_fingerprint(&self) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(b"s3search/credential-binding/v1");
        for part in [
            self.access_key.as_bytes(),
            self.tenant.as_bytes(),
            self.secret_key.as_bytes(),
            self.session_token.as_deref().map_or(b"", String::as_bytes),
        ] {
            hash.update((part.len() as u64).to_le_bytes());
            hash.update(part);
        }
        hash.finalize().into()
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let expected_digest = Sha256::digest(a);
    let mut expected_mac = HmacSha256::new_from_slice(b"s3search/sts-session-token/v1")
        .expect("HMAC accepts any key length");
    expected_mac.update(&expected_digest);
    let expected = expected_mac.finalize().into_bytes();

    let actual_digest = Sha256::digest(b);
    let mut actual_mac = HmacSha256::new_from_slice(b"s3search/sts-session-token/v1")
        .expect("HMAC accepts any key length");
    actual_mac.update(&actual_digest);
    actual_mac.verify_slice(&expected).is_ok()
}

impl SigV4Verifier {
    pub(super) fn file_credential(&self, id: &str) -> Option<Arc<CredentialBinding>> {
        self.roster
            .read()
            .expect("sigv4 verifier lock")
            .credentials
            .get(id)
            .cloned()
    }

    pub(super) fn file_serves(&self, tenant: &str) -> bool {
        self.roster
            .read()
            .expect("sigv4 verifier lock")
            .tenants
            .contains(tenant)
            || self
                .bearer_roster
                .read()
                .expect("sigv4 bearer lock")
                .tenants
                .contains(tenant)
    }
}
struct Authorization<'a> {
    credential: &'a str,
    signed_headers: &'a str,
    signature: &'a str,
}
fn parse_authorization(value: &str) -> Result<Authorization<'_>, AuthError> {
    let value = value
        .strip_prefix("AWS4-HMAC-SHA256 ")
        .ok_or(AuthError::Unsupported)?;
    let mut fields = BTreeMap::new();
    for pair in value.split(',') {
        let (name, value) = pair.trim().split_once('=').ok_or(AuthError::Malformed)?;
        if value.is_empty() || fields.insert(name, value).is_some() {
            return Err(AuthError::Malformed);
        }
    }
    if fields.len() != 3 {
        return Err(AuthError::Malformed);
    }
    Ok(Authorization {
        credential: fields
            .get("Credential")
            .copied()
            .ok_or(AuthError::Malformed)?,
        signed_headers: fields
            .get("SignedHeaders")
            .copied()
            .ok_or(AuthError::Malformed)?,
        signature: fields
            .get("Signature")
            .copied()
            .ok_or(AuthError::Malformed)?,
    })
}
fn current_unix_seconds() -> Result<i64, AuthError> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|elapsed| i64::try_from(elapsed.as_secs()).ok())
        .ok_or(AuthError::Expired)
}
fn header_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
}
fn validate_and_extract_authorization_header_map<'a>(
    headers: &'a axum::http::HeaderMap,
    extra_host: Option<&str>,
) -> Result<Option<&'a str>, AuthError> {
    let header_count = headers.len() + usize::from(extra_host.is_some());
    if header_count > MAX_HEADERS {
        return Err(AuthError::TooLarge);
    }
    let has_duplicates = headers.keys_len() != headers.len();
    let mut seen = [""; MAX_HEADERS];
    let mut size = 0usize;
    let mut auth_raw: Option<&'a str> = None;
    for (i, (name, value)) in headers.iter().enumerate() {
        let name_str = name.as_str();
        let value_bytes = value.as_bytes();
        size = size
            .checked_add(name_str.len())
            .and_then(|n| n.checked_add(value_bytes.len()))
            .ok_or(AuthError::TooLarge)?;
        if size > MAX_HEADER_BYTES || value_bytes.len() > 4096 {
            return Err(AuthError::TooLarge);
        }
        let Ok(value_str) = value.to_str() else {
            return Err(AuthError::Malformed);
        };
        if !header_name(name_str)
            || value_bytes
                .iter()
                .any(|&b| !(32..=126).contains(&b) && b != b'\t')
        {
            return Err(AuthError::Malformed);
        }
        if has_duplicates {
            if seen[..i]
                .iter()
                .any(|prev| prev.eq_ignore_ascii_case(name_str))
            {
                return Err(AuthError::Malformed);
            }
            seen[i] = name_str;
        }
        if name_str.eq_ignore_ascii_case("authorization") {
            auth_raw = Some(value_str);
        }
    }
    if let Some(host) = extra_host {
        size = size
            .checked_add("host".len())
            .and_then(|n| n.checked_add(host.len()))
            .ok_or(AuthError::TooLarge)?;
        if size > MAX_HEADER_BYTES || host.len() > 4096 {
            return Err(AuthError::TooLarge);
        }
        if host.bytes().any(|b| !(32..=126).contains(&b) && b != b'\t') {
            return Err(AuthError::Malformed);
        }
        if headers.contains_key(axum::http::header::HOST) {
            return Err(AuthError::Malformed);
        }
    }
    Ok(auth_raw)
}
fn validate_and_extract_authorization(
    input: &[(String, String)],
) -> Result<Option<String>, AuthError> {
    let mut size = 0usize;
    let mut auth_raw: Option<&str> = None;
    for (i, (name, value)) in input.iter().enumerate() {
        size = size
            .checked_add(name.len())
            .and_then(|n| n.checked_add(value.len()))
            .ok_or(AuthError::TooLarge)?;
        if size > MAX_HEADER_BYTES || value.len() > 4096 {
            return Err(AuthError::TooLarge);
        }
        if !header_name(name)
            || value
                .bytes()
                .any(|b| !(32..=126).contains(&b) && b != b'\t')
        {
            return Err(AuthError::Malformed);
        }
        if input[..i]
            .iter()
            .any(|(prev, _)| prev.eq_ignore_ascii_case(name))
        {
            return Err(AuthError::Malformed);
        }
        if name.eq_ignore_ascii_case("authorization") {
            auth_raw = Some(value.as_str());
        }
    }
    let Some(raw) = auth_raw else {
        return Ok(None);
    };
    let mut canonical = String::with_capacity(raw.len());
    for part in raw.split_ascii_whitespace() {
        if !canonical.is_empty() {
            canonical.push(' ');
        }
        canonical.push_str(part);
    }
    Ok(Some(canonical))
}
fn canonical_headers(input: &[(String, String)]) -> Result<BTreeMap<String, String>, AuthError> {
    let mut size = 0usize;
    let mut result = BTreeMap::new();
    for (name, value) in input {
        size = size
            .checked_add(name.len())
            .and_then(|n| n.checked_add(value.len()))
            .ok_or(AuthError::TooLarge)?;
        if size > MAX_HEADER_BYTES || value.len() > 4096 {
            return Err(AuthError::TooLarge);
        }
        if !header_name(name)
            || value
                .bytes()
                .any(|b| !(32..=126).contains(&b) && b != b'\t')
        {
            return Err(AuthError::Malformed);
        }
        let canonical = value.split_ascii_whitespace().collect::<Vec<_>>().join(" ");
        if result
            .insert(name.to_ascii_lowercase(), canonical)
            .is_some()
        {
            return Err(AuthError::Malformed);
        }
    }
    Ok(result)
}
fn parse_date(date: &str) -> Result<i64, AuthError> {
    if date.len() != 16
        || date.as_bytes()[8] != b'T'
        || date.as_bytes()[15] != b'Z'
        || !date
            .bytes()
            .enumerate()
            .all(|(i, b)| i == 8 || i == 15 || b.is_ascii_digit())
    {
        return Err(AuthError::Malformed);
    }
    let n =
        |range: std::ops::Range<usize>| date[range].parse::<u8>().map_err(|_| AuthError::Malformed);
    let year = date[..4].parse::<i32>().map_err(|_| AuthError::Malformed)?;
    let month = Month::try_from(n(4..6)?).map_err(|_| AuthError::Malformed)?;
    let day = Date::from_calendar_date(year, month, n(6..8)?).map_err(|_| AuthError::Malformed)?;
    let clock =
        Time::from_hms(n(9..11)?, n(11..13)?, n(13..15)?).map_err(|_| AuthError::Malformed)?;
    Ok(day.with_time(clock).assume_utc().unix_timestamp())
}
fn hmac(key: &[u8], value: &[u8]) -> [u8; 32] {
    let mut mac = HmacSha256::new_from_slice(key).expect("HMAC accepts any key length");
    mac.update(value);
    mac.finalize().into_bytes().into()
}

fn derive_signing_key(secret: &str, day: &str, region: &str, service: &str) -> Zeroizing<[u8; 32]> {
    let prefix = Zeroizing::new(format!("AWS4{secret}"));
    let date_key = Zeroizing::new(hmac(prefix.as_bytes(), day.as_bytes()));
    let region_key = Zeroizing::new(hmac(date_key.as_ref(), region.as_bytes()));
    let service_key = Zeroizing::new(hmac(region_key.as_ref(), service.as_bytes()));
    Zeroizing::new(hmac(service_key.as_ref(), b"aws4_request"))
}
fn decode_lower_hex_32(input: &str) -> Option<[u8; 32]> {
    if input.len() != 64 {
        return None;
    }
    let mut output = [0; 32];
    let nibble = |b| match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    };
    for (slot, pair) in output.iter_mut().zip(input.as_bytes().chunks_exact(2)) {
        *slot = nibble(pair[0])? * 16 + nibble(pair[1])?;
    }
    Some(output)
}
fn decode_signature(input: &str) -> Result<[u8; 32], AuthError> {
    decode_lower_hex_32(input).ok_or(AuthError::Malformed)
}
#[cfg(test)]
fn hex(bytes: &[u8]) -> String {
    s3v_format::encode_hex_lower(bytes)
}

pub(super) fn decode_percent_utf8(input: &str) -> Result<String, AuthError> {
    let raw = input.as_bytes();
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'%' {
            if i + 2 >= raw.len() {
                return Err(AuthError::Malformed);
            }
            let hi = hex_nibble(raw[i + 1]).ok_or(AuthError::Malformed)?;
            let lo = hex_nibble(raw[i + 2]).ok_or(AuthError::Malformed)?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(raw[i]);
            i += 1;
        }
    }
    let decoded = String::from_utf8(out).map_err(|_| AuthError::Malformed)?;
    if decoded.bytes().any(|b| b.is_ascii_control()) {
        return Err(AuthError::Malformed);
    }
    Ok(decoded)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn uri_encode(input: &str) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(b as char);
        } else {
            let _ = write!(&mut out, "%{b:02X}");
        }
    }
    out
}

fn parse_tags_canonical_target(
    method: &str,
    target: &str,
    body: &[u8],
) -> Result<(String, String), AuthError> {
    if !matches!(method, "POST" | "GET" | "DELETE") {
        return Err(AuthError::Unsupported);
    }
    let (raw_path, raw_query) = match target.split_once('?') {
        Some((path, query)) => (path, Some(query)),
        None => (target, None),
    };
    if matches!(method, "POST" | "GET") && raw_query.is_some() {
        return Err(AuthError::Unsupported);
    }
    if matches!(method, "GET" | "DELETE") && !body.is_empty() {
        return Err(AuthError::Malformed);
    }
    let raw_arn = raw_path
        .strip_prefix("/tags/")
        .ok_or(AuthError::Unsupported)?;
    if raw_arn.is_empty() || raw_arn.contains('/') {
        return Err(AuthError::Unsupported);
    }
    let decoded_arn = decode_percent_utf8(raw_arn)?;
    if decoded_arn.is_empty() || matches!(decoded_arn.as_str(), "." | "..") {
        return Err(AuthError::Malformed);
    }
    // Non-S3 AWS SigV4 services (including s3vectors) URI-encode each path segment
    // without suppressing '%' double-encoding, turning e.g. '%3A' into '%253A'.
    let canonical_uri = format!("/tags/{}", uri_encode(raw_arn));
    let canonical_query = match raw_query {
        None => String::new(),
        Some(q) => {
            if q.is_empty() {
                return Err(AuthError::Malformed);
            }
            let mut pairs = Vec::new();
            for pair in q.split('&') {
                let (raw_k, raw_v) = pair.split_once('=').ok_or(AuthError::Malformed)?;
                let key = decode_percent_utf8(raw_k)?;
                let value = decode_percent_utf8(raw_v)?;
                if key.to_ascii_lowercase().starts_with("x-amz-") {
                    return Err(AuthError::Unsupported);
                }
                if key != "tagKeys" || value.is_empty() {
                    return Err(AuthError::Unsupported);
                }
                pairs.push((uri_encode(&key), uri_encode(&value)));
            }
            pairs.sort();
            pairs
                .into_iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join("&")
        }
    };
    Ok((canonical_uri, canonical_query))
}

pub(super) fn is_native_documents_upsert_path(raw_path: &str) -> bool {
    raw_path
        .strip_prefix("/v1/namespaces/")
        .and_then(|rest| rest.strip_suffix("/documents"))
        .is_some_and(|namespace| !namespace.is_empty() && !namespace.contains('/'))
}

fn parse_native_canonical_target(
    method: &str,
    target: &str,
) -> Result<(String, String), AuthError> {
    if !matches!(method, "GET" | "PUT" | "POST" | "DELETE") {
        return Err(AuthError::Unsupported);
    }
    let (raw_path, raw_query) = match target.split_once('?') {
        Some((path, query)) => (path, Some(query)),
        None => (target, None),
    };
    let canonical_uri = if raw_path == "/v1/namespaces" {
        "/v1/namespaces".to_owned()
    } else if let Some(rest) = raw_path.strip_prefix("/v1/namespaces/") {
        if rest.is_empty() {
            return Err(AuthError::Malformed);
        }
        let mut encoded_segments = Vec::new();
        for segment in rest.split('/') {
            if segment.is_empty() {
                return Err(AuthError::Malformed);
            }
            let decoded = decode_percent_utf8(segment)?;
            if decoded.is_empty() || matches!(decoded.as_str(), "." | "..") {
                return Err(AuthError::Malformed);
            }
            encoded_segments.push(uri_encode(&decoded));
        }
        format!("/v1/namespaces/{}", encoded_segments.join("/"))
    } else {
        return Err(AuthError::Unsupported);
    };
    let canonical_query = match raw_query {
        None => String::new(),
        Some(q) => {
            if method != "GET" || raw_path != "/v1/namespaces" {
                return Err(AuthError::Unsupported);
            }
            if q.is_empty() {
                return Err(AuthError::Malformed);
            }
            let mut pairs = Vec::new();
            for pair in q.split('&') {
                let (raw_k, raw_v) = pair.split_once('=').ok_or(AuthError::Malformed)?;
                let key = decode_percent_utf8(raw_k)?;
                let value = decode_percent_utf8(raw_v)?;
                if key.to_ascii_lowercase().starts_with("x-amz-") {
                    return Err(AuthError::Unsupported);
                }
                if !matches!(key.as_str(), "max_results" | "next_token" | "prefix") {
                    return Err(AuthError::Unsupported);
                }
                pairs.push((uri_encode(&key), uri_encode(&value)));
            }
            pairs.sort();
            pairs
                .into_iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join("&")
        }
    };
    Ok((canonical_uri, canonical_query))
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod bearer_header_tests {
    use super::*;

    #[test]
    fn verify_native_bearer_header_validation_matches_canonical_headers() {
        let token = "s3s_live_kid1_secretvalue123456";
        let verifier = SigV4Verifier::for_directory("us-west-2".into())
            .unwrap()
            .with_bearer_credentials(vec![BearerCredential::new(
                "kid1".into(),
                token.into(),
                "tenant-a".into(),
            )])
            .unwrap();

        type HeaderCase<'a> = (&'a str, Vec<(String, String)>, Result<(), AuthError>);
        let cases: Vec<HeaderCase<'_>> = vec![
            (
                "mixed_case_and_whitespace",
                vec![
                    ("Host".into(), "localhost".into()),
                    ("AuThOrIzAtIoN".into(), format!("  \t bearer   {token} \t ")),
                ],
                Ok(()),
            ),
            (
                "missing_authorization",
                vec![("Host".into(), "localhost".into())],
                Err(AuthError::Unauthenticated),
            ),
            (
                "duplicate_case_insensitive_other_header",
                vec![
                    ("X-Custom".into(), "one".into()),
                    ("x-custom".into(), "two".into()),
                    ("Authorization".into(), format!("Bearer {token}")),
                ],
                Err(AuthError::Malformed),
            ),
            (
                "duplicate_case_insensitive_authorization",
                vec![
                    ("Authorization".into(), format!("Bearer {token}")),
                    ("authorization".into(), format!("Bearer {token}")),
                ],
                Err(AuthError::Malformed),
            ),
            (
                "control_char_in_value",
                vec![
                    ("X-Bad".into(), "ok\x01nope".into()),
                    ("Authorization".into(), format!("Bearer {token}")),
                ],
                Err(AuthError::Malformed),
            ),
            (
                "invalid_header_name",
                vec![
                    ("bad header".into(), "val".into()),
                    ("Authorization".into(), format!("Bearer {token}")),
                ],
                Err(AuthError::Malformed),
            ),
            (
                "oversized_single_value",
                vec![
                    ("X-Big".into(), "a".repeat(4097)),
                    ("Authorization".into(), format!("Bearer {token}")),
                ],
                Err(AuthError::TooLarge),
            ),
            (
                "oversized_total_headers",
                vec![
                    ("X-1".into(), "a".repeat(4096)),
                    ("X-2".into(), "b".repeat(4096)),
                    ("X-3".into(), "c".repeat(4096)),
                    ("X-4".into(), "d".repeat(4096)),
                    ("Authorization".into(), format!("Bearer {token}")),
                ],
                Err(AuthError::TooLarge),
            ),
            (
                "duplicate_before_oversized_preserves_malformed_order",
                vec![
                    ("X-Dup".into(), "a".into()),
                    ("x-dup".into(), "b".into()),
                    ("X-Big".into(), "c".repeat(4097)),
                ],
                Err(AuthError::Malformed),
            ),
            (
                "oversized_before_duplicate_preserves_too_large_order",
                vec![
                    ("X-Big".into(), "c".repeat(4097)),
                    ("X-Dup".into(), "a".into()),
                    ("x-dup".into(), "b".into()),
                ],
                Err(AuthError::TooLarge),
            ),
        ];

        for (name, headers, expected) in &cases {
            let expected_canonical =
                canonical_headers(headers).map(|m| m.get("authorization").cloned());
            let actual = validate_and_extract_authorization(headers);
            assert_eq!(actual, expected_canonical, "case {name}: canonical parity");

            let verified = verifier.verify_native_bearer_at(headers, 1_700_000_000);
            match expected {
                Ok(()) => {
                    let auth = verified.unwrap_or_else(|e| panic!("case {name} failed: {e:?}"));
                    assert_eq!(auth.tenant, "tenant-a", "case {name}");
                    assert_eq!(auth.access_key, "kid1", "case {name}");
                }
                Err(err) => {
                    assert_eq!(verified.err(), Some(*err), "case {name}: verify error");
                }
            }
        }

        // Also verify MAX_HEADERS limit parity.
        let too_many: Vec<(String, String)> = (0..=MAX_HEADERS)
            .map(|i| (format!("X-H-{i}"), "v".into()))
            .collect();
        assert_eq!(
            verifier
                .verify_native_bearer_at(&too_many, 1_700_000_000)
                .err(),
            Some(AuthError::TooLarge)
        );
    }

    #[test]
    fn verify_native_bearer_headers_matches_pair_auth_and_rejects_invalid_headers() {
        use axum::http::{HeaderMap, HeaderName, HeaderValue};

        let token = "s3s_live_kid1_secretvalue123456";
        let sigv4_secret = "0123456789abcdef0123456789abcdef";
        let verifier = SigV4Verifier::new(
            "us-west-2".into(),
            vec![LocalCredential {
                access_key: "ak-test".into(),
                secret_key: sigv4_secret.into(),
                tenant: "tenant-a".into(),
            }],
        )
        .unwrap()
        .with_bearer_credentials(vec![BearerCredential::new(
            "kid1".into(),
            token.into(),
            "tenant-a".into(),
        )])
        .unwrap();

        let build_map = |pairs: &[(&str, &[u8])]| {
            let mut map = HeaderMap::new();
            for (k, v) in pairs {
                let name = HeaderName::from_bytes(k.as_bytes()).unwrap();
                let val = HeaderValue::from_bytes(v).unwrap();
                map.append(name, val);
            }
            map
        };
        let to_string_pairs = |map: &HeaderMap| -> Vec<(String, String)> {
            map.iter()
                .map(|(k, v)| (k.as_str().to_owned(), v.to_str().unwrap().to_owned()))
                .collect()
        };

        let parity_cases: Vec<(&str, HeaderMap, Result<(), AuthError>)> = vec![
            (
                "mixed_case_and_whitespace",
                build_map(&[
                    ("Host", b"localhost"),
                    (
                        "AuThOrIzAtIoN",
                        format!("  \t bearer   {token} \t ").as_bytes(),
                    ),
                ]),
                Ok(()),
            ),
            (
                "missing_authorization",
                build_map(&[("Host", b"localhost")]),
                Err(AuthError::Unauthenticated),
            ),
            (
                "duplicate_other_header",
                build_map(&[
                    ("X-Custom", b"one"),
                    ("x-custom", b"two"),
                    ("Authorization", format!("Bearer {token}").as_bytes()),
                ]),
                Err(AuthError::Malformed),
            ),
            (
                "duplicate_authorization",
                build_map(&[
                    ("Authorization", format!("Bearer {token}").as_bytes()),
                    ("authorization", format!("Bearer {token}").as_bytes()),
                ]),
                Err(AuthError::Malformed),
            ),
            (
                "extra_bearer_tokens_rejected",
                build_map(&[("Authorization", format!("Bearer {token} extra").as_bytes())]),
                Err(AuthError::Unauthenticated),
            ),
            (
                "oversized_single_value",
                build_map(&[
                    ("X-Big", "a".repeat(4097).as_bytes()),
                    ("Authorization", format!("Bearer {token}").as_bytes()),
                ]),
                Err(AuthError::TooLarge),
            ),
            (
                "oversized_total_headers",
                build_map(&[
                    ("X-1", "a".repeat(4096).as_bytes()),
                    ("X-2", "b".repeat(4096).as_bytes()),
                    ("X-3", "c".repeat(4096).as_bytes()),
                    ("X-4", "d".repeat(4096).as_bytes()),
                    ("Authorization", format!("Bearer {token}").as_bytes()),
                ]),
                Err(AuthError::TooLarge),
            ),
            (
                "duplicate_before_oversized_preserves_malformed_order",
                build_map(&[
                    ("X-Dup", b"a"),
                    ("x-dup", b"b"),
                    ("X-Big", "c".repeat(4097).as_bytes()),
                ]),
                Err(AuthError::Malformed),
            ),
            (
                "oversized_before_duplicate_preserves_too_large_order",
                build_map(&[
                    ("X-Big", "c".repeat(4097).as_bytes()),
                    ("X-Dup", b"a"),
                    ("x-dup", b"b"),
                ]),
                Err(AuthError::TooLarge),
            ),
        ];

        for (name, map, expected) in &parity_cases {
            let pairs = to_string_pairs(map);
            let pair_res = verifier.verify_native_bearer_at(&pairs, 1_700_000_000);
            let map_res = verifier.verify_native_bearer_headers_at(map, 1_700_000_000);
            match expected {
                Ok(()) => {
                    let a = pair_res.unwrap_or_else(|e| panic!("case {name} pair: {e:?}"));
                    let b = map_res.unwrap_or_else(|e| panic!("case {name} map: {e:?}"));
                    assert_eq!(a.tenant, b.tenant, "case {name}");
                    assert_eq!(a.access_key, b.access_key, "case {name}");
                    assert_eq!(a.scope, b.scope, "case {name}");
                }
                Err(err) => {
                    assert_eq!(pair_res.err(), Some(*err), "case {name}: pair error");
                    assert_eq!(map_res.err(), Some(*err), "case {name}: map error");
                }
            }
        }

        // Non-UTF-8 / obs-text header values in HeaderMap must be rejected as Malformed.
        let bad_bytes_map = build_map(&[
            ("X-Obs", b"ok\x80nope"),
            ("Authorization", format!("Bearer {token}").as_bytes()),
        ]);
        assert_eq!(
            verifier
                .verify_native_bearer_headers_at(&bad_bytes_map, 1_700_000_000)
                .err(),
            Some(AuthError::Malformed)
        );
        let bad_auth_map = build_map(&[("Authorization", b"Bearer \xff\xfe\xfd")]);
        assert_eq!(
            verifier
                .verify_native_bearer_headers_at(&bad_auth_map, 1_700_000_000)
                .err(),
            Some(AuthError::Malformed)
        );

        // MAX_HEADERS and extra_host limits.
        let mut at_limit = HeaderMap::new();
        at_limit.insert(
            HeaderName::from_static("authorization"),
            HeaderValue::from_str(&format!("Bearer {token}")).unwrap(),
        );
        for i in 1..MAX_HEADERS {
            at_limit.insert(
                HeaderName::from_bytes(format!("x-h-{i}").as_bytes()).unwrap(),
                HeaderValue::from_static("v"),
            );
        }
        assert!(
            verifier
                .verify_native_bearer_headers_with_extra_host_at(&at_limit, None, 1_700_000_000)
                .is_ok()
        );
        assert_eq!(
            verifier
                .verify_native_bearer_headers_with_extra_host_at(
                    &at_limit,
                    Some("example.com"),
                    1_700_000_000
                )
                .err(),
            Some(AuthError::TooLarge)
        );

        // SigV4 header is rejected by bearer verifier so callers can fall back to SigV4.
        let sigv4_map = build_map(&[
            ("Host", b"localhost"),
            ("X-Amz-Date", b"20231114T221320Z"),
            (
                "Authorization",
                b"AWS4-HMAC-SHA256 Credential=ak-test/20231114/us-west-2/s3search/aws4_request, SignedHeaders=host;x-amz-date, Signature=0000000000000000000000000000000000000000000000000000000000000000",
            ),
        ]);
        assert_eq!(
            verifier
                .verify_native_bearer_headers_at(&sigv4_map, 1_700_000_000)
                .err(),
            Some(AuthError::Unauthenticated)
        );
    }
}
