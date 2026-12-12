//! Independently bounded, authenticated loopback policy RPC transport.
use async_trait::async_trait;
use axum::{
    Router,
    body::{Body, to_bytes},
    extract::State,
    http::{Request, Response, StatusCode},
    response::IntoResponse,
    routing::post,
};
use hmac::{Hmac, KeyInit, Mac};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::Sha256;
use std::{collections::BTreeSet, sync::Arc, time::Duration};
use tokio::{net::TcpStream, sync::Semaphore};
use zeroize::Zeroizing;

const MAX_BODY: usize = 64 * 1024;
const DEADLINE: Duration = Duration::from_secs(2);
type HmacSha256 = Hmac<Sha256>;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Admin,
    Cell,
}
pub struct ServiceCredential {
    pub id: String,
    pub token: String,
    pub tenant: String,
    pub role: Role,
    pub cell: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireCredential {
    id: String,
    #[serde(deserialize_with = "deserialize_secret")]
    token: Zeroizing<String>,
    tenant: String,
    role: Role,
    cell: Option<String>,
}
fn deserialize_secret<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Zeroizing<String>, D::Error> {
    String::deserialize(deserializer).map(Zeroizing::new)
}
impl<'de> Deserialize<'de> for ServiceCredential {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut wire = WireCredential::deserialize(deserializer)?;
        Ok(Self {
            id: wire.id,
            token: std::mem::take(&mut *wire.token),
            tenant: wire.tenant,
            role: wire.role,
            cell: wire.cell,
        })
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    format_version: u32,
    credentials: Vec<WireCredential>,
}
#[derive(Clone)]
pub struct Identity {
    pub id: String,
    pub tenant: String,
    pub role: Role,
    pub cell: Option<String>,
}
pub struct ServiceAuth {
    credentials: Vec<([u8; 32], Identity)>,
}
impl ServiceAuth {
    pub fn from_json(bytes: &[u8]) -> crate::Result<Self> {
        if bytes.len() > MAX_BODY {
            return Err(crate::Error::Invalid(
                "policy credentials exceed limit".into(),
            ));
        }
        let file: File = serde_json::from_slice(bytes)
            .map_err(|_| crate::Error::Invalid("invalid policy credentials".into()))?;
        let mut seen = BTreeSet::new();
        let mut ids = BTreeSet::new();
        if file.format_version != 1 || file.credentials.is_empty() || file.credentials.len() > 64 {
            return Err(crate::Error::Invalid("invalid policy credentials".into()));
        }
        for c in &file.credentials {
            crate::query::validate_request_id(&c.id)?;
            crate::query::validate_id(&crate::model::IndexId {
                tenant: c.tenant.clone(),
                index: "policy".into(),
            })?;
            if !(32..=128).contains(&c.token.len())
                || !c
                    .token
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                || !seen.insert(token_mac(&c.token))
                || !ids.insert(c.id.clone())
                || (c.role == Role::Cell) != c.cell.is_some()
            {
                return Err(crate::Error::Invalid(
                    "invalid policy credential scope".into(),
                ));
            }
            if let Some(cell) = &c.cell {
                crate::query::validate_request_id(cell)?;
            }
        }
        Ok(Self {
            credentials: file
                .credentials
                .iter()
                .map(|c| {
                    (
                        token_mac(&c.token),
                        Identity {
                            id: c.id.clone(),
                            tenant: c.tenant.clone(),
                            role: c.role,
                            cell: c.cell.clone(),
                        },
                    )
                })
                .collect(),
        })
    }
    /// Only scopes from fully validated credentials; no token material is returned.
    pub fn tenants(&self) -> BTreeSet<String> {
        self.credentials
            .iter()
            .map(|(_, identity)| identity.tenant.clone())
            .collect()
    }
    fn authenticate(&self, bearer: &str) -> Option<Identity> {
        if bearer.len() > 128 {
            return None;
        }
        // Fixed-size MAC comparison uses HMAC's constant-time verifier. No bearer
        // token is retained by the server after configuration parsing.
        let mut presented = token_comparator();
        presented.update(bearer.as_bytes());
        self.credentials.iter().find_map(|(expected, identity)| {
            presented
                .clone()
                .verify_slice(expected)
                .ok()
                .map(|_| identity.clone())
        })
    }
}

fn token_comparator() -> HmacSha256 {
    HmacSha256::new_from_slice(b"s3search-policy-token-comparison-v1").expect("HMAC key")
}
fn token_mac(token: &str) -> [u8; 32] {
    let mut mac = token_comparator();
    mac.update(token.as_bytes());
    mac.finalize().into_bytes().into()
}

#[async_trait]
pub trait PolicyRpc: Send + Sync {
    async fn handle(&self, identity: Identity, body: &[u8]) -> (u16, Value);
}
#[derive(Clone)]
struct RpcState {
    auth: Arc<ServiceAuth>,
    rpc: Arc<dyn PolicyRpc>,
    capacity: Arc<Semaphore>,
}
pub fn router(auth: Arc<ServiceAuth>, rpc: Arc<dyn PolicyRpc>) -> Router {
    Router::new()
        .route("/v1/rpc", post(handle))
        .with_state(RpcState {
            auth,
            rpc,
            capacity: Arc::new(Semaphore::new(16)),
        })
}
pub async fn bind(
    address: std::net::SocketAddr,
    allow_local_http: bool,
    auth: Arc<ServiceAuth>,
    rpc: Arc<dyn PolicyRpc>,
) -> crate::Result<crate::http::ApiServer> {
    crate::http::ApiServer::bind_router(address, allow_local_http, router(auth, rpc)).await
}
fn result(status: u16, body: Value) -> Response<Body> {
    let mut response = (
        StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        body.to_string(),
    )
        .into_response();
    response
        .headers_mut()
        .insert("content-type", "application/json".parse().expect("header"));
    response
        .headers_mut()
        .insert("connection", "close".parse().expect("header"));
    response
}
async fn handle(State(state): State<RpcState>, request: Request<Body>) -> Response<Body> {
    let Ok(_permit) = state.capacity.try_acquire() else {
        return result(503, serde_json::json!({"error":"capacity"}));
    };
    let (parts, body) = request.into_parts();
    if parts.uri.scheme().is_some()
        || parts.uri.authority().is_some()
        || parts.uri.query().is_some()
        || parts.headers.len() > 32
        || parts
            .headers
            .iter()
            .map(|(k, v)| k.as_str().len() + v.len())
            .sum::<usize>()
            > 8192
    {
        return result(400, serde_json::json!({"error":"invalid"}));
    }
    if parts.headers.get_all("authorization").iter().count() != 1 {
        return result(403, serde_json::json!({"error":"unauthorized"}));
    }
    let Some(identity) = parts
        .headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .and_then(|v| state.auth.authenticate(v))
    else {
        return result(403, serde_json::json!({"error":"unauthorized"}));
    };
    match tokio::time::timeout(DEADLINE, async {
        let body = to_bytes(body, MAX_BODY).await.map_err(|_| ())?;
        Ok::<_, ()>(state.rpc.handle(identity, &body).await)
    })
    .await
    {
        Ok(Ok((status, body))) => result(status, body),
        Ok(Err(())) => result(400, serde_json::json!({"error":"invalid"})),
        Err(_) => result(408, serde_json::json!({"error":"unknown_outcome"})),
    }
}

/// Background-only client. No redirects, proxy, SDK retries or per-request policy I/O.
pub struct RpcClient {
    address: std::net::SocketAddr,
    token: Zeroizing<String>,
    capacity: Semaphore,
    metrics: Option<Arc<crate::metrics::Metrics>>,
}
#[derive(Debug, thiserror::Error)]
pub enum RpcError {
    #[error("invalid policy endpoint or response")]
    Invalid,
    #[error("policy refresh capacity exhausted")]
    Capacity,
    #[error("policy service unavailable")]
    Unavailable,
    #[error("policy service rejected request ({status})")]
    Rejected { status: u16, body: Value },
}
fn authorization_header(token: &str) -> Result<axum::http::HeaderValue, RpcError> {
    let value = Zeroizing::new(format!("Bearer {token}"));
    let mut header = axum::http::HeaderValue::from_str(&value).map_err(|_| RpcError::Invalid)?;
    header.set_sensitive(true);
    Ok(header)
}

struct Connection(tokio::task::JoinHandle<()>);
impl Drop for Connection {
    fn drop(&mut self) {
        self.0.abort();
    }
}
impl RpcClient {
    pub fn new(address: std::net::SocketAddr, token: String) -> Result<Self, RpcError> {
        Self::new_secret(address, Zeroizing::new(token))
    }
    pub(crate) fn new_secret(
        address: std::net::SocketAddr,
        token: Zeroizing<String>,
    ) -> Result<Self, RpcError> {
        if !address.ip().is_loopback()
            || !(32..=128).contains(&token.len())
            || !token
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(RpcError::Invalid);
        }
        Ok(Self {
            address,
            token,
            capacity: Semaphore::new(2),
            metrics: None,
        })
    }
    pub fn with_metrics(mut self, metrics: Arc<crate::metrics::Metrics>) -> Self {
        self.metrics = Some(metrics);
        self
    }
    pub async fn call<T: Serialize + Sync>(&self, command: &T) -> Result<Value, RpcError> {
        let _permit = self
            .capacity
            .try_acquire()
            .map_err(|_| RpcError::Capacity)?;
        let body = serde_json::to_vec(command).map_err(|_| RpcError::Invalid)?;
        if body.len() > MAX_BODY {
            return Err(RpcError::Invalid);
        }
        use crate::metrics::{PolicyRpcOperation as Op, PolicyRpcOutcome as Outcome};
        let operation = match serde_json::from_slice::<Value>(&body)
            .ok()
            .and_then(|v| v.get("op").and_then(Value::as_str).map(str::to_owned))
            .as_deref()
        {
            Some("get_policy") => Op::GetPolicy,
            Some("grant") => Op::Grant,
            _ => Op::Other,
        };
        let attempt = self
            .metrics
            .as_ref()
            .map(|metrics| metrics.start_policy_rpc(operation));
        let result = tokio::time::timeout(DEADLINE, async {
            let socket = TcpStream::connect(self.address)
                .await
                .map_err(|_| RpcError::Unavailable)?;
            let (mut sender, connection) =
                hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(socket))
                    .await
                    .map_err(|_| RpcError::Unavailable)?;
            let _connection = Connection(tokio::spawn(async move {
                let _ = connection.await;
            }));
            let request = Request::builder()
                .method("POST")
                .uri("/v1/rpc")
                .header("host", self.address.to_string())
                .header("authorization", authorization_header(&self.token)?)
                .header("content-type", "application/json")
                .body(Body::from(body))
                .map_err(|_| RpcError::Invalid)?;
            let response = sender
                .send_request(request)
                .await
                .map_err(|_| RpcError::Unavailable)?;
            let status = response.status().as_u16();
            let bytes = to_bytes(Body::new(response.into_body()), MAX_BODY)
                .await
                .map_err(|_| RpcError::Invalid)?;
            let body = serde_json::from_slice(&bytes).map_err(|_| RpcError::Invalid)?;
            if status != 200 {
                return Err(RpcError::Rejected { status, body });
            }
            Ok(body)
        })
        .await
        .unwrap_or(Err(RpcError::Unavailable));
        if let Some(attempt) = attempt {
            attempt.finish(match &result {
                Ok(_) => Outcome::Ok,
                Err(RpcError::Rejected { .. }) => Outcome::Rejected,
                Err(RpcError::Unavailable) => Outcome::Unavailable,
                _ => Outcome::Invalid,
            });
        }
        result
    }
}

#[cfg(test)]
mod credential_tests {
    use super::*;

    #[test]
    fn outgoing_authorization_is_sensitive_and_wire_compatible() {
        let token = "synthetic_policy_token_only_0000000000000000";
        let header = authorization_header(token).unwrap();
        assert!(header.is_sensitive());
        assert_eq!(header.to_str().unwrap(), format!("Bearer {token}"));
        assert!(!format!("{header:?}").contains(token));
    }

    #[test]
    fn retained_mac_authentication_preserves_identity_and_duplicate_rejection() {
        let token = "synthetic_policy_token_only_0000000000000000";
        let credential = serde_json::json!({"id":"cell_a", "token":token,
            "tenant":"alpha", "role":"cell", "cell":"cell_a"});
        let bytes = serde_json::to_vec(&serde_json::json!({"format_version":1,
            "credentials":[credential.clone()]}))
        .unwrap();
        let auth = ServiceAuth::from_json(&bytes).unwrap();
        assert_eq!(auth.tenants(), BTreeSet::from(["alpha".to_owned()]));
        let identity = auth.authenticate(token).unwrap();
        assert_eq!(identity.id, "cell_a");
        assert_eq!(identity.tenant, "alpha");
        assert_eq!(identity.role, Role::Cell);
        assert_eq!(identity.cell.as_deref(), Some("cell_a"));
        assert!(
            auth.authenticate("synthetic_policy_token_only_0000000000000001")
                .is_none()
        );
        let mut second = credential.clone();
        second["id"] = serde_json::json!("different");
        let duplicate = serde_json::to_vec(&serde_json::json!({"format_version":1,
            "credentials":[credential, second]}))
        .unwrap();
        assert!(ServiceAuth::from_json(&duplicate).is_err());
    }
}
