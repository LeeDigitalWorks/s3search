use axum::{body::Body, http::Request};
use hmac::{Hmac, KeyInit, Mac};
use sha2::{Digest, Sha256};
fn mac(key: &[u8], input: &str) -> Vec<u8> {
    let mut mac = Hmac::<Sha256>::new_from_slice(key).unwrap();
    mac.update(input.as_bytes());
    mac.finalize().into_bytes().to_vec()
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}
pub fn signed_as(access_key: &str, path: &str, body: &str) -> Request<Body> {
    let now = time::OffsetDateTime::now_utc();
    let date = format!("{:04}{:02}{:02}", now.year(), now.month() as u8, now.day());
    let timestamp = format!(
        "{date}T{:02}{:02}{:02}Z",
        now.hour(),
        now.minute(),
        now.second()
    );
    let scope = format!("{date}/us-west-2/s3vectors/aws4_request");
    let canonical = format!(
        "POST\n{path}\n\ncontent-type:application/json\nhost:localhost\nx-amz-date:{timestamp}\n\ncontent-type;host;x-amz-date\n{}",
        hex(&Sha256::digest(body.as_bytes()))
    );
    let string = format!(
        "AWS4-HMAC-SHA256\n{timestamp}\n{scope}\n{}",
        hex(&Sha256::digest(canonical.as_bytes()))
    );
    let day = mac(b"AWS4synthetic-secret-for-local-testing", &date);
    let region = mac(&day, "us-west-2");
    let service = mac(&region, "s3vectors");
    let key = mac(&service, "aws4_request");
    Request::builder().method("POST").uri(path).header("host", "localhost").header("content-type", "application/json").header("x-amz-date", timestamp)
        .header("authorization", format!("AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders=content-type;host;x-amz-date, Signature={}", hex(&mac(&key, &string))))
        .body(Body::from(body.to_owned())).unwrap()
}
