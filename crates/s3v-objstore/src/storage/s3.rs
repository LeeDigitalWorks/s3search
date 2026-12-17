use super::{Error, ObjectStoreBlob, Result, dependency};
use object_store::{BackoffConfig, ClientOptions, RetryConfig, aws::AmazonS3Builder};
use std::{sync::Arc, time::Duration};

/// Explicit credentials avoid incidental cloud metadata/credential discovery calls.
/// Do not log this value: it contains secrets.
pub struct S3Config {
    pub endpoint: String,
    pub region: String,
    pub bucket: String,
    pub access_key_id: String,
    pub secret_access_key: String,
    pub allow_http: bool,
    pub virtual_hosted_style: bool,
}

fn scrub_secret(secret: &mut String) {
    let mut owned = std::mem::take(secret).into_bytes();
    owned.fill(0);
    std::hint::black_box(&owned);
}

impl Drop for S3Config {
    fn drop(&mut self) {
        scrub_secret(&mut self.access_key_id);
        scrub_secret(&mut self.secret_access_key);
    }
}

impl std::fmt::Debug for S3Config {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("S3Config")
            .field("endpoint", &self.endpoint)
            .field("region", &self.region)
            .field("bucket", &self.bucket)
            .field("access_key_id", &"<redacted>")
            .field("secret_access_key", &"<redacted>")
            .field("allow_http", &self.allow_http)
            .field("virtual_hosted_style", &self.virtual_hosted_style)
            .finish()
    }
}

fn spaces_host_prefix(endpoint: &url::Url) -> Option<&str> {
    let prefix = endpoint
        .host_str()?
        .strip_suffix(".digitaloceanspaces.com")?;
    let mut labels = prefix.rsplit('.');
    let region = labels.next()?;
    let valid_region = region.len() >= 4
        && region.as_bytes()[..3].iter().all(u8::is_ascii_lowercase)
        && region.as_bytes()[3..].iter().all(u8::is_ascii_digit);
    (valid_region && labels.count() <= 1).then_some(prefix)
}

pub(super) fn s3_endpoint(config: &S3Config) -> Result<String> {
    // Unlike the AWS SDK, object_store treats a custom virtual-hosted endpoint
    // as already bucket-qualified. Normalize only the exact Spaces host family.
    let Ok(mut endpoint) = url::Url::parse(&config.endpoint) else {
        return Ok(config.endpoint.clone());
    };
    let Some(spaces_host) = spaces_host_prefix(&endpoint) else {
        return Ok(config.endpoint.clone());
    };
    let labels: Vec<_> = spaces_host.split('.').collect();
    let region = labels.last().expect("validated Spaces regional host");
    if endpoint.scheme() != "https"
        || !endpoint.username().is_empty()
        || endpoint.password().is_some()
        || endpoint.port().is_some()
        || !matches!(endpoint.path(), "" | "/")
        || endpoint.query().is_some()
        || endpoint.fragment().is_some()
    {
        return Err(Error::Invalid(
            "Spaces endpoint must be an HTTPS regional or bucket origin".into(),
        ));
    }
    if labels.len() == 2 {
        if labels[0] != config.bucket || !config.virtual_hosted_style {
            return Err(Error::Invalid(
                "Spaces bucket endpoint does not match bucket/addressing configuration".into(),
            ));
        }
        return Ok(config.endpoint.trim_end_matches('/').into());
    }
    if !config.virtual_hosted_style {
        return Ok(config.endpoint.clone());
    }
    let bucket = &config.bucket;
    if !(3..=63).contains(&bucket.len())
        || bucket.starts_with('-')
        || bucket.ends_with('-')
        || !bucket
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    {
        return Err(Error::Invalid(
            "Spaces bucket requires a DNS-safe lowercase name".into(),
        ));
    }
    let host = format!("{bucket}.{region}.digitaloceanspaces.com");
    endpoint
        .set_host(Some(&host))
        .map_err(|_| Error::Invalid("invalid Spaces bucket host".into()))?;
    Ok(endpoint.as_str().trim_end_matches('/').into())
}

const DEFAULT_POOL_MAX_IDLE_PER_HOST: usize = 64;
const DEFAULT_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(25);
const S3_CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
const S3_ATTEMPT_TIMEOUT: Duration = Duration::from_secs(3);
const S3_RETRY_TIMEOUT: Duration = Duration::from_secs(8);
const S3_CONDITIONAL_TIMEOUT: Duration = Duration::from_secs(5);

fn build_client_options(
    allow_http: bool,
    attempt_timeout: Duration,
    pool_max_idle_per_host: Option<usize>,
    pool_idle_timeout: Option<Duration>,
) -> ClientOptions {
    ClientOptions::new()
        .with_allow_http(allow_http)
        .with_timeout(attempt_timeout)
        .with_connect_timeout(S3_CONNECT_TIMEOUT)
        .with_pool_max_idle_per_host(
            pool_max_idle_per_host.unwrap_or(DEFAULT_POOL_MAX_IDLE_PER_HOST),
        )
        .with_pool_idle_timeout(pool_idle_timeout.unwrap_or(DEFAULT_POOL_IDLE_TIMEOUT))
}

fn ordinary_retry_config() -> RetryConfig {
    RetryConfig {
        max_retries: 4,
        retry_timeout: S3_RETRY_TIMEOUT,
        backoff: BackoffConfig {
            init_backoff: Duration::from_millis(25),
            max_backoff: Duration::from_millis(250),
            base: 2.0,
        },
    }
}

fn foreground_read_retry_config() -> RetryConfig {
    RetryConfig {
        max_retries: 1,
        retry_timeout: Duration::from_secs(4),
        backoff: BackoffConfig {
            init_backoff: Duration::from_millis(25),
            max_backoff: Duration::from_millis(150),
            base: 2.0,
        },
    }
}

fn conditional_retry_config() -> RetryConfig {
    RetryConfig {
        max_retries: 0,
        retry_timeout: S3_CONDITIONAL_TIMEOUT,
        ..Default::default()
    }
}

impl ObjectStoreBlob {
    pub fn s3(config: S3Config) -> Result<Self> {
        Self::s3_with_pool_limit(config, None)
    }

    /// Limit idle connections per host in each S3 HTTP client. Zero disables
    /// idle reuse and `None` uses the bounded pool default (64).
    pub fn s3_with_pool_limit(
        config: S3Config,
        pool_max_idle_per_host: Option<usize>,
    ) -> Result<Self> {
        Self::s3_with_pool_options(config, pool_max_idle_per_host, None)
    }

    /// Configure both independent HTTP pools before installing their distinct retry policies.
    pub fn s3_with_pool_options(
        config: S3Config,
        pool_max_idle_per_host: Option<usize>,
        pool_idle_timeout: Option<Duration>,
    ) -> Result<Self> {
        if config.endpoint.is_empty()
            || config.bucket.is_empty()
            || config.secret_access_key.is_empty()
        {
            return Err(Error::Invalid(
                "S3 configuration requires endpoint, region, bucket and explicit credentials"
                    .into(),
            ));
        }
        // Both values are interpolated into the AWS Authorization value. Reject
        // inputs that can invalidate it before object_store's signer unwraps.
        for (label, value) in [
            ("access key ID", config.access_key_id.as_str()),
            ("region", config.region.as_str()),
        ] {
            if s3v_format::layout::validate_resource_id(value).is_err() {
                return Err(Error::Invalid(format!(
                    "S3 {label} must contain 1..=128 ASCII letters, digits, '_' or '-'"
                )));
            }
        }
        let endpoint = s3_endpoint(&config)?;
        let normalized =
            url::Url::parse(&endpoint).map_err(|_| Error::Invalid("S3 endpoint URL".into()))?;
        if !matches!(normalized.scheme(), "https" | "http")
            || normalized.host_str().is_none()
            || !normalized.username().is_empty()
            || normalized.password().is_some()
            || normalized.query().is_some()
            || normalized.fragment().is_some()
        {
            return Err(Error::Invalid("S3 endpoint URL".into()));
        }
        if normalized.scheme() == "http" {
            let is_loopback = normalized.host_str().is_some_and(|host| {
                host.eq_ignore_ascii_case("localhost")
                    || host
                        .trim_start_matches('[')
                        .trim_end_matches(']')
                        .parse::<std::net::IpAddr>()
                        .is_ok_and(|ip| ip.is_loopback())
            });
            if !is_loopback {
                return Err(Error::Invalid(
                    "plaintext HTTP S3 endpoint must use a loopback host".into(),
                ));
            }
        }
        let allow_http = config.allow_http;
        let ordinary_options = build_client_options(
            allow_http,
            S3_ATTEMPT_TIMEOUT,
            pool_max_idle_per_host,
            pool_idle_timeout,
        );
        let foreground_options = build_client_options(
            allow_http,
            S3_ATTEMPT_TIMEOUT,
            pool_max_idle_per_host,
            pool_idle_timeout,
        );
        let conditional_options = build_client_options(
            allow_http,
            S3_CONDITIONAL_TIMEOUT,
            pool_max_idle_per_host,
            pool_idle_timeout,
        );
        let builder = AmazonS3Builder::new()
            .with_endpoint(endpoint)
            .with_region(config.region.clone())
            .with_bucket_name(config.bucket.clone())
            .with_access_key_id(config.access_key_id.clone())
            .with_secret_access_key(config.secret_access_key.clone())
            .with_allow_http(allow_http)
            .with_virtual_hosted_style_request(config.virtual_hosted_style);
        drop(config);
        let conditional_backend = builder
            .clone()
            .with_client_options(conditional_options)
            .with_retry(conditional_retry_config())
            .build()
            .map_err(dependency)?;
        let foreground_backend = builder
            .clone()
            .with_client_options(foreground_options)
            .with_retry(foreground_read_retry_config())
            .build()
            .map_err(dependency)?;
        let backend = builder
            .with_client_options(ordinary_options)
            .with_retry(ordinary_retry_config())
            .build()
            .map_err(dependency)?;
        let mut store = Self::new(Arc::new(backend));
        store.foreground_backend = Some(Arc::new(foreground_backend));
        store.conditional_backend = Arc::new(conditional_backend);
        store.spaces_etags = spaces_host_prefix(&normalized).is_some();
        Ok(store)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_and_timeout_layering_separates_ordinary_and_conditional_clients() {
        let ordinary = ordinary_retry_config();
        assert_eq!(ordinary.max_retries, 4);
        assert_eq!(ordinary.retry_timeout, Duration::from_secs(8));
        assert_eq!(S3_ATTEMPT_TIMEOUT, Duration::from_secs(3));
        assert!(ordinary.retry_timeout > S3_ATTEMPT_TIMEOUT);

        let foreground = foreground_read_retry_config();
        assert_eq!(foreground.max_retries, 1);
        assert_eq!(foreground.retry_timeout, Duration::from_secs(4));
        assert_eq!(foreground.backoff.init_backoff, Duration::from_millis(25));
        assert_eq!(foreground.backoff.max_backoff, Duration::from_millis(150));

        let conditional = conditional_retry_config();
        assert_eq!(conditional.max_retries, 0);
        assert_eq!(conditional.retry_timeout, Duration::from_secs(5));
        assert_eq!(S3_CONDITIONAL_TIMEOUT, Duration::from_secs(5));
        assert_eq!(DEFAULT_POOL_MAX_IDLE_PER_HOST, 64);
        assert_eq!(DEFAULT_POOL_IDLE_TIMEOUT, Duration::from_secs(25));
    }

    #[test]
    fn client_options_apply_bounded_pool_defaults_when_omitted() {
        let opts = build_client_options(false, S3_ATTEMPT_TIMEOUT, None, None);
        let debug = format!("{opts:?}");
        assert!(
            debug.contains("64"),
            "expected default pool limit 64: {debug}"
        );
        assert!(
            debug.contains("25s"),
            "expected default idle timeout 25s: {debug}"
        );
        assert!(
            debug.contains("3s"),
            "expected 3s per-attempt timeout: {debug}"
        );

        let custom = build_client_options(
            true,
            S3_CONDITIONAL_TIMEOUT,
            Some(8),
            Some(Duration::from_secs(12)),
        );
        let custom_debug = format!("{custom:?}");
        assert!(
            custom_debug.contains("8"),
            "expected custom pool limit 8: {custom_debug}"
        );
        assert!(
            custom_debug.contains("12s"),
            "expected custom idle timeout 12s: {custom_debug}"
        );
        assert!(
            custom_debug.contains("5s"),
            "expected 5s conditional timeout: {custom_debug}"
        );
    }
}
