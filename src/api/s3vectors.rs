//! AWS S3 Vectors HTTP/JSON compatibility adapter built on shared [`Api`] plumbing.
use super::{
    Api, ApiResult, Failure, MAX_PAGE_TOKEN_BYTES, PAGE_TTL, PageTokenPayload, invalid,
    read_catalog_failure, read_failure, resolve_caller_token, unavailable, write_request_identity,
};
use crate::{
    Error,
    catalog::{BucketRecord, IndexRecord, ListRequest},
    engine::{Principal, VectorReadStage},
    metering::{CONSISTENCY_STRONG, SURFACE_S3VECTORS, UsageEvent, deterministic_event_id},
    model::{
        Document, FORMAT_VERSION, IndexId, IndexSchema, MAX_MUTATIONS, Metric, Mutation, Snapshot,
    },
    query::{self, Filter},
};
use futures::FutureExt;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Duration,
};

impl Api {
    fn bucket_arn(&self, name: &str) -> String {
        format!(
            "arn:aws:s3vectors:{}:{}:bucket/{name}",
            self.config.region, self.config.account_id
        )
    }

    fn index_arn(&self, bucket: &str, name: &str) -> String {
        format!("{}/index/{name}", self.bucket_arn(bucket))
    }

    fn bucket_json(&self, record: &BucketRecord) -> Value {
        json!({
            "vectorBucketName": record.name,
            "vectorBucketArn": self.bucket_arn(&record.name),
            "creationTime": record.created_at_ms as f64 / 1000.
        })
    }

    fn index_summary(&self, record: &IndexRecord) -> Value {
        json!({
            "vectorBucketName": record.bucket,
            "indexName": record.name,
            "indexArn": self.index_arn(&record.bucket, &record.name),
            "creationTime": record.created_at_ms as f64 / 1000.
        })
    }

    fn index_json(&self, record: &IndexRecord) -> Value {
        let mut value = self.index_summary(record);
        value["dataType"] = json!("float32");
        value["dimension"] = json!(record.schema.dimension);
        value["distanceMetric"] = json!(metric(record.schema.metric));
        value["indexMode"] = json!("ENHANCED");
        if !record.non_filterable_metadata_keys.is_empty() {
            value["metadataConfiguration"] = json!({
                "nonFilterableMetadataKeys": record.non_filterable_metadata_keys
            });
        }
        value
    }

    fn parse_resource_arn(&self, arn: &str) -> ApiResult<(String, Option<String>)> {
        let suffix = arn
            .strip_prefix(&format!(
                "arn:aws:s3vectors:{}:{}:bucket/",
                self.config.region, self.config.account_id
            ))
            .ok_or_else(|| invalid("Resource ARN must match configured region and account"))?;
        if let Some((bucket, index)) = suffix.split_once("/index/") {
            if bucket.contains('/') || index.contains('/') {
                return Err(invalid("Invalid resource ARN"));
            }
            validate_name(bucket)?;
            validate_name(index)?;
            Ok((bucket.to_owned(), Some(index.to_owned())))
        } else {
            if suffix.contains('/') {
                return Err(invalid("Invalid resource ARN"));
            }
            validate_name(suffix)?;
            Ok((suffix.to_owned(), None))
        }
    }

    fn bucket_selector(&self, input: &Value) -> ApiResult<String> {
        let name = optional_string(input, "vectorBucketName")?;
        let arn = optional_string(input, "vectorBucketArn")?;
        let value = match (name, arn) {
            (Some(name), None) => name.to_owned(),
            (None, Some(arn)) => arn
                .strip_prefix(&format!(
                    "arn:aws:s3vectors:{}:{}:bucket/",
                    self.config.region, self.config.account_id
                ))
                .filter(|s| !s.contains('/'))
                .ok_or_else(|| invalid("Bucket ARN must match configured region and account"))?
                .to_owned(),
            _ => return Err(invalid("Specify exactly one bucket name or ARN")),
        };
        validate_name(&value)?;
        Ok(value)
    }

    pub(super) fn index_selector(&self, input: &Value) -> ApiResult<(String, String)> {
        let arn = optional_string(input, "indexArn")?;
        let bucket = optional_string(input, "vectorBucketName")?;
        let name = optional_string(input, "indexName")?;
        let result = match (arn, bucket, name) {
            (Some(arn), None, None) => {
                let suffix = arn
                    .strip_prefix(&format!(
                        "arn:aws:s3vectors:{}:{}:bucket/",
                        self.config.region, self.config.account_id
                    ))
                    .ok_or_else(|| invalid("Index ARN must match configured region and account"))?;
                let (bucket, name) = suffix
                    .split_once("/index/")
                    .ok_or_else(|| invalid("Invalid index ARN"))?;
                (bucket.to_owned(), name.to_owned())
            }
            (None, Some(bucket), Some(name)) => (bucket.to_owned(), name.to_owned()),
            _ => {
                return Err(invalid(
                    "Specify indexArn or both vectorBucketName and indexName",
                ));
            }
        };
        validate_name(&result.0)?;
        validate_name(&result.1)?;
        Ok(result)
    }

    pub(super) async fn dispatch_s3vectors(
        &self,
        principal: &Principal,
        operation: &str,
        input: &Value,
        expected: Option<&str>,
        idempotency_key: Option<&str>,
        request_id: &str,
    ) -> ApiResult<(Value, Option<String>)> {
        let tenant = principal.tenant();
        if matches!(
            operation,
            "CreateVectorBucket"
                | "DeleteVectorBucket"
                | "CreateIndex"
                | "DeleteIndex"
                | "PutVectors"
                | "DeleteVectors"
                | "TagResource"
                | "UntagResource"
                | "PutVectorBucketPolicy"
                | "DeleteVectorBucketPolicy"
        ) {
            self.check_write_cell_placement(tenant)?;
        }
        match operation {
            "CreateVectorBucket" => Box::pin(self.create_vector_bucket(tenant, input)).await,
            "GetVectorBucket" => Box::pin(self.get_vector_bucket(tenant, input)).await,
            "CreateIndex" => Box::pin(self.create_index(tenant, input)).await,
            "GetIndex" => Box::pin(self.get_index(tenant, input)).await,
            "DeleteVectorBucket" => {
                Box::pin(self.delete_vector_bucket(tenant, input, expected)).await
            }
            "DeleteIndex" => Box::pin(self.delete_index(tenant, input, expected)).await,
            _ => Box::pin(self.execute_data_operation(
                principal,
                operation,
                input,
                idempotency_key,
                request_id,
            ))
            .await
            .map(|body| (body, None)),
        }
    }

    async fn create_vector_bucket(
        &self,
        tenant: &str,
        input: &Value,
    ) -> ApiResult<(Value, Option<String>)> {
        fields(input, &["vectorBucketName"])?;
        let name = string(input, "vectorBucketName")?;
        validate_name(name)?;
        let record = self.catalog.create_bucket(tenant, name).await?;
        Ok((
            json!({"vectorBucketArn": self.bucket_arn(&record.name)}),
            Some(record.id),
        ))
    }

    async fn get_vector_bucket(
        &self,
        tenant: &str,
        input: &Value,
    ) -> ApiResult<(Value, Option<String>)> {
        fields(input, &["vectorBucketName", "vectorBucketArn"])?;
        let bucket = self.bucket_selector(input)?;
        let record = self.catalog.get_bucket(tenant, &bucket).await?;
        Ok((
            json!({"vectorBucket": self.bucket_json(&record)}),
            Some(record.id),
        ))
    }

    async fn create_index(
        &self,
        tenant: &str,
        input: &Value,
    ) -> ApiResult<(Value, Option<String>)> {
        fields(
            input,
            &[
                "vectorBucketName",
                "vectorBucketArn",
                "indexName",
                "dataType",
                "dimension",
                "distanceMetric",
                "metadataConfiguration",
                "shard_count",
                "shard_routing",
            ],
        )?;
        let bucket = self.bucket_selector(input)?;
        let name = string(input, "indexName")?;
        validate_name(name)?;
        if string(input, "dataType")? != "float32" {
            return Err(invalid("Only float32 vector data is supported"));
        }
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: integer(input, "dimension")?,
            metric: match string(input, "distanceMetric")? {
                "euclidean" => Metric::Euclidean,
                "cosine" => Metric::Cosine,
                _ => return Err(invalid("Unsupported distance metric")),
            },
        };
        query::validate_schema(&schema)?;
        let shard_count = match optional_integer(input, "shard_count")? {
            Some(count) => s3v_format::sharding::validate_logical_shard_count(count)
                .map_err(|_| invalid(s3v_format::sharding::INVALID_LOGICAL_SHARD_COUNT_MESSAGE))?,
            None => self.default_index_shards,
        };
        let shard_routing = match optional_string(input, "shard_routing")? {
            None | Some("key_hash") => crate::catalog::ShardRouting::KeyHash,
            Some("hash_tag") => crate::catalog::ShardRouting::HashTag,
            Some(_) => return Err(invalid("Unsupported shard_routing")),
        };
        let non_filterable_keys = parse_non_filterable_metadata_keys(input)?;
        let record = if shard_count > 1 || shard_routing != crate::catalog::ShardRouting::KeyHash {
            self.catalog
                .create_sharded_index_with_routing(
                    tenant,
                    &bucket,
                    name,
                    &schema,
                    non_filterable_keys,
                    shard_count,
                    shard_routing,
                )
                .await?
        } else {
            self.catalog
                .create_index_with_metadata_config(
                    tenant,
                    &bucket,
                    name,
                    &schema,
                    non_filterable_keys,
                )
                .await?
        };
        self.invalidate_cached_index(tenant, &bucket, &record.name);
        Ok((
            json!({"indexArn": self.index_arn(&record.bucket, &record.name)}),
            Some(record.id.index),
        ))
    }

    async fn get_index(&self, tenant: &str, input: &Value) -> ApiResult<(Value, Option<String>)> {
        fields(input, &["vectorBucketName", "indexName", "indexArn"])?;
        let (bucket, name) = self.index_selector(input)?;
        let record = self.catalog.get_index(tenant, &bucket, &name).await?;
        Ok((
            json!({"index": self.index_json(&record)}),
            Some(record.id.index),
        ))
    }

    async fn delete_vector_bucket(
        &self,
        tenant: &str,
        input: &Value,
        expected: Option<&str>,
    ) -> ApiResult<(Value, Option<String>)> {
        fields(input, &["vectorBucketName", "vectorBucketArn"])?;
        let bucket = self.bucket_selector(input)?;
        let id = match expected {
            Some(id) => id.to_owned(),
            None => self.catalog.get_bucket(tenant, &bucket).await?.id,
        };
        self.catalog
            .guarded_delete_bucket(tenant, &bucket, &id)
            .await?;
        self.invalidate_cached_bucket(tenant, &bucket);
        Ok((json!({}), Some(id)))
    }

    async fn delete_index(
        &self,
        tenant: &str,
        input: &Value,
        expected: Option<&str>,
    ) -> ApiResult<(Value, Option<String>)> {
        fields(input, &["vectorBucketName", "indexName", "indexArn"])?;
        let (bucket, name) = self.index_selector(input)?;
        let existing_record = match expected {
            Some(id) => {
                let record = self
                    .catalog
                    .get_index_for_delete(tenant, &bucket, &name)
                    .await
                    .ok();
                (
                    IndexId {
                        tenant: tenant.into(),
                        index: id.into(),
                    },
                    record,
                )
            }
            None => {
                let record = self
                    .catalog
                    .get_index_for_delete(tenant, &bucket, &name)
                    .await?;
                (record.id.clone(), Some(record))
            }
        };
        let (id, existing_record) = existing_record;
        self.catalog
            .guarded_delete_index(tenant, &bucket, &name, &id)
            .await?;
        self.invalidate_cached_index(tenant, &bucket, &name);
        self.invalidate_cached_global_tree(tenant, &id.index);
        if let Some(record) = existing_record {
            for shard_id in record.effective_shards() {
                self.engine.evict_index_cache(shard_id);
            }
        } else {
            self.engine.evict_index_cache(&id);
        }
        Ok((json!({}), Some(id.index)))
    }

    async fn validate_resource(&self, tenant: &str, record: &IndexRecord) -> ApiResult<()> {
        let key = (
            tenant.to_owned(),
            record.bucket.clone(),
            record.name.clone(),
        );
        match self
            .strong_index_verify_coalescer
            .coalesce(&key, || async {
                self.catalog
                    .get_index(tenant, &record.bucket, &record.name)
                    .await
                    .map_err(catalog_error_for_s3vectors)
            })
            .await
        {
            Ok(current) if current.id == record.id && current.shard_ids == record.shard_ids => {
                Ok(())
            }
            Ok(_) => {
                self.invalidate_cached_index(tenant, &record.bucket, &record.name);
                Err(crate::catalog::CatalogError::NotFound.into())
            }
            Err(error @ (Error::AlreadyExists | Error::NotFound)) => {
                self.invalidate_cached_index(tenant, &record.bucket, &record.name);
                Err(Failure::from(error))
            }
            Err(error) => Err(Failure::from(error)),
        }
    }

    async fn read_vectors_for_record(
        &self,
        principal: &Principal,
        record: &IndexRecord,
        keys: &[String],
        stage: &mut VectorReadStage,
    ) -> crate::Result<BTreeMap<String, crate::model::VersionedDocument>> {
        if record.is_sharded() {
            super::sharded::get_vectors_sharded(&self.engine, principal, record, keys, stage).await
        } else {
            let snapshot = self
                .engine
                .read_vector_keys(principal, &record.id, keys, stage)
                .await?;
            Ok(snapshot.records)
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn query_vectors_for_record(
        &self,
        principal: &Principal,
        record: &IndexRecord,
        vector: &[f32],
        top_k: usize,
        filter: Option<&Filter>,
        skip_matched_records: bool,
        stage: &mut VectorReadStage,
    ) -> crate::Result<(
        Vec<query::SearchHit>,
        BTreeMap<String, crate::model::VersionedDocument>,
        u64,
    )> {
        if record.is_sharded() {
            s3v_query::snapshot::with_skip_matched_records(
                skip_matched_records,
                super::sharded::query_vectors_sharded(
                    self, principal, record, vector, top_k, filter, None, stage,
                )
                .boxed(),
            )
            .boxed()
            .await
        } else {
            let (result, records) = s3v_query::snapshot::with_skip_matched_records(
                skip_matched_records,
                self.engine
                    .query_vector_documents(principal, &record.id, vector, top_k, filter, stage)
                    .boxed(),
            )
            .boxed()
            .await?;
            let scanned = records.len().max(result.hits.len()) as u64;
            let owned_records = records
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            Ok((result.hits, owned_records, scanned))
        }
    }

    async fn execute_data_operation(
        &self,
        principal: &Principal,
        operation: &str,
        input: &Value,
        idempotency_key: Option<&str>,
        request_id: &str,
    ) -> ApiResult<Value> {
        let tenant = principal.tenant();
        match operation {
            "ListVectorBuckets" => Box::pin(self.list_vector_buckets(tenant, input)).await,
            "ListIndexes" => Box::pin(self.list_indexes(tenant, input)).await,
            "PutVectors" => {
                Box::pin(self.put_vectors(principal, operation, input, idempotency_key, request_id))
                    .await
            }
            "DeleteVectors" => {
                Box::pin(self.delete_vectors(
                    principal,
                    operation,
                    input,
                    idempotency_key,
                    request_id,
                ))
                .await
            }
            "GetVectors" => {
                Box::pin(self.get_vectors(principal, operation, input, request_id)).await
            }
            "QueryVectors" => {
                Box::pin(self.query_vectors(principal, operation, input, request_id)).await
            }
            "ListVectors" => Box::pin(self.list_vectors(principal, input, request_id)).await,
            "PutVectorBucketPolicy" => Box::pin(self.put_bucket_policy(tenant, input)).await,
            "GetVectorBucketPolicy" => Box::pin(self.get_bucket_policy(tenant, input)).await,
            "DeleteVectorBucketPolicy" => Box::pin(self.delete_bucket_policy(tenant, input)).await,
            "TagResource" => Box::pin(self.tag_resource(tenant, input)).await,
            "UntagResource" => Box::pin(self.untag_resource(tenant, input)).await,
            "ListTagsForResource" => Box::pin(self.list_tags_for_resource(tenant, input)).await,
            _ => Err(invalid(
                "Operation is unsupported by this compatibility profile",
            )),
        }
    }

    async fn list_vector_buckets(&self, tenant: &str, input: &Value) -> ApiResult<Value> {
        fields(input, &["maxResults", "nextToken", "prefix"])?;
        let request = list_request(input, 500)?;
        let page = self.catalog.list_buckets(tenant, request).await?;
        let mut response = json!({
            "vectorBuckets": page.items.iter().map(|r| self.bucket_json(r)).collect::<Vec<_>>()
        });
        if let Some(token) = page.next_token {
            response["nextToken"] = json!(token);
        }
        Ok(response)
    }

    async fn list_indexes(&self, tenant: &str, input: &Value) -> ApiResult<Value> {
        fields(
            input,
            &[
                "vectorBucketName",
                "vectorBucketArn",
                "maxResults",
                "nextToken",
                "prefix",
            ],
        )?;
        let bucket = self.bucket_selector(input)?;
        let request = list_request(input, 500)?;
        let page = self.catalog.list_indexes(tenant, &bucket, request).await?;
        let mut response = json!({
            "indexes": page.items.iter().map(|r| self.index_summary(r)).collect::<Vec<_>>()
        });
        if let Some(token) = page.next_token {
            response["nextToken"] = json!(token);
        }
        Ok(response)
    }

    async fn put_vectors(
        &self,
        principal: &Principal,
        operation: &str,
        input: &Value,
        idempotency_key: Option<&str>,
        request_id: &str,
    ) -> ApiResult<Value> {
        let tenant = principal.tenant();
        fields(
            input,
            &[
                "vectorBucketName",
                "indexName",
                "indexArn",
                "vectors",
                "clientToken",
            ],
        )?;
        let caller_token = resolve_caller_token(idempotency_key, input)?;
        let (bucket, name) = self.index_selector(input)?;
        let vectors = input
            .get("vectors")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid("vectors must be an array"))?;
        if vectors.is_empty() || vectors.len() > super::MAX_PUT_VECTORS_COUNT {
            return Err(invalid("PutVectors requires 1..=500 vectors"));
        }
        let mut mutations = Vec::with_capacity(vectors.len());
        let mut keys = BTreeSet::new();
        for vector in vectors {
            fields(vector, &["key", "data", "metadata"])?;
            let key = string(vector, "key")?;
            query::validate_key(key)?;
            if !keys.insert(key) {
                return Err(invalid("Duplicate vector key in batch"));
            }
            let data = vector_data(
                vector
                    .get("data")
                    .ok_or_else(|| invalid("Missing vector data"))?,
            )?;
            let metadata = metadata(vector.get("metadata"))?;
            mutations.push(Mutation::Upsert {
                document: Document {
                    key: key.into(),
                    vector: data,
                    metadata,
                    text: None,
                },
            });
        }
        super::fifo_put_trace::mark("vectors_parsed");
        let record = self.write_index(tenant, &bucket, &name).await?;
        super::fifo_put_trace::mark("catalog_resolved");
        let (write_id, fresh_server_id) =
            write_request_identity(&record.id, operation, caller_token, request_id);
        if record.is_sharded() {
            let (written_bytes, written_vectors) = super::sharded::write_mutations_sharded(
                self,
                principal,
                &record,
                &write_id,
                mutations,
                fresh_server_id,
                true,
            )
            .await?;
            self.record_usage(UsageEvent {
                event_id: deterministic_event_id(
                    &format!("{}:{}:{}", record.id.tenant, record.id.index, write_id),
                    "PutVectors",
                    0,
                ),
                timestamp_ms: self.now_ms(),
                tenant_id: record.id.tenant.clone(),
                index_id: Some(record.id.index.clone()),
                api_surface: SURFACE_S3VECTORS,
                operation: "PutVectors",
                status_code: 200,
                written_bytes,
                written_vectors,
                queried_bytes: 0,
                scanned_vectors: 0,
                lexical_docs_scored: 0,
                consistency: CONSISTENCY_STRONG,
                storage_logical_bytes: None,
            });
            return Ok(json!({}));
        }
        let chunks = plan_mutation_chunks(&record.schema, &mutations)?;
        super::fifo_put_trace::mark("mutations_validated");
        if chunks.len() == 1 {
            let (_, bytes) = chunks[0];
            let written_vectors = mutations.len() as u64;
            self.write(
                principal,
                &record.id,
                &write_id,
                mutations,
                Some(bytes),
                fresh_server_id,
            )
            .await?;
            self.record_usage(UsageEvent {
                event_id: deterministic_event_id(
                    &format!("{}:{}:{}", record.id.tenant, record.id.index, write_id),
                    "PutVectors",
                    0,
                ),
                timestamp_ms: self.now_ms(),
                tenant_id: record.id.tenant.clone(),
                index_id: Some(record.id.index.clone()),
                api_surface: SURFACE_S3VECTORS,
                operation: "PutVectors",
                status_code: 200,
                written_bytes: bytes as u64,
                written_vectors,
                queried_bytes: 0,
                scanned_vectors: 0,
                lexical_docs_scored: 0,
                consistency: CONSISTENCY_STRONG,
                storage_logical_bytes: None,
            });
            return Ok(json!({}));
        }
        for (chunk_idx, (range, bytes)) in chunks.into_iter().enumerate() {
            let chunk_write_id = chunk_request_id(&write_id, chunk_idx);
            let written_vectors = range.len() as u64;
            self.write(
                principal,
                &record.id,
                &chunk_write_id,
                mutations[range].to_vec(),
                Some(bytes),
                fresh_server_id,
            )
            .await?;
            self.record_usage(UsageEvent {
                event_id: deterministic_event_id(
                    &format!(
                        "{}:{}:{}",
                        record.id.tenant, record.id.index, chunk_write_id
                    ),
                    "PutVectors",
                    chunk_idx,
                ),
                timestamp_ms: self.now_ms(),
                tenant_id: record.id.tenant.clone(),
                index_id: Some(record.id.index.clone()),
                api_surface: SURFACE_S3VECTORS,
                operation: "PutVectors",
                status_code: 200,
                written_bytes: bytes as u64,
                written_vectors,
                queried_bytes: 0,
                scanned_vectors: 0,
                lexical_docs_scored: 0,
                consistency: CONSISTENCY_STRONG,
                storage_logical_bytes: None,
            });
        }
        Ok(json!({}))
    }

    async fn delete_vectors(
        &self,
        principal: &Principal,
        operation: &str,
        input: &Value,
        idempotency_key: Option<&str>,
        request_id: &str,
    ) -> ApiResult<Value> {
        let tenant = principal.tenant();
        fields(
            input,
            &[
                "vectorBucketName",
                "indexName",
                "indexArn",
                "keys",
                "clientToken",
            ],
        )?;
        let caller_token = resolve_caller_token(idempotency_key, input)?;
        let (bucket, name) = self.index_selector(input)?;
        let keys = keys(input, super::MAX_DELETE_VECTORS_COUNT)?;
        let record = self.write_index(tenant, &bucket, &name).await?;
        let (write_id, fresh_server_id) =
            write_request_identity(&record.id, operation, caller_token, request_id);
        if record.is_sharded() {
            let delete_mutations = keys
                .into_iter()
                .map(|key| Mutation::Delete { key })
                .collect();
            let (_, written_vectors) = super::sharded::write_mutations_sharded(
                self,
                principal,
                &record,
                &write_id,
                delete_mutations,
                fresh_server_id,
                false,
            )
            .await?;
            self.record_usage(UsageEvent {
                event_id: deterministic_event_id(
                    &format!("{}:{}:{}", record.id.tenant, record.id.index, write_id),
                    "DeleteVectors",
                    0,
                ),
                timestamp_ms: self.now_ms(),
                tenant_id: record.id.tenant.clone(),
                index_id: Some(record.id.index.clone()),
                api_surface: SURFACE_S3VECTORS,
                operation: "DeleteVectors",
                status_code: 200,
                written_bytes: 0,
                written_vectors,
                queried_bytes: 0,
                scanned_vectors: 0,
                lexical_docs_scored: 0,
                consistency: CONSISTENCY_STRONG,
                storage_logical_bytes: None,
            });
            return Ok(json!({}));
        }
        if keys.len() <= MAX_MUTATIONS {
            let written_vectors = keys.len() as u64;
            self.write(
                principal,
                &record.id,
                &write_id,
                keys.into_iter()
                    .map(|key| Mutation::Delete { key })
                    .collect(),
                None,
                fresh_server_id,
            )
            .await?;
            self.record_usage(UsageEvent {
                event_id: deterministic_event_id(
                    &format!("{}:{}:{}", record.id.tenant, record.id.index, write_id),
                    "DeleteVectors",
                    0,
                ),
                timestamp_ms: self.now_ms(),
                tenant_id: record.id.tenant.clone(),
                index_id: Some(record.id.index.clone()),
                api_surface: SURFACE_S3VECTORS,
                operation: "DeleteVectors",
                status_code: 200,
                written_bytes: 0,
                written_vectors,
                queried_bytes: 0,
                scanned_vectors: 0,
                lexical_docs_scored: 0,
                consistency: CONSISTENCY_STRONG,
                storage_logical_bytes: None,
            });
        } else {
            for (chunk_idx, chunk) in keys.chunks(MAX_MUTATIONS).enumerate() {
                let chunk_write_id = chunk_request_id(&write_id, chunk_idx);
                let written_vectors = chunk.len() as u64;
                self.write(
                    principal,
                    &record.id,
                    &chunk_write_id,
                    chunk
                        .iter()
                        .cloned()
                        .map(|key| Mutation::Delete { key })
                        .collect(),
                    None,
                    fresh_server_id,
                )
                .await?;
                self.record_usage(UsageEvent {
                    event_id: deterministic_event_id(
                        &format!(
                            "{}:{}:{}",
                            record.id.tenant, record.id.index, chunk_write_id
                        ),
                        "DeleteVectors",
                        chunk_idx,
                    ),
                    timestamp_ms: self.now_ms(),
                    tenant_id: record.id.tenant.clone(),
                    index_id: Some(record.id.index.clone()),
                    api_surface: SURFACE_S3VECTORS,
                    operation: "DeleteVectors",
                    status_code: 200,
                    written_bytes: 0,
                    written_vectors,
                    queried_bytes: 0,
                    scanned_vectors: 0,
                    lexical_docs_scored: 0,
                    consistency: CONSISTENCY_STRONG,
                    storage_logical_bytes: None,
                });
            }
        }
        Ok(json!({}))
    }

    async fn get_vectors(
        &self,
        principal: &Principal,
        operation: &str,
        input: &Value,
        request_id: &str,
    ) -> ApiResult<Value> {
        let tenant = principal.tenant();
        fields(
            input,
            &[
                "vectorBucketName",
                "indexName",
                "indexArn",
                "keys",
                "returnData",
                "returnMetadata",
            ],
        )?;
        let (bucket, name) = self.index_selector(input)?;
        let keys = keys(input, 100)?;
        let data = boolean(input, "returnData")?;
        let meta = boolean(input, "returnMetadata")?;
        let (mut record, cache_hit) = crate::read_trace::time(
            "catalog_lookup",
            self.lookup_read_index_with_hit(tenant, &bucket, &name),
        )
        .await
        .map_err(|failure| {
            read_catalog_failure(operation, request_id, "catalog_lookup", failure)
        })?;
        let mut stage = VectorReadStage::default();
        let records = if cache_hit {
            enum GetAttemptError {
                Read(Error),
                Catalog(Failure),
            }
            let read_fut = async {
                self.read_vectors_for_record(principal, &record, &keys, &mut stage)
                    .await
                    .map_err(GetAttemptError::Read)
            };
            let verify_fut = async {
                crate::read_trace::time(
                    "catalog_validation",
                    self.validate_resource(tenant, &record),
                )
                .await
                .map_err(GetAttemptError::Catalog)
            };
            match tokio::try_join!(read_fut, verify_fut) {
                Ok((records, ())) => records,
                Err(GetAttemptError::Read(error @ (Error::NotFound | Error::Corrupt(_)))) => {
                    let (fresh, changed) = crate::read_trace::time(
                        "catalog_lookup",
                        self.refresh_cached_read_index(tenant, &bucket, &name, &record),
                    )
                    .await
                    .map_err(|failure| {
                        read_catalog_failure(operation, request_id, "catalog_lookup", failure)
                    })?;
                    if matches!(error, Error::Corrupt(_)) && !changed {
                        return Err(read_failure(operation, request_id, stage.name(), error));
                    }
                    record = fresh;
                    self.read_vectors_for_record(principal, &record, &keys, &mut stage)
                        .await
                        .map_err(|error| read_failure(operation, request_id, stage.name(), error))?
                }
                Err(GetAttemptError::Read(error)) => {
                    return Err(read_failure(operation, request_id, stage.name(), error));
                }
                Err(GetAttemptError::Catalog(failure)) if failure.status == 404 => {
                    let (fresh, _) = crate::read_trace::time(
                        "catalog_lookup",
                        self.refresh_cached_read_index(tenant, &bucket, &name, &record),
                    )
                    .await
                    .map_err(|failure| {
                        read_catalog_failure(operation, request_id, "catalog_lookup", failure)
                    })?;
                    record = fresh;
                    self.read_vectors_for_record(principal, &record, &keys, &mut stage)
                        .await
                        .map_err(|error| read_failure(operation, request_id, stage.name(), error))?
                }
                Err(GetAttemptError::Catalog(failure)) => {
                    return Err(read_catalog_failure(
                        operation,
                        request_id,
                        "catalog_validation",
                        failure,
                    ));
                }
            }
        } else {
            self.read_vectors_for_record(principal, &record, &keys, &mut stage)
                .await
                .map_err(|error| read_failure(operation, request_id, stage.name(), error))?
        };
        let queried_bytes: u64 = keys
            .iter()
            .filter_map(|key| records.get(key))
            .map(|r| crate::quota::document_bytes(&r.document).unwrap_or(0))
            .sum();
        self.record_usage(UsageEvent {
            event_id: deterministic_event_id(
                &format!("{}:{}:{}", record.id.tenant, record.id.index, request_id),
                "GetVectors",
                0,
            ),
            timestamp_ms: self.now_ms(),
            tenant_id: record.id.tenant.clone(),
            index_id: Some(record.id.index.clone()),
            api_surface: SURFACE_S3VECTORS,
            operation: "GetVectors",
            status_code: 200,
            written_bytes: 0,
            written_vectors: 0,
            queried_bytes,
            scanned_vectors: keys.len() as u64,
            lexical_docs_scored: 0,
            consistency: CONSISTENCY_STRONG,
            storage_logical_bytes: None,
        });
        Ok(json!({
            "vectors": keys
                .iter()
                .filter_map(|key| records.get(key))
                .map(|r| project(&r.document, data, meta))
                .collect::<Vec<_>>()
        }))
    }

    async fn query_vectors(
        &self,
        principal: &Principal,
        operation: &str,
        input: &Value,
        request_id: &str,
    ) -> ApiResult<Value> {
        let tenant = principal.tenant();
        fields(
            input,
            &[
                "vectorBucketName",
                "indexName",
                "indexArn",
                "topK",
                "queryVector",
                "filter",
                "returnDistance",
                "returnMetadata",
                "queryMode",
            ],
        )?;
        let (bucket, name) = self.index_selector(input)?;
        let top_k = integer(input, "topK")?;
        if !(1..=query::MAX_TOP_K).contains(&top_k) {
            return Err(invalid("topK must be 1..100"));
        }
        if optional_string(input, "queryMode")?.is_some_and(|mode| mode != "ENHANCED") {
            return Err(invalid("Only ENHANCED pre-filter query mode is supported"));
        }
        let vector = vector_data(
            input
                .get("queryVector")
                .ok_or_else(|| invalid("Missing queryVector"))?,
        )?;
        let filter = input
            .get("filter")
            .map(|value| aws_filter(value, 1, &mut 0))
            .transpose()?;
        let distance = boolean(input, "returnDistance")?;
        let meta = boolean(input, "returnMetadata")?;
        let (mut record, cache_hit) = crate::read_trace::time(
            "catalog_lookup",
            self.lookup_read_index_with_hit(tenant, &bucket, &name),
        )
        .await
        .map_err(|failure| {
            read_catalog_failure(operation, request_id, "catalog_lookup", failure)
        })?;
        if let Some(ref filter) = filter
            && !record.non_filterable_metadata_keys.is_empty()
            && filter_uses_non_filterable(filter, &record.non_filterable_metadata_keys)
        {
            return Err(invalid("Filter references a non-filterable metadata key"));
        }
        let mut stage = VectorReadStage::default();
        let (hits, records, scanned_vectors) = if cache_hit {
            enum QueryAttemptError {
                Read(Error),
                Catalog(Failure),
            }
            let query_fut = async {
                self.query_vectors_for_record(
                    principal,
                    &record,
                    &vector,
                    top_k,
                    filter.as_ref(),
                    !meta,
                    &mut stage,
                )
                .await
                .map_err(QueryAttemptError::Read)
            };
            let verify_fut = async {
                crate::read_trace::time(
                    "catalog_validation",
                    self.validate_resource(tenant, &record),
                )
                .await
                .map_err(QueryAttemptError::Catalog)
            };
            match tokio::try_join!(query_fut, verify_fut) {
                Ok((found, ())) => found,
                Err(QueryAttemptError::Read(error @ (Error::NotFound | Error::Corrupt(_)))) => {
                    let (fresh, changed) = crate::read_trace::time(
                        "catalog_lookup",
                        self.refresh_cached_read_index(tenant, &bucket, &name, &record),
                    )
                    .await
                    .map_err(|failure| {
                        read_catalog_failure(operation, request_id, "catalog_lookup", failure)
                    })?;
                    if matches!(error, Error::Corrupt(_)) && !changed {
                        return Err(read_failure(operation, request_id, stage.name(), error));
                    }
                    record = fresh;
                    if let Some(ref filter) = filter
                        && !record.non_filterable_metadata_keys.is_empty()
                        && filter_uses_non_filterable(filter, &record.non_filterable_metadata_keys)
                    {
                        return Err(invalid("Filter references a non-filterable metadata key"));
                    }
                    self.query_vectors_for_record(
                        principal,
                        &record,
                        &vector,
                        top_k,
                        filter.as_ref(),
                        !meta,
                        &mut stage,
                    )
                    .await
                    .map_err(|error| read_failure(operation, request_id, stage.name(), error))?
                }
                Err(QueryAttemptError::Read(error)) => {
                    return Err(read_failure(operation, request_id, stage.name(), error));
                }
                Err(QueryAttemptError::Catalog(failure)) if failure.status == 404 => {
                    let (fresh, _) = crate::read_trace::time(
                        "catalog_lookup",
                        self.refresh_cached_read_index(tenant, &bucket, &name, &record),
                    )
                    .await
                    .map_err(|failure| {
                        read_catalog_failure(operation, request_id, "catalog_lookup", failure)
                    })?;
                    record = fresh;
                    if let Some(ref filter) = filter
                        && !record.non_filterable_metadata_keys.is_empty()
                        && filter_uses_non_filterable(filter, &record.non_filterable_metadata_keys)
                    {
                        return Err(invalid("Filter references a non-filterable metadata key"));
                    }
                    self.query_vectors_for_record(
                        principal,
                        &record,
                        &vector,
                        top_k,
                        filter.as_ref(),
                        !meta,
                        &mut stage,
                    )
                    .await
                    .map_err(|error| read_failure(operation, request_id, stage.name(), error))?
                }
                Err(QueryAttemptError::Catalog(failure)) => {
                    return Err(read_catalog_failure(
                        operation,
                        request_id,
                        "catalog_validation",
                        failure,
                    ));
                }
            }
        } else {
            self.query_vectors_for_record(
                principal,
                &record,
                &vector,
                top_k,
                filter.as_ref(),
                !meta,
                &mut stage,
            )
            .await
            .map_err(|error| read_failure(operation, request_id, stage.name(), error))?
        };
        let mut returned_bytes = 0u64;
        let mut vectors = Vec::with_capacity(hits.len());
        for hit in hits {
            if let Some(record) = records.get(&hit.key) {
                returned_bytes = returned_bytes
                    .saturating_add(crate::quota::document_bytes(&record.document).unwrap_or(0));
            }
            let mut value = json!({"key": hit.key});
            if distance {
                let distance = hit.distance as f32;
                if !distance.is_finite() {
                    return Err(invalid("Computed distance exceeds float32 response range"));
                }
                value["distance"] = json!(distance);
            }
            if meta {
                let document = records
                    .get(&hit.key)
                    .ok_or_else(|| Failure::from(Error::Corrupt("query member missing".into())))?;
                value["metadata"] = json!(document.document.metadata);
            }
            vectors.push(value);
        }
        let queried_bytes = (vector.len() as u64)
            .saturating_mul(4)
            .saturating_add(returned_bytes);
        self.record_usage(UsageEvent {
            event_id: deterministic_event_id(
                &format!("{}:{}:{}", record.id.tenant, record.id.index, request_id),
                "QueryVectors",
                0,
            ),
            timestamp_ms: self.now_ms(),
            tenant_id: record.id.tenant.clone(),
            index_id: Some(record.id.index.clone()),
            api_surface: SURFACE_S3VECTORS,
            operation: "QueryVectors",
            status_code: 200,
            written_bytes: 0,
            written_vectors: 0,
            queried_bytes,
            scanned_vectors,
            lexical_docs_scored: 0,
            consistency: CONSISTENCY_STRONG,
            storage_logical_bytes: None,
        });
        Ok(json!({
            "vectors": vectors,
            "distanceMetric": metric(record.schema.metric)
        }))
    }

    async fn put_bucket_policy(&self, tenant: &str, input: &Value) -> ApiResult<Value> {
        fields(input, &["vectorBucketName", "vectorBucketArn", "policy"])?;
        let bucket = self.bucket_selector(input)?;
        let policy = string(input, "policy")?;
        self.catalog
            .put_bucket_policy(tenant, &bucket, policy.to_owned())
            .await?;
        Ok(json!({}))
    }

    async fn get_bucket_policy(&self, tenant: &str, input: &Value) -> ApiResult<Value> {
        fields(input, &["vectorBucketName", "vectorBucketArn"])?;
        let bucket = self.bucket_selector(input)?;
        let policy = self
            .catalog
            .get_bucket_policy(tenant, &bucket)
            .await?
            .ok_or_else(|| Failure::from(crate::catalog::CatalogError::NotFound))?;
        Ok(json!({"policy": policy}))
    }

    async fn delete_bucket_policy(&self, tenant: &str, input: &Value) -> ApiResult<Value> {
        fields(input, &["vectorBucketName", "vectorBucketArn"])?;
        let bucket = self.bucket_selector(input)?;
        self.catalog.delete_bucket_policy(tenant, &bucket).await?;
        Ok(json!({}))
    }

    async fn tag_resource(&self, tenant: &str, input: &Value) -> ApiResult<Value> {
        fields(input, &["resourceArn", "tags"])?;
        let arn = string(input, "resourceArn")?;
        let (bucket, index) = self.parse_resource_arn(arn)?;
        let tags_obj = input
            .get("tags")
            .and_then(Value::as_object)
            .ok_or_else(|| invalid("tags must be a JSON object"))?;
        if tags_obj.is_empty() || tags_obj.len() > crate::catalog::MAX_RESOURCE_TAGS {
            return Err(invalid("tags must contain 1..=50 entries"));
        }
        let mut tags = BTreeMap::new();
        for (key, value) in tags_obj {
            let val = value
                .as_str()
                .ok_or_else(|| invalid("Tag values must be strings"))?;
            tags.insert(key.clone(), val.to_owned());
        }
        let target = match index.as_deref() {
            Some(index) => crate::catalog::TagTarget::Index {
                bucket: &bucket,
                index,
            },
            None => crate::catalog::TagTarget::Bucket(&bucket),
        };
        self.catalog.tag_resource(tenant, target, tags).await?;
        Ok(json!({}))
    }

    async fn untag_resource(&self, tenant: &str, input: &Value) -> ApiResult<Value> {
        fields(input, &["resourceArn", "tagKeys"])?;
        let arn = string(input, "resourceArn")?;
        let (bucket, index) = self.parse_resource_arn(arn)?;
        let keys_array = input
            .get("tagKeys")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid("tagKeys must be a JSON array"))?;
        if keys_array.is_empty() || keys_array.len() > crate::catalog::MAX_RESOURCE_TAGS {
            return Err(invalid("tagKeys must contain 1..=50 entries"));
        }
        let mut tag_keys = Vec::with_capacity(keys_array.len());
        for key in keys_array {
            let k = key
                .as_str()
                .ok_or_else(|| invalid("Tag keys must be strings"))?;
            tag_keys.push(k.to_owned());
        }
        let target = match index.as_deref() {
            Some(index) => crate::catalog::TagTarget::Index {
                bucket: &bucket,
                index,
            },
            None => crate::catalog::TagTarget::Bucket(&bucket),
        };
        self.catalog
            .untag_resource(tenant, target, &tag_keys)
            .await?;
        Ok(json!({}))
    }

    async fn list_tags_for_resource(&self, tenant: &str, input: &Value) -> ApiResult<Value> {
        fields(input, &["resourceArn"])?;
        let arn = string(input, "resourceArn")?;
        let (bucket, index) = self.parse_resource_arn(arn)?;
        let target = match index.as_deref() {
            Some(index) => crate::catalog::TagTarget::Index {
                bucket: &bucket,
                index,
            },
            None => crate::catalog::TagTarget::Bucket(&bucket),
        };
        let tags = self.catalog.list_tags_for_resource(tenant, target).await?;
        Ok(json!({"tags": tags}))
    }

    async fn list_vectors(
        &self,
        principal: &Principal,
        input: &Value,
        request_id: &str,
    ) -> ApiResult<Value> {
        fields(
            input,
            &[
                "vectorBucketName",
                "indexName",
                "indexArn",
                "maxResults",
                "nextToken",
                "returnData",
                "returnMetadata",
                "segmentCount",
                "segmentIndex",
            ],
        )?;
        let (bucket, name) = self.index_selector(input)?;
        let max_results = optional_integer(input, "maxResults")?.unwrap_or(256);
        if !(1..=256).contains(&max_results) {
            return Err(invalid("maxResults must be 1..256 for vectors"));
        }
        let data = boolean(input, "returnData")?;
        let meta = boolean(input, "returnMetadata")?;
        let (segment_count, segment_index) = parse_segments(input)?;
        let token = optional_string(input, "nextToken")?;
        if token.is_some_and(|token| token.len() > MAX_PAGE_TOKEN_BYTES) {
            return Err(invalid("Invalid pagination token"));
        }
        let record = self
            .catalog
            .get_index(principal.tenant(), &bucket, &name)
            .await?;
        let page = if let Some(token) = token {
            let payload = self.decode_page_token(token)?;
            if payload.t != principal.tenant()
                || payload.i != record.id.index
                || payload.d != data
                || payload.m != meta
                || payload.r != max_results
                || payload.sharded != record.is_sharded()
                || payload.segment_count != segment_count
                || payload.segment_index != segment_index
            {
                return Err(invalid(
                    "Pagination token does not match request scope or flags",
                ));
            }
            if payload.k.is_empty() {
                return Err(invalid("Invalid pagination token"));
            }
            query::validate_key(&payload.k)?;
            let now_ms = self.now_ms();
            if now_ms >= payload.e {
                return Err(invalid("Pagination token expired or server restarted"));
            }
            let expires = tokio::time::Instant::now() + Duration::from_millis(payload.e - now_ms);
            self.validate_resource(principal.tenant(), &record).await?;
            let response = tokio::time::timeout_at(expires, async {
                let response = if payload.sharded {
                    self.sharded_vector_page(
                        principal,
                        &record,
                        &payload.k,
                        payload.r,
                        payload.d,
                        payload.m,
                        payload.e,
                        payload.segment_count,
                        payload.segment_index,
                    )
                    .await
                } else {
                    self.vector_page_from_cut(
                        principal,
                        &record.id,
                        &payload.c,
                        &payload.k,
                        payload.r,
                        payload.d,
                        payload.m,
                        payload.e,
                        payload.segment_count,
                        payload.segment_index,
                    )
                    .await
                };
                self.validate_resource(principal.tenant(), &record).await?;
                response
            })
            .await;
            match response {
                Ok(result) if tokio::time::Instant::now() < expires => result?,
                _ => return Err(invalid("Pagination token expired or server restarted")),
            }
        } else {
            let expires = tokio::time::Instant::now() + PAGE_TTL;
            let result = tokio::time::timeout_at(
                expires,
                self.first_vector_page(
                    principal,
                    &record,
                    max_results,
                    data,
                    meta,
                    segment_count,
                    segment_index,
                ),
            )
            .await;
            match result {
                Ok(response) if tokio::time::Instant::now() < expires => response?,
                _ => return Err(unavailable()),
            }
        };
        let scanned_vectors = page["vectors"].as_array().map_or(0, Vec::len) as u64;
        let queried_bytes = serde_json::to_vec(&page).map_or(0, |bytes| bytes.len() as u64);
        self.record_usage(UsageEvent {
            event_id: deterministic_event_id(
                &format!("{}:{}:{}", record.id.tenant, record.id.index, request_id),
                "ListVectors",
                0,
            ),
            timestamp_ms: self.now_ms(),
            tenant_id: record.id.tenant.clone(),
            index_id: Some(record.id.index.clone()),
            api_surface: SURFACE_S3VECTORS,
            operation: "ListVectors",
            status_code: 200,
            written_bytes: 0,
            written_vectors: 0,
            queried_bytes,
            scanned_vectors,
            lexical_docs_scored: 0,
            consistency: CONSISTENCY_STRONG,
            storage_logical_bytes: None,
        });
        Ok(page)
    }

    #[allow(clippy::too_many_arguments)]
    async fn first_vector_page(
        &self,
        principal: &Principal,
        record: &IndexRecord,
        max_results: usize,
        data: bool,
        meta: bool,
        segment_count: Option<u32>,
        segment_index: Option<u32>,
    ) -> ApiResult<Value> {
        let expires_ms = self
            .now_ms()
            .saturating_add(u64::try_from(PAGE_TTL.as_millis()).unwrap_or(u64::MAX));
        if record.is_sharded() {
            let response = self
                .sharded_vector_page(
                    principal,
                    record,
                    "",
                    max_results,
                    data,
                    meta,
                    expires_ms,
                    segment_count,
                    segment_index,
                )
                .await;
            self.validate_resource(principal.tenant(), record).await?;
            return response;
        }
        let mut cut = self
            .engine
            .select_list_snapshot(principal, &record.id)
            .await?;
        // Stateless page continuations rely on manifest + retained WAL only.
        cut.slot_cut = None;
        let response = self
            .vector_page_from_cut(
                principal,
                &record.id,
                &cut,
                "",
                max_results,
                data,
                meta,
                expires_ms,
                segment_count,
                segment_index,
            )
            .await;
        self.validate_resource(principal.tenant(), record).await?;
        response
    }

    #[allow(clippy::too_many_arguments)]
    async fn sharded_vector_page(
        &self,
        principal: &Principal,
        record: &IndexRecord,
        after_key: &str,
        max_results: usize,
        return_data: bool,
        return_metadata: bool,
        expires_ms: u64,
        segment_count: Option<u32>,
        segment_index: Option<u32>,
    ) -> ApiResult<Value> {
        if !after_key.is_empty() {
            query::validate_key(after_key)?;
        }
        let (matched, has_more) = super::sharded::list_vectors_sharded(
            &self.engine,
            principal,
            record,
            after_key,
            max_results,
            segment_count,
            segment_index,
        )
        .await?;
        let vectors = matched
            .iter()
            .map(|r| project(&r.document, return_data, return_metadata))
            .collect::<Vec<_>>();
        let end = page_end(&vectors, max_results)?;
        let truncated_by_bytes = end < vectors.len();
        let mut response = json!({ "vectors": &vectors[..end] });
        if has_more || truncated_by_bytes {
            let empty_cut = Snapshot {
                schema: record.schema.clone(),
                cursor: 0,
                wal_floor: 0,
                manifest: None,
                slot_cut: None,
                wal: Vec::new(),
            };
            let next_token = self.encode_page_token(&PageTokenPayload {
                v: 1,
                t: record.id.tenant.clone(),
                i: record.id.index.clone(),
                d: return_data,
                m: return_metadata,
                r: max_results,
                e: expires_ms,
                k: matched[end - 1].document.key.clone(),
                c: empty_cut,
                sharded: true,
                segment_count,
                segment_index,
            })?;
            response["nextToken"] = json!(next_token);
        }
        Ok(response)
    }

    #[allow(clippy::too_many_arguments)]
    async fn vector_page_from_cut(
        &self,
        principal: &Principal,
        id: &IndexId,
        cut: &Snapshot,
        cursor: &str,
        max_results: usize,
        return_data: bool,
        return_metadata: bool,
        expires_ms: u64,
        segment_count: Option<u32>,
        segment_index: Option<u32>,
    ) -> ApiResult<Value> {
        if !cursor.is_empty() {
            query::validate_key(cursor)?;
        }
        let matched = match (segment_count, segment_index) {
            (None, None) => {
                self.engine
                    .read_vector_page(principal, id, cut, cursor, max_results + 1)
                    .await?
            }
            (Some(count), Some(index)) => {
                let batch_limit = (max_results + 1)
                    .saturating_mul(count as usize)
                    .clamp(max_results + 1, 512);
                let mut scan_cursor = cursor.to_owned();
                let mut collected = Vec::with_capacity(max_results + 1);
                loop {
                    let batch = self
                        .engine
                        .read_vector_page(principal, id, cut, &scan_cursor, batch_limit)
                        .await?;
                    let batch_len = batch.len();
                    let next_cursor = batch.last().map(|r| r.document.key.clone());
                    for record in batch {
                        if key_in_segment(&record.document.key, count, index) {
                            collected.push(record);
                            if collected.len() > max_results {
                                break;
                            }
                        }
                    }
                    if collected.len() > max_results || batch_len < batch_limit {
                        break;
                    }
                    let Some(next) = next_cursor else {
                        break;
                    };
                    scan_cursor = next;
                }
                collected
            }
            _ => {
                return Err(invalid(
                    "segmentCount and segmentIndex must both be specified together",
                ));
            }
        };
        let vectors = matched
            .iter()
            .map(|r| project(&r.document, return_data, return_metadata))
            .collect::<Vec<_>>();
        let end = page_end(&vectors, max_results)?;
        let mut response = json!({"vectors": &vectors[..end]});
        if end < vectors.len() {
            let next_token = self.encode_page_token(&PageTokenPayload {
                v: 1,
                t: id.tenant.clone(),
                i: id.index.clone(),
                d: return_data,
                m: return_metadata,
                r: max_results,
                e: expires_ms,
                k: matched[end - 1].document.key.clone(),
                c: cut.clone(),
                sharded: false,
                segment_count,
                segment_index,
            })?;
            response["nextToken"] = json!(next_token);
        }
        Ok(response)
    }
}

fn parse_segments(input: &Value) -> ApiResult<(Option<u32>, Option<u32>)> {
    match (
        optional_integer(input, "segmentCount")?,
        optional_integer(input, "segmentIndex")?,
    ) {
        (None, None) => Ok((None, None)),
        (Some(count), Some(index)) => {
            if !(1..=16).contains(&count) {
                return Err(invalid("segmentCount must be 1..=16"));
            }
            if index >= count {
                return Err(invalid("segmentIndex must be less than segmentCount"));
            }
            Ok((Some(count as u32), Some(index as u32)))
        }
        _ => Err(invalid(
            "segmentCount and segmentIndex must both be specified together",
        )),
    }
}

pub(super) fn key_in_segment(key: &str, segment_count: u32, segment_index: u32) -> bool {
    let digest = Sha256::digest(key.as_bytes());
    let hash = u64::from_le_bytes(digest[..8].try_into().expect("8-byte digest slice"));
    hash % u64::from(segment_count) == u64::from(segment_index)
}

fn metric(metric: Metric) -> &'static str {
    match metric {
        Metric::Euclidean => "euclidean",
        Metric::Cosine => "cosine",
    }
}

fn validate_name(name: &str) -> ApiResult<()> {
    if !(3..=63).contains(&name.len())
        || !name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'.')
        || !name.as_bytes()[0].is_ascii_alphanumeric()
        || !name.as_bytes()[name.len() - 1].is_ascii_alphanumeric()
    {
        return Err(invalid(
            "Resource names require 3..63 lowercase letters, digits, '-' or '.' with alphanumeric ends",
        ));
    }
    Ok(())
}

fn fields(input: &Value, allowed: &[&str]) -> ApiResult<()> {
    let object = input
        .as_object()
        .ok_or_else(|| invalid("Expected JSON object"))?;
    if object.keys().any(|key| !allowed.contains(&key.as_str())) {
        return Err(invalid("Unsupported request field"));
    }
    Ok(())
}

fn string<'a>(input: &'a Value, key: &str) -> ApiResult<&'a str> {
    input
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("Missing or invalid string field"))
}

fn optional_string<'a>(input: &'a Value, key: &str) -> ApiResult<Option<&'a str>> {
    input
        .get(key)
        .map(|value| {
            value
                .as_str()
                .ok_or_else(|| invalid("Invalid string field"))
        })
        .transpose()
}

fn integer(input: &Value, key: &str) -> ApiResult<usize> {
    optional_integer(input, key)?.ok_or_else(|| invalid("Missing integer field"))
}

fn optional_integer(input: &Value, key: &str) -> ApiResult<Option<usize>> {
    input
        .get(key)
        .map(|value| {
            value
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| invalid("Invalid nonnegative integer field"))
        })
        .transpose()
}

fn boolean(input: &Value, key: &str) -> ApiResult<bool> {
    input
        .get(key)
        .map(|value| {
            value
                .as_bool()
                .ok_or_else(|| invalid("Invalid boolean field"))
        })
        .transpose()
        .map(|value| value.unwrap_or(false))
}

fn list_request(input: &Value, limit: usize) -> ApiResult<ListRequest<'_>> {
    let max_results = optional_integer(input, "maxResults")?.unwrap_or(100);
    if !(1..=limit).contains(&max_results) {
        return Err(invalid("Invalid maxResults"));
    }
    let prefix = optional_string(input, "prefix")?.unwrap_or("");
    let next_token = optional_string(input, "nextToken")?;
    if prefix.len() > 63 || next_token.is_some_and(|token| token.len() > 4096) {
        return Err(invalid("Prefix or pagination token exceeds limit"));
    }
    Ok(ListRequest {
        prefix,
        max_results,
        next_token,
    })
}

fn vector_data(input: &Value) -> ApiResult<Vec<f32>> {
    fields(input, &["float32"])?;
    let array = input
        .get("float32")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("Vector data requires float32 array"))?;
    if array.is_empty() || array.len() > query::MAX_DIMENSION {
        return Err(invalid("Vector dimension must be 1..4096"));
    }
    array
        .iter()
        .map(|value| {
            value
                .as_f64()
                .filter(|v| v.is_finite())
                .map(|v| v as f32)
                .filter(|v| v.is_finite())
                .ok_or_else(|| invalid("Vectors require finite float32 numbers"))
        })
        .collect()
}

fn metadata(input: Option<&Value>) -> ApiResult<BTreeMap<String, Value>> {
    let Some(input) = input else {
        return Ok(BTreeMap::new());
    };
    let object = input
        .as_object()
        .ok_or_else(|| invalid("Metadata must be an object"))?;
    if object.len() > query::MAX_METADATA_FIELDS
        || serde_json::to_vec(input)
            .map_err(|_| invalid("Invalid metadata"))?
            .len()
            > 2048
    {
        return Err(invalid(
            "Metadata exceeds profile's 32 fields or 2 KiB filterable limit",
        ));
    }
    let mut result = BTreeMap::new();
    for (key, value) in object {
        query::validate_key(key)?;
        if !matches!(value, Value::String(_) | Value::Number(_) | Value::Bool(_)) {
            return Err(invalid(
                "Metadata supports only string, number and boolean values",
            ));
        }
        result.insert(key.clone(), value.clone());
    }
    Ok(result)
}

fn keys(input: &Value, limit: usize) -> ApiResult<Vec<String>> {
    let array = input
        .get("keys")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("keys must be an array"))?;
    if array.is_empty() || array.len() > limit {
        return Err(invalid("Keys batch exceeds supported limit"));
    }
    let mut unique = BTreeSet::new();
    let mut keys = Vec::with_capacity(array.len());
    for value in array {
        let key = value
            .as_str()
            .ok_or_else(|| invalid("Keys must be strings"))?;
        query::validate_key(key)?;
        if !unique.insert(key) {
            return Err(invalid("Duplicate vector key in batch"));
        }
        keys.push(key.into());
    }
    Ok(keys)
}

fn project(document: &Document, data: bool, metadata: bool) -> Value {
    let mut value = json!({"key": document.key});
    if data {
        value["data"] = json!({"float32": document.vector});
    }
    if metadata {
        value["metadata"] = json!(document.metadata);
    }
    value
}

fn validate_scalar_value(value: &Value) -> ApiResult<()> {
    match value {
        Value::String(text) if text.len() <= query::MAX_METADATA_BYTES => Ok(()),
        Value::Number(num) if num.as_f64().is_some_and(f64::is_finite) => Ok(()),
        Value::Bool(_) => Ok(()),
        _ => Err(invalid(
            "Filter requires finite string, number, or boolean scalar",
        )),
    }
}

fn validate_numeric_value(value: &Value) -> ApiResult<serde_json::Number> {
    match value {
        Value::Number(num) if num.as_f64().is_some_and(f64::is_finite) => Ok(num.clone()),
        _ => Err(invalid("Numeric range filter requires finite number")),
    }
}

fn validate_scalar_list(value: &Value) -> ApiResult<Vec<Value>> {
    let array = value
        .as_array()
        .filter(|arr| !arr.is_empty() && arr.len() <= s3v_filter::MAX_FILTER_LIST_LEN)
        .ok_or_else(|| invalid("Set filter requires 1..=64 scalars"))?;
    for item in array {
        validate_scalar_value(item)?;
    }
    Ok(array.clone())
}

pub(super) fn parse_filter_value(input: &Value) -> super::ApiResult<Filter> {
    aws_filter(input, 0, &mut 0)
}

fn aws_filter(input: &Value, depth: usize, nodes: &mut usize) -> ApiResult<Filter> {
    *nodes += 1;
    if depth > query::MAX_FILTER_DEPTH || *nodes > query::MAX_FILTER_NODES {
        return Err(invalid("Filter depth or node limit exceeded"));
    }
    let object = input
        .as_object()
        .filter(|object| !object.is_empty())
        .ok_or_else(|| invalid("Filter must be a nonempty object"))?;
    let mut filters = Vec::new();
    for (field, value) in object {
        if matches!(field.as_str(), "$and" | "$or") {
            let array = value
                .as_array()
                .filter(|a| !a.is_empty())
                .ok_or_else(|| invalid("Logical filter requires nonempty array"))?;
            if array.len() > query::MAX_FILTER_NODES {
                return Err(invalid("Too many filter nodes"));
            }
            let nested = array
                .iter()
                .map(|v| aws_filter(v, depth + 1, nodes))
                .collect::<ApiResult<Vec<_>>>()?;
            filters.push(if field == "$and" {
                Filter::And { filters: nested }
            } else {
                Filter::Or { filters: nested }
            });
        } else if field.starts_with('$') {
            return Err(invalid("Unsupported metadata filter operator"));
        } else {
            query::validate_key(field)?;
            if let Some(operators) = value.as_object() {
                if operators.is_empty() {
                    return Err(invalid("Filter operator object must be nonempty"));
                }
                *nodes += operators.len().saturating_sub(1);
                if *nodes > query::MAX_FILTER_NODES {
                    return Err(invalid("Filter depth or node limit exceeded"));
                }
                for (op, op_value) in operators {
                    let parsed = match op.as_str() {
                        "$eq" => {
                            validate_scalar_value(op_value)?;
                            if let Value::Number(num) = op_value {
                                Filter::NumericEq {
                                    field: field.clone(),
                                    value: num.clone(),
                                }
                            } else {
                                Filter::Eq {
                                    field: field.clone(),
                                    value: op_value.clone(),
                                }
                            }
                        }
                        "$ne" => {
                            validate_scalar_value(op_value)?;
                            if let Value::Number(num) = op_value {
                                Filter::NumericNe {
                                    field: field.clone(),
                                    value: num.clone(),
                                }
                            } else {
                                Filter::Ne {
                                    field: field.clone(),
                                    value: op_value.clone(),
                                }
                            }
                        }
                        "$gt" => Filter::Gt {
                            field: field.clone(),
                            value: validate_numeric_value(op_value)?,
                        },
                        "$gte" => Filter::Gte {
                            field: field.clone(),
                            value: validate_numeric_value(op_value)?,
                        },
                        "$lt" => Filter::Lt {
                            field: field.clone(),
                            value: validate_numeric_value(op_value)?,
                        },
                        "$lte" => Filter::Lte {
                            field: field.clone(),
                            value: validate_numeric_value(op_value)?,
                        },
                        "$in" => Filter::In {
                            field: field.clone(),
                            values: validate_scalar_list(op_value)?,
                        },
                        "$nin" => Filter::Nin {
                            field: field.clone(),
                            values: validate_scalar_list(op_value)?,
                        },
                        "$exists" => {
                            let exists = op_value
                                .as_bool()
                                .ok_or_else(|| invalid("$exists filter requires boolean"))?;
                            Filter::Exists {
                                field: field.clone(),
                                exists,
                            }
                        }
                        _ => return Err(invalid("Unsupported metadata filter operator")),
                    };
                    filters.push(parsed);
                }
            } else {
                validate_scalar_value(value)?;
                filters.push(if let Value::Number(num) = value {
                    Filter::NumericEq {
                        field: field.clone(),
                        value: num.clone(),
                    }
                } else {
                    Filter::Eq {
                        field: field.clone(),
                        value: value.clone(),
                    }
                });
            }
        }
    }
    let filter = if filters.len() == 1 {
        filters.remove(0)
    } else {
        Filter::And { filters }
    };
    query::validate_filter(&filter)?;
    Ok(filter)
}

const SLOT_FRAMING_HEADROOM_BYTES: usize = 16 * 1024;
// Reserve 16 KiB inside MAX_SLOT_PAYLOAD_BYTES (1 MiB) for SlotPlan + WalBatch framing.
pub(super) const MAX_CHUNK_MUTATION_BYTES: usize =
    crate::model::MAX_BATCH_BYTES - SLOT_FRAMING_HEADROOM_BYTES;

fn validated_slot_chunk_bytes(schema: &IndexSchema, slice: &[Mutation]) -> crate::Result<usize> {
    let bytes = query::validated_mutation_bytes(schema, slice)?;
    if bytes > MAX_CHUNK_MUTATION_BYTES {
        return Err(Error::Invalid(
            "single document exceeds WAL slot payload limit".into(),
        ));
    }
    Ok(bytes)
}

pub(super) fn next_mutation_chunk(
    schema: &IndexSchema,
    mutations: &[Mutation],
    start: usize,
) -> crate::Result<(usize, usize)> {
    if start >= mutations.len() {
        return Err(Error::Invalid("invalid mutation chunk start".into()));
    }
    let max_end = (start + MAX_MUTATIONS).min(mutations.len());
    if let Ok(bytes) = validated_slot_chunk_bytes(schema, &mutations[start..max_end]) {
        return Ok((max_end, bytes));
    }
    let mut low = start + 1;
    let mut high = max_end;
    let mut best = (
        low,
        validated_slot_chunk_bytes(schema, &mutations[start..low])?,
    );
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        if let Ok(bytes) = validated_slot_chunk_bytes(schema, &mutations[start..mid]) {
            best = (mid, bytes);
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    Ok(best)
}

pub(super) fn plan_mutation_chunks(
    schema: &IndexSchema,
    mutations: &[Mutation],
) -> crate::Result<Vec<(std::ops::Range<usize>, usize)>> {
    if mutations.len() <= MAX_MUTATIONS
        && let Ok(bytes) = validated_slot_chunk_bytes(schema, mutations)
    {
        return Ok(vec![(0..mutations.len(), bytes)]);
    }
    // Validate every item before writing so oversized/invalid inputs never partially commit.
    for mutation in mutations {
        validated_slot_chunk_bytes(schema, std::slice::from_ref(mutation))?;
    }
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < mutations.len() {
        let (end, bytes) = next_mutation_chunk(schema, mutations, start)?;
        chunks.push((start..end, bytes));
        start = end;
    }
    Ok(chunks)
}

pub(super) fn chunk_request_id(base_id: &str, chunk_idx: usize) -> String {
    if chunk_idx == 0 {
        debug_assert!(s3v_format::layout::validate_write_id(base_id).is_ok());
        return base_id.to_owned();
    }
    let mut hash = Sha256::new();
    hash.update(b"s3search/chunk-write-id/v1");
    hash.update((base_id.len() as u64).to_le_bytes());
    hash.update(base_id.as_bytes());
    hash.update((chunk_idx as u64).to_le_bytes());
    let digest = hash.finalize();
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    // RFC 4122/9562 version 5 + variant bits; always passes validate_write_id.
    bytes[6] = (bytes[6] & 0x0f) | 0x50;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let write_id = uuid::Uuid::from_bytes(bytes).to_string();
    debug_assert!(s3v_format::layout::validate_write_id(&write_id).is_ok());
    write_id
}

fn parse_non_filterable_metadata_keys(input: &Value) -> ApiResult<Vec<String>> {
    let Some(cfg) = input.get("metadataConfiguration") else {
        return Ok(Vec::new());
    };
    fields(cfg, &["nonFilterableMetadataKeys"])?;
    let array = cfg
        .get("nonFilterableMetadataKeys")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("nonFilterableMetadataKeys must be an array"))?;
    if array.is_empty() || array.len() > crate::catalog::MAX_NON_FILTERABLE_METADATA_KEYS {
        return Err(invalid(
            "nonFilterableMetadataKeys must contain 1..=10 keys",
        ));
    }
    let mut unique = BTreeSet::new();
    let mut result = Vec::with_capacity(array.len());
    for entry in array {
        let key = entry
            .as_str()
            .ok_or_else(|| invalid("nonFilterableMetadataKeys must contain strings"))?;
        if key.len() > 63 {
            return Err(invalid("Metadata key exceeds 63 bytes"));
        }
        query::validate_key(key)?;
        if !unique.insert(key) {
            return Err(invalid("Duplicate key in nonFilterableMetadataKeys"));
        }
        result.push(key.to_owned());
    }
    Ok(result)
}

pub(super) fn filter_uses_non_filterable(filter: &Filter, blocked: &[String]) -> bool {
    let mut stack = vec![filter];
    while let Some(node) = stack.pop() {
        match node {
            Filter::Eq { field, .. }
            | Filter::Ne { field, .. }
            | Filter::NumericEq { field, .. }
            | Filter::NumericNe { field, .. }
            | Filter::Gt { field, .. }
            | Filter::Gte { field, .. }
            | Filter::Lt { field, .. }
            | Filter::Lte { field, .. }
            | Filter::In { field, .. }
            | Filter::Nin { field, .. }
            | Filter::Exists { field, .. } => {
                if blocked.iter().any(|key| key == field) {
                    return true;
                }
            }
            Filter::And { filters } | Filter::Or { filters } => {
                stack.extend(filters.iter());
            }
        }
    }
    false
}

fn page_end(vectors: &[Value], max_results: usize) -> ApiResult<usize> {
    let mut end = 0;
    let mut bytes = 0;
    while end < vectors.len() && end < max_results {
        let size = serde_json::to_vec(&vectors[end])
            .map_err(|_| unavailable())?
            .len()
            + 1;
        if size > (crate::model::MAX_BATCH_BYTES - 1024usize).saturating_sub(bytes) {
            break;
        }
        bytes += size;
        end += 1;
    }
    if end == 0 && !vectors.is_empty() {
        return Err(invalid("Vector exceeds page byte limit"));
    }
    Ok(end)
}

fn catalog_error_for_s3vectors(error: crate::catalog::CatalogError) -> Error {
    use crate::catalog::CatalogError;
    match error {
        CatalogError::Invalid(message) => Error::Invalid(message),
        CatalogError::StalePage | CatalogError::Unsupported => {
            Error::Invalid("unsupported catalog operation".into())
        }
        CatalogError::NotFound => Error::NotFound,
        CatalogError::Conflict => Error::AlreadyExists,
        CatalogError::PolicyDenied => Error::PolicyDenied,
        CatalogError::QuotaExceeded(kind) => Error::QuotaExceeded(kind),
        CatalogError::Capacity => Error::QuotaExceeded("catalog capacity exceeded"),
        CatalogError::UnknownOutcome => Error::UnknownOutcome,
        CatalogError::Dependency(cause) => Error::Dependency(cause.to_string()),
        CatalogError::Corrupt => Error::Corrupt("catalog state corrupt".into()),
    }
}

#[cfg(test)]
mod shard_count_tests {
    use crate::{
        api::{Api, ApiConfig},
        catalog::{
            BucketRecord, Catalog, CatalogResult, IndexRecord, ListRequest, MemoryCatalog, Page,
            ShardRouting,
        },
        engine::{Engine, Principal},
        metadata::memory::MemoryMetadata,
        model::IndexSchema,
        storage::ObjectStoreBlob,
    };
    use serde_json::json;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    struct SpyCatalog {
        inner: MemoryCatalog,
        create_calls: AtomicUsize,
    }

    impl SpyCatalog {
        fn new(metadata: Arc<MemoryMetadata>) -> Self {
            Self {
                inner: MemoryCatalog::new(metadata),
                create_calls: AtomicUsize::new(0),
            }
        }
    }

    #[async_trait::async_trait]
    impl Catalog for SpyCatalog {
        async fn create_bucket(&self, tenant: &str, name: &str) -> CatalogResult<BucketRecord> {
            self.create_calls.fetch_add(1, Ordering::SeqCst);
            self.inner.create_bucket(tenant, name).await
        }

        async fn get_bucket(&self, tenant: &str, name: &str) -> CatalogResult<BucketRecord> {
            self.inner.get_bucket(tenant, name).await
        }

        async fn list_buckets(
            &self,
            tenant: &str,
            request: ListRequest<'_>,
        ) -> CatalogResult<Page<BucketRecord>> {
            self.inner.list_buckets(tenant, request).await
        }

        async fn create_index(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
            schema: &IndexSchema,
        ) -> CatalogResult<IndexRecord> {
            self.create_calls.fetch_add(1, Ordering::SeqCst);
            self.inner.create_index(tenant, bucket, name, schema).await
        }

        async fn create_index_with_metadata_config(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
            schema: &IndexSchema,
            non_filterable_metadata_keys: Vec<String>,
        ) -> CatalogResult<IndexRecord> {
            self.create_calls.fetch_add(1, Ordering::SeqCst);
            self.inner
                .create_index_with_metadata_config(
                    tenant,
                    bucket,
                    name,
                    schema,
                    non_filterable_metadata_keys,
                )
                .await
        }

        async fn create_sharded_index(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
            schema: &IndexSchema,
            non_filterable_metadata_keys: Vec<String>,
            shard_count: usize,
        ) -> CatalogResult<IndexRecord> {
            self.create_calls.fetch_add(1, Ordering::SeqCst);
            self.inner
                .create_sharded_index(
                    tenant,
                    bucket,
                    name,
                    schema,
                    non_filterable_metadata_keys,
                    shard_count,
                )
                .await
        }

        async fn create_sharded_index_with_routing(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
            schema: &IndexSchema,
            non_filterable_metadata_keys: Vec<String>,
            shard_count: usize,
            shard_routing: ShardRouting,
        ) -> CatalogResult<IndexRecord> {
            self.create_calls.fetch_add(1, Ordering::SeqCst);
            self.inner
                .create_sharded_index_with_routing(
                    tenant,
                    bucket,
                    name,
                    schema,
                    non_filterable_metadata_keys,
                    shard_count,
                    shard_routing,
                )
                .await
        }

        async fn get_index(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
        ) -> CatalogResult<IndexRecord> {
            self.inner.get_index(tenant, bucket, name).await
        }

        async fn list_indexes(
            &self,
            tenant: &str,
            bucket: &str,
            request: ListRequest<'_>,
        ) -> CatalogResult<Page<IndexRecord>> {
            self.inner.list_indexes(tenant, bucket, request).await
        }
    }

    fn s3vectors_fixture() -> (Arc<Api>, Arc<SpyCatalog>) {
        let metadata = Arc::new(MemoryMetadata::new());
        let catalog = Arc::new(SpyCatalog::new(metadata.clone()));
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Arc::new(Engine::new(metadata, blobs));
        let api = Arc::new(
            Api::new(
                engine,
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "s3v-shard-count-test".into(),
                },
            )
            .unwrap(),
        );
        (api, catalog)
    }

    #[tokio::test]
    async fn s3vectors_create_index_shard_count_validation_and_boundaries() {
        let (api, catalog) = s3vectors_fixture();
        let bad_tenant = Principal::local("s3v-bad-shards".into()).unwrap();
        let create_bucket = serde_json::to_vec(&json!({ "vectorBucketName": "bkt-a" })).unwrap();
        let bkt_resp = api
            .dispatch(&bad_tenant, "CreateVectorBucket", &create_bucket)
            .await;
        assert_eq!(bkt_resp.status, 200);
        let calls_before = catalog.create_calls.load(Ordering::SeqCst);

        for invalid_count in [0usize, 1025] {
            let body = serde_json::to_vec(&json!({
                "vectorBucketName": "bkt-a",
                "indexName": format!("bad-idx-{invalid_count}"),
                "dataType": "float32",
                "dimension": 4,
                "distanceMetric": "cosine",
                "shard_count": invalid_count,
            }))
            .unwrap();
            let resp = api.dispatch(&bad_tenant, "CreateIndex", &body).await;
            assert_eq!(resp.status, 400, "shard_count={invalid_count}");
            assert_eq!(
                resp.error_code,
                Some("ValidationException"),
                "shard_count={invalid_count}"
            );
            assert_eq!(
                resp.body["message"],
                json!(s3v_format::sharding::INVALID_LOGICAL_SHARD_COUNT_MESSAGE),
                "shard_count={invalid_count}"
            );
        }

        assert_eq!(
            catalog.create_calls.load(Ordering::SeqCst),
            calls_before,
            "rejected shard_count must not allocate or call catalog create"
        );
        let listed = catalog
            .list_indexes(bad_tenant.tenant(), "bkt-a", ListRequest::default())
            .await
            .unwrap();
        assert!(
            listed.items.is_empty(),
            "rejected shard_count must not publish index state"
        );

        for valid_count in [511usize, 512, 513, 768, 1023, 1024] {
            let principal = Principal::local(format!("s3v-ok-{valid_count}")).unwrap();
            let bkt = api
                .dispatch(&principal, "CreateVectorBucket", &create_bucket)
                .await;
            assert_eq!(bkt.status, 200, "shard_count={valid_count}");

            let idx_name = format!("idx-{valid_count}");
            let body = serde_json::to_vec(&json!({
                "vectorBucketName": "bkt-a",
                "indexName": idx_name,
                "dataType": "float32",
                "dimension": 4,
                "distanceMetric": "cosine",
                "shard_count": valid_count,
            }))
            .unwrap();
            let resp = api.dispatch(&principal, "CreateIndex", &body).await;
            assert_eq!(
                resp.status, 200,
                "shard_count={valid_count}: {:?}",
                resp.body
            );

            let record = catalog
                .get_index(principal.tenant(), "bkt-a", &idx_name)
                .await
                .unwrap();
            assert_eq!(record.shard_count(), valid_count);
            assert_eq!(record.effective_shards().len(), valid_count);
        }
    }
}
