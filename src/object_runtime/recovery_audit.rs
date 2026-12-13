//! Operator-run, read-only comparison of synthetic source and restored frontiers.
use super::*;
use crate::{catalog::Catalog, metadata::Metadata};
use serde_json::json;

#[tokio::test]
#[ignore = "requires an explicitly selected rehearsal bucket and mounted tenant keys"]
async fn read_rehearsal_frontiers() -> Result<()> {
    let indexes: Vec<(String, String, String)> =
        serde_json::from_str(&required("S3SEARCH_AUDIT_INDEXES")?)
            .map_err(|_| Error::Invalid("expected tenant/bucket/index triples".into()))?;
    if indexes.is_empty() {
        return Err(Error::Invalid("no rehearsal indexes selected".into()));
    }
    let tenants = indexes
        .iter()
        .map(|(tenant, _, _)| tenant.clone())
        .collect();
    let codec = encryption_profile_with_cpu(&tenants, None, Duration::ZERO).await?;
    let store = configured_store_without_disk(codec.clone(), Arc::new(Metrics::default()))?;
    let backend = store.conditional_backend();
    let read_backend = store.read_backend();
    let namespace = required("S3SEARCH_NAMESPACE")?;
    let metadata = Arc::new(
        ObjectMetadata::new(backend.clone(), &namespace, codec.clone())?
            .with_read_backend(read_backend.clone()),
    );
    let catalog = ObjectCatalog::new(backend.clone(), &namespace, codec.clone(), metadata.clone())?
        .with_read_backend(read_backend);
    let receipt_index = optional("S3SEARCH_AUDIT_REQUEST_INDEX")?;
    let member_file = optional("S3SEARCH_AUDIT_MEMBER_FILE")?;
    let mut audited_members = false;
    let mut records = Vec::new();
    for (tenant, bucket, name) in indexes {
        let b = catalog
            .get_bucket(&tenant, &bucket)
            .await
            .expect("rehearsal bucket");
        let i = catalog
            .get_index(&tenant, &bucket, &name)
            .await
            .expect("rehearsal index");
        let view = metadata.snapshot(&i.id).await?;
        let cut = view
            .slot_cut
            .ok_or_else(|| Error::Corrupt("missing sealed cut".into()))?;
        if let Some(path) = member_file.as_deref()
            && receipt_index.as_deref() == Some(&i.id.index)
        {
            // This operator-only input contains the signed HTTP IDs and lengths of
            // acknowledged puts on one quiesced index. Duplicate or overlapping
            // ranges indicate that distinct observations cannot both be correct.
            let input = std::fs::read_to_string(path)
                .map_err(|_| Error::Invalid("unreadable audit member file".into()))?;
            let members: Vec<(uuid::Uuid, u64)> = serde_json::from_str(&input).map_err(|_| {
                Error::Invalid("expected HTTP UUID and mutation-count pairs".into())
            })?;
            if members.is_empty() || audited_members {
                return Err(Error::Invalid("expected one nonempty member audit".into()));
            }
            let mut ranges = Vec::with_capacity(members.len());
            for (request, count) in members {
                let token = metadata
                    .audit_request_receipt(&i.id, &request.to_string())
                    .await?
                    .ok_or_else(|| Error::Corrupt("acknowledged HTTP member missing".into()))?;
                if token.first_sequence == 0
                    || count == 0
                    || token.last_sequence > view.cursor
                    || token.last_sequence.checked_sub(token.first_sequence) != Some(count - 1)
                {
                    return Err(Error::Corrupt(
                        "incorrect HTTP member sequence range".into(),
                    ));
                }
                ranges.push((token.first_sequence, token.last_sequence));
            }
            ranges.sort_unstable();
            if ranges.windows(2).any(|w| w[0].1 >= w[1].0) {
                return Err(Error::Corrupt(
                    "overlapping HTTP member sequence ranges".into(),
                ));
            }
            // Output markers stay unchanged so existing rehearsal script parsers continue to work.
            println!("AUDIT_VERIFIED_MEMBER_RANGES={}", ranges.len());
            audited_members = true;
        }
        if member_file.is_none() && receipt_index.as_deref() == Some(&i.id.index) {
            use futures::TryStreamExt;
            use s3v_proto::RequestDecision;
            let prefix = format!(
                "s3search-coordination/v1/{namespace}/{tenant}/requests/{}",
                i.id.index
            );
            let state =
                s3v_objstore::ConditionalState::new(backend.clone(), &namespace, codec.clone())?
                    .with_spaces_etags(store.uses_spaces_etags());
            let mut objects = backend.list(Some(&object_store::path::Path::from(prefix)));
            let mut attempts = std::collections::BTreeMap::new();
            while let Some(object) = objects
                .try_next()
                .await
                .expect("list synthetic request records")
            {
                let key = object.location.to_string();
                let envelope = state
                    .read_context(&s3v_format::layout::ScopedContext {
                        index: i.id.clone(),
                        object_key: key.clone(),
                    })
                    .await?
                    .expect("quiesced synthetic request record");
                let record = s3v_format::slot::decode_request(
                    &envelope.bytes,
                    &namespace,
                    &i.id,
                    &i.schema,
                    &key,
                )
                .expect("authenticated synthetic receipt");
                let plan = record.plan();
                let stage = match record.decision {
                    RequestDecision::Planned { .. } => "planned",
                    RequestDecision::Committing { .. } => "committing",
                    RequestDecision::Committed { .. } => "committed",
                };
                *attempts
                    .entry((plan.header.epoch, plan.header.slot, stage))
                    .or_insert(0usize) += 1;
            }
            for ((epoch, slot, stage), count) in attempts {
                println!("AUDIT_SLOT epoch={epoch} slot={slot} stage={stage} count={count}");
            }
        }
        let mut record = json!({
            "tenant": tenant, "bucket": b.id, "index": i.id.index,
            "name": name, "cursor": view.cursor, "wal_floor": view.wal_floor,
            "cut": cut.cut_id, "terminal_slot": cut.terminal_slot,
            "generation": cut.compaction_generation,
            "indexed_through": view.manifest.map(|manifest| manifest.indexed_through),
        });
        if flag("S3SEARCH_AUDIT_RETENTION", false)? {
            let lifecycle = metadata.lifecycle_view(&i.id).await?;
            record["control_version"] = json!(s3v_proto::SLOT_CONTROL_VERSION);
            record["pins"] = json!(lifecycle.pins.len());
            record["pending_deletions"] = json!(
                lifecycle
                    .pending_tickets
                    .iter()
                    .flat_map(|ticket| ticket.objects.iter().skip(ticket.next_object))
                    .map(|object| &object.key)
                    .collect::<Vec<_>>()
            );
        }
        if flag("S3SEARCH_AUDIT_CUT_PUBLISHER", false)? {
            use crate::storage::BlobStore;
            use s3v_proto::CutBody;
            let body = store.get(&cut.object).await?;
            let selected =
                s3v_format::control::decode_cut(&body, &i.id, &i.schema, &cut.object.key)
                    .map_err(|_| Error::Corrupt("could not decode selected audit cut".into()))?;
            record["publisher"] = match selected.body {
                CutBody::Origin {} => serde_json::Value::Null,
                CutBody::Sealed { publisher, .. }
                | CutBody::Compacted { publisher, .. }
                | CutBody::Observed { publisher, .. }
                | CutBody::BulkSeeded { publisher, .. } => json!(publisher),
            };
        }
        records.push(record);
    }
    if member_file.is_some() && !audited_members {
        return Err(Error::Invalid("member audit index was not selected".into()));
    }
    // Output marker stays unchanged for existing rehearsal script parsers.
    println!("AUDIT_FRONTIERS={}", json!(records));
    Ok(())
}
