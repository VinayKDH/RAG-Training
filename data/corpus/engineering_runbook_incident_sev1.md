---
doc_id: doc_sre_002
title: SEV-1 Incident Runbook — Shard Quorum & Failover Operations
tenant_id: acme_corp
classification: internal
allowed_roles: engineer,sre,admin
owner_team: PlatformSRE
version: 2.8.1
---

# SEV-1 Incident Runbook: Storage & Messaging Quorum Failures

## Error Code `ERR_SHARD_QUORUM_429`
When `SearchCoordinator` or `BillingGateway` logs error code `ERR_SHARD_QUORUM_429`, it indicates write quorum exhaustion on the primary Raft consensus group while replica lag exceeds `12000ms`.

### Immediate Mitigation Steps for `ERR_SHARD_QUORUM_429`
1. Verify Raft peer health using `acme-ctl raft status --cluster=prod-primary`.
2. Throttle non-critical batch ingestion queues by setting feature flag `FF_PAUSE_BULK_INDEX=true`.
3. Execute controlled leader draining with exact CLI command:
   `acme-ctl failover --drain-timeout=45s --verify-quorum`
4. Never pass `--force-unsafe-promote` on Mission-Critical tenants without written VP Engineering approval, as uncommitted WAL segments may be truncated.

## Error Code `ERR_KAFKA_OFFSET_DRIFT_804`
Triggered when `LedgerWorker` consumer lag on `ledger-events` surpasses 250,000 messages for more than 180 seconds.

### Remediation for `ERR_KAFKA_OFFSET_DRIFT_804`
1. Scale `LedgerWorker` horizontal pod autoscaler floor from 6 to 18 replicas in `us-east-1`.
2. Inspect dead-letter queue `ledger-events-dlq` for poison protobuf schemas.
3. Page `CorePayments` on-call via policy `PD-FIN-01` if settlement latency exceeds 10 minutes.
