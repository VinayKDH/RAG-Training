---
doc_id: doc_api_003
title: AcmeCloud API Rate Limits, Quotas, and Embedding Tiers
tenant_id: acme_corp
classification: public
allowed_roles: public,employee,engineer,sre,security_auditor,finance_analyst,admin
owner_team: DeveloperExperience
version: 4.1.0
---

# API Rate Limits and Quota Specifications

## Tiered Gateway Quotas
EdgeGateway enforces sliding-window quotas per tenant organization ID (`X-Acme-Tenant-ID`). Exceeding burst capacity returns HTTP `429 Too Many Requests` with header `Retry-After`.

| Plan Tier | Sustained RPS | Burst RPS | Max Concurrent Streams | Max Document Upload MB | Hybrid Search Top-K Cap |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Free Sandbox | 5 RPS | 10 RPS | 2 streams | 10 MB | 20 |
| Growth Pro | 120 RPS | 250 RPS | 25 streams | 100 MB | 100 |
| Enterprise Scale | 1500 RPS | 3000 RPS | 200 streams | 1024 MB | 500 |
| Mission-Critical | 5000 RPS | 10000 RPS | 1000 streams | 4096 MB | 1000 |

## Ingestion Idempotency & Webhook Retries
All `POST /v1/ingest` requests accept an `Idempotency-Key` UUID header cached in Redis for 24 hours. Webhook deliveries from `WebhookDispatcher` retry up to 7 times using exponential backoff starting at 2 seconds with full jitter.
