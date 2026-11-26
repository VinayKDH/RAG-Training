---
doc_id: doc_arch_001
title: AcmeCloud Distributed Platform Architecture Overview
tenant_id: acme_corp
classification: public
allowed_roles: public,employee,engineer,sre,security_auditor,finance_analyst,admin
owner_team: PlatformArchitecture
version: 3.4.0
---

# AcmeCloud Platform Architecture

## Overview
AcmeCloud is a multi-region cloud data plane serving enterprise B2B workloads across `us-east-1`, `eu-central-1`, and `ap-south-1`. Every customer tenant is isolated at the network, storage, and encryption key layers using envelope encryption backed by AWS KMS.

## Core Microservices Topology
- **EdgeGateway**: Terminates TLS 1.3, validates OAuth2 JWTs issued by `IdentityService`, and enforces per-tenant token bucket rate limits.
- **BillingGateway**: Processes usage metering records and emits settlement events to the Kafka cluster `ledger-events`. Owned by `CorePayments`.
- **LedgerWorker**: Consumes from `ledger-events`, reconciles invoices in `AuroraLedgerDB`, and triggers webhook notifications via `WebhookDispatcher`.
- **SearchCoordinator**: Routes hybrid lexical and vector queries to regional Qdrant shards with strict tenant payload filters.

## Service Ownership & Escalation Graph
- `EdgeGateway` depends on `IdentityService` and `RedisRateLimiter`.
- `BillingGateway` depends on `ledger-events` and `IdentityService`.
- `CorePayments` owns `BillingGateway`, `LedgerWorker`, and `AuroraLedgerDB`, and escalates incidents to PagerDuty policy `PD-FIN-01`.
- `PlatformSRE` owns `EdgeGateway`, `SearchCoordinator`, and `ledger-events`, and escalates incidents to PagerDuty policy `PD-SRE-99`.

## Regional Availability SLOs
Standard Enterprise tier guarantees a 99.95% monthly uptime SLO with an RPO of 5 minutes and RTO of 15 minutes. Mission-Critical tier guarantees 99.99% monthly uptime with active-active cross-region replication and zero-RPO synchronous quorum writes.
