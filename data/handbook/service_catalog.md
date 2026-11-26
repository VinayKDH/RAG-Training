---
doc_id: doc_hb_002
title: Acme Service Catalog
tenant_id: acme_corp
classification: internal
allowed_roles: engineer,sre,admin
owner_team: PlatformSRE
version: 1.9.0
---

# Acme Service Catalog

## IndexCoordinator
IndexCoordinator is owned by the PlatformSRE team. IndexCoordinator depends on ShardRouter for query fan-out and emits indexing events to the search-events Kafka topic.
Escalations for IndexCoordinator are handled by PagerDuty policy PD-SRE-02.

## ShardRouter
ShardRouter is owned by the StorageCore team. ShardRouter depends on RaftCluster for leader election and persists routing tables in the routing-state store.
Escalations for ShardRouter are handled by PagerDuty policy PD-STO-03.

## NotificationHub
NotificationHub is owned by the GrowthEng team. NotificationHub depends on the notify-queue Kafka topic and the SendGridAdapter for email delivery.
Escalations for NotificationHub are handled by PagerDuty policy PD-GRW-05.

## AuthGateway
AuthGateway is owned by the IdentityTeam. AuthGateway depends on SessionStore for token validation and consumes revocation events from the auth-events Kafka topic.
Escalations for AuthGateway are handled by PagerDuty policy PD-ID-07.

## Service Tiers
Tier 1 services such as AuthGateway and IndexCoordinator target 99.95 percent monthly availability.
Tier 2 services such as NotificationHub target 99.9 percent monthly availability.
Tier 3 internal tools target 99.5 percent monthly availability and are supported during business hours only.
