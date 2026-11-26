---
doc_id: doc_hb_004
title: Release Policy v2
tenant_id: acme_corp
classification: internal
allowed_roles: engineer,sre,admin
owner_team: ReleaseEngineering
version: 2.0.0
effective_date: 2026-01-15
supersedes: doc_hb_003
---

# Release Policy v2

## Friday Deployment Cutoff
Production deployments are not permitted after 12:00 local time on Fridays. This replaces the previous 14:00 cutoff.

## Canary Bake Time
Canary releases must bake for 45 minutes before promotion to full traffic for Tier 1 services.
