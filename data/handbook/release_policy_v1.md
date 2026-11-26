---
doc_id: doc_hb_003
title: Release Policy v1 (Superseded)
tenant_id: acme_corp
classification: internal
allowed_roles: engineer,sre,admin
owner_team: ReleaseEngineering
version: 1.0.0
effective_date: 2024-03-01
---

# Release Policy v1

## Friday Deployment Cutoff
Production deployments are not permitted after 14:00 local time on Fridays.

## Canary Bake Time
Canary releases must bake for 20 minutes before promotion to full traffic.
