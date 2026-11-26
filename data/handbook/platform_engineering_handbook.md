---
doc_id: doc_hb_001
title: Acme Platform Engineering Handbook
tenant_id: acme_corp
classification: internal
allowed_roles: employee,engineer,sre,admin
owner_team: PlatformEnablement
version: 4.2.0
---

# Acme Platform Engineering Handbook

## Engineering Principles
Acme engineering optimizes for safe, reversible change. Every production change must be small, observable and easy to undo.
We prefer boring technology that the on-call engineer can debug at three in the morning over clever technology only its author understands.
Teams own their services end to end: they build them, deploy them, carry the pager and write the postmortems.
Decisions that are expensive to reverse require a written design review. Decisions that are cheap to reverse should simply be made.

## Deployment Safety
All services deploy through a progressive canary pipeline. A release first receives 5 percent of traffic, then 25 percent, then 100 percent.
Each stage has a mandatory bake time of 20 minutes during which error rate and p99 latency are compared against the previous release.
The pipeline automatically rolls back when the error rate rises more than 2 percentage points above baseline or p99 latency rises more than 30 percent.
Database migrations must be backward compatible for one full release so that a rollback never meets a schema it cannot read.
Feature flags decouple deployment from release: code ships dark and is enabled gradually through the flag service.

## On-Call Rotation
Each team keeps a primary and a secondary on-call engineer. Rotations hand off every Monday at 10:00 UTC with a written handoff note.
The primary must acknowledge a page within 5 minutes. If there is no acknowledgement after 15 minutes the page escalates to the secondary and then to the engineering manager.
On-call engineers receive compensatory time off equal to one day for every week of rotation that included an out-of-hours page.
No engineer may be on call for more than one week in any four-week period.

## Incident Severity Definitions
SEV-1 means customer-facing outage or data loss risk and requires an incident commander within 10 minutes.
SEV-2 means significant degradation affecting a subset of customers and requires an incident commander within 30 minutes.
SEV-3 means minor degradation with a workaround and is handled during business hours.
Every SEV-1 and SEV-2 requires a blameless postmortem published within 5 business days, with action items tracked to completion.

## Change Freeze Policy
Production change freezes run from December 15 through January 5 and for the final three business days of each fiscal quarter.
During a freeze only security patches and incident remediation are permitted, and each needs approval from a director.
Freeze exceptions are logged in the change calendar so the postmortem process can review them.

## Observability Standards
Every service exposes request rate, error rate and latency histograms and publishes a service level objective.
Alerts must be actionable: each alert links to a runbook and pages only when a service level objective is at risk.
Logs are retained for 30 days in hot storage and 400 days in cold storage. Traces are sampled at 10 percent, with 100 percent retention for error traces.

## Cost Governance
Every team has a monthly cloud budget. A budget alert fires at 80 percent of the monthly limit and the owning team must respond within two business days.
Unused resources tagged as temporary are deleted automatically after 14 days. Reserved capacity purchases require sign-off from the finance partner.

## Code Review and Quality
Every change needs one approving review from a code owner. Reviewers respond within 24 business hours.
Changes larger than 400 lines should be split. Tests are required for new behavior, and flaky tests are quarantined within one day and fixed within one week.

## Developer Environment
New engineers receive a managed laptop on day one. Source code lives only on managed devices, and disk encryption is mandatory.
Local development uses the shared development cluster, which is reset every Sunday at 02:00 UTC.
