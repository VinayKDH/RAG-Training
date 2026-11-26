---
doc_id: doc_sec_004
title: SOC2 Type II Security, RBAC Access Control & Key Rotation Policy
tenant_id: acme_corp
classification: restricted
allowed_roles: security_auditor,sre,admin
owner_team: InfoSec
version: 5.0.2
---

# Information Security & Zero-Trust RBAC Policy

## Document-Level Access Control (ACL) Enforcement
All RAG retrieval pipelines in AcmeCloud MUST enforce pre-retrieval metadata filtering before scoring candidate chunks. Post-retrieval filtering alone is strictly prohibited under control `SEC-RAG-04` because dense ANN top-K starvation can leak timing side-channels or return empty results to authorized principals.

## Customer-Managed Encryption Keys (CMEK) & Rotation
- Root tenant Data Encryption Keys (DEKs) rotate automatically every **90 days** via AWS KMS envelope encryption.
- Emergency compromise rotation (`SEC-PLAYBOOK-09`) requires re-encrypting vector payload snapshots within **4 hours** of notification.
- API service tokens with `admin` scope expire after **8 hours** and require hardware FIDO2 WebAuthn step-up authentication.

## PII Handling & Audit Retention
Raw Social Security Numbers, payment card numbers (PAN), and bearer API secrets must be redacted prior to both vector embedding generation and LLM prompt construction. Immutable security audit logs are retained in WORM object storage for **7 years** (2555 days).
