---
doc_id: doc_fin_005
title: Confidential Q3 FY26 Gross Margin & Infrastructure Unit Economics
tenant_id: acme_corp
classification: confidential
allowed_roles: finance_analyst,admin
owner_team: StrategicFinance
version: 1.2.0
---

# Q3 FY26 Financial Unit Economics (Strictly Confidential)

## Gross Margin & ARR Summary
In Q3 FY26, AcmeCloud achieved **$148.6M ARR** (up 42% YoY) with a blended non-GAAP gross margin of **78.4%**. Net Dollar Retention (NDR) across Enterprise Scale and Mission-Critical cohorts reached **131%**.

## AI & Vector Infrastructure Cost Breakdown
- GPU inference & reranking cluster spend totaled **$1.84M** in Q3, representing **4.9%** of Cost of Goods Sold (COGS).
- Introducing tenant-scoped Redis semantic caching reduced redundant LLM token expenditure by **37.2%**, saving **$412,000** per quarter.
- Target Q4 optimization: quantize warm Qdrant collections using Scalar Quantization (`int8`), projected to reduce RAM footprint by **68%** with less than **0.6%** Recall@10 degradation.
