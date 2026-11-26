# Chapter 09 — Agentic RAG, Self-Reflection & Conversational Memory

> **Hands-on companion:** `labs/lab_09_agentic_rag_and_conversation.ipynb`  
> **Reference implementation:** `src/enterprise_rag/agentic/`, `src/enterprise_rag/conversation/`, `src/enterprise_rag/retrieval/entities.py`  
> **Prerequisites:** Chapter 04 (CRAG, GraphRAG), Chapter 05 (RBAC, guardrails)

## 1. From pipeline to agent

A fixed pipeline (retrieve → generate) mishandles real questions:

| Question | What it needs |
| :--- | :--- |
| "Hello" | no retrieval at all |
| "What is 12 × (3 + 4)?" | a calculator, not a document |
| "Which team owns X, what does it depend on, and who is paged for it?" | **three** questions |
| "What does **it** depend on?" | the previous turn |

An **agentic** system decides what to do. The most useful definition for an engineer:

> **An agent is a loop with a budget, a permission model, and an exit condition.** Remove any one of the three and you have an incident waiting to happen.

```text
question ──> ROUTE ──> (chitchat | calculate | relationship | decompose | search)
                           │
                           ▼  for each sub-question, within a hard tool-call budget
                      TOOL (as the calling user) ──> REFLECT ──accepted?──> keep answer
                                                         └─────rejected───> "Could not verify: …"
```

## 2. Routing: the cheapest adequate strategy

`QueryRouter` classifies intent *before* spending anything. Its decisions come with a **reason string**, because at 3 a.m. the first question about a misbehaving agent is "why did it choose that?" — log the plan with every trace.

| Route | Trigger (rule-based here) | Cost |
| :--- | :--- | :--- |
| `chitchat` | greeting / thanks | none |
| `calculate` | pure arithmetic | calculator |
| `relationship` | owns / depends on / who is paged | graph lookup + search |
| `decompose` | several questions in one | N searches |
| `search` | everything else | 1 hybrid search |

The router, decomposer, reflector and rewriter are **rule-based on purpose**: deterministic, inspectable, testable offline, and immune to prompt injection. In production you would put an LLM behind each interface — and keep the rule-based versions as the **fast path and the regression baseline** the LLM versions must beat.

## 3. Decomposition with reference resolution

*"Which team owns IndexCoordinator, what does **it** depend on, and which PagerDuty policy handles **its** escalations?"* splits into three parts, but parts 2 and 3 are meaningless alone. `QuestionDecomposer` substitutes the subject entity from part 1, producing three standalone questions. Entity extraction (`retrieval/entities.py`) recognises CamelCase services, policy ids (`PD-SRE-02`), error codes (`ERR_SHARD_QUORUM_429`) and acronyms.

## 4. Tools: narrow, budgeted, and run as the user

| Tool | Purpose | Safety property |
| :--- | :--- | :--- |
| `search_knowledge` | hybrid retrieval + answer | uses the caller's `UserPrincipal` — RBAC applies |
| `graph_lookup` | entity relationships | filtered to the caller's authorised chunks |
| `calculator` | exact arithmetic | **never `eval`**: AST whitelist, size and exponent limits |

**Principles**

1. **Tools run as the user.** An agent must never be a path to read more than the person asking can read (Lab 09 shows an engineer and an admin getting different results for the same salary question).
2. **Prefer narrow tools over general ones.** A calculator is a small attack surface; a code interpreter is not.
3. **Cap cost.** `max_tool_calls` is a *hard* limit.

### The budget in action

With `max_tool_calls=2` on a three-part question the agent answers two parts, stops with `stop_reason = budget_exhausted`, and appends an explicit **"Could not verify: …"** list. An honest partial answer is better than a confident guess. (With the offline extractive LLM, sub-answers can overlap because one chunk contains several facts; the *control flow* is what the test proves.)

## 5. Self-reflection (Self-RAG, made explicit)

Self-RAG (Asai et al., 2023) trains a model to emit special tokens judging its own output. We reproduce the *idea* with explicit, inspectable checks:

| Token | Question | Implementation |
| :--- | :--- | :--- |
| `Retrieve` | Are documents needed? | the router |
| `IsRel` | Is each passage relevant? | per-chunk lexical + semantic overlap |
| `IsSup` | Is the answer supported? | sentence grounding (as in Chapter 08) |
| `IsUse` | Is it useful (1–5)? | coverage of the question's content words |

An answer is **accepted only if it is both supported *and* useful** (`ReflectionTokens.accepted`). This guards against the dangerous case: a *faithful but useless* answer, such as a perfectly cited sentence about something else. Tokenisation matters here: sentence-final punctuation must be stripped before comparing words (`retrieval/tokens.py`), or "team." never matches "team" and good answers are scored as useless — a real bug found while building this lab.

## 6. Conversational RAG

Embedding *"What does it depend on?"* retrieves garbage. The standard fix is **query rewriting** ("condense question"): use history to turn the follow-up into a standalone question, then run the normal guarded pipeline. History only builds a better query — it never bypasses guardrails or RBAC.

`HistoryAwareRewriter` rules:

- Already contains an entity and no pronoun → leave it alone.
- "it / its" → the most recent topic.
- "they / them / their" → the **two** most recent entities *the user asked about*, joined with "and"; **with fewer than two candidates, leave the text unchanged**. (An earlier version mapped "they" onto one entity and produced *"How do AuthGateway compare?"* — a confident wrong rewrite is worse than an unresolved one.)
- Short topic-less fragments get "regarding <topic>".

### Sessions are security objects

A session id is a **bearer secret**. `SessionStore` binds each session to the creator's tenant **and** user id, and returns the **same `KeyError`** whether a session is missing or merely not yours. A different error would be an *existence oracle*. Memory is bounded to the last `CONVERSATION_MAX_TURNS` turns to limit prompt size and how much old text is retained.

## 7. Known limits (tested, not hidden)

- "It" resolution is a **guess** (most recent topic); the user may have meant an earlier one.
- Comparatives and time references ("why did it fail last week?") are not understood.
- `IsUse` is word coverage: an answer that repeats the question's words can fool it.
- Entity extraction is regex-based; unusual naming conventions are missed.
- None of these components has been run against a real LLM here.

Each limit marks the place an LLM component would go; the interfaces already allow it (`ConversationalRAG(engine, rewriter=…)`).

## 8. Common mistakes

1. Agent loops without a hard step/cost budget.
2. Tools running with a service identity instead of the user's.
3. General-purpose tools (shell, code execution) where a narrow one would do.
4. Resolving ambiguous references by guessing instead of asking.
5. Session ids that do not check ownership, or that distinguish "unknown" from "not yours".
6. Logging the answer but not the *plan* and reflection tokens.

## 9. Further reading

Asai et al., *Self-RAG* (2023). Yao et al., *ReAct* (2022). Yan et al., *Corrective RAG* (2024). The tool-use and agent-safety guidance of your model provider.

**Next:** Chapter 10 — evaluation at scale, regression gates and adaptation.
