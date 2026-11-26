// All static UI values live here: routes, labels, palettes, layout parameters.

export const API = Object.freeze({
  CONFIG: '/v1/lab/config',
  DOCUMENTS: '/v1/lab/documents',
  ACCESS_MATRIX: '/v1/lab/access-matrix',
  COMPARE: '/v1/lab/compare',
  CHUNK_PREVIEW: '/v1/lab/chunk-preview',
  GRAPH: '/v1/lab/graph',
  RESET: '/v1/lab/reset',
  QUERY: '/v1/query',
  QUERY_STREAM: '/v1/query/stream',
  EVALUATE: '/v1/evaluate',
  METRICS: '/v1/metrics',
  INGEST: '/v1/ingest',
  ADV_CATALOG: '/v1/lab/advanced/catalog',
  ADV_COMPRESSION: '/v1/lab/advanced/compression',
  ADV_LATE: '/v1/lab/advanced/late-interaction',
  ADV_CONTEXT: '/v1/lab/advanced/context',
  ADV_RAPTOR: '/v1/lab/advanced/raptor',
  ADV_RAPTOR_SEARCH: '/v1/lab/advanced/raptor/search',
  ADV_AGENT: '/v1/lab/advanced/agent',
  ADV_CHAT: '/v1/lab/advanced/chat',
  ADV_ABLATION: '/v1/lab/advanced/evaluation/ablation',
  ADV_GATE: '/v1/lab/advanced/evaluation/gate',
  ADV_FRESHNESS: '/v1/lab/advanced/freshness',
  ADV_SECURITY: '/v1/lab/advanced/security/overview',
  ADV_ATTACK: '/v1/lab/advanced/security/attack',
  ADV_SCAN: '/v1/lab/advanced/security/scan',
  ADV_SANITIZE: '/v1/lab/advanced/security/sanitize',
  ADV_SCORECARD: '/v1/lab/advanced/capstone/scorecard',
  ADV_DRILLS: '/v1/lab/advanced/capstone/drills',
});

export const VIEW_IDS = Object.freeze({
  TOUR: 'tour',
  ASK: 'ask',
  COMPARE: 'compare',
  CHUNKING: 'chunking',
  GRAPH: 'graph',
  DOCUMENTS: 'documents',
  EVALUATION: 'evaluation',
  EMBEDDINGS: 'embeddings',
  CONTEXT: 'context',
  RAPTOR: 'raptor',
  AGENT: 'agent',
  CHAT: 'chat',
  EVAL_LAB: 'evalgate',
  FRESHNESS: 'freshness',
  SECURITY: 'security',
  CAPSTONE: 'capstone',
});

export const NAV_GROUPS = Object.freeze({ CORE: 'Core lessons', ADVANCED: 'Advanced labs' });

export const NAV_ITEMS = Object.freeze([
  { id: VIEW_IDS.TOUR, group: NAV_GROUPS.CORE, label: 'Guided tour', hint: '11 short lessons' },
  { id: VIEW_IDS.ASK, group: NAV_GROUPS.CORE, label: 'Ask', hint: 'Query + full trace' },
  { id: VIEW_IDS.COMPARE, group: NAV_GROUPS.CORE, label: 'Compare retrieval', hint: 'Dense vs BM25 vs hybrid' },
  { id: VIEW_IDS.CHUNKING, group: NAV_GROUPS.CORE, label: 'Chunking lab', hint: 'See how text is split' },
  { id: VIEW_IDS.GRAPH, group: NAV_GROUPS.CORE, label: 'Knowledge graph', hint: 'Entities + PageRank' },
  { id: VIEW_IDS.DOCUMENTS, group: NAV_GROUPS.CORE, label: 'Documents & access', hint: 'RBAC matrix, re-ingest' },
  { id: VIEW_IDS.EVALUATION, group: NAV_GROUPS.CORE, label: 'Evaluation', hint: 'Golden-set metrics' },
  { id: VIEW_IDS.EMBEDDINGS, group: NAV_GROUPS.ADVANCED, label: 'Vectors & late interaction', hint: 'Compression, MaxSim' },
  { id: VIEW_IDS.CONTEXT, group: NAV_GROUPS.ADVANCED, label: 'Context engineering', hint: 'Token budget, citations' },
  { id: VIEW_IDS.RAPTOR, group: NAV_GROUPS.ADVANCED, label: 'RAPTOR tree', hint: 'Summaries, ACL-safe' },
  { id: VIEW_IDS.AGENT, group: NAV_GROUPS.ADVANCED, label: 'Agentic RAG', hint: 'Router, tools, reflection' },
  { id: VIEW_IDS.CHAT, group: NAV_GROUPS.ADVANCED, label: 'Conversational RAG', hint: 'Memory bound to identity' },
  { id: VIEW_IDS.EVAL_LAB, group: NAV_GROUPS.ADVANCED, label: 'Ablations & CI gate', hint: 'Prove a change helps' },
  { id: VIEW_IDS.FRESHNESS, group: NAV_GROUPS.ADVANCED, label: 'Freshness', hint: 'Supersession per reader' },
  { id: VIEW_IDS.SECURITY, group: NAV_GROUPS.ADVANCED, label: 'Prompt-injection lab', hint: 'Poisoned doc, shield' },
  { id: VIEW_IDS.CAPSTONE, group: NAV_GROUPS.ADVANCED, label: 'Capstone review', hint: 'Scorecard + release drills' },
]);
export const DEFAULT_VIEW_ID = VIEW_IDS.TOUR;

export const STORAGE_KEYS = Object.freeze({ PERSONA: 'rag-lab.persona' });

export const CHUNK_ID_PATTERN = /\[(chunk_[A-Za-z0-9_]+)\]/g;

export const CRAG_LABELS = Object.freeze({
  correct: { text: 'Evidence sufficient', kind: 'good' },
  ambiguous_rewritten: { text: 'Query rewritten, then answered', kind: 'warn' },
  insufficient_evidence: { text: 'Abstained: not enough evidence', kind: 'bad' },
  blocked_by_guardrail: { text: 'Blocked by guardrail', kind: 'bad' },
});

export const CHANNEL_LABELS = Object.freeze({
  dense: 'dense',
  sparse: 'BM25',
  hybrid: 'hybrid',
  graph_ppr: 'graph',
  'hybrid+graph': 'hybrid + graph',
});

export const CLASSIFICATIONS = Object.freeze(['public', 'internal', 'confidential', 'restricted']);
export const KNOWN_ROLES = Object.freeze([
  'public',
  'employee',
  'engineer',
  'sre',
  'security_auditor',
  'finance_analyst',
  'admin',
]);
export const ADMIN_ROLE = 'admin';

export const DOC_COLORS = Object.freeze([
  '#2563eb',
  '#db2777',
  '#059669',
  '#d97706',
  '#7c3aed',
  '#0891b2',
  '#dc2626',
  '#4d7c0f',
]);
export const CHUNK_COLORS = Object.freeze([
  '#dbeafe',
  '#fce7f3',
  '#d1fae5',
  '#fef3c7',
  '#ede9fe',
  '#cffafe',
]);

export const ASK_DEFAULTS = Object.freeze({ TOP_K: 5, MIN_TOP_K: 1, MAX_TOP_K: 10 });
export const COMPARE_DEFAULTS = Object.freeze({ TOP_K: 5, MIN_TOP_K: 1, MAX_TOP_K: 10 });

export const GRAPH_LAYOUT = Object.freeze({
  WIDTH: 960,
  HEIGHT: 560,
  ITERATIONS: 320,
  PADDING: 36,
  GRAVITY: 0.006,
  LABEL_ALL_MAX_NODES: 40,
  REPULSION: 1.0,
  MIN_RADIUS: 6,
  RADIUS_PER_DEGREE: 0.8,
  MAX_RADIUS: 16,
  LABEL_MIN_DEGREE: 3,
  LABEL_MIN_SCORE: 0.08,
  SEED_COLOR: '#f59e0b',
  BASE_NODE_COLOR: '#94a3b8',
  HOT_NODE_COLOR: '#2563eb',
  EDGE_COLOR: '#cbd5e1',
  EDGE_HOT_COLOR: '#2563eb',
});

export const EVAL_METRICS = Object.freeze([
  { key: 'recall_at_k', label: 'Recall@k' },
  { key: 'mrr', label: 'MRR' },
  { key: 'ndcg_at_k', label: 'nDCG@k' },
  { key: 'faithfulness', label: 'Faithfulness' },
  { key: 'keyword_coverage', label: 'Keyword coverage' },
]);

export const TOAST_DURATION_MS = 4200;
export const SSE_EVENTS = Object.freeze({ CITATIONS: 'citations', TOKEN: 'token', DONE: 'done' });
export const EVAL_DECIMALS = 2;
export const SCORE_DECIMALS = 3;
export const TRACE_NAME_PREFIX = 'enterprise_rag.';
export const LATENCY_DECIMALS = 1;

// ---------- advanced labs ----------
export const METRIC_THRESHOLDS = Object.freeze({ GOOD: 0.8, OK: 0.5 });
export const PERCENT = 100;
export const ROUGH_DECIMALS = 3;
export const OBSERVATION_PREVIEW_CHARS = 260;
export const REFLECTION_UTILITY_MAX = 5;
export const TREE_TEXT_PREVIEW_CHARS = 200;

export const ABLATION_METRICS = Object.freeze([
  { key: 'recall_at_k', label: 'Recall@k' },
  { key: 'mrr', label: 'MRR' },
  { key: 'ndcg_at_k', label: 'nDCG@k' },
  { key: 'evidence_mrr', label: 'Evidence MRR' },
  { key: 'context_recall', label: 'Context recall' },
]);

export const ATTRIBUTION_BADGES = Object.freeze({
  supported: { text: 'supported', kind: 'good' },
  miscited: { text: 'miscited', kind: 'warn' },
  uncited: { text: 'uncited', kind: 'warn' },
  unsupported: { text: 'unsupported', kind: 'bad' },
});

export const STOP_REASON_BADGES = Object.freeze({
  completed: { text: 'completed', kind: 'good' },
  budget_exhausted: { text: 'tool budget exhausted', kind: 'warn' },
  no_evidence: { text: 'no evidence: abstained', kind: 'bad' },
  answered_without_retrieval: { text: 'answered without retrieval', kind: 'info' },
});

export const SUPPORT_BADGES = Object.freeze({
  fully_supported: { text: 'fully supported', kind: 'good' },
  partially_supported: { text: 'partially supported', kind: 'warn' },
  not_supported: { text: 'not supported', kind: 'bad' },
});

export const ROUTE_LABELS = Object.freeze({
  chitchat: 'chit-chat (no retrieval)',
  calculate: 'calculator',
  search: 'single search',
  relationship: 'graph relationship',
  decompose: 'decompose into sub-questions',
});

export const LAB_EXAMPLES = Object.freeze({
  LATE: ['canary release bake time', 'drain a raft leader timeout', 'base salary band L5 engineers'],
  CONTEXT: [
    'How long must Tier 1 canary releases bake?',
    'What is the production rollback procedure?',
    'How long are logs retained in cold storage?',
  ],
  RAPTOR: [
    'Give me an overview of the release process',
    'What does the platform handbook say about incidents?',
    'ERR_SHARD_QUORUM_429 drain timeout',
  ],
  AGENT: [
    'Who owns IndexCoordinator and what does it depend on?',
    'How do I request VPN access and who approves it?',
    'What is 12 * 45?',
    'Hello there',
  ],
  CHAT: ['What is AuthGateway?', 'Who owns it?', 'What does it depend on?', 'And what about IndexCoordinator?'],
});
