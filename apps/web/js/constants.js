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
});

export const VIEW_IDS = Object.freeze({
  TOUR: 'tour',
  ASK: 'ask',
  COMPARE: 'compare',
  CHUNKING: 'chunking',
  GRAPH: 'graph',
  DOCUMENTS: 'documents',
  EVALUATION: 'evaluation',
});

export const NAV_ITEMS = Object.freeze([
  { id: VIEW_IDS.TOUR, label: 'Guided tour', hint: '7 short lessons' },
  { id: VIEW_IDS.ASK, label: 'Ask', hint: 'Query + full trace' },
  { id: VIEW_IDS.COMPARE, label: 'Compare retrieval', hint: 'Dense vs BM25 vs hybrid' },
  { id: VIEW_IDS.CHUNKING, label: 'Chunking lab', hint: 'See how text is split' },
  { id: VIEW_IDS.GRAPH, label: 'Knowledge graph', hint: 'Entities + PageRank' },
  { id: VIEW_IDS.DOCUMENTS, label: 'Documents & access', hint: 'RBAC matrix, re-ingest' },
  { id: VIEW_IDS.EVALUATION, label: 'Evaluation', hint: 'Golden-set metrics' },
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
