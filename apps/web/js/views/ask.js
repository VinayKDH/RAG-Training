import {
  ASK_DEFAULTS,
  CHANNEL_LABELS,
  CRAG_LABELS,
  LATENCY_DECIMALS,
  SCORE_DECIMALS,
  SSE_EVENTS,
  API,
  VIEW_IDS,
} from '../constants.js';
import { h, append, formatNumber, replace } from '../core/dom.js';
import { renderAnswer } from '../components/answer.js';
import { renderTrace } from '../components/trace.js';
import {
  badge,
  emptyState,
  errorNotice,
  field,
  pageHeader,
  panel,
  scoreBar,
  spinner,
} from '../components/ui.js';

const COST_DECIMALS = 6;

export function mount(container, ctx) {
  const { config } = ctx.store.get();
  const handoff = ctx.consumeHandoff();
  const suggestions = config.tour_steps.filter((s) => s.view === VIEW_IDS.ASK);

  const question = h('textarea', { class: 'textarea', rows: 3, id: 'ask-question' }, handoff?.question ?? '');
  const topK = h('input', {
    class: 'input',
    type: 'number',
    min: ASK_DEFAULTS.MIN_TOP_K,
    max: ASK_DEFAULTS.MAX_TOP_K,
    value: ASK_DEFAULTS.TOP_K,
  });
  const useCache = h('input', { type: 'checkbox', checked: true });
  const useGraph = h('input', { type: 'checkbox', checked: true });
  const useStream = h('input', { type: 'checkbox' });
  const results = h('div', { class: 'results', 'aria-live': 'polite' });
  const runButton = h('button', { type: 'button', class: 'btn btn-primary', onClick: run }, 'Ask');

  const toggle = (control, text, hint) =>
    h('label', { class: 'toggle', title: hint }, control, h('span', null, text));

  append(container, 
    pageHeader(
      'Ask the knowledge base',
      'Run the full production pipeline: guardrails, semantic cache, corrective retrieval, grounded generation. Then inspect every stage.',
    ),
    panel(
      'Question',
      h(
        'div',
        { class: 'stack' },
        question,
        suggestions.length > 0 &&
          h(
            'div',
            { class: 'chips' },
            h('span', { class: 'chips-label' }, 'Try:'),
            suggestions.map((s) =>
              h(
                'button',
                {
                  type: 'button',
                  class: 'chip',
                  onClick: () => {
                    question.value = s.question;
                  },
                },
                s.question.length > 52 ? `${s.question.slice(0, 52)}…` : s.question,
              ),
            ),
          ),
        h(
          'div',
          { class: 'controls' },
          field('Top-k', topK),
          toggle(useCache, 'Semantic cache', 'Serve repeated questions from the tenant+role partitioned cache'),
          toggle(useGraph, 'GraphRAG', 'Add graph-based multi-hop evidence'),
          toggle(useStream, 'Stream tokens', 'Use the SSE endpoint (citations arrive first, no trace)'),
          runButton,
        ),
      ),
    ),
    results,
  );

  question.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) run();
  });

  async function run() {
    const text = question.value.trim();
    if (text.length < 2) return;
    runButton.disabled = true;
    replace(results, spinner('Retrieving and generating…'));
    const body = {
      question: text,
      top_k: Number(topK.value) || ASK_DEFAULTS.TOP_K,
      use_cache: useCache.checked,
      enable_graph: useGraph.checked,
    };
    try {
      if (useStream.checked) await runStreaming(body);
      else renderResult(await ctx.api.post(API.QUERY, body));
    } catch (error) {
      replace(results, errorNotice(error));
    } finally {
      runButton.disabled = false;
    }
  }

  async function runStreaming(body) {
    const liveAnswer = h('div', { class: 'answer answer-live' });
    const citationHost = h('div');
    replace(results, 
      panel('Answer (streaming)', liveAnswer),
      panel('Sources', citationHost, { subtitle: 'Citations arrive before the first token.' }),
    );
    let text = '';
    let citations = [];
    await ctx.api.stream(API.QUERY_STREAM, body, (event, data) => {
      if (event === SSE_EVENTS.CITATIONS) {
        citations = data.citations;
        replace(citationHost, citationList(citations));
      } else if (event === SSE_EVENTS.TOKEN) {
        text += data.token;
        liveAnswer.textContent = text;
      } else if (event === SSE_EVENTS.DONE) {
        const byChunk = new Map(citations.map((c) => [c.chunk_id, c]));
        liveAnswer.replaceWith(renderAnswer(text, byChunk, highlightCitation));
      }
    });
  }

  function renderResult(result) {
    const byChunk = new Map(result.citations.map((c) => [c.chunk_id, c]));
    const crag = CRAG_LABELS[result.crag_status] ?? { text: result.crag_status, kind: 'neutral' };
    const statusRow = h(
      'div',
      { class: 'badge-row' },
      badge(crag.text, crag.kind),
      result.cache_hit ? badge('Served from semantic cache', 'info') : badge('Cache miss', 'neutral'),
      result.guardrail_flags.map((flag) => badge(`guardrail: ${flag}`, 'bad')),
      badge(`${formatNumber(result.latency_ms, LATENCY_DECIMALS)} ms`, 'neutral'),
      result.estimated_cost_usd > 0 && badge(`~$${formatNumber(result.estimated_cost_usd, COST_DECIMALS)}`, 'neutral'),
    );

    replace(results, 
      panel('Answer', h('div', { class: 'stack' }, statusRow, renderAnswer(result.answer, byChunk, highlightCitation))),
      panel(
        `Sources (${result.citations.length})`,
        result.citations.length
          ? citationList(result.citations)
          : emptyState(
              result.guardrail_flags.length
                ? 'Blocked before retrieval: no sources were fetched.'
                : 'No sources: the system abstained instead of guessing.',
            ),
      ),
      result.retrieved.length ? panel('Retrieved chunks', retrievedTable(result.retrieved), { subtitle: 'What the generator actually saw, after access control, fusion and reranking.' }) : null,
      pipelinePanel(result),
      panel('Request trace', renderTrace(result.spans, result.latency_ms), {
        subtitle: 'One span per pipeline stage.',
      }),
    );
  }

  return { run, autorun: Boolean(handoff?.autorun) };
}

function highlightCitation(chunkId) {
  const target = document.getElementById(`cite-${chunkId}`);
  if (!target) return;
  target.scrollIntoView({ behavior: 'smooth', block: 'center' });
  target.classList.add('flash');
  setTimeout(() => target.classList.remove('flash'), 1400);
}

function citationList(citations) {
  return h(
    'ol',
    { class: 'cite-list' },
    citations.map((c) =>
      h(
        'li',
        { class: 'cite-card', id: `cite-${c.chunk_id}` },
        h('div', { class: 'cite-title' }, c.title),
        h('div', { class: 'cite-meta' }, `${c.section_path} · ${c.chunk_id} · score ${formatNumber(c.score, SCORE_DECIMALS)}`),
        h('p', { class: 'cite-excerpt' }, c.excerpt),
      ),
    ),
  );
}

function retrievedTable(rows) {
  const maxScore = Math.max(...rows.map((r) => r.score), 0.0001);
  return h(
    'table',
    { class: 'table' },
    h('thead', null, h('tr', null, ['Source', 'Channel', 'Fused score', 'Dense', 'BM25', 'Rerank'].map((t) => h('th', null, t)))),
    h(
      'tbody',
      null,
      rows.map((r) =>
        h(
          'tr',
          null,
          h('td', null, h('div', { class: 'cell-title' }, r.title), h('div', { class: 'cell-sub' }, r.section_path)),
          h('td', null, badge(CHANNEL_LABELS[r.channel] ?? r.channel, 'info')),
          h('td', null, scoreBar(r.score, maxScore), h('span', { class: 'num' }, formatNumber(r.score, SCORE_DECIMALS))),
          h('td', { class: 'num' }, formatNumber(r.dense_score, SCORE_DECIMALS)),
          h('td', { class: 'num' }, formatNumber(r.sparse_score, SCORE_DECIMALS)),
          h('td', { class: 'num' }, r.rerank_score === null ? '–' : formatNumber(r.rerank_score, SCORE_DECIMALS)),
        ),
      ),
    ),
  );
}

function pipelinePanel(result) {
  const list = (items, empty) =>
    items.length ? h('div', { class: 'chips' }, items.map((t) => h('span', { class: 'chip chip-static' }, t))) : h('span', { class: 'muted' }, empty);
  return panel(
    'Pipeline details',
    h(
      'dl',
      { class: 'kv' },
      h('dt', null, 'Sanitized query'),
      h('dd', null, result.sanitized_query),
      h('dt', null, 'Query rewrites'),
      h('dd', null, list(result.rewritten_queries, 'none needed')),
      h('dt', null, 'Graph entities'),
      h('dd', null, list(result.graph_entities, 'no graph evidence')),
    ),
  );
}
