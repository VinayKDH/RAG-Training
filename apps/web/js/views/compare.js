import { API, COMPARE_DEFAULTS, LATENCY_DECIMALS, SCORE_DECIMALS } from '../constants.js';
import { h, append, formatNumber, replace } from '../core/dom.js';
import {
  badge,
  createDocColorizer,
  docChip,
  emptyState,
  errorNotice,
  field,
  pageHeader,
  panel,
  spinner,
} from '../components/ui.js';

export function mount(container, ctx) {
  const handoff = ctx.consumeHandoff();
  const question = h('input', {
    class: 'input input-wide',
    type: 'text',
    value: handoff?.question ?? '',
    placeholder: 'e.g. ERR_SHARD_QUORUM_429 drain timeout',
  });
  const topK = h('input', {
    class: 'input',
    type: 'number',
    min: COMPARE_DEFAULTS.MIN_TOP_K,
    max: COMPARE_DEFAULTS.MAX_TOP_K,
    value: COMPARE_DEFAULTS.TOP_K,
  });
  const results = h('div', { class: 'results' });
  const button = h('button', { type: 'button', class: 'btn btn-primary', onClick: run }, 'Compare');

  append(container, 
    pageHeader(
      'Compare retrieval strategies',
      'The same query, five retrieval strategies, one access policy. The same colour marks the same source document in every lane.',
    ),
    panel(
      'Query',
      h(
        'div',
        { class: 'controls' },
        field('Search text', question),
        field('Hits per lane', topK),
        button,
      ),
    ),
    results,
  );
  question.addEventListener('keydown', (event) => event.key === 'Enter' && run());

  async function run() {
    const text = question.value.trim();
    if (text.length < 2) return;
    button.disabled = true;
    replace(results, spinner());
    try {
      const data = await ctx.api.post(API.COMPARE, {
        question: text,
        top_k: Number(topK.value) || COMPARE_DEFAULTS.TOP_K,
      });
      render(data);
    } catch (error) {
      replace(results, errorNotice(error));
    } finally {
      button.disabled = false;
    }
  }

  function render(data) {
    if (data.blocked) {
      replace(results, 
        h(
          'div',
          { class: 'notice notice-bad' },
          'Blocked by input guardrails before any retrieval: ',
          data.guardrail_flags.join(', '),
        ),
      );
      return;
    }
    const colorOf = createDocColorizer();
    replace(results, 
      h(
        'div',
        { class: 'lane-grid' },
        data.lanes.map((lane) =>
          h(
            'section',
            { class: 'lane' },
            h('header', { class: 'lane-head' }, h('h3', null, lane.label), badge(`${formatNumber(lane.latency_ms, LATENCY_DECIMALS)} ms`, 'neutral')),
            h('p', { class: 'lane-desc' }, lane.description),
            lane.hits.length
              ? h(
                  'ol',
                  { class: 'hit-list' },
                  lane.hits.map((hit) =>
                    h(
                      'li',
                      { class: 'hit', style: { '--doc-color': colorOf(hit.doc_id) } },
                      h('div', { class: 'hit-top' }, h('span', { class: 'hit-rank' }, `#${hit.rank}`), docChip(hit.doc_id, colorOf), h('span', { class: 'num' }, formatNumber(hit.score, SCORE_DECIMALS))),
                      h('div', { class: 'hit-title' }, hit.section_path),
                      h('p', { class: 'hit-excerpt' }, hit.excerpt),
                    ),
                  ),
                )
              : emptyState('No results in this lane.'),
          ),
        ),
      ),
    );
  }

  return { run, autorun: Boolean(handoff?.autorun) };
}
