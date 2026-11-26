import { API, ATTRIBUTION_BADGES, LAB_EXAMPLES, PERCENT } from '../constants.js';
import { loadAdvancedCatalog } from '../core/catalog.js';
import { h, formatNumber, replace } from '../core/dom.js';
import { column, note, percent, statTile } from '../components/data.js';
import { mountQuestionLab } from '../components/runner.js';
import { badge, docChip, createDocColorizer, emptyState, field, panel } from '../components/ui.js';

const SUPPORT_DECIMALS = 2;

export async function mount(container, ctx) {
  const { limits } = await loadAdvancedCatalog(ctx.api);
  return mountQuestionLab(container, ctx, {
    title: 'Context engineering',
    description:
      'Retrieval finds evidence; context engineering decides what the model actually sees. Squeeze the token budget and compare truncation with extractive compression, then check that every cited sentence is really supported.',
    examples: LAB_EXAMPLES.CONTEXT,
    defaultQuestion: LAB_EXAMPLES.CONTEXT[0],
    buttonLabel: 'Build context',
    busyLabel: 'Retrieving, compressing, verifying…',
    controls: () => {
      const budget = h('input', { class: 'input', type: 'number', min: limits.context_budget_min, max: limits.context_budget_max, value: limits.context_budget_default });
      return {
        nodes: [field('Token budget', budget, `${limits.context_budget_min}-${limits.context_budget_max}`)],
        read: () => ({ token_budget: Number(budget.value) || limits.context_budget_default }),
      };
    },
    request: (question, options) => ctx.api.post(API.ADV_CONTEXT, { question, ...options }),
    render,
  });
}

function chunkList(chunks, colorOf) {
  if (!chunks.length) return emptyState('Nothing fits in this budget.');
  return h(
    'ul',
    { class: 'doc-list' },
    chunks.map((chunk) =>
      h(
        'li',
        { class: 'hit', style: { '--doc-color': colorOf(chunk.doc_id) } },
        h('div', { class: 'hit-top' }, docChip(chunk.doc_id, colorOf), h('span', { class: 'num' }, `${chunk.tokens} tok`)),
        h('div', { class: 'hit-title' }, chunk.section_path),
        h('p', { class: 'hit-excerpt hit-excerpt-full' }, chunk.text),
      ),
    ),
  );
}

function render(results, data) {
  const colorOf = createDocColorizer();
  if (!data.retrieved.length) {
    replace(results, emptyState(`Nothing readable for this identity${data.guardrail_flags.length ? ` (${data.guardrail_flags.join(', ')})` : ''}.`));
    return;
  }
  const tokensSaved = data.retrieved_tokens - data.compression.tokens_used;
  replace(
    results,
    h(
      'div',
      { class: 'stat-row' },
      statTile('retrieved tokens', String(data.retrieved_tokens)),
      statTile('token budget', String(data.token_budget)),
      statTile('truncate keeps', `${data.truncation.chunks.length} chunks`, 'warn'),
      statTile('compress keeps', `${data.sentences_kept}/${data.sentences_total} sentences`, 'good'),
      statTile('tokens saved by compression', `${tokensSaved} tok`),
    ),
    h(
      'div',
      { class: 'compare-pair' },
      column(`Truncate (${data.truncation.tokens_used} tok)`, chunkList(data.truncation.chunks, colorOf)),
      column(`Compress (${data.compression.tokens_used} tok)`, chunkList(data.compression.chunks, colorOf), 'accent'),
    ),
    panel(
      'Attention order',
      h(
        'div',
        { class: 'stack' },
        h('ol', { class: 'order-list' }, data.attention_order.map((id, index) => h('li', null, h('code', null, id), index === 0 || index === data.attention_order.length - 1 ? badge('prime position', 'info') : null))),
        note('Models attend best to the start and end of a long prompt, so the strongest evidence goes first and last and the weakest in the middle.'),
      ),
    ),
    panel(
      'Answer and citation check',
      h(
        'div',
        { class: 'stack' },
        h('p', { class: 'answer' }, data.answer),
        h(
          'div',
          { class: 'stat-row' },
          statTile('citation precision', percent(data.citation_precision), data.citation_precision >= 1 ? 'good' : 'warn'),
          statTile('citation recall', percent(data.citation_recall), data.citation_recall >= 1 ? 'good' : 'warn'),
        ),
        h(
          'ul',
          { class: 'verify-list' },
          data.citation_lines.map((line) => {
            const meta = ATTRIBUTION_BADGES[line.status] ?? { text: line.status, kind: 'neutral' };
            return h(
              'li',
              null,
              badge(meta.text, meta.kind),
              h('span', { class: 'verify-text' }, line.text),
              h('span', { class: 'cell-sub' }, `support ${formatNumber(line.support, SUPPORT_DECIMALS)}${line.supporting_chunk_id ? ` · best source ${line.supporting_chunk_id}` : ''}`),
            );
          }),
        ),
        note(`Precision: of the sentences that cite something, how many the cited chunk truly supports. Recall: of all claims, how many are correctly cited (${PERCENT}% is the goal).`),
      ),
    ),
  );
}
