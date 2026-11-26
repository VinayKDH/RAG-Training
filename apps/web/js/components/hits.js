import { SCORE_DECIMALS } from '../constants.js';
import { h, formatNumber } from '../core/dom.js';
import { docChip, emptyState } from './ui.js';

/**
 * Ranked hit list shared by every lab. `decorate(hit)` may return extra nodes (e.g. a level badge).
 */
export function hitList(hits, colorOf, { decorate, empty = 'No results.' } = {}) {
  if (!hits.length) return emptyState(empty);
  return h(
    'ol',
    { class: 'hit-list' },
    hits.map((hit) =>
      h(
        'li',
        { class: 'hit', style: { '--doc-color': colorOf(hit.doc_id) } },
        h(
          'div',
          { class: 'hit-top' },
          h('span', { class: 'hit-rank' }, `#${hit.rank}`),
          docChip(hit.doc_id, colorOf),
          decorate?.(hit),
          h('span', { class: 'num' }, formatNumber(hit.score, SCORE_DECIMALS)),
        ),
        h('div', { class: 'hit-title' }, hit.section_path || hit.title),
        h('p', { class: 'hit-excerpt' }, hit.excerpt),
      ),
    ),
  );
}
