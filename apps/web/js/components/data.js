import { METRIC_THRESHOLDS, PERCENT } from '../constants.js';
import { h, formatNumber } from '../core/dom.js';
import { badge } from './ui.js';

export function metricKind(value) {
  if (value >= METRIC_THRESHOLDS.GOOD) return 'good';
  return value >= METRIC_THRESHOLDS.OK ? 'warn' : 'bad';
}

export function metricBadge(value, decimals) {
  return badge(formatNumber(value, decimals), metricKind(value));
}

/** Simple table. `rows` is an array of arrays of cell content (strings or nodes). */
export function dataTable(headers, rows, { className = '' } = {}) {
  return h(
    'div',
    { class: 'table-scroll' },
    h(
      'table',
      { class: `table ${className}`.trim() },
      h('thead', null, h('tr', null, headers.map((text) => h('th', null, text)))),
      h('tbody', null, rows.map((cells) => h('tr', null, cells.map((cell) => h('td', null, cell))))),
    ),
  );
}

export function statTile(label, value, kind = '') {
  return h(
    'div',
    { class: `stat${kind ? ` stat-${kind}` : ''}` },
    h('div', { class: 'stat-value' }, value),
    h('div', { class: 'stat-label' }, label),
  );
}

export const percent = (value) => `${Math.round(value * PERCENT)}%`;

/** A prominent pass/fail result with an explanation. */
export function verdict(passed, title, detail) {
  return h(
    'div',
    { class: `notice ${passed ? 'notice-good' : 'notice-bad'}`, role: 'status' },
    h('strong', null, `${passed ? 'PASS' : 'FAIL'} · ${title}`),
    detail && h('div', { class: 'notice-detail' }, detail),
  );
}

/** Clickable example questions. */
export function exampleChips(examples, onPick, label = 'Try:') {
  return h(
    'div',
    { class: 'chips' },
    h('span', { class: 'chips-label' }, label),
    examples.map((text) => h('button', { type: 'button', class: 'chip', onClick: () => onPick(text) }, text)),
  );
}

export function note(text) {
  return h('p', { class: 'footnote' }, text);
}

export function column(title, body, kind = '') {
  return h('section', { class: `compare-col${kind ? ` compare-col-${kind}` : ''}` }, h('h4', { class: 'compare-col-title' }, title), body);
}
