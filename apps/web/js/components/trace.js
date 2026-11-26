import { LATENCY_DECIMALS, TRACE_NAME_PREFIX } from '../constants.js';
import { formatNumber, h } from '../core/dom.js';

const MIN_BAR_PERCENT = 1.5;

/** Sequential span waterfall (OpenTelemetry-style) for one request. */
export function renderTrace(spans, totalMs) {
  const total = Math.max(totalMs, spans.reduce((sum, s) => sum + s.duration_ms, 0), 0.001);
  let offset = 0;
  const rows = spans.map((span) => {
    const left = (offset / total) * 100;
    const width = Math.max(MIN_BAR_PERCENT, (span.duration_ms / total) * 100);
    offset += span.duration_ms;
    return h(
      'div',
      { class: 'trace-row' },
      h('div', { class: 'trace-name', title: span.name }, span.name.replace(TRACE_NAME_PREFIX, '')),
      h(
        'div',
        { class: 'trace-track' },
        h('div', { class: 'trace-bar', style: { left: `${left}%`, width: `${width}%` } }),
      ),
      h('div', { class: 'trace-ms' }, `${formatNumber(span.duration_ms, LATENCY_DECIMALS)} ms`),
      h('div', { class: 'trace-attrs' }, describeAttributes(span.attributes)),
    );
  });
  return h('div', { class: 'trace' }, rows);
}

function describeAttributes(attributes) {
  return Object.entries(attributes ?? {})
    .map(([key, value]) => `${key}=${Array.isArray(value) ? `[${value.join(', ')}]` : value}`)
    .join('  ');
}
