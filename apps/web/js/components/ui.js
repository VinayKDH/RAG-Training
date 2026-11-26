import { TOAST_DURATION_MS, DOC_COLORS } from '../constants.js';
import { h } from '../core/dom.js';

export function badge(text, kind = 'neutral') {
  return h('span', { class: `badge badge-${kind}` }, text);
}

export function panel(title, body, { subtitle, actions } = {}) {
  return h(
    'section',
    { class: 'panel' },
    h(
      'header',
      { class: 'panel-head' },
      h('div', null, h('h3', { class: 'panel-title' }, title), subtitle && h('p', { class: 'panel-sub' }, subtitle)),
      actions && h('div', { class: 'panel-actions' }, actions),
    ),
    h('div', { class: 'panel-body' }, body),
  );
}

export function pageHeader(title, description) {
  return h('div', { class: 'page-head' }, h('h1', null, title), h('p', { class: 'lede' }, description));
}

export function emptyState(message) {
  return h('div', { class: 'empty' }, message);
}

export function errorNotice(error) {
  return h('div', { class: 'notice notice-bad', role: 'alert' }, error.message ?? String(error));
}

export function spinner(label = 'Working…') {
  return h('div', { class: 'spinner-row' }, h('span', { class: 'spinner', 'aria-hidden': 'true' }), label);
}

export function scoreBar(value, max, { label } = {}) {
  const pct = max > 0 ? Math.max(0, Math.min(100, (value / max) * 100)) : 0;
  return h(
    'div',
    { class: 'scorebar', title: label ?? String(value) },
    h('div', { class: 'scorebar-fill', style: { width: `${pct}%` } }),
  );
}

/** Stable colour per document id so the same source is recognisable across lanes/panels. */
export function createDocColorizer() {
  const assigned = new Map();
  return (docId) => {
    if (!assigned.has(docId)) assigned.set(docId, DOC_COLORS[assigned.size % DOC_COLORS.length]);
    return assigned.get(docId);
  };
}

export function docChip(docId, colorOf, text = docId) {
  return h('span', { class: 'doc-chip', style: { '--doc-color': colorOf(docId) } }, text);
}

export function toast(message, kind = 'info') {
  const region = document.getElementById('toast-region');
  const node = h('div', { class: `toast toast-${kind}` }, message);
  region.append(node);
  setTimeout(() => node.remove(), TOAST_DURATION_MS);
}

export function field(labelText, control, hint) {
  return h(
    'label',
    { class: 'field' },
    h('span', { class: 'field-label' }, labelText),
    control,
    hint && h('span', { class: 'field-hint' }, hint),
  );
}

export function personaLabel(config, personaId) {
  return config.personas.find((p) => p.persona_id === personaId)?.label ?? personaId;
}
