import { API, GRAPH_LAYOUT as L } from '../constants.js';
import { h, append, replace } from '../core/dom.js';
import { renderForceGraph } from '../components/force-graph.js';
import { badge, emptyState, errorNotice, field, pageHeader, panel, spinner } from '../components/ui.js';

export function mount(container, ctx) {
  const handoff = ctx.consumeHandoff();
  const question = h('input', {
    class: 'input input-wide',
    type: 'text',
    value: handoff?.question ?? '',
    placeholder: 'Mention entities, e.g. "Who owns BillingGateway?" (leave empty for the full graph)',
  });
  const stage = h('div', { class: 'results' });
  const details = h('div', { class: 'graph-details' }, emptyState('Click a node to see its connections.'));
  const summary = h('div', { class: 'badge-row' });
  const button = h('button', { type: 'button', class: 'btn btn-primary', onClick: run }, 'Highlight');

  append(container, 
    pageHeader(
      'Knowledge graph',
      'Entities and relationships extracted from the documents YOU are allowed to read. Mention entities in a question to light up seeds (amber) and spread relevance with Personalized PageRank (blue). Switch identity and the graph changes: restricted entities disappear. Relations are extracted with simple per-sentence rules, so some are wrong; spotting them is part of the exercise.',
    ),
    panel('Query', h('div', { class: 'controls' }, field('Highlight entities from', question), button)),
    h('div', { class: 'graph-layout' }, panel('Graph', h('div', { class: 'stack' }, summary, stage, legend())), panel('Selection', details)),
  );
  question.addEventListener('keydown', (event) => event.key === 'Enter' && run());

  async function run() {
    replace(stage, spinner('Building graph…'));
    try {
      const data = await ctx.api.get(API.GRAPH, { question: question.value.trim() });
      render(data);
    } catch (error) {
      replace(stage, errorNotice(error));
    }
  }

  function render(data) {
    replace(summary, 
      badge(`${data.nodes.length} entities`, 'neutral'),
      badge(`${data.edges.length} relationships`, 'neutral'),
      data.seeds.length ? badge(`${data.seeds.length} seed entities`, 'warn') : badge('no seeds matched', 'neutral'),
    );
    if (!data.nodes.length) {
      replace(stage, emptyState('Your identity has no readable entities.'));
      return;
    }
    replace(stage, renderForceGraph(data, { onSelect: (node) => showDetails(node, data) }));
  }

  function showDetails(node, data) {
    const labelOf = new Map(data.nodes.map((n) => [n.entity_id, n.label]));
    const links = data.edges
      .filter((e) => e.source === node.entity_id || e.target === node.entity_id)
      .map((e) => {
        const outgoing = e.source === node.entity_id;
        return { other: labelOf.get(outgoing ? e.target : e.source), relation: e.relation, outgoing, weight: e.weight };
      })
      .sort((a, b) => b.weight - a.weight);
    replace(details, 
      h('h4', { class: 'detail-title' }, node.label),
      h('div', { class: 'badge-row' }, node.is_seed && badge('seed', 'warn'), node.score > 0 && badge(`relevance ${node.score}`, 'info'), badge(`${node.degree} links`, 'neutral')),
      links.length
        ? h('ul', { class: 'link-list' }, links.map((l) => h('li', null, h('span', { class: 'rel' }, l.relation.toLowerCase().replaceAll('_', ' ')), ` ${l.outgoing ? '→' : '←'} `, h('strong', null, l.other))))
        : emptyState('No relationships.'),
    );
  }

  return { run, autorun: true };
}

function legend() {
  const dot = (color, text) =>
    h('span', { class: 'legend-item' }, h('span', { class: 'legend-dot', style: { background: color } }), text);
  return h('div', { class: 'legend' }, dot(L.SEED_COLOR, 'seed (matched in question)'), dot(L.HOT_NODE_COLOR, 'high PageRank relevance'), dot(L.BASE_NODE_COLOR, 'other entity'), h('span', { class: 'muted' }, 'Drag nodes · hover edges for relation'));
}
