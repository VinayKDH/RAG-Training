import { API, LAB_EXAMPLES, TREE_TEXT_PREVIEW_CHARS } from '../constants.js';
import { loadAdvancedCatalog } from '../core/catalog.js';
import { h, replace } from '../core/dom.js';
import { column, note, statTile } from '../components/data.js';
import { hitList } from '../components/hits.js';
import { mountQuestionLab } from '../components/runner.js';
import { badge, createDocColorizer, docChip, emptyState, field, panel } from '../components/ui.js';

const LEAF_LEVEL = 0;

export async function mount(container, ctx) {
  const [tree, { limits }] = await Promise.all([ctx.api.get(API.ADV_RAPTOR), loadAdvancedCatalog(ctx.api)]);
  const colorOf = createDocColorizer();
  const levelBadge = (hit) => badge(hit.level === LEAF_LEVEL ? 'leaf' : `summary L${hit.level}`, hit.level === LEAF_LEVEL ? 'neutral' : 'info');

  return mountQuestionLab(container, ctx, {
    title: 'RAPTOR summary tree',
    description:
      'Chunks are clustered and summarised, level after level, so broad questions can hit a summary while narrow ones still hit a leaf. Summaries are built per access partition, so a summary can never leak a document you cannot read.',
    intro: [treePanel(tree, colorOf)],
    panelTitle: 'Search the tree',
    examples: LAB_EXAMPLES.RAPTOR,
    defaultQuestion: LAB_EXAMPLES.RAPTOR[0],
    buttonLabel: 'Search',
    busyLabel: 'Searching leaves and summaries…',
    controls: () => {
      const topK = h('input', { class: 'input', type: 'number', min: 1, max: limits.late_top_k_max, value: limits.late_top_k_default });
      return { nodes: [field('Hits per lane', topK)], read: () => ({ top_k: Number(topK.value) || limits.late_top_k_default }) };
    },
    request: (question, options) => ctx.api.post(API.ADV_RAPTOR_SEARCH, { question, ...options }),
    render: (results, data) =>
      replace(
        results,
        h(
          'div',
          { class: 'lane-grid' },
          column('Leaf chunks (hybrid)', hitList(data.leaf_hits, colorOf, { decorate: levelBadge })),
          column('Summary nodes only', hitList(data.summary_hits, colorOf, { decorate: levelBadge, empty: 'No summary is readable for this identity.' }), 'accent'),
          column('Fused (collapsed tree)', hitList(data.fused_hits, colorOf, { decorate: levelBadge }), 'accent'),
        ),
      ),
  });
}

function treePanel(tree, colorOf) {
  const levels = Object.entries(tree.level_counts);
  const byLevel = tree.nodes.reduce((groups, node) => ({ ...groups, [node.level]: [...(groups[node.level] ?? []), node] }), {});
  return panel(
    'The tree this identity can see',
    h(
      'div',
      { class: 'stack' },
      h(
        'div',
        { class: 'stat-row' },
        statTile('readable leaf chunks', String(tree.visible_leaf_count)),
        ...levels.map(([level, count]) => statTile(`level ${level} summaries`, String(count))),
        statTile('hidden from you', `${tree.hidden_node_count} nodes`, tree.hidden_node_count ? 'warn' : ''),
        statTile('ACL violations', String(tree.acl_violations.length), tree.acl_violations.length ? 'bad' : 'good'),
      ),
      note('Switch the identity (top bar) and the tree shrinks: nodes built from documents you cannot read are not even listed.'),
      levels.length
        ? levels.map(([level]) =>
            h(
              'details',
              { class: 'tree-level' },
              h('summary', null, `Level ${level} (${byLevel[level].length} summaries)`),
              h(
                'ul',
                { class: 'doc-list' },
                byLevel[level].map((node) =>
                  h(
                    'li',
                    { class: 'tree-node' },
                    h('div', { class: 'chips' }, node.source_doc_ids.map((id) => docChip(id, colorOf)), badge(node.classification, 'neutral'), badge(`${node.child_ids.length} children`, 'info')),
                    h('p', { class: 'hit-excerpt hit-excerpt-full' }, node.text.length > TREE_TEXT_PREVIEW_CHARS ? `${node.text.slice(0, TREE_TEXT_PREVIEW_CHARS)}…` : node.text),
                  ),
                ),
              ),
            ),
          )
        : emptyState('No summary nodes are readable for this identity.'),
    ),
  );
}
