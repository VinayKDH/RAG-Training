import { API, LAB_EXAMPLES, PERCENT, ROUGH_DECIMALS } from '../constants.js';
import { loadAdvancedCatalog } from '../core/catalog.js';
import { h, formatNumber, replace } from '../core/dom.js';
import { column, dataTable, metricBadge, note, statTile } from '../components/data.js';
import { hitList } from '../components/hits.js';
import { mountQuestionLab } from '../components/runner.js';
import { createDocColorizer, errorNotice, field, panel, scoreBar } from '../components/ui.js';

const RATIO_DECIMALS = 2;
const BYTES_DECIMALS = 0;

export async function mount(container, ctx) {
  const [report, { limits }] = await Promise.all([ctx.api.get(API.ADV_COMPRESSION), loadAdvancedCatalog(ctx.api)]);
  const late = mountQuestionLab(container, ctx, {
    title: 'Vectors & late interaction',
    description:
      'Part 1 shows what shrinking vectors costs in recall. Part 2 compares one-vector-per-chunk search with a ColBERT-style multi-vector index that matches token by token.',
    intro: [compressionPanel(report)],
    panelTitle: 'Late interaction (MaxSim)',
    examples: LAB_EXAMPLES.LATE,
    defaultQuestion: LAB_EXAMPLES.LATE[0],
    buttonLabel: 'Search both ways',
    busyLabel: 'Scoring every token…',
    controls: () => {
      const topK = h('input', {
        class: 'input',
        type: 'number',
        min: 1,
        max: limits.late_top_k_max,
        value: limits.late_top_k_default,
      });
      return { nodes: [field('Hits per lane', topK)], read: () => ({ top_k: Number(topK.value) || limits.late_top_k_default }) };
    },
    request: (question, options) => ctx.api.post(API.ADV_LATE, { question, ...options }),
    render: renderLate,
  });
  return late;
}

function compressionPanel(report) {
  const rows = report.schemes.map((scheme) => [
    h('code', null, scheme.scheme),
    String(scheme.dimensions),
    formatNumber(scheme.bytes_per_vector, BYTES_DECIMALS),
    `${formatNumber(scheme.compression_ratio, RATIO_DECIMALS)}×`,
    h('div', null, scoreBar(scheme.recall_at_k, 1), metricBadge(scheme.recall_at_k, RATIO_DECIMALS)),
  ]);
  const curve = report.oversample_curve.map((point) => [
    `${point.oversample}×`,
    String(point.candidates),
    h('div', null, scoreBar(point.recall_at_k, 1), metricBadge(point.recall_at_k, RATIO_DECIMALS)),
  ]);
  return panel(
    'Compression: memory saved vs recall kept',
    h(
      'div',
      { class: 'stack' },
      h(
        'div',
        { class: 'stat-row' },
        statTile('sentence vectors', String(report.vector_count)),
        statTile('noisy test queries', String(report.query_count)),
        statTile('dimensions', String(report.dimension)),
        statTile('recall measured at k', String(report.k)),
      ),
      dataTable(['Scheme', 'Dims', 'Bytes / vector', 'Smaller by', `Recall@${report.k} vs exact`], rows),
      h('h4', null, 'Binary quantisation: oversample, then rescore with full vectors'),
      dataTable(['Oversample', 'Candidates rescored', 'Recall'], curve),
      note(
        'Plain truncation is crude; the "matryoshka_emulated" rows rotate the space first, mimicking a model trained so its leading dimensions carry the most information. int8 is almost free; 1-bit needs the rescore step.',
      ),
    ),
  );
}

function renderLate(results, data) {
  const colorOf = createDocColorizer();
  const ratio = data.stored_vectors / Math.max(1, data.chunk_count);
  replace(
    results,
    h(
      'div',
      { class: 'stat-row' },
      statTile('multi-vector index', `${data.stored_vectors} vectors`),
      statTile('single-vector index', `${data.chunk_count} vectors`),
      statTile('storage cost', `${formatNumber(ratio, 1)}×`, 'warn'),
    ),
    h(
      'div',
      { class: 'compare-pair' },
      column('Dense: one vector per chunk', hitList(data.dense_hits, colorOf)),
      column('Late interaction: MaxSim over tokens', hitList(data.late_hits, colorOf), 'accent'),
    ),
    data.matches.length
      ? panel(
          'Why the top late-interaction hit matched',
          dataTable(
            ['Query token', 'Best document token', 'Similarity'],
            data.matches.map((m) => [
              h('code', null, m.query_token),
              h('code', null, m.document_token),
              h('div', null, scoreBar(Math.max(0, m.similarity), 1), String(formatNumber(m.similarity, ROUGH_DECIMALS))),
            ]),
          ),
          { subtitle: `Chunk ${data.explained_chunk_id}. MaxSim sums each query token's best match (${PERCENT}% = identical).` },
        )
      : errorNoMatches(),
  );
}

function errorNoMatches() {
  return errorNotice(new Error('No readable chunks matched this query for the current identity.'));
}
