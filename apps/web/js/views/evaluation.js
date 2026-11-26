import { API, EVAL_DECIMALS, EVAL_METRICS } from '../constants.js';
import { h, append, formatNumber, replace } from '../core/dom.js';
import { badge, errorNotice, pageHeader, panel, spinner } from '../components/ui.js';

const GOOD_THRESHOLD = 0.8;
const OK_THRESHOLD = 0.5;
const PERCENT = 100;

const kindFor = (value) => (value >= GOOD_THRESHOLD ? 'good' : value >= OK_THRESHOLD ? 'warn' : 'bad');

export function mount(container, ctx) {
  const results = h('div', { class: 'results' });
  const button = h('button', { type: 'button', class: 'btn btn-primary', onClick: run }, 'Run golden evaluation');

  append(container, 
    pageHeader(
      'Evaluation',
      'Measure instead of guess. The golden set holds questions with known source documents and keywords; the run scores retrieval (Recall, MRR, nDCG) and generation (faithfulness, keyword coverage). Note the set is tiny: use it to learn the metrics, not to certify a system.',
    ),
    panel('Run', h('div', { class: 'controls' }, button)),
    results,
  );

  async function run() {
    button.disabled = true;
    replace(results, spinner('Evaluating every golden question…'));
    try {
      const [summary, metrics] = await Promise.all([ctx.api.post(API.EVALUATE), ctx.api.get(API.METRICS)]);
      render(summary, metrics);
    } catch (error) {
      replace(results, errorNotice(error));
    } finally {
      button.disabled = false;
    }
  }

  function render(summary, metrics) {
    const means = {
      recall_at_k: summary.mean_recall_at_k,
      mrr: summary.mean_mrr,
      ndcg_at_k: summary.mean_ndcg_at_k,
      faithfulness: summary.mean_faithfulness,
      keyword_coverage: summary.mean_keyword_coverage,
    };
    replace(results, 
      h(
        'div',
        { class: 'stat-row' },
        EVAL_METRICS.map(({ key, label }) =>
          h('div', { class: `stat stat-${kindFor(means[key])}` }, h('div', { class: 'stat-value' }, `${Math.round(means[key] * PERCENT)}%`), h('div', { class: 'stat-label' }, `mean ${label}`)),
        ),
      ),
      panel(
        `Per-case results (${summary.cases_evaluated})`,
        h(
          'div',
          { class: 'table-scroll' },
          h(
            'table',
            { class: 'table' },
            h('thead', null, h('tr', null, h('th', null, 'Question'), EVAL_METRICS.map((m) => h('th', null, m.label)))),
            h(
              'tbody',
              null,
              summary.reports.map((r) =>
                h('tr', null, h('td', null, h('div', { class: 'cell-title' }, r.question), h('div', { class: 'cell-sub' }, r.case_id)), EVAL_METRICS.map((m) => h('td', null, badge(formatNumber(r[m.key], EVAL_DECIMALS), kindFor(r[m.key]))))),
              ),
            ),
          ),
        ),
      ),
      panel('Operational metrics', h('pre', { class: 'doc-body' }, JSON.stringify(metrics, null, 2))),
    );
  }
}
