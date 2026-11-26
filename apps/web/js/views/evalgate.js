import { ABLATION_METRICS, API, EVAL_DECIMALS } from '../constants.js';
import { loadAdvancedCatalog } from '../core/catalog.js';
import { h, append, formatNumber, replace } from '../core/dom.js';
import { dataTable, metricBadge, note, statTile, verdict } from '../components/data.js';
import { badge, errorNotice, field, pageHeader, panel, spinner } from '../components/ui.js';

const DELTA_DECIMALS = 3;

export async function mount(container, ctx) {
  const { strategies, default_strategies: defaults, datasets, default_dataset: defaultDataset, limits } = await loadAdvancedCatalog(ctx.api);

  const dataset = h('select', { class: 'select' }, datasets.map((id) => h('option', { value: id, selected: id === defaultDataset }, id)));
  const checks = strategies.map((s) => ({ s, box: h('input', { type: 'checkbox', checked: defaults.includes(s.strategy_id) }) }));
  const ablationOut = h('div', { class: 'results' });
  const ablationBtn = h('button', { type: 'button', class: 'btn btn-primary', onClick: runAblation }, 'Run ablation');

  const size = h('input', { class: 'input', type: 'number', min: limits.gate_chunk_size_min, max: limits.gate_chunk_size_max, value: limits.gate_chunk_size_default });
  const overlap = h('input', { class: 'input', type: 'number', min: 0, max: limits.gate_overlap_max, value: limits.gate_overlap_default });
  const tolerance = h('input', { class: 'input', type: 'number', min: 0, max: limits.gate_tolerance_max, step: 0.01, value: limits.gate_tolerance_default });
  const gateOut = h('div', { class: 'results' });
  const gateBtn = h('button', { type: 'button', class: 'btn btn-primary', onClick: runGate }, 'Run the gate');

  append(
    container,
    pageHeader(
      'Ablations & the CI regression gate',
      'An ablation runs the same questions through each retrieval strategy so you can see which component earns its cost. The gate then replays a baseline against a changed pipeline and fails the build when quality drops.',
    ),
    panel(
      'Ablation: what does each component buy?',
      h(
        'div',
        { class: 'stack' },
        h('div', { class: 'controls' }, field('Question set', dataset, 'golden = hand-written, synthetic = generated from chunks'), ablationBtn),
        h('div', { class: 'chips' }, h('span', { class: 'chips-label' }, 'Strategies:'), checks.map(({ s, box }) => h('label', { class: 'toggle', title: s.description }, box, s.label))),
        ablationOut,
      ),
    ),
    panel(
      'Regression gate: change the chunker, then check',
      h(
        'div',
        { class: 'stack' },
        h('div', { class: 'controls' }, field('Chunk size (tokens)', size, 'try 12 vs 200'), field('Overlap', overlap), field('Tolerance', tolerance, 'allowed drop per metric'), gateBtn),
        gateOut,
      ),
    ),
  );

  async function runAblation() {
    const chosen = checks.filter(({ box }) => box.checked).map(({ s }) => s.strategy_id);
    if (!chosen.length) return replace(ablationOut, errorNotice(new Error('Pick at least one strategy.')));
    ablationBtn.disabled = true;
    replace(ablationOut, spinner('Running every question through every strategy…'));
    try {
      renderAblation(await ctx.api.post(API.ADV_ABLATION, { dataset: dataset.value, strategies: chosen }));
    } catch (error) {
      replace(ablationOut, errorNotice(error));
    } finally {
      ablationBtn.disabled = false;
    }
  }

  function renderAblation(report) {
    const label = (id) => strategies.find((s) => s.strategy_id === id)?.label ?? id;
    const best = Object.fromEntries(ABLATION_METRICS.map((m) => [m.key, Math.max(...report.rows.map((r) => r[m.key]))]));
    replace(
      ablationOut,
      h('div', { class: 'stat-row' }, statTile('questions', String(report.case_count)), statTile('top-k', String(report.top_k))),
      dataTable(
        ['Strategy', ...ABLATION_METRICS.map((m) => m.label)],
        report.rows.map((row) => [
          h('strong', null, label(row.strategy)),
          ...ABLATION_METRICS.map((m) => h('span', null, metricBadge(row[m.key], EVAL_DECIMALS), row[m.key] === best[m.key] ? badge('best', 'good') : null)),
        ]),
      ),
      report.categories.length
        ? dataTable(
            ['Evidence MRR by question type', ...report.categories],
            report.rows.map((row) => [label(row.strategy), ...report.categories.map((c) => metricBadge(row.evidence_mrr_by_category[c] ?? 0, EVAL_DECIMALS))]),
          )
        : null,
      note('Evidence MRR checks that the right *passage* ranks high, not just the right document, so it exposes chunking damage that document-level metrics hide.'),
    );
  }

  async function runGate() {
    gateBtn.disabled = true;
    replace(gateOut, spinner('Rebuilding the index with the new chunker and re-evaluating…'));
    try {
      renderGate(
        await ctx.api.post(API.ADV_GATE, {
          chunk_size: Number(size.value),
          chunk_overlap: Number(overlap.value),
          tolerance: Number(tolerance.value),
        }),
      );
    } catch (error) {
      replace(gateOut, errorNotice(error));
    } finally {
      gateBtn.disabled = false;
    }
  }

  function renderGate(report) {
    const rows = Object.keys(report.baseline).map((metric) => {
      const delta = report.candidate[metric] - report.baseline[metric];
      return [
        metric,
        formatNumber(report.baseline[metric], EVAL_DECIMALS),
        formatNumber(report.candidate[metric], EVAL_DECIMALS),
        badge(`${delta >= 0 ? '+' : ''}${formatNumber(delta, DELTA_DECIMALS)}`, delta < -report.tolerance ? 'bad' : delta < 0 ? 'warn' : 'good'),
      ];
    });
    replace(
      gateOut,
      h('div', { class: 'stat-row' }, statTile('baseline chunks', String(report.baseline_chunk_count)), statTile('candidate chunks', String(report.candidate_chunk_count), 'warn')),
      dataTable(['Metric', 'Baseline', 'Candidate', 'Change'], rows),
      verdict(report.document_level.passed, 'Document-level gate (recall, MRR, nDCG)', report.document_level.passed ? 'Right documents still come back, so a coarse gate waves this change through.' : report.document_level.failures.join(' · ')),
      verdict(report.full.passed, 'Full gate (adds evidence MRR and context recall)', report.full.passed ? 'No metric dropped by more than the tolerance.' : report.full.failures.join(' · ')),
      note('A gate is only as sharp as its metrics: the document-level gate can pass while the evidence-level gate catches real damage.'),
    );
  }
}
