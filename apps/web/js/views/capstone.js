import { ABLATION_METRICS, API, EVAL_DECIMALS } from '../constants.js';
import { loadAdvancedCatalog } from '../core/catalog.js';
import { h, append, formatNumber, replace } from '../core/dom.js';
import { dataTable, metricBadge, note, verdict } from '../components/data.js';
import { badge, errorNotice, field, pageHeader, panel, spinner } from '../components/ui.js';

const KIB_DECIMALS = 1;

export async function mount(container, ctx) {
  const { limits } = await loadAdvancedCatalog(ctx.api);
  const floor = h('input', { class: 'input', type: 'number', min: 0, max: 1, step: 0.05, value: limits.capstone_min_context_recall });
  const tolerance = h('input', { class: 'input', type: 'number', min: 0, max: limits.capstone_tolerance_max, step: 0.01, value: limits.capstone_quality_tolerance });
  const scoreOut = h('div', { class: 'results' });
  const scoreBtn = h('button', { type: 'button', class: 'btn btn-primary', onClick: runScorecard }, 'Score candidates');
  const drillOut = h('div', { class: 'results' });
  const drillBtn = h('button', { type: 'button', class: 'btn btn-primary', onClick: runDrills }, 'Run release drills');

  append(
    container,
    pageHeader(
      'Capstone design review',
      'Pick an architecture with a written rule instead of a hunch, then prove the safety properties still hold before release.',
    ),
    panel(
      'Architecture scorecard',
      h(
        'div',
        { class: 'stack' },
        h('div', { class: 'controls' }, field('Minimum context recall', floor, 'hard floor'), field('Quality tolerance', tolerance, 'evidence-MRR gap to the best'), scoreBtn),
        scoreOut,
      ),
    ),
    panel('Release drills', h('div', { class: 'stack' }, h('div', { class: 'controls' }, drillBtn), drillOut), {
      subtitle: 'Each drill builds a fresh system and tries to break one guarantee.',
    }),
  );

  async function task(button, out, label, work) {
    button.disabled = true;
    replace(out, spinner(label));
    try {
      await work();
    } catch (error) {
      replace(out, errorNotice(error));
    } finally {
      button.disabled = false;
    }
  }

  function runScorecard() {
    return task(scoreBtn, scoreOut, 'Evaluating four candidate architectures…', async () => {
      const card = await ctx.api.post(API.ADV_SCORECARD, {
        min_context_recall: Number(floor.value),
        quality_tolerance: Number(tolerance.value),
      });
      replace(
        scoreOut,
        dataTable(
          ['Candidate', ...ABLATION_METRICS.map((m) => m.label), 'Index (KiB)', 'Decision'],
          card.candidates.map((c) => [
            h('div', null, h('strong', null, c.name), h('div', { class: 'cell-sub' }, c.description)),
            ...ABLATION_METRICS.map((m) => metricBadge(c.metrics[m.key], EVAL_DECIMALS)),
            formatNumber(c.index_kib, KIB_DECIMALS),
            h('div', null, c.name === card.chosen ? badge('CHOSEN', 'good') : badge(c.eligible ? 'eligible' : 'rejected', c.eligible ? 'info' : 'bad'), h('div', { class: 'cell-sub' }, c.verdict)),
          ]),
        ),
        card.chosen ? verdict(true, `Decision: ${card.chosen}`, card.reason) : verdict(false, 'No candidate qualifies', card.reason),
        note('The rule is explicit and reproducible: change the floor or the tolerance and the decision changes with it.'),
      );
    });
  }

  function runDrills() {
    return task(drillBtn, drillOut, 'Running drills…', async () => {
      const drills = await ctx.api.post(API.ADV_DRILLS);
      const failed = drills.filter((d) => !d.passed);
      replace(
        drillOut,
        verdict(!failed.length, `${drills.length - failed.length}/${drills.length} drills passed`, failed.length ? `Failing: ${failed.map((d) => d.name).join(', ')}` : 'Every guarantee held.'),
        dataTable(['Drill', 'Result', 'Evidence'], drills.map((d) => [d.name, badge(d.passed ? 'pass' : 'FAIL', d.passed ? 'good' : 'bad'), d.detail])),
      );
    });
  }
}
