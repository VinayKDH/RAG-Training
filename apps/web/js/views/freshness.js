import { API } from '../constants.js';
import { loadAdvancedCatalog } from '../core/catalog.js';
import { h, replace } from '../core/dom.js';
import { column, note, statTile } from '../components/data.js';
import { mountQuestionLab } from '../components/runner.js';
import { badge, docChip, createDocColorizer, emptyState, field } from '../components/ui.js';

const SCORE_DECIMALS = 3;

export async function mount(container, ctx) {
  const { freshness_scenarios: scenarios, default_freshness_scenario: defaultScenario, limits } = await loadAdvancedCatalog(ctx.api);
  const scenarioOf = (id) => scenarios.find((s) => s.scenario_id === id);
  const descriptionEl = h('p', { class: 'field-hint' });

  return mountQuestionLab(container, ctx, {
    title: 'Freshness: supersession per reader',
    description:
      'When a newer policy declares it supersedes an older one, the old one should disappear, but only for readers who are allowed to see the new one. Everyone else must keep getting the old answer. Switch identity in the top bar and run it again.',
    defaultQuestion: scenarioOf(defaultScenario).question,
    buttonLabel: 'Apply freshness policy',
    busyLabel: 'Retrieving, then applying the policy…',
    controls: ({ setQuestion }) => {
      const scenario = h(
        'select',
        { class: 'select' },
        scenarios.map((s) => h('option', { value: s.scenario_id, selected: s.scenario_id === defaultScenario }, s.label)),
      );
      const weight = h('input', { class: 'input', type: 'number', min: 0, max: limits.freshness_weight_max, step: 0.1, value: limits.freshness_weight_default });
      const sync = () => (descriptionEl.textContent = scenarioOf(scenario.value).description);
      scenario.addEventListener('change', () => {
        sync();
        setQuestion(scenarioOf(scenario.value).question);
      });
      sync();
      return {
        nodes: [field('Scenario', scenario), field('Recency weight', weight, '0 = ignore dates'), descriptionEl],
        read: () => ({ scenario_id: scenario.value, recency_weight: Number(weight.value) }),
      };
    },
    request: (question, options) => ctx.api.post(API.ADV_FRESHNESS, { question, ...options }),
    render,
  });
}

function hits(list, colorOf) {
  if (!list.length) return emptyState('Nothing readable for this identity.');
  return h(
    'ol',
    { class: 'hit-list' },
    list.map((hit) =>
      h(
        'li',
        { class: 'hit', style: { '--doc-color': colorOf(hit.doc_id) } },
        h('div', { class: 'hit-top' }, h('span', { class: 'hit-rank' }, `#${hit.rank}`), docChip(hit.doc_id, colorOf), hit.effective_date && badge(hit.effective_date, 'neutral'), hit.supersedes && badge(`supersedes ${hit.supersedes}`, 'info'), h('span', { class: 'num' }, hit.score.toFixed(SCORE_DECIMALS))),
        h('p', { class: 'hit-excerpt' }, hit.excerpt),
      ),
    ),
  );
}

function render(results, data) {
  const colorOf = createDocColorizer();
  replace(
    results,
    h(
      'div',
      { class: 'stat-row' },
      statTile('today', data.today),
      statTile('superseded (visible to you)', String(data.superseded_doc_ids.length), data.superseded_doc_ids.length ? 'good' : ''),
      statTile('removed from results', data.removed_doc_ids.length ? data.removed_doc_ids.join(', ') : 'none', data.removed_doc_ids.length ? 'warn' : ''),
    ),
    h('div', { class: 'compare-pair' }, column('Before the freshness policy', hits(data.before, colorOf)), column('After', hits(data.after, colorOf), 'accent')),
    note(
      data.superseded_doc_ids.length
        ? 'The newer document is readable by this identity, so the superseded one was dropped.'
        : 'This identity cannot read any newer replacement, so nothing was removed: hiding the old policy would leave them with no answer, or reveal that a restricted policy exists.',
    ),
  );
}
