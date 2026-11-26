import { API, LAB_EXAMPLES, OBSERVATION_PREVIEW_CHARS, REFLECTION_UTILITY_MAX, ROUTE_LABELS, STOP_REASON_BADGES, SUPPORT_BADGES } from '../constants.js';
import { renderAnswer } from '../components/answer.js';
import { loadAdvancedCatalog } from '../core/catalog.js';
import { h, replace } from '../core/dom.js';
import { statTile } from '../components/data.js';
import { mountQuestionLab } from '../components/runner.js';
import { badge, emptyState, field, panel } from '../components/ui.js';

export async function mount(container, ctx) {
  const { limits } = await loadAdvancedCatalog(ctx.api);
  return mountQuestionLab(container, ctx, {
    title: 'Agentic RAG',
    description:
      'A router chooses a plan, a decomposer splits compound questions, tools gather evidence, and a reflector grades every observation. A hard tool-call budget guarantees the loop always stops.',
    examples: LAB_EXAMPLES.AGENT,
    defaultQuestion: LAB_EXAMPLES.AGENT[0],
    buttonLabel: 'Run agent',
    busyLabel: 'Agent working…',
    controls: () => {
      const budget = h('input', { class: 'input', type: 'number', min: limits.agent_budget_min, max: limits.agent_budget_max, value: limits.agent_budget_default });
      return {
        nodes: [field('Tool-call budget', budget, `${limits.agent_budget_min}-${limits.agent_budget_max}`)],
        read: () => ({ max_tool_calls: Number(budget.value) || limits.agent_budget_default }),
      };
    },
    request: (question, options) => ctx.api.post(API.ADV_AGENT, { question, ...options }),
    render,
  });
}

function reflection(r) {
  if (!r) return null;
  const support = SUPPORT_BADGES[r.support] ?? { text: r.support, kind: 'neutral' };
  return h(
    'div',
    { class: 'badge-row' },
    badge(r.retrieve ? 'retrieval needed' : 'no retrieval needed', 'neutral'),
    badge(`${r.relevant.filter(Boolean).length}/${r.relevant.length} passages relevant`, 'neutral'),
    badge(support.text, support.kind),
    badge(`utility ${r.utility}/${REFLECTION_UTILITY_MAX}`, 'neutral'),
    badge(r.accepted ? 'accepted' : 'rejected', r.accepted ? 'good' : 'bad'),
  );
}

function render(results, run) {
  const stop = STOP_REASON_BADGES[run.stop_reason] ?? { text: run.stop_reason, kind: 'neutral' };
  replace(
    results,
    h(
      'div',
      { class: 'stat-row' },
      statTile('route', ROUTE_LABELS[run.route] ?? run.route),
      statTile('tool calls', `${run.tool_calls} / ${run.max_tool_calls}`, run.tool_calls >= run.max_tool_calls ? 'warn' : ''),
      statTile('stop reason', stop.text, stop.kind === 'good' ? 'good' : stop.kind === 'bad' ? 'bad' : 'warn'),
    ),
    panel(
      'Plan',
      h(
        'div',
        { class: 'stack' },
        h('p', null, run.route_reason),
        run.sub_questions.length
          ? h('ol', { class: 'order-list' }, run.sub_questions.map((q) => h('li', null, q)))
          : h('span', { class: 'muted' }, 'No decomposition: one step.'),
      ),
    ),
    panel(
      'Steps',
      run.steps.length
        ? h(
            'ol',
            { class: 'step-list' },
            run.steps.map((step) =>
              h(
                'li',
                { class: `step${step.ok ? '' : ' step-failed'}` },
                h('div', { class: 'step-head' }, badge(step.tool, 'info'), h('code', null, step.argument), !step.ok && badge('tool error', 'bad')),
                h('p', { class: 'step-observation' }, step.observation.length > OBSERVATION_PREVIEW_CHARS ? `${step.observation.slice(0, OBSERVATION_PREVIEW_CHARS)}…` : step.observation),
                reflection(step.reflection),
              ),
            ),
          )
        : emptyState('No tool was called.'),
    ),
    panel(
      'Answer',
      h(
        'div',
        { class: 'stack' },
        renderAnswer(run.answer, new Map(run.citations.map((c) => [c.chunk_id, c])), () => {}),
        run.citations.length
          ? h('div', { class: 'chips' }, h('span', { class: 'chips-label' }, 'Sources:'), run.citations.map((c) => h('span', { class: 'chip chip-static', title: c.chunk_id }, `${c.title} · ${c.section_path}`)))
          : null,
      ),
    ),
  );
}
