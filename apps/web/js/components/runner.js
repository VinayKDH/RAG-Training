import { h, append, replace } from '../core/dom.js';
import { errorNotice, field, pageHeader, panel, spinner } from './ui.js';
import { exampleChips } from './data.js';

const MIN_QUESTION_LENGTH = 2;

/**
 * Shared scaffold for "type a question, press a button, inspect the result" labs.
 *
 * spec: { title, description, examples, defaultQuestion, buttonLabel, busyLabel, placeholder,
 *         controls?: ({ handoff, setQuestion }) => ({ nodes, read }), intro?: Node[], request(question, options, handoff),
 *         render(resultsEl, data) }
 * Returns the `{ run, autorun }` object the router understands (guided-tour lessons auto-run).
 */
export function mountQuestionLab(container, ctx, spec) {
  const handoff = ctx.consumeHandoff();
  const question = h('input', {
    class: 'input input-wide',
    type: 'text',
    value: handoff?.question ?? spec.defaultQuestion ?? '',
    placeholder: spec.placeholder ?? '',
  });
  const extra = spec.controls?.({ handoff, setQuestion: (text) => (question.value = text) }) ?? { nodes: [], read: () => ({}) };
  const results = h('div', { class: 'results' });
  const button = h('button', { type: 'button', class: 'btn btn-primary', onClick: run }, spec.buttonLabel ?? 'Run');

  append(
    container,
    pageHeader(spec.title, spec.description),
    ...(spec.intro ?? []),
    panel(
      spec.panelTitle ?? 'Question',
      h(
        'div',
        { class: 'stack' },
        h('div', { class: 'controls' }, field('Question', question), ...extra.nodes, button),
        spec.examples && exampleChips(spec.examples, (text) => {
          question.value = text;
          run();
        }),
      ),
    ),
    results,
  );
  question.addEventListener('keydown', (event) => event.key === 'Enter' && run());

  async function run() {
    const text = question.value.trim();
    if (text.length < MIN_QUESTION_LENGTH) return;
    button.disabled = true;
    replace(results, spinner(spec.busyLabel));
    try {
      spec.render(results, await spec.request(text, extra.read()));
    } catch (error) {
      replace(results, errorNotice(error));
    } finally {
      button.disabled = false;
    }
  }

  return { run, autorun: Boolean(handoff?.autorun) };
}
