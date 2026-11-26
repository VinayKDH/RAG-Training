import { NAV_ITEMS } from '../constants.js';
import { h, append } from '../core/dom.js';
import { badge, pageHeader, personaLabel } from '../components/ui.js';

export function mount(container, ctx) {
  const { config } = ctx.store.get();
  const viewLabel = (id) => NAV_ITEMS.find((item) => item.id === id)?.label ?? id;

  const cards = config.tour_steps.map((step) =>
    h(
      'article',
      { class: 'tour-card' },
      h('h3', null, step.title),
      h('p', { class: 'tour-lesson' }, step.lesson),
      h(
        'div',
        { class: 'tour-meta' },
        badge(`as ${personaLabel(config, step.persona_id)}`, 'info'),
        badge(`opens ${viewLabel(step.view)}`, 'neutral'),
      ),
      h('blockquote', { class: 'tour-question' }, step.question),
      h(
        'button',
        {
          type: 'button',
          class: 'btn btn-primary',
          onClick: () => ctx.runLesson(step),
        },
        'Try it',
      ),
    ),
  );

  append(container, 
    pageHeader(
      'Learn RAG by doing',
      'Each lesson switches identity, pre-fills a question and takes you to the right tool. Run them in order; every one demonstrates a different production concern.',
    ),
    h('div', { class: 'tour-grid' }, cards),
    h(
      'p',
      { class: 'footnote' },
      'The sandbox uses a deterministic offline model, so answers are reproducible. ',
      'Set RAG_LLM_PROVIDER to use a real LLM; the UI does not change.',
    ),
  );
}
