import { API, CHUNK_COLORS } from '../constants.js';
import { h, append, replace } from '../core/dom.js';
import { badge, errorNotice, field, pageHeader, panel, spinner } from '../components/ui.js';

const CUSTOM_SOURCE = '__custom__';
const DEBOUNCE_MS = 250;
const SAMPLE_TEXT = `# Rate limits

Requests are throttled per API key. Limits reset every minute.

| Plan | Sustained RPS | Burst RPS |
|------|---------------|-----------|
| Free | 5 | 10 |
| Pro | 50 | 120 |
| Enterprise | 500 | 1200 |

## Retries

Clients should back off exponentially with jitter. Never retry a 4xx response other than 429.`;

export async function mount(container, ctx) {
  const { config } = ctx.store.get();
  const limits = config.chunking;
  const documents = await ctx.api.get(API.DOCUMENTS);
  let activeChunker = config.chunkers[0].chunker_id;
  let timer = null;
  let customText = SAMPLE_TEXT;

  const source = h(
    'select',
    { class: 'select' },
    h('option', { value: CUSTOM_SOURCE }, 'Custom text (editable)'),
    documents.map((doc) => h('option', { value: doc.doc_id }, `${doc.title}`)),
  );
  if (documents.length) source.value = documents[0].doc_id;
  const text = h('textarea', { class: 'textarea textarea-code', rows: 8 }, SAMPLE_TEXT);
  const size = h('input', { type: 'range', min: limits.size_min, max: limits.size_max, value: limits.size_default });
  const overlap = h('input', { type: 'range', min: 0, max: limits.overlap_max, value: limits.overlap_default });
  const sizeLabel = h('span', { class: 'range-value' }, String(limits.size_default));
  const overlapLabel = h('span', { class: 'range-value' }, String(limits.overlap_default));
  const tabs = h('div', { class: 'segmented', role: 'tablist' });
  const output = h('div', { class: 'results' });
  const compareHost = h('div');

  const renderTabs = () =>
    replace(tabs, 
      config.chunkers.map((c) =>
        h(
          'button',
          {
            type: 'button',
            role: 'tab',
            'aria-selected': String(c.chunker_id === activeChunker),
            class: `seg${c.chunker_id === activeChunker ? ' seg-active' : ''}`,
            title: c.description,
            onClick: () => {
              activeChunker = c.chunker_id;
              renderTabs();
              refresh();
            },
          },
          c.label,
        ),
      ),
    );
  renderTabs();

  /** Show the chosen source in the text box: editable custom text, or the read-only document. */
  async function syncSource() {
    const custom = source.value === CUSTOM_SOURCE;
    text.disabled = !custom;
    text.classList.toggle('is-disabled', !custom);
    if (custom) {
      text.value = customText;
      return;
    }
    try {
      const doc = await ctx.api.get(`${API.DOCUMENTS}/${encodeURIComponent(source.value)}`);
      text.value = doc.content;
    } catch (error) {
      replace(output, errorNotice(error));
    }
  }

  const requestBody = (chunkerId) => ({
    chunker_id: chunkerId,
    chunk_size: Number(size.value),
    overlap: Number(overlap.value),
    ...(source.value === CUSTOM_SOURCE ? { text: text.value } : { doc_id: source.value }),
  });

  async function refresh() {
    sizeLabel.textContent = size.value;
    overlapLabel.textContent = overlap.value;
    if (source.value === CUSTOM_SOURCE && text.value.trim().length < 20) {
      replace(output, h('div', { class: 'empty' }, 'Enter at least a sentence of text.'));
      return;
    }
    replace(output, spinner());
    try {
      renderPreview(await ctx.api.post(API.CHUNK_PREVIEW, requestBody(activeChunker)));
    } catch (error) {
      replace(output, errorNotice(error));
    }
  }

  const refreshSoon = () => {
    clearTimeout(timer);
    timer = setTimeout(refresh, DEBOUNCE_MS);
  };
  for (const control of [text, size, overlap]) {
    control.addEventListener('input', refreshSoon);
  }
  text.addEventListener('input', () => {
    if (source.value === CUSTOM_SOURCE) customText = text.value;
  });
  source.addEventListener('change', async () => {
    await syncSource();
    refresh();
  });

  function renderPreview(preview) {
    replace(output, 
      h(
        'div',
        { class: 'stat-row' },
        stat('Chunks', preview.chunk_count),
        stat('Mean tokens', preview.mean_tokens),
        stat('Largest', preview.max_tokens),
        stat('Broken tables', preview.orphaned_table_chunks, preview.orphaned_table_chunks ? 'bad' : 'good'),
      ),
      h(
        'div',
        { class: 'chunk-list' },
        preview.chunks.map((chunk) =>
          h(
            'article',
            { class: 'chunk', style: { background: CHUNK_COLORS[chunk.index % CHUNK_COLORS.length] } },
            h(
              'header',
              { class: 'chunk-head' },
              h('strong', null, `#${chunk.index + 1}`),
              h('span', { class: 'chunk-path' }, chunk.section_path),
              badge(`${chunk.token_count} tokens`, 'neutral'),
              chunk.has_parent && badge(`parent: ${chunk.parent_token_count} tokens`, 'info'),
              chunk.orphaned_table_rows && badge('table rows without header', 'bad'),
            ),
            h('pre', { class: 'chunk-body' }, chunk.content),
            chunk.contextual_prefix && h('div', { class: 'chunk-prefix' }, `Embedded with context: ${chunk.contextual_prefix}`),
          ),
        ),
      ),
    );
  }

  async function compareAll() {
    replace(compareHost, spinner('Running all strategies…'));
    try {
      const previews = await Promise.all(config.chunkers.map((c) => ctx.api.post(API.CHUNK_PREVIEW, requestBody(c.chunker_id))));
      replace(compareHost, 
        h(
          'table',
          { class: 'table' },
          h('thead', null, h('tr', null, ['Strategy', 'Chunks', 'Mean tokens', 'Largest', 'Broken tables'].map((t) => h('th', null, t)))),
          h(
            'tbody',
            null,
            previews.map((p, i) =>
              h(
                'tr',
                null,
                h('td', null, config.chunkers[i].label),
                h('td', { class: 'num' }, p.chunk_count),
                h('td', { class: 'num' }, p.mean_tokens),
                h('td', { class: 'num' }, p.max_tokens),
                h('td', null, p.orphaned_table_chunks ? badge(`${p.orphaned_table_chunks} broken`, 'bad') : badge('intact', 'good')),
              ),
            ),
          ),
        ),
      );
    } catch (error) {
      replace(compareHost, errorNotice(error));
    }
  }

  append(container, 
    pageHeader(
      'Chunking lab',
      'Chunking decides what a retriever can ever find. Pick a source, switch strategy and watch where the boundaries fall. Fixed windows tear tables apart; structure-aware chunking keeps them whole.',
    ),
    panel(
      'Source & parameters',
      h(
        'div',
        { class: 'stack' },
        h('div', { class: 'controls' }, field('Source', source)),
        text,
        h(
          'div',
          { class: 'controls' },
          field('Chunk size (tokens)', h('div', { class: 'range-row' }, size, sizeLabel)),
          field('Overlap (tokens)', h('div', { class: 'range-row' }, overlap, overlapLabel)),
        ),
      ),
    ),
    panel('Strategy', h('div', { class: 'stack' }, tabs, output)),
    panel(
      'Side-by-side statistics',
      h('div', { class: 'stack' }, h('button', { type: 'button', class: 'btn', onClick: compareAll }, 'Compare all strategies'), compareHost),
    ),
  );
  await syncSource();
  await refresh();
  return { cleanup: () => clearTimeout(timer) };
}

function stat(label, value, kind) {
  return h('div', { class: `stat${kind ? ` stat-${kind}` : ''}` }, h('div', { class: 'stat-value' }, String(value)), h('div', { class: 'stat-label' }, label));
}
