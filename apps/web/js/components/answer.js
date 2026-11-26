import { CHUNK_ID_PATTERN } from '../constants.js';
import { h } from '../core/dom.js';

/**
 * Render an answer, turning inline `[chunk_id]` markers into clickable citation chips.
 * Text is inserted as text nodes only.
 */
export function renderAnswer(answer, citationsByChunk, onCitationClick) {
  const container = h('div', { class: 'answer' });
  let cursor = 0;
  for (const match of answer.matchAll(CHUNK_ID_PATTERN)) {
    if (match.index > cursor) container.append(answer.slice(cursor, match.index));
    const chunkId = match[1];
    const known = citationsByChunk.has(chunkId);
    container.append(
      h(
        'button',
        {
          type: 'button',
          class: `cite-chip${known ? '' : ' cite-chip-unknown'}`,
          title: known ? citationsByChunk.get(chunkId).title : 'Citation not in returned sources',
          onClick: () => known && onCitationClick(chunkId),
        },
        `[${citationNumber(chunkId, citationsByChunk)}]`,
      ),
    );
    cursor = match.index + match[0].length;
  }
  if (cursor < answer.length) container.append(answer.slice(cursor));
  return container;
}

function citationNumber(chunkId, citationsByChunk) {
  const ids = [...citationsByChunk.keys()];
  const index = ids.indexOf(chunkId);
  return index === -1 ? '?' : index + 1;
}
