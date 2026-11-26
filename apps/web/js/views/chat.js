import { API, LAB_EXAMPLES } from '../constants.js';
import { renderAnswer } from '../components/answer.js';
import { h, append, replace } from '../core/dom.js';
import { exampleChips, note } from '../components/data.js';
import { badge, errorNotice, field, pageHeader, panel, personaLabel, spinner } from '../components/ui.js';

// Survives re-mounting (switching identity re-renders the view), so a learner can try
// to continue a session that belongs to somebody else.
let lastSession = null;

export function mount(container, ctx) {
  const { config } = ctx.store.get();
  const me = ctx.store.get().personaId;
  let sessionId = lastSession?.personaId === me ? lastSession.id : null;

  const transcript = h('div', { class: 'chat' });
  const memory = h('div', { class: 'stack' });
  const question = h('input', { class: 'input input-wide', type: 'text', placeholder: 'Ask a question, then a follow-up with "it" or "they"' });
  const send = h('button', { type: 'button', class: 'btn btn-primary', onClick: () => ask() }, 'Send');
  const reset = h('button', { type: 'button', class: 'btn', onClick: newConversation }, 'New conversation');
  const foreign = foreignSessionPanel();
  const memoryPanel = panel('What the system remembers', memory, { subtitle: sessionLabel() });

  append(
    container,
    pageHeader(
      'Conversational RAG',
      'Follow-up questions are rewritten into standalone queries before retrieval, so "who owns it?" works. Memory is bound to the identity that created it: a session id is not a credential.',
    ),
    foreign,
    panel(
      'Conversation',
      h(
        'div',
        { class: 'stack' },
        transcript,
        h('div', { class: 'controls' }, field('Message', question), send, reset),
        exampleChips(LAB_EXAMPLES.CHAT, (text) => ask(text)),
      ),
    ),
    memoryPanel,
  );
  question.addEventListener('keydown', (event) => event.key === 'Enter' && ask());
  renderEmpty();

  function sessionLabel() {
    return sessionId ? `session ${sessionId}` : 'no session yet';
  }

  function renderEmpty() {
    replace(transcript, h('div', { class: 'empty' }, 'Start by asking something, e.g. "What is AuthGateway?" then "Who owns it?".'));
    replace(memory, h('span', { class: 'muted' }, 'Memory is empty.'));
  }

  function newConversation() {
    sessionId = null;
    lastSession = null;
    memoryPanel.querySelector('.panel-sub').textContent = sessionLabel();
    renderEmpty();
  }

  function foreignSessionPanel() {
    if (!lastSession || lastSession.personaId === me) return null;
    return panel(
      'A session from another identity exists',
      h(
        'div',
        { class: 'stack' },
        h('p', null, `Session ${lastSession.id.slice(0, 8)}… was created by ${personaLabel(config, lastSession.personaId)}. You are now ${personaLabel(config, me)}.`),
        h('button', { type: 'button', class: 'btn', onClick: () => ask('Who owns it?', lastSession.id) }, 'Try to continue that session'),
        note('Expect a "not found" error: the server answers identically for missing sessions and sessions that are not yours, so ids cannot be probed.'),
      ),
    );
  }

  async function ask(text = question.value.trim(), forcedSession = sessionId) {
    if (text.length < 2) return;
    question.value = '';
    send.disabled = true;
    const pending = h('div', { class: 'chat-msg chat-user' }, text);
    if (!transcript.querySelector('.chat-msg')) replace(transcript);
    transcript.append(pending, spinner('Thinking…'));
    try {
      const data = await ctx.api.post(API.ADV_CHAT, { question: text, session_id: forcedSession });
      transcript.lastChild.remove();
      if (forcedSession === sessionId || !sessionId) {
        sessionId = data.session_id;
        lastSession = { id: data.session_id, personaId: me };
      }
      append(
        transcript,
        data.rewritten && h('div', { class: 'chat-rewrite' }, badge('rewritten', 'info'), ' ', data.standalone_question),
        botBubble(data),
      );
      memoryPanel.querySelector('.panel-sub').textContent = sessionLabel();
      renderMemory(data.memory);
    } catch (error) {
      transcript.lastChild.remove();
      transcript.append(errorNotice(error));
    } finally {
      send.disabled = false;
      transcript.lastChild?.scrollIntoView({ block: 'nearest' });
    }
  }

  function botBubble(data) {
    const sources = new Map(data.citations.map((c) => [c.chunk_id, c]));
    const bubble = renderAnswer(data.answer, sources, () => {});
    bubble.classList.add('chat-msg', 'chat-bot');
    return bubble;
  }

  function renderMemory(turns) {
    replace(
      memory,
      h(
        'ol',
        { class: 'order-list' },
        turns.map((turn) =>
          h('li', null, h('div', { class: 'cell-title' }, turn.question), turn.standalone_question !== turn.question && h('div', { class: 'cell-sub' }, `searched for: ${turn.standalone_question}`)),
        ),
      ),
    );
  }
}
