import { API, DEFAULT_VIEW_ID, NAV_ITEMS, STORAGE_KEYS } from './constants.js';
import { ApiClient } from './core/api.js';
import { h, append, replace } from './core/dom.js';
import { createStore } from './core/store.js';
import { errorNotice, spinner } from './components/ui.js';
import * as agent from './views/agent.js';
import * as ask from './views/ask.js';
import * as capstone from './views/capstone.js';
import * as chat from './views/chat.js';
import * as chunking from './views/chunking.js';
import * as compare from './views/compare.js';
import * as context from './views/context.js';
import * as documents from './views/documents.js';
import * as embeddings from './views/embeddings.js';
import * as evalgate from './views/evalgate.js';
import * as evaluation from './views/evaluation.js';
import * as freshness from './views/freshness.js';
import * as graph from './views/graph.js';
import * as raptor from './views/raptor.js';
import * as security from './views/security.js';
import * as tour from './views/tour.js';

// Keys must match the ids in NAV_ITEMS (constants.js).
const VIEW_MODULES = {
  tour,
  ask,
  compare,
  chunking,
  graph,
  documents,
  evaluation,
  embeddings,
  context,
  raptor,
  agent,
  chat,
  evalgate,
  freshness,
  security,
  capstone,
};

const viewEl = document.getElementById('view');
const navEl = document.getElementById('nav');
const personaSelect = document.getElementById('persona-select');
const identityChip = document.getElementById('identity-chip');
const envChip = document.getElementById('env-chip');

const store = createStore({ config: null, personaId: null });
let handoff = null; // one-shot payload passed from a lesson to the next view
let activeCleanup = null;
let renderToken = 0;

const currentPersona = () => {
  const { config, personaId } = store.get();
  return config.personas.find((p) => p.persona_id === personaId);
};

const api = new ApiClient(() => {
  const { config } = store.get();
  if (!config) return {};
  const persona = currentPersona();
  const names = config.identity_headers;
  return {
    [names.tenant_id]: persona.tenant_id,
    [names.user_id]: persona.persona_id,
    [names.user_roles]: persona.roles.join(','),
  };
});

const ctx = {
  api,
  store,
  consumeHandoff() {
    const payload = handoff;
    handoff = null;
    return payload;
  },
  navigate(viewId, payload = null) {
    handoff = payload;
    if (location.hash === `#/${viewId}`) renderView();
    else location.hash = `#/${viewId}`;
  },
  runLesson(step) {
    selectPersona(step.persona_id, { rerender: false });
    ctx.navigate(step.view, { question: step.question, autorun: true });
  },
};

function currentViewId() {
  const id = location.hash.replace(/^#\//, '');
  return NAV_ITEMS.some((item) => item.id === id) ? id : DEFAULT_VIEW_ID;
}

function navLink(item, active) {
  return h(
    'a',
    { href: `#/${item.id}`, class: `nav-link${item.id === active ? ' nav-link-active' : ''}`, 'aria-current': item.id === active ? 'page' : null },
    h('span', { class: 'nav-label' }, item.label),
    h('span', { class: 'nav-hint' }, item.hint),
  );
}

function renderNav() {
  const active = currentViewId();
  const groups = [...new Set(NAV_ITEMS.map((item) => item.group))];
  replace(
    navEl,
    groups.map((group) => [
      h('div', { class: 'nav-group' }, group),
      NAV_ITEMS.filter((item) => item.group === group).map((item) => navLink(item, active)),
    ]),
  );
}

function renderIdentity() {
  const persona = currentPersona();
  personaSelect.value = persona.persona_id;
  replace(identityChip, 
    h('span', { class: 'identity-part' }, `tenant: ${persona.tenant_id}`),
    h('span', { class: 'identity-part' }, `roles: ${persona.roles.join(', ')}`),
  );
  identityChip.title = persona.description;
}

async function renderView() {
  const token = ++renderToken;
  activeCleanup?.();
  activeCleanup = null;
  renderNav();
  const container = h('div', { class: 'view-inner' });
  viewEl.replaceChildren(spinner('Loading…'));
  let outcome = null;
  try {
    outcome = await VIEW_MODULES[currentViewId()].mount(container, ctx);
  } catch (error) {
    container.replaceChildren(errorNotice(error));
  }
  if (token !== renderToken) {
    outcome?.cleanup?.();
    return;
  }
  viewEl.replaceChildren(container);
  viewEl.scrollTop = 0;
  activeCleanup = outcome?.cleanup ?? null;
  if (outcome?.autorun) outcome.run();
}

function selectPersona(personaId, { rerender = true } = {}) {
  store.set({ personaId });
  localStorage.setItem(STORAGE_KEYS.PERSONA, personaId);
  renderIdentity();
  if (rerender) renderView();
}

async function boot() {
  try {
    const config = await api.get(API.CONFIG);
    const saved = localStorage.getItem(STORAGE_KEYS.PERSONA);
    const initial = config.personas.some((p) => p.persona_id === saved) ? saved : config.default_persona_id;
    store.set({ config, personaId: initial });

    append(personaSelect, config.personas.map((p) => h('option', { value: p.persona_id }, p.label)));
    personaSelect.addEventListener('change', () => selectPersona(personaSelect.value));
    append(envChip, h('span', null, `model: ${config.llm_model}`), h('span', null, `vector store: ${config.vector_backend}`));

    renderIdentity();
    window.addEventListener('hashchange', renderView);
    await renderView();
  } catch (error) {
    viewEl.replaceChildren(
      errorNotice(error.status === 404 ? new Error('The lab UI is disabled on this server (RAG_LAB_MODE=false).') : error),
    );
  }
}

boot();
