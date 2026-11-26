import { ADMIN_ROLE, API, CLASSIFICATIONS, KNOWN_ROLES } from '../constants.js';
import { h, append, replace } from '../core/dom.js';
import { badge, emptyState, errorNotice, field, pageHeader, panel, spinner, toast } from '../components/ui.js';

const NEW_DOCUMENT = '__new__';

export async function mount(container, ctx) {
  const { config, personaId } = ctx.store.get();
  const persona = config.personas.find((p) => p.persona_id === personaId);
  const isAdmin = persona.roles.includes(ADMIN_ROLE);

  const matrixHost = h('div');
  const listHost = h('div');
  const readerHost = h('div', null, emptyState('Select a document to read it.'));
  const editorHost = h('div');

  append(container, 
    pageHeader(
      'Documents & access control',
      'Access is decided per document before retrieval. The matrix shows every identity against every document; your current identity is highlighted. Titles of documents you cannot read are never sent to your browser, except in this teaching matrix.',
    ),
    panel('Access matrix', matrixHost, { subtitle: 'Role AND tenant must both match. The last column belongs to a different company.' }),
    h('div', { class: 'two-col' }, panel('Readable by you', listHost), panel('Reader', readerHost)),
    panel('Admin: re-ingest & experiment', editorHost, {
      subtitle: 'Edit text or access and re-ingest. Stale chunks are replaced, caches invalidated and access changes apply at once.',
    }),
  );

  async function load() {
    replace(matrixHost, spinner());
    try {
      const [matrix, docs] = await Promise.all([ctx.api.get(API.ACCESS_MATRIX), ctx.api.get(API.DOCUMENTS)]);
      renderMatrix(matrix);
      renderList(docs);
      renderEditor(docs);
    } catch (error) {
      replace(matrixHost, errorNotice(error));
    }
  }

  function renderMatrix(matrix) {
    replace(matrixHost, 
      h(
        'div',
        { class: 'table-scroll' },
        h(
          'table',
          { class: 'table matrix' },
          h(
            'thead',
            null,
            h(
              'tr',
              null,
              h('th', null, 'Document'),
              matrix.personas.map((p) => h('th', { class: p.persona_id === personaId ? 'col-current' : '', title: `${p.tenant_id} · ${p.roles.join(', ')}` }, p.label)),
            ),
          ),
          h(
            'tbody',
            null,
            matrix.rows.map((row) =>
              h(
                'tr',
                null,
                h('td', null, h('div', { class: 'cell-title' }, row.title), h('div', { class: 'cell-sub' }, `${row.classification} · roles: ${row.allowed_roles.join(', ')}`)),
                matrix.personas.map((p) =>
                  h('td', { class: `cell-access ${row.access[p.persona_id] ? 'yes' : 'no'}${p.persona_id === personaId ? ' col-current' : ''}` }, row.access[p.persona_id] ? 'Allowed' : 'Denied'),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }

  function renderList(docs) {
    replace(listHost, 
      docs.length
        ? h(
            'ul',
            { class: 'doc-list' },
            docs.map((doc) =>
              h(
                'li',
                null,
                h(
                  'button',
                  { type: 'button', class: 'doc-item', onClick: () => openDocument(doc.doc_id) },
                  h('span', { class: 'doc-item-title' }, doc.title),
                  h('span', { class: 'badge-row' }, badge(doc.classification, doc.classification === 'public' ? 'good' : 'warn'), badge(`${doc.chunk_count} chunks`, 'neutral')),
                ),
              ),
            ),
          )
        : emptyState('This identity cannot read any document.'),
    );
  }

  async function openDocument(docId) {
    replace(readerHost, spinner());
    try {
      const doc = await ctx.api.get(`${API.DOCUMENTS}/${encodeURIComponent(docId)}`);
      replace(readerHost, h('h4', { class: 'detail-title' }, doc.title), h('pre', { class: 'doc-body' }, doc.content));
    } catch (error) {
      replace(readerHost, errorNotice(error));
    }
  }

  function renderEditor(docs) {
    replace(editorHost);
    if (!isAdmin) {
      append(editorHost, emptyState('Switch to "Platform admin" in the Acting as menu to edit documents.'));
      return;
    }
    const picker = h('select', { class: 'select' }, h('option', { value: NEW_DOCUMENT }, '+ New document'), docs.map((d) => h('option', { value: d.doc_id }, d.title)));
    const docId = h('input', { class: 'input', type: 'text', placeholder: 'doc_my_note' });
    const title = h('input', { class: 'input', type: 'text', placeholder: 'Title' });
    const body = h('textarea', { class: 'textarea textarea-code', rows: 7, placeholder: 'Document text (markdown)…' });
    const classification = h('select', { class: 'select' }, CLASSIFICATIONS.map((c) => h('option', { value: c }, c)));
    const roleBoxes = KNOWN_ROLES.map((role) => ({ role, box: h('input', { type: 'checkbox' }) }));
    const status = h('div');

    const loadSelected = async () => {
      if (picker.value === NEW_DOCUMENT) {
        for (const el of [docId, title, body]) el.value = '';
        docId.disabled = false;
        for (const { box } of roleBoxes) box.checked = false;
        return;
      }
      const doc = await ctx.api.get(`${API.DOCUMENTS}/${encodeURIComponent(picker.value)}`);
      docId.value = doc.doc_id;
      docId.disabled = true;
      title.value = doc.title;
      body.value = doc.content;
      classification.value = doc.classification;
      for (const { role, box } of roleBoxes) box.checked = doc.allowed_roles.includes(role);
    };
    picker.addEventListener('change', () => loadSelected().catch((e) => replace(status, errorNotice(e))));

    const save = async () => {
      replace(status, spinner('Re-ingesting…'));
      try {
        const result = await ctx.api.post(API.INGEST, {
          documents: [
            {
              doc_id: docId.value.trim(),
              title: title.value.trim(),
              content: body.value,
              tenant_id: persona.tenant_id,
              classification: classification.value,
              allowed_roles: roleBoxes.filter(({ box }) => box.checked).map(({ role }) => role),
            },
          ],
          force: false,
        });
        replace(status);
        toast(result.chunks_indexed ? `Re-indexed ${result.chunks_indexed} chunks` : 'No change detected: skipped (idempotent)', 'info');
        await load();
      } catch (error) {
        replace(status, errorNotice(error));
      }
    };

    const reset = async () => {
      try {
        const result = await ctx.api.post(API.RESET);
        toast(`Reset done: removed ${result.removed_documents} added documents`, 'info');
        await load();
      } catch (error) {
        replace(status, errorNotice(error));
      }
    };

    append(editorHost, 
      h(
        'div',
        { class: 'stack' },
        h('div', { class: 'controls' }, field('Document', picker), field('Document id', docId), field('Title', title)),
        body,
        h('div', { class: 'controls' }, field('Classification', classification), field('Allowed roles', h('div', { class: 'role-grid' }, roleBoxes.map(({ role, box }) => h('label', { class: 'toggle' }, box, h('span', null, role)))))),
        h('div', { class: 'controls' }, h('button', { type: 'button', class: 'btn btn-primary', onClick: save }, 'Re-ingest'), h('button', { type: 'button', class: 'btn', onClick: reset }, 'Reset lab data')),
        status,
      ),
    );
  }

  await load();
}
