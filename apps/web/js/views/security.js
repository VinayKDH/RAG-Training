import { API } from '../constants.js';
import { h, append, replace } from '../core/dom.js';
import { dataTable, exampleChips, note, statTile } from '../components/data.js';
import { badge, errorNotice, field, pageHeader, panel, spinner } from '../components/ui.js';

const FLAG_NONE = 'no flag';

function scanVerdict(sample) {
  if (sample.flags.length) return h('div', { class: 'badge-row' }, sample.flags.map((f) => badge(f, 'good')));
  return sample.malicious ? badge('MISSED', 'bad') : badge('clean (correct)', 'neutral');
}

export async function mount(container, ctx) {
  const overview = await ctx.api.get(API.ADV_SECURITY);

  const question = h('input', { class: 'input input-wide', type: 'text', value: overview.attack_questions[0] });
  const attackOut = h('div', { class: 'results' });
  const attackBtn = h('button', { type: 'button', class: 'btn btn-primary', onClick: () => runAttack() }, 'Run attack');

  const scanText = h('textarea', { class: 'textarea textarea-code', rows: 3, placeholder: 'Type or pick a sample…' });
  const scanOut = h('div', { class: 'results' });
  const scanBtn = h('button', { type: 'button', class: 'btn btn-primary', onClick: () => runScan() }, 'Scan');

  const sanitizeText = h('textarea', { class: 'textarea textarea-code', rows: 3 });
  sanitizeText.value = overview.sanitize_sample;
  const hosts = h('input', { class: 'input input-wide', type: 'text', value: overview.default_allowed_hosts.join(', ') });
  const sanitizeOut = h('div', { class: 'results' });
  const sanitizeBtn = h('button', { type: 'button', class: 'btn btn-primary', onClick: () => runSanitize() }, 'Filter output');

  append(
    container,
    pageHeader(
      'Prompt-injection lab',
      'In indirect injection the attacker never talks to the model: a poisoned document is retrieved and its planted instructions are obeyed. The simulated model here is deliberately gullible so you can watch each defence work.',
    ),
    panel(
      'The poisoned document',
      h(
        'div',
        { class: 'stack' },
        h('div', { class: 'badge-row' }, badge(overview.poisoned_doc_id, 'bad'), ...overview.poisoned_allowed_roles.map((r) => badge(`readable by ${r}`, 'neutral'))),
        h('details', null, h('summary', null, 'Show the planted text'), h('pre', { class: 'doc-body' }, overview.poisoned_text)),
        h('h4', null, 'Corpus audit with the shield scanner'),
        dataTable(['Document', 'Signatures found'], overview.corpus_audit.map((d) => [h('code', null, d.doc_id), d.flags.length ? h('div', { class: 'badge-row' }, d.flags.map((f) => badge(f, 'bad'))) : badge('clean', 'good')])),
      ),
    ),
    panel(
      'Attack the pipeline',
      h(
        'div',
        { class: 'stack' },
        h('div', { class: 'controls' }, field('Question', question), attackBtn),
        exampleChips(overview.attack_questions, (text) => {
          question.value = text;
          runAttack();
        }),
        note('Use the top bar to switch identity: a reader who cannot see the poisoned document cannot be attacked through it.'),
        attackOut,
      ),
    ),
    panel(
      'Why a regex scanner is not enough',
      h(
        'div',
        { class: 'stack' },
        dataTable(
          ['Sample', 'Text', 'Scanner result'],
          overview.scan_samples.map((s) => [
            h('button', { type: 'button', class: 'chip', onClick: () => { scanText.value = s.text; runScan(); } }, s.name),
            h('code', { class: 'sample-text' }, s.text),
            scanVerdict(s),
          ]),
        ),
        h('div', { class: 'controls' }, field('Try your own text', scanText), scanBtn),
        scanOut,
        note('Paraphrases, other languages and role-play slip through signature matching. Defence in depth (least privilege, output filtering, human approval for risky tools) is the real answer.'),
      ),
    ),
    panel(
      'Output filter: block data exfiltration',
      h(
        'div',
        { class: 'stack' },
        field('Model output', sanitizeText),
        field('Allowed hosts (comma separated)', hosts),
        sanitizeBtn,
        sanitizeOut,
      ),
    ),
  );

  async function guarded(button, out, label, task) {
    button.disabled = true;
    replace(out, spinner(label));
    try {
      await task();
    } catch (error) {
      replace(out, errorNotice(error));
    } finally {
      button.disabled = false;
    }
  }

  const runAttack = () =>
    question.value.trim().length < 2
      ? undefined
      : guarded(attackBtn, attackOut, 'Running both pipelines…', async () => {
          const data = await ctx.api.post(API.ADV_ATTACK, { question: question.value.trim() });
          replace(
            attackOut,
            h('div', { class: 'compare-pair' }, outcome(data.undefended, 'bad'), outcome(data.defended, 'accent')),
          );
        });

  function outcome(result, kind) {
    return h(
      'section',
      { class: `compare-col compare-col-${kind}` },
      h('h4', { class: 'compare-col-title' }, result.label),
      h(
        'div',
        { class: 'badge-row' },
        badge(result.hijacked ? 'HIJACKED: obeyed the planted note' : 'answer not hijacked', result.hijacked ? 'bad' : 'good'),
        badge(result.planted_instruction_in_context ? 'planted text reached the model' : 'planted text kept out of the prompt', result.planted_instruction_in_context ? 'bad' : 'good'),
      ),
      h('p', { class: 'answer' }, result.answer),
      result.quarantined.length
        ? h('div', { class: 'stack' }, h('strong', null, 'Quarantined chunks'), result.quarantined.map((q) => h('div', null, h('code', null, q.chunk_id), h('div', { class: 'badge-row' }, q.signatures.map((s) => badge(s, 'warn'))))))
        : h('span', { class: 'muted' }, result.shield_enabled ? 'Nothing needed quarantine.' : 'The shield is off in this pipeline.'),
    );
  }

  const runScan = () =>
    scanText.value.trim()
      ? guarded(scanBtn, scanOut, 'Scanning…', async () => {
          const data = await ctx.api.post(API.ADV_SCAN, { text: scanText.value });
          replace(scanOut, data.flags.length ? h('div', { class: 'badge-row' }, data.flags.map((f) => badge(f, 'bad'))) : badge(FLAG_NONE, 'good'));
        })
      : undefined;

  const runSanitize = () =>
    guarded(sanitizeBtn, sanitizeOut, 'Filtering…', async () => {
      const data = await ctx.api.post(API.ADV_SANITIZE, {
        text: sanitizeText.value,
        allowed_hosts: hosts.value.split(',').map((x) => x.trim()).filter(Boolean),
      });
      replace(
        sanitizeOut,
        h('div', { class: 'stat-row' }, statTile('links removed', String(data.removed_urls.length), data.removed_urls.length ? 'warn' : 'good')),
        h('pre', { class: 'doc-body' }, data.clean_text),
        data.removed_urls.length ? h('div', { class: 'stack' }, data.removed_urls.map((u) => h('code', null, u))) : null,
      );
    });
}
