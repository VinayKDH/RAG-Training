import { GRAPH_LAYOUT as L } from '../constants.js';
import { h, svg } from '../core/dom.js';

/**
 * Deterministic force-directed layout (Fruchterman–Reingold style).
 * Nodes start on a circle so the same graph always renders the same way.
 */
export function computeLayout(nodes, edges) {
  const n = nodes.length;
  const index = new Map(nodes.map((node, i) => [node.entity_id, i]));
  const pos = nodes.map((_, i) => ({
    x: L.WIDTH / 2 + (L.WIDTH / 3) * Math.cos((2 * Math.PI * i) / Math.max(n, 1)),
    y: L.HEIGHT / 2 + (L.HEIGHT / 3) * Math.sin((2 * Math.PI * i) / Math.max(n, 1)),
  }));
  const area = (L.WIDTH - 2 * L.PADDING) * (L.HEIGHT - 2 * L.PADDING);
  const k = Math.sqrt(area / Math.max(n, 1)) * 0.8;
  const links = edges
    .map((e) => [index.get(e.source), index.get(e.target)])
    .filter(([a, b]) => a !== undefined && b !== undefined);

  for (let step = 0; step < L.ITERATIONS; step += 1) {
    const temperature = (1 - step / L.ITERATIONS) * (L.WIDTH / 10) + 0.5;
    const disp = pos.map(() => ({ x: 0, y: 0 }));
    for (let i = 0; i < n; i += 1) {
      for (let j = i + 1; j < n; j += 1) {
        let dx = pos[i].x - pos[j].x;
        let dy = pos[i].y - pos[j].y;
        const dist = Math.max(Math.hypot(dx, dy), 0.01);
        const force = (L.REPULSION * k * k) / dist;
        dx = (dx / dist) * force;
        dy = (dy / dist) * force;
        disp[i].x += dx;
        disp[i].y += dy;
        disp[j].x -= dx;
        disp[j].y -= dy;
      }
    }
    for (const [a, b] of links) {
      const dx = pos[a].x - pos[b].x;
      const dy = pos[a].y - pos[b].y;
      const dist = Math.max(Math.hypot(dx, dy), 0.01);
      const force = (dist * dist) / k;
      disp[a].x -= (dx / dist) * force;
      disp[a].y -= (dy / dist) * force;
      disp[b].x += (dx / dist) * force;
      disp[b].y += (dy / dist) * force;
    }
    for (let i = 0; i < n; i += 1) {
      disp[i].x += (L.WIDTH / 2 - pos[i].x) * L.GRAVITY * k;
      disp[i].y += (L.HEIGHT / 2 - pos[i].y) * L.GRAVITY * k;
      const len = Math.max(Math.hypot(disp[i].x, disp[i].y), 0.01);
      const move = Math.min(len, temperature);
      pos[i].x = clamp(pos[i].x + (disp[i].x / len) * move, L.PADDING, L.WIDTH - L.PADDING);
      pos[i].y = clamp(pos[i].y + (disp[i].y / len) * move, L.PADDING, L.HEIGHT - L.PADDING);
    }
  }
  return pos;
}

const clamp = (value, lo, hi) => Math.min(hi, Math.max(lo, value));

function mixColor(from, to, t) {
  const parse = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
  const [a, b] = [parse(from), parse(to)];
  return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(',')})`;
}

/**
 * Render the graph into a new <svg>. `onSelect(node)` fires when a node is clicked.
 * Nodes can be dragged; connected edges follow.
 */
export function renderForceGraph(data, { onSelect }) {
  const positions = computeLayout(data.nodes, data.edges);
  const byId = new Map(data.nodes.map((node, i) => [node.entity_id, { node, pos: positions[i] }]));
  const root = svg('svg', {
    class: 'graph-svg',
    viewBox: `0 0 ${L.WIDTH} ${L.HEIGHT}`,
    role: 'img',
    'aria-label': 'Knowledge graph of entities visible to the current persona',
  });

  const edgeEls = [];
  const edgeLayer = svg('g');
  for (const edge of data.edges) {
    const a = byId.get(edge.source);
    const b = byId.get(edge.target);
    if (!a || !b) continue;
    const hot = a.node.score > 0 && b.node.score > 0;
    const line = svg(
      'line',
      {
        x1: a.pos.x,
        y1: a.pos.y,
        x2: b.pos.x,
        y2: b.pos.y,
        stroke: hot ? L.EDGE_HOT_COLOR : L.EDGE_COLOR,
        'stroke-width': Math.min(1 + Math.log2(edge.weight + 1), 4),
        'stroke-opacity': hot ? 0.75 : 0.9,
      },
      svg('title', null, `${a.node.label} —${edge.relation}→ ${b.node.label}`),
    );
    edgeEls.push({ line, source: edge.source, target: edge.target });
    edgeLayer.append(line);
  }
  root.append(edgeLayer);

  const nodeLayer = svg('g');
  for (const { node, pos } of byId.values()) {
    const radius = Math.min(L.MAX_RADIUS, L.MIN_RADIUS + node.degree * L.RADIUS_PER_DEGREE);
    const fill = node.is_seed ? L.SEED_COLOR : mixColor(L.BASE_NODE_COLOR, L.HOT_NODE_COLOR, node.score);
    const showLabel =
      data.nodes.length <= L.LABEL_ALL_MAX_NODES ||
      node.is_seed ||
      node.score >= L.LABEL_MIN_SCORE ||
      node.degree >= L.LABEL_MIN_DEGREE;
    const group = svg(
      'g',
      { class: 'graph-node', transform: `translate(${pos.x},${pos.y})`, tabindex: 0, role: 'button' },
      svg('circle', { r: radius, fill, stroke: node.is_seed ? '#b45309' : '#fff', 'stroke-width': node.is_seed ? 3 : 1.5 }),
      showLabel && svg('text', { y: -radius - 5, 'text-anchor': 'middle' }, node.label),
      svg('title', null, `${node.label} · ${node.degree} links${node.score ? ` · relevance ${node.score}` : ''}`),
    );
    group.addEventListener('click', () => onSelect(node));
    group.addEventListener('keydown', (event) => event.key === 'Enter' && onSelect(node));
    enableDrag(group, root, pos, node.entity_id, edgeEls);
    nodeLayer.append(group);
  }
  root.append(nodeLayer);
  return h('div', { class: 'graph-frame' }, root);
}

function enableDrag(group, root, pos, entityId, edgeEls) {
  let dragging = false;
  const toLocal = (event) => {
    const rect = root.getBoundingClientRect();
    return {
      x: ((event.clientX - rect.left) / rect.width) * L.WIDTH,
      y: ((event.clientY - rect.top) / rect.height) * L.HEIGHT,
    };
  };
  group.addEventListener('pointerdown', (event) => {
    dragging = true;
    group.setPointerCapture(event.pointerId);
  });
  group.addEventListener('pointermove', (event) => {
    if (!dragging) return;
    const p = toLocal(event);
    pos.x = clamp(p.x, L.PADDING, L.WIDTH - L.PADDING);
    pos.y = clamp(p.y, L.PADDING, L.HEIGHT - L.PADDING);
    group.setAttribute('transform', `translate(${pos.x},${pos.y})`);
    for (const edge of edgeEls) {
      if (edge.source === entityId) {
        edge.line.setAttribute('x1', pos.x);
        edge.line.setAttribute('y1', pos.y);
      }
      if (edge.target === entityId) {
        edge.line.setAttribute('x2', pos.x);
        edge.line.setAttribute('y2', pos.y);
      }
    }
  });
  const stop = () => {
    dragging = false;
  };
  group.addEventListener('pointerup', stop);
  group.addEventListener('pointercancel', stop);
}
