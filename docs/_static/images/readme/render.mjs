import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const directory = fileURLToPath(new URL('.', import.meta.url));
const layouts = JSON.parse(readFileSync(join(directory, 'layout.json'), 'utf8'));
const architecture = readFileSync(new URL('../../../run-rails/using-gateway/architecture/index.mdx', import.meta.url), 'utf8');
const context = architecture.split('## System Context\n')[1]?.match(/```mermaid\n([\s\S]*?)```/);
assert(context, 'Gateway System Context diagram not found');
const escape = (text) => text.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
const normalize = (text) => text.replace(/<br\s*\/?\s*>/g, ' ').replace(/\s+/g, ' ').trim();

function parse(source) {
  const nodes = {};
  const edges = [];
  for (const line of source.split('\n').map((value) => value.trim()).filter(Boolean)) {
    let match;
    if ((match = line.match(/^(\w+)\["(.*)"\]$/))) {
      nodes[match[1]] = match[2];
    } else if ((match = line.match(/^(\w+)\s+(<-->|-->|-\.->)\|"(.*)"\|\s+(\w+)$/))) {
      edges.push({ from: match[1], arrow: match[2], text: match[3], to: match[4] });
    } else {
      assert(/^(flowchart |style )/.test(line), `Unsupported Mermaid statement: ${line}`);
    }
  }
  return { nodes, edges };
}

function lines(text, width, size) {
  const result = [];
  for (const paragraph of text.split(/<br\s*\/?\s*>/)) {
    let current = '';
    for (const word of paragraph.split(/\s+/).filter(Boolean)) {
      if (current && (current.length + word.length + 1) * size * 0.53 > width) {
        result.push(current);
        current = word;
      } else current += `${current ? ' ' : ''}${word}`;
    }
    if (current) result.push(current);
  }
  assert.equal(normalize(result.join(' ')), normalize(text), 'Wrapping changed label content');
  return result;
}

function label(text, x, y, width, size, background = false) {
  const wrapped = lines(text, width, size);
  const lineHeight = size * 1.3;
  const height = wrapped.length * lineHeight;
  const box = background ? `<rect x="${x - width / 2}" y="${y - height / 2 - 3}" width="${width}" height="${height + 6}" rx="5" fill="#f8fafc"/>` : '';
  return box + `<text x="${x}" text-anchor="middle" font-size="${size}">${wrapped.map((value, index) => `<tspan x="${x}" y="${y - height / 2 + size + index * lineHeight - 3}">${escape(value)}</tspan>`).join('')}</text>`;
}

for (const [name, layout] of Object.entries(layouts)) {
  const source = name === 'gateway-system-context' ? context[1] : readFileSync(join(directory, `${name}.mmd`), 'utf8');
  const graph = parse(source);
  assert.deepEqual(Object.keys(layout.nodes).sort(), Object.keys(graph.nodes).sort(), `${name}: node mismatch`);
  assert.equal(layout.edges.length, graph.edges.length, `${name}: edge count mismatch`);
  const remaining = [...graph.edges];
  const edges = layout.edges.map((edge) => {
    const index = remaining.findIndex((candidate) => candidate.from === edge.from && candidate.to === edge.to);
    assert(index >= 0, `${name}: connection missing from source`);
    const [original] = remaining.splice(index, 1);
    const path = edge.points.map(([x, y], i) => `${i ? 'L' : 'M'}${x},${y}`).join(' ');
    return `<path d="${path}" fill="none" stroke="#475569" stroke-width="2" marker-end="url(#arrow)"${original.arrow === '<-->' ? ' marker-start="url(#arrow)"' : ''}${original.arrow === '-.->' ? ' stroke-dasharray="5 5"' : ''}/>` + label(original.text, edge.label.x, edge.label.y, edge.label.width, 20, true);
  }).join('');
  assert.equal(remaining.length, 0, `${name}: omitted connections`);
  const nodes = Object.entries(layout.nodes).map(([id, box]) => {
    const highlighted = id === layout.highlight;
    assert(lines(graph.nodes[id], box.w - 32, 22).length * 28.6 <= box.h - 16, `${name}: label exceeds ${id}`);
    return `<rect x="${box.x}" y="${box.y}" width="${box.w}" height="${box.h}" rx="14" fill="${highlighted ? '#f1f8e6' : '#ffffff'}" stroke="${highlighted ? '#76b900' : '#c4cfdd'}" stroke-width="${highlighted ? 2.5 : 2}"/>` + label(graph.nodes[id], box.x + box.w / 2, box.y + box.h / 2, box.w - 32, 22);
  }).join('');
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${layout.width}" height="${layout.height}" viewBox="0 0 ${layout.width} ${layout.height}"><defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 Z" fill="#475569"/></marker></defs><rect x="8" y="8" width="${layout.width - 16}" height="${layout.height - 16}" rx="20" fill="#f8fafc" stroke="#e2e8f0" stroke-width="2"/><g font-family="Arial, sans-serif" fill="#1f2937">${edges}${nodes}</g></svg>`;
  const output = join(directory, `${name}.svg`);
  writeFileSync(output, svg + '\n');
  execFileSync('rsvg-convert', ['--zoom', '2', '--output', join(directory, `${name}.png`), output], { stdio: 'inherit' });
}
