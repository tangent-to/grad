/**
 * A compiled plan shares gradient buffers between nodes whose gradients are
 * never live at once, and every sweep takes the ops' backward buffers from a
 * scratch pool. Neither may change a single bit: the plan's gradients must be
 * exactly valueAndGrad's (which gives every node its own buffer), on graphs
 * that reuse nodes, broadcast, join, reshape, square a node by multiplying it
 * with itself, and read a diagonal, and again on later calls with other
 * values, where a buffer cleared at the wrong step would show.
 */
import { describe, expect, it } from 'vitest';
import {
  add, compile, concat, diagPart, exp, matmul, max, mean, mul, reshape, sigmoid, slice, sub, sum, tanh,
  transpose, valueAndGrad,
} from '../src/index.js';

let s = 5;
const u = () => (s = (s * 1664525 + 1013904223) >>> 0) / 4294967296 - 0.5;
const tensor = (shape) => ({ data: Float64Array.from({ length: shape.reduce((a, b) => a * b, 1) }, u), shape });

const exact = (got, want, what) => {
  const a = typeof got === 'number' ? [got] : Array.from(got.data);
  const b = typeof want === 'number' ? [want] : Array.from(want.data);
  expect(a.length, what).toBe(b.length);
  const bad = a.findIndex((v, i) => !Object.is(v, b[i]));
  expect(bad, bad >= 0 ? `${what}[${bad}]: ${a[bad]} instead of ${b[bad]}` : what).toBe(-1);
};

/** A small recurrence: the shape of the graphs that motivated the sharing. */
function recurrent(p, i) {
  const [n, T] = i.x.shape;
  let h = null;
  const states = [];
  for (let t = 0; t < T; t++) {
    const xt = reshape(slice(i.x, [0, t, 0], [n, 1, 3]), [n, 3]);
    const pre = add(matmul(xt, p.W), p.b);
    const z = sigmoid(h === null ? pre : add(pre, matmul(h, p.U)));
    const c = tanh(pre);
    const m = reshape(slice(i.mask, [0, t], [n, 1]), [n, 1]);
    const next = h === null ? mul(z, c) : add(mul(z, c), mul(sub(1, z), h));
    h = h === null ? mul(m, next) : add(mul(m, next), mul(sub(1, m), h));
    states.push(reshape(h, [n, 1, 4]));
  }
  const seq = concat(states, 1);
  const pooled = max(seq, { axis: 1 });
  return add(sum(mul(pooled, pooled)), mean(exp(mul(0.1, seq))));
}

/** Matrices: a Gram matrix's diagonal, a transpose, a node used three times. */
function matrices(p) {
  const G = matmul(p.A, transpose(p.A));
  const d = diagPart(G);
  const r = tanh(matmul(G, p.v));
  return add(sum(mul(d, d)), sum(mul(r, r, r)), sum(concat([d, reshape(r, [12])])));
}

describe('compiled plans share buffers without changing a bit', () => {
  it('a masked recurrence over ten steps, three calls', () => {
    const vg = compile(recurrent);
    for (let call = 0; call < 3; call++) {
      const p = { W: tensor([3, 4]), U: tensor([4, 4]), b: tensor([4]) };
      const mask = { data: Float64Array.from({ length: 50 }, (_, k) => ((k % 10) < 3 + (k % 5) ? 1 : 0)), shape: [5, 10] };
      const i = { x: tensor([5, 10, 3]), mask };
      const want = valueAndGrad(recurrent)(p, i);
      const got = vg(p, i);
      exact(got.value, want.value, 'value');
      for (const k of Object.keys(p)) exact(got.gradient[k], want.gradient[k], k);
    }
  });

  it('a diagonal, a transpose and a node used three times, three calls', () => {
    const vg = compile(matrices);
    for (let call = 0; call < 3; call++) {
      const p = { A: tensor([6, 4]), v: tensor([6, 2]) };
      const want = valueAndGrad(matrices)(p);
      const got = vg(p);
      exact(got.value, want.value, 'value');
      for (const k of Object.keys(p)) exact(got.gradient[k], want.gradient[k], k);
    }
  });

  it('a plan used for values only has no gradient buffers; the first gradient call makes them', () => {
    const vg = compile(matrices);
    const p = { A: tensor([6, 4]), v: tensor([6, 2]) };
    const v = vg.value(p);
    expect(Object.is(v, valueAndGrad(matrices)(p).value)).toBe(true);
    const want = valueAndGrad(matrices)(p);
    const got = vg(p);
    for (const k of Object.keys(p)) exact(got.gradient[k], want.gradient[k], k);
  });
});
