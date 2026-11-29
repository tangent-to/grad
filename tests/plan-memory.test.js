/**
 * A compiled plan shares gradient buffers between nodes whose gradients are
 * never live at once, shares value buffers between nodes whose values are
 * never live at once, and every sweep takes the ops' backward buffers from a
 * scratch pool. None of it may change a single bit: the plan's values and
 * gradients must be exactly valueAndGrad's (which gives every node its own
 * buffers), on graphs that reuse nodes, broadcast, join, reshape, square a
 * node by multiplying it with itself, and read a diagonal, and again on
 * later calls with other values, where a buffer cleared or handed on at the
 * wrong step would show.
 */
import { describe, expect, it } from 'vitest';
import {
  add, addDiag, cholesky, compile, compileFromJSON, concat, diagPart, div, dot, exp, gather, inv, lgamma, log,
  logdetPSD, matmul, max, maximum, mean, minimum, mul, neg, pow, relu, reshape, sigmoid, slice, solveGeneral,
  solvePSD, sqrt, square, sub, sum, tanh, sin, cos, trace, transpose, triangularSolve, valueAndGrad, Var,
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

/** Nested values, compared entry by entry with Object.is. */
const exactNested = (got, want, what) => {
  const flat = (v) => (Array.isArray(v) ? v.flatMap(flat) : [v]);
  exact({ data: flat(got) }, { data: flat(want) }, what);
};

/** An operand that is a node, not a leaf: its buffer is one the plan may share. */
const mid = (v, k = 1) => add(mul(v, 1 + 0.25 * k), 0.125 * k);
/** The same, positive. */
const pos = (v) => add(exp(v), 0.5);
/** A symmetric positive-definite node. */
const spd = (v) => addDiag(matmul(v, transpose(v)), 4);

const constant = (shape) => ({
  data: Float64Array.from({ length: shape.reduce((a, b) => a * b, 1) }, (_, k) => 0.1 * ((k % 7) - 3)),
  shape,
});

/**
 * `op` on node operands, then, after it, nodes of the operands' and the
 * result's lengths, which take any buffer given back too early and write
 * other values into it. A backward step reading a value the plan handed on
 * would read those.
 */
const probe = (op, build) => (p, d) => {
  const ins = build(p, d);
  const y = op(...ins);
  const s = sum(y);
  const later = [y, ...ins].filter((v) => v instanceof Var).map((v) => sum(sigmoid(mul(s, constant(v.shape)))));
  return add(s, ...later);
};

/** Parameters of these shapes, new values on every call. */
const params = (shapes) => Object.fromEntries(Object.entries(shapes).map(([k, sh]) => [k, tensor(sh)]));

const two = (shape) => ({ a: shape, b: shape });
const CASES = {
  add: [(a, b) => add(a, b), two([3, 4])],
  sub: [(a, b) => sub(a, b), two([3, 4])],
  mul: [(a, b) => mul(a, b), two([3, 4])],
  div: [(a, b) => div(a, b), two([3, 4]), (p) => [mid(p.a), pos(p.b)]],
  maximum: [(a, b) => maximum(a, b), two([3, 4])],
  minimum: [(a, b) => minimum(a, b), two([3, 4])],
  'mul, a row broadcast': [(a, b) => mul(a, b), { a: [3, 4], b: [4] }],
  'mul, a column broadcast': [(a, b) => mul(a, b), { a: [3, 1], b: [3, 4] }],
  'div by a scalar node': [(a, b) => div(a, b), { a: [3, 4], b: [] }, (p) => [mid(p.a), pos(p.b)]],
  'add, rank 3 against a column': [(a, b) => add(a, b), { a: [2, 3, 4], b: [3, 1] }],
  'sub from a scalar node': [(a, b) => sub(a, b), { a: [], b: [3, 4] }],
  'maximum, a row broadcast': [(a, b) => maximum(a, b), { a: [3, 4], b: [4] }],
  neg: [neg, { a: [3, 4] }],
  exp: [exp, { a: [3, 4] }],
  log: [log, { a: [3, 4] }, (p) => [pos(p.a)]],
  sqrt: [sqrt, { a: [3, 4] }, (p) => [pos(p.a)]],
  square: [square, { a: [3, 4] }],
  tanh: [tanh, { a: [3, 4] }],
  sin: [sin, { a: [3, 4] }],
  cos: [cos, { a: [3, 4] }],
  sigmoid: [sigmoid, { a: [3, 4] }],
  relu: [relu, { a: [3, 4] }],
  lgamma: [lgamma, { a: [3, 4] }, (p) => [pos(p.a)]],
  pow: [(a) => pow(a, 2.5), { a: [3, 4] }, (p) => [pos(p.a)]],
  sum: [(a) => sum(a), { a: [3, 4] }],
  'sum over an axis': [(a) => sum(a, { axis: 1 }), { a: [3, 4] }],
  'sum, keepDims': [(a) => sum(a, { axis: 0, keepDims: true }), { a: [3, 4] }],
  mean: [(a) => mean(a), { a: [3, 4] }],
  'mean over the last of three axes': [(a) => mean(a, { axis: 2 }), { a: [2, 3, 4] }],
  max: [(a) => max(a), { a: [3, 4] }],
  'max over an axis': [(a) => max(a, { axis: 1 }), { a: [3, 4] }],
  'max, keepDims': [(a) => max(a, { axis: 0, keepDims: true }), { a: [3, 4] }],
  matmul: [matmul, { a: [3, 4], b: [4, 5] }],
  'matmul, square': [matmul, two([4, 4])],
  'matmul by a vector': [matmul, { a: [3, 4], b: [4] }],
  'matmul, leading axes': [matmul, { a: [2, 3, 4], b: [4, 5] }],
  'matmul, batched': [matmul, { a: [2, 3, 4], b: [2, 4, 5] }],
  'matmul of a node with itself': [(a) => matmul(a, a), { a: [4, 4] }],
  dot: [dot, two([6])],
  transpose: [(a) => transpose(a), { a: [3, 4] }],
  'transpose, a permutation': [(a) => transpose(a, [0, 2, 1]), { a: [2, 3, 4] }],
  diagPart: [diagPart, { a: [4, 4] }],
  trace: [trace, { a: [4, 4] }],
  addDiag: [addDiag, { a: [4, 4], b: [] }],
  'addDiag, a vector': [addDiag, { a: [4, 4], b: [4] }],
  reshape: [(a) => reshape(a, [2, 6]), { a: [3, 4] }],
  'reshape to a vector': [(a) => reshape(a, [12]), { a: [3, 4] }],
  slice: [(a) => slice(a, [1, 1], [2, 2]), { a: [3, 4] }],
  'slice, rank 3': [(a) => slice(a, [0, 1, 0], [2, 1, 4]), { a: [2, 3, 4] }],
  'concat of vectors and a scalar': [(a, b, c) => concat([a, b, c]), { a: [3], b: [4], c: [] },
    (p) => [mid(p.a), mid(p.b, 2), mid(p.c, 3)]],
  'concat, axis 0': [(a, b) => concat([a, b], { axis: 0 }), two([3, 4])],
  'concat, axis 1': [(a, b) => concat([a, b], { axis: 1 }), { a: [3, 4], b: [3, 2] }],
  'concat, rank 3': [(a, b) => concat([a, b], { axis: 1 }), { a: [2, 3, 4], b: [2, 1, 4] }],
  'concat of one node twice': [(a) => concat([a, a]), { a: [5] }],
  gather: [(a) => gather(a, [4, 0, 2, 2]), { a: [5, 3] }],
  'gather from a vector': [(a) => gather(a, [1, 1, 4, 0, 3, 2]), { a: [5] }],
  'gather at an input': [(a, i) => gather(a, i), { a: [5, 3] }, (p, d) => [mid(p.a), d.i]],
  cholesky: [cholesky, { a: [4, 4] }, (p) => [spd(p.a)]],
  'triangularSolve, lower': [(l, b) => triangularSolve(l, b), { a: [4, 4], b: [4, 2] },
    (p) => [cholesky(spd(p.a)), mid(p.b)]],
  'triangularSolve, upper and a vector': [(l, b) => triangularSolve(transpose(l), b, { lower: false }),
    { a: [4, 4], b: [4] }, (p) => [cholesky(spd(p.a)), mid(p.b)]],
  solveGeneral: [solveGeneral, { a: [4, 4], b: [4, 3] }, (p) => [addDiag(mid(p.a), 5), mid(p.b)]],
  'solveGeneral, a vector': [solveGeneral, { a: [4, 4], b: [4] }, (p) => [addDiag(mid(p.a), 5), mid(p.b)]],
  inv: [inv, { a: [4, 4] }, (p) => [addDiag(mid(p.a), 5)]],
  logdetPSD: [logdetPSD, { a: [4, 4] }, (p) => [spd(p.a)]],
  solvePSD: [solvePSD, { a: [4, 4], b: [4, 2] }, (p) => [spd(p.a), mid(p.b)]],
};

/** Index inputs for the gather case, other rows on every call. */
const feedFor = (name, call) =>
  name === 'gather at an input' ? { i: { data: Float64Array.from([2, 3, 4, 0, 1, 1].map((r) => (r + call) % 5)), shape: [2, 3] } }
    : undefined;

describe('compiled plans share value buffers without changing a bit', () => {
  for (const [name, [op, shapes, build]] of Object.entries(CASES)) {
    const operands = build ?? ((p) => Object.keys(shapes).map((k, i) => mid(p[k], i + 1)));
    it(name, () => {
      const f = probe(op, operands);
      const vg = compile(f);
      const points = [0, 1, 2].map((call) => [params(shapes), feedFor(name, call)]);
      for (const [p, d] of points) {
        const want = valueAndGrad(f)(p, d);
        const got = vg(p, d);
        exact(got.value, want.value, 'value');
        for (const k of Object.keys(p)) exact(got.gradient[k], want.gradient[k], k);
      }
      // Rebuilt from JSON, which shares its buffers afresh.
      const rebuilt = compileFromJSON(structuredClone(vg.toJSON()));
      for (const [p, d] of points) {
        const want = valueAndGrad(f)(p, d);
        const got = rebuilt(p, d);
        exact(got.value, want.value, 'rebuilt value');
        for (const k of Object.keys(p)) exact(got.gradient[k], want.gradient[k], `rebuilt ${k}`);
      }
      // Values first, which shares for the forward pass alone, then
      // gradients, which must share again.
      const mixed = compile(f);
      for (const [p, d] of points) {
        exact(mixed.value(p, d), valueAndGrad(f).value(p, d), 'value() before a gradient');
        const want = valueAndGrad(f)(p, d);
        const got = mixed(p, d);
        exact(got.value, want.value, 'value after value()');
        for (const k of Object.keys(p)) exact(got.gradient[k], want.gradient[k], `${k} after value()`);
      }
      // The op's own value as a non-scalar root, forward only.
      const g = (p, dd) => tanh(op(...operands(p, dd)));
      const values = compile(g);
      for (const [p, d] of points) exactNested([values.value(p, d)].flat(Infinity), [valueAndGrad(g).value(p, d)].flat(Infinity), 'value()');
    });
  }
});

describe('what a plan never shares', () => {
  it('a value returned by .value() is not overwritten by the next call', () => {
    const f = (p) => sigmoid(add(matmul(tanh(mid(p.a)), p.b), 1));
    const vg = compile(f);
    const p1 = params({ a: [3, 4], b: [4, 2] });
    const p2 = params({ a: [3, 4], b: [4, 2] });
    const first = vg.value(p1);
    vg.value(p2);
    exactNested(first, valueAndGrad(f).value(p1), 'first');
  });

  it('two plans at two shapes, alternating', () => {
    const f = (p, d) => sum(square(sub(d.y, add(matmul(tanh(add(matmul(d.x, p.W), p.b)), p.v), p.c))));
    const vg = compile(f);
    for (let call = 0; call < 4; call++) {
      const n = call % 2 ? 7 : 5;
      const p = params({ W: [3, 4], b: [4], v: [4, 1], c: [] });
      const d = { x: tensor([n, 3]), y: tensor([n, 1]) };
      const want = valueAndGrad(f)(p, d);
      const got = vg(p, d);
      exact(got.value, want.value, 'value');
      for (const k of Object.keys(p)) exact(got.gradient[k], want.gradient[k], k);
    }
  });

  /** A node built by hand that keeps its parent's storage, as an op from before `reads` would. */
  const eager = (a) => {
    const src = a.value.data;
    const value = { data: new Float64Array(src.length), shape: a.shape.slice() };
    const forward = () => {
      for (let i = 0; i < src.length; i++) value.data[i] = src[i] * src[i];
    };
    forward();
    return new Var(value, [a], (g) => [Float64Array.from(g, (v, i) => 2 * v * src[i])], forward);
  };
  /** A node built by hand whose value is a view into its parent's storage. */
  const view = (a, from) => new Var({ data: a.value.data.subarray(from), shape: [a.value.data.length - from] }, [a],
    (g) => [(into) => { for (let i = 0; i < g.length; i++) into[from + i] += g[i]; }], () => {}, null,
    { inputs: false, self: false });

  it('around a node that does not declare what it reads, nothing moves', () => {
    // add(add(...)) frees a buffer of the operand's length just before the
    // node that would take it.
    const f = (p) => {
      const x = add(add(add(p.a, 1), 2), 3);
      return add(sum(mul(eager(x), 0.5)), sum(sigmoid(mul(x, 3))));
    };
    const vg = compile(f);
    for (let call = 0; call < 3; call++) {
      const p = params({ a: [8] });
      const want = valueAndGrad(f)(p);
      const got = vg(p);
      exact(got.value, want.value, 'value');
      exact(got.gradient.a, want.gradient.a, 'a');
    }
  });

  it('storage that two nodes hold is shared with no one', () => {
    for (const from of [0, 3]) {
      const f = (p) => {
        const x = add(add(add(p.a, 1), 2), 3);
        return add(sum(mul(view(x, from), view(x, from))), sum(tanh(mul(sum(x), constant([8])))));
      };
      const vg = compile(f);
      for (let call = 0; call < 3; call++) {
        const p = params({ a: [8] });
        const want = valueAndGrad(f)(p);
        const got = vg(p);
        exact(got.value, want.value, `value, view from ${from}`);
        exact(got.gradient.a, want.gradient.a, `a, view from ${from}`);
      }
    }
  });
});
