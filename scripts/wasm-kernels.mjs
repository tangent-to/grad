/**
 * The WebAssembly matmul kernels of src/wasm.js, written as bytes: there is
 * no compiler to install, and the module (under 4 KB, which Chrome compiles
 * synchronously on the main thread) is embedded in src/wasm-bytes.js.
 *
 *   node scripts/wasm-kernels.mjs     rewrites src/wasm-bytes.js
 *
 * They are the JS kernels of matmul in src/ops.js, two output columns per
 * f64x2 lane pair: four rows at a time, every output entry adding its terms
 * in the same order and skipping the same zeros, f64x2.mul then f64x2.add
 * (no fused multiply-add). So the results are bit for bit the JS ones;
 * tests/matmul-blocked.test.js checks both against the plain loop.
 */
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const I32 = 0x7f, F64 = 0x7c, V128 = 0x7b;

function uleb(n) {
  const out = [];
  do {
    let b = n & 0x7f;
    n >>>= 7;
    if (n !== 0) b |= 0x80;
    out.push(b);
  } while (n !== 0);
  return out;
}
function sleb(n) {
  const out = [];
  for (;;) {
    const b = n & 0x7f;
    n >>= 7;
    if ((n === 0 && (b & 0x40) === 0) || (n === -1 && (b & 0x40) !== 0)) {
      out.push(b);
      return out;
    }
    out.push(b | 0x80);
  }
}
const flat = (xs) => xs.flat(Infinity);

/** A function body builder with named locals. */
function fn(params, locals, body) {
  const names = new Map();
  const types = [];
  for (const [name, t] of [...params, ...locals]) {
    names.set(name, types.length);
    types.push(t);
  }
  const L = (name) => {
    const i = names.get(name);
    if (i === undefined) throw new Error(`no local ${name}`);
    return i;
  };
  const e = {
    get: (x) => [0x20, ...uleb(L(x))],
    set: (x, v) => [v, 0x21, ...uleb(L(x))],
    i: (v) => [0x41, ...sleb(v)],
    add: (a, b) => [a, b, 0x6a],
    sub: (a, b) => [a, b, 0x6b],
    mul: (a, b) => [a, b, 0x6c],
    and: (a, b) => [a, b, 0x71],
    lt: (a, b) => [a, b, 0x48],
    le: (a, b) => [a, b, 0x4c],
    ne: (a, b) => [a, b, 0x47],
    eqz: (a) => [a, 0x45],
    f64load: (addr) => [addr, 0x2b, 3, 0],
    f64store: (addr, v) => [addr, v, 0x39, 3, 0],
    f64ne0: (v) => [v, 0x44, 0, 0, 0, 0, 0, 0, 0, 0, 0x62],
    fadd: (a, b) => [a, b, 0xa0],
    fmul: (a, b) => [a, b, 0xa2],
    vload: (addr) => [addr, 0xfd, 0x00, 3, 0],
    vstore: (addr, v) => [addr, v, 0xfd, 0x0b, 3, 0],
    splat: (v) => [v, 0xfd, 0x14],
    vadd: (a, b) => [a, b, 0xfd, ...uleb(240)],
    vmul: (a, b) => [a, b, 0xfd, ...uleb(242)],
    if: (c, then, els) => (els ? [c, 0x04, 0x40, then, 0x05, els, 0x0b] : [c, 0x04, 0x40, then, 0x0b]),
    /** while (cond) { body } */
    while: (cond, body) => [0x02, 0x40, 0x03, 0x40, cond, 0x45, 0x0d, 1, body, 0x0c, 0, 0x0b, 0x0b],
  };
  const code = flat(body(e));
  // Locals declaration: one entry per local (simple, not grouped).
  const decl = locals.map(([, t]) => [1, t]);
  const bytes = [...uleb(decl.length), ...flat(decl), ...code, 0x0b];
  return { params: params.map(([, t]) => t), bytes };
}

/** Zero `count` bytes at `ptr` (count a multiple of 8). */
const zero = (e, ptr, count, it) => [
  e.set(it, e.i(0)),
  e.while(e.lt(e.get(it), count), [
    e.f64store(e.add(ptr, e.get(it)), [0x44, 0, 0, 0, 0, 0, 0, 0, 0]),
    e.set(it, e.add(e.get(it), e.i(8))),
  ]),
];

// out[o + j] += x * B[bp + j] for j < n, two lanes at a time. Byte counts: nb, n2b.
const axpy = (e, x, o, bp) => [
  e.set('sx', e.splat(e.get(x))),
  e.set('jb', e.i(0)),
  e.while(e.lt(e.get('jb'), e.get('n2b')), [
    e.vstore(e.add(e.get(o), e.get('jb')), e.vadd(e.vload(e.add(e.get(o), e.get('jb'))), e.vmul(e.get('sx'), e.vload(e.add(bp, e.get('jb')))))),
    e.set('jb', e.add(e.get('jb'), e.i(16))),
  ]),
  e.if(e.lt(e.get('jb'), e.get('nb')),
    e.f64store(e.add(e.get(o), e.get('jb')), e.fadd(e.f64load(e.add(e.get(o), e.get('jb'))), e.fmul(e.get(x), e.f64load(e.add(bp, e.get('jb'))))))),
];

/** forward(A, B, O, M, k, n): O = A B, byte pointers, sizes in entries. */
const forward = fn(
  [['A', I32], ['B', I32], ['O', I32], ['M', I32], ['k', I32], ['n', I32]],
  [['i', I32], ['p', I32], ['jb', I32], ['kb', I32], ['nb', I32], ['n2b', I32], ['it', I32],
    ['a0', I32], ['a1', I32], ['a2', I32], ['a3', I32], ['o0', I32], ['o1', I32], ['o2', I32], ['o3', I32], ['bp', I32], ['pb', I32],
    ['x0', F64], ['x1', F64], ['x2', F64], ['x3', F64],
    ['sx', V128], ['s0', V128], ['s1', V128], ['s2', V128], ['s3', V128], ['b', V128]],
  (e) => [
    e.set('kb', e.mul(e.get('k'), e.i(8))),
    e.set('nb', e.mul(e.get('n'), e.i(8))),
    e.set('n2b', e.mul(e.and(e.get('n'), e.i(-2)), e.i(8))),
    zero(e, e.get('O'), e.mul(e.get('M'), e.get('nb')), 'it'),
    e.set('i', e.i(0)),
    e.while(e.le(e.add(e.get('i'), e.i(4)), e.get('M')), [
      e.set('a0', e.add(e.get('A'), e.mul(e.get('i'), e.get('kb')))),
      e.set('a1', e.add(e.get('a0'), e.get('kb'))),
      e.set('a2', e.add(e.get('a1'), e.get('kb'))),
      e.set('a3', e.add(e.get('a2'), e.get('kb'))),
      e.set('o0', e.add(e.get('O'), e.mul(e.get('i'), e.get('nb')))),
      e.set('o1', e.add(e.get('o0'), e.get('nb'))),
      e.set('o2', e.add(e.get('o1'), e.get('nb'))),
      e.set('o3', e.add(e.get('o2'), e.get('nb'))),
      e.set('pb', e.i(0)),
      e.set('bp', e.get('B')),
      e.while(e.lt(e.get('pb'), e.get('kb')), [
        e.set('x0', e.f64load(e.add(e.get('a0'), e.get('pb')))),
        e.set('x1', e.f64load(e.add(e.get('a1'), e.get('pb')))),
        e.set('x2', e.f64load(e.add(e.get('a2'), e.get('pb')))),
        e.set('x3', e.f64load(e.add(e.get('a3'), e.get('pb')))),
        e.if(e.and(e.and(e.f64ne0(e.get('x0')), e.f64ne0(e.get('x1'))), e.and(e.f64ne0(e.get('x2')), e.f64ne0(e.get('x3')))), [
          e.set('s0', e.splat(e.get('x0'))),
          e.set('s1', e.splat(e.get('x1'))),
          e.set('s2', e.splat(e.get('x2'))),
          e.set('s3', e.splat(e.get('x3'))),
          e.set('jb', e.i(0)),
          e.while(e.lt(e.get('jb'), e.get('n2b')), [
            e.set('b', e.vload(e.add(e.get('bp'), e.get('jb')))),
            ...['0', '1', '2', '3'].map((r) => e.vstore(e.add(e.get('o' + r), e.get('jb')),
              e.vadd(e.vload(e.add(e.get('o' + r), e.get('jb'))), e.vmul(e.get('s' + r), e.get('b'))))),
            e.set('jb', e.add(e.get('jb'), e.i(16))),
          ]),
          e.if(e.lt(e.get('jb'), e.get('nb')), ['0', '1', '2', '3'].map((r) =>
            e.f64store(e.add(e.get('o' + r), e.get('jb')),
              e.fadd(e.f64load(e.add(e.get('o' + r), e.get('jb'))), e.fmul(e.get('x' + r), e.f64load(e.add(e.get('bp'), e.get('jb')))))))),
        ], ['0', '1', '2', '3'].map((r) => e.if(e.f64ne0(e.get('x' + r)), axpy(e, 'x' + r, 'o' + r, e.get('bp'))))),
        e.set('pb', e.add(e.get('pb'), e.i(8))),
        e.set('bp', e.add(e.get('bp'), e.get('nb'))),
      ]),
      e.set('i', e.add(e.get('i'), e.i(4))),
    ]),
    e.while(e.lt(e.get('i'), e.get('M')), [
      e.set('a0', e.add(e.get('A'), e.mul(e.get('i'), e.get('kb')))),
      e.set('o0', e.add(e.get('O'), e.mul(e.get('i'), e.get('nb')))),
      e.set('pb', e.i(0)),
      e.set('bp', e.get('B')),
      e.while(e.lt(e.get('pb'), e.get('kb')), [
        e.set('x0', e.f64load(e.add(e.get('a0'), e.get('pb')))),
        e.if(e.f64ne0(e.get('x0')), axpy(e, 'x0', 'o0', e.get('bp'))),
        e.set('pb', e.add(e.get('pb'), e.i(8))),
        e.set('bp', e.add(e.get('bp'), e.get('nb'))),
      ]),
      e.set('i', e.add(e.get('i'), e.i(1))),
    ]),
  ],
);

// One row of the backward pass for a nonzero h: GA[ga + p] += h * BT[bt + p],
// GBT[bt + p] += A[a + p] * h, two lanes at a time.
const backRow = (e, h, a, ga) => [
  e.set('sx', e.splat(e.get(h))),
  e.set('pb', e.i(0)),
  e.while(e.lt(e.get('pb'), e.get('k2b')), [
    e.set('t', e.add(e.get('bt'), e.get('pb'))),
    e.vstore(e.add(e.get(ga), e.get('pb')), e.vadd(e.vload(e.add(e.get(ga), e.get('pb'))), e.vmul(e.get('sx'), e.vload(e.get('t'))))),
    e.set('t', e.add(e.get('gbt'), e.get('pb'))),
    e.vstore(e.get('t'), e.vadd(e.vload(e.get('t')), e.vmul(e.vload(e.add(e.get(a), e.get('pb'))), e.get('sx')))),
    e.set('pb', e.add(e.get('pb'), e.i(16))),
  ]),
  e.if(e.lt(e.get('pb'), e.get('kb')), [
    e.f64store(e.add(e.get(ga), e.get('pb')), e.fadd(e.f64load(e.add(e.get(ga), e.get('pb'))), e.fmul(e.get(h), e.f64load(e.add(e.get('bt'), e.get('pb')))))),
    e.set('t', e.add(e.get('gbt'), e.get('pb'))),
    e.f64store(e.get('t'), e.fadd(e.f64load(e.get('t')), e.fmul(e.f64load(e.add(e.get(a), e.get('pb'))), e.get(h)))),
  ]),
];

/**
 * backward(G, A, B, GA, GB, BT, GBT, M, k, n): GA = G Bᵀ, GB = Aᵀ G as the JS
 * kernels: B transposed into BT, B̄ accumulated transposed in GBT.
 */
const backward = fn(
  [['G', I32], ['A', I32], ['B', I32], ['GA', I32], ['GB', I32], ['BT', I32], ['GBT', I32], ['M', I32], ['k', I32], ['n', I32]],
  [['i', I32], ['p', I32], ['j', I32], ['pb', I32], ['jb', I32], ['kb', I32], ['nb', I32], ['k2b', I32], ['it', I32], ['t', I32], ['bt', I32], ['gbt', I32],
    ['a0', I32], ['a1', I32], ['a2', I32], ['a3', I32], ['q0', I32], ['q1', I32], ['q2', I32], ['q3', I32], ['g0', I32], ['g1', I32], ['g2', I32], ['g3', I32],
    ['h0', F64], ['h1', F64], ['h2', F64], ['h3', F64],
    ['sx', V128], ['s0', V128], ['s1', V128], ['s2', V128], ['s3', V128], ['b', V128], ['v', V128]],
  (e) => {
    const rows = ['0', '1', '2', '3'];
    return [
      e.set('kb', e.mul(e.get('k'), e.i(8))),
      e.set('nb', e.mul(e.get('n'), e.i(8))),
      e.set('k2b', e.mul(e.and(e.get('k'), e.i(-2)), e.i(8))),
      // BT[j k + p] = B[p n + j]
      e.set('p', e.i(0)),
      e.while(e.lt(e.get('p'), e.get('k')), [
        e.set('j', e.i(0)),
        e.while(e.lt(e.get('j'), e.get('n')), [
          e.f64store(e.add(e.get('BT'), e.mul(e.add(e.mul(e.get('j'), e.get('k')), e.get('p')), e.i(8))),
            e.f64load(e.add(e.get('B'), e.mul(e.add(e.mul(e.get('p'), e.get('n')), e.get('j')), e.i(8))))),
          e.set('j', e.add(e.get('j'), e.i(1))),
        ]),
        e.set('p', e.add(e.get('p'), e.i(1))),
      ]),
      zero(e, e.get('GA'), e.mul(e.get('M'), e.get('kb')), 'it'),
      zero(e, e.get('GBT'), e.mul(e.get('n'), e.get('kb')), 'it'),
      e.set('i', e.i(0)),
      e.while(e.le(e.add(e.get('i'), e.i(4)), e.get('M')), [
        e.set('a0', e.add(e.get('A'), e.mul(e.get('i'), e.get('kb')))),
        e.set('a1', e.add(e.get('a0'), e.get('kb'))),
        e.set('a2', e.add(e.get('a1'), e.get('kb'))),
        e.set('a3', e.add(e.get('a2'), e.get('kb'))),
        e.set('q0', e.add(e.get('GA'), e.mul(e.get('i'), e.get('kb')))),
        e.set('q1', e.add(e.get('q0'), e.get('kb'))),
        e.set('q2', e.add(e.get('q1'), e.get('kb'))),
        e.set('q3', e.add(e.get('q2'), e.get('kb'))),
        e.set('g0', e.add(e.get('G'), e.mul(e.get('i'), e.get('nb')))),
        e.set('g1', e.add(e.get('g0'), e.get('nb'))),
        e.set('g2', e.add(e.get('g1'), e.get('nb'))),
        e.set('g3', e.add(e.get('g2'), e.get('nb'))),
        e.set('jb', e.i(0)),
        e.set('bt', e.get('BT')),
        e.set('gbt', e.get('GBT')),
        e.while(e.lt(e.get('jb'), e.get('nb')), [
          ...rows.map((r) => e.set('h' + r, e.f64load(e.add(e.get('g' + r), e.get('jb'))))),
          e.if(e.and(e.and(e.f64ne0(e.get('h0')), e.f64ne0(e.get('h1'))), e.and(e.f64ne0(e.get('h2')), e.f64ne0(e.get('h3')))), [
            ...rows.map((r) => e.set('s' + r, e.splat(e.get('h' + r)))),
            e.set('pb', e.i(0)),
            e.while(e.lt(e.get('pb'), e.get('k2b')), [
              e.set('b', e.vload(e.add(e.get('bt'), e.get('pb')))),
              ...rows.map((r) => e.vstore(e.add(e.get('q' + r), e.get('pb')),
                e.vadd(e.vload(e.add(e.get('q' + r), e.get('pb'))), e.vmul(e.get('s' + r), e.get('b'))))),
              e.set('t', e.add(e.get('gbt'), e.get('pb'))),
              e.set('v', e.vload(e.get('t'))),
              ...rows.map((r) => e.set('v', e.vadd(e.get('v'), e.vmul(e.vload(e.add(e.get('a' + r), e.get('pb'))), e.get('s' + r))))),
              e.vstore(e.get('t'), e.get('v')),
              e.set('pb', e.add(e.get('pb'), e.i(16))),
            ]),
            e.if(e.lt(e.get('pb'), e.get('kb')), [
              ...rows.map((r) => e.f64store(e.add(e.get('q' + r), e.get('pb')),
                e.fadd(e.f64load(e.add(e.get('q' + r), e.get('pb'))), e.fmul(e.get('h' + r), e.f64load(e.add(e.get('bt'), e.get('pb'))))))),
              e.set('t', e.add(e.get('gbt'), e.get('pb'))),
              e.f64store(e.get('t'),
                rows.reduce((acc, r) => e.fadd(acc, e.fmul(e.f64load(e.add(e.get('a' + r), e.get('pb'))), e.get('h' + r))), e.f64load(e.get('t')))),
            ]),
          ], rows.map((r) => e.if(e.f64ne0(e.get('h' + r)), backRow(e, 'h' + r, 'a' + r, 'q' + r)))),
          e.set('jb', e.add(e.get('jb'), e.i(8))),
          e.set('bt', e.add(e.get('bt'), e.get('kb'))),
          e.set('gbt', e.add(e.get('gbt'), e.get('kb'))),
        ]),
        e.set('i', e.add(e.get('i'), e.i(4))),
      ]),
      e.while(e.lt(e.get('i'), e.get('M')), [
        e.set('a0', e.add(e.get('A'), e.mul(e.get('i'), e.get('kb')))),
        e.set('q0', e.add(e.get('GA'), e.mul(e.get('i'), e.get('kb')))),
        e.set('g0', e.add(e.get('G'), e.mul(e.get('i'), e.get('nb')))),
        e.set('jb', e.i(0)),
        e.set('bt', e.get('BT')),
        e.set('gbt', e.get('GBT')),
        e.while(e.lt(e.get('jb'), e.get('nb')), [
          e.set('h0', e.f64load(e.add(e.get('g0'), e.get('jb')))),
          e.if(e.f64ne0(e.get('h0')), backRow(e, 'h0', 'a0', 'q0')),
          e.set('jb', e.add(e.get('jb'), e.i(8))),
          e.set('bt', e.add(e.get('bt'), e.get('kb'))),
          e.set('gbt', e.add(e.get('gbt'), e.get('kb'))),
        ]),
        e.set('i', e.add(e.get('i'), e.i(1))),
      ]),
      // GB[p n + j] = GBT[j k + p]
      e.set('p', e.i(0)),
      e.while(e.lt(e.get('p'), e.get('k')), [
        e.set('j', e.i(0)),
        e.while(e.lt(e.get('j'), e.get('n')), [
          e.f64store(e.add(e.get('GB'), e.mul(e.add(e.mul(e.get('p'), e.get('n')), e.get('j')), e.i(8))),
            e.f64load(e.add(e.get('GBT'), e.mul(e.add(e.mul(e.get('j'), e.get('k')), e.get('p')), e.i(8))))),
          e.set('j', e.add(e.get('j'), e.i(1))),
        ]),
        e.set('p', e.add(e.get('p'), e.i(1))),
      ]),
    ];
  },
);

function section(id, payload) {
  return [id, ...uleb(payload.length), ...payload];
}
const vec = (items) => [...uleb(items.length), ...items.flat()];
const str = (s) => [...uleb(s.length), ...[...s].map((c) => c.charCodeAt(0))];

/** The module: imports memory env.m, exports f (forward) and b (backward). */
export function moduleBytes() {
  const funcs = [forward, backward];
  const types = funcs.map((f) => [0x60, ...vec(f.params.map((t) => [t])), 0]);
  const bytes = [
    0x00, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
    ...section(1, vec(types)),
    ...section(2, vec([[...str('e'), ...str('m'), 0x02, 0x00, 0x00]])), // memory, min 0 pages
    ...section(3, vec(funcs.map((_, i) => uleb(i)))),
    ...section(7, vec([[...str('f'), 0, 0], [...str('b'), 0, 1]])),
    ...section(10, vec(funcs.map((f) => [...uleb(f.bytes.length), ...f.bytes]))),
  ];
  return new Uint8Array(bytes);
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const b64 = Buffer.from(moduleBytes()).toString('base64');
  writeFileSync(new URL('../src/wasm-bytes.js', import.meta.url), `// Generated by scripts/wasm-kernels.mjs; do not edit.
/** The matmul kernels' WebAssembly module, base64. @private */
export const WASM_BYTES = '${b64}';
`);
}
