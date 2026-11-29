/**
 * The unbatched matmul kernels work four rows at a time. Every output entry
 * must still add its terms in the order of the row-by-row loop, and skip the
 * zero entries it skipped, so the result is bit for bit the plain loop's:
 * checked here against that loop with Object.is (which tells −0 from 0 and
 * matches NaN), on row counts that do and do not divide by four, with zeros,
 * infinities and NaN in A, B and the incoming gradient. Twice: with the
 * WebAssembly SIMD kernels (src/wasm.js), and with the JS ones they stand in
 * for, forced by TANGENT_GRAD_NO_WASM.
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { matmul, mul, sum, valueAndGrad } from '../src/index.js';
import { wasmActive } from '../src/wasm.js';
import { WASM_BYTES } from '../src/wasm-bytes.js';
import { moduleBytes } from '../scripts/wasm-kernels.mjs';

let s = 11;
const u = () => (s = (s * 1664525 + 1013904223) >>> 0) / 4294967296 - 0.5;
const SPECIAL = [0, -0, Infinity, -Infinity, NaN, 1e300, -1e-300];
function fill(length, share) {
  return Float64Array.from({ length }, () => {
    const r = u();
    return Math.abs(r) < share ? SPECIAL[Math.floor((r + 0.5) * 1e6) % SPECIAL.length] : r;
  });
}

/** C = A B, row by row, a zero of A skipped. */
function forward(A, B, M, k, n) {
  const C = new Float64Array(M * n);
  for (let i = 0; i < M; i++) {
    for (let p = 0; p < k; p++) {
      const a = A[i * k + p];
      if (a === 0) continue;
      for (let j = 0; j < n; j++) C[i * n + j] += a * B[p * n + j];
    }
  }
  return C;
}

/** Ā = G Bᵀ over j in order, B̄ = Aᵀ G over i in order, a zero of G skipped. */
function backward(A, B, G, M, k, n) {
  const gA = new Float64Array(M * k);
  const gB = new Float64Array(k * n);
  for (let i = 0; i < M; i++) {
    for (let j = 0; j < n; j++) {
      const g = G[i * n + j];
      if (g === 0) continue;
      for (let p = 0; p < k; p++) {
        gA[i * k + p] += g * B[p * n + j];
        gB[p * n + j] += A[i * k + p] * g;
      }
    }
  }
  return [gA, gB];
}

const same = (got, want) => {
  expect(got.length).toBe(want.length);
  const bad = Array.from(got).findIndex((v, i) => !Object.is(v, want[i]));
  expect(bad, bad >= 0 ? `entry ${bad}: ${got[bad]} instead of ${want[bad]}` : '').toBe(-1);
};

for (const path of ['wasm', 'js']) {
  describe(`blocked matmul kernels, ${path}`, () => {
    beforeAll(() => { globalThis.TANGENT_GRAD_NO_WASM = path === 'js'; });
    afterAll(() => { delete globalThis.TANGENT_GRAD_NO_WASM; });
    it(`runs the ${path} kernels`, () => expect(wasmActive()).toBe(path === 'wasm'));
    const shapes = [[1, 3, 2], [3, 5, 7], [4, 4, 4], [5, 9, 3], [8, 1, 6], [13, 17, 11], [32, 64, 40], [7, 2, 1], [9, 10, 33], [33, 9, 1]];
    for (const share of [0, 0.05, 0.3]) {
      for (const [M, k, n] of shapes) {
        it(`${M}×${k} · ${k}×${n}, ${share * 100}% special values: bit for bit the row-by-row loop`, () => {
          const A = fill(M * k, share);
          const B = fill(k * n, share);
          const G = fill(M * n, share);
          // Zeros in the incoming gradient, whole and scattered.
          for (let i = 0; i < G.length; i += 5) G[i] = 0;
          const { gradient } = valueAndGrad((p) => sum(mul(matmul(p.A, p.B), G.length === 1 ? G[0] : { data: G, shape: [M, n] })))({
            A: { data: A, shape: [M, k] }, B: { data: B, shape: [k, n] },
          });
          const [gA, gB] = backward(A, B, G, M, k, n);
          same(gradient.A.data, gA);
          same(gradient.B.data, gB);
          const C = forward(A, B, M, k, n);
          same(matmul({ data: A, shape: [M, k] }, { data: B, shape: [k, n] }).value.data, C);
        });
      }
    }
  });

  describe(`blocked batched matmul kernels (attention's per-sequence products), ${path}`, () => {
    beforeAll(() => { globalThis.TANGENT_GRAD_NO_WASM = path === 'js'; });
    afterAll(() => { delete globalThis.TANGENT_GRAD_NO_WASM; });
    const shapes = [[3, 1, 3, 2], [2, 5, 4, 3], [4, 9, 8, 9], [2, 13, 17, 11], [3, 7, 2, 1]];
    for (const share of [0, 0.05, 0.3]) {
      for (const [blocks, M, k, n] of shapes) {
        it(`${blocks} × (${M}×${k} · ${k}×${n}), ${share * 100}% special values: bit for bit block by block`, () => {
          const A = fill(blocks * M * k, share);
          const B = fill(blocks * k * n, share);
          const G = fill(blocks * M * n, share);
          for (let i = 0; i < G.length; i += 5) G[i] = 0;
          const { gradient } = valueAndGrad((p) => sum(mul(matmul(p.A, p.B), { data: G, shape: [blocks, M, n] })))({
            A: { data: A, shape: [blocks, M, k] }, B: { data: B, shape: [blocks, k, n] },
          });
          const C = matmul({ data: A, shape: [blocks, M, k] }, { data: B, shape: [blocks, k, n] }).value.data;
          for (let t = 0; t < blocks; t++) {
            const a = A.subarray(t * M * k, (t + 1) * M * k);
            const b = B.subarray(t * k * n, (t + 1) * k * n);
            const [gA, gB] = backward(a, b, G.subarray(t * M * n, (t + 1) * M * n), M, k, n);
            same(gradient.A.data.subarray(t * M * k, (t + 1) * M * k), gA);
            same(gradient.B.data.subarray(t * k * n, (t + 1) * k * n), gB);
            same(C.subarray(t * M * n, (t + 1) * M * n), forward(a, b, M, k, n));
          }
        });
      }
    }
  });
}

it('src/wasm-bytes.js is what scripts/wasm-kernels.mjs writes', () => {
  expect(WASM_BYTES).toBe(Buffer.from(moduleBytes()).toString('base64'));
});
