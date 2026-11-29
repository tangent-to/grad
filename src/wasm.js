/**
 * WebAssembly SIMD kernels for matmul and its gradient: the JS kernels of
 * ops.js two output columns at a time (f64x2), three to four times their
 * throughput, bit for bit the same results (see scripts/wasm-kernels.mjs,
 * which writes the module). The operands are copied into the module's own
 * memory and the results copied back, which costs a few percent of a
 * product.
 *
 * Used when WebAssembly SIMD validates and instantiates (checked once, on
 * the first product); otherwise, as under a CSP without 'wasm-unsafe-eval',
 * the JS kernels run. `globalThis.TANGENT_GRAD_NO_WASM = true` forces them.
 * @private
 */
import { WASM_BYTES } from './wasm-bytes.js';

// Below this many multiply-adds the call and the copies cost more than the
// JS kernels; a 4 × 4 by 4 × 4 product is about even.
const MIN_WORK = 128;
// The memory keeps a copy of the largest product's operands, so above this
// the JS kernels run instead of holding a second copy of a huge product.
const MAX_BYTES = 2 ** 28;

/** @type {any} The exports, null when unavailable, undefined until tried. */
let kernels;
/** @type {WebAssembly.Memory} */
let memory;
let heap = new Float64Array(0);

function load() {
  try {
    const bin = atob(WASM_BYTES);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    if (!WebAssembly.validate(bytes)) return null; // no SIMD
    memory = new WebAssembly.Memory({ initial: 1 });
    const instance = new WebAssembly.Instance(new WebAssembly.Module(bytes), { e: { m: memory } });
    heap = new Float64Array(memory.buffer);
    return instance.exports;
  } catch {
    return null; // no WebAssembly, or compiling it is forbidden
  }
}

/** Whether to run a product of this size here, with room for `doubles` entries. */
function ready(work, doubles) {
  if (work < MIN_WORK || /** @type {any} */ (globalThis).TANGENT_GRAD_NO_WASM === true) return false;
  if (kernels === undefined) kernels = load();
  if (kernels === null || doubles * 8 > MAX_BYTES) return false;
  if (heap.length < doubles) {
    try {
      memory.grow(Math.ceil((doubles * 8 - memory.buffer.byteLength) / 65536));
    } catch {
      return false;
    }
    heap = new Float64Array(memory.buffer);
  }
  return true;
}

/** Whether the WebAssembly kernels are in use (for the tests). */
export function wasmActive() {
  return ready(MIN_WORK, 0);
}

/**
 * out = A · B over `blocks` blocks of (M × k)·(k × n), B shared unless
 * batched. Returns false, having done nothing, when the JS kernels should run.
 */
export function wasmForward(A, B, out, blocks, M, k, n, batched) {
  const sa = blocks * M * k, sb = (batched ? blocks : 1) * k * n, so = blocks * M * n;
  if (A.length !== sa || B.length !== sb || !ready(blocks * M * k * n, sa + sb + so)) return false;
  heap.set(A, 0);
  heap.set(B, sa);
  const pb = sa * 8, po = (sa + sb) * 8;
  for (let t = 0; t < blocks; t++) {
    kernels.f(t * M * k * 8, pb + (batched ? t * k * n * 8 : 0), po + t * M * n * 8, M, k, n);
  }
  out.set(heap.subarray(sa + sb, sa + sb + so));
  return true;
}

/** ga = g · Bᵀ and gb = Aᵀ · g, block by block, as wasmForward. */
export function wasmBackward(g, A, B, ga, gb, blocks, M, k, n, batched) {
  const sa = blocks * M * k, sb = (batched ? blocks : 1) * k * n, so = blocks * M * n;
  if (A.length !== sa || B.length !== sb || !ready(blocks * M * k * n, so + 2 * sa + 2 * sb + 2 * k * n)) {
    return false;
  }
  // G, A, B, Ā, B̄, then Bᵀ and B̄ᵀ for the kernel.
  const pa = so, pB = pa + sa, pga = pB + sb, pgb = pga + sa, pbt = pgb + sb, pgbt = pbt + k * n;
  heap.set(g, 0);
  heap.set(A, pa);
  heap.set(B, pB);
  for (let t = 0; t < blocks; t++) {
    const bo = batched ? t * k * n : 0;
    kernels.b(t * M * n * 8, (pa + t * M * k) * 8, (pB + bo) * 8, (pga + t * M * k) * 8, (pgb + bo) * 8, pbt * 8, pgbt * 8, M, k, n);
  }
  ga.set(heap.subarray(pga, pga + sa));
  gb.set(heap.subarray(pgb, pgb + sb));
  return true;
}
