/**
 * Reverse-mode tape.
 *
 * Define-by-run: every op builds a `Var` holding its result, its parents, and a
 * closure returning the gradient contribution to each parent. `backward()`
 * walks the graph in reverse topological order and accumulates.
 *
 * Nodes are ARRAY-valued, not scalar-valued. That is the design constraint
 * behind the whole package: in JavaScript the per-node bookkeeping costs a few
 * hundred nanoseconds, which is noise beside an O(n³) Cholesky or an O(n²)
 * matmul, and ruinous beside a scalar multiply. A scalar-valued tape
 * (micrograd-style) cannot carry a statistical model at useful sizes.
 */

import { asTensor, sameShape, shapeStr, sizeOf } from './tensor.js';
import { withScratch } from './scratch.js';

/**
 * Marks a Var across copies of this package. Two copies loaded side by side
 * (one package pinning another grad than its neighbour) each have their own
 * `Var` class, so `instanceof` fails across them; the shared symbol is how a
 * copy recognizes the other's Var instead of taking it for a constant.
 */
const VAR_BRAND = Symbol.for('@tangent.to/grad.Var');

/** A node in the computation graph. */
export class Var {
  /**
   * @param {import('./tensor.js').Tensor} value - forward value
   * @param {Var[]} [parents] - inputs this node was computed from
   * @param {(g: Float64Array) => Array<Float64Array|null|((into: Float64Array) => void)>} [backward] -
   *   given the gradient of the root w.r.t. this node's value, return the
   *   contribution to each parent, in `parents` order. `null` skips a parent
   *   (e.g. an integer index argument), which is cheaper than allocating a
   *   zero buffer. A function is an accumulator: it adds its contribution into
   *   the parent's gradient itself, for an op that touches only a small part
   *   of a large parent — one time step sliced from a whole sequence batch —
   *   and should not pay for a dense buffer the size of that parent.
   * @param {(() => void)|null} [recompute] - recompute this node's forward
   *   value IN PLACE from its parents' current values. Present on every op,
   *   absent on leaves. `compile()` replays a graph through these; see the
   *   in-place invariant documented on {@link node}.
   * @param {{op: string, args?: any[], list?: boolean}|null} [spec]
   * @param {{inputs: boolean|number[], self: boolean}|null} [reads] - which
   *   values the backward closure reads; see {@link node}.
   */
  constructor(value, parents = [], backward = null, recompute = null, spec = null, reads = null) {
    this.value = value;
    this.parents = parents;
    this._backward = backward;
    this._recompute = recompute;
    /**
     * How to rebuild this node from its parents: the op's exported name and
     * its static (non-Var) arguments. What lets a compiled plan be written
     * out as data and rebuilt elsewhere. Null on a leaf.
     * @type {{op: string, args?: any[], list?: boolean}|null}
     */
    this.spec = spec;
    /**
     * Which values the backward closure reads: its parents' (`true`, or
     * their indices) and its own. Null when not declared, which a plan
     * takes to mean all of them.
     * @type {{inputs: boolean|number[], self: boolean}|null}
     */
    this.reads = reads;
    /** @type {Float64Array|null} Accumulated gradient, filled by backward(). */
    this.grad = null;
  }

  get shape() {
    return this.value.shape;
  }

  get data() {
    return this.value.data;
  }

  get [VAR_BRAND]() {
    return true;
  }

  /** True for a rank-0 node, the only kind `backward()` can seed on its own. */
  get isScalar() {
    return this.value.shape.length === 0;
  }

  /**
   * Accumulate gradients through the graph, from this node backwards.
   *
   * @param {Float64Array|number[]} [seed] - gradient of the objective w.r.t.
   *   this node. Required unless the node is a scalar, where it defaults to 1.
   * @returns {this}
   */
  backward(seed = null) {
    if (seed === null) {
      if (!this.isScalar) {
        throw new Error(
          `backward() needs an explicit seed for a ${shapeStr(this.shape)} node; ` +
            'only a scalar objective can seed itself with 1.',
        );
      }
      seed = Float64Array.of(1);
    } else {
      seed = seed instanceof Float64Array ? seed : Float64Array.from(seed);
      if (seed.length !== this.value.data.length) {
        throw new Error(
          `seed has ${seed.length} elements but this node holds ${this.value.data.length}`,
        );
      }
    }

    const order = topoOrder(this);
    for (const node of order) node.grad = new Float64Array(node.value.data.length);
    this.grad = seed.slice();

    // The ops' backward buffers come from a pool for this sweep (scratch.js).
    withScratch(new Map(), () => {
      for (let i = order.length - 1; i >= 0; i--) {
        const node = order[i];
        if (!node._backward) continue; // leaf
        const contribs = node._backward(node.grad);
        for (let k = 0; k < node.parents.length; k++) {
          const c = contribs[k];
          if (!c) continue;
          const g = node.parents[k].grad;
          if (typeof c === 'function') {
            c(g);
            continue;
          }
          for (let j = 0; j < g.length; j++) g[j] += c[j];
        }
      }
    });
    return this;
  }
}

/**
 * Nodes in topological order, parents before children.
 *
 * Iterative, not recursive: a deep graph (an unrolled ODE solve, a long IRLS
 * chain) would blow the call stack.
 *
 * @param {Var} root
 * @returns {Var[]}
 */
export function topoOrder(root) {
  const order = [];
  const seen = new Set();
  const stack = [[root, false]];
  while (stack.length) {
    const [n, expanded] = stack.pop();
    if (expanded) {
      order.push(n);
      continue;
    }
    if (seen.has(n)) continue;
    seen.add(n);
    stack.push([n, true]);
    for (const p of n.parents) if (!seen.has(p)) stack.push([p, false]);
  }
  return order;
}

/**
 * Wrap a value as a leaf of the tape.
 *
 * @param {number|number[]|number[][]|Float64Array|import('./tensor.js').Tensor} x
 * @param {string} [name='value'] - argument name for error messages
 * @returns {Var}
 */
export function variable(x, name = 'value') {
  return new Var(asTensor(x, name));
}

/**
 * Build a Var from a forward value plus a backward closure. Every op goes
 * through here, so the shape bookkeeping lives in one place.
 *
 * An op may also supply `recompute`, which refreshes `value.data` from the
 * parents' current values. That is what lets `compile()` evaluate a graph again
 * at new parameters without rebuilding it, and it carries ONE invariant:
 *
 *   an op must fill its existing buffers, never swap in fresh ones.
 *
 * Backward closures capture buffers by reference — `matmul` holds its operands'
 * `data`, `cholesky` holds its factor — so a reassignment would leave the
 * adjoint reading storage the forward pass no longer writes to. Anything the
 * backward closure derives from the forward values (a transpose, a
 * factorization) must be refreshed inside `recompute` for the same reason.
 *
 * An op that declares `reads` promises more: its closures look up their own
 * and their parents' storage (`value.data`) on every call instead of keeping
 * it, so a compiled plan may hand that storage to another node once nothing
 * reads it any more. `reads` says what the backward closure reads: the
 * parents' values (`inputs`: true, false, or the indices of the ones it
 * reads) and the node's own (`self`).
 *
 * @param {import('./tensor.js').Tensor} value
 * @param {Var[]} parents
 * @param {(g: Float64Array) => Array<Float64Array|null>} backward
 * @param {() => void} [recompute]
 * @param {{op: string, args?: any[], list?: boolean}} [spec] - the op's exported
 *   name and static arguments, so a plan can be serialized and rebuilt.
 * @param {{inputs: boolean|number[], self: boolean}} [reads]
 * @returns {Var}
 */
let deferInitialForward = false;

/**
 * Defer each op's initial forward pass inside `fn`, so a serialized plan can
 * be reconstructed before real parameters and inputs are supplied.
 * @param {() => any} fn
 */
export function runWithDeferredForward(fn) {
  const prev = deferInitialForward;
  deferInitialForward = true;
  try {
    return fn();
  } finally {
    deferInitialForward = prev;
  }
}

export function node(value, parents, backward, recompute = null, spec = null, reads = null) {
  if (value.data.length !== sizeOf(value.shape)) {
    throw new Error(`op produced ${value.data.length} elements for shape ${shapeStr(value.shape)}`);
  }
  if (!deferInitialForward && recompute !== null) recompute();
  return new Var(value, parents, backward, recompute, spec, reads);
}

/**
 * Coerce an op argument to a Var, wrapping raw numbers and arrays as constants.
 * Lets ops be written as `add(x, 1)` without the caller lifting the 1.
 *
 * @param {Var|number|number[]|number[][]|Float64Array} x
 * @param {string} [name='argument']
 * @returns {Var}
 */
export function toVar(x, name = 'argument') {
  if (x instanceof Var) return x;
  if (isForeignVar(x)) throw foreignVarError(name);
  return new Var(asTensor(x, name));
}

/** True for a Var made by another loaded copy of this package. */
export function isForeignVar(x) {
  return x !== null && typeof x === 'object' && !(x instanceof Var) && x[VAR_BRAND] === true;
}

/** The error for a Var from another copy, naming the argument. */
export function foreignVarError(name) {
  return new Error(
    `${name} is a Var from another copy of @tangent.to/grad. Two copies are loaded, and this one ` +
      'would take the other\'s Var for a constant and drop its gradient. Install one copy: ' +
      '`npm ls @tangent.to/grad` lists them, and `npm dedupe` merges them when the versions allow.',
  );
}

/**
 * Assert two operands have the same shape, for ops that do not broadcast.
 * @param {Var} a
 * @param {Var} b
 * @param {string} op
 */
export function requireSameShape(a, b, op) {
  if (!sameShape(a.shape, b.shape)) {
    throw new Error(`${op}: shapes ${shapeStr(a.shape)} and ${shapeStr(b.shape)} do not match`);
  }
}
