/**
 * Scratch buffers for the reverse sweep.
 *
 * An op's backward pass computes its contributions to its parents' gradients
 * in buffers that live only until the sweep has added them in, before the
 * next node runs. Giving every node its own such buffers made them half of a
 * compiled plan's memory (a recurrent network unrolled over a hundred steps
 * holds thousands of nodes). They come from a pool instead, one per sweep or
 * per plan, keyed by length and by a slot number that the op chooses, so two
 * buffers one node returns at once are never the same array.
 *
 * Every user overwrites the whole buffer (or clears it first) before
 * reading it, so what a previous node left there does not matter: the
 * results are bit for bit those of per-node buffers.
 * @private
 */

let pool = null;

/** A `Float64Array(length)` for this slot, reused within the active pool. */
export function scratch(length, slot) {
  if (pool === null) return new Float64Array(length);
  let bySlot = pool.get(length);
  if (bySlot === undefined) {
    bySlot = [];
    pool.set(length, bySlot);
  }
  return bySlot[slot] ?? (bySlot[slot] = new Float64Array(length));
}

/** Run `fn` with `next` as the active pool (a `Map`), restoring the previous one. */
export function withScratch(next, fn) {
  const previous = pool;
  pool = next;
  try {
    return fn();
  } finally {
    pool = previous;
  }
}
