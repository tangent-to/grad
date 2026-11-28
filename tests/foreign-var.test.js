/**
 * Two copies of grad loaded side by side each have their own Var class. A
 * Var from the other copy used to pass for a constant tensor (it has `data`
 * and `shape`), so its gradient silently vanished; nn's Gaussian loss went
 * through proba's copy that way and stopped learning its noise. A copy now
 * recognizes the other's Var by a shared symbol and refuses it.
 */
import { execFileSync } from 'node:child_process';
import { describe, expect, it } from 'vitest';
import * as g from '../src/index.js';

/** A Var as another copy would make it: the shared symbol, another class. */
function foreign() {
  const value = { data: Float64Array.of(1, 2), shape: [2] };
  return Object.defineProperty({ value, get data() { return value.data; }, get shape() { return value.shape; } },
    Symbol.for('@tangent.to/grad.Var'), { get: () => true });
}

describe('a Var from another copy of grad', () => {
  it('is refused by every op, naming the argument', () => {
    expect(() => g.add(foreign(), 1)).toThrow(/is a Var from another copy of @tangent.to\/grad/);
    expect(() => g.mul(g.variable([1, 2]), foreign())).toThrow(/npm ls @tangent.to\/grad/);
    expect(() => g.sum(foreign())).toThrow(/another copy/);
  });

  it('is refused as an objective\'s result', () => {
    expect(() => g.valueAndGrad(() => foreign())([1, 2])).toThrow(/the objective's result is a Var from another copy/);
    expect(() => g.compile(() => foreign())([1, 2])).toThrow(/another copy/);
    expect(() => g.jacobian(() => foreign())([1, 2])).toThrow(/jacobian: the function's result is a Var from another copy/);
  });

  it('this copy\'s own Vars still pass, and plain tensors are still constants', () => {
    const v = g.variable([1, 2]);
    expect(g.add(v, { data: Float64Array.of(3, 4), shape: [2] }).data).toEqual(Float64Array.of(4, 6));
  });

  it('is caught between two real copies loaded in one process', () => {
    // The sources and the minified bundle are two module instances, two Var classes.
    const script = `
      const a = await import(${JSON.stringify(new URL('../src/index.js', import.meta.url).href)});
      const b = await import(${JSON.stringify(new URL('../dist/index.js', import.meta.url).href)});
      try { b.add(a.variable([1, 2]), 1); console.log('accepted'); } catch (e) { console.log(e.message); }
    `;
    const out = execFileSync(process.execPath, ['--input-type=module', '--eval', script], { encoding: 'utf8' });
    expect(out).toMatch(/add left operand is a Var from another copy of @tangent.to\/grad/);
  });
});
