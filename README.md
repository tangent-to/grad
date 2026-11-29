# @tangent.to/grad

Reverse-mode automatic differentiation for JavaScript (ESM). Write a scalar
objective with this package's ops and get its value and exact gradient, with
no hand-derived derivatives and no finite differences. Nodes are arrays of any
rank, in float64, and the linear algebra (Cholesky, triangular and general
solves, log-determinants) carries its adjoints.

Part of the [tangent suite](https://github.com/tangent-to), and used by
[ds](https://github.com/tangent-to/ds), [mc](https://github.com/tangent-to/mc),
[sem](https://github.com/tangent-to/sem), [nn](https://github.com/tangent-to/nn)
and [proba](https://github.com/tangent-to/proba).

```bash
npm install @tangent.to/grad      # or, on Deno: deno add jsr:@tangent/grad
```

Types ship with the package. In a notebook, `await help('compile')` returns
an export's documentation; `llms-full.txt` in the package holds all of it.

```js
import { valueAndGrad, add, mul, sub, sum, square } from '@tangent.to/grad';

const sse = (p, d) => sum(square(sub(d.y, add(mul(p.slope, d.x), p.intercept))));

valueAndGrad(sse)({ slope: 1, intercept: 0 }, { x: [1, 2, 3], y: [2, 4, 7] });
// { value: 21, gradient: { slope: -34, intercept: -14 } }
```

## Parameters and inputs

The first argument holds the parameters: a number or plain array (what an
optimizer passes), a `{name: value}` map, or tensors `{ data: Float64Array,
shape }` in either place. The gradient comes back in the same form, so a
training loop can keep its weights and optimizer state as typed arrays.

The optional second argument holds the inputs, always a `{name: value}` map:
data that is not differentiated and may change between calls, such as a
mini-batch or a dropout mask. Pass data this way rather than closing over it.

JavaScript has no operator overloading, so arithmetic is written as calls.
`add` and `mul` take any number of operands; `sub` and `div` are binary.
Binary ops broadcast by numpy's rules (see the API table).

## `compile`

`valueAndGrad` rebuilds the graph on every call. `compile` builds it once and
replays it with new values, which is what a sampler or a training loop wants.
On a 300-observation, 12-parameter regression it is about twice as fast per
gradient, with bit-identical results.

```js
import { compile } from '@tangent.to/grad';

const vg = compile(sse);
const d = { x: [1, 2, 3], y: [2, 4, 7] };
vg({ slope: 2, intercept: 0 }, d);        // { value: 1, gradient: { slope: -6, intercept: -2 } }
vg.value({ slope: 2, intercept: 0 }, d);  // 1, forward pass alone
```

The graph must be the same on every call. Do not branch on a parameter's
numeric value by reading its `.data`, and do not close over data that is
mutated between calls; pass it as an input. A branch inside an op is fine:
`relu`, `maximum` and `minimum` choose per element while the graph stays put.
`.value` may return a non-scalar, so a model's predictions replay through the
same plan as its loss. A new parameter or input shape builds another plan; up
to eight are kept, one per shape.

`valueAndGradFns(f, { compile: true })` splits an objective into separate
`value` and `gradient` functions, for an API that takes them as a pair. The two
share one evaluation. `compile` is off by default there, because the static
graph is an assumption this package cannot check.

### The plan as data

A compiled graph contains no closures, so it can be written out and rebuilt
elsewhere, for instance in a worker:

```js
import { compileFromJSON } from '@tangent.to/grad';

const json = vg.toJSON();             // after one call; plain, structured-clonable data
const again = compileFromJSON(json);
again({ slope: 2, intercept: 0 }, d); // same result as vg
```

A rebuilt plan has no objective to re-trace, so it only evaluates at the shapes
it was built for and throws on any other. Constants the objective captured are
inside the plan; inputs are not, and must be passed on every call. A `Var`
built by hand outside the package's ops cannot be serialized.

## Validation

Every adjoint is checked against central finite differences on the composed
objective; the n-dimensional ops against PyTorch's values and autograd
gradients and base R's values, in float64, on asymmetric shapes
(`npm run references` regenerates the committed fixtures); and the linear
algebra against closed forms computed independently with
[lina](https://github.com/tangent-to/lina), such as `d log|A| / dA = A⁻¹`.

Limits: float64 on the CPU only, no GPU backend, no forward mode. `jacobian` is
reverse mode, so it pays when outputs are few; it is a poor fit for a square
Jacobian such as a stiff ODE solver's.

Matrix products run in WebAssembly SIMD where the runtime allows it, with the
same results to the bit as the JS fallback; `globalThis.TANGENT_GRAD_NO_WASM = true`
forces the JS kernels.

## API

| | |
|---|---|
| `valueAndGrad(f)`, `grad(f)` | differentiate a scalar objective `f(params, inputs?)`; `.value(params, inputs?)` evaluates it alone |
| `compile(f)` | the same, reusing the graph across calls. `.value()` replays the forward pass alone; `.toJSON()` writes the graph out as data |
| `compileFromJSON(json)` | rebuild a compiled objective from that data, on any thread |
| `valueAndGradFns(f, { compile })` | separate `value` and `gradient` functions sharing one evaluation |
| `splitValueAndGrad(vg)` | the same split for an existing `(x) => { value, gradient }`, such as a rebuilt plan |
| `jacobian(f)` | ∂f/∂x for a vector-valued f |
| `variable(x)`, `Var` | tape leaves and nodes |
| `tensor(data, shape)`, `isTensor` `asTensor` `toNested` `zeros` `eye` | the typed-array form a parameter may take and its gradient comes back in, and conversions to and from nested arrays |
| `add` `mul` | elementwise, and variadic: `add(a, b, c, d)` |
| `sub` `div` `neg` | the same, strictly binary |
| | binary ops broadcast by numpy's rules, aligned from the right: `add(matmul(X, W), b)` with `b` of `[d]`, `mul(mask, h)` with `mask` of `[n, 1]`. The result must be one operand's shape, so `[n]` against `[n, 1]` is refused rather than silently becoming `[n, n]` |
| `exp` `log` `sqrt` `square` `pow` `tanh` `sigmoid` `sin` `cos` `lgamma` | elementwise functions |
| `maximum` `minimum` `relu` | elementwise clamps. At a tie the adjoint goes to the left operand; `relu'(0) = 0` |
| `sum` `mean` `max` | reductions to a scalar, or along one axis with `{ axis, keepDims }`: `max(Z, { axis: 1, keepDims: true })` is `[n, 1]`. `max` sends its adjoint to the first winner |
| `matmul` `dot` `transpose` `reshape` `slice` `concat` `diagPart` `trace` `addDiag` | array manipulation, at any rank where it makes sense: `matmul` multiplies over the last two axes (`[n, T, F] · [F, H]`, or block by block when both have the same leading axes); `transpose(x, perm)` permutes axes; `slice(x, [0, t, 0], [n, 1, F])` is one time step; `concat(parts, { axis })` |
| `gather(table, index)` | rows of a table by integer index, shaped as the index followed by a row: an embedding lookup, or a hierarchical model's `z[site]`. The index may be an input that changes per call |
| `cholesky` `triangularSolve` `logdetPSD` `solvePSD` | differentiable linear algebra, symmetric positive definite |
| `solveGeneral` `inv` | the same for a general square matrix (LU) |

## License

MIT
