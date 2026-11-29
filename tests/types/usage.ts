// Type-checked by tests/docs.test.js against types/, through the package's
// own name, as a TypeScript user would import it.
import { add, compile, help, mul, square, sub, sum, valueAndGrad, version } from '@tangent.to/grad';

const sse = (p: any, d: any) => sum(square(sub(d.y, add(mul(p.slope, d.x), p.intercept))));
const r: { value: number; gradient: any } = valueAndGrad(sse)({ slope: 1, intercept: 0 }, { x: [1], y: [2] });
const vg = compile(sse);
const v: number = r.value;
const text: Promise<string> = help('compile');
const s: string = version;
// @ts-expect-error: sub is binary
sub(1, 2, 3);
export { v, vg, text, s };
