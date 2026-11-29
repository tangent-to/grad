import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { beforeAll, describe, expect, it } from 'vitest';
import { help } from '../src/index.js';
import { lookup } from '../src/help.js';
import { version } from '../src/version.js';

const run = (cmd, args) => execFileSync(cmd, args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });

describe('types, llms.txt and help()', () => {
  beforeAll(() => run(process.execPath, ['scripts/docs.mjs', '--check']), 60000);

  it('src/version.js is package.json\'s version', () => {
    expect(version).toBe(JSON.parse(readFileSync('package.json', 'utf8')).version);
  });

  it('the types check a TypeScript user of the package', () => {
    run(process.execPath, ['node_modules/typescript/bin/tsc', '--noEmit', '--strict', '--module', 'nodenext',
      '--moduleResolution', 'nodenext', '--target', 'es2022', '--skipLibCheck', 'tests/types/usage.ts']);
  }, 60000);

  it('help() is the overview and a line per export, help(name) one export in full', async () => {
    const overview = await help();
    expect(overview).toContain('# @tangent.to/grad');
    expect(overview).toContain('- `compile`: ');
    expect(overview).not.toContain('## Reference');
    const entry = await help('compile');
    expect(entry.startsWith('### compile\n')).toBe(true);
    expect(entry).toContain('export function compile(');
    expect(entry).not.toContain('### compileFromJSON');
    expect(await help('grad.compile')).toBe(entry);
    expect(await help('COMPILE')).toBe(entry);
    expect(await help('compil')).toMatch(/nothing named "compil"\. Close: compile, compileFromJSON\./);
  });

  it('lookup finds a namespaced export by its last part', () => {
    const text = '# x\n\n## Reference\n\n### stats.GLM\n\nglm\n\n### ml.GLM\n\nother\n\n### stats.lm\n\nlm\n';
    expect(lookup(text, 'stats.GLM')).toBe('### stats.GLM\n\nglm');
    expect(lookup(text, 'glm')).toBe('### stats.GLM\n\nglm\n\n### ml.GLM\n\nother');
    expect(lookup(text)).toBe('# x\n');
  });

  it('lookup finds a method by the classes that declare it', () => {
    const text = '# x\n\n## Reference\n\n### A\n\nclass A {\n    fit(X: any): this;\n}\n\n### B\n\nclass B {\n    predict(X: any): any;\n}\n';
    expect(lookup(text, 'fit')).toBe('### A\n\nclass A {\n    fit(X: any): this;\n}');
    expect(lookup(text, 'transform')).toMatch(/nothing named "transform"/);
  });
});
