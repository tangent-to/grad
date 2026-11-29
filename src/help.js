import { version } from './version.js';

const PACKAGE = '@tangent.to/grad';
const REMOTE = `https://cdn.jsdelivr.net/npm/${PACKAGE}@${version}/llms-full.txt`;

let loading;

/** llms-full.txt: beside the package when it is on disk, else from the CDN at this version. */
async function read() {
  // Not `new URL('…', import.meta.url)`, which bundlers would copy into the app.
  const here = import.meta.url;
  if (here.startsWith('file:')) {
    const local = new URL('../llms-full.txt', here);
    try {
      if (globalThis.Deno) return await globalThis.Deno.readTextFile(local);
      if (globalThis.process?.versions?.node) {
        const moduleName = 'node:fs';
        const fs = globalThis.process.getBuiltinModule?.(moduleName) ?? await import(moduleName);
        return fs.readFileSync(local, 'utf8');
      }
    } catch {
      // not built here: the published copy
    }
  }
  const res = await fetch(REMOTE);
  if (!res.ok) throw new Error(`help: ${REMOTE} answered ${res.status}`);
  return res.text();
}

/**
 * The entry for `name` in an llms-full.txt, or the overview without a name.
 * @internal
 */
export function lookup(text, name) {
  const at = text.indexOf('\n## Reference\n');
  const overview = at < 0 ? text : text.slice(0, at);
  if (name === undefined) return overview;
  const entries = (at < 0 ? '' : text.slice(at)).split('\n### ').slice(1).map((s) => ({
    name: s.slice(0, s.indexOf('\n')).trim(),
    body: `### ${s.trimEnd()}`,
  }));
  const short = PACKAGE.split('/')[1];
  const key = String(name).replace(new RegExp(`^${short}\\.`), '');
  const exact = entries.filter((e) => e.name === key);
  if (exact.length) return exact.map((e) => e.body).join('\n\n');
  const k = key.toLowerCase();
  const named = entries.filter((e) => e.name.toLowerCase() === k || e.name.toLowerCase().endsWith(`.${k}`));
  if (named.length) return named.map((e) => e.body).join('\n\n');
  // A method: the classes that declare it.
  const method = new RegExp(`\\n\\s+(?:static\\s+|async\\s+|get\\s+)*${key.replace(/[^\w$]/g, '')}\\s*[(<]`);
  const owners = key.match(/^[\w$]+$/) ? entries.filter((e) => method.test(e.body)) : [];
  if (owners.length && owners.length <= 3) return owners.map((e) => e.body).join('\n\n');
  if (owners.length) return `"${name}" is a method of ${owners.map((e) => e.name).join(', ')}: help('one of them').`;
  const close = entries.filter((e) => e.name.toLowerCase().includes(k)).map((e) => e.name);
  return `${PACKAGE} exports nothing named "${name}".`
    + (close.length ? ` Close: ${close.join(', ')}.` : ' help() lists every export.');
}

/**
 * This package's documentation, for where the README is out of reach, such
 * as a notebook, and for coding assistants.
 *
 * @param {string} [name] - an export, such as `'compile'`
 * @returns {Promise<string>} its declaration, options and examples; without
 *   `name`, the overview and a line per export
 * @example
 * await help();           // overview and index
 * await help('compile');  // one export in full
 */
export async function help(name) {
  loading ??= read().catch((e) => {
    loading = undefined;
    throw e;
  });
  return lookup(await loading, name);
}
