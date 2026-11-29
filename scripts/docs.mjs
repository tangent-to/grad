// Type definitions and the documentation for coding assistants, from the
// JSDoc in src/: one source for the editor's types, `llms.txt`,
// `llms-full.txt` and `help()`.
//
//   node scripts/docs.mjs           writes types/, llms.txt and llms-full.txt
//   node scripts/docs.mjs --check   also fails on an export without a summary
//
// llms.txt is the README and a line per export; llms-full.txt adds each
// export's declaration with its JSDoc, under `### name`, which is what
// `help(name)` returns. The script is the same in every tangent package.
import ts from 'typescript';
import { readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join, resolve, sep } from 'node:path';

const pkg = JSON.parse(readFileSync('package.json', 'utf8'));
const typesDir = resolve('types');
const base = {
  target: ts.ScriptTarget.ES2022,
  module: ts.ModuleKind.NodeNext,
  moduleResolution: ts.ModuleResolutionKind.NodeNext,
  skipLibCheck: true,
};

// Declarations, from the JSDoc. `@internal` keeps an export out of llms.txt
// and help() (TypeScript's stripInternal only works on TypeScript sources).
rmSync(typesDir, { recursive: true, force: true });
// Every entry point: the main one, and each subpath export whose implementation
// is a source file (mc's `./persistence`), so it gets declarations too.
const subpaths = typeof pkg.exports === 'object' && pkg.exports ? Object.values(pkg.exports) : [];
const entryPoints = [resolve('src/index.js'), ...subpaths
  .map((e) => typeof e === 'string' ? e : e?.default)
  .filter((p) => typeof p === 'string' && p.startsWith('./src/'))
  .map((p) => resolve(p))];
const program = ts.createProgram(entryPoints, {
  ...base,
  allowJs: true,
  declaration: true,
  emitDeclarationOnly: true,
  stripInternal: true,
  rootDir: resolve('src'),
  outDir: typesDir,
});
// TypeScript drops the JSDoc of `export const f = (…) => …` when it writes
// `export function f(…)`: put the source's comment back, by name.
const docOf = (node, sf) => sf.text.slice(node.getFullStart(), node.getStart(sf))
  .match(/\/\*\*(?:(?!\*\/)[\s\S])*\*\/(?=\s*$)/)?.[0];
const names = (s) => ts.isVariableStatement(s) ? s.declarationList.declarations.map((d) => ts.isIdentifier(d.name) ? d.name.text : "")
  : s.name ? [s.name.text] : [];
const keepDocs = (context) => (file) => {
  if (!ts.isSourceFile(file)) return file;
  const source = ts.getOriginalNode(file);
  if (source === file || !source.statements) return file;
  const docs = new Map();
  for (const s of source.statements) {
    const doc = (ts.isVariableStatement(s) || ts.isFunctionDeclaration(s)) && docOf(s, source);
    if (doc) for (const n of names(s)) docs.set(n, doc);
  }
  const statements = file.statements.map((s) => {
    if (!ts.isFunctionDeclaration(s) && !ts.isVariableStatement(s)) return s;
    const doc = docs.get(names(s)[0]);
    const original = ts.getOriginalNode(s);
    const originalSource = original.getSourceFile?.();
    const has = originalSource && docOf(original, originalSource) === doc;
    if (!doc || has || ts.getSyntheticLeadingComments(s)?.length) return s;
    return ts.addSyntheticLeadingComment(s, ts.SyntaxKind.MultiLineCommentTrivia, doc.slice(2, -2), true);
  });
  return context.factory.updateSourceFile(file, statements);
};
const emitted = program.emit(undefined, undefined, undefined, true, { afterDeclarations: [keepDocs] });
const errors = [...ts.getPreEmitDiagnostics(program), ...emitted.diagnostics]
  .filter((d) => d.category === ts.DiagnosticCategory.Error);
if (errors.length) {
  console.error(ts.formatDiagnostics(errors, {
    getCanonicalFileName: (f) => f,
    getCurrentDirectory: () => process.cwd(),
    getNewLine: () => '\n',
  }));
  process.exit(1);
}

// The public exports, walked from types/index.d.ts, namespaces included.
const dts = ts.createProgram([join(typesDir, 'index.d.ts')], { ...base, noEmit: true });
const checker = dts.getTypeChecker();
const entries = [];

const own = (decl) => decl.getSourceFile().fileName.startsWith(typesDir + sep);
const leading = (node) => {
  const sf = node.getSourceFile();
  return sf.text.slice(node.getFullStart(), node.getStart(sf)).trim();
};
const hidden = (member) => {
  const name = member.name?.getText() ?? '';
  return name.startsWith('_') || name.startsWith('#')
    || ts.getCombinedModifierFlags(member) & (ts.ModifierFlags.Private | ts.ModifierFlags.Protected);
};

/** A class or interface without its private and underscored members; properties only when documented. */
function container(decl) {
  const sf = decl.getSourceFile();
  const head = sf.text.slice(decl.getStart(sf), decl.members.pos).trimEnd();
  const body = decl.members
    .filter((m) => !hidden(m) && (!ts.isPropertyDeclaration(m) && !ts.isPropertySignature(m) || leading(m)))
    .map((m) => m.getFullText(sf).replace(/^\n+/, '').trimEnd());
  return `${head}\n${body.join('\n')}\n}`;
}

function declaration(decl) {
  const node = ts.isVariableDeclaration(decl) ? decl.parent.parent : decl;
  const text = ts.isClassDeclaration(node) || ts.isInterfaceDeclaration(node) ? container(node) : node.getText();
  const doc = leading(node);
  return doc ? `${doc}\n${text}` : text;
}

/** The first sentence: up to a period that ends a sentence outside backticks. */
function summary(doc) {
  const text = doc.split(/\n\s*\n/)[0].replace(/\{@link\s+([^}|\s]+)[^}]*\}/g, '`$1`').replace(/\s+/g, ' ').trim();
  let code = false;
  for (let i = 0; i < text.length; i++) {
    if (text[i] === '`') code = !code;
    else if (!code && text[i] === '.' && (i + 1 === text.length || text[i + 1] === ' ')) return text.slice(0, i + 1);
  }
  return text.replace(/:$/, '.');
}

function walk(moduleSymbol, prefix) {
  for (const exported of checker.getExportsOfModule(moduleSymbol)) {
    if (exported.name === 'default') continue;
    const symbol = exported.flags & ts.SymbolFlags.Alias ? checker.getAliasedSymbol(exported) : exported;
    const decls = (symbol.declarations ?? []).filter(own);
    const name = prefix + exported.name;
    if (symbol.getJsDocTags(checker).some((t) => t.name === 'internal')) continue;
    if (!decls.length) continue; // another package's module, documented there
    if (decls.some(ts.isSourceFile)) {
      walk(symbol, `${name}.`);
      continue;
    }
    const doc = ts.displayPartsToString(symbol.getDocumentationComment(checker)).trim();
    entries.push({
      name,
      summary: summary(doc),
      text: decls.map(declaration).join('\n\n'),
    });
  }
}
walk(checker.getSymbolAtLocation(dts.getSourceFile(join(typesDir, 'index.d.ts'))), '');

const missing = entries.filter((e) => !e.summary).map((e) => e.name);
if (missing.length) {
  console.warn(`no summary: ${missing.join(', ')}`);
  if (process.argv.includes('--check')) process.exit(1);
}

// llms.txt and llms-full.txt
const full = `https://cdn.jsdelivr.net/npm/${pkg.name}@${pkg.version}/llms-full.txt`;
const readme = readFileSync('README.md', 'utf8').replace(/^# .*\n+/, '');
const index = `# ${pkg.name} ${pkg.version}

> ${pkg.description}

${readme.trim()}

## Exports

${entries.map((e) => `- \`${e.name}\`${e.summary ? `: ${e.summary}` : ''}`).join('\n')}

Each export in full, with its types and options: ${full}, or \`await help('name')\`
from the package itself.
`;
const reference = entries.map((e) => `### ${e.name}\n\n\`\`\`ts\n${e.text}\n\`\`\`\n`).join('\n');
writeFileSync('llms.txt', index);
writeFileSync('llms-full.txt', `${index}\n## Reference\n\n${reference}`);
console.log(`types/, llms.txt (${(index.length / 1024).toFixed(0)} kB) and llms-full.txt `
  + `(${((index.length + reference.length) / 1024).toFixed(0)} kB): ${entries.length} exports`);
