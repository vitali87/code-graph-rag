// Independent of the CGR frontend. The compiler owns both overload selection
// and the identities of aliased declarations, including re-exports.
const fs = require("node:fs");
const path = require("node:path");
const ts = require("typescript");

const [root, manifest] = process.argv.slice(2);
const roots = new Set(fs.readFileSync(manifest, "utf8").trimEnd().split("\n")
  .map(name => path.resolve(root, name)));
const config = path.join(root, "tsconfig.json");
function check(diagnostics) {
  const errors = diagnostics.filter(d => d.category === ts.DiagnosticCategory.Error);
  if (errors.length) throw new Error(ts.formatDiagnostics(errors.slice(0, 5), {
    getCurrentDirectory: () => root,
    getCanonicalFileName: name => name,
    getNewLine: () => "\n",
  }));
}

let options = { target: ts.ScriptTarget.ESNext, module: ts.ModuleKind.NodeNext };
let rootNames = [...roots];
if (fs.existsSync(config)) {
  const read = ts.readConfigFile(config, ts.sys.readFile);
  if (read.error) check([read.error]);
  const parsed = ts.parseJsonConfigFileContent(read.config, ts.sys, root, {}, config);
  check(parsed.errors);
  options = parsed.options;
  rootNames = parsed.fileNames.filter(name => roots.has(path.resolve(name)));
}
const program = ts.createProgram(rootNames, { ...options, noEmit: true });
check(ts.getPreEmitDiagnostics(program));
const checker = program.getTypeChecker();
const files = new Map();
for (const source of program.getSourceFiles()) {
  if (roots.has(path.resolve(source.fileName))) {
    files.set(source, path.relative(root, source.fileName).split(path.sep).join("/"));
  }
}

const declarations = [];
const imports = [];
const edges = [];
const keys = new Map();
function record(node, name, start) {
  const symbol = checker.getSymbolAtLocation(name);
  if (!symbol) return;
  const src = node.getSourceFile();
  const file = files.get(src);
  const pos = start.getStart(src);
  const { line, character } = src.getLineAndCharacterOfPosition(pos);
  const col = Buffer.byteLength(src.text.slice(pos - character, pos));
  const qn = checker.getFullyQualifiedName(symbol).replaceAll("\\", "/")
    .replace(root.split(path.sep).join("/") + "/", "");
  keys.set(node, [file, line + 1, col].join(":"));
  declarations.push([file, line + 1, col, name.getText(src), qn]);
}

function collect(node) {
  if ((ts.isClassDeclaration(node) || ts.isInterfaceDeclaration(node)
       || ts.isMethodSignature(node) || ts.isMethodDeclaration(node)
       || ts.isFunctionDeclaration(node)) && node.name) {
    const start = node.modifiers?.findLast(m => m.kind === ts.SyntaxKind.DefaultKeyword
      || m.kind === ts.SyntaxKind.ExportKeyword);
    const first = start && ts.findNextToken(start, node, node.getSourceFile());
    record(node, node.name, first || node);
  } else if ((ts.isArrowFunction(node) || ts.isFunctionExpression(node))
        && ts.isVariableDeclaration(node.parent) && ts.isIdentifier(node.parent.name)) {
    record(node, node.parent.name, node);
  }
  ts.forEachChild(node, collect);
}
// The graph has one node for an overloaded function: its implementation. Which
// signature a call selects is not in the graph, so it is not graded either.
function implementation(node) {
  if (!node || !ts.isFunctionLike(node) || node.body) return node;
  const symbol = node.name && checker.getSymbolAtLocation(node.name);
  return symbol?.declarations?.find(other => other.body && other.kind === node.kind) || node;
}
function link(kind, from, to) {
  const [source, target] = [implementation(from), implementation(to)];
  if (keys.has(source) && keys.has(target)) edges.push([kind, keys.get(source), keys.get(target)]);
}

// An anonymous function has no node of its own in the graph, which gives what it
// calls to the function around it. One held by a member or a property is named.
function anonymous(node) {
  if (!(ts.isArrowFunction(node) || ts.isFunctionExpression(node)) || node.name) return false;
  const holder = node.parent;
  return !(ts.isVariableDeclaration(holder) || ts.isPropertyAssignment(holder)
    || ts.isPropertyDeclaration(holder) || ts.isBinaryExpression(holder));
}

function visit(node, scope) {
  if (ts.isFunctionLike(node) && !anonymous(node)) scope = node;
  if ((ts.isImportDeclaration(node) || ts.isExportDeclaration(node)) && node.moduleSpecifier) {
    const spec = node.moduleSpecifier;
    const symbol = checker.getSymbolAtLocation(spec);
    // Ambient declarations can belong to the selected project too. Read
    // the symbol's source file instead of classifying by bare specifier.
    const targets = new Set((symbol?.declarations || []).map(d => d.getSourceFile()));
    const file = files.get(node.getSourceFile());
    for (const dest of targets) {
      if (files.has(dest)) imports.push([file, files.get(dest), false]);
      else if (!spec.text.startsWith(".") && (program.isSourceFileFromExternalLibrary(dest)
                || path.relative(root, dest.fileName).startsWith(".." + path.sep))) {
        imports.push([file, spec.text, true]);
      }
    }
  }
  if (ts.isCallExpression(node)) {
    link("CALLS", scope, checker.getResolvedSignature(node)?.declaration);
  }
  if (ts.isClassDeclaration(node) || ts.isInterfaceDeclaration(node)) {
    for (const clause of node.heritageClauses || []) {
      const rel = clause.token === ts.SyntaxKind.ImplementsKeyword ? "IMPLEMENTS" : "INHERITS";
      for (const parent of clause.types) {
        const type = checker.getTypeAtLocation(parent);
        for (const decl of type.getSymbol()?.declarations || []) link(rel, node, decl);
        for (const method of node.members) {
          if (!keys.has(method) || method.modifiers?.some(m => m.kind === ts.SyntaxKind.StaticKeyword)) continue;
          const member = checker.getSymbolAtLocation(method.name);
          const base = type.getProperty(member.getName());
          for (const other of base?.declarations || []) link("OVERRIDES", method, other);
        }
      }
    }
  }
  ts.forEachChild(node, child => visit(child, scope));
}
for (const source of files.keys()) if (!source.isDeclarationFile) collect(source);
for (const source of files.keys()) visit(source);
process.stdout.write(JSON.stringify({ files: [...files.values()], declarations, imports, edges }));
