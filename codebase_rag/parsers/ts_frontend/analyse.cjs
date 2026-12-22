"use strict";

// The compiler and this file live outside the project. Project files are
// inputs to the checker, never modules loaded by Node.
const fs = require("node:fs");
const path = require("node:path");
const ts = require(process.argv[2]);
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const root = input.root;
const lib = path.dirname(fs.realpathSync.native(process.argv[2]));
const slash = p => p.split(path.sep).join("/");
const absolute = p => slash(path.resolve(root, p));
const relative = p => slash(path.relative(root, p));
const selected = new Set(input.files.map(absolute));
const workspaceRoot = absolute("node_modules");
const workspaces = new Map();
const virtualDirs = new Set();
for (const [name, dir] of input.workspaces) {
  if (!/^(?:@[\w.-]+\/)?[\w-][\w.-]*$/.test(name) || workspaces.has(name)) continue;
  workspaces.set(name, absolute(dir));
  virtualDirs.add(workspaceRoot);
  virtualDirs.add(slash(path.dirname(workspaceRoot + "/" + name)));
}

function inside(base, name) {
  const rel = path.relative(base, name);
  return !path.isAbsolute(rel) && rel !== ".." && !rel.startsWith(".." + path.sep);
}

// The existing workspace discovery supplies the same package names as a
// package manager's symlinks, including on a checkout without node_modules.
const resolved = new Map();
function localPath(file) {
  const full = absolute(file);
  if (resolved.has(full)) return resolved.get(full);
  let candidate = full;
  if (!inside(root, full) && !inside(lib, full)) return null;
  if (full.startsWith(workspaceRoot + "/")) {
    const parts = full.slice(workspaceRoot.length + 1).split("/");
    const name = parts.splice(0, parts[0].startsWith("@") ? 2 : 1).join("/");
    if (workspaces.has(name)) candidate = path.join(workspaces.get(name), ...parts);
  }
  let real = null;
  try {
    const actual = fs.realpathSync.native(candidate);
    if (inside(root, actual) || inside(lib, actual)) real = slash(actual);
  } catch {}
  resolved.set(full, real);
  return real;
}

function readable(file) {
  const name = localPath(file);
  if (!name) return null;
  if (!selected.has(name) && !inside(lib, name) && !name.includes("/node_modules/") &&
      !name.endsWith(".json")) return null;
  try {
    return fs.statSync(name).isFile() ? name : null;
  } catch {
    return null;
  }
}

const sys = {
  ...ts.sys,
  fileExists: file => !!readable(file),
  readFile(file) {
    const actual = readable(file);
    return actual ? ts.sys.readFile(actual) : undefined;
  },
  directoryExists(dir) {
    if (virtualDirs.has(absolute(dir))) return true;
    const actual = localPath(dir);
    return !!actual && ts.sys.directoryExists(actual);
  },
  getDirectories(dir) {
    const actual = localPath(dir);
    return actual ? ts.sys.getDirectories(actual) : [];
  },
  getCurrentDirectory: () => root,
  realpath: p => localPath(p) || p,
  readDirectory(dir, extensions, excludes, includes, depth) {
    // Respect include/exclude globs without walking directories outside
    // the indexer's file set or traversing a second tree of dependencies.
    return ts.matchFiles(dir, extensions, excludes, includes, true, root, depth,
      directory => children.get(absolute(directory)) || { files: [], directories: [] },
      name => name);
  }
};
const children = new Map();
for (const file of selected) {
  let leaf = file;
  for (let dir = path.dirname(file); inside(root, dir); dir = path.dirname(dir)) {
    const key = absolute(dir);
    const known = children.has(key);
    if (!known) children.set(key, { files: [], directories: [] });
    children.get(key)[leaf === file ? "files" : "directories"].push(path.basename(leaf));
    if (known || key === absolute(root)) break;
    leaf = dir;
  }
}

const defaults = {
  target: ts.ScriptTarget.Latest, module: ts.ModuleKind.ESNext,
  moduleDetection: ts.ModuleDetectionKind.Force,
  moduleResolution: ts.ModuleResolutionKind.Bundler, jsx: ts.JsxEmit.Preserve,
  allowJs: true, checkJs: true, noEmit: true, skipLibCheck: true
};
const configs = new Map();
const failed = new Set();
const incomplete = new Set();
function readProject(file) {
  file = absolute(file);
  if (configs.has(file) || failed.has(relative(file))) return;
  const errors = [];
  const config = ts.getParsedCommandLineOfConfigFile(file, {allowJs: true}, {
    ...sys, onUnRecoverableConfigFileDiagnostic: d => errors.push(d)
  });
  if (!config || errors.length || config.errors.some(e => ![18002, 18003].includes(e.code))) {
    failed.add(relative(file));
    incomplete.add(path.dirname(file));
    return;
  }
  configs.set(file, config);
  for (const ref of config.projectReferences || []) {
    const name = ts.resolveProjectReferencePath(ref);
    if (inside(root, name)) readProject(name);
  }
}
for (const name of input.configs) readProject(name);

const seen = new Set();
const rows = [];
// UTF-16 offsets from the checker become byte columns in the original file.
// Cache conversions per line so a minified bundle stays linear in its size.
const columns = new WeakMap();
function point(source, offset) {
  const { line, character } = source.getLineAndCharacterOfPosition(offset);
  let table = columns.get(source);
  if (!table) columns.set(source, table = new Map());
  const start = offset - character;
  if (!table.has(start)) {
    const end = source.getLineStarts()[line + 1] ?? source.text.length;
    const text = source.text.slice(start, end);
    let bytes = null;
    if (/[^\x00-\x7f]/.test(text)) {
      bytes = new Uint32Array(text.length + 1);
      let count = 0, i = 0;
      for (const ch of text) {
        count += Buffer.byteLength(ch);
        i += ch.length;
        bytes[i] = count;
      }
    }
    table.set(start, bytes);
  }
  const bytes = table.get(start);
  return [line + 1, bytes ? bytes[character] : character];
}

function token(expr) {
  while (ts.isParenthesizedExpression(expr) || ts.isNonNullExpression(expr) ||
         ts.isAsExpression(expr) || ts.isTypeAssertionExpression(expr)) expr = expr.expression;
  if (ts.isPropertyAccessExpression(expr)) return expr.name;
  if (ts.isElementAccessExpression(expr)) return expr.argumentExpression;
  return expr;
}

function declarationPoint(decl) {
  const sf = decl.getSourceFile();
  // TypeScript's declaration includes export/default/declare, which wrap a
  // separate tree-sitter declaration. Keep static/async/access modifiers.
  let offset = decl.getStart(sf);
  if (decl.modifiers?.length) {
    const keep = decl.modifiers.find(m => !ts.isDecorator(m) &&
      ![ts.SyntaxKind.ExportKeyword, ts.SyntaxKind.DefaultKeyword, ts.SyntaxKind.DeclareKeyword].includes(m.kind));
    offset = keep ? keep.getStart(sf) : ts.skipTrivia(sf.text, decl.modifiers.end);
  }
  const name = decl.name?.getText(sf) || "";
  return [name, relative(absolute(sf.fileName)), ...point(sf, offset)];
}

// A checker can recover from conflicting star exports by selecting the first
// candidate. Do not promote that recovery to a unique reference.
function conflictingExports(checker, cache, module) {
  if (cache.has(module)) return cache.get(module);
  const result = new Set();
  cache.set(module, result);
  const stars = (module.declarations || []).filter(ts.isSourceFile)
    .flatMap(file => file.statements.filter(n =>
      ts.isExportDeclaration(n) && !n.isTypeOnly && !n.exportClause && n.moduleSpecifier));
  if (stars.length < 2) return result;
  const names = new Map();
  for (const star of stars) {
    const from = checker.getSymbolAtLocation(star.moduleSpecifier);
    if (!from) continue;
    for (const entry of checker.getExportsOfModule(from)) {
      const key = entry.escapedName;
      if (key === "default" || module.exports?.has(key)) continue;
      const target = entry.flags & ts.SymbolFlags.Alias ? checker.getAliasedSymbol(entry) : entry;
      if (names.has(key) && names.get(key) !== target) result.add(key);
      names.set(key, target);
    }
  }
  return result;
}

function inspect(program, source, ambiguous) {
  const checker = program.getTypeChecker();
  const calls = [], imports = [], bases = [], types = [], conflicts = [];
  const members = [], implementers = [], flows = new Map();
  const file = relative(source.fileName);
  const externalImports = new Set();
  function actual(symbol) {
    return symbol && (symbol.flags & ts.SymbolFlags.Alias) ? checker.getAliasedSymbol(symbol) : symbol;
  }
  function symbol(node) {
    return actual(checker.getSymbolAtLocation(node));
  }
  function local(node) {
    return selected.has(absolute(node.getSourceFile().fileName));
  }
  function moduleOf(literal, requireMode) {
    const specifier = literal.text;
    const mode = requireMode ? ts.ModuleKind.CommonJS : ts.getModeForUsageLocation(source, literal, program.getCompilerOptions());
    const hit = ts.resolveModuleName(specifier, source.fileName, program.getCompilerOptions(), sys,
      undefined, undefined, mode).resolvedModule;
    const real = hit && localPath(hit.resolvedFileName);
    let target = real && selected.has(real) ? relative(real) : null;
    const declarations = symbol(literal)?.declarations || [];
    if (!target && !hit && declarations.length === 1 && local(declarations[0])) {
      target = relative(declarations[0].getSourceFile().fileName);
    }
    // An absent build product is not evidence against a source-level
    // workspace mapping. Defer these and incomplete configs to the indexer.
    if (!target && !hit) {
      const pkg = specifier.split("/").slice(0, specifier.startsWith("@") ? 2 : 1).join("/");
      if (workspaces.has(pkg) || [...incomplete].some(dir => inside(dir, source.fileName))) return;
    }
    if (!target && /\.(vue|astro|svelte)(\?|$)/.test(specifier)) return;
    imports.push([specifier, requireMode, target]);
    if (!target) externalImports.add(literal.parent);
  }
  function importedFromOutside(expr) {
    while (ts.isPropertyAccessExpression(expr) || ts.isElementAccessExpression(expr)) expr = expr.expression;
    const refs = checker.getSymbolAtLocation(expr)?.declarations || [];
    return refs.some(decl => {
      for (let n = decl; n && !ts.isSourceFile(n); n = n.parent) {
        if (externalImports.has(n)) return true;
        if (ts.isVariableDeclaration(n) && externalImports.has(n.initializer)) return true;
      }
      return false;
    });
  }
  function ambiguousImport(expr, id) {
    const head = ts.isPropertyAccessExpression(expr) ? expr.expression : id;
    for (const ref of checker.getSymbolAtLocation(head)?.declarations || []) {
      if (!ts.isImportSpecifier(ref) && !ts.isNamespaceImport(ref)) continue;
      const importDecl = ts.isNamespaceImport(ref) ? ref.parent.parent : ref.parent.parent.parent;
      const mod = symbol(importDecl.moduleSpecifier);
      const key = (ref.propertyName || id).escapedText;
      if (mod && conflictingExports(checker, ambiguous, mod).has(key)) return true;
    }
    return false;
  }
  function recordCall(node, expr) {
    const id = token(expr);
    if (!id || !(ts.isIdentifier(id) || ts.isPrivateIdentifier(id) || ts.isStringLiteralLike(id) ||
                 id.kind === ts.SyntaxKind.SuperKeyword)) return;
    const site = [...point(source, id.getStart(source)), id.getText(source)];
    const sym = symbol(id);
    const declarations = sym?.declarations || [];
    if (importedFromOutside(expr)) {
      calls.push([...site, null]);
      return;
    }
    if (ambiguousImport(expr, id)) {
      conflicts.push(site);
      return;
    }
    if (declarations.filter(d => ts.isFunctionLike(d) && d.body).length > 1) return;
    let target;
    if (ts.isNewExpression(node) || ts.isJsxOpeningElement(node) || ts.isJsxSelfClosingElement(node)) {
      target = sym?.valueDeclaration;
    }
    if (!target && !ts.isJsxOpeningElement(node) && !ts.isJsxSelfClosingElement(node)) {
      target = checker.getResolvedSignature(node)?.getDeclaration();
    }
    target ??= sym?.valueDeclaration;
    if (!target) {
      if (declarations.length && declarations.every(d => !local(d))) calls.push([...site, null]);
      return;
    }
    // A union signature can synthesize one signature from unrelated methods.
    // Only narrowing to a single symbol proves a unique runtime target.
    if (ts.isPropertyAccessExpression(expr) && checker.getTypeAtLocation(expr.expression).isUnion() &&
        declarations.length > 1 && new Set(declarations.map(d => d.parent)).size > 1) return;
    if (!local(target)) {
      if (!declarations.some(local)) calls.push([...site, null]);
      return;
    }
    if (ts.isObjectLiteralExpression(target.parent)) {
      const binding = target.parent.parent;
      if (ts.isVariableDeclaration(binding) && !(binding.parent.flags & ts.NodeFlags.Const)) return;
    }
    if (ts.isConstructorDeclaration(target)) target = target.parent;
    if (ts.isVariableDeclaration(target) || ts.isPropertyAssignment(target) || ts.isPropertyDeclaration(target)) {
      target = target.initializer;
    }
    if (!target) return;
    if (ts.isFunctionLike(target) && !target.body) {
      // The graph folds overload signatures onto the concrete body.
      const group = target.name && symbol(target.name)?.declarations;
      const implementation = group?.find(d => ts.isFunctionLike(d) && d.body);
      if (implementation && local(implementation)) target = implementation;
    }
    if (ts.isFunctionLike(target) || ts.isClassLike(target)) {
      calls.push([...site, declarationPoint(target)]);
    }
  }
  // A member a type only declares has no body to bind a call to. Its key is
  // where it is declared; a call through it can run each function the
  // checker sees assigned to it.
  function memberKeys(declarations) {
    return (declarations || []).filter(d =>
      (ts.isPropertySignature(d) || ts.isMethodSignature(d)) && local(d)).map(declarationPoint);
  }
  function plain(expr) {
    while (ts.isParenthesizedExpression(expr) || ts.isAsExpression(expr) || ts.isTypeAssertionExpression(expr) ||
           ts.isNonNullExpression(expr) || ts.isSatisfiesExpression(expr)) expr = expr.expression;
    return expr;
  }
  // A function, or the constant or declaration a name stands for. A name
  // that can be assigned again may hold another function by then.
  function functionOf(expr) {
    let value = plain(expr);
    if (ts.isIdentifier(value)) {
      const shorthand = ts.isShorthandPropertyAssignment(value.parent) && value.parent.name === value;
      const named = shorthand ? actual(checker.getShorthandAssignmentValueSymbol(value.parent)) : symbol(value);
      value = named?.valueDeclaration;
      if (value && ts.isVariableDeclaration(value)) {
        value = value.parent.flags & ts.NodeFlags.Const && value.initializer && plain(value.initializer);
      }
    }
    return value && ts.isFunctionLike(value) && value.body && local(value) ? value : null;
  }
  // What a property's declaration holds when it is called.
  function held(decl) {
    if (!decl) return null;
    if (ts.isPropertyAssignment(decl) || ts.isPropertyDeclaration(decl)) {
      return decl.initializer ? functionOf(decl.initializer) : null;
    }
    if (ts.isShorthandPropertyAssignment(decl)) return functionOf(decl.name);
    return ts.isMethodDeclaration(decl) && decl.body && local(decl) ? decl : null;
  }
  function implement(member, target) {
    if (target) for (const key of memberKeys(member?.declarations)) {
      implementers.push([key, declarationPoint(target)]);
    }
  }
  function recordImplementers(node) {
    if (ts.isBinaryExpression(node) && node.operatorToken.kind === ts.SyntaxKind.EqualsToken) {
      const left = plain(node.left);
      if (ts.isPropertyAccessExpression(left)) implement(symbol(left.name), functionOf(node.right));
    }
    // A value given where a type is expected supplies that type's members.
    if (!ts.isObjectLiteralExpression(node) && !ts.isIdentifier(node) && !ts.isNewExpression(node) &&
        !ts.isCallExpression(node)) return;
    if (ts.isIdentifier(node) && !ts.isExpressionNode(node)) return;
    const expected = checker.getContextualType(node);
    if (!expected) return;
    const target = checker.getNonNullableType(expected), given = checker.getTypeAtLocation(node);
    if (target === given || !((target.flags & ts.TypeFlags.StructuredType) && (given.flags & ts.TypeFlags.StructuredType))) return;
    if (!flows.has(given)) flows.set(given, new Set());
    if (flows.get(given).has(target)) return;
    flows.get(given).add(target);
    for (const member of checker.getPropertiesOfType(target)) {
      if (!memberKeys(member.declarations).length) continue;
      const own = checker.getPropertyOfType(given, member.name);
      for (const decl of own?.declarations || []) implement(member, held(decl));
    }
  }
  function recordMember(node) {
    if (!ts.isPropertyAccessExpression(node.expression)) return;
    const id = node.expression.name;
    // Not by the call's signature: members of one aliased type share it.
    const keys = memberKeys(symbol(id)?.declarations);
    if (keys.length) members.push([...point(source, id.getStart(source)), id.getText(source), keys]);
  }
  function recordType(expr) {
    const type = checker.getNonNullableType(checker.getTypeAtLocation(expr));
    if (type.isUnionOrIntersection()) return;
    const decls = (type.symbol?.declarations || []).filter(d =>
      local(d) && (ts.isClassLike(d) || ts.isInterfaceDeclaration(d)));
    if (decls.length === 1) types.push([...point(source, expr.getStart(source)), declarationPoint(decls[0])]);
  }
  function recordBases(node) {
    for (const clause of node.heritageClauses || []) {
      const relation = clause.token === ts.SyntaxKind.ImplementsKeyword ? "IMPLEMENTS" : "INHERITS";
      for (const parent of clause.types) {
        const id = token(parent.expression);
        if (!id || ambiguousImport(parent.expression, id)) continue;
        const declarations = (symbol(id)?.declarations || []).filter(d =>
          ts.isClassLike(d) || ts.isInterfaceDeclaration(d));
        if (!declarations.length) continue;
        bases.push([...point(source, id.getStart(source)), id.getText(source), relation,
          declarations.filter(local).map(declarationPoint)]);
      }
    }
  }
  function modules(node) {
    if ((ts.isImportDeclaration(node) || ts.isExportDeclaration(node)) &&
        node.moduleSpecifier && ts.isStringLiteralLike(node.moduleSpecifier)) {
      moduleOf(node.moduleSpecifier, false);
    } else if (ts.isCallExpression(node) && node.arguments.length && ts.isStringLiteralLike(node.arguments[0])) {
      if (node.expression.kind === ts.SyntaxKind.ImportKeyword) moduleOf(node.arguments[0], false);
      else if (ts.isIdentifier(node.expression) && node.expression.text === "require") moduleOf(node.arguments[0], true);
    } else if (ts.isImportEqualsDeclaration(node) && ts.isExternalModuleReference(node.moduleReference)) {
      moduleOf(node.moduleReference.expression, true);
    }
    ts.forEachChild(node, modules);
  }
  function visit(node) {
    recordImplementers(node);
    if (ts.isCallExpression(node)) recordMember(node);
    if (ts.isCallExpression(node) || ts.isNewExpression(node)) recordCall(node, node.expression);
    else if (ts.isTaggedTemplateExpression(node)) recordCall(node, node.tag);
    else if (ts.isJsxOpeningElement(node) || ts.isJsxSelfClosingElement(node)) recordCall(node, node.tagName);
    else if (ts.isClassLike(node) || ts.isInterfaceDeclaration(node)) recordBases(node);
    else if (ts.isVariableDeclaration(node) && node.initializer) recordType(node.initializer);
    ts.forEachChild(node, visit);
  }
  modules(source);
  visit(source);
  return { file, calls, imports, bases, types, conflicts, members, implementers };
}

function analyse(files, options, key) {
  if (!files.length) return;
  try {
    const host = ts.createCompilerHost(options, true);
    Object.assign(host, sys, {
      useCaseSensitiveFileNames: () => true, getCanonicalFileName: name => name,
      getSourceFile(file, version) {
        const name = localPath(file);
        const text = name && sys.readFile(name);
        return text == null ? undefined : ts.createSourceFile(name, text, version, true);
      }
    });
    const program = ts.createProgram({ rootNames: files, options, host });
    const ambiguous = new Map();
    for (const file of files) {
      const source = program.getSourceFile(file);
      if (!source) continue;
      try {
        rows.push(inspect(program, source, ambiguous));
        seen.add(file);
      } catch (error) {
        failed.add(relative(file));
        if (input.debug) console.error(error);
      }
    }
  } catch (error) {
    failed.add(key);
    if (input.debug) console.error(error);
  }
}

// A nested project owns its files before a workspace root that also includes
// them. Files outside all configs still participate in an inferred program.
const projects = [...configs].sort(([a], [b]) => b.split("/").length - a.split("/").length);
for (const [file, config] of projects) {
  const files = config.fileNames.map(absolute).filter(f => selected.has(f) && !seen.has(f));
  analyse(files, { ...config.options, allowJs: true, noEmit: true }, relative(file));
}
// Examples and tests are often deliberately excluded from the build. They
// still use the package's paths, exports conditions and module suffixes.
const inferred = new Map();
for (const file of selected) {
  if (seen.has(file)) continue;
  const owner = projects.find(([cfg]) => inside(path.dirname(cfg), file));
  const options = owner ? owner[1].options : defaults;
  if (!inferred.has(options)) inferred.set(options, []);
  inferred.get(options).push(file);
}
for (const [options, files] of inferred) {
  analyse(files, { ...defaults, ...options, allowJs: true, noEmit: true }, ".");
}
process.stdout.write(JSON.stringify({ rows, failed: [...failed] }));
