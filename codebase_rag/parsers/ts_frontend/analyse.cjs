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

// The names the project's own rules map into it, those of a Vite config
// among them, which the compiler never reads. The nearest folder's apply.
const aliases = input.aliases.map(([dir, names]) => [absolute(dir), names])
  .sort(([a], [b]) => b.length - a.length);
function aliased(specifier, file) {
  const owner = aliases.find(([dir]) => inside(dir, file));
  return !!owner && owner[1].some(([name, prefix]) =>
    prefix ? specifier.startsWith(name) : specifier === name);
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
  const table = columns.get(source) ?? new Map();
  columns.set(source, table);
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

// Long enough for real chains of names, and the end of a circular one.
const MAX_HOPS = 16;
function bare(expr) {
  while (ts.isParenthesizedExpression(expr) || ts.isNonNullExpression(expr) || ts.isAsExpression(expr) ||
         ts.isTypeAssertionExpression(expr) || ts.isSatisfiesExpression(expr)) expr = expr.expression;
  return expr;
}

function token(expr) {
  expr = bare(expr);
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

// The modules that a module re-exports whole, with a gap for one not found.
function starModules(checker, module) {
  return (module.declarations || []).filter(ts.isSourceFile)
    .flatMap(file => file.statements.filter(n =>
      ts.isExportDeclaration(n) && !n.isTypeOnly && !n.exportClause && n.moduleSpecifier))
    .map(star => checker.getSymbolAtLocation(star.moduleSpecifier));
}

// A checker can recover from conflicting star exports by selecting the first
// candidate. Do not promote that recovery to a unique reference.
function conflictingExports(checker, cache, module) {
  if (cache.has(module)) return cache.get(module);
  const result = new Set();
  cache.set(module, result);
  const stars = starModules(checker, module);
  if (stars.length < 2) return result;
  const names = new Map();
  for (const from of stars.filter(Boolean)) {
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

function local(node) {
  return selected.has(absolute(node.getSourceFile().fileName));
}

function named(expr) {
  return ts.isIdentifier(expr) || ts.isPropertyAccessExpression(expr);
}

// The value of a function's only `return`, null where it has several or none.
function onlyResult(maker) {
  if (ts.isVariableDeclaration(maker) && maker.initializer) maker = bare(maker.initializer);
  if (!ts.isFunctionLike(maker) || !maker.body) return null;
  if (!ts.isBlock(maker.body)) return maker.body;
  const results = [];
  (function collect(node) {
    if (ts.isFunctionLike(node) || ts.isClassLike(node)) return;
    if (ts.isReturnStatement(node)) results.push(node.expression);
    ts.forEachChild(node, collect);
  })(maker.body);
  return results.length === 1 ? results[0] : null;
}

// What a declaration is set to, where nothing can set it to something else.
function valueOf(decl) {
  if (ts.isVariableDeclaration(decl)) return decl.parent.flags & ts.NodeFlags.Const ? decl.initializer : null;
  if (ts.isPropertyAssignment(decl)) return decl.initializer;
  if (ts.isPropertyDeclaration(decl)) {
    return ts.getCombinedModifierFlags(decl) & ts.ModifierFlags.Readonly ? decl.initializer : null;
  }
  if (ts.isExportAssignment(decl)) return decl.expression;
  if (ts.isGetAccessorDeclaration(decl)) return onlyResult(decl);
  const assignment = ts.isBinaryExpression(decl) ? decl : decl.parent;
  return assignment && ts.isBinaryExpression(assignment) && (assignment === decl || assignment.left === decl) &&
    assignment.operatorToken.kind === ts.SyntaxKind.EqualsToken ? assignment.right : null;
}

// A member a type only declares has no body to bind a call to. Its key is
// where it is declared; a call through it can run each function the checker
// sees assigned to it.
function memberKeys(declarations) {
  return (declarations || []).filter(d =>
    (ts.isPropertySignature(d) || ts.isMethodSignature(d)) && local(d)).map(declarationPoint);
}

// The declarations of the property an expression names.
function propertyDeclarations(checker, expr) {
  const name = token(expr);
  return (name !== bare(expr) && checker.getSymbolAtLocation(name)?.declarations) || [];
}

// Whether `this.run = this.run.bind(this)` keeps the function it had.
function rebinds(checker, value, declarations) {
  const maker = ts.isCallExpression(value) && bare(value.expression);
  return Boolean(maker) && ts.isPropertyAccessExpression(maker) && maker.name.text === "bind" &&
    propertyDeclarations(checker, maker.expression).some(d => declarations.includes(d));
}

// The declarations of the properties a program assigns. What such a property
// was declared with may be gone by the time it is called.
function assignedProperties(program) {
  const checker = program.getTypeChecker(), found = new Set();
  const { FirstAssignment, LastAssignment } = ts.SyntaxKind;
  function collect(node) {
    const operator = ts.isBinaryExpression(node) ? node.operatorToken.kind : 0;
    if (operator >= FirstAssignment && operator <= LastAssignment) {
      const declarations = propertyDeclarations(checker, node.left);
      if (!rebinds(checker, bare(node.right), declarations)) for (const d of declarations) found.add(d);
    }
    ts.forEachChild(node, collect);
  }
  program.getSourceFiles().filter(local).forEach(collect);
  return found;
}

function structured(type) {
  return Boolean(type.flags & ts.TypeFlags.StructuredType);
}

// Whether an expression can be a value whose own members are known.
function canSupply(node) {
  return ts.isObjectLiteralExpression(node) || ts.isNewExpression(node) || ts.isCallExpression(node) ||
    (ts.isIdentifier(node) && ts.isExpressionNode(node));
}

function inspect(program, source, ambiguous, assigned) {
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
  // An absent build product is not evidence against a source-level workspace
  // mapping, nor a failed lookup against an alias. Defer these and incomplete
  // configs to the indexer.
  function undecided(specifier) {
    const pkg = specifier.split("/").slice(0, specifier.startsWith("@") ? 2 : 1).join("/");
    return aliased(specifier, source.fileName) || workspaces.has(pkg) ||
      [...incomplete].some(dir => inside(dir, source.fileName));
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
    if (!target && !hit && undecided(specifier)) return;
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
  function memberOf(decl) {
    const pattern = decl.parent;
    if (decl.initializer || !ts.isObjectBindingPattern(pattern) || !ts.isVariableDeclaration(pattern.parent) ||
        !(pattern.parent.parent.flags & ts.NodeFlags.Const)) return null;
    const key = decl.propertyName || decl.name;
    return ts.isIdentifier(key) ? checker.getPropertyOfType(checker.getTypeAtLocation(pattern), key.text) : null;
  }
  // A call's signature comes from the callee's type, and a type can be that of
  // another function: `const f: typeof a = b` has the signature of `a` and
  // runs `b`. So follow what the name holds, and trust the signature only when
  // that is the function it was declared by.
  function holds(sym, fn, hops = 0) {
    return hops < MAX_HOPS && (actual(sym)?.declarations || []).some(decl => {
      if (decl === fn) return true;
      if (ts.isShorthandPropertyAssignment(decl)) {
        return holds(checker.getShorthandAssignmentValueSymbol(decl), fn, hops + 1);
      }
      if (ts.isBindingElement(decl)) return holds(memberOf(decl), fn, hops + 1);
      const value = valueOf(decl);
      return Boolean(value) && yields(value, fn, hops + 1);
    });
  }
  // The function a constant stands for, whatever type it is declared to have.
  function constant(sym, hops = 0) {
    const decl = actual(sym)?.valueDeclaration;
    if (!decl || hops === MAX_HOPS || ts.isFunctionLike(decl)) return decl;
    const value = valueOf(decl) && bare(valueOf(decl));
    return value && named(value) ? constant(symbol(token(value)), hops + 1) : decl;
  }
  function yields(value, fn, hops) {
    value = bare(value);
    if (value === fn) return true;
    if (!ts.isCallExpression(value)) return named(value) && holds(symbol(token(value)), fn, hops);
    // `useCallback(() => ...)` hands back the one function it is given.
    const given = value.arguments.filter(arg => checker.getTypeAtLocation(arg).getCallSignatures().length);
    if (given.length === 1 && yields(given[0], fn, hops + 1)) return true;
    const maker = named(value.expression) && symbol(token(value.expression))?.valueDeclaration;
    const made = maker && onlyResult(maker);
    return Boolean(made) && yields(made, fn, hops + 1);
  }
  // The declaration a call runs, null or undefined where the checker has none.
  function calledBy(node, sym) {
    const declared = sym?.valueDeclaration;
    if (ts.isJsxOpeningElement(node) || ts.isJsxSelfClosingElement(node) ||
        (ts.isNewExpression(node) && declared)) return declared;
    const signature = checker.getResolvedSignature(node)?.getDeclaration();
    const trusted = !signature?.body || !sym?.declarations?.length || holds(sym, signature);
    return (trusted ? signature : constant(sym)) ?? declared;
  }
  // A union signature can synthesize one signature from unrelated methods.
  // Only narrowing to a single symbol proves a unique runtime target.
  function unrelatedMethods(expr, declarations) {
    return ts.isPropertyAccessExpression(expr) && checker.getTypeAtLocation(expr.expression).isUnion() &&
      new Set(declarations.map(d => d.parent)).size > 1;
  }
  // The function or class a declaration stands for, null where that can change.
  function definitionOf(target) {
    if (ts.isObjectLiteralExpression(target.parent)) {
      const binding = target.parent.parent;
      if (ts.isVariableDeclaration(binding) && !(binding.parent.flags & ts.NodeFlags.Const)) return null;
    }
    if (ts.isConstructorDeclaration(target)) return target.parent;
    if (ts.isVariableDeclaration(target) || ts.isPropertyAssignment(target) || ts.isPropertyDeclaration(target)) {
      target = target.initializer;
    }
    if (!target || ts.isClassLike(target)) return target;
    if (!ts.isFunctionLike(target)) return null;
    if (target.body) return target;
    // The graph folds overload signatures onto the concrete body.
    const group = target.name && symbol(target.name)?.declarations;
    const implementation = group?.find(d => ts.isFunctionLike(d) && d.body);
    return implementation && local(implementation) ? implementation : target;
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
    const target = calledBy(node, sym);
    // Reading a getter gives what it returns, not the getter.
    if (target && (ts.isAccessor(target) || unrelatedMethods(expr, declarations))) return;
    if (target && local(target)) {
      const definition = definitionOf(target);
      if (definition) calls.push([...site, declarationPoint(definition)]);
    } else if ((target || declarations.length) && !declarations.some(local)) {
      calls.push([...site, null]);
    }
  }
  // The declaration a name stands for, or what a constant is set to. A name
  // that can be assigned again may hold another function by then.
  function standsFor(id) {
    const shorthand = ts.isShorthandPropertyAssignment(id.parent) && id.parent.name === id;
    const sym = shorthand ? actual(checker.getShorthandAssignmentValueSymbol(id.parent)) : symbol(id);
    const decl = sym?.valueDeclaration;
    if (!decl || !ts.isVariableDeclaration(decl)) return decl;
    const value = valueOf(decl);
    return value && bare(value);
  }
  function functionOf(expr) {
    const value = bare(expr);
    const found = ts.isIdentifier(value) ? standsFor(value) : value;
    return found && ts.isFunctionLike(found) && found.body && local(found) ? found : null;
  }
  // What a property's declaration holds when it is called.
  function held(decl) {
    if (assigned().has(decl)) return null;
    if (ts.isMethodDeclaration(decl)) return decl.body && local(decl) ? decl : null;
    const value = ts.isShorthandPropertyAssignment(decl) ? decl.name
      : (ts.isPropertyAssignment(decl) || ts.isPropertyDeclaration(decl)) && decl.initializer;
    return value ? functionOf(value) : null;
  }
  function implement(member, target) {
    if (target) for (const key of memberKeys(member?.declarations)) {
      implementers.push([key, declarationPoint(target)]);
    }
  }
  // Whether this pair of types has not been compared yet.
  function newFlow(given, target) {
    if (!flows.has(given)) flows.set(given, new Set());
    const seen = flows.get(given);
    return !seen.has(target) && Boolean(seen.add(target));
  }
  // The types a value is given as: of a union, those it can be.
  function acceptedAs(given, target) {
    const fits = target.isUnion() ? target.types.filter(type => checker.isTypeAssignableTo(given, type)) : [];
    return fits.length ? fits : [target];
  }
  // A value given where a type is expected supplies that type's members.
  function supply(node) {
    const expected = checker.getContextualType(node);
    if (!expected) return;
    const target = checker.getNonNullableType(expected), given = checker.getTypeAtLocation(node);
    if (target === given || !structured(target) || !structured(given)) return;
    if (!newFlow(given, target)) return;
    for (const member of acceptedAs(given, target).flatMap(type => checker.getPropertiesOfType(type))) {
      if (!memberKeys(member.declarations).length) continue;
      const own = checker.getPropertyOfType(given, member.name);
      for (const decl of own?.declarations || []) implement(member, held(decl));
    }
  }
  function recordImplementers(node) {
    if (ts.isBinaryExpression(node) && node.operatorToken.kind === ts.SyntaxKind.EqualsToken) {
      const left = bare(node.left);
      if (ts.isPropertyAccessExpression(left)) implement(symbol(left.name), functionOf(node.right));
    } else if (canSupply(node)) {
      supply(node);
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
  // Node's loader, not a function of the project that is named like it.
  function isLoader(id) {
    const declarations = checker.getSymbolAtLocation(id)?.declarations || [];
    return declarations.every(d => !local(d) || (ts.isVariableDeclaration(d) &&
      d.initializer && ts.isCallExpression(d.initializer) &&
      token(d.initializer.expression).text === "createRequire"));
  }
  function modules(node) {
    if ((ts.isImportDeclaration(node) || ts.isExportDeclaration(node)) &&
        node.moduleSpecifier && ts.isStringLiteralLike(node.moduleSpecifier)) {
      moduleOf(node.moduleSpecifier, false);
    } else if (ts.isCallExpression(node) && node.arguments.length && ts.isStringLiteralLike(node.arguments[0])) {
      if (node.expression.kind === ts.SyntaxKind.ImportKeyword) moduleOf(node.arguments[0], false);
      else if (ts.isIdentifier(node.expression) && node.expression.text === "require" &&
               isLoader(node.expression)) moduleOf(node.arguments[0], true);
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
    let written = null;
    const assigned = () => {
      written = written || assignedProperties(program);
      return written;
    };
    for (const file of files) {
      const source = program.getSourceFile(file);
      if (!source) continue;
      try {
        rows.push(inspect(program, source, ambiguous, assigned));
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
