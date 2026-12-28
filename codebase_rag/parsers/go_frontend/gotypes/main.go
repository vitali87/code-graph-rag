// Go semantic frontend for cgr's hybrid mode (issue #1179). Loads the target
// module with go/packages (NeedTypes|NeedTypesInfo|NeedSyntax) and emits
// location-keyed facts the tree-sitter name trie cannot derive: the exact
// first-party callee of every call expression (from types.Info.Uses, so
// embedded-struct method promotion and scope shadowing resolve by the real type
// rules), the call sites whose callee resolves OUTSIDE the module (stdlib,
// deps) so the fallback must not fabricate a first-party edge there, and the
// implementer->interface pairs that types.Implements proves (Go interfaces are
// satisfied structurally, so there is no syntactic base list to read -- the
// compiler is the only source of these IMPLEMENTS edges). A call through a
// variable (a method-value or func-value binding) resolves to a *types.Var,
// so it too suppresses the fallback to a same-named declaration.
//
// Packages load WITH their tests (issue #2571): a `_test.go` file is compiled
// only into a test variant, so without them every test file stayed on the
// name heuristics. go/packages then returns each tested package up to four
// times (`p`, `p [p.test]` holding p's files plus its internal tests,
// `p_test [p.test]` for an external test package, and the generated `p.test`
// main), and a file's facts are taken from the first variant that holds it:
// plain packages first, so a non-test file answers exactly as without tests.
//
// Columns are 0-based BYTE offsets on both the call-site and target sides, to
// match tree-sitter's start_point: go/token reports 1-based byte columns, so
// every emitted column is Column-1. Facts are emitted only from packages that
// type-check cleanly; a missing toolchain, no go.mod, a load error, an
// ill-typed package or an empty result all leave cgr on pure tree-sitter.
//
// Run: gotypes <repo-root>   (honours CGR_IGNORE_DIRS, comma-separated,
// CGR_GO_OVERLAY, a `go build -overlay` file, and CGR_GO_MODFILE, a
// `go build -modfile` file)
//
// The module asks for the oldest Go the helper builds with (issue #2395), and
// below go 1.23 the default GODEBUG resolves `type A = B` to B's Named type,
// which would list an alias as a second declaration of B in the implements
// pass. The directive keeps aliases distinct on every supported toolchain.
//
//go:debug gotypesalias=1
package main

import (
	"encoding/json"
	"fmt"
	"go/ast"
	"go/token"
	"go/types"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"

	"golang.org/x/tools/go/packages"
)

type callFact struct {
	File  string `json:"file"`
	Line  int    `json:"line"`
	Col   int    `json:"col"`
	Name  string `json:"name"`
	TFile string `json:"tfile"`
	TLine int    `json:"tline"`
	TCol  int    `json:"tcol"`
}

type externalFact struct {
	File string `json:"file"`
	Line int    `json:"line"`
	Col  int    `json:"col"`
	Name string `json:"name"`
	// Module is the path of the module providing the callee's package and
	// Dir that module's source directory, both empty for the standard
	// library, a callee with no package, or a vendored module (vendor mode
	// names no directory). The tool sees one module at a time, so a sibling
	// module of the same repository (`replace => ../liba`, `go.work`) is
	// outside it too; the consumer, which knows every in-repo module, tells
	// the two apart (issue #2809). The module, not the package path:
	// `example.com/root/plugin` can be a separate dependency module under an
	// in-repo module's path. And its directory: a published
	// `example.com/liba` loads from the module cache, not the repository's
	// copy of that module.
	Module string `json:"module,omitempty"`
	Dir    string `json:"dir,omitempty"`
	// The callee's declaration, for one in a module loaded from a local
	// folder (`replace => ../liba`, a `go.work` module): its file from the
	// analysed module's root, so it can open with `../`. The consumer uses
	// it once it knows the module as the repository's.
	TFile string `json:"tfile,omitempty"`
	TLine int    `json:"tline,omitempty"`
	TCol  int    `json:"tcol,omitempty"`
}

// moduleRef is the module that provides a loaded package.
type moduleRef struct {
	path string
	dir  string
	// local is a module loaded from a folder a `replace` or a `go.work`
	// names, not from the module cache.
	local bool
}

// implementsFact is a position-join, never a name-map: Go reuses simple type
// names across packages (Reader, Writer, Handler), so both sides carry the
// declaring identifier's (file, line, col) and the consumer resolves each to a
// graph node through the type-location map, never by name.
type implementsFact struct {
	File  string `json:"file"`
	Line  int    `json:"line"`
	Col   int    `json:"col"`
	Name  string `json:"name"`
	IFile string `json:"ifile"`
	ILine int    `json:"iline"`
	ICol  int    `json:"icol"`
	IName string `json:"iname"`
	// The module of an implementer, or of an interface, that a sibling
	// module declares, and its folder: both empty for one of this module.
	// Its file is then spelled as externalFact's TFile is.
	Module  string `json:"module,omitempty"`
	Dir     string `json:"dir,omitempty"`
	IModule string `json:"imodule,omitempty"`
	IDir    string `json:"idir,omitempty"`
}

type payload struct {
	Calls      []callFact       `json:"calls"`
	Externals  []externalFact   `json:"externals"`
	Implements []implementsFact `json:"implements"`
	// Refuted lists the pairs across two modules whose method names all
	// match and that types.Implements refuses. A pair within one module is
	// answered by its absence from Implements (see Compared); across two,
	// only a run that loads both can say so.
	Refuted []implementsFact `json:"refuted"`
	// Checked lists the files of every package that type-checked cleanly:
	// the only files the facts above speak for. A file the build leaves out
	// (another GOOS's, a build tag's, cgo's) or one in an ill-typed package
	// was never seen, so a pair missing from Implements says nothing there.
	Checked []string `json:"checked"`
	// Compared lists the declarations of every type and interface the
	// implements pass compared. A checked file can still declare one it
	// skips (a generic type, a generic interface), and a pair missing from
	// Implements says nothing of it either.
	Compared []positionFact `json:"compared"`
}

// positionFact is a declaring identifier's repo-relative file, 1-based line
// and 0-based byte column, as every other fact spells a position.
type positionFact struct {
	File string `json:"file"`
	Line int    `json:"line"`
	Col  int    `json:"col"`
}

// typeEntry is a first-party named type gathered for the implements pass: the
// resolved declaration position plus the *types.Named needed by
// types.Implements.
type typeEntry struct {
	named *types.Named
	rel   string
	line  int
	col   int
	name  string
	// testOnly marks a type first declared by a test variant: no plain
	// package holds it, so the plain pass has no same-universe twin for it.
	testOnly bool
	// module is the sibling module declaring the type, zero for this one.
	module moduleRef
}

// variantTypes is every named type the variants of one test binary declare,
// re-declarations of the package's own types included. A test variant
// re-declares the package, so `Speak(m Msg)` on a test-only type names the
// variant's Msg, and only that variant's interfaces can be satisfied by it.
type variantTypes struct {
	namedTypes []typeEntry
	interfaces []typeEntry
}

type collector struct {
	root      string
	mainPaths map[string]bool
	// Package path -> the module that provides it, for every loaded package
	// that belongs to a module with a source directory.
	modules    map[string]moduleRef
	ignored    map[string]bool
	out        *payload
	namedTypes []typeEntry
	interfaces []typeEntry
	// The types and interfaces of the sibling modules this one loads from
	// local folders: each is paired with this module's own.
	siblings variantTypes
	// Files and type declarations already answered by an earlier variant of
	// the same package; a later variant adds only what it alone holds.
	seenFiles map[string]bool
	seenTypes map[string]bool
	// Test binary (`p.test`) -> the types its variants declare.
	variants map[string]*variantTypes
	checked  map[string]bool
	compared map[string]positionFact
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, err)
	os.Exit(1)
}

func main() {
	if len(os.Args) < 2 {
		emit(payload{
			Calls:     []callFact{},
			Externals: []externalFact{},
			Refuted:   []implementsFact{},
			Checked:   []string{},
			Compared:  []positionFact{},
		})
		return
	}
	root, err := filepath.Abs(os.Args[1])
	if err != nil {
		fail(err)
	}
	cfg := &packages.Config{
		Mode: packages.NeedName | packages.NeedFiles | packages.NeedSyntax |
			packages.NeedTypes | packages.NeedTypesInfo | packages.NeedImports |
			packages.NeedDeps | packages.NeedModule,
		Dir:   root,
		Tests: true,
	}
	// cgr's overlay deletes each named pipe, socket and device from the
	// build's view: a load opens every source file of a package to read its
	// build constraints, and opening a pipe blocks until something writes to
	// it (issue #3736).
	if overlay := os.Getenv("CGR_GO_OVERLAY"); overlay != "" {
		cfg.BuildFlags = append(cfg.BuildFlags, "-overlay="+overlay)
	}
	// The module file a -modfile in cgr's GOFLAGS names, which cgr takes out
	// of the GOFLAGS this run inherits (issue #3805). go/packages asks Go its
	// version with GO111MODULE=off before it loads, and Go refuses -modfile
	// outside module mode; that query drops the build flags, and every load
	// gets them, run from the module's folder as GOFLAGS would be.
	if modfile := os.Getenv("CGR_GO_MODFILE"); modfile != "" {
		cfg.BuildFlags = append(cfg.BuildFlags, "-modfile="+modfile)
	}
	pkgs, err := packages.Load(cfg, "./...")
	if err != nil {
		fail(err)
	}
	// A test variant's ID carries the test binary in brackets (`p [p.test]`)
	// while its PkgPath does not; the plain package's ID IS its PkgPath.
	sort.SliceStable(pkgs, func(i, j int) bool {
		return pkgs[i].ID == pkgs[i].PkgPath && pkgs[j].ID != pkgs[j].PkgPath
	})
	mainPaths := map[string]bool{}
	for _, pkg := range pkgs {
		if pkg.PkgPath != "" {
			mainPaths[pkg.PkgPath] = true
		}
	}
	modules := map[string]moduleRef{}
	packages.Visit(pkgs, nil, func(pkg *packages.Package) {
		if pkg.Module == nil {
			return
		}
		if dir := moduleDir(pkg.Module); dir != "" {
			modules[pkg.PkgPath] = moduleRef{
				path: pkg.Module.Path, dir: dir, local: localModule(pkg.Module),
			}
		}
	})
	col := &collector{
		root:      root,
		mainPaths: mainPaths,
		modules:   modules,
		ignored:   ignoredDirs(),
		out: &payload{
			Calls:      []callFact{},
			Externals:  []externalFact{},
			Implements: []implementsFact{},
			Refuted:    []implementsFact{},
		},
		seenFiles: map[string]bool{},
		seenTypes: map[string]bool{},
		variants:  map[string]*variantTypes{},
		checked:   map[string]bool{},
		compared:  map[string]positionFact{},
	}
	for _, pkg := range pkgs {
		col.collectPackage(pkg)
	}
	packages.Visit(pkgs, nil, col.gatherSibling)
	col.collectImplements()
	col.out.Checked = sortedKeys(col.checked)
	col.out.Compared = sortedPositions(col.compared)
	emit(*col.out)
}

// moduleDir is a module's source directory: its replacement's when one
// applies (vendor mode fills in only that one), else its own, which is the
// module cache for a published version.
func moduleDir(module *packages.Module) string {
	if module.Replace != nil {
		return module.Replace.Dir
	}
	return module.Dir
}

// localModule is whether a module's source is a folder of its own rather
// than the module cache's: a workspace's module, or a `replace` by a path,
// which carries no version.
func localModule(module *packages.Module) bool {
	if module.Replace != nil {
		return module.Replace.Version == ""
	}
	return module.Main
}

func sortedPositions(positions map[string]positionFact) []positionFact {
	out := make([]positionFact, 0, len(positions))
	for _, key := range sortedKeys(keySet(positions)) {
		out = append(out, positions[key])
	}
	return out
}

func keySet(positions map[string]positionFact) map[string]bool {
	keys := make(map[string]bool, len(positions))
	for key := range positions {
		keys[key] = true
	}
	return keys
}

func sortedKeys(set map[string]bool) []string {
	keys := make([]string, 0, len(set))
	for key := range set {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	return keys
}

func (c *collector) collectPackage(pkg *packages.Package) {
	// packages.Load returns a nil error while recording parse/type errors on
	// the package itself; its resolutions are then untrustworthy, so skip it
	// and let tree-sitter own its calls. Cleanly-typed packages still emit.
	if pkg.TypesInfo == nil || len(pkg.Errors) > 0 {
		return
	}
	fset := pkg.Fset
	for _, file := range pkg.Syntax {
		if rel, _, _, ok := c.position(fset, file.Pos()); ok {
			c.checked[rel] = true
		}
		name := fset.File(file.Pos()).Name()
		if c.seenFiles[name] {
			continue
		}
		c.seenFiles[name] = true
		ast.Inspect(file, func(n ast.Node) bool {
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			c.collectCall(call, pkg, fset)
			return true
		})
	}
	c.gatherTypes(pkg)
}

// gatherTypes records this package's first-party named types, split into
// interfaces (candidate IMPLEMENTS targets) and concrete named types
// (candidate implementers), for the cross-package implements pass. Only
// cleanly-typed, in-repo declarations are kept; empty interfaces are dropped
// because everything satisfies them and the edge carries no signal.
func (c *collector) gatherTypes(pkg *packages.Package) {
	universe := testUniverse(pkg)
	scope := pkg.Types.Scope()
	for _, name := range scope.Names() {
		entry, ok := c.namedTypeEntry(pkg, scope.Lookup(name))
		if !ok {
			continue
		}
		iface, isIface := entry.named.Underlying().(*types.Interface)
		if isIface && iface.NumMethods() == 0 {
			continue
		}
		// Each test variant re-declares every type of its package; the plain
		// pass pairs a type once, from the variant that first held it.
		key := fmt.Sprintf("%s:%d:%d", entry.rel, entry.line, entry.col)
		c.compared[key] = positionFact{File: entry.rel, Line: entry.line, Col: entry.col}
		first := !c.seenTypes[key]
		c.seenTypes[key] = true
		entry.testOnly = first && universe != ""
		if universe != "" {
			c.variant(universe).add(entry, isIface)
		}
		if !first {
			continue
		}
		if isIface {
			c.interfaces = append(c.interfaces, entry)
		} else {
			c.namedTypes = append(c.namedTypes, entry)
		}
	}
}

// gatherSibling records the types a dependency package of a sibling module
// declares. A test variant re-declares them, so only the plain package's are
// the ones this module's own plain packages import.
func (c *collector) gatherSibling(pkg *packages.Package) {
	module := c.modules[pkg.PkgPath]
	if !module.local || c.mainPaths[pkg.PkgPath] || pkg.ID != pkg.PkgPath ||
		pkg.Types == nil || len(pkg.Errors) > 0 {
		return
	}
	scope := pkg.Types.Scope()
	for _, name := range scope.Names() {
		entry, ok := c.typeEntryAt(pkg, scope.Lookup(name), c.siblingPosition)
		if !ok {
			continue
		}
		entry.module = module
		iface, isIface := entry.named.Underlying().(*types.Interface)
		if isIface && iface.NumMethods() == 0 {
			continue
		}
		c.siblings.add(entry, isIface)
	}
}

func (c *collector) variant(universe string) *variantTypes {
	v, ok := c.variants[universe]
	if !ok {
		v = &variantTypes{}
		c.variants[universe] = v
	}
	return v
}

func (v *variantTypes) add(entry typeEntry, isIface bool) {
	if isIface {
		v.interfaces = append(v.interfaces, entry)
	} else {
		v.namedTypes = append(v.namedTypes, entry)
	}
}

// testUniverse is the test binary a test variant is compiled into (`p.test`
// for `p [p.test]` and `p_test [p.test]`), or "" for a plain package.
func testUniverse(pkg *packages.Package) string {
	if pkg.ID == pkg.PkgPath || !strings.HasSuffix(pkg.ID, "]") {
		return ""
	}
	open := strings.LastIndex(pkg.ID, " [")
	if open < 0 {
		return ""
	}
	return pkg.ID[open+2 : len(pkg.ID)-1]
}

// namedTypeEntry returns obj as a typeEntry when it is a non-generic named
// type declared in the repo.
func (c *collector) namedTypeEntry(pkg *packages.Package, obj types.Object) (typeEntry, bool) {
	return c.typeEntryAt(pkg, obj, c.position)
}

// positionOf spells a declaration's place, or reports it out of reach.
type positionOf func(*token.FileSet, token.Pos) (string, int, int, bool)

func (c *collector) typeEntryAt(
	pkg *packages.Package, obj types.Object, position positionOf,
) (typeEntry, bool) {
	typeName, ok := obj.(*types.TypeName)
	if !ok {
		return typeEntry{}, false
	}
	named, ok := typeName.Type().(*types.Named)
	if !ok {
		return typeEntry{}, false
	}
	// Uninstantiated generic types: types.Implements is not contractually
	// specified for a type with live type parameters (it happens not to
	// panic on go1.23, but the result is not part of the API guarantee), so
	// skip them on BOTH the implementer and the interface side rather than
	// emit a version-dependent edge -- the frontend degrades to tree-sitter.
	if named.TypeParams().Len() > 0 {
		return typeEntry{}, false
	}
	rel, line, col, ok := position(pkg.Fset, typeName.Pos())
	if !ok {
		return typeEntry{}, false
	}
	return typeEntry{named: named, rel: rel, line: line, col: col, name: typeName.Name()}, true
}

// collectImplements pairs every first-party concrete type with every
// first-party interface it satisfies (value- or pointer-receiver method set).
// Both sides are proven by types.Implements, so an edge is emitted only when
// the compiler agrees -- no structural guessing on the tree-sitter side.
//
// A test-only type is then paired again inside its own test binary: a
// signature naming a type of the package (`Speak(m Msg)`) names the test
// variant's re-declared Msg there, which the plain package's interface does
// not, so only that binary's copy of the interface can prove the pair. The
// same holds for a test-only interface and the package's own types. A pair of
// two production types was already proven by the plain pass.
func (c *collector) collectImplements() {
	emitted := map[string]bool{}
	c.pairAll(c.namedTypes, slices.Concat(c.interfaces, c.siblings.interfaces), false, emitted)
	c.pairAll(c.siblings.namedTypes, c.interfaces, false, emitted)
	universes := make([]string, 0, len(c.variants))
	for universe := range c.variants {
		universes = append(universes, universe)
	}
	sort.Strings(universes)
	for _, universe := range universes {
		v := c.variants[universe]
		c.pairAll(v.namedTypes, v.interfaces, true, emitted)
	}
}

// pairAll pairs each type with each interface, or only the pairs that a
// test-only declaration is part of.
func (c *collector) pairAll(
	namedTypes, interfaces []typeEntry, testOnly bool, emitted map[string]bool,
) {
	asking := byMethod(interfaces)
	for _, t := range namedTypes {
		for _, n := range asking.candidates(t.named) {
			if i := interfaces[n]; !testOnly || t.testOnly || i.testOnly {
				c.pairImplements(t, i, emitted)
			}
		}
	}
}

// methodIndex groups interfaces, by their place in a list, under one method
// each asks for. A type without that method satisfies none of the group, and
// a repository of many modules has too many pairs to compare them all.
type methodIndex map[string][]int

func byMethod(interfaces []typeEntry) methodIndex {
	asking := methodIndex{}
	for n, entry := range interfaces {
		if iface, ok := entry.named.Underlying().(*types.Interface); ok && iface.NumMethods() > 0 {
			id := iface.Method(0).Id()
			asking[id] = append(asking[id], n)
		}
	}
	return asking
}

// candidates is the interfaces that ask for a method of t's, or of *t's, in
// the order of the list.
func (asking methodIndex) candidates(t *types.Named) []int {
	var found []int
	for method := range types.NewMethodSet(types.NewPointer(t)).Methods() {
		found = append(found, asking[method.Obj().Id()]...)
	}
	sort.Ints(found)
	return found
}

// pairImplements emits t IMPLEMENTS i once per declaration pair when the
// compiler proves it.
func (c *collector) pairImplements(t, i typeEntry, emitted map[string]bool) {
	if t.named == i.named {
		return
	}
	proven := implementsIface(t.named, i.named)
	// A test-only type names its package's re-declared types, and a sibling's
	// signatures name the plain package's: a mismatch refutes nothing there.
	comparable := t.module != i.module && !t.testOnly && !i.testOnly
	if !proven && (!comparable || !namesEveryMethod(t.named, i.named)) {
		return
	}
	key := fmt.Sprintf("%s:%d:%d>%s:%d:%d", t.rel, t.line, t.col, i.rel, i.line, i.col)
	if emitted[key] {
		return
	}
	emitted[key] = true
	pair := implementsFact{
		File: t.rel, Line: t.line, Col: t.col, Name: t.name,
		IFile: i.rel, ILine: i.line, ICol: i.col, IName: i.name,
		Module: t.module.path, Dir: t.module.dir,
		IModule: i.module.path, IDir: i.module.dir,
	}
	if proven {
		c.out.Implements = append(c.out.Implements, pair)
	} else {
		c.out.Refuted = append(c.out.Refuted, pair)
	}
}

// namesEveryMethod is whether t, or *t, has a method of each name iface
// asks for, whatever its signature.
func namesEveryMethod(t, ifaceNamed *types.Named) bool {
	iface, ok := ifaceNamed.Underlying().(*types.Interface)
	if !ok {
		return false
	}
	for method := range iface.Methods() {
		found, _, _ := types.LookupFieldOrMethod(
			types.NewPointer(t), false, method.Pkg(), method.Name())
		if _, isMethod := found.(*types.Func); !isMethod {
			return false
		}
	}
	return true
}

// implementsIface is true when t satisfies iface through either its value or
// its pointer method set (a pointer-receiver method only lands on *T).
func implementsIface(t, ifaceNamed *types.Named) bool {
	iface, ok := ifaceNamed.Underlying().(*types.Interface)
	if !ok {
		return false
	}
	return types.Implements(t, iface) || types.Implements(types.NewPointer(t), iface)
}

func (c *collector) collectCall(call *ast.CallExpr, pkg *packages.Package, fset *token.FileSet) {
	name := calleeName(call.Fun)
	if name == nil {
		return
	}
	rel, line, col, ok := c.position(fset, name.Pos())
	if !ok {
		return
	}
	obj := pkg.TypesInfo.Uses[name]
	if _, variable := obj.(*types.Var); variable {
		if typ := pkg.TypesInfo.TypeOf(call.Fun); typ != nil {
			if _, callable := typ.Underlying().(*types.Signature); callable {
				c.out.Externals = append(c.out.Externals, externalFact{
					File: rel, Line: line, Col: col, Name: name.Name,
				})
			}
		}
		return
	}
	fn, ok := obj.(*types.Func)
	if !ok {
		return
	}
	if fn.Pkg() == nil || !c.mainPaths[fn.Pkg().Path()] {
		external := externalFact{File: rel, Line: line, Col: col, Name: name.Name}
		c.nameModule(&external, fn, fset)
		c.out.Externals = append(c.out.Externals, external)
		return
	}
	trel, tline, tcol, ok := c.position(fset, fn.Pos())
	if !ok {
		return
	}
	c.out.Calls = append(c.out.Calls, callFact{
		File: rel, Line: line, Col: col, Name: name.Name,
		TFile: trel, TLine: tline, TCol: tcol,
	})
}

// nameModule records the module fn is from, and where a sibling module of the
// repository declares it.
func (c *collector) nameModule(external *externalFact, fn *types.Func, fset *token.FileSet) {
	if fn.Pkg() == nil {
		return
	}
	module := c.modules[fn.Pkg().Path()]
	external.Module, external.Dir = module.path, module.dir
	if !module.local {
		return
	}
	if file, line, col, ok := c.siblingPosition(fset, fn.Pos()); ok {
		external.TFile, external.TLine, external.TCol = file, line, col
	}
}

// calleeName is the call's name token: the bare identifier for f(), or the
// selector tail for x.M() and pkg.F(). Conversions and computed callees have
// no name token and are skipped.
func calleeName(fun ast.Expr) *ast.Ident {
	switch node := fun.(type) {
	case *ast.Ident:
		return node
	case *ast.SelectorExpr:
		return node.Sel
	case *ast.IndexExpr:
		return calleeName(node.X)
	case *ast.IndexListExpr:
		return calleeName(node.X)
	case *ast.ParenExpr:
		return calleeName(node.X)
	}
	return nil
}

// position returns the repo-relative forward-slash path plus 1-based line and
// 0-based BYTE column of pos, or ok=false when the position is invalid or the
// file falls outside the repo or an ignored directory.
func (c *collector) position(fset *token.FileSet, pos token.Pos) (string, int, int, bool) {
	rel, line, col, ok := c.siblingPosition(fset, pos)
	if !ok || strings.HasPrefix(rel, "../") {
		return "", 0, 0, false
	}
	return rel, line, col, true
}

// siblingPosition is position for a declaration of a sibling module, whose
// path may leave the analysed module's root.
func (c *collector) siblingPosition(fset *token.FileSet, pos token.Pos) (string, int, int, bool) {
	if !pos.IsValid() {
		return "", 0, 0, false
	}
	p := fset.Position(pos)
	rel, err := filepath.Rel(c.root, p.Filename)
	if err != nil {
		return "", 0, 0, false
	}
	rel = filepath.ToSlash(rel)
	for _, part := range strings.Split(rel, "/") {
		if c.ignored[part] {
			return "", 0, 0, false
		}
	}
	return rel, p.Line, p.Column - 1, true
}

func emit(out payload) {
	data, err := json.Marshal(out)
	if err != nil {
		fail(err)
	}
	os.Stdout.Write(data)
	os.Stdout.Write([]byte("\n"))
}

func ignoredDirs() map[string]bool {
	ignored := map[string]bool{}
	for _, part := range strings.Split(os.Getenv("CGR_IGNORE_DIRS"), ",") {
		if trimmed := strings.TrimSpace(part); trimmed != "" {
			ignored[trimmed] = true
		}
	}
	return ignored
}
