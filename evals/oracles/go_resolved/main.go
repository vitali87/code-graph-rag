// Resolve module-local edges with go/types. SSA is used only for the
// independently measured ENV-to-stdout flow subset.
package main

import (
	"encoding/json"
	"fmt"
	"go/ast"
	"go/constant"
	"go/token"
	"go/types"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"golang.org/x/tools/go/packages"
	"golang.org/x/tools/go/ssa"
	"golang.org/x/tools/go/ssa/ssautil"
	"golang.org/x/tools/go/types/typeutil"
)

type report struct {
	Files        []string    `json:"files"`
	Declarations [][]any     `json:"declarations"`
	Imports      [][]any     `json:"imports"`
	Edges        [][3]string `json:"edges"`
	Flows        [][2]string `json:"flows"`
	Scopes       []string    `json:"flow_scopes"`
	ids          map[types.Object]string
	named        []*types.Named
}

func (r *report) declare(pkg *packages.Package, file string, node ast.Node, name *ast.Ident) {
	obj := pkg.TypesInfo.Defs[name]
	var qualified string
	switch sym := obj.(type) {
	case *types.Func:
		qualified = sym.FullName()
	case *types.TypeName:
		t, ok := sym.Type().(*types.Named)
		if !ok || sym.IsAlias() {
			return
		}
		qualified = pkg.PkgPath + "." + sym.Name()
		if t.TypeParams().Len() == 0 {
			r.named = append(r.named, t)
		}
	default:
		return
	}
	pos := pkg.Fset.PositionFor(node.Pos(), false)
	r.ids[obj] = fmt.Sprintf("%s:%d:%d", file, pos.Line, pos.Column-1)
	r.Declarations = append(r.Declarations, []any{file, pos.Line, pos.Column - 1, name.Name, qualified})
}

func (r *report) link(kind string, a, b types.Object) {
	if r.ids[a] != "" && r.ids[b] != "" {
		r.Edges = append(r.Edges, [3]string{kind, r.ids[a], r.ids[b]})
	}
}

func (r *report) interfaces() {
	for _, t := range r.named {
		it, ok := t.Underlying().(*types.Interface)
		if !ok || !it.IsMethodSet() || it.NumMethods() == 0 {
			continue
		}
		for _, concrete := range r.named {
			if types.IsInterface(concrete) {
				continue
			}
			if !types.Implements(concrete, it) && !types.Implements(types.NewPointer(concrete), it) {
				continue
			}
			r.link("IMPLEMENTS", concrete.Obj(), t.Obj())
			for i := 0; i < it.NumMethods(); i++ {
				want := it.Method(i)
				got, _, _ := types.LookupFieldOrMethod(concrete, true, want.Pkg(), want.Name())
				if method, ok := got.(*types.Func); ok {
					r.link("OVERRIDES", method.Origin(), want.Origin())
				}
			}
		}
	}
}

func staticName(call *ssa.Call) string {
	if callee := call.Common().StaticCallee(); callee != nil {
		if fn, ok := callee.Object().(*types.Func); ok {
			return fn.FullName()
		}
	}
	return ""
}

// Follow the SSA values that reach the sink, never just a matching source
// elsewhere in the function. Unknown transformations leave the scope ungraded.
func origins(v ssa.Value, keys map[string]bool) bool {
	switch x := v.(type) {
	case *ssa.Const:
		return true
	case *ssa.MakeInterface:
		return origins(x.X, keys)
	case *ssa.ChangeType:
		return origins(x.X, keys)
	case *ssa.BinOp:
		return x.Op == token.ADD && origins(x.X, keys) && origins(x.Y, keys)
	case *ssa.Call:
		if staticName(x) != "os.Getenv" || len(x.Call.Args) != 1 {
			return false
		}
		arg, ok := x.Call.Args[0].(*ssa.Const)
		if !ok {
			return false
		}
		keys[constant.StringVal(arg.Value)] = true
		return true
	}
	return false
}

// The fmt functions receive a slice. The compiler lowers an ordinary
// variadic call to stores into a fresh array followed by a slice of it, and a
// call without variadic arguments to a nil slice.
func printed(value ssa.Value, keys map[string]bool) bool {
	if none, ok := value.(*ssa.Const); ok {
		return none.IsNil()
	}
	arg, ok := value.(*ssa.Slice)
	if !ok || arg.Low != nil || arg.High != nil || arg.Max != nil {
		return false
	}
	alloc, ok := arg.X.(*ssa.Alloc)
	if !ok || alloc.Referrers() == nil || arg.Referrers() == nil || len(*arg.Referrers()) != 1 {
		return false
	}
	for _, use := range *alloc.Referrers() {
		if use == arg {
			continue
		}
		dest, ok := use.(*ssa.IndexAddr)
		if !ok || dest.Referrers() == nil || len(*dest.Referrers()) != 1 {
			return false
		}
		store, ok := (*dest.Referrers())[0].(*ssa.Store)
		if !ok || store.Addr != dest || !origins(store.Val, keys) {
			return false
		}
	}
	return true
}

func (r *report) flows(fn *ssa.Function, scope string) {
	if fn == nil || len(fn.Blocks) != 1 {
		return
	}
	keys := map[string]bool{}
	sink := false
	for _, instr := range fn.Blocks[0].Instrs {
		started, ok := instr.(ssa.CallInstruction)
		if !ok {
			continue
		}
		// `go` and `defer` run their call too, and any call this reader does
		// not know may write to stdout: both leave the scope ungraded.
		call, ok := started.(*ssa.Call)
		if !ok {
			return
		}
		args := call.Call.Args
		switch staticName(call) {
		case "os.Getenv":
		case "fmt.Print", "fmt.Println":
			if len(args) != 1 || !printed(args[0], keys) {
				return
			}
			sink = true
		case "fmt.Printf":
			if len(args) != 2 || !origins(args[0], keys) || !printed(args[1], keys) {
				return
			}
			sink = true
		default:
			return
		}
	}
	if sink {
		r.Scopes = append(r.Scopes, scope)
		for key := range keys {
			r.Flows = append(r.Flows, [2]string{scope, key})
		}
	}
}

func run(root, manifest string) error {
	data, err := os.ReadFile(manifest)
	if err != nil {
		return err
	}
	selected := map[string]bool{}
	for _, name := range strings.Split(string(data), "\n") {
		selected[name] = true
	}
	cfg := &packages.Config{Dir: root, Mode: packages.LoadSyntax | packages.NeedModule,
		Env: append(os.Environ(), "GOWORK=off", "GOFLAGS=-mod=readonly", "GOPACKAGESDRIVER=off", "CGO_ENABLED=0", "GOTOOLCHAIN=local", "GOPROXY=off")}
	pkgs, err := packages.Load(cfg, "./...")
	if err != nil {
		return err
	}
	local := map[string]string{}
	units := map[*ast.File]*packages.Package{}
	names := map[*ast.File]string{}
	r := report{Files: []string{}, Declarations: [][]any{}, Imports: [][]any{}, Edges: [][3]string{}, Flows: [][2]string{}, Scopes: []string{}, ids: map[types.Object]string{}}
	var active []*packages.Package
	for _, pkg := range pkgs {
		for _, file := range pkg.Syntax {
			relative, err := filepath.Rel(root, pkg.Fset.PositionFor(file.Pos(), false).Filename)
			if err != nil {
				return err
			}
			rel := filepath.ToSlash(relative)
			if !selected[rel] {
				continue
			}
			if pkg.IllTyped || len(pkg.Errors) > 0 {
				return fmt.Errorf("cannot type-check %s: %v", pkg.PkgPath, pkg.Errors)
			}
			if _, seen := local[pkg.PkgPath]; !seen {
				active = append(active, pkg)
			}
			local[pkg.PkgPath] = path.Dir(rel)
			names[file], units[file] = rel, pkg
			r.Files = append(r.Files, rel)
			for _, decl := range file.Decls {
				switch node := decl.(type) {
				case *ast.FuncDecl:
					r.declare(pkg, rel, node, node.Name)
				case *ast.GenDecl:
					for _, spec := range node.Specs {
						if t, ok := spec.(*ast.TypeSpec); ok {
							r.declare(pkg, rel, t, t.Name)
							if it, ok := t.Type.(*ast.InterfaceType); ok {
								for _, m := range it.Methods.List {
									for _, name := range m.Names {
										r.declare(pkg, rel, m, name)
									}
								}
							}
						}
					}
				}
			}
		}
	}
	if len(active) == 0 {
		return fmt.Errorf("no buildable Go packages")
	}
	r.interfaces()
	program, _ := ssautil.Packages(active, ssa.BuildSerially)
	program.Build()
	for file, pkg := range units {
		for _, spec := range file.Imports {
			dep, err := strconv.Unquote(spec.Path.Value)
			if err != nil {
				return err
			}
			if dir, ok := local[dep]; ok {
				r.Imports = append(r.Imports, []any{names[file], dir, false})
			} else if p := pkg.Imports[dep]; p == nil || p.Module == nil || !p.Module.Main {
				r.Imports = append(r.Imports, []any{names[file], dep, true})
			}
		}
		for _, decl := range file.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Body == nil {
				continue
			}
			caller, ok := pkg.TypesInfo.Defs[fn.Name].(*types.Func)
			if !ok {
				continue
			}
			ast.Inspect(fn.Body, func(node ast.Node) bool {
				// A function literal has no node of its own in the graph,
				// which gives what it calls to the declaration around it.
				if call, ok := node.(*ast.CallExpr); ok {
					if target, ok := typeutil.Callee(pkg.TypesInfo, call).(*types.Func); ok {
						r.link("CALLS", caller, target.Origin())
					}
				}
				return true
			})
			r.flows(program.FuncValue(caller), r.ids[caller])
		}
	}
	slices.Sort(r.Files)
	return json.NewEncoder(os.Stdout).Encode(r)
}

func main() {
	if err := run(os.Args[1], os.Args[2]); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
