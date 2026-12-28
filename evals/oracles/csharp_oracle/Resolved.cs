using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;

// Compile the sources as written, without the syntax oracle's extra usings.
static class Resolved
{
    public static void Run(string root, string manifest, List<MetadataReference> references)
    {
        var files = File.ReadAllLines(manifest);
        var trees = files.Select(f => CSharpSyntaxTree.ParseText(
            File.ReadAllText(Path.Combine(root, f)), path: f)).ToArray();
        var compilation = CSharpCompilation.Create("Resolved", trees, references,
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        var error = compilation.GetDiagnostics().FirstOrDefault(d => d.Severity == DiagnosticSeverity.Error);
        if (error != null) throw new InvalidOperationException(error.ToString());

        var declarations = new List<JsonArray>();
        var imports = new List<JsonArray>();
        var edges = new List<string[]>();
        var flows = new List<string[]>();
        var flow_scopes = new List<string>();
        var ids = new Dictionary<ISymbol, string>(SymbolEqualityComparer.Default);
        foreach (var tree in trees)
        {
            var model = compilation.GetSemanticModel(tree);
            var source = tree.GetText();
            foreach (var node in tree.GetRoot().DescendantNodes())
            {
                if (node is not (TypeDeclarationSyntax or MethodDeclarationSyntax or LocalFunctionStatementSyntax))
                    continue;
                var symbol = model.GetDeclaredSymbol(node);
                if (symbol == null || ids.ContainsKey(symbol)) continue;
                var line = source.Lines.GetLineFromPosition(node.SpanStart);
                var col = Encoding.UTF8.GetByteCount(source.ToString(
                    Microsoft.CodeAnalysis.Text.TextSpan.FromBounds(line.Start, node.SpanStart)));
                ids.Add(symbol, $"{tree.FilePath}:{line.LineNumber + 1}:{col}");
                declarations.Add(new JsonArray(tree.FilePath, line.LineNumber + 1, col,
                    symbol.Name, symbol.ToDisplayString(SymbolDisplayFormat.CSharpErrorMessageFormat)));
            }
        }
        void Link(string kind, ISymbol? from, ISymbol? to)
        {
            if (from != null && to != null && ids.TryGetValue(from.OriginalDefinition, out var a)
                && ids.TryGetValue(to.OriginalDefinition, out var b)) edges.Add([kind, a, b]);
        }

        // A lambda has no node of its own in the graph, which gives what it
        // calls to the method or local function around it.
        static ISymbol? Caller(ISymbol? scope)
        {
            while (scope is IMethodSymbol { MethodKind: MethodKind.AnonymousFunction }) scope = scope.ContainingSymbol;
            return scope;
        }

        foreach (var tree in trees)
        {
            var model = compilation.GetSemanticModel(tree);
            foreach (var node in tree.GetRoot().DescendantNodes())
            {
                switch (node)
                {
                    case UsingDirectiveSyntax u when u.Name != null:
                        if (model.GetSymbolInfo(u.Name).Symbol is not INamespaceOrTypeSymbol target) break;
                        var paths = target.DeclaringSyntaxReferences.Select(r => r.SyntaxTree.FilePath).Distinct().ToList();
                        if (paths.Count == 0) imports.Add(new JsonArray(tree.FilePath, target.ToDisplayString(), true));
                        foreach (string path in paths) imports.Add(new JsonArray(tree.FilePath, path, false));
                        break;
                    case TypeDeclarationSyntax type:
                        if (model.GetDeclaredSymbol(type) is not INamedTypeSymbol owner) break;
                        Link("INHERITS", owner, owner.BaseType);
                        foreach (var parent in owner.Interfaces)
                            Link(owner.TypeKind == Microsoft.CodeAnalysis.TypeKind.Interface ? "INHERITS" : "IMPLEMENTS", owner, parent);
                        // The slots of an interface that a direct one brings
                        // in are the type's to fill as well.
                        foreach (var contract in owner.AllInterfaces)
                        {
                            foreach (var member in contract.GetMembers().OfType<IMethodSymbol>())
                            {
                                var method = owner.FindImplementationForInterfaceMember(member);
                                if (SymbolEqualityComparer.Default.Equals(method?.ContainingType, owner))
                                    Link("OVERRIDES", method, member);
                            }
                        }
                        break;
                    case MethodDeclarationSyntax method:
                        var declared = model.GetDeclaredSymbol(method);
                        Link("OVERRIDES", declared, declared?.OverriddenMethod);
                        if (declared != null && method.Body != null && ids.TryGetValue(declared, out var scope))
                            GradeFlow(method.Body, model, scope, flows, flow_scopes);
                        break;
                    case InvocationExpressionSyntax call:
                        if (model.GetSymbolInfo(call).Symbol is IMethodSymbol invoked)
                            Link("CALLS", Caller(model.GetEnclosingSymbol(call.SpanStart)), invoked.ReducedFrom ?? invoked);
                        break;
                }
            }
        }
        Console.WriteLine(JsonSerializer.Serialize(new { files, declarations, imports, edges, flows, flow_scopes }));
    }

    // Certify only straight-line, single-assignment bodies. A local's value
    // must flow into this expression according to Roslyn's region analysis.
    static void GradeFlow(BlockSyntax body, SemanticModel model, string scope,
        List<string[]> flows, List<string> covered)
    {
        var sources = new Dictionary<ISymbol, HashSet<string>>(SymbolEqualityComparer.Default);
        bool Read(ExpressionSyntax expr, HashSet<string> keys)
        {
            if (model.GetConstantValue(expr).HasValue) return true;
            if (expr is ParenthesizedExpressionSyntax p) return Read(p.Expression, keys);
            if (expr is BinaryExpressionSyntax b && b.IsKind(SyntaxKind.AddExpression))
                return Read(b.Left, keys) && Read(b.Right, keys);
            if (expr is IdentifierNameSyntax && model.GetSymbolInfo(expr).Symbol is ILocalSymbol local
                && sources.TryGetValue(local, out var origins)
                && model.AnalyzeDataFlow(expr) is { Succeeded: true } analysis
                && analysis.DataFlowsIn.Contains(local, SymbolEqualityComparer.Default))
            {
                keys.UnionWith(origins);
                return true;
            }
            if (expr is InvocationExpressionSyntax call && call.ArgumentList.Arguments.Count == 1
                && model.GetSymbolInfo(call).Symbol is IMethodSymbol method
                && !method.Locations.Any(l => l.IsInSource) && method.ContainingType.ToDisplayString() == "System.Environment"
                && method.Name == "GetEnvironmentVariable"
                && model.GetConstantValue(call.ArgumentList.Arguments[0].Expression).Value is string key)
            {
                keys.Add(key);
                return true;
            }
            return false;
        }

        bool sink = false;
        var printed = new HashSet<string>();
        foreach (var statement in body.Statements)
        {
            if (statement is LocalDeclarationStatementSyntax decl)
            {
                foreach (var v in decl.Declaration.Variables)
                {
                    var keys = new HashSet<string>();
                    if (v.Initializer == null || model.GetDeclaredSymbol(v) is not ILocalSymbol local
                        || !Read(v.Initializer.Value, keys)) return;
                    sources[local] = keys;
                }
            }
            else if (statement is ExpressionStatementSyntax { Expression: InvocationExpressionSyntax call }
                     && call.ArgumentList.Arguments.Count == 1
                     && model.GetSymbolInfo(call).Symbol is IMethodSymbol method
                     && !method.Locations.Any(l => l.IsInSource) && method.ContainingType.ToDisplayString() == "System.Console"
                     && method.Name is "Write" or "WriteLine")
            {
                if (!Read(call.ArgumentList.Arguments[0].Expression, printed)) return;
                sink = true;
            }
            else return;
        }
        if (!sink) return;
        covered.Add(scope);
        foreach (string key in printed) flows.Add([scope, key]);
    }
}
