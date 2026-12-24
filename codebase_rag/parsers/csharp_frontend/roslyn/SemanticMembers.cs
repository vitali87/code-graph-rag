using System.Text.Json.Serialization;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.FindSymbols;

namespace CsharpFrontend;

public static partial class Frontend
{
    // A generated method has no editable span. Join on the declaring partial
    // type plus the compiler's overload signature, never a generator hint path.
    private record MemberLoc(
        [property: JsonPropertyName("decl")] DeclLoc Decl,
        [property: JsonPropertyName("signature")] string? Signature = null);

    private record MemberPair(
        [property: JsonPropertyName("source")] MemberLoc Source,
        [property: JsonPropertyName("target")] MemberLoc Target);

    private record GeneratedFact(
        [property: JsonPropertyName("member")] MemberLoc Member,
        [property: JsonPropertyName("name")] string Name,
        [property: JsonPropertyName("modifiers")] string[] Modifiers,
        [property: JsonPropertyName("decorators")] string[] Decorators,
        [property: JsonPropertyName("sites")] HashSet<ExternalFact> Sites);

    private sealed partial class FactCollector
    {
        private readonly HashSet<SyntaxTree> _generatedTrees;
        private readonly Dictionary<MemberLoc, GeneratedFact> _generatedMethods = new();
        private readonly HashSet<MemberPair> _overrides = new();
        private readonly HashSet<MemberPair> _implements = new();
        private readonly HashSet<ISymbol> _searched = new(SymbolEqualityComparer.Default);

        private DeclLoc? Owner(INamedTypeSymbol type) =>
            type.DeclaringSyntaxReferences.Select(FirstPartyDecl).OfType<DeclLoc>()
                .OrderBy(d => d.File, StringComparer.Ordinal).ThenBy(d => d.Line).ThenBy(d => d.Col)
                .FirstOrDefault();

        private static readonly SymbolDisplayFormat SignatureFormat = new(
            typeQualificationStyle: SymbolDisplayTypeQualificationStyle.NameAndContainingTypesAndNamespaces,
            genericsOptions: SymbolDisplayGenericsOptions.IncludeTypeParameters,
            memberOptions: SymbolDisplayMemberOptions.IncludeParameters | SymbolDisplayMemberOptions.IncludeExplicitInterface,
            parameterOptions: SymbolDisplayParameterOptions.IncludeType | SymbolDisplayParameterOptions.IncludeParamsRefOut,
            miscellaneousOptions: SymbolDisplayMiscellaneousOptions.UseSpecialTypes);

        private GeneratedFact? GeneratedMethod(IMethodSymbol method)
        {
            if (_generatedTrees.Count == 0
                || !method.DeclaringSyntaxReferences.Any(r => _generatedTrees.Contains(r.SyntaxTree))
                || Owner(method.ContainingType) is not { } owner)
            {
                return null;
            }
            var signature = method.ToDisplayString(SignatureFormat);
            if (method.Parameters.IsEmpty && signature.EndsWith("()", StringComparison.Ordinal))
            {
                signature = signature[..^2];
            }
            var key = new MemberLoc(owner, signature);
            if (!_generatedMethods.TryGetValue(key, out var fact))
            {
                var syntax = method.DeclaringSyntaxReferences.Select(r => r.GetSyntax())
                    .OfType<MethodDeclarationSyntax>().FirstOrDefault();
                if (syntax is null)
                {
                    return null;
                }
                fact = new GeneratedFact(key, method.Name,
                    syntax.Modifiers.Select(token => token.ValueText).ToArray(),
                    syntax.AttributeLists.SelectMany(list => list.Attributes).Select(a => a.Name.ToString()).ToArray(),
                    new());
                _generatedMethods.Add(key, fact);
            }
            return fact;
        }

        public void CollectGenerated(SemanticModel model)
        {
            foreach (var syntax in model.SyntaxTree.GetRoot().DescendantNodes().OfType<MethodDeclarationSyntax>())
            {
                if (model.GetDeclaredSymbol(syntax) is { } symbol)
                {
                    var method = DeclaredMethod(symbol);
                    if (FirstPartyDecl(method) is null)
                    {
                        GeneratedMethod(method);
                    }
                }
            }
        }

        private MemberLoc? Locate(IMethodSymbol symbol)
        {
            var method = DeclaredMethod(symbol);
            return FirstPartyDecl(method) is { } loc ? new MemberLoc(loc) : GeneratedMethod(method)?.Member;
        }

        // Restrict solution searches to source contracts this compilation
        // actually implements or overrides. A slow project falls back to the
        // ordinary hierarchy walk without losing its call or flow facts.
        public async Task CollectDispatchAsync(Compilation compilation, Solution solution)
        {
            using var budget = new CancellationTokenSource(TimeSpan.FromSeconds(15));
            var token = budget.Token;
            var searched = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
            var overrides = new HashSet<MemberPair>();
            var implements = new HashSet<MemberPair>();
            var types = new List<INamedTypeSymbol>();
            CollectNamedTypes(compilation.Assembly.GlobalNamespace, types);
            try
            {
                foreach (var type in types)
                {
                    token.ThrowIfCancellationRequested();
                    if (type.TypeKind == TypeKind.Interface || Owner(type) is null)
                    {
                        continue;
                    }
                    foreach (var contract in type.AllInterfaces.Select(i => i.OriginalDefinition))
                    {
                        if (_searched.Contains(contract) || !searched.Add(contract) || Owner(contract) is not { } declaration)
                        {
                            continue;
                        }
                        var implementations = await SymbolFinder.FindImplementationsAsync(
                            contract, solution, cancellationToken: token);
                        foreach (var impl in implementations)
                        {
                            token.ThrowIfCancellationRequested();
                            if (Owner(impl) is not { } owner)
                            {
                                continue;
                            }
                            implements.Add(new(new(owner), new(declaration)));
                            // Use the constructed interface for substitution
                            // (IStore<T> -> IStore<string>) and inherited slots.
                            foreach (var slot in impl.AllInterfaces.Where(i =>
                                SymbolEqualityComparer.Default.Equals(i.OriginalDefinition, contract)))
                            {
                                foreach (var member in slot.GetMembers().OfType<IMethodSymbol>())
                                {
                                    if (member.MethodKind == MethodKind.Ordinary
                                        && impl.FindImplementationForInterfaceMember(member) is IMethodSymbol body
                                        && Locate(body) is { } source && Locate(member) is { } target && source != target)
                                    {
                                        overrides.Add(new(source, target));
                                    }
                                }
                            }
                        }
                    }
                    foreach (var method in type.GetMembers().OfType<IMethodSymbol>())
                    {
                        if (method.OverriddenMethod?.OriginalDefinition is not { } parent
                            || _searched.Contains(parent) || !searched.Add(parent) || Locate(parent) is null)
                        {
                            continue;
                        }
                        var derived = await SymbolFinder.FindOverridesAsync(parent, solution, cancellationToken: token);
                        foreach (var child in derived.OfType<IMethodSymbol>())
                        {
                            if (child.OverriddenMethod is { } direct
                                && Locate(child) is { } source && Locate(direct) is { } target && source != target)
                            {
                                overrides.Add(new(source, target));
                            }
                        }
                    }
                }
                token.ThrowIfCancellationRequested();
                _searched.UnionWith(searched);
                _implements.UnionWith(implements);
                _overrides.UnionWith(overrides);
            }
            catch (OperationCanceledException) when (token.IsCancellationRequested)
            {
                Console.Error.WriteLine($"[dispatch] {compilation.AssemblyName}: time budget exceeded");
            }
            catch (Exception ex) when (ex is ArgumentException or InvalidOperationException or NotSupportedException)
            {
                Console.Error.WriteLine($"[dispatch] {compilation.AssemblyName}: {ex.Message}");
            }
        }
    }
}
