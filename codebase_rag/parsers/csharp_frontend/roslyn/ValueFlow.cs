using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace CsharpFrontend;

// DataFlowsIn includes every read in a query, including predicates and
// ordering keys. Follow only values reaching the result selector. Roslyn
// lowers query expressions to the same calls used by fluent syntax.
internal sealed class ValueFlow
{
    // The compiler carries several range variables through a where/let
    // clause in one anonymous object. Reading one of its properties must
    // recover only that projection, even after another query clause.
    private sealed class Inputs : HashSet<ISymbol>
    {
        public Dictionary<ISymbol, Inputs>? Fields { get; init; }

        public Inputs() : base(SymbolEqualityComparer.Default) { }
    }

    private readonly Dictionary<ISymbol, Inputs> _inputs = new(SymbolEqualityComparer.Default);
    private int _remaining = 4096;
    private bool _supported = true;

    public static List<string>? TryInputs(IOperation? operation)
    {
        if (operation is ITranslatedQueryOperation query)
        {
            operation = query.Operation;
        }
        if (operation is not ISwitchExpressionOperation
            && (operation is not IInvocationOperation invocation || !IsLinq(invocation)))
        {
            return null;
        }
        var flow = new ValueFlow();
        var symbols = flow.Values(operation, 0);
        return flow._supported
            ? symbols.Select(symbol => symbol.Name).Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal).ToList()
            : null;
    }

    private static bool IsLinq(IInvocationOperation call)
    {
        var owner = call.TargetMethod.ContainingType;
        return owner.Name is "Enumerable" or "Queryable" or "ParallelEnumerable"
            && owner.ContainingNamespace.ToDisplayString() == "System.Linq"
            && !owner.Locations.Any(location => location.IsInSource);
    }

    private Inputs Values(IOperation? op, int depth)
    {
        var result = new Inputs();
        if (depth > 64 || --_remaining < 0)
        {
            _supported = false;
            return result;
        }
        switch (op)
        {
            case null:
                break;
            case ILocalReferenceOperation local:
                if (_inputs.TryGetValue(local.Local, out var bound))
                {
                    return bound;
                }
                result.Add(local.Local);
                break;
            case IParameterReferenceOperation parameter:
                if (_inputs.TryGetValue(parameter.Parameter, out var inputs))
                {
                    return inputs;
                }
                result.Add(parameter.Parameter);
                break;
            case ISwitchExpressionOperation choice:
                var subject = Values(choice.Value, depth + 1);
                foreach (var arm in choice.Arms)
                {
                    // Pattern variables carry the subject. A test or guard
                    // on it does not, by itself, return the subject.
                    foreach (var local in arm.Locals)
                    {
                        _inputs[local] = subject;
                    }
                    result.UnionWith(Values(arm.Value, depth + 1));
                    foreach (var local in arm.Locals)
                    {
                        _inputs.Remove(local);
                    }
                }
                break;
            case IConversionOperation conversion:
                return Values(conversion.Operand, depth + 1);
            case IAnonymousObjectCreationOperation creation:
                var fields = new Dictionary<ISymbol, Inputs>(SymbolEqualityComparer.Default);
                result = new Inputs { Fields = fields };
                foreach (var initializer in creation.Initializers)
                {
                    if (initializer is not ISimpleAssignmentOperation { Target: IPropertyReferenceOperation property } assignment)
                    {
                        _supported = false;
                        break;
                    }
                    var value = Values(assignment.Value, depth + 1);
                    fields[property.Property] = value;
                    result.UnionWith(value);
                }
                break;
            case IPropertyReferenceOperation read when read.Arguments.Length == 0:
                var receiver = Values(read.Instance, depth + 1);
                return receiver.Fields?.TryGetValue(read.Property, out var field) == true ? field : receiver;
            case IConditionalOperation conditional:
                result.UnionWith(Values(conditional.WhenTrue, depth + 1));
                result.UnionWith(Values(conditional.WhenFalse, depth + 1));
                break;
            case IInvocationOperation call when IsLinq(call):
                return Operator(call, depth + 1);
            case IAnonymousFunctionOperation:
            case IInvalidOperation:
                _supported = false;
                break;
            default:
                foreach (var child in op.ChildOperations)
                {
                    result.UnionWith(Values(child, depth + 1));
                }
                break;
        }
        return result;
    }

    private Inputs Operator(IInvocationOperation call, int depth)
    {
        var args = call.Arguments.OrderBy(argument => argument.Parameter?.Ordinal)
            .Select(argument => argument.Value).ToArray();
        if (args.Length == 0)
        {
            _supported = false;
            return new Inputs();
        }
        var source = Values(args[0], depth);
        switch (call.TargetMethod.Name)
        {
            case "Select" when args.Length == 2:
                return Project(args[1], depth, source);
            case "SelectMany" when args.Length is 2 or 3:
                var inner = Project(args[1], depth, source);
                return args.Length == 2 ? inner : Project(args[2], depth, source, inner);
            case "Join" or "GroupJoin" when args.Length >= 5:
                return Project(args[4], depth, source, Values(args[1], depth));
            case "Where" or "OrderBy" or "OrderByDescending" or "ThenBy" or "ThenByDescending"
                or "Skip" or "Take" or "SkipWhile" or "TakeWhile" or "Distinct" or "Reverse"
                or "First" or "Last" or "Single" or "ElementAt" or "AsEnumerable" or "AsQueryable"
                or "ToArray" or "ToList" or "Cast" or "OfType":
                return source;
            case "FirstOrDefault" or "SingleOrDefault" or "LastOrDefault":
                var fallback = call.Arguments.FirstOrDefault(a => a.Parameter?.Name == "defaultValue");
                return fallback is null ? source : Union(source, Values(fallback.Value, depth));
            case "Concat" or "Union" when args.Length >= 2:
                return Union(source, Values(args[1], depth));
            default:
                _supported = false;
                return new Inputs();
        }
    }

    private static Inputs Union(Inputs left, Inputs right)
    {
        var result = new Inputs();
        result.UnionWith(left);
        result.UnionWith(right);
        return result;
    }

    private Inputs Project(IOperation selector, int depth, params Inputs[] sources)
    {
        while (selector is IConversionOperation conversion)
        {
            selector = conversion.Operand;
        }
        if (selector is IDelegateCreationOperation creation)
        {
            selector = creation.Target;
        }
        if (selector is not IAnonymousFunctionOperation lambda
            || lambda.Body.Operations is not [IReturnOperation returned])
        {
            _supported = false;
            return new Inputs();
        }
        for (int i = 0; i < lambda.Symbol.Parameters.Length; ++i)
        {
            // An indexed selector's second parameter is an ordinal.
            _inputs[lambda.Symbol.Parameters[i]] = i < sources.Length ? sources[i] : new Inputs();
        }
        var result = Values(returned.ReturnedValue, depth);
        foreach (var parameter in lambda.Symbol.Parameters)
        {
            _inputs.Remove(parameter);
        }
        return result;
    }
}
