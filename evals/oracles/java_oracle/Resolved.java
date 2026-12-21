// Standalone JDK source launcher. No project build or annotation processors.
import com.sun.source.tree.*;
import com.sun.source.util.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import javax.lang.model.element.*;
import javax.lang.model.util.*;
import javax.tools.*;

public class Resolved extends TreePathScanner<Void, ExecutableElement> {
    private final Path root;
    private final Trees trees;
    private final Types types;
    private final Elements elements;
    private final Map<Element, String> ids = new HashMap<>();
    private final Map<Element, String> owners = new HashMap<>();
    private final Map<CompilationUnitTree, String> text = new HashMap<>();
    private final List<String> files = new ArrayList<>();
    private final List<String> declarations = new ArrayList<>();
    private final Set<String> imports = new TreeSet<>();
    private final Set<String> edges = new TreeSet<>();
    private boolean linking;

    Resolved(Path root, JavacTask task) {
        this.root = root;
        trees = Trees.instance(task);
        types = task.getTypes();
        elements = task.getElements();
    }

    static String quote(String value) {
        var out = new StringBuilder("\"");
        for (char c : value.toCharArray()) {
            if (c == '"' || c == '\\') out.append('\\');
            if (c < 32) out.append(String.format("\\u%04x", (int)c));
            else out.append(c);
        }
        return out.append('"').toString();
    }

    static String array(Collection<String> values) {
        return "[" + String.join(",", values) + "]";
    }

    String path(CompilationUnitTree unit) {
        return root.relativize(Path.of(unit.getSourceFile().toUri()))
            .toString().replace(File.separatorChar, '/');
    }

    void record(Element e, Tree node, String qn) {
        var unit = getCurrentPath().getCompilationUnit();
        long start = trees.getSourcePositions().getStartPosition(unit, node);
        if (start < 0 || trees.getSourcePositions().getEndPosition(unit, node) < 0) return;
        String file = path(unit);
        String src = text.get(unit);
        long line = unit.getLineMap().getLineNumber(start);
        int col = src.substring(src.lastIndexOf('\n', (int)start - 1) + 1, (int)start)
            .getBytes(StandardCharsets.UTF_8).length;
        ids.put(e, file + ":" + line + ":" + col);
        owners.put(e, file);
        declarations.add(array(List.of(quote(file), Long.toString(line),
            Integer.toString(col), quote(e.getSimpleName().toString()), quote(qn))));
    }

    void link(String kind, Element source, Element target) {
        if (ids.containsKey(source) && ids.containsKey(target)) {
            edges.add(array(List.of(quote(kind), quote(ids.get(source)), quote(ids.get(target)))));
        }
    }

    @Override public Void visitClass(ClassTree node, ExecutableElement scope) {
        if (trees.getElement(getCurrentPath()) instanceof TypeElement type
            && !type.getQualifiedName().isEmpty()) {
            if (!linking) record(type, node, type.getQualifiedName().toString());
            else for (var parent : types.directSupertypes(type.asType())) {
                Element base = types.asElement(parent);
                if (base != null) link(base.getKind().isInterface() && !type.getKind().isInterface()
                    ? "IMPLEMENTS" : "INHERITS", type, base);
            }
        }
        return super.visitClass(node, null);
    }

    @Override public Void visitMethod(MethodTree node, ExecutableElement scope) {
        if (!(trees.getElement(getCurrentPath()) instanceof ExecutableElement method)
            || method.getKind() != ElementKind.METHOD
            || !(method.getEnclosingElement() instanceof TypeElement owner)
            || !ids.containsKey(owner)) return null;
        if (!linking) record(method, node, owner.getQualifiedName() + "." + method);
        else for (var parent : types.directSupertypes(owner.asType())) {
            if (!(types.asElement(parent) instanceof TypeElement base) || !ids.containsKey(base)) continue;
            for (var other : ElementFilter.methodsIn(elements.getAllMembers(base))) {
                if (ids.containsKey(other) && elements.overrides(method, other, owner)) {
                    link("OVERRIDES", method, other);
                }
            }
        }
        return super.visitMethod(node, method);
    }

    @Override public Void visitMethodInvocation(MethodInvocationTree node, ExecutableElement scope) {
        if (linking) link("CALLS", scope, trees.getElement(getCurrentPath()));
        return super.visitMethodInvocation(node, scope);
    }

    @Override public Void visitImport(ImportTree node, ExecutableElement scope) {
        if (!linking) return null;
        var unit = getCurrentPath().getCompilationUnit();
        Tree selected = node.getQualifiedIdentifier();
        if (selected instanceof MemberSelectTree member &&
            (node.isStatic() || member.getIdentifier().contentEquals("*"))) {
            selected = member.getExpression();
        }
        Element target = trees.getElement(TreePath.getPath(unit, selected));
        if (target == null) return null;
        var targets = new TreeSet<String>();
        if (target instanceof PackageElement pkg) {
            for (var type : ElementFilter.typesIn(pkg.getEnclosedElements())) {
                if (owners.containsKey(type)) targets.add(owners.get(type));
            }
        } else if (owners.containsKey(target)) targets.add(owners.get(target));
        boolean external = targets.isEmpty();
        if (external) targets.add(elements.getPackageOf(target).getQualifiedName().toString());
        for (String name : targets) {
            imports.add(array(List.of(quote(path(unit)), quote(name), Boolean.toString(external))));
        }
        return null;
    }

    public static void main(String[] args) throws Exception {
        Path root = Path.of(args[0]);
        var paths = Files.readAllLines(Path.of(args[1])).stream().map(root::resolve).toList();
        var compiler = ToolProvider.getSystemJavaCompiler();
        var diagnostics = new DiagnosticCollector<JavaFileObject>();
        try (var manager = compiler.getStandardFileManager(diagnostics, null, StandardCharsets.UTF_8)) {
            manager.setLocationFromPaths(StandardLocation.CLASS_PATH, List.of());
            manager.setLocationFromPaths(StandardLocation.SOURCE_PATH, List.of());
            var task = (JavacTask)compiler.getTask(null, manager, diagnostics,
                List.of("-proc:none", "-implicit:none"), null, manager.getJavaFileObjectsFromPaths(paths));
            var units = new ArrayList<CompilationUnitTree>();
            task.parse().forEach(units::add);
            task.analyze();
            for (var d : diagnostics.getDiagnostics()) {
                if (d.getKind() == Diagnostic.Kind.ERROR) throw new IllegalArgumentException(d.toString());
            }
            var scan = new Resolved(root, task);
            for (var unit : units) {
                scan.files.add(quote(scan.path(unit)));
                scan.text.put(unit, unit.getSourceFile().getCharContent(false).toString());
                scan.scan(unit, null);
            }
            scan.linking = true;
            for (var unit : units) scan.scan(unit, null);
            String result = "{\"files\":" + array(scan.files) + ",\"declarations\":"
                + array(scan.declarations) + ",\"imports\":" + array(scan.imports)
                + ",\"edges\":" + array(scan.edges) + "}";
            System.out.write(result.getBytes(StandardCharsets.UTF_8));
        }
    }
}
