import 'dart:convert';
import 'dart:io';

import 'package:analyzer/dart/analysis/analysis_context_collection.dart';
import 'package:analyzer/dart/analysis/results.dart';
import 'package:analyzer/dart/ast/ast.dart';
import 'package:analyzer/dart/ast/token.dart';
import 'package:analyzer/dart/ast/visitor.dart';
import 'package:analyzer/dart/element/element.dart';
import 'package:analyzer/error/error.dart';
import 'package:analyzer/file_system/overlay_file_system.dart';
import 'package:analyzer/file_system/physical_file_system.dart';

// Offsets identify elements within one run. Only lines and UTF-8 byte
// columns cross into the graph's location indexes.
typedef _Annotation = ({String name, List<int> site});
typedef _Declaration = ({
  String id,
  String name,
  String kind,
  List<int> site,
  int end,
  String? owner,
  List<_Annotation> annotations,
  Set<String> related,
});
typedef _Call = ({String name, List<int> site, String target});
typedef _Base = ({
  String owner,
  String kind,
  String name,
  List<int> site,
  String target,
});

class _Collector extends GeneralizingAstVisitor<void> {
  final ResolvedUnitResult unit;
  final Map<String, String> files;
  final String root;
  final declarations = <_Declaration>[];
  final calls = <_Call>[];
  final bases = <_Base>[];
  final types = <({List<int> site, String target})>[];

  _Collector(this.unit, this.files, this.root);

  List<int> _site(int offset) {
    final where = unit.lineInfo.getLocation(offset);
    final start = offset - where.columnNumber + 1;
    return [
      where.lineNumber,
      utf8.encode(unit.content.substring(start, offset)).length,
    ];
  }

  // null leaves syntax resolution available. An empty target is positive
  // evidence for the SDK or a dependency outside the checkout.
  String? _target(Element? element) {
    if (element == null) return null;
    if (element is ConstructorElement && element.isOriginImplicitDefault) {
      element = element.enclosingElement;
    }
    final library = element.library;
    if (library == null || library.isOriginNotExistingFile) return null;
    if (library.isInSdk) return '';
    final fragment = element.baseElement.firstFragment;
    final path = fragment.libraryFragment?.source.fullName;
    if (path == null) return null;
    final file = files[path];
    if (file == null) return path.startsWith(root) ? null : '';
    return '$file@${fragment.offset}';
  }

  void _declare(Declaration node) {
    final element = node.declaredFragment?.element;
    final kind = switch (element) {
      EnumElement() => 'Enum',
      InstanceElement() => 'Class',
      TopLevelFunctionElement() || LocalFunctionElement() => 'Function',
      ConstructorElement() ||
      MethodElement() ||
      PropertyAccessorElement() => 'Method',
      _ => null,
    };
    if (element == null || kind == null) return;
    final id = _target(element);
    if (id == null || id.isEmpty) return;
    final name = element is ConstructorElement
        ? (element.name == 'new'
              ? element.enclosingElement.displayName
              : element.name)
        : element.displayName;
    if (name == null || name.isEmpty) return;
    var token = node.firstTokenAfterCommentAndMetadata;
    if (element is InstanceElement && node.metadata.isNotEmpty) {
      token = node.metadata.first.atSign;
    }
    if (node is MethodDeclaration && node.isStatic) {
      token = token.next ?? token;
    }
    final related = <String>{};
    if (element is ExecutableElement) {
      for (final type in [
        element.returnType,
        ...element.formalParameters.map((p) => p.type),
      ]) {
        final target = _target(type.element);
        if (target != null && target.isNotEmpty) related.add(target);
      }
    }
    declarations.add((
      id: id,
      name: name,
      kind: kind,
      site: _site(token.offset),
      end: unit.lineInfo.getLocation(node.end).lineNumber,
      owner: _target(
        element.enclosingElement is InstanceElement
            ? element.enclosingElement
            : null,
      ),
      annotations: [
        for (final a in node.metadata)
          (name: a.name.name, site: _site(a.offset)),
      ],
      related: related,
    ));
  }

  void _base(NamedType node) {
    final kind = switch (node.parent) {
      ImplementsClause() => 'implements',
      WithClause() => 'with',
      ExtendsClause() || ClassTypeAlias() => 'extends',
      MixinOnClause() => 'on',
      _ => null,
    };
    if (kind == null) return;
    final target = _target(node.element ?? node.type?.element);
    final parent = node.thisOrAncestorOfType<Declaration>();
    final owner = _target(parent?.declaredFragment?.element);
    if (target == null || owner == null || owner.isEmpty) return;
    bases.add((
      owner: owner,
      kind: kind,
      name: node.name.lexeme,
      site: _site(node.offset),
      target: target,
    ));
  }

  void _call(Token token, Element? element, {bool missing = false}) {
    final target = missing ? '' : _target(element);
    if (target == null) return;
    calls.add((site: _site(token.offset), name: token.lexeme, target: target));
  }

  bool _unresolvedPrefix(Expression? expression) {
    if (expression is! SimpleIdentifier) return false;
    final prefix = expression.element;
    if (prefix is! PrefixElement || prefix.imports.isEmpty) return false;
    return prefix.imports.every(
      (i) => i.importedLibrary?.isOriginNotExistingFile ?? true,
    );
  }

  @override
  void visitNode(AstNode node) {
    if (node is Declaration) _declare(node);
    if (node is NamedType) _base(node);
    if (node is MethodInvocation) {
      final method = node.methodName;
      _call(
        method.token,
        method.element,
        missing: method.element == null && _unresolvedPrefix(node.target),
      );
    } else if (node is InstanceCreationExpression) {
      final name = node.constructorName;
      _call(name.name?.token ?? name.type.name, name.element);
    } else if (node is FunctionExpressionInvocation) {
      _call(node.function.endToken, node.element);
    } else if (node is VariableDeclaration) {
      final target = _target(node.declaredFragment?.element.type.element);
      if (target != null && target.isNotEmpty) {
        types.add((site: _site(node.name.offset), target: target));
      }
    }
    super.visitNode(node);
  }

  String encode() => jsonEncode({
    'file': files[unit.path],
    'library': files[unit.libraryElement.firstFragment.source.fullName],
    'declarations': [
      for (final d in declarations)
        {
          'id': d.id,
          'name': d.name,
          'kind': d.kind,
          'site': d.site,
          'end': d.end,
          'owner': d.owner,
          'related': d.related.toList(),
          'annotations': [
            for (final a in d.annotations) {'name': a.name, 'site': a.site},
          ],
        },
    ],
    'bases': [
      for (final b in bases)
        {
          'owner': b.owner,
          'kind': b.kind,
          'name': b.name,
          'site': b.site,
          'target': b.target,
        },
    ],
    'calls': [
      for (final c in calls)
        {'site': c.site, 'name': c.name, 'target': c.target},
    ],
    'types': [
      for (final t in types) {'site': t.site, 'target': t.target},
    ],
  });
}

// A fresh checkout may have pubspecs but no package configuration yet.
// Resolve its own package: imports in memory. Existing pub output wins.
Future<void> main(List<String> args) async {
  final directory = Directory(args.single).absolute;
  final root = directory.path + Platform.pathSeparator;
  final input = jsonDecode(await utf8.decoder.bind(stdin).join());
  if (input case {'files': final List paths, 'packages': final Map packages}) {
    final files = {
      for (final path in paths.whereType<String>())
        File.fromUri(directory.uri.resolveUri(Uri(path: path))).path: path,
    };
    final provider = OverlayResourceProvider(PhysicalResourceProvider.INSTANCE);
    final config = File.fromUri(
      directory.uri.resolve('.dart_tool/package_config.json'),
    );
    if (packages.isNotEmpty && !config.existsSync()) {
      provider.setOverlay(
        config.path,
        modificationStamp: 1,
        content: jsonEncode({
          'configVersion': 2,
          'packages': [
            for (final entry in packages.entries)
              if (entry case MapEntry(
                key: final String name,
                value: final String folder,
              ))
                {
                  'name': name,
                  'rootUri': directory.uri
                      .resolveUri(Uri(path: '$folder/'))
                      .toString(),
                  'packageUri': 'lib/',
                },
          ],
        }),
      );
    }
    final collection = AnalysisContextCollection(
      includedPaths: [directory.path],
      resourceProvider: provider,
      sdkPath: File(Platform.resolvedExecutable).parent.parent.path,
    );
    try {
      for (final path in files.keys) {
        try {
          final session = collection.contextFor(path).currentSession;
          final unit = await session.getResolvedUnit(path);
          if (unit is! ResolvedUnitResult ||
              !unit.exists ||
              unit.diagnostics.any(
                (d) => d.diagnosticCode.type == DiagnosticType.SYNTACTIC_ERROR,
              ))
            continue;
          final collector = _Collector(unit, files, root);
          unit.unit.accept(collector);
          stdout.writeln(collector.encode());
        } catch (error) {
          stderr.writeln('$path: $error');
        }
      }
    } finally {
      await collection.dispose();
    }
  } else {
    throw const FormatException('Expected files and local package roots');
  }
}
