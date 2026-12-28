<?php
declare(strict_types=1);

// Only the operator's installation is loaded. Source files are parsed as data.
use PhpParser\Node;
use PhpParser\Node\Expr;
use PhpParser\Node\Stmt;
use PhpParser\NodeVisitor\NameResolver;
use PhpParser\NodeVisitorAbstract;
use PhpParser\NodeTraverser;
use PhpParser\ParserFactory;

require_once $argv[1] . '/autoload.php';

final class Names extends NodeVisitorAbstract
{
    public array $declarations = [];
    public array $sites = [];
    private array $classes = [];
    private array $starts = [0];

    public function __construct(string $text)
    {
        $offset = 0;
        while (($pos = strpos($text, "\n", $offset)) !== false) {
            $this->starts[] = $offset = $pos + 1;
        }
    }

    // Tree-sitter's columns are UTF-8 bytes, including after non-ASCII text.
    private function point(Node $node): array
    {
        $line = $node->getStartLine();
        return [$line, $node->getStartFilePos() - $this->starts[$line - 1]];
    }

    private function named(Node\Name $name, string $kind, array $paths): void
    {
        // A qualified name joins at its last component as written, even
        // when an alias differs in length from the resolved name.
        $last = $name->getAttribute('originalName', $name)->getLast();
        $line = $name->getEndLine();
        $column = $name->getEndFilePos() + 1 - strlen($last) - $this->starts[$line - 1];
        $this->sites[] = [$line, $column, $kind, $last, $paths];
    }

    private function declaration(string $kind, string $path, Node\Identifier $name): void
    {
        $this->declarations[] = [$kind, $path, ...$this->point($name)];
    }

    private function bases(array $names): void
    {
        foreach ($names as $name) {
            if ($name->isFullyQualified()) {
                $this->named($name, 'base', [(string)$name]);
            }
        }
    }

    private function enterClass(Stmt\ClassLike $node): void
    {
        $owner = (string)($node->namespacedName ?? '');
        $this->classes[] = $owner;
        if ($owner !== '') {
            $this->declaration('class', $owner, $node->name);
        }
        // An interface extends a list, a class at most one other.
        $extended = $node->extends ?? [];
        $this->bases(is_array($extended) ? $extended : [$extended]);
        $this->bases($node->implements ?? []);
    }

    private function call(Node\Name $name): void
    {
        $paths = [(string)$name];
        // NameResolver deliberately leaves a bare call unresolved when
        // PHP can consult the global namespace at runtime.
        if (!$name->isFullyQualified() && ($local = $name->getAttribute('namespacedName'))) {
            array_unshift($paths, (string)$local);
        }
        $this->named($name, 'function', $paths);
    }

    private function classUse(Expr\StaticCall|Expr\New_|Expr\Instanceof_ $node): void
    {
        $class = $node->class;
        if (!$class instanceof Node\Name || !$class->isFullyQualified()) {
            return;
        }
        if (!$node instanceof Expr\StaticCall) {
            $this->named($class, $node instanceof Expr\New_ ? 'new' : 'instanceof', [(string)$class]);
        } elseif ($node->name instanceof Node\Identifier) {
            $this->sites[] = [...$this->point($node->name), 'method', (string)$node->name, [(string)$class]];
        }
    }

    public function enterNode(Node $node)
    {
        if ($node instanceof Stmt\ClassLike) {
            $this->enterClass($node);
        } elseif ($node instanceof Stmt\TraitUse) {
            $this->bases($node->traits);
        } elseif ($node instanceof Stmt\Function_) {
            $this->declaration('function', (string)$node->namespacedName, $node->name);
        } elseif ($node instanceof Stmt\ClassMethod && ($owner = end($this->classes))) {
            $this->declaration('method', $owner . '::' . $node->name, $node->name);
        } elseif ($node instanceof Expr\FuncCall && $node->name instanceof Node\Name) {
            $this->call($node->name);
        } elseif ($node instanceof Expr\StaticCall || $node instanceof Expr\New_
            || $node instanceof Expr\Instanceof_) {
            $this->classUse($node);
        }
        return null;
    }

    public function leaveNode(Node $node)
    {
        if ($node instanceof Stmt\ClassLike) {
            array_pop($this->classes);
        }
        return null;
    }
}

$parser = (new ParserFactory())->createForNewestSupportedVersion();
foreach (json_decode(stream_get_contents(STDIN), true, flags: JSON_THROW_ON_ERROR) as $key => $file) {
    $text = @file_get_contents($file);
    if ($text === false) {
        continue;
    }
    try {
        $names = new Names($text);
        $resolver = new NameResolver(null, ['preserveOriginalNames' => true]);
        (new NodeTraverser($resolver, $names))->traverse($parser->parse($text) ?? []);
        echo json_encode([$key, $names->declarations, $names->sites], JSON_THROW_ON_ERROR), "\n";
    } catch (PhpParser\Error | JsonException $error) {
        // Keep valid files. Python treats an incomplete declaration set as
        // insufficient evidence that an unresolved name is external.
    }
}
