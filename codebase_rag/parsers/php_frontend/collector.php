<?php
declare(strict_types=1);

namespace Cgr\PhpStan;

use PhpParser\Node;
use PhpParser\Node\Expr;
use PHPStan\Analyser\Scope;
use PHPStan\Collectors\Collector;
use PHPStan\Node\CollectedDataNode;
use PHPStan\Rules\Rule;

/** @implements Collector<Expr\CallLike, array{int, string, string}> */
final class Receivers implements Collector
{
    public function getNodeType(): string
    {
        return Expr\CallLike::class;
    }

    public function processNode(Node $node, Scope $scope): ?array
    {
        if (!($node instanceof Expr\MethodCall || $node instanceof Expr\NullsafeMethodCall)
            || !$node->name instanceof Node\Identifier) {
            return null;
        }
        $type = $scope->getType($node->var);
        $owners = $type->getObjectClassNames();
        $name = (string)$node->name;
        if (count($owners) !== 1 || !$type->hasMethod($name)->yes()) {
            return null;
        }
        $owner = $owners[0];
        if ($type->getObjectClassReflections()[0]->isAnonymous()) {
            // PHPStan makes up a name for such a class, and no declaration
            // carries it. The class a method comes from can have a real one.
            $class = $type->getMethod($name, $scope)->getDeclaringClass();
            if ($class->isAnonymous()) {
                return null;
            }
            $owner = $class->getName();
        }
        return [$node->name->getStartFilePos(), $name, $owner];
    }
}

/** @implements Rule<CollectedDataNode> */
final class Export implements Rule
{
    public function getNodeType(): string
    {
        return CollectedDataNode::class;
    }

    public function processNode(Node $node, Scope $scope): array
    {
        $rows = [];
        foreach ($node->get(Receivers::class) as $file => $calls) {
            $source = file_get_contents($file);
            $starts = [0];
            $offset = 0;
            while (($end = strpos($source, "\n", $offset)) !== false) {
                $starts[] = $offset = $end + 1;
            }
            sort($calls);
            $line = 0;
            foreach ($calls as [$pos, $name, $owner]) {
                while (isset($starts[$line + 1]) && $starts[$line + 1] <= $pos) {
                    ++$line;
                }
                $rows[] = [$file, $line + 1, $pos - $starts[$line], $name, $owner];
            }
        }
        file_put_contents(getenv('CGR_PHPSTAN_OUTPUT'), json_encode($rows, JSON_THROW_ON_ERROR));
        return [];
    }
}
