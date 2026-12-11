from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.conftest import get_node_names, get_qualified_names, run_updater
from codebase_rag.types_defs import NodeType


@pytest.fixture
def java_streams_project(temp_repo: Path) -> Path:
    """Create a Java project for testing streams and functional programming."""
    project_path = temp_repo / "java_streams_test"
    project_path.mkdir()

    (project_path / "src").mkdir()
    (project_path / "src" / "main").mkdir()
    (project_path / "src" / "main" / "java").mkdir()
    (project_path / "src" / "main" / "java" / "com").mkdir()
    (project_path / "src" / "main" / "java" / "com" / "example").mkdir()

    return project_path


def test_stream_operations(
    java_streams_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    """Test Java Stream API operations."""
    test_file = (
        java_streams_project
        / "src"
        / "main"
        / "java"
        / "com"
        / "example"
        / "StreamOperations.java"
    )
    test_file.write_text(
        encoding="utf-8",
        data="""
package com.example;

import java.util.*;
import java.util.stream.*;
import java.util.function.*;
import java.math.BigDecimal;

public class StreamOperations {

    private final List<String> names = Arrays.asList(
        "Alice", "Bob", "Charlie", "David", "Eve", "Frank", "Grace", "Henry"
    );

    private final List<Integer> numbers = Arrays.asList(
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30
    );

    // Basic stream operations
    public void basicStreamOperations() {
        // Filter and collect
        List<String> longNames = names.stream()
            .filter(name -> name.length() > 4)
            .collect(Collectors.toList());

        // Map and collect
        List<String> upperNames = names.stream()
            .map(String::toUpperCase)
            .collect(Collectors.toList());

        // Sorted stream
        List<String> sortedNames = names.stream()
            .sorted()
            .collect(Collectors.toList());

        // Reverse sorted
        List<String> reverseSorted = names.stream()
            .sorted(Comparator.reverseOrder())
            .collect(Collectors.toList());

        // Distinct elements
        List<Integer> distinctNumbers = Stream.of(1, 2, 2, 3, 3, 4, 5, 5)
            .distinct()
            .collect(Collectors.toList());

        // Limit and skip
        List<String> limitedNames = names.stream()
            .skip(2)
            .limit(3)
            .collect(Collectors.toList());
    }

    // Advanced transformations
    public void advancedTransformations() {
        // FlatMap with collections
        List<List<String>> nestedLists = Arrays.asList(
            Arrays.asList("a", "b"),
            Arrays.asList("c", "d", "e"),
            Arrays.asList("f")
        );

        List<String> flattened = nestedLists.stream()
            .flatMap(List::stream)
            .collect(Collectors.toList());

        // FlatMap with optional
        List<Optional<String>> optionals = Arrays.asList(
            Optional.of("hello"),
            Optional.empty(),
            Optional.of("world")
        );

        List<String> presentValues = optionals.stream()
            .flatMap(Optional::stream)
            .collect(Collectors.toList());

        // Complex mapping chains
        List<String> processed = names.stream()
            .filter(name -> name.length() > 3)
            .map(String::toLowerCase)
            .map(name -> name + "_processed")
            .sorted()
            .collect(Collectors.toList());

        // Map to different types
        List<Integer> nameLengths = names.stream()
            .mapToInt(String::length)
            .boxed()
            .collect(Collectors.toList());

        // MapToDouble and statistics
        DoubleSummaryStatistics stats = names.stream()
            .mapToDouble(String::length)
            .summaryStatistics();
    }

    // Reduction operations
    public void reductionOperations() {
        // Simple reductions
        OptionalInt sum = numbers.stream()
            .mapToInt(Integer::intValue)
            .reduce(Integer::sum);

        Optional<Integer> max = numbers.stream()
            .reduce(Integer::max);

        Optional<Integer> min = numbers.stream()
            .reduce(Integer::min);

        // Custom reduction
        Optional<String> concatenated = names.stream()
            .reduce((s1, s2) -> s1 + ", " + s2);

        // Reduction with identity
        String allNames = names.stream()
            .reduce("Names: ", (acc, name) -> acc + name + " ");

        // Complex reduction
        int totalLength = names.stream()
            .map(String::length)
            .reduce(0, Integer::sum);

        // Parallel reduction
        long count = numbers.parallelStream()
            .filter(n -> n % 2 == 0)
            .count();
    }

    // Collectors
    public void collectorsExamples() {
        // Basic collectors
        List<String> toList = names.stream()
            .collect(Collectors.toList());

        Set<String> toSet = names.stream()
            .collect(Collectors.toSet());

        String joined = names.stream()
            .collect(Collectors.joining(", "));

        String joinedWithPrefix = names.stream()
            .collect(Collectors.joining(", ", "Names: [", "]"));

        // Grouping
        Map<Integer, List<String>> byLength = names.stream()
            .collect(Collectors.groupingBy(String::length));

        Map<Boolean, List<String>> partitioned = names.stream()
            .collect(Collectors.partitioningBy(name -> name.length() > 4));

        // Counting
        Map<Integer, Long> lengthCounts = names.stream()
            .collect(Collectors.groupingBy(String::length, Collectors.counting()));

        // Downstream collectors
        Map<Integer, String> lengthToNames = names.stream()
            .collect(Collectors.groupingBy(
                String::length,
                Collectors.mapping(String::toUpperCase, Collectors.joining(", "))
            ));

        // Statistics collectors
        IntSummaryStatistics lengthStats = names.stream()
            .collect(Collectors.summarizingInt(String::length));

        // Custom collector
        String customResult = names.stream()
            .collect(Collector.of(
                StringBuilder::new,
                (sb, name) -> sb.append(name).append("|"),
                StringBuilder::append,
                StringBuilder::toString
            ));
    }

    // Terminal operations
    public void terminalOperations() {
        // Find operations
        Optional<String> first = names.stream()
            .filter(name -> name.startsWith("A"))
            .findFirst();

        Optional<String> any = names.stream()
            .parallel()
            .filter(name -> name.length() > 5)
            .findAny();

        // Match operations
        boolean allLongEnough = names.stream()
            .allMatch(name -> name.length() > 0);

        boolean anyStartsWithA = names.stream()
            .anyMatch(name -> name.startsWith("A"));

        boolean noneEmpty = names.stream()
            .noneMatch(String::isEmpty);

        // forEach operations
        names.stream()
            .filter(name -> name.length() > 4)
            .forEach(System.out::println);

        names.stream()
            .sorted()
            .forEachOrdered(System.out::println);

        // Conversion to arrays
        String[] nameArray = names.stream()
            .toArray(String[]::new);

        Object[] objectArray = names.stream()
            .toArray();
    }

    // Primitive streams
    public void primitiveStreams() {
        // IntStream
        IntStream.range(1, 10)
            .filter(i -> i % 2 == 0)
            .forEach(System.out::println);

        IntStream.rangeClosed(1, 10)
            .map(i -> i * i)
            .sum();

        // LongStream
        LongStream.of(1L, 2L, 3L, 4L, 5L)
            .skip(2)
            .limit(2)
            .forEach(System.out::println);

        // DoubleStream
        DoubleStream.of(1.1, 2.2, 3.3, 4.4)
            .mapToObj(BigDecimal::valueOf)
            .collect(Collectors.toList());

        // Random streams
        new Random().ints(5, 1, 10)
            .forEach(System.out::println);

        new Random().doubles(3)
            .forEach(System.out::println);

        // String to IntStream
        "hello".chars()
            .mapToObj(ch -> (char) ch)
            .forEach(System.out::println);
    }

    // Parallel streams
    public void parallelStreams() {
        // Parallel processing
        long count = numbers.parallelStream()
            .filter(n -> isPrime(n))
            .count();

        // Parallel reduction
        int sum = numbers.parallelStream()
            .reduce(0, Integer::sum);

        // Parallel collect
        List<String> processed = names.parallelStream()
            .map(String::toUpperCase)
            .filter(name -> name.length() > 3)
            .collect(Collectors.toList());

        // Custom parallel processing
        Map<Boolean, List<Integer>> evenOdd = numbers.parallelStream()
            .collect(Collectors.partitioningBy(n -> n % 2 == 0));

        // Sequential after parallel
        List<String> result = names.parallelStream()
            .filter(name -> name.length() > 4)
            .sequential()
            .sorted()
            .collect(Collectors.toList());
    }

    // Stream creation methods
    public void streamCreation() {
        // From collections
        Stream<String> fromList = names.stream();
        Stream<String> fromArray = Arrays.stream(new String[]{"a", "b", "c"});

        // Empty stream
        Stream<String> empty = Stream.empty();

        // Single element
        Stream<String> single = Stream.of("single");

        // Multiple elements
        Stream<String> multiple = Stream.of("a", "b", "c", "d");

        // Generated streams
        Stream<Double> randomStream = Stream.generate(Math::random)
            .limit(5);

        Stream<Integer> iteratedStream = Stream.iterate(0, n -> n + 2)
            .limit(10);

        // Java 9+ iterate with predicate
        Stream<Integer> limitedIterate = Stream.iterate(1, n -> n < 100, n -> n * 2);

        // From file lines
        try {
            Stream<String> lines = java.nio.file.Files.lines(
                java.nio.file.Paths.get("example.txt")
            );
        } catch (Exception e) {
            // Handle file operations
        }

        // Builder pattern
        Stream<String> built = Stream.<String>builder()
            .add("first")
            .add("second")
            .add("third")
            .build();
    }

    // Helper method
    private boolean isPrime(int n) {
        if (n <= 1) return false;
        if (n <= 3) return true;
        if (n % 2 == 0 || n % 3 == 0) return false;

        for (int i = 5; i * i <= n; i += 6) {
            if (n % i == 0 || n % (i + 2) == 0) {
                return false;
            }
        }
        return true;
    }
}
""",
    )

    run_updater(java_streams_project, mock_ingestor, skip_if_missing="java")

    project_name = java_streams_project.name
    created_classes = get_node_names(mock_ingestor, "Class")

    expected_classes = {
        f"{project_name}.src.main.java.com.example.StreamOperations.StreamOperations",
    }

    missing_classes = expected_classes - created_classes
    assert not missing_classes, (
        f"Missing expected classes: {sorted(list(missing_classes))}"
    )


def test_functional_interfaces(
    java_streams_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    """Test Java functional interfaces and lambda expressions."""
    test_file = (
        java_streams_project
        / "src"
        / "main"
        / "java"
        / "com"
        / "example"
        / "FunctionalInterfaces.java"
    )
    test_file.write_text(
        encoding="utf-8",
        data="""
package com.example;

import java.util.*;
import java.util.function.*;
import java.util.concurrent.Callable;

// Custom functional interfaces
@FunctionalInterface
interface StringProcessor {
    String process(String input);

    // Default methods allowed
    default String processWithPrefix(String input, String prefix) {
        return prefix + process(input);
    }

    // Static methods allowed
    static String reverse(String input) {
        return new StringBuilder(input).reverse().toString();
    }
}

@FunctionalInterface
interface Calculator<T extends Number> {
    T calculate(T a, T b);
}

@FunctionalInterface
interface TriFunction<T, U, V, R> {
    R apply(T t, U u, V v);
}

@FunctionalInterface
interface EventHandler {
    void handle(String event);

    default EventHandler andThen(EventHandler after) {
        return event -> {
            handle(event);
            after.handle(event);
        };
    }
}

public class FunctionalInterfaces {

    // Built-in functional interfaces usage
    public void builtInFunctionalInterfaces() {
        // Predicate - tests a condition
        Predicate<String> isEmpty = String::isEmpty;
        Predicate<String> isLong = s -> s.length() > 10;
        Predicate<String> isShortAndNotEmpty = isEmpty.negate().and(isLong.negate());

        // Function - transforms input to output
        Function<String, Integer> stringLength = String::length;
        Function<String, String> toUpperCase = String::toUpperCase;
        Function<String, String> processString = stringLength.andThen(Object::toString)
            .andThen(s -> "Length: " + s);

        // Consumer - performs action on input
        Consumer<String> printer = System.out::println;
        Consumer<String> logger = s -> System.err.println("LOG: " + s);
        Consumer<String> combined = printer.andThen(logger);

        // Supplier - provides a value
        Supplier<String> randomString = () -> "Random: " + Math.random();
        Supplier<List<String>> listSupplier = ArrayList::new;

        // BiFunction - two inputs, one output
        BiFunction<String, String, String> concatenate = (s1, s2) -> s1 + s2;
        BiFunction<Integer, Integer, Integer> add = Integer::sum;

        // BiPredicate - two inputs, boolean output
        BiPredicate<String, String> startsWith = String::startsWith;
        BiPredicate<Integer, Integer> isEqual = Objects::equals;

        // BiConsumer - action on two inputs
        BiConsumer<String, Integer> printWithIndex = (s, i) ->
            System.out.println(i + ": " + s);

        // UnaryOperator - special case of Function (same input/output type)
        UnaryOperator<String> trim = String::trim;
        UnaryOperator<Integer> square = x -> x * x;

        // BinaryOperator - special case of BiFunction (same types)
        BinaryOperator<String> longerString = (s1, s2) ->
            s1.length() > s2.length() ? s1 : s2;
        BinaryOperator<Integer> max = Integer::max;
    }

    // Lambda expressions with different syntaxes
    public void lambdaExpressions() {
        // No parameters
        Runnable simpleTask = () -> System.out.println("Running");
        Supplier<Integer> getConstant = () -> 42;

        // Single parameter (parentheses optional)
        Function<String, String> addExclamation = s -> s + "!";
        Function<String, String> addExclamationAlt = (s) -> s + "!";

        // Multiple parameters
        BiFunction<Integer, Integer, Integer> multiply = (a, b) -> a * b;
        TriFunction<String, String, String, String> combine = (a, b, c) -> a + b + c;

        // Block syntax
        Function<String, String> complexProcessor = input -> {
            String processed = input.trim().toLowerCase();
            if (processed.isEmpty()) {
                return "empty";
            }
            return processed.substring(0, 1).toUpperCase() + processed.substring(1);
        };

        // Capturing local variables (effectively final)
        String prefix = "PREFIX: ";
        Function<String, String> addPrefix = s -> prefix + s;

        // Method references
        Function<String, Integer> methodRef1 = String::length;  // instance method
        Function<String, String> methodRef2 = String::toUpperCase;  // instance method
        BiPredicate<String, String> methodRef3 = String::equals;  // instance method with parameter
        Supplier<String> methodRef4 = String::new;  // constructor reference
        Function<String, String[]> methodRef5 = String[]::new;  // array constructor
        Function<String, Optional<String>> methodRef6 = Optional::of;  // static method
    }

    // Custom functional interfaces usage
    public void customFunctionalInterfaces() {
        // StringProcessor implementations
        StringProcessor toUpper = String::toUpperCase;
        StringProcessor addStars = s -> "***" + s + "***";
        StringProcessor reverse = s -> new StringBuilder(s).reverse().toString();

        // Using default method
        String processed = toUpper.processWithPrefix("hello", "Greeting: ");

        // Static method usage
        String reversed = StringProcessor.reverse("world");

        // Calculator with generics
        Calculator<Integer> intCalculator = (a, b) -> a + b;
        Calculator<Double> doubleCalculator = (a, b) -> a * b;

        // TriFunction usage
        TriFunction<String, Integer, Boolean, String> formatter =
            (text, number, uppercase) -> {
                String result = text + ": " + number;
                return uppercase ? result.toUpperCase() : result;
            };

        // EventHandler with composition
        EventHandler logger = event -> System.out.println("LOG: " + event);
        EventHandler auditor = event -> System.out.println("AUDIT: " + event);
        EventHandler combined = logger.andThen(auditor);

        combined.handle("User logged in");
    }

    // Higher-order functions
    public void higherOrderFunctions() {
        // Function that returns a function
        Function<String, Function<String, String>> prefixAdder = prefix ->
            text -> prefix + text;

        Function<String, String> addHello = prefixAdder.apply("Hello, ");
        String result = addHello.apply("World");

        // Function that takes a function as parameter
        Function<String, String> processText(Function<String, String> processor, String input) {
            return "Processed: " + processor.apply(input);
        }

        // Currying example
        TriFunction<Integer, Integer, Integer, Integer> addThree = (a, b, c) -> a + b + c;
        Function<Integer, Function<Integer, Function<Integer, Integer>>> curriedAdd =
            a -> b -> c -> addThree.apply(a, b, c);

        Integer curriedResult = curriedAdd.apply(1).apply(2).apply(3);
    }

    // Exception handling in lambdas
    public void exceptionHandling() {
        // Wrapper for checked exceptions
        Function<String, Integer> parseInteger = s -> {
            try {
                return Integer.parseInt(s);
            } catch (NumberFormatException e) {
                return 0;
            }
        };

        // Using wrapper functional interface
        List<String> numbers = Arrays.asList("1", "2", "invalid", "4");
        List<Integer> parsed = numbers.stream()
            .map(parseInteger)
            .collect(java.util.stream.Collectors.toList());

        // Callable for exceptions
        Callable<String> riskyOperation = () -> {
            if (Math.random() < 0.5) {
                throw new Exception("Random failure");
            }
            return "Success";
        };
    }

    // Functional composition
    public void functionalComposition() {
        // Function composition
        Function<String, String> trim = String::trim;
        Function<String, String> upper = String::toUpperCase;
        Function<String, Integer> length = String::length;

        Function<String, Integer> processAndCount = trim
            .andThen(upper)
            .andThen(length);

        Function<String, String> processString = trim
            .andThen(upper)
            .compose(s -> s + " "); // Apply before trim

        // Predicate composition
        Predicate<String> notNull = Objects::nonNull;
        Predicate<String> notEmpty = s -> !s.isEmpty();
        Predicate<String> longEnough = s -> s.length() > 3;

        Predicate<String> valid = notNull
            .and(notEmpty)
            .and(longEnough);

        // Consumer composition
        Consumer<String> print = System.out::println;
        Consumer<String> log = s -> System.err.println("LOG: " + s);
        Consumer<String> audit = s -> System.err.println("AUDIT: " + s);

        Consumer<String> fullProcess = print
            .andThen(log)
            .andThen(audit);
    }

    // Functional interfaces with generics
    public void genericFunctionalInterfaces() {
        // Generic function composition
        Function<List<String>, Integer> listSize = List::size;
        Function<String, List<String>> wrapInList = Arrays::asList;
        Function<String, Integer> stringToListSize = wrapInList.andThen(listSize);

        // Generic predicates
        Predicate<Collection<?>> isEmpty = Collection::isEmpty;
        Predicate<Optional<?>> isPresent = Optional::isPresent;

        // Generic suppliers
        Supplier<Map<String, Object>> mapSupplier = HashMap::new;
        Supplier<Set<Integer>> setSupplier = HashSet::new;

        // Bounded type parameters
        Function<List<? extends Number>, Double> average = list ->
            list.stream()
                .mapToDouble(Number::doubleValue)
                .average()
                .orElse(0.0);
    }

    // Method reference examples
    public void methodReferences() {
        // Static method references
        Function<String, Integer> parseIntRef = Integer::parseInt;
        BinaryOperator<Integer> maxRef = Integer::max;

        // Instance method references of particular object
        String text = "Hello World";
        Supplier<String> upperCaseRef = text::toUpperCase;
        Supplier<Integer> lengthRef = text::length;

        // Instance method references of arbitrary object
        Function<String, String> trimRef = String::trim;
        Function<String, Integer> lengthFuncRef = String::length;

        // Constructor references
        Supplier<StringBuilder> sbSupplier = StringBuilder::new;
        Function<String, StringBuilder> sbFunction = StringBuilder::new;
        Function<Integer, int[]> arrayConstructor = int[]::new;

        // Array constructor references
        Function<Integer, String[]> stringArrayConstructor = String[]::new;
        IntFunction<boolean[]> boolArrayConstructor = boolean[]::new;
    }
}
""",
    )

    run_updater(java_streams_project, mock_ingestor, skip_if_missing="java")

    project_name = java_streams_project.name
    all_calls = mock_ingestor.ensure_node_batch.call_args_list

    class_calls = [call for call in all_calls if call[0][0] == NodeType.CLASS]
    interface_calls = [call for call in all_calls if call[0][0] == NodeType.INTERFACE]

    created_classes = get_qualified_names(class_calls)
    created_interfaces = get_qualified_names(interface_calls)

    expected_classes = {
        f"{project_name}.src.main.java.com.example.FunctionalInterfaces.FunctionalInterfaces",
    }

    expected_interfaces = {
        f"{project_name}.src.main.java.com.example.FunctionalInterfaces.StringProcessor",
        f"{project_name}.src.main.java.com.example.FunctionalInterfaces.Calculator",
        f"{project_name}.src.main.java.com.example.FunctionalInterfaces.TriFunction",
        f"{project_name}.src.main.java.com.example.FunctionalInterfaces.EventHandler",
    }

    missing_classes = expected_classes - created_classes
    missing_interfaces = expected_interfaces - created_interfaces

    assert not missing_classes, (
        f"Missing expected classes: {sorted(list(missing_classes))}"
    )
    assert not missing_interfaces, (
        f"Missing expected interfaces: {sorted(list(missing_interfaces))}"
    )
