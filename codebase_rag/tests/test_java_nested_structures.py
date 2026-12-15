from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.conftest import get_node_names, run_updater


@pytest.fixture
def java_nested_project(temp_repo: Path) -> Path:
    """Create a Java project for testing nested structures."""
    project_path = temp_repo / "java_nested_test"
    project_path.mkdir()

    (project_path / "src").mkdir()
    (project_path / "src" / "main").mkdir()
    (project_path / "src" / "main" / "java").mkdir()
    (project_path / "src" / "main" / "java" / "com").mkdir()
    (project_path / "src" / "main" / "java" / "com" / "example").mkdir()

    return project_path


def test_deeply_nested_classes(
    java_nested_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    """Test deeply nested class structures."""
    test_file = (
        java_nested_project
        / "src"
        / "main"
        / "java"
        / "com"
        / "example"
        / "DeeplyNested.java"
    )
    test_file.write_text(
        encoding="utf-8",
        data="""
package com.example;

import java.util.*;
import java.util.function.*;

public class OuterClass {
    private String outerField = "outer";

    // First level nested class
    public class FirstLevelNested {
        private String firstField = "first";

        // Second level nested class
        public class SecondLevelNested {
            private String secondField = "second";

            // Third level nested class
            public class ThirdLevelNested {
                private String thirdField = "third";

                // Fourth level nested class
                public class FourthLevelNested {
                    private String fourthField = "fourth";

                    public void accessAllLevels() {
                        System.out.println(outerField);      // Outer class
                        System.out.println(firstField);     // First level
                        System.out.println(secondField);    // Second level
                        System.out.println(thirdField);     // Third level
                        System.out.println(fourthField);    // Fourth level
                    }

                    // Fifth level nested class
                    public class FifthLevelNested {
                        public void deepAccess() {
                            accessAllLevels();
                            System.out.println("Deep nested access");
                        }
                    }
                }
            }
        }

        // Static nested class at first level
        public static class StaticFirstLevel {
            private String staticField = "static_first";

            // Nested within static class
            public class NestedInStatic {
                public void useStaticField() {
                    System.out.println(staticField);
                }
            }

            // Static within static
            public static class StaticInStatic {
                public void cannotAccessOuter() {
                    // Cannot access outerField here
                    System.out.println("Static in static");
                }
            }
        }
    }

    // Interface nested in class
    public interface NestedInterface {
        void performAction();

        // Nested class within interface
        public static class InterfaceNestedClass {
            public void implement() {
                System.out.println("Class nested in interface");
            }
        }

        // Nested interface within interface
        public interface NestedInInterface {
            void deepAction();
        }
    }

    // Enum nested in class
    public enum NestedEnum {
        VALUE1("value1"), VALUE2("value2"), VALUE3("value3");

        private final String value;

        NestedEnum(String value) {
            this.value = value;
        }

        // Method in nested enum
        public String getValue() {
            return value;
        }

        // Class nested in enum
        public static class EnumNestedClass {
            public void processEnumValue(NestedEnum enumValue) {
                System.out.println("Processing: " + enumValue.getValue());
            }
        }
    }

    // Method to create nested instances
    public void demonstrateNesting() {
        // Create nested instances
        FirstLevelNested first = new FirstLevelNested();
        FirstLevelNested.SecondLevelNested second = first.new SecondLevelNested();
        FirstLevelNested.SecondLevelNested.ThirdLevelNested third = second.new ThirdLevelNested();
        FirstLevelNested.SecondLevelNested.ThirdLevelNested.FourthLevelNested fourth = third.new FourthLevelNested();
        FirstLevelNested.SecondLevelNested.ThirdLevelNested.FourthLevelNested.FifthLevelNested fifth = fourth.new FifthLevelNested();

        fifth.deepAccess();

        // Static nested class
        FirstLevelNested.StaticFirstLevel staticFirst = new FirstLevelNested.StaticFirstLevel();
        FirstLevelNested.StaticFirstLevel.NestedInStatic nestedInStatic = staticFirst.new NestedInStatic();
        FirstLevelNested.StaticFirstLevel.StaticInStatic staticInStatic = new FirstLevelNested.StaticFirstLevel.StaticInStatic();

        // Interface and enum usage
        NestedInterface.InterfaceNestedClass interfaceNested = new NestedInterface.InterfaceNestedClass();
        NestedEnum.EnumNestedClass enumNested = new NestedEnum.EnumNestedClass();
        enumNested.processEnumValue(NestedEnum.VALUE1);
    }
}
""",
    )

    run_updater(java_nested_project, mock_ingestor, skip_if_missing="java")

    project_name = java_nested_project.name
    created_classes = get_node_names(mock_ingestor, "Class")

    expected_outer_class = {
        f"{project_name}.src.main.java.com.example.DeeplyNested.OuterClass",
    }

    missing_classes = expected_outer_class - created_classes
    assert not missing_classes, (
        f"Missing expected outer class: {sorted(list(missing_classes))}"
    )


def test_anonymous_classes_complex(
    java_nested_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    """Test complex anonymous class patterns."""
    test_file = (
        java_nested_project
        / "src"
        / "main"
        / "java"
        / "com"
        / "example"
        / "AnonymousComplex.java"
    )
    test_file.write_text(
        encoding="utf-8",
        data="""
package com.example;

import java.util.*;
import java.util.function.*;
import java.util.concurrent.*;

public class AnonymousComplex {
    private final String instanceField = "instance";
    private static final String STATIC_FIELD = "static";

    // Anonymous class implementing interface
    public void anonymousInterface() {
        final String localVar = "local";

        Runnable task = new Runnable() {
            private String anonymousField = "anonymous";

            @Override
            public void run() {
                System.out.println(instanceField);  // Access outer instance
                System.out.println(STATIC_FIELD);   // Access static
                System.out.println(localVar);       // Access local final
                System.out.println(anonymousField); // Access anonymous field

                // Anonymous class within anonymous class
                SwingUtilities.invokeLater(new Runnable() {
                    @Override
                    public void run() {
                        System.out.println("Nested anonymous: " + anonymousField);
                    }
                });
            }

            // Additional method in anonymous class
            public void customMethod() {
                System.out.println("Custom method in anonymous class");
            }
        };

        task.run();

        // Cast to access custom method
        if (task instanceof Runnable) {
            // ((AnonymousRunnableSubclass) task).customMethod(); // Not accessible
        }
    }

    // Anonymous class extending abstract class
    public abstract static class AbstractProcessor {
        protected String name;

        public AbstractProcessor(String name) {
            this.name = name;
        }

        public abstract void process(String data);

        public void preProcess() {
            System.out.println("Pre-processing with " + name);
        }
    }

    public void anonymousAbstractClass() {
        final int processingId = 123;

        AbstractProcessor processor = new AbstractProcessor("Anonymous Processor") {
            private List<String> processedItems = new ArrayList<>();

            @Override
            public void process(String data) {
                preProcess(); // Call inherited method

                String processed = "Processed[" + processingId + "]: " + data;
                processedItems.add(processed);

                System.out.println(processed);
                System.out.println("Total processed: " + processedItems.size());
            }

            // Additional methods
            public List<String> getProcessedItems() {
                return new ArrayList<>(processedItems);
            }

            // Override toString
            @Override
            public String toString() {
                return name + " (" + processedItems.size() + " items)";
            }
        };

        processor.process("test data");
        System.out.println(processor);
    }

    // Anonymous class with generics
    public void anonymousWithGenerics() {
        // Anonymous Comparator
        Comparator<String> lengthComparator = new Comparator<String>() {
            @Override
            public int compare(String s1, String s2) {
                int lengthDiff = s1.length() - s2.length();
                return lengthDiff != 0 ? lengthDiff : s1.compareTo(s2);
            }
        };

        // Anonymous Function
        Function<String, Integer> stringProcessor = new Function<String, Integer>() {
            private Map<String, Integer> cache = new HashMap<>();

            @Override
            public Integer apply(String input) {
                return cache.computeIfAbsent(input, s -> {
                    // Nested lambda within anonymous class
                    return s.chars().map(Character::toUpperCase).sum();
                });
            }

            public void clearCache() {
                cache.clear();
            }
        };

        // Anonymous BiFunction with complex logic
        BiFunction<List<String>, Predicate<String>, Map<String, Long>> groupCounter =
            new BiFunction<List<String>, Predicate<String>, Map<String, Long>>() {

                @Override
                public Map<String, Long> apply(List<String> items, Predicate<String> filter) {
                    return items.stream()
                        .filter(filter)
                        .collect(groupingBy(
                            s -> s.substring(0, Math.min(1, s.length())),
                            Collectors.counting()
                        ));
                }
            };

        // Usage
        List<String> items = Arrays.asList("apple", "banana", "apricot", "blueberry");
        Map<String, Long> grouped = groupCounter.apply(items, s -> s.length() > 4);
    }

    // Anonymous class in collection operations
    public void anonymousInCollections() {
        List<String> names = Arrays.asList("Alice", "Bob", "Charlie", "David");

        // Anonymous iterator
        Iterator<String> customIterator = new Iterator<String>() {
            private int index = 0;
            private boolean reverse = false;

            @Override
            public boolean hasNext() {
                return reverse ? index > 0 : index < names.size();
            }

            @Override
            public String next() {
                if (!hasNext()) {
                    throw new NoSuchElementException();
                }

                String result = names.get(reverse ? --index : index++);

                // Switch direction when reaching end
                if (!hasNext()) {
                    reverse = !reverse;
                    if (reverse) {
                        index = names.size();
                    } else {
                        index = 0;
                    }
                }

                return result;
            }
        };

        // Anonymous Map implementation
        Map<String, String> customMap = new HashMap<String, String>() {
            @Override
            public String put(String key, String value) {
                System.out.println("Putting: " + key + " -> " + value);
                return super.put(key.toUpperCase(), value.toLowerCase());
            }

            @Override
            public String get(Object key) {
                String result = super.get(key.toString().toUpperCase());
                System.out.println("Getting: " + key + " -> " + result);
                return result;
            }
        };

        customMap.put("Hello", "WORLD");
        String value = customMap.get("hello");
    }

    // Anonymous class in event handling pattern
    public interface EventListener<T> {
        void onEvent(T event);

        default void onError(Exception e) {
            System.err.println("Error: " + e.getMessage());
        }
    }

    public static class Event {
        private final String type;
        private final Object data;
        private final long timestamp;

        public Event(String type, Object data) {
            this.type = type;
            this.data = data;
            this.timestamp = System.currentTimeMillis();
        }

        public String getType() { return type; }
        public Object getData() { return data; }
        public long getTimestamp() { return timestamp; }
    }

    public void anonymousEventHandling() {
        final AtomicInteger eventCount = new AtomicInteger(0);

        EventListener<Event> complexListener = new EventListener<Event>() {
            private Map<String, Integer> eventTypeCounts = new HashMap<>();
            private List<Event> recentEvents = new ArrayList<>();

            @Override
            public void onEvent(Event event) {
                eventCount.incrementAndGet();

                // Update type counts
                eventTypeCounts.merge(event.getType(), 1, Integer::sum);

                // Keep only recent events
                recentEvents.add(event);
                if (recentEvents.size() > 10) {
                    recentEvents.remove(0);
                }

                // Complex processing based on event type
                switch (event.getType()) {
                    case "USER_LOGIN" -> handleUserLogin(event);
                    case "DATA_UPDATE" -> handleDataUpdate(event);
                    case "SYSTEM_ERROR" -> handleSystemError(event);
                    default -> handleGenericEvent(event);
                }

                // Nested anonymous class for async processing
                CompletableFuture.runAsync(new Runnable() {
                    @Override
                    public void run() {
                        try {
                            Thread.sleep(100); // Simulate processing
                            System.out.println("Async processed: " + event.getType());
                        } catch (InterruptedException e) {
                            Thread.currentThread().interrupt();
                            onError(e);
                        }
                    }
                });
            }

            private void handleUserLogin(Event event) {
                System.out.println("User login processed");
            }

            private void handleDataUpdate(Event event) {
                System.out.println("Data update processed");
            }

            private void handleSystemError(Event event) {
                System.err.println("System error: " + event.getData());
            }

            private void handleGenericEvent(Event event) {
                System.out.println("Generic event: " + event.getType());
            }

            @Override
            public void onError(Exception e) {
                EventListener.super.onError(e);
                System.err.println("Event processing failed for event count: " + eventCount.get());
            }
        };

        // Test events
        complexListener.onEvent(new Event("USER_LOGIN", "user123"));
        complexListener.onEvent(new Event("DATA_UPDATE", "dataset1"));
        complexListener.onEvent(new Event("SYSTEM_ERROR", "Out of memory"));
    }
}
""",
    )

    run_updater(java_nested_project, mock_ingestor, skip_if_missing="java")

    project_name = java_nested_project.name
    created_classes = get_node_names(mock_ingestor, "Class")

    expected_classes = {
        f"{project_name}.src.main.java.com.example.AnonymousComplex.AnonymousComplex",
    }

    missing_classes = expected_classes - created_classes
    assert not missing_classes, (
        f"Missing expected classes: {sorted(list(missing_classes))}"
    )


def test_local_classes_in_methods(
    java_nested_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    """Test local classes defined within methods."""
    test_file = (
        java_nested_project
        / "src"
        / "main"
        / "java"
        / "com"
        / "example"
        / "LocalClasses.java"
    )
    test_file.write_text(
        encoding="utf-8",
        data="""
package com.example;

import java.util.*;
import java.util.function.*;

public class LocalClasses {
    private String instanceField = "instance";

    // Method with simple local class
    public void methodWithLocalClass() {
        final String methodLocal = "method_local";
        int methodVar = 42;

        // Local class definition
        class LocalCalculator {
            private int localField = 100;

            public int calculate() {
                // Can access final/effectively final variables
                return localField + methodVar + methodLocal.length();
            }

            public void printInfo() {
                System.out.println("Instance field: " + instanceField);
                System.out.println("Method local: " + methodLocal);
                System.out.println("Method var: " + methodVar);
                System.out.println("Local field: " + localField);
            }
        }

        // Use local class
        LocalCalculator calculator = new LocalCalculator();
        int result = calculator.calculate();
        calculator.printInfo();

        System.out.println("Calculation result: " + result);
    }

    // Method with local class implementing interface
    public Comparator<String> createCustomComparator(boolean caseSensitive) {
        final String prefix = caseSensitive ? "CS_" : "CI_";

        class CustomComparator implements Comparator<String> {
            private int comparisonCount = 0;

            @Override
            public int compare(String s1, String s2) {
                comparisonCount++;
                System.out.println(prefix + "Comparison #" + comparisonCount);

                if (caseSensitive) {
                    return s1.compareTo(s2);
                } else {
                    return s1.compareToIgnoreCase(s2);
                }
            }

            public int getComparisonCount() {
                return comparisonCount;
            }

            @Override
            public String toString() {
                return prefix + "Comparator (comparisons: " + comparisonCount + ")";
            }
        }

        return new CustomComparator();
    }

    // Method with multiple local classes
    public void multipleLocalClasses() {
        final List<String> sharedData = new ArrayList<>();

        // First local class
        class DataProducer {
            private String producerName;

            public DataProducer(String name) {
                this.producerName = name;
            }

            public void produce() {
                for (int i = 0; i < 5; i++) {
                    String data = producerName + "_item_" + i;
                    sharedData.add(data);
                    System.out.println("Produced: " + data);
                }
            }
        }

        // Second local class
        class DataConsumer {
            private String consumerName;
            private List<String> consumedItems = new ArrayList<>();

            public DataConsumer(String name) {
                this.consumerName = name;
            }

            public void consume() {
                while (!sharedData.isEmpty()) {
                    String item = sharedData.remove(0);
                    consumedItems.add(item);
                    System.out.println(consumerName + " consumed: " + item);
                }
            }

            public List<String> getConsumedItems() {
                return new ArrayList<>(consumedItems);
            }
        }

        // Third local class for processing
        class DataProcessor {
            public void process(List<String> items) {
                System.out.println("Processing " + items.size() + " items:");
                items.forEach(item -> System.out.println("  - " + item.toUpperCase()));
            }
        }

        // Use local classes
        DataProducer producer = new DataProducer("Producer1");
        DataConsumer consumer = new DataConsumer("Consumer1");
        DataProcessor processor = new DataProcessor();

        producer.produce();
        consumer.consume();
        processor.process(consumer.getConsumedItems());
    }

    // Local class with generics
    public <T> Function<T, String> createToStringFunction(String format) {
        final String template = format != null ? format : "Value: %s";

        class ToStringConverter<U> implements Function<U, String> {
            private int conversionCount = 0;

            @Override
            public String apply(U input) {
                conversionCount++;
                if (input == null) {
                    return template.replace("%s", "null");
                }
                return template.replace("%s", input.toString()) + " (#" + conversionCount + ")";
            }

            public int getConversionCount() {
                return conversionCount;
            }
        }

        @SuppressWarnings("unchecked")
        Function<T, String> converter = (Function<T, String>) new ToStringConverter<T>();
        return converter;
    }

    // Nested method with local class
    public void nestedMethodsWithLocalClasses() {
        final String outerMethodVar = "outer_method";

        class OuterLocalClass {
            public void methodInLocalClass() {
                final String innerMethodVar = "inner_method";

                // Local class within method of local class
                class InnerLocalClass {
                    public void deepMethod() {
                        System.out.println("Instance: " + instanceField);
                        System.out.println("Outer method: " + outerMethodVar);
                        System.out.println("Inner method: " + innerMethodVar);

                        // Anonymous class within local class within local class
                        Runnable task = new Runnable() {
                            @Override
                            public void run() {
                                System.out.println("Anonymous in local in local: " +
                                    instanceField + ", " + outerMethodVar + ", " + innerMethodVar);
                            }
                        };

                        task.run();
                    }
                }

                InnerLocalClass inner = new InnerLocalClass();
                inner.deepMethod();
            }
        }

        OuterLocalClass outer = new OuterLocalClass();
        outer.methodInLocalClass();
    }

    // Local class in static method
    public static void staticMethodWithLocalClass() {
        final String staticMethodVar = "static_method";

        class StaticLocalClass {
            private String localField = "static_local";

            public void showAccess() {
                // Can access static method variables
                System.out.println("Static method var: " + staticMethodVar);
                System.out.println("Local field: " + localField);

                // Cannot access instance fields
                // System.out.println("Instance field: " + instanceField); // COMPILE ERROR
            }

            // Can have static members in local class (Java 16+)
            public static void staticMethodInLocalClass() {
                System.out.println("Static method in local class");
            }
        }

        StaticLocalClass localInstance = new StaticLocalClass();
        localInstance.showAccess();
        StaticLocalClass.staticMethodInLocalClass();
    }

    // Local class in constructor
    public LocalClasses(String initValue) {
        final String constructorVar = "constructor_" + initValue;

        class ConstructorLocalClass {
            public void initialize() {
                instanceField = constructorVar + "_initialized";
                System.out.println("Initialized with: " + instanceField);
            }
        }

        ConstructorLocalClass initializer = new ConstructorLocalClass();
        initializer.initialize();
    }

    // Default constructor
    public LocalClasses() {
        this("default");
    }

    // Local class in lambda context
    public void localClassInLambdaContext() {
        final List<String> items = Arrays.asList("apple", "banana", "cherry");

        items.forEach(item -> {
            final String processedItem = item.toUpperCase();

            // Local class within lambda
            class LambdaLocalProcessor {
                public String process() {
                    return "Processed: " + processedItem + " (length: " + processedItem.length() + ")";
                }
            }

            LambdaLocalProcessor processor = new LambdaLocalProcessor();
            System.out.println(processor.process());
        });
    }

    // Local class accessing method parameters
    public String processData(String data, Function<String, String> transformer) {
        final String methodParam = data;
        final Function<String, String> methodTransformer = transformer;

        class ParameterProcessor {
            public String process() {
                String transformed = methodTransformer.apply(methodParam);
                return "Parameter processed: " + transformed;
            }
        }

        ParameterProcessor processor = new ParameterProcessor();
        return processor.process();
    }
}
""",
    )

    run_updater(java_nested_project, mock_ingestor, skip_if_missing="java")

    project_name = java_nested_project.name
    created_classes = get_node_names(mock_ingestor, "Class")

    expected_classes = {
        f"{project_name}.src.main.java.com.example.LocalClasses.LocalClasses",
    }

    missing_classes = expected_classes - created_classes
    assert not missing_classes, (
        f"Missing expected classes: {sorted(list(missing_classes))}"
    )
