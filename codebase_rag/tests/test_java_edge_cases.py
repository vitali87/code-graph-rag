from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.conftest import get_qualified_names, run_updater
from codebase_rag.types_defs import NodeType


@pytest.fixture
def java_edge_cases_project(temp_repo: Path) -> Path:
    """Create a Java project structure for edge case testing."""
    project_path = temp_repo / "java_edge_cases"
    project_path.mkdir()

    (project_path / "src").mkdir()
    (project_path / "src" / "main").mkdir()
    (project_path / "src" / "main" / "java").mkdir()
    (project_path / "src" / "main" / "java" / "com").mkdir()
    (project_path / "src" / "main" / "java" / "com" / "example").mkdir()

    return project_path


def test_empty_classes_and_interfaces(
    java_edge_cases_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    """Test parsing of empty classes and interfaces."""
    test_file = (
        java_edge_cases_project
        / "src"
        / "main"
        / "java"
        / "com"
        / "example"
        / "EmptyTypes.java"
    )
    test_file.write_text(
        encoding="utf-8",
        data="""
package com.example;

// Completely empty class
public class EmptyClass {
}

// Empty class with just whitespace
public class WhitespaceClass {

}

// Empty interface
public interface EmptyInterface {
}

// Empty abstract class
public abstract class EmptyAbstractClass {
}

// Empty enum
public enum EmptyEnum {
}

// Empty annotation
public @interface EmptyAnnotation {
}

// Minimal classes with single elements
public class SingleFieldClass {
    private int field;
}

public class SingleMethodClass {
    public void method() {}
}

public class SingleConstructorClass {
    public SingleConstructorClass() {}
}

// Interface with only default methods (effectively empty behavior)
public interface DefaultOnlyInterface {
    default void defaultMethod() {}
}

// Class with only static elements
public class StaticOnlyClass {
    public static final String CONSTANT = "value";
    public static void staticMethod() {}
}

// Abstract class with only abstract methods
public abstract class AbstractOnlyClass {
    public abstract void abstractMethod();
}
""",
    )

    run_updater(java_edge_cases_project, mock_ingestor, skip_if_missing="java")

    all_calls = mock_ingestor.ensure_node_batch.call_args_list
    class_calls = [call for call in all_calls if call[0][0] == NodeType.CLASS]
    interface_calls = [call for call in all_calls if call[0][0] == NodeType.INTERFACE]
    enum_calls = [call for call in all_calls if call[0][0] == NodeType.ENUM]

    created_classes = get_qualified_names(class_calls)
    created_interfaces = get_qualified_names(interface_calls)
    get_qualified_names(enum_calls)

    assert len(created_classes) >= 5, "Should detect multiple empty classes"
    assert len(created_interfaces) >= 1, "Should detect empty interfaces"


def test_unicode_identifiers(
    java_edge_cases_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    """Test parsing of Unicode identifiers in Java."""
    test_file = (
        java_edge_cases_project
        / "src"
        / "main"
        / "java"
        / "com"
        / "example"
        / "UnicodeIdentifiers.java"
    )
    test_file.write_text(
        encoding="utf-8",
        data="""
package com.example;

// Classes with Unicode names
public class Классический {
    private String название;

    public String getНазвание() {
        return название;
    }
}

public class 中文类 {
    private int 数字;

    public void 设置数字(int 值) {
        this.数字 = 值;
    }
}

// Interface with Unicode name
public interface インターフェース {
    void メソッド();
}

// Enum with Unicode values
public enum Цвета {
    КРАСНЫЙ, ЗЕЛЕНЫЙ, СИНИЙ;
}

// Arabic identifiers
public class العربية {
    private String النص;

    public String الحصولعلىالنص() {
        return النص;
    }
}

// Mixed Unicode and ASCII
public class MixedUnicode混合 {
    private String englishField;
    private String 中文字段;
    private String русскоеПоле;

    public void processТекст(String input) {
        System.out.println("Processing: " + input);
    }
}

// Unicode in method parameters and return types
public class UnicodeParameters {
    public Map<String, Список> createМап() {
        return new HashMap<>();
    }

    public void process参数(String 名字, int 年龄, boolean активный) {
        // Implementation
    }
}

// Generic class with Unicode type parameters
public class Container<Т> {
    private Т значение;

    public Т getЗначение() {
        return значение;
    }

    public void setЗначение(Т значение) {
        this.значение = значение;
    }
}

// Custom type using Unicode
class Список extends java.util.ArrayList<String> {
    public void добавить(String элемент) {
        add(элемент);
    }
}

// Constants with Unicode names
public class UnicodeConstants {
    public static final String МАКСИМУМ = "max";
    public static final int 最大值 = 100;
    public static final double π = 3.14159;
}
""",
    )

    run_updater(java_edge_cases_project, mock_ingestor, skip_if_missing="java")

    all_calls = mock_ingestor.ensure_node_batch.call_args_list
    class_calls = [call for call in all_calls if call[0][0] == NodeType.CLASS]

    created_classes = get_qualified_names(class_calls)

    assert len(created_classes) >= 3, "Should detect classes with Unicode names"


def test_deeply_nested_generics(
    java_edge_cases_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    """Test parsing of deeply nested generic types."""
    test_file = (
        java_edge_cases_project
        / "src"
        / "main"
        / "java"
        / "com"
        / "example"
        / "DeeplyNestedGenerics.java"
    )
    test_file.write_text(
        encoding="utf-8",
        data="""
package com.example;

import java.util.*;
import java.util.concurrent.*;
import java.util.function.*;

public class DeeplyNestedGenerics {

    // Level 1: Simple generic
    private List<String> simpleList;

    // Level 2: Nested generic
    private Map<String, List<Integer>> mapOfLists;

    // Level 3: Triple nested
    private Map<String, List<Set<String>>> mapOfListsOfSets;

    // Level 4: Quadruple nested
    private Map<String, List<Set<Map<Integer, String>>>> mapOfListsOfSetsOfMaps;

    // Level 5: Quintuple nested
    private Map<String, List<Set<Map<Integer, List<String>>>>> mapOfListsOfSetsOfMapsOfLists;

    // Level 6: Sextuple nested with wildcards
    private Map<String, List<Set<Map<Integer, List<? extends Collection<? super String>>>>>>
        extremelyNestedWithWildcards;

    // Level 7: Maximum nesting with complex bounds
    private Map<String,
                List<Set<
                    Map<Integer,
                        List<? extends Collection<
                            ? super Map<String,
                                       List<? extends Comparable<? super String>>>>>>>>>
        maximumNestingLevel;

    // Nested generics with type bounds
    public <T extends Comparable<T>,
            U extends Collection<? extends T>,
            V extends Map<? super T, ? extends U>>
    Optional<Map<String, List<Set<V>>>> processComplexBounds(V input) {
        return Optional.empty();
    }

    // Recursive generic bounds with deep nesting
    public static class RecursiveContainer<T extends RecursiveContainer<T>> {
        private Map<String, List<Optional<T>>> children;

        public <U extends RecursiveContainer<U> & Comparable<U>>
        Map<String, List<Set<Optional<U>>>> createNestedStructure() {
            return new HashMap<>();
        }
    }

    // Function types with deep nesting
    private Function<
        Map<String, List<Integer>>,
        BiFunction<
            Set<String>,
            Predicate<Map<Integer, String>>,
            Optional<List<Set<Map<String, Integer>>>>
        >
    > complexFunctionType;

    // Array types with nested generics
    private List<String>[] arrayOfGenericLists;
    private Map<String, Integer>[][] twoDimensionalArrayOfMaps;
    private Set<List<Map<String, Integer>>>[] arrayOfNestedGenerics;

    // Method with extreme generic complexity
    public <A, B extends Collection<A>, C extends Map<A, B>>
    CompletableFuture<Optional<Map<String, List<Set<C>>>>>
    processExtremeGenerics(
        Supplier<? extends Map<A, ? extends B>> supplier,
        Function<? super B, ? extends C> mapper,
        BiPredicate<? super A, ? super C> filter
    ) {
        return CompletableFuture.completedFuture(Optional.empty());
    }

    // Nested class with its own complex generics
    public static class NestedGenericClass<
        T extends Map<String, ? extends List<? super Integer>>,
        U extends Collection<? extends T>
    > {
        private Map<String, List<Set<Optional<T>>>> nestedField;

        public <V extends Comparable<V> & Serializable>
        Stream<Map<V, List<Set<Optional<U>>>>> complexNestedMethod() {
            return Stream.empty();
        }
    }

    // Generic inheritance chain
    public static class GenericBase<T> {
        protected T value;
    }

    public static class GenericMiddle<T, U extends Collection<T>> extends GenericBase<Map<String, U>> {
        // Inherits complex generic type
    }

    public static class GenericDerived extends GenericMiddle<String, List<String>> {
        // Final concrete implementation of deeply nested generic chain
    }

    // Wildcard variance with deep nesting
    public void varianceExample(
        List<? extends Map<String, ? extends Collection<? extends Number>>> input,
        List<? super Map<String, ? super Collection<? super Integer>>> output
    ) {
        // Complex variance relationships
    }
}
""",
    )

    run_updater(java_edge_cases_project, mock_ingestor, skip_if_missing="java")

    all_calls = mock_ingestor.ensure_node_batch.call_args_list
    class_calls = [call for call in all_calls if call[0][0] == NodeType.CLASS]

    created_classes = get_qualified_names(class_calls)

    assert any("DeeplyNestedGenerics" in qn for qn in created_classes)


def test_parsing_edge_cases_syntax(
    java_edge_cases_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    """Test parsing of Java syntax edge cases."""
    test_file = (
        java_edge_cases_project
        / "src"
        / "main"
        / "java"
        / "com"
        / "example"
        / "SyntaxEdgeCases.java"
    )
    test_file.write_text(
        encoding="utf-8",
        data="""
package com.example;

import static java.lang.Math.*;
import static java.util.Collections.EMPTY_LIST;

public class SyntaxEdgeCases {

    // Unicode escape sequences in identifiers
    private String unicode\\u0046ield = "field";

    // Method with unicode escapes
    public void method\\u0057ithUnicode() {
        // Implementation
    }

    // Numeric literals edge cases
    private int binary = 0b1010_1111_0000_1111;
    private int hex = 0xFF_FF_FF_FF;
    private long longWithUnderscore = 1_000_000_000L;
    private double scientific = 1.23e-4;
    private float floatLiteral = 3.14f;

    // String literal edge cases
    private String emptyString = "";
    private String stringWithEscapes = "line1\\nline2\\ttab\\rreturn\\\\backslash\\"quote";
    private String unicodeString = "\\u0048\\u0065\\u006c\\u006c\\u006f"; // "Hello"

    // Character literals
    private char singleQuote = '\\'';
    private char backslash = '\\\\';
    private char tab = '\\t';
    private char unicodeChar = '\\u0041'; // 'A'

    // Complex array declarations
    private int[] simpleArray;
    private int simpleArray2[];
    private int[][] twoDArray;
    private int[] twoDArray2[];
    private int[][][] threeDArray;

    // Generic array edge cases
    private List<String>[] genericArray;
    private Map<String, Integer>[] mapArray;

    // Varargs edge cases
    public void varargs(String... args) {}
    public void multipleParams(int x, String... args) {}
    public <T> void genericVarargs(T... args) {}

    // Method reference edge cases
    private Supplier<String> methodRef1 = String::new;
    private Function<String, Integer> methodRef2 = String::length;
    private BiFunction<String, String, String> methodRef3 = String::concat;
    private Consumer<String> methodRef4 = System.out::println;

    // Lambda edge cases
    private Runnable emptyLambda = () -> {};
    private Consumer<String> singleParamLambda = s -> System.out.println(s);
    private Consumer<String> singleParamWithParens = (s) -> System.out.println(s);
    private BiFunction<Integer, Integer, Integer> multiParam = (a, b) -> a + b;

    // Complex lambda with type annotations
    private BiFunction<String, String, String> typedLambda =
        (String s1, String s2) -> s1 + s2;

    // Lambda with block body
    private Function<String, String> blockLambda = s -> {
        String result = s.toUpperCase();
        return result.trim();
    };

    // Anonymous class edge cases
    private Runnable anonymousRunnable = new Runnable() {
        @Override
        public void run() {
            System.out.println("Running");
        }
    };

    // Generic anonymous class
    private Comparator<String> anonymousComparator = new Comparator<String>() {
        @Override
        public int compare(String s1, String s2) {
            return s1.length() - s2.length();
        }
    };

    // Nested anonymous classes
    private Supplier<Runnable> nestedAnonymous = new Supplier<Runnable>() {
        @Override
        public Runnable get() {
            return new Runnable() {
                @Override
                public void run() {
                    System.out.println("Nested anonymous");
                }
            };
        }
    };

    // Complex initialization blocks
    {
        // Instance initialization block
        System.out.println("Instance init");
    }

    static {
        // Static initialization block
        System.out.println("Static init");
    }

    // Constructor with complex parameter list
    public SyntaxEdgeCases(
        String param1,
        int param2,
        List<? extends String> param3,
        Map<String, ? super Integer> param4,
        Function<String, Integer>... param5
    ) {
        // Constructor body
    }

    // Method with throws clause
    public void methodWithExceptions()
        throws IllegalArgumentException,
               IllegalStateException,
               RuntimeException {
        // Implementation
    }

    // Generic method with complex bounds
    public <T extends Comparable<T> & Serializable & Cloneable>
    Optional<T> complexGenericMethod(T input)
        throws IllegalArgumentException {
        return Optional.ofNullable(input);
    }

    // Annotation edge cases
    @SuppressWarnings({"unchecked", "rawtypes"})
    @Deprecated
    public void annotatedMethod() {
        // Implementation
    }

    // Annotation with array values
    @MyAnnotation(values = {"a", "b", "c"}, numbers = {1, 2, 3})
    public void arrayAnnotation() {
        // Implementation
    }
}

// Annotation definition
@interface MyAnnotation {
    String[] values() default {};
    int[] numbers() default {};
}

// Class with complex inheritance
class ComplexInheritance
    extends java.util.AbstractList<String>
    implements java.util.List<String>,
               java.lang.Cloneable,
               java.io.Serializable {

    @Override
    public String get(int index) {
        return null;
    }

    @Override
    public int size() {
        return 0;
    }
}
""",
    )

    run_updater(java_edge_cases_project, mock_ingestor, skip_if_missing="java")

    all_calls = mock_ingestor.ensure_node_batch.call_args_list
    class_calls = [call for call in all_calls if call[0][0] == NodeType.CLASS]

    created_classes = get_qualified_names(class_calls)

    assert any("SyntaxEdgeCases" in qn for qn in created_classes)


def test_modifier_combinations_edge_cases(
    java_edge_cases_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    """Test parsing of complex modifier combinations."""
    test_file = (
        java_edge_cases_project
        / "src"
        / "main"
        / "java"
        / "com"
        / "example"
        / "ModifierCombinations.java"
    )
    test_file.write_text(
        encoding="utf-8",
        data="""
package com.example;

import java.io.Serializable;

public final class ModifierCombinations {

    // Field modifier combinations
    public static final String PUBLIC_STATIC_FINAL = "constant";
    private static final String PRIVATE_STATIC_FINAL = "private_constant";
    protected static final String PROTECTED_STATIC_FINAL = "protected_constant";
    static final String PACKAGE_STATIC_FINAL = "package_constant";

    public final String PUBLIC_FINAL = "public_final";
    private final String PRIVATE_FINAL = "private_final";
    protected final String PROTECTED_FINAL = "protected_final";
    final String PACKAGE_FINAL = "package_final";

    public static String PUBLIC_STATIC = "public_static";
    private static String PRIVATE_STATIC = "private_static";
    protected static String PROTECTED_STATIC = "protected_static";
    static String PACKAGE_STATIC = "package_static";

    public volatile String PUBLIC_VOLATILE = "volatile";
    private volatile String PRIVATE_VOLATILE = "volatile";
    protected volatile String PROTECTED_VOLATILE = "volatile";
    volatile String PACKAGE_VOLATILE = "volatile";

    public transient String PUBLIC_TRANSIENT = "transient";
    private transient String PRIVATE_TRANSIENT = "transient";
    protected transient String PROTECTED_TRANSIENT = "transient";
    transient String PACKAGE_TRANSIENT = "transient";

    // Method modifier combinations
    public static final void publicStaticFinal() {}
    private static final void privateStaticFinal() {}
    protected static final void protectedStaticFinal() {}
    static final void packageStaticFinal() {}

    public final void publicFinal() {}
    private final void privateFinal() {}
    protected final void protectedFinal() {}
    final void packageFinal() {}

    public static void publicStatic() {}
    private static void privateStatic() {}
    protected static void protectedStatic() {}
    static void packageStatic() {}

    public synchronized void publicSynchronized() {}
    private synchronized void privateSynchronized() {}
    protected synchronized void protectedSynchronized() {}
    synchronized void packageSynchronized() {}

    public static synchronized void publicStaticSynchronized() {}
    private static synchronized void privateStaticSynchronized() {}

    public final synchronized void publicFinalSynchronized() {}
    private final synchronized void privateFinalSynchronized() {}

    // Constructor modifier combinations
    public ModifierCombinations() {}
    private ModifierCombinations(int x) {}
    protected ModifierCombinations(String s) {}
    ModifierCombinations(double d) {}

    // Native method (abstract concept, no implementation)
    public native void nativeMethod();
    private native void privateNativeMethod();
    protected native void protectedNativeMethod();
    native void packageNativeMethod();

    public static native void staticNativeMethod();
    private static native void privateStaticNativeMethod();

    // Strictfp methods
    public strictfp double strictfpMethod() { return 1.0; }
    private strictfp double privateStrictfpMethod() { return 1.0; }
    protected strictfp double protectedStrictfpMethod() { return 1.0; }
    strictfp double packageStrictfpMethod() { return 1.0; }

    public static strictfp double staticStrictfpMethod() { return 1.0; }
    public final strictfp double finalStrictfpMethod() { return 1.0; }
    public synchronized strictfp double synchronizedStrictfpMethod() { return 1.0; }
}

// Abstract class with modifier combinations
public abstract class AbstractModifierCombinations {

    // Abstract method combinations
    public abstract void publicAbstract();
    protected abstract void protectedAbstract();
    abstract void packageAbstract();

    public abstract static void publicAbstractStatic() {} // Invalid, but test parser

    // Final methods in abstract class
    public final void publicFinalInAbstract() {}
    protected final void protectedFinalInAbstract() {}

    // Static methods in abstract class
    public static void publicStaticInAbstract() {}
    private static void privateStaticInAbstract() {}
}

// Interface with modifier combinations
public interface InterfaceModifierCombinations {

    // Interface fields (implicitly public static final)
    String INTERFACE_FIELD = "value";
    public String PUBLIC_INTERFACE_FIELD = "public_value";
    static String STATIC_INTERFACE_FIELD = "static_value";
    final String FINAL_INTERFACE_FIELD = "final_value";
    public static final String EXPLICIT_INTERFACE_FIELD = "explicit_value";

    // Interface methods
    void interfaceMethod();
    public void publicInterfaceMethod();

    // Default methods with modifiers
    default void defaultMethod() {}
    public default void publicDefaultMethod() {}

    // Static methods in interface
    static void staticInterfaceMethod() {}
    public static void publicStaticInterfaceMethod() {}

    // Private methods in interface (Java 9+)
    private void privateInterfaceMethod() {}
    private static void privateStaticInterfaceMethod() {}
}

// Enum with modifier combinations
public enum EnumModifierCombinations {
    VALUE1, VALUE2, VALUE3;

    // Enum fields
    private static final String ENUM_CONSTANT = "constant";
    public static final String PUBLIC_ENUM_CONSTANT = "public_constant";

    // Enum methods
    public void publicEnumMethod() {}
    private void privateEnumMethod() {}
    protected void protectedEnumMethod() {}
    void packageEnumMethod() {}

    public static void staticEnumMethod() {}
    private static void privateStaticEnumMethod() {}

    public final void finalEnumMethod() {}
    private final void privateFinalEnumMethod() {}
}

// Nested class modifier combinations
public class NestedClassModifiers {

    // Public nested class
    public static class PublicNestedClass {
        public void method() {}
    }

    // Private nested class
    private static class PrivateNestedClass {
        public void method() {}
    }

    // Protected nested class
    protected static class ProtectedNestedClass {
        public void method() {}
    }

    // Package nested class
    static class PackageNestedClass {
        public void method() {}
    }

    // Final nested class
    public static final class FinalNestedClass {
        public void method() {}
    }

    // Abstract nested class
    public static abstract class AbstractNestedClass {
        public abstract void abstractMethod();
        public void concreteMethod() {}
    }

    // Non-static inner classes
    public class PublicInnerClass {
        public void method() {}
    }

    private class PrivateInnerClass {
        public void method() {}
    }

    protected class ProtectedInnerClass {
        public void method() {}
    }

    class PackageInnerClass {
        public void method() {}
    }

    public final class FinalInnerClass {
        public void method() {}
    }

    public abstract class AbstractInnerClass {
        public abstract void abstractMethod();
    }
}
""",
    )

    run_updater(java_edge_cases_project, mock_ingestor, skip_if_missing="java")

    all_calls = mock_ingestor.ensure_node_batch.call_args_list
    class_calls = [call for call in all_calls if call[0][0] == NodeType.CLASS]
    interface_calls = [call for call in all_calls if call[0][0] == NodeType.INTERFACE]
    enum_calls = [call for call in all_calls if call[0][0] == NodeType.ENUM]

    created_classes = get_qualified_names(class_calls)
    created_interfaces = get_qualified_names(interface_calls)
    created_enums = get_qualified_names(enum_calls)

    assert len(created_classes) >= 3, "Should detect multiple classes with modifiers"
    assert len(created_interfaces) >= 1, "Should detect interface with modifiers"
    assert len(created_enums) >= 1, "Should detect enum with modifiers"
