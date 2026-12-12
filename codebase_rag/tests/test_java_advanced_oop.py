from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.conftest import get_qualified_names, run_updater
from codebase_rag.types_defs import NodeType


@pytest.fixture
def java_advanced_oop_project(temp_repo: Path) -> Path:
    """Create a Java project structure for advanced OOP testing."""
    project_path = temp_repo / "java_advanced_oop"
    project_path.mkdir()

    (project_path / "src").mkdir()
    (project_path / "src" / "main").mkdir()
    (project_path / "src" / "main" / "java").mkdir()
    (project_path / "src" / "main" / "java" / "com").mkdir()
    (project_path / "src" / "main" / "java" / "com" / "example").mkdir()

    return project_path


def test_multiple_interface_inheritance(
    java_advanced_oop_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    """Test parsing of classes implementing multiple interfaces with diamond problem."""
    test_file = (
        java_advanced_oop_project
        / "src"
        / "main"
        / "java"
        / "com"
        / "example"
        / "MultipleInheritance.java"
    )
    test_file.write_text(
        encoding="utf-8",
        data="""
package com.example;

interface Drawable {
    void draw();
    default void render() {
        System.out.println("Rendering drawable");
    }
}

interface Colorable {
    void setColor(String color);
    default void render() {
        System.out.println("Rendering colorable");
    }
}

interface Movable {
    void move(int x, int y);
}

interface Shape extends Drawable, Colorable {
    double getArea();
    @Override
    default void render() {
        System.out.println("Rendering shape");
    }
}

public class Circle implements Shape, Movable {
    private double radius;
    private String color;
    private int x, y;

    public Circle(double radius) {
        this.radius = radius;
    }

    @Override
    public void draw() {
        System.out.println("Drawing circle");
    }

    @Override
    public void setColor(String color) {
        this.color = color;
    }

    @Override
    public void move(int x, int y) {
        this.x = x;
        this.y = y;
    }

    @Override
    public double getArea() {
        return Math.PI * radius * radius;
    }
}
""",
    )

    run_updater(java_advanced_oop_project, mock_ingestor, skip_if_missing="java")

    all_calls = mock_ingestor.ensure_node_batch.call_args_list
    interface_calls = [call for call in all_calls if call[0][0] == NodeType.INTERFACE]
    class_calls = [call for call in all_calls if call[0][0] == NodeType.CLASS]

    created_interfaces = get_qualified_names(interface_calls)
    created_classes = get_qualified_names(class_calls)

    project_name = java_advanced_oop_project.name
    expected_interfaces = {
        f"{project_name}.src.main.java.com.example.MultipleInheritance.Drawable",
        f"{project_name}.src.main.java.com.example.MultipleInheritance.Colorable",
        f"{project_name}.src.main.java.com.example.MultipleInheritance.Movable",
        f"{project_name}.src.main.java.com.example.MultipleInheritance.Shape",
    }
    expected_classes = {
        f"{project_name}.src.main.java.com.example.MultipleInheritance.Circle",
    }

    assert expected_interfaces <= created_interfaces
    assert expected_classes <= created_classes


def test_complex_generics_with_wildcards(
    java_advanced_oop_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    """Test parsing of complex generic types with wildcards and bounds."""
    test_file = (
        java_advanced_oop_project
        / "src"
        / "main"
        / "java"
        / "com"
        / "example"
        / "ComplexGenerics.java"
    )
    test_file.write_text(
        encoding="utf-8",
        data="""
package com.example;

import java.util.*;

public class ComplexGenerics<T extends Comparable<T> & Cloneable> {

    // Nested generic types
    private Map<String, List<Set<T>>> complexStructure;

    // Generic method with multiple bounds
    public <U extends Number & Comparable<U>> U processNumber(U number, List<? extends U> numbers) {
        return numbers.stream().max(U::compareTo).orElse(number);
    }

    // Wildcard with super bound
    public void addNumbers(List<? super Integer> list) {
        list.add(42);
        list.add(100);
    }

    // Complex return type with nested generics
    public Map<? extends String, ? extends List<? extends T>> getComplexMap() {
        return new HashMap<>();
    }

    // Generic array handling
    @SafeVarargs
    public final <E> List<E> createList(E... elements) {
        return Arrays.asList(elements);
    }

    // Recursive generic bound
    public static <T extends Enum<T>> T parseEnum(Class<T> enumClass, String value) {
        return Enum.valueOf(enumClass, value);
    }
}

// Generic interface with covariant bounds
interface Producer<T> {
    T produce();
}

interface Consumer<T> {
    void consume(T item);
}

// PECS (Producer Extends, Consumer Super) pattern
public class GenericUtility {
    public static <T> void copy(List<? extends T> source, List<? super T> destination) {
        for (T item : source) {
            destination.add(item);
        }
    }

    public static <T extends Comparable<? super T>> void sort(List<T> list) {
        Collections.sort(list);
    }
}
""",
    )

    run_updater(java_advanced_oop_project, mock_ingestor, skip_if_missing="java")

    all_calls = mock_ingestor.ensure_node_batch.call_args_list
    class_calls = [call for call in all_calls if call[0][0] == NodeType.CLASS]
    interface_calls = [call for call in all_calls if call[0][0] == NodeType.INTERFACE]

    created_classes = get_qualified_names(class_calls)
    created_interfaces = get_qualified_names(interface_calls)

    project_name = java_advanced_oop_project.name
    assert (
        f"{project_name}.src.main.java.com.example.ComplexGenerics.ComplexGenerics"
        in created_classes
    )
    assert (
        f"{project_name}.src.main.java.com.example.ComplexGenerics.GenericUtility"
        in created_classes
    )
    assert (
        f"{project_name}.src.main.java.com.example.ComplexGenerics.Producer"
        in created_interfaces
    )
    assert (
        f"{project_name}.src.main.java.com.example.ComplexGenerics.Consumer"
        in created_interfaces
    )


def test_abstract_classes_with_partial_implementation(
    java_advanced_oop_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    """Test parsing of abstract classes with mix of abstract and concrete methods."""
    test_file = (
        java_advanced_oop_project
        / "src"
        / "main"
        / "java"
        / "com"
        / "example"
        / "AbstractClasses.java"
    )
    test_file.write_text(
        encoding="utf-8",
        data="""
package com.example;

public abstract class AbstractShape {
    protected String name;
    protected String color;

    public AbstractShape(String name) {
        this.name = name;
        this.color = "black";
    }

    // Abstract methods
    public abstract double getArea();
    public abstract double getPerimeter();
    protected abstract void validate();

    // Concrete methods
    public String getName() {
        return name;
    }

    public void setColor(String color) {
        this.color = color;
    }

    public final void display() {
        validate();
        System.out.println(name + " (" + color + "): area=" + getArea() + ", perimeter=" + getPerimeter());
    }

    // Template method pattern
    public final void process() {
        beforeProcess();
        doProcess();
        afterProcess();
    }

    protected void beforeProcess() {
        System.out.println("Before processing " + name);
    }

    protected abstract void doProcess();

    protected void afterProcess() {
        System.out.println("After processing " + name);
    }
}

public abstract class AbstractRectangle extends AbstractShape {
    protected double width, height;

    public AbstractRectangle(String name, double width, double height) {
        super(name);
        this.width = width;
        this.height = height;
    }

    @Override
    public double getArea() {
        return width * height;
    }

    @Override
    public double getPerimeter() {
        return 2 * (width + height);
    }

    @Override
    protected void validate() {
        if (width <= 0 || height <= 0) {
            throw new IllegalArgumentException("Dimensions must be positive");
        }
    }

    // Still abstract - concrete classes must implement
    @Override
    protected abstract void doProcess();
}

public class Rectangle extends AbstractRectangle {
    public Rectangle(double width, double height) {
        super("Rectangle", width, height);
    }

    @Override
    protected void doProcess() {
        System.out.println("Processing rectangle: " + width + "x" + height);
    }
}

public class Square extends AbstractRectangle {
    public Square(double side) {
        super("Square", side, side);
    }

    @Override
    protected void doProcess() {
        System.out.println("Processing square: " + width + "x" + width);
    }

    public double getSide() {
        return width;
    }
}
""",
    )

    run_updater(java_advanced_oop_project, mock_ingestor, skip_if_missing="java")

    all_calls = mock_ingestor.ensure_node_batch.call_args_list
    class_calls = [call for call in all_calls if call[0][0] == NodeType.CLASS]

    created_classes = get_qualified_names(class_calls)

    project_name = java_advanced_oop_project.name
    expected_classes = {
        f"{project_name}.src.main.java.com.example.AbstractClasses.AbstractShape",
        f"{project_name}.src.main.java.com.example.AbstractClasses.AbstractRectangle",
        f"{project_name}.src.main.java.com.example.AbstractClasses.Rectangle",
        f"{project_name}.src.main.java.com.example.AbstractClasses.Square",
    }

    assert expected_classes <= created_classes


def test_method_overloading_variations(
    java_advanced_oop_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    """Test parsing of complex method overloading scenarios."""
    test_file = (
        java_advanced_oop_project
        / "src"
        / "main"
        / "java"
        / "com"
        / "example"
        / "MethodOverloading.java"
    )
    test_file.write_text(
        encoding="utf-8",
        data="""
package com.example;

import java.util.*;

public class MethodOverloading {

    // Basic overloading by parameter count
    public void process() {
        System.out.println("No parameters");
    }

    public void process(String value) {
        System.out.println("String: " + value);
    }

    public void process(String value, int count) {
        System.out.println("String and int: " + value + ", " + count);
    }

    // Overloading by parameter types
    public void process(int value) {
        System.out.println("int: " + value);
    }

    public void process(double value) {
        System.out.println("double: " + value);
    }

    public void process(Integer value) {
        System.out.println("Integer: " + value);
    }

    // Overloading with arrays vs varargs
    public void process(String[] values) {
        System.out.println("String array: " + Arrays.toString(values));
    }

    public void process(String... values) {
        System.out.println("String varargs: " + Arrays.toString(values));
    }

    // Generic method overloading
    public <T> void process(List<T> list) {
        System.out.println("Generic list: " + list);
    }

    public void process(List<String> list) {
        System.out.println("String list: " + list);
    }

    // Overloading with different generic bounds
    public <T extends Number> void calculate(T value) {
        System.out.println("Number: " + value);
    }

    public <T extends Comparable<T>> void calculate(T value, T other) {
        System.out.println("Comparable: " + value + " vs " + other);
    }

    // Overloading constructors
    public MethodOverloading() {
        this("default");
    }

    public MethodOverloading(String name) {
        this(name, 0);
    }

    public MethodOverloading(String name, int value) {
        System.out.println("Constructor: " + name + ", " + value);
    }

    public MethodOverloading(int value, String name) {
        System.out.println("Constructor (reversed): " + value + ", " + name);
    }
}
""",
    )

    run_updater(java_advanced_oop_project, mock_ingestor, skip_if_missing="java")

    all_calls = mock_ingestor.ensure_node_batch.call_args_list
    method_calls = [call for call in all_calls if call[0][0] == NodeType.METHOD]

    created_methods = get_qualified_names(method_calls)

    process_methods = [qn for qn in created_methods if ".process" in qn]
    calculate_methods = [qn for qn in created_methods if ".calculate" in qn]
    constructor_methods = [qn for qn in created_methods if ".MethodOverloading" in qn]

    assert len(process_methods) >= 3
    assert len(calculate_methods) >= 1
    assert len(constructor_methods) >= 3


def test_diamond_problem_resolution(
    java_advanced_oop_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    """Test parsing of diamond problem scenarios with default methods."""
    test_file = (
        java_advanced_oop_project
        / "src"
        / "main"
        / "java"
        / "com"
        / "example"
        / "DiamondProblem.java"
    )
    test_file.write_text(
        encoding="utf-8",
        data="""
package com.example;

interface A {
    default void method() {
        System.out.println("A.method()");
    }

    void abstractMethod();
}

interface B extends A {
    @Override
    default void method() {
        System.out.println("B.method()");
    }

    default void methodB() {
        System.out.println("B.methodB()");
    }
}

interface C extends A {
    @Override
    default void method() {
        System.out.println("C.method()");
    }

    default void methodC() {
        System.out.println("C.methodC()");
    }
}

// Diamond problem: D extends both B and C
interface D extends B, C {
    @Override
    default void method() {
        System.out.println("D.method() - resolving conflict");
        B.super.method();  // Explicitly calling B's version
        C.super.method();  // Explicitly calling C's version
    }
}

public class DiamondImplementation implements D {
    @Override
    public void abstractMethod() {
        System.out.println("DiamondImplementation.abstractMethod()");
    }

    // Inherits conflicting default methods, resolved by D
    // Can optionally override the resolution
    @Override
    public void method() {
        System.out.println("DiamondImplementation.method()");
        D.super.method();  // Call interface's resolution
    }
}

// More complex diamond with additional conflicts
interface Flyable {
    default void move() {
        System.out.println("Flying");
    }

    default String getMovementType() {
        return "fly";
    }
}

interface Swimmable {
    default void move() {
        System.out.println("Swimming");
    }

    default String getMovementType() {
        return "swim";
    }
}

interface Amphibious extends Flyable, Swimmable {
    @Override
    default void move() {
        System.out.println("Can both fly and swim");
    }

    @Override
    default String getMovementType() {
        return "amphibious";
    }

    default void demonstrateMovement() {
        System.out.println("Flying: ");
        Flyable.super.move();
        System.out.println("Swimming: ");
        Swimmable.super.move();
    }
}

public class Duck implements Amphibious {
    @Override
    public void move() {
        System.out.println("Duck is moving");
        Amphibious.super.move();
    }
}
""",
    )

    run_updater(java_advanced_oop_project, mock_ingestor, skip_if_missing="java")

    all_calls = mock_ingestor.ensure_node_batch.call_args_list
    interface_calls = [call for call in all_calls if call[0][0] == NodeType.INTERFACE]
    class_calls = [call for call in all_calls if call[0][0] == NodeType.CLASS]

    created_interfaces = get_qualified_names(interface_calls)
    created_classes = get_qualified_names(class_calls)

    project_name = java_advanced_oop_project.name
    expected_interfaces = {
        f"{project_name}.src.main.java.com.example.DiamondProblem.A",
        f"{project_name}.src.main.java.com.example.DiamondProblem.B",
        f"{project_name}.src.main.java.com.example.DiamondProblem.C",
        f"{project_name}.src.main.java.com.example.DiamondProblem.D",
        f"{project_name}.src.main.java.com.example.DiamondProblem.Flyable",
        f"{project_name}.src.main.java.com.example.DiamondProblem.Swimmable",
        f"{project_name}.src.main.java.com.example.DiamondProblem.Amphibious",
    }
    expected_classes = {
        f"{project_name}.src.main.java.com.example.DiamondProblem.DiamondImplementation",
        f"{project_name}.src.main.java.com.example.DiamondProblem.Duck",
    }

    assert expected_interfaces <= created_interfaces
    assert expected_classes <= created_classes
