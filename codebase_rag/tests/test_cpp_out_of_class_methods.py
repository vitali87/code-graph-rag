from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.constants import SEPARATOR_DOT
from codebase_rag.tests.conftest import get_nodes, run_updater


@pytest.fixture
def cpp_out_of_class_project(temp_repo: Path) -> Path:
    project_path = temp_repo / "cpp_out_of_class_test"
    project_path.mkdir()
    (project_path / "src").mkdir()
    return project_path


def _get_method_names(mock_ingestor: MagicMock, class_name: str) -> set[str]:
    method_calls = get_nodes(mock_ingestor, "Method")
    method_names = set()
    for call in method_calls:
        qn = call[0][1].get("qualified_name", "")
        # Use precise matching to avoid "Resource" matching "AnotherResource"
        parts = qn.split(SEPARATOR_DOT)
        if class_name in parts:
            name_part = parts[-1]
            method_names.add(name_part)
    return method_names


def test_simple_out_of_class_method_definitions(
    cpp_out_of_class_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    test_file = cpp_out_of_class_project / "calculator.cpp"
    test_file.write_text(
        encoding="utf-8",
        data="""
class Calculator {
public:
    int add(int a, int b);
    int subtract(int a, int b);
    int multiply(int a, int b);
    double divide(int a, int b);
};

int Calculator::add(int a, int b) {
    return a + b;
}

int Calculator::subtract(int a, int b) {
    return a - b;
}

int Calculator::multiply(int a, int b) {
    return a * b;
}

double Calculator::divide(int a, int b) {
    if (b == 0) return 0;
    return static_cast<double>(a) / b;
}

void useCalculator() {
    Calculator calc;
    int sum = calc.add(5, 3);
    int diff = calc.subtract(10, 4);
    int product = calc.multiply(6, 7);
    double quotient = calc.divide(15, 3);
}
""",
    )

    run_updater(cpp_out_of_class_project, mock_ingestor)

    method_names = _get_method_names(mock_ingestor, "Calculator")

    assert "add" in method_names, f"Expected 'add' in method names, got: {method_names}"
    assert "subtract" in method_names, "Expected 'subtract' in method names"
    assert "multiply" in method_names, "Expected 'multiply' in method names"
    assert "divide" in method_names, "Expected 'divide' in method names"


def test_nested_namespace_out_of_class_methods(
    cpp_out_of_class_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    test_file = cpp_out_of_class_project / "nested_namespace.cpp"
    test_file.write_text(
        encoding="utf-8",
        data="""
namespace Outer {
namespace Inner {

class MyClass {
public:
    void method1();
    int method2(int x);
    static void staticMethod();
};

void MyClass::method1() {
    // Implementation
}

int MyClass::method2(int x) {
    return x * 2;
}

void MyClass::staticMethod() {
    // Static implementation
}

} // namespace Inner
} // namespace Outer

void useNestedClass() {
    Outer::Inner::MyClass obj;
    obj.method1();
    int result = obj.method2(42);
    Outer::Inner::MyClass::staticMethod();
}
""",
    )

    run_updater(cpp_out_of_class_project, mock_ingestor)

    method_names = _get_method_names(mock_ingestor, "MyClass")

    assert "method1" in method_names, (
        f"Expected 'method1' in method names, got: {method_names}"
    )
    assert "method2" in method_names, "Expected 'method2' in method names"
    assert "staticMethod" in method_names, "Expected 'staticMethod' in method names"


def test_out_of_class_constructor_destructor(
    cpp_out_of_class_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    test_file = cpp_out_of_class_project / "ctor_dtor.cpp"
    test_file.write_text(
        encoding="utf-8",
        data="""
class Resource {
public:
    Resource();
    Resource(int size);
    Resource(const Resource& other);
    ~Resource();

    void allocate(int size);
    void deallocate();

private:
    int* data_;
    int size_;
};

Resource::Resource() : data_(nullptr), size_(0) {}

Resource::Resource(int size) : size_(size) {
    data_ = new int[size];
}

Resource::Resource(const Resource& other) : size_(other.size_) {
    data_ = new int[size_];
    for (int i = 0; i < size_; ++i) {
        data_[i] = other.data_[i];
    }
}

Resource::~Resource() {
    delete[] data_;
}

void Resource::allocate(int size) {
    delete[] data_;
    size_ = size;
    data_ = new int[size];
}

void Resource::deallocate() {
    delete[] data_;
    data_ = nullptr;
    size_ = 0;
}

void useResource() {
    Resource r1;
    Resource r2(100);
    Resource r3(r2);
    r1.allocate(50);
    r1.deallocate();
}
""",
    )

    run_updater(cpp_out_of_class_project, mock_ingestor)

    method_names = _get_method_names(mock_ingestor, "Resource")

    assert "Resource" in method_names, (
        f"Expected constructor 'Resource', got: {method_names}"
    )
    assert "~Resource" in method_names, (
        f"Expected destructor '~Resource', got: {method_names}"
    )
    assert "allocate" in method_names, "Expected 'allocate' in method names"
    assert "deallocate" in method_names, "Expected 'deallocate' in method names"


def test_template_out_of_class_methods(
    cpp_out_of_class_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    test_file = cpp_out_of_class_project / "template_methods.cpp"
    test_file.write_text(
        encoding="utf-8",
        data="""
template<typename T>
class Container {
public:
    void add(const T& item);
    T get(int index) const;
    int size() const;

private:
    T* items_;
    int size_;
    int capacity_;
};

template<typename T>
void Container<T>::add(const T& item) {
    // Implementation
}

template<typename T>
T Container<T>::get(int index) const {
    return items_[index];
}

template<typename T>
int Container<T>::size() const {
    return size_;
}

void useContainer() {
    Container<int> intContainer;
    intContainer.add(42);
    int val = intContainer.get(0);
    int sz = intContainer.size();

    Container<double> doubleContainer;
    doubleContainer.add(3.14);
}
""",
    )

    run_updater(cpp_out_of_class_project, mock_ingestor)

    method_names = _get_method_names(mock_ingestor, "Container")

    assert len(method_names) >= 3, f"Expected at least 3 methods, got: {method_names}"
