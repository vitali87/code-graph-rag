from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from codebase_rag.constants import SEPARATOR_DOT
from codebase_rag.tests.conftest import get_nodes, run_updater

if TYPE_CHECKING:
    from unittest.mock import MagicMock

    from codebase_rag.types_defs import PropertyDict


def _get_line_span(props: PropertyDict) -> int:
    start = props.get("start_line", 0)
    end = props.get("end_line", 0)
    if not isinstance(start, int) or not isinstance(end, int):
        return 0
    return end - start


def _select_definition_props(candidates: list[PropertyDict]) -> PropertyDict | None:
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    return max(candidates, key=_get_line_span)


def _get_method_props(
    mock_ingestor: MagicMock, class_name: str, method_name: str
) -> PropertyDict | None:
    method_calls = get_nodes(mock_ingestor, "Method")
    candidates: list[PropertyDict] = []
    for call in method_calls:
        props = call[0][1]
        qn = props.get("qualified_name", "")
        if not isinstance(qn, str):
            continue
        parts = qn.split(SEPARATOR_DOT)
        if class_name in parts and parts[-1] == method_name:
            candidates.append(props)
    return _select_definition_props(candidates)


@pytest.fixture
def cpp_line_numbers_project(temp_repo: Path) -> Path:
    project_path = temp_repo / "cpp_line_numbers_test"
    project_path.mkdir()
    return project_path


class TestIssue194OutOfClassLineNumbers:
    def test_simple_out_of_class_method_has_definition_line_numbers(
        self,
        cpp_line_numbers_project: Path,
        mock_ingestor: MagicMock,
    ) -> None:
        test_file = cpp_line_numbers_project / "simple.cpp"
        test_file.write_text(
            encoding="utf-8",
            data="""\
class QCMakeCacheView {
public:
    bool setSearchFilter(QString const& s);
};

bool QCMakeCacheView::setSearchFilter(QString const& s)
{
    return true;
}
""",
        )

        run_updater(cpp_line_numbers_project, mock_ingestor)

        props = _get_method_props(mock_ingestor, "QCMakeCacheView", "setSearchFilter")

        assert props is not None, "Method should exist"
        assert props["start_line"] == 6, (
            f"Expected start_line=6 (definition), got {props['start_line']}"
        )
        assert props["end_line"] == 9, (
            f"Expected end_line=9 (definition), got {props['end_line']}"
        )

    def test_constructor_out_of_class_has_definition_line_numbers(
        self,
        cpp_line_numbers_project: Path,
        mock_ingestor: MagicMock,
    ) -> None:
        test_file = cpp_line_numbers_project / "constructor.cpp"
        test_file.write_text(
            encoding="utf-8",
            data="""\
class MyClass {
public:
    MyClass(int value);
private:
    int value_;
};

MyClass::MyClass(int value) : value_(value) {
    // constructor body
}
""",
        )

        run_updater(cpp_line_numbers_project, mock_ingestor)

        props = _get_method_props(mock_ingestor, "MyClass", "MyClass")

        assert props is not None, "Constructor should exist"
        assert props["start_line"] == 8, (
            f"Expected start_line=8 (definition), got {props['start_line']}"
        )
        assert props["end_line"] == 10, (
            f"Expected end_line=10 (definition), got {props['end_line']}"
        )


class TestTemplateOutOfClassLineNumbers:
    def test_template_method_has_definition_line_numbers(
        self,
        cpp_line_numbers_project: Path,
        mock_ingestor: MagicMock,
    ) -> None:
        test_file = cpp_line_numbers_project / "template.cpp"
        test_file.write_text(
            encoding="utf-8",
            data="""\
template<typename T>
class Container {
public:
    void add(const T& item);
    T get(int index) const;
};

template<typename T>
void Container<T>::add(const T& item) {
    // add implementation
}

template<typename T>
T Container<T>::get(int index) const {
    return T();
}
""",
        )

        run_updater(cpp_line_numbers_project, mock_ingestor)

        add_props = _get_method_props(mock_ingestor, "Container", "add")
        get_props = _get_method_props(mock_ingestor, "Container", "get")

        assert add_props is not None, "add method should exist"
        assert add_props["start_line"] == 8, (
            f"Expected start_line=8, got {add_props['start_line']}"
        )
        assert add_props["end_line"] == 11, (
            f"Expected end_line=11, got {add_props['end_line']}"
        )

        assert get_props is not None, "get method should exist"
        assert get_props["start_line"] == 13, (
            f"Expected start_line=13, got {get_props['start_line']}"
        )
        assert get_props["end_line"] == 16, (
            f"Expected end_line=16, got {get_props['end_line']}"
        )


class TestInlineMethodLineNumbers:
    def test_inline_method_has_correct_line_numbers(
        self,
        cpp_line_numbers_project: Path,
        mock_ingestor: MagicMock,
    ) -> None:
        test_file = cpp_line_numbers_project / "inline.cpp"
        test_file.write_text(
            encoding="utf-8",
            data="""\
class Simple {
public:
    int getValue() const { return value_; }
    void setValue(int v) { value_ = v; }
private:
    int value_;
};
""",
        )

        run_updater(cpp_line_numbers_project, mock_ingestor)

        get_props = _get_method_props(mock_ingestor, "Simple", "getValue")
        set_props = _get_method_props(mock_ingestor, "Simple", "setValue")

        assert get_props is not None
        assert get_props["start_line"] == 3
        assert get_props["end_line"] == 3

        assert set_props is not None
        assert set_props["start_line"] == 4
        assert set_props["end_line"] == 4


class TestNamespacedClassOutOfClassLineNumbers:
    def test_namespaced_class_method_has_definition_line_numbers(
        self,
        cpp_line_numbers_project: Path,
        mock_ingestor: MagicMock,
    ) -> None:
        test_file = cpp_line_numbers_project / "namespaced.cpp"
        test_file.write_text(
            encoding="utf-8",
            data="""\
namespace MyNamespace {

class MyClass {
public:
    void method();
};

void MyClass::method() {
    // implementation
}

}
""",
        )

        run_updater(cpp_line_numbers_project, mock_ingestor)

        props = _get_method_props(mock_ingestor, "MyClass", "method")

        assert props is not None
        assert props["start_line"] == 8
        assert props["end_line"] == 10


class TestDeclarationOnlyMethods:
    def test_declaration_only_methods_have_declaration_line_numbers(
        self,
        cpp_line_numbers_project: Path,
        mock_ingestor: MagicMock,
    ) -> None:
        test_file = cpp_line_numbers_project / "declaration_only.cpp"
        test_file.write_text(
            encoding="utf-8",
            data="""\
class HeaderOnlyClass {
public:
    void method1();
    int method2(int x);
    void method3(const std::string& s);
};
""",
        )

        run_updater(cpp_line_numbers_project, mock_ingestor)

        method1_props = _get_method_props(mock_ingestor, "HeaderOnlyClass", "method1")
        method2_props = _get_method_props(mock_ingestor, "HeaderOnlyClass", "method2")
        method3_props = _get_method_props(mock_ingestor, "HeaderOnlyClass", "method3")

        assert method1_props is not None
        assert method1_props["start_line"] == 3
        assert method1_props["end_line"] == 3

        assert method2_props is not None
        assert method2_props["start_line"] == 4
        assert method2_props["end_line"] == 4

        assert method3_props is not None
        assert method3_props["start_line"] == 5
        assert method3_props["end_line"] == 5
