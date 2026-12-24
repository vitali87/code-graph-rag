# Issue #2614: a conditional member initialiser (`#if !defined(NDEBUG)
# begin_(iov), #endif`, snappy's SnappyIOVecWriter) sits where the grammar
# allows no directive. tree-sitter-cpp opens a preproc_if inside the class
# body that pairs with no `#endif`, so the class swallows the rest of the
# file: later classes nest under it, free functions become its Methods, the
# constructor vanishes behind a phantom `limit_` Method and the enclosing
# namespace drops out of every qualified name.


from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from tree_sitter import Parser

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import (
    get_nodes,
    get_qualified_names,
    run_updater,
)

_WRITER = """\
#include <cstddef>
struct iovec { void* iov_base; size_t iov_len; };

namespace ns {
static const int kMaxTag = 5;

class Writer {
 private:
  const struct iovec* end_;
  const struct iovec* begin_;
  size_t limit_;
  size_t remaining_;
 public:
  inline Writer(const struct iovec* iov, size_t iov_count)
      : end_(iov + iov_count),
#if !defined(NDEBUG)
        begin_(iov),
#endif
        limit_(-1) {
  }

  inline bool TryFastAppend(const char* ip, size_t available, size_t len,
                            char**) {
    if (len <= 16 && available >= 16 + kMaxTag && limit_ >= 16 &&
        remaining_ >= 16) {
      if (end_ != begin_) {
        return true;
      }
    }
    return false;
  }

  inline void Flush() {}

};

class Reader {
 public:
  int Get() { return 1; }
};

int Compress(const struct iovec* iov, size_t n) {
  Writer w(iov, n);
  w.Flush();
  return Reader().Get();
}

}  // namespace ns
"""


def _write(root: Path, name: str, source: str) -> None:
    root.mkdir()
    (root / name).write_text(source, encoding="utf-8")


def _start_lines(mock_ingestor: MagicMock, label: str) -> dict[str, int]:
    return {
        c[0][1][cs.KEY_QUALIFIED_NAME]: c[0][1][cs.KEY_START_LINE]
        for c in get_nodes(mock_ingestor, label)
    }


def test_later_definitions_stay_out_of_the_class(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    root = temp_repo / "snap"
    _write(root, "writer.cc", _WRITER)
    run_updater(root, mock_ingestor, skip_if_missing="cpp")

    classes = get_qualified_names(get_nodes(mock_ingestor, cs.NodeLabel.CLASS))
    functions = _start_lines(mock_ingestor, cs.NodeLabel.FUNCTION)
    methods = get_qualified_names(get_nodes(mock_ingestor, cs.NodeLabel.METHOD))

    # the free function after the class is a module Function inside ns, at
    # its real line, never a Method of Writer
    assert functions.get("snap.writer.ns.Compress") == 42, sorted(functions)
    assert not any(q.endswith("Writer.Compress") for q in methods), sorted(methods)

    # the next top-level class is a sibling of Writer, not nested in it
    assert "snap.writer.ns.Reader" in classes, sorted(classes)
    assert "snap.writer.ns.Reader.Get" in methods, sorted(methods)
    assert not any(".Writer.Reader" in q for q in classes | methods), sorted(
        classes | methods
    )

    # the namespace survives in the qualified names
    assert "snap.writer.ns.Writer" in classes, sorted(classes)
    assert "snap.writer.ns.Writer.Flush" in methods, sorted(methods)
    assert "snap.writer.ns.Writer.TryFastAppend" in methods, sorted(methods)


def test_constructor_registers_without_phantom_member(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    root = temp_repo / "ctor"
    _write(root, "writer.cc", _WRITER)
    run_updater(root, mock_ingestor, skip_if_missing="cpp")

    methods = _start_lines(mock_ingestor, cs.NodeLabel.METHOD)
    assert methods.get("ctor.writer.ns.Writer.Writer") == 14, sorted(methods)
    # the trailing initialiser `limit_(-1) {}` is not a method declaration
    functions = _start_lines(mock_ingestor, cs.NodeLabel.FUNCTION)
    assert not any(q.endswith(".limit_") for q in {*methods, *functions}), sorted(
        {*methods, *functions}
    )


def test_out_of_line_constructor_keeps_its_node(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # the same initialiser on an out-of-line definition: the scope survives,
    # but the open preproc_if swallows the constructor and every later
    # definition
    source = """\
namespace ns {
class Writer {
 public:
  Writer(int iov);
  void Flush();
 private:
  int end_;
  int begin_;
  int limit_;
};

Writer::Writer(int iov)
    : end_(iov),
#if !defined(NDEBUG)
      begin_(iov),
#endif
      limit_(-1) {
}

void Writer::Flush() {}
}
"""
    root = temp_repo / "ool"
    _write(root, "writer.cc", source)
    run_updater(root, mock_ingestor, skip_if_missing="cpp")

    methods = _start_lines(mock_ingestor, cs.NodeLabel.METHOD)
    functions = get_qualified_names(get_nodes(mock_ingestor, cs.NodeLabel.FUNCTION))
    # the declarations in the class register too; the definitions, written
    # last, must not be lost
    assert methods.get("ool.writer.ns.Writer.Writer") == 12, methods
    assert methods.get("ool.writer.ns.Writer.Flush") == 20, methods
    assert not any(q.endswith(".limit_") for q in {*methods, *functions}), sorted(
        {*methods, *functions}
    )


_MIXED = """\
namespace ns {
int MakeFast() { return 1; }
int MakeSlow() { return 2; }

class Writer {
  int end_;
  int begin_;
 public:
  Writer(int iov)
      : end_(iov),
#ifdef FOO
        begin_(iov)
#else
        begin_(0)
#endif
  {
  }
  void Flush() {}
};

class Reader {
  int a_;
  int b_;
  int c_;
 public:
  Reader()
      : a_(0),
#ifdef FAST
        b_(MakeFast()),
#else
        b_(MakeSlow()),
#endif
        c_(0) {
  }
  int Get() { return b_; }
};

int Compress(int n) { Writer w(n); w.Flush(); return Reader().Get(); }
}
"""


def test_fallback_blanks_only_the_conditional_that_needs_it() -> None:
    from codebase_rag.parsers.cpp.preproc_recovery import (
        _retry_without_list_directives,
    )

    source = _MIXED.encode()
    cpp = _parser("cpp")
    tree, recovered = _retry_without_list_directives(cpp, cpp.parse(source), source)

    assert not tree.root_node.has_error
    assert b"b_(MakeFast())" in recovered
    assert b"b_(MakeSlow())" in recovered
    assert b"begin_(iov)" in recovered
    assert b"begin_(0)" not in recovered
    assert b"#ifdef" not in recovered
    assert b"#else" not in recovered


def _parser(language: str) -> Parser:
    from codebase_rag.parser_loader import load_parsers

    parsers, _ = load_parsers()
    if language not in parsers:
        pytest.skip(f"{language} parser not available")
    return parsers[language]


def test_c_parameter_list_directive_recovers() -> None:
    from codebase_rag.parsers.cpp.preproc_recovery import (
        parse_with_preproc_recovery,
    )

    source = (
        b"static int call(int x,\n#ifdef EXTRA\n                int y,\n#endif\n"
        b"                int z) {\n  return x;\n}\n"
        b"int after(void) { return call(1, 2); }\n"
    )
    c_parser = _parser("c")
    assert c_parser.parse(source).root_node.has_error
    tree = parse_with_preproc_recovery(c_parser, source, cs.SupportedLanguage.C)
    assert not tree.root_node.has_error
