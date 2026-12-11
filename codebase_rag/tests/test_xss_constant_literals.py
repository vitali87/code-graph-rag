# Issue #2533: the innerhtml_xss and document_write security rules fired on any
# right-hand side, so clearing an element (`el.innerHTML = ''`) or writing fixed
# markup produced SecurityIssue nodes that cannot inject anything. On fastapi's
# termynal.js four of five hits were constant strings, burying the one real
# interpolated sink. Constant string literals and substitution-free template
# strings must stay clean; anything that can carry data must still be flagged.
from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.analyzers import FindingAnalyzer
from codebase_rag.capture import resolve_capture

INNERHTML_XSS = "innerhtml_xss"
DOCUMENT_WRITE = "document_write"

# One extension per distinct JS/TS/TSX grammar YAML.
_EXTENSIONS = [".js", ".ts", ".tsx"]

# Lines 86/134/139/154/228 of fastapi docs/en/docs/js/termynal.js, condensed.
TERMYNAL_JS = (
    "this.container.innerHTML = '';\n"
    "this.container.innerHTML = '';\n"
    'restart.innerHTML = "restart ↻";\n'
    'finish.innerHTML = "fast →";\n'
    "div.innerHTML = `<span ${this._attributes(line)}>${line.value || ''}</span>`;\n"
)

CONSTANT_INNERHTML = (
    "a.innerHTML = '';\n"
    'b.innerHTML = "<b>fixed</b>";\n'
    "c.innerHTML = `<i>no substitution</i>`;\n"
    "d.innerHTML += '<br>';\n"
    'e.outerHTML = "<hr>";\n'
    "f.outerHTML += ``;\n"
)

DATA_INNERHTML = (
    "a.innerHTML = userInput;\n"
    "b.innerHTML = `<b>${name}</b>`;\n"
    "c.innerHTML = '<b>' + name + '</b>';\n"
    "d.innerHTML += row;\n"
    "e.outerHTML = render(model);\n"
    "f.outerHTML += `${tail}`;\n"
    "g.textContent = userInput;\n"
)

CONSTANT_DOCUMENT_WRITE = (
    'document.write("<p>static</p>");\n'
    "document.write('<p>a</p>', \"<p>b</p>\");\n"
    "document.write(`<p>plain template</p>`);\n"
)

DATA_DOCUMENT_WRITE = (
    "document.write(userInput);\n"
    'document.write("<p>", userInput);\n'
    "document.write(`<p>${userInput}</p>`);\n"
    "document.write(...parts);\n"
    "document.write('<p>' + userInput);\n"
)


def _hit_lines(tmp_path: Path, ext: str, src: str, rule_id: str) -> list[int]:
    f = tmp_path / f"probe{ext}"
    f.write_text(src, encoding="utf-8")
    nodes: list[dict] = []

    class _Ingestor:
        def ensure_node_batch(self, label, props) -> None:
            nodes.append(props)

        def ensure_relationship_batch(self, src, rel, dst) -> None:
            pass

    FindingAnalyzer(_Ingestor(), tmp_path, resolve_capture(["+findings"])).analyze(
        {"probe": f}
    )
    return sorted(p[cs.KEY_START_LINE] for p in nodes if p[cs.KEY_NAME] == rule_id)


@pytest.mark.parametrize("ext", _EXTENSIONS)
def test_constant_html_sinks_not_flagged(tmp_path: Path, ext: str) -> None:
    # Only the interpolated template on line 5 of termynal.js can carry data;
    # constant innerHTML/outerHTML and document.write literals stay clean.
    assert _hit_lines(tmp_path, ext, TERMYNAL_JS, INNERHTML_XSS) == [5]
    assert _hit_lines(tmp_path, ext, CONSTANT_INNERHTML, INNERHTML_XSS) == []
    assert _hit_lines(tmp_path, ext, CONSTANT_DOCUMENT_WRITE, DOCUMENT_WRITE) == []


@pytest.mark.parametrize("ext", _EXTENSIONS)
def test_data_sinks_and_eval_still_flagged(tmp_path: Path, ext: str) -> None:
    # Identifiers, interpolated templates, concatenation, calls, and spreads stay
    # flagged (textContent on line 7 stays clean); eval of a constant string stays flagged.
    assert _hit_lines(tmp_path, ext, DATA_INNERHTML, INNERHTML_XSS) == [
        1,
        2,
        3,
        4,
        5,
        6,
    ]
    assert _hit_lines(tmp_path, ext, DATA_DOCUMENT_WRITE, DOCUMENT_WRITE) == [
        1,
        2,
        3,
        4,
        5,
    ]
    assert _hit_lines(tmp_path, ext, 'eval("1 + 1");\n', "eval_use") == [1]
