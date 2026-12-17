# Java implicitly imports java.lang, so `extends Exception` or
# `implements Runnable` names a POSITIVELY external base with no import
# statement to map it. The deferred-inherits resolver used to emit nothing
# for these, losing real inheritance knowledge. Mirroring the JS global
# rule (Error -> builtin.Error), a bare base in the java.lang table now
# emits onto an ExternalModule node (java.lang.Exception), reusing the
# JAVA_LANG_PREFIX machinery the receiver type resolver already has.
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import get_relationships, run_updater

EXCEPTIONS_JAVA = """
package errors;

public class CustomException extends Exception {
    public CustomException(String message) {
        super(message);
    }
}
"""

TASK_JAVA = """
package work;

public class Task implements Runnable, Comparable<Task> {
    public void run() {}

    public int compareTo(Task other) {
        return 0;
    }
}
"""

UNKNOWN_BASE_JAVA = """
package widgets;

public class FancyWidget extends Widget {
    public int size() { return 1; }
}
"""


def _pairs(mock_ingestor: MagicMock, rel_type: cs.RelationshipType) -> set[tuple]:
    return {
        (call.args[0][2], str(call.args[2][0]), call.args[2][2])
        for call in get_relationships(mock_ingestor, rel_type.value)
    }


def _node_keys(mock_ingestor: MagicMock) -> set[tuple[str, str]]:
    return {
        (str(c.args[0]), c.args[1].get("qualified_name"))
        for c in mock_ingestor.ensure_node_batch.call_args_list
    }


def test_java_lang_and_unknown_bare_bases_emit_external_edges(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "CustomException.java").write_text(EXCEPTIONS_JAVA)
    (temp_repo / "Task.java").write_text(TASK_JAVA)
    (temp_repo / "FancyWidget.java").write_text(UNKNOWN_BASE_JAVA)
    run_updater(temp_repo, mock_ingestor, skip_if_missing="java")

    project = temp_repo.name
    inherits = _pairs(mock_ingestor, cs.RelationshipType.INHERITS)
    implements = _pairs(mock_ingestor, cs.RelationshipType.IMPLEMENTS)
    ext = cs.NodeLabel.EXTERNAL_MODULE.value

    assert (
        f"{project}.CustomException.CustomException",
        ext,
        f"{cs.JAVA_LANG_PREFIX}Exception",
    ) in inherits, inherits
    assert (ext, f"{cs.JAVA_LANG_PREFIX}Exception") in _node_keys(mock_ingestor)

    for iface in ("Runnable", "Comparable"):
        assert (
            f"{project}.Task.Task",
            ext,
            f"{cs.JAVA_LANG_PREFIX}{iface}",
        ) in implements, implements

    assert (f"{project}.FancyWidget.FancyWidget", ext, "Widget") in inherits, inherits
