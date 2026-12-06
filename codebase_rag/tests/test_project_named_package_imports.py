# When the repo directory and its top-level package share a name (a django
# clone is django/django/..., celery is celery/celery/...), a written
# absolute import like `from django.http import HttpRequest` collides with
# the project prefix: the import processor trusted the written path as an
# already-qualified qn and returned it as-is, while every real node lives
# under the DOUBLED prefix (django.django.http.request.HttpRequest). Every
# absolute import in such a repo mapped to a nonexistent qn, severing
# INHERITS (and with it OVERRIDES dispatch revival: django's
# ASGIRequest._get_scheme, BaseUserCreationForm._post_clean,
# ArrayField._choices_is_value all reported dead). The as-is reading is
# only correct when NO project-named top-level directory exists (flat
# layout where the repo root doubles as the installed package).
from __future__ import annotations

import errno
import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.import_processor import ImportProcessor
from codebase_rag.tests.conftest import (
    get_node_names,
    get_nodes,
    get_relationships,
    run_updater,
)

REQUEST_PY = """class HttpRequest:
    @property
    def scheme(self):
        return self._get_scheme()

    def _get_scheme(self):
        return "http"
"""

ASGI_PY = """from pkgrepo.http import HttpRequest


class ASGIRequest(HttpRequest):
    def _get_scheme(self):
        return super()._get_scheme()
"""

FORMS_MODELS_PY = """class BaseModelForm:
    def _post_clean(self):
        return 1


class ModelForm(BaseModelForm):
    pass
"""

AUTH_FORMS_PY = """from pkgrepo import forms


class BaseUserCreationForm(forms.ModelForm):
    def _post_clean(self):
        return 2
"""


def _edges(mock_ingestor: MagicMock, rel_type: str) -> set[tuple[str, str]]:
    return {
        (c.args[0][2], c.args[2][2]) for c in get_relationships(mock_ingestor, rel_type)
    }


def _build(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    project = temp_repo / "pkgrepo"
    pkg = project / "pkgrepo"
    (pkg / "http").mkdir(parents=True)
    (pkg / "forms").mkdir()
    (pkg / "auth").mkdir()
    (project / "docs").mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "http" / "__init__.py").write_text(
        "from pkgrepo.http.request import HttpRequest\n", encoding="utf-8"
    )
    (pkg / "http" / "request.py").write_text(REQUEST_PY, encoding="utf-8")
    (pkg / "asgi.py").write_text(ASGI_PY, encoding="utf-8")
    (pkg / "forms" / "__init__.py").write_text(
        "from pkgrepo.forms.models import *  # noqa: F403\n", encoding="utf-8"
    )
    (pkg / "forms" / "models.py").write_text(FORMS_MODELS_PY, encoding="utf-8")
    (pkg / "auth" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "auth" / "forms.py").write_text(AUTH_FORMS_PY, encoding="utf-8")
    run_updater(project, mock_ingestor, skip_if_missing="python")


def test_bare_name_base_imported_through_package_reexport_resolves(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `from pkgrepo.http import HttpRequest` + `class ASGIRequest(HttpRequest)`
    # must land on the class behind the package __init__'s explicit re-export.
    _build(temp_repo, mock_ingestor)

    assert (
        "pkgrepo.pkgrepo.asgi.ASGIRequest",
        "pkgrepo.pkgrepo.http.request.HttpRequest",
    ) in _edges(mock_ingestor, "INHERITS")


def test_override_through_collided_import_is_recorded(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _build(temp_repo, mock_ingestor)

    assert (
        "pkgrepo.pkgrepo.asgi.ASGIRequest._get_scheme",
        "pkgrepo.pkgrepo.http.request.HttpRequest._get_scheme",
    ) in _edges(mock_ingestor, "OVERRIDES")


def test_package_attribute_base_through_collided_import_resolves(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `from pkgrepo import forms` + `forms.ModelForm`: the #688 star-reexport
    # machinery only fires once the import maps to the project-prefixed
    # package qn instead of the written path.
    _build(temp_repo, mock_ingestor)

    assert (
        "pkgrepo.pkgrepo.auth.forms.BaseUserCreationForm",
        "pkgrepo.pkgrepo.forms.models.ModelForm",
    ) in _edges(mock_ingestor, "INHERITS")
    assert (
        "pkgrepo.pkgrepo.auth.forms.BaseUserCreationForm._post_clean",
        "pkgrepo.pkgrepo.forms.models.BaseModelForm._post_clean",
    ) in _edges(mock_ingestor, "OVERRIDES")


def test_flat_layout_self_named_import_keeps_written_path(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # No project-named top-level dir: the repo root itself doubles as the
    # installed package (package_dir={'flatpkg': '.'}), so the written path
    # already IS the qn and must stay untouched.
    project = temp_repo / "flatpkg"
    project.mkdir()
    (project / "models.py").write_text(
        "class Base:\n    def hook(self):\n        return 1\n", encoding="utf-8"
    )
    (project / "user.py").write_text(
        "from flatpkg.models import Base\n\n\n"
        "class User(Base):\n"
        "    def hook(self):\n"
        "        return 2\n",
        encoding="utf-8",
    )
    run_updater(project, mock_ingestor, skip_if_missing="python")

    assert ("flatpkg.user.User", "flatpkg.models.Base") in _edges(
        mock_ingestor, "INHERITS"
    )


def test_long_project_name_indexes_without_oserror(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # A 256-character project_name exceeds POSIX NAME_MAX (255 bytes) so
    # probing `repo_path / project_name` with Path.is_dir() raises
    # ENAMETOOLONG on Python 3.12/3.13 (#3687).
    long_name = "A" * 256
    project = temp_repo / "sample"
    project.mkdir()
    (project / "app.py").write_text("def greet():\n    return 1\n", encoding="utf-8")

    processor = ImportProcessor(repo_path=project, project_name=long_name)
    assert processor._project_named_package is False

    parsers, queries = load_parsers()
    if "python" not in parsers:
        pytest.skip("python parser not available")

    updater = GraphUpdater(
        ingestor=mock_ingestor,
        repo_path=project,
        parsers=parsers,
        queries=queries,
        project_name=long_name,
    )
    updater.run(force=True)

    assert updater.factory.import_processor._project_named_package is False
    project_names = {
        call.args[1]["name"] for call in get_nodes(mock_ingestor, cs.NodeLabel.PROJECT)
    }
    assert long_name in project_names
    assert f"{long_name}.app" in get_node_names(mock_ingestor, cs.NodeLabel.MODULE)
    assert f"{long_name}.app.greet" in get_node_names(
        mock_ingestor, cs.NodeLabel.FUNCTION
    )


def test_project_named_package_probe_does_not_call_path_is_dir(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Python 3.14 makes Path.is_dir() swallow OSError; raise explicitly on the
    # probed path so a regression back to Path.is_dir() fails on every Python.
    project = temp_repo / "sample"
    project.mkdir()
    project_name = "my_project"
    probed = project / project_name
    real_is_dir = Path.is_dir

    def fail_on_probed(self: Path, *, follow_symlinks: bool = True) -> bool:
        if self == probed:
            raise OSError(
                errno.ENAMETOOLONG, os.strerror(errno.ENAMETOOLONG), str(self)
            )
        return real_is_dir(self, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "is_dir", fail_on_probed)

    processor = ImportProcessor(repo_path=project, project_name=project_name)
    assert processor._project_named_package is False
