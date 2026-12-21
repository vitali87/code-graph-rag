from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.conftest import get_relationships, run_updater
from codebase_rag.types_defs import NodeType


@pytest.fixture
def class_method_project(temp_repo: Path) -> Path:
    """Set up a temporary directory with a project that has imported class method calls."""
    project_path = temp_repo / "test_class_methods"
    project_path.mkdir()

    (project_path / "__init__.py").touch()

    models_dir = project_path / "models"
    models_dir.mkdir()
    (models_dir / "__init__.py").touch()

    (models_dir / "user.py").write_text(
        """
class User:
    def __init__(self, name):
        self.name = name

    def get_name(self):
        '''Get user name'''
        return self.name

    def set_name(self, name):
        '''Set user name'''
        self.name = name
        return self

    def validate(self):
        '''Validate user data'''
        return len(self.name) > 0

class UserManager:
    def create_user(self, name):
        '''Create a new user'''
        return User(name)

    def process_user(self, user):
        '''Process user - calls user methods'''
        if user.validate():
            return user.get_name()
        return None
""",
        encoding="utf-8",
    )

    services_dir = project_path / "services"
    services_dir.mkdir()
    (services_dir / "__init__.py").touch()

    (services_dir / "user_service.py").write_text(
        """
from models.user import User, UserManager

class UserService:
    def __init__(self):
        self.manager = UserManager()

    def handle_user_creation(self, name):
        user = User(name)
        original_name = user.get_name()
        user2 = self.manager.create_user(name)
        user2.set_name("Updated " + name)
        is_valid = user.validate()
        processed = self.manager.process_user(user)
        return original_name, user2.get_name(), is_valid, processed

    def batch_process(self):
        users = [User(f"user{i}") for i in range(3)]
        return [user.get_name() for user in users]
""",
        encoding="utf-8",
    )

    (project_path / "main.py").write_text(
        """
from services.user_service import UserService
from models.user import User

def main():
    service = UserService()
    result = service.handle_user_creation("John")
    direct_user = User("Direct")
    direct_name = direct_user.get_name()
    direct_user.set_name("Modified Direct")
    batch_result = service.batch_process()
    return result, direct_name, batch_result

if __name__ == "__main__":
    main()
""",
        encoding="utf-8",
    )

    return project_path


def test_imported_class_method_calls_and_chaining(
    class_method_project: Path, mock_ingestor: MagicMock
) -> None:
    """Verify cross-file imported class method calls, chaining, and list comprehensions."""
    run_updater(class_method_project, mock_ingestor)

    project_name = class_method_project.name
    actual_calls = get_relationships(mock_ingestor, "CALLS")
    found_method_calls = {
        (call.args[0][2], call.args[2][2])
        for call in actual_calls
        if call.args[2][0] == NodeType.METHOD
    }

    expected_method_calls = [
        (
            f"{project_name}.services.user_service.UserService.handle_user_creation",
            f"{project_name}.models.user.User.get_name",
        ),
        (
            f"{project_name}.services.user_service.UserService.handle_user_creation",
            f"{project_name}.models.user.User.set_name",
        ),
        (
            f"{project_name}.services.user_service.UserService.handle_user_creation",
            f"{project_name}.models.user.User.validate",
        ),
        (
            f"{project_name}.services.user_service.UserService.batch_process",
            f"{project_name}.models.user.User.get_name",
        ),
        (f"{project_name}.main.main", f"{project_name}.models.user.User.get_name"),
        (f"{project_name}.main.main", f"{project_name}.models.user.User.set_name"),
        (
            f"{project_name}.models.user.UserManager.process_user",
            f"{project_name}.models.user.User.validate",
        ),
        (
            f"{project_name}.models.user.UserManager.process_user",
            f"{project_name}.models.user.User.get_name",
        ),
    ]
    missing = [pair for pair in expected_method_calls if pair not in found_method_calls]
    assert not missing, (
        f"Missing method calls: {missing}\nFound: {sorted(found_method_calls)}"
    )


def test_module_qualified_construction_vs_factory_call(temp_repo: Path) -> None:
    """`mod.Cls().method()` binds `mod.Cls`, whereas `mod2.factory().run()` never binds unrelated `mod.factory`."""
    # 1) Module-qualified class construction binds THAT module's class, not decoy `other.Cls`.
    modqual = temp_repo / "modqual"
    modqual.mkdir()
    (modqual / "mod.py").write_text(
        "class Cls:\n    def method(self):\n        return 1\n", encoding="utf-8"
    )
    (modqual / "other.py").write_text(
        "class Cls:\n    def method(self):\n        return 2\n", encoding="utf-8"
    )
    (modqual / "app.py").write_text(
        "import mod\n\n\ndef f():\n    return mod.Cls().method()\n", encoding="utf-8"
    )
    ing1 = MagicMock()
    run_updater(modqual, ing1)
    targets = {
        c.args[2][2]
        for c in get_relationships(ing1, "CALLS")
        if c.args[0][2] == f"{modqual.name}.app.f"
    }
    assert f"{modqual.name}.mod.Cls.method" in targets, targets
    assert f"{modqual.name}.other.Cls.method" not in targets, targets

    # 2) Function hop `mod2.factory().run()` must NOT bind same-named class `mod.factory`.
    factoryfold = temp_repo / "factoryfold"
    factoryfold.mkdir()
    (factoryfold / "mod.py").write_text(
        "class factory:\n    def run(self):\n        return 2\n", encoding="utf-8"
    )
    (factoryfold / "mod2.py").write_text(
        "class Thing:\n    def run(self):\n        return 1\n\n\n"
        "def factory():\n    return Thing()\n",
        encoding="utf-8",
    )
    (factoryfold / "app.py").write_text(
        "import mod2\n\n\ndef b():\n    return mod2.factory().run()\n",
        encoding="utf-8",
    )
    ing2 = MagicMock()
    run_updater(factoryfold, ing2)
    targets = {
        c.args[2][2]
        for c in get_relationships(ing2, "CALLS")
        if c.args[0][2] == f"{factoryfold.name}.app.b"
    }
    assert f"{factoryfold.name}.mod.factory.run" not in targets, targets
