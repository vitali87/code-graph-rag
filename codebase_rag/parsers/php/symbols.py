"""Index PHP function names independently of their file-owned graph IDs."""

from .class_names import ascii_fold


class PhpFunctions:
    def __init__(self) -> None:
        self._names: dict[str, dict[str, str]] = {}
        self._modules: dict[str, set[tuple[str, str]]] = {}

    def register(self, module: str, qn: str, namespace: str | None, name: str) -> None:
        key = ascii_fold(f"{namespace}.{name}" if namespace else name)
        self._names.setdefault(key, {})[qn] = module
        self._modules.setdefault(module, set()).add((key, qn))

    def drop(self, module: str) -> None:
        for key, qn in self._modules.pop(module, ()):
            targets = self._names[key]
            targets.pop(qn, None)
            if not targets:
                del self._names[key]

    def candidates(self, name: str, module: str) -> tuple[str, ...]:
        """The functions of the name, only `module`'s own when it has any.

        Separate scripts can each declare a function of one name, and a call
        in one of them runs its own.
        """
        targets = self._names.get(ascii_fold(name), {})
        own = tuple(qn for qn, owner in targets.items() if owner == module)
        return own or tuple(targets)

    def module(self, path: str) -> str | None:
        targets = self._names.get(ascii_fold(path))
        return next(iter(targets.values())) if targets and len(targets) == 1 else None
