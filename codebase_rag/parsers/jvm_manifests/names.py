"""The string constants a Gradle or sbt script declares, block by block."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import islice

from ... import constants as cs
from ...constants import jvm_build as j


def at(tokens: list[str], i: int) -> str:
    return tokens[i] if 0 <= i < len(tokens) else ""


def literal(token: str) -> str:
    """The text of a string literal, "" for any other token."""
    if not token.startswith(j.QUOTES):
        return ""
    width = 3 if token.startswith(j.TRIPLE_QUOTES) and len(token) >= 6 else 1
    return token[width:-width]


class ScriptNames:
    """Which text a name stands for where it is written.

    A name is known when one constant string is assigned to it, in the block
    of the use or in one around it. What another block declares, a parameter,
    and a name that is assigned a second value are unknown: a dependency read
    with a wrong version, or as another package, is worse than one with none.
    """

    __slots__ = (
        "_block_of",
        "_interpolates",
        "_opened_at",
        "_parents",
        "_project_blocks",
        "_values",
    )

    def __init__(self, tokens: list[str], interpolates: bool) -> None:
        self._interpolates = interpolates
        self._values: list[dict[str, str]] = [{}]
        self._parents = [-1]
        self._block_of: list[int] = []
        # `ext { ver = "1" }` names properties of the project.
        self._project_blocks: set[int] = set()
        # The index of the "(" that each ")" closes.
        self._opened_at: dict[int, int] = {}
        self._walk(tokens)

    def _walk(self, tokens: list[str]) -> None:
        # Open parentheses per block: an `=` inside one names an argument.
        parens: list[list[int]] = [[]]
        block = 0
        for i, token in enumerate(tokens):
            self._block_of.append(block)
            if token == j.BLOCK_START:
                self._parents.append(block)
                self._values.append(
                    dict.fromkeys(self._parameters(tokens, i), j.DOLLAR)
                )
                block = len(self._parents) - 1
                parens.append([])
                if at(tokens, i - 1) == j.EXTRA:
                    self._project_blocks.add(block)
            elif token == j.BLOCK_END and block:
                block = self._parents[block]
                parens.pop()
            elif token == cs.CHAR_PAREN_OPEN:
                parens[-1].append(i)
            elif token == cs.CHAR_PAREN_CLOSE and parens[-1]:
                self._opened_at[i] = parens[-1].pop()
            elif token in j.ASSIGNMENTS and not parens[-1]:
                self._assign(tokens, i, block)

    def head(self, start: int) -> int:
        """The index of the word that opens the block at `start`: `if` for
        `if (x) {`, `dependencies` for `dependencies {`."""
        opened = self._opened_at.get(start - 1)
        return start - 1 if opened is None else opened - 1

    def _parameters(self, tokens: list[str], start: int) -> Iterator[str]:
        """The names a block binds itself: a lambda's, a function's, a loop's."""
        yield from _lambda_parameters(tokens, start + 1)
        end = start - 1
        if at(tokens, end - 1) == cs.CHAR_COLON:
            end -= 2  # A Kotlin function's return type.
        opened = self._opened_at.get(end)
        if opened is None:
            return
        loop = at(tokens, opened - 1) == j.LOOP
        if not loop and not _is_function(tokens, opened - 1):
            return
        follows = j.LOOP_NAME_ENDS if loop else j.PARAMETER_ENDS
        for i in islice(range(opened + 1, end), j.MAX_PARAMETER_TOKENS):
            if tokens[i].isidentifier() and at(tokens, i + 1) in follows:
                yield tokens[i]

    def _assign(self, tokens: list[str], i: int, block: int) -> None:
        name_at = i - 1
        if at(tokens, i - 2) == cs.CHAR_COLON and at(tokens, i - 4) in j.DECLARATIONS:
            name_at = i - 3  # `val name: String = "text"`
        name = at(tokens, name_at)
        # `==` and `=>` are two tokens each.
        if not name.isidentifier() or at(tokens, i + 1) in j.NOT_ASSIGNED:
            return
        before = at(tokens, name_at - 1)
        if before == cs.SEPARATOR_DOT:
            if at(tokens, name_at - 2) not in j.PROJECT_PROPERTIES:
                return
            block = 0
        elif before not in j.DECLARATIONS:
            block = self._owner(name, block)
        text, end = self.text(tokens, i + 1)
        if tokens[i] != cs.CHAR_EQUALS or at(tokens, end) in j.SBT_CROSS:
            text = j.DOLLAR
        values = self._values[block]
        if j.DOLLAR in text or values.get(name, text) != text:
            text = j.DOLLAR
        values[name] = text

    def _owner(self, name: str, block: int) -> int:
        """The block whose name an assignment without `val` or `def` sets."""
        for outer in self._around(block):
            if name in self._values[outer]:
                return outer
        return 0 if block in self._project_blocks else block

    def _around(self, block: int) -> Iterator[int]:
        for _ in range(j.MAX_BLOCK_DEPTH):
            if block < 0:
                return
            yield block
            block = self._parents[block]

    def value(self, name: str, i: int) -> str:
        """The text `name` stands for at token `i`, `$` when it is unknown."""
        block = self._block_of[min(i, len(self._block_of) - 1)]
        for outer in self._around(block):
            if (text := self._values[outer].get(name)) is not None:
                return text
        return j.DOLLAR

    def text(self, tokens: list[str], start: int) -> tuple[str, int]:
        """The text of the expression at `start`, `$` standing for each part
        that is unknown, and the index of the token after it."""
        parts: list[str] = []
        i = start
        while True:
            part, i = self._operand(tokens, i)
            parts.append(part)
            if at(tokens, i) != j.PLUS:
                break
            i += 1
        if at(tokens, i) in j.EXPRESSION_GOES_ON:
            parts.append(j.DOLLAR)
        text = "".join(parts)
        return (text if len(text) <= j.MAX_VERSION_LENGTH else j.DOLLAR), i

    def _operand(self, tokens: list[str], i: int) -> tuple[str, int]:
        token = at(tokens, i)
        if token.startswith(j.QUOTES):
            substitutes = self._interpolates and token.startswith(j.TEMPLATE_QUOTE)
            return self._string(token, i, substitutes), i + 1
        after = at(tokens, i + 1)
        if token in j.SBT_INTERPOLATORS and after.startswith(j.QUOTES):
            return self._string(after, i, not self._interpolates), i + 2
        if after in j.NAME_GOES_ON:
            i += 1
            while at(tokens, i) == cs.SEPARATOR_DOT:
                i += 2
            return j.DOLLAR, i
        return self.value(token, i), i + 1

    def _string(self, token: str, i: int, substitutes: bool) -> str:
        if len(token) > j.MAX_VERSION_LENGTH:
            return j.DOLLAR
        text = literal(token)
        if not substitutes:
            return text
        return j.GRADLE_VARIABLE.sub(lambda m: self.value(m[1] or m[2], i), text)


def _lambda_parameters(tokens: list[str], start: int) -> list[str]:
    names: list[str] = []
    for i in range(start, start + j.MAX_PARAMETER_TOKENS):
        token, after = at(tokens, i), at(tokens, i + 1)
        if token in j.ARROW_STARTS and after == cs.CHAR_ANGLE_CLOSE:
            return names
        if token.isidentifier():
            if after in j.LAMBDA_NAME_ENDS:
                names.append(token)
        elif token not in j.PARAMETER_PUNCTUATION:
            break
    return []


def _is_function(tokens: list[str], name_at: int) -> bool:
    """Whether a function is declared: `fun Project.name(`, `String name(`."""
    for _ in range(j.MAX_RECEIVER_PARTS):
        if at(tokens, name_at - 1) != cs.SEPARATOR_DOT:
            break
        name_at -= 2
    before = at(tokens, name_at - 1)
    return before in j.FUNCTIONS or before[:1].isupper()
