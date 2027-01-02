"""Answers to questions about types that ask one another.

What a function returns can be what another one returns, that one's answer a
third's, and so on for as long as the code is, or round in a circle. The type
of `self.x` in a class can ask them, and they it. Each question is answered
once a run and remembered, so the answers must not depend on which one a run
happens to ask first:

- A question in no circle is answered from final answers alone.
- The questions of a circle are answered together, in rounds. In the first
  nobody knows anything of the others: `def a(): return b() or ...` waits,
  while `def b(): return a()`'s second `return C()` gives `C`. Each later round
  asks again those that heard something new, until nobody does. An answer once
  given stays, so two that would swap theirs for ever settle.

Questions inside one another go through the interpreter's stack, which a long
enough chain would overflow. So past `_MAX_NESTED` of them the next is put off:
the stack is unwound, the question put off is answered from its top, and the
ones that waited for it are asked again and find its answer.
"""

from __future__ import annotations

from collections.abc import Callable

# The kind of question first, so that two kinds never compare further.
type Key = tuple[str | int, ...]
type Answer = str | dict[str, str] | None
type Work = Callable[[], Answer]

# The deepest of them takes about 25 of the interpreter's 1,000 frames each.
_MAX_NESTED = 12


class _PutOff(BaseException):  # NOSONAR
    """Unwinds the interpreter's stack to where the first question was asked.

    Not an `Exception`: the inference passes catch those to carry on without
    the answer that failed."""


class _Question:
    __slots__ = (
        "answer",
        "asked",
        "askers",
        "circle",
        "due",
        "heard",
        "key",
        "lowest",
        "number",
        "place",
        "texts",
        "waiting_from",
        "work",
    )

    def __init__(self, key: Key, work: Work) -> None:
        self.key = key
        self.work = work
        # Its turn among those without a final answer, and the first turn its
        # own answer leans on: an earlier one than its own began the circle.
        self.number = self.lowest = 0
        # Its place among the open ones, and how many waited before it, which
        # are none of its circle.
        self.place = self.waiting_from = 0
        self.answer: Answer = None
        # Those without a final answer it asked.
        self.asked: set[Key] = set()
        self.texts: set[str] = set()
        # Of the first question of a circle: how many the circle had when its
        # rounds began, who is still to be asked in this round and what those
        # asked have answered, and who asked each.
        self.circle = 0
        self.due: list[_Question] = []
        self.heard: list[tuple[_Question, Answer]] = []
        self.askers: dict[Key, set[_Question]] = {}


def _joined(before: Answer, now: Answer) -> Answer:
    """An answer with what a later round adds to it."""
    if isinstance(before, dict) and isinstance(now, dict):
        return {
            **before,
            **now,
            **{name: known for name, known in before.items() if known},
        }
    return before if before is not None else now


class Answers:
    """The questions of one run and what is known of them."""

    __slots__ = ("_asked", "_final", "_nested", "_open", "_texts", "_waiting")

    def __init__(self) -> None:
        self._final: dict[Key, Answer] = {}
        # Asked and being answered, each by the one before it.
        self._open: list[_Question] = []
        # Answered as far as an open one's answer allows.
        self._waiting: list[_Question] = []
        # The open and the waiting ones.
        self._asked: dict[Key, _Question] = {}
        self._nested = 0
        self._texts: set[str] = set()

    def clear(self) -> None:
        self._final.clear()

    @property
    def texts(self) -> set[str]:
        """The texts the question being answered is reading: a name typed from
        a text that has the name again is no reason to give up elsewhere."""
        return self._open[-1].texts if self._open else self._texts

    def type_of(self, key: Key, work: Callable[[], str | None]) -> str | None:
        answer = self._ask(key, work)
        return answer if isinstance(answer, str) else None

    def types_of(self, key: Key, work: Callable[[], dict[str, str]]) -> dict[str, str]:
        """The types by name; an empty one is of a name known to have several."""
        answer = self._ask(key, work)
        return answer if isinstance(answer, dict) else {}

    def _ask(self, key: Key, work: Work) -> Answer:
        first = _Question(key, work)
        wanted = [first]
        while wanted:
            question = wanted[-1]
            if question.key in self._final or question.key in self._asked:
                wanted.pop()
            elif not self._nested:
                self._open_with(question)
                self._answer_open_ones()
            elif self._nested == _MAX_NESTED:
                self._open_with(question)
                raise _PutOff
            else:
                self._open_with(question)
                if (least := self._answer(question)) is not None:
                    wanted.append(least)
        if key in self._final:
            return self._final[key]
        known = self._asked[key]
        self._lean(known)
        return known.answer

    def _open_with(self, question: _Question) -> None:
        question.number = question.lowest = len(self._asked)
        question.place = len(self._open)
        question.waiting_from = len(self._waiting)
        self._asked[question.key] = question
        self._open.append(question)

    def _answer_open_ones(self) -> None:
        while self._open:
            try:
                least = self._answer(self._open[-1])
            except _PutOff:
                continue
            except BaseException:
                # Those put off for the one that failed are open still, and
                # no asker is left on the stack to drop them.
                if self._open:
                    self._forget(self._open[0])
                raise
            if least is not None:
                self._open_with(least)

    def _lean(self, on: _Question) -> None:
        asker = self._open[-1]
        asker.asked.add(on.key)
        asker.lowest = min(asker.lowest, on.lowest)

    def _answer(self, question: _Question) -> _Question | None:
        """Answers the last open question, or drops it and says which one to
        answer before it."""
        self._nested += 1
        least = question
        try:
            if not question.circle:
                question.answer = question.work()
            if question.circle or question.asked:
                least = self._go_round(question)
        except _PutOff:
            raise
        except BaseException:
            self._forget(question)
            raise
        finally:
            self._nested -= 1
        if least is not question:
            self._forget(question)
            return _Question(least.key, least.work)
        self._close(question)
        return None

    def _go_round(self, first: _Question) -> _Question:
        """Answers the circle `first` began, unless it began before that, and
        returns the question the circle is to be asked from.

        Called again from its top after a question of the circle put one off,
        so all it has done is with `first`."""
        while first.lowest == first.number:
            members = [*self._waiting[first.waiting_from :], first]
            if first.circle != len(members):
                # New, or an answer led one of them to a question that leans
                # on the circle too: from the start, with that one in it.
                least = min(members, key=lambda member: member.key)
                if least is not first:
                    return least
                self._begin_rounds(first, members)
            self._ask_round(first)
            if first.circle == len(self._waiting) - first.waiting_from + 1:
                first.due = self._told(first)
                if not first.due:
                    break
        return first

    @staticmethod
    def _begin_rounds(first: _Question, members: list[_Question]) -> None:
        first.circle = len(members)
        first.due = members
        first.heard = []
        first.askers = {}
        for member in members:
            member.answer = None

    @staticmethod
    def _ask_round(first: _Question) -> None:
        """Asks whoever is due. One leaves the list only once it answered: a
        question put off meanwhile unwinds this too."""
        while first.due:
            member = first.due[-1]
            first.asked = set()
            first.heard.append((member, member.work()))
            for key in first.asked:
                first.askers.setdefault(key, set()).add(member)
            first.due.pop()

    @staticmethod
    def _told(first: _Question) -> list[_Question]:
        """Those to ask in the next round: whoever asked for an answer that
        this one changed, and has none that stays."""
        told: set[_Question] = set()
        for member, answer in first.heard:
            joined = _joined(member.answer, answer)
            if joined != member.answer:
                member.answer = joined
                told |= first.askers.get(member.key, set())
        first.heard = []
        return [member for member in told if not isinstance(member.answer, str)]

    def _close(self, question: _Question) -> None:
        del self._open[question.place :]
        if question.lowest < question.number:
            self._waiting.append(question)
            self._lean(question)
            return
        for member in (*self._waiting[question.waiting_from :], question):
            self._final[member.key] = member.answer
            del self._asked[member.key]
        del self._waiting[question.waiting_from :]

    def _forget(self, question: _Question) -> None:
        """Drops a question whose answer failed, and what leaned on it."""
        for member in (
            *self._open[question.place :],
            *self._waiting[question.waiting_from :],
        ):
            del self._asked[member.key]
        del self._open[question.place :]
        del self._waiting[question.waiting_from :]
