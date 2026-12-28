"""The location join for Roslyn dispatch and source generators."""

from pydantic import BaseModel, Field, ValidationError

from ...types_defs import JsonValue


class _Location(BaseModel, frozen=True, strict=True):
    file: str = Field(min_length=1)
    line: int = Field(ge=1)
    col: int = Field(ge=0)

    @property
    def key(self) -> tuple[str, int, int]:
        return self.file, self.line, self.col


class _Site(_Location):
    name: str = Field(min_length=1)


class Member(BaseModel, frozen=True):
    decl: _Location
    signature: str | None = None


class MemberPair(BaseModel, frozen=True):
    source: Member
    target: Member


class GeneratedMethod(BaseModel, frozen=True):
    member: Member
    name: str = Field(min_length=1)
    modifiers: tuple[str, ...] = ()
    decorators: tuple[str, ...] = ()
    sites: tuple[_Site, ...]


def _parse_valid_rows[T: BaseModel](model: type[T], rows: JsonValue) -> tuple[T, ...]:
    result: list[T] = []
    if isinstance(rows, list):
        for row in rows:
            try:
                result.append(model.model_validate(row))
            except ValidationError:
                continue
    return tuple(result)


class MemberFacts(BaseModel, frozen=True):
    generated: tuple[GeneratedMethod, ...] = ()
    implements: tuple[MemberPair, ...] = ()
    overrides: tuple[MemberPair, ...] = ()


def parse_members(payload: dict[str, JsonValue]) -> MemberFacts | None:
    generated = _parse_valid_rows(GeneratedMethod, payload.get("invisible_constructs"))
    implements = _parse_valid_rows(MemberPair, payload.get("implements"))
    overrides = _parse_valid_rows(MemberPair, payload.get("overrides"))
    if not (generated or implements or overrides):
        return None
    return MemberFacts(generated=generated, implements=implements, overrides=overrides)
