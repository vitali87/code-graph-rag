"""A plan is data from the MCP client, never a query executable by the store."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .. import constants as cs

type _Stop = Annotated[
    str, StringConstraints(pattern=cs.RETRIEVAL_CONDITION, max_length=48)
]
_Query = Annotated[
    str, StringConstraints(min_length=1, max_length=cs.RETRIEVAL_QUERY_LIMIT)
]


class Hop(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    step: int
    type: Literal["graph", "semantic"]
    query: _Query
    extract: Literal["symbols", "entity_ids", "file_paths"] = "symbols"
    depends_on: list[int] | None = Field(
        default=None, max_length=cs.RETRIEVAL_MAX_STEPS
    )
    notes: str = Field(default="", max_length=cs.RETRIEVAL_QUERY_LIMIT)

    @property
    def parents(self) -> list[int]:
        if self.depends_on is not None:
            return self.depends_on
        return [self.step - 1] if self.step > 1 else []


class RetrievalPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    plan: list[Hop] = Field(min_length=1, max_length=cs.RETRIEVAL_MAX_STEPS)
    stop_conditions: list[_Stop] = Field(default_factory=list, max_length=2)
    confidence: float | None = Field(default=None, ge=0, le=1)
    notes: str = Field(default="", max_length=cs.RETRIEVAL_QUERY_LIMIT)

    @model_validator(mode="after")
    def ordered(self) -> Self:
        for index, hop in enumerate(self.plan, 1):
            parents = hop.parents
            if (
                hop.step != index
                or len(set(parents)) != len(parents)
                or any(not 0 < p < index for p in parents)
            ):
                raise ValueError(cs.RETRIEVAL_ORDER_ERROR)
        return self


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    question: _Query
    top_k: int = Field(default=cs.RETRIEVAL_TOP_K, ge=1, le=cs.RETRIEVAL_MAX_K)
    strategy: RetrievalPlan | None = None
