"""One failed answer of the image registry does not fail the integration
tests (`container_images.py`)."""

from __future__ import annotations

from typing import NamedTuple

import pytest

pytest.importorskip("docker")
pytest.importorskip("testcontainers")

from docker.errors import APIError, ImageNotFound, NotFound
from testcontainers.core.config import testcontainers_config

from codebase_rag.tests.container_images import (
    DOWNLOAD_WAITS_SECONDS,
    download_image,
    images_of,
)

_IMAGE = "memgraph/memgraph:3.3.0"
_BAD_GATEWAY = "unexpected status from HEAD request: 502 Bad Gateway"


class _Container(NamedTuple):
    image: str


class _Registry:
    """A daemon without the image, in front of a registry that gives the
    `answers` one by one: an error, or none for a download that works."""

    def __init__(self, answers: list[APIError | None], held: bool = False) -> None:
        self.answers = answers
        self.held = held
        self.asked = 0
        self.waits: list[float] = []

    @property
    def images(self) -> _Registry:
        return self

    def get(self, name: str) -> object:
        if not self.held:
            raise ImageNotFound(name)
        return name

    def pull(self, repository: str) -> object:
        assert repository == _IMAGE
        answer = self.answers[self.asked]
        self.asked += 1
        if answer is not None:
            raise answer
        return repository

    def download(self) -> None:
        download_image(self, _IMAGE, sleep=self.waits.append)


def test_an_image_the_daemon_holds_is_not_asked_for() -> None:
    registry = _Registry([], held=True)
    registry.download()
    assert (registry.asked, registry.waits) == (0, [])


def test_a_registry_that_recovers_is_asked_until_it_answers() -> None:
    failures = [APIError(_BAD_GATEWAY)] * len(DOWNLOAD_WAITS_SECONDS)
    registry = _Registry([*failures, None])
    registry.download()
    assert registry.asked == len(failures) + 1
    assert registry.waits == list(DOWNLOAD_WAITS_SECONDS)


def test_a_registry_that_stays_down_fails_with_its_own_error() -> None:
    registry = _Registry([APIError(_BAD_GATEWAY)] * (len(DOWNLOAD_WAITS_SECONDS) + 1))
    with pytest.raises(APIError, match="502 Bad Gateway"):
        registry.download()
    assert registry.waits == list(DOWNLOAD_WAITS_SECONDS)


def test_a_wrong_image_name_fails_at_once() -> None:
    registry = _Registry([NotFound("manifest unknown")])
    with pytest.raises(NotFound):
        registry.download()
    assert (registry.asked, registry.waits) == (1, [])


@pytest.mark.parametrize("disabled", [False, True])
def test_the_clean_up_containers_image_is_downloaded_too(
    monkeypatch: pytest.MonkeyPatch, disabled: bool
) -> None:
    monkeypatch.setattr(testcontainers_config, "ryuk_disabled", disabled)
    images = list(images_of(_Container(_IMAGE)))
    first = [] if disabled else [testcontainers_config.ryuk_image]
    assert images == [*first, _IMAGE]
