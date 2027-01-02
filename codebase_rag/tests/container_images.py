"""Download the images the integration tests run, trying again when the
registry fails.

testcontainers asks for an image once. One `502 Bad Gateway` from Docker Hub
therefore failed the fixture, and with it the 91 tests that share it
(PR #4466's run on 2027-01-02).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from typing import Protocol

from loguru import logger

# As long as `ci.yml` waits between its own downloads of the packaged stack.
DOWNLOAD_WAITS_SECONDS = (15.0, 30.0, 60.0)

DOWNLOAD_FAILED = "Could not download {image}, trying again in {wait:.0f}s: {error}"


class _Images(Protocol):
    def get(self, name: str) -> object: ...

    def pull(self, repository: str) -> object: ...


class ImageClient(Protocol):
    @property
    def images(self) -> _Images: ...


class ImageRunner(Protocol):
    """The part of a `DockerContainer` this module reads."""

    @property
    def image(self) -> str: ...


def download_image(
    client: ImageClient, image: str, *, sleep: Callable[[float], None] = time.sleep
) -> None:
    """Have the daemon hold `image`. An image the registry does not know
    (`NotFound`) is a wrong name, so that error is raised at once."""
    from docker.errors import APIError, ImageNotFound, NotFound

    try:
        client.images.get(image)
        return
    except ImageNotFound:
        pass
    for wait in DOWNLOAD_WAITS_SECONDS:
        try:
            client.images.pull(image)
            return
        except NotFound:
            raise
        except APIError as error:
            logger.warning(DOWNLOAD_FAILED.format(image=image, wait=wait, error=error))
        sleep(wait)
    client.images.pull(image)


def images_of(container: ImageRunner) -> Iterator[str]:
    """What starting `container` downloads: its own image, and the one of the
    container testcontainers starts first, to clean up behind a killed run."""
    from testcontainers.core.config import testcontainers_config

    if not testcontainers_config.ryuk_disabled:
        yield testcontainers_config.ryuk_image
    yield container.image


def download_images_of(container: ImageRunner) -> None:
    from testcontainers.core.docker_client import DockerClient

    client = DockerClient().client
    for image in images_of(container):
        download_image(client, image)
