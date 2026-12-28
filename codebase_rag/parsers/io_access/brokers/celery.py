"""Celery's named entry points and task-bound producer methods."""

from .base import Broker, publish

SINKS = (
    publish(Broker.CELERY, "send_task", 0, "name", 1, "args"),
    publish(Broker.CELERY, "delay", None, payload=0),
    publish(Broker.CELERY, "apply_async", None, payload=0, payload_kw="args"),
)


def registrar(path: str, *, client: bool = False) -> bool:
    prefix, _, name = path.rpartition(".")
    return name == "shared_task" or (
        name == "task"
        and (
            client
            or prefix.rsplit(".", 1)[-1]
            in ("celery", "app", "celery_app", "current_app")
        )
        and not prefix.startswith("prefect")
    )
