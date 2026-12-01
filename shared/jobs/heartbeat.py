"""Worker heartbeats and the wait of a queued task (step 5.12, ADR 0045).

A worker run with `--pool=solo` doesn't answer `celery inspect` while a task runs, so the API
can't ask Celery whether a worker is there. Instead every worker keeps, for each queue it
consumes, a key that expires unless refreshed:

    worker:heartbeat:<queue>   "host:pid" of the worker, TTL 30 s, refreshed every 10 s

The refresh runs on its own thread, so a worker busy with a long task (a VLM call) still counts
as running. `queue_wait` reads it with the queue itself (the Redis list Celery's broker keeps per
queue: newest first, taken from the end) to say how many tasks are in front of one.
"""

import json
import logging
import os
import socket
import threading
from dataclasses import dataclass
from typing import Literal

import redis
from celery.signals import worker_ready, worker_shutdown

from shared.camera_status import get_redis

log = logging.getLogger(__name__)

HEARTBEAT_TTL_SECONDS = 30
HEARTBEAT_EVERY_SECONDS = 10
# The broker's hash of tasks given to a worker and not yet acknowledged (acks_late: until done).
UNACKED_KEY = "unacked"

# Removes a heartbeat only if this worker wrote it: another worker may serve the same queue.
_RELEASE = """
if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('del', KEYS[1]) end
return 0
"""

WorkerState = Literal["running", "not_running", "unknown"]


def heartbeat_key(queue: str) -> str:
    return f"worker:heartbeat:{queue}"


def beat(client: redis.Redis, queues: list[str], token: str) -> None:
    for queue in queues:
        client.set(heartbeat_key(queue), token, ex=HEARTBEAT_TTL_SECONDS)


def release(client: redis.Redis, queues: list[str], token: str) -> None:
    for queue in queues:
        client.eval(_RELEASE, 1, heartbeat_key(queue), token)


class Heartbeat:
    """Refreshes the heartbeats of `queues` until stopped. Redis errors are logged, not raised:
    the worker keeps working while Redis is away (its tasks would fail anyway)."""

    def __init__(self, client: redis.Redis, queues: list[str], token: str | None = None):
        self.client = client
        self.queues = queues
        self.token = token or f"{socket.gethostname()}:{os.getpid()}"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="worker-heartbeat", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        try:
            release(self.client, self.queues, self.token)
        except redis.RedisError as error:
            log.debug("could not remove the worker heartbeat: %s", error)

    def _run(self) -> None:
        while True:
            try:
                beat(self.client, self.queues, self.token)
            except redis.RedisError as error:
                log.warning("could not refresh the worker heartbeat: %s", error)
            if self._stop.wait(HEARTBEAT_EVERY_SECONDS):
                return


_running: Heartbeat | None = None


def _consumed_queues(sender) -> list[str]:
    queues = getattr(getattr(sender, "task_consumer", None), "queues", None) or []
    return sorted({queue.name for queue in queues})


@worker_ready.connect
def _start_heartbeat(sender=None, **_) -> None:
    global _running
    queues = _consumed_queues(sender)
    if _running is not None or not queues:
        return
    _running = Heartbeat(get_redis(), queues)
    _running.start()
    log.info("worker heartbeat started for %s", ", ".join(queues))


@worker_shutdown.connect
def _stop_heartbeat(sender=None, **_) -> None:
    global _running
    if _running is not None:
        _running.stop()
        _running = None


@dataclass
class QueueWait:
    """Why a queued task waits. `ahead`: tasks in front of it (queued before it, or given to a
    worker and not finished); `queued`: the task is in the queue or held by a worker (False: lost,
    e.g. Redis was emptied). None when Redis can't be read."""

    worker: WorkerState
    ahead: int | None
    queued: bool | None


def _headers(raw: bytes | str) -> dict:
    try:
        message = json.loads(raw)
    except ValueError:
        return {}
    if not isinstance(message, dict):
        return {}
    return message.get("headers") or {}


def _is_task(headers: dict, task_name: str, arg: str) -> bool:
    return headers.get("task") == task_name and arg in str(headers.get("argsrepr") or "")


def _unacked_on(client: redis.Redis, queue: str) -> list[dict]:
    """The headers of the tasks of `queue` a worker has taken and not finished."""
    taken = []
    for raw in client.hvals(UNACKED_KEY):
        try:
            message, _exchange, routing_key = json.loads(raw)
        except (ValueError, TypeError):
            continue
        if routing_key == queue and isinstance(message, dict):
            taken.append(message.get("headers") or {})
    return taken


def queue_wait(client: redis.Redis, queue: str, task_name: str, arg: str) -> QueueWait:
    """Whether a worker serves `queue` and how many tasks are in front of the task `task_name`
    whose arguments contain `arg`. A task taken by a worker has only the worker's other tasks in
    front of it."""
    try:
        worker: WorkerState = "running" if client.exists(heartbeat_key(queue)) else "not_running"
        queued = client.lrange(queue, 0, -1)  # newest first; the worker takes from the end
        taken = _unacked_on(client, queue)
    except redis.RedisError as error:
        log.debug("could not read the %s queue: %s", queue, error)
        return QueueWait(worker="unknown", ahead=None, queued=None)
    mine = [_is_task(h, task_name, arg) for h in taken]
    others_taken = mine.count(False)
    for index, raw in enumerate(queued):
        if _is_task(_headers(raw), task_name, arg):
            ahead = len(queued) - 1 - index + others_taken
            return QueueWait(worker=worker, ahead=ahead, queued=True)
    return QueueWait(worker=worker, ahead=others_taken, queued=any(mine))
