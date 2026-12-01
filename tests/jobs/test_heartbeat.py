"""Worker heartbeats and why a queued task waits (step 5.12, ADR 0045)."""

import json
from types import SimpleNamespace

from shared.jobs import heartbeat
from shared.jobs.celery_app import (
    COMPILE_TRIGGER,
    MARK_EVIDENCE,
    MARKS_QUEUE,
    QUERY_QUEUE,
    RUN_QUERY,
    celery_app,
)
from shared.jobs.heartbeat import Heartbeat, beat, heartbeat_key, queue_wait, release
from tests.fakes import FakeRedis

MINE = "56915c14-d91f-4b1f-983c-1814c8689c33"


def message(task: str, arg: str) -> str:
    """A task as Celery's Redis transport stores it (only the fields read here)."""
    return json.dumps({"headers": {"task": task, "argsrepr": f"['{arg}']"}, "body": "..."})


def taken(client: FakeRedis, tag: str, task: str, arg: str, queue: str = QUERY_QUEUE) -> None:
    client.hset(heartbeat.UNACKED_KEY, tag, json.dumps([json.loads(message(task, arg)), "", queue]))


def test_marks_have_their_own_queue():
    assert celery_app.conf.task_routes[MARK_EVIDENCE] == {"queue": MARKS_QUEUE}
    assert celery_app.conf.task_routes[RUN_QUERY] == {"queue": QUERY_QUEUE}
    assert "shared.jobs.heartbeat" in celery_app.conf.include


def test_a_worker_beats_for_each_queue_it_consumes():
    client = FakeRedis()
    beat(client, ["default", "analysis"], "host:1")
    assert client.get(heartbeat_key("analysis")) == b"host:1"
    assert client.ttl[heartbeat_key("default")] == heartbeat.HEARTBEAT_TTL_SECONDS


def test_a_stopped_worker_removes_only_its_own_heartbeat():
    client = FakeRedis()
    beat(client, ["query"], "host:1")
    beat(client, ["analysis"], "host:2")
    release(client, ["query", "analysis"], "host:1")
    assert not client.exists(heartbeat_key("query"))
    assert client.exists(heartbeat_key("analysis"))  # another worker's


def test_the_heartbeat_thread_beats_and_stops():
    client = FakeRedis()
    running = Heartbeat(client, ["query"], token="host:1")
    running.start()
    running.stop()
    assert not client.exists(heartbeat_key("query"))


def test_redis_down_doesnt_stop_the_worker():
    client = FakeRedis()
    client.down = True
    running = Heartbeat(client, ["query"], token="host:1")
    running.start()
    running.stop()  # neither the thread nor stop raises


def test_the_queues_are_read_from_the_consumer():
    consumer = SimpleNamespace(
        task_consumer=SimpleNamespace(queues=[SimpleNamespace(name="query")])
    )
    assert heartbeat._consumed_queues(consumer) == ["query"]
    assert heartbeat._consumed_queues(None) == []


def test_no_worker():
    client = FakeRedis()
    client.lpush(QUERY_QUEUE, message(RUN_QUERY, MINE))
    wait = queue_wait(client, QUERY_QUEUE, RUN_QUERY, MINE)
    assert (wait.worker, wait.ahead, wait.queued) == ("not_running", 0, True)


def test_the_tasks_in_front_are_counted():
    client = FakeRedis()
    beat(client, [QUERY_QUEUE], "host:1")
    client.lpush(QUERY_QUEUE, message(COMPILE_TRIGGER, "t1"))  # oldest
    client.lpush(QUERY_QUEUE, message(RUN_QUERY, "other"))
    client.lpush(QUERY_QUEUE, message(RUN_QUERY, MINE))
    client.lpush(QUERY_QUEUE, message(RUN_QUERY, "newer"))  # behind it: not counted
    taken(client, "a", RUN_QUERY, "running-now")  # the worker's current task
    taken(client, "b", MARK_EVIDENCE, "m1", queue=MARKS_QUEUE)  # another worker's
    wait = queue_wait(client, QUERY_QUEUE, RUN_QUERY, MINE)
    assert (wait.worker, wait.ahead, wait.queued) == ("running", 3, True)


def test_a_task_the_worker_holds_waits_only_for_its_other_tasks():
    client = FakeRedis()
    beat(client, [QUERY_QUEUE], "host:1")
    taken(client, "a", RUN_QUERY, "running-now")
    taken(client, "b", RUN_QUERY, MINE)
    wait = queue_wait(client, QUERY_QUEUE, RUN_QUERY, MINE)
    assert (wait.ahead, wait.queued) == (1, True)


def test_a_lost_task_is_not_queued():
    client = FakeRedis()
    beat(client, [QUERY_QUEUE], "host:1")
    client.lpush(QUERY_QUEUE, "not json")
    wait = queue_wait(client, QUERY_QUEUE, RUN_QUERY, MINE)
    assert (wait.worker, wait.ahead, wait.queued) == ("running", 0, False)


def test_redis_down_is_unknown():
    client = FakeRedis()
    client.down = True
    wait = queue_wait(client, QUERY_QUEUE, RUN_QUERY, MINE)
    assert (wait.worker, wait.ahead, wait.queued) == ("unknown", None, None)
