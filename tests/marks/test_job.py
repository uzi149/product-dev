"""Making and storing marks, with the database and MinIO (step 5.7, ADR 0038)."""

from datetime import timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from services.marks.job import MarkTools, process_marks
from services.marks.state import marks_state, request_event_marks, request_result_marks
from shared.config import Settings
from shared.database.models import (
    Event,
    EvidenceMarks,
    EvidenceStatus,
    QueryEvidence,
    QuerySession,
)
from shared.model_adapters.grounding import PROMPT_VERSION
from shared.model_adapters.vlm import VLMQuotaExhausted
from shared.schemas.query import PlaybackManifest, VideoPart
from tests.events.conftest import at
from tests.fakes import FakeVLM
from tests.marks.videos import Mover, grounder

API = Settings(_env_file=None, vlm_backend="api", marks_concurrency=2)
LOCAL = Settings(_env_file=None, vlm_backend="local")
WALKER = Mover("person", seed=1, x0=10, speed=40)


@pytest.fixture
def tools(storage):
    def make(vlm, settings=API) -> MarkTools:
        return MarkTools(settings=settings, storage=storage, vlm=lambda: vlm, now=lambda: at(500))

    return make


@pytest.fixture
def event(session, stored_clip, add_event):
    segment = stored_clip(0, 5, [WALKER])
    return add_event([(segment, 0, 5_000)], start_s=1, end_s=4)


def mark(engine, marks_id, tools):
    process_marks(marks_id, lambda: Session(engine), tools)


def row_of(session, event):
    session.expire_all()
    return session.scalars(select(EvidenceMarks).where(EvidenceMarks.event_id == event.id)).one()


def test_an_events_evidence_is_marked(session, engine, event, tools):
    marks_id = request_event_marks(session, event, API)
    session.commit()
    vlm = FakeVLM([grounder([WALKER])])

    mark(engine, marks_id, tools(vlm))

    row = row_of(session, event)
    assert row.status == "done" and row.reason is None
    assert row.model == "fake-vlm" and row.prompt_version == PROMPT_VERSION and row.keyframes == 5
    assert row.evidence_updated_at == event.updated_at and row.finished_at == at(500)
    assert row.pick_status == "done"  # the fake picks none: a single track is checked too
    state = marks_state(row)
    assert [t.label for t in state.tracks] == ["person"] and not state.updating
    # The trigger's rule names "someone" and "an object": person and the object words.
    assert "person, bag" in vlm.calls[0]["prompt"]


def test_copies_queued_by_earlier_extensions_dont_mark_again(session, engine, event, tools):
    """Every extension queues a marking; once the latest version is marked, the copies queued
    before it return without asking the VLM (ADR 0044)."""
    first = request_event_marks(session, event, API)
    session.commit()
    copy = request_event_marks(session, event, API)  # a second extension's request
    session.commit()
    assert copy == first
    mark(engine, first, tools(FakeVLM([grounder([WALKER])])))
    assert row_of(session, event).status == "done"

    vlm = FakeVLM([grounder([WALKER])])
    mark(engine, copy, tools(vlm))
    assert vlm.calls == []
    assert row_of(session, event).status == "done"


def test_an_event_extended_after_its_marks_is_marked_again(session, engine, event, tools):
    marks_id = request_event_marks(session, event, API)
    session.commit()
    mark(engine, marks_id, tools(FakeVLM([grounder([WALKER])])))

    changed = session.get(Event, event.id)
    changed.updated_at = event.updated_at + timedelta(seconds=30)
    request_event_marks(session, changed, API)
    session.commit()
    vlm = FakeVLM([grounder([WALKER])])
    mark(engine, marks_id, tools(vlm))
    assert vlm.calls
    row = row_of(session, event)
    assert row.status == "done" and row.evidence_updated_at == changed.updated_at


def test_failed_marks_of_the_same_version_are_tried_again(session, engine, event, tools):
    marks_id = request_event_marks(session, event, API)
    session.commit()
    mark(engine, marks_id, tools(FakeVLM([grounder([WALKER])])))
    row = row_of(session, event)
    row.status = "failed"  # e.g. a later run hit a VLM refusal
    session.commit()
    vlm = FakeVLM([grounder([WALKER])])
    mark(engine, marks_id, tools(vlm))
    assert vlm.calls and row_of(session, event).status == "done"


def test_with_the_local_model_nothing_is_queued(session, event):
    assert request_event_marks(session, event, LOCAL) is None
    session.commit()
    row = row_of(session, event)
    assert row.status == "skipped" and "MARKS_LOCAL_MODEL" in row.reason


def test_the_local_model_marks_when_switched_on(session, event):
    local_on = Settings(_env_file=None, vlm_backend="local", marks_local_model=True)
    assert request_event_marks(session, event, local_on) is not None
    session.commit()
    row = row_of(session, event)
    assert row.status == "pending" and row.reason is None


def test_a_vlm_failure_fails_the_marks_not_the_event(session, engine, event, tools):
    marks_id = request_event_marks(session, event, API)
    session.commit()
    mark(engine, marks_id, tools(FakeVLM([VLMQuotaExhausted("daily limit reached")])))
    row = row_of(session, event)
    assert row.status == "failed" and "daily limit" in row.reason
    session.refresh(event)
    assert event.status == "new" and event.alerted_at is not None


def test_a_refusal_keeps_the_earlier_marks_and_says_why(session, engine, event, tools):
    """The event is extended while the VLM is out of quota: its earlier marks stay shown and the
    reason is given, instead of new marks that show nothing (ADR 0043)."""
    marks_id = request_event_marks(session, event, API)
    session.commit()
    mark(engine, marks_id, tools(FakeVLM([grounder([WALKER], fits=("person",))])))
    first = row_of(session, event)
    assert first.status == "done" and [t["picked"] for t in first.tracks_json] == [True]

    request_event_marks(session, event, API)
    session.commit()
    ground_only = grounder([WALKER])

    def refuse_the_pick(frames, prompt):
        if "magenta outline" in prompt:
            raise VLMQuotaExhausted("HTTP 402: insufficient credits")
        return ground_only(frames, prompt)

    mark(engine, marks_id, tools(FakeVLM([refuse_the_pick])))
    row = row_of(session, event)
    assert row.status == "failed" and "insufficient credits" in row.reason
    state = marks_state(row)
    assert [t.picked for t in state.tracks] == [True] and state.pick_status == "done"


def test_opening_an_event_asks_again_for_failed_marks(session, event):
    from services.marks.state import request_opened_event_marks

    assert request_opened_event_marks(session, event, API) == (None, False)
    marks_id = request_event_marks(session, event, API)
    row = session.get(EvidenceMarks, marks_id)
    for status, pick, again in (
        ("done", "done", False),
        ("running", None, False),
        ("skipped", None, False),
        ("failed", None, True),
        ("done", "failed", True),  # stored before ADR 0043: showed nothing
    ):
        row.status, row.pick_status, row.started_at = status, pick, at(500)
        session.commit()
        got, queue = request_opened_event_marks(session, event, API, now=at(510))
        assert (got.id, queue) == (marks_id, again), (status, pick)
        assert got.status == ("pending" if again else status)


def test_an_event_extended_while_marking_keeps_the_new_request(session, engine, event, tools):
    marks_id = request_event_marks(session, event, API)
    session.commit()

    def extend_meanwhile(frames, prompt):
        with Session(engine) as other:
            changed = other.get(Event, event.id)
            if changed.updated_at == event.updated_at:
                changed.updated_at = event.updated_at + timedelta(seconds=30)
                row = other.get(EvidenceMarks, marks_id)
                row.status = "pending"  # what finishing does when it rewrites the evidence
                other.commit()
        return grounder([WALKER])(frames, prompt)

    mark(engine, marks_id, tools(FakeVLM([extend_meanwhile])))

    row = row_of(session, event)
    assert row.status == "pending" and row.tracks_json  # the old marks shown as "updating"
    assert marks_state(row).updating


def test_an_older_run_never_overwrites_newer_marks(session, engine, event, tools):
    marks_id = request_event_marks(session, event, API)
    session.commit()
    row = row_of(session, event)
    row.evidence_updated_at = event.updated_at + timedelta(seconds=30)
    row.tracks_json = [{"id": 99, "label": "newer", "kind": None, "picked": False, "runs": []}]
    session.commit()
    mark(engine, marks_id, tools(FakeVLM([grounder([WALKER])])))
    assert row_of(session, event).tracks_json[0]["label"] == "newer"


def test_marks_of_a_deleted_event_stop_quietly(session, engine, event, tools):
    marks_id = request_event_marks(session, event, API)
    session.commit()
    session.delete(session.get(Event, event.id))
    session.commit()
    vlm = FakeVLM([grounder([WALKER])])
    mark(engine, marks_id, tools(vlm))
    assert vlm.calls == []


@pytest.fixture
def result(session, stored_clip, camera):
    segment = stored_clip(100, 4, [WALKER])
    query = QuerySession(query_text="a person walks by on CAM-01", search_text="a person walks by")
    session.add(query)
    session.flush()
    manifest = PlaybackManifest(
        result_id=query.id,
        camera_id=camera.id,
        start_time=segment.start_time,
        end_time=segment.end_time,
        parts=[
            VideoPart(
                camera_id=camera.id,
                segment_id=segment.id,
                source_start_ms=0,
                source_end_ms=4_000,
                start_time=segment.start_time,
                end_time=segment.end_time,
            )
        ],
    )
    evidence = QueryEvidence(
        query_session_id=query.id,
        rank=1,
        camera_id=camera.id,
        start_time=segment.start_time,
        end_time=segment.end_time,
        score=0.8,
        status=EvidenceStatus.VERIFIED,
        manifest_json=manifest.model_dump(mode="json"),
    )
    session.add(evidence)
    session.commit()
    return evidence


def test_a_result_is_marked_once(session, engine, result, tools):
    row, queue = request_result_marks(session, result, API)
    session.commit()
    assert queue and row.status == "pending"
    vlm = FakeVLM([grounder([WALKER])])
    mark(engine, row.id, tools(vlm))
    session.expire_all()
    assert session.get(EvidenceMarks, row.id).status == "done"
    assert "objects in the image: person." in vlm.calls[0]["prompt"]

    again, queue = request_result_marks(session, result, API)
    assert again.id == row.id and not queue


def test_a_failed_result_is_tried_again(session, result):
    row, _ = request_result_marks(session, result, API)
    row.status = "failed"
    session.commit()
    again, queue = request_result_marks(session, result, API)
    assert again.id == row.id and queue and again.status == "pending"


def test_a_result_left_running_by_a_stopped_worker_is_asked_again(session, result):
    row, _ = request_result_marks(session, result, API)
    row.status, row.started_at = "running", at(0)
    session.commit()
    same, queue = request_result_marks(session, result, API, now=at(60))
    assert same.status == "running" and not queue
    again, queue = request_result_marks(session, result, API, now=at(0) + timedelta(hours=1))
    assert again.id == row.id and queue and again.status == "pending"
