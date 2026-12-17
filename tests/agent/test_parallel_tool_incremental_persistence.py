"""A concurrent tool batch makes each result durable as soon as it finishes (HACORE-896 part 2).

``[A (blocked), B (instant)]``: B's row reaches the session DB while A still runs, so a process death
mid-A keeps B's exact result (no re-dispatch) and leaves A unanswered; when A finishes, the live
transcript lists ``A, B`` (call order), B is stored once, and the replayed transcript is in call order
too. A write the store refuses (a replaced turn owner) stops the batch before anything else lands.
These drive the real concurrent executor against a real SQLite store; only ``_invoke_tool`` (the
dispatch surface) is faked.
"""

import os
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from persistence.conversation.messages import ConversationRequest
from run_agent import AIAgent
from session_rules.tool_result_order import order_tool_results_by_call
from session_rules.turns import repair_message_sequence
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle

_CALLS = [
    {"id": "call_A", "type": "function", "function": {"name": "web_search", "arguments": "{}"}},
    {"id": "call_B", "type": "function", "function": {"name": "web_search", "arguments": "{}"}},
]


@pytest.fixture(autouse=True)
def _no_background_titles(monkeypatch):
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *args, **kwargs: None)


def _make_agent():
    hermes_home = Path(tempfile.mkdtemp(prefix="hermes-test-home-"))
    (hermes_home / "logs").mkdir(parents=True, exist_ok=True)
    tool_defs = [{"type": "function", "function": {"name": "web_search", "description": "search",
                                                    "parameters": {"type": "object", "properties": {}}}}]
    with (
        patch("tools.schemas.get_tool_definitions", return_value=tool_defs),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("run_agent._hermes_home", hermes_home),
        patch("agent.model_metadata.fetch_model_metadata", return_value={}),
    ):
        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", quiet_mode=True,
                        skip_context_files=True, skip_memory=True)
    agent.client = MagicMock()
    agent.compression_enabled = False
    agent.save_trajectories = False
    return agent


def _attach_db(agent, home: Path, session_id: str):
    db = storage_handle(home)
    seed_session(db, session_id, "tui", model="test/model")
    agent._session_db = agent.persistence = db
    agent._session_db_created = True
    agent.session_id = session_id
    agent._last_flushed_db_idx = 0
    agent._flushed_db_message_ids = set()
    agent._flushed_db_message_session_id = None
    agent._persist_disabled = False
    return db


def _fresh_tool_rows(home: Path, session_id: str) -> list[tuple[str, str]]:
    """What a restarted process reads: a new read-only connection, stored id order."""
    conn = sqlite3.connect(f"file:{home / 'state.db'}?mode=ro", uri=True)
    try:
        return [tuple(row) for row in conn.execute(
            "SELECT tool_call_id, content FROM messages WHERE session_id = ? AND role = 'tool' AND active = 1 "
            "ORDER BY id", (session_id,))]
    finally:
        conn.close()


def _wait_until(predicate, timeout=10.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


class _Batch:
    """Run ``[A, B]`` concurrently on a background thread with A parked until ``release``."""

    def __init__(self, agent, messages, *, on_b=None):
        self.agent, self.messages, self.release = agent, messages, threading.Event()
        self.on_b = on_b
        assistant = SimpleNamespace(content="", tool_calls=[
            SimpleNamespace(id=c["id"], type="function", function=SimpleNamespace(**c["function"])) for c in _CALLS])
        self.thread = threading.Thread(target=self._run, args=(assistant,), daemon=True)
        self.error = None

    def _invoke(self, name, args, task_id, call_id, **_kwargs):
        if call_id == "call_A":
            assert self.release.wait(30), "test never released A"
            return "RESULT-A"
        if self.on_b is not None:
            self.on_b()
        return "RESULT-B"

    def _run(self, assistant):
        try:
            with (patch.object(self.agent, "_invoke_tool", side_effect=self._invoke),
                  patch("agent.tool_executor.maybe_persist_tool_result", side_effect=lambda **kw: kw["content"])):
                self.agent._execute_tool_calls_concurrent(assistant, self.messages, "task-1")
        except BaseException as exc:  # surfaced by finish()
            self.error = exc

    def __enter__(self):
        self.thread.start()
        return self

    def finish(self):
        self.release.set()
        self.thread.join(30)
        assert not self.thread.is_alive()
        if self.error is not None:
            raise self.error

    def __exit__(self, *_exc):
        self.release.set()
        self.thread.join(30)


def _seeded(agent, tmp_path, session_id):
    db = _attach_db(agent, tmp_path, session_id)
    messages = [{"role": "user", "content": "search both"},
                {"role": "assistant", "content": "", "tool_calls": [dict(c) for c in _CALLS]}]
    assert agent._flush_messages_to_session_db(messages) is not False
    return db, messages


def test_fast_result_is_durable_while_the_slow_call_still_runs(tmp_path):
    agent = _make_agent()
    db, messages = _seeded(agent, tmp_path, "early-b")
    completed_while_a_ran: list = []
    agent.tool_complete_callback = lambda call_id, *_a: completed_while_a_ran.append(
        (call_id, _fresh_tool_rows(tmp_path, "early-b")))

    with _Batch(agent, messages) as batch:
        assert _wait_until(lambda: _fresh_tool_rows(tmp_path, "early-b"))
        # A is still parked: B alone is durable and A is unanswered (a restart would not re-run B).
        assert batch.thread.is_alive()
        assert _fresh_tool_rows(tmp_path, "early-b") == [("call_B", "RESULT-B")]
        assert not any(m.get("role") == "tool" for m in messages), "B joined the live transcript ahead of A"
        # The completion projection fired only once B's row was durable.
        assert completed_while_a_ran == [("call_B", [("call_B", "RESULT-B")])]
        batch.finish()

    assert [(m["tool_call_id"], m["content"]) for m in messages[2:]] == [("call_A", "RESULT-A"), ("call_B", "RESULT-B")]
    stored = _fresh_tool_rows(tmp_path, "early-b")
    assert sorted(stored) == [("call_A", "RESULT-A"), ("call_B", "RESULT-B")]  # each exactly once
    assert stored == [("call_B", "RESULT-B"), ("call_A", "RESULT-A")]  # finish order on disk
    replay = conversation(db, "early-b", ConversationRequest(repair_alternation=True))
    assert [m.get("tool_call_id") for m in replay if m["role"] == "tool"] == ["call_A", "call_B"]
    assert getattr(agent, "_incremental_persistence_failed", False) is False


def test_interrupt_while_the_slow_call_runs_keeps_the_fast_result(tmp_path):
    agent = _make_agent()
    _db, messages = _seeded(agent, tmp_path, "interrupt-b")

    with _Batch(agent, messages) as batch:
        assert _wait_until(lambda: _fresh_tool_rows(tmp_path, "interrupt-b"))
        agent._tool_interrupt_reason = "user sent a new message"
        agent._interrupt_requested = True  # what agent.interrupt() publishes, without touching thread bits
        batch.thread.join(30)
        assert not batch.thread.is_alive()
    agent.clear_interrupt()

    tool_rows = [(m["tool_call_id"], m["content"]) for m in messages if m.get("role") == "tool"]
    assert [cid for cid, _ in tool_rows] == ["call_A", "call_B"]
    assert tool_rows[1] == ("call_B", "RESULT-B")
    assert "cancelled" in tool_rows[0][1].lower()
    stored = dict(_fresh_tool_rows(tmp_path, "interrupt-b"))
    assert stored["call_B"] == "RESULT-B" and "cancelled" in stored["call_A"].lower()
    assert len(_fresh_tool_rows(tmp_path, "interrupt-b")) == 2


def test_a_replaced_turn_owner_refuses_the_early_write_and_every_later_one(tmp_path):
    agent = _make_agent()
    db, messages = _seeded(agent, tmp_path, "stale-owner")
    old, new = f"pid={os.getpid()}:turn=old", f"pid={os.getpid()}:turn=new"  # live holders: never reclaimed as dead
    assert db.coordination.try_acquire_turn_lease(session_id="stale-owner", holder=old)
    agent._active_session_turn_lease_holder = old

    def _takeover():  # a newer owner claims the conversation before B's result is written
        db.coordination.release_turn_lease(session_id="stale-owner", holder=old)
        assert db.coordination.try_acquire_turn_lease(session_id="stale-owner", holder=new)

    agent.tool_complete_callback = MagicMock()
    with _Batch(agent, messages, on_b=_takeover) as batch:
        assert _wait_until(lambda: getattr(agent, "_incremental_persistence_failed", False))
        assert agent._last_persistence_error_cause == "turn_lease"
        batch.finish()

    assert _fresh_tool_rows(tmp_path, "stale-owner") == []
    assert not any(m.get("role") == "tool" for m in messages)
    agent.tool_complete_callback.assert_not_called()


def test_failed_early_write_lands_nothing_and_projects_nothing():
    agent = _make_agent()
    messages: list = []
    flushed: list = []

    def _flush(batch_messages, conversation_history=None):
        flushed.append([m.get("tool_call_id") for m in batch_messages])
        return False

    agent._flush_messages_to_session_db = MagicMock(side_effect=_flush)
    agent.tool_complete_callback = MagicMock()
    with _Batch(agent, messages) as batch:
        assert _wait_until(lambda: getattr(agent, "_incremental_persistence_failed", False))
        batch.finish()

    assert flushed == [["call_B"]]  # the ahead write was the only attempt; A's in-order write never ran
    assert messages == []
    agent.tool_complete_callback.assert_not_called()


def _tool(call_id, content="r"):
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def _assistant(*ids):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": i, "type": "function", "function": {"name": "t", "arguments": "{}"}} for i in ids]}


def test_replay_pass_restores_call_order_of_a_finish_order_run():
    stored = [{"role": "user", "content": "go"}, _assistant("a", "b", "c"), _tool("c"), _tool("a"), _tool("b"),
              {"role": "assistant", "content": "done"}]
    ordered, repairs = order_tool_results_by_call(stored)
    assert repairs == 1
    assert [m.get("tool_call_id") for m in ordered] == [None, None, "a", "b", "c", None]
    assert [m.get("tool_call_id") for m in stored][2:5] == ["c", "a", "b"]  # input list untouched

    live = list(stored)
    assert repair_message_sequence(None, live) == 1
    assert [m.get("tool_call_id") for m in live][2:5] == ["a", "b", "c"]


@pytest.mark.parametrize("run", [
    [_tool("a"), _tool("b")],                  # already in call order
    [_tool("b"), _tool("zzz")],               # a result that pairs with no call
    [_tool("b"), _tool("b")],                 # the same call answered twice
    [_tool("b")],                             # a single result
])
def test_replay_pass_leaves_ordered_or_ambiguous_runs_as_stored(run):
    stored = [_assistant("a", "b"), *run]
    ordered, repairs = order_tool_results_by_call(stored)
    assert repairs == 0 and ordered is stored


def test_replay_pass_never_moves_results_across_a_user_row():
    stored = [_assistant("a", "b"), _tool("b"), {"role": "user", "content": "steer"}, _tool("a")]
    ordered, repairs = order_tool_results_by_call(stored)
    assert repairs == 0 and ordered is stored
