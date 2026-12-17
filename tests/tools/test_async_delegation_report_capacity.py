"""A dispatch the delegation ledger refuses for report capacity (``delegation_capacity``) is rejected before its runner
starts, and the refusal retracts nothing: the ledger wrote no row, so an earlier row of the same id must stay.
These tests write real rows into a temp ``state.db`` through the module's own persistence calls.
"""

import pytest

from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from agent.subagents import background as ad
from persistence.authority import coordination as coordination_spec


@pytest.fixture(autouse=True)
def home(tmp_path):
    ad._reset_for_tests()
    token = set_hermes_home_override(str(tmp_path))
    yield tmp_path
    reset_hermes_home_override(token)
    ad._reset_for_tests()


def _seed(delegation_id: str, goal: str) -> None:
    ad._persist_dispatch({"delegation_id": delegation_id, "session_key": "", "origin_ui_session_id": "ui-1",
                          "parent_session_id": "agent-1", "dispatched_at": 1.0, "goal": goal})


def _inflight_goals() -> dict:
    with ad._ledger() as store:
        return {row.delegation_id: row.task.get("goal") for row in store.coordination.list_inflight_delegations()}


def test_a_refused_dispatch_rejects_before_the_runner_and_keeps_the_same_id_row(monkeypatch):
    _seed("deleg-same", "earlier")
    _seed("deleg-other", "other")
    monkeypatch.setattr(coordination_spec, "DELEGATION_MAX_DURABLE_PENDING", 1)
    started = []

    def runner():
        started.append(True)
        return {"results": [], "total_duration_seconds": 0}

    handle = ad.dispatch_async_delegation_batch(
        goals=["g"], context=None, toolsets=None, role="leaf", model=None, session_key="", runner=runner,
        delegation_id="deleg-same", max_async_children=3)

    assert handle == {"status": "rejected", "error": ad._REPORTS_FULL_ERROR}
    assert started == [] and not ad._records, "the refused dispatch started work or kept its slot"
    assert _inflight_goals() == {"deleg-same": "earlier", "deleg-other": "other"}
