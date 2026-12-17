"""Durable evidence, committed before a managed worker invokes a tool handler, that the call was dispatched.

The assistant row naming a call is persisted before any tool runs (``agent/turn_tool_round.py``), but that
row alone cannot tell a reader after a worker crash whether the handler started. A worker whose owner asked
for it (``tool_dispatch_v1`` in the hydrated request) commits a ``tool.dispatch`` receipt through its
``RuntimeSessionStore`` immediately before the handler; the receipt is the durable proof that the call may
have run (``WorkerReceiptReads.tool_dispatches``). When that write is not committed, or a Stop arrived
before or during it, the handler is never invoked. In-process sessions record nothing here.
"""
from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

DISPATCH_UNRECORDED = "tool_dispatch_unrecorded"
DISPATCH_INTERRUPTED = "tool_dispatch_interrupted"
_MESSAGES = {
    DISPATCH_UNRECORDED: "Tool was not executed: Hermes could not durably record that it was about to run this call, "
                         "so it never started. Do not assume any effect happened.",
    DISPATCH_INTERRUPTED: "Tool was not executed: the turn was stopped before this call started.",
}


def owner_requests_tool_dispatch(frame: dict) -> bool:
    """Whether the owner's hydrated request asked this worker for ``tool.dispatch`` receipts. An older
    owner refuses the operation, so it never asks and its worker never sends one."""
    asked = json.loads(frame['policy'].get('request_json') or '{}').get('tool_dispatch_v1')
    return isinstance(asked, dict) and asked.get('before_handler') is True


def _refusal(agent: Any, ref: Any, code: str) -> str:
    body = {"error": code, "message": _MESSAGES[code]}
    result = json.dumps(body, ensure_ascii=False)
    ref.emit_post(agent, result, status="blocked", error_type=code, error_message=body["message"])
    return result


def refuse_unrecorded_dispatch(agent: Any, ref: Any) -> str | None:
    """``None`` when the handler of ``ref`` may run now; else the blocked result to return instead of running it.

    Called after every guard, immediately before the handler. Only a store that records dispatches
    (``records_tool_dispatch is True``) is asked; a Stop seen before the write or after it returns, or a write
    that is not committed (storage unavailable, stale epoch or generation, permission refused, no call id),
    blocks the call. A committed record whose call is then blocked is the safe direction: the record means
    "may have run", and the blocked result row that follows settles it as not run.
    """
    store = getattr(agent, "_session_db", None)
    if store is None or getattr(store, "records_tool_dispatch", False) is not True:
        return None
    if getattr(agent, "_interrupt_requested", False):
        return _refusal(agent, ref, DISPATCH_INTERRUPTED)
    if not ref.call_id:
        return _refusal(agent, ref, DISPATCH_UNRECORDED)
    from agent.runtime_session_store import call_off_event_loop
    try:
        call_off_event_loop(store.record_tool_dispatch, agent.session_id, ref.call_id, ref.name)
    except Exception as exc:  # health: allow BLE001 -- any uncommitted record blocks the handler; the store keeps the failure
        logger.warning("tool %s (%s) not dispatched: its dispatch record was not committed: %s", ref.name, ref.call_id, exc)
        return _refusal(agent, ref, DISPATCH_UNRECORDED)
    if getattr(agent, "_interrupt_requested", False):
        return _refusal(agent, ref, DISPATCH_INTERRUPTED)
    return None
