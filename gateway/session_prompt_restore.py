"""The session owner's side of the prompt ledger (``gateway/session_prompt_ledger.py``).

Opening a prompt stamps ``created_at`` and ``deadline_at`` on what viewers get, so a reconnecting
viewer counts down from the original deadline. It also records the prompt durably, outside every
in-memory lock and off the event loop. An approval's wait ending by any path (a native tap, a
timeout, a withdrawal) settles its record before the agent thread acts on it. ``respond`` runs each
answer through the ledger first, so a repeat, a late answer or an answer for another generation is
refused even when it arrives after an owner restart. A clarify question an earlier owner asked is
restored on attach, with its choices and remaining time, and its one accepted answer is admitted as the
person's next input. That input is keyed by the prompt id, so a lost acknowledgement replays the same
admission instead of a second one. At owner start every approval of an earlier owner is invalidated:
consent given to a process that died is never applied by its successor.

A ledger the store cannot read or write leaves the live prompt to the in-memory waiter, which
arbitrates within one process as it did before.
"""
from __future__ import annotations

import asyncio
import logging
import time

from gateway import session_prompt_ledger as ledger
from gateway.session_persistence import authority_persistence
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)
_RESTORED_REQUEST_PREFIX = 'clarify-restored:'


def _deadline(created_at, timeout_s):
    return created_at + timeout_s if isinstance(timeout_s, (int, float)) and timeout_s > 0 else None


def _quietly(write):
    try:
        write()
    except Exception:  # health: allow BLE001 -- the ledger never breaks a live prompt or an owner start
        logger.warning('prompt ledger write failed; the live prompt keeps its in-memory waiter', exc_info=True)


def _state_meta(authority):
    return authority_persistence(authority).state_meta


def _write(write):
    """Run a ledger write now on an agent thread, or in a worker when called on the event loop."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        _quietly(write)
        return
    loop.run_in_executor(None, _quietly, write)


def open_approval(authority, session_id, generation, route, data, *, timeout_s=None):
    """Publish an approval prompt for *generation* (``SessionAuthority.register_approval``) and record it."""
    from approval.gate import observe_gateway_settle
    from gateway.session_prompt_hooks import control_opened
    live = authority.sessions[session_id]
    created_at = time.time()
    deadline_at = _deadline(created_at, timeout_s if timeout_s is not None else data.get('timeout_s'))
    shown = {}

    def register():
        shown.update(live.controls.register(session_id, route, generation, data, timeout_s=timeout_s,
                                            created_at=created_at, deadline_at=deadline_at))
        control_opened(authority, session_id, live.controls, data['request_id'])

    authority.with_running_generation(session_id, generation, register)
    prompt_id = data['request_id']

    def write():
        state_meta = _state_meta(authority)
        ledger.record_open(state_meta, session_id=session_id, kind='approval', prompt_id=prompt_id,
                           generation=generation, epoch=authority.epoch, choices=shown.get('choices'),
                           created_at=created_at, deadline_at=deadline_at, route=route,
                           operation=ledger.operation_digest(data.get('command', ''), data.get('description', '')))
        # The wait can end on a native tap before this observer is attached: settle at once then, or
        # the record would claim a wait that never ended.
        if not observe_gateway_settle(route, prompt_id, lambda _reason: settle_prompt(authority, session_id, prompt_id)):
            if prompt_id not in live.controls.remote_responders:
                ledger.settle(state_meta, session_id, prompt_id)
    _write(write)


def open_clarify(authority, session_id, generation, entry, *, timeout_s=None):
    """Publish a clarify prompt for *generation* (``SessionAuthority.register_clarify``) and record it."""
    from gateway.session_prompt_hooks import control_opened
    live = authority.sessions[session_id]
    created_at = time.time()
    deadline_at = _deadline(created_at, timeout_s)
    shown = {}

    def register():
        shown.update(live.controls.register_clarify(session_id, generation, entry, timeout_s=timeout_s,
                                                    created_at=created_at, deadline_at=deadline_at))
        control_opened(authority, session_id, live.controls, entry.clarify_id)

    authority.with_running_generation(session_id, generation, register)
    _write(lambda: ledger.record_open(
        _state_meta(authority), session_id=session_id, kind='clarify', prompt_id=entry.clarify_id, generation=generation,
        epoch=authority.epoch, choices=shown.get('choices'), created_at=created_at, deadline_at=deadline_at,
        question=shown.get('question', ''), multi_select=bool(shown.get('multi_select'))))


def settle_prompt(authority, session_id, prompt_id):
    """The live wait for *prompt_id* ended (answered natively, timed out or withdrawn)."""
    _write(lambda: ledger.settle(_state_meta(authority), session_id, prompt_id))


def reconcile_owner_prompts(persistence, epoch):
    """Owner start (a worker thread): invalidate every earlier owner's approvals, expire missed deadlines."""
    _quietly(lambda: ledger.reconcile_at_boot(persistence.state_meta, epoch=epoch, now=time.time()))


def restored_prompts(authority, session_id) -> tuple[dict, ...]:
    """Worker read for ``attach``: clarify questions an earlier owner of *session_id* left open."""
    try:
        return ledger.restorable(_state_meta(authority), session_id, epoch=authority.epoch, now=time.time())
    except Exception:  # health: allow BLE001 -- a ledger read never fails an attach
        logger.debug('restoring open prompts failed for %s', session_id, exc_info=True)
        return ()


async def gate_answer(authority, actor, ref, generation, prompt_id, response, kind):
    """``respond``'s ledger step: its receipt when the ledger decides the answer, else None so the
    live waiter takes it. Refusals propagate. *actor* is already authorized and attached."""
    field = 'answer' if kind == 'clarify' else 'choice'
    if (not isinstance(prompt_id, str) or not prompt_id or not isinstance(response, dict)
            or set(response) != {field} or not isinstance(response[field], str)):
        return None  # malformed: the live path refuses it as before
    value = response[field]
    live = authority.sessions[ref.session_id]
    if kind == 'clarify' and prompt_id not in live.controls.pending:
        restorable = await asyncio.to_thread(restored_prompts, authority, ref.session_id)
        if any(prompt['prompt_id'] == prompt_id for prompt in restorable):
            # A restored question's answer is admitted as this person's input: authorize that first.
            authority.authorize(actor, ref, 'session:submit')
    try:
        verdict, record = await asyncio.to_thread(
            lambda: ledger.answer(_state_meta(authority), ref.session_id, prompt_id, kind=kind, generation=generation,
                                  epoch=authority.epoch, now=time.time(), choice=value if kind == 'approval' else None,
                                  value=value if kind == 'clarify' else None))
    except AuthorityRefusal as exc:
        if exc.reason != 'storage_unavailable' or exc.field != 'prompt_ledger':
            raise
        return None
    except Exception:  # health: allow BLE001 -- an unreadable ledger leaves the answer to the live waiter
        logger.warning('prompt ledger unavailable; %s answered in memory only', prompt_id, exc_info=True)
        return None
    restored = record is not None and record.get('owner_epoch') not in (None, authority.epoch)
    if verdict == 'untracked' or (verdict == 'accepted' and not restored):
        return None
    if restored and kind == 'clarify' and (verdict == 'accepted' or ledger.same_answer(record, value)):
        await _admit_restored_answer(authority, actor, ref, record, value)
    return {'status': 'resolved' if verdict == 'accepted' else 'already_resolved', 'prompt_id': prompt_id}


async def _admit_restored_answer(authority, actor, ref, record, value):
    """Queue a restored question's answer as the person's next input, keyed by the prompt id: a retry
    after a lost acknowledgement replays this exact admission. A skipped question (blank) adds nothing."""
    if not value.strip():
        return
    from gateway.session_contract import Submission
    question = str(record.get('question') or '').strip()
    text = f'(Reply to your question: {question})\n{value}' if question else value
    await authority.submit(actor, Submission(request_id=_RESTORED_REQUEST_PREFIX + record['prompt_id'], ref=ref,
                                             payload={'text': text}, intent='queue'))
