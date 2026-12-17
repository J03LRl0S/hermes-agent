"""Durable records of the prompts a session owner opened for a person: approvals and clarify questions.

``PendingControls`` (``gateway/session_pending_controls.py``) keeps the live prompt and its native
waiter in memory, so an owner restart lost the question and a reconnecting viewer had no deadline to
count down from. This ledger keeps one ``state_meta`` value per session (key
``gateway.prompts.v1.<session_id>``) listing the prompts that session's owners opened: ``kind``,
``prompt_id``, ``execution_generation``, the asking owner's epoch, ``choices``, ``created_at`` and
``deadline_at``. Answer values are never stored; a clarify answer is kept as a digest only.

- An answer is accepted once. The first write from ``open`` to ``answered`` wins; a repeat reads
  ``already_resolved``. An answer naming another execution generation is ``stale_generation``. An
  answer after ``deadline_at`` is refused (``stale_generation``, ``field='deadline_at'``), and no
  writer moves a deadline.
- An approval never outlives the owner that asked. Answering an approval opened under an earlier epoch
  is ``stale_epoch`` and invalidates it; :func:`reconcile_at_boot` invalidates the rest.
- A clarify question from an earlier epoch can be restored until its deadline (:func:`restorable`): the
  same choices, with the time that remains.
- :func:`reissue_approval` is the only way to ask again for an invalidated approval. The record must
  prove the earlier wait never ended (an invalidated record was still ``open``, so no grant was
  given and the action waiting on it never ran). The caller must also pass the actor's current
  entitlement, and the operation digest and route must match the original. The original deadline
  must not have passed, and the fresh prompt cannot outlast it.

One gateway owns a profile's store at a time (epoch-fenced). The module lock serializes its writers,
and every update is a compare-and-set (``StateMetaRepository.replace``), so a writer that read an
older value loses and retries.
"""
from __future__ import annotations

import hashlib
import json
import threading

from persistence.core.errors import AuthorityRefusal, FenceStale, StaleFenceKind

KEY_PREFIX = 'gateway.prompts.v1.'
OPEN, ANSWERED, SETTLED, EXPIRED, INVALIDATED, REISSUED = (
    'open', 'answered', 'settled', 'expired', 'invalidated', 'reissued')
# Settled records kept for duplicate rejection; open records are never evicted.
RETAINED_SETTLED = 16
_CAS_ATTEMPTS = 8
_lock = threading.Lock()


def operation_digest(command: str, description: str = '') -> str:
    """The exact operation an approval asked about, as a digest that holds no command text."""
    return hashlib.sha256(json.dumps([command or '', description or '']).encode()).hexdigest()


def _digest(value: str | None) -> str:
    return hashlib.sha256((value or '').encode()).hexdigest()


def _key(session_id: str) -> str:
    if not isinstance(session_id, str) or not session_id:
        raise ValueError('session_id')
    return KEY_PREFIX + session_id


def _decode(raw):
    try:
        records = json.loads(raw) if raw else []
    except (TypeError, ValueError):
        return []
    return [r for r in records if isinstance(r, dict) and isinstance(r.get('prompt_id'), str)] \
        if isinstance(records, list) else []


def _bounded(records):
    settled = [r for r in records if r.get('state') != OPEN]
    drop = {id(r) for r in settled[:max(0, len(settled) - RETAINED_SETTLED)]}
    return [r for r in records if id(r) not in drop]


def _find(records, prompt_id):
    return next((r for r in records if r['prompt_id'] == prompt_id), None)


def _update(state_meta, session_id, change):
    """Apply ``change(records) -> (records | None, result)`` as one compare-and-set; None writes nothing."""
    key = _key(session_id)
    with _lock:
        for _ in range(_CAS_ATTEMPTS):
            raw = state_meta.get(key)
            records, result = change(_decode(raw))
            if records is None:
                return result
            value = json.dumps(_bounded(records), separators=(',', ':'), sort_keys=True)
            if raw is None:
                state_meta.set(key, value)
                return result
            if state_meta.replace(key, raw, value):
                return result
    raise AuthorityRefusal('storage_unavailable', field='prompt_ledger', detail='the prompt record kept changing')


def record_open(state_meta, *, session_id, kind, prompt_id, generation, epoch, choices, created_at,
                deadline_at=None, question=None, multi_select=None, operation=None, route=None) -> bool:
    """Record a prompt the owner just opened. A prompt id already recorded (answered first, or a repeat)
    keeps its record: False, nothing written."""
    record = {'kind': kind, 'prompt_id': prompt_id, 'session_id': session_id,
              'execution_generation': generation, 'owner_epoch': epoch, 'choices': list(choices or ()),
              'created_at': created_at, 'deadline_at': deadline_at, 'state': OPEN}
    extra = {'question': question, 'multi_select': multi_select, 'operation': operation, 'route': route}
    record.update({k: v for k, v in extra.items() if v is not None})

    def change(records):
        if _find(records, prompt_id) is not None:
            return None, False
        return [*records, record], True
    return _update(state_meta, session_id, change)


def settle(state_meta, session_id, prompt_id, *, state=SETTLED) -> bool:
    """An open prompt's wait ended without an answer through this ledger (a native tap, a timeout, a
    withdrawal). True when an open record changed. An unknown id is recorded settled, so a late
    :func:`record_open` cannot reopen it."""
    def change(records):
        found = _find(records, prompt_id)
        if found is None:
            return [*records, {'prompt_id': prompt_id, 'session_id': session_id, 'state': state}], False
        if found['state'] != OPEN:
            return None, False
        found['state'] = state
        return records, True
    return _update(state_meta, session_id, change)


def _late(found, now):
    return found.get('deadline_at') is not None and now >= found['deadline_at']


def _check_answer(found, *, kind, generation, epoch, now, choice):
    """The refusal an answer to *found* gets, or the state it moves the record to (None: no write)."""
    if found.get('kind') not in (None, kind):
        raise AuthorityRefusal('invalid_params', field='kind')
    if found.get('execution_generation') not in (None, generation):
        raise AuthorityRefusal('stale_generation', field='execution_generation')
    if found['state'] == INVALIDATED or (
            kind == 'approval' and found['state'] == OPEN and found.get('owner_epoch') != epoch):
        return INVALIDATED  # an approval never outlives the owner that asked: refused stale_epoch
    if found['state'] == EXPIRED or (found['state'] == OPEN and _late(found, now)):
        return EXPIRED
    if found['state'] != OPEN:
        if found['state'] == SETTLED and found.get('owner_epoch') not in (None, epoch):
            raise AuthorityRefusal('stale_generation', field='prompt_id')
        return None
    if kind == 'approval' and choice not in found.get('choices', ()):
        raise AuthorityRefusal('invalid_params', field='choice')
    return ANSWERED


def answer(state_meta, session_id, prompt_id, *, kind, generation, epoch, now, choice=None, value=None):
    """Accept one answer for *prompt_id*: ``(verdict, record)`` with verdict ``accepted`` (this call
    won), ``already_resolved`` (an earlier answer or settlement did) or ``untracked`` (no record; the
    in-memory waiter arbitrates alone, and a settled marker keeps a late :func:`record_open` out).
    Refuses ``stale_generation`` for another generation or a missed deadline, ``stale_epoch`` for an
    approval opened under an earlier owner, ``invalid_params`` for a choice the prompt never offered."""
    def change(records):
        found = _find(records, prompt_id)
        if found is None:
            records.append({'prompt_id': prompt_id, 'session_id': session_id, 'state': SETTLED})
            return records, ('untracked', None)
        verdict = _check_answer(found, kind=kind, generation=generation, epoch=epoch, now=now, choice=choice)
        if verdict is None:
            return None, ('already_resolved', dict(found))
        if found['state'] != verdict:
            found['state'], found['settled_at'] = verdict, now
            if verdict == ANSWERED:
                found.update({'choice': choice} if kind == 'approval' else {'answer_digest': _digest(value)})
            return records, (verdict, dict(found))
        return None, (verdict, dict(found))
    verdict, record = _update(state_meta, session_id, change)
    if verdict == INVALIDATED:
        raise FenceStale(StaleFenceKind.STALE_EPOCH, 'prompt', prompt_id)
    if verdict == EXPIRED:
        raise AuthorityRefusal('stale_generation', field='deadline_at', detail='the prompt expired before this answer')
    return ('accepted' if verdict == ANSWERED else verdict), record


def same_answer(record, value) -> bool:
    """*value* is the answer *record* accepted (an exact retry of a clarify answer)."""
    return bool(record) and record.get('answer_digest') == _digest(value)


def _reconcile_records(records, *, epoch, now):
    changed = False
    for found in records:
        if found['state'] != OPEN:
            continue
        if found.get('kind') == 'approval' and found.get('owner_epoch') != epoch:
            found.update(state=INVALIDATED, settled_at=now)
            changed = True
        elif _late(found, now):
            found.update(state=EXPIRED, settled_at=now)
            changed = True
    return changed


def reconcile_at_boot(state_meta, *, epoch, now) -> int:
    """At owner start: every open approval of an earlier epoch becomes ``invalidated`` and every open
    prompt past its deadline ``expired``. Returns the sessions whose records changed."""
    changed = 0
    for entry in state_meta.list_prefix(KEY_PREFIX):
        session_id = entry.key[len(KEY_PREFIX):]
        if not session_id or not entry.key.startswith(KEY_PREFIX):
            continue  # the prefix read matches ASCII letters either case; only this module's keys

        def change(records):
            return (records, True) if _reconcile_records(records, epoch=epoch, now=now) else (None, False)
        changed += bool(_update(state_meta, session_id, change))
    return changed


def restorable(state_meta, session_id, *, epoch, now) -> tuple[dict, ...]:
    """The clarify questions an earlier owner of *session_id* asked that are still open and inside their
    deadline: choices, question and the original deadline with the seconds left (never reset). A read:
    nothing is written. Approvals are never restorable."""
    views = []
    for found in _decode(state_meta.get(_key(session_id))):
        if (found['state'] != OPEN or found.get('kind') != 'clarify' or found.get('owner_epoch') == epoch
                or _late(found, now)):
            continue
        deadline = found.get('deadline_at')
        views.append({'kind': 'clarify', 'prompt_id': found['prompt_id'],
                      'execution_generation': found['execution_generation'], 'question': found.get('question', ''),
                      'choices': list(found.get('choices', ())), 'multi_select': bool(found.get('multi_select')),
                      'created_at': found.get('created_at'), 'deadline_at': deadline,
                      'remaining_s': None if deadline is None else max(0.0, deadline - now), 'restored': True})
    return tuple(views)


def _check_reissue(found, *, entitled, operation, route, now):
    if found is None or found.get('kind') not in (None, 'approval'):
        raise AuthorityRefusal('not_found', field='prompt_id')
    if found['state'] == REISSUED:
        raise AuthorityRefusal('stale_generation', field='prompt_id', detail='this approval was already asked again')
    if found['state'] != INVALIDATED:
        # Answered or settled: a grant may have been given, so the action may have started.
        raise AuthorityRefusal('unknown_execution', field='dispatch',
                               detail='the earlier approval wait ended; the action may have started')
    if not entitled:
        raise AuthorityRefusal('permission_denied', field='actor')
    if operation != found.get('operation'):
        raise AuthorityRefusal('stale_generation', field='operation', detail='a different operation')
    if route != found.get('route'):
        raise AuthorityRefusal('stale_generation', field='route', detail='a different route')
    if _late(found, now):
        raise AuthorityRefusal('stale_generation', field='deadline_at', detail='the approval expired')


def reissue_approval(state_meta, session_id, prompt_id, *, epoch, generation, new_prompt_id, operation, route,
                     entitled, now, timeout_s=None) -> dict:
    """Open a fresh approval prompt in place of the invalidated *prompt_id* (see the module docstring).
    The old record becomes ``reissued`` in the same write, so one invalidated approval is asked again at
    most once. Returns the new open record; refusals name the check that failed."""
    def change(records):
        found = _find(records, prompt_id)
        _check_reissue(found, entitled=entitled, operation=operation, route=route, now=now)
        if _find(records, new_prompt_id) is not None:
            raise AuthorityRefusal('invalid_params', field='new_prompt_id')
        deadlines = [d for d in (found.get('deadline_at'), None if timeout_s is None else now + timeout_s)
                     if d is not None]
        fresh = {**{k: found[k] for k in ('kind', 'session_id', 'choices', 'operation', 'route') if k in found},
                 'prompt_id': new_prompt_id, 'execution_generation': generation, 'owner_epoch': epoch,
                 'created_at': now, 'deadline_at': min(deadlines) if deadlines else None, 'state': OPEN,
                 'reissues': prompt_id}
        found.update(state=REISSUED, settled_at=now, reissued_as=new_prompt_id)
        return [*records, fresh], dict(fresh)
    return _update(state_meta, session_id, change)
