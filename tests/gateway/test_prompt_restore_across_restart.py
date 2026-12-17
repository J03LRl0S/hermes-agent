"""Open prompts across viewer reconnects and real owner restarts (``gateway/session_prompt_restore.py``).

A real ``SessionAuthority`` over a real state.db with a running claim opens the prompts through the
same ``register_clarify`` / ``register_approval`` calls the turn's agent thread makes; every answer goes
through ``SessionAuthority.respond`` as a client's ``clarify.respond`` / ``approval.respond`` does, and
the restored question comes from ``attach``'s snapshot. A restart is a new runner, a new epoch and
the same store, as in ``test_unviewed_completion_notes``.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from approval import clarify_gateway, gate as approval
from approval.gateway_wait import _ApprovalEntry
from gateway.session_contract import SessionActor
from persistence.core.errors import AuthorityRefusal, FenceStale
from persistence_assembly import close_stores_under
from tests.gateway.test_session_end_delegations import _local
from tests.gateway.test_unviewed_completion_notes import _restart

CAPS = frozenset({'session:create', 'session:submit', 'session:read', 'session:respond', 'session:approve'})
ACTOR = SessionActor('test-owner', 'default', CAPS, 'fixture')


async def _running_turn(authority, ref):
    store = authority.persistence
    store.admissions.admit(epoch=authority.epoch, principal_id='test-owner', session_id=ref.session_id,
                           request_id='turn', payload={'text': 'deploy it'})
    return store.admissions.claim(epoch=authority.epoch, session_id=ref.session_id).generation


async def _clarify(authority, ref, generation, clarify_id, timeout_s=600):
    route = authority.sessions[ref.session_id].route
    entry = clarify_gateway.register(clarify_id, route, 'Deploy where?', ['staging', 'prod'])
    # The agent thread opens prompts, never the loop.
    await asyncio.to_thread(authority.register_clarify, ref.session_id, generation, entry, timeout_s=timeout_s)
    return entry


async def _approval(authority, ref, generation):
    route = authority.sessions[ref.session_id].route
    entry = _ApprovalEntry({'command': 'rm -rf build', 'description': 'dangerous', 'timeout_s': 600})
    approval._gateway_queues.setdefault(route, []).append(entry)
    await asyncio.to_thread(authority.register_approval, ref.session_id, generation, route, entry.data)
    return entry


def _restored_admissions(authority, ref):
    return [r for r in authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
            if r.request_id.startswith('clarify-restored:')]


@pytest.fixture()
def owner(tmp_path, monkeypatch):
    state = {}

    async def start():
        runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
        state.update(authority=authority, route=authority.sessions[ref.session_id].route)
        return runner, authority, ref
    yield start
    approval._gateway_queues.pop(state.get('route'), None)
    clarify_gateway.clear_session(state.get('route'))
    if 'authority' in state:
        close_stores_under(state['authority'].persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_a_reconnecting_viewer_counts_down_from_the_original_deadline(owner, monkeypatch):
    _runner, authority, ref = await owner()
    generation = await _running_turn(authority, ref)
    await _clarify(authority, ref, generation, 'q-live')
    [shown] = (await authority.attach(ACTOR, ref, history=False)).prompts
    assert shown['deadline_at'] == shown['created_at'] + 600 and 0 < shown['remaining_s'] <= 600
    later = SimpleNamespace(time=lambda: shown['created_at'] + 100)  # the snapshot's clock, 100 s on
    monkeypatch.setattr('gateway.session_pending_controls.time', later)
    [reshown] = (await authority.attach(ACTOR, ref, history=False)).prompts  # the viewer reconnects
    assert reshown['deadline_at'] == shown['deadline_at'], 'the deadline is never reset'
    assert reshown['remaining_s'] == pytest.approx(500)


@pytest.mark.asyncio
async def test_a_live_prompt_takes_one_answer_and_refuses_a_late_one(owner, monkeypatch):
    _runner, authority, ref = await owner()
    generation = await _running_turn(authority, ref)
    entry = await _clarify(authority, ref, generation, 'q-once')
    await authority.attach(ACTOR, ref, history=False)
    reply = await authority.respond(ACTOR, ref, generation, 'q-once', {'answer': 'staging'}, kind='clarify')
    assert reply['status'] == 'resolved' and entry.response == 'staging'
    entry.event.clear()  # even a waiter still listening never hears a second answer
    again = await authority.respond(ACTOR, ref, generation, 'q-once', {'answer': 'prod'}, kind='clarify')
    assert again['status'] == 'already_resolved' and entry.response == 'staging'

    late = await _clarify(authority, ref, generation, 'q-late', timeout_s=60)
    [deadline] = [p['deadline_at'] for p in (await authority.attach(ACTOR, ref, history=False)).prompts
                  if p['prompt_id'] == 'q-late']
    monkeypatch.setattr('gateway.session_prompt_restore.time', SimpleNamespace(time=lambda: deadline + 1))
    with pytest.raises(AuthorityRefusal) as refused:
        await authority.respond(ACTOR, ref, generation, 'q-late', {'answer': 'staging'}, kind='clarify')
    assert (refused.value.reason, refused.value.field) == ('stale_generation', 'deadline_at')
    assert not late.event.is_set(), 'the waiter was still open; the deadline alone refused it'


@pytest.mark.asyncio
async def test_a_question_survives_two_restarts_and_its_one_answer_is_admitted_once(owner, tmp_path, monkeypatch):
    _runner, authority, ref = await owner()
    generation = await _running_turn(authority, ref)
    shown = await _clarify(authority, ref, generation, 'q-restart')
    old_approval = await _approval(authority, ref, generation)
    [before] = [p for p in (await authority.attach(ACTOR, ref, history=False)).prompts if p['kind'] == 'clarify']

    _runner, authority = await _restart(tmp_path, monkeypatch, authority)
    restored = (await authority.attach(ACTOR, ref, history=False)).prompts
    assert [p['prompt_id'] for p in restored] == ['q-restart'], 'the question is back; the approval is not'
    [question] = restored
    assert question['restored'] is True and question['choices'] == ['staging', 'prod']
    assert question['deadline_at'] == before['deadline_at'] and question['remaining_s'] <= before['remaining_s']

    with pytest.raises(FenceStale) as stale_epoch:
        await authority.respond(ACTOR, ref, generation, old_approval.data['request_id'], {'choice': 'once'})
    assert stale_epoch.value.reason == 'stale_epoch', 'consent given to the dead owner is never applied'
    with pytest.raises(AuthorityRefusal) as stale:
        await authority.respond(ACTOR, ref, generation + 1, 'q-restart', {'answer': 'staging'}, kind='clarify')
    assert stale.value.reason == 'stale_generation'
    assert (await authority.respond(ACTOR, ref, generation, 'q-restart', {'answer': 'staging'},
                                    kind='clarify'))['status'] == 'resolved'
    for retry in ('staging', 'prod'):  # an exact retry (a lost acknowledgement) and a second answer
        reply = await authority.respond(ACTOR, ref, generation, 'q-restart', {'answer': retry}, kind='clarify')
        assert reply['status'] == 'already_resolved'
    [admitted] = _restored_admissions(authority, ref)
    assert admitted.principal_id == 'test-owner' and admitted.payload['text'].endswith('\nstaging')
    assert shown.response is None, 'the dead owner\'s waiter is never answered'

    _runner, authority = await _restart(tmp_path, monkeypatch, authority)
    assert (await authority.attach(ACTOR, ref, history=False)).prompts == ()
    assert (await authority.respond(ACTOR, ref, generation, 'q-restart', {'answer': 'staging'},
                                    kind='clarify'))['status'] == 'already_resolved'
    assert len(_restored_admissions(authority, ref)) == 1


@pytest.mark.asyncio
async def test_an_approval_answered_natively_is_settled_before_the_agent_acts(owner):
    from gateway import session_prompt_ledger as ledger
    _runner, authority, ref = await owner()
    generation = await _running_turn(authority, ref)
    entry = await _approval(authority, ref, generation)
    route, request_id = authority.sessions[ref.session_id].route, entry.data['request_id']
    approval.resolve_gateway_approval(route, 'once', request_id=request_id)  # a chat button tap
    # The agent thread's wait then runs the settle observers (``gateway_wait._drop_entry``) before it
    # acts on the grant: run them as it does, off the loop.
    assert entry.observers, 'the ledger observes the wait'
    for hook in entry.observers:
        await asyncio.to_thread(hook, 'resolved')
    record = ledger._find(ledger._decode(authority.persistence.state_meta.get(ledger.KEY_PREFIX + ref.session_id)),
                          request_id)
    assert record['state'] == ledger.SETTLED, 'a later reissue cannot claim the action never started'
