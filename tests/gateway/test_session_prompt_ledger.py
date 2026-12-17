"""The prompt ledger's rules over a real SQLite ``state_meta`` (``gateway/session_prompt_ledger.py``).

Each case reopens the store where a restart matters, so what it reads is what the next owner reads.
"""
from __future__ import annotations

import pytest

from gateway import session_prompt_ledger as ledger
from persistence.core.errors import AuthorityRefusal, FenceStale
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

SID = 'chat'
T0 = 1_000_000.0


@pytest.fixture()
def meta(tmp_path):
    return storage_handle(tmp_path).state_meta


def _clarify(meta, prompt_id='q', *, epoch=1, generation=7, deadline=T0 + 600):
    ledger.record_open(meta, session_id=SID, kind='clarify', prompt_id=prompt_id, generation=generation,
                       epoch=epoch, choices=['staging', 'prod'], created_at=T0, deadline_at=deadline,
                       question='Deploy where?', multi_select=False)


def _approval(meta, prompt_id='p', *, epoch=1, generation=7, deadline=T0 + 600, command='rm -rf build'):
    ledger.record_open(meta, session_id=SID, kind='approval', prompt_id=prompt_id, generation=generation,
                       epoch=epoch, choices=['once', 'deny'], created_at=T0, deadline_at=deadline, route='route',
                       operation=ledger.operation_digest(command, 'dangerous'))


def _answer(meta, prompt_id='q', *, kind='clarify', generation=7, epoch=1, now=T0 + 1, value='staging'):
    return ledger.answer(meta, SID, prompt_id, kind=kind, generation=generation, epoch=epoch, now=now,
                         choice=value if kind == 'approval' else None, value=value if kind == 'clarify' else None)


def test_one_answer_is_accepted_and_a_repeat_is_already_resolved(meta):
    _clarify(meta)
    verdict, record = _answer(meta)
    assert verdict == 'accepted' and record['state'] == ledger.ANSWERED
    assert ledger.same_answer(record, 'staging')
    assert 'answer' not in record and 'value' not in record
    assert 'staging' not in str({k: v for k, v in record.items() if k != 'choices'}), 'only a digest is kept'
    assert _answer(meta, value='prod')[0] == 'already_resolved'


def test_a_stale_generation_and_a_late_answer_are_refused_without_consuming_it(meta):
    _clarify(meta)
    with pytest.raises(AuthorityRefusal) as stale:
        _answer(meta, generation=8)
    assert (stale.value.reason, stale.value.field) == ('stale_generation', 'execution_generation')
    assert _answer(meta)[0] == 'accepted', 'a refused stale answer consumed nothing'
    _clarify(meta, 'late', deadline=T0 + 5)
    with pytest.raises(AuthorityRefusal) as late:
        _answer(meta, 'late', now=T0 + 5)
    assert (late.value.reason, late.value.field) == ('stale_generation', 'deadline_at')
    with pytest.raises(AuthorityRefusal):
        _answer(meta, 'late', now=T0 + 1)  # expiry is recorded: an earlier clock cannot reopen it


def test_an_unrecorded_prompt_is_untracked_and_a_late_open_cannot_reopen_it(meta):
    assert _answer(meta, 'ghost') == ('untracked', None)
    assert ledger.record_open(meta, session_id=SID, kind='clarify', prompt_id='ghost', generation=7, epoch=1,
                              choices=[], created_at=T0) is False
    assert ledger.restorable(meta, SID, epoch=2, now=T0) == ()


def test_an_approval_never_outlives_its_owner(meta):
    _approval(meta)
    with pytest.raises(AuthorityRefusal) as invalid:
        _answer(meta, 'p', kind='approval', value='maybe')
    assert invalid.value.reason == 'invalid_params', 'a choice the prompt never offered'
    with pytest.raises(FenceStale) as stale:
        _answer(meta, 'p', kind='approval', value='once', epoch=2)
    assert stale.value.reason == 'stale_epoch'
    with pytest.raises(FenceStale):
        _answer(meta, 'p', kind='approval', value='once', epoch=1)  # invalidated for good, even for its own epoch


def test_boot_reconcile_invalidates_earlier_approvals_and_expires_missed_deadlines(tmp_path):
    first = storage_handle(tmp_path).state_meta
    _approval(first)
    _clarify(first, 'open')
    _clarify(first, 'missed', deadline=T0 + 5)
    second = storage_handle(tmp_path).state_meta  # the next owner's handle on the same state.db
    assert ledger.reconcile_at_boot(second, epoch=2, now=T0 + 10) == 1
    assert ledger.reconcile_at_boot(second, epoch=2, now=T0 + 10) == 0, 'a second boot changes nothing'
    with pytest.raises(FenceStale):
        _answer(second, 'p', kind='approval', value='once', epoch=2)
    [restored] = ledger.restorable(second, SID, epoch=2, now=T0 + 10)
    assert restored['prompt_id'] == 'open' and restored['restored'] is True
    assert restored['choices'] == ['staging', 'prod'] and restored['question'] == 'Deploy where?'


def test_a_restored_question_keeps_its_original_deadline(meta):
    _clarify(meta)
    assert ledger.restorable(meta, SID, epoch=1, now=T0 + 1) == (), 'the live owner shows its own prompt'
    first = ledger.restorable(meta, SID, epoch=2, now=T0 + 100)[0]
    later = ledger.restorable(meta, SID, epoch=3, now=T0 + 400)[0]
    assert first['deadline_at'] == later['deadline_at'] == T0 + 600
    assert (first['remaining_s'], later['remaining_s']) == (500.0, 200.0)
    assert ledger.restorable(meta, SID, epoch=3, now=T0 + 600) == ()
    assert _answer(meta, epoch=3, now=T0 + 400)[0] == 'accepted', 'a later owner accepts the one answer'
    assert ledger.restorable(meta, SID, epoch=4, now=T0 + 401) == ()


def test_reissue_needs_a_wait_that_never_ended_and_the_same_operation_route_and_window(meta):
    _approval(meta)
    _approval(meta, 'granted', command='git push --force')
    assert _answer(meta, 'granted', kind='approval', value='once')[0] == 'accepted'
    ledger.reconcile_at_boot(meta, epoch=2, now=T0 + 10)
    base = dict(epoch=2, generation=9, operation=ledger.operation_digest('rm -rf build', 'dangerous'),
                route='route', entitled=True, now=T0 + 10, new_prompt_id='fresh')

    def refused(prompt_id='p', **over):
        with pytest.raises(AuthorityRefusal) as exc:
            ledger.reissue_approval(meta, SID, prompt_id, **{**base, **over})
        return exc.value.reason, exc.value.field
    assert refused('granted', operation=ledger.operation_digest('git push --force', 'dangerous')) == (
        'unknown_execution', 'dispatch'), 'an answered approval may have let the action start'
    assert refused(entitled=False) == ('permission_denied', 'actor')
    assert refused(operation=ledger.operation_digest('rm -rf /', 'dangerous')) == ('stale_generation', 'operation')
    assert refused(route='another-chat') == ('stale_generation', 'route')
    assert refused(now=T0 + 600) == ('stale_generation', 'deadline_at')
    fresh = ledger.reissue_approval(meta, SID, 'p', **{**base, 'timeout_s': 10_000})
    assert (fresh['prompt_id'], fresh['owner_epoch'], fresh['state']) == ('fresh', 2, ledger.OPEN)
    assert fresh['deadline_at'] == T0 + 600, 'a fresh prompt never outlasts the original window'
    assert refused(new_prompt_id='fresh-2') == ('stale_generation', 'prompt_id'), 'asked again at most once'
    assert _answer(meta, 'fresh', kind='approval', value='once', epoch=2, generation=9)[0] == 'accepted'


def test_settled_history_is_bounded_and_open_prompts_are_never_evicted(meta):
    _clarify(meta, 'keep')
    for index in range(ledger.RETAINED_SETTLED + 5):
        _clarify(meta, f'done-{index}')
        ledger.settle(meta, SID, f'done-{index}')
    raw = meta.get(ledger.KEY_PREFIX + SID)
    ids = [record['prompt_id'] for record in ledger._decode(raw)]
    assert 'keep' in ids and len(ids) == ledger.RETAINED_SETTLED + 1
    assert ids[-1] == f'done-{ledger.RETAINED_SETTLED + 4}', 'the oldest settled records go first'


def test_a_writer_that_read_an_older_value_loses_and_retries(meta, monkeypatch):
    import json
    _clarify(meta, 'a')
    key, real_replace, raced = ledger.KEY_PREFIX + SID, meta.replace, []

    def replace(k, expected, value):
        if not raced:  # another writer commits between this writer's read and its compare-and-set
            raced.append(True)
            other = {'prompt_id': 'b', 'session_id': SID, 'kind': 'clarify', 'state': ledger.OPEN}
            meta.set(key, json.dumps([*ledger._decode(meta.get(key)), other]))
        return real_replace(k, expected, value)
    monkeypatch.setattr(meta, 'replace', replace)
    assert _answer(meta, 'a')[0] == 'accepted'
    states = {r['prompt_id']: r['state'] for r in ledger._decode(meta.get(key))}
    assert raced and states == {'a': ledger.ANSWERED, 'b': ledger.OPEN}, 'neither write was lost'
