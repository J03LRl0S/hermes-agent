"""A managed worker commits a durable ``tool.dispatch`` receipt through its owner before every tool handler, and
never runs the handler when that record is not committed or a Stop arrived first (``agent/tool_dispatch_evidence.py``).

The worker's real ``RuntimeSessionStore`` journals each record and sends it as ``worker.persist``; a fake owner RPC
answers or refuses it. Handler entry is recorded beside the RPC so the order is observed, not inferred.
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.runtime_session_store import RuntimeSessionStore, WorkerPersistenceError, WorkerReceiptTimeout
from agent.runtime_session_child import ChildSessionStore
from agent.tool_dispatch_evidence import (
    DISPATCH_INTERRUPTED, DISPATCH_UNRECORDED, owner_requests_tool_dispatch, refuse_unrecorded_dispatch,
)
from tests.agent import test_run_agent as _base
from tests.agent.test_run_agent import _mock_assistant_msg, _mock_tool_call

agent = _base.agent


class _Owner:
    """The owner's ``worker.persist``: answers ``tool.dispatch`` like the receipt transaction, or refuses it."""

    def __init__(self, events, refuse=None, on_dispatch=None):
        self.events, self.refuse, self.on_dispatch, self.sent = events, refuse, on_dispatch, []

    def __call__(self, method, **params):
        assert method == 'worker.persist'
        self.sent.append(params)
        if params['operation'] != 'tool.dispatch':
            return {'value': None}
        if self.refuse is not None:
            raise WorkerPersistenceError(self.refuse)
        payload = params['payload']
        self.events.append(('dispatch', payload['tool_call_id']))
        if self.on_dispatch is not None:
            self.on_dispatch()
        return {'tool_dispatch': {'session_id': params['session_id'], 'dispatched_at': 1.0, **payload}}


def _store(tmp_path, owner, session_id, *, records=True):
    store = RuntimeSessionStore(owner, {'session_id': session_id, 'execution_id': 'exec', 'generation': 0, 'epoch': 1},
                                tmp_path / 'outbox')
    store.records_tool_dispatch = records
    return store


def _managed(agent, store):
    agent._session_db = store
    agent._flush_messages_to_session_db = lambda *args, **kwargs: True


def _handler(events):
    def handle(name, args, task_id, **kwargs):
        events.append(('handler', args.get('q')))
        return json.dumps({'result': args.get('q')})
    return handle


def _calls(*queries):
    return [_mock_tool_call(name='web_search', arguments=json.dumps({'q': q}), call_id=f'call-{q}') for q in queries]


def test_sequential_calls_record_each_dispatch_before_its_handler(agent, tmp_path):
    events = []
    owner = _Owner(events)
    store = _store(tmp_path, owner, agent.session_id)
    _managed(agent, store)
    messages = []
    try:
        with patch('tools.calls.handle_function_call', side_effect=_handler(events)):
            agent._execute_tool_calls_sequential(_mock_assistant_msg(content='', tool_calls=_calls('a', 'b')), messages, 'task-1')
    finally:
        store.close()
    assert events == [('dispatch', 'call-a'), ('handler', 'a'), ('dispatch', 'call-b'), ('handler', 'b')]
    assert [m['tool_call_id'] for m in messages] == ['call-a', 'call-b']
    dispatches = [p for p in owner.sent if p['operation'] == 'tool.dispatch']
    assert [p['payload'] for p in dispatches] == [
        {'tool_call_id': 'call-a', 'tool_name': 'web_search'}, {'tool_call_id': 'call-b', 'tool_name': 'web_search'}]
    assert dispatches[0]['sequence'] < dispatches[1]['sequence']
    assert all((p['execution_id'], p['generation'], p['epoch']) == ('exec', 0, 1) for p in dispatches)
    assert store.journal['pending'] == []


def test_concurrent_calls_record_each_dispatch_before_its_handler(agent, tmp_path):
    events = []
    store = _store(tmp_path, _Owner(events), agent.session_id)
    _managed(agent, store)
    messages = []
    try:
        with patch('tools.calls.handle_function_call', side_effect=_handler(events)):
            agent._execute_tool_calls_concurrent(_mock_assistant_msg(content='', tool_calls=_calls('a', 'b', 'c')), messages, 'task-1')
    finally:
        store.close()
    for q in 'abc':
        assert events.index(('dispatch', f'call-{q}')) < events.index(('handler', q))
    assert sorted(e for e in events if e[0] == 'handler') == [('handler', 'a'), ('handler', 'b'), ('handler', 'c')]


@pytest.mark.parametrize('reason', ['storage_unavailable', 'stale_epoch', 'stale_generation', 'permission_denied'])
def test_an_uncommitted_dispatch_record_never_runs_the_handler(agent, tmp_path, reason):
    events = []
    store = _store(tmp_path, _Owner(events, refuse=reason), agent.session_id)
    _managed(agent, store)
    messages = []
    try:
        with patch('tools.calls.handle_function_call', side_effect=_handler(events)) as handler:
            agent._execute_tool_calls_sequential(_mock_assistant_msg(content='', tool_calls=_calls('a')), messages, 'task-1')
        assert handler.call_count == 0
        assert events == []
        assert DISPATCH_UNRECORDED in messages[0]['content']
        # The refusal is the store's sticky failure: no later write overtakes the unsettled entry.
        assert store.failure == reason
    finally:
        with pytest.raises(WorkerPersistenceError):
            store.close()


def test_a_stop_during_the_record_never_runs_the_handler(agent, tmp_path):
    events = []

    def stop():
        agent._interrupt_requested = True
    store = _store(tmp_path, _Owner(events, on_dispatch=stop), agent.session_id)
    _managed(agent, store)
    messages = []
    try:
        with patch('tools.calls.handle_function_call', side_effect=_handler(events)) as handler:
            agent._execute_tool_calls_sequential(_mock_assistant_msg(content='', tool_calls=_calls('a')), messages, 'task-1')
    finally:
        agent._interrupt_requested = False
        store.close()
    assert handler.call_count == 0
    assert events == [('dispatch', 'call-a')]


def test_without_owner_support_no_record_is_sent_and_the_handler_runs(agent, tmp_path):
    events = []
    owner = _Owner(events)
    store = _store(tmp_path, owner, agent.session_id, records=False)
    _managed(agent, store)
    try:
        with patch('tools.calls.handle_function_call', side_effect=_handler(events)):
            agent._execute_tool_calls_sequential(_mock_assistant_msg(content='', tool_calls=_calls('a')), [], 'task-1')
    finally:
        store.close()
    assert events == [('handler', 'a')]
    assert not [p for p in owner.sent if p['operation'] == 'tool.dispatch']


def test_a_lost_acknowledgement_resends_the_same_entry_once(tmp_path):
    events = []
    owner = _Owner(events)
    attempts = []

    def lossy(method, **params):
        attempts.append(params)
        result = owner(method, **params)
        if len(attempts) == 1:
            raise WorkerReceiptTimeout('worker_receipt_timeout')  # committed, reply lost
        return result
    store = _store(tmp_path, lossy, 's')
    try:
        record = store.record_tool_dispatch('s', 'call-1', 'terminal')
    finally:
        store.close()
    assert record['tool_call_id'] == 'call-1'
    assert [(a['sequence'], a['payload']) for a in attempts] == [(1, {'tool_call_id': 'call-1', 'tool_name': 'terminal'})] * 2
    assert store.journal == {'scope': store.scope, 'next_sequence': 2, 'pending': []}


def test_a_reserved_child_store_inherits_the_parents_dispatch_support(tmp_path):
    from agent.runtime_session_child import reserve_child_store

    def rpc(method, **params):
        if params.get('operation') == 'child.reserve':
            return {'child': {'session_id': 'child', 'execution_id': 'exec/child:1', 'generation': 0}}
        return {'value': None}
    for records in (True, False):
        parent = _store(tmp_path / str(records), rpc, 's', records=records)
        child = reserve_child_store(parent)
        try:
            assert isinstance(child, ChildSessionStore)
            assert child.records_tool_dispatch is records
        finally:
            child.close()
            parent.close()


def _ref(call_id='call-1', name='terminal'):
    posted = []
    return SimpleNamespace(call_id=call_id, name=name, emit_post=lambda agent, result, **outcome: posted.append((result, outcome))), posted


def test_the_gate_asks_only_a_store_that_records_dispatches():
    for store in (None, object(), MagicMock(), SimpleNamespace(records_tool_dispatch='yes')):
        ref, posted = _ref()
        assert refuse_unrecorded_dispatch(SimpleNamespace(_session_db=store, session_id='s', _interrupt_requested=False), ref) is None
        assert posted == []
    mock = MagicMock()
    refuse_unrecorded_dispatch(SimpleNamespace(_session_db=mock, session_id='s', _interrupt_requested=False), _ref()[0])
    mock.record_tool_dispatch.assert_not_called()


def test_the_gate_refuses_before_any_record_on_stop_or_a_missing_call_id():
    store = MagicMock(records_tool_dispatch=True)
    ref, posted = _ref()
    result = refuse_unrecorded_dispatch(SimpleNamespace(_session_db=store, session_id='s', _interrupt_requested=True), ref)
    assert json.loads(result)['error'] == DISPATCH_INTERRUPTED
    assert posted[0][1]['status'] == 'blocked'
    ref, posted = _ref(call_id='')
    result = refuse_unrecorded_dispatch(SimpleNamespace(_session_db=store, session_id='s', _interrupt_requested=False), ref)
    assert json.loads(result)['error'] == DISPATCH_UNRECORDED
    store.record_tool_dispatch.assert_not_called()


def test_the_gate_passes_after_a_committed_record():
    store = MagicMock(records_tool_dispatch=True)
    ref, posted = _ref()
    assert refuse_unrecorded_dispatch(SimpleNamespace(_session_db=store, session_id='s', _interrupt_requested=False), ref) is None
    store.record_tool_dispatch.assert_called_once_with('s', 'call-1', 'terminal')
    assert posted == []


@pytest.mark.parametrize('request_json, expected', [
    (json.dumps({'tool_dispatch_v1': {'before_handler': True}}), True),
    (json.dumps({'tool_dispatch_v1': {'before_handler': 'true'}}), False),
    (json.dumps({'tool_dispatch_v1': True}), False),
    (json.dumps({}), False),
    (None, False),
])
def test_only_an_owner_that_asks_gets_dispatch_records(request_json, expected):
    assert owner_requests_tool_dispatch({'policy': {'request_json': request_json}}) is expected
