"""A session's durable queue hold: the request ids a person's Stop held, in ``state_meta`` under
:data:`QUEUE_HOLD_PREFIX` plus the session id (a sorted JSON list). Every step runs on the caller's
connection, inside the admission write that reads or changes the hold, so a claim and the hold it
honours are one transaction.
"""

from __future__ import annotations

import json

QUEUE_HOLD_PREFIX = 'gateway.queue_hold.v1.'

__all__ = ['QUEUE_HOLD_PREFIX', 'add_held', 'held_requests', 'inherit_hold', 'release_hold', 'resume_hold']


def held_requests(conn, session_id: str) -> frozenset[str]:
    row = conn.execute('SELECT value FROM state_meta WHERE key=?', (QUEUE_HOLD_PREFIX + session_id,)).fetchone()
    try:
        held = json.loads(row[0]) if row is not None else []
    except ValueError:
        held = []
    return frozenset(value for value in held if isinstance(value, str)) if isinstance(held, list) else frozenset()


def add_held(conn, session_id: str, request_ids) -> frozenset[str]:
    held = held_requests(conn, session_id)
    merged = held | frozenset(request_ids)
    if merged != held:
        conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                     (QUEUE_HOLD_PREFIX + session_id, json.dumps(sorted(merged))))
    return merged


def release_hold(conn, session_id: str) -> bool:
    return conn.execute('DELETE FROM state_meta WHERE key=?', (QUEUE_HOLD_PREFIX + session_id,)).rowcount > 0


def inherit_hold(conn, session_id: str, replaced_admission_id: str, request_id: str) -> None:
    """An edit of a held row (``replaces``) stays held under the replacement's request id."""
    old = conn.execute('SELECT request_id FROM session_admissions WHERE admission_id=?',
                       (replaced_admission_id,)).fetchone()
    if old is not None and old[0] in held_requests(conn, session_id):
        add_held(conn, session_id, (request_id,))


def resume_hold(conn, session_id: str) -> None:
    """A person's new input resumes the queue, unless an ``unknown`` turn still fences it."""
    if conn.execute("SELECT 1 FROM session_admissions WHERE target_session_id=? AND status='unknown' LIMIT 1",
                    (session_id,)).fetchone() is None:
        release_hold(conn, session_id)
