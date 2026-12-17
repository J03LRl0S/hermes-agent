"""Saved-state compatibility on SQLite: the store's inventory, the read-only pre-flight verdict, and the check an
exclusive owner runs inside its activating write. ``begin_runtime_epoch`` runs that check on every takeover, so
no recovery, migration or dispatch of this build's owner starts on saved state it cannot read; a refusal rolls the
write back and leaves the store as it was. The rules are ``session_rules.state_compat``.
"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

from persistence.core.canonical import canonical_json
from session_rules.state_compat import (
    FEATURE_MARKER_PREFIX, STATE_FEATURES, WRITER_KEY, CompatVerdict, StateInventory, StateRelease,
    assess_state_compatibility, declared_features, parse_writer_record, require_compatible,
)

from .._schema_ddl import SCHEMA_VERSION
from ..conversation._store.retirement import VIEWER_CLOSE_PREFIX
from ..conversation._store.terminal import WORKER_PREFIX
from ._runtime import REPLACEMENT_PREFIX
from ._runtime_picks import DEFERRED_PICK_PREFIX


def _past(prefix: str) -> str:
    """The first key after every key under ``prefix``: ``key >= prefix AND key < _past(prefix)`` is a primary-key range."""
    return prefix[:-1] + chr(ord(prefix[-1]) + 1)


def _key_range(prefix: str) -> tuple[str, tuple[str, str]]:
    return "SELECT COUNT(*) FROM state_meta WHERE key >= ? AND key < ?", (prefix, _past(prefix))


_PROBES: dict[str, tuple[str, tuple[str, ...]]] = {
    "worker_execution": ("SELECT COUNT(*) FROM worker_executions WHERE status != 'terminal'", ()),
    "worker_receipt": ("SELECT COUNT(*) FROM worker_receipts r JOIN worker_executions e "
                       "ON e.execution_id = r.execution_id WHERE e.status != 'terminal'", ()),
    "admission_pending": ("SELECT COUNT(*) FROM session_admissions WHERE status IN ('queued','started')", ()),
    "admission_unknown": ("SELECT COUNT(*) FROM session_admissions WHERE status = 'unknown'", ()),
    "async_delegation": ("SELECT COUNT(*) FROM async_delegations WHERE state = 'running' OR delivery_state = 'pending'", ()),
    "resumable_subagent": ("SELECT COUNT(*) FROM resumable_subagents WHERE state IN ('running','claimed','resumable')", ()),
    "terminal_worker": _key_range(WORKER_PREFIX),
    "deferred_pick": _key_range(DEFERRED_PICK_PREFIX),
    "queued_replacement": _key_range(REPLACEMENT_PREFIX),
    "viewer_close": _key_range(VIEWER_CLOSE_PREFIX),
}

# What moves with the ledger beyond the feature counts: the owner, each status bucket, every journaled sequence.
_FINGERPRINT = {
    "runtime_epoch": "SELECT epoch, instance_id FROM runtime_epoch",
    "session_admissions": "SELECT status, COUNT(*), COALESCE(MAX(seq), 0) FROM session_admissions GROUP BY status ORDER BY status",
    "worker_executions": "SELECT status, COUNT(*), COALESCE(SUM(last_sequence), 0) FROM worker_executions "
                         "GROUP BY status ORDER BY status",
    "worker_receipts": "SELECT COUNT(*) FROM worker_receipts",
}


def running_release() -> StateRelease:
    """This build's saved-state identity; its version changes with the schema and with the feature set."""
    digest = hashlib.sha256(",".join(sorted(STATE_FEATURES)).encode()).hexdigest()[:8]
    return StateRelease(f"state-{SCHEMA_VERSION}+{digest}", SCHEMA_VERSION, STATE_FEATURES)


def store_profile_id(holder) -> str:
    """The profile a verdict on *holder*'s store is bound to: the resolved profile home, or the database name of a
    store without one (in-memory or URI)."""
    raw = str(getattr(holder, "db_path", "") or "")
    if not raw or raw == ":memory:" or raw.startswith("file:"):
        return raw
    return str(Path(raw).resolve().parent)


def _rows(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> list[tuple]:
    return [tuple(row) for row in conn.execute(sql, params).fetchall()]


def read_state_inventory(conn: sqlite3.Connection, *, profile_id: str) -> StateInventory:
    """Count every probed feature and collect the markers; a probe the store cannot answer is unreadable."""
    active, unreadable, fingerprint = [], [], []
    for name, (sql, params) in sorted(_PROBES.items()):
        try:
            active.append((name, int(conn.execute(sql, params).fetchone()[0])))
        except sqlite3.OperationalError:  # a store this build's schema never reached (a pre-flight before the open)
            unreadable.append(name)
    for table, sql in _FINGERPRINT.items():
        try:
            fingerprint.append(_rows(conn, sql))
        except sqlite3.OperationalError:
            unreadable.append(table)
    markers = _rows(conn, "SELECT key, value FROM state_meta WHERE key >= ? AND key < ? OR key = ? ORDER BY key",
                    (FEATURE_MARKER_PREFIX, _past(FEATURE_MARKER_PREFIX), WRITER_KEY))
    fingerprint.append(markers)
    schema = conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
    return StateInventory(profile_id=profile_id, schema_version=schema, active=tuple(active),
                          declared=declared_features(key for key, _value in markers),
                          unreadable=tuple(unreadable), fingerprint=tuple(map(tuple, fingerprint)))


def recorded_source(conn: sqlite3.Connection) -> StateRelease | None:
    """The release that last activated the store (its writer stamp); None when the stamp is unreadable."""
    row = conn.execute("SELECT value FROM state_meta WHERE key = ?", (WRITER_KEY,)).fetchone()
    schema = conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
    return parse_writer_record(None if row is None else row[0], schema_version=schema)


def _fresh_verdict(conn, *, profile_id: str, target: StateRelease, source: StateRelease | None) -> CompatVerdict:
    return assess_state_compatibility(read_state_inventory(conn, profile_id=profile_id),
                                      source=source if source is not None else recorded_source(conn), target=target)


def preflight_state_compatibility(holder, *, target: StateRelease, source: StateRelease | None = None,
                                  profile_id: str | None = None) -> CompatVerdict:
    """The read-only verdict on moving *holder*'s store to ``target`` (``source`` defaults to the store's writer stamp,
    ``profile_id`` to ``store_profile_id``). It authorizes nothing: only ``verify_state_compatibility_for_activation``
    inside the activating write does."""
    profile = store_profile_id(holder) if profile_id is None else profile_id
    with holder.transcript_read_snapshot(), holder._read_ctx() as conn:
        return _fresh_verdict(conn, profile_id=profile, target=target, source=source)


def verify_state_compatibility_for_activation(conn: sqlite3.Connection, verdict: CompatVerdict | None, *,
                                              profile_id: str, target: StateRelease,
                                              source: StateRelease | None = None) -> CompatVerdict:
    """Re-check ``verdict`` against the store inside the caller's exclusive write (``BEGIN IMMEDIATE``, the WAL
    writer lock) before it migrates, writes or dispatches. A missing verdict, a binding the store has moved past
    (a ``state_revision`` advanced since the pre-flight) and any status but compatible raise
    ``IncompatibleSavedState`` before anything is written; the fresh verdict is returned otherwise."""
    if not conn.in_transaction:
        raise RuntimeError("saved-state activation must be verified inside the activating write transaction")
    return require_compatible(_fresh_verdict(conn, profile_id=profile_id, target=target, source=source), verdict)


def activate_for_running_build(conn: sqlite3.Connection, *, profile_id: str) -> CompatVerdict:
    """The owner takeover's check (``begin_runtime_epoch``): this build's verdict, taken inside the takeover's write so
    it cannot go stale, must be compatible; then the store is stamped with this build as its writer."""
    target = running_release()
    fresh = _fresh_verdict(conn, profile_id=profile_id, target=target, source=None)
    require_compatible(fresh, fresh)
    conn.execute("INSERT INTO state_meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value "
                 "WHERE state_meta.value IS NOT excluded.value", (WRITER_KEY, canonical_json(target.to_record())))
    return fresh
