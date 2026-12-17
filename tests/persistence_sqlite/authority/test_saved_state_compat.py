"""Saved-state compatibility on SQLite (HACORE-894): the owner takeover refuses saved state this build cannot read.

``runtime.begin_epoch`` is the takeover every gateway boot makes before its recovery and dispatch. Inside its write it
re-takes this build's verdict over the store, so a store a newer build left declaring a feature this build does not
know is refused with the epoch and every byte of the store unchanged, while a store whose saved state this build
reads (in-flight work included) is granted as before. The explicit pre-flight / exclusive-activation pair binds a
verdict to ``(source_version, target_version, profile_id, state_revision)`` and refuses a missing, stale or unsafe one.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from persistence.sqlite.authority.state_compat import (
    preflight_state_compatibility, read_state_inventory, running_release, store_profile_id,
    verify_state_compatibility_for_activation,
)
from session_rules.state_compat import (
    FEATURE_MARKER_PREFIX, STATE_FEATURES, WRITER_KEY, CompatStatus, IncompatibleSavedState, StateRelease,
)
from tests.persistence_sqlite.conftest import store_for

_ADMISSION = ("INSERT INTO session_admissions(admission_id, request_id, principal_id, target_session_id, lineage_json, "
              "payload_json, payload_digest, intent, status) VALUES(?, ?, 'p-1', 's-1', '[]', '{}', 'd', 'queue', 'queued')")


def _bytes(path: Path) -> str:
    """The durable files' bytes: the database and its WAL (the -shm index is not saved state)."""
    digest = hashlib.sha256()
    for name in (path, path.with_name(path.name + "-wal")):
        digest.update(name.read_bytes() if name.exists() else b"<absent>")
    return digest.hexdigest()


def _epoch(path: Path):
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
        row = conn.execute("SELECT epoch FROM runtime_epoch WHERE singleton=1").fetchone()
    return row[0] if row else None


def _in_flight(holder) -> None:
    """A running worker with a journaled receipt and a queued admission, as main stores them."""
    def write(conn):
        conn.execute("INSERT OR IGNORE INTO sessions(id, source, started_at) VALUES('s-1', 'cli', 1.0)")
        conn.execute("INSERT INTO worker_executions(execution_id, session_id, kind, owner_epoch, generation, status, "
                     "adoption_digest, last_sequence) VALUES('x-1', 's-1', 'child', 1, 1, 'running', 'd', 1)")
        conn.execute("INSERT INTO worker_receipts(execution_id, sequence, payload_digest, result_json) "
                     "VALUES('x-1', 1, 'p', '{}')")
        conn.execute(_ADMISSION, ("a-1", "r-1"))
    holder._execute_write(write)


def _meta(holder, key: str, value: str | None) -> None:
    if value is None:
        holder._execute_write(lambda conn: conn.execute("DELETE FROM state_meta WHERE key = ?", (key,)))
    else:
        holder._execute_write(lambda conn: conn.execute("INSERT OR REPLACE INTO state_meta(key, value) VALUES(?, ?)",
                                                        (key, value)))


@pytest.fixture
def opened(backend, scope_a):
    store = backend.open(scope_a)
    store.ready()
    return store, store.holder(), store_for(scope_a)


def test_a_normal_store_is_taken_over_and_stamped_with_this_build(opened):
    store, holder, _path = opened
    assert [store.runtime.begin_epoch(instance_id="a"), store.runtime.begin_epoch(instance_id="b")] == [1, 2]
    assert json.loads(holder.get_meta(WRITER_KEY)) == running_release().to_record()


def test_in_flight_work_this_build_reads_never_blocks_its_takeover(opened):
    store, holder, _path = opened
    _in_flight(holder)
    _meta(holder, FEATURE_MARKER_PREFIX + "worker_receipt", "{}")  # a known feature's marker is transparent
    assert store.runtime.begin_epoch(instance_id="a") == 1


def test_a_store_a_newer_build_left_with_unknown_saved_state_is_refused_untouched(opened):
    store, holder, path = opened
    first = store.runtime.begin_epoch(instance_id="a")
    _in_flight(holder)
    _meta(holder, FEATURE_MARKER_PREFIX + "detached_worker_hold", "{}")
    _meta(holder, WRITER_KEY, json.dumps({"version": "state-36+future", "schema_version": 36,
                                          "features": sorted(STATE_FEATURES | {"detached_worker_hold"})}))
    before = _bytes(path)

    with pytest.raises(IncompatibleSavedState) as exc:
        store.runtime.begin_epoch(instance_id="older")
    assert exc.value.reason == "incompatible_saved_state" and exc.value.field == "saved_state"
    assert exc.value.verdict.status is CompatStatus.INCOMPATIBLE_DOWNGRADE
    assert exc.value.verdict.blocking_features == ("detached_worker_hold",)
    assert _epoch(path) == first and _bytes(path) == before

    _meta(holder, FEATURE_MARKER_PREFIX + "detached_worker_hold", None)  # the newer build drained it
    assert store.runtime.begin_epoch(instance_id="older") == first + 1


def test_an_unreadable_writer_stamp_fails_the_takeover_closed(opened):
    store, holder, path = opened
    _meta(holder, WRITER_KEY, "{torn")
    with pytest.raises(IncompatibleSavedState) as exc:
        store.runtime.begin_epoch(instance_id="a")
    assert exc.value.verdict.status is CompatStatus.UNVERIFIED and WRITER_KEY in exc.value.detail
    assert _epoch(path) is None


def test_a_downgrade_to_a_target_lacking_in_flight_features_is_vetoed_without_a_write(opened):
    _store, holder, path = opened
    _in_flight(holder)
    older = StateRelease("state-34+older", 34, STATE_FEATURES - {"worker_execution", "worker_receipt"})
    verdict = preflight_state_compatibility(holder, target=older, source=running_release())
    assert verdict.status is CompatStatus.INCOMPATIBLE_DOWNGRADE
    assert verdict.blocking_features == ("worker_execution", "worker_receipt")
    assert verdict.profile_id == store_profile_id(holder) == str(path.parent.resolve())
    before = _bytes(path)

    with pytest.raises(IncompatibleSavedState) as exc:
        holder._execute_write(lambda conn: verify_state_compatibility_for_activation(
            conn, verdict, profile_id=verdict.profile_id, target=older, source=running_release()))
    assert exc.value.field == "saved_state" and _bytes(path) == before


def test_saved_state_that_advanced_after_the_preflight_invalidates_its_verdict(opened):
    _store, holder, path = opened
    current = running_release()
    stale = preflight_state_compatibility(holder, target=current, source=current)
    assert stale.status is CompatStatus.COMPATIBLE
    holder._execute_write(lambda conn: (conn.execute("INSERT INTO sessions(id, source, started_at) VALUES('s-1', 'cli', 1.0)"),
                                        conn.execute(_ADMISSION, ("a-2", "r-2"))))
    before = _bytes(path)

    with pytest.raises(IncompatibleSavedState) as exc:
        holder._execute_write(lambda conn: verify_state_compatibility_for_activation(
            conn, stale, profile_id=stale.profile_id, target=current, source=current))
    assert exc.value.field == "state_revision" and _bytes(path) == before

    fresh = preflight_state_compatibility(holder, target=current, source=current)
    assert fresh.state_revision != stale.state_revision
    verified = holder._execute_write(lambda conn: verify_state_compatibility_for_activation(
        conn, fresh, profile_id=fresh.profile_id, target=current, source=current))
    assert verified.binding == fresh.binding and verified.status is CompatStatus.COMPATIBLE


def test_activation_without_a_verdict_fails_closed(opened):
    _store, holder, path = opened
    before = _bytes(path)
    with pytest.raises(IncompatibleSavedState) as exc:
        holder._execute_write(lambda conn: verify_state_compatibility_for_activation(
            conn, None, profile_id=store_profile_id(holder), target=running_release()))
    assert exc.value.field == "verdict" and _bytes(path) == before


def test_activation_is_verified_only_inside_a_write_transaction(opened):
    _store, holder, _path = opened
    verdict = preflight_state_compatibility(holder, target=running_release())
    with holder._read_ctx() as conn, pytest.raises(RuntimeError, match="inside the activating write"):
        verify_state_compatibility_for_activation(conn, verdict, profile_id=verdict.profile_id, target=running_release())


def test_a_store_the_schema_never_reached_reads_as_unverified(tmp_path):
    conn = sqlite3.connect(tmp_path / "legacy.db")
    conn.executescript("CREATE TABLE schema_version(version INTEGER NOT NULL); INSERT INTO schema_version VALUES(20);"
                       "CREATE TABLE state_meta(key TEXT PRIMARY KEY, value TEXT);"
                       "CREATE TABLE sessions(id TEXT PRIMARY KEY);")
    inventory = read_state_inventory(conn, profile_id="legacy")
    assert inventory.schema_version == 20
    assert {"worker_execution", "worker_receipt", "admission_pending", "runtime_epoch"} <= set(inventory.unreadable)
    assert {"terminal_worker", "deferred_pick"}.isdisjoint(inventory.unreadable)  # state_meta probes still answer
    conn.close()
