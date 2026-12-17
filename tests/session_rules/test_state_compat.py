"""Saved-state compatibility rules (HACORE-894): the verdict a build takes before owning a store another build left.

Pure rules over an inventory; the SQLite reads and the takeover wiring are pinned in
``tests/persistence_sqlite/authority/test_saved_state_compat.py``.
"""

from __future__ import annotations

import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

from persistence.core.errors import AuthorityRefusal
from session_rules.state_compat import (
    STATE_FEATURES, WRITER_KEY, CompatStatus, IncompatibleSavedState, StateInventory, StateRelease,
    assess_state_compatibility, declared_features, parse_writer_record, require_compatible,
)

CURRENT = StateRelease("state-35", 35, STATE_FEATURES)
OLDER = StateRelease("state-34", 34, STATE_FEATURES - {"worker_receipt"})


def _inventory(active=(), declared=(), unreadable=(), fingerprint=()) -> StateInventory:
    counts = dict.fromkeys(STATE_FEATURES, 0) | dict(active)
    return StateInventory(profile_id="/profiles/a", schema_version=35, active=tuple(sorted(counts.items())),
                          declared=frozenset(declared), unreadable=tuple(unreadable), fingerprint=tuple(fingerprint))


def test_a_store_without_work_the_target_cannot_read_is_compatible_and_bound_to_its_inputs():
    inventory = _inventory(active={"worker_execution": 2})
    verdict = assess_state_compatibility(inventory, source=CURRENT, target=CURRENT)
    assert verdict.status is CompatStatus.COMPATIBLE and verdict.blocking_features == ()
    assert verdict.binding == ("state-35", "state-35", "/profiles/a", inventory.state_revision)


def test_a_drained_feature_never_blocks_a_target_that_lacks_it():
    verdict = assess_state_compatibility(_inventory(active={"worker_receipt": 0}), source=CURRENT, target=OLDER)
    assert verdict.status is CompatStatus.COMPATIBLE


def test_active_work_the_older_target_cannot_read_is_an_incompatible_downgrade():
    verdict = assess_state_compatibility(_inventory(active={"worker_receipt": 1}), source=CURRENT, target=OLDER)
    assert verdict.status is CompatStatus.INCOMPATIBLE_DOWNGRADE
    assert verdict.blocking_features == ("worker_receipt",)
    assert "worker_receipt" in verdict.reason


def test_a_newer_target_that_dropped_a_feature_in_use_is_an_incompatible_upgrade():
    newer = StateRelease("state-36", 36, STATE_FEATURES - {"admission_pending"})
    verdict = assess_state_compatibility(_inventory(active={"admission_pending": 3}), source=CURRENT, target=newer)
    assert verdict.status is CompatStatus.INCOMPATIBLE_UPGRADE and verdict.blocking_features == ("admission_pending",)


def test_a_marker_for_a_feature_the_target_does_not_know_blocks_even_without_a_probe():
    newer_source = StateRelease("state-36", 36, STATE_FEATURES | {"detached_worker_hold"})
    verdict = assess_state_compatibility(_inventory(declared={"detached_worker_hold", "worker_execution"}),
                                         source=newer_source, target=CURRENT)
    assert verdict.status is CompatStatus.INCOMPATIBLE_DOWNGRADE
    assert verdict.blocking_features == ("detached_worker_hold",)  # a known feature's marker is transparent


def test_blocking_work_between_releases_of_one_schema_is_unverified():
    same_schema = StateRelease("state-35-lite", 35, STATE_FEATURES - {"viewer_close"})
    verdict = assess_state_compatibility(_inventory(active={"viewer_close": 1}), source=CURRENT, target=same_schema)
    assert verdict.status is CompatStatus.UNVERIFIED and verdict.blocking_features == ("viewer_close",)


def test_an_unreadable_inventory_or_writer_stamp_is_unverified():
    unreadable = assess_state_compatibility(_inventory(unreadable=("worker_receipt",)), source=CURRENT, target=CURRENT)
    no_stamp = assess_state_compatibility(_inventory(), source=None, target=CURRENT)
    assert unreadable.status is no_stamp.status is CompatStatus.UNVERIFIED
    assert "worker_receipt" in unreadable.reason and WRITER_KEY in no_stamp.reason
    assert no_stamp.source_version == "unreadable"


@pytest.mark.parametrize("raw", ["", "not json", "[]", "7", '{"version": "v"}',
                                 '{"version": 1, "schema_version": 35, "features": []}',
                                 '{"version": "v", "schema_version": true, "features": []}',
                                 '{"version": "v", "schema_version": 35, "features": [1]}'])
def test_a_malformed_writer_stamp_reads_as_unreadable(raw):
    assert parse_writer_record(raw, schema_version=35) is None


def test_a_missing_writer_stamp_is_an_unrecorded_release_at_the_stored_schema():
    assert parse_writer_record(None, schema_version=36) == StateRelease("unrecorded", 36, frozenset())
    assert parse_writer_record(json.dumps(CURRENT.to_record()), schema_version=35) == CURRENT


def test_declared_features_reads_only_named_markers():
    keys = ["state_compat.feature.v1.pending_wait", "state_compat.feature.v1.", "gateway.x.v1.y", WRITER_KEY, 7]
    assert declared_features(keys) == {"pending_wait"}


def test_activation_without_a_verdict_fails_closed():
    fresh = assess_state_compatibility(_inventory(), source=CURRENT, target=CURRENT)
    with pytest.raises(IncompatibleSavedState) as exc:
        require_compatible(fresh, None)
    assert exc.value.reason == "incompatible_saved_state" and exc.value.field == "verdict"
    assert isinstance(exc.value, AuthorityRefusal) and exc.value.verdict is fresh


@pytest.mark.parametrize("moved", ["source", "target", "profile", "revision"])
def test_a_verdict_whose_binding_moved_is_stale(moved):
    inventory = _inventory()
    old = assess_state_compatibility(inventory, source=CURRENT, target=CURRENT)
    other = StateRelease("state-35b", 35, STATE_FEATURES)
    moved_inventory = {
        "profile": StateInventory("/profiles/b", 35, inventory.active, inventory.declared),
        "revision": _inventory(active={"admission_pending": 1}),
    }.get(moved, inventory)
    fresh = assess_state_compatibility(moved_inventory, source=other if moved == "source" else CURRENT,
                                       target=other if moved == "target" else CURRENT)
    with pytest.raises(IncompatibleSavedState) as exc:
        require_compatible(fresh, old)
    field = {"source": "source_version", "target": "target_version", "profile": "profile_id",
             "revision": "state_revision"}[moved]
    assert exc.value.field == field and "stale verdict" in exc.value.detail


def test_an_incompatible_fresh_verdict_refuses_even_when_the_caller_holds_it():
    fresh = assess_state_compatibility(_inventory(active={"worker_receipt": 1}), source=CURRENT, target=OLDER)
    with pytest.raises(IncompatibleSavedState) as exc:
        require_compatible(fresh, fresh)
    assert exc.value.field == "saved_state" and exc.value.detail.startswith("incompatible_downgrade")
    assert str(exc.value).startswith("incompatible_saved_state (saved_state): incompatible_downgrade")


def test_a_matching_compatible_verdict_is_returned():
    fresh = assess_state_compatibility(_inventory(), source=CURRENT, target=CURRENT)
    assert require_compatible(fresh, fresh) is fresh


@given(st.dictionaries(st.sampled_from(sorted(STATE_FEATURES)), st.integers(0, 3)),
       st.sampled_from(sorted(STATE_FEATURES)))
def test_any_change_to_a_feature_count_moves_the_state_revision(counts, name):
    before = _inventory(active=counts)
    after = _inventory(active={**counts, name: counts.get(name, 0) + 1})
    assert before.state_revision != after.state_revision
    assert before.state_revision == _inventory(active=counts).state_revision
