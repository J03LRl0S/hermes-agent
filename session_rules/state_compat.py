"""Saved-state compatibility: whether a Hermes build may take over a profile store another build left.

A store carries durable work in flight (live workers and their receipts, queued or unknown admissions, owed
delegation reports, resumable subagents, keyed records in ``state_meta``). A build that cannot read one of
those features must not become the store's owner: its recovery and dispatch would drop, replay or misread
the work. The verdict names every feature that blocks the move and is bound to
``(source_version, target_version, profile_id, state_revision)``; an owner re-checks that binding inside its
exclusive write before acting on it.

A feature this build has a probe for is counted from the store. A feature it cannot know (one a newer build
added) is visible only through its marker, the ``state_meta`` key ``FEATURE_MARKER_PREFIX + <name>``: a build
that writes saved state an older build cannot interpret stores the marker while that state exists and deletes it
once the state has drained.

Standard library and the persistence contract's error classes only.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

from persistence.core.errors import AuthorityRefusal

FEATURE_MARKER_PREFIX = "state_compat.feature.v1."
WRITER_KEY = "state_compat.writer.v1"
REFUSAL_REASON = "incompatible_saved_state"

# The saved-state features this build reads: each has a probe in every backend that stores it.
STATE_FEATURES = frozenset({
    "worker_execution",    # a registered, running or unknown worker execution
    "worker_receipt",      # a receipt journaled by a worker that has not settled
    "admission_pending",   # a queued or started admission
    "admission_unknown",   # an admission whose owner died before its terminal commit
    "async_delegation",    # a running delegation or a report still owed to its parent
    "resumable_subagent",  # a running, claimed or resumable subagent record
    "terminal_worker",     # a terminal-admission worker record
    "deferred_pick",       # a model or reasoning pick waiting for a turn boundary
    "queued_replacement",  # an edit of a queued input awaiting its admission
    "viewer_close",        # a viewer close waiting for its session to settle
})


class CompatStatus(str, Enum):
    COMPATIBLE = "compatible"
    INCOMPATIBLE_DOWNGRADE = "incompatible_downgrade"
    INCOMPATIBLE_UPGRADE = "incompatible_upgrade"
    UNVERIFIED = "unverified"


@dataclass(frozen=True, slots=True)
class StateRelease:
    """A build's saved-state identity: ``version`` labels it, ``schema_version`` orders it, ``features`` it reads."""

    version: str
    schema_version: int
    features: frozenset[str]

    def to_record(self) -> dict:
        return {"version": self.version, "schema_version": self.schema_version, "features": sorted(self.features)}


@dataclass(frozen=True, slots=True)
class StateInventory:
    """What one read of a store found: ``active`` counts each probed feature, ``declared`` the marker names,
    ``unreadable`` the parts the read could not interpret (any one leaves the verdict unverified)."""

    profile_id: str
    schema_version: int | None
    active: tuple[tuple[str, int], ...]
    declared: frozenset[str]
    unreadable: tuple[str, ...] = ()
    fingerprint: tuple[object, ...] = ()  # backend facts that move with the saved state (epoch, sequences)

    @property
    def state_revision(self) -> str:
        """Changes whenever anything the verdict reads changes: a verdict taken before that is stale."""
        facts = [self.profile_id, self.schema_version, list(self.active), sorted(self.declared),
                 list(self.unreadable), list(self.fingerprint)]
        return hashlib.sha256(json.dumps(facts, sort_keys=True, default=str).encode()).hexdigest()[:32]


@dataclass(frozen=True, slots=True)
class CompatVerdict:
    source_version: str
    target_version: str
    profile_id: str
    state_revision: str
    status: CompatStatus
    blocking_features: tuple[str, ...]
    reason: str

    @property
    def binding(self) -> tuple[str, str, str, str]:
        return (self.source_version, self.target_version, self.profile_id, self.state_revision)


class IncompatibleSavedState(AuthorityRefusal):
    """The store's saved state may not be activated; nothing was written. ``verdict`` is the fresh verdict. Compare
    ``reason``: the text also names the check and its detail, the one line a failed gateway boot prints."""

    def __init__(self, verdict: CompatVerdict | None, *, field: str, detail: str) -> None:
        super().__init__(REFUSAL_REASON, field=field, detail=detail)
        self.verdict = verdict

    def __str__(self) -> str:
        return f"{self.reason} ({self.field}): {self.detail}"


def declared_features(keys: Iterable[str]) -> frozenset[str]:
    """The feature names the marker keys among ``keys`` declare."""
    return frozenset(key[len(FEATURE_MARKER_PREFIX):] for key in keys
                     if isinstance(key, str) and key.startswith(FEATURE_MARKER_PREFIX) and len(key) > len(FEATURE_MARKER_PREFIX))


def parse_writer_record(raw: str | None, *, schema_version: int | None) -> StateRelease | None:
    """The release a store's writer stamp names; without a stamp, the stored schema with no recorded features.
    None when the stamp is present but unreadable."""
    if raw is None:
        return StateRelease("unrecorded", schema_version or 0, frozenset())
    try:
        record = json.loads(raw)
        version, schema, features = record["version"], record["schema_version"], record["features"]
    except (TypeError, ValueError, KeyError):
        return None
    if not (isinstance(version, str) and type(schema) is int and isinstance(features, list)
            and all(isinstance(name, str) for name in features)):
        return None
    return StateRelease(version, schema, frozenset(features))


def _direction(source: StateRelease, target: StateRelease) -> CompatStatus:
    if target.schema_version < source.schema_version:
        return CompatStatus.INCOMPATIBLE_DOWNGRADE
    if target.schema_version > source.schema_version:
        return CompatStatus.INCOMPATIBLE_UPGRADE
    return CompatStatus.UNVERIFIED


def assess_state_compatibility(inventory: StateInventory, *, source: StateRelease | None,
                               target: StateRelease) -> CompatVerdict:
    """Whether ``target`` may own the store ``inventory`` read, which ``source`` last activated (None: its
    stamp is unreadable). Every active feature and every declared marker ``target`` does not read blocks."""
    source_version = source.version if source is not None else "unreadable"

    def verdict(status: CompatStatus, blocking: tuple[str, ...], reason: str) -> CompatVerdict:
        return CompatVerdict(source_version, target.version, inventory.profile_id, inventory.state_revision,
                             status, blocking, reason)

    if source is None or inventory.unreadable:
        unreadable = (*inventory.unreadable, *(() if source is not None else (WRITER_KEY,)))
        return verdict(CompatStatus.UNVERIFIED, (), f"saved state could not be read: {', '.join(unreadable)}")
    active = {name for name, count in inventory.active if count > 0}
    blocking = tuple(sorted((active | inventory.declared) - target.features))
    if not blocking:
        return verdict(CompatStatus.COMPATIBLE, (), f"{target.version} reads every saved-state feature in use")
    status = _direction(source, target)
    return verdict(status, blocking, f"{target.version} cannot read saved state in use: {', '.join(blocking)}")


def require_compatible(fresh: CompatVerdict, verdict: CompatVerdict | None) -> CompatVerdict:
    """``fresh`` (taken inside the activating write) when ``verdict`` is it and it is compatible; else the refusal.
    A missing verdict, a stale binding and any status but compatible each refuse."""
    if verdict is None:
        raise IncompatibleSavedState(fresh, field="verdict", detail="no saved-state compatibility verdict")
    if verdict.binding != fresh.binding:
        names = ("source_version", "target_version", "profile_id", "state_revision")
        moved = next(name for name, old, new in zip(names, verdict.binding, fresh.binding) if old != new)
        raise IncompatibleSavedState(fresh, field=moved, detail=f"stale verdict: {moved} changed since it was taken")
    if fresh.status is not CompatStatus.COMPATIBLE:
        raise IncompatibleSavedState(fresh, field="saved_state", detail=f"{fresh.status.value}: {fresh.reason}")
    return fresh
