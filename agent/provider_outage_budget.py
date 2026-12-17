"""The durable budget of one provider outage, per chat and route (HACORE-892).

The auto-recovery ladder (``agent/turn_recovery_autorecover.py``) parks a pending model step while its provider is
only temporarily away. Its cycle counter lives on the API call's ``TurnRetryState``, so a gateway restart used to hand
the resumed step a fresh ladder: the outage clock and the attempts refilled on every boot. This module keeps the
outage's budget in the profile's store instead (``state_meta`` key ``provider_outage:<session_id>:<route digest>``,
one JSON record), so it survives restarts and counts the time spent offline:

- ``first_outage_at``: when the first ladder cycle of this outage was charged; never rewritten.
- ``deadline_at``: ``first_outage_at`` + :data:`OUTAGE_DEADLINE_S` (1 hour). A cycle is charged only while
  ``now < deadline_at``; at or after it the record closes ``expired`` and the ladder stops.
- ``remaining_attempts``: ``agent.auto_recovery_cycles`` at the first charge, decremented in the store BEFORE the
  wait, so a process that dies mid-wait has already spent that attempt. A later boot never refills it.

The key names the chat (``session_id``) and the route (provider, base URL, model): an outage on one route never
spends or blocks the budget of another route or another chat. A record closes when the route answers again
(``recovered``), when the person stops the wait (``stopped``), or when its deadline or attempts run out (``expired``,
``exhausted``). After ``recovered`` or ``stopped`` the next outage on that chat and route opens a new record; a
given-up record keeps refusing until the route answers or one more budget window has passed, so no boot loop can
refill it. A gateway shutdown's interrupt is not a Stop: the record stays open for the step the next boot resumes.
After the wait the record is read again, so a Stop or expiry committed meanwhile wins over the pending retry.

Writes are compare-and-set on the stored text (``StateMetaRepository.replace``); the first write of a key is an
upsert (one owner runs a chat's turns). Every store failure degrades to the in-memory ladder: it never fails a turn.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, replace
from typing import Any, Literal, Optional

logger = logging.getLogger("agent.conversation_loop")

#: The outage budget: one hour from the first charged cycle, offline time included.
OUTAGE_DEADLINE_S = 3600.0
_KEY_PREFIX = "provider_outage:"
_RECORD_VERSION = 1
_CAS_TRIES = 4
# The retry a capped wait releases lands this long before the deadline, so it is still inside the budget.
_DEADLINE_MARGIN_S = 1.0
# Per-agent memory of which routes this process already settled, so a response reads the store at most once per route.
_SEEN_ATTR = "_provider_outage_seen"
# Closes that mean the ladder gave up with the route still down (``recovered`` and ``stopped`` reopen at once).
_GAVE_UP = frozenset({"expired", "exhausted"})

Verdict = Literal["allowed", "expired", "exhausted", "stopped"]
CloseReason = Literal["recovered", "stopped", "expired", "exhausted"]


def _now() -> float:
    return time.time()


@dataclass(frozen=True, slots=True)
class OutageRoute:
    """The chat and the provider route a record belongs to."""

    session_id: str
    provider: str
    base_url: str
    model: str

    @property
    def key(self) -> str:
        digest = hashlib.sha256("\0".join((self.provider, self.base_url, self.model)).encode()).hexdigest()[:16]
        return f"{_KEY_PREFIX}{self.session_id}:{digest}"

    def fields(self) -> dict[str, str]:
        return {"provider": self.provider, "base_url": self.base_url, "model": self.model}


@dataclass(frozen=True, slots=True)
class OutageRecord:
    """One stored outage; ``closed_reason`` is None while the outage is open."""

    first_outage_at: float
    deadline_at: float
    total_attempts: int
    remaining_attempts: int
    last_attempt_at: Optional[float] = None
    closed_at: Optional[float] = None
    closed_reason: Optional[str] = None

    @property
    def attempt(self) -> int:
        """The 1-based number of the latest charged attempt."""
        return self.total_attempts - self.remaining_attempts

    def encode(self, route: OutageRoute) -> str:
        return json.dumps({
            "v": _RECORD_VERSION, "session_id": route.session_id, "route": route.fields(),
            "first_outage_at": self.first_outage_at, "deadline_at": self.deadline_at,
            "total_attempts": self.total_attempts, "remaining_attempts": self.remaining_attempts,
            "last_attempt_at": self.last_attempt_at, "closed_at": self.closed_at, "closed_reason": self.closed_reason,
        }, sort_keys=True, separators=(",", ":"))


def decode(raw: Optional[str], route: OutageRoute) -> Optional[OutageRecord]:
    """The stored record of ``route``, or None when absent, unreadable or written for another chat or route."""
    if not raw:
        return None
    try:
        data = json.loads(raw)
        if (data.get("v") != _RECORD_VERSION or data.get("session_id") != route.session_id
                or data.get("route") != route.fields()):
            return None
        return OutageRecord(
            first_outage_at=float(data["first_outage_at"]), deadline_at=float(data["deadline_at"]),
            total_attempts=int(data["total_attempts"]), remaining_attempts=int(data["remaining_attempts"]),
            last_attempt_at=None if data.get("last_attempt_at") is None else float(data["last_attempt_at"]),
            closed_at=None if data.get("closed_at") is None else float(data["closed_at"]),
            closed_reason=data.get("closed_reason"))
    except (AttributeError, KeyError, TypeError, ValueError):
        logger.warning("Ignoring an unreadable provider-outage record for session %s", route.session_id)
        return None


@dataclass(frozen=True, slots=True)
class OutageCharge:
    """What one charge decided, with the record as it now stands."""

    verdict: Verdict
    record: OutageRecord
    route: OutageRoute

    @property
    def allowed(self) -> bool:
        return self.verdict == "allowed"

    def capped_wait(self, wait_s: float, now: Optional[float] = None) -> float:
        """``wait_s``, shortened so the retry it releases still lands before the deadline."""
        left = self.record.deadline_at - (_now() if now is None else now) - _DEADLINE_MARGIN_S
        return max(0.0, min(wait_s, left))

    def refusal_notice(self) -> str:
        since = time.strftime("%H:%M", time.localtime(self.record.first_outage_at))
        if self.verdict == "expired":
            return (f"⏳ Automatic recovery stopped — the provider has been unavailable since {since} and the "
                    f"{OUTAGE_DEADLINE_S / 60:g}-minute outage budget ran out.")
        if self.verdict == "stopped":
            return "⏳ Automatic recovery stopped — the wait was cancelled."
        return (f"⏳ Automatic recovery gave up after {self.record.total_attempts} cycles — the provider is still "
                f"unavailable (since {since}).")


def _gave_up_until(record: OutageRecord) -> float:
    """Until when a given-up outage keeps refusing: one budget window after the give-up."""
    return (record.deadline_at if record.closed_at is None else record.closed_at) + OUTAGE_DEADLINE_S


class _UnusableStore(TypeError):
    """The repository answered something other than the stored text (or None): it is not a usable store."""


def _read(meta: Any, key: str) -> Optional[str]:
    raw = meta.get(key)
    if raw is not None and not isinstance(raw, str):
        raise _UnusableStore(type(raw).__name__)
    return raw


def _write(meta: Any, key: str, raw: Optional[str], value: str) -> bool:
    if raw is None:
        meta.set(key, value)
        return True
    return bool(meta.replace(key, raw, value))


def charge(meta: Any, route: OutageRoute, *, total: int, now: Optional[float] = None) -> Optional[OutageCharge]:
    """Charge one ladder attempt to ``route``'s open outage, opening it when none is open. Refuses (and closes the
    record) at or after the deadline or with no attempts left. None when another writer kept winning the race."""
    now = _now() if now is None else now
    for _ in range(_CAS_TRIES):
        raw = _read(meta, route.key)
        record = decode(raw, route)
        if record is not None and record.closed_reason in _GAVE_UP and now < _gave_up_until(record):
            # Gave up without the route ever answering: no boot refills it until the route recovers or a
            # whole budget window has passed since the give-up.
            return OutageCharge("expired" if record.closed_reason == "expired" else "exhausted", record, route)
        if record is None or record.closed_reason is not None:
            record = OutageRecord(first_outage_at=now, deadline_at=now + OUTAGE_DEADLINE_S,
                                  total_attempts=max(int(total), 0), remaining_attempts=max(int(total), 0))
        verdict: Verdict
        if now >= record.deadline_at:
            verdict, updated = "expired", replace(record, closed_at=now, closed_reason="expired")
        elif record.remaining_attempts <= 0:
            verdict, updated = "exhausted", replace(record, closed_at=now, closed_reason="exhausted")
        else:
            verdict = "allowed"
            updated = replace(record, remaining_attempts=record.remaining_attempts - 1, last_attempt_at=now)
        if _write(meta, route.key, raw, updated.encode(route)):
            return OutageCharge(verdict, updated, route)
    return None


def recheck(meta: Any, charged: OutageCharge, *, now: Optional[float] = None) -> Optional[OutageCharge]:
    """After the wait: the refusal that now stands against the charged retry (the record was closed meanwhile, e.g. a
    Stop, or the deadline passed), else None. An unreadable store answers None: the in-process checks still ran."""
    now = _now() if now is None else now
    try:
        raw = _read(meta, charged.route.key)
    except Exception:
        logger.debug("provider-outage recheck failed", exc_info=True)
        return None
    record = decode(raw, charged.route)
    if record is not None and record.first_outage_at != charged.record.first_outage_at:
        record = None  # another outage replaced this one: only the charged record's own deadline applies
    if record is not None and record.closed_reason is not None:
        if record.closed_reason == "recovered":
            return None  # the route answered meanwhile: the retry is welcome
        verdict: Verdict = "stopped" if record.closed_reason == "stopped" else (
            "exhausted" if record.closed_reason == "exhausted" else "expired")
        return OutageCharge(verdict, record, charged.route)
    current = record or charged.record
    if now >= current.deadline_at:
        expired = replace(current, closed_at=now, closed_reason="expired")
        try:
            if record is not None and raw is not None:
                meta.replace(charged.route.key, raw, expired.encode(charged.route))
        except Exception:
            logger.debug("provider-outage expiry write failed", exc_info=True)
        return OutageCharge("expired", expired, charged.route)
    return None


def close(meta: Any, route: OutageRoute, reason: CloseReason, *, now: Optional[float] = None) -> bool:
    """Close ``route``'s open outage with ``reason`` (``recovered`` also ends a given-up one); False when none is."""
    now = _now() if now is None else now
    for _ in range(_CAS_TRIES):
        raw = _read(meta, route.key)
        record = decode(raw, route)
        if raw is None or record is None:
            return False
        if record.closed_reason is not None and not (reason == "recovered" and record.closed_reason in _GAVE_UP):
            return False
        if meta.replace(route.key, raw, replace(record, closed_at=now, closed_reason=reason).encode(route)):
            return True
    return False


# ── The agent seam ───────────────────────────────────────────────────────────────────────────


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def route_for(agent: Any) -> Optional[OutageRoute]:
    """The agent's current chat and route, or None without a session id."""
    session_id = _text(getattr(agent, "session_id", None))
    if not session_id:
        return None
    return OutageRoute(session_id=session_id, provider=_text(getattr(agent, "provider", None)),
                       base_url=_text(getattr(agent, "base_url", None)), model=_text(getattr(agent, "model", None)))


def state_meta(agent: Any) -> Any:
    """The agent's store ``state_meta`` repository, or None (no store: the ladder stays in memory)."""
    from persistence.housekeeping.state_meta import StateMetaRepository
    meta = getattr(getattr(agent, "persistence", None), "state_meta", None)
    return meta if isinstance(meta, StateMetaRepository) else None


def _seen(agent: Any) -> dict[str, bool]:
    try:
        return vars(agent).setdefault(_SEEN_ATTR, {})
    except TypeError:  # no instance dict: nothing is remembered, each response reads the store
        return {}


def charge_for_agent(agent: Any, total: int) -> Optional[OutageCharge]:
    """Charge the agent's current route one attempt; None when the durable store is unavailable."""
    route, meta = route_for(agent), state_meta(agent)
    if route is None or meta is None:
        return None
    try:
        charged = charge(meta, route, total=total)
    except _UnusableStore:
        return None
    except Exception:
        logger.warning("Provider-outage budget unavailable for session %s; the ladder runs in memory",
                       route.session_id, exc_info=True)
        return None
    if charged is not None:
        _seen(agent)[route.key] = True  # open or given up: the route's next answer closes it
    return charged


def recheck_for_agent(agent: Any, charged: OutageCharge) -> Optional[OutageCharge]:
    meta = state_meta(agent)
    return None if meta is None else recheck(meta, charged)


def close_on_stop(agent: Any, charged: OutageCharge) -> None:
    """The person stopped the wait (a hard Stop, read from the interrupted result): the outage closes durably. A
    shutdown's or watchdog's interrupt never calls this, so its record stays open for the next boot."""
    meta = state_meta(agent)
    if meta is None:
        return
    try:
        close(meta, charged.route, "stopped")
        _seen(agent)[charged.route.key] = False
    except Exception:
        logger.debug("provider-outage stop write failed", exc_info=True)


def note_model_response(agent: Any) -> None:
    """A model response arrived on the agent's route: close its open outage (``recovered``). Reads the store once per
    route per agent; a record a previous process left open is closed by the first response after the restart."""
    route = route_for(agent)
    if route is None:
        return
    seen = _seen(agent)
    if seen.get(route.key) is False:
        return
    meta = state_meta(agent)
    if meta is None:
        return
    try:
        close(meta, route, "recovered")
    except Exception:
        logger.debug("provider-outage recovery write failed", exc_info=True)
        return
    seen[route.key] = False
