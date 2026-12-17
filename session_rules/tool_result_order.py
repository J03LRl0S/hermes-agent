"""Replay a parallel tool batch's results in the order its assistant row called them.

A concurrent batch makes each result durable the moment it finishes (``agent.tool_batch_publication``),
so a fast call that finished before a slow, earlier one is stored first: the rows of
``assistant(calls A, B)`` can read ``B, A``. The live transcript always listed them ``A, B``, so the
request the model saw and every later prefix it cached say ``A, B``; a replay that kept the stored
order would send a prefix the model never saw (a prompt-cache miss every turn after the batch). This
alternation-repair pass puts the run back in call order. It moves rows only inside the contiguous
tool run that directly follows one assistant row, and only when every result in the run pairs with
exactly one distinct call; anything ambiguous is left as stored. Standard library only.
"""

from __future__ import annotations

from typing import Any, Optional


def _call_slots(assistant: dict, run: list[dict]) -> Optional[list[int]]:
    """Each result's call position in ``assistant``'s ``tool_calls``; None when any pairing is ambiguous."""
    from session_rules.turns import tool_call_id_variants, tool_result_id_variants

    position: dict[str, int] = {}
    for index, call in enumerate(assistant.get("tool_calls") or ()):
        for variant in tool_call_id_variants(call):
            position.setdefault(variant, index)
    slots: list[int] = []
    for result in run:
        hits = {position[v] for v in tool_result_id_variants(result.get("tool_call_id")) if v in position}
        if len(hits) != 1:
            return None
        slots.append(hits.pop())
    return slots if len(set(slots)) == len(slots) else None


def order_tool_results_by_call(messages: list[Any]) -> tuple[list[Any], int]:
    """Repair pass: sort each assistant's following tool run into call order; returns ``(messages, repairs)``."""
    ordered: Optional[list[Any]] = None
    repairs = 0
    index = 0
    while index < len(messages):
        msg = messages[index]
        index += 1
        if not (isinstance(msg, dict) and msg.get("role") == "assistant" and msg.get("tool_calls")):
            continue
        start = index
        while index < len(messages) and isinstance(messages[index], dict) and messages[index].get("role") == "tool":
            index += 1
        run = messages[start:index]
        slots = _call_slots(msg, run) if len(run) > 1 else None
        if slots is None or slots == sorted(slots):
            continue
        ordered = list(messages) if ordered is None else ordered
        ordered[start:index] = [result for _slot, result in sorted(zip(slots, run), key=lambda pair: pair[0])]
        repairs += 1
    return (messages if ordered is None else ordered), repairs
