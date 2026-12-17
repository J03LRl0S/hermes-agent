"""Land a concurrent tool batch's results: each durable as soon as it finishes, the transcript in call order.

A batch ``[A (slow), B (fast)]`` used to keep B's finished result in memory until A returned, so a
process death while A ran lost B and a recovery re-dispatched it. Now the main thread wakes on every
completion and commits what finished at once:

* the next slot in call order is appended to ``messages`` and flushed, exactly as before;
* a slot that finished AHEAD of an earlier, still-running one is flushed to the session DB without
  joining the live transcript, and is appended (no second write: its persistence marker makes the
  flush skip it) when every earlier slot has landed. The live transcript, and so the next request,
  always reads in call order; the replayed transcript is put back in call order by the
  ``order_tool_results_by_call`` repair pass, since the durable rows of such a batch are in finish order.

Every write happens on the main thread through the agent's own flush, so the session's turn-lease and
authority fences refuse a stale owner's write exactly as they do for the in-order path, and a failed
write stops the batch (``_incremental_persistence_failed``) before anything else lands. A worker that
finishes after the batch closed (deadline, interrupt, failure) is never written. Console lines print
after the batch in call order, as before; ``tool.completed`` and the completion callbacks fire when
each row is durable.
"""

from __future__ import annotations

from typing import Callable


class ConcurrentBatchLanding:
    """Commit one concurrent batch's slots as they finish (``on_progress``) and close it (``finish``)."""

    def __init__(self, agent, messages: list, effective_task_id: str, batch, budget) -> None:
        self.agent, self.messages, self.effective_task_id = agent, messages, effective_task_id
        self.batch, self.budget = batch, budget
        self.next_slot = 0  # every slot below it is in ``messages``
        self.ahead: dict[int, dict] = {}  # durable rows waiting for an earlier slot to land
        self.console: dict[int, tuple] = {}  # slot -> (ref, duration, display result), printed by ``finish``
        self.closed = self.failed = False
        self.running_label = getattr(agent, "_current_tool", None)  # the batch's "a, b" status label

    def on_progress(self) -> None:
        """Commit every finished, uncommitted slot: in call order when it is next, ahead otherwise."""
        if self.closed or self.failed:
            return
        for index, outcome in enumerate(self.batch.results):
            if index < self.next_slot or index in self.ahead or outcome is None:
                continue
            if not self._commit(index, outcome):
                self._fail()
                return
        if self.running_label and self.next_slot < len(self.batch.results):
            self.agent._current_tool = self.running_label  # a commit cleared it while others still run

    def finish(self) -> bool:
        """Commit the rest in call order (synthesizing a result for any slot no worker filled), print the
        console lines, and close the batch; False when a write failed (the caller must stop)."""
        self.closed = True
        for index in range(self.next_slot, len(self.batch.results)):
            if self.failed:
                break
            if index < self.next_slot:
                continue  # landed by the drain after an earlier commit
            # A worker may finish between the deadline snapshot and this loop; prefer its real result.
            self.failed = not self._commit(index, self.batch.results[index])
        self._print_console()
        return not self.failed

    def _commit(self, index: int, outcome) -> bool:
        from agent import tool_executor as te

        agent, pc = self.agent, self.batch.parsed_calls[index]
        if outcome is None:
            ref, is_error, blocked = pc.ref(self.effective_task_id), True, False
            function_result, tool_duration, effect_disposition = te._unfinished_tool_result(
                agent, ref, timed_out=index in self.batch.timed_out_indices, timeout_s=self.batch.timeout_s,
            )
        else:
            ref, function_result, tool_duration = outcome.ref, outcome.result, outcome.duration
            is_error, blocked = outcome.is_error, outcome.blocked
            effect_disposition = "none" if blocked else None
            if pc.parse_error is not None:
                ref.emit_invalid_arguments(agent, outcome.result)
        committed = te._commit_tool_result(
            agent, self.messages, ref, function_result,
            budget=self.budget, tool_duration=tool_duration, is_error=is_error, blocked=blocked,
            effect_disposition=effect_disposition, observed=outcome is not None,
            data_use=outcome.data_use if outcome else frozenset(),
            error_preview=lambda res: te._multimodal_text_summary(res)[:200],
            land=self._lander(index),
        )
        if committed is None:
            return False
        _persisted, display_result, risk_metadata = committed
        self.console[index] = (ref, tool_duration, display_result)
        te._emit_tool_complete_and_risk(agent, ref, display_result, risk_metadata, blocked)
        return True

    def _lander(self, index: int) -> Callable[[dict], bool]:
        def land(tool_message: dict) -> bool:
            from agent import tool_executor as te

            if index != self.next_slot:
                landed = te._flush_session_db_after_tool_progress(
                    self.agent, self.messages, stage=f"tool result {tool_message.get('name')} (ahead)",
                    ahead=(tool_message,))
                if landed:
                    self.ahead[index] = tool_message
                return landed
            self.messages.append(tool_message)
            landed = te._flush_session_db_after_tool_progress(
                self.agent, self.messages, stage=f"tool result {tool_message.get('name')}")
            if landed:
                self._advance()
            return landed
        return land

    def _advance(self) -> None:
        """Move past the slot just appended, then append every durable row that was waiting on it."""
        self.next_slot += 1
        while self.next_slot in self.ahead:
            self.messages.append(self.ahead.pop(self.next_slot))
            self.next_slot += 1

    def _fail(self) -> None:
        """A write failed: land nothing more and start nothing more (parked workers never dispatch)."""
        self.failed = True
        self.batch.gate.abandon()

    def _print_console(self) -> None:
        from agent import tool_executor as te

        agent = self.agent
        for index in sorted(self.console):
            ref, tool_duration, display_result = self.console[index]
            if agent._should_emit_quiet_tool_messages():
                cute_msg = te._get_cute_tool_message_impl(ref.name, ref.args, tool_duration, result=display_result)
                agent._safe_print(f"  {cute_msg}")
            elif te._tool_progress_enabled(agent):
                te._print_tool_completed(agent, index + 1, tool_duration, te._multimodal_text_summary(display_result))

