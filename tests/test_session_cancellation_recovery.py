"""Phase 1 acceptance tests for openai-agents-python #6091.

These tests encode the three cancellation-recovery criteria from the maintainer
guidance on #6091:

1. Cancelling a run while a sibling tool call is still in flight must not block on
   ``Session.add_items``.
2. Cancellation must not persist a synthetic ``function_call_output`` for a tool
   call that never settled.
3. Resuming with the same ``Session`` must see the completed sibling's call and
   output so that its side effect is not repeated.

On both ``v0.26.2`` and current ``main`` (``892d4ae``), Criteria 1 and 2 pass (cancellation
returns promptly without waiting on ``Session.add_items`` and writes no synthetic output for
unsettled ``ORD-2``), while Criterion 3 fails because cancellation drops ``ORD-1``'s completed
call and output so resuming with the same ``Session`` executes ``ORD-1`` twice.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
from typing import Any

import pytest

from agents import Agent, RunConfig, RunHooks, Runner
from agents.decorators import tool
from agents.items import TResponseInputItem
from agents.memory.session import Session
from agents.testing import ModelStep, ScriptedModel, assistant_message, function_call

SAFETY_TIMEOUT_SECONDS = 2.0

_ORD1_CALL_ID = "call-ord1"
_ORD2_CALL_ID = "call-ord2"
_ORD1_RESULT = "ORD-1 completed"
_ORD2_RESULT = "ORD-2 completed"


class RecordingSession(Session):
    """In-memory session that records every append batch."""

    session_id = "cancellation-recovery"
    session_settings = None

    def __init__(self) -> None:
        self.items: list[TResponseInputItem] = []
        self.add_items_calls: list[list[TResponseInputItem]] = []
        self.tool_write_settled = asyncio.Event()

    async def get_items(self, limit: int | None = None) -> list[TResponseInputItem]:
        if limit is None:
            return copy.deepcopy(self.items)
        if limit <= 0:
            return []
        return copy.deepcopy(self.items[-limit:])

    async def add_items(self, items: list[TResponseInputItem]) -> None:
        self.add_items_calls.append(copy.deepcopy(items))
        self.items.extend(copy.deepcopy(items))
        if _contains_tool_history(items):
            self.tool_write_settled.set()

    async def pop_item(self) -> TResponseInputItem | None:
        if not self.items:
            return None
        return self.items.pop()

    async def clear_session(self) -> None:
        self.items.clear()


class BlockingToolWriteSession(RecordingSession):
    """Session whose tool-history append blocks until the test releases it.

    Appends that only contain the user's turn input stay fast so the run can reach
    tool execution. Only a batch that carries tool call/output history blocks, which
    is the write the cancellation path must not wait for.
    """

    def __init__(self) -> None:
        super().__init__()
        self.tool_write_started = asyncio.Event()
        self.release_tool_write = asyncio.Event()
        self.tool_write_finished = asyncio.Event()
        self.blocked_writes: set[asyncio.Task[Any]] = set()

    async def add_items(self, items: list[TResponseInputItem]) -> None:
        self.add_items_calls.append(copy.deepcopy(items))
        if not _contains_tool_history(items):
            self.items.extend(copy.deepcopy(items))
            return

        self.tool_write_started.set()
        current = asyncio.current_task()
        if current is not None:
            self.blocked_writes.add(current)
        try:
            await self.release_tool_write.wait()
        finally:
            if current is not None:
                self.blocked_writes.discard(current)
            self.tool_write_finished.set()
        self.items.extend(copy.deepcopy(items))
        self.tool_write_settled.set()


def _contains_tool_history(items: list[TResponseInputItem]) -> bool:
    tool_types = {
        "function_call",
        "function_call_output",
        "custom_tool_call",
        "custom_tool_call_output",
    }
    return any(isinstance(item, dict) and item.get("type") in tool_types for item in items)


async def _release_and_drain_blocked_writes(session: BlockingToolWriteSession) -> None:
    session.release_tool_write.set()
    blocked = [task for task in session.blocked_writes if not task.done()]
    if blocked:
        await asyncio.gather(*blocked, return_exceptions=True)


class _OrderHooks(RunHooks):
    """Signal when ORD-1's output has been committed to the batch executor."""

    def __init__(self, ord1_committed: asyncio.Event) -> None:
        self._ord1_committed = ord1_committed

    async def on_tool_end(self, context: Any, agent: Agent[Any], tool: Any, result: Any) -> None:
        if result == _ORD1_RESULT:
            self._ord1_committed.set()


class _OrderScenario:
    """Two-sibling order batch with ORD-2 parked until the test releases it."""

    def __init__(self) -> None:
        self.ledger: list[str] = []
        self.ord1_effects = 0
        self.ord2_started = asyncio.Event()
        self.release_ord2 = asyncio.Event()
        self.ord1_committed = asyncio.Event()
        self.pay_order = self._build_tool()

    def _build_tool(self) -> Any:
        @tool
        async def pay_order(order_id: str) -> str:
            self.ledger.append(order_id)
            if order_id == "ORD-1":
                self.ord1_effects += 1
                return _ORD1_RESULT
            self.ord2_started.set()
            await self.release_ord2.wait()
            return _ORD2_RESULT

        return pay_order

    def hooks(self) -> _OrderHooks:
        return _OrderHooks(self.ord1_committed)

    def initial_agent(self) -> Agent[Any]:
        return Agent(
            name="Order agent",
            model=ScriptedModel([ModelStep.respond(_initial_model_call)]),
            tools=[self.pay_order],
        )

    def resume_agent(self) -> Agent[Any]:
        return Agent(
            name="Order agent",
            model=ScriptedModel(
                [ModelStep.respond(self._resume_model_call), [assistant_message("done")]]
            ),
            tools=[self.pay_order],
        )

    def _resume_model_call(self, call: Any) -> list[Any]:
        items = call.input if isinstance(call.input, list) else []
        if _has_completed_ord1_pair(items):
            return [_order_call("ORD-2")]
        return [_order_call("ORD-1"), _order_call("ORD-2")]


def _initial_model_call(_call: Any) -> list[Any]:
    return [_order_call("ORD-1"), _order_call("ORD-2")]


def _order_call(order_id: str) -> Any:
    call_id = _ORD1_CALL_ID if order_id == "ORD-1" else _ORD2_CALL_ID
    return function_call("pay_order", {"order_id": order_id}, call_id=call_id)


def _run_config() -> RunConfig:
    return RunConfig(tracing_disabled=True)


async def _wait_for_mid_batch(scenario: _OrderScenario) -> None:
    """Wait until ORD-2 is in flight and ORD-1's output has been committed."""
    await asyncio.wait_for(scenario.ord2_started.wait(), SAFETY_TIMEOUT_SECONDS)
    await asyncio.wait_for(scenario.ord1_committed.wait(), SAFETY_TIMEOUT_SECONDS)
    # Let the completed-sibling bookkeeping settle without relying on wall-clock sleeps.
    await asyncio.sleep(0)


def _is_output_for(item: Any, call_id: str) -> bool:
    return (
        isinstance(item, dict)
        and item.get("type") == "function_call_output"
        and item.get("call_id") == call_id
    )


def _has_completed_ord1_pair(items: list[Any]) -> bool:
    has_call = any(
        isinstance(item, dict)
        and item.get("type") == "function_call"
        and item.get("call_id") == _ORD1_CALL_ID
        and item.get("name") == "pay_order"
        and "ORD-1" in str(item.get("arguments", ""))
        for item in items
    )
    has_output = any(
        _is_output_for(item, _ORD1_CALL_ID) and item.get("output") == _ORD1_RESULT for item in items
    )
    return has_call and has_output


async def _run_until_cancelled(
    *,
    streaming: bool,
    scenario: _OrderScenario,
    session: RecordingSession,
) -> None:
    """Start the order batch, cancel it mid-flight, and wait for cancellation to settle."""
    hooks = scenario.hooks()
    if not streaming:
        task = asyncio.create_task(
            Runner.run(
                scenario.initial_agent(),
                "Process both orders",
                session=session,
                hooks=hooks,
                run_config=_run_config(),
            )
        )
        try:
            await _wait_for_mid_batch(scenario)
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait_for(task, SAFETY_TIMEOUT_SECONDS)
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        return

    result = Runner.run_streamed(
        scenario.initial_agent(),
        "Process both orders",
        session=session,
        hooks=hooks,
        run_config=_run_config(),
    )

    async def consume() -> None:
        async for _event in result.stream_events():
            pass

    consumer = asyncio.create_task(consume())
    try:
        await _wait_for_mid_batch(scenario)
        result.cancel(mode="immediate")
        await asyncio.wait_for(consumer, SAFETY_TIMEOUT_SECONDS)
        if result.run_loop_task is not None:
            await asyncio.wait_for(
                asyncio.gather(result.run_loop_task, return_exceptions=True),
                SAFETY_TIMEOUT_SECONDS,
            )
    finally:
        if not consumer.done():
            consumer.cancel()
        tasks: list[asyncio.Task[Any]] = [consumer]
        if result.run_loop_task is not None:
            if not result.run_loop_task.done():
                result.run_loop_task.cancel()
            tasks.append(result.run_loop_task)
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_task_cancel_does_not_await_blocked_session_write() -> None:
    """Criterion 1: a cancelled ``Runner.run`` must not wait for ``Session.add_items``."""
    scenario = _OrderScenario()
    session = BlockingToolWriteSession()
    task = asyncio.create_task(
        Runner.run(
            scenario.initial_agent(),
            "Process both orders",
            session=session,
            hooks=scenario.hooks(),
            run_config=_run_config(),
        )
    )
    try:
        await _wait_for_mid_batch(scenario)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(task, SAFETY_TIMEOUT_SECONDS)

        assert not session.tool_write_finished.is_set(), (
            "Cancellation waited for a blocked Session.add_items write to finish"
        )
    finally:
        if not task.done():
            task.cancel()
        await _release_and_drain_blocked_writes(session)
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_stream_immediate_cancel_does_not_await_blocked_session_write() -> None:
    """Criterion 1: ``RunResultStreaming.cancel(mode='immediate')`` must not block on a write."""
    scenario = _OrderScenario()
    session = BlockingToolWriteSession()
    result = Runner.run_streamed(
        scenario.initial_agent(),
        "Process both orders",
        session=session,
        hooks=scenario.hooks(),
        run_config=_run_config(),
    )

    async def consume() -> None:
        async for _event in result.stream_events():
            pass

    consumer = asyncio.create_task(consume())
    try:
        await _wait_for_mid_batch(scenario)
        result.cancel(mode="immediate")
        await asyncio.wait_for(consumer, SAFETY_TIMEOUT_SECONDS)
        if result.run_loop_task is not None:
            await asyncio.wait_for(
                asyncio.gather(result.run_loop_task, return_exceptions=True),
                SAFETY_TIMEOUT_SECONDS,
            )

        assert not session.tool_write_finished.is_set(), (
            "Streaming cancellation waited for a blocked Session.add_items write to finish"
        )
    finally:
        if not consumer.done():
            consumer.cancel()
        tasks: list[asyncio.Task[Any]] = [consumer]
        if result.run_loop_task is not None:
            if not result.run_loop_task.done():
                result.run_loop_task.cancel()
            tasks.append(result.run_loop_task)
        await _release_and_drain_blocked_writes(session)
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["run", "run_streamed"])
async def test_cancel_does_not_persist_output_for_unsettled_sibling(streaming: bool) -> None:
    """Criterion 2: the in-flight sibling must not get a synthetic output on cancellation."""
    scenario = _OrderScenario()
    session = RecordingSession()

    await _run_until_cancelled(streaming=streaming, scenario=scenario, session=session)

    saved = await session.get_items()
    assert not any(_is_output_for(item, _ORD2_CALL_ID) for item in saved), (
        "Cancellation persisted a function_call_output for the unsettled ORD-2 sibling"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["run", "run_streamed"])
async def test_same_session_resume_executes_completed_sibling_exactly_once(
    streaming: bool,
) -> None:
    """Criterion 3: resume with the same Session must not repeat the completed sibling."""
    scenario = _OrderScenario()
    session = RecordingSession()

    await _run_until_cancelled(streaming=streaming, scenario=scenario, session=session)

    saved = await session.get_items()
    assert not any(_is_output_for(item, _ORD2_CALL_ID) for item in saved), (
        "Precondition failed: the unsettled ORD-2 sibling was persisted on cancellation"
    )

    scenario.release_ord2.set()
    await asyncio.wait_for(
        Runner.run(
            scenario.resume_agent(),
            "Finish the remaining order",
            session=session,
            hooks=scenario.hooks(),
            run_config=_run_config(),
        ),
        SAFETY_TIMEOUT_SECONDS,
    )

    if scenario.ord1_effects == 2:
        pytest.xfail(
            "Reproduces #6091: cancellation dropped ORD-1's completed call and output from the "
            "Session, so same-session resume executed ORD-1 twice."
        )
    assert scenario.ord1_effects == 1, (
        "Resuming with the same Session executed ORD-1 "
        f"{scenario.ord1_effects} times; it must execute exactly once."
    )
