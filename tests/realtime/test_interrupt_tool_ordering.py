"""Offline timing and operation-ID durability matrix for Realtime tool interrupts (#5416)."""

from __future__ import annotations

import asyncio
import json

import pytest

from agents import function_tool
from agents.realtime import (
    RealtimeAgent,
    RealtimeSession,
    RealtimeSessionEvent,
    RealtimeToolEnd,
    RealtimeToolStart,
    RealtimeUnsettledToolCall,
)
from agents.realtime.model_events import RealtimeModelToolCallEvent
from agents.realtime.model_inputs import (
    RealtimeModelSendInterrupt,
    RealtimeModelSendToolOutput,
    RealtimeModelSendUserInput,
)
from agents.realtime.testing import ScriptedRealtimeModel
from agents.tool_context import ToolContext


@pytest.mark.asyncio
@pytest.mark.parametrize("async_tool_calls", [True, False], ids=["async-on", "async-off"])
@pytest.mark.parametrize(
    "timing",
    ["before_tool_finish", "after_tool_finish_control"],
)
async def test_realtime_interrupt_ordering_matrix(
    async_tool_calls: bool,
    timing: str,
) -> None:
    """Verify #5416 outbound ordering across async_tool_calls and interrupt timing."""
    started = asyncio.Event()
    release_tool = asyncio.Event()
    ledger: list[str] = []

    @function_tool
    async def issue_refund(order_id: str) -> str:
        ledger.append(order_id)
        started.set()
        await release_tool.wait()
        return json.dumps({"operation_id": f"op-{order_id}", "status": "refunded"})

    agent = RealtimeAgent(name="billing", instructions="Refund orders.", tools=[issue_refund])
    model = ScriptedRealtimeModel(strict=False)

    async with RealtimeSession(
        model,
        agent,
        None,
        run_config={"async_tool_calls": async_tool_calls},
    ) as session:
        streamed_events: list[RealtimeSessionEvent] = []

        async def collect_events() -> None:
            async for session_event in session:
                streamed_events.append(session_event)

        consumer = asyncio.create_task(collect_events())
        await asyncio.sleep(0)
        on_event_task = asyncio.create_task(
            session.on_event(
                RealtimeModelToolCallEvent(
                    name="issue_refund",
                    call_id="call_refund_1",
                    arguments='{"order_id": "ORD-1"}',
                )
            )
        )
        await asyncio.wait_for(started.wait(), timeout=2)

        if timing == "before_tool_finish":
            if async_tool_calls:
                await asyncio.wait_for(on_event_task, timeout=2)
            else:
                # Synchronous dispatch blocks on_event while the slow refund waits.
                assert not on_event_task.done()

            await session.interrupt()
            await session.send_message("Wait, stop that refund and check status")
            release_tool.set()
            if not async_tool_calls:
                await asyncio.wait_for(on_event_task, timeout=2)
            if session._tool_call_tasks:
                await asyncio.gather(*session._tool_call_tasks)

            event_types = [type(event) for event in model.sent_events]
            assert event_types.index(RealtimeModelSendInterrupt) < event_types.index(
                RealtimeModelSendUserInput
            )
            assert event_types.index(RealtimeModelSendUserInput) < event_types.index(
                RealtimeModelSendToolOutput
            )
        else:
            release_tool.set()
            await asyncio.wait_for(on_event_task, timeout=2)
            if session._tool_call_tasks:
                await asyncio.gather(*session._tool_call_tasks)
            await session.send_message("What happened to ORD-1?")

            event_types = [type(event) for event in model.sent_events]
            assert RealtimeModelSendInterrupt not in event_types
            assert event_types.index(RealtimeModelSendToolOutput) < event_types.index(
                RealtimeModelSendUserInput
            )

        assert ledger == ["ORD-1"]
        assert session.unsettled_tool_calls == ()
        await session.close()
        await asyncio.wait_for(consumer, timeout=2)

        tool_starts = [e for e in streamed_events if isinstance(e, RealtimeToolStart)]
        tool_ends = [e for e in streamed_events if isinstance(e, RealtimeToolEnd)]
        assert len(tool_starts) == 1
        assert tool_starts[0].call_id == "call_refund_1"
        assert len(tool_ends) == 1
        assert tool_ends[0].call_id == "call_refund_1"


@pytest.mark.asyncio
async def test_realtime_unsettled_calls_survive_interrupt_and_close_for_reconciliation() -> None:
    """Interrupted in-flight calls remain inspectable after close for op-ID reconciliation."""
    started = asyncio.Event()
    release_tool = asyncio.Event()
    service_ops: dict[str, str] = {}
    executions: list[str] = []

    @function_tool
    async def issue_refund(ctx: ToolContext[None], order_id: str) -> str:
        op_id = f"op-{ctx.tool_call_id}"
        if op_id in service_ops:
            return json.dumps({"operation_id": op_id, "status": service_ops[op_id]})
        executions.append(order_id)
        service_ops[op_id] = "committed"
        started.set()
        await release_tool.wait()
        return json.dumps({"operation_id": op_id, "status": "refunded"})

    agent = RealtimeAgent(name="billing", instructions="Refund orders.", tools=[issue_refund])
    model = ScriptedRealtimeModel(strict=False)
    session = RealtimeSession(model, agent, None, run_config={"async_tool_calls": True})

    await session.__aenter__()
    await session.on_event(
        RealtimeModelToolCallEvent(
            name="issue_refund",
            call_id="call_refund_1",
            arguments='{"order_id": "ORD-1"}',
        )
    )
    await asyncio.wait_for(started.wait(), timeout=2)
    await session.interrupt()

    assert session.unsettled_tool_calls == (
        RealtimeUnsettledToolCall(
            call_id="call_refund_1",
            tool_name="issue_refund",
            arguments='{"order_id": "ORD-1"}',
            interrupted=True,
        ),
    )

    await session.__aexit__(None, None, None)
    release_tool.set()

    # Default conversation history stays empty, while unsettled calls preserve the op-ID handle.
    assert session._history == []
    assert not any(isinstance(event, RealtimeModelSendToolOutput) for event in model.sent_events)
    assert session.unsettled_tool_calls == (
        RealtimeUnsettledToolCall(
            call_id="call_refund_1",
            tool_name="issue_refund",
            arguments='{"order_id": "ORD-1"}',
            interrupted=True,
        ),
    )

    # Simulate an application checking the payment service before issuing a duplicate retry.
    unsettled = session.unsettled_tool_calls[0]
    reconciled_op_id = f"op-{unsettled.call_id}"
    assert service_ops.get(reconciled_op_id) == "committed"
    assert executions == ["ORD-1"]


@pytest.mark.asyncio
async def test_realtime_close_before_tool_execution_starts_clears_unsettled_call() -> None:
    """Closing before invoke_function_tool starts must not retain a phantom unsettled call."""
    executed: list[str] = []

    @function_tool
    async def issue_refund(order_id: str) -> str:
        executed.append(order_id)
        return "ok"

    agent = RealtimeAgent(name="billing", instructions="Refund orders.", tools=[issue_refund])
    model = ScriptedRealtimeModel(strict=False)
    session = RealtimeSession(model, agent, None, run_config={"async_tool_calls": False})

    async def closing_put_event(event: object) -> bool:
        if isinstance(event, RealtimeToolStart):
            session._closing = True
        return True

    session._put_event = closing_put_event  # type: ignore[method-assign]
    await session.__aenter__()
    await session.on_event(
        RealtimeModelToolCallEvent(
            name="issue_refund",
            call_id="call_pre_exec_close",
            arguments='{"order_id": "ORD-1"}',
        )
    )
    session._closing = False
    await session.__aexit__(None, None, None)

    assert executed == []
    assert session.unsettled_tool_calls == ()


@pytest.mark.asyncio
async def test_realtime_close_during_output_send_preserves_unsettled_call() -> None:
    """Closing while sending tool output keeps the unsettled call intact."""
    executed: list[str] = []
    send_started = asyncio.Event()
    release_send = asyncio.Event()

    @function_tool
    async def issue_refund(order_id: str) -> str:
        executed.append(order_id)
        return "refunded"

    class PausedOutputSendModel(ScriptedRealtimeModel):
        async def send_event(self, event: object) -> None:
            if isinstance(event, RealtimeModelSendToolOutput):
                send_started.set()
                await release_send.wait()
                raise RuntimeError("transport closing")
            await super().send_event(event)  # type: ignore[arg-type]

    agent = RealtimeAgent(name="billing", instructions="Refund orders.", tools=[issue_refund])
    model = PausedOutputSendModel(strict=False)
    session = RealtimeSession(model, agent, None, run_config={"async_tool_calls": True})

    await session.__aenter__()
    await session.on_event(
        RealtimeModelToolCallEvent(
            name="issue_refund",
            call_id="call_close_on_send",
            arguments='{"order_id": "ORD-1"}',
        )
    )
    await asyncio.wait_for(send_started.wait(), timeout=2)

    close_task = asyncio.create_task(session.close())
    await asyncio.sleep(0)
    release_send.set()
    await asyncio.wait_for(close_task, timeout=2)

    assert executed == ["ORD-1"]
    assert session.unsettled_tool_calls == (
        RealtimeUnsettledToolCall(
            call_id="call_close_on_send",
            tool_name="issue_refund",
            arguments='{"order_id": "ORD-1"}',
            interrupted=False,
        ),
    )


@pytest.mark.asyncio
async def test_realtime_concurrent_calls_only_retain_unsettled_after_interrupt_and_close() -> None:
    """Only in-flight calls without committed outputs remain after concurrent interruption."""
    slow_started = asyncio.Event()
    release_slow = asyncio.Event()

    @function_tool
    async def fast_lookup(order_id: str) -> str:
        return f"checked-{order_id}"

    @function_tool
    async def slow_refund(order_id: str) -> str:
        slow_started.set()
        await release_slow.wait()
        return f"refunded-{order_id}"

    agent = RealtimeAgent(
        name="billing",
        instructions="Look up and refund orders.",
        tools=[fast_lookup, slow_refund],
    )
    model = ScriptedRealtimeModel(strict=False)
    session = RealtimeSession(model, agent, None, run_config={"async_tool_calls": True})
    streamed_events: list[RealtimeSessionEvent] = []
    fast_ended = asyncio.Event()

    async def collect_events() -> None:
        async for session_event in session:
            streamed_events.append(session_event)
            if isinstance(session_event, RealtimeToolEnd) and session_event.call_id == "call_fast":
                fast_ended.set()

    await session.__aenter__()
    consumer = asyncio.create_task(collect_events())
    await asyncio.sleep(0)

    await model.emit(
        RealtimeModelToolCallEvent(
            name="fast_lookup",
            call_id="call_fast",
            arguments='{"order_id": "ORD-1"}',
        ),
        RealtimeModelToolCallEvent(
            name="slow_refund",
            call_id="call_slow",
            arguments='{"order_id": "ORD-2"}',
        ),
    )
    await asyncio.wait_for(fast_ended.wait(), timeout=2)
    await asyncio.wait_for(slow_started.wait(), timeout=2)
    await session.interrupt()
    await session.close()
    release_slow.set()
    await asyncio.wait_for(consumer, timeout=2)

    started_ids = [e.call_id for e in streamed_events if isinstance(e, RealtimeToolStart)]
    ended_ids = [e.call_id for e in streamed_events if isinstance(e, RealtimeToolEnd)]
    assert set(started_ids) == {"call_fast", "call_slow"}
    assert ended_ids == ["call_fast"]
    assert session.unsettled_tool_calls == (
        RealtimeUnsettledToolCall(
            call_id="call_slow",
            tool_name="slow_refund",
            arguments='{"order_id": "ORD-2"}',
            interrupted=True,
        ),
    )


@pytest.mark.asyncio
async def test_realtime_tool_send_failure_keeps_unsettled_until_retry_succeeds() -> None:
    """Transient output send failures keep unsettled entry until replay commits it."""

    @function_tool
    async def issue_refund(order_id: str) -> str:
        return f"refunded-{order_id}"

    class FailFirstToolSendModel(ScriptedRealtimeModel):
        def __init__(self) -> None:
            super().__init__(strict=False)
            self.fail_next = True

        async def send_event(self, event: object) -> None:
            if isinstance(event, RealtimeModelSendToolOutput) and self.fail_next:
                self.fail_next = False
                raise RuntimeError("transient send error")
            await super().send_event(event)  # type: ignore[arg-type]

    agent = RealtimeAgent(name="billing", instructions="Refund orders.", tools=[issue_refund])
    model = FailFirstToolSendModel()
    call_event = RealtimeModelToolCallEvent(
        name="issue_refund",
        call_id="call_retry_send",
        arguments='{"order_id": "ORD-1"}',
    )

    async with RealtimeSession(
        model, agent, None, run_config={"async_tool_calls": True}
    ) as session:
        await session.on_event(call_event)
        await asyncio.gather(*list(session._tool_call_tasks), return_exceptions=True)
        assert session.unsettled_tool_calls == (
            RealtimeUnsettledToolCall(
                call_id="call_retry_send",
                tool_name="issue_refund",
                arguments='{"order_id": "ORD-1"}',
                interrupted=False,
            ),
        )

        await session.on_event(call_event)
        await asyncio.gather(*list(session._tool_call_tasks))
        assert session.unsettled_tool_calls == ()
