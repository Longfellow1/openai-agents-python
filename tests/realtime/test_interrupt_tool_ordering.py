"""Offline timing and operation-ID durability matrix for Realtime tool interrupts (#5416)."""

from __future__ import annotations

import asyncio
import json

import pytest

from agents import function_tool
from agents.realtime.agent import RealtimeAgent
from agents.realtime.model_events import RealtimeModelToolCallEvent
from agents.realtime.model_inputs import (
    RealtimeModelSendInterrupt,
    RealtimeModelSendToolOutput,
    RealtimeModelSendUserInput,
)
from agents.realtime.session import RealtimeSession
from agents.realtime.testing import ScriptedRealtimeModel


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


@pytest.mark.asyncio
async def test_realtime_close_before_async_completion_loses_operation_id_without_ledger() -> None:
    """Confirm interrupt+close drops in-flight call_id/op_id from history unless tracked."""
    started = asyncio.Event()
    release_tool = asyncio.Event()
    service_ops: dict[str, str] = {}
    executions: list[str] = []

    @function_tool
    async def issue_refund(order_id: str) -> str:
        op_id = f"op-{order_id}"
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
    await session.__aexit__(None, None, None)
    release_tool.set()

    # Without an external dispatch ledger, session history and outbound events retain no op ID.
    assert session._history == []
    assert not any(isinstance(event, RealtimeModelSendToolOutput) for event in model.sent_events)
    assert service_ops == {"op-ORD-1": "committed"}
    assert executions == ["ORD-1"]
