from __future__ import annotations

import asyncio
from typing import Any

import pytest

from agents import (
    AgentHookContext,
    RunContextWrapper,
    Tool,
    ToolGuardrailFunctionOutput,
    function_tool,
    tool_input_guardrail,
)
from agents.realtime import (
    RealtimeAgent,
    RealtimeAgentHooks,
    RealtimeRunner,
    realtime_handoff,
)
from agents.realtime.model_events import (
    RealtimeModelAudioInterruptedEvent,
    RealtimeModelEndOfStreamEvent,
    RealtimeModelToolCallEvent,
    RealtimeModelTurnEndedEvent,
    RealtimeModelTurnStartedEvent,
)
from agents.realtime.model_inputs import (
    RealtimeModelSendSessionUpdate,
    RealtimeModelSendToolOutput,
    RealtimeModelSendUserInput,
)
from agents.realtime.testing import RealtimeStep, ScriptedRealtimeModel
from agents.tool_context import ToolContext


class RecordingRealtimeHooks(RealtimeAgentHooks[Any]):
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    async def on_start(self, context: AgentHookContext[Any], agent: RealtimeAgent[Any]) -> None:
        assert isinstance(context, AgentHookContext)
        self.calls.append(("on_start", agent.name))

    async def on_end(
        self, context: AgentHookContext[Any], agent: RealtimeAgent[Any], output: Any
    ) -> None:
        assert isinstance(context, AgentHookContext)
        self.calls.append(("on_end", (agent.name, output)))

    async def on_handoff(
        self,
        context: RunContextWrapper[Any],
        agent: RealtimeAgent[Any],
        source: RealtimeAgent[Any],
    ) -> None:
        assert isinstance(context, RunContextWrapper)
        self.calls.append(("on_handoff", (source.name, agent.name)))

    async def on_tool_start(
        self, context: RunContextWrapper[Any], agent: RealtimeAgent[Any], tool: Tool
    ) -> None:
        assert isinstance(context, ToolContext)
        self.calls.append(
            ("on_tool_start", (agent.name, tool.name, context.tool_call_id, context.tool_arguments))
        )

    async def on_tool_end(
        self,
        context: RunContextWrapper[Any],
        agent: RealtimeAgent[Any],
        tool: Tool,
        result: object,
    ) -> None:
        assert isinstance(context, ToolContext)
        self.calls.append(("on_tool_end", (agent.name, tool.name, context.tool_call_id, result)))


def _single_tool_model(
    tool_name: str,
    call_id: str,
    arguments: str,
    *,
    response_id: str | None = None,
    extra_first_step_events: list[Any] | None = None,
    end_stream: bool = False,
) -> ScriptedRealtimeModel:
    first_emit: list[Any] = [
        RealtimeModelTurnStartedEvent(response_id=response_id),
        RealtimeModelToolCallEvent(name=tool_name, call_id=call_id, arguments=arguments),
    ]
    if extra_first_step_events:
        first_emit.extend(extra_first_step_events)
    second_emit: list[Any] = [RealtimeModelTurnEndedEvent(response_id=response_id)]
    if end_stream:
        second_emit.append(RealtimeModelEndOfStreamEvent())
    return ScriptedRealtimeModel(
        steps=[
            RealtimeStep(expect=RealtimeModelSendUserInput, emit=first_emit),
            RealtimeStep(expect=RealtimeModelSendToolOutput, emit=second_emit),
        ]
    )


@pytest.mark.asyncio
async def test_realtime_agent_hooks_fire_for_turn_and_tool_lifecycle() -> None:
    @function_tool
    def ping(label: str) -> str:
        return f"pong:{label}"

    hooks = RecordingRealtimeHooks()
    agent = RealtimeAgent(
        name="triage",
        instructions="You are helpful.",
        tools=[ping],
        hooks=hooks,
    )
    model = _single_tool_model("ping", "call_1", '{"label":"ok"}')

    runner = RealtimeRunner(starting_agent=agent, model=model)
    seen: set[str] = set()
    async with await runner.run() as session:
        await session.send_message("run ping")
        async for event in session:
            seen.add(event.type)
            if {"agent_end", "tool_end"} <= seen:
                break

    model.assert_complete()
    assert hooks.calls == [
        ("on_start", "triage"),
        ("on_tool_start", ("triage", "ping", "call_1", '{"label":"ok"}')),
        ("on_tool_end", ("triage", "ping", "call_1", "pong:ok")),
        ("on_end", ("triage", None)),
    ]


@pytest.mark.asyncio
async def test_realtime_agent_hooks_fire_on_handoff_and_next_agent_turn() -> None:
    hooks_a = RecordingRealtimeHooks()
    hooks_b = RecordingRealtimeHooks()
    specialist = RealtimeAgent(name="specialist", instructions="Handle details.", hooks=hooks_b)
    triage = RealtimeAgent(
        name="triage",
        instructions="Route requests.",
        handoffs=[realtime_handoff(specialist)],
        hooks=hooks_a,
    )
    model = ScriptedRealtimeModel(
        steps=[
            RealtimeStep(
                expect=RealtimeModelSendUserInput,
                emit=[
                    RealtimeModelTurnStartedEvent(),
                    RealtimeModelToolCallEvent(
                        name="transfer_to_specialist",
                        call_id="call_handoff",
                        arguments="{}",
                    ),
                ],
            ),
            RealtimeStep(expect=RealtimeModelSendSessionUpdate),
            RealtimeStep(
                expect=RealtimeModelSendToolOutput,
                emit=[
                    RealtimeModelTurnEndedEvent(),
                    RealtimeModelTurnStartedEvent(),
                    RealtimeModelTurnEndedEvent(),
                ],
            ),
        ]
    )

    runner = RealtimeRunner(starting_agent=triage, model=model)
    agent_ends = 0
    async with await runner.run() as session:
        await session.send_message("transfer me")
        async for event in session:
            if event.type == "agent_end":
                agent_ends += 1
                if agent_ends == 2:
                    break

    model.assert_complete()
    assert hooks_a.calls == [
        ("on_start", "triage"),
        ("on_handoff", ("triage", "specialist")),
        ("on_end", ("triage", None)),
    ]
    assert hooks_b.calls == [
        ("on_start", "specialist"),
        ("on_end", ("specialist", None)),
    ]


@pytest.mark.asyncio
async def test_realtime_agent_tool_hooks_skipped_when_approval_rejected() -> None:
    @function_tool(needs_approval=True)
    def delete_item(item_id: str) -> str:
        return f"deleted:{item_id}"

    hooks = RecordingRealtimeHooks()
    agent = RealtimeAgent(
        name="triage",
        instructions="Ask before deleting.",
        tools=[delete_item],
        hooks=hooks,
    )
    model = _single_tool_model(
        "delete_item",
        "call_reject",
        '{"item_id":"1"}',
    )

    runner = RealtimeRunner(starting_agent=agent, model=model)
    seen: set[str] = set()
    async with await runner.run() as session:
        await session.send_message("delete 1")
        async for event in session:
            seen.add(event.type)
            if event.type == "tool_approval_required":
                await session.reject_tool_call(event.call_id)
            if {"agent_end", "tool_end"} <= seen:
                break

    model.assert_complete()
    assert hooks.calls == [
        ("on_start", "triage"),
        ("on_end", ("triage", None)),
    ]


@pytest.mark.asyncio
async def test_realtime_agent_tool_hooks_skipped_when_input_guardrail_rejects() -> None:
    executed = False

    @tool_input_guardrail
    def block_call(data: Any) -> ToolGuardrailFunctionOutput:
        return ToolGuardrailFunctionOutput.reject_content("blocked by input guardrail")

    @function_tool(tool_input_guardrails=[block_call])
    def sensitive(value: str) -> str:
        nonlocal executed
        executed = True
        return f"ran:{value}"

    hooks = RecordingRealtimeHooks()
    agent = RealtimeAgent(
        name="triage",
        instructions="Guard inputs.",
        tools=[sensitive],
        hooks=hooks,
    )
    model = _single_tool_model(
        "sensitive",
        "call_guard",
        '{"value":"x"}',
        response_id="resp_guard",
    )

    runner = RealtimeRunner(starting_agent=agent, model=model)
    seen: set[str] = set()
    async with await runner.run() as session:
        await session.send_message("run sensitive")
        async for event in session:
            seen.add(event.type)
            if {"agent_end", "tool_end"} <= seen:
                break

    model.assert_complete()
    assert executed is False
    assert hooks.calls == [
        ("on_start", "triage"),
        ("on_end", ("triage", None)),
    ]


@pytest.mark.asyncio
async def test_realtime_agent_hooks_fire_per_response_across_multiple_response_ids() -> None:
    hooks = RecordingRealtimeHooks()
    agent = RealtimeAgent(name="triage", instructions="Multi-response.", hooks=hooks)
    model = ScriptedRealtimeModel(
        steps=[
            RealtimeStep(
                expect=RealtimeModelSendUserInput,
                emit=[
                    RealtimeModelTurnStartedEvent(response_id="resp_1"),
                    RealtimeModelTurnEndedEvent(response_id="resp_1"),
                    RealtimeModelTurnStartedEvent(response_id="resp_2"),
                    RealtimeModelTurnEndedEvent(response_id="resp_2"),
                ],
            ),
        ]
    )

    runner = RealtimeRunner(starting_agent=agent, model=model)
    agent_ends = 0
    async with await runner.run() as session:
        await session.send_message("two responses")
        async for event in session:
            if event.type == "agent_end":
                agent_ends += 1
                if agent_ends == 2:
                    break

    model.assert_complete()
    assert hooks.calls == [
        ("on_start", "triage"),
        ("on_end", ("triage", None)),
        ("on_start", "triage"),
        ("on_end", ("triage", None)),
    ]


@pytest.mark.asyncio
async def test_on_tool_end_exception_does_not_strand_sent_tool_output() -> None:
    tool_runs = 0

    @function_tool
    def ping(label: str) -> str:
        nonlocal tool_runs
        tool_runs += 1
        return f"pong:{label}"

    class FailingToolEndHooks(RecordingRealtimeHooks):
        async def on_tool_end(
            self,
            context: RunContextWrapper[Any],
            agent: RealtimeAgent[Any],
            tool: Tool,
            result: object,
        ) -> None:
            await super().on_tool_end(context, agent, tool, result)
            raise RuntimeError("hook boom")

    hooks = FailingToolEndHooks()
    agent = RealtimeAgent(name="triage", instructions="Helpful.", tools=[ping], hooks=hooks)
    model = _single_tool_model(
        "ping",
        "call_err",
        '{"label":"ok"}',
        response_id="resp_err",
        end_stream=True,
    )

    runner = RealtimeRunner(starting_agent=agent, model=model)
    captured_error: BaseException | None = None
    pending_outputs_after: dict[str, Any] | None = None
    try:
        async with await runner.run() as session:
            try:
                await session.send_message("run ping")
                async for _event in session:
                    pass
                for _ in range(10):
                    if session._stored_exception is not None:
                        break
                    await asyncio.sleep(0)
                captured_error = session._stored_exception
            finally:
                pending_outputs_after = dict(session._pending_tool_outputs)
    except RuntimeError as exc:
        captured_error = exc

    model.assert_complete()
    assert isinstance(captured_error, RuntimeError)
    assert str(captured_error) == "hook boom"
    assert tool_runs == 1
    assert any(isinstance(sent, RealtimeModelSendToolOutput) for sent in model.sent_events)
    assert pending_outputs_after is not None
    assert pending_outputs_after == {}
    assert hooks.calls == [
        ("on_start", "triage"),
        ("on_tool_start", ("triage", "ping", "call_err", '{"label":"ok"}')),
        ("on_tool_end", ("triage", "ping", "call_err", "pong:ok")),
        ("on_end", ("triage", None)),
    ]


@pytest.mark.asyncio
async def test_on_handoff_exception_does_not_desync_server_session_update() -> None:
    class FailingHandoffHooks(RecordingRealtimeHooks):
        async def on_handoff(
            self,
            context: RunContextWrapper[Any],
            agent: RealtimeAgent[Any],
            source: RealtimeAgent[Any],
        ) -> None:
            await super().on_handoff(context, agent, source)
            raise RuntimeError("handoff boom")

    hooks_a = FailingHandoffHooks()
    specialist = RealtimeAgent(name="specialist", instructions="Handle details.")
    triage = RealtimeAgent(
        name="triage",
        instructions="Route requests.",
        handoffs=[realtime_handoff(specialist)],
        hooks=hooks_a,
    )
    model = ScriptedRealtimeModel(
        steps=[
            RealtimeStep(
                expect=RealtimeModelSendUserInput,
                emit=[
                    RealtimeModelTurnStartedEvent(response_id="resp_ho"),
                    RealtimeModelToolCallEvent(
                        name="transfer_to_specialist",
                        call_id="call_ho_err",
                        arguments="{}",
                    ),
                ],
            ),
            RealtimeStep(expect=RealtimeModelSendSessionUpdate),
            RealtimeStep(
                expect=RealtimeModelSendToolOutput,
                emit=[
                    RealtimeModelTurnEndedEvent(response_id="resp_ho"),
                    RealtimeModelEndOfStreamEvent(),
                ],
            ),
        ]
    )

    runner = RealtimeRunner(starting_agent=triage, model=model)
    captured_error: BaseException | None = None
    current_agent_after: RealtimeAgent[Any] | None = None
    pending_outputs_after: dict[str, Any] | None = None
    try:
        async with await runner.run() as session:
            try:
                await session.send_message("transfer me")
                async for _event in session:
                    pass
                for _ in range(10):
                    if session._stored_exception is not None:
                        break
                    await asyncio.sleep(0)
                captured_error = session._stored_exception
            finally:
                current_agent_after = session._current_agent
                pending_outputs_after = dict(session._pending_tool_outputs)
    except RuntimeError as exc:
        captured_error = exc

    model.assert_complete()
    assert isinstance(captured_error, RuntimeError)
    assert str(captured_error) == "handoff boom"
    assert current_agent_after is specialist
    assert any(isinstance(sent, RealtimeModelSendSessionUpdate) for sent in model.sent_events)
    assert any(isinstance(sent, RealtimeModelSendToolOutput) for sent in model.sent_events)
    assert pending_outputs_after is not None
    assert pending_outputs_after == {}
    assert hooks_a.calls == [
        ("on_start", "triage"),
        ("on_handoff", ("triage", "specialist")),
        ("on_end", ("triage", None)),
    ]


@pytest.mark.asyncio
async def test_async_tool_hooks_complete_across_audio_interruption() -> None:
    tool_started = asyncio.Event()
    release_tool = asyncio.Event()

    @function_tool
    async def slow_lookup(key: str) -> str:
        tool_started.set()
        await release_tool.wait()
        return f"found:{key}"

    hooks = RecordingRealtimeHooks()
    agent = RealtimeAgent(name="triage", instructions="Lookup.", tools=[slow_lookup], hooks=hooks)
    model = _single_tool_model(
        "slow_lookup",
        "call_async",
        '{"key":"weather"}',
        response_id="resp_barge",
        extra_first_step_events=[
            RealtimeModelAudioInterruptedEvent(item_id="item_1", content_index=0)
        ],
    )

    runner = RealtimeRunner(starting_agent=agent, model=model)
    seen: set[str] = set()
    async with await runner.run() as session:
        await session.send_message("check weather")
        async for event in session:
            seen.add(event.type)
            if event.type == "audio_interrupted":
                await asyncio.wait_for(tool_started.wait(), timeout=2.0)
                release_tool.set()
            if {"audio_interrupted", "tool_end", "agent_end"} <= seen:
                break

    model.assert_complete()
    assert hooks.calls == [
        ("on_start", "triage"),
        ("on_tool_start", ("triage", "slow_lookup", "call_async", '{"key":"weather"}')),
        ("on_tool_end", ("triage", "slow_lookup", "call_async", "found:weather")),
        ("on_end", ("triage", None)),
    ]


@pytest.mark.asyncio
async def test_on_tool_start_exception_skips_tool_and_surfaces_error() -> None:
    tool_runs = 0

    @function_tool
    def ping(label: str) -> str:
        nonlocal tool_runs
        tool_runs += 1
        return f"pong:{label}"

    class FailingToolStartHooks(RecordingRealtimeHooks):
        async def on_tool_start(
            self, context: RunContextWrapper[Any], agent: RealtimeAgent[Any], tool: Tool
        ) -> None:
            await super().on_tool_start(context, agent, tool)
            raise RuntimeError("start boom")

    hooks = FailingToolStartHooks()
    agent = RealtimeAgent(name="triage", instructions="Helpful.", tools=[ping], hooks=hooks)
    model = ScriptedRealtimeModel(
        steps=[
            RealtimeStep(
                expect=RealtimeModelSendUserInput,
                emit=[
                    RealtimeModelTurnStartedEvent(response_id="resp_start_err"),
                    RealtimeModelToolCallEvent(
                        name="ping",
                        call_id="call_start_err",
                        arguments='{"label":"ok"}',
                    ),
                    RealtimeModelTurnEndedEvent(response_id="resp_start_err"),
                    RealtimeModelEndOfStreamEvent(),
                ],
            ),
        ]
    )

    runner = RealtimeRunner(starting_agent=agent, model=model)
    captured_error: BaseException | None = None
    try:
        async with await runner.run() as session:
            await session.send_message("run ping")
            async for _event in session:
                pass
            for _ in range(10):
                if session._stored_exception is not None:
                    break
                await asyncio.sleep(0)
            captured_error = session._stored_exception
    except RuntimeError as exc:
        captured_error = exc

    model.assert_complete()
    assert isinstance(captured_error, RuntimeError)
    assert str(captured_error) == "start boom"
    assert tool_runs == 0
    assert not any(isinstance(sent, RealtimeModelSendToolOutput) for sent in model.sent_events)
    assert ("on_start", "triage") in hooks.calls
    assert ("on_tool_start", ("triage", "ping", "call_start_err", '{"label":"ok"}')) in hooks.calls
    assert ("on_end", ("triage", None)) in hooks.calls
    assert all(name != "on_tool_end" for name, _ in hooks.calls)


@pytest.mark.asyncio
async def test_on_end_exception_still_emits_agent_end_event() -> None:
    class FailingEndHooks(RecordingRealtimeHooks):
        async def on_end(
            self, context: AgentHookContext[Any], agent: RealtimeAgent[Any], output: Any
        ) -> None:
            await super().on_end(context, agent, output)
            raise RuntimeError("end boom")

    hooks = FailingEndHooks()
    agent = RealtimeAgent(name="triage", instructions="Helpful.", hooks=hooks)
    model = ScriptedRealtimeModel(
        steps=[
            RealtimeStep(
                expect=RealtimeModelSendUserInput,
                emit=[
                    RealtimeModelTurnStartedEvent(response_id="resp_end_err"),
                    RealtimeModelTurnEndedEvent(response_id="resp_end_err"),
                ],
            ),
        ]
    )

    runner = RealtimeRunner(starting_agent=agent, model=model)
    seen: list[str] = []
    with pytest.raises(RuntimeError, match="end boom"):
        async with await runner.run() as session:
            try:
                await session.send_message("hi")
            finally:
                while not session._event_queue.empty():
                    event = session._event_queue.get_nowait()
                    event_type = getattr(event, "type", None)
                    if isinstance(event_type, str) and event_type != "raw_model_event":
                        seen.append(event_type)

    model.assert_complete()
    assert "agent_end" in seen
    assert hooks.calls == [
        ("on_start", "triage"),
        ("on_end", ("triage", None)),
    ]
