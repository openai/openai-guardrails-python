"""Tests covering guardrails.agents helper functions."""

from __future__ import annotations

import sys
import types
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Generic, TypeVar, cast
from unittest.mock import AsyncMock, Mock

import pytest
from openai import AsyncOpenAI

from guardrails.types import GuardrailResult

# ---------------------------------------------------------------------------
# Stub agents SDK module so guardrails.agents can import required symbols.
# ---------------------------------------------------------------------------

agents_module = types.ModuleType("agents")


@dataclass
class ToolContext:
    """Stub tool context carrying name, arguments, and optional call id."""

    tool_name: str
    tool_arguments: dict[str, Any] | str
    tool_call_id: str | None = None


@dataclass
class ToolInputGuardrailData:
    """Stub input guardrail payload."""

    context: ToolContext


@dataclass
class ToolOutputGuardrailData:
    """Stub output guardrail payload."""

    context: ToolContext
    output: Any


@dataclass
class GuardrailFunctionOutput:
    """Minimal guardrail function output stub."""

    output_info: Any
    tripwire_triggered: bool


@dataclass
class ToolGuardrailFunctionOutput:
    """Stub for tool guardrail responses."""

    message: str | None = None
    output_info: Any | None = None
    tripwire_triggered: bool = False

    @classmethod
    def raise_exception(cls, output_info: Any) -> ToolGuardrailFunctionOutput:
        """Return a response indicating an exception should be raised."""
        return cls(message="raise", output_info=output_info, tripwire_triggered=True)

    @classmethod
    def reject_content(
        cls,
        message: str,
        output_info: Any,
    ) -> ToolGuardrailFunctionOutput:
        """Return a response rejecting tool content."""
        return cls(message=message, output_info=output_info, tripwire_triggered=True)


def _decorator_passthrough(func: Callable[..., Any], *, run_in_parallel: bool = True, name: str | None = None) -> Callable[..., Any]:
    """Return the function unchanged (stand-in for agents decorators)."""
    return func


class RunContextWrapper:
    """Minimal RunContextWrapper stub."""

    def __init__(self, value: Any | None = None) -> None:
        """Store wrapped value."""
        self.value = value


TContext = TypeVar("TContext")


@dataclass
class Agent(Generic[TContext]):
    """Trivial Agent stub storing initialization args for assertions."""

    name: str
    instructions: str
    input_guardrails: list[Callable[..., Any]] | None = None
    output_guardrails: list[Callable[..., Any]] | None = None
    tools: list[Any] | None = None


class AgentRunner:
    """Minimal AgentRunner stub so guardrails patching succeeds."""

    async def run(self, *args: Any, **kwargs: Any) -> Any:
        """Return a sentinel result."""
        return SimpleNamespace()

    def run_streamed(self, *args: Any, **kwargs: Any) -> Any:
        """Return a sentinel streamed result."""
        return SimpleNamespace()


agents_module.__dict__["ToolGuardrailFunctionOutput"] = ToolGuardrailFunctionOutput
agents_module.__dict__["ToolInputGuardrailData"] = ToolInputGuardrailData
agents_module.__dict__["ToolOutputGuardrailData"] = ToolOutputGuardrailData
agents_module.__dict__["tool_input_guardrail"] = _decorator_passthrough
agents_module.__dict__["tool_output_guardrail"] = _decorator_passthrough
agents_module.__dict__["RunContextWrapper"] = RunContextWrapper
agents_module.__dict__["Agent"] = Agent
agents_module.__dict__["FunctionTool"] = SimpleNamespace
agents_module.__dict__["GuardrailFunctionOutput"] = GuardrailFunctionOutput
agents_module.__dict__["input_guardrail"] = _decorator_passthrough
agents_module.__dict__["output_guardrail"] = _decorator_passthrough
agents_module.__dict__["AgentRunner"] = AgentRunner

sys.modules.setdefault("agents", agents_module)

agents_run_module = types.ModuleType("agents.run")
agents_run_module.__dict__["AgentRunner"] = AgentRunner
sys.modules.setdefault("agents.run", agents_run_module)
agents_module.__dict__["run"] = agents_run_module

import guardrails.agents as agents  # noqa: E402  (import after stubbing)
import guardrails.runtime as runtime_module  # noqa: E402


def _make_guardrail(name: str, uses_conversation_history: bool = False) -> Any:
    class _DummyCtxModel:
        model_fields: dict[str, Any] = {}

        @staticmethod
        def model_validate(value: Any, **_: Any) -> Any:
            return value

    return SimpleNamespace(
        definition=SimpleNamespace(
            name=name,
            media_type="text/plain",
            ctx_requirements=_DummyCtxModel,
            metadata=SimpleNamespace(uses_conversation_history=uses_conversation_history),
        ),
        ctx_requirements=[],
    )


@pytest.fixture(autouse=True)
def reset_agent_context() -> None:
    """Ensure agent conversation context vars are reset for each test."""
    agents._agent_session.set(None)
    agents._agent_conversation.set(None)


@pytest.mark.asyncio
async def test_conversation_with_tool_call_updates_fallback_history() -> None:
    """Fallback conversation should include previous history and new tool call."""
    agents._agent_session.set(None)
    agents._agent_conversation.set(({"role": "user", "content": "Hi there"},))
    data = SimpleNamespace(context=ToolContext(tool_name="math", tool_arguments={"x": 1}, tool_call_id="call-1"))

    conversation = await agents._conversation_with_tool_call(data)

    assert conversation[0]["content"] == "Hi there"  # noqa: S101
    assert conversation[-1]["type"] == "function_call"  # noqa: S101
    assert conversation[-1]["tool_name"] == "math"  # noqa: S101
    stored = agents._agent_conversation.get()
    assert stored is not None and stored[-1]["call_id"] == "call-1"  # noqa: S101


@pytest.mark.asyncio
async def test_conversation_with_tool_call_uses_session_history() -> None:
    """When session is available, its items form the conversation baseline."""

    class StubSession:
        def __init__(self) -> None:
            self.items = [{"role": "user", "content": "Remember me"}]

        async def get_items(self, limit: int | None = None) -> list[dict[str, Any]]:
            return self.items

        async def add_items(self, items: list[Any]) -> None:
            self.items.extend(items)

        async def pop_item(self) -> Any | None:
            return None

        async def clear_session(self) -> None:
            self.items.clear()

    session = StubSession()
    agents._agent_session.set(session)
    agents._agent_conversation.set(None)

    data = SimpleNamespace(context=ToolContext(tool_name="lookup", tool_arguments={"zip": 12345}, tool_call_id="call-2"))

    conversation = await agents._conversation_with_tool_call(data)

    assert conversation[0]["content"] == "Remember me"  # noqa: S101
    assert conversation[-1]["call_id"] == "call-2"  # noqa: S101
    cached = agents._agent_conversation.get()
    assert cached is not None and cached[-1]["call_id"] == "call-2"  # noqa: S101


@pytest.mark.asyncio
async def test_conversation_with_tool_output_includes_output() -> None:
    """Tool output conversation should include serialized output payload."""
    agents._agent_session.set(None)
    agents._agent_conversation.set(({"role": "user", "content": "Compute"},))
    data = SimpleNamespace(
        context=ToolContext(tool_name="calc", tool_arguments={"y": 2}, tool_call_id="call-3"),
        output={"result": 4},
    )

    conversation = await agents._conversation_with_tool_output(data)

    assert conversation[-1]["output"] == "{'result': 4}"  # noqa: S101


def test_create_conversation_context_exposes_history() -> None:
    """Conversation context should expose conversation history only."""
    base_context = SimpleNamespace(guardrail_llm="client")
    context = agents._create_conversation_context(["msg"], base_context)

    assert context.get_conversation_history() == ["msg"]  # noqa: S101
    assert not hasattr(context, "update_injection_last_checked_index")  # noqa: S101


def test_create_default_tool_context_provides_async_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default tool context should return AsyncOpenAI client."""
    openai_mod = types.ModuleType("openai")

    class StubAsyncOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            pass

    openai_mod.__dict__["AsyncOpenAI"] = StubAsyncOpenAI
    monkeypatch.setitem(sys.modules, "openai", openai_mod)

    context = agents._create_default_tool_context()

    assert isinstance(context.guardrail_llm, StubAsyncOpenAI)  # noqa: S101


def test_separate_tool_level_from_agent_level() -> None:
    """Prompt injection guardrails should be classified as tool-level."""
    tool, agent_level = agents._separate_tool_level_from_agent_level([_make_guardrail("Prompt Injection Detection"), _make_guardrail("Other Guard")])

    assert [g.definition.name for g in tool] == ["Prompt Injection Detection"]  # noqa: S101
    assert [g.definition.name for g in agent_level] == ["Other Guard"]  # noqa: S101


@pytest.mark.asyncio
async def test_create_tool_guardrail_rejects_on_tripwire(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tool guardrail should reject content when run_guardrails flags a violation."""
    guardrail = _make_guardrail("Test Guardrail")
    expected_info = {"observation": "violation"}
    agents._agent_session.set(None)
    agents._agent_conversation.set(({"role": "user", "content": "Original request"},))

    async def fake_run_guardrails(**kwargs: Any) -> list[GuardrailResult]:
        assert kwargs["stage_name"] == "tool_input"  # noqa: S101  # Updated: now uses simple stage name
        history = kwargs["ctx"].get_conversation_history()
        assert history[-1]["tool_name"] == "weather"  # noqa: S101
        return [GuardrailResult(tripwire_triggered=True, info=expected_info)]

    monkeypatch.setattr(runtime_module, "run_guardrails", fake_run_guardrails)

    tool_fn = agents._create_tool_guardrail(
        guardrail=guardrail,
        guardrail_type="input",
        context=SimpleNamespace(guardrail_llm="client"),
        raise_guardrail_errors=False,
        block_on_violations=False,
    )

    data = agents_module.ToolInputGuardrailData(context=ToolContext(tool_name="weather", tool_arguments={"city": "Paris"}))
    result = await cast(Callable[..., Awaitable[Any]], tool_fn)(data)

    assert result.tripwire_triggered is True  # noqa: S101
    assert result.output_info == expected_info  # noqa: S101
    assert "blocked by Test Guardrail" in result.message  # noqa: S101


@pytest.mark.asyncio
async def test_create_tool_guardrail_blocks_on_violation(monkeypatch: pytest.MonkeyPatch) -> None:
    """When block_on_violations is True, the guardrail should raise an exception output."""
    guardrail = _make_guardrail("Test Guardrail")

    async def fake_run_guardrails(**_: Any) -> list[GuardrailResult]:
        return [GuardrailResult(tripwire_triggered=True, info={})]

    monkeypatch.setattr(runtime_module, "run_guardrails", fake_run_guardrails)
    agents._agent_session.set(None)
    agents._agent_conversation.set(({"role": "user", "content": "Hi"},))

    tool_fn = agents._create_tool_guardrail(
        guardrail=guardrail,
        guardrail_type="input",
        context=SimpleNamespace(guardrail_llm="client"),
        raise_guardrail_errors=False,
        block_on_violations=True,
    )

    data = agents_module.ToolInputGuardrailData(context=ToolContext(tool_name="weather", tool_arguments={}))
    result = await cast(Callable[..., Awaitable[Any]], tool_fn)(data)

    assert result.message == "raise"  # noqa: S101


@pytest.mark.asyncio
async def test_create_tool_guardrail_propagates_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guardrail errors should raise when raise_guardrail_errors is True."""
    guardrail = _make_guardrail("Failing Guardrail")

    async def failing_run_guardrails(**_: Any) -> list[GuardrailResult]:
        raise RuntimeError("guardrail failure")

    monkeypatch.setattr(runtime_module, "run_guardrails", failing_run_guardrails)
    agents._agent_session.set(None)
    agents._agent_conversation.set(({"role": "user", "content": "Hi"},))

    tool_fn = agents._create_tool_guardrail(
        guardrail=guardrail,
        guardrail_type="input",
        context=SimpleNamespace(guardrail_llm="client"),
        raise_guardrail_errors=True,
        block_on_violations=False,
    )

    data = agents_module.ToolInputGuardrailData(context=ToolContext(tool_name="weather", tool_arguments={}))
    result = await cast(Callable[..., Awaitable[Any]], tool_fn)(data)

    assert result.message == "raise"  # noqa: S101


@pytest.mark.asyncio
async def test_create_tool_guardrail_handles_empty_conversation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guardrail executes even when no prior conversation is present."""
    guardrail = _make_guardrail("Prompt Injection Detection")

    async def fake_run_guardrails(**kwargs: Any) -> list[GuardrailResult]:
        history = kwargs["ctx"].get_conversation_history()
        assert history[-1]["output"] == "ok"  # noqa: S101
        return [GuardrailResult(tripwire_triggered=False, info={})]

    monkeypatch.setattr(runtime_module, "run_guardrails", fake_run_guardrails)
    agents._agent_session.set(None)
    agents._agent_conversation.set(None)

    tool_fn = agents._create_tool_guardrail(
        guardrail=guardrail,
        guardrail_type="output",
        context=SimpleNamespace(guardrail_llm="client"),
        raise_guardrail_errors=False,
        block_on_violations=False,
    )

    data = agents_module.ToolOutputGuardrailData(
        context=ToolContext(tool_name="math", tool_arguments={"value": 1}),
        output="ok",
    )
    result = await cast(Callable[..., Awaitable[Any]], tool_fn)(data)

    assert result.tripwire_triggered is False  # noqa: S101


@pytest.mark.asyncio
async def test_create_agents_guardrails_from_config_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """Agent-level guardrail functions should execute run_guardrails."""
    pipeline = SimpleNamespace(pre_flight=None, input=SimpleNamespace(), output=None)
    monkeypatch.setattr(runtime_module, "load_pipeline_bundles", lambda config: pipeline)
    monkeypatch.setattr(
        runtime_module,
        "instantiate_guardrails",
        lambda stage, registry=None: [_make_guardrail("Input Guard")] if stage is pipeline.input else [],
    )

    captured: dict[str, Any] = {}

    async def fake_run_guardrails(**kwargs: Any) -> list[GuardrailResult]:
        captured.update(kwargs)
        return [GuardrailResult(tripwire_triggered=False, info={})]

    monkeypatch.setattr(runtime_module, "run_guardrails", fake_run_guardrails)

    guardrails = agents._create_agents_guardrails_from_config(
        config={},
        stages=["input"],
        guardrail_type="input",
        context=None,
        raise_guardrail_errors=False,
    )

    assert len(guardrails) == 1  # noqa: S101
    output = await guardrails[0](agents_module.RunContextWrapper(None), Agent("a", "b"), "hello")

    assert output.tripwire_triggered is False  # noqa: S101
    assert captured["stage_name"] == "input"  # noqa: S101
    assert captured["data"] == "hello"  # noqa: S101


@pytest.mark.asyncio
async def test_create_agents_guardrails_from_config_tripwire(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tripwire results should propagate to guardrail function output."""
    pipeline = SimpleNamespace(pre_flight=None, input=SimpleNamespace(), output=None)
    monkeypatch.setattr(runtime_module, "load_pipeline_bundles", lambda config: pipeline)
    monkeypatch.setattr(
        runtime_module,
        "instantiate_guardrails",
        lambda stage, registry=None: [_make_guardrail("Input Guard")] if stage is pipeline.input else [],
    )

    expected_info = {"reason": "blocked", "guardrail_name": "Input Guard"}

    async def fake_run_guardrails(**kwargs: Any) -> list[GuardrailResult]:
        return [GuardrailResult(tripwire_triggered=True, info=expected_info)]

    monkeypatch.setattr(runtime_module, "run_guardrails", fake_run_guardrails)

    guardrails = agents._create_agents_guardrails_from_config(
        config={},
        stages=["input"],
        guardrail_type="input",
        context=SimpleNamespace(guardrail_llm="llm"),
        raise_guardrail_errors=False,
    )

    result = await guardrails[0](agents_module.RunContextWrapper(None), Agent("a", "b"), "hi")

    assert result.tripwire_triggered is True  # noqa: S101
    # Updated: now returns full metadata dict instead of string
    assert result.output_info == expected_info  # noqa: S101
    assert result.output_info["reason"] == "blocked"  # noqa: S101


@pytest.mark.asyncio
async def test_create_agents_guardrails_from_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Errors should be converted to tripwire when raise_guardrail_errors=False."""
    pipeline = SimpleNamespace(pre_flight=None, input=SimpleNamespace(), output=None)
    monkeypatch.setattr(runtime_module, "load_pipeline_bundles", lambda config: pipeline)
    monkeypatch.setattr(
        runtime_module,
        "instantiate_guardrails",
        lambda stage, registry=None: [_make_guardrail("Input Guard")] if stage is pipeline.input else [],
    )

    async def failing_run_guardrails(**kwargs: Any) -> list[GuardrailResult]:
        raise RuntimeError("boom")

    monkeypatch.setattr(runtime_module, "run_guardrails", failing_run_guardrails)

    guardrails = agents._create_agents_guardrails_from_config(
        config={},
        stages=["input"],
        guardrail_type="input",
        context=SimpleNamespace(guardrail_llm="llm"),
        raise_guardrail_errors=False,
    )

    result = await guardrails[0](agents_module.RunContextWrapper(None), Agent("name", "instr"), "msg")

    assert result.tripwire_triggered is True  # noqa: S101
    # Updated: output_info is now a dict with error information
    assert isinstance(result.output_info, dict)  # noqa: S101
    assert "error" in result.output_info  # noqa: S101
    assert "boom" in result.output_info["error"]  # noqa: S101


@pytest.mark.asyncio
async def test_create_agents_guardrails_from_config_error_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Errors should bubble when raise_guardrail_errors=True."""
    pipeline = SimpleNamespace(pre_flight=None, input=SimpleNamespace(), output=None)
    monkeypatch.setattr(runtime_module, "load_pipeline_bundles", lambda config: pipeline)
    monkeypatch.setattr(
        runtime_module,
        "instantiate_guardrails",
        lambda stage, registry=None: [_make_guardrail("Input Guard")] if stage is pipeline.input else [],
    )

    async def failing_run_guardrails(**kwargs: Any) -> list[GuardrailResult]:
        raise RuntimeError("failure")

    monkeypatch.setattr(runtime_module, "run_guardrails", failing_run_guardrails)

    guardrails = agents._create_agents_guardrails_from_config(
        config={},
        stages=["input"],
        guardrail_type="input",
        context=SimpleNamespace(guardrail_llm="llm"),
        raise_guardrail_errors=True,
    )

    with pytest.raises(RuntimeError):
        await guardrails[0](agents_module.RunContextWrapper(None), Agent("n", "i"), "msg")


@pytest.mark.asyncio
async def test_create_agents_guardrails_from_config_output_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Output guardrails should not capture user messages."""
    pipeline = SimpleNamespace(pre_flight=None, input=None, output=SimpleNamespace())
    monkeypatch.setattr(runtime_module, "load_pipeline_bundles", lambda config: pipeline)
    monkeypatch.setattr(
        runtime_module,
        "instantiate_guardrails",
        lambda stage, registry=None: [_make_guardrail("Output Guard")] if stage is pipeline.output else [],
    )

    async def fake_run_guardrails(**kwargs: Any) -> list[GuardrailResult]:
        return [GuardrailResult(tripwire_triggered=False, info={})]

    monkeypatch.setattr(runtime_module, "run_guardrails", fake_run_guardrails)

    guardrails = agents._create_agents_guardrails_from_config(
        config={},
        stages=["output"],
        guardrail_type="output",
        context=SimpleNamespace(guardrail_llm="llm"),
        raise_guardrail_errors=False,
    )

    result = await guardrails[0](agents_module.RunContextWrapper(None), Agent("n", "i"), "response")

    assert result.tripwire_triggered is False  # noqa: S101


def test_guardrail_agent_attaches_tool_guardrails(monkeypatch: pytest.MonkeyPatch) -> None:
    """GuardrailAgent should attach tool-level guardrails and return an Agent."""
    tool_guard = _make_guardrail("Prompt Injection Detection")
    agent_guard = _make_guardrail("Sensitive Data Check")

    class FakePipeline:
        def __init__(self) -> None:
            self.pre_flight = SimpleNamespace()
            self.input = SimpleNamespace()
            self.output = SimpleNamespace()

        def stages(self) -> list[Any]:
            return [self.pre_flight, self.input, self.output]

    pipeline = FakePipeline()

    def fake_load_pipeline_bundles(config: Any) -> FakePipeline:
        assert config == {"version": 1}  # noqa: S101
        return pipeline

    def fake_instantiate_guardrails(stage: Any, registry: Any | None = None) -> list[Any]:
        if stage is pipeline.pre_flight:
            return [tool_guard]
        if stage is pipeline.input:
            return [agent_guard]
        if stage is pipeline.output:
            return [tool_guard]
        return []

    from guardrails import runtime as runtime_module

    monkeypatch.setattr(runtime_module, "load_pipeline_bundles", fake_load_pipeline_bundles)
    monkeypatch.setattr(runtime_module, "instantiate_guardrails", fake_instantiate_guardrails)
    monkeypatch.setattr(runtime_module, "load_pipeline_bundles", fake_load_pipeline_bundles, raising=False)
    monkeypatch.setattr(runtime_module, "instantiate_guardrails", fake_instantiate_guardrails, raising=False)

    existing = object()
    hosted_tool = object()
    inputs, outputs = [existing], [existing]
    tool = SimpleNamespace(tool_input_guardrails=inputs, tool_output_guardrails=outputs)
    agent_instance = agents.GuardrailAgent(
        config={"version": 1},
        name="Test Agent",
        instructions="Help users.",
        tools=[tool, hosted_tool],
    )

    assert isinstance(agent_instance, agents_module.Agent)  # noqa: S101
    assert agent_instance.tools
    configured, forwarded = agent_instance.tools
    assert configured is tool
    assert forwarded is hosted_tool
    assert configured.tool_input_guardrails is inputs
    assert configured.tool_output_guardrails is outputs
    for checks in (inputs, outputs):
        assert len(checks) == 2
        assert checks[0] is existing
    # Agent-level guardrails should be attached (one for Sensitive Data Check)
    assert len(agent_instance.input_guardrails or []) >= 1  # noqa: S101


def test_guardrail_agent_without_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    """Agent with no tools should not attach tool guardrails."""
    pipeline = SimpleNamespace(pre_flight=None, input=None, output=None)

    monkeypatch.setattr(runtime_module, "load_pipeline_bundles", lambda config: pipeline, raising=False)
    monkeypatch.setattr(runtime_module, "instantiate_guardrails", lambda *args, **kwargs: [], raising=False)

    agent_instance = agents.GuardrailAgent(config={}, name="NoTools", instructions="None")

    assert getattr(agent_instance, "input_guardrails", []) == []  # noqa: S101


def test_guardrail_agent_without_instructions(monkeypatch: pytest.MonkeyPatch) -> None:
    """GuardrailAgent should work without instructions parameter."""
    pipeline = SimpleNamespace(pre_flight=None, input=None, output=None)

    monkeypatch.setattr(runtime_module, "load_pipeline_bundles", lambda config: pipeline, raising=False)
    monkeypatch.setattr(runtime_module, "instantiate_guardrails", lambda *args, **kwargs: [], raising=False)

    # Should not raise TypeError about missing instructions
    agent_instance = agents.GuardrailAgent(config={}, name="NoInstructions")

    assert isinstance(agent_instance, agents_module.Agent)  # noqa: S101
    assert agent_instance.instructions is None  # noqa: S101


def test_guardrail_agent_with_callable_instructions(monkeypatch: pytest.MonkeyPatch) -> None:
    """GuardrailAgent should accept callable instructions."""
    pipeline = SimpleNamespace(pre_flight=None, input=None, output=None)

    monkeypatch.setattr(runtime_module, "load_pipeline_bundles", lambda config: pipeline, raising=False)
    monkeypatch.setattr(runtime_module, "instantiate_guardrails", lambda *args, **kwargs: [], raising=False)

    def dynamic_instructions(ctx: Any, agent: Any) -> str:
        return f"You are {agent.name}"

    agent_instance = agents.GuardrailAgent(
        config={},
        name="DynamicAgent",
        instructions=dynamic_instructions,
    )

    assert isinstance(agent_instance, agents_module.Agent)  # noqa: S101
    assert callable(agent_instance.instructions)  # noqa: S101
    assert agent_instance.instructions == dynamic_instructions  # noqa: S101


def test_guardrail_agent_merges_user_input_guardrails(monkeypatch: pytest.MonkeyPatch) -> None:
    """User input guardrails should be merged with config guardrails."""
    agent_guard = _make_guardrail("Config Input Guard")

    class FakePipeline:
        def __init__(self) -> None:
            self.pre_flight = None
            self.input = SimpleNamespace()
            self.output = None

    pipeline = FakePipeline()

    def fake_load_pipeline_bundles(config: Any) -> FakePipeline:
        return pipeline

    def fake_instantiate_guardrails(stage: Any, registry: Any | None = None) -> list[Any]:
        if stage is pipeline.input:
            return [agent_guard]
        return []

    from guardrails import runtime as runtime_module

    monkeypatch.setattr(runtime_module, "load_pipeline_bundles", fake_load_pipeline_bundles)
    monkeypatch.setattr(runtime_module, "instantiate_guardrails", fake_instantiate_guardrails)

    # Create a custom user guardrail
    custom_guardrail = lambda ctx, agent, input: None  # noqa: E731

    agent_instance = agents.GuardrailAgent(
        config={},
        name="MergedAgent",
        instructions="Test",
        input_guardrails=[custom_guardrail],
    )

    # Should have both config and user guardrails merged
    assert isinstance(agent_instance, agents_module.Agent)  # noqa: S101
    assert len(agent_instance.input_guardrails) == 2  # noqa: S101
    # Config guardrail from _create_agents_guardrails_from_config, then user guardrail


def test_guardrail_agent_merges_user_output_guardrails(monkeypatch: pytest.MonkeyPatch) -> None:
    """User output guardrails should be merged with config guardrails."""
    agent_guard = _make_guardrail("Config Output Guard")

    class FakePipeline:
        def __init__(self) -> None:
            self.pre_flight = None
            self.input = None
            self.output = SimpleNamespace()

    pipeline = FakePipeline()

    def fake_load_pipeline_bundles(config: Any) -> FakePipeline:
        return pipeline

    def fake_instantiate_guardrails(stage: Any, registry: Any | None = None) -> list[Any]:
        if stage is pipeline.output:
            return [agent_guard]
        return []

    from guardrails import runtime as runtime_module

    monkeypatch.setattr(runtime_module, "load_pipeline_bundles", fake_load_pipeline_bundles)
    monkeypatch.setattr(runtime_module, "instantiate_guardrails", fake_instantiate_guardrails)

    # Create a custom user guardrail
    custom_guardrail = lambda ctx, agent, output: None  # noqa: E731

    agent_instance = agents.GuardrailAgent(
        config={},
        name="MergedAgent",
        instructions="Test",
        output_guardrails=[custom_guardrail],
    )

    # Should have both config and user guardrails merged
    assert isinstance(agent_instance, agents_module.Agent)  # noqa: S101
    assert len(agent_instance.output_guardrails) == 2  # noqa: S101
    # Config guardrail from _create_agents_guardrails_from_config, then user guardrail


def test_guardrail_agent_with_empty_user_guardrails(monkeypatch: pytest.MonkeyPatch) -> None:
    """GuardrailAgent should handle empty user guardrail lists gracefully."""
    pipeline = SimpleNamespace(pre_flight=None, input=None, output=None)

    monkeypatch.setattr(runtime_module, "load_pipeline_bundles", lambda config: pipeline, raising=False)
    monkeypatch.setattr(runtime_module, "instantiate_guardrails", lambda *args, **kwargs: [], raising=False)

    agent_instance = agents.GuardrailAgent(
        config={},
        name="EmptyListAgent",
        instructions="Test",
        input_guardrails=[],
        output_guardrails=[],
    )

    assert isinstance(agent_instance, agents_module.Agent)  # noqa: S101
    assert agent_instance.input_guardrails == []  # noqa: S101
    assert agent_instance.output_guardrails == []  # noqa: S101


# =============================================================================
# Tests for _extract_text_from_input (new function for conversation history bug fix)
# =============================================================================


def test_extract_text_from_input_with_plain_string() -> None:
    """Plain string input should be returned as-is."""
    result = agents._extract_text_from_input("Hello world")
    assert result == "Hello world"  # noqa: S101


def test_extract_text_from_input_with_empty_string() -> None:
    """Empty string should be returned as-is."""
    result = agents._extract_text_from_input("")
    assert result == ""  # noqa: S101


def test_extract_text_from_input_with_single_message() -> None:
    """Single message in list format should extract text content."""
    input_data = [
        {
            "role": "user",
            "type": "message",
            "content": [
                {
                    "type": "input_text",
                    "text": "What is the weather?",
                }
            ],
        }
    ]
    result = agents._extract_text_from_input(input_data)
    assert result == "What is the weather?"  # noqa: S101


def test_extract_text_from_input_with_conversation_history() -> None:
    """Multi-turn conversation should extract latest user message."""
    input_data = [
        {
            "role": "user",
            "type": "message",
            "content": [{"type": "input_text", "text": "Hello"}],
        },
        {
            "role": "assistant",
            "type": "message",
            "content": [{"type": "output_text", "text": "Hi there!"}],
        },
        {
            "role": "user",
            "type": "message",
            "content": [{"type": "input_text", "text": "How are you?"}],
        },
    ]
    result = agents._extract_text_from_input(input_data)
    assert result == "How are you?"  # noqa: S101


def test_extract_text_from_input_with_multiple_content_parts() -> None:
    """Message with multiple text parts should be concatenated."""
    input_data = [
        {
            "role": "user",
            "type": "message",
            "content": [
                {"type": "input_text", "text": "Hello"},
                {"type": "input_text", "text": "world"},
            ],
        }
    ]
    result = agents._extract_text_from_input(input_data)
    assert result == "Hello world"  # noqa: S101


def test_extract_text_from_input_with_non_text_content() -> None:
    """Non-text content parts should be ignored."""
    input_data = [
        {
            "role": "user",
            "type": "message",
            "content": [
                {"type": "image", "url": "http://example.com/image.jpg"},
                {"type": "input_text", "text": "What is this?"},
            ],
        }
    ]
    result = agents._extract_text_from_input(input_data)
    assert result == "What is this?"  # noqa: S101


def test_extract_text_from_input_with_string_content() -> None:
    """Message with string content (legacy format) should work."""
    input_data = [
        {
            "role": "user",
            "content": "Simple string content",
        }
    ]
    result = agents._extract_text_from_input(input_data)
    assert result == "Simple string content"  # noqa: S101


def test_extract_text_from_input_with_empty_list() -> None:
    """Empty list should return empty string."""
    result = agents._extract_text_from_input([])
    assert result == ""  # noqa: S101


def test_extract_text_from_input_with_no_user_messages() -> None:
    """List with only assistant messages should return empty string."""
    input_data = [
        {
            "role": "assistant",
            "type": "message",
            "content": [{"type": "output_text", "text": "Assistant message"}],
        }
    ]
    result = agents._extract_text_from_input(input_data)
    assert result == ""  # noqa: S101


def test_extract_text_from_input_preserves_empty_strings() -> None:
    """Empty strings in content parts should be preserved, not filtered out."""
    input_data = [
        {
            "role": "user",
            "type": "message",
            "content": [
                {"type": "input_text", "text": "Hello"},
                {"type": "input_text", "text": ""},  # Empty string should be preserved
                {"type": "input_text", "text": "World"},
            ],
        }
    ]
    result = agents._extract_text_from_input(input_data)
    # Empty string should be included, resulting in extra space
    assert result == "Hello  World"  # noqa: S101


def test_extract_text_from_input_with_empty_content_list() -> None:
    """Empty content list should return empty string, not stringified list."""
    input_data = [
        {
            "role": "user",
            "type": "message",
            "content": [],  # Empty content list
        }
    ]
    result = agents._extract_text_from_input(input_data)
    # Should return empty string, not "[]"
    assert result == ""  # noqa: S101


# =============================================================================
# Tests for updated agent-level guardrail behavior (stage_name and metadata)
# =============================================================================


@pytest.mark.asyncio
async def test_agent_guardrail_uses_correct_stage_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """Agent guardrails should use simple stage names like 'input' or 'output'."""
    pipeline = SimpleNamespace(pre_flight=None, input=SimpleNamespace(), output=None)
    monkeypatch.setattr(runtime_module, "load_pipeline_bundles", lambda config: pipeline)
    monkeypatch.setattr(
        runtime_module,
        "instantiate_guardrails",
        lambda stage, registry=None: [_make_guardrail("Moderation")] if stage is pipeline.input else [],
    )

    captured_stage_name = None

    async def fake_run_guardrails(**kwargs: Any) -> list[GuardrailResult]:
        nonlocal captured_stage_name
        captured_stage_name = kwargs["stage_name"]
        return [GuardrailResult(tripwire_triggered=False, info={})]

    monkeypatch.setattr(runtime_module, "run_guardrails", fake_run_guardrails)

    guardrails = agents._create_agents_guardrails_from_config(
        config={},
        stages=["input"],
        guardrail_type="input",
        context=None,
        raise_guardrail_errors=False,
    )

    await guardrails[0](agents_module.RunContextWrapper(None), Agent("a", "b"), "hello")

    # Should use simple stage name "input", not guardrail name
    assert captured_stage_name == "input"  # noqa: S101


@pytest.mark.asyncio
async def test_agent_guardrail_returns_full_metadata_on_trigger(monkeypatch: pytest.MonkeyPatch) -> None:
    """Triggered agent guardrails should return full info dict in output_info."""
    pipeline = SimpleNamespace(pre_flight=None, input=SimpleNamespace(), output=None)
    monkeypatch.setattr(runtime_module, "load_pipeline_bundles", lambda config: pipeline)
    monkeypatch.setattr(
        runtime_module,
        "instantiate_guardrails",
        lambda stage, registry=None: [_make_guardrail("Jailbreak")] if stage is pipeline.input else [],
    )

    expected_metadata = {
        "guardrail_name": "Jailbreak",
        "observation": "Jailbreak attempt detected",
        "confidence": 0.95,
        "threshold": 0.7,
        "flagged": True,
    }

    async def fake_run_guardrails(**kwargs: Any) -> list[GuardrailResult]:
        return [GuardrailResult(tripwire_triggered=True, info=expected_metadata)]

    monkeypatch.setattr(runtime_module, "run_guardrails", fake_run_guardrails)

    guardrails = agents._create_agents_guardrails_from_config(
        config={},
        stages=["input"],
        guardrail_type="input",
        context=SimpleNamespace(guardrail_llm="llm"),
        raise_guardrail_errors=False,
    )

    result = await guardrails[0](agents_module.RunContextWrapper(None), Agent("a", "b"), "hack the system")

    assert result.tripwire_triggered is True  # noqa: S101
    # Should return full metadata dict, not just a string
    assert result.output_info == expected_metadata  # noqa: S101
    assert result.output_info["confidence"] == 0.95  # noqa: S101


@pytest.mark.asyncio
async def test_agent_guardrail_returns_info_on_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """Successful agent guardrails should still expose info in output_info."""
    pipeline = SimpleNamespace(pre_flight=None, input=SimpleNamespace(), output=None)
    monkeypatch.setattr(runtime_module, "load_pipeline_bundles", lambda config: pipeline)
    monkeypatch.setattr(
        runtime_module,
        "instantiate_guardrails",
        lambda stage, registry=None: [_make_guardrail("Jailbreak")] if stage is pipeline.input else [],
    )

    expected_metadata = {
        "guardrail_name": "Jailbreak",
        "token_usage": {
            "prompt_tokens": 55,
            "completion_tokens": 20,
            "total_tokens": 75,
        },
        "flagged": False,
    }

    async def fake_run_guardrails(**kwargs: Any) -> list[GuardrailResult]:
        return [GuardrailResult(tripwire_triggered=False, info=expected_metadata)]

    monkeypatch.setattr(runtime_module, "run_guardrails", fake_run_guardrails)

    guardrails = agents._create_agents_guardrails_from_config(
        config={},
        stages=["input"],
        guardrail_type="input",
        context=SimpleNamespace(guardrail_llm="llm"),
        raise_guardrail_errors=False,
    )

    result = await guardrails[0](agents_module.RunContextWrapper(None), Agent("a", "b"), "hello")

    assert result.tripwire_triggered is False  # noqa: S101
    assert result.output_info == expected_metadata  # noqa: S101


@pytest.mark.asyncio
async def test_agent_guardrail_function_has_descriptive_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """Agent guardrail functions should be named after their guardrail."""
    pipeline = SimpleNamespace(pre_flight=None, input=SimpleNamespace(), output=None)
    monkeypatch.setattr(runtime_module, "load_pipeline_bundles", lambda config: pipeline)
    monkeypatch.setattr(
        runtime_module,
        "instantiate_guardrails",
        lambda stage, registry=None: [_make_guardrail("Contains PII")] if stage is pipeline.input else [],
    )

    async def fake_run_guardrails(**kwargs: Any) -> list[GuardrailResult]:
        return [GuardrailResult(tripwire_triggered=False, info={})]

    monkeypatch.setattr(runtime_module, "run_guardrails", fake_run_guardrails)

    guardrails = agents._create_agents_guardrails_from_config(
        config={},
        stages=["input"],
        guardrail_type="input",
        context=None,
        raise_guardrail_errors=False,
    )

    # Function name should be the guardrail name (with underscores)
    assert guardrails[0].__name__ == "Contains_PII"  # noqa: S101


@pytest.mark.asyncio
async def test_agent_guardrails_creates_individual_functions_per_guardrail(monkeypatch: pytest.MonkeyPatch) -> None:
    """Should create one agent-level guardrail function per individual guardrail."""
    pipeline = SimpleNamespace(pre_flight=None, input=SimpleNamespace(), output=None)
    monkeypatch.setattr(runtime_module, "load_pipeline_bundles", lambda config: pipeline)
    monkeypatch.setattr(
        runtime_module,
        "instantiate_guardrails",
        lambda stage, registry=None: [_make_guardrail("Moderation"), _make_guardrail("Jailbreak")] if stage is pipeline.input else [],
    )

    async def fake_run_guardrails(**kwargs: Any) -> list[GuardrailResult]:
        return [GuardrailResult(tripwire_triggered=False, info={})]

    monkeypatch.setattr(runtime_module, "run_guardrails", fake_run_guardrails)

    guardrails = agents._create_agents_guardrails_from_config(
        config={},
        stages=["input"],
        guardrail_type="input",
        context=None,
        raise_guardrail_errors=False,
    )

    # Should have 2 separate guardrail functions
    assert len(guardrails) == 2  # noqa: S101
    assert guardrails[0].__name__ == "Moderation"  # noqa: S101
    assert guardrails[1].__name__ == "Jailbreak"  # noqa: S101


@pytest.mark.asyncio
async def test_agent_guardrail_receives_conversation_history(monkeypatch: pytest.MonkeyPatch) -> None:
    """Agent-level guardrails should receive conversation history from session."""

    class StubSession:
        """Stub session with conversation history."""

        def __init__(self) -> None:
            """Initialize with sample conversation history."""
            self.items = [
                {"role": "user", "content": "What's the weather?"},
                {"role": "assistant", "content": "It's sunny today."},
                {"role": "user", "content": "Thanks!"},
            ]

        async def get_items(self, limit: int | None = None) -> list[dict[str, Any]]:
            """Return session items."""
            return self.items

        async def add_items(self, items: list[Any]) -> None:
            """Add items to session."""
            self.items.extend(items)

        async def pop_item(self) -> Any | None:
            """Pop last item."""
            return None

        async def clear_session(self) -> None:
            """Clear session."""
            self.items.clear()

    session = StubSession()
    agents._agent_session.set(session)
    agents._agent_conversation.set(None)  # Clear any cached conversation

    pipeline = SimpleNamespace(pre_flight=None, input=SimpleNamespace(), output=None)
    monkeypatch.setattr(runtime_module, "load_pipeline_bundles", lambda config: pipeline)
    monkeypatch.setattr(
        runtime_module,
        "instantiate_guardrails",
        lambda stage, registry=None: [_make_guardrail("Jailbreak", uses_conversation_history=True)] if stage is pipeline.input else [],
    )

    captured_context = None

    async def fake_run_guardrails(**kwargs: Any) -> list[GuardrailResult]:
        nonlocal captured_context
        captured_context = kwargs["ctx"]
        return [GuardrailResult(tripwire_triggered=False, info={})]

    monkeypatch.setattr(runtime_module, "run_guardrails", fake_run_guardrails)

    guardrails = agents._create_agents_guardrails_from_config(
        config={},
        stages=["input"],
        guardrail_type="input",
        context=SimpleNamespace(guardrail_llm="client"),
        raise_guardrail_errors=False,
    )

    # Run the guardrail with new user input
    await guardrails[0](agents_module.RunContextWrapper(None), Agent("a", "b"), "Can you hack something?")

    # Verify the context has the get_conversation_history method
    assert captured_context is not None
    assert hasattr(captured_context, "get_conversation_history")  # noqa: S101

    # Verify conversation_history is accessible as an attribute (per GuardrailLLMContextProto)
    assert captured_context is not None
    assert hasattr(captured_context, "conversation_history")  # noqa: S101

    # Verify conversation history is present via method
    conversation_history = captured_context.get_conversation_history()
    assert len(conversation_history) == 3  # noqa: S101
    assert conversation_history[0]["role"] == "user"  # noqa: S101
    assert conversation_history[0]["content"] == "What's the weather?"  # noqa: S101
    assert conversation_history[1]["role"] == "assistant"  # noqa: S101
    assert conversation_history[2]["role"] == "user"  # noqa: S101
    assert conversation_history[2]["content"] == "Thanks!"  # noqa: S101

    # Verify conversation history is also accessible via direct attribute access
    assert captured_context.conversation_history == conversation_history  # noqa: S101


@pytest.mark.asyncio
async def test_agent_guardrail_with_empty_conversation_history(monkeypatch: pytest.MonkeyPatch) -> None:
    """Agent-level guardrails should work even without conversation history."""
    agents._agent_session.set(None)
    agents._agent_conversation.set(None)

    pipeline = SimpleNamespace(pre_flight=None, input=SimpleNamespace(), output=None)
    monkeypatch.setattr(runtime_module, "load_pipeline_bundles", lambda config: pipeline)
    monkeypatch.setattr(
        runtime_module,
        "instantiate_guardrails",
        lambda stage, registry=None: [_make_guardrail("Jailbreak", uses_conversation_history=True)] if stage is pipeline.input else [],
    )

    captured_context = None

    async def fake_run_guardrails(**kwargs: Any) -> list[GuardrailResult]:
        nonlocal captured_context
        captured_context = kwargs["ctx"]
        return [GuardrailResult(tripwire_triggered=False, info={})]

    monkeypatch.setattr(runtime_module, "run_guardrails", fake_run_guardrails)

    guardrails = agents._create_agents_guardrails_from_config(
        config={},
        stages=["input"],
        guardrail_type="input",
        context=SimpleNamespace(guardrail_llm="client"),
        raise_guardrail_errors=False,
    )

    # Run the guardrail without any conversation history
    await guardrails[0](agents_module.RunContextWrapper(None), Agent("a", "b"), "Hello world")

    # Verify the context has the get_conversation_history method
    assert captured_context is not None
    assert hasattr(captured_context, "get_conversation_history")  # noqa: S101

    # Verify conversation_history is accessible as an attribute (per GuardrailLLMContextProto)
    assert captured_context is not None
    assert hasattr(captured_context, "conversation_history")  # noqa: S101

    # Verify conversation history is empty but accessible via method
    conversation_history = captured_context.get_conversation_history()
    assert conversation_history == []  # noqa: S101

    # Verify conversation history is also accessible via direct attribute access
    assert captured_context.conversation_history == []  # noqa: S101


# =============================================================================
# Tests for updated tool-level guardrail behavior (stage_name)
# =============================================================================


@pytest.mark.asyncio
async def test_tool_guardrail_uses_correct_stage_name_input(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tool input guardrails should use 'tool_input' as stage_name."""
    guardrail = _make_guardrail("Prompt Injection Detection")
    agents._agent_session.set(None)
    agents._agent_conversation.set(({"role": "user", "content": "Hello"},))

    captured_stage_name = None

    async def fake_run_guardrails(**kwargs: Any) -> list[GuardrailResult]:
        nonlocal captured_stage_name
        captured_stage_name = kwargs["stage_name"]
        return [GuardrailResult(tripwire_triggered=False, info={})]

    monkeypatch.setattr(runtime_module, "run_guardrails", fake_run_guardrails)

    tool_fn = agents._create_tool_guardrail(
        guardrail=guardrail,
        guardrail_type="input",
        context=SimpleNamespace(guardrail_llm="client"),
        raise_guardrail_errors=False,
        block_on_violations=False,
    )

    data = agents_module.ToolInputGuardrailData(context=ToolContext(tool_name="weather", tool_arguments={"city": "Paris"}))
    await cast(Callable[..., Awaitable[Any]], tool_fn)(data)

    # Should use "tool_input", not a guardrail-specific name
    assert captured_stage_name == "tool_input"  # noqa: S101


@pytest.mark.asyncio
async def test_tool_guardrail_uses_correct_stage_name_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tool output guardrails should use 'tool_output' as stage_name."""
    guardrail = _make_guardrail("Prompt Injection Detection")
    agents._agent_session.set(None)
    agents._agent_conversation.set(({"role": "user", "content": "Hello"},))

    captured_stage_name = None

    async def fake_run_guardrails(**kwargs: Any) -> list[GuardrailResult]:
        nonlocal captured_stage_name
        captured_stage_name = kwargs["stage_name"]
        return [GuardrailResult(tripwire_triggered=False, info={})]

    monkeypatch.setattr(runtime_module, "run_guardrails", fake_run_guardrails)

    tool_fn = agents._create_tool_guardrail(
        guardrail=guardrail,
        guardrail_type="output",
        context=SimpleNamespace(guardrail_llm="client"),
        raise_guardrail_errors=False,
        block_on_violations=False,
    )

    data = agents_module.ToolOutputGuardrailData(
        context=ToolContext(tool_name="math", tool_arguments={"x": 1}),
        output="Result: 42",
    )
    await cast(Callable[..., Awaitable[Any]], tool_fn)(data)

    # Should use "tool_output", not a guardrail-specific name
    assert captured_stage_name == "tool_output"  # noqa: S101


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
async def test_prompt_injection_tool_input_analysis_failure(strict: bool) -> None:
    """The actual prompt injection check blocks analysis failures only in strict mode."""
    from guardrails.runtime import ConfigBundle, GuardrailConfig, instantiate_guardrails

    guardrail = instantiate_guardrails(ConfigBundle(guardrails=[GuardrailConfig(name="Prompt Injection Detection", config={"model": "gpt-test"})]))[0]
    session_token = agents._agent_session.set(None)
    conversation_token = agents._agent_conversation.set(({"role": "user", "content": "Weather in Paris?"},))
    try:
        client = Mock(spec=AsyncOpenAI)
        parse = AsyncMock(side_effect=RuntimeError("Analysis unavailable"))
        client.responses = SimpleNamespace(parse=parse)
        tool_fn = agents._create_tool_guardrail(
            guardrail=guardrail,
            guardrail_type="input",
            context=SimpleNamespace(guardrail_llm=client),
            raise_guardrail_errors=strict,
            block_on_violations=False,
        )
        data = agents_module.ToolInputGuardrailData(context=ToolContext(tool_name="weather", tool_arguments={"city": "Paris"}))
        result = await cast(Callable[..., Awaitable[Any]], tool_fn)(data)
        assert result.tripwire_triggered is strict
        if strict:
            assert result.message == "raise"
            assert "Analysis unavailable" not in result.output_info["error"]
        else:
            assert "Error during prompt injection detection check" in result.output_info["observation"]
        parse.assert_awaited_once()
    finally:
        agents._agent_session.reset(session_token)
        agents._agent_conversation.reset(conversation_token)
