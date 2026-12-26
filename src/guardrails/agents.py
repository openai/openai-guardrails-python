"""GuardrailAgent: Drop-in replacement for Agents SDK Agent with automatic guardrails.

This module provides the GuardrailAgent class that acts as a factory for creating
Agents SDK Agent instances with guardrails automatically configured from a pipeline
configuration file.

Tool-level guardrails are used for Prompt Injection Detection to check each tool
call and output, while other guardrails run at the agent level.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from agents import ToolInputGuardrail, ToolOutputGuardrail

from .types import GuardrailResult
from .utils.conversation import merge_conversation_with_items, normalize_conversation

logger = logging.getLogger(__name__)

__all__ = ["GuardrailAgent"]

# Guardrails that should run at tool level (before/after each tool call)
# instead of at agent level (before/after entire agent interaction)
_TOOL_LEVEL_GUARDRAILS = ["Prompt Injection Detection"]

# Context variables used to expose conversation information during guardrail checks.
_agent_session: ContextVar[Any | None] = ContextVar("guardrails_agent_session", default=None)
_agent_conversation: ContextVar[tuple[dict[str, Any], ...] | None] = ContextVar(
    "guardrails_agent_conversation",
    default=None,
)
_AGENT_RUNNER_PATCHED = False


def _snapshot_agent_input(agent: Any, data: Any) -> Any:
    """Keep nested messages stable while configured input checks run."""
    if isinstance(data, list) and any(getattr(check.guardrail_function, "_guardrails_managed", False) is True for check in agent.input_guardrails):
        return deepcopy(data)
    return data


def _ensure_agent_runner_patch() -> None:
    """Capture inputs at runner entry and expose non-streamed sessions via ContextVars."""
    global _AGENT_RUNNER_PATCHED
    if _AGENT_RUNNER_PATCHED:
        return

    try:
        from agents.run import AgentRunner
    except ImportError:
        return

    original_run = AgentRunner.run
    original_run_streamed = AgentRunner.run_streamed

    def _patched_run_streamed(self, starting_agent, input, **kwargs):
        return original_run_streamed(self, starting_agent, _snapshot_agent_input(starting_agent, input), **kwargs)

    async def _patched_run(self, starting_agent, input, **kwargs):
        input = _snapshot_agent_input(starting_agent, input)
        session = kwargs.get("session")
        fallback_history: list[dict[str, Any]] | None = None
        if session is None:
            fallback_history = normalize_conversation(input)

        session_token = _agent_session.set(session)
        conversation_token = _agent_conversation.set(tuple(dict(item) for item in fallback_history) if fallback_history else None)

        try:
            return await original_run(self, starting_agent, input, **kwargs)
        finally:
            _agent_session.reset(session_token)
            _agent_conversation.reset(conversation_token)

    # Preserve the SDK call signature through the forwarding wrapper.
    AgentRunner.run = _patched_run  # type: ignore[method-assign]
    AgentRunner.run_streamed = _patched_run_streamed  # type: ignore[method-assign]
    _AGENT_RUNNER_PATCHED = True


def _cache_conversation(conversation: list[dict[str, Any]]) -> None:
    """Cache the normalized conversation for the current run."""
    _agent_conversation.set(tuple(dict(item) for item in conversation))


async def _load_agent_conversation() -> list[dict[str, Any]]:
    """Load the latest conversation snapshot from session or fallback storage."""
    cached = _agent_conversation.get()
    if cached is not None:
        return [dict(item) for item in cached]

    session = _agent_session.get()
    if session is not None:
        items = await session.get_items()
        conversation = normalize_conversation(items)
        _cache_conversation(conversation)
        return conversation

    return []


async def _conversation_with_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return conversation history including additional items."""
    base_history = await _load_agent_conversation()
    conversation = merge_conversation_with_items(base_history, items)
    _cache_conversation(conversation)
    return conversation


async def _conversation_with_tool_call(data: Any) -> list[dict[str, Any]]:
    """Build conversation history including the current tool call."""
    event = {
        "type": "function_call",
        "tool_name": data.context.tool_name,
        "arguments": data.context.tool_arguments,
        "call_id": getattr(data.context, "tool_call_id", None),
    }
    return await _conversation_with_items([event])


async def _conversation_with_tool_output(data: Any) -> list[dict[str, Any]]:
    """Build conversation history including the current tool output."""
    event = {
        "type": "function_call_output",
        "tool_name": data.context.tool_name,
        "arguments": data.context.tool_arguments,
        "output": str(data.output),
        "call_id": getattr(data.context, "tool_call_id", None),
    }
    return await _conversation_with_items([event])


def _separate_tool_level_from_agent_level(guardrails: list[Any]) -> tuple[list[Any], list[Any]]:
    """Separate tool-level guardrails from agent-level guardrails.

    Args:
        guardrails: List of configured guardrails

    Returns:
        Tuple of (tool_level_guardrails, agent_level_guardrails)
    """
    tool_level = []
    agent_level = []

    for guardrail in guardrails:
        if guardrail.definition.name in _TOOL_LEVEL_GUARDRAILS:
            tool_level.append(guardrail)
        else:
            agent_level.append(guardrail)

    return tool_level, agent_level


@dataclass(frozen=True)
class _ToolCheck:
    """Route one SDK result to the corresponding check on the executing agent."""

    stage: str
    index: int

    async def __call__(self, data: Any) -> Any:
        from agents import ToolGuardrailFunctionOutput

        checks = getattr(data.agent, "_guardrails_tool_checks", {}).get(self.stage, ())
        if self.index >= len(checks):
            # Another agent sharing this tool registered more checks for this stage.
            return ToolGuardrailFunctionOutput(output_info=None)
        return await checks[self.index].run(data)


def _attach_tool_checks(existing: list[Any] | None, stage: str, count: int) -> list[Any] | None:
    """Install each position once, without retaining an agent or its clients on the tool."""
    from agents import tool_input_guardrail, tool_output_guardrail

    decorate = tool_input_guardrail if stage == "input" else tool_output_guardrail
    # Callers may add checks through the list they passed to @function_tool.
    if not count:
        return existing
    if existing is None:
        existing = []
    for index in range(count):
        check = decorate(_ToolCheck(stage, index), name=f"tool_{stage}_gr")
        if check not in existing:
            existing.append(check)
    return existing


def _create_default_tool_context() -> Any:
    """Create a default context for tool guardrails."""
    from openai import AsyncOpenAI

    @dataclass
    class DefaultContext:
        guardrail_llm: AsyncOpenAI

    return DefaultContext(guardrail_llm=AsyncOpenAI())


def _create_conversation_context(
    conversation_history: list[Any],
    base_context: Any,
) -> Any:
    """Augment existing context with conversation history method.

    This wrapper preserves all fields from the base context while adding
    get_conversation_history() method for conversation-aware guardrails.

    Args:
        conversation_history: User messages for alignment checking
        base_context: Base context to augment (all fields preserved)

    Returns:
        Wrapper object that delegates to base_context and provides conversation history
    """

    class ConversationContextWrapper:
        """Wrapper that adds get_conversation_history() while preserving base context."""

        def __init__(self, base: Any, history: list[Any]) -> None:
            self._base = base
            # Expose conversation_history as public attribute per GuardrailLLMContextProto
            self.conversation_history = history

        def get_conversation_history(self) -> list[Any]:
            """Return conversation history for conversation-aware guardrails."""
            return self.conversation_history

        def __getattr__(self, name: str) -> Any:
            """Delegate all other attribute access to the base context."""
            return getattr(self._base, name)

    return ConversationContextWrapper(base_context, conversation_history)


def _create_tool_guardrail(
    guardrail: Any,
    guardrail_type: str,
    context: Any,
    raise_guardrail_errors: bool,
    block_on_violations: bool,
) -> ToolInputGuardrail[Any] | ToolOutputGuardrail[Any]:
    """Create a generic tool-level guardrail wrapper.

    Args:
        guardrail: The configured guardrail
        guardrail_type: "input" (before tool execution) or "output" (after tool execution)
        context: Guardrail context for LLM client
        raise_guardrail_errors: Whether to raise on errors
        block_on_violations: If True, use raise_exception (halt). If False, use reject_content (continue).

    Returns:
        Tool guardrail function decorated with @tool_input_guardrail or @tool_output_guardrail
    """
    try:
        from agents import (
            ToolGuardrailFunctionOutput,
            ToolInputGuardrailData,
            ToolOutputGuardrailData,
            tool_input_guardrail,
            tool_output_guardrail,
        )
    except ImportError as e:
        raise ImportError("The 'agents' package is required for tool guardrails. Please install it with: pip install openai-agents") from e

    from .runtime import run_guardrails

    if guardrail_type == "input":

        @tool_input_guardrail
        async def tool_input_gr(data: ToolInputGuardrailData) -> ToolGuardrailFunctionOutput:
            """Check tool call before execution."""
            guardrail_name = guardrail.definition.name

            try:
                conversation_history = await _conversation_with_tool_call(data)
                ctx = _create_conversation_context(
                    conversation_history=conversation_history,
                    base_context=context,
                )
                check_data = json.dumps(
                    {
                        "tool_name": data.context.tool_name,
                        "arguments": data.context.tool_arguments,
                        "call_id": getattr(data.context, "tool_call_id", None),
                    }
                )

                # Run the guardrail
                results = await run_guardrails(
                    ctx=ctx,
                    data=check_data,
                    media_type="text/plain",
                    guardrails=[guardrail],
                    suppress_tripwire=True,
                    stage_name="tool_input",
                    raise_guardrail_errors=raise_guardrail_errors,
                )

                # Check results
                last_result: GuardrailResult | None = None
                for result in results:
                    last_result = result
                    if result.tripwire_triggered:
                        observation = result.info.get("observation", f"{guardrail_name} triggered")
                        message = f"Tool call was violative of policy and was blocked by {guardrail_name}: {observation}."

                        if block_on_violations:
                            return ToolGuardrailFunctionOutput.raise_exception(output_info=result.info)
                        else:
                            return ToolGuardrailFunctionOutput.reject_content(message=message, output_info=result.info)

                # Include token usage even when guardrail passes
                output_info = last_result.info if last_result is not None else {"message": f"{guardrail_name} check passed"}
                return ToolGuardrailFunctionOutput(output_info=output_info)

            except Exception as e:
                if raise_guardrail_errors:
                    return ToolGuardrailFunctionOutput.raise_exception(output_info={"error": f"{guardrail_name} check error ({type(e).__name__})"})
                else:
                    logger.warning("%s check skipped (%s)", guardrail_name, type(e).__name__)
                    return ToolGuardrailFunctionOutput(output_info=f"{guardrail_name} check skipped due to error")

        return tool_input_gr

    else:  # output

        @tool_output_guardrail
        async def tool_output_gr(data: ToolOutputGuardrailData) -> ToolGuardrailFunctionOutput:
            """Check tool output after execution."""
            guardrail_name = guardrail.definition.name

            try:
                conversation_history = await _conversation_with_tool_output(data)
                ctx = _create_conversation_context(
                    conversation_history=conversation_history,
                    base_context=context,
                )
                check_data = json.dumps(
                    {
                        "tool_name": data.context.tool_name,
                        "arguments": data.context.tool_arguments,
                        "output": str(data.output),
                        "call_id": getattr(data.context, "tool_call_id", None),
                    }
                )

                # Run the guardrail
                results = await run_guardrails(
                    ctx=ctx,
                    data=check_data,
                    media_type="text/plain",
                    guardrails=[guardrail],
                    suppress_tripwire=True,
                    stage_name="tool_output",
                    raise_guardrail_errors=raise_guardrail_errors,
                )

                # Check results
                last_result: GuardrailResult | None = None
                for result in results:
                    last_result = result
                    if result.tripwire_triggered:
                        observation = result.info.get("observation", f"{guardrail_name} triggered")
                        message = f"Tool output was violative of policy and was blocked by {guardrail_name}: {observation}."
                        if block_on_violations:
                            return ToolGuardrailFunctionOutput.raise_exception(output_info=result.info)
                        else:
                            return ToolGuardrailFunctionOutput.reject_content(message=message, output_info=result.info)

                # Include token usage even when guardrail passes
                output_info = last_result.info if last_result is not None else {"message": f"{guardrail_name} check passed"}
                return ToolGuardrailFunctionOutput(output_info=output_info)

            except Exception as e:
                if raise_guardrail_errors:
                    return ToolGuardrailFunctionOutput.raise_exception(output_info={"error": f"{guardrail_name} check error ({type(e).__name__})"})
                else:
                    logger.warning("%s check skipped (%s)", guardrail_name, type(e).__name__)
                    return ToolGuardrailFunctionOutput(output_info=f"{guardrail_name} check skipped due to error")

        return tool_output_gr


def _extract_text_from_input(input_data: Any) -> str:
    """Extract text from input_data, handling both string and conversation history formats.

    The Agents SDK may pass input_data in different formats:
    - String: Direct text input
    - List of dicts: Conversation history with message objects

    Args:
        input_data: Input from Agents SDK (string or list of messages)

    Returns:
        Extracted text string from the latest user message
    """
    # If it's already a string, return it
    if isinstance(input_data, str):
        return input_data

    # If it's a list (conversation history), extract the latest user message
    if isinstance(input_data, list):
        if not input_data:
            return ""  # Empty list returns empty string

        # Iterate from the end to find the latest user message
        for msg in reversed(input_data):
            if isinstance(msg, dict):
                role = msg.get("role")
                if role == "user":
                    content = msg.get("content")
                    # Content can be a string or a list of content parts
                    if isinstance(content, str):
                        return content
                    elif isinstance(content, list):
                        if not content:
                            # Empty content list returns empty string (consistent with no text parts found)
                            return ""
                        # Extract text from content parts
                        text_parts = []
                        for part in content:
                            if isinstance(part, dict):
                                # Check for various text field names (avoid falsy empty string issue)
                                text = None
                                for field in ["text", "input_text", "output_text"]:
                                    if field in part:
                                        text = part[field]
                                        break
                                # Preserve empty strings, only filter None
                                if text is not None and isinstance(text, str):
                                    text_parts.append(text)
                        if text_parts:
                            return " ".join(text_parts)
                        # No text parts found, return empty string
                        return ""
                    # If content is something else, try to stringify it
                    elif content is not None:
                        return str(content)

        # No user message found in list
        return ""

    # Fallback: convert to string
    return str(input_data)


def _create_agents_guardrails_from_config(
    config: str | Path | dict[str, Any], stages: list[str], guardrail_type: str = "input", context: Any = None, raise_guardrail_errors: bool = True
) -> list[Any]:
    """Create agent-level guardrail functions from a pipeline configuration.

    NOTE: This automatically excludes "Prompt Injection Detection" guardrails
    since those are handled as tool-level guardrails.

    Args:
        config: Pipeline configuration (file path, dict, or JSON string)
        stages: List of pipeline stages to include ("pre_flight", "input", "output")
        guardrail_type: Type of guardrail for Agents SDK ("input" or "output")
        context: Optional context for guardrail execution (creates default if None)
        raise_guardrail_errors: Raise execution errors by default.
            Set False to allow execution to continue if a check fails.

    Returns:
        List of guardrail functions (one per individual guardrail) ready for Agents SDK

    Raises:
        ImportError: If agents package is not available
    """
    try:
        from agents import Agent, GuardrailFunctionOutput, RunContextWrapper, input_guardrail, output_guardrail
    except ImportError as e:
        raise ImportError("The 'agents' package is required to create agent guardrails. Please install it with: pip install openai-agents") from e

    # Import needed guardrails modules
    from .registry import default_spec_registry
    from .runtime import instantiate_guardrails, load_pipeline_bundles, run_guardrails

    # Load and parse the pipeline configuration
    pipeline = load_pipeline_bundles(config)

    # Collect all individual guardrails from requested stages (filter out tool-level)
    all_guardrails = []
    for stage_name in stages:
        stage = getattr(pipeline, stage_name, None)
        if stage:
            stage_guardrails = instantiate_guardrails(stage, default_spec_registry)
            # Filter out tool-level guardrails - they're handled separately
            _, agent_level_guardrails = _separate_tool_level_from_agent_level(stage_guardrails)
            all_guardrails.extend(agent_level_guardrails)

    # Create default context if none provided
    if context is None:
        from openai import AsyncOpenAI

        @dataclass
        class DefaultContext:
            guardrail_llm: AsyncOpenAI

        context = DefaultContext(guardrail_llm=AsyncOpenAI())

    # Check if any guardrail needs conversation history (optimization to avoid unnecessary loading)
    needs_conversation_history = any(
        getattr(g.definition, "metadata", None) and g.definition.metadata.uses_conversation_history for g in all_guardrails
    )

    def _create_individual_guardrail(guardrail):
        """Create a function for a single specific guardrail."""

        async def single_guardrail(ctx: RunContextWrapper[None], agent: Agent, input_data: str | list[Any]) -> GuardrailFunctionOutput:
            """Guardrail function for a specific guardrail check.

            Note: input_data is typed as str in Agents SDK, but can actually be a list
            of message objects when conversation history is used. We handle both cases.
            """
            try:
                if guardrail_type == "output" and isinstance(input_data, list):
                    # Output lists are generated content, not conversation history.
                    # Preserve literal characters in string items instead of repr-escaping them.
                    text_data = " ".join(str(item) for item in input_data)
                else:
                    text_data = _extract_text_from_input(input_data)

                # Load conversation history only if any guardrail in this stage needs it
                if needs_conversation_history:
                    conversation_history = await _load_agent_conversation()
                    # Create a context with conversation history for guardrails that need it
                    guardrail_context = _create_conversation_context(
                        conversation_history=conversation_history,
                        base_context=context,
                    )
                else:
                    guardrail_context = context

                # Run this single guardrail
                results = await run_guardrails(
                    ctx=guardrail_context,
                    data=text_data,
                    media_type="text/plain",
                    guardrails=[guardrail],  # Just this one guardrail
                    suppress_tripwire=True,  # We handle tripwires manually
                    stage_name=guardrail_type,  # "input" or "output" - indicates which stage
                    raise_guardrail_errors=raise_guardrail_errors,
                )

                # Check if tripwire was triggered
                last_result: GuardrailResult | None = None
                for result in results:
                    last_result = result
                    if result.tripwire_triggered:
                        # Return full metadata in output_info for consistency with tool guardrails
                        return GuardrailFunctionOutput(output_info=result.info, tripwire_triggered=True)

                # For non-triggered guardrails, still return the info dict (e.g., token usage)
                return GuardrailFunctionOutput(
                    output_info=last_result.info if last_result is not None else None,
                    tripwire_triggered=False,
                )

            except Exception as e:
                if raise_guardrail_errors:
                    # Re-raise the exception to stop execution (preserve traceback)
                    raise
                else:
                    # Current behavior: treat errors as tripwires
                    # Return structured error info for consistency
                    return GuardrailFunctionOutput(
                        output_info={
                            "error": str(e),
                            "guardrail_name": guardrail.definition.name,
                        },
                        tripwire_triggered=True,
                    )

        # Set the function name to the guardrail name (e.g., "Moderation" → "Moderation")
        single_guardrail.__name__ = guardrail.definition.name.replace(" ", "_")

        return single_guardrail

    guardrail_functions = []

    # Create one function per individual guardrail (Agents SDK runs them concurrently)
    for guardrail in all_guardrails:
        guardrail_func = _create_individual_guardrail(guardrail)

        # Decorate with the appropriate guardrail decorator
        if guardrail_type == "input":
            # The runner is shared with SDK agents that have their own input checks.
            cast(Any, guardrail_func)._guardrails_managed = True
            guardrail_func = input_guardrail(guardrail_func, run_in_parallel=False)
        else:
            guardrail_func = output_guardrail(guardrail_func)

        guardrail_functions.append(guardrail_func)

    return guardrail_functions


class GuardrailAgent:
    """Drop-in replacement for Agents SDK Agent with automatic guardrails integration.

    This class acts as a factory that creates a regular Agents SDK Agent instance
    with guardrails automatically configured from a pipeline configuration.

    Prompt Injection Detection checks run on function tools. Shared tools keep
    their live SDK approval and enablement settings. Each check uses the executing
    agent's policy. Other agents sharing the tool may receive a no-op guardrail
    result with ``output_info=None`` for a check they did not configure.

    When you supply an Agents Session via ``Runner.run(..., session=...)`` the
    guardrails automatically read the persisted conversation history. Without a
    session, guardrails operate on the conversation passed to ``Runner.run`` for
    the current turn.

    Example:
        ```python
        from guardrails import GuardrailAgent
        from agents import Runner, function_tool


        @function_tool
        def get_weather(location: str) -> str:
            return f"Weather in {location}: Sunny"


        agent = GuardrailAgent(
            config="guardrails_config.json",
            name="Weather Assistant",
            instructions="You help with weather information.",
            tools=[get_weather],
        )

        # Use with Agents SDK Runner - prompt injection checks run on each tool call
        result = await Runner.run(agent, "What's the weather in Tokyo?")
        ```
    """

    def __new__(
        cls,
        config: str | Path | dict[str, Any],
        name: str,
        instructions: str | Callable[[Any, Any], Any] | None = None,
        raise_guardrail_errors: bool = True,
        block_on_tool_violations: bool = False,
        **agent_kwargs: Any,
    ) -> Any:  # Returns agents.Agent
        """Create a new Agent instance with guardrails automatically configured.

        This method acts as a factory that:
        1. Loads the pipeline configuration
        2. Separates tool-level from agent-level guardrails
        3. Applies agent-level guardrails as input/output guardrails
        4. Applies tool-level guardrails (e.g., Prompt Injection Detection) to function tools:
           - pre_flight + input stages → tool_input_guardrail (before tool execution)
           - output stage → tool_output_guardrail (after tool execution)
        5. Returns a regular Agent instance ready for use with Runner.run()

        Args:
            config: Pipeline configuration (file path, dict, or JSON string)
            name: Agent name
            instructions: Agent instructions. Can be a string, a callable that dynamically
                generates instructions, or None. If a callable, it will receive the context
                and agent instance and must return a string.
            raise_guardrail_errors: Raise execution errors by default.
                Set False to allow execution to continue if a check fails.
            block_on_tool_violations: If True, tool guardrail violations raise exceptions (halt execution).
                If False (default), violations use reject_content (agent can continue and explain).
                Note: Agent-level input/output guardrails always block regardless of this setting.
            **agent_kwargs: All other arguments passed to Agent constructor (including tools)

        Returns:
            agents.Agent: A fully configured Agent instance with guardrails

        Raises:
            ImportError: If agents package is not available
            ConfigError: If configuration is invalid
            Exception: If raise_guardrail_errors=True and a guardrail fails to execute
        """
        try:
            from agents import Agent
        except ImportError as e:
            raise ImportError("The 'agents' package is required to use GuardrailAgent. Please install it with: pip install openai-agents") from e

        from .registry import default_spec_registry
        from .runtime import instantiate_guardrails, load_pipeline_bundles

        _ensure_agent_runner_patch()

        # Load and instantiate guardrails from config
        pipeline = load_pipeline_bundles(config)

        stage_guardrails = {}
        for stage_name in ["pre_flight", "input", "output"]:
            bundle = getattr(pipeline, stage_name, None)
            if bundle:
                stage_guardrails[stage_name] = instantiate_guardrails(bundle, default_spec_registry)
            else:
                stage_guardrails[stage_name] = []

        # Separate tool-level from agent-level guardrails in each stage
        preflight_tool, preflight_agent = _separate_tool_level_from_agent_level(stage_guardrails.get("pre_flight", []))
        input_tool, input_agent = _separate_tool_level_from_agent_level(stage_guardrails.get("input", []))
        output_tool, output_agent = _separate_tool_level_from_agent_level(stage_guardrails.get("output", []))

        # Extract any user-provided guardrails from agent_kwargs
        user_input_guardrails = agent_kwargs.pop("input_guardrails", [])
        user_output_guardrails = agent_kwargs.pop("output_guardrails", [])

        # Create agent-level INPUT guardrails from config
        input_guardrails = []

        # Add agent-level guardrails from pre_flight and input stages
        agent_input_stages = []
        if preflight_agent:
            agent_input_stages.append("pre_flight")
        if input_agent:
            agent_input_stages.append("input")

        if agent_input_stages:
            input_guardrails.extend(
                _create_agents_guardrails_from_config(
                    config=config,
                    stages=agent_input_stages,
                    guardrail_type="input",
                    raise_guardrail_errors=raise_guardrail_errors,
                )
            )

        # Merge with user-provided input guardrails (config ones run first, then user ones)
        input_guardrails.extend(user_input_guardrails)

        # Create agent-level OUTPUT guardrails from config
        output_guardrails = []
        if output_agent:
            output_guardrails = _create_agents_guardrails_from_config(
                config=config,
                stages=["output"],
                guardrail_type="output",
                raise_guardrail_errors=raise_guardrail_errors,
            )

        # Merge with user-provided output guardrails (config ones run first, then user ones)
        output_guardrails.extend(user_output_guardrails)

        # Apply tool-level guardrails
        tools = agent_kwargs.get("tools", [])

        # Map pipeline stages to tool guardrails:
        # - pre_flight + input stages → tool_input_guardrail (checks BEFORE tool execution)
        # - output stage → tool_output_guardrail (checks AFTER tool execution)
        if tools and (preflight_tool or input_tool or output_tool):
            from agents import FunctionTool

            context = _create_default_tool_context()

            def tool_checks(checks: list[Any], kind: str) -> tuple[Any, ...]:
                return tuple(_create_tool_guardrail(check, kind, context, raise_guardrail_errors, block_on_tool_violations) for check in checks)

            # Agent.clone() uses dataclasses.replace. A class attribute keeps the policy
            # on this agent and its clones without copying live SDK tools or approval rules.
            class _AgentWithToolChecks(Agent[Any]):
                _guardrails_tool_checks = {
                    "input": tool_checks(preflight_tool + input_tool, "input"),
                    "output": tool_checks(output_tool, "output"),
                }

            agent = _AgentWithToolChecks(
                name=name, instructions=instructions, input_guardrails=input_guardrails, output_guardrails=output_guardrails, **agent_kwargs
            )
            checks = agent._guardrails_tool_checks
            for tool in tools:
                if isinstance(tool, FunctionTool):
                    tool.tool_input_guardrails = _attach_tool_checks(tool.tool_input_guardrails, "input", len(checks["input"]))
                    tool.tool_output_guardrails = _attach_tool_checks(tool.tool_output_guardrails, "output", len(checks["output"]))
            return agent

        return Agent(name=name, instructions=instructions, input_guardrails=input_guardrails, output_guardrails=output_guardrails, **agent_kwargs)
