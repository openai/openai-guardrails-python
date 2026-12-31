"""Chat completions with guardrails."""

from __future__ import annotations

from collections.abc import AsyncIterator
from copy import deepcopy
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ...client import GuardrailsAsyncAzureOpenAI, GuardrailsAsyncOpenAI, GuardrailsAzureOpenAI, GuardrailsOpenAI
from ...utils.safety_identifier import SAFETY_IDENTIFIER, supports_safety_identifier


class Chat:
    """Chat completions with guardrails (sync)."""

    def __init__(self, client: GuardrailsOpenAI | GuardrailsAzureOpenAI) -> None:
        """Initialize Chat resource.

        Args:
            client: GuardrailsOpenAI | GuardrailsAzureOpenAI instance with configured guardrails.
        """
        self._client = client

    @property
    def completions(self):
        """Access chat completions API with guardrails.

        Returns:
            ChatCompletions: Chat completions interface with guardrail support.
        """
        return ChatCompletions(self._client)


class AsyncChat:
    """Chat completions with guardrails (async)."""

    def __init__(self, client: GuardrailsAsyncOpenAI | GuardrailsAsyncAzureOpenAI) -> None:
        """Initialize AsyncChat resource.

        Args:
            client: GuardrailsAsyncOpenAI | GuardrailsAsyncAzureOpenAI instance with configured guardrails.
        """
        self._client = client

    @property
    def completions(self):
        """Access async chat completions API with guardrails.

        Returns:
            AsyncChatCompletions: Async chat completions with guardrail support.
        """
        return AsyncChatCompletions(self._client)


class ChatCompletions:
    """Chat completions interface with guardrails (sync)."""

    def __init__(self, client: GuardrailsOpenAI | GuardrailsAzureOpenAI) -> None:
        """Initialize ChatCompletions interface.

        Args:
            client: GuardrailsOpenAI | GuardrailsAzureOpenAI instance with configured guardrails.
        """
        self._client = client

    def create(self, messages: list[dict[str, str]], model: str, stream: bool = False, suppress_tripwire: bool = False, **kwargs):
        """Create chat completion with guardrails (synchronous).

        Run preflight and input checks before sending the model request.
        """
        # Keep the checked content stable while the guardrails run.
        messages = deepcopy(messages)
        normalized_conversation = self._client._normalize_conversation(messages)
        latest_message, _ = self._client._extract_latest_user_message(messages)

        # Preflight first (synchronous wrapper)
        preflight_results = self._client._run_stage_guardrails(
            "pre_flight",
            latest_message,
            conversation_history=normalized_conversation,
            suppress_tripwire=suppress_tripwire,
        )

        # Apply pre-flight modifications (PII masking, etc.)
        modified_messages = self._client._apply_preflight_modifications(messages, preflight_results)
        # Output checks must see the same sanitized input as the provider.
        output_conversation = self._client._normalize_conversation(modified_messages)

        input_results = self._client._run_stage_guardrails(
            "input",
            latest_message,
            conversation_history=normalized_conversation,
            suppress_tripwire=suppress_tripwire,
        )

        # Only include safety_identifier for OpenAI clients (not Azure)
        llm_kwargs = {
            "messages": modified_messages,
            "model": model,
            "stream": stream,
            **kwargs,
        }
        if supports_safety_identifier(self._client._resource_client):
            llm_kwargs.setdefault("safety_identifier", SAFETY_IDENTIFIER)

        llm_response = self._client._resource_client.chat.completions.create(**llm_kwargs)

        # Handle streaming vs non-streaming
        if stream:
            return self._client._stream_with_guardrails_sync(
                llm_response,
                preflight_results,
                input_results,
                conversation_history=output_conversation,
                suppress_tripwire=suppress_tripwire,
            )
        else:
            return self._client._handle_llm_response(
                llm_response,
                preflight_results,
                input_results,
                conversation_history=output_conversation,
                suppress_tripwire=suppress_tripwire,
            )


class AsyncChatCompletions:
    """Async chat completions interface with guardrails."""

    def __init__(self, client: GuardrailsAsyncOpenAI | GuardrailsAsyncAzureOpenAI) -> None:
        """Initialize AsyncChatCompletions interface.

        Args:
            client: GuardrailsAsyncOpenAI | GuardrailsAsyncAzureOpenAI instance with configured guardrails.
        """
        self._client = client

    async def create(
        self, messages: list[dict[str, str]], model: str, stream: bool = False, suppress_tripwire: bool = False, **kwargs
    ) -> Any | AsyncIterator[Any]:
        """Create chat completion with guardrails."""
        # Keep the checked content stable while the guardrails run.
        messages = deepcopy(messages)
        normalized_conversation = self._client._normalize_conversation(messages)
        latest_message, _ = self._client._extract_latest_user_message(messages)

        # Run pre-flight guardrails
        preflight_results = await self._client._run_stage_guardrails(
            "pre_flight",
            latest_message,
            conversation_history=normalized_conversation,
            suppress_tripwire=suppress_tripwire,
        )

        # Apply pre-flight modifications (PII masking, etc.)
        modified_messages = self._client._apply_preflight_modifications(messages, preflight_results)
        # Output checks must see the same sanitized input as the provider.
        output_conversation = self._client._normalize_conversation(modified_messages)

        input_results = await self._client._run_stage_guardrails(
            "input",
            latest_message,
            conversation_history=normalized_conversation,
            suppress_tripwire=suppress_tripwire,
        )
        # Only include safety_identifier for OpenAI clients (not Azure)
        llm_kwargs = {
            "messages": modified_messages,
            "model": model,
            "stream": stream,
            **kwargs,
        }
        if supports_safety_identifier(self._client._resource_client):
            llm_kwargs.setdefault("safety_identifier", SAFETY_IDENTIFIER)

        llm_response = await self._client._resource_client.chat.completions.create(**llm_kwargs)

        if stream:
            return self._client._stream_with_guardrails(
                llm_response,
                preflight_results,
                input_results,
                conversation_history=output_conversation,
                suppress_tripwire=suppress_tripwire,
            )
        else:
            return await self._client._handle_llm_response(
                llm_response,
                preflight_results,
                input_results,
                conversation_history=output_conversation,
                suppress_tripwire=suppress_tripwire,
            )
