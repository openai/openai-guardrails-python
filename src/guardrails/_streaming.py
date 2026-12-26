"""Streaming functionality for guardrails integration.

This module contains streaming-related logic for handling LLM responses
with periodic guardrail checks.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import suppress
from typing import TYPE_CHECKING, Any, cast

from ._base_client import GuardrailsResponse
from .types import GuardrailResult
from .utils.conversation import merge_conversation_with_items

if TYPE_CHECKING:
    from .client import GuardrailsAsyncAzureOpenAI, GuardrailsAsyncOpenAI, GuardrailsAzureOpenAI, GuardrailsOpenAI

logger = logging.getLogger(__name__)


class StreamingMixin:
    """Mixin providing streaming functionality for guardrails clients."""

    async def _stream_with_guardrails(
        self,
        llm_stream: Any,  # coroutine or async iterator of OpenAI chunks
        preflight_results: list[GuardrailResult],
        input_results: list[GuardrailResult],
        conversation_history: list[dict[str, Any]] | None = None,
        check_interval: int = 100,
        suppress_tripwire: bool = False,
    ) -> AsyncIterator[GuardrailsResponse]:
        """Stream with periodic guardrail checks (async)."""
        client = cast("GuardrailsAsyncOpenAI | GuardrailsAsyncAzureOpenAI", self)
        accumulated_text = ""
        chunk_count = 0

        # Handle case where llm_stream is a coroutine
        if hasattr(llm_stream, "__await__"):
            llm_stream = await llm_stream

        async for chunk in llm_stream:
            # Extract text from chunk
            chunk_text = client._extract_response_text(chunk)
            if chunk_text:
                accumulated_text += chunk_text
                chunk_count += 1

                # Run output guardrails periodically
                if chunk_count % check_interval == 0:
                    try:
                        history = merge_conversation_with_items(
                            conversation_history or [],
                            [{"role": "assistant", "content": accumulated_text}],
                        )
                        await client._run_stage_guardrails(
                            "output",
                            accumulated_text,
                            conversation_history=history,
                            suppress_tripwire=suppress_tripwire,
                        )
                    except BaseException:
                        # An interrupted check leaves the SDK stream open. Preserve the check error.
                        with suppress(Exception):
                            await llm_stream.close()
                        raise

            # Yield chunk with guardrail results
            yield client._create_guardrails_response(chunk, preflight_results, input_results, [])

        # Final output check
        if accumulated_text:
            history = merge_conversation_with_items(
                conversation_history or [],
                [{"role": "assistant", "content": accumulated_text}],
            )
            await client._run_stage_guardrails(
                "output",
                accumulated_text,
                conversation_history=history,
                suppress_tripwire=suppress_tripwire,
            )
            # Note: This final result won't be yielded since stream is complete
            # but the results are available in the last chunk

    def _stream_with_guardrails_sync(
        self,
        llm_stream: Any,  # iterator of OpenAI chunks
        preflight_results: list[GuardrailResult],
        input_results: list[GuardrailResult],
        conversation_history: list[dict[str, Any]] | None = None,
        check_interval: int = 100,
        suppress_tripwire: bool = False,
    ):
        """Stream with periodic guardrail checks (sync)."""
        client = cast("GuardrailsOpenAI | GuardrailsAzureOpenAI", self)
        accumulated_text = ""
        chunk_count = 0

        for chunk in llm_stream:
            # Extract text from chunk
            chunk_text = client._extract_response_text(chunk)
            if chunk_text:
                accumulated_text += chunk_text
                chunk_count += 1

                # Run output guardrails periodically
                if chunk_count % check_interval == 0:
                    try:
                        history = merge_conversation_with_items(
                            conversation_history or [],
                            [{"role": "assistant", "content": accumulated_text}],
                        )
                        client._run_stage_guardrails(
                            "output",
                            accumulated_text,
                            conversation_history=history,
                            suppress_tripwire=suppress_tripwire,
                        )
                    except BaseException:
                        with suppress(Exception):
                            llm_stream.close()
                        raise

            # Yield chunk with guardrail results
            yield client._create_guardrails_response(chunk, preflight_results, input_results, [])

        # Final output check
        if accumulated_text:
            history = merge_conversation_with_items(
                conversation_history or [],
                [{"role": "assistant", "content": accumulated_text}],
            )
            client._run_stage_guardrails(
                "output",
                accumulated_text,
                conversation_history=history,
                suppress_tripwire=suppress_tripwire,
            )
            # Note: This final result won't be yielded since stream is complete
            # but the results are available in the last chunk
