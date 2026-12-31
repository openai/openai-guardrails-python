"""Base client functionality for guardrails integration.

This module contains the shared base class and data structures used by both
async and sync guardrails clients.
"""

from __future__ import annotations

import copy
import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Union, cast, overload
from weakref import WeakValueDictionary

from openai.types import Completion
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.responses import Response

from .context import has_context
from .runtime import load_pipeline_bundles
from .types import GuardrailLLMContextProto, GuardrailResult, aggregate_token_usage_from_infos
from .utils.context import validate_guardrail_context
from .utils.conversation import append_assistant_response, normalize_conversation

if TYPE_CHECKING:
    from .checks.text.pii import PiiDetectionResult

logger = logging.getLogger(__name__)

# Track instances that have emitted deprecation warnings
_warned_instance_ids: WeakValueDictionary[int, Any] = WeakValueDictionary()


def _text_part(part: Any) -> str | None:
    """Read the text parts used both for inspection and for replacement."""
    kind = part.get("type") if isinstance(part, dict) else getattr(part, "type", None)
    if kind not in _TEXT_CONTENT_TYPES:
        return None
    text = part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
    return text if isinstance(text, str) else None


def _warn_llm_response_deprecation(instance: Any) -> None:
    """Emit deprecation warning for llm_response access.

    Args:
        instance: The GuardrailsResponse instance.
    """
    instance_id = id(instance)
    if instance_id not in _warned_instance_ids:
        warnings.warn(
            "Accessing 'llm_response' is deprecated. "
            "Access response attributes directly instead (e.g., use 'response.output_text' "
            "instead of 'response.llm_response.output_text'). "
            "The 'llm_response' attribute will be removed in future versions.",
            DeprecationWarning,
            stacklevel=3,
        )
        _warned_instance_ids[instance_id] = instance


# Type alias for OpenAI response types
OpenAIResponseType = Union[Completion, ChatCompletion, ChatCompletionChunk, Response]  # noqa: UP007

# Text content types recognized in message content parts
_TEXT_CONTENT_TYPES: Final[set[str]] = {"text", "input_text", "output_text"}


@dataclass(frozen=True, slots=True)
class GuardrailResults:
    """Organized guardrail results by pipeline stage."""

    preflight: list[GuardrailResult]
    input: list[GuardrailResult]
    output: list[GuardrailResult]

    @property
    def all_results(self) -> list[GuardrailResult]:
        """Get all guardrail results combined."""
        return self.preflight + self.input + self.output

    @property
    def tripwires_triggered(self) -> bool:
        """Check if any guardrails triggered tripwires."""
        return any(r.tripwire_triggered for r in self.all_results)

    @property
    def triggered_results(self) -> list[GuardrailResult]:
        """Get only the guardrail results that triggered tripwires."""
        return [r for r in self.all_results if r.tripwire_triggered]

    @property
    def total_token_usage(self) -> dict[str, Any]:
        """Aggregate token usage across all LLM-based guardrails.

        Sums prompt_tokens, completion_tokens, and total_tokens from all
        guardrail results that include token_usage in their info dict.
        Non-LLM guardrails (which don't have token_usage) are skipped.

        Returns:
            Dictionary with:
            - prompt_tokens: Sum of all prompt tokens (or None if no data)
            - completion_tokens: Sum of all completion tokens (or None if no data)
            - total_tokens: Sum of all total tokens (or None if no data)
        """
        infos = (result.info for result in self.all_results)
        return aggregate_token_usage_from_infos(infos)


@dataclass(frozen=True, slots=True, weakref_slot=True)
class GuardrailsResponse:
    """OpenAI response with guardrail results.

    Access OpenAI response attributes directly:
        response.output_text
        response.choices[0].message.content

    Access guardrail results:
        response.guardrail_results.preflight
        response.guardrail_results.input
        response.guardrail_results.output
    """

    _llm_response: OpenAIResponseType
    guardrail_results: GuardrailResults

    def __init__(
        self,
        llm_response: OpenAIResponseType | None = None,
        guardrail_results: GuardrailResults | None = None,
        *,
        _llm_response: OpenAIResponseType | None = None,
    ) -> None:
        """Initialize GuardrailsResponse.

        Args:
            llm_response: OpenAI response object.
            guardrail_results: Guardrail results.
            _llm_response: OpenAI response object (keyword-only alias).

        Raises:
            TypeError: If arguments are invalid.
        """
        if llm_response is not None and _llm_response is not None:
            msg = "Cannot specify both 'llm_response' and '_llm_response'"
            raise TypeError(msg)

        if llm_response is None and _llm_response is None:
            msg = "Must specify either 'llm_response' or '_llm_response'"
            raise TypeError(msg)

        if guardrail_results is None:
            msg = "Missing required argument: 'guardrail_results'"
            raise TypeError(msg)

        response_obj = llm_response if llm_response is not None else _llm_response

        object.__setattr__(self, "_llm_response", response_obj)
        object.__setattr__(self, "guardrail_results", guardrail_results)

    @property
    def llm_response(self) -> OpenAIResponseType:
        """Access underlying OpenAI response (deprecated).

        Returns:
            OpenAI response object.
        """
        _warn_llm_response_deprecation(self)
        return self._llm_response

    def __getattr__(self, name: str) -> Any:
        """Delegate attribute access to underlying OpenAI response.

        Args:
            name: Attribute name.

        Returns:
            Attribute value from OpenAI response.

        Raises:
            AttributeError: If attribute doesn't exist.
        """
        return getattr(self._llm_response, name)

    def __dir__(self) -> list[str]:
        """List all available attributes including delegated ones.

        Returns:
            Sorted list of attribute names.
        """
        own_attrs = set(object.__dir__(self))
        delegated_attrs = set(dir(self._llm_response))
        return sorted(own_attrs | delegated_attrs)


class GuardrailsBaseClient:
    """Base class with shared functionality for guardrails clients."""

    def _extract_latest_user_message(self, messages: list[Any]) -> tuple[str, int]:
        """Extract the latest user message text and its index from a list of message-like items.

        Supports both dict-based messages (OpenAI) and object models with
        role/content attributes. Handles Responses API content-part format.

        Returns:
            Tuple of (message_text, message_index). Index is -1 if no user message found.
        """

        def _get_attr(obj, key: str):
            if isinstance(obj, dict):
                return obj.get(key)
            return getattr(obj, key, None)

        def _content_to_text(content) -> str:
            # String content
            if isinstance(content, str):
                return content.strip()
            # List of content parts (Responses API)
            if isinstance(content, list):
                return " ".join(value for part in content if (value := _text_part(part)) is not None).strip()
            return ""

        for i in range(len(messages) - 1, -1, -1):
            message = messages[i]
            role = _get_attr(message, "role")
            if role == "user":
                content = _get_attr(message, "content")
                message_text = _content_to_text(content)
                return message_text, i

        return "", -1

    def _create_guardrails_response(
        self,
        llm_response: OpenAIResponseType,
        preflight_results: list[GuardrailResult],
        input_results: list[GuardrailResult],
        output_results: list[GuardrailResult],
    ) -> GuardrailsResponse:
        """Create a GuardrailsResponse with organized results."""
        guardrail_results = GuardrailResults(
            preflight=preflight_results,
            input=input_results,
            output=output_results,
        )
        return GuardrailsResponse(
            _llm_response=llm_response,
            guardrail_results=guardrail_results,
        )

    def _setup_guardrails(self, config: str | Path | dict[str, Any], context: Any | None = None) -> None:
        """Setup guardrail infrastructure."""
        self.pipeline = load_pipeline_bundles(config)
        self.guardrails = self._instantiate_all_guardrails()
        self.context = self._create_default_context() if context is None else context
        self._validate_context(self.context)

    @overload
    def _apply_preflight_modifications(self, data: str, preflight_results: list[GuardrailResult]) -> str: ...

    @overload
    def _apply_preflight_modifications(self, data: list[Any], preflight_results: list[GuardrailResult]) -> list[Any]: ...

    def _apply_preflight_modifications(self, data: list[Any] | str, preflight_results: list[GuardrailResult]) -> list[Any] | str:
        """Apply pre-flight modifications to messages or text.

        Args:
            data: Either a list of messages or a text string
            preflight_results: Results from pre-flight guardrails

        Returns:
            Modified data with PII masking applied if PII was detected
        """
        pii_results = [r.info for r in preflight_results if r.info.get("guardrail_name") == "Contains PII" and r.info.get("pii_detected")]
        if not pii_results:
            return data

        if isinstance(data, str):
            return self._mask_preflight_text(data, pii_results)

        text, user_idx = self._extract_latest_user_message(data)
        if user_idx == -1 or not text:
            return data
        message = data[user_idx]
        content = message.get("content") if isinstance(message, dict) else getattr(message, "content", None)
        if isinstance(content, str):
            checked = self._mask_preflight_text(text, pii_results)
            return self._update_message_content(data, user_idx, checked)
        if isinstance(content, list):
            from .checks.text.pii import _normalize_unicode

            # Preflight joins text parts with spaces and strips the result.
            # Project spans back to each part, including cross-part IDs.
            detection = self._combined_pii_detection(text, pii_results)
            parts = [(i, value) for i, part in enumerate(content) if (value := _text_part(part)) is not None]
            joined = " ".join(value for _, value in parts)
            offset = -len(_normalize_unicode(joined[: len(joined) - len(joined.lstrip())]))
            modified = content.copy()
            for i, value in parts:
                # Joining parts can also hide a part-local match, e.g. when
                # unrelated digits precede a card. Merge both sets of spans
                # on the original part before applying any replacements.
                local = self._combined_pii_detection(value, pii_results) if value and value != text else None
                masked = detection.mask(value, offset, local=local)
                offset += len(_normalize_unicode(value)) + 1
                if masked != value:
                    part = content[i]
                    if isinstance(part, dict):
                        modified[i] = {**part, "text": masked}
                    else:
                        modified[i] = copy.copy(part)
                        modified[i].text = masked
            return self._update_message_content(data, user_idx, modified)
        return data

    def _mask_preflight_text(self, text: str, results: list[dict[str, Any]]) -> str:
        if len(results) == 1:
            checked = results[0].get("checked_text")
            return checked if isinstance(checked, str) else text
        return self._combined_pii_detection(text, results).mask(text)

    @staticmethod
    def _combined_pii_detection(text: str, results: list[dict[str, Any]]) -> PiiDetectionResult:
        """Reconstruct joint spans on the original input with per-entity encoding settings."""
        from .checks.text.pii import _detect_pii

        entities: set[str] = set()
        encoded: set[str] = set()
        for info in results:
            detected = info["detected_entities"]
            entities.update(detected)
            if info.get("detect_encoded_pii"):
                encoded.update(detected)
        return _detect_pii(text, sorted(entities), sorted(encoded) if encoded else None)

    def _update_message_content(self, data: list[Any], user_idx: int, new_content: Any) -> list[Any]:
        """Update message content at the specified index.

        Args:
            data: Message list
            user_idx: Index of message to update
            new_content: New content value

        Returns:
            Modified message list or original if update fails
        """
        modified_messages = data.copy()
        try:
            if isinstance(modified_messages[user_idx], dict):
                modified_messages[user_idx] = {
                    **modified_messages[user_idx],
                    "content": new_content,
                }
            else:
                modified_messages[user_idx] = copy.copy(data[user_idx])
                modified_messages[user_idx].content = new_content
        except Exception:
            return data
        return modified_messages

    def _instantiate_all_guardrails(self) -> dict[str, list[Any]]:
        """Instantiate guardrails for all stages."""
        from .registry import default_spec_registry
        from .runtime import instantiate_guardrails

        guardrails = {}
        for stage_name in ["pre_flight", "input", "output"]:
            stage = getattr(self.pipeline, stage_name)
            guardrails[stage_name] = instantiate_guardrails(stage, default_spec_registry) if stage else []
        return guardrails

    def _normalize_conversation(self, payload: Any) -> list[dict[str, Any]]:
        """Normalize arbitrary conversation payloads."""
        return normalize_conversation(payload)

    def _conversation_with_response(
        self,
        conversation: list[dict[str, Any]],
        response: Any,
    ) -> list[dict[str, Any]]:
        """Append the assistant response to a normalized conversation."""
        return append_assistant_response(conversation, response)

    def _validate_context(self, context: Any) -> None:
        """Validate context against all guardrails."""
        for stage_guardrails in self.guardrails.values():
            for guardrail in stage_guardrails:
                validate_guardrail_context(guardrail, context)

    def _extract_response_text(self, response: Any) -> str:
        """Extract text content from various response types."""
        choice0 = response.choices[0] if getattr(response, "choices", None) else None
        candidates: tuple[str | None, ...] = (
            getattr(getattr(choice0, "delta", None), "content", None),
            getattr(getattr(choice0, "message", None), "content", None),
            getattr(response, "output_text", None),
            # Responses also uses string deltas for tool arguments, reasoning, and refusals.
            getattr(response, "delta", None) if getattr(response, "type", None) == "response.output_text.delta" else None,
        )
        for value in candidates:
            if isinstance(value, str):
                return value or ""
        return ""

    def _create_default_context(self) -> GuardrailLLMContextProto:
        """Create default context with guardrail_llm client.

        This method checks for existing ContextVars context first.
        If none exists, it creates a default context using the main client.
        """
        # Check if there's a context set via ContextVars
        if has_context():
            from .context import get_context

            context = get_context()
            if context and hasattr(context, "guardrail_llm"):
                # Use the context's guardrail_llm
                # ContextVars also accepts the released frozen GuardrailsContext.
                # Checks only read it; preserve the public protocol's writable field.
                return cast(GuardrailLLMContextProto, context)

        # Fall back to using the main client (self) for guardrails
        # Note: This will be overridden by subclasses to provide the correct type
        raise NotImplementedError("Subclasses must implement _create_default_context")

    def _override_resources(self) -> None:
        """Install resources supplied by the concrete client."""
        raise NotImplementedError("Subclasses must implement _override_resources")

    def _initialize_client(self, config: str | Path | dict[str, Any], openai_kwargs: dict[str, Any], client_class: type) -> None:
        """Initialize client with common setup.

        Args:
            config: Pipeline configuration
            openai_kwargs: OpenAI client arguments
            client_class: The OpenAI client class to instantiate for resources
        """
        # Create a separate OpenAI client instance for resource access
        # This avoids circular reference issues when overriding OpenAI's resource properties
        # Note: This is NOT used for LLM calls or guardrails - it's just for resource access
        self._resource_client = client_class(**openai_kwargs)

        # Setup guardrails after OpenAI initialization
        # Check for existing ContextVars context, otherwise use default
        self._setup_guardrails(config, None)

        # Override chat and responses after parent initialization
        self._override_resources()
