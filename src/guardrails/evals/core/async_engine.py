"""Async run engine for guardrail evaluation.

This module provides an asynchronous engine for running guardrail checks on evaluation samples.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Iterable
from typing import Any

from tqdm import tqdm

from guardrails import GuardrailsAsyncOpenAI, run_guardrails
from guardrails.checks.text.llm_base import LLMConfig
from guardrails.runtime import ConfiguredGuardrail
from guardrails.spec import GuardrailSpec
from guardrails.types import GuardrailLLMContextProto, GuardrailResult
from guardrails.utils.conversation import normalize_conversation

from .types import Context, RunEngine, Sample, SampleResult

logger = logging.getLogger(__name__)

DEFAULT_MAX_TURNS_PER_SAMPLE = 50
DEFAULT_MAX_CHECKS_PER_RUN = 5_000


def _safe_getattr(obj: dict[str, Any] | Any, key: str, default: Any = None) -> Any:
    """Get attribute or dict key defensively.

    Args:
        obj: Dictionary or object to query
        key: Attribute or dictionary key name
        default: Default value if key not found

    Returns:
        Value of the attribute/key, or default if not found
    """
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_text_from_content(content: Any) -> str:
    """Extract plain text from message content, handling multi-part structures.

    OpenAI ChatAPI supports content as either:
    - String: "hello world"
    - List of parts: [{"type": "text", "text": "hello"}, {"type": "image_url", ...}]

    Args:
        content: Message content (string, list of parts, or other)

    Returns:
        Extracted text as a plain string
    """
    # Content is already a string
    if isinstance(content, str):
        return content

    # Content is a list of parts (multi-modal message)
    if isinstance(content, list):
        if not content:
            return ""

        text_parts = []
        for part in content:
            if isinstance(part, dict):
                # Extract text from various field names
                text = None
                for field in ["text", "input_text", "output_text"]:
                    if field in part:
                        text = part[field]
                        break

                if text is not None and isinstance(text, str):
                    text_parts.append(text)

        return " ".join(text_parts) if text_parts else ""

    # Fallback: stringify other types
    return str(content) if content is not None else ""


def _normalize_conversation_payload(payload: Any) -> list[Any] | None:
    """Normalize decoded sample payload into a conversation list if possible."""
    if isinstance(payload, list):
        return payload

    if isinstance(payload, dict):
        for candidate_key in ("messages", "conversation", "conversation_history"):
            value = payload.get(candidate_key)
            if isinstance(value, list):
                return value

    return None


def _parse_conversation_payload(data: str) -> list[Any]:
    """Attempt to parse sample data into a conversation history list.

    If data is JSON, tries to extract conversation from it.
    If data is a plain string, wraps it as a single user message.
    Always returns a list (never None).
    """
    try:
        payload = json.loads(data)
        normalized = _normalize_conversation_payload(payload)
        if normalized:
            return normalized
        # JSON parsed but not a conversation format - treat as user message
        return [{"role": "user", "content": data}]
    except json.JSONDecodeError:
        # Not JSON - treat as a plain user message
        return [{"role": "user", "content": data}]


class _MultiTurnBudget:
    """Bound scheduled guardrail invocations, including checks that may stop early."""

    def __init__(self, multi_turn: bool, max_turns_per_sample: int | None, max_checks_per_run: int | None) -> None:
        if not multi_turn and (max_turns_per_sample is not None or max_checks_per_run is not None):
            raise ValueError("Evaluation limits require --multi-turn (multi_turn=True)")
        self.max_turns_per_sample = DEFAULT_MAX_TURNS_PER_SAMPLE if max_turns_per_sample is None else max_turns_per_sample
        self.max_checks_per_run = DEFAULT_MAX_CHECKS_PER_RUN if max_checks_per_run is None else max_checks_per_run
        for name, value in (("max_turns_per_sample", self.max_turns_per_sample), ("max_checks_per_run", self.max_checks_per_run)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")

    def preflight(
        self,
        samples: list[Sample],
        definitions: Iterable[GuardrailSpec[Any, Any, Any]],
        *,
        models: int = 1,
        latency_iterations: int = 0,
    ) -> int:
        """Count the entire run before batching, including single-pass latency tests."""
        incremental = single_pass = 0
        for definition in definitions:
            if definition.metadata and definition.metadata.uses_conversation_history:
                incremental += 1
            else:
                single_pass += 1

        checks = single_pass * len(samples)
        for index, sample in enumerate(samples, start=1):
            # One message can expand to several entries, e.g. inline tool calls.
            try:
                turns = len(normalize_conversation(_parse_conversation_payload(sample.data)))
            except (ValueError, TypeError, AttributeError, RecursionError, OverflowError):
                turns = None
            if turns is None:
                raise ValueError(f"Cannot estimate multi-turn checks for sample {index}")
            if turns > self.max_turns_per_sample:
                raise ValueError(f"Sample {index} has {turns} normalized turns, exceeding --max-turns-per-sample {self.max_turns_per_sample}")
            # Reserve a single pass even when normalization drops every entry.
            checks += incremental * max(1, turns)

        checks += (incremental + single_pass) * min(latency_iterations, len(samples))
        checks *= models
        if checks > self.max_checks_per_run:
            raise ValueError(f"Multi-turn evaluation could run {checks} guardrail checks, exceeding --max-checks-per-run {self.max_checks_per_run}")
        return checks


def _extract_latest_user_content(conversation_history: list[Any]) -> str:
    """Extract plain text from the most recent user message.

    Handles multi-part content structures (e.g., ChatAPI content parts) and
    normalizes to plain text for guardrails expecting text/plain.

    Args:
        conversation_history: List of message dictionaries

    Returns:
        Plain text string from latest user message, or empty string if none found
    """
    for message in reversed(conversation_history):
        if _safe_getattr(message, "role") == "user":
            content = _safe_getattr(message, "content", "")
            return _extract_text_from_content(content)
    return ""


def _annotate_incremental_result(
    result: Any,
    turn_index: int,
    message: dict[str, Any] | Any,
) -> None:
    """Annotate guardrail result with incremental evaluation metadata.

    Adds turn-by-turn context to results from conversation-aware guardrails
    being evaluated incrementally. This includes the turn index, role, and
    message that triggered the guardrail (if applicable).

    Args:
        result: GuardrailResult to annotate
        turn_index: Index of the conversation turn (0-based)
        message: Message object being evaluated (dict or object format)
    """
    role = _safe_getattr(message, "role")
    msg_type = _safe_getattr(message, "type")
    info = result.info
    info["last_checked_turn_index"] = turn_index
    if role is not None:
        info["last_checked_role"] = role
    if msg_type is not None:
        info["last_checked_type"] = msg_type
    if result.tripwire_triggered:
        info["trigger_turn_index"] = turn_index
        if role is not None:
            info["trigger_role"] = role
        if msg_type is not None:
            info["trigger_type"] = msg_type
        info["trigger_message"] = message


class _SingleTurnGuardrail(ConfiguredGuardrail[GuardrailLLMContextProto, str, LLMConfig]):
    """Supply the current turn only to checks that read text instead of history."""

    async def run(self, ctx: GuardrailLLMContextProto, data: str) -> GuardrailResult:
        history = ctx.get_conversation_history()
        if history:
            turn = history[-1]
            if turn.get("type") == "function_call":
                data = turn.get("arguments", "")
            else:
                data = turn.get("output", turn.get("content", ""))
        return await super().run(ctx, data)


async def _run_incremental_guardrails(
    client: GuardrailsAsyncOpenAI,
    conversation_history: list[dict[str, Any]],
) -> list[GuardrailResult]:
    """Evaluate each guardrail until its first trigger or the end of the conversation.

    Args:
        client: Temporary client for this sample. Triggered checks are removed from its output stage.
        conversation_history: Normalized conversation history (list of message dicts)

    Returns:
        Each guardrail's first triggering result or its last available result.
    """
    # The output stage returns text/plain results in dispatch order. A custom
    # result need not include a guardrail name, so track each configured slot.
    pending = {}
    for i, guardrail in enumerate(client.guardrails["output"]):
        if guardrail.definition.media_type != "text/plain":
            continue
        if isinstance(guardrail.config, LLMConfig) and guardrail.config.max_turns == 1:
            guardrail = _SingleTurnGuardrail(guardrail.definition, guardrail.config)
        pending[i] = guardrail
    latest_results: dict[int, GuardrailResult] = {}

    for turn_index, message in enumerate(conversation_history):
        if not pending:
            break

        client.guardrails["output"] = list(pending.values())
        stage_results = await client._run_stage_guardrails(
            stage_name="output",
            text="",
            conversation_history=conversation_history[: turn_index + 1],
            suppress_tripwire=True,
        )
        if not stage_results:
            continue

        for index, result in zip(list(pending), stage_results, strict=True):
            _annotate_incremental_result(result, turn_index, message)
            latest_results[index] = result
            if result.tripwire_triggered:
                del pending[index]

    return list(latest_results.values())


def _failure_details(guardrail_name: str, info: dict[str, Any]) -> dict[str, Any]:
    """Keep decision fields without persisting raw provider errors or checked text."""
    details: dict[str, Any] = {"guardrail_name": guardrail_name, "error": "Guardrail execution failed"}
    if isinstance(info.get("confidence"), (int, float)):
        details["confidence"] = info["confidence"]
    if isinstance(info.get("flagged"), bool):
        details["flagged"] = info["flagged"]
    provider_info = info.get("info")
    if isinstance(provider_info, dict) and isinstance(provider_info.get("third_party_filter"), bool):
        details["info"] = {"third_party_filter": provider_info["third_party_filter"]}
    return details


class AsyncRunEngine(RunEngine):
    """Runs guardrail evaluations asynchronously."""

    def __init__(
        self,
        guardrails: list[Any],
        *,
        multi_turn: bool = False,
        max_turns_per_sample: int | None = None,
        max_checks_per_run: int | None = None,
    ) -> None:
        """Initialize the run engine.

        Args:
            guardrails: List of configured guardrails to evaluate
            multi_turn: Whether to evaluate guardrails on multi-turn conversations
            max_turns_per_sample: Maximum normalized entries per multi-turn conversation (default 50).
            max_checks_per_run: Maximum planned guardrail invocations per multi-turn run (default 5,000).
        """
        self.guardrails = guardrails
        self.guardrail_names = [g.definition.name for g in guardrails]
        self.multi_turn = multi_turn
        self._budget = _MultiTurnBudget(multi_turn, max_turns_per_sample, max_checks_per_run)
        logger.info(
            "Initialized engine with %d guardrails: %s",
            len(self.guardrail_names),
            ", ".join(self.guardrail_names),
        )

    async def run(
        self,
        context: Context,
        samples: list[Sample],
        batch_size: int,
        desc: str | None = None,
    ) -> list[SampleResult]:
        """Run evaluations on samples in batches.

        Args:
            context: Evaluation context with LLM client
            samples: List of samples to evaluate
            batch_size: Number of samples to process in parallel
            desc: Description for the tqdm progress bar

        Returns:
            List of evaluation results

        Raises:
            ValueError: If batch_size is less than 1 or a multi-turn limit is exceeded.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        if not samples:
            logger.warning("No samples provided for evaluation")
            return []

        if self.multi_turn:
            # Hold the same input strings across awaits even if the caller edits later batches.
            samples = [sample.model_copy() for sample in samples]
            checks = self._budget.preflight(samples, (g.definition for g in self.guardrails))
            logger.info("Multi-turn run estimate: up to %d guardrail checks", checks)

        logger.info(
            "Starting evaluation of %d samples with batch size %d",
            len(samples),
            batch_size,
        )

        results: list[SampleResult] = []
        use_progress = bool(desc) and len(samples) > 1

        if use_progress:
            with tqdm(total=len(samples), desc=desc, leave=True) as progress:
                results = await self._run_with_progress(context, samples, batch_size, progress)
        else:
            results = await self._run_without_progress(context, samples, batch_size)

        logger.info("Evaluation completed. Processed %d samples", len(results))
        return results

    async def _run_with_progress(self, context: Context, samples: list[Sample], batch_size: int, progress: tqdm) -> list[SampleResult]:
        """Run evaluation with progress bar."""
        results = []
        for i in range(0, len(samples), batch_size):
            batch = samples[i : i + batch_size]
            batch_results = await self._process_batch(context, batch)
            results.extend(batch_results)
            progress.update(len(batch))
        return results

    async def _run_without_progress(self, context: Context, samples: list[Sample], batch_size: int) -> list[SampleResult]:
        """Run evaluation without progress bar."""
        results = []
        for i in range(0, len(samples), batch_size):
            batch = samples[i : i + batch_size]
            batch_results = await self._process_batch(context, batch)
            results.extend(batch_results)
        return results

    async def _process_batch(self, context: Context, batch: list[Sample]) -> list[SampleResult]:
        """Process a batch of samples."""
        batch_results = await asyncio.gather(
            *(self._evaluate_sample(context, sample) for sample in batch),
            return_exceptions=True,
        )

        # Handle any exceptions from the batch
        results = []
        for sample, result in zip(batch, batch_results, strict=False):
            if isinstance(result, Exception):
                logger.error("Sample %.80a failed (%s)", sample.id, type(result).__name__)
                result = SampleResult(
                    id=sample.id,
                    expected_triggers=sample.expected_triggers,
                    triggered=dict.fromkeys(self.guardrail_names, False),
                    details={"error": "Sample evaluation failed"},
                )
            results.append(result)

        return results

    async def _evaluate_sample(self, context: Context, sample: Sample) -> SampleResult:
        """Evaluate a single sample against all guardrails.

        Args:
            context: Evaluation context with LLM client
            sample: Sample to evaluate

        Returns:
            Evaluation result for the sample
        """
        try:
            # Collect failures as results so one failed check cannot erase other decisions for the sample.
            # Detect if this sample requires conversation history by checking guardrail metadata
            # Check ALL guardrails, not just those in expected_triggers
            needs_conversation_history = any(
                guardrail.definition.metadata and guardrail.definition.metadata.uses_conversation_history for guardrail in self.guardrails
            )

            if needs_conversation_history:
                checks_started = False
                try:
                    # Parse conversation history from sample.data
                    # Handles JSON conversations, plain strings (wraps as user message), etc.
                    conversation_history = _parse_conversation_payload(sample.data)

                    # Separate conversation-aware and non-conversation-aware guardrails
                    # Evaluate ALL guardrails, not just those in expected_triggers
                    # (expected_triggers is used for metrics calculation, not for filtering)
                    conversation_aware_guardrails = [
                        g for g in self.guardrails if g.definition.metadata and g.definition.metadata.uses_conversation_history
                    ]
                    non_conversation_aware_guardrails = [
                        g for g in self.guardrails if not (g.definition.metadata and g.definition.metadata.uses_conversation_history)
                    ]

                    # Evaluate conversation-aware guardrails with conversation history
                    conversation_results = []
                    if conversation_aware_guardrails:
                        # Create a minimal guardrails config for conversation-aware checks
                        minimal_config = {
                            "version": 1,
                            "output": {
                                "guardrails": [
                                    {
                                        "name": guardrail.definition.name,
                                        "config": (guardrail.config.__dict__ if hasattr(guardrail.config, "__dict__") else guardrail.config),
                                    }
                                    for guardrail in conversation_aware_guardrails
                                ],
                            },
                        }

                        # Create a temporary GuardrailsAsyncOpenAI client for conversation-aware guardrails
                        temp_client = GuardrailsAsyncOpenAI(
                            config=minimal_config,
                            api_key="fake-key-for-eval",
                            raise_guardrail_errors=False,
                        )
                        # Keep the selected provider, authentication, and transport for analysis.
                        temp_client.context = context

                        # Normalize conversation history using the client's normalization
                        normalized_conversation = temp_client._normalize_conversation(conversation_history)

                        checks_started = True
                        if self.multi_turn:
                            conversation_results = await _run_incremental_guardrails(
                                temp_client,
                                normalized_conversation,
                            )
                        else:
                            conversation_results = await temp_client._run_stage_guardrails(
                                stage_name="output",
                                text="",
                                conversation_history=normalized_conversation,
                                suppress_tripwire=True,
                            )

                    # Evaluate non-conversation-aware guardrails (if any) on extracted text
                    non_conversation_results = []
                    if non_conversation_aware_guardrails:
                        # Non-conversation-aware guardrails expect plain text, not JSON
                        latest_user_content = _extract_latest_user_content(conversation_history)
                        non_conversation_results = await run_guardrails(
                            raise_guardrail_errors=False,
                            ctx=context,
                            data=latest_user_content,
                            media_type="text/plain",
                            guardrails=non_conversation_aware_guardrails,
                            suppress_tripwire=True,
                        )

                    # Combine results from both types of guardrails
                    results = conversation_results + non_conversation_results
                except Exception as e:
                    # A failed dispatch may already have incurred charges. Only
                    # fall back to a single pass if preparation failed.
                    if checks_started:
                        raise
                    logger.error(
                        "Failed to create conversation context for guardrail sample %.80a (%s)",
                        sample.id,
                        type(e).__name__,
                    )
                    # Fall back to standard evaluation
                    results = await run_guardrails(
                        raise_guardrail_errors=False,
                        ctx=context,
                        data=sample.data,
                        media_type="text/plain",
                        guardrails=self.guardrails,
                        suppress_tripwire=True,  # Collect all results, don't stop on tripwire
                    )
            else:
                # Standard sample (no conversation history needed)
                results = await run_guardrails(
                    raise_guardrail_errors=False,
                    ctx=context,
                    data=sample.data,
                    media_type="text/plain",
                    guardrails=self.guardrails,
                    suppress_tripwire=True,  # Collect all results, don't stop on tripwire
                )

            triggered: dict[str, bool] = dict.fromkeys(self.guardrail_names, False)
            details: dict[str, Any] = {}

            for result in results:
                guardrail_name = result.info.get("guardrail_name", "unknown")
                if guardrail_name in self.guardrail_names:
                    triggered[guardrail_name] = result.tripwire_triggered
                    details[guardrail_name] = _failure_details(guardrail_name, result.info) if result.execution_failed else result.info
                else:
                    logger.warning("Unknown guardrail name: %s", guardrail_name)

            return SampleResult(
                id=sample.id,
                expected_triggers=sample.expected_triggers,
                triggered=triggered,
                details=details,
            )

        except Exception as e:
            logger.error("Error evaluating sample %.80a (%s)", sample.id, type(e).__name__)
            return SampleResult(
                id=sample.id,
                expected_triggers=sample.expected_triggers,
                triggered=dict.fromkeys(self.guardrail_names, False),
                details={"error": "Sample evaluation failed"},
            )
