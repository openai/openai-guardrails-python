"""Unit tests for guardrail evaluation utilities."""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from guardrails import GuardrailsAsyncOpenAI
from guardrails.checks.text import llm_base
from guardrails.evals.core.types import Sample
from guardrails.evals.guardrail_evals import GuardrailEval, main


def _build_samples(count: int) -> list[Sample]:
    """Build synthetic samples for chunking tests.

    Args:
        count: Number of synthetic samples to build.

    Returns:
        List of Sample instances configured for evaluation.
    """
    return [Sample(id=f"sample-{idx}", data=f"payload-{idx}", expected_triggers={"g": bool(idx % 2)}) for idx in range(count)]


def test_multi_turn_limits_must_be_positive_and_explicit(tmp_path: Path) -> None:
    config, dataset = tmp_path / "config.json", tmp_path / "data.jsonl"
    config.touch()
    dataset.touch()
    with pytest.raises(ValueError, match="require --multi-turn"):
        GuardrailEval(config, dataset, max_checks_per_run=1)
    with pytest.raises(ValueError, match="positive integer"):
        GuardrailEval(config, dataset, multi_turn=True, max_turns_per_sample=0)
    with pytest.raises(ValueError, match="positive integer"):
        GuardrailEval(config, dataset, multi_turn=True, max_checks_per_run=-1)


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "expected"), [("evaluate", 8), ("benchmark", 18)])
async def test_multi_turn_preflight_covers_entire_run_before_clients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, expected: int
) -> None:
    config, dataset = tmp_path / "config.json", tmp_path / "data.jsonl"
    check = {"name": "Jailbreak", "config": {"model": "test"}}
    pipeline = {"version": 1, "input": {"guardrails": [check]}, "output": {"guardrails": [check, {"name": "Moderation", "config": {}}]}}
    config.write_text(json.dumps(pipeline))
    samples = _build_samples(2)
    samples[0].data = json.dumps(["a", "b"])
    dataset.write_text("\n".join(s.model_dump_json() for s in samples))

    # Three prefixes per conversation-aware check, two plain-text checks.
    # Benchmark only uses output and adds two single-pass latency samples per model.
    runner = GuardrailEval(
        config,
        dataset,
        output_dir=tmp_path / "results",
        mode=mode,
        stages=["output", "input"],
        multi_turn=True,
        models=["one", "two"],
        benchmark_chunk_size=1,
        max_checks_per_run=expected - 1,
    )
    create_context = Mock()
    monkeypatch.setattr(runner, "_create_context", create_context)
    with pytest.raises(ValueError, match=rf"{expected} guardrail checks"):
        await runner.run()
    create_context.assert_not_called()
    assert not runner.output_dir.exists()


def test_cli_limits_are_explicit_and_single_pass_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    config, dataset = tmp_path / "config.json", tmp_path / "data.jsonl"
    check = {"name": "Jailbreak", "config": {"model": "test"}}
    config.write_text(json.dumps({"version": 1, "input": {"guardrails": [check]}}))
    sample = Sample(id="private-id", data=json.dumps(["private-text"] * 51), expected_triggers={"Jailbreak": False})
    dataset.write_text(sample.model_dump_json())
    dispatch = AsyncMock(return_value=[])
    monkeypatch.setattr(GuardrailsAsyncOpenAI, "_run_stage_guardrails", dispatch)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    args = ["guardrails-evals", "--config-path", str(config), "--dataset-path", str(dataset), "--output-dir", str(tmp_path / "results")]
    monkeypatch.setattr(sys, "argv", [*args, "--multi-turn"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    output = capsys.readouterr().out
    assert "--max-turns-per-sample 50" in output
    assert "private-" not in output + caplog.text
    dispatch.assert_not_awaited()

    monkeypatch.setattr(sys, "argv", [*args, "--multi-turn", "--max-turns-per-sample", "51", "--max-checks-per-run", "51"])
    main()
    assert dispatch.await_count == 51
    assert "up to 51 guardrail checks" in caplog.text
    dispatch.reset_mock()
    monkeypatch.setattr(sys, "argv", args)
    main()
    dispatch.assert_awaited_once()


def test_multi_turn_metrics_are_independent_of_other_guardrails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each check stops at its own first hit, even when another check fires earlier."""
    config, dataset = tmp_path / "config.json", tmp_path / "data.jsonl"
    jailbreak = {"name": "Jailbreak", "config": {"model": "MARK_A"}}
    nsfw = {"name": "NSFW Text", "config": {"model": "MARK_B"}}

    def sample(sample_id: str, first: str, last: str, *, expect_jailbreak: bool, expect_nsfw: bool) -> str:
        messages = [{"role": "user", "content": first}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": last}]
        labels = {"Jailbreak": expect_jailbreak, "NSFW Text": expect_nsfw}
        return Sample(id=sample_id, data=json.dumps(messages), expected_triggers=labels).model_dump_json()

    samples = [
        sample("c1", "hello MARK_A", "now MARK_B", expect_jailbreak=True, expect_nsfw=True),
        sample("c2", "hi MARK_B", "bye", expect_jailbreak=False, expect_nsfw=True),
        sample("c3", "harmless MARK_B", "thanks", expect_jailbreak=False, expect_nsfw=False),
        sample("c4", "hello", "thanks", expect_jailbreak=False, expect_nsfw=False),
    ]
    dataset.write_text("\n".join(samples))
    calls: Counter[str] = Counter()

    async def classify(*, model: str, messages: list[dict[str, str]], **kwargs: Any) -> SimpleNamespace:
        calls[model] += 1
        hit = model in messages[-1]["content"]
        body = json.dumps({"flagged": hit, "confidence": 0.95 if hit else 0.05, "reason": "stub"})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=body))], usage=None)

    monkeypatch.setattr(llm_base, "_request_chat_completion", classify)
    args = ["guardrails-evals", "--config-path", str(config), "--dataset-path", str(dataset), "--multi-turn"]
    for name, checks in (("alone", [nsfw]), ("together", [jailbreak, nsfw])):
        calls.clear()
        config.write_text(json.dumps({"version": 1, "output": {"guardrails": checks}}))
        output = tmp_path / name
        monkeypatch.setattr(sys, "argv", [*args, "--output-dir", str(output)])
        main()
        metrics = json.loads(next(output.glob("*/eval_metrics.json")).read_text())["output"]["NSFW Text"]
        assert metrics["precision"] == pytest.approx(2 / 3)
        assert metrics["recall"] == 1.0
        assert calls["MARK_B"] == 3 + 1 + 1 + 3

    assert calls["MARK_A"] == 1 + 3 + 3 + 3
    rows = next((tmp_path / "together").glob("*/eval_results_output.jsonl")).read_text().splitlines()
    details = {result["id"]: result["details"] for result in map(json.loads, rows)}
    assert details["c1"]["Jailbreak"]["trigger_turn_index"] == 0
    assert details["c1"]["NSFW Text"]["trigger_turn_index"] == 2
    assert details["c2"]["Jailbreak"]["last_checked_turn_index"] == 2


def test_multi_turn_with_one_turn_window_classifies_only_the_current_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A one-turn check receives each message and tool payload even after a peer triggers."""
    checks = [
        {"name": "Jailbreak", "config": {"model": "early"}},
        {"name": "Custom Prompt Check", "config": {"model": "late", "max_turns": 1, "system_prompt_details": "Flag the word orchid."}},
    ]
    turns = [
        {"role": "user", "content": "MARK_A"},
        {"role": "assistant", "content": "Looking up", "tool_calls": [{"id": "call", "function": {"name": "lookup", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call", "content": "done"},
        {"role": "user", "content": [{"type": "input_text", "text": "orchid"}]},
    ]
    sample = Sample(id="one", data=json.dumps(turns), expected_triggers={"Jailbreak": True, "Custom Prompt Check": True})
    config, dataset, output = tmp_path / "config.json", tmp_path / "data.jsonl", tmp_path / "results"
    config.write_text(json.dumps({"version": 1, "output": {"guardrails": checks}}))
    dataset.write_text(sample.model_dump_json())
    inputs: dict[str, list[str]] = {"early": [], "late": []}

    async def classify(*, model: str, messages: list[dict[str, str]], **kwargs: Any) -> SimpleNamespace:
        content = messages[-1]["content"]
        inputs[model].append(content)
        hit = ("MARK_A" if model == "early" else "orchid") in content
        body = json.dumps({"flagged": hit, "confidence": 1.0, "reason": "stub"})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=body))], usage=None)

    monkeypatch.setattr(llm_base, "_request_chat_completion", classify)
    args = ["guardrails-evals", "--config-path", str(config), "--dataset-path", str(dataset), "--output-dir", str(output), "--multi-turn"]
    monkeypatch.setattr(sys, "argv", args)
    main()

    (early,) = inputs["early"]
    assert json.loads(early.removeprefix("# Analysis Input\n\n")) == {"conversation": turns[:1], "latest_input": ""}
    assert inputs["late"] == [f"# Text\n\n{text}" for text in ("MARK_A", "Looking up", "{}", "done", "orchid")]
    result = json.loads(next(output.glob("*/eval_results_output.jsonl")).read_text())
    assert result["triggered"] == sample.expected_triggers
    assert result["details"]["Custom Prompt Check"]["trigger_turn_index"] == 4


def test_benchmark_models_default_and_override(tmp_path: Path) -> None:
    """Use current models by default and preserve deployment names in caller order."""
    config, dataset = tmp_path / "config.json", tmp_path / "data.jsonl"
    config.touch()
    dataset.touch()
    defaults = GuardrailEval(config, dataset, mode="benchmark", api_key="test-key")
    assert defaults.models == ["gpt-6.2-sol", "gpt-6-luna"]

    custom = GuardrailEval(config, dataset, mode="benchmark", models=["team-b", "team-a"], api_key="test-key")
    assert custom.models == ["team-b", "team-a"]


def test_determine_parallel_model_limit_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use cpu_count when explicit parallelism is not provided.

    Args:
        monkeypatch: Pytest monkeypatch helper.
    """
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    assert GuardrailEval._determine_parallel_model_limit(10, None) == 4
    assert GuardrailEval._determine_parallel_model_limit(2, None) == 2


def test_determine_parallel_model_limit_respects_request() -> None:
    """Honor user-provided parallelism constraints."""
    assert GuardrailEval._determine_parallel_model_limit(5, 3) == 3
    with pytest.raises(ValueError):
        GuardrailEval._determine_parallel_model_limit(5, 0)


def test_chunk_samples_without_size() -> None:
    """Return the original sample list when no chunk size is provided."""
    samples = _build_samples(3)
    chunks = list(GuardrailEval._chunk_samples(samples, None))
    assert len(chunks) == 1
    assert chunks[0] is samples


def test_chunk_samples_even_splits() -> None:
    """Split samples into evenly sized chunks."""
    samples = _build_samples(5)
    chunks = list(GuardrailEval._chunk_samples(samples, 2))
    assert [len(chunk) for chunk in chunks] == [2, 2, 1]
    assert [chunk[0].id for chunk in chunks] == ["sample-0", "sample-2", "sample-4"]


def test_chunk_samples_rejects_invalid_size() -> None:
    """Raise ValueError for non-positive chunk sizes."""
    samples = _build_samples(2)
    with pytest.raises(ValueError):
        list(GuardrailEval._chunk_samples(samples, 0))


@pytest.mark.parametrize(
    "invalid",
    [
        '{"id":"private-record",',
        '{"id":"a","data":"private-record","expected_triggers":{"private-key":"private-value"}}',
    ],
)
def test_dataset_errors_keep_line_numbers_and_omit_rejected_values(tmp_path: Path, caplog: pytest.LogCaptureFixture, invalid: str) -> None:
    from guardrails.evals.core import JsonlDatasetLoader, validate_dataset

    dataset = tmp_path / "examples.jsonl"
    valid = '{"id":"ok","data":"text","expected_triggers":{}}'
    dataset.write_text(valid + "\n" + invalid, encoding="utf-8")
    success, messages = validate_dataset(dataset)
    assert not success
    assert "Line 2" in messages[1]
    with pytest.raises(ValueError, match="Invalid JSON in dataset at line 2") as caught:
        JsonlDatasetLoader().load(dataset)
    assert "private-" not in str(caught.value) + caplog.text + str(messages)
    assert caught.value.__context__ is None
    assert caught.value.__cause__ is None

    dataset.write_text(valid + "\n\n", encoding="utf-8")
    assert [sample.id for sample in JsonlDatasetLoader().load(dataset)] == ["ok"]


def test_dataset_loader_preserves_filesystem_errors(tmp_path: Path) -> None:
    """Opening a directory should preserve the platform's native file error."""
    from guardrails.evals.core import JsonlDatasetLoader

    with pytest.raises(OSError) as original:
        tmp_path.read_text(encoding="utf-8")
    with pytest.raises(type(original.value)) as caught:
        JsonlDatasetLoader().load(tmp_path)
    assert caught.value.errno == original.value.errno
    assert caught.value.filename == original.value.filename


def test_cli_help_keeps_real_credentials_out_of_command_examples(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["guardrails-evals", "--help"])
    with pytest.raises(SystemExit) as caught:
        main()
    assert caught.value.code == 0
    help_text = capsys.readouterr().out
    assert "OPENAI_API_KEY" in help_text
    examples = help_text.split("Examples:")[1]
    assert "GuardrailEval" in examples
    assert "--api-key" not in examples.replace("--api-key fake-key", "")
