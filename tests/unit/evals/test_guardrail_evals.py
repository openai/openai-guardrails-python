"""Unit tests for guardrail evaluation utilities."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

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
