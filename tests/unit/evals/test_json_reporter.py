import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest

from guardrails.evals import GuardrailMetricsCalculator, JsonResultsReporter
from guardrails.evals.core import SampleResult


@pytest.fixture(autouse=True)
def freeze_report_time() -> Iterator[None]:
    with patch("guardrails.evals.core.json_reporter.datetime") as clock:
        clock.now.return_value = datetime(2026, 1, 2, 3, 4, 5)
        yield


def _results(name: str) -> list[SampleResult]:
    return [SampleResult(id=name, expected_triggers={name: True}, triggered={name: True}, details={})]


def test_save_preserves_runs_in_the_same_second(tmp_path: Path) -> None:
    output = tmp_path / "results"
    reporter = JsonResultsReporter()
    for name in ("first", "second", "third"):
        results = _results(name)
        reporter.save(results, GuardrailMetricsCalculator().calculate(results), output)

    for suffix, name in (("", "first"), ("_1", "second"), ("_2", "third")):
        run = output / f"eval_run_20260102_030405{suffix}"
        assert json.loads((run / "eval_results.jsonl").read_text())["id"] == name
        assert set(json.loads((run / "eval_metrics.json").read_text())) == {name}


def test_multi_stage_saves_keep_stage_files_metrics_and_summary_together(tmp_path: Path) -> None:
    for stage in ("input", "output"):
        results = _results(stage)
        metrics = GuardrailMetricsCalculator().calculate(results)
        JsonResultsReporter().save_multi_stage({stage: results}, {stage: metrics}, tmp_path)

    for run, stage in zip(sorted(tmp_path.iterdir()), ("input", "output"), strict=True):
        assert {path.name for path in run.iterdir()} == {f"eval_results_{stage}.jsonl", "eval_metrics.json", "run_summary.txt"}
        assert set(json.loads((run / "eval_metrics.json").read_text())) == {stage}
        assert f"Stages evaluated: {stage}\n" in (run / "run_summary.txt").read_text()


def test_concurrent_saves_cannot_claim_the_same_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = tmp_path / "eval_run_20260102_030405"
    ready, resume = Event(), Event()
    mkdir = Path.mkdir

    def pause_first_mkdir(path: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False) -> None:
        # Let another writer finish after this one has chosen its path but before it creates it.
        if path == first and not ready.is_set():
            ready.set()
            assert resume.wait(timeout=10)
        mkdir(path, mode, parents, exist_ok)

    monkeypatch.setattr(Path, "mkdir", pause_first_mkdir)
    single, staged = _results("single"), _results("staged")
    calculator = GuardrailMetricsCalculator()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(JsonResultsReporter().save, single, calculator.calculate(single), tmp_path)
        try:
            assert ready.wait(timeout=10)
            JsonResultsReporter().save_multi_stage({"input": staged}, {"input": calculator.calculate(staged)}, tmp_path)
        finally:
            resume.set()
        pending.result()

    second = tmp_path / "eval_run_20260102_030405_1"
    assert json.loads((first / "eval_results_input.jsonl").read_text())["id"] == "staged"
    assert set(json.loads((first / "eval_metrics.json").read_text())) == {"input"}
    assert json.loads((second / "eval_results.jsonl").read_text())["id"] == "single"
    assert set(json.loads((second / "eval_metrics.json").read_text())) == {"single"}


def test_invalid_output_directory_propagates_io_error(tmp_path: Path) -> None:
    output = tmp_path / "file"
    output.write_text("existing")
    results = _results("check")
    with pytest.raises(OSError):
        JsonResultsReporter().save(results, GuardrailMetricsCalculator().calculate(results), output)
    assert output.read_text() == "existing"
