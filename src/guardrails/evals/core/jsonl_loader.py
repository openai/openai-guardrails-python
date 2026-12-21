"""JSONL dataset loader for guardrail evaluation.

This module provides a loader for reading and validating evaluation datasets in JSONL format.
"""

from __future__ import annotations

import logging
from pathlib import Path

from .types import DatasetLoader, Sample
from .validate_dataset import parse_sample

logger = logging.getLogger(__name__)


class JsonlDatasetLoader(DatasetLoader):
    """Loads and validates datasets from JSONL files."""

    def load(self, path: Path) -> list[Sample]:
        """Load and validate dataset from a JSONL file.

        Args:
            path: Path to the JSONL file

        Returns:
            List of validated samples

        Raises:
            FileNotFoundError: If the dataset file does not exist
            ValueError: If the dataset validation fails
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        samples: list[Sample] = []
        try:
            with path.open("r", encoding="utf-8") as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        samples.append(parse_sample(line, f"Invalid JSON in dataset at line {line_num}"))
                    except ValueError as exc:
                        logger.error("Dataset validation failed: %s", exc)
                        raise

            logger.info("Loaded %d samples from %s", len(samples), path)
            return samples

        except OSError as e:
            logger.error("Error reading dataset file: %s", e)
            raise
