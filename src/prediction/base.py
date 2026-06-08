# -*- coding: UTF-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass
class PredictionArtifacts:
    result_dir: Path | None
    metrics_file: Path | None
    log_file: Path | None


class PredictionModel(Protocol):
    def fit(self, *args, **kwargs): ...

    def predict(self, *args, **kwargs): ...

