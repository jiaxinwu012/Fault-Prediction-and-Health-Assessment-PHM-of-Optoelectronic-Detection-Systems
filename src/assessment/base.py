# -*- coding: UTF-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass
class HealthArtifacts:
    result_dir: Path | None
    component_health_file: Path | None
    system_health_file: Path | None
    log_file: Path | None


class HealthAssessmentModel(Protocol):
    def fit(self, *args, **kwargs): ...

    def assess(self, *args, **kwargs): ...

