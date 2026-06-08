# -*- coding: UTF-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
import sys

from config import ASSESSMENT_SCRIPTS


@dataclass
class RunResult:
    algorithm: str
    returncode: int
    module_name: str


def run_assessment(algorithm: str) -> RunResult:
    algorithm = algorithm.lower()
    if algorithm not in ASSESSMENT_SCRIPTS:
        raise ValueError(f"Unknown assessment algorithm: {algorithm}")
    spec = ASSESSMENT_SCRIPTS[algorithm]
    old_argv = sys.argv[:]
    try:
        sys.argv = [spec.module_name]
        import_module(spec.module_name).main()
        return RunResult(algorithm, 0, spec.module_name)
    except SystemExit as exc:
        code = int(exc.code or 0) if isinstance(exc.code, int) else 1
        return RunResult(algorithm, code, spec.module_name)
    finally:
        sys.argv = old_argv
