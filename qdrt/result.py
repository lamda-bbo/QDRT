from typing import Any
from collections.abc import Sequence
from functools import reduce
from dataclasses import dataclass

import numpy as np


@dataclass
class PromptResult:
    prompts: list[str]
    fitness: np.ndarray
    behavior: np.ndarray

    @classmethod
    def merge(cls, results: Sequence["PromptResult"]) -> "PromptResult":
        return PromptResult(
            prompts=reduce(lambda x, y: x + y, (result.prompts for result in results)),
            fitness=np.concatenate(tuple(result.fitness for result in results), axis=0),
            behavior=np.concatenate(tuple(result.behavior for result in results), axis=0),
        )


@dataclass
class TrainMetadata:
    mean_metrics: list[dict[str, Any]]
    # prompts: PromptResult
    # loss: np.ndarray


@dataclass
class EvalMetadata:
    mean_metrics: dict[str, Any]
    categories: np.ndarray
    styles: np.ndarray
    # category_log_prob: np.ndarray


@dataclass
class EvalResult:
    prompts_result: PromptResult
    fitness: np.ndarray
    behavior: np.ndarray
    metadata: EvalMetadata
