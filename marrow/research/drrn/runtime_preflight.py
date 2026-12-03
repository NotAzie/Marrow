"""Metadata-only validation of the isolated DRRN runtime."""

import inspect
import json
import platform
from pathlib import Path
from importlib.metadata import version

import torch
from scienceworld import ScienceWorldEnv
from drrn_compat import (
    ScienceWorldEnv as CompatibleScienceWorldEnv,
    load_development_variations,
)


TASK_NAME = "test-conductivity-of-unknown-substances"


def main():
    if version("scienceworld") != "1.2.3":
        raise RuntimeError("runtime preflight requires ScienceWorld 1.2.3")
    environment = CompatibleScienceWorldEnv("", None, 100, 99)
    try:
        task_names = list(environment.get_task_names())
        environment.load(TASK_NAME, 0, "")
        train = list(environment.get_variations_train())
        development = list(environment.get_variations_dev())
        test = list(environment.get_variations_test())
        fixed_development = load_development_variations(
            str(Path(__file__).with_name("evaluation_variations.json")),
            TASK_NAME,
            development,
        )
        task_index = task_names.index(TASK_NAME)
        if (
            task_index != 28
            or task_names[10] != "grow-fruit"
            or train != list(range(300))
            or development != list(range(300, 450))
            or test != list(range(450, 600))
        ):
            raise RuntimeError("pinned task ordering or official split changed")
        constructor = inspect.signature(ScienceWorldEnv)
        accepts_legacy_thread_argument = any(
            parameter.kind is inspect.Parameter.VAR_POSITIONAL
            for parameter in constructor.parameters.values()
        ) or len(constructor.parameters) >= 4
        result = {
            "python_runtime": platform.python_version(),
            "torch": version("torch"),
            "torch_cuda_available": torch.cuda.is_available(),
            "sentencepiece": version("sentencepiece"),
            "scienceworld": version("scienceworld"),
            "task_name": TASK_NAME,
            "task_index": task_index,
            "task_at_reference_index_10": task_names[10],
            "train_variations": len(train),
            "development_variations": len(development),
            "fixed_development_evaluation_variations": len(fixed_development),
            "test_variations": len(test),
            "scienceworld_constructor": str(constructor),
            "base_api_accepts_legacy_constructor":
                accepts_legacy_thread_argument,
            "compatibility_wrapper_accepts_legacy_constructor": True,
        }
        print(json.dumps(result, indent=2, sort_keys=True))
    finally:
        environment.shutdown()


if __name__ == "__main__":
    main()
