"""Require Halo Inkling attention before running the unchanged evaluator."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


EXPECTED_KERNEL = "inkling2_relative_flex"
EXPECTED_ATTENTION_LAYERS = 24


def activate_halo_kernel(checkout: Path):
    from halo.models.attention import inkling2_relative_flex as kernel
    from halo.models.families import inkling2

    for module in (kernel, inkling2):
        if not Path(module.__file__).resolve().is_relative_to(checkout / "halo"):
            raise RuntimeError(f"{module.__name__} did not load from the Halo checkout {checkout}")
    registered = kernel.register_inkling2_relative_flex()
    if registered != EXPECTED_KERNEL or (
        kernel.ALL_ATTENTION_FUNCTIONS[registered] is not kernel.inkling2_relative_flex_attention
    ):
        raise RuntimeError(f"The Halo checkout did not register {EXPECTED_KERNEL}")
    inkling2.apply_inkling2_patches()
    print(f"Verified Halo kernel registration: {registered} ({kernel.__file__})", flush=True)
    return kernel


def check_model_kernel(model, kernel) -> None:
    layers = [
        layer for layer in model.modules()
        if isinstance(layer, kernel._ATTENTION_CLASSES)
    ]
    observed = {getattr(layer.config, "_attn_implementation", None) for layer in layers}
    if len(layers) != EXPECTED_ATTENTION_LAYERS or observed != {EXPECTED_KERNEL}:
        raise RuntimeError(
            f"Expected {EXPECTED_KERNEL} on all {EXPECTED_ATTENTION_LAYERS} Inkling attention layers, "
            f"found {len(layers)} layers with backends {observed!r}"
        )
    print(f"Verified {EXPECTED_KERNEL} on all {len(layers)} Inkling attention layers", flush=True)


def main(argv: list[str]) -> int:
    kernel = activate_halo_kernel(Path.cwd().resolve())
    if argv == ["--check-kernel"]:
        return 0

    script, *arguments = argv
    spec = importlib.util.spec_from_file_location("frozen_inkling_evaluator", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import the frozen evaluator from {script}")
    evaluator = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = evaluator
    spec.loader.exec_module(evaluator)

    original_load = evaluator.load_inkling_and_adapter

    def guarded_load(*args, **kwargs):
        model, tokenizer = original_load(*args, **kwargs)
        check_model_kernel(model, kernel)
        return model, tokenizer

    evaluator.load_inkling_and_adapter = guarded_load
    return evaluator.main(arguments)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
