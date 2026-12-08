"""Count the FLOPs of one QA request, split by model component and by prefill/decode.

Counts come from ``torch.utils.flop_counter.FlopCounterMode``: theoretical, shape-based
FLOPs of matmul, convolution and attention operators (one multiply-add = 2 FLOPs).
Element-wise work (norms, activations, softmax) is not counted. That is standard for
transformer FLOP accounting and is the same for every input setting, so the comparison
between settings and routing policies stays fair.

Both supported answer models share this layout, so the same names work for each:

    <root>.model.audio_tower      audio encoder (only runs when audio is given)
    <root>.model.language_model   decoder layers
    <root>.lm_head                output projection
"""

from __future__ import annotations

from typing import Any

COMPONENTS = {
    "flops_audio_encoder": ".model.audio_tower",
    "flops_language_model": ".model.language_model",
    "flops_lm_head": ".lm_head",
}
FLOP_FIELDS = ("flops_total", "flops_prefill", "flops_decode", *COMPONENTS)


def component_flops(flop_counts: dict[str, dict[Any, int]]) -> dict[str, int]:
    """Sum the counter's per-module totals into the named components."""
    totals = {name: 0 for name in COMPONENTS}
    for module, ops in flop_counts.items():
        for name, suffix in COMPONENTS.items():
            if module.endswith(suffix):
                # Each component appears once; nested modules have longer names.
                totals[name] += sum(ops.values())
    return totals


def count_generate_flops(generator: Any, inputs: Any, generate_kwargs: dict) -> dict:
    """Run ``generator.generate`` under a FLOP counter and return the counts and output.

    The first forward call of ``generate`` is the prefill: it encodes any audio and
    processes the whole prompt. Every later call decodes one token. The total is
    read after the first call to separate the two.
    """
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    counter = FlopCounterMode(display=False)
    prefill: list[int] = []

    def after_forward(*_: Any) -> None:
        if not prefill:
            prefill.append(counter.get_total_flops())

    handle = generator.register_forward_hook(after_forward)
    try:
        with torch.inference_mode(), counter:
            output = generator.generate(**inputs, **generate_kwargs)
    finally:
        handle.remove()

    total = counter.get_total_flops()
    prefill_flops = prefill[0] if prefill else total
    return {
        "output": output,
        "flops_total": total,
        "flops_prefill": prefill_flops,
        "flops_decode": total - prefill_flops,
        **component_flops(counter.get_flop_counts()),
    }
