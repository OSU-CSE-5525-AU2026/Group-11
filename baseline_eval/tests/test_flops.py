import torch
from torch import nn

from adamoss.flops import count_generate_flops


class Inner(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.audio_tower = nn.Linear(8, 8, bias=False)
        self.language_model = nn.Linear(8, 8, bias=False)


class TinyAnswerModel(nn.Module):
    """Mimics the answer models' layout: prefill encodes audio, decode steps do not."""

    def __init__(self) -> None:
        super().__init__()
        self.model = Inner()
        self.lm_head = nn.Linear(8, 4, bias=False)

    def forward(self, x: torch.Tensor, use_audio: bool) -> torch.Tensor:
        if use_audio:
            x = self.model.audio_tower(x)
        return self.lm_head(self.model.language_model(x))

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int, do_sample: bool) -> torch.Tensor:
        self(input_ids, use_audio=True)  # prefill over the whole prompt
        for _ in range(max_new_tokens):
            self(input_ids[:, -1:], use_audio=False)  # one decode step
        return torch.zeros(1, 1)


def test_count_generate_flops_splits_components_and_phases():
    model = TinyAnswerModel()
    prompt = torch.randn(5, 8)
    counts = count_generate_flops(model, {"input_ids": prompt.unsqueeze(0)}, {"max_new_tokens": 3, "do_sample": False})

    linear = lambda rows, out: 2 * rows * 8 * out  # noqa: E731
    assert counts["flops_audio_encoder"] == linear(5, 8)
    assert counts["flops_language_model"] == linear(5, 8) + 3 * linear(1, 8)
    assert counts["flops_lm_head"] == linear(5, 4) + 3 * linear(1, 4)
    assert counts["flops_prefill"] == 2 * linear(5, 8) + linear(5, 4)
    assert counts["flops_decode"] == 3 * (linear(1, 8) + linear(1, 4))
    assert counts["flops_total"] == counts["flops_prefill"] + counts["flops_decode"]
