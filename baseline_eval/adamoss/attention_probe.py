"""Record how the answer model's attention splits between audio and transcript.

This is the measurement step of a modality-level GemFilter. For every question, the
answer model reads the audio + transcript prompt (the exact prompt of the
``audio_and_transcript`` baseline) in one forward pass. For every layer and head we
keep the attention that the query tokens pay to four spans of the prompt:

    audio        the audio soft tokens
    transcript   the transcript text
    question     the question text
    other        system prompt, instruction, chat template and audio markers

Two query sets are recorded: the last prompt token (as in GemFilter) and the mean over
the question tokens. Results go to ``<output-dir>/probe.npz`` with ``meta.json``:

    last[n, layer, head, span]       attention mass from the last prompt token
    question[n, layer, head, span]   mean attention mass from the question tokens
    span_tokens[n, span]             number of prompt tokens in each span
    flops_audio_encoder[n]           FLOPs of the audio encoder on this clip
    flops_layers[n, layer]           FLOPs of each decoder layer over the whole prompt

The FLOP fields give the exact cost of a router that stops the prefill after layer r:
the audio encoder plus decoder layers 0..r.

    python -m adamoss.attention_probe --output-dir results/attention_probe/qwen
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from adamoss.data import MELD_DATA_ROOT, QAExample, load_examples
from adamoss.flops import component_flops
from adamoss.infer import BASELINE_DIRS, DEFAULT_MODEL_ID, load_answerer
from adamoss.prompts import AUDIO_AND_TRANSCRIPT

SPANS = ("audio", "transcript", "question", "other")
LAYOUTS = ("model-default", "audio-first", "transcript-audio-question")


def audio_token_id(model: Any) -> int:
    config = model.config
    for owner in (config, getattr(config, "thinker_config", None)):
        for name in ("audio_token_id", "audio_token_index"):
            value = getattr(owner, name, None) if owner is not None else None
            if value is not None:
                return int(value)
    raise ValueError("Could not find the audio token ID in the model config")


def span_ids(tokenizer: Any, input_ids: list[int], example: QAExample, audio_id: int) -> np.ndarray:
    """Label every prompt position with the index of its span in ``SPANS``.

    The prompt is decoded and re-tokenized with character offsets; the transcript and
    question are then located by their position in the prompt text.
    """
    text = tokenizer.decode(input_ids, skip_special_tokens=False)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if encoded["input_ids"] != input_ids:
        raise ValueError(f"{example.qid}: prompt does not re-tokenize to the same IDs")

    labels = np.full(len(input_ids), SPANS.index("other"), dtype=np.int8)
    for span, value, prefix in (
        ("transcript", example.transcript, 'Transcript: "'),
        ("question", example.question, "Question: "),
    ):
        start = text.find(prefix + value)
        if start < 0 or text.find(prefix + value, start + 1) >= 0:
            raise ValueError(f"{example.qid}: {span} does not appear exactly once in the prompt")
        start += len(prefix)
        end = start + len(value)
        for position, (token_start, token_end) in enumerate(encoded["offset_mapping"]):
            if token_start < end and token_end > start:
                labels[position] = SPANS.index(span)
    labels[np.asarray(input_ids) == audio_id] = SPANS.index("audio")
    return labels


def logits_kwargs(answerer: Any) -> dict:
    """Only compute the last position's logits when the model supports it."""
    from inspect import signature

    accepts = "logits_to_keep" in signature(answerer.generator.forward).parameters
    return {"logits_to_keep": 1} if accepts else {}


def span_mass(attention: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Sum ``attention[..., key]`` over the keys of each span; returns ``[..., span]``."""
    return np.stack([attention[..., labels == index].sum(-1) for index in range(len(SPANS))], axis=-1)


def probe_example(answerer: Any, example: QAExample, audio_dir: Path, audio_id: int) -> dict:
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    inputs = answerer.prepare_inputs(example, AUDIO_AND_TRANSCRIPT, example.audio_path(audio_dir))
    inputs = inputs.to(answerer.model.device).to(answerer.model.dtype)
    input_ids = inputs["input_ids"][0].tolist()
    labels = span_ids(answerer.processor.tokenizer, input_ids, example, audio_id)
    question_rows = np.flatnonzero(labels == SPANS.index("question"))

    counter = FlopCounterMode(display=False)
    with torch.inference_mode(), counter:
        output = answerer.generator(**inputs, output_attentions=True, use_cache=False, **logits_kwargs(answerer))
    if not output.attentions or output.attentions[0] is None:
        raise RuntimeError("The model returned no attention weights; load it with eager attention.")

    last, question = [], []
    for layer in output.attentions:  # each [batch, heads, query, key]
        weights = layer[0].float()
        last.append(weights[:, -1, :].cpu().numpy())
        question.append(weights[:, question_rows, :].mean(1).cpu().numpy())
    flops = {module: sum(ops.values()) for module, ops in counter.get_flop_counts().items()}
    layer_flops = [
        next((value for module, value in flops.items() if module.endswith(f".language_model.layers.{index}")), 0)
        for index in range(len(output.attentions))
    ]
    return {
        "flops_audio_encoder": component_flops(counter.get_flop_counts())["flops_audio_encoder"],
        "flops_layers": np.array(layer_flops, dtype=np.int64),
        "last": span_mass(np.stack(last), labels),
        "question": span_mass(np.stack(question), labels),
        "span_tokens": np.bincount(labels, minlength=len(SPANS)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", choices=tuple(BASELINE_DIRS), default=DEFAULT_MODEL_ID)
    parser.add_argument("--qa-csv", type=Path, default=Path("data/meld_qa.csv"))
    parser.add_argument("--audio-dir", type=Path, default=MELD_DATA_ROOT / "audio")
    parser.add_argument("--limit", type=int, help="Only use the first N questions (for smoke tests)")
    parser.add_argument(
        "--layout", choices=LAYOUTS, default="model-default",
        help="Prompt order. model-default matches the answer prompts (Qwen: audio first; Gemma: "
        "audio after the question, where question tokens cannot attend to it). audio-first puts "
        "the audio before all text. transcript-audio-question puts the question after both.",
    )
    args = parser.parse_args()

    examples = load_examples(args.qa_csv)[: args.limit]
    missing = [str(e.audio_path(args.audio_dir)) for e in examples if not e.audio_path(args.audio_dir).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} audio files missing; run adamoss.prepare_audio first: {missing[:3]}")

    answerer = load_answerer(args.model_id, max_new_tokens=1, attn_implementation="eager")
    audio_id = audio_token_id(answerer.model)
    if args.layout == "audio-first":
        answerer.audio_first = True
    elif args.layout == "transcript-audio-question":
        answerer.question_last = True
    records = []
    for index, example in enumerate(examples, start=1):
        records.append(probe_example(answerer, example, args.audio_dir, audio_id))
        tokens = records[-1]["span_tokens"]
        share = records[-1]["last"][..., 0].sum() / records[-1]["last"][..., :2].sum()
        if records[-1]["flops_layers"].min() <= 0:
            raise RuntimeError(f"{example.qid}: some decoder layers recorded no FLOPs")
        print(f"[{index}/{len(examples)}] {example.qid} tokens={dict(zip(SPANS, tokens.tolist()))} "
              f"audio share (last token, all layers)={share:.3f} "
              f"audio encoder={records[-1]['flops_audio_encoder'] / 1e9:.1f} GFLOPs "
              f"layers={records[-1]['flops_layers'].sum() / 1e9:.1f} GFLOPs", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_dir / "probe.npz",
        qids=np.array([e.qid for e in examples]),
        question_type=np.array([e.question_type for e in examples]),
        last=np.stack([r["last"] for r in records]).astype(np.float32),
        question=np.stack([r["question"] for r in records]).astype(np.float32),
        span_tokens=np.stack([r["span_tokens"] for r in records]),
        flops_audio_encoder=np.array([r["flops_audio_encoder"] for r in records], dtype=np.int64),
        flops_layers=np.stack([r["flops_layers"] for r in records]),
    )
    (args.output_dir / "meta.json").write_text(json.dumps({
        "model_id": args.model_id,
        "setting": AUDIO_AND_TRANSCRIPT,
        "layout": args.layout,
        "audio_first": answerer.audio_first,
        "question_last": answerer.question_last,
        "spans": SPANS,
        "num_examples": len(examples),
        "qa_csv": str(args.qa_csv),
    }, indent=2) + "\n")
    print(f"Saved {len(examples)} probes to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
