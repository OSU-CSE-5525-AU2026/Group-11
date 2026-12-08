"""Save token-level attention for a few example questions, for figures and inspection.

The attention probe keeps only per-span sums. This script reruns chosen questions and
keeps, for every layer, the attention from the query tokens to every prompt token,
averaged over heads. Two query sets are kept: the mean over the question tokens and the
last prompt token. Output: one JSON file per model and prompt layout.

    python -m adamoss.attention_examples --model-id Qwen/Qwen2.5-Omni-7B \\
        --qids T062 A068 AT028 --output results/attention_examples/qwen.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from adamoss.attention_probe import LAYOUTS, SPANS, audio_token_id, logits_kwargs, span_ids
from adamoss.data import MELD_DATA_ROOT, load_examples
from adamoss.infer import BASELINE_DIRS, load_answerer
from adamoss.prompts import AUDIO_AND_TRANSCRIPT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-id", choices=tuple(BASELINE_DIRS), required=True)
    parser.add_argument("--qids", nargs="+", required=True)
    parser.add_argument("--layout", choices=LAYOUTS, default="model-default")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qa-csv", type=Path, default=Path("data/meld_qa.csv"))
    parser.add_argument("--audio-dir", type=Path, default=MELD_DATA_ROOT / "audio")
    args = parser.parse_args()

    import torch

    examples = {e.qid: e for e in load_examples(args.qa_csv)}
    answerer = load_answerer(args.model_id, max_new_tokens=1, attn_implementation="eager")
    if args.layout == "audio-first":
        answerer.audio_first = True
    elif args.layout == "transcript-audio-question":
        answerer.question_last = True
    audio_id = audio_token_id(answerer.model)
    tokenizer = answerer.processor.tokenizer

    records = []
    for qid in args.qids:
        example = examples[qid]
        inputs = answerer.prepare_inputs(example, AUDIO_AND_TRANSCRIPT, example.audio_path(args.audio_dir))
        inputs = inputs.to(answerer.model.device).to(answerer.model.dtype)
        input_ids = inputs["input_ids"][0].tolist()
        labels = span_ids(tokenizer, input_ids, example, audio_id)
        question_rows = np.flatnonzero(labels == SPANS.index("question"))
        with torch.inference_mode():
            output = answerer.generator(**inputs, output_attentions=True, use_cache=False, **logits_kwargs(answerer))
        question, last = [], []
        for layer in output.attentions:
            weights = layer[0].float().mean(0)  # average over heads -> [query, key]
            question.append(weights[question_rows].mean(0).cpu().numpy())
            last.append(weights[-1].cpu().numpy())
        records.append({
            "qid": qid,
            "question_type": example.question_type,
            "question": example.question,
            "transcript": example.transcript,
            "gold_answer": example.gold_answer,
            "tokens": [tokenizer.decode([token]) for token in input_ids],
            "spans": [SPANS[label] for label in labels],
            # [layer][key] attention, rounded to keep the file small.
            "question_attention": np.round(np.stack(question), 6).tolist(),
            "last_attention": np.round(np.stack(last), 6).tolist(),
        })
        print(f"{qid}: {len(input_ids)} tokens, {len(output.attentions)} layers", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "model_id": args.model_id, "layout": args.layout, "spans": SPANS, "examples": records,
    }))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
