"""Drop whichever modality the question attends to less, and compare with naive dropping.

The rule has no thresholds and no training. The model reads audio + transcript +
question. At decoder layer r, the query tokens' attention is summed over the audio
tokens and over the transcript tokens. The modality with the smaller sum is dropped,
and the question is answered with the other one alone:

    audio attention > transcript attention   ->  audio_only       (transcript dropped)
    otherwise                                ->  transcript_only  (audio dropped)

Query tokens are either the question tokens (mean over them) or the last prompt token.
Attention is compared as raw mass or per token (mass divided by the span's length).
The layer is either one fixed layer, the mean over all layers, or chosen by repeated
5-fold cross-validation on the graded answers.

The rule is compared with the naive alternatives: always drop the audio, always drop
the transcript, and drop one at random. The answers are replayed from the graded
baselines. The prompt order of the probe does not matter for this replay, because the
rule only ever answers with a single modality.

    python -m adamoss.drop_weaker --probe-dir results/attention_probe/qwen --model-key qwen
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from adamoss.attention_signal import audio_share
from adamoss.metrics import mcnemar_exact
from adamoss.prompts import AUDIO_AND_TRANSCRIPT, AUDIO_ONLY, TRANSCRIPT_ONLY

BASELINES = {
    "qwen": ("qwen-full-231", "qwen-flops-231"),
    "gemma": ("gemma-full-231", "gemma-flops-231"),
    # Qwen2-Audio was answered once, with FLOP counting, so one run holds grades and FLOPs.
    "qwen2-audio": ("qwen2-audio-full-231", "qwen2-audio-full-231"),
}


def load(probe_dir: Path, model_key: str):
    probe = np.load(probe_dir / "probe.npz")
    qids = probe["qids"]
    graded, flops_run = (Path("results/baselines") / name for name in BASELINES[model_key])
    grades = pd.read_csv(graded / "per_example.csv").pivot(index="qid", columns="setting", values="correct")
    records = pd.DataFrame(json.loads(line) for line in open(flops_run / "predictions.jsonl", encoding="utf-8"))
    flops = records.pivot(index="qid", columns="setting", values="flops_total")
    settings = [TRANSCRIPT_ONLY, AUDIO_ONLY, AUDIO_AND_TRANSCRIPT]
    correct = grades.reindex(qids)[settings].to_numpy(bool)
    cost = flops.reindex(qids)[settings].to_numpy(float)
    probe_cost = probe["flops_audio_encoder"][:, None] + np.cumsum(probe["flops_layers"], axis=1)
    return probe, correct, cost, probe_cost


def evaluate(keep_audio: np.ndarray, correct: np.ndarray, cost: np.ndarray, probe_cost: np.ndarray) -> dict:
    rows = np.arange(len(keep_audio))
    chosen = keep_audio.astype(int)  # 0: transcript_only, 1: audio_only
    right = correct[rows, chosen]
    both = correct[:, 2]
    flops = cost[rows, chosen] + probe_cost
    return {
        "correct": int(right.sum()),
        "dropped_audio": int((~keep_audio).sum()),
        "dropped_transcript": int(keep_audio.sum()),
        "mean_tflops": round(float(flops.mean()) / 1e12, 4),
        "flops_saved_vs_both": round(1 - float(flops.mean()) / cost[:, 2].mean(), 4),
        "mcnemar_vs_both_p": round(mcnemar_exact(int((right & ~both).sum()), int((~right & both).sum())), 4),
        "mcnemar_vs_always_text_p": round(
            mcnemar_exact(int((right & ~correct[:, 0]).sum()), int((~right & correct[:, 0]).sum())), 4
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--probe-dir", type=Path, required=True)
    parser.add_argument("--model-key", choices=tuple(BASELINES), required=True)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    probe, correct, cost, probe_cost = load(args.probe_dir, args.model_key)
    n, num_layers = len(probe["qids"]), probe["last"].shape[1]
    no_probe = np.zeros(n)
    rows = []

    def add(rule: str, keep_audio: np.ndarray, probe_flops: np.ndarray, **extra) -> None:
        rows.append({"rule": rule, **extra, **evaluate(keep_audio, correct, cost, probe_flops)})

    add("always drop audio", np.zeros(n, bool), no_probe)
    add("always drop transcript", np.ones(n, bool), no_probe)
    rows.append({
        "rule": "drop one at random (expected)",
        "correct": round((correct[:, 0].sum() + correct[:, 1].sum()) / 2, 1),
        "mean_tflops": round(cost[:, :2].mean() / 1e12, 4),
        "flops_saved_vs_both": round(1 - cost[:, :2].mean() / cost[:, 2].mean(), 4),
    })
    add("best of the two, per question (ceiling)", ~correct[:, 0] & correct[:, 1], no_probe)
    rows.append({
        "rule": "keep both (no drop)", "correct": int(correct[:, 2].sum()),
        "mean_tflops": round(cost[:, 2].mean() / 1e12, 4), "flops_saved_vs_both": 0.0,
    })

    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=args.repeats, random_state=args.seed)
    for query in ("question", "last"):
        for density in (False, True):
            norm = "per token" if density else "mass"
            share = audio_share(probe[query], probe["span_tokens"], density)  # [n, layer]
            if np.allclose(share, share[:1]):
                continue  # constant, e.g. question tokens placed before the audio
            keep = share > 0.5
            add("drop weaker, mean over layers", share.mean(1) > 0.5, probe_cost[:, -1], query=query, norm=norm)
            for layer in range(num_layers):
                add("drop weaker, fixed layer", keep[:, layer], probe_cost[:, layer], query=query, norm=norm, layer=layer)
            # Layer chosen on training folds, scored on held-out folds.
            right = np.where(keep, correct[:, [1]], correct[:, [0]])  # [n, layer]
            totals, flops, chosen = np.zeros(args.repeats), np.zeros(args.repeats), []
            for fold, (train, test) in enumerate(splitter.split(np.zeros(n), probe["question_type"])):
                layer = int(right[train].mean(0).argmax())
                chosen.append(layer)
                totals[fold // 5] += right[test, layer].sum()
                kept = keep[test, layer].astype(int)
                flops[fold // 5] += (cost[test, kept] + probe_cost[test, layer]).sum()
            mean_flops = flops.mean() / n
            rows.append({
                "rule": "drop weaker, layer chosen by CV", "query": query, "norm": norm,
                "correct": round(float(totals.mean()), 2), "correct_sd": round(float(totals.std()), 2),
                "layer": pd.Series(chosen).mode()[0],
                "mean_tflops": round(float(mean_flops) / 1e12, 4),
                "flops_saved_vs_both": round(1 - float(mean_flops) / cost[:, 2].mean(), 4),
            })

    table = pd.DataFrame(rows)
    output = args.probe_dir / "drop_weaker.csv"
    table.to_csv(output, index=False)
    summary = table[table["rule"] != "drop weaker, fixed layer"]
    fixed = table[table["rule"] == "drop weaker, fixed layer"]
    columns = ["rule", "query", "norm", "layer", "correct", "correct_sd", "dropped_audio", "flops_saved_vs_both",
               "mcnemar_vs_always_text_p"]
    with pd.option_context("display.width", 250):
        print(summary.reindex(columns=columns).to_string(index=False))
        if len(fixed):
            best = fixed.loc[fixed.groupby(["query", "norm"])["correct"].idxmax()]
            print("\nBest fixed layer per variant (chosen after seeing the grades, so optimistic):")
            print(best.reindex(columns=columns).to_string(index=False))
    print(f"\nSaved {output}")


if __name__ == "__main__":
    main()
