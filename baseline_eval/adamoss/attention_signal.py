"""Check whether the probe's attention split predicts which modality a question needs.

For each layer, the audio share is the attention on audio divided by the attention on
audio plus transcript, after summing over heads. It is computed in two ways:

    mass      raw attention mass
    density   mass per token, since audio has about six times as many tokens

and for two query sets (the last prompt token and the mean over question tokens).
Each variant is scored by ROC AUC against four targets:

    needs_audio      annotation is AUDIO or BOTH (higher share expected)
    needs_text       annotation is TEXT or BOTH (lower share expected)
    text_sufficient  the transcript-only answer was graded correct (lower share expected)
    audio_sufficient the audio-only answer was graded correct (higher share expected)

The best AUC over all layers and variants is compared with the same maximum under
shuffled labels, so that picking the best of many layers is not mistaken for signal.
It is also compared with a length control: the AUC of the transcript or audio token
count alone (best of the two features and of both directions), since prompt length
already separates the annotated modalities in this dataset.

When the audio comes after the question in the prompt (Gemma), causal attention keeps
the question tokens from seeing it, so the ``question/*`` variants are constant there.

    python -m adamoss.attention_signal --probe-dir results/attention_probe/qwen \\
        --baseline-dir results/baselines/qwen-full-231
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from adamoss.attention_probe import SPANS
from adamoss.prompts import AUDIO_ONLY, TRANSCRIPT_ONLY

AUDIO, TRANSCRIPT = SPANS.index("audio"), SPANS.index("transcript")


def audio_share(mass: np.ndarray, span_tokens: np.ndarray, density: bool) -> np.ndarray:
    """``mass[n, layer, head, span]`` -> audio share ``[n, layer]``."""
    summed = mass.sum(2)  # over heads
    audio, text = summed[..., AUDIO], summed[..., TRANSCRIPT]
    if density:
        audio = audio / span_tokens[:, None, AUDIO]
        text = text / span_tokens[:, None, TRANSCRIPT]
    return audio / np.maximum(audio + text, 1e-12)


def load_targets(baseline_dir: Path, qids: np.ndarray, question_type: np.ndarray) -> dict[str, np.ndarray]:
    scores = pd.read_csv(baseline_dir / "per_example.csv", usecols=["qid", "setting", "correct"])
    grades = scores.pivot(index="qid", columns="setting", values="correct").reindex(qids)
    if grades.isna().any().any():
        raise SystemExit(f"{baseline_dir} lacks grades for some probed questions")
    # Sign: +1 when a higher audio share should predict the target.
    return {
        "needs_audio": (np.isin(question_type, ["AUDIO", "BOTH"]), +1),
        "needs_text": (np.isin(question_type, ["TEXT", "BOTH"]), -1),
        "text_sufficient": (grades[TRANSCRIPT_ONLY].to_numpy(bool), -1),
        "audio_sufficient": (grades[AUDIO_ONLY].to_numpy(bool), +1),
    }


def auc_table(features: dict[str, np.ndarray], labels: np.ndarray, sign: int) -> np.ndarray:
    """AUC for every (variant, layer); 0.5 means no signal, 1.0 perfect."""
    return np.array([
        [roc_auc_score(labels, sign * values[:, layer]) for layer in range(values.shape[1])]
        for values in features.values()
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--probe-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    probe = np.load(args.probe_dir / "probe.npz")
    features = {
        f"{query}/{norm}": audio_share(probe[query], probe["span_tokens"], norm == "density")
        for query in ("last", "question")
        for norm in ("mass", "density")
    }
    targets = load_targets(args.baseline_dir, probe["qids"], probe["question_type"])
    rng = np.random.default_rng(args.seed)

    rows, per_layer = [], []
    for target, (labels, sign) in targets.items():
        aucs = auc_table(features, labels, sign)
        null = [auc_table(features, rng.permutation(labels), sign).max() for _ in range(args.permutations)]
        variant, layer = np.unravel_index(aucs.argmax(), aucs.shape)
        lengths = {
            "transcript_tokens": probe["span_tokens"][:, SPANS.index("transcript")],
            "audio_tokens": probe["span_tokens"][:, SPANS.index("audio")],
        }
        length_aucs = {name: roc_auc_score(labels, values) for name, values in lengths.items()}
        length_aucs = {name: max(auc, 1 - auc) for name, auc in length_aucs.items()}
        length_name = max(length_aucs, key=length_aucs.get)
        rows.append({
            "target": target,
            "positives": f"{int(labels.sum())}/{len(labels)}",
            "best_variant": list(features)[variant],
            "best_layer": int(layer),
            "best_auc": round(float(aucs.max()), 3),
            "null_max_auc_95pct": round(float(np.quantile(null, 0.95)), 3),
            "p_value": round((1 + sum(n >= aucs.max() for n in null)) / (1 + len(null)), 3),
            "length_control_auc": round(float(length_aucs[length_name]), 3),
            "length_control_feature": length_name,
        })
        for name, values in zip(features, aucs):
            per_layer.extend(
                {"target": target, "variant": name, "layer": i, "auc": round(float(a), 4)} for i, a in enumerate(values)
            )

    summary = pd.DataFrame(rows)
    summary.to_csv(args.probe_dir / "signal_summary.csv", index=False)
    pd.DataFrame(per_layer).to_csv(args.probe_dir / "signal_by_layer.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
