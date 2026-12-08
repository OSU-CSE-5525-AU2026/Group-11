"""Draw the attention examples saved by ``adamoss.attention_examples``.

Two kinds of figure, written to ``<examples-dir>/figures/``:

    layers_<qid>.png   For each model (rows) and prompt order (columns): the attention
                       the question tokens pay to the audio and to the transcript, at
                       every layer, averaged over heads.
    tokens_<qid>_<model>.png
                       The same attention spread over every prompt token at one layer,
                       coloured by span, for both prompt orders.

It also writes ``example_scores.csv``: per example, model and order, the attention
mass and per-token attention of each modality (mean over layers), the decision of the
drop-weaker rule, and whether the kept modality's saved answer was correct.

    python -m adamoss.plot_attention_examples --examples-dir results/attention_examples
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Validated categorical slots 1-3 (all-pairs safe) plus neutral ink, light mode.
COLORS = {"audio": "#257de0", "transcript": "#f47230", "question": "#00b894", "other": "#c2c2c2"}
INK, SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MODELS = {"qwen": "Qwen2.5-Omni-7B", "gemma": "Gemma 4 E4B", "qwen2-audio": "Qwen2-Audio-7B"}
GRADED = {"qwen": "qwen-full-231", "gemma": "gemma-full-231", "qwen2-audio": "qwen2-audio-full-231"}
LAYOUTS = {"audio-first": "audio, transcript, question", "transcript-audio-question": "transcript, audio, question"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": SECONDARY,
    "axes.edgecolor": AXIS, "xtick.color": SECONDARY, "ytick.color": SECONDARY, "axes.titlesize": 9.5,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
})


def load(examples_dir: Path) -> dict:
    data = {}
    for model in MODELS:
        for layout in LAYOUTS:
            path = examples_dir / f"{model}-{layout}.json"
            if path.exists():
                data[(model, layout)] = {r["qid"]: r for r in json.loads(path.read_text())["examples"]}
    return data


def span_series(record: dict) -> dict[str, np.ndarray]:
    """Attention mass from the question tokens to each span, per layer."""
    attention = np.asarray(record["question_attention"])  # [layer, key]
    spans = np.asarray(record["spans"])
    return {span: attention[:, spans == span].sum(1) for span in ("audio", "transcript")}


def plot_layers(data: dict, qid: str, output: Path) -> None:
    models = [m for m in MODELS if any((m, l) in data for l in LAYOUTS)]
    fig, axes = plt.subplots(len(models), 2, figsize=(9, 2.3 * len(models)), sharey=True, squeeze=False)
    record = next(iter(data.values()))[qid]
    top = max(v.max() for records in data.values() for v in span_series(records[qid]).values())
    for row, model in enumerate(models):
        for col, layout in enumerate(LAYOUTS):
            ax = axes[row][col]
            if (model, layout) not in data:
                ax.set_visible(False)
                continue
            series = span_series(data[(model, layout)][qid])
            layers = np.arange(len(series["audio"]))
            ends = {span: values[-1] for span, values in series.items()}
            # Push the end labels apart when the lines finish close together.
            gap = 0.08 * top
            low, high = sorted(ends, key=ends.get)
            if ends[high] - ends[low] < gap:
                middle = (ends[high] + ends[low]) / 2
                ends = {low: middle - gap / 2, high: middle + gap / 2}
            for span, values in series.items():
                ax.plot(layers, values, color=COLORS[span], linewidth=2)
                ax.annotate(span, (layers[-1], ends[span]), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=8.5, color=INK)
            ax.set_xlim(0, layers[-1] + 7)
            ax.set_ylim(0, top * 1.1)
            ax.set_title(f"{MODELS[model]} · {LAYOUTS[layout]}", loc="left")
            if col == 0:
                ax.set_ylabel("attention mass")
            if row == len(models) - 1:
                ax.set_xlabel("decoder layer")
    fig.suptitle(f'{qid} ({record["question_type"]}): "{record["question"]}"', x=0.01, ha="left",
                 fontsize=10.5, fontweight="bold")
    fig.text(0.01, 0.945, "Attention mass from the question tokens, averaged over heads. "
             "The mass rule drops the modality with the lower line.", ha="left", color=SECONDARY, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_tokens(data: dict, qid: str, model: str, output: Path) -> None:
    layouts = [l for l in LAYOUTS if (model, l) in data]
    fig, axes = plt.subplots(len(layouts), 1, figsize=(9, 1.2 + 2.2 * len(layouts)), squeeze=False)
    for row, layout in enumerate(layouts):
        record = data[(model, layout)][qid]
        attention = np.asarray(record["question_attention"])
        layer = attention.shape[0] // 2
        values = attention[layer]
        spans = record["spans"]
        ax = axes[row][0]
        # Leave out the chat-template prefix (system prompt) so the modalities fill the plot.
        start = min(i for i, s in enumerate(spans) if s != "other")
        positions = np.arange(start, len(spans))
        ax.bar(positions, values[start:], width=1.0, color=[COLORS[spans[i]] for i in positions], linewidth=0)
        ax.set_xlim(start - 1, len(spans))
        ax.set_ylim(0, max(values[start:].max() * 1.05, 1e-3))
        ax.grid(axis="x", visible=False)
        totals = "   ".join(
            f"{span} {values[[i for i in positions if spans[i] == span]].sum():.2f}"
            for span in ("audio", "transcript", "question")
        )
        ax.set_title(f"{LAYOUTS[layout]} · layer {layer}", loc="left")
        ax.set_title(f"total attention:  {totals}", loc="right", fontweight="normal", color=SECONDARY, fontsize=8.5)
        ax.set_ylabel("attention")
        if row == len(layouts) - 1:
            ax.set_xlabel("prompt position (after the system prompt)")
    record = data[(model, layouts[0])][qid]
    fig.suptitle(f'{MODELS[model]} · {qid}: "{record["question"]}"', x=0.01, ha="left",
                 fontsize=10.5, fontweight="bold")
    fig.text(0.01, 0.905, "One bar per prompt token: attention from the question tokens (head average).\n"
             "Blue: audio · orange: transcript · green: question · grey: instructions and template.",
             ha="left", va="top", color=SECONDARY, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(output, dpi=160)
    plt.close(fig)


def score_table(data: dict, results_dir: Path) -> pd.DataFrame:
    rows = []
    for (model, layout), records in data.items():
        grades = pd.read_csv(results_dir / GRADED[model] / "per_example.csv").pivot(
            index="qid", columns="setting", values="correct")
        for qid, record in records.items():
            series = span_series(record)
            spans = np.asarray(record["spans"])
            audio, text = series["audio"].mean(), series["transcript"].mean()
            n_audio, n_text = (spans == "audio").sum(), (spans == "transcript").sum()
            for norm, a, t in (("mass", audio, text), ("per token", audio / n_audio, text / n_text)):
                keep = "audio" if a > t else "transcript"
                setting = "audio_only" if keep == "audio" else "transcript_only"
                rows.append({
                    "qid": qid, "type": record["question_type"], "model": MODELS[model], "order": LAYOUTS[layout],
                    "comparison": norm, "audio": round(float(a), 4), "transcript": round(float(t), 4),
                    "audio_tokens": int(n_audio), "transcript_tokens": int(n_text),
                    "drops": "transcript" if keep == "audio" else "audio",
                    "kept_answer_correct": bool(grades.loc[qid, setting]),
                    "transcript_only_correct": bool(grades.loc[qid, "transcript_only"]),
                    "audio_only_correct": bool(grades.loc[qid, "audio_only"]),
                })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--examples-dir", type=Path, default=Path("results/attention_examples"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/baselines"))
    args = parser.parse_args()

    data = load(args.examples_dir)
    if not data:
        raise SystemExit(f"No example files in {args.examples_dir}")
    figures = args.examples_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    qids = list(next(iter(data.values())))
    for qid in qids:
        plot_layers(data, qid, figures / f"layers_{qid}.png")
        for model in MODELS:
            if any((model, l) in data for l in LAYOUTS):
                plot_tokens(data, qid, model, figures / f"tokens_{qid}_{model}.png")
    table = score_table(data, args.results_dir)
    table.to_csv(args.examples_dir / "example_scores.csv", index=False)
    with pd.option_context("display.width", 250):
        print(table.to_string(index=False))
    print(f"Figures in {figures}")


if __name__ == "__main__":
    main()
