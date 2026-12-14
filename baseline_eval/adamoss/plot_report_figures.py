"""Draw the attention figures for the paper, as vector PDFs at its text width (5.5 in).

    python -m adamoss.plot_report_figures --output-dir <report>/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from adamoss.attention_signal import audio_share  # noqa: E402
from adamoss.plot_attention_examples import AXIS, COLORS, GRID, INK, LAYOUTS, SECONDARY, load, span_series  # noqa: E402

MODELS = {"qwen": "Qwen2.5-Omni", "gemma": "Gemma 4 E4B", "qwen2-audio": "Qwen2-Audio"}
PROBES = {  # model -> (audio first, transcript first)
    "qwen": ("qwen", "qwen-transcript-audio-question"),
    "gemma": ("gemma-audio-first", "gemma-transcript-audio-question"),
    "qwen2-audio": ("qwen2-audio", "qwen2-audio-transcript-audio-question"),
}
ORDERS = ("audio, transcript, question", "transcript, audio, question")
# Models get hues that are not used for the modalities, and a marker shape each.
MODEL_STYLE = {"qwen": ("#4a3aa7", "o"), "gemma": ("#d6457f", "s"), "qwen2-audio": ("#8f8a00", "^")}
WIDTH = 5.5
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 7, "text.color": INK, "axes.labelcolor": SECONDARY,
    "axes.edgecolor": AXIS, "xtick.color": SECONDARY, "ytick.color": SECONDARY, "axes.titlesize": 7.5,
    "axes.titleweight": "normal", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True, "pdf.fonttype": 42,
}


def save(fig, path: Path) -> None:
    fig.savefig(path)
    plt.close(fig)


def tokens(data: dict, model: str, qid: str, output: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 2.4), sharey=True)
    for ax, layout, order in zip(axes, LAYOUTS, ORDERS):
        record = data[(model, layout)][qid]
        attention = np.asarray(record["question_attention"])
        values, spans = attention[len(attention) // 2], np.asarray(record["spans"])
        start = int(np.flatnonzero(spans != "other")[0])
        x = np.arange(len(spans) - start)
        ax.bar(x, values[start:], width=1, color=[COLORS[s] for s in spans[start:]], linewidth=0)
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-1, len(x))
        ax.set_ylabel("attention")
        ax.set_title(order, loc="left")
        totals = "    ".join(f"{s} {values[spans == s].sum():.2f}" for s in ("audio", "transcript"))
        ax.set_title(f"total:  {totals}", loc="right", color=SECONDARY)
    axes[1].set_xlabel("prompt token")
    names = {"audio": "audio", "transcript": "transcript", "question": "question", "other": "instructions"}
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[s]) for s in names]
    fig.legend(handles, names.values(), loc="upper center", ncol=4, frameon=False, handlelength=1, handleheight=1)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.8)
    save(fig, output)


def shares(probe_root: Path, output: Path) -> None:
    """Audio share per layer over all questions: median line, interquartile band."""
    models = ("qwen", "gemma")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.95), sharey=True)
    for ax, model in zip(axes, models):
        for probe_dir, color, dash, label in zip(PROBES[model], ("#8a8a8a", INK), ("--", "-"),
                                                 ("transcript next to question", "audio next to question")):
            probe = np.load(probe_root / probe_dir / "probe.npz")
            share = audio_share(probe["question"], probe["span_tokens"], False)
            layers = np.arange(1, share.shape[1] + 1)
            low, mid, high = np.percentile(share, [25, 50, 75], axis=0)
            ax.fill_between(layers, low, high, color=color, alpha=0.18, linewidth=0)
            ax.plot(layers, mid, color=color, linestyle=dash, linewidth=1.4, label=label)
        ax.axhline(0.5, color=SECONDARY, linewidth=0.8, linestyle=":")
        ax.set_ylim(0, 1)
        ax.set_xlim(1, share.shape[1])
        ax.set_title(MODELS[model], loc="left")
        ax.set_xlabel("decoder layer")
    axes[0].set_ylabel("audio share")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, output)


def layers(data: dict, qid: str, output: Path) -> None:
    top = max(v.max() for records in data.values() for v in span_series(records[qid]).values())
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 2.15), sharey=True)
    for row, (layout, order) in enumerate(zip(LAYOUTS, ORDERS)):
        for ax, (model, name) in zip(axes[row], MODELS.items()):
            for span, values in span_series(data[(model, layout)][qid]).items():
                ax.plot(np.arange(1, len(values) + 1), values, color=COLORS[span], linewidth=1.3, label=span,
                        linestyle="-" if span == "audio" else (0, (4, 1)))
            ax.set_xlim(1, len(values))
            ax.set_ylim(0, top * 1.05)
            if row == 0:
                ax.set_title(name, loc="left")
            else:
                ax.set_xlabel("decoder layer")
        axes[row][0].set_ylabel(("audio first" if row == 0 else "transcript first") + "\nattention")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, output)


def comparison(table: pd.DataFrame, output: Path) -> None:
    names = {
        "Always drop audio": "Always-Text", "Always drop transcript": "Always-Audio", "Keep both": "Always-Both",
        "Drop one at random": "Random single input", "Annotation oracle": "Annotation Oracle",
        "TF-IDF router": "TF–IDF router", "Length threshold": "Length threshold",
        "Drop weaker": "Attention, weaker dropped", "Attention threshold": "Attention, tuned threshold",
    }
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharey=True)
    for offset, (model, name) in zip((-0.24, 0, 0.24), MODELS.items()):
        rows = table[table["model"].str.startswith(name)].set_index("method").loc[list(names)]
        y = np.arange(len(names)) + offset
        color, marker = MODEL_STYLE[model]
        left.errorbar(rows["vs_always_drop_audio"], y, xerr=rows["sd"], fmt=marker, color=color, ms=3.6,
                      elinewidth=0.9, label=name)
        right.plot(rows["compute_pct_of_both"], y, marker, color=color, ms=3.6)
    for ax, x in ((left, 0), (right, 100)):
        ax.axvline(x, color=SECONDARY, linewidth=0.8, zorder=0)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        for y in np.arange(0.5, len(names) - 1):
            ax.axhline(y, color=GRID, linewidth=0.5, zorder=0)
    left.set_yticks(range(len(names)), names.values(), color=INK)
    left.invert_yaxis()
    left.set_xlabel("correct answers relative to Always-Text")
    right.set_xlabel("compute (% of Always-Both)")
    handles, labels = left.get_legend_handles_labels()
    fig.legend([h[0] for h in handles], labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    data = load(args.results_dir / "attention_examples")
    tokens(data, "qwen", "A068", args.output_dir / "attention_tokens.pdf")
    shares(args.results_dir / "attention_probe", args.output_dir / "attention_share.pdf")
    for qid in ("T062", "A068", "AT028"):
        layers(data, qid, args.output_dir / f"attention_layers_{qid}.pdf")
    comparison(pd.read_csv(args.results_dir / "comparison" / "comparison.csv"),
               args.output_dir / "attention_comparison.pdf")


if __name__ == "__main__":
    main()
