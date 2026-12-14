"""Compare every modality-dropping method on accuracy and compute, for all models.

For each model, one row per method:

    naive          always drop audio, always drop transcript, drop one at random, keep both
    no probe       annotation oracle, TF-IDF router, length threshold
    attention      drop-weaker rule, attention threshold
    ceiling        the better single modality for every question

Where a method has several variants (layer set, lambda, query, order), the variant with
the most correct answers is shown. That choice is made after seeing the cross-validated
results, so it flatters the methods with many variants, which are the attention ones.

Accuracy is shown as correct answers relative to always dropping the audio. Compute is
mean FLOPs per question as a percentage of keeping both modalities, charging the probe
and a rerun.

    python -m adamoss.compare_methods
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MODELS = {
    "qwen": ("Qwen2.5-Omni-7B", ["qwen", "qwen-transcript-audio-question"]),
    "gemma": ("Gemma 4 E4B", ["gemma", "gemma-audio-first", "gemma-transcript-audio-question"]),
    "qwen2-audio": ("Qwen2-Audio-7B", ["qwen2-audio", "qwen2-audio-transcript-audio-question"]),
}
# Validated categorical slots 1-3, plus neutral inks (light mode).
COLORS = {"qwen": "#257de0", "gemma": "#f47230", "qwen2-audio": "#00b894"}
INK, SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GROUPS = ["Naive", "No probe", "Attention", "Reference"]


def best(table: pd.DataFrame, mask: pd.Series) -> pd.Series:
    rows = table[mask].sort_values(["correct", "tflops"], ascending=[False, True])
    return rows.iloc[0]


def model_rows(key: str, probe_root: Path, router_root: Path) -> list[dict]:
    name, probe_dirs = MODELS[key]
    weaker = []
    for directory in probe_dirs:
        table = pd.read_csv(probe_root / directory / "drop_weaker.csv")
        table["order"] = {"": "model default"}.get(directory.removeprefix(key).lstrip("-"),
                                                     directory.removeprefix(key).lstrip("-"))
        weaker.append(table)
    weaker = pd.concat(weaker).rename(columns={"mean_tflops": "tflops", "correct_sd": "sd"})
    policies = pd.read_csv(router_root / key / "policy_comparison.csv").rename(columns={
        "correct_mean": "correct", "correct_sd": "sd", "mean_tflops_rerun": "tflops"})

    def rule(name_):
        return weaker[weaker["rule"] == name_].iloc[0]

    both = rule("keep both (no drop)")["tflops"]
    out = []

    def add(group, method, row, detail=""):
        sd = row.get("sd", np.nan)
        out.append({
            "model": name, "group": group, "method": method, "variant": detail,
            "correct": float(row["correct"]), "sd": 0.0 if pd.isna(sd) else float(sd),
            "tflops": float(row["tflops"]), "compute_pct_of_both": 100 * float(row["tflops"]) / both,
        })

    add("Naive", "Always drop audio", rule("always drop audio"))
    add("Naive", "Always drop transcript", rule("always drop transcript"))
    add("Naive", "Drop one at random", rule("drop one at random (expected)"))
    add("Naive", "Keep both", rule("keep both (no drop)"))

    p = policies.set_index("policy", drop=False)
    add("No probe", "Annotation oracle", p.loc["annotation_oracle"])
    add("No probe", "TF-IDF router", p.loc["tfidf_logistic_regression"])
    row = best(policies, policies["policy"].str.startswith("length_threshold"))
    add("No probe", "Length threshold", row, row["policy"].removeprefix("length_threshold"))

    cv = weaker[weaker["rule"] == "drop weaker, layer chosen by CV"]
    row = best(cv, cv["correct"].notna())
    add("Attention", "Drop weaker", row, f"{row['query']}/{row['norm']}, {row['order']}")
    row = best(policies, policies["policy"].str.startswith("attention_threshold"))
    add("Attention", "Attention threshold", row, row["policy"].removeprefix("attention_threshold"))

    add("Reference", "Best single modality per question", rule("best of the two, per question (ceiling)"))
    baseline = out[0]["correct"]
    for item in out:
        item["vs_always_drop_audio"] = item["correct"] - baseline
    return out


def plot(table: pd.DataFrame, output: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": SECONDARY,
        "axes.edgecolor": AXIS, "xtick.color": SECONDARY, "ytick.color": INK, "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True,
    })
    methods = list(dict.fromkeys(table["method"]))
    # Leave a blank line between groups.
    positions, y, previous = {}, 0.0, None
    for method in methods:
        group = table.loc[table["method"] == method, "group"].iloc[0]
        if previous is not None and group != previous:
            y += 0.7
        positions[method], previous = y, group
        y += 1
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5.4), sharey=True, gridspec_kw={"width_ratios": [1.15, 1]})
    offsets = dict(zip(MODELS, (-0.22, 0.0, 0.22)))
    for key, (name, _) in MODELS.items():
        rows = table[table["model"] == name]
        ys = np.array([positions[m] for m in rows["method"]]) + offsets[key]
        left.errorbar(rows["vs_always_drop_audio"], ys, xerr=rows["sd"], fmt="o", ms=5.5, color=COLORS[key],
                      ecolor=COLORS[key], elinewidth=1.2, capsize=0, label=name, markeredgecolor="white",
                      markeredgewidth=0.8)
        right.plot(rows["compute_pct_of_both"], ys, "o", ms=5.5, color=COLORS[key], markeredgecolor="white",
                   markeredgewidth=0.8)
    left.axvline(0, color=SECONDARY, linewidth=1)
    right.axvline(100, color=SECONDARY, linewidth=1)
    left.set_yticks(list(positions.values()), list(positions))
    left.invert_yaxis()
    left.tick_params(axis="y", length=0)
    left.grid(axis="y", visible=False)
    right.grid(axis="y", visible=False)
    left.set_xlabel("correct answers vs always dropping the audio (± SD over CV repeats)")
    right.set_xlabel("compute, % of keeping both modalities")
    for ax, x, text in ((left, 0, "always drop audio"), (right, 100, "keep both")):
        ax.annotate(text, (x, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color=SECONDARY, annotation_clip=False)
    for method, ypos in positions.items():
        group = table.loc[table["method"] == method, "group"].iloc[0]
        if method == next(m for m in methods if table.loc[table["method"] == m, "group"].iloc[0] == group):
            left.annotate(group.upper(), (0, ypos - 0.62), xycoords=("axes fraction", "data"), fontsize=7.5,
                          color=SECONDARY, fontweight="bold", ha="left", annotation_clip=False,
                          xytext=(-150, 0), textcoords="offset points")
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.9), ncol=3, frameon=False,
               fontsize=8.5, handletextpad=0.3, columnspacing=1.5)
    fig.suptitle("Dropping a modality: every method on accuracy and compute (231 MELD questions)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.text(0.01, 0.925, "Right of the line on the left is better than always dropping the audio. Left of the line "
             "on the right is cheaper than keeping both. Best variant per method shown.",
             ha="left", color=SECONDARY, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--probe-root", type=Path, default=Path("results/attention_probe"))
    parser.add_argument("--router-root", type=Path, default=Path("results/attention_router"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/comparison"))
    args = parser.parse_args()

    table = pd.DataFrame([row for key in MODELS for row in model_rows(key, args.probe_root, args.router_root)])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.round(3).to_csv(args.output_dir / "comparison.csv", index=False)
    plot(table, args.output_dir / "comparison.png")
    wide = table.pivot_table(index=["group", "method"], columns="model", values=["correct", "compute_pct_of_both"],
                             sort=False)
    with pd.option_context("display.width", 250):
        print(wide.round(1).to_string())
    print(f"Saved {args.output_dir}/comparison.csv and comparison.png")


if __name__ == "__main__":
    main()
