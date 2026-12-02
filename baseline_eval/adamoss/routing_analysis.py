"""Analyze which cached QA answers could be recovered by changing the route."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from adamoss.prompts import SETTINGS_BY_ROUTE
from adamoss.routers import ZERO_SHOT_METHOD


OUTCOMES = {
    "TEXT": "text_correct",
    "AUDIO": "audio_correct",
    "BOTH": "both_correct",
}
COUNT_COLUMNS = (
    "text_correct",
    "audio_correct",
    "both_correct",
    "annotated_correct",
    "annotated_uses_audio",
    "annotated_audio_avoidable",
    "audio_needed_for_correctness",
    "any_setting_correct",
    "annotated_missed_answerable",
    "all_settings_wrong",
)


def analyze_baseline(scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare the three already graded answers for each question."""
    if scores.empty or scores["qid"].isna().any() or scores["qid"].eq("").any():
        raise ValueError("Expected at least one scored question and nonempty question IDs.")
    if not scores["setting"].isin(SETTINGS_BY_ROUTE.values()).all() or not scores["correct"].isin([True, False]).all():
        raise ValueError("Every baseline row needs a known setting and a correctness grade.")
    if scores.duplicated(["qid", "setting"]).any():
        raise ValueError("Baseline scores must have one row per question and setting.")

    grades = scores.pivot(index="qid", columns="setting", values="correct").reindex(
        columns=list(SETTINGS_BY_ROUTE.values())
    )
    incomplete = grades.index[grades.isna().any(axis=1)]
    if len(incomplete):
        raise ValueError(f"{incomplete[0]} needs graded predictions for all three settings.")

    question_types = scores.set_index("qid")["question_type"].str.strip().str.upper()
    if not question_types.isin(SETTINGS_BY_ROUTE).all():
        raise ValueError("Every baseline question needs a valid annotated route.")
    if question_types.groupby(level=0).nunique().gt(1).any():
        raise ValueError("The annotated route must agree across settings for each question.")

    per_example = pd.DataFrame({"annotated_route": question_types[~question_types.index.duplicated()]})
    for route, column in OUTCOMES.items():
        per_example[column] = grades[SETTINGS_BY_ROUTE[route]].astype(bool)
    per_example["annotated_correct"] = False
    for route, column in OUTCOMES.items():
        matching = per_example["annotated_route"].eq(route)
        per_example.loc[matching, "annotated_correct"] = per_example.loc[matching, column]

    text_correct = per_example["text_correct"]
    audio_correct = per_example[["audio_correct", "both_correct"]].any(axis=1)
    per_example["annotated_uses_audio"] = per_example["annotated_route"].ne("TEXT")
    per_example["annotated_audio_avoidable"] = per_example["annotated_uses_audio"] & text_correct
    per_example["audio_needed_for_correctness"] = ~text_correct & audio_correct
    per_example["any_setting_correct"] = text_correct | audio_correct
    per_example["annotated_missed_answerable"] = (
        ~per_example["annotated_correct"] & per_example["any_setting_correct"]
    )
    per_example["all_settings_wrong"] = ~per_example["any_setting_correct"]

    rows = []
    for label in ("ALL", *SETTINGS_BY_ROUTE):
        group = per_example if label == "ALL" else per_example[per_example["annotated_route"].eq(label)]
        rows.append({"question_type": label, "n": len(group), **group[list(COUNT_COLUMNS)].sum().to_dict()})
    return per_example.sort_index(), pd.DataFrame(rows)


def compare_audio_gate(
    per_example: pd.DataFrame, scores: pd.DataFrame, routing: pd.DataFrame
) -> pd.DataFrame:
    """Compare TEXT/AUDIO and TEXT/BOTH with the same decisions to load audio."""
    required = {"qid", "question", "predicted_route", "router_method", "router_audio_route"}
    if not required.issubset(routing.columns) or not routing["router_method"].eq(ZERO_SHOT_METHOD).all():
        raise ValueError("Expected audio-gate predictions from adamoss.infer.")
    if routing["router_audio_route"].nunique() != 1:
        raise ValueError("Expected one positive route for all audio-gate predictions.")
    audio_route = routing["router_audio_route"].iloc[0]
    if audio_route not in ("AUDIO", "BOTH") or not routing["predicted_route"].isin(("TEXT", audio_route)).all():
        raise ValueError("Audio-gate predictions contain an unexpected route.")
    routing = routing.set_index("qid", verify_integrity=True)
    if set(routing.index) != set(per_example.index):
        raise ValueError("The gate and baseline must contain the same set of question IDs.")

    questions = scores.groupby("qid")["question"]
    if questions.nunique().ne(1).any() or not questions.first().eq(routing["question"]).all():
        raise ValueError("Question text differs across the gate run and baseline.")
    with_audio = routing["predicted_route"].reindex(per_example.index).ne("TEXT")
    text_correct = per_example["text_correct"]
    text_audio = text_correct.where(~with_audio, per_example["audio_correct"])
    text_both = text_correct.where(~with_audio, per_example["both_correct"])
    return pd.DataFrame({
        "policy": ["TEXT/AUDIO", "TEXT/BOTH"],
        "n": len(per_example),
        "n_audio": int(with_audio.sum()),
        "correct": [int(text_audio.sum()), int(text_both.sum())],
        "accuracy": [text_audio.mean(), text_both.mean()],
        "only_this_policy_correct": [int((text_audio & ~text_both).sum()), int((text_both & ~text_audio).sum())],
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--gate-run-dir", type=Path,
        help="Replay TEXT/AUDIO and TEXT/BOTH on the same questions using this gate's decisions",
    )
    args = parser.parse_args()

    try:
        scores = pd.read_csv(
            args.baseline_dir / "per_example.csv",
            usecols=["qid", "question", "question_type", "setting", "correct"],
            dtype={"qid": str, "question": str, "question_type": str, "setting": str, "correct": "boolean"},
            keep_default_na=False,
        )
        per_example, summary = analyze_baseline(scores)
        comparison = None
        if args.gate_run_dir is not None:
            routing = pd.read_json(
                args.gate_run_dir / "predictions.jsonl", lines=True, dtype={"qid": str, "question": str}
            )
            comparison = compare_audio_gate(per_example, scores, routing)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_example.to_csv(args.output_dir / "routing_opportunities.csv")
    summary.to_csv(args.output_dir / "routing_opportunities_summary.csv", index=False)
    print(summary.to_string(index=False))
    if comparison is not None:
        comparison.to_csv(args.output_dir / "gate_comparison.csv", index=False)
        print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
