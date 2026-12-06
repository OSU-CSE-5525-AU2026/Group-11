"""Rebuild the router-study tables from archived decisions and graded baseline answers."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from adamoss.data import load_examples
from adamoss.infer import BASELINE_DIRS
from adamoss.metrics import mcnemar_exact
from adamoss.prompts import SETTINGS_BY_ROUTE
from adamoss.routing_analysis import analyze_baseline
from adamoss.score import read_jsonl, reuse_baseline_scores


BENCHMARK_DIR = Path(__file__).resolve().parents[1]
STUDY_DIR = BENCHMARK_DIR / "results" / "router_study"
LOGISTIC_RESULTS = BENCHMARK_DIR / "results" / "router_models" / "tfidf-logistic"


def reproduce(decisions_path: Path, output_dir: Path) -> None:
    decisions = pd.read_csv(decisions_path, dtype={"qid": str}).set_index("qid", verify_integrity=True)
    reference = pd.Series({
        example.qid: example.question_type
        for example in load_examples(BENCHMARK_DIR / "data" / "meld_qa.csv")
    })
    if set(reference.index) != set(decisions.index):
        raise ValueError("Archived decisions and the QA dataset have different question IDs.")
    reference = reference.reindex(decisions.index)
    if not reference.eq(decisions["annotated_route"]).all():
        raise ValueError("Archived annotations disagree with the QA dataset.")

    gate_uses_audio = decisions["audio_gate_route"].eq("BOTH")
    policies = {
        "always_text": pd.Series("TEXT", index=decisions.index),
        "always_audio": pd.Series("AUDIO", index=decisions.index),
        "always_both": pd.Series("BOTH", index=decisions.index),
        "annotation_oracle": reference,
        "three_choice_zero_shot": decisions["three_choice_route"],
        "two_stage_zero_shot": decisions["two_stage_route"],
        "audio_gate_text_audio": decisions["audio_gate_route"].where(~gate_uses_audio, "AUDIO"),
        "audio_gate_text_both": decisions["audio_gate_route"],
    }
    router_latencies = {
        "audio_gate_text_audio": decisions["router_cpu_ms"],
        "audio_gate_text_both": decisions["router_cpu_ms"],
    }
    logistic_path = LOGISTIC_RESULTS / "eval_predictions.csv"
    if logistic_path.is_file():
        logistic = pd.read_csv(logistic_path, dtype={"qid": str}).set_index(
            "qid", verify_integrity=True
        )
        if set(logistic.index) != set(reference.index):
            raise ValueError("Logistic predictions and the QA dataset have different question IDs.")
        logistic = logistic.reindex(reference.index)
        if not logistic["annotated_route"].eq(reference).all():
            raise ValueError("Logistic predictions disagree with the QA annotations.")
        policies["tfidf_logistic_regression"] = logistic["predicted_route"]
        router_latencies["tfidf_logistic_regression"] = logistic["router_cpu_ms"]
    if not decisions["audio_gate_route"].isin(("TEXT", "BOTH")).all():
        raise ValueError("The archived gate must choose TEXT or BOTH.")

    output_dir.mkdir(parents=True, exist_ok=True)
    router_rows = []
    for name, routes in policies.items():
        latency = router_latencies.get(name)
        router_rows.append({
            "policy": name,
            "n": len(routes),
            "three_way_matches": int(routes.eq(reference).sum()),
            "routing_accuracy": routes.eq(reference).mean(),
            "audio_gate_matches": int(routes.ne("TEXT").eq(reference.ne("TEXT")).sum()),
            "audio_gate_accuracy": routes.ne("TEXT").eq(reference.ne("TEXT")).mean(),
            "text_routes": int(routes.eq("TEXT").sum()),
            "audio_routes": int(routes.eq("AUDIO").sum()),
            "both_routes": int(routes.eq("BOTH").sum()),
            "audio_requests": int(routes.ne("TEXT").sum()),
            "mean_router_cpu_ms": (
                latency.mean() if latency is not None else float("nan")
            ),
        })
    pd.DataFrame(router_rows).to_csv(
        output_dir / "router_comparison.csv", index=False, float_format="%.6f"
    )

    comparisons = []
    opportunity_summaries = []
    for model, baseline_dir in BASELINE_DIRS.items():
        predictions = read_jsonl(baseline_dir / "predictions.jsonl").fillna({"prediction": ""})
        if set(predictions["model_id"]) != {model}:
            raise ValueError(f"Unexpected model in {baseline_dir}.")
        scores = reuse_baseline_scores(predictions, baseline_dir)
        _, opportunities = analyze_baseline(scores)
        opportunity_summaries.append(opportunities.assign(model=model))
        latency = scores.pivot(index="qid", columns="setting", values="latency_s")
        grades = scores.pivot(index="qid", columns="setting", values="correct").astype(bool)
        if set(grades.index) != set(decisions.index) or latency.isna().any().any():
            raise ValueError("The baseline must cover the same questions with timings for each setting.")

        both_setting = SETTINGS_BY_ROUTE["BOTH"]
        both_grades = grades.loc[decisions.index, both_setting]
        both_latency = latency.loc[decisions.index, both_setting].mean()
        for name, routes in policies.items():
            if not routes.isin(SETTINGS_BY_ROUTE).all():
                raise ValueError(f"Unknown route in {name}.")
            qa_correct = pd.Series(False, index=decisions.index)
            qa_latency = pd.Series(0.0, index=decisions.index)
            for route, setting in SETTINGS_BY_ROUTE.items():
                ids = routes.index[routes.eq(route)]
                qa_correct.loc[ids] = grades.loc[ids, setting]
                qa_latency.loc[ids] = latency.loc[ids, setting]

            audio = routes.ne("TEXT")
            gained = int((qa_correct & ~both_grades).sum())
            lost = int((~qa_correct & both_grades).sum())
            comparisons.append({
                "model": model,
                "policy": name,
                "n": len(decisions),
                "correct": int(qa_correct.sum()),
                "answer_accuracy": qa_correct.mean(),
                "audio_requests": int(audio.sum()),
                "three_way_matches": int(routes.eq(reference).sum()),
                "audio_gate_matches": int(audio.eq(reference.ne("TEXT")).sum()),
                "only_policy_correct_vs_always_both": gained,
                "only_always_both_correct": lost,
                "mcnemar_vs_always_both_p": mcnemar_exact(gained, lost),
                "mean_qa_generate_ms": qa_latency.mean() * 1000,
                "mean_qa_generate_ms_saved_vs_always_both": (both_latency - qa_latency.mean()) * 1000,
            })

    comparison = pd.DataFrame(comparisons)
    comparison.to_csv(output_dir / "policy_comparison.csv", index=False, float_format="%.6f")
    pd.concat(opportunity_summaries).to_csv(output_dir / "routing_opportunities_summary.csv", index=False)
    print(comparison[["model", "policy", "correct", "audio_requests"]].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=Path, default=STUDY_DIR / "route_decisions.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    reproduce(args.decisions, args.output_dir)


if __name__ == "__main__":
    main()
