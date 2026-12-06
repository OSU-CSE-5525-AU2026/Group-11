"""Score a run's predictions and write the result tables.

The primary metric is accuracy according to an LLM judge. Token F1 and BERTScore are
reported as judge-free secondary metrics. Verdicts are cached in ``judgments.jsonl``, and
an optional ``judge_overrides.csv`` in the run directory holds reviewed corrections.

    python -m adamoss.score --run-dir results/qwen2.5-omni-7b
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import pandas as pd

from adamoss.metrics import mcnemar_exact, token_f1, wilson_interval
from adamoss.prompts import JUDGE_SYSTEM_PROMPT, JUDGE_TEMPLATE, SETTINGS, SETTINGS_BY_ROUTE, TRANSCRIPT_ONLY


SUBSETS = {"all": lambda df: df, "approved": lambda df: df[df["review_status"] == "Approved"]}
QUESTION_TYPES = ("ALL", "TEXT", "AUDIO", "BOTH")
KEY = ["qid", "setting"]


def read_jsonl(path: Path) -> pd.DataFrame:
    return pd.read_json(path, lines=True, dtype={"qid": str, "split": str, "gold_answer": str, "prediction": str})


class Judge:
    def __init__(self, model_id: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
        self.model.eval()

    def __call__(self, question: str, gold: str, prediction: str) -> tuple[bool, str]:
        """Return (is_correct, raw_reply); anything but a clear CORRECT counts as wrong."""
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": JUDGE_TEMPLATE.format(question=question, gold=gold, prediction=prediction)},
        ]
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.model.device)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=5, do_sample=False)
        reply = self.tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        verdict = reply.upper().split()[0].strip(".,:") if reply else ""
        if verdict not in {"CORRECT", "INCORRECT"}:
            print(f"Unparseable judge reply, counted as incorrect: {reply!r}", flush=True)
        return verdict == "CORRECT", reply


def run_judge(predictions: pd.DataFrame, run_dir: Path, model_id: str) -> pd.DataFrame:
    """Judge predictions that have no cached verdict, then return all verdicts."""
    path = run_dir / "judgments.jsonl"
    done = set()
    if path.exists():
        done = set(read_jsonl(path)[KEY].itertuples(index=False, name=None))

    pending = [row for row in predictions.itertuples() if (row.qid, row.setting) not in done]
    if pending:
        import torch

        judge = Judge(model_id)
        with open(path, "a", encoding="utf-8") as handle:
            for row in pending:
                correct, reply = judge(row.question, row.gold_answer, row.prediction)
                record = {"qid": row.qid, "setting": row.setting, "correct": correct, "reply": reply, "judge": model_id}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
        del judge
        torch.cuda.empty_cache()
    return read_jsonl(path)[KEY + ["correct"]]


def apply_overrides(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Replace judge verdicts with reviewed ones, keeping the original in ``judge_correct``."""
    df = df.assign(judge_correct=df["correct"])
    if not path.exists():
        return df
    overrides = pd.read_csv(path).set_index(KEY)["correct"]
    keys = pd.MultiIndex.from_frame(df[KEY])
    unknown = overrides.index.difference(keys)
    if len(unknown):
        raise ValueError(f"Overrides do not match any prediction: {list(unknown)}")
    df["correct"] = overrides.reindex(keys).where(lambda s: s.notna(), df["correct"].values).astype(bool).values
    return df


def reuse_baseline_scores(predictions: pd.DataFrame, baseline_dir: Path) -> pd.DataFrame:
    """Carry over the exact graded answer and the baseline's judge overrides."""
    source = read_jsonl(baseline_dir / "predictions.jsonl")
    if set(source["model_id"]) != set(predictions["model_id"]):
        raise ValueError("The baseline and routed predictions use different answer models.")

    match_columns = KEY + ["question", "gold_answer", "prediction"]
    score_columns = ["correct", "judge_correct", "token_f1", "bertscore_f1"]
    cached = pd.read_csv(
        baseline_dir / "per_example.csv",
        usecols=match_columns + score_columns,
        dtype={name: str for name in match_columns},
        keep_default_na=False,
    )
    if cached.duplicated(KEY).any():
        raise ValueError("Baseline scores must have one row per question and setting.")
    df = predictions.merge(cached, on=match_columns, how="left", validate="one_to_one", indicator=True)
    missing = df.loc[df["_merge"] != "both", KEY]
    if not missing.empty:
        raise ValueError(f"No matching graded baseline answer for {missing.iloc[0].tolist()}")
    return df.drop(columns="_merge")


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Compute one row of metrics per subset, question type and setting."""
    groups = list(itertools.product(QUESTION_TYPES, SETTINGS))
    if "route_correct" in df.columns:
        groups.append(("ALL", "ALL"))

    rows = []
    for subset, select in SUBSETS.items():
        subset_rows = select(df)
        for question_type, setting in groups:
            group = subset_rows
            if setting != "ALL":
                group = group[group["setting"] == setting]
            if question_type != "ALL":
                group = group[group["question_type"] == question_type]
            if group.empty and setting != "ALL":
                continue
            low, high = wilson_interval(int(group["correct"].sum()), len(group))
            metrics = {
                "subset": subset,
                "question_type": question_type,
                "setting": setting,
                "n": len(group),
                "judge_accuracy": group["correct"].mean(),
                "ci95_low": low,
                "ci95_high": high,
                "token_f1": group["token_f1"].mean(),
                "bertscore_f1": group["bertscore_f1"].mean(),
                "mean_input_tokens": group["input_tokens"].mean(),
                "mean_latency_s": group["latency_s"].mean(),
                "audio_usage_rate": group["setting"].ne(TRANSCRIPT_ONLY).mean(),
            }
            if setting == "ALL":
                metrics["routing_accuracy"] = group["route_correct"].mean()
                metrics["audio_gate_accuracy"] = group["audio_gate_correct"].mean()
                if "router_latency_s" in group.columns:
                    metrics["mean_router_latency_s"] = group["router_latency_s"].mean()
            rows.append(metrics)
    return pd.DataFrame(rows)


def pairwise_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Compare settings on the same questions with an exact McNemar test."""
    rows = []
    for subset, select in SUBSETS.items():
        for question_type in QUESTION_TYPES:
            group = select(df)
            if question_type != "ALL":
                group = group[group["question_type"] == question_type]
            table = group.pivot(index="qid", columns="setting", values="correct").dropna()
            for a, b in itertools.combinations(SETTINGS, 2):
                if a not in table or b not in table or table.empty:
                    continue
                a_only = int((table[a].astype(bool) & ~table[b].astype(bool)).sum())
                b_only = int((table[b].astype(bool) & ~table[a].astype(bool)).sum())
                rows.append(
                    {
                        "subset": subset,
                        "question_type": question_type,
                        "setting_a": a,
                        "setting_b": b,
                        "n": len(table),
                        "only_a_correct": a_only,
                        "only_b_correct": b_only,
                        "mcnemar_p": mcnemar_exact(a_only, b_only),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--judge-model", default="Qwen/Qwen2-7B-Instruct")
    parser.add_argument("--baseline-dir", type=Path, help="Reuse per-example grades for replayed answers")
    args = parser.parse_args()

    predictions = read_jsonl(args.run_dir / "predictions.jsonl").fillna({"prediction": ""})
    is_router_run = "router" in predictions.columns
    if is_router_run:
        if predictions["router"].fillna("").eq("").any():
            parser.error("predictions.jsonl mixes rows with and without a router")
        if predictions["router"].nunique() != 1 or predictions["qid"].duplicated().any():
            parser.error("a router run must contain one router and at most one prediction per question")
        predictions["predicted_route"] = predictions["setting"].map(
            {setting: route for route, setting in SETTINGS_BY_ROUTE.items()}
        )
        annotated_routes = predictions["question_type"].str.strip().str.upper()
        if predictions["predicted_route"].isna().any() or not annotated_routes.isin(SETTINGS_BY_ROUTE).all():
            parser.error("router predictions contain an unknown setting or annotated route")
        predictions["route_correct"] = predictions["predicted_route"].eq(annotated_routes)
        predictions["uses_audio"] = predictions["setting"].ne(TRANSCRIPT_ONLY)
        predictions["audio_gate_correct"] = predictions["uses_audio"].eq(annotated_routes.ne("TEXT"))

    if args.baseline_dir is not None:
        if (
            not is_router_run
            or "prediction_source" not in predictions.columns
            or not predictions["prediction_source"].eq("baseline").all()
        ):
            parser.error("--baseline-dir requires predictions from router replay")
        try:
            df = reuse_baseline_scores(predictions, args.baseline_dir)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    else:
        from bert_score import score as bert_score

        df = predictions.merge(run_judge(predictions, args.run_dir, args.judge_model), on=KEY, validate="one_to_one")
        df = apply_overrides(df, args.run_dir / "judge_overrides.csv")

        df["token_f1"] = [token_f1(p, g) for p, g in zip(df["prediction"], df["gold_answer"])]
        df["bertscore_f1"] = bert_score(
            df["prediction"].tolist(), df["gold_answer"].tolist(), lang="en"
        )[2].numpy()

    columns = ["qid", "question_type", "review_status", "setting", "question", "gold_answer", "prediction",
               "correct", "judge_correct", "token_f1", "bertscore_f1"]  # fmt: skip
    if is_router_run:
        columns.extend(["router", "predicted_route", "route_correct", "uses_audio", "audio_gate_correct"])
        columns.extend(
            name
            for name in (
                "router_method", "router_model_id", "router_device", "router_audio_route",
                "router_artifact", "router_encoder", "router_latency_s",
            )
            if name in df.columns
        )
    df[columns].sort_values(KEY).to_csv(args.run_dir / "per_example.csv", index=False)

    summary = summarize(df)
    pairwise = pairwise_tests(df)
    summary.to_csv(args.run_dir / "summary.csv", index=False, float_format="%.4f")
    pairwise.to_csv(args.run_dir / "pairwise_tests.csv", index=False, float_format="%.4f")
    print(summary.round(3).to_string(index=False))
    print(pairwise.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
