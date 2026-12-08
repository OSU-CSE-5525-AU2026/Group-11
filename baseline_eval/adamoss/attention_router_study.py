"""Evaluate attention-based modality dropping against the fixed and learned routers.

A modality-level GemFilter reads the audio + transcript prompt up to decoder layer r,
measures how the attention splits between audio and transcript, and then answers with
one of the three input settings:

    audio share < t_low    drop the audio       (transcript_only)
    audio share > t_high   drop the transcript  (audio_only)
    otherwise              keep both            (audio_and_transcript)

Accuracy is replayed from the saved, graded answers of each setting, so only the probe
had to run. Cost is in FLOPs per question, from a ``--count-flops`` baseline run:

    rerun    probe (audio encoder + layers 0..r) + a full new request in the chosen setting
    resume   as rerun, except that a "keep both" decision continues from layer r, so the
             probe work is reused instead of being paid twice

Thresholds, the layer and the share variant are chosen by repeated, stratified
cross-validation, since only 231 questions exist. ``--lambdas`` trades accuracy for
FLOPs during that selection. A logistic regression on the same attention features
(alone and with the TF-IDF router's probabilities) is cross-validated the same way.

Length control: in this dataset, transcript and clip length alone predict the
annotated modality. The same rules are therefore also fitted on token counts
(transcript tokens and audio tokens, known before any model runs, so they cost no
probe FLOPs). An attention router is only useful if it beats this control.

    python -m adamoss.attention_router_study --model-key qwen
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from adamoss.attention_probe import SPANS
from adamoss.attention_signal import audio_share
from adamoss.metrics import mcnemar_exact
from adamoss.prompts import AUDIO_AND_TRANSCRIPT, AUDIO_ONLY, SETTINGS_BY_ROUTE, TRANSCRIPT_ONLY

ROUTES = ("TEXT", "AUDIO", "BOTH")
TEXT, AUDIO, BOTH = range(3)
SETTING_COLUMNS = [SETTINGS_BY_ROUTE[route] for route in ROUTES]
VARIANTS = {f"{q}/{n}": (q, n == "density") for q in ("last", "question") for n in ("mass", "density")}
QUANTILES = np.linspace(0, 1, 21)

MODELS = {
    "qwen": ("Qwen/Qwen2.5-Omni-7B", "qwen-full-231", "qwen-flops-231"),
    "gemma": ("google/gemma-4-E4B-it", "gemma-full-231", "gemma-flops-231"),
    "qwen2-audio": ("Qwen/Qwen2-Audio-7B-Instruct", "qwen2-audio-full-231", "qwen2-audio-full-231"),
}


class Study:
    """Per-question grades, costs and attention features for one answer model."""

    def __init__(self, probe_dir: Path, baseline_dir: Path, flops_dir: Path, model_id: str) -> None:
        probe = np.load(probe_dir / "probe.npz")
        self.qids = probe["qids"]
        self.question_type = probe["question_type"]
        self.labels = np.array([ROUTES.index(t) for t in self.question_type])
        self.shares = {
            name: audio_share(probe[query], probe["span_tokens"], density) for name, (query, density) in VARIANTS.items()
        }
        self.num_layers = probe["last"].shape[1]
        # probe_flops[n, r]: audio encoder plus decoder layers 0..r on the audio + transcript prompt.
        self.probe_flops = probe["flops_audio_encoder"][:, None] + np.cumsum(probe["flops_layers"], axis=1)
        tokens = probe["span_tokens"].astype(float)
        self.lengths = np.log(tokens[:, [SPANS.index("audio"), SPANS.index("transcript"), SPANS.index("question")]])
        # Feature banks for threshold rules: values[n, k] and the probe cost of reading column k.
        self.banks = {f"attention:{name}": (share, self.probe_flops) for name, share in self.shares.items()}
        length_columns = np.stack([tokens[:, SPANS.index("transcript")], tokens[:, SPANS.index("audio")]], axis=1)
        # Both signs, because the rule sends low values to TEXT.
        self.banks["length"] = (np.concatenate([length_columns, -length_columns], axis=1), np.zeros((len(tokens), 4)))

        grades = pd.read_csv(baseline_dir / "per_example.csv", usecols=["qid", "setting", "correct"])
        self.correct = grades.pivot(index="qid", columns="setting", values="correct").reindex(self.qids)[
            SETTING_COLUMNS
        ].to_numpy(bool)

        records = [json.loads(line) for line in open(flops_dir / "predictions.jsonl", encoding="utf-8")]
        saved = {(r["qid"], r["setting"]): r for r in map(json.loads, open(baseline_dir / "predictions.jsonl"))}
        flops = pd.DataFrame(records)
        if set(flops["model_id"]) != {model_id}:
            raise SystemExit(f"{flops_dir} is not a {model_id} run")
        changed = [(r["qid"], r["setting"]) for r in records if r["prediction"] != saved[(r["qid"], r["setting"])]["prediction"]]
        self.changed_predictions = changed
        self.flops = flops.pivot(index="qid", columns="setting", values="flops_total").reindex(self.qids)[
            SETTING_COLUMNS
        ].to_numpy(float)
        if np.isnan(self.flops).any() or np.isnan(self.correct.astype(float)).any():
            raise SystemExit("Grades or FLOPs are missing for some probed questions")
        self.flops_components = flops

    # ---- evaluating a routing --------------------------------------------------------------
    def outcome(self, routes: np.ndarray, probe: np.ndarray | None = None) -> dict:
        """``probe[i]`` is the routing probe's FLOPs for question i (None: no probe)."""
        rows = np.arange(len(routes))
        correct = self.correct[rows, routes]
        answer_flops = self.flops[rows, routes]
        probe = np.zeros(len(routes)) if probe is None else probe
        rerun = answer_flops + probe
        resume = np.where(routes == BOTH, np.maximum(answer_flops, probe), rerun)
        return {"correct": correct, "flops_rerun": rerun, "flops_resume": resume}

    # ---- threshold rule ----------------------------------------------------------------------
    def threshold_candidates(self, train: np.ndarray, allowed: str, banks: list[str]):
        """Yield (bank, column, pairs of (t_low, t_high)) with thresholds at training quantiles."""
        for name in banks:
            share = self.banks[name][0]
            for layer in range(share.shape[1]):
                cuts = np.unique(np.quantile(share[train, layer], QUANTILES))
                cuts = np.concatenate([[-np.inf], cuts, [np.inf]])
                if allowed == "drop-audio":  # TEXT or BOTH
                    pairs = [(low, np.inf) for low in cuts]
                elif allowed == "forced":  # TEXT or AUDIO, one cut
                    pairs = [(cut, cut) for cut in cuts]
                else:
                    pairs = [(low, high) for low, high in itertools.product(cuts, cuts) if low <= high]
                yield name, layer, pairs

    def apply_threshold(self, rows: np.ndarray, name: str, layer: int, low: float, high: float):
        values, cost = self.banks[name]
        share = values[rows, layer]
        return np.where(share < low, TEXT, np.where(share > high, AUDIO, BOTH)), cost[rows, layer]

    def fit_threshold(self, train: np.ndarray, allowed: str, lam: float, banks: list[str]) -> tuple:
        reference = self.flops[train, BOTH].mean()
        best, best_score = None, -np.inf
        rows = np.arange(len(train))
        for name, layer, pairs in self.threshold_candidates(train, allowed, banks):
            values, probe_cost = self.banks[name]
            share = values[train, layer][:, None]
            low = np.array([p[0] for p in pairs])[None, :]
            high = np.array([p[1] for p in pairs])[None, :]
            routes = np.where(share < low, TEXT, np.where(share > high, AUDIO, BOTH))  # [n, pairs]
            correct = self.correct[train][rows[:, None], routes].mean(0)
            cost = (self.flops[train][rows[:, None], routes] + probe_cost[train, layer][:, None]).mean(0)
            score = correct - lam * cost / reference
            index = int(score.argmax())
            # Ties: the earlier variant/layer wins, which favours cheaper (shallower) probes.
            if score[index] > best_score + 1e-12:
                best_score, best = score[index], (name, layer, *pairs[index])
        return best

    # ---- learned rule --------------------------------------------------------------------------
    def attention_features(self, max_layer: int) -> np.ndarray:
        return np.concatenate([share[:, : max_layer + 1] for share in self.shares.values()], axis=1)


def cross_validate(study: Study, fit_predict, repeats: int, seed: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return out-of-fold routes and probe FLOPs, one vector each per repeat.

    ``fit_predict(train, test)`` returns the test routes and their probe FLOPs.
    """
    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed)
    n = len(study.qids)
    routings, probes = [], []
    for fold, (train, test) in enumerate(splitter.split(np.zeros(n), study.labels)):
        if fold % 5 == 0:
            routings.append(np.full(n, -1))
            probes.append(np.zeros(n))
        routings[-1][test], probes[-1][test] = fit_predict(train, test)
    return routings, probes


def summarize(
    study: Study, policy: str, routings: list[np.ndarray], probes: list[np.ndarray] | None = None,
    extra: dict | None = None,
) -> dict:
    probes = probes or [None] * len(routings)
    outcomes = [study.outcome(routes, probe) for routes, probe in zip(routings, probes)]
    correct = np.array([o["correct"].sum() for o in outcomes])
    both = study.correct[:, BOTH]
    first = outcomes[0]["correct"]
    counts = Counter(routings[0].tolist())
    reference = study.flops[:, BOTH].mean()
    rerun = np.mean([o["flops_rerun"].mean() for o in outcomes])
    resume = np.mean([o["flops_resume"].mean() for o in outcomes])
    return {
        "policy": policy,
        "n": len(study.qids),
        "correct_mean": round(float(correct.mean()), 2),
        "correct_sd": round(float(correct.std()), 2),
        "accuracy": round(float(correct.mean() / len(study.qids)), 4),
        "three_way_matches": int((routings[0] == study.labels).sum()),
        "text_routes": counts.get(TEXT, 0),
        "audio_routes": counts.get(AUDIO, 0),
        "both_routes": counts.get(BOTH, 0),
        "audio_requests": counts.get(AUDIO, 0) + counts.get(BOTH, 0),
        "mean_tflops_rerun": round(rerun / 1e12, 4),
        "mean_tflops_resume": round(resume / 1e12, 4),
        "flops_saved_vs_both_rerun": round(1 - rerun / reference, 4),
        "flops_saved_vs_both_resume": round(1 - resume / reference, 4),
        "gained_vs_both": int((first & ~both).sum()),
        "lost_vs_both": int((~first & both).sum()),
        "mcnemar_vs_both_p": round(mcnemar_exact(int((first & ~both).sum()), int((~first & both).sum())), 4),
        **(extra or {}),
    }


def tfidf_probabilities(artifact: Path, questions: list[str]) -> tuple[np.ndarray, np.ndarray]:
    from adamoss.routers import LogisticRegressionRouter

    router = LogisticRegressionRouter(artifact)
    encoded = router._encode(questions)
    order = [list(router.classifier.classes_).index(route) for route in ROUTES]
    probabilities = router.classifier.predict_proba(encoded)[:, order]
    return probabilities, probabilities.argmax(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-key", choices=tuple(MODELS), required=True)
    parser.add_argument("--qa-csv", type=Path, default=Path("data/meld_qa.csv"))
    parser.add_argument("--tfidf-artifact", type=Path, default=Path("results/router_models/tfidf-logistic/router.joblib"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/attention_router"))
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2])
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    model_id, baseline, flops_run = MODELS[args.model_key]
    study = Study(
        Path("results/attention_probe") / args.model_key, Path("results/baselines") / baseline,
        Path("results/baselines") / flops_run, model_id,
    )
    if study.changed_predictions:
        print(f"Warning: {len(study.changed_predictions)} FLOP-run answers differ from the graded answers; "
              "grades are taken from the saved baseline.", flush=True)
    n = len(study.qids)
    rows = []

    # Fixed and existing policies (no probe).
    for policy, route in (("always_text", TEXT), ("always_audio", AUDIO), ("always_both", BOTH)):
        rows.append(summarize(study, policy, [np.full(n, route)]))
    rows.append(summarize(study, "annotation_oracle", [study.labels]))
    from adamoss.data import load_examples

    questions = {e.qid: e.question for e in load_examples(args.qa_csv)}
    question_text = [questions[qid] for qid in study.qids]
    tfidf_proba, tfidf_routes = tfidf_probabilities(args.tfidf_artifact, question_text)
    rows.append(summarize(study, "tfidf_logistic_regression", [tfidf_routes]))
    best_possible = np.where(study.correct[:, TEXT], TEXT, np.where(study.correct[:, AUDIO], AUDIO, BOTH))
    rows.append(summarize(study, "post_hoc_cheapest_correct (ceiling)", [best_possible]))

    # Threshold rules, cross-validated: attention features versus the length control.
    attention_banks = [name for name in study.banks if name.startswith("attention:")]
    chosen = []
    for source, banks in (("attention", attention_banks), ("length", ["length"])):
        for allowed, lam in itertools.product(("three-way", "drop-audio", "forced"), args.lambdas):
            fits = []

            def fit_predict(train, test, allowed=allowed, lam=lam, banks=banks):
                fit = study.fit_threshold(train, allowed, lam, banks)
                fits.append(fit)
                return study.apply_threshold(test, *fit)

            routings, probes = cross_validate(study, fit_predict, args.repeats, args.seed)
            common = Counter((f[0], f[1]) for f in fits).most_common(1)[0][0]
            rows.append(summarize(
                study, f"{source}_threshold[{allowed}, lambda={lam}]", routings, probes,
                {"probe": f"{common[0]} column {common[1]} (most chosen)"},
            ))
            chosen.extend({"source": source, "rule": allowed, "lambda": lam, "bank": f[0], "column": f[1],
                           "t_low": f[2], "t_high": f[3]} for f in fits)

    # Logistic regression on annotation labels, cross-validated with the same folds.
    no_probe = np.zeros(n)
    feature_sets = {"length": (study.lengths, no_probe), "length + tfidf": (np.hstack([study.lengths, tfidf_proba]), no_probe)}
    for max_layer in sorted({study.num_layers // 4 - 1, study.num_layers // 2 - 1, study.num_layers - 1}):
        attention = study.attention_features(max_layer)
        cost = study.probe_flops[:, max_layer]
        feature_sets[f"attention 0-{max_layer}"] = (attention, cost)
        feature_sets[f"attention 0-{max_layer} + length"] = (np.hstack([attention, study.lengths]), cost)
        feature_sets[f"attention 0-{max_layer} + length + tfidf"] = (np.hstack([attention, study.lengths, tfidf_proba]), cost)
    # Two training targets: the annotated route, and the outcome target (the cheapest
    # setting whose answer was graded correct, or transcript-only when none was).
    outcome_labels = np.where(study.correct[:, TEXT], TEXT, np.where(study.correct[:, BOTH], BOTH,
                              np.where(study.correct[:, AUDIO], AUDIO, TEXT)))
    for target, labels in (("annotation", study.labels), ("outcome", outcome_labels)):
        for name, (features, cost) in feature_sets.items():

            def fit_predict(train, test, features=features, cost=cost, labels=labels):
                model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
                model.fit(features[train], labels[train])
                return model.predict(features[test]), cost[test]

            routings, probes = cross_validate(study, fit_predict, args.repeats, args.seed)
            rows.append(summarize(study, f"logreg-{target}[{name}]", routings, probes))

    output_dir = args.output_dir / args.model_key
    output_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.insert(0, "model", model_id)
    table.to_csv(output_dir / "policy_comparison.csv", index=False)
    pd.DataFrame(chosen).to_csv(output_dir / "threshold_fits.csv", index=False)
    columns = ["policy", "correct_mean", "correct_sd", "audio_requests", "mean_tflops_rerun",
               "flops_saved_vs_both_rerun", "flops_saved_vs_both_resume", "mcnemar_vs_both_p"]
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print(table[columns].to_string(index=False))


if __name__ == "__main__":
    main()
