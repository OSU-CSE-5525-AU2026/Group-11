"""Train the question-only logistic regression router."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from adamoss.data import load_examples
from adamoss.routers import ROUTES, LogisticRegressionRouter


def load_labeled_questions(path: Path) -> pd.DataFrame:
    """Read the generated router CSV or the MELD QA benchmark."""
    frame = pd.read_csv(path)
    if "audio_video_file" in frame and "question_type" in frame:
        examples = load_examples(path)
        return pd.DataFrame(
            {
                "qid": [example.qid for example in examples],
                "question": [example.question for example in examples],
                "label": [example.question_type.upper() for example in examples],
            }
        )
    if "question" not in frame or "label" not in frame:
        raise ValueError(f"{path} needs 'question' and 'label' columns")
    qids = frame.get("qid", frame.get("id", pd.Series(range(len(frame)), index=frame.index)))
    result = pd.DataFrame(
        {
            "qid": qids.astype(str),
            "question": frame["question"].fillna("").astype(str).str.strip(),
            "label": frame["label"].fillna("").astype(str).str.strip().str.upper(),
        }
    )
    result = result[result["question"].ne("")].reset_index(drop=True)
    invalid = sorted(set(result["label"]) - set(ROUTES))
    if invalid:
        raise ValueError(f"{path} contains invalid route labels: {invalid}")
    return result


def evaluate(
    classifier: LogisticRegression, features: Any, data: pd.DataFrame
) -> tuple[dict, pd.DataFrame]:
    predictions = classifier.predict(features)
    probabilities = classifier.predict_proba(features)
    metrics = {
        "n": len(data),
        "accuracy": accuracy_score(data["label"], predictions),
        "macro_f1": f1_score(data["label"], predictions, average="macro"),
        "labels": list(ROUTES),
        "confusion_matrix": confusion_matrix(data["label"], predictions, labels=ROUTES).tolist(),
        "classification_report": classification_report(
            data["label"], predictions, labels=ROUTES, output_dict=True, zero_division=0
        ),
    }
    output = data.rename(columns={"label": "annotated_route"}).copy()
    output["predicted_route"] = predictions
    for index, label in enumerate(classifier.classes_):
        output[f"prob_{str(label).lower()}"] = probabilities[:, index]
    return metrics, output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--eval-csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--encoder", choices=("sentence-transformer", "tfidf"), default="tfidf"
    )
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=5525)
    args = parser.parse_args()

    all_train = load_labeled_questions(args.train_csv)
    if args.eval_csv:
        train, evaluation = all_train, load_labeled_questions(args.eval_csv)
        evaluation_name = "external"
    else:
        train, evaluation = train_test_split(
            all_train,
            test_size=args.test_size,
            random_state=args.seed,
            stratify=all_train["label"],
        )
        evaluation_name = "held-out"

    vectorizer = None
    if args.encoder == "tfidf":
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_features=20_000, sublinear_tf=True
        )
        train_features = vectorizer.fit_transform(train["question"])
        eval_features = vectorizer.transform(evaluation["question"])
    else:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            parser.error(
                "--encoder sentence-transformer requires: pip install sentence-transformers"
            )
        encoder = SentenceTransformer(args.embedding_model)
        train_features = encoder.encode(
            train["question"].tolist(),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        eval_features = encoder.encode(
            evaluation["question"].tolist(),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

    classifier = LogisticRegression(
        max_iter=2_000, class_weight="balanced", random_state=args.seed
    )
    classifier.fit(train_features, train["label"])
    metrics, predictions = evaluate(classifier, eval_features, evaluation)
    metrics.update(
        {
            "evaluation": evaluation_name,
            "train_n": len(train),
            "train_csv": str(args.train_csv),
            "eval_csv": str(args.eval_csv) if args.eval_csv else None,
            "classifier": "logistic-regression",
            "encoder": args.encoder,
            "embedding_model": (
                args.embedding_model if args.encoder == "sentence-transformer" else None
            ),
            "seed": args.seed,
        }
    )

    artifact = {
        "artifact_version": 1,
        "classifier_type": "logistic-regression",
        "encoder_type": args.encoder,
        "embedding_model_id": (
            args.embedding_model if args.encoder == "sentence-transformer" else None
        ),
        "vectorizer": vectorizer,
        "classifier": classifier,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = args.output_dir / "router.joblib"
    joblib.dump(artifact, artifact_path)

    router = LogisticRegressionRouter(artifact_path)
    timed_routes = []
    latencies = []
    for row in evaluation.itertuples(index=False):
        start = time.perf_counter()
        timed_routes.append(router.route(row.qid, row.question))
        latencies.append((time.perf_counter() - start) * 1000)
    if timed_routes != predictions["predicted_route"].tolist():
        raise RuntimeError("Saved router predictions differ from training-time predictions")
    predictions["router_cpu_ms"] = latencies

    predictions.to_csv(args.output_dir / "eval_predictions.csv", index=False)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved router to {artifact_path}")
    print(f"{evaluation_name} accuracy: {metrics['accuracy']:.3f}")
    print(f"{evaluation_name} macro F1: {metrics['macro_f1']:.3f}")
    print(pd.DataFrame(metrics["confusion_matrix"], index=ROUTES, columns=ROUTES))


if __name__ == "__main__":
    main()
