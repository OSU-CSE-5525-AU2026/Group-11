import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from adamoss.routers import LogisticRegressionRouter
from adamoss.train_router import load_labeled_questions


def test_router_training_csv_schema(tmp_path):
    path = tmp_path / "router.csv"
    path.write_text(
        "id,question,label,subtype\nR1,What words were said?,text,fact\n"
        "R2,How did it sound?,audio,tone\n"
    )
    frame = load_labeled_questions(path)
    assert frame[["qid", "label"]].values.tolist() == [["R1", "TEXT"], ["R2", "AUDIO"]]


def test_saved_logistic_router_uses_question_text(tmp_path):
    questions = [
        "what words were said",
        "what number was mentioned",
        "what was the tone",
        "did she sound angry",
    ]
    labels = ["TEXT", "TEXT", "AUDIO", "AUDIO"]
    vectorizer = TfidfVectorizer().fit(questions)
    classifier = LogisticRegression(random_state=1)
    classifier.fit(vectorizer.transform(questions), labels)
    model_path = tmp_path / "router.joblib"
    joblib.dump(
        {
            "artifact_version": 1,
            "classifier_type": "logistic-regression",
            "encoder_type": "tfidf",
            "embedding_model_id": None,
            "vectorizer": vectorizer,
            "classifier": classifier,
        },
        model_path,
    )
    assert LogisticRegressionRouter(model_path).route("q", "what was the tone") == "AUDIO"
