import pandas as pd
import pytest

from adamoss.prompts import SETTINGS_BY_ROUTE
from adamoss.routers import ZERO_SHOT_METHOD
from adamoss.routing_analysis import analyze_baseline, compare_audio_gate


def test_comparing_audio_settings_keeps_the_same_gate_decisions():
    questions = {
        "text": (True, False, False),
        "audio": (False, True, False),
        "both": (False, False, True),
        "wrong": (False, False, False),
    }
    scores = pd.DataFrame([
        {"qid": qid, "question": f"{qid}?", "question_type": "BOTH",
         "setting": SETTINGS_BY_ROUTE[route], "correct": correct}
        for qid, grades in questions.items()
        for route, correct in zip(SETTINGS_BY_ROUTE, grades)
    ])
    routing = pd.DataFrame([
        {"qid": qid, "question": f"{qid}?", "predicted_route": "TEXT" if qid == "text" else "BOTH",
         "router_method": ZERO_SHOT_METHOD, "router_audio_route": "BOTH"}
        for qid in reversed(questions)
    ])
    details, _ = analyze_baseline(scores)
    comparison = compare_audio_gate(details, scores, routing)

    assert comparison["n_audio"].tolist() == [3, 3]
    assert comparison["correct"].tolist() == [2, 2]
    assert comparison["only_this_policy_correct"].tolist() == [1, 1]

    with pytest.raises(ValueError, match="same set of question IDs"):
        compare_audio_gate(details, scores, routing.iloc[1:])

    routing.loc[0, "question"] = "Different question?"
    with pytest.raises(ValueError, match="Question text differs"):
        compare_audio_gate(details, scores, routing)
