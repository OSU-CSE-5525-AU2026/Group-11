from unittest.mock import Mock

import pytest

from adamoss.routers import AUDIO_GATE_PROMPT, LEXICAL_EVIDENCE_PROMPT, ThreeWayZeroShotRouter


@pytest.mark.parametrize(
    ("decisions", "expected"),
    [([False], "TEXT"), ([True, False], "AUDIO"), ([True, True], "BOTH")],
)
def test_three_way_router_conditions_second_pass_on_audio(decisions, expected):
    router = object.__new__(ThreeWayZeroShotRouter)
    router._audio_tokens = [1, 2]
    router._lexical_tokens = [3, 4]
    router._second_choice = Mock(side_effect=decisions)

    question = "A question about speech."
    assert router.route("example", question) == expected
    prompts = [call.args[0] for call in router._second_choice.call_args_list]
    assert prompts == [AUDIO_GATE_PROMPT, LEXICAL_EVIDENCE_PROMPT][:len(decisions)]
    assert all(call.args[1] == question for call in router._second_choice.call_args_list)
