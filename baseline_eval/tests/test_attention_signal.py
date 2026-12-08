import numpy as np

from adamoss.attention_probe import span_mass
from adamoss.attention_signal import audio_share


def test_span_mass_sums_keys_by_span():
    labels = np.array([3, 0, 0, 1, 2])  # other, audio, audio, transcript, question
    attention = np.array([[0.1, 0.2, 0.3, 0.15, 0.25]])
    np.testing.assert_allclose(span_mass(attention, labels), [[0.5, 0.15, 0.25, 0.1]])


def test_audio_share_mass_and_density():
    # One example, one layer, two heads; spans: audio, transcript, question, other.
    mass = np.array([[[[0.3, 0.1, 0.0, 0.6], [0.3, 0.1, 0.0, 0.6]]]])
    tokens = np.array([[6, 1, 1, 10]])
    np.testing.assert_allclose(audio_share(mass, tokens, density=False), [[0.75]])
    # Per token: audio 0.6 / 6 = 0.1, transcript 0.2 / 1 = 0.2.
    np.testing.assert_allclose(audio_share(mass, tokens, density=True), [[1 / 3]])
