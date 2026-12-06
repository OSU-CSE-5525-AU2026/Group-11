"""Interfaces for selecting the input modality for a question."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from inspect import signature
from pathlib import Path
from typing import Any, Literal, cast, get_args

Route = Literal["TEXT", "AUDIO", "BOTH"]
ROUTES = get_args(Route)


def validate_route(value: str, context: str) -> Route:
    route = value.strip().upper()
    if route not in ROUTES:
        raise ValueError(f"{context}: invalid route {value!r}")
    return cast(Route, route)


class Router(ABC):
    """Choose a modality for a single QA example."""

    @abstractmethod
    def route(self, example_id: str, question: str) -> Route:
        """Return the modality to use for the question."""


class OracleRouter(Router):
    """Choose the annotated modality for each example ID."""

    def __init__(self, routes_by_id: Mapping[str, str]) -> None:
        self._routes_by_id = dict(routes_by_id)

    def route(self, example_id: str, question: str) -> Route:
        return validate_route(self._routes_by_id[example_id], example_id)


DEFAULT_ROUTER_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

ZERO_SHOT_METHOD = "audio-gate-v1"

AUDIO_GATE_PROMPT = """\
Classify this question about a recorded conversation by the evidence it asks for.
Assume the transcript gives the words spoken, including the dialogue, but no sound.

Text: The answer asks about spoken words, names, actions described in dialogue,
or other facts recoverable from a written transcript.
Audio: The answer depends on how something sounded: vocal tone, emphasis, pace,
pauses, pitch, speaker voices, or audible events. If any part asks about a sound
or vocal delivery, choose Audio.

Question: {question}

Respond with exactly one word: Text or Audio."""


class ZeroShotRouter(Router):
    """Detect whether the question calls for audible evidence."""

    def __init__(
        self, model_id: str = DEFAULT_ROUTER_MODEL_ID, device: str = "cpu",
        audio_route: Literal["AUDIO", "BOTH"] = "BOTH",
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self._device = device
        self._audio_route = audio_route
        self._tokenizer = AutoTokenizer.from_pretrained(model_id)
        self._choice_tokens = []
        for answer in ("Text", "Audio"):
            tokens = self._tokenizer.encode(answer, add_special_tokens=False)
            if len(tokens) != 1:
                raise ValueError(f"{model_id} must encode Text and Audio as single tokens.")
            self._choice_tokens.append(tokens[0])
        self._model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto").to(device)
        self._forward_kwargs = (
            {"logits_to_keep": 1} if "logits_to_keep" in signature(self._model.forward).parameters else {}
        )
        self._model.eval()

    def route(self, example_id: str, question: str) -> Route:
        return self._audio_route if self.needs_audio(question) else "TEXT"

    def needs_audio(self, question: str) -> bool:
        messages = [{"role": "user", "content": AUDIO_GATE_PROMPT.format(question=question)}]
        inputs = self._tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_tensors="pt", return_dict=True
        ).to(self._device)
        with self._torch.inference_mode():
            logits = self._model(**inputs, use_cache=False, **self._forward_kwargs).logits[0, -1]
            index = logits[self._choice_tokens].argmax().item()
        return index == 1


def route_with_fallback(
    router: Router, oracle: OracleRouter, example_id: str, question: str
) -> tuple[Route, bool]:
    """Return the selected modality and whether the oracle was used as fallback."""
    try:
        return router.route(example_id, question), False
    except NotImplementedError:
        return oracle.route(example_id, question), True


class LogisticRegressionRouter(Router):
    """Question-only logistic regression router loaded from a trained artifact."""

    def __init__(self, model_path: Path | str) -> None:
        try:
            import joblib
        except ImportError as error:
            raise RuntimeError("Install the learned-router dependencies from requirements.txt") from error

        self.model_path = Path(model_path)
        artifact = joblib.load(self.model_path)
        if artifact.get("artifact_version") != 1:
            raise ValueError(f"Unsupported router artifact: {self.model_path}")
        if artifact.get("classifier_type") != "logistic-regression":
            raise ValueError(f"{self.model_path} is not a logistic regression router")
        self.encoder_type = artifact["encoder_type"]
        self.classifier = artifact["classifier"]
        self.vectorizer = artifact.get("vectorizer")
        self.embedding_model_id = artifact.get("embedding_model_id")
        self._embedding_model: Any | None = None

    def _encode(self, questions: list[str]) -> Any:
        if self.encoder_type == "tfidf":
            return self.vectorizer.transform(questions)
        if self.encoder_type != "sentence-transformer":
            raise ValueError(f"Unknown encoder type in {self.model_path}: {self.encoder_type!r}")
        if self._embedding_model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise RuntimeError(
                    "This artifact requires the sentence-transformers package."
                ) from error
            self._embedding_model = SentenceTransformer(self.embedding_model_id)
        return self._embedding_model.encode(
            questions,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def route(self, example_id: str, question: str) -> Route:
        prediction = self.classifier.predict(self._encode([question]))[0]
        return validate_route(str(prediction), example_id)


class AttentionRouter(Router):
    def route(self, example_id: str, question: str) -> Route:
        raise NotImplementedError("The attention router has not been implemented.")
