"""Answer every QA example under each input setting with an audio LLM.

Supports Qwen2.5-Omni (the default), Qwen2-Audio, Voxtral and Gemma models with audio,
such as google/gemma-4-E4B-it. The recipe is chosen from the model id.

Predictions are appended to ``<run-dir>/predictions.jsonl`` as they are produced, and
finished (question, setting) pairs are skipped on restart, so an interrupted job resumes.

    python -m adamoss.infer --run-model --run-dir results/baselines/qwen2.5-omni-7b

Without ``--run-model``, saved baseline predictions are replayed through the oracle router.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import librosa
import torch
from transformers import (
    AutoModelForImageTextToText,
    AutoModelForMultimodalLM,
    AutoProcessor,
    Qwen2_5OmniForConditionalGeneration,
    Qwen2_5OmniProcessor,
    Qwen2AudioForConditionalGeneration,
    VoxtralForConditionalGeneration,
)

from adamoss.data import MELD_DATA_ROOT, QAExample, load_examples
from adamoss.model_family import model_family
from adamoss.prepare_audio import SAMPLE_RATE
from adamoss.prompts import AUDIO_AND_TRANSCRIPT, AUDIO_ONLY, SETTINGS, TRANSCRIPT_ONLY, build_conversation, build_voxtral_conversation
from adamoss.routers import OracleRouter


DEFAULT_MODEL_ID = "Qwen/Qwen2.5-Omni-7B"
BASELINES_DIR = Path(__file__).resolve().parents[1] / "results" / "baselines"
BASELINE_DIRS = {
    DEFAULT_MODEL_ID: BASELINES_DIR / "qwen2.5-omni-7b-instructed",
    "google/gemma-4-E4B-it": BASELINES_DIR / "gemma-4-e4b-it",
}
SETTINGS_BY_ROUTE = {
    "TEXT": TRANSCRIPT_ONLY,
    "AUDIO": AUDIO_ONLY,
    "BOTH": AUDIO_AND_TRANSCRIPT,
}


class Answerer:
    """Shared generation loop; subclasses load a model and prepare its inputs."""

    processor: Any
    model: Any
    generator: Any
    max_new_tokens: int

    def prepare_inputs(self, example: QAExample, setting: str, audio_path: Path) -> Any:
        raise NotImplementedError

    @torch.inference_mode()
    def answer(self, example: QAExample, setting: str, audio_dir: Path) -> dict:
        inputs = self.prepare_inputs(example, setting, example.audio_path(audio_dir))
        inputs = inputs.to(self.model.device).to(self.model.dtype)
        input_tokens = inputs["input_ids"].shape[1]

        start = time.perf_counter()
        output = self.generator.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency = time.perf_counter() - start

        prediction = self.processor.decode(output[0, input_tokens:], skip_special_tokens=True).strip()
        return {"prediction": prediction, "input_tokens": input_tokens, "latency_s": round(latency, 3)}


class OmniAnswerer(Answerer):
    def __init__(self, model_id: str, max_new_tokens: int) -> None:
        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_id)
        self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="auto"
        )
        self.model.disable_talker()  # Text answers only; skips loading speech generation.
        self.model.eval()
        # The thinker produces the text. The top-level generate() needs the talker, which
        # is disabled here, and would override max_new_tokens with its own default.
        self.generator = self.model.thinker
        self.max_new_tokens = max_new_tokens

    def prepare_inputs(self, example: QAExample, setting: str, audio_path: Path) -> Any:
        conversation = build_conversation(setting, example.question, example.transcript, str(audio_path))
        prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        audio = None
        if setting != TRANSCRIPT_ONLY:
            audio = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)[0]
        return self.processor(text=prompt, audio=audio, return_tensors="pt", padding=True)


class Qwen2AudioAnswerer(OmniAnswerer):
    """Qwen2-Audio takes the same chat format and processor call as Qwen2.5-Omni."""

    def __init__(self, model_id: str, max_new_tokens: int) -> None:  # Deliberately skips OmniAnswerer.__init__.
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="auto"
        )
        self.model.eval()
        self.generator = self.model
        self.max_new_tokens = max_new_tokens


class VoxtralAnswerer(Answerer):
    def __init__(self, model_id: str, max_new_tokens: int) -> None:
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = VoxtralForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="auto"
        )
        self.model.eval()
        self.generator = self.model
        self.max_new_tokens = max_new_tokens

    def prepare_inputs(self, example: QAExample, setting: str, audio_path: Path) -> Any:
        # The processor reads the audio file itself, so no librosa step is needed.
        return self.processor.apply_chat_template(
            build_voxtral_conversation(setting, example.question, example.transcript, str(audio_path))
        )


class GemmaAnswerer(Answerer):
    def __init__(self, model_id: str, max_new_tokens: int) -> None:
        self.processor = AutoProcessor.from_pretrained(model_id)
        try:
            self.model = AutoModelForMultimodalLM.from_pretrained(model_id, dtype="auto", device_map="auto")
        except ValueError:  # Older Gemma releases such as Gemma 3n are not in this mapping.
            self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype="auto", device_map="auto")
        self.model.eval()
        self.generator = self.model
        self.max_new_tokens = max_new_tokens

    def prepare_inputs(self, example: QAExample, setting: str, audio_path: Path) -> Any:
        # The Gemma 4 model card recommends placing audio after the text.
        conversation = build_conversation(
            setting, example.question, example.transcript, str(audio_path), audio_first=False
        )
        return self.processor.apply_chat_template(
            conversation,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        )


def load_answerer(model_id: str, max_new_tokens: int) -> Answerer:
    answerer_classes = {
        "omni": OmniAnswerer,
        "qwen2audio": Qwen2AudioAnswerer,
        "voxtral": VoxtralAnswerer,
        "gemma": GemmaAnswerer,
    }
    return answerer_classes[model_family(model_id)](model_id, max_new_tokens)


def load_finished(path: Path, *, model_id: str, router: str | None) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    finished = set()
    with open(path, encoding="utf-8") as handle:
        for record in map(json.loads, handle):
            if (
                record.get("model_id") != model_id
                or record.get("router") != router
                or (router == "oracle" and record.get("prediction_source") != "model")
            ):
                raise SystemExit(
                    f"{path} contains predictions from a different model or inference mode. "
                    "Use a different --run-dir."
                )
            finished.add((record["qid"], record["setting"]))
    return finished


def replay_oracle(qa_csv: Path, baseline_dir: Path, run_dir: Path, limit: int | None) -> None:
    baseline_path = baseline_dir / "predictions.jsonl"
    if not baseline_path.is_file():
        raise SystemExit(f"Baseline predictions not found: {baseline_path}")

    predictions = {}
    with baseline_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            key = (record["qid"], record["setting"])
            if key in predictions:
                raise SystemExit(f"Duplicate baseline prediction for {key[0]} / {key[1]}")
            predictions[key] = record
    if not predictions:
        raise SystemExit(f"Baseline has no predictions: {baseline_path}")

    question_ids = list(dict.fromkeys(qid for qid, _ in predictions))[:limit]
    examples = {example.qid: example for example in load_examples(qa_csv)}
    missing_ids = [qid for qid in question_ids if qid not in examples]
    if missing_ids:
        raise SystemExit(f"Baseline questions missing from {qa_csv}: {', '.join(missing_ids)}")

    oracle = OracleRouter({qid: examples[qid].question_type for qid in question_ids})
    selected = []
    for qid in question_ids:
        route = oracle.route(qid, examples[qid].question)
        setting = SETTINGS_BY_ROUTE[route]
        record = predictions.get((qid, setting))
        if record is None:
            raise SystemExit(f"Missing baseline prediction for {qid} / {setting}")
        selected.append({**record, "router": "oracle"})

    run_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=run_dir, delete=False) as output:
        temporary_path = Path(output.name)
        try:
            for record in selected:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.close()
            temporary_path.replace(run_dir / "predictions.jsonl")
        finally:
            temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--run-model", action="store_true")
    parser.add_argument("--router", choices=("oracle", "mlp", "logistic-regression", "attention"), help="Router to use when selecting a modality")
    parser.add_argument("--baseline-dir", type=Path, help="Directory containing the baseline predictions.jsonl (defaults to the selected model's baseline)")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--qa-csv", type=Path, default=Path("data/meld_qa.csv"))
    parser.add_argument("--audio-dir", type=Path, default=MELD_DATA_ROOT / "audio")
    parser.add_argument("--settings", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--limit", type=int, help="Only use the first N questions (for smoke tests)")
    args = parser.parse_args()

    if args.router not in (None, "oracle"):
        raise SystemExit("Router mode is not implemented yet.")
    if not args.run_model:
        baseline_dir = args.baseline_dir or BASELINE_DIRS.get(args.model_id)
        if baseline_dir is None:
            parser.error(f"no saved baseline for {args.model_id}; pass --run-model or --baseline-dir")
        if args.run_dir.resolve() == baseline_dir.resolve():
            parser.error("--run-dir must differ from --baseline-dir")
        replay_oracle(args.qa_csv, baseline_dir, args.run_dir, args.limit)
        return
    examples = load_examples(args.qa_csv)[: args.limit]
    if args.router == "oracle":
        oracle = OracleRouter({example.qid: example.question_type for example in examples})
        requested = [
            (example, SETTINGS_BY_ROUTE[oracle.route(example.qid, example.question)])
            for example in examples
        ]
        route_metadata = {"router": "oracle", "prediction_source": "model"}
    else:
        requested = [(example, setting) for example in examples for setting in args.settings]
        route_metadata = {}

    predictions_path = args.run_dir / "predictions.jsonl"
    finished = load_finished(predictions_path, model_id=args.model_id, router=args.router)
    pending = [(example, setting) for example, setting in requested if (example.qid, setting) not in finished]
    print(f"{len(pending)} predictions to generate ({len(finished)} already done)", flush=True)
    if not pending:
        return

    audio_paths = dict.fromkeys(
        example.audio_path(args.audio_dir) for example, setting in pending if setting != TRANSCRIPT_ONLY
    )
    missing = [str(path) for path in audio_paths if not path.is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} audio files missing; run adamoss.prepare_audio first: {missing[:3]}")

    args.run_dir.mkdir(parents=True, exist_ok=True)
    answerer = load_answerer(args.model_id, args.max_new_tokens)
    with open(predictions_path, "a", encoding="utf-8") as handle:
        for index, (example, setting) in enumerate(pending, start=1):
            result = answerer.answer(example, setting, args.audio_dir)
            record = {**asdict(example), "setting": setting, "model_id": args.model_id, **result, **route_metadata}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"[{index}/{len(pending)}] {example.qid} {setting}: {result['prediction']!r}", flush=True)


if __name__ == "__main__":
    main()
