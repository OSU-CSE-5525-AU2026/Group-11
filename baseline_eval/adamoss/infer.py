"""Answer every QA example under each input setting with an audio LLM.

Supports Qwen2.5-Omni (the default) and Gemma 4 models with audio, such as
google/gemma-4-E4B-it.

Predictions are appended to ``<run-dir>/predictions.jsonl`` as they are produced, and
finished (question, setting) pairs are skipped on restart, so an interrupted job resumes.

    python -m adamoss.infer --run-dir results/qwen2.5-omni-7b
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from adamoss.data import QAExample, MELD_DATA_ROOT, load_examples
from adamoss.flops import count_generate_flops
from adamoss.prompts import SETTINGS, SETTINGS_BY_ROUTE, TRANSCRIPT_ONLY, build_conversation
from adamoss.routers import (
    DEFAULT_ROUTER_MODEL_ID,
    ZERO_SHOT_METHOD,
    LogisticRegressionRouter,
    OracleRouter,
    Router,
    ZeroShotRouter,
)


DEFAULT_MODEL_ID = "Qwen/Qwen2.5-Omni-7B"
BASELINES_DIR = Path(__file__).resolve().parents[1] / "results" / "baselines"
BASELINE_DIRS = {
    DEFAULT_MODEL_ID: BASELINES_DIR / "qwen-full-231",
    "google/gemma-4-E4B-it": BASELINES_DIR / "gemma-full-231",
    "Qwen/Qwen2-Audio-7B-Instruct": BASELINES_DIR / "qwen2-audio-full-231",
}


class Answerer:
    """Shared generation loop; subclasses load a model and prepare its inputs."""

    # Prompt order (see ``build_conversation``). The attention probe may change these.
    audio_first = True
    question_last = False

    processor: Any
    model: Any
    generator: Any
    max_new_tokens: int

    def prepare_inputs(self, example: QAExample, setting: str, audio_path: Path) -> Any:
        raise NotImplementedError

    def answer(self, example: QAExample, setting: str, audio_dir: Path, count_flops: bool = False) -> dict:
        import torch

        inputs = self.prepare_inputs(example, setting, example.audio_path(audio_dir))
        inputs = inputs.to(self.model.device).to(self.model.dtype)
        input_tokens = inputs["input_ids"].shape[1]
        generate_kwargs = {"max_new_tokens": self.max_new_tokens, "do_sample": False}

        start = time.perf_counter()
        with torch.inference_mode():
            output = self.generator.generate(**inputs, **generate_kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency = time.perf_counter() - start

        generated = output[0, input_tokens:]
        prediction = self.processor.decode(generated, skip_special_tokens=True).strip()
        result = {
            "prediction": prediction,
            "input_tokens": input_tokens,
            "output_tokens": int(generated.shape[0]),
            "latency_s": round(latency, 3),
        }
        if count_flops:
            # A separate, untimed pass so that counting overhead never enters latency_s.
            counted = count_generate_flops(self.generator, inputs, generate_kwargs)
            counted_output = counted.pop("output")
            result.update(counted)
            result["flops_output_matches"] = bool(torch.equal(counted_output, output))
        return result


class OmniAnswerer(Answerer):
    pass_sampling_rate = False

    def __init__(self, model_id: str, max_new_tokens: int, attn_implementation: str | None = None) -> None:
        import torch
        from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_id)
        self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="auto",
            **({"attn_implementation": attn_implementation} if attn_implementation else {}),
        )
        self.model.disable_talker()  # Text answers only; skips loading speech generation.
        self.model.eval()
        # The thinker produces the text. The top-level generate() needs the talker, which
        # is disabled here, and would override max_new_tokens with its own default.
        self.generator = self.model.thinker
        self.max_new_tokens = max_new_tokens

    def prepare_inputs(self, example: QAExample, setting: str, audio_path: Path) -> Any:
        conversation = build_conversation(
            setting, example.question, example.transcript, str(audio_path),
            audio_first=self.audio_first, question_last=self.question_last,
        )
        prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        audio = None
        if setting != TRANSCRIPT_ONLY:
            import librosa

            from adamoss.prepare_audio import SAMPLE_RATE

            audio = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)[0]
        audio_kwargs = {"sampling_rate": SAMPLE_RATE} if audio is not None and self.pass_sampling_rate else {}
        return self.processor(text=prompt, audio=audio, return_tensors="pt", padding=True, **audio_kwargs)


class Qwen2AudioAnswerer(OmniAnswerer):
    """Qwen2-Audio-Instruct. Same chat-template-then-processor flow as Qwen2.5-Omni."""

    pass_sampling_rate = True

    def __init__(self, model_id: str, max_new_tokens: int, attn_implementation: str | None = None) -> None:
        import torch
        from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="auto",
            **({"attn_implementation": attn_implementation} if attn_implementation else {}),
        )
        self.model.eval()
        self.generator = self.model
        self.max_new_tokens = max_new_tokens


class GemmaAnswerer(Answerer):
    # The Gemma 4 model card recommends placing audio after the text. The attention probe
    # can override this so that question tokens are able to attend to the audio.
    audio_first = False

    def __init__(self, model_id: str, max_new_tokens: int, attn_implementation: str | None = None) -> None:
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForMultimodalLM.from_pretrained(
            model_id, dtype="auto", device_map="auto",
            **({"attn_implementation": attn_implementation} if attn_implementation else {}),
        )
        self.model.eval()
        self.generator = self.model
        self.max_new_tokens = max_new_tokens

    def prepare_inputs(self, example: QAExample, setting: str, audio_path: Path) -> Any:
        conversation = build_conversation(
            setting, example.question, example.transcript, str(audio_path),
            audio_first=self.audio_first, question_last=self.question_last,
        )
        return self.processor.apply_chat_template(
            conversation,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        )


def load_answerer(model_id: str, max_new_tokens: int, attn_implementation: str | None = None) -> Answerer:
    name = model_id.lower()
    if "gemma" in name:
        answerer_class = GemmaAnswerer
    elif "qwen2-audio" in name:
        answerer_class = Qwen2AudioAnswerer
    else:
        answerer_class = OmniAnswerer
    return answerer_class(model_id, max_new_tokens, attn_implementation)


def load_finished(
    path: Path, *, model_id: str, router: str | None, router_model_id: str | None,
    router_artifact: str | None,
) -> dict[tuple[str, str], dict]:
    if not path.exists():
        return {}
    finished = {}
    with open(path, encoding="utf-8") as handle:
        for record in map(json.loads, handle):
            if (
                record.get("model_id") != model_id
                or record.get("router") != router
                or record.get("router_model_id") != router_model_id
                or record.get("router_artifact") != router_artifact
                or (router == "zero-shot" and record.get("router_method") != ZERO_SHOT_METHOD)
                or (router and record.get("prediction_source") != "model")
            ):
                raise SystemExit(
                    f"{path} contains predictions from a different model or inference mode. "
                    "Use a different --run-dir."
                )
            key = (record["qid"], record["setting"])
            if key in finished:
                raise SystemExit(f"Duplicate saved prediction for {key[0]} / {key[1]}")
            finished[key] = record
    return finished


def select_setting(router: Router, example: QAExample, metadata: dict) -> tuple[str, dict]:
    start = time.perf_counter()
    route = router.route(example.qid, example.question)
    latency = time.perf_counter() - start
    return SETTINGS_BY_ROUTE[route], {**metadata, "predicted_route": route, "router_latency_s": latency}


def replay_router(args: argparse.Namespace, baseline_dir: Path) -> None:
    baseline_path = baseline_dir / "predictions.jsonl"
    if not baseline_path.is_file():
        raise SystemExit(f"Baseline predictions not found: {baseline_path}")

    predictions = {}
    with baseline_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("model_id") != args.model_id or record.get("router"):
                raise SystemExit(f"{baseline_path} does not contain fixed predictions for {args.model_id}")
            key = (record["qid"], record["setting"])
            if key in predictions:
                raise SystemExit(f"Duplicate baseline prediction for {key[0]} / {key[1]}")
            predictions[key] = record
    if not predictions:
        raise SystemExit(f"Baseline has no predictions: {baseline_path}")

    question_ids = list(dict.fromkeys(qid for qid, _ in predictions))[:args.limit]
    examples = {example.qid: example for example in load_examples(args.qa_csv)}
    if args.baseline_dir is None:
        missing_predictions = examples.keys() - {qid for qid, _ in predictions}
        if missing_predictions:
            raise SystemExit(f"Default baseline is missing {len(missing_predictions)} question IDs.")
    missing_ids = [qid for qid in question_ids if qid not in examples]
    if missing_ids:
        raise SystemExit(f"Baseline questions missing from {args.qa_csv}: {', '.join(missing_ids)}")

    run_dir = args.run_dir
    output_path = run_dir / "predictions.jsonl"
    if output_path.exists():
        raise SystemExit(f"{output_path} already exists. Use a new --run-dir for replay.")

    routed_examples = [examples[qid] for qid in question_ids]
    router, metadata = build_router(args, routed_examples)
    selected = []
    for example in routed_examples:
        setting, route_metadata = select_setting(router, example, metadata)
        record = predictions.get((example.qid, setting))
        if record is None:
            raise SystemExit(f"Missing baseline prediction for {example.qid} / {setting}")
        fields = asdict(example)
        for field in ("split", "clip", "question", "transcript", "gold_answer"):
            if record.get(field) != fields[field]:
                raise SystemExit(f"{example.qid}: cached prediction has a different {field}")
        selected.append({**record, **fields, **route_metadata, "prediction_source": "baseline"})

    run_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=run_dir, delete=False) as output:
        temporary_path = Path(output.name)
        try:
            for record in selected:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.close()
            try:
                output_path.hardlink_to(temporary_path)
            except FileExistsError:
                raise SystemExit(f"{output_path} already exists. Use a new --run-dir for replay.") from None
        finally:
            temporary_path.unlink(missing_ok=True)

    print(f"Replayed {len(selected)} predictions with {args.router} from {baseline_dir}", flush=True)


def build_router(args: argparse.Namespace, examples: list[QAExample]) -> tuple[Router, dict]:
    if args.router == "oracle":
        return OracleRouter({example.qid: example.question_type for example in examples}), {"router": "oracle"}
    if args.router == "logistic-regression":
        router = LogisticRegressionRouter(args.router_artifact)
        return router, {
            "router": "logistic-regression",
            "router_artifact": str(args.router_artifact),
            "router_encoder": router.encoder_type,
        }
    return ZeroShotRouter(args.router_model_id, args.router_device, args.router_audio_route), {
        "router": "zero-shot",
        "router_method": ZERO_SHOT_METHOD,
        "router_model_id": args.router_model_id,
        "router_device": args.router_device,
        "router_audio_route": args.router_audio_route,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--run-model", action="store_true")
    parser.add_argument(
        "--router", choices=("oracle", "zero-shot", "logistic-regression", "attention"),
        help="Router to use when selecting a modality",
    )
    parser.add_argument("--router-model-id", default=DEFAULT_ROUTER_MODEL_ID, help="Text model for the zero-shot router")
    parser.add_argument(
        "--router-artifact", type=Path,
        help="router.joblib produced by adamoss.train_router",
    )
    parser.add_argument("--router-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--router-audio-route", choices=("AUDIO", "BOTH"), default="BOTH",
        help="Answering setting for the questions the zero-shot gate sends to audio",
    )
    parser.add_argument("--baseline-dir", type=Path, help="Directory containing the baseline predictions.jsonl (defaults to the selected model's baseline)")
    parser.add_argument("--model-id", choices=tuple(BASELINE_DIRS), default=DEFAULT_MODEL_ID)
    parser.add_argument("--qa-csv", type=Path, default=Path("data/meld_qa.csv"))
    parser.add_argument("--audio-dir", type=Path, default=MELD_DATA_ROOT / "audio")
    parser.add_argument("--settings", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--limit", type=int, help="Only use the first N questions (for smoke tests)")
    parser.add_argument(
        "--count-flops", action="store_true",
        help="Also record FLOPs per request (total, prefill/decode, per component) in an untimed extra pass",
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.router == "logistic-regression" and args.router_artifact is None:
        parser.error("--router-artifact is required for logistic regression")
    if args.router == "attention":
        parser.error(f"The {args.router} router is not implemented")
    if not args.run_model:
        baseline_dir = args.baseline_dir or BASELINE_DIRS[args.model_id]
        if args.run_dir.resolve() == baseline_dir.resolve():
            parser.error("--run-dir must differ from --baseline-dir")
        args.router = args.router or "oracle"
        replay_router(args, baseline_dir)
        return
    examples = load_examples(args.qa_csv)[: args.limit]
    predictions_path = args.run_dir / "predictions.jsonl"
    finished = load_finished(
        predictions_path,
        model_id=args.model_id,
        router=args.router,
        router_model_id=args.router_model_id if args.router == "zero-shot" else None,
        router_artifact=(
            str(args.router_artifact) if args.router == "logistic-regression" else None
        ),
    )

    if args.router:
        finished_by_id = {qid: record for (qid, _), record in finished.items()}
        if len(finished_by_id) != len(finished):
            raise SystemExit("A router run must contain at most one prediction per question.")
        for example in examples:
            saved = finished_by_id.get(example.qid)
            if saved and (
                any(saved.get(field) != value for field, value in asdict(example).items())
                or (
                    args.router == "zero-shot"
                    and (
                        saved.get("router_device") != args.router_device
                        or saved.get("router_audio_route") != args.router_audio_route
                    )
                )
                or (
                    args.router == "logistic-regression"
                    and saved.get("router_artifact") != str(args.router_artifact)
                )
            ):
                raise SystemExit(f"{example.qid}: saved routing inputs differ. Use a new --run-dir.")
        remaining = [example for example in examples if example.qid not in finished_by_id]
        pending = []
        if remaining:
            router, metadata = build_router(args, remaining)
            for example in remaining:
                setting, route_metadata = select_setting(router, example, metadata)
                pending.append((example, setting, {**route_metadata, "prediction_source": "model"}))
            del router
    else:
        pending = [
            (example, setting, {})
            for example in examples
            for setting in args.settings
            if (example.qid, setting) not in finished
        ]

    print(f"{len(pending)} predictions to generate ({len(finished)} already done)", flush=True)
    if not pending:
        return

    audio_paths = dict.fromkeys(
        example.audio_path(args.audio_dir) for example, setting, _ in pending if setting != TRANSCRIPT_ONLY
    )
    missing = [str(path) for path in audio_paths if not path.is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} audio files missing; run adamoss.prepare_audio first: {missing[:3]}")

    args.run_dir.mkdir(parents=True, exist_ok=True)
    answerer = load_answerer(args.model_id, args.max_new_tokens)
    with open(predictions_path, "a", encoding="utf-8") as handle:
        for index, (example, setting, route_metadata) in enumerate(pending, start=1):
            result = answerer.answer(example, setting, args.audio_dir, count_flops=args.count_flops)
            record = {**asdict(example), "setting": setting, "model_id": args.model_id, **result, **route_metadata}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"[{index}/{len(pending)}] {example.qid} {setting}: {result['prediction']!r}", flush=True)


if __name__ == "__main__":
    main()
