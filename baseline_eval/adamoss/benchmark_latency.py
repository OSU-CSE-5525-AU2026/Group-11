"""Time live, sequential QA requests on the same accelerator for three routing policies."""

from __future__ import annotations

import argparse
import json
import platform
import random
from pathlib import Path
from time import perf_counter

from adamoss.data import MELD_DATA_ROOT, load_examples
from adamoss.infer import BASELINE_DIRS, DEFAULT_MODEL_ID, load_answerer
from adamoss.prompts import SETTINGS_BY_ROUTE, TRANSCRIPT_ONLY
from adamoss.routers import DEFAULT_ROUTER_MODEL_ID, build_zero_shot_router


POLICIES = ("always-text", "always-both", "zero-shot")


def measure_request(example, policy, answerer, router, audio_dir, synchronize):
    synchronize()
    start = perf_counter()
    if policy == "zero-shot":
        route = router.route(example.qid, example.question)
    else:
        route = "TEXT" if policy == "always-text" else "BOTH"
    setting = SETTINGS_BY_ROUTE[route]
    routed = perf_counter()

    answer = answerer.answer(example, setting, audio_dir)
    synchronize()
    finished = perf_counter()
    return {
        "qid": example.qid,
        "policy": policy,
        "route": route,
        "uses_audio": setting != TRANSCRIPT_ONLY,
        "router_ms": (routed - start) * 1000 if policy == "zero-shot" else 0.0,
        "qa_generate_ms": answer["latency_s"] * 1000,
        "request_ms": (finished - start) * 1000,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", choices=tuple(BASELINE_DIRS), default=DEFAULT_MODEL_ID)
    parser.add_argument("--router-model-id", default=DEFAULT_ROUTER_MODEL_ID)
    parser.add_argument("--router-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--router-audio-route", choices=("AUDIO", "BOTH"),
        help="Use the legacy binary gate with this fixed positive route. Omit for three-way routing.",
    )
    parser.add_argument("--qa-csv", type=Path, default=Path("data/meld_qa.csv"))
    parser.add_argument("--audio-dir", type=Path, default=MELD_DATA_ROOT / "audio")
    parser.add_argument("--limit", type=int, help="Random sample size; defaults to all questions")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()
    if args.repeats < 1 or (args.limit is not None and args.limit < 1) or args.max_new_tokens < 1:
        parser.error("--repeats, --limit and --max-new-tokens must be positive")

    import pandas as pd
    import torch

    if not torch.cuda.is_available():
        parser.error("This benchmark requires a CUDA GPU for the QA answerer.")

    rng = random.Random(args.seed)
    examples = load_examples(args.qa_csv)
    if not examples:
        parser.error("No questions available.")
    rng.shuffle(examples)
    if args.limit is not None:
        examples = examples[:args.limit]
    for example in examples:
        wav = example.audio_path(args.audio_dir)
        if not wav.is_file():
            parser.error(f"Missing MELD WAV: {wav}. Run adamoss.prepare_audio first.")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    router, router_method = build_zero_shot_router(
        args.router_model_id, args.router_device, args.router_audio_route
    )
    answerer = load_answerer(args.model_id, args.max_new_tokens)
    synchronize = torch.cuda.synchronize

    for policy in POLICIES:
        measure_request(examples[0], policy, answerer, router, args.audio_dir, synchronize)

    rows = []
    for repeat in range(1, args.repeats + 1):
        rng.shuffle(examples)
        for example in examples:
            order = list(POLICIES)
            rng.shuffle(order)
            for policy in order:
                row = measure_request(example, policy, answerer, router, args.audio_dir, synchronize)
                rows.append({"repeat": repeat, **row})
        print(f"Repeat {repeat}/{args.repeats}: {len(examples)} questions per policy", flush=True)

    per_request = pd.DataFrame(rows)
    per_request.to_csv(args.output_dir / "requests.csv", index=False)
    summary = per_request.groupby("policy", sort=False).agg(
        n=("request_ms", "size"),
        mean_ms=("request_ms", "mean"),
        median_ms=("request_ms", "median"),
        p95_ms=("request_ms", lambda values: values.quantile(0.95)),
        mean_router_ms=("router_ms", "mean"),
        mean_qa_generate_ms=("qa_generate_ms", "mean"),
        audio_rate=("uses_audio", "mean"),
    ).reindex(POLICIES)
    summary["delta_vs_always_both_ms"] = summary["mean_ms"] - summary.loc["always-both", "mean_ms"]
    summary.to_csv(args.output_dir / "summary.csv")
    metadata = {
        "model_id": args.model_id,
        "router_model_id": args.router_model_id,
        "router_method": router_method,
        "router_audio_route": args.router_audio_route,
        "router_device": args.router_device,
        "gpu": torch.cuda.get_device_name(),
        "host": platform.node(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cpu_threads": torch.get_num_threads(),
        "qa_csv": str(args.qa_csv),
        "questions": len(examples),
        "repeats": args.repeats,
        "seed": args.seed,
        "max_new_tokens": args.max_new_tokens,
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
