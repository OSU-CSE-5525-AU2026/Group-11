# AdaMOSS router study

We tested whether choosing inputs question by question can reduce audio requests
while preserving answer accuracy. We built an annotation Oracle, evaluated three
zero-shot designs, and added a same-host latency benchmark for OSC.

## What we implemented

| Component | Behavior |
| --- | --- |
| Annotation Oracle | Selects the QA loader's route by question ID. A corrected label takes precedence when available. |
| Zero-Shot audio gate | Uses the question and a fixed evidence prompt. Qwen2.5-1.5B-Instruct compares the next-token scores for `Text` and `Audio` in one forward pass. The default policy maps these to `TEXT` and `BOTH`. |
| Matched audio comparison | Holds the gate's audio selections fixed and compares giving those questions the recording alone against giving the recording and transcript. |
| Offline replay and scoring | Looks up a cached answer by question ID and setting, then reuses the matching answer grade. Scoring reports answer accuracy, exact three-way route agreement, binary agreement on audio use, and audio usage separately. |
| OSC latency benchmark | Times live requests for Always-Text, Always-Both, and Zero-Shot on the same GPU node. The timer includes routing and per-question preprocessing. |

The active router takes only question text and a fixed prompt as model input.
The default threshold is simply which of the two scores is larger. The model
weights were never updated on the project data.

## Evaluation protocol

The benchmark contains 231 MELD QA questions with 76 annotated `TEXT`, 78
`AUDIO`, and 77 `BOTH`. Both answer models, Qwen2.5-Omni-7B and Gemma 4 E4B,
answered every question under each of the three input conditions. The router
study replays those saved answers and the original Qwen2-7B-Instruct judge
verdicts. Each policy is evaluated on the same question IDs. The original
81-question manually reviewed scores describe a separate run.

The labels capture intended evidence. They do not guarantee that a baseline
model will answer correctly in the annotated setting, or that a correct answer
in another setting was grounded in the intended evidence.

## Experiments

1. **Annotation Oracle.** Use the dataset labels to estimate the performance of
   that particular routing policy. It selects audio for 155 of 231 questions.
   It never uses the answer grades to choose a route.
2. **Three-choice Zero-Shot (0.5B).** A single prompt scored the next-token
   choices `A/B/C`, mapped to `TEXT/AUDIO/BOTH`. The router picked `BOTH` on
   229 questions. Its high answer accuracy came with nearly the same audio use
   as Always-Both.
3. **Two-stage Zero-Shot (0.5B).** We first asked whether a transcript alone
   would suffice. If it would not, we asked whether a recording alone would
   suffice. Each stage compared `Yes` against `No`. This version used audio
   230 times and chose `BOTH` 227 times.
4. **Prompt diagnosis and model comparison.** On 12 development questions,
   both forced token scoring and greedy generation returned `No` on every
   first-stage question. Rephrasing that stage to ask if sound was essential
   yielded eight `Yes` and four `No` greedy answers. On a separate 32-question
   development sample balanced for binary audio use, the new evidence prompt
   matched 10 annotations with 0.5B and 19 with 1.5B. We selected the larger
   model on that comparison. Both samples came from
   [the router-question set](../router_questions_1000.csv). Neither had exact
   normalized question-text matches with the benchmark. These small probes
   do not establish generalization or isolate the cause of every routing error.
5. **One-pass audio gate (1.5B).** The final prompt asks whether the question
   needs audible evidence. The gate kept 56 questions in `TEXT` and selected
   175 for audio. It matched 137 of 231 binary annotations. We then applied
   both positive-route policies to these exact 175 questions.

## Full benchmark results

| Policy | Qwen correct / 231 | Gemma correct / 231 | Audio requests / 231 |
| --- | ---: | ---: | ---: |
| Always-Text | 162 | 151 | 0 |
| Always-Audio | 149 | 135 | 231 |
| Always-Both | 166 | 146 | 231 |
| Annotation Oracle | 165 | 146 | 155 |
| Three-choice Zero-Shot | 166 | 145 | 229 |
| Two-stage Zero-Shot | 166 | 147 | 230 |
| Audio gate, TEXT/AUDIO | 157 | 142 | 175 |
| Audio gate, TEXT/BOTH | 165 | 147 | 175 |

- **The annotation Oracle reduced audio use by 32.9% compared with Always-Both.**
  Qwen answered one fewer question correctly and Gemma answered the same number.
  The Oracle's three-way agreement is 100% by construction.
- **The final gate reduced audio use by 24.2% compared with Always-Both.** Qwen
  again answered one fewer question correctly and Gemma answered one more.
  Qwen's Always-Text scored three fewer correct answers than the final gate and
  used no audio. For Gemma, Always-Text scored four more correct answers than
  the final gate and also used no audio. These results do not establish a
  general advantage over fixed policies.
- **Keeping the transcript helped on the same audio requests.** For Qwen,
  TEXT/BOTH got 18 questions right that TEXT/AUDIO missed, while TEXT/AUDIO
  got 10 right that TEXT/BOTH missed. For Gemma, the corresponding counts
  were 22 and 17. The nets were eight and five additional correct answers.
- **The answer model and the router create different limits.** Among the
  155 questions whose annotation selected an audio input, the transcript-only
  answer was already correct for 87 Qwen and 77 Gemma questions. Across all
  231 questions, every setting was graded wrong for 48 Qwen questions and 54
  Gemma questions. Selecting the best saved answer with access to its grade
  would achieve 183/231 and 177/231 respectively. That is a post-hoc ceiling on
  these saved answers, distinct from the annotation Oracle.
- **The redesign is exploratory.** We had inspected earlier results on these
  231 questions before changing the router. The small differences in correct
  counts do not demonstrate statistical equivalence. The archived comparison
  includes paired disagreements and exact McNemar p-values versus Always-Both.

## Three-way zero-shot follow-up

The `acoustic-lexical-v1` router first uses the existing audio gate. It sends
questions it predicts are answerable from the transcript alone to `TEXT`. For each question
that requests sound, a second prompt asks whether the answer must also report
words or a fact from the conversation. A positive decision selects `BOTH`;
otherwise the route is `AUDIO`. A phrase already quoted in the question can
identify the moment to listen to. The answer may only need to report a sound
or manner of delivery. Both passes score two candidate next tokens using the
same frozen Qwen2.5-1.5B-Instruct model and the written question alone.

We ran the router per question on CPU (PyTorch 2.9.1+cpu, Transformers 4.57.6,
Qwen revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`) and replayed the
existing 231-question answer and grade caches for each answering model.
The [archived decisions](results/router_study/three_way_zero_shot_routes.csv)
record 46 TEXT, 116 AUDIO, and 69 BOTH routes. The matched controls use the
same 185 audio selections and fix their answering input to AUDIO or BOTH.

| Policy | Qwen correct / 231 | Gemma correct / 231 | Audio requests | Exact route matches |
| --- | ---: | ---: | ---: | ---: |
| Always-Text | 162 | 151 | 0 | 76 |
| Always-Both | 166 | 146 | 231 | 77 |
| Annotation Oracle | 165 | 146 | 155 | 231 |
| Matched gate, TEXT/AUDIO | 158 | 139 | 185 | 87 |
| Matched gate, TEXT/BOTH | 167 | 146 | 185 | 61 |
| Three-way zero-shot | 159 | 142 | 185 | 105 |

Relative to the matched TEXT/BOTH control, the new second pass leaves audio
use fixed and changes 116 questions to AUDIO. Qwen gains 5 correct answers
and loses 13; Gemma gains 12 and loses 16. The absolute answer counts use
the baseline grades in this checkout. The second pass improves agreement
with the annotated modality while lowering replay accuracy for both answer
models. The unchanged first pass sends 63 of 76 annotated TEXT questions
to audio. This is an exploratory comparison on the same benchmark used to
inspect earlier variants. End-to-end timing for this follow-up is still open.

To reproduce the tables from the saved routes with pandas only:

```bash
python -m adamoss.reproduce_router_study \
  --three-way-decisions results/router_study/three_way_zero_shot_routes.csv \
  --output-dir results/reproduction/three-way-zero-shot
```

The evaluation walkthrough covers [fresh routing and cached scoring](README.md#run-the-routers)
and [OSC request timing](README.md#measure-request-latency-on-osc). Set
`--router-audio-route BOTH` to rerun the earlier binary control. Use a new
run directory when switching methods.

## Latency

| Answer model | Always-Both generation | Generation under TEXT/BOTH gate | Savings per question |
| --- | ---: | ---: | ---: |
| Qwen | 254.8 ms | 247.0 ms | 7.9 ms |
| Gemma | 732.8 ms | 727.6 ms | 5.1 ms |

The averages above replay the same 231 GPU generation records. They exclude
audio reading, preprocessing, routing, and answer decoding. The 1.5B router
was measured separately on CPU at 860.0 ms per question on average. We did
not combine those measurements into an end-to-end latency estimate.

The [OSC benchmark](README.md#measure-request-latency-on-osc) is implemented
and was exercised with a mocked answer model. Live GPU timing remains open.
It is the next experiment needed before claiming end-to-end speed gains.

## Reproduce the study

Run these commands from `baseline_eval/`.

```bash
# Rebuild the tables using the archived decisions and graded answer caches.
python -m adamoss.reproduce_router_study --output-dir results/reproduction/router_study

# Rerun the legacy binary gate and grade its cached answers.
python -m adamoss.infer --router zero-shot --router-audio-route BOTH --run-dir results/routers/qwen-gate-rerun
python -m adamoss.score --run-dir results/routers/qwen-gate-rerun \
  --baseline-dir results/baselines/qwen-full-231

# Compare the two audio-enabled settings on the same selected requests.
python -m adamoss.routing_analysis --baseline-dir results/baselines/qwen-full-231 \
  --gate-run-dir results/routers/qwen-gate-rerun --output-dir results/analysis/qwen-gate-rerun
```

Archived evidence is in [`results/router_study/`](results/router_study/).
`route_decisions.csv` stores the routes for the three zero-shot designs and
the annotated routes. `policy_comparison.csv` and
`routing_opportunities_summary.csv` can be rebuilt with pandas from those
decisions and the existing baseline records. `old_prompt_diagnostics.csv`
and `development_predictions.csv` store the two development experiments.
`router_cpu_ms` in the decision file belongs to the final gate run.

The historical three-choice and two-stage prompts are preserved in the
[archived prompts](results/router_study/historical_prompts.md). The current
evidence prompt is in [`adamoss/routers.py`](adamoss/routers.py). Fresh audio QA
generation requires the separate MELD preparation described in the
[evaluation guide](README.md#reproducing).
