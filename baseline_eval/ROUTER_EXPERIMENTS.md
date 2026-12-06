# AdaMOSS router study

We tested whether choosing inputs question by question can reduce audio requests
while preserving answer accuracy. We built an annotation Oracle, evaluated three
zero-shot designs, and added a same-host latency benchmark for OSC.

## What we implemented

| Component | Behavior |
| --- | --- |
| Annotation Oracle | Selects the QA loader's route by question ID. A corrected label takes precedence when available. |
| Zero-Shot audio gate | Uses the question and a fixed evidence prompt. Qwen2.5-1.5B-Instruct compares the next-token scores for `Text` and `Audio` in one forward pass. The default policy maps these to `TEXT` and `BOTH`. |
| Logistic regression router | Uses TF-IDF vectors of the question and multinomial logistic regression trained on the separate balanced 1,000-question router set. |
| Matched audio comparison | Holds the gate's audio selections fixed and compares giving those questions the recording alone against giving the recording and transcript. |
| Offline replay and scoring | Looks up a cached answer by question ID and setting, then reuses the matching answer grade. Scoring reports answer accuracy, exact three-way route agreement, binary agreement on audio use, and audio usage separately. |
| OSC latency benchmark | Times live requests for Always-Text, Always-Both, and Zero-Shot on the same GPU node. The timer includes routing and per-question preprocessing. |

Both learned and zero-shot routers take only question text as model input.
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
6. **TF-IDF logistic regression.** The classifier was trained on all 1,000
   balanced router questions and evaluated externally on the 231 MELD
   questions. There are no exact normalized question matches between the two
   files. It matched 179 three-way labels and 202 binary audio-use labels.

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
| TF-IDF logistic regression | 165 | 144 | 176 |

### Routing decisions

| Router | Three-way matches | Audio-use matches | Audio requests | Mean router CPU time |
| --- | ---: | ---: | ---: | ---: |
| Three-choice Zero-Shot | 76/231 | 153/231 | 229 | Not archived |
| Two-stage Zero-Shot | 79/231 | 154/231 | 230 | Not archived |
| Audio gate, TEXT/BOTH | 63/231 | 137/231 | 175 | 860.0 ms |
| TF-IDF logistic regression | **179/231** | **202/231** | 176 | **0.39 ms** |

The zero-shot and logistic-router CPU timings were recorded on different
hosts. They should not be interpreted as a controlled same-hardware speed
comparison.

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
- **Logistic regression produced the strongest learned routing agreement.** It
  matched 77.5% of the exact three-way annotations and 87.4% of the binary
  audio-use annotations. Its Qwen answer count matched the annotation Oracle
  and audio gate at 165. Its Gemma count was 144, compared with 146 for the
  annotation Oracle and 147 for the zero-shot audio gate.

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

# Train logistic regression and save its benchmark routes.
python -m adamoss.train_router --train-csv ../router_questions_1000.csv \
  --eval-csv data/meld_qa.csv --encoder tfidf \
  --output-dir results/router_models/tfidf-logistic

# Rerun the default router and grade its cached answers.
python -m adamoss.infer --router zero-shot --run-dir results/routers/qwen-gate-rerun
python -m adamoss.score --run-dir results/routers/qwen-gate-rerun \
  --baseline-dir results/baselines/qwen-full-231

# Compare the two audio-enabled settings on the same selected requests.
python -m adamoss.routing_analysis --baseline-dir results/baselines/qwen-full-231 \
  --gate-run-dir results/routers/qwen-gate-rerun --output-dir results/analysis/qwen-gate-rerun
```

Archived evidence is in [`results/router_study/`](results/router_study/).
`route_decisions.csv` stores the zero-shot and annotated routes.
`results/router_models/tfidf-logistic/eval_predictions.csv` stores the logistic
regression routes. `router_comparison.csv` summarizes route agreement, route
counts, and measured router latency. `policy_comparison.csv` and
`routing_opportunities_summary.csv` can be rebuilt with pandas from those
decisions and the existing baseline records. `old_prompt_diagnostics.csv`
and `development_predictions.csv` store the two development experiments.
`router_cpu_ms` in the decision file belongs to the final gate run.

The historical three-choice and two-stage prompts are preserved in the
[archived prompts](results/router_study/historical_prompts.md). The current
evidence prompt is in [`adamoss/routers.py`](adamoss/routers.py). Fresh audio QA
generation requires the separate MELD preparation described in the
[evaluation guide](README.md#reproducing).
