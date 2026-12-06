# AdaMOSS baseline evaluation on MELD QA

Baseline for [AdaMOSS](#background), which routes each spoken-language question to the
cheapest modality that can answer it. This folder tests whether audio LLMs can still
answer questions when a modality is missing. We expect them to fail more often on questions
that strongly require the missing modality.

Every question, whatever its type, is asked in all three settings:

| Setting | Model receives | Instruction |
| --- | --- | --- |
| `transcript_only` | Transcript + question | "This is a transcript of a conversation. Answer the following question." |
| `audio_only` | Audio + question | "Given the conversation in this audio, answer the following question." |
| `audio_and_transcript` | Audio + transcript + question | "Given the conversation in this audio and its transcript, answer the following question." |

## Results

### Full dataset (231 questions)

Correct answers out of the total, with 95% Wilson intervals. Each model produced
693 predictions, three per question. These tables use the original verdicts from
Qwen2-7B-Instruct.

**Qwen2.5-Omni-7B**

| Question type | Transcript only | Audio only | Audio + transcript |
| --- | --- | --- | --- |
| TEXT | 75/76 (0.93–1.00) | 66/76 (0.77–0.93) | 75/76 (0.93–1.00) |
| AUDIO | 45/78 (0.47–0.68) | 49/78 (0.52–0.73) | 50/78 (0.53–0.74) |
| BOTH | 42/77 (0.43–0.65) | 34/77 (0.34–0.55) | 41/77 (0.42–0.64) |
| All | 162/231 (0.64–0.76) | 149/231 (0.58–0.70) | 166/231 (0.66–0.77) |

**Gemma 4 E4B** (`google/gemma-4-E4B-it`)

| Question type | Transcript only | Audio only | Audio + transcript |
| --- | --- | --- | --- |
| TEXT | 74/76 (0.91–0.99) | 62/76 (0.71–0.89) | 74/76 (0.91–0.99) |
| AUDIO | 42/78 (0.43–0.64) | 41/78 (0.42–0.63) | 41/78 (0.42–0.63) |
| BOTH | 35/77 (0.35–0.57) | 32/77 (0.31–0.53) | 31/77 (0.30–0.51) |
| All | 151/231 (0.59–0.71) | 135/231 (0.52–0.65) | 146/231 (0.57–0.69) |

For both models, the best overall setting scored higher than audio only in the
paired comparisons (uncorrected McNemar p = 0.0095 for Qwen and p = 0.0402 for
Gemma). Comparing transcript only with audio plus transcript yielded p = 0.5034
for Qwen and p = 0.4869 for Gemma.

The [Qwen run](results/baselines/qwen-full-231/) and
[Gemma run](results/baselines/gemma-full-231/) include `per_example.csv`,
`pairwise_tests.csv`, and `summary.csv`, which also reports the 46 approved questions.

### Historical 81-question results

Correct answers out of the total for all 81 questions, with 95% Wilson intervals. Verdicts
come from an LLM judge plus the [reviewed corrections](#judge-corrections).

**Qwen2.5-Omni-7B**

| Question type | Transcript only | Audio only | Audio + transcript |
| --- | --- | --- | --- |
| TEXT | 25/26 (0.81–0.99) | 22/26 (0.66–0.94) | 25/26 (0.81–0.99) |
| AUDIO | 14/28 (0.33–0.67) | 15/28 (0.36–0.70) | 16/28 (0.39–0.73) |
| BOTH | 14/27 (0.34–0.69) | 12/27 (0.28–0.63) | 12/27 (0.28–0.63) |
| All | 53/81 (0.55–0.75) | 49/81 (0.50–0.70) | 53/81 (0.55–0.75) |

**Gemma 4 E4B** (`google/gemma-4-E4B-it`)

| Question type | Transcript only | Audio only | Audio + transcript |
| --- | --- | --- | --- |
| TEXT | 25/26 (0.81–0.99) | 19/26 (0.54–0.86) | 25/26 (0.81–0.99) |
| AUDIO | 8/28 (0.15–0.47) | 12/28 (0.27–0.61) | 12/28 (0.27–0.61) |
| BOTH | 12/27 (0.28–0.63) | 12/27 (0.28–0.63) | 15/27 (0.37–0.72) |
| All | 45/81 (0.45–0.66) | 43/81 (0.42–0.64) | 52/81 (0.53–0.74) |

#### What this shows

- **Without audio, both models do much worse on AUDIO questions than on TEXT questions.**
  Transcript-only falls from 25/26 on TEXT to 14/28 (Qwen) and 8/28 (Gemma) on AUDIO, and
  the intervals do not overlap. This fits the hypothesis.
- **Supplying audio does not clearly fix this.** Audio-only scores 15/28 (Qwen) and 12/28
  (Gemma) on AUDIO questions, so AUDIO questions are hard in general, and the drop above
  cannot be attributed only to the missing modality.
- **Without a transcript, TEXT accuracy also drops,** to 22/26 (Qwen) and 19/26 (Gemma). For
  Gemma this is significant (p = 0.03), and many errors are mishearings such as "Joanie" for
  "Joey".
- **The models fail differently.** Without audio, Gemma often says it cannot tell (about 13
  of 28 AUDIO questions), while Qwen almost always guesses.
- **Having both modalities helps Gemma only.** Gemma overall is better with both than with
  transcript only (p = 0.04) or audio only (p = 0.05). Qwen shows no significant differences.

The p-values come from exact McNemar tests, uncorrected for multiple comparisons.
The historical runs are in the [Qwen](results/baselines/qwen2.5-omni-7b-instructed/)
and [Gemma](results/baselines/gemma-4-e4b-it/) baseline directories.

## Metrics

**Primary: LLM-judged accuracy.** Many gold answers depend on polarity or have two parts (a
fact and a tone), and answers vary in length. Overlap metrics handle this poorly: "The first
speaker is male, and the second speaker is female" gets token F1 = 1.0 against a gold answer
with the genders reversed. The judge is Qwen2-7B-Instruct.

**Secondary: token F1 and BERTScore,** which need no judge. In the historical runs,
token F1 separated right from wrong answers better (about 0.70 vs 0.27) than
BERTScore (about 0.95 vs 0.90).

Accuracy intervals are Wilson intervals. Settings are compared with an exact McNemar test
because they answer the same questions. Input tokens and `generate()` latency are recorded
per question; latency excludes audio loading and preprocessing.

### Judge corrections

The judge makes mistakes, including accepting refusals such as "the transcript does not
provide enough context", which its rules count as wrong. The historical 81-question
runs included a manual review of all 486 verdicts. The team's overrides are recorded
in each run's `judge_overrides.csv` (8 for Qwen and 16 for Gemma).

The full 231-question runs use the original judge verdicts. `per_example.csv`
keeps both `judge_correct` (the original verdict) and `correct` (the verdict used
in the tables after applying any overrides).

## Reproducing

Run these commands from `baseline_eval/`. Inference requires a GPU with about 24 GB
of memory.

On OSC, the default MELD directory is `/fs/scratch/PAS3239/group_11/meld`.

Place `train.tar.gz` and `test.tar.gz` from the [MELD site](https://affective-meld.github.io) in its `MELD.Raw/` subdirectory.
The preparation script writes WAV files to `audio/<split>/` under the same
directory. The QA CSV is checked into the repository at `data/meld_qa.csv`.

```bash
module load python/3.12
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m adamoss.prepare_audio
python -m adamoss.infer --run-model --run-dir results/baselines/qwen-full-231-repro
python -m adamoss.score --run-dir results/baselines/qwen-full-231-repro
pytest
```

To use a different MELD directory, set `MELD_DATA_ROOT` before running these
commands or submitting the Slurm job.

Add `--model-id google/gemma-4-E4B-it` to `adamoss.infer` for Gemma. Audio goes before the
text for Qwen and after it for Gemma, as Gemma's model card recommends.

On OSC Ascend, submit the audio preparation job once. It prepares 224 unique WAVs
in scratch for the full dataset.

```bash
mkdir -p logs   # Slurm writes job output here
sbatch slurm/prepare_audio.sbatch
```

Once the audio job completes, submit one GPU job per model. These commands use
fresh run names, so each reproduction has its own results directory.

```bash
sbatch slurm/run_eval.sbatch qwen-full-231-repro Qwen/Qwen2.5-Omni-7B
sbatch slurm/run_eval.sbatch gemma-full-231-repro google/gemma-4-E4B-it
```

The script generates and scores a baseline in `results/baselines/<run-name>/`.
On one A100 per job, the saved full runs took 5:53 for Qwen and 10:49 for Gemma.

### Run the routers

Run the following commands from `baseline_eval/`. The router selects one modality
per question. Replay reads the corresponding cached answer for the selected
model and writes `predictions.jsonl` to a new run directory.

- **Oracle** uses the loader's annotated route, including corrected labels.
- **Zero-shot** classifies the evidence the question asks for. A fixed prompt
  distinguishes evidence available as spoken words from evidence that depends on
  delivery or other sounds. One text-model forward pass compares the next-token
  scores for `Text` and `Audio`. A `Text` decision uses `TEXT`. An `Audio`
  decision uses `BOTH` by default, so an available transcript is retained. Set
  `--router-audio-route AUDIO` to send those same questions to audio only.
  The prompt contains no labeled examples. The default router is
  `Qwen/Qwen2.5-1.5B-Instruct` on CPU. Use `--router-model-id` to change it or
  `--router-device cuda` to run it on a GPU.
- **Logistic regression** classifies TF-IDF or sentence-transformer question
  representations. Its artifact is trained separately and loaded by the same
  replay path as the other routers.

```bash
python -m adamoss.infer --router oracle --run-dir results/routers/qwen-oracle-full-231
python -m adamoss.score --run-dir results/routers/qwen-oracle-full-231 \
  --baseline-dir results/baselines/qwen-full-231

python -m adamoss.infer --router zero-shot --run-dir results/routers/qwen-zero-shot-gate-231
python -m adamoss.score --run-dir results/routers/qwen-zero-shot-gate-231 \
  --baseline-dir results/baselines/qwen-full-231

python -m adamoss.train_router --train-csv ../router_questions_1000.csv \
  --eval-csv data/meld_qa.csv --encoder tfidf \
  --output-dir results/router_models/tfidf-logistic
python -m adamoss.infer --router logistic-regression \
  --router-artifact results/router_models/tfidf-logistic/router.joblib \
  --run-dir results/routers/qwen-tfidf-logistic
python -m adamoss.score --run-dir results/routers/qwen-tfidf-logistic \
  --baseline-dir results/baselines/qwen-full-231
```

For Gemma answers, pass `--model-id google/gemma-4-E4B-it` to inference and
`--baseline-dir results/baselines/gemma-full-231` to scoring. The score command
with `--baseline-dir` reuses verdicts and similarity scores for matching
answers and needs only pandas. Oracle replay itself uses the Python standard
library. Zero-shot replay also needs PyTorch, Transformers, and the routing
model weights.

Inference defaults to the full 231-question cache for each model. To replay
the historical 81-question results, pass the historical baseline directory
to both commands. `--limit N` restricts inference to the first N distinct
questions in the cache.

Use the `all / ALL / ALL` row in `summary.csv` for overall answer accuracy,
routing accuracy, and audio usage. `audio_gate_accuracy` checks whether a question
was sent to audio when its annotation is `AUDIO` or `BOTH`. `routing_accuracy`
checks the exact three-way label. `per_example.csv` records the chosen route
alongside the annotation and answer grade. Audio usage counts queries routed to
`AUDIO` or `BOTH`. Replay reports baseline answer generation latency and router
latency separately. Replay does not measure end-to-end latency.

For fresh QA inference, pass `--run-model` and the router name with a separate
run directory. Then run `adamoss.score` on that directory to grade the new answers.

### Measure request latency on OSC

From `baseline_eval/` with prepared WAV files and your inference environment:

```bash
mkdir -p logs
sbatch slurm/benchmark_latency.sbatch results/latency/qwen-30 --limit 30 --repeats 3
```

The benchmark runs Always-Text, Always-Both, and Zero-Shot on the same questions
with the same answer model on one GPU. It warms up each policy and randomizes
policy order within each question and repeat. The request timer starts before
the routing decision and ends after decoding the answer. It includes the
router, WAV reading and preprocessing when applicable, transfers, and model
generation. Model startup and MELD preparation are outside the timed requests.

Use a new output directory for each run. Omit `--limit` to measure all 231
questions, or add `--router-device cuda` to measure GPU routing in a separate
run with both models resident on the GPU. The default routes on CPU. Add
`--model-id google/gemma-4-E4B-it` to benchmark Gemma as the answer model.
`summary.csv` reports the mean, median, p95, and mean difference relative to
Always-Both. `requests.csv` contains individual timings and `metadata.json`
records the model and hardware configuration.

### Router replay on the 231-question set

On 12 development questions, the previous transcript-sufficiency prompt
returned `No` for every question under both forced next-token scoring and
greedy generation. Reversing the question to ask whether sound is essential
produced a mixture of answers. In a separate 32-question development sample
with 16 transcript questions and 16 that call for sound, the new evidence
prompt matched 10 annotations with the 0.5B model and 19 with the 1.5B model.
The samples came from `router_questions_1000.csv` and had no exact matches
against the 231 benchmark questions after normalizing case and punctuation.

| Router | Qwen answers correct | Gemma answers correct | Audio queries | Matches annotation |
| --- | ---: | ---: | ---: | ---: |
| Annotation Oracle | 165/231 | 146/231 | 155/231 | 231/231 |
| Three-choice zero-shot (0.5B) | 166/231 | 145/231 | 229/231 | 76/231 |
| Two-stage zero-shot (0.5B) | 166/231 | 147/231 | 230/231 | 79/231 |
| Audio gate with TEXT/BOTH (1.5B) | 165/231 | 147/231 | 175/231 | 63/231 |
| TF-IDF logistic regression | 165/231 | 144/231 | 176/231 | **179/231** |

The last column compares exact three-way labels. The audio gate matched 137/231
annotations on the binary decision to load audio. It skipped audio on 56/231
queries, compared with 1/231 for the two-stage router.

The two-stage router selected `TEXT` for one question, `AUDIO` for three, and
`BOTH` for 227. The redesign followed those experiments, so comparisons on
the same 231 questions are exploratory.

### Analyze the cached routes

Run this on a baseline with scored answers for all three settings:

```bash
python -m adamoss.routing_analysis --baseline-dir results/baselines/qwen-full-231 \
  --output-dir results/analysis/qwen-full-231
```

For Gemma, use `results/baselines/gemma-full-231` and a separate output directory.
`routing_opportunities.csv` contains the three grades and the annotated route for
each question. `routing_opportunities_summary.csv` counts the following for the
whole set and by annotated route:

- `annotated_audio_avoidable` counts questions whose annotated route uses audio
  and whose transcript-only answer was correct.
- `audio_needed_for_correctness` counts questions whose transcript-only answer
  was wrong and whose answer was correct in at least one audio setting.
- `annotated_missed_answerable` counts questions whose answer was wrong under
  the annotated route and right in another setting.
- `all_settings_wrong` counts questions where every cached answer was wrong.
- `any_setting_correct` gives the maximum correct count if a policy could select
  from the cached answers with knowledge of their grades.

Pass an audio-gate run with `--gate-run-dir` to compare keeping or omitting
the transcript on the exact same audio requests. The gate run can come from
either answer model if it covers the same questions:

```bash
python -m adamoss.routing_analysis --baseline-dir results/baselines/qwen-full-231 \
  --gate-run-dir results/routers/qwen-zero-shot-gate-231 \
  --output-dir results/analysis/qwen-full-231
```

The additional `gate_comparison.csv` lists both policies' correct counts and
how many questions only one policy answered correctly. Both policies use the
transcript for every question the gate sends to `TEXT`.

With the same 175 audio requests, retaining the transcript increased Qwen's
correct count from 157 to 165 and Gemma's from 142 to 147. Only `TEXT/BOTH`
answered 18 Qwen queries and 22 Gemma queries correctly, while only
`TEXT/AUDIO` answered 10 Qwen queries and 17 Gemma queries correctly.

These counts describe the existing model outputs and grades. A runtime router
makes its choice before it has those grades.

Sentence-transformer representations use the same training command with
`--encoder sentence-transformer`. Their model weights must be available on the
training and inference host. Attention routing remains pending.

## Dataset notes

[`data/meld_qa.csv`](data/meld_qa.csv) combines the original 81 questions and the
150-question expansion. `qa_set` records the source of each row. The unified CSV
has 76 `TEXT`, 78 `AUDIO`, and 77 `BOTH` questions. Of the original 81, 46 are
approved, 15 are marked `Revise`, and 20 are marked `Needs Review`. The 150
expansion rows have an empty review status.

- **Clip names repeat across MELD splits** with different content, so audio is always
  looked up by split as well as name.
- **Two clip references were corrected** against the official MELD CSVs. A004
  uses `dia9_utt1` and A008 uses `dia20_utt15`.
- The [loader](adamoss/data.py) normalizes filenames and generates IDs for the 11
  test questions without one, such as `test-dia210_utt4-q1`.
- The loader uses `question_type_corrected` when available and `question_type`
  otherwise.

## Limitations

- **Sample size:** the full dataset has 76–78 questions per type, and the approved
  subset has 46 questions in total. Modest effects remain hard to measure precisely.
- **Question phrasing:** roughly 70% of the `AUDIO` questions in the historical
  run were yes/no or either/or. Guessing and clues in the wording can help models
  answer these questions.
- **Review coverage:** 46 of the 231 questions are approved. Some gold answers are
  vague or subjective, and the full-run judge verdicts await manual review.
- **Single utterance only:** the model never sees the surrounding dialogue.

## Project layout

```text
adamoss/
  data.py            Load and clean the QA spreadsheet
  prepare_audio.py   Extract audio from the MELD archives
  prompts.py         Input settings and answer/judge prompts
  infer.py           Generate answers with Qwen2.5-Omni or Gemma 4
  metrics.py         Token F1, Wilson intervals, McNemar test
  score.py           Judge answers and write result tables
data/meld_qa.csv     QA dataset
results/baselines/   Predictions, verdicts, corrections and summary tables
slurm/               Audio preparation and evaluation scripts
tests/               Unit tests
```

## Background

AdaMOSS (Adaptive Modality Routing in Spoken-language Systems) is a project for CSE 5525:
Speech & Language Processing, by Group 11: Bohan Cui, Haojun Li, Mingyi Huang, Abraham
Owodunni, Cristian Bautista and Fan Yang. These results are the fixed-modality baseline
that a router will be compared against.
