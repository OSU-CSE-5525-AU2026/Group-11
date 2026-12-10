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

### Run the oracle

> By default, router evaluation reuses saved baseline predictions. Pass `--run-model` only when you want the model to generate new answers.

The oracle selects one saved answer per question using its annotated modality
and writes `predictions.jsonl` to `--run-dir`. You can select it explicitly
with `--router oracle`.

| `--model-id` | Default baseline directory |
| --- | --- |
| `Qwen/Qwen2.5-Omni-7B` (default) | `results/baselines/qwen2.5-omni-7b-instructed/` |
| `google/gemma-4-E4B-it` | `results/baselines/gemma-4-e4b-it/` |

```bash
python -m adamoss.infer --run-dir results/routers/qwen-oracle

# Use the full 231-question baseline
python -m adamoss.infer --baseline-dir results/baselines/qwen-full-231 \
  --run-dir results/routers/qwen-oracle-full-231
```

If a required saved prediction is missing, the command reports it and exits.

To generate one new answer per question using the annotated modality, pass
`--run-model --router oracle`. Use a separate output directory for this run.
The following example processes just the first question on a GPU node.

```bash
python -m adamoss.infer --run-model --router oracle --limit 1 \
  --run-dir results/routers/qwen-oracle-generated
```

MLP, logistic regression, and attention are pending implementation.

## Model roster

What we have, and what we plan to add. **Done** means results are in [`results/baselines/`](results/baselines/)
(Qwen2.5-Omni-7B and Gemma 4 E4B have been run on all 231 questions);
**Planned** means the code is ready but the model has not been run yet (and the new code paths
have not been tested on a GPU). Sizes are total parameters from the Hugging Face model pages.
**FM** is a large general-purpose pretrained model used zero-shot by prompting; **DNN** is a
smaller task-specific network (our own labels, not a standard term).

### Transcript only (text in, no audio)

| Model | Type | Params | Status |
| --- | --- | --- | --- |
| Qwen2.5-Omni-7B (audio removed) | FM | 10.7B | Done |
| Gemma 4 E4B (audio removed) | FM | 8.0B (4B effective) | Done |
| `Qwen/Qwen2.5-7B-Instruct` | FM | 7.6B | Planned |
| `meta-llama/Llama-3.1-8B-Instruct` (gated) | FM | 8.0B | Planned |
| `allenai/OLMo-2-1124-7B-Instruct` | FM | 7.3B | Planned |
| `microsoft/Phi-4-mini-instruct` | FM | 3.8B | Planned |
| `google/flan-t5-large` | DNN | 0.78B | Planned |
| `allenai/unifiedqa-v2-t5-large-1363200` | DNN | ~0.74B | Planned |
| `deepset/roberta-base-squad2` (extractive) | DNN | 0.12B | Planned |

### Audio only (audio in, no transcript)

| Model | Type | Params | Status |
| --- | --- | --- | --- |
| Qwen2.5-Omni-7B | FM | 10.7B | Done |
| Gemma 4 E4B | FM | 8.0B (4B effective) | Done |
| `Qwen/Qwen2-Audio-7B-Instruct` | FM | 8.4B | Planned |
| `mistralai/Voxtral-Mini-3B-2507` | FM | 4.7B | Planned |
| `Qwen/Qwen2.5-Omni-3B` | FM | 5.5B | Planned |
| `google/gemma-4-E2B-it` | FM | 5.1B (2B effective) | Planned |
| `google/gemma-3n-E4B-it` (gated) | FM | 7.9B (4B effective) | Planned |
| Whisper (`openai/whisper-large-v3-turbo`) + any text LLM above | FM + FM | 0.81B + LLM | Planned |

The Whisper cascade sees only what the speech recognizer heard, so it cannot use tone.

### Audio + transcript

The same audio LLMs as in the audio-only table: Qwen2.5-Omni-7B and Gemma 4 E4B are **done**, and
the five other audio LLMs are **planned**. A single run covers all three settings.

### Running on OSC

Submit from `baseline_eval/` after `mkdir -p logs`; audio models also need the audio job
(`sbatch slurm/prepare_audio.sbatch`) first. The scripts use the team account `PAS3239`. Gated
models need access approved on Hugging Face and an access token on OSC.

```bash
# Text-only model (chat, T5-style or extractive; the kind is guessed from the id)
sbatch slurm/run_text_eval.sbatch qwen2.5-7b-instruct Qwen/Qwen2.5-7B-Instruct

# Audio LLM, all three settings
sbatch slurm/run_eval.sbatch qwen2-audio-7b Qwen/Qwen2-Audio-7B-Instruct

# Audio-only setting: an audio LLM, or the Whisper cascade
sbatch slurm/run_audio_only_eval.sbatch llm qwen2-audio-7b-audio-only Qwen/Qwen2-Audio-7B-Instruct
sbatch slurm/run_audio_only_eval.sbatch asr whisper-qwen2.5-7b Qwen/Qwen2.5-7B-Instruct
```

Each run writes `predictions.jsonl` and the score tables to `results/baselines/<run-name>/`. Code:
`adamoss/infer_text.py` (text-only), `adamoss/infer.py` (audio LLMs, recipe chosen by
`adamoss/model_family.py`) and `adamoss/infer_asr.py` (Whisper cascade). Phi-4-multimodal was left
out because it needs custom remote code that is unlikely to work with the pinned `transformers`.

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
  infer.py           Generate answers with audio LLMs (Qwen2.5-Omni, Qwen2-Audio, Voxtral, Gemma)
  infer_text.py      Transcript-only answers from text models (LLM, T5, extractive)
  infer_asr.py       Audio-only cascade: Whisper, then a text model
  model_family.py    Choose the loading recipe from a model id
  routers.py         Router interface and the oracle router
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
