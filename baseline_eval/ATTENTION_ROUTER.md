# Dropping a modality using the model's own attention

**Question.** Can an audio-language model use its own attention to decide, per
question, whether to drop the audio or the transcript, so that a MELD question is
answered with one modality only? Answering with one modality is cheaper, and if the
right one is kept it can also be more accurate. We compared this with naive
dropping: always dropping the audio, always dropping the transcript, or dropping one
at random.

The idea follows [GemFilter](https://arxiv.org/abs/2409.17422), which uses an early
layer's attention to select input tokens and then reruns the model on that
selection. Here the selection is a whole modality.

**Answer.** No. On three models and two prompt orders, the attention rule never beat
*always drop the audio*, which is also the cheapest policy.

- The comparison is decided mostly by position, not content. Raw attention mass goes
  to whichever modality sits next to the question.
- Per-token attention is decided mostly by length. The transcript is about 17 tokens
  and the audio about 110, so per token the transcript always wins.
- The probe costs more compute than it saves. The rule has to run the audio encoder
  and the decoder on the full prompt before it can decide. Probing all layers makes
  the rule 17–84% *more* expensive than simply keeping both modalities. Probing
  fewer layers is cheaper, but no attention method gets close to the cost of
  always dropping the audio.

Section 7 compares every method on accuracy and compute in one figure.

## 1. Method

### The drop-weaker rule

1. **Probe.** The model reads the full prompt (audio + transcript + question)
   once, with no generation.
2. **Score.** At decoder layer *r*, take the attention that the query tokens pay to
   the prompt, summed over heads. Then sum it over the audio tokens (*A*) and over
   the transcript tokens (*T*).
3. **Drop.** If *A* > *T*, drop the transcript and answer from the audio alone.
   Otherwise drop the audio and answer from the transcript alone.

The rule has no thresholds and is not trained. We tested every combination of three
choices:

| Choice | Options |
| --- | --- |
| Query tokens | the **question** tokens (their mean), or the **last** prompt token |
| Comparison | raw **mass** (*A* vs *T*), or **per token** (*A*/n_audio vs *T*/n_transcript) |
| Layer | **mean over all layers** (no tuning); each **fixed layer**; or the layer **chosen by cross-validation** (5 folds × 10 repeats, stratified by question type, scored on held-out folds) |

### Prompt orders

The question tokens can only attend to what comes *before* them (causal mask). So
we probed two orders of the same prompt:

- **A, T, Q**: audio, then the instruction and transcript, then the question. This
  is the default for both Qwen models.
- **T, A, Q**: instruction and transcript, then audio, then the question on its own
  line.

Gemma's default prompt puts the audio *after* the question, which would make the
question-token variants meaningless, so Gemma was probed with both orders above.

### Scoring

The rule only ever answers with a single modality, so accuracy is replayed from the
saved, graded single-modality baseline answers (`transcript_only`, `audio_only`).
The prompt order therefore changes only **which** modality is dropped. It does not
change the answer to a given setting. The FLOP-counted reruns reproduced all 693
graded answers per model exactly, so the grades and the FLOPs match.

### FLOP accounting

FLOPs are the theoretical matmul, convolution and attention FLOPs from
`torch.utils.flop_counter`. They are counted in a separate pass from the timed one
and split into the audio encoder, the language model, prefill and decode.

The cost of the rule is:

> probe (audio encoder + decoder layers 0..*r* on the full prompt) + the chosen
> single-modality request.

## 2. Models and baselines

All results are on the 231 MELD QA questions. The models are Qwen2.5-Omni-7B
(thinker, 28 layers), Gemma 4 E4B-it (42 layers) and Qwen2-Audio-7B-Instruct (32
layers).

**FLOPs per request** (mean TFLOPs):

| Setting | Qwen2.5-Omni | Gemma 4 E4B | Qwen2-Audio |
| --- | ---: | ---: | ---: |
| Transcript only | 1.31 | 0.80 | 1.41 |
| Audio only | 2.88 | 1.58 | 5.03 |
| Audio + transcript | 3.22 | 1.78 | 5.42 |
| of which audio encoder | 0.28 | 0.065 | 2.27 |

Dropping the audio removes 59%, 55% and 74% of the compute of an audio + transcript
request. Qwen2-Audio's encoder is expensive because its processor pads every clip to
30 s. Qwen2.5-Omni also computes logits for every prompt position during prefill,
which adds about 0.2 TFLOPs per request.

**Correct answers out of 231:**

| Model | Transcript only | Audio only | Both | Best of the two, per question |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-Omni | **162** | 149 | 166 | 181 |
| Gemma 4 E4B | **151** | 135 | 146 | 170 |
| Qwen2-Audio | **152** | 140 | 149 | 178 |

The last column is the ceiling for any drop-one rule. It assumes the right modality
is kept for every question. The gap between "transcript only" and that ceiling (19
to 26 questions) is all a dropping rule could gain.

## 3. Results: drop-weaker vs naive dropping

Correct answers out of 231. "Dropped audio" counts the questions where the rule kept
the transcript. Cross-validated rows show mean ± SD over the 10 repeats. Mean-over-
layers rows have no tuning, so they need no cross-validation.

### Qwen2.5-Omni-7B

| Rule | A, T, Q | T, A, Q |
| --- | ---: | ---: |
| Always drop audio (transcript only) | **162** | **162** |
| Always drop transcript (audio only) | 149 | 149 |
| Drop one at random (expected) | 155.5 | 155.5 |
| Keep both | 166 | 166 |
| Question tokens, mass, mean over layers | 158 (dropped audio 217) | 151 (dropped audio 4) |
| Question tokens, mass, layer by CV | 156.5 ± 1.9 | 161.0 ± 0.0 |
| Question tokens, per token, mean over layers | 162 (231) | 163 (230) |
| Question tokens, per token, layer by CV | 162.0 ± 0.0 | 162.6 ± 0.8 |
| Last token, mass, mean over layers | 157 (98) | 149 (1) |
| Last token, mass, layer by CV | 161.4 ± 1.4 | 161.4 ± 0.9 |
| Last token, per token, layer by CV | 162.0 ± 0.0 | 161.5 ± 1.7 |

### Gemma 4 E4B

| Rule | A, T, Q | T, A, Q |
| --- | ---: | ---: |
| Always drop audio (transcript only) | **151** | **151** |
| Always drop transcript (audio only) | 135 | 135 |
| Drop one at random (expected) | 143 | 143 |
| Keep both | 146 | 146 |
| Question tokens, mass, mean over layers | 150 (197) | 136 (4) |
| Question tokens, mass, layer by CV | 146.0 ± 0.8 | 142.6 ± 1.5 |
| Question tokens, per token, mean over layers | 151 (231) | 151 (231) |
| Question tokens, per token, layer by CV | 150.0 ± 0.0 | 149.7 ± 1.7 |
| Last token, mass, mean over layers | 141 (15) | 135 (0) |
| Last token, mass, layer by CV | 150.0 ± 1.7 | 148.0 ± 1.7 |
| Last token, per token, layer by CV | 146.1 ± 2.6 | 150.1 ± 1.2 |

### Qwen2-Audio-7B-Instruct

| Rule | A, T, Q | T, A, Q |
| --- | ---: | ---: |
| Always drop audio (transcript only) | **152** | **152** |
| Always drop transcript (audio only) | 140 | 140 |
| Drop one at random (expected) | 146 | 146 |
| Keep both | 149 | 149 |
| Question tokens, mass, mean over layers | 140 (1) | 140 (0) |
| Question tokens, mass, layer by CV | 145.8 ± 2.9 | 140.1 ± 0.3 |
| Question tokens, per token, mean over layers | 152 (231) | 147 (42) |
| Question tokens, per token, layer by CV | 147.7 ± 1.7 | 142.9 ± 2.1 |
| Last token, mass, mean over layers | 140 (0) | 140 (0) |
| Last token, mass, layer by CV | 146.1 ± 1.7 | 141.3 ± 1.1 |
| Last token, per token, layer by CV | 145.9 ± 2.2 | 142.6 ± 2.9 |

### Compute

A drop-weaker rule that uses all layers pays the full probe and then the chosen
request:

| Model | Keep both | Always drop audio | Drop-weaker, question/mass | Drop-weaker, question/per token |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-Omni (A, T, Q) | 3.22 | 1.31 | 4.33 (+34%) | 4.19 (+30%) |
| Gemma 4 E4B (A, T, Q) | 1.78 | 0.80 | 2.64 (+49%) | 2.47 (+39%) |
| Qwen2-Audio (A, T, Q) | 5.42 | 1.41 | 9.95 (+84%) | 6.35 (+17%) |

Mean TFLOPs per question; percentages are relative to keep-both. Rules that probe
only up to an early layer are cheaper, but they are also less accurate (section 6).

### Reading the tables

- **Nothing beats always dropping the audio.** The rules that score 162–163
  (Qwen2.5-Omni) and 151 (Gemma) drop the audio for 227–231 of the 231 questions.
  They are *always drop audio* with extra steps. The one variant that differs by
  one question (163 vs 162) is noise.
- **Raw mass usually does worse than random** when it actually makes choices. The
  rows where audio is dropped 4, 1 or 0 times score at or near *always drop
  transcript*.
- **The best cross-validated rule** in each column sits at or below always-drop-audio:
  Qwen2.5-Omni 162.0 / 162.6, Gemma 150.0 / 150.1, Qwen2-Audio 147.7 / 142.9.

## 4. Which prompt order is better?

Each order was probed once. The answers scored afterwards are the same saved
single-modality answers in both cases, so the order affects only the drop decision.

| Model | Best CV rule, A, T, Q | Best CV rule, T, A, Q |
| --- | ---: | ---: |
| Qwen2.5-Omni | 162.0 | 162.6 |
| Gemma 4 E4B | 150.0 | 150.1 |
| Qwen2-Audio | **147.7** | 142.9 |

The order matters only for Qwen2-Audio, where audio first is about 5 questions
better. For the other two models the orders tie, because their best rule reduces
to always dropping the audio in either order. What the order does change is the
raw-mass decision itself. Moving the audio next to the question flips Qwen2.5-Omni's
question/mass rule from dropping the audio 217 times to dropping it 4 times. That
is the position effect shown in the examples below.

## 5. Worked examples

We reran three questions with eager attention and saved, for every layer, the
attention each prompt token receives, averaged over heads. Averaging over heads
gives the same audio/transcript ratio as the rule's sum over heads.

| ID | Type | Question | Transcript | Gold answer |
| --- | --- | --- | --- | --- |
| T062 | TEXT | How old does Monica say she is? | "I'm only 26, I'm not even thinking about babies yet." | 26 |
| A068 | AUDIO | Does Ross ask the question calmly, or with alarm? | "Phoebe, why is your bag moving?" | With alarm / surprise |
| AT028 | BOTH | How does Joey describe the person being chosen, and does he actually approve of the choice? | "Oh sure, go with the sissy." | As 'the sissy'; no, he sounds disgusted |

The examples were chosen so that the modality matters:

- **T062:** the transcript answer is right and the audio answer wrong, for all
  three models.
- **A068:** the audio answer is right and the transcript answer wrong, for
  Qwen2.5-Omni and Qwen2-Audio. Gemma gets both right.
- **AT028:** the audio answer is right for all three models. The transcript answer
  is wrong for Qwen2.5-Omni and Gemma.

### Attention by layer

Each panel shows the attention mass the question tokens pay to the audio (blue) and
to the transcript (orange) at every layer. The mass rule drops the lower line.

**T062, a transcript question.**

![T062 layers](results/attention_examples/figures/layers_T062.png)

**A068, an audio question.**

![A068 layers](results/attention_examples/figures/layers_A068.png)

**AT028, a question needing both.**

![AT028 layers](results/attention_examples/figures/layers_AT028.png)

### Attention by token

One bar per prompt token, at the middle layer. The two rows are the two orders.
This Qwen2.5-Omni example shows the position effect directly. The audio's total
attention rises from 0.08 to 0.10 when it moves next to the question, and the
transcript's falls from 0.10 to 0.07. The question's own content is unchanged.

![A068 tokens, Qwen2.5-Omni](results/attention_examples/figures/tokens_A068_qwen.png)

The same figure exists for every example and model:
`results/attention_examples/figures/tokens_<qid>_<model>.png`.

### Scores and decisions

These are the question-token attention scores, averaged over layers (the
parameter-free "mean over layers" rule). Each cell gives audio vs transcript, then
the modality kept. ✓ or ✗ marks whether the saved answer from the kept modality is
correct.

| ID | Model | Mass, A, T, Q | Mass, T, A, Q | Per token, A, T, Q | Per token, T, A, Q |
| --- | --- | --- | --- | --- | --- |
| T062 | Qwen2.5-Omni | 0.051 vs **0.117** → transcript ✓ | **0.095** vs 0.074 → audio ✗ | transcript ✓ | transcript ✓ |
| T062 | Gemma | 0.083 vs **0.165** → transcript ✓ | **0.183** vs 0.095 → audio ✗ | transcript ✓ | transcript ✓ |
| T062 | Qwen2-Audio | **0.248** vs 0.112 → audio ✗ | **0.322** vs 0.041 → audio ✗ | transcript ✓ | transcript ✓ |
| A068 | Qwen2.5-Omni | 0.045 vs **0.080** → transcript ✗ | **0.080** vs 0.037 → audio ✓ | transcript ✗ | transcript ✗ |
| A068 | Gemma | 0.067 vs **0.097** → transcript ✓ | **0.125** vs 0.059 → audio ✓ | transcript ✓ | transcript ✓ |
| A068 | Qwen2-Audio | **0.171** vs 0.067 → audio ✓ | **0.198** vs 0.031 → audio ✓ | transcript ✗ | audio ✓ |
| AT028 | Qwen2.5-Omni | 0.050 vs **0.079** → transcript ✗ | **0.093** vs 0.035 → audio ✓ | transcript ✗ | transcript ✗ |
| AT028 | Gemma | 0.061 vs **0.090** → transcript ✗ | **0.133** vs 0.056 → audio ✓ | transcript ✗ | transcript ✗ |
| AT028 | Qwen2-Audio | **0.192** vs 0.070 → audio ✓ | **0.232** vs 0.026 → audio ✓ | transcript ✓ | audio ✓ |

What the examples show:

- **For Qwen2.5-Omni and Gemma, the mass decision flips with the order in all six
  cases.** Whatever sits next to the question wins. In the T, A, Q order the
  rule happens to keep the audio for the two audio questions, but it keeps the
  audio for the transcript question T062 too, so it is not reading the question.
- **Qwen2-Audio's mass always favours the audio,** in both orders and for all
  three questions. That is why its mass rules almost never drop the audio (table
  in section 3).
- **Per token, the transcript wins almost every time.** The audio has 56–138 tokens
  against 9–18 for the transcript. The only exceptions are two narrow Qwen2-Audio
  cases (0.0035 vs 0.0031).
- **The token plots show where the attention goes.** Within the audio, attention
  falls on a few isolated tokens. In Qwen2.5-Omni the tallest bars sit at the end
  of the transcript and just before the question. A span's total is driven by
  where the span sits and how long it is, not by whether it answers the question.

The complete table, including the token counts, is
`results/attention_examples/example_scores.csv`.

## 6. Threshold routers (earlier study)

Before the drop-weaker rule, we tested learned routers on the same probe, using the
last prompt token and the model's default order. The *audio share* is
*A* / (*A* + *T*).

- Two thresholds give three routes: drop audio, drop transcript, or keep both.
- The layer, variant and thresholds are chosen by the same repeated cross-validation.
- The objective is correct answers minus λ × relative FLOPs.
- *Rerun* charges the probe plus a fresh request. *Resume* lets a keep-both decision
  continue from layer *r* without paying for those layers twice.
- Control: the same rules on token counts alone (free, known before any model
  runs).

**There is a signal for the annotation.** ROC AUC of the best layer and variant,
against a 95% shuffled-label null of about 0.62:

| Target | Qwen2.5-Omni attention / length | Gemma attention / length | Qwen2-Audio attention / length |
| --- | ---: | ---: | ---: |
| Annotated as needing audio | 0.76 / 0.74 | **0.92** / 0.73 | **0.90** / 0.74 |
| Annotated as needing transcript | 0.88 / 0.80 | **0.95** / 0.80 | 0.83 / 0.80 |
| Transcript-only answer correct | 0.64 / 0.61 | 0.69 / 0.58 | 0.71 / 0.63 |
| Audio-only answer correct | 0.57 / 0.51 | 0.58 / 0.58 | 0.62 / 0.54 |

Attention tracks what the *annotators* said a question needs, but barely predicts
whether the *model's* single-modality answer is correct. Routing by the annotation
itself (the Oracle row below) is no better than keeping both.

**But it does not make a better router.** Correct answers out of 231; FLOPs saved are
relative to keep-both.

| Policy | Qwen2.5-Omni | Gemma 4 E4B | Qwen2-Audio |
| --- | ---: | ---: | ---: |
| Always drop audio | 162 (saves 59%) | **151** (55%) | 152 (74%) |
| Keep both | 166 (0%) | 146 (0%) | 149 (0%) |
| Annotation Oracle | 165 (27%) | 146 (26%) | 154 (29%) |
| TF-IDF router (existing) | 165 (20%) | 144 (20%) | 149 (22%) |
| Best attention threshold rule | 168.7 ± 1.7, λ=0.05 (24% / 29%) | 151.0 ± 0.0, λ=0.2 (49%) | 154.6 ± 2.1, λ=0 (−34% / −7%) |
| Best length threshold rule | 167.7 ± 1.1, λ=0.05 (**50%**) | 150.6 ± 0.8, λ=0.2 (55%) | 151.4 ± 1.1, λ=0.1 (70%) |
| Cheapest correct setting (ceiling) | 183 (44%) | 177 (38%) | 186 (50%) |

- None of the best attention rules differs significantly from keep-both (McNemar
  p ≥ 0.49).
- The best Qwen2.5-Omni attention rule is within noise of a free length rule that
  saves twice the compute.
- Gemma's best attention rule learns to always drop the audio.
- Qwen2-Audio's best attention rule costs *more* than keeping both.

The complete tables are in `results/attention_router/<model>/policy_comparison.csv`.

## 7. All methods side by side

The figure and table below compare every method we tried, for all three models,
on accuracy and compute. Each method shows its best variant (the layer set, λ,
query, comparison and prompt order with the most correct answers). That choice was
made after seeing the cross-validated results, so it flatters the methods with many
variants, which are the attention-based ones. Compute is mean FLOPs per question as
a percentage of keeping both modalities, and includes the probe and the rerun.

![All methods compared](results/comparison/comparison.png)

Correct answers out of 231 (compute as % of keep-both):

| Group | Method | Qwen2.5-Omni | Gemma 4 E4B | Qwen2-Audio |
| --- | --- | ---: | ---: | ---: |
| Naive | Always drop audio | 162 (41%) | **151** (45%) | 152 (26%) |
| Naive | Always drop transcript | 149 (89%) | 135 (89%) | 140 (93%) |
| Naive | Drop one at random | 155.5 (65%) | 143 (67%) | 146 (59%) |
| Naive | Keep both | 166 (100%) | 146 (100%) | 149 (100%) |
| No probe | Annotation oracle | 165 (73%) | 146 (74%) | 154 (71%) |
| No probe | TF-IDF router | 165 (80%) | 144 (80%) | 149 (79%) |
| No probe | Length threshold | **168.8** ± 2.4 (81%) | 150.6 ± 0.8 (45%) | 151.4 ± 1.1 (30%) |
| Attention | Drop weaker | 162.6 ± 0.8 (92%) | 150.1 ± 1.2 (101%) | 147.7 ± 1.7 (105%) |
| Attention | Attention threshold | 168.7 ± 1.7 (76%) | 151.0 ± 0.0 (51%) | **154.6** ± 2.1 (134%) |
| Reference | Best single modality per question | 181 (44%) | 170 (48%) | 178 (33%) |

How to read it:

- **Always drop audio is the cheapest policy for every model**, at 26–45% of the
  compute of keeping both. Only the ceiling is cheaper, and the ceiling needs to know
  the answers.
- **The drop-weaker rule is at or below always-drop-audio on accuracy** and costs
  about as much as keeping both, because it must run the full probe first.
- **The best accuracies are within noise of free baselines.**
  - Qwen2.5-Omni: the attention threshold (168.7) ties the length threshold
    (168.8), which needs no model at all.
  - Qwen2-Audio: the attention threshold (154.6) is 2.6 above always-drop-audio,
    but it is not significant (McNemar p = 0.52 against keep-both) and it costs
    134% of keep-both against 26% for always-drop-audio.
- **No method closes much of the gap to the ceiling.** The best method recovers at most 7 of
  the 19–26 questions that a perfect drop-one rule would gain.

The table is in `results/comparison/comparison.csv`, which also lists the variant
chosen for each method.

## 8. Why it does not work

1. **Position bias.** Attention mass is concentrated near the query, so the
   modality next to the question wins. Section 5 shows the decision flipping with
   the order for both Qwen2.5-Omni and Gemma.
2. **Length confound.** Dividing by span length to remove the position effect
   swaps it for a length effect. A long audio span spreads its attention thin, so
   per token the transcript wins and the rule becomes always-drop-audio.
3. **Audio rarely helps these models.** The transcript alone is the best single
   setting for all three models. Audio fixes a wrong transcript answer on only
   19 (Qwen2.5-Omni), 19 (Gemma) and 26 (Qwen2-Audio) of the 231 questions. A rule
   has to find that small minority and must not lose any transcript answers along
   the way. No feature we tried does that.
4. **The probe is the expensive part.** To read the attention, the model must
   already have encoded the audio and run the decoder over the full prompt.
   Dropping the audio afterwards cannot recover that cost. Early layers are
   cheaper, but there the signal is mostly clip length, which is free to compute
   without any model.

A single-pass GemFilter variant, which evicts the dropped modality from the KV
cache after layer *r* instead of rerunning, would save at most the difference
between the *rerun* and *resume* columns. That is not enough to beat
always-drop-audio, so we did not build it. `AttentionRouter` in
`adamoss/routers.py` remains a stub.

## 9. Caveats

- n = 231. Differences of about ±3 questions are within noise. The CV standard
  deviations are 1–3 questions.
- All three models were graded by the LLM judge (Qwen2-7B-Instruct) only, without
  manual corrections.
- The prompt order was changed only for the probe. We did not test whether
  *answering* with both modalities in the T, A, Q order changes accuracy.
- Attention weights are taken from the eager implementation. They show where
  attention goes, not how much each token contributes to the answer. Value norms
  and the residual stream are ignored.
- The example figures use three hand-picked questions to illustrate the
  mechanism. The tables in sections 3 and 6 are the evidence.

## 10. Reproduce

Run from `baseline_eval/`, with `MELD_DATA_ROOT` pointing at a folder that contains
`MELD.Raw/`, and `HF_HUB_OFFLINE=1` once the models are cached.

```bash
python -m adamoss.prepare_audio            # 224 WAV files in $MELD_DATA_ROOT/audio

# GPU. The model key is qwen, gemma or qwen2-audio. The default layout also runs the
# FLOP-counted baselines, the signal study, the threshold study and drop-weaker.
sbatch slurm/attention_probe.sbatch qwen
sbatch slurm/attention_probe.sbatch qwen transcript-audio-question
sbatch slurm/attention_probe.sbatch gemma audio-first
sbatch slurm/attention_probe.sbatch gemma transcript-audio-question
sbatch slurm/attention_probe.sbatch qwen2-audio
sbatch slurm/attention_probe.sbatch qwen2-audio transcript-audio-question

# CPU, from the saved probes:
python -m adamoss.drop_weaker --probe-dir results/attention_probe/qwen --model-key qwen
python -m adamoss.attention_router_study --model-key qwen2-audio

# Example attention (GPU, one job per model and layout), then the figures (CPU):
python -m adamoss.attention_examples --model-id Qwen/Qwen2.5-Omni-7B --layout audio-first \
    --qids T062 A068 AT028 --output results/attention_examples/qwen-audio-first.json
python -m adamoss.plot_attention_examples --examples-dir results/attention_examples

# All methods side by side (CPU, after the probes and router studies):
python -m adamoss.compare_methods
```

On OSC, `--account=PAS2836 --clusters=ascend --partition=nextgen` worked when the
default queue was busy. Probing takes about 25 min for Qwen2.5-Omni and 63 min for
Gemma on one A100.

| File | Contents |
| --- | --- |
| `adamoss/flops.py` | FLOP counting per request (`infer --count-flops`) |
| `adamoss/attention_probe.py` | Attention per span, layer and head, plus probe FLOPs; `--layout` sets the prompt order |
| `adamoss/drop_weaker.py` | The drop-weaker rule against naive dropping |
| `adamoss/attention_signal.py` | AUC per layer, permutation null, length control |
| `adamoss/attention_router_study.py` | Cross-validated threshold routers, FLOP accounting |
| `adamoss/attention_examples.py` | Token-level attention for chosen questions |
| `adamoss/plot_attention_examples.py` | The example figures and `example_scores.csv` |
| `results/attention_probe/<model>[-<layout>]/` | `probe.npz`, `drop_weaker.csv`, `signal_*.csv` |
| `results/attention_router/<model>/` | `policy_comparison.csv`, `threshold_fits.csv` |
| `adamoss/compare_methods.py` | Every method on accuracy and compute, for all models |
| `results/attention_examples/` | Example JSON, `figures/`, `example_scores.csv` |
| `results/comparison/` | `comparison.csv`, `comparison.png` |
| `results/baselines/<model>-flops-231/`, `qwen2-audio-full-231/` | Baselines with FLOPs per request |

`results/attention_probe/qwen` and `results/attention_probe/qwen2-audio` use the A, T, Q
order. `results/attention_probe/gemma` uses Gemma's default order (audio after the
question) and only supports the last-token variants.
