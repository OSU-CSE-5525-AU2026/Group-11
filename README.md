# MELD QA Construction Dataset

## Project Overview

This project studies **adaptive modality routing for spoken-language question answering**.  
The main idea is that different questions may require different input modalities:

- **TEXT**: the transcript alone is sufficient.
- **AUDIO**: acoustic or paralinguistic information is needed.
- **BOTH**: the answer requires complementary information from both the transcript and the audio.

Our goal is to build a controlled QA dataset that can be used to test whether a router can correctly choose between **TEXT, AUDIO, and BOTH** for each query. The dataset supports modality-ablation experiments and adaptive routing experiments.

See the [router study](baseline_eval/ROUTER_EXPERIMENTS.md) for the Oracle, zero-shot experiments, results, and latency analysis. The [baseline evaluation guide](baseline_eval/README.md#reproducing) contains setup and run commands.

## Source Dataset

The questions are constructed from **MELD (Multimodal EmotionLines Dataset)**. Each MELD sample provides information such as the transcript, speaker, emotion/sentiment labels, dialogue ID, utterance ID, and the corresponding audio/video clip.

Each constructed QA example is linked back to its original MELD sample using:

- `split`
- `dialogue_id`
- `utterance_id`
- `audio_video_file`

This allows every question to be traced back to the original data.

## Dataset Construction

Each team member first selected one modality category and created a set of questions from MELD samples. Questions were designed to have a clear gold answer and an intended modality requirement.

The original construction table used these fields:

1. `example_id` – unique ID for the constructed QA example  
2. `split` – MELD split (`train`, `dev`, or `test`)  
3. `dialogue_id` – original MELD dialogue ID  
4. `utterance_id` – original MELD utterance ID  
5. `speaker` – speaker name  
6. `transcript` – original MELD transcript  
7. `emotion` – MELD emotion label  
8. `sentiment` – MELD sentiment label  
9. `audio_video_file` – corresponding media filename  
10. `question_type` – intended route: `TEXT`, `AUDIO`, or `BOTH`  
11. `question` – constructed QA question  
12. `gold_answer` – expected answer  
13. `route_reason` – explanation of why the assigned modality is needed  
14. `created_by` – team member who created the question  
15. `review_status` – review state (for example, `Needs Review` or `Approved`)  
16. `reviewed_by` – teammate who reviewed the question  
17. `reviewer_notes` – comments or suggested revisions from the reviewer  

The [unified QA CSV](baseline_eval/data/meld_qa.csv) contains 231 questions. Its first column holds the example IDs, and `qa_set` identifies the original baseline or expansion. Evaluation uses `question_type_corrected` when a revised label is available and `question_type` otherwise.

## Question-Type Guidelines

### TEXT
The transcript should be sufficient to answer the question. Raw audio should not provide information necessary for the answer.

### AUDIO
The question should require acoustic or paralinguistic information that cannot be reliably recovered from the transcript alone, such as tone, pauses, speaker characteristics, emphasis, or other audio cues.

### BOTH
The question should require complementary information from both modalities. For example, audio may be needed to identify a tone or event, while the transcript is needed to recover the corresponding lexical content or speaker identity.

Gold answers do not have to come directly from an existing MELD label. Human-derived answers are acceptable when they are clear, reproducible, and can be confirmed by another reviewer.

## Review Process

Team members used the following criteria to review questions from the original set:

1. **Gold Answer Reliability**  
   The answer should be clear, specific, and reasonably reproducible by another reviewer.

2. **Route Validity**  
   The assigned route should match the actual information required:
   - TEXT: transcript is sufficient
   - AUDIO: acoustic/paralinguistic information is necessary
   - BOTH: both text and audio provide necessary information

3. **Question Diversity**  
   Questions should cover different information needs instead of repeatedly using the same template.

4. **Avoiding Router Shortcuts**  
   Questions should not make the correct route trivially identifiable from a repeated keyword or phrasing pattern. The router should ideally infer what information is required by the query.

5. **Data Consistency**  
   The split, dialogue ID, utterance ID, speaker, transcript, and media filename should match the original MELD sample.

Reviewers recorded feedback in `reviewer_notes` and updated `review_status` when a question was approved or required revision.

## Evaluation

The modality-ablation baseline evaluates every question under three inference conditions:

- Transcript Only
- Audio Only
- Audio + Transcript

The [router study](baseline_eval/ROUTER_EXPERIMENTS.md#full-benchmark-results) compares the fixed-modality baselines with the annotation Oracle and zero-shot routers.

## Modality-Ablation Baseline Results

We ran the baseline on all **231 questions** with **Qwen2.5-Omni-7B** and **Gemma 4 E4B** (`google/gemma-4-E4B-it`). Each model produced 693 answers. Qwen2-7B-Instruct graded each answer against the gold answer. The table reports the original judge verdicts for these runs.

| Question type | Model | Transcript Only | Audio Only | Audio + Transcript |
| --- | --- | --- | --- | --- |
| TEXT (76) | Qwen | 75 | 66 | 75 |
| | Gemma | 74 | 62 | 74 |
| AUDIO (78) | Qwen | 45 | 49 | 50 |
| | Gemma | 42 | 41 | 41 |
| BOTH (77) | Qwen | 42 | 34 | 41 |
| | Gemma | 35 | 32 | 31 |
| All (231) | Qwen | 162 | 149 | 166 |
| | Gemma | 151 | 135 | 146 |

With transcript only, both models answered a higher share of `TEXT` questions correctly than `AUDIO` questions. With both inputs, Qwen answered four more questions correctly than with transcript only, and Gemma answered five fewer. The paired tests for these two changes yielded p-values of 0.5034 and 0.4869, respectively.

The [baseline evaluation guide](baseline_eval/README.md#full-dataset-231-questions) has confidence intervals, per-question outputs, and instructions for rerunning. The [historical 81-question results](baseline_eval/README.md#historical-81-question-results) include manual corrections to judge verdicts.
