# Historical prompts and development runs

The historical classifier used Qwen2.5-0.5B-Instruct revision `7ae557604adf67be50417f59c2c2f167def9a775`.
The final router used Qwen2.5-1.5B-Instruct revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.

The active router uses the one-pass evidence prompt. The replay script uses
archived decisions to reproduce the historical comparison.

## Three-choice routing

The classifier compared the next-token logits for A, B, and C after applying
the model's chat template. The choices were TEXT, AUDIO, and BOTH in that order.

```text
Choose the input for answering a question about a recorded conversation.
Base your choice on the evidence requested by the question.

A = TEXT. A transcript is sufficient to answer from the spoken wording or facts.
B = AUDIO. The recording provides the needed delivery, timing, or sound cues.
    The recording contains the spoken words as well.
C = BOTH. The answer benefits from both audible evidence and a separate
    transcript, for example when the question connects a specific phrase
    with an audible event and needs its exact wording.

Choose the smallest input that is likely to support a reliable answer.
Reply with one letter: A, B, or C.

Question: {question}
```

## Transcript sufficiency

Yes selected TEXT. No triggered the recording-sufficiency prompt.

```text
Decide what evidence the following question needs. You do not need to answer it.
A written transcript gives the words spoken. It does not capture how they were
said, who can be identified by their voice, pauses, or other audible events.

Question: {question}

Could a reader reliably answer every part from a written transcript alone?
Reply Yes if the words in a transcript suffice. Reply No if you need audible evidence.
Answer with one word: Yes or No.
```

## Recording sufficiency

Yes selected AUDIO. No selected BOTH.

```text
Decide what evidence the following question needs. You do not need to answer it.
The question already needs audible evidence. A recording includes the words
spoken as well as delivery, timing, voices, and background sounds.

Question: {question}

Could a listener reliably answer every part from the recording alone?
Reply Yes if the recording suffices. Reply No if a separate written transcript
is also needed to verify the wording reliably.
Answer with one word: Yes or No.
```

## Reversed diagnostic prompt

```text
A transcript gives the words spoken. A recording can also give timing, voice, and delivery.
Question: {question}
Are sound or vocal delivery essential to answer the question? Answer with one word: Yes or No.
```

Using Python's `random.Random(41)`, we drew four questions from each class
in the order TEXT, AUDIO, BOTH. We ran all three sufficiency probes on each
question and archived forced-token, token-variant, and greedy answers.
Greedy decoding used at most five new tokens.

For the model comparison, we excluded the 12 diagnostic IDs and questions
that matched the 231-question benchmark after normalizing text. Using
`random.Random(20261202)`, we sampled 16 TEXT, 8 AUDIO, and 8 BOTH questions
in that order. Both models used the same evidence prompt and one next-token
comparison. The archived CSVs record the exact IDs.
