# Question sets

No question set is stored in this repository. The comparison in our own work was run on 400 questions that are private, so
a reader cannot repeat it as is. `fetch_boolq.py` downloads an open set instead; the data is never committed
(`questions.jsonl` is ignored by git).

## The set: BoolQ

[BoolQ](https://huggingface.co/datasets/google/boolq), validation split: yes/no questions, each over a short passage.
Clark, Lee, Chang, Kwiatkowski, Collins and Toutanova, "BoolQ: Exploring the Surprising Difficulty of Natural Yes/No
Questions", NAACL 2019. License: [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The questions this
script writes are a conversion of that data and stay under the same license; they are not part of this repository's MIT
license.

```
python3 lab/questions/fetch_boolq.py                      # first 400 rows -> lab/questions/questions.jsonl
python3 lab/questions/fetch_boolq.py --limit 1000 --min-chars 300
```

The script uses only the Python standard library and reads the rows from the Hugging Face datasets server, 100 per request.
`--input FILE` takes rows already on disk (one `{"question", "answer", "passage"}` per line) instead.

## Format

`questions.jsonl`, one case per line: the body of a `POST /v1/systemone` request plus a number. The passage is the
`state`, the BoolQ question (capitalised, with a question mark) is the one question, of type `noul`, a yes/no question:

```
{"n": 1, "state": "<the passage>", "questions": {"q": {"type": "noul", "instructions": "<the question>?"}}}
```

A case number identifies one answer. The right answers are written to a second file beside it, `labels.jsonl` (ignored by
git as well), one line per case with the same number; they never go into a request:

```
{"n": 1, "answer": true}
```

`--labels FILE` puts it elsewhere. `compare.py --labels` reads it and counts the right answers of each engine.

## What it does not cover

BoolQ passages are short. They do not reach the long questions of our own set (p50 1249 tokens, maximum 5973), where a
wrong attention mask is easiest to see; the comparison of probabilities on our own set stays in
[docs/05-verification.md](../../docs/05-verification.md). On BoolQ the probability rule gives DIFFERENT: the engine's probabilities
stray further from the reference than between two llama.cpp builds (numbers in [docs/08-limits.md](../../docs/08-limits.md)). The service refuses prompts under 64 tokens after rendering;
`--min-chars` drops short passages beforehand, and the right value depends on the passage and the question.

How to turn the file into the three answer files and compare them: [../README.md](../README.md).
