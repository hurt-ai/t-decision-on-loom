"""Download the BoolQ validation split and write it as questions for this repository.

  fetch_boolq.py [--limit 400] [--min-chars 0] [--out questions.jsonl]
  fetch_boolq.py --input boolq.jsonl ...      # rows already on disk, no network

BoolQ (Clark et al., 2019), https://huggingface.co/datasets/google/boolq, license CC BY-SA 3.0. A BoolQ row is
{"question": ..., "answer": bool, "passage": ...}. Each row becomes one case, the body of a POST /v1/systemone request
plus a number: the passage is the state, the question is one yes/no question. The right answers go to a second file
beside the questions, {"n": ..., "answer": bool} with the same numbers; they are never part of a request.
"""
import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROWS_URL = "https://datasets-server.huggingface.co/rows"
PAGE = 100  # the most the rows endpoint returns per request
HERE = Path(__file__).resolve().parent


def fetch_page(url, retry_delays):
    """One page as JSON; a failed request is repeated after each delay of retry_delays, then the last error stands."""
    for delay in (*retry_delays, None):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if delay is None:
                raise
            time.sleep(delay)


def fetch_rows(limit, *, url=ROWS_URL, retry_delays=(2, 5, 15)):
    rows = []
    while len(rows) < limit:
        query = urllib.parse.urlencode({"dataset": "google/boolq", "config": "default", "split": "validation",
                                        "offset": len(rows), "length": min(PAGE, limit - len(rows))})
        page = [r["row"] for r in fetch_page(f"{url}?{query}", retry_delays)["rows"]]
        if not page:
            break
        rows.extend(page)
    return rows


def read_rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def instruction(question):
    question = question.strip().rstrip("?").strip()
    return question[:1].upper() + question[1:] + "?"


def kept_rows(rows, min_chars):
    return [r for r in rows if len(r["passage"]) >= min_chars]


def labels(rows, min_chars=0):
    """The right answers of the rows convert() keeps, under the same numbers."""
    return [{"n": n, "answer": r["answer"]} for n, r in enumerate(kept_rows(rows, min_chars), 1)]


def convert(rows, min_chars=0):
    """BoolQ rows -> cases numbered from 1; rows with a passage shorter than min_chars are dropped first."""
    kept = kept_rows(rows, min_chars)
    return [{"n": n, "state": r["passage"],
             "questions": {"q": {"type": "noul", "instructions": instruction(r["question"])}}}
            for n, r in enumerate(kept, 1)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, default=400, help="how many rows from the start of the split (default 400)")
    ap.add_argument("--min-chars", type=int, default=0,
                    help="drop passages shorter than this; the service refuses prompts under 64 tokens")
    ap.add_argument("--input", help="a BoolQ file on disk (one JSON row per line) instead of the download")
    ap.add_argument("--out", default=str(HERE / "questions.jsonl"))
    ap.add_argument("--labels", help="where to write the right answers (default: labels.jsonl beside --out)")
    args = ap.parse_args(argv)
    rows = read_rows(args.input) if args.input else fetch_rows(args.limit)
    rows = rows[:args.limit]
    cases = convert(rows, args.min_chars)
    truth = Path(args.labels) if args.labels else Path(args.out).with_name("labels.jsonl")
    Path(args.out).write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases))
    truth.write_text("".join(json.dumps(c) + "\n" for c in labels(rows, args.min_chars)))
    print(f"{len(cases)} cases -> {args.out}, right answers -> {truth}")


if __name__ == "__main__":
    main()
