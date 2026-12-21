"""Compare an engine's answers with a reference, by the rules of this repository.

  compare.py ENGINE.jsonl REFERENCE.jsonl --band BAND.jsonl [--labels LABELS.jsonl]

Each answer file holds one JSON object per line: {"n": <case number>, "probabilities": {<option>: <probability>, ...}}.
BAND is a second correct engine run on the same cases (for us, llama.cpp ROCm against a Vulkan reference).
LABELS holds the right answers, {"n": <case number>, "answer": true|false}, for yes/no questions whose options are
"true" and "false"; fetch_boolq.py writes it beside the questions.

With --labels the verdict is "not worse": an engine answers "yes" when its probability of "true" is above 0.5, and it
is not worse when its right answers are at least the reference's, less the gap between the reference's and the band's
right answers (the two builds of llama.cpp are both correct, so that gap is what numerics alone move). The
probabilities rule below is then printed as a description and does not decide the exit status.

Probabilities rule. For every case the difference is the largest absolute difference over the options between the
engine's probability and the reference's. The engine answers the same when its p95 of that difference (nearest rank)
is at most 1.2 times the band's, and its answer changes are at most the band's. An answer change is counted only
where the engine's own lead over its second option is at least TIE: below that, summation order decides, not the
model. Without --labels this rule decides the exit status.
"""
import argparse
import json
import math
import sys

TIE = 0.01
BAND_FACTOR = 1.2


def quantile(values, p):
    values = sorted(values)
    return values[max(0, math.ceil(len(values) * p) - 1)]  # nearest rank


def lead(probabilities):
    top = sorted(probabilities.values(), reverse=True)
    return top[0] - top[1]


def spread(engine, reference):
    """-> p95 of the per-case difference, answer changes, flips on ties; both dicts map case -> {option: p}."""
    diffs, changes, ties = [], 0, 0
    for n, p in engine.items():
        ref = reference[n]
        diffs.append(max(abs(p[o] - ref[o]) for o in ref))
        if max(p, key=p.get) != max(ref, key=ref.get):
            if lead(p) >= TIE:
                changes += 1
            else:
                ties += 1
    return {"p95": quantile(diffs, 0.95), "p50": quantile(diffs, 0.5), "max": max(diffs),
            "changes": changes, "ties": ties}


def verdict(engine, reference, band):
    got, ref_band = spread(engine, reference), spread(band, reference)
    limit = BAND_FACTOR * ref_band["p95"]
    return {"same": got["p95"] <= limit and got["changes"] <= ref_band["changes"],
            "engine": got, "band": ref_band, "limit": limit}


def count_correct(answers, truth):
    """Right answers of one engine: "yes" is a probability of "true" above 0.5; exactly 0.5 is a "no"."""
    return sum((p["true"] > 0.5) == truth[n] for n, p in answers.items())


def not_worse(engine, reference, band):
    return engine >= reference - abs(reference - band)


def load_labels(path):
    truth = {}
    with open(path) as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                n, answer = row["n"], row["answer"]
            except (ValueError, KeyError, TypeError):
                sys.exit(f"{path}, line {number}: not a label, expected {{\"n\": ..., \"answer\": true|false}}")
            if not isinstance(answer, bool):
                sys.exit(f"{path}, line {number}: the answer must be true or false, got {answer!r}")
            if n in truth:
                sys.exit(f"{path}, line {number}: label {n} given twice")
            truth[n] = answer
    return truth


def load(path):
    cases = {}
    with open(path) as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                n, probabilities = row["n"], row["probabilities"]
            except (ValueError, KeyError, TypeError):
                sys.exit(f"{path}, line {number}: not a case, expected {{\"n\": ..., \"probabilities\": {{...}}}}")
            if n in cases:
                sys.exit(f"{path}, line {number}: case {n} given twice")
            cases[n] = probabilities
    return cases


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("engine")
    ap.add_argument("reference")
    ap.add_argument("--band", required=True)
    ap.add_argument("--labels", help="the right answers: the verdict becomes 'not worse', by right answers")
    args = ap.parse_args()
    reference, engine, band = load(args.reference), load(args.engine), load(args.band)
    if not reference:
        sys.exit("the reference holds no cases: empty set, nothing to compare")
    for name, cases in (("engine", engine), ("band", band)):
        missing = sorted(reference.keys() - cases.keys())
        unknown = sorted(cases.keys() - reference.keys())
        if missing or unknown:
            sys.exit(f"{name}: missing cases {missing[:10]}, unknown cases {unknown[:10]}: not the whole set")
    truth = load_labels(args.labels) if args.labels else None
    if truth is not None:
        absent = sorted(reference.keys() - truth.keys())
        if absent:
            sys.exit(f"labels: no label for cases {absent[:10]}: not the whole set")
        for name, cases in (("engine", engine), ("reference", reference), ("band", band)):
            if any("true" not in p for p in cases.values()):
                sys.exit(f"{name}: an answer has no \"true\" option; --labels needs yes/no questions")
        right = {name: count_correct(cases, truth)
                 for name, cases in (("engine", engine), ("reference", reference), ("band", band))}
        gap = abs(right["reference"] - right["band"])
        total = len(reference)
        good = not_worse(right["engine"], right["reference"], right["band"])
        print(f"right answers of {total}: engine {right['engine']}/{total}, reference {right['reference']}/{total}, "
              f"band {right['band']}/{total}; gap between the two builds {gap}, "
              f"the engine needs at least {right['reference'] - gap}")
        print("verdict:", "NOT WORSE" if good else "WORSE")
        print("probabilities, for description only:")
    result = verdict(engine, reference, band)
    e, b = result["engine"], result["band"]
    print(f"cases {len(engine)}; difference p50 {e['p50']:.4f} p95 {e['p95']:.4f} max {e['max']:.4f}; "
          f"answer changes {e['changes']} (+{e['ties']} on ties < {TIE})")
    print(f"band: p95 {b['p95']:.5f} x {BAND_FACTOR} = {result['limit']:.5f}, changes {b['changes']} (+{b['ties']} on ties)")
    print("verdict:" if truth is None else "same by probabilities:", "SAME" if result["same"] else "DIFFERENT")
    sys.exit((0 if good else 1) if truth is not None else (0 if result["same"] else 1))


if __name__ == "__main__":
    main()
