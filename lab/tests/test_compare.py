import json
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB))


def compare():
    import compare as module
    return module


def case(n, **probabilities):
    return {"n": n, "probabilities": probabilities}


def write(path, cases):
    path.write_text("".join(json.dumps(c) + "\n" for c in cases))
    return str(path)


def test_p95_of_400_values_is_the_380th_smallest():
    values = [i / 1000 for i in range(400, 0, -1)]
    assert compare().quantile(values, 0.95) == 0.380


def test_a_flip_where_the_engine_leads_by_less_than_the_tie_margin_is_not_an_answer_change():
    ref = {1: {"a": 0.60, "b": 0.40}}
    engine = {1: {"a": 0.4975, "b": 0.5025}}  # flipped, but only 0.005 apart
    result = compare().spread(engine, ref)
    assert result["changes"] == 0 and result["ties"] == 1


def test_a_flip_with_a_clear_lead_is_an_answer_change():
    ref = {1: {"a": 0.60, "b": 0.40}}
    engine = {1: {"a": 0.30, "b": 0.70}}
    assert compare().spread(engine, ref)["changes"] == 1


def test_an_engine_wider_than_the_band_is_different():
    ref = {n: {"a": 0.5, "b": 0.5} for n in range(1, 21)}
    band = {n: {"a": 0.51, "b": 0.49} for n in range(1, 21)}
    wide = {n: {"a": 0.60, "b": 0.40} for n in range(1, 21)}
    assert compare().verdict(wide, ref, band)["same"] is False


def test_an_engine_inside_the_band_is_same():
    ref = {n: {"a": 0.5, "b": 0.5} for n in range(1, 21)}
    band = {n: {"a": 0.52, "b": 0.48} for n in range(1, 21)}
    close = {n: {"a": 0.51, "b": 0.49} for n in range(1, 21)}
    assert compare().verdict(close, ref, band)["same"] is True


def test_a_run_missing_one_case_is_refused_not_compared(tmp_path):
    ref = write(tmp_path / "ref.jsonl", [case(1, a=0.5, b=0.5), case(2, a=0.5, b=0.5)])
    engine = write(tmp_path / "engine.jsonl", [case(1, a=0.5, b=0.5)])
    run = subprocess.run([sys.executable, str(LAB / "compare.py"), engine, ref, "--band", ref],
                         capture_output=True, text=True)
    assert run.returncode != 0 and "missing" in run.stderr and "SAME" not in run.stdout


def run_compare(tmp_path, engine, reference, band):
    paths = [write(tmp_path / f"{name}.jsonl", cases) for name, cases in
             (("engine", engine), ("ref", reference), ("band", band))]
    return subprocess.run([sys.executable, str(LAB / "compare.py"), paths[0], paths[1], "--band", paths[2]],
                          capture_output=True, text=True)


def test_a_case_number_given_twice_is_refused_instead_of_the_last_row_winning(tmp_path):
    ref = [case(1, a=0.5, b=0.5), case(2, a=0.5, b=0.5)]
    doubled = [case(1, a=0.5, b=0.5), case(2, a=0.5, b=0.5), case(2, a=0.9, b=0.1)]
    run = run_compare(tmp_path, doubled, ref, ref)
    assert run.returncode != 0 and "Traceback" not in run.stderr and "twice" in run.stderr


def test_a_line_that_is_not_a_case_is_refused_with_its_line_number_not_a_key_error(tmp_path):
    ref = [case(1, a=0.5, b=0.5), case(2, a=0.5, b=0.5)]
    broken = [case(1, a=0.5, b=0.5), {"n": 2, "error": "HTTP 400"}]
    run = run_compare(tmp_path, broken, ref, ref)
    assert run.returncode != 0 and "Traceback" not in run.stderr and "line 2" in run.stderr


def test_three_empty_files_are_refused_as_not_comparable(tmp_path):
    run = run_compare(tmp_path, [], [], [])
    assert run.returncode != 0 and "Traceback" not in run.stderr and "empty" in run.stderr


def yes(n):
    return case(n, **{"true": 0.9, "false": 0.1})


def no(n):
    return case(n, **{"true": 0.1, "false": 0.9})


def labels(*answers):
    return [{"n": n, "answer": a} for n, a in enumerate(answers, 1)]


def run_graded(tmp_path, engine, reference, band, truth):
    paths = [write(tmp_path / f"{name}.jsonl", cases) for name, cases in
             (("engine", engine), ("ref", reference), ("band", band), ("labels", truth))]
    return subprocess.run([sys.executable, str(LAB / "compare.py"), paths[0], paths[1], "--band", paths[2],
                           "--labels", paths[3]], capture_output=True, text=True)


def test_a_probability_of_exactly_one_half_is_a_no_not_a_yes():
    truth = {1: False, 2: True}
    answers = {1: {"true": 0.5, "false": 0.5}, 2: {"true": 0.5, "false": 0.5}}
    assert compare().count_correct(answers, truth) == 1


def test_an_engine_one_answer_below_the_reference_is_worse_when_the_two_builds_agree_exactly():
    assert compare().not_worse(engine=356, reference=357, band=357) is False


def test_an_engine_at_the_reference_count_is_not_worse():
    assert compare().not_worse(engine=357, reference=357, band=357) is True


def test_the_gap_between_the_two_builds_is_the_allowance_below_the_reference():
    assert compare().not_worse(engine=353, reference=357, band=353) is True
    assert compare().not_worse(engine=352, reference=357, band=353) is False


def test_an_engine_that_answers_fewer_questions_right_exits_nonzero_even_when_probabilities_are_close(tmp_path):
    truth = labels(True, True, True, True)
    reference = [yes(1), yes(2), yes(3), no(4)]
    band = [yes(1), yes(2), yes(3), no(4)]
    engine = [yes(1), yes(2), no(3), no(4)]  # one more wrong answer than both llama.cpp runs
    run = run_graded(tmp_path, engine, reference, band, truth)
    assert run.returncode == 1 and "verdict: WORSE" in run.stdout


def test_an_engine_with_more_right_answers_than_the_reference_exits_zero_whatever_the_probabilities_say(tmp_path):
    truth = labels(True, True, True, True)
    reference = [yes(1), yes(2), no(3), no(4)]
    band = [yes(1), yes(2), no(3), no(4)]
    engine = [yes(1), yes(2), yes(3), no(4)]  # answers differ from the reference, in the right direction
    run = run_graded(tmp_path, engine, reference, band, truth)
    assert run.returncode == 0 and "verdict: NOT WORSE" in run.stdout and "3/4" in run.stdout


def test_a_case_without_a_label_is_refused_not_scored_as_wrong(tmp_path):
    cases = [yes(1), yes(2)]
    run = run_graded(tmp_path, cases, cases, cases, [{"n": 1, "answer": True}])
    assert run.returncode != 0 and "Traceback" not in run.stderr
    assert "labels: no label for cases [2]" in run.stderr


def test_a_label_that_is_not_true_or_false_is_refused_with_its_line_number(tmp_path):
    cases = [yes(1), yes(2)]
    run = run_graded(tmp_path, cases, cases, cases, [{"n": 1, "answer": True}, {"n": 2, "answer": "yes"}])
    assert run.returncode != 0 and "Traceback" not in run.stderr and "line 2" in run.stderr


def test_an_answer_without_a_true_option_is_refused_not_read_as_a_no(tmp_path):
    cases = [case(1, a=0.7, b=0.3)]
    run = run_graded(tmp_path, cases, cases, cases, [{"n": 1, "answer": True}])
    assert run.returncode != 0 and "Traceback" not in run.stderr and "true" in run.stderr
