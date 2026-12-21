import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def svc():
    import judge_service
    return judge_service


def adapter_body(tokens, **over):
    # what tdecision_adapter._llama_calls sends
    body = dict(prompt=tokens, n_predict=1, temperature=0.0, cache_prompt=False, stream=False,
                ignore_eos=True, n_probs=256, post_sampling_probs=False)
    body.update(over)
    return body


# --- request check ---------------------------------------------------------------------------

def test_prompt_one_token_past_the_epoch_is_refused_with_413():
    with pytest.raises(svc().Refusal) as caught:
        svc().check_request(adapter_body(list(range(6145))), epoch=6144, min_tokens=64, n_vocab=WIDTH)
    assert caught.value.status == 413


def test_prompt_exactly_one_epoch_long_is_accepted():
    tokens, n_probs = svc().check_request(adapter_body(list(range(6144))), epoch=6144, min_tokens=64, n_vocab=WIDTH)
    assert len(tokens) == 6144 and n_probs == 256


def test_prompt_shorter_than_the_package_minimum_is_refused_with_400():
    with pytest.raises(svc().Refusal) as caught:
        svc().check_request(adapter_body(list(range(63))), epoch=6144, min_tokens=64, n_vocab=WIDTH)
    assert caught.value.status == 400


def test_text_prompt_is_refused_because_the_service_takes_token_ids_only():
    with pytest.raises(svc().Refusal) as caught:
        svc().check_request(adapter_body("hello " * 100), epoch=6144, min_tokens=64, n_vocab=WIDTH)
    assert caught.value.status == 400


def test_request_for_more_than_one_token_is_refused():
    with pytest.raises(svc().Refusal) as caught:
        svc().check_request(adapter_body(list(range(100)), n_predict=2), epoch=6144, min_tokens=64, n_vocab=WIDTH)
    assert caught.value.status == 400


# --- packing a pass --------------------------------------------------------------------------

def test_five_short_questions_fill_four_rows_and_the_fifth_waits():
    assert svc().pass_size([1000] * 5, rows=4, epoch=6144) == 4


def test_question_that_does_not_fit_opens_the_next_pass_instead_of_being_skipped():
    # 3000 + 3500 > 6144: the 100-token one behind it must not jump the queue
    assert svc().pass_size([3000, 3500, 100], rows=4, epoch=6144) == 1


def test_questions_summing_to_exactly_one_epoch_share_a_pass():
    assert svc().pass_size([3072, 3072], rows=4, epoch=6144) == 2


# --- the answer in llama-server's /completion form --------------------------------------------

def test_logprobs_are_log_softmax_of_the_row():
    logits = [0.0, math.log(3.0), -1e38]  # last id: padding the head does not have
    answer = svc().completion_response(logits, n_probs=3, tokens_evaluated=100)
    [position] = answer["completion_probabilities"]
    got = {row["id"]: row["logprob"] for row in position["top_logprobs"]}
    assert got[1] == pytest.approx(math.log(0.75))
    assert got[0] == pytest.approx(math.log(0.25))


def test_top_logprobs_are_the_n_best_best_first():
    logits = [0.5, 3.0, -2.0, 1.0, 2.0]
    answer = svc().completion_response(logits, n_probs=3, tokens_evaluated=100)
    [position] = answer["completion_probabilities"]
    assert [row["id"] for row in position["top_logprobs"]] == [1, 4, 3]
    assert position["id"] == 1


def test_adapter_reads_labels_and_prompt_length_from_the_answer():
    # tdecision_adapter._llama_row: completion_probabilities[0].top_logprobs, tokens_evaluated
    logits = [float(i) for i in range(300)]
    value = svc().completion_response(logits, n_probs=256, tokens_evaluated=777)
    [position] = value["completion_probabilities"]
    ids = {row["id"] for row in position["top_logprobs"]}
    assert {299, 100} <= ids and 10 not in ids
    assert value["tokens_evaluated"] == 777


def test_models_answer_has_what_the_adapter_reads_at_start_and_no_image_modality():
    value = svc().models_response("t-decision-9b-loom", n_vocab=248320)
    [served] = value["data"]
    assert served["id"] == "t-decision-9b-loom"
    assert int(served["meta"]["n_vocab"]) == 248320
    assert "image" not in served["architecture"]["input_modalities"]


# --- the whole judge: the vendor's prompt and answer around our pass ---------------------------

def vendor_dir():
    """The publisher's files, fetched by build/fetch_model.sh: src/tdecision_adapter.py and tokenizer/."""
    import os
    path = os.environ.get("TDECISION_MODEL_DIR")
    if not path:
        pytest.fail("set TDECISION_MODEL_DIR to the directory build/fetch_model.sh filled (see build/BUILD.md)")
    return Path(path)


WIDTH = 248320


def vendor():
    return svc().vendor_client(vendor_dir() / "src" / "tdecision_adapter.py", vendor_dir() / "tokenizer",
                               "T-Decision-1", n_vocab=WIDTH)


def label_ids():
    import json
    return json.loads((vendor_dir() / "tokenizer" / "new256-profile.json").read_text())["token_ids"]


def choice(state, *names):
    return {"type": "choice", "instructions": "Which one?", "criteria": {n: f"option {n}" for n in names}}


def test_each_question_of_a_request_is_answered_from_its_own_row():
    import numpy as np
    a, b = label_ids()[:2]
    first, second = np.zeros(WIDTH), np.zeros(WIDTH)
    first[a] = math.log(3.0)   # first question: option x three times as likely
    second[b] = math.log(3.0)  # second question: option y three times as likely
    request = {"state": "some state of the work " * 20, "model": "T-Decision-1",
               "questions": {"q1": choice(None, "x", "y"), "q2": choice(None, "x", "y")}}
    value = svc().decide(vendor(), request, lambda prompts: [first, second][:len(prompts)], epoch=6144)
    assert value["answers"]["q1"]["choice"] == "x"
    assert value["answers"]["q1"]["probabilities"]["x"] == pytest.approx(0.75)
    assert value["answers"]["q2"]["choice"] == "y"
    assert value["answers"]["q2"]["probabilities"]["y"] == pytest.approx(0.75)


def test_question_longer_than_the_epoch_is_refused_with_413_before_the_gpu():
    def gpu(prompts):
        raise AssertionError("a question longer than the epoch reached the pass")
    request = {"state": "word " * 400, "model": "T-Decision-1", "questions": {"q": choice(None, "x", "y")}}
    with pytest.raises(svc().Refusal) as caught:
        svc().decide(vendor(), request, gpu, epoch=200)
    assert caught.value.status == 413


def test_request_the_vendor_rejects_is_answered_422_not_500():
    request = {"state": "s", "model": "some-other-model", "questions": {"q": choice(None, "x", "y")}}
    with pytest.raises(svc().Refusal) as caught:
        svc().decide(vendor(), request, lambda prompts: [], epoch=6144)
    assert caught.value.status == 422


# --- answers to the max review of the service ---------------------------------------------------

def test_token_outside_the_vocabulary_is_refused_before_the_gpu():
    for bad in (-1, 1000):
        with pytest.raises(svc().Refusal) as caught:
            svc().check_request(adapter_body(list(range(99)) + [bad]), epoch=6144, min_tokens=64, n_vocab=1000)
        assert caught.value.status == 400


def test_short_question_to_systemone_is_refused_with_400_like_completion():
    request = {"state": "s", "model": "T-Decision-1", "questions": {"q": choice(None, "x", "y")}}
    with pytest.raises(svc().Refusal) as caught:
        svc().decide(vendor(), request, lambda prompts: [], epoch=6144, min_tokens=100000)
    assert caught.value.status == 400


def test_row_with_infinity_is_refused_instead_of_answered_with_nan():
    with pytest.raises(ValueError):
        svc().completion_response([0.0, float("inf"), 1.0], n_probs=2, tokens_evaluated=100)


def test_body_length_that_is_negative_or_above_the_limit_is_refused():
    with pytest.raises(svc().Refusal) as negative:
        svc().body_length("-5", limit=1 << 20)
    with pytest.raises(svc().Refusal) as huge:
        svc().body_length(str(1 << 30), limit=1 << 20)
    assert (negative.value.status, huge.value.status) == (400, 413)
    assert svc().body_length("120", limit=1 << 20) == 120


class OneRowEngine:
    """An engine given as input: four rows of 100 tokens, every question answered with a row of its length."""
    rows, epoch = 4, 100

    def run_pass(self, prompts):
        return [[float(len(p))] for p in prompts]


def test_question_longer_than_the_epoch_at_the_head_is_failed_and_the_queue_moves_on():
    from collections import deque
    scheduler = svc().Scheduler(OneRowEngine())
    long, short = svc().Job(list(range(150))), svc().Job(list(range(10)))
    pending = deque([long, short])
    scheduler.step(pending)
    assert long.done.is_set() and long.error
    scheduler.step(pending)
    assert short.done.is_set() and short.logits == [10.0] and not pending


def test_request_gets_an_error_when_no_pass_answers_it_by_its_deadline():
    scheduler = svc().Scheduler(OneRowEngine())  # not started: nothing will ever answer
    job = scheduler.submit(list(range(10)), timeout=0)
    assert job.error and job.logits is None


def test_scheduler_stuck_in_a_pass_past_the_limit_is_unhealthy():
    scheduler = svc().Scheduler(OneRowEngine())
    scheduler.busy_since = 1000.0
    assert scheduler.stalled(now=1000.0 + 5, limit=60) is False
    assert scheduler.stalled(now=1000.0 + 61, limit=60) is True


class TrimFails:
    """A library given as input whose rows answer and whose trim_idle fails."""
    def __getattr__(self, name):
        return lambda *args: 0

    def loom_text_embed_row_logits(self, h, r, buf, width, got):
        buf[0] = 1.5
        got._obj.value = 1
        return 0

    def loom_text_embed_trim_idle(self, h, n):
        return -1

    def loom_text_embed_error(self, h):
        return b"device lost"


def test_failed_trim_after_a_pass_does_not_drop_its_answers():
    import ctypes as C
    engine = svc().Engine.__new__(svc().Engine)
    engine._lib, engine._h, engine._request = TrimFails(), C.c_void_p(), C.c_void_p()
    engine.width, engine._row_buf = 1, (C.c_float * 1)()
    rows = engine.run_pass([list(range(70))])
    assert [list(r) for r in rows] == [[1.5]]


def test_label_map_with_repeated_ids_is_refused_at_start(tmp_path):
    import json
    import shutil
    shutil.copytree(vendor_dir() / "tokenizer", tmp_path / "tok")
    profile = tmp_path / "tok" / "new256-profile.json"
    bad = json.loads(profile.read_text())
    bad["token_ids"][1] = bad["token_ids"][0]
    profile.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        svc().vendor_client(vendor_dir() / "src" / "tdecision_adapter.py", tmp_path / "tok", "T-Decision-1",
                            n_vocab=WIDTH)


class StalledClient:
    """A request stream given as input: the client announced a body and stopped sending."""
    def read(self, n):
        raise TimeoutError("timed out")


def test_body_the_client_stops_sending_is_answered_408_not_dropped():
    with pytest.raises(svc().Refusal) as caught:
        svc().read_body(StalledClient(), "500", limit=1 << 20)
    assert caught.value.status == 408


def test_label_id_outside_the_vocabulary_is_refused_at_start_not_per_request():
    with pytest.raises(ValueError, match="vocabulary"):
        svc().vendor_client(vendor_dir() / "src" / "tdecision_adapter.py", vendor_dir() / "tokenizer",
                            "T-Decision-1", n_vocab=10)


# --- keep-alive: a refusal must leave the connection in a state the next request can use -------

class Served:
    """The engine of the service given as input: the real HTTP server needs no model for these paths."""
    model_id, n_vocab, epoch = "T-Decision-1", WIDTH, 6144


@pytest.fixture
def server():
    import threading
    from http.server import ThreadingHTTPServer
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), svc().make_handler(Served(), None, None))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address
    httpd.shutdown()
    httpd.server_close()


def connect(address):
    import socket
    sock = socket.create_connection(address, timeout=3)
    return sock, sock.makefile("rb")


def read_response(stream):
    status = int(stream.readline().split()[1])
    length = 0
    while (line := stream.readline()) not in (b"\r\n", b""):
        name, _, value = line.decode().partition(":")
        if name.lower() == "content-length":
            length = int(value)
    return status, stream.read(length)


def test_request_to_an_unknown_path_with_a_body_does_not_corrupt_the_next_request_on_the_connection(server):
    sock, stream = connect(server)
    sock.sendall(b"POST /nowhere HTTP/1.1\r\nHost: x\r\nContent-Length: 20\r\n\r\n" + b"x" * 20)
    assert read_response(stream)[0] == 404
    sock.sendall(b"GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n")
    status, body = read_response(stream)
    assert status == 200 and b"T-Decision-1" in body


def test_refusal_before_the_body_was_read_closes_the_connection(server):
    sock, stream = connect(server)
    sock.sendall(b"POST /completion HTTP/1.1\r\nHost: x\r\nContent-Length: 5242880\r\n\r\n" + b"x" * 100)
    assert read_response(stream)[0] == 413
    sock.settimeout(1)
    try:
        rest = stream.read(1)
    except TimeoutError:
        rest = None  # still open: the next request would be read from the leftover of this body
    assert rest == b""
