import json
import sys
import urllib.parse
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "questions"))

PASSAGE = "The river rises in the hills and runs south for two hundred miles before it reaches the sea. " * 3


def fetch():
    import fetch_boolq as module
    return module


def boolq_file(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def run(tmp_path, rows, *extra):
    source = boolq_file(tmp_path / "boolq.jsonl", rows)
    out = tmp_path / "questions.jsonl"
    fetch().main(["--input", source, "--out", str(out), *extra])
    return [json.loads(line) for line in out.read_text().splitlines()]


def test_a_boolq_row_becomes_a_numbered_yes_no_case_with_the_passage_as_state(tmp_path):
    cases = run(tmp_path, [
        {"question": "does the river reach the sea", "answer": True, "passage": PASSAGE},
        {"question": "is the river dry", "answer": False, "passage": PASSAGE},
    ])
    assert cases == [
        {"n": 1, "state": PASSAGE,
         "questions": {"q": {"type": "noul", "instructions": "Does the river reach the sea?"}}},
        {"n": 2, "state": PASSAGE,
         "questions": {"q": {"type": "noul", "instructions": "Is the river dry?"}}},
    ]


def test_limit_keeps_the_first_rows_and_numbers_stay_consecutive(tmp_path):
    rows = [{"question": f"question {i}", "answer": True, "passage": PASSAGE} for i in range(5)]
    cases = run(tmp_path, rows, "--limit", "3")
    assert [c["n"] for c in cases] == [1, 2, 3]
    assert [c["questions"]["q"]["instructions"] for c in cases] == ["Question 0?", "Question 1?", "Question 2?"]


def test_a_passage_shorter_than_min_chars_is_dropped_before_numbering(tmp_path):
    rows = [{"question": "short one", "answer": True, "passage": "Too short."},
            {"question": "long one", "answer": True, "passage": PASSAGE}]
    cases = run(tmp_path, rows, "--min-chars", "100")
    assert [c["n"] for c in cases] == [1]
    assert cases[0]["questions"]["q"]["instructions"] == "Long one?"


def test_a_page_the_server_refuses_once_is_fetched_again_instead_of_losing_the_run():
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    seen = []

    class Rows(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.path)
            if len(seen) == 2:  # the second page: rate limited once
                self.send_response(429)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            length = int(urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)["length"][0])
            body = json.dumps({"rows": [{"row": {"question": "q", "answer": True, "passage": PASSAGE}}] * length})
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Rows)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        rows = fetch().fetch_rows(250, url=f"http://127.0.0.1:{httpd.server_port}/rows", retry_delays=(0, 0))
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert len(rows) == 250


def test_the_labels_file_holds_the_boolq_answer_under_the_same_case_number_after_dropping_short_passages(tmp_path):
    rows = [{"question": "short one", "answer": True, "passage": "Too short."},
            {"question": "long yes", "answer": True, "passage": PASSAGE},
            {"question": "long no", "answer": False, "passage": PASSAGE}]
    source = boolq_file(tmp_path / "boolq.jsonl", rows)
    out, truth = tmp_path / "questions.jsonl", tmp_path / "labels.jsonl"
    fetch().main(["--input", source, "--out", str(out), "--labels", str(truth), "--min-chars", "100"])
    assert [json.loads(line) for line in truth.read_text().splitlines()] == [
        {"n": 1, "answer": True}, {"n": 2, "answer": False}]


def test_the_labels_file_lies_beside_the_questions_by_default_and_the_questions_carry_no_answer(tmp_path):
    rows = [{"question": "does the river reach the sea", "answer": True, "passage": PASSAGE}]
    source = boolq_file(tmp_path / "boolq.jsonl", rows)
    out = tmp_path / "questions.jsonl"
    fetch().main(["--input", source, "--out", str(out)])
    assert json.loads((tmp_path / "labels.jsonl").read_text()) == {"n": 1, "answer": True}
    assert "answer" not in json.loads(out.read_text())
