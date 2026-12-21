"""The T-Decision judge on Loom: POST /v1/systemone as the vendor's adapter answers it, plus llama-server's
GET /v1/models and POST /completion (token-id prompts) for comparing engines.

  judge_service.py --lib libloom_text_embed.so --package PKG_DIR --adapter tdecision_adapter.py --tokenizer DIR
                   [--rows 4] [--memory-bytes N] [--alias ID] [--port 8020]

The prompt and the answer are the vendor's own (tdecision_adapter.TDecisionClient._plan and _answer, imported
unchanged); between them, instead of an HTTP call to an engine, one scheduler thread owns the package: it packs
queued questions, in arrival order, into one rows_prefill epoch while rows and the epoch's token capacity last,
and reads each question's label logprobs from the log-softmax of its logit row.
"""

import argparse
import ctypes as C
import json
import logging
import queue
import threading
import time
from collections import deque
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

MIN_TOKENS = 64  # the bidirectional package refuses shorter prompts
MAX_BODY = 4 << 20  # a question is at most one epoch of tokens; anything larger is not a question
WAIT_S = 120  # a caller typically gives up at 120 s; a request still waiting then gets an answer of its own
STALL_S = 60  # a pass longer than this is a stuck GPU, not a slow one: passes take seconds
log = logging.getLogger("judge_service")


class Refusal(Exception):
    def __init__(self, status, message, *, body_unread=False):
        super().__init__(message)
        self.status = status
        self.body_unread = body_unread  # the announced body was not consumed: the connection cannot carry another request


def body_length(header, *, limit):
    """Content-Length -> bytes to read, or Refusal: a negative length blocks the read, a huge one holds memory."""
    try:
        n = int(header or 0)
    except ValueError:
        raise Refusal(400, "Content-Length is not a number", body_unread=True) from None
    if n < 0:
        raise Refusal(400, "Content-Length is negative", body_unread=True)
    if n > limit:
        raise Refusal(413, f"body of {n} bytes is larger than {limit}", body_unread=True)
    return n


def read_body(rfile, header, *, limit):
    """The request body as JSON, or Refusal: a client that stops mid-body gets 408, not a dropped connection."""
    n = body_length(header, limit=limit)
    try:
        data = rfile.read(n)
    except (TimeoutError, OSError) as exc:
        raise Refusal(408, f"the body did not arrive: {exc}", body_unread=True) from None
    if len(data) < n:
        raise Refusal(400, f"body of {len(data)} bytes, {n} announced", body_unread=True)
    try:
        return json.loads(data)
    except ValueError as exc:
        raise Refusal(400, f"body is not JSON: {exc}") from None


def check_request(body, *, epoch, min_tokens, n_vocab):
    """-> (prompt tokens, n_probs) or Refusal with the HTTP status to answer."""
    if not isinstance(body, dict):
        raise Refusal(400, "body must be a JSON object")
    prompt = body.get("prompt")
    if not isinstance(prompt, list) or not all(isinstance(t, int) and not isinstance(t, bool) for t in prompt):
        raise Refusal(400, "prompt must be a list of token ids")
    if any(t < 0 or t >= n_vocab for t in prompt):
        raise Refusal(400, f"prompt holds a token id outside the vocabulary [0, {n_vocab})")
    if body.get("n_predict", 1) != 1:
        raise Refusal(400, "the judge answers one token: n_predict must be 1")
    if body.get("temperature", 0) not in (0, 0.0, None):
        raise Refusal(400, "the judge is greedy: temperature must be 0")
    if len(prompt) > epoch:
        raise Refusal(413, f"prompt of {len(prompt)} tokens is longer than one epoch ({epoch})")
    if len(prompt) < min_tokens:
        raise Refusal(400, f"prompt of {len(prompt)} tokens is shorter than {min_tokens}")
    n_probs = int(body.get("n_probs", 0) or 0)
    if n_probs < 0:
        raise Refusal(400, "n_probs must not be negative")
    return prompt, n_probs


def pass_size(lengths, *, rows, epoch):
    """How many queued questions, from the head, go into the next pass; one that does not fit waits at the head."""
    k = total = 0
    while k < len(lengths) and k < rows and total + lengths[k] <= epoch:
        total += lengths[k]
        k += 1
    return k


def completion_response(logits, *, n_probs, tokens_evaluated, prompt_ms=0.0):
    logprobs = log_softmax(logits)
    n = min(max(n_probs, 1), logprobs.size)
    best = np.argpartition(-logprobs, n - 1)[:n]
    best = best[np.argsort(-logprobs[best], kind="stable")]
    chosen = int(best[0])
    return {
        "content": "",
        "tokens": [chosen],
        "completion_probabilities": [{
            "id": chosen, "token": "", "logprob": float(logprobs[chosen]),
            "top_logprobs": [{"id": int(i), "token": "", "logprob": float(logprobs[i])} for i in best],
        }],
        "tokens_evaluated": tokens_evaluated,
        "timings": {"prompt_n": tokens_evaluated, "prompt_ms": prompt_ms, "predicted_n": 1},
        "stop": True,
    }


def models_response(model_id, *, n_vocab):
    return {"object": "list", "data": [{
        "id": model_id, "object": "model", "owned_by": "loom",
        "meta": {"n_vocab": n_vocab},
        "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
    }]}


def vendor_client(adapter_path, tokenizer_dir, model_id, *, n_vocab):
    """The vendor's TDecisionClient without a backend: only its prompt rendering and answer are used."""
    import importlib.util

    from transformers import AutoTokenizer

    spec = importlib.util.spec_from_file_location("tdecision_adapter", adapter_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    profile = json.loads((Path(tokenizer_dir) / "new256-profile.json").read_text())
    if profile.get("contract_id") != "oss-new256-ascii-v1" or profile.get("status") != "verified":
        raise ValueError("expected the verified New256 label map")
    ids = profile.get("token_ids")
    if (not isinstance(ids, list) or len(ids) != 256 or len(set(ids)) != 256
            or not all(isinstance(i, int) and not isinstance(i, bool) and 0 <= i < n_vocab for i in ids)):
        raise ValueError(f"the New256 label map must hold 256 distinct token ids inside the vocabulary [0, {n_vocab})")
    client = module.TDecisionClient.__new__(module.TDecisionClient)
    client.model, client._vllm, client._llama, client.processor = model_id, False, True, None
    client._tokenizer_lock = threading.Lock()
    client.token_ids = profile["token_ids"]
    client.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    return client


def log_softmax(logits):
    row = np.asarray(logits, dtype=np.float64)
    if not np.isfinite(row).all():
        raise ValueError("the logit row holds a non-finite value")
    top = row.max()
    return row - (top + np.log(np.exp(row - top).sum()))


def label_logprobs(logits, ids):
    logprobs = log_softmax(logits)
    return [(float(logprobs[i]), i) for i in ids]


def decide(client, request, ask, *, epoch, min_tokens=MIN_TOKENS):
    """A /v1/systemone request -> the vendor's answer; ask(prompts) returns one logit row per prompt."""
    try:
        payload, plans = client._plan(request)
    except ValueError as exc:
        raise Refusal(422, str(exc)) from exc
    prompts = payload["input_ids"]
    for prompt in prompts:
        if len(prompt) > epoch:
            raise Refusal(413, f"question of {len(prompt)} tokens is longer than one epoch ({epoch})")
        if len(prompt) < min_tokens:
            raise Refusal(400, f"question of {len(prompt)} tokens is shorter than {min_tokens}")
    rows = ask(prompts)
    response = [{"meta_info": {"prompt_tokens": len(prompt), "output_token_ids_logprobs": [label_logprobs(row, ids)]}}
                for prompt, row, ids in zip(prompts, rows, payload["token_ids_logprob"], strict=True)]
    return client._answer(payload, plans, response)


# --- libloom_text_embed ----------------------------------------------------------------------

class _Options(C.Structure):
    _fields_ = [("model_path", C.c_char_p), ("preset", C.c_char_p), ("device_uri", C.c_char_p),
                ("memory_bytes", C.c_uint64), ("rows", C.c_uint32), ("checkpoints", C.c_uint32)]


class _OptionsEx(C.Structure):
    _fields_ = [("struct_size", C.c_uint32), ("base", _Options), ("logits", C.c_uint32), ("elastic", C.c_uint32)]


class _Info(C.Structure):
    _fields_ = [("model_id", C.c_char * 256), ("context_capacity", C.c_uint32), ("prefill_capacity", C.c_uint32),
                ("rows", C.c_uint32), ("draft_depth", C.c_uint32), ("max_epoch_spans", C.c_uint32),
                ("max_images", C.c_uint32)]


class _LogitsInfo(C.Structure):
    _fields_ = [("supported", C.c_uint32), ("enabled", C.c_uint32), ("width", C.c_uint32), ("max_rows", C.c_uint32)]


class EngineError(RuntimeError):
    pass


class Engine:
    """One open package; every call from one thread (the library wants calls on a handle serialized)."""

    def __init__(self, lib_path, package, *, rows, memory_bytes=0):
        lib = self._lib = C.CDLL(lib_path)
        P, H = C.POINTER, C.c_void_p
        lib.loom_text_embed_open_ex.argtypes = [P(_OptionsEx), P(H), C.c_char_p, C.c_size_t]
        lib.loom_text_embed_close.argtypes = [H]
        lib.loom_text_embed_error.argtypes = [H]
        lib.loom_text_embed_error.restype = C.c_char_p
        lib.loom_text_embed_info.argtypes = [H, P(_Info)]
        lib.loom_text_embed_logits_info.argtypes = [H, P(_LogitsInfo)]
        lib.loom_text_embed_vocabulary_size.argtypes = [H]
        lib.loom_text_embed_vocabulary_size.restype = C.c_int32
        lib.loom_text_embed_chat_prepare.argtypes = [H, C.c_char_p, C.c_size_t, P(C.c_int32), C.c_size_t,
                                                     P(C.c_size_t), P(H)]
        lib.loom_text_embed_request_free.argtypes = [H]
        lib.loom_text_embed_row_begin.argtypes = [H, C.c_uint32, H, C.c_uint64, C.c_int]
        lib.loom_text_embed_row_end.argtypes = [H, C.c_uint32]
        lib.loom_text_embed_row_reset.argtypes = [H, C.c_uint32]
        lib.loom_text_embed_rows_prefill.argtypes = [H, P(C.c_uint32), C.c_size_t, P(P(C.c_int32)), P(C.c_size_t)]
        lib.loom_text_embed_row_logits.argtypes = [H, C.c_uint32, P(C.c_float), C.c_size_t, P(C.c_size_t)]
        lib.loom_text_embed_trim_idle.argtypes = [H, C.c_uint64]

        options = _OptionsEx(struct_size=C.sizeof(_OptionsEx), logits=1)
        options.base.model_path = str(package).encode()
        options.base.rows = rows
        options.base.memory_bytes = memory_bytes
        error = C.create_string_buffer(2048)
        self._h = H()
        if lib.loom_text_embed_open_ex(C.byref(options), C.byref(self._h), error, len(error)):
            raise EngineError(f"open: {error.value.decode(errors='replace')}")
        info, li = _Info(), _LogitsInfo()
        lib.loom_text_embed_info(self._h, C.byref(info))
        lib.loom_text_embed_logits_info(self._h, C.byref(li))
        if not li.enabled or not li.width:
            raise EngineError("the package was opened without logits")
        self.model_id = info.model_id.decode()
        self.rows, self.epoch = info.rows, info.prefill_capacity
        self.width = li.width
        self.n_vocab = lib.loom_text_embed_vocabulary_size(self._h)
        self._row_buf = (C.c_float * self.width)()
        body = json.dumps({"model": self.model_id, "messages": [{"role": "user", "content": "x"}],
                           "temperature": 0, "logits": True}).encode()
        scratch, count = (C.c_int32 * info.context_capacity)(), C.c_size_t()
        self._request = H()
        if lib.loom_text_embed_chat_prepare(self._h, body, len(body), scratch, info.context_capacity,
                                            C.byref(count), C.byref(self._request)):
            raise EngineError(f"chat_prepare: {self._error()}")

    def _error(self):
        return (self._lib.loom_text_embed_error(self._h) or b"").decode(errors="replace")

    def run_pass(self, prompts):
        """One epoch of whole prompts -> their logit rows, in order. Rows are freed before returning."""
        lib, k = self._lib, len(prompts)
        try:
            for r, tokens in enumerate(prompts):
                lib.loom_text_embed_row_end(self._h, r)
                lib.loom_text_embed_row_reset(self._h, r)
                status = lib.loom_text_embed_row_begin(self._h, r, self._request, len(tokens) + 16, 1)
                if status:
                    raise EngineError("row_begin: no capacity" if status == 1 else f"row_begin: {self._error()}")
            arrays = [(C.c_int32 * len(t))(*t) for t in prompts]
            idx = (C.c_uint32 * k)(*range(k))
            toks = (C.POINTER(C.c_int32) * k)(*(C.cast(a, C.POINTER(C.c_int32)) for a in arrays))
            counts = (C.c_size_t * k)(*(len(t) for t in prompts))
            if lib.loom_text_embed_rows_prefill(self._h, idx, k, toks, counts):
                raise EngineError(f"rows_prefill: {self._error()}")
            rows, got = [], C.c_size_t()
            for r in range(k):
                if lib.loom_text_embed_row_logits(self._h, r, self._row_buf, self.width, C.byref(got)):
                    raise EngineError(f"row_logits: {self._error()}")
                rows.append(np.ctypeslib.as_array(self._row_buf)[:got.value].copy())
            return rows
        finally:
            for r in range(k):
                lib.loom_text_embed_row_end(self._h, r)
                lib.loom_text_embed_row_reset(self._h, r)
            try:
                self._trim()
            except EngineError:  # cleanup must not take back answers the pass already read
                log.exception("trim after a pass failed")

    def _trim(self):
        # return idle command workspace after every pass, as loom-serve's maintenance does
        for _ in range(1000):
            status = self._lib.loom_text_embed_trim_idle(self._h, 1)
            if status < 0:
                raise EngineError(f"trim_idle: {self._error()}")
            if status == 0:
                return
            time.sleep(0.001)

    def close(self):
        if self._request:
            self._lib.loom_text_embed_request_free(self._request)
        self._lib.loom_text_embed_close(self._h)


# --- scheduler -------------------------------------------------------------------------------

class Job:
    def __init__(self, tokens):
        self.tokens = tokens
        self.done = threading.Event()
        self.logits = self.error = None
        self.prompt_ms = 0.0


class Scheduler(threading.Thread):
    def __init__(self, engine):
        super().__init__(daemon=True, name="judge-scheduler")
        self.engine = engine
        self.inbox = queue.Queue()
        self.busy_since = None

    def stalled(self, *, now, limit=STALL_S):
        return self.busy_since is not None and now - self.busy_since > limit

    @staticmethod
    def _wait(job, deadline):
        if not job.done.wait(max(0.0, deadline - time.monotonic())):
            job.error = job.error or "no pass answered the question in time"

    def submit(self, tokens, timeout=WAIT_S):
        job = Job(tokens)
        self.inbox.put(job)
        self._wait(job, time.monotonic() + timeout)
        return job

    def ask(self, prompts, timeout=WAIT_S):
        """Logit rows of several prompts, queued together so they can share a pass."""
        jobs = [Job(tokens) for tokens in prompts]
        for job in jobs:
            self.inbox.put(job)
        deadline = time.monotonic() + timeout
        for job in jobs:
            self._wait(job, deadline)
        failed = [job.error for job in jobs if job.error]
        if failed:
            raise EngineError(failed[0])
        return [job.logits for job in jobs]

    def run(self):
        pending = deque()
        while True:
            if not pending:
                pending.append(self.inbox.get())
            while True:  # whatever has arrived goes in; the pass does not wait for more
                try:
                    pending.append(self.inbox.get_nowait())
                except queue.Empty:
                    break
            try:
                self.step(pending)
            except Exception:  # noqa: BLE001 - the thread outlives one bad step; its jobs already have answers
                log.exception("scheduler step failed")

    def step(self, pending):
        """One pass over the head of `pending`; every job taken off it gets an answer, logits or error."""
        k = pass_size([len(j.tokens) for j in pending], rows=self.engine.rows, epoch=self.engine.epoch)
        if k == 0:  # longer than a whole epoch: no pass will ever take it
            job = pending.popleft()
            job.error = f"question of {len(job.tokens)} tokens is longer than one epoch ({self.engine.epoch})"
            job.done.set()
            return
        jobs = [pending.popleft() for _ in range(k)]
        started = time.perf_counter()
        self.busy_since = time.monotonic()
        try:
            rows = self.engine.run_pass([j.tokens for j in jobs])
        except Exception as exc:  # noqa: BLE001 - every waiting request must be answered
            log.exception("pass of %d failed", k)
            for j in jobs:
                j.error = str(exc)
        else:
            ms = (time.perf_counter() - started) * 1000
            for j, row in zip(jobs, rows):
                j.logits, j.prompt_ms = row, ms
        finally:
            self.busy_since = None
            for j in jobs:
                j.done.set()
        log.info("pass: %d questions, %d tokens, %.0f ms", k, sum(len(j.tokens) for j in jobs),
                 (time.perf_counter() - started) * 1000)


# --- HTTP ------------------------------------------------------------------------------------

def make_handler(engine, scheduler, client):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 30  # a client that stops sending mid-body does not hold the thread

        def _body(self):
            return read_body(self.rfile, self.headers.get("Content-Length"), limit=MAX_BODY)

        def _skip_body(self):
            """Read and drop the body of a request that is refused unread, so the next one starts at its request line."""
            try:
                n = body_length(self.headers.get("Content-Length"), limit=MAX_BODY)
                self.rfile.read(n)
            except (Refusal, TimeoutError, OSError):
                self.close_connection = True

        def _send(self, status, value):
            data = json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/v1/models":
                self._send(200, models_response(engine.model_id, n_vocab=engine.n_vocab))
            elif self.path == "/health":
                if not scheduler.is_alive() or scheduler.stalled(now=time.monotonic()):
                    self._send(503, {"status": "stalled", "scheduler_alive": scheduler.is_alive()})
                else:
                    self._send(200, {"status": "ok"})
            else:
                self._send(404, {"error": {"code": 404, "message": "not found"}})

        def do_POST(self):
            if self.path == "/v1/systemone":
                self._systemone()
                return
            if self.path != "/completion":
                self._skip_body()
                self._send(404, {"error": {"code": 404, "message": "not found"}})
                return
            try:
                body = self._body()
                tokens, n_probs = check_request(body, epoch=engine.epoch, min_tokens=MIN_TOKENS,
                                                n_vocab=engine.n_vocab)
            except Refusal as exc:
                self.close_connection = exc.body_unread
                self._send(exc.status, {"error": {"code": exc.status, "message": str(exc)}})
                return
            except (ValueError, TypeError) as exc:
                self._send(400, {"error": {"code": 400, "message": f"bad request: {exc}"}})
                return
            job = scheduler.submit(tokens)
            if job.error:
                self._send(500, {"error": {"code": 500, "message": job.error}})
                return
            try:
                answer = completion_response(job.logits, n_probs=n_probs, tokens_evaluated=len(tokens),
                                             prompt_ms=job.prompt_ms)
            except ValueError as exc:
                self._send(502, {"error": {"code": 502, "message": str(exc)}})
                return
            self._send(200, answer)

        def _systemone(self):
            try:
                body = self._body()
            except Refusal as exc:
                self.close_connection = exc.body_unread
                self._send(exc.status, {"error": str(exc)})
                return
            except ValueError as exc:
                self._send(400, {"error": f"bad request: {exc}"})
                return
            try:
                answer = decide(client, body, scheduler.ask, epoch=engine.epoch)
            except Refusal as exc:
                self._send(exc.status, {"error": str(exc)})
            except Exception:  # noqa: BLE001 - the caller gets a status, the log gets the cause
                log.exception("systemone failed")
                self._send(502, {"error": "invalid or unavailable inference response"})
            else:
                self._send(200, answer)

        def log_message(self, format, *args):  # noqa: A002
            log.debug(format, *args)

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lib", required=True)
    ap.add_argument("--package", required=True)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--memory-bytes", type=int, default=0)
    ap.add_argument("--adapter", required=True, help="the vendor's tdecision_adapter.py, imported unchanged")
    ap.add_argument("--tokenizer", required=True, help="the checkpoint's tokenizer with new256-profile.json")
    ap.add_argument("--alias", help="model id to serve, as llama-server's --alias; default: the package's")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8020)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    engine = Engine(args.lib, args.package, rows=args.rows, memory_bytes=args.memory_bytes)
    log.info("%s: rows %d, epoch %d, logits %d, vocab %d", engine.model_id, engine.rows, engine.epoch,
             engine.width, engine.n_vocab)
    if args.alias:
        engine.model_id = args.alias
    client = vendor_client(args.adapter, args.tokenizer, engine.model_id, n_vocab=engine.n_vocab)
    scheduler = Scheduler(engine)
    scheduler.start()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, scheduler, client))
    server.daemon_threads = True
    log.info("listening on %s:%d", args.host, args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
