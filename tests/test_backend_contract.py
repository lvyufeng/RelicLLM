from __future__ import annotations

import ast
import hashlib
import json
import re
import threading
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from urllib import error, request

import pytest

from relicllm.api import (
    BackendCapabilities,
    ConfigurationError,
    EngineArgs,
    GenerationRequest,
    GenerationResult,
    SamplingParams,
    TokenEvent,
    UnsupportedFeatureError,
    Usage,
)
from relicllm.backends.base import (
    _STOPPED_FINISH_REASONS,
    BackendBase,
    RuntimeAdapter,
    settled_text,
)
from relicllm.engine import LLM
from relicllm.server.metrics import HISTOGRAMS, Metrics
from relicllm.server.openai import OpenAIHandler, RelicLLMHTTPServer


class ContractBackend(BackendBase):
    def __init__(self, fail: bool = False):
        super().__init__()
        self._ready = True
        self._fail = fail
        self.seen: list = []

    @property
    def capabilities(self):
        return BackendCapabilities(name="fake", supports_streaming=True, supports_cancellation=True)

    def generate(self, requests):
        self.seen.extend(requests)
        if self._fail:
            raise UnsupportedFeatureError("logprobs are not exposed by this backend")
        return [GenerationResult(
            request_id=req.request_id,
            token_ids=[11],
            text="ok",
            usage=Usage(2, 1),
        ) for req in requests]

    def stream(self, req):
        self._begin_request(req.request_id)
        self.seen.append(req)
        try:
            if self._fail:
                yield TokenEvent(req.request_id, text="o", token_id=11)
                raise UnsupportedFeatureError("stop strings are not exposed by this backend")
            yield TokenEvent(req.request_id, text="o", token_id=11)
            yield TokenEvent(req.request_id, text="k", token_id=12, finish_reason="stop", usage=Usage(2, 2))
        finally:
            self._clear_request(req.request_id)


def _server(fail: bool = False, backend: ContractBackend | None = None):
    backend = backend or ContractBackend(fail=fail)
    server = RelicLLMHTTPServer(("127.0.0.1", 0), OpenAIHandler, backend, "fake-model")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def _post(base, path, body):
    req = request.Request(
        base + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=10) as response:
        return json.loads(response.read().decode())


def _post_raw(base, path, body):
    req = request.Request(
        base + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=10) as response:
        return response.read().decode()


def _metric_value(text: str, name: str) -> float:
    for line in text.splitlines():
        if line.startswith(f"relicllm_{name} "):
            return float(line.rsplit(" ", 1)[-1])
    raise AssertionError(f"metric {name} not exported:\n{text}")


_BUCKET_LINE = re.compile(
    r'^relicllm_(?P<family>\w+)_bucket\{le="(?P<bound>[^"]+)"\} (?P<count>\S+)$'
)


def _buckets(text: str, family: str) -> list[tuple[str, float]]:
    """The `_bucket` series of one family, in exposition order."""
    found = []
    for line in text.splitlines():
        match = _BUCKET_LINE.match(line)
        if match and match.group("family") == family:
            found.append((match.group("bound"), float(match.group("count"))))
    return found


def _metrics(base: str) -> str:
    with request.urlopen(base + "/metrics", timeout=10) as response:
        return response.read().decode()


class TokenCountBackend(ContractBackend):
    """Streams a fixed number of token-bearing events and nothing else."""

    def __init__(self, tokens: int):
        super().__init__()
        self._tokens = tokens

    def stream(self, req):
        self._begin_request(req.request_id)
        try:
            for index in range(self._tokens):
                yield TokenEvent(
                    req.request_id,
                    text="x",
                    token_id=100 + index,
                    finish_reason="stop" if index == self._tokens - 1 else None,
                )
        finally:
            self._clear_request(req.request_id)


def test_shared_server_routes_chat_and_completions():
    server, base = _server()
    try:
        chat = _post(base, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
        assert chat["object"] == "chat.completion"
        assert chat["choices"][0]["message"]["content"] == "ok"
        completion = _post(base, "/v1/completions", {"prompt": "hi"})
        assert completion["object"] == "text_completion"
        assert completion["choices"][0]["text"] == "ok"
        with request.urlopen(base + "/ready", timeout=10) as response:
            assert response.status == 200
        metrics = _metrics(base)
        assert "relicllm_requests_total" in metrics
        # The active-request gauge must return to zero once requests finish.
        assert _metric_value(metrics, "requests_active") == 0.0
        assert _metric_value(metrics, "prompt_tokens_total") == 4.0
    finally:
        server.shutdown()
        server.server_close()


def test_completion_streaming_uses_text_completion_chunks():
    server, base = _server()
    try:
        for metric in ("requests_total", "requests_active"):
            assert _metric_value(_metrics(base), metric) == 0
        raw = _post_raw(base, "/v1/completions", {"prompt": [123, 0], "stream": True})
        assert server.backend.seen[-1].prompt_tokens == [123, 0]
        payloads = [line[len("data: "):] for line in raw.splitlines() if line.startswith("data: ")]
        assert payloads[-1] == "[DONE]"
        chunks = [json.loads(item) for item in payloads if item != "[DONE]"]
        assert all(chunk["object"] == "text_completion" for chunk in chunks)
        assert "".join(chunk["choices"][0]["text"] for chunk in chunks) == "ok"
        assert [chunk["token_id"] for chunk in chunks] == [11, 12]
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        assert chunks[-1]["usage"]["completion_tokens"] == 2
    finally:
        server.shutdown()
        server.server_close()


def test_four_native_window_prompts_reach_the_stream_backend_without_truncation():
    # This checks HTTP parsing/transport, not model capacity or packed decode.
    prompt_size = 1_048_576 - 64
    admitted = threading.Barrier(4)
    expected = {}
    payloads = {}
    for lane in range(4):
        request_id = f"native-window-{lane}"
        ids = array("I", [12345 + lane, 247, 5482, 910, 100500, 64, 300, 3982]) * (prompt_size // 8)
        expected[request_id] = hashlib.sha256(ids).hexdigest()
        payloads[request_id] = json.dumps({
            "request_id": request_id, "prompt": ids.tolist(), "max_tokens": 64, "stream": True,
        }, separators=(",", ":")).encode("ascii")

    class CheckingBackend(ContractBackend):
        def stream(self, req):
            assert req.prompt is None and len(req.prompt_tokens) == prompt_size
            assert req.sampling_params.max_tokens == 64
            assert hashlib.sha256(array("I", req.prompt_tokens)).hexdigest() == expected[req.request_id]
            admitted.wait(timeout=30)
            yield TokenEvent(req.request_id, text="ok", token_id=11,
                             finish_reason="stop", usage=Usage(prompt_size, 1))

    server, base = _server(backend=CheckingBackend())
    try:
        def post(item):
            request_id, payload = item
            req = request.Request(base + "/v1/completions", data=payload,
                                  headers={"Content-Type": "application/json"}, method="POST")
            with request.urlopen(req, timeout=30) as response:
                events = [line[len(b"data: "):] for line in response.read().splitlines()
                          if line.startswith(b"data: ")]
            chunk, done = events
            assert done == b"[DONE]"
            chunk = json.loads(chunk)
            assert chunk["id"] == request_id and chunk["token_id"] == 11
            assert chunk["usage"]["prompt_tokens"] == prompt_size

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(post, payloads.items()))
    finally:
        server.shutdown()
        server.server_close()


def test_chat_streaming_keeps_chat_chunk_schema():
    server, base = _server()
    try:
        raw = _post_raw(base, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "stream": True})
        payloads = [line[len("data: "):] for line in raw.splitlines() if line.startswith("data: ")]
        chunks = [json.loads(item) for item in payloads if item != "[DONE]"]
        assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
        assert "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in chunks) == "ok"
        assert chunks[-1]["object"] == "chat.completion.chunk"
    finally:
        server.shutdown()
        server.server_close()


def test_typed_backend_errors_map_to_http_status():
    server, base = _server(fail=True)
    try:
        try:
            _post(base, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
            raise AssertionError("expected an HTTP error")
        except error.HTTPError as exc:
            assert exc.code == 400
            body = json.loads(exc.read().decode())
            assert body["error"]["type"] == "unsupported_feature"
        metrics = _metrics(base)
        assert _metric_value(metrics, "request_errors_total") == 1.0
    finally:
        server.shutdown()
        server.server_close()


def test_stream_backend_failure_is_reported_in_band():
    server, base = _server(fail=True)
    try:
        raw = _post_raw(base, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "stream": True})
        payloads = [line[len("data: "):] for line in raw.splitlines() if line.startswith("data: ")]
        assert payloads[-1] == "[DONE]"
        errors = [json.loads(item) for item in payloads if item != "[DONE]" and "error" in item]
        assert errors and errors[-1]["error"]["type"] == "unsupported_feature"
    finally:
        server.shutdown()
        server.server_close()


def test_chat_requests_carry_normalized_messages_to_the_backend():
    backend = ContractBackend()
    server, base = _server(backend=backend)
    try:
        _post(base, "/v1/chat/completions", {
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            ],
            "tools": [{"type": "function", "function": {"name": "weather"}}],
            "tool_choice": "required",
            "reasoning_effort": "high",
        })
        request = backend.seen[-1]
        # The backend receives the normalized messages so it can apply its own
        # chat template rather than a flattened "role: content" string.
        assert request.metadata["messages"][0]["role"] == "system"
        assert request.metadata["messages"][0]["tools"] == [
            {"type": "function", "function": {"name": "weather"}}
        ]
        assert request.metadata["thinking_mode"] == "thinking"
        assert request.metadata["reasoning_effort"] == "high"
        assert "must call at least one available tool" in request.metadata["messages"][-1]["content"]
    finally:
        server.shutdown()
        server.server_close()


def test_http_chat_uses_shared_request_builder():
    backend = ContractBackend()
    server, base = _server(backend=backend)
    try:
        _post(base, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hi"}],
            "request_id": "http-chat-1",
            "max_completion_tokens": 9,
        })
        request = backend.seen[-1]
        assert request.request_id == "http-chat-1"
        assert request.prompt == "user: hi"
        assert request.sampling_params.max_tokens == 9
    finally:
        server.shutdown()
        server.server_close()



def test_completion_requests_keep_raw_prompt_path():
    backend = ContractBackend()
    server, base = _server(backend=backend)
    try:
        _post(base, "/v1/completions", {
            "prompt": "raw completion",
            "request_id": "completion-1",
            "max_tokens": 5,
        })
        request = backend.seen[-1]
        assert request.request_id == "completion-1"
        assert request.prompt == "raw completion"
        assert "messages" not in request.metadata
    finally:
        server.shutdown()
        server.server_close()



def test_http_and_protocol_builder_construct_equivalent_chat_requests():
    from relicllm.api import SamplingParams
    from relicllm.protocol import build_chat_request

    body = {
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        "tools": [{"type": "function", "function": {"name": "weather"}}],
        "tool_choice": "required",
        "reasoning_effort": "high",
        "response_format": {"type": "json_object"},
        "max_tokens": 9,
    }
    expected = build_chat_request(body, SamplingParams.from_openai(body), request_id="parity")
    backend = ContractBackend()
    server, base = _server(backend=backend)
    try:
        _post(base, "/v1/chat/completions", body)
        actual = backend.seen[-1]
        assert actual.prompt == expected.prompt
        assert actual.metadata == expected.metadata
        assert actual.sampling_params == expected.sampling_params
    finally:
        server.shutdown()
        server.server_close()




def test_invalid_chat_and_completion_bodies_are_rejected():
    server, base = _server()
    try:
        for path, body in (
            ("/v1/chat/completions", {"messages": []}),
            ("/v1/chat/completions", {"messages": ["hi"]}),
            ("/v1/completions", {"prompt": ""}),
            ("/v1/completions", {"prompt": [1, "text"]}),
            ("/v1/completions", {"prompt": [-1]}),
            ("/v1/completions", {"prompt": [True]}),
        ):
            try:
                _post(base, path, body)
                raise AssertionError(f"expected an HTTP error for {path} {body}")
            except error.HTTPError as exc:
                assert exc.code == 400
                assert json.loads(exc.read().decode())["error"]["type"] == "invalid_request_error"
    finally:
        server.shutdown()
        server.server_close()


def test_reasoning_and_tool_calls_are_forwarded_in_responses():
    class ReasoningBackend(ContractBackend):
        def generate(self, requests):
            return [GenerationResult(
                request_id=req.request_id,
                token_ids=[11],
                text="answer",
                usage=Usage(1, 1),
                metadata={
                    "reasoning_content": "because",
                    "tool_calls": [{"id": "call_1", "type": "function",
                                    "function": {"name": "weather", "arguments": "{}"}}],
                },
            ) for req in requests]

        def stream(self, req):
            self._begin_request(req.request_id)
            try:
                yield TokenEvent(req.request_id, text="", metadata={"reasoning_content": "because"})
                yield TokenEvent(req.request_id, text="answer", token_id=11, finish_reason="stop",
                                 usage=Usage(1, 1))
            finally:
                self._clear_request(req.request_id)

    server, base = _server(backend=ReasoningBackend())
    try:
        chat = _post(base, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
        message = chat["choices"][0]["message"]
        assert message["reasoning_content"] == "because"
        assert message["tool_calls"][0]["function"]["name"] == "weather"

        raw = _post_raw(base, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hi"}], "stream": True,
        })
        chunks = [json.loads(item) for item in
                  (line[len("data: "):] for line in raw.splitlines() if line.startswith("data: "))
                  if item != "[DONE]"]
        assert any(chunk["choices"][0]["delta"].get("reasoning_content") == "because" for chunk in chunks)
    finally:
        server.shutdown()
        server.server_close()


def test_a_request_for_several_choices_is_a_request_per_choice():
    """`n` is served by running the request again, one level above the runtime.

    The backend is handed three requests and echoes three results, so the response has three choices
    -- and the ids it saw say which choice each was, which is also how a cancellation reaches them.
    The usage is the group's: the prompt counted once, the completion summed.
    """
    backend = ContractBackend()
    server, base = _server(backend=backend)
    try:
        body = _post(
            base,
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "n": 3, "max_tokens": 4},
        )
    finally:
        server.shutdown()
        server.server_close()

    assert [choice["index"] for choice in body["choices"]] == [0, 1, 2]
    assert [choice["message"]["content"] for choice in body["choices"]] == ["ok", "ok", "ok"]
    assert body["usage"] == {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}

    ids = [request.request_id for request in backend.seen]
    assert len(ids) == 3
    bases = {request_id.split("#")[0] for request_id in ids}
    assert len(bases) == 1
    assert sorted(request_id.split("#")[1] for request_id in ids) == ["0", "1", "2"]
    # Every choice asks for one, which is the shape an adapter's single-result contract needs.
    assert {request.sampling_params.n for request in backend.seen} == {1}


def test_a_completions_request_for_several_choices_is_a_request_per_choice():
    """The same fan-out on the other endpoint, whose response shape is its own."""
    backend = ContractBackend()
    server, base = _server(backend=backend)
    try:
        body = _post(base, "/v1/completions", {"prompt": "hi", "n": 2, "max_tokens": 4})
    finally:
        server.shutdown()
        server.server_close()

    assert [choice["index"] for choice in body["choices"]] == [0, 1]
    assert [choice["text"] for choice in body["choices"]] == ["ok", "ok"]
    # Always present on this endpoint, null when none was asked for.
    assert [choice["logprobs"] for choice in body["choices"]] == [None, None]
    assert body["usage"]["completion_tokens"] == 2


def test_a_streamed_multi_choice_response_names_the_choice_of_every_chunk():
    """A client accumulating per index has to be able to put each chunk where it belongs.

    The choices arrive one after the other rather than interleaved -- the runtime is streamed one
    request at a time -- and that is invisible to a client because an OpenAI stream is keyed by the
    index each chunk carries. Each choice opens with its own role delta, the way a single-choice
    stream opens with one.
    """
    backend = ContractBackend()
    server, base = _server(backend=backend)
    try:
        raw = _post_raw(
            base,
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "n": 2, "stream": True},
        )
    finally:
        server.shutdown()
        server.server_close()

    lines = [
        line[len("data: "):] for line in raw.splitlines() if line.startswith("data: ")
    ]
    assert lines[-1] == "[DONE]"
    # Once for the response, not once per choice: the terminator ends the stream, and a client that
    # stopped reading at the first one would lose every choice after it.
    assert lines.count("[DONE]") == 1
    chunks = [json.loads(line) for line in lines if line != "[DONE]"]

    texts: dict[int, str] = {}
    roles: dict[int, int] = {}
    for chunk in chunks:
        (choice,) = chunk["choices"]
        index = choice["index"]
        delta = choice["delta"]
        if delta.get("role"):
            roles[index] = roles.get(index, 0) + 1
        texts[index] = texts.get(index, "") + delta.get("content", "")

    assert texts == {0: "ok", 1: "ok"}
    assert roles == {0: 1, 1: 1}
    # The id on every chunk is the request the client made, not the per-choice id the fan-out used.
    assert {chunk.get("id") for chunk in chunks} == {chunks[0]["id"]}


def test_cancelling_unknown_request_returns_404():
    server, base = _server()
    try:
        try:
            req = request.Request(base + "/v1/requests/does-not-exist", method="DELETE")
            request.urlopen(req, timeout=10)
            raise AssertionError("expected an HTTP error")
        except error.HTTPError as exc:
            assert exc.code == 404
            assert json.loads(exc.read().decode())["cancelled"] is False
    finally:
        server.shutdown()
        server.server_close()


def test_metrics_exposition_is_a_prometheus_histogram():
    """Every declared family exposes `_bucket` series, not just `_sum`/`_count`.

    A `_count` and a `_sum` alone are not a histogram -- a scraper cannot take a
    quantile from them -- so the shape is asserted before any sample exists, the
    way the families are exported from process start.
    """
    text = Metrics().render()
    for family, (bounds, help_text) in HISTOGRAMS.items():
        assert f"# HELP relicllm_{family} {help_text}\n" in text
        assert f"# TYPE relicllm_{family} histogram\n" in text
        buckets = _buckets(text, family)
        # One series per finite bound plus the trailing +Inf slot.
        assert len(buckets) == len(bounds) + 1, family
        assert buckets[-1][0] == "+Inf"
        finite = [float(bound) for bound, _ in buckets[:-1]]
        assert finite == sorted(finite) == list(bounds), family
        counts = [count for _, count in buckets]
        assert all(a <= b for a, b in zip(counts, counts[1:])), family
        assert counts[-1] == _metric_value(text, f"{family}_count") == 0.0
        assert _metric_value(text, f"{family}_sum") == 0.0


def test_a_byte_gauge_is_exported_as_the_number_it_is():
    """A 4 GiB budget is nine digits, and the default six significant digits round it.

    The exposition is parsed by a float reader either way, so this is not a syntax question: it is
    that `4294967296` came out `4.29497e+09`, and a reader comparing occupancy against the budget
    would be comparing a rounded number with a rounded number.
    """
    metrics = Metrics()
    metrics.set("prefix_cache_budget_bytes", 4 << 30)
    metrics.set_counter("prefix_cache_reused_tokens_total", 5354)
    text = metrics.render()
    assert _metric_value(text, "prefix_cache_budget_bytes") == 4294967296.0
    assert "relicllm_prefix_cache_budget_bytes 4294967296" in text
    # An integral value still prints without a decimal point, as it did before.
    assert "relicllm_prefix_cache_reused_tokens_total 5354" in text


def test_metrics_counters_and_gauges_carry_their_prometheus_type():
    metrics = Metrics()
    metrics.inc("requests_total")
    metrics.set("build_info", 1)
    text = metrics.render()
    assert "# TYPE relicllm_requests_total counter\n" in text
    assert "# TYPE relicllm_build_info gauge\n" in text


def test_observed_samples_land_in_inclusive_cumulative_buckets():
    metrics = Metrics()
    for value in (0.05, 0.4, 3.0, 9000.0):
        metrics.observe("inter_token_latency_seconds", value)
    text = metrics.render()
    buckets = dict(_buckets(text, "inter_token_latency_seconds"))

    # A sample exactly on a bound belongs to that bound's bucket (`le` is
    # inclusive), and each series counts everything at or below it.
    assert buckets["0.05"] == 1
    assert buckets["0.1"] == 1
    assert buckets["0.5"] == 2
    assert buckets["5.0"] == 3
    # The 9000 s sample is above every finite bound, so only +Inf sees it.
    assert buckets["80.0"] == 3
    assert buckets["+Inf"] == 4
    assert _metric_value(text, "inter_token_latency_seconds_count") == 4.0
    assert _metric_value(text, "inter_token_latency_seconds_sum") == pytest.approx(9003.45)


def test_undeclared_histogram_is_rejected():
    """A histogram cannot be created on first use the way a counter can."""
    with pytest.raises(KeyError, match="undeclared histogram"):
        Metrics().observe("decoded_tokens_per_second", 1.0)


def test_streaming_records_ttft_itl_and_tpot():
    server, base = _server(backend=TokenCountBackend(4))
    try:
        _post_raw(base, "/v1/completions", {"prompt": "hi", "stream": True})
        text = _metrics(base)
        # The role delta the chat path writes first is not a token, so TTFT is
        # latched on the first event that carries one.
        assert _metric_value(text, "ttft_seconds_count") == 1.0
        assert _metric_value(text, "inter_token_latency_seconds_count") == 3.0
        assert _metric_value(text, "request_time_per_output_token_seconds_count") == 1.0
        assert _metric_value(text, "request_duration_seconds_count") == 1.0
        # The per-request mean times the number of intervals is the pooled
        # interval sum: the two families are derived from the same gaps.
        itl = _metric_value(text, "inter_token_latency_seconds_sum")
        tpot = _metric_value(text, "request_time_per_output_token_seconds_sum")
        assert tpot * 3 == pytest.approx(itl, rel=1e-6)
    finally:
        server.shutdown()
        server.server_close()


def test_single_token_stream_has_no_interval_to_average():
    server, base = _server(backend=TokenCountBackend(1))
    try:
        _post_raw(base, "/v1/completions", {"prompt": "hi", "stream": True})
        text = _metrics(base)
        assert _metric_value(text, "ttft_seconds_count") == 1.0
        assert _metric_value(text, "inter_token_latency_seconds_count") == 0.0
        # vLLM excludes `output_len <= 1` for the same reason: there is no
        # interval, and a zero would read as an instantaneous one.
        assert _metric_value(text, "request_time_per_output_token_seconds_count") == 0.0
    finally:
        server.shutdown()
        server.server_close()


def test_non_streaming_records_no_per_token_latency():
    server, base = _server()
    try:
        _post(base, "/v1/completions", {"prompt": "hi"})
        text = _metrics(base)
        assert _metric_value(text, "request_duration_seconds_count") == 1.0
        # The non-streaming path has no per-token boundary to observe; it
        # reports the end-to-end latency and invents nothing else.
        assert _metric_value(text, "ttft_seconds_count") == 0.0
        assert _metric_value(text, "inter_token_latency_seconds_count") == 0.0
        assert _metric_value(text, "request_time_per_output_token_seconds_count") == 0.0
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------- engine metrics


class MetricsBackend(ContractBackend):
    """An engine that holds numbers *between* requests and reports their absolute values.

    A prompt cache's occupancy and running hit count are the case: no request owns a share of them,
    so they cannot ride on a ``GenerationResult`` the way ``usage`` does.
    """

    def __init__(self, values=None, boom: bool = False):
        super().__init__()
        self.values = dict(values or {})
        self._boom = boom

    def metrics(self):
        if self._boom:
            raise RuntimeError("the engine cannot report")
        return dict(self.values)


def test_the_engines_own_values_reach_the_exposition():
    backend = MetricsBackend({
        "prefix_cache_reused_tokens_total": 64,
        "prefix_cache_entries": 2,
        "prefix_cache_bytes": 4096,
    })
    server, base = _server(backend=backend)
    try:
        text = _metrics(base)
        assert _metric_value(text, "prefix_cache_reused_tokens_total") == 64.0
        assert _metric_value(text, "prefix_cache_entries") == 2.0
        assert _metric_value(text, "prefix_cache_bytes") == 4096.0
        # The type follows the name: `_total` is Prometheus's suffix for a counter, and the engine
        # spells its counters that way so that nothing else has to be declared here.
        assert "# TYPE relicllm_prefix_cache_reused_tokens_total counter\n" in text
        assert "# TYPE relicllm_prefix_cache_entries gauge\n" in text
    finally:
        server.shutdown()
        server.server_close()


def test_a_backend_owned_counter_is_set_and_not_added():
    """The engine already keeps the running total; adding it again would square it per scrape."""
    backend = MetricsBackend({"requests_answered_total": 7})
    server, base = _server(backend=backend)
    try:
        assert _metric_value(_metrics(base), "requests_answered_total") == 7.0
        assert _metric_value(_metrics(base), "requests_answered_total") == 7.0

        # ... and a value that moves is read again on the next scrape, which is the whole reason
        # this is a pull at scrape time rather than a push from the request path.
        backend.values["requests_answered_total"] = 9
        assert _metric_value(_metrics(base), "requests_answered_total") == 9.0
    finally:
        server.shutdown()
        server.server_close()


def test_an_engine_that_cannot_report_leaves_the_scrape_standing():
    """A missing series is how a scraper reads "no data"; a 500 on /metrics is how it reads "down"."""
    server, base = _server(backend=MetricsBackend(boom=True))
    try:
        # Counted by the server rather than the engine, so the assertion is about the scrape standing
        # and not about which families exist yet -- a counter is created on first use.
        _post(base, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
        assert _metric_value(_metrics(base), "requests_total") == 1.0
    finally:
        server.shutdown()
        server.server_close()


def test_a_backend_with_nothing_to_add_contributes_no_series():
    """``BackendBase.metrics`` is empty, and an empty mapping adds nothing to the exposition."""
    server, base = _server()
    try:
        assert "relicllm_prefix_cache_entries" not in _metrics(base)
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------- reused prompt tokens


def test_a_reused_prompt_reports_its_cached_tokens():
    class CachingBackend(ContractBackend):
        def generate(self, requests):
            return [GenerationResult(
                request_id=req.request_id,
                token_ids=[11],
                text="ok",
                usage=Usage(6, 1, cached_tokens=5),
            ) for req in requests]

    server, base = _server(backend=CachingBackend())
    try:
        chat = _post(base, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
        # A subset of `prompt_tokens`, in OpenAI's own spelling and not a discount on it.
        assert chat["usage"]["prompt_tokens"] == 6
        assert chat["usage"]["prompt_tokens_details"] == {"cached_tokens": 5}
    finally:
        server.shutdown()
        server.server_close()


def test_a_cold_response_carries_no_prompt_token_details():
    """Emitted only when nonzero, so a backend that reuses nothing -- or does not report it -- keeps
    the response body byte-identical to the one this server returned before the field existed."""
    server, base = _server()
    try:
        chat = _post(base, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
        assert "prompt_tokens_details" not in chat["usage"]
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------- decode tails


def test_a_half_character_at_the_end_of_a_decode_is_held_back():
    """A byte-level decode renders a character a token ended inside as U+FFFD until the next token
    finishes it. What a stream must not send is the replacement character, so the tail waits."""
    assert settled_text("你好！�") == "你好！"
    assert settled_text("你好！😊") == "你好！😊"
    assert settled_text("�") == ""
    assert settled_text("你好！��") == "你好！"


def test_a_replacement_character_inside_a_decode_is_left_where_it_is():
    """Only the tail can be a character still arriving. One anywhere else is a byte sequence that
    really was invalid, and the unstreamed decode has it in the same place -- dropping it would
    make the stream disagree with the answer it is a stream of."""
    assert settled_text("你�好") == "你�好"
    assert settled_text("a�b�") == "a�b"


def test_a_decode_with_nothing_to_settle_is_returned_unchanged():
    assert settled_text("") == ""
    assert settled_text("answer") == "answer"
    assert settled_text("line\n") == "line\n"


def test_a_labeled_gauge_carries_one_type_line_for_the_whole_family():
    """A family the native host exports with labels -- `pocket_kv_blocks{state="free"}`, and so on
    -- has to arrive here as the same series with the same selector, because the comparison being
    made is between the two servers' numbers and a name that only nearly matches is not compared.

    The `# TYPE` line belongs to the family, not to a series: writing one per selector is what a
    naive flat name -> value map produces, and it is why the labeled gauges are stored apart.
    """
    metrics = Metrics()
    metrics.set('kv_blocks{state="total"}', 64)
    metrics.set('kv_blocks{state="free"}', 41)
    metrics.set("requests_running", 2)
    text = metrics.render()

    assert text.count("# TYPE relicllm_kv_blocks gauge\n") == 1
    assert 'relicllm_kv_blocks{state="free"} 41\n' in text
    assert 'relicllm_kv_blocks{state="total"} 64\n' in text
    # The unlabeled gauge is untouched by the labeled path.
    assert _metric_value(text, "requests_running") == 2.0


def test_the_exporter_prefixes_the_family_not_the_selector():
    """`set` takes a name that already renders, so the exporter cannot misassemble a label. What it
    still owns is the family prefix, and that is the one substitution the two hosts differ by."""
    metrics = Metrics()
    metrics.set('kv_blocks{state="free"}', 7)
    line = next(
        item for item in metrics.render().splitlines()
        if item.startswith("relicllm_kv_blocks{")
    )

    assert line.split(" ")[0] == 'relicllm_kv_blocks{state="free"}'
    # The native host's spelling of the same series, for the substitution to be visible.
    assert line == 'relicllm_kv_blocks{state="free"} 7'


# --------------------------------------------------------------- the shared runtime adapter


class _StubRuntimeAdapter(RuntimeAdapter):
    """The shared half of a torch-runtime adapter, with a runtime's name and nothing else."""

    _RUNTIME_LABEL = "Stub"

    def __init__(self, *, max_seq_len: int = 8) -> None:
        super().__init__()
        self._max_seq_len = max_seq_len
        self._tokenizer = None


def test_the_shared_adapter_copies_the_prompt_ids_it_was_handed():
    """The ids a result reports are this adapter's, not the caller's list.

    ``GenerationRequest`` coerces ``prompt_tokens`` to ints itself, so the only decision left here
    is the copy -- and it has to be a copy, because these ids travel on into
    ``GenerationResult.token_ids`` and a caller that reused its own list afterwards would be
    editing a finished result.
    """
    adapter = _StubRuntimeAdapter()
    prompt = [3, 4, 5]
    request = GenerationRequest(prompt_tokens=prompt, request_id="r")

    ids = adapter._tokenize(request)

    assert ids == [3, 4, 5]
    assert ids is not prompt
    ids.append(6)
    assert request.prompt_tokens == [3, 4, 5]


def test_the_shared_adapter_refuses_a_prompt_that_leaves_no_room():
    """A prompt filling the context is an error about the context, not an empty generation.

    The refusal is the scheduler's now, reached the way the adapter reaches it: derive the budget,
    hand both to `submit`, and let admission be the one that says no. The prompt alone fills the
    context, so the derived budget is floored at one and the request arrives at admission as one
    that does not fit rather than as a budget of zero.
    """
    adapter = _StubRuntimeAdapter(max_seq_len=4)
    request = GenerationRequest(prompt_tokens=[1, 2, 3, 4], request_id="r")
    prompt = [1, 2, 3, 4]

    with pytest.raises(ConfigurationError, match="raise --max-model-len and restart"):
        adapter._scheduler.submit(prompt, adapter._budget(prompt, request))

    assert adapter._scheduler.pending_count() == 0, "a refused request never entered the queue"


def test_the_shared_adapter_refuses_a_cap_the_context_cannot_hold():
    """The second half of `token_budget`'s contract, and the half that was missing on two adapters.

    `SamplingParams.token_budget` hands an explicit `max_tokens` back **unchanged**, on the written
    condition that "the caller's length check keeps the last word on it" (`api/types.py:339`). That
    check is `Scheduler.submit`'s -- it is asked once, before the request queues, rather than
    re-derived and re-compared at each call site -- and this drives it through the composition the
    adapter performs: the sampler's budget first, admission second.
    """
    adapter = _StubRuntimeAdapter(max_seq_len=8)
    prompt = [1, 2, 3]

    def submit(body: GenerationRequest):
        return adapter._scheduler.submit(prompt, adapter._budget(prompt, body))

    # Explicit and over the context: both numbers are named, so the caller can see which to change.
    over = GenerationRequest(prompt_tokens=prompt, sampling_params=SamplingParams(max_tokens=9), request_id="r")
    with pytest.raises(ConfigurationError, match=r"needs 12 positions \(3 prompt tokens and 9 new\)"):
        submit(over)

    # Explicit and exactly filling it: the boundary is `<=`, so this is answered.
    exact = GenerationRequest(prompt_tokens=prompt, sampling_params=SamplingParams(max_tokens=5), request_id="r")
    assert adapter._budget(prompt, exact) == 5
    assert submit(exact).max_new_tokens == 5

    # Explicit and smaller than the room, which is the caller's to choose and not the check's to raise.
    small = GenerationRequest(prompt_tokens=prompt, sampling_params=SamplingParams(max_tokens=2), request_id="r")
    assert submit(small).max_new_tokens == 2

    # Absent and derived: everything the prompt leaves.
    derived = GenerationRequest(prompt_tokens=prompt, request_id="r")
    assert adapter._budget(prompt, derived) == 5


def test_the_budget_a_shared_adapter_derives_is_now_only_a_number():
    """The lift in one assertion: `_budget` derives and does not refuse.

    It used to raise, so that a request over the context was refused wherever the budget was asked
    for. The refusal is `Scheduler.submit`'s now, and what has to stay true of this method is the
    part a lift can silently break -- that it returns the number the sampler named or everything the
    prompt leaves, and never a zero that would read as an empty generation.
    """
    adapter = _StubRuntimeAdapter(max_seq_len=8)
    prompt = [1, 2, 3]

    # An explicit cap is the sampler's, returned unchanged -- even one admission will refuse.
    named = GenerationRequest(prompt_tokens=prompt, sampling_params=SamplingParams(max_tokens=9), request_id="r")
    assert adapter._budget(prompt, named) == 9

    # Absent: everything the prompt leaves. The boundary is not this method's to decide.
    derived = GenerationRequest(prompt_tokens=prompt, request_id="r")
    assert adapter._budget(prompt, derived) == 5

    # A request that fills the context floors at one rather than returning zero.
    full = GenerationRequest(prompt_tokens=[1, 2, 3, 4, 5, 6, 7, 8], request_id="r")
    assert adapter._budget([1, 2, 3, 4, 5, 6, 7, 8], full) == 1


def test_the_shared_adapter_answers_a_missing_tokenizer_with_its_runtime_name():
    """The one thing the shared body needs a runtime to supply, and it is the label."""
    adapter = _StubRuntimeAdapter()
    request = GenerationRequest(prompt="hello", request_id="r")

    with pytest.raises(RuntimeError, match="the Stub tokenizer is not loaded"):
        adapter._tokenize(request)


class _KeywordlessTokenizer:
    """A decode with no ``skip_special_tokens`` keyword, and a log of what it was asked."""

    def __init__(self, text: str = "hi") -> None:
        self.text = text
        self.calls: list[tuple] = []

    def decode(self, ids, **kwargs):
        self.calls.append((tuple(ids), tuple(sorted(kwargs))))
        if kwargs:
            raise TypeError("decode() got an unexpected keyword argument 'skip_special_tokens'")
        return self.text


class _RecordingTokenizer:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def decode(self, ids, skip_special_tokens=True):
        self.calls.append((tuple(ids), skip_special_tokens))
        return "|".join(str(token) for token in ids)


def test_a_decode_asks_a_tokenizer_with_no_keyword_again_without_it():
    """A duck-typed tokenizer is asked twice rather than answered with nothing.

    The repository hands a real HF tokenizer here in production and a three-line stand-in in tests,
    and the stand-in is the case that has no keyword. Returning "" instead of asking again would
    turn a stand-in that decodes perfectly well into an answer with no text in it.
    """
    adapter = _StubRuntimeAdapter()
    tokenizer = _KeywordlessTokenizer("hi")
    adapter._tokenizer = tokenizer

    assert adapter._decode([7, 8]) == "hi"
    assert tokenizer.calls == [((7, 8), ("skip_special_tokens",)), ((7, 8), ())]


def test_a_decode_of_no_tokens_reads_no_tokenizer():
    """Nothing to decode is answered here, rather than by whatever the tokenizer makes of an empty
    list -- which for a byte-level one is a byte stream with nothing in it, and for a stand-in may
    be a lookup that misses."""
    adapter = _StubRuntimeAdapter()
    tokenizer = _RecordingTokenizer()
    adapter._tokenizer = tokenizer

    assert adapter._decode([]) == ""
    assert adapter._decode([], skip_special_tokens=False) == ""
    assert tokenizer.calls == []


def test_an_unreadable_answer_is_empty_rather_than_an_exception():
    """The ids decoded, even when the text did not: raising here would lose them."""

    class Broken:
        def decode(self, ids, skip_special_tokens=True):
            raise RuntimeError("this tokenizer cannot read those ids")

    adapter = _StubRuntimeAdapter()
    adapter._tokenizer = Broken()

    assert adapter._decode([7]) == ""


def test_the_shared_default_is_to_skip_special_tokens():
    """The answer a run's control tokens are dropped from, unless the adapter says otherwise."""
    adapter = _StubRuntimeAdapter()
    tokenizer = _RecordingTokenizer()
    adapter._tokenizer = tokenizer

    assert adapter._skip_special_tokens() is True
    adapter._decode([7])
    assert tokenizer.calls == [((7,), True)]


def test_a_serial_result_without_a_stop_string_keeps_the_whole_answer():
    """The cut is the field's, not the serial route's: a request that asked for no stop gets none.

    The streamed path matches stops in ``TokenStreamer`` and the serial path had nowhere to match
    them, so the same request answered differently depending on ``stream``: the unstreamed ``text``
    carried a marker that the streamed one had cut. This is the half that says the new cut is the
    field's doing -- without a stop string the answer arrives whole, with its own finish reason.
    """
    adapter = _StubRuntimeAdapter()
    adapter._tokenizer = _RecordingTokenizer()
    generation = SimpleNamespace(
        tokens=[1, 2, 3], stopped="length", prefill_seconds=0.0,
        decode_seconds=0.0, ttft_seconds=0.0, step_seconds=0.0, cached_tokens=0,
    )

    result = adapter._serial_result(
        GenerationRequest(prompt_tokens=[9], request_id="r1"), [9], generation
    )
    # The recording tokenizer spells ids as themselves, space separated via "|".
    assert result.text == "1|2|3"
    assert result.finish_reason == "length"


class _StopTokenizer:
    """Ids to fixed text, so a stop string has something to be found in."""

    def decode(self, ids, skip_special_tokens=True):
        return "".join({1: "alpha", 2: "BETA", 3: "gamma"}.get(int(t), "") for t in ids)


def test_a_serial_stop_string_that_really_matches_truncates_and_stops():
    """The other half of the shared builder: the answer is the text before the marker.

    The marker is the client's, not the answer's -- the same reading ``TokenStreamer`` applies on
    the streamed route -- so both routes now name the same ``text`` and the same ``finish_reason``.
    """
    adapter = _StubRuntimeAdapter()
    adapter._tokenizer = _StopTokenizer()
    generation = SimpleNamespace(
        tokens=[1, 2, 3], stopped="length", prefill_seconds=0.0,
        decode_seconds=0.0, ttft_seconds=0.0, step_seconds=0.0, cached_tokens=0,
    )
    request = GenerationRequest(
        prompt_tokens=[9], request_id="r1", sampling_params=SamplingParams(stop=["BETA"])
    )

    result = adapter._serial_result(request, [9], generation)

    assert result.text == "alpha"
    assert result.finish_reason == "stop"


def test_every_stop_word_this_tree_emits_maps_to_the_same_finish_reason():
    """One table, covering every word this tree produces.

    The words come from two places and they do not overlap: a runtime's own loop reports ``eos`` /
    ``length`` / ``cancel`` (``relicllm/models/mimo_v2/generate.py:160``) or ``eos`` / ``length`` /
    ``max_seq_len`` (``relicllm/models/deepseek_v4_1/generate.py:273``), while the streamer path spells
    a stop ``stop`` and a cancellation ``cancelled``. A map written for one family is silently
    wrong for the other's spelling -- which is what this pins: whichever route produced the word,
    the answer is the same.

    Both halves are asserted. The mapping alone is not enough: dropping ``eos`` from the table would
    leave this passing, because the default it would then land on is also ``stop``. The key set is
    what says the word is *known* rather than merely landing somewhere harmless.
    """
    adapter = _StubRuntimeAdapter()

    expected = {
        "eos": "stop",
        "stop": "stop",
        "length": "length",
        "max_seq_len": "length",
        "cancel": "cancelled",
        "cancelled": "cancelled",
    }
    assert set(_STOPPED_FINISH_REASONS) == set(expected)
    for word, reason in expected.items():
        assert adapter._finish_reason(word) == reason, word


def test_a_word_that_is_not_a_stop_reports_the_safe_default():
    """``error`` is deliberately not in the table, and anything unknown lands on ``stop``.

    The scheduler keeps a terminal failure in its own field rather than in ``finish_reason``
    (``batch_scheduler.hpp:111``), and the scheduler host raises on it before a result is built, so
    neither reaches this method in practice. Leaving it out is what keeps that true: a table entry
    would be a place for it to be quietly absorbed.
    """
    adapter = _StubRuntimeAdapter()

    assert "error" not in _STOPPED_FINISH_REASONS
    assert adapter._finish_reason("error") == "stop"
    assert adapter._finish_reason("") == "stop"
    assert adapter._finish_reason(None) == "stop"


class _ServedStubAdapter(_StubRuntimeAdapter):
    """The shared adapter with a real runtime's name, so it has a row in the field table.

    `_StubRuntimeAdapter` has no `name` on purpose -- it is the shared body under test, not a
    runtime -- so anything that reads the declaration needs a subclass that names one. The name is
    the whole difference: `audit_request` is the family's and reads it. `mimo` is the narrow row:
    it serves the fan-out and client stops and nothing else.
    """

    name = "mimo"

    @property
    def capabilities(self):
        return BackendCapabilities(name=self.name, supports_streaming=True)

    def generate(self, requests):
        return []

    def stream(self, request):
        yield from ()


class _TorchStubAdapter(_ServedStubAdapter):
    name = "torch"


def test_the_shared_adapter_audits_against_its_own_runtimes_row():
    """The declaration is per runtime, and the adapter is the thing that knows which one it is.

    Same base body, same request, two answers -- because the row differs. This is what makes the
    audit a property of the runtime rather than of where the request entered, which is the whole
    point of hanging it off `capabilities.served_fields` instead of off a per-adapter override.
    """
    mimo = _ServedStubAdapter()
    torch = _TorchStubAdapter()

    refused = mimo.audit_request({"logprobs": True})
    assert refused is not None and refused.field == "logprobs"

    assert mimo.audit_request({"response_format": {"type": "json_object"}}).field == "response_format"
    assert torch.audit_request({"response_format": {"type": "json_object"}}) is None

    # Both serve `choices` and `stop`, which is what every row has in common.
    for adapter in (mimo, torch):
        assert adapter.audit_request({"n": 2, "stop": ["x"]}) is None
        assert adapter.audit_request({"logit_bias": {"5": 1.0}}).field == "logit_bias"

    # A value that asks for nothing is served by everyone, which is the default an OpenAI client
    # sends; refusing it would refuse the common request.
    assert mimo.audit_request({"response_format": {"type": "text"}}) is None


def test_a_server_over_a_runtime_adapter_refuses_an_undeclared_field_by_name():
    """End to end, and the shape the acceptance criterion is written in: 400, `param` names it.

    The refusal has to be the OpenAI error object rather than a bare string, because an OpenAI client
    reads `param` to know which field to drop. The request never reaches `generate` -- the audit runs
    before dispatch -- which is why a stub that generates nothing is enough to pin it.
    """
    server, base = _server(backend=_ServedStubAdapter())
    try:
        with pytest.raises(error.HTTPError) as raised:
            _post(base, "/v1/chat/completions", {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "logprobs": True,
            })
        assert raised.value.code == 400
        body = json.loads(raised.value.read().decode())["error"]
        assert body["param"] == "logprobs"
        assert "logprobs" in body["message"]
    finally:
        server.shutdown()
        server.server_close()


class _DeclaredLLM(LLM):
    """An `LLM` whose backend is one of the stubs above, so the library path can be driven.

    The facade's constructor builds a real backend from a checkpoint; here the adapter is injected the
    way `tests/test_public_api.py` injects its fake, which is what lets the audit be tested without a
    model. Everything except the backend is the production path.
    """

    def __init__(self, backend) -> None:
        self.args = EngineArgs(model="fake", backend="auto")
        self._backend = backend
        self._closed = False


def test_the_library_path_audits_the_same_as_the_http_route():
    """`LLM.chat(..., response_format=...)` on a runtime with no encoder for it used to succeed.

    That silent success -- the field dropped, a plain completion returned -- is exactly what the
    field contract exists to prevent, and the HTTP front end had been the only door with the audit.
    The same call now raises, naming the field, on the narrow row and is served on the one that
    declares it. The distinction from the base's `None`: a backend that never declared anything
    still accepts, which `FakeBackend` covers in `tests/test_public_api.py`.
    """
    messages = [{"role": "user", "content": "hi"}]
    schema = {"type": "json_object"}

    with pytest.raises(UnsupportedFeatureError, match="response_format"):
        _DeclaredLLM(_ServedStubAdapter()).chat(messages, response_format=schema)

    # The runtime that declares it builds the request instead of raising; what the carrier renders
    # onto is `protocol/chat.py`'s job and is pinned there.
    assert _DeclaredLLM(_TorchStubAdapter()).chat(messages, response_format=schema) == []

    # A sampling field the narrow row does not serve is refused the same way, off the params.
    with pytest.raises(UnsupportedFeatureError, match="logprobs"):
        _DeclaredLLM(_ServedStubAdapter()).generate(["hi"], SamplingParams(logprobs=True))

    # And a field both serve is not refused.
    assert _DeclaredLLM(_ServedStubAdapter()).generate(["hi"], SamplingParams(stop=["x"])) == []


def test_no_adapter_carries_a_second_door_into_the_scheduler():
    """The scheduler route belongs to #130's scheduler, and there is none for it to be called by.

    `_start_runtime` had a definition on `v41`, `mimo` and `xing4` and a caller nowhere: not in the
    package, not in `tests/`. It exists to serve a row the batch scheduler admitted, and the only
    scheduler in this tree is inside `models/deepseek_v4/` -- it reaches no adapter. A method with
    no caller is the alternative entry point the request lifecycle is supposed to have exactly one
    of, so it was removed; this keeps a fourth one from being written before the scheduler that
    would call it exists.

    The scan parses every module under either package rather than checking a list of files, because
    the last adapter to be added is the one a hand-kept list would miss. It looks for a definition
    and not for the name: `xing4_backend.py`'s `_loop` docstring says which method it was and why it
    went, and prose about a removal is not the removal coming back.
    """
    root = Path(__file__).resolve().parent.parent
    offenders: list[str] = []
    for package in ("relicllm", "tests", "scripts"):
        for path in sorted((root / package).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            if any(
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == "_start_runtime"
                for node in ast.walk(tree)
            ):
                offenders.append(str(path.relative_to(root)))

    assert offenders == [], (
        "the batch scheduler is not here yet (see #130) -- a per-adapter _start_runtime is an "
        f"entry point nothing calls: {offenders}"
    )


def test_the_sharded_worker_protocol_has_one_definition():
    """The rank-mirrored serving steps live in `sharded.py`, and nowhere else.

    MiMo and Qwen4-Exp each wrote out the same six methods byte for byte -- announce after the
    load's barrier, broadcast one payload a request, agree a stop flag per step, serve the payload
    alone, barrier before teardown, broadcast the shutdown -- and a change to any invariant was a
    change in two places that had to agree. `ShardedWorkerMixin` is the one place now.

    The scan covers the four steps that are now unique to this protocol. `_worker_payload` is the
    one hook the protocol leaves open -- `mimo` overrides it because its loop samples and
    qwen4_exp's does not -- and `_run_worker_request`/`_worker_drained` also name `RankedWorker`'s
    no-op defaults, which `runtime_engine.py` is allowed to keep. `close` is left out: every runtime
    has one and they differ for reasons that are not this protocol (the base reaps, V4.1 also closes
    a bell, Xing4 drops a store).
    """
    root = Path(__file__).resolve().parent.parent
    backs = root / "relicllm" / "backends"
    protocol = {"_publish_ready", "_step_sync", "_dispatch", "_run_worker_request", "_worker_drained"}
    # `sharded.py` is the definition; `runtime_engine.py` has RankedWorker's no-op defaults.
    allowed = {backs / "sharded.py", backs / "runtime_engine.py"}

    offenders: list[str] = []
    for path in sorted(backs.rglob("*.py")):
        if path in allowed:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in protocol:
                offenders.append(f"{path.relative_to(root)}:{node.lineno} {node.name}")

    assert offenders == [], (
        "the sharded-worker protocol is written once in backends/sharded.py; these adapters carry "
        f"a second copy of it: {offenders}"
    )


def test_the_tokenizer_and_eos_resolution_have_one_definition():
    """The checkpoint's tokenizer read and its end-of-turn union live on the base, and nowhere else.

    `_open_tokenizer` was written out three times -- the same `AutoTokenizer.from_pretrained(path,
    trust_remote_code=True)`, the same two-name path, the same two refusals -- and `_eos_tokens` three
    times, where the only difference in 23 lines was *which object carries the config's
    `eos_token_id`* (MiMo's checkpoint layer, Xing4's model params, Qwen4-Exp's text config). Both are
    `RuntimeAdapter`'s now, with that one fact as `_checkpoint_eos_token_id` and the one path fact as
    `_tokenizer_directory` -- the two hooks the scan expects each adapter to answer.

    The scan covers the shared read and the *hooks*. `_eos_tokens` on `v41` is the one exception,
    listed as one: it is not the same method -- a single `tokenizer.eos_token_id` read feeding a
    scheduler's `eos_token_id=` kwarg, with no config union and no refusal, so folding it into this
    union would change what its loop stops on. `base.py` carries every name; a hook defined anywhere
    the load does not reach is a copy nothing calls.
    """
    root = Path(__file__).resolve().parent.parent
    backs = root / "relicllm" / "backends"
    definitions = {
        "_open_tokenizer": {"base.py"},
        "_eos_tokens": {"base.py", "v41_backend.py"},
        "_tokenizer_directory": {"base.py", "xing4_backend.py"},
        "_checkpoint_eos_token_id": {"base.py", "mimo_backend.py", "xing4_backend.py", "qwen4_exp_backend.py"},
        # `_say` is here for the same reason: three sharded runtimes wrote the rank-0 progress line
        # out to the character, differing only in the label, and none of the three has a reason to
        # carry a copy. `v41` is the named exception -- it gates the line on a `--progress` option
        # and prefixes the rank number, which is a different program and not this one misplaced.
        "_say": {"base.py", "v41_backend.py"},
        "_injected_callback": {"torch_backend.py"},
    }

    offenders: list[str] = []
    for path in sorted(backs.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name in definitions and path.name not in definitions[node.name]:
                offenders.append(f"{path.relative_to(root)}:{node.lineno} {node.name}")

    assert offenders == [], (
        "the tokenizer read, the eos union and the rank-0 progress line are written once on "
        f"`RuntimeAdapter`, over the hooks each adapter answers; these carry a second copy: {offenders}"
    )


class _PathStub(RuntimeAdapter):
    """A standalone adapter whose tokenizer path and directory are supplied, nothing else."""

    _RUNTIME_LABEL = "Stub"

    def __init__(self, path=None, directory=None) -> None:
        self._tokenizer_path = path
        self._checkpoint_dir = directory
        self._tokenizer = None


def test_the_tokenizer_directory_prefers_the_flag_and_falls_back_to_the_checkpoint():
    """The one path decision every adapter made, and the base that answers it once."""
    assert _PathStub(path="flag", directory="ckpt")._tokenizer_directory() == "flag"
    assert _PathStub(path="", directory="ckpt")._tokenizer_directory() == "ckpt"
    assert _PathStub(path=None, directory="ckpt")._tokenizer_directory() == "ckpt"


def test_the_eos_union_takes_the_checkpoint_and_the_tokenizers_ids():
    """The union, and the refusal when the checkpoint names nothing that can end an answer."""
    tokenizer = SimpleNamespace(eos_token_id=2, eos_token_ids=None)
    stub = _PathStub()
    stub._tokenizer = tokenizer
    stub._checkpoint_eos_token_id = lambda: (7, 8)

    assert stub._eos_tokens() == {2, 7, 8}

    # A single int on the checkpoint side is one id, not a tuple read as iterable ids.
    stub._checkpoint_eos_token_id = lambda: 5
    assert stub._eos_tokens() == {2, 5}

    # A duck-typed tokenizer with only `eos_token_ids` still contributes.
    stub._tokenizer = SimpleNamespace(eos_token_ids=[3, 4])
    stub._checkpoint_eos_token_id = lambda: None
    assert stub._eos_tokens() == {3, 4}

    # No source at all is a refusal naming the outcome, not an empty set.
    stub._tokenizer = SimpleNamespace()
    with pytest.raises(ConfigurationError, match="names no end-of-turn token"):
        stub._eos_tokens()


def test_the_progress_line_is_rank_zero_only_and_wears_the_runtime_label(capsys):
    """The rank-0 progress line, shared: the label from `_RUNTIME_LABEL`, quiet on the other ranks.

    What the three copies agreed on, and the one way they differed -- which label -- is now the one
    input. A mirror of the same line from every rank is noise, so a rank that is not 0 prints
    nothing; a single-rank world has no other ranks to drop and prints.
    """
    stub = _PathStub()
    stub._RUNTIME_LABEL = "MiMo"

    stub._say("reading the checkpoint")
    assert capsys.readouterr().out == "[MiMo] reading the checkpoint\n"

    # Rank 1 of a sharded world says nothing; rank 0 of it still does.
    stub._world, stub._rank = 4, 1
    stub._say("reading the checkpoint")
    assert capsys.readouterr().out == ""

    stub._rank = 0
    stub._say("reading the checkpoint")
    assert capsys.readouterr().out == "[MiMo] reading the checkpoint\n"


def test_v41_keeps_its_own_eos_read_because_its_contract_is_different():
    """`v41` reads one id off the tokenizer for its scheduler, and that is not this union.

    Pinned so the shared `_eos_tokens` cannot be quietly widened to cover a method whose contract is
    different: `v41` feeds a scheduler kwarg one id at a time, and a config union there would change
    what its loop stops on rather than what is reported. It has no `_open_tokenizer` either -- its
    load reads its tokenizer inline over a path the constructor resolved.
    """
    from relicllm.backends.v41_backend import V41Backend

    assert V41Backend._eos_tokens is not RuntimeAdapter._eos_tokens
    assert V41Backend._open_tokenizer is RuntimeAdapter._open_tokenizer
