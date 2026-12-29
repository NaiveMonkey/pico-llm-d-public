"""Exercise the real gateway over localhost HTTP with simulated P/D workers."""

import asyncio
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime

import httpx
import pytest
import pytest_asyncio
from prometheus_client.parser import text_string_to_metric_families

from pico_llm_d.gateway.schemas import ChatCompletionChunk, ChatCompletionResponse

pytestmark = pytest.mark.asyncio

CHAT = "/v1/chat/completions"
WORKER_IDS = ("prefill-1", "decode-1")
EVENT_PREFIX = "fake_pd_event "
RENDER_OK = '"POST /v1/chat/completions/render HTTP/1.1" 200'


@pytest_asyncio.fixture
async def client(pd_stack):
    async with httpx.AsyncClient(base_url=pd_stack["gateway"], timeout=10, trust_env=False) as session:
        yield session


def _payload(stack, *, stream=False, content="Hello from the P/D test"):
    return {
        "model": stack["model"],
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 8,
        "stream": stream,
    }


def _events(log):
    return [
        json.loads(line.removeprefix(EVENT_PREFIX))
        for line in log.read_text().splitlines(keepends=True)
        if line.startswith(EVENT_PREFIX) and line.endswith("\n")
    ]


def _one_event(events, role, name):
    matching = [event for event in events if event["event"] == name]
    assert len(matching) == 1, (name, events)
    assert matching[0]["role"] == role
    return matching[0]


class WorkerTrace:
    """Only inspect events written by this test's single request."""

    def __init__(self, stack):
        self._logs = {role: stack[f"{role}_log"] for role in ("prefill", "decode")}
        self._offsets = {role: len(_events(log)) for role, log in self._logs.items()}
        self._renders_before = self._successful_renders()

    def _successful_renders(self):
        return self._logs["prefill"].read_text().count(RENDER_OK)

    def assert_rendered(self):
        assert self._successful_renders() == self._renders_before + 1

    def events(self, role):
        return _events(self._logs[role])[self._offsets[role]:]

    def event(self, role, name):
        return _one_event(self.events(role), role, name)


async def _samples(client, url="/metrics"):
    response = await client.get(url)
    response.raise_for_status()
    return {
        (sample.name, tuple(sorted(sample.labels.items()))): sample.value
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
    }


def _metric(samples, name, **labels):
    return samples.get((name, tuple(sorted(labels.items()))))


def _metric_delta(before, after, name, **labels):
    previous = _metric(before, name, **labels) or 0
    current = _metric(after, name, **labels) or 0

    return current - previous


def _assert_pd_dispatch_metrics(
        before,
        after,
        *,
        prefill_outcome,
        decode_mode=None,
        decode_outcome=None,
        metadata_extracted=0,
        metadata_missing=0,
        first_chunk=0,
):
    # KV metadata events
    for event, expected in (
            ("extracted", metadata_extracted),
            ("missing", metadata_missing),
            ("invalid", 0),
            ("forward_attempted", int(decode_mode is not None)),
    ):
        assert _metric_delta(
            before,
            after,
            "pico_llm_d_pd_kv_metadata_events_total",
            event=event,
        ) == expected

    # Upstream duration
    for role in ("prefill", "decode"):
        for mode in ("buffered", "stream"):
            for outcome in (
                    "success",
                    "http_error",
                    "timeout",
                    "transport_error",
                    "canceled",
                    "internal_error",
            ):
                expected = 0

                if (
                        role == "prefill"
                        and mode == "buffered"
                        and outcome == prefill_outcome
                ):
                    expected = 1

                if (
                        role == "decode"
                        and mode == decode_mode
                        and outcome == decode_outcome
                ):
                    expected = 1

                assert _metric_delta(
                    before,
                    after,
                    "pico_llm_d_upstream_duration_seconds_count",
                    role=role,
                    mode=mode,
                    outcome=outcome,
                ) == expected, (role, mode, outcome)

    # Upstream first chunk latency
    for role in ("prefill", "decode", "colocated"):
        assert _metric_delta(
            before,
            after,
            "pico_llm_d_upstream_first_chunk_latency_seconds_count",
            role=role,
        ) == (first_chunk if role == "decode" else 0)


def _inflight(samples):
    return tuple(
        _metric(samples, "pico_llm_d_inflight_requests", worker_id=worker_id)
        for worker_id in WORKER_IDS
    )


def _outcomes(samples):
    outcomes = {}
    for (metric, series), value in samples.items():
        if metric == "pico_llm_d_request_outcomes_total":
            labels = dict(series)
            outcomes[(labels["status"], labels["reason"])] = value
    return outcomes


def _outcome_delta(before, after):
    baseline = _outcomes(before)
    return {
        labels: value - baseline.get(labels, 0)
        for labels, value in _outcomes(after).items()
        if value != baseline.get(labels, 0)
    }


async def _poll(observe, matches, description):
    deadline = time.monotonic() + 5
    while True:
        observed = await observe()
        if matches(observed):
            return observed
        assert time.monotonic() < deadline, f"{description}; last observation: {observed!r}"
        await asyncio.sleep(0.025)


@asynccontextmanager
async def _observe_reserved_request(client, trace, payload):
    request = client.build_request("POST", CHAT, json=payload)
    pending = asyncio.create_task(client.send(request, stream=payload["stream"]))

    async def observe():
        samples = await _samples(client)

        return (
            _inflight(samples),
            trace.events("prefill"),
            _metric(samples, "pico_llm_d_global_dispatch_slots_in_use"),
        )

    try:
        inflight, events, _ = await _poll(
            observe,
            lambda observation: observation[0] == (1, 1)
                                and any(event["event"] == "arrival" for event in observation[1])
                                and not any(event["event"] == "completion" for event in observation[1])
                                and observation[2] == 1,
            "expected both gateway reservations and one global slot during prefill",
        )
        trace.assert_rendered()
        request_id = _one_event(events, "prefill", "arrival")["request_id"]
        print(f"{request_id}: gateway inflight (prefill, decode)={inflight} during prefill")
        yield pending
    finally:
        if not pending.done():
            pending.cancel()
        (response,) = await asyncio.gather(pending, return_exceptions=True)
        if isinstance(response, httpx.Response):
            await response.aclose()


async def _during_decode(client, trace):
    async def observe():
        events = trace.events("decode")
        samples = await _samples(client)

        return (
            events,
            _inflight(samples),
            time.monotonic_ns(),
            _metric(samples, "pico_llm_d_global_dispatch_slots_in_use"),
        )

    events, inflight, sampled_ns, _ = await _poll(
        observe,
        lambda observation: observation[1] == (0, 1)
                            and any(
            event["event"] == "metadata_validated"
            for event in observation[0]
        )
                            and observation[3] == 1,
        "expected a live decode with one global slot",
    )
    assert not any(event["event"] in ("completion", "canceled") for event in events)

    prefill_arrival = trace.event("prefill", "arrival")
    prefill_done = trace.event("prefill", "completion")
    decode_arrival = trace.event("decode", "arrival")
    decoded = trace.event("decode", "metadata_validated")

    request_id = prefill_arrival["request_id"]
    assert request_id and request_id == prefill_done["request_id"]
    assert request_id == decode_arrival["request_id"] == decoded["request_id"]
    assert prefill_done["status"] == 200
    assert prefill_arrival["monotonic_ns"] <= prefill_done["monotonic_ns"]
    assert prefill_done["monotonic_ns"] <= decode_arrival["monotonic_ns"]
    assert decode_arrival["monotonic_ns"] <= decoded["monotonic_ns"] <= sampled_ns
    assert prefill_done["kv_transfer_params"] == decoded["kv_transfer_params"]
    assert decode_arrival["kv_transfer_params"] == decoded["kv_transfer_params"]

    print(f"{request_id}: gateway inflight (prefill, decode)={inflight} during decode")
    return request_id, sampled_ns


async def _after_request(client, stack, before, request_id):
    samples = await _poll(
        lambda: _samples(client),
        lambda samples: (
                _inflight(samples) == (0, 0)
                and _metric(
            samples,
            "pico_llm_d_global_dispatch_slots_in_use",
        ) == 0
                and bool(_outcome_delta(before, samples))
        ),
        f"{request_id}: expected released reservations and global slot",
    )
    outcomes = _outcome_delta(before, samples)

    assert _metric_delta(
        before,
        samples,
        "pico_llm_d_scheduling_attempts_total",
    ) == 1

    assert _metric_delta(
        before,
        samples,
        "pico_llm_d_scheduling_outcomes_total",
        outcome="success",
        reason="none",
        phase="complete",
    ) == 1

    for role, worker_id in zip(
            ("prefill", "decode"),
            WORKER_IDS,
    ):
        assert _metric_delta(
            before,
            samples,
            "pico_llm_d_scheduler_worker_selections_total",
            worker_id=worker_id,
            role=role,
        ) == 1

    for (status, reason), count in outcomes.items():
        assert _metric_delta(
            before,
            samples,
            "pico_llm_d_dispatch_duration_seconds_count",
            status=status,
        ) == count

        dispatch_duration = _metric_delta(
            before,
            samples,
            "pico_llm_d_dispatch_duration_seconds_sum",
            status=status,
        )

        request_duration = _metric_delta(
            before,
            samples,
            "pico_llm_d_request_duration_seconds_sum",
            status=status,
        )

        assert 0 <= dispatch_duration <= request_duration

    gateway_log = stack["gateway_log"].read_text()
    assert f"prefix_tokenization_failed request_id={request_id} " not in gateway_log
    lifecycle = [
        line for line in gateway_log.splitlines()
        if f"request_finished request_id={request_id} " in line
    ]
    assert len(lifecycle) == 1, lifecycle
    datetime.strptime(lifecycle[0][:23], "%Y-%m-%d %H:%M:%S,%f")
    assert "priority=0" in lifecycle[0]
    handoff = [
        line for line in gateway_log.splitlines()
        if f"pd_metadata_forward_attempted request_id={request_id} " in line
    ]
    assert len(handoff) == _metric_delta(
        before, samples, "pico_llm_d_pd_kv_metadata_events_total", event="forward_attempted",
    )
    print(f"{request_id}: gateway inflight (prefill, decode)={_inflight(samples)}, outcomes={outcomes}")
    return outcomes


def _assert_decode_completed(trace, request_id, sampled_ns):
    terminal = trace.event("decode", "completion")
    assert terminal["request_id"] == request_id
    assert terminal["status"] == 200
    assert sampled_ns < terminal["monotonic_ns"]


def _parse_chunk(line, model):
    assert line.startswith("data: "), line
    chunk = ChatCompletionChunk.model_validate_json(line.removeprefix("data: "))
    assert chunk.model == model
    assert chunk.choices and chunk.choices[0].index == 0
    return chunk


@pytest.mark.parametrize("pd_stack", [16, 32], indirect=True, scope="session")
async def test_successful_non_streaming_request(client, pd_stack):
    trace = WorkerTrace(pd_stack)
    before = await _samples(client)
    async with _observe_reserved_request(client, trace, _payload(pd_stack)) as pending:
        request_id, sampled_ns = await _during_decode(client, trace)
        response = await pending

    assert response.status_code == 200, response.text
    completion = ChatCompletionResponse.model_validate(response.json())
    assert completion.model == pd_stack["model"]
    assert completion.choices[0].message.role == "assistant"
    assert completion.choices[0].message.content
    _assert_decode_completed(trace, request_id, sampled_ns)
    assert await _after_request(client, pd_stack, before, request_id) == {("completed", "none"): 1}

    after = await _samples(client)

    _assert_pd_dispatch_metrics(
        before,
        after,
        prefill_outcome="success",
        decode_mode="buffered",
        decode_outcome="success",
        metadata_extracted=1,
    )


async def test_successful_streaming_request(client, pd_stack):
    trace = WorkerTrace(pd_stack)
    before = await _samples(client)
    async with _observe_reserved_request(client, trace, _payload(pd_stack, stream=True)) as pending:
        response = await pending
        assert response.status_code == 200, await response.aread()
        assert response.headers["content-type"].split(";", 1)[0] == "text/event-stream"
        request_id, sampled_ns = await _during_decode(client, trace)
        lines = [line async for line in response.aiter_lines() if line and not line.startswith(":")]
    assert lines and lines[-1] == "data: [DONE]"
    chunks = [_parse_chunk(line, pd_stack["model"]) for line in lines[:-1]]
    assert chunks and chunks[0].choices[0].delta.role == "assistant"
    assert len({chunk.id for chunk in chunks}) == 1
    assert any(chunk.choices[0].delta.content for chunk in chunks)
    assert chunks[-1].choices[0].finish_reason == "stop"
    _assert_decode_completed(trace, request_id, sampled_ns)
    assert await _after_request(client, pd_stack, before, request_id) == {("completed", "none"): 1}

    after = await _samples(client)

    _assert_pd_dispatch_metrics(
        before,
        after,
        prefill_outcome="success",
        decode_mode="stream",
        decode_outcome="success",
        metadata_extracted=1,
        first_chunk=1,
    )


@pytest.mark.parametrize(
    ("content", "prefill_status", "gateway_status", "reason"),
    [
        pytest.param("__error_503__", 503, 503, "upstream_http_error", id="prefill-503"),
        pytest.param(
            "__missing_kv_transfer_metadata__", 200, 502, "invalid_kv_transfer_metadata",
            id="missing-kv-metadata",
        ),
    ],
)
async def test_prefill_fault_does_not_dispatch_decode(client, pd_stack, content, prefill_status, gateway_status,
                                                      reason):
    trace = WorkerTrace(pd_stack)
    before = await _samples(client)
    async with _observe_reserved_request(client, trace, _payload(pd_stack, content=content)) as pending:
        response = await pending
    prefill_arrival = trace.event("prefill", "arrival")
    prefill_done = trace.event("prefill", "completion")
    assert prefill_done["status"] == prefill_status
    assert not prefill_done.get("kv_transfer_params")
    request_id = prefill_arrival["request_id"]
    assert request_id and request_id == prefill_done["request_id"]

    outcomes = await _after_request(client, pd_stack, before, request_id)
    assert trace.events("decode") == []
    assert response.status_code == gateway_status, (
        f"prefill returned {prefill_status}, gateway returned {response.status_code} "
        f"instead of {gateway_status}: {response.text}"
    )
    assert outcomes == {("failed", reason): 1}
    if gateway_status == 502:
        assert response.json()["error"]["code"] == "invalid_kv_transfer_metadata"

    after = await _samples(client)

    _assert_pd_dispatch_metrics(
        before,
        after,
        prefill_outcome=(
            "http_error" if prefill_status == 503 else "success"
        ),
        metadata_missing=int(gateway_status == 502),
    )


async def test_client_cancellation_during_streamed_decode(client, pd_stack):
    trace = WorkerTrace(pd_stack)
    before = await _samples(client)
    async with _observe_reserved_request(client, trace, _payload(pd_stack, stream=True)) as pending:
        response = await pending
        assert response.status_code == 200, await response.aread()
        lines = response.aiter_lines()
        first_chunk = _parse_chunk(await anext(lines), pd_stack["model"])
        assert first_chunk.choices[0].delta.role == "assistant"
        request_id, sampled_ns = await _during_decode(client, trace)
        # Exiting closes the real client connection without consuming the complete stream.
    await lines.aclose()

    assert await _after_request(client, pd_stack, before, request_id) == {("canceled", "client_canceled"): 1}
    await _poll(
        lambda: _samples(client, f"{pd_stack['decode']}/metrics"),
        lambda samples: _metric(samples, "vllm:num_requests_running") == 0,
        "decode worker running requests did not drop to zero after cancellation",
    )
    terminal = trace.event("decode", "canceled")
    assert terminal["request_id"] == request_id
    assert sampled_ns < terminal["monotonic_ns"]
    assert not any(event["event"] == "completion" for event in trace.events("decode"))

    after = await _samples(client)

    _assert_pd_dispatch_metrics(
        before,
        after,
        prefill_outcome="success",
        decode_mode="stream",
        decode_outcome="canceled",
        metadata_extracted=1,
        first_chunk=1,
    )
