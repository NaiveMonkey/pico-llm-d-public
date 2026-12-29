import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

NVIDIA = Path(__file__).resolve().parents[2] / "cluster/nvidia"


@pytest.mark.parametrize("opt_in", [None, "0", "1", "yes"])
def test_dev_routes_require_explicit_opt_in(tmp_path, opt_in):
    (tmp_path / "start_worker.sh").write_bytes((NVIDIA / "start_worker.sh").read_bytes())
    (tmp_path / "launch_common.sh").write_text(
        f'source "{NVIDIA}/common.sh"\n'
        'SERVED_MODEL_NAME=$MODEL_ID\n'
        'nvidia-smi() { echo GPU-1234; }\n'
        'resolve_revisions() { MODEL_COMMIT=mock; TOKENIZER_COMMIT=mock; }\n'
        'check_port() { return 0; }\n'
        'container_base() { DOCKER_ARGS=(run); }\n'
        'docker() { printf "%s\\n" "$@"; }\n'
        'wait_http() { return 0; }\n'
    )
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path)}
    if opt_in is not None:
        env["PICO_CACHE_RESET"] = opt_in
    result = subprocess.run(
        ["bash", str(tmp_path / "start_worker.sh"), "0", "colocated"],
        check=False, env=env, capture_output=True, text=True,
    )
    if opt_in == "yes":
        assert result.returncode != 0
        assert not result.stdout
    else:
        assert result.returncode == 0, result.stderr
        assert ("VLLM_SERVER_DEV_MODE=1" in result.stdout.splitlines()) == (opt_in == "1")
        assert "--host\n127.0.0.1\n" in result.stdout


@pytest.fixture
def experiment(tmp_path, monkeypatch, capsys):
    log = tmp_path / "gateway.log"
    log.write_text("kv_all_blocks_cleared worker=worker-1 sequence=1\n")
    main = runpy.run_path(str(NVIDIA / "reset_cache.py"))["main"]
    monkeypatch.setattr(sys, "argv", ["reset_cache.py", str(log)])
    monkeypatch.setattr("time.sleep", lambda _: None)
    client = httpx.Client
    calls = []

    def run(handler):
        def record(request):
            calls.append((request.method, request.url.port))
            assert request.url.host == "127.0.0.1"
            return handler(request, log)

        monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(record), **kw))
        code = main()
        return code, json.loads(capsys.readouterr().out)

    return run, calls


def serve(request, log):
    if request.method == "GET":
        assert request.url.path == "/metrics"
        if request.url.port == 9000:
            text = "pico_llm_d_queue_depth 0\npico_llm_d_global_dispatch_slots_in_use 0\n"
        else:
            text = "vllm:num_requests_running 0\nvllm:num_requests_waiting 0\n"
        return httpx.Response(200, text=text)
    assert request.url.path == "/reset_prefix_cache" and not request.url.query
    with log.open("a") as stream:
        stream.write(f"INFO kv_all_blocks_cleared worker=worker-{request.url.port - 8000} sequence=4\n")
    return httpx.Response(200, json={"success": True})


def test_reset_drains_and_retries_busy_worker(experiment):
    run, calls = experiment

    def handler(request, log):
        if len(calls) == 3:
            return httpx.Response(200, text="vllm:num_requests_running 1\nvllm:num_requests_waiting 0\n")
        if request.method == "POST" and calls.count(("POST", 8001)) == 1:
            return httpx.Response(200, json={"success": False})
        return serve(request, log)

    code, result = run(handler)
    assert code == 0 and result["status"] == "verified"
    assert result["idle_samples"] == 3
    assert calls == [("GET", p) for p in (9000, 8000, 8001)] * 4 + [
        ("POST", 8000), ("POST", 8001)
    ] + [("GET", p) for p in (9000, 8000, 8001)] * 3 + [("POST", 8001)]
    assert result["workers"]["worker-1"]["attempts"] == 2
    assert [w["event_sequence"] for w in result["workers"].values()] == [4, 4]


def test_pending_event_ignores_old_lines_and_other_worker(experiment):
    run, calls = experiment

    def handler(request, log):
        if request.method == "POST" and request.url.port == 8001:
            return httpx.Response(200, json={"success": True})
        return serve(request, log)

    code, result = run(handler)
    assert code == 3 and result["status"] == "events_pending"
    assert result["workers"]["worker-1"]["event_sequence"] is None
    assert all(w["success"] for w in result["workers"].values())
    assert calls[-2:] == [("POST", 8000), ("POST", 8001)]


@pytest.mark.parametrize("reply,attempts", [(False, 3), (1, 1), ("true", 1), (None, 1)])
def test_reset_requires_strict_success(experiment, reply, attempts):
    run, calls = experiment

    def handler(request, log):
        if request.method == "POST":
            return httpx.Response(200, json={"success": reply})
        return serve(request, log)

    code, result = run(handler)
    assert code == 1 and result["status"] == "failed"
    assert calls.count(("POST", 8000)) == attempts
    assert ("POST", 8001) not in calls


def test_missing_gauge_stops_before_reset(experiment):
    run, calls = experiment
    code, result = run(lambda *_: httpx.Response(200, text="pico_llm_d_queue_depth 0\n"))
    assert code == 1 and "Missing gauges" in result["reason"]
    assert calls == [("GET", 9000)]
