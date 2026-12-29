import json
import runpy
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "app/probes.py"


class Reply(BytesIO):
    def __init__(self, status, body):
        self.status = status
        super().__init__(body if isinstance(body, bytes) else json.dumps(body).encode())


@pytest.fixture
def probe(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    main = runpy.run_path(str(SCRIPT))["main"]
    monkeypatch.setitem(main.__globals__, "ROOT", tmp_path)
    samples = iter([1000, 1005])
    monkeypatch.setattr("time.time", lambda: next(samples))
    monkeypatch.setattr("time.sleep", lambda _: None)
    calls = []
    replies = []

    class Client:
        def __init__(self, host, port, timeout):
            assert host == "127.0.0.1" and port == 9000 and timeout > 0

        def request(self, method, path, body, headers):
            assert method == "POST" and path == "/v1/chat/completions"
            calls.append((json.loads(body), headers["X-Tenant-Id"]))

        def getresponse(self):
            return replies.pop(0)

        def close(self):
            pass

    monkeypatch.setitem(main.__globals__, "HTTPConnection", Client)

    def run(case, responses, down=False, execute=True, export_exit=0):
        replies.extend(responses)

        def export(cmd, check):
            assert cmd[1].endswith("/cluster/monitoring/export.py")
            assert int(cmd[4]) - int(cmd[3]) >= 10
            folder = tmp_path / "artifacts" / cmd[2]
            assert json.loads((folder / "probes.json").read_text())["ok"] is False
            health = 0 if down else 1
            (folder / "series.csv").write_text(
                "timestamp,job,metric,labels,value\n"
                "1,gateway,up,{},1\n"
                f"1,worker0,up,{{}},{health}\n"
                f"2,worker1,up,{{}},{health}\n"
            )
            return subprocess.CompletedProcess(cmd, export_exit)

        monkeypatch.setattr(subprocess, "run", export)
        monkeypatch.setattr(sys, "argv", [str(SCRIPT), case] + (["--execute"] if execute else []))
        code = main()
        if not execute:
            assert not (tmp_path / "artifacts").exists()
            return code, None
        path, = (tmp_path / "artifacts").glob("*/probes.json")
        return code, json.loads(path.read_text())

    return run, calls


def test_preview_skips_requests_and_files(probe):
    run, calls = probe
    assert run("outage", [], execute=False) == (0, None)
    assert not calls


def test_guard(probe):
    run, calls = probe
    code, report = run("guard", [
        Reply(404, {"error": {"code": "model_not_allowed"}}),
        Reply(400, {"error": {"code": "max_output_tokens_exceeded"}}),
    ])
    assert code == 0 and report["ok"]
    assert calls[0][0]["model"] != calls[1][0]["model"]
    assert calls[1][0]["max_tokens"] > 4096


def test_tenant_quota(probe):
    run, calls = probe
    code, report = run("quota", [
        Reply(200, {"choices": [{"message": {"content": "private"}}]}),
        Reply(429, {"error": {"code": "tenant_rate_limit_exceeded"}}),
    ])
    assert code == 0 and report["ok"]
    assert len(calls) == 2 and calls[0] == calls[1]
    assert "private" not in json.dumps(report)


@pytest.mark.parametrize("down,reason,ok", [
    (True, "no_fresh_snapshot", True),
    (True, "queue_full", False),
    (False, "no_fresh_snapshot", False),
])
def test_outage_requires_worker_downtime_and_admission_code(probe, down, reason, ok):
    run, _ = probe
    code, report = run("outage", [Reply(503, {"error": {"code": reason}})], down=down, export_exit=1)
    assert report["ok"] is ok and code == int(not ok)


def test_cancel_skips_empty_role_and_closes_before_done(probe):
    run, calls = probe
    reply = Reply(200, (
        b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"private"}}]}\n\n'
        b'data: unconsumed\n\n'
    ))
    code, report = run("cancel", [reply])
    assert code == 0 and report["ok"] and reply.closed
    assert calls[0][0]["stream"] is True
    assert report["observations"][0]["closed_after_content"] is True
    assert "private" not in json.dumps(report)


@pytest.mark.parametrize("body", [
    b'data: [DONE]\n\n',
    b'data: {"choices":[{"delta":{"content":"final"},"finish_reason":"stop"}]}\n\n',
    b'data: broken\n\n',
])
def test_cancel_requires_first_content_before_completion(probe, body):
    run, _ = probe
    code, report = run("cancel", [Reply(200, body)])
    assert code == 1 and not report["ok"]


def test_regular_window_requires_export_success(probe):
    run, _ = probe
    code, report = run("quota", [
        Reply(200, {"choices": [{}]}), Reply(429, {"error": {"code": "tenant_rate_limit_exceeded"}})
    ], export_exit=1)
    assert code == 1 and not report["ok"]
