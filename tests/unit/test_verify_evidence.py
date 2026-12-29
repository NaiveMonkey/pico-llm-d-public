"""Replication of the private collector, session and probe formats on disk."""

import csv
import json
import runpy
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

verify = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[2] / "cluster/verify_evidence.py")))

RID = "20261228T000000Z"
START = datetime.strptime(RID, verify.STAMP).replace(tzinfo=UTC).timestamp()
BACKUP = f"pico-{RID}/backup-abcdef/artifacts/nvidia"
PD = "pd-single"


def metadata(root, mode):
    folder = root / f"20261228-000200-{mode}-collect-abc123"
    folder.mkdir(parents=True)
    profile = {
        "workers": [
            {"id": f"worker-{i}", "role": "colocated" if mode == "colocated" else role}
            for i, role in enumerate(["prefill", "decode"])
        ],
        "deployment": {"kv_connector": "NixlPullConnector"} if mode == "pd" else {},
        "model": {"id": "sample"},
    }
    (folder / "profile.json").write_text(json.dumps(profile))
    (folder / "revisions.json").write_text(json.dumps({
        "repo_id": "sample", "model_revision_resolved": "a" * 40, "tokenizer_revision_resolved": "b" * 40,
    }))
    (folder / "gpu.txt").write_text("GPU-123 GPU-456")
    for i, uuid in enumerate(("GPU-123", "GPU-456")):
        (folder / f"pico-worker-{i}-config.txt").write_text(f"{uuid} running")
        (folder / f"worker-{i}.prom").write_text("vllm:num_requests_running 0\n")
        (folder / f"pico-worker-{i}.log.stderr").write_text("Captured startup")
    for file in ("gateway.prom", "image.txt", "topology.txt"):
        (folder / file).write_text("recorded")


def series(folder, start, case):
    with (folder / "series.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["timestamp", "job", "metric", "labels", "value"])
        for i in range(5):
            t = start + 2 * i
            for job in verify.JOBS:
                up = int(job == "gateway" or case != "outage")
                writer.writerow([t, job, "up", "{}", up])
                names = (["pico_llm_d_queue_depth", "pico_llm_d_global_dispatch_slots_in_use"]
                         if job == "gateway" else ["vllm:num_requests_waiting", "vllm:num_requests_running"])
                for name in names:
                    writer.writerow([t, job, name, "{}", 0])
            for metric, value in (
                ("time_to_first_token_seconds_count", 1), ("time_to_first_token_seconds_sum", 0.5),
                ("nixl_xfer_time_seconds_count", 1), ("nixl_bytes_transferred_sum", 4096),
                ("nixl_num_failed_transfers_total", 0),
            ):
                writer.writerow([t, "worker1", "vllm:" + metric, "{}", value if i >= 2 else 0])


@pytest.fixture
def experiment(tmp_path):
    backup = tmp_path / BACKUP
    for mode in ("colocated", "pd"):
        metadata(backup, mode)
    for i, case in enumerate(["single", "single", "single", "guard", "cancel", "quota", "outage", "mixed", "single"]):
        mode = "pd" if i == 8 else "colocated"
        start = START + 10 + 10 * i
        folder = tmp_path / (PD if mode == "pd" else f"{case}-{i}")
        folder.mkdir()
        series(folder, start, case)
        stamp = datetime.fromtimestamp(start + 4, UTC).strftime("%Y-%m-%d %H:%M:%S,000")
        with (backup / f"{mode}-gateway-abc123").open("a") as file:
            if mode == "pd":
                print(f"{stamp} INFO pd_metadata_forward_attempted request_id=abc src=worker-0 dst=worker-1 "
                      "prompt_tokens=2050 prefix_alias=00ff00ff00ff00ff configured_connector=NixlPullConnector", file=file)
            status = "canceled reason=client_canceled" if case == "cancel" else "completed reason=None"
            print(f"{stamp} INFO request_finished request_id=abc worker=worker-1 status={status}", file=file)
        window = {"case": case, "topology": mode, "start": start, "end": start + 8}
        if case in verify.PROBES:
            window["ok"] = True
            window["observations"] = [{"status": s, "code": c, "closed_after_content": True}
                                      for s, c in verify.PROBES[case]]
            (folder / "probes.json").write_text(json.dumps(window))
        else:
            window.update(load_start=start + 3, load_end=start + 5)
            (folder / "window.json").write_text(json.dumps(window))
            turn = {"ok": True, "priority": 0, "http_statuses": [200], "elapsed_s": 1,
                    "first_text_s": 0.8, "reads": []}
            with (folder / "turns.jsonl").open("w") as stream:
                if case == "mixed":
                    turn.update(reads=["note.md"], tool_errors=0, steps=["toolUse", "stop"], http_statuses=[200, 200])
                    print(json.dumps(dict(turn, priority=1)), file=stream)
                print(json.dumps(turn), file=stream)
    trace = tmp_path / "recovery"
    trace.mkdir()
    with (trace / "series.csv").open("w") as stream:
        print("timestamp,job,metric,labels,value", file=stream)
        for job in ("worker0", "worker1"):
            for t, v in [(68, 1), (74, 0), (80, 1)]:
                print(f"{START+t},{job},up,{{}},{v}", file=stream)
    return tmp_path


def test_verified_evidence_is_still_manual_review(experiment, monkeypatch, capsys):
    monkeypatch.setitem(verify.main.__globals__, "ROOT", experiment)
    monkeypatch.setattr(verify.time, "time", lambda: START + 260)
    monkeypatch.setattr(sys, "argv", ["verify_evidence.py", RID])
    assert verify.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "REVIEW"
    assert report["missing"] == []
    assert report["evidence"]["pd_transfer"] == PD
    assert report["manual_review"]


@pytest.mark.parametrize("before,after", [
    ("nixl_xfer_time_seconds_count,{},1", "nixl_xfer_time_seconds_count,{},0"),
    ("nixl_bytes_transferred_sum,{},4096", "nixl_bytes_transferred_sum,{},nan"),
    ("nixl_num_failed_transfers_total,{},0", "nixl_num_failed_transfers_total,{},1"),
    ("worker1,up,{},1", "worker1,up,{},0"),
])
def test_invalid_split_counters_rejected_even_with_manual_note(experiment, before, after):
    path = experiment / PD / "series.csv"
    path.write_text(path.read_text().replace(before, after, 1 if "failed_transfers" in before else -1))
    result = verify.audit(experiment, RID, START + 300, review="engine review")
    assert result["missing"] == ["pd_transfer"]


def test_hop_must_join_by_request_id(experiment):
    path = experiment / BACKUP / "pd-gateway-abc123"
    path.write_text(path.read_text().replace("request_id=abc src", "request_id=other src"))
    assert "pd_transfer" in verify.audit(experiment, RID, START + 300)["missing"]


def test_missing_failure_counter_requires_review(experiment):
    path = experiment / PD / "series.csv"
    path.write_text("".join(line for line in path.read_text().splitlines(True) if "nixl_num_failed" not in line))
    assert verify.audit(experiment, RID, START + 300)["missing"] == ["pd_transfer"]
    assert verify.audit(experiment, RID, START + 300, review="log reviewed")["status"] == "REVIEW"


def test_fallback_requires_deadline_reason_and_failed_attempt(experiment):
    (experiment / PD / "series.csv").unlink()
    reason = "Split transfer failed"
    assert verify.audit(experiment, RID, START + 9010, reason)["status"] == "INCOMPLETE"
    fail = experiment / BACKUP / "20261228-000200-pd-abcdef"
    fail.mkdir()
    (fail / "results.json").write_text('[{"check":"nixl","status":"FAIL"}]')
    assert verify.audit(experiment, RID, START + 8999, reason)["status"] == "INCOMPLETE"
    assert verify.audit(experiment, RID, START + 9000)["status"] == "INCOMPLETE"
    assert verify.audit(experiment, RID, START + 9000, reason)["status"] == "FALLBACK_REVIEW"
    (experiment / "mixed-7/turns.jsonl").write_text("invalid")
    assert verify.audit(experiment, RID, START + 9000, reason)["status"] == "INCOMPLETE"


def test_partial_backup_and_old_runs_do_not_pass(experiment):
    backup = experiment / BACKUP
    profile = next(backup.glob("*-colocated-collect-*/profile.json"))
    profile.write_text("truncated")
    (experiment / "recovery/series.csv").unlink()
    (experiment / "quota-5/probes.json").write_text('{"start":0,"end":1,"case":"quota","topology":"colocated"}')
    report = verify.audit(experiment, RID, START + 9000)
    assert set(report["missing"]) == {"colocated_inventory", "quota", "recovery"}
    assert report["status"] == "INCOMPLETE"


def test_launch_failure_also_allows_review_after_deadline(experiment):
    (experiment / PD / "series.csv").unlink()
    launch = experiment / BACKUP / "pd-launch-123.log"
    launch.write_text("failed setup\npd_launch_exit=0\n")
    assert verify.audit(experiment, RID, START + 9000, "setup")["status"] == "INCOMPLETE"
    launch.write_text("failed setup\npd_launch_exit=1\n")
    assert verify.audit(experiment, RID, START + 9000, "setup")["status"] == "FALLBACK_REVIEW"


def test_failed_isolated_transfer_can_support_fallback_only_with_joined_evidence(experiment):
    path = experiment / PD / "series.csv"
    path.write_text(path.read_text().replace("nixl_xfer_time_seconds_count,{},1",
                                             "nixl_xfer_time_seconds_count,{},0"))
    reason = "Isolated hop recorded, no transfer count increase after cache reset"
    assert verify.audit(experiment, RID, START + 8999, reason)["status"] == "INCOMPLETE"
    result = verify.audit(experiment, RID, START + 9000, reason)
    assert result["status"] == "FALLBACK_REVIEW"
    assert result["missing"] == ["pd_transfer"]
    assert result["evidence"]["pd_unconfirmed"] == PD
    log = experiment / BACKUP / "pd-gateway-abc123"
    log.write_text(log.read_text().replace("request_id=abc src", "request_id=other src"))
    assert verify.audit(experiment, RID, START + 9000, reason)["status"] == "INCOMPLETE"


def test_preroll_logs_cannot_prove_transfer(experiment):
    log = experiment / BACKUP / "pd-gateway-abc123"
    log.write_text(log.read_text().replace("00:01:34,000", "00:01:32,000"))
    assert verify.audit(experiment, RID, START + 300)["missing"] == ["pd_transfer"]


def test_old_launch_failure_cannot_waive_inventory_after_success(experiment):
    backup = experiment / BACKUP
    next(backup.glob("*-pd-collect-*/profile.json")).unlink()
    (backup / "pd-launch-123.log").write_text("pd_launch_exit=1\n")
    assert verify.audit(experiment, RID, START + 9000, "retry")["status"] == "INCOMPLETE"
