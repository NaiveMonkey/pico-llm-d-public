import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_private_review_pair(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "app"))
    import review
    import session

    monkeypatch.setattr(session, "ROOT", tmp_path)
    monkeypatch.setattr(session, "urlopen", lambda *a, **k: nullcontext())
    monkeypatch.setattr(
        session, "time", SimpleNamespace(time=lambda: 100, sleep=lambda _: None)
    )
    monkeypatch.setattr(
        session, "subprocess", SimpleNamespace(run=lambda *a, **k: None)
    )
    monkeypatch.setattr(session, "deployment", lambda *a: 2)
    healthy = [
        {"metric": {"job": job}, "values": [[100, "1"]] * 3}
        for job in ("gateway", "worker0", "worker1")
    ]
    monkeypatch.setattr(session, "query", lambda _: healthy)

    def results(pool, turns, rate, limit, samples):
        assert samples == {
            32: "routing/explain",
            61: "queue/study",
            94: "split/investigate",
        }
        for i in reversed(range(len(turns))):
            task, priority = turns[i]
            row = {"task": task, "priority": priority, "ok": i != 61}
            if i in samples and row["ok"]:
                row["answer"] = "private sample"
            yield i, row

    monkeypatch.setattr(session, "paced_results", results)
    capacity = tmp_path / "capacity.json"
    for topology in ("colocated", "pd"):
        capacity.write_text(json.dumps({"topology": topology, "candidates": [2]}))
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "session",
                topology,
                "steady",
                "--execute",
                "--capacity",
                str(capacity),
                "--rate",
                "1",
                "--count",
                "96",
                "--review-samples",
            ],
        )
        with pytest.raises(SystemExit) as exc:
            session.main()
        assert exc.value.code == 1
        folder = next((tmp_path / "artifacts").glob(topology + "-*"))
        assert "private sample" not in (folder / "turns.jsonl").read_text()
        settings, rows = review.check(folder, topology)
        assert settings == (1, 2)
        assert [r["answer"] for r in rows] == ["private sample", None, "private sample"]
        path = folder / "review.json"
        assert path.stat().st_mode & 0o077 == 0
        bad = json.loads(path.read_text())
        bad["32"]["answer"] = None
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="index 32"):
            review.check(folder, topology)
