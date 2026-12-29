"""Check the private paired sample and optionally emit a local review worksheet."""

import argparse
import json
from pathlib import Path

from session import REVIEW, task_inputs


def check(folder, topology):
    window = json.loads((folder / "window.json").read_text())
    samples = json.loads((folder / "review.json").read_text())
    turns = [
        json.loads(line) for line in (folder / "turns.jsonl").read_text().splitlines()
    ]
    if (
        window["topology"] != topology
        or window["phase"] != "validation"
        or window["count"] != 96
        or window["batch_percent"] != 25
        or window["review_indices"] != list(REVIEW)
        or set(samples) != set(map(str, REVIEW))
        or sorted(t["index"] for t in turns) != list(range(96))
    ):
        raise ValueError(f"Unexpected review window in {folder}")
    by_index = {t["index"]: t for t in turns}
    rows = []
    for i, task in REVIEW.items():
        sample, turn = samples[str(i)], by_index[i]
        prompt, files = task_inputs(task)
        answer = sample["answer"]
        if (
            sample["task"] != task
            or turn["task"] != task
            or turn["priority"] != 0
            or sample["prompt"] != prompt
            or sample["files"] != files
            or sample["ok"] is not turn["ok"]
            or not isinstance(turn["ok"], bool)
            or (answer is not None and not isinstance(answer, str))
            or (turn["ok"] and not (answer or "").strip())
        ):
            raise ValueError(f"Invalid or missing sample in {folder} at index {i}")
        rows.append(
            {
                "topology": topology,
                "index": i,
                "task": task,
                "ok": turn["ok"],
                "prompt": prompt,
                "answer": answer,
                "correctness": None,
                "evidence": None,
                "completeness": None,
                "notes": "",
            }
        )
    return (window["rate"], window["dispatch_slots"]), rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("colocated", type=Path)
    parser.add_argument("pd", type=Path, nargs="?")
    parser.add_argument("--worksheet", type=Path)
    args = parser.parse_args()
    try:
        settings, rows = check(args.colocated, "colocated")
        if args.pd:
            other, paired = check(args.pd, "pd")
            if settings != other:
                raise ValueError("Match rate and dispatch slots")
            rows.extend(paired)
        if args.worksheet:
            args.worksheet.touch(mode=0o600, exist_ok=False)
            args.worksheet.write_text(
                json.dumps(
                    sorted(rows, key=lambda r: r["index"]), indent=2, ensure_ascii=False
                )
            )
        print(
            f"{len(rows)} selected turns checked, {sum(r['ok'] for r in rows)} successful"
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
