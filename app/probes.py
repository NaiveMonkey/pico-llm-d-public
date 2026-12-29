"""Probe an isolated colocated gateway over the Mac tunnel. Dry run by default."""

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from http.client import HTTPConnection, HTTPException
from pathlib import Path

from pi.run import MODEL, PORT

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "guard": [(404, "model_not_allowed"), (400, "max_output_tokens_exceeded")],
    "quota": [(200, None), (429, "tenant_rate_limit_exceeded")],
    "outage": [(503, "no_fresh_snapshot")],
    "cancel": [(200, None)],
}


def first_content(response):
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        for choice in json.loads(data)["choices"]:
            if choice.get("finish_reason") is not None:
                return False
            if choice["delta"].get("content"):
                return True
    return False


def request(case, index, tenant):
    cancel = case == "cancel"
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Count from 1 to 500 in order."}],
        "max_tokens": 1024 if cancel else 8,
        "stream": cancel,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if case == "guard":
        if index == 0:
            payload["model"] = "unknown-probe-model"
        else:
            payload["max_tokens"] = 4097
    client = HTTPConnection("127.0.0.1", PORT, timeout=60)
    try:
        client.request(
            "POST", "/v1/chat/completions", body=json.dumps(payload),
            headers={"Content-Type": "application/json", "X-Tenant-Id": tenant},
        )
        with client.getresponse() as response:
            observation = {"status": response.status, "code": None}
            if cancel and response.status == 200:
                # Closing the stream is client evidence. Check client_canceled
                # in the gateway log and slot recovery in the exported series.
                observation["closed_after_content"] = first_content(response)
            else:
                body = json.load(response)
                observation["code"] = body.get("error", {}).get("code")
                if response.status == 200 and not body.get("choices"):
                    observation["error"] = "missing_choices"
            return observation
    finally:
        client.close()


def outage_scraped(path):
    # The standard exporter writes CSV before exiting on missing healthy workers.
    healthy, down = set(), set()
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if row["metric"] == "up":
                if float(row["value"]) == 1:
                    healthy.add(row["job"])
                elif float(row["value"]) == 0:
                    down.add(row["job"])
    return "gateway" in healthy and {"worker0", "worker1"} <= down


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=EXPECTED)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    case = args.case
    expected = EXPECTED[case]
    if not args.execute:
        print(json.dumps({"case": case, "expected": expected}))
        return 0

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    name = f"colocated-{case}-{stamp}"
    out = ROOT / "artifacts" / name
    out.mkdir(parents=True)
    print(f"Writing {out}", flush=True)
    start = int(time.time()) - 5
    observations = []
    for index in range(len(expected)):
        try:
            observations.append(request(case, index, name))
        except (OSError, HTTPException, ValueError, KeyError, TypeError, AttributeError) as exc:
            observations.append({"status": None, "code": None, "error": type(exc).__name__})
            break
    time.sleep(5)
    end = int(time.time())
    result = {
        "case": case, "topology": "colocated", "start": start, "end": end,
        "observations": observations, "ok": False,
    }
    path = out / "probes.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    export = subprocess.run(
        [sys.executable, str(ROOT / "cluster/monitoring/export.py"), name, str(start), str(end)],
        check=False,
    )
    result["export_exit"] = export.returncode
    series = out / "series.csv"
    if case == "outage":
        collected = export.returncode in (0, 1) and series.exists() and outage_scraped(series)
    else:
        collected = export.returncode == 0 and series.is_file()
    result["ok"] = (
        collected
        and [(r["status"], r["code"]) for r in observations] == expected
        and all("error" not in r for r in observations)
        and (case != "cancel" or observations[0]["closed_after_content"])
    )
    print(json.dumps(result))
    path.write_text(json.dumps(result, indent=2) + "\n")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
