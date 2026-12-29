"""Launch a private copy of the local P/D profile; never use an existing server."""

import json
import os
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import httpx
import pytest
from prometheus_client.parser import text_string_to_metric_families

ROOT = Path(__file__).resolve().parents[2]


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@pytest.fixture(scope="session")
def pd_stack(tmp_path_factory, request):
    directory = tmp_path_factory.mktemp("fake-pd")
    config = json.loads((ROOT / "configs/local-fake-pd.json").read_text())
    if hasattr(request, "param"):
        config["engine"]["block_size"] = request.param
    endpoints = {"model": config["model"]["id"]}
    processes = {}
    with ExitStack() as stack:

        def launch(name, module, args, **env):
            # Pass a bound ephemeral port to the child to avoid port-selection races.
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                endpoints[name] = f"http://127.0.0.1:{sock.getsockname()[1]}"
                path = endpoints[f"{name}_log"] = directory / f"{name}.log"
                with path.open("w") as log:
                    process = subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            module,
                            *args,
                            "--fd",
                            str(sock.fileno()),
                        ],
                        pass_fds=(sock.fileno(),),
                        cwd=ROOT,
                        env={
                            **os.environ,
                            "NO_PROXY": "127.0.0.1",
                            "no_proxy": "127.0.0.1",
                            **env,
                        },
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                processes[name] = process
                stack.callback(stop, process)

        for worker in config["workers"]:
            role = worker["role"]
            launch(
                role,
                "tests.fixtures.fake_pd_worker",
                [
                    "--role",
                    role,
                    "--delay",
                    "0.2" if role == "prefill" else "1.5",
                ],
            )
            worker["base_url"] = endpoints[role]

        config["model"]["render_base_url"] = endpoints["prefill"]
        profile = directory / "config.json"
        profile.write_text(json.dumps(config))
        launch(
            "gateway",
            "uvicorn",
            ["pico_llm_d.gateway.app:app"],
            PICO_CONFIG=str(profile),
        )

        expected = {worker["id"] for worker in config["workers"]}
        deadline = time.monotonic() + 15
        with httpx.Client(timeout=1, trust_env=False) as client:
            while time.monotonic() < deadline:
                for name, process in processes.items():
                    if process.poll() is not None:
                        pytest.fail(
                            f"{name} exited:\n{endpoints[f'{name}_log'].read_text()}"
                        )
                try:
                    response = client.get(endpoints["gateway"] + "/metrics")
                    response.raise_for_status()
                    ready = {
                        sample.labels["worker_id"]
                        for family in text_string_to_metric_families(response.text)
                        for sample in family.samples
                        if sample.name == "pico_llm_d_metrics_collection_total"
                           and sample.labels["outcome"] == "success"
                           and sample.value > 0
                    }
                    if ready == expected:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(0.05)
            else:
                pytest.fail(
                    f"Gateway did not collect both workers' metrics; logs: {directory}"
                )
        yield endpoints
