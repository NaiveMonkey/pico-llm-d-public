import os
import shutil
import subprocess
from pathlib import Path

import pytest

from pico_llm_d.config import load_config

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("mode", ["colocated", "pd"])
@pytest.mark.parametrize("slots", [None, "2", "8", "0", "invalid"])
def test_gpu_dispatch_limits(tmp_path, mode, slots):
    scripts = tmp_path / "cluster/nvidia"
    scripts.mkdir(parents=True)
    for file in ("common.sh", "launch_common.sh", "env.example", "generate_profile.sh"):
        shutil.copy(ROOT / "cluster/nvidia" / file, scripts)
    configs = tmp_path / "configs"
    configs.mkdir()
    shutil.copy(ROOT / "configs/local-fake-pd.json", configs)
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path)}
    if slots is not None:
        env["PICO_DISPATCH_SLOTS"] = slots
    result = subprocess.run(
        ["bash", str(scripts / "generate_profile.sh"), mode],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    output = configs / f"nvidia-{mode}.json"
    if slots in ("0", "invalid"):
        assert result.returncode and "PICO_DISPATCH_SLOTS" in result.stderr
        assert not output.exists()
        return
    assert result.returncode == 0, result.stderr
    config = load_config(output)
    assert all(worker.kv_event_bind for worker in config.workers)
    assert (
        config.routing.max_inflight_requests
        == config.flow_control.max_concurrency
        == int(slots or 4)
    )
    assert config.flow_control.max_queue_size == 10
    assert config.flow_control.queue_timeout_seconds == 10
    assert config.admission.max_kv_cache_usage == 0.9
