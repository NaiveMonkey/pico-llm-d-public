import json
from pathlib import Path

import pytest

from pico_llm_d.config import DeploymentMode, load_config
from pico_llm_d.data_layer.worker import WorkerRole

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"


def test_default_loads_local_metal_config_from_another_directory(monkeypatch, tmp_path):
    monkeypatch.delenv("PICO_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)

    config = load_config()

    assert config == load_config(CONFIGS_DIR / "local-metal.json")
    assert config.deployment.mode is DeploymentMode.COLOCATED
    assert config.model.id == "Qwen/Qwen3-0.6B"
    assert all(not worker.kv_event_bind for worker in config.workers)
    assert str(config.model.render_base_url).rstrip("/") == "http://127.0.0.1:8000"
    assert [
               (
                   worker.id,
                   worker.role,
                   str(worker.base_url).rstrip("/"),
                   worker.kv_event_endpoint,
               )
               for worker in config.workers
           ] == [
               (
                   "worker-1",
                   WorkerRole.COLOCATED,
                   "http://127.0.0.1:8000",
                   "tcp://127.0.0.1:5557",
               ),
               (
                   "worker-2",
                   WorkerRole.COLOCATED,
                   "http://127.0.0.1:8001",
                   "tcp://127.0.0.1:5558",
               ),
           ]
    assert config.engine.block_size == 16
    assert config.admission.max_kv_cache_usage == 0.9
    assert config.routing.max_snapshot_age_seconds == 3.0
    assert config.flow_control.max_concurrency == 2


def test_pico_config_loads_disaggregated_config(monkeypatch):
    monkeypatch.setenv("PICO_CONFIG", str(CONFIGS_DIR / "local-fake-pd.json"))

    config = load_config()

    assert config.engine.block_size == 16
    assert config.deployment.mode is DeploymentMode.DISAGGREGATED
    assert all(not worker.kv_event_bind for worker in config.workers)
    assert [worker.role for worker in config.workers] == [
        WorkerRole.PREFILL,
        WorkerRole.DECODE,
    ]


@pytest.mark.parametrize("endpoint", [
    None, "tcp://*:5557", "tcp://0.0.0.0:5557", "tcp://127.0.0.1:0",
    "tcp://127.0.0.1:65536", "tcp://127.0.0.1:5557;tcp://*:5558",
])
def test_kv_event_bind_requires_loopback(tmp_path, endpoint):
    data = json.loads((CONFIGS_DIR / "local-metal.json").read_text())
    data["workers"][0].update(kv_event_bind=True, kv_event_endpoint=endpoint)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="kv_event_bind"):
        load_config(path)


@pytest.mark.parametrize(
    ("worker_override", "error"),
    [
        ({"role": "colocated"}, "(?i)role"),
        ({"id": "duplicate"}, "(?i)unique|duplicate"),
    ],
)
def test_invalid_worker_layout_is_rejected(tmp_path, worker_override, error):
    data = json.loads((CONFIGS_DIR / "local-fake-pd.json").read_text(encoding="utf-8"))
    data["workers"][0]["id"] = "duplicate"
    data["workers"][1].update(worker_override)
    path = tmp_path / "invalid-workers.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match=error):
        load_config(path)


@pytest.mark.parametrize("block_size", [16, 32, 48, 64])
def test_configurable_block_size(tmp_path, block_size):
    data = json.loads((CONFIGS_DIR / "local-metal.json").read_text())
    data["engine"]["block_size"] = block_size
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data))
    assert load_config(path).engine.block_size == block_size


@pytest.mark.parametrize("engine", [
    {}, {"block_size": 0}, {"block_size": -1}, {"block_size": True},
    {"block_size": 32.0}, {"block_size": "32"},
])
def test_invalid_configured_block_size(tmp_path, engine):
    data = json.loads((CONFIGS_DIR / "local-metal.json").read_text())
    data["engine"] = engine
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=r"engine\.block_size"):
        load_config(path)
