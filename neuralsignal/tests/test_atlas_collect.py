import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

mongomock = pytest.importorskip("mongomock")

from neuralsignal.atlas.collect import mongo_uri, prepare, worker
from neuralsignal.atlas.dataset import build


def config(tmp_path):
    build(tmp_path / "prompts.jsonl", 1)
    cfg = yaml.safe_load(Path("configs/atlas/qwen_z440.yaml").read_text())
    cfg["dataset"]["path"] = "prompts.jsonl"
    cfg["dataset"].pop("sha256", None)
    cfg["shard_size_rows"] = 2
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_mongo_destination(tmp_path, monkeypatch):
    cfg = yaml.safe_load(config(tmp_path).read_text())
    key = cfg["mongo"]["uri_env"]
    monkeypatch.delenv(key, raising=False)
    assert mongo_uri(cfg) == "mongodb://z440.lan:27017/"
    uri = "mongodb://user:pass@z440.lan:27017/?authSource=admin"
    monkeypatch.setenv(key, uri)
    assert mongo_uri(cfg) == uri
    monkeypatch.setenv(key, "mongodb://user:pass@HP.LAN:27017/")
    with pytest.raises(ValueError, match="z440.lan"):
        mongo_uri(cfg)


def test_worker_persists_correctness_and_activations_to_mongo_and_parquet(tmp_path):
    cfg = prepare(config(tmp_path), tmp_path / "out", smoke=True, limit=3, mongo_mock=True)
    collection = mongomock.MongoClient().db.snapshots
    summary = worker(cfg, "qwen05b", collection)
    assert summary["rows"] == collection.count_documents({}) == 3
    doc = collection.find_one()
    assert doc["zones"] and doc["zone_size"] == 512
    assert "correct" in doc and "generated_answer" in doc and "reference_answer" in doc
    assert doc["correct"] is None or type(doc["correct"]) is bool
    assert doc["metadata"]["scoring"] == doc["scoring_method"]
    assert doc["zones"][0]["neuron_start"] == 0
    frame = pd.concat(pd.read_parquet(p) for p in (tmp_path / "out/qwen05b/features").glob("*.parquet"))
    assert len(frame) == 3
    assert "correct" in frame and frame.filter(like="zones__").shape[1] == 48
    manifest = json.loads((tmp_path / "out/qwen05b/manifest.json").read_text())
    assert manifest["state"] == "complete"


def test_mongo_failure_does_not_claim_completion(tmp_path):
    cfg = prepare(config(tmp_path), tmp_path / "out", smoke=True, limit=1, mongo_mock=True)
    class BrokenCollection:
        def insert_one(self, value):
            raise RuntimeError("Mongo offline")
    with pytest.raises(RuntimeError, match="Mongo offline"):
        worker(cfg, "qwen05b", BrokenCollection())
    assert (tmp_path / "out/qwen05b/snapshots.jsonl").stat().st_size > 0
    assert (tmp_path / "out/qwen05b/failure.json").exists()
    assert not (tmp_path / "out/qwen05b/summary.json").exists()


def test_dataset_mutation_fails_before_loading_model(tmp_path):
    cfg = prepare(config(tmp_path), tmp_path / "out", smoke=True, mongo_mock=True)
    Path(cfg["dataset"]["path"]).write_text("changed")
    with pytest.raises(ValueError, match="Dataset changed"):
        worker(cfg, "qwen05b", mongomock.MongoClient().db.snapshots)


def test_no_mocked_production_and_no_overwrite(tmp_path):
    path = config(tmp_path)
    with pytest.raises(ValueError, match="only"):
        prepare(path, tmp_path / "out", mongo_mock=True)
    prepare(path, tmp_path / "out", smoke=True, mongo_mock=True)
    with pytest.raises(FileExistsError):
        prepare(path, tmp_path / "out", smoke=True, mongo_mock=True)


def test_gpu_assignment_uses_memory_not_index(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import torch
    from huggingface_hub import HfApi
    monkeypatch.setenv("NEURALSIGNAL_MONGO_URI", "mongodb://test-only")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(name=f"GPU {i}", total_memory=(16 if i == 0 else 12)*2**30))
    monkeypatch.setattr(HfApi, "model_info", lambda *a, **k: SimpleNamespace(sha="a"*40))
    cfg = prepare(config(tmp_path), tmp_path / "out")
    assert [m["device"] for m in cfg["models"]] == ["cuda:1", "cuda:0"]
    assert all(m["revision"] == "a"*40 for m in cfg["models"])
    assert "mongodb://test-only" not in (tmp_path / "out/resolved.json").read_text()


def test_parent_terminates_other_worker_on_failure(tmp_path, monkeypatch):
    from neuralsignal.atlas import collect
    cfg = prepare(config(tmp_path), tmp_path / "out", smoke=True, mongo_mock=True)
    children = []
    class Child:
        def __init__(self, *args, **kwargs):
            self.returncode = 1 if not children else None
            self.terminated = False
            children.append(self)
        def poll(self):
            return self.returncode
        def terminate(self):
            self.terminated, self.returncode = True, -1
        def wait(self, timeout=None):
            return self.returncode
    monkeypatch.setattr(collect.subprocess, "Popen", Child)
    with pytest.raises(RuntimeError, match="worker failed"):
        collect.run_pair(cfg)
    assert children[1].terminated
    assert not (tmp_path / "out/paired-summary.json").exists()
