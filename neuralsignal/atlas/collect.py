"""Run one Qwen worker per GPU and persist paired zone snapshots plus correctness."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
from string import Formatter
import subprocess
import sys
import time
from uuid import uuid4

import yaml

from neuralsignal.atlas.dataset import load_examples
from neuralsignal.storage.manifests import RunManifest, sha256_file


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def mongo_uri(cfg):
    mongo = cfg["mongo"]
    uri = os.environ.get(mongo["uri_env"])
    if uri:
        hosts = uri.split("://", 1)[-1].split("/", 1)[0].rsplit("@", 1)[-1]
        if any(h.split(":")[0].lower().rstrip(".") == "hp.lan" for h in hosts.split(",")):
            raise ValueError(f"Update or unset {mongo['uri_env']} to use z440.lan")
        return uri
    if not mongo.get("host"):
        raise ValueError(f"Set {mongo['uri_env']} before collection")
    return f"mongodb://{mongo['host']}:{mongo.get('port', 27017)}/"


def prepare(config_path, out, smoke=False, limit=None, mongo_mock=False):
    import torch
    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    dataset = (config_path.parent / cfg["dataset"]["path"]).resolve()
    if cfg["zone_size"] != 512:
        raise ValueError("This atlas protocol requires 512-neuron zones")
    for key in ("max_prompt_tokens", "max_new_tokens", "shard_size_rows", "timeout_seconds"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"Invalid {key}")
    fields = [field for _, field, _, _ in Formatter().parse(cfg["prompt_template"]) if field is not None]
    if fields != ["input"]:
        raise ValueError("Prompt template must contain one {input} and no reference output")
    if cfg["dataset"].get("sha256") and sha256_file(dataset) != cfg["dataset"]["sha256"]:
        raise ValueError("Dataset differs from the configured checksum")
    examples = load_examples(dataset)
    if limit is not None and (limit < 1 or limit > len(examples)):
        raise ValueError("limit must be positive and no greater than dataset length")
    if smoke:
        limit = min(limit or 4, len(examples))
    models = cfg["models"]
    if len(models) != 2 or len({m["key"] for m in models}) != 2:
        raise ValueError("Exactly two uniquely named models are required")
    if any(not re.fullmatch(r"[a-zA-Z0-9_-]+", m["key"]) for m in models):
        raise ValueError("Model keys must be simple directory names")
    if mongo_mock and not smoke:
        raise ValueError("Mock Mongo is allowed only for synthetic smoke tests")
    if not mongo_mock:
        mongo_uri(cfg)
    if not smoke:
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            raise ValueError("Paired collection needs two CUDA GPUs")
        devices = sorted(range(torch.cuda.device_count()), key=lambda i: torch.cuda.get_device_properties(i).total_memory)
        for model in models:
            role = model["device"]
            if role in {"auto_small", "auto_large"}:
                model["device"] = f"cuda:{devices[-2] if role == 'auto_small' else devices[-1]}"
            if not re.fullmatch(r"cuda:\d+", model["device"]):
                raise ValueError("Each model needs an explicit CUDA device")
            props = torch.cuda.get_device_properties(int(model["device"].split(":")[1]))
            model["gpu_name"], model["gpu_vram_gb"] = props.name, props.total_memory / 2**30
        if models[0]["device"] == models[1]["device"]:
            raise ValueError("The two models must use different GPUs")
        from huggingface_hub import HfApi
        for model in models:
            if not re.fullmatch(r"[0-9a-f]{40}", model.get("revision", "")):
                model["revision"] = HfApi().model_info(model["model_name"], revision=model.get("revision", "main")).sha
    else:
        for model in models:
            model.update(device="cpu", revision="synthetic-tiny-qwen")
        cfg["max_new_tokens"] = min(cfg["max_new_tokens"], 3)
        cfg["mongo"]["collection"] += "_smoke"
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg.update(run_id=f"atlas-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid4().hex[:8]}",
               dataset={"path": str(dataset), "sha256": sha256_file(dataset)},
               synthetic=smoke, mongo_mock=mongo_mock, limit=limit,
               expected_rows=limit or len(examples), output_dir=str(out))
    write_json(out / "resolved.json", cfg)  # Never persist the environment URI.
    return cfg


def mongo_collection(cfg):
    if cfg.get("mongo_mock"):
        if not cfg["synthetic"]:
            raise ValueError("Refusing mocked production persistence")
        import mongomock
        client = mongomock.MongoClient()
    else:
        from pymongo import MongoClient
        from pymongo.write_concern import WriteConcern
        client = MongoClient(mongo_uri(cfg), serverSelectionTimeoutMS=10000)
        client.admin.command("ping")
        db = client[cfg["mongo"]["database"]]
        return client, db.get_collection(cfg["mongo"]["collection"], write_concern=WriteConcern(w="majority"))
    return client, client[cfg["mongo"]["database"]][cfg["mongo"]["collection"]]


def zones_document(features, layout, zone_size):
    zones = []
    for layer, fields in layout.items():
        for field, width in fields.items():
            for zone, start in enumerate(range(0, width, zone_size)):
                record = {"layer": layer, "field": field, "zone_index": zone,
                          "neuron_start": start, "neuron_end": min(start + zone_size, width)}
                for position in ("last", "prompt"):
                    record[position] = {stat: features[f"zones__{layer}.{field}.{position}.z{zone}.{stat}"]
                                        for stat in ("mean", "abs_mean", "rms")}
                zones.append(record)
    return zones


def worker(cfg, model_key, collection=None):
    from neuralsignal.atlas.extractor import AtlasExtractor, load_model
    from neuralsignal.storage.local import LocalFeatureShardWriter
    import torch
    started = time.monotonic()
    if sha256_file(cfg["dataset"]["path"]) != cfg["dataset"]["sha256"]:
        raise ValueError("Dataset changed after launch")
    examples = load_examples(cfg["dataset"]["path"])
    if cfg.get("limit"):
        examples = examples[:cfg["limit"]]
    spec = next(m for m in cfg["models"] if m["key"] == model_key)
    root = Path(cfg["output_dir"]) / model_key
    root.mkdir(exist_ok=False)
    client = None
    try:
        if collection is None:
            client, collection = mongo_collection(cfg)
        manifest = RunManifest(cfg["run_id"] + ":" + model_key, dataset=cfg["dataset"],
            features={"protocol": "qwen-zone-atlas-v1", "zone_size": cfg["zone_size"], "model": spec,
                      "synthetic": cfg["synthetic"], "mongo_mock": cfg.get("mongo_mock", False)})
        manifest.rows["expected"] = len(examples)
        writer = LocalFeatureShardWriter(root, manifest)
        model, tokenizer = load_model({**cfg, **spec})
        extractor = AtlasExtractor(model, tokenizer, cfg)
        write_json(root / "layout.json", extractor.layout)
        records, id_digest = [], hashlib.sha256()
        correct = scored = 0
        with (root / "snapshots.jsonl").open("x", encoding="utf-8") as snapshot_file:
            for index, example in enumerate(examples):
                result = extractor.extract(example)
                features = result.pop("features")
                if not features or not all(math.isfinite(x) for x in features.values()):
                    raise ValueError("Invalid activation features")
                snapshot = {"_id": f"{cfg['run_id']}:{model_key}:{example.id}", "run_id": cfg["run_id"],
                    "example_id": example.id, "model_key": model_key, "model_name": spec["model_name"],
                    "model_revision": spec["revision"], "dataset_sha256": cfg["dataset"]["sha256"],
                    "synthetic": cfg["synthetic"], "mongo_mock": cfg.get("mongo_mock", False),
                    "created_at": datetime.now(timezone.utc).isoformat(), "zone_size": cfg["zone_size"],
                    "metadata": example.metadata, "reference_answer": example.metadata["reference_answer"],
                    **result, "zones": zones_document(features, extractor.layout, cfg["zone_size"])}
                snapshot_file.write(json.dumps(snapshot, allow_nan=False) + "\n")
                snapshot_file.flush()  # Recoverable locally if Mongo insertion fails.
                if not collection.insert_one(snapshot).acknowledged:
                    raise RuntimeError("Mongo snapshot write was not acknowledged")
                records.append({"run_id": cfg["run_id"], "example_id": example.id, "row_index": index,
                    "input": example.input, "output": result["generated_answer"],
                    "labels_json": json.dumps(example.labels), "metadata_json": json.dumps(example.metadata),
                    **{k: v for k, v in result.items() if k != "prompt"}, **features})
                id_digest.update((example.id + "\n").encode())
                if result["correct"] is not None:
                    scored += 1
                    correct += int(result["correct"])
                if len(records) >= cfg["shard_size_rows"]:
                    writer.write_shard(records)
                    records.clear()
                print(f"[{model_key}] {index+1}/{len(examples)} correct={result['correct']}", flush=True)
        if records:
            writer.write_shard(records)
        if collection.count_documents({"run_id": cfg["run_id"], "model_key": model_key}) != len(examples):
            raise RuntimeError("Mongo snapshot count differs from dataset count")
        if sha256_file(cfg["dataset"]["path"]) != cfg["dataset"]["sha256"]:
            raise ValueError("Dataset changed during collection")
        manifest.state = "complete"
        manifest.write_json(root / "manifest.json")
        summary = {"model_key": model_key, "rows": len(examples), "id_sha256": id_digest.hexdigest(),
            "dataset_sha256": cfg["dataset"]["sha256"], "scored": scored, "correct": correct,
            "accuracy": correct / scored if scored else None, "seconds": time.monotonic() - started,
            "synthetic": cfg["synthetic"], "mongo_mock": cfg.get("mongo_mock", False),
            "torch_version": torch.__version__, "device": spec["device"]}
        write_json(root / "summary.json", summary)
        return summary
    except Exception as error:
        write_json(root / "failure.json", {"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        if client is not None:
            client.close()


def run_pair(cfg):
    root = Path(cfg["output_dir"])
    children, streams = [], []
    try:
        for spec in cfg["models"]:
            stream = (root / f"{spec['key']}.log").open("w", encoding="utf-8")
            streams.append(stream)
            cmd = [sys.executable, "-m", "neuralsignal.atlas.collect", "--worker", spec["key"],
                   "--resolved", str(root / "resolved.json")]
            options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
            children.append(subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, **options))
        deadline = time.monotonic() + cfg["timeout_seconds"]
        while any(child.poll() is None for child in children):
            if any(child.poll() not in (None, 0) for child in children):
                raise RuntimeError(f"A worker failed; inspect logs under {root}")
            if time.monotonic() > deadline:
                raise TimeoutError("Atlas collection exceeded timeout_seconds")
            time.sleep(1)
        if any(child.returncode for child in children):
            raise RuntimeError(f"A worker failed; inspect logs under {root}")
        results = [json.loads((root / m["key"] / "summary.json").read_text()) for m in cfg["models"]]
        for key in ("rows", "id_sha256", "dataset_sha256"):
            if results[0][key] != results[1][key]:
                raise ValueError(f"Models collected different {key}")
        if results[0]["rows"] != cfg["expected_rows"]:
            raise ValueError("Incomplete paired collection")
        write_json(root / "paired-summary.json", {"run_id": cfg["run_id"], "models": results})
        print(f"Paired atlas complete: {root}")
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        for stream in streams:
            stream.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/atlas/qwen_z440.yaml")
    parser.add_argument("--out")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--smoke", action="store_true", help="Use tiny random CPU Qwen models; not a skill evaluation")
    parser.add_argument("--mongo-mock", action="store_true", help="Smoke only: use in-memory Mongo instead of a real server")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--resolved", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(json.loads(Path(args.resolved).read_text()), args.worker)
    else:
        out = args.out or f"runs/atlas/{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid4().hex[:8]}"
        cfg = prepare(args.config, out, args.smoke, args.limit, args.mongo_mock)
        run_pair(cfg)


if __name__ == "__main__":
    main()
