import math

import pytest
import torch

from neuralsignal.atlas.dataset import load_examples, build
from neuralsignal.atlas.extractor import AtlasExtractor, load_model, zone_statistics


def tiny_config():
    return dict(synthetic=True, seed=42, zone_size=512, max_prompt_tokens=512,
                max_new_tokens=3, prompt_template="Question: {input}\nAnswer:")


def test_zones_preserve_tail_and_sign():
    values = torch.cat([torch.ones(512), -torch.ones(512), torch.full((76,), 3.)]).repeat(2, 1)
    zones = zone_statistics(values)
    assert zones["last.z1.mean"] == -1
    assert zones["prompt.z1.abs_mean"] == 1
    assert zones["prompt.z2.mean"] == 3
    assert zones["prompt.z2.rms"] == 3
    assert len(zones) == 18


def test_real_tiny_qwen_hooks_answers_and_prompt_isolation(tmp_path):
    cfg = tiny_config()
    build(tmp_path / "data.jsonl", 1)
    examples = load_examples(tmp_path / "data.jsonl")
    model, tokenizer = load_model(cfg)
    extractor = AtlasExtractor(model, tokenizer, cfg)
    result = extractor.extract(examples[0])
    assert len(result["features"]) == 2 * (3 + 1) * 6
    assert all(math.isfinite(v) for v in result["features"].values())
    assert any(v != 0 for v in result["features"].values())
    assert not any(m._forward_hooks for _, m in extractor.modules)
    assert "correct" in result and "generated_answer" in result
    cfg["max_new_tokens"] = 6
    again = extractor.extract(examples[0])
    assert again["features"] == result["features"]  # Generation length cannot affect the atlas.


def test_long_prompt_fails_instead_of_truncating(tmp_path):
    cfg = tiny_config()
    cfg["max_prompt_tokens"] = 1
    model, tokenizer = load_model(cfg)
    build(tmp_path / "data.jsonl", 1)
    with pytest.raises(ValueError, match="truncation"):
        AtlasExtractor(model, tokenizer, cfg).extract(load_examples(tmp_path / "data.jsonl")[0])


def test_nonfinite_activations_fail():
    with pytest.raises(ValueError, match="Nonfinite"):
        zone_statistics(torch.full((2, 512), float("nan")))


def test_hooks_removed_when_forward_fails(tmp_path, monkeypatch):
    cfg = tiny_config()
    model, tokenizer = load_model(cfg)
    extractor = AtlasExtractor(model, tokenizer, cfg)
    def fail(*args, **kwargs):
        raise RuntimeError("simulated failure")
    monkeypatch.setattr(model.model, "forward", fail)
    build(tmp_path / "data.jsonl", 1)
    with pytest.raises(RuntimeError, match="simulated"):
        extractor.extract(load_examples(tmp_path / "data.jsonl")[0])
    assert not any(m._forward_hooks for _, m in extractor.modules)
