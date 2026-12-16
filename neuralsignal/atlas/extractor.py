"""Prompt-only Qwen FFN fingerprints, followed by separately scored generation."""
import torch

from neuralsignal.atlas.dataset import correctness


def zone_statistics(tensor, zone_size=512):
    """One [tokens, neurons] example; retain a correctly weighted partial last zone."""
    if tensor.ndim != 2 or not tensor.shape[0] or not tensor.shape[1] or zone_size < 1:
        raise ValueError("Expected nonempty [tokens, neurons] tensor and positive zone size")
    tensor = tensor.detach().float()
    if not torch.isfinite(tensor).all():
        raise ValueError("Nonfinite activations")
    keys, values = [], []
    for zone, block in enumerate(tensor.split(zone_size, dim=-1)):
        for position, view in (("last", block[-1]), ("prompt", block)):
            keys.extend(f"{position}.z{zone}.{stat}" for stat in ("mean", "abs_mean", "rms"))
            values.extend((view.mean(), view.abs().mean(), view.square().mean().sqrt()))
    # One host transfer per tensor, not a CUDA synchronization for every statistic.
    return dict(zip(keys, torch.stack(values).cpu().tolist()))


class AtlasExtractor:
    def __init__(self, model, tokenizer, config):
        self.model, self.tokenizer, self.config = model.eval(), tokenizer, config
        self.modules = [(name, module) for name, module in model.named_modules() if name.endswith("mlp.down_proj")]
        if not self.modules:
            raise ValueError("Atlas requires Qwen-style mlp.down_proj layers")
        self.layout = {name: {"inputs": module.in_features, "outputs": module.out_features}
                       for name, module in self.modules}

    @torch.inference_mode()
    def extract(self, example):
        # References, labels, and split annotations are deliberately not formatted into prompts.
        prompt = self.config["prompt_template"].format(input=example.input)
        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        ids = encoded["input_ids"]
        if ids.shape[1] > self.config["max_prompt_tokens"]:
            raise ValueError(f"Prompt {example.id} exceeds token limit; refusing silent truncation")
        device = next(self.model.parameters()).device
        encoded = {k: v.to(device) for k, v in encoded.items()}
        features, seen, hooks = {}, set(), []
        try:
            for name, module in self.modules:
                def capture(mod, args, output, name=name):
                    if name in seen:
                        raise ValueError("A prompt layer was executed more than once")
                    seen.add(name)
                    for field, values in (("inputs", args[0]), ("outputs", output)):
                        features.update({f"zones__{name}.{field}.{key}": value
                            for key, value in zone_statistics(values[0], self.config["zone_size"]).items()})
                hooks.append(module.register_forward_hook(capture))
            # Call the transformer backbone: avoid allocating full-sequence vocabulary logits.
            self.model.model(**encoded, use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        if len(seen) != len(self.modules):
            raise ValueError("Not every requested layer produced a snapshot")
        # Hooks are gone: generated tokens cannot contaminate the prompt atlas.
        generated = self.model.generate(**encoded, do_sample=False, num_beams=1,
            max_new_tokens=self.config["max_new_tokens"], use_cache=True,
            pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.tokenizer.eos_token_id)
        suffix = generated[0, ids.shape[1]:]
        answer = self.tokenizer.decode(suffix, skip_special_tokens=True)
        eos = self.tokenizer.eos_token_id
        stopped = bool(len(suffix) and eos is not None and int(suffix[-1]) == eos)
        return {"features": features, "generated_answer": answer, **correctness(answer, example.metadata),
                "prompt": prompt, "prompt_tokens": ids.shape[1], "generated_tokens": len(suffix),
                "finish_reason": "eos" if stopped else "token_limit"}


def load_model(config):
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    set_seed(config["seed"])
    if config.get("synthetic"):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
        tokens = ["<pad>", "<unk>", "<eos>", "Question", "Answer", "Final", ":", "What", "is", "?", "+", "-"] + [str(i) for i in range(100)]
        backend = Tokenizer(WordLevel({word: i for i, word in enumerate(tokens)}, unk_token="<unk>"))
        backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>", eos_token="<eos>")
        large = config.get("key") == "qwen3b"
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tokens), hidden_size=96 if large else 64,
            intermediate_size=1600 if large else 1100, num_hidden_layers=3 if large else 2,
            num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=1024, pad_token_id=0, eos_token_id=2))
        torch.set_num_threads(1)
        return model, tokenizer
    device = config["device"]
    if not device.startswith("cuda:") or not torch.cuda.is_available():
        raise ValueError("Real atlas collection requires an explicit CUDA device")
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], revision=config["revision"], trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(config["model_name"], revision=config["revision"],
        torch_dtype=torch.float16, low_cpu_mem_usage=True, trust_remote_code=False,
        attn_implementation="eager").to(device)
    return model, tokenizer
