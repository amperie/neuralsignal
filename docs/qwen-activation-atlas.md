# Qwen activation atlas on Z440

This collection config runs **Qwen2.5-0.5B and Qwen2.5-3B base models**, one process
per GPU. The largest visible GPU receives 3B, the second largest receives 0.5B.
On the intended Z440 these are the 16GB and 12GB cards. You can replace auto_large
and auto_small with explicit cuda:N devices. VRAM is not pooled. Both models use
FP16, no quantization, batch size one and a fixed seed. The launch records exact
Hugging Face revisions, GPU names, dataset checksum, and resolved configuration.

## Dataset

`data/atlas/qwen-prompts-v1.jsonl` is already created and validated through Neural
Signal's `source_from_config` JSONL Dataset Loader. It contains 2,080 paired prompts:
256 each for addition, subtraction, multiplication, exact division, multistep
arithmetic, simple comparisons, last-word extraction, and random-string controls;
plus 32 factual questions. References are in metadata, never model inputs/outputs.
IDs, order and train/validation/test annotations are deterministic. Each model
receives precisely the same prompts. Splits are for future mapper fitting;
collection itself visits every split. Do not train a mapper on the test split.

This is a **templated diagnostic pilot**, not GSM8K or a representative natural
language/reasoning benchmark. In particular, last-word extraction is a limited
language control, and the 32 facts are not enough to estimate general knowledge.
Expand with diverse natural prompts before making broad claims about mappings.
The two base models are not the fine-tuned models; no M+C packet is loaded here.

To generate a new copy using the loader and the same deterministic builder:

```bash
python -m neuralsignal.atlas.dataset --out /path/to/new-prompts.jsonl
```

Existing files are rejected. If changing the dataset, update its path and checksum
in the YAML. The generated sibling manifest records counts and SHA-256.

## Run

From the Neural Signal checkout on Z440, use its environment with a CUDA-enabled
PyTorch installation. First check that both GPUs are visible:

```bash
python -c "import torch; print([(i, torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())])"
```

Install the Mongo driver if needed (`uv pip install pymongo` in that environment).
The YAML defaults to `mongodb://z440.lan:27017/`, database `neuralsignal`,
collection `qwen_activation_atlas_v1`. No environment variable is required
for an unauthenticated server. For authentication, supply a full URI for
`z440.lan` via `NEURALSIGNAL_MONGO_URI`. Keep credentials out of YAML.
Unset any obsolete override to use the default.

```bash
uv run --with pymongo python -m neuralsignal.atlas.collect --config configs/atlas/qwen_z440.yaml
```

Mongo connectivity is required. Append `--limit 8` to check GPU memory fit first.
Every invocation creates a new output directory/run ID. Model downloads may occur
on the first run. The time cap defaults to 24 hours and can be changed in YAML.

Use the dedicated command above, **not `ns collect`**, for this atlas config. The
existing generic scanner does not support Qwen and combines generation passes;
the atlas collector provides prompt-only Qwen hooks while reusing Neural Signal's
dataset source and Parquet shard writer. It does not alter the existing scanner.

## Snapshot contents and correctness

At every `mlp.down_proj`, collect both the input (post-gating FFN neuron activation)
and output (FFN residual contribution). Average contiguous blocks of 512 neurons
inside the hook. Save signed mean, mean absolute value and RMS, both at the final
prompt token and across the prompt. Partial last zones retain their actual size.
No full neuron-by-token activations are retained between layers or written to disk.

After the snapshot, hooks are removed and the model generates an answer greedily.
Generated tokens cannot change the stored atlas. Overlong prompts fail rather than
silently truncating. This protocol does not store token-by-token reasoning traces.

Each Mongo document contains `run_id`, `example_id`, model name/revision, prompt,
generated_answer, reference_answer, **correct** (Boolean or null), parsed_answer,
scoring_method, scoring_reason, finish_reason, token counts, split/category,
dataset checksum, and **zones**. Zone records identify layer, inputs/outputs,
neuron start/end and the six statistics. A single document joins the response to
its activation fingerprint; the two models join on run_id and example_id.

Numeric answers use exact decimal comparison after parsing `Final Answer:` or
`####`; a bare numeric answer is also accepted. Other scored questions use strict
case-insensitive exact matching, ignoring final periods and whitespace. This can
mark a semantically valid paraphrase wrong; retain raw answers for audits. Random
controls have `correct: null` and `scoring_reason: no_reference`, not false.
Generation length caps are recorded; no LLM judges or synthetic correctness claims.

Under `runs/atlas/<run-id>/`, each model writes Parquet feature shards, a manifest,
layout, summary, log, and a JSONL snapshot mirror. Mongo writes are acknowledged
before feature rows count as complete. The mirror retains a snapshot if its Mongo
write fails. A parent paired-summary is written only when both workers succeed
with matching row counts, IDs and dataset checksum. The remaining worker is
terminated on peer failure; interrupted runs must be restarted in a new directory.

## Smoke and tests

Small offline smoke (two tiny randomly initialized Qwen models with different
widths/depths, four prompts each, real hooks/generation/Parquet, mocked Mongo):

```bash
uv run --with pymongo --with mongomock python -m neuralsignal.atlas.collect --config configs/atlas/qwen_z440.yaml --smoke --mongo-mock
```

With a reachable Mongo URI, omit `--mongo-mock` to test actual Mongo writes; smoke
uses the separate `qwen_activation_atlas_v1_smoke` collection. Synthetic snapshots
are marked explicitly. This verifies plumbing, not model quality or Z440 GPU fit.

```bash
uv run --with pymongo --with mongomock pytest neuralsignal/tests/test_atlas_dataset.py neuralsignal/tests/test_atlas_extractor.py neuralsignal/tests/test_atlas_collect.py -q
```
