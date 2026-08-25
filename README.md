# Kimi K3 Under Compute Constraints: Implementing MergeMoE to Take 14 Shards to 5GB on Consumer Hardware

Public artifacts from a project that took Kimi K3 - a 2.8-trillion-parameter,
896-expert mixture-of-experts model - and reduced it to a single serving-grade
~5 GB, 8-layer slice that runs on a 2019 Lenovo ThinkPad L390 laptop (Intel
Core i5-8265U, 7.4 GB usable single-channel DDR4, no discrete GPU).

This repository contains the code, recipes, and model links from the
project. It is a **research artifact**; see the disclaimer below.

## Summary

The project worked in three stages. First, Unsloth's 594 GB, 14-shard 1-bit
GGUF release of Kimi K3 was downloaded and merged - using a purpose-built
expert-merging utility - into a single dense 66.3 GB model (62.23 B
parameters, 2 super-experts per layer). Second, that model was pruned and
quantized into an 8-layer serving slice; this path was a study in failure
modes, including a silently corrupted quantization intermediate and a
degenerate rebuild that had to be diagnosed and replaced with a clean
one-pass recipe. Third, the working slice was measured exhaustively: ~2.5-2.6
tokens/s single-stream decode, ~5.3 tokens/s aggregate across six batched
sequences, a ~458K tokens/day sustained ceiling, and a definitive
single-channel-memory diagnosis. The central findings are that a frontier-scale
MoE can be brought down to a running 5 GB artifact on decade-old consumer
silicon, that the machine's memory subsystem - not the model or the kernels -
is the binding constraint, and that the careful post-mortem of the corruption
incident is the most transferable engineering output.

## Repository layout

| Path | Contents |
|---|---|
| `paper/` | The research paper: `K3-MergeMoE-Paper.pdf` (full preprint, 23 pages, 6 figures). |
| `merge/` | `moemerge.cpp`: the two-phase MergeMoE expert-merging utility (calibrate + merge), plus its `CMakeLists.txt`. |
| `patches/` | `0001-llama-mmap-fadv-normal.patch`: the llama.cpp memory-mapping fix that prevents readahead-induced OOM. |
| `scripts/` | Serving launcher plus the RL rollout corpus generators (`gen_corpus.py`, `gen_corpus_large.py`) and the n-gram cache builder (`build_cache.py`). |
| `recipes/` | Tensor-type recipe files for mixed quantization (`tensor_types.txt`, `tensor_types_Q8embd.txt`). |
| `models/` | Model files hosted on Hugging Face Hub; links and descriptions in `models/README.md` (no large binaries are committed here). |

## Hardware requirements

The reference machine, and the target this whole project was designed around:

- Intel Core i5-8265U (4 cores / 8 threads, AVX2, no AVX-512)
- 8 GB single-channel DDR4-2400, ~7.4 GB usable
- 256 GB NVMe plus an external HDD for the ~594 GB source shards
- No discrete GPU

RAM requirements for the pipeline: building the merged 66.3 GB model and
pruning/quantizing the slice both ran within 7.4 GB usable RAM. Serving the
5.26 GB slice fits in ~7 GB. Anything larger than the 8-layer slice (e.g. the
16-layer slice) exceeds an 8 GB machine's resident budget.

## Quick start

Replace `<...>` placeholders with local paths. Full detail in `REPRODUCE.md`;
the paper's Section 10 is the canonical recipe reference.

### 1. Merge (calibrate + merge the 14 shards into the dense model)

```
<llama-mergemoe> calibrate --model <model-shard-00001-of-00014.gguf> \
    --corpus <corpus-file> --cal-tokens 10000 --out <freq-file>
<llama-mergemoe> merge --model <model-shard-00001-of-00014.gguf> \
    --freq <freq-file> --out <merged-source.gguf>
```

### 2. Dry-run the 8-layer slice (header-only, ~1 second)

```
llama-quantize --dry-run --allow-requantize \
    --prune-layers 8,...,92 \
    --token-embedding-type q8_0 --output-tensor-type q8_0 \
    <merged-source.gguf> <out> TQ2_0
```

### 3. Prune + quantize the serving slice (one pass from the clean source)

```
llama-quantize --prune-layers 8,...,92 --allow-requantize \
    --token-embedding-type q8_0 --output-tensor-type q8_0 \
    <merged-source.gguf> <out> Q3_K
# 5.26 GB, 8 layers, 218 tensors
```

### 4. Serve

```
llama-server -m <slice.gguf> --host 127.0.0.1 --port 8080 -np 1 \
    -t 6 -tb 8 -td 2 -c 8192 -b 2048 -ub 1024 \
    --jinja --lora-init-without-apply --sleep-idle-seconds 300 \
    >> <server-log> 2>&1
```

## Links

- Paper: [`paper/K3-MergeMoE-Paper.pdf`](paper/K3-MergeMoE-Paper.pdf)
- Paper (Zenodo, DOI: 10.5281/zenodo.21922688): [Kimi K3 Under Compute Constraints: Implementing MergeMoE to Take 14 Shards to 5GB on Consumer Hardware](https://doi.org/10.5281/zenodo.21922688)
- Model files: `models/`
- Merged model (Hugging Face): [kimi-k3-merged](https://huggingface.co/HaithamalWaisy/kimi-k3-merged) (`kimi-k3-merged-2exp.gguf`, 66.3 GB)
- Serving slice (Hugging Face): [kimi-k3-slice-Q3K-8L.gguf](https://huggingface.co/HaithamalWaisy/kimi-k3-slice-Q3K-8L.gguf) (5.3 GB)
- Contact: haithamalwaisy@gmail.com · [X/Twitter](https://x.com/HaithamalWaisy) · [YouTube](https://youtube.com/@haithamal-waisy)
- Upstream source: [Unsloth Kimi-K3-GGUF](https://huggingface.co/unsloth/Kimi-K3-GGUF) and [Unsloth Kimi K3 guide](https://unsloth.ai/docs/models/kimi-k3)
- Tooling: [llama.cpp](https://github.com/ggml-org/llama.cpp)

## License and attribution

This repository is licensed under the Apache License, Version 2.0; see
`LICENSE`. llama.cpp components are MIT-licensed, and the model artifacts are
derived from Unsloth's release of Kimi K3 (by Moonshot AI) and are subject to
their respective licenses.

## Research artifact disclaimer

This repository is a research artifact, not a production release.

- The model files are **quantized and pruned slices** of the merged model,
  not the base model and not the native 2.8 T release.
- The ~77-78% top-1 quality-retention figure previously referenced is now
  treated as an **optimistic upper bound**, not a reliable estimate. No
  end-to-end benchmarks were run on the merged model or the slice. The
  MergeMoE paper only validates 2:1 compression ratios, not the 448:1
  ratio used here; actual quality retention is unknown and may be
  substantially lower. It must be independently confirmed before the
  model is used for any quality-critical purpose.
- Measured performance numbers in the paper reflect the specific reference
  hardware described above and will not transfer to other machines.
- The paper is explicit about which findings are measured, which are
  estimated, and which are "planned, not implemented." Read Section 4.1 and
  the Appendix before relying on any figure.
