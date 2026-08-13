# Model artifacts

All model files are hosted on **Hugging Face Hub**. The merged model and the
serving slice are published; the remaining files have not been uploaded.

**Author:** Haitham al-Waisy · Contact: haithamalwaisy@gmail.com · [X/Twitter](https://x.com/HaithamalWaisy) · [YouTube](https://youtube.com/@haithamal-waisy)

| Model | Size | HF URL | Description |
|---|---|---|---|
| `kimi-k3-slice-Q3K-8L.gguf` | 5.26 GB | https://huggingface.co/HaithamalWaisy/kimi-k3-slice-Q3K-8L.gguf | The serving artifact of record: 8-layer prefix slice, Q3_K trunk, Q8_0 embeddings/output. Reproduce with recipe 10.3 in the paper. |
| `kimi-k3-slice-TQ2-8L.gguf` | 3.96 GB | not published | 8-layer slice, all-TQ2 variant. Faster decode (3.4-4.0 tokens/s) at lower quality than Q3_K. |
| `kimi-k3-16L-TQ2_0.gguf` | 7 MB | not published | Small 16-layer all-TQ2 test file used for build verification. |
| `kimi-k3-merged-2exp.gguf` | 66.3 GB | https://huggingface.co/HaithamalWaisy/kimi-k3-merged | The merged full model (see below). |

## The merged full model

The merged 66.3 GB model (`kimi-k3-merged-2exp.gguf`, 62.23 B parameters,
all-Q8_0/F32) is the source from which every slice is built:

- **Contents:** the fully dense merged model: all 896 routed experts per layer
  collapsed into 2 super-experts (1,392 Q8_0 tensors + 1,181 F32 tensors,
  2,573 tensors total, GGUF v3, 93 blocks).
- **Reproduce it:** build the merge utility in `../merge/`, download the
  14-shard 1-bit source (see below), then run recipe 10.1 (calibrate, then
  merge).
- **Availability:** Hugging Face Hub: https://huggingface.co/HaithamalWaisy/kimi-k3-merged

## Upstream source shards

The 594 GB, 14-shard 1-bit source release is **not** included here. It is
published by Unsloth as the `UD-IQ1_S` (dynamic 1-bit) GGUF conversion of
Kimi K3:

- https://huggingface.co/unsloth/Kimi-K3-GGUF
- https://unsloth.ai/docs/models/kimi-k3

Each shard is ~49 GB. The merge utility loads them by pointing at shard
00001; the remaining 13 shards must sit alongside it with their original
names. See `../REPRODUCE.md` step (a) for the download recipe.

## Reproduction

All artifacts are reproducible from source: running the merge utility on the
14-shard release (recipe 10.1) yields the 66.3 GB merged model, and running
the one-pass prune + quantize recipe (recipe 10.3) on that merged model yields
a byte-identical `kimi-k3-slice-Q3K-8L.gguf`. No hosted file is required for
the work to be reproducible.
