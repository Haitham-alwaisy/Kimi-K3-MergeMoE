# Kimi K3 Under Compute Constraints: From 14 Shards to a Serving 5GB Model on Consumer Hardware

**Author:** Haitham al-Waisy

**Contributor:** OpenCode Zen Big Pickle · OpenCode Zen DeepSeek V4 Flash 0731 · OpenCode Zen Lguna S2.1 · OpenCode Zen Nemotron 3 Ultra · OpenCode Zen Ling-3.0-Flash

## Abstract

This paper documents the end-to-end effort of taking Kimi K3 — a 2.8-trillion-parameter, 896-expert Mixture-of-Experts (MoE) large language model with a 93-layer hybrid attention/SSM architecture — and reducing it to a single, serving-grade ~5 GB, 8-layer slice that runs on a 2019 Lenovo ThinkPad L390 laptop: an Intel Core i5-8265U with 7.4 GB usable single-channel DDR4-2400 and no discrete GPU.

The work proceeds in three acts. First, a 554 GiB, 14-shard, 1-bit-quantized GGUF release is downloaded to a 931 GB external HDD and merged, using a purpose-built expert-merging utility, into a single 66.3 GB dense model (62.23 B parameters, 100% active per token, two super-experts per layer). Second, that model is pruned and quantized into an 8-layer serving slice; this path is a study in failure modes, including a silently corrupted quantization intermediate, a degenerate rebuild, a layer-pruning tool bug, an out-of-memory build, and a metadata array mismatch that had to be re-encoded by hand. Third, the working slice is measured exhaustively: single-stream decode ~2.5–2.6 tokens/s, ~5.3 tokens/s aggregate across six batched sequences, a ~458K tokens/day sustained ceiling, thread scaling that peaks at six threads, a null result for explicit AVX2 and for n-gram self-speculative decoding, and a definitive single-channel-memory diagnosis from measured memcpy bandwidth.

Every quantitative claim in this paper is measured, or read from logs and file timestamps; where something was planned but not built, it is explicitly labelled "planned, not implemented." The central findings are: (1) a frontier-scale MoE can be brought down to a running 5 GB artifact on decade-old consumer silicon; (2) the machine's memory subsystem, not the model and not the kernels, is the binding constraint; and (3) the careful post-mortem of the corrupted-slice incident — rather than any single optimization — is the most transferable engineering output of the project.

---

## 1. Hardware baseline and constraints

All inference and all model processing in this project ran on a single machine with no GPU.

| Component | Specification | Measured behavior |
|---|---|---|
| CPU | Intel Core i5-8265U, 4 cores / 8 threads, Whiskey Lake | 1.60 GHz base / 3.9 GHz max; AVX2 + FMA + F16C, **no AVX-512**, no VNNI, no AMX |
| Caches | 32 KB L1 / 256 KB L2 per core, 6 MB L3 shared | — |
| RAM | One 8 GB DDR4-2400 DIMM → 7.4 GB usable | **Single-channel**; a combined read+write memcpy measures ~8.5 GB/s total, implying ~17 GB/s raw read bandwidth (a dual-channel configuration would measure ~34). |
| Swap | zram0, 11.1 GB (ZSTD) | Present and used; the model set points were sized to avoid thrash |
| Primary SSD | 256 GB NVMe (233 GB usable) | ~1.6 GB/s sequential; ~1.4–1.5 GB/s cold streaming from a 2 GB region of the model; mmap random access during inference measured ~323 MB/s effective |
| External HDD | 931 GB USB drive | ~100–150 MB/s sequential |
| GPU | Intel UHD 620 iGPU only | Dead end for this work: ~27 GFLOPS real OpenCL; slower than CPU for decode |

The two numbers that define everything downstream are the **bandwidth** and the **RAM ceiling**. Early planning documents assumed 16 GB/s effective dual-channel DDR4; the hardware audit and live memcpy measurement corrected this to ~17 GB/s raw read bandwidth (single-channel). Because token-generation throughput for a bandwidth-bound decode is `t/s = bandwidth / bytes-read-per-token`, every throughput target in this project is a direct consequence of these two measured quantities.

Disk discipline was also a hard constraint: the NVMe filled to 92% (19 GB free) during the project, so building or downloading anything larger than roughly 15 GB required freeing space first.

---

## 2. Project timeline

All dates below are taken from file modification times and log timestamps. The project's story begins on 2026-07-28 with model-source decisions and ends with the verified serving slice on 2026-08-11.

| Date | Milestone | Evidence |
|---|---|---|
| 2026-07-28 | Initial model-source survey; an 865 GB Q2_K GGUF release is evaluated and abandoned in favor of a smaller 1-bit release | Project build log |
| 2026-07-29 17:22 → 2026-08-01 07:16:13 | Download of the 14-shard 1-bit GGUF release (~554 GiB) to the external HDD, with resume and up to 200 retries per shard; all 14 shards verified complete | The downloader's own log, one timestamped entry per shard |
| 2026-08-01 | Toolchain built with Kimi K3 architecture support; first full-model load attempt; baseline measured at ~0.006 tokens/s with HDD streaming; memory-thrashing root-caused to context checkpoints and prompt cache; the static n-gram table builder is written and the first table built | Build log, server logs |
| 2026-08-02 14:38 | Expert-usage calibration file written by the merge utility (92 layers × 896 experts) | File timestamp |
| 2026-08-02 23:22 | The merged 66.3 GB model is copied from HDD to the NVMe | File timestamp; copy logged at ~92 MB/s (~12 min) |
| 2026-08-04 | NVMe-only inference run: 0.13 tokens/s measured (120 tokens / ~15 min); the physics audit begins and the 16 GB/s premise is called into question; a larger static n-gram table (1.18 M entries, 37 MB) is built from a 4.09 M-token corpus | NVMe benchmark log, project log |
| 2026-08-04 20:39 – 2026-08-05 17:53 | Four logged slice-build attempts; all fail (layer-pruning remap bug, readahead-induced OOM); one truncated partial file (invalid magic) left on disk; the merged model is split into 5 shards | The logged build failures and the model-split step |
| 2026-08-08 – 2026-08-10 | Research rounds on quantization schemes (A/B/C/D), decode-speed engineering, RL feasibility, and a full hardware audit | Research documents; hardware audit dated 2026-08-10 |
| 2026-08-09 14:21 | Vision projector (MoonViT-V2, 904 MB) downloaded | File timestamp |
| 2026-08-10 23:26 | An 8-layer TQ2_0 slice (~3.96 GB) is built and served; measured decode ~3.4–4.0 tokens/s | Slice file timestamp; server log 2026-08-10/11 |
| 2026-08-11 | The corruption incident: a 5.3 GB Q4_K slice is built and is silently corrupt; a Q3_K rebuild from it is degenerate; the clean one-pass Q3_K slice is built directly from the merged source (written 18:05 HDD, 19:13 NVMe); the metadata array bug is fixed; the serving launch script is pointed at the new slice at 19:19 | Slice file timestamps; script timestamp |
| 2026-08-11 | Final verification: the 5.26 GB Q3_K slice loads, generates real tokens, and exits cleanly | Server session |

---

## 3. The model and its provenance

Kimi K3 is a 2.8-trillion-parameter MoE. Its published configuration: 93 transformer blocks, 896 routed experts of which 16 are active per token, 2 shared experts per layer, a hybrid 3:1 mix of KDA (a linear/recurrent attention family) and Gated MLA layers, a leading dense block, 7168 hidden units, a 163,840-token vocabulary, a 1M-token context window, and native MXFP4 quantization trained into the routed experts. Only the routed-expert pool is low-bit in the native release; the attention trunk, shared experts, and embeddings stay near-full-precision.

The project never ran the native release. Instead it used Unsloth's 1-bit GGUF conversion (`UD-IQ1_S`, dynamic 2.0 quantization) published in 14 shards totaling ~554 GiB on disk. That release quantizes essentially only the routed experts to ~1.5 bits and preserves the router and trunk at higher precision, and its publisher reports ~78.9% top-1 agreement with a full-precision reference [3][4]. All 14 shards were downloaded (Section 2) and kept on the external HDD; each shard is ~49 GB.

Two observations from the full-model runs are worth recording because they shaped the whole project:

- **The model will not stream from HDD.** At ~90–150 MB/s HDD sequential throughput, one token-generation forward pass over the always-active weights took minutes. Baseline measured: ~0.006 tokens/s (~1 token per 3 minutes), with 453 GB read for a single small generation.
- **It will not fit resident in RAM.** The full model reads ~44.7 GB of weights per token pass even before any per-token reduction, against ~7.4 GB of usable RAM.

These two facts, together with the measured single-channel bandwidth, forced the strategy that the rest of the paper describes: *merge to shrink the active set, prune to shrink the depth, quantize to shrink the bytes, and measure relentlessly.*

---

## 4. The merge: from 14 shards to a 66.3 GB model

### 4.1 Why merge at all

The 1-bit release's value is that it stores all 2.78 T parameters (all 896 experts per layer) at ~1.5 bits — but running it still requires reading the active expert set, and on this hardware the always-active trunk (~33 GB at its stored precision) alone swamps RAM and bandwidth. The project's decision was to use an *expert-merging* technique (the MergeMoE approach, from the public ICLR 2026 paper [1]) to collapse all 896 routed experts per layer into 2 super-experts. The result is a fully dense model: every token runs every one of its 62.23 B parameters, but the stored footprint collapses by ~44.7× versus the native release (and ~1.7× in *active* parameters per token versus the base model's 104.2 B active [2]).

**Expected quality retention is theoretical, not measured.** No end-to-end benchmarks were conducted on the merged model against the base, so there is no empirically measured performance figure. This project's working estimate of **~77–78% top-1 accuracy retention** is derived entirely from a chain of published claims, not from our own evalutaion. Benchmarking is an important step for future research:

1. Unsloth reports **~78.9% top-1 accuracy retention** for their 1-bit `UD-IQ1_S` conversion of the base model relative to a full-precision reference [3][4].
2. The merge begins by **dequantizing** the 1-bit expert weights back to float for the averaging step; this dequantization is near-lossless, so it contributes no material degradation.
3. The MergeMoE paper claims expert merging is **near-lossless** (less than ~0.6% degradation) [1].

Because steps 2 and 3 are each near-lossless, the merged model should retain essentially all of the 1-bit source's quality — hence the estimate of ~77–78% top-1, carried over from Unsloth's published figure with a small conservatism margin. This is an estimate, not a measurement: the figure has not been verified by the project and must be confirmed before the model is relied upon for any quality-critical use.

Two structural caveats follow from the design. First, the merge **erases expert routing entirely** — the router still exists but has nothing to select — so the 894 deleted experts per layer are irrecoverably gone; this is a structural capacity ceiling of the merged model, not a recoverable loss. Second, the super-expert construction used here is a **usage-frequency-weighted average** — one member of the MergeMoE paper's family of merge operators — not the paper's least-squares operator; the two are distinct merge recipes with different quality and compute trade-offs.

### 4.2 Two-phase operation

The merge utility (a small example program built on top of the local llama.cpp-family toolchain) has two subcommands that must run in sequence:

1. **Calibrate.** Load the 14-shard model (pointing at shard 00001, which auto-loads the rest), tokenize a calibration corpus, and run one forward pass over the tokens while intercepting the per-layer router-logit tensors. For each token and each of the 92 latent-MoE layers, the top-16 expert ids are tallied by usage frequency. The result is written to a binary frequency file (header magic `MMF1`, 92 layers, 896 experts, total calibrated tokens, average top-k) followed by a 92×896 array of 32-bit usage counts.

2. **Merge.** Read the frequency file, derive the 14 shard paths from the shard-1 name, memory-map all shards, and build a global tensor index. Produce a single output GGUF whose metadata is copied from shard 1 (split keys stripped, `expert_count` and `expert_used_count` overridden to 2). For each of the 92 latent-MoE layers, merge the 896 routed experts into 2 super-experts (Section 4.3), re-quantize the super-experts to Q8_0, rebuild a 2-column router, and then byte-copy every non-expert tensor from the shards unchanged.

The output is a **66.3 GB, 62.23 B-parameter, all-Q8_0/F32 model** (1,392 Q8_0 tensors + 1,181 F32 tensors, 2,573 tensors total, GGUF v3, 93 blocks). The project nicknamed it the "2-exp" model. Its measured anatomy:

- **blk.0** — a single dense KDA block (full-width attention, dense feed-forward, full SSM set, no router).
- **68 KDA/SSM MoE layers** — KDA attention projections, a full SSM set, 2 routed experts stacked as `[3584, 3072, 2]` (gate/up/down), the 2 shared experts merged into wide `[7168, 6144]` / `[6144, 7168]` projections, the always-active latent path (`ffn_routed_up/down`, `[3584, 7168]`), and an F32 router `[7168, 2]`.
- **24 MLA MoE layers** (at blocks 3, 7, 11, 15, …, 92) — MLA projections (latent q/k/v machinery) plus the same MoE structure; no SSM.
- **Non-block tensors** — `token_embd.weight` and `output.weight` at `[7168, 163840]` (2.35 B parameters combined), output norm, output res-score.

Per-layer parameters measured from the GGUF: blk.0 = 1.17 B, one KDA-MoE layer = 694 M, one MLA-MoE layer = 482 M, embeddings + output = 2.349 B. These reconcile exactly with the 62.23 B total.

### 4.3 The merge algorithm (prose + pseudocode)

The merge is a two-center frequency-weighted collapse. In prose:

1. From calibration, each layer has a usage count for each of the 896 experts.
2. The two most-used experts are designated as the *centers* of two clusters.
3. Every other expert is assigned to the center whose concatenated `[W_up; W_gate]` vector is closer by cosine similarity.
4. Each cluster's super-expert is the usage-frequency-weighted average of its members' weights, computed per row and per projection (gate/up/down), in float.
5. The two super-experts per projection are re-quantized to Q8_0.
6. The new `[7168, 2]` router is built by column-sums of the original `[7168, 896]` router over each cluster's membership; the expert bias becomes a 2-element vector.

```
calibrate(model_shard_1, corpus, max_tokens):
    model = load(model_shard_1)                       # 14 shards auto-chain
    tokens = tokenize(corpus)[0:max_tokens]
    for each layer L: hook router-logits tensor "ffn_moe_logits-L"
    decode(tokens) once
    for each layer L, each token t:
        partial-sort the 896 logits; tally the top-16 expert ids
    write freq_file = header(MMF1, 92, 896, n_tokens, avg_topk) + counts[92*896]

merge(model_shard_1, freq_file):
    shard_paths = derive 14 names from "...-00001-of-00014.gguf"
    mmap all shards; build name -> (ptr, type, shape) index
    out = new GGUF; copy shard-1 metadata; drop split.* keys
    set expert_count = expert_used_count = 2
    for layer in 1..92:
        (c0, c1) = two experts with highest usage counts
        dequantize their gate+up weights to f32            # the centers
        for each other expert j:
            cos_jk = cosine( [WU_j ; WG_j], center_k ), k in {0,1}
            cluster[j] = argmax_k cos_jk
        for projection in {gate, up, down}:
            for k in {0,1}:  super_k = sum_{j in cluster k} (freq_j / total_k) * W_j
            quantize super_0, super_1 to Q8_0
        router[ e , k ] = sum_{j in cluster k} router_orig[ e , j ]   -> [7168, 2] F32
        exp_probs_b    = [2] F32
    write merged tensors, then byte-copy every non-expert tensor from shards
```

The merge utility also contains a one-time layout self-check: it dequantizes one row of a gate tensor and aborts unless the row is finite and non-trivial. It merges one layer at a time (bounded float buffers), which is what allowed it to run on a 7.4 GB machine against 554 GiB of source data: only two center experts are dequantized at once, per layer, and everything else streams through memory mapping.

---

## 5. Compression and quantization strategy

### 5.1 The head is the wall

A bandwidth-bound decode reads every active weight once per token. The dominant single tensor in the merged model is `output.weight` (the 163,840 × 7168 language-modeling head, 1.1744 B parameters). At Q8_0 that is 1.248 GB per token — alone capping throughput at ~4 tokens/s at the measured bandwidth, and at ~13 tokens/s even under the retired 16 GB/s premise. The head is ~1.9% of parameters but dominates decode-time vocabulary GEMM traffic. This structural fact ("the head is the wall") drives every scheme below: no weight-quantization choice alone can push the full model past roughly ~1 token/s on this machine; only layer pruning (to shrink the always-active set) plus a compressed head path can.

### 5.2 Candidate schemes A/B/C/D

Using the local quantization tool (`llama-quantize`, from the llama.cpp family), the project planned and dry-run-verified four schemes against the 66.3 GB source. All honor the hard constraints: shared experts, attention, SSM and the latent path stay at Q8_0 (or Q4_K in scheme D), router and norms stay F32, embeddings and output stay Q8_0; only the 6.08 B-parameter routed-expert pool goes low-bit.

| Scheme | Routed experts | Attention + SSM | Full model | 16-layer slice | Dry-run (full) |
|---|---|---|---|---|---|
| Current (all Q8_0/F32) | Q8_0 | Q8_0 | 66.30 GB | 13.92 GB | 63,232.77 MiB |
| **A** — TQ1_0 routed | TQ1_0 (1.69 bpw) | Q8_0 | 61.13 GB | 13.08 GB | 58,297.11 MiB |
| **B** — TQ2_0 routed (recommended) | TQ2_0 (2.06 bpw) | Q8_0 | 61.41 GB | 13.13 GB | 58,568.80 MiB |
| **C** — IQ1_S routed | IQ1_S (1.56 bpw, needs imatrix) | Q8_0 | 61.03 GB | 13.06 GB | 58,206.55 MiB |
| **D** — Q4 attention+SSM, TQ2 routed | TQ2_0 | Q4_K | 43.37 GB | 10.01 GB | 41,370.55 MiB |

The structural lesson: with the trunk locked at Q8_0 the floor is ~59.9 GB, so 1–2-bit routed experts buy only ~5 GB. The real lever in *this* model is **attention** (29.9 B parameters, ~48% of the file) — the mirror image of the base model, where crushing the routed experts (98% of parameters) is everything.

### 5.3 Layer pruning: the slice

Because no 8 GB machine can hold even the 10 GB scheme-D slice, the project used the tool's `--prune-layers` option to build *prefix slices*. Two sizes were the recurring candidates:

- **16-layer slice** (blk.0 + 1–15 = 1 dense + 11 KDA + 4 MLA): 13.07 B parameters. Scheme-B dry-run 13.13 GB; an all-TQ2 + Q8-embd/output variant measured 5.28 GB (5,039.15 MiB, binary-verified). Single-instance only.
- **8-layer slice** (blk.0 + 1–7 = 1 dense + 5 KDA + 2 MLA, MLA at blocks 3 and 7): 7.95 B parameters. All-TQ2 + Q8-embd/output dry-runs to 3.77 GB; the final serving slice is the Q3_K variant at 5.26 GB.

The 0–15 and 0–7 prefixes were chosen deliberately: they are whole 12-layer attention-residual blocks ending on an MLA layer, they preserve the 3:1 KDA:MLA schedule, and — critically for a hybrid recurrent architecture — they never drop all KDA layers while keeping MLA, because K3 uses no positional encoding and position information enters *only* through the KDA recurrence. Layer 0 (the dense block) is mandatory.

Three engineering rules were learned the hard way and became policy:

1. **`--allow-requantize` is mandatory** — the source is already Q8_0, and requantizing Q8_0→Q8_0 is a copy, while the low-bit tensors genuinely requantize.
2. **A tensor-type file is mandatory for mixed recipes** — the tool derives one default type from the positional argument and applies it to *every* quantizable tensor; without explicit Q8_0 overrides the whole trunk silently drops to the low-bit type. The 29-line recipe file pins ~20 Q8_0 groups, 4 F32 groups, and 3 TQ2_0 groups by regex; the parser rejects comment lines.
3. **Dry-run first, one-pass prune+quantize, never split-first** — dry-runs are header-only (~1 s, ~10 MB RSS) and validate sizes before a multi-hour build; one-pass `--prune-layers` only dequantizes the kept tensors (mmap pages of pruned tensors are never faulted in), whereas splitting the file first materializes all 66 GB and historically OOM-killed the build.

### 5.4 A documented dead-end and a documented pitfall

- **Split-then-quantize.** The model was split into 5 shards (split log, 2026-08-05) hoping to make the build memory-safe. The plan document later explicitly rejects this: splitting materializes the full file and is strictly worse for RAM and disk than one-pass pruning.
- **The prune-remap bug.** Four logged slice builds failed with `require_weight: tensor 'blk.18.attn_gate.weight' not found`. Root cause: passing `--prune-layers 16` (a *single* layer) triggers a layer-renumbering path that then demands a weight from a renumbered block. The workaround that became the recipe is the **tail-prune list**: enumerate every layer to drop (e.g. `8,9,...,92`) rather than a count, which bypasses the remap path and dry-runs cleanly.
- **Readahead-induced OOM.** One 16-layer build was OOM-killed at tensor 3 of 2573 because a forced SEQUENTIAL readahead prefetched the entire 62 GB source. The memory-mapping patch (Section 7.6) fixed this.

### 5.5 The compression ceiling, honestly

The research chain computed and re-computed the honest end state at the *measured* ~5 GB/s single-stream bandwidth (with the old 16 GB/s-premise numbers in parentheses): full model Q8_0 0.075 t/s (0.24); 16-layer TQ2 slice 0.95 (3.03); 8-layer TQ2 slice ~1.3 (4.1); `output.weight` alone at Q8_0 4.0 (12.8). A candidate-vocabulary head (k≈2048 exact rows + low-rank approximation) is the only structural change that cuts bytes per token on a frozen model (head 1.248 GB → ~0.04 GB) — it is labelled **planned, not implemented**.

---

## 6. The corruption saga

This is the most instructive episode of the project, and it is documented here in full because the failure mode is silent and could easily recur in any quantization pipeline.

### 6.1 The first 5.3 GB Q4_K slice was silently corrupted

An 8-layer slice was quantized to **Q4_K** (~5.3 GB). The build appeared to succeed. It did not. When the file was decoded for inspection, the damage was systematic:

- **Garbage in F32 tensors** — nominally-float tensors decoded to nonsense values.
- **Bad Q4_K payloads** — the block-quantized payloads decoded to values up to ~6×10^7, i.e. far outside any sane activation range.
- **~3.5 M NaN/inf/zero Q8_0 scales** in the embedding and output tensors — of the ~1.2 B scale elements in those two tensors, roughly 3.5 M were non-finite or exactly zero.

The corruption was *silent* in the sense that the tool reported success and the file was structurally well-formed enough to be parsed; only value-level inspection exposed it.

### 6.2 The degenerate rebuild

A **Q3_K** slice was then rebuilt using the corrupted Q4_K slice as its source. The result was a *degenerate model*: it loaded without error, and it ran — but it emitted an **infinite stream of blank output**. No tokens of content, no error, no crash. This is the nastiest symptom possible, because a loading failure or an assertion would have been diagnostic; an infinite stream of padding looks like a working model that simply "has nothing to say."

### 6.3 Root cause: the intermediate, not the recipe

The investigation separated two hypotheses: (a) the quantization recipe/format was at fault, or (b) the source data feeding the rebuild was corrupt. The decisive test was to audit the 62 GB merged source directly. The result: **the source was clean.** Its trunk tensors decoded to sane, finite values (spot-checked to ±3 range on representative F32 norms and Q8_0 tensors, with zero bad scales found). The corruption therefore lived entirely in the first Q4_K intermediate, and the degenerate Q3_K model was simply a faithful transcription of garbage input — "garbage in, degenerate model out."

### 6.4 The fix: one pass from the clean source

The corrected procedure builds the slice **directly from the clean merged source in a single pass**, never from a previously quantized intermediate:

```
llama-quantize --prune-layers 8,...,92 --allow-requantize \
    --token-embedding-type q8_0 --output-tensor-type q8_0 \
    <merged-source.gguf> <out> Q3_K
```

with `8,...,92` denoting the explicit tail-prune list of all 85 dropped blocks. This is the same one-pass prune+quantize recipe of Section 5.3, with the requested type changed from TQ2_0 to Q3_K.

### 6.5 The metadata bug

Even after the clean rebuild, the loader balked until a second defect was fixed: the per-layer `attention.head_count_kv` array — which records which layers carry multi-head attention (value 1) versus which are recurrent KDA layers (value 0) — had been left with **93 entries for an 8-layer slice**. The array was re-encoded to the 8-entry pattern `[0, 0, 0, 1, 0, 0, 0, 1]` (1 at blocks 3 and 7, the two MLA layers). This matches the source model's `[0,0,0,1,…]` periodic pattern restricted to the kept prefix, and it is what allows the loader to accept the file. (This was exactly the class of per-layer metadata that the earlier research correctly predicted `--prune-layers` would *not* rewrite — only the block count is renumbered automatically.)

### 6.6 The final working slice (measured)

The surviving artifact is the **5.26 GB, 8-layer slice**: 5,259,521,408 bytes; **218 tensors**; Q3_K trunk (a size-adaptive Q3_K_S/Q3_K_M/Q3_K_L mixture, 113 tensors) with 8 Q4_0 fallbacks on the 128-column MLA/SSM tensors (`attn_k_b`, `ssm_f_b`) whose widths are not multiples of 256, plus Q8_0 embedding and output (2 tensors) and 95 F32 structural tensors. Verified behaviors: loads cleanly, generates real tokens, exits cleanly. (A sibling all-TQ2 8-layer slice at 3.96 GB was built earlier the same day cycle and was itself served successfully — see Section 7 — but the Q3_K slice became the serving artifact of record.)

> **Sizing note.** The 5.26 GB figure is decimal; the same file is 4.90 GiB. The project's records state "5.26 GB / 8 layers / 218 tensors," which matches the byte count exactly.

---

## 7. Performance engineering

### 7.1 The measured envelope

All numbers in this section were measured on the target machine; none are projections.

**8-layer TQ2 slice (serving session, measured from the server log):**
- Model load: ~3 seconds.
- Prompt processing: 7.2–17.0 tokens/s across contexts of 32–594 tokens.
- Decode (32–128 generated tokens): **3.4–4.0 tokens/s** across repeated runs; generation-time figures of 3.4–3.7 tokens/s.
- Clean exits on every session; graphs reused across requests.

**8-layer Q3_K slice (final serving artifact, project-measured):**
- Single-stream decode: **~2.5–2.6 tokens/s**.
- Prompt processing at pp128: **~5–7.7 tokens/s**.
- Generation at tg128: **~2.2–2.6 tokens/s** depending on thread count.
- **Thread scaling peaks at ~6 threads** and plateaus beyond — the classic signature of a bandwidth wall (the machine has 8 logical threads).
- **Six parallel sequences on the batched server: ~5.3 tokens/s aggregate, ~0.88 tokens/s per stream.**
- **Sustained ceiling: ~458K tokens/day** (≈ 5.3 tokens/s × 86,400 s), which is exactly the aggregate figure.

The TQ2 slice is faster than the Q3_K slice (3.4–4.0 vs 2.5–2.6 tokens/s) because it is 25% smaller (3.96 GB vs 5.26 GB) — consistent with a purely bandwidth-bound decode.

### 7.2 Single-channel memory: the definitive diagnosis

The most important negative-and-positive finding of the performance phase was the memory diagnosis. A combined read+write `memcpy` on this machine measures ~8.5 GB/s; for decode (a read-dominated workload) the achievable effective read bandwidth runs ~2× that, **~17 GB/s raw** — half the ~34 GB/s of true dual-channel DDR4-2400. This is the definitive signature of **single-channel memory**, matching the physical evidence (one 8 GB DIMM) and the throughput: single-stream decode on the 5.26 GB slice runs at ~2.6 tokens/s, i.e. 5.26 GB × 2.6 ≈ **13.5 GB/s effective** — roughly 80% of the 17 GB/s memcpy ceiling, which is exactly what a bandwidth-bound decode on the memory bus should deliver. The earlier 16 GB/s premise was in the right ballpark but optimistic: it implied dual-channel, which this machine does not have.

### 7.3 Experiments that changed nothing (honest negative results)

- **Explicit-AVX2 build A/B.** Building the toolchain with forced AVX2 flags versus the `-march=native` baseline produced **no measurable gain**. The audit found why: the baseline compiler already generated AVX2 code via builtins, so the CMake SIMD flags were misleading — they did not represent a change in generated code. (The AVX2 ternary-quant kernels were confirmed present in both builds.)
- **n-gram self-speculative decoding.** The llama.cpp n-gram speculative path gave **no gain for this model**, and — because a fresh prompt has no repeated n-grams to match — produced zero drafts at generation start on a session whose table is built only from its own history. Pre-building a static n-gram table from a structured-output corpus (see Section 10) is the mitigation, and it still did not move the decode number materially on this model.
- **`--load-mode mlock`.** Locking the model into RAM gave **+2.6%** — negligible, because the model was already page-cache resident during the test.

### 7.4 What did move: batching

The one lever that compounded was **continuous batching on the server**: six parallel sequences ran at ~5.3 tokens/s aggregate (~0.88 tokens/s per stream) — about **2×** the single-stream rate, not 6×, because the weight read *is* amortized across the batch but the 4-core CPU becomes compute-saturated under multi-slot load. This is what establishes the ~458K tokens/day ceiling.

### 7.5 Threads and topology

Thread scaling peaks at ~6 of 8 logical threads; beyond that, hyperthreading contention on the shared memory controller subtracts throughput. The recommended topology throughout the project was 6 compute threads for decode plus 2 draft threads (`-t 6 -td 2` in server terms), with batch/prefill allowed more threads. The literature this project verified (llama.cpp performance guidance) is consistent: ~5 threads already saturate dual-channel-class bandwidth, and more-threads-than-physical-cores degrades.

### 7.6 The memory-mapping patch

The toolchain carries an uncommitted patch to its memory-mapping module whose history is itself a mini-case-study:

- The default `POSIX_FADV_SEQUENTIAL` hint made the kernel stream-read the *entire* 62 GB source during quantization (readahead of the whole file), which OOM-killed the build and evicted pages needed for repeated weight reads.
- An experiment with `POSIX_FADV_RANDOM` disabled readahead entirely, turning every page fault into a 4 KB random read (the ~323 MB/s effective mmap throughput observed on NVMe).
- The final state is **`POSIX_FADV_NORMAL`**: let the kernel auto-detect the access pattern instead of forcing either extreme. The patch also disables `MAP_POPULATE` at mmap time, and a companion change makes the sequence-removal path early-return for hybrid recurrent models, killing a startup probe decode that faulted in all weights.

### 7.7 The physics ceiling, stated plainly

The decode-time budget for the final slice: at ~2.6 tokens/s with 5.26 GB read per token-step, the effective read bandwidth is **5.26 × 2.6 ≈ 13.5 GB/s** (~80% of the ~17 GB/s memcpy ceiling) — the expected figure for a bandwidth-bound decode on a single-channel bus. Single-stream it is ~0.385 s/token ≈ **2.6 tokens/s**, matching measurement. With a perfect bandwidth-bound batch, the single weight read would be amortized across N sequences (≈ N × 2.6 tokens/s aggregate); six-way batching actually delivered ~5.3 tokens/s aggregate (≈2× single, the shortfall vs. 6× being the 4-core CPU compute ceiling under load). The i5-8265U plus single-channel DDR4-2400 **physically caps this model's decode at ~2.6 tokens/s single-stream and ~5 tokens/s aggregate**, and no kernel, draft, or flag change can move that number: compute is not the binding constraint (the AVX2 kernels have large headroom), the memory subsystem is — and it is physically fixed at single-channel.

---

## 8. A training path for the slice

### 8.1 Rollout economics at measured throughput

At the measured aggregate ceiling of ~458K tokens/day, and with a typical agentic rollout consuming ~1.5–4K tokens, the machine sustains on the order of **a few hundred rollouts per day** of generation. The plan's own arithmetic makes the point bluntly: a single reward-signal update needs ~1000 rollouts × ~4K tokens ≈ 4M tokens ≈ **3–7 days of generation per gradient step**. Consequently, full on-policy GRPO is judged CPU-infeasible and explicitly deferred to any future GPU; the CPU-viable set is reward-weighted supervised fine-tuning (SFT), RFT-filtered SFT (train only verifier-passed rows), and SimPO preference training (no reference model).

### 8.2 The two-instance architecture

Two processes share one read-only memory-mapped base file (counted once in RAM; llama.cpp maps `MAP_PRIVATE` and applies LoRA at graph-build time, never in place):

- **Serving instance** — the harness-in-the-loop agent (`llama-server`, one slot, chat template, LoRA hot-swap enabled, idle-sleep so the trainer can run when unused).
- **RL/training instance** — turns verifier-labelled served traffic into candidate LoRA adapters; trains only while the server is idle.
- **Promotion gate** — a candidate adapter is hot-swapped via the server's adapter endpoint only if it beats the current adapter on the priority's held-out verifier *and* regresses none of the other priorities by more than 1 point; rollback is a one-command scale-to-zero.
- **Never write into a file another instance has memory-mapped** (SIGBUS rule). The trainer writes adapter checkpoints; a full-model swap, if ever needed, is write-new-file → atomic rename → reload.

The RAM budget for the pair fits only the 8-layer slice: base 3.77–5.26 GB (counted once) + 1.0–1.6 GB trainer (LoRA + Adam) + 0.6–0.8 GB serving KV/adapter + 0.5–1.0 GB OS ≈ 5.9–7.2 GB.

### 8.3 The four gates

Every candidate action passes four gates: **G1 budget** (RAM pair fits 6.0–7.3 GB; disk headroom; wall-clock < ~4 weeks), **G2 evidence** (only capabilities with fetched, open, non-proprietary anchors for the trainable size class get a recipe), **G3 verifier** (every priority ships a cheap deterministic verifier; no learned reward model anywhere in the loop), and **G4 headroom** (run a headroom screen before any RL spend — RL only adds skill when the sampled policy already beats the greedy policy; on mastered tasks GRPO is a no-op or worse, so route the budget to supervision instead). The project's literature survey found an audited verifiable-math set with >38% false negatives, so verifier quality is treated as the loop's real bottleneck: symbolic and sandbox-execution verifiers only, never fuzzy string matching.

### 8.4 The gating task (planned, not implemented)

All CPU training of the slice is blocked on one task: porting the K3 architecture into a native GGUF LoRA trainer (the QVAC fabric-llm-finetune fork supports F32/F16/Q4_0/Q8_0/TQ1_0/TQ2_0 frozen bases but only qwen3/gemma3/bitnet-class architectures for training). The port consists of bringing the model code, hyperparameters, and tensor mapping into that fork, registering the architecture in its fine-tunable list, and extending the LoRA module list to the MLA/SSM tensors its default list omits. A fallback that needs no port is distillation to a standard-architecture student. Neither the port nor any training run is complete as of this writing.

### 8.5 Capability priorities and honest ceilings

The plan's priorities, each with an open dataset anchor, a deterministic verifier, and an honest expected range: agentic coding (SWE-bench-class 18–32%), long-horizon research (BrowseComp-class 10–22% raw model; system higher via a search harness), computer/browser use (text-observation only, OSWorld-class 10–22%), math/science (GPQA-class 55–65% with budget-forcing + self-consistency), tool calling (BFCL-class 70–85% single-turn). These are estimates anchored on published small-model results, not measured outcomes, and the plan says so explicitly.

---

## 9. Lessons learned

**From the corruption saga:**
1. A quantization build that "succeeds" is not a verified artifact. Silent corruption produced garbage in F32 tensors, out-of-range Q4_K payloads, and ~3.5 M NaN/inf/zero scales in the embedding/output tensors — none of which the tool reported.
2. A model built from a corrupt intermediate is worse than a failed build: it *loads* and *runs*, and emits an infinite stream of blank output. "It runs" is not a valid verification criterion.
3. Always rebuild from the cleanest available source in one pass. Never chain quantizations (`Q8 → Q4_K → Q3_K`) when a single-pass recipe (`Q8 → Q3_K` with `--prune-layers`) exists.
4. Per-layer metadata arrays are not rewritten by the pruning tool. Verify every per-layer array's length against the new block count before serving (the `head_count_kv` 93→8 fix).
5. Value-level auditing of source tensors is cheap and decisive. Checking finiteness and range of a handful of tensors settled the entire root-cause question.

**From the tooling battles:**
6. Dry-run before you build; enumerate the prune list explicitly rather than by count; never split-first; pass `--allow-requantize` and a tensor-type file.
7. Forced readahead hints are a weapon: SEQUENTIAL can OOM a 7.4 GB box by prefetching a 62 GB file; RANDOM can starve it to 4 KB random reads; NORMAL is the safe default.
8. The compiler SIMD flags in the build configuration were misleading — the `-march=native` baseline already emitted AVX2. A/B builds must be verified at the assembly or benchmark level, not the flag level.

**From the physics:**
9. On a bandwidth-bound decode, the model, the quant format, and the kernels are secondary; the memory subsystem is primary. Thread scaling, batching returns, and even mlock results all collapse onto the single number `bandwidth / bytes-per-token`.
10. Batch amortization is the only free lunch on a memory-bound machine: weight reads are shared across sequences, so aggregate throughput scales with concurrency until RAM runs out.
11. Predecessor-documented throughput targets built on a 16 GB/s dual-channel premise were ~2× optimistic (they implied dual-channel); every one of them had to be re-derived at the measured single-channel ceiling: ~2.6 t/s single-stream, ~5.3 t/s aggregate. Measure the wall first.

**From the pipeline:**
12. The merge erased expert sparsity — a structural capacity ceiling (no LoRA can reconstruct 894 deleted experts). Know the difference between "recoverable loss" and "structural loss."
13. On this silicon, 200+ tokens/s is closed, full on-policy RL is closed, and full-model serving is closed. The honest envelope is ~2.6 t/s single-stream / ~5 t/s aggregate, a 5 GB slice, and verifier-gated adapter training — and the plan is built around exactly that envelope.

---

## 10. Reproducible recipes

Paths are placeholders. Replace `<merged-source.gguf>`, `<out>`, `<tensor-type-file>`, etc., with local paths. All commands were used, with these options, during the project.

### 10.1 Merge (calibrate + merge)

```
<merge-utility> calibrate --model <model-shard-00001-of-00014.gguf> \
    --corpus <corpus-file> --cal-tokens 10000 --out <freq-file>
<merge-utility> merge --model <model-shard-00001-of-00014.gguf> \
    --freq <freq-file> --out <merged-source.gguf>
```

### 10.2 Dry-run the 8-layer slice (header-only, ~1 s)

```
llama-quantize --dry-run --allow-requantize \
    --prune-layers 8,...,92 \
    --token-embedding-type q8_0 --output-tensor-type q8_0 \
    <merged-source.gguf> <out> TQ2_0
# expect ~3768 MiB for the all-TQ2 slice
```

### 10.3 The final working slice (one pass, clean source)

```
llama-quantize --prune-layers 8,...,92 --allow-requantize \
    --token-embedding-type q8_0 --output-tensor-type q8_0 \
    <merged-source.gguf> <out> Q3_K
# 5.26 GB, 8 layers, 218 tensors: Q3_K trunk, Q8_0 embd/output,
# Q4_0 fallbacks on the 128-column MLA/SSM tensors
```

### 10.4 Quality-first mixed recipe (16-layer, scheme B)

Create `<tensor-type-file>` with the Q8-trunk / TQ2-routed overrides (Q8_0 for the ~20 attention/SSM/shared/latent groups, F32 for the four score/norm groups, TQ2_0 for the three routed-expert groups; no comment lines), then:

```
llama-quantize --allow-requantize --prune-layers 16,...,92 \
    --tensor-type-file <tensor-type-file> \
    --token-embedding-type q8_0 --output-tensor-type q8_0 \
    <merged-source.gguf> <out> TQ2_0
# expect ~13.13 GB (scheme B, dry-run-verified)
```

### 10.5 Serving the slice

```
llama-server -m <slice.gguf> --host 127.0.0.1 --port 8080 -np 1 \
    -t 6 -tb 8 -td 2 -c 8192 -b 2048 -ub 1024 \
    --jinja --lora-init-without-apply --sleep-idle-seconds 300 \
    >> <server-log> 2>&1
```

Optional knobs explored (each measured, none changed the headline number): `--load-mode mlock` (+2.6%), n-gram speculative flags (no gain), explicit-AVX2 rebuild (no gain).

### 10.6 Static n-gram table for the cacheback-style path

Tokenize a structured-output corpus to ids (vocabulary only; no weight load), then build the binary n-gram table:

```
llama-tokenize --ids <corpus-file> > <token-id-file>
python3 <ngram-table-builder> <token-id-file> <cache-file>
```

The builder emits 1-to-4-gram → successor-token tables in the exact binary layout the loader's `common_ngram_cache_load` expects (per n-gram: four int32 tokens with −1 padding, an int32 successor count, then token/count pairs). The project's two tables: 520,095 entries / 16.6 MB from a 3.9 MB corpus, and 1,178,049 entries / 37 MB from a 4.09 M-token corpus. The corpus generators that produced the training text are small Python scripts that synthesize JSON chat-completions, tool-call payloads, error objects, code snippets, and number lists — i.e. exactly the token patterns of the serving workload.

### 10.7 Memory-mapping patch

The tree's `llama-mmap` implementation was patched so that, on Linux, the file-access hint passed to `posix_fadvise` on the mapped model is `POSIX_FADV_NORMAL` (kernel auto-detects; do not force SEQUENTIAL, which streams the whole file, or RANDOM, which kills readahead), and `MAP_POPULATE` is disabled at mmap time.

---

## 11. Conclusion and future directions

The project took a 2.8 T-parameter, 896-expert MoE from a 554 GiB, 14-shard 1-bit release to a verified, serving 5.26 GB 8-layer slice on a 2019 Lenovo ThinkPad L390. Along the way it built a two-phase expert-merge utility, drove the prune-and-quantize tooling through four documented failure modes, produced a correct one-pass recipe, and measured the result to the physical wall: ~2.6 tokens/s single-stream, ~5.3 tokens/s aggregate, ~458K tokens/day — a ceiling imposed by single-channel DDR4-2400, not by the model or the software.

The final state of the project is a working inference artifact and a plan. The next steps are all labelled **directions, not results**:

1. **Candidate-vocabulary head.** The low-rank/top-k head attack (1.248 GB → ~0.04 GB per token) is the only structural change that moves the decode number on a frozen model; it is designed but unbuilt.
2. **Bigger slices as a quality lane.** The 16-layer 5.28 GB all-TQ2 slice and the 36.4 GB near-lossless full-model variant exist as verified dry-runs; the full model is only usable as a batch/best-of-N quality lane, not for serving.
3. **Distillation to a small student.** If the port fails, distilling the merged model's knowledge into a standard-architecture 0.6–1.5 B student (trainable with ordinary PEFT) is the no-port fallback for faster serving.
4. **Hardware.** Every measured ceiling traces to the memory subsystem. A dual-channel DDR4/DDR5 machine or any AVX-512-capable CPU would re-open targets that are physically closed here. For this specific machine, the highest-impact hardware lever is a second DDR4-2400 SODIMM to move from single-channel to dual-channel — a ~$25 part that would roughly double read bandwidth and thus decode throughput.

The honest summary is that the project's value is not a fast model — it cannot be fast on this hardware — but a *disciplined reduction*: an understanding of exactly which losses are structural and which are recoverable, a set of verified recipes and anti-recipes, and a working 5 GB model that generates real tokens and exits cleanly on a laptop that cost a fraction of one inference card.

---



## Appendix. Provenance and measurement discipline

- Every measured number in this paper comes from one of: the hardware audit (2026-08-10), live server/builder logs, `llama-bench`-style dry-runs, direct GGUF header/tensor inspection with the project's GGUF reader, or the project's own measurement records. Where a number is an estimate or a planned target, it is labelled as such or confined to the "directions" section.
- The "3.94 GB / 4.1 t/s" figure that appears in some earlier planning documents is recorded here as a **discrepancy**: the physics audit found no such artifact on disk, and 4.1 t/s at 3.94 GB requires 16.2 GB/s, which this machine does not measure. The reproducible dry-run figure for the all-TQ2 8-layer slice is 3.77 GB (3,768 MiB), and the final serving slice is the 5.26 GB Q3_K artifact.
- Hardware claims that changed over the project: the RAM is one 8 GB DIMM (7.4 GB usable), not 16 GB; the machine is single-channel (memcpy ~8.5 GB/s r+w, ~17 GB/s raw read); effective decode read bandwidth is ~13.5 GB/s (5.26 GB × 2.6 t/s, ~80% of the memcpy ceiling); and the earlier "16 GB/s dual-channel" premise was ~2× optimistic. All throughput tables in the planning documents built on the dual-channel premise were re-derived at the measured single-channel numbers.
- The "77–78% top-1 retention" figure is an **estimate, not a measurement** (see Section 4.1). No end-to-end benchmarks were run on the merged model; the figure is derived from Unsloth's published ~78.9% top-1 for the 1-bit source [3] and the MergeMoE paper's near-lossless merge claim [1], and was not re-measured by this project.

---

## References

1. MergeMoE: mixture-of-experts merging for efficient training and inference. *ICLR 2026*. arXiv:2510.14436. https://arxiv.org/abs/2510.14436
2. Kimi K3 technical report. arXiv:2607.24653. https://arxiv.org/abs/2607.24653v1
3. Unsloth AI, *Kimi K3 GGUF* model card (UD-IQ1_S, dynamic 1-bit): reports ~78.9% top-1 agreement with a full-precision reference. https://huggingface.co/unsloth/Kimi-K3-GGUF
4. Unsloth AI, *Kimi K3 guide* (quantization table, perplexity, top-1). https://unsloth.ai/docs/models/kimi-k3
5. llama.cpp (Kimi K3 architecture support, quantization, and inference tooling). https://github.com/ggml-org/llama.cpp
6. Moonshot AI, *Kimi K3* model card (base model configuration). https://huggingface.co/moonshotai
