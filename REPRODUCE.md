# Reproduction guide

This guide walks through reproducing the full pipeline: from the Unsloth 1-bit
shards to a serving 5.26 GB slice on a low-RAM consumer machine. All paths are
placeholders; replace `<...>` with your own. Every command below was used,
with these options, during the project (see paper Section 10).

Prerequisites:

- A Linux machine with at least ~7 GB usable RAM and ~750 GB free disk
  (594 GB source + 66.3 GB merged + slice output). The reference machine was
  an Intel Core i5-8265U laptop with 7.4 GB usable single-channel DDR4.
- A llama.cpp-family build with Kimi K3 architecture support, including
  `llama-quantize`, `llama-server`, `llama-tokenize`, and the example
  framework (for the merge utility).

## (a) Download the Unsloth 1-bit shards

The 14-shard source release is 594 GB, published by Unsloth as the
`UD-IQ1_S` dynamic 1-bit GGUF conversion of Kimi K3:

- https://huggingface.co/unsloth/Kimi-K3-GGUF
- https://unsloth.ai/docs/models/kimi-k3

Download all 14 shards (each ~49 GB) into one directory, keeping their
original `-00001-of-00014` names. They are the only upstream input the merge
utility needs. Verify every shard completes; a resume-with-retries downloader
is recommended for a multi-hundred-GB transfer. The project's download took
2026-07-29 to 2026-08-01.

## (b) Build the merge utility

```
cd <llama.cpp-checkout-with-k3-support>
# copy merge/moemerge.cpp into examples/mergemoe/ (or add it to the build),
# then build the example target
cmake --build <build-dir> --target llama-mergemoe
```

Apply the memory-mapping patch first if you build on a low-RAM machine:

```
git -C <llama.cpp-checkout> apply patches/0001-llama-mmap-fadv-normal.patch
```

## (c) Calibrate and merge to the 66.3 GB model

```
<llama-mergemoe> calibrate --model <model-shard-00001-of-00014.gguf> \
    --corpus <corpus-file> --cal-tokens 10000 --out <freq-file>
<llama-mergemoe> merge --model <model-shard-00001-of-00014.gguf> \
    --freq <freq-file> --out <merged-source.gguf>
```

The result is `<merged-source.gguf>`, a fully dense 66.3 GB, 62.23 B-parameter
model (all 896 experts per layer collapsed into 2 super-experts, Q8_0/F32).
Only two expert rows are dequantized at once and the source streams through
memory mapping, so it runs on a 7.4 GB machine.

## (d) Dry-run, then one-pass prune + quantize the slice

Dry-run first: header-only, ~1 second, validates sizes before a multi-hour
build. `8,...,92` is the explicit tail-prune list of all 85 dropped blocks
(never pass a bare layer count - that path has a known layer-renumbering bug).

```
llama-quantize --dry-run --allow-requantize \
    --prune-layers 8,...,92 \
    --token-embedding-type q8_0 --output-tensor-type q8_0 \
    <merged-source.gguf> <out> TQ2_0
# expect ~3768 MiB for the all-TQ2 slice
```

Then build the final serving slice in **one pass from the clean merged
source**:

```
llama-quantize --prune-layers 8,...,92 --allow-requantize \
    --token-embedding-type q8_0 --output-tensor-type q8_0 \
    <merged-source.gguf> <out> Q3_K
# 5.26 GB, 8 layers, 218 tensors: Q3_K trunk, Q8_0 embd/output,
# Q4_0 fallbacks on the 128-column MLA/SSM tensors
```

`--allow-requantize` is mandatory (the source is already Q8_0; requantizing
Q8_0 to Q8_0 is a copy while the low-bit tensors genuinely requantize). For
mixed recipes, pass a tensor-type file instead of the positional type - see
`recipes/` and paper recipe 10.4.

**The corruption-saga lesson:** always rebuild from the clean merged source in
a single pass. Never chain quantizations (`Q8_0 -> Q4_K -> Q3_K`) or build a
slice from a quantized intermediate. The project once built a Q4_K slice that
"silently succeeded" but was corrupt (garbage F32 values, out-of-range Q4_K
payloads, ~3.5 M NaN/inf/zero scales in the embedding/output), and a Q3_K
rebuild from that intermediate was a degenerate model that loaded and ran but
emitted an infinite stream of blank output. The clean one-pass build from the
source was the fix. Verify per-layer metadata arrays match the new block count
after pruning (the project had to re-encode `attention.head_count_kv` from 93
entries to the 8-entry pattern `[0,0,0,1,0,0,0,1]`).

## (e) Serve

```
llama-server -m <slice.gguf> --host 127.0.0.1 --port 8080 -np 1 \
    -t 6 -tb 8 -td 2 -c 8192 -b 2048 -ub 1024 \
    --jinja --lora-init-without-apply --sleep-idle-seconds 300 \
    >> <server-log> 2>&1
```

Measured on the reference hardware: single-stream decode ~2.5-2.6 tokens/s,
~5.3 tokens/s aggregate across six batched sequences, ~458K tokens/day
sustained ceiling. These are bandwidth-bound numbers set by single-channel
DDR4-2400, not by the software.

## Optional: static n-gram table (cacheback path)

Tokenize a structured-output corpus to ids, then build the binary table:

```
llama-tokenize --ids <corpus-file> > <token-id-file>
python3 <ngram-table-builder> <token-id-file> <cache-file>
```

The generators in `scripts/` produce exactly the JSON chat-completion,
tool-call, error-object, code, and number-list token patterns used to build
the project's tables.
