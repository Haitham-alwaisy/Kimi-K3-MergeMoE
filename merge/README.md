# MergeMoE utility (`moemerge.cpp`)

The two-phase expert-merging utility that collapses all 896 routed experts per
latent-MoE layer of Kimi K3 into 2 super-experts, producing a fully dense
~66.3 GB model (62.23 B parameters). See Section 4 of the paper.

## Build

This is an example program that builds against the local llama.cpp example
framework. It links `llama-common`, `llama`, `ggml`, `ggml-backend`, and
`gguf`, and requires a llama.cpp checkout with Kimi K3 architecture support
and the `examples` tree enabled.

Place the source in a llama.cpp checkout and add it to the build, or add the
following to your build:

```cmake
set(TARGET llama-mergemoe)
add_executable(${TARGET} moemerge.cpp)
install(TARGETS ${TARGET} RUNTIME)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
```

The shipped `CMakeLists.txt` is the exact file used for the project build.

## Usage

```
llama-mergemoe calibrate --model <model-shard-00001-of-00014.gguf> \
    --corpus <corpus-file> --cal-tokens 10000 --out <freq-file>
llama-mergemoe merge --model <model-shard-00001-of-00014.gguf> \
    --freq <freq-file> --out <merged-source.gguf>
```

1. **Calibrate** loads the 14-shard 1-bit release (point at shard 00001; the
   rest auto-load), runs one forward pass over a tokenized corpus, and tallies
   per-layer expert usage (top-16 per token) into a binary frequency file.
2. **Merge** memory-maps all shards, derives two usage-frequency centers per
   layer, assigns every expert to a center by cosine similarity on the
   concatenated `[W_up; W_gate]` vectors, averages each cluster per projection
   in float (frequency-weighted), re-quantizes to Q8_0, rebuilds a 2-column
   router, and byte-copies every non-expert tensor from the shards.

It processes one layer at a time with bounded float buffers so it can run on a
7.4 GB machine against 594 GB of mmap'd source.

## Reference

- MergeMoE: Efficient Compression of MoE Models via Expert Output Merging.
  arXiv:2510.14436. https://arxiv.org/abs/2510.14436
