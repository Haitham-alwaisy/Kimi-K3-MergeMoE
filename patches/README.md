# Patches

## `0001-llama-mmap-fadv-normal.patch`

A minimal patch to llama.cpp's memory-mapping module (`src/llama-mmap.cpp`).
On Linux it changes the `posix_fadvise` file-access hint used on the mapped
model from `POSIX_FADV_SEQUENTIAL` to `POSIX_FADV_NORMAL`, and updates the
warning message accordingly.

### What it fixes

The default `POSIX_FADV_SEQUENTIAL` hint tells the kernel to stream the file,
which under quantization prefetched the *entire* ~62 GB source model and
OOM-killed the build on a 7.4 GB-RAM machine. The opposite extreme,
`POSIX_FADV_RANDOM`, disables readahead entirely and starves every page fault
into a 4 KB random read. `POSIX_FADV_NORMAL` lets the kernel auto-detect the
access pattern, which is the safe default for mixed streaming / random-access
workloads like pruning plus quantization.

This is the exact diff carried by the project's working toolchain. See
Section 7.6 and recipe 10.7 of the paper.

### How to apply

From a llama.cpp checkout with Kimi K3 architecture support:

```
git apply 0001-llama-mmap-fadv-normal.patch
```
