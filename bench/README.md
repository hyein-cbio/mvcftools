# Local checkpoint measurements

Apple M5 Pro, macOS arm64, release build (Rust 1.95). The whole-checkpoint
and historical slice results are single runs; the streaming sweep uses five
measured rounds per case.
Reference: Qwen/Qwen3.5-4B, revision
`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. These are **synthetic edits**
to real checkpoint bytes, not a training or inference experiment. Numbers
are illustrative; filesystem caching, host load and process startup matter.

## Whole checkpoint

[full.py](full.py) used a temporary copy of both shards and the index.
It flipped one low bit in each shard's first and last payload bytes, four
changed loci total. The reference was not modified. The two input shards
totaled 9,319,828,096 bytes, the patch was 394 bytes BGZF and the CSI 260
bytes. The reference and target hashes verified. A separate full byte
comparison matched each reconstructed shard and index against the variant.

| Command | Wall seconds | Peak RSS (MiB) |
|---|---:|---:|
| diff -z (previous mapped scan) | 24.088 | 17,778.92 |
| diff -z (streaming) | 7.143 | 6.58 |
| index | 0.003 | 3.11 |
| stats | 0.002 | 2.67 |
| validate --reference | 6.386 | 4.92 |
| apply | 12.877 | 5.02 |

The first row is the historical baseline for the same fixture. RSS includes
resident mapped pages, not the virtual size of the mappings. Checkpoints are
no longer memory-mapped: headers are read into memory and full scans
stream through 1 MiB buffers. Diff compares and hashes in canonical tensor
order in one pass for this sparse fixture.
If the uncompressed records exceed the 8 MiB cache budget, diff discards the
cache and re-reads changed 64 KiB blocks after writing the header. The bitmap
costs two bytes per started MiB per tensor. Dense changes can require a full
second read. Neither path spools records to disk.

Reports with a reference stream its digest, then cache one 64 KiB block
for selected REF lookups. The timings exclude fixture preparation and independent
comparison. Identical shard bytes are expected here because layout and
metadata were unchanged; only tensor contents are guaranteed in general.

## Streaming diff by density and locality

**6.58 MiB is one sparse observation, not an RSS ceiling.** For a separate
4 MiB BF16 payload (four 1 MiB tensors in two shards), [density.py](density.py)
flips the low bit of a prefix or an equal number of uniformly scattered
positions without replacement. Seeds: 42 for arbitrary bits, 43 for positions.
These synthetic edits do not model fine-tuning. One bp is 0.01%.

Each pair below is **prefix / scattered**. Wall time and peak RSS are measured
medians for `diff -z`; additional reads are predictions for both inputs combined.

| Changed | Wall ms | Peak RSS MiB | Predicted extra MiB |
|---|---:|---:|---:|
| 0.01% | 9.13 / 16.00 | 5.17 / 5.19 | 0 / 0 |
| 0.1% | 10.09 / 15.46 | 5.44 / 5.41 | 0 / 0 |
| 1% | 18.29 / 24.90 | 6.19 / 6.20 | 0 / 0 |
| 5% | 55.45 / 58.37 | 12.09 / 12.20 | 0 / 0 |
| 10% | 103.02 / 108.24 | 15.91 / 15.92 | 0.875 / 8 |
| 20% | 197.25 / 200.90 | 15.91 / 15.92 | 1.625 / 8 |
| 50% | 475.60 / 469.10 | 15.92 / 15.91 | 4 / 8 |
| 100% | 898.56 | 15.91 | 8 |

The [cache guard](../src/checkpoint.rs) checks accumulated text bytes plus
name bytes + 40 + 4 × element width **before** appending. The first predicted
replay is record 197,668 for this prefix, but 196,120 for the 10% scattered
case. Names, position digits and types matter, so neither the change count
nor the percentage is a general threshold. On overflow we count both copies
of every touched 64 KiB block, including short tails and earlier changes,
starting a new grid per tensor. These are logical bytes, not measured disk
traffic. Compression, record lengths and filesystem caching also affect time.

All 22 cases, including block, tensor, shard and cache boundaries, passed
verification. Each shuffled round uses fresh processes. Round zero checks
record count and bytes, indexes, validates, applies, and compares output
schema and tensor bytes independently of layout. Later rounds check patch
size. Only the five post-warmup rounds enter the summary. Timing includes
startup through exit; RSS comes from the child's `wait4`. Neither includes
fixture generation, profiling or verification.

[Summary](density/summary.csv) · [Raw runs](density/runs.csv) · [Environment](density/environment.json)

Storage columns are bytes. `full` includes the target index if present;
`coo_calculated` models a compact Safetensors header, zero-based local U32
(or U64) positions and ALT values; `xor_zstd` measures level-3 compression of
canonical tensor XOR without metadata. Both deltas require the base. `plain`
includes the MVCF header; `indexed` adds CSI to BGZF. Only the latter includes
an interval index. Low-bit flips are particularly favorable to XOR compression.

## Historical slice sweep (before streaming)

[slice.py](slice.py) used the top-left 256 × 1024 BF16 slice of layer 0's
MLP down projection (262,144 loci). Seed 42. The seven cases were a single
low-bit flip, 1,000 scattered flips, one zeroed column, uniform random
replacement bits, ~0.01% and ~1% scattered flips, and a low-bit flip at
every position. None is a proxy measurement of actual fine-tuning density.

See [slice.csv](slice.csv) for bytes, wall milliseconds (including process
startup) and peak RSS for MVCF operations. Query extracts positions 1–100
using CSI; the CSV reports BGZF and CSI bytes separately. Every MVCF case
was reconstructed and byte-compared. Comparison formats were measured for
**size only**: full Safetensors, a minimal Safetensors COO with zero-based
U32 indices and BF16 ALT only, XOR of the raw tensor bytes compressed by
Zstandard level 3, and xdelta3 VCDIFF without secondary compression.
These formats do not all carry comparable metadata or support interval queries.

For 1,000 scattered changes, BGZF + CSI was 9,957 bytes vs 524,416 bytes
for a full file, but COO was 6,136 and XOR + Zstd 3,050. With random dense
replacement, BGZF + CSI was 2,372,760 bytes, over four times the full file.
Prefer MVCF when sparse coordinate queries and annotations matter; it is not
a universal compression solution.

## Reproduce from the repository root

For the streaming sweep use Linux or macOS, NumPy, and Python 3.14+ with
`compression.zstd` or Python 3.12+ with `zstandard`. Use a fresh output path.

```bash
cargo test --release --locked
cargo build --release --locked
python3 -B bench/test_density.py
python3 bench/density.py --repeat 5 --out target/density
```

For trusted local checkpoints add `--pair BASE TARGET` (single files, shard
directories or flat indexes). Try `--profile-only` first to estimate record
bytes without invoking the CLI. Reserve temporary space for the patch, CSI
and a complete restoration. Dense patches can exceed checkpoint size.

For the original whole and slice runs use Linux or macOS with Python 3.12. The full test needs space for two
extra checkpoints; use a trusted local snapshot. The slice test additionally
used NumPy 2.5.4, zstd 1.5.7 and xdelta3 3.3.0. No weights are downloaded.

```bash
cargo build --release --locked
python3 bench/full.py /path/to/snapshot
python3 bench/slice.py /path/to/snapshot > /tmp/mvcf-slice.csv
```
