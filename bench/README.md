# Local checkpoint measurements

One run on Apple M5 Pro, macOS arm64, release build (Rust 1.95).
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
| diff -z | 24.088 | 17,778.92 |
| index | 0.004 | 3.05 |
| stats | 0.002 | 2.64 |
| validate --reference | 6.305 | 4.95 |
| apply | 11.751 | 4.98 |

RSS includes resident mapped pages. Diff maps and touches both inputs;
it is **not** bounded-memory. Apply and reference validation stream data in
1 MiB blocks. The timings exclude fixture preparation and independent
comparison. Identical shard bytes are expected here because layout and
metadata were unchanged; only tensor contents are guaranteed in general.

## Density sweep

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

Use Linux or macOS with Python 3.12. The full test needs space for two
extra checkpoints; use a trusted local snapshot. The slice test additionally
used NumPy 2.5.4, zstd 1.5.7 and xdelta3 3.3.0. No weights are downloaded.

```bash
cargo build --release --locked
python3 bench/full.py /path/to/snapshot
python3 bench/slice.py /path/to/snapshot > /tmp/mvcf-slice.csv
```
