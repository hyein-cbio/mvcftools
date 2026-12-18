# mvcftools

[MIT License](LICENSE)

Experimental Rust CLI for sparse, bit-exact substitutions between Safetensors checkpoints (single file or sharded). Not genomic VCF or a proposed standard.

![mvcftools diff records three changed values in a 4×4 U8 tensor. Applying the MVCF patch to the reference restores the exact target tensor bits.](docs/assets/mvcftools.svg)

## Quick start

Use a Rust 2024 toolchain (tested with 1.95). Native compression and indexing use noodles. HTSlib is optional for external queries and compatibility tests. Use fresh output paths. Keep checkpoint inputs immutable during all operations. On Unix, output files and staged checkpoint directories created via `-o` or `index` request owner-only permissions (`0600` / `0700`); `umask` may restrict these further.

```bash
cargo build --release --locked
export PATH="$PWD/target/release:$PATH"
mvcftools diff ref.safetensors alt.safetensors -z -o changes.mvcf.gz
mvcftools index changes.mvcf.gz
# Substitute a real tensor key from tabix -l changes.mvcf.gz
tabix changes.mvcf.gz 'layer.weight:1-100'
mvcftools apply ref.safetensors changes.mvcf.gz -o restored.safetensors
```

Alternatively, use the established tools directly:

```bash
mvcftools diff ref.safetensors alt.safetensors -o external.mvcf
bgzip external.mvcf
tabix -C -s 1 -b 2 -e 2 external.mvcf.gz
```

Compression is explicit: without `-z`, diff emits plain text regardless of filename. Omitting `-o` writes to stdout. Index requires BGZF (not ordinary gzip), validates headers and ordered coordinates, and creates `<path>.csi` without overwriting. It does not check alleles against a checkpoint. Rebuild the index after any change to the compressed file. Native CSI uses min_shift 14 and depth 7.

Use generic Tabix point indexing, not the VCF preset. CSI coordinate limits depend on HTSlib settings. Plain text works without HTSlib. Apply streams tensor data through a 1 MiB buffer. It stages a new checkpoint beside the output and publishes only after validation. It never overwrites an existing checkpoint.

## Sharded checkpoints

```bash
mvcftools diff base/ variant/ -z -o changes.mvcf.gz
mvcftools validate changes.mvcf.gz --reference base/model.safetensors.index.json
mvcftools apply base/ changes.mvcf.gz -o restored/
```

Pass a directory containing `model.safetensors.index.json`, a JSON index path,
or a single Safetensors file. The index must map every tensor to a flat shard
filename. Only process trusted local inputs (shards may be cache symlinks).
The reference and variant may use different layouts. Output follows the
reference: a new file or a new directory containing shards and the index,
**not** tokenizer, configuration or other model files. Plan for one full
output checkpoint of free space. Diff streams tensor data in two 1 MiB buffers,
caching up to 8 MiB of text records. If the cache fills, it re-reads only
changed 64 KiB blocks using a bitmap (two bytes per started MiB per tensor).
The 8 MiB budget limits cached text, not process RSS. See the
[whole-checkpoint measurement](bench/README.md#whole-checkpoint) and
[density and locality sweep](bench/README.md#streaming-diff-by-density-and-locality).

## Inspect and validate

```bash
mvcftools validate changes.mvcf.gz --reference ref.safetensors
mvcftools stats changes.mvcf.gz --reference ref.safetensors
mvcftools view changes.mvcf.gz -r 'layer.weight:1-100' --reference ref.safetensors
mvcftools view changes.mvcf.gz --bits
mvcftools query changes.mvcf.gz -f '%TENSOR\t%POS\t%REF\t%ALT\t%INFO/LAB\n'
mvcftools view changes.mvcf.gz -r layer.weight --format mvcf -z -o subset.mvcf.gz
```

**view**, **query** and **stats** accept one `-r` region: `tensor`, `tensor:POS` or
`tensor:START-END` (1-based, inclusive). With an adjacent .csi, the reader seeks
to candidate BGZF chunks and checks each coordinate. Otherwise it scans the input.
Use a fresh index; replacing a file without rebuilding its index can silently miss rows.
A missing tensor yields no variants. Use `-` for one MVCF input on stdin.
Output goes to stdout unless `-o FILE` is specified. Use `-z` for BGZF.
A streaming command may emit partial stdout before reporting an error; use
`-o` for atomic publication and `set -o pipefail` in pipelines.

**validate** scans the entire file for structural errors, including the header,
ordering, unique coordinates, hexadecimal widths, nonidentical alleles and
duplicate INFO keys, declared INFO types/cardinalities and complete patch counts.
Undeclared INFO keys are allowed.
With `--reference`, these four commands also hash the entire reference in 1 MiB
streaming chunks and check each selected row's tensor name, position, allele
width and REF bytes. For `view`, `query` and `stats`, nearby REF lookups
share one 64 KiB block. Keep the reference immutable during verification. Only
`validate --reference` and `apply` verify the reconstructed target digest of a
complete patch. Structure-only validation does not check target bits. A partial
patch has no target commitment.

**view** defaults to a human-readable tab-separated table. Use `--format mvcf`
to preserve the wire format and all annotations for downstream apply or indexing.
Without a reference, values are hex. With a reference, positions are also shown
as zero-based tensor coordinates, with dtype and decimal values for BF16, F16,
F32, F64 and 8/16/32-bit integers. Other dtypes retain hex. Decimal differences
use f64 for display only. Use `--bits` for exact binary alleles.

**query** prints exactly the supplied format. Available substitutions:
`%TENSOR %POS %ID %REF %ALT %QUAL %FILTER %INFO %INFO/KEY`,
`%COORD %DTYPE %REF_VALUE %ALT_VALUE %DELTA %TYPE %HAMMING`.
Use `\t`, `\n`, `\\` and `%%` for literal separators, backslash and percent.
Flags return 1; absent fields return a dot. REF and ALT always remain raw hex.

**stats** reports affected tensors, variant counts and total flipped bits.
With a reference, SIGN means an isolated float sign-bit change (including
signed zero), ZERO means any other change to a decoded zero, and SUB is
the fallback. Sign and zero counts only cover decoded numeric values.

## Combine sorted patches

```bash
mvcftools annotate -a labels.mvcf.gz changes.mvcf.gz -z -o labeled.mvcf.gz
mvcftools isec a.mvcf.gz b.mvcf.gz -o shared.mvcf
mvcftools merge a.mvcf.gz b.mvcf.gz c.mvcf.gz -z -o union.mvcf.gz
mvcftools validate union.mvcf.gz --reference ref.safetensors
```

All inputs must declare the same reference digest. These are streaming
operations on sorted records, not model averaging or multi-sample genotyping.
A shared locus with different REF bits is always an error. Matching uses
tensor, POS and both alleles, ignoring hex case.

- **annotate** keeps the primary patch and joins INFO entries from exact
  matches. It also copies the annotation patch's INFO declarations.
- **isec** retains only exact variants common to all inputs, taking the
  complete row and annotation metadata from the first input.
- **merge** emits the sorted union, coalescing identical calls. Different
  ALT bits at one locus, conflicting nonmissing ID/QUAL/FILTER values,
  conflicting INFO values or incompatible declarations are errors.

INFO is a semicolon-separated list of unique flags or KEY=value entries.
A dot means no annotation. The tools do not infer biological meaning.

## Experimental wire format (MVCF v0.2)

See the [independent specification and test vector](docs/mvcf-v0.2.md).
Diff emits a canonical reference SHA-256, target tensor SHA-256 and row count.
These ignore sharding and container metadata. The guarantee is exact target
**tensor bits**, not identical target files. Legacy v0.1 patches still use
the exact single-file reference digest. Never mix versions in set operations.

Region extraction, isec and merge explicitly mark v0.2 results partial instead
of carrying stale target hashes. Annotate preserves the primary target.
Missing positions inherit the reference; all rows apply regardless of FILTER.
For dense edits, a full checkpoint may be smaller than the patch.

## Verification scope

[Lean 4](.github/workflows/lean.yml) checks the abstract bitwise round-trip theorem. [Google Anneal](.github/workflows/anneal.yml) targets a separate, experimental one-bit Rust model on native x86-64 Linux. Neither verifies the production CLI. See [proof scope, reproduction and receipts](proofs/README.md). No verifier is required to build or use mvcftools.

## Checks

```bash
cargo test --locked
cargo test --locked -- --include-ignored  # also run real bgzip + tabix
cargo clippy --all-targets -- -D warnings
```
