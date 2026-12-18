# mvcftools

[MIT License](LICENSE)

Experimental Rust CLI for sparse, bit-exact substitutions between two single-file Safetensors checkpoints. Not genomic VCF or a proposed standard.

## Quick start

Use a Rust 2024 toolchain (tested with 1.95). Native compression and indexing use noodles. HTSlib is optional for external queries and compatibility tests. Use fresh output paths. Keep input files immutable during diff: both are memory-mapped.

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

Use generic Tabix point indexing, not the VCF preset. CSI coordinate limits depend on HTSlib settings. Plain text works without HTSlib. Apply reads the whole reference into RAM, streams plain/gzip/BGZF rows and publishes a new file only after validation. It never overwrites an existing file.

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
duplicate INFO keys. It does not type-check annotation declarations.
With `--reference`, these four commands also hash the entire reference and check
each selected row's tensor name, position, allele width and REF bytes. The mapped
reference must stay immutable. Only validate checks the whole patch regardless
of region. A digest match does not prove that the patch is complete.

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
  complete row and header from the first input.
- **merge** emits the sorted union, coalescing identical calls. Different
  ALT bits at one locus, conflicting nonmissing ID/QUAL/FILTER values,
  conflicting INFO values or incompatible declarations are errors.

INFO is a semicolon-separated list of unique flags or KEY=value entries.
A dot means no annotation. The tools do not infer biological meaning.

## Experimental wire format (v0.1)

Tab-separated UTF-8 lines. The reference SHA-256 covers the exact original file, including its header. Example with a placeholder digest:

```tsv
##fileformat=MVCFv0.1
##reference_sha256=<64 lowercase hex digits>
##INFO=<ID=LAB,Number=1,Type=String,Description="Source lab">
#TENSOR	POS	ID	REF	ALT	QUAL	FILTER	INFO
layer.weight	4	.	0000	8000	.	PASS	LAB=demo
```

- Sort by exact tensor key (printable ASCII excluding spaces, colon and #), then strictly increasing **1-based row-major element position**. For shape [2,2], POS 4 means zero-based [1,1]. A scalar has POS 1.
- REF and ALT are raw bits in most-significant-digit-first hex. Width and shape come from each reference tensor. No numeric conversion. Byte-aligned dtypes only; no packed sub-byte formats, resharding, architecture edits or runtime hooks.
- Apply checks the reference digest and REF bits. It ignores annotation declarations, ID, QUAL, FILTER and INFO; **all rows apply**, including non-PASS. Annotation values do not alter the replacement operation.
- Missing positions inherit reference bits. A subset is a valid partial patch: verify the complete patch separately before distribution. The reference digest does not authenticate the patch.
- Tensor keys, shapes and dtypes must match. The guarantee is target **tensor bits**, not target file bytes: output keeps the reference metadata and layout. Dense edits can produce very large text files.

## Verification scope

[Lean 4](.github/workflows/lean.yml) checks the abstract bitwise round-trip theorem. [Google Anneal](.github/workflows/anneal.yml) targets a separate, experimental one-bit Rust model on native x86-64 Linux. Neither verifies the production CLI. See [proof scope, reproduction and receipts](proofs/README.md). No verifier is required to build or use mvcftools.

## Checks

```bash
cargo test --locked
cargo test --locked -- --include-ignored  # also run real bgzip + tabix
cargo clippy --all-targets -- -D warnings
```
